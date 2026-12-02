"""Production MLX engine for Unlimited-SVG (mlx-vlm DeepSeek-OCR)."""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from transformers import AutoTokenizer

from mlx_lm.models.cache import KVCache
from mlx_patch import verify as verify_patches
from mlx_vlm.models.deepseekocr.config import ModelConfig
from mlx_vlm.models.deepseekocr.deepseekocr import Model
from svg_utils import extract_svg, svg_stats

IMAGE_TOKEN_ID = 128815
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4


def is_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
        import mlx_vlm  # noqa: F401
    except Exception:
        return False
    return True


def describe() -> str:
    return "device=mlx backend=mlx dtype=bf16 attention=eager autocast=False"


def _reset_peak() -> None:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    else:
        mx.metal.reset_peak_memory()


def _peak_bytes() -> int:
    if hasattr(mx, "get_peak_memory"):
        return int(mx.get_peak_memory())
    return int(mx.metal.get_peak_memory())


def _clear_cache() -> None:
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def build_config(model_dir: Path) -> ModelConfig:
    language = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))[
        "language_config"
    ]
    text = {
        "model_type": "deepseek_v2",
        "vocab_size": language["vocab_size"],
        "hidden_size": language["hidden_size"],
        "intermediate_size": language["intermediate_size"],
        "moe_intermediate_size": language["moe_intermediate_size"],
        "num_hidden_layers": language["num_hidden_layers"],
        "num_attention_heads": language["num_attention_heads"],
        "num_key_value_heads": language["num_key_value_heads"],
        "n_shared_experts": language["n_shared_experts"],
        "n_routed_experts": language["n_routed_experts"],
        "routed_scaling_factor": 1.0,
        "kv_lora_rank": 0,
        "q_lora_rank": 0,
        "qk_rope_head_dim": 0,
        "v_head_dim": 0,
        "qk_nope_head_dim": 0,
        "topk_method": language["topk_method"],
        "n_group": language["n_group"],
        "topk_group": language["topk_group"],
        "num_experts_per_tok": language["num_experts_per_tok"],
        "moe_layer_freq": 1,
        "first_k_dense_replace": language["first_k_dense_replace"],
        "max_position_embeddings": language["max_position_embeddings"],
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "attention_bias": False,
        "scoring_func": "softmax",
    }
    return ModelConfig.from_dict(
        {
            "model_type": "deepseekocr",
            "text_config": text,
            "vision_config": {
                "model_type": "vision",
                "layers": 24,
                "width": 1024,
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_attention_heads": 16,
                "image_size": 224,
                "patch_size": 14,
                "num_channels": 3,
                "layer_norm_eps": 1e-5,
                "mlp_ratio": 3.7362,
            },
            "projector_config": {
                "model_type": "mlp_projector",
                "projector_type": "linear",
                "input_dim": 2048,
                "n_embed": 1280,
            },
            "image_token_index": IMAGE_TOKEN_ID,
            "num_image_tokens": 1024,
            "vocab_size": language["vocab_size"],
            "tile_tag": "2D",
            "global_view_pos": "head",
            "eos_token_id": [1],
        }
    )


def _load_weights(model: Model, weights_path: Path) -> None:
    t0 = time.time()
    weights = mx.load(str(weights_path))
    mx.eval(weights)

    # PyTorch Conv2d is OIHW; MLX expects OHWI. pos_embed is already NHWC.
    for key, value in list(weights.items()):
        if value.ndim == 4 and "pos_embed" not in key:
            weights[key] = value.transpose(0, 2, 3, 1)

    weights = Model.sanitize(weights)
    weights = model.language_model.sanitize(weights)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    del weights
    gc.collect()
    _clear_cache()
    print(f"[mlx] weights loaded in {time.time() - t0:.1f}s", flush=True)


def load_model(model_dir: str | Path):
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"model directory not found: {model_dir}")
    ok, missing = verify_patches()
    if not ok:
        raise RuntimeError(
            "mlx-vlm patches are missing for: "
            + ", ".join(missing)
            + ". Run: .venv-mlx/bin/python mlx_patch.py"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=True
    )
    t0 = time.time()
    model = Model(build_config(model_dir))
    mx.eval(model.parameters())
    init_seconds = time.time() - t0

    _reset_peak()
    t1 = time.time()
    _load_weights(model, model_dir / "model-00001-of-000001.safetensors")
    load_seconds = time.time() - t1
    peak_load_gb = round(_peak_bytes() / 2**30, 2)
    _reset_peak()
    print(
        f"[mlx] init {init_seconds:.1f}s load {load_seconds:.1f}s "
        f"peak_load={peak_load_gb:.2f}GB",
        flush=True,
    )
    return tokenizer, model, load_seconds, peak_load_gb


def prepare_image(image_path: Path, size: int, dest: Path) -> mx.array:
    with Image.open(image_path) as image:
        padded = ImageOps.pad(
            image.convert("RGB"),
            (size, size),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
        padded.save(dest)
        array = np.asarray(padded, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return mx.array(array.transpose(2, 0, 1)[None, ...]).astype(mx.bfloat16)


def build_inputs(tokenizer, size: int):
    num_queries = math.ceil((size // PATCH_SIZE) / DOWNSAMPLE_RATIO)
    image_tokens = num_queries * num_queries + num_queries + 1
    tail = tokenizer.encode(" SVG:", add_special_tokens=False)
    ids = [0] + [IMAGE_TOKEN_ID] * image_tokens + tail
    mask = [False] + [True] * image_tokens + [False] * len(tail)
    return (
        mx.array([ids], dtype=mx.int32),
        np.asarray([mask], dtype=bool),
        mx.array([[1, 1]], dtype=mx.int32),
        image_tokens,
    )


def run_image(
    tokenizer,
    model,
    image_path: str | Path,
    out_dir: str | Path,
    *,
    temperature: float = 0.0,
    size: int = 2048,
    max_new_tokens: int = 30000,
    on_token=None,
    load_seconds: float | None = None,
    load_peak_gb: float | None = None,
    progress_every: int = 0,
) -> dict:
    image_path = Path(image_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prepared = out / "input_prepared.png"
    image = prepare_image(image_path, size, prepared)
    input_ids, seq_mask, spatial, image_tokens = build_inputs(tokenizer, size)
    patches = mx.zeros((1, 3, size, size), dtype=mx.bfloat16)

    cache = [KVCache() for _ in model.language_model.model.layers]
    _reset_peak()
    t0 = time.time()
    result = model(
        input_ids,
        pixel_values=(patches, image),
        images_spatial_crop=spatial,
        images_seq_mask=seq_mask,
        cache=cache,
    )
    logits = result.logits if hasattr(result, "logits") else result
    logits = logits[:, -1, :]
    mx.eval(logits)
    ttft = time.time() - t0

    def next_token(values):
        if temperature > 0:
            token = mx.random.categorical(values / max(temperature, 1e-5))
        else:
            token = mx.argmax(values, axis=-1)
        return token.reshape(1, 1)

    next_id = next_token(logits)
    generated: list[int] = []
    decode_start = time.time()
    for step in range(max_new_tokens):
        token = int(next_id.item())
        generated.append(token)
        if token == tokenizer.eos_token_id:
            break
        if on_token is not None:
            text = tokenizer.decode([token], skip_special_tokens=True)
            if text:
                on_token(text)
        result = model(next_id, cache=cache)
        logits = result.logits if hasattr(result, "logits") else result
        next_id = next_token(logits[:, -1, :])
        mx.eval(next_id)
        if progress_every and (step + 1) % progress_every == 0:
            elapsed = time.time() - decode_start
            print(f"[mlx] {step + 1} tokens, {(step + 1) / elapsed:.2f} tok/s", flush=True)
    decode_seconds = time.time() - decode_start
    peak_runtime_gb = round(_peak_bytes() / 2**30, 2)

    text = tokenizer.decode(generated, skip_special_tokens=True)
    (out / "raw.txt").write_text(text, encoding="utf-8")
    stats = {
        "backend": "mlx",
        "device": "mlx",
        "dtype": "bf16",
        "attention": "eager",
        "autocast": False,
        "size": size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "image_tokens": image_tokens,
        "infer_seconds": round(ttft + decode_seconds, 2),
        "ttft_seconds": round(ttft, 2),
        "decode_seconds": round(decode_seconds, 2),
        "generated_tokens": len(generated),
        "tok_per_sec": round(len(generated) / decode_seconds, 2)
        if decode_seconds
        else None,
        "load_seconds": round(load_seconds, 2) if load_seconds is not None else None,
        "peak_load_gb": load_peak_gb,
        "peak_runtime_gb": peak_runtime_gb,
        "memory": {
            "device": "mlx",
            "peak_runtime_gb": peak_runtime_gb,
            "peak_load_gb": load_peak_gb,
        },
        "raw_chars": len(text),
    }
    svg = extract_svg(text)
    if svg is None:
        stats["svg_ok"] = False
        stats["error"] = "no complete, XML-valid <svg> block"
    else:
        (out / "output.svg").write_text(svg, encoding="utf-8")
        stats.update(svg_ok=True, **svg_stats(svg))
    (out / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _clear_cache()
    return stats
