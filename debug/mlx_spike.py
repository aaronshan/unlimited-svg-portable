"""MLX feasibility spike for Unlimited-SVG.

Loads the original PyTorch safetensors directly into an mlx-vlm DeepSeek-OCR
model (same architecture family), then runs one greedy generation.

No converted checkpoint is written: the 6.7GB weights are mapped in memory to
avoid another 6.7GB on disk.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from transformers import AutoTokenizer

from mlx_vlm.models.deepseekocr.config import ModelConfig
from mlx_vlm.models.deepseekocr.deepseekocr import Model
from mlx_lm.models.cache import KVCache

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
OUT = ROOT / "debug" / "mlx_spike"
SOURCE = ROOT / "testdata" / "shapes_text.png"
MAX_NEW = 800
SIZE = 2048
IMAGE_TOKEN_ID = 128815
NUM_QUERIES = 32  # ceil((2048 // 16) / 4)


def reset_peak():
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    else:
        mx.metal.reset_peak_memory()


def peak_memory():
    if hasattr(mx, "get_peak_memory"):
        return mx.get_peak_memory()
    return mx.metal.get_peak_memory()


def build_config() -> ModelConfig:
    language = json.loads((MODEL_DIR / "config.json").read_text())["language_config"]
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


def load_weights(model: Model, path: Path) -> float:
    t0 = time.time()
    weights = mx.load(str(path))
    mx.eval(weights)
    print(f"[weights] loaded {len(weights)} tensors in {time.time() - t0:.1f}s", flush=True)

    # PyTorch Conv2d weights are OIHW; MLX expects OHWI.
    for key, value in list(weights.items()):
        if value.ndim == 4 and "pos_embed" not in key:
            weights[key] = value.transpose(0, 2, 3, 1)
    print("[weights] transposed conv weights", flush=True)

    weights = Model.sanitize(weights)
    weights = model.language_model.sanitize(weights)
    print(f"[weights] mapped {len(weights)} tensors", flush=True)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    del weights
    gc.collect()
    mx.metal.clear_cache()
    print(f"[weights] loaded in {time.time() - t0:.1f}s", flush=True)
    return time.time() - t0


def prepare_image() -> mx.array:
    with Image.open(SOURCE) as image:
        image = ImageOps.pad(
            image.convert("RGB"),
            (SIZE, SIZE),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
        image.save(OUT / "input_prepared.png")
        array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    array = array.transpose(2, 0, 1)[None, ...]
    return mx.array(array).astype(mx.bfloat16)


def build_inputs(tokenizer):
    prompt = "<image> SVG:"
    text_splits = prompt.split("<image>")
    tokenized = [IMAGE_TOKEN_ID] * (NUM_QUERIES * NUM_QUERIES + NUM_QUERIES + 1)
    mask = [True] * len(tokenized)
    tail = tokenizer.encode(text_splits[-1], add_special_tokens=False)
    tokenized += tail
    mask += [False] * len(tail)
    tokenized = [0] + tokenized
    mask = [False] + mask
    input_ids = mx.array([tokenized], dtype=mx.int32)
    seq_mask = np.array([mask], dtype=bool)
    spatial = mx.array([[1, 1]], dtype=mx.int32)
    return input_ids, seq_mask, spatial


def main():
    global OUT, SOURCE, MAX_NEW
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(SOURCE))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW)
    args = parser.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE = Path(args.image)
    MAX_NEW = args.max_new_tokens
    print(f"[run] image={SOURCE} out={OUT} max_new={MAX_NEW}", flush=True)
    reset_peak()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    image = prepare_image()
    patches = mx.zeros((1, 3, SIZE, SIZE), dtype=mx.bfloat16)
    input_ids, seq_mask, spatial = build_inputs(tokenizer)
    print(f"[input] ids={input_ids.shape} image_tokens={int(seq_mask.sum())}", flush=True)

    t0 = time.time()
    config = build_config()
    model = Model(config)
    mx.eval(model.parameters())
    init_seconds = time.time() - t0
    print(f"[model] init {init_seconds:.1f}s, peak={peak_memory() / 2**30:.2f}GB", flush=True)

    weight_seconds = load_weights(model, MODEL_DIR / "model-00001-of-000001.safetensors")
    import gc as _gc

    _gc.collect()
    if hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()
    peak_load = peak_memory() / 2**30
    print(f"[model] after load peak={peak_load:.2f}GB", flush=True)
    reset_peak()

    cache = [KVCache() for _ in model.language_model.model.layers]
    t1 = time.time()
    out = model(
        input_ids,
        pixel_values=(patches, image),
        images_spatial_crop=spatial,
        images_seq_mask=seq_mask,
        cache=cache,
    )
    logits = out.logits if hasattr(out, "logits") else out
    mx.eval(logits)
    ttft = time.time() - t1
    next_id = mx.argmax(logits[:, -1:, :], axis=-1)
    mx.eval(next_id)

    generated = []
    t2 = time.time()
    max_new = MAX_NEW
    for step in range(max_new):
        token = int(next_id.item())
        generated.append(token)
        if token == tokenizer.eos_token_id:
            break
        out = model(next_id, cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        next_id = mx.argmax(logits[:, -1:, :], axis=-1)
        mx.eval(next_id)
        if (step + 1) % 100 == 0:
            elapsed = time.time() - t2
            print(f"[decode] {step + 1} tokens, {(step + 1) / elapsed:.2f} tok/s", flush=True)
    decode_s = time.time() - t2

    text = tokenizer.decode(generated, skip_special_tokens=True)
    (OUT / "raw.txt").write_text(text, encoding="utf-8")
    import re
    from xml.etree import ElementTree

    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    svg_ok = False
    svg_chars = 0
    elements = 0
    if match:
        try:
            root = ElementTree.fromstring(match.group())
            svg_ok = True
            svg_chars = len(match.group())
            elements = sum(1 for _ in root.iter())
            (OUT / "output.svg").write_text(match.group(), encoding="utf-8")
        except ElementTree.ParseError:
            pass

    stats = {
        "backend": "mlx",
        "device": "Apple M4 Pro",
        "load_seconds": round(weight_seconds, 2),
        "ttft_seconds": round(ttft, 2),
        "decode_seconds": round(decode_s, 2),
        "generated_tokens": len(generated),
        "tok_per_sec": round(len(generated) / decode_s, 2) if decode_s else None,
        "init_seconds": round(init_seconds, 2),
        "peak_load_gb": round(peak_load, 2),
        "peak_runtime_gb": round(peak_memory() / 2**30, 2),
        "svg_ok": svg_ok,
        "svg_chars": svg_chars,
        "svg_elements": elements,
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
