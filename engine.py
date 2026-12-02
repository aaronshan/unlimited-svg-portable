"""Model loading and single-image inference shared by run.py and bench.py."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf-home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

from backend import Backend
from svg_utils import extract_svg, svg_stats


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image(image_path: Path, size: int, dest: Path) -> None:
    with Image.open(image_path) as image:
        ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)),
            (size, size),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        ).save(dest)


class Progress(StoppingCriteria):
    """Print decode progress every N tokens without changing generation."""

    def __init__(self, every: int, start_time: float | None = None):
        self.every = every
        self.n = 0
        self.start_time = start_time
        self.t0: float | None = None
        self.ttft: float | None = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.t0 is None:
            self.t0 = time.time()
            if self.start_time is not None:
                self.ttft = self.t0 - self.start_time
            if self.every:
                print("[gen] first token", flush=True)
        self.n += 1
        if self.every and self.n % self.every == 0:
            elapsed = time.time() - self.t0
            print(f"[gen] {self.n} tokens, {self.n / elapsed:.2f} tok/s", flush=True)
        return False


def load_model(model_dir: str | Path, backend: Backend):
    """Load tokenizer + model and apply the backend policy."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"model directory not found: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    options = {"low_cpu_mem_usage": True}
    state_dict = None
    weights = sorted(model_dir.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            print(
                "[load] safetensors metadata missing, fallback to full state_dict load",
                flush=True,
            )
            state_dict = load_file(weights[0])
            options = {"low_cpu_mem_usage": False, "state_dict": state_dict}

    model = AutoModel.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=backend.dtype,
        attn_implementation=backend.attention,
        **options,
    ).eval()

    # A retained 6.7GB state_dict triggers heavy macOS swap on 24GB machines.
    options.pop("state_dict", None)
    del state_dict
    gc.collect()

    model = model.to(backend.device)
    model.portable_autocast = backend.autocast
    return tokenizer, model


def run_image(
    tokenizer,
    model,
    backend: Backend,
    image_path: str | Path,
    out_dir: str | Path,
    *,
    temperature: float = 0.0,
    size: int | None = None,
    max_new_tokens: int | None = None,
    progress_every: int = 200,
    streamer=None,
    load_seconds: float | None = None,
) -> dict:
    """Run one image and return a stats dict. Writes raw.txt/output.svg/stats.json."""
    image_path = Path(image_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    size = backend.size if size is None else int(size)
    max_new_tokens = (
        backend.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
    )
    prepared = out / "input_prepared.png"
    prepare_image(image_path, size, prepared)

    progress = None
    original_generate = model.generate
    gen_info: dict[str, int] = {}

    def generate(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=max_new_tokens,
            no_repeat_ngram_size=0,
            do_sample=temperature > 0,
            repetition_penalty=1,
            stopping_criteria=StoppingCriteriaList([progress]),
        )
        if temperature > 0:
            kwargs["temperature"] = temperature
        if streamer is not None:
            kwargs["streamer"] = streamer
        out = original_generate(*args, **kwargs)
        if torch.is_tensor(out) and args:
            gen_info["generated_tokens"] = int(out.shape[1] - args[0].shape[1])
        return out

    backend.empty_cache()
    model.generate = generate
    t1 = time.time()
    progress = Progress(progress_every, start_time=t1)
    try:
        with torch.inference_mode():
            raw = model.infer(
                tokenizer,
                prompt="<image> SVG:",
                image_file=str(prepared),
                output_path=str(out / "infer_tmp"),
                base_size=size,
                image_size=size,
                crop_mode=False,
                eval_mode=True,
            )
    finally:
        model.generate = original_generate
    infer_seconds = time.time() - t1

    (out / "raw.txt").write_text(raw, encoding="utf-8")
    stats = {
        "backend": "torch",
        "device": backend.device_name,
        "dtype": str(backend.dtype).replace("torch.", ""),
        "attention": backend.attention,
        "autocast": backend.autocast,
        "profile": backend.profile,
        "size": size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "infer_seconds": round(infer_seconds, 2),
        "ttft_seconds": round(progress.ttft, 2) if progress.ttft is not None else None,
        "generated_tokens": gen_info.get("generated_tokens"),
        "raw_chars": len(raw),
    }
    if load_seconds is not None:
        stats["load_seconds"] = round(load_seconds, 2)

    svg = extract_svg(raw)
    if svg is None:
        stats["svg_ok"] = False
        stats["error"] = "no complete, XML-valid <svg> block"
    else:
        (out / "output.svg").write_text(svg, encoding="utf-8")
        stats.update(svg_ok=True, **svg_stats(svg))

    memory = backend.memory_stats()
    stats["memory"] = memory
    if backend.device_name == "mps" and "mps_driver_gb" in memory:
        stats["mps_driver_gb"] = memory["mps_driver_gb"]  # v1 compatibility

    (out / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats
