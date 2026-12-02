"""Patch mlx-vlm 0.3.5 DeepSeek-OCR for Unlimited-SVG.

Four upstream issues in 0.3.5:

1. deepseekocr.py checks ``pixel_values[0][1]`` (a scalar from the patches
   tensor) instead of ``pixel_values[1]`` (the global image), so the whole
   vision branch is skipped and the model only sees text token embeddings.
2. language.py calls ``create_attention_mask(h, cache[0])`` but mlx-lm's
   helper expects the cache list, not a single KVCache.
3. sam.py interpolates relative-position embeddings without PyTorch's
   align_corners=False half-pixel offset, which shifts the 4 global attention
   blocks.
4. vision.py uses ``base.interpolate`` (nn.Upsample cubic) for CLIP position
   embeddings; PyTorch uses F.interpolate(bicubic, antialias=True). Reusing
   the SAM bicubic kernel aligns the CLIP embeddings.

Run with the MLX environment:
    .venv-mlx/bin/python mlx_patch.py
"""
from __future__ import annotations

from pathlib import Path

import mlx_vlm

BASE = Path(mlx_vlm.__file__).resolve().parent / "models" / "deepseekocr"


def replace(path: Path, old: str, new: str) -> None:
    source = path.read_text(encoding="utf-8")
    if old not in source:
        if new in source:
            print(f"[skip] already patched: {path.name}")
            return
        raise SystemExit(f"pattern not found in {path}: {old!r}")
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    print(f"[patch] {path.name}")


def verify() -> tuple[bool, list[str]]:
    """Return whether the four fixes are present."""
    checks = {
        "deepseekocr.py": "mx.sum(pixel_values[1]).item() != 0",
        "language.py": "create_attention_mask(h, cache)",
        "vision.py": "bicubic_interpolate(\n                old_pos_embed",
        "sam.py": "(mx.arange(max_rel_dist, dtype=mx.float32) + 0.5) * scale - 0.5",
    }
    missing = []
    for filename, needle in checks.items():
        source = (BASE / filename).read_text(encoding="utf-8")
        if needle not in source:
            missing.append(filename)
    return not missing, missing


def main() -> None:
    replace(
        BASE / "deepseekocr.py",
        "mx.sum(pixel_values[0][1]).item() != 0",
        "mx.sum(pixel_values[1]).item() != 0",
    )
    replace(
        BASE / "language.py",
        "create_attention_mask(h, cache[0])",
        "create_attention_mask(h, cache)",
    )
    replace(
        BASE / "vision.py",
        "from ..base import interpolate",
        "from ..kernels import bicubic_interpolate",
    )
    replace(
        BASE / "vision.py",
        "new_pos_embed = interpolate(old_pos_embed, (tgt_size_2d, tgt_size_2d))",
        "new_pos_embed = bicubic_interpolate(\n"
        "                old_pos_embed, size=(tgt_size_2d, tgt_size_2d), antialias=True\n"
        "            )",
    )
    replace(
        BASE / "sam.py",
        "indices = mx.arange(max_rel_dist, dtype=mx.float32) * scale",
        "indices = (mx.arange(max_rel_dist, dtype=mx.float32) + 0.5) * scale - 0.5\n"
        "        indices = mx.clip(indices, 0.0, rel_pos_resized.shape[2] - 1)",
    )


if __name__ == "__main__":
    main()
