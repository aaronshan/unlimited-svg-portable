"""Patch mlx-vlm 0.3.5 DeepSeek-OCR for Unlimited-SVG.

Two upstream issues in 0.3.5:

1. deepseekocr.py checks ``pixel_values[0][1]`` (a scalar from the patches
   tensor) instead of ``pixel_values[1]`` (the global image), so the whole
   vision branch is skipped and the model only sees text token embeddings.
2. language.py calls ``create_attention_mask(h, cache[0])`` but mlx-lm's
   helper expects the cache list, not a single KVCache.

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


if __name__ == "__main__":
    main()
