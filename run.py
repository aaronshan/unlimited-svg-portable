#!/usr/bin/env python
"""Unified CLI for Unlimited-SVG portable.

Examples:
    python run.py --image testdata/bar_chart.png --out outputs/run1
    python run.py --image testdata/photo.jpg --out outputs/photo --temperature 0.6
    python run.py --image testdata/bar_chart.png --out outputs/lowmem --profile low-mem
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from backend import ATTENTION_IMPLS, DEVICES, DTYPES, PROFILES, Backend
from engine import load_model, run_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Unlimited-SVG on the selected backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", required=True, help="input image path")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--model", default="model", help="local model directory")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--dtype", default="auto", choices=tuple(DTYPES))
    parser.add_argument("--profile", default="default", choices=tuple(PROFILES))
    parser.add_argument("--attention", default="auto", choices=ATTENTION_IMPLS)
    parser.add_argument("--size", type=int, default=None, help="override input size")
    parser.add_argument(
        "--max-new-tokens", type=int, default=None, help="override decode budget"
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--progress-every", type=int, default=200)
    parser.add_argument(
        "--allow-slow",
        action="store_true",
        help="allow CPU inference (extremely slow)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    backend = Backend.resolve(
        device=args.device,
        dtype=args.dtype,
        profile=args.profile,
        attention=args.attention,
        size=args.size,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[backend] {backend.describe()}", flush=True)

    if backend.device_name == "cpu" and not args.allow_slow:
        raise SystemExit(
            "CPU inference is extremely slow; pass --allow-slow to proceed."
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tokenizer, model = load_model(args.model, backend)
    load_seconds = time.time() - t0
    print(f"[load] {load_seconds:.1f}s", flush=True)

    stats = run_image(
        tokenizer,
        model,
        backend,
        args.image,
        out,
        temperature=args.temperature,
        progress_every=args.progress_every,
        load_seconds=load_seconds,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
