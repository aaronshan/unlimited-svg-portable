#!/usr/bin/env python
"""Unified CLI for Unlimited-SVG portable.

Backends:
    torch  PyTorch/MPS/CUDA/CPU (engine.py)
    mlx    MLX on Apple Silicon (mlx_engine.py, requires .venv-mlx)
    auto   choose mlx when the current environment has mlx, otherwise torch
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from profiles import PROFILES, resolve_profile

DEVICES = ("auto", "cuda", "mps", "cpu")
DTYPE_NAMES = ("auto", "bf16", "fp16", "fp32")
ATTENTION_IMPLS = ("auto", "eager", "sdpa", "flash_attention_2")
BACKENDS = ("auto", "torch", "mlx")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Unlimited-SVG on the selected backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", required=True, help="input image path")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--model", default="model", help="local model directory")
    parser.add_argument("--backend", default="auto", choices=BACKENDS)
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--dtype", default="auto", choices=DTYPE_NAMES)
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
        help="allow CPU inference (torch backend, extremely slow)",
    )
    return parser.parse_args()


def resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import mlx_engine

        if mlx_engine.is_available():
            return "mlx"
    except Exception:
        pass
    return "torch"


def run_torch(args, size: int, max_new_tokens: int) -> dict:
    try:
        from backend import Backend
        from engine import load_model, run_image
    except Exception as exc:
        raise SystemExit(
            "Torch backend is not installed in this environment. "
            "Use .venv, or run with --backend mlx in .venv-mlx."
        ) from exc

    backend = Backend.resolve(
        device=args.device,
        dtype=args.dtype,
        profile=args.profile,
        attention=args.attention,
        size=size,
        max_new_tokens=max_new_tokens,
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
    return run_image(
        tokenizer,
        model,
        backend,
        args.image,
        out,
        temperature=args.temperature,
        size=size,
        max_new_tokens=max_new_tokens,
        progress_every=args.progress_every,
        load_seconds=load_seconds,
    )


def run_mlx(args, size: int, max_new_tokens: int) -> dict:
    try:
        import mlx_engine
    except Exception as exc:
        raise SystemExit(
            "MLX backend is not installed in this environment. "
            "Use .venv-mlx and run `.venv-mlx/bin/python run.py ...`."
        ) from exc
    if args.device not in ("auto", "mps"):
        raise SystemExit("MLX backend uses the Apple GPU; use --device auto or mps.")
    if args.dtype not in ("auto", "bf16"):
        raise SystemExit("MLX backend currently supports bf16 only.")
    if args.attention not in ("auto",):
        print("[warn] --attention is ignored for the MLX backend", flush=True)

    print(f"[backend] {mlx_engine.describe()}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, model, load_seconds, load_peak = mlx_engine.load_model(args.model)
    return mlx_engine.run_image(
        tokenizer,
        model,
        args.image,
        out,
        temperature=args.temperature,
        size=size,
        max_new_tokens=max_new_tokens,
        load_seconds=load_seconds,
        load_peak_gb=load_peak,
        progress_every=args.progress_every,
    )


def main() -> int:
    args = parse_args()
    backend = resolve_backend(args.backend)
    size, max_new_tokens = resolve_profile(
        args.profile, args.size, args.max_new_tokens
    )
    if backend == "mlx":
        stats = run_mlx(args, size, max_new_tokens)
    else:
        stats = run_torch(args, size, max_new_tokens)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
