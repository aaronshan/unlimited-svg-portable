#!/usr/bin/env python
"""Benchmark harness: run a manifest of images on one backend.

The manifest is a JSON list of {name, image, temperature?, max_new_tokens?}.
Results are written to <out>/<name>/ and summarized in <out>/summary.json.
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
        description="Benchmark Unlimited-SVG on a manifest of images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest", default="benchmark/manifest.json", help="benchmark manifest"
    )
    parser.add_argument("--out", default="outputs/bench", help="output directory")
    parser.add_argument("--model", default="model", help="local model directory")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--dtype", default="auto", choices=tuple(DTYPES))
    parser.add_argument("--profile", default="default", choices=tuple(PROFILES))
    parser.add_argument("--attention", default="auto", choices=ATTENTION_IMPLS)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="only run the first N entries"
    )
    parser.add_argument(
        "--allow-slow", action="store_true", help="allow CPU inference"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit(f"manifest is empty: {manifest_path}")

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

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tokenizer, model = load_model(args.model, backend)
    load_seconds = time.time() - t0
    print(f"[load] {load_seconds:.1f}s", flush=True)

    rows = []
    for entry in entries:
        name = entry["name"]
        print(f"[run] {name}", flush=True)
        stats = run_image(
            tokenizer,
            model,
            backend,
            entry["image"],
            out_root / name,
            temperature=float(entry.get("temperature", 0.0)),
            max_new_tokens=entry.get("max_new_tokens"),
            progress_every=0,
            load_seconds=load_seconds,
        )
        rows.append(
            {
                "name": name,
                "image": entry["image"],
                "temperature": stats["temperature"],
                "infer_seconds": stats["infer_seconds"],
                "ttft_seconds": stats["ttft_seconds"],
                "generated_tokens": stats["generated_tokens"],
                "raw_chars": stats["raw_chars"],
                "svg_ok": stats["svg_ok"],
                "svg_kb": stats.get("svg_kb"),
                "svg_elements": stats.get("svg_elements"),
                "error": stats.get("error"),
            }
        )
        status = "ok" if stats["svg_ok"] else f"FAIL ({stats.get('error')})"
        print(
            f"  {name:20s} {stats['infer_seconds']:8.2f}s  "
            f"{stats.get('svg_kb', 0):6.1f}KB  {status}",
            flush=True,
        )

    summary = {
        "backend": backend.describe(),
        "load_seconds": round(load_seconds, 2),
        "manifest": str(manifest_path),
        "rows": rows,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
