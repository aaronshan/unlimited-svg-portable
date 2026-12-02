#!/usr/bin/env python
"""Benchmark harness: run a manifest of images and evaluate SVG quality.

The manifest is a JSON list of
{name, image, temperature?, max_new_tokens?, expected_text?}.
Results are written to <out>/<name>/ and summarized in <out>/summary.json;
a Markdown report is written to <out>/report.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from profiles import PROFILES, resolve_profile

BACKENDS = ("auto", "torch", "mlx")
DEVICES = ("auto", "cuda", "mps", "cpu")
DTYPE_NAMES = ("auto", "bf16", "fp16", "fp32")
ATTENTION_IMPLS = ("auto", "eager", "sdpa", "flash_attention_2")

METRIC_KEYS = ("ssim", "edge_score", "color_score", "text_score")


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
    parser.add_argument("--backend", default="auto", choices=BACKENDS)
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--dtype", default="auto", choices=DTYPE_NAMES)
    parser.add_argument("--profile", default="default", choices=tuple(PROFILES))
    parser.add_argument("--attention", default="auto", choices=ATTENTION_IMPLS)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="only run the first N entries"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="render SVG and compute SSIM/edge/color/text metrics",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="previous summary.json used for regression comparison",
    )
    parser.add_argument(
        "--report", default=None, help="Markdown report path (default: <out>/report.md)"
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 if a baseline regression is detected",
    )
    parser.add_argument(
        "--allow-slow", action="store_true", help="allow CPU inference"
    )
    return parser.parse_args()


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def compare_baseline(rows: list[dict], baseline_path: str) -> list[dict]:
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    baseline_rows = {row["name"]: row for row in baseline.get("rows", [])}
    regressions: list[dict] = []
    for row in rows:
        previous = baseline_rows.get(row["name"])
        if previous is None:
            continue
        delta = {}
        for key in ("infer_seconds", "svg_kb", *METRIC_KEYS):
            if row.get(key) is not None and previous.get(key) is not None:
                delta[key] = round(row[key] - previous[key], 4)
        row["delta"] = delta
        if row.get("svg_ok") is False:
            regressions.append({"name": row["name"], "reason": "invalid or missing SVG"})
            continue
        if delta.get("ssim", 0.0) < -0.02:
            regressions.append(
                {"name": row["name"], "reason": f"SSIM drop {delta['ssim']:+.3f}"}
            )
        if delta.get("text_score", 0.0) < -0.05:
            regressions.append(
                {
                    "name": row["name"],
                    "reason": f"text score drop {delta['text_score']:+.3f}",
                }
            )
    return regressions


def write_report(summary: dict, path: Path) -> None:
    lines = [
        "# Unlimited-SVG benchmark report",
        "",
        f"- backend: `{summary['backend']}`",
        f"- load: {summary['load_seconds']:.1f}s",
        f"- manifest: `{summary['manifest']}`",
        f"- eval: {summary.get('eval', False)}",
        "",
        "| case | time | TTFT | tokens | SVG | SSIM | edge | color | text | status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["rows"]:
        status = "ok" if row.get("svg_ok") and row.get("render_ok", True) else "FAIL"
        lines.append(
            "| {name} | {time}s | {ttft}s | {tokens} | {kb}KB | {ssim} | {edge} | "
            "{color} | {text} | {status} |".format(
                name=row["name"],
                time=_fmt(row.get("infer_seconds"), 1),
                ttft=_fmt(row.get("ttft_seconds"), 1),
                tokens=_fmt(row.get("generated_tokens"), 0),
                kb=_fmt(row.get("svg_kb"), 1),
                ssim=_fmt(row.get("ssim")),
                edge=_fmt(row.get("edge_score")),
                color=_fmt(row.get("color_score")),
                text=_fmt(row.get("text_score")),
                status=status,
            )
        )
    lines += [
        "",
        "Metrics: SSIM / edge / color are computed on the content box (letterbox "
        "padding excluded); text is the fraction of expected strings found in "
        "`<text>` elements.",
    ]
    if summary.get("regressions"):
        lines += ["", "## Regressions", ""]
        for item in summary["regressions"]:
            lines.append(f"- `{item['name']}`: {item['reason']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit(f"manifest is empty: {manifest_path}")

    backend_name = args.backend
    if backend_name == "auto":
        try:
            import mlx_engine

            backend_name = "mlx" if mlx_engine.is_available() else "torch"
        except Exception:
            backend_name = "torch"
    size, max_new = resolve_profile(args.profile, args.size, args.max_new_tokens)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if backend_name == "mlx":
        import mlx_engine

        if args.device not in ("auto", "mps"):
            raise SystemExit("MLX backend uses the Apple GPU; use --device auto or mps.")
        if args.dtype not in ("auto", "bf16"):
            raise SystemExit("MLX backend currently supports bf16 only.")
        backend_desc = mlx_engine.describe()
        print(f"[backend] {backend_desc}", flush=True)
        tokenizer, model, load_seconds, load_peak = mlx_engine.load_model(args.model)

        def run_case(entry, case_dir):
            return mlx_engine.run_image(
                tokenizer,
                model,
                entry["image"],
                case_dir,
                temperature=float(entry.get("temperature", 0.0)),
                size=size,
                max_new_tokens=entry.get("max_new_tokens") or max_new,
                load_seconds=load_seconds,
                load_peak_gb=load_peak,
                progress_every=0,
            )

    else:
        from backend import Backend
        from engine import load_model, run_image

        torch_backend = Backend.resolve(
            device=args.device,
            dtype=args.dtype,
            profile=args.profile,
            attention=args.attention,
            size=size,
            max_new_tokens=max_new,
        )
        backend_desc = torch_backend.describe()
        print(f"[backend] {backend_desc}", flush=True)
        if torch_backend.device_name == "cpu" and not args.allow_slow:
            raise SystemExit(
                "CPU inference is extremely slow; pass --allow-slow to proceed."
            )
        t0 = time.time()
        tokenizer, model = load_model(args.model, torch_backend)
        load_seconds = time.time() - t0

        def run_case(entry, case_dir):
            return run_image(
                tokenizer,
                model,
                torch_backend,
                entry["image"],
                case_dir,
                temperature=float(entry.get("temperature", 0.0)),
                size=size,
                max_new_tokens=entry.get("max_new_tokens") or max_new,
                progress_every=0,
                load_seconds=load_seconds,
            )

    rows = []
    for entry in entries:
        name = entry["name"]
        print(f"[run] {name}", flush=True)
        case_dir = out_root / name
        stats = run_case(entry, case_dir)

        metrics = None
        if args.eval and stats["svg_ok"]:
            try:
                from eval_metrics import evaluate_case

                metrics = evaluate_case(
                    entry["image"],
                    case_dir / "input_prepared.png",
                    case_dir / "output.svg",
                    case_dir / "render.png",
                    entry.get("expected_text", []),
                )
            except Exception as exc:  # noqa: BLE001 - report, do not abort the run
                metrics = {"render_ok": False, "error": f"{type(exc).__name__}: {exc}"}
            (case_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        row = {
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
            "render_ok": metrics.get("render_ok") if metrics else None,
            "ssim": metrics.get("ssim") if metrics else None,
            "edge_score": metrics.get("edge_score") if metrics else None,
            "color_score": metrics.get("color_score") if metrics else None,
            "text_score": metrics.get("text_score") if metrics else None,
        }
        rows.append(row)
        status = "ok" if row["svg_ok"] and row["render_ok"] is not False else "FAIL"
        detail = ""
        if metrics and metrics.get("ssim") is not None:
            detail = f"  ssim={row['ssim']:.3f} text={_fmt(row['text_score'])}"
        print(
            f"  {name:20s} {row['infer_seconds']:8.2f}s  "
            f"{_fmt(row['svg_kb'], 1):>6}KB  {status}{detail}",
            flush=True,
        )

    summary = {
        "backend": backend_desc,
        "load_seconds": round(load_seconds, 2),
        "manifest": str(manifest_path),
        "eval": args.eval,
        "rows": rows,
    }
    if args.baseline:
        regressions = compare_baseline(rows, args.baseline)
        summary["baseline"] = args.baseline
        summary["regressions"] = regressions

    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path = Path(args.report) if args.report else out_root / "report.md"
    write_report(summary, report_path)
    print(f"[report] {report_path}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.fail_on_regression and summary.get("regressions"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
