# Benchmark

`bench.py` runs a manifest of images, optionally renders the generated SVG and
computes quality metrics. Results are written to `<out>/<name>/` with a summary
in `<out>/summary.json` and a Markdown table in `<out>/report.md`.

## Manifest

```json
[
  {
    "name": "bar_chart",
    "image": "testdata/bar_chart.png",
    "temperature": 0.0,
    "expected_text": ["Quarterly Revenue (M USD)", "Q1", "120"]
  }
]
```

- `temperature` defaults to 0.0.
- `expected_text` is optional; when empty, `text_score` is `null`.
- Keep test images small and license-clean when adding new cases.

## Metrics

| Metric | Meaning |
| --- | --- |
| `ssim` | Windowed SSIM on grayscale, computed on the content box (letterbox padding excluded) |
| `edge_score` | Correlation of Sobel-like edge magnitudes; geometry/layout similarity |
| `color_score` | Mean-color closeness + per-channel histogram intersection |
| `text_score` | Fraction of `expected_text` strings found in SVG `<text>` elements |
| `ttft_seconds` | Vision encoding + prefill time to first generated token |
| `generated_tokens` | Number of decoded tokens |
| `infer_seconds` | End-to-end inference time |

`ssim`, `edge_score` and `color_score` are in `[0, 1]`; higher is better.
Metrics compare the prepared input (`input_prepared.png`) with the rendered SVG
on the aspect-fit content box.

## Run

```bash
# Render + metrics need Playwright and a Chrome binary
uv pip install --python .venv/bin/python -r requirements-bench.txt

# Fast subset
.venv/bin/python bench.py --manifest benchmark/manifest.json \
  --out outputs/bench --limit 2 --eval

# Full suite (photo takes several minutes)
.venv/bin/python bench.py --manifest benchmark/manifest.json \
  --out outputs/bench --eval
```

## Baseline regression

Reference baselines measured on Apple M4 Pro / 24GB:

- `benchmark/baselines/m4pro-24gb.json` — default profile (2048)
- `benchmark/baselines/m4pro-24gb-lowmem.json` — low-mem profile (1024)

Timings vary with disk/thermal state; SSIM/text are stable for greedy decoding.

### Profile comparison

| profile | shapes SSIM | shapes text | chart SSIM | chart text |
| --- | ---: | ---: | ---: | ---: |
| default (2048) | 0.819 | 1.000 | 0.847 | 1.000 |
| low-mem (1024) | 0.692 | 0.500 | 0.779 | 1.000 |

`low-mem` halves the input resolution and caps decoding at 8192 tokens. It is
useful on 16GB machines, but text and fine geometry can degrade; keep `default`
for quality-sensitive output.

```bash
# 1) Record a baseline
.venv/bin/python bench.py --out outputs/bench_baseline --eval

# 2) Compare a later run against it
.venv/bin/python bench.py --out outputs/bench_new --eval \
  --baseline outputs/bench_baseline/summary.json \
  --fail-on-regression
```

Regressions are reported when:

- SVG is missing or invalid;
- `ssim` drops by more than 0.02;
- `text_score` drops by more than 0.05.

Timing deltas are reported but do not fail the run.

## Notes

- `expected_text` matching is substring-based after casefolding/whitespace
  normalization; it checks SVG `<text>` elements, not OCR.
- If the model renders text as paths, `text_score` will be 0 and SSIM may still
  be high. That distinction is intentional.
- `render_svg()` uses system Chrome via `channel="chrome"` and falls back to
  Playwright's bundled browser if available.
