# Unlimited-SVG Portable

[![Unit tests](https://github.com/aaronshan/unlimited-svg-portable/actions/workflows/tests.yml/badge.svg)](https://github.com/aaronshan/unlimited-svg-portable/actions/workflows/tests.yml)
**English** | [简体中文](README.zh-CN.md)

An unofficial, cross-platform runtime for [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG). It turns a raster image into a complete SVG with a 3.34B-parameter MoE model, and adds the pieces needed to run it outside the official CUDA environment: Apple Silicon backends, a unified CLI, low-memory profiles, an HTTP/SSE service, and a reproducible quality benchmark.

> This project is not affiliated with, endorsed by, or supported by Baidu. Model weights are **not** redistributed here. `setup.sh` downloads them from the official source and verifies the SHA-256 checksum.

## At a glance

| Item | Value |
| --- | --- |
| Model | 3.34B-parameter MoE, about 0.5B active parameters |
| Weights | BF16 safetensors, 6.67 GB |
| Input | 2048 × 2048, letterboxed; 1024 visual tokens |
| Output | Complete SVG (`path`, `text`, `g`, gradients, patterns, …) |
| Verified runtime | macOS on Apple Silicon: PyTorch MPS and MLX |
| Other runtime paths | CUDA is wired but not verified here; CPU works but is very slow |
| Interfaces | CLI, FastAPI + JSON, SSE streaming, benchmark harness |
| License | MIT (see [LICENSE](./LICENSE)) |

Verified machine: Apple M4 Pro, 24 GB unified memory, macOS 27.2.1.

## Why this port

The upstream project targets x86-64 Linux with an NVIDIA BF16 GPU and uses CUDA-specific device handling. This repository keeps the model and its behavior, while making the runtime portable and observable:

- **PyTorch MPS backend** with device-aware dtype, autocast, and attention policy.
- **MLX backend** for Apple GPUs, with the upstream `mlx-vlm` differences patched and parity-checked against PyTorch.
- **One CLI** for both runtimes: `run.py --backend auto|torch|mlx`.
- **Profiles** for full-quality and memory-constrained runs.
- **FastAPI service** with JSON and SSE endpoints, plus a small browser UI.
- **Benchmark harness** with SSIM, edge, color, text-hit, latency, and regression baselines.
- **Mobile assessment** covering iPad, iPhone, and Android trade-offs.

## Status

| Target | Status | Notes |
| --- | --- | --- |
| PyTorch + MPS | Verified | Produces valid SVG; peak runtime memory about 14.2 GB |
| MLX | Verified | About 2.8× faster decoding than MPS; peak runtime memory about 13.2 GB |
| FastAPI + SSE | Verified | JSON and streaming endpoints share one serialized model instance |
| PyTorch + CUDA | Wired, unverified | Requires an NVIDIA GPU and a CUDA-enabled PyTorch install |
| CPU | Supported, very slow | Requires `--allow-slow`; intended for inspection only |
| Quantization (INT8/INT4) | Not implemented | Required before 8–16 GB mobile targets are realistic |
| Mobile app | Not implemented | Feasibility study only; see [docs/MOBILE.md](./docs/MOBILE.md) |

## Requirements

- macOS on Apple Silicon for the verified path. The CUDA path is untested on this machine.
- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- 24 GB unified memory recommended for the `default` profile. On a 16 GB machine, start with `--profile low-mem`.
- About 13.4 GB free disk space during the first download, then about 6.7 GB for the weights.
- Optional: Chrome and Playwright for SVG rendering and benchmark metrics.

## Installation

### PyTorch / MPS

```bash
git clone https://github.com/aaronshan/unlimited-svg-portable.git
cd unlimited-svg-portable
./setup.sh
```

`setup.sh` downloads the official model definition files and the 6.67 GB safetensors checkpoint from ModelScope, verifies the checkpoint SHA-256, creates `.venv`, installs the pinned PyTorch stack, and applies `patch_model.py`.

### MLX

Run this **after** `setup.sh`; the MLX environment reuses the downloaded weights.

```bash
./setup_mlx.sh
```

`setup_mlx.sh` creates a separate `.venv-mlx`, installs `mlx`, `mlx-lm`, and `mlx-vlm 0.3.5`, applies `mlx_patch.py`, and installs the service/benchmark dependencies.

The two environments are intentionally separate. Do not install MLX into `.venv` or PyTorch into `.venv-mlx`. If you update `mlx-vlm` or pull new patch code, re-apply the patches:

```bash
.venv-mlx/bin/python mlx_patch.py
```

### Development and benchmark dependencies

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -r requirements-bench.txt
```

## Quick start

### Torch / MPS

```bash
# Geometry and text: deterministic, greedy decoding
.venv/bin/python run.py \
  --image testdata/shapes_text.png \
  --out outputs/shapes \
  --backend torch

# Chart
.venv/bin/python run.py \
  --image testdata/bar_chart.png \
  --out outputs/chart \
  --backend torch

# Natural photo: the upstream recommendation is 0.5–0.8
.venv/bin/python run.py \
  --image testdata/photo.jpg \
  --out outputs/photo \
  --backend torch \
  --temperature 0.6

# 16 GB / low-memory profile
.venv/bin/python run.py \
  --image testdata/bar_chart.png \
  --out outputs/lowmem \
  --backend torch \
  --profile low-mem
```

### MLX

```bash
.venv-mlx/bin/python run.py \
  --image testdata/bar_chart.png \
  --out outputs/mlx-chart \
  --backend mlx
```

With `--backend auto`, the CLI chooses MLX when the **current** Python environment has a usable MLX install, otherwise PyTorch. In practice, `.venv` resolves to torch and `.venv-mlx` resolves to MLX.

`run_mps.py` remains as a compatibility entry point and is equivalent to `run.py --device mps`.

### Output files

Every run writes:

| File | Contents |
| --- | --- |
| `output.svg` | The extracted, XML-valid SVG |
| `raw.txt` | Raw model output, including any text outside `<svg>` |
| `stats.json` | Backend, timings, token counts, SVG statistics, memory data |
| `input_prepared.png` | The letterboxed 2048 × 2048 input actually sent to the model |

Use `render_compare.py` to render the SVG with Chrome and create a side-by-side PNG. This is optional and is not needed for inference.

## Runtime modes

### Backends

| `--backend` | Environment | Device | Status |
| --- | --- | --- | --- |
| `auto` | Either | Picks MLX if importable, otherwise torch | Verified |
| `torch` | `.venv` | CUDA, MPS, or CPU | MPS verified; CUDA unverified |
| `mlx` | `.venv-mlx` | Apple GPU | Verified |

### PyTorch device policy

| `--device` | dtype (`auto`) | autocast | attention (`auto`) | Status |
| --- | --- | --- | --- | --- |
| `cuda` | bf16 | enabled | eager | Wired, not tested here |
| `mps` | bf16 | **disabled** | eager | Verified |
| `cpu` | fp32 | disabled | eager | Very slow; needs `--allow-slow` |

`--attention` also accepts `sdpa` and `flash_attention_2`. `flash_attention_2` is CUDA-only and requires the `flash-attn` package.

### Profiles

| `--profile` | Input size | `max_new_tokens` | Intended use |
| --- | ---: | ---: | --- |
| `default` | 2048 | 30000 | Official-quality setting |
| `low-mem` | 1024 | 8192 | 16 GB machines and small-memory experiments |
| `compat` | 2048 | 30000 | Forces eager attention and disables autocast |

`low-mem` reduces memory use but can degrade text and fine geometry. For quality-sensitive output, keep `default`.

Explicit overrides are available for `--dtype bf16|fp16|fp32`, `--attention eager|sdpa|flash_attention_2`, `--size`, and `--max-new-tokens`.

## Serving

### Start the service

For the torch backend, install the service dependencies once:

```bash
uv pip install --python .venv/bin/python -r requirements-serve.txt
```

Start a local server:

```bash
# PyTorch / MPS
.venv/bin/python serve.py --host 127.0.0.1 --port 8000 --backend torch

# MLX
.venv-mlx/bin/python serve.py --host 127.0.0.1 --port 8001 --backend mlx
```

Open `http://127.0.0.1:8000/` for the upload and streaming UI, or `http://127.0.0.1:8000/docs` for the generated API documentation.

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness and model-load status |
| `GET` | `/v1/backend` | Backend description and endpoint list |
| `POST` | `/v1/svg` | Upload an image; return JSON with the SVG and stats |
| `POST` | `/v1/svg/stream` | Upload an image; stream `start`, `token`, and `done` events over SSE |
| `GET` | `/` | Browser UI |
| `GET` | `/docs` | FastAPI OpenAPI UI |

### Request examples

```bash
# Complete SVG as JSON
curl -F "file=@testdata/bar_chart.png" \
  -F "max_new_tokens=2000" \
  http://127.0.0.1:8000/v1/svg

# SSE stream
curl -N -F "file=@testdata/bar_chart.png" \
  -F "max_new_tokens=2000" \
  http://127.0.0.1:8000/v1/svg/stream
```

The SSE stream emits `start`, zero or more `token` events, then `done` or `error`. Keep-alive comments may be inserted while the model is computing.

Operational defaults:

- The server binds to `127.0.0.1` and handles one request at a time. This avoids concurrent MPS/MLX memory pressure.
- Uploads are limited to 25 MB by default (`--max-upload-mb`).
- Set `--api-key` or `SVG_API_KEY` to require an `X-API-Key` header.

## Benchmark and measured quality

### Run the benchmark

```bash
# Quality metrics and rendering require Playwright + Chrome
uv pip install --python .venv/bin/python -r requirements-bench.txt

# Fast subset on the torch backend
.venv/bin/python bench.py \
  --backend torch \
  --manifest benchmark/manifest.json \
  --out outputs/bench \
  --limit 2 \
  --eval

# Full suite on MLX
.venv-mlx/bin/python bench.py \
  --backend mlx \
  --manifest benchmark/manifest.json \
  --out outputs/bench-mlx \
  --eval
```

Results are written to `<out>/<name>/`, with `summary.json` and `report.md` at the top level.

To compare against the recorded M4 Pro baseline:

```bash
.venv/bin/python bench.py \
  --out outputs/bench-new \
  --eval \
  --baseline benchmark/baselines/m4pro-24gb.json \
  --fail-on-regression
```

A run fails the regression gate when the SVG is missing/invalid, SSIM drops by more than 0.02, or text hit rate drops by more than 0.05. Timing changes are reported but do not fail the run.

### Metrics

| Metric | Meaning |
| --- | --- |
| `ssim` | Windowed grayscale SSIM on the content box; padding is excluded |
| `edge_score` | Edge-magnitude correlation; reflects geometry and layout |
| `color_score` | Mean-color closeness plus per-channel histogram intersection |
| `text_score` | Fraction of `expected_text` strings found in SVG `<text>` elements |
| `ttft_seconds` | Vision encoding plus prefill time to the first token |
| `generated_tokens` | Number of decoded tokens |
| `infer_seconds` | End-to-end inference time |

See [benchmark/README.md](./benchmark/README.md) for manifest format and baseline details.

### Representative results

Measured on the verified M4 Pro / 24 GB machine. Timings vary with thermal state, disk pressure, and first-run Metal kernel compilation; quality metrics are more stable for greedy decoding.

| Case | MPS SSIM / text | MLX SSIM / text | MPS time | MLX time |
| --- | ---: | ---: | ---: | ---: |
| `shapes_text` | 0.819 / 1.000 | 0.809 / 1.000 | 14.2 s | 8.1 s |
| `bar_chart` | 0.847 / 1.000 | **0.903 / 1.000** | 17.0 s | 6.5 s |
| `photo` | 0.230 / — | **0.243 / —** | 408.6 s | 142.1 s |

For the two structured cases, decode throughput is roughly 45–47 tok/s on MPS and 133–146 tok/s on MLX; the photo case is slower. Peak runtime memory is about 14.16 GB on MPS and 13.19 GB on MLX; the transient load peak is about 18.6 GB because the model is initialized before the original weight buffer is released.

### MLX parity

After five `mlx-vlm` fixes, the MLX visual path is numerically close to the PyTorch reference on the same prepared image and prompt:

| Stage | Cosine similarity |
| --- | ---: |
| SAM output | 0.99993 |
| CLIP embeddings | 0.99994 |
| CLIP final layer | 0.9964 |
| Projector | 0.9969 |
| First-step logits | 0.9977 |
| First-step top-5 overlap | 5/5 |

The remaining difference is bf16 accumulation across 24 CLIP layers, not a structural mismatch: when a PyTorch layer output is fed into the corresponding MLX layer in isolation, every layer scores at least 0.9994. Details and reproduction commands are in [docs/MLX-SPIKE.md](./docs/MLX-SPIKE.md).

## Mobile

The practical target is an **M-series iPad with 16 GB** using MLX Swift and a 4-bit model. An 8 GB iPhone is only suitable for `low-mem` research, and Android is deferred because there is no MLX path and the custom SAM + CLIP vision tower is poorly supported by existing GGUF/ONNX stacks.

See [docs/MOBILE.md](./docs/MOBILE.md) for memory estimates, KV-cache sizing, and the recommended validation order.

## Testing

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests cover backend selection, patch idempotency, profile resolution, SVG extraction/validation, evaluation metrics, and the HTTP service. They do **not** load the 6.67 GB checkpoint. CI runs the unit suite on Ubuntu CPU.

## Project layout

| Area | Paths |
| --- | --- |
| Entry points | [`run.py`](./run.py), [`run_mps.py`](./run_mps.py), [`serve.py`](./serve.py) |
| Torch runtime | [`engine.py`](./engine.py), [`backend.py`](./backend.py), [`profiles.py`](./profiles.py), [`patch_model.py`](./patch_model.py) |
| MLX runtime | [`mlx_engine.py`](./mlx_engine.py), [`mlx_patch.py`](./mlx_patch.py) |
| SVG utilities | [`svg_utils.py`](./svg_utils.py) |
| Service UI | [`web/index.html`](./web/index.html) |
| Evaluation | [`bench.py`](./bench.py), [`eval_metrics.py`](./eval_metrics.py), [`benchmark/`](./benchmark/) |
| Tests | [`tests/`](./tests/) |
| Documentation | [`README.md`](./README.md), [`README.zh-CN.md`](./README.zh-CN.md), [`docs/`](./docs/), [`REPORT-v1.md`](./REPORT-v1.md) |
| Test images | [`testdata/`](./testdata/) |
| Local-only artifacts | `model/`, `model_code/`, `repo/`, `outputs/`, `runs/` (not committed) |

## Limitations and operational notes

1. **Do not enable bf16 autocast on MPS.** It causes early EOS after about 12 tokens. The backend disables it automatically.
2. **The checkpoint has no safetensors metadata.** The loader falls back to a full `state_dict`; it releases that buffer and runs garbage collection immediately to avoid an extra 6.7 GB of memory use and swap pressure.
3. **CUDA is not verified here.** The device policy exists, but this repository was validated on Apple Silicon only. ROCm and XPU are not implemented.
4. **The model is BF16-only.** Quantization, KV-cache limits, and mobile runtimes are future work.
5. **One request at a time.** The service serializes inference; there is no batching or multi-tenant queue.
6. **`trust_remote_code=True`.** The model definition is Python code from the upstream checkpoint. Review and pin the upstream revision if this matters for your deployment.
7. **Photos are stylized reconstructions.** Use `--temperature 0.5–0.8` for natural images; keep greedy decoding for charts and text.
8. **`low-mem` is a trade-off.** It is useful on 16 GB machines, but text and small details can disappear.

## Documentation

Detailed design notes are currently written in Chinese:

| Document | Contents |
| --- | --- |
| [REPORT-v1.md](./REPORT-v1.md) | First MPS deployment and measurement report |
| [docs/BACKENDS.md](./docs/BACKENDS.md) | Torch backend policy and how to add a device |
| [docs/MLX-SPIKE.md](./docs/MLX-SPIKE.md) | MLX architecture mapping, patches, and parity results |
| [docs/MOBILE.md](./docs/MOBILE.md) | iPad/iPhone/Android feasibility and resource estimates |
| [benchmark/README.md](./benchmark/README.md) | Benchmark manifest, metrics, and baselines |

## License and attribution

This repository is MIT-licensed; see [LICENSE](./LICENSE) and [NOTICE](./NOTICE).

- Upstream code: [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG), pinned at `7dca319d1a34bf09476d76dbb88163508fcc9793`.
- Official weights: [Hugging Face](https://huggingface.co/baidu/Unlimited-SVG) / [ModelScope](https://modelscope.cn/models/baidu/Unlimited-SVG).
- The portable adaptations are unofficial and are not endorsed by Baidu.
