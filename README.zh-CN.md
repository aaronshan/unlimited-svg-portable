# Unlimited-SVG Portable

[![单元测试](https://github.com/aaronshan/unlimited-svg-portable/actions/workflows/tests.yml/badge.svg)](https://github.com/aaronshan/unlimited-svg-portable/actions/workflows/tests.yml)
[English](README.md) | **简体中文**

[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) 的非官方跨平台运行时。模型本身是一个 3.34B 参数的 MoE 图像转 SVG 模型；本仓库补齐了在官方 CUDA 环境之外运行所需的工程能力：Apple Silicon backend、统一 CLI、低显存档、HTTP/SSE 服务，以及可复现的质量 benchmark。

> 本项目与百度无隶属或背书关系。仓库**不直接分发模型权重**；`setup.sh` 会从官方来源下载权重并校验 SHA-256。

## 项目概览

| 项目 | 说明 |
| --- | --- |
| 模型 | 3.34B 参数 MoE，每 token 约 0.5B 激活参数 |
| 权重 | BF16 safetensors，6.67 GB |
| 输入 | 2048 × 2048，补灰边；1024 个视觉 token |
| 输出 | 完整 SVG（`path`、`text`、`g`、渐变、pattern 等） |
| 已验证环境 | Apple Silicon macOS：PyTorch MPS 与 MLX |
| 其他运行路径 | CUDA 已接入但未在本机验证；CPU 可运行但极慢 |
| 接口 | CLI、FastAPI + JSON、SSE 流式输出、benchmark |
| 许可证 | MIT，见 [LICENSE](./LICENSE) |

验证机器：Apple M4 Pro / 24 GB 统一内存 / macOS 27.2.1。

## 这个仓库解决什么问题

官方实现面向 x86-64 Linux + NVIDIA BF16 GPU，模型代码中存在 CUDA 设备硬编码。本仓库保留模型行为，同时把运行、服务和评测拆成可维护的模块：

- **PyTorch MPS backend**：按设备选择 dtype、autocast 和 attention 策略。
- **MLX backend**：在 Apple GPU 上运行，并修复 `mlx-vlm` 的 DeepSeek-OCR 实现差异，和 PyTorch 做数值对齐。
- **统一 CLI**：`run.py --backend auto|torch|mlx`。
- **Profile**：全质量配置和低显存配置。
- **FastAPI 服务**：JSON 和 SSE 两种接口，附带浏览器上传/预览页面。
- **Benchmark**：SSIM、边缘、颜色、文字命中率、时延和回归基线。
- **移动端评估**：iPad、iPhone、Android 的可行性与资源估算。

## 当前状态

| 目标 | 状态 | 说明 |
| --- | --- | --- |
| PyTorch + MPS | 已验证 | 可生成合法 SVG；运行峰值约 14.2 GB |
| MLX | 已验证 | 解码约为 MPS 的 2.8 倍；运行峰值约 13.2 GB |
| FastAPI + SSE | 已验证 | JSON 和流式接口共用同一个串行模型实例 |
| PyTorch + CUDA | 已接入，未验证 | 需要 NVIDIA GPU 和 CUDA 版 PyTorch |
| CPU | 可运行，极慢 | 必须加 `--allow-slow`，只适合检查流程 |
| 量化（INT8/INT4） | 未实现 | 8–16 GB 移动端目标的前置工作 |
| 移动端 App | 未实现 | 目前只有可行性评估，见 [docs/MOBILE.md](./docs/MOBILE.md) |

## 环境要求

- 已验证路径：Apple Silicon macOS。CUDA 路径未在本机验证。
- Python 3.12 和 [uv](https://docs.astral.sh/uv/)。
- `default` profile 建议 24 GB 统一内存；16 GB 机器请先用 `--profile low-mem`。
- 首次下载需要约 13.4 GB 空闲磁盘，完成后权重约占 6.7 GB。
- 可选：Chrome + Playwright，用于 SVG 渲染和 benchmark 质量指标。

## 安装

### PyTorch / MPS

```bash
git clone https://github.com/aaronshan/unlimited-svg-portable.git
cd unlimited-svg-portable
./setup.sh
```

`setup.sh` 会从 ModelScope 下载官方模型定义文件和 6.67 GB safetensors 权重，校验 SHA-256，创建 `.venv`，安装锁定版本的 PyTorch 依赖，并执行 `patch_model.py`。

### MLX

先完成 `setup.sh`，MLX 环境会复用已下载的权重。

```bash
./setup_mlx.sh
```

`setup_mlx.sh` 会创建独立的 `.venv-mlx`，安装 `mlx`、`mlx-lm`、`mlx-vlm 0.3.5`，执行 `mlx_patch.py`，并安装服务/benchmark 依赖。

两个环境是刻意隔离的：不要把 MLX 装进 `.venv`，也不要把 PyTorch 装进 `.venv-mlx`。升级 `mlx-vlm` 或拉取新的补丁代码后，需要重新打补丁：

```bash
.venv-mlx/bin/python mlx_patch.py
```

### 开发与评测依赖

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -r requirements-bench.txt
```

## 快速开始

### Torch / MPS

```bash
# 几何图和文字：确定性贪心解码
.venv/bin/python run.py \
  --image testdata/shapes_text.png \
  --out outputs/shapes \
  --backend torch

# 柱状图
.venv/bin/python run.py \
  --image testdata/bar_chart.png \
  --out outputs/chart \
  --backend torch

# 自然照片：官方建议 temperature 0.5–0.8
.venv/bin/python run.py \
  --image testdata/photo.jpg \
  --out outputs/photo \
  --backend torch \
  --temperature 0.6

# 16 GB / 低显存档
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

`--backend auto` 会根据**当前 Python 环境**是否可用 MLX 来选择：可用则选 MLX，否则选 PyTorch。实际使用时，`.venv` 会走 torch，`.venv-mlx` 会走 MLX。

`run_mps.py` 保留为兼容入口，等价于 `run.py --device mps`。

### 输出文件

每次运行会写入：

| 文件 | 内容 |
| --- | --- |
| `output.svg` | 提取出的、XML 合法的 SVG |
| `raw.txt` | 模型原始输出，包括 `<svg>` 之外的文本 |
| `stats.json` | Backend、耗时、token 数、SVG 统计、内存信息 |
| `input_prepared.png` | 实际送入模型的 2048 × 2048 补边输入 |

可选用 `render_compare.py` 调用 Chrome 渲染 SVG 并生成并排对比图；它不属于推理依赖。

## 运行模式

### Backend

| `--backend` | 运行环境 | 设备 | 状态 |
| --- | --- | --- | --- |
| `auto` | 任一环境 | 有可用 MLX 则选 MLX，否则选 torch | 已验证 |
| `torch` | `.venv` | CUDA、MPS 或 CPU | MPS 已验证；CUDA 未验证 |
| `mlx` | `.venv-mlx` | Apple GPU | 已验证 |

### PyTorch 设备策略

| `--device` | dtype（auto） | autocast | attention（auto） | 状态 |
| --- | --- | --- | --- | --- |
| `cuda` | bf16 | 开启 | eager | 已接入，本机未测试 |
| `mps` | bf16 | **关闭** | eager | 已验证 |
| `cpu` | fp32 | 关闭 | eager | 极慢，必须加 `--allow-slow` |

`--attention` 还支持 `sdpa` 和 `flash_attention_2`。`flash_attention_2` 仅限 CUDA，并且需要安装 `flash-attn`。

### Profile

| `--profile` | 输入尺寸 | `max_new_tokens` | 用途 |
| --- | ---: | ---: | --- |
| `default` | 2048 | 30000 | 官方推荐质量 |
| `low-mem` | 1024 | 8192 | 16 GB 机器和小内存实验 |
| `compat` | 2048 | 30000 | 强制 eager attention 并关闭 autocast |

`low-mem` 能降低内存占用，但文字和精细几何可能退化。质量敏感场景请保持 `default`。

可显式覆盖：`--dtype bf16|fp16|fp32`、`--attention eager|sdpa|flash_attention_2`、`--size`、`--max-new-tokens`。

## 服务化

### 启动服务

torch backend 需要先安装服务依赖：

```bash
uv pip install --python .venv/bin/python -r requirements-serve.txt
```

启动本地服务：

```bash
# PyTorch / MPS
.venv/bin/python serve.py --host 127.0.0.1 --port 8000 --backend torch

# MLX
.venv-mlx/bin/python serve.py --host 127.0.0.1 --port 8001 --backend mlx
```

浏览器打开 `http://127.0.0.1:8000/` 使用上传和流式预览页面；API 文档在 `http://127.0.0.1:8000/docs`。

### 端点

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/healthz` | 存活检查与模型加载状态 |
| `GET` | `/v1/backend` | Backend 描述和端点列表 |
| `POST` | `/v1/svg` | 上传图片，返回 JSON（SVG + 统计） |
| `POST` | `/v1/svg/stream` | 上传图片，通过 SSE 返回 `start`、`token`、`done` |
| `GET` | `/` | 浏览器 UI |
| `GET` | `/docs` | FastAPI OpenAPI 页面 |

### 请求示例

```bash
# 一次返回完整 SVG
curl -F "file=@testdata/bar_chart.png" \
  -F "max_new_tokens=2000" \
  http://127.0.0.1:8000/v1/svg

# SSE 流式返回
curl -N -F "file=@testdata/bar_chart.png" \
  -F "max_new_tokens=2000" \
  http://127.0.0.1:8000/v1/svg/stream
```

SSE 事件顺序为 `start` → 若干 `token` → `done` 或 `error`；模型计算期间可能插入 keep-alive 注释。

运行约定：

- 默认绑定 `127.0.0.1`，单请求串行执行，避免 MPS/MLX 并发导致内存压力。
- 默认上传上限 25 MB，可用 `--max-upload-mb` 调整。
- 设置 `--api-key` 或 `SVG_API_KEY` 后，请求需要携带 `X-API-Key`。

## Benchmark 与实测

### 运行 benchmark

```bash
# 质量指标和渲染依赖 Playwright + Chrome
uv pip install --python .venv/bin/python -r requirements-bench.txt

# torch backend 快速子集
.venv/bin/python bench.py \
  --backend torch \
  --manifest benchmark/manifest.json \
  --out outputs/bench \
  --limit 2 \
  --eval

# MLX 全量
.venv-mlx/bin/python bench.py \
  --backend mlx \
  --manifest benchmark/manifest.json \
  --out outputs/bench-mlx \
  --eval
```

每个用例的结果在 `<out>/<name>/`，汇总在 `<out>/summary.json`，Markdown 报告在 `<out>/report.md`。

与 M4 Pro 基线对比：

```bash
.venv/bin/python bench.py \
  --out outputs/bench-new \
  --eval \
  --baseline benchmark/baselines/m4pro-24gb.json \
  --fail-on-regression
```

满足以下任一条件会触发回归失败：SVG 缺失或非法；SSIM 下降超过 0.02；文字命中率下降超过 0.05。时延变化只报告，不触发失败。

### 指标

| 指标 | 含义 |
| --- | --- |
| `ssim` | 内容区域灰度 SSIM，已去掉补边 |
| `edge_score` | 边缘幅值相关性，反映几何和布局 |
| `color_score` | 均值色接近度 + 各通道直方图交集 |
| `text_score` | `expected_text` 在 SVG `<text>` 中的命中率 |
| `ttft_seconds` | 视觉编码 + prefill 到首 token 的耗时 |
| `generated_tokens` | 生成的 token 数 |
| `infer_seconds` | 端到端推理耗时 |

manifest 格式和基线说明见 [benchmark/README.md](./benchmark/README.md)。

### 代表性结果

以下数据来自已验证的 M4 Pro / 24 GB 机器。时延会受热节流、磁盘压力和首次 Metal kernel 编译影响；贪心解码下的质量指标更稳定。

| 用例 | MPS SSIM / 文字 | MLX SSIM / 文字 | MPS 耗时 | MLX 耗时 |
| --- | ---: | ---: | ---: | ---: |
| `shapes_text` | 0.819 / 1.000 | 0.809 / 1.000 | 14.2 s | 8.1 s |
| `bar_chart` | 0.847 / 1.000 | **0.903 / 1.000** | 17.0 s | 6.5 s |
| `photo` | 0.230 / — | **0.243 / —** | 408.6 s | 142.1 s |

两个结构化用例中，MPS 解码约 45–47 tok/s，MLX 约 133–146 tok/s；照片用例会慢一些。运行峰值约 14.16 GB（MPS）和 13.19 GB（MLX）；加载阶段瞬时峰值约 18.6 GB，因为模型随机初始化与原始权重会短暂同时存在。

### MLX 对齐情况

修复 5 处 `mlx-vlm` 实现差异后，MLX 视觉路径在同一张预处理图、同一 prompt 下与 PyTorch 参考结果接近：

| 阶段 | Cosine 相似度 |
| --- | ---: |
| SAM 输出 | 0.99993 |
| CLIP embeddings | 0.99994 |
| CLIP 最终层 | 0.9964 |
| Projector | 0.9969 |
| 首步 logits | 0.9977 |
| 首步 top-5 重叠 | 5/5 |

剩余差异来自 24 层 CLIP 的 bf16 累积误差，不是结构错误：把 PyTorch 上一层输出单独喂给对应的 MLX 层，24 层的单层 cosine 都 ≥ 0.9994。修复过程和复现命令见 [docs/MLX-SPIKE.md](./docs/MLX-SPIKE.md)。

## 移动端

现实目标优先是 **M 系列 16 GB iPad**，使用 MLX Swift + 4-bit 模型。8 GB iPhone 只适合做 `low-mem` 研究；Android 暂缓，因为目前没有 MLX 路径，现有 GGUF/ONNX 生态对自定义 SAM + CLIP 视觉塔支持不足。

内存估算、KV cache 计算和推荐验证顺序见 [docs/MOBILE.md](./docs/MOBILE.md)。

## 测试

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
```

测试覆盖 backend 选择、补丁幂等性、profile 解析、SVG 提取/合法性、评测指标和 HTTP 服务；**不会加载 6.67 GB 权重**。CI 在 Ubuntu CPU 环境运行单元测试。

## 项目结构

| 区域 | 路径 |
| --- | --- |
| 入口 | [`run.py`](./run.py)、[`run_mps.py`](./run_mps.py)、[`serve.py`](./serve.py) |
| Torch 运行时 | [`engine.py`](./engine.py)、[`backend.py`](./backend.py)、[`profiles.py`](./profiles.py)、[`patch_model.py`](./patch_model.py) |
| MLX 运行时 | [`mlx_engine.py`](./mlx_engine.py)、[`mlx_patch.py`](./mlx_patch.py) |
| SVG 工具 | [`svg_utils.py`](./svg_utils.py) |
| 服务页面 | [`web/index.html`](./web/index.html) |
| 评测 | [`bench.py`](./bench.py)、[`eval_metrics.py`](./eval_metrics.py)、[`benchmark/`](./benchmark/) |
| 测试 | [`tests/`](./tests/) |
| 文档 | [`README.md`](./README.md)、[`README.zh-CN.md`](./README.zh-CN.md)、[`docs/`](./docs/)、[`REPORT-v1.md`](./REPORT-v1.md) |
| 测试图片 | [`testdata/`](./testdata/) |
| 本地生成、不提交 | `model/`、`model_code/`、`repo/`、`outputs/`、`runs/` |

## 限制与注意事项

1. **MPS 下不要开启 bf16 autocast**。开启后模型约 12 个 token 就提前 EOS；backend 已自动关闭。
2. **checkpoint 没有 safetensors metadata**。加载器会退化为全量 `state_dict`，随后立即释放并执行 GC，避免额外 6.7 GB 常驻和 swap 压力。
3. **CUDA 未在本机验证**。设备策略已接入，但当前只在 Apple Silicon 上实测；ROCm 和 XPU 未实现。
4. **目前仅支持 BF16**。量化、KV cache 上限和移动端运行时都属于后续工作。
5. **服务单请求串行**。没有 batching 或多租户队列。
6. **使用 `trust_remote_code=True`**。模型定义来自上游 checkpoint 的 Python 代码；如用于生产，请审阅并固定上游 revision。
7. **照片是风格化重建**。自然图像建议 `--temperature 0.5–0.8`；图表和文字保持贪心解码。
8. **`low-mem` 是质量换内存**。16 GB 机器可用，但文字和小细节可能丢失。

## 文档

详细设计文档目前以中文为主：

| 文档 | 内容 |
| --- | --- |
| [REPORT-v1.md](./REPORT-v1.md) | 首次 MPS 部署与实测报告 |
| [docs/BACKENDS.md](./docs/BACKENDS.md) | Torch backend 策略与新增设备的方法 |
| [docs/MLX-SPIKE.md](./docs/MLX-SPIKE.md) | MLX 架构映射、补丁和对齐结果 |
| [docs/MOBILE.md](./docs/MOBILE.md) | iPad/iPhone/Android 可行性与资源估算 |
| [benchmark/README.md](./benchmark/README.md) | Benchmark manifest、指标与基线 |

## 许可证与来源

本仓库使用 MIT 许可证，见 [LICENSE](./LICENSE) 和 [NOTICE](./NOTICE)。

- 上游代码：[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)，固定版本 `7dca319d1a34bf09476d76dbb88163508fcc9793`。
- 官方权重：[Hugging Face](https://huggingface.co/baidu/Unlimited-SVG) / [ModelScope](https://modelscope.cn/models/baidu/Unlimited-SVG)。
- 本仓库的跨平台改造为非官方实现，与百度无隶属或背书关系。
