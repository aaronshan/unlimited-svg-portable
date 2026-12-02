# unlimited-svg-portable

Unofficial cross-platform runtime for [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG). Current status: Apple Silicon (MPS) verified; CUDA / ROCm / XPU / quantization / serving are on the roadmap.

## 当前状态

把 [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) 从官方 CUDA 环境适配到 macOS MPS，并完成实测验证。

- 本机：Apple M4 Pro / 24GB / macOS 27.2.1
- 模型：3.34B MoE，BF16 权重 6.67GB
- MPS 可用；MLX 解码 130 tok/s；FastAPI + SSE 服务已实现
- 首次 MPS 验证记录见 [REPORT-v1.md](./REPORT-v1.md)；backend 设计见 [docs/BACKENDS.md](./docs/BACKENDS.md)

> 发布仓库不包含 6.7GB 权重、官方代码克隆和运行缓存；`setup.sh` 会自动下载并校验。

## 快速开始

```bash
git clone https://github.com/aaronshan/unlimited-svg-portable.git
cd unlimited-svg-portable

# 若尚未部署
./setup.sh

# 图表 / 几何图（贪心，自动选择 cuda > mps > cpu）
.venv/bin/python run.py --image testdata/bar_chart.png --out outputs/my_run --device auto

# 自然照片（官方建议 0.5–0.8）
.venv/bin/python run.py --image testdata/photo.jpg --out outputs/my_photo --temperature 0.6

# 低显存档：1024 输入 + 8192 token 上限
.venv/bin/python run.py --image testdata/bar_chart.png --out outputs/lowmem --profile low-mem

# MLX backend（Apple GPU，需先 ./setup_mlx.sh）
.venv-mlx/bin/python run.py --image testdata/bar_chart.png \
  --out outputs/mlx --backend mlx
```

`run_mps.py` 保留为兼容入口，等价于 `run.py --device mps`。

输出：`output.svg`、`raw.txt`、`stats.json`、`input_prepared.png`。

渲染对比（可选，需要 Playwright + Chrome）：

```bash
python render_compare.py
```

## 服务化

```bash
# torch / MPS 服务
uv pip install --python .venv/bin/python -r requirements-serve.txt
.venv/bin/python serve.py --host 127.0.0.1 --port 8000 --backend torch

# MLX 服务（独立环境）
./setup_mlx.sh
.venv-mlx/bin/python serve.py --host 127.0.0.1 --port 8001 --backend mlx

# 浏览器打开 http://127.0.0.1:8000/（含上传与流式预览）
# API 文档 http://127.0.0.1:8000/docs
```

```bash
# 完整 SVG
curl -F "file=@testdata/bar_chart.png" -F "max_new_tokens=2000" \
  http://127.0.0.1:8000/v1/svg

# SSE：start -> token* -> done | error
curl -N -F "file=@testdata/bar_chart.png" -F "max_new_tokens=2000" \
  http://127.0.0.1:8000/v1/svg/stream
```

- 端点：`/healthz`、`/v1/backend`、`/v1/svg`、`/v1/svg/stream`
- 默认绑定 `127.0.0.1`；单模型单请求串行，避免 MPS 并发内存问题
- 可选 `--api-key` / `SVG_API_KEY`，通过 `X-API-Key` 校验

## MLX

MLX 已产品化：正式入口是 `mlx_engine.py`，CLI 用 `run.py --backend mlx`，服务用 `serve.py --backend mlx`；`debug/mlx_spike.py` 保留为诊断脚本。安装：

```bash
./setup_mlx.sh
```

`mlx-vlm 0.3.5` 的 DeepSeek-OCR 实现与 Unlimited-SVG 架构、权重键匹配，同一张图的实测：

| | MPS | MLX |
| --- | ---: | ---: |
| TTFT | 4.6s | 4.87s |
| 解码 | 47.4 tok/s | **130.0 tok/s** |
| 端到端 | 14.2s | **8.6s** |
| 运行峰值 | 14.16GB | **13.19GB** |
| SSIM（shapes / chart / photo） | 0.819 / 0.847 / 0.230 | **0.818 / 0.898 / 0.228** |
| 文字命中 | 1.000 | **1.000** |

MLX 解码约为 MPS 的 2.8 倍，运行峰值更低；修复视觉分支、cache、SAM relative-position 和 CLIP position embedding 四处差异后，结构化图的端到端质量与 MPS 持平或更好。CLIP 最终层仍有 bf16 数值残差，详见 [docs/MLX-SPIKE.md](./docs/MLX-SPIKE.md)。

## 移动端

评估结论：**iPad（16GB）优先用 MLX Swift 试点；iPhone 8GB 只做 low-mem R&D；Android 暂缓**。详见 [docs/MOBILE.md](./docs/MOBILE.md)。

## Backend 与 Profile

| backend | 运行环境 | 说明 |
| --- | --- | --- |
| `torch` | `.venv` | MPS / CUDA / CPU，默认 |
| `mlx` | `.venv-mlx` | Apple GPU，BF16，需 `setup_mlx.sh` |

`--backend auto` 会根据当前环境是否安装 MLX 自动选择；两个环境的依赖不同，不能混用。

| device | dtype（auto） | autocast | attention（auto） | 状态 |
| --- | --- | --- | --- | --- |
| `cuda` | bf16 | 开启 | eager | 配置就绪，未在本机实测 |
| `mps` | bf16 | **关闭** | eager | 已验证 |
| `cpu` | fp32 | 关闭 | eager | 极慢，需 `--allow-slow` |

| profile | 输入尺寸 | max_new_tokens | 说明 |
| --- | --- | --- | --- |
| `default` | 2048 | 30000 | 官方推荐设置 |
| `low-mem` | 1024 | 8192 | 降低视觉/解码内存；实测 SSIM 下降 0.07–0.13，文字可能丢失 |
| `compat` | 2048 | 30000 | 强制 eager + 关闭 autocast |

可显式覆盖：`--dtype bf16|fp16|fp32`、`--attention eager|sdpa|flash_attention_2`、`--size`、`--max-new-tokens`。

## 测试

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
```

覆盖 backend 解析策略、补丁幂等性、SVG 提取/合法性与服务接口；不加载 6.7GB 权重。

## Benchmark / 评测

```bash
# 渲染与质量指标依赖（Playwright + 系统 Chrome）
uv pip install --python .venv/bin/python -r requirements-bench.txt

# 快速子集：耗时 + SVG 结构 + SSIM/边缘/颜色/文字
.venv/bin/python bench.py --manifest benchmark/manifest.json \
  --out outputs/bench --limit 2 --eval

# baseline 回归对比
.venv/bin/python bench.py --out outputs/bench_new --eval \
  --baseline benchmark/baselines/m4pro-24gb.json --fail-on-regression
```

结果写入 `outputs/bench/<name>/`，汇总在 `outputs/bench/summary.json`，Markdown 报告在 `outputs/bench/report.md`。

指标：

- `ssim`：内容区域灰度 SSIM（去掉灰边）
- `edge_score`：边缘相关性，反映几何/布局
- `color_score`：均值色 + 直方图相似度
- `text_score`：manifest 中 `expected_text` 在 SVG `<text>` 中的命中率
- `ttft_seconds` / `generated_tokens` / `infer_seconds`

详见 [benchmark/README.md](./benchmark/README.md)。

## 关键注意

1. **MPS 下不要开启 bf16 autocast**。开启时模型 12 个 token 就提前 EOS；backend 已按设备策略强制关闭。
2. 模型 checkpoint 的 safetensors 没有 metadata，需走全量 `state_dict` 加载；加载后必须释放，否则多占 6.7GB 并触发 swap。
3. CUDA / ROCm / XPU 的路径已写进 backend 配置，但本机无对应硬件，**未验证**；官方仅支持 x86-64 Linux + NVIDIA。
4. 默认输入 2048×2048（补灰边、不切 tile）；`low-mem` 使用 1024。单图单进程。
5. torch 与 MLX 使用不同虚拟环境：`.venv` / `.venv-mlx`，不要混装；服务默认单请求串行。

## 目录

| 路径 | 说明 |
| --- | --- |
| `REPORT-v1.md` | 首次 MPS 评估与实测数据 |
| `setup.sh` | 一键部署 |
| `patch_model.py` | CUDA → 设备无关补丁 |
| `backend.py` | 设备/精度/autocast/attention 策略 |
| `engine.py` | 模型加载与单图推理 |
| `svg_utils.py` | SVG 提取与结构统计 |
| `run.py` | 统一 CLI（`--backend auto|torch|mlx`） |
| `run_mps.py` | MPS 兼容入口 |
| `mlx_engine.py` | MLX 正式 backend |
| `profiles.py` | 共享 profile 配置 |
| `setup_mlx.sh` | MLX 环境 + 服务/评测依赖安装 |
| `serve.py` | FastAPI + SSE 服务 |
| `web/` | 本地上传/流式预览页面 |
| `requirements-serve.txt` | 服务依赖 |
| `mlx_patch.py` | mlx-vlm 0.3.5 适配补丁 |
| `requirements-mlx.txt` | MLX 依赖参考（推荐用 setup_mlx.sh） |
| `bench.py` | manifest benchmark + baseline 回归 |
| `eval_metrics.py` | 渲染、SSIM/边缘/颜色/文字指标 |
| `requirements-bench.txt` | benchmark 评测依赖 |
| `tests/` | 无权重单测 |
| `benchmark/` | manifest 与评测说明 |
| `docs/` | backend、MLX、移动端说明 |
| `render_compare.py` | SVG 渲染与并排对比 |
| `model/` | 权重 + 已打补丁代码（本地生成，不提交） |
| `model_code/` | 官方原始代码（setup 下载，不提交） |
| `repo/` | 官方仓库克隆（本地参考，不提交） |
| `testdata/` | 测试图 |
| `outputs/` | 推理结果与对比图 |
| `debug/` | 诊断脚本、MLX spike 与实验日志 |
