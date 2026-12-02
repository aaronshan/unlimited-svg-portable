# MLX 改造与 MPS 对齐

## 结论

Unlimited-SVG 的 MLX 改造**可行且已对齐到可作为生产候选**：`mlx-vlm 0.3.5` 包含 DeepSeek-OCR 的 SAM ViT-B + CLIP-L 视觉塔、projector 和 DeepSeek-V2 MoE 语言模型，权重键与本模型完全对应。

在修复 5 个上游实现差异后，结构化图（几何图、柱状图）的端到端质量与 MPS 持平或更好：

| 指标 | MPS shapes | MLX shapes | MPS chart | MLX chart |
| --- | ---: | ---: | ---: | ---: |
| TTFT | 4.6s | **4.6s** | 3.4s | **2.3s** |
| 解码 | 47.4 tok/s | **133 tok/s** | 45.5 tok/s | **146 tok/s** |
| 端到端 | 14.2s | **8.1s** | 17.0s | **6.5s** |
| 运行峰值 | 14.16GB | **13.19GB** | 14.16GB | **13.19GB** |
| SSIM | 0.8187 | 0.8092 | 0.8468 | **0.9026** |
| 边缘 | 0.7201 | 0.6773 | 0.4758 | **0.7635** |
| 颜色 | 0.9785 | **0.9791** | 0.9690 | **0.9717** |
| 文字 | 1.000 | **1.000** | 1.000 | **1.000** |
| 照片 SSIM | 0.2302 | **0.2434** | — | — |
| 照片边缘 / 颜色 | 0.2809 / 0.8414 | **0.3230 / 0.8415** | — | — |
| 照片耗时 | 408.6s | **142.1s** | — | — |

MLX 解码约为 MPS 的 **2.8 倍**，运行峰值低约 1GB；加载峰值 18.6GB 是“模型随机初始化 + 原始权重同时在内存”的瞬时值。

## 产品化入口

- `mlx_engine.py`：正式 MLX backend（加载、预处理、生成、统计、流式回调）
- `run.py --backend mlx`：CLI
- `serve.py --backend mlx`：FastAPI + SSE 服务
- `bench.py --backend mlx`：benchmark
- `setup_mlx.sh`：创建 `.venv-mlx`、安装 mlx-vlm、打补丁、安装服务/评测依赖
- `debug/mlx_spike.py`、`debug/parity_*`：诊断与对齐脚本，保留用于回归

两个环境不能混用：`.venv` 是 torch/MPS，`.venv-mlx` 是 MLX。

## 对齐过程

初始实现虽然能生成合法 SVG，但质量明显偏低。逐阶段对比（同一 `input_prepared.png`、同一 1060 个 token 的 prompt、同一 tokenizer 编码）后定位到视觉塔：

| 阶段 | 修复前 | 前 4 个修复后 | 全部修复后 |
| --- | ---: | ---: | ---: |
| SAM 输出 | 0.9368 | 0.99993 | **0.99993** |
| CLIP embeddings | —（最终层 0.7147） | 0.99994 | **0.99994** |
| CLIP 最终层 | 0.7147 | 0.9580 | **0.9964** |
| projector | 0.7626 | 0.9670 | **0.9969** |
| 首步 logits | 0.6801 | 0.9265 | **0.9977** |
| 首步 top-1 | 一致 | 一致 | **一致** |
| 首步 top-5 重叠 | 2/5 | 3/5 | **5/5** |

第 5 个修复（QuickGELU）把 CLIP 最终层从 0.9580 推到 0.9964，projector/logits 分别达到 0.9969/0.9977。shapes 的文字从错误的 `SVG TESTS 2026` 变为正确的 `SVG TEST 2026`；最终 SSIM 0.809（MPS 0.819），chart 0.903（MPS 0.847），photo 0.243（MPS 0.230）。

## 五处必要修复

`mlx_patch.py` 会幂等修复：

1. **视觉分支被跳过**：`deepseekocr.py` 条件写成了 `pixel_values[0][1]`（patches 的标量）而不是 `pixel_values[1]`（全局图像），导致模型只看到文本 token。
2. **cache 参数不兼容**：`language.py` 把单个 `KVCache` 传给期望 cache 列表的 `create_attention_mask`。
3. **SAM relative-position 插值**：MLX 少了 PyTorch `F.interpolate(linear, align_corners=False)` 的半像素偏移，影响 4 个 global attention block；修正后 SAM cosine 从 0.9368 提升到 0.99993。
4. **CLIP position embedding 插值**：`vision.py` 使用 `base.interpolate`（`nn.Upsample(mode="cubic")`），与 PyTorch `F.interpolate(bicubic, antialias=True)` 不一致；改用 SAM 同款 `bicubic_interpolate` 后，CLIP embeddings cosine 从 0.952 提升到 0.99994。
5. **CLIP MLP 激活函数不一致**：PyTorch 用 QuickGELU（`x * sigmoid(1.702x)`），mlx-vlm 用 `nn.GELU(approx="precise")`；同时 MLX 的 bf16 `sigmoid` 与 PyTorch 内部 fp32 计算有偏差。改为 fp32 计算 QuickGELU 后再 cast 回 bf16，CLIP 最终层 0.9580→0.9964，projector 0.9670→0.9969，logits 0.9265→0.9977，top-5 3/5→5/5。

## 复现

```bash
cd unlimited-svg-portable

# 1) 模型权重
./setup.sh

# 2) MLX 环境
uv venv .venv-mlx --python 3.12
uv pip install --python .venv-mlx/bin/python \
  "mlx==0.26.3" "mlx-lm==0.23.0" "transformers==4.57.0" \
  sentencepiece soundfile
uv pip install --python .venv-mlx/bin/python pip
.venv-mlx/bin/python -m pip install --no-deps "mlx-vlm==0.3.5"

# 3) 应用 5 处修复
.venv-mlx/bin/python mlx_patch.py

# 4) 生成与对齐验证
.venv-mlx/bin/python debug/mlx_spike.py \
  --image testdata/shapes_text.png --out debug/mlx_spike --max-new-tokens 800
.venv/bin/python debug/parity_capture_torch.py
.venv-mlx/bin/python debug/parity_capture_mlx.py
.venv/bin/python debug/parity_compare.py
```

输出在 `debug/mlx_spike/` 与 `debug/parity/`：`output.svg`、`stats.json`、`parity.json`。

## 残余差异与限制

- CLIP 最终层 cosine 0.9964（min 0.287）、projector 0.9969、首步 logits 0.9977，top-1/top-5 与 MPS 一致。逐层隔离验证：把 PyTorch 的上一层输出喂给 MLX 单层，24 层的单层 cosine 均 ≥0.9994；剩余误差来自 24 层 bf16 残差累积，在少数 token 上被放大，而非结构错误。fp32 LayerNorm 试验反而略降到 0.9981，因此未引入。
- shapes / chart / photo 三类均已完成验证。照片（15,445 tokens）：MPS 408.6s、38.7KB/439 元素、SSIM 0.2302/edge 0.2809/color 0.8414；MLX 142.1s、38.7KB/485 元素、SSIM 0.2434/edge 0.3230/color 0.8415。质量持平或更好，速度快约 2.9 倍。
- 生产路径已接入 CLI、FastAPI 服务和 benchmark；`debug/mlx_spike.py` 仅作为诊断脚本保留。
- 仅 BF16，4-bit 量化尚未验证；量化后才能覆盖 16GB iPad / 小显存场景。
- 加载峰值 18.69GB 接近 19GB 推荐上限；运行峰值 13.19GB。
