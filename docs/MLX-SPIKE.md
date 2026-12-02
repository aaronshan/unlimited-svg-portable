# MLX 改造 spike 与 MPS 对比

## 结论

Unlimited-SVG 的 MLX 改造**可行**：`mlx-vlm 0.3.5` 已包含 DeepSeek-OCR 实现，其视觉塔（SAM ViT-B + CLIP-L）、projector、DeepSeek-V2 MoE 语言模型与本模型权重键完全对应。

实测同一张 `shapes_text.png`：

| 指标 | MPS（Transformers） | MLX（mlx-vlm） |
| --- | ---: | ---: |
| 加载 | 12–16s（冷启动基准 37s） | **9.2s**（init 0.7s + 权重 8.5s） |
| TTFT | 4.6s | 5.7s |
| 解码 | 47.4 tok/s | **121.7 tok/s** |
| 端到端（约 460 token） | 14.2s | **9.5s** |
| 运行峰值显存 | 14.16GB | **13.19GB** |
| 加载峰值显存 | — | 18.69GB（瞬时） |
| SVG 合法 | 是 | 是 |
| SSIM | 0.8187 | 0.7227 |
| 边缘相关性 | 0.7201 | 0.4058 |
| 颜色相似度 | 0.9785 | 0.9807 |
| 文字命中率 | 1.000 | 0.500 |

**速度**：MLX 解码约为 MPS 的 **2.6 倍**，端到端约 **1.5 倍**；运行显存比 MPS 低约 1GB。  
**质量**：MLX 输出结构正确、视觉接近，但本次运行把 `SVG TEST 2026` 识别成 `SVG TESTS 2026`，SSIM/边缘分数低于 MPS。这不是架构不匹配（否则不会生成合法且结构接近的 SVG），更可能是 bf16 数值差异、SAM/CLIP 卷积核实现差异和贪心解码的敏感性。生产化前需要做 logits / 视觉特征级对齐。

## 架构对应关系

| Unlimited-SVG 权重 | mlx-vlm DeepSeek-OCR |
| --- | --- |
| `model.vision_model.*`（CLIP-L） | `vision_model.*` |
| `model.sam_model.*`（SAM ViT-B） | `sam_model.*` |
| `model.projector.layers.*` | `projector.layers.*` |
| `model.layers.*` | `language_model.model.layers.*` |
| `model.embed_tokens` / `model.norm` | `language_model.model.*` |
| `lm_head.weight` | `language_model.lm_head.weight` |
| `model.image_newline` / `model.view_seperator` | `image_newline` / `view_separator` |

`mlx-vlm` 的 `Model.sanitize()` + `LanguageModel.sanitize()` 负责前缀映射和 64 个专家权重堆叠；PyTorch Conv2d 的 OIHW 需要手工转成 MLX 的 OHWI（`pos_embed` 除外）。

## 必须打的两个上游补丁

`mlx-vlm 0.3.5` 在本模型上有两个 bug，`mlx_patch.py` 会幂等修复：

1. `deepseekocr.py` 的图像分支条件写成了 `pixel_values[0][1]`，实际取到 patches 的标量，导致**整段视觉编码被跳过**，模型只看到文本 token。
   - 修复：`pixel_values[1]`。
2. `language.py` 调用 `create_attention_mask(h, cache[0])`，但当前 `mlx-lm` 的该函数期望 cache 列表，单个 `KVCache` 不可下标。
   - 修复：`create_attention_mask(h, cache)`。

## 复现

```bash
cd unlimited-svg-portable

# 1) 模型权重（若尚未准备）
./setup.sh

# 2) MLX 环境
uv venv .venv-mlx --python 3.12
uv pip install --python .venv-mlx/bin/python \
  "mlx==0.26.3" "mlx-lm==0.23.0" "transformers==4.57.0" \
  sentencepiece soundfile
uv pip install --python .venv-mlx/bin/python pip
.venv-mlx/bin/python -m pip install --no-deps "mlx-vlm==0.3.5"

# 3) 修复 mlx-vlm 0.3.5 的两个 bug
.venv-mlx/bin/python mlx_patch.py

# 4) 单图 spike
.venv-mlx/bin/python debug/mlx_spike.py
```

输出在 `debug/mlx_spike/`：`output.svg`、`raw.txt`、`stats.json`、`render.png`。

## 限制

- 这是**可行性 spike**，尚未接入 `run.py` 的 backend 抽象或 FastAPI 服务。
- 仅 BF16；4-bit 量化尚未验证（移动端评估需要）。
- 权重在内存中从原始 safetensors 直接映射，不生成 MLX checkpoint；加载峰值 18.69GB，接近 19GB 推荐上限。
- 首次 Metal kernel 预热使 TTFT 从 10.8s 降到第二次的 5.7s。
- 质量未达到与 MPS 完全一致，生产使用前应做视觉特征/首步 logits 对齐与多图回归。
