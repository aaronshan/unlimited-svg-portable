# Unlimited-SVG 本地部署评估与实测报告（v1）

- 日期：2026-12-02
- 项目：[baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)（MIT）
- 固定版本：GitHub `7dca319d1a34bf09476d76dbb88163508fcc9793`，Hugging Face / ModelScope `b639846504cd82058351bd2db65da17c4a848b6c`
- 本机：Apple M4 Pro / 24GB 统一内存 / macOS 27.2.1
- 工作目录：仓库根目录

## 一、结论

**可行。** Unlimited-SVG 可以在本机以 Apple Silicon MPS 方式完整部署并跑通 2048×2048 图像到 SVG 的推理，输出质量达到可用的矢量重建水平。

但它**不是开箱即用**：官方只支持 x86-64 Linux + NVIDIA BF16 GPU，模型代码带有 12 处 `.cuda()` 硬编码和 2 处 `autocast("cuda")`。本机适配需要解决三个问题，其中最关键的是 **MPS 上的 bf16 autocast 会导致数值退化**——开启时模型只输出 12 个 token 就提前结束（`<svg xmlns="http://www.w3.org/2000/` + EOS），关闭后恢复正常。

改造后实测：模型加载 13–16 秒，峰值 MPS 显存 14.17GB（机器建议上限 17.8GB），解码 29–52 token/s。几何图 13.2 秒、柱状图 20.0 秒、复杂照片 408.6 秒，三者均生成合法完整 SVG。

## 二、官方要求与模型概况

| 项目 | 官方要求 / 参数 |
| --- | --- |
| 平台 | x86-64 Linux，NVIDIA 驱动，BF16 GPU |
| 推理框架 | Transformers（`trust_remote_code`）或 vLLM 0.33.0 |
| 模型 | 3.34B 参数 MoE，每 token 激活约 0.5B |
| 权重 | BF16 safetensors，6.67GB（单分片） |
| 输入 | 2048×2048（`ImageOps.pad` 补灰边，不做切 tile） |
| 输出 | 完整 SVG，支持 path / text / g / 渐变等 |
| 许可 | MIT |

官方 README 未提供 macOS、MPS 或 CPU 支持说明；`infer_hf.py` 直接以 `.cuda()` 加载和执行。

## 三、本机适配的三个关键问题

### 1. CUDA 硬编码（机械改造）

`modeling_unlimitedsvg.py` 中：

- `.cuda()` 共 12 处（视觉特征写回、generate 入参、decode 切片）；
- `torch.autocast("cuda", ...)` 共 2 处；
- 视觉塔（SAM ViT-B + CLIP-L）和语言模型均无 flash-attn 强依赖，`attn_implementation="eager"` 可运行，算子都是常规 PyTorch，MPS 能承载。

改造方式：统一改为 `next(self.parameters()).device` / `.to(device)`，并让图像张量精度跟随模型精度（原实现硬编码 bf16）。完整补丁见 `patch_model.py`。

### 2. MPS bf16 autocast 数值退化（关键发现）

同一张图、同一份权重、同一组采样参数，只切换 autocast：

| 配置 | 生成结果 |
| --- | --- |
| `torch.autocast("mps", bfloat16)` 开启 | 12 个 token 后 EOS：`<svg xmlns="http://www.w3.org/2000)` |
| autocast 关闭（权重本身 bf16） | 正常生成完整 SVG，几何/文字/数值全部正确 |

首步 logits 正常（`<svg` top1，logit 39.25，无 NaN/Inf），说明不是加载或视觉特征问题，而是解码过程中的数值漂移。权重已经是 BF16，autocast 对本模型没有收益，直接关闭即可。

`run_mps.py` 在 MPS 下默认设置 `SVG_NO_AUTOCAST=1`。

### 3. state_dict 常驻导致 swap（工程问题）

该 checkpoint 的 safetensors 没有 metadata，官方脚本会退化为 `state_dict=load_file(...)` 全量加载。如果 `state_dict` 一直被引用：

- 额外常驻 6.7GB 内存；
- 实测 macOS swap 涨到 13.4GB，磁盘可用空间从 19GB 降到 8GB；
- 同一张图推理从 13 秒退化到 24–57 秒。

修复：`from_pretrained` 返回后立即释放 `state_dict` 并 `gc.collect()`，再 `.to("mps")`。

## 四、部署步骤

### 从零复现

```bash
cd unlimited-svg-portable
./setup.sh
```

脚本会：下载 12 个模型定义文件 → 4 分片并行下载 6.67GB 权重 → SHA256 校验 → 创建 venv 并安装依赖 → 应用 MPS 补丁。

### 当前目录直接运行

```bash
cd unlimited-svg-portable

# 图表 / 几何图：贪心解码
.venv/bin/python run_mps.py \
  --image testdata/bar_chart.png \
  --out outputs/my_run

# 自然照片：官方建议 temperature 0.5–0.8
.venv/bin/python run_mps.py \
  --image testdata/photo.jpg \
  --out outputs/my_photo \
  --temperature 0.6
```

输出目录包含 `output.svg`、`raw.txt`、`stats.json`、`input_prepared.png`。

可选：`render_compare.py` 用 Playwright + 系统 Chrome 把 SVG 渲染成 PNG，并与输入图并排对比（不属于模型依赖）。

## 五、实测结果

| 输入 | 内容 | 耗时 | SVG | 元素数 | 结果 |
| --- | --- | --- | --- | --- | --- |
| `shapes_text.png` | 几何图形 + 两行文字 | 13.2s | 1.2KB | 15 | 圆形/圆角矩形/三角/五边形位置颜色正确，两行文字 OCR 全对 |
| `bar_chart.png` | 柱状图 | 20.0s（首次 56.6s*） | 2.0KB | 34 | 标题、坐标轴、刻度、5 组柱子/数值/颜色全部正确 |
| `photo.jpg` | 复杂室内照片 | 408.6s | 37.8KB | 439 | 拱窗、大厅结构、人群、国旗、信息板均可辨识，属风格化矢量重建 |

\* 首次 56.6s 是在 state_dict 未释放、swap 压力较大的情况下测得；修复后同图 20.0s。

### 视觉对比

几何 + 文字（左：输入，右：SVG 渲染）：

![几何图对比](outputs/compare/shapes_text_side_by_side.png)

柱状图：

![柱状图对比](outputs/compare/bar_chart_side_by_side.png)

复杂照片：

![照片对比](outputs/compare/photo_side_by_side.png)

照片输出中包含 207 个 `path`、139 个 `use`、8 个线性渐变、2 个径向渐变、4 个 pattern，说明模型确实在做结构化矢量重建，而不是简单描边。

## 六、性能与资源

| 指标 | 实测 |
| --- | --- |
| 模型加载 | 12.7–16.1s |
| 解码速度 | 29–52 token/s（随序列增长下降） |
| 峰值 MPS 显存 | 14.15–14.17GB |
| 机器建议上限 | 17.8GB |
| 权重 | 6.67GB |
| 运行环境 | 0.79GB（venv） |
| 工程目录总占用 | 7.8GB（含权重、缓存、输出） |

## 七、限制与建议

1. **非官方支持**：本适配是本地补丁，数值结果与 CUDA 不保证完全一致；升级模型仓库后需要重新核对补丁位置。
2. **必须关闭 MPS autocast**：否则会出现提前 EOS 或退化输出。
3. **无 vLLM 加速**：macOS 只能用 Transformers + eager attention；长序列 30k token 场景约需 7–15 分钟。
4. **输入固定 2048×2048**：长宽比不符时补灰边；不切 tile，细节密集图会被简化。
5. **单图单进程**：每次运行重新加载模型（13–16s）；如需服务化，可在此基础上加常驻进程。
6. **磁盘**：下载与合并阶段峰值需要约 13.4GB 空闲空间；完成后权重占 6.7GB。
7. **安全**：模型使用 `trust_remote_code=True`，会执行仓库内 Python 代码；本次已审阅并打补丁，建议固定到本次使用的 commit。
8. 照片类输入建议 `--temperature 0.5~0.8`，图表/文字类保持默认 0（贪心）以稳定几何和数字。

## 八、文件清单

| 路径 | 说明 |
| --- | --- |
| `setup.sh` | 一键部署（下载、校验、安装、打补丁） |
| `requirements.lock` | 实测通过的依赖版本锁定 |
| `patch_model.py` | CUDA → 设备无关补丁，幂等 |
| `run_mps.py` | MPS 推理入口，输出 SVG 与统计 |
| `render_compare.py` | SVG 渲染与并排对比图 |
| `model/` | 权重 + 已打补丁的模型代码 |
| `model_code/` | 官方原始模型代码（补丁输入） |
| `repo/` | 官方 GitHub 仓库克隆（参考） |
| `testdata/` | 测试图（几何、柱状图、照片） |
| `outputs/full_*` | 三次完整推理产物 |
| `outputs/compare/` | 并排对比图 |
| `debug/` | 诊断脚本与实验日志（autocast 对照等） |

## 九、复现实验（autocast 对照）

```bash
cd unlimited-svg-portable
# 如修改过模型代码，先手动清理 trust_remote_code 缓存目录 .hf-home/modules

# 开启 autocast：12 token 提前 EOS
.venv/bin/python debug/debug_matrix.py --device mps --dtype bf16 --size 2048 --max-new-tokens 64

# 关闭 autocast：完整 SVG
.venv/bin/python debug/debug_matrix.py --device mps --dtype bf16 --size 2048 \
  --no-autocast --max-new-tokens 64
```

对应日志见 `debug/logs/log_mps_bf16.log` 与 `debug/logs/log_mps_bf16_noac.log`。
