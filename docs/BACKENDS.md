# Backend 设计

`backend.py` 是 **torch 后端**的设备策略：把平台差异收敛成一个 `Backend` 对象；`engine.py` 只依赖这个对象，模型补丁只依赖 `device` / `dtype` / `portable_autocast`。

**MLX 是独立运行时**，不经过 `backend.py` 的 torch device 抽象：入口是 `mlx_engine.py`，CLI 用 `run.py --backend mlx`，服务用 `serve.py --backend mlx`；详见 [MLX-SPIKE.md](./MLX-SPIKE.md)。

## 解析顺序

```text
--device auto
  ├── cuda 可用 → cuda
  ├── mps 可用  → mps
  └── 否则      → cpu

--dtype auto
  ├── cuda / mps → bf16
  └── cpu        → fp32
```

## 策略表

| device | dtype auto | autocast | attention auto | 说明 |
| --- | --- | --- | --- | --- |
| cuda | bf16 | on（bf16/fp16） | eager | 可显式试 `sdpa`/`flash_attention_2` |
| mps | bf16 | off | eager | autocast 会导致 12-token EOS |
| cpu | fp32 | off | eager | 需要 `--allow-slow` |

`--attention flash_attention_2` 会先检查 `transformers.utils.is_flash_attn_2_available()`，未安装则直接报错。

## Profile

| profile | size | max_new_tokens | 用途 |
| --- | --- | --- | --- |
| default | 2048 | 30000 | 官方推荐 |
| low-mem | 1024 | 8192 | 16GB 内存 / 小显存 |
| compat | 2048 | 30000 | 强制 eager + autocast off |

## 模型侧约定

补丁后的 `infer()` 只做三件事：

1. 从参数推断 `device` / `infer_dtype`；
2. 图像张量跟随 `infer_dtype`；
3. autocast 开关读取 `self.portable_autocast`，未设置时默认仅 CUDA 开启。

因此新增后端只需要改 `backend.py`，不需要再改模型代码。

## 加一个新后端

1. 在 `device_available()` 中加入可用性检测；
2. 在 `detect_device()` 中排优先级；
3. 在 `Backend.memory_stats()/empty_cache()` 中加入该设备的实现；
4. 设置 dtype/autocast 策略；
5. 用 `run.py --device <name>` 做一次单图验证，并把结果写进 README 的支持矩阵。

当前只有 MPS 在本机实测；CUDA/ROCm/XPU 的配置路径尚未验证。
