# 移动端适配评估

## 结论

| 目标 | 建议 | 理由 |
| --- | --- | --- |
| **iPad Pro / iPad Air（M 系列，16GB）** | **优先试点** | 统一内存足够跑 4-bit 模型 + 2048 视觉输入；可用 MLX Swift 复用 MLX 路径 |
| iPhone（8GB） | 暂不作为主目标 | app 内存上限远低于 8GB；4-bit 权重 + KV cache + 视觉激活很容易超限 |
| Android 旗舰（16GB） | 暂缓 | 没有 MLX；llama.cpp/ONNX 对本模型的自定义 SAM+CLIP 视觉塔支持不足，移植成本高 |
| 云端/边缘盒子 | 优先于手机 | 与 MPS/CUDA 服务化路径一致，风险最低 |

## 资源估算

模型 3.34B 参数：

| 精度 | 权重 | 说明 |
| --- | ---: | --- |
| BF16 | 6.67GB | 当前 MPS/MLX spike 使用 |
| INT8 | ~3.4GB | 需要量化与质量回归 |
| INT4 | ~1.8GB | 移动端唯一现实的权重预算 |

30k token 的 KV cache（12 层、10 heads、head_dim 128、K/V、BF16）约：

```text
12 × 10 × 128 × 2 × 2 bytes × 30,000 ≈ 1.84GB
```

再加上 2048 输入的 SAM/CLIP 视觉激活、临时 buffer 和运行时开销。MLX BF16 在 M4 Pro 上运行峰值 13.19GB；4-bit 主要降低权重（约省 4.8GB），视觉激活和 KV 仍占大头。

## 平台判断

### iPad（16GB）— 可行，但需要专门工程

- 用 **MLX Swift** 在 GPU 上跑，而不是 Core ML/ANE：MoE 动态路由和 30k 自回归解码不适合 ANE，Core ML 转换成本也远高于收益。
- 需要：权重转 MLX、4-bit 量化、KV cache 上限、1024/2048 两档输入、后台/热节流策略。
- 预期仍是“几十秒到几分钟一张图”，不是实时；适合作为创作工具而非即时预览。

### iPhone（8GB）— 不建议直接移植

- iOS 给单个 app 的内存上限通常显著低于设备物理内存；4-bit 权重 1.8GB + KV + 视觉激活很容易触顶。
- 若坚持实验：`low-mem`（1024 输入、8k token 上限）是唯一现实配置，且需要大幅简化视觉塔/分块推理；体验和稳定性风险高。
- 不建议把 iPhone 作为第一版移动端目标。

### Android（16GB）— 暂缓

- 没有 MLX；可选 llama.cpp/ONNX Runtime/NNAPI，但本模型的 SAM+CLIP 视觉塔、动态 MoE 和 30k 解码都需要额外适配。
- GGUF 生态对 DeepSeek-OCR 类架构的多模态支持有限，短期投入产出比低。

## 推荐的移动端路线

1. **iPad 原型**：MLX Swift + 4-bit + 1024/2048 两档，先在 16GB iPad Pro 上验证内存/热节流。
2. **量化回归**：用现有 benchmark（SSIM/edge/color/text）对比 BF16 vs 4-bit，确定可接受的质量下限。
3. **iPhone 只做 low-mem R&D**：1024 输入 + 8k token，明确标注实验性。
4. **Android 延后**：等 GGUF/ONNX 侧的 DeepSeek-OCR 多模态支持成熟，或只做云端 API 客户端。

## 本机已验证/未验证

- 已验证：Apple Silicon GPU 上 MLX BF16 可跑通，运行峰值 13.19GB，解码 121.7 tok/s。
- 未验证：4-bit 量化质量、MLX Swift、iOS 内存上限、热节流、iPad/iPhone 真机。
- 移动端结论基于模型规模、KV/视觉激活估算和 MLX spike，不替代真机测试。
