#!/usr/bin/env python
"""把官方 CUDA-only 模型代码改造成设备无关版本（支持 Apple Silicon / MPS）。

输入：原始 modeling_unlimitedsvg.py（来自 Hugging Face 仓库）
输出：原地修改后的文件（幂等，已打过补丁会直接跳过）
"""
import argparse
import shutil
import sys
from pathlib import Path

CODE_FILES = [
    "config.json", "configuration.json", "configuration_deepseek_v2.py",
    "conversation.py", "deepencoder.py", "modeling_deepseekv2.py",
    "modeling_unlimitedsvg.py", "processor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
    "model.safetensors.index.json",
]


def patch(path: Path):
    s = path.read_text()
    if "infer_dtype" in s:
        print("[patch] already patched, skip")
        return

    def sub(old, new, count=1):
        nonlocal s
        if s.count(old) != count:
            raise SystemExit(f"unexpected occurrences ({s.count(old)} != {count}): {old[:80]!r}")
        s = s.replace(old, new)

    # 1) 视觉特征写回 inputs_embeds：跟随张量设备
    sub(
        "inputs_embeds[idx].masked_scatter_(images_seq_mask[idx].unsqueeze(-1).cuda(), images_in_this_batch)",
        "inputs_embeds[idx].masked_scatter_(images_seq_mask[idx].unsqueeze(-1).to(images_in_this_batch.device), images_in_this_batch)",
    )

    # 2) infer 内解析设备与精度
    sub(
        "    def infer(self, tokenizer, prompt='', image_file='', output_path = '', base_size=1024, image_size=640, crop_mode=True, test_compress=False, save_results=False, eval_mode=False):\n        self.disable_torch_init()",
        "    def infer(self, tokenizer, prompt='', image_file='', output_path = '', base_size=1024, image_size=640, crop_mode=True, test_compress=False, save_results=False, eval_mode=False):\n        self.disable_torch_init()\n        device = next(self.parameters()).device\n        infer_dtype = next(self.parameters()).dtype",
    )

    # 3) 图像张量精度跟随模型（原实现硬编码 bf16）
    # 3 处：两处有效代码 + 一行注释
    sub("image_transform(global_view).to(torch.bfloat16)",
        "image_transform(global_view).to(infer_dtype)", count=3)
    sub("image_transform(images_crop_raw[i]).to(torch.bfloat16)",
        "image_transform(images_crop_raw[i]).to(infer_dtype)")

    # 4) autocast 策略交给 Backend：默认仅 CUDA 开启，MPS/CPU 关闭
    sub('with torch.autocast("cuda", dtype=torch.bfloat16):',
        'with torch.autocast(device_type=device.type, dtype=infer_dtype, enabled=getattr(self, "portable_autocast", device.type == "cuda") and infer_dtype != torch.float32 and device.type != "cpu"):',
        count=2)

    # 5) 去掉硬编码 .cuda()（先处理 decode 切片，再处理 generate 入参）
    sub("output_ids[0, input_ids.unsqueeze(0).cuda().shape[1]:]",
        "output_ids[0, input_ids.shape[0]:]", count=3)
    sub("input_ids.unsqueeze(0).cuda()", "input_ids.unsqueeze(0).to(device)", count=2)
    sub("images=[(images_crop.cuda(), images_ori.cuda())]",
        "images=[(images_crop.to(device), images_ori.to(device))]", count=2)
    sub("images_seq_mask = images_seq_mask.unsqueeze(0).cuda()",
        "images_seq_mask = images_seq_mask.unsqueeze(0).to(device)", count=2)

    path.write_text(s)
    print("[patch] patched", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="model_code")
    ap.add_argument("--dst", default="model")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    patch(dst / "modeling_unlimitedsvg.py")
    print("[patch] done")


if __name__ == "__main__":
    sys.exit(main())
