"""矩阵式诊断：不同设备/精度/采样下，模型能否生成完整 SVG。"""
import argparse
import os
import sys
import re
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".hf-home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
MODEL = "model"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--image", default="testdata/shapes_text.png")
    ap.add_argument("--no-autocast", action="store_true")
    args = ap.parse_args()
    from run_mps import prepare

    tag = f"{args.device}_{args.dtype}_s{args.size}_t{args.temp}_ac{0 if args.no_autocast else 1}"
    out = Path("outputs") / f"matrix_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    prepared = out / "input_prepared.png"
    prepare(Path(args.image), args.size, prepared)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    dtype = DTYPES[args.dtype]
    sd = load_file(Path(MODEL) / "model-00001-of-000001.safetensors")
    model = AutoModel.from_pretrained(
        MODEL, trust_remote_code=True, use_safetensors=True,
        torch_dtype=dtype, attn_implementation="eager",
        low_cpu_mem_usage=False, state_dict=sd,
    ).eval().to(args.device)
    model.portable_autocast = not args.no_autocast
    print(f"[{tag}] loaded {time.time() - t0:.1f}s", flush=True)
    del sd

    orig = model.generate

    def gen(*a, **kw):
        kw.update(max_new_tokens=args.max_new_tokens, do_sample=args.temp > 0,
                  no_repeat_ngram_size=0, repetition_penalty=1)
        kw.pop("temperature", None)
        if args.temp > 0:
            kw["temperature"] = args.temp
        out_ids = orig(*a, **kw)
        gen_ids = out_ids[0, a[0].shape[1]:].tolist()
        print(f"[{tag}] new_tokens={len(gen_ids)} last={gen_ids[-3:]}", flush=True)
        print(f"[{tag}] text={tok.decode(gen_ids, skip_special_tokens=False)!r}", flush=True)
        return out_ids

    model.generate = gen
    t = time.time()
    with torch.inference_mode():
        raw = model.infer(tok, prompt="<image> SVG:", image_file=str(prepared),
                          output_path=str(out / "tmp"), base_size=args.size, image_size=args.size,
                          crop_mode=False, eval_mode=True)
    secs = time.time() - t
    (out / "raw.txt").write_text(raw, encoding="utf-8")
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    print(f"[{tag}] seconds={secs:.1f} chars={len(raw)} complete_svg={bool(m)}", flush=True)
    if m:
        (out / "output.svg").write_text(m.group(), encoding="utf-8")


if __name__ == "__main__":
    main()
