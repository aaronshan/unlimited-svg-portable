"""诊断带图推理：抓取视觉特征 NaN、生成 token、首步 logits。"""
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

MODEL = "model"


def load():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    sd = load_file(Path(MODEL) / "model-00001-of-000001.safetensors")
    model = AutoModel.from_pretrained(
        MODEL, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
        low_cpu_mem_usage=False, state_dict=sd,
    ).eval().to("mps")
    return tok, model


def stats(name, t):
    t = t.float()
    print(f"[{name}] shape={tuple(t.shape)} nan={int(torch.isnan(t).sum())} "
          f"inf={int(torch.isinf(t).sum())} absmax={float(t.abs().max()):.3f}", flush=True)


def main():
    tok, model = load()
    print("eos", tok.eos_token_id, "bos", tok.bos_token_id, "pad", tok.pad_token_id, flush=True)
    print("gen cfg", model.generation_config, flush=True)

    hooks = []
    for name in ["sam_model", "vision_model", "projector"]:
        mod = getattr(model.model, name, None)
        if mod is not None:
            hooks.append(mod.register_forward_hook(
                lambda m, i, o, n=name: stats(n, o if torch.is_tensor(o) else o[0])))

    img = Path("outputs/shapes/input_prepared.png")
    orig = model.generate

    def gen(*a, **kw):
        print("[gen] kwargs:", {k: v for k, v in kw.items() if k not in ("images", "images_seq_mask")}, flush=True)
        kw.update(max_new_tokens=64, return_dict_in_generate=True, output_scores=True,
                  do_sample=False, repetition_penalty=1, no_repeat_ngram_size=0)
        kw.pop("temperature", None)
        out = orig(*a, **kw)
        seq = out.sequences
        gen_ids = seq[0, a[0].shape[1]:].tolist()
        print("[gen] ids:", gen_ids, flush=True)
        print("[gen] text:", repr(tok.decode(gen_ids, skip_special_tokens=False)), flush=True)
        s0 = out.scores[0][0].float()
        stats("first-logits", s0)
        top = torch.topk(s0, 5)
        print("[gen] top5:", [(int(i), tok.decode([int(i)]), round(float(v), 2))
                              for v, i in zip(top.values, top.indices)], flush=True)
        return seq

    model.generate = gen
    t = time.time()
    with torch.inference_mode():
        raw = model.infer(tok, prompt="<image> SVG:", image_file=str(img),
                          output_path="outputs/debug_infer", base_size=2048, image_size=2048,
                          crop_mode=False, eval_mode=True)
    print("[infer] seconds", round(time.time() - t, 1), "len", len(raw), repr(raw[:200]), flush=True)
    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
