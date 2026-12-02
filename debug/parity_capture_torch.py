"""Capture PyTorch/MPS vision features and first-step logits for parity checks."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".hf-home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoTokenizer

from backend import Backend
from engine import load_model

OUT = ROOT / "debug" / "parity"
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 2048
IMAGE_TOKEN_ID = 128815
NUM_QUERIES = 32


def build_ids(tokenizer):
    tail = tokenizer.encode(" SVG:", add_special_tokens=False)
    ids = [0] + [IMAGE_TOKEN_ID] * (NUM_QUERIES * NUM_QUERIES + NUM_QUERIES + 1) + tail
    mask = [False] + [True] * (NUM_QUERIES * NUM_QUERIES + NUM_QUERIES + 1) + [False] * len(tail)
    return np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=bool)


def main():
    with Image.open(ROOT / "testdata" / "shapes_text.png") as image:
        ImageOps.pad(
            image.convert("RGB"),
            (SIZE, SIZE),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        ).save(OUT / "input_prepared.png")

    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "model"), trust_remote_code=True)
    input_ids, mask = build_ids(tokenizer)
    print(f"[input] ids={input_ids.shape} image_tokens={int(mask.sum())}", flush=True)

    backend = Backend.resolve("mps")
    tokenizer, model = load_model(ROOT / "model", backend)

    captured = {}

    def make_hook(name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            if torch.is_tensor(value):
                captured[name] = value.detach().float().cpu().numpy()
                print(f"[hook] {name} {tuple(value.shape)}", flush=True)
        return hook

    handles = []
    modules = {
        "sam_model": model.model.sam_model,
        "vision_model": model.model.vision_model,
        "projector": model.model.projector,
        "clip_embeddings": model.model.vision_model.embeddings,
    }
    for i in (0, 1, 11, 23):
        modules[f"clip_l{i}"] = model.model.vision_model.transformer.layers[i]
    for name, module in modules.items():
        handles.append(module.register_forward_hook(make_hook(name)))

    original_generate = model.generate

    def generate(*args, **kwargs):
        kwargs.pop("streamer", None)
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=1,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=False,
            no_repeat_ngram_size=0,
            repetition_penalty=1,
        )
        out = original_generate(*args, **kwargs)
        captured["logits"] = out.scores[0][0].float().cpu().numpy()
        return out.sequences

    model.generate = generate
    try:
        with torch.inference_mode():
            model.infer(
                tokenizer,
                prompt="<image> SVG:",
                image_file=str(OUT / "input_prepared.png"),
                output_path=str(OUT / "torch_infer"),
                base_size=SIZE,
                image_size=SIZE,
                crop_mode=False,
                eval_mode=True,
            )
    finally:
        model.generate = original_generate
        for handle in handles:
            handle.remove()

    required = {
        "sam_model", "vision_model", "projector", "logits",
        "clip_embeddings", "clip_l0", "clip_l1", "clip_l11", "clip_l23",
    }
    missing = required - captured.keys()
    if missing:
        raise SystemExit(f"missing captures: {missing}")

    np.savez(
        OUT / "torch.npz",
        sam=captured["sam_model"],
        clip=captured["vision_model"],
        projector=captured["projector"],
        logits=captured["logits"],
        clip_embeddings=captured["clip_embeddings"],
        clip_l0=captured["clip_l0"],
        clip_l1=captured["clip_l1"],
        clip_l11=captured["clip_l11"],
        clip_l23=captured["clip_l23"],
        input_ids=input_ids,
        mask=mask,
    )
    print("[done] wrote", OUT / "torch.npz", flush=True)
    print(
        "shapes:",
        {k: tuple(v.shape) for k, v in captured.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
