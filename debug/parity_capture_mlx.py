"""Capture MLX vision features and first-step logits for parity checks."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from mlx_lm.models.cache import KVCache
from mlx_spike import build_config, load_weights
from mlx_vlm.models.deepseekocr.deepseekocr import Model

OUT = ROOT / "debug" / "parity"
SIZE = 2048


def load_image():
    with Image.open(OUT / "input_prepared.png") as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return mx.array(array.transpose(2, 0, 1)[None, ...]).astype(mx.bfloat16)


def main():
    data = np.load(OUT / "torch.npz")
    ids = mx.array(data["input_ids"][None, :], dtype=mx.int32)
    mask = data["mask"][None, :]
    spatial = mx.array([[1, 1]], dtype=mx.int32)

    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "model"), trust_remote_code=True)
    image = load_image()
    patches = mx.zeros((1, 3, SIZE, SIZE), dtype=mx.bfloat16)

    model = Model(build_config())
    mx.eval(model.parameters())
    load_weights(model, ROOT / "model" / "model-00001-of-000001.safetensors")

    image_nhwc = image.transpose(0, 2, 3, 1)
    sam = model.sam_model(image_nhwc)
    embeddings = model.vision_model.embeddings(image_nhwc, sam)
    h = model.vision_model.pre_layrnorm(embeddings)
    layers = {}
    for i, layer in enumerate(model.vision_model.transformer.layers):
        h = layer(h)
        if i in (0, 1, 11, 22, 23):
            layers[f"clip_l{i}"] = h
    clip = h

    layer23 = model.vision_model.transformer.layers[23]
    x22 = layers["clip_l22"]
    ln1 = layer23.layer_norm1(x22)
    qkv = layer23.self_attn.qkv_proj(ln1)
    attn = layer23.self_attn(ln1)
    res1 = x22 + attn
    ln2 = layer23.layer_norm2(res1)
    fc1 = layer23.mlp.fc1(ln2)
    act = layer23.mlp.activation_fn(fc1)
    fc2 = layer23.mlp.fc2(act)
    mlp = layer23.mlp(ln2)
    internals = {
        "clip_l23_ln1": ln1,
        "clip_l23_qkv": qkv,
        "clip_l23_attn": attn,
        "clip_l23_out_proj": attn,
        "clip_l23_ln2": ln2,
        "clip_l23_fc1": fc1,
        "clip_l23_fc2": fc2,
        "clip_l23_mlp": mlp,
        "clip_l23_res1": res1,
        "clip_l23_act": act,
    }
    merged = mx.concatenate(
        (clip[:, 1:], sam.flatten(start_axis=1, end_axis=2)), axis=-1
    )
    projector = model.projector(merged)
    mx.eval(sam, embeddings, *layers.values(), *internals.values(), clip, projector)
    print(
        "[features]",
        "sam", tuple(sam.shape),
        "emb", tuple(embeddings.shape),
        "clip", tuple(clip.shape),
        "projector", tuple(projector.shape),
        flush=True,
    )

    cache = [KVCache() for _ in model.language_model.model.layers]
    out = model(
        ids,
        pixel_values=(patches, image),
        images_spatial_crop=spatial,
        images_seq_mask=mask,
        cache=cache,
    )
    logits = out.logits[:, -1, :] if hasattr(out, "logits") else out[:, -1, :]
    mx.eval(logits)
    print("[logits]", tuple(logits.shape), flush=True)

    def to_np(value):
        return np.asarray(value.astype(mx.float32))

    np.savez(
        OUT / "mlx.npz",
        sam=to_np(sam),
        clip=to_np(clip),
        clip_embeddings=to_np(embeddings),
        clip_l0=to_np(layers["clip_l0"]),
        clip_l1=to_np(layers["clip_l1"]),
        clip_l11=to_np(layers["clip_l11"]),
        clip_l22=to_np(layers["clip_l22"]),
        clip_l23=to_np(layers["clip_l23"]),
        **{k: to_np(v) for k, v in internals.items()},
        projector=to_np(projector),
        logits=to_np(logits)[0],
        input_ids=data["input_ids"],
        mask=data["mask"],
    )
    print("[done] wrote", OUT / "mlx.npz", flush=True)


if __name__ == "__main__":
    main()
