"""Compare PyTorch/MPS and MLX intermediate tensors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "debug" / "parity"


def flatten_sam(value: np.ndarray) -> np.ndarray:
    if value.ndim == 4:
        # PyTorch SAM is NCHW (1, 1024, 32, 32); MLX is NHWC (1, 32, 32, 1024).
        if value.shape[1] == 1024 and value.shape[2] == 32:
            value = value.transpose(0, 2, 3, 1)
        return value.reshape(-1, value.shape[-1])
    if value.ndim == 3:
        return value.reshape(-1, value.shape[-1])
    return value.reshape(1, -1)


def flatten_tokens(value: np.ndarray) -> np.ndarray:
    if value.ndim == 3:
        return value.reshape(-1, value.shape[-1])
    if value.ndim == 2:
        return value
    return value.reshape(1, -1)


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    numerator = np.sum(a * b, axis=1)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denominator = np.maximum(denominator, 1e-12)
    return numerator / denominator


def compare(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.shape != b.shape:
        return {
            "name": name,
            "shape_torch": list(a.shape),
            "shape_mlx": list(b.shape),
            "error": "shape mismatch",
        }
    cosine_rows = row_cosine(a, b)
    diff = a - b
    rel_l2 = np.linalg.norm(diff) / max(np.linalg.norm(b), 1e-12)
    cosine_global = float(
        np.sum(a * b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    )
    return {
        "name": name,
        "shape": list(a.shape),
        "cosine_global": round(float(cosine_global), 6),
        "cosine_mean": round(float(cosine_rows.mean()), 6),
        "cosine_min": round(float(cosine_rows.min()), 6),
        "cosine_p1": round(float(np.percentile(cosine_rows, 1)), 6),
        "relative_l2": round(float(rel_l2), 6),
        "max_abs": round(float(np.abs(diff).max()), 6),
    }


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def main():
    torch_data = np.load(OUT / "torch.npz")
    mlx_data = np.load(OUT / "mlx.npz")

    reports = []
    reports.append(compare("sam", flatten_sam(torch_data["sam"]), flatten_sam(mlx_data["sam"])))
    keys = [
        "clip_embeddings",
        "clip_l0",
        "clip_l1",
        "clip_l11",
        "clip_l22",
        "clip_l23",
        "clip_l23_ln1",
        "clip_l23_qkv",
        "clip_l23_attn",
        "clip_l23_out_proj",
        "clip_l23_ln2",
        "clip_l23_fc1",
        "clip_l23_fc2",
        "clip_l23_mlp",
    ]
    for key in keys:
        if key not in torch_data or key not in mlx_data:
            continue
        reports.append(
            compare(
                key,
                flatten_tokens(torch_data[key]),
                flatten_tokens(mlx_data[key]),
            )
        )
    reports.append(compare("clip", flatten_tokens(torch_data["clip"]), flatten_tokens(mlx_data["clip"])))
    reports.append(
        compare(
            "projector",
            flatten_tokens(torch_data["projector"]),
            flatten_tokens(mlx_data["projector"]),
        )
    )

    torch_logits = torch_data["logits"].astype(np.float64)
    mlx_logits = mlx_data["logits"].astype(np.float64)
    logits_report = compare("logits", torch_logits.reshape(1, -1), mlx_logits.reshape(1, -1))
    if "error" not in logits_report:
        top_t = np.argsort(torch_logits)[-5:][::-1]
        top_m = np.argsort(mlx_logits)[-5:][::-1]
        p = softmax(torch_logits)
        q = softmax(mlx_logits)
        kl = float(np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(q, 1e-12))))
        logits_report["top1_torch"] = int(top_t[0])
        logits_report["top1_mlx"] = int(top_m[0])
        logits_report["top1_match"] = bool(top_t[0] == top_m[0])
        logits_report["top5_overlap"] = int(len(set(top_t.tolist()) & set(top_m.tolist())))
        logits_report["kl_torch_mlx"] = round(kl, 6)
        logits_report["top5_torch"] = top_t.tolist()
        logits_report["top5_mlx"] = top_m.tolist()
    reports.append(logits_report)

    ids_equal = bool(np.array_equal(torch_data["input_ids"], mlx_data["input_ids"]))
    mask_equal = bool(np.array_equal(torch_data["mask"], mlx_data["mask"]))

    result = {
        "input_ids_equal": ids_equal,
        "mask_equal": mask_equal,
        "stages": reports,
    }
    (OUT / "parity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"input_ids_equal={ids_equal} mask_equal={mask_equal}")
    print(f"{'stage':10s} {'shape':>20s} {'cos_mean':>10s} {'cos_min':>9s} {'rel_l2':>9s} {'max_abs':>9s}")
    for report in reports:
        if "error" in report:
            print(f"{report['name']:10s} {report['error']}: {report['shape_torch']} vs {report['shape_mlx']}")
            continue
        print(
            f"{report['name']:10s} {str(report['shape']):>20s} "
            f"{report['cosine_mean']:10.6f} {report['cosine_min']:9.6f} "
            f"{report['relative_l2']:9.6f} {report['max_abs']:9.6f}"
        )
    if "error" not in logits_report:
        print(
            f"logits: top1 {logits_report['top1_torch']} vs {logits_report['top1_mlx']}, "
            f"match={logits_report['top1_match']}, top5_overlap={logits_report['top5_overlap']}, "
            f"KL={logits_report['kl_torch_mlx']}"
        )
    print("[done]", OUT / "parity.json")


if __name__ == "__main__":
    main()
