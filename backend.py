"""Device/backend policy for Unlimited-SVG portable.

The model code only needs a device and a dtype. Platform-specific policy
(autocast, attention backend, cache/memory helpers) lives here so adding a
new backend does not require touching the model patch.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf-home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

DEVICES = ("auto", "cuda", "mps", "cpu")
DTYPES = {
    "auto": None,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
ATTENTION_IMPLS = ("auto", "eager", "sdpa", "flash_attention_2")
PROFILES = {
    "default": {"size": 2048, "max_new_tokens": 30000},
    "low-mem": {"size": 1024, "max_new_tokens": 8192},
    "compat": {"size": 2048, "max_new_tokens": 30000},
}


def device_available(name: str) -> bool:
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "mps":
        return torch.backends.mps.is_available()
    if name == "cpu":
        return True
    return False


def detect_device() -> str:
    for name in ("cuda", "mps", "cpu"):
        if device_available(name):
            return name
    return "cpu"


def _flash_attn_available() -> bool:
    try:
        from transformers.utils import is_flash_attn_2_available

        return bool(is_flash_attn_2_available())
    except Exception:
        return False


@dataclass(frozen=True)
class Backend:
    """Resolved execution policy for one run."""

    device_name: str
    device: torch.device
    dtype: torch.dtype
    autocast: bool
    attention: str
    profile: str
    size: int
    max_new_tokens: int

    @classmethod
    def resolve(
        cls,
        device: str = "auto",
        dtype: str = "auto",
        profile: str = "default",
        attention: str = "auto",
        size: int | None = None,
        max_new_tokens: int | None = None,
    ) -> "Backend":
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {tuple(DTYPES)}, got {dtype!r}")
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {tuple(PROFILES)}, got {profile!r}")
        if attention not in ATTENTION_IMPLS:
            raise ValueError(f"attention must be one of {ATTENTION_IMPLS}, got {attention!r}")

        name = detect_device() if device == "auto" else device
        if not device_available(name):
            raise RuntimeError(
                f"{name} is not available on this machine "
                f"(torch {torch.__version__}). Use --device auto or --device cpu."
            )

        torch_dtype = DTYPES[dtype]
        if torch_dtype is None:
            torch_dtype = torch.float32 if name == "cpu" else torch.bfloat16

        if attention == "auto":
            # Keep the verified eager path as the default. CUDA users can opt in
            # to sdpa / flash_attention_2 explicitly.
            attention = "eager"
        if attention == "flash_attention_2":
            if name != "cuda":
                raise RuntimeError("flash_attention_2 requires a CUDA device")
            if not _flash_attn_available():
                raise RuntimeError(
                    "flash_attention_2 requested but flash-attn is not installed. "
                    "Install flash-attn or use --attention eager."
                )
        if profile == "compat":
            attention = "eager"

        # MPS bf16 autocast is numerically unstable for this model (12-token EOS).
        # CPU autocast is disabled for the same reason and for speed.
        autocast = (
            name == "cuda"
            and torch_dtype in (torch.bfloat16, torch.float16)
            and profile != "compat"
        )
        if name in ("mps", "cpu"):
            autocast = False
        if torch_dtype is torch.float32:
            autocast = False

        resolved_size = PROFILES[profile]["size"] if size is None else int(size)
        resolved_max = (
            PROFILES[profile]["max_new_tokens"]
            if max_new_tokens is None
            else int(max_new_tokens)
        )
        if resolved_size <= 0:
            raise ValueError("size must be positive")
        if resolved_max <= 0:
            raise ValueError("max_new_tokens must be positive")

        return cls(
            device_name=name,
            device=torch.device(name),
            dtype=torch_dtype,
            autocast=autocast,
            attention=attention,
            profile=profile,
            size=resolved_size,
            max_new_tokens=resolved_max,
        )

    def describe(self) -> str:
        dtype = str(self.dtype).replace("torch.", "")
        return (
            f"device={self.device_name} dtype={dtype} attention={self.attention} "
            f"autocast={self.autocast} profile={self.profile} "
            f"size={self.size} max_new_tokens={self.max_new_tokens}"
        )

    def empty_cache(self) -> None:
        if self.device_name == "cuda":
            torch.cuda.empty_cache()
        elif self.device_name == "mps":
            torch.mps.empty_cache()

    def memory_stats(self) -> dict:
        if self.device_name == "cuda":
            return {
                "device": "cuda",
                "cuda_allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
                "cuda_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2),
            }
        if self.device_name == "mps":
            return {
                "device": "mps",
                "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 2**30, 2),
                "mps_allocated_gb": round(torch.mps.current_allocated_memory() / 2**30, 2),
            }
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_gb = rss / 2**30 if sys.platform == "darwin" else rss / 2**20
        return {"device": "cpu", "cpu_maxrss_gb": round(rss_gb, 2)}

    def __str__(self) -> str:
        return self.describe()
