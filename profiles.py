"""Shared runtime profiles (no torch/mlx imports)."""
from __future__ import annotations

PROFILES = {
    "default": {"size": 2048, "max_new_tokens": 30000},
    "low-mem": {"size": 1024, "max_new_tokens": 8192},
    "compat": {"size": 2048, "max_new_tokens": 30000},
}


def resolve_profile(
    profile: str = "default",
    size: int | None = None,
    max_new_tokens: int | None = None,
) -> tuple[int, int]:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    resolved_size = PROFILES[profile]["size"] if size is None else int(size)
    resolved_max = (
        PROFILES[profile]["max_new_tokens"]
        if max_new_tokens is None
        else int(max_new_tokens)
    )
    if resolved_size <= 0 or resolved_max <= 0:
        raise ValueError("size and max_new_tokens must be positive")
    return resolved_size, resolved_max
