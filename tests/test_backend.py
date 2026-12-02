import torch
import pytest

from backend import Backend


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def test_auto_resolution():
    backend = Backend.resolve()
    assert backend.device_name == _auto_device()
    assert backend.device.type == _auto_device()
    assert backend.profile == "default"
    assert backend.size == 2048
    assert backend.max_new_tokens == 30000
    if backend.device_name == "cpu":
        assert backend.dtype == torch.float32
        assert backend.autocast is False


def test_cpu_defaults():
    backend = Backend.resolve("cpu")
    assert backend.dtype == torch.float32
    assert backend.autocast is False
    assert backend.attention == "eager"


def test_low_mem_profile():
    backend = Backend.resolve("cpu", profile="low-mem")
    assert backend.size == 1024
    assert backend.max_new_tokens == 8192


def test_explicit_overrides():
    backend = Backend.resolve(
        "cpu", dtype="bf16", size=1536, max_new_tokens=123
    )
    assert backend.dtype == torch.bfloat16
    assert backend.autocast is False
    assert backend.size == 1536
    assert backend.max_new_tokens == 123


def test_mps_policy():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    backend = Backend.resolve("mps")
    assert backend.dtype == torch.bfloat16
    assert backend.autocast is False, "MPS bf16 autocast is numerically unstable"
    assert backend.attention == "eager"


def test_unavailable_cuda():
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine")
    with pytest.raises(RuntimeError):
        Backend.resolve("cuda")


def test_invalid_profile():
    with pytest.raises(ValueError):
        Backend.resolve("cpu", profile="nope")


def test_memory_stats_and_empty_cache():
    backend = Backend.resolve("cpu")
    stats = backend.memory_stats()
    assert stats["device"] == "cpu"
    assert "cpu_maxrss_gb" in stats
    backend.empty_cache()
