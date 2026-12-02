import pytest

from profiles import PROFILES, resolve_profile


def test_default_profile():
    assert resolve_profile("default") == (2048, 30000)


def test_low_mem_profile():
    assert resolve_profile("low-mem") == (1024, 8192)


def test_overrides_and_errors():
    assert resolve_profile("default", size=1024, max_new_tokens=128) == (1024, 128)
    with pytest.raises(ValueError):
        resolve_profile("unknown")
    with pytest.raises(ValueError):
        resolve_profile("default", size=0)
