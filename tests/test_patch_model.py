from pathlib import Path

import pytest

import patch_model

MODEL_CODE = (
    Path(__file__).resolve().parent.parent
    / "model_code"
    / "modeling_unlimitedsvg.py"
)


def test_patch_is_device_agnostic_and_idempotent(tmp_path):
    if not MODEL_CODE.exists():
        pytest.skip("model_code not downloaded; run ./setup.sh first")

    target = tmp_path / "modeling_unlimitedsvg.py"
    target.write_text(MODEL_CODE.read_text(encoding="utf-8"), encoding="utf-8")

    patch_model.patch(target)
    text = target.read_text(encoding="utf-8")

    assert ".cuda()" not in text
    assert "infer_dtype" in text
    assert "portable_autocast" in text
    assert "input_ids.shape[0]" in text

    before = text
    patch_model.patch(target)
    assert target.read_text(encoding="utf-8") == before
