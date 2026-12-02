import numpy as np
import pytest

from eval_metrics import (
    color_score,
    content_box,
    edge_score,
    ssim,
    svg_texts,
    text_score,
)


def test_content_box_square_and_letterbox():
    assert content_box(1024, 1024) == (0, 0, 1024, 1024)
    assert content_box(1024, 768) == (0, 128, 1024, 896)
    assert content_box(768, 1024) == (128, 0, 896, 1024)


def test_ssim_identical_and_degraded():
    rng = np.random.default_rng(0)
    image = rng.random((64, 64, 3), dtype=np.float32)
    assert ssim(image, image) == pytest.approx(1.0, abs=1e-5)

    blank = np.zeros((64, 64, 3), dtype=np.float32)
    square = blank.copy()
    square[16:48, 16:48] = 1.0
    assert ssim(square, blank) < 0.9


def test_edge_and_color_scores_identical():
    image = np.random.default_rng(1).random((64, 64, 3), dtype=np.float32)
    assert edge_score(image, image) == pytest.approx(1.0, abs=1e-6)
    assert color_score(image, image) == pytest.approx(1.0, abs=1e-6)


def test_svg_texts_and_text_score():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        "<text>Q1</text><text> 120 </text><text></text>"
        "</svg>"
    )
    found = svg_texts(svg)
    assert found == ["Q1", "120"]
    assert text_score(["Q1", "120"], found) == 1.0
    assert text_score(["Q1", "999"], found) == 0.5
    assert text_score([], found) is None
