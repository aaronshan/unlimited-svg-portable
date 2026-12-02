"""SVG/image quality metrics for benchmarks.

Pure numpy/PIL except render_svg(), which needs Playwright + a Chrome binary.
"""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image


def content_box(width: int, height: int, canvas: int = 1024) -> tuple[int, int, int, int]:
    """Bounding box of an aspect-fit image inside a square padded canvas."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if width >= height:
        content_h = max(1, int(round(canvas * height / width)))
        top = (canvas - content_h) // 2
        return (0, top, canvas, top + content_h)
    content_w = max(1, int(round(canvas * width / height)))
    left = (canvas - content_w) // 2
    return (left, 0, left + content_w, canvas)


def load_rgb(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size is not None:
            image = image.resize(size, Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.float32) / 255.0


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _box_mean(values: np.ndarray, kernel: int) -> np.ndarray:
    pad = kernel // 2
    padded = np.pad(values, ((pad, pad), (pad, pad)), mode="reflect")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    h, w = values.shape
    total = (
        integral[kernel : kernel + h, kernel : kernel + w]
        - integral[0:h, kernel : kernel + w]
        - integral[kernel : kernel + h, 0:w]
        + integral[0:h, 0:w]
    )
    return total / (kernel * kernel)


def ssim(a: np.ndarray, b: np.ndarray, kernel: int = 8) -> float:
    """Windowed SSIM on grayscale images in [0, 1]."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    x = to_gray(a) if a.ndim == 3 else a
    y = to_gray(b) if b.ndim == 3 else b
    mu_x = _box_mean(x, kernel)
    mu_y = _box_mean(y, kernel)
    var_x = np.maximum(_box_mean(x * x, kernel) - mu_x**2, 0.0)
    var_y = np.maximum(_box_mean(y * y, kernel) - mu_y**2, 0.0)
    cov = _box_mean(x * y, kernel) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return float(np.clip((numerator / denominator).mean(), -1.0, 1.0))


def _edge_map(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    return np.hypot(gx, gy)


def edge_score(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of Sobel-like edge magnitudes."""
    ea = _edge_map(to_gray(a) if a.ndim == 3 else a).ravel()
    eb = _edge_map(to_gray(b) if b.ndim == 3 else b).ravel()
    ea = ea - ea.mean()
    eb = eb - eb.mean()
    denom = float(np.linalg.norm(ea) * np.linalg.norm(eb))
    if denom == 0.0:
        return 1.0 if np.allclose(ea, eb) else 0.0
    return float(np.clip(np.dot(ea, eb) / denom, 0.0, 1.0))


def color_score(a: np.ndarray, b: np.ndarray, bins: int = 16) -> float:
    """Mean-color closeness plus per-channel histogram intersection."""
    mean_delta = float(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).mean())
    mean_part = 1.0 - min(mean_delta, 1.0)
    hist_parts = []
    for channel in range(3):
        ha, _ = np.histogram(a[..., channel], bins=bins, range=(0.0, 1.0))
        hb, _ = np.histogram(b[..., channel], bins=bins, range=(0.0, 1.0))
        ha = ha / max(int(ha.sum()), 1)
        hb = hb / max(int(hb.sum()), 1)
        hist_parts.append(float(np.minimum(ha, hb).sum()))
    return float(0.5 * mean_part + 0.5 * np.mean(hist_parts))


def svg_texts(svg: str) -> list[str]:
    root = ElementTree.fromstring(svg)
    texts: list[str] = []
    for element in root.iter():
        if element.tag.split("}")[-1] == "text":
            text = " ".join("".join(element.itertext()).split())
            if text:
                texts.append(text)
    return texts


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def text_score(expected: list[str], found: list[str]) -> float | None:
    if not expected:
        return None
    found_norm = [normalize_text(item) for item in found]
    hits = 0
    for item in expected:
        target = normalize_text(item)
        if any(target == value or target in value for value in found_norm):
            hits += 1
    return hits / len(expected)


def render_svg(svg_path: str | Path, png_path: str | Path, size: int = 1024) -> None:
    """Render an SVG file to PNG with Playwright + system Chrome."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - depends on local install
        raise RuntimeError(
            "playwright is not installed; run "
            "`uv pip install -r requirements-bench.txt`"
        ) from exc

    svg = Path(svg_path).read_text(encoding="utf-8")
    html = (
        "<!doctype html><html><head><style>"
        "html,body{margin:0;padding:0;width:100%;height:100%;background:#fff}"
        "svg{width:100%;height:100%;display:block}"
        "</style></head><body>"
        f"{svg}"
        "</body></html>"
    )
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:  # pragma: no cover - fallback for non-macOS Chrome
            browser = p.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": size, "height": size}, device_scale_factor=1
        )
        page.set_content(html, wait_until="load")
        page.screenshot(path=str(png_path), full_page=False)
        browser.close()


def evaluate_case(
    original_path: str | Path,
    prepared_path: str | Path,
    svg_path: str | Path,
    render_path: str | Path,
    expected_text: list[str] | None = None,
    canvas: int = 1024,
    metric_size: int = 512,
) -> dict:
    """Render the SVG and compare it with the prepared input on the content box."""
    svg = Path(svg_path).read_text(encoding="utf-8")
    found_texts = svg_texts(svg)
    render_svg(svg_path, render_path, size=canvas)

    with Image.open(original_path) as image:
        width, height = image.size
    box = content_box(width, height, canvas)

    with Image.open(prepared_path) as prepared:
        prepared_img = prepared.convert("RGB").resize(
            (canvas, canvas), Image.Resampling.BICUBIC
        )
    with Image.open(render_path) as rendered:
        rendered_img = rendered.convert("RGB")

    target = metric_size
    a = np.asarray(
        prepared_img.crop(box).resize((target, target), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    b = np.asarray(
        rendered_img.crop(box).resize((target, target), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    return {
        "render_ok": True,
        "ssim": round(ssim(a, b), 4),
        "edge_score": round(edge_score(a, b), 4),
        "color_score": round(color_score(a, b), 4),
        "text_score": text_score(expected_text or [], found_texts),
        "expected_text": expected_text or [],
        "found_texts": found_texts,
        "content_box": list(box),
    }
