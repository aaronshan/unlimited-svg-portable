"""用 Playwright + 系统 Chrome 渲染 SVG，并与原图做并排对比。"""
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

pairs = [
    ("shapes_text", Path("outputs/full_shapes/input_prepared.png"), Path("outputs/full_shapes/output.svg")),
    ("bar_chart", Path("outputs/full_chart/input_prepared.png"), Path("outputs/full_chart/output.svg")),
    ("photo", Path("outputs/full_photo/input_prepared.png"), Path("outputs/full_photo/output.svg")),
]
out_dir = Path("outputs/compare")
out_dir.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1024, "height": 1024}, device_scale_factor=1)
    for name, src, svg in pairs:
        page.set_content(
            f'<html><body style="margin:0;background:#fff">{svg.read_text()}</body></html>',
            wait_until="load",
        )
        shot = out_dir / f"{name}_render.png"
        page.screenshot(path=str(shot))
        left = Image.open(src).convert("RGB").resize((1024, 1024))
        right = Image.open(shot).convert("RGB")
        canvas = Image.new("RGB", (2064, 1024), "white")
        canvas.paste(left, (0, 0))
        canvas.paste(right, (1040, 0))
        canvas.save(out_dir / f"{name}_side_by_side.png")
        print("saved", canvas.size, out_dir / f"{name}_side_by_side.png")
    browser.close()
