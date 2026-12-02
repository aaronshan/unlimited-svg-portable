"""SVG extraction and structural statistics."""
from __future__ import annotations

import re
from xml.etree import ElementTree

SVG_PATTERN = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def extract_svg(raw: str) -> str | None:
    """Return the first complete, XML-valid <svg> block, or None."""
    match = SVG_PATTERN.search(raw)
    if match is None:
        return None
    svg = match.group()
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError:
        return None
    return svg


def svg_stats(svg: str) -> dict:
    root = ElementTree.fromstring(svg)
    tags: dict[str, int] = {}
    for element in root.iter():
        name = element.tag.split("}")[-1]
        tags[name] = tags.get(name, 0) + 1
    return {
        "svg_chars": len(svg),
        "svg_kb": round(len(svg.encode("utf-8")) / 1024, 1),
        "svg_elements": sum(tags.values()),
        "svg_tags": dict(sorted(tags.items(), key=lambda kv: -kv[1])[:10]),
    }
