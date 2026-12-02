from svg_utils import extract_svg, svg_stats

VALID = (
    '<svg xmlns="http://www.w3.org/2000/svg">'
    '<g><path d="M0 0"/></g>'
    "</svg>"
)


def test_extract_with_surrounding_text():
    raw = "thinking...\n" + VALID + "\n<｜end▁of▁sentence｜>"
    assert extract_svg(raw) == VALID


def test_no_svg():
    assert extract_svg("no svg here") is None


def test_malformed_svg_is_rejected():
    assert extract_svg("<svg><path></svg>") is None


def test_svg_stats():
    stats = svg_stats(VALID)
    assert stats["svg_elements"] == 3
    assert stats["svg_tags"]["path"] == 1
    assert stats["svg_chars"] == len(VALID)
    assert stats["svg_kb"] > 0
