import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "benchmark" / "manifest.json"


def test_manifest_entries_are_valid():
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert entries
    names = [entry["name"] for entry in entries]
    assert len(names) == len(set(names))
    for entry in entries:
        assert (ROOT / entry["image"]).exists(), entry["image"]
        assert isinstance(entry.get("expected_text", []), list)
        assert 0.0 <= float(entry.get("temperature", 0.0)) <= 1.0
