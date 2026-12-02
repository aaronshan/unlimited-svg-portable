import queue
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

import serve

SVG = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'


class FakeBackend:
    device_name = "cpu"
    size = 2048
    max_new_tokens = 30000

    def describe(self):
        return "device=cpu dtype=fp32 attention=eager autocast=False profile=default"


class FakeStreamer:
    def __init__(self, *args, **kwargs):
        self.text_queue = queue.Queue()
        self.text_queue.put("<svg>")
        self.text_queue.put("</svg>")
        self.text_queue.put(None)


def make_app(tmp_path, api_key=None):
    settings = serve.Settings(
        work_dir=str(tmp_path / "runs"),
        api_key=api_key,
        model="unused",
    )
    return serve.create_app(
        settings,
        backend=FakeBackend(),
        tokenizer=object(),
        model=object(),
    )


def fake_run_image(
    tokenizer,
    model,
    backend,
    image_path,
    out_dir,
    *,
    temperature=0.0,
    size=None,
    max_new_tokens=None,
    progress_every=0,
    streamer=None,
    load_seconds=None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "output.svg").write_text(SVG, encoding="utf-8")
    (out_dir / "raw.txt").write_text(SVG, encoding="utf-8")
    stats = {
        "device": "cpu",
        "infer_seconds": 0.01,
        "svg_ok": True,
        "svg_kb": 0.1,
        "temperature": temperature,
        "size": size or 2048,
        "max_new_tokens": max_new_tokens or 30000,
    }
    if streamer is not None:
        streamer.text_queue.put("<svg>")
        streamer.text_queue.put("</svg>")
        streamer.text_queue.put(None)
    return stats


def test_health_and_backend_info(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        info = client.get("/v1/backend")
        assert info.status_code == 200
        assert "device=cpu" in info.json()["backend"]


def test_generate_json_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "run_image", fake_run_image)
    app = make_app(tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/v1/svg",
            files={"file": ("input.png", b"not-a-real-image", "image/png")},
            data={"temperature": "0", "max_new_tokens": "64"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["svg"] == SVG
        assert payload["stats"]["svg_ok"] is True

        bad = client.post(
            "/v1/svg",
            files={"file": ("input.png", b"x", "image/png")},
            data={"max_new_tokens": "0"},
        )
        assert bad.status_code == 400


def test_stream_sse(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "run_image", fake_run_image)
    monkeypatch.setattr(serve, "TextIteratorStreamer", FakeStreamer)
    app = make_app(tmp_path)
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/svg/stream",
            files={"file": ("input.png", b"not-a-real-image", "image/png")},
            data={"max_new_tokens": "64"},
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())
        assert "event: token" in body
        assert "event: done" in body
        assert "<svg" in body


def test_api_key(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "run_image", fake_run_image)
    app = make_app(tmp_path, api_key="secret")
    with TestClient(app) as client:
        response = client.post(
            "/v1/svg",
            files={"file": ("input.png", b"x", "image/png")},
        )
        assert response.status_code == 401
        ok = client.post(
            "/v1/svg",
            files={"file": ("input.png", b"x", "image/png")},
            headers={"X-API-Key": "secret"},
        )
        assert ok.status_code == 200
