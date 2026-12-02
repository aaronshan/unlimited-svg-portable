"""FastAPI service for Unlimited-SVG portable.

Endpoints:
    GET  /healthz
    GET  /v1/backend
    POST /v1/svg          JSON response with the complete SVG
    POST /v1/svg/stream   SSE stream: start -> token* -> done | error
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import queue
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

# Must be set before importing transformers: trust_remote_code writes here.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf-home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from transformers import TextIteratorStreamer

from backend import ATTENTION_IMPLS, DEVICES, DTYPES, PROFILES, Backend
from engine import load_model, run_image

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


@dataclass
class Settings:
    model: str = "model"
    device: str = "auto"
    dtype: str = "auto"
    profile: str = "default"
    attention: str = "auto"
    allow_slow: bool = False
    api_key: str | None = None
    work_dir: str = "runs"
    max_upload_mb: int = 25


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _validate_params(temperature: float, max_new_tokens: int | None, size: int | None) -> None:
    if not 0.0 <= temperature <= 2.0:
        raise HTTPException(status_code=400, detail="temperature must be in [0, 2]")
    if max_new_tokens is not None and not 1 <= max_new_tokens <= 30000:
        raise HTTPException(
            status_code=400, detail="max_new_tokens must be in [1, 30000]"
        )
    if size is not None and not 256 <= size <= 2048:
        raise HTTPException(status_code=400, detail="size must be in [256, 2048]")


def _create_app(
    settings: Settings | None = None,
    *,
    backend=None,
    tokenizer=None,
    model=None,
) -> FastAPI:
    settings = settings or Settings()
    injected = backend is not None and tokenizer is not None and model is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if injected:
            resolved_backend, resolved_tokenizer, resolved_model = (
                backend,
                tokenizer,
                model,
            )
        else:
            resolved_backend = Backend.resolve(
                device=settings.device,
                dtype=settings.dtype,
                profile=settings.profile,
                attention=settings.attention,
            )
            if resolved_backend.device_name == "cpu" and not settings.allow_slow:
                raise RuntimeError(
                    "CPU inference is extremely slow; restart with --allow-slow"
                )
            resolved_tokenizer, resolved_model = load_model(
                settings.model, resolved_backend
            )
        app.state.backend = resolved_backend
        app.state.tokenizer = resolved_tokenizer
        app.state.model = resolved_model
        app.state.lock = asyncio.Lock()
        Path(settings.work_dir).mkdir(parents=True, exist_ok=True)
        logging.getLogger("uvicorn.error").info(
            "[serve] %s", resolved_backend.describe()
        )
        yield

    app = FastAPI(
        title="Unlimited-SVG Portable",
        version="0.2.0",
        description="Local image-to-SVG service (MPS/CUDA/CPU backends).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="invalid API key")

    async def read_upload(file: UploadFile) -> tuple[bytes, str]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"upload exceeds {settings.max_upload_mb}MB",
            )
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            suffix = ".png"
        return data, suffix

    @app.get("/healthz")
    def healthz():
        loaded = hasattr(app.state, "model")
        return {
            "status": "ok",
            "model_loaded": loaded,
            "backend": app.state.backend.describe() if loaded else None,
        }

    @app.get("/v1/backend", dependencies=[Depends(require_key)])
    def backend_info():
        return {
            "backend": app.state.backend.describe(),
            "model": settings.model,
            "endpoints": ["/v1/svg", "/v1/svg/stream", "/docs"],
        }

    @app.post("/v1/svg")
    async def generate_svg(
        file: UploadFile = File(...),
        temperature: float = Form(0.0),
        max_new_tokens: int | None = Form(None),
        size: int | None = Form(None),
        _=Depends(require_key),
    ):
        _validate_params(temperature, max_new_tokens, size)
        data, suffix = await read_upload(file)
        request_id = uuid.uuid4().hex
        started = time.time()

        async with app.state.lock:
            with tempfile.TemporaryDirectory(
                prefix=f"{request_id}-", dir=settings.work_dir
            ) as tmp:
                out_dir = Path(tmp)
                image_path = out_dir / f"input{suffix}"
                image_path.write_bytes(data)
                try:
                    stats = await asyncio.to_thread(
                        run_image,
                        app.state.tokenizer,
                        app.state.model,
                        app.state.backend,
                        image_path,
                        out_dir,
                        temperature=temperature,
                        size=size,
                        max_new_tokens=max_new_tokens,
                        progress_every=0,
                    )
                except Exception as exc:  # noqa: BLE001 - surface as HTTP 500
                    raise HTTPException(
                        status_code=500,
                        detail=f"{type(exc).__name__}: {exc}",
                    ) from exc

                svg_path = out_dir / "output.svg"
                svg = (
                    svg_path.read_text(encoding="utf-8")
                    if svg_path.exists()
                    else None
                )
                payload = {
                    "id": request_id,
                    "backend": app.state.backend.describe(),
                    "svg": svg,
                    "stats": stats,
                    "elapsed_seconds": round(time.time() - started, 2),
                }
                if svg is None:
                    raw_path = out_dir / "raw.txt"
                    raw = (
                        raw_path.read_text(encoding="utf-8")[:400]
                        if raw_path.exists()
                        else ""
                    )
                    return JSONResponse(
                        status_code=422,
                        content={
                            **payload,
                            "error": "no complete, XML-valid <svg> block",
                            "raw_excerpt": raw,
                        },
                    )
                return payload

    @app.post("/v1/svg/stream")
    async def generate_svg_stream(
        file: UploadFile = File(...),
        temperature: float = Form(0.0),
        max_new_tokens: int | None = Form(None),
        size: int | None = Form(None),
        _=Depends(require_key),
    ):
        _validate_params(temperature, max_new_tokens, size)
        data, suffix = await read_upload(file)
        request_id = uuid.uuid4().hex
        started = time.time()

        async def event_stream():
            async with app.state.lock:
                with tempfile.TemporaryDirectory(
                    prefix=f"{request_id}-", dir=settings.work_dir
                ) as tmp:
                    out_dir = Path(tmp)
                    image_path = out_dir / f"input{suffix}"
                    image_path.write_bytes(data)
                    streamer = TextIteratorStreamer(
                        app.state.tokenizer,
                        skip_prompt=True,
                        skip_special_tokens=True,
                    )
                    results: queue.Queue = queue.Queue()

                    def worker():
                        try:
                            stats = run_image(
                                app.state.tokenizer,
                                app.state.model,
                                app.state.backend,
                                image_path,
                                out_dir,
                                temperature=temperature,
                                size=size,
                                max_new_tokens=max_new_tokens,
                                progress_every=0,
                                streamer=streamer,
                            )
                            results.put(("done", stats))
                        except Exception as exc:  # noqa: BLE001 - sent to client
                            results.put(("error", f"{type(exc).__name__}: {exc}"))

                    thread = threading.Thread(target=worker, daemon=True)
                    thread.start()
                    yield sse_event(
                        "start",
                        {
                            "id": request_id,
                            "backend": app.state.backend.describe(),
                        },
                    )

                    while True:
                        try:
                            text = await asyncio.to_thread(
                                streamer.text_queue.get, True, 1.0
                            )
                        except queue.Empty:
                            if not thread.is_alive():
                                break
                            yield ": keepalive\n\n"
                            continue
                        if text is None:
                            break
                        if text:
                            yield sse_event("token", {"text": text})

                    thread.join(timeout=5)
                    try:
                        status, result = results.get_nowait()
                    except queue.Empty:
                        status, result = ("error", "worker did not return a result")

                    if status == "error":
                        yield sse_event("error", {"id": request_id, "error": result})
                        return

                    svg_path = out_dir / "output.svg"
                    svg = (
                        svg_path.read_text(encoding="utf-8")
                        if svg_path.exists()
                        else None
                    )
                    if svg is None:
                        yield sse_event(
                            "error",
                            {
                                "id": request_id,
                                "error": "no complete, XML-valid <svg> block",
                            },
                        )
                        return
                    yield sse_event(
                        "done",
                        {
                            "id": request_id,
                            "svg": svg,
                            "stats": result,
                            "elapsed_seconds": round(time.time() - started, 2),
                        },
                    )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/")
    def index():
        index_path = WEB_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return {"service": "unlimited-svg-portable", "docs": "/docs"}

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    return app


def create_app(
    settings: Settings | None = None,
    *,
    backend=None,
    tokenizer=None,
    model=None,
) -> FastAPI:
    return _create_app(
        settings, backend=backend, tokenizer=tokenizer, model=model
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Serve Unlimited-SVG over HTTP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="model")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--dtype", default="auto", choices=tuple(DTYPES))
    parser.add_argument("--profile", default="default", choices=tuple(PROFILES))
    parser.add_argument("--attention", default="auto", choices=ATTENTION_IMPLS)
    parser.add_argument("--allow-slow", action="store_true")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("SVG_API_KEY"),
        help="optional X-API-Key value; defaults to SVG_API_KEY",
    )
    parser.add_argument("--work-dir", default="runs")
    parser.add_argument("--max-upload-mb", type=int, default=25)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level.upper())
    settings = Settings(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        profile=args.profile,
        attention=args.attention,
        allow_slow=args.allow_slow,
        api_key=args.api_key,
        work_dir=args.work_dir,
        max_upload_mb=args.max_upload_mb,
    )
    app = create_app(settings)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
