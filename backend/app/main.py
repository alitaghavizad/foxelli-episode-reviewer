"""HTTP API. The visitor's Gemini key arrives in the X-Api-Key header, lives only in memory for the job,
and is never logged, stored or echoed back."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, load_models_cfg
from .jobs import JobStore
from .pipeline.review import run_review
from .schemas import ReviewResult
from .vision.base import estimate_cost
from .vision.mock import MockVisionClient

KEY_RE = re.compile(r"(?:AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-\.]{20,})")   # both Google key formats


class RedactKeys(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = KEY_RE.sub("[redacted-key]", str(record.msg))
        if isinstance(record.args, tuple):
            # redact strings only: other types (the %d status code in access logs) must stay as they are
            record.args = tuple(KEY_RE.sub("[redacted-key]", a) if isinstance(a, str) else a for a in record.args)
        return True


for _name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(_name).addFilter(RedactKeys())
log = logging.getLogger("episode")

VISION_MODE = os.environ.get("EPISODE_VISION", "gemini")     # "mock" for development and tests
JOBS_DIR = Path(os.environ.get("EPISODE_JOBS_DIR", ROOT / "jobs"))
FRONTEND = ROOT / "frontend"
RATE_LIMIT = int(os.environ.get("EPISODE_RATE_PER_MIN", "6"))

app = FastAPI(title="Episode Reviewer", docs_url=None, redoc_url=None)
store = JobStore(JOBS_DIR)
_hits: dict[str, deque] = defaultdict(deque)


def make_client(key: str | None):
    if VISION_MODE == "mock":
        return MockVisionClient()
    if not key:
        raise HTTPException(401, "Enter your Gemini API key.")
    from .vision.gemini import GeminiVisionClient
    return GeminiVisionClient(key)


def _rate_limit(ip: str) -> None:
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests, try again in a minute.")
    q.append(now)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "vision": VISION_MODE, "busy": store.busy()}


@app.get("/api/limits")
def limits() -> dict:
    lim = load_models_cfg()["limits"]
    return {**lim, "vision": VISION_MODE}


@app.post("/api/estimate")
async def estimate(request: Request) -> dict:
    body = await request.json()
    try:
        dur = float(body["duration_s"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "duration_s is required")
    if dur <= 0:
        raise HTTPException(400, "duration_s must be positive")
    return estimate_cost(dur)


def _worker(job_id: str, client, series=None) -> None:
    job = store.get(job_id)
    if job is None:
        return
    with store.run_lock:
        job.status = "running"
        try:
            res = run_review(job.video, client, job.workdir / "work", job.emit, series=series,
                             series_name=series.name if series else "")
            job.result = res
            job.status = "done"
        except Exception as e:                       # report a clean message, never the key
            job.status = "error"
            job.error = KEY_RE.sub("[redacted-key]", f"{type(e).__name__}: {e}")[:300]
            log.warning("review failed for job %s: %s", job.id, job.error)
        finally:
            for p in (job.workdir / "work").glob("**/*.jpg"):    # free disk; keep the video for the player
                p.unlink(missing_ok=True)
            job.emit("done" if job.status == "done" else "error", 1.0, job.error or "finished")


async def _read_series(series: UploadFile | None, cast: list[UploadFile]):
    """Optional series bible (JSON) and cast reference images. Bad or oversized extras are ignored, never fatal."""
    from .strategist.series import from_parts
    st = load_models_cfg()["strategist"]
    raw = None
    if series is not None and series.filename:
        raw = await series.read(300_000)
    images: dict[str, bytes] = {}
    for f in cast[: int(st["cast_images"])]:
        if f.filename:
            data = await f.read(4_000_000)
            if data:
                images[Path(f.filename).stem[:40]] = data
    if raw is None and not images:
        return None
    return from_parts(raw, images, int(st["series_chars"]), int(st["cast_images"]))


@app.post("/api/reviews")
async def create_review(request: Request, file: UploadFile = File(...), series: UploadFile | None = File(default=None),
                        cast: list[UploadFile] = File(default=[]), x_api_key: str | None = Header(default=None)):
    ip = request.client.host if request.client else "?"
    _rate_limit(ip)
    store.sweep()
    if store.busy():
        raise HTTPException(429, "The server is busy with another review. Try again in a minute.")
    client = make_client(x_api_key)
    lim = load_models_cfg()["limits"]
    max_bytes = int(lim["max_upload_mb"]) * 1024 * 1024
    job = store.new()
    size = 0
    try:
        with open(job.video, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"File is larger than {lim['max_upload_mb']} MB.")
                f.write(chunk)
        if VISION_MODE != "mock":
            try:
                await asyncio.to_thread(client.check_key)
            except Exception:
                raise HTTPException(401, "The Gemini API key was rejected. Check it and try again.")
    except HTTPException:
        store.delete(job.id)
        raise
    series_ctx = await _read_series(series, cast)
    job.emit("queued", 0.0, "queued")
    threading.Thread(target=_worker, args=(job.id, client, series_ctx), daemon=True).start()
    return {"job_id": job.id}


@app.get("/api/reviews/{job_id}/events")
async def events(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")

    async def gen():
        i = 0
        while True:
            while i < len(job.events):
                yield f"data: {json.dumps(job.events[i])}\n\n"
                i += 1
            if job.status in ("done", "error") and i >= len(job.events):
                yield f"event: end\ndata: {json.dumps({'status': job.status})}\n\n"
                return
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/reviews/{job_id}")
def result(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    if job.status == "error":
        return JSONResponse({"status": "error", "error": job.error}, status_code=200)
    if job.status != "done" or job.result is None:
        return JSONResponse({"status": job.status}, status_code=202)
    return {"status": "done", **job.result.model_dump()}


@app.get("/api/reviews/{job_id}/video")
def video(job_id: str):
    job = store.get(job_id)
    if job is None or not job.video.exists():
        raise HTTPException(404, "unknown job")
    return FileResponse(job.video, media_type="video/mp4")      # supports range requests for seeking


@app.delete("/api/reviews/{job_id}")
def delete(job_id: str) -> dict:
    store.delete(job_id)
    return {"deleted": True}


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")
