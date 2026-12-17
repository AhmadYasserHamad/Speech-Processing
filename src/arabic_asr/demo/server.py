"""FastAPI app for the دَوِّنْ demo (1C6): serves the pages in ``demo/`` and a small JSON API.

    POST /api/jobs                upload audio or video + settings -> job id
    POST /api/jobs/sample/{id}    the same for a bundled sample clip
    GET  /api/jobs/{id}           status, progress and, when done, the transcript
    GET  /api/jobs/{id}/media     the uploaded file (for the audio/video player)
    POST /api/jobs/{id}/burn      the video re-encoded with the (corrected) subtitles drawn on it
    POST /api/export/{fmt}        TXT / SRT / VTT / JSON from the (corrected) transcript
    POST /api/evaluate            WER / CER / word alignment against a reference
    GET  /api/info, /api/results  models and settings; our test-set results
    WS   /ws/live                 live transcription from the microphone (see live.py)
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from arabic_asr.demo.engine import DecodeSettings, Engine
from arabic_asr.demo.exports import EXPORTERS, to_json, to_srt
from arabic_asr.demo.jobs import JobManager
from arabic_asr.demo.media import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, burn_subtitles
from arabic_asr.demo.scoring import PRESETS, score_pair, test_set_results

PAGES = {"/": "index.html", "/transcribe": "transcribe.html", "/result": "result.html",
         "/live": "live.html", "/evaluate": "evaluate.html"}
ALLOWED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
RESULT_RUNS = {"e2": "e2_pooled", "e1": "e1_msa"}


class ExportRequest(BaseModel):
    name: str = "transcript"
    segments: List[Dict]
    result: Optional[Dict] = None


class EvaluateRequest(BaseModel):
    hypothesis: str
    reference: str
    preset: Optional[str] = None
    options: Optional[Dict[str, bool]] = None


class BurnRequest(BaseModel):
    segments: List[Dict]


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^\w\-. ]+", "_", Path(name).stem, flags=re.UNICODE).strip() or "transcript"
    return stem[:80]


def _attachment(text: str, media_type: str, filename: str) -> Response:
    from urllib.parse import quote

    return Response(content=text.encode("utf-8"), media_type=f"{media_type}; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"})


def create_app(engine: Engine, web_dir: Path, results_dir: Optional[Path] = None,
               work_dir: Optional[Path] = None, max_upload_mb: int = 500,
               max_duration_min: float = 20.0) -> FastAPI:
    web_dir = Path(web_dir)
    work_dir = Path(work_dir or tempfile.mkdtemp(prefix="dawwin-"))
    jobs = JobManager(engine, work_dir, max_duration_s=max_duration_min * 60)
    samples_path = web_dir / "samples" / "samples.json"
    samples: List[Dict] = json.loads(samples_path.read_text(encoding="utf-8")) if samples_path.exists() else []
    font_dir = web_dir / "static" / "fonts"
    cache: Dict[str, object] = {}

    app = FastAPI(title="دَوِّنْ · Arabic speech to text", docs_url="/api/docs", redoc_url=None)
    app.state.engine, app.state.jobs = engine, jobs

    @app.middleware("http")
    async def revalidate_static(request, call_next):
        # Pages, scripts and styles are tiny and served locally: always revalidate, so an edited
        # page never runs with a stale cached script.
        response = await call_next(request)
        if request.url.path.startswith("/static/") or request.url.path in PAGES:
            response.headers["Cache-Control"] = "no-cache"
        return response
    app.mount("/static", StaticFiles(directory=web_dir / "static"), name="static")
    if (web_dir / "samples").exists():
        app.mount("/samples", StaticFiles(directory=web_dir / "samples"), name="samples")

    for route, filename in PAGES.items():
        def page(filename: str = filename) -> HTMLResponse:
            path = web_dir / filename
            if not path.exists():
                raise HTTPException(404, "Page not found")
            return HTMLResponse(path.read_text(encoding="utf-8"))
        app.add_api_route(route, page, methods=["GET"], include_in_schema=False)

    @app.get("/api/info")
    def info() -> Dict:
        return {**engine.info(), "samples": samples, "max_upload_mb": max_upload_mb,
                "max_duration_min": max_duration_min,
                "formats": {"audio": sorted(e[1:] for e in AUDIO_EXTENSIONS - {".webm"}),
                            "video": sorted(e[1:] for e in VIDEO_EXTENSIONS)}}

    def _settings(raw: Optional[str]) -> DecodeSettings:
        try:
            settings = DecodeSettings.from_dict(json.loads(raw) if raw else {})
        except (ValueError, TypeError) as err:
            raise HTTPException(400, f"Bad settings: {err}") from err
        if settings.model not in engine.models:
            raise HTTPException(400, f"Unknown model {settings.model!r}")
        return settings

    @app.post("/api/jobs")
    def create_job(file: UploadFile = File(...), settings: Optional[str] = Form(None)) -> Dict:
        name = Path(file.filename or "recording.webm").name
        ext = Path(name).suffix.lower() or ".webm"
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type {ext}")
        decode = _settings(settings)
        job_id, folder = jobs.new_job_dir()
        dest = folder / f"input{ext}"
        limit, size = max_upload_mb * 1024 * 1024, 0
        with dest.open("wb") as out:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    out.close()
                    shutil.rmtree(folder, ignore_errors=True)
                    raise HTTPException(413, f"File larger than {max_upload_mb} MB")
                out.write(chunk)
        return jobs.submit(job_id, dest, name, decode).public()

    @app.post("/api/jobs/sample/{sample_id}")
    def create_sample_job(sample_id: str, settings: Optional[Dict] = None) -> Dict:
        sample = next((s for s in samples if s["id"] == sample_id), None)
        if sample is None:
            raise HTTPException(404, "Unknown sample")
        decode = _settings(json.dumps(settings or {}))
        src = web_dir / "samples" / sample["file"]
        job_id, folder = jobs.new_job_dir()
        dest = folder / f"input{src.suffix.lower()}"
        shutil.copyfile(src, dest)
        return jobs.submit(job_id, dest, sample["file"], decode).public()

    def _job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "This transcription is no longer on the server; please run it again")
        return job

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict:
        return _job(job_id).public()

    @app.get("/api/jobs/{job_id}/media")
    def get_media(job_id: str) -> FileResponse:
        job = _job(job_id)
        media_type = mimetypes.guess_type(job.path.name)[0] or "application/octet-stream"
        return FileResponse(job.path, media_type=media_type)

    @app.post("/api/jobs/{job_id}/burn")
    def burn(job_id: str, req: BurnRequest) -> FileResponse:
        job = _job(job_id)
        if job.kind != "video":
            raise HTTPException(400, "Only videos can get burned-in subtitles")
        srt = job.path.parent / "subtitles.srt"
        srt.write_text(to_srt(req.segments), encoding="utf-8")
        out = job.path.parent / f"{_safe_stem(job.name)}_subtitled.mp4"
        try:
            burn_subtitles(job.path, srt, out, font_dir=font_dir if font_dir.exists() else None)
        except RuntimeError as err:
            raise HTTPException(500, str(err)) from err
        return FileResponse(out, media_type="video/mp4", filename=out.name)

    @app.post("/api/export/{fmt}")
    def export(fmt: str, req: ExportRequest) -> Response:
        stem = _safe_stem(req.name)
        if fmt == "json":
            payload = {**(req.result or {}), "segments": req.segments}
            payload.pop("waveform", None)
            return _attachment(to_json(payload), "application/json", f"{stem}.json")
        if fmt not in EXPORTERS:
            raise HTTPException(404, f"Unknown format {fmt}")
        media_type, fn = EXPORTERS[fmt]
        return _attachment(fn(req.segments), media_type, f"{stem}.{fmt}")

    @app.post("/api/evaluate")
    def evaluate(req: EvaluateRequest) -> Dict:
        if req.preset and req.preset not in PRESETS:
            raise HTTPException(400, f"Unknown preset {req.preset}")
        options = PRESETS[req.preset] if req.preset else req.options
        return score_pair(req.hypothesis, req.reference, options)

    @app.get("/api/results")
    def results() -> JSONResponse:
        if "results" not in cache:
            cache["results"] = test_set_results(results_dir, RESULT_RUNS) if results_dir else []
        return JSONResponse(cache["results"])

    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        from arabic_asr.demo.live import live_session

        await live_session(ws, engine, jobs)

    return app
