"""Background transcription jobs: an upload becomes a job that a worker thread processes
while the page polls its progress (a long video would otherwise time out the request)."""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from arabic_asr.data.audio import TARGET_SR
from arabic_asr.demo.engine import DecodeSettings, Engine, waveform_peaks
from arabic_asr.demo.media import VIDEO_EXTENSIONS, extract_audio, probe
from arabic_asr.utils import get_logger


@dataclass
class Job:
    id: str
    name: str
    path: Path
    settings: DecodeSettings
    size_bytes: int
    status: str = "queued"          # queued -> running -> done | error
    stage: str = "Waiting"
    progress: float = 0.0
    result: Optional[Dict] = None
    error: Optional[str] = None
    kind: str = "audio"             # or "video" (the page shows a video player)
    created: float = field(default_factory=time.time)

    def public(self, with_result: bool = True) -> Dict:
        out = {"id": self.id, "name": self.name, "status": self.status, "stage": self.stage,
               "progress": round(self.progress, 3), "kind": self.kind, "size_bytes": self.size_bytes,
               "error": self.error}
        if with_result and self.result is not None:
            out["result"] = self.result
        return out


class JobManager:
    def __init__(self, engine: Engine, work_dir: Path, max_duration_s: float = 20 * 60, keep: int = 50):
        self.engine = engine
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.max_duration_s = max_duration_s
        self.keep = keep
        self.jobs: Dict[str, Job] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._worker = threading.Thread(target=self._run, name="transcription-worker", daemon=True)
        self._worker.start()

    def new_job_dir(self) -> tuple:
        job_id = uuid.uuid4().hex[:12]
        folder = self.work_dir / job_id
        folder.mkdir(parents=True, exist_ok=True)
        return job_id, folder

    def submit(self, job_id: str, path: Path, name: str, settings: DecodeSettings) -> Job:
        job = Job(id=job_id, name=name, path=path, settings=settings, size_bytes=path.stat().st_size,
                  kind="video" if path.suffix.lower() in VIDEO_EXTENSIONS else "audio")
        self.jobs[job_id] = job
        self._queue.put(job_id)
        self._forget_old()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def _forget_old(self) -> None:
        done = sorted((j for j in self.jobs.values() if j.status in ("done", "error")), key=lambda j: j.created)
        for job in done[: max(0, len(self.jobs) - self.keep)]:
            self.jobs.pop(job.id, None)

    def _run(self) -> None:
        while True:
            job = self.jobs.get(self._queue.get())
            if job is None:
                continue
            try:
                self._process(job)
            except Exception as err:  # noqa: BLE001 - report any failure on the page
                get_logger().error("Job %s failed:\n%s", job.id, traceback.format_exc())
                job.status, job.error, job.stage = "error", str(err) or err.__class__.__name__, "Failed"

    def _process(self, job: Job) -> None:
        job.status, job.stage = "running", "Extracting audio"
        t0 = time.time()
        info = probe(job.path)
        if not info.has_audio:
            raise ValueError("This file has no audio track")
        if info.duration_s > self.max_duration_s:
            raise ValueError(f"The file is {info.duration_s / 60:.1f} min long; the limit is "
                             f"{self.max_duration_s / 60:.0f} min")
        audio = extract_audio(job.path)
        job.kind = "video" if info.has_video else "audio"
        extract_s = time.time() - t0

        def progress(stage: str, frac: float) -> None:
            job.stage, job.progress = stage, 0.05 + 0.9 * frac

        result = self.engine.transcribe(audio, job.settings, progress)
        result["timing"]["extract_s"] = round(extract_s, 3)
        result["timing"]["total_s"] = round(result["timing"]["total_s"] + extract_s, 3)
        duration = len(audio) / TARGET_SR
        result["timing"]["real_time_factor"] = round(result["timing"]["total_s"] / max(duration, 1e-6), 3)
        result["timing"]["device"] = str(self.engine.transcriber(job.settings.model).device)
        result.update(id=job.id, name=job.name, kind=job.kind, size_bytes=job.size_bytes,
                      video={"width": info.width, "height": info.height} if info.has_video else None,
                      waveform=waveform_peaks(audio), media_url=f"/api/jobs/{job.id}/media")
        job.result, job.status, job.stage, job.progress = result, "done", "Done", 1.0
