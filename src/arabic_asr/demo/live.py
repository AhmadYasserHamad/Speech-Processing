"""Live mode: transcribe the microphone while the user speaks (WebSocket ``/ws/live``).

Whisper is not a streaming model, so this re-transcribes. The browser sends 16 kHz 16-bit
mono audio every ~100 ms. Every ``interval`` seconds the server looks at the audio since the
last finished sentence:

* if it contains speech followed by a pause (or has grown past ``MAX_OPEN_S``), that part is
  transcribed once more and sent as a *final* sentence, which never changes again;
* what is left is transcribed greedily and sent as *partial* text ("still listening").

Only the open sentence is re-decoded, so each update costs about the same however long the
session runs. Sessions stop at ``MAX_SESSION_S``. On "stop", the whole recording becomes a
normal job (beam search, word timestamps, readings) and the page opens its result.

Messages from the browser: binary audio, ``{"type": "start", "settings": {...},
"interval": 1.0}`` and ``{"type": "stop"}`` or ``{"type": "discard"}``. Messages to the
browser: ``ready``, ``partial``, ``final``, ``limit``, ``job`` and ``error``.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import List, Optional

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from arabic_asr.data.audio import TARGET_SR
from arabic_asr.demo.engine import DecodeSettings, Engine
from arabic_asr.inference.segmentation import speech_regions
from arabic_asr.inference.transcriber import split_long_audio

MAX_SESSION_S = 120.0
MAX_OPEN_S = 12.0          # an open sentence longer than this is cut at its quietest point
END_PAUSE_S = 0.6          # silence that closes a sentence
MIN_INTERVAL_S, MAX_INTERVAL_S = 0.5, 2.0


class LiveSession:
    def __init__(self, engine: Engine, settings: DecodeSettings):
        self.engine = engine
        self.settings = settings
        self.chunks: List[np.ndarray] = []
        self.n_samples = 0
        self.committed = 0          # samples already turned into final sentences
        self.decoded_upto = 0       # buffer length at the last decode
        self.limit_sent = False

    def add(self, pcm16: bytes) -> None:
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        self.chunks.append(audio)
        self.n_samples += len(audio)

    def audio(self) -> np.ndarray:
        if len(self.chunks) > 1:
            self.chunks = [np.concatenate(self.chunks)]
        return self.chunks[0] if self.chunks else np.zeros(0, dtype=np.float32)

    def _text(self, audio: np.ndarray) -> str:
        if len(audio) < 0.2 * TARGET_SR:
            return ""
        return self.engine.quick_text(audio, self.settings.model)

    def step(self, final: bool = False) -> List[dict]:
        """Decode what is new; returns the messages to send."""
        audio = self.audio()
        self.decoded_upto = len(audio)
        messages: List[dict] = []
        while True:
            open_part = audio[self.committed :]
            regions = speech_regions(open_part, TARGET_SR)
            if not regions:
                if final or len(open_part) > END_PAUSE_S * TARGET_SR * 3:
                    self.committed = len(audio)  # only silence: drop it
                break
            open_s = len(open_part) / TARGET_SR
            cut = None
            # A pause after the last region closes everything before it...
            if open_s - regions[-1][1] >= END_PAUSE_S:
                cut = regions[-1][1] + END_PAUSE_S / 2
            # ...as does a pause between regions once the sentence is long enough.
            elif len(regions) > 1 and regions[-1][0] - regions[-2][1] >= END_PAUSE_S and regions[-2][1] > 2.0:
                cut = (regions[-2][1] + regions[-1][0]) / 2
            if cut is None and open_s > MAX_OPEN_S:
                first = split_long_audio(open_part, TARGET_SR, max_s=MAX_OPEN_S, search_s=4.0)[0]
                cut = first[1] / TARGET_SR
            if cut is None and final:
                cut = open_s
            if cut is None:
                break
            start = self.committed
            end = start + int(cut * TARGET_SR)
            text = self._text(audio[start:end])
            if text:
                messages.append({"type": "final", "segment": {"start": round(start / TARGET_SR, 2),
                                                              "end": round(end / TARGET_SR, 2), "text": text}})
            self.committed = end
            if final and self.committed >= len(audio):
                break
        if not final:
            open_part = audio[self.committed :]
            text = self._text(open_part) if speech_regions(open_part, TARGET_SR) else ""
            messages.append({"type": "partial", "text": text, "seconds": round(len(audio) / TARGET_SR, 2)})
        return messages


async def live_session(ws: WebSocket, engine: Engine, jobs=None) -> None:
    await ws.accept()
    session: Optional[LiveSession] = None
    interval = 1.0
    stop = asyncio.Event()
    send_lock = asyncio.Lock()

    async def send(msg: dict) -> None:
        async with send_lock:
            await ws.send_text(json.dumps(msg, ensure_ascii=False))

    async def decoder() -> None:
        while not stop.is_set():
            await asyncio.sleep(interval)
            if session is None or session.n_samples == session.decoded_upto:
                continue
            for msg in await asyncio.to_thread(session.step):
                await send(msg)
            if session.n_samples >= MAX_SESSION_S * TARGET_SR and not session.limit_sent:
                session.limit_sent = True  # further audio is ignored; the page stops the session
                await send({"type": "limit", "seconds": MAX_SESSION_S})

    task = None
    data: dict = {}
    try:
        while not stop.is_set():
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                if session is not None and session.n_samples < MAX_SESSION_S * TARGET_SR:
                    session.add(message["bytes"])
                continue
            data = json.loads(message.get("text") or "{}")
            if data.get("type") == "start":
                settings = DecodeSettings.from_dict(data.get("settings"))
                if settings.model not in engine.models:
                    settings.model = engine.default_model
                interval = min(MAX_INTERVAL_S, max(MIN_INTERVAL_S, float(data.get("interval", 1.0))))
                session = LiveSession(engine, settings)
                await asyncio.to_thread(engine.transcriber, settings.model)  # load before audio piles up
                await send({"type": "ready", "max_seconds": MAX_SESSION_S})
                task = task or asyncio.create_task(decoder())
            elif data.get("type") == "interval":
                interval = min(MAX_INTERVAL_S, max(MIN_INTERVAL_S, float(data.get("value", interval))))
            elif data.get("type") in ("stop", "discard"):
                break
        stop.set()
        if task:
            await task
        if session is not None and data.get("type") == "stop" and session.n_samples:
            for msg in await asyncio.to_thread(session.step, True):
                await send(msg)
            if jobs is not None:
                job_id = await asyncio.to_thread(_save_as_job, jobs, session)
                await send({"type": "job", "id": job_id})
        await ws.close()
    except WebSocketDisconnect:
        stop.set()
    except Exception as err:  # noqa: BLE001
        stop.set()
        try:
            await send({"type": "error", "message": str(err)})
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


def _save_as_job(jobs, session: LiveSession) -> str:
    import soundfile as sf

    job_id, folder = jobs.new_job_dir()
    path = folder / "input.wav"
    sf.write(path, session.audio(), TARGET_SR, subtype="PCM_16")
    name = time.strftime("live_%Y-%m-%d_%H%M%S.wav")
    jobs.submit(job_id, path, name, session.settings)
    return job_id
