"""FFmpeg helpers: read any audio or video file as 16 kHz mono, and burn subtitles into video.

FFmpeg comes from PATH if installed, otherwise from the ``imageio-ffmpeg`` package, which
ships a static binary (with libass, so subtitles can be rendered on any machine).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from arabic_asr.data.audio import TARGET_SR

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".webm"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as err:  # noqa: BLE001
        raise RuntimeError("FFmpeg not found: install it, or `pip install imageio-ffmpeg`") from err


@dataclass
class MediaInfo:
    duration_s: float
    has_audio: bool
    has_video: bool
    width: Optional[int] = None
    height: Optional[int] = None


def _run(args, timeout: float, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", *args], capture_output=True,
                          timeout=timeout, check=False, **kwargs)


def probe(path: Path, timeout: float = 30) -> MediaInfo:
    """Duration and stream types, parsed from ``ffmpeg -i`` (imageio-ffmpeg has no ffprobe)."""
    err = _run(["-i", str(path)], timeout).stderr.decode("utf-8", "replace")
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", err)
    duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    video = re.search(r"Stream #\S+.*?: Video: (?!.*attached pic).*?(\d{2,5})x(\d{2,5})", err)
    return MediaInfo(duration_s=duration, has_audio=bool(re.search(r"Stream #\S+.*?: Audio:", err)),
                     has_video=bool(video), width=int(video.group(1)) if video else None,
                     height=int(video.group(2)) if video else None)


def extract_audio(path: Path, sr: int = TARGET_SR, timeout: float = 600) -> np.ndarray:
    """Decode the first audio track of any audio or video file to mono float32 at ``sr``."""
    proc = _run(["-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sr),
                 "-f", "s16le", "-acodec", "pcm_s16le", "-"], timeout)
    if proc.returncode != 0 or not proc.stdout:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
        raise ValueError(f"Could not read an audio track from this file ({tail[0]})")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def burn_subtitles(video: Path, subtitles_srt: Path, out: Path, font_dir: Optional[Path] = None,
                   font_name: str = "Alexandria", timeout: float = 1800) -> Path:
    """Re-encode ``video`` with the subtitles drawn on the picture (libass shapes Arabic
    correctly when given an Arabic font, hence ``font_dir``)."""
    def esc(p: Path) -> str:  # filter-graph escaping for paths
        return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")

    style = (f"FontName={font_name},FontSize=22,PrimaryColour=&H00FFFFFF,BackColour=&H99111111,"
             "BorderStyle=3,Outline=1,Shadow=0,MarginV=28,Alignment=2")
    filt = f"subtitles='{esc(subtitles_srt)}':force_style='{style}'"
    if font_dir:
        filt = f"subtitles='{esc(subtitles_srt)}':fontsdir='{esc(font_dir)}':force_style='{style}'"
    proc = _run(["-y", "-i", str(video), "-vf", filt, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                 "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)], timeout)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise RuntimeError("FFmpeg could not burn the subtitles: " + " / ".join(tail))
    return out
