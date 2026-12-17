"""Transcript exports: plain text, SRT and WebVTT subtitles, and JSON.

They work on the result's ``segments`` (each with start, end, text and optional words), as
sent back by the page, so corrections made in the browser are included.
"""

from __future__ import annotations

import json
from typing import Dict, List, Sequence

MAX_CUE_CHARS = 84   # two subtitle lines of ~42 characters
MAX_CUE_S = 6.0


def timestamp(seconds: float, sep: str = ",") -> str:
    """12.5 -> '00:00:12,500' (SRT) or '00:00:12.500' with sep='.' (VTT)."""
    ms = int(round(max(0.0, seconds) * 1000))
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _words(segment: Dict) -> List[Dict]:
    """The segment's words that still have text (a word removed in the browser is empty)."""
    return [w for w in segment.get("words") or [] if (w.get("text") or "").strip()]


def segment_text(segment: Dict) -> str:
    if segment.get("words"):
        return " ".join(w["text"].strip() for w in _words(segment))
    return (segment.get("text") or "").strip()


def subtitle_cues(segments: Sequence[Dict], max_chars: int = MAX_CUE_CHARS,
                  max_s: float = MAX_CUE_S) -> List[Dict]:
    """Cues of at most ``max_chars``/``max_s``, split between words when word times exist."""
    cues: List[Dict] = []
    for seg in segments:
        words = _words(seg)
        if not words or any(w.get("start") is None or w.get("end") is None for w in words):
            text = segment_text(seg)
            if text:
                cues.append({"start": seg["start"], "end": seg["end"], "text": text})
            continue
        current: List[Dict] = []
        for word in words:
            if current:
                text = " ".join(w["text"] for w in current + [word])
                if len(text) > max_chars or word["end"] - current[0]["start"] > max_s:
                    cues.append(_cue(current, seg))
                    current = []
            current.append(word)
        if current:
            cues.append(_cue(current, seg, last=True))
    return cues


def _cue(words: List[Dict], seg: Dict, last: bool = False) -> Dict:
    return {"start": words[0]["start"], "end": seg["end"] if last else words[-1]["end"],
            "text": " ".join(w["text"] for w in words)}


def _wrap(text: str, width: int = MAX_CUE_CHARS // 2) -> str:
    """Break a cue into two balanced lines at a space."""
    if len(text) <= width:
        return text
    words = text.split()
    best, best_diff = 1, len(text)
    for k in range(1, len(words)):
        diff = abs(len(" ".join(words[:k])) - len(" ".join(words[k:])))
        if diff < best_diff:
            best, best_diff = k, diff
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


def to_txt(segments: Sequence[Dict]) -> str:
    return "\n".join(t for t in (segment_text(s) for s in segments) if t) + "\n"


def to_srt(segments: Sequence[Dict]) -> str:
    blocks = [f"{i}\n{timestamp(c['start'])} --> {timestamp(c['end'])}\n{_wrap(c['text'])}\n"
              for i, c in enumerate(subtitle_cues(segments), start=1)]
    return "\n".join(blocks)


def to_vtt(segments: Sequence[Dict]) -> str:
    blocks = [f"{timestamp(c['start'], '.')} --> {timestamp(c['end'], '.')}\n{_wrap(c['text'])}\n"
              for c in subtitle_cues(segments)]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_json(result: Dict) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2)


EXPORTERS = {"txt": ("text/plain", to_txt), "srt": ("application/x-subrip", to_srt),
             "vtt": ("text/vtt", to_vtt)}
