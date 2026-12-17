"""Split long recordings into sentence-sized speech segments at pauses (used by the demo, 1C6).

Our models were trained on single utterances of a few seconds (Common Voice and MASC clips),
so a long recording is transcribed piece by piece: each segment becomes one block of the
transcript and one or more subtitles, with its own start and end time.

A frame is speech when its energy is clearly above the recording's noise floor (an adaptive
threshold, so quiet and loud recordings both work). Speech regions separated by short gaps
are joined; consecutive regions are then grouped into segments of at most ``max_segment_s``,
breaking at the longest pauses. A region longer than that is cut at its quietest point.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from arabic_asr.inference.transcriber import split_long_audio

FRAME_S = 0.025
HOP_S = 0.010


def frame_energy_db(audio: np.ndarray, sr: int) -> np.ndarray:
    """RMS energy (dB) of 25 ms frames every 10 ms."""
    frame, hop = int(FRAME_S * sr), int(HOP_S * sr)
    if len(audio) < frame:
        audio = np.pad(audio, (0, frame - len(audio)))
    n = 1 + (len(audio) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(audio[idx].astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-10)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end) index pairs of the True runs in ``mask``."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def speech_regions(audio: np.ndarray, sr: int = 16000, min_gap_s: float = 0.3,
                   min_speech_s: float = 0.2) -> List[Tuple[float, float]]:
    """Speech regions (start_s, end_s): frames above the adaptive threshold, gaps shorter
    than ``min_gap_s`` filled, regions shorter than ``min_speech_s`` dropped."""
    if len(audio) == 0:
        return []
    db = frame_energy_db(audio, sr)
    floor, peak = np.percentile(db, 10), np.percentile(db, 99)
    if peak < -60:  # digital silence
        return []
    if peak - floor < 6:  # no audible contrast (constant noise or speech throughout)
        return [(0.0, len(audio) / sr)]
    threshold = max(floor + max(6.0, 0.3 * (peak - floor)), peak - 45)
    regions = _runs(db > threshold)
    merged: List[List[int]] = []
    for start, end in regions:
        if merged and (start - merged[-1][1]) * HOP_S < min_gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    duration = len(audio) / sr
    out = []
    for start, end in merged:
        s, e = start * HOP_S, min(duration, end * HOP_S + FRAME_S)
        if e - s >= min_speech_s:
            out.append((s, e))
    return out


def speech_segments(audio: np.ndarray, sr: int = 16000, max_segment_s: float = 12.0,
                    max_join_gap_s: float = 1.0, pad_s: float = 0.15) -> List[Tuple[int, int]]:
    """Sample bounds [(start, end)] of sentence-sized segments covering all detected speech."""
    regions = speech_regions(audio, sr)
    if not regions:
        return []
    # Group regions into segments: join the next region while the segment stays short enough
    # and the pause before it is not a long one.
    groups: List[List[float]] = [list(regions[0])]
    for start, end in regions[1:]:
        if end - groups[-1][0] <= max_segment_s and start - groups[-1][1] <= max_join_gap_s:
            groups[-1][1] = end
        else:
            groups.append([start, end])
    duration = len(audio) / sr
    bounds: List[Tuple[int, int]] = []
    for k, (start, end) in enumerate(groups):
        # Pad into the surrounding silence without reaching the neighbouring segments.
        lo = max(0.0, start - pad_s, (groups[k - 1][1] + start) / 2 if k else 0.0)
        hi = min(duration, end + pad_s, (end + groups[k + 1][0]) / 2 if k + 1 < len(groups) else duration)
        s, e = int(lo * sr), int(hi * sr)
        if (e - s) / sr > max_segment_s:  # one long breathless stretch: cut at quiet points
            bounds.extend((s + a, s + b) for a, b in split_long_audio(audio[s:e], sr, max_s=max_segment_s,
                                                                         search_s=min(5.0, max_segment_s / 3)))
        else:
            bounds.append((s, e))
    return bounds
