"""The demo's speech-to-text engine: our Transcriber plus what the pages show.

For one recording it produces sentence segments (split at pauses), each with

* the best transcript and its confidence (exp of the mean token log-probability);
* words with start/end times and confidence (``inference/timing.py``);
* the n-best "readings" from beam search, each with its share of the probability mass;
* per-word alternatives: the readings lined up against the best one word by word.

Models are loaded on first use and kept; one lock serialises all decoding, since a single
Transcriber is not thread-safe and the CPU or GPU is busy anyway.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from arabic_asr.data.audio import TARGET_SR
from arabic_asr.evaluation.metrics import word_alignment
from arabic_asr.inference.segmentation import speech_regions, speech_segments
from arabic_asr.inference.timing import snap_to_speech
from arabic_asr.inference.transcriber import Hypothesis, Transcriber
from arabic_asr.utils import get_logger

MAX_BEAMS = 5
LOW_CONFIDENCE = 0.70      # words below this are highlighted and marked on the waveform
MEDIUM_CONFIDENCE = 0.85   # 70-85% gets a dotted underline
NO_WORD = ""               # a reading that leaves the word out

Progress = Callable[[str, float], None]


@dataclass
class ModelSpec:
    key: str
    source: str           # Hugging Face id or checkpoint directory
    label: str
    description: str = ""


@dataclass
class DecodeSettings:
    model: str = "e2"
    beams: int = 1                # 1 = greedy decoding (the paper's)
    lm: bool = False              # n-gram LM rescoring (beam search only)
    alternatives: bool = True     # keep the n-best readings and per-word alternatives
    word_timestamps: bool = True  # False: sentence times only

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> "DecodeSettings":
        data = data or {}
        s = cls(model=str(data.get("model", cls.model)),
                beams=int(data.get("beams", cls.beams)),
                lm=bool(data.get("lm", cls.lm)),
                alternatives=bool(data.get("alternatives", cls.alternatives)),
                word_timestamps=bool(data.get("word_timestamps", cls.word_timestamps)))
        s.beams = max(1, min(MAX_BEAMS, s.beams))
        if s.beams == 1:
            s.lm = False
        return s

    def to_dict(self) -> Dict:
        return {"model": self.model, "beams": self.beams, "lm": self.lm,
                "alternatives": self.alternatives, "word_timestamps": self.word_timestamps}


def reading_shares(hyps: Sequence[Hypothesis]) -> List[float]:
    """Each reading's share of the probability mass among the n-best (softmax of its total
    score: log-probability, plus the weighted LM score when rescoring)."""
    scores = np.array([h.score if h.score is not None else h.am_logprob for h in hyps], dtype=np.float64)
    scores = np.exp(scores - scores.max())
    return (scores / scores.sum()).tolist()


def word_alternatives(best: str, readings: Sequence[Tuple[str, float]]) -> List[List[Tuple[str, float]]]:
    """For each word of ``best``, the words the readings put in its place, with summed shares.

    ``readings`` is (text, share) for every reading, the best included. A reading that drops
    the word contributes ``NO_WORD``; words a reading adds are ignored."""
    words = best.split()
    table: List[Dict[str, float]] = [defaultdict(float) for _ in words]
    for text, share in readings:
        i = 0
        for op, _ref, hyp in word_alignment(best, text):
            if op == "insert":
                continue
            if i < len(table):
                table[i][hyp if op != "delete" else NO_WORD] += share
            i += 1
    return [sorted(t.items(), key=lambda kv: -kv[1]) for t in table]


def waveform_peaks(audio: np.ndarray, bins: int = 720) -> List[float]:
    """Peak amplitude per bin, scaled to 0-1 (the 99th percentile maps to 1)."""
    if len(audio) == 0:
        return []
    bins = max(1, min(bins, len(audio)))
    edges = np.linspace(0, len(audio), bins + 1).astype(int)
    peaks = np.array([np.abs(audio[a:b]).max() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    top = np.percentile(peaks, 99) or 1.0
    return np.clip(peaks / top, 0.0, 1.0).round(3).tolist()


@dataclass
class Engine:
    models: Dict[str, ModelSpec]
    device: Optional[str] = None
    precision: str = "auto"
    lm_path: Optional[str] = None
    lm_weight: float = 0.2
    word_bonus: float = 0.0
    batch_size: int = 8
    _loaded: Dict[str, Transcriber] = field(default_factory=dict, repr=False)
    _lm: object = field(default=None, repr=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def default_model(self) -> str:
        return next(iter(self.models))

    def transcriber(self, key: str) -> Transcriber:
        if key not in self.models:
            raise KeyError(f"Unknown model {key!r}; available: {', '.join(self.models)}")
        with self.lock:
            if key not in self._loaded:
                spec = self.models[key]
                get_logger().info("Loading %s (%s)", spec.label, spec.source)
                self._loaded[key] = Transcriber(spec.source, device=self.device, precision=self.precision,
                                                batch_size=self.batch_size, attn_implementation="eager",
                                                reuse_encoder_states=True)
            return self._loaded[key]

    @property
    def lm(self):
        if self._lm is None and self.lm_path:
            from arabic_asr.inference.lm import load_lm

            with self.lock:
                if self._lm is None:
                    get_logger().info("Loading LM %s", self.lm_path)
                    self._lm = load_lm(self.lm_path)
        return self._lm

    def info(self) -> Dict:
        loaded = next(iter(self._loaded.values()), None)
        return {
            "models": [{"key": m.key, "label": m.label, "description": m.description,
                        # a Hub id, or only the checkpoint's folder name (no local paths over the web)
                        "source": m.source if not Path(m.source).exists() else "/".join(Path(m.source).parts[-2:]),
                        "loaded": m.key in self._loaded} for m in self.models.values()],
            "default_model": self.default_model,
            "lm_available": bool(self.lm_path),
            "lm_weight": self.lm_weight, "word_bonus": self.word_bonus,
            "max_beams": MAX_BEAMS,
            "device": str(loaded.device) if loaded else (self.device or ("cuda" if torch.cuda.is_available() else "cpu")),
            "confidence_thresholds": {"low": LOW_CONFIDENCE, "medium": MEDIUM_CONFIDENCE},
        }

    # ------------------------------------------------------------------ transcription
    def quick_text(self, audio: np.ndarray, model: str) -> str:
        """Greedy transcript of a short piece (<= 30 s) without scores: live mode's partial text."""
        with self.lock:
            tr = self.transcriber(model)
            tr.set_decoding(num_beams=1, n_best=1, compute_scores=False)
            return tr.decode_features(tr.extractor(audio)[0][None])[0][0].text

    def transcribe(self, audio: np.ndarray, settings: DecodeSettings,
                   progress: Optional[Progress] = None, bounds: Optional[List[Tuple[int, int]]] = None) -> Dict:
        """Transcribe 16 kHz mono audio. Returns segments, words, readings and timings."""
        progress = progress or (lambda stage, frac: None)
        timing: Dict[str, float] = {}
        t0 = time.time()
        if bounds is None:
            progress("Finding sentences", 0.0)
            bounds = speech_segments(audio, TARGET_SR)
        timing["segment_s"] = time.time() - t0

        segments: List[Dict] = []
        with self.lock:
            tr = self.transcriber(settings.model)
            use_lm = settings.lm and self.lm is not None and settings.beams > 1
            n_best = settings.beams if settings.alternatives else 1
            tr.set_decoding(num_beams=settings.beams, n_best=n_best, lm=self.lm if use_lm else None,
                            lm_weight=self.lm_weight, word_bonus=self.word_bonus)
            t1 = time.time()
            feats = torch.stack([tr.extractor(audio[s:e])[0] for s, e in bounds]) if bounds else None
            timing["features_s"] = time.time() - t1
            decode_s = align_s = 0.0
            step = max(1, tr.batch_size)
            for i in range(0, len(bounds), step):
                progress("Transcribing", i / max(1, len(bounds)))
                t2 = time.time()
                nbest, states = tr.decode_with_states(feats[i : i + step])
                decode_s += time.time() - t2
                t3 = time.time()
                for j, hyps in enumerate(nbest):
                    s, e = bounds[i + j]
                    segments.append(self._segment(tr, len(segments), s, e, hyps,
                                                  states[j] if states is not None else None, settings,
                                                  audio[s:e]))
                align_s += time.time() - t3
            timing.update(decode_s=decode_s, align_s=align_s)
        progress("Done", 1.0)

        words = [w for seg in segments for w in seg["words"]]
        confidence = float(np.mean([w["confidence"] for w in words])) if words else None
        duration = len(audio) / TARGET_SR
        timing["total_s"] = sum(timing.values())
        return {
            "segments": segments,
            "text": " ".join(seg["text"] for seg in segments if seg["text"]),
            "n_words": len(words),
            "confidence": confidence,
            "duration_s": duration,
            "settings": {**settings.to_dict(), "lm": use_lm},
            "model": {"key": settings.model, "label": self.models[settings.model].label},
            "timing": {k: round(v, 3) for k, v in timing.items()},
            "low_confidence": [{"segment": seg["id"], "word": k, "start": w.get("start", seg["start"]),
                                "text": w["text"], "confidence": w["confidence"]}
                               for seg in segments for k, w in enumerate(seg["words"])
                               if w["confidence"] < LOW_CONFIDENCE],
        }

    def _segment(self, tr: Transcriber, index: int, start: int, end: int, hyps: List[Hypothesis],
                 encoder_state: Optional[torch.Tensor], settings: DecodeSettings,
                 audio: Optional[np.ndarray] = None) -> Dict:
        best = hyps[0]
        start_s, end_s = start / TARGET_SR, end / TARGET_SR
        timed = []
        if encoder_state is not None and best.tokens:
            timed = tr.word_timings(encoder_state, best, duration_s=end_s - start_s, offset_s=start_s)
            if audio is not None and timed:
                regions = [(a + start_s, b + start_s) for a, b in speech_regions(audio, TARGET_SR)]
                snap_to_speech(timed, regions)
        words = [w.to_dict() for w in timed]
        if not settings.word_timestamps:
            for w in words:
                w.pop("start"), w.pop("end")

        # Merge readings that decode to the same text (different token splits).
        merged: Dict[str, Dict] = {}
        for h, share in zip(hyps, reading_shares(hyps)):
            r = merged.setdefault(h.text, {"text": h.text, "share": 0.0, "confidence": h.confidence,
                                           "lm_logprob": h.lm_logprob})
            r["share"] += share
        readings = sorted(merged.values(), key=lambda r: -r["share"])
        if len(readings) > 1 and len(words) == len(best.text.split()):
            for w, alts in zip(words, word_alternatives(best.text, [(r["text"], r["share"]) for r in readings])):
                if len(alts) > 1:
                    w["alternatives"] = [{"text": t, "share": round(p, 4)} for t, p in alts]
        return {
            "id": index,
            "start": round(start_s, 3),
            "end": round(end_s, 3),
            "text": best.text,
            "confidence": round(best.confidence, 4) if best.n_tokens else None,
            "fallback": best.fallback,
            "finished": best.finished,
            "words": words,
            "readings": [{**r, "share": round(r["share"], 4),
                          "confidence": round(r["confidence"], 4) if not math.isnan(r["confidence"]) else None}
                         for r in readings] if settings.alternatives else [],
        }


def default_models(e2: str = "AhmedYasserHamad/whisper-small-ar-dialects",
                   e1: str = "AhmedYasserHamad/whisper-small-ar-msa") -> Dict[str, ModelSpec]:
    return {
        "e2": ModelSpec("e2", e2, "Whisper-small · E2", "MSA + 5 dialects (Egyptian, Gulf, Iraqi, Levantine, Maghrebi)"),
        "e1": ModelSpec("e1", e1, "Whisper-small · E1", "Modern Standard Arabic only"),
    }


def parse_model_args(values: Sequence[str]) -> Dict[str, ModelSpec]:
    """``key=source[=label]`` strings (CLI) -> specs; the first is the default model."""
    base = default_models()
    out: Dict[str, ModelSpec] = {}
    for value in values:
        parts = value.split("=", 2)
        if len(parts) < 2:
            raise ValueError(f"--model expects key=source, got {value!r}")
        key, source = parts[0], parts[1]
        label = parts[2] if len(parts) == 3 else (base[key].label if key in base else Path(source).name)
        out[key] = ModelSpec(key, source, label, base[key].description if key in base else "")
    return out
