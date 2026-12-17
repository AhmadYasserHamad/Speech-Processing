#!/usr/bin/env python
"""Build the demo's sample clips (demo/samples/) from the Common Voice 16.1 test set.

    python scripts/make_demo_samples.py                       # audio samples + samples.json
    python scripts/make_demo_samples.py --showcase-model AhmedYasserHamad/whisper-small-ar-dialects
    python scripts/make_demo_samples.py --video clip.mp4 --video-start 30 --video-duration 45 \\
        --video-title "..." --video-title-ar "..." --video-variety Egyptian --video-credit "..."

* "Common Voice montage": six test sentences from six speakers, joined with short pauses, so
  the demo shows sentence splitting, subtitles and word timing on real test audio. Four of
  them E2 gets right and two it gets partly wrong (results/e2_pooled/predictions.csv.gz).
* "One sentence": a single test clip whose reference has diacritics and punctuation, to show
  on the Evaluate page how the normalisation level changes WER.
* A video sample, if ``--video`` is given (trimmed and re-encoded to H.264/AAC, 720p).

Common Voice is CC0; clips are fetched one row at a time from the Hugging Face dataset viewer
(the authors' copy, otozz/MSA_test_set), so nothing large is downloaded.

``--showcase-model`` transcribes the montage with beam search and stores one real word with
its alternatives in samples/showcase.json, which the landing page displays.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from arabic_asr.data.audio import TARGET_SR, prepare_waveform  # noqa: E402

ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET = "otozz/MSA_test_set"
MONTAGE_ROWS = [1, 17, 61, 68, 57, 2]    # msa-test-000001, ... (indices in the test set)
SINGLE_ROW = 0
GAP_S = 0.8


def fetch_row(index: int) -> dict:
    res = requests.get(ROWS_URL, params={"dataset": DATASET, "config": "default", "split": "train",
                                         "offset": index, "length": 1}, timeout=120)
    res.raise_for_status()
    row = res.json()["rows"][0]["row"]
    audio = requests.get(row["audio"][0]["src"], timeout=120)
    audio.raise_for_status()
    wav, sr = sf.read(io.BytesIO(audio.content), dtype="float32")
    return {"index": index, "sentence": row["sentence"], "gender": row.get("gender") or "",
            "audio": prepare_waveform(wav, sr)}


def trim_silence(audio: np.ndarray, pad_s: float = 0.25) -> np.ndarray:
    """Cut Common Voice's long leading/trailing silence (keeps ``pad_s`` around the speech)."""
    from arabic_asr.inference.segmentation import speech_regions

    regions = speech_regions(audio, TARGET_SR)
    if not regions:
        return audio
    start = max(0, int((regions[0][0] - pad_s) * TARGET_SR))
    end = min(len(audio), int((regions[-1][1] + pad_s) * TARGET_SR))
    return audio[start:end]


def make_video(src: Path, out: Path, start: float, duration: float) -> float:
    from arabic_asr.demo.media import ffmpeg_exe, probe

    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", "-ss", str(start), "-i", str(src), "-t", str(duration),
           "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264", "-preset", "medium", "-crf", "26",
           "-c:a", "aac", "-b:a", "96k", "-ac", "1", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return probe(out).duration_s


def showcase(model: str, montage: Path, out: Path) -> None:
    from arabic_asr.demo.engine import DecodeSettings, Engine, ModelSpec

    engine = Engine(models={"m": ModelSpec("m", model, "E2")})
    audio = sf.read(montage, dtype="float32")[0]
    result = engine.transcribe(audio, DecodeSettings(model="m", beams=5, alternatives=True))
    best = None
    for seg in result["segments"]:
        for k, w in enumerate(seg["words"]):
            alts = [a for a in w.get("alternatives", []) if a["text"]]
            if len(alts) >= 2 and (best is None or w["confidence"] < best[2]["confidence"]):
                best = (seg, k, {**w, "alternatives": alts[:3]})
    if best is None:
        print("No word with alternatives found; showcase.json not written")
        return
    seg, k, word = best
    out.write_text(json.dumps({"model": "E2", "sample": "Common Voice montage", "sentence": seg["text"],
                               "word_index": k, "word": word}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"showcase: {word['text']} ({word['confidence']:.2f}) in: {seg['text']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "demo" / "samples")
    parser.add_argument("--showcase-model", default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--video-start", type=float, default=0.0)
    parser.add_argument("--video-duration", type=float, default=45.0)
    parser.add_argument("--video-title", default="Video sample")
    parser.add_argument("--video-title-ar", default="فيديو")
    parser.add_argument("--video-variety", default="Arabic")
    parser.add_argument("--video-credit", default="")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    samples = []
    rows = [fetch_row(i) for i in MONTAGE_ROWS]
    gap = np.zeros(int(GAP_S * TARGET_SR), dtype=np.float32)
    parts, clips, t = [], [], 0.0
    for row in rows:
        clip = trim_silence(row["audio"])
        clips.append({"start": round(t, 2), "end": round(t + len(clip) / TARGET_SR, 2),
                      "reference": row["sentence"], "cv_test_index": row["index"]})
        parts += [clip, gap]
        t += len(clip) / TARGET_SR + GAP_S
    montage = np.concatenate(parts[:-1])
    sf.write(args.out / "cv_montage.wav", montage, TARGET_SR, subtype="PCM_16")
    samples.append({"id": "cv-montage", "file": "cv_montage.wav", "kind": "audio",
                    "duration_s": round(len(montage) / TARGET_SR, 2), "title": "Common Voice montage",
                    "title_ar": "أصوات", "variety": "Modern Standard", "source": "Common Voice 16.1 test",
                    "credit": "Mozilla Common Voice 16.1 (CC0), six test-set sentences from six speakers",
                    "reference": " ".join(c["reference"] for c in clips), "clips": clips})

    single = fetch_row(SINGLE_ROW)
    sf.write(args.out / "cv_sentence.wav", single["audio"], TARGET_SR, subtype="PCM_16")
    samples.append({"id": "cv-sentence", "file": "cv_sentence.wav", "kind": "audio",
                    "duration_s": round(len(single["audio"]) / TARGET_SR, 2), "title": "One sentence",
                    "title_ar": "جملة", "variety": "Modern Standard", "source": "Common Voice 16.1 test",
                    "credit": "Mozilla Common Voice 16.1 (CC0), test-set sentence 0",
                    "reference": single["sentence"]})

    if args.video:
        duration = make_video(args.video, args.out / "video_sample.mp4", args.video_start, args.video_duration)
        samples.append({"id": "video", "file": "video_sample.mp4", "kind": "video", "duration_s": round(duration, 2),
                        "title": args.video_title, "title_ar": args.video_title_ar, "variety": args.video_variety,
                        "source": "video", "credit": args.video_credit, "reference": None})
    elif (args.out / "samples.json").exists():  # keep a video sample made earlier
        old = json.loads((args.out / "samples.json").read_text(encoding="utf-8"))
        samples += [s for s in old if s["id"] == "video" and (args.out / s["file"]).exists()]

    (args.out / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(samples)} samples to {args.out}")
    if args.showcase_model:
        showcase(args.showcase_model, args.out / "cv_montage.wav", args.out / "showcase.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
