"""The demo app (1C6): word timing, sentence splitting, exports, scoring and the HTTP API.

Everything runs on synthetic audio and a tiny random Whisper (no download, no GPU)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from arabic_asr.data.text_normalization import normalize_custom, normalize_text
from arabic_asr.demo.engine import (DecodeSettings, Engine, ModelSpec, reading_shares, waveform_peaks,
                                    word_alternatives)
from arabic_asr.demo.exports import subtitle_cues, timestamp, to_srt, to_txt, to_vtt
from arabic_asr.demo.scoring import PRESETS, score_pair
from arabic_asr.inference.segmentation import speech_regions, speech_segments
from arabic_asr.inference.timing import WordTiming, dtw, snap_to_speech, split_words
from arabic_asr.inference.transcriber import Hypothesis, Transcriber

from conftest import SENTENCES

SR = 16000


def _burst(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return (0.0005 * np.random.default_rng(0).standard_normal(int(seconds * SR))).astype(np.float32)


# ---------------------------------------------------------------- normalisation and scoring
def test_custom_normalisation_reproduces_the_three_levels():
    for text in SENTENCES:
        assert normalize_custom(text, **PRESETS["raw"]) == normalize_text(text, "raw")
        assert normalize_custom(text, **PRESETS["light"]) == normalize_text(text, "light")
        assert normalize_custom(text, **PRESETS["strict"]) == normalize_text(text, "strict")
    assert normalize_custom("إلى مدرسةٍ", remove_diacritics=True, remove_punctuation=True, unify_alef=True) == "الى مدرسة"


def test_score_pair_counts_and_alignment():
    out = score_pair("ذهبت الى البيت مساء", "ذهبت إلى المدرسة صباحا اليوم", PRESETS["light"])
    w = out["words"]
    assert (w["reference"], w["substitutions"], w["deletions"], w["insertions"]) == (5, 3, 1, 0)
    assert out["wer"] == pytest.approx(80.0)
    assert [a["op"] for a in out["alignment"]].count("equal") == 1
    strict = score_pair("ذهبت الى البيت", "ذهبت إلى البيت", PRESETS["strict"])
    assert strict["wer"] == 0 and strict["preset"] == "strict"
    assert score_pair("هو يحبّها.", "هو يحبها", PRESETS["raw"])["wer"] == 50.0


# ---------------------------------------------------------------- sentence splitting
def test_speech_segments_split_at_pauses():
    audio = np.concatenate([_silence(0.5), _burst(2.0), _silence(1.5), _burst(1.0), _silence(0.2),
                            _burst(1.0, 330), _silence(0.6)])
    regions = speech_regions(audio, SR)
    assert len(regions) == 2  # the 0.2 s gap is bridged
    bounds = speech_segments(audio, SR)
    assert len(bounds) == 2
    starts = [s / SR for s, _ in bounds]
    assert starts[0] == pytest.approx(0.35, abs=0.05) and starts[1] == pytest.approx(3.85, abs=0.05)
    assert all(e > s for s, e in bounds) and bounds[0][1] <= bounds[1][0]
    assert speech_segments(np.zeros(SR, dtype=np.float32), SR) == []


def test_long_speech_is_cut_below_the_limit():
    audio = np.concatenate([_burst(5), _silence(0.4), _burst(5), _silence(0.4), _burst(5)])
    bounds = speech_segments(audio, SR, max_segment_s=8.0)
    assert len(bounds) >= 2 and all((e - s) / SR <= 8.0 + 1e-6 for s, e in bounds)
    assert bounds[0][0] == 0 and bounds[-1][1] == len(audio)


# ---------------------------------------------------------------- word timing
def test_dtw_follows_the_diagonal():
    cost = np.ones((3, 6))
    for i, j in [(0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5)]:
        cost[i, j] = 0
    tokens, frames = dtw(cost)
    assert list(frames) == list(range(6)) and list(tokens) == [0, 0, 1, 1, 2, 2]


def test_split_words_rebuilds_arabic_text(tokenizer):
    eot = tokenizer.eos_token_id
    for text in [" ذهبت إلى المدرسة صباحا", " هو يحبها وهي تحبه أيضا"]:
        words, groups = split_words(tokenizer, tokenizer.encode(text, add_special_tokens=False) + [eot], eot)
        assert [w.strip() for w in words[:-1]] == text.split()
        assert groups[-1] == [eot]


def test_snap_moves_words_out_of_pauses():
    words = [WordTiming("a", 0.0, 0.5, 0.9), WordTiming("b", 0.45, 2.0, 0.9), WordTiming("c", 2.0, 2.4, 0.9)]
    snap_to_speech(words, [(0.0, 0.5), (1.5, 2.5)])
    assert words[1].start == 1.5 and words[1].end == 2.0


def test_word_timings_with_tiny_model(tiny_model_dir, tokenizer):
    tr = Transcriber(str(tiny_model_dir), device="cpu", tokenizer_name="openai/whisper-small",
                     attn_implementation="eager")
    feats = tr.extractor(_burst(3.0))[0][None]
    with torch.inference_mode():
        enc = tr.model.model.encoder(feats).last_hidden_state[0]
    tokens = tokenizer.encode(" ذهبت إلى المدرسة", add_special_tokens=False)
    words = tr.word_timings(enc, Hypothesis("ذهبت إلى المدرسة", tokens=tokens), duration_s=3.0, offset_s=10.0)
    assert [w.text for w in words] == ["ذهبت", "إلى", "المدرسة"]
    assert all(10.0 <= w.start <= w.end <= 13.0 and 0 < w.confidence <= 1 for w in words)
    assert all(a.start <= b.start for a, b in zip(words, words[1:]))


def test_encoder_reuse_gives_identical_output(tiny_model_dir):
    feats = torch.stack([Transcriber(str(tiny_model_dir), device="cpu", tokenizer_name="openai/whisper-small")
                         .extractor(_burst(d))[0] for d in (1.0, 2.0)])
    for beams in (1, 2):
        kw = dict(device="cpu", tokenizer_name="openai/whisper-small", num_beams=beams, n_best=beams, max_new_tokens=6)
        plain = Transcriber(str(tiny_model_dir), **kw).decode_features(feats)
        reused = Transcriber(str(tiny_model_dir), reuse_encoder_states=True, **kw).decode_features(feats)
        assert [[h.text for h in hs] for hs in plain] == [[h.text for h in hs] for hs in reused]
        assert [[round(h.am_logprob, 4) for h in hs] for hs in plain] == [[round(h.am_logprob, 4) for h in hs] for hs in reused]


# ---------------------------------------------------------------- readings and alternatives
def test_reading_shares_and_word_alternatives():
    hyps = [Hypothesis("a b c", am_logprob=-1.0), Hypothesis("a x c", am_logprob=-2.0), Hypothesis("a c", am_logprob=-3.0)]
    shares = reading_shares(hyps)
    assert sum(shares) == pytest.approx(1.0) and shares[0] > shares[1] > shares[2]
    alts = word_alternatives("a b c", [(h.text, s) for h, s in zip(hyps, shares)])
    assert alts[0] == [("a", pytest.approx(1.0))]
    assert [t for t, _ in alts[1]] == ["b", "x", ""]  # "" = the reading leaves the word out
    assert dict(alts[2])["c"] == pytest.approx(1.0)


def test_waveform_peaks_are_scaled():
    peaks = waveform_peaks(np.concatenate([_burst(1.0), np.zeros(SR, dtype=np.float32)]), bins=100)
    assert len(peaks) == 100 and max(peaks) == 1.0 and peaks[-1] == 0.0


# ---------------------------------------------------------------- exports
SEGMENTS = [
    {"start": 0.0, "end": 3.2, "text": "ذهبت إلى المدرسة",
     "words": [{"text": "ذهبت", "start": 0.1, "end": 0.6}, {"text": "إلى", "start": 0.7, "end": 1.0},
               {"text": "المدرسة", "start": 1.1, "end": 2.9}]},
    {"start": 4.0, "end": 6.0, "text": "صباحا", "words": [{"text": "صباحا", "start": 4.2, "end": 5.0},
                                                       {"text": "", "start": 5.0, "end": 5.5}]},
]


def test_timestamps_and_text_export():
    assert timestamp(3725.5) == "01:02:05,500" and timestamp(0.0123, ".") == "00:00:00.012"
    assert to_txt(SEGMENTS) == "ذهبت إلى المدرسة\nصباحا\n"


def test_srt_and_vtt():
    srt = to_srt(SEGMENTS)
    assert srt.startswith("1\n00:00:00,100 --> 00:00:03,200\nذهبت إلى المدرسة\n")
    assert "2\n00:00:04,200 --> 00:00:06,000\nصباحا\n" in srt
    vtt = to_vtt(SEGMENTS)
    assert vtt.startswith("WEBVTT\n\n00:00:00.100 --> 00:00:03.200\n")
    long_words = [{"text": f"كلمة{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(30)]
    cues = subtitle_cues([{"start": 0, "end": 15, "words": long_words}])
    assert len(cues) > 1 and all(len(c["text"]) <= 84 and c["end"] - c["start"] <= 6.5 for c in cues)
    no_times = subtitle_cues([{"start": 1.0, "end": 2.0, "words": [{"text": "نعم"}]}])
    assert no_times == [{"start": 1.0, "end": 2.0, "text": "نعم"}]


# ---------------------------------------------------------------- HTTP API
@pytest.fixture()
def client(tiny_model_dir, tmp_path):
    # The web app's packages are an optional extra (pip install -e ".[demo]"); training
    # environments without them skip these tests.
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from arabic_asr.demo.server import create_app

    web = tmp_path / "web"
    (web / "static").mkdir(parents=True)
    (web / "index.html").write_text("<h1>home</h1>", encoding="utf-8")
    engine = Engine(models={"e2": ModelSpec("e2", str(tiny_model_dir), "tiny")}, device="cpu")
    return TestClient(create_app(engine, web_dir=web, work_dir=tmp_path / "jobs"))


def test_api_pages_info_evaluate_export(client):
    assert client.get("/").text == "<h1>home</h1>"
    info = client.get("/api/info").json()
    assert info["default_model"] == "e2" and info["max_beams"] == 5 and info["lm_available"] is False
    ev = client.post("/api/evaluate", json={"hypothesis": "ذهبت الى البيت", "reference": "ذهبت إلى البيت",
                                            "preset": "strict"}).json()
    assert ev["wer"] == 0.0
    res = client.post("/api/export/srt", json={"name": "clip.mp4", "segments": SEGMENTS})
    assert res.status_code == 200 and "clip.srt" in res.headers["content-disposition"]
    assert res.text.startswith("1\n00:00:00,100")
    res = client.post("/api/export/json", json={"name": "clip.mp4", "segments": SEGMENTS,
                                                "result": {"model": "e2", "waveform": [0.1]}})
    assert res.status_code == 200 and "clip.json" in res.headers["content-disposition"]
    body = res.json()
    assert body["model"] == "e2" and "waveform" not in body and len(body["segments"]) == len(SEGMENTS)
    assert client.post("/api/export/doc", json={"segments": []}).status_code == 404
    assert client.get("/api/jobs/nope").status_code == 404


def test_api_upload_runs_a_job(client, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    import soundfile as sf

    path = tmp_path / "speech.wav"
    sf.write(path, np.concatenate([_silence(0.3), _burst(1.5), _silence(1.5), _burst(1.0, 300), _silence(0.3)]), SR)
    with path.open("rb") as handle:
        job = client.post("/api/jobs", files={"file": ("speech.wav", handle, "audio/wav")},
                          data={"settings": json.dumps({"beams": 2, "alternatives": True})}).json()
    assert client.post("/api/jobs", files={"file": ("notes.txt", b"hi", "text/plain")}).status_code == 415
    import time

    for _ in range(300):
        state = client.get(f"/api/jobs/{job['id']}").json()
        if state["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert state["status"] == "done", state["error"]
    result = state["result"]
    assert result["kind"] == "audio" and len(result["segments"]) == 2
    assert result["settings"]["beams"] == 2 and result["timing"]["total_s"] > 0
    assert len(result["waveform"]) > 0
    assert client.get(f"/api/jobs/{job['id']}/media").status_code == 200


def test_decode_settings_are_clamped():
    s = DecodeSettings.from_dict({"beams": 12, "lm": True})
    assert s.beams == 5 and s.lm is True
    assert DecodeSettings.from_dict({"beams": 1, "lm": True}).lm is False


def test_live_session_streams_finals_and_makes_a_job(client):
    audio = np.concatenate([_silence(0.3), _burst(1.2), _silence(1.0), _burst(1.0, 300), _silence(0.8)])
    pcm = (audio * 32767).astype(np.int16).tobytes()
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "start", "settings": {"beams": 1}, "interval": 0.5}))
        assert json.loads(ws.receive_text())["type"] == "ready"
        step = SR // 10 * 2  # 100 ms of 16-bit samples
        for i in range(0, len(pcm), step):
            ws.send_bytes(pcm[i : i + step])
        ws.send_text(json.dumps({"type": "stop"}))
        messages = []
        while True:
            msg = json.loads(ws.receive_text())
            messages.append(msg)
            if msg["type"] in ("job", "error"):
                break
    assert messages[-1]["type"] == "job", messages
    finals = [m["segment"] for m in messages if m["type"] == "final"]
    assert all(f["end"] > f["start"] for f in finals)
    assert client.get(f"/api/jobs/{messages[-1]['id']}").status_code == 200


def test_live_websocket_over_a_real_server(client):
    """The TestClient above skips the network; uvicorn needs a WebSocket library to accept
    /ws/live at all (without one it answers 404 and Live mode cannot connect)."""
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("websockets")
    import socket
    import threading
    import time

    from websockets.sync.client import connect

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        with connect(f"ws://127.0.0.1:{port}/ws/live", open_timeout=10) as ws:
            ws.send(json.dumps({"type": "start", "settings": {"beams": 1}, "interval": 0.5}))
            assert json.loads(ws.recv(timeout=60))["type"] == "ready"
            ws.send(json.dumps({"type": "discard"}))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
