#!/usr/bin/env python
"""Run دَوِّنْ, the demo web app (1C6), then open http://localhost:8000.

    pip install -e ".[demo]"
    hf auth login                              # our model repos are private: a read token
    python scripts/demo.py                     # E2 (default) and E1: runs/*/best if present, else the Hub
    python scripts/demo.py --model e2=runs/e2_pooled/best --lm runs/lm/arabic_3gram.pkl.gz

Models load on first use (about 1 GB each). The LM weight and word bonus default to the
values tuned on validation data (results/lm_tuning.json). On a CPU-only laptop greedy
decoding is the practical choice; on a GPU (Colab) beam search + LM takes about a second
per sentence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
# FFmpeg is started as a subprocess after the tokenizer has run; without this the
# tokenizers library prints a fork warning for every upload.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from arabic_asr.demo.engine import Engine, default_models, parse_model_args  # noqa: E402
from arabic_asr.utils import setup_logging  # noqa: E402


def resolve_lm(value: str) -> str:
    """A local path, or hf://<repo_id>/<file> to download from the Hub."""
    if value.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        repo_and_file = value[len("hf://"):].split("/")
        return hf_hub_download("/".join(repo_and_file[:2]), "/".join(repo_and_file[2:]))
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", default=[],
                        help="key=source[=label], repeatable; the first is the default "
                             "(default: e2 and e1 from the Hub)")
    parser.add_argument("--lm", default=None,
                        help="n-gram LM for rescoring: a path or hf://repo/file (default: "
                             "runs/lm/arabic_3gram.pkl.gz if it exists)")
    parser.add_argument("--lm-weight", type=float, default=None)
    parser.add_argument("--word-bonus", type=float, default=None)
    parser.add_argument("--device", default=None, help="cpu, cuda or mps (default: auto)")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preload", action="store_true", help="load the default model before serving")
    parser.add_argument("--max-upload-mb", type=int, default=500)
    parser.add_argument("--max-minutes", type=float, default=20.0, help="longest recording accepted")
    parser.add_argument("--work-dir", type=Path, default=None, help="where uploads are kept (default: a temp dir)")
    args = parser.parse_args()
    setup_logging()

    if args.model:
        models = parse_model_args(args.model)
    else:
        # Local checkpoints (runs/<experiment>/best) when present: no download and no network needed.
        local = {key: REPO / "runs" / run / "best" for key, run in (("e2", "e2_pooled"), ("e1", "e1_msa"))}
        models = default_models(**{key: str(path) for key, path in local.items() if (path / "config.json").exists()})
    lm = args.lm
    if lm is None and (REPO / "runs/lm/arabic_3gram.pkl.gz").exists():
        lm = str(REPO / "runs/lm/arabic_3gram.pkl.gz")
    tuned = {"lm_weight": 0.2, "word_bonus": 0.0}
    tuning_file = REPO / "results/lm_tuning.json"
    if tuning_file.exists():
        tuned.update({k: v for k, v in json.loads(tuning_file.read_text())["best"].items() if k in tuned})
    engine = Engine(models=models, device=args.device, precision=args.precision,
                    lm_path=resolve_lm(lm) if lm else None,
                    lm_weight=args.lm_weight if args.lm_weight is not None else tuned["lm_weight"],
                    word_bonus=args.word_bonus if args.word_bonus is not None else tuned["word_bonus"])
    if args.preload:
        engine.transcriber(engine.default_model)

    import uvicorn

    from arabic_asr.demo.server import create_app

    app = create_app(engine, web_dir=REPO / "demo", results_dir=REPO / "results", work_dir=args.work_dir,
                     max_upload_mb=args.max_upload_mb, max_duration_min=args.max_minutes)
    if not any(importlib.util.find_spec(lib) for lib in ("websockets", "wsproto")):
        # uvicorn answers WebSocket requests with 404 when neither library is installed.
        print('\n  Live mode is off: no WebSocket library. Run  pip install -e ".[demo]"  (or pip install websockets).',
              file=sys.stderr)
    print(f"\n  دَوِّنْ is running at http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
