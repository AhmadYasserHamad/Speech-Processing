"""The Evaluate page: score a transcript against a reference, and our test-set results.

Scoring reuses the evaluation module (jiwer alignment, the same WER/CER definitions as the
report); normalisation steps can be switched one by one (``normalize_custom``), and the
presets reproduce the report's raw/light/strict levels exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from arabic_asr.data.text_normalization import normalize_custom
from arabic_asr.evaluation.metrics import char_edit_counts, word_alignment, word_edit_counts

PRESETS = {
    "raw": dict(remove_diacritics=False, remove_punctuation=False, unify_alef=False,
                taa_marbuta_to_ha=False, alef_maqsura_to_ya=False),
    "light": dict(remove_diacritics=True, remove_punctuation=True, unify_alef=False,
                  taa_marbuta_to_ha=False, alef_maqsura_to_ya=False),
    "strict": dict(remove_diacritics=True, remove_punctuation=True, unify_alef=True,
                   taa_marbuta_to_ha=True, alef_maqsura_to_ya=True),
}
OPTION_NAMES = tuple(PRESETS["strict"])


def score_pair(hypothesis: str, reference: str, options: Optional[Dict] = None) -> Dict:
    """WER, CER, edit counts and the word alignment of one transcript against its reference."""
    opts = {k: bool((options or {}).get(k, PRESETS["light"][k])) for k in OPTION_NAMES}
    hyp, ref = normalize_custom(hypothesis, **opts), normalize_custom(reference, **opts)
    words = word_edit_counts(ref, hyp)
    chars = char_edit_counts(ref, hyp)
    preset = next((name for name, p in PRESETS.items() if p == opts), None)
    return {
        "wer": 100.0 * words.errors / words.ref_len if words.ref_len else None,
        "cer": 100.0 * chars.errors / chars.ref_len if chars.ref_len else None,
        "words": {"correct": words.hits, "substitutions": words.substitutions, "deletions": words.deletions,
                  "insertions": words.insertions, "errors": words.errors, "reference": words.ref_len},
        "chars": {"errors": chars.errors, "reference": chars.ref_len},
        "alignment": [{"op": op, "ref": r, "hyp": h} for op, r, h in word_alignment(ref, hyp)],
        "normalized": {"hypothesis": hyp, "reference": ref},
        "options": opts,
        "preset": preset,
    }


TEST_SETS = [("msa", "Common Voice 16.1 test", "MSA"), ("egyptian", "MASC test", "Egyptian"),
             ("gulf", "MASC test", "Gulf"), ("iraqi", "MASC test", "Iraqi"),
             ("levantine", "MASC test", "Levantine"), ("maghrebi", "MASC test", "Maghrebi")]


def _reference_chars(run_dir: Path) -> Dict[str, int]:
    """Characters per test set in the light-normalised references (summary.json stores only
    word counts; the pooled CER needs character counts)."""
    import pandas as pd

    from arabic_asr.data.text_normalization import normalize_text

    path = run_dir / "predictions.csv.gz"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["test_set", "ref"], keep_default_na=False)
    lengths = df["ref"].map(lambda r: len(normalize_text(r, "light")))
    return {k: int(v) for k, v in lengths.groupby(df["test_set"]).sum().items()}


def test_set_results(results_dir: Path, runs: Dict[str, str]) -> List[Dict]:
    """Per-test-set WER/CER of our evaluated models (``results/<run>/summary.json``), light
    level, greedy decoding on the full test sets, plus a pooled row over all test sets."""
    tables = []
    for model_key, run in runs.items():
        path = Path(results_dir) / run / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        chars = _reference_chars(path.parent)
        rows, errors, ref_words, char_err, ref_chars = [], 0.0, 0.0, 0.0, 0.0
        hours = utts = 0.0
        for key, name, variety in TEST_SETS:
            res = summary.get("results", {}).get(key, {}).get("light")
            tim = summary.get("timing", {}).get(key, {})
            if not res:
                continue
            rows.append({"key": key, "test_set": name, "variety": variety, "hours": tim.get("audio_hours"),
                         "utterances": tim.get("utterances"), "wer": res["wer"], "cer": res["cer"],
                         "sub_pct": res.get("sub_pct"), "del_pct": res.get("del_pct"), "ins_pct": res.get("ins_pct"),
                         "ref_words": res.get("ref_words")})
            if res.get("ref_words"):
                errors += res["wer"] * res["ref_words"] / 100
                ref_words += res["ref_words"]
            if chars.get(key):
                char_err += res["cer"] * chars[key] / 100
                ref_chars += chars[key]
            else:
                ref_chars = float("nan")  # pooled CER unknown without every set's character count
            hours += tim.get("audio_hours") or 0
            utts += tim.get("utterances") or 0
        total = {"test_set": "All test sets", "variety": "", "hours": round(hours, 2), "utterances": int(utts),
                 "wer": 100 * errors / ref_words if ref_words else None,
                 "cer": 100 * char_err / ref_chars if ref_chars and ref_chars == ref_chars else None}
        tables.append({"model": model_key, "run": run, "decoding": summary.get("settings", {}).get("num_beams", 1),
                       "rows": rows, "total": total})
    return tables
