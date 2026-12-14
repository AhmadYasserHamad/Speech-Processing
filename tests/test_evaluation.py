import numpy as np
import pandas as pd
import pytest

from arabic_asr.evaluation import error_analysis as ea
from arabic_asr.evaluation.metrics import corpus_scores, score_all_levels, word_alignment, word_edit_counts
from arabic_asr.evaluation.report import build_report, format_p, is_loop, load_run, paired_comparison
from arabic_asr.evaluation.runner import finished_evaluation, loop_threshold
from arabic_asr.evaluation.statistics import bootstrap_ci, holm_bonferroni, paired_bootstrap
from arabic_asr.utils import write_json


def test_word_edit_counts_and_alignment():
    counts = word_edit_counts("a b c d", "a x c d e")
    assert (counts.substitutions, counts.deletions, counts.insertions, counts.hits) == (1, 0, 1, 3)
    ops = [op for op, _, _ in word_alignment("a b c", "a c")]
    assert ops == ["equal", "delete", "equal"]


def test_corpus_scores_skip_empty_references():
    scores = corpus_scores(["a b", "", "c d e f"], ["a b", "x", "c d"])
    assert scores["n_utterances"] == 2 and scores["n_empty_refs"] == 1
    assert scores["wer"] == pytest.approx(100 * 2 / 6)
    assert scores["deletions"] == 2


def test_levels_remove_orthographic_errors():
    refs = ["ذهبتُ إلى المدرسةِ."]
    hyps = ["ذهبت الى المدرسه"]
    levels = score_all_levels(refs, hyps)
    assert levels["raw"]["wer"] == pytest.approx(100.0)
    assert levels["light"]["wer"] == pytest.approx(100 * 2 / 3)  # إلى/الى and ة/ه remain
    assert levels["strict"]["wer"] == pytest.approx(0.0)


def test_bootstrap_and_paired_tests():
    rng = np.random.default_rng(0)
    totals = rng.integers(5, 15, size=300)
    errors_a = rng.binomial(totals, 0.3)
    errors_b = rng.binomial(totals, 0.2)
    ci = bootstrap_ci(errors_a, totals, n_boot=500)
    assert ci["low"] < ci["value"] < ci["high"]
    comp = paired_bootstrap(errors_a, errors_b, totals, n_boot=500)
    assert comp["delta"] < 0 and comp["high"] < 0 and comp["p_value"] < 0.05
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _fake_run(path, name, hyp_noise):
    refs = ["ذهبت إلى المدرسة صباحا", "الجو جميل اليوم.", "شكرا جزيلا", "c'est bien يا خويا"] * 30
    hyps = [r if i % hyp_noise else r.replace("إلى", "الى") + " زائد" for i, r in enumerate(refs)]
    df = pd.DataFrame({
        "id": [f"u{i}" for i in range(len(refs))],
        "test_set": ["msa"] * 60 + ["egyptian"] * 60,
        "ref": refs, "hyp": hyps,
        "confidence": np.linspace(0.2, 0.95, len(refs)),
        "finished": True, "duration": 3.0,
        "gender": (["male", "female"] * 60), "age": "twenties",
        "has_latin": [("c'est" in r) for r in refs], "has_music": False,
    })
    path.mkdir(parents=True)
    df.to_csv(path / "predictions.csv.gz", index=False)
    write_json({"model": f"local/{name}", "name": name, "timing": {"msa": {"seconds": 1.0}}}, path / "summary.json")
    return path


def test_report_builds_tables_and_figures(tmp_path):
    a = _fake_run(tmp_path / "a", "baseline", 2)
    b = _fake_run(tmp_path / "b", "ours", 5)
    report = build_report([a, b], tmp_path / "report", primary="ours", compare=["baseline", "ours"])
    text = report.read_text(encoding="utf-8")
    assert "Paired comparison" in text and "orthography" in text
    assert "fewer_errors_ours" in text and "wer_no_loops_baseline" in text
    assert (tmp_path / "report" / "figures" / "wer_by_model_light.png").exists()
    assert (tmp_path / "report" / "tables" / "slice_gender.csv").exists()
    ortho = pd.read_csv(tmp_path / "report" / "tables" / "orthographic_share.csv")
    assert (ortho["wer_raw"] >= ortho["wer_light"]).all() and (ortho["wer_light"] >= ortho["wer_strict"]).all()


def test_paired_comparison_separates_loops():
    # b is right on 9 of 10 utterances but loops once; the loop alone makes its corpus WER worse than a's.
    ref = "ذهبت إلى المدرسة صباحا"
    loop = "ذهبت إلى " + " ".join(["المدرسة صباحا"] * 40)
    base = {"id": [f"u{i}" for i in range(10)], "test_set": "x", "ref": ref}
    hyps_a = ["ذهبت إلى البيت صباحا"] * 10  # one substitution each
    hyps_b = [ref] * 9 + [loop]
    run_a = {"name": "a", "predictions": ea.add_level_columns(pd.DataFrame({**base, "hyp": hyps_a}))}
    run_b = {"name": "b", "predictions": ea.add_level_columns(pd.DataFrame({**base, "hyp": hyps_b}))}
    row = paired_comparison(run_a, run_b).iloc[0]
    assert row["wer_a"] == pytest.approx(25.0) and row["wer_b"] > 100
    assert (row["fewer_errors_a"], row["fewer_errors_b"]) == (1, 9)
    assert (row["loops_a"], row["loops_b"]) == (0, 1)
    assert row["wer_no_loops_a"] == pytest.approx(25.0) and row["wer_no_loops_b"] == 0
    assert is_loop(pd.Series([loop, ref, ""])).tolist() == [True, False, False]


def test_hallucination_flags():
    df = ea.add_level_columns(pd.DataFrame({"test_set": ["x", "x"], "ref": ["a b", "a b"],
                                            "hyp": ["a b", "c d c d c d c d c d c d"]}))
    flags = ea.hallucination_flags(df)
    assert flags.loc[0, "flag_wer_over_100"] == pytest.approx(50.0)
    assert flags.loc[0, "flag_repetition"] == pytest.approx(50.0)


def test_finished_evaluation_is_recognised(tmp_path):
    greedy = dict(split="test", max_samples=None, num_beams=1, n_best=1, max_new_tokens=225, lm=None,
                  lm_weight=0.0, word_bonus=0.0, seed=0)
    # Written before "checkpoint" and "seed" were recorded, like the first Kaggle run's E0 results.
    hub = tmp_path / "e0"
    write_json({"model": "openai/whisper-small", "settings": {k: v for k, v in greedy.items() if k != "seed"},
                "results": {"msa": {}}}, hub / "summary.json")
    assert finished_evaluation(hub, "openai/whisper-small", ["msa"], **greedy) is not None
    assert finished_evaluation(hub, "openai/whisper-small", ["msa"], **{**greedy, "num_beams": 5}) is None
    assert finished_evaluation(hub, "openai/whisper-small", ["msa", "egyptian"], **greedy) is None
    assert finished_evaluation(hub, "otozz/whisper-small-ar_tsize_1.0", ["msa"], **greedy) is None
    assert finished_evaluation(tmp_path / "missing", "openai/whisper-small", ["msa"], **greedy) is None

    # A local checkpoint is only the same model while best/ holds the same step.
    best = tmp_path / "runs" / "e1_msa" / "best"
    write_json({"experiment": "e1_msa", "step": 2750}, best / "training_info.json")
    local = tmp_path / "e1"
    write_json({"model": str(best), "checkpoint": {"experiment": "e1_msa", "step": 2750}, "settings": greedy,
                "results": {"msa": {}}}, local / "summary.json")
    assert finished_evaluation(local, str(best), ["msa"], **greedy) is not None
    write_json({"experiment": "e1_msa", "step": 4000}, best / "training_info.json")
    assert finished_evaluation(local, str(best), ["msa"], **greedy) is None

    # Beam search written before the loop guard is redone; greedy results stay reusable.
    beam = {**greedy, "num_beams": 5}
    old_beam = tmp_path / "beam"
    write_json({"model": "openai/whisper-small", "settings": beam, "results": {"msa": {}}}, old_beam / "summary.json")
    guarded = {**beam, "compression_ratio_threshold": loop_threshold(5)}
    assert loop_threshold(5) == 2.4 and loop_threshold(1) is None and loop_threshold(5, 0) is None
    assert finished_evaluation(old_beam, "openai/whisper-small", ["msa"], **guarded) is None
    assert finished_evaluation(hub, "openai/whisper-small", ["msa"],
                               **{**greedy, "compression_ratio_threshold": loop_threshold(1)}) is not None


def test_truncation_comes_from_token_counts(tmp_path):
    # Saved by a run whose transformers dropped the final end-of-text of each batch's longest output:
    # finished=False although only the last hypothesis filled the 225-token budget (225 text + end-of-text).
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"id": ["a", "b", "c"], "test_set": "msa", "ref": "x y", "hyp": "x y",
                  "finished": False, "hyp_tokens": [5, 225, 226]}).to_csv(run / "predictions.csv.gz", index=False)
    write_json({"model": "m", "settings": {"max_new_tokens": 225}}, run / "summary.json")
    assert load_run(run)["predictions"]["finished"].tolist() == [True, True, False]
    flags = ea.hallucination_flags(load_run(run)["predictions"])
    assert flags["flag_truncated"].iloc[0] == pytest.approx(100 / 3)


def test_report_tables_are_readable():
    assert format_p(0.0, 0.002) == "< 0.002" and format_p(0.0123) == "0.0123"
    df = ea.add_level_columns(pd.DataFrame({"test_set": ["msa"] * 2, "ref": ["هو يحبّها.", "إلى البيت"],
                                            "hyp": ["هو يحبها", "الى البيت"]}))
    share = ea.orthographic_share(df).iloc[0]
    # every raw error here is punctuation, diacritics or alef spelling, so strict scoring removes all of it
    assert share["wer_strict"] == 0 and share["orthographic_share_of_raw_errors_pct"] == pytest.approx(100)
