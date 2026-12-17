"""Model cards for the Hugging Face Hub: base_model must be a Hub id, never a local folder."""

import json

from arabic_asr.model.hub import write_model_card


def _card(tmp_path, name_or_path, **kwargs):
    info = {"step": 8000, "early_stopping_metric": "val_loss", "metrics": {"val_loss": 1.01},
            "config": {"model": {"name_or_path": name_or_path}, "data": {"train_sources": ["egyptian", "gulf"]}}}
    (tmp_path / "training_info.json").write_text(json.dumps(info), encoding="utf-8")
    write_model_card(tmp_path, "someone/whisper-small-ar-dialects", **kwargs)
    return (tmp_path / "README.md").read_text(encoding="utf-8")


def test_card_replaces_a_local_starting_checkpoint(tmp_path):
    # E2 was fine-tuned from E1's folder on Kaggle; the Hub rejected that path as base_model.
    card = _card(tmp_path, "/kaggle/working/runs/e1_msa/best")
    assert "base_model: openai/whisper-small\n" in card
    assert "our `e1_msa` checkpoint" in card and "/kaggle/" not in card


def test_card_keeps_a_hub_base_model_and_accepts_an_override(tmp_path):
    assert "base_model: openai/whisper-small\n" in _card(tmp_path, "openai/whisper-small")
    card = _card(tmp_path, "/kaggle/working/runs/e1_msa/best", base_model="someone/whisper-small-ar-msa")
    assert "base_model: someone/whisper-small-ar-msa\n" in card
