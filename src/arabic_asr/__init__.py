"""Multi-dialect Arabic ASR: a reimplementation of Ozyilmaz, Coler and Valdenegro-Toro,
"Overcoming Data Scarcity in Multi-Dialectal Arabic ASR via Whisper Fine-Tuning"
(Interspeech 2025), with Arabic text normalisation adapted from Grigoryan et al.
(ICASSP 2025)."""

import os

# Colab and Kaggle preinstall TensorFlow and JAX; transformers would import them next to
# PyTorch (slower start, more RAM, and a misleading "GPU will not be used" message from
# TensorFlow). Set before any transformers import; an explicit user setting still wins.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

__version__ = "0.1.0"

DIALECTS = ("egyptian", "gulf", "iraqi", "levantine", "maghrebi")
ALL_SOURCES = ("msa",) + DIALECTS
