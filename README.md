# Multi-dialect Arabic ASR with Whisper-small


This repository reimplements **Paper 3** from our Phase 1 report, Ozyilmaz, Coler and
Valdenegro-Toro, *Overcoming Data Scarcity in Multi-Dialectal Arabic ASR via Whisper
Fine-Tuning* (Interspeech 2025) [1]: full fine-tuning of OpenAI Whisper-small [2] on Modern
Standard Arabic (Common Voice [3]) and five dialect groups (MASC [4]: Egyptian, Gulf, Iraqi,
Levantine, Maghrebi).

We follow the paper's recipe and fix the limitation the authors name themselves: the
missing Arabic text normalisation. For that we adopt the preprocessing of **Paper 2**,
Grigoryan et al. (ICASSP 2025) [5], and report WER at three normalisation levels, so our
numbers can be compared with the paper's and the effect of spelling can be measured.

## What is implemented

| Brief item | Where | Notes |
|---|---|---|
| A. Python 3.9+, PyTorch, transformers [8] | `pyproject.toml`, `requirements.txt` | Package `arabic_asr` under `src/`, 69 unit tests |
| B. Real dataset, >= 10 h | `configs/data.yaml` | Common Voice 16.1 Arabic (~40 h train + 13 h test) and MASC dialects (~90 h), via the authors' Hugging Face copies [6] |
| C1. Preprocessing | `src/arabic_asr/data/` | Audio loading and resampling, Whisper log-Mel (own PyTorch implementation, verified against Hugging Face), waveform augmentation plus SpecAugment [9], three-level Arabic text normalisation, training-data filters, leakage removal, speaker-disjoint validation. See [docs/PREPROCESSING.md](docs/PREPROCESSING.md) |
| C2. Model | `src/arabic_asr/model/whisper_model.py` | Pre-trained `openai/whisper-small` (244M) fine-tuned end to end, as in the paper |
| C3. Training | `src/arabic_asr/training/trainer.py` | Custom loop: cross-entropy with teacher forcing, AdamW [11] (0.9, 0.99), warm-up plus linear decay, fp16/bf16, gradient clipping and checkpointing, validation loss and WER, early stopping, best and resumable checkpoints |
| C4. Inference | `src/arabic_asr/inference/` | Batch transcription, greedy or beam search (with a guard against repetition loops), n-best alternatives with confidence scores, chunking for audio over 30 s, Kneser-Ney word 3-gram LM rescoring [10] |
| C5. Evaluation | `src/arabic_asr/evaluation/` | Corpus WER/CER at raw/light/strict levels with bootstrap CIs, per-dialect breakdown, substitution/deletion/insertion analysis, top confusions, hallucination flags, length buckets, gender/age/code-switching slices, calibration, paired significance tests with per-utterance win counts and loop-free WER, speed benchmark |
| C6. Demo UI | `demo/`, `src/arabic_asr/demo/` | Web app (FastAPI + HTML/JS): upload audio or video, record, or live microphone; timestamped transcript with word confidence, alternative readings and corrections; subtitles and TXT/SRT/VTT/JSON exports; WER/CER against a reference. See [Demo](#demo-c6) |

## How to run

Training needs a GPU. Use the notebook [notebooks/run_on_colab_kaggle.ipynb](notebooks/run_on_colab_kaggle.ipynb)
on Google Colab (T4) or Kaggle; it runs every step in order. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
explains each experiment, the expected reference numbers and rough run times.

The notebook clones this public repository (`REPO_URL` in its first cell), so no setup is
needed. If the repository is ever made private, add a GitHub fine-grained personal access
token with read access to it as a secret named `GITHUB_TOKEN` (Colab: key icon in the left
sidebar, then enable notebook access; Kaggle: Add-ons > Secrets); the notebook uses it
without printing or storing it. Alternatively, set `REPO_URL = ""` and upload a zip to
Google Drive:

```bash
cd .. && zip -r Speech-Processing.zip Speech-Processing -x "Speech-Processing/.venv/*" "Speech-Processing/.git/*" "Speech-Processing/cache/*" "Speech-Processing/runs/*" "*.pdf"
```

The main commands (all take `--help`):

```bash
python scripts/prepare_data.py --config configs/data.yaml --sources msa egyptian gulf iraqi levantine maghrebi
python scripts/train.py --config configs/e1_msa.yaml          # E1: MSA
python scripts/train.py --config configs/e2_pooled.yaml       # E2: five dialects pooled (main model)
python scripts/evaluate.py --model runs/e2_pooled/best --name e2_pooled --out results/e2_pooled
python scripts/transcribe.py --model runs/e2_pooled/best my_recording.wav --num-beams 5 --n-best 3
python scripts/analyze.py results/e0_paper_pooled results/e2_pooled --compare paper_pooled e2_pooled --out reports/main
```

Local CPU check (a laptop is enough; downloads ~0.6 GB):

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
ASR_CACHE=cache ASR_RUNS=runs .venv/bin/python scripts/prepare_data.py --sources msa egyptian --max-rows 48
ASR_CACHE=cache ASR_RUNS=runs .venv/bin/python scripts/train.py --config configs/smoke_cpu.yaml
```

## Trained models

E2 and E1 are on the Hugging Face Hub (E3 is not uploaded). Each repository holds the
weights, tokenizer, feature extractor, `training_info.json` and a model card. The E2
repository also holds the 3-gram LM used for rescoring (`lm/arabic_3gram.pkl.gz`).

| Hub id | Experiment | Fine-tuned from | Training data | Light WER (greedy, full test sets) |
|---|---|---|---|---|
| [AhmedYasserHamad/whisper-small-ar-dialects](https://huggingface.co/AhmedYasserHamad/whisper-small-ar-dialects) | E2, main and demo model | E1 | 5 MASC dialects pooled + 15% MSA replay | MSA 23.22, Egyptian 73.20, Gulf 83.48, Iraqi 79.56, Levantine 70.00, Maghrebi 91.79 |
| [AhmedYasserHamad/whisper-small-ar-msa](https://huggingface.co/AhmedYasserHamad/whisper-small-ar-msa) | E1 | `openai/whisper-small` | Common Voice 16.1 MSA | MSA 22.39 |

Both models write light-normalised Arabic (no diacritics or punctuation). The repositories
are private for now, so the links open only for their owner. To load them, log in with a
token that can read them (`hf auth login`, or set `HF_TOKEN`). `transcribe.py` and
`evaluate.py` take the Hub id in place of a checkpoint directory:

```bash
python scripts/transcribe.py --model AhmedYasserHamad/whisper-small-ar-dialects my_recording.wav --num-beams 5 --n-best 3
```

## Demo (C6)

**دَوِّنْ** ("write it down") is a web app around E2 (E1 can be picked too). It has four
screens: Transcribe, Result, Live and Evaluate. The backend is FastAPI
(`src/arabic_asr/demo/`), and the pages are plain HTML, CSS and JavaScript (`demo/`), built
from a design made with Claude Design. The brief lists Gradio, Streamlit or Flask as
examples. We used FastAPI because Gradio and Streamlit could not render the clickable
right-to-left words and custom player, and Live mode needs WebSockets.

* **Input:** upload audio (WAV, MP3, M4A, FLAC, OGG) or video (MP4, MOV, MKV, WEBM, AVI), or
  record in the browser. FFmpeg extracts the audio track as 16 kHz mono, and a video is kept
  for the player.
* **Transcript:** long recordings are split into sentences at pauses (an adaptive energy
  threshold, `inference/segmentation.py`), and each sentence is transcribed separately.
  * **Word times** come from the decoder's cross-attention aligned by dynamic time warping,
    as in OpenAI's Whisper (`inference/timing.py`). Our checkpoints were trained without
    timestamp tokens, so these times are approximate.
  * **Word confidence** is the mean probability of the word's tokens. Words below 70% are
    highlighted and marked on the waveform.
* **Alternatives (beam search):** each sentence keeps up to 5 readings with their share of
  the probability, optionally rescored by the 3-gram LM. Lining them up against the best
  reading gives per-word alternatives. Click a word to hear it, swap in an alternative or
  type a correction.
* **Outputs:**
  * a video player with generated subtitles;
  * TXT, SRT, VTT and JSON exports that include corrections;
  * an MP4 with the subtitles burned in, through FFmpeg's libass, which shapes Arabic
    correctly.
* **Live mode:** the browser streams the microphone over a WebSocket. Whisper is not a
  streaming model, so the open sentence is re-transcribed every 0.5, 1 or 2 s and frozen at
  a pause. On stop, the whole recording becomes a normal transcription.
* **Evaluate:** WER, CER and a word-by-word alignment against a reference. The normalisation
  steps can be switched one by one, and presets reproduce the report's raw, light and strict
  levels. The page also shows E2's and E1's test-set results.
* **Samples:** a montage of six Common Voice 16.1 test sentences, and one sentence with a
  diacritised reference. Both are CC0, built by `scripts/make_demo_samples.py`. The MASC
  copies we trained on ship only features, so there are no dialect audio samples. Record
  dialect speech live instead.

Run it on a laptop (CPU) or on Colab's GPU:

```bash
pip install -e ".[demo]"
hf auth login                    # the model repos are private: a read token
python scripts/demo.py           # then open http://localhost:8000
```

On Colab, open [notebooks/demo_colab.ipynb](notebooks/demo_colab.ipynb) on a T4 runtime with an
`HF_TOKEN` secret. It prints a public HTTPS link, which the microphone needs outside
localhost. Speed measured on an Intel Core m3 laptop with whisper-small:
* greedy decoding processes about 1 s of audio every 2.2 s;
* 3-beam search processes about 1 s of audio every 4.4 s;
* the encoder alone takes about 10 s per 30 s window.

That is fine for short clips but too slow for Live mode, so use the GPU for the live demo.
`--model key=source` loads other checkpoints, and `--lm` (a path or `hf://repo/file`) enables
LM rescoring.

## Pipeline

```mermaid
flowchart LR
  subgraph Data["1C1 preprocessing (prepare_data.py)"]
    CV["Common Voice 16.1<br/>16 kHz WAV + text"] --> A1["decode, mono,<br/>resample, int16 cache"]
    MASC["MASC dialects<br/>log-Mel + token ids"] --> A2["trim padding (lossless),<br/>float16 cache, decode text"]
    A1 --> T["text: NFKC, digits, tatweel,<br/>diacritics, punctuation (light)"]
    A2 --> T
    T --> F["filters: duration, tokens, music,<br/>speaking rate, test overlap"]
  end
  F --> D["on the fly: speed/gain/noise (MSA),<br/>log-Mel 80x3000, SpecAugment"]
  D --> M["Whisper-small encoder-decoder<br/>prompt: sot, ar, transcribe"]
  M --> L["cross-entropy, AdamW,<br/>warm-up + linear decay, early stopping"]
  M --> I["greedy / beam search<br/>n-best + confidence, 3-gram LM rescoring"]
  I --> E["WER/CER raw, light, strict<br/>per dialect, error analysis, CIs"]
```

## Experiments

| ID | Starting point | Training data | Purpose |
|---|---|---|---|
| E0 | `openai/whisper-small`, the authors' `ar_tsize_1.0` and `finetune_all_seed42` | none | Reproduce the paper's numbers with our evaluation; measure how much of its error is orthographic |
| E1 | `openai/whisper-small` | Common Voice MSA | Paper's RQ1 model plus our preprocessing |
| E2 | E1 | 5 MASC dialects pooled + 15% MSA replay | Main and demo model; the paper's pooled model, with less MSA forgetting |
| E3 (optional) | E1 | Egyptian + 15% MSA replay | Dialect-specific vs. pooled (the paper's RQ3) |

## Where we differ from the paper and its code

| Topic | Paper [1] / released code [7] | Here |
|---|---|---|
| Text | Raw transcripts for training and scoring | Light-normalised targets; scoring at raw (comparable), light and strict |
| AdamW β₂ | Paper 0.99, code 0.999 (library default) | 0.99 as the paper states |
| Checkpoint selection | Paper: validation loss; code: WER | Validation loss (configurable) |
| Validation set | Random 20%, all utterances decoded every 250 steps | Speaker-disjoint for MSA; loss on a fixed subset, WER on a smaller subset (decoding the whole set every time is why the paper's evaluation took ~92 A100-hours) |
| Augmentation | None | Speed, gain, noise (MSA audio); SpecAugment (all) |
| Pooled model | 5,000 steps like single-dialect models | 8,000 steps with early stopping, plus MSA replay |
| Training failures | Retries the run up to 10 times | Exact resume from the last checkpoint |
| Beam search | Not used (greedy) | Optional, with a loop guard: hypotheses with gzip compression ratio > 2.4 (OpenAI's Whisper threshold) are dropped, greedy if all beams loop |
| Seeds | 3 | 1 (compute budget); stated as a limitation |
| Preprocessing code | Not released | `src/arabic_asr/data/` |

One bug the tests caught: in transformers 4.x, `WhisperTokenizerFast.from_pretrained(...,
language="arabic")` silently omits the `<|ar|><|transcribe|>` tokens. We call
`set_prefix_tokens` and assert the prefix (`data/prepare.py: load_tokenizer`).

## Results

**E0a: reproduction on MSA** (Common Voice 16.1 test set, all 10,478 utterances, greedy
decoding; full report with error analysis in
[results/report_e0/report.md](results/report_e0/report.md)):

| Model | raw WER | light WER | strict WER | Paper (raw) |
|---|---|---|---|---|
| `openai/whisper-small` (zero-shot) | 61.92 | 42.91 | 41.52 | 61.83 |
| `otozz/whisper-small-ar_tsize_1.0` (paper's MSA model) | 45.84 | 23.23 | 22.07 | 45.93 |

* Our evaluation reproduces the paper's raw WER within 0.1 points for both models.
* 52% of the paper model's raw WER (33% for zero-shot) disappears under strict scoring: it
  is punctuation, diacritics and spelling variants, not misrecognised words.
* Fine-tuning removes 16.1 WER points at raw and 19.7 at light (paired bootstrap p < 0.002),
  so the paper's gain is real recognition rather than learned spelling conventions.
* Runaway outputs are rare: 0.04% of the paper model's hypotheses (0.22% zero-shot) reach
  the 225-token limit.

**E0b, E1, E2: all six test sets** (greedy decoding, full test sets; WER %, light level unless
noted). Full reports with error analysis and paired tests:
[results/report_main/report.md](results/report_main/report.md) (paper's pooled model, E1, E2)
and [results/report_msa/report.md](results/report_msa/report.md) (zero-shot, paper's MSA model, E1).

| Test set | Paper's pooled model (raw / light) | Paper (raw) | E1, ours, MSA only (light) | E2, ours, pooled (raw / light) | E2 vs. paper's pooled (light) |
|---|---|---|---|---|---|
| MSA | 56.16 / 35.31 | 56.18 | 22.39 | 46.89 / 23.22 | -12.09 |
| Egyptian | 78.25 / 75.37 | 77.96 | 82.87 | 76.43 / 73.20 | -2.17 |
| Gulf | 85.21 / 81.71 | 84.92 | 88.70 | 88.28 / 83.48 | +1.77 |
| Iraqi | 87.60 / 84.20 | 87.02 | 91.13 | 83.77 / 79.56 | -4.64 |
| Levantine | 77.10 / 72.13 | 76.88 | 77.37 | 75.59 / 70.00 | -2.13 |
| Maghrebi | 94.85 / 92.34 | 94.74 | 91.91 | 94.86 / 91.79 | -0.55 |

* E0b: our evaluation reproduces the paper's pooled-model numbers within 0.6 raw points.
  Unlike MSA, the dialect errors are mostly real: strict scoring removes only 3-9% of the raw
  WER per dialect (41% on MSA).
* E1 (MSA, 5,000 steps) beats the paper's MSA model at the light and strict levels (22.39 vs.
  23.23, 21.26 vs. 22.07) and is 0.46 points worse at raw, where its unpunctuated output is
  penalised. The light gain is significant (paired bootstrap 95% CI -1.19 to -0.52, p < 0.002;
  Wilcoxon p = 4e-6).
* E2 is better than the paper's pooled model on five of six test sets by corpus WER, by far on
  MSA (15% MSA replay keeps it within 0.8 points of E1), and worse on Gulf. Dialect WERs stay
  high (70-92%).
* By corpus WER the dialect differences are significant only on Iraqi (paired bootstrap p =
  0.038). Per utterance, though, E2 makes fewer errors than the paper's model 1.8-4.5 times as
  often as the reverse on every test set (Wilcoxon p < 1e-40 after Holm correction). The two
  disagree because both models loop on 1-2% of dialect clips (gzip compression ratio of the
  output > 2.4), and those few clips hold a large share of all errors. Without the clips where
  either model loops, E2 is 5-7 light points better on every dialect:

| Test set | Utterances where E2 / the paper's model has fewer errors | Clips looping (paper / E2) | Light WER without looping clips (paper / E2) | Corpus WER difference, bootstrap p |
|---|---|---|---|---|
| MSA | 4,822 / 1,074 | 10 / 3 | 35.17 / 22.85 | < 0.002 |
| Egyptian | 1,717 / 771 | 61 / 59 | 72.29 / 65.79 | 0.30 |
| Gulf | 1,950 / 1,020 | 120 / 124 | 74.22 / 68.06 | 0.57 |
| Iraqi | 1,191 / 560 | 24 / 26 | 81.68 / 74.62 | 0.038 |
| Levantine | 1,284 / 684 | 35 / 38 | 69.34 / 63.62 | 0.21 |
| Maghrebi | 1,411 / 794 | 76 / 87 | 83.06 / 77.86 | 0.84 |

Section 10 of [the report](results/report_main/report.md) has these columns for every
comparison (`tables/paired_paper_pooled_vs_e2_pooled.csv`).

**E3: dialect-specific vs. pooled** (greedy decoding, full test sets; WER %). The paper's
columns are the mean of three seeds, raw level [1]:

| Test set | E3, Egyptian + MSA replay (raw / light) | E2, pooled (raw / light) | Paper's Egyptian models (raw) | Paper's pooled models (raw) |
|---|---|---|---|---|
| Egyptian | 72.88 / 69.51 | 76.43 / 73.20 | 72.15 | 79.57 |
| Gulf | 105.66 / 102.04 | 88.28 / 83.48 | 92.06 | 88.39 |
| Iraqi | 100.86 / 97.74 | 83.77 / 79.56 | 97.61 | 90.31 |
| Levantine | 87.32 / 82.53 | 75.59 / 70.00 | 90.35 | 79.02 |
| Maghrebi | 104.01 / 101.79 | 94.86 / 91.79 | 100.40 | 97.31 |
| MSA | 48.36 / 25.41 | 46.89 / 23.22 | 59.58 | 56.14 |

* On Egyptian, the Egyptian model beats the pooled one by 3.7 light points (69.51 vs. 73.20),
  the same direction as the paper, and is 0.73 raw points from the paper's Egyptian models.
  E3 started from E1 and stopped early after 4,750 steps (best at 4,000).
* That Egyptian gain is not significant by corpus WER (95% CI -8.17 to +0.42, p = 0.094), but
  E3 has fewer errors on 1,404 Egyptian utterances against E2's 896 (Wilcoxon p < 1e-28), and
  without looping clips it leads by 3.3 points (62.36 vs. 65.66). Full report:
  [results/report_specific_vs_pooled/report.md](results/report_specific_vs_pooled/report.md).
* On the other dialects it is much worse than E2 (all p <= 0.002): above 100% WER on Gulf,
  Iraqi and Maghrebi, so its outputs hold more errors than the references have words. It also
  loops more (160 Gulf clips against E2's 124). The paper's Egyptian models show the same
  pattern (97.6 Iraqi, 100.4 Maghrebi raw); our Gulf result is 13.6 points worse than theirs.
* With MSA replay, E3 loses 3.0 light points against E1 on MSA (25.41 vs. 22.39); the paper's
  Egyptian models, trained without replay, reach 59.58 raw against our 48.36.

**Speed** (greedy, fp16, Kaggle T4, 200 MSA test utterances):

| Model | Parameters | s/utterance, batch 1 | s/utterance, batch 16 | Real-time factor, batch 1 | Paper, A100 (s/utterance) |
|---|---|---|---|---|---|
| E1 (whisper-small, fine-tuned) | 242M | 0.264 | 0.071 | 0.059 | 0.12 |
| `openai/whisper-large-v3` | 1,543M | 0.802 | 0.333 | 0.180 | 0.29 |

whisper-small is 3.0x faster than large-v3 at batch 1 and 4.7x at batch 16 (paper: 2.4x).

**Beam search and LM rescoring** (E2, the same 500 random utterances per test set in every
row, light WER; plain beam search from Kaggle version 3 in `results/e2_beam5_plain`, the rest
from version 4):

| | MSA | Egyptian | Gulf | Iraqi | Levantine | Maghrebi |
|---|---|---|---|---|---|---|
| Greedy (the paper's decoding) | 25.97 | 77.34 | 85.03 | 91.60 | 70.01 | 95.19 |
| Plain 5-beam search | 20.23 | 92.01 | 123.49 | 114.86 | 75.12 | 132.27 |
| 5-beam search with the loop guard | 24.66 | 75.49 | 82.63 | 91.01 | 64.01 | 92.77 |
| ... plus 3-gram LM rescoring | **23.48** | **74.96** | **81.58** | **88.18** | **62.47** | **90.65** |
| Looping outputs: plain beam / greedy | 1 / 1 | 26 / 8 | 45 / 14 | 20 / 7 | 15 / 6 | 32 / 10 |
| Utterances where all 5 beams loop | 1 | 26 | 45 | 20 | 15 | 30 |

* Beam search ranks hypotheses by mean token log-probability, and a repeated phrase grows more
  probable with each repetition, so on uncertain dialect audio a looping beam can win. Plain
  beam search loops about three times as often as greedy decoding; 135 of its 139 looping
  outputs run to the 225-token limit, and they hold 20-50% of its dialect word errors.
* The loop guard drops hypotheses with a gzip compression ratio above 2.4 (only 19 of the
  31,195 test references, mostly laughter and chants, are that repetitive) and decodes an
  utterance greedily when all five beams loop. When the best beam loops, the others nearly
  always loop too: only 2 of 139 utterances (both Maghrebi) were saved by another beam. Every
  other output is identical to plain beam search's.
* With the guard, beam search beats greedy decoding on every test set, by 0.6 (Iraqi) to 6.0
  (Levantine) points; the gain is significant on MSA, Egyptian, Gulf and Maghrebi (paired
  bootstrap p <= 0.006). On MSA it is 4.4 points behind plain beam search, all from one
  laughing clip that every beam loops on: beam search writes the laughter as one long word,
  while the greedy fallback writes "ها" 113 times.
* The greedy fallback is imperfect: 40 of the 137 fallback outputs loop as well. Greedy
  decoding at fp16 also depends on the batch: one Levantine clip loops when decoded alone as a
  fallback but not in its usual batch of 16, which costs 2.4 points there. OpenAI's Whisper
  decoder retries looping outputs with temperature sampling; we have not implemented that.
* LM rescoring of the five beams (weight 0.2, no word bonus, tuned on 300 validation
  utterances: 63.5 to 61.6 WER) improves every test set by another 0.5-2.8 points. The gain
  is significant on MSA, Iraqi, Levantine and Maghrebi (bootstrap p <= 0.006, Holm-corrected
  Wilcoxon p <= 0.008), on Gulf by the bootstrap only (p = 0.02), and not on Egyptian
  (p = 0.25). Full report: [results/report_lm/report.md](results/report_lm/report.md).
* Together, beam search and the LM are 2.4-7.5 points better than greedy decoding and have
  fewer errors than it 2.0-3.7 times as often as the reverse on every test set (Wilcoxon
  p < 0.001). The corpus-WER gain is significant everywhere except Levantine (p = 0.11), where
  a few long greedy loops widen the interval. These comparisons with greedy decoding use the
  same paired tests (`paired_comparison` in `evaluation/report.py`) on `results/e2_pooled`.
* The cost is speed: 0.32-1.16 s per utterance against greedy's 0.10-0.17 (batch 16, T4),
  3.4-7 times slower; LM rescoring adds no measurable time.

## Repository layout

```
configs/      data.yaml, e1_msa.yaml, e2_pooled.yaml, e3_egyptian.yaml, smoke_cpu.yaml
demo/         the demo's pages (HTML/CSS/JS), fonts and sample clips
docs/         PREPROCESSING.md, EXPERIMENTS.md
notebooks/    run_on_colab_kaggle.ipynb, demo_colab.ipynb
scripts/      prepare_data, train, evaluate, transcribe, train_lm, tune_lm, analyze, benchmark_speed, push_to_hub,
              demo, make_demo_samples
src/arabic_asr/
  data/       text_normalization, filtering, audio, features, augmentation, cache, prepare, splits, dataset
  model/      whisper_model, hub
  training/   trainer, checkpointing
  inference/  transcriber, lm (Kneser-Ney), rescoring, timing (word timestamps), segmentation (pauses)
  evaluation/ metrics, error_analysis, statistics, report, runner, paper_reference
  demo/       engine, jobs, live, media (FFmpeg), exports, scoring, server (FastAPI)
tests/        69 unit tests (synthetic data and a tiny random Whisper; no GPU or dataset download needed)
```

## References

[1] Ö. T. Özyilmaz, M. Coler, and M. Valdenegro-Toro, "Overcoming data scarcity in multi-dialectal Arabic ASR via Whisper fine-tuning," in *Proc. Interspeech 2025*, Rotterdam, The Netherlands, Aug. 2025, pp. 1158–1162, doi: 10.21437/Interspeech.2025-2260.

[2] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, Honolulu, HI, USA, Jul. 2023, pp. 28492–28518.

[3] R. Ardila *et al.*, "Common Voice: A massively-multilingual speech corpus," in *Proc. 12th Lang. Resour. Eval. Conf. (LREC)*, Marseille, France, May 2020, pp. 4218–4222.

[4] M. Al-Fetyani, M. Al-Barham, G. Abandah, A. Alsharkawi, and M. Dawas, "MASC: Massive Arabic speech corpus," in *Proc. IEEE Spoken Language Technology Workshop (SLT)*, 2023, pp. 1006–1013.

[5] L. Grigoryan, N. Karpov, E. Albasiri, V. Lavrukhin, and B. Ginsburg, "Open automatic speech recognition models for classical and modern standard Arabic," in *Proc. IEEE ICASSP*, 2025. arXiv:2507.13977.

[6] otozz, "Overcoming data scarcity in multi-dialectal Arabic ASR," Hugging Face collection (models and preprocessed datasets). [Online]. Available: https://huggingface.co/collections/otozz/overcoming-data-scarcity-in-multi-dialectal-arabic-asr

[7] Ö. T. Özyilmaz, *finetune-ar-dialects*, GitHub repository, 2025, doi: 10.5281/zenodo.15553149. [Online]. Available: https://github.com/O-T-O-Z/finetune-ar-dialects

[8] T. Wolf *et al.*, "Transformers: State-of-the-art natural language processing," in *Proc. EMNLP: System Demonstrations*, 2020, pp. 38–45.

[9] D. S. Park *et al.*, "SpecAugment: A simple data augmentation method for automatic speech recognition," in *Proc. Interspeech*, 2019, pp. 2613–2617.

[10] S. F. Chen and J. Goodman, "An empirical study of smoothing techniques for language modeling," *Computer Speech & Language*, vol. 13, no. 4, pp. 359–394, 1999.

[11] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
