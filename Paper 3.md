# Paper 3: Overcoming Data Scarcity in Multi-Dialectal Arabic ASR via Whisper Fine-Tuning (Interspeech 2025)

**Role of this paper in our report:** one of the two papers in the required comparative analysis. It is compared with **Paper 1** (ArTST dialectal models, ACL 2025).

This file is self-contained. Work through it top to bottom: get the paper, verify the repository, read with the guide, write the deliverables, cite correctly, then prepare your half of the comparison with the Paper 1 reader.

---

## 1. At a glance

| Item | Details |
|---|---|
| Title | Overcoming Data Scarcity in Multi-Dialectal Arabic ASR via Whisper Fine-Tuning |
| Authors | Ömer Tarik Özyilmaz, Matt Coler, Matias Valdenegro-Toro |
| Affiliation | University of Groningen (University Medical Center Groningen; Campus Fryslân), The Netherlands |
| Venue | Interspeech 2025, pp. 1158–1162 |
| DOI | 10.21437/Interspeech.2025-2260 |
| Official paper (read and cite this one, open access) | https://www.isca-archive.org/interspeech_2025/ozyilmaz25_interspeech.html |
| arXiv preprint | https://arxiv.org/abs/2506.02627 |
| Code repository | https://github.com/O-T-O-Z/finetune-ar-dialects (archived on Zenodo, DOI 10.5281/zenodo.15553149) |
| Models and preprocessed data | Link given in the paper: https://huggingface.co/collections/otozz/arabic-dialects-67949653e522c7de7fdddc7a ; current collection page: https://huggingface.co/collections/otozz/overcoming-data-scarcity-in-multi-dialectal-arabic-asr |
| Architecture family | OpenAI Whisper (transformer encoder-decoder, multilingual, weakly supervised), fine-tuned; main model whisper-small (244M parameters) |
| Arabic varieties | MSA (Mozilla Common Voice) and five dialect groups from MASC: Gulf, Levantine, Iraqi, Egyptian, Maghrebi |

---

## 2. Why this paper qualifies for Phase 1

Confirm each point yourself and keep the evidence in your notes.

- [ ] **Speech recognition focus:** dialectal Arabic ASR.
- [ ] **Reputable venue:** INTERSPEECH is explicitly listed in the project brief.
- [ ] **Published 2019 or later:** 2025.
- [ ] **Different approach from the paper it is compared with:** fine-tuning a multilingual, weakly supervised model (this paper) vs. pre-training an Arabic-only model from scratch (Paper 1).
- [ ] **Arabic ASR focus:** yes, entirely.

---

## 3. Step 1: Get the paper

1. Download the PDF from the ISCA Archive link above. It is the published, open-access version; quote and take page numbers only from it. The paper occupies pp. 1158–1162 of the proceedings.
2. The arXiv version (2506.02627) is marked "Accepted at Interspeech 2025". Use it only if the ISCA page is unavailable, and then cite the arXiv entry instead.
3. It is a short paper (four pages of content plus references). The repository holds many details the paper does not (hyperparameters, seeds, per-run results). Cite the repository separately when you use those details.
4. Background reading for Section B: the Whisper paper (Radford et al., ICML 2023). Section 3.3 of this paper also points to the Hugging Face blog post on fine-tuning Whisper, which the authors used as inspiration.

---

## 4. Step 2: Verify the repository

Confirm three things: the repo belongs to this paper, its results can be traced, and it is usable for Phase 2. Record your verdict in the table at the end of this section and share it with the team.

### 4.1 Is this the repo for this paper?

- [ ] The paper names the repo. In Section 3.3 ("Tools and Technologies") the authors give the GitHub URL and the Hugging Face collection. Write down the page number.
- [ ] The repo README's title matches the paper's title exactly.
- [ ] The README carries a Zenodo DOI badge (10.5281/zenodo.15553149); the Zenodo record should list the same authors.
- [ ] The paper's Hugging Face collection link and the current collection page may differ. Open both and confirm they hold the same models (e.g., `otozz/whisper-small-finetune_egyptian_seed42`, `..._all_seed84`).
- [ ] The repo's last commit (as of 30 Oct 2026) is dated 31 May 2025 ("move results"), just before the arXiv posting. Note it.

### 4.2 Are the results verifiable?

This repo is unusually traceable. Check each item:

- [ ] **Every experiment has a script.** `src/training/experiment_trainsize.py` (MSA training-size study on Common Voice), `src/training/experiment_scratch.py` (dialect fine-tuning starting from `openai/whisper-small`, no MSA step), `src/training/experiment_finetune.py` (dialect fine-tuning starting from the MSA-fine-tuned checkpoint `otozz/whisper-small-ar_tsize_1.0`). Map each to the paper's research questions.
- [ ] **Every run has a result file.** `results/ex_trainsize/`, `results/ex_scratch/`, `results/ex_finetune/` hold one JSON per checkpoint and seed, with WER and CER on each dialect test set. Pick two numbers from the paper's tables and find them in the JSON files.
- [ ] **Tables and figures can be regenerated.** `results/*.tex` (tables, including `ttest.tex`) and `results/plots/*.pdf` (including cross-dialect matrices `ex_*_cm_wer.pdf` / `ex_*_cm_cer.pdf`) are produced by `results.ipynb`. Check that the plots match the paper's figures.
- [ ] **Seeds.** The paper uses three fixed seeds. The scripts use 42, 84 and 168, but `experiment_finetune.py` currently has only `[168]` in its seed loop (the others ran earlier, judging by the result files). Note this; to reproduce all runs you would restore the full list.
- [ ] **Hyperparameters vs. paper.** In the scripts: learning rate 1e-5, 500 warm-up steps, 5,000 max steps, batch size 8, gradient checkpointing, evaluation and checkpoint every 250 steps, early stopping with patience 3 (threshold 0.001), best model selected by WER. The paper states AdamW with betas 0.9 and 0.99. The scripts do not set the betas, so Hugging Face's default (0.9, 0.999) would apply. Check this against the paper and record it as a paper/code discrepancy if confirmed.
- [ ] **Software versions vs. paper.** The paper reports Python 3.10.4, PyTorch 1.12.1 and Transformers 4.39.3. The repo's `requirements.txt` pins `torch==2.1.2` and leaves Transformers unpinned. Record the mismatch.
- [ ] **Validation vs. test data.** Each training script holds out a random 20% of the dialect training data as the validation set (seeded); test sets are loaded separately in `src/evaluation/evaluate_dialects.py`. Confirm the paper describes the same split.
- [ ] **Text normalization.** The shared utilities (`src/whisper_utils.py`) compute WER/CER on decoded text without any Arabic-specific normalization (no diacritic or punctuation stripping). Find out whether the preprocessed datasets were already normalized. This matters for comparing numbers with other papers.
- [ ] **Spot-check one number (strongly recommended).** Run `evaluate_dialects.py` with one released checkpoint on one dialect test set and compare with the JSON file.

### 4.3 Is it viable for reimplementation (Phase 2)?

Phase 2 asks for a working ASR system trained on at least 10 hours of real speech, with training, evaluation, decoding and a demo UI.

- [ ] **Code stack.** Hugging Face Transformers `Seq2SeqTrainer` with PyTorch: well documented and easy to adapt.
- [ ] **Data preparation is missing from the repo.** The training scripts load datasets already saved to disk (e.g., `egyptian_train/`, `common_voice_arabic_preprocessed/`). The paper says the preprocessed datasets are on Hugging Face. Confirm they are in the collection; otherwise you must write the preprocessing yourself.
- [ ] **Data access.**
  - MASC: open access on IEEE DataPort (https://ieee-dataport.org/open-access/massive-arabic-speech-corpus-masc); check the access terms.
  - Mozilla Common Voice: since October 2025, Common Voice is distributed only through the Mozilla Data Collective; the Hugging Face dataset pages are now empty. `src/evaluation/evaluate_time.py` loads `mozilla-foundation/common_voice_16_1` from Hugging Face and will likely fail as written.
- [ ] **Compute.** The authors used an NVIDIA A100. whisper-small (244M parameters) is likely to fit a free Colab or Kaggle GPU with fp16 and a smaller batch, but test it. Each run is capped at 5,000 steps.
- [ ] **Licensing.** Check the repo license, the model licenses on Hugging Face, and each dataset's license.
- [ ] **Robustness quirk.** `experiment_finetune.py` retries training up to 10 times when an exception occurs. Note it; a reimplementation should fix the cause instead.

### 4.4 Record your verdict

| Check | Pass / Fail / Partial | Evidence (link, file, page) | Notes |
|---|---|---|---|
| Repo is the paper's official repo | | | |
| Every experiment has a script | | | |
| Paper numbers found in result JSON files | | | |
| Plots/tables regenerate from the notebook | | | |
| Hyperparameters and versions match the paper | | | |
| One number spot-checked | | | |
| Preprocessed data available | | | |
| Usable on available compute | | | |
| Licenses allow academic use | | | |

**Red flags (stop and tell the team):** numbers in the paper's tables do not appear in the result files; checkpoints in the collection are missing; the preprocessed datasets are gone and MASC cannot be downloaded.

---

## 5. Step 3: Reading guide

The paper is short; read it twice. Its sections include 3 Methodology (with 3.2 Model, 3.3 Tools and Technologies, 3.4 Metrics), 6 Acknowledgements and 7 References. Note the remaining section numbers from the ISCA PDF.

Suggested order:

1. Abstract and introduction: note the three research questions (effect of MSA training size, whether MSA pre-training helps dialect fine-tuning, dialect-specific vs. dialect-pooled models).
2. Related work: who they build on (a review of dialectal Arabic ASR by Alsayadi et al.; an Arabic benchmark by Abdelali et al. that compared Whisper and USM; Alsharhan and Ramsay's finding that dialect-specific training beat multi-dialect training, especially for Maghrebi).
3. Methodology: data, model, tools, metrics. Pair each detail with the corresponding script in the repo.
4. Results: every table and figure. Copy numbers into a spreadsheet with table/page references, and match them to the JSON files.
5. Discussion and limitations.
6. Repo `results.ipynb`: how plots and the t-test were produced.

Terms to understand before writing Section B: weak supervision, Whisper's multitask decoder tokens (language and task tokens), log-Mel spectrogram (80 Mel bands over 30-second windows for whisper-small; large-v3 uses 128), byte-level BPE tokenizer, sequence-to-sequence cross-entropy, AdamW, warm-up, early stopping, gradient checkpointing, paired t-test, WER above 100% (hallucination).

---

## 6. Step 4: Deliverables (Phase 1 requirements for this paper)

### 6.1 General requirements that apply to everything you write

- Deliverable: a written report (PDF). Recommended length **10 to 15 pages for this paper**.
- Team size 3 to 4. The comparative section (Section 8 below) is written jointly with the Paper 1 reader.
- **IEEE citation style** throughout (see Section 7). Complete reference list at the end.
- Cite papers, datasets, frameworks, the repository and model pages you use.
- Direct quotes in quotation marks with page numbers. Paraphrase everything else in your own words.
- **Zero tolerance for plagiarism:** any plagiarism gives zero for the whole project, for the whole team.

Suggested page budget: A (1 to 1.5), B (2.5 to 3), C (2), D (2.5 to 3), E (1.5), F (0.75), G (1).

Because the paper is short, attribute repo-only details (seeds, step counts, early stopping) to the repository, not the paper.

### A. Summary and Context

- [ ] **Main topic and research objectives.** State the three research questions in your own words.
- [ ] **Specific ASR problem addressed.** Commercial systems handle MSA but struggle with dialects; dialectal data is scarce and skewed toward MSA. The paper asks how far a small Whisper model can go with limited dialectal data.
- [ ] **Key contributions and innovations.** Pointer: a controlled study of MSA training size, MSA pre-training and dialect pooling on five dialects; released fine-tuned models and code. Be precise: the contribution is the experimental findings and released models, not a new architecture.
- [ ] **Significance and potential impact.** Pointer: small amounts of MSA fine-tuning gave a small model performance comparable to much larger non-fine-tuned models; pooled models performed comparably to dialect-specific ones, which suggests one model can serve several dialects when data is scarce. Confirm both against the results.

### B. Technical Architecture and Methodology

- [ ] **Model architecture.** Whisper: transformer encoder over log-Mel features, autoregressive transformer decoder with special tokens for language and task. whisper-small has 244M parameters; give layers, width and heads from the Whisper paper. Include a diagram (redraw it; cite it).
- [ ] **Feature extraction.** 16 kHz audio, 80-band log-Mel spectrogram over 30-second windows (via `WhisperFeatureExtractor`). Confirm in the paper or code.
- [ ] **Acoustic modeling approach.** End-to-end; the encoder is pre-trained on large-scale weakly labeled multilingual data, then the whole model is fine-tuned.
- [ ] **Language modeling integration.** No external LM; the decoder acts as an internal LM. Decoding settings: `generation_max_length=225` in training-time evaluation. Check whether the paper uses greedy or beam search.
- [ ] **Training methodology.**
  - Loss: cross-entropy (stated in the paper).
  - Optimizer: AdamW (paper: betas 0.9 and 0.99; see the discrepancy check in 4.2).
  - Learning rate: kept low to avoid disturbing pre-trained weights (scripts: 1e-5 with 500 warm-up steps).
  - Steps and stopping: 5,000 max steps, evaluation every 250 steps, early stopping (repo).
  - Seeds: three fixed seeds per configuration.
  - Initialization: `openai/whisper-small` for "scratch" runs vs. the MSA-fine-tuned checkpoint for "fine-tune" runs.
- [ ] **Special techniques for Arabic.** Language forced to Arabic in generation; MSA as an intermediate fine-tuning step; dialect pooling; any text normalization in the preprocessed data (check). Note what is absent (no diacritization handling, no morphological preprocessing) if confirmed.
- [ ] **Frameworks and tools.** Python, PyTorch, Hugging Face Transformers, Datasets, Evaluate (with jiwer for WER/CER), TensorBoard; NVIDIA A100 hardware. Cite each you name.

### C. Dataset and Experimental Design

- [ ] **Datasets used.** Table with name, hours, speakers (if given), variety, domain, role. Mozilla Common Voice Arabic for MSA (check which release), MASC for the five dialect groups. The pooled model's card says it was fine-tuned on under 20 hours of the five MASC dialects; find per-dialect hours in the paper.
- [ ] **Common Arabic ASR datasets.** Of the brief's list (MGB-2, MGB-3, Common Voice Arabic, QASR, Shami), Common Voice is the one used for training; check whether any other appears in evaluation. MASC is the dialect source. Explain how MASC assigns dialect labels (per speaker, per channel or per country; check the MASC documentation).
- [ ] **Preprocessing and augmentation.** Resampling, feature extraction, tokenization; any filtering; any augmentation (check; none is visible in the training scripts).
- [ ] **Train/validation/test splits.** Training-size fractions for MSA (20% to 100% in steps of 20%); 80/20 train/validation split per seed; separate test sets per dialect plus an MSA test set.
- [ ] **Evaluation metrics.** WER and CER as defined in Section 3.4; the paper notes WER can exceed 100% when the model hallucinates. State the normalization (see 4.2).
- [ ] **Cross-dialect evaluation.** Each dialect model is tested on every dialect's test set (the cross-dialect matrices in `results/plots/`). Describe what this tells you about similarity between dialects.

### D. Results and Performance Analysis

- [ ] **Quantitative results.** Key WER/CER numbers per dialect and per configuration, in your own tables with table/page citations.
- [ ] **Baselines.** Zero-shot Whisper sizes (tiny, base, small, medium, large-v3, per the result files) vs. fine-tuned whisper-small.
- [ ] **Performance across dialects.** Rank the dialects; note which are hardest and whether pooling helps or hurts each.
- [ ] **Notable findings.** Pointer: MSA pre-training showed minimal benefit for dialects, which the authors read as limited shared features between MSA and dialects; pooled and dialect-specific models performed comparably. Check statistical significance (the repo includes a t-test).
- [ ] **Computational efficiency.** Model size (244M vs. 1,550M for large-v3), training time (the code logs it per run via `TimingCallback`), inference time (`evaluate_time.py` measures average time per test utterance for whisper-small vs. large-v3 in fp16). Report what the paper states and what is missing.

### E. Bias and Fairness Analysis

For each item: what the paper reports, what you can infer from the data, and what is missing.

- [ ] **Dialect bias.** Performance gaps between MSA and each dialect group, and among the five groups. Relate to hours per dialect.
- [ ] **Gender bias.** Any gender breakdown? Common Voice includes optional self-reported gender metadata; did the authors use it? Does MASC provide speaker gender?
- [ ] **Age bias.** Same question for age.
- [ ] **Socioeconomic and educational factors.** Read speech (Common Voice) vs. online media speech (MASC); formal vs. informal registers.
- [ ] **Code-switching bias.** Is Arabic-English or Arabic-French mixing present in the data or addressed? Maghrebi speech often contains French; check whether that affects Maghrebi results.
- [ ] **Dataset representation.** Five broad dialect groups collapse many countries (e.g., "Gulf", "Maghrebi"); which countries and sub-dialects are missing? Is the data balanced across groups?
- [ ] **Did the authors acknowledge fairness concerns?** Look for limitation statements; quote at most one short sentence and paraphrase the rest.

### F. Strengths (Pros)

Angles to evaluate (support each with evidence):
- Exceptional traceability: scripts, per-run results, seeds, notebook, Zenodo archive, released checkpoints.
- Controlled experimental design with multiple seeds and significance testing.
- Practical relevance: small model, limited data, results that guide low-resource practice.
- Uses openly available data.

### G. Limitations and Weaknesses (Cons)

Angles to evaluate:
- Only one model size fine-tuned (whisper-small); larger models only zero-shot.
- Limited dialect data (under 20 hours pooled) and broad dialect groupings.
- No external LM, no diacritics, no code-switching handling (if confirmed).
- Validation set split from training data; test-set sizes per dialect (check).
- Missing preprocessing code in the repo; dependency on Common Voice's new distribution channel.
- Paper/code discrepancies found in Step 2 (optimizer betas, software versions).

---

## 7. Step 5: Citations (IEEE style)

### 7.1 Rules

- **In-text:** numbers in square brackets in order of first citation: [1], [2]. A source keeps its number every time. Several sources: [1], [3] or [2]–[4]. The number can act as a noun: "as found in [1]".
- **Direct quotes:** quotation marks plus page number: "..." [1, p. 1159]. Use the proceedings page numbers (pp. 1158–1162), not the PDF viewer's count.
- **Reference list:** titled "References", ordered by number.
- **Authors:** initials then surname ("Ö. T. Özyilmaz"); keep the diacritics in names. List up to six authors; with seven or more, use the first author and *et al.*
- **Titles:** paper titles in quotation marks, sentence case; proceedings names in italics with IEEE abbreviations.
- **Online sources** (repos, model pages, datasets with no paper): include URL and access date.

### 7.2 Templates

- Conference paper: `[n] A. Author, B. Author, and C. Author, "Title of paper," in *Proc. Name of Conf.*, City, Country, Mon. Year, pp. xx–yy, doi: xx.`
- arXiv preprint: `[n] A. Author, "Title," arXiv:xxxx.xxxxx, Year.`
- Dataset: `[n] A. Author, "Dataset name," Publisher/Host, Year. [Online]. Available: URL`
- Software / repository: `[n] Owner, *Repository name*. (Year). [Online]. Available: URL. Accessed: Mon. DD, YYYY.`
- Model page: `[n] Owner, "Model or collection name," Hugging Face. [Online]. Available: URL. Accessed: Mon. DD, YYYY.`

### 7.3 Ready entries for this paper

Main entries (checked against the ISCA Archive and the repository):

[1] Ö. T. Özyilmaz, M. Coler, and M. Valdenegro-Toro, "Overcoming data scarcity in multi-dialectal Arabic ASR via Whisper fine-tuning," in *Proc. Interspeech 2025*, Rotterdam, The Netherlands, Aug. 2025, pp. 1158–1162, doi: 10.21437/Interspeech.2025-2260.

[2] O-T-O-Z, *finetune-ar-dialects*. (2025). (Replace the GitHub handle with the author names shown on the Zenodo record.) [Online]. Available: https://github.com/O-T-O-Z/finetune-ar-dialects, doi: 10.5281/zenodo.15553149. Accessed: [date].

[3] otozz, "Overcoming data scarcity in multi-dialectal Arabic ASR," Hugging Face model collection. [Online]. Available: https://huggingface.co/collections/otozz/overcoming-data-scarcity-in-multi-dialectal-arabic-asr. Accessed: [date].

Supporting entries you will likely need (verify authors and pages against each DOI or publisher page before submitting):

[4] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, Honolulu, HI, USA, Jul. 2023, pp. 28492–28518.

[5] R. Ardila *et al.*, "Common Voice: A massively-multilingual speech corpus," in *Proc. 12th Lang. Resour. Eval. Conf. (LREC)*, Marseille, France, May 2020, pp. 4218–4222.

[6] T. Wolf *et al.*, "Transformers: State-of-the-art natural language processing," in *Proc. 2020 Conf. Empirical Methods Natural Lang. Process.: System Demonstrations*, Online, Nov. 2020, pp. 38–45.

For MASC and the related-work papers (Alsayadi et al., Abdelali et al., Alsharhan and Ramsay), copy the exact reference from the paper's reference list, then verify it on the publisher's page. Renumber everything in order of first appearance in your report.

### 7.4 Citation checklist

- [ ] Every number, table and figure taken from the paper or the repo has a citation next to it.
- [ ] Repo-only details are cited to the repo [2], not the paper [1].
- [ ] Every quote is short, in quotation marks, with a page number.
- [ ] Every dataset, framework and model named in your text appears in the reference list.
- [ ] Reference numbers are sequential by first appearance.
- [ ] No sentence is copied from any source without quotation marks.

---

## 8. Comparative analysis (shared with Paper 1)

**This section of the report is intentionally empty.** You and the Paper 1 reader write it together, in one sitting. Your job before that meeting is to prepare your half of every point below so the meeting is only about merging.

### 8.1 Why Papers 1 and 3 were paired

Both papers ask overlapping questions on dialectal Arabic: whether to train one model on pooled dialects or one model per dialect, and whether MSA or broad pre-training data helps dialects. They answer them with opposite pre-training philosophies: Paper 1 pre-trains an Arabic-only SpeechT5-style model from scratch; this paper fine-tunes Whisper, a multilingual model trained with weak supervision. Paper 1 also reports zero-shot Whisper numbers, which gives a direct bridge between the two.

### 8.2 Ground rules to agree on at the start of the meeting

- Compare absolute WER/CER only on the **same test set with the same text normalization**. Otherwise compare trends (e.g., "pooling helped low-resource dialects in both papers"), not numbers.
- Agree on dialect names: map Paper 1's region codes to this paper's five groups (Gulf, Levantine, Iraqi, Egyptian, Maghrebi).
- Every claim in the comparison cites both papers.

### 8.3 Points to prepare (Paper 3 side)

For each point, write 3 to 6 bullet notes with page/table or repo-file references.

1. **Architectural differences.** Whisper's multilingual encoder-decoder vs. Paper 1's Arabic-only encoder-decoder. Note: pre-training data (weakly labeled audio-transcript pairs vs. unlabeled speech + text), input features (log-Mel vs. raw waveform), tokenizer (multilingual byte-level BPE vs. character-level SentencePiece), loss (cross-entropy only vs. joint CTC + cross-entropy), decoding.
2. **Dataset differences.** Hours per dialect, number of dialect groups (5 here), data sources (read speech and online media), all open. List the exact test sets so you can find any overlap with Paper 1.
3. **Performance comparison.** Your best MSA and per-dialect WER/CER with test set names. The zero-shot Whisper numbers this paper reports, to compare with any zero-shot Whisper numbers in Paper 1. Under which conditions this paper's approach wins.
4. **Computational efficiency.** 244M parameters, A100, 5,000-step runs, training time logs, inference time per utterance (whisper-small vs. large-v3).
5. **Practical deployment.** Hugging Face Transformers pipeline, released checkpoints, data availability, licenses, hardware needs.
6. **Robustness to linguistic challenges.** Dialectal variation (pooling result), code-switching (likely not handled; confirm), diacritics (not handled; confirm), morphology (subword tokenizer not built for Arabic).
7. **Bias and fairness.** What this paper reports and acknowledges, from your Section E.
8. **Overall assessment.** This paper's two strongest and two weakest points relative to Arabic-only pre-training.

### 8.4 Prep table (fill your column before the meeting)

| Point | Paper 3 notes | Evidence (section/table/page or repo file) | Paper 1 notes (partner fills) |
|---|---|---|---|
| Architecture | | | |
| Datasets | | | |
| Performance | | | |
| Efficiency | | | |
| Deployment | | | |
| Linguistic robustness | | | |
| Bias and fairness | | | |
| Overall | | | |

### 8.5 Merge plan

1. Each reader brings the filled table.
2. Agree on ground rules (8.2), then go point by point: identify the agreement, the difference, and which approach is better under which condition.
3. Write the section as prose, one subsection per point, plus one summary table.
4. One person does a final pass for consistent terminology and citation numbering.

---

## 9. Final checklist before handing in

- [ ] Repository verdict table (4.4) completed and shared with the team.
- [ ] Sections A to G written, each claim traceable to a page/table or repo file.
- [ ] Figures redrawn or cited.
- [ ] IEEE references complete and verified; quotes have page numbers.
- [ ] Prep table for the comparison filled before the joint meeting.
- [ ] Plagiarism self-check: no copied sentences without quotation marks.
