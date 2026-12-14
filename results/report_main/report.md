# Evaluation report

Runs: `paper_pooled` (otozz/whisper-small-finetune_all_seed42), `e1_msa` (/kaggle/working/runs/e1_msa/best), `e2_pooled` (/kaggle/working/runs/e2_pooled/best)

Normalisation levels: **raw** (as scored in Paper 3), **light** (Paper 2-style cleanup; our main metric), **strict** (light + alef/hamza, ta marbuta, alef maqsura folding).

## 1. WER (%) per test set and normalisation level

| model | test_set | raw | light | strict | light 95% CI | CER (light) |
|---|---|---|---|---|---|---|
| e1_msa | egyptian | 85.05 | 82.87 | 79.56 | 81.0-85.1 | 45.76 |
| e1_msa | gulf | 91.70 | 88.70 | 86.95 | 85.9-92.0 | 53.89 |
| e1_msa | iraqi | 94.16 | 91.13 | 88.45 | 89.4-93.2 | 53.72 |
| e1_msa | levantine | 82.05 | 77.37 | 76.25 | 74.7-80.6 | 47.25 |
| e1_msa | maghrebi | 95.29 | 91.91 | 91.16 | 89.3-95.5 | 56.66 |
| e1_msa | msa | 46.30 | 22.39 | 21.26 | 21.9-22.9 | 6.83 |
| e2_pooled | egyptian | 76.43 | 73.20 | 68.67 | 69.8-77.4 | 43.91 |
| e2_pooled | gulf | 88.28 | 83.48 | 81.21 | 78.2-89.2 | 59.95 |
| e2_pooled | iraqi | 83.77 | 79.56 | 76.77 | 76.1-83.8 | 49.97 |
| e2_pooled | levantine | 75.59 | 70.00 | 68.34 | 66.8-73.3 | 46.05 |
| e2_pooled | maghrebi | 94.86 | 91.79 | 90.93 | 86.4-97.7 | 64.62 |
| e2_pooled | msa | 46.89 | 23.22 | 21.99 | 22.6-23.9 | 7.39 |
| paper_pooled | egyptian | 78.25 | 75.37 | 71.27 | 73.5-77.4 | 46.43 |
| paper_pooled | gulf | 85.21 | 81.71 | 79.66 | 78.9-84.7 | 58.92 |
| paper_pooled | iraqi | 87.60 | 84.20 | 81.64 | 81.9-86.7 | 52.51 |
| paper_pooled | levantine | 77.10 | 72.13 | 70.61 | 70.0-74.6 | 47.47 |
| paper_pooled | maghrebi | 94.85 | 92.34 | 91.51 | 88.0-97.4 | 63.60 |
| paper_pooled | msa | 56.16 | 35.31 | 33.33 | 34.6-35.8 | 11.99 |

![WER by model](figures/wer_by_model_light.png)

## 2. Reproduction of the paper's numbers (raw scoring)

Paper MSA values for `tsize_1.0` are means over three random 80% subsets; ours use the full test set, so differences of a few tenths are expected.

| model | test_set | paper_wer | our_wer_raw | paper_cer | our_cer_raw |
|---|---|---|---|---|---|
| paper_pooled | egyptian | 77.96 | 78.25 | 47.97 | 48.29 |
| paper_pooled | gulf | 84.92 | 85.21 | 60.27 | 60.77 |
| paper_pooled | iraqi | 87.02 | 87.60 | 54.03 | 54.43 |
| paper_pooled | levantine | 76.88 | 77.10 | 50.46 | 50.74 |
| paper_pooled | maghrebi | 94.74 | 94.85 | 64.99 | 64.94 |
| paper_pooled | msa | 56.18 | 56.16 | 22.62 | 22.62 |

## 3. How much of the error is orthography?

`light_drop_pts`: WER points removed by Paper 2-style cleanup; `strict_extra_drop_pts`: further points removed by letter folding (spelling variants counted as errors under raw scoring). `orthographic_share_of_raw_errors_pct`: share of the raw WER that disappears under strict scoring; `orthographic_share_of_light_errors_pct`: share of the light WER that letter folding removes.

| model | test_set | wer_raw | wer_light | wer_strict | light_drop_pts | strict_extra_drop_pts | orthographic_share_of_raw_errors_pct | orthographic_share_of_light_errors_pct |
|---|---|---|---|---|---|---|---|---|
| paper_pooled | msa | 56.16 | 35.31 | 33.33 | 20.85 | 1.98 | 40.66 | 5.61 |
| paper_pooled | egyptian | 78.25 | 75.37 | 71.27 | 2.88 | 4.11 | 8.93 | 5.45 |
| paper_pooled | gulf | 85.21 | 81.71 | 79.66 | 3.50 | 2.05 | 6.52 | 2.51 |
| paper_pooled | iraqi | 87.60 | 84.20 | 81.64 | 3.40 | 2.57 | 6.81 | 3.05 |
| paper_pooled | levantine | 77.10 | 72.13 | 70.61 | 4.97 | 1.52 | 8.42 | 2.10 |
| paper_pooled | maghrebi | 94.85 | 92.34 | 91.51 | 2.52 | 0.83 | 3.53 | 0.90 |
| e1_msa | msa | 46.30 | 22.39 | 21.26 | 23.91 | 1.13 | 54.07 | 5.03 |
| e1_msa | egyptian | 85.05 | 82.87 | 79.56 | 2.18 | 3.31 | 6.46 | 3.99 |
| e1_msa | gulf | 91.70 | 88.70 | 86.95 | 3.00 | 1.74 | 5.17 | 1.96 |
| e1_msa | iraqi | 94.16 | 91.13 | 88.45 | 3.02 | 2.69 | 6.06 | 2.95 |
| e1_msa | levantine | 82.05 | 77.37 | 76.25 | 4.69 | 1.12 | 7.08 | 1.45 |
| e1_msa | maghrebi | 95.29 | 91.91 | 91.16 | 3.37 | 0.76 | 4.34 | 0.82 |
| e2_pooled | msa | 46.89 | 23.22 | 21.99 | 23.67 | 1.23 | 53.11 | 5.30 |
| e2_pooled | egyptian | 76.43 | 73.20 | 68.67 | 3.23 | 4.53 | 10.16 | 6.19 |
| e2_pooled | gulf | 88.28 | 83.48 | 81.21 | 4.80 | 2.27 | 8.00 | 2.71 |
| e2_pooled | iraqi | 83.77 | 79.56 | 76.77 | 4.22 | 2.78 | 8.36 | 3.50 |
| e2_pooled | levantine | 75.59 | 70.00 | 68.34 | 5.58 | 1.66 | 9.58 | 2.37 |
| e2_pooled | maghrebi | 94.86 | 91.79 | 90.93 | 3.06 | 0.87 | 4.14 | 0.94 |

![Normalisation effect](figures/normalisation_effect.png)

## 4. Error types and hallucinations (`e2_pooled`, light)

Substitutions / deletions / insertions as % of reference words:

| test_set | wer | sub_pct | del_pct | ins_pct | ref_words | n_utterances | n_empty_refs |
|---|---|---|---|---|---|---|---|
| msa | 23.22 | 20.03 | 1.49 | 1.70 | 53265 | 10478 | 0 |
| egyptian | 73.20 | 47.53 | 12.17 | 13.49 | 30525 | 4429 | 4 |
| gulf | 83.48 | 47.79 | 13.49 | 22.19 | 32317 | 5393 | 15 |
| iraqi | 79.56 | 53.03 | 12.34 | 14.19 | 17491 | 3142 | 0 |
| levantine | 70.00 | 44.04 | 13.13 | 12.83 | 21385 | 3519 | 43 |
| maghrebi | 91.79 | 56.55 | 13.57 | 21.67 | 23227 | 4163 | 9 |

Share of utterances (%) flagged: WER > 100%, runaway output (> 2x reference + 5 words), a 3-gram repeated 3+ times, or generation cut at the token limit:

| test_set | flag_wer_over_100 | flag_runaway | flag_repetition | flag_truncated | flag_any |
|---|---|---|---|---|---|
| msa | 0.42 | 0.02 | 0.02 | 0.03 | 0.43 |
| egyptian | 8.10 | 0.45 | 0.56 | 1.22 | 8.96 |
| gulf | 9.76 | 0.98 | 0.76 | 2.31 | 11.34 |
| iraqi | 14.26 | 0.48 | 0.45 | 0.76 | 14.74 |
| levantine | 7.97 | 1.09 | 0.56 | 1.01 | 9.12 |
| maghrebi | 12.32 | 0.77 | 0.84 | 2.01 | 13.59 |

## 5. Most frequent errors (`e2_pooled`, all test sets)

Substitutions (reference -> hypothesis):

| ref | hyp | count |
|---|---|---|
| فى | في | 83 |
| انا | أنا | 70 |
| الي | اللي | 70 |
| او | أو | 61 |
| في | فيه | 58 |
| ان | أن | 49 |
| علي | على | 48 |
| أنا | انا | 38 |
| فيه | في | 34 |
| الى | إلى | 28 |
| شي | شيء | 28 |
| و | ولا | 27 |
| اللى | اللي | 26 |
| اي | أي | 25 |
| هذه | هذا | 24 |

Deleted words:

| word | count |
|---|---|
| في | 306 |
| و | 265 |
| من | 229 |
| nbsp | 175 |
| ما | 143 |
| لا | 114 |
| على | 111 |
| يا | 107 |
| الله | 105 |
| أن | 101 |

Inserted words:

| word | count |
|---|---|
| لا | 4143 |
| ال | 916 |
| و | 644 |
| يالله | 426 |
| أن | 360 |
| ما | 339 |
| يا | 283 |
| الله | 267 |
| ايش | 261 |
| في | 226 |

## 6. WER by utterance length

![WER by length](figures/wer_by_length.png)

WER (%) and number of utterances per reference length (words):

| test_set | 1-3 | 4-7 | 8-15 | 16-30 | 31+ |
|---|---|---|---|---|---|
| egyptian | 120.42 (n=971) | 74.16 (n=2034) | 68.12 (n=1182) | 60.56 (n=218) | 76.82 (n=24) |
| gulf | 129.78 (n=1476) | 85.98 (n=2461) | 71.07 (n=1326) | 74.39 (n=127) | 85.86 (n=3) |
| iraqi | 110.04 (n=739) | 82.54 (n=1814) | 65.04 (n=554) | 68.26 (n=34) | 100.00 (n=1) |
| levantine | 86.89 (n=556) | 67.18 (n=2155) | 71.31 (n=760) | 72.05 (n=45) | 64.06 (n=3) |
| maghrebi | 152.44 (n=1168) | 85.13 (n=2113) | 77.57 (n=813) | 106.52 (n=65) | 128.28 (n=4) |
| msa | 27.08 (n=2549) | 23.82 (n=6544) | 19.87 (n=1381) | 40.91 (n=4) | - |

## 7. Bias and fairness slices (`e2_pooled`, light)

**gender** - Common Voice self-reported gender (MSA only; most clips unlabelled):

| test_set | gender | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | female | 1646 | 19.31 | 18.15 | 20.39 |
| msa | male | 4593 | 22.81 | 22.05 | 23.59 |
| msa | (unlabelled) | 4199 | 25.26 | 23.96 | 26.71 |
| msa | other | 40 | 29.56 | 19.29 | 38.61 |
| egyptian | (unlabelled) | 4429 | 73.20 | 69.94 | 77.17 |
| gulf | (unlabelled) | 5393 | 83.48 | 78.37 | 88.43 |
| iraqi | (unlabelled) | 3142 | 79.56 | 76.19 | 83.91 |
| levantine | (unlabelled) | 3519 | 70.00 | 66.81 | 73.22 |
| maghrebi | (unlabelled) | 4163 | 91.79 | 86.28 | 97.53 |

**age** - Common Voice self-reported age band (MSA only):

| test_set | age | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | thirties | 1622 | 21.48 | 20.37 | 22.75 |
| msa | twenties | 3719 | 22.10 | 21.31 | 22.83 |
| msa | (unlabelled) | 4286 | 24.83 | 23.57 | 26.55 |
| msa | fourties | 318 | 20.10 | 17.98 | 22.72 |
| msa | teens | 443 | 25.19 | 22.70 | 27.66 |
| msa | sixties | 61 | 33.56 | 26.72 | 40.59 |
| msa | fifties | 25 | 16.98 | 10.35 | 23.80 |
| egyptian | (unlabelled) | 4429 | 73.20 | 69.94 | 77.17 |
| gulf | (unlabelled) | 5393 | 83.48 | 78.37 | 88.43 |
| iraqi | (unlabelled) | 3142 | 79.56 | 76.19 | 83.91 |
| levantine | (unlabelled) | 3519 | 70.00 | 66.81 | 73.22 |
| maghrebi | (unlabelled) | 4163 | 91.79 | 86.28 | 97.53 |

**has_latin** - utterances whose reference contains Latin script (code-switching proxy):

| test_set | has_latin | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | False | 10462 | 23.14 | 22.54 | 23.80 |
| egyptian | False | 4302 | 71.87 | 68.63 | 75.68 |
| egyptian | True | 127 | 104.25 | 76.96 | 148.99 |
| gulf | False | 5065 | 81.39 | 75.90 | 87.36 |
| gulf | True | 328 | 109.77 | 86.55 | 140.91 |
| iraqi | False | 3005 | 81.53 | 77.97 | 85.41 |
| iraqi | True | 137 | 49.16 | 42.45 | 56.23 |
| levantine | False | 3473 | 69.82 | 67.02 | 73.69 |
| levantine | True | 46 | 78.40 | 69.16 | 86.63 |
| maghrebi | False | 3795 | 89.51 | 84.31 | 94.97 |
| maghrebi | True | 368 | 117.72 | 90.31 | 154.87 |

**Dialect gap**: see the WER per variety in section 1; the gap to MSA is the dialect bias Paper 3 set out to reduce.

## 8. Are confidence scores meaningful?

![Calibration](figures/calibration.png)

Bins with fewer than 20 utterances are left out of the figure.

| bin | mean_confidence | mean_accuracy | n_utterances |
|---|---|---|---|
| (-0.001, 0.1] | 0.08 | 0.00 | 8 |
| (0.1, 0.2] | 0.16 | 0.00 | 387 |
| (0.2, 0.3] | 0.26 | 0.03 | 721 |
| (0.3, 0.4] | 0.36 | 0.06 | 1255 |
| (0.4, 0.5] | 0.45 | 0.10 | 2197 |
| (0.5, 0.6] | 0.55 | 0.18 | 3321 |
| (0.6, 0.7] | 0.65 | 0.28 | 4416 |
| (0.7, 0.8] | 0.75 | 0.41 | 5410 |
| (0.8, 0.9] | 0.85 | 0.62 | 6576 |
| (0.9, 1.0] | 0.95 | 0.86 | 6833 |

## 9. Model x test-set matrix

![Matrix](figures/model_by_test_set.png)

## 10. Paired comparison: `e2_pooled` vs `paper_pooled` (light)

`delta` = WER(second) - WER(first) on identical utterances; negative favours the second model. p-values: paired bootstrap and Wilcoxon signed-rank (Holm-corrected across test sets).

| test_set | n_utterances | wer_paper_pooled | wer_e2_pooled | delta | delta_ci_low | delta_ci_high | bootstrap_p | wilcoxon_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|---|
| msa | 10478 | 35.31 | 23.22 | -12.09 | -12.7 | -11.44 | < 0.002 | < 0.001 | < 0.001 |
| egyptian | 4429 | 75.37 | 73.2 | -2.179 | -5.568 | 2.201 | 0.304 | < 0.001 | < 0.001 |
| gulf | 5393 | 81.71 | 83.48 | 1.767 | -3.512 | 7.445 | 0.57 | < 0.001 | < 0.001 |
| iraqi | 3142 | 84.2 | 79.56 | -4.648 | -8.382 | -0.184 | 0.038 | < 0.001 | < 0.001 |
| levantine | 3519 | 72.13 | 70 | -2.128 | -5.164 | 1.323 | 0.206 | < 0.001 | < 0.001 |
| maghrebi | 4163 | 92.34 | 91.79 | -0.5425 | -6.772 | 5.455 | 0.836 | < 0.001 | < 0.001 |

The bootstrap tests corpus WER, which a few long looping outputs can dominate; Wilcoxon tests which model has fewer errors utterance by utterance. `fewer_errors_*`: utterances where that model has fewer errors (the rest are ties). `loops_*`: outputs with a gzip compression ratio above 2.4. `wer_no_loops_*`: WER without the utterances where either model loops.

| test_set | n_utterances | fewer_errors_paper_pooled | fewer_errors_e2_pooled | loops_paper_pooled | loops_e2_pooled | wer_no_loops_paper_pooled | wer_no_loops_e2_pooled |
|---|---|---|---|---|---|---|---|
| msa | 10478 | 1074 | 4822 | 10 | 3 | 35.17 | 22.85 |
| egyptian | 4429 | 771 | 1717 | 61 | 59 | 72.29 | 65.79 |
| gulf | 5393 | 1020 | 1950 | 120 | 124 | 74.22 | 68.06 |
| iraqi | 3142 | 560 | 1191 | 24 | 26 | 81.68 | 74.62 |
| levantine | 3519 | 684 | 1284 | 35 | 38 | 69.34 | 63.62 |
| maghrebi | 4163 | 794 | 1411 | 76 | 87 | 83.06 | 77.86 |

## 11. Decoding time (batch evaluation, includes data loading)

| model | test_set | utterances | audio_hours | seconds | seconds_per_utterance | real_time_factor |
|---|---|---|---|---|---|---|
| paper_pooled | msa | 10478 | 12.654 | 1100.600 | 0.105 | 0.024 |
| paper_pooled | egyptian | 4433 | 4.096 | 664.600 | 0.150 | 0.045 |
| paper_pooled | gulf | 5408 | 3.812 | 893.200 | 0.165 | 0.065 |
| paper_pooled | iraqi | 3142 | 2.633 | 392.000 | 0.125 | 0.041 |
| paper_pooled | levantine | 3562 | 3.778 | 474.100 | 0.133 | 0.035 |
| paper_pooled | maghrebi | 4172 | 3.522 | 623.600 | 0.149 | 0.049 |
| e1_msa | msa | 10478 | 12.654 | 992.800 | 0.095 | 0.022 |
| e1_msa | egyptian | 4433 | 4.096 | 548.700 | 0.124 | 0.037 |
| e1_msa | gulf | 5408 | 3.812 | 667.800 | 0.123 | 0.049 |
| e1_msa | iraqi | 3142 | 2.633 | 340.700 | 0.108 | 0.036 |
| e1_msa | levantine | 3562 | 3.778 | 399.100 | 0.112 | 0.029 |
| e1_msa | maghrebi | 4172 | 3.522 | 496.400 | 0.119 | 0.039 |
| e2_pooled | msa | 10478 | 12.654 | 1004.200 | 0.096 | 0.022 |
| e2_pooled | egyptian | 4433 | 4.096 | 660.500 | 0.149 | 0.045 |
| e2_pooled | gulf | 5408 | 3.812 | 898.200 | 0.166 | 0.065 |
| e2_pooled | iraqi | 3142 | 2.633 | 386.700 | 0.123 | 0.041 |
| e2_pooled | levantine | 3562 | 3.778 | 474.100 | 0.133 | 0.035 |
| e2_pooled | maghrebi | 4172 | 3.522 | 662.700 | 0.159 | 0.052 |
