# Evaluation report

Runs: `e2_pooled` (/kaggle/working/runs/e2_pooled/best), `e3_egyptian` (/kaggle/working/runs/e3_egyptian/best)

Normalisation levels: **raw** (as scored in Paper 3), **light** (Paper 2-style cleanup; our main metric), **strict** (light + alef/hamza, ta marbuta, alef maqsura folding).

## 1. WER (%) per test set and normalisation level

| model | test_set | raw | light | strict | light 95% CI | CER (light) |
|---|---|---|---|---|---|---|
| e2_pooled | egyptian | 76.43 | 73.20 | 68.67 | 69.8-77.4 | 43.91 |
| e2_pooled | gulf | 88.28 | 83.48 | 81.21 | 78.2-89.2 | 59.95 |
| e2_pooled | iraqi | 83.77 | 79.56 | 76.77 | 76.1-83.8 | 49.97 |
| e2_pooled | levantine | 75.59 | 70.00 | 68.34 | 66.8-73.3 | 46.05 |
| e2_pooled | maghrebi | 94.86 | 91.79 | 90.93 | 86.4-97.7 | 64.62 |
| e2_pooled | msa | 46.89 | 23.22 | 21.99 | 22.6-23.9 | 7.39 |
| e3_egyptian | egyptian | 72.88 | 69.51 | 65.11 | 66.4-73.1 | 44.16 |
| e3_egyptian | gulf | 105.66 | 102.04 | 99.48 | 96.1-108.4 | 73.05 |
| e3_egyptian | iraqi | 100.86 | 97.74 | 94.88 | 93.3-102.9 | 62.49 |
| e3_egyptian | levantine | 87.32 | 82.53 | 80.27 | 78.6-87.0 | 57.58 |
| e3_egyptian | maghrebi | 104.01 | 101.79 | 100.40 | 96.3-107.0 | 73.31 |
| e3_egyptian | msa | 48.36 | 25.41 | 24.13 | 24.8-26.0 | 8.19 |

![WER by model](figures/wer_by_model_light.png)

## 3. How much of the error is orthography?

`light_drop_pts`: WER points removed by Paper 2-style cleanup; `strict_extra_drop_pts`: further points removed by letter folding (spelling variants counted as errors under raw scoring). `orthographic_share_of_raw_errors_pct`: share of the raw WER that disappears under strict scoring; `orthographic_share_of_light_errors_pct`: share of the light WER that letter folding removes.

| model | test_set | wer_raw | wer_light | wer_strict | light_drop_pts | strict_extra_drop_pts | orthographic_share_of_raw_errors_pct | orthographic_share_of_light_errors_pct |
|---|---|---|---|---|---|---|---|---|
| e2_pooled | msa | 46.89 | 23.22 | 21.99 | 23.67 | 1.23 | 53.11 | 5.30 |
| e2_pooled | egyptian | 76.43 | 73.20 | 68.67 | 3.23 | 4.53 | 10.16 | 6.19 |
| e2_pooled | gulf | 88.28 | 83.48 | 81.21 | 4.80 | 2.27 | 8.00 | 2.71 |
| e2_pooled | iraqi | 83.77 | 79.56 | 76.77 | 4.22 | 2.78 | 8.36 | 3.50 |
| e2_pooled | levantine | 75.59 | 70.00 | 68.34 | 5.58 | 1.66 | 9.58 | 2.37 |
| e2_pooled | maghrebi | 94.86 | 91.79 | 90.93 | 3.06 | 0.87 | 4.14 | 0.94 |
| e3_egyptian | msa | 48.36 | 25.41 | 24.13 | 22.95 | 1.27 | 50.09 | 5.01 |
| e3_egyptian | egyptian | 72.88 | 69.51 | 65.11 | 3.37 | 4.40 | 10.66 | 6.33 |
| e3_egyptian | gulf | 105.66 | 102.04 | 99.48 | 3.63 | 2.56 | 5.85 | 2.51 |
| e3_egyptian | iraqi | 100.86 | 97.74 | 94.88 | 3.13 | 2.85 | 5.93 | 2.92 |
| e3_egyptian | levantine | 87.32 | 82.53 | 80.27 | 4.79 | 2.26 | 8.08 | 2.74 |
| e3_egyptian | maghrebi | 104.01 | 101.79 | 100.40 | 2.22 | 1.39 | 3.47 | 1.37 |

![Normalisation effect](figures/normalisation_effect.png)

## 4. Error types and hallucinations (`e3_egyptian`, light)

Substitutions / deletions / insertions as % of reference words:

| test_set | wer | sub_pct | del_pct | ins_pct | ref_words | n_utterances | n_empty_refs |
|---|---|---|---|---|---|---|---|
| msa | 25.41 | 22.14 | 1.53 | 1.73 | 53265 | 10478 | 0 |
| egyptian | 69.51 | 44.81 | 11.35 | 13.35 | 30525 | 4429 | 4 |
| gulf | 102.04 | 57.36 | 15.04 | 29.63 | 32317 | 5393 | 15 |
| iraqi | 97.74 | 65.02 | 10.27 | 22.44 | 17491 | 3142 | 0 |
| levantine | 82.53 | 50.25 | 12.84 | 19.44 | 21385 | 3519 | 43 |
| maghrebi | 101.79 | 64.47 | 13.05 | 24.27 | 23227 | 4163 | 9 |

Share of utterances (%) flagged: WER > 100%, runaway output (> 2x reference + 5 words), a 3-gram repeated 3+ times, or generation cut at the token limit:

| test_set | flag_wer_over_100 | flag_runaway | flag_repetition | flag_truncated | flag_any |
|---|---|---|---|---|---|
| msa | 0.59 | 0.02 | 0.02 | 0.03 | 0.60 |
| egyptian | 8.39 | 0.59 | 0.74 | 1.49 | 9.43 |
| gulf | 12.33 | 1.52 | 1.31 | 2.88 | 14.00 |
| iraqi | 24.16 | 0.67 | 0.57 | 1.18 | 24.76 |
| levantine | 12.13 | 1.54 | 0.90 | 1.63 | 13.84 |
| maghrebi | 17.21 | 0.93 | 0.96 | 2.37 | 18.74 |

## 5. Most frequent errors (`e3_egyptian`, all test sets)

Substitutions (reference -> hypothesis):

| ref | hyp | count |
|---|---|---|
| فى | في | 81 |
| الي | اللي | 77 |
| أنا | انا | 59 |
| على | علي | 55 |
| أو | او | 52 |
| في | فيه | 47 |
| علي | على | 46 |
| إلى | الى | 46 |
| انا | أنا | 45 |
| التي | اللي | 42 |
| أن | ان | 40 |
| ان | أن | 39 |
| الى | إلى | 36 |
| الذي | اللي | 32 |
| او | أو | 32 |

Deleted words:

| word | count |
|---|---|
| و | 283 |
| في | 266 |
| من | 215 |
| nbsp | 164 |
| ما | 141 |
| على | 124 |
| الله | 117 |
| يا | 113 |
| لا | 99 |
| أن | 92 |

Inserted words:

| word | count |
|---|---|
| لا | 3687 |
| انا | 1116 |
| و | 883 |
| بس | 716 |
| ال | 657 |
| نحن | 562 |
| nbsp | 516 |
| يا | 495 |
| ده | 357 |
| هيا | 347 |

## 6. WER by utterance length

![WER by length](figures/wer_by_length.png)

WER (%) and number of utterances per reference length (words):

| test_set | 1-3 | 4-7 | 8-15 | 16-30 | 31+ |
|---|---|---|---|---|---|
| egyptian | 106.45 (n=971) | 71.46 (n=2034) | 63.88 (n=1182) | 61.36 (n=218) | 70.86 (n=24) |
| gulf | 160.70 (n=1476) | 104.99 (n=2461) | 87.37 (n=1326) | 86.56 (n=127) | 87.88 (n=3) |
| iraqi | 120.08 (n=739) | 105.41 (n=1814) | 78.83 (n=554) | 78.35 (n=34) | 93.75 (n=1) |
| levantine | 137.22 (n=556) | 77.83 (n=2155) | 81.62 (n=760) | 70.10 (n=45) | 70.31 (n=3) |
| maghrebi | 160.57 (n=1168) | 96.19 (n=2113) | 88.08 (n=813) | 109.78 (n=65) | 122.76 (n=4) |
| msa | 29.40 (n=2549) | 25.94 (n=6544) | 22.14 (n=1381) | 45.45 (n=4) | - |

## 7. Bias and fairness slices (`e3_egyptian`, light)

**gender** - Common Voice self-reported gender (MSA only; most clips unlabelled):

| test_set | gender | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | female | 1646 | 21.34 | 20.22 | 22.41 |
| msa | male | 4593 | 25.24 | 24.40 | 25.98 |
| msa | (unlabelled) | 4199 | 27.28 | 26.07 | 28.48 |
| msa | other | 40 | 28.57 | 20.15 | 38.10 |
| egyptian | (unlabelled) | 4429 | 69.51 | 66.31 | 73.22 |
| gulf | (unlabelled) | 5393 | 102.04 | 95.89 | 108.21 |
| iraqi | (unlabelled) | 3142 | 97.74 | 93.49 | 102.95 |
| levantine | (unlabelled) | 3519 | 82.53 | 78.94 | 87.04 |
| maghrebi | (unlabelled) | 4163 | 101.79 | 96.24 | 106.96 |

**age** - Common Voice self-reported age band (MSA only):

| test_set | age | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | thirties | 1622 | 23.36 | 22.15 | 24.61 |
| msa | twenties | 3719 | 24.57 | 23.73 | 25.40 |
| msa | (unlabelled) | 4286 | 26.88 | 25.78 | 28.46 |
| msa | fourties | 318 | 21.76 | 19.39 | 24.21 |
| msa | teens | 443 | 27.12 | 24.43 | 29.88 |
| msa | sixties | 61 | 39.93 | 33.44 | 47.54 |
| msa | fifties | 25 | 19.50 | 12.64 | 26.85 |
| egyptian | (unlabelled) | 4429 | 69.51 | 66.31 | 73.22 |
| gulf | (unlabelled) | 5393 | 102.04 | 95.89 | 108.21 |
| iraqi | (unlabelled) | 3142 | 97.74 | 93.49 | 102.95 |
| levantine | (unlabelled) | 3519 | 82.53 | 78.94 | 87.04 |
| maghrebi | (unlabelled) | 4163 | 101.79 | 96.24 | 106.96 |

**has_latin** - utterances whose reference contains Latin script (code-switching proxy):

| test_set | has_latin | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | False | 10462 | 25.34 | 24.68 | 26.06 |
| egyptian | False | 4302 | 69.08 | 65.81 | 72.63 |
| egyptian | True | 127 | 79.73 | 76.51 | 82.89 |
| gulf | False | 5065 | 99.67 | 93.52 | 105.80 |
| gulf | True | 328 | 131.93 | 107.06 | 156.28 |
| iraqi | False | 3005 | 98.72 | 94.18 | 104.38 |
| iraqi | True | 137 | 82.58 | 74.54 | 92.79 |
| levantine | False | 3473 | 82.51 | 78.70 | 87.13 |
| levantine | True | 46 | 83.30 | 74.97 | 90.44 |
| maghrebi | False | 3795 | 97.04 | 93.02 | 101.87 |
| maghrebi | True | 368 | 155.72 | 116.91 | 202.28 |

**Dialect gap**: see the WER per variety in section 1; the gap to MSA is the dialect bias Paper 3 set out to reduce.

## 8. Are confidence scores meaningful?

![Calibration](figures/calibration.png)

Bins with fewer than 20 utterances are left out of the figure.

| bin | mean_confidence | mean_accuracy | n_utterances |
|---|---|---|---|
| (-0.001, 0.1] | 0.09 | 0.00 | 3 |
| (0.1, 0.2] | 0.15 | 0.01 | 277 |
| (0.2, 0.3] | 0.26 | 0.02 | 498 |
| (0.3, 0.4] | 0.36 | 0.03 | 1151 |
| (0.4, 0.5] | 0.45 | 0.06 | 2270 |
| (0.5, 0.6] | 0.55 | 0.12 | 3625 |
| (0.6, 0.7] | 0.65 | 0.21 | 4718 |
| (0.7, 0.8] | 0.75 | 0.37 | 5637 |
| (0.8, 0.9] | 0.85 | 0.58 | 6736 |
| (0.9, 1.0] | 0.94 | 0.83 | 6209 |

## 9. Model x test-set matrix

![Matrix](figures/model_by_test_set.png)

## 10. Paired comparison: `e3_egyptian` vs `e2_pooled` (light)

`delta` = WER(second) - WER(first) on identical utterances; negative favours the second model. p-values: paired bootstrap and Wilcoxon signed-rank (Holm-corrected across test sets).

| test_set | n_utterances | wer_e2_pooled | wer_e3_egyptian | delta | delta_ci_low | delta_ci_high | bootstrap_p | wilcoxon_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|---|
| msa | 10478 | 23.22 | 25.41 | 2.189 | 1.797 | 2.568 | < 0.002 | < 0.001 | < 0.001 |
| egyptian | 4429 | 73.2 | 69.51 | -3.682 | -8.167 | 0.4183 | 0.094 | < 0.001 | < 0.001 |
| gulf | 5393 | 83.48 | 102 | 18.56 | 11.91 | 25 | < 0.002 | < 0.001 | < 0.001 |
| iraqi | 3142 | 79.56 | 97.74 | 18.18 | 13.47 | 22.78 | < 0.002 | < 0.001 | < 0.001 |
| levantine | 3519 | 70 | 82.53 | 12.53 | 8.258 | 17.31 | < 0.002 | < 0.001 | < 0.001 |
| maghrebi | 4163 | 91.79 | 101.8 | 9.997 | 3.685 | 15.47 | 0.002 | < 0.001 | < 0.001 |

The bootstrap tests corpus WER, which a few long looping outputs can dominate; Wilcoxon tests which model has fewer errors utterance by utterance. `fewer_errors_*`: utterances where that model has fewer errors (the rest are ties). `loops_*`: outputs with a gzip compression ratio above 2.4. `wer_no_loops_*`: WER without the utterances where either model loops.

| test_set | n_utterances | fewer_errors_e2_pooled | fewer_errors_e3_egyptian | loops_e2_pooled | loops_e3_egyptian | wer_no_loops_e2_pooled | wer_no_loops_e3_egyptian |
|---|---|---|---|---|---|---|---|
| msa | 10478 | 2274 | 1432 | 3 | 3 | 22.85 | 25.09 |
| egyptian | 4429 | 896 | 1404 | 59 | 75 | 65.66 | 62.36 |
| gulf | 5393 | 2380 | 739 | 124 | 160 | 68.06 | 79.65 |
| iraqi | 3142 | 1568 | 348 | 26 | 37 | 74.41 | 89.08 |
| levantine | 3519 | 1479 | 519 | 38 | 60 | 63.58 | 72.65 |
| maghrebi | 4163 | 1659 | 556 | 87 | 105 | 77.62 | 87.31 |

## 11. Decoding time (batch evaluation, includes data loading)

| model | test_set | utterances | audio_hours | seconds | seconds_per_utterance | real_time_factor |
|---|---|---|---|---|---|---|
| e2_pooled | msa | 10478 | 12.654 | 1004.200 | 0.096 | 0.022 |
| e2_pooled | egyptian | 4433 | 4.096 | 660.500 | 0.149 | 0.045 |
| e2_pooled | gulf | 5408 | 3.812 | 898.200 | 0.166 | 0.065 |
| e2_pooled | iraqi | 3142 | 2.633 | 386.700 | 0.123 | 0.041 |
| e2_pooled | levantine | 3562 | 3.778 | 474.100 | 0.133 | 0.035 |
| e2_pooled | maghrebi | 4172 | 3.522 | 662.700 | 0.159 | 0.052 |
| e3_egyptian | msa | 10478 | 12.654 | 1124.100 | 0.107 | 0.025 |
| e3_egyptian | egyptian | 4433 | 4.096 | 730.700 | 0.165 | 0.050 |
| e3_egyptian | gulf | 5408 | 3.812 | 1017.600 | 0.188 | 0.074 |
| e3_egyptian | iraqi | 3142 | 2.633 | 459.200 | 0.146 | 0.048 |
| e3_egyptian | levantine | 3562 | 3.778 | 562.100 | 0.158 | 0.041 |
| e3_egyptian | maghrebi | 4172 | 3.522 | 735.800 | 0.176 | 0.058 |
