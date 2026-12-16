# Evaluation report

Runs: `e2_beam5` (/kaggle/working/runs/e2_pooled/best), `e2_beam5_lm` (/kaggle/working/runs/e2_pooled/best)

Normalisation levels: **raw** (as scored in Paper 3), **light** (Paper 2-style cleanup; our main metric), **strict** (light + alef/hamza, ta marbuta, alef maqsura folding).

## 1. WER (%) per test set and normalisation level

| model | test_set | raw | light | strict | light 95% CI | CER (light) |
|---|---|---|---|---|---|---|
| e2_beam5 | egyptian | 78.28 | 75.49 | 70.47 | 64.5-93.8 | 46.39 |
| e2_beam5 | gulf | 87.35 | 82.63 | 79.54 | 68.6-102.1 | 65.04 |
| e2_beam5 | iraqi | 95.21 | 91.01 | 88.18 | 74.2-112.5 | 57.09 |
| e2_beam5 | levantine | 69.98 | 64.01 | 62.20 | 58.9-70.7 | 41.25 |
| e2_beam5 | maghrebi | 96.14 | 92.77 | 91.92 | 78.4-111.2 | 63.50 |
| e2_beam5 | msa | 47.52 | 24.66 | 23.16 | 18.6-34.5 | 8.55 |
| e2_beam5_lm | egyptian | 77.75 | 74.96 | 69.97 | 63.8-93.1 | 46.49 |
| e2_beam5_lm | gulf | 86.18 | 81.58 | 78.52 | 67.6-100.9 | 64.81 |
| e2_beam5_lm | iraqi | 92.42 | 88.18 | 85.25 | 71.5-110.4 | 56.14 |
| e2_beam5_lm | levantine | 68.43 | 62.47 | 60.74 | 57.7-69.1 | 40.87 |
| e2_beam5_lm | maghrebi | 93.98 | 90.65 | 89.79 | 76.2-109.0 | 63.16 |
| e2_beam5_lm | msa | 46.63 | 23.48 | 22.01 | 17.4-33.3 | 8.26 |

![WER by model](figures/wer_by_model_light.png)

## 3. How much of the error is orthography?

`light_drop_pts`: WER points removed by Paper 2-style cleanup; `strict_extra_drop_pts`: further points removed by letter folding (spelling variants counted as errors under raw scoring). `orthographic_share_of_raw_errors_pct`: share of the raw WER that disappears under strict scoring; `orthographic_share_of_light_errors_pct`: share of the light WER that letter folding removes.

| model | test_set | wer_raw | wer_light | wer_strict | light_drop_pts | strict_extra_drop_pts | orthographic_share_of_raw_errors_pct | orthographic_share_of_light_errors_pct |
|---|---|---|---|---|---|---|---|---|
| e2_beam5 | msa | 47.52 | 24.66 | 23.16 | 22.86 | 1.50 | 51.27 | 6.10 |
| e2_beam5 | egyptian | 78.28 | 75.49 | 70.47 | 2.79 | 5.02 | 9.98 | 6.66 |
| e2_beam5 | gulf | 87.35 | 82.63 | 79.54 | 4.71 | 3.09 | 8.94 | 3.74 |
| e2_beam5 | iraqi | 95.21 | 91.01 | 88.18 | 4.20 | 2.82 | 7.38 | 3.10 |
| e2_beam5 | levantine | 69.98 | 64.01 | 62.20 | 5.97 | 1.81 | 11.12 | 2.82 |
| e2_beam5 | maghrebi | 96.14 | 92.77 | 91.92 | 3.36 | 0.86 | 4.39 | 0.92 |
| e2_beam5_lm | msa | 46.63 | 23.48 | 22.01 | 23.15 | 1.46 | 52.79 | 6.24 |
| e2_beam5_lm | egyptian | 77.75 | 74.96 | 69.97 | 2.79 | 5.00 | 10.01 | 6.66 |
| e2_beam5_lm | gulf | 86.18 | 81.58 | 78.52 | 4.60 | 3.06 | 8.89 | 3.75 |
| e2_beam5_lm | iraqi | 92.42 | 88.18 | 85.25 | 4.24 | 2.94 | 7.76 | 3.33 |
| e2_beam5_lm | levantine | 68.43 | 62.47 | 60.74 | 5.96 | 1.74 | 11.25 | 2.78 |
| e2_beam5_lm | maghrebi | 93.98 | 90.65 | 89.79 | 3.33 | 0.86 | 4.46 | 0.95 |

![Normalisation effect](figures/normalisation_effect.png)

## 4. Error types and hallucinations (`e2_beam5_lm`, light)

Substitutions / deletions / insertions as % of reference words:

| test_set | wer | sub_pct | del_pct | ins_pct | ref_words | n_utterances | n_empty_refs |
|---|---|---|---|---|---|---|---|
| msa | 23.48 | 16.86 | 1.66 | 4.95 | 2526 | 500 | 0 |
| egyptian | 74.96 | 43.90 | 14.52 | 16.54 | 3403 | 497 | 3 |
| gulf | 81.58 | 44.57 | 16.78 | 20.23 | 3040 | 499 | 1 |
| iraqi | 88.18 | 50.13 | 12.23 | 25.83 | 2691 | 500 | 0 |
| levantine | 62.47 | 39.78 | 13.33 | 9.37 | 2934 | 494 | 6 |
| maghrebi | 90.65 | 55.48 | 13.23 | 21.94 | 2684 | 498 | 2 |

Share of utterances (%) flagged: WER > 100%, runaway output (> 2x reference + 5 words), a 3-gram repeated 3+ times, or generation cut at the token limit:

| test_set | flag_wer_over_100 | flag_runaway | flag_repetition | flag_truncated | flag_any |
|---|---|---|---|---|---|
| msa | 0.40 | 0.20 | 0.20 | 0.20 | 0.40 |
| egyptian | 5.60 | 0.60 | 0.60 | 1.40 | 6.40 |
| gulf | 6.40 | 1.00 | 1.00 | 3.00 | 8.60 |
| iraqi | 12.40 | 0.80 | 0.80 | 1.00 | 12.60 |
| levantine | 5.80 | 0.80 | 0.20 | 0.80 | 6.80 |
| maghrebi | 9.80 | 0.80 | 0.80 | 1.80 | 10.80 |

## 5. Most frequent errors (`e2_beam5_lm`, all test sets)

Substitutions (reference -> hypothesis):

| ref | hyp | count |
|---|---|---|
| او | أو | 12 |
| انا | أنا | 10 |
| أنا | انا | 9 |
| في | فيه | 7 |
| انه | أنه | 6 |
| الى | إلى | 6 |
| اللى | اللي | 5 |
| فى | في | 5 |
| علي | على | 5 |
| أن | إن | 4 |
| ان | أن | 4 |
| الى | اللي | 4 |
| لأ | لا | 4 |
| مين | من | 4 |
| احنا | إحنا | 4 |

Deleted words:

| word | count |
|---|---|
| في | 42 |
| و | 31 |
| nbsp | 30 |
| من | 29 |
| ما | 18 |
| لا | 15 |
| أن | 14 |
| هذا | 13 |
| على | 12 |
| هي | 11 |

Inserted words:

| word | count |
|---|---|
| ال | 428 |
| يالله | 288 |
| لا | 235 |
| ل | 222 |
| ها | 112 |
| طب | 104 |
| هه | 101 |
| حكي | 67 |
| بايد | 64 |
| معاها | 63 |

## 6. WER by utterance length

![WER by length](figures/wer_by_length.png)

WER (%) and number of utterances per reference length (words):

| test_set | 1-3 | 4-7 | 8-15 | 16-30 | 31+ |
|---|---|---|---|---|---|
| egyptian | 88.09 (n=105) | 69.19 (n=239) | 84.80 (n=123) | 63.11 (n=30) | - |
| gulf | 103.91 (n=140) | 69.26 (n=227) | 89.15 (n=113) | 78.49 (n=18) | 91.43 (n=1) |
| iraqi | 132.86 (n=135) | 96.56 (n=276) | 58.41 (n=84) | 55.29 (n=5) | - |
| levantine | 80.60 (n=83) | 62.27 (n=304) | 59.41 (n=101) | 59.17 (n=6) | - |
| maghrebi | 160.85 (n=159) | 79.84 (n=256) | 68.41 (n=74) | 116.32 (n=9) | - |
| msa | 51.36 (n=127) | 21.22 (n=312) | 14.29 (n=61) | - | - |

## 7. Bias and fairness slices (`e2_beam5_lm`, light)

**gender** - Common Voice self-reported gender (MSA only; most clips unlabelled):

| test_set | gender | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | (unlabelled) | 192 | 33.06 | 18.69 | 59.46 |
| msa | female | 71 | 18.02 | 13.44 | 23.58 |
| msa | male | 233 | 17.44 | 14.63 | 20.50 |
| egyptian | (unlabelled) | 497 | 74.96 | 63.95 | 94.03 |
| gulf | (unlabelled) | 499 | 81.58 | 67.66 | 100.85 |
| iraqi | (unlabelled) | 500 | 88.18 | 71.34 | 111.07 |
| levantine | (unlabelled) | 494 | 62.47 | 57.48 | 69.24 |
| maghrebi | (unlabelled) | 498 | 90.65 | 77.47 | 109.48 |

**age** - Common Voice self-reported age band (MSA only):

| test_set | age | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | (unlabelled) | 198 | 32.29 | 18.48 | 56.23 |
| msa | twenties | 176 | 17.91 | 14.91 | 21.02 |
| msa | thirties | 90 | 15.88 | 11.13 | 21.01 |
| msa | teens | 21 | 20.73 | 11.44 | 31.25 |
| egyptian | (unlabelled) | 497 | 74.96 | 63.95 | 94.03 |
| gulf | (unlabelled) | 499 | 81.58 | 67.66 | 100.85 |
| iraqi | (unlabelled) | 500 | 88.18 | 71.34 | 111.07 |
| levantine | (unlabelled) | 494 | 62.47 | 57.48 | 69.24 |
| maghrebi | (unlabelled) | 498 | 90.65 | 77.47 | 109.48 |

**has_latin** - utterances whose reference contains Latin script (code-switching proxy):

| test_set | has_latin | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | False | 499 | 23.40 | 17.23 | 33.92 |
| egyptian | False | 478 | 74.49 | 62.52 | 88.89 |
| gulf | False | 465 | 81.60 | 66.44 | 103.28 |
| gulf | True | 34 | 81.32 | 69.75 | 92.71 |
| iraqi | False | 476 | 91.81 | 73.55 | 115.68 |
| iraqi | True | 24 | 43.28 | 32.96 | 56.08 |
| levantine | False | 492 | 62.33 | 57.38 | 68.33 |
| maghrebi | False | 462 | 91.03 | 75.92 | 114.26 |
| maghrebi | True | 36 | 84.85 | 73.12 | 97.17 |

**Dialect gap**: see the WER per variety in section 1; the gap to MSA is the dialect bias Paper 3 set out to reduce.

## 8. Are confidence scores meaningful?

![Calibration](figures/calibration.png)

Bins with fewer than 20 utterances are left out of the figure.

| bin | mean_confidence | mean_accuracy | n_utterances |
|---|---|---|---|
| (-0.001, 0.1] | 0.10 | 0.00 | 1 |
| (0.1, 0.2] | 0.15 | 0.00 | 24 |
| (0.2, 0.3] | 0.26 | 0.04 | 44 |
| (0.3, 0.4] | 0.36 | 0.04 | 120 |
| (0.4, 0.5] | 0.45 | 0.10 | 239 |
| (0.5, 0.6] | 0.55 | 0.17 | 386 |
| (0.6, 0.7] | 0.65 | 0.31 | 575 |
| (0.7, 0.8] | 0.75 | 0.43 | 631 |
| (0.8, 0.9] | 0.85 | 0.63 | 585 |
| (0.9, 1.0] | 0.94 | 0.84 | 383 |

## 9. Model x test-set matrix

![Matrix](figures/model_by_test_set.png)

## 10. Paired comparison: `e2_beam5_lm` vs `e2_beam5` (light)

`delta` = WER(second) - WER(first) on identical utterances; negative favours the second model. p-values: paired bootstrap and Wilcoxon signed-rank (Holm-corrected across test sets).

| test_set | n_utterances | wer_e2_beam5 | wer_e2_beam5_lm | delta | delta_ci_low | delta_ci_high | bootstrap_p | wilcoxon_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|---|
| msa | 500 | 24.66 | 23.48 | -1.188 | -1.955 | -0.4283 | < 0.002 | 0.00268 | 0.00805 |
| egyptian | 497 | 75.49 | 74.96 | -0.5289 | -1.383 | 0.3186 | 0.254 | 0.167 | 0.167 |
| gulf | 499 | 82.63 | 81.58 | -1.053 | -1.924 | -0.1317 | 0.02 | 0.0296 | 0.0592 |
| iraqi | 500 | 91.01 | 88.18 | -2.824 | -4.082 | -1.737 | < 0.002 | < 0.001 | < 0.001 |
| levantine | 494 | 64.01 | 62.47 | -1.534 | -2.435 | -0.571 | 0.006 | 0.00182 | 0.00728 |
| maghrebi | 498 | 92.77 | 90.65 | -2.124 | -3.098 | -1.096 | < 0.002 | < 0.001 | < 0.001 |

The bootstrap tests corpus WER, which a few long looping outputs can dominate; Wilcoxon tests which model has fewer errors utterance by utterance. `fewer_errors_*`: utterances where that model has fewer errors (the rest are ties). `loops_*`: outputs with a gzip compression ratio above 2.4. `wer_no_loops_*`: WER without the utterances where either model loops.

| test_set | n_utterances | fewer_errors_e2_beam5 | fewer_errors_e2_beam5_lm | loops_e2_beam5 | loops_e2_beam5_lm | wer_no_loops_e2_beam5 | wer_no_loops_e2_beam5_lm |
|---|---|---|---|---|---|---|---|
| msa | 500 | 18 | 41 | 1 | 1 | 20.20 | 19.01 |
| egyptian | 497 | 42 | 59 | 7 | 7 | 64.04 | 63.51 |
| gulf | 499 | 37 | 65 | 14 | 14 | 68.59 | 67.51 |
| iraqi | 500 | 34 | 81 | 5 | 5 | 73.33 | 70.48 |
| levantine | 494 | 36 | 74 | 4 | 4 | 61.49 | 59.95 |
| maghrebi | 498 | 33 | 77 | 9 | 9 | 77.75 | 75.58 |

## 11. Decoding time (batch evaluation, includes data loading)

| model | test_set | utterances | audio_hours | seconds | seconds_per_utterance | real_time_factor | loop_fallbacks |
|---|---|---|---|---|---|---|---|
| e2_beam5 | msa | 500 | 0.601 | 161.300 | 0.323 | 0.075 | 1 |
| e2_beam5 | egyptian | 500 | 0.458 | 419.800 | 0.840 | 0.255 | 26 |
| e2_beam5 | gulf | 500 | 0.353 | 579.500 | 1.159 | 0.456 | 45 |
| e2_beam5 | iraqi | 500 | 0.398 | 388.700 | 0.777 | 0.272 | 20 |
| e2_beam5 | levantine | 500 | 0.531 | 354.000 | 0.708 | 0.185 | 15 |
| e2_beam5 | maghrebi | 500 | 0.428 | 487.600 | 0.975 | 0.316 | 30 |
| e2_beam5_lm | msa | 500 | 0.601 | 161.500 | 0.323 | 0.075 | 1 |
| e2_beam5_lm | egyptian | 500 | 0.458 | 419.500 | 0.839 | 0.254 | 26 |
| e2_beam5_lm | gulf | 500 | 0.353 | 579.700 | 1.159 | 0.456 | 45 |
| e2_beam5_lm | iraqi | 500 | 0.398 | 389.300 | 0.779 | 0.272 | 20 |
| e2_beam5_lm | levantine | 500 | 0.531 | 353.500 | 0.707 | 0.185 | 15 |
| e2_beam5_lm | maghrebi | 500 | 0.428 | 487.400 | 0.975 | 0.316 | 30 |
