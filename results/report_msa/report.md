# Evaluation report

Runs: `zeroshot_small` (openai/whisper-small), `paper_msa` (otozz/whisper-small-ar_tsize_1.0), `e1_msa` (/kaggle/working/runs/e1_msa/best)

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
| paper_msa | msa | 45.84 | 23.23 | 22.07 | 22.7-23.7 | 7.17 |
| zeroshot_small | msa | 61.92 | 42.91 | 41.52 | 41.7-44.2 | 17.08 |

![WER by model](figures/wer_by_model_light.png)

## 2. Reproduction of the paper's numbers (raw scoring)

Paper MSA values for `tsize_1.0` are means over three random 80% subsets; ours use the full test set, so differences of a few tenths are expected.

| model | test_set | paper_wer | our_wer_raw | paper_cer | our_cer_raw |
|---|---|---|---|---|---|
| zeroshot_small | msa | 61.83 | 61.92 | 26.63 | 26.76 |
| paper_msa | msa | 45.93 | 45.84 | 20.11 | 19.79 |

## 3. How much of the error is orthography?

`light_drop_pts`: WER points removed by Paper 2-style cleanup; `strict_extra_drop_pts`: further points removed by letter folding (spelling variants counted as errors under raw scoring). `orthographic_share_of_raw_errors_pct`: share of the raw WER that disappears under strict scoring; `orthographic_share_of_light_errors_pct`: share of the light WER that letter folding removes.

| model | test_set | wer_raw | wer_light | wer_strict | light_drop_pts | strict_extra_drop_pts | orthographic_share_of_raw_errors_pct | orthographic_share_of_light_errors_pct |
|---|---|---|---|---|---|---|---|---|
| zeroshot_small | msa | 61.92 | 42.91 | 41.52 | 19.02 | 1.39 | 32.96 | 3.24 |
| paper_msa | msa | 45.84 | 23.23 | 22.07 | 22.60 | 1.17 | 51.86 | 5.02 |
| e1_msa | msa | 46.30 | 22.39 | 21.26 | 23.91 | 1.13 | 54.07 | 5.03 |
| e1_msa | egyptian | 85.05 | 82.87 | 79.56 | 2.18 | 3.31 | 6.46 | 3.99 |
| e1_msa | gulf | 91.70 | 88.70 | 86.95 | 3.00 | 1.74 | 5.17 | 1.96 |
| e1_msa | iraqi | 94.16 | 91.13 | 88.45 | 3.02 | 2.69 | 6.06 | 2.95 |
| e1_msa | levantine | 82.05 | 77.37 | 76.25 | 4.69 | 1.12 | 7.08 | 1.45 |
| e1_msa | maghrebi | 95.29 | 91.91 | 91.16 | 3.37 | 0.76 | 4.34 | 0.82 |

![Normalisation effect](figures/normalisation_effect.png)

## 4. Error types and hallucinations (`e1_msa`, light)

Substitutions / deletions / insertions as % of reference words:

| test_set | wer | sub_pct | del_pct | ins_pct | ref_words | n_utterances | n_empty_refs |
|---|---|---|---|---|---|---|---|
| msa | 22.39 | 19.81 | 1.43 | 1.15 | 53265 | 10478 | 0 |
| egyptian | 82.87 | 58.76 | 16.27 | 7.84 | 30525 | 4429 | 4 |
| gulf | 88.70 | 57.72 | 18.74 | 12.24 | 32317 | 5393 | 15 |
| iraqi | 91.13 | 66.39 | 11.25 | 13.49 | 17491 | 3142 | 0 |
| levantine | 77.37 | 50.58 | 14.66 | 12.12 | 21385 | 3519 | 43 |
| maghrebi | 91.91 | 63.91 | 17.12 | 10.88 | 23227 | 4163 | 9 |

Share of utterances (%) flagged: WER > 100%, runaway output (> 2x reference + 5 words), a 3-gram repeated 3+ times, or generation cut at the token limit:

| test_set | flag_wer_over_100 | flag_runaway | flag_repetition | flag_truncated | flag_any |
|---|---|---|---|---|---|
| msa | 0.36 | 0.00 | 0.00 | 0.00 | 0.36 |
| egyptian | 8.98 | 0.25 | 0.34 | 0.29 | 9.16 |
| gulf | 9.60 | 0.57 | 0.52 | 0.63 | 9.87 |
| iraqi | 21.32 | 0.32 | 0.22 | 0.16 | 21.42 |
| levantine | 9.63 | 1.01 | 0.34 | 0.28 | 10.50 |
| maghrebi | 13.78 | 0.29 | 0.36 | 0.46 | 14.07 |

## 5. Most frequent errors (`e1_msa`, all test sets)

Substitutions (reference -> hypothesis):

| ref | hyp | count |
|---|---|---|
| انا | أنا | 100 |
| او | أو | 85 |
| ان | أن | 68 |
| الى | إلى | 59 |
| فى | في | 57 |
| علي | على | 50 |
| فيه | في | 45 |
| شي | شيء | 43 |
| ما | من | 40 |
| ان | إن | 37 |
| هذه | هذا | 34 |
| أنه | أن | 28 |
| اي | أي | 28 |
| اول | أول | 28 |
| في | من | 28 |

Deleted words:

| word | count |
|---|---|
| و | 394 |
| في | 364 |
| من | 231 |
| nbsp | 169 |
| ما | 162 |
| يا | 143 |
| الله | 134 |
| على | 127 |
| أن | 114 |
| لا | 110 |

Inserted words:

| word | count |
|---|---|
| لا | 1549 |
| أن | 499 |
| أنا | 388 |
| من | 293 |
| هي | 267 |
| يا | 257 |
| نحن | 230 |
| ما | 227 |
| في | 193 |
| و | 152 |

## 6. WER by utterance length

![WER by length](figures/wer_by_length.png)

WER (%) and number of utterances per reference length (words):

| test_set | 1-3 | 4-7 | 8-15 | 16-30 | 31+ |
|---|---|---|---|---|---|
| egyptian | 106.99 (n=971) | 85.28 (n=2034) | 78.74 (n=1182) | 76.31 (n=218) | 82.12 (n=24) |
| gulf | 115.44 (n=1476) | 87.67 (n=2461) | 83.99 (n=1326) | 83.23 (n=127) | 90.91 (n=3) |
| iraqi | 116.26 (n=739) | 93.75 (n=1814) | 79.03 (n=554) | 80.99 (n=34) | 100.00 (n=1) |
| levantine | 93.33 (n=556) | 75.03 (n=2155) | 78.91 (n=760) | 72.16 (n=45) | 72.66 (n=3) |
| maghrebi | 103.69 (n=1168) | 94.97 (n=2113) | 82.29 (n=813) | 96.51 (n=65) | 120.69 (n=4) |
| msa | 23.10 (n=2549) | 23.40 (n=6544) | 19.53 (n=1381) | 46.97 (n=4) | - |

## 7. Bias and fairness slices (`e1_msa`, light)

**gender** - Common Voice self-reported gender (MSA only; most clips unlabelled):

| test_set | gender | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | female | 1646 | 18.32 | 17.13 | 19.33 |
| msa | male | 4593 | 22.48 | 21.72 | 23.22 |
| msa | (unlabelled) | 4199 | 23.92 | 23.14 | 24.72 |
| msa | other | 40 | 31.53 | 22.94 | 40.33 |
| egyptian | (unlabelled) | 4429 | 82.87 | 81.10 | 85.37 |
| gulf | (unlabelled) | 5393 | 88.70 | 85.82 | 91.96 |
| iraqi | (unlabelled) | 3142 | 91.13 | 89.35 | 93.12 |
| levantine | (unlabelled) | 3519 | 77.37 | 74.82 | 80.79 |
| maghrebi | (unlabelled) | 4163 | 91.91 | 89.28 | 95.62 |

**age** - Common Voice self-reported age band (MSA only):

| test_set | age | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | thirties | 1622 | 21.27 | 20.03 | 22.44 |
| msa | twenties | 3719 | 21.50 | 20.70 | 22.32 |
| msa | (unlabelled) | 4286 | 23.50 | 22.79 | 24.21 |
| msa | fourties | 318 | 18.90 | 16.68 | 21.27 |
| msa | teens | 443 | 25.05 | 22.37 | 27.71 |
| msa | sixties | 61 | 33.56 | 27.44 | 40.67 |
| msa | fifties | 25 | 18.24 | 10.09 | 28.67 |
| egyptian | (unlabelled) | 4429 | 82.87 | 81.10 | 85.37 |
| gulf | (unlabelled) | 5393 | 88.70 | 85.82 | 91.96 |
| iraqi | (unlabelled) | 3142 | 91.13 | 89.35 | 93.12 |
| levantine | (unlabelled) | 3519 | 77.37 | 74.82 | 80.79 |
| maghrebi | (unlabelled) | 4163 | 91.91 | 89.28 | 95.62 |

**has_latin** - utterances whose reference contains Latin script (code-switching proxy):

| test_set | has_latin | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | False | 10462 | 22.30 | 21.82 | 22.76 |
| egyptian | False | 4302 | 82.38 | 80.38 | 84.98 |
| egyptian | True | 127 | 94.31 | 85.88 | 108.61 |
| gulf | False | 5065 | 87.84 | 84.83 | 91.26 |
| gulf | True | 328 | 99.49 | 93.00 | 108.71 |
| iraqi | False | 3005 | 91.69 | 89.94 | 93.80 |
| iraqi | True | 137 | 82.58 | 78.32 | 87.53 |
| levantine | False | 3473 | 77.17 | 74.57 | 80.05 |
| levantine | True | 46 | 86.64 | 79.41 | 93.10 |
| maghrebi | False | 3795 | 91.18 | 87.88 | 95.06 |
| maghrebi | True | 368 | 100.27 | 95.06 | 107.76 |

**Dialect gap**: see the WER per variety in section 1; the gap to MSA is the dialect bias Paper 3 set out to reduce.

## 8. Are confidence scores meaningful?

![Calibration](figures/calibration.png)

Bins with fewer than 20 utterances are left out of the figure.

| bin | mean_confidence | mean_accuracy | n_utterances |
|---|---|---|---|
| (0.1, 0.2] | 0.18 | 0.00 | 42 |
| (0.2, 0.3] | 0.24 | 0.01 | 418 |
| (0.3, 0.4] | 0.36 | 0.01 | 683 |
| (0.4, 0.5] | 0.46 | 0.03 | 1609 |
| (0.5, 0.6] | 0.56 | 0.06 | 3117 |
| (0.6, 0.7] | 0.65 | 0.13 | 4835 |
| (0.7, 0.8] | 0.75 | 0.25 | 6039 |
| (0.8, 0.9] | 0.85 | 0.50 | 6768 |
| (0.9, 1.0] | 0.95 | 0.83 | 7613 |

## 9. Model x test-set matrix

![Matrix](figures/model_by_test_set.png)

## 10. Paired comparison: `e1_msa` vs `paper_msa` (light)

`delta` = WER(second) - WER(first) on identical utterances; negative favours the second model. p-values: paired bootstrap and Wilcoxon signed-rank (Holm-corrected across test sets).

| test_set | n_utterances | wer_paper_msa | wer_e1_msa | delta | delta_ci_low | delta_ci_high | bootstrap_p | wilcoxon_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|---|
| msa | 10478 | 23.23 | 22.39 | -0.8448 | -1.187 | -0.5171 | < 0.002 | < 0.001 | < 0.001 |

The bootstrap tests corpus WER, which a few long looping outputs can dominate; Wilcoxon tests which model has fewer errors utterance by utterance. `fewer_errors_*`: utterances where that model has fewer errors (the rest are ties). `loops_*`: outputs with a gzip compression ratio above 2.4. `wer_no_loops_*`: WER without the utterances where either model loops.

| test_set | n_utterances | fewer_errors_paper_msa | fewer_errors_e1_msa | loops_paper_msa | loops_e1_msa | wer_no_loops_paper_msa | wer_no_loops_e1_msa |
|---|---|---|---|---|---|---|---|
| msa | 10478 | 1803 | 2068 | 4 | 0 | 23.17 | 22.36 |

## 11. Decoding time (batch evaluation, includes data loading)

| model | test_set | utterances | audio_hours | seconds | seconds_per_utterance | real_time_factor |
|---|---|---|---|---|---|---|
| zeroshot_small | msa | 10478 | 12.654 | 5646.000 | 0.539 | 0.124 |
| paper_msa | msa | 10478 | 12.654 | 6206.800 | 0.592 | 0.136 |
| e1_msa | msa | 10478 | 12.654 | 992.800 | 0.095 | 0.022 |
| e1_msa | egyptian | 4433 | 4.096 | 548.700 | 0.124 | 0.037 |
| e1_msa | gulf | 5408 | 3.812 | 667.800 | 0.123 | 0.049 |
| e1_msa | iraqi | 3142 | 2.633 | 340.700 | 0.108 | 0.036 |
| e1_msa | levantine | 3562 | 3.778 | 399.100 | 0.112 | 0.029 |
| e1_msa | maghrebi | 4172 | 3.522 | 496.400 | 0.119 | 0.039 |
