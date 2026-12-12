# Evaluation report

Runs: `zeroshot_small` (openai/whisper-small), `paper_msa` (otozz/whisper-small-ar_tsize_1.0)

Normalisation levels: **raw** (as scored in Paper 3), **light** (Paper 2-style cleanup; our main metric), **strict** (light + alef/hamza, ta marbuta, alef maqsura folding).

## 1. WER (%) per test set and normalisation level

| model | test_set | raw | light | strict | light 95% CI | CER (light) |
|---|---|---|---|---|---|---|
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

![Normalisation effect](figures/normalisation_effect.png)

## 4. Error types and hallucinations (`paper_msa`, light)

Substitutions / deletions / insertions as % of reference words:

| test_set | wer | sub_pct | del_pct | ins_pct | ref_words | n_utterances | n_empty_refs |
|---|---|---|---|---|---|---|---|
| msa | 23.23 | 20.56 | 1.57 | 1.11 | 53265 | 10478 | 0 |

Share of utterances (%) flagged: WER > 100%, runaway output (> 2x reference + 5 words), a 3-gram repeated 3+ times, or generation cut at the token limit:

| test_set | flag_wer_over_100 | flag_runaway | flag_repetition | flag_truncated | flag_any |
|---|---|---|---|---|---|
| msa | 0.32 | 0.00 | 0.02 | 0.04 | 0.34 |

## 5. Most frequent errors (`paper_msa`, all test sets)

Substitutions (reference -> hypothesis):

| ref | hyp | count |
|---|---|---|
| ان | أن | 18 |
| ليلة | ليلى | 13 |
| الى | إلى | 12 |
| انا | أنا | 11 |
| أن | عن | 10 |
| أبا | أبى | 10 |
| يا | يبن | 9 |
| أنت | أن | 7 |
| بعض | بعد | 7 |
| على | عن | 7 |
| ألا | لا | 7 |
| كانت | كان | 6 |
| و | وأخيرا | 6 |
| شئ | شيء | 6 |
| أن | إن | 6 |

Deleted words:

| word | count |
|---|---|
| من | 32 |
| ما | 19 |
| في | 14 |
| لا | 10 |
| لي | 9 |
| ابن | 8 |
| هو | 8 |
| يا | 8 |
| أن | 6 |
| بي | 5 |

Inserted words:

| word | count |
|---|---|
| و | 41 |
| ما | 35 |
| من | 23 |
| في | 23 |
| لا | 22 |
| أن | 17 |
| إن | 16 |
| المرضية | 13 |
| يا | 12 |
| أو | 9 |

## 6. WER by utterance length

![WER by length](figures/wer_by_length.png)

WER (%) and number of utterances per reference length (words):

| test_set | 1-3 | 4-7 | 8-15 | 16-30 |
|---|---|---|---|---|
| msa | 23.59 (n=2549) | 23.92 (n=6544) | 21.34 (n=1381) | 45.45 (n=4) |

## 7. Bias and fairness slices (`paper_msa`, light)

**gender** - Common Voice self-reported gender (MSA only; most clips unlabelled):

| test_set | gender | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | female | 1646 | 19.77 | 18.75 | 20.85 |
| msa | male | 4593 | 23.00 | 22.30 | 23.76 |
| msa | (unlabelled) | 4199 | 24.85 | 24.09 | 25.67 |
| msa | other | 40 | 33.99 | 25.87 | 43.52 |

**age** - Common Voice self-reported age band (MSA only):

| test_set | age | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | thirties | 1622 | 21.58 | 20.34 | 22.87 |
| msa | twenties | 3719 | 22.34 | 21.59 | 23.11 |
| msa | (unlabelled) | 4286 | 24.48 | 23.74 | 25.23 |
| msa | fourties | 318 | 19.76 | 17.60 | 22.24 |
| msa | teens | 443 | 26.60 | 24.16 | 28.89 |
| msa | sixties | 61 | 33.56 | 26.87 | 40.37 |
| msa | fifties | 25 | 18.87 | 11.31 | 27.60 |

**has_latin** - utterances whose reference contains Latin script (code-switching proxy):

| test_set | has_latin | n_utterances | wer | wer_ci_low | wer_ci_high |
|---|---|---|---|---|---|
| msa | False | 10462 | 23.15 | 22.68 | 23.63 |

**Dialect gap**: see the WER per variety in section 1; the gap to MSA is the dialect bias Paper 3 set out to reduce.

## 8. Are confidence scores meaningful?

![Calibration](figures/calibration.png)

Bins with fewer than 20 utterances are left out of the figure.

| bin | mean_confidence | mean_accuracy | n_utterances |
|---|---|---|---|
| (0.3, 0.4] | 0.37 | 0.33 | 1 |
| (0.4, 0.5] | 0.48 | 0.21 | 8 |
| (0.5, 0.6] | 0.57 | 0.16 | 49 |
| (0.6, 0.7] | 0.66 | 0.36 | 255 |
| (0.7, 0.8] | 0.76 | 0.54 | 1187 |
| (0.8, 0.9] | 0.86 | 0.73 | 4060 |
| (0.9, 1.0] | 0.94 | 0.88 | 4918 |

## 9. Model x test-set matrix

![Matrix](figures/model_by_test_set.png)

## 10. Paired comparison: `paper_msa` vs `zeroshot_small` (light)

`delta` = WER(second) - WER(first) on identical utterances; negative favours the second model. p-values: paired bootstrap and Wilcoxon signed-rank (Holm-corrected across test sets).

| test_set | n_utterances | wer_zeroshot_small | wer_paper_msa | delta | delta_ci_low | delta_ci_high | bootstrap_p | wilcoxon_p | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|---|
| msa | 10478 | 42.91 | 23.23 | -19.67 | -20.94 | -18.64 | < 0.002 | < 0.001 | < 0.001 |

## 11. Decoding time (batch evaluation, includes data loading)

| model | test_set | utterances | audio_hours | seconds | seconds_per_utterance | real_time_factor |
|---|---|---|---|---|---|---|
| zeroshot_small | msa | 10478 | 12.654 | 5646.000 | 0.539 | 0.124 |
| paper_msa | msa | 10478 | 12.654 | 6206.800 | 0.592 | 0.136 |
