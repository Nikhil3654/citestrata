# V7: reader and evidence diagnostic results

**Scope:** 509 calibration questions / 141 papers. Not the 496 V6 confirmation questions or the official QASPER test. V5/V6 remain frozen.

| Comparison | Answer F1 | Paired change (pp, 95% paper bootstrap interval) |
|---|---:|---:|
| Full calibration original adaptive | 43.75 | — |
| Full calibration synthesis | 40.93 | -2.82 [-4.51, -1.29] |
| Matched 409-question baseline | 45.33 | — |
| Matched gold evidence, original prompt | 59.55 | +14.22 [+10.90, +17.70] |
| Matched gold evidence, synthesis | 59.49 | — |

Synthesis increased false abstentions from 81 to 124 on full calibration. Keep the original instruction. The gold comparison is label-informed and not a deployable result; it is not an absolute ceiling. On the matched oracle cohort, 332/409 questions already had a complete selected gold reference in the baseline context, and 96 of those scored zero F1. Gold evidence recovered a positive answer score for 71 baseline zero-F1 questions and 38 false-abstention cases. The oracle still failed on some answerable cases. Abstractive F1 on the matched 47-question category increased from 14.53 to 25.49.

**Decision:** Test before-generation question-only selection using the existing V6 selector on the initial MMR context. Compare against the exact V7 baseline, MMR-only, and ordinary top-three context. Retain V5 weights and original instruction. Do not tune against confirmation or official test. No claim that focused evidence will necessarily improve the scores.

Artifacts: aggregate summary, protocol, split audit, comparison CSV, source and archive fingerprints. The raw results, resume ZIP and selector weights should remain private.
