# PaperLens V6: answer-aware evidence attribution

V5 is the frozen official test benchmark, with 55.67 Answer F1 and 25.11 Evidence F1. V6 investigates the precision of citations independently from generation. Its goal is not to raise Answer F1 in this experiment: all five arms have identical answers. Future reader/refusal refinement is a separate experiment.

## Protocol

Use official QASPER v0.3 train and validation only, from the checksummed train/dev archive. Do not download the official test archive or attach its predictions. Validate 888 train and 281 dev paper IDs, and no train/dev overlap. Use deterministic paper-hash alternating allocation to create calibration (141 papers) and confirmation (140 papers), fixed before inference. Prior PaperLens model training used official train. Treat confirmation as V6 internal held-out validation, not a replacement for a genuinely unopened external evaluation.

Train the pinned `cross-encoder/ms-marco-MiniLM-L-6-v2` on official train for three epochs, max length 512, LR 2e-5, batch 16 per GPU, FP16. Use gold answer and text evidence supervision, avoid false negatives annotated by other references, collect up to four lexical and four random negatives per reference, and mask the candidate answer in 25% of training pairs. Train/validation answer distribution differs (gold versus generated), a limitation. MiniLM is small intentionally: the 4B reader and 4B reranker remain unchanged and the new selector can be cheap enough for deployment.

Run frozen V5 adaptive retrieval/reader on all 1,005 dev questions. Every citation arm selects a subset of the actual answer-producing context; unanswerable/empty answers output no citation. Compare all-context, top-three context, lexical top-three, learned question-only, learned answer-aware. The last two share model weights; question-only masking is an ablation, not a separately trained baseline. Independently choose top-k or logit-margin policies on the calibration subset using full-reference evidence F1, tie-breaking on lower citation count and fixed policy order. Freeze the policies before confirmation scoring. Report all comparison arms with paper-clustered intervals, including answer-aware versus all-context and answer-aware versus masked.

The reference and metric implementation is equivalent to the V5 evaluator on local toy cases (25 answer comparisons and 25 evidence comparisons); official archive is not needed to score dev. Figures/tables are not retrieved and exact string evidence scoring matches the original paragraph convention. Do not present development confirmation results as official test results.

## Run in Kaggle

Import `PaperLens_Scientific_Evidence_V6.ipynb` and attach the original private V5 inputs, unchanged. T4 x2, Internet On. No V5 results or checkpoint required. The notebook embeds both frozen V5 and V6 code. Run sections 1–8; section 9 preserves progress. The model is untested on real Kaggle GPU in packaging. Test syntax and four local unit tests were verified. The V5 input mount and successful runtime pins are reused.

Resume files:
- `selector_training.pt`: completed epochs, weights and optimizer state. Restore with same GPU count and plan.
- `scientific_evidence_v6_selector.zip`: final deployable model/tokenizer and training metadata.
- `scientific_evidence_v6_dev_resume.zip`: validated development retrieval/reader records, save every five minutes.
- `scientific_evidence_v6_results.zip`: confirmation report, predictions, locked policy and split audit.

Do not commit model weights, raw question data, private input archives or raw predictions to Git. Commit notebook, source, tests and this document. Add aggregate metrics after validation.

## Local tests
After installing V5 code in the same repo:

```powershell
python -m unittest discover -s tests -p test_scientific_evidence_v6.py -v
```

Targets are hypotheses: improve Evidence F1 and reduce citations without changing answers; only introduce reader improvements after completing this isolated experiment.
