# V7.2: Cross-fitted scientific answer candidate verification

## Motivation
V7.1 did not improve Answer F1. On the same 509 calibration questions, baseline Answer F1 remains 43.75. The unconstrained retrospective best-of-three (adaptive, focused top 3, focused top 5) reaches 52.68 using gold reference scores; it is an oracle, not a deployable result.

## Frozen experiment
- Inputs: original private V5 input bundle, complete V7 resume, original V6 selector, complete V7.1 resume.
- Verify source, selector, plan, cached reader and retrieval lineage and fingerprints of the completed V7.1 candidate answers and F1 targets.
- No Qwen download, new answer generation, Qwen fine-tuning, reranking of the corpus, or official test/confirmation evaluation.
- Shared verification pool: union of initial MMR and final adaptive context. V6 cross-encoder sees question plus candidate answer and each passage. Also score masked question-only version. Exact duplicate candidate strings share logits. Abstentions and empty answers have masked support features, not invented entailment scores.
- Structural/answer-agreement features, lexical evidence overlap features, and V6 learned relevance features. These are support proxies, not factual entailment.
- Learn pairwise regression of candidate reference F1 differences with training-only standardization, ridge penalty 10. 5 deterministic paper-disjoint folds, seed 42. Same folds for controls. Label access only after feature inference is complete; held-out paper labels are never passed to its selecting model. No hyperparameter search.
- Preserve original baseline unless eligible alternate exceeds the predicted relative F1 by >0.03. Empty/token-capped alternates excluded; Unanswerable allowed. Primary: OOF full feature ranker vs adaptive baseline. Secondary: structural, lexical and full ablations, agreement heuristic and fixed reader arms.
- Oracle unrestricted retrospective best-of-three, diagnostic only. Bootstrap fixed OOF predictions by paper (uncertainty does not include retraining or model selection). Report answer F1, answerability, abstention errors, exact match, candidate choice counts and 95% paired intervals.
- Full calibration fits exported as **unconfirmed** rankers, not evaluated in-sample or automatically deployed.

## Reproduction
Use matching original T4 environment (Python 3.13.16, torch 2.11.0+cu130 and original pinned dependencies). Notebook includes byte-identical V5, V6, V7, V7.1 scripts and the new V7.2 code. Stage original inputs before GPU verification. If a checkpoint is partial, recover the complete original archive instead of regenerating history. The user can restore the new V7.2 features checkpoint using the same four inputs and matching code and runtime. GPU verification is local MiniLM inference; cross-fitting runs on CPU. No model download beyond installed packages and QASPER train/dev source if not mounted.

## Decision rule
Retain the existing baseline until development results justify freezing a candidate verification policy, then evaluate exactly one frozen protocol on the separate V6 confirmation partition. Official benchmark and its test results stay unchanged. An improvement in development is not an independent scientific claim. Candidate generation would have additional cost in deployment; cached verification experiment does not establish live service latency.
