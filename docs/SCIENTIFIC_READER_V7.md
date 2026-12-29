# PaperLens V7: reader reasoning diagnostic

V6's answer-aware selector is frozen. V7 does not train a new reader yet. It tests whether retrieval evidence or reader behavior is the larger source of error, and whether one fixed synthesis instruction helps. Scope is the original V6 calibration partition only (141 papers, 509 questions); the V6 confirmation and official QASPER test partitions are not used. This is a development diagnostic, not an independent test.

## Fixed arms

- `adaptive_base`: unchanged V5 adaptive answer as cached in V6.
- `retrieved_synthesis`: exactly the baseline's final reader context and question, with a fixed added instruction to synthesize complementary facts silently and output only the answer.
- `oracle_original`: one complete text-only annotated evidence set and original prompt.
- `oracle_synthesis`: the exact same gold text evidence and synthesis instruction.

Oracle eligibility requires a complete answerable annotation with nonempty text evidence and no float markers, exactly alignable after whitespace normalization. Select shortest such evidence set by paragraph count, then paper order, without reference answer content. Reject contexts that cannot fit in 4,096 original tokens / 24 paragraphs; the added instruction fits within 4,352 tokens. Report excluded counts. Gold reference answer/type are never fed into a reader prompt. The annotations inform oracle contexts only. Oracle performance is diagnostic, not a guarantee of an upper bound.

The synthesis-only arm and baseline use all 509 questions; the four-way comparison uses identical eligible question IDs. Use max token F1 over references, exact match, fixed reference-type groups (mixed reported separately), abstention errors on determinate references and paper-clustered bootstrap intervals with 4,000 draws. Report gold evidence coverage and failures on complete coverage. The gold/reference textual alignment excludes figures and tables; this creates a selected matched subset. Do not compare this subset's F1 directly with V5's test score or V6 confirmation answer F1.

## Resume and setup

Notebook embeds frozen V5 and V6 source with source-hash checks and the V7 implementation. Attach original V5 private inputs and the completed V6 dev resume archive, using T4 x2 and same runtime. The parent V6 plan hash is the one contained in the completed results. Only calibration retrieval and reader members are parsed and migrated into a separately hashed V7 plan; each reused record links to the original digest. The parent cache runtime must match to prevent model/runtime drift. Incomplete caches can fill missing calibration questions; if unavailable, explicitly disable reuse and regenerate only 509. V7 resume ZIP includes all three per-question stages with checksums; model downloads may be repeated on restart.

Run sections 1–8, saving the V7 resume during or after stages. 9 is the manual save cell. Output `scientific_reader_v7_results.zip` and `scientific_reader_v7_resume.zip`. New GPU inference has not been executed during packaging; unit tests cover oracle selection, non-leakage, abstention, parent cache filtering and checkpoint recovery. Keep raw predictions/weights private; commit code, tests, notebook and aggregate report later.

## Decision after results

If oracle evidence gives a large paired gain, target retrieval/context completeness. If oracle remains poor, target reader supervision/abstractive reasoning. If the synthesis instruction improves retrieved-context answers without more incorrect non-abstentions, investigate a training/decoding intervention on development data. Never choose a deployable strategy based on gold-evidence scores alone. Reserve new independent evaluation after finalizing model and policy.

```powershell
python -m unittest discover -s tests -p test_scientific_reader_v7.py -v
```
