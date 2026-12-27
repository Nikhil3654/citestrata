# Scientific evidence V3

This phase isolates context selection for the existing Qwen3-4B epoch-1 scientific reader. It uses the 253-question, 88-paper internal development partition of QASPER, cached dense top-80 Qwen3-Reranker-4B scores, and the original sentence/paragraph metadata. No new model training or reranking is performed.

## Experimental design

- Original: regenerate the exact frozen benchmark prompt (historical 36.71% Answer F1).
- Unique top 5/10: up to 5/10 distinct full paragraphs, 4,608 total prompt token maximum.
- Rank-only, adjacent expansion, section-prior, lexical MMR, and combined hierarchical policies: identical 2,048 total prompt token ceiling, up to 10 complete paragraphs; actual token use may differ.
- Adaptive hierarchy: 1,536 or 3,072 total prompt tokens, via a predeclared question-only heuristic.
- Expansion is restricted to the requested paper, and neighboring paragraphs must be in the same section. Such neighbors may come from outside dense top-80; this is measured rather than assigning invented reranker logits.
- The combined method gives a rank-normalized relevance score with a section prior and adjacency proxy, uses lexical MMR, and groups selected paragraphs by section and paper order.
- New contexts contain whole paragraphs only. Original historical text is unchanged; whitespace-equivalent complete source paragraphs are mapped for scoring, but partial historical passages are not counted as reference paragraphs.
- All selection policies are fixed before new generation. References are used only by validation/scoring code.

Use deterministic greedy non-thinking decoding, NF4 float16, 256 new-token maximum and the previously selected rank-16 LoRA adapter. Generate each distinct question/prompt once and reuse identical predictions across configurations. Compare with the **fresh** original-context result. Report answer F1, exact match, answerability, false/missed abstention, full and text-only evidence F1, recall/hit, actual prompt tokens, and generation cost. Paired 95% percentile intervals use 4,000 resamples by paper; exploratory intervals are not multiplicity-adjusted. The prior 198-question gold-text results are a historical diagnostic, not a deployable result. All metrics are percentages unless noted.

## Run

Use `notebooks/PaperLens_Scientific_Evidence_V3.ipynb` in Kaggle (GPU T4 x2, Internet on). Attach the one private consolidated inputs ZIP from the project handoff. It contains actual benchmark/annotation contents and model adapter weights; **do not commit it or the execution results**. Input verification occurs before model downloads. If Kaggle expands the ZIP, direct flat files or wrapper folders are supported. File hashes prevent accidentally using an older dataset. The adapter is stored as two flat files, not a nested zip.

Alternatively run from the repository with the notebook's compatible reader dependencies already installed:

```bash
python scripts/benchmark_scientific_evidence_v3.py --action preflight --bundle /path/to/PaperLens_Evidence_V3_Inputs.zip --data /tmp/evidence-v3-data --out /tmp/evidence-v3-run
python scripts/benchmark_scientific_evidence_v3.py --action prepare --data /tmp/evidence-v3-data --out /tmp/evidence-v3-run
python scripts/benchmark_scientific_evidence_v3.py --action run --data /tmp/evidence-v3-data --out /tmp/evidence-v3-run --gpus 2
```

For local regression tests (no input ZIP or CUDA needed):

```bash
python -m unittest discover -s tests -p test_scientific_evidence_v3.py -v
```

## Result preservation

Return `scientific_evidence_v3_results.zip` for analysis. It contains per-question answers, paragraph IDs/text via contexts, scores, comparisons and the run plan. Keep private. The separately exported resume archive can restart an interrupted run with exactly matching script, inputs, dependency versions, GPU count and configuration. Each completed unique generation is saved atomically. Kernel loss may still delete unsaved outputs; save/download Kaggle artifacts during and after execution.

## Promotion rule

Compare all policies with the fresh original context and the fixed-budget rank-only control. Evaluate both Answer F1 and false/missed abstentions, evidence coverage, and actual token/latency trade-offs. Investigate any fresh baseline drift above 1 pp before promotion. Do not select a winner solely on retrieval F1. Candidate policies and all new scores are exploratory internal development results, not published benchmark claims. Freeze the chosen architecture before official held-out evaluation.

## Validation status of this handoff

The supplied input archive was built from the exact available project artifacts. The original scorer reproduced all five historical reader configurations; input integrity/provenance verification passed, including the 198 text-gold question count. Nine CPU regression tests passed. A 253-question dry run with approximate token counting and simulated generations exercised the context and export plumbing, without new model-quality measurements. Actual Qwen tokenizer and GPU inference must be verified in Kaggle.
