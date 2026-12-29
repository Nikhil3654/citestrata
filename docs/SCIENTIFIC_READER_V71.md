# V7.1: Question-only focused reading

The V7 oracle diagnostic motivates this experiment, but gold evidence is not used for selection. Run on V7's 509 calibration questions only. Keep the original V5 adapted reader and unchanged adaptive baseline. The V6 trained selector operates on the initial, pre-generation MMR context with masked answer input. This is an ablation of pre-generation context selection, not a new fine-tuning run or final evidence attribution benchmark.

## Inputs and reproduction

Import the complete V7 resume and exact V5 input bundle, plus the trained V6 selector archive. Keep these inputs private. Use the original successful V7 runtime and T4 GPUs. The self-contained notebook embeds the frozen V5, V6 and V7 sources byte-for-byte. It checks the exact parent plan and SHA-256 digest of the published V7 baseline answer strings, checks the V6 selector training record against the completed V6 results, and pins file hashes for the selector and baseline cache in the new plan. The exported V6 weight bytes lack an independent historical checksum; use the original archive.

Rank initial MMR paragraphs by the question-only selector. Select top 3 and top 5, preserving original MMR order; ties use original MMR order. The first three MMR paragraphs form the equal-count control. Compare with cached initial MMR and adaptive answers. The fallback policy uses focus3 unless it is empty, abstains, or reaches generation token limit, then runs the unchanged baseline policy (cached during the experiment; identical prompts can be reused).

## Interpretation

Primary comparison: focus3_fallback versus adaptive_base. Secondary: focus_top3 versus order_top3 and base_mmr, focus_top5 versus base_mmr. All six arms evaluated on the same 509 questions. Answer F1 is unchanged from V7, with paper-clustered paired bootstrap intervals. Fixed reference type, false and missed abstentions, and context recall are diagnostic. Context recall uses the union of exact normalized annotated text and is not citation F1. Inference cost is a logical per-question estimate using cached measured time, excluding retrieval/model load; not deployment latency. A positive calibration result warrants a separately frozen confirmation experiment; it does not establish an improvement on official test.

Download results and checkpoints. Restore V7.1 checkpoint with unchanged V5 input, original complete V7 parent, selector, runtime and source. No official test or V6 confirmation record used in this experiment. Do not commit weight files, input archives, or raw predictions.
