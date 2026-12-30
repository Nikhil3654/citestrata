# Reproducing the CiteStrata analysis

The release provides three levels of verification. Run commands from the repository root.

## 1. Public statistical replay

Python 3.12 and NumPy are sufficient. No model credentials or GPU are required.

```sh
python -m pip install "numpy>=2,<3"
python scripts/verify_citestrata.py
```

The final V5 comparison should print `+5.31  95% CI [+3.72, +6.94]`. The two V6 contrasts should print +20.27 and +6.97. Use `python scripts/plot_citestrata.py` to rebuild the [figure](figures/answer-f1.svg).

Each row in [V5 totals](../artifacts/citestrata/v5_paper_totals.csv) or [V6 totals](../artifacts/citestrata/v6_paper_totals.csv) represents a paper. The first field counts questions. Each subsequent value sums the question scores on a 0–1 scale for one condition. The files preserve sorted paper order for seeded replay. They omit titles, identifiers, questions, predictions and source text. Divide column totals by total questions and multiply by 100. Resample rows as whole units for paired intervals. V5 stores Answer F1, V6 stores Evidence F1.

The [additional interval](../artifacts/citestrata/direct_interval.json) was calculated after the original run. The other four intervals are compared with archived summary values. The script checks recorded overlaps and benchmark code identity. It cannot independently establish training provenance or recompute token-level scores from anonymous sums.

## 2. Archive verification for maintainers

With the original `scientific_benchmark_v5_results.zip` and `scientific_evidence_v6_results.zip` in a private directory, supply its path.

```sh
python scripts/verify_citestrata.py --originals /path/to/private/results
```

This checks both archive hashes, saved summaries, V5 prediction hashes, prediction and score ID alignment, and V6 answer identity across selectors. It reconstructs paper totals from saved per-question scores. Inference and reference scoring are separate stages.

## 3. Inference provenance

| Study | Entry point | Record |
|---|---|---|
| V5 official evaluation | [Notebook](../notebooks/PaperLens_Scientific_Benchmark_V5.ipynb) | [Model revisions and budgets](../artifacts/scientific_benchmark_v5/protocol.json) |
| V6 validation study | [Notebook](../notebooks/PaperLens_Scientific_Evidence_V6.ipynb) | [Training protocol](../artifacts/scientific_evidence_v6/protocol_v6.json) |
| V7 through V7.2 | [Synthesis](../scripts/scientific_reader_v7.py), [focus](../scripts/scientific_reader_v71.py), [verification](../scripts/scientific_reader_v72.py) | [Decision record](SCIENTIFIC_FINAL.md) |

The archived notebooks expect their original inputs and environments. Reader inference requires the exact private V5 input bundle with its trained adapter. The PDF reader additionally needs the private V6 selector. The repository excludes model weights, resume files, raw papers and per-question outputs. No public fresh-inference reproduction is claimed. Preserve frozen experiment scripts byte-for-byte. Earlier notebooks and configuration keys use PaperLens, the original name.

## Software checks

Use a fresh environment. The PDF library and the archived GPU workflow have different dependencies. The following commands test the library and the research code with a CPU-only Torch installation on Linux. They also require Node.js 22 for the web tests.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt "pytest>=8,<10" "httpx>=0.28,<1" "jax[cpu]==0.6.2"
python -m pytest -q tests
node --test tests/*.cjs
```

The library API uses an extractive answer writer, a BGE index, BM25 and a MiniLM reranker. The scientific PDF reader uses separate weights and the adaptive policy. The API tests use fixtures for model calls. The public statistics come from the saved QASPER evaluation.

## PDF extraction diagnostic

To measure extraction coverage with your own local PDFs, run:

```sh
python -m scripts.ingestion_benchmark --input data/papers --output reports/ingestion.json
```

The [reference CSV](../data/questions/extraction_references.csv) is an empty template for reviewed passages. Fill a local copy with a PDF basename, one-based page number and expected text, then pass its path with `--references`. The diagnostic reports text coverage, extraction errors and exact normalized passage matches on the specified page. It is separate from QASPER and does not measure OCR or answer quality.
