---
title: CiteStrata
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# CiteStrata
## Adaptive Evidence Selection for Scientific Question Answering with a Fixed 4B Reader

[Research report](docs/SCIENTIFIC_FINAL.md) · [Reproduce the results](docs/REPRODUCE.md) · [Test scores](artifacts/scientific_benchmark_v5/comparison.csv) · [Citation study](artifacts/scientific_evidence_v6/comparison.csv) · [Release notes](CHANGELOG.md)

**Can we get better answers from the same language model by changing which parts of a paper it reads?**

On the official QASPER test, a previously fine-tuned Qwen3-4B reader scored **50.35 Answer F1** with dense retrieval and **55.67** with reranking, diverse paragraph selection and selective expansion. We kept the reader weights and decoding settings fixed. The improvement came with extra inference work, including a separate 4B reranker.

![Paired Answer F1 gains. Reranking and diversity added 3.88 points, expansion added 1.43, and the combined gain was 5.31 with a 95% interval of 3.72 to 6.94.](docs/figures/answer-f1.svg)

### What the reader saw

Each question came with its source paper. The system had to find supporting paragraphs inside it. The same question can need a short definition, a detail from a table discussion or evidence from multiple sections.

1. **Retrieve.** Rank overlapping 220-word chunks with BGE-small and retain up to 80 candidates.
2. **Select.** Qwen3-Reranker-4B scores the candidates. Collapse repeated paragraphs and use maximal marginal relevance (MMR) to balance relevance against repeated information.
3. **Read.** Fit up to ten whole paragraphs within a 2,048-token prompt. The fixed reader answers or returns `Unanswerable`.
4. **Expand selectively.** On abstention, try a changed prompt with up to 24 paragraphs and 4,096 tokens. Keep the original decision if the retry is empty, abstains or reaches the output limit.

### Experiment 1 · Answer quality

**Official QASPER v0.3 test** · 1,451 questions · 416 papers · all questions included

| Reader | Evidence policy | Answer F1 | Evidence F1 | Exact match |
|---|---|---:|---:|---:|
| Untuned | Dense | 41.67 | 20.05 | 22.12 |
| Tuned | Dense | 50.35 | 22.51 | 35.15 |
| Same tuned reader | Reranking + MMR | 54.24 | **25.65** | 36.39 |
| Same tuned reader | Reranking + MMR + expansion | **55.67** | 25.11 | **36.80** |

The untuned row measures a separate training effect. The **+5.31** gain compares the second and fourth rows using unrounded scores. Its paired 95% interval **[+3.72, +6.94]** was calculated retrospectively from the saved predictions. The first two incremental comparisons were recorded in the original run.

**When did expansion help?** The system tried a second pass 379 times and accepted 62 answers. Compared with MMR alone, 44 questions improved, seven worsened and 1,400 tied. Evidence F1 fell by 0.54 points. This trade-off motivated a separate experiment on what to cite.

[Protocol and model revisions](artifacts/scientific_benchmark_v5/protocol.json) · [Split audit](artifacts/scientific_benchmark_v5/split_audit.json) · [Evaluation code](scripts/scientific_benchmark_v5.py)

### Experiment 2 · Which paragraphs should an answer cite?

**Separate validation confirmation** · 496 questions · 140 papers · identical generated answers

We trained a MiniLM selector to score a paragraph given the question and proposed answer. The selector can only cite paragraphs that the reader saw. We chose its cutoff on a separate set of 141 papers.

| Citation policy | Evidence F1 | Mean citations per question |
|---|---:|---:|
| All answer context | 20.64 | 7.91 |
| First three paragraphs | 29.57 | 2.24 |
| Lexical top three | 30.23 | 2.24 |
| Learned selector with answer masked | 33.94 | 1.69 |
| Answer-aware selector | **40.91** | **1.24** |

Citing fewer paragraphs explains part of the gain. The more informative control uses the same selector with the answer hidden. Showing the answer added **6.97 Evidence F1 points** over this control, with a paired 95% interval of **[+4.48, +9.46]**. Answer F1 stayed at 44.61 throughout this study. The 40.91 score applies only to validation.

[Selector study](docs/SCIENTIFIC_EVIDENCE_V6_RESULTS.md) · [Training and evaluation code](scripts/scientific_evidence_v6.py)

### What we tried and left out

On 509 calibration questions, a [synthesis prompt](docs/SCIENTIFIC_READER_V7_RESULTS.md) lowered Answer F1 from 43.75 to 40.93. [Shorter contexts](docs/SCIENTIFIC_READER_V71_RESULTS.md) cut final prompt length by about 53% at a cost in coverage. A [cross-fitted answer verifier](docs/SCIENTIFIC_READER_V72_RESULTS.md) gained just 0.10 points with an interval spanning zero. We kept the original adaptive reader.

### Check the numbers

From the repository root with Python 3.12, replay the paper-level statistics.

```sh
python -m pip install "numpy>=2,<3"
python scripts/verify_citestrata.py
```

This public check recomputes the means and five paired intervals from anonymous paper totals. It also checks the benchmark source fingerprint and saved split audit. Full model inference requires the original private adapter and inputs. [Reproduction guide](docs/REPRODUCE.md)

### How the study evolved

The [initial retrieval benchmark](docs/scientific_retrieval_v2.md) and [reader calibration](docs/scientific_reader_calibration.md) used 253 internal development questions. We then [trained the 4B reader](docs/SCIENTIFIC_READER_GPU.md) and [compared context policies](docs/SCIENTIFIC_EVIDENCE_V3.md) before locking the test protocol. Those early development scores have different baselines and question sets. Only the four matched test conditions above estimate the official test differences.

### Exploring the code

**Five short notebooks** · [Read a PDF](notebooks/01_read_papers.ipynb) → [Chunk the text](notebooks/02_prepare_chunks.ipynb) → [Build a toy index](notebooks/03_build_search.ipynb) → [Rank and cite](notebooks/04_rank_evidence.ipynb) → [Verify the scores](notebooks/05_measure_quality.ipynb)


| Starting point | What it demonstrates |
|---|---|
| [Research report](docs/SCIENTIFIC_FINAL.md) | Study design, controlled comparisons, cost and failure analysis |
| [Benchmark notebook](notebooks/PaperLens_Scientific_Benchmark_V5.ipynb) | Archived GPU evaluation workflow |
| [Scientific PDF reader](paperlens_scientific/engine.py) | Adaptive reading and answer-aware page citations with private weights |
| [Library interface](web/index.html) and [API](api/main.py) | Hybrid PDF search, ranked text extracts and page links |
| [Synthetic PDF check](docs/SMOKE.md) | One supported answer and one abstention from a saved run |

**Scope.** QASPER supplies structured papers. PDF extraction can lose layout, tables and figures. The library interface displays extracts and uses a different retrieval stack. Its answers have no measured equivalence to the research reader. Evidence F1 measures agreement with reference paragraphs. It cannot establish that every claim follows from its citation.

CiteStrata was developed under the name PaperLens. Original filenames, checksummed experiment code and configuration keys retain that name for compatibility.

**Dataset** · Dasigi et al. (2021), [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://aclanthology.org/2021.naacl-main.365/), NAACL.
