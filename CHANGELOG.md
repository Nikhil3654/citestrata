# CiteStrata 1.0.0

**Adaptive Evidence Selection for Scientific Question Answering with a Fixed 4B Reader**

The first CiteStrata research release brings together the original PaperLens experiments, protocols, aggregate results and two application interfaces.

- On 1,451 official QASPER test questions, Answer F1 rose from 50.35 to 55.67 with a fixed tuned reader. The direct paired interval for the gain is +3.72 to +6.94 points.
- On a separate 496-question validation subset, answer-aware citation selection raised Evidence F1 from 20.64 to 40.91 while keeping the generated answers identical.
- Anonymous paper totals enable public statistical replay. The additional direct interval was computed from saved scores after the experiment.
- Three development studies document rejected alternatives, including prompt synthesis and answer verification.
- The library identifies extracted passages, rejects unsupported search modes and discards stale results. Both interfaces use the CiteStrata name.
- PDF extraction preserves source page numbers and rejects encrypted or textless documents. The ingestion diagnostic records textless-page coverage. Retrieval checks reject misaligned indexes, and full citation hits require paper and page to match the same result.
- CPU checks cover the Python suite, browser logic and saved-result consistency. Private trained assets and raw predictions remain outside this distribution.

[Read the research report](docs/SCIENTIFIC_FINAL.md) · [Verify the statistics](docs/REPRODUCE.md)
