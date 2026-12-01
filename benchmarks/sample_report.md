# Sample benchmark report (illustrative only)

**Status:** Synthetic example; no model runs or empirical measurements are represented.

The table below demonstrates the reporting format for a comparison between single-pass long-context synthesis and chunked retrieval. Replace all illustrative values with measurements from a controlled evaluation before drawing conclusions. A valid comparison requires identical source material, output claims, verification labels, model versions, and prompt budgets where applicable.

| Method | Context range | Citation grounding precision | Factual consistency | Mean latency (ms) | Interpretation |
|---|---:|---:|---:|---:|---|
| Single-pass long-context synthesis | 32k–128k | 0.78 | 0.81 | 3,900 | Illustrative placeholder |
| Chunked retrieval and synthesis | 32k–128k | 0.84 | 0.86 | 5,200 | Illustrative placeholder |

## Recommended methodology

1. Define a held-out technical corpus and a claim-level evidence rubric before running either method.
2. Record corpus identifiers, token counts, chunking/retrieval settings, prompts, model IDs, provider versions, and timestamps.
3. Randomize run order and use the same claim-level annotations for both approaches.
4. Compute citation precision as supported cited claims divided by all cited claims; compute factual consistency as consistent claims divided by all labeled claims.
5. Report sample sizes, per-context-length metrics, latency distributions, and uncertainty intervals. Investigate disagreements with independent reviewers.

`benchmarks/eval_metrics.py` reports per-context-bucket means and binary-label proportions. The script is intentionally lightweight; it does not calculate confidence intervals or replace a documented annotation protocol.
