---
title: Reliability Lab
emoji: 🤝
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: bsd-3-clause
short_description: Krippendorff's alpha and human-LLM alignment in your browser
tags:
  - evaluation
  - annotation
  - inter-rater-reliability
  - krippendorff-alpha
  - llm-as-a-judge
  - pyodide
---

# reliability-lab: Krippendorff's alpha & human–LLM alignment

An interactive demo of [`reliability-lab`](https://pypi.org/project/reliability-lab/)
(`reliability-lab==0.8.0`), a study-design library for the reliability of LLM and human
judgments ([source](https://github.com/Sathapana/reliability-lab)).

The page runs Python in your browser with [Pyodide](https://pyodide.org): it installs
`reliability-lab==0.8.0` from PyPI into the tab, and **your file is never uploaded anywhere**.
The first load takes a few seconds while Python and scipy download.

Upload a long-form ratings table, one row per rating:

| unit_id | rater_id    | value | status (optional) | model_id (optional) | condition_id (optional) |
|---------|-------------|-------|-------------------|---------------------|-------------------------|
| u01     | h1          | 4     | observed          |                     |                         |
| u01     | consensus   | 4     | observed          |                     |                         |
| u01     | gpt-4o-mini |       | parse_error       | gpt-4o-mini         | rubric_v1               |

`status` takes `observed`, `abstained`, `inapplicable`, `parse_error` or
`provider_error`. Without it, every row must have a value.

## Supported designs & features

- **Study designs**:
  - `human_panel` — inter-coder reliability of a human panel (`coders=CoderSpec("rater_id")`).
  - `inter_model` — agreement across LLM models (`coders=CoderSpec("model_id")`).
  - `human_llm_alignment` — evaluates LLM judges against a human reference without ever
    pooling human and LLM ratings into one alpha. Reports averaged 2-coder LLM–human
    alpha, the human pairwise baseline, the paired `alignment_gap`, optional separate
    consensus alignment, and status-aware confusion heatmaps (including `abstained` and
    `parse_error` columns). Mixed tables with both null and non-null `model_id` rows
    auto-detect `human_llm_alignment`.
- **Measurement levels**: `nominal`, `ordinal`, `interval`, `ratio`, and `bipolar`.
- **Missing-data policies**: `as_missing`, `as_category` (nominal), and
  `sensitivity_pessimistic` / `sensitivity_optimistic`.
- **Bootstrap intervals**: `units`, `two_way`, or `kalpha` schemes (paired unit bootstrap
  for `human_llm_alignment`), with `percentile` or `bca` (bias-corrected and accelerated,
  with automatic percentile fallback via `on_undefined="percentile"`).
- **Reading the result**: an interval plot and a plain-language reading of what the
  interval does and does not settle, including whether the missing-data policy changes it.
- **Python code**: every run as a script that gives the same numbers outside the browser.
- **Diagnostics & exports**: units to adjudicate (`share_of_disagreement`), per-coder coverage
  and error rates, leave-one-coder-out jackknife (or LLM–human pairs breakdown),
  coincidence or status-aware confusion heatmaps, and downloadable JSON and Markdown
  reports.

Three examples are built in; each loads and runs in one click:

1. **Krippendorff (2011)** — four-observer ordinal table reproducing the published alpha of 0.815.
2. **Sentiment panel** — simulated three-annotator nominal panel with abstentions and parse errors.
3. **Human + LLM audit** — illustrative 28-unit ordinal table with three humans (`h1`, `h2`, `h3`), an
   adjudicated `consensus` row, and `gpt-4o-mini` (`rubric_v1`) with abstentions and parse
   errors to test `human_llm_alignment` in one click.

Repeatability, prompt/order robustness, trace sidecars, dev/test splits, and paired
configuration comparisons are in the Python library:

```bash
pip install "reliability-lab[parquet,plot]"
```

## Files

| File          | Role                                                         |
|---------------|--------------------------------------------------------------|
| `index.html`, `style.css`, `app.js` | The page                               |
| `worker.js`   | Loads Pyodide and `reliability-lab==0.8.0` in a Web Worker   |
| `analysis.py` | The Python that the worker runs: builds the study, returns JSON |
| `examples/`   | The three example tables                                     |
| `analysis_source.js`, `examples.js` | `analysis.py` and the examples, embedded for the page; regenerate with `python build_assets.py` |

To run it locally, serve this folder with any static server, for example
`python -m http.server`, and open the printed address.
