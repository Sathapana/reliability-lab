---
title: Reliability Lab
emoji: 🤝
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: bsd-3-clause
short_description: Krippendorff's alpha for human and LLM ratings
tags:
  - evaluation
  - annotation
  - inter-rater-reliability
  - krippendorff-alpha
  - llm-as-a-judge
  - pyodide
---

# reliability-lab: Krippendorff's alpha

An interactive demo of [`reliability-lab`](https://pypi.org/project/reliability-lab/), a
study-design library for the reliability of LLM and human judgments
([source](https://github.com/Sathapana/reliability-lab)).

The page runs Python in your browser with [Pyodide](https://pyodide.org): it installs
`reliability-lab` from PyPI into the tab, and **your file is never uploaded anywhere**.
The first load takes a few seconds while Python and scipy download.

Upload a long-form ratings table, one row per rating:

| unit   | rater | value    | status (optional) |
|--------|-------|----------|-------------------|
| text_1 | ann   | positive | observed          |
| text_1 | bob   |          | abstained         |
| text_1 | llm   |          | parse_error       |

`status` takes `observed`, `abstained`, `inapplicable`, `parse_error` or
`provider_error`. Without it, every row must have a value.

The page reports:

- alpha under every missing-data policy (failed attempts as missing, as a category, and
  the pessimistic and optimistic bounds), with observed and expected disagreement;
- the units with the largest share of the disagreement, to adjudicate first;
- coverage, abstention and error rates per coder;
- a bootstrap interval by the scheme you choose (`units`, `two_way` or `kalpha`) and a
  leave-one-coder-out jackknife with each coder's influence;
- the observed and expected coincidence matrices;
- a JSON and Markdown report to download.

Two examples are built in: Krippendorff's (2011) four-observer data, which reproduces the
published ordinal alpha of 0.815, and a simulated three-annotator sentiment panel with
abstentions and parse errors.

This demo covers human panels (coders are the rater column). Repeatability, inter-model
designs, trace sidecars and paired comparisons of judge configurations are in the Python
library:

```bash
pip install "reliability-lab[parquet,plot]"
```

## Files

| File          | Role                                                         |
|---------------|--------------------------------------------------------------|
| `index.html`, `style.css`, `app.js` | The page                               |
| `worker.js`   | Loads Pyodide and `reliability-lab` in a Web Worker          |
| `analysis.py` | The Python that the worker runs: builds the study, returns JSON |
| `examples/`   | The two example tables                                       |
| `analysis_source.js`, `examples.js` | `analysis.py` and the examples, embedded for the page; regenerate with `python build_assets.py` |

To run it locally, serve this folder with any static server, for example
`python -m http.server`, and open the printed address.
