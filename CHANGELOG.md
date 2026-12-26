# Changelog

## 0.8.0

Human-LLM alignment (`design="human_llm_alignment"`), Simplicity & DX facade, Jupyter-first rich display, and zero-rebootstrap margin evaluation.

- **Human-LLM Alignment (`design="human_llm_alignment"`, `alignment.py`, `design.py`, `study/_core.py`)**: Enabled mixed human and LLM panels without pooling human and LLM ratings (`alpha()`, `gwet()`, `kappa()`, `icc()`, and `g_theory()` refuse mixed alignment studies and point to `study.alignment()`). Added `AlignmentResult`, `AlignmentBootstrapResult`, `study.alignment()`, `rl.alignment(...)`, and optional `consensus=` declaration, reporting `human_alpha` (excluding consensus), `llm_alpha`, `human_pairwise`, `averaged_alignment` (`alpha_llm_human`, `alpha_human_human`, `alignment_gap`, `mean_shift`), `consensus_alignment`, and status-aware `confusion` tables across all missing-data policies, plus paired unit/group/stratified bootstrap (`percentile` and closed-form leave-one-cluster-out `bca`) with `non_inferiority`/`equivalence` verdicts and Holm/BH multiplicity adjustment.
- **Simplicity & DX Facade (`facade.py`, `data.py`, `cli/`)**: Added progressive-disclosure top-level entry points `rl.evaluate(...)`, `rl.krippendorff_alpha(...)`, and `rl.alignment(...)` (without shadowing the `reliability_lab.alpha` submodule); added `RatingFrame.from_records(...)`, `RatingFrame.from_jsonl(...)`, dict/record support in `from_long`, and dict/2D `np.ndarray` support in `from_wide`; allowed `values="observed"` in Python `ReliabilityStudy` (matching `study.toml`); added `.jsonl`/`.ndjson` ingestion and `[study].consensus` in CLI config plus `reliability-lab init --design human_llm_alignment`.
- **Rich Display, `.summary_frame()` & Zero-Rebootstrap `at_margin()` (`_display.py`, `report.py`, `inference.py`, `planning.py`, `metrics/`)**: Added concise single-line `__repr__` and HTML-escaped Jupyter `_repr_html_()` (with inline SVG interval bars) across all 11 Result classes; added `.summary_frame(bootstrap=None)` on `AlphaResult`, `GwetResult`, `KappaResult`, `ICCResult`, and `GTheoryResult`; added `ComparisonResult.at_margin(margin, *, test=None, adjust=None)` reusing stored bootstrap distributions and paired BCa jackknives for exact `percentile`/`bca` verdicts and p-values without re-bootstrapping (preserving `SCHEMA_VERSION = 1`).

## 0.7.1

P0 statistical correctness, `O(U)` BCa memory scaling, and CLI/report hotfixes.

- **Fix**: `AlphaResult.summary()` sizes the `D_o` and `D_e` columns from their values, so five-digit disagreements (common for interval and ordinal data on a few hundred units) no longer run into the `alpha` column.
- **Core Statistical & Numerical Correctness (`inference.py`, `planning.py`, `llm/diagnostics.py`)**: Added BCa pole-crossing guard (`(1 - a_hat * num > 0).all()`) in `bca_interval` to prevent inverted `low > high` intervals; applied the Phipson–Smyth `1 / (B + 1)` Monte Carlo p-value floor in `_one_sided_p` and kept `verdicts` consistent with `adjusted_p_values` under `adjust="holm" | "fdr_bh"`; clamped `coder_jackknife` lower bound at `min(point, -1.0)`; fixed `plan_alpha(..., scheme="kalpha")` to check `pool.undefined_reason` instead of dead `UndefinedAlphaError` handling; replaced pooled i.i.d. Wilson intervals in `order_swap`, `length_bias`, and `self_enhancement` with unit-clustered Rao–Scott / Kish effective-sample-size intervals (`_clustered_wilson`).
- **Companion Metrics Numerical Hardening & `O(U)` Scaling (`metrics/icc.py`, `metrics/gwet.py`, `metrics/kappa.py`)**: Added two-step median-then-mean centering in ICC and G-theory to prevent float64 cancellation under large location shifts (`+1e9`); unbalanced Henderson's Method 1 `ms_e == 0.0` now emits `NaN` analytical CIs/`p_value` with `ReliabilityWarning` instead of zero-width `[icc, icc]` or `[1.0, 1.0]` intervals (plus `ReliabilityWarning` when applying balanced $F$/Satterthwaite approximations to unbalanced two-way panels); replaced `1 - cdf` with `.sf()` and removed artificial `se_eff = 1e-15` when `se == 0.0` in Gwet/Kappa; added optional `period` parameter to `gwet_weight_matrix("circular", ...)`; eliminated `O(N_clusters^2)` dense jackknife and unbatched `(B, U)` memory spikes using `BATCH_FLOATS`-chunked cluster sufficient statistics, closed-form `O(N_clusters)` leave-one-cluster-out jackknives, and batched `3x3` `np.linalg.solve`; renamed `VarianceComponents.n_Effective` to `n_effective` (included in `to_dict()`, with deprecated `n_Effective` property alias) and aligned `abstain_as` / `inapplicable_as` typing to `Any`.
- **CLI, Markdown & Error-Message Fixes (`cli/init.py`, `cli/config.py`, `report.py`, `study/_metrics.py`)**: Replaced broken `"repeat_run"` with `"repeatability"` in `reliability-lab init` (keeping `"repeat_run"` as a deprecated alias in `cli/config.py`); added `"bipolar"` and `"circular"` to `VALID_INIT_MEASUREMENTS`; fixed `.to_markdown()` across all 5 Result classes (`AlphaResult`, `GwetResult`, `KappaResult`, `ICCResult`, `GTheoryResult`) to report `self.coverage.n_coders` (and `units` on `ICCResult`); fixed `study/_metrics.py` multi-configuration `DesignError` messages to report column names via `SINGLE_CONFIGURATION[study._design]`.

## 0.7.0

Pre-1.0 hardening, modular architecture, zero-friction DX, and documentation site.

- **Architecture & Decoupling**: Split `study.py`, `llm.py`, and `cli.py` into cohesive subpackages (`study/`, `llm/`, `cli/`) with zero breaking public imports; extracted shared `_io.py`, `_protocols.py` (`ReliabilityResult`, `ArrowStreamExportable`), and `_sample.py`; consolidated `_resolve_distance`/`_resolve_domain` in `alpha.py` and `_seed` in `_io.py`; added `__all__` to all internal modules; reorganized `tests/` into `unit/`, `metrics/`, `llm/`, `cli/`, `parity/`, and `golden/` with optional-dependency `importorskip` guards.
- **Schema Cleanup & Statistical Polish**: Removed dead `BootstrapResult.experimental`; added `adjust_p_values(..., method="holm" | "fdr_bh")` and `adjust=` parameter on `ReliabilityStudy.compare()` (`ComparisonResult.p_adjust`, `ComparisonResult.adjusted_p_values`); added `plan_equivalence(...)` for TOST equivalence sample-size planning.
- **Zero-Friction DX**: Added `RatingFrame.from_wide(...)` for items × raters matrices, canonical column auto-detection (`unit_id`/`unit`, `rater_id`/`rater`, `value`) in `RatingFrame.from_long(...)`, `reliability-lab init` TOML scaffolding, usage hints on CLI parse errors, `.to_markdown()` on all 9 Result classes, and lazy `.plot_forest()`, `.plot_coincidence()`, `.plot_influence()` methods.
- **Performance Vectorization**: Vectorized `data.py` validation/cleaning and `llm/` (`run_agreement`, `length_bias`, `self_enhancement`, `summarize_telemetry`) hot paths.
- **Production Hardening, Governance & Docs**: Added golden `SCHEMA_VERSION = 1` regression tests, `core-only`, `lowest-direct`, and `docs` CI jobs, SHA-pinned GitHub Actions, `.github/dependabot.yml`, `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, `.pre-commit-config.yaml`; fixed `README.md` judge-bias snippet; added MkDocs Material + `mkdocstrings` documentation site (`mkdocs.yml`, `docs/quickstart.md`, `docs/cli.md`, `docs/llm-cookbook.md`, `docs/api/`) and runnable examples with automated doc-guard tests.

## 0.6.0

Kappas, Intraclass Correlation Coefficients (ICC), and Generalizability Theory.

- **Kappas (`reliability_lab.metrics`)**: `ReliabilityStudy.kappa(variant="conger" | "fleiss" | "cohen", weights=None, confidence=0.95)` and `kappa(study, ...)` / `compute_kappa(...)`, returning `KappaResult` and `KappaEstimate` across all declared missing-data policies with subject-level linearized standard errors, $t$-intervals, $z$-scores, $p$-values (matching `irrCAC.raw.CAC.conger` and `fleiss`), and `.bootstrap(...)` unit-cluster percentile/BCa intervals.
- **Intraclass Correlation Coefficients (`reliability_lab.metrics`)**: `ReliabilityStudy.icc(model="two_way_random" | "two_way_mixed" | "one_way", agreement="agreement" | "consistency", unit="single" | "average", complete_case=False, confidence=0.95)` and `icc(study, ...)` / `compute_icc(...)`, returning `ICCResult` and `ICCEstimate` for all six Shrout & Fleiss (1979) / McGraw & Wong (1996) forms (`ICC(1,1)`..`ICC(3,k)`), exact $F$-test confidence intervals, Henderson's Method 1 unbalanced ANOVA decomposition, and `.bootstrap(...)` intervals.
- **Generalizability Theory (`reliability_lab.metrics`)**: `ReliabilityStudy.g_theory(k=None, complete_case=False)` and `g_theory(study, ...)`, returning `GTheoryResult`, `GTheoryEstimate`, and `VarianceComponents` ($\hat{\sigma}^2_{\text{unit}}, \hat{\sigma}^2_{\text{coder}}, \hat{\sigma}^2_{\text{residual}}$) with D-study projections of generalizability ($E\rho^2(k)$) and dependability ($\Phi(k)$) across rater counts $k$, plus `.bootstrap(...)` intervals.

## 0.5.0

Companion coefficients and plots.

- **`reliability_lab.metrics` (Gwet's AC1 and AC2)**: `ReliabilityStudy.gwet(weights=None)` and `gwet(study)` / `compute_gwet(...)`, returning `GwetResult` and `GwetEstimate` across all declared missing-data policies (`as_missing`, `as_category`, `sensitivity_pessimistic`, `sensitivity_optimistic`) with Gwet's linearized standard error, $t$-interval, $z$-score, $p$-value, and `.bootstrap(...)` unit-cluster percentile/BCa intervals.
- **Core text interval bars**: `format_interval_bars(...)` and inline Unicode interval bars on each policy row in `BootstrapResult.summary()` and `ComparisonResult.summary()`.
- **`plot` optional extra (`reliability_lab.plots`)**: `plot_policy_forest`, `plot_coincidence` (`side_by_side` and `residual` views), and `plot_coder_influence` with `"light"` and `"dark"` palettes.

## 0.4.0

Judge bias evidence and call telemetry.

- **Within- and between-family agreement**: `family_alpha` diagnostic for `inter_model` studies with `model_family` declared, plus paired unit-cluster bootstrap intervals (`within_family`, `between_family`, `family_gap`) on `BootstrapResult.family_intervals`.
- **Unit covariates (`UnitSidecar`)**: `UnitSidecar.from_frame(...)` and `ReliabilityStudy(..., units=...)` supporting unit lengths (`length`, `length_a`, `length_b`) and generator model families (`output_family`, `output_family_a`, `output_family_b`), powering `length_bias` (pointwise Spearman rank correlation, pairwise longer-win share, and `order_robustness`) and `self_enhancement` (own-family shift/win share).
- **Call telemetry**: optional non-negative columns `prompt_tokens`, `completion_tokens`, `latency_ms`, `cost` on `RatingFrame.from_long(...)`, summarized per coder across all attempts and per counted rating in `AlphaResult.telemetry` and `ComparisonResult`.
- **CLI integration**: `[units]` TOML section, `--units` path override on `evaluate` and `compare`, and telemetry keys under `[columns]`.

## 0.3.0

Planning, CI gates and Arrow input.

- `plan_krippendorff`, `plan_alpha`, `plan_non_inferiority`, and `SampleSizePlan`: analytical two-coder nominal sample-size rule (Krippendorff, 2011, Table 1; Bloch & Kraemer, 1989) plus CRN + monotone-probit simulation planning for minimum alpha thresholds and paired non-inferiority comparisons.
- `simulate_ratings`: optional latent-class parameters `hard_share`, `hard_penalty`, `cluster_size` (`group_id`), `cohesion`, `rho`, and informative `hard_failures` with population alpha calibration.
- `reliability-lab` CLI (`evaluate` and `compare`, plus `python -m reliability_lab`): TOML study specifications, CSV/TSV/Parquet log loading, `--policy` gating, threshold/verdict checks, JSON reports, and exit codes `0`–`3` (`--strict`).
- `RatingFrame.from_long` and `TraceSidecar.from_frame` accept any table that exports an Arrow stream (`__arrow_c_stream__`), such as polars DataFrames (1.3 and later), DuckDB relations (1.1 and later), pyarrow Tables and RecordBatchReaders. They are converted to pandas through pyarrow, with nulls as `None` or `NaN`. The same ratings give the same fingerprint as from pandas, except fractional `float32` values, timestamps and decimals.
- The `parquet` extra now needs pyarrow 16 or later, the first version that converts the `string_view` columns polars exports.

## 0.2.0

Decisions on a configuration change.

- A `category_skew` diagnostic on every result: the normalised entropy H / ln K of the pairable values over the K declared values, the effective number of values e^H, and the largest value and its share. It means the same under every metric. `CategorySkewWarning` keeps its 90% rule.
- `estimate.per_unit` gains each unit's `abstained`, `inapplicable` and `failed` (parse and provider errors) counts, from the ratings that count after retries. Sorted by `d_o_contribution`, it is the adjudication list.
- Non-inferiority and equivalence tests in `ReliabilityStudy.compare()`: pass `margin` with `test="non_inferiority"` or `test="equivalence"`, with `a` as the reference.
  - `ComparisonResult.verdicts` gives a decision for every missing-data policy: `non_inferior`, `inferior`, `equivalent`, `not_equivalent` or `inconclusive`. It reads the interval the comparison already reports, so at the default 95% non-inferiority is a one-sided test at 2.5%, and a 5% equivalence test uses `confidence=0.90`. An undefined interval is `inconclusive`.
  - `ComparisonResult.p_values` gives the p-value that inverts the same interval, percentile or BCa, so the test rejects exactly when p < (1 − confidence) / 2.
  - The test and margin appear in the summary, the `differences` table (`verdict`, `p_value`), the JSON (`test`, `margin`, `verdicts`, `p_values`) and the provenance declarations.
  - A paired simulation grid (`python -m simulations.run_coverage --grid paired`) measures the test, in a new [Comparing two configurations](docs/guidance/bootstrap-coverage.md#comparing-two-configurations) section of the guidance. With the true difference on the margin, the 2.5% test at the default 95% rejected 2.9% of the time on average, and 3.75% in the worst scenario. At `confidence=0.96` it rejected 2.4%, and at most 3.15%, so the guidance recommends 0.96 when the test must hold 2.5%. Power curves at margins 0.02, 0.05 and 0.1 show how many units a margin needs.
- An undefined BCa interval now names its cause in `undefined_reason`: undefined replicates, every replicate on one side of the estimate (infinite bias correction), alpha undefined with a cluster left out, or a constant jackknife (undefined acceleration).
- `on_undefined="percentile"` in `AlphaResult.bootstrap()` and `ReliabilityStudy.compare()` reports the percentile interval over the same resamples in place of an undefined BCa interval. The interval records `method_used="percentile"` and the BCa failure in `fallback_reason`, and a `BootstrapWarning` says so. The default, `"nan"`, still leaves no interval.
- Every interval records `method_used`: `"percentile"`, `"bca"`, or `"t"` for the coder jackknife. The new fields appear in tables and JSON reports (`diff_method_used` and `diff_fallback_reason` in comparisons).

## 0.1.5

Simulated ratings.

- `simulate_ratings` makes synthetic coder ratings for any measurement level (nominal, ordinal, interval, ratio, bipolar, `circular(U)` or a custom `Distance`) at a chosen alpha. Errors are random draws from the population or near misses by the metric's own distance, with optional missing cells and `parse_error` failures. The ratings come as a `RatingFrame`, ready for `ReliabilityStudy`.
- A [roadmap](docs/design/roadmap.md) for 0.2 to 1.0. Mixed human-LLM panels move from 0.2 to 1.0, and the messages refusing them say so.

## 0.1.4

All six of Krippendorff's difference functions.

- Two more built-in distances from Krippendorff (2011):
  - `measurement="bipolar"` is for scales with two poles, such as −3…+3. Its poles are the smallest and largest declared values.
  - `measurement=circular(U)` is for values on a circle of circumference U: hours (24), degrees (360), months (12). U must be declared, so the string `"circular"` is refused.

## 0.1.3

Faster bootstrap.

- Every scheme is faster. With 2,000 resamples of 5,000 units and 5 coders (ordinal, 3 estimates):
  - units, percentile: 1.4 s → 0.5 s;
  - units, BCa: 6.4 s → 0.5 s, and `compare(method="bca")`: 18 s → 0.5 s;
  - kalpha: 5.1 s → 2.8 s;
  - coders: 8.2 s → 1.4 s, and two_way: 10 s → 2.1 s.
- BCa intervals no longer go through `scipy.stats.bootstrap`. The jackknife leaves each cluster out in closed form, instead of recomputing alpha from k × k resample weights, so BCa now runs on large studies: 20,000 units take 3.7 s, where they previously ran out of memory. The resamples and the interval are still the ones `scipy.stats.bootstrap` gives, and the tests check this.
- The random draws are unchanged: a given `random_state` gives the same intervals as in 0.1.2, up to floating-point rounding.
- The README links to the docs and examples on GitHub, so the links work on PyPI. The project links on PyPI include the changelog.

## 0.1.2

Generalising over coders.

- Two new bootstrap schemes:
  - `scheme="coders"` resamples coders and holds the units fixed;
  - `scheme="two_way"` resamples units (or groups, within strata) and coders independently.
- When coders are resampled, the copies of one coder are never paired with each other, so a duplicated coder does not agree with itself. With no coder drawn twice, the coincidences are Krippendorff's.
- Both schemes need at least 3 coders, give percentile intervals only (BCa raises a `DesignError`), and are not available in `compare()`.
- `AlphaResult.coder_jackknife()` gives a `JackknifeResult`:
  - alpha without each coder, and each coder's influence;
  - jackknife standard errors;
  - t intervals with m − 1 degrees of freedom;
  - the same JSON and Parquet reports as the other results.
- Every bootstrap result says which dimension it generalises over: `describe()` names what was resampled ("coders fixed" for the units scheme), and a note states the claim. `BootstrapResult.n_coders` records the number of coders resampled.
- Coverage simulations with coders who differ (`python -m simulations.run_coverage --grid coders`). Each scheme is scored against the claim it is built for: the same coders on new questions, the same questions with new coders, or both new. The guidance gains a section on generalising over coders.

## 0.1.1

Bootstrap coverage guidance.

- Bootstrap coverage simulations (`simulations/`):
  - a seeded latent-class data process with difficulty, correlated errors, random or informative failures, and clustered units;
  - true alphas computed from 200,000 units;
  - coverage, width and failure rates of every scheme across 26 scenarios.
- Guidance from those simulations: [docs/guidance/bootstrap-coverage.md](docs/guidance/bootstrap-coverage.md).
- BCa intervals are no longer flagged experimental. They covered 93.8–97.0% in 25 of 26 scenarios (92.9% with 20 clusters). `BootstrapResult.experimental` stays in the result format and is now always false.
- A `BootstrapWarning` now names each estimate left without an interval and, for BCa, points to `method="percentile"`. Undefined replicates are still counted and warned about.

## 0.1.0

LLM judge workflows.

- `TraceSidecar`: one row per judge configuration (`condition_id`). It records provider, prompt hash, rubric and parser versions, temperature, seed, determinism, candidate order, request time and retry policy.
- Each study checks its trace against its design. Configurations that differ in more than the design compares raise a `TraceWarning`; missing conditions or fields become provenance gaps. Comparisons report the model and trace fields that changed between the arms (`configuration_diff`).
- The single-configuration designs (repeatability, prompt robustness, order robustness) can hold several judge configurations for `compare()`. Each configuration is checked on its own, and `alpha()` refuses to pool them.
- `order_robustness` design for pairwise judges whose candidates are shown in swapped orders.
- Diagnostics on every result (`AlphaResult.diagnostics`):
  - `coder_agreement` (pairwise exact agreement);
  - `run_agreement` (repeatability);
  - `order_swap` (reversal rate, and position bias with a Wilson interval).
- Retries: a new `attempt` field in `RatingFrame.from_long`. Retried calls must be declared with `retries="last"` or `retries="first_observed"`. Attempts are grouped by call (unit, rater, model, condition, run), so repeated runs are never treated as retries. Coverage reports attempt-level and final error rates.
- Provenance records the trace rows of the conditions in use and the retries declaration.

## 0.1.0a1

First public release.

- Project scaffold: packaging, BSD-3-Clause licence, CI on Linux, Windows and macOS.
- Core engine: `RatingFrame` long-form schema with rating status, `CoderSpec` and design labels, Krippendorff's alpha (nominal, ordinal, interval, ratio, custom distances) with white-box diagnostics, and missing-data policies (`as_missing`, `as_category`, `sensitivity`).
- Bootstrap inference: `AlphaResult.bootstrap(scheme=...)` with a required scheme.
  - `units` resamples units, or groups, optionally within strata, and recomputes D_e per replicate.
  - `kalpha` follows Krippendorff's algorithm, resampling pairs of values with D_e fixed.
  - Percentile intervals are the default; BCa is opt-in and flagged experimental.
  - Failed replicates are counted and reported, the seed is always recorded, and an optional `alpha_min` reports how many replicates fall below it.
- Paired comparisons: `ReliabilityStudy.compare(a=..., b=...)` places the interval on Δα = α_b − α_a, using the same resampled units for both configurations.
- Group-safe splits:
  - `ReliabilityStudy.holdout()` and `cv()` take any scikit-learn style splitter. The splitter sees one sample per group, so groups and repeated LLM calls never cross partitions.
  - When a group's units span several strata, `group_stratum` must be given.
  - `SplitManifest` saves partition ids, the splitter, realised sizes and fingerprints; `apply_manifest()` reapplies them to a later log.
  - `assert_no_leakage()` checks that few-shot examples come from the dev partition.
- Reports:
  - versioned JSON (`to_json`) with provenance for every result type: software versions, ratings fingerprint, declarations, split and known gaps;
  - tidy tables (`tables`) and Parquet output (`to_parquet`, with the `parquet` extra).
- Tag-triggered release workflow using PyPI trusted publishing.
- New exceptions and warnings: `BootstrapWarning`, `LeakageError`. The scipy floor is now 1.15.
