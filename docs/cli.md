# CLI & TOML Reference

`reliability-lab` ships a standard-library CLI (`argparse` + `tomllib`) for reproducible CI quality gates.

## Subcommands

### `reliability-lab init`

Generate a commented `study.toml` template:

```bash
reliability-lab init study.toml --design prompt_robustness --measurement ordinal
reliability-lab init --stdout --design inter_model
```

### `reliability-lab evaluate`

Evaluate a study and enforce `min_alpha` / `min_low` gates across every reported missing-data policy:

```bash
reliability-lab evaluate study.toml ratings.csv --min-alpha 0.70 --min-low 0.60 --strict --output report.json
```

### `reliability-lab compare`

Compare two configurations (`--a`, `--b`) and enforce non-inferiority, equivalence, or lower-bound gates:

```bash
reliability-lab compare study.toml ratings.parquet \
  --a condition_id=baseline --b condition_id=candidate \
  --margin 0.05 --test non_inferiority --output comparison.json
```

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | All gates pass |
| `1` | Usage, TOML configuration, schema, or I/O error |
| `2` | Threshold or comparison verdict failure |
| `3` | Thresholds pass, but `--strict` found `TraceWarning` or `CoderDependenceWarning` |

## TOML Specification

- `[study]`: `measurement`, `circumference` (or `distance_matrix`), `values`, `coders`, `design`, `missing_policies`, `abstain_as`, `inapplicable_as`, `retries`, `ratings`
- `[columns]`: `unit`, `rater`, `value`, plus optional `status`, `group`, `stratum`, `model_id`, `model_family`, `condition_id`, `run_id`, `attempt`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `cost`
- `[trace]`: `path`, `condition`, plus trace fields (`provider`, `prompt_hash`, `rubric_version`, `temperature`, `seed`, `deterministic`, `parser_version`, `candidate_order`, `request_time`, `retry_policy`)
- `[units]`: `path`, `unit`, plus covariate fields (`length`, `length_a`, `length_b`, `output_family`, `output_family_a`, `output_family_b`)
- `[bootstrap]`: `scheme`, `method`, `confidence`, `n_resamples`, `level`, `strata`, `seed`, `on_undefined`
- `[gate]`: `min_alpha`, `min_low`, `policy`, `strict`, `margin`, `test`, `a`, `b`
