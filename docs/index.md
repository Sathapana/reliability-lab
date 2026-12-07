# reliability-lab

`reliability-lab` is a Python study-design library for measuring and auditing the reliability of **LLM-as-a-judge** and **human annotation** studies, built on Krippendorff's alpha.

## Why `reliability-lab`?

- **Design-explicit inference:** Refuses silent defaults for missingness, abstentions, retries, or resampling schemes—forcing every study declaration into provenance and versioned JSON/Parquet/Markdown reports.
- **Built for LLM-as-a-judge:** Detects prompt/parser/order confounds (`TraceSidecar`), order-swap position bias, same-family correlation (`family_alpha`), length bias & self-enhancement (`UnitSidecar`), and per-attempt token/cost telemetry.
- **Paired decisions & sample-size planning:** Test non-inferiority or TOST equivalence between two judge configurations (`study.compare(..., adjust="holm")`), and plan sample sizes with CRN + isotonic/probit search (`plan_alpha`, `plan_non_inferiority`, `plan_equivalence`).
- **Companion coefficients:** Compute Gwet's AC1/AC2, Conger's/Fleiss's/Cohen's kappa, `ICC(1,1)`–`ICC(3,k)`, and G-theory variance components under the exact same study declarations.

## Next Steps

- **New to the library?** Start with the [Quickstart](quickstart.md).
- **Evaluating LLM judges?** Read the [LLM-as-a-Judge Cookbook](llm-cookbook.md).
- **Running CI quality gates?** See the [CLI & TOML Reference](cli.md).
