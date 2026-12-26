"""TOML study template generator for ``reliability-lab init``."""

from __future__ import annotations

from pathlib import Path

from reliability_lab.cli.config import _CliError

VALID_INIT_DESIGNS: tuple[str, ...] = (
    "human_panel",
    "inter_model",
    "prompt_robustness",
    "order_robustness",
    "repeatability",
    "human_llm_alignment",
)
VALID_INIT_MEASUREMENTS: tuple[str, ...] = (
    "nominal",
    "ordinal",
    "interval",
    "ratio",
    "bipolar",
    "circular",
)


def render_study_toml(
    *,
    design: str = "human_panel",
    measurement: str = "nominal",
) -> str:
    """Render a commented ``study.toml`` template for the requested design and measurement."""
    if design not in VALID_INIT_DESIGNS:
        raise _CliError(f"unknown design {design!r}; choose from {list(VALID_INIT_DESIGNS)}")
    if measurement not in VALID_INIT_MEASUREMENTS:
        raise _CliError(
            f"unknown measurement {measurement!r}; choose from {list(VALID_INIT_MEASUREMENTS)}"
        )

    if measurement == "nominal":
        values_line = '["A", "B", "C"]'
        circumference_line = ""
    elif measurement == "bipolar":
        values_line = "[-2, -1, 0, 1, 2]"
        circumference_line = ""
    elif measurement == "circular":
        values_line = "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]"
        circumference_line = (
            "circumference = 12  "
            "# period of the circular scale (e.g. 12 months, 24 hours, 360 degrees)\n"
        )
    else:
        values_line = "[1, 2, 3, 4, 5]"
        circumference_line = ""
    if design == "human_panel":
        coders_line = 'coders = ["rater_id"]'
        consensus_line = ""
        extra_cols = ""
        sidecar_block = ""
    elif design == "human_llm_alignment":
        coders_line = (
            'coders = ["model_id", "condition_id"]  '
            "# identifies LLM judges; human rows use rater_id"
        )
        consensus_line = (
            '# consensus = "consensus"  '
            "# optional human consensus rater_id (never pooled with individual humans)\n"
        )
        extra_cols = (
            'model_id = "model_id"\nmodel_family = "model_family"\ncondition_id = "condition_id"\n'
        )
        sidecar_block = (
            "\n# [trace]\n"
            '# path = "trace.csv"\n'
            '# condition = "condition_id"\n'
            '# provider = "provider"\n'
            '# prompt_hash = "prompt_hash"\n'
            '# rubric_version = "rubric_version"\n'
        )
    elif design == "inter_model":
        coders_line = 'coders = ["model_id", "condition_id"]'
        consensus_line = ""
        extra_cols = (
            'model_id = "model_id"\nmodel_family = "model_family"\ncondition_id = "condition_id"\n'
        )
        sidecar_block = (
            "\n# [trace]\n"
            '# path = "trace.csv"\n'
            '# condition = "condition_id"\n'
            '# provider = "provider"\n'
            '# prompt_hash = "prompt_hash"\n'
            '# rubric_version = "rubric_version"\n'
        )
    elif design == "repeatability":
        coders_line = 'coders = ["model_id", "condition_id", "run_id"]'
        consensus_line = ""
        extra_cols = 'model_id = "model_id"\ncondition_id = "condition_id"\nrun_id = "run_id"\n'
        sidecar_block = (
            "\n# [trace]\n"
            '# path = "trace.csv"\n'
            '# condition = "condition_id"\n'
            '# deterministic = "deterministic"\n'
        )
    elif design == "order_robustness":
        coders_line = 'coders = ["model_id", "condition_id"]'
        consensus_line = ""
        extra_cols = 'model_id = "model_id"\ncondition_id = "condition_id"\n'
        sidecar_block = (
            "\n# [trace]  # required for order_robustness (or pass --trace trace.csv)\n"
            '# path = "trace.csv"\n'
            '# condition = "condition_id"\n'
            '# candidate_order = "candidate_order"\n'
        )
    else:
        coders_line = 'coders = ["model_id", "condition_id"]'
        consensus_line = ""
        extra_cols = 'model_id = "model_id"\ncondition_id = "condition_id"\n'
        sidecar_block = (
            "\n# [trace]\n"
            '# path = "trace.csv"\n'
            '# condition = "condition_id"\n'
            '# prompt_hash = "prompt_hash"\n'
        )

    policies_line = (
        'missing_policies = ["as_missing", "as_category"]'
        if measurement == "nominal"
        else 'missing_policies = ["as_missing", "sensitivity"]'
    )

    return (
        "# reliability-lab study specification (TOML)\n"
        "# Run: reliability-lab evaluate study.toml ratings.csv --output report.json\n\n"
        "[study]\n"
        f'measurement = "{measurement}"\n'
        f"{circumference_line}"
        f"values = {values_line}\n"
        f"{coders_line}\n"
        f'design = "{design}"\n'
        f"{consensus_line}"
        f"{policies_line}\n"
        '# abstain_as = "missing"\n'
        '# inapplicable_as = "missing"\n'
        '# retries = "last"\n'
        '# ratings = "ratings.csv"\n\n'
        "[columns]\n"
        'unit = "unit_id"\n'
        'rater = "rater_id"\n'
        'value = "value"\n'
        '# status = "status"\n'
        f"{extra_cols}"
        f"{sidecar_block}\n"
        "[bootstrap]\n"
        'scheme = "units"\n'
        'method = "bca"\n'
        "confidence = 0.95\n"
        "n_resamples = 2000\n"
        "seed = 7\n\n"
        "[gate]\n"
        "min_alpha = 0.70\n"
        "min_low = 0.60\n"
        "strict = false\n"
    )


def run_init(
    path: str | Path,
    *,
    design: str = "human_panel",
    measurement: str = "nominal",
    stdout: bool = False,
    force: bool = False,
) -> int:
    """Write a commented ``study.toml`` template or print it to stdout."""
    content = render_study_toml(design=design, measurement=measurement)
    if stdout:
        print(content, end="")
        return 0
    target = Path(path)
    if target.exists() and not force:
        raise _CliError(f"{target} already exists; pass --force to overwrite or --stdout to print")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    print(f"Wrote study template to {target}")
    return 0


__all__ = ["VALID_INIT_DESIGNS", "VALID_INIT_MEASUREMENTS", "render_study_toml", "run_init"]
