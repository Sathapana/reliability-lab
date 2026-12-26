"""Unit tests for P0 CLI init/config, report Markdown, and study metrics error-key fixes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from reliability_lab import Design, DesignError, RatingFrame, ReliabilityStudy
from reliability_lab.cli import main as cli_main
from reliability_lab.cli.config import _parse_design
from reliability_lab.cli.init import VALID_INIT_DESIGNS, VALID_INIT_MEASUREMENTS


def _synthetic_ratings_for_design(
    design: str, values: list[Any], n_units: int = 30
) -> pd.DataFrame:
    """Create a minimal high-agreement synthetic table matching ``cli/init.py`` templates."""
    rows: list[dict[str, Any]] = []
    n_vals = len(values)

    def _val(u_idx: int, c_idx: int) -> Any:
        # High agreement (~0.90) with occasional controlled disagreements so BCa is defined.
        if c_idx == 0 and u_idx in (3, 17):
            return values[(u_idx + 1) % n_vals]
        return values[u_idx % n_vals]

    if design == "human_panel":
        for u in range(n_units):
            for c_idx, rater in enumerate(("r1", "r2", "r3")):
                rows.append({"unit_id": f"u{u}", "rater_id": rater, "value": _val(u, c_idx)})
    elif design == "inter_model":
        models = (("m1", "f1"), ("m2", "f2"), ("m3", "f3"))
        for u in range(n_units):
            for c_idx, (model, fam) in enumerate(models):
                rows.append(
                    {
                        "unit_id": f"u{u}",
                        "rater_id": model,
                        "value": _val(u, c_idx),
                        "model_id": model,
                        "model_family": fam,
                        "condition_id": "c1",
                    }
                )
    elif design == "repeatability":
        for u in range(n_units):
            for c_idx, run in enumerate((1, 2, 3)):
                rows.append(
                    {
                        "unit_id": f"u{u}",
                        "rater_id": f"m1_r{run}",
                        "value": _val(u, c_idx),
                        "model_id": "m1",
                        "condition_id": "c1",
                        "run_id": run,
                    }
                )
    elif design in ("prompt_robustness", "order_robustness"):
        conds = ("p1", "p2", "p3") if design == "prompt_robustness" else ("ab", "ba")
        for u in range(n_units):
            for c_idx, cond in enumerate(conds):
                rows.append(
                    {
                        "unit_id": f"u{u}",
                        "rater_id": f"m1_{cond}",
                        "value": _val(u, c_idx),
                        "model_id": "m1",
                        "condition_id": cond,
                    }
                )
    else:
        raise AssertionError(f"unhandled design {design!r}")

    return pd.DataFrame(rows)


def test_valid_init_designs_and_measurements_constants() -> None:
    assert "repeatability" in VALID_INIT_DESIGNS
    assert "repeat_run" not in VALID_INIT_DESIGNS
    assert "bipolar" in VALID_INIT_MEASUREMENTS
    assert "circular" in VALID_INIT_MEASUREMENTS


@pytest.mark.parametrize("design", [d for d in VALID_INIT_DESIGNS if d != "human_llm_alignment"])
def test_cli_init_evaluate_roundtrip_all_designs(design: str, tmp_path: Path) -> None:
    toml_path = tmp_path / f"{design}.toml"
    csv_path = tmp_path / f"{design}.csv"
    out_json = tmp_path / f"{design}_report.json"

    assert cli_main(["init", str(toml_path), "--design", design]) == 0
    toml_text = toml_path.read_text(encoding="utf-8")
    assert f'design = "{design}"' in toml_text

    df = _synthetic_ratings_for_design(design, ["A", "B", "C"])
    df.to_csv(csv_path, index=False)

    cli_args = ["evaluate", str(toml_path), str(csv_path), "--output", str(out_json)]
    if design == "order_robustness":
        trace_path = tmp_path / "trace.csv"
        pd.DataFrame(
            [
                {"condition_id": "ab", "candidate_order": "A,B"},
                {"condition_id": "ba", "candidate_order": "B,A"},
            ]
        ).to_csv(trace_path, index=False)
        cli_args.extend(["--trace", str(trace_path)])

    exit_code = cli_main(cli_args)
    assert exit_code == 0

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == "reliability-lab/alpha-result"
    assert payload["design"] == design
    assert payload["estimates"]["as_missing"]["alpha"] >= 0.70
    assert payload["gate"]["passed"] is True
    assert payload["gate"]["exit_code"] == 0


@pytest.mark.parametrize(
    ("measurement", "values"),
    [
        ("nominal", ["A", "B", "C"]),
        ("ordinal", [1, 2, 3, 4, 5]),
        ("interval", [1, 2, 3, 4, 5]),
        ("ratio", [1, 2, 3, 4, 5]),
        ("bipolar", [-2, -1, 0, 1, 2]),
        ("circular", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
    ],
)
def test_cli_init_evaluate_roundtrip_all_measurements(
    measurement: str,
    values: list[Any],
    tmp_path: Path,
) -> None:
    assert measurement in VALID_INIT_MEASUREMENTS
    toml_path = tmp_path / f"{measurement}.toml"
    csv_path = tmp_path / f"{measurement}.csv"
    out_json = tmp_path / f"{measurement}_report.json"

    assert cli_main(["init", str(toml_path), "--measurement", measurement]) == 0
    toml_text = toml_path.read_text(encoding="utf-8")
    assert f'measurement = "{measurement}"' in toml_text
    if measurement == "circular":
        assert "circumference = 12" in toml_text

    df = _synthetic_ratings_for_design("human_panel", values)
    df.to_csv(csv_path, index=False)

    exit_code = cli_main(["evaluate", str(toml_path), str(csv_path), "--output", str(out_json)])
    assert exit_code == 0

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["gate"]["passed"] is True
    assert payload["estimates"]["as_missing"]["alpha"] >= 0.70


def test_legacy_repeat_run_design_alias_warns_and_evaluates(tmp_path: Path) -> None:
    with pytest.warns(DeprecationWarning, match="repeat_run.*repeatability"):
        assert _parse_design("repeat_run") is Design.REPEATABILITY

    csv_path = tmp_path / "repeat.csv"
    _synthetic_ratings_for_design("repeatability", ["A", "B", "C"]).to_csv(csv_path, index=False)
    toml_path = tmp_path / "legacy.toml"
    toml_path.write_text(
        """
[study]
measurement = "nominal"
values = ["A", "B", "C"]
coders = ["model_id", "condition_id", "run_id"]
design = "repeat_run"
ratings = "repeat.csv"

[columns]
unit = "unit_id"
rater = "rater_id"
value = "value"
model_id = "model_id"
condition_id = "condition_id"
run_id = "run_id"
""".lstrip(),
        encoding="utf-8",
    )
    out_json = tmp_path / "legacy_report.json"
    assert cli_main(["evaluate", str(toml_path), "--output", str(out_json)]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["design"] == "repeatability"


def test_alpha_result_to_markdown_reports_actual_coder_count() -> None:
    models = [(f"m{i}", f"f{i}") for i in range(1, 6)]
    rows = [
        {
            "unit_id": f"u{u}",
            "rater_id": m,
            "value": (u % 3) + 1 if not (u == 0 and m == "m1") else 2,
            "model_id": m,
            "model_family": fam,
            "condition_id": "c1",
        }
        for u in range(12)
        for m, fam in models
    ]
    rf = RatingFrame.from_long(
        pd.DataFrame(rows),
        model_id="model_id",
        model_family="model_family",
        condition_id="condition_id",
    )
    study = ReliabilityStudy(
        rf,
        measurement="nominal",
        values=[1, 2, 3],
        coders="model_id",
        design="inter_model",
    )
    res = study.alpha()
    assert res.coders == ("model_id",)
    assert res.coverage.n_coders == 5

    md = res.to_markdown()
    assert "- **coders:** `5`" in md
    assert "- **coders:** `1`" not in md
    assert "- **units:** `12`" in md
    assert "| estimate |" in md


def _multi_config_study(design: str) -> ReliabilityStudy:
    if design == "repeatability":
        rows = [
            {
                "unit_id": f"u{u}",
                "rater_id": f"{m}_{cond}_r{run}",
                "value": ((u + run) % 3) + 1,
                "model_id": m,
                "condition_id": cond,
                "run_id": run,
            }
            for u in range(8)
            for m, cond in (("m1", "p1"), ("m1", "p2"))
            for run in (1, 2)
        ]
        coders: list[str] = ["run_id"]
    elif design == "prompt_robustness":
        rows = [
            {
                "unit_id": f"u{u}",
                "rater_id": f"{m}_{cond}",
                "value": ((u + idx) % 3) + 1,
                "model_id": m,
                "condition_id": cond,
            }
            for u in range(8)
            for m in ("m1", "m2")
            for idx, cond in enumerate(("p1", "p2"))
        ]
        coders = ["condition_id"]
    else:
        raise AssertionError(f"unsupported design {design!r}")

    rf = RatingFrame.from_long(
        pd.DataFrame(rows),
        model_id="model_id",
        condition_id="condition_id",
        run_id="run_id" if design == "repeatability" else None,
    )
    return ReliabilityStudy(
        rf,
        measurement="interval",
        values=[1, 2, 3],
        coders=coders,
        design=design,
    )


@pytest.mark.parametrize(
    ("design", "expected_keys"),
    [
        ("repeatability", "model_id, condition_id"),
        ("prompt_robustness", "model_id"),
    ],
)
@pytest.mark.parametrize("method_name", ["gwet", "kappa", "icc", "g_theory"])
def test_companion_metrics_multi_configuration_error_names_column_keys(
    design: str,
    expected_keys: str,
    method_name: str,
) -> None:
    study = _multi_config_study(design)
    method = getattr(study, method_name)

    with pytest.raises(DesignError) as exc_info:
        method()

    msg = str(exc_info.value)
    assert f"configurations ({expected_keys}:" in msg
    assert re.search(r"configurations \(m1", msg) is None
    assert re.search(r"configurations \(p1", msg) is None
