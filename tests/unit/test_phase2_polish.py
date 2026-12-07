"""Tests for Phase 2 statistical polish and schema cleanup."""

from __future__ import annotations

import json
import math

import pytest

from reliability_lab import (
    DesignError,
    RatingFrame,
    ReliabilityStudy,
    adjust_p_values,
    plan_equivalence,
    simulate_ratings,
)


def test_adjust_p_values_holm_and_fdr_bh() -> None:
    raw = {"a": 0.01, "b": 0.04, "c": 0.03, "d": math.nan}
    holm = adjust_p_values(raw, "holm")
    assert holm["a"] == pytest.approx(0.03)
    assert holm["c"] == pytest.approx(0.06)
    assert holm["b"] == pytest.approx(0.06)
    assert math.isnan(holm["d"])

    bh = adjust_p_values([0.01, 0.04, 0.03], "fdr_bh")
    assert bh[0] == pytest.approx(0.03)
    assert bh[2] == pytest.approx(0.04)
    assert bh[1] == pytest.approx(0.04)

    with pytest.raises(DesignError, match="adjust"):
        adjust_p_values([0.05], "bonferroni")  # type: ignore[call-overload]


def test_compare_multiplicity_adjustment_and_no_experimental_field() -> None:
    rf_a = simulate_ratings(
        "nominal", [1, 2, 3], n_units=40, n_coders=3, alpha=0.80, failures=0.1, random_state=1
    )
    rf_b = simulate_ratings(
        "nominal", [1, 2, 3], n_units=40, n_coders=3, alpha=0.78, failures=0.1, random_state=2
    )
    df_a = rf_a.to_frame().assign(condition_id="a", model_id="m1")
    df_b = rf_b.to_frame().assign(condition_id="b", model_id="m1")
    import pandas as pd

    combined = RatingFrame.from_long(
        pd.concat([df_a, df_b], ignore_index=True),
        unit="unit_id",
        rater="rater_id",
        value="value",
        status="status",
        condition_id="condition_id",
        model_id="model_id",
    )
    study = ReliabilityStudy(
        combined,
        measurement="nominal",
        values=[1, 2, 3],
        coders=["rater_id", "condition_id"],
        design="prompt_robustness",
        missing_policies=["as_missing", "as_category"],
    )
    diff = study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        margin=0.05,
        test="non_inferiority",
        adjust="holm",
        n_resamples=100,
        random_state=7,
    )
    assert diff.p_adjust == "holm"
    assert set(diff.adjusted_p_values) == {"as_missing", "as_category"}
    assert diff.adjusted_p_values["as_missing"] >= diff.p_values["as_missing"]
    assert "p_value_adjusted" in diff.to_frame().columns
    assert "p_adj" in diff.summary()
    payload = json.loads(diff.to_json())
    assert payload["p_adjust"] == "holm"
    assert "experimental" not in payload["arm_a"]


def test_plan_equivalence_smoke() -> None:
    plan = plan_equivalence(
        "nominal",
        [1, 2, 3],
        n_coders=3,
        alpha=0.82,
        margin=0.12,
        power=0.70,
        confidence=0.90,
        method="percentile",
        n_sim=20,
        n_resamples=40,
        max_units=400,
        random_state=11,
    )
    assert plan.goal == "equivalence"
    assert plan.confidence == pytest.approx(0.90)
    assert plan.significance == pytest.approx(0.05)
    assert 4 <= plan.n_units <= 400
    assert "TOST" in " ".join(plan.notes)

    with pytest.raises(DesignError, match="strictly less than margin"):
        plan_equivalence(
            "nominal",
            [1, 2, 3],
            n_coders=3,
            alpha=0.80,
            alpha_b=0.70,
            margin=0.05,
        )
