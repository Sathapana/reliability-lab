"""Golden SCHEMA_VERSION = 1 regression tests for all 9 Result types."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from reliability_lab import (
    RatingFrame,
    ReliabilityStudy,
    plan_krippendorff,
    simulate_ratings,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
VOLATILE_PROVENANCE_KEYS = {"versions", "platform", "timestamp"}


def _build_all_results() -> dict[str, Any]:
    wide = pd.DataFrame(
        {"r1": [1, 2, 3, 1, 2, 3], "r2": [1, 2, 3, 2, 2, 3], "r3": [1, 2, 3, 1, 3, 3]},
        index=[f"u{i}" for i in range(6)],
    )
    rf = RatingFrame.from_wide(wide)
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3],
        coders="rater_id",
        design="human_panel",
    )
    alpha_res = study.alpha()
    boot_res = alpha_res.bootstrap(scheme="units", n_resamples=30, random_state=7)
    jack_res = alpha_res.coder_jackknife()
    gwet_res = study.gwet()
    kappa_res = study.kappa()
    icc_res = study.icc()
    gt_res = study.g_theory(k=[1, 2])
    plan_res = plan_krippendorff(alpha_min=0.80, smallest_prevalence=0.25)

    rf_a = simulate_ratings("nominal", [1, 2, 3], n_units=20, n_coders=3, alpha=0.8, random_state=1)
    rf_b = simulate_ratings("nominal", [1, 2, 3], n_units=20, n_coders=3, alpha=0.8, random_state=2)
    df_cmp = pd.concat(
        [
            rf_a.to_frame().assign(condition_id="a", model_id="m1"),
            rf_b.to_frame().assign(condition_id="b", model_id="m1"),
        ],
        ignore_index=True,
    )
    rf_cmp = RatingFrame.from_long(df_cmp, condition_id="condition_id", model_id="model_id")
    cmp_study = ReliabilityStudy(
        rf_cmp,
        measurement="nominal",
        values=[1, 2, 3],
        coders=["rater_id", "condition_id"],
        design="prompt_robustness",
    )
    cmp_res = cmp_study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        margin=0.05,
        test="non_inferiority",
        n_resamples=30,
        random_state=7,
    )
    return {
        "alpha": alpha_res,
        "bootstrap": boot_res,
        "comparison": cmp_res,
        "jackknife": jack_res,
        "gwet": gwet_res,
        "kappa": kappa_res,
        "icc": icc_res,
        "g_theory": gt_res,
        "plan": plan_res,
    }


def _normalize_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: "<volatile>" if k in VOLATILE_PROVENANCE_KEYS else _normalize_keys(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_normalize_keys(v) for v in obj]
    return type(obj).__name__


@pytest.mark.parametrize(
    "name",
    ["alpha", "bootstrap", "comparison", "jackknife", "gwet", "kappa", "icc", "g_theory", "plan"],
)
def test_golden_schema_v1_json_contract(name: str) -> None:
    results = _build_all_results()
    res = results[name]
    live_text = res.to_json()
    live_payload = json.loads(live_text)
    golden_path = FIXTURES_DIR / f"{name}.json"
    golden_payload = json.loads(golden_path.read_text(encoding="utf-8"))

    assert live_payload["schema_version"] == 1
    assert live_payload["schema"] == golden_payload["schema"]
    assert set(live_payload.keys()) == set(golden_payload.keys())
    assert _normalize_keys(live_payload) == _normalize_keys(golden_payload)


def test_golden_parquet_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    results = _build_all_results()
    for name, res in results.items():
        out_dir = res.to_parquet(tmp_path / name)
        assert (out_dir / "result.json").exists()
        payload = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
        assert payload["schema_version"] == 1
