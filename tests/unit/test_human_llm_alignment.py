"""Tests for design='human_llm_alignment' and paired alignment bootstrap inference."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from reliability_lab import (
    BootstrapWarning,
    CoderDependenceWarning,
    CoderSpec,
    Design,
    DesignError,
    RatingFrame,
    ReliabilityStudy,
    circular,
)
from reliability_lab.alignment import AlignmentBootstrapResult, AlignmentResult
from reliability_lab.alpha import compute_alpha
from reliability_lab.design import alignment_coder_labels, resolve_alignment_llm_coders
from reliability_lab.inference import (
    ClusterPlan,
    bca_interval,
    bca_weights,
    draw_weights,
    percentile_interval,
)


def _mixed_ordinal_df(*, with_consensus: bool = False, with_groups: bool = False) -> pd.DataFrame:
    """Provider-neutral mixed human-LLM panel on 12 units (4-point ordinal scale 1..4)."""
    # 3 human annotators (h1, h2, h3), 2 LLM configs (judge_a | p1, judge_b | p1),
    # optional consensus rater ("cons").
    human_scores: dict[str, list[int]] = {
        "h1": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1],
        "h2": [1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 3, 1],
        "h3": [1, 1, 2, 3, 2, 3, 2, 3, 4, 3, 4, 2],
    }
    consensus_scores = [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1]
    llm_scores: dict[tuple[str, str, str], list[int]] = {
        ("judge_a", "fam_a", "p1"): [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 2],  # high agreement
        ("judge_b", "fam_b", "p1"): [2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2],  # shifted upward
    }
    rows: list[dict[str, Any]] = []
    for u in range(12):
        unit = f"u{u:02d}"
        grp = f"g{u // 3}"
        strat = "even" if (u // 3) % 2 == 0 else "odd"
        for h, vals in human_scores.items():
            row: dict[str, Any] = {
                "unit_id": unit,
                "rater_id": h,
                "value": vals[u],
                "status": "observed",
                "model_id": None,
                "model_family": None,
                "condition_id": None,
            }
            if with_groups:
                row["group_id"] = grp
                row["stratum"] = strat
            rows.append(row)
        if with_consensus:
            row = {
                "unit_id": unit,
                "rater_id": "cons",
                "value": consensus_scores[u],
                "status": "observed",
                "model_id": None,
                "model_family": None,
                "condition_id": None,
            }
            if with_groups:
                row["group_id"] = grp
                row["stratum"] = strat
            rows.append(row)
        for (model, fam, cond), vals in llm_scores.items():
            row = {
                "unit_id": unit,
                "rater_id": f"{model}:{cond}",
                "value": vals[u],
                "status": "observed",
                "model_id": model,
                "model_family": fam,
                "condition_id": cond,
            }
            if with_groups:
                row["group_id"] = grp
                row["stratum"] = strat
            rows.append(row)
    return pd.DataFrame(rows)


def _to_rf(df: pd.DataFrame, *, with_groups: bool = False) -> RatingFrame:
    kwargs: dict[str, Any] = {
        "unit": "unit_id",
        "rater": "rater_id",
        "value": "value",
        "status": "status",
        "model_id": "model_id",
        "model_family": "model_family",
        "condition_id": "condition_id",
    }
    if with_groups:
        kwargs["group"] = "group_id"
        kwargs["stratum"] = "stratum"
    return RatingFrame.from_long(df, **kwargs)


def _pair_alpha_standalone(
    df: pd.DataFrame,
    mask_a: pd.Series[bool],
    mask_b: pd.Series[bool],
    *,
    measurement: str,
    values: list[Any],
    missing_policies: list[str] | None = None,
    abstain_as: Any = None,
) -> dict[str, float]:
    sub = df[mask_a | mask_b].copy()
    sub["pair_coder"] = np.where(mask_a[mask_a | mask_b].to_numpy(), "A", "B")
    rf = RatingFrame.from_long(
        sub, unit="unit_id", rater="pair_coder", value="value", status="status"
    )
    st = ReliabilityStudy(
        rf,
        measurement=measurement,
        values=values,
        coders="rater_id",
        design="human_panel",
        missing_policies=missing_policies,  # type: ignore[arg-type]
        abstain_as=abstain_as,
    )
    res = st.alpha()
    return {k: v.alpha for k, v in res.estimates.items()}


# -- design validation and non-pooling -------------------------------------------


def test_design_helpers_and_validation() -> None:
    df = _mixed_ordinal_df(with_consensus=True)
    rf = _to_rf(df)

    # Default LLM coders resolves to ["model_id", "condition_id"]
    spec = resolve_alignment_llm_coders(rf, None)
    assert spec == CoderSpec(["model_id", "condition_id"])

    # Explicit LLM coders
    assert resolve_alignment_llm_coders(rf, CoderSpec("model_id")) == CoderSpec("model_id")

    # Undeclared explicit field raises DesignError
    with pytest.raises(DesignError, match="not mapped"):
        resolve_alignment_llm_coders(rf, CoderSpec("run_id"))

    # Disjoint role masks
    labels, h_mask, c_mask, l_mask = alignment_coder_labels(rf, None, consensus="cons")
    assert not (h_mask & c_mask).any()
    assert not (h_mask & l_mask).any()
    assert not (c_mask & l_mask).any()
    assert (h_mask | c_mask | l_mask).all()
    assert set(labels[h_mask]) == {"h1", "h2", "h3"}
    assert set(labels[c_mask]) == {"cons"}
    assert set(labels[l_mask]) == {"judge_a | p1", "judge_b | p1"}

    # Missing consensus rater raises DesignError
    with pytest.raises(DesignError, match="matched no non-LLM rows"):
        alignment_coder_labels(rf, None, consensus="does_not_exist")

    # Label collision between human rater_id and LLM label raises DesignError
    bad_df = df.copy()
    bad_df.loc[bad_df["rater_id"] == "h1", "rater_id"] = "judge_a"
    bad_rf = _to_rf(bad_df)
    with pytest.raises(DesignError, match="collide"):
        alignment_coder_labels(bad_rf, CoderSpec("model_id"))


def test_design_refuses_single_kind_and_pooling() -> None:
    df = _mixed_ordinal_df()
    rf = _to_rf(df)

    # Human-only refused by human_llm_alignment
    human_only = _to_rf(df[df["model_id"].isna()].copy())
    with pytest.raises(DesignError, match="needs LLM rows"):
        ReliabilityStudy(
            human_only,
            measurement="ordinal",
            values=[1, 2, 3, 4],
            design="human_llm_alignment",
        )

    # LLM-only refused by human_llm_alignment
    llm_only = _to_rf(df[df["model_id"].notna()].copy())
    with pytest.raises(DesignError, match="needs human or consensus rows"):
        ReliabilityStudy(
            llm_only,
            measurement="ordinal",
            values=[1, 2, 3, 4],
            design="human_llm_alignment",
        )

    # Mixed panel under human_llm_alignment refuses study.alpha() (never pools!)
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
    )
    assert study.design is Design.HUMAN_LLM_ALIGNMENT
    with pytest.raises(DesignError, match=r"study\.alignment"):
        study.alpha()

    # Non-alignment study refuses study.alignment()
    h_study = ReliabilityStudy(
        human_only,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        coders="rater_id",
        design="human_panel",
    )
    with pytest.raises(DesignError, match="human_llm_alignment"):
        h_study.alignment()


def test_dependence_warning_for_shared_llm_family() -> None:
    df = _mixed_ordinal_df()
    df.loc[df["model_id"].notna(), "model_family"] = "same_family"
    rf = _to_rf(df)
    with pytest.warns(CoderDependenceWarning, match="share model family"):
        study = ReliabilityStudy(
            rf, measurement="ordinal", values=[1, 2, 3, 4], design="human_llm_alignment"
        )
    res = study.alignment()
    assert any(w.category == "CoderDependenceWarning" for w in res.warnings)


# -- exact hand-checked values (without and with consensus) ----------------------


def test_exact_alignment_values_without_and_with_consensus() -> None:
    df = _mixed_ordinal_df(with_consensus=True)
    rf_no_cons = _to_rf(df[df["rater_id"] != "cons"].copy())
    rf_cons = _to_rf(df)

    study_no = ReliabilityStudy(
        rf_no_cons,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
    )
    res_no = study_no.alignment()
    assert isinstance(res_no, AlignmentResult)
    assert res_no.consensus_coder is None
    assert res_no.consensus_alignment is None
    assert res_no.consensus_confusion is None

    study_yes = ReliabilityStudy(
        rf_cons,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
    )
    res_yes = study_yes.alignment()
    assert res_yes.consensus_coder == "cons"
    assert res_yes.human_coders == ("h1", "h2", "h3")
    assert res_yes.llm_coders == ("judge_a | p1", "judge_b | p1")

    # 1. Human alpha excludes consensus and LLMs, matching standalone HUMAN_PANEL
    h_df = df[df["rater_id"].isin(["h1", "h2", "h3"])].copy()
    h_standalone = ReliabilityStudy(
        RatingFrame.from_long(
            h_df, unit="unit_id", rater="rater_id", value="value", status="status"
        ),
        measurement="ordinal",
        values=[1, 2, 3, 4],
        coders="rater_id",
        design="human_panel",
    ).alpha()
    assert res_no.human_alpha is not None
    assert res_yes.human_alpha is not None
    assert res_no.human_alpha.alpha == pytest.approx(h_standalone.alpha, abs=1e-12)
    assert res_yes.human_alpha.alpha == pytest.approx(h_standalone.alpha, abs=1e-12)

    # 2. LLM alpha matches standalone INTER_MODEL
    l_df = df[df["model_id"].notna()].copy()
    l_standalone = ReliabilityStudy(
        _to_rf(l_df),
        measurement="ordinal",
        values=[1, 2, 3, 4],
        coders=["model_id", "condition_id"],
        design="inter_model",
    ).alpha()
    assert res_yes.llm_alpha is not None
    assert res_yes.llm_alpha.alpha == pytest.approx(l_standalone.alpha, abs=1e-12)

    # 3. Human pairwise alphas match standalone 2-coder panels
    hh_expected: list[float] = []
    for ha, hb in itertools.combinations(["h1", "h2", "h3"], 2):
        a_val = _pair_alpha_standalone(
            df,
            df["rater_id"] == ha,
            df["rater_id"] == hb,
            measurement="ordinal",
            values=[1, 2, 3, 4],
        )["as_missing"]
        hh_expected.append(a_val)
        row = res_yes.human_pairs[
            (res_yes.human_pairs["estimate"] == "as_missing")
            & (res_yes.human_pairs["human_a"] == ha)
            & (res_yes.human_pairs["human_b"] == hb)
        ]
        assert len(row) == 1
        assert float(row["alpha"].iloc[0]) == pytest.approx(a_val, abs=1e-12)

    mean_hh = sum(hh_expected) / len(hh_expected)
    assert res_yes.human_pairwise["as_missing"] == pytest.approx(mean_hh, abs=1e-12)
    assert res_no.human_pairwise["as_missing"] == pytest.approx(mean_hh, abs=1e-12)

    # 4. Averaged LLM-human alignment, gap, and mean_shift
    for model_id, llm_label in (("judge_a", "judge_a | p1"), ("judge_b", "judge_b | p1")):
        lh_alphas: list[float] = []
        lh_shifts: list[float] = []
        for h in ("h1", "h2", "h3"):
            a_val = _pair_alpha_standalone(
                df,
                df["model_id"] == model_id,
                df["rater_id"] == h,
                measurement="ordinal",
                values=[1, 2, 3, 4],
            )["as_missing"]
            lh_alphas.append(a_val)
            l_vals = df.loc[df["model_id"] == model_id, "value"].to_numpy(dtype=float)
            h_vals = df.loc[df["rater_id"] == h, "value"].to_numpy(dtype=float)
            lh_shifts.append(float(np.mean(l_vals - h_vals)))

        avg_row = res_yes.averaged_alignment[
            (res_yes.averaged_alignment["estimate"] == "as_missing")
            & (res_yes.averaged_alignment["llm_coder"] == llm_label)
        ]
        assert len(avg_row) == 1
        expected_lh = sum(lh_alphas) / len(lh_alphas)
        expected_shift = sum(lh_shifts) / len(lh_shifts)
        assert float(avg_row["alpha_llm_human"].iloc[0]) == pytest.approx(expected_lh, abs=1e-12)
        assert float(avg_row["alpha_human_human"].iloc[0]) == pytest.approx(mean_hh, abs=1e-12)
        assert float(avg_row["alignment_gap"].iloc[0]) == pytest.approx(
            expected_lh - mean_hh, abs=1e-12
        )
        assert float(avg_row["mean_shift"].iloc[0]) == pytest.approx(expected_shift, abs=1e-12)
        assert int(avg_row["n_humans"].iloc[0]) == 3
        assert int(avg_row["n_pairs_defined"].iloc[0]) == 3

    # judge_b is shifted upward relative to humans
    jb_shift = float(
        res_yes.averaged_alignment.loc[
            (res_yes.averaged_alignment["estimate"] == "as_missing")
            & (res_yes.averaged_alignment["llm_coder"] == "judge_b | p1"),
            "mean_shift",
        ].iloc[0]
    )
    assert jb_shift > 0.5

    # 5. Consensus alignment: LLM vs consensus only (never human vs consensus!)
    assert res_yes.consensus_alignment is not None
    assert set(res_yes.consensus_alignment["llm_coder"]) == {"judge_a | p1", "judge_b | p1"}
    for h in ("h1", "h2", "h3"):
        assert h not in set(res_yes.consensus_alignment["llm_coder"])
    # judge_a and judge_b consensus alphas match standalone 2-coder panels
    for model_id, llm_label in (("judge_a", "judge_a | p1"), ("judge_b", "judge_b | p1")):
        c_expected = _pair_alpha_standalone(
            df,
            df["model_id"] == model_id,
            df["rater_id"] == "cons",
            measurement="ordinal",
            values=[1, 2, 3, 4],
        )["as_missing"]
        c_row = res_yes.consensus_alignment[
            (res_yes.consensus_alignment["estimate"] == "as_missing")
            & (res_yes.consensus_alignment["llm_coder"] == llm_label)
        ]
        assert float(c_row["alpha_consensus"].iloc[0]) == pytest.approx(c_expected, abs=1e-12)
        assert int(c_row["n_shared_units"].iloc[0]) == 12
        l_vals = df.loc[df["model_id"] == model_id, "value"].to_numpy(dtype=float)
        c_vals = df.loc[df["rater_id"] == "cons", "value"].to_numpy(dtype=float)
        assert float(c_row["mean_shift"].iloc[0]) == pytest.approx(
            float(np.mean(l_vals - c_vals)), abs=1e-12
        )


def test_consensus_only_and_single_human_edge_cases() -> None:
    df = _mixed_ordinal_df(with_consensus=True)

    # Consensus-only (no individual human coders, 1 LLM)
    cons_only = df[(df["rater_id"] == "cons") | (df["model_id"] == "judge_b")].copy()
    study_co = ReliabilityStudy(
        _to_rf(cons_only),
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
    )
    res_co = study_co.alignment()
    assert res_co.human_alpha is None
    assert res_co.llm_alpha is None
    assert res_co.human_coders == ()
    assert res_co.averaged_alignment.empty
    assert res_co.consensus_alignment is not None
    assert len(res_co.consensus_alignment) == 3  # as_missing + sensitivity_pessimistic/optimistic
    boot_co = res_co.bootstrap(n_resamples=40, random_state=7)
    assert ("as_missing", "judge_b | p1") in boot_co.consensus
    assert boot_co.alignment_gap == {}
    with pytest.raises(DesignError, match="at least two human coders"):
        res_co.bootstrap(n_resamples=20, margin=0.05, test="non_inferiority")

    # Single human + single LLM
    one_each = df[(df["rater_id"] == "h1") | (df["model_id"] == "judge_b")].copy()
    study_1 = ReliabilityStudy(
        _to_rf(one_each),
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
    )
    res_1 = study_1.alignment()
    assert res_1.human_alpha is None
    assert res_1.llm_alpha is None
    assert math.isnan(res_1.human_pairwise["as_missing"])
    row = res_1.averaged_alignment[res_1.averaged_alignment["estimate"] == "as_missing"].iloc[0]
    assert math.isfinite(float(row["alpha_llm_human"]))
    assert math.isnan(float(row["alignment_gap"]))


# -- status-aware confusion table & missing-data policies ------------------------


def test_status_aware_confusion_and_missing_policies() -> None:
    rows = [
        # 6 units, 2 humans (h1, h2), 1 consensus (cons), 1 LLM (gpt | v1)
        # Unit u0: h1=A, h2=A, cons=A, llm=A
        ("u0", "h1", "A", "observed", None, None),
        ("u0", "h2", "A", "observed", None, None),
        ("u0", "cons", "A", "observed", None, None),
        ("u0", "gpt", "A", "observed", "gpt", "v1"),
        # Unit u1: h1=A, h2=B, cons=A, llm=abstained
        ("u1", "h1", "A", "observed", None, None),
        ("u1", "h2", "B", "observed", None, None),
        ("u1", "cons", "A", "observed", None, None),
        ("u1", "gpt", None, "abstained", "gpt", "v1"),
        # Unit u2: h1=B, h2=B, cons=B, llm=parse_error
        ("u2", "h1", "B", "observed", None, None),
        ("u2", "h2", "B", "observed", None, None),
        ("u2", "cons", "B", "observed", None, None),
        ("u2", "gpt", None, "parse_error", "gpt", "v1"),
        # Unit u3: h1=B, h2=C, cons=B, llm=C
        ("u3", "h1", "B", "observed", None, None),
        ("u3", "h2", "C", "observed", None, None),
        ("u3", "cons", "B", "observed", None, None),
        ("u3", "gpt", "C", "observed", "gpt", "v1"),
        # Unit u4: h1=C, h2=C, cons=C, llm=C
        ("u4", "h1", "C", "observed", None, None),
        ("u4", "h2", "C", "observed", None, None),
        ("u4", "cons", "C", "observed", None, None),
        ("u4", "gpt", "C", "observed", "gpt", "v1"),
        # Unit u5: h1=C, h2=A, cons=C, llm=B
        ("u5", "h1", "C", "observed", None, None),
        ("u5", "h2", "A", "observed", None, None),
        ("u5", "cons", "C", "observed", None, None),
        ("u5", "gpt", "B", "observed", "gpt", "v1"),
    ]
    df = pd.DataFrame(rows, columns=["unit_id", "rater_id", "value", "status", "model_id", "cond"])
    rf = RatingFrame.from_long(
        df,
        unit="unit_id",
        rater="rater_id",
        value="value",
        status="status",
        model_id="model_id",
        condition_id="cond",
    )
    study = ReliabilityStudy(
        rf,
        measurement="nominal",
        values=["A", "B", "C"],
        design="human_llm_alignment",
        consensus="cons",
        abstain_as="missing",
        missing_policies=["as_missing", "as_category", "sensitivity"],
    )
    res = study.alignment()

    # Nominal scale -> mean_shift is NaN
    assert res.averaged_alignment["mean_shift"].isna().all()
    assert res.consensus_alignment is not None
    assert res.consensus_alignment["mean_shift"].isna().all()

    # Status-aware confusion vs human coders
    conf = res.confusion["gpt | v1"]
    assert list(conf.index) == ["A", "B", "C"]
    # Only present non-observed statuses (abstained, parse_error) are included
    assert list(conf.columns) == ["A", "B", "C", "abstained", "parse_error"]
    # Unit u0: (A, A) x2; u1: (A, abstained), (B, abstained); u2: (B, parse_error) x2;
    # u3: (B, C), (C, C); u4: (C, C) x2; u5: (C, B), (A, B)
    assert conf["A"]["A"] == 2
    assert conf["B"]["A"] == 1
    assert conf["abstained"]["A"] == 1
    assert conf["abstained"]["B"] == 1
    assert conf["parse_error"]["B"] == 2
    assert conf["C"]["B"] == 1
    assert conf["C"]["C"] == 3
    assert conf["B"]["C"] == 1

    # Status-aware confusion vs consensus
    assert res.consensus_confusion is not None
    cconf = res.consensus_confusion["gpt | v1"]
    assert list(cconf.columns) == ["A", "B", "C", "abstained", "parse_error"]
    assert cconf["A"]["A"] == 1
    assert cconf["abstained"]["A"] == 1
    assert cconf["parse_error"]["B"] == 1
    assert cconf["C"]["B"] == 1
    assert cconf["C"]["C"] == 1
    assert cconf["B"]["C"] == 1

    # All 4 policies match standalone 2-coder panels for (gpt | v1, cons)
    standalone_cons = _pair_alpha_standalone(
        df,
        df["model_id"] == "gpt",
        df["rater_id"] == "cons",
        measurement="nominal",
        values=["A", "B", "C"],
        missing_policies=["as_missing", "as_category", "sensitivity"],
        abstain_as="missing",
    )
    for est_name, expected_alpha in standalone_cons.items():
        actual = float(
            res.consensus_alignment.loc[
                res.consensus_alignment["estimate"] == est_name, "alpha_consensus"
            ].iloc[0]
        )
        assert actual == pytest.approx(expected_alpha, abs=1e-12)


def test_mean_shift_for_circular_and_string_ordinal_is_nan() -> None:
    # Circular scale -> mean_shift is NaN
    df_circ = _mixed_ordinal_df()
    rf_circ = _to_rf(df_circ)
    res_circ = ReliabilityStudy(
        rf_circ,
        measurement=circular(24),
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
    ).alignment()
    assert res_circ.averaged_alignment["mean_shift"].isna().all()

    # Ordinal with non-numeric string values -> mean_shift is NaN
    mapping = {1: "low", 2: "med", 3: "high", 4: "top"}
    df_str = _mixed_ordinal_df()
    df_str["value"] = df_str["value"].map(mapping)
    res_str = ReliabilityStudy(
        _to_rf(df_str),
        measurement="ordinal",
        values=["low", "med", "high", "top"],
        design="human_llm_alignment",
    ).alignment()
    assert res_str.averaged_alignment["mean_shift"].isna().all()


# -- paired bootstrap naive-loop parity ------------------------------------------


def _naive_pair_alpha(
    unit_codes: np.ndarray[Any, Any],
    val_codes: np.ndarray[Any, Any],
    weights_per_unit: np.ndarray[Any, Any],
    values: tuple[Any, ...],
    distance: Any,
) -> float:
    """Naive explicit unit-duplication alpha for one replicate."""
    rep_units: list[int] = []
    rep_vals: list[int] = []
    next_u = 0
    for u, mult in enumerate(weights_per_unit):
        if mult <= 0:
            continue
        mask = unit_codes == u
        u_vals = val_codes[mask]
        if len(u_vals) == 0:
            continue
        for _ in range(int(mult)):
            for v in u_vals:
                rep_units.append(next_u)
                rep_vals.append(int(v))
            next_u += 1
    if next_u == 0:
        return math.nan
    comp = compute_alpha(
        np.asarray(rep_units, dtype=np.intp),
        np.asarray(rep_vals, dtype=np.intp),
        next_u,
        values,
        distance,
    )
    return comp.components.alpha


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_paired_bootstrap_matches_naive_loop(method: str) -> None:
    df = _mixed_ordinal_df(with_consensus=True)
    rf = _to_rf(df)
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
        missing_policies=["as_missing"],
    )
    res = study.alignment()
    seed = 12345
    n_resamples = 80
    boot = res.bootstrap(
        n_resamples=n_resamples,
        confidence=0.90,
        method=method,  # type: ignore[arg-type]
        random_state=seed,
        margin=0.10,
        test="non_inferiority",
        adjust="holm",
    )
    assert isinstance(boot, AlignmentBootstrapResult)

    # Reconstruct exact same cluster weights used by bootstrap
    n_units = len(study._unit_labels)
    plan = ClusterPlan(
        level="unit",
        labels=pd.Index(study._unit_labels, dtype=object),
        cluster_of_unit=np.arange(n_units, dtype=np.intp),
        stratum_of_cluster=None,
    )
    weights = (
        draw_weights(np.random.default_rng(seed), plan, n_resamples)
        if method == "percentile"
        else bca_weights(seed, n_units, n_resamples)
    )

    unit_codes = study._unit_codes
    val_codes = study._value_idx
    labels, h_mask, c_mask, l_mask = alignment_coder_labels(rf, None, consensus="cons")
    values = study.values
    dist_metric = study.measurement

    hh_pairs = [
        (h_mask & (labels == ha)) | (h_mask & (labels == hb))
        for ha, hb in itertools.combinations(["h1", "h2", "h3"], 2)
    ]
    lh_pairs = {
        llm: [(l_mask & (labels == llm)) | (h_mask & (labels == h)) for h in ("h1", "h2", "h3")]
        for llm in ("judge_a | p1", "judge_b | p1")
    }
    cons_pairs = {
        llm: (l_mask & (labels == llm)) | c_mask for llm in ("judge_a | p1", "judge_b | p1")
    }

    def eval_weights(
        w_mat: np.ndarray[Any, Any],
    ) -> tuple[
        np.ndarray[Any, Any],
        dict[str, np.ndarray[Any, Any]],
        dict[str, np.ndarray[Any, Any]],
        dict[str, np.ndarray[Any, Any]],
    ]:
        b_n = len(w_mat)
        hh_arr = np.empty(b_n)
        lh_arr = {llm: np.empty(b_n) for llm in lh_pairs}
        gap_arr = {llm: np.empty(b_n) for llm in lh_pairs}
        cons_arr = {llm: np.empty(b_n) for llm in cons_pairs}
        for b in range(b_n):
            w = w_mat[b]
            hh_vals = [
                _naive_pair_alpha(unit_codes[m], val_codes[m], w, values, dist_metric)
                for m in hh_pairs
            ]
            hh_arr[b] = float(np.nanmean(hh_vals))
            for llm, masks in lh_pairs.items():
                l_vals = [
                    _naive_pair_alpha(unit_codes[m], val_codes[m], w, values, dist_metric)
                    for m in masks
                ]
                lh_arr[llm][b] = float(np.nanmean(l_vals))
                gap_arr[llm][b] = lh_arr[llm][b] - hh_arr[b]
            for llm, m in cons_pairs.items():
                cons_arr[llm][b] = _naive_pair_alpha(
                    unit_codes[m], val_codes[m], w, values, dist_metric
                )
        return hh_arr, lh_arr, gap_arr, cons_arr

    hh_dist, lh_dist, gap_dist, cons_dist = eval_weights(weights)
    assert np.allclose(boot.human_pairwise["as_missing"].distribution, hh_dist, equal_nan=True)
    for llm in ("judge_a | p1", "judge_b | p1"):
        assert np.allclose(
            boot.llm_human[("as_missing", llm)].distribution, lh_dist[llm], equal_nan=True
        )
        assert np.allclose(
            boot.alignment_gap[("as_missing", llm)].distribution, gap_dist[llm], equal_nan=True
        )
        assert np.allclose(
            boot.consensus[("as_missing", llm)].distribution, cons_dist[llm], equal_nan=True
        )

    if method == "percentile":
        for llm in ("judge_a | p1", "judge_b | p1"):
            exp_gap = percentile_interval(
                "g",
                res.averaged_alignment.loc[
                    res.averaged_alignment["llm_coder"] == llm, "alignment_gap"
                ].iloc[0],
                gap_dist[llm],
                0.90,
            )
            got_gap = boot.alignment_gap[("as_missing", llm)]
            assert got_gap.low == pytest.approx(exp_gap.low, abs=1e-12)
            assert got_gap.high == pytest.approx(exp_gap.high, abs=1e-12)
    else:
        # Leave-one-unit-out jackknife matrix (n_units x n_units)
        jk_weights = np.ones((n_units, n_units), dtype=np.int64) - np.eye(n_units, dtype=np.int64)
        ones_weights = np.ones((1, n_units), dtype=np.int64)
        _, _, gap_jk, cons_jk = eval_weights(jk_weights)
        _, _, gap_th, cons_th = eval_weights(ones_weights)
        for llm in ("judge_a | p1", "judge_b | p1"):
            pt_gap = float(
                res.averaged_alignment.loc[
                    res.averaged_alignment["llm_coder"] == llm, "alignment_gap"
                ].iloc[0]
            )
            exp_gap = bca_interval(
                "g", pt_gap, gap_dist[llm], float(gap_th[llm][0]), gap_jk[llm], 0.90
            )
            got_gap = boot.alignment_gap[("as_missing", llm)]
            assert got_gap.low == pytest.approx(exp_gap.low, abs=1e-12, nan_ok=True)
            assert got_gap.high == pytest.approx(exp_gap.high, abs=1e-12, nan_ok=True)

            assert res.consensus_alignment is not None
            pt_cons = float(
                res.consensus_alignment.loc[
                    res.consensus_alignment["llm_coder"] == llm, "alpha_consensus"
                ].iloc[0]
            )
            exp_cons = bca_interval(
                "c", pt_cons, cons_dist[llm], float(cons_th[llm][0]), cons_jk[llm], 0.90
            )
            got_cons = boot.consensus[("as_missing", llm)]
            assert got_cons.defined
            assert got_cons.low == pytest.approx(exp_cons.low, abs=1e-12)
            assert got_cons.high == pytest.approx(exp_cons.high, abs=1e-12)

    # Check non-inferiority verdicts & multiplicity adjustment populated
    assert set(boot.verdicts) == {("as_missing", "judge_a | p1"), ("as_missing", "judge_b | p1")}
    assert set(boot.adjusted_p_values) == set(boot.p_values)
    # judge_a agrees with humans even better than humans agree with each other -> non_inferior
    assert boot.verdicts[("as_missing", "judge_a | p1")] == "non_inferior"


def test_bca_degenerate_consensus_fallback() -> None:
    df = _mixed_ordinal_df(with_consensus=True)
    # Make judge_a match consensus identically (alpha_consensus == 1.0 -> constant jackknife)
    df.loc[(df["unit_id"] == "u11") & (df["model_id"] == "judge_a"), "value"] = 1
    study = ReliabilityStudy(
        _to_rf(df),
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
        missing_policies=["as_missing"],
    )
    res = study.alignment()
    with pytest.warns(BootstrapWarning, match="BCa"):
        boot_nan = res.bootstrap(n_resamples=40, method="bca", random_state=11, on_undefined="nan")
    iv_nan = boot_nan.consensus[("as_missing", "judge_a | p1")]
    assert not iv_nan.defined
    assert iv_nan.undefined_reason is not None

    with pytest.warns(BootstrapWarning, match="percentile interval"):
        boot_fb = res.bootstrap(
            n_resamples=40, method="bca", random_state=11, on_undefined="percentile"
        )
    iv_fb = boot_fb.consensus[("as_missing", "judge_a | p1")]
    assert iv_fb.defined
    assert iv_fb.method_used == "percentile"
    assert iv_fb.fallback_reason is not None


def test_group_clustered_and_stratified_bootstrap() -> None:
    df = _mixed_ordinal_df(with_consensus=True, with_groups=True)
    rf = _to_rf(df, with_groups=True)
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
        missing_policies=["as_missing"],
    )
    res = study.alignment()

    # Default level is "group" (4 groups of 3 units each)
    boot_g = res.bootstrap(n_resamples=60, random_state=42)
    assert boot_g.level == "group"
    assert boot_g.n_clusters == 4

    # Naive group-clustered loop parity
    unit_groups = study._unit_groups
    assert unit_groups is not None
    codes, uniques = pd.factorize(pd.Series(unit_groups, dtype=object), sort=False)
    plan = ClusterPlan(
        level="group",
        labels=pd.Index(uniques, dtype=object),
        cluster_of_unit=np.asarray(codes, dtype=np.intp),
        stratum_of_cluster=None,
    )
    g_weights = draw_weights(np.random.default_rng(42), plan, 60)
    unit_weights = g_weights[:, plan.cluster_of_unit]
    labels, _, c_mask, l_mask = alignment_coder_labels(rf, None, consensus="cons")
    m = (l_mask & (labels == "judge_b | p1")) | c_mask
    naive_cons = np.array(
        [
            _naive_pair_alpha(
                study._unit_codes[m],
                study._value_idx[m],
                unit_weights[b],
                study.values,
                study.measurement,
            )
            for b in range(60)
        ]
    )
    assert np.allclose(
        boot_g.consensus[("as_missing", "judge_b | p1")].distribution, naive_cons, equal_nan=True
    )

    # Stratified group bootstrap works with percentile, refused with bca
    boot_s = res.bootstrap(n_resamples=40, strata=True, random_state=42)
    assert boot_s.strata is True
    with pytest.raises(DesignError, match="within strata"):
        res.bootstrap(n_resamples=40, strata=True, method="bca", random_state=42)

    # Resampling at unit level when groups are declared emits BootstrapWarning
    with pytest.warns(BootstrapWarning, match="groups are declared"):
        boot_u = res.bootstrap(n_resamples=30, level="unit", random_state=42)
    assert boot_u.level == "unit"
    assert boot_u.n_clusters == 12


# -- retries, holdout, serialization, terminology, and HTML escaping -------------


def test_retries_and_holdout_preserve_alignment() -> None:
    df = _mixed_ordinal_df(with_consensus=True)
    df["attempt"] = 1
    # Add a failed attempt 1 and observed attempt 2 for judge_a on u00
    retry_row = df[(df["unit_id"] == "u00") & (df["model_id"] == "judge_a")].copy()
    retry_row["attempt"] = 2
    df.loc[(df["unit_id"] == "u00") & (df["model_id"] == "judge_a"), "value"] = None
    df.loc[(df["unit_id"] == "u00") & (df["model_id"] == "judge_a"), "status"] = "parse_error"
    df_with_retry = pd.concat([df, retry_row], ignore_index=True)

    rf = RatingFrame.from_long(
        df_with_retry,
        unit="unit_id",
        rater="rater_id",
        value="value",
        status="status",
        model_id="model_id",
        model_family="model_family",
        condition_id="condition_id",
        attempt="attempt",
    )
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
        retries="last",
    )
    res = study.alignment()
    res_baseline = ReliabilityStudy(
        _to_rf(_mixed_ordinal_df(with_consensus=True)),
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="cons",
    ).alignment()
    assert res.consensus_alignment is not None
    assert res_baseline.consensus_alignment is not None
    ca = res.consensus_alignment[
        (res.consensus_alignment["estimate"] == "as_missing")
        & (res.consensus_alignment["llm_coder"] == "judge_a | p1")
    ]
    ca_base = res_baseline.consensus_alignment[
        (res_baseline.consensus_alignment["estimate"] == "as_missing")
        & (res_baseline.consensus_alignment["llm_coder"] == "judge_a | p1")
    ]
    assert float(ca["alpha_consensus"].iloc[0]) == pytest.approx(
        float(ca_base["alpha_consensus"].iloc[0]), abs=1e-12
    )
    assert any("Retries:" in n for n in res.notes)

    # Holdout split preserves consensus and design
    model_selection = pytest.importorskip("sklearn.model_selection")

    dev, test = study.holdout(model_selection.KFold(n_splits=2))
    assert dev.design is Design.HUMAN_LLM_ALIGNMENT
    assert test.design is Design.HUMAN_LLM_ALIGNMENT
    res_test = test.alignment()
    assert res_test.consensus_coder == "cons"
    assert res_test.consensus_alignment is not None


def test_ergonomic_outputs_terminology_and_html_escaping(tmp_path: Path) -> None:
    df = _mixed_ordinal_df(with_consensus=True)
    # Inject HTML-sensitive coder and consensus labels to test XSS escaping
    df["rater_id"] = df["rater_id"].replace({"cons": "<b>cons</b>", "h1": "h1<img src=x>"})
    df["model_id"] = df["model_id"].replace({"judge_a": "<script>alert(1)</script>"})
    rf = _to_rf(df)
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4],
        design="human_llm_alignment",
        consensus="<b>cons</b>",
        missing_policies=["as_missing"],
    )
    res = study.alignment()
    boot = res.bootstrap(
        n_resamples=40,
        random_state=9,
        margin=0.05,
        test="equivalence",
        adjust="fdr_bh",
    )

    # Terminology invariant: never "gold" or "criterion validity"
    for text in (
        res.summary(),
        res.to_markdown(),
        res.to_json(),
        res._repr_html_(),
        boot.summary(),
        boot.to_markdown(),
        boot.to_json(),
        boot._repr_html_(),
    ):
        lower = text.lower()
        assert "gold" not in lower
        assert "criterion validity" not in lower

    # Concise single-line repr (< 300 chars)
    for obj in (res, boot):
        r = repr(obj)
        assert "\n" not in r
        assert len(r) < 300

    # HTML escaping and SVG interval bars
    res_html = res._repr_html_()
    boot_html = boot._repr_html_()
    for rendered in (res_html, boot_html):
        assert '<div class="rl-card"' in rendered
        assert "<script>" not in rendered
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "&lt;b&gt;cons&lt;/b&gt;" in res_html
    assert "<svg " in boot_html

    # JSON, Markdown, tables, Parquet round-trips
    parsed_res = json.loads(res.to_json(tmp_path / "alignment.json"))
    assert parsed_res["schema"] == "reliability-lab/alignment-result"
    assert parsed_res["schema_version"] == 1
    assert parsed_res["provenance"] is not None

    parsed_boot = json.loads(boot.to_json(tmp_path / "alignment_boot.json"))
    assert parsed_boot["schema"] == "reliability-lab/alignment-bootstrap-result"
    assert parsed_boot["schema_version"] == 1
    assert parsed_boot["test"] == "equivalence"
    assert parsed_boot["p_adjust"] == "fdr_bh"

    res_tables = res.tables()
    assert {"summary", "averaged_alignment", "human_pairs", "llm_human_pairs", "confusion"} <= set(
        res_tables
    )
    assert "consensus_alignment" in res_tables
    assert "consensus_confusion" in res_tables

    boot_tables = boot.tables()
    assert set(boot_tables) == {"intervals", "replicates"}
    assert "p_value_adjusted" in boot_tables["intervals"].columns

    md_res = res.to_markdown(tmp_path / "res.md")
    md_boot = boot.to_markdown(tmp_path / "boot.md")
    assert "# Human-LLM Alignment" in md_res
    assert "# Human-LLM Alignment Bootstrap" in md_boot

    pytest.importorskip("pyarrow")
    out_res = res.to_parquet(tmp_path / "pq_res")
    assert (out_res / "result.json").exists()
    assert (out_res / "summary.parquet").exists()

    out_boot = boot.to_parquet(tmp_path / "pq_boot")
    assert (out_boot / "result.json").exists()
    assert (out_boot / "intervals.parquet").exists()
    assert (out_boot / "replicates.parquet").exists()
