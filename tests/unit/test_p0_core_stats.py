"""Regression tests for P0 core statistical and numerical correctness hotfixes."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from helpers import human_study

from reliability_lab import (
    RatingFrame,
    ReliabilityStudy,
    UnitSidecar,
    adjust_p_values,
    plan_alpha,
)
from reliability_lab.alpha import NOMINAL
from reliability_lab.inference import (
    REJECTS,
    bca_interval,
    bca_parameters,
    decision_p_value,
    percentile_interval,
    with_fallback,
)
from reliability_lab.llm.diagnostics import (
    CodedRatings,
    length_bias,
    order_swap,
    self_enhancement,
    wilson,
)
from reliability_lab.planning import _eval_single, _SingleCRNStore
from reliability_lab.simulate import _prepare_process

pytestmark = pytest.mark.filterwarnings("ignore::reliability_lab.CategorySkewWarning")


# -- 1. BCa pole-crossing guard -------------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["upper_pole", "lower_pole"])
def test_bca_pole_crossing_returns_undefined_never_inverted(sign: float) -> None:
    """When 1 - a_hat * (z0 +/- z_alpha) <= 0, bca_interval must be undefined, never low > high."""
    # Single-outlier jackknife yields a_hat ~= sign * 0.164; combined with large |z0|
    # (same sign as a_hat) and 99.9% confidence (|z_alpha| ~= 3.29), the denominator
    # 1 - a_hat * (z0 +/- z_alpha) becomes negative, which previously wrapped ndtr() to
    # emit defined=True with low > high (e.g. low=0.998, high=0.0).
    dist = np.linspace(0.0, 1.0, 2000)
    theta_hat = 0.9992 if sign > 0 else 0.0008
    jack = np.array([0.5] * 99 + [0.5 - sign * 2.0])
    z0, a_hat = bca_parameters(dist, theta_hat, jack)
    assert math.isfinite(z0) and math.isfinite(a_hat)
    from scipy import special

    z_alpha = float(special.ndtri((1.0 - 0.999) / 2.0))
    denom = 1.0 - a_hat * (z0 + np.array([z_alpha, -z_alpha]))
    assert (denom <= 0.0).any(), "fixture must actually cross a BCa pole"

    iv = bca_interval("as_missing", theta_hat, dist, theta_hat, jack, confidence=0.999)
    assert not iv.defined
    assert math.isnan(iv.low) and math.isnan(iv.high)
    assert iv.undefined_reason is not None
    assert iv.undefined_reason.startswith("the BCa interval is undefined:")
    assert "not monotone" in iv.undefined_reason

    # Opt-in percentile fallback still yields an ordered interval.
    fb = with_fallback(iv, confidence=0.999, on_undefined="percentile")
    assert fb.defined
    assert fb.method_used == "percentile"
    assert fb.low <= fb.high
    assert fb.fallback_reason == iv.undefined_reason


def test_bca_never_returns_defined_with_low_gt_high_across_extreme_skews() -> None:
    rng = np.random.default_rng(123)
    for _ in range(200):
        dist = np.sort(rng.normal(0.5, 0.2, size=80))
        theta_hat = float(rng.uniform(0.05, 0.95))
        jack = np.full(int(rng.integers(4, 25)), 0.5)
        jack[0] = float(rng.choice([-5.0, 5.0]))
        conf = float(rng.choice([0.90, 0.95, 0.99, 0.999]))
        iv = bca_interval("as_missing", theta_hat, dist, theta_hat, jack, confidence=conf)
        if iv.defined:
            assert iv.low <= iv.high


# -- 2. Monte Carlo p-value floor & multiplicity-consistent verdicts ------------------


@pytest.mark.parametrize("test", ["non_inferiority", "equivalence"])
def test_decision_p_value_respects_phipson_smyth_mc_floor(test: str) -> None:
    """Zero-exceedance resamples yield 1/(B+1), never exact 0.0."""
    replicates = np.linspace(-0.02, 0.02, 50)
    iv_pct = percentile_interval("as_missing", 0.0, replicates, 0.95)
    p_pct = decision_p_value(test, 0.5, iv_pct, 0.95)
    assert p_pct == pytest.approx(1.0 / 51)
    assert p_pct > 0.0

    # Holm adjustment scales the finite-MC floor rather than leaving 0 * m == 0.
    adj = adjust_p_values({"p1": p_pct, "p2": p_pct, "p3": p_pct}, "holm")
    assert all(v == pytest.approx(3.0 / 51) for v in adj.values())

    # BCa also respects the 1/(B+1) floor.
    jack = np.linspace(-0.01, 0.01, 15)
    iv_bca = bca_interval("as_missing", 0.0, replicates, 0.0, jack, 0.95)
    assert iv_bca.defined
    bca = bca_parameters(replicates, 0.0, jack)
    p_bca = decision_p_value(test, 0.5, iv_bca, 0.95, bca)
    assert p_bca >= 1.0 / 51


@pytest.mark.parametrize("adjust", ["holm", "fdr_bh"])
@pytest.mark.parametrize("test", ["non_inferiority", "equivalence"])
def test_compare_verdicts_stay_consistent_with_adjusted_p_values(
    adjust: Literal["holm", "fdr_bh"],
    test: Literal["non_inferiority", "equivalence"],
) -> None:
    """With Holm/BH, verdicts cannot claim non_inferior/equivalent when adj_p >= alpha_level."""
    rng = np.random.default_rng(7)
    n_units = 60
    truth = rng.integers(0, 3, size=n_units)
    rows: list[dict[str, object]] = []
    for cond in ("a", "b"):
        for r_idx in range(3):
            for u in range(n_units):
                if rng.random() < 0.12:
                    rows.append(
                        {
                            "unit_id": f"u{u}",
                            "rater_id": f"r{r_idx}",
                            "condition_id": cond,
                            "model_id": "m1",
                            "status": "parse_error",
                            "value": None,
                        }
                    )
                else:
                    val = int(truth[u]) if rng.random() < 0.85 else int(rng.integers(0, 3))
                    rows.append(
                        {
                            "unit_id": f"u{u}",
                            "rater_id": f"r{r_idx}",
                            "condition_id": cond,
                            "model_id": "m1",
                            "status": "observed",
                            "value": val,
                        }
                    )
    rf = RatingFrame.from_long(
        pd.DataFrame(rows),
        unit="unit_id",
        rater="rater_id",
        value="value",
        status="status",
        condition_id="condition_id",
        model_id="model_id",
    )
    study = ReliabilityStudy(
        rf,
        measurement="nominal",
        values=[0, 1, 2],
        coders=["rater_id", "condition_id"],
        design="prompt_robustness",
        missing_policies=[
            "as_missing",
            "as_category",
            "sensitivity",
        ],
    )
    # With B=80 resamples and 4 policies at confidence=0.95 (alpha_level=0.025):
    # even 0 exceedances gives raw p = 1/81 ~= 0.01235 < 0.025,
    # while Holm across 4 policies gives adj_p >= 4/81 ~= 0.0494 >= 0.025.
    for n_resamples, margin in ((80, 0.35), (25, 0.35), (400, 0.35)):
        diff = study.compare(
            {"condition_id": "a"},
            {"condition_id": "b"},
            margin=margin,
            test=test,
            adjust=adjust,
            confidence=0.95,
            n_resamples=n_resamples,
            random_state=11,
        )
        alpha_level = 0.025
        for policy, adj_p in diff.adjusted_p_values.items():
            assert diff.p_values[policy] > 0.0
            if not (math.isfinite(adj_p) and adj_p < alpha_level):
                assert diff.verdicts[policy] != REJECTS[test]
            else:
                assert diff.verdicts[policy] == REJECTS[test]

        if n_resamples == 80 and adjust == "holm":
            # Raw intervals reject at margin=0.35, but Holm at B=80 (4/81 > 0.025) must downgrade.
            assert all(v == "inconclusive" for v in diff.verdicts.values())
        if n_resamples == 400:
            # With enough resamples (4/401 < 0.025), strong non-inferiority/equivalence still holds.
            assert diff.verdicts["as_missing"] == REJECTS[test]


def test_coder_jackknife_clamps_lower_bound_at_min_point_minus_one() -> None:
    """At m=3 (t_0.975,2 ~= 4.303), coder_jackknife low must not shoot below min(point, -1.0)."""
    # Two agreeing coders + one adversarial coder -> large jackknife SE with m=3.
    matrix = {
        "c1": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "c2": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "c3": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    }
    res = human_study(matrix, "nominal", [0, 1]).alpha()
    jk = res.coder_jackknife()
    iv = jk["as_missing"]
    se = jk.standard_errors["as_missing"]
    from scipy import stats

    t_crit = float(stats.t.ppf(0.975, df=2))
    assert iv.point - t_crit * se < -1.0, "fixture must overshoot -1.0 unclamped"
    assert iv.low == pytest.approx(min(iv.point, -1.0))
    assert iv.low <= iv.point <= iv.high <= 1.0


# -- 3. Dead exception handler in plan_alpha(..., scheme="kalpha") --------------------


def test_planning_kalpha_treats_alpha_one_pools_as_undefined_not_rejections() -> None:
    """When simulated alpha == 1.0 (empty KalphaPool), _eval_single must count n_undefined."""
    proc = _prepare_process(
        "nominal",
        ["a", "b", "c"],
        n_coders=2,
        alpha=0.99,
        errors="random",
        prevalence=None,
        missing=0.0,
        failures=0.0,
        hard_share=0.0,
        hard_penalty=0.25,
        cluster_size=1,
        cohesion=0.0,
        rho=0.0,
        hard_failures=None,
    )
    store = _SingleCRNStore(proc, n_sim=40, base_seed=42)
    gp = _eval_single(
        store,
        n_units=6,
        sims=40,
        alpha_min=0.667,
        scheme="kalpha",
        method="percentile",
        confidence=0.95,
        n_resamples=50,
        base_seed=42,
    )
    # At alpha=0.99 and n_units=6, most replications have zero disagreements (alpha == 1.0),
    # which produces an empty KalphaPool with undefined_reason set.
    assert gp.n_undefined > 0
    assert gp.n_rejected + gp.n_undefined <= gp.n_sims
    # Before the fix, every alpha=1.0 replication was counted as a rejection (n_undefined == 0).
    assert gp.n_rejected < gp.n_sims

    # Also verify plan_alpha(..., scheme="kalpha") succeeds cleanly without inflating power.
    plan = plan_alpha(
        "nominal",
        ["a", "b", "c"],
        alpha=0.88,
        alpha_min=0.70,
        power=0.80,
        n_coders=2,
        scheme="kalpha",
        n_sim=40,
        n_resamples=100,
        random_state=9,
    )
    assert plan.n_units >= 4
    assert plan.curve is not None


# -- 4. Unit-clustered / paired uncertainty in llm/diagnostics.py ---------------------


def test_order_swap_100pct_consistent_judge_has_zero_paired_variance() -> None:
    """A 100% order-consistent judge has 1 first-win + 1 second-win on every unit -> ~0 SE."""
    n_units = 200
    rng = np.random.default_rng(1)
    winners = rng.integers(0, 2, size=n_units)  # 0 -> "A", 1 -> "B"
    matrix = np.column_stack([winners, winners]).astype(np.intp)
    coded = CodedRatings(
        matrix=matrix,
        unit_labels=np.array([f"u{i}" for i in range(n_units)], dtype=object),
        coder_names=np.array(["ab", "ba"], dtype=object),
        values=("A", "B"),
    )
    diag = order_swap(coded, {"ab": ("A", "B"), "ba": ("B", "A")})
    v = diag.values
    assert v["p_first_shown_wins"] == pytest.approx(0.5)
    # Old i.i.d. wilson(200, 400) gave width ~0.098; paired unit-clustered variance is 0.
    assert v["p_first_shown_wins_low"] == pytest.approx(0.5)
    assert v["p_first_shown_wins_high"] == pytest.approx(0.5)


def test_order_swap_duplicated_coders_do_not_shrink_interval() -> None:
    """Duplicating a judge's (AB, BA) columns must not deflate SE by sqrt(m)."""
    rng = np.random.default_rng(4)
    n_units = 120
    truth = rng.integers(0, 2, size=n_units)
    ab = np.where(rng.random(n_units) < 0.35, 0, truth)
    ba = np.where(rng.random(n_units) < 0.35, 1, truth)

    coded_1 = CodedRatings(
        matrix=np.column_stack([ab, ba]).astype(np.intp),
        unit_labels=np.array([f"u{i}" for i in range(n_units)], dtype=object),
        coder_names=np.array(["ab1", "ba1"], dtype=object),
        values=("A", "B"),
    )
    coded_4 = CodedRatings(
        matrix=np.column_stack([ab, ba] * 4).astype(np.intp),
        unit_labels=coded_1.unit_labels,
        coder_names=np.array([f"{o}{k}" for k in range(1, 5) for o in ("ab", "ba")], dtype=object),
        values=("A", "B"),
    )
    orders_1 = {"ab1": ("A", "B"), "ba1": ("B", "A")}
    orders_4 = {
        name: (("A", "B") if name.startswith("ab") else ("B", "A")) for name in coded_4.coder_names
    }
    d1 = order_swap(coded_1, orders_1).values
    d4 = order_swap(coded_4, orders_4).values

    assert d4["p_first_shown_wins"] == pytest.approx(d1["p_first_shown_wins"])
    assert d4["p_first_shown_wins_low"] == pytest.approx(d1["p_first_shown_wins_low"])
    assert d4["p_first_shown_wins_high"] == pytest.approx(d1["p_first_shown_wins_high"])


def test_order_swap_boundary_p_one_uses_unit_count_not_pooled_observations() -> None:
    """At 100% first-position bias across 10 units, n_eff must be 10 units (not 20 obs)."""
    n_units = 10
    matrix = np.column_stack([np.zeros(n_units, dtype=np.intp), np.ones(n_units, dtype=np.intp)])
    coded = CodedRatings(
        matrix=matrix,
        unit_labels=np.array([f"u{i}" for i in range(n_units)], dtype=object),
        coder_names=np.array(["ab", "ba"], dtype=object),
        values=("A", "B"),
    )
    v = order_swap(coded, {"ab": ("A", "B"), "ba": ("B", "A")}).values
    _, w10_low, w10_high = wilson(10, 10)
    assert v["p_first_shown_wins"] == pytest.approx(1.0)
    assert v["p_first_shown_wins_low"] == pytest.approx(w10_low)
    assert v["p_first_shown_wins_high"] == pytest.approx(w10_high)


def test_length_bias_single_coder_exact_and_duplicated_coders_non_shrinking() -> None:
    """Pairwise length_bias matches Wilson at m=1 and does not shrink when coders duplicate."""
    n_units = 40
    units = [f"u{i}" for i in range(n_units)]
    u_side = UnitSidecar.from_frame(
        pd.DataFrame(
            {
                "unit_id": units,
                "length_a": [300] * n_units,
                "length_b": [100] * n_units,
            }
        ),
        unit="unit_id",
        length_a="length_a",
        length_b="length_b",
    )
    # 30 longer wins ("A" = 0), 10 shorter wins ("B" = 1)
    picks = np.array([0] * 30 + [1] * 10, dtype=np.intp)
    coded_1 = CodedRatings(
        matrix=picks[:, None],
        unit_labels=np.array(units, dtype=object),
        coder_names=np.array(["c0"], dtype=object),
        values=("A", "B"),
    )
    coded_2 = CodedRatings(
        matrix=np.repeat(picks[:, None], 2, axis=1),
        unit_labels=coded_1.unit_labels,
        coder_names=np.array(["c0", "c1"], dtype=object),
        values=("A", "B"),
    )
    coded_5 = CodedRatings(
        matrix=np.repeat(picks[:, None], 5, axis=1),
        unit_labels=coded_1.unit_labels,
        coder_names=np.array([f"c{k}" for k in range(5)], dtype=object),
        values=("A", "B"),
    )

    d1 = length_bias(coded_1, u_side, NOMINAL)
    d2 = length_bias(coded_2, u_side, NOMINAL)
    d5 = length_bias(coded_5, u_side, NOMINAL)
    assert d1 is not None and d2 is not None and d5 is not None

    # m=1 reduces identically to standard Wilson(30, 40)
    w_p, w_low, w_high = wilson(30, 40)
    assert d1.values["longer_wins_share"] == pytest.approx(w_p)
    assert d1.values["wilson_low"] == pytest.approx(w_low)
    assert d1.values["wilson_high"] == pytest.approx(w_high)

    # Duplicating the coder 2x or 5x must NOT shrink the CI width
    width_1 = d1.values["wilson_high"] - d1.values["wilson_low"]
    width_2 = d2.values["wilson_high"] - d2.values["wilson_low"]
    width_5 = d5.values["wilson_high"] - d5.values["wilson_low"]
    _, naive_low, naive_high = wilson(150, 200)
    assert width_5 == pytest.approx(width_2)
    assert width_2 >= width_1
    assert width_5 > (naive_high - naive_low) * 1.5

    # Boundary p=1.0 with 5 duplicated coders uses unit count G=40, not 200.
    all_longer = np.zeros((n_units, 5), dtype=np.intp)
    coded_all = CodedRatings(
        matrix=all_longer,
        unit_labels=coded_1.unit_labels,
        coder_names=coded_5.coder_names,
        values=("A", "B"),
    )
    d_all = length_bias(coded_all, u_side, NOMINAL)
    assert d_all is not None
    _, w40_low, w40_high = wilson(40, 40)
    assert d_all.values["wilson_low"] == pytest.approx(w40_low)
    assert d_all.values["wilson_high"] == pytest.approx(w40_high)


def test_self_enhancement_single_coder_exact_and_duplicated_coders_non_shrinking() -> None:
    """Pairwise self_enhancement matches Wilson at m=1 and does not shrink when duplicated."""
    n_units = 40
    units = [f"u{i}" for i in range(n_units)]
    u_side = UnitSidecar.from_frame(
        pd.DataFrame(
            {
                "unit_id": units,
                "output_family_a": ["fam_a"] * n_units,
                "output_family_b": ["fam_b"] * n_units,
            }
        ),
        unit="unit_id",
        output_family_a="output_family_a",
        output_family_b="output_family_b",
    )
    picks = np.array([0] * 32 + [1] * 8, dtype=np.intp)  # 32/40 own-family wins
    coded_1 = CodedRatings(
        matrix=picks[:, None],
        unit_labels=np.array(units, dtype=object),
        coder_names=np.array(["m0"], dtype=object),
        values=("A", "B"),
    )
    coded_5 = CodedRatings(
        matrix=np.repeat(picks[:, None], 5, axis=1),
        unit_labels=coded_1.unit_labels,
        coder_names=np.array([f"m{k}" for k in range(5)], dtype=object),
        values=("A", "B"),
    )
    fam_1 = {"m0": "fam_a"}
    fam_5 = {f"m{k}": "fam_a" for k in range(5)}

    d1 = self_enhancement(coded_1, u_side, fam_1, NOMINAL)
    d5 = self_enhancement(coded_5, u_side, fam_5, NOMINAL)
    assert d1 is not None and d5 is not None

    w_p, w_low, w_high = wilson(32, 40)
    assert d1.values["own_family_win_share"] == pytest.approx(w_p)
    assert d1.values["wilson_low"] == pytest.approx(w_low)
    assert d1.values["wilson_high"] == pytest.approx(w_high)

    width_1 = d1.values["wilson_high"] - d1.values["wilson_low"]
    width_5 = d5.values["wilson_high"] - d5.values["wilson_low"]
    _, naive_low, naive_high = wilson(160, 200)
    assert width_5 >= width_1
    assert width_5 > (naive_high - naive_low) * 1.5


def test_clustered_wilson_preserves_precision_for_independent_coders() -> None:
    """When coders are genuinely independent across units, DEFF stays near 1."""
    rng = np.random.default_rng(99)
    n_units = 200
    n_coders = 4
    units = [f"u{i}" for i in range(n_units)]
    u_side = UnitSidecar.from_frame(
        pd.DataFrame(
            {
                "unit_id": units,
                "length_a": [300] * n_units,
                "length_b": [100] * n_units,
            }
        ),
        unit="unit_id",
        length_a="length_a",
        length_b="length_b",
    )
    # 4 independent coders each picking longer ("A" = 0) with prob 0.7
    mat = (rng.random((n_units, n_coders)) >= 0.7).astype(np.intp)
    coded = CodedRatings(
        matrix=mat,
        unit_labels=np.array(units, dtype=object),
        coder_names=np.array([f"c{k}" for k in range(n_coders)], dtype=object),
        values=("A", "B"),
    )
    diag = length_bias(coded, u_side, NOMINAL)
    assert diag is not None
    total_wins = int((mat == 0).sum())
    _, iid_low, iid_high = wilson(total_wins, n_units * n_coders)
    _, single_low, single_high = wilson(int((mat[:, 0] == 0).sum()), n_units)
    clustered_width = diag.values["wilson_high"] - diag.values["wilson_low"]
    iid_width = iid_high - iid_low
    single_width = single_high - single_low
    # Strictly tighter than a single coder, and close to i.i.d. binomial width.
    assert clustered_width < single_width * 0.75
    assert clustered_width == pytest.approx(iid_width, rel=0.25)
