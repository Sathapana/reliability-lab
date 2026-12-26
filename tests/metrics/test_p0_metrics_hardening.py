"""P0 hardening, numerical stability, scaling, and formatting tests for companion metrics."""

from __future__ import annotations

import math
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
from fixtures.krippendorff2011 import FOUR_CODERS_MISSING
from helpers import human_study

from reliability_lab import (
    DesignError,
    RatingFrame,
    ReliabilityStudy,
    ReliabilityWarning,
    compute_gwet,
    compute_icc,
    compute_kappa,
)
from reliability_lab.inference import cluster_plan
from reliability_lab.metrics.gwet import (
    _gwet_cluster_stats,
    _jackknife_gwet_from_clusters,
    _replicate_gwet,
    gwet_weight_matrix,
)
from reliability_lab.metrics.icc import (
    ICCAgreement,
    ICCModel,
    ICCUnit,
    _icc_cluster_stats,
    _jackknife_icc_or_gtheory_from_clusters,
    _replicate_icc_or_gtheory,
    compute_variance_components,
)
from reliability_lab.metrics.kappa import (
    KappaVariant,
    _jackknife_kappa_from_clusters,
    _kappa_cluster_stats,
    _replicate_kappa,
)

# Shrout & Fleiss (1979, Table 2) 6 targets x 4 judges
SHROUT_FLEISS_MATRIX: dict[str, list[int]] = {
    "j1": [9, 6, 8, 7, 10, 6],
    "j2": [2, 1, 4, 1, 5, 2],
    "j3": [5, 3, 6, 2, 6, 4],
    "j4": [8, 2, 8, 6, 9, 7],
}
SHROUT_FLEISS_VALUES = list(range(1, 11))


# -- 1. ICC & G-Theory location invariance at +1e9 -----------------------------------


def test_icc_and_gtheory_location_invariance_at_1e9() -> None:
    offset = 1_000_000_000.0
    base_study = human_study(SHROUT_FLEISS_MATRIX, "interval", SHROUT_FLEISS_VALUES)
    shifted_matrix = {
        coder: [v + offset for v in vals] for coder, vals in SHROUT_FLEISS_MATRIX.items()
    }
    shifted_values = [v + offset for v in SHROUT_FLEISS_VALUES]
    shifted_study = human_study(shifted_matrix, "interval", shifted_values)

    specs: tuple[tuple[ICCModel, ICCAgreement, ICCUnit], ...] = (
        ("one_way", "agreement", "single"),
        ("two_way_random", "agreement", "single"),
        ("two_way_random", "agreement", "average"),
        ("two_way_mixed", "consistency", "single"),
        ("two_way_mixed", "consistency", "average"),
    )
    for model, agreement, unit in specs:
        r0 = base_study.icc(model=model, agreement=agreement, unit=unit)
        r1 = shifted_study.icc(model=model, agreement=agreement, unit=unit)
        assert r1.icc == pytest.approx(r0.icc, abs=1e-10)
        assert r1["as_missing"].low == pytest.approx(r0["as_missing"].low, abs=1e-10)
        assert r1["as_missing"].high == pytest.approx(r0["as_missing"].high, abs=1e-10)
        assert r1["as_missing"].p_value == pytest.approx(r0["as_missing"].p_value, abs=1e-10)
        vc0 = r0.variance_components
        vc1 = r1.variance_components
        assert vc0 is not None and vc1 is not None
        assert vc1.sigma2_unit == pytest.approx(vc0.sigma2_unit, abs=1e-10)
        assert vc1.sigma2_coder == pytest.approx(vc0.sigma2_coder, abs=1e-10)
        assert vc1.sigma2_residual == pytest.approx(vc0.sigma2_residual, abs=1e-10)

    # Also verify unbalanced panel + BCa bootstrap location invariance
    unbal_base = human_study(FOUR_CODERS_MISSING["matrix"], "interval", [1, 2, 3, 4, 5])
    unbal_shifted_mat = {
        coder: [None if v is None else v + offset for v in vals]
        for coder, vals in FOUR_CODERS_MISSING["matrix"].items()
    }
    unbal_shifted = human_study(unbal_shifted_mat, "interval", [v + offset for v in range(1, 6)])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReliabilityWarning)
        icc0 = unbal_base.icc()
        icc1 = unbal_shifted.icc()
    assert icc1.icc == pytest.approx(icc0.icc, abs=1e-10)

    b0 = icc0.bootstrap(n_resamples=40, method="bca", random_state=7)
    b1 = icc1.bootstrap(n_resamples=40, method="bca", random_state=7)
    np.testing.assert_allclose(
        b1["as_missing"].distribution, b0["as_missing"].distribution, rtol=1e-10, atol=1e-10
    )
    assert b1["as_missing"].low == pytest.approx(b0["as_missing"].low, abs=1e-10)
    assert b1["as_missing"].high == pytest.approx(b0["as_missing"].high, abs=1e-10)

    gt0 = unbal_base.g_theory(k=[1, 2, 4])
    gt1 = unbal_shifted.g_theory(k=[1, 2, 4])
    assert gt1.e_rho2 == pytest.approx(gt0.e_rho2, abs=1e-10)
    assert gt1.phi == pytest.approx(gt0.phi, abs=1e-10)


# -- 2. Unbalanced Henderson Method 1 clamping & analytical CI warnings --------------


def test_unbalanced_henderson_clamped_sigma2_e_returns_nan_ci_and_warning() -> None:
    # Unbalanced 6-unit, 3-coder panel where Henderson's Method 1 produces raw sigma2_e < 0
    # (clamped to 0.0) while sigma2_unit > 0 and sigma2_coder > 0.
    unit_codes = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.intp)
    coder_codes = np.array([0, 1, 0, 1, 1, 2, 1, 2, 0, 2, 0, 2], dtype=np.intp)
    y_values = np.array([1, 3, 2, 4, 4, 4, 5, 5, 1, 1, 1, 4], dtype=float)

    vc, _, _, _, reason = compute_variance_components(unit_codes, coder_codes, y_values, 3)
    assert reason is None
    assert vc is not None
    assert not vc.balanced
    assert vc.sigma2_residual == 0.0
    assert vc.sigma2_unit > 0.0

    two_way_specs: tuple[tuple[ICCModel, ICCAgreement, ICCUnit], ...] = (
        ("two_way_random", "agreement", "single"),
        ("two_way_random", "agreement", "average"),
        ("two_way_mixed", "consistency", "single"),
        ("two_way_mixed", "consistency", "average"),
    )
    for model, agreement, unit in two_way_specs:
        with pytest.warns(ReliabilityWarning, match=r"\.bootstrap\(\)"):
            comp = compute_icc(
                unit_codes,
                coder_codes,
                y_values,
                3,
                model=model,
                agreement=agreement,
                unit=unit,
            )
        assert math.isfinite(comp.icc)
        assert math.isnan(comp.low)
        assert math.isnan(comp.high)
        assert math.isnan(comp.p_value)
        assert math.isnan(comp.f_value)

    # Unbalanced one-way with zero within-unit variance also returns NaN CI + warning
    y_perfect = np.array([1, 1, 2, 2, 4, 4, 5, 5, 1, 1, 3, 3], dtype=float)
    with pytest.warns(ReliabilityWarning, match=r"\.bootstrap\(\)"):
        comp_1w = compute_icc(
            unit_codes,
            coder_codes,
            y_perfect,
            3,
            model="one_way",
            agreement="agreement",
            unit="single",
        )
    assert comp_1w.icc == pytest.approx(1.0)
    assert math.isnan(comp_1w.low)
    assert math.isnan(comp_1w.high)
    assert math.isnan(comp_1w.p_value)
    assert math.isnan(comp_1w.f_value)


def test_unbalanced_two_way_icc_positive_mse_emits_approximation_warning() -> None:
    study = human_study(FOUR_CODERS_MISSING["matrix"], "interval", [1, 2, 3, 4, 5])
    with pytest.warns(ReliabilityWarning, match=r"balanced McGraw & Wong.*\.bootstrap\(\)"):
        res_ag = study.icc(model="two_way_random", agreement="agreement", unit="single")
    assert math.isfinite(res_ag["as_missing"].low)
    assert math.isfinite(res_ag["as_missing"].high)

    with pytest.warns(ReliabilityWarning, match=r"balanced McGraw & Wong.*\.bootstrap\(\)"):
        res_con = study.icc(model="two_way_mixed", agreement="consistency", unit="single")
    assert math.isfinite(res_con["as_missing"].low)
    assert math.isfinite(res_con["as_missing"].high)


# -- 3. VarianceComponents.n_effective + deprecated n_Effective alias ----------------


def test_variance_components_n_effective_and_deprecated_alias() -> None:
    study = human_study(SHROUT_FLEISS_MATRIX, "interval", SHROUT_FLEISS_VALUES)
    vc = study.icc().variance_components
    assert vc is not None
    assert vc.n_effective == pytest.approx(6.0)
    payload = vc.to_dict()
    assert "n_effective" in payload
    assert "n_Effective" not in payload
    assert payload["n_effective"] == pytest.approx(6.0)

    with pytest.warns(DeprecationWarning, match="n_Effective"):
        legacy = vc.n_Effective
    assert legacy == pytest.approx(vc.n_effective)


# -- 4. Closed-form O(U) BCa jackknife parity (unclustered & clustered) --------------


def _clustered_study(
    *,
    measurement: str = "interval",
    n_coders: int = 3,
    n_units: int = 18,
    n_groups: int = 6,
) -> ReliabilityStudy:
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for u in range(n_units):
        base = int(rng.integers(1, 6))
        grp = f"g{u % n_groups}"
        for c in range(n_coders):
            # Create some missingness (keeping >= 2 ratings per unit)
            if n_coders >= 3 and c == 2 and u % 4 == 0:
                continue
            val = int(np.clip(base + int(rng.integers(-1, 2)), 1, 5))
            rows.append(
                {
                    "unit_id": f"u{u}",
                    "rater_id": f"c{c}",
                    "value": val,
                    "group_id": grp,
                }
            )
    rf = RatingFrame.from_long(pd.DataFrame(rows), group="group_id")
    return ReliabilityStudy(
        rf,
        measurement=measurement,
        values=[1, 2, 3, 4, 5],
        coders="rater_id",
        design="human_panel",
    )


@pytest.mark.parametrize("level", ["unit", "group"])
@pytest.mark.parametrize(
    ("measurement", "weights"),
    [("nominal", "identity"), ("interval", "quadratic"), ("ordinal", None)],
)
def test_gwet_closed_form_jackknife_matches_exact_loco(
    level: str, measurement: str, weights: str | None
) -> None:
    study = _clustered_study(measurement=measurement)
    res = study.gwet(weights=weights)
    sample = res._sample
    assert sample is not None
    plan = cluster_plan(sample, level, strata=False)
    inp = sample.inputs["as_missing"]
    q = len(inp.values)
    agree_all = np.zeros((sample.n_units, q), dtype=float)
    np.add.at(agree_all, (inp.unit_idx, inp.value_idx), 1.0)
    ri_all = agree_all.sum(axis=1)
    w_mat = res["as_missing"].weights_matrix.to_numpy(dtype=float)
    dyn_ord = weights is None and sample.distance.depends_on_marginals

    c_active, c_pairable, c_prop, c_pa, c_marg, c_pair = _gwet_cluster_stats(
        agree_all, ri_all, plan.cluster_of_unit, plan.n_clusters, w_mat, dyn_ord
    )
    fast_jack = _jackknife_gwet_from_clusters(
        c_active,
        c_pairable,
        c_prop,
        c_pa,
        c_marg,
        c_pair,
        float(w_mat.sum()),
        sample.distance,
        inp.values,
        dyn_ord,
    )
    jack_weights = np.ones((plan.n_clusters, plan.n_clusters), dtype=float) - np.eye(
        plan.n_clusters, dtype=float
    )
    ref_jack = _replicate_gwet(
        agree_all,
        ri_all,
        plan.cluster_of_unit,
        plan.n_clusters,
        jack_weights,
        w_mat,
        sample.distance,
        inp.values,
        dyn_ord,
    )
    np.testing.assert_allclose(fast_jack, ref_jack, rtol=1e-12, atol=1e-12)

    # Also verify against naive leave-one-cluster-out compute_gwet loop for static weights
    if not dyn_ord:
        naive = []
        for cl in range(plan.n_clusters):
            keep_r = plan.cluster_of_unit[inp.unit_idx] != cl
            comp = compute_gwet(inp.unit_idx[keep_r], inp.value_idx[keep_r], inp.values, w_mat)
            naive.append(comp.ac)
        np.testing.assert_allclose(fast_jack, np.array(naive), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("level", ["unit", "group"])
@pytest.mark.parametrize(
    ("variant", "n_coders", "measurement", "weights"),
    [
        ("fleiss", 3, "interval", "quadratic"),
        ("conger", 3, "interval", "quadratic"),
        ("cohen", 2, "nominal", "identity"),
        ("fleiss", 3, "ordinal", None),
        ("conger", 3, "ordinal", None),
    ],
)
def test_kappa_closed_form_jackknife_matches_exact_loco(
    level: str,
    variant: str,
    n_coders: int,
    measurement: str,
    weights: str | None,
) -> None:
    study = _clustered_study(measurement=measurement, n_coders=n_coders)
    res = study.kappa(variant=variant, weights=weights)  # type: ignore[arg-type]
    sample = res._sample
    assert sample is not None
    plan = cluster_plan(sample, level, strata=False)
    inp = sample.inputs["as_missing"]
    q = len(inp.values)
    r = sample.n_coders
    agree_all = np.zeros((sample.n_units, q), dtype=float)
    np.add.at(agree_all, (inp.unit_idx, inp.value_idx), 1.0)
    ri_all = agree_all.sum(axis=1)
    coder_unit_cat: np.ndarray | None = None
    c_classif: np.ndarray | None = None
    if variant != "fleiss":
        coder_unit_cat = np.zeros((r, sample.n_units, q), dtype=float)
        np.add.at(coder_unit_cat, (inp.coder_idx, inp.unit_idx, inp.value_idx), 1.0)
        c_classif = np.zeros((plan.n_clusters, r * q), dtype=float)
        np.add.at(
            c_classif, (plan.cluster_of_unit[inp.unit_idx], inp.coder_idx * q + inp.value_idx), 1.0
        )
    w_mat = res["as_missing"].weights_matrix.to_numpy(dtype=float)
    dyn_ord = weights is None and sample.distance.depends_on_marginals

    c_active, c_pairable, c_prop, c_pa, c_marg, c_pair = _kappa_cluster_stats(
        agree_all,
        ri_all,
        plan.cluster_of_unit,
        plan.n_clusters,
        w_mat,
        variant,  # type: ignore[arg-type]
        dyn_ord,
    )
    fast_jack = _jackknife_kappa_from_clusters(
        c_active,
        c_pairable,
        c_prop,
        c_pa,
        c_marg,
        c_pair,
        c_classif,
        r,
        q,
        w_mat,
        variant,  # type: ignore[arg-type]
        sample.distance,
        inp.values,
        dyn_ord,
    )
    jack_weights = np.ones((plan.n_clusters, plan.n_clusters), dtype=float) - np.eye(
        plan.n_clusters, dtype=float
    )
    ref_jack = _replicate_kappa(
        agree_all,
        ri_all,
        coder_unit_cat,
        plan.cluster_of_unit,
        jack_weights,
        w_mat,
        variant,  # type: ignore[arg-type]
        sample.distance,
        inp.values,
        dyn_ord,
    )
    np.testing.assert_allclose(fast_jack, ref_jack, rtol=1e-12, atol=1e-12)

    if not dyn_ord:
        naive = []
        for cl in range(plan.n_clusters):
            keep_r = plan.cluster_of_unit[inp.unit_idx] != cl
            comp = compute_kappa(
                inp.unit_idx[keep_r],
                inp.value_idx[keep_r],
                inp.coder_idx[keep_r],
                r,
                inp.values,
                w_mat,
                variant=variant,  # type: ignore[arg-type]
            )
            naive.append(comp.kappa)
        np.testing.assert_allclose(fast_jack, np.array(naive), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("level", ["unit", "group"])
@pytest.mark.parametrize(
    ("mode", "model", "agreement", "unit", "complete_case", "target_k"),
    [
        ("icc", "one_way", "agreement", "single", False, None),
        ("icc", "two_way_random", "agreement", "single", False, None),
        ("icc", "two_way_random", "agreement", "average", True, None),
        ("icc", "two_way_mixed", "consistency", "single", False, None),
        ("e_rho2", "two_way_random", "agreement", "single", False, None),
        ("phi", "two_way_random", "agreement", "single", False, 4.0),
    ],
)
def test_icc_and_gtheory_closed_form_jackknife_matches_exact_loco(
    level: str,
    mode: str,
    model: str,
    agreement: str,
    unit: str,
    complete_case: bool,
    target_k: float | None,
) -> None:
    study = _clustered_study(measurement="interval", n_coders=3, n_units=18, n_groups=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReliabilityWarning)
        res = study.icc(
            model=model,  # type: ignore[arg-type]
            agreement=agreement,  # type: ignore[arg-type]
            unit=unit,  # type: ignore[arg-type]
            complete_case=complete_case,
        )
    sample = res._sample
    assert sample is not None
    plan = cluster_plan(sample, level, strata=False)
    inp = sample.inputs["as_missing"]
    num_domain = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_vals = num_domain[inp.value_idx]
    z_all = np.zeros((sample.n_units, sample.n_coders), dtype=float)
    y_all = np.zeros((sample.n_units, sample.n_coders), dtype=float)
    y2_all = np.zeros((sample.n_units, sample.n_coders), dtype=float)
    z_all[inp.unit_idx, inp.coder_idx] = 1.0
    y_all[inp.unit_idx, inp.coder_idx] = y_vals
    y2_all[inp.unit_idx, inp.coder_idx] = y_vals * y_vals

    stats_tuple = _icc_cluster_stats(
        z_all, y_all, y2_all, plan.cluster_of_unit, plan.n_clusters, complete_case=complete_case
    )
    assert stats_tuple is not None
    c_scalars, c_nj, c_yj = stats_tuple
    fast_jack = _jackknife_icc_or_gtheory_from_clusters(
        c_scalars,
        c_nj,
        c_yj,
        mode=mode,  # type: ignore[arg-type]
        model=model,  # type: ignore[arg-type]
        agreement=agreement,  # type: ignore[arg-type]
        unit=unit,  # type: ignore[arg-type]
        complete_case=complete_case,
        target_k=target_k,
    )
    jack_weights = np.ones((plan.n_clusters, plan.n_clusters), dtype=float) - np.eye(
        plan.n_clusters, dtype=float
    )
    ref_jack = _replicate_icc_or_gtheory(
        z_all,
        y_all,
        y2_all,
        plan.cluster_of_unit,
        jack_weights,
        mode=mode,  # type: ignore[arg-type]
        model=model,  # type: ignore[arg-type]
        agreement=agreement,  # type: ignore[arg-type]
        unit=unit,  # type: ignore[arg-type]
        complete_case=complete_case,
        target_k=target_k,
    )
    np.testing.assert_allclose(fast_jack, ref_jack, rtol=1e-12, atol=1e-12)

    if mode == "icc":
        naive = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReliabilityWarning)
            for cl in range(plan.n_clusters):
                keep_r = plan.cluster_of_unit[inp.unit_idx] != cl
                comp = compute_icc(
                    inp.unit_idx[keep_r],
                    inp.coder_idx[keep_r],
                    y_vals[keep_r],
                    sample.n_coders,
                    model=model,  # type: ignore[arg-type]
                    agreement=agreement,  # type: ignore[arg-type]
                    unit=unit,  # type: ignore[arg-type]
                    complete_case=complete_case,
                )
                naive.append(comp.icc)
        np.testing.assert_allclose(fast_jack, np.array(naive), rtol=1e-12, atol=1e-12)


# -- 5. Large-scale 20k-unit BCa memory-safe smoke test ------------------------------


def test_large_scale_20k_units_bca_bootstrap_no_oom() -> None:
    rng = np.random.default_rng(2026)
    n_units = 20_000
    n_coders = 3
    latent = rng.integers(1, 6, size=n_units)
    mat = {
        f"c{c}": np.clip(latent + rng.choice([-1, 0, 0, 0, 1], size=n_units), 1, 5)
        for c in range(n_coders)
    }
    wide = pd.DataFrame(mat, index=np.arange(n_units))
    rf = RatingFrame.from_wide(wide)
    study = ReliabilityStudy(
        rf,
        measurement="interval",
        values=[1, 2, 3, 4, 5],
        coders="rater_id",
        design="human_panel",
        missing_policies=["as_missing"],
    )

    gwet_res = study.gwet()
    kappa_f = study.kappa(variant="fleiss")
    kappa_c = study.kappa(variant="conger")
    icc_res = study.icc()
    gt_res = study.g_theory(k=[1, 3])

    tracemalloc.start()
    t0 = time.perf_counter()
    b_gwet = gwet_res.bootstrap(n_resamples=200, method="bca", random_state=7)
    b_kf = kappa_f.bootstrap(n_resamples=200, method="bca", random_state=7)
    b_kc = kappa_c.bootstrap(n_resamples=200, method="bca", random_state=7)
    b_icc = icc_res.bootstrap(n_resamples=200, method="bca", random_state=7)
    b_gt = gt_res.bootstrap(coefficient="phi", k=3, n_resamples=200, random_state=7)
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    for bres in (b_gwet, b_kf, b_kc, b_icc, b_gt):
        iv = bres["as_missing"]
        assert iv.defined
        assert iv.low < iv.point < iv.high

    # Old O(N^2) jack_weights allocated >6.4 GB at U=20,000; new path stays well under 250 MB.
    assert peak_bytes < 250 * 1024 * 1024
    assert elapsed < 30.0


# -- 6. Gwet/Kappa boundary degeneracy, .sf() tail precision, and circular period ----


def test_gwet_and_kappa_zero_se_boundary_emits_warning_and_nan() -> None:
    matrix = {
        "c1": ["a", "b", "a", "b", "a", "b"],
        "c2": ["a", "b", "a", "b", "a", "b"],
    }
    study = human_study(matrix, "nominal", ["a", "b"])

    with pytest.warns(ReliabilityWarning, match=r"standard error is zero.*\.bootstrap\(\)"):
        g_res = study.gwet()
    ge = g_res["as_missing"]
    assert ge.ac == pytest.approx(1.0)
    assert ge.se == 0.0
    assert math.isnan(ge.z)
    assert math.isnan(ge.p_value)
    assert math.isnan(ge.low)
    assert math.isnan(ge.high)

    variants: tuple[KappaVariant, ...] = ("fleiss", "conger", "cohen")
    for variant in variants:
        with pytest.warns(ReliabilityWarning, match=r"standard error is zero.*\.bootstrap\(\)"):
            k_res = study.kappa(variant=variant)
        ke = k_res["as_missing"]
        assert ke.kappa == pytest.approx(1.0)
        assert ke.se == 0.0
        assert math.isnan(ke.z)
        assert math.isnan(ke.p_value)
        assert math.isnan(ke.low)
        assert math.isnan(ke.high)


def test_sf_tail_precision_does_not_underflow_to_zero() -> None:
    # Tune sample size & agreement so z / F sits in the tail where 1 - cdf == 0.0
    # in float64 (< 1e-16), while .sf() still returns an exact positive p-value (> 1e-300).
    from scipy import stats

    n = 120
    c1 = [1 + (i % 5) for i in range(n)]
    c2 = [1 + ((i + (1 if i % 6 == 0 else 0)) % 5) for i in range(n)]
    study = human_study({"c1": c1, "c2": c2}, "interval", [1, 2, 3, 4, 5])

    g_est = study.gwet()["as_missing"]
    k_est = study.kappa(variant="conger")["as_missing"]
    i_est = study.icc()["as_missing"]

    assert 1.0 - float(stats.t.cdf(abs(g_est.z), df=n - 1)) == 0.0
    assert 1.0 - float(stats.t.cdf(abs(k_est.z), df=n - 1)) == 0.0
    assert 1.0 - float(stats.f.cdf(i_est.f_value, i_est.df1, i_est.df2)) == 0.0

    assert 0.0 < g_est.p_value < 1e-16
    assert 0.0 < k_est.p_value < 1e-16
    assert 0.0 < i_est.p_value < 1e-16


def test_gwet_circular_weight_matrix_custom_period() -> None:
    hours = [0, 6, 12, 18]
    w24 = gwet_weight_matrix("circular", hours, period=24.0)
    assert w24.shape == (4, 4)
    np.testing.assert_allclose(np.diag(w24), 1.0, atol=1e-12)
    np.testing.assert_allclose(w24, w24.T, atol=1e-12)
    # 0h and 6h are 6h apart; 0h and 18h are also 6h apart on a 24h clock.
    assert w24[0, 1] == pytest.approx(0.5, abs=1e-12)
    assert w24[0, 3] == pytest.approx(0.5, abs=1e-12)
    # 0h and 12h are antipodal.
    assert w24[0, 2] == pytest.approx(0.0, abs=1e-12)

    # Default period remains xmax - xmin + 1.0 for backwards compatibility
    w_def = gwet_weight_matrix("circular", [1, 2, 3, 4, 5])
    w_explicit = gwet_weight_matrix("circular", [1, 2, 3, 4, 5], period=5.0)
    np.testing.assert_allclose(w_def, w_explicit, atol=1e-12)

    with pytest.raises(DesignError, match="only supported"):
        gwet_weight_matrix("quadratic", hours, period=24.0)
    with pytest.raises(DesignError, match="positive finite"):
        gwet_weight_matrix("circular", hours, period=0.0)
    with pytest.raises(DesignError, match="positive finite"):
        gwet_weight_matrix("circular", hours, period=True)


# -- 7. .to_markdown() coder/unit counts and abstain_as/inapplicable_as typing -------


def test_to_markdown_reports_true_coder_and_unit_counts() -> None:
    wide = pd.DataFrame(
        {
            "m1": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
            "m2": [1, 2, 3, 2, 2, 3, 1, 2, 2, 1],
            "m3": [1, 2, 3, 1, 3, 3, 1, 2, 3, 2],
            "m4": [1, 2, 2, 1, 2, 3, 2, 2, 3, 1],
            "m5": [1, 2, 3, 1, 2, 3, 1, 3, 3, 1],
        },
        index=[f"u{i}" for i in range(10)],
    )
    rf = RatingFrame.from_wide(wide)
    study = ReliabilityStudy(
        rf,
        measurement="interval",
        values=[1, 2, 3],
        coders="rater_id",
        design="human_panel",
    )

    gwet_res = study.gwet()
    kappa_res = study.kappa()
    icc_res = study.icc()
    gt_res = study.g_theory(k=[1, 5])

    for res in (gwet_res, kappa_res, icc_res, gt_res):
        assert len(res.coders) == 1  # CoderSpec.by has 1 column name
        assert res.coverage.n_coders == 5
        assert res.coverage.n_units == 10
        assert res.abstain_as is None
        assert res.inapplicable_as is None
        md = res.to_markdown()
        assert "- **coders:** `5`" in md
        assert "- **coders:** `1`" not in md
        assert "- **units:** `10`" in md
