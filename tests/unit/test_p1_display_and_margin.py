"""Unit tests for P1 Jupyter-first rich display, summary_frame(bootstrap=...), and at_margin()."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from html.parser import HTMLParser
from typing import Any

import numpy as np
import pandas as pd
import pytest

from reliability_lab import (
    DesignError,
    RatingFrame,
    ReliabilityStudy,
    plan_alpha,
    plan_krippendorff,
    simulate_ratings,
)
from reliability_lab._display import (
    dataframe_to_html,
    html_result_card,
    short_repr,
    svg_interval_bar,
)

pytestmark = pytest.mark.filterwarnings("ignore::reliability_lab.CategorySkewWarning")


class _TagBalanceParser(HTMLParser):
    """Verify basic well-formed HTML structure (balanced open/close tags)."""

    VOID_TAGS = frozenset({"br", "hr", "img", "input", "meta", "link"})

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.VOID_TAGS:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> with stack {self.stack!r}")
            return
        self.stack.pop()


def _assert_valid_card_html(html_text: str) -> None:
    assert html_text.startswith('<div class="rl-card">')
    assert html_text.endswith("</div>")
    assert "<script" not in html_text.lower()
    parser = _TagBalanceParser()
    parser.feed(html_text)
    parser.close()
    assert not parser.errors, f"HTML errors: {parser.errors}"
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"


def _make_study_with_failures() -> ReliabilityStudy:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for u in range(30):
        truth = int(rng.integers(1, 4))
        for c in ("r1", "r2", "r3"):
            if u % 10 == 0 and c == "r3":
                rows.append(
                    {"unit_id": f"u{u}", "rater_id": c, "value": None, "status": "parse_error"}
                )
            else:
                val = truth if rng.random() < 0.85 else int(rng.integers(1, 4))
                rows.append({"unit_id": f"u{u}", "rater_id": c, "value": val, "status": "observed"})
    rf = RatingFrame.from_long(pd.DataFrame(rows), status="status")
    return ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3],
        coders="rater_id",
        design="human_panel",
        missing_policies=["as_missing", "sensitivity"],
    )


def _make_comparison_study(*, with_failures: bool = False) -> ReliabilityStudy:
    rng = np.random.default_rng(123)
    rows: list[dict[str, Any]] = []
    n_units = 60
    truth = rng.integers(1, 4, size=n_units)
    for u in range(n_units):
        for cond, acc in (("a", 0.86), ("b", 0.84)):
            for c in ("r1", "r2", "r3"):
                if with_failures and u % 12 == 0 and c == "r3":
                    rows.append(
                        {
                            "unit_id": f"u{u}",
                            "rater_id": c,
                            "condition_id": cond,
                            "model_id": "m1",
                            "value": None,
                            "status": "parse_error",
                        }
                    )
                else:
                    val = int(truth[u]) if rng.random() < acc else int(rng.integers(1, 4))
                    rows.append(
                        {
                            "unit_id": f"u{u}",
                            "rater_id": c,
                            "condition_id": cond,
                            "model_id": "m1",
                            "value": val,
                            "status": "observed",
                        }
                    )
    df = pd.DataFrame(rows)
    rf = RatingFrame.from_long(
        df,
        condition_id="condition_id",
        model_id="model_id",
        status="status" if with_failures else None,
    )
    return ReliabilityStudy(
        rf,
        measurement="nominal",
        values=[1, 2, 3],
        coders=["rater_id", "condition_id"],
        design="prompt_robustness",
        missing_policies=["as_missing", "as_category", "sensitivity"]
        if with_failures
        else ["as_missing"],
    )


# -- _display.py helpers -------------------------------------------------------------


def test_display_helpers_edge_cases() -> None:
    r = short_repr(
        "MyResult",
        [("a", "line1\nline2"), ("b", float("nan")), ("c", 0.123456), ("d", "x" * 200)],
    )
    assert "\n" not in r
    assert len(r) < 300
    assert r.startswith("<MyResult ")
    assert "b=nan" in r
    assert "c=0.1235" in r

    svg_ok = svg_interval_bar(0.75, 0.60, 0.88, vmin=0.0, vmax=1.0, ref=0.67)
    assert svg_ok.startswith("<svg ") and svg_ok.endswith("</svg>")
    assert "stroke-dasharray" in svg_ok
    assert "NaN" not in svg_ok

    svg_nan = svg_interval_bar(math.nan, math.nan, math.nan, vmin=-1.0, vmax=1.0, ref=0.0)
    assert svg_nan.startswith("<svg ") and "n/a" in svg_nan
    assert "nan" not in svg_nan.lower() or "n/a" in svg_nan

    df = pd.DataFrame({"name": ["<b>x</b>"] * 25, "val": [0.123456] * 25})
    tbl = dataframe_to_html(df, max_rows=5)
    assert "&lt;b&gt;x&lt;/b&gt;" in tbl
    assert "0.1235" in tbl
    assert "Showing 5 of 25 rows." in tbl

    card = html_result_card(
        title="<script>evil()</script>",
        subtitle="sub & title",
        badges=[("k<1>", "v>2")],
        table_html=tbl,
        warnings=["<img src=x>"],
        notes=["note <script>bad</script>"],
    )
    _assert_valid_card_html(card)
    assert "&lt;script&gt;evil()&lt;/script&gt;" in card
    assert "&lt;img src=x&gt;" in card
    assert "<details" in card


# -- All 9 Result classes: __repr__ and _repr_html_() -------------------------------


def _build_all_9_results() -> dict[str, Any]:
    study = _make_study_with_failures()
    alpha_res = study.alpha()
    boot_res = alpha_res.bootstrap(scheme="units", n_resamples=40, random_state=7, alpha_min=0.6)
    jack_res = alpha_res.coder_jackknife()
    gwet_res = study.gwet()
    kappa_res = study.kappa()
    icc_res = study.icc()
    gt_res = study.g_theory(k=[1, 2, 4])
    plan_res = plan_krippendorff(alpha_min=0.80, smallest_prevalence=0.25)

    cmp_study = _make_comparison_study(with_failures=True)
    cmp_res = cmp_study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        margin=0.10,
        test="non_inferiority",
        adjust="holm",
        n_resamples=40,
        random_state=7,
    )
    cmp_res = dataclasses.replace(
        cmp_res,
        configuration_diff={"prompt": {"a": ["v1"], "b": ["v2"]}},
    )
    return {
        "AlphaResult": alpha_res,
        "BootstrapResult": boot_res,
        "ComparisonResult": cmp_res,
        "JackknifeResult": jack_res,
        "SampleSizePlan": plan_res,
        "GwetResult": gwet_res,
        "KappaResult": kappa_res,
        "ICCResult": icc_res,
        "GTheoryResult": gt_res,
    }


@pytest.mark.parametrize(
    "cls_name",
    [
        "AlphaResult",
        "BootstrapResult",
        "ComparisonResult",
        "JackknifeResult",
        "SampleSizePlan",
        "GwetResult",
        "KappaResult",
        "ICCResult",
        "GTheoryResult",
    ],
)
def test_all_9_results_concise_repr_and_html(cls_name: str) -> None:
    results = _build_all_9_results()
    res = results[cls_name]

    r = repr(res)
    assert "\n" not in r
    assert len(r) < 300
    assert r.startswith(f"<{cls_name} ")
    assert r.endswith(">")

    html_out = res._repr_html_()
    _assert_valid_card_html(html_out)
    assert "<table" in html_out

    if cls_name in {"BootstrapResult", "ComparisonResult", "JackknifeResult"}:
        assert "<svg " in html_out
    if cls_name == "ComparisonResult":
        assert "Configuration diff" in html_out
        assert "p_value_adjusted" in html_out
    if cls_name == "JackknifeResult":
        assert "Coder influence" in html_out
    if cls_name == "GTheoryResult":
        assert "D-Study projections" in html_out


def test_alpha_estimate_repr_omits_large_tables() -> None:
    study = _make_study_with_failures()
    est = study.alpha()["as_missing"]
    r = repr(est)
    for hidden in ("coincidence=", "expected=", "category_distribution=", "per_unit="):
        assert hidden not in r
    assert "alpha=" in r


def test_simulation_sample_size_plan_html_includes_grid() -> None:
    plan = plan_alpha(
        "nominal",
        [1, 2, 3],
        alpha=0.82,
        alpha_min=0.60,
        power=0.80,
        n_coders=3,
        n_sim=15,
        n_resamples=30,
        max_units=80,
        random_state=11,
    )
    r = repr(plan)
    assert "\n" not in r and len(r) < 300 and "achieved_power=" in r
    html_out = plan._repr_html_()
    _assert_valid_card_html(html_out)
    assert "Evaluated grid" in html_out
    assert "achieved power" in html_out


def test_html_escaping_prevents_script_injection() -> None:
    xss = "<script>alert('xss')</script>"
    wide = pd.DataFrame(
        {
            f"{xss}_1": [1, 2, 3, 1, 2, 3, 1, 2],
            f"{xss}_2": [1, 2, 3, 2, 2, 3, 1, 2],
            f"{xss}_3": [1, 2, 3, 1, 3, 3, 1, 2],
        },
        index=[f"u{i}" for i in range(8)],
    )
    rf = RatingFrame.from_wide(wide)
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3],
        coders="rater_id",
        design="human_panel",
    )
    alpha_res = dataclasses.replace(study.alpha(), design=xss, notes=(xss,))
    boot_res = dataclasses.replace(
        study.alpha().bootstrap(scheme="units", n_resamples=20, random_state=1),
        design=xss,
    )
    jack_res = study.alpha().coder_jackknife()
    gwet_res = dataclasses.replace(study.gwet(), design=xss)
    kappa_res = dataclasses.replace(study.kappa(), design=xss)
    icc_res = dataclasses.replace(study.icc(), design=xss)
    gt_res = dataclasses.replace(study.g_theory(k=[1, 2]), design=xss)

    for res in (alpha_res, boot_res, jack_res, gwet_res, kappa_res, icc_res, gt_res):
        html_out = res._repr_html_()
        _assert_valid_card_html(html_out)
        assert "<script>" not in html_out
        assert "&lt;script&gt;" in html_out


# -- .summary_frame(bootstrap=...) ---------------------------------------------------


def test_summary_frame_across_all_5_metric_results() -> None:
    study = _make_study_with_failures()

    # 1. AlphaResult (no analytical low/high)
    alpha_res = study.alpha()
    pd.testing.assert_frame_equal(alpha_res.summary_frame(), alpha_res.to_frame())
    alpha_boot = alpha_res.bootstrap(scheme="units", n_resamples=40, random_state=5, alpha_min=0.5)
    alpha_sf = alpha_res.summary_frame(bootstrap=alpha_boot)
    assert not any(c.endswith(("_x", "_y")) for c in alpha_sf.columns)
    for col in ("low", "high", "n_failed", "p_below_min", "method_used", "fallback_reason"):
        assert col in alpha_sf.columns
    assert list(alpha_sf["estimate"]) == list(alpha_res.to_frame()["estimate"])
    np.testing.assert_allclose(alpha_sf["low"].to_numpy(), alpha_boot.to_frame()["low"].to_numpy())
    np.testing.assert_allclose(
        alpha_sf["high"].to_numpy(), alpha_boot.to_frame()["high"].to_numpy()
    )

    # 2. GwetResult (has analytical low/high -> prefixed boot_*)
    gwet_res = study.gwet()
    pd.testing.assert_frame_equal(gwet_res.summary_frame(), gwet_res.to_frame())
    gwet_boot = gwet_res.bootstrap(n_resamples=40, random_state=5)
    gwet_sf = gwet_res.summary_frame(bootstrap=gwet_boot)
    assert not any(c.endswith(("_x", "_y")) for c in gwet_sf.columns)
    for col in ("low", "high", "boot_low", "boot_high", "boot_n_failed", "boot_method_used"):
        assert col in gwet_sf.columns
    np.testing.assert_allclose(gwet_sf["low"].to_numpy(), gwet_res.to_frame()["low"].to_numpy())
    np.testing.assert_allclose(
        gwet_sf["boot_low"].to_numpy(), gwet_boot.to_frame()["low"].to_numpy()
    )

    # 3. KappaResult (has analytical low/high -> prefixed boot_*)
    kappa_res = study.kappa()
    pd.testing.assert_frame_equal(kappa_res.summary_frame(), kappa_res.to_frame())
    kappa_boot = kappa_res.bootstrap(n_resamples=40, random_state=5)
    kappa_sf = kappa_res.summary_frame(bootstrap=kappa_boot)
    assert not any(c.endswith(("_x", "_y")) for c in kappa_sf.columns)
    for col in ("low", "high", "boot_low", "boot_high", "boot_n_failed", "boot_method_used"):
        assert col in kappa_sf.columns
    np.testing.assert_allclose(
        kappa_sf["boot_high"].to_numpy(), kappa_boot.to_frame()["high"].to_numpy()
    )

    # 4. ICCResult (has analytical low/high -> prefixed boot_*)
    icc_res = study.icc()
    pd.testing.assert_frame_equal(icc_res.summary_frame(), icc_res.to_frame())
    icc_boot = icc_res.bootstrap(n_resamples=40, random_state=5)
    icc_sf = icc_res.summary_frame(bootstrap=icc_boot)
    assert not any(c.endswith(("_x", "_y")) for c in icc_sf.columns)
    for col in ("low", "high", "boot_low", "boot_high", "boot_n_failed", "boot_method_used"):
        assert col in icc_sf.columns
    np.testing.assert_allclose(icc_sf["boot_low"].to_numpy(), icc_boot.to_frame()["low"].to_numpy())

    # 5. GTheoryResult (no analytical low/high -> low/high directly)
    gt_res = study.g_theory(k=[1, 2])
    pd.testing.assert_frame_equal(gt_res.summary_frame(), gt_res.to_frame())
    gt_boot = gt_res.bootstrap(n_resamples=40, random_state=5)
    gt_sf = gt_res.summary_frame(bootstrap=gt_boot)
    assert not any(c.endswith(("_x", "_y")) for c in gt_sf.columns)
    for col in ("low", "high", "n_failed", "method_used"):
        assert col in gt_sf.columns
    np.testing.assert_allclose(gt_sf["low"].to_numpy(), gt_boot.to_frame()["low"].to_numpy())

    with pytest.raises(TypeError, match="BootstrapResult"):
        alpha_res.summary_frame(bootstrap="not-a-bootstrap")  # type: ignore[arg-type]


# -- Zero-rebootstrap ComparisonResult.at_margin() ----------------------------------


@pytest.mark.parametrize("method", ["percentile", "bca"])
@pytest.mark.parametrize("test", ["non_inferiority", "equivalence"])
@pytest.mark.parametrize("adjust", ["none", "holm", "fdr_bh"])
def test_at_margin_exact_parity_with_fresh_compare(method: Any, test: Any, adjust: Any) -> None:
    study = _make_comparison_study(with_failures=True)
    seed = 2026
    n_resamples = 120
    margin = 0.08

    # 1. Fresh compare with test/margin/adjust directly
    fresh = study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        method=method,
        margin=margin,
        test=test,
        adjust=adjust,
        n_resamples=n_resamples,
        random_state=seed,
    )

    # 2. Starting from an untested comparison (margin=None, test=None)
    base_none = study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        method=method,
        n_resamples=n_resamples,
        random_state=seed,
    )
    from_none = base_none.at_margin(margin, test=test, adjust=adjust)

    # 3. Starting from a comparison originally run at a different margin and test
    other_test: Any = "equivalence" if test == "non_inferiority" else "non_inferiority"
    base_other = study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        method=method,
        margin=0.25,
        test=other_test,
        adjust="none",
        n_resamples=n_resamples,
        random_state=seed,
    )
    from_other = base_other.at_margin(margin, test=test, adjust=adjust)

    # Original objects are immutable
    assert base_none.margin is None and base_none.test is None and not base_none.verdicts
    assert base_other.margin == 0.25 and base_other.test == other_test

    for derived in (from_none, from_other):
        assert derived.margin == fresh.margin
        assert derived.test == fresh.test
        assert derived.p_adjust == fresh.p_adjust
        assert dict(derived.verdicts) == dict(fresh.verdicts)
        assert dict(derived.p_values).keys() == dict(fresh.p_values).keys()
        for k in fresh.p_values:
            if math.isnan(fresh.p_values[k]):
                assert math.isnan(derived.p_values[k])
            else:
                assert derived.p_values[k] == fresh.p_values[k]
        assert dict(derived.adjusted_p_values).keys() == dict(fresh.adjusted_p_values).keys()
        for k in fresh.adjusted_p_values:
            if math.isnan(fresh.adjusted_p_values[k]):
                assert math.isnan(derived.adjusted_p_values[k])
            else:
                assert derived.adjusted_p_values[k] == fresh.adjusted_p_values[k]
        assert derived.notes == fresh.notes
        # JSON schema v1 parity
        assert json.loads(derived.to_json())["schema_version"] == 1
        assert set(json.loads(derived.to_json()).keys()) == set(json.loads(fresh.to_json()).keys())


def test_at_margin_defaults_and_validation_and_speed() -> None:
    rf_a = simulate_ratings("nominal", [1, 2, 3], n_units=40, n_coders=3, alpha=0.8, random_state=1)
    rf_b = simulate_ratings("nominal", [1, 2, 3], n_units=40, n_coders=3, alpha=0.8, random_state=2)
    df = pd.concat(
        [
            rf_a.to_frame().assign(condition_id="a", model_id="m1"),
            rf_b.to_frame().assign(condition_id="b", model_id="m1"),
        ],
        ignore_index=True,
    )
    study = ReliabilityStudy(
        RatingFrame.from_long(df, condition_id="condition_id", model_id="model_id"),
        measurement="nominal",
        values=[1, 2, 3],
        coders=["rater_id", "condition_id"],
        design="prompt_robustness",
    )
    base = study.compare(
        {"condition_id": "a"},
        {"condition_id": "b"},
        method="bca",
        n_resamples=500,
        random_state=9,
    )

    # Default test is "non_inferiority", default adjust is self.p_adjust ("none")
    t0 = time.perf_counter()
    res_ni = base.at_margin(0.10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_ni.test == "non_inferiority"
    assert res_ni.p_adjust == "none"
    assert elapsed_ms < 50.0

    # Preserves existing test and adjust when omitted
    res_eq = base.at_margin(0.12, test="equivalence", adjust="holm")
    res_eq2 = res_eq.at_margin(0.05)
    assert res_eq2.test == "equivalence"
    assert res_eq2.p_adjust == "holm"

    # Rejects invalid inputs
    for bad_margin in (0, -0.05, math.nan, math.inf, True, "0.05"):
        with pytest.raises(DesignError, match="margin must be"):
            base.at_margin(bad_margin)  # type: ignore[arg-type]

    with pytest.raises(DesignError, match="test must be one of"):
        base.at_margin(0.05, test="superiority")  # type: ignore[arg-type]

    with pytest.raises(DesignError, match="adjust must be one of"):
        base.at_margin(0.05, adjust="bonferroni")  # type: ignore[arg-type]
