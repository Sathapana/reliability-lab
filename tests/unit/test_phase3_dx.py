"""Tests for Phase 3 DX improvements: from_wide, auto-columns, CLI init, Markdown & lazy plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reliability_lab import (
    RatingFrame,
    ReliabilityStudy,
    SchemaError,
    plan_krippendorff,
)
from reliability_lab.cli import main


def test_from_long_auto_columns_and_ambiguity() -> None:
    df1 = pd.DataFrame(
        {
            "unit_id": ["u1", "u1", "u2", "u2"],
            "rater_id": ["r1", "r2", "r1", "r2"],
            "value": [1, 1, 2, 2],
        }
    )
    rf1 = RatingFrame.from_long(df1)
    assert len(rf1) == 4

    df2 = pd.DataFrame(
        {
            "unit": ["u1", "u1", "u2", "u2"],
            "rater": ["r1", "r2", "r1", "r2"],
            "value": [1, 2, 1, 2],
        }
    )
    rf2 = RatingFrame.from_long(df2)
    assert rf2.n_units == 2

    df_amb = pd.DataFrame(
        {
            "unit": ["u1", "u1"],
            "unit_id": ["u1", "u1"],
            "rater_id": ["r1", "r2"],
            "value": [1, 1],
        }
    )
    with pytest.raises(SchemaError, match="multiple canonical columns"):
        RatingFrame.from_long(df_amb)

    df_missing = pd.DataFrame({"item": ["u1"], "rater_id": ["r1"], "value": [1]})
    with pytest.raises(SchemaError, match="missing required argument unit="):
        RatingFrame.from_long(df_missing)


def test_from_wide_matrix_and_errors() -> None:
    wide = pd.DataFrame(
        {"r1": [1, 2, np.nan, 3], "r2": [1, 2, 3, 3], "r3": [1, 2, 3, 2]},
        index=["u1", "u2", "u3", "u4"],
    )
    rf = RatingFrame.from_wide(wide)
    assert len(rf) == 11
    assert rf.n_units == 4

    wide_col = wide.reset_index(names="item")
    rf_col = RatingFrame.from_wide(wide_col, unit="item", raters=["r1", "r2"])
    assert len(rf_col) == 7

    dup_idx = pd.DataFrame({"r1": [1, 2], "r2": [1, 2]}, index=["u1", "u1"])
    with pytest.raises(SchemaError, match="duplicate unit labels"):
        RatingFrame.from_wide(dup_idx)


def test_cli_init_and_usage_hint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["init", "--stdout", "--design", "prompt_robustness", "--measurement", "ordinal"])
    assert code == 0
    out = capsys.readouterr().out
    assert 'design = "prompt_robustness"' in out
    assert 'measurement = "ordinal"' in out

    toml_path = tmp_path / "study.toml"
    assert main(["init", str(toml_path)]) == 0
    assert toml_path.exists()
    assert main(["init", str(toml_path)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["init", str(toml_path), "--force"]) == 0

    assert main(["evaluate"]) == 1
    err = capsys.readouterr().err
    assert "usage:" in err


def test_to_markdown_and_lazy_plots(tmp_path: Path) -> None:
    wide = pd.DataFrame(
        {"r1": [1, 2, 3, 1, 2], "r2": [1, 2, 3, 2, 2], "r3": [1, 2, 3, 1, 3]},
        index=[f"u{i}" for i in range(5)],
    )
    rf = RatingFrame.from_wide(wide)
    study = ReliabilityStudy(
        rf,
        measurement="nominal",
        values=[1, 2, 3],
        coders="rater_id",
        design="human_panel",
    )
    alpha_res = study.alpha()
    boot = alpha_res.bootstrap(scheme="units", n_resamples=40, random_state=3)
    jack = alpha_res.coder_jackknife()
    gwet_res = study.gwet()
    kappa_res = study.kappa()
    icc_res = study.icc()
    gt_res = study.g_theory(k=[1, 2])
    plan = plan_krippendorff(alpha_min=0.80, smallest_prevalence=0.25)

    md_path = tmp_path / "alpha.md"
    md = alpha_res.to_markdown(md_path)
    assert md_path.read_text(encoding="utf-8") == md
    assert "| estimate |" in md
    for res in (boot, jack, gwet_res, kappa_res, icc_res, gt_res, plan):
        assert "| " in res.to_markdown()

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for fig in (
        alpha_res.plot_coincidence(),
        boot.plot_forest(),
        jack.plot_influence(),
        gwet_res.plot_forest(),
        kappa_res.plot_forest(),
        icc_res.plot_forest(),
    ):
        assert len(fig.axes) >= 1
        plt.close(fig)
