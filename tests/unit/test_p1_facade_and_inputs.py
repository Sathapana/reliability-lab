"""Unit tests for P1 zero-ceremony inputs, values='observed', facade, and CLI JSONL/alignment."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import reliability_lab as rl
import reliability_lab.alpha
from reliability_lab import (
    AlignmentResult,
    AlphaResult,
    Design,
    DesignError,
    GTheoryResult,
    GwetResult,
    ICCResult,
    KappaResult,
    RatingFrame,
    ReliabilityStudy,
    SchemaError,
)
from reliability_lab.cli import main as cli_main
from reliability_lab.cli.config import _build_study, _CliError, _load_toml, _read_table
from reliability_lab.cli.init import VALID_INIT_DESIGNS, render_study_toml

pytestmark = pytest.mark.filterwarnings("ignore::reliability_lab.CategorySkewWarning")


def _human_records() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ratings = [
        ("u1", "r1", "A"),
        ("u1", "r2", "A"),
        ("u1", "r3", "A"),
        ("u2", "r1", "B"),
        ("u2", "r2", "B"),
        ("u2", "r3", "B"),
        ("u3", "r1", "C"),
        ("u3", "r2", "C"),
        ("u3", "r3", "A"),
        ("u4", "r1", "A"),
        ("u4", "r2", "B"),
        ("u4", "r3", "A"),
        ("u5", "r1", "B"),
        ("u5", "r2", "B"),
        ("u5", "r3", "B"),
        ("u6", "r1", "C"),
        ("u6", "r2", "C"),
        ("u6", "r3", "C"),
    ]
    for unit_id, rater_id, value in ratings:
        rows.append({"unit_id": unit_id, "rater_id": rater_id, "value": value})
    return rows


def _mixed_alignment_records(*, include_consensus: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    truth = ["A", "B", "C", "A", "B", "C", "A", "B", "C", "A", "B", "C"]
    for idx, val in enumerate(truth):
        unit = f"u{idx}"
        alt = {"A": "B", "B": "C", "C": "A"}[val]
        # Two human raters
        rows.append({"unit_id": unit, "rater_id": "h1", "value": val})
        rows.append(
            {
                "unit_id": unit,
                "rater_id": "h2",
                "value": alt if idx in (1, 7) else val,
            }
        )
        if include_consensus:
            rows.append({"unit_id": unit, "rater_id": "consensus", "value": val})
        # Two LLM judges
        rows.append(
            {
                "unit_id": unit,
                "rater_id": "llm_a",
                "value": alt if idx == 2 else val,
                "model_id": "gpt_judge",
                "model_family": "openai",
                "condition_id": "v1",
            }
        )
        rows.append(
            {
                "unit_id": unit,
                "rater_id": "llm_b",
                "value": alt if idx in (2, 5, 8) else val,
                "model_id": "claude_judge",
                "model_family": "anthropic",
                "condition_id": "v1",
            }
        )
    return rows


# -- Task 1: Zero-ceremony inputs ---------------------------------------------


def test_from_long_accepts_columnar_dict_and_records() -> None:
    records = _human_records()
    df = pd.DataFrame.from_records(records)
    col_dict = {
        "unit_id": [r["unit_id"] for r in records],
        "rater_id": [r["rater_id"] for r in records],
        "value": [r["value"] for r in records],
    }

    rf_df = RatingFrame.from_long(df)
    rf_dict = RatingFrame.from_long(col_dict)
    rf_recs = RatingFrame.from_long(records)
    rf_from_recs = RatingFrame.from_records(records)

    assert rf_dict.fingerprint() == rf_df.fingerprint()
    assert rf_recs.fingerprint() == rf_df.fingerprint()
    assert rf_from_recs.fingerprint() == rf_df.fingerprint()

    with pytest.raises(SchemaError, match="cannot build ratings table"):
        RatingFrame.from_long({"unit_id": ["u1", "u2"], "rater_id": ["r1"], "value": [1, 2]})
    with pytest.raises(SchemaError, match="empty"):
        RatingFrame.from_long([])
    with pytest.raises(SchemaError, match="empty"):
        RatingFrame.from_records([])
    with pytest.raises(SchemaError, match="mapping"):
        RatingFrame.from_records([1, 2, 3])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="sequence of mappings"):
        RatingFrame.from_records("not-records")  # type: ignore[arg-type]


def test_from_wide_accepts_dict_and_2d_ndarray() -> None:
    wide_dict: dict[str, list[Any]] = {
        "r1": [1, 2, 3, 1, 2, 3],
        "r2": [1, 2, np.nan, 1, 2, 3],
        "r3": [1, 2, 3, 2, 2, 3],
    }
    rf_dict = RatingFrame.from_wide(wide_dict)
    rf_df = RatingFrame.from_wide(pd.DataFrame(wide_dict))
    assert rf_dict.fingerprint() == rf_df.fingerprint()
    assert len(rf_dict) == 17
    assert rf_dict.n_units == 6

    arr = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, np.nan, 3.0],
            [1.0, 1.0, 2.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ]
    )
    rf_arr = RatingFrame.from_wide(arr)
    frame_arr = rf_arr.to_frame()
    assert set(frame_arr["unit_id"]) == {f"unit_{i}" for i in range(6)}
    assert set(frame_arr["rater_id"]) == {"rater_0", "rater_1", "rater_2"}
    assert len(rf_arr) == 17

    with pytest.raises(SchemaError, match="2D"):
        RatingFrame.from_wide(np.array([1, 2, 3]))
    with pytest.raises(SchemaError, match="empty"):
        RatingFrame.from_wide({})
    with pytest.raises(SchemaError, match="cannot build wide"):
        RatingFrame.from_wide({"r1": [1, 2], "r2": [1]})


@pytest.mark.parametrize("ext", [".jsonl", ".ndjson"])
def test_from_jsonl_reads_records_and_validates_errors(tmp_path: Path, ext: str) -> None:
    records = _human_records()
    log_path = tmp_path / f"ratings{ext}"
    lines = ["", json.dumps(records[0]), "   ", *[json.dumps(r) for r in records[1:]], ""]
    log_path.write_text("\n".join(lines), encoding="utf-8")

    rf_jsonl = RatingFrame.from_jsonl(log_path)
    rf_expected = RatingFrame.from_records(records)
    assert rf_jsonl.fingerprint() == rf_expected.fingerprint()

    bad_json = tmp_path / f"bad{ext}"
    bad_json.write_text('{"unit_id": "u1", "rater_id": "r1", "value": "A"}\n{broken\n', "utf-8")
    with pytest.raises(SchemaError, match="malformed JSON on line 2"):
        RatingFrame.from_jsonl(bad_json)

    non_obj = tmp_path / f"list{ext}"
    non_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="expected a JSON object on line 1"):
        RatingFrame.from_jsonl(non_obj)

    empty = tmp_path / f"empty{ext}"
    empty.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(SchemaError, match="empty"):
        RatingFrame.from_jsonl(empty)


# -- Task 2: values="observed", consensus, and study.alignment() --------------


def test_study_values_observed_matches_explicit_observed_values() -> None:
    rf = RatingFrame.from_records(_human_records())
    study_obs = ReliabilityStudy(
        rf,
        measurement="nominal",
        values="observed",
        coders="rater_id",
        design="human_panel",
    )
    study_exp = ReliabilityStudy(
        rf,
        measurement="nominal",
        values=rf.observed_values(),
        coders="rater_id",
        design="human_panel",
    )
    assert study_obs.values == study_exp.values == ("A", "B", "C")
    assert study_obs.alpha().alpha == pytest.approx(study_exp.alpha().alpha)

    with pytest.raises(DesignError, match="values must be a sequence"):
        ReliabilityStudy(
            rf,
            measurement="nominal",
            values="not_observed",
            coders="rater_id",
            design="human_panel",
        )


def test_study_alignment_guards_and_derivation() -> None:
    rf_human = RatingFrame.from_records(_human_records())
    with pytest.raises(DesignError, match="coders is required"):
        ReliabilityStudy(rf_human, measurement="nominal", values="observed", design="human_panel")
    with pytest.raises(DesignError, match="consensus is only valid"):
        ReliabilityStudy(
            rf_human,
            measurement="nominal",
            values="observed",
            coders="rater_id",
            design="human_panel",
            consensus="r1",
        )

    human_study = ReliabilityStudy(
        rf_human,
        measurement="nominal",
        values="observed",
        coders="rater_id",
        design="human_panel",
    )
    with pytest.raises(DesignError, match="requires design='human_llm_alignment'"):
        human_study.alignment()

    mixed_df = pd.DataFrame.from_records(_mixed_alignment_records(include_consensus=True))
    rf_mixed = RatingFrame.from_long(
        mixed_df,
        model_id="model_id",
        model_family="model_family",
        condition_id="condition_id",
    )
    align_study = ReliabilityStudy(
        rf_mixed,
        measurement="nominal",
        values="observed",
        design="human_llm_alignment",
        consensus="consensus",
    )
    assert align_study.consensus == "consensus"
    for pooled_method in ("alpha", "gwet", "kappa", "icc", "g_theory"):
        with pytest.raises(DesignError, match="does not pool human and LLM ratings"):
            getattr(align_study, pooled_method)()
    for pooled_metric in ("gwet", "kappa", "icc", "g_theory"):
        with pytest.raises(DesignError, match="does not pool human and LLM ratings"):
            rl.evaluate(mixed_df, metric=pooled_metric, consensus="consensus")

    res = align_study.alignment()
    assert isinstance(res, AlignmentResult)
    assert res.consensus_alignment is not None

    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.model_selection import KFold

        dev, test = align_study.holdout(KFold(n_splits=2, shuffle=False))
        assert dev.consensus == "consensus"
        assert test.consensus == "consensus"
        assert dev.alignment().consensus_alignment is not None


# -- Task 3: Top-level progressive-disclosure facade & no shadowing -----------


def test_alpha_submodule_not_shadowed() -> None:
    assert "alpha" not in rl.__all__
    assert reliability_lab.alpha.Distance is rl.Distance
    assert hasattr(reliability_lab.alpha, "compute_alpha")


def test_facade_krippendorff_alpha_across_inputs() -> None:
    arr = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, np.nan, 3.0],
            [1.0, 1.0, 2.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ]
    )
    wide_dict: dict[str, list[Any]] = {
        "r1": arr[:, 0].tolist(),
        "r2": arr[:, 1].tolist(),
        "r3": arr[:, 2].tolist(),
    }
    wide_df = pd.DataFrame(wide_dict, index=[f"unit_{i}" for i in range(len(arr))])
    rf_ref = RatingFrame.from_wide(arr)
    long_df = rf_ref.to_frame()[["unit_id", "rater_id", "value"]]
    records = long_df.to_dict(orient="records")
    col_dict = {k: long_df[k].tolist() for k in ("unit_id", "rater_id", "value")}
    study = ReliabilityStudy(
        rf_ref,
        measurement="nominal",
        values="observed",
        coders="rater_id",
        design="human_panel",
    )

    expected = study.alpha().alpha
    sources: tuple[rl.facade.DataInput, ...] = (
        arr,
        wide_dict,
        wide_df,
        long_df,
        records,
        col_dict,
        rf_ref,
        study,
    )
    for src in sources:
        res = rl.krippendorff_alpha(src)
        assert isinstance(res, AlphaResult)
        assert res.alpha == pytest.approx(expected)


def test_facade_krippendorff_alpha_infers_inter_model_for_llm_logs() -> None:
    rows = [
        {
            "unit_id": f"u{u}",
            "rater_id": m,
            "value": (u % 3) + 1 if not (u == 0 and m == "m1") else 2,
            "model_id": m,
            "model_family": fam,
            "condition_id": "c1",
        }
        for u in range(10)
        for m, fam in (("m1", "f1"), ("m2", "f2"), ("m3", "f3"))
    ]
    res = rl.krippendorff_alpha(rows, measurement="ordinal")
    assert res.design == "inter_model"
    assert res.coders == ("model_id",)
    assert res.alpha > 0.7


def test_facade_alignment_and_evaluate_dispatch() -> None:
    mixed_records = _mixed_alignment_records(include_consensus=True)
    mixed_df = pd.DataFrame.from_records(mixed_records)

    res_rec = rl.alignment(mixed_records, consensus="consensus")
    res_df = rl.alignment(mixed_df, consensus="consensus")
    res_eval_auto = rl.evaluate(mixed_records, consensus="consensus")
    res_eval_explicit = rl.evaluate(
        mixed_df, metric="alignment", design="human_llm_alignment", consensus="consensus"
    )
    assert isinstance(res_rec, AlignmentResult)
    assert isinstance(res_df, AlignmentResult)
    assert isinstance(res_eval_auto, AlignmentResult)
    assert isinstance(res_eval_explicit, AlignmentResult)
    assert res_rec.human_alpha is not None and res_df.human_alpha is not None
    assert res_rec.human_alpha.alpha == pytest.approx(res_df.human_alpha.alpha)

    # Numeric wide matrix across all companion metrics via rl.evaluate
    mat = np.array(
        [
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 3],
            [4, 4, 4],
            [1, 2, 1],
            [2, 2, 3],
            [3, 3, 4],
            [4, 3, 4],
        ],
        dtype=float,
    )
    assert isinstance(rl.evaluate(mat, metric="alpha"), AlphaResult)
    assert isinstance(rl.evaluate(mat, metric="gwet"), GwetResult)
    assert isinstance(rl.evaluate(mat, metric="kappa"), KappaResult)
    assert isinstance(rl.evaluate(mat, metric="icc", measurement="interval"), ICCResult)
    assert isinstance(rl.evaluate(mat, metric="g_theory", measurement="interval"), GTheoryResult)

    with pytest.raises(DesignError, match="unknown metric"):
        rl.evaluate(mat, metric="bogus")  # type: ignore[arg-type]


# -- Task 4: CLI .jsonl/.ndjson & human_llm_alignment support -----------------


@pytest.mark.parametrize("ext", [".jsonl", ".ndjson"])
def test_cli_evaluate_reads_jsonl_and_ndjson(tmp_path: Path, ext: str) -> None:
    records = _human_records()
    log_path = tmp_path / f"ratings{ext}"
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    csv_path = tmp_path / "ratings.csv"
    pd.DataFrame.from_records(records).to_csv(csv_path, index=False)

    toml_path = tmp_path / "study.toml"
    toml_path.write_text(
        """
[study]
measurement = "nominal"
values = "observed"
coders = "rater_id"
design = "human_panel"
""".lstrip(),
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "out_jsonl.json"
    out_csv = tmp_path / "out_csv.json"
    assert cli_main(["evaluate", str(toml_path), str(log_path), "-o", str(out_jsonl)]) == 0
    assert cli_main(["evaluate", str(toml_path), str(csv_path), "-o", str(out_csv)]) == 0

    j_payload = json.loads(out_jsonl.read_text(encoding="utf-8"))
    c_payload = json.loads(out_csv.read_text(encoding="utf-8"))
    assert j_payload["estimates"]["as_missing"]["alpha"] == pytest.approx(
        c_payload["estimates"]["as_missing"]["alpha"]
    )

    bad_path = tmp_path / f"malformed{ext}"
    bad_path.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(_CliError, match="malformed JSON"):
        _read_table(bad_path)
    assert cli_main(["evaluate", str(toml_path), str(bad_path)]) == 1

    empty_path = tmp_path / f"empty{ext}"
    empty_path.write_text("\n", encoding="utf-8")
    with pytest.raises(_CliError, match="empty"):
        _read_table(empty_path)


def test_cli_init_and_config_human_llm_alignment(tmp_path: Path) -> None:
    assert "human_llm_alignment" in VALID_INIT_DESIGNS
    toml_text = render_study_toml(design="human_llm_alignment", measurement="nominal")
    assert 'design = "human_llm_alignment"' in toml_text
    assert 'consensus = "consensus"' in toml_text

    toml_path = tmp_path / "alignment.toml"
    assert cli_main(["init", str(toml_path), "--design", "human_llm_alignment"]) == 0
    assert toml_path.is_file()

    # Verify [study].consensus is accepted and passed through to ReliabilityStudy
    records = _mixed_alignment_records(include_consensus=True)
    log_path = tmp_path / "mixed.jsonl"
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    custom_toml = tmp_path / "study_consensus.toml"
    custom_toml.write_text(
        """
[study]
measurement = "nominal"
values = "observed"
design = "human_llm_alignment"
consensus = "consensus"
ratings = "mixed.jsonl"
""".lstrip(),
        encoding="utf-8",
    )
    import argparse

    cfg = _load_toml(custom_toml)
    ns = argparse.Namespace(ratings_opt=[], ratings=[], trace=None, units=None)
    study, _, _ = _build_study(cfg, custom_toml, ns)
    assert study.design is Design.HUMAN_LLM_ALIGNMENT
    assert study.consensus == "consensus"
    res = study.alignment()
    assert res.consensus_alignment is not None
