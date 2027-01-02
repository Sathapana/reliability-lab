"""Tests for the static Hugging Face Space analysis backend and asset sync."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from reliability_lab import __version__

SPACE_DIR = Path(__file__).resolve().parents[2] / "spaces" / "reliability-lab-static"
EXAMPLES_DIR = SPACE_DIR / "examples"


def _load_analysis() -> ModuleType:
    path = SPACE_DIR / "analysis.py"
    spec = importlib.util.spec_from_file_location("spaces_static_analysis", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_js_window_json(path: Path, variable: str) -> Any:
    text = path.read_text(encoding="utf-8")
    prefix = f"window.{variable} = "
    idx = text.find(prefix)
    assert idx != -1, f"{path.name} missing {prefix}"
    body = text[idx + len(prefix) :].strip()
    assert body.endswith(";")
    return json.loads(body[:-1])


def test_krippendorff_2011_human_panel_ordinal() -> None:
    analysis = _load_analysis()
    inspected = json.loads(analysis.inspect_table(str(EXAMPLES_DIR / "krippendorff_2011.csv")))
    assert inspected["ok"] is True
    assert inspected["design"] == "human_panel"
    assert inspected["consensus"] is None
    assert inspected["guesses"]["unit"] == "unit"
    assert inspected["guesses"]["rater"] == "observer"
    assert inspected["guesses"]["value"] == "score"
    assert inspected["guesses"]["model_id"] is None

    out = json.loads(
        analysis.run(
            json.dumps(
                {
                    "unit": "unit",
                    "rater": "observer",
                    "value": "score",
                    "status": None,
                    "design": "human_panel",
                    "measurement": "ordinal",
                    "values": ["1", "2", "3", "4", "5"],
                    "scheme": "units",
                    "method": "percentile",
                    "n_resamples": 200,
                    "seed": 7,
                }
            )
        )
    )
    assert out["ok"] is True
    assert out["mode"] == "alpha"
    assert out["version"] == __version__
    assert out["summary"]["design"] == "human_panel"
    assert out["summary"]["alpha"] == pytest.approx(0.815, abs=0.002)
    assert out["summary"]["interval"]["low"] < out["summary"]["interval"]["high"]
    assert "low" in out["estimates"]["columns"]
    assert "high" in out["estimates"]["columns"]
    assert json.loads(out["report_json"])["alpha"]["design"] == "human_panel"
    assert "Krippendorff" in out["report_md"] or "as_missing" in out["report_md"]


def test_sentiment_panel_human_panel_nominal_bca() -> None:
    analysis = _load_analysis()
    inspected = json.loads(analysis.inspect_table(str(EXAMPLES_DIR / "sentiment_panel.csv")))
    assert inspected["ok"] is True
    assert inspected["design"] == "human_panel"
    assert inspected["guesses"]["status"] == "status"

    out = json.loads(
        analysis.run(
            json.dumps(
                {
                    "unit": "item",
                    "rater": "annotator",
                    "value": "label",
                    "status": "status",
                    "design": "human_panel",
                    "measurement": "nominal",
                    "values": inspected["values"],
                    "abstain_as": "missing",
                    "inapplicable_as": "missing",
                    "scheme": "units",
                    "method": "bca",
                    "n_resamples": 200,
                    "seed": 7,
                }
            )
        )
    )
    assert out["ok"] is True
    assert out["mode"] == "alpha"
    assert math.isfinite(out["summary"]["alpha"])
    iv = out["summary"]["interval"]
    assert iv is not None
    assert iv["method"] == "bca"
    assert iv["method_used"] in ("bca", "percentile")
    assert math.isfinite(iv["low"]) and math.isfinite(iv["high"])
    assert iv["low"] < iv["high"]
    assert out["influence"] is not None
    assert len(out["coincidence"]["values"]) == 3


def test_human_llm_audit_alignment_with_and_without_consensus() -> None:
    analysis = _load_analysis()
    inspected = json.loads(analysis.inspect_table(str(EXAMPLES_DIR / "human_llm_audit.csv")))
    assert inspected["ok"] is True
    assert inspected["design"] == "human_llm_alignment"
    assert inspected["consensus"] == "consensus"
    assert inspected["guesses"]["unit"] == "unit_id"
    assert inspected["guesses"]["rater"] == "rater_id"
    assert inspected["guesses"]["value"] == "value"
    assert inspected["guesses"]["status"] == "status"
    assert inspected["guesses"]["model_id"] == "model_id"
    assert inspected["guesses"]["condition_id"] == "condition_id"

    base_params: dict[str, Any] = {
        "unit": "unit_id",
        "rater": "rater_id",
        "value": "value",
        "status": "status",
        "model_id": "model_id",
        "condition_id": "condition_id",
        "design": "human_llm_alignment",
        "measurement": "ordinal",
        "values": ["1", "2", "3", "4", "5"],
        "abstain_as": "missing",
        "inapplicable_as": "missing",
        "scheme": "units",
        "method": "bca",
        "n_resamples": 200,
        "seed": 7,
    }

    # With consensus declared
    with_cons = json.loads(analysis.run(json.dumps({**base_params, "consensus": "consensus"})))
    assert with_cons["ok"] is True
    assert with_cons["mode"] == "alignment"
    s = with_cons["summary"]
    assert s["design"] == "human_llm_alignment"
    assert s["has_consensus"] is True
    assert s["n_humans"] == 3
    assert s["n_llms"] == 1
    assert math.isfinite(s["alpha"])
    assert math.isfinite(s["alpha_llm_human"])
    assert math.isfinite(s["alpha_human_human"])
    assert math.isfinite(s["alignment_gap"])
    assert math.isfinite(s["alpha_consensus"])
    assert s["alignment_gap"] == pytest.approx(
        s["alpha_llm_human"] - s["alpha_human_human"], abs=1e-9
    )

    iv = s["interval"]
    assert iv is not None
    assert math.isfinite(iv["low"]) and math.isfinite(iv["high"])
    gap_iv = iv["alignment_gap"]
    assert gap_iv is not None
    assert math.isfinite(gap_iv["low"]) and math.isfinite(gap_iv["high"])
    assert gap_iv["low"] < gap_iv["high"]

    assert with_cons["consensus_estimates"] is not None
    assert len(with_cons["confusion"]) == 2
    panel_conf = with_cons["confusion"][0]
    assert "abstained" in panel_conf["cols"]
    assert "parse_error" in panel_conf["cols"]
    assert len(panel_conf["rows"]) == 5

    # Coverage includes human, consensus, and LLM roles
    roles = {row[0] for row in with_cons["coverage"]["rows"]}
    assert roles == {"human", "consensus", "llm"}

    # Reports are valid JSON and non-empty Markdown
    parsed_report = json.loads(with_cons["report_json"])
    assert parsed_report["alignment"]["design"] == "human_llm_alignment"
    assert parsed_report["bootstrap"] is not None
    assert "Human-LLM Alignment" in with_cons["report_md"]

    # Without consensus declared (all 4 non-LLM raters treated as humans)
    without_cons = json.loads(analysis.run(json.dumps({**base_params, "consensus": None})))
    assert without_cons["ok"] is True
    assert without_cons["mode"] == "alignment"
    assert without_cons["summary"]["has_consensus"] is False
    assert without_cons["summary"]["n_humans"] == 4
    assert without_cons["summary"]["alpha_consensus"] is None
    assert without_cons["consensus_estimates"] is None
    assert len(without_cons["confusion"]) == 1
    assert math.isfinite(without_cons["summary"]["alpha_llm_human"])
    assert math.isfinite(without_cons["summary"]["alignment_gap"])


def test_human_llm_audit_refuses_forced_human_panel_pooling() -> None:
    analysis = _load_analysis()
    inspected = json.loads(analysis.inspect_table(str(EXAMPLES_DIR / "human_llm_audit.csv")))
    assert inspected["ok"] is True

    out = json.loads(
        analysis.run(
            json.dumps(
                {
                    "unit": "unit_id",
                    "rater": "rater_id",
                    "value": "value",
                    "status": "status",
                    "model_id": "model_id",
                    "condition_id": "condition_id",
                    "design": "human_panel",
                    "measurement": "ordinal",
                    "values": ["1", "2", "3", "4", "5"],
                    "abstain_as": "missing",
                    "inapplicable_as": "missing",
                    "scheme": "none",
                }
            )
        )
    )
    assert out["ok"] is False
    assert "DesignError" in out["error"]


def test_inter_model_and_bipolar_measurement(tmp_path: Path) -> None:
    analysis = _load_analysis()
    csv_path = tmp_path / "inter_model.csv"
    rows = ["unit_id,rater_id,value,model_id,condition_id"]
    scores_a = [-2, -1, 0, 1, 2, -2, 0, 2, -1, 1]
    scores_b = [-2, -1, 1, 1, 2, -1, 0, 2, -1, 1]
    for i, (sa, sb) in enumerate(zip(scores_a, scores_b, strict=True), start=1):
        rows.append(f"u{i:02d},m1,{sa},model_a,rubric_v1")
        rows.append(f"u{i:02d},m2,{sb},model_b,rubric_v1")
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    inspected = json.loads(analysis.inspect_table(str(csv_path)))
    assert inspected["ok"] is True
    assert inspected["design"] == "inter_model"

    out = json.loads(
        analysis.run(
            json.dumps(
                {
                    "unit": "unit_id",
                    "rater": "rater_id",
                    "value": "value",
                    "model_id": "model_id",
                    "condition_id": "condition_id",
                    "design": "inter_model",
                    "measurement": "bipolar",
                    "values": ["-2", "-1", "0", "1", "2"],
                    "scheme": "units",
                    "method": "percentile",
                    "n_resamples": 100,
                    "seed": 7,
                }
            )
        )
    )
    assert out["ok"] is True
    assert out["mode"] == "alpha"
    assert out["summary"]["design"] == "inter_model"
    assert out["summary"]["measurement"] == "bipolar"
    assert math.isfinite(out["summary"]["alpha"])


def _without_provenance(payload: Any) -> Any:
    """The payload as JSON, without provenance at any depth: it holds timestamps."""

    def strip(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "provenance"}
        return [strip(v) for v in x] if isinstance(x, list) else x

    return strip(json.loads(json.dumps(payload)))


@pytest.mark.parametrize(
    ("example", "measurement", "overrides"),
    [
        ("krippendorff_2011.csv", "ordinal", {}),
        ("sentiment_panel.csv", "nominal", {"method": "bca", "abstain_as": "neutral"}),
        ("sentiment_panel.csv", "nominal", {"scheme": "none"}),
        ("human_llm_audit.csv", "ordinal", {}),
        ("human_llm_audit.csv", "ordinal", {"design": "inter_model"}),
    ],
)
def test_python_code_reproduces_the_run(
    example: str,
    measurement: str,
    overrides: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis = _load_analysis()
    text = (EXAMPLES_DIR / example).read_text(encoding="utf-8")
    if overrides.get("design") == "inter_model":
        rows = [line.split(",") for line in text.splitlines()]
        llm = [r for r in rows[1:] if r[4]]
        twin = [[*r[:1], "twin", *r[2:4], "twin", r[5]] for r in llm]
        text = "\n".join(",".join(r) for r in [rows[0], *llm, *twin]) + "\n"
    (tmp_path / example).write_text(text, encoding="utf-8")

    inspected = json.loads(analysis.inspect_table(str(tmp_path / example)))
    params = {
        **inspected["guesses"],
        "file_name": example,
        "design": inspected["design"],
        "consensus": inspected["consensus"],
        "values": inspected["values"],
        "measurement": measurement,
        "scheme": "units",
        "method": "percentile",
        "n_resamples": 200,
        "seed": 7,
        **overrides,
    }
    out = json.loads(analysis.run(json.dumps(params)))
    assert out["ok"] is True, out
    assert "np." not in out["python_code"]

    monkeypatch.chdir(tmp_path)
    scope: dict[str, Any] = {}
    exec(out["python_code"], scope)
    report = json.loads(out["report_json"])
    key = "alignment" if out["mode"] == "alignment" else "alpha"
    assert _without_provenance(scope["result"].to_dict()) == _without_provenance(report[key])
    if params["scheme"] == "none":
        assert "intervals" not in scope
    else:
        assert _without_provenance(scope["intervals"].to_dict()) == _without_provenance(
            report["bootstrap"]
        )


def test_units_are_ranked_by_share_of_disagreement() -> None:
    analysis = _load_analysis()
    inspected = json.loads(analysis.inspect_table(str(EXAMPLES_DIR / "krippendorff_2011.csv")))
    params = {
        **inspected["guesses"],
        "design": "human_panel",
        "values": inspected["values"],
        "measurement": "ordinal",
        "scheme": "none",
    }
    out = json.loads(analysis.run(json.dumps(params)))
    column = out["per_unit"]["columns"].index("share_of_disagreement")
    shares = [row[column] for row in out["per_unit"]["rows"]]
    assert shares == sorted(shares, reverse=True)
    assert min(shares) > 0
    assert sum(shares) == pytest.approx(1.0)


def test_static_space_asset_stamps_are_current() -> None:
    """A stale ``?v=`` hash makes browsers run the previous version of a file."""
    for page, assets in {
        "app.js": ["worker.js"],
        "index.html": ["style.css", "analysis_source.js", "examples.js", "app.js"],
    }.items():
        text = (SPACE_DIR / page).read_text(encoding="utf-8")
        for asset in assets:
            content = (SPACE_DIR / asset).read_bytes().replace(b"\r\n", b"\n")
            digest = hashlib.sha256(content).hexdigest()[:10]
            assert f"{asset}?v={digest}" in text, f"run build_assets.py: {asset} changed"


def test_static_space_assets_in_sync() -> None:
    analysis_py = (SPACE_DIR / "analysis.py").read_text(encoding="utf-8")
    embedded_source = _extract_js_window_json(SPACE_DIR / "analysis_source.js", "ANALYSIS_SOURCE")
    assert embedded_source == analysis_py

    embedded_examples = _extract_js_window_json(SPACE_DIR / "examples.js", "EXAMPLE_DATA")
    expected_examples = {
        "krippendorff": (EXAMPLES_DIR / "krippendorff_2011.csv").read_text(encoding="utf-8"),
        "sentiment": (EXAMPLES_DIR / "sentiment_panel.csv").read_text(encoding="utf-8"),
        "human_llm_audit": (EXAMPLES_DIR / "human_llm_audit.csv").read_text(encoding="utf-8"),
    }
    assert embedded_examples == expected_examples

    worker_js = (SPACE_DIR / "worker.js").read_text(encoding="utf-8")
    assert f"reliability-lab=={__version__}" in worker_js
    assert re.search(rf'reliability-lab=={re.escape(__version__)}["\']', worker_js)
