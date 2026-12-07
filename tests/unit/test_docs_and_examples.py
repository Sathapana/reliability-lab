"""Automated guard ensuring examples, study.toml, and README snippets stay runnable."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import reliability_lab as rl
from reliability_lab.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_all_example_scripts_run_cleanly() -> None:
    examples_dir = REPO_ROOT / "examples"
    scripts = sorted(examples_dir.glob("*.py"))
    assert len(scripts) >= 6
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    for script in scripts:
        if script.name == "splits.py" and importlib.util.find_spec("sklearn") is None:
            continue
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"{script.name} failed:\n{proc.stderr}"


def test_example_study_toml_evaluates_with_cli(tmp_path: Path) -> None:
    csv_path = tmp_path / "ratings.csv"
    df = pd.DataFrame(
        {
            "unit_id": [f"u{u}" for u in range(30) for _ in range(3)],
            "rater_id": [r for _ in range(30) for r in ("r1", "r2", "r3")],
            "value": [
                ((u % 5) + 1) if (r != "r3" or u % 10 != 0) else (((u + 1) % 5) + 1)
                for u in range(30)
                for r in ("r1", "r2", "r3")
            ],
            "status": ["observed"] * 90,
        }
    )
    df.to_csv(csv_path, index=False)
    out_json = tmp_path / "report.json"
    code = cli_main(
        [
            "evaluate",
            str(REPO_ROOT / "examples" / "study.toml"),
            str(csv_path),
            "--output",
            str(out_json),
        ]
    )
    assert code == 0
    assert out_json.exists()


def test_readme_judge_bias_snippet_matches_api() -> None:
    rng = np.random.default_rng(7)
    n_units = 15
    df = pd.DataFrame(
        [
            {
                "unit_id": f"item_{u}",
                "rater_id": m,
                "value": "A" if (u + idx) % 2 == 0 else "B",
                "model_id": m,
                "model_family": fam,
                "condition_id": "c1",
                "prompt_tokens": int(rng.integers(50, 150)),
            }
            for u in range(n_units)
            for idx, (m, fam) in enumerate((("m1", "f1"), ("m2", "f2"), ("m3", "f1")))
        ]
    )
    rf = rl.RatingFrame.from_long(
        df,
        model_id="model_id",
        model_family="model_family",
        condition_id="condition_id",
        prompt_tokens="prompt_tokens",
    )
    traces = rl.TraceSidecar.from_frame(
        pd.DataFrame([{"condition_id": "c1", "provider": "p1"}]),
        condition="condition_id",
        provider="provider",
    )
    unit_df = pd.DataFrame(
        {
            "item_id": [f"item_{u}" for u in range(n_units)],
            "len_a": rng.integers(10, 100, size=n_units),
            "len_b": rng.integers(10, 100, size=n_units),
            "gen_family_a": ["f1"] * n_units,
            "gen_family_b": ["f2"] * n_units,
        }
    )
    units = rl.UnitSidecar.from_frame(
        unit_df,
        unit="item_id",
        length_a="len_a",
        length_b="len_b",
        output_family_a="gen_family_a",
        output_family_b="gen_family_b",
    )
    study = rl.ReliabilityStudy(
        rf,
        trace=traces,
        units=units,
        design="inter_model",
        measurement="nominal",
        values=["A", "B", "tie"],
        coders="model_id",
    )
    res = study.alpha()
    boot = res.bootstrap(scheme="units", n_resamples=50, random_state=7)
    assert "within_family" in boot.family_intervals
    assert res.telemetry is not None
    assert "| estimate |" in res.to_markdown()
