"""Performance and parity sanity checks for vectorized data and LLM paths."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from reliability_lab import RatingFrame, ReliabilityStudy, UnitSidecar
from reliability_lab.data import fingerprint_rows


def test_10k_rows_ingestion_and_diagnostics_fast() -> None:
    rng = np.random.default_rng(42)
    n_units = 2500
    n_coders = 4
    units = np.repeat(np.arange(n_units), n_coders)
    raters = np.tile([f"m{i}" for i in range(n_coders)], n_units)
    fams = np.tile(["fam_a", "fam_a", "fam_b", "fam_b"], n_units)
    vals = rng.integers(1, 6, size=n_units * n_coders)
    df = pd.DataFrame(
        {
            "unit_id": units,
            "rater_id": raters,
            "value": vals,
            "model_id": raters,
            "model_family": fams,
            "condition_id": "c1",
            "prompt_tokens": rng.integers(50, 200, size=n_units * n_coders),
            "latency_ms": rng.uniform(10.0, 200.0, size=n_units * n_coders),
        }
    )
    unit_df = pd.DataFrame(
        {
            "unit_id": np.arange(n_units),
            "length": rng.integers(20, 500, size=n_units),
            "output_family": rng.choice(["fam_a", "fam_b"], size=n_units),
        }
    )

    t0 = time.perf_counter()
    rf = RatingFrame.from_long(
        df,
        model_id="model_id",
        model_family="model_family",
        condition_id="condition_id",
        prompt_tokens="prompt_tokens",
        latency_ms="latency_ms",
    )
    us = UnitSidecar.from_frame(
        unit_df, unit="unit_id", length="length", output_family="output_family"
    )
    study = ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4, 5],
        coders=["model_id", "condition_id"],
        design="inter_model",
        units=us,
    )
    res = study.alpha()
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0
    assert "length_bias" in res.diagnostics
    assert "self_enhancement" in res.diagnostics
    assert res.telemetry is not None

    # Fingerprint parity regardless of row order
    fp1 = fingerprint_rows({"u": [1, 2, 3], "v": [1.0, 2.0, None]})
    fp2 = fingerprint_rows({"u": [3, 1, 2], "v": [None, 1, 2]})
    assert fp1 == fp2
