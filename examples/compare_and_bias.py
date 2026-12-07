"""Compare two judge configurations, audit unit bias/telemetry, and export Markdown."""

from __future__ import annotations

import numpy as np
import pandas as pd

import reliability_lab as rl


def main() -> None:
    rng = np.random.default_rng(7)
    n_units = 30
    rows = []
    for u in range(n_units):
        unit = f"item_{u}"
        for cond, err in (("baseline", 0.08), ("candidate", 0.09)):
            for m_idx, (model, fam) in enumerate(
                (("gpt-a", "fam_x"), ("claude-a", "fam_y"), ("gemini-a", "fam_z"))
            ):
                base = (u + m_idx) % 2
                val = "A" if base == 0 else "B"
                if rng.random() < err:
                    val = "B" if val == "A" else "A"
                rows.append(
                    {
                        "unit_id": unit,
                        "rater_id": model,
                        "value": val,
                        "status": "observed",
                        "model_id": model,
                        "model_family": fam,
                        "condition_id": cond,
                        "prompt_tokens": int(rng.integers(100, 200)),
                        "latency_ms": float(rng.uniform(30.0, 120.0)),
                    }
                )
    df = pd.DataFrame(rows)
    rf = rl.RatingFrame.from_long(
        df,
        status="status",
        model_id="model_id",
        model_family="model_family",
        condition_id="condition_id",
        prompt_tokens="prompt_tokens",
        latency_ms="latency_ms",
    )
    traces = rl.TraceSidecar.from_frame(
        pd.DataFrame(
            [
                {"condition_id": "baseline", "provider": "p1", "prompt_hash": "h1"},
                {"condition_id": "candidate", "provider": "p1", "prompt_hash": "h2"},
            ]
        ),
        condition="condition_id",
        provider="provider",
        prompt_hash="prompt_hash",
    )
    units = rl.UnitSidecar.from_frame(
        pd.DataFrame(
            {
                "unit_id": [f"item_{u}" for u in range(n_units)],
                "length_a": rng.integers(50, 300, size=n_units),
                "length_b": rng.integers(50, 300, size=n_units),
                "output_family_a": rng.choice(["fam_x", "fam_y"], size=n_units),
                "output_family_b": rng.choice(["fam_y", "fam_z"], size=n_units),
            }
        ),
        unit="unit_id",
        length_a="length_a",
        length_b="length_b",
        output_family_a="output_family_a",
        output_family_b="output_family_b",
    )
    study = rl.ReliabilityStudy(
        rf,
        measurement="nominal",
        values=["A", "B"],
        coders=["model_id", "condition_id"],
        design="inter_model",
        trace=traces,
        units=units,
    )
    diff = study.compare(
        {"condition_id": "baseline"},
        {"condition_id": "candidate"},
        margin=0.10,
        test="non_inferiority",
        adjust="holm",
        n_resamples=200,
        random_state=7,
    )
    print(diff.to_markdown())


if __name__ == "__main__":
    main()
