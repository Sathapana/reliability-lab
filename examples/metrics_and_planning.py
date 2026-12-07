"""Companion coefficients (Gwet, Kappa, ICC, G-theory) and sample-size planning."""

from __future__ import annotations

import pandas as pd

import reliability_lab as rl


def main() -> None:
    wide = pd.DataFrame(
        {
            "r1": [1, 2, 3, 4, 5, 2, 3, 4],
            "r2": [1, 2, 3, 4, 4, 2, 3, 5],
            "r3": [1, 2, 3, 5, 5, 2, 4, 4],
        },
        index=[f"u{i}" for i in range(8)],
    )
    rf = rl.RatingFrame.from_wide(wide)
    study = rl.ReliabilityStudy(
        rf,
        measurement="ordinal",
        values=[1, 2, 3, 4, 5],
        coders="rater_id",
        design="human_panel",
    )
    print(study.gwet(weights="ordinal").summary())
    print(study.kappa(variant="conger").summary())
    print(study.icc(model="two_way_random", agreement="agreement", unit="single").summary())
    print(study.g_theory(k=[1, 2, 3]).summary())

    plan_k = rl.plan_krippendorff(alpha_min=0.80, smallest_prevalence=0.20)
    print(plan_k.to_markdown())


if __name__ == "__main__":
    main()
