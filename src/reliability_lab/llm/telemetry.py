"""Per-attempt LLM call telemetry summaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab.data import TELEMETRY_FIELDS, RatingFrame, _plain


def summarize_telemetry(
    ratings: RatingFrame,
    kept: npt.NDArray[np.bool_] | None,
    attempt_coders: npt.NDArray[np.object_],
) -> pd.DataFrame | None:
    """Summarize declared per-attempt call telemetry fields per coder."""
    fields = [f for f in TELEMETRY_FIELDS if f in ratings.declared]
    if not fields:
        return None
    data = ratings._data
    counted_mask = np.ones(len(data), dtype=bool) if kept is None else kept
    coders = pd.unique(attempt_coders)
    numeric_cols = {
        f: pd.to_numeric(data[f], errors="coerce").to_numpy(dtype=float) for f in fields
    }

    rows: list[dict[str, Any]] = []
    for coder in coders:
        att_m = attempt_coders == coder
        cnt_m = att_m & counted_mask
        n_att = int(att_m.sum())
        n_cnt = int(cnt_m.sum())
        row: dict[str, Any] = {
            "coder": _plain(coder),
            "attempts": n_att,
            "counted_ratings": n_cnt,
        }
        for f in fields:
            arr = numeric_cols[f]
            att_vals = arr[att_m]
            cnt_vals = arr[cnt_m]
            att_finite = att_vals[np.isfinite(att_vals)]
            cnt_finite = cnt_vals[np.isfinite(cnt_vals)]
            att_sum = float(att_finite.sum()) if len(att_finite) else math.nan
            cnt_sum = float(cnt_finite.sum()) if len(cnt_finite) else math.nan
            row[f"total_{f}"] = att_sum
            row[f"counted_{f}"] = cnt_sum
            row[f"mean_{f}_per_rating"] = (
                att_sum / n_cnt if n_cnt > 0 and math.isfinite(att_sum) else math.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = ["summarize_telemetry"]
