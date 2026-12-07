"""Shared study pipeline helpers: retries, skew diagnostics, design/policy resolution."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab.alpha import ERROR_CATEGORY, NOMINAL, Distance
from reliability_lab.data import RatingFrame, Status, _plain, preview
from reliability_lab.design import Design
from reliability_lab.exceptions import DesignError
from reliability_lab.report import AlphaEstimate, Diagnostic

MissingPolicy = Literal["as_missing", "as_category", "sensitivity"]
Retries = Literal["last", "first_observed"]

MISSING_POLICIES: tuple[str, ...] = ("as_missing", "as_category", "sensitivity")
SKEW_THRESHOLD = 0.9
MISSING = "missing"
SELECTOR_FIELDS: tuple[str, ...] = (
    "rater_id",
    "model_id",
    "model_family",
    "condition_id",
    "run_id",
)

#: Fields that identify one call to a judge; attempts of the same call are retries.
CALL_FIELDS: tuple[str, ...] = ("unit_id", "rater_id", "model_id", "condition_id", "run_id")


def _resolve_retries(
    ratings: RatingFrame, coder_labels: npt.NDArray[np.object_], retries: str | None
) -> tuple[npt.NDArray[np.bool_] | None, int]:
    """Which rows count under the retries declaration, and how many calls were retried.

    Attempts are grouped by call (unit, rater, model, condition and run), so
    repeated runs are never mistaken for retries. Returns ``(None, 0)`` when no
    declaration was made; duplicate rows are then refused by the design check.
    """
    if retries is None:
        return None, 0
    if "attempt" not in ratings.declared:
        raise DesignError(
            "retries= needs an attempt column: RatingFrame.from_long(..., attempt=...)"
        )
    data = ratings._data
    calls = [f for f in CALL_FIELDS if f in ratings.declared or f == "unit_id"]
    frame = pd.DataFrame({f: data[f].map(str).to_numpy() for f in calls})
    frame["coder"] = coder_labels
    frame["attempt"] = data["attempt"].to_numpy(dtype=float)
    frame["observed"] = (data["status"] == Status.OBSERVED.value).to_numpy()
    frame["row"] = np.arange(len(frame))
    keys = [*calls, "coder"]
    repeated = frame.duplicated([*keys, "attempt"], keep=False)
    if repeated.any():
        raise DesignError(
            f"{int(repeated.sum())} rows repeat an attempt number of the same call "
            f"{preview(data.index[repeated.to_numpy()])}"
        )
    ordered = frame.sort_values("attempt", kind="stable")
    grouped = ordered.groupby(keys, sort=False)
    chosen = grouped["row"].last()
    if retries == "first_observed":
        first_observed = ordered[ordered["observed"]].groupby(keys, sort=False)["row"].first()
        chosen = first_observed.combine_first(chosen)
    kept = np.zeros(len(frame), dtype=bool)
    kept[chosen.to_numpy(dtype=np.intp)] = True
    return kept, int((grouped.size() > 1).sum())


def _category_skew(estimate: AlphaEstimate) -> Diagnostic:
    """How evenly the pairable values spread over the declared domain.

    The normalised entropy H / ln K is 1 when every declared value is used equally
    and 0 when one value holds them all; e^H is the effective number of values.
    Unlike observed agreement, both mean the same under every metric.
    """
    share = estimate.category_distribution
    k = len(share)
    p = share.to_numpy(dtype=float)
    if not np.isfinite(p).all() or k < 2:
        entropy = largest_share = np.nan
        largest_value: Any = None
    else:
        used = p[p > 0]
        entropy = float(-(used * np.log(used)).sum())
        largest_share = float(np.max(p))
        largest_value = _plain(share.idxmax())
    return Diagnostic(
        name="category_skew",
        values={
            "n_categories": k,
            "normalised_entropy": entropy / math.log(k) if k >= 2 else np.nan,
            "effective_categories": math.exp(entropy) if math.isfinite(entropy) else np.nan,
            "largest_value": largest_value,
            "largest_share": largest_share,
        },
    )


def _skew_message(estimate: AlphaEstimate) -> str | None:
    share = estimate.category_distribution
    if share.empty or not share.max() >= SKEW_THRESHOLD:
        return None
    return (
        f"value {_plain(share.idxmax())!r} holds {share.max():.0%} of pairable values; alpha "
        "can be low even when observed agreement is high (here "
        f"{estimate.observed_agreement:.3f})"
    )


def _resolve_design(design: Design | str) -> Design:
    try:
        return Design(design)
    except ValueError:
        raise DesignError(
            f"unknown design {design!r}; expected one of {[d.value for d in Design]}"
        ) from None


def _resolve_status_value(
    name: str,
    declared: Any,
    kind: Status,
    status: npt.NDArray[np.object_],
    values: tuple[Any, ...],
) -> Any:
    present = int((status == kind.value).sum())
    if declared is None:
        if present:
            raise DesignError(
                f"{present} rows have status {kind.value!r}; declare {name}={MISSING!r} or a "
                "value from the domain. They are never treated silently."
            )
        return None
    if isinstance(declared, str) and declared == MISSING:
        return MISSING
    if declared not in values:
        raise DesignError(
            f"{name}={declared!r} is neither {MISSING!r} nor a declared value {list(values)}"
        )
    return declared


def _resolve_policies(
    policies: Sequence[str] | None, distance: Distance, n_errors: int
) -> tuple[str, ...]:
    if policies is None:
        resolved: tuple[str, ...] = (
            ("as_missing", "as_category") if distance is NOMINAL else ("as_missing", "sensitivity")
        )
    elif isinstance(policies, str):
        resolved = (policies,)
    else:
        resolved = tuple(policies)
    unknown = [p for p in resolved if p not in MISSING_POLICIES]
    if unknown:
        raise DesignError(
            f"unknown missing policies {preview(unknown)}; expected among {list(MISSING_POLICIES)}"
        )
    if len(set(resolved)) != len(resolved):
        raise DesignError(f"missing policies repeat: {list(resolved)}")
    if "as_missing" not in resolved:
        raise DesignError(
            "'as_missing' (the classic treatment) is always reported as the reference policy"
        )
    if "as_category" in resolved and distance is not NOMINAL:
        raise DesignError(
            "'as_category' is defined for nominal data only: an error category has no distance "
            "to ordered or custom values. Use 'sensitivity' instead."
        )
    if n_errors and len(resolved) < 2:
        raise DesignError(
            f"{n_errors} rows are parse or provider errors; report alpha under at least two "
            "policies (for example ['as_missing', 'sensitivity']), because LLM failures tend "
            "to concentrate on hard items"
        )
    return resolved


__all__ = [
    "CALL_FIELDS",
    "ERROR_CATEGORY",
    "MISSING",
    "MISSING_POLICIES",
    "SELECTOR_FIELDS",
    "SKEW_THRESHOLD",
    "MissingPolicy",
    "Retries",
    "_category_skew",
    "_resolve_design",
    "_resolve_policies",
    "_resolve_retries",
    "_resolve_status_value",
    "_skew_message",
]
