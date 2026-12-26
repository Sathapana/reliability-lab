"""Top-level progressive-disclosure entry points for quick reliability evaluation.

These functions wrap :class:`~reliability_lab.data.RatingFrame` and
:class:`~reliability_lab.study.ReliabilityStudy` with zero-ceremony input
coercion and sensible defaults, while preserving every methodological guard of
the full study API.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab.alignment import AlignmentResult
from reliability_lab.alpha import Distance
from reliability_lab.data import (
    LongInput,
    RatingFrame,
    WideInput,
    _as_long_frame,
    _as_pandas,
)
from reliability_lab.design import CoderSpec, Design
from reliability_lab.exceptions import DesignError
from reliability_lab.llm import TraceSidecar, UnitSidecar
from reliability_lab.metrics.gwet import GwetResult
from reliability_lab.metrics.icc import (
    GTheoryResult,
    ICCAgreement,
    ICCModel,
    ICCResult,
    ICCUnit,
)
from reliability_lab.metrics.kappa import KappaResult, KappaVariant
from reliability_lab.report import AlphaResult
from reliability_lab.study import MissingPolicy, ReliabilityStudy, Retries
from reliability_lab.study._pipeline import _resolve_design

Layout = Literal["auto", "long", "wide"]
MetricName = Literal["alpha", "alignment", "gwet", "kappa", "icc", "g_theory"]
DataInput = ReliabilityStudy | RatingFrame | LongInput | WideInput
EvaluationResult = (
    AlphaResult | AlignmentResult | GwetResult | KappaResult | ICCResult | GTheoryResult
)

_VALID_METRICS: tuple[str, ...] = ("alpha", "alignment", "gwet", "kappa", "icc", "g_theory")
_OPTIONAL_CANONICAL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("status", "status"),
    ("group", "group_id"),
    ("stratum", "stratum"),
    ("model_id", "model_id"),
    ("model_family", "model_family"),
    ("condition_id", "condition_id"),
    ("run_id", "run_id"),
    ("attempt", "attempt"),
    ("prompt_tokens", "prompt_tokens"),
    ("completion_tokens", "completion_tokens"),
    ("latency_ms", "latency_ms"),
    ("cost", "cost"),
)


def _long_frame_to_rating_frame(
    frame: pd.DataFrame,
    *,
    unit: Hashable | None = None,
    rater: Hashable | None = None,
    value: Hashable | None = None,
    status: Hashable | None = None,
    group: Hashable | None = None,
    stratum: Hashable | None = None,
    model_id: Hashable | None = None,
    model_family: Hashable | None = None,
    condition_id: Hashable | None = None,
    run_id: Hashable | None = None,
    attempt: Hashable | None = None,
    prompt_tokens: Hashable | None = None,
    completion_tokens: Hashable | None = None,
    latency_ms: Hashable | None = None,
    cost: Hashable | None = None,
) -> RatingFrame:
    explicit_optional: dict[str, Hashable | None] = {
        "status": status,
        "group": group,
        "stratum": stratum,
        "model_id": model_id,
        "model_family": model_family,
        "condition_id": condition_id,
        "run_id": run_id,
        "attempt": attempt,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "cost": cost,
    }
    kwargs: dict[str, Hashable | None] = {
        "unit": unit,
        "rater": rater,
        "value": value,
    }
    if (
        rater is None
        and "rater_id" not in frame.columns
        and "rater" not in frame.columns
        and "model_id" in frame.columns
        and frame["model_id"].notna().all()
    ):
        kwargs["rater"] = "model_id"

    for param, canonical in _OPTIONAL_CANONICAL_COLUMNS:
        explicit = explicit_optional[param]
        if explicit is not None:
            kwargs[param] = explicit
        elif canonical in frame.columns and frame[canonical].notna().any():
            kwargs[param] = canonical

    return RatingFrame.from_long(frame, **kwargs)


def _coerce_rating_frame(
    data: RatingFrame | LongInput | WideInput,
    *,
    layout: Layout = "auto",
    unit: Hashable | None = None,
    rater: Hashable | None = None,
    value: Hashable | None = None,
    status: Hashable | None = None,
    group: Hashable | None = None,
    stratum: Hashable | None = None,
    model_id: Hashable | None = None,
    model_family: Hashable | None = None,
    condition_id: Hashable | None = None,
    run_id: Hashable | None = None,
    attempt: Hashable | None = None,
    prompt_tokens: Hashable | None = None,
    completion_tokens: Hashable | None = None,
    latency_ms: Hashable | None = None,
    cost: Hashable | None = None,
    raters: Sequence[Hashable] | None = None,
    drop_missing: bool = True,
) -> RatingFrame:
    if isinstance(data, RatingFrame):
        return data
    if layout not in ("auto", "long", "wide"):
        raise DesignError(f"layout must be 'auto', 'long', or 'wide'; got {layout!r}")

    long_kwargs: dict[str, Hashable | None] = {
        "unit": unit,
        "rater": rater,
        "value": value,
        "status": status,
        "group": group,
        "stratum": stratum,
        "model_id": model_id,
        "model_family": model_family,
        "condition_id": condition_id,
        "run_id": run_id,
        "attempt": attempt,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "cost": cost,
    }
    has_long_kwarg = any(v is not None for k, v in long_kwargs.items() if k != "unit")

    if layout == "wide":
        return RatingFrame.from_wide(
            data,  # type: ignore[arg-type]
            unit=unit,
            raters=raters,
            drop_missing=drop_missing,
        )
    if layout == "long":
        return _long_frame_to_rating_frame(_as_long_frame(data), **long_kwargs)

    # layout == "auto"
    if isinstance(data, np.ndarray):
        return RatingFrame.from_wide(data, unit=unit, raters=raters, drop_missing=drop_missing)

    if isinstance(data, Sequence) and not isinstance(data, str | bytes | bytearray):
        return _long_frame_to_rating_frame(_as_long_frame(data), **long_kwargs)

    if isinstance(data, Mapping):
        keys = set(data.keys())
        is_long_mapping = has_long_kwarg or (
            raters is None
            and ("unit_id" in keys or "unit" in keys or (unit is not None and unit in keys))
            and "value" in keys
        )
        if is_long_mapping:
            return _long_frame_to_rating_frame(_as_long_frame(data), **long_kwargs)
        return RatingFrame.from_wide(data, unit=unit, raters=raters, drop_missing=drop_missing)

    if isinstance(data, pd.DataFrame) or hasattr(data, "__arrow_c_stream__"):
        frame = _as_pandas(data)
        cols = set(frame.columns)
        is_long_table = has_long_kwarg or (
            raters is None
            and ("unit_id" in cols or "unit" in cols or (unit is not None and unit in cols))
            and "value" in cols
        )
        if is_long_table:
            return _long_frame_to_rating_frame(frame, **long_kwargs)
        return RatingFrame.from_wide(frame, unit=unit, raters=raters, drop_missing=drop_missing)

    raise TypeError(
        "expected a ReliabilityStudy, RatingFrame, pandas DataFrame, Arrow table, mapping, "
        f"sequence of record dicts, or 2D numpy array; got {type(data).__name__}"
    )


def _infer_design_and_coders(
    rf: RatingFrame,
    design: Design | str | None,
    coders: CoderSpec | str | Sequence[str] | None,
    *,
    consensus: Any = None,
    prefer_alignment: bool = False,
) -> tuple[Design, CoderSpec | str | Sequence[str] | None]:
    is_llm = rf.is_llm
    has_llm = bool(is_llm.any())
    has_human = bool((~is_llm).any())

    if design is not None:
        resolved_design = _resolve_design(design)
    elif prefer_alignment or consensus is not None or (has_llm and has_human):
        resolved_design = Design.HUMAN_LLM_ALIGNMENT
    elif not has_llm:
        resolved_design = Design.HUMAN_PANEL
    else:
        df = rf.to_frame()
        if df["model_id"].nunique() >= 2:
            resolved_design = Design.INTER_MODEL
        elif "run_id" in rf.declared and df["run_id"].nunique() >= 2:
            resolved_design = Design.REPEATABILITY
        elif "condition_id" in rf.declared and df["condition_id"].nunique() >= 2:
            resolved_design = Design.PROMPT_ROBUSTNESS
        else:
            resolved_design = Design.INTER_MODEL

    if coders is not None:
        resolved_coders: CoderSpec | str | Sequence[str] | None = coders
    elif resolved_design is Design.HUMAN_LLM_ALIGNMENT:
        resolved_coders = None
    elif resolved_design is Design.HUMAN_PANEL:
        resolved_coders = "rater_id"
    elif resolved_design is Design.INTER_MODEL:
        resolved_coders = "model_id"
    elif resolved_design is Design.REPEATABILITY:
        resolved_coders = "run_id"
    elif resolved_design in (Design.PROMPT_ROBUSTNESS, Design.ORDER_ROBUSTNESS):
        resolved_coders = "condition_id"
    else:
        resolved_coders = None

    return resolved_design, resolved_coders


def krippendorff_alpha(
    data: DataInput,
    *,
    measurement: str | Distance = "nominal",
    values: Sequence[Any] | Literal["observed"] = "observed",
    coders: CoderSpec | str | Sequence[str] | None = None,
    design: Design | str | None = None,
    missing_policies: Sequence[MissingPolicy] | None = None,
    abstain_as: Any = None,
    inapplicable_as: Any = None,
    trace: TraceSidecar | None = None,
    retries: Retries | None = None,
    units: UnitSidecar | None = None,
    layout: Layout = "auto",
    unit: Hashable | None = None,
    rater: Hashable | None = None,
    value: Hashable | None = None,
    status: Hashable | None = None,
    group: Hashable | None = None,
    stratum: Hashable | None = None,
    model_id: Hashable | None = None,
    model_family: Hashable | None = None,
    condition_id: Hashable | None = None,
    run_id: Hashable | None = None,
    attempt: Hashable | None = None,
    prompt_tokens: Hashable | None = None,
    completion_tokens: Hashable | None = None,
    latency_ms: Hashable | None = None,
    cost: Hashable | None = None,
    raters: Sequence[Hashable] | None = None,
    drop_missing: bool = True,
) -> AlphaResult:
    """Compute Krippendorff's alpha directly from a study, frame, table, dict, or array.

    Parameters
    ----------
    data:
        A :class:`ReliabilityStudy`, :class:`RatingFrame`, pandas DataFrame, Arrow
        table, columnar or wide dict, sequence of record dicts, or 2D numpy array
        with shape ``(n_units, n_coders)``.
    measurement:
        Scale distance name (``"nominal"``, ``"ordinal"``, ``"interval"``,
        ``"ratio"``, ``"bipolar"``, or ``circular(U)``) or a :class:`Distance`.
    values:
        Declared value domain, or ``"observed"`` (default) to use the sorted
        distinct observed values.
    coders:
        Coder identifier field(s). Defaults to ``"rater_id"`` for ``human_panel``
        or ``"model_id"`` for ``inter_model``.
    design:
        Study design label. Defaults to ``"human_panel"`` for human-only data or
        ``"inter_model"`` for multi-model LLM data.
    layout:
        ``"auto"`` (default), ``"long"``, or ``"wide"``. Auto-detects 2D numpy
        arrays as wide, record lists as long, and dicts / DataFrames with
        canonical long columns (``unit_id``/``unit`` and ``value``) as long.
    """
    if isinstance(data, ReliabilityStudy):
        return data.alpha()

    rf = _coerce_rating_frame(
        data,
        layout=layout,
        unit=unit,
        rater=rater,
        value=value,
        status=status,
        group=group,
        stratum=stratum,
        model_id=model_id,
        model_family=model_family,
        condition_id=condition_id,
        run_id=run_id,
        attempt=attempt,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cost=cost,
        raters=raters,
        drop_missing=drop_missing,
    )
    resolved_design, resolved_coders = _infer_design_and_coders(rf, design, coders)
    study = ReliabilityStudy(
        rf,
        measurement=measurement,
        values=values,
        coders=resolved_coders,
        design=resolved_design,
        missing_policies=missing_policies,
        abstain_as=abstain_as,
        inapplicable_as=inapplicable_as,
        trace=trace,
        retries=retries,
        units=units,
    )
    return study.alpha()


def alignment(
    data: ReliabilityStudy | RatingFrame | LongInput,
    *,
    measurement: str | Distance = "nominal",
    values: Sequence[Any] | Literal["observed"] = "observed",
    coders: CoderSpec | str | Sequence[str] | None = None,
    consensus: Any = None,
    missing_policies: Sequence[MissingPolicy] | None = None,
    abstain_as: Any = None,
    inapplicable_as: Any = None,
    trace: TraceSidecar | None = None,
    retries: Retries | None = None,
    units: UnitSidecar | None = None,
    unit: Hashable | None = None,
    rater: Hashable | None = None,
    value: Hashable | None = None,
    status: Hashable | None = None,
    group: Hashable | None = None,
    stratum: Hashable | None = None,
    model_id: Hashable | None = None,
    model_family: Hashable | None = None,
    condition_id: Hashable | None = None,
    run_id: Hashable | None = None,
    attempt: Hashable | None = None,
    prompt_tokens: Hashable | None = None,
    completion_tokens: Hashable | None = None,
    latency_ms: Hashable | None = None,
    cost: Hashable | None = None,
) -> AlignmentResult:
    """Evaluate human-LLM alignment directly from a study or mixed long-form ratings.

    Human reliability, LLM reliability, averaged LLM-vs-human alignment, and
    optional consensus alignment are always computed separately and never pooled
    into a single alpha.
    """
    if isinstance(data, ReliabilityStudy):
        return data.alignment()

    rf = _coerce_rating_frame(
        data,
        layout="long",
        unit=unit,
        rater=rater,
        value=value,
        status=status,
        group=group,
        stratum=stratum,
        model_id=model_id,
        model_family=model_family,
        condition_id=condition_id,
        run_id=run_id,
        attempt=attempt,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cost=cost,
    )
    study = ReliabilityStudy(
        rf,
        measurement=measurement,
        values=values,
        coders=coders,
        design=Design.HUMAN_LLM_ALIGNMENT,
        consensus=consensus,
        missing_policies=missing_policies,
        abstain_as=abstain_as,
        inapplicable_as=inapplicable_as,
        trace=trace,
        retries=retries,
        units=units,
    )
    return study.alignment()


def evaluate(
    data: DataInput,
    *,
    metric: MetricName = "alpha",
    measurement: str | Distance = "nominal",
    values: Sequence[Any] | Literal["observed"] = "observed",
    coders: CoderSpec | str | Sequence[str] | None = None,
    design: Design | str | None = None,
    consensus: Any = None,
    missing_policies: Sequence[MissingPolicy] | None = None,
    abstain_as: Any = None,
    inapplicable_as: Any = None,
    trace: TraceSidecar | None = None,
    retries: Retries | None = None,
    units: UnitSidecar | None = None,
    layout: Layout = "auto",
    weights: str | npt.ArrayLike | None = None,
    variant: KappaVariant = "conger",
    model: ICCModel = "two_way_random",
    agreement: ICCAgreement = "agreement",
    icc_unit: ICCUnit = "single",
    k: Sequence[int] | None = None,
    complete_case: bool = False,
    confidence: float = 0.95,
    unit: Hashable | None = None,
    rater: Hashable | None = None,
    value: Hashable | None = None,
    status: Hashable | None = None,
    group: Hashable | None = None,
    stratum: Hashable | None = None,
    model_id: Hashable | None = None,
    model_family: Hashable | None = None,
    condition_id: Hashable | None = None,
    run_id: Hashable | None = None,
    attempt: Hashable | None = None,
    prompt_tokens: Hashable | None = None,
    completion_tokens: Hashable | None = None,
    latency_ms: Hashable | None = None,
    cost: Hashable | None = None,
    raters: Sequence[Hashable] | None = None,
    drop_missing: bool = True,
) -> EvaluationResult:
    """Unified progressive-disclosure entry point for reliability evaluation.

    When ``design="human_llm_alignment"`` (or mixed human + LLM ratings are
    provided with ``design=None``), returns an :class:`AlignmentResult`.
    Otherwise dispatches by ``metric`` (``"alpha"``, ``"gwet"``, ``"kappa"``,
    ``"icc"``, ``"g_theory"``, or ``"alignment"``).
    """
    if metric not in _VALID_METRICS:
        raise DesignError(f"unknown metric {metric!r}; expected one of {list(_VALID_METRICS)}")

    if isinstance(data, ReliabilityStudy):
        study = data
    else:
        rf = _coerce_rating_frame(
            data,
            layout="long" if metric == "alignment" else layout,
            unit=unit,
            rater=rater,
            value=value,
            status=status,
            group=group,
            stratum=stratum,
            model_id=model_id,
            model_family=model_family,
            condition_id=condition_id,
            run_id=run_id,
            attempt=attempt,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost=cost,
            raters=raters,
            drop_missing=drop_missing,
        )
        resolved_design, resolved_coders = _infer_design_and_coders(
            rf,
            design,
            coders,
            consensus=consensus,
            prefer_alignment=metric == "alignment",
        )
        study = ReliabilityStudy(
            rf,
            measurement=measurement,
            values=values,
            coders=resolved_coders,
            design=resolved_design,
            consensus=consensus,
            missing_policies=missing_policies,
            abstain_as=abstain_as,
            inapplicable_as=inapplicable_as,
            trace=trace,
            retries=retries,
            units=units,
        )

    if metric == "alignment" or (metric == "alpha" and study.design is Design.HUMAN_LLM_ALIGNMENT):
        return study.alignment()
    if metric == "alpha":
        return study.alpha()
    if metric == "gwet":
        return study.gwet(weights=weights, confidence=confidence)
    if metric == "kappa":
        return study.kappa(variant=variant, weights=weights, confidence=confidence)
    if metric == "icc":
        return study.icc(
            model=model,
            agreement=agreement,
            unit=icc_unit,
            confidence=confidence,
            complete_case=complete_case,
        )
    return study.g_theory(k=k, complete_case=complete_case)


__all__ = [
    "DataInput",
    "EvaluationResult",
    "Layout",
    "MetricName",
    "alignment",
    "evaluate",
    "krippendorff_alpha",
]
