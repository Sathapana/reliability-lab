"""LLM judges: the trace sidecar, design-specific trace checks and diagnostics.

A ``condition_id`` in the ratings names a frozen judge configuration: prompt,
rubric, parser, candidate order and generation settings. The trace sidecar
records what each configuration was, so a study can check that its coders differ
only in what the design compares. For example, prompt robustness should vary the
prompt and nothing else. Whatever the trace does not record is reported as a
provenance gap.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab.data import (
    ArrowStreamExportable,
    _as_pandas,
    _clean_column,
    _is_missing,
    _plain,
    _validate_nonneg_numeric,
    canonical_text,
    fingerprint_rows,
    preview,
)
from reliability_lab.design import Design
from reliability_lab.exceptions import DesignError, SchemaError

#: Fields a trace sidecar can record, in order.
TRACE_FIELDS: tuple[str, ...] = (
    "provider",
    "prompt_hash",
    "rubric_version",
    "temperature",
    "seed",
    "deterministic",
    "parser_version",
    "candidate_order",
    "request_time",
    "retry_policy",
)
#: Fields that define how a judge generates and parses a rating.
CONFIG_FIELDS: tuple[str, ...] = (
    "provider",
    "prompt_hash",
    "rubric_version",
    "temperature",
    "seed",
    "deterministic",
    "parser_version",
    "candidate_order",
)
#: Fields a unit covariate sidecar can record, in order.
UNIT_FIELDS: tuple[str, ...] = (
    "length",
    "length_a",
    "length_b",
    "output_family",
    "output_family_a",
    "output_family_b",
)
#: z for 95% Wilson intervals.
Z95 = 1.959963984540054

IntArray = npt.NDArray[np.intp]


class TraceSidecar:
    """One row per judge configuration (``condition_id``) describing how it ran.

    Build one with :meth:`from_frame`. ``candidate_order`` lists the candidate
    labels in presentation order, for example ``"A,B"`` or ``["B", "A"]``. It is
    needed for order-robustness studies of pairwise judgments.
    """

    def __init__(self, data: pd.DataFrame, fields: tuple[str, ...]) -> None:
        self._data = data
        self._fields = fields

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame | ArrowStreamExportable,
        *,
        condition: Hashable,
        provider: Hashable | None = None,
        prompt_hash: Hashable | None = None,
        rubric_version: Hashable | None = None,
        temperature: Hashable | None = None,
        seed: Hashable | None = None,
        deterministic: Hashable | None = None,
        parser_version: Hashable | None = None,
        candidate_order: Hashable | None = None,
        request_time: Hashable | None = None,
        retry_policy: Hashable | None = None,
    ) -> TraceSidecar:
        """Validate a table of configurations and map its columns to trace fields.

        ``df`` is a pandas DataFrame or a table that exports an Arrow stream, as in
        :meth:`RatingFrame.from_long`.
        """
        df = _as_pandas(df)
        mapping = {
            "provider": provider,
            "prompt_hash": prompt_hash,
            "rubric_version": rubric_version,
            "temperature": temperature,
            "seed": seed,
            "deterministic": deterministic,
            "parser_version": parser_version,
            "candidate_order": candidate_order,
            "request_time": request_time,
            "retry_policy": retry_policy,
        }
        absent = [c for c in (condition, *mapping.values()) if c is not None and c not in df]
        if absent:
            raise SchemaError(f"columns not found in the trace table: {preview(absent)}")
        conditions = df[condition]
        if conditions.isna().any():
            raise SchemaError("condition_id is missing in some trace rows")
        repeated = conditions[conditions.duplicated()].unique()
        if len(repeated):
            raise SchemaError(
                f"the trace has several rows for conditions {preview(repeated)}; it needs one "
                "row per condition_id"
            )
        fields = tuple(f for f in TRACE_FIELDS if mapping[f] is not None)
        data = pd.DataFrame(
            {f: _clean_column(df[mapping[f]]) for f in fields},
            index=pd.Index([_plain(c) for c in conditions], dtype=object, name="condition_id"),
        )
        if "temperature" in fields:
            numeric = pd.to_numeric(data["temperature"], errors="coerce")
            bad = data.index[numeric.isna() & data["temperature"].notna()]
            if len(bad):
                raise SchemaError(f"temperature must be numeric; conditions {preview(bad)} are not")
            data["temperature"] = numeric.astype(object).where(numeric.notna(), None)
        if "deterministic" in fields:
            data["deterministic"] = [_as_bool(v) for v in data["deterministic"]]
        if "candidate_order" in fields:
            data["candidate_order"] = pd.Series(
                [_as_order(v) for v in data["candidate_order"]], index=data.index, dtype=object
            )
        return cls(data, fields)

    @property
    def fields(self) -> tuple[str, ...]:
        """The trace fields this sidecar records."""
        return self._fields

    @property
    def conditions(self) -> list[Any]:
        return list(self._data.index)

    def __contains__(self, condition: object) -> bool:
        return condition in self._data.index

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"TraceSidecar(conditions={len(self)}, fields={list(self._fields)})"

    def value(self, condition: Any, field: str) -> Any:
        """A field of one condition, or None when it is not recorded."""
        if field not in self._fields or condition not in self._data.index:
            return None
        value = _plain(self._data.at[condition, field])
        return None if _is_missing(value) else value

    def rows(self, conditions: Iterable[Any] | None = None) -> pd.DataFrame:
        """The trace rows of ``conditions`` (all when None) that the sidecar holds."""
        if conditions is None:
            return self._data.copy()
        wanted = [c for c in dict.fromkeys(conditions) if c in self._data.index]
        return self._data.loc[wanted].copy()

    def to_frame(self) -> pd.DataFrame:
        return self._data.reset_index()

    def fingerprint(self) -> str:
        frame = self.to_frame()
        return fingerprint_rows({c: [_text(v) for v in frame[c]] for c in frame.columns})

    def to_dict(self, conditions: Iterable[Any] | None = None) -> dict[str, Any]:
        rows = self.rows(conditions).reset_index()
        return {
            "fields": list(self._fields),
            "fingerprint": self.fingerprint(),
            "rows": [
                {k: (list(v) if isinstance(v, tuple) else _plain(v)) for k, v in record.items()}
                for record in rows.to_dict(orient="records")
            ],
        }


def _as_bool(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise SchemaError(f"deterministic must be true or false; got {value!r}")


def _as_order(value: Any) -> tuple[str, ...] | None:
    if _is_missing(value):
        return None
    labels = (
        [part.strip() for part in value.split(",")]
        if isinstance(value, str)
        else [str(v) for v in value]
    )
    if len(labels) < 2 or len(set(labels)) != len(labels) or "" in labels:
        raise SchemaError(
            f"candidate_order must list two or more distinct candidates; got {value!r}"
        )
    return tuple(labels)


def _text(value: Any) -> str:
    if isinstance(value, tuple):
        return ",".join(value)
    return canonical_text(value)


# -- trace checks ---------------------------------------------------------------------


@dataclass(frozen=True)
class TraceCheck:
    """What a trace says about a design: confounds (warned), notes and gaps."""

    confounds: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()


def merge_trace_checks(checks: Iterable[TraceCheck]) -> TraceCheck:
    """Combine the checks of several configurations, dropping repeated messages."""
    collected = list(checks)
    return TraceCheck(
        *(
            tuple(dict.fromkeys(message for c in collected for message in getattr(c, part)))
            for part in ("confounds", "notes", "gaps")
        )
    )


def check_trace(
    design: Design,
    trace: TraceSidecar | None,
    data: pd.DataFrame,
    values: Sequence[Any],
) -> TraceCheck:
    """Check that coders differ only in what ``design`` compares, as far as the trace says."""
    is_llm = data["model_id"].notna()
    if trace is None:
        if design is Design.ORDER_ROBUSTNESS:
            raise DesignError(
                "order_robustness needs a trace sidecar recording candidate_order for every "
                "condition"
            )
        if is_llm.any():
            return TraceCheck(
                gaps=(
                    "No trace sidecar: provider, prompt hash, temperature and parser version "
                    "are not recorded, so changes between configurations cannot be checked.",
                )
            )
        return TraceCheck()
    if not is_llm.any():
        raise DesignError(
            "a trace sidecar describes LLM judge configurations, but these ratings have no LLM rows"
        )

    conditions = list(pd.unique(data.loc[is_llm, "condition_id"]))
    missing = [c for c in conditions if c not in trace]
    gaps = []
    if missing:
        gaps.append(f"{len(missing)} conditions have no trace row {preview(missing)}.")
    unrecorded = [f for f in CONFIG_FIELDS if f not in trace.fields]
    if unrecorded:
        gaps.append(f"The trace does not record {', '.join(unrecorded)}.")
    present = [c for c in conditions if c in trace]

    confounds: list[str] = []
    notes: list[str] = []
    if design is Design.REPEATABILITY and present:
        condition = present[0]
        temperature = trace.value(condition, "temperature")
        if temperature is not None and float(temperature) > 0:
            notes.append(
                f"Temperature is {temperature} for {condition!r}: disagreement across runs "
                "includes sampling variability, by design."
            )
        if (
            trace.value(condition, "seed") is None
            and trace.value(condition, "deterministic") is None
        ):
            notes.append(f"No seed or determinism setting is recorded for {condition!r}.")
    elif design is Design.PROMPT_ROBUSTNESS:
        if "prompt_hash" in trace.fields:
            hashes = _by_condition(trace, present, "prompt_hash")
            if len(set(hashes.values())) < len(hashes):
                confounds.append(
                    f"Conditions share a prompt_hash {hashes}; prompt robustness compares "
                    "different prompts."
                )
        confounds.extend(
            f"Conditions differ in {field} as well as the prompt "
            f"{_by_condition(trace, present, field)}; differences are not attributable to the "
            "prompt alone."
            for field in _differing(trace, present, exclude=("prompt_hash",))
        )
    elif design is Design.INTER_MODEL:
        confounds.extend(
            f"The models ran with different {field} {_by_condition(trace, present, field)}; "
            "differences mix model and configuration."
            for field in _differing(trace, present, exclude=("provider",))
        )
    elif design is Design.ORDER_ROBUSTNESS:
        _check_orders(trace, conditions, values)
        confounds.extend(
            f"Conditions differ in {field} as well as candidate order "
            f"{_by_condition(trace, conditions, field)}; order effects are confounded."
            for field in _differing(trace, conditions, exclude=("candidate_order",))
        )
    return TraceCheck(tuple(confounds), tuple(notes), tuple(gaps))


def _check_orders(trace: TraceSidecar, conditions: Sequence[Any], values: Sequence[Any]) -> None:
    if "candidate_order" not in trace.fields:
        raise DesignError("order_robustness needs candidate_order in the trace sidecar")
    orders = {c: trace.value(c, "candidate_order") for c in conditions}
    unordered = [c for c, o in orders.items() if o is None]
    if unordered:
        raise DesignError(f"conditions {preview(unordered)} have no candidate_order in the trace")
    candidate_sets = {frozenset(o) for o in orders.values()}
    if len(candidate_sets) > 1:
        raise DesignError(
            f"the conditions order different candidates {orders}; an order swap presents the "
            "same candidates in a different order"
        )
    if len(set(orders.values())) < 2:
        raise DesignError(
            f"every condition presents the candidates in the same order {orders}; an order "
            "swap needs at least two orders"
        )
    labels = {str(v) for v in values}
    unknown = sorted(next(iter(candidate_sets)) - labels)
    if unknown:
        raise DesignError(
            f"candidates {unknown} in candidate_order are not declared values {list(values)}; "
            "labels must name the winning candidate"
        )


def _by_condition(trace: TraceSidecar, conditions: Sequence[Any], field: str) -> dict[Any, Any]:
    return {c: _plain_value(trace.value(c, field)) for c in conditions}


def _plain_value(value: Any) -> Any:
    return ",".join(value) if isinstance(value, tuple) else _plain(value)


def _differing(
    trace: TraceSidecar, conditions: Sequence[Any], exclude: tuple[str, ...]
) -> list[str]:
    """Recorded configuration fields whose values differ across ``conditions``."""
    if len(conditions) < 2:
        return []
    return [
        field
        for field in CONFIG_FIELDS
        if field in trace.fields
        and field not in exclude
        and len({_text(trace.value(c, field)) for c in conditions}) > 1
    ]


def configuration_diff(
    trace: TraceSidecar, conditions_a: Iterable[Any], conditions_b: Iterable[Any]
) -> dict[str, dict[str, list[Any]]]:
    """Trace fields whose values differ between two sets of conditions."""
    a, b = list(dict.fromkeys(conditions_a)), list(dict.fromkeys(conditions_b))
    diff = {}
    for field in trace.fields:
        values_a = sorted({_text(trace.value(c, field)) for c in a if c in trace})
        values_b = sorted({_text(trace.value(c, field)) for c in b if c in trace})
        if values_a != values_b:
            diff[field] = {"a": values_a, "b": values_b}
    return diff


# -- unit covariates & v0.4.0 bias / telemetry evidence -------------------------------


class UnitSidecar:
    """One row per rated unit (``unit_id``) recording item covariates for bias diagnostics.

    Build one with :meth:`from_frame`. Pointwise studies pass ``length`` and/or
    ``output_family``; pairwise comparison studies pass ``length_a`` + ``length_b``
    and/or ``output_family_a`` + ``output_family_b``.
    """

    def __init__(self, data: pd.DataFrame, fields: tuple[str, ...]) -> None:
        self._data = data
        self._fields = fields

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame | ArrowStreamExportable,
        *,
        unit: Hashable,
        length: Hashable | None = None,
        length_a: Hashable | None = None,
        length_b: Hashable | None = None,
        output_family: Hashable | None = None,
        output_family_a: Hashable | None = None,
        output_family_b: Hashable | None = None,
    ) -> UnitSidecar:
        """Validate a unit covariate table and map its columns to canonical unit fields."""
        df = _as_pandas(df)
        mapping: dict[str, Hashable | None] = {
            "length": length,
            "length_a": length_a,
            "length_b": length_b,
            "output_family": output_family,
            "output_family_a": output_family_a,
            "output_family_b": output_family_b,
        }
        fields = tuple(f for f in UNIT_FIELDS if mapping[f] is not None)
        if not fields:
            raise SchemaError("unit sidecar must map at least one covariate field")

        if length is not None and (length_a is not None or length_b is not None):
            raise SchemaError("cannot combine pointwise 'length' with 'length_a' / 'length_b'")
        if (length_a is None) != (length_b is None):
            raise SchemaError("'length_a' and 'length_b' must be declared together")
        if output_family is not None and (
            output_family_a is not None or output_family_b is not None
        ):
            raise SchemaError(
                "cannot combine pointwise 'output_family' with 'output_family_a' / "
                "'output_family_b'"
            )
        if (output_family_a is None) != (output_family_b is None):
            raise SchemaError("'output_family_a' and 'output_family_b' must be declared together")

        absent = [c for c in (unit, *mapping.values()) if c is not None and c not in df.columns]
        if absent:
            raise SchemaError(f"columns not found in the unit table: {preview(absent)}")

        units = df[unit]
        if units.isna().any():
            raise SchemaError("unit_id is missing in some unit sidecar rows")
        plain_units = [_plain(u) for u in units]
        index = pd.Index(plain_units, dtype=object, name="unit_id")
        if index.has_duplicates:
            dup = pd.unique(index[index.duplicated()])
            raise SchemaError(
                f"the unit sidecar has several rows for units {preview(dup)}; it needs one row "
                "per unit_id"
            )

        data = pd.DataFrame(
            {f: _clean_column(df[mapping[f]]) for f in fields},
            index=index,
        )
        for length_field in ("length", "length_a", "length_b"):
            if length_field in fields:
                data[length_field] = _validate_nonneg_numeric(
                    data[length_field],
                    field=length_field,
                    column=mapping[length_field],
                    index=data.index,
                    whole=False,
                )
        return cls(data, fields)

    @property
    def fields(self) -> tuple[str, ...]:
        """The unit covariate fields this sidecar records."""
        return self._fields

    @property
    def units(self) -> list[Any]:
        return list(self._data.index)

    def __contains__(self, unit_id: object) -> bool:
        return unit_id in self._data.index

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"UnitSidecar(units={len(self)}, fields={list(self._fields)})"

    def value(self, unit_id: Any, field: str) -> Any:
        """A covariate field of one unit, or None when missing."""
        if field not in self._fields or unit_id not in self._data.index:
            return None
        value = _plain(self._data.at[unit_id, field])
        return None if _is_missing(value) else value

    def rows(self, units: Iterable[Any] | None = None) -> pd.DataFrame:
        """Covariate rows of ``units`` (all when None) that the sidecar holds."""
        if units is None:
            return self._data.copy()
        wanted = [u for u in dict.fromkeys(_plain(x) for x in units) if u in self._data.index]
        return self._data.loc[wanted].copy()

    def to_frame(self) -> pd.DataFrame:
        return self._data.reset_index()

    def fingerprint(self) -> str:
        frame = self.to_frame()
        return fingerprint_rows({c: [canonical_text(v) for v in frame[c]] for c in frame.columns})

    def to_dict(self, units: Iterable[Any] | None = None) -> dict[str, Any]:
        rows = self.rows(units).reset_index()
        return {
            "fields": list(self._fields),
            "fingerprint": self.fingerprint(),
            "rows": [
                {k: _plain(v) for k, v in record.items()} for record in rows.to_dict("records")
            ],
        }


def check_units(units: UnitSidecar, unit_labels: Iterable[Any]) -> tuple[str, ...]:
    """Identify missing units or incomplete covariate columns for provenance gaps."""
    gaps: list[str] = []
    plain_labels = [_plain(u) for u in unit_labels]
    missing = [u for u in plain_labels if u not in units]
    if missing:
        gaps.append(
            f"{len(missing)} units have no covariate row in the unit sidecar {preview(missing)}."
        )
    present = units.rows(plain_labels)
    if not present.empty:
        incomplete = [f for f in units.fields if present[f].isna().any()]
        if incomplete:
            gaps.append(
                f"Unit sidecar has missing values for {', '.join(incomplete)} on some rated units."
            )
    return tuple(gaps)


__all__ = [
    "CONFIG_FIELDS",
    "TRACE_FIELDS",
    "UNIT_FIELDS",
    "Z95",
    "TraceCheck",
    "TraceSidecar",
    "UnitSidecar",
    "check_trace",
    "check_units",
    "configuration_diff",
    "merge_trace_checks",
]
