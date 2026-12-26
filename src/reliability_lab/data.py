"""Long-form ratings: one row per rating attempt, each with an explicit status."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from collections.abc import Hashable, Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab._protocols import ArrowStreamExportable
from reliability_lab.exceptions import SchemaError


class Status(StrEnum):
    """Outcome of one rating attempt."""

    OBSERVED = "observed"
    ABSTAINED = "abstained"
    INAPPLICABLE = "inapplicable"
    PARSE_ERROR = "parse_error"
    PROVIDER_ERROR = "provider_error"


#: Statuses of failed attempts, as plain strings (the stored form).
ERROR_STATUSES: frozenset[str] = frozenset({Status.PARSE_ERROR.value, Status.PROVIDER_ERROR.value})

#: Optional per-attempt numeric telemetry columns.
TELEMETRY_FIELDS: tuple[str, ...] = (
    "prompt_tokens",
    "completion_tokens",
    "latency_ms",
    "cost",
)

#: Canonical field names, in the order a RatingFrame stores them.
FIELDS: tuple[str, ...] = (
    "unit_id",
    "rater_id",
    "value",
    "status",
    "group_id",
    "stratum",
    "model_id",
    "model_family",
    "condition_id",
    "run_id",
    "attempt",
    *TELEMETRY_FIELDS,
)


def preview(labels: Iterable[Any], limit: int = 5) -> str:
    """Format the first few labels of a collection for an error message."""
    items = list(labels)
    shown = ", ".join(repr(_plain(x)) for x in items[:limit])
    more = f" and {len(items) - limit} more" if len(items) > limit else ""
    return f"[{shown}]{more}"


def _plain(x: Any) -> Any:
    """Turn numpy scalars into Python scalars so they print cleanly."""
    return x.item() if isinstance(x, np.generic) else x


def _is_missing(x: Any) -> bool:
    """True for None, pd.NA, pd.NaT and NaN floats."""
    if x is None or x is pd.NA or x is pd.NaT:
        return True
    return isinstance(x, float | np.floating) and math.isnan(float(x))


def _auto_column(
    df: pd.DataFrame,
    explicit: Hashable | None,
    param: str,
    candidates: tuple[str, ...],
) -> Hashable:
    if explicit is not None:
        return explicit
    matches = [c for c in candidates if c in df.columns]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise SchemaError(
            f"multiple canonical columns found for {param} ({matches}); pass {param}=... explicitly"
        )
    raise SchemaError(
        f"missing required argument {param}=... (no canonical column {list(candidates)} found in "
        f"table columns {list(df.columns)})"
    )


def _clean_column(series: pd.Series[Any]) -> npt.NDArray[Any]:
    """Copy a Series to a numpy array, turning pd.NA / pd.NaT into None."""
    if isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        if pd.api.types.is_numeric_dtype(series.dtype) and not series.isna().any():
            return np.asarray(series.to_numpy(copy=True))
        return np.array([None if _is_missing(v) else _plain(v) for v in series], dtype=object)
    arr = np.asarray(series.to_numpy(copy=True))
    if arr.dtype == object:
        return np.array([None if _is_missing(v) else _plain(v) for v in arr], dtype=object)
    return arr


def canonical_text(x: Any) -> str:
    """Stable text for fingerprints: missing is empty, integral floats print as ints."""
    if _is_missing(x):
        return ""
    x = _plain(x)
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def _as_pandas(df: object) -> pd.DataFrame:
    """A pandas DataFrame as it is, or an Arrow table converted through pyarrow."""
    if isinstance(df, pd.DataFrame):  # first: pandas >= 2.2 frames also export Arrow streams
        return df
    if not hasattr(df, "__arrow_c_stream__"):
        raise TypeError(
            "expected a pandas DataFrame or an Arrow table (a polars DataFrame, DuckDB relation or "
            f"pyarrow Table), got {type(df).__name__}"
        )
    pa = _import_pyarrow(f"reading a {type(df).__name__}")
    return _arrow_to_pandas(pa.table(df))


LongInput = (
    pd.DataFrame | ArrowStreamExportable | Mapping[Any, Sequence[Any]] | Sequence[Mapping[Any, Any]]
)
WideInput = pd.DataFrame | ArrowStreamExportable | Mapping[Any, Sequence[Any]] | npt.NDArray[Any]


def _as_long_frame(df: object) -> pd.DataFrame:
    """Convert a long-form DataFrame, Arrow table, columnar dict, or record list to DataFrame."""
    if isinstance(df, pd.DataFrame) or hasattr(df, "__arrow_c_stream__"):
        return _as_pandas(df)
    if isinstance(df, Mapping):
        try:
            return pd.DataFrame(dict(df))
        except ValueError as exc:
            raise SchemaError(f"cannot build ratings table from mapping: {exc}") from exc
    if isinstance(df, Sequence) and not isinstance(df, str | bytes | bytearray):
        if len(df) == 0:
            raise SchemaError("ratings records sequence is empty")
        if all(isinstance(row, Mapping) for row in df):
            return pd.DataFrame.from_records([dict(row) for row in df])
    raise TypeError(
        "expected a pandas DataFrame or an Arrow table (a polars DataFrame, DuckDB relation or "
        "pyarrow Table), or a columnar dict / sequence of record dicts; "
        f"got {type(df).__name__}"
    )


def _as_wide_frame(df: object) -> pd.DataFrame:
    """Convert a wide DataFrame, Arrow table, coder-sequence dict, or 2D array to DataFrame."""
    if isinstance(df, pd.DataFrame) or hasattr(df, "__arrow_c_stream__"):
        return _as_pandas(df)
    if isinstance(df, np.ndarray):
        if df.ndim != 2:
            raise SchemaError(
                f"wide numpy array must be 2D with shape (n_units, n_coders); got {df.ndim}D "
                f"with shape {df.shape}"
            )
        n_units, n_coders = df.shape
        return pd.DataFrame(
            df,
            index=[f"unit_{i}" for i in range(n_units)],
            columns=[f"rater_{j}" for j in range(n_coders)],
        )
    if isinstance(df, Mapping):
        if not df:
            raise SchemaError("wide ratings mapping is empty")
        try:
            return pd.DataFrame(dict(df))
        except ValueError as exc:
            raise SchemaError(f"cannot build wide ratings table from mapping: {exc}") from exc
    raise TypeError(
        "expected a pandas DataFrame, Arrow table, mapping of coder sequences, or 2D numpy array; "
        f"got {type(df).__name__}"
    )


def read_jsonl_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects from a ``.jsonl`` / ``.ndjson`` file."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SchemaError(
                    f"malformed JSON on line {lineno} of {file_path}: {exc.msg}"
                ) from exc
            if not isinstance(parsed, dict):
                raise SchemaError(
                    f"expected a JSON object on line {lineno} of {file_path}, "
                    f"got {type(parsed).__name__}"
                )
            records.append(parsed)
    if not records:
        raise SchemaError(f"JSONL file is empty: {file_path}")
    return records


def _import_pyarrow(purpose: str) -> Any:
    try:
        return importlib.import_module("pyarrow")
    except ImportError as exc:
        raise ImportError(
            f"{purpose} needs pyarrow; install it with: pip install 'reliability-lab[parquet]'"
        ) from exc


def _arrow_to_pandas(table: Any) -> pd.DataFrame:
    """pyarrow's default conversion: missing values become None or NaN, never pd.NA.

    pyarrow before 23 cannot convert dictionaries with unsigned indices (polars
    categoricals), so their indices are cast to int64 first. Integer columns
    with nulls stay Python ints and None instead of being promoted to float64.
    """
    pa = _import_pyarrow("converting an Arrow table")
    for i, column in enumerate(table.columns):
        kind = column.type
        if pa.types.is_dictionary(kind) and not pa.types.is_signed_integer(kind.index_type):
            chunks = [
                pa.DictionaryArray.from_arrays(c.indices.cast(pa.int64()), c.dictionary)
                for c in column.chunks
            ]
            signed = pa.chunked_array(chunks, type=pa.dictionary(pa.int64(), kind.value_type))
            table = table.set_column(i, table.field(i).with_type(signed.type), signed)
    frame: pd.DataFrame = table.to_pandas()
    for name, column in zip(table.column_names, table.columns, strict=True):
        if pa.types.is_integer(column.type) and column.null_count > 0:
            frame[name] = pd.Series(column.to_pylist(), index=frame.index, dtype=object)
    return frame


def fingerprint_rows(columns: dict[str, Iterable[Any]]) -> str:
    """sha256 over rows of named columns, independent of row order."""
    names = list(columns)
    texts = [list(map(canonical_text, col)) for col in columns.values()]
    rows = sorted("\x1f".join(parts) for parts in zip(*texts, strict=True))
    digest = hashlib.sha256("\x1f".join(names).encode("utf-8"))
    if rows:
        digest.update(b"\n" + "\n".join(rows).encode("utf-8"))
    return digest.hexdigest()


class RatingFrame:
    """Validated long-form ratings.

    Build one with :meth:`from_long`. Each row is one rating attempt by one rater
    on one unit. Its ``status`` says whether a value was observed, the rater
    abstained, the item was inapplicable, or the attempt failed (parse or provider
    error). The frame is copied on construction and never mutated afterwards.
    """

    def __init__(self, data: pd.DataFrame, declared: frozenset[str], implicit_status: bool) -> None:
        self._data = data
        self._declared = declared
        self._implicit_status = implicit_status
        self._fingerprint: str | None = None

    def fingerprint(self) -> str:
        """sha256 of the validated ratings (declared fields only).

        Rows are sorted before hashing, and values are written as canonical text,
        so the fingerprint ignores row order and dtype changes such as ``1`` vs
        ``1.0``.
        """
        if self._fingerprint is None:
            fields = [f for f in FIELDS if f in self._declared]
            self._fingerprint = fingerprint_rows({f: self._data[f] for f in fields})
        return self._fingerprint

    @classmethod
    def from_long(
        cls,
        df: LongInput,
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
        """Validate a long-form table and map its columns to canonical fields.

        Each keyword names the column of ``df`` that holds that field. If ``unit``,
        ``rater`` or ``value`` are omitted, canonical column names (``unit_id``/``unit``,
        ``rater_id``/``rater``, ``value``) are auto-detected unambiguously. Without
        ``status`` every row must carry a value and is recorded as observed. Pass a
        status column whenever abstentions or failed attempts exist. ``attempt`` numbers
        the retries of one call (1, 2, ...); a study then declares which attempt counts.
        Optional telemetry fields (``prompt_tokens``, ``completion_tokens``,
        ``latency_ms``, ``cost``) record per-attempt non-negative resource metrics.

        ``df`` is a pandas DataFrame, an Arrow table (polars DataFrame, DuckDB relation
        or pyarrow Table), a columnar mapping ``{column: sequence}``, or a sequence of
        record mappings ``[{column: value}, ...]``. Arrow tables are converted to pandas
        through pyarrow, the ``parquet`` extra; the ratings are copied, not shared.
        """
        frame = _as_long_frame(df)
        unit = _auto_column(frame, unit, "unit", ("unit_id", "unit"))
        rater = _auto_column(frame, rater, "rater", ("rater_id", "rater"))
        value = _auto_column(frame, value, "value", ("value",))
        mapping: dict[str, Hashable | None] = {
            "unit_id": unit,
            "rater_id": rater,
            "value": value,
            "status": status,
            "group_id": group,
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
        absent = [c for c in mapping.values() if c is not None and c not in frame.columns]
        if absent:
            raise SchemaError(f"columns not found in the ratings table: {preview(absent)}")

        n = len(frame)
        columns: dict[str, Any] = {}
        for field, column in mapping.items():
            if column is None:
                columns[field] = np.full(n, None, dtype=object)
            else:
                columns[field] = _clean_column(frame[column])
        data = pd.DataFrame(columns, index=frame.index)

        for field in ("unit_id", "rater_id"):
            _require_complete(data, field, mapping[field])

        if status is None:
            missing = data.index[data["value"].isna()]
            if len(missing):
                raise SchemaError(
                    f"value is missing in {len(missing)} rows {preview(missing)}. Pass status= "
                    "with a status column so that abstentions and failed attempts are explicit."
                )
            data["status"] = Status.OBSERVED.value
        else:
            data["status"] = _normalise_status(data["status"], status)
            unobserved = data.index[(data["status"] == Status.OBSERVED) & data["value"].isna()]
            if len(unobserved):
                raise SchemaError(
                    f"{len(unobserved)} rows have status 'observed' but no value "
                    f"{preview(unobserved)}"
                )

        declared = frozenset(f for f, c in mapping.items() if c is not None)
        for field in ("group_id", "stratum"):
            if field in declared:
                _require_complete(data, field, mapping[field])
                _require_constant_within(data, field, "unit_id")
        if "attempt" in declared:
            _require_complete(data, "attempt", attempt)
            raw_attempt = data["attempt"]
            is_bool = np.array([isinstance(v, bool | np.bool_) for v in raw_attempt], dtype=bool)
            numeric = pd.to_numeric(raw_attempt, errors="coerce")
            arr = numeric.to_numpy(dtype=float, na_value=np.nan)
            valid = (~is_bool) & np.isfinite(arr) & (arr >= 1) & (np.floor(arr) == arr)
            bad = data.index[~valid]
            if len(bad):
                raise SchemaError(
                    f"attempt (column {attempt!r}) must be numeric (a positive whole number); "
                    f"{len(bad)} rows are not {preview(bad)}"
                )
            data["attempt"] = arr.astype(np.int64)

        for field in TELEMETRY_FIELDS:
            if field in declared:
                data[field] = _validate_nonneg_numeric(
                    data[field],
                    field=field,
                    column=mapping[field],
                    index=data.index,
                    whole=field in ("prompt_tokens", "completion_tokens"),
                )

        is_llm = data["model_id"].notna()
        if is_llm.any():
            if "condition_id" not in declared:
                raise SchemaError(
                    "LLM rows (non-null model_id) need condition_id: the frozen prompt, rubric, "
                    "parser, candidate order and generation settings of the judge."
                )
            bad = data.index[is_llm & data["condition_id"].isna()]
            if len(bad):
                raise SchemaError(f"{len(bad)} LLM rows have no condition_id {preview(bad)}")
            if "model_family" in declared:
                _require_constant_within(data[is_llm], "model_family", "model_id")

        return cls(data, declared | {"status"}, implicit_status=status is None)

    @classmethod
    def from_records(
        cls,
        records: Sequence[Mapping[Any, Any]],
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
        """Build a :class:`RatingFrame` from a sequence of record dicts.

        Delegates to :meth:`from_long` with the same keyword arguments and
        canonical column auto-detection.
        """
        if isinstance(records, Mapping | str | bytes | bytearray) or not isinstance(
            records, Sequence
        ):
            raise TypeError(f"records must be a sequence of mappings, got {type(records).__name__}")
        if len(records) == 0:
            raise SchemaError("ratings records sequence is empty")
        if not all(isinstance(row, Mapping) for row in records):
            raise SchemaError("every item in records must be a mapping of column names to values")
        return cls.from_long(
            records,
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

    @classmethod
    def from_jsonl(
        cls,
        path: str | os.PathLike[str],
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
        """Build a :class:`RatingFrame` from a ``.jsonl`` / ``.ndjson`` log file.

        Blank lines are ignored. Raises :class:`SchemaError` on malformed JSON,
        non-object lines, or empty files, and delegates to :meth:`from_records`.
        """
        records = read_jsonl_records(path)
        return cls.from_records(
            records,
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

    @classmethod
    def from_wide(
        cls,
        df: WideInput,
        *,
        unit: Hashable | None = None,
        raters: Sequence[Hashable] | None = None,
        rater_name: str = "rater_id",
        drop_missing: bool = True,
    ) -> RatingFrame:
        """Build a :class:`RatingFrame` from a wide items x raters matrix.

        Parameters
        ----------
        df:
            A pandas DataFrame, Arrow table, mapping of ``{coder: ratings_per_unit}``,
            or 2D numpy array with shape ``(n_units, n_coders)`` (which auto-generates
            ``unit_0..`` and ``rater_0..`` labels).
        unit:
            Optional column name holding unit identifiers. When omitted, ``df.index``
            is used.
        raters:
            Optional subset of columns to treat as rater columns. Defaults to all
            columns other than ``unit``.
        rater_name:
            Name of the melted rater column passed internally (default ``"rater_id"``).
        drop_missing:
            When True (default), missing cells (``None`` / ``NaN`` / ``pd.NA``) are
            dropped as unrated pairs instead of failing validation.
        """
        frame = _as_wide_frame(df)
        if unit is not None:
            if unit not in frame.columns:
                raise SchemaError(
                    f"unit column {unit!r} not in table; available columns: {list(frame.columns)}"
                )
            unit_series = frame[unit]
            value_cols = [c for c in frame.columns if c != unit] if raters is None else list(raters)
        else:
            if frame.index.has_duplicates:
                raise SchemaError(
                    "wide DataFrame index has duplicate unit labels; pass unit=<column> or use "
                    "unique unit IDs in the index"
                )
            unit_series = pd.Series(frame.index, index=frame.index)
            value_cols = list(frame.columns) if raters is None else list(raters)

        missing_cols = [c for c in value_cols if c not in frame.columns]
        if missing_cols:
            raise SchemaError(
                f"rater columns {preview(missing_cols)} not in table; available: "
                f"{list(frame.columns)}"
            )
        if len(value_cols) < 2:
            raise SchemaError("wide ratings table needs at least two rater columns")

        work = frame[value_cols].copy()
        unit_col = "__rl_unit__"
        while unit_col in work.columns or unit_col == rater_name:
            unit_col = f"_{unit_col}"
        work[unit_col] = unit_series.to_numpy()
        melted = work.melt(
            id_vars=[unit_col],
            value_vars=value_cols,
            var_name=rater_name,
            value_name="value",
        )
        if drop_missing:
            melted = melted.loc[~melted["value"].isna()].reset_index(drop=True)
        return cls.from_long(melted, unit=unit_col, rater=rater_name, value="value")

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        counts = self._data["status"].value_counts()
        status = ", ".join(f"{k}={int(v)}" for k, v in counts.items())
        return (
            f"RatingFrame(rows={len(self)}, units={self.n_units}, "
            f"raters={self._data['rater_id'].nunique()}, status: {status})"
        )

    @property
    def declared(self) -> frozenset[str]:
        """Canonical fields that were mapped to a column (``status`` always counts)."""
        return self._declared

    @property
    def implicit_status(self) -> bool:
        """True when no status column was given and every row was taken as observed."""
        return self._implicit_status

    @property
    def n_units(self) -> int:
        return int(self._data["unit_id"].nunique())

    @property
    def is_llm(self) -> npt.NDArray[np.bool_]:
        """Mask of rows produced by an LLM judge (rows with a model_id)."""
        return self._data["model_id"].notna().to_numpy()

    def to_frame(self) -> pd.DataFrame:
        """A copy of the validated table, with canonical column names."""
        return self._data.copy()

    def _subset(self, mask: npt.NDArray[np.bool_]) -> RatingFrame:
        """The rows selected by a boolean mask. Every row and per-unit check that
        held for the whole frame still holds for a subset, so nothing is re-run."""
        return RatingFrame(self._data[mask].copy(), self._declared, self._implicit_status)

    def observed_values(self) -> list[Any]:
        """Distinct observed values, sorted when they are mutually comparable.

        Useful for declaring a value domain explicitly:
        ``values=ratings.observed_values()``.
        """
        observed = self._data.loc[self._data["status"] == Status.OBSERVED, "value"]
        unique = [_plain(v) for v in pd.unique(observed)]
        try:
            return sorted(unique)
        except TypeError:
            return unique


def _require_complete(data: pd.DataFrame, field: str, column: Hashable | None) -> None:
    missing = data.index[data[field].isna()]
    if len(missing):
        raise SchemaError(
            f"{field} (column {column!r}) is missing in {len(missing)} rows {preview(missing)}"
        )


def _require_constant_within(data: pd.DataFrame, field: str, key: str) -> None:
    per_key = data.groupby(key, sort=False)[field].nunique()
    bad = per_key.index[per_key > 1]
    if len(bad):
        raise SchemaError(
            f"each {key} must have exactly one {field}; {len(bad)} have several {preview(bad)}"
        )


def _normalise_status(raw: pd.Series[Any], column: Hashable) -> pd.Series[Any]:
    missing = raw.index[raw.isna()]
    if len(missing):
        raise SchemaError(
            f"status (column {column!r}) is missing in {len(missing)} rows {preview(missing)}"
        )
    labels = raw.map(str)
    legal = {s.value for s in Status}
    unknown = sorted(set(labels[~labels.isin(legal)]))
    if unknown:
        raise SchemaError(
            f"unknown status labels {preview(unknown)}; expected one of {sorted(legal)}"
        )
    return labels.astype(object)


def _validate_nonneg_numeric(
    raw: pd.Series[Any],
    *,
    field: str,
    column: Hashable | None,
    index: pd.Index[Any],
    whole: bool = False,
) -> pd.Series[Any]:
    """Validate optional non-negative finite numbers; preserve nulls as None."""
    present = ~raw.isna()
    if pd.api.types.is_numeric_dtype(raw.dtype) and not pd.api.types.is_bool_dtype(raw.dtype):
        is_bool = np.zeros(len(raw), dtype=bool)
    else:
        is_bool = np.array([isinstance(v, bool | np.bool_) for v in raw], dtype=bool)
    numeric = pd.to_numeric(raw, errors="coerce")
    arr = numeric.to_numpy(dtype=float, na_value=np.nan)
    ok = (~present) | ((~is_bool) & np.isfinite(arr) & (arr >= 0.0))
    if whole:
        ok &= (~present) | (np.floor(arr) == arr)
    bad = index[~ok]
    if len(bad):
        desc = "non-negative whole number" if whole else "non-negative finite number"
        raise SchemaError(
            f"{field} (column {column!r}) must be a {desc}; {len(bad)} rows are not {preview(bad)}"
        )
    present_arr = present.to_numpy(dtype=bool)
    if whole:
        obj = np.full(len(arr), None, dtype=object)
        obj[present_arr] = np.rint(arr[present_arr]).astype(np.int64)
        return pd.Series(obj, index=index, dtype=object)
    obj_f = np.full(len(arr), None, dtype=object)
    obj_f[present_arr] = arr[present_arr]
    return pd.Series(obj_f, index=index, dtype=object)


__all__ = [
    "ERROR_STATUSES",
    "FIELDS",
    "TELEMETRY_FIELDS",
    "ArrowStreamExportable",
    "RatingFrame",
    "Status",
    "canonical_text",
    "fingerprint_rows",
    "preview",
]
