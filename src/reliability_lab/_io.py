"""Internal serialization, formatting, Markdown rendering, and RNG seeding helpers."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reliability_lab._version import __version__
from reliability_lab.exceptions import DesignError

#: Report JSON schema version.
SCHEMA_VERSION = 1


def _header(kind: str) -> dict[str, Any]:
    return {
        "schema": f"reliability-lab/{kind}",
        "schema_version": SCHEMA_VERSION,
        "reliability_lab_version": __version__,
    }


def _jsonable(x: Any) -> Any:
    """Recursively convert numpy and pandas scalars to JSON-safe Python values."""
    if isinstance(x, dict):
        return {str(_jsonable(k)): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if x is pd.NA or x is pd.NaT:
        return None
    return x


def _arrow_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast object columns that mix types (say ints and ``"<error>"``) to text."""
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype != object:
            continue
        kinds = {type(_jsonable(v)) for v in out[column] if v is not None and not pd.isna(v)}
        if len(kinds) > 1:
            out[column] = [None if v is None or pd.isna(v) else str(v) for v in out[column]]
    return out


def _write_json(payload: dict[str, Any], path: str | os.PathLike[str] | None) -> str:
    text = json.dumps(payload, indent=2, allow_nan=False)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _has_pyarrow() -> bool:
    return importlib.util.find_spec("pyarrow") is not None


def _write_parquet(
    tables: Mapping[str, pd.DataFrame], payload: dict[str, Any], directory: str | os.PathLike[str]
) -> Path:
    if not _has_pyarrow():
        raise ImportError(
            "to_parquet needs pyarrow; install it with: pip install 'reliability-lab[parquet]'"
        )
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        _arrow_safe(frame).to_parquet(out / f"{name}.parquet", index=False)
    _write_json(payload, out / "result.json")
    return out


def _fmt(x: float) -> str:
    return "nan" if math.isnan(x) else f"{x:.3f}"


def _fmt_any(x: Any) -> str:
    if isinstance(x, float | np.floating):
        return _fmt(float(x))
    return str(x)


def _df_to_markdown(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-Flavored Markdown pipe table without extra deps."""
    if frame.empty and len(frame.columns) == 0:
        return "_(empty table)_"
    cols = [str(c) for c in frame.columns]

    def _cell(val: Any) -> str:
        if val is None or val is pd.NA or val is pd.NaT:
            return ""
        if isinstance(val, float | np.floating):
            fval = float(val)
            if math.isnan(fval):
                return "nan"
            return f"{fval:.4f}" if abs(fval) < 1000 else f"{fval:g}"
        text = str(val).replace("|", "\\|").replace("\n", " ")
        return text

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(_cell(row[c]) for c in frame.columns) + " |"
        for row in frame.to_dict(orient="records")
    ]
    return "\n".join([header, sep, *rows])


def _write_markdown(text: str, path: str | os.PathLike[str] | None) -> str:
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _render_result_markdown(
    title: str,
    metadata: Mapping[str, Any],
    frame: pd.DataFrame,
    warnings: Sequence[Any] = (),
    notes: Sequence[str] = (),
    path: str | os.PathLike[str] | None = None,
) -> str:
    """Render a standardized GFM Markdown report for any Result object."""
    lines = [f"# {title}", ""]
    if metadata:
        for k, v in metadata.items():
            lines.append(f"- **{k}:** `{v}`")
        lines.append("")
    lines.append(_df_to_markdown(frame))
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for w in warnings:
            cat = getattr(w, "category", "Warning")
            msg = getattr(w, "message", str(w))
            lines.append(f"- **{cat}:** {msg}")
    if notes:
        lines.extend(["", "## Notes", ""])
        for note in notes:
            lines.append(f"- {note}")
    return _write_markdown("\n".join(lines) + "\n", path)


def _seed(random_state: int | np.random.Generator | None) -> int:
    """The integer seed behind the resamples, so every result can be reproduced."""
    if random_state is None:
        return int(np.random.default_rng().integers(0, 2**63 - 1))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**63 - 1))
    if isinstance(random_state, bool) or not isinstance(random_state, int | np.integer):
        raise TypeError(f"random_state must be an int, a Generator or None; got {random_state!r}")
    if random_state < 0:
        raise DesignError("random_state must be non-negative")
    return int(random_state)


__all__ = [
    "SCHEMA_VERSION",
    "_arrow_safe",
    "_df_to_markdown",
    "_fmt",
    "_fmt_any",
    "_has_pyarrow",
    "_header",
    "_jsonable",
    "_render_result_markdown",
    "_seed",
    "_write_json",
    "_write_markdown",
    "_write_parquet",
]
