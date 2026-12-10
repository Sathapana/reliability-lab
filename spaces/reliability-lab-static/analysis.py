"""The Python side of the static Space: runs in the browser under Pyodide.

The page loads a ratings table into ``inspect_table``, then calls ``run`` with the
column mapping and the study settings. Every function returns a JSON string, so the
JavaScript side never handles Python objects.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from reliability_lab import (
    CoderSpec,
    RatingFrame,
    ReliabilityLabError,
    ReliabilityStudy,
    __version__,
)

# Limits that keep one run responsive in a browser tab.
MAX_ROWS = 200_000
MAX_RESAMPLES = 5_000
MAX_VALUES = 50

GUESSES = {
    "unit": ("unit_id", "unit", "item", "item_id", "id", "question"),
    "rater": ("rater_id", "rater", "annotator", "coder", "observer", "judge", "model"),
    "value": ("value", "label", "score", "rating", "answer"),
    "status": ("status",),
}

_TABLE: pd.DataFrame | None = None


class UserError(Exception):
    """A problem with the input, reported to the page as a plain message."""


# --------------------------------------------------------------------------- helpers


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps({"ok": True, **payload}, allow_nan=False, default=str)


def _error(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


def _frame(df: pd.DataFrame, digits: int = 4) -> dict[str, Any]:
    """A table as {columns, rows}, with NaN as null and numbers rounded."""
    split = json.loads(df.round(digits).to_json(orient="split", index=False))
    return {"columns": [str(c) for c in split["columns"]], "rows": split["data"]}


def _guess(columns: list[str], field: str) -> str | None:
    lowered = {c.lower(): c for c in columns}
    return next((lowered[n] for n in GUESSES[field] if n in lowered), None)


def _observed(df: pd.DataFrame, value: str | None, status: str | None) -> list[Any]:
    if not value or value not in df.columns:
        return []
    s = df[value]
    if status and status in df.columns:
        s = s[df[status].astype(str).str.lower() == "observed"]
    uniques = list(pd.unique(s.dropna()))
    try:
        return sorted(uniques)
    except TypeError:
        return uniques


def _parse_values(tokens: list[str], observed: list[Any]) -> list[Any]:
    """Map scale tokens back to the column's own values and types."""
    lookup = {str(v): v for v in observed}
    out: list[Any] = []
    for token in (t.strip() for t in tokens):
        if not token:
            continue
        if token in lookup:
            out.append(lookup[token])
            continue
        for cast in (int, float):
            try:
                out.append(cast(token))
                break
            except ValueError:
                pass
        else:
            out.append(token)
    return out


def _read(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in (".tsv", ".tab"):
        df = pd.read_csv(path, sep="\t")
    elif suffix in (".jsonl", ".ndjson"):
        df = pd.read_json(path, lines=True)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")
    if df.empty:
        raise UserError("The table is empty.")
    if len(df) > MAX_ROWS:
        raise UserError(f"The table has {len(df):,} rows; this demo accepts up to {MAX_ROWS:,}.")
    df.columns = [str(c) for c in df.columns]
    # A numeric column with gaps is read as float (1.0, 2.0, ...): keep whole numbers whole.
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s) and s.notna().any() and (s.dropna() % 1 == 0).all():
            df[col] = s.astype("Int64").astype(object).where(s.notna(), None)
    return df


# --------------------------------------------------------------------------- API


def inspect_table(path: str) -> str:
    """Load a table, keep it for ``run``, and suggest a column mapping."""
    global _TABLE
    try:
        df = _read(path)
    except UserError as exc:
        return _error(str(exc))
    except Exception as exc:  # pandas parser errors come in many types
        return _error(f"Could not read the file: {exc}")
    _TABLE = df
    cols = list(df.columns)
    guesses = {f: _guess(cols, f) for f in GUESSES}
    values = _observed(df, guesses["value"], guesses["status"])
    return _ok(
        {
            "columns": cols,
            "n_rows": len(df),
            "guesses": guesses,
            "values": [str(v) for v in values],
            "preview": _frame(df.head(8)),
        }
    )


def observed_values(value: str | None, status: str | None) -> str:
    if _TABLE is None:
        return _ok({"values": []})
    return _ok({"values": [str(v) for v in _observed(_TABLE, value, status or None)]})


def run(params_json: str) -> str:
    try:
        return _ok(_run(json.loads(params_json)))
    except UserError as exc:
        return _error(str(exc))
    except ReliabilityLabError as exc:
        return _error(f"{type(exc).__name__}: {exc}")
    except (ValueError, TypeError, KeyError) as exc:
        return _error(f"Could not analyse this table: {exc}")


def _run(p: dict[str, Any]) -> dict[str, Any]:
    df = _TABLE
    if df is None:
        raise UserError("Load a ratings table or an example first.")
    unit, rater, value = p.get("unit"), p.get("rater"), p.get("value")
    status = p.get("status") or None
    if not (unit and rater and value):
        raise UserError("Choose the unit, rater and value columns.")
    if len({unit, rater, value}) < 3:
        raise UserError("The unit, rater and value columns must be three different columns.")
    values = _parse_values(p.get("values", []), _observed(df, value, status))
    if len(values) < 2:
        raise UserError("Declare at least two values on the scale.")
    if len(values) > MAX_VALUES:
        raise UserError(f"This demo accepts up to {MAX_VALUES} scale values.")
    declared = {}
    for name in ("abstain_as", "inapplicable_as"):
        token = str(p.get(name) or "missing").strip()
        declared[name] = "missing" if token == "missing" else _parse_values([token], values)[0]
    scheme = p.get("scheme", "units")
    n_resamples = int(min(max(int(p.get("n_resamples", 1000)), 100), MAX_RESAMPLES))
    seed = int(p.get("seed", 7))

    with warnings.catch_warnings():
        # Warnings are kept on the results and shown on the page.
        warnings.simplefilter("ignore")
        ratings = RatingFrame.from_long(df, unit=unit, rater=rater, value=value, status=status)
        study = ReliabilityStudy(
            ratings,
            measurement=p.get("measurement", "nominal"),
            values=values,
            coders=CoderSpec(by="rater_id"),
            design="human_panel",
            **declared,
        )
        result = study.alpha()
        boot = (
            None
            if scheme == "none"
            else result.bootstrap(scheme=scheme, n_resamples=n_resamples, random_state=seed)
        )
        jack = result.coder_jackknife() if result.coverage.n_coders >= 3 else None

    est = result["as_missing"]
    cov = result.coverage
    estimates = result.to_frame()
    if boot is not None:
        intervals = boot.to_frame()[["estimate", "low", "high", "n_failed"]]
        estimates = estimates.merge(intervals, on="estimate", how="left")
    estimates = estimates.drop(columns=["n_imputed", "n_unanchored"], errors="ignore")
    per_unit = est.per_unit.sort_values("d_o_contribution", ascending=False).head(25)
    influence = (
        jack.influence[jack.influence["estimate"] == "as_missing"].drop(columns="estimate")
        if jack is not None
        else None
    )
    interval = None
    if boot is not None:
        i = boot["as_missing"]
        interval = {
            "low": i.low,
            "high": i.high,
            "scheme": boot.scheme,
            "method": boot.method,
            "n_resamples": boot.n_resamples,
            "confidence": boot.confidence,
        }

    report = {
        "generated_by": f"reliability-lab {__version__} (Hugging Face static Space, Pyodide)",
        "alpha": result.to_dict(),
        "bootstrap": None if boot is None else boot.to_dict(),
        "coder_jackknife": None if jack is None else jack.to_dict(),
    }
    markdown = [result.to_markdown()]
    if boot is not None:
        markdown.append(boot.to_markdown())
    if jack is not None:
        markdown.append(jack.to_markdown())
    warned = list(result.warnings) + (list(boot.warnings) if boot is not None else [])

    def finite(x: float) -> float | None:
        return None if x != x else float(x)

    return {
        "version": __version__,
        "summary": {
            "alpha": finite(est.alpha),
            "measurement": result.measurement,
            "n_units": cov.n_units,
            "n_coders": cov.n_coders,
            "n_ratings": cov.n_ratings,
            "coding_density": cov.coding_density,
            "observed_agreement": finite(est.observed_agreement),
            "undefined_reason": est.undefined_reason,
            "interval": None
            if interval is None
            else {**interval, "low": finite(interval["low"]), "high": finite(interval["high"])},
        },
        "warnings": [{"category": w.category, "message": w.message} for w in warned],
        "notes": list(result.notes),
        "estimates": _frame(estimates),
        "per_unit": _frame(per_unit),
        "coverage": _frame(cov.per_coder.reset_index()),
        "influence": None if influence is None else _frame(influence),
        "coincidence": {
            "values": [str(v) for v in est.coincidence.index],
            "observed": est.coincidence.round(3).to_numpy().tolist(),
            "expected": est.expected.round(3).to_numpy().tolist(),
        },
        "report_json": json.dumps(report, indent=2, allow_nan=False),
        "report_md": "\n\n".join(markdown),
    }
