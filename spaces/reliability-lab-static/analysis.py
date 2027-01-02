"""The Python side of the static Space: runs in the browser under Pyodide.

The page loads a ratings table into ``inspect_table``, then calls ``run`` with the
column mapping and the study settings. Every function returns a JSON string, so the
JavaScript side never handles Python objects.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from reliability_lab import (
    CoderSpec,
    RatingFrame,
    ReliabilityLabError,
    ReliabilityStudy,
    Status,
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
    "model_id": ("model_id", "model", "llm_model"),
    "condition_id": ("condition_id", "condition", "prompt", "prompt_id"),
}

VALID_DESIGNS = ("human_panel", "inter_model", "human_llm_alignment")

_TABLE: pd.DataFrame | None = None
# The pandas call that reads the loaded file, for the Python code the page shows.
_LOADER = "pd.read_csv({name})"


class UserError(Exception):
    """A problem with the input, reported to the page as a plain message."""


# --------------------------------------------------------------------------- helpers


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps({"ok": True, **payload}, allow_nan=False, default=str)


def _error(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


def _finite(x: Any) -> float | None:
    if x is None:
        return None
    val = float(x)
    return None if not math.isfinite(val) else val


def _frame(df: pd.DataFrame) -> dict[str, Any]:
    """A table as {columns, rows}, with NaN as null.

    Numbers keep ten decimals: the page rounds once, for display, so the same
    quantity reads the same in the headline, the plot and the tables.
    """
    split = json.loads(df.to_json(orient="split", index=False, double_precision=10))
    return {"columns": [str(c) for c in split["columns"]], "rows": split["data"]}


def _guess(columns: list[str], field: str) -> str | None:
    lowered = {c.lower(): c for c in columns}
    return next((lowered[n] for n in GUESSES[field] if n in lowered), None)


def _non_empty_mask(series: pd.Series[Any]) -> pd.Series[bool]:
    return series.notna() & (series.astype(str).str.strip() != "")


def _detect_design(df: pd.DataFrame, guesses: dict[str, str | None]) -> tuple[str, str | None]:
    """Infer the default study design and consensus rater from guessed columns."""
    model_col = guesses.get("model_id")
    if model_col and model_col in df.columns:
        is_llm = _non_empty_mask(df[model_col])
        if bool(is_llm.any()) and bool((~is_llm).any()):
            consensus: str | None = None
            rater_col = guesses.get("rater")
            if rater_col and rater_col in df.columns:
                human_raters = [str(v) for v in pd.unique(df.loc[~is_llm, rater_col].dropna())]
                if "consensus" in human_raters:
                    consensus = "consensus"
                else:
                    consensus = next(
                        (r for r in human_raters if r.strip().lower() == "consensus"),
                        None,
                    )
            return "human_llm_alignment", consensus
        if bool(is_llm.all()):
            return "inter_model", None
    return "human_panel", None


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


def _read(path: str) -> tuple[pd.DataFrame, str]:
    """The table, and the pandas call that reads it (a template taking ``name``)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".tsv", ".tab"):
        df, loader = pd.read_csv(path, sep="\t"), 'pd.read_csv({name}, sep="\\t")'
    elif suffix in (".jsonl", ".ndjson"):
        df, loader = pd.read_json(path, lines=True), "pd.read_json({name}, lines=True)"
    elif suffix == ".json":
        df, loader = pd.read_json(path), "pd.read_json({name})"
    else:
        df = pd.read_csv(path, sep=None, engine="python")
        header = Path(path).read_text(encoding="utf-8-sig").split("\n", 1)[0]
        comma = header.count(",") == len(df.columns) - 1
        loader = (
            "pd.read_csv({name})" if comma else 'pd.read_csv({name}, sep=None, engine="python")'
        )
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
    return df, loader


def _plain(value: Any) -> Any:
    """A numpy scalar as a Python one, so code shows ``1`` and not ``np.int64(1)``."""
    return value.item() if hasattr(value, "item") else value


def _ranked_units(per_unit: pd.DataFrame) -> pd.DataFrame:
    """Units with any disagreement, largest first, each with its share of the total."""
    total = float(per_unit["d_o_contribution"].sum())
    ranked = per_unit[per_unit["d_o_contribution"] > 0].sort_values(
        "d_o_contribution", ascending=False
    )
    ranked.insert(1, "share_of_disagreement", ranked["d_o_contribution"] / (total or 1.0))
    return ranked.head(25)


def _python_code(
    *,
    file_name: str,
    columns: dict[str, str | None],
    study: dict[str, Any],
    bootstrap: dict[str, Any] | None,
) -> str:
    """A script that repeats this run with the library outside the browser."""

    def arguments(values: dict[str, Any]) -> str:
        return "".join(f"    {k}={v!r},\n" for k, v in values.items() if v is not None)

    # An alignment study declares its coders itself.
    by = {"human_panel": "rater_id", "inter_model": "model_id"}.get(study["design"])
    coders = f"    coders=rl.CoderSpec(by={by!r}),\n" if by else ""
    method = "alpha" if by else "alignment"
    code = (
        f'# pip install "reliability-lab=={__version__}"\n'
        "import pandas as pd\n"
        "import reliability_lab as rl\n\n"
        f"df = {_LOADER.format(name=repr(file_name))}\n"
        f"ratings = rl.RatingFrame.from_long(\n    df,\n{arguments(columns)})\n"
        f"study = rl.ReliabilityStudy(\n    ratings,\n{arguments(study)}{coders})\n"
        f"result = study.{method}()\n"
        "print(result.summary())\n"
    )
    if bootstrap is not None:
        code += (
            f"\nintervals = result.bootstrap(\n{arguments(bootstrap)})\n"
            "print(intervals.summary())\n"
        )
    return code


def _interval_payload(iv: Any) -> dict[str, Any] | None:
    if iv is None:
        return None
    return {
        "point": _finite(iv.point),
        "low": _finite(iv.low),
        "high": _finite(iv.high),
        "method_used": iv.method_used,
        "fallback_reason": iv.fallback_reason,
        "undefined_reason": iv.undefined_reason,
        "n_failed": int(iv.n_failed),
    }


def _alignment_coverage(
    ratings: RatingFrame,
    study: ReliabilityStudy,
    res: Any,
) -> pd.DataFrame:
    """Build a unified per-coder coverage table across humans, consensus, and LLMs."""
    frame = ratings.to_frame()
    is_llm = ratings.is_llm
    n_units = max(ratings.n_units, 1)
    statuses = [s.value for s in Status]

    coder_labels = frame["rater_id"].astype(str).to_numpy(dtype=object)
    if is_llm.any():
        llm_fields = list(study.coders.by)
        llm_df = frame.loc[is_llm, llm_fields].astype(str)
        if len(llm_fields) == 1:
            llm_names = llm_df.iloc[:, 0].to_numpy(dtype=object)
        else:
            llm_names = llm_df.agg(" | ".join, axis=1).to_numpy(dtype=object)
        coder_labels = coder_labels.copy()
        coder_labels[is_llm] = llm_names

    role_of: dict[str, str] = {}
    ordered_coders: list[str] = []
    for h in res.human_coders:
        role_of[str(h)] = "human"
        ordered_coders.append(str(h))
    if res.consensus_coder is not None:
        role_of[str(res.consensus_coder)] = "consensus"
        ordered_coders.append(str(res.consensus_coder))
    for llm in res.llm_coders:
        role_of[str(llm)] = "llm"
        ordered_coders.append(str(llm))

    table = pd.crosstab(
        pd.Series(coder_labels, name="coder"),
        pd.Series(frame["status"].to_numpy(), name="status"),
    ).reindex(index=ordered_coders, columns=statuses, fill_value=0)
    table.columns.name = None

    out = table.reset_index()
    out.insert(0, "role", [role_of.get(c, "") for c in out["coder"]])
    ratings_count = table.sum(axis=1).to_numpy()
    out.insert(2, "ratings", ratings_count)
    denom = pd.Series(ratings_count).replace(0, pd.NA)
    out["coverage"] = table[Status.OBSERVED.value].to_numpy() / n_units
    out["abstention_rate"] = (table[Status.ABSTAINED.value].to_numpy() / denom).astype(float)
    out["error_rate"] = (
        (table[Status.PARSE_ERROR.value].to_numpy() + table[Status.PROVIDER_ERROR.value].to_numpy())
        / denom
    ).astype(float)
    return out


# --------------------------------------------------------------------------- API


def inspect_table(path: str) -> str:
    """Load a table, keep it for ``run``, and suggest a column mapping."""
    global _TABLE, _LOADER
    try:
        df, loader = _read(path)
    except UserError as exc:
        return _error(str(exc))
    except Exception as exc:  # pandas parser errors come in many types
        return _error(f"Could not read the file: {exc}")
    _TABLE, _LOADER = df, loader
    cols = list(df.columns)
    guesses = {f: _guess(cols, f) for f in GUESSES}
    design, consensus = _detect_design(df, guesses)
    values = _observed(df, guesses["value"], guesses["status"])
    return _ok(
        {
            "columns": cols,
            "n_rows": len(df),
            "guesses": guesses,
            "design": design,
            "consensus": consensus,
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
    model_id = p.get("model_id") or None
    condition_id = p.get("condition_id") or None
    design = p.get("design") or "human_panel"
    consensus = (p.get("consensus") or "").strip() or None
    method = p.get("method") or "percentile"
    on_undefined = "percentile" if method == "bca" else "nan"

    if not (unit and rater and value):
        raise UserError("Choose the unit, rater and value columns.")
    if len({unit, rater, value}) < 3:
        raise UserError("The unit, rater and value columns must be three different columns.")
    if design not in VALID_DESIGNS:
        raise UserError(f"Unsupported study design {design!r}; choose from {list(VALID_DESIGNS)}.")
    if design in ("inter_model", "human_llm_alignment") and not model_id:
        raise UserError(f"Choose the model column for the {design} design.")

    values = _parse_values(p.get("values", []), _observed(df, value, status))
    if len(values) < 2:
        raise UserError("Declare at least two values on the scale.")
    if len(values) > MAX_VALUES:
        raise UserError(f"This demo accepts up to {MAX_VALUES} scale values.")

    declared: dict[str, Any] = {}
    for name in ("abstain_as", "inapplicable_as"):
        token = str(p.get(name) or "missing").strip()
        declared[name] = "missing" if token == "missing" else _parse_values([token], values)[0]

    measurement = p.get("measurement", "nominal")
    scheme = p.get("scheme", "units")
    n_resamples = int(min(max(int(p.get("n_resamples", 1000)), 100), MAX_RESAMPLES))
    seed = int(p.get("seed", 7))

    with warnings.catch_warnings():
        # Warnings are kept on the results and shown on the page.
        warnings.simplefilter("ignore")
        ratings = RatingFrame.from_long(
            df,
            unit=unit,
            rater=rater,
            value=value,
            status=status,
            model_id=model_id,
            condition_id=condition_id,
        )
        if design == "human_llm_alignment":
            out = _run_alignment(
                ratings=ratings,
                measurement=measurement,
                values=values,
                consensus=consensus,
                declared=declared,
                scheme=scheme,
                method=method,
                on_undefined=on_undefined,
                n_resamples=n_resamples,
                seed=seed,
            )
        else:
            out = _run_alpha(
                ratings=ratings,
                design=design,
                measurement=measurement,
                values=values,
                declared=declared,
                scheme=scheme,
                method=method,
                on_undefined=on_undefined,
                n_resamples=n_resamples,
                seed=seed,
            )

    boot_args: dict[str, Any] = {"n_resamples": n_resamples, "method": method}
    if design != "human_llm_alignment":
        boot_args["scheme"] = scheme
    if on_undefined != "nan":
        boot_args["on_undefined"] = on_undefined
    out["python_code"] = _python_code(
        file_name=str(p.get("file_name") or "ratings.csv"),
        columns={
            "unit": unit,
            "rater": rater,
            "value": value,
            "status": status,
            "model_id": model_id,
            "condition_id": condition_id,
        },
        study={
            "measurement": measurement,
            "values": [_plain(v) for v in values],
            "design": design,
            "consensus": consensus if design == "human_llm_alignment" else None,
            **{k: _plain(v) for k, v in declared.items()},
        },
        bootstrap=None if scheme == "none" else {**boot_args, "random_state": seed},
    )
    return out


def _run_alignment(
    *,
    ratings: RatingFrame,
    measurement: str,
    values: list[Any],
    consensus: str | None,
    declared: dict[str, Any],
    scheme: str,
    method: str,
    on_undefined: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    study = ReliabilityStudy(
        ratings,
        measurement=measurement,
        values=values,
        design="human_llm_alignment",
        consensus=consensus,
        **declared,
    )
    res = study.alignment()
    boot = (
        None
        if scheme == "none"
        else res.bootstrap(
            n_resamples=n_resamples,
            method=method,  # type: ignore[arg-type]
            on_undefined=on_undefined,  # type: ignore[arg-type]
            random_state=seed,
        )
    )

    first_llm = res.llm_coders[0] if res.llm_coders else None
    alpha_llm_human: float | None = None
    alignment_gap: float | None = None
    alpha_human_human: float | None = _finite(res.human_pairwise.get("as_missing"))
    alpha_consensus: float | None = None
    mean_shift: float | None = None

    if first_llm is not None and not res.averaged_alignment.empty:
        prim = res.averaged_alignment[
            (res.averaged_alignment["estimate"] == "as_missing")
            & (res.averaged_alignment["llm_coder"] == first_llm)
        ]
        if not prim.empty:
            row = prim.iloc[0]
            alpha_llm_human = _finite(row["alpha_llm_human"])
            alignment_gap = _finite(row["alignment_gap"])
            alpha_human_human = _finite(row["alpha_human_human"])
            mean_shift = _finite(row["mean_shift"])

    if (
        first_llm is not None
        and res.consensus_alignment is not None
        and not res.consensus_alignment.empty
    ):
        c_prim = res.consensus_alignment[
            (res.consensus_alignment["estimate"] == "as_missing")
            & (res.consensus_alignment["llm_coder"] == first_llm)
        ]
        if not c_prim.empty:
            alpha_consensus = _finite(c_prim.iloc[0]["alpha_consensus"])
            if mean_shift is None:
                mean_shift = _finite(c_prim.iloc[0]["mean_shift"])

    # Merge averaged_alignment and consensus_alignment with paired bootstrap intervals.
    estimates = res.averaged_alignment.copy()
    consensus_estimates = (
        res.consensus_alignment.copy() if res.consensus_alignment is not None else None
    )
    if boot is not None:
        bf = boot.to_frame()
        if not estimates.empty:
            lh_df = bf[bf["quantity"] == "llm_human"][
                ["estimate", "llm_coder", "low", "high"]
            ].rename(columns={"low": "llm_human_low", "high": "llm_human_high"})
            gap_df = bf[bf["quantity"] == "alignment_gap"][
                ["estimate", "llm_coder", "low", "high"]
            ].rename(columns={"low": "gap_low", "high": "gap_high"})
            estimates = estimates.merge(lh_df, on=["estimate", "llm_coder"], how="left")
            if not gap_df.empty:
                estimates = estimates.merge(gap_df, on=["estimate", "llm_coder"], how="left")
        if consensus_estimates is not None and not consensus_estimates.empty:
            cons_df = bf[bf["quantity"] == "consensus"][
                ["estimate", "llm_coder", "low", "high", "n_failed"]
            ]
            consensus_estimates = consensus_estimates.merge(
                cons_df, on=["estimate", "llm_coder"], how="left"
            )

    if estimates.empty and consensus_estimates is not None:
        estimates = consensus_estimates

    interval: dict[str, Any] | None = None
    if boot is not None and first_llm is not None:
        lh_iv = boot.llm_human.get(("as_missing", first_llm))
        gap_iv = boot.alignment_gap.get(("as_missing", first_llm))
        hh_iv = boot.human_pairwise.get("as_missing")
        cons_iv = boot.consensus.get(("as_missing", first_llm))
        primary_iv = lh_iv if lh_iv is not None else cons_iv
        interval = {
            "low": None if primary_iv is None else _finite(primary_iv.low),
            "high": None if primary_iv is None else _finite(primary_iv.high),
            "scheme": boot.scheme,
            "method": boot.method,
            "method_used": None if primary_iv is None else primary_iv.method_used,
            "n_resamples": boot.n_resamples,
            "confidence": boot.confidence,
            "llm_human": _interval_payload(lh_iv),
            "alignment_gap": _interval_payload(gap_iv),
            "human_pairwise": _interval_payload(hh_iv),
            "consensus": _interval_payload(cons_iv),
        }

    per_unit = (
        _ranked_units(res.human_alpha["as_missing"].per_unit)
        if res.human_alpha is not None
        else res.llm_human_pairs
    )
    coverage = _alignment_coverage(ratings, study, res)

    confusion: list[dict[str, Any]] = [
        {
            "title": f"{llm} vs human panel",
            "rows": [str(r) for r in frame.index],
            "cols": [str(c) for c in frame.columns],
            "matrix": frame.to_numpy().tolist(),
        }
        for llm, frame in res.confusion.items()
    ]
    if res.consensus_confusion:
        for llm, frame in res.consensus_confusion.items():
            confusion.append(
                {
                    "title": f"{llm} vs consensus ({res.consensus_coder})",
                    "rows": [str(r) for r in frame.index],
                    "cols": [str(c) for c in frame.columns],
                    "matrix": frame.to_numpy().tolist(),
                }
            )

    report = {
        "generated_by": f"reliability-lab {__version__} (Hugging Face static Space, Pyodide)",
        "alignment": res.to_dict(),
        "bootstrap": None if boot is None else boot.to_dict(),
    }
    markdown = [res.to_markdown()]
    if boot is not None:
        markdown.append(boot.to_markdown())

    warned = list(res.warnings) + (list(boot.warnings) if boot is not None else [])
    notes = list(res.notes) + (list(boot.notes) if boot is not None else [])
    primary_alpha = alpha_llm_human if alpha_llm_human is not None else alpha_consensus

    return {
        "mode": "alignment",
        "version": __version__,
        "summary": {
            "alpha": primary_alpha,
            "alpha_llm_human": alpha_llm_human,
            "alignment_gap": alignment_gap,
            "alpha_human_human": alpha_human_human,
            "alpha_consensus": alpha_consensus,
            "human_panel_alpha": None
            if res.human_alpha is None
            else _finite(res.human_alpha.alpha),
            "llm_panel_alpha": None if res.llm_alpha is None else _finite(res.llm_alpha.alpha),
            "mean_shift": mean_shift,
            "measurement": res.measurement,
            "design": res.design,
            "n_units": ratings.n_units,
            "n_humans": len(res.human_coders),
            "n_llms": len(res.llm_coders),
            "has_consensus": res.consensus_coder is not None,
            "consensus_coder": res.consensus_coder,
            "primary_llm": first_llm,
            "interval": interval,
        },
        "warnings": [{"category": w.category, "message": w.message} for w in warned],
        "notes": notes,
        "estimates": _frame(estimates),
        "consensus_estimates": (
            None if consensus_estimates is None else _frame(consensus_estimates)
        ),
        "per_unit": _frame(per_unit),
        "coverage": _frame(coverage),
        "influence": _frame(res.llm_human_pairs),
        "human_pairs": _frame(res.human_pairs) if not res.human_pairs.empty else None,
        "confusion": confusion,
        "report_json": json.dumps(report, indent=2, allow_nan=False),
        "report_md": "\n\n".join(markdown),
    }


def _run_alpha(
    *,
    ratings: RatingFrame,
    design: str,
    measurement: str,
    values: list[Any],
    declared: dict[str, Any],
    scheme: str,
    method: str,
    on_undefined: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    coders = CoderSpec(by="model_id") if design == "inter_model" else CoderSpec(by="rater_id")
    study = ReliabilityStudy(
        ratings,
        measurement=measurement,
        values=values,
        coders=coders,
        design=design,
        **declared,
    )
    result = study.alpha()
    boot = (
        None
        if scheme == "none"
        else result.bootstrap(
            scheme=scheme,  # type: ignore[arg-type]
            n_resamples=n_resamples,
            method=method,  # type: ignore[arg-type]
            on_undefined=on_undefined,  # type: ignore[arg-type]
            random_state=seed,
        )
    )
    jack = result.coder_jackknife() if result.coverage.n_coders >= 3 else None

    est = result["as_missing"]
    cov = result.coverage
    estimates = result.summary_frame(boot).drop(
        columns=["n_imputed", "n_unanchored"], errors="ignore"
    )
    per_unit = _ranked_units(est.per_unit)
    influence = (
        jack.influence[jack.influence["estimate"] == "as_missing"].drop(columns="estimate")
        if jack is not None
        else None
    )
    interval = None
    if boot is not None:
        i = boot["as_missing"]
        interval = {
            "low": _finite(i.low),
            "high": _finite(i.high),
            "scheme": boot.scheme,
            "method": boot.method,
            "method_used": i.method_used,
            "fallback_reason": i.fallback_reason,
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
    notes = list(result.notes) + (list(boot.notes) if boot is not None else [])

    return {
        "mode": "alpha",
        "version": __version__,
        "summary": {
            "alpha": _finite(est.alpha),
            "measurement": result.measurement,
            "design": result.design,
            "n_units": cov.n_units,
            "n_coders": cov.n_coders,
            "n_ratings": cov.n_ratings,
            "coding_density": cov.coding_density,
            "observed_agreement": _finite(est.observed_agreement),
            "undefined_reason": est.undefined_reason,
            "interval": interval,
        },
        "warnings": [{"category": w.category, "message": w.message} for w in warned],
        "notes": notes,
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
