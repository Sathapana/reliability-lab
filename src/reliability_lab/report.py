"""Typed results: alpha estimates, intervals, comparisons and their serialisation.

Every result converts to a versioned, JSON-safe dict with its provenance
(``to_dict`` / ``to_json``) and to tidy pandas tables (``tables`` /
``to_parquet``).
"""

from __future__ import annotations

import dataclasses
import html
import math
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab._display import (
    dataframe_to_html,
    fmt_badge_float,
    html_kv_strip,
    html_result_card,
    html_section,
    interval_bounds,
    merge_bootstrap_summary,
    short_repr,
    svg_interval_bar,
)
from reliability_lab._io import (
    SCHEMA_VERSION,
    _fmt,
    _fmt_any,
    _header,
    _jsonable,
    _render_result_markdown,
    _write_json,
    _write_parquet,
)
from reliability_lab._sample import StudySample
from reliability_lab.exceptions import (
    BootstrapWarning,
    CategorySkewWarning,
    CoderDependenceWarning,
    DesignError,
    DomainSizeWarning,
    ReliabilityLabError,
    ReliabilityWarning,
    TraceWarning,
)

WARNING_CATEGORIES: dict[str, type[ReliabilityWarning]] = {
    cls.__name__: cls
    for cls in (
        BootstrapWarning,
        CategorySkewWarning,
        CoderDependenceWarning,
        DomainSizeWarning,
        TraceWarning,
        ReliabilityWarning,
    )
}

Scheme = Literal["units", "kalpha", "coders", "two_way"]
Level = Literal["unit", "group"]
Method = Literal["percentile", "bca"]
OnUndefined = Literal["nan", "percentile"]
Test = Literal["non_inferiority", "equivalence"]
AdjustMethod = Literal["none", "holm", "fdr_bh"]


@dataclass(frozen=True)
class RecordedWarning:
    """A warning raised while building a result, kept with the result."""

    category: str
    message: str


def emit(category: type[ReliabilityWarning], message: str, stacklevel: int) -> RecordedWarning:
    """Raise a warning now and return a record of it for the result.

    ``stacklevel`` counts from the caller of ``emit``, as in ``warnings.warn``.
    """
    warnings.warn(message, category, stacklevel=stacklevel + 1)
    return RecordedWarning(category.__name__, message)


@dataclass(frozen=True, eq=False)
class Provenance:
    """Where a result came from: software, data, declarations, split and known gaps.

    ``ratings_fingerprint`` is the sha256 of the validated ratings
    (:meth:`RatingFrame.fingerprint`). ``split`` describes the partition when the
    study came from a split. ``trace`` holds the trace sidecar's fields,
    fingerprint and the rows of the conditions in use. ``gaps`` lists what the data
    cannot vouch for, such as a missing status column, model family or trace field.
    """

    versions: Mapping[str, str]
    platform: str
    created_at: str
    ratings_fingerprint: str
    n_rows: int
    declarations: Mapping[str, Any]
    split: Mapping[str, Any] | None
    gaps: tuple[str, ...]
    trace: Mapping[str, Any] | None = None
    units: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                "versions": dict(self.versions),
                "platform": self.platform,
                "created_at": self.created_at,
                "ratings_fingerprint": self.ratings_fingerprint,
                "n_rows": self.n_rows,
                "declarations": dict(self.declarations),
                "split": None if self.split is None else dict(self.split),
                "trace": None if self.trace is None else dict(self.trace),
                "units": None if self.units is None else dict(self.units),
                "gaps": list(self.gaps),
            }
        )


@dataclass(frozen=True, eq=False)
class Diagnostic:
    """Design-specific evidence beside alpha, such as run unanimity or order flips.

    ``values`` holds the headline numbers, ``table`` the detail (one row per coder
    pair, unit or condition) and ``notes`` how to read them.
    """

    name: str
    values: Mapping[str, Any]
    table: pd.DataFrame | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                "name": self.name,
                "values": dict(self.values),
                "table": None if self.table is None else self.table.to_dict(orient="records"),
                "notes": list(self.notes),
            }
        )


@dataclass(frozen=True, eq=False)
class AlphaEstimate:
    """Alpha under one missing-data policy, with its white-box decomposition.

    ``per_unit`` has one row per unit: ``pairable_values`` (m_u),
    ``disagreement`` (mean squared distance over the unit's ordered pairs of
    values, NaN when the unit is unpairable) and ``d_o_contribution`` (the unit's
    share of D_o; the column sums to ``d_o``).
    """

    name: str
    policy: str
    alpha: float
    d_o: float
    d_e: float
    observed_agreement: float
    n_pairable_values: int
    n_pairable_units: int
    n_unpairable_units: int
    coincidence: pd.DataFrame = field(repr=False)
    expected: pd.DataFrame = field(repr=False)
    category_distribution: pd.Series[float] = field(repr=False)
    per_unit: pd.DataFrame = field(repr=False)
    undefined_reason: str | None = None
    n_imputed: int = 0
    n_unanchored: int = 0

    @property
    def defined(self) -> bool:
        return self.undefined_reason is None

    def summary_row(self) -> dict[str, Any]:
        return {
            "estimate": self.name,
            "policy": self.policy,
            "alpha": self.alpha,
            "d_o": self.d_o,
            "d_e": self.d_e,
            "observed_agreement": self.observed_agreement,
            "n_pairable_values": self.n_pairable_values,
            "n_pairable_units": self.n_pairable_units,
            "n_unpairable_units": self.n_unpairable_units,
            "n_imputed": self.n_imputed,
            "n_unanchored": self.n_unanchored,
            "undefined_reason": self.undefined_reason,
        }

    def to_dict(self) -> dict[str, Any]:
        out = self.summary_row()
        out["coincidence"] = _matrix_dict(self.coincidence)
        out["expected"] = _matrix_dict(self.expected)
        out["category_distribution"] = [
            {"value": k, "share": v} for k, v in self.category_distribution.items()
        ]
        out["per_unit"] = self.per_unit.to_dict(orient="records")
        return _jsonable(out)  # type: ignore[no-any-return]


@dataclass(frozen=True, eq=False)
class Coverage:
    """How completely the coders rated the units, and how attempts ended.

    ``per_coder`` has one row per coder: counts per status, ``coverage`` (share of
    units with an observed value), ``abstention_rate`` and ``error_rate`` (parse and
    provider errors, as a share of the coder's attempts).
    """

    n_units: int
    n_ratings: int
    n_coders: int
    n_observed: int
    coding_density: float
    status_counts: Mapping[str, int]
    per_coder: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                "n_units": self.n_units,
                "n_ratings": self.n_ratings,
                "n_coders": self.n_coders,
                "n_observed": self.n_observed,
                "coding_density": self.coding_density,
                "status_counts": dict(self.status_counts),
                "per_coder": self.per_coder.reset_index().to_dict(orient="records"),
            }
        )


@dataclass(frozen=True, eq=False)
class AlphaResult:
    """Alpha for one declared study, under every declared missing-data policy.

    ``estimates`` maps an estimate name to an :class:`AlphaEstimate`. The names are
    ``as_missing`` (always present, the classic treatment), ``as_category``, and
    ``sensitivity_pessimistic`` / ``sensitivity_optimistic``.
    """

    design: str
    measurement: str
    values: tuple[Any, ...]
    coders: tuple[str, ...]
    missing_policies: tuple[str, ...]
    abstain_as: Any
    inapplicable_as: Any
    estimates: Mapping[str, AlphaEstimate]
    coverage: Coverage
    warnings: tuple[RecordedWarning, ...]
    notes: tuple[str, ...]
    provenance: Provenance | None = None
    diagnostics: Mapping[str, Diagnostic] = field(default_factory=dict)
    trace_findings: tuple[str, ...] = ()
    telemetry: pd.DataFrame | None = None
    _sample: StudySample | None = field(default=None, repr=False)

    @property
    def alpha(self) -> float:
        """Alpha with failed attempts treated as missing (the reference policy)."""
        return self.estimates["as_missing"].alpha

    def __getitem__(self, name: str) -> AlphaEstimate:
        return self.estimates[name]

    def bootstrap(
        self,
        *,
        scheme: Scheme,
        n_resamples: int = 2000,
        confidence: float = 0.95,
        level: Level | None = None,
        strata: bool = False,
        method: Method = "percentile",
        alpha_min: float | None = None,
        random_state: int | np.random.Generator | None = None,
        on_undefined: OnUndefined = "nan",
    ) -> BootstrapResult:
        """Confidence intervals for every estimate, by a named resampling scheme.

        ``scheme`` is required, so no interval is reported without its method:

        - ``"units"`` resamples whole units, or whole groups (``level="group"``, the
          default when groups are declared), optionally within declared strata.
          D_e is recomputed in every replicate.
        - ``"kalpha"`` follows Krippendorff's KALPHA algorithm: it resamples pairs
          of values and holds D_e at its observed value.
        - ``"coders"`` resamples the coders with the units fixed: the interval
          speaks for new coders from the same pool, on these units.
        - ``"two_way"`` resamples units (or groups) and coders independently: the
          interval speaks for new coders on new units.

        The units scheme holds the coders fixed, so its interval speaks only for
        these coders. Coder resampling needs at least 3 coders, and copies of a
        coder drawn twice are never paired with each other.

        ``method="bca"`` (units scheme only) gave the most accurate coverage in the
        simulations of ``docs/guidance/bootstrap-coverage.md``. On small samples
        dominated by one category it can fail to produce an interval; that is
        warned about, the interval's ``undefined_reason`` names the cause, and
        ``method="percentile"`` then still gives one. ``on_undefined="percentile"``
        reports the percentile interval over the same resamples in place of an
        undefined BCa interval; the interval records ``method_used="percentile"``
        and the BCa failure, and a warning says so. The default, ``"nan"``, leaves
        no interval. ``alpha_min`` adds the share of replicates below that minimum.
        All estimates use the same resamples, so their intervals are paired.
        """
        from reliability_lab.inference import bootstrap

        if self._sample is None:
            raise ReliabilityLabError(
                "this result has no data attached; bootstrap a result returned by "
                "ReliabilityStudy.alpha()"
            )
        return bootstrap(
            self,
            self._sample,
            scheme=scheme,
            n_resamples=n_resamples,
            confidence=confidence,
            level=level,
            strata=strata,
            method=method,
            alpha_min=alpha_min,
            random_state=random_state,
            on_undefined=on_undefined,
        )

    def coder_jackknife(self, *, confidence: float = 0.95) -> JackknifeResult:
        """Alpha without each coder in turn: a standard error, a t interval, and influence.

        The jackknife measures how much alpha depends on which coders were sampled,
        with the units held fixed. Its ``influence`` table shows, for each coder,
        alpha without that coder and how much the coder moves alpha, a quick way to
        find a coder who disagrees with the rest. Needs at least 3 coders.
        """
        from reliability_lab.inference import coder_jackknife

        if self._sample is None:
            raise ReliabilityLabError(
                "this result has no data attached; use a result returned by "
                "ReliabilityStudy.alpha()"
            )
        return coder_jackknife(self, self._sample, confidence=confidence)

    def to_frame(self) -> pd.DataFrame:
        """One row per estimate."""
        return pd.DataFrame([e.summary_row() for e in self.estimates.values()])

    def summary_frame(self, bootstrap: BootstrapResult | None = None) -> pd.DataFrame:
        """One row per estimate, optionally merged with bootstrap confidence intervals."""
        base = self.to_frame()
        if bootstrap is None:
            return base
        if not isinstance(bootstrap, BootstrapResult):
            raise TypeError(f"bootstrap must be a BootstrapResult or None; got {type(bootstrap)!r}")
        return merge_bootstrap_summary(base, bootstrap.to_frame())

    def __repr__(self) -> str:
        return short_repr(
            "AlphaResult",
            [
                ("design", self.design),
                ("measurement", self.measurement),
                ("alpha", self.alpha),
                ("units", self.coverage.n_units),
                ("coders", self.coverage.n_coders),
            ],
        )

    def _repr_html_(self) -> str:
        df = self.to_frame()
        cols = [
            c
            for c in (
                "estimate",
                "alpha",
                "d_o",
                "d_e",
                "observed_agreement",
                "n_pairable_values",
                "n_pairable_units",
            )
            if c in df.columns
        ]
        if any(not e.defined for e in self.estimates.values()) and "undefined_reason" in df.columns:
            cols.append("undefined_reason")
        extra_parts: list[str] = []
        if self.diagnostics:
            diag_items = [
                (
                    d.name,
                    ", ".join(f"{k}={_fmt_any(v)}" for k, v in d.values.items()),
                )
                for d in self.diagnostics.values()
            ]
            extra_parts.append(html_kv_strip("Diagnostics", diag_items))
        if self.trace_findings:
            items = "".join(f"<li>{html.escape(f, quote=True)}</li>" for f in self.trace_findings)
            extra_parts.append(html_section("Trace findings", f"<ul>{items}</ul>"))
        return html_result_card(
            title="Krippendorff's Alpha",
            subtitle=f"design: {self.design} · measurement: {self.measurement}",
            badges=[
                ("alpha", fmt_badge_float(self.alpha)),
                ("units", str(self.coverage.n_units)),
                ("coders", str(self.coverage.n_coders)),
                ("density", f"{self.coverage.coding_density:.1%}"),
            ],
            table_html=dataframe_to_html(df[cols]),
            extra_html="".join(extra_parts),
            warnings=self.warnings,
            notes=self.notes,
        )

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tidy tables: ``estimates``, ``per_unit``, ``coincidence`` (long), ``coverage``,
        and ``diagnostic_<name>`` for each diagnostic with a table."""
        per_unit = pd.concat(
            [e.per_unit.assign(estimate=name) for name, e in self.estimates.items()],
            ignore_index=True,
        )
        coincidence = pd.concat(
            [
                pd.DataFrame(
                    {
                        "estimate": name,
                        "value_a": np.repeat(e.coincidence.index.to_numpy(), len(e.coincidence)),
                        "value_b": np.tile(e.coincidence.columns.to_numpy(), len(e.coincidence)),
                        "coincidence": e.coincidence.to_numpy().ravel(),
                        "expected": e.expected.to_numpy().ravel(),
                    }
                )
                for name, e in self.estimates.items()
            ],
            ignore_index=True,
        )
        tables = {
            "estimates": self.to_frame(),
            "per_unit": per_unit[["estimate", *self.estimates["as_missing"].per_unit.columns]],
            "coincidence": coincidence,
            "coverage": self.coverage.per_coder.reset_index(),
        }
        for name, diagnostic in self.diagnostics.items():
            if diagnostic.table is not None:
                tables[f"diagnostic_{name}"] = diagnostic.table
        if self.telemetry is not None:
            tables["telemetry"] = self.telemetry.copy()
        return tables

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        """Strict JSON of :meth:`to_dict`, written as UTF-8 when ``path`` is given."""
        return _write_json(self.to_dict(), path)

    def to_parquet(self, directory: str | os.PathLike[str]) -> Path:
        """Write each of :meth:`tables` as Parquet, plus ``result.json`` (needs pyarrow)."""
        return _write_parquet(self.tables(), self.to_dict(), directory)

    def to_markdown(self, path: str | os.PathLike[str] | None = None) -> str:
        """Render a GitHub-Flavored Markdown summary of this alpha result."""
        return _render_result_markdown(
            f"Krippendorff's Alpha ({self.design})",
            {
                "design": self.design,
                "measurement": self.measurement,
                "coders": self.coverage.n_coders,
                "units": self.coverage.n_units,
            },
            self.to_frame(),
            warnings=self.warnings,
            notes=self.notes,
            path=path,
        )

    def plot_coincidence(
        self,
        estimate: str = "as_missing",
        *,
        view: Literal["side_by_side", "residual"] = "side_by_side",
        mode: Literal["light", "dark"] = "light",
        path: str | os.PathLike[str] | None = None,
        ax: Any = None,
    ) -> Any:
        """Render observed vs expected coincidence heatmaps (requires ``plot`` extra)."""
        from reliability_lab.plots import plot_coincidence

        return plot_coincidence(self[estimate], view=view, mode=mode, path=path, ax=ax)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                **_header("alpha-result"),
                "provenance": None if self.provenance is None else self.provenance.to_dict(),
                "design": self.design,
                "measurement": self.measurement,
                "values": list(self.values),
                "coders": list(self.coders),
                "missing_policies": list(self.missing_policies),
                "abstain_as": self.abstain_as,
                "inapplicable_as": self.inapplicable_as,
                "estimates": {k: e.to_dict() for k, e in self.estimates.items()},
                "coverage": self.coverage.to_dict(),
                "diagnostics": {k: d.to_dict() for k, d in self.diagnostics.items()},
                "trace_findings": list(self.trace_findings),
                "telemetry": None
                if self.telemetry is None
                else self.telemetry.to_dict(orient="records"),
                "warnings": _warning_dicts(self.warnings),
                "notes": list(self.notes),
            }
        )

    def summary(self) -> str:
        cov = self.coverage
        status = ", ".join(f"{k} {v}" for k, v in cov.status_counts.items() if v)
        lines = [
            f"Krippendorff's alpha | design: {self.design} | measurement: {self.measurement}",
            f"values: {', '.join(map(str, self.values))} | coders by: {', '.join(self.coders)}",
            f"units {cov.n_units} | ratings {cov.n_ratings} | coders {cov.n_coders} | "
            f"coding density {cov.coding_density:.3f}",
            f"status: {status}",
            "",
        ]
        # D_o and D_e are not bounded by 1 (an interval or ordinal metric can make them
        # five digits or more), so size their columns to keep at least two spaces between.
        ests = list(self.estimates.values())
        w = max(9, *(len(_fmt(v)) + 2 for e in ests for v in (e.d_o, e.d_e)))
        lines.append(
            f"{'estimate':<26}{'alpha':>8}{'D_o':>{w}}{'D_e':>{w}}{'agreement':>11}{'pairable':>10}"
        )
        for e in ests:
            lines.append(
                f"{e.name:<26}{_fmt(e.alpha):>8}{_fmt(e.d_o):>{w}}{_fmt(e.d_e):>{w}}"
                f"{_fmt(e.observed_agreement):>11}{e.n_pairable_values:>10}"
            )
        primary = self.estimates["as_missing"]
        if primary.n_unpairable_units:
            lines.append(
                f"\n{primary.n_unpairable_units} of {cov.n_units} units have fewer than two "
                "pairable values (as_missing) and contribute nothing."
            )
        for e in self.estimates.values():
            if e.undefined_reason:
                lines.append(f"{e.name} is undefined: {e.undefined_reason}.")
            if e.n_unanchored:
                lines.append(
                    f"{e.name}: {e.n_unanchored} failed attempts sit in units with no other "
                    "value and stay missing."
                )
        if self.diagnostics:
            lines.append("\nDiagnostics")
            for d in self.diagnostics.values():
                shown = ", ".join(f"{k} {_fmt_any(v)}" for k, v in d.values.items())
                lines.append(f"  {d.name}: {shown}")
        if self.telemetry is not None and not self.telemetry.empty:
            lines.append("\nTelemetry")
            for row in self.telemetry.to_dict(orient="records"):
                details = ", ".join(f"{k} {_fmt_any(v)}" for k, v in row.items() if k != "coder")
                lines.append(f"  {row['coder']}: {details}")
        if self.trace_findings:
            lines.append("\nTrace findings")
            lines.extend(f"  - {f}" for f in self.trace_findings)
        _append_warnings_and_notes(lines, self.warnings, self.notes)
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class Interval:
    """A bootstrap interval for one estimate, or for a difference of estimates.

    ``n_failed`` counts replicates where alpha was undefined; the interval uses the
    others. ``p_below_min`` is the share of defined replicates below ``alpha_min``,
    when one was given. ``distribution`` holds every replicate (NaN for failures).
    ``method_used`` is how the interval was formed: ``"percentile"``, ``"bca"`` or
    ``"t"`` (the coder jackknife). ``fallback_reason`` is set when a BCa interval
    was undefined and ``on_undefined="percentile"`` reported the percentile interval
    instead; it gives the BCa failure.
    """

    estimate: str
    point: float
    low: float
    high: float
    n_resamples: int
    n_failed: int
    p_below_min: float | None = None
    undefined_reason: str | None = None
    distribution: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0), repr=False)
    method_used: str | None = None
    fallback_reason: str | None = None

    @property
    def defined(self) -> bool:
        return self.undefined_reason is None

    def summary_row(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "point": self.point,
            "low": self.low,
            "high": self.high,
            "n_resamples": self.n_resamples,
            "n_failed": self.n_failed,
            "p_below_min": self.p_below_min,
            "undefined_reason": self.undefined_reason,
            "method_used": self.method_used,
            "fallback_reason": self.fallback_reason,
        }

    def to_dict(self, include_distribution: bool = False) -> dict[str, Any]:
        out = self.summary_row()
        if include_distribution:
            out["distribution"] = self.distribution.tolist()
        return _jsonable(out)  # type: ignore[no-any-return]


@dataclass(frozen=True, eq=False)
class BootstrapResult:
    """Bootstrap intervals for every estimate of one study.

    ``level`` is None for the KALPHA scheme, which resamples pairs of values rather
    than units. ``seed`` reproduces the resamples when passed back as
    ``random_state``. ``experimental`` marks a method not yet validated by the
    coverage simulations; no current method is.
    """

    scheme: str
    level: str | None
    strata: bool
    method: str
    confidence: float
    n_resamples: int
    seed: int
    alpha_min: float | None
    n_clusters: int | None
    design: str
    measurement: str
    intervals: Mapping[str, Interval]
    warnings: tuple[RecordedWarning, ...]
    notes: tuple[str, ...]
    provenance: Provenance | None = None
    n_coders: int | None = None
    family_intervals: Mapping[str, Interval] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Interval:
        return self.intervals[name]

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tidy tables: ``intervals`` and ``replicates`` (estimate, replicate, alpha)."""
        out: dict[str, pd.DataFrame] = {
            "intervals": self.to_frame(),
            "replicates": _replicates({n: {"alpha": i} for n, i in self.intervals.items()}),
        }
        if self.family_intervals:
            out["family_intervals"] = pd.DataFrame(
                [i.summary_row() for i in self.family_intervals.values()]
            )
        return out

    def to_json(
        self, path: str | os.PathLike[str] | None = None, *, include_distribution: bool = False
    ) -> str:
        """Strict JSON of :meth:`to_dict`, written as UTF-8 when ``path`` is given."""
        return _write_json(self.to_dict(include_distribution), path)

    def to_parquet(self, directory: str | os.PathLike[str]) -> Path:
        """Write each of :meth:`tables` as Parquet, plus ``result.json`` (needs pyarrow)."""
        return _write_parquet(self.tables(), self.to_dict(), directory)

    def to_markdown(self, path: str | os.PathLike[str] | None = None) -> str:
        """Render a GitHub-Flavored Markdown summary of these bootstrap intervals."""
        return _render_result_markdown(
            f"Bootstrap Intervals ({self.scheme})",
            {
                "design": self.design,
                "measurement": self.measurement,
                "scheme": self.scheme,
                "method": self.method,
                "confidence": f"{self.confidence:.0%}",
                "n_resamples": self.n_resamples,
            },
            self.to_frame(),
            warnings=self.warnings,
            notes=self.notes,
            path=path,
        )

    def plot_forest(
        self,
        *,
        mode: Literal["light", "dark"] = "light",
        path: str | os.PathLike[str] | None = None,
        ax: Any = None,
    ) -> Any:
        """Render a policy interval forest plot (requires ``plot`` extra)."""
        from reliability_lab.plots import plot_policy_forest

        return plot_policy_forest(self, mode=mode, path=path, ax=ax)

    def describe(self) -> str:
        """One line naming the scheme, what it resamples, method and seed."""
        within = " within strata" if self.strata else ""
        if self.scheme == "kalpha":
            how = "scheme kalpha (pairs of values, D_e fixed)"
        elif self.scheme == "coders":
            how = f"scheme coders (resampling {self.n_coders} coders; units fixed)"
        elif self.scheme == "two_way":
            how = (
                f"scheme two_way (resampling {self.n_clusters} {self.level}s{within} "
                f"and {self.n_coders} coders)"
            )
        else:
            how = f"scheme units (resampling {self.n_clusters} {self.level}s{within}; coders fixed)"
        return (
            f"{how} | method {self.method} | {self.confidence:.0%} | "
            f"{self.n_resamples} resamples | seed {self.seed}"
        )

    def to_frame(self) -> pd.DataFrame:
        """One row per estimate."""
        return pd.DataFrame([i.summary_row() for i in self.intervals.values()])

    def __repr__(self) -> str:
        parts: list[tuple[str, Any]] = [
            ("scheme", self.scheme),
            ("method", self.method),
            ("confidence", self.confidence),
            ("n_resamples", self.n_resamples),
        ]
        primary = self.intervals.get("as_missing") or next(iter(self.intervals.values()), None)
        if primary is not None:
            parts.extend(
                [
                    ("point", primary.point),
                    ("low", primary.low),
                    ("high", primary.high),
                ]
            )
        return short_repr("BootstrapResult", parts)

    def _repr_html_(self) -> str:
        df = self.to_frame()
        cols = [c for c in ("estimate", "point", "low", "high", "n_failed") if c in df.columns]
        if self.alpha_min is not None and "p_below_min" in df.columns:
            cols.append("p_below_min")
        if any(i.fallback_reason for i in self.intervals.values()) and "method_used" in df.columns:
            cols.append("method_used")

        ivs = list(self.intervals.values())
        refs = (self.alpha_min,) if self.alpha_min is not None else ()
        vmin, vmax = interval_bounds(
            [i.point for i in ivs],
            [i.low for i in ivs],
            [i.high for i in ivs],
            refs=refs,
            default=(-1.0, 1.0),
        )
        svg_bars = {
            idx: svg_interval_bar(
                iv.point, iv.low, iv.high, vmin=vmin, vmax=vmax, ref=self.alpha_min
            )
            for idx, iv in enumerate(ivs)
        }
        extra_html = ""
        if self.family_intervals:
            fam_ivs = list(self.family_intervals.values())
            fam_df = pd.DataFrame([i.summary_row() for i in fam_ivs])
            fam_cols = [
                c for c in ("estimate", "point", "low", "high", "n_failed") if c in fam_df.columns
            ]
            f_vmin, f_vmax = interval_bounds(
                [i.point for i in fam_ivs],
                [i.low for i in fam_ivs],
                [i.high for i in fam_ivs],
                refs=(0.0,),
                default=(-1.0, 1.0),
            )
            fam_bars = {
                idx: svg_interval_bar(iv.point, iv.low, iv.high, vmin=f_vmin, vmax=f_vmax, ref=0.0)
                for idx, iv in enumerate(fam_ivs)
            }
            extra_html = html_section(
                "Family intervals",
                dataframe_to_html(fam_df[fam_cols], svg_bars=fam_bars),
            )

        return html_result_card(
            title="Bootstrap Intervals",
            subtitle=self.describe(),
            badges=[
                ("design", self.design),
                ("measurement", self.measurement),
                ("scheme", self.scheme),
                ("method", self.method),
                ("confidence", f"{self.confidence:.0%}"),
                ("resamples", str(self.n_resamples)),
            ],
            table_html=dataframe_to_html(df[cols], svg_bars=svg_bars),
            extra_html=extra_html,
            warnings=self.warnings,
            notes=self.notes,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "level": self.level,
            "strata": self.strata,
            "method": self.method,
            "confidence": self.confidence,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
            "alpha_min": self.alpha_min,
            "n_clusters": self.n_clusters,
            "n_coders": self.n_coders,
        }

    def to_dict(self, include_distribution: bool = False) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                **_header("bootstrap-result"),
                "provenance": None if self.provenance is None else self.provenance.to_dict(),
                "design": self.design,
                "measurement": self.measurement,
                **self.metadata(),
                "intervals": {
                    k: i.to_dict(include_distribution) for k, i in self.intervals.items()
                },
                "family_intervals": {
                    k: i.to_dict(include_distribution) for k, i in self.family_intervals.items()
                },
                "warnings": _warning_dicts(self.warnings),
                "notes": list(self.notes),
            }
        )

    def summary(self) -> str:
        with_min = self.alpha_min is not None
        bars = format_interval_bars(self.intervals, reference=self.alpha_min)
        lines = [
            f"Bootstrap intervals | design: {self.design} | measurement: {self.measurement}",
            self.describe(),
            "",
            f"{'estimate':<26}{'alpha':>8}{'low':>9}{'high':>9}{'failed':>8}"
            + (f"{'P(<min)':>9}" if with_min else "")
            + f"  {'interval':<26}",
        ]
        for i in self.intervals.values():
            p = i.p_below_min if i.p_below_min is not None else math.nan
            lines.append(
                f"{i.estimate:<26}{_fmt(i.point):>8}{_fmt(i.low):>9}{_fmt(i.high):>9}"
                f"{i.n_failed:>8}" + (f"{_fmt(p):>9}" if with_min else "") + f"  {bars[i.estimate]}"
            )
        if self.family_intervals:
            fam_bars = format_interval_bars(self.family_intervals, reference=0.0)
            lines.append("\nFamily intervals (paired with as_missing)")
            for i in self.family_intervals.values():
                lines.append(
                    f"  {i.estimate:<24}{_fmt(i.point):>8}{_fmt(i.low):>9}{_fmt(i.high):>9}"
                    f"{i.n_failed:>8}  {fam_bars[i.estimate]}"
                )
        lines.extend(_interval_footnotes(self.intervals.values()))
        lines.extend(_interval_footnotes(self.family_intervals.values()))
        _append_warnings_and_notes(lines, self.warnings, self.notes)
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class ComparisonResult:
    """A paired comparison of two configurations on the same units.

    ``differences`` holds intervals on alpha_b - alpha_a, computed from the same
    resampled units or groups in every replicate. ``arm_a`` and ``arm_b`` hold each
    configuration's own intervals from those same resamples, and ``result_a`` and
    ``result_b`` the arms' full alpha results. ``configuration_diff`` lists the trace
    fields whose values differ between the arms (None without a trace sidecar).

    With a declared ``test`` and ``margin``, ``verdicts`` holds the decision each
    difference interval supports (``non_inferior``, ``inferior``, ``equivalent``,
    ``not_equivalent`` or ``inconclusive``) and ``p_values`` the p-value that
    inverts the same interval; both are empty without a test.
    """

    claim: str
    a: Mapping[str, Any]
    b: Mapping[str, Any]
    design: str
    measurement: str
    result_a: AlphaResult
    result_b: AlphaResult
    arm_a: BootstrapResult
    arm_b: BootstrapResult
    differences: Mapping[str, Interval]
    warnings: tuple[RecordedWarning, ...]
    notes: tuple[str, ...]
    configuration_diff: Mapping[str, Mapping[str, list[Any]]] | None = None
    margin: float | None = None
    test: str | None = None
    verdicts: Mapping[str, str] = field(default_factory=dict)
    p_values: Mapping[str, float] = field(default_factory=dict)
    p_adjust: AdjustMethod = "none"
    adjusted_p_values: Mapping[str, float] = field(default_factory=dict)
    _bca_jackknife: Mapping[str, npt.NDArray[np.float64]] = field(default_factory=dict, repr=False)
    _bca_theta: Mapping[str, float] = field(default_factory=dict, repr=False)
    _base_notes: tuple[str, ...] | None = field(default=None, repr=False)
    _test_notes: tuple[str, ...] = field(default=(), repr=False)

    def __getitem__(self, name: str) -> Interval:
        return self.differences[name]

    def at_margin(
        self,
        margin: float,
        *,
        test: Test | None = None,
        adjust: AdjustMethod | None = None,
    ) -> ComparisonResult:
        """Re-evaluate verdicts and p-values at a new margin without re-bootstrapping.

        Uses the already-computed paired bootstrap difference distributions (and stored
        paired BCa jackknife values when ``method="bca"``), producing identical verdicts
        and p-values to a fresh :meth:`ReliabilityStudy.compare` call with the same seed.
        """
        from reliability_lab.inference import evaluate_comparison_test

        if (
            isinstance(margin, bool)
            or not isinstance(margin, int | float | np.floating | np.integer)
            or not math.isfinite(margin)
            or margin <= 0
        ):
            raise DesignError(f"margin must be a finite number above 0; got {margin!r}")
        resolved_test: str = (self.test or "non_inferiority") if test is None else test
        resolved_adjust: AdjustMethod = self.p_adjust if adjust is None else adjust
        verdicts, p_values, adjusted_p_values, test_notes = evaluate_comparison_test(
            self.differences,
            confidence=self.arm_a.confidence,
            margin=float(margin),
            test=resolved_test,
            adjust=resolved_adjust,
            bca_jackknife=self._bca_jackknife,
            bca_theta=self._bca_theta,
        )
        new_test_notes = tuple(test_notes)
        if self._base_notes is not None:
            known = set(self._base_notes) | set(self._test_notes)
            trailing_notes = tuple(n for n in self.notes if n not in known)
            combined_notes = self._base_notes + new_test_notes + trailing_notes
        else:
            prev_test = set(self._test_notes)
            combined_notes = tuple(n for n in self.notes if n not in prev_test) + new_test_notes
        return dataclasses.replace(
            self,
            margin=float(margin),
            test=resolved_test,
            verdicts=verdicts,
            p_values=p_values,
            p_adjust=resolved_adjust,
            adjusted_p_values=adjusted_p_values,
            notes=combined_notes,
            _test_notes=new_test_notes,
        )

    def __repr__(self) -> str:
        parts: list[tuple[str, Any]] = [
            ("design", self.design),
            ("measurement", self.measurement),
        ]
        primary_name = (
            "as_missing" if "as_missing" in self.differences else next(iter(self.differences), None)
        )
        if primary_name is not None:
            diff = self.differences[primary_name]
            parts.extend([("diff", diff.point), ("low", diff.low), ("high", diff.high)])
        if self.test is not None:
            parts.extend([("test", self.test), ("margin", self.margin)])
        if primary_name is not None and primary_name in self.verdicts:
            parts.append(("verdict", self.verdicts[primary_name]))
        if self.p_adjust != "none":
            parts.append(("adjust", self.p_adjust))
        return short_repr("ComparisonResult", parts)

    def _repr_html_(self) -> str:
        df = self.to_frame()
        cols = [
            c
            for c in ("estimate", "alpha_a", "alpha_b", "diff_point", "diff_low", "diff_high")
            if c in df.columns
        ]
        if self.test is not None:
            for c in ("verdict", "p_value", "p_value_adjusted"):
                if c in df.columns:
                    cols.append(c)

        diffs = list(self.differences.values())
        ref_line = (
            -self.margin if self.test == "non_inferiority" and self.margin is not None else 0.0
        )
        extra_refs: list[float] = [ref_line]
        if self.test == "equivalence" and self.margin is not None:
            extra_refs.extend([-self.margin, self.margin])
        vmin, vmax = interval_bounds(
            [d.point for d in diffs],
            [d.low for d in diffs],
            [d.high for d in diffs],
            refs=extra_refs,
            default=(-0.5, 0.5),
        )
        svg_bars = {
            idx: svg_interval_bar(d.point, d.low, d.high, vmin=vmin, vmax=vmax, ref=ref_line)
            for idx, d in enumerate(diffs)
        }

        badges: list[tuple[str, str]] = [
            ("design", self.design),
            ("measurement", self.measurement),
            ("method", self.arm_a.method),
            ("confidence", f"{self.arm_a.confidence:.0%}"),
        ]
        if self.test is not None:
            badges.append(("test", self.test))
            if self.margin is not None:
                badges.append(("margin", f"{self.margin:g}"))
        if self.p_adjust != "none":
            badges.append(("p_adjust", self.p_adjust))

        extra_html = ""
        if self.configuration_diff:
            cfg_items = [
                (k, f"{v.get('a')} -> {v.get('b')}") for k, v in self.configuration_diff.items()
            ]
            extra_html = html_kv_strip("Configuration diff", cfg_items)

        return html_result_card(
            title="Paired Comparison (b - a)",
            subtitle=f"a: {dict(self.a)} vs b: {dict(self.b)} · {self.arm_a.describe()}",
            badges=badges,
            table_html=dataframe_to_html(df[cols], svg_bars=svg_bars),
            extra_html=extra_html,
            warnings=self.warnings,
            notes=self.notes,
        )

    def to_frame(self) -> pd.DataFrame:
        """One row per estimate: each arm's alpha and the difference interval."""
        rows = []
        for name, diff in self.differences.items():
            row: dict[str, Any] = {
                "estimate": name,
                "alpha_a": self.arm_a[name].point,
                "alpha_b": self.arm_b[name].point,
            }
            row.update({f"diff_{k}": v for k, v in diff.summary_row().items() if k != "estimate"})
            row["verdict"] = self.verdicts.get(name)
            row["p_value"] = self.p_values.get(name)
            if self.p_adjust != "none":
                row["p_value_adjusted"] = self.adjusted_p_values.get(name)
            rows.append(row)
        return pd.DataFrame(rows)

    def telemetry_table(self) -> pd.DataFrame | None:
        """Arm-by-arm telemetry summary when either arm declares call telemetry."""
        parts = []
        for arm_name, res in (("a", self.result_a), ("b", self.result_b)):
            if res.telemetry is not None and not res.telemetry.empty:
                df = res.telemetry.copy()
                df.insert(0, "arm", arm_name)
                parts.append(df)
        return pd.concat(parts, ignore_index=True) if parts else None

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tidy tables: ``differences`` and ``replicates`` (alpha_a, alpha_b, difference)."""
        out: dict[str, pd.DataFrame] = {
            "differences": self.to_frame(),
            "replicates": _replicates(
                {
                    name: {
                        "alpha_a": self.arm_a[name],
                        "alpha_b": self.arm_b[name],
                        "difference": diff,
                    }
                    for name, diff in self.differences.items()
                }
            ),
        }
        telem = self.telemetry_table()
        if telem is not None:
            out["telemetry"] = telem
        return out

    def to_json(
        self, path: str | os.PathLike[str] | None = None, *, include_distribution: bool = False
    ) -> str:
        """Strict JSON of :meth:`to_dict`, written as UTF-8 when ``path`` is given."""
        return _write_json(self.to_dict(include_distribution), path)

    def to_parquet(self, directory: str | os.PathLike[str]) -> Path:
        """Write each of :meth:`tables` as Parquet, plus ``result.json`` (needs pyarrow)."""
        return _write_parquet(self.tables(), self.to_dict(), directory)

    def to_markdown(self, path: str | os.PathLike[str] | None = None) -> str:
        """Render a GitHub-Flavored Markdown summary of this paired comparison."""
        meta: dict[str, Any] = {
            "design": self.design,
            "measurement": self.measurement,
            "a": dict(self.a),
            "b": dict(self.b),
        }
        if self.test is not None:
            meta["test"] = self.test
            meta["margin"] = self.margin
        if self.p_adjust != "none":
            meta["p_adjust"] = self.p_adjust
        return _render_result_markdown(
            "Paired Comparison (b - a)",
            meta,
            self.to_frame(),
            warnings=self.warnings,
            notes=self.notes,
            path=path,
        )

    def plot_forest(
        self,
        *,
        mode: Literal["light", "dark"] = "light",
        path: str | os.PathLike[str] | None = None,
        ax: Any = None,
    ) -> Any:
        """Render a paired difference forest plot (requires ``plot`` extra)."""
        from reliability_lab.plots import plot_policy_forest

        return plot_policy_forest(self, mode=mode, path=path, ax=ax)

    @property
    def provenance(self) -> dict[str, Any]:
        """Comparison provenance: each arm's provenance plus test declarations."""
        out: dict[str, Any] = {
            arm: None if res.provenance is None else res.provenance.to_dict()
            for arm, res in (("a", self.result_a), ("b", self.result_b))
        }
        decls: dict[str, Any] = {"margin": self.margin, "test": self.test}
        if self.p_adjust != "none":
            decls["p_adjust"] = self.p_adjust
        out["declarations"] = decls
        return _jsonable(out)  # type: ignore[no-any-return]

    def to_dict(self, include_distribution: bool = False) -> dict[str, Any]:
        telem = self.telemetry_table()
        return _jsonable(  # type: ignore[no-any-return]
            {
                **_header("comparison-result"),
                "provenance": self.provenance,
                "claim": self.claim,
                "a": dict(self.a),
                "b": dict(self.b),
                "design": self.design,
                "measurement": self.measurement,
                **self.arm_a.metadata(),
                "test": self.test,
                "margin": self.margin,
                "verdicts": dict(self.verdicts),
                "p_values": dict(self.p_values),
                "p_adjust": self.p_adjust,
                "adjusted_p_values": dict(self.adjusted_p_values),
                "differences": {
                    k: i.to_dict(include_distribution) for k, i in self.differences.items()
                },
                "arm_a": self.arm_a.to_dict(include_distribution),
                "arm_b": self.arm_b.to_dict(include_distribution),
                "configuration_diff": None
                if self.configuration_diff is None
                else {k: dict(v) for k, v in self.configuration_diff.items()},
                "telemetry": None if telem is None else telem.to_dict(orient="records"),
                "warnings": _warning_dicts(self.warnings),
                "notes": list(self.notes),
            }
        )

    def summary(self) -> str:
        ref_line = (
            -self.margin if self.test == "non_inferiority" and self.margin is not None else 0.0
        )
        bars = format_interval_bars(self.differences, reference=ref_line)
        lines = [
            f"Paired comparison (claim: {self.claim}) | design: {self.design} | "
            f"measurement: {self.measurement}",
            f"a: {dict(self.a)} | b: {dict(self.b)} | difference = b - a",
            self.arm_a.describe(),
        ]
        if self.configuration_diff:
            changed = "; ".join(
                f"{k}: {v['a']} -> {v['b']}" for k, v in self.configuration_diff.items()
            )
            lines.append(f"configuration changes: {changed}")
        if self.test is not None:
            label = self.test.replace("_", "-")
            lines.append(f"test: {label} at margin {self.margin:g}")
        header = (
            f"{'estimate':<26}{'alpha_a':>9}{'alpha_b':>9}{'diff':>9}{'low':>9}{'high':>9}"
            f"{'failed':>8}"
        )
        if self.test is not None:
            header += f"  {'verdict':<15}{'p':>7}"
            if self.p_adjust != "none":
                header += f"{'p_adj':>8}"
        header += f"  {'interval':<26}"
        lines += ["", header]
        for name, d in self.differences.items():
            line = (
                f"{name:<26}{_fmt(self.arm_a[name].point):>9}{_fmt(self.arm_b[name].point):>9}"
                f"{_fmt(d.point):>9}{_fmt(d.low):>9}{_fmt(d.high):>9}{d.n_failed:>8}"
            )
            if self.test is not None:
                line += f"  {self.verdicts[name]:<15}{_fmt(self.p_values[name]):>7}"
                if self.p_adjust != "none":
                    line += f"{_fmt(self.adjusted_p_values.get(name, math.nan)):>8}"
            line += f"  {bars[name]}"
            lines.append(line)
        lines.extend(_interval_footnotes(self.differences.values()))
        telem = self.telemetry_table()
        if telem is not None and not telem.empty:
            lines.append("\nTelemetry")
            for row in telem.to_dict(orient="records"):
                details = ", ".join(
                    f"{k} {_fmt_any(v)}" for k, v in row.items() if k not in ("arm", "coder")
                )
                lines.append(f"  arm {row['arm']} | {row['coder']}: {details}")
        _append_warnings_and_notes(lines, self.warnings, self.notes)
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class JackknifeResult:
    """Leave-one-coder-out jackknife for every estimate of one study.

    Each interval's ``distribution`` holds alpha without each coder in turn, and
    ``standard_errors`` the jackknife standard errors. ``influence`` has one row per
    estimate and coder: ``alpha_without`` and ``influence`` (alpha minus alpha
    without the coder) plus the units the coder rated.
    """

    confidence: float
    n_coders: int
    design: str
    measurement: str
    intervals: Mapping[str, Interval]
    standard_errors: Mapping[str, float]
    influence: pd.DataFrame
    warnings: tuple[RecordedWarning, ...]
    notes: tuple[str, ...]
    provenance: Provenance | None = None

    def __getitem__(self, name: str) -> Interval:
        return self.intervals[name]

    def to_frame(self) -> pd.DataFrame:
        """One row per estimate, with its jackknife standard error."""
        rows = []
        for name, interval in self.intervals.items():
            row = interval.summary_row()
            row["standard_error"] = self.standard_errors[name]
            rows.append(row)
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        parts: list[tuple[str, Any]] = [
            ("design", self.design),
            ("measurement", self.measurement),
            ("coders", self.n_coders),
            ("confidence", self.confidence),
        ]
        primary_name = (
            "as_missing" if "as_missing" in self.intervals else next(iter(self.intervals), None)
        )
        if primary_name is not None:
            iv = self.intervals[primary_name]
            parts.extend(
                [
                    ("point", iv.point),
                    ("se", self.standard_errors.get(primary_name, math.nan)),
                ]
            )
        return short_repr("JackknifeResult", parts)

    def _repr_html_(self) -> str:
        df = self.to_frame()
        cols = [
            c for c in ("estimate", "point", "low", "high", "standard_error") if c in df.columns
        ]
        ivs = list(self.intervals.values())
        vmin, vmax = interval_bounds(
            [i.point for i in ivs],
            [i.low for i in ivs],
            [i.high for i in ivs],
            default=(-1.0, 1.0),
        )
        svg_bars = {
            idx: svg_interval_bar(iv.point, iv.low, iv.high, vmin=vmin, vmax=vmax)
            for idx, iv in enumerate(ivs)
        }
        extra_html = ""
        first = "as_missing" if "as_missing" in self.intervals else next(iter(self.intervals), None)
        if first is not None and not self.influence.empty:
            table = self.influence[self.influence["estimate"] == first]
            if not table.empty:
                ranked = table.reindex(table["influence"].abs().sort_values(ascending=False).index)
                inf_cols = [
                    c
                    for c in ("coder", "units_rated", "alpha_without", "influence")
                    if c in ranked.columns
                ]
                extra_html = html_section(
                    f"Coder influence ({first})",
                    dataframe_to_html(ranked[inf_cols], max_rows=10),
                )
        return html_result_card(
            title="Coder Jackknife",
            subtitle=(
                f"leave-one-coder-out ({self.n_coders} coders) · {self.confidence:.0%} t-interval"
            ),
            badges=[
                ("design", self.design),
                ("measurement", self.measurement),
                ("coders", str(self.n_coders)),
                ("confidence", f"{self.confidence:.0%}"),
            ],
            table_html=dataframe_to_html(df[cols], svg_bars=svg_bars),
            extra_html=extra_html,
            warnings=self.warnings,
            notes=self.notes,
        )

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tidy tables: ``intervals`` and ``influence``."""
        return {"intervals": self.to_frame(), "influence": self.influence}

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                **_header("jackknife-result"),
                "provenance": None if self.provenance is None else self.provenance.to_dict(),
                "design": self.design,
                "measurement": self.measurement,
                "confidence": self.confidence,
                "n_coders": self.n_coders,
                "intervals": {
                    k: {**i.to_dict(), "standard_error": self.standard_errors[k]}
                    for k, i in self.intervals.items()
                },
                "influence": self.influence.to_dict(orient="records"),
                "warnings": _warning_dicts(self.warnings),
                "notes": list(self.notes),
            }
        )

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        """Strict JSON of :meth:`to_dict`, written as UTF-8 when ``path`` is given."""
        return _write_json(self.to_dict(), path)

    def to_parquet(self, directory: str | os.PathLike[str]) -> Path:
        """Write each of :meth:`tables` as Parquet, plus ``result.json`` (needs pyarrow)."""
        return _write_parquet(self.tables(), self.to_dict(), directory)

    def to_markdown(self, path: str | os.PathLike[str] | None = None) -> str:
        """Render a GitHub-Flavored Markdown summary of the coder jackknife."""
        return _render_result_markdown(
            "Coder Jackknife",
            {
                "design": self.design,
                "measurement": self.measurement,
                "n_coders": self.n_coders,
                "confidence": f"{self.confidence:.0%}",
            },
            self.to_frame(),
            warnings=self.warnings,
            notes=self.notes,
            path=path,
        )

    def plot_influence(
        self,
        *,
        policy: str = "as_missing",
        mode: Literal["light", "dark"] = "light",
        path: str | os.PathLike[str] | None = None,
        ax: Any = None,
    ) -> Any:
        """Render a leave-one-coder-out influence chart (requires ``plot`` extra)."""
        from reliability_lab.plots import plot_coder_influence

        return plot_coder_influence(self, policy=policy, mode=mode, path=path, ax=ax)

    def summary(self) -> str:
        lines = [
            f"Coder jackknife | design: {self.design} | measurement: {self.measurement}",
            f"leave one of {self.n_coders} coders out | t interval | {self.confidence:.0%}",
            "",
            f"{'estimate':<26}{'alpha':>8}{'low':>9}{'high':>9}{'SE':>9}",
        ]
        for name, i in self.intervals.items():
            lines.append(
                f"{name:<26}{_fmt(i.point):>8}{_fmt(i.low):>9}{_fmt(i.high):>9}"
                f"{_fmt(self.standard_errors[name]):>9}"
            )
        lines.extend(_interval_footnotes(self.intervals.values()))
        first = next(iter(self.intervals), None)
        if first is not None:
            table = self.influence[self.influence["estimate"] == first]
            ranked = table.reindex(table["influence"].abs().sort_values(ascending=False).index)
            lines += ["", f"Influence on {first} (alpha minus alpha without the coder)"]
            for coder, influence, without in (
                ranked[["coder", "influence", "alpha_without"]].head(5).itertuples(index=False)
            ):
                lines.append(
                    f"  {coder!s:<24}{_fmt(float(influence)):>8}  without: {_fmt(float(without))}"
                )
        _append_warnings_and_notes(lines, self.warnings, self.notes)
        return "\n".join(lines)


def format_interval_bars(
    intervals: Mapping[str, Interval] | Sequence[Interval],
    *,
    width: int = 24,
    domain: tuple[float, float] | None = None,
    reference: float | None = None,
) -> dict[str, str]:
    """Render compact fixed-width text interval bars (e.g. ``|───●───|``) across estimates.

    ``width`` is the number of interior characters between the outer ``|`` borders.
    When ``domain`` is omitted, the shared horizontal range spans all finite ``low``,
    ``point``, ``high`` values (and ``reference`` when given), padded slightly when
    all points collapse to a single value.
    """
    if width < 4:
        raise ValueError(f"width must be at least 4, got {width}")
    items = list(intervals.values()) if isinstance(intervals, Mapping) else list(intervals)
    if domain is not None:
        lo_axis, hi_axis = float(domain[0]), float(domain[1])
    else:
        coords: list[float] = []
        for i in items:
            for v in (i.low, i.point, i.high):
                if math.isfinite(v):
                    coords.append(float(v))
        if reference is not None and math.isfinite(reference):
            coords.append(float(reference))
        if not coords:
            return {i.estimate: "|" + (" " * width) + "|" for i in items}
        lo_axis, hi_axis = min(coords), max(coords)
        if math.isclose(lo_axis, hi_axis, abs_tol=1e-12):
            lo_axis -= 0.05
            hi_axis += 0.05
        else:
            pad = 0.04 * (hi_axis - lo_axis)
            lo_axis -= pad
            hi_axis += pad

    span = hi_axis - lo_axis
    if span <= 0 or not math.isfinite(span):
        return {i.estimate: "|" + (" " * width) + "|" for i in items}

    def _pos(val: float) -> int:
        scaled = (val - lo_axis) / span
        clamped = min(1.0, max(0.0, scaled))
        return round(clamped * (width - 1))

    ref_idx: int | None = None
    if reference is not None and math.isfinite(reference) and lo_axis <= reference <= hi_axis:
        ref_idx = _pos(reference)

    out: dict[str, str] = {}
    for i in items:
        chars = [" "] * width
        if ref_idx is not None:
            chars[ref_idx] = ":"
        if math.isfinite(i.low) and math.isfinite(i.high):
            c_lo = _pos(min(i.low, i.high))
            c_hi = _pos(max(i.low, i.high))
            for idx in range(c_lo, c_hi + 1):
                chars[idx] = "─"
        if math.isfinite(i.point):
            chars[_pos(i.point)] = "●"
        out[i.estimate] = "|" + "".join(chars) + "|"
    return out


def _interval_footnotes(intervals: Iterable[Interval]) -> list[str]:
    return [
        f"{i.estimate}: no interval, {i.undefined_reason}." for i in intervals if i.undefined_reason
    ]


def _append_warnings_and_notes(
    lines: list[str], warns: tuple[RecordedWarning, ...], notes: tuple[str, ...]
) -> None:
    if warns:
        lines.append("\nWarnings")
        lines.extend(f"  - {w.category}: {w.message}" for w in warns)
    if notes:
        lines.append("\nNotes")
        lines.extend(f"  - {n}" for n in notes)


def _warning_dicts(warns: tuple[RecordedWarning, ...]) -> list[dict[str, str]]:
    return [{"category": w.category, "message": w.message} for w in warns]


def _replicates(columns: Mapping[str, Mapping[str, Interval]]) -> pd.DataFrame:
    """Long table of replicates: one row per estimate and replicate."""
    frames = []
    for name, intervals in columns.items():
        first = next(iter(intervals.values()))
        frame = pd.DataFrame({"estimate": name, "replicate": np.arange(len(first.distribution))})
        for column, interval in intervals.items():
            frame[column] = interval.distribution
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _matrix_dict(frame: pd.DataFrame) -> dict[str, Any]:
    return {"values": list(frame.index), "matrix": frame.to_numpy().tolist()}


__all__ = [
    "SCHEMA_VERSION",
    "WARNING_CATEGORIES",
    "AdjustMethod",
    "AlphaEstimate",
    "AlphaResult",
    "BootstrapResult",
    "ComparisonResult",
    "Coverage",
    "Diagnostic",
    "Interval",
    "JackknifeResult",
    "Level",
    "Method",
    "OnUndefined",
    "Provenance",
    "RecordedWarning",
    "Scheme",
    "Test",
    "emit",
    "format_interval_bars",
]
