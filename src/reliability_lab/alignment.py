"""Human-LLM alignment analysis and paired unit/cluster bootstrap inference.

Implements ``design="human_llm_alignment"``: human coders and LLM configurations
are never pooled into a single Krippendorff's alpha. Instead, the report separates:

1. Human inter-coder reliability (full human panel alpha and average pairwise alpha).
2. LLM inter-coder reliability (full LLM panel alpha when >= 2 LLM configurations exist).
3. Averaged LLM-human alignment: for each LLM configuration, the mean 2-coder alpha
   with each human coder, compared with humans' average pairwise alpha via
   ``alignment_gap = alpha_llm_human - alpha_human_human``, plus ``mean_shift`` on
   numeric ordered scales and a status-aware confusion table.
4. Consensus alignment (when a consensus reference rater is declared): for each LLM
   configuration, the 2-coder alpha against the consensus, ``mean_shift``, and a
   status-aware confusion table. Individual human coders are never compared against
   a consensus built from their own labels.
"""

from __future__ import annotations

import html
import itertools
import math
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

from reliability_lab._io import (
    _fmt,
    _fmt_any,
    _header,
    _jsonable,
    _render_result_markdown,
    _seed,
    _write_json,
    _write_parquet,
)
from reliability_lab._sample import StudySample
from reliability_lab.alpha import ERROR_CATEGORY, Distance, compute_alpha
from reliability_lab.data import Status, _plain
from reliability_lab.design import (
    CoderSpec,
    Design,
    alignment_coder_labels,
    resolve_alignment_llm_coders,
)
from reliability_lab.exceptions import (
    BootstrapWarning,
    DesignError,
    ReliabilityLabError,
    ReliabilityWarning,
    UndefinedAlphaError,
)
from reliability_lab.inference import (
    ADJUST_METHODS,
    LEVELS,
    METHODS,
    ON_UNDEFINED,
    REJECTS,
    TESTS,
    adjust_p_values,
    bca_interval,
    bca_parameters,
    bca_weights,
    cluster_plan,
    decision_p_value,
    draw_weights,
    jackknife_alphas,
    percentile_interval,
    replicate_alphas,
    verdict,
    with_fallback,
)
from reliability_lab.report import (
    AdjustMethod,
    AlphaResult,
    Interval,
    Level,
    Method,
    OnUndefined,
    Provenance,
    RecordedWarning,
    Test,
    emit,
    format_interval_bars,
)

if TYPE_CHECKING:
    from reliability_lab.study._core import ReliabilityStudy

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

_NON_OBSERVED_STATUSES: tuple[str, ...] = (
    Status.ABSTAINED.value,
    Status.INAPPLICABLE.value,
    Status.PARSE_ERROR.value,
    Status.PROVIDER_ERROR.value,
)

_ORDERED_NUMERIC_SCALES: frozenset[str] = frozenset({"ordinal", "interval", "ratio", "bipolar"})


@dataclass(frozen=True, eq=False)
class _AlignmentSample:
    """Internal per-unit coincidence tables retained for paired alignment bootstrap."""

    unit_labels: npt.NDArray[np.object_]
    unit_groups: npt.NDArray[np.object_] | None
    unit_strata: npt.NDArray[np.object_] | None
    distance: Distance
    human_coders: tuple[str, ...]
    llm_coders: tuple[str, ...]
    consensus_coder: str | None
    estimate_names: tuple[str, ...]
    policy_values: Mapping[str, tuple[Any, ...]]
    human_pair_per_unit: Mapping[str, tuple[sparse.csr_array, ...]]
    llm_human_pair_per_unit: Mapping[str, Mapping[str, tuple[sparse.csr_array, ...]]]
    consensus_pair_per_unit: Mapping[str, Mapping[str, sparse.csr_array]] | None
    human_pairwise_points: Mapping[str, float]
    llm_human_points: Mapping[tuple[str, str], float]
    alignment_gap_points: Mapping[tuple[str, str], float]
    consensus_points: Mapping[tuple[str, str], float]

    @property
    def n_units(self) -> int:
        return len(self.unit_labels)


@dataclass(frozen=True, eq=False)
class AlignmentBootstrapResult:
    """Paired unit/cluster bootstrap intervals for a human-LLM alignment study.

    Every quantity — ``human_pairwise``, ``llm_human``, ``alignment_gap``, and
    ``consensus`` — is evaluated on the exact same resampled units or groups in
    every replicate, so ``alignment_gap`` intervals are paired differences
    ``alpha_llm_human - alpha_human_human``.
    """

    scheme: str
    level: str
    strata: bool
    method: str
    confidence: float
    n_resamples: int
    seed: int
    n_clusters: int
    design: str
    measurement: str
    human_coders: tuple[str, ...]
    llm_coders: tuple[str, ...]
    consensus_coder: str | None
    human_pairwise: Mapping[str, Interval]
    llm_human: Mapping[tuple[str, str], Interval]
    alignment_gap: Mapping[tuple[str, str], Interval]
    consensus: Mapping[tuple[str, str], Interval]
    warnings: tuple[RecordedWarning, ...]
    notes: tuple[str, ...]
    provenance: Provenance | None = None
    margin: float | None = None
    test: str | None = None
    p_adjust: AdjustMethod = "none"
    verdicts: Mapping[tuple[str, str], str] = field(default_factory=dict)
    p_values: Mapping[tuple[str, str], float] = field(default_factory=dict)
    adjusted_p_values: Mapping[tuple[str, str], float] = field(default_factory=dict)

    def __repr__(self) -> str:
        parts = [
            f"method={self.method!r}",
            f"confidence={self.confidence:.0%}",
            f"resamples={self.n_resamples}",
            f"llms={len(self.llm_coders)}",
            f"clusters={self.n_clusters}",
        ]
        if self.test is not None and self.margin is not None:
            parts.append(f"test={self.test!r}")
            parts.append(f"margin={self.margin:g}")
        return f"<AlignmentBootstrapResult {' '.join(parts)}>"

    def describe(self) -> str:
        """One-line summary of the resampling scheme, method, confidence, and seed."""
        within = " within strata" if self.strata else ""
        return (
            f"scheme {self.scheme} (resampling {self.n_clusters} {self.level}s{within}; "
            f"coders fixed) | method {self.method} | {self.confidence:.0%} | "
            f"{self.n_resamples} resamples | seed {self.seed}"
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
            "n_clusters": self.n_clusters,
        }

    def to_frame(self) -> pd.DataFrame:
        """Tidy table of all bootstrap intervals across quantities, policies, and LLM coders."""
        rows: list[dict[str, Any]] = []
        for est, iv in self.human_pairwise.items():
            row = _interval_row("human_pairwise", est, None, iv)
            row["verdict"] = None
            row["p_value"] = math.nan
            if self.p_adjust != "none":
                row["p_value_adjusted"] = math.nan
            rows.append(row)
        for (est, llm), iv in self.llm_human.items():
            row = _interval_row("llm_human", est, llm, iv)
            row["verdict"] = None
            row["p_value"] = math.nan
            if self.p_adjust != "none":
                row["p_value_adjusted"] = math.nan
            rows.append(row)
        for (est, llm), iv in self.alignment_gap.items():
            row = _interval_row("alignment_gap", est, llm, iv)
            row["verdict"] = self.verdicts.get((est, llm))
            row["p_value"] = self.p_values.get((est, llm), math.nan)
            if self.p_adjust != "none":
                row["p_value_adjusted"] = self.adjusted_p_values.get((est, llm), math.nan)
            rows.append(row)
        for (est, llm), iv in self.consensus.items():
            row = _interval_row("consensus", est, llm, iv)
            row["verdict"] = None
            row["p_value"] = math.nan
            if self.p_adjust != "none":
                row["p_value_adjusted"] = math.nan
            rows.append(row)
        if not rows:
            cols = [
                "quantity",
                "estimate",
                "llm_coder",
                "point",
                "low",
                "high",
                "n_resamples",
                "n_failed",
                "undefined_reason",
                "method_used",
                "fallback_reason",
                "verdict",
                "p_value",
            ]
            if self.p_adjust != "none":
                cols.append("p_value_adjusted")
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(rows)

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tidy tables: ``intervals`` and ``replicates``."""
        rep_frames: list[pd.DataFrame] = []
        for est, iv in self.human_pairwise.items():
            rep_frames.append(
                pd.DataFrame(
                    {
                        "quantity": "human_pairwise",
                        "estimate": est,
                        "llm_coder": None,
                        "replicate": np.arange(len(iv.distribution)),
                        "value": iv.distribution,
                    }
                )
            )
        for quantity, mapping in (
            ("llm_human", self.llm_human),
            ("alignment_gap", self.alignment_gap),
            ("consensus", self.consensus),
        ):
            for (est, llm), iv in mapping.items():
                rep_frames.append(
                    pd.DataFrame(
                        {
                            "quantity": quantity,
                            "estimate": est,
                            "llm_coder": llm,
                            "replicate": np.arange(len(iv.distribution)),
                            "value": iv.distribution,
                        }
                    )
                )
        replicates = (
            pd.concat(rep_frames, ignore_index=True)
            if rep_frames
            else pd.DataFrame(columns=["quantity", "estimate", "llm_coder", "replicate", "value"])
        )
        return {"intervals": self.to_frame(), "replicates": replicates}

    def to_dict(self, include_distribution: bool = False) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                **_header("alignment-bootstrap-result"),
                "provenance": None if self.provenance is None else self.provenance.to_dict(),
                "design": self.design,
                "measurement": self.measurement,
                "human_coders": list(self.human_coders),
                "llm_coders": list(self.llm_coders),
                "consensus_coder": self.consensus_coder,
                **self.metadata(),
                "test": self.test,
                "margin": self.margin,
                "p_adjust": self.p_adjust,
                "human_pairwise": {
                    est: iv.to_dict(include_distribution) for est, iv in self.human_pairwise.items()
                },
                "llm_human": _nested_interval_dict(self.llm_human, include_distribution),
                "alignment_gap": _nested_interval_dict(self.alignment_gap, include_distribution),
                "consensus": _nested_interval_dict(self.consensus, include_distribution),
                "verdicts": _nested_scalar_dict(self.verdicts),
                "p_values": _nested_scalar_dict(self.p_values),
                "adjusted_p_values": _nested_scalar_dict(self.adjusted_p_values),
                "warnings": _warning_dicts(self.warnings),
                "notes": list(self.notes),
            }
        )

    def to_json(
        self, path: str | os.PathLike[str] | None = None, *, include_distribution: bool = False
    ) -> str:
        """Strict JSON of :meth:`to_dict`, written as UTF-8 when ``path`` is given."""
        return _write_json(self.to_dict(include_distribution), path)

    def to_parquet(self, directory: str | os.PathLike[str]) -> Path:
        """Write each of :meth:`tables` as Parquet, plus ``result.json`` (needs pyarrow)."""
        return _write_parquet(self.tables(), self.to_dict(), directory)

    def to_markdown(self, path: str | os.PathLike[str] | None = None) -> str:
        """Render a GitHub-Flavored Markdown summary of alignment bootstrap intervals."""
        meta: dict[str, Any] = {
            "design": self.design,
            "measurement": self.measurement,
            "scheme": self.scheme,
            "level": self.level,
            "method": self.method,
            "confidence": f"{self.confidence:.0%}",
            "n_resamples": self.n_resamples,
            "n_clusters": self.n_clusters,
        }
        if self.test is not None:
            meta["test"] = self.test
            meta["margin"] = self.margin
        if self.p_adjust != "none":
            meta["p_adjust"] = self.p_adjust
        return _render_result_markdown(
            "Human-LLM Alignment Bootstrap Intervals",
            meta,
            self.to_frame(),
            warnings=self.warnings,
            notes=self.notes,
            path=path,
        )

    def summary(self) -> str:
        lines = [
            f"Human-LLM alignment bootstrap | measurement: {self.measurement}",
            self.describe(),
        ]
        if self.test is not None and self.margin is not None:
            lines.append(f"test on alignment_gap: {self.test.replace('_', '-')} at {self.margin:g}")

        if self.human_pairwise:
            bars = format_interval_bars(self.human_pairwise)
            lines += [
                "",
                "Human pairwise average (alpha_human_human)",
                f"{'estimate':<26}{'point':>8}{'low':>9}{'high':>9}{'failed':>8}  {'interval':<26}",
            ]
            for est, iv in self.human_pairwise.items():
                lines.append(
                    f"{est:<26}{_fmt(iv.point):>8}{_fmt(iv.low):>9}{_fmt(iv.high):>9}"
                    f"{iv.n_failed:>8}  {bars[iv.estimate]}"
                )

        if self.llm_human:
            lh_named = {f"{est} | {llm}": iv for (est, llm), iv in self.llm_human.items()}
            lh_bars = format_interval_bars(lh_named)
            lines += [
                "",
                "Averaged LLM-human alignment (alpha_llm_human)",
                f"{'estimate':<24}{'llm_coder':<22}{'point':>8}{'low':>9}{'high':>9}"
                f"{'failed':>8}  {'interval':<26}",
            ]
            for (est, llm), iv in self.llm_human.items():
                lines.append(
                    f"{est:<24}{llm:<22}{_fmt(iv.point):>8}{_fmt(iv.low):>9}{_fmt(iv.high):>9}"
                    f"{iv.n_failed:>8}  {lh_bars[iv.estimate]}"
                )

        if self.alignment_gap:
            ref_line = (
                -self.margin if self.test == "non_inferiority" and self.margin is not None else 0.0
            )
            gap_named = {f"{est} | {llm}": iv for (est, llm), iv in self.alignment_gap.items()}
            gap_bars = format_interval_bars(gap_named, reference=ref_line)
            header = (
                f"{'estimate':<24}{'llm_coder':<22}{'gap':>8}{'low':>9}{'high':>9}{'failed':>8}"
            )
            if self.test is not None:
                header += f"  {'verdict':<15}{'p':>7}"
                if self.p_adjust != "none":
                    header += f"{'p_adj':>8}"
            header += f"  {'interval':<26}"
            lines += ["", "Paired alignment gap (alpha_llm_human - alpha_human_human)", header]
            for (est, llm), iv in self.alignment_gap.items():
                row = (
                    f"{est:<24}{llm:<22}{_fmt(iv.point):>8}{_fmt(iv.low):>9}{_fmt(iv.high):>9}"
                    f"{iv.n_failed:>8}"
                )
                if self.test is not None:
                    row += (
                        f"  {self.verdicts.get((est, llm), ''):<15}"
                        f"{_fmt(self.p_values.get((est, llm), math.nan)):>7}"
                    )
                    if self.p_adjust != "none":
                        row += f"{_fmt(self.adjusted_p_values.get((est, llm), math.nan)):>8}"
                row += f"  {gap_bars[iv.estimate]}"
                lines.append(row)

        if self.consensus:
            c_named = {f"{est} | {llm}": iv for (est, llm), iv in self.consensus.items()}
            c_bars = format_interval_bars(c_named)
            lines += [
                "",
                f"Consensus alignment (reference: {self.consensus_coder})",
                f"{'estimate':<24}{'llm_coder':<22}{'point':>8}{'low':>9}{'high':>9}"
                f"{'failed':>8}  {'interval':<26}",
            ]
            for (est, llm), iv in self.consensus.items():
                lines.append(
                    f"{est:<24}{llm:<22}{_fmt(iv.point):>8}{_fmt(iv.low):>9}{_fmt(iv.high):>9}"
                    f"{iv.n_failed:>8}  {c_bars[iv.estimate]}"
                )

        all_ivs: list[Interval] = [
            *self.human_pairwise.values(),
            *self.llm_human.values(),
            *self.alignment_gap.values(),
            *self.consensus.values(),
        ]
        lines.extend(
            f"{iv.estimate}: no interval, {iv.undefined_reason}."
            for iv in all_ivs
            if iv.undefined_reason
        )
        _append_warnings_and_notes(lines, self.warnings, self.notes)
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        frame = self.to_frame()
        svg_bars: dict[int, str] = {}
        for row_pos, (_, row) in enumerate(frame.iterrows()):
            q = str(row["quantity"])
            ref = (
                -self.margin
                if q == "alignment_gap"
                and self.test == "non_inferiority"
                and self.margin is not None
                else (0.0 if q == "alignment_gap" else None)
            )
            svg_bars[row_pos] = _svg_interval_bar(
                float(row["point"]),
                float(row["low"]),
                float(row["high"]),
                vmin=-1.0,
                vmax=1.0,
                ref=ref,
            )
        display_cols = [
            c
            for c in (
                "quantity",
                "estimate",
                "llm_coder",
                "point",
                "low",
                "high",
                "verdict",
                "p_value",
                "p_value_adjusted",
            )
            if c in frame.columns
        ]
        if self.test is None:
            display_cols = [
                c for c in display_cols if c not in ("verdict", "p_value", "p_value_adjusted")
            ]
        badges = [
            ("method", self.method),
            ("confidence", f"{self.confidence:.0%}"),
            ("resamples", str(self.n_resamples)),
            ("clusters", f"{self.n_clusters} ({self.level})"),
        ]
        if self.test is not None and self.margin is not None:
            badges.append(("test", f"{self.test} @ {self.margin:g}"))
        return _html_card(
            title="Human-LLM Alignment Bootstrap",
            subtitle=(
                f"{self.measurement} | {len(self.human_coders)} humans, {len(self.llm_coders)} LLMs"
            ),
            badges=badges,
            table_html=_df_to_html(frame[display_cols], svg_bars=svg_bars),
            warnings=self.warnings,
            notes=self.notes,
        )


@dataclass(frozen=True, eq=False)
class AlignmentResult:
    """Alignment of LLM configurations with a human reference.

    Human reliability, LLM reliability, averaged LLM-human alignment, and
    consensus alignment (when declared) are reported separately and never pooled
    into one alpha.
    """

    design: str
    measurement: str
    values: tuple[Any, ...]
    human_coders: tuple[str, ...]
    llm_coders: tuple[str, ...]
    consensus_coder: str | None
    missing_policies: tuple[str, ...]
    abstain_as: Any
    inapplicable_as: Any
    human_alpha: AlphaResult | None
    llm_alpha: AlphaResult | None
    human_pairwise: Mapping[str, float]
    human_pairs: pd.DataFrame
    averaged_alignment: pd.DataFrame
    llm_human_pairs: pd.DataFrame
    consensus_alignment: pd.DataFrame | None
    confusion: Mapping[str, pd.DataFrame]
    consensus_confusion: Mapping[str, pd.DataFrame] | None
    warnings: tuple[RecordedWarning, ...]
    notes: tuple[str, ...]
    provenance: Provenance | None = None
    _sample: _AlignmentSample | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        parts = [
            f"measurement={self.measurement!r}",
            f"humans={len(self.human_coders)}",
            f"llms={len(self.llm_coders)}",
        ]
        if self.consensus_coder is not None:
            parts.append(f"consensus={self.consensus_coder!r}")
        if not self.averaged_alignment.empty:
            prim = self.averaged_alignment[self.averaged_alignment["estimate"] == "as_missing"]
            if len(prim) == 1:
                parts.append(f"alpha_llm_human={_fmt(float(prim['alpha_llm_human'].iloc[0]))}")
                gap_val = float(prim["alignment_gap"].iloc[0])
                if math.isfinite(gap_val):
                    parts.append(f"gap={_fmt(gap_val)}")
        elif self.consensus_alignment is not None and not self.consensus_alignment.empty:
            prim = self.consensus_alignment[self.consensus_alignment["estimate"] == "as_missing"]
            if len(prim) == 1:
                parts.append(f"alpha_consensus={_fmt(float(prim['alpha_consensus'].iloc[0]))}")
        return f"<AlignmentResult {' '.join(parts)}>"

    def bootstrap(
        self,
        *,
        n_resamples: int = 2000,
        confidence: float = 0.95,
        level: Level | None = None,
        strata: bool = False,
        method: Method = "percentile",
        random_state: int | np.random.Generator | None = None,
        on_undefined: OnUndefined = "nan",
        margin: float | None = None,
        test: Test | None = None,
        adjust: AdjustMethod = "none",
    ) -> AlignmentBootstrapResult:
        """Paired unit/cluster bootstrap intervals for human-LLM alignment.

        Resamples the same units or groups across every human-human pair, every
        LLM-human pair, and every consensus pair in each replicate, placing paired
        intervals on ``alignment_gap = alpha_llm_human - alpha_human_human`` and
        intervals on ``alpha_human_human``, ``alpha_llm_human``, and (when
        declared) ``alpha_consensus``.
        """
        if self._sample is None:
            raise ReliabilityLabError(
                "this alignment result has no data attached; bootstrap a result returned "
                "by ReliabilityStudy.alignment()"
            )
        return _bootstrap_alignment(
            self,
            self._sample,
            n_resamples=n_resamples,
            confidence=confidence,
            level=level,
            strata=strata,
            method=method,
            random_state=random_state,
            on_undefined=on_undefined,
            margin=margin,
            test=test,
            adjust=adjust,
        )

    def to_frame(self) -> pd.DataFrame:
        """Primary alignment summary table: one row per (estimate, llm_coder)."""
        has_avg = not self.averaged_alignment.empty
        has_cons = self.consensus_alignment is not None and not self.consensus_alignment.empty
        if has_avg and not has_cons:
            return self.averaged_alignment.copy()
        if not has_avg and has_cons and self.consensus_alignment is not None:
            return self.consensus_alignment.copy()
        if has_avg and has_cons and self.consensus_alignment is not None:
            cons = self.consensus_alignment.rename(
                columns={
                    "mean_shift": "consensus_mean_shift",
                    "n_shared_units": "consensus_n_shared_units",
                    "undefined_reason": "consensus_undefined_reason",
                }
            )
            return self.averaged_alignment.merge(
                cons, on=["estimate", "policy", "llm_coder"], how="outer", sort=False
            )
        return self.averaged_alignment.copy()

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tidy tables covering summary, pairs, panel alphas, and confusion matrices."""
        out: dict[str, pd.DataFrame] = {"summary": self.to_frame()}
        if not self.averaged_alignment.empty:
            out["averaged_alignment"] = self.averaged_alignment.copy()
        if not self.human_pairs.empty:
            out["human_pairs"] = self.human_pairs.copy()
        if not self.llm_human_pairs.empty:
            out["llm_human_pairs"] = self.llm_human_pairs.copy()
        if self.consensus_alignment is not None:
            out["consensus_alignment"] = self.consensus_alignment.copy()
        if self.human_alpha is not None:
            out["human_alpha"] = self.human_alpha.to_frame()
        if self.llm_alpha is not None:
            out["llm_alpha"] = self.llm_alpha.to_frame()
        if self.confusion:
            out["confusion"] = _stack_confusion(self.confusion)
        if self.consensus_confusion:
            out["consensus_confusion"] = _stack_confusion(self.consensus_confusion)
        return out

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(  # type: ignore[no-any-return]
            {
                **_header("alignment-result"),
                "provenance": None if self.provenance is None else self.provenance.to_dict(),
                "design": self.design,
                "measurement": self.measurement,
                "values": list(self.values),
                "human_coders": list(self.human_coders),
                "llm_coders": list(self.llm_coders),
                "consensus_coder": self.consensus_coder,
                "missing_policies": list(self.missing_policies),
                "abstain_as": self.abstain_as,
                "inapplicable_as": self.inapplicable_as,
                "human_alpha": None if self.human_alpha is None else self.human_alpha.to_dict(),
                "llm_alpha": None if self.llm_alpha is None else self.llm_alpha.to_dict(),
                "human_pairwise": dict(self.human_pairwise),
                "human_pairs": self.human_pairs.to_dict(orient="records"),
                "averaged_alignment": self.averaged_alignment.to_dict(orient="records"),
                "llm_human_pairs": self.llm_human_pairs.to_dict(orient="records"),
                "consensus_alignment": None
                if self.consensus_alignment is None
                else self.consensus_alignment.to_dict(orient="records"),
                "confusion": {llm: _confusion_dict(frame) for llm, frame in self.confusion.items()},
                "consensus_confusion": None
                if self.consensus_confusion is None
                else {
                    llm: _confusion_dict(frame) for llm, frame in self.consensus_confusion.items()
                },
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
        """Render a GitHub-Flavored Markdown summary of this alignment result."""
        meta: dict[str, Any] = {
            "design": self.design,
            "measurement": self.measurement,
            "human_coders": len(self.human_coders),
            "llm_coders": len(self.llm_coders),
        }
        if self.consensus_coder is not None:
            meta["consensus_coder"] = self.consensus_coder
        if self.human_alpha is not None:
            meta["human_alpha (as_missing)"] = _fmt(self.human_alpha.alpha)
        if "as_missing" in self.human_pairwise:
            meta["human_pairwise (as_missing)"] = _fmt(self.human_pairwise["as_missing"])
        if self.llm_alpha is not None:
            meta["llm_alpha (as_missing)"] = _fmt(self.llm_alpha.alpha)
        return _render_result_markdown(
            "Human-LLM Alignment with Human Reference",
            meta,
            self.to_frame(),
            warnings=self.warnings,
            notes=self.notes,
            path=path,
        )

    def summary(self) -> str:
        cons = f" | consensus: {self.consensus_coder}" if self.consensus_coder is not None else ""
        lines = [
            f"Human-LLM alignment | measurement: {self.measurement} | "
            f"humans: {len(self.human_coders)} | LLMs: {len(self.llm_coders)}{cons}",
            f"values: {', '.join(map(str, self.values))}",
        ]
        if self.human_alpha is not None or self.human_pairwise:
            lines += ["", "Human reference reliability"]
            if self.human_alpha is not None:
                for est_name, est in self.human_alpha.estimates.items():
                    pw = self.human_pairwise.get(est_name, math.nan)
                    lines.append(
                        f"  {est_name:<24} panel alpha {_fmt(est.alpha):>7} | "
                        f"mean pairwise {_fmt(pw):>7}"
                    )
            else:
                for est_name, pw in self.human_pairwise.items():
                    lines.append(f"  {est_name:<24} mean pairwise {_fmt(pw):>7}")

        if self.llm_alpha is not None:
            lines += ["", "LLM inter-coder reliability"]
            for est_name, est in self.llm_alpha.estimates.items():
                lines.append(f"  {est_name:<24} panel alpha {_fmt(est.alpha):>7}")

        if not self.averaged_alignment.empty:
            lines += [
                "",
                "Averaged alignment with human reference",
                f"{'estimate':<24}{'llm_coder':<22}{'llm-hum':>9}{'hum-hum':>9}"
                f"{'gap':>9}{'shift':>8}{'pairs':>7}",
            ]
            for row in self.averaged_alignment.to_dict(orient="records"):
                pairs_str = f"{int(row['n_pairs_defined'])}/{int(row['n_humans'])}"
                lines.append(
                    f"{row['estimate']!s:<24}{row['llm_coder']!s:<22}"
                    f"{_fmt(float(row['alpha_llm_human'])):>9}"
                    f"{_fmt(float(row['alpha_human_human'])):>9}"
                    f"{_fmt(float(row['alignment_gap'])):>9}"
                    f"{_fmt(float(row['mean_shift'])):>8}{pairs_str:>7}"
                )

        if self.consensus_alignment is not None and not self.consensus_alignment.empty:
            lines += [
                "",
                f"Consensus alignment (reference: {self.consensus_coder})",
                f"{'estimate':<24}{'llm_coder':<22}{'alpha':>9}{'shift':>8}{'shared':>8}",
            ]
            for row in self.consensus_alignment.to_dict(orient="records"):
                lines.append(
                    f"{row['estimate']!s:<24}{row['llm_coder']!s:<22}"
                    f"{_fmt(float(row['alpha_consensus'])):>9}"
                    f"{_fmt(float(row['mean_shift'])):>8}"
                    f"{int(row['n_shared_units']):>8}"
                )

        _append_warnings_and_notes(lines, self.warnings, self.notes)
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        badges: list[tuple[str, str]] = [
            ("measurement", self.measurement),
            ("humans", str(len(self.human_coders))),
            ("LLMs", str(len(self.llm_coders))),
        ]
        if self.consensus_coder is not None:
            badges.append(("consensus", self.consensus_coder))
        if self.human_alpha is not None:
            badges.append(("human panel alpha", _fmt(self.human_alpha.alpha)))
        if "as_missing" in self.human_pairwise and math.isfinite(self.human_pairwise["as_missing"]):
            badges.append(("human pairwise", _fmt(self.human_pairwise["as_missing"])))
        if self.llm_alpha is not None:
            badges.append(("LLM panel alpha", _fmt(self.llm_alpha.alpha)))

        extra_parts: list[str] = []
        for llm, conf in self.confusion.items():
            if not conf.empty and int(conf.to_numpy().sum()) > 0:
                extra_parts.append(
                    f"<details><summary>Confusion vs human reference: "
                    f"{html.escape(str(llm), quote=True)}</summary>"
                    f"{_df_to_html(conf.reset_index())}</details>"
                )
        if self.consensus_confusion:
            cons_esc = html.escape(str(self.consensus_coder), quote=True)
            for llm, conf in self.consensus_confusion.items():
                if not conf.empty and int(conf.to_numpy().sum()) > 0:
                    extra_parts.append(
                        f"<details><summary>Confusion vs consensus ({cons_esc}): "
                        f"{html.escape(str(llm), quote=True)}</summary>"
                        f"{_df_to_html(conf.reset_index())}</details>"
                    )

        return _html_card(
            title="Human-LLM Alignment with Human Reference",
            subtitle="Human reliability, LLM reliability, and alignment reported separately",
            badges=badges,
            table_html=_df_to_html(self.to_frame()),
            extra_html="".join(extra_parts),
            warnings=self.warnings,
            notes=self.notes,
        )


# -- core runner ----------------------------------------------------------------------


def run_alignment(study: ReliabilityStudy) -> AlignmentResult:
    """Compute human-LLM alignment metrics for a ``design="human_llm_alignment"`` study."""
    if study.design is not Design.HUMAN_LLM_ALIGNMENT:
        raise DesignError(
            f"alignment() requires design='human_llm_alignment', got design={study.design.value!r}"
        )

    consensus = getattr(study, "_consensus", None)
    alignment_coders = getattr(study, "_alignment_coders", study.coders)
    resolved = study._ratings if study._kept is None else study._ratings._subset(study._kept)
    labels, human_mask, consensus_mask, llm_mask = alignment_coder_labels(
        resolved, alignment_coders, consensus=consensus
    )
    _, attempt_human_mask, _, attempt_llm_mask = alignment_coder_labels(
        study._ratings, alignment_coders, consensus=consensus
    )

    human_coders = tuple(str(x) for x in pd.unique(labels[human_mask]))
    llm_coders = tuple(str(x) for x in pd.unique(labels[llm_mask]))
    consensus_coder = str(pd.unique(labels[consensus_mask])[0]) if consensus_mask.any() else None

    notes = list(study._notes)
    recorded = list(study._warnings)

    human_alpha = _panel_alpha(
        study,
        attempt_human_mask,
        coders=CoderSpec("rater_id"),
        design=Design.HUMAN_PANEL,
        include_trace=False,
        label="human panel",
        notes=notes,
    )
    llm_spec = resolve_alignment_llm_coders(resolved, alignment_coders)
    llm_design = _infer_llm_panel_design(resolved._subset(llm_mask), llm_spec)
    llm_alpha = (
        _panel_alpha(
            study,
            attempt_llm_mask,
            coders=llm_spec,
            design=llm_design,
            include_trace=True,
            label="LLM panel",
            notes=notes,
        )
        if len(llm_coders) >= 2 and llm_design is not None
        else None
    )
    if len(llm_coders) >= 2 and llm_design is None:
        notes.append(
            "LLM panel alpha was not computed because the declared LLM coder specification "
            f"{list(llm_spec.by)} does not map to a single LLM panel design."
        )

    estimate_specs = _expand_policies(study._policies)
    estimate_names = tuple(name for name, _, _ in estimate_specs)

    unit_codes = study._unit_codes
    value_idx = study._value_idx
    status = study._status
    is_error = study._is_error
    n_units = len(study._unit_labels)
    values = study._values
    distance = study._distance
    numeric_scale = _numeric_scale_values(distance, values)

    # Pre-index row masks per coder within each role.
    human_row_masks = {h: human_mask & (labels == h) for h in human_coders}
    llm_row_masks = {llm: llm_mask & (labels == llm) for llm in llm_coders}

    human_pairs_rows: list[dict[str, Any]] = []
    human_pairwise_means: dict[str, float] = {}
    averaged_rows: list[dict[str, Any]] = []
    llm_human_pair_rows: list[dict[str, Any]] = []
    consensus_rows: list[dict[str, Any]] = []

    policy_values: dict[str, tuple[Any, ...]] = {}
    human_pair_per_unit: dict[str, tuple[sparse.csr_array, ...]] = {}
    llm_human_pair_per_unit: dict[str, dict[str, tuple[sparse.csr_array, ...]]] = {}
    consensus_pair_per_unit: dict[str, dict[str, sparse.csr_array]] | None = (
        {} if consensus_coder is not None else None
    )
    llm_human_points: dict[tuple[str, str], float] = {}
    alignment_gap_points: dict[tuple[str, str], float] = {}
    consensus_points: dict[tuple[str, str], float] = {}

    # Precompute observed-only mean shifts (independent of error-imputation policy).
    lh_shifts: dict[tuple[str, str], float] = {}
    for llm in llm_coders:
        for h in human_coders:
            lh_shifts[(llm, h)] = _pair_mean_shift(
                unit_codes,
                value_idx,
                status,
                llm_row_masks[llm],
                human_row_masks[h],
                n_units,
                numeric_scale,
            )
    cons_shifts: dict[str, float] = {}
    if consensus_coder is not None:
        for llm in llm_coders:
            cons_shifts[llm] = _pair_mean_shift(
                unit_codes,
                value_idx,
                status,
                llm_row_masks[llm],
                consensus_mask,
                n_units,
                numeric_scale,
            )

    for est_name, policy, variant in estimate_specs:
        est_vals: tuple[Any, ...] = (*values, ERROR_CATEGORY) if policy == "as_category" else values
        policy_values[est_name] = est_vals

        # 1. Human-human unordered pairs
        hh_alphas: list[float] = []
        hh_mats: list[sparse.csr_array] = []
        for h_a, h_b in itertools.combinations(human_coders, 2):
            pair_mask = human_row_masks[h_a] | human_row_masks[h_b]
            comp = _compute_pair_alpha(
                unit_codes,
                value_idx,
                is_error,
                pair_mask,
                n_units,
                values,
                distance,
                policy,
                variant,
            )
            alpha_val = comp.components.alpha
            hh_alphas.append(alpha_val)
            hh_mats.append(comp.per_unit)
            human_pairs_rows.append(
                {
                    "estimate": est_name,
                    "policy": policy,
                    "human_a": h_a,
                    "human_b": h_b,
                    "alpha": alpha_val,
                    "n_shared_units": int((comp.pairable >= 2).sum()),
                    "undefined_reason": comp.components.undefined_reason,
                }
            )
        human_pair_per_unit[est_name] = tuple(hh_mats)
        alpha_hh = _nanmean_list(hh_alphas)
        human_pairwise_means[est_name] = alpha_hh

        # 2. LLM-human pairs and averaged alignment
        lh_mats_by_llm: dict[str, tuple[sparse.csr_array, ...]] = {}
        for llm in llm_coders:
            lh_alphas: list[float] = []
            lh_mats: list[sparse.csr_array] = []
            shifts_for_llm: list[float] = []
            for h in human_coders:
                pair_mask = llm_row_masks[llm] | human_row_masks[h]
                comp = _compute_pair_alpha(
                    unit_codes,
                    value_idx,
                    is_error,
                    pair_mask,
                    n_units,
                    values,
                    distance,
                    policy,
                    variant,
                )
                alpha_val = comp.components.alpha
                shift_val = lh_shifts[(llm, h)]
                lh_alphas.append(alpha_val)
                lh_mats.append(comp.per_unit)
                shifts_for_llm.append(shift_val)
                llm_human_pair_rows.append(
                    {
                        "estimate": est_name,
                        "policy": policy,
                        "llm_coder": llm,
                        "human_coder": h,
                        "alpha": alpha_val,
                        "mean_shift": shift_val,
                        "n_shared_units": int((comp.pairable >= 2).sum()),
                        "undefined_reason": comp.components.undefined_reason,
                    }
                )
            lh_mats_by_llm[llm] = tuple(lh_mats)
            if human_coders:
                alpha_lh = _nanmean_list(lh_alphas)
                n_defined = sum(1 for a in lh_alphas if math.isfinite(a))
                gap = (
                    alpha_lh - alpha_hh
                    if math.isfinite(alpha_lh) and math.isfinite(alpha_hh)
                    else math.nan
                )
                mean_shift = _nanmean_list(shifts_for_llm)
                llm_human_points[(est_name, llm)] = alpha_lh
                if len(human_coders) >= 2:
                    alignment_gap_points[(est_name, llm)] = gap
                averaged_rows.append(
                    {
                        "estimate": est_name,
                        "policy": policy,
                        "llm_coder": llm,
                        "alpha_llm_human": alpha_lh,
                        "alpha_human_human": alpha_hh,
                        "alignment_gap": gap,
                        "mean_shift": mean_shift,
                        "n_humans": len(human_coders),
                        "n_pairs_defined": n_defined,
                    }
                )
        llm_human_pair_per_unit[est_name] = lh_mats_by_llm

        # 3. Consensus alignment (LLM vs consensus only; never human vs consensus)
        if consensus_coder is not None and consensus_pair_per_unit is not None:
            cons_mats: dict[str, sparse.csr_array] = {}
            for llm in llm_coders:
                pair_mask = llm_row_masks[llm] | consensus_mask
                comp = _compute_pair_alpha(
                    unit_codes,
                    value_idx,
                    is_error,
                    pair_mask,
                    n_units,
                    values,
                    distance,
                    policy,
                    variant,
                )
                alpha_val = comp.components.alpha
                cons_mats[llm] = comp.per_unit
                consensus_points[(est_name, llm)] = alpha_val
                consensus_rows.append(
                    {
                        "estimate": est_name,
                        "policy": policy,
                        "llm_coder": llm,
                        "alpha_consensus": alpha_val,
                        "mean_shift": cons_shifts[llm],
                        "n_shared_units": int((comp.pairable >= 2).sum()),
                        "undefined_reason": comp.components.undefined_reason,
                    }
                )
            consensus_pair_per_unit[est_name] = cons_mats

    # 4. Status-aware confusion tables
    confusion: dict[str, pd.DataFrame] = {
        llm: _status_confusion(
            unit_codes,
            value_idx,
            status,
            llm_row_masks[llm],
            human_mask,
            values,
        )
        for llm in llm_coders
    }
    consensus_confusion: dict[str, pd.DataFrame] | None = (
        {
            llm: _status_confusion(
                unit_codes,
                value_idx,
                status,
                llm_row_masks[llm],
                consensus_mask,
                values,
            )
            for llm in llm_coders
        }
        if consensus_coder is not None
        else None
    )

    if consensus_coder is not None:
        notes.append(
            f"Consensus reference {consensus_coder!r} is excluded from human_alpha and from "
            "averaged LLM-human alignment, and individual human coders are not compared "
            "against the consensus."
        )
    if not is_error.any() and len(study._policies) > 1:
        notes.append(
            "No counted rating is a failed attempt, so every missing-data policy coincides."
        )
    if study._split is not None:
        manifest, partition = study._split
        notes.append(
            f"These are the {partition} units of a {manifest.level}-level split "
            f"(fold {manifest.fold} of {manifest.n_folds}, {manifest.splitter_class})."
        )
        notes.extend(study._split_notes)
    if study._retries is not None:
        notes.append(
            f"Retries: {study._n_retried} calls had several attempts; the "
            f"{'last' if study._retries == 'last' else 'first observed'} attempt is counted."
        )

    human_pairs_df = (
        pd.DataFrame(human_pairs_rows)
        if human_pairs_rows
        else pd.DataFrame(
            columns=[
                "estimate",
                "policy",
                "human_a",
                "human_b",
                "alpha",
                "n_shared_units",
                "undefined_reason",
            ]
        )
    )
    averaged_df = (
        pd.DataFrame(averaged_rows)
        if averaged_rows
        else pd.DataFrame(
            columns=[
                "estimate",
                "policy",
                "llm_coder",
                "alpha_llm_human",
                "alpha_human_human",
                "alignment_gap",
                "mean_shift",
                "n_humans",
                "n_pairs_defined",
            ]
        )
    )
    llm_human_pairs_df = (
        pd.DataFrame(llm_human_pair_rows)
        if llm_human_pair_rows
        else pd.DataFrame(
            columns=[
                "estimate",
                "policy",
                "llm_coder",
                "human_coder",
                "alpha",
                "mean_shift",
                "n_shared_units",
                "undefined_reason",
            ]
        )
    )
    consensus_df: pd.DataFrame | None = (
        pd.DataFrame(consensus_rows) if consensus_coder is not None else None
    )

    sample = _AlignmentSample(
        unit_labels=study._unit_labels,
        unit_groups=study._unit_groups,
        unit_strata=study._unit_strata,
        distance=distance,
        human_coders=human_coders,
        llm_coders=llm_coders,
        consensus_coder=consensus_coder,
        estimate_names=estimate_names,
        policy_values=policy_values,
        human_pair_per_unit=human_pair_per_unit,
        llm_human_pair_per_unit=llm_human_pair_per_unit,
        consensus_pair_per_unit=consensus_pair_per_unit,
        human_pairwise_points=human_pairwise_means,
        llm_human_points=llm_human_points,
        alignment_gap_points=alignment_gap_points,
        consensus_points=consensus_points,
    )

    return AlignmentResult(
        design=study.design.value,
        measurement=distance.name,
        values=values,
        human_coders=human_coders,
        llm_coders=llm_coders,
        consensus_coder=consensus_coder,
        missing_policies=study._policies,
        abstain_as=study._abstain_as,
        inapplicable_as=study._inapplicable_as,
        human_alpha=human_alpha,
        llm_alpha=llm_alpha,
        human_pairwise=human_pairwise_means,
        human_pairs=human_pairs_df,
        averaged_alignment=averaged_df,
        llm_human_pairs=llm_human_pairs_df,
        consensus_alignment=consensus_df,
        confusion=confusion,
        consensus_confusion=consensus_confusion,
        warnings=tuple(recorded),
        notes=tuple(notes),
        provenance=study._provenance(),
        _sample=sample,
    )


# -- paired bootstrap -----------------------------------------------------------------


def _bootstrap_alignment(
    result: AlignmentResult,
    sample: _AlignmentSample,
    *,
    n_resamples: int,
    confidence: float,
    level: Level | None,
    strata: bool,
    method: Method,
    random_state: int | np.random.Generator | None,
    on_undefined: OnUndefined,
    margin: float | None,
    test: Test | None,
    adjust: AdjustMethod,
) -> AlignmentBootstrapResult:
    _check_bootstrap_options(n_resamples, confidence, method, on_undefined, adjust)
    checked_margin = _check_test(margin, test)
    if checked_margin is not None and len(sample.human_coders) < 2:
        raise DesignError(
            "non_inferiority/equivalence tests on alignment_gap require at least two human coders"
        )
    if method == "bca" and strata:
        raise DesignError("BCa intervals cannot resample within strata; use method='percentile'")

    seed = _seed(random_state)
    recorded: list[RecordedWarning] = []
    level_used, level_warning = _resolve_level(sample, level)
    if level_warning:
        recorded.append(emit(BootstrapWarning, level_warning, stacklevel=3))

    cluster_sample = StudySample(
        unit_labels=sample.unit_labels,
        unit_groups=sample.unit_groups,
        unit_strata=sample.unit_strata,
        distance=sample.distance,
        inputs={},
        coder_names=np.empty(0, dtype=object),
    )
    plan = cluster_plan(cluster_sample, level_used, strata)
    weights = (
        draw_weights(np.random.default_rng(seed), plan, n_resamples)
        if method == "percentile"
        else bca_weights(seed, plan.n_clusters, n_resamples)
    )
    indicator = sparse.csr_array(
        (np.ones(sample.n_units), (plan.cluster_of_unit, np.arange(sample.n_units))),
        shape=(plan.n_clusters, sample.n_units),
    )
    w_eval = (
        np.vstack([weights, np.ones((1, plan.n_clusters), dtype=np.int64)])
        if method == "bca"
        else weights
    )

    human_pairwise_ivs: dict[str, Interval] = {}
    llm_human_ivs: dict[tuple[str, str], Interval] = {}
    alignment_gap_ivs: dict[tuple[str, str], Interval] = {}
    consensus_ivs: dict[tuple[str, str], Interval] = {}
    gap_bca_params: dict[tuple[str, str], tuple[float, float]] = {}

    for est in sample.estimate_names:
        pair_values = sample.policy_values[est]

        # 1. Human pairwise average
        hh_mats = sample.human_pair_per_unit[est]
        hh_dist: FloatArray | None = None
        hh_theta: float | None = None
        hh_jack: FloatArray | None = None
        if hh_mats:
            hh_all: list[FloatArray] = []
            hh_jacks: list[FloatArray] = []
            for per_unit in hh_mats:
                clusters = sparse.csr_array(indicator @ per_unit)
                hh_all.append(replicate_alphas(clusters, w_eval, pair_values, sample.distance))
                if method == "bca":
                    hh_jacks.append(jackknife_alphas(clusters, pair_values, sample.distance))
            hh_mean_all = _nanmean_rows(np.column_stack(hh_all))
            if method == "bca":
                hh_dist = hh_mean_all[:-1]
                hh_theta = float(hh_mean_all[-1])
                hh_jack = _nanmean_rows(np.column_stack(hh_jacks))
            else:
                hh_dist = hh_mean_all
            human_pairwise_ivs[est] = _make_interval(
                name=est,
                point=sample.human_pairwise_points[est],
                dist=hh_dist,
                theta_hat=hh_theta,
                jackknife=hh_jack,
                confidence=confidence,
                method=method,
                on_undefined=on_undefined,
            )

        # 2. LLM-human average and paired alignment_gap
        for llm in sample.llm_coders:
            lh_mats = sample.llm_human_pair_per_unit[est][llm]
            if lh_mats:
                lh_all: list[FloatArray] = []
                lh_jacks: list[FloatArray] = []
                for per_unit in lh_mats:
                    clusters = sparse.csr_array(indicator @ per_unit)
                    lh_all.append(replicate_alphas(clusters, w_eval, pair_values, sample.distance))
                    if method == "bca":
                        lh_jacks.append(jackknife_alphas(clusters, pair_values, sample.distance))
                lh_mean_all = _nanmean_rows(np.column_stack(lh_all))
                if method == "bca":
                    lh_dist = lh_mean_all[:-1]
                    lh_theta: float | None = float(lh_mean_all[-1])
                    lh_jack: FloatArray | None = _nanmean_rows(np.column_stack(lh_jacks))
                else:
                    lh_dist = lh_mean_all
                    lh_theta = None
                    lh_jack = None
                iv_label = f"{est} | {llm}"
                llm_human_ivs[(est, llm)] = _make_interval(
                    name=iv_label,
                    point=sample.llm_human_points[(est, llm)],
                    dist=lh_dist,
                    theta_hat=lh_theta,
                    jackknife=lh_jack,
                    confidence=confidence,
                    method=method,
                    on_undefined=on_undefined,
                )

                if hh_dist is not None:
                    gap_dist = lh_dist - hh_dist
                    gap_theta = (
                        lh_theta - hh_theta
                        if lh_theta is not None and hh_theta is not None
                        else None
                    )
                    gap_jack = (
                        lh_jack - hh_jack if lh_jack is not None and hh_jack is not None else None
                    )
                    gap_iv = _make_interval(
                        name=iv_label,
                        point=sample.alignment_gap_points[(est, llm)],
                        dist=gap_dist,
                        theta_hat=gap_theta,
                        jackknife=gap_jack,
                        confidence=confidence,
                        method=method,
                        on_undefined=on_undefined,
                    )
                    alignment_gap_ivs[(est, llm)] = gap_iv
                    if (
                        method == "bca"
                        and gap_iv.method_used == "bca"
                        and gap_theta is not None
                        and gap_jack is not None
                    ):
                        gap_bca_params[(est, llm)] = bca_parameters(gap_dist, gap_theta, gap_jack)

            # 3. Consensus alignment (paired on the exact same cluster weights)
            if sample.consensus_pair_per_unit is not None:
                c_per_unit = sample.consensus_pair_per_unit[est][llm]
                c_clusters = sparse.csr_array(indicator @ c_per_unit)
                c_all = replicate_alphas(c_clusters, w_eval, pair_values, sample.distance)
                if method == "bca":
                    c_dist = c_all[:-1]
                    c_theta: float | None = float(c_all[-1])
                    c_jack: FloatArray | None = jackknife_alphas(
                        c_clusters, pair_values, sample.distance
                    )
                else:
                    c_dist = c_all
                    c_theta = None
                    c_jack = None
                consensus_ivs[(est, llm)] = _make_interval(
                    name=f"{est} | {llm}",
                    point=sample.consensus_points[(est, llm)],
                    dist=c_dist,
                    theta_hat=c_theta,
                    jackknife=c_jack,
                    confidence=confidence,
                    method=method,
                    on_undefined=on_undefined,
                )

    # 4. Hypothesis test on alignment_gap
    verdicts_map: dict[tuple[str, str], str] = {}
    p_values_map: dict[tuple[str, str], float] = {}
    adjusted_map: dict[tuple[str, str], float] = {}
    if test is not None and checked_margin is not None:
        alpha_level = (1.0 - confidence) / 2.0
        for key, gap_iv in alignment_gap_ivs.items():
            bca_p = gap_bca_params.get(key) if gap_iv.method_used == "bca" else None
            verdicts_map[key] = verdict(test, checked_margin, gap_iv)
            p_values_map[key] = decision_p_value(test, checked_margin, gap_iv, confidence, bca_p)
        if adjust != "none":
            keys = list(p_values_map.keys())
            adj_list = adjust_p_values([p_values_map[k] for k in keys], adjust)
            adjusted_map = dict(zip(keys, adj_list, strict=True))
            for key, adj_p in adjusted_map.items():
                if verdicts_map[key] == REJECTS[test] and not (
                    math.isfinite(adj_p) and adj_p < alpha_level
                ):
                    verdicts_map[key] = "inconclusive"

    all_named: dict[str, Interval] = {
        **{f"human_pairwise[{k}]": v for k, v in human_pairwise_ivs.items()},
        **{f"llm_human[{k[0]}|{k[1]}]": v for k, v in llm_human_ivs.items()},
        **{f"alignment_gap[{k[0]}|{k[1]}]": v for k, v in alignment_gap_ivs.items()},
        **{f"consensus[{k[0]}|{k[1]}]": v for k, v in consensus_ivs.items()},
    }
    recorded.extend(_interval_warnings(all_named, n_resamples))

    within = " within strata" if strata else ""
    notes: list[str] = [
        f"Paired alignment bootstrap: whole {level_used}s are resampled with replacement{within} "
        "using the same cluster weights across every human-human pair, LLM-human pair, and "
        "consensus pair in every replicate; coders are held fixed.",
    ]
    if test is not None and checked_margin is not None:
        level_str = f"{(1.0 - confidence) / 2.0:.3g}"
        if test == "non_inferiority":
            notes.append(
                f"Non-inferiority on alignment_gap at margin {checked_margin:g}: an LLM "
                f"configuration is non-inferior when the lower end of its {confidence:.0%} "
                f"alignment_gap interval exceeds -{checked_margin:g} (one-sided level "
                f"{level_str})."
            )
        else:
            notes.append(
                f"Equivalence on alignment_gap at margin {checked_margin:g}: an LLM "
                f"configuration is equivalent when its {confidence:.0%} alignment_gap interval "
                f"lies inside (-{checked_margin:g}, {checked_margin:g}) (two one-sided tests at "
                f"level {level_str} each)."
            )
        if adjust != "none":
            notes.append(
                f"Adjusted p-values ({adjust}) control multiplicity across the "
                f"{len(p_values_map)} tested alignment_gap intervals; rejection verdicts "
                f"require adjusted p < {level_str}."
            )

    return AlignmentBootstrapResult(
        scheme="units",
        level=level_used,
        strata=strata,
        method=method,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
        n_clusters=plan.n_clusters,
        design=result.design,
        measurement=result.measurement,
        human_coders=sample.human_coders,
        llm_coders=sample.llm_coders,
        consensus_coder=sample.consensus_coder,
        human_pairwise=human_pairwise_ivs,
        llm_human=llm_human_ivs,
        alignment_gap=alignment_gap_ivs,
        consensus=consensus_ivs,
        warnings=tuple(recorded),
        notes=tuple(notes),
        provenance=result.provenance,
        margin=checked_margin,
        test=test,
        p_adjust=adjust,
        verdicts=verdicts_map,
        p_values=p_values_map,
        adjusted_p_values=adjusted_map,
    )


# -- internal helpers -----------------------------------------------------------------


def _expand_policies(policies: tuple[str, ...]) -> list[tuple[str, str, str | None]]:
    out: list[tuple[str, str, str | None]] = []
    for policy in policies:
        if policy == "sensitivity":
            out.append(("sensitivity_pessimistic", "sensitivity", "pessimistic"))
            out.append(("sensitivity_optimistic", "sensitivity", "optimistic"))
        else:
            out.append((policy, policy, None))
    return out


def _infer_llm_panel_design(llm_ratings: Any, llm_spec: CoderSpec) -> Design | None:
    data = llm_ratings._data
    n_models = int(data["model_id"].nunique())
    n_conds = int(data["condition_id"].nunique())
    if "model_id" in llm_spec.by and n_models >= 2:
        return Design.INTER_MODEL
    if "run_id" in llm_spec.by and n_models == 1 and n_conds == 1:
        return Design.REPEATABILITY
    if "condition_id" in llm_spec.by and n_models == 1:
        return Design.PROMPT_ROBUSTNESS
    return None


def _panel_alpha(
    study: ReliabilityStudy,
    attempt_mask: npt.NDArray[np.bool_],
    *,
    coders: CoderSpec,
    design: Design,
    include_trace: bool,
    label: str,
    notes: list[str],
) -> AlphaResult | None:
    if not attempt_mask.any():
        return None
    subset = study._ratings._subset(attempt_mask)
    if len(pd.unique(coders.labels(subset))) < 2:
        return None
    from reliability_lab.study._core import ReliabilityStudy

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReliabilityWarning)
            sub = ReliabilityStudy(
                subset,
                measurement=study._distance,
                values=study._values,
                coders=coders,
                design=design,
                missing_policies=study._policies,  # type: ignore[arg-type]
                abstain_as=study._abstain_as,
                inapplicable_as=study._inapplicable_as,
                trace=study._trace if include_trace else None,
                retries=study._retries,
                units=study._units,
            )
            sub._split = study._split
            sub._split_notes = study._split_notes
            return sub.alpha()
    except (UndefinedAlphaError, DesignError) as exc:
        notes.append(f"{label} alpha is unavailable: {exc}.")
        return None


def _compute_pair_alpha(
    unit_codes: IntArray,
    value_idx: IntArray,
    is_error: npt.NDArray[np.bool_],
    pair_mask: npt.NDArray[np.bool_],
    n_units: int,
    values: tuple[Any, ...],
    distance: Distance,
    policy: str,
    variant: str | None,
) -> Any:
    pair_units = unit_codes[pair_mask]
    pair_base = value_idx[pair_mask]
    pair_err = is_error[pair_mask]

    if policy == "as_missing":
        keep = pair_base >= 0
        return compute_alpha(pair_units[keep], pair_base[keep], n_units, values, distance)

    if policy == "as_category":
        ext_values = (*values, ERROR_CATEGORY)
        codes = pair_base.copy()
        codes[pair_err] = len(values)
        keep = codes >= 0
        return compute_alpha(pair_units[keep], codes[keep], n_units, ext_values, distance)

    # sensitivity_pessimistic / sensitivity_optimistic
    base_keep = pair_base >= 0
    if not pair_err.any():
        return compute_alpha(pair_units[base_keep], pair_base[base_keep], n_units, values, distance)
    ref = compute_alpha(pair_units[base_keep], pair_base[base_keep], n_units, values, distance)
    delta2 = (
        ref.components.delta2
        if ref.components.n >= 2
        else distance.matrix(values, np.ones(len(values)))
    )
    counts = sparse.csr_array(
        (np.ones(int(base_keep.sum())), (pair_units[base_keep], pair_base[base_keep])),
        shape=(n_units, len(values)),
    )
    err_rows = np.flatnonzero(pair_err)
    unit_counts = counts[pair_units[err_rows], :]
    scores = np.asarray(unit_counts @ delta2, dtype=float)
    anchored = np.asarray(unit_counts.sum(axis=1), dtype=float).ravel() > 0
    choice = scores.argmax(axis=1) if variant == "pessimistic" else scores.argmin(axis=1)
    codes = pair_base.copy()
    codes[err_rows[anchored]] = choice[anchored]
    keep = codes >= 0
    return compute_alpha(pair_units[keep], codes[keep], n_units, values, distance)


def _numeric_scale_values(distance: Distance, values: tuple[Any, ...]) -> FloatArray | None:
    if distance.name not in _ORDERED_NUMERIC_SCALES:
        return None
    if any(isinstance(v, bool | np.bool_) for v in values):
        return None
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(arr).all():
        return None
    return arr


def _pair_mean_shift(
    unit_codes: IntArray,
    value_idx: IntArray,
    status: npt.NDArray[np.object_],
    llm_mask: npt.NDArray[np.bool_],
    ref_mask: npt.NDArray[np.bool_],
    n_units: int,
    numeric_scale: FloatArray | None,
) -> float:
    if numeric_scale is None:
        return math.nan
    obs = status == Status.OBSERVED.value
    llm_obs = llm_mask & obs
    ref_obs = ref_mask & obs
    if not llm_obs.any() or not ref_obs.any():
        return math.nan
    llm_by_unit = np.full(n_units, np.nan, dtype=float)
    ref_by_unit = np.full(n_units, np.nan, dtype=float)
    llm_by_unit[unit_codes[llm_obs]] = numeric_scale[value_idx[llm_obs]]
    ref_by_unit[unit_codes[ref_obs]] = numeric_scale[value_idx[ref_obs]]
    shared = np.isfinite(llm_by_unit) & np.isfinite(ref_by_unit)
    if not shared.any():
        return math.nan
    return float(np.mean(llm_by_unit[shared] - ref_by_unit[shared]))


def _status_confusion(
    unit_codes: IntArray,
    value_idx: IntArray,
    status: npt.NDArray[np.object_],
    llm_mask: npt.NDArray[np.bool_],
    ref_mask: npt.NDArray[np.bool_],
    values: tuple[Any, ...],
) -> pd.DataFrame:
    """Status-aware confusion matrix: rows = observed reference values, cols = values + statuses."""
    row_index = pd.Index(list(values), name="reference", dtype=object)
    n_vals = len(values)
    status_to_col = {s: n_vals + i for i, s in enumerate(_NON_OBSERVED_STATUSES)}
    all_cols: list[Any] = [*values, *_NON_OBSERVED_STATUSES]
    counts = np.zeros((n_vals, len(all_cols)), dtype=np.int64)

    llm_rows = np.flatnonzero(llm_mask)
    ref_obs_rows = np.flatnonzero(ref_mask & (status == Status.OBSERVED.value))
    if len(llm_rows) and len(ref_obs_rows):
        llm_outcome_by_unit: dict[int, int] = {}
        for r in llm_rows:
            u = int(unit_codes[r])
            st = str(status[r])
            if st == Status.OBSERVED.value:
                llm_outcome_by_unit[u] = int(value_idx[r])
            elif st in status_to_col:
                llm_outcome_by_unit[u] = status_to_col[st]
        for r in ref_obs_rows:
            u = int(unit_codes[r])
            col = llm_outcome_by_unit.get(u)
            if col is not None:
                counts[int(value_idx[r]), col] += 1

    present_extra = [i for i in range(n_vals, len(all_cols)) if int(counts[:, i].sum()) > 0]
    keep_cols = [*range(n_vals), *present_extra]
    col_index = pd.Index([all_cols[i] for i in keep_cols], dtype=object)
    return pd.DataFrame(counts[:, keep_cols], index=row_index, columns=col_index)


def _nanmean_list(vals: Sequence[float]) -> float:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return math.nan
    return float(sum(finite) / len(finite))


def _nanmean_rows(matrix: FloatArray) -> FloatArray:
    valid = ~np.isnan(matrix)
    counts = valid.sum(axis=1)
    sums = np.where(valid, matrix, 0.0).sum(axis=1)
    out = np.full(len(matrix), np.nan, dtype=float)
    ok = counts > 0
    out[ok] = sums[ok] / counts[ok]
    return out


def _make_interval(
    *,
    name: str,
    point: float,
    dist: FloatArray,
    theta_hat: float | None,
    jackknife: FloatArray | None,
    confidence: float,
    method: str,
    on_undefined: str,
) -> Interval:
    if not math.isfinite(point):
        return Interval(
            estimate=name,
            point=point,
            low=np.nan,
            high=np.nan,
            n_resamples=len(dist),
            n_failed=int(np.isnan(dist).sum()),
            undefined_reason="point estimate is undefined",
            distribution=dist,
            method_used=method,
        )
    if method == "percentile" or theta_hat is None or jackknife is None:
        return percentile_interval(name, point, dist, confidence)
    iv = bca_interval(name, point, dist, theta_hat, jackknife, confidence)
    return with_fallback(iv, confidence, on_undefined)


def _check_bootstrap_options(
    n_resamples: int,
    confidence: float,
    method: str,
    on_undefined: str,
    adjust: str,
) -> None:
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int | np.integer):
        raise DesignError(f"n_resamples must be an integer; got {n_resamples!r}")
    if n_resamples < 1:
        raise DesignError("n_resamples must be at least 1")
    if not 0 < confidence < 1:
        raise DesignError(f"confidence must be between 0 and 1; got {confidence!r}")
    if method not in METHODS:
        raise DesignError(f"method must be one of {list(METHODS)}; got {method!r}")
    if on_undefined not in ON_UNDEFINED:
        raise DesignError(f"on_undefined must be one of {list(ON_UNDEFINED)}; got {on_undefined!r}")
    if adjust not in ADJUST_METHODS:
        raise DesignError(f"adjust must be one of {list(ADJUST_METHODS)}; got {adjust!r}")


def _check_test(margin: float | None, test: str | None) -> float | None:
    if test is None and margin is None:
        return None
    if test is None or margin is None:
        raise DesignError(
            "margin and test go together: pass test='non_inferiority' or 'equivalence' "
            "with margin, the largest difference in alpha that does not matter"
        )
    if test not in TESTS:
        raise DesignError(f"test must be one of {list(TESTS)}; got {test!r}")
    if (
        isinstance(margin, bool)
        or not isinstance(margin, int | float | np.floating | np.integer)
        or not math.isfinite(margin)
        or margin <= 0
    ):
        raise DesignError(f"margin must be a finite number above 0; got {margin!r}")
    return float(margin)


def _resolve_level(sample: _AlignmentSample, level: str | None) -> tuple[str, str | None]:
    if level is None:
        return ("group" if sample.unit_groups is not None else "unit"), None
    if level not in LEVELS:
        raise DesignError(f"level must be one of {list(LEVELS)}; got {level!r}")
    if level == "group" and sample.unit_groups is None:
        raise DesignError("level='group' needs group_id declared in RatingFrame.from_long")
    if level == "unit" and sample.unit_groups is not None:
        return level, (
            "groups are declared but units are resampled one by one; units of one group are "
            "not independent, so intervals may be too narrow"
        )
    return level, None


def _interval_warnings(
    intervals: Mapping[str, Interval], n_resamples: int
) -> list[RecordedWarning]:
    found: list[RecordedWarning] = []
    failed = {name: i.n_failed for name, i in intervals.items() if i.n_failed}
    if failed:
        counts = ", ".join(f"{name} {count}" for name, count in failed.items())
        found.append(
            emit(
                BootstrapWarning,
                f"undefined replicates were counted and left out of the intervals ({counts}, "
                f"of {n_resamples} each)",
                stacklevel=4,
            )
        )
    for name, interval in intervals.items():
        if interval.fallback_reason:
            cause = interval.fallback_reason.removeprefix("the BCa interval is undefined: ")
            found.append(
                emit(
                    BootstrapWarning,
                    f"no BCa interval for {name} ({cause}); the percentile interval over the "
                    "defined replicates is reported instead, as on_undefined='percentile' asks",
                    stacklevel=4,
                )
            )
        if interval.undefined_reason:
            advice = (
                "; method='percentile' or on_undefined='percentile' gives an interval from "
                "the defined replicates"
                if "BCa" in interval.undefined_reason
                else ""
            )
            found.append(
                emit(
                    BootstrapWarning,
                    f"no interval for {name}: {interval.undefined_reason}{advice}",
                    stacklevel=4,
                )
            )
    return found


def _interval_row(
    quantity: str, estimate: str, llm_coder: str | None, iv: Interval
) -> dict[str, Any]:
    return {
        "quantity": quantity,
        "estimate": estimate,
        "llm_coder": llm_coder,
        "point": iv.point,
        "low": iv.low,
        "high": iv.high,
        "n_resamples": iv.n_resamples,
        "n_failed": iv.n_failed,
        "undefined_reason": iv.undefined_reason,
        "method_used": iv.method_used,
        "fallback_reason": iv.fallback_reason,
    }


def _nested_interval_dict(
    mapping: Mapping[tuple[str, str], Interval], include_distribution: bool
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for (est, llm), iv in mapping.items():
        out.setdefault(est, {})[llm] = iv.to_dict(include_distribution)
    return out


def _nested_scalar_dict(mapping: Mapping[tuple[str, str], Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for (est, llm), val in mapping.items():
        out.setdefault(est, {})[llm] = val
    return out


def _confusion_dict(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "reference_values": [_plain(v) for v in frame.index],
        "llm_outcomes": [_plain(c) for c in frame.columns],
        "counts": frame.to_numpy().tolist(),
    }


def _stack_confusion(confusions: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for llm, frame in confusions.items():
        arr = frame.to_numpy()
        for r_i, ref_val in enumerate(frame.index):
            for c_i, col_val in enumerate(frame.columns):
                rows.append(
                    {
                        "llm_coder": llm,
                        "reference": ref_val,
                        "llm_outcome": col_val,
                        "count": int(arr[r_i, c_i]),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["llm_coder", "reference", "llm_outcome", "count"])
    return pd.DataFrame(rows)


def _warning_dicts(warns: tuple[RecordedWarning, ...]) -> list[dict[str, str]]:
    return [{"category": w.category, "message": w.message} for w in warns]


def _append_warnings_and_notes(
    lines: list[str], warns: tuple[RecordedWarning, ...], notes: tuple[str, ...]
) -> None:
    if warns:
        lines.append("\nWarnings")
        lines.extend(f"  - {w.category}: {w.message}" for w in warns)
    if notes:
        lines.append("\nNotes")
        lines.extend(f"  - {n}" for n in notes)


# -- self-contained HTML display helpers ----------------------------------------------

_CARD_STYLE = (
    "font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
    "border:1px solid rgba(128,128,128,0.3);border-radius:8px;padding:12px 14px;"
    "margin:6px 0;font-size:13px;line-height:1.4;"
)
_TABLE_STYLE = (
    "border-collapse:collapse;width:100%;margin-top:8px;font-size:12px;"
    "font-variant-numeric:tabular-nums;"
)
_CELL_STYLE = "border-bottom:1px solid rgba(128,128,128,0.2);padding:4px 8px;text-align:left;"
_BADGE_STYLE = (
    "display:inline-block;padding:2px 7px;margin:2px 4px 2px 0;border-radius:4px;"
    "border:1px solid rgba(128,128,128,0.3);font-size:11px;"
)


def _svg_interval_bar(
    point: float,
    low: float,
    high: float,
    *,
    vmin: float = -1.0,
    vmax: float = 1.0,
    ref: float | None = None,
    width: int = 120,
    height: int = 16,
) -> str:
    span = vmax - vmin
    if span <= 0 or not math.isfinite(span):
        return ""

    def _x(val: float) -> float:
        clamped = min(1.0, max(0.0, (val - vmin) / span))
        return 4.0 + clamped * (width - 8.0)

    mid_y = height / 2.0
    parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="interval">',
        f'<line x1="4" y1="{mid_y:.1f}" x2="{width - 4}" y2="{mid_y:.1f}" '
        'stroke="currentColor" stroke-opacity="0.2" stroke-width="1"/>',
    ]
    if ref is not None and math.isfinite(ref) and vmin <= ref <= vmax:
        rx = _x(ref)
        parts.append(
            f'<line x1="{rx:.1f}" y1="2" x2="{rx:.1f}" y2="{height - 2}" '
            'stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="2,2" stroke-width="1"/>'
        )
    if math.isfinite(low) and math.isfinite(high):
        x1, x2 = _x(min(low, high)), _x(max(low, high))
        parts.append(
            f'<line x1="{x1:.1f}" y1="{mid_y:.1f}" x2="{x2:.1f}" y2="{mid_y:.1f}" '
            'stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>'
        )
    if math.isfinite(point):
        px = _x(point)
        parts.append(f'<circle cx="{px:.1f}" cy="{mid_y:.1f}" r="3" fill="currentColor"/>')
    parts.append("</svg>")
    return "".join(parts)


def _df_to_html(
    frame: pd.DataFrame, *, max_rows: int = 30, svg_bars: Mapping[int, str] | None = None
) -> str:
    if frame.empty:
        return "<p><em>(empty)</em></p>"
    shown = frame.head(max_rows)
    headers = "".join(
        f'<th style="{_CELL_STYLE}">{html.escape(str(c), quote=True)}</th>' for c in shown.columns
    )
    if svg_bars is not None:
        headers += f'<th style="{_CELL_STYLE}">interval</th>'
    body_rows: list[str] = []
    for row_pos, (_, row) in enumerate(shown.iterrows()):
        cells: list[str] = []
        for col in shown.columns:
            val = row[col]
            if val is None or val is pd.NA or val is pd.NaT:
                text = ""
            elif isinstance(val, float | np.floating):
                fval = float(val)
                text = "nan" if math.isnan(fval) else f"{fval:.4f}"
            else:
                text = _fmt_any(val)
            cells.append(f'<td style="{_CELL_STYLE}">{html.escape(text, quote=True)}</td>')
        if svg_bars is not None:
            cells.append(f'<td style="{_CELL_STYLE}">{svg_bars.get(row_pos, "")}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    trunc = (
        f"<p><em>Showing {max_rows} of {len(frame)} rows.</em></p>" if len(frame) > max_rows else ""
    )
    return (
        f'<table style="{_TABLE_STYLE}"><thead><tr>{headers}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table>{trunc}"
    )


def _html_card(
    *,
    title: str,
    subtitle: str = "",
    badges: Sequence[tuple[str, str]] = (),
    table_html: str = "",
    extra_html: str = "",
    warnings: Iterable[RecordedWarning] = (),
    notes: Sequence[str] = (),
) -> str:
    parts = [
        f'<div class="rl-card" style="{_CARD_STYLE}">',
        f'<div style="font-weight:600;font-size:14px;">{html.escape(title, quote=True)}</div>',
    ]
    if subtitle:
        parts.append(
            f'<div style="opacity:0.75;font-size:12px;margin-bottom:6px;">'
            f"{html.escape(subtitle, quote=True)}</div>"
        )
    if badges:
        badge_html = "".join(
            f'<span style="{_BADGE_STYLE}"><strong>{html.escape(k, quote=True)}:</strong> '
            f"{html.escape(v, quote=True)}</span>"
            for k, v in badges
        )
        parts.append(f'<div style="margin-bottom:6px;">{badge_html}</div>')
    if table_html:
        parts.append(table_html)
    if extra_html:
        parts.append(extra_html)
    warn_list = list(warnings)
    if warn_list:
        items = "".join(
            f"<li><strong>{html.escape(w.category, quote=True)}:</strong> "
            f"{html.escape(w.message, quote=True)}</li>"
            for w in warn_list
        )
        parts.append(
            f'<details style="margin-top:8px;"><summary>Warnings ({len(warn_list)})</summary>'
            f"<ul>{items}</ul></details>"
        )
    if notes:
        items = "".join(f"<li>{html.escape(n, quote=True)}</li>" for n in notes)
        parts.append(
            f'<details style="margin-top:6px;"><summary>Notes ({len(notes)})</summary>'
            f"<ul>{items}</ul></details>"
        )
    parts.append("</div>")
    return "".join(parts)


__all__ = [
    "AlignmentBootstrapResult",
    "AlignmentResult",
    "run_alignment",
]
