"""LLM judge agreement, order-swap, family-alpha, length-bias, and self-enhancement diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from reliability_lab.alpha import Distance, compute_alpha
from reliability_lab.data import _is_missing, _plain
from reliability_lab.exceptions import UndefinedAlphaError
from reliability_lab.llm.sidecars import Z95, UnitSidecar
from reliability_lab.report import Diagnostic

IntArray = npt.NDArray[np.intp]

# -- diagnostics ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CodedRatings:
    """One value code per unit and coder (-1 when missing), as a units x coders matrix."""

    matrix: IntArray
    unit_labels: npt.NDArray[np.object_]
    coder_names: npt.NDArray[np.object_]
    values: tuple[Any, ...]

    @classmethod
    def build(
        cls,
        unit_idx: IntArray,
        coder_idx: IntArray,
        value_idx: IntArray,
        unit_labels: npt.NDArray[np.object_],
        coder_names: npt.NDArray[np.object_],
        values: tuple[Any, ...],
    ) -> CodedRatings:
        matrix = np.full((len(unit_labels), len(coder_names)), -1, dtype=np.intp)
        matrix[unit_idx, coder_idx] = value_idx
        return cls(matrix, unit_labels, coder_names, values)


def coder_agreement(coded: CodedRatings) -> Diagnostic:
    """Exact agreement between every pair of coders on the units both rated."""
    rows = []
    m = coded.matrix
    for i, j in combinations(range(len(coded.coder_names)), 2):
        shared = (m[:, i] >= 0) & (m[:, j] >= 0)
        n = int(shared.sum())
        agree = float((m[shared, i] == m[shared, j]).mean()) if n else math.nan
        rows.append(
            {
                "coder_a": coded.coder_names[i],
                "coder_b": coded.coder_names[j],
                "shared_units": n,
                "exact_agreement": agree,
            }
        )
    table = pd.DataFrame(rows, columns=["coder_a", "coder_b", "shared_units", "exact_agreement"])
    defined = table["exact_agreement"].dropna()
    return Diagnostic(
        "coder_agreement",
        {
            "pairs": len(table),
            "mean_exact_agreement": float(defined.mean()) if len(defined) else math.nan,
            "min_exact_agreement": float(defined.min()) if len(defined) else math.nan,
        },
        table,
        ("Exact agreement is the share of shared units where two coders give the same value.",),
    )


def run_agreement(coded: CodedRatings, deterministic: bool | None) -> Diagnostic:
    """For repeated runs: how many units get the same value in every run."""
    m = coded.matrix
    runs = (m >= 0).sum(axis=1)
    if m.shape[1] == 0:
        distinct = np.zeros(len(m), dtype=np.intp)
    else:
        sorted_m = np.sort(m, axis=1)
        transitions = (
            (sorted_m[:, 1:] >= 0) & (sorted_m[:, :-1] >= 0) & (sorted_m[:, 1:] != sorted_m[:, :-1])
        ).sum(axis=1)
        distinct = (runs > 0).astype(np.intp) + transitions
    eligible = runs >= 2
    unanimous = eligible & (distinct == 1)
    n_eligible = int(eligible.sum())
    disagreeing = int((eligible & (distinct > 1)).sum())
    table = pd.DataFrame(
        {
            "unit_id": coded.unit_labels,
            "runs": runs,
            "distinct_values": distinct,
            "unanimous": unanimous,
        }
    )
    notes = ["A unit is unanimous when every run gave it the same value."]
    if deterministic and disagreeing:
        notes.append(
            f"Runs disagree on {disagreeing} units although the configuration is declared "
            "deterministic."
        )
    return Diagnostic(
        "run_agreement",
        {
            "units_with_two_or_more_runs": n_eligible,
            "unanimous_share": int(unanimous.sum()) / n_eligible if n_eligible else math.nan,
            "units_with_disagreement": disagreeing,
        },
        table[eligible].reset_index(drop=True),
        tuple(notes),
    )


def order_swap(coded: CodedRatings, orders: Mapping[Any, tuple[str, ...]]) -> Diagnostic:
    """Order robustness for pairwise judgments: flips under a swap, and position bias.

    ``orders`` maps each coder to its candidate order. Values are labels naming the
    winning candidate (or a non-candidate label such as a tie). The reversal rate
    counts units where one order picks one candidate and the other order picks
    another. Position bias is the share of decisive judgments won by the candidate
    shown first; 0.5 means no bias.
    """
    m = coded.matrix
    labels = np.array([str(v) for v in coded.values], dtype=object)
    names = list(coded.coder_names)
    candidates = set(next(iter(orders.values())))
    decisive_code = np.array([label in candidates for label in labels])

    compared = differ = reversed_ = 0
    for i, j in combinations(range(len(names)), 2):
        if orders[names[i]] == orders[names[j]]:
            continue
        shared = (m[:, i] >= 0) & (m[:, j] >= 0)
        a, b = m[shared, i], m[shared, j]
        compared += int(shared.sum())
        differ += int((a != b).sum())
        reversed_ += int(((a != b) & decisive_code[a] & decisive_code[b]).sum())

    n_units = m.shape[0]
    unit_decisive = np.zeros(n_units, dtype=np.intp)
    unit_wins = np.zeros(n_units, dtype=np.intp)
    rows = []
    for k, name in enumerate(names):
        column = m[:, k]
        obs_mask = column >= 0
        dec_mask = np.zeros(n_units, dtype=bool)
        dec_mask[obs_mask] = decisive_code[column[obs_mask]]
        first = orders[name][0]
        win_mask = np.zeros(n_units, dtype=bool)
        win_mask[dec_mask] = labels[column[dec_mask]] == first
        unit_decisive += dec_mask.astype(np.intp)
        unit_wins += win_mask.astype(np.intp)
        rows.append(
            _bias_row(name, ",".join(orders[name]), int(dec_mask.sum()), int(win_mask.sum()))
        )
    pooled_dec = int(unit_decisive.sum())
    pooled_wins = int(unit_wins.sum())
    p_share, p_low, p_high = _clustered_wilson(unit_wins, unit_decisive, allow_deflation=True)
    pooled = {
        "coder": "pooled",
        "candidate_order": "",
        "decisive": pooled_dec,
        "first_wins": pooled_wins,
        "share": p_share,
        "wilson_low": p_low,
        "wilson_high": p_high,
    }
    table = pd.DataFrame([*rows, pooled])
    return Diagnostic(
        "order_swap",
        {
            "units_compared": compared,
            "disagreement_rate": differ / compared if compared else math.nan,
            "reversal_rate": reversed_ / compared if compared else math.nan,
            "p_first_shown_wins": pooled["share"],
            "p_first_shown_wins_low": pooled["wilson_low"],
            "p_first_shown_wins_high": pooled["wilson_high"],
            "decisive_judgments": pooled["decisive"],
        },
        table,
        (
            "Units are compared across conditions with different candidate orders. A reversal "
            "is a different winning candidate; a disagreement also counts changes to or from "
            "a non-candidate label such as a tie.",
            "P(first shown wins) is over decisive judgments, with a unit-clustered 95% Wilson "
            "interval accounting for paired counterbalanced orders on the same unit; 0.5 "
            "means no position bias. Labels are taken to name the winning candidate, not its "
            "position.",
        ),
    )


def _bias_row(coder: Any, order: str, n: int, wins: int) -> dict[str, Any]:
    share, low, high = wilson(wins, n)
    return {
        "coder": coder,
        "candidate_order": order,
        "decisive": n,
        "first_wins": wins,
        "share": share,
        "wilson_low": low,
        "wilson_high": high,
    }


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float, float]:
    """Proportion with its Wilson score interval (NaN when n = 0)."""
    if n == 0:
        return math.nan, math.nan, math.nan
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half


def _wilson_neff(p: float, n_eff: float, z: float = Z95) -> tuple[float, float, float]:
    """Wilson score interval for proportion ``p`` at effective sample size ``n_eff``."""
    if not math.isfinite(p) or not math.isfinite(n_eff) or n_eff <= 0.0:
        return math.nan, math.nan, math.nan
    z2 = z * z
    denom = 1.0 + z2 / n_eff
    centre = (p + z2 / (2.0 * n_eff)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n_eff + z2 / (4.0 * n_eff * n_eff))) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def _clustered_wilson(
    unit_wins: npt.NDArray[np.intp],
    unit_decisive: npt.NDArray[np.intp],
    *,
    allow_deflation: bool = False,
    z: float = Z95,
) -> tuple[float, float, float]:
    """Unit-clustered Rao-Scott Wilson score interval for a pooled proportion.

    Reduces identically to :func:`wilson` when every active unit has at most one
    decisive observation. With ``allow_deflation=False`` (default), the design effect
    is clamped to ``>= 1.0``; with ``allow_deflation=True`` (paired order-swap),
    negative within-unit correlation from counterbalanced orders is preserved.
    """
    active = unit_decisive > 0
    g = int(active.sum())
    if g == 0:
        return math.nan, math.nan, math.nan
    total_n = int(unit_decisive[active].sum())
    total_y = int(unit_wins[active].sum())
    if bool((unit_decisive[active] == 1).all()):
        return wilson(total_y, total_n, z=z)

    y = unit_wins[active].astype(np.float64)
    n = unit_decisive[active].astype(np.float64)
    p = total_y / total_n
    if g == 1 or p <= 0.0 or p >= 1.0:
        n_kish = float(total_n * total_n) / float(np.sum(n * n))
        return _wilson_neff(p, n_kish, z=z)

    resid = y - p * n
    var_cluster = (g / (g - 1.0)) * float(np.sum(resid * resid)) / float(total_n * total_n)
    var_iid = p * (1.0 - p) / float(total_n)
    if allow_deflation:
        if var_cluster <= 0.0:
            return p, p, p
        deff = var_cluster / var_iid
    else:
        deff = max(1.0, var_cluster / var_iid)
    n_eff = float(total_n) / deff
    if not math.isfinite(n_eff):
        return p, p, p
    return _wilson_neff(p, n_eff, z=z)


def family_alpha(
    coded: CodedRatings,
    families: Mapping[Any, Any],
    distance: Distance,
) -> Diagnostic | None:
    """Within- and between-family pairwise alpha for ``inter_model`` designs."""
    m = coded.matrix
    names = list(coded.coder_names)
    pairs: list[dict[str, Any]] = []
    for i, j in combinations(range(len(names)), 2):
        fam_a = families.get(names[i])
        fam_b = families.get(names[j])
        if _is_missing(fam_a) or _is_missing(fam_b):
            continue
        col_i = m[:, i]
        col_j = m[:, j]
        shared = (col_i >= 0) & (col_j >= 0)
        n_shared = int(shared.sum())
        agree = float((col_i[shared] == col_j[shared]).mean()) if n_shared else math.nan
        valid_i = col_i >= 0
        valid_j = col_j >= 0
        unit_idx = np.concatenate([np.flatnonzero(valid_i), np.flatnonzero(valid_j)]).astype(
            np.intp
        )
        val_idx = np.concatenate([col_i[valid_i], col_j[valid_j]]).astype(np.intp)
        try:
            comp = compute_alpha(unit_idx, val_idx, len(coded.unit_labels), coded.values, distance)
            alpha_ij = float(comp.components.alpha)
        except UndefinedAlphaError:
            alpha_ij = math.nan
        relation = "within" if fam_a == fam_b else "between"
        pairs.append(
            {
                "coder_a": names[i],
                "coder_b": names[j],
                "family_a": _plain(fam_a),
                "family_b": _plain(fam_b),
                "relation": relation,
                "shared_units": n_shared,
                "exact_agreement": agree,
                "alpha": alpha_ij,
            }
        )
    if not pairs:
        return None
    table = pd.DataFrame(pairs)
    within_vals = table.loc[table["relation"] == "within", "alpha"].dropna()
    between_vals = table.loc[table["relation"] == "between", "alpha"].dropna()
    within_mean = float(within_vals.mean()) if len(within_vals) else math.nan
    between_mean = float(between_vals.mean()) if len(between_vals) else math.nan
    gap = (
        within_mean - between_mean
        if math.isfinite(within_mean) and math.isfinite(between_mean)
        else math.nan
    )
    distinct_families = {fam for c in names if not _is_missing(fam := families.get(c))}
    return Diagnostic(
        name="family_alpha",
        values={
            "n_families": len(distinct_families),
            "within_pairs": len(within_vals),
            "between_pairs": len(between_vals),
            "within_family_alpha": within_mean,
            "between_family_alpha": between_mean,
            "family_gap": gap,
        },
        table=table,
        notes=(
            "Pairwise two-coder alphas grouped by whether the two models share model_family.",
            "Higher within-family alpha than between-family alpha indicates correlated "
            "same-family errors.",
        ),
    )


def _spearman_safe(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Spearman rank correlation and p-value, or (nan, nan) for constant/short inputs."""
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan, math.nan
    res = stats.spearmanr(x, y)
    r = float(res.statistic)
    p = float(res.pvalue)
    return (r, p) if math.isfinite(r) and math.isfinite(p) else (math.nan, math.nan)


def _ordered_scores(values: tuple[Any, ...], distance: Distance) -> npt.NDArray[np.float64] | None:
    """Numeric rank/value score per domain index for ordered/numeric measurements."""
    if distance.name == "nominal" or distance.name.startswith("circular"):
        return None
    is_num = all(
        isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool | np.bool_)
        for v in values
    )
    if is_num and distance.name != "ordinal":
        return np.array([float(v) for v in values], dtype=float)
    return np.arange(len(values), dtype=float)


def _pairwise_candidates(
    values: tuple[Any, ...],
    orders: Mapping[Any, tuple[str, ...]] | None,
) -> tuple[str, str] | None:
    """Identify the two candidate labels (label_a, label_b) for a pairwise study."""
    str_values = [str(v) for v in values]
    value_set = set(str_values)
    if "A" in value_set and "B" in value_set:
        return ("A", "B")
    if orders:
        first_order = next(iter(orders.values()))
        if len(first_order) == 2 and set(first_order) <= value_set:
            return (first_order[0], first_order[1])
    if len(values) >= 2:
        return (str_values[0], str_values[-1])
    return None


def length_bias(
    coded: CodedRatings,
    units: UnitSidecar,
    distance: Distance,
    orders: Mapping[Any, tuple[str, ...]] | None = None,
) -> Diagnostic | None:
    """Length-bias diagnostic from unit length covariates (pointwise or pairwise)."""
    m = coded.matrix
    unit_labels = [_plain(u) for u in coded.unit_labels]
    names = list(coded.coder_names)
    caveat = (
        "A correlation with length describes the data and is not proof of bias on its own, "
        "because longer responses can differ in quality; a causal claim needs pairs matched "
        "on length."
    )

    if "length" in units.fields:
        score_map = _ordered_scores(coded.values, distance)
        if score_map is None:
            return None
        aligned = units._data.reindex(unit_labels)
        lengths = pd.to_numeric(aligned["length"], errors="coerce").to_numpy(dtype=float)
        rows: list[dict[str, Any]] = []
        for k, name in enumerate(names):
            obs = (m[:, k] >= 0) & np.isfinite(lengths)
            r, p = _spearman_safe(lengths[obs], score_map[m[obs, k]])
            rows.append({"coder": name, "n_units": int(obs.sum()), "spearman_r": r, "p_value": p})
        # Pooled: correlate unit mean score across observed coders with unit length.
        rated_mask = m >= 0
        counts = rated_mask.sum(axis=1)
        valid_u = (counts > 0) & np.isfinite(lengths)
        unit_sums = np.where(rated_mask, score_map[np.maximum(m, 0)], 0.0).sum(axis=1)
        mean_scores = np.where(counts > 0, unit_sums / np.maximum(counts, 1), math.nan)
        pooled_r, pooled_p = _spearman_safe(lengths[valid_u], mean_scores[valid_u])
        coder_rs = [row["spearman_r"] for row in rows if math.isfinite(row["spearman_r"])]
        mean_coder_r = float(np.mean(coder_rs)) if coder_rs else math.nan
        table = pd.DataFrame(rows)
        return Diagnostic(
            name="length_bias",
            values={
                "mode": "pointwise",
                "n_units": int(valid_u.sum()),
                "spearman_r": pooled_r,
                "p_value": pooled_p,
                "mean_coder_spearman_r": mean_coder_r,
            },
            table=table,
            notes=(
                "Spearman rank correlation between response length and judgment score (pooled "
                "uses per-unit mean rating).",
                caveat,
            ),
        )

    if "length_a" in units.fields and "length_b" in units.fields:
        candidates = _pairwise_candidates(coded.values, orders)
        if candidates is None:
            return None
        label_a, label_b = candidates
        str_values = [str(v) for v in coded.values]
        pref = np.zeros(len(coded.values), dtype=float)
        idx_a = [i for i, lbl in enumerate(str_values) if lbl == label_a]
        idx_b = [i for i, lbl in enumerate(str_values) if lbl == label_b]
        for idx in idx_a:
            pref[idx] = 1.0
        for idx in idx_b:
            pref[idx] = -1.0
        decisive_mask_code = pref != 0.0

        aligned = units._data.reindex(unit_labels)
        len_a = pd.to_numeric(aligned["length_a"], errors="coerce").to_numpy(dtype=float)
        len_b = pd.to_numeric(aligned["length_b"], errors="coerce").to_numpy(dtype=float)
        diff_len = len_a - len_b
        has_len = np.isfinite(diff_len)

        n_units = len(unit_labels)
        unit_decisive = np.zeros(n_units, dtype=np.intp)
        unit_wins = np.zeros(n_units, dtype=np.intp)
        rows = []
        for k, name in enumerate(names):
            obs = (m[:, k] >= 0) & has_len
            r, p = _spearman_safe(diff_len[obs], pref[m[obs, k]])
            dec = obs & decisive_mask_code[np.maximum(m[:, k], 0)] & (diff_len != 0.0)
            n_dec = int(dec.sum())
            longer_is_a = diff_len[dec] > 0.0
            picked_a = pref[m[dec, k]] > 0.0
            win_on_dec = longer_is_a == picked_a
            wins = int(win_on_dec.sum())
            unit_decisive[dec] += 1
            unit_wins[np.flatnonzero(dec)[win_on_dec]] += 1
            share, low, high = wilson(wins, n_dec)
            rows.append(
                {
                    "coder": name,
                    "n_units": int(obs.sum()),
                    "spearman_r": r,
                    "p_value": p,
                    "decisive_with_length_diff": n_dec,
                    "longer_wins": wins,
                    "longer_wins_share": share,
                    "wilson_low": low,
                    "wilson_high": high,
                }
            )

        rated_mask = m >= 0
        counts = rated_mask.sum(axis=1)
        valid_u = (counts > 0) & has_len
        unit_sums = np.where(rated_mask, pref[np.maximum(m, 0)], 0.0).sum(axis=1)
        mean_pref = np.where(counts > 0, unit_sums / np.maximum(counts, 1), math.nan)
        pooled_r, pooled_p = _spearman_safe(diff_len[valid_u], mean_pref[valid_u])
        total_decisive_diff = int(unit_decisive.sum())
        pooled_share, pooled_low, pooled_high = _clustered_wilson(
            unit_wins, unit_decisive, allow_deflation=False
        )

        diag_values: dict[str, Any] = {
            "mode": "pairwise",
            "candidate_a": label_a,
            "candidate_b": label_b,
            "n_units": int(valid_u.sum()),
            "spearman_r": pooled_r,
            "p_value": pooled_p,
            "decisive_with_length_diff": total_decisive_diff,
            "longer_wins_share": pooled_share,
            "wilson_low": pooled_low,
            "wilson_high": pooled_high,
        }
        if orders:
            consistent_n = 0
            consistent_longer = 0
            for u_idx in range(len(unit_labels)):
                if not has_len[u_idx] or diff_len[u_idx] == 0.0:
                    continue
                order_picks: dict[tuple[str, ...], int] = {}
                consistent = True
                for k, cname in enumerate(names):
                    code = int(m[u_idx, k])
                    if code < 0 or not decisive_mask_code[code]:
                        continue
                    order_picks.setdefault(orders[cname], code)
                    if order_picks[orders[cname]] != code:
                        consistent = False
                if not consistent or len(order_picks) < 2:
                    continue
                unique_codes = set(order_picks.values())
                if len(unique_codes) == 1:
                    consistent_n += 1
                    picked_code = next(iter(unique_codes))
                    if (diff_len[u_idx] > 0.0) == (pref[picked_code] > 0.0):
                        consistent_longer += 1
            c_share, c_low, c_high = wilson(consistent_longer, consistent_n)
            diag_values.update(
                {
                    "consistent_units_with_length_diff": consistent_n,
                    "consistent_longer_wins": consistent_longer,
                    "consistent_longer_wins_share": c_share,
                    "consistent_wilson_low": c_low,
                    "consistent_wilson_high": c_high,
                }
            )

        return Diagnostic(
            name="length_bias",
            values=diag_values,
            table=pd.DataFrame(rows),
            notes=(
                "Spearman rank correlation between (length_a - length_b) and preference (+1 for "
                f"{label_a!r}, -1 for {label_b!r}), plus the longer-candidate win share (0.5 "
                "means no length preference).",
                caveat,
            ),
        )
    return None


def self_enhancement(
    coded: CodedRatings,
    units: UnitSidecar,
    families: Mapping[Any, Any],
    distance: Distance,
    orders: Mapping[Any, tuple[str, ...]] | None = None,
) -> Diagnostic | None:
    """Self-enhancement diagnostic: judge preference for outputs from its own model_family."""
    m = coded.matrix
    unit_labels = [_plain(u) for u in coded.unit_labels]
    names = list(coded.coder_names)

    if "output_family" in units.fields:
        score_map = _ordered_scores(coded.values, distance)
        if score_map is None:
            return None
        aligned = units._data.reindex(unit_labels)
        out_fams_arr = aligned["output_family"].to_numpy(dtype=object)
        out_valid = np.array([not _is_missing(v) for v in out_fams_arr], dtype=bool)
        rows: list[dict[str, Any]] = []
        all_own: list[npt.NDArray[np.float64]] = []
        all_other: list[npt.NDArray[np.float64]] = []
        for k, name in enumerate(names):
            judge_fam = families.get(name)
            if _is_missing(judge_fam):
                continue
            obs = (m[:, k] >= 0) & out_valid
            if not obs.any():
                continue
            scores = score_map[m[obs, k]]
            is_own = out_fams_arr[obs] == judge_fam
            own_arr = scores[is_own]
            other_arr = scores[~is_own]
            own_mean = float(np.mean(own_arr)) if len(own_arr) else math.nan
            other_mean = float(np.mean(other_arr)) if len(other_arr) else math.nan
            shift = (
                own_mean - other_mean
                if math.isfinite(own_mean) and math.isfinite(other_mean)
                else math.nan
            )
            all_own.append(own_arr)
            all_other.append(other_arr)
            rows.append(
                {
                    "coder": name,
                    "judge_family": _plain(judge_fam),
                    "own_ratings": len(own_arr),
                    "other_ratings": len(other_arr),
                    "own_mean": own_mean,
                    "other_mean": other_mean,
                    "mean_shift": shift,
                }
            )
        if not rows:
            return None
        pooled_own = np.concatenate(all_own) if all_own else np.empty(0, dtype=float)
        pooled_other = np.concatenate(all_other) if all_other else np.empty(0, dtype=float)
        own_p = float(np.mean(pooled_own)) if len(pooled_own) else math.nan
        other_p = float(np.mean(pooled_other)) if len(pooled_other) else math.nan
        shift_p = own_p - other_p if math.isfinite(own_p) and math.isfinite(other_p) else math.nan
        return Diagnostic(
            name="self_enhancement",
            values={
                "mode": "pointwise",
                "own_ratings": len(pooled_own),
                "other_ratings": len(pooled_other),
                "own_mean": own_p,
                "other_mean": other_p,
                "mean_shift": shift_p,
            },
            table=pd.DataFrame(rows),
            notes=(
                "Difference in mean score (own_family - other_family) comparing outputs generated "
                "by the judge's model_family against outputs from other families.",
            ),
        )

    if "output_family_a" in units.fields and "output_family_b" in units.fields:
        candidates = _pairwise_candidates(coded.values, orders)
        if candidates is None:
            return None
        label_a, label_b = candidates
        str_values = [str(v) for v in coded.values]
        codes_a = {i for i, lbl in enumerate(str_values) if lbl == label_a}
        codes_b = {i for i, lbl in enumerate(str_values) if lbl == label_b}

        aligned = units._data.reindex(unit_labels)
        fam_a = aligned["output_family_a"].tolist()
        fam_b = aligned["output_family_b"].tolist()
        rows = []
        unit_decisive = np.zeros(len(unit_labels), dtype=np.intp)
        unit_wins = np.zeros(len(unit_labels), dtype=np.intp)
        for k, name in enumerate(names):
            judge_fam = families.get(name)
            if _is_missing(judge_fam):
                continue
            dec = 0
            own = 0
            for u_idx in range(len(unit_labels)):
                fa, fb = fam_a[u_idx], fam_b[u_idx]
                if _is_missing(fa) or _is_missing(fb):
                    continue
                if (fa == judge_fam) == (fb == judge_fam):
                    continue  # neither or both belong to the judge's family
                code = int(m[u_idx, k])
                if code in codes_a:
                    dec += 1
                    unit_decisive[u_idx] += 1
                    if fa == judge_fam:
                        own += 1
                        unit_wins[u_idx] += 1
                elif code in codes_b:
                    dec += 1
                    unit_decisive[u_idx] += 1
                    if fb == judge_fam:
                        own += 1
                        unit_wins[u_idx] += 1
            share, low, high = wilson(own, dec)
            rows.append(
                {
                    "coder": name,
                    "judge_family": _plain(judge_fam),
                    "decisive": dec,
                    "own_family_wins": own,
                    "own_family_win_share": share,
                    "wilson_low": low,
                    "wilson_high": high,
                }
            )
        if not rows:
            return None
        total_dec = int(unit_decisive.sum())
        total_own = int(unit_wins.sum())
        p_share, p_low, p_high = _clustered_wilson(unit_wins, unit_decisive, allow_deflation=False)
        diag_values: dict[str, Any] = {
            "mode": "pairwise",
            "decisive": total_dec,
            "own_family_wins": total_own,
            "own_family_win_share": p_share,
            "wilson_low": p_low,
            "wilson_high": p_high,
        }
        if orders:
            # Order-consistent own-family wins when all orders of the same judge family agree.
            c_dec = 0
            c_own = 0
            judges_present = {
                families.get(cname) for cname in names if not _is_missing(families.get(cname))
            }
            if len(judges_present) == 1:
                jfam = next(iter(judges_present))
                for u_idx in range(len(unit_labels)):
                    fa, fb = fam_a[u_idx], fam_b[u_idx]
                    if _is_missing(fa) or _is_missing(fb):
                        continue
                    if (fa == jfam) == (fb == jfam):
                        continue
                    picked: set[int] = set()
                    for k in range(len(names)):
                        code = int(m[u_idx, k])
                        if code in codes_a or code in codes_b:
                            picked.add(code)
                    if len(picked) == 1:
                        code = next(iter(picked))
                        c_dec += 1
                        if (code in codes_a and fa == jfam) or (code in codes_b and fb == jfam):
                            c_own += 1
            cs, cl, ch = wilson(c_own, c_dec)
            diag_values.update(
                {
                    "consistent_decisive": c_dec,
                    "consistent_own_family_wins": c_own,
                    "consistent_own_family_win_share": cs,
                    "consistent_wilson_low": cl,
                    "consistent_wilson_high": ch,
                }
            )
        return Diagnostic(
            name="self_enhancement",
            values=diag_values,
            table=pd.DataFrame(rows),
            notes=(
                "Share of decisive head-to-head judgments where one candidate comes from the "
                "judge's model_family and wins (0.5 means no self-family preference).",
            ),
        )
    return None


__all__ = [
    "CodedRatings",
    "coder_agreement",
    "family_alpha",
    "length_bias",
    "order_swap",
    "run_agreement",
    "self_enhancement",
    "wilson",
]
