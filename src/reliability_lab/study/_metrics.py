"""Companion metric evaluation methods for ReliabilityStudy (Gwet, Kappa, ICC, G-theory)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from reliability_lab._sample import EstimateInput, StudySample
from reliability_lab.data import preview
from reliability_lab.design import SINGLE_CONFIGURATION
from reliability_lab.exceptions import (
    DesignError,
    UndefinedAlphaError,
)
from reliability_lab.metrics.gwet import (
    GwetComputation,
    GwetEstimate,
    GwetResult,
    compute_gwet,
    resolve_gwet_weights,
)
from reliability_lab.metrics.icc import (
    GTheoryEstimate,
    GTheoryResult,
    ICCAgreement,
    ICCComputation,
    ICCEstimate,
    ICCModel,
    ICCResult,
    ICCUnit,
    _icc_code,
    _validate_numeric_domain,
    compute_icc,
    compute_variance_components,
)
from reliability_lab.metrics.kappa import (
    KappaComputation,
    KappaEstimate,
    KappaResult,
    KappaVariant,
    compute_kappa,
)
from reliability_lab.study._pipeline import ERROR_CATEGORY

if TYPE_CHECKING:
    from reliability_lab.study._core import ReliabilityStudy


def run_gwet(
    study: ReliabilityStudy,
    *,
    weights: str | npt.ArrayLike | None = None,
    confidence: float = 0.95,
) -> GwetResult:
    """Compute Gwet's AC1 (nominal) or AC2 (weighted) across all missing-data policies.

    Gwet's AC1 and AC2 are reported as a separate coefficient in :class:`GwetResult`,
    never as a diagnostic of alpha. By default (``weights=None``), the agreement
    weights are derived from the study's :class:`Distance` matrix
    (``w = 1 - delta² / max(delta²)``), which gives ``"identity"`` (AC1) for
    nominal data, ``"quadratic"`` for interval data, and the corresponding Gwet
    weights for ratio, bipolar, and circular data. Pass ``weights="ordinal"``,
    ``"linear"``, ``"radical"``, ``"quadratic"``, ``"identity"``, ``"ratio"``,
    ``"bipolar"``, ``"circular"``, or a custom ``V x V`` weight matrix to override.
    """
    if study._design in SINGLE_CONFIGURATION and len(study._configurations) > 1:
        keys = [k for k in study._configurations[0] if k != "_configuration"]
        raise DesignError(
            f"design={study._design.value!r} cannot pool rows across the "
            f"{len(study._configurations)} present "
            f"configurations ({', '.join(keys)}: {preview(study._configurations)}), and "
            f"{study._design.value} is measured on one. Compare them with "
            "study.compare(a=..., b=...), or filter the ratings to one configuration."
        )
    base = study._value_idx >= 0
    reference = study._compute(study._unit_codes[base], study._value_idx[base], study._values)
    w_name, w_mat = resolve_gwet_weights(
        weights, study._values, study._distance, reference.components.marginals
    )
    ref_gwet = compute_gwet(
        study._unit_codes[base],
        study._value_idx[base],
        study._values,
        w_mat,
        weights_name=w_name,
        confidence=confidence,
    )
    estimates: dict[str, GwetEstimate] = {}
    inputs: dict[str, EstimateInput] = {}
    for policy in study._policies:
        if policy == "as_missing":
            estimates["as_missing"] = _gwet_estimate(study, "as_missing", ref_gwet)
            inputs["as_missing"] = EstimateInput(
                study._unit_codes[base],
                study._value_idx[base],
                study._values,
                study._coder_codes[base],
            )
        elif policy == "as_category":
            values_cat = (*study._values, ERROR_CATEGORY)
            codes = study._value_idx.copy()
            codes[study._is_error] = len(study._values)
            keep = codes >= 0
            w_cat = np.eye(len(values_cat), dtype=float)
            comp_cat = compute_gwet(
                study._unit_codes[keep],
                codes[keep],
                values_cat,
                w_cat,
                weights_name="identity",
                confidence=confidence,
            )
            estimates["as_category"] = _gwet_estimate(study, "as_category", comp_cat)
            inputs["as_category"] = EstimateInput(
                study._unit_codes[keep], codes[keep], values_cat, study._coder_codes[keep]
            )
        else:
            for variant in ("pessimistic", "optimistic"):
                codes, n_imputed, n_unanchored = study._impute(reference, variant)
                keep = codes >= 0
                comp_alpha = study._compute(study._unit_codes[keep], codes[keep], study._values)
                var_w_name, var_w_mat = resolve_gwet_weights(
                    weights, study._values, study._distance, comp_alpha.components.marginals
                )
                comp_var = compute_gwet(
                    study._unit_codes[keep],
                    codes[keep],
                    study._values,
                    var_w_mat,
                    weights_name=var_w_name,
                    confidence=confidence,
                )
                name = f"sensitivity_{variant}"
                inputs[name] = EstimateInput(
                    study._unit_codes[keep], codes[keep], study._values, study._coder_codes[keep]
                )
                estimates[name] = _gwet_estimate(
                    study,
                    "sensitivity",
                    comp_var,
                    name=name,
                    n_imputed=n_imputed,
                    n_unanchored=n_unanchored,
                )

    primary = estimates["as_missing"]
    if not primary.defined:
        raise UndefinedAlphaError(
            f"Gwet's {primary.coefficient_name} is undefined for these data: "
            f"{primary.undefined_reason}"
        )

    recorded = list(study._warnings)
    notes = list(study._notes)
    if not study._is_error.any() and len(study._policies) > 1:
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

    return GwetResult(
        design=study._design.value,
        measurement=study._distance.name,
        values=study._values,
        coders=study._coders.by,
        missing_policies=study._policies,
        abstain_as=study._abstain_as,
        inapplicable_as=study._inapplicable_as,
        estimates=estimates,
        coverage=study._coverage(),
        warnings=tuple(recorded),
        notes=tuple(notes),
        provenance=study._provenance(),
        _sample=StudySample(
            unit_labels=study._unit_labels,
            unit_groups=study._unit_groups,
            unit_strata=study._unit_strata,
            distance=study._distance,
            inputs=inputs,
            coder_names=study._coder_names,
            coder_families=study._coder_families or None,
        ),
        _weights_spec=weights,
    )


def _gwet_estimate(
    study: ReliabilityStudy,
    policy: str,
    computed: GwetComputation,
    *,
    name: str | None = None,
    n_imputed: int = 0,
    n_unanchored: int = 0,
) -> GwetEstimate:
    labels = list(computed.values)
    return GwetEstimate(
        name=policy if name is None else name,
        policy=policy,
        coefficient_name=computed.coefficient_name,
        weights_name=computed.weights_name,
        ac=computed.ac,
        pa=computed.pa,
        pe=computed.pe,
        se=computed.se,
        low=computed.low,
        high=computed.high,
        z=computed.z,
        p_value=computed.p_value,
        confidence=computed.confidence,
        n_units=computed.n_units,
        n_pairable_units=computed.n_pairable_units,
        n_ratings=computed.n_ratings,
        values=computed.values,
        weights_matrix=pd.DataFrame(computed.weights_matrix, index=labels, columns=labels),
        undefined_reason=computed.undefined_reason,
        n_imputed=n_imputed,
        n_unanchored=n_unanchored,
    )


def run_kappa(
    study: ReliabilityStudy,
    *,
    variant: KappaVariant = "conger",
    weights: str | npt.ArrayLike | None = None,
    confidence: float = 0.95,
) -> KappaResult:
    """Compute Conger's, Fleiss's, or Cohen's kappa across all missing-data policies.

    Reported as a standalone coefficient in :class:`KappaResult`, never as a
    diagnostic of alpha. ``variant="conger"`` (the default) computes Conger's
    (1980) multi-rater generalization of Cohen's kappa; ``variant="fleiss"``
    computes Fleiss's (1971) generalized kappa; ``variant="cohen"`` requires
    exactly two coders and evaluates Cohen's (1960/1968) kappa. Agreement weights
    are resolved in the same way as :meth:`gwet`.
    """
    if study._design in SINGLE_CONFIGURATION and len(study._configurations) > 1:
        keys = [k for k in study._configurations[0] if k != "_configuration"]
        raise DesignError(
            f"design={study._design.value!r} cannot pool rows across the "
            f"{len(study._configurations)} present "
            f"configurations ({', '.join(keys)}: {preview(study._configurations)}), and "
            f"{study._design.value} is measured on one. Compare them with "
            "study.compare(a=..., b=...), or filter the ratings to one configuration."
        )
    n_coders = len(study._coder_names)
    base = study._value_idx >= 0
    reference = study._compute(study._unit_codes[base], study._value_idx[base], study._values)
    w_name, w_mat = resolve_gwet_weights(
        weights, study._values, study._distance, reference.components.marginals
    )
    ref_kappa = compute_kappa(
        study._unit_codes[base],
        study._value_idx[base],
        study._coder_codes[base],
        n_coders,
        study._values,
        w_mat,
        variant=variant,
        weights_name=w_name,
        confidence=confidence,
    )
    estimates: dict[str, KappaEstimate] = {}
    inputs: dict[str, EstimateInput] = {}
    for policy in study._policies:
        if policy == "as_missing":
            estimates["as_missing"] = _kappa_estimate(study, "as_missing", ref_kappa)
            inputs["as_missing"] = EstimateInput(
                study._unit_codes[base],
                study._value_idx[base],
                study._values,
                study._coder_codes[base],
            )
        elif policy == "as_category":
            values_cat = (*study._values, ERROR_CATEGORY)
            codes = study._value_idx.copy()
            codes[study._is_error] = len(study._values)
            keep = codes >= 0
            w_cat = np.eye(len(values_cat), dtype=float)
            comp_cat = compute_kappa(
                study._unit_codes[keep],
                codes[keep],
                study._coder_codes[keep],
                n_coders,
                values_cat,
                w_cat,
                variant=variant,
                weights_name="identity",
                confidence=confidence,
            )
            estimates["as_category"] = _kappa_estimate(study, "as_category", comp_cat)
            inputs["as_category"] = EstimateInput(
                study._unit_codes[keep], codes[keep], values_cat, study._coder_codes[keep]
            )
        else:
            for variant_pol in ("pessimistic", "optimistic"):
                codes, n_imputed, n_unanchored = study._impute(reference, variant_pol)
                keep = codes >= 0
                comp_alpha = study._compute(study._unit_codes[keep], codes[keep], study._values)
                var_w_name, var_w_mat = resolve_gwet_weights(
                    weights, study._values, study._distance, comp_alpha.components.marginals
                )
                comp_var = compute_kappa(
                    study._unit_codes[keep],
                    codes[keep],
                    study._coder_codes[keep],
                    n_coders,
                    study._values,
                    var_w_mat,
                    variant=variant,
                    weights_name=var_w_name,
                    confidence=confidence,
                )
                name = f"sensitivity_{variant_pol}"
                inputs[name] = EstimateInput(
                    study._unit_codes[keep], codes[keep], study._values, study._coder_codes[keep]
                )
                estimates[name] = _kappa_estimate(
                    study,
                    "sensitivity",
                    comp_var,
                    name=name,
                    n_imputed=n_imputed,
                    n_unanchored=n_unanchored,
                )

    primary = estimates["as_missing"]
    if not primary.defined:
        raise UndefinedAlphaError(
            f"{primary.coefficient_name} is undefined for these data: {primary.undefined_reason}"
        )

    recorded = list(study._warnings)
    notes = list(study._notes)
    if not study._is_error.any() and len(study._policies) > 1:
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

    return KappaResult(
        design=study._design.value,
        measurement=study._distance.name,
        variant=variant,
        values=study._values,
        coders=study._coders.by,
        missing_policies=study._policies,
        abstain_as=study._abstain_as,
        inapplicable_as=study._inapplicable_as,
        estimates=estimates,
        coverage=study._coverage(),
        warnings=tuple(recorded),
        notes=tuple(notes),
        provenance=study._provenance(),
        _sample=StudySample(
            unit_labels=study._unit_labels,
            unit_groups=study._unit_groups,
            unit_strata=study._unit_strata,
            distance=study._distance,
            inputs=inputs,
            coder_names=study._coder_names,
            coder_families=study._coder_families or None,
        ),
        _weights_spec=weights,
    )


def _kappa_estimate(
    study: ReliabilityStudy,
    policy: str,
    computed: KappaComputation,
    *,
    name: str | None = None,
    n_imputed: int = 0,
    n_unanchored: int = 0,
) -> KappaEstimate:
    labels = list(computed.values)
    return KappaEstimate(
        name=policy if name is None else name,
        policy=policy,
        variant=computed.variant,
        coefficient_name=computed.coefficient_name,
        weights_name=computed.weights_name,
        kappa=computed.kappa,
        pa=computed.pa,
        pe=computed.pe,
        se=computed.se,
        low=computed.low,
        high=computed.high,
        z=computed.z,
        p_value=computed.p_value,
        confidence=computed.confidence,
        n_units=computed.n_units,
        n_pairable_units=computed.n_pairable_units,
        n_coders=computed.n_coders,
        n_ratings=computed.n_ratings,
        values=computed.values,
        weights_matrix=pd.DataFrame(computed.weights_matrix, index=labels, columns=labels),
        undefined_reason=computed.undefined_reason,
        n_imputed=n_imputed,
        n_unanchored=n_unanchored,
    )


def run_icc(
    study: ReliabilityStudy,
    *,
    model: ICCModel = "two_way_random",
    agreement: ICCAgreement = "agreement",
    unit: ICCUnit = "single",
    complete_case: bool = False,
    confidence: float = 0.95,
) -> ICCResult:
    """Compute Shrout & Fleiss (1979) / McGraw & Wong (1996) ICC and G-theory components.

    Requires numeric values in the declared value domain. By default
    (``complete_case=False``), unbalanced ratings use Henderson's Method 1
    (Brennan, 2001), which reduces identically to standard balanced two-way ANOVA
    when every unit is rated by all coders. Set ``complete_case=True`` to restrict
    to units rated by all coders.
    """
    if study._design in SINGLE_CONFIGURATION and len(study._configurations) > 1:
        keys = [k for k in study._configurations[0] if k != "_configuration"]
        raise DesignError(
            f"design={study._design.value!r} cannot pool rows across the "
            f"{len(study._configurations)} present "
            f"configurations ({', '.join(keys)}: {preview(study._configurations)}), and "
            f"{study._design.value} is measured on one. Compare them with "
            "study.compare(a=..., b=...), or filter the ratings to one configuration."
        )
    num_domain = _validate_numeric_domain(study._values)
    n_coders = len(study._coder_names)
    base = study._value_idx >= 0
    reference = study._compute(study._unit_codes[base], study._value_idx[base], study._values)
    ref_icc = compute_icc(
        study._unit_codes[base],
        study._coder_codes[base],
        num_domain[study._value_idx[base]],
        n_coders,
        model=model,
        agreement=agreement,
        unit=unit,
        complete_case=complete_case,
        confidence=confidence,
    )
    estimates: dict[str, ICCEstimate] = {}
    inputs: dict[str, EstimateInput] = {}
    skipped_as_cat = False
    for policy in study._policies:
        if policy == "as_missing":
            estimates["as_missing"] = _icc_estimate(study, "as_missing", ref_icc)
            inputs["as_missing"] = EstimateInput(
                study._unit_codes[base],
                study._value_idx[base],
                study._values,
                study._coder_codes[base],
            )
        elif policy == "as_category":
            skipped_as_cat = True
        else:
            for variant_pol in ("pessimistic", "optimistic"):
                codes, n_imputed, n_unanchored = study._impute(reference, variant_pol)
                keep = codes >= 0
                comp_var = compute_icc(
                    study._unit_codes[keep],
                    study._coder_codes[keep],
                    num_domain[codes[keep]],
                    n_coders,
                    model=model,
                    agreement=agreement,
                    unit=unit,
                    complete_case=complete_case,
                    confidence=confidence,
                )
                name = f"sensitivity_{variant_pol}"
                inputs[name] = EstimateInput(
                    study._unit_codes[keep], codes[keep], study._values, study._coder_codes[keep]
                )
                estimates[name] = _icc_estimate(
                    study,
                    "sensitivity",
                    comp_var,
                    name=name,
                    n_imputed=n_imputed,
                    n_unanchored=n_unanchored,
                )

    primary = estimates["as_missing"]
    if not primary.defined:
        raise UndefinedAlphaError(
            f"{primary.code} is undefined for these data: {primary.undefined_reason}"
        )

    recorded = list(study._warnings)
    notes = list(study._notes)
    if skipped_as_cat:
        notes.append(
            f"Policy 'as_category' adds non-numeric {ERROR_CATEGORY!r} and is omitted "
            "for numeric variance decomposition."
        )
    if not study._is_error.any() and len(estimates) > 1:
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

    return ICCResult(
        design=study._design.value,
        measurement=study._distance.name,
        code=_icc_code(model, agreement, unit),
        model=model,
        agreement=agreement,
        unit=unit,
        complete_case=complete_case,
        values=study._values,
        coders=study._coders.by,
        missing_policies=study._policies,
        abstain_as=study._abstain_as,
        inapplicable_as=study._inapplicable_as,
        estimates=estimates,
        coverage=study._coverage(),
        warnings=tuple(recorded),
        notes=tuple(notes),
        provenance=study._provenance(),
        _sample=StudySample(
            unit_labels=study._unit_labels,
            unit_groups=study._unit_groups,
            unit_strata=study._unit_strata,
            distance=study._distance,
            inputs=inputs,
            coder_names=study._coder_names,
            coder_families=study._coder_families or None,
        ),
    )


def _icc_estimate(
    study: ReliabilityStudy,
    policy: str,
    computed: ICCComputation,
    *,
    name: str | None = None,
    n_imputed: int = 0,
    n_unanchored: int = 0,
) -> ICCEstimate:
    return ICCEstimate(
        name=policy if name is None else name,
        policy=policy,
        code=computed.code,
        model=computed.model,
        agreement=computed.agreement,
        unit=computed.unit,
        icc=computed.icc,
        f_value=computed.f_value,
        df1=computed.df1,
        df2=computed.df2,
        p_value=computed.p_value,
        low=computed.low,
        high=computed.high,
        confidence=computed.confidence,
        n_units=computed.n_units,
        n_pairable_units=computed.n_pairable_units,
        n_coders=computed.n_coders,
        n_ratings=computed.n_ratings,
        variance_components=computed.variance_components,
        undefined_reason=computed.undefined_reason,
        n_imputed=n_imputed,
        n_unanchored=n_unanchored,
    )


def run_g_theory(
    study: ReliabilityStudy,
    *,
    k: Sequence[int] | None = None,
    complete_case: bool = False,
) -> GTheoryResult:
    """Compute G-study variance components and D-study projections across rater counts ``k``."""
    if study._design in SINGLE_CONFIGURATION and len(study._configurations) > 1:
        keys = [k for k in study._configurations[0] if k != "_configuration"]
        raise DesignError(
            f"design={study._design.value!r} cannot pool rows across the "
            f"{len(study._configurations)} present "
            f"configurations ({', '.join(keys)}: {preview(study._configurations)}), and "
            f"{study._design.value} is measured on one. Compare them with "
            "study.compare(a=..., b=...), or filter the ratings to one configuration."
        )
    num_domain = _validate_numeric_domain(study._values)
    n_coders = len(study._coder_names)
    if k is None:
        k_tuple = tuple(sorted({1, 2, 3, 5, n_coders}))
    else:
        k_list = list(k)
        if not k_list:
            raise DesignError("k must contain at least one rater count")
        for kv in k_list:
            if isinstance(kv, bool) or not isinstance(kv, (int, np.integer)) or int(kv) < 1:
                raise DesignError(f"every rater count in k must be a positive integer, got {kv!r}")
        k_tuple = tuple(int(kv) for kv in k_list)

    base = study._value_idx >= 0
    reference = study._compute(study._unit_codes[base], study._value_idx[base], study._values)
    vc_ref, n_u_ref, n_p_ref, n_r_ref, reason_ref = compute_variance_components(
        study._unit_codes[base],
        study._coder_codes[base],
        num_domain[study._value_idx[base]],
        n_coders,
        one_way=False,
        complete_case=complete_case,
    )
    estimates: dict[str, GTheoryEstimate] = {}
    inputs: dict[str, EstimateInput] = {}
    skipped_as_cat = False
    for policy in study._policies:
        if policy == "as_missing":
            estimates["as_missing"] = GTheoryEstimate(
                name="as_missing",
                policy="as_missing",
                n_units=n_u_ref,
                n_pairable_units=n_p_ref,
                n_coders=n_coders,
                n_ratings=n_r_ref,
                variance_components=vc_ref,
                undefined_reason=reason_ref,
            )
            inputs["as_missing"] = EstimateInput(
                study._unit_codes[base],
                study._value_idx[base],
                study._values,
                study._coder_codes[base],
            )
        elif policy == "as_category":
            skipped_as_cat = True
        else:
            for variant_pol in ("pessimistic", "optimistic"):
                codes, n_imputed, n_unanchored = study._impute(reference, variant_pol)
                keep = codes >= 0
                vc_v, n_u_v, n_p_v, n_r_v, reason_v = compute_variance_components(
                    study._unit_codes[keep],
                    study._coder_codes[keep],
                    num_domain[codes[keep]],
                    n_coders,
                    one_way=False,
                    complete_case=complete_case,
                )
                name = f"sensitivity_{variant_pol}"
                inputs[name] = EstimateInput(
                    study._unit_codes[keep], codes[keep], study._values, study._coder_codes[keep]
                )
                estimates[name] = GTheoryEstimate(
                    name=name,
                    policy="sensitivity",
                    n_units=n_u_v,
                    n_pairable_units=n_p_v,
                    n_coders=n_coders,
                    n_ratings=n_r_v,
                    variance_components=vc_v,
                    undefined_reason=reason_v,
                    n_imputed=n_imputed,
                    n_unanchored=n_unanchored,
                )

    primary = estimates["as_missing"]
    if not primary.defined:
        raise UndefinedAlphaError(
            f"G-theory variance decomposition is undefined for these data: "
            f"{primary.undefined_reason}"
        )

    d_rows: list[dict[str, Any]] = []
    for est in estimates.values():
        d_rows.extend(est.d_study_rows(k_tuple))
    d_study_df = pd.DataFrame(d_rows)

    recorded = list(study._warnings)
    notes = list(study._notes)
    if skipped_as_cat:
        notes.append(
            f"Policy 'as_category' adds non-numeric {ERROR_CATEGORY!r} and is omitted "
            "for numeric variance decomposition."
        )
    if not study._is_error.any() and len(estimates) > 1:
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

    return GTheoryResult(
        design=study._design.value,
        measurement=study._distance.name,
        complete_case=complete_case,
        k_values=k_tuple,
        values=study._values,
        coders=study._coders.by,
        missing_policies=study._policies,
        abstain_as=study._abstain_as,
        inapplicable_as=study._inapplicable_as,
        estimates=estimates,
        d_study=d_study_df,
        coverage=study._coverage(),
        warnings=tuple(recorded),
        notes=tuple(notes),
        provenance=study._provenance(),
        _sample=StudySample(
            unit_labels=study._unit_labels,
            unit_groups=study._unit_groups,
            unit_strata=study._unit_strata,
            distance=study._distance,
            inputs=inputs,
            coder_names=study._coder_names,
            coder_families=study._coder_families or None,
        ),
    )


__all__ = ["run_g_theory", "run_gwet", "run_icc", "run_kappa"]
