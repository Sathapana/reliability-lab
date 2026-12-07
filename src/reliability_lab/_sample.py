"""Leaf data structures for coded study samples shared between report and inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from reliability_lab.alpha import Distance

IntArray = npt.NDArray[np.intp]


@dataclass(frozen=True, eq=False)
class EstimateInput:
    """The coded pairable values behind one estimate: one entry per rating.

    ``coder_idx`` indexes :attr:`StudySample.coder_names`.
    """

    unit_idx: IntArray
    value_idx: IntArray
    values: tuple[Any, ...]
    coder_idx: IntArray


@dataclass(frozen=True, eq=False)
class StudySample:
    """What resampling needs from a study: its units, coders, clusters and coded inputs.

    ``unit_groups`` and ``unit_strata`` hold each unit's group and stratum label, or
    None when the field was not declared. ``inputs`` is keyed by estimate name.
    """

    unit_labels: npt.NDArray[np.object_]
    unit_groups: npt.NDArray[np.object_] | None
    unit_strata: npt.NDArray[np.object_] | None
    distance: Distance
    inputs: Mapping[str, EstimateInput]
    coder_names: npt.NDArray[np.object_]
    coder_families: Mapping[Any, Any] | None = None

    @property
    def n_units(self) -> int:
        return len(self.unit_labels)

    @property
    def n_coders(self) -> int:
        return len(self.coder_names)


__all__ = ["EstimateInput", "StudySample"]
