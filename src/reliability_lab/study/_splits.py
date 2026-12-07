"""Split-manifest and cross-validation fold types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reliability_lab.split import SplitManifest

if TYPE_CHECKING:
    from reliability_lab.study._core import ReliabilityStudy


@dataclass(frozen=True, eq=False)
class Fold:
    """One fold of a cross-validation: dev and test studies and their manifest."""

    index: int
    dev: ReliabilityStudy
    test: ReliabilityStudy
    manifest: SplitManifest


__all__ = ["Fold"]
