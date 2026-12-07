"""Shared structural typing protocols for reliability-lab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class ArrowStreamExportable(Protocol):
    """Any table implementing the Arrow C Stream PyCapsule interface."""

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...


@runtime_checkable
class ReliabilityResult(Protocol):
    """Uniform inspection and export interface shared by all result objects."""

    def to_frame(self) -> pd.DataFrame: ...

    def tables(self) -> dict[str, pd.DataFrame]: ...

    def to_dict(self) -> dict[str, Any]: ...

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str: ...

    def to_parquet(self, directory: str | os.PathLike[str]) -> Path: ...

    def to_markdown(self, path: str | os.PathLike[str] | None = None) -> str: ...

    def summary(self) -> str: ...


__all__ = ["ArrowStreamExportable", "ReliabilityResult"]
