"""Tests for ``python -m reliability_lab`` entry point."""

from __future__ import annotations

import subprocess
import sys


def test_python_m_reliability_lab_version_and_init() -> None:
    res_ver = subprocess.run(
        [sys.executable, "-m", "reliability_lab", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ver.returncode == 0
    assert "reliability-lab" in res_ver.stdout

    res_init = subprocess.run(
        [sys.executable, "-m", "reliability_lab", "init", "--stdout"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_init.returncode == 0
    assert "[study]" in res_init.stdout
