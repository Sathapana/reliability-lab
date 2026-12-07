# Contributing to `reliability-lab`

Thank you for contributing! `reliability-lab` follows a strict statistical, typing, and testing standard.

## Development Setup

```bash
uv sync --all-groups --locked
```

## Quality Checks

Run all checks locally before opening a pull request:

```bash
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

To preview the documentation site locally:

```bash
uv run --group docs mkdocs serve
```

## Simulation & Guidance Policy

If you modify `src/reliability_lab/inference.py` or `src/reliability_lab/simulate.py`, rerun the affected cells in `simulations/run_coverage.py` at full size, commit the updated `coverage.csv` / `run_info.json` (never `replications.parquet` or `quick/`), and regenerate `docs/guidance/bootstrap-coverage.md` with `simulations/report.py`.

## Pull Request Checklist

- [ ] New public symbols are exported in `__all__` and documented with NumPy-style docstrings.
- [ ] `mypy` (`strict = true`) passes across `src`, `tests`, `simulations`, and `examples`.
- [ ] Core tests pass without optional extras (`matplotlib`, `pyarrow`, `scikit-learn`); optional tests use `pytest.importorskip(...)`.
- [ ] `mkdocs build --strict` succeeds with zero warnings.
