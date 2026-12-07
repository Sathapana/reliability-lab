"""CLI subcommand parsers and execution handlers."""

from __future__ import annotations

import argparse
import math
import sys
import tomllib
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn, cast

from reliability_lab._io import _write_json
from reliability_lab._version import __version__
from reliability_lab.cli.config import (
    GATE_KEYS,
    _bootstrap_kwargs,
    _build_study,
    _CliError,
    _collect_strict_findings,
    _compare_kwargs,
    _determine_exit_code,
    _evaluate_json_payload,
    _has_bootstrap_config,
    _load_toml,
    _merge_bootstrap_opts,
    _pick_opt_bool,
    _pick_opt_float,
    _pick_opt_str,
    _print_gate_status,
    _resolve_policies,
    _resolve_selector,
    _table_section,
)
from reliability_lab.cli.init import (
    VALID_INIT_DESIGNS,
    VALID_INIT_MEASUREMENTS,
    run_init,
)
from reliability_lab.exceptions import ReliabilityLabError
from reliability_lab.report import BootstrapResult


class _CliParser(argparse.ArgumentParser):
    """ArgumentParser whose parse failures map cleanly to exit code 1."""

    def error(self, message: str) -> NoReturn:
        usage = self.format_usage().strip()
        raise _CliError(f"{message}\n{usage}")


def _build_parser() -> _CliParser:
    parser = _CliParser(
        prog="reliability-lab",
        description=(
            "Evaluate Krippendorff's alpha reliability studies and enforce CI quality gates."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True, parser_class=_CliParser)

    common = _CliParser(add_help=False)
    common.add_argument("study", help="Path to the TOML study specification.")
    common.add_argument(
        "ratings",
        nargs="*",
        help="Optional paths to CSV, TSV, or Parquet ratings files.",
    )
    common.add_argument(
        "--ratings",
        dest="ratings_opt",
        action="append",
        default=[],
        metavar="PATH",
        help="Additional CSV, TSV, or Parquet ratings file path (repeatable).",
    )
    common.add_argument("--trace", default=None, help="Path to CSV, TSV, or Parquet trace file.")
    common.add_argument(
        "--units", default=None, help="Path to CSV, TSV, or Parquet unit covariates."
    )
    common.add_argument(
        "--policy",
        default=None,
        help="Missing-data policy estimate to gate on (default: all reported estimates).",
    )
    common.add_argument("--scheme", default=None, help="Bootstrap scheme (e.g. 'units', 'kalpha').")
    common.add_argument(
        "--method",
        choices=("percentile", "bca"),
        default=None,
        help="Bootstrap interval method.",
    )
    common.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Bootstrap confidence level.",
    )
    common.add_argument("--n-resamples", type=int, default=None, help="Number of resamples.")
    common.add_argument("--level", default=None, help="Resampling level ('unit' or 'group').")
    common.add_argument(
        "--strata",
        action="store_true",
        default=None,
        help="Enable stratified resampling within unit strata.",
    )
    common.add_argument("--seed", type=int, default=None, help="Random seed for bootstrap.")
    common.add_argument(
        "--on-undefined",
        choices=("nan", "percentile"),
        default=None,
        help="Fallback when BCa acceleration is undefined.",
    )
    common.add_argument(
        "--min-low",
        type=float,
        default=None,
        help="Minimum allowed lower confidence bound.",
    )
    common.add_argument(
        "--strict",
        action="store_true",
        default=None,
        help="Exit with code 3 when design/trace warnings or trace findings occur.",
    )
    common.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write the versioned JSON report to this path.",
    )

    eval_p = subparsers.add_parser(
        "evaluate",
        parents=[common],
        help="Evaluate a reliability study and enforce alpha/lower-bound gates.",
    )
    eval_p.add_argument(
        "--min-alpha",
        type=float,
        default=None,
        help="Minimum allowed point alpha estimate.",
    )

    cmp_p = subparsers.add_parser(
        "compare",
        parents=[common],
        help="Compare two study arms and enforce non-inferiority/equivalence or lower-bound gates.",
    )
    cmp_p.add_argument(
        "--a",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Baseline arm selector (repeatable, e.g. --a condition_id=baseline).",
    )
    cmp_p.add_argument(
        "--b",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Candidate arm selector (repeatable, e.g. --b condition_id=candidate).",
    )
    cmp_p.add_argument("--margin", type=float, default=None, help="Comparison margin.")
    cmp_p.add_argument(
        "--test",
        choices=("non_inferiority", "equivalence"),
        default=None,
        help="Hypothesis test verdict to require.",
    )

    init_p = subparsers.add_parser(
        "init",
        help="Generate a commented study.toml template.",
    )
    init_p.add_argument(
        "path",
        nargs="?",
        default="study.toml",
        help="Output TOML path (default: study.toml).",
    )
    init_p.add_argument(
        "--design",
        choices=VALID_INIT_DESIGNS,
        default="human_panel",
        help="Study design preset for the template (default: human_panel).",
    )
    init_p.add_argument(
        "--measurement",
        choices=VALID_INIT_MEASUREMENTS,
        default="nominal",
        help="Measurement scale preset (default: nominal).",
    )
    init_p.add_argument(
        "--stdout",
        action="store_true",
        help="Print the generated TOML template to stdout instead of writing a file.",
    )
    init_p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reliability-lab CLI and return the structured exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.command == "evaluate":
            return _run_evaluate(args)
        if args.command == "compare":
            return _run_compare(args)
        if args.command == "init":
            return run_init(
                args.path,
                design=args.design,
                measurement=args.measurement,
                stdout=args.stdout,
                force=args.force,
            )
        raise _CliError(f"unknown subcommand {args.command!r}")
    except SystemExit as exc:
        code = exc.code
        return 0 if code is None else int(code)
    except (
        _CliError,
        ReliabilityLabError,
        NotImplementedError,
        OSError,
        ImportError,
        tomllib.TOMLDecodeError,
        ValueError,
        TypeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run_evaluate(args: argparse.Namespace) -> int:
    study_path = Path(args.study)
    cfg = _load_toml(study_path)
    boot_opts = _merge_bootstrap_opts(cfg, args)
    gate_cfg = _table_section(cfg, "gate", GATE_KEYS)

    min_alpha = _pick_opt_float(args.min_alpha, gate_cfg.get("min_alpha"), "min_alpha")
    min_low = _pick_opt_float(args.min_low, gate_cfg.get("min_low"), "min_low")
    policy = _pick_opt_str(args.policy, gate_cfg.get("policy"), "policy")
    strict = _pick_opt_bool(args.strict, gate_cfg.get("strict"), "strict", default=False)

    if gate_cfg.get("margin") is not None or gate_cfg.get("test") is not None:
        raise _CliError("[gate] keys 'margin' and 'test' are only valid for 'compare'")
    if gate_cfg.get("a") is not None or gate_cfg.get("b") is not None:
        raise _CliError("[gate] keys 'a' and 'b' are only valid for 'compare'")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        study_obj, rf, base_dir = _build_study(cfg, study_path, args)
        alpha_res = study_obj.alpha()
        boot_res: BootstrapResult | None = None
        if min_low is not None or _has_bootstrap_config(boot_opts):
            boot_kwargs = _bootstrap_kwargs(boot_opts, default_scheme="units")
            if boot_kwargs.get("alpha_min") is None and min_low is not None:
                boot_kwargs["alpha_min"] = min_low
            boot_res = alpha_res.bootstrap(**boot_kwargs)

    available = list(alpha_res.estimates)
    target_policies = _resolve_policies(policy, available)

    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    for name in target_policies:
        est = alpha_res.estimates[name]
        est_alpha = est.alpha
        row_check: dict[str, Any] = {
            "policy": name,
            "alpha": est_alpha,
            "undefined_reason": est.undefined_reason,
        }
        if min_alpha is not None:
            ok_alpha = (
                est.undefined_reason is None and math.isfinite(est_alpha) and est_alpha >= min_alpha
            )
            row_check["alpha_ok"] = ok_alpha
            if not ok_alpha:
                failures.append(
                    f"{name}: alpha={est_alpha:.4f} < min_alpha={min_alpha:.4f}"
                    if math.isfinite(est_alpha)
                    else f"{name}: alpha is undefined ({est.undefined_reason})"
                )
        if min_low is not None:
            assert boot_res is not None
            iv = boot_res.intervals[name]
            ok_low = iv.defined and math.isfinite(iv.low) and iv.low >= min_low
            row_check["low"] = iv.low
            row_check["high"] = iv.high
            row_check["low_ok"] = ok_low
            if not ok_low:
                failures.append(
                    f"{name}: low={iv.low:.4f} < min_low={min_low:.4f}"
                    if iv.defined and math.isfinite(iv.low)
                    else f"{name}: interval is undefined ({iv.undefined_reason})"
                )
        checks.append(row_check)

    strict_findings = _collect_strict_findings(caught, alpha_res=alpha_res, boot_res=boot_res)
    exit_code = _determine_exit_code(failures, strict=strict, strict_findings=strict_findings)

    gate_payload = {
        "command": "evaluate",
        "study": str(study_path),
        "ratings_count": rf.to_frame().shape[0],
        "base_dir": str(base_dir),
        "policies": target_policies,
        "min_alpha": min_alpha,
        "min_low": min_low,
        "strict": strict,
        "strict_findings": strict_findings,
        "checks": checks,
        "failures": failures,
        "passed": len(failures) == 0,
        "exit_code": exit_code,
    }

    if args.output is not None:
        out_payload = _evaluate_json_payload(alpha_res, boot_res, gate_payload)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(out_payload, out_path)

    print(alpha_res.summary())
    if boot_res is not None:
        print()
        print(boot_res.summary())
    _print_gate_status(gate_payload)
    return exit_code


def _run_compare(args: argparse.Namespace) -> int:
    study_path = Path(args.study)
    cfg = _load_toml(study_path)
    boot_opts = _merge_bootstrap_opts(cfg, args)
    gate_cfg = _table_section(cfg, "gate", GATE_KEYS)

    min_low = _pick_opt_float(args.min_low, gate_cfg.get("min_low"), "min_low")
    margin = _pick_opt_float(args.margin, gate_cfg.get("margin"), "margin")
    test = _pick_opt_str(args.test, gate_cfg.get("test"), "test")
    policy = _pick_opt_str(args.policy, gate_cfg.get("policy"), "policy")
    strict = _pick_opt_bool(args.strict, gate_cfg.get("strict"), "strict", default=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        study_obj, rf, base_dir = _build_study(cfg, study_path, args)
        rf_df = rf.to_frame()
        sel_a = _resolve_selector(args.a, gate_cfg.get("a"), "a", rf_df)
        sel_b = _resolve_selector(args.b, gate_cfg.get("b"), "b", rf_df)
        cmp_kwargs = _compare_kwargs(boot_opts)
        diff_res = study_obj.compare(
            sel_a,
            sel_b,
            margin=margin,
            test=cast(Any, test),
            **cmp_kwargs,
        )

    available = list(diff_res.differences)
    target_policies = _resolve_policies(policy, available)

    expected_verdict: str | None = None
    if test is not None:
        expected_verdict = "non_inferior" if test == "non_inferiority" else "equivalent"

    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    for name in target_policies:
        iv = diff_res.differences[name]
        verdict_val = diff_res.verdicts.get(name)
        p_val = diff_res.p_values.get(name)
        row_check: dict[str, Any] = {
            "policy": name,
            "diff": iv.point,
            "low": iv.low,
            "high": iv.high,
            "verdict": verdict_val,
            "p_value": p_val,
        }
        if expected_verdict is not None:
            ok_verdict = verdict_val == expected_verdict
            row_check["verdict_ok"] = ok_verdict
            if not ok_verdict:
                failures.append(
                    f"{name}: verdict={verdict_val!r} != expected {expected_verdict!r} "
                    f"(diff={iv.point:.4f}, CI=[{iv.low:.4f}, {iv.high:.4f}])"
                )
        if min_low is not None:
            ok_low = iv.defined and math.isfinite(iv.low) and iv.low >= min_low
            row_check["low_ok"] = ok_low
            if not ok_low:
                failures.append(
                    f"{name}: diff low={iv.low:.4f} < min_low={min_low:.4f}"
                    if iv.defined and math.isfinite(iv.low)
                    else f"{name}: diff interval is undefined ({iv.undefined_reason})"
                )
        checks.append(row_check)

    strict_findings = _collect_strict_findings(caught, comp_res=diff_res)
    exit_code = _determine_exit_code(failures, strict=strict, strict_findings=strict_findings)

    gate_payload = {
        "command": "compare",
        "study": str(study_path),
        "ratings_count": rf_df.shape[0],
        "base_dir": str(base_dir),
        "a": dict(sel_a),
        "b": dict(sel_b),
        "policies": target_policies,
        "margin": margin,
        "test": test,
        "min_low": min_low,
        "strict": strict,
        "strict_findings": strict_findings,
        "checks": checks,
        "failures": failures,
        "passed": len(failures) == 0,
        "exit_code": exit_code,
    }

    if args.output is not None:
        out_payload = dict(diff_res.to_dict())
        out_payload["gate"] = gate_payload
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(out_payload, out_path)

    print(diff_res.summary())
    _print_gate_status(gate_payload)
    return exit_code


__all__ = ["main"]
