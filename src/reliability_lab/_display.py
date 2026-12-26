"""Zero-dependency terminal repr and Jupyter HTML/SVG rendering helpers.

All HTML output escapes user-supplied strings via :func:`html.escape` and uses
scoped neutral CSS (under ``.rl-card``) so cards render legibly in both light
and dark Jupyter, JupyterLab, and VS Code themes without external assets.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

_CARD_STYLE = (
    "<style>"
    ".rl-card{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
    "font-size:13px;line-height:1.45;color:inherit;background:transparent;"
    "border:1px solid rgba(128,128,128,0.32);border-radius:8px;padding:12px 14px;"
    "margin:6px 0;max-width:100%;overflow-x:auto;}"
    ".rl-card .rl-header{margin-bottom:8px;}"
    ".rl-card .rl-title{font-size:15px;font-weight:600;margin:0;}"
    ".rl-card .rl-subtitle{font-size:12px;opacity:0.78;margin-top:2px;}"
    ".rl-card .rl-badges{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 10px 0;}"
    ".rl-card .rl-badge{display:inline-flex;align-items:baseline;gap:4px;"
    "padding:2px 8px;border-radius:999px;font-size:12px;"
    "border:1px solid rgba(128,128,128,0.3);background:rgba(128,128,128,0.1);}"
    ".rl-card .rl-badge-k{opacity:0.75;}"
    ".rl-card .rl-badge-v{font-weight:600;font-variant-numeric:tabular-nums;}"
    ".rl-card table.rl-table{border-collapse:collapse;width:auto;min-width:40%;"
    "font-size:12.5px;margin:6px 0;}"
    ".rl-card table.rl-table th,.rl-card table.rl-table td{"
    "padding:4px 9px;border-bottom:1px solid rgba(128,128,128,0.22);text-align:left;"
    "white-space:nowrap;}"
    ".rl-card table.rl-table th{font-weight:600;border-bottom-width:2px;"
    "border-bottom-color:rgba(128,128,128,0.38);}"
    ".rl-card table.rl-table td.rl-num,.rl-card table.rl-table th.rl-num{"
    "text-align:right;font-variant-numeric:tabular-nums;}"
    ".rl-card table.rl-table td.rl-svg{padding:2px 8px;vertical-align:middle;}"
    ".rl-card .rl-section-title{font-size:12.5px;font-weight:600;margin:10px 0 4px 0;"
    "opacity:0.9;}"
    ".rl-card .rl-trunc{font-size:11.5px;opacity:0.72;margin:2px 0 6px 0;}"
    ".rl-card .rl-empty{font-size:12px;opacity:0.7;font-style:italic;margin:4px 0;}"
    ".rl-card details.rl-details{margin-top:8px;font-size:12px;"
    "border-top:1px solid rgba(128,128,128,0.22);padding-top:6px;}"
    ".rl-card details.rl-details summary{cursor:pointer;font-weight:600;opacity:0.88;}"
    ".rl-card details.rl-details ul{margin:4px 0 0 0;padding-left:18px;}"
    ".rl-card details.rl-details li{margin:2px 0;white-space:normal;}"
    ".rl-card .rl-kv{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;margin:4px 0;}"
    ".rl-card .rl-kv-item{white-space:nowrap;}"
    ".rl-card .rl-kv-k{opacity:0.75;}"
    "</style>"
)


def _fmt_repr_val(value: Any) -> str:
    """Format a single value for :func:`short_repr` (always single-line)."""
    if value is None:
        return "None"
    if isinstance(value, bool):
        return repr(value)
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        fval = float(value)
        if math.isnan(fval):
            return "nan"
        if math.isinf(fval):
            return "inf" if fval > 0 else "-inf"
        if abs(fval) >= 10000:
            return f"{fval:g}"
        return f"{fval:.4f}"
    if isinstance(value, str):
        cleaned = " ".join(value.splitlines())
        if len(cleaned) > 48:
            cleaned = cleaned[:45] + "..."
        return repr(cleaned)
    text = " ".join(repr(value).splitlines())
    if len(text) > 48:
        text = text[:45] + "..."
    return text


def fmt_badge_float(value: float, digits: int = 4) -> str:
    """Format a float cleanly for badges and cards."""
    if not isinstance(value, int | float | np.number) or isinstance(value, bool):
        return str(value)
    fval = float(value)
    if math.isnan(fval):
        return "nan"
    if math.isinf(fval):
        return "inf" if fval > 0 else "-inf"
    return f"{fval:.{digits}f}"


def short_repr(cls_name: str, parts: Sequence[tuple[str, Any]], *, max_len: int = 290) -> str:
    """Build a concise single-line ``__repr__`` string bounded below ``max_len`` chars.

    Example:
        ``<AlphaResult design='human_panel' measurement='nominal' alpha=0.8123 units=100 coders=3>``
    """
    tokens = [f"{key}={_fmt_repr_val(val)}" for key, val in parts]
    body = " ".join(tokens)
    out = f"<{cls_name} {body}>" if body else f"<{cls_name}>"
    out = " ".join(out.splitlines())
    if len(out) > max_len:
        out = out[: max_len - 4].rstrip() + "...>"
    return out


def interval_bounds(
    points: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    *,
    refs: Sequence[float] = (),
    default: tuple[float, float] = (-1.0, 1.0),
) -> tuple[float, float]:
    """Compute a sensible shared ``(vmin, vmax)`` range for inline SVG interval bars."""
    coords: list[float] = []
    for val in (*points, *lows, *highs, *refs):
        if isinstance(val, int | float | np.number) and not isinstance(val, bool):
            fval = float(val)
            if math.isfinite(fval):
                coords.append(fval)
    if not coords:
        return default
    lo, hi = min(coords), max(coords)
    if math.isclose(lo, hi, abs_tol=1e-12):
        lo -= 0.05
        hi += 0.05
    else:
        pad = 0.08 * (hi - lo)
        lo -= pad
        hi += pad
    return (lo, hi)


def svg_interval_bar(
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
    """Render a crisp inline SVG confidence-interval bar.

    Handles ``NaN``/non-finite endpoints or point estimates cleanly without emitting
    invalid SVG attributes.
    """
    w = max(24, int(width))
    h = max(12, int(height))
    pad = 6.0
    cy = h / 2.0
    span = float(vmax) - float(vmin)
    valid_domain = math.isfinite(span) and span > 0.0

    def _x(val: float) -> float:
        if not valid_domain:
            return w / 2.0
        scaled = (val - float(vmin)) / span
        clamped = min(1.0, max(0.0, scaled))
        return pad + clamped * (w - 2.0 * pad)

    pt_ok = math.isfinite(point)
    ci_ok = math.isfinite(low) and math.isfinite(high)
    label_parts = []
    if pt_ok:
        label_parts.append(f"point {point:.4f}")
    if ci_ok:
        label_parts.append(f"interval [{low:.4f}, {high:.4f}]")
    aria = html.escape(", ".join(label_parts) if label_parts else "undefined interval", quote=True)

    elems: list[str] = [
        f'<line x1="{pad:.1f}" y1="{cy:.1f}" x2="{w - pad:.1f}" y2="{cy:.1f}" '
        'stroke="currentColor" stroke-opacity="0.24" stroke-width="1.5" stroke-linecap="round" />'
    ]
    if ref is not None and math.isfinite(ref) and valid_domain and vmin <= ref <= vmax:
        rx = _x(ref)
        elems.append(
            f'<line x1="{rx:.1f}" y1="2" x2="{rx:.1f}" y2="{h - 2}" '
            'stroke="currentColor" stroke-opacity="0.48" stroke-width="1" '
            'stroke-dasharray="2,2" />'
        )
    if ci_ok:
        x1 = _x(min(low, high))
        x2 = _x(max(low, high))
        if math.isclose(x1, x2, abs_tol=0.2):
            x1 = max(pad, x1 - 0.5)
            x2 = min(w - pad, x2 + 0.5)
        elems.append(
            f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" '
            'stroke="#3b82f6" stroke-width="3" stroke-linecap="round" />'
        )
    if pt_ok:
        px = _x(point)
        elems.append(
            f'<circle cx="{px:.1f}" cy="{cy:.1f}" r="3.2" fill="#2563eb" '
            'stroke="#ffffff" stroke-width="1" />'
        )
    if not pt_ok and not ci_ok:
        elems.append(
            f'<text x="{w / 2.0:.1f}" y="{cy + 3.5:.1f}" text-anchor="middle" '
            'font-size="9" fill="currentColor" fill-opacity="0.55">n/a</text>'
        )

    inner = "".join(elems)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{aria}" '
        f'style="display:block;overflow:visible;">{inner}</svg>'
    )


def _is_numeric_value(val: Any) -> bool:
    return isinstance(val, int | float | np.number) and not isinstance(val, bool)


def _format_html_cell(val: Any) -> tuple[str, bool]:
    """Return ``(escaped_text, is_numeric)`` for one DataFrame cell."""
    if val is None or val is pd.NA or val is pd.NaT:
        return ("", False)
    if isinstance(val, bool | np.bool_):
        return (html.escape(str(bool(val)), quote=True), False)
    if isinstance(val, int | np.integer):
        return (str(int(val)), True)
    if isinstance(val, float | np.floating):
        fval = float(val)
        if math.isnan(fval):
            return ("nan", True)
        if math.isinf(fval):
            return ("inf" if fval > 0 else "-inf", True)
        if abs(fval) >= 1e5:
            return (f"{fval:.4g}", True)
        return (f"{fval:.4f}", True)
    return (html.escape(str(val), quote=True), False)


def dataframe_to_html(
    df: pd.DataFrame,
    *,
    max_rows: int = 20,
    svg_bars: Mapping[int, str] | None = None,
) -> str:
    """Render a compact HTML table with clean float formatting and escaped strings."""
    if df.empty and len(df.columns) == 0:
        return '<div class="rl-empty">Empty table</div>'

    cols = list(df.columns)
    total_rows = len(df)
    shown = df.iloc[:max_rows]

    col_is_num: list[bool] = []
    for c in cols:
        dtype = df[c].dtype
        col_is_num.append(
            bool(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype))
        )

    header_cells = [
        f'<th class="rl-num">{html.escape(str(c), quote=True)}</th>'
        if is_num
        else f"<th>{html.escape(str(c), quote=True)}</th>"
        for c, is_num in zip(cols, col_is_num, strict=True)
    ]
    if svg_bars is not None:
        header_cells.append("<th>interval</th>")

    body_rows: list[str] = []
    for row_idx, row in enumerate(shown.itertuples(index=False, name=None)):
        tds: list[str] = []
        for val, is_num_col in zip(row, col_is_num, strict=True):
            text, is_num_val = _format_html_cell(val)
            cls = ' class="rl-num"' if (is_num_col or is_num_val) else ""
            tds.append(f"<td{cls}>{text}</td>")
        if svg_bars is not None:
            bar = svg_bars.get(row_idx, "")
            tds.append(f'<td class="rl-svg">{bar}</td>')
        body_rows.append("<tr>" + "".join(tds) + "</tr>")

    if not body_rows:
        colspan = len(cols) + (1 if svg_bars is not None else 0)
        body_rows.append(f'<tr><td colspan="{max(1, colspan)}" class="rl-empty">No rows</td></tr>')

    table = (
        '<table class="rl-table">'
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )
    if total_rows > max_rows:
        table += f'<div class="rl-trunc">Showing {max_rows} of {total_rows} rows.</div>'
    return table


def html_kv_strip(title: str, items: Sequence[tuple[str, Any]]) -> str:
    """Render a compact escaped key/value section inside a card."""
    if not items:
        return ""
    parts = [
        f'<span class="rl-kv-item"><span class="rl-kv-k">{html.escape(str(k), quote=True)}:</span> '
        f"{html.escape(str(v), quote=True)}</span>"
        for k, v in items
    ]
    heading = f'<div class="rl-section-title">{html.escape(title, quote=True)}</div>'
    return f'{heading}<div class="rl-kv">{"".join(parts)}</div>'


def html_section(title: str, inner_html: str) -> str:
    """Wrap a trusted HTML block under an escaped section title."""
    if not inner_html:
        return ""
    return f'<div class="rl-section-title">{html.escape(title, quote=True)}</div>{inner_html}'


def html_result_card(
    *,
    title: str,
    subtitle: str = "",
    badges: Sequence[tuple[str, str]] = (),
    table_html: str = "",
    extra_html: str = "",
    warnings: Sequence[Any] = (),
    notes: Sequence[str] = (),
) -> str:
    """Render a self-contained HTML summary card for Jupyter / VS Code display."""
    chunks: list[str] = ['<div class="rl-card">', _CARD_STYLE]
    chunks.append('<div class="rl-header">')
    chunks.append(f'<div class="rl-title">{html.escape(str(title), quote=True)}</div>')
    if subtitle:
        chunks.append(f'<div class="rl-subtitle">{html.escape(str(subtitle), quote=True)}</div>')
    chunks.append("</div>")

    if badges:
        badge_items = [
            '<span class="rl-badge">'
            f'<span class="rl-badge-k">{html.escape(str(k), quote=True)}</span>'
            f'<span class="rl-badge-v">{html.escape(str(v), quote=True)}</span>'
            "</span>"
            for k, v in badges
        ]
        chunks.append(f'<div class="rl-badges">{"".join(badge_items)}</div>')

    if table_html:
        chunks.append(table_html)
    if extra_html:
        chunks.append(extra_html)

    if warnings:
        w_items = []
        for w in warnings:
            cat = getattr(w, "category", "Warning")
            msg = getattr(w, "message", str(w))
            w_items.append(
                f"<li><strong>{html.escape(str(cat), quote=True)}:</strong> "
                f"{html.escape(str(msg), quote=True)}</li>"
            )
        chunks.append(
            '<details class="rl-details rl-warnings">'
            f"<summary>Warnings ({len(warnings)})</summary>"
            f"<ul>{''.join(w_items)}</ul>"
            "</details>"
        )

    if notes:
        n_items = [f"<li>{html.escape(str(n), quote=True)}</li>" for n in notes]
        chunks.append(
            '<details class="rl-details rl-notes">'
            f"<summary>Notes ({len(notes)})</summary>"
            f"<ul>{''.join(n_items)}</ul>"
            "</details>"
        )

    chunks.append("</div>")
    return "".join(chunks)


def merge_bootstrap_summary(base: pd.DataFrame, boot_frame: pd.DataFrame) -> pd.DataFrame:
    """Merge a result's ``to_frame()`` with a ``BootstrapResult.to_frame()`` cleanly.

    Preserves ``low`` / ``high`` names when the base table has no interval columns
    (e.g. :class:`AlphaResult` and :class:`GTheoryResult`), and prefixes bootstrap
    columns with ``boot_`` when ``low`` or ``high`` already exist on the base table
    (e.g. :class:`GwetResult`, :class:`KappaResult`, :class:`ICCResult`) so no
    ``_x`` / ``_y`` suffix collisions ever occur.
    """
    keep_cols = [
        c
        for c in ("low", "high", "n_failed", "p_below_min", "method_used", "fallback_reason")
        if c in boot_frame.columns
    ]
    sub = boot_frame[["estimate", *keep_cols]].copy()
    has_ci = ("low" in base.columns) or ("high" in base.columns)
    rename_map: dict[str, str] = {}
    for col in keep_cols:
        if has_ci or col in base.columns:
            rename_map[col] = f"boot_{col}"
    if rename_map:
        sub = sub.rename(columns=rename_map)
    return base.merge(sub, on="estimate", how="left")


__all__ = [
    "dataframe_to_html",
    "fmt_badge_float",
    "html_kv_strip",
    "html_result_card",
    "html_section",
    "interval_bounds",
    "merge_bootstrap_summary",
    "short_repr",
    "svg_interval_bar",
]
