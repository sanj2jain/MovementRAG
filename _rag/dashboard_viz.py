"""Small SVG/HTML chart helpers for dashboard.py: no plotting library, nothing to install.

Every function returns an HTML string for a gr.HTML component. Colours are CSS variables defined in
dashboard.css (.viz …), with separate light and dark values, so the charts follow Gradio's theme.
Series colours are assigned in a fixed order (--s1 blue, --s2 orange, --s3 aqua, --s4 yellow,
--s5 magenta …): the same run or method keeps its colour as long as it keeps its position.
Hovering a bar, point or cell shows its exact value (SVG <title> tooltips), and every chart is
paired with a table on the page, so nothing depends on colour alone.
"""
from __future__ import annotations

import math
from html import escape

SERIES = [f"var(--s{i})" for i in range(1, 9)]


def esc(x) -> str:
    return escape("" if x is None else str(x))


def fmt(v, digits: int = 2) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def nice_max(v: float) -> float:
    """Round an axis maximum up to 1, 2, 2.5 or 5 × 10^n, so the four grid steps get round labels."""
    if v <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(v))
    return next(m * mag for m in (1, 2, 2.5, 4, 5, 8, 10) if m * mag >= v)


def legend(names: list[str]) -> str:
    items = "".join(f'<span class="viz-key"><i style="background:{SERIES[i % 8]}"></i>{esc(n)}</span>'
                    for i, n in enumerate(names))
    return f'<div class="viz-legend">{items}</div>'


def card(title: str, body: str, note: str = "") -> str:
    note = f'<div class="viz-note">{note}</div>' if note else ""
    return f'<div class="viz viz-card"><div class="viz-title">{esc(title)}</div>{body}{note}</div>'


def tiles(items: list[tuple]) -> str:
    """Stat tiles: [(label, value, sub-line), …]. For single headline numbers a chart would be overkill."""
    out = []
    for label, value, *sub in items:
        sub = f'<div class="tile-sub">{sub[0]}</div>' if sub and sub[0] else ""
        out.append(f'<div class="tile"><div class="tile-label">{esc(label)}</div>'
                   f'<div class="tile-value">{esc(value)}</div>{sub}</div>')
    return f'<div class="viz tiles">{"".join(out)}</div>'


def badge(text: str, kind: str = "neutral") -> str:
    """kind: good | bad | warn | neutral. Always carries a word, never colour alone."""
    icon = {"good": "✓", "bad": "✗", "warn": "!", "neutral": "·"}[kind]
    return f'<span class="badge badge-{kind}">{icon} {esc(text)}</span>'


def _bar_path(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """A bar with rounded top corners and a square base (anchored to the baseline)."""
    if h <= 0:
        return ""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} L{x:.1f},{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} L{x + w:.1f},{y + h:.1f} Z")


def _hbar_path(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """A horizontal bar: square at the axis (left), rounded at the value end (right)."""
    if w <= 0:
        return ""
    r = min(r, h / 2, w)
    return (f"M{x:.1f},{y:.1f} L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
            f"L{x + w:.1f},{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} L{x:.1f},{y + h:.1f} Z")


def grouped_bars(cats: list[str], series: list[dict], ymax: float | None = 1.0, height: int = 260,
                 digits: int = 2) -> str:
    """Vertical grouped bars. series = [{"name", "values": [...], "ci": [[lo, hi] | None, …]?}, …]."""
    if not cats or not series:
        return '<div class="viz-empty">No data</div>'
    vals = [v for s in series for v in s["values"] if v is not None]
    his = [c[1] for s in series for c in (s.get("ci") or []) if c]
    top = ymax or nice_max(max(vals + his + [1e-9]))
    left, right, tpad, bpad = 44, 10, 12, 46
    gw = max(70, 22 * len(series) + 26)
    width = left + right + gw * len(cats)
    ph = height - tpad - bpad
    y = lambda v: tpad + ph * (1 - min(max(v, 0), top) / top)
    out = [f'<svg viewBox="0 0 {width} {height}" class="viz-svg" style="max-width:{max(width, 360)}px">']
    for i in range(5):                      # recessive grid + y labels
        v = top * i / 4
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{fmt(v, digits)}</text>')
    bw = min(22, (gw - 26) / len(series))
    for ci_, cat in enumerate(cats):
        gx = left + gw * ci_ + (gw - bw * len(series)) / 2
        for si, s in enumerate(series):
            v = s["values"][ci_]
            if v is None:
                continue
            x = gx + si * bw
            ci = (s.get("ci") or [None] * len(cats))[ci_]
            tip = f"{s['name']} · {cat}: {fmt(v, digits)}" + (f"  (95% CI {ci[0]}–{ci[1]})" if ci else "")
            out.append(f'<g class="mark"><title>{esc(tip)}</title>'
                       f'<rect x="{x:.1f}" y="{tpad}" width="{bw:.1f}" height="{ph}" class="hit"/>'
                       f'<path d="{_bar_path(x + 1, y(v), bw - 2, y(0) - y(v))}" style="fill:{SERIES[si % 8]}"/>')
            if ci:
                cx = x + bw / 2
                out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(ci[1]):.1f}" y2="{y(ci[0]):.1f}" class="whisker"/>'
                           f'<line x1="{cx - 3:.1f}" x2="{cx + 3:.1f}" y1="{y(ci[1]):.1f}" y2="{y(ci[1]):.1f}" class="whisker"/>'
                           f'<line x1="{cx - 3:.1f}" x2="{cx + 3:.1f}" y1="{y(ci[0]):.1f}" y2="{y(ci[0]):.1f}" class="whisker"/>')
            out.append("</g>")
        out.append(f'<text x="{left + gw * ci_ + gw / 2:.1f}" y="{height - bpad + 16}" class="tick" '
                   f'text-anchor="middle">{esc(cat[:16])}</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="axis"/></svg>')
    leg = legend([s["name"] for s in series]) if len(series) > 1 else ""
    return leg + "".join(out)


def hbars(labels: list[str], values: list[float], digits: int = 0, color: str = SERIES[0],
          colors: list[str] | None = None, marker: float | None = None, marker_label: str = "",
          vmax: float | None = None, tips: list[str] | None = None, label_w: int = 190, width: int = 620) -> str:
    """Horizontal bars with the value written at the bar end; marker draws a vertical threshold line."""
    if not labels:
        return '<div class="viz-empty">No data</div>'
    row, gap = 18, 4
    plot_w = width - label_w - 56
    top = vmax or max(values + [marker or 0, 1e-9])
    height = (row + gap) * len(labels) + 8 + (14 if marker is not None else 0)
    yoff = 14 if marker is not None else 0
    out = [f'<svg viewBox="0 0 {width} {height}" class="viz-svg" style="max-width:{width}px">']
    for i, (lab, v) in enumerate(zip(labels, values)):
        yy = yoff + i * (row + gap)
        w = plot_w * min(v, top) / top
        tip = tips[i] if tips else f"{lab}: {fmt(v, digits)}"
        col = colors[i] if colors else color
        out.append(f'<g class="mark"><title>{esc(tip)}</title>'
                   f'<rect x="0" y="{yy}" width="{width}" height="{row}" class="hit"/>'
                   f'<text x="{label_w - 8}" y="{yy + 13}" class="tick" text-anchor="end">{esc(lab[:30])}</text>'
                   f'<path d="{_hbar_path(label_w, yy + 2, w, row - 4)}" style="fill:{col}"/>'
                   f'<text x="{label_w + w + 5:.1f}" y="{yy + 13}" class="val">{fmt(v, digits)}</text></g>')
    if marker is not None:
        mx = label_w + plot_w * min(marker, top) / top
        out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="10" y2="{height}" class="threshold"/>'
                   f'<text x="{mx:.1f}" y="9" class="tick" text-anchor="middle">{esc(marker_label)}</text>')
    out.append(f'<line x1="{label_w}" x2="{label_w}" y1="{yoff}" y2="{height}" class="axis"/></svg>')
    return "".join(out)


def histogram(edges: list[str], counts: list[int], color: str = SERIES[0], height: int = 200) -> str:
    """Single-series vertical bars over ordered bins (labels under each bin)."""
    return grouped_bars(edges, [{"name": "chunks", "values": counts}], ymax=None, height=height, digits=0)


def lines(xs: list, series: list[dict], ymax: float = 1.0, ymin: float = 0.0, height: int = 280,
          marker_x=None, marker_label: str = "", digits: int = 2, x_label: str = "") -> str:
    """Line chart, one y scale. series = [{"name", "values": [...]}]. Ends are direct-labelled."""
    if not xs or not series:
        return '<div class="viz-empty">No data</div>'
    left, right, tpad, bpad = 44, 150, 14, 40
    width = 720
    pw, ph = width - left - right, height - tpad - bpad
    n = len(xs)
    xp = lambda i: left + (pw * i / (n - 1) if n > 1 else pw / 2)
    yp = lambda v: tpad + ph * (1 - (v - ymin) / (ymax - ymin))
    out = [f'<svg viewBox="0 0 {width} {height}" class="viz-svg">']
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{yp(v):.1f}" y2="{yp(v):.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{yp(v) + 4:.1f}" class="tick" text-anchor="end">{fmt(v, digits)}</text>')
    step = max(1, n // 12)
    for i, x in enumerate(xs):
        if i % step == 0 or i == n - 1:
            out.append(f'<text x="{xp(i):.1f}" y="{tpad + ph + 16}" class="tick" text-anchor="middle">{esc(str(x)[:14])}</text>')
    if x_label:
        out.append(f'<text x="{left + pw / 2:.1f}" y="{height - 4}" class="tick" text-anchor="middle">{esc(x_label)}</text>')
    if marker_x is not None and marker_x in xs:
        mx = xp(xs.index(marker_x))
        out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{tpad}" y2="{tpad + ph}" class="threshold"/>'
                   f'<text x="{mx + 4:.1f}" y="{tpad + 10}" class="tick">{esc(marker_label)}</text>')
    ends = []
    for si, s in enumerate(series):
        pts = [(xp(i), yp(v)) for i, v in enumerate(s["values"]) if v is not None]
        col = SERIES[si % 8]
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" class="line" style="stroke:{col}"/>')
        for i, v in enumerate(s["values"]):
            if v is None:
                continue
            out.append(f'<g class="mark"><title>{esc(s["name"])} · {esc(xs[i])}: {fmt(v, digits)}</title>'
                       f'<circle cx="{xp(i):.1f}" cy="{yp(v):.1f}" r="9" class="hit"/>'
                       f'<circle cx="{xp(i):.1f}" cy="{yp(v):.1f}" r="3.5" class="dot" style="fill:{col}"/></g>')
        if pts:
            ends.append([pts[-1][1], s["name"], s["values"][-1]])
    ends.sort()                                 # nudge end labels apart so they never overlap
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for yy, name, v in ends:
        out.append(f'<text x="{left + pw + 8}" y="{yy + 4:.1f}" class="val">{esc(name[:24])} {fmt(v, digits)}</text>')
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{yp(ymin):.1f}" y2="{yp(ymin):.1f}" class="axis"/></svg>')
    leg = legend([s["name"] for s in series]) if len(series) > 1 else ""
    return leg + "".join(out)


def forest(rows: list[dict], digits: int = 2) -> str:
    """Paired differences with 95% CIs around a zero line. rows = [{"label", "d", "lo", "hi", "note"}]."""
    if not rows:
        return '<div class="viz-empty">No data</div>'
    lim = max([abs(r[k]) for r in rows for k in ("d", "lo", "hi") if r.get(k) is not None] + [0.05]) * 1.15
    label_w, width, row = 170, 640, 26
    pw = width - label_w - 90
    height = row * len(rows) + 30
    xp = lambda v: label_w + pw * (v + lim) / (2 * lim)
    out = [f'<svg viewBox="0 0 {width} {height}" class="viz-svg" style="max-width:{width}px">',
           f'<line x1="{xp(0):.1f}" x2="{xp(0):.1f}" y1="4" y2="{height - 22}" class="axis"/>']
    for v in (-lim / 1.15, lim / 1.15):
        out.append(f'<text x="{xp(v):.1f}" y="{height - 6}" class="tick" text-anchor="middle">{v:+.{digits}f}</text>')
    out.append(f'<text x="{xp(0):.1f}" y="{height - 6}" class="tick" text-anchor="middle">0</text>')
    for i, r in enumerate(rows):
        yy = 14 + i * row
        tip = f"{r['label']}: Δ {fmt(r['d'], 3)}" + (f" (95% CI {r['lo']} to {r['hi']})" if r.get("lo") is not None else "")
        out.append(f'<g class="mark"><title>{esc(tip)}</title>'
                   f'<rect x="0" y="{yy - 11}" width="{width}" height="{row - 2}" class="hit"/>'
                   f'<text x="{label_w - 10}" y="{yy + 4}" class="tick" text-anchor="end">{esc(r["label"])}</text>')
        if r.get("lo") is not None:
            out.append(f'<line x1="{xp(r["lo"]):.1f}" x2="{xp(r["hi"]):.1f}" y1="{yy}" y2="{yy}" class="ci"/>')
        out.append(f'<circle cx="{xp(r["d"]):.1f}" cy="{yy}" r="5" class="dot" style="fill:var(--s1)"/>'
                   f'<text x="{label_w + pw + 10}" y="{yy + 4}" class="val">{r["d"]:+.{digits}f} {esc(r.get("note", ""))}</text></g>')
    out.append("</svg>")
    return "".join(out)


def heat_table(row_labels: list[str], col_labels: list[str], values: list[list], digits: int = 2,
               ns: list[list] | None = None, vmin: float = 0.0, vmax: float = 1.0) -> str:
    """A table whose cells are shaded light→dark blue by value (sequential, one hue); n under each value."""
    def shade(v):
        if v is None:
            return ""
        t = max(0.0, min(1.0, (v - vmin) / (vmax - vmin or 1)))
        return f' style="--t:{t:.3f}" data-dark="{int(t > 0.6)}"'
    head = "".join(f"<th>{esc(c)}</th>" for c in col_labels)
    body = []
    for ri, r in enumerate(row_labels):
        cells = []
        for ci, v in enumerate(values[ri]):
            n = ns[ri][ci] if ns else None
            sub = f"<small>n={n}</small>" if n else ""
            cells.append(f'<td class="heat"{shade(v)} title="{esc(r)} · {esc(col_labels[ci])}: {fmt(v, 3)}">'
                         f'{fmt(v, digits)}{sub}</td>')
        body.append(f"<tr><th>{esc(r)}</th>{''.join(cells)}</tr>")
    return f'<div class="viz"><table class="heat-table"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def table(headers: list[str], rows: list[list], cls: str = "") -> str:
    """Plain HTML table; cells may already contain HTML (badges)."""
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="viz"><table class="data-table {cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'
