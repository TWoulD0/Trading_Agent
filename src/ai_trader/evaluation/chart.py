"""A small static SVG of equity curves (one axis, USD). No plotting dependency.

Series colors follow a fixed categorical order (never cycled); each line is also named
at its right end and in the legend, so identity is never color alone. The CSV next to
the chart is the table view.
"""

from __future__ import annotations

from html import escape

import pandas as pd

SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                 "#6a4ce2", "#ec4647")
W, H, PAD_L, PAD_R, PAD_T, PAD_B = 960, 420, 70, 170, 30, 40


def equity_svg(curves: dict[str, pd.Series], title: str) -> str:
    if len(curves) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} series in one chart")
    allv = pd.concat(curves.values())
    lo, hi = float(allv.min()), float(allv.max())
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    t0 = min(s.index.min() for s in curves.values())
    t1 = max(s.index.max() for s in curves.values())
    span = max((t1 - t0).total_seconds(), 1.0)
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def xy(ts: pd.Timestamp, v: float) -> tuple[float, float]:
        return (PAD_L + (ts - t0).total_seconds() / span * pw,
                PAD_T + (hi - v) / (hi - lo) * ph)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
           f'font-family="system-ui, sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{PAD_L}" y="18" fill="#1a1a1a" font-size="14">{escape(title)}</text>']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(t0, v)
        out.append(f'<line x1="{PAD_L}" x2="{PAD_L + pw}" y1="{y:.1f}" y2="{y:.1f}" '
                   'stroke="#e6e6e6" stroke-width="1"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{y + 4:.1f}" text-anchor="end" '
                   f'fill="#6b6b6b">{v:,.0f}</text>')
    out.append(f'<text x="{PAD_L}" y="{H - 12}" fill="#6b6b6b">{t0:%Y-%m-%d}</text>')
    out.append(f'<text x="{PAD_L + pw}" y="{H - 12}" text-anchor="end" '
               f'fill="#6b6b6b">{t1:%Y-%m-%d}</text>')
    for i, (name, s) in enumerate(curves.items()):
        step = max(1, len(s) // 1500)
        pts = [xy(ts, float(v)) for ts, v in list(s.items())[::step]]
        pts.append(xy(s.index[-1], float(s.iloc[-1])))
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        color = SERIES_COLORS[i]
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                   f'stroke-linejoin="round" points="{path}"><title>{escape(name)}</title>'
                   '</polyline>')
        x, y = pts[-1]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        out.append(f'<text x="{x + 8:.1f}" y="{y + 4:.1f}" fill="#1a1a1a">'
                   f'{escape(name)} {float(s.iloc[-1]):,.0f}</text>')
    out.append("</svg>")
    return "\n".join(out)
