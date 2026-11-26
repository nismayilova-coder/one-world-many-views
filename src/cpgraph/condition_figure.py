"""Results figure for the condition comparison: one panel per evaluation criterion
(factual consistency, evidence support, traceability, room for value disagreement),
one bar per condition, the same colour per condition in every panel. Standalone
SVG, no plotting library needed."""
from __future__ import annotations

from typing import Optional
from xml.sax.saxutils import escape

COLOUR = {"pipeline": "#9ca3af", "ordinary": "#d1d5db", "perspective": "#93c5fd",
          "structured": "#2563eb", "constrained": "#86efac", "graph": "#a855f7", "graph_constrained": "#15803d"}
LABEL = {"pipeline": "pipeline (no list)", "ordinary": "ordinary", "perspective": "perspective",
         "structured": "structured", "constrained": "constrained", "graph": "graph",
         "graph_constrained": "graph + constrained (ours)"}
PANELS = [  # key, title, subtitle, scale, max, unit
    ("weakened_or_contradicted_share", "Factual consistency",
     "answers relying on a weakened or contradicted claim (lower is better)", 100, 100, "%"),
    ("grounded_ratio", "Evidence support", "claims relied on that evidence supports", 100, 100, "%"),
    ("linked_ratio", "Traceability", "claims relied on that are linked to an evidence item", 100, 100, "%"),
    ("stance_range_across_worldviews", "Room for value disagreement",
     "stance range across the 3 worldviews (0 = all agree, max 2)", 1, 2, ""),
]


def _fmt(value: Optional[float], scale: float, unit: str) -> str:
    if value is None:
        return "–"
    v = value * scale
    return f"{v:.0f}{unit}" if unit else f"{v:.2f}"


def render_results_svg(summary: dict, conditions: list[str], note: str = "") -> str:
    pw, ph, gap, top = 330, 300, 30, 70
    width = 30 + len(PANELS) * (pw + gap)
    height = top + ph + 90
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
           f'style="max-width:{width}px" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           '<text x="30" y="34" font-size="20" font-weight="700" fill="#111827">'
           f'Same arguments, {len(conditions)} conditions</text>']
    if note:
        out.append(f'<text x="30" y="56" font-size="13" fill="#6b7280">{escape(note)}</text>')
    bar_area_top, bar_area_h = top + 70, ph - 110
    for i, (key, title, subtitle, scale, vmax, unit) in enumerate(PANELS):
        x0 = 30 + i * (pw + gap)
        out.append(f'<text x="{x0}" y="{top + 16}" font-size="15" font-weight="700" fill="#111827">{title}</text>')
        words, line, lines = subtitle.split(), "", []
        for w in words:
            if len(line) + len(w) > 46:
                lines.append(line)
                line = ""
            line += (" " if line else "") + w
        lines.append(line)
        for j, l in enumerate(lines):
            out.append(f'<text x="{x0}" y="{top + 36 + j * 15}" font-size="11.5" fill="#6b7280">{escape(l)}</text>')
        base = bar_area_top + bar_area_h
        out.append(f'<line x1="{x0}" y1="{base}" x2="{x0 + pw}" y2="{base}" stroke="#9ca3af"/>')
        bw = (pw - 20) / len(conditions)
        for k, c in enumerate(conditions):
            value = summary.get(c, {}).get(key)
            h = 0 if value is None else max(1.0, bar_area_h * min(value * scale, vmax) / vmax)
            x = x0 + 10 + k * bw
            out.append(f'<rect x="{x + 4}" y="{base - h}" width="{bw - 8}" height="{h}" rx="3" fill="{COLOUR[c]}"/>')
            out.append(f'<text x="{x + bw / 2}" y="{base - h - 6}" font-size="12" text-anchor="middle" '
                       f'font-weight="600" fill="#111827">{_fmt(value, scale, unit)}</text>')
    y = top + ph + 30
    x = 30
    for c in conditions:
        out.append(f'<rect x="{x}" y="{y}" width="14" height="14" rx="3" fill="{COLOUR[c]}"/>')
        out.append(f'<text x="{x + 20}" y="{y + 12}" font-size="13" fill="#374151">{LABEL[c]}</text>')
        x += 20 + 7.2 * len(LABEL[c]) + 26
    out.append("</svg>")
    return "\n".join(out)
