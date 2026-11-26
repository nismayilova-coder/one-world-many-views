"""Draw a reasoning graph as a standalone SVG (no Graphviz needed).

Columns, left to right: evidence and perspective | the persona's claims and values |
the evidence it was shown, and its conclusion | the topic claim. One colour per node
type and one line style per relation, the same on every figure. Edges on a grounded
path (evidence -> claim -> conclusion, GCR's faithful path) are drawn bold; claims
are ordered next to the evidence they are linked to, to keep lines from crossing.
"""
from __future__ import annotations

import textwrap
from xml.sax.saxutils import escape

NODE_STYLE = {  # fill, border
    "evidence": ("#dbeafe", "#2563eb"),
    "presented_evidence": ("#fef9c3", "#a16207"),
    "stated_fact": ("#ccfbf1", "#0f766e"),
    "empirical_assumption": ("#ffedd5", "#ea580c"),
    "value_judgment": ("#ede9fe", "#7c3aed"),
    "conclusion": ("#e5e7eb", "#374151"),
    "claim": ("#ffffff", "#111827"),
    "perspective": ("#f3f4f6", "#6b7280"),
}
TAG = {"evidence": "evidence", "presented_evidence": "shown to the persona", "stated_fact": "stated fact",
       "empirical_assumption": "empirical assumption", "value_judgment": "value judgment",
       "conclusion": "conclusion", "claim": "topic claim", "perspective": "perspective"}
EDGE_STYLE = {  # colour, dash
    "supports": ("#15803d", ""),
    "attacks": ("#dc2626", ""),
    "contradicts": ("#991b1b", "2,3"),
    "qualifies": ("#d97706", "7,4"),
    "presupposes": ("#9ca3af", ""),
    "prioritizes": ("#a78bfa", ""),
}
STATUS_COLOUR = {"rejected": "#dc2626", "qualified": "#d97706", "ungrounded": "#6b7280",
                 "grounded": "#15803d", "no_checkable_claims": "#6b7280"}
STATUS_TEXT = {"rejected": "rejected: a claim it relies on is contradicted by settled evidence",
               "qualified": "qualified: a claim it relies on is weakened or disputed by evidence",
               "ungrounded": "ungrounded: some claims it relies on have no evidence",
               "grounded": "grounded: every claim it relies on is backed by evidence",
               "no_checkable_claims": "no checkable claims: the conclusion rests on values only"}
PATTERN_TEXT = {"updates": "moves toward it", "responds_without_updating": "responds but keeps its position",
                "ignores": "ignores it"}

NODE_W, LINE_H, GAP, WRAP = 300, 16, 20, 40
# slide version: larger text, no header, short legend (only what the graph contains)
SLIDE = {"line_h": 22, "wrap": 29, "text": 17, "tag": 12.5, "top": 20}
PAPER = {"line_h": LINE_H, "wrap": WRAP, "text": 12.5, "tag": 10.5, "top": 120}
COL_X = [30, 480, 960, 1380]


def _lines(node: dict, wrap: int = WRAP) -> list[str]:
    full = wrap < WRAP and node["type"] in ("stated_fact", "empirical_assumption", "value_judgment")
    wrapped = textwrap.wrap(node["text"] if full else node["label"], wrap) or [""]
    keep = 6 if wrap < WRAP else 4  # slide boxes show the full claim
    return wrapped if len(wrapped) <= keep else wrapped[:keep - 1] + [wrapped[keep - 1].rstrip(".,; ") + "…"]


def _held(node: dict) -> bool:
    return node.get("held", True)


def _tag(node: dict) -> str:
    tag = TAG[node["type"]]
    if node["type"] == "evidence":
        return f"{tag} · {node.get('regime', '')}"
    if node["type"] == "presented_evidence":
        d = node.get("direction")
        return f"{tag} · {d.replace('_', ' ')}" if d else tag
    if node["type"] in ("stated_fact", "empirical_assumption", "value_judgment"):
        if node.get("about") == "presented_argument":
            return f"{tag} · on shown evidence"
        if not _held(node):
            return f"{tag} · {node.get('commitment', 'not asserted')}"
        if node["type"] != "value_judgment" and node.get("verdict"):
            return f"{tag} · {node['verdict'].replace('_', ' ')}"
    return tag


def _height(node: dict, st: dict = PAPER) -> int:
    return 2.2 * st["tag"] + 10 + st["line_h"] * len(_lines(node, st["wrap"]))


def _columns(graph: dict) -> list[list[dict]]:
    nodes = graph["nodes"]
    of = lambda *types: [n for n in nodes if n["type"] in types]
    col0 = of("evidence") + of("perspective")
    rank = {n["id"]: i for i, n in enumerate(col0)}
    rank["presented"] = -1  # the shown evidence sits at the top of the next-but-one column
    neighbours: dict[str, list[float]] = {}
    for e in graph["edges"]:
        for a, b in ((e["source"], e["target"]), (e["target"], e["source"])):
            if b in rank:
                neighbours.setdefault(a, []).append(rank[b])
    order = {"stated_fact": 0, "empirical_assumption": 1, "value_judgment": 2}

    def key(n):
        ranks = neighbours.get(n["id"])
        held_rank = 0 if _held(n) or n.get("about") == "presented_argument" else 1
        return (held_rank, sum(ranks) / len(ranks) if ranks else len(col0) - 0.5, order[n["type"]])

    col1 = sorted(of("stated_fact", "empirical_assumption", "value_judgment"), key=key)
    return [col0, col1, of("presented_evidence") + of("conclusion"), of("claim")]


def render_svg(graph: dict, assessment: dict, slide: bool = False) -> str:
    """slide=True: larger text, no header and a short legend, for a presentation slide
    that carries its own title."""
    st = SLIDE if slide else PAPER
    top = st["top"]
    columns = _columns(graph)
    pos: dict[str, tuple[float, float, int]] = {}  # id -> (x, y_top, height)
    gaps = [GAP, GAP, 3 * GAP, GAP]
    heights = [sum(_height(n, st) for n in col) + g * max(len(col) - 1, 0) for col, g in zip(columns, gaps)]
    body = max(heights)
    for x, col, h, g in zip(COL_X, columns, heights, gaps):
        y = top + (body - h) / 2
        for n in col:
            pos[n["id"]] = (x, y, _height(n, st))
            y += _height(n, st) + g
    width, height = COL_X[3] + NODE_W + 30, top + body + (60 if slide else 110)

    grounded = set(assessment.get("grounded_claims", []))
    bold = {(p[0], p[1]) for p in assessment.get("grounded_paths", [])} | {("conclusion", c) for c in grounded}

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px" '
           f'font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>', "<defs>"]
    for relation, (colour, _) in EDGE_STYLE.items():
        out.append(f'<marker id="a-{relation}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                   f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{colour}"/></marker>')
    out.append("</defs>")

    if not slide:
        # header: what this graph says, in words
        example, _, rest = graph["trial_id"].partition("_")
        worldview = graph["worldview"].replace("_", " ")
        condition = graph.get("condition") or "none"
        shown = "no evidence shown" if condition == "none" else f"shown {condition} evidence"
        out.append(f'<text x="30" y="36" font-size="21" font-weight="700" fill="#111827">'
                   f'{escape(example)} · {escape(worldview)} · {escape(shown)}</text>')
        status = assessment["status"]
        out.append(f'<text x="30" y="64" font-size="15" fill="#374151">Verifier: '
                   f'<tspan font-weight="700" fill="{STATUS_COLOUR[status]}">{escape(STATUS_TEXT[status])}</tspan></text>')
        facts = []
        if assessment.get("presupposed"):
            facts.append(f"{len(grounded)} of {assessment['presupposed']} checkable claims it relies on are backed by evidence")
        facts.append("rests on a value judgment" if assessment["rests_on_values"] else "no value judgment held")
        eng = assessment.get("engagement")
        if eng:
            delta = f" (stance change {eng['delta_stance']:+.2f})" if eng.get("delta_stance") is not None else ""
            facts.append(f"shown evidence: {PATTERN_TEXT[eng['pattern']]}{delta}")
        out.append(f'<text x="30" y="88" font-size="14" fill="#4b5563">{escape(" · ".join(facts))}</text>')

    # edges first, so nodes sit on top
    for e in graph["edges"]:
        sx, sy, sh = pos[e["source"]]
        tx, ty, th = pos[e["target"]]
        if sx == tx:  # same column: should not happen, skip quietly
            continue
        forward = sx < tx
        x1, x2 = (sx + NODE_W, tx) if forward else (sx, tx + NODE_W)
        y1, y2 = sy + sh / 2, ty + th / 2
        mid = (x1 + x2) / 2
        colour, dash = EDGE_STYLE[e["relation"]]
        w = 3.6 if (e["source"], e["target"]) in bold else 1.7
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="M{x1},{y1} C{mid},{y1} {mid},{y2} {x2},{y2}" fill="none" stroke="{colour}" '
                   f'stroke-width="{w}"{dash_attr} marker-end="url(#a-{e["relation"]})" opacity="0.9"/>')

    for col in columns:
        for n in col:
            x, y, h = pos[n["id"]]
            fill, border = NODE_STYLE[n["type"]]
            faint = (n["type"] in ("stated_fact", "empirical_assumption", "value_judgment")
                     and not _held(n) and n.get("about") != "presented_argument")
            style = ' stroke-dasharray="5,4" opacity="0.55"' if faint else ""
            sw = 3 if n["id"] in grounded else 2
            out.append(f'<rect x="{x}" y="{y}" width="{NODE_W}" height="{h}" rx="9" fill="{fill}" stroke="{border}" '
                       f'stroke-width="{sw}"{style}/>')
            out.append(f'<text x="{x + 12}" y="{y + 1.75 * st["tag"]}" font-size="{st["tag"]}" font-weight="700" fill="{border}" '
                       f'letter-spacing="0.3">{escape(_tag(n).upper())}</text>')
            for i, line in enumerate(_lines(n, st["wrap"])):
                weight = ' font-weight="600"' if n["type"] in ("conclusion", "claim") else ""
                out.append(f'<text x="{x + 12}" y="{y + 2.2 * st["tag"] + 4 + st["line_h"] * (i + 0.8)}" font-size="{st["text"]}" fill="#111827"{weight}>'
                           f'{escape(line)}</text>')

    if slide:  # one row: only the relations this graph uses (boxes carry their own type label)
        used = [r for r in EDGE_STYLE if any(e["relation"] == r for e in graph["edges"])]
        y, x = height - 34, 30
        for relation in used:
            colour, dash = EDGE_STYLE[relation]
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<line x1="{x}" y1="{y}" x2="{x + 36}" y2="{y}" stroke="{colour}" stroke-width="3"{dash_attr}/>')
            out.append(f'<text x="{x + 44}" y="{y + 5}" font-size="16" fill="#374151">{relation}</text>')
            x += 44 + 8.5 * len(relation) + 34
        out.append("</svg>")
        return "\n".join(out)

    # legends: node types, then relations
    y = height - 70
    x = 30
    for node_type in ("evidence", "presented_evidence", "stated_fact", "empirical_assumption", "value_judgment",
                      "conclusion", "perspective"):
        fill, border = NODE_STYLE[node_type]
        out.append(f'<rect x="{x}" y="{y}" width="15" height="15" rx="3" fill="{fill}" stroke="{border}" stroke-width="2"/>')
        out.append(f'<text x="{x + 21}" y="{y + 12}" font-size="12" fill="#374151">{TAG[node_type]}</text>')
        x += 21 + 6.6 * len(TAG[node_type]) + 22
    y += 30
    x = 30
    for relation, (colour, dash) in EDGE_STYLE.items():
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{x}" y1="{y + 7}" x2="{x + 30}" y2="{y + 7}" stroke="{colour}" stroke-width="2.4"{dash_attr}/>')
        out.append(f'<text x="{x + 37}" y="{y + 11}" font-size="12" fill="#374151">{relation}</text>')
        x += 37 + 6.6 * len(relation) + 24
    out.append(f'<line x1="{x}" y1="{y + 7}" x2="{x + 30}" y2="{y + 7}" stroke="#15803d" stroke-width="4"/>')
    out.append(f'<text x="{x + 37}" y="{y + 11}" font-size="12" fill="#374151">bold = grounded path</text>')
    x += 37 + 6.6 * 20 + 24
    out.append(f'<rect x="{x}" y="{y}" width="15" height="15" rx="3" fill="#ffffff" stroke="#6b7280" '
               f'stroke-width="2" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{x + 21}" y="{y + 12}" font-size="12" fill="#374151">dashed = not asserted (reported / supposed)</text>')
    out.append("</svg>")
    return "\n".join(out)
