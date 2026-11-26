"""Draw one reasoning graph as a story a reader can follow without the schema:

  header      what happened, in one sentence, and the stance before -> after on a scale
  column 1    what the worldview was shown: its perspective, the topic claim, the argument
  column 2    how it reasoned: its claims grouped by type, each with the checker's verdict
              in plain words (values are marked "not checked": legitimate disagreement)
  column 3    what the evidence says: the evidence items the checker linked, with their
              source and whether the research is settled or contested

Lines are drawn only where they carry meaning: evidence -> the claim it backs or
challenges, and the shown argument -> the claims about it. Same data as
graph_render.render_svg (a graph from cpgraph.graph.build_trial_graph); this is the
explanatory figure for slides and the paper, render_svg the complete one.
"""
from __future__ import annotations

import textwrap
from xml.sax.saxutils import escape

INK, MUTED, LINE = "#111827", "#6b7280", "#d1d5db"
TYPE_STYLE = {  # fill, border, band title
    "value_judgment": ("#f5f3ff", "#7c3aed", "Values it relies on"),
    "stated_fact": ("#f0fdfa", "#0f766e", "Facts it states"),
    "empirical_assumption": ("#fff7ed", "#ea580c", "Cause-and-effect claims and predictions"),
    "about_argument": ("#f9fafb", "#9ca3af", "About the argument it was shown"),
}
BAND_NOTE = {
    "value_judgment": "not checked: worldviews may legitimately disagree here",
    "stated_fact": "checked against the evidence list",
    "empirical_assumption": "checked against the evidence list",
    "about_argument": "not checked: it describes the argument",
}
# verdict -> (symbol, plain words, colour)
VERDICT = {
    "consistent": ("✓", "matches the evidence", "#15803d"),
    "supported": ("✓", "backed by evidence", "#15803d"),
    "contradicted": ("✗", "contradicted by evidence", "#dc2626"),
    "challenged": ("!", "challenged by evidence", "#c2410c"),
    "not_covered": ("?", "no evidence on this", "#6b7280"),
    "no_evidence": ("?", "no evidence on this", "#6b7280"),
}
EDGE = {"supports": ("#15803d", "backs"), "attacks": ("#dc2626", "challenges"),
        "contradicts": ("#dc2626", "contradicts"), "qualifies": ("#d97706", "qualifies")}

W = 1440
COL = {"shown": (30, 330), "reason": (420, 520), "evidence": (1030, 380)}  # x, width
TEXT, SMALL, LINE_H = 14, 11.5, 19
CARD_PAD, CARD_GAP, BAND_GAP = 12, 12, 26


def _wrap(text: str, width_px: float, size: float = TEXT) -> list[str]:
    return textwrap.wrap(text, max(12, int(width_px / (size * 0.5)))) or [""]


def _t(x, y, s, size=TEXT, weight="normal", fill=INK, anchor="start", italic=False) -> str:
    style = ' font-style="italic"' if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{style}>{escape(s)}</text>')


def _human(worldview: str) -> str:
    return worldview.replace("_", " ")


def _side(stance: float) -> str:
    return "supports" if stance > 0.15 else "opposes" if stance < -0.15 else "is neutral on"


class _Card:
    def __init__(self, node_id: str, x: float, w: float, lines: list[str], fill: str, border: str,
                 tag: str = "", badge: tuple | None = None, extra: list[str] | None = None, dashed=False,
                 size: float = TEXT):
        self.id, self.x, self.w = node_id, x, w
        self.lines, self.fill, self.border, self.tag, self.badge = lines, fill, border, tag, badge
        self.extra, self.dashed, self.size = extra or [], dashed, size
        self.line_h = LINE_H * size / TEXT
        self.h = (CARD_PAD * 2 + len(lines) * self.line_h + (18 if tag else 0) + (22 if badge else 0)
                  + len(self.extra) * 15)
        self.y = 0.0

    @property
    def mid(self) -> float:
        return self.y + self.h / 2

    def svg(self) -> str:
        dash = ' stroke-dasharray="5,4"' if self.dashed else ""
        out = [f'<rect x="{self.x}" y="{self.y:.1f}" width="{self.w}" height="{self.h:.1f}" rx="8" '
               f'fill="{self.fill}" stroke="{self.border}" stroke-width="1.5"{dash}/>']
        y = self.y + CARD_PAD
        if self.tag:
            out.append(_t(self.x + CARD_PAD, y + 11, self.tag.upper(), 10.5, "bold", self.border))
            y += 18
        for line in self.lines:
            out.append(_t(self.x + CARD_PAD, y + self.size, line, self.size, fill=INK if self.size == TEXT else "#374151"))
            y += self.line_h
        for line in self.extra:
            out.append(_t(self.x + CARD_PAD, y + 12, line, SMALL, fill=MUTED))
            y += 15
        if self.badge:
            sym, words, colour = self.badge
            label = f"{sym}  {words}"
            bw = len(label) * 6.6 + 18
            out.append(f'<rect x="{self.x + CARD_PAD}" y="{y + 4:.1f}" width="{bw:.0f}" height="18" rx="9" '
                       f'fill="{colour}" fill-opacity="0.12" stroke="{colour}" stroke-width="1"/>')
            out.append(_t(self.x + CARD_PAD + 9, y + 17, label, SMALL, "bold", colour))
        return "\n".join(out)


def _stance_bar(x: float, y: float, w: float, before: float, after: float) -> list[str]:
    def px(s: float) -> float:
        return x + (s + 1) / 2 * w
    out = [f'<line x1="{x}" y1="{y}" x2="{x + w}" y2="{y}" stroke="{LINE}" stroke-width="6" stroke-linecap="round"/>',
           f'<line x1="{px(0)}" y1="{y - 9}" x2="{px(0)}" y2="{y + 9}" stroke="{MUTED}" stroke-width="1"/>',
           _t(x, y + 26, "opposes the claim", SMALL, fill=MUTED),
           _t(px(0), y + 26, "neutral", SMALL, fill=MUTED, anchor="middle"),
           _t(x + w, y + 26, "supports the claim", SMALL, fill=MUTED, anchor="end")]
    if abs(after - before) > 0.01:
        d = 1 if after > before else -1
        out.append(f'<line x1="{px(before) + 8 * d}" y1="{y}" x2="{px(after) - 10 * d}" y2="{y}" '
                   f'stroke="{INK}" stroke-width="2" marker-end="url(#arrow-ink)"/>')
    out.append(f'<circle cx="{px(before)}" cy="{y}" r="7" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
    out.append(f'<circle cx="{px(after)}" cy="{y}" r="7" fill="{INK}"/>')
    # labels point away from each other so they never overlap
    right = after >= before
    out.append(_t(px(before) + (-4 if right else 4), y - 14, f"before {before:+.2f}", SMALL, fill=MUTED,
                  anchor="end" if right else "start"))
    out.append(_t(px(after) + (4 if right else -4), y - 14, f"after {after:+.2f}", SMALL, "bold",
                  anchor="start" if right else "end"))
    return out


def _summary(graph: dict, units: list[dict], before: float, after: float) -> list[str]:
    who = _human(graph["worldview"])
    presented = next(n for n in graph["nodes"] if n["type"] == "presented_evidence")
    side = "for" if presented.get("direction") == "favor_claim" else "against"
    moved = ("did not move" if abs(after - before) < 0.01 else
             f"moved from {before:+.2f} to {after:+.2f}")
    first = f"Shown an argument {side} the claim, {who} {moved} and {_side(after)} the claim."
    held = [u for u in units if u["group"] != "about_argument"]
    n_val = sum(u["type"] == "value_judgment" for u in held)
    checked = [u for u in held if u["type"] != "value_judgment"]
    backed = sum(u.get("verdict") in ("consistent", "supported") for u in checked)
    against = sum(u.get("verdict") in ("contradicted", "challenged") for u in checked)
    none = sum(u.get("verdict") in ("not_covered", "no_evidence") for u in checked)
    parts = [f"{n_val} value judgement{'s' if n_val != 1 else ''} (not checked)"]
    if checked:
        bits = [f"{backed} backed by evidence"] if backed else []
        bits += [f"{against} challenged by evidence"] if against else []
        bits += [f"{none} with no evidence either way"] if none else []
        parts.append(f"{len(checked)} checkable claim{'s' if len(checked) != 1 else ''}: " + ", ".join(bits))
    return [first, "Its reasoning rests on " + "; ".join(parts) + "."]


def render_story_svg(graph: dict, n_evidence: int | None = None) -> str:
    """`n_evidence`: size of the topic's evidence list, shown so the reader sees how
    many items the checker could choose from."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    concl = nodes["conclusion"]
    after = concl["stance"]
    before = round(after - concl.get("delta_stance", 0.0), 2)
    units = []
    for n in graph["nodes"]:
        if n["type"] in ("stated_fact", "empirical_assumption", "value_judgment"):
            about_arg = n.get("about") == "presented_argument" or not n.get("held", True)
            units.append({**n, "group": "about_argument" if about_arg else n["type"]})
    evidence_edges = [e for e in graph["edges"] if nodes.get(e["source"], {}).get("type") == "evidence"]

    # --- column 2: units grouped in bands --------------------------------------
    rx, rw = COL["reason"]
    body_top = 250
    bands, cards, y = [], {}, body_top
    for group in ("value_judgment", "stated_fact", "empirical_assumption", "about_argument"):
        members = [u for u in units if u["group"] == group]
        if not members:
            continue
        fill, border, title = TYPE_STYLE[group]
        bands.append((y, title, BAND_NOTE[group], border))
        y += 34
        for u in members:
            if group == "value_judgment":
                badge = ("⚖", "value: not checked", "#7c3aed")
            elif group == "about_argument":
                badge = None
            else:
                badge = VERDICT.get(u.get("verdict"), ("?", "no evidence on this", MUTED))
            c = _Card(u["id"], rx, rw, _wrap(u["text"], rw - 2 * CARD_PAD), fill, border, badge=badge,
                      dashed=group == "about_argument")
            c.y = y
            cards[u["id"]] = c
            y += c.h + CARD_GAP
        y += BAND_GAP - CARD_GAP
    reason_bottom = y

    # --- column 1: what it was shown -------------------------------------------
    sx, sw = COL["shown"]
    persp = nodes["perspective"]
    lean = persp.get("leaning")
    lean_txt = ("" if lean is None else
                "leans toward the claim" if lean > 0 else "leans against the claim" if lean < 0 else "no prior leaning")
    presented = next(n for n in graph["nodes"] if n["type"] == "presented_evidence")
    shown = [
        _Card("perspective", sx, sw, _wrap(_human(graph["worldview"]), sw - 2 * CARD_PAD), "#f3f4f6", "#6b7280",
              tag="Worldview", extra=[lean_txt] if lean_txt else []),
        _Card("claim", sx, sw, _wrap(graph["claim"], sw - 2 * CARD_PAD), "#ffffff", INK, tag="Topic claim"),
        _Card("presented", sx, sw, _wrap(presented["text"], sw - 2 * CARD_PAD), "#fefce8", "#a16207",
              tag="Argument it was shown · " + ("for the claim" if presented.get("direction") == "favor_claim"
                                                    else "against the claim"),
              extra=["from the Touché dataset (written by a person)"]),
        _Card("answer", sx, sw, _wrap(concl.get("text", ""), sw - 2 * CARD_PAD, SMALL + 1), "#ffffff", "#9ca3af",
              tag="Its answer (column 2 splits it into claims)", size=SMALL + 1),
    ]
    y = body_top + 34
    for c in shown:
        c.y = y
        y += c.h + 20
    shown_bottom = y

    # --- column 3: evidence, placed next to the claims it is linked to ----------
    ex, ew = COL["evidence"]
    ev_ids = []
    for u in units:
        for e in evidence_edges:
            if e["target"] == u["id"] and e["source"] not in ev_ids:
                ev_ids.append(e["source"])
    ev_cards, y_min = [], body_top + 70
    for fid in ev_ids:
        n = nodes[fid]
        regime = n.get("regime", "")
        c = _Card(fid, ex, ew, _wrap(n["text"], ew - 2 * CARD_PAD), "#eff6ff", "#2563eb",
                  tag="Evidence · " + ("settled research" if regime == "settled" else "contested research"
                                            if regime == "contested" else "source"),
                  extra=_wrap(n.get("source", ""), ew - 2 * CARD_PAD, SMALL))
        targets = [cards[e["target"]].mid for e in evidence_edges if e["source"] == fid and e["target"] in cards]
        want = sum(targets) / len(targets) - c.h / 2 if targets else y_min
        c.y = max(want, y_min)
        y_min = c.y + c.h + CARD_GAP
        ev_cards.append(c)
    if not ev_cards:
        c = _Card("none", ex, ew, _wrap("No item in the evidence list covers the claims this answer relies on.",
                                        ew - 2 * CARD_PAD), "#ffffff", LINE, tag="Evidence", dashed=True)
        c.y = body_top + 34
        ev_cards.append(c)
    ev_bottom = max(c.y + c.h for c in ev_cards)

    height = max(reason_bottom, shown_bottom, ev_bottom) + 60
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height:.0f}" '
           f'viewBox="0 0 {W} {height:.0f}" font-family="Helvetica, Arial, sans-serif">',
           '<defs>'
           f'<marker id="arrow-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
           + "".join(f'<marker id="arrow-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                     f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                     for k, (c, _) in EDGE.items())
           + '</defs>',
           f'<rect width="{W}" height="{height:.0f}" fill="#ffffff"/>']

    # header
    side = "for" if presented.get("direction") == "favor_claim" else "against"
    out.append(_t(30, 42, f"How {_human(graph['worldview'])} responds to an argument {side} the claim", 22, "bold"))
    out.append(_t(W - 30, 42, f"{graph['trial_id'].split('_')[0]} · {graph.get('condition', '')}",
                  SMALL, fill=MUTED, anchor="end"))
    for i, line in enumerate(_summary(graph, units, before, after)):
        out.append(_t(30, 72 + i * 22, line, 15, fill="#374151"))
    out += _stance_bar(30 + 40, 160, 560, before, after)
    out.append(_t(30, 160 + 4, "Stance", SMALL, "bold", MUTED, anchor="start"))

    # column headings
    for (x, w), num, head in ((COL["shown"], "1", "What it was shown"), (COL["reason"], "2", "How it reasoned"),
                              (COL["evidence"], "3", "What the evidence says")):
        out.append(f'<circle cx="{x + 12}" cy="{body_top - 18}" r="12" fill="{INK}"/>')
        out.append(_t(x + 12, body_top - 13.5, num, 13, "bold", "#ffffff", anchor="middle"))
        out.append(_t(x + 32, body_top - 13, head, 16, "bold"))
    out.append(f'<line x1="30" y1="{body_top}" x2="{W - 30}" y2="{body_top}" stroke="{LINE}"/>')

    if n_evidence is not None:
        out.append(_t(ex, body_top + 22, f"{len(ev_ids)} of the {n_evidence} items in this topic's evidence list "
                      "bear on its claims", SMALL, fill=MUTED, italic=True))

    # bands
    for by, btitle, note, colour in bands:
        out.append(_t(rx, by + 18, btitle, 13, "bold", colour))
        out.append(_t(rx + rw, by + 18, note, SMALL, fill=MUTED, anchor="end", italic=True))

    # lines: evidence -> claim, routed at right angles. Each evidence item has its own
    # vertical lane, and lines leaving one item or reaching one claim are spread apart,
    # so no two lines share a segment. The relation is told by colour (legend above).
    drawn = [e for e in evidence_edges if e["target"] in cards and any(c.id == e["source"] for c in ev_cards)]
    by_src = {c.id: [e for e in drawn if e["source"] == c.id] for c in ev_cards}
    by_dst = {k: [e for e in drawn if e["target"] == k] for k in cards}
    lane_right, lane_left = ex - 16, rx + rw + 18
    step = min(16, (lane_right - lane_left) / max(1, len(ev_cards) - 1)) if len(ev_cards) > 1 else 0
    # an item whose lines travel furthest gets the lane nearest the claims, so the short
    # exits of the other items do not have to cross its long vertical
    span = {c.id: max([abs(cards[e["target"]].mid - c.mid) for e in by_src.get(c.id, [])] or [0]) for c in ev_cards}
    lane_of = {c.id: lane_left + i * step
               for i, c in enumerate(sorted(ev_cards, key=lambda c: -span[c.id]))}
    for src in ev_cards:
        lane = lane_of[src.id]
        for e in by_src.get(src.id, []):
            dst = cards[e["target"]]
            k, n = by_src[src.id].index(e), len(by_src[src.id])
            y1 = src.mid + (k - (n - 1) / 2) * 12
            k, n = by_dst[dst.id].index(e), len(by_dst[dst.id])
            y2 = dst.mid + (k - (n - 1) / 2) * 12
            x1, x2 = src.x, dst.x + dst.w + 4
            colour = EDGE.get(e["relation"], (MUTED, ""))[0]
            r = min(8, abs(y2 - y1) / 2)
            turn = 1 if y2 > y1 else -1
            d = (f"M{x1},{y1:.1f} H{x2}" if r < 1 else
                 f"M{x1},{y1:.1f} H{lane + r:.1f} Q{lane:.1f},{y1:.1f} {lane:.1f},{y1 + turn * r:.1f} "
                 f"V{y2 - turn * r:.1f} Q{lane:.1f},{y2:.1f} {lane - r:.1f},{y2:.1f} H{x2}")
            out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" '
                       f'marker-end="url(#arrow-{e["relation"]})"/>')
    relations = sorted({e["relation"] for e in drawn}, key=list(EDGE).index)
    lx = ex
    for rel in relations:
        colour, word = EDGE[rel]
        out.append(f'<line x1="{lx}" y1="{body_top + 43}" x2="{lx + 22}" y2="{body_top + 43}" stroke="{colour}" '
                   f'stroke-width="2.5"/>')
        out.append(_t(lx + 28, body_top + 47, f"evidence {word} the claim", SMALL, fill=colour))
        lx += 175

    # line: shown argument -> claims about it
    pres = shown[2]
    about = [u for u in units if u["group"] == "about_argument" and u["id"] in cards]
    for k, u in enumerate(about):
        d = cards[u["id"]]
        y0 = pres.mid + (k - (len(about) - 1) / 2) * 14
        out.append(f'<path d="M{pres.x + pres.w},{y0:.1f} C{pres.x + pres.w + 40},{y0:.1f} '
                   f'{d.x - 40},{d.mid:.1f} {d.x - 4},{d.mid:.1f}" fill="none" stroke="#a16207" '
                   f'stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#arrow-qualifies)"/>')

    out += [c.svg() for c in shown] + [c.svg() for c in cards.values()] + [c.svg() for c in ev_cards]
    out.append("</svg>")
    return "\n".join(s for s in out if s)
