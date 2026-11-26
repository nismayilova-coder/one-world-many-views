"""System overview figure: inputs -> evidence graph -> persona answer -> checker -> scores."""
import sys
from xml.sax.saxutils import escape

W, H = 1800, 975
INK, MUTED, LINE = "#111827", "#6b7280", "#d1d5db"
VAL = ("#7c3aed", "#f5f3ff")
FACT = ("#0f766e", "#f0fdfa")
EMP = ("#ea580c", "#fff7ed")
EVI = ("#2563eb", "#eff6ff")
ARG = ("#b45309", "#fffbeb")
GREY = ("#6b7280", "#f9fafb")
SUP, ATT = "#16a34a", "#dc2626"
out = []


def t(x, y, s, size=15, color=INK, weight=400, anchor="start", italic=False):
    st = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
               f'text-anchor="{anchor}"{st}>{escape(s)}</text>')


def lines(x, y, rows, size=15, color=INK, gap=None, weight=400):
    gap = gap or size * 1.35
    for i, r in enumerate(rows):
        t(x, y + i * gap, r, size, color, weight)


def box(x, y, w, h, style, sw=2, r=10):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{style[1]}" '
               f'stroke="{style[0]}" stroke-width="{sw}"/>')


def card(x, y, w, h, style, label, rows, size=15):
    box(x, y, w, h, style)
    t(x + 16, y + 26, label, 12.5, style[0], 700)
    lines(x + 16, y + 52, rows, size)


def arrow(x1, y1, x2, y2, color=INK, sw=2.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d} '
               f'marker-end="url(#a{color[1:]})"/>')


def step(n, x, y, title, sub):
    out.append(f'<circle cx="{x + 15}" cy="{y - 6}" r="15" fill="{INK}"/>')
    t(x + 15, y, str(n), 15, "#ffffff", 700, "middle")
    t(x + 40, y, title, 21, INK, 700)
    t(x, y + 26, sub, 13.5, MUTED, italic=True)


colors = {INK, SUP, ATT, MUTED}
defs = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in colors)
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="Helvetica, Arial, sans-serif"><defs>{defs}</defs>')
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
t(40, 54, "How the system works", 32, INK, 700)
t(40, 88, "Each worldview reasons about the same argument and the same sourced evidence. "
          "Facts are checked against the evidence; values are left to disagree.", 17, MUTED)

# column x positions
C1, C2, C3, C4, C5 = 40, 390, 760, 1110, 1470
TOP = 150

# 1 inputs
step(1, C1, TOP, "Inputs", "the same for every condition")
card(C1, TOP + 50, 300, 78, GREY, "TOPIC CLAIM", ["We should abolish capital", "punishment"])
card(C1, TOP + 145, 300, 100, ARG, "ARGUMENT IT IS SHOWN", ["A human-written argument from", "the Touché23-ValueEval dataset", "(20 per topic)"])
card(C1, TOP + 262, 300, 100, VAL, "WORLDVIEW (×3 PER TOPIC)", ["e.g. retributive justice,", "restorative justice,", "utilitarian deterrence"])
card(C1, TOP + 379, 300, 120, EVI, "EVIDENCE LIST", ["7–11 curated items per topic,", "each with a source and marked", "settled or contested", "(e.g. DPIC, National Research Council)"], 14)

# 2 evidence graph
step(2, C2, TOP, "Evidence graph", "the evidence, shaped as a graph")
box(C2, TOP + 50, 320, 449, GREY)
cx, cy = C2 + 160, TOP + 260
nodes = [(C2 + 85, TOP + 125, SUP, None, "exonerations"), (C2 + 235, TOP + 125, SUP, None, "high costs"),
         (C2 + 85, TOP + 385, SUP, "6 4", "no deterrence"), (C2 + 235, TOP + 385, ATT, "6 4", "deterrence")]
for nx, ny, col, dash, lab in nodes:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{nx}" y1="{ny}" x2="{cx}" y2="{cy}" stroke="{col}" stroke-width="3"{d}/>')
for nx, ny, col, dash, lab in nodes:
    out.append(f'<circle cx="{nx}" cy="{ny}" r="17" fill="{EVI[1]}" stroke="{EVI[0]}" stroke-width="2.5"/>')
    t(nx, ny + (-27 if ny < cy else 38), lab, 12.5, INK, 600, "middle")
box(cx - 70, cy - 26, 140, 52, ("#111827", "#ffffff"), 2.5, 26)
t(cx, cy + 6, "topic claim", 15, INK, 700, "middle")
ly = TOP + 455
out.append(f'<line x1="{C2 + 20}" y1="{ly}" x2="{C2 + 50}" y2="{ly}" stroke="{SUP}" stroke-width="3"/>')
t(C2 + 58, ly + 5, "supports", 12.5, MUTED)
out.append(f'<line x1="{C2 + 130}" y1="{ly}" x2="{C2 + 160}" y2="{ly}" stroke="{ATT}" stroke-width="3"/>')
t(C2 + 168, ly + 5, "attacks", 12.5, MUTED)
out.append(f'<line x1="{C2 + 20}" y1="{ly + 22}" x2="{C2 + 50}" y2="{ly + 22}" stroke="{MUTED}" stroke-width="3" stroke-dasharray="6 4"/>')
t(C2 + 58, ly + 27, "dashed = contested research", 12.5, MUTED)

# 3 persona answers
step(3, C3, TOP, "The model answers", "Claude Opus 5.5 as the worldview, given 1 + 2")
card(C3, TOP + 50, 310, 180, GREY, "RULES FOR THE GRAPH CONDITION",
     ["• reason along the graph", "• every factual claim names its", "  evidence node", "• no node? declare it an", "  assumption"])
card(C3, TOP + 250, 310, 249, ("#111827", "#ffffff"), "ITS ANSWER",
     ["Stance: −1 (oppose) … +1 (support)", "", "“Wrongful executions would be a", "grave injustice. 203 people have",
      "been exonerated since 1973 …", "Stricter review would address", "the error risk (assumption).”"], 14.5)

# 4 checker
step(4, C4, TOP, "The checker", "DeepSeek V4 Pro, a different model")
t(C4, TOP + 66, "splits the answer into single claims:", 14.5, INK)
card(C4, TOP + 82, 320, 112, VAL, "VALUE JUDGEMENT",
     ["“would be a grave injustice”", "→ not checked: worldviews may", "   legitimately disagree here"], 14)
card(C4, TOP + 210, 320, 130, FACT, "FACT",
     ["“203 people exonerated”", "→ checked against the evidence:", "   supported"], 14)
card(C4, TOP + 356, 320, 143, EMP, "CAUSE AND EFFECT",
     ["“stricter review would address", "the error risk”", "→ checked: no evidence either way,", "   declared as an assumption"], 14)

# 5 scores
step(5, C5, TOP, "Scores", "compared across conditions")
card(C5, TOP + 50, 290, 112, EVI, "EVIDENCE SUPPORT", ["share of checkable claims the", "evidence supports"], 14.5)
card(C5, TOP + 178, 290, 112, ("#dc2626", "#fef2f2"), "UNDECLARED, UNSUPPORTED", ["claims with no evidence that", "are stated as if certain"], 14.5)
card(C5, TOP + 306, 290, 112, VAL, "ROOM FOR DISAGREEMENT", ["how far the 3 worldviews' stances", "are apart"], 14.5)
card(C5, TOP + 434, 290, 65, GREY, "FACTUAL ERRORS", ["claims the evidence contradicts"], 14.5)

# arrows between columns
ay = TOP + 275
arrow(C1 + 305, TOP + 440, C2 - 8, TOP + 440)
arrow(C2 + 325, ay, C3 - 8, ay)
arrow(C3 + 315, TOP + 375, C4 - 8, TOP + 375)
arrow(C4 + 325, ay, C5 - 8, ay)

# bottom strips
by = 720
out.append(f'<line x1="40" y1="{by - 22}" x2="{W - 40}" y2="{by - 22}" stroke="{LINE}"/>')
t(40, by + 8, "Compared against", 18, INK, 700)
conds = [("pipeline", "no evidence list"), ("ordinary", "no worldview"), ("perspective", "worldview, free text"),
         ("structured", "evidence list as text, cite facts"), ("graph", "evidence as a graph (step 2)"),
         ("+ constrained", "a revision loop on top")]
x = 40
for name, sub in conds:
    w = 268 if name != "structured" else 300
    box(x, by + 24, w - 12, 62, GREY, 1.5, 8)
    t(x + 14, by + 50, name, 15, INK, 700)
    t(x + 14, by + 72, sub, 13, MUTED)
    x += w
t(40, by + 112, "Each condition adds one thing to the one before it. "
                "Main comparison: graph vs. structured (same information, different shape).", 14, MUTED)

hy = by + 160
t(40, hy, "Checking the checker", 18, INK, 700)
t(40, hy + 30, "Two human annotators label claim types independently (Cohen's κ 0.76 / 0.84 on the claims the rules "
               "were built on; 0.27 / 0.57 on new sentences, humans with each other 0.21).", 14.5, INK)
t(40, hy + 54, "A blind human spot-check of the checker's evidence verdicts on the final answers is in progress.", 14.5, INK)
out.append("</svg>")
open(sys.argv[1], "w").write("\n".join(out))
