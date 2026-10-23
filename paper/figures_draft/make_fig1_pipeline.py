#!/usr/bin/env python
"""Figure 1: corpus construction workflow (vector PDF + PNG), tinted high-contrast style.

Three stage rows read left to right, joined by one elbow connector per row change. The release
row forks after metadata labelling: training clips go straight to the release, development and
test clips pass through clip-level human annotation (step 9) first.

All text is measured before placement: each box's text block is vertically centred, every line
is checked against a fixed right padding, and the legend is spaced by measured label widths.
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MPath

OUT = Path(__file__).resolve().parent
for f in glob.glob("/usr/share/fonts/liberation-sans/*.ttf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "ps.fonttype": 42})

INK, SUB = "#111111", "#333333"
BASE = {"auto": "#0072B2", "human": "#D55E00", "llm": "#009E73"}   # Okabe-Ito


def tint(h, a):
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(255 - (255 - v) * a) for v in (r, g, b))


CAT = {k: (v, tint(v, 0.18)) for k, v in BASE.items()}           # edge, fill
TITLE, BODY = 7.6, 6.4                                             # pt
PAD = 0.13                                                          # inner padding (in)
W, H = 7.2, 3.85
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
R = fig.canvas.get_renderer()
problems = []


def text_w(t):
    return t.get_window_extent(R).width / fig.dpi


def lh(size):                     # line height (in)
    return size * 1.32 / 72


def text_block(x, yc, lines, right_limit, where):
    """lines = [(text, size, bold, color)]; block vertically centred on yc, left-aligned at x."""
    hs = [lh(s) for _, s, _, _ in lines]
    gap_after_title = 0.025
    total = sum(hs) + gap_after_title
    y = yc + total / 2
    for i, ((txt, size, bold, color), h) in enumerate(zip(lines, hs)):
        y -= h / 2
        t = ax.text(x, y, txt, ha="left", va="center", fontsize=size, color=color,
                    fontweight="bold" if bold else "normal", zorder=4)
        if x + text_w(t) > right_limit + 1e-6:
            problems.append(f"{where}: '{txt}' overflows by {x + text_w(t) - right_limit:.3f} in")
        y -= h / 2 + (gap_after_title if i == 0 else 0)


def box(x0, x1, y0, y1, num, title, lines, cat):
    edge, fill = CAT[cat]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.045",
                                fc=fill, ec=edge, lw=1.3, zorder=2))
    cy = (y0 + y1) / 2
    r = 0.085
    cx = x0 + PAD + r
    ax.add_patch(Circle((cx, cy), r, fc=edge, ec="none", zorder=3))
    ax.text(cx, cy - 0.004, str(num), ha="center", va="center", fontsize=6.5, color="white",
            fontweight="bold", zorder=4)
    tx = cx + r + 0.10
    text_block(tx, cy, [(title, TITLE, True, INK)] + [(l, BODY, False, SUB) for l in lines],
               x1 - PAD, f"box {num}")


def arrow(points, label=None, label_xy=None, ha="center"):
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(points) - 1)
    ax.add_patch(FancyArrowPatch(path=MPath(points, codes), arrowstyle="-|>,head_length=4,head_width=2.4",
                                 lw=1.0, color=INK, zorder=1, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, ha=ha, va="center", fontsize=6.2, color=SUB, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)


def stage(y0, y1, label):
    ax.plot([0.31, 0.31], [y0 + 0.06, y1 - 0.06], color=INK, lw=0.8, zorder=1)
    ax.text(0.20, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=6.6,
            color=INK, fontweight="bold")


# ---------- grid ----------
xL, xR, gap = 0.42, 7.12, 0.30
w3 = (xR - xL - 2 * gap) / 3
c = [(xL + i * (w3 + gap), xL + i * (w3 + gap) + w3) for i in range(3)]
mid = lambda a: (a[0] + a[1]) / 2
r1 = (2.96, 3.46); r2 = (2.07, 2.57); r3 = (1.18, 1.68); r4 = (0.32, 0.82)
stage(2.86, 3.56, "DOCUMENT"); stage(1.97, 2.67, "SEGMENT"); stage(0.22, 1.78, "RELEASE")

# ---------- legend: right-aligned, spacing from measured label widths ----------
items = [("auto", "Automated"), ("human", "Human"), ("llm", "LLM-generated")]
sw, sw_gap, item_gap, ly = 0.13, 0.06, 0.24, 3.715
probe = [ax.text(0, -1, n, fontsize=BODY) for _, n in items]
widths = [text_w(t) for t in probe]
for t in probe:
    t.remove()
total = sum(sw + sw_gap + w for w in widths) + item_gap * (len(items) - 1)
x = xR - total
for (cat, name), wdt in zip(items, widths):
    edge, fill = CAT[cat]
    ax.add_patch(FancyBboxPatch((x, ly - 0.05), sw, 0.10, boxstyle="round,pad=0,rounding_size=0.02",
                                fc=fill, ec=edge, lw=1.1))
    ax.text(x + sw + sw_gap, ly, name, ha="left", va="center", fontsize=BODY, color=INK)
    x += sw + sw_gap + wdt + item_gap

# ---------- row 1: document level ----------
box(*c[0], *r1, 1, "Audio collection", ["174 TV episodes and 78 podcast", "episodes from YouTube, 195.9 h"], "auto")
box(*c[1], *r1, 2, "ASR transcription", ["Kazakh-adapted Whisper,", "whole recordings"], "auto")
box(*c[2], *r1, 3, "Human moderation", ["two pediatricians correct terms,", "a native speaker checks grammar"], "human")
yc1 = mid(r1)
arrow([(c[0][1], yc1), (c[1][0], yc1)]); arrow([(c[1][1], yc1), (c[2][0], yc1)])

# ---------- row 2: segment level ----------
box(*c[0], *r2, 4, "Forced alignment", ["EuroSpeech aligner,", "10–20 s segments"], "auto")
box(*c[1], *r2, 5, "Second ASR pass", ["ElevenLabs Scribe v2", "on each segment"], "auto")
box(*c[2], *r2, 6, "Transcript fusion", ["Qwen3.5-122B-A10B merges the", "aligned and second-pass text"], "llm")
yc2 = mid(r2)
arrow([(c[0][1], yc2), (c[1][0], yc2)]); arrow([(c[1][1], yc2), (c[2][0], yc2)])
arrow([(mid(c[2]), r1[0]), (mid(c[2]), 2.765), (mid(c[0]), 2.765), (mid(c[0]), r2[1])])

# ---------- rows 3-4: release ----------
x7 = (xL, 1.95); x8 = (2.25, 3.95); x9 = (3.40, 5.30); xrel = (5.55, xR)
box(*x7, *r3, 7, "De-identification", ["clips with personal", "data removed"], "auto")
box(*x8, *r3, 8, "Metadata labelling", ["LLM labels medical terms,", "specialty and language"], "llm")
box(*x9, *r4, 9, "Human annotation", ["two physicians, then a", "native-speaker adjudicator"], "human")
arrow([(mid(c[2]), r2[0]), (mid(c[2]), 1.875), (mid(x7), 1.875), (mid(x7), r3[1])])
yc3, yc4 = mid(r3), mid(r4)
arrow([(x7[1], yc3), (x8[0], yc3)])
arrow([(x8[1], yc3), (xrel[0], yc3)], "training clips", (mid((x8[1], xrel[0])), yc3 + 0.11))
arrow([(2.75, r3[0]), (2.75, yc4), (x9[0], yc4)], "development and test clips", (2.81, 1.0), ha="left")
arrow([(x9[1], yc4), (xrel[0], yc4)])

# released-corpus box: header on top, two compartments, each text block centred
ax.add_patch(FancyBboxPatch((xrel[0], r4[0]), xrel[1] - xrel[0], r3[1] - r4[0],
                            boxstyle="round,pad=0,rounding_size=0.045", fc="white", ec=INK, lw=1.4, zorder=2))
sep = (r4[1] + r3[0]) / 2
ax.plot([xrel[0], xrel[1]], [sep, sep], color=INK, lw=0.6, zorder=3)
head_y = r3[1] - PAD - lh(6.2) / 2
ax.text(xrel[0] + PAD, head_y, "RELEASED CORPUS", ha="left", va="center", fontsize=6.2, color=INK,
        fontweight="bold", zorder=4)
top_space = (sep, head_y - lh(6.2) / 2 - 0.02)
text_block(xrel[0] + PAD, mid(top_space),
           [("Training split", TITLE, True, INK), ("31,891 clips, 132.8 h", BODY, False, SUB)],
           xrel[1] - PAD, "release/train")
text_block(xrel[0] + PAD, mid((r4[0], sep)),
           [("Development and test", TITLE, True, INK), ("1,364 clips, 5.6 h,", BODY, False, SUB),
            ("human-verified", BODY, False, SUB)], xrel[1] - PAD, "release/devtest")

if problems:
    print("LAYOUT PROBLEMS:"); [print("  " + p) for p in problems]
else:
    print(f"all text within {PAD:.2f} in padding")
fig.savefig(OUT / "fig1_pipeline_tinted.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "fig1_pipeline_tinted.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote fig1_pipeline_tinted.{pdf,png}")
