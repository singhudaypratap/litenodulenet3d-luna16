"""fig_design.py SCRATCH OUTDIR : study design and pseudo-label selection rules (schematic, no data)."""

import sys, os

S, OUT = sys.argv[1:3]
sys.path.insert(0, S + "/work")
os.makedirs(OUT, exist_ok=True)
from figstyle import *
from matplotlib.patches import FancyBboxPatch
import json

des = json.load(open(S + "/work/design.json"))
sh = sorted([float(des["main"]), *map(float, des["side"])])
SHARES = ", ".join(f"{x:g}%" for x in sh[:-1]) + f" or {sh[-1]:g}%"
SLATE = "#5f6f80"
plt.rcParams["axes.grid"] = False
fig = plt.figure(figsize=(7.2, 4.5))
a = fig.add_axes([0, 0.44, 1, 0.56])
a.set_xlim(0, 100)
a.set_ylim(0, 44)
a.axis("off")
a.text(1, 42.5, "(a) Study design", fontsize=9, weight="bold", va="top")


def box(x, y, w, h, head, body, edge=INK2, fill="#f6f6f6"):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=edge, lw=0.9))
    a.text(x + w / 2, y + h - 2.1, head, ha="center", va="top", fontsize=7.8, weight="bold")
    a.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=7, color=INK, linespacing=1.3)


arrow = lambda p, q: a.annotate(
    "", q, p, arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.4", color=INK2, lw=1, shrinkA=0, shrinkB=0)
)
box(1, 20.5, 19, 17, "LUNA16", "888 CT scans\n754,975 candidates\n1 in 485 is a nodule", fill="#ffffff")
box(27, 28.5, 19, 9, "Labelled scans", SHARES, fill="#ffffff")
box(27, 16, 19, 9, "Unlabelled scans", "all their candidates", fill="#ffffff")
box(53, 24.6, 19, 12.9, "Stage 1", "train the small network\non labelled scans only", edge=BLUE, fill="#eef5fd")
box(
    79,
    20.5,
    20,
    17,
    "Stage 2",
    "same start, same steps;\nreference or one of five\nways to add the\nunlabelled scans",
    edge=BLUE,
    fill="#eef5fd",
)
box(53, 1.5, 19, 12.4, "Detection score", "official LUNA16 rules,\nunseen patients", fill="#ffffff")
box(79, 1.5, 20, 12.4, "Explanation audit", "maps against outlines\ndrawn by radiologists", fill="#ffffff")
arrow((20, 33), (27, 33))
arrow((20, 23.5), (27, 21.5))
arrow((46, 33), (53, 33))
arrow((72, 31), (79, 31))
a.plot([46, 75.5], [19.2, 19.2], color=INK2, lw=1)
a.plot([75.5, 75.5], [19.2, 24], color=INK2, lw=1)
arrow((75.5, 24), (79, 24))
arrow((89, 20.5), (89, 13.9))
a.plot([84, 84], [20.5, 16.4], color=INK2, lw=1)
a.plot([84, 62.5], [16.4, 16.4], color=INK2, lw=1)
arrow((62.5, 16.4), (62.5, 13.9))
b = fig.add_axes([0, 0, 1, 0.42])
b.set_xlim(0, 100)
b.set_ylim(0, 33)
b.axis("off")
b.text(
    1,
    32,
    "(b) Two ways to choose pseudo-labels from the unlabelled candidates, ranked by nodule probability",
    fontsize=9,
    weight="bold",
    va="top",
)
x0, x1 = 24, 98
W = x1 - x0
T = {"0": 0, "E/2": 6, "E": 12, "3E": 36, "end": 100}
X = lambda u: x0 + W * u / 100


def bar(y, name, sub, parts):
    b.text(x0 - 1.5, y + 2.4, name, ha="right", va="center", fontsize=7.8, weight="bold")
    b.text(x0 - 1.5, y - 0.6, sub, ha="right", va="center", fontsize=7, color=INK2)
    b.add_patch(plt.Rectangle((x0, y - 1), W, 4.4, fc="#ececec", ec="none"))
    for u, v, c, al in parts:
        b.add_patch(plt.Rectangle((X(u) + 0.12, y - 1), W * (v - u) / 100 - 0.24, 4.4, fc=c, ec="none", alpha=al))


bar(18.5, "Balanced top-K", "the conference method", [(0, 12, BLUE, 1), (88, 100, SLATE, 1)])
bar(8.5, "Prevalence-matched", "proposed", [(0, 6, BLUE, 1), (36, 100, SLATE, 0.42)])
b.text(X(50), 19.7, "not used", ha="center", va="center", fontsize=7, color=INK2)
b.text(X(21), 9.7, "left out", ha="center", va="center", fontsize=7, color=INK2)
b.text(X(68), 9.7, "non-nodules drawn at random", ha="center", va="center", fontsize=7, color=INK)
b.text(X(100), 24, "E easiest non-nodules", ha="right", va="center", fontsize=7)
b.text(X(0), 24, "E likeliest nodules", ha="left", va="center", fontsize=7)
b.text(X(0), 14, "E/2 likeliest nodules", ha="left", va="center", fontsize=7)
for l, u in (("E/2", 6), ("E", 12), ("3E", 36)):
    b.plot([X(u)] * 2, [5.4, 6.9], color=INK2, lw=0.8)
    b.text(X(u), 4.6, l, ha="center", va="top", fontsize=7, color=INK2)
b.annotate(
    "",
    (X(100), 1.2),
    (X(0), 1.2),
    arrowprops=dict(arrowstyle="-|>,head_width=.18,head_length=.35", color=INK2, lw=0.9, shrinkA=0, shrinkB=0),
)
b.text(X(100), 2.0, "rank, from most to least likely (not to scale)", ha="right", va="bottom", fontsize=7, color=INK2)
b.add_patch(plt.Rectangle((1.2, 0.4), 1.6, 1.6, fc=BLUE, ec="none"))
b.text(3.4, 1.2, "nodule", fontsize=7, va="center")
b.add_patch(plt.Rectangle((10, 0.4), 1.6, 1.6, fc=SLATE, ec="none"))
b.text(12.2, 1.2, "non-nodule", fontsize=7, va="center")
save(fig, OUT + "/fig_design")
