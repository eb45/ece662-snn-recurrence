"""Three versions of the gap-test explainer, to pick one for the poster.

    python plot_gap_test_variants.py   # writes figs/poster/gap_test_v1.png ... v3.png
"""
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

INK, MUTED = "#191919", "#666666"
G = ["#257de0", "#f47230", "#00b894"]  # gesture 1, 2, 3 in the chain
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "poster")
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote figs/poster/" + name)


# v1: compact, two rows (original vs gap), gesture segments as frames, brace on the gap
def v1():
    fig, ax = plt.subplots(figsize=(8, 2.9))
    w, step = 0.8, 0.95
    seq = [G[t * 3 // 12] for t in range(12)]
    rows = [("Training and normal test", seq), ("Gap test", seq[:6] + [None] * 4 + seq[6:])]
    for r, (lab, frames) in enumerate(rows):
        y = 1.5 - r * 1.5
        ax.text(-0.4, y + w / 2, lab, ha="right", va="center", fontsize=14, color=INK)
        for t, c in enumerate(frames):
            x = t * step
            if c is None:
                ax.add_patch(Rectangle((x, y), w, w, facecolor="white", edgecolor="#9e9e9e", lw=1.4, ls=(0, (3, 2))))
            else:
                ax.add_patch(Rectangle((x, y), w, w, facecolor=c, edgecolor="white", lw=2))
    gx0, gx1 = 6 * step, 9 * step + w
    ax.annotate("", xy=(gx0, -0.25), xytext=(gx1, -0.25), arrowprops=dict(arrowstyle="-", color=INK, lw=1.4))
    ax.text((gx0 + gx1) / 2, -0.55, "0 to 16 empty frames, no events", ha="center", va="top", fontsize=12.5, color=INK)
    for i, name in enumerate(["gesture 1", "gesture 2", "gesture 3"]):
        ax.text(i * 4 * step + 2 * step - 0.1, 2.5, name, ha="center", fontsize=10.5, color=G[i], fontweight="bold")
    ax.text(16.3 * step, 0.4, "label = order\n1 → 2 → 3", ha="left", va="center", fontsize=12.5, color=MUTED)
    ax.set_xlim(-6.8, 19)
    ax.set_ylim(-1.2, 2.9)
    ax.axis("off")
    save(fig, "gap_test_v1.png")


# v2: event-raster look, events as dots over time, an empty band for the gap
def v2():
    random.seed(4)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    segs = [(0, 4, G[0], "gesture 1"), (4, 8, G[1], "gesture 2"), (12, 16, G[2], "gesture 3")]
    for x0, x1, c, name in segs:
        n = 260
        xs = [random.uniform(x0, x1) for _ in range(n)]
        base = {G[0]: 0.3, G[1]: 0.55, G[2]: 0.75}[c]
        ys = [min(0.98, max(0.02, random.gauss(base + 0.15 * ((x - x0) / 4 - 0.5), 0.12))) for x in xs]
        ax.scatter(xs, ys, s=6, color=c, alpha=0.8, edgecolor="none")
        ax.text((x0 + x1) / 2, 1.07, name, ha="center", fontsize=12.5, color=c, fontweight="bold")
    ax.add_patch(Rectangle((8, 0), 4, 1, facecolor="#f2f2f2", edgecolor="none"))
    ax.text(10, 0.5, "inserted gap\nno events", ha="center", va="center", fontsize=12.5, color=MUTED)
    ax.annotate("", xy=(16.4, -0.12), xytext=(0, -0.12), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    ax.text(16.5, -0.12, "time", va="center", fontsize=12, color=MUTED)
    ax.text(-0.3, 0.5, "pixels", rotation=90, ha="right", va="center", fontsize=12, color=MUTED)
    ax.text(0, -0.38, "The model must remember gestures 1 and 2 across the silence to name the order 1 → 2 → 3.",
            fontsize=12, color=INK)
    ax.set_xlim(-0.8, 17.5)
    ax.set_ylim(-0.5, 1.2)
    ax.axis("off")
    save(fig, "gap_test_v2.png")


# v3: all four tests in a grid of small panels with one-line meaning each
def v3():
    seq = [G[t * 3 // 12] for t in range(12)]
    tests = [("Original", seq, "baseline accuracy"),
             ("Gap", seq[:6] + [None] * 4 + seq[6:], "is memory kept through silence?"),
             ("Reverse", seq[::-1], "does the model use order?"),
             ("Shuffle", [seq[i] for i in (7, 2, 10, 0, 5, 11, 3, 8, 1, 9, 6, 4)], "does it use timing at all?")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 3.6))
    for ax, (name, frames, q) in zip(axes.flat, tests):
        for t, c in enumerate(frames):
            if c is None:
                ax.add_patch(Rectangle((t, 0), 0.82, 0.82, facecolor="white", edgecolor="#9e9e9e", lw=1.2, ls=(0, (3, 2))))
            else:
                ax.add_patch(Rectangle((t, 0), 0.82, 0.82, facecolor=c, edgecolor="white", lw=1.5))
        ax.text(0, 1.25, name, fontsize=14, fontweight="bold", color=INK)
        ax.text(0, -0.55, q, fontsize=12, color=MUTED)
        ax.set_xlim(-0.2, 16.2)
        ax.set_ylim(-0.9, 1.7)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.08, hspace=0.35)
    save(fig, "gap_test_v3.png")


if __name__ == "__main__":
    v1(); v2(); v3()
