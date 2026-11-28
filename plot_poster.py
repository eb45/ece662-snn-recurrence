"""
Poster and slide figures built from results/. Run collect_results.py first.

    python plot_poster.py              # writes figs/poster/*.png

Figures
  order_matters.png    accuracy per arm on DVS128 vs DVS-GC 96-u (dumbbell)
  tradeoff.png         96-u clean accuracy vs share kept at gap 8, per seed
  drift_fragility.png  96-u W_rec drift vs share kept at gap 8, per seed
  control_check.png    96-u seed 2026: control neuron variants vs learned W_rec
  efficiency.png       DVS128 SynOps per clip by arm, W_rec share labeled
  gap_test.png         schematic of the gap, reverse and shuffle tests

Colors: arms that never learn W_rec (A, B) are grays told apart by marker;
the three learned arms (C, D, E) use three hues that pass the colorblind
all-pairs check. Every mark is also direct-labeled.
"""

import csv
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figs", "poster")

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ARM = {  # color, marker, short label
    "A": ("#5c5c5c", "o", "A  control"),
    "B": ("#a3a3a3", "s", "B  frozen W_rec"),
    "C": ("#257de0", "o", "C  learned W_rec"),
    "D": ("#f47230", "D", "D  slow W_rec"),
    "E": ("#00b894", "^", "E  anchored W_rec"),
}
ARMS = list(ARM)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "axes.linewidth": 1,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 16,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def rows():
    with open(os.path.join(RES, "summary.csv")) as f:
        out = []
        for r in csv.DictReader(f):
            if (r["arm"] in ARM and r["epochs_done"] == r["epochs_planned"] == "64"
                    and r["seed"] in ("2026", "1", "2") and "debug" not in r["run"]):
                out.append(r)
        return out


def by(ds, arm, key, data):
    return [float(r[key]) for r in data if r["dataset"] == ds and r["arm"] == arm and r[key] != ""]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", os.path.join("figs", "poster", name))


# 1. Dumbbell: same arm on a task without order (DVS128) and with order (96-u)
def order_matters(data):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, arm in enumerate(reversed(ARMS)):
        c, m, lab = ARM[arm]
        a = 100 * st.mean(by("dvs128", arm, "final_test_acc", data))
        b = 100 * st.mean(by("dvsgc-96u", arm, "final_test_acc", data))
        ax.plot([b, a], [i, i], color=c, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([a], [i], s=130, facecolor="white", edgecolor=c, linewidth=2.5, marker=m, zorder=3)
        ax.scatter([b], [i], s=130, color=c, edgecolor="white", linewidth=2, marker=m, zorder=3)
        ax.text(b - 1.2, i, f"{b:.0f}%", ha="right", va="center", fontsize=13, color=INK)
        ax.text((a + b) / 2, i + 0.28, f"−{a - b:.0f} pts", ha="center", va="bottom", fontsize=12, color=MUTED)
    ax.set_yticks(range(len(ARMS)), [ARM[a][2] for a in reversed(ARMS)], fontsize=14, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(48, 97)
    ax.set_ylim(-0.6, len(ARMS) - 0.3)
    ax.set_xlabel("Final test accuracy (%), mean of 3 seeds")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.scatter([], [], s=110, facecolor="white", edgecolor=MUTED, linewidth=2, label="DVS128 (order not needed)")
    ax.scatter([], [], s=110, color=MUTED, label="DVS-GC 96-u (order needed)")
    ax.legend(loc="lower left", frameon=False, fontsize=12, bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("Without learned W_rec, accuracy collapses when order matters", pad=40)
    save(fig, "order_matters.png")


# 2 and 3. Scatter of 96-u per seed: x = clean acc or drift, y = share of gap-0 acc kept at gap 8
def kept(data, arm):
    return [float(r["gap8_acc"]) / float(r["gap0_acc"]) for r in data
            if r["dataset"] == "dvsgc-96u" and r["arm"] == arm and r["gap8_acc"]]


def tradeoff(data):
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    offsets = {"A": (8, -16), "B": (8, 8), "C": (-10, -26), "D": (10, -4), "E": (10, 8)}
    for arm in ARMS:
        c, m, lab = ARM[arm]
        x = [100 * v for v in by("dvsgc-96u", arm, "gap0_acc", data)]
        y = [100 * v for v in kept(data, arm)]
        ax.scatter(x, y, s=55, color=c, alpha=0.35, marker=m, edgecolor="none", zorder=2)
        mx, my = st.mean(x), st.mean(y)
        ax.scatter([mx], [my], s=190, color=c, marker=m, edgecolor="white", linewidth=2, zorder=3)
        ha = "right" if offsets[arm][0] < 0 else "left"
        ax.annotate(lab, (mx, my), xytext=offsets[arm], textcoords="offset points", ha=ha, fontsize=13, color=INK)
    ax.set_xlabel("Clean accuracy on DVS-GC 96-u (%)")
    ax.set_ylabel("Accuracy kept after an 8-frame gap (%)")
    ax.set_xlim(50, 92)
    ax.set_ylim(40, 82)
    ax.text(91.5, 41, "big = mean of 3 seeds, faint = each seed", ha="right", fontsize=11, color=MUTED)
    ax.set_title("The most accurate arm is the least robust to a pause")
    save(fig, "tradeoff.png")


def drift_fragility(data):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    a_keep = 100 * st.mean(kept(data, "A"))
    ax.axhline(a_keep, color=ARM["A"][0], ls="--", lw=1.5, zorder=1)
    ax.text(7.6, a_keep + 1, f"control (no W_rec): {a_keep:.0f}%", ha="right", fontsize=12, color=MUTED)
    for arm in "BCDE":
        c, m, lab = ARM[arm]
        x = by("dvsgc-96u", arm, "w_rec_drift_rel", data)
        y = [100 * v for v in kept(data, arm)]
        ax.scatter(x, y, s=110, color=c, marker=m, edgecolor="white", linewidth=1.5, zorder=3)
        anchor, dx, dy, ha = {"B": ((0, max(y)), -6, 16, "left"), "C": ((min(x), st.mean(y)), -14, 0, "right"),
                              "D": ((max(x), st.mean(y)), 14, 0, "left"), "E": ((max(x), st.mean(y)), 14, -4, "left")}[arm]
        ax.annotate(lab, anchor, xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=12, color=INK)
    ax.set_xlabel("How far W_rec moved from its start   ‖W_rec − W₀‖ / ‖W₀‖")
    ax.set_ylabel("Accuracy kept after an 8-frame gap (%)")
    ax.set_xlim(-0.4, 7.9)
    ax.set_ylim(35, 82)
    ax.set_title("The further W_rec drifts, the less memory survives a gap")
    save(fig, "drift_fragility.png")


# 4. Control variants vs learned W_rec, 96-u seed 2026 (tau runs are side runs, numbers from metrics.jsonl)
def control_check(data):
    c_acc = 100 * by("dvsgc-96u", "C", "final_test_acc", [r for r in data if r["seed"] == "2026"])[0]
    a_acc = 100 * by("dvsgc-96u", "A", "final_test_acc", [r for r in data if r["seed"] == "2026"])[0]
    items = [("IF neuron (no leak)", 18.1, "#c7c7c7"), ("LIF τ = 8", 54.6, "#c7c7c7"),
             ("LIF τ = 2  (arm A)", a_acc, ARM["A"][0]), ("LIF τ = 4  (best control)", 66.9, "#8a8a8a"),
             ("Learned W_rec  (arm C)", c_acc, ARM["C"][0])]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for i, (lab, v, col) in enumerate(items):
        ax.barh(i, v, color=col, height=0.62, edgecolor="white", linewidth=2)
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=13, color=INK)
    best = 66.9
    ax.annotate("", xy=(c_acc, 4.42), xytext=(best, 4.42),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5, shrinkA=0, shrinkB=0))
    ax.text((best + c_acc) / 2, 4.55, f"+{c_acc - best:.0f} pts", ha="center", va="bottom", fontsize=13, color=INK, fontweight="bold")
    ax.set_yticks(range(len(items)), [x[0] for x in items], fontsize=13, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 5.1)
    ax.set_xlabel("Test accuracy on DVS-GC 96-u (%), seed 2026")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Tuning the control's leak closes only part of the gap")
    save(fig, "control_check.png")


# 5. SynOps per test clip on DVS128
def efficiency():
    eff = {}
    with open(os.path.join(RES, "efficiency_table.csv")) as f:
        for r in csv.DictReader(f):
            eff[r["arm"]] = r
    runs = os.path.join(RES, "runs")
    rec_share = {}
    for arm, prefix in (("B", "rec_fc_frozen_s"), ("C", "rec_fc_s"), ("D", "rec_fc_rlr1e-4_s"), ("E", "rec_fc_wd1.0_anchor_s")):
        shares = []
        for s in ("2026", "1", "2"):
            p = os.path.join(runs, prefix + s, "efficiency.json")
            if os.path.exists(p):
                m = json.load(open(p))["metrics"]
                shares.append(m["recurrent_synops"]["mean"] / m["total_synops"]["mean"])
        if shares:
            rec_share[arm] = 100 * st.mean(shares)
    order = [a for a in ARMS if a in eff] + [k for k in eff if k.startswith("LTC")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, arm in enumerate(reversed(order)):
        r = eff[arm]
        v = float(r["total_synops_mean"]) / 1e6
        sd = float(r["total_synops_std"]) / 1e6
        col = ARM[arm][0] if arm in ARM else "#3d3d3d"
        lab = ARM[arm][2] if arm in ARM else f"{arm}  (feed-forward)"
        ax.barh(i, v, xerr=sd, color=col, height=0.62, edgecolor="white", linewidth=2,
                error_kw=dict(ecolor=MUTED, lw=1.2, capsize=3))
        note = f"{v:,.0f} M"
        if arm in rec_share:
            note += f"   (W_rec: {rec_share[arm]:.2f}%)"
        if arm.startswith("LTC") and float(r["gate_dense_macs_mean"]) > 0:
            note += f"   + {float(r['gate_dense_macs_mean']) / 1e9:.1f} G dense gate MACs"
        ax.text(v + sd + 15, i, note, va="center", fontsize=12, color=INK)
        ax.text(-12, i, lab, va="center", ha="right", fontsize=13, color=INK)
    ax.set_yticks([])
    ax.set_xlim(0, 2300)
    ax.set_xlabel("Synaptic operations per test clip (millions), DVS128, mean ± std over 3 seeds")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Recurrence adds almost no compute", pad=12)
    save(fig, "efficiency.png")


# 6. Schematic of the test-time manipulations (no data)
def gap_test():
    gest = ["#257de0", "#f47230", "#00b894"]  # three gestures in a chain
    T = 12
    seq = [gest[t * 3 // T] for t in range(T)]
    rows_ = [("Original clip", seq),
             ("Gap: empty frames inserted mid-clip", seq[:6] + [None] * 4 + seq[6:]),
             ("Reverse: frames in reverse order", seq[::-1]),
             ("Shuffle: frames in random order", [seq[i] for i in (7, 2, 10, 0, 5, 11, 3, 8, 1, 9, 6, 4)])]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    w, h, gap = 0.62, 0.62, 0.1
    for r, (lab, frames) in enumerate(rows_):
        y = (len(rows_) - 1 - r) * 1.15
        ax.text(-0.3, y + h / 2, lab, ha="right", va="center", fontsize=13, color=INK)
        for t, col in enumerate(frames):
            x = t * (w + gap)
            if col is None:
                ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="#9e9e9e", linewidth=1.2, linestyle=(0, (3, 2))))
            else:
                ax.add_patch(Rectangle((x, y), w, h, facecolor=col, edgecolor="white", linewidth=2))
    ax.text(0, -0.55, "Each square is one frame. Colors are the gestures in a DVS-GC chain; the label is their order.",
            fontsize=11.5, color=MUTED)
    ax.set_xlim(-6.3, 16 * (w + gap))
    ax.set_ylim(-0.8, 4.2)
    ax.axis("off")
    ax.set_title("Test-time checks of temporal memory (no retraining)", loc="left", x=0.0)
    save(fig, "gap_test.png")


if __name__ == "__main__":
    d = rows()
    order_matters(d)
    tradeoff(d)
    drift_fragility(d)
    control_check(d)
    efficiency()
    gap_test()
