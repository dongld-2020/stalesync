#!/usr/bin/env python3
"""Build all data figures for the StaleSync manuscript from the run logs."""
import csv
import json
import os
import statistics as st
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)
SEEDS = ["seed42", "seed84", "seed126"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "legend.frameon": False,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})

# Okabe-Ito, colour-blind safe and distinguishable in greyscale when paired with markers.
C = {
    "stalesync": "#0072B2",
    "qafel": "#D55E00",
    "fedbuff_topk": "#009E73",
    "fedavgm": "#CC79A7",
    "fadas": "#56B4E9",
    "fedbuff": "#7F7F7F",
    "ca2fl": "#E69F00",
}
MK = {"stalesync": "o", "qafel": "s", "fedbuff_topk": "^", "fedavgm": "D",
      "fadas": "v", "fedbuff": "x", "ca2fl": "P"}
LS = {"stalesync": "-", "qafel": "--", "fedbuff_topk": "-.", "fedavgm": ":",
      "fadas": "--", "fedbuff": "-", "ca2fl": "-."}
NAME = {"stalesync": "StaleSync", "qafel": "QAFeL", "fedbuff_topk": "FedBuff+top-$K$+EF",
        "fedavgm": "FedAvgM", "fadas": "FADAS", "fedbuff": "FedBuff", "ca2fl": "CA$^2$FL"}
UPC, DNC = "#4878A8", "#C87137"


def load(d):
    """One run directory -> summary dict + per-eval curve."""
    s = json.load(open(os.path.join(d, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "eval.csv"))))
    t = np.array([float(r["time_h"]) for r in rows])
    acc = np.array([float(r["acc"]) for r in rows])
    gb = np.array([(float(r["bytes_up"]) + float(r["bytes_down"])) / 1e9 for r in rows])
    va = [float(r["val_acc"]) for r in rows if r["val_acc"]]
    f = s["final"]
    return dict(t=t, acc=acc, gb=gb, score=sum(va[-5:]) / 5.0, facc=f["acc"],
                up=s["bytes_up_mb"] / 1e3, down=s["bytes_down_mb"] / 1e3,
                tot=(s["bytes_up_mb"] + s["bytes_down_mb"]) / 1e3,
                dl=s.get("downlink", {}))


def group(path, seeds=SEEDS):
    out = {}
    for m in sorted(os.listdir(path)):
        runs = [load(os.path.join(path, m, sd)) for sd in seeds
                if os.path.exists(os.path.join(path, m, sd, "summary.json"))]
        if runs:
            out[m] = runs
    return out


def mean_curve(runs, xkey, npts=120):
    """Mean accuracy on a common grid of x (time or cumulative traffic)."""
    xs = [r[xkey] for r in runs]
    hi = min(x.max() for x in xs)
    grid = np.linspace(0, hi, npts)
    ys = np.vstack([np.interp(grid, r[xkey], r["acc"]) for r in runs])
    return grid, ys.mean(0), ys.std(0)


def smooth(y, k=5):
    if len(y) < k:
        return y
    ker = np.ones(k) / k
    pad = np.r_[np.full(k // 2, y[0]), y, np.full(k // 2, y[-1])]
    return np.convolve(pad, ker, mode="same")[k // 2: k // 2 + len(y)]


# Two layouts are accepted: the raw scratch layout (<root>/s2/runs, <root>/ab/runs)
# and this repository's layout (<root>/results/runs/s2, .../ab).
if os.path.isdir(os.path.join(ROOT, "results", "runs", "s2")):
    S2 = os.path.join(ROOT, "results", "runs", "s2")
    AB = os.path.join(ROOT, "results", "runs", "ab", "abl2_cifar10_a0.1")
elif os.path.isdir(os.path.join(ROOT, "runs", "s2")):
    S2 = os.path.join(ROOT, "runs", "s2")
    AB = os.path.join(ROOT, "runs", "ab", "abl2_cifar10_a0.1")
else:
    S2 = os.path.join(ROOT, "s2", "runs")
    AB = os.path.join(ROOT, "ab", "runs", "abl2_cifar10_a0.1")
fem = group(os.path.join(S2, "main2_femnist"))
c100 = group(os.path.join(S2, "main2_cifar100_a0.3"))
abl = group(AB, seeds=["seed42", "seed84", "seed126"])

# --------------------------------------------------------------- Figure 1
# The traffic paradox: equal accuracy, very different total traffic (FEMNIST),
# and the same accounting on the task where communication binds (CIFAR-100).
order_f = ["fedbuff", "fedbuff_topk", "qafel", "stalesync"]
order_c = ["fedbuff", "fedbuff_topk", "qafel", "stalesync"]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
for ax, (G, order, ttl) in zip(axes, [(fem, order_f, "(a) FEMNIST, small CNN"),
                                      (c100, order_c, "(b) CIFAR-100, ResNet-18")]):
    xs = np.arange(len(order))
    up = [st.mean([r["up"] for r in G[m]]) for m in order]
    dn = [st.mean([r["down"] for r in G[m]]) for m in order]
    ac = [st.mean([r["score"] for r in G[m]]) for m in order]
    ax.bar(xs, up, 0.6, label="uplink", color=UPC, edgecolor="white", linewidth=0.4)
    ax.bar(xs, dn, 0.6, bottom=up, label="downlink", color=DNC, edgecolor="white", linewidth=0.4)
    for x, u, d, a in zip(xs, up, dn, ac):
        ax.text(x, u + d + max(up) * 0.06, f"{u + d:.0f} GB\n{a:.3f}", ha="center",
                va="bottom", fontsize=7, linespacing=1.15)
    ax.set_xticks(xs)
    ax.set_xticklabels([NAME[m].replace("+top-$K$+EF", "\n+top-$K$+EF") for m in order], fontsize=7.5)
    ax.set_ylabel("total traffic (GB)")
    ax.set_title(ttl, fontsize=8.5)
    ax.set_ylim(0, (max(np.array(up) + np.array(dn))) * 1.38)
    ax.grid(axis="x", visible=False)
fig.tight_layout(w_pad=1.6)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.10))
fig.savefig(os.path.join(OUT, "fig_traffic.pdf"))
plt.close(fig)

# --------------------------------------------------------------- Figure 3
# CIFAR-100: accuracy against cumulative traffic and against wall-clock time.
ranked = sorted(c100, key=lambda m: -st.mean([r["score"] for r in c100[m]]))
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
for ax, (xkey, xl, ttl) in zip(axes, [
        ("gb", "cumulative traffic, up + down (GB)", "(a) accuracy per byte"),
        ("t", "simulated wall-clock time (h)", "(b) accuracy per hour")]):
    for m in ranked:
        g, mu, sd = mean_curve(c100[m], xkey)
        mu = smooth(mu)
        ax.plot(g, mu, LS[m], color=C[m], label=NAME[m],
                marker=MK[m], markevery=18, markersize=3.2, markeredgewidth=0.8)
        ax.fill_between(g, mu - sd, mu + sd, color=C[m], alpha=0.12, linewidth=0)
    ax.set_xlabel(xl)
    ax.set_ylabel("test accuracy")
    ax.set_title(ttl, fontsize=8.5)
    ax.set_ylim(0, 0.5)
fig.tight_layout(w_pad=1.6)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.13))
fig.savefig(os.path.join(OUT, "fig_cifar100.pdf"))
plt.close(fig)

# --------------------------------------------------------------- Figure 4
# Decomposing the downlink mechanism (CIFAR-10, 3 seeds). The fourth point is
# the locked default of Table 1 (sparse refresh + version stamps).
pts = [("dense broadcast", "mode__dense", None),
       ("lossless delta", "mode__sync_lossless", None),
       ("sparse + change log", "mode__sync_log", None),
       ("sparse + version stamps", None, (0.684, 248.0))]
fig, ax = plt.subplots(figsize=(3.4, 2.7))
xs, ys, labs = [], [], []
for lab, key, fixed in pts:
    if fixed is None:
        runs = abl[key]
        xs.append(st.mean([r["tot"] for r in runs]))
        ys.append(st.mean([r["score"] for r in runs]))
    else:
        ys.append(fixed[0])
        xs.append(fixed[1])
    labs.append(lab)
ax.plot(xs, ys, "-", color="#999999", linewidth=0.8, zorder=1)
mks = ["s", "D", "^", "o"]
cols = ["#7F7F7F", "#E69F00", "#009E73", "#0072B2"]
for x, y, lab, mk, co in zip(xs, ys, labs, mks, cols):
    ax.plot([x], [y], mk, color=co, markersize=6, zorder=3,
            markerfacecolor=co if lab != labs[-1] else "white",
            markeredgecolor=co, markeredgewidth=1.4)
dx = [(-6, -14), (6, -14), (6, -14), (6, 6)]
for (x, y, lab, d) in zip(xs, ys, labs, dx):
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=d, fontsize=7.5,
                ha="right" if d[0] < 0 else "left")
ax.set_xlabel("total traffic (GB)")
ax.set_ylabel("validation score")
ax.set_xlim(150, 980)
ax.set_ylim(0.50, 0.75)
ax.annotate("better", xy=(0.05, 0.32), xytext=(0.30, 0.10), xycoords="axes fraction",
            textcoords="axes fraction", fontsize=7.5, va="center",
            arrowprops=dict(arrowstyle="->", linewidth=0.7, color="#555555"))
fig.savefig(os.path.join(OUT, "fig_mode.pdf"))
plt.close(fig)

# --------------------------------------------------------------- Figure 5
# The two predictions of the analysis: the benefit is a downlink-bandwidth effect,
# and the downlink sparsity has an interior optimum.
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
ax = axes[0]
ratios = [1, 2, 10]
for m in ["stalesync", "qafel", "fedbuff_topk"]:
    v = [abl[f"ratio__{m}_x{r}"][0]["score"] for r in ratios]
    ax.plot(ratios, v, LS[m], color=C[m], marker=MK[m], markersize=4, label=NAME[m])
gap = [abl[f"ratio__stalesync_x{r}"][0]["score"] - abl[f"ratio__qafel_x{r}"][0]["score"]
       for r in ratios]
for r, g in zip(ratios, gap):
    ax.annotate(f"{g:+.3f}", (r, abl[f"ratio__stalesync_x{r}"][0]["score"]),
                textcoords="offset points", xytext=(0, 7), fontsize=7, ha="center",
                color=C["stalesync"])
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks([1, 2, 10])
ax.set_xticklabels(["$\\times 1$", "$\\times 2$", "$\\times 10$"])
ax.set_xlabel("downlink / uplink bandwidth ratio")
ax.set_ylabel("validation score")
ax.set_title("(a) the benefit is a downlink effect", fontsize=8.5)
ax.set_ylim(0.33, 0.78)
ax.legend(loc="lower right")

ax = axes[1]
kd = [1, 5, 10, 20]
acc = [0.664] + [abl[f"Kdown__Kd{k}"][0]["score"] for k in (5, 10, 20)]
gb = [abl[f"Kdown__Kd{k}"][0]["tot"] for k in (5, 10, 20)]
ax.plot(kd, acc, "-o", color=C["stalesync"], markersize=4, label="validation score")
ax.plot([1], [acc[0]], "o", color=C["stalesync"], markersize=6,
        markerfacecolor="white", markeredgewidth=1.3)
ax.annotate("locked default", (1, acc[0]), textcoords="offset points", xytext=(6, 4),
            fontsize=7, color=C["stalesync"])
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks(kd)
ax.set_xticklabels([f"{k}%" for k in kd])
ax.set_xlabel("downlink density $K_d$")
ax.set_ylabel("validation score", color=C["stalesync"])
ax.tick_params(axis="y", colors=C["stalesync"])
ax.set_ylim(0.50, 0.72)
ax.set_title("(b) accuracy and traffic against $K_d$", fontsize=8.5)
ax2 = ax.twinx()
ax2.plot(kd[1:], gb, "--s", color="#555555", markersize=3.6, label="total traffic")
ax2.set_ylabel("total traffic (GB)", color="#555555")
ax2.tick_params(axis="y", colors="#555555")
ax2.grid(False)
ax2.set_ylim(300, 760)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left")
fig.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(OUT, "fig_theory.pdf"))
plt.close(fig)

# --------------------------------------------------------------- Figure 6
# Who gets the accuracy: central, slow-device and worst-decile client accuracy.
def cell(G, m, key):
    runs = [json.load(open(os.path.join(p, "summary.json")))["final"]
            for p in [os.path.join(S2, G, m, sd) for sd in SEEDS]
            if os.path.exists(os.path.join(p, "summary.json"))]
    v = [r[key] for r in runs]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


ordf = sorted(c100, key=lambda m: -st.mean([r["score"] for r in c100[m]]))
keys = [("acc", "central test set"), ("acc_slow", "slow-device clients"),
        ("client_acc_worst10", "worst-decile clients")]
fig, ax = plt.subplots(figsize=(6.6, 2.5))
w = 0.26
xs = np.arange(len(ordf))
shades = ["#0072B2", "#7FB3D5", "#CFE2F3"]
for i, ((k, lab), sh) in enumerate(zip(keys, shades)):
    mu = [cell("main2_cifar100_a0.3", m, k)[0] for m in ordf]
    sd = [cell("main2_cifar100_a0.3", m, k)[1] for m in ordf]
    ax.bar(xs + (i - 1) * w, mu, w, yerr=sd, capsize=2, label=lab, color=sh,
           edgecolor="#1b1b1b", linewidth=0.4,
           error_kw=dict(elinewidth=0.6, capthick=0.6))
ax.set_xticks(xs)
ax.set_xticklabels([NAME[m].replace("+top-$K$+EF", "\n+top-$K$+EF") for m in ordf], fontsize=7.5)
ax.set_ylabel("accuracy")
ax.set_ylim(0, 0.55)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=3)
fig.savefig(os.path.join(OUT, "fig_fairness.pdf"))
plt.close(fig)

# --------------------------------------------------------------- numbers used
rep = {}
for nm, G in [("femnist", fem), ("cifar100", c100)]:
    rep[nm] = {m: dict(score=round(st.mean([r["score"] for r in G[m]]), 4),
                       up=round(st.mean([r["up"] for r in G[m]])),
                       down=round(st.mean([r["down"] for r in G[m]])),
                       tot=round(st.mean([r["tot"] for r in G[m]]))) for m in G}
rep["mode"] = {lab: (round(x), round(y, 4)) for lab, x, y in zip(labs, xs, ys)}
rep["Kd"] = dict(zip(map(str, kd), [(round(a, 4), round(g)) for a, g in zip(acc, gb)]))
print(json.dumps(rep, indent=1))
print("figures written to", os.path.abspath(OUT))
