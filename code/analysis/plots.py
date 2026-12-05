#!/usr/bin/env python
"""Figures from run logs (mean line + ±1 std band over seeds).

python analysis/plots.py --runs runs --out results/figs [--format pdf]

Per dataset group:
  acc_vs_time_<g>     global test accuracy vs simulated wall-clock (h)
  acc_vs_bytes_<g>    global test accuracy vs cumulative upload (GB, log x)
  acc_vs_steps_<g>    global test accuracy vs server steps (log x)
  clients_<g>         final mean / worst-10% client accuracy and per-device-class accuracy
  staleness_<g>       staleness histogram of the async methods (pooled over seeds)
Ablations: ablation_<factor> (final accuracy per setting).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis.aggregate import METHOD_LABEL, METHOD_ORDER  # noqa: E402
from stalebank.metrics import iter_runs, load_jsonl  # noqa: E402

# fixed method -> colour (categorical palette, fixed order; colour follows the method, never rank).
# 8 async methods take the 8 categorical slots; the 4 sync baselines share neutral greys and are told
# apart by line style (secondary encoding) -- never a generated 9th hue.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ASYNC = ["stalebank", "fedbuff", "fedbuff_m", "fedbuff_topk", "fedasync", "ca2fl", "fadas", "seafl"]
COLOR = {m: PALETTE[i] for i, m in enumerate(ASYNC)}
COLOR.update({"fedbuff_topk20": COLOR["fedbuff_topk"], "fedbuff_topk20_ef": COLOR["fedbuff_topk"],
              "fedavg": "#52514e", "fedprox": "#7a7974", "fedavgm": "#52514e", "selfdistillcore": "#7a7974"})
STYLE = {"fedavg": "--", "fedprox": "--", "fedavgm": "-.", "selfdistillcore": "-.", "fedbuff_topk20_ef": ":"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def setup() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "lines.linewidth": 1.6, "figure.dpi": 150, "savefig.bbox": "tight",
        "legend.frameon": False, "axes.axisbelow": True,
    })


def color(m: str) -> str:
    return COLOR.get(m, "#7a7974")


def collect(root: str) -> Dict[str, Dict[str, List[dict]]]:
    """group -> experiment -> list of runs {seed, method, evals, summary}"""
    out: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for d in iter_runs(root):
        with open(os.path.join(d, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        with open(os.path.join(d, "summary.json")) as f:
            summ = json.load(f)
        e = cfg["experiment"]
        out[str(e.get("group"))][e["name"]].append({"seed": cfg["seed"], "method": e.get("method", e["name"]),
                                                    "evals": load_jsonl(os.path.join(d, "eval.jsonl")),
                                                    "summary": summ, "ablation": e.get("ablation")})
    return out


def band(ax, xs: np.ndarray, ys: np.ndarray, label: str, c: str, ls: str = "-") -> None:
    m = np.nanmean(ys, 0)
    ax.plot(xs, m, color=c, ls=ls, label=label)
    if ys.shape[0] > 1:
        s = np.nanstd(ys, 0, ddof=1)
        ax.fill_between(xs, m - s, m + s, color=c, alpha=0.15, lw=0)


def on_grid(runs: List[dict], xkey: str, grid: np.ndarray) -> np.ndarray:
    ys = []
    for r in runs:
        x = np.array([e[xkey] for e in r["evals"]], dtype=float)
        y = np.array([e["acc"] if e["acc"] is not None else np.nan for e in r["evals"]], dtype=float)
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
        yi = np.interp(grid, x, y, left=np.nan, right=np.nan)
        ys.append(yi)
    return np.array(ys)


def ordered(exps: Dict[str, List[dict]]) -> List[str]:
    return sorted(exps, key=lambda e: (METHOD_ORDER.index(e) if e in METHOD_ORDER else 99, e))


def fig_curves(group: str, exps: Dict[str, List[dict]], out: str, fmt: str) -> None:
    specs = [("time_h", "Simulated wall-clock (h)", "acc_vs_time", False),
             ("bytes_up", "Cumulative upload (GB)", "acc_vs_bytes", True),
             ("version", "Server steps", "acc_vs_steps", True)]
    for xkey, xlabel, name, logx in specs:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for e in ordered(exps):
            runs = exps[e]
            xmax = min(max(ev[xkey] for ev in r["evals"]) for r in runs)
            xmin = 0.0
            if logx:
                pos = [ev[xkey] for r in runs for ev in r["evals"] if ev[xkey] > 0]
                if not pos or xmax <= 0:
                    continue
                xmin = max(min(pos), 1e-9)
                grid = np.geomspace(xmin, xmax, 200)
            else:
                grid = np.linspace(xmin, xmax, 200)
            ys = on_grid(runs, xkey, grid)
            xs = grid / 1e9 if xkey == "bytes_up" else grid
            band(ax, xs, 100 * ys, METHOD_LABEL.get(e, e), color(e), STYLE.get(e, "-" if e in COLOR else ":"))
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Global test accuracy (%)")
        ax.set_title(group, loc="left", color=INK)
        ax.legend(loc="lower right", ncol=1)
        fig.savefig(os.path.join(out, f"{name}_{group}.{fmt}"))
        plt.close(fig)


def fig_clients(group: str, exps: Dict[str, List[dict]], out: str, fmt: str) -> None:
    names = ordered(exps)
    metrics = [("client_acc_mean", "Client mean"), ("client_acc_worst10", "Worst-10% clients")]
    classes = sorted({k[4:] for e in names for r in exps[e] for k in r["summary"]["final"] if k.startswith("acc_")},
                     key=lambda c: ["fast", "medium", "slow"].index(c) if c in ("fast", "medium", "slow") else 9)
    metrics += [(f"acc_{c}", f"{c} devices") for c in classes]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.3 * len(metrics), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, title) in zip(axes, metrics):
        for i, e in enumerate(names):
            v = np.array([r["summary"]["final"].get(key) for r in exps[e]], dtype=float) * 100
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            ax.barh(i, v.mean(), xerr=v.std(ddof=1) if v.size > 1 else None, color=color(e), height=0.7,
                    error_kw={"elinewidth": 0.8, "ecolor": INK2})
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([METHOD_LABEL.get(e, e) for e in names])
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.set_xlabel("Accuracy (%)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"{group}: client-level accuracy (final model, per-client local test split)", x=0.01, y=1.06,
                 ha="left", fontsize=10)
    fig.savefig(os.path.join(out, f"clients_{group}.{fmt}"))
    plt.close(fig)


def fig_staleness(group: str, exps: Dict[str, List[dict]], out: str, fmt: str) -> None:
    hist_by = {}
    for e in ordered(exps):
        h: Dict[int, int] = defaultdict(int)
        for r in exps[e]:
            for k, v in r["summary"].get("staleness_hist", {}).items():
                h[int(k)] += v
        if h and max(h) > 0:  # sync methods have tau == 0 only
            hist_by[e] = h
    if not hist_by:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for e, h in hist_by.items():
        ks = np.arange(0, max(h) + 1)
        tot = sum(h.values())
        ax.step(ks, [h.get(int(k), 0) / tot for k in ks], where="mid", color=color(e), label=METHOD_LABEL.get(e, e))
    ax.set_yscale("log")
    ax.set_xlabel("Staleness tau (server steps)")
    ax.set_ylabel("Fraction of aggregated updates")
    ax.set_title(f"{group}: staleness distribution", loc="left")
    ax.legend()
    fig.savefig(os.path.join(out, f"staleness_{group}.{fmt}"))
    plt.close(fig)


def fig_ablation(group: str, exps: Dict[str, List[dict]], default: Optional[List[dict]], out: str, fmt: str) -> None:
    by_factor: Dict[str, List[tuple]] = defaultdict(list)
    for e, runs in exps.items():
        ab = runs[0]["ablation"] or {}
        by_factor[ab.get("factor", "?")].append((str(ab.get("value")), runs, ab.get("default")))
    for factor, items in by_factor.items():
        if default and items[0][2] is not None:
            items = [(f"{items[0][2]} (default)", default, None)] + items
        fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(items), 2.8))
        for i, (lab, runs, _) in enumerate(items):
            v = np.array([r["summary"]["final"].get("acc") for r in runs], dtype=float) * 100
            v = v[np.isfinite(v)]
            c = PALETTE[0] if "(default)" in lab else "#86b6ef"
            if v.size:
                ax.bar(i, v.mean(), yerr=v.std(ddof=1) if v.size > 1 else None, color=c, width=0.7,
                       error_kw={"elinewidth": 0.8, "ecolor": INK2})
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([it[0] for it in items], rotation=30, ha="right")
        ax.set_ylabel("Final accuracy (%)")
        ax.set_title(f"Ablation: {factor}", loc="left")
        ax.grid(axis="x", visible=False)
        vals = [r["summary"]["final"].get("acc") for _, rr, _ in items for r in rr]
        vals = [100 * x for x in vals if x is not None]
        if vals:
            ax.set_ylim(max(0, min(vals) - 5), min(100, max(vals) + 3))
        fig.savefig(os.path.join(out, f"ablation_{factor}.{fmt}"))
        plt.close(fig)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/figs")
    ap.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    ap.add_argument("--ablation-dataset", default="cifar10_a0.1")
    args = ap.parse_args(argv)
    setup()
    os.makedirs(args.out, exist_ok=True)
    data = collect(args.runs)
    for group, exps in data.items():
        if group.startswith("pilot"):
            continue
        if group.startswith("ablation"):
            default = data.get(args.ablation_dataset, {}).get("stalebank")
            fig_ablation(group, exps, default, args.out, args.format)
            continue
        fig_curves(group, exps, args.out, args.format)
        fig_clients(group, exps, args.out, args.format)
        fig_staleness(group, exps, args.out, args.format)
    print(f"figures -> {args.out}/")


if __name__ == "__main__":
    main()
