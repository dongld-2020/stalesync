#!/usr/bin/env python
"""Aggregate run logs into tables (mean +- std over seeds, std = run-to-run sample std, ddof=1).

python analysis/aggregate.py --runs runs --out results

Writes
  <out>/runs.csv            one row per (group, experiment, seed)
  <out>/summary.csv         grouped mean/std/n per (group, experiment)
  <out>/main_<group>.md/.tex  main comparison table per dataset
  <out>/ablation_<factor>.md/.tex  one table per ablation factor (default point taken from main/<ABL_DS>/stalebank)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stalebank.metrics import first_crossing, iter_runs, load_jsonl, staleness_summary  # noqa: E402

METHOD_ORDER = ["stalebank", "fedbuff", "fedbuff_m", "fedbuff_topk", "fedbuff_topk20", "fedbuff_topk20_ef",
                "fedasync", "ca2fl", "fadas", "seafl", "fedavg", "fedprox", "fedavgm", "selfdistillcore"]
METHOD_LABEL = {"stalebank": "StaleBank (ours)", "fedbuff": "FedBuff", "fedbuff_m": "FedBuff-M",
                "fedbuff_topk": "FedBuff + top-K", "fedbuff_topk20": "FedBuff + top-20%",
                "fedbuff_topk20_ef": "FedBuff + top-20% + EF", "ca2fl": "CA2FL", "fadas": "FADAS", "seafl": "SEAFL",
                "fedasync": "FedAsync", "fedavg": "FedAvg (sync)", "fedprox": "FedProx (sync)",
                "fedavgm": "FedAvgM (sync)", "selfdistillcore": "SelfDistillCore (sync)"}
# columns reported (key, header, scale, higher_is_better)
MAIN_COLS = [("final_acc", "Acc. (%)", 100, True), ("client_acc_mean", "Client mean (%)", 100, True),
             ("client_acc_worst10", "Worst-10% (%)", 100, True), ("acc_slow", "Slow-class (%)", 100, True),
             ("t2t_0", "Time-to-T1 (h)", 1, False), ("b2t_0", "MB-to-T1", 1, False),
             ("t2t_1", "Time-to-T2 (h)", 1, False),
             ("bytes_up_mb", "Upload (GB)", 1e-3, False), ("stale_mean", "Mean tau", 1, False)]


def load_run(d: str) -> Dict[str, Any]:
    with open(os.path.join(d, "summary.json")) as f:
        s = json.load(f)
    with open(os.path.join(d, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    fin = s.get("final", {})
    st = staleness_summary(s.get("staleness_hist", {}))
    row: Dict[str, Any] = {
        "group": cfg["experiment"].get("group"), "experiment": cfg["experiment"]["name"],
        "method": cfg["experiment"].get("method"), "seed": cfg["seed"], "dir": d,
        "final_acc": fin.get("acc"), "best_acc": s.get("best_acc"), "final_loss": fin.get("loss"),
        "client_acc_mean": fin.get("client_acc_mean"), "client_acc_worst10": fin.get("client_acc_worst10"),
        "bytes_up_mb": s.get("bytes_up_mb"), "bytes_down_mb": s.get("bytes_down_mb"),
        "server_steps": s.get("server_steps"), "uploads": s.get("uploads"), "failed": s.get("failed"),
        "diverged": s.get("diverged"), "sim_time_h": s.get("sim_time_h"), "wall_h": s.get("wall_time_s", 0) / 3600,
        "stale_mean": st["mean"], "stale_p90": st["p90"], "stale_max": st["max"],
    }
    for k, v in fin.items():
        if k.startswith("acc_"):
            row[k] = v
    ev = load_jsonl(os.path.join(d, "eval.jsonl"))
    row["_evals"] = [(e["time_h"], e["bytes_up"] / 1e6, e["acc"]) for e in ev]
    abl = cfg["experiment"].get("ablation")
    if abl:
        row.update({"abl_factor": abl.get("factor"), "abl_value": str(abl.get("value")),
                    "abl_default": abl.get("default")})
    for i, (tgt, v) in enumerate(sorted(s.get("targets", {}).items(), key=lambda kv: float(kv[0]))):
        row[f"target_{i}"] = float(tgt)
        row[f"t2t_{i}"] = v.get("time_h")
        row[f"b2t_{i}"] = v.get("bytes_up_mb")
    return row


def mean_std(x: pd.Series) -> tuple:
    v = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan"), int(v.size)


def fmt(m: float, s: float, scale: float, n: int, n_tot: int, prec: int = 2) -> str:
    if not math.isfinite(m):
        return "n/r" if n_tot else "--"
    body = f"{m * scale:.{prec}f}" + (f" ± {s * scale:.{prec}f}" if math.isfinite(s) else "")
    return body + (f" ({n}/{n_tot})" if n < n_tot else "")


def grouped(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    num_cols = [c for c in df.columns if c not in ("group", "experiment", "method", "seed", "dir", "abl_factor",
                                                   "abl_value", "abl_default", "diverged") and pd.api.types.is_numeric_dtype(df[c])]
    for (g, e), sub in df.groupby(["group", "experiment"], sort=False):
        r: Dict[str, Any] = {"group": g, "experiment": e, "method": sub["method"].iloc[0], "n_seeds": len(sub),
                             "seeds": ",".join(str(s) for s in sorted(sub["seed"])),
                             "n_diverged": int(sub["diverged"].fillna(False).astype(bool).sum())}
        for c in ("abl_factor", "abl_value"):
            if c in sub:
                r[c] = sub[c].iloc[0]
        for c in num_cols:
            m, s, n = mean_std(sub[c])
            r[f"{c}_mean"], r[f"{c}_std"], r[f"{c}_n"] = m, s, n
        out.append(r)
    return pd.DataFrame(out)


def render(rows: List[Dict[str, Any]], cols, title: str, out_base: str, first_header: str) -> None:
    head = [first_header] + [c[1] for c in cols]
    # bold the best mean per column
    best: Dict[str, Optional[float]] = {}
    for key, _, _, hib in cols:
        vals = [r[f"{key}_mean"] for r in rows if f"{key}_mean" in r and math.isfinite(r[f"{key}_mean"])]
        best[key] = (max(vals) if hib else min(vals)) if vals else None
    md = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for r in rows:
        cells_md, cells_tex = [r["label"]], [r["label"].replace("%", "\\%").replace("_", "\\_")]
        for key, _, scale, _ in cols:
            m, s, n = r.get(f"{key}_mean", float("nan")), r.get(f"{key}_std", float("nan")), r.get(f"{key}_n", 0)
            txt = fmt(m, s, scale, n, r["n_seeds"])
            is_best = best[key] is not None and math.isfinite(m) and m == best[key]
            cells_md.append(f"**{txt}**" if is_best else txt)
            t = txt.replace("±", "$\\pm$")
            cells_tex.append(f"\\textbf{{{t}}}" if is_best else t)
        md.append("| " + " | ".join(cells_md) + " |")
        tex.append(" & ".join(cells_tex) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    md.append("")
    md.append("mean ± std over seeds (sample std); (k/n) = only k of n seeds reached the target / logged the value; "
              "n/r = not reached.")
    with open(out_base + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    with open(out_base + ".tex", "w") as f:
        f.write("\n".join(tex) + "\n")


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ablation-dataset", default="cifar10_a0.1")
    ap.add_argument("--rel-targets", type=float, nargs="+", default=[0.90, 0.95],
                    help="targets as fractions of the reference method's mean final test accuracy (D-M2)")
    ap.add_argument("--ref-method", default="fedbuff")
    args = ap.parse_args(argv)
    rows = [load_run(d) for d in iter_runs(args.runs)]
    rows = [r for r in rows if not str(r["group"]).startswith("pilot")]  # pilot: analysis/select_best.py
    if not rows:
        print(f"no finished runs under {args.runs}")
        return pd.DataFrame()
    os.makedirs(args.out, exist_ok=True)
    # relative targets (D-M2): T_i = frac_i x mean final acc of the reference method on that dataset;
    # ablations use the targets of their dataset
    ref: Dict[str, float] = {}
    for grp in {r["group"] for r in rows}:
        fin = [r["final_acc"] for r in rows if r["group"] == grp and r["experiment"] == args.ref_method
               and r["final_acc"] is not None]
        if fin:
            ref[grp] = float(np.mean(fin))
    for r in rows:
        key = r["group"] if r["group"] in ref else str(r["group"]).replace("ablation_", "")
        if key not in ref:
            continue
        ts, bs, accs = zip(*r["_evals"]) if r["_evals"] else ((), (), ())
        accs = [a if a is not None else float("nan") for a in accs]
        for i, frac in enumerate(args.rel_targets):
            r[f"target_{i}"] = frac * ref[key]
            r[f"t2t_{i}"] = first_crossing(ts, accs, frac * ref[key])
            r[f"b2t_{i}"] = first_crossing(bs, accs, frac * ref[key])
    for r in rows:
        r.pop("_evals", None)
    df = pd.DataFrame(rows).sort_values(["group", "experiment", "seed"])
    df.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    g = grouped(df)
    g.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    # targets differ per dataset: rename T1 in headers
    for grp, sub in g[~g["group"].astype(str).str.startswith("ablation")].groupby("group"):
        recs = sub.to_dict("records")
        recs.sort(key=lambda r: METHOD_ORDER.index(r["experiment"]) if r["experiment"] in METHOD_ORDER else 99)
        for r in recs:
            r["label"] = METHOD_LABEL.get(r["experiment"], r["experiment"])
        def tlabel(i: int) -> str:
            col = f"target_{i}"
            t = df[df["group"] == grp][col].dropna() if col in df else []
            return f"{100 * t.iloc[0]:.1f}%" if len(t) else f"T{i + 1}"
        cols = [(k, h.replace("T1", tlabel(0)).replace("T2", tlabel(1)), s, b) for k, h, s, b in MAIN_COLS]
        render(recs, cols, f"Main results -- {grp}", os.path.join(args.out, f"main_{grp}"), "Method")

    abl = g[g["group"].astype(str).str.startswith("ablation")]
    default = g[(g["group"] == args.ablation_dataset) & (g["experiment"] == "stalebank")].to_dict("records")
    if len(abl):
        defaults_label = {r["abl_factor"]: r["abl_default"] for r in rows if r.get("abl_factor") and r.get("abl_default")}
        for factor, sub in abl.groupby("abl_factor"):
            recs = sub.to_dict("records")
            for r in recs:
                r["label"] = f"{factor} = {r['abl_value']}"
            if default and factor in defaults_label:
                d = dict(default[0])
                d["label"] = f"{factor} = {defaults_label[factor]} (default)"
                recs = [d] + recs
            render(recs, MAIN_COLS[:4] + MAIN_COLS[4:7], f"Ablation -- {factor} ({args.ablation_dataset})",
                   os.path.join(args.out, f"ablation_{factor}"), "Setting")
    print(f"{len(df)} runs, {len(g)} experiments -> {args.out}/")
    return g


if __name__ == "__main__":
    main()
