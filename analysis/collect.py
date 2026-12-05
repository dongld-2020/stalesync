#!/usr/bin/env python3
"""Flatten every run under results/runs into two tidy CSV files.

    python3 analysis/collect.py results/runs results/tables

Writes
  runs_all.csv      one row per (group, arm, seed) with the headline metrics
  summary_mean.csv  one row per (group, arm): mean and sd over the seeds

Every number quoted in the paper can be recomputed from these two files.
"""
import csv
import json
import os
import statistics as st
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/runs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/tables"
os.makedirs(OUT, exist_ok=True)

FIELDS = ["stage", "group", "arm", "seed", "score", "test_acc", "acc_slow", "acc_fast",
          "acc_medium", "worst10", "up_gb", "down_gb", "total_gb", "uploads",
          "server_steps", "downlink_mode", "download_frac", "refresh_density",
          "diverged", "stop_reason"]


def walk(src):
    """Yield (stage, group, arm, seed, run_dir) for every run that has a summary."""
    for stage in sorted(os.listdir(src)):
        gdir = os.path.join(src, stage)
        if not os.path.isdir(gdir):
            continue
        for group in sorted(os.listdir(gdir)):
            adir = os.path.join(gdir, group)
            if not os.path.isdir(adir):
                continue
            for arm in sorted(os.listdir(adir)):
                sdir = os.path.join(adir, arm)
                if not os.path.isdir(sdir):
                    continue
                for seed in sorted(os.listdir(sdir)):
                    d = os.path.join(sdir, seed)
                    if os.path.exists(os.path.join(d, "summary.json")):
                        yield stage, group, arm, seed, d


def row(stage, group, arm, seed, d):
    s = json.load(open(os.path.join(d, "summary.json")))
    f = s["final"]
    dl = s.get("downlink", {}) or {}
    with open(os.path.join(d, "eval.csv")) as fh:
        va = [float(r["val_acc"]) for r in csv.DictReader(fh) if r["val_acc"]]
    return dict(
        stage=stage, group=group, arm=arm, seed=seed,
        # "score" is the selection metric used throughout the paper: validation
        # accuracy averaged over the last five evaluations of the run.
        score=round(sum(va[-5:]) / 5.0, 4) if va else "",
        test_acc=round(f["acc"], 4),
        acc_slow=round(f.get("acc_slow", float("nan")), 4),
        acc_fast=round(f.get("acc_fast", float("nan")), 4),
        acc_medium=round(f.get("acc_medium", float("nan")), 4),
        worst10=round(f.get("client_acc_worst10", float("nan")), 4),
        up_gb=round(s["bytes_up_mb"] / 1e3, 2),
        down_gb=round(s["bytes_down_mb"] / 1e3, 2),
        total_gb=round((s["bytes_up_mb"] + s["bytes_down_mb"]) / 1e3, 2),
        uploads=s["uploads"], server_steps=s["server_steps"],
        downlink_mode=dl.get("mode", ""),
        download_frac=dl.get("mean_download_frac", ""),
        refresh_density=dl.get("mean_refresh_density", ""),
        diverged=s["diverged"], stop_reason=s["stop_reason"],
    )


rows = [row(*r) for r in walk(SRC)]
rows.sort(key=lambda r: (r["stage"], r["group"], r["arm"], r["seed"]))
with open(os.path.join(OUT, "runs_all.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, FIELDS)
    w.writeheader()
    w.writerows(rows)

NUM = ["score", "test_acc", "acc_slow", "worst10", "up_gb", "down_gb", "total_gb"]
agg, order = {}, []
for r in rows:
    k = (r["stage"], r["group"], r["arm"])
    if k not in agg:
        agg[k] = []
        order.append(k)
    agg[k].append(r)

with open(os.path.join(OUT, "summary_mean.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["stage", "group", "arm", "n_seeds"]
               + sum([[c + "_mean", c + "_sd"] for c in NUM], []))
    for k in order:
        g = agg[k]
        out = list(k) + [len(g)]
        for c in NUM:
            v = [x[c] for x in g if x[c] != ""]
            out += [round(st.mean(v), 4) if v else "",
                    round(st.stdev(v), 4) if len(v) > 1 else 0.0]
        w.writerow(out)

print(f"{len(rows)} runs -> {OUT}/runs_all.csv, {OUT}/summary_mean.csv")
