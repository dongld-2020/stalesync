#!/usr/bin/env python
"""Pick the best pilot configuration per method and lock it (spec v2 "Hyper-parameters: pilot then lock").

Equal tuning budget (default): every method may have at most --max-trials (18) pilot trials; StaleBank's
18 follow the rule in scripts/make_configs.py (EF off, a = 0.5 fixed; K x lambda_final x lr).

Selection rule (README D-P1): score = mean *validation* accuracy over the last ``--window`` evaluation
points with simulated time <= ``--budget-h`` (one seed). Diverged / non-finite runs score -inf. Ties
are broken by lower upload volume at the budget, then by trial name. FedBuff+top-K is restricted to
StaleBank's selected K only with --equal-k (default since pilot v1: each method keeps its own best K).

Writes
  <locked-dir>/<method>.yaml       server-side hyper-params (strategy params, compression, prox_mu)
  <locked-dir>/<method>__lr.yaml   local lr (make_configs applies it to the CIFAR datasets only)
  <report>                         markdown table: best / runner-up / #trials / #diverged per method
and, unless --no-regen, re-runs scripts/make_configs.py so configs/main and configs/ablation pick it up.

python analysis/select_best.py --runs runs --group pilot_cifar10_a0.1 --budget-h 12
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from stalebank.metrics import iter_runs, load_jsonl  # noqa: E402


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def score_run(evals: List[dict], budget_h: float, window: int, key: str) -> Dict[str, Any]:
    pts = [e for e in evals if e["time_h"] <= budget_h + 1e-9]
    vals = [e.get(key) for e in pts[-window:]]
    ok = len(vals) > 0 and all(v is not None and math.isfinite(v) for v in vals)
    return {"score": sum(vals) / len(vals) if ok else -math.inf,
            "bytes_up": pts[-1]["bytes_up"] if pts else math.inf,
            "reached_h": pts[-1]["time_h"] if pts else 0.0}


def collect(runs: str, group: str, budget_h: float, window: int, key: str) -> Dict[str, List[dict]]:
    by: Dict[str, List[dict]] = defaultdict(list)
    for d in iter_runs(os.path.join(runs, group)):
        with open(os.path.join(d, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        meta = cfg["experiment"].get("pilot")
        if not meta:
            continue
        evals = load_jsonl(os.path.join(d, "eval.jsonl"))
        if evals and key not in evals[-1] and key == "val_acc":
            raise SystemExit(f"{d}: no val_acc logged -- pilot needs data.val_size > 0 (or use --key acc)")
        sc = score_run(evals, budget_h, window, key)
        if sc["reached_h"] < budget_h - 1e-6:
            sc["score"] = -math.inf  # run did not reach the selection budget (crash / divergence)
        by[meta["method"]].append({**sc, "trial": meta["trial"], "server": meta.get("server") or {},
                                   "lr": meta["lr"], "dir": d, "cfg": cfg})
    return by


def pick(trials: List[dict]) -> List[dict]:
    return sorted(trials, key=lambda r: (-r["score"], r["bytes_up"], r["trial"]))


def main(argv: Optional[List[str]] = None) -> Dict[str, dict]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--group", default="pilot_cifar10_a0.1")
    ap.add_argument("--budget-h", type=float, default=12.0)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--key", default="val_acc", help="metric to select on (val_acc; acc only for debugging)")
    ap.add_argument("--locked-dir", default=os.path.join(ROOT, "configs", "locked"))
    ap.add_argument("--report", default=os.path.join(ROOT, "results", "pilot_selection.md"))
    ap.add_argument("--no-regen", action="store_true")
    ap.add_argument("--max-trials", type=int, default=18,
                    help="equal tuning budget (default 18 trials per method); a method with more trials is refused")
    ap.add_argument("--equal-k", action="store_true",
                    help="restrict FedBuff+top-K to StaleBank's selected K (off by default since pilot v1: the "
                         "restriction hid FedBuff+top-K's own best K; equal-K pairs are reported in ablations)")
    ap.add_argument("--allow-unequal", action="store_true", help="accept methods with more than --max-trials trials")
    args = ap.parse_args(argv)

    by = collect(args.runs, args.group, args.budget_h, args.window, args.key)
    if not by:
        raise SystemExit(f"no pilot runs under {os.path.join(args.runs, args.group)}")
    over = {m: len(v) for m, v in by.items() if len(v) > args.max_trials}
    if over and not args.allow_unequal:
        raise SystemExit(f"unequal tuning budget: {over} exceed --max-trials {args.max_trials} "
                         "(regenerate with scripts/make_configs.py --stalebank-grid equal, or pass --allow-unequal)")
    best: Dict[str, dict] = {}
    order = ["stalebank"] + sorted(m for m in by if m != "stalebank")
    for m in order:
        if m not in by:
            continue
        cands = by[m]
        if args.equal_k and m == "fedbuff_topk" and "stalebank" in best:
            k = best["stalebank"]["cfg"]["compression"]["topk"]
            same_k = [r for r in cands if abs(r["cfg"]["compression"]["topk"] - k) < 1e-12]
            cands = same_k or cands
        ranked = pick(cands)
        best[m] = ranked[0]
        best[m]["runner_up"] = ranked[1] if len(ranked) > 1 else None
        best[m]["n_trials"] = len(by[m])
        best[m]["n_failed"] = sum(1 for r in by[m] if not math.isfinite(r["score"]))

    os.makedirs(args.locked_dir, exist_ok=True)
    for m, r in best.items():
        if not math.isfinite(r["score"]):
            print(f"[warn] {m}: every trial failed; not locked")
            continue
        server = dict(r["server"])
        note = (f"locked by analysis/select_best.py: trial {r['trial']}, {args.key}={r['score']:.4f} "
                f"(mean of last {args.window} evals <= {args.budget_h} h), group {args.group}")
        with open(os.path.join(args.locked_dir, f"{m}.yaml"), "w") as f:
            f.write(f"# {note}\n")
            yaml.dump(server, f, Dumper=_NoAlias, sort_keys=False, default_flow_style=None)
        with open(os.path.join(args.locked_dir, f"{m}__lr.yaml"), "w") as f:
            f.write(f"# {note}\n")
            yaml.dump({"client": {"lr": r["lr"]}}, f, Dumper=_NoAlias, sort_keys=False)

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    lines = [f"### Pilot selection ({args.group}, 1 seed, {args.key} averaged over the last {args.window} "
             f"evaluations up to {args.budget_h} h simulated)", "",
             "| method | selected trial | score | runner-up (score) | trials | failed |", "|---|---|---:|---|---:|---:|"]
    for m in order:
        if m not in best:
            continue
        r = best[m]
        ru = r["runner_up"]
        ru_txt = f"{ru['trial']} ({ru['score']:.4f})" if ru and math.isfinite(ru["score"]) else "--"
        sc = f"{r['score']:.4f}" if math.isfinite(r["score"]) else "failed"
        lines.append(f"| {m} | {r['trial']} | {sc} | {ru_txt} | {r['n_trials']} | {r['n_failed']} |")
    if args.equal_k and "fedbuff_topk" in best and "stalebank" in best:
        lines += ["", f"FedBuff+top-K restricted to StaleBank's K = {best['stalebank']['cfg']['compression']['topk']}."]
    with open(args.report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not args.no_regen:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_configs.py")], check=True)
    return best


if __name__ == "__main__":
    main()
