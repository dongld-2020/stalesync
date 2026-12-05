#!/usr/bin/env python
"""Stage 2 (spec v3): generalisation to FEMNIST (natural non-IID, 500 writers) and CIFAR-100 Dir(0.3).

Seven methods carried over from the CIFAR-10 main table: the three compressed ones, the two strongest
uncompressed async ones, the canonical async baseline and the strongest synchronous baseline. The
sync-only baselines (fedavg, fedprox) and the weak async ones stay CIFAR-10-only; the paper says so.

Protocol, fixed before the runs:
  * each method keeps the SERVER configuration locked on CIFAR-10 (configs/locked2);
  * CIFAR-100 also keeps the locked lr (same model family as CIFAR-10: rule D-P3, stated in pilot v1);
  * FEMNIST changes model and batch size, so the local lr is re-tuned there -- 3 values per method,
    equal budget, selection on a held-out global validation set (data.val_size = 3000, class-stratified
    from the writers' TRAIN splits; their natural test splits are untouched). lr 0.003 is dropped from
    the grid because no method selected it anywhere in pilot v2;
  * same simulated budget everywhere: 12 h, download time charged, downlink = 4x uplink;
  * seeds 42 / 84 / 126.

  python scripts/make_stage2.py --what pilot    # configs/pilot_femnist/<method>/lr<x>.yaml  (21 trials)
  python scripts/make_stage2.py --what main     # configs/main2/{femnist,cifar100_a0.3}/<method>.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_pilot2 import CFG, GRID, SYSTEM, _NoAlias, merge  # noqa: E402

METHODS = ["stalesync", "qafel", "fedbuff_topk", "ca2fl", "fadas", "fedbuff", "fedavgm"]
LR_GRID = [0.01, 0.03, 0.1]
# FEMNIST: 200 of the 3 400 natural writers, sampled with the data seed. The limit is a SIMULATOR
# memory artefact, not a property of any method: this process holds every client's error-feedback
# residual at once (200 x 6.6 M params x 4 B = 5.3 GB; 500 writers would need 13 GB), whereas a
# deployed client stores only its own residual (26 MB). How the methods behave as N grows is measured
# separately on CIFAR-10 in the "clients" ablation (N = 50 / 200 / 500).
FEMNIST_DATA = {"femnist_writers": 200, "val_size": 3000}
RUN = {"max_sim_time_h": 12.0, "eval_interval_h": 0.25, "client_eval_every": 4, "align_every": 0, "log_steps": True}
PILOT_RUN = {**RUN, "client_eval_every": 0, "log_steps": False}


def load(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def locked(method: str, locked_dir: str, with_lr: bool) -> Dict[str, Any]:
    srv = os.path.join(locked_dir, f"{method}.yaml")
    if not os.path.exists(srv):
        raise SystemExit(f"missing {srv}: run the pilot-v2 selection first")
    cfg = load(srv)
    if with_lr:
        cfg = merge(cfg, load(os.path.join(locked_dir, f"{method}__lr.yaml")))
    return cfg


def write(path: str, cfg: Dict[str, Any], header: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(header + "\n")
        yaml.dump(cfg, f, Dumper=_NoAlias, sort_keys=False, default_flow_style=None, width=200)


def base_cfg(ds: str, method: str, group: str, run: Dict[str, Any]) -> Dict[str, Any]:
    return {"_base_": [f"../../datasets/{ds}.yaml", f"../../methods/{GRID[method][0]}.yaml"],
            "experiment": {"name": method, "group": group, "method": method},
            "run": run, "system": SYSTEM, "compression": {"ef_offload": True}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["pilot", "main"], required=True)
    ap.add_argument("--locked-dir", default=os.path.join(CFG, "locked2"))
    ap.add_argument("--femnist-locked", default=os.path.join(CFG, "locked_femnist"))
    args = ap.parse_args()

    if args.what == "pilot":
        out = os.path.join(CFG, "pilot_femnist")
        n = 0
        for m in METHODS:
            srv = locked(m, args.locked_dir, with_lr=False)
            for lr in LR_GRID:
                cfg = base_cfg("femnist", m, "pilot_femnist", PILOT_RUN)
                cfg["experiment"].update({"name": f"{m}__lr{lr}",
                                          "pilot": {"method": m, "trial": f"lr{lr}", "server": srv, "lr": lr}})
                cfg = merge(cfg, srv)
                cfg = merge(cfg, {"client": {"lr": lr}, "data": dict(FEMNIST_DATA), "seed": 42})
                write(os.path.join(out, m, f"lr{lr}.yaml"), cfg,
                      f"# FEMNIST lr pilot, server config locked on CIFAR-10 (locked2/{m}.yaml)")
                n += 1
        print(f"configs/pilot_femnist: {n} trials ({len(METHODS)} methods x {len(LR_GRID)} lr), seed 42")
        return

    for ds, lr_src in [("cifar100_a0.3", args.locked_dir), ("femnist", args.femnist_locked)]:
        if not os.path.isdir(lr_src):
            print(f"[skip] {ds}: {lr_src} not found"
                  f"{' (run the FEMNIST lr pilot first)' if ds == 'femnist' else ''}")
            continue
        for m in METHODS:
            cfg = base_cfg(ds, m, f"main2_{ds}", RUN)
            cfg = merge(cfg, locked(m, args.locked_dir, with_lr=False))
            cfg = merge(cfg, load(os.path.join(lr_src, f"{m}__lr.yaml")))
            if ds == "femnist":
                cfg = merge(cfg, {"data": dict(FEMNIST_DATA)})
            src = "CIFAR-10 locked lr (same model family, rule D-P3)" if ds == "cifar100_a0.3" else "FEMNIST lr pilot"
            write(os.path.join(CFG, "main2", ds, f"{m}.yaml"), cfg,
                  f"# stage 2: {ds}, server config locked on CIFAR-10, lr from the {src}")
            print(f"{ds:14s} {m:14s} lr={cfg['client']['lr']}")


if __name__ == "__main__":
    main()
