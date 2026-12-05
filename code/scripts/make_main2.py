#!/usr/bin/env python
"""Main experiments, stage 1 (spec v3): CIFAR-10 Dir(0.1), 13 methods at their locked pilot-v2
configuration (configs/locked2), seeds {42, 84, 126}, 12 h simulated, download time charged.
Writes configs/main2/cifar10_a0.1/<method>.yaml. Run:  bash scripts/run_main2.sh
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_pilot2 import CFG, GRID, SYSTEM, _NoAlias, merge  # noqa: E402

LOCKED = os.path.join(CFG, "locked2")
DS = "cifar10_a0.1"
OUT = os.path.join(CFG, "main2", DS)
RUN = {"max_sim_time_h": 12.0, "eval_interval_h": 0.25, "client_eval_every": 4, "align_every": 0, "log_steps": True}


def load(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for method, (base, _) in GRID.items():
        srv, lr = os.path.join(LOCKED, f"{method}.yaml"), os.path.join(LOCKED, f"{method}__lr.yaml")
        if not (os.path.exists(srv) and os.path.exists(lr)):
            raise SystemExit(f"missing locked config for {method}: run SELECT_ONLY=1 bash scripts/run_pilot2.sh first")
        with open(srv) as f:
            note = f.readline().strip()
        cfg: Dict[str, Any] = {
            "_base_": [f"../../datasets/{DS}.yaml", f"../../methods/{base}.yaml"],
            "experiment": {"name": method, "group": f"main2_{DS}", "method": method},
            "run": RUN, "system": SYSTEM,
        }
        cfg = merge(cfg, load(srv))
        cfg = merge(cfg, load(lr))
        cfg = merge(cfg, {"compression": {"ef_offload": True}})
        with open(os.path.join(OUT, f"{method}.yaml"), "w") as f:
            f.write(note + "\n")
            yaml.dump(cfg, f, Dumper=_NoAlias, sort_keys=False, default_flow_style=None, width=200)
        c = cfg.get("compression", {})
        print(f"{method:16s} lr={cfg['client']['lr']:<6} {note.split('trial ')[1].split(',')[0]:22s} "
              f"topk={c.get('topk', '-')} downlink={c.get('downlink', '-')}")


if __name__ == "__main__":
    main()
