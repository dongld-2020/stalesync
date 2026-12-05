#!/usr/bin/env python
"""Ablations for spec v3 (StaleSync), CIFAR-10 Dir(0.1), download time charged.

Every arm starts from the LOCKED pilot-v2 configuration of its method (configs/locked2) and changes
exactly one factor; the locked lr is kept (stated in the paper: ablations are not re-tuned).
Seed 42 unless the arm is in THREE_SEED. Writes configs/abl2/<factor>/<arm>.yaml.

Factors
  mode      downlink mechanism at matched K_up: dense / sync / qafel / sync-lossless / log-of-refreshes
  Kdown     K_down sweep (0.5 ... 100 %)                      Kup    K_up sweep (1 ... 100 %)
  ef        uplink error feedback on/off                      ratio  downlink/uplink bandwidth 1/2/10x
  clients   N = 50 / 200 / 500 (download grows with the gap between a client's participations)
  conc      concurrency 10 / 40                               extra  staleness weights, EWMA bank (spec v2)
  special   K_up = K_down = 100 % must reproduce FedBuff exactly (sanity check, both directions lossless)
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Tuple

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_pilot2 import CFG, SYSTEM, _NoAlias, merge  # noqa: E402

LOCKED = os.path.join(CFG, "locked2")
DS = "cifar10_a0.1"
OUT = os.path.join(CFG, "abl2")
RUN = {"max_sim_time_h": 12.0, "eval_interval_h": 0.25, "client_eval_every": 4, "align_every": 0, "log_steps": True}
THREE_SEED = {"mode"}          # factors run with 3 seeds (paired comparison in the paper)
SEEDS3 = [42, 84, 126]
SB = {"strategy": {"name": "stalebank", "params": {"buffer_size": 10, "staleness_form": "poly", "a": 0.5,
      "b": 0.2, "quality": "lagged", "retention": "decoupled", "l_init": 0.5, "l_final": 0.9, "gamma": 0.01}}}


def dl(**kw: Any) -> Dict[str, Any]:
    return {"compression": {"downlink": kw}}


def bw(ratio: float) -> Dict[str, Any]:
    return {"system": {"device_classes": [{**c, "down_bandwidth_mbps": c["bandwidth_mbps"] * ratio}
                                          for c in SYSTEM["device_classes"]]}}


# factor -> [(arm, base method whose locked config is used, override)]
ABL: Dict[str, List[Tuple[str, str, Dict[str, Any]]]] = {
    "mode": [("dense", "stalesync", dl(mode="full")),
             ("sync_lossless", "stalesync", dl(mode="sync", topk=1.0)),
             # best-possible update log: cost = min(dense, sum of the missed refreshes), c_max large
             # enough never to force an early dense fallback (server then stores 200 sparse refreshes
             # ~= 4 model copies, against O(d) = 1 copy for the coordinate stamps)
             ("sync_log", "stalesync", dl(mode="sync", topk=0.01, send="log", c_max=200))],
    "Kdown": [(f"Kd{k * 100:g}", "stalesync", dl(mode="sync", topk=k)) for k in (0.05, 0.10, 0.20)],
    "Kup": [(f"Ku{k * 100:g}", "stalesync", {"compression": {"topk": k}}) for k in (0.10, 0.50, 1.0)],
    "ef": [("off", "stalesync", {"compression": {"error_feedback": False}})],
    "ratio": [(f"{m}_x{r:g}", m, bw(r)) for r in (1, 2, 10) for m in ("stalesync", "qafel", "fedbuff_topk")],
    # min_size = 5 for every N: the Dirichlet(0.1) partition cannot reach min_size = 20 at
    # N >= 200, so the whole sweep (N = 100 included) is measured under the same constraint.
    "clients": [(f"{m}_N{n}", m, {"data": {"num_clients": n, "min_size": 5}}) for n in (50, 100, 200)
                for m in ("stalesync", "qafel", "fedbuff_topk")],
    "conc": [(f"{m}_c{c}", m, {"system": {"concurrency": c}}) for c in (10, 40) for m in ("stalesync", "qafel")],
    "extra": [("staleness_poly", "stalesync", {"strategy": {"params": {"staleness_form": "poly", "a": 0.5}}}),
              ("ewma_bank_v2", "stalesync", merge(SB, {"compression": {"topk": 0.02, "error_feedback": True,
                                                                       "downlink": {"mode": "sync", "topk": 0.01}}}))],
    # sanity check, not an ablation: lossless in BOTH directions must reproduce FedBuff bit-for-bit,
    # so the lr is set to FedBuff's locked 0.01 and the arm is compared with main2/fedbuff/seed42.
    "special": [("eq_fedbuff_both_lossless", "stalesync",
                 merge(dl(mode="sync", topk=1.0), {"compression": {"topk": 1.0, "error_feedback": False},
                                                   "client": {"lr": 0.01}}))],
}


def load(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    rows, n_runs = [], 0
    for factor, arms in ABL.items():
        os.makedirs(os.path.join(OUT, factor), exist_ok=True)
        seeds = SEEDS3 if factor in THREE_SEED else [42]
        for arm, method, over in arms:
            srv = os.path.join(LOCKED, f"{method}.yaml")
            if not os.path.exists(srv):
                raise SystemExit(f"missing locked config for {method} (run the pilot-v2 selection first)")
            cfg: Dict[str, Any] = {
                # an arm that swaps in another strategy must inherit THAT strategy's method file:
                # the runtime config loader merges "params" shallowly, so inheriting fedbuff.yaml
                # would leave FedBuff's server_lr in the params of a different strategy class.
                "_base_": [f"../../datasets/{DS}.yaml",
                           "../../methods/%s.yaml" % (over["strategy"]["name"]
                               if isinstance(over.get("strategy"), dict) and "name" in over["strategy"]
                               else "fedbuff")],
                "experiment": {"name": f"{factor}__{arm}", "group": f"abl2_{DS}", "method": method,
                               "ablation": {"factor": factor, "arm": arm, "method": method}},
                "run": RUN, "system": SYSTEM,
            }
            cfg = merge(cfg, load(srv))
            cfg = merge(cfg, load(os.path.join(LOCKED, f"{method}__lr.yaml")))
            cfg = merge(cfg, {"compression": {"ef_offload": True}})
            cfg = merge(cfg, over)
            # an override that NAMES a strategy replaces the whole strategy block; merging would
            # keep the locked method's own server hyper-parameters (e.g. FedBuff's server_lr),
            # which another strategy class does not accept.
            if isinstance(over.get("strategy"), dict) and "name" in over["strategy"]:
                cfg["strategy"] = merge({}, over["strategy"])
            with open(os.path.join(OUT, factor, f"{arm}.yaml"), "w") as f:
                f.write(f"# ablation {factor} = {arm}; base = locked2/{method}; one factor changed, lr NOT re-tuned\n")
                yaml.dump(cfg, f, Dumper=_NoAlias, sort_keys=False, default_flow_style=None, width=200)
            n_runs += len(seeds)
        rows.append(f"| {factor} | {len(arms)} | {len(seeds)} | {len(arms) * len(seeds)} |")
    txt = ["# Ablations (spec v3), CIFAR-10 Dir 0.1, download time charged", "",
           "| factor | arms | seeds | runs |", "|---|---:|---:|---:|", *rows, f"| **total** | | | **{n_runs}** |"]
    with open(os.path.join(OUT, "ARMS.md"), "w") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
