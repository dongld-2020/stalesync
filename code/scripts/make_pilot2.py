#!/usr/bin/env python
"""Pilot v2 (spec v3): every method re-tuned under the time model that CHARGES the download
(downlink = 4x uplink bandwidth), CIFAR-10 Dir(0.1), seed 42, 12 h simulated.

Rules fixed before the pilot (report them in the paper):
  * equal tuning budget: <= 16 trials per method, shared local-lr grid {0.003, 0.01, 0.03, 0.1};
  * selection: mean validation accuracy of the last 5 evaluations (1.25 h) at 12 h simulated;
  * grids are centred on pilot v1 / probes 1-4 (all reported): values that were at a grid edge
    there were extended by one step for every method concerned.
Writes configs/pilot2/<method>/<trial>.yaml (+ TRIALS.md). Group: pilot2_cifar10_a0.1.
"""
from __future__ import annotations

import itertools
import os
from typing import Any, Dict, List, Tuple

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.normpath(os.path.join(HERE, "..", "configs"))
OUT = os.path.join(CFG, "pilot2")
GROUP = "pilot2_cifar10_a0.1"
LR_GRID = [0.003, 0.01, 0.03, 0.1]
MAX_TRIALS = 16
DOWN_RATIO = 4.0
SYSTEM = {
    "include_download_time": True,
    "deadline_s": 720.0,  # sync: 1.4 x median slow-device round incl. download (90 + 65 + 357 s)
    "device_classes": [
        {"name": "fast", "compute_mult": 1.0, "bandwidth_mbps": 10.0, "down_bandwidth_mbps": 10.0 * DOWN_RATIO, "share": 0.3},
        {"name": "medium", "compute_mult": 3.0, "bandwidth_mbps": 5.0, "down_bandwidth_mbps": 5.0 * DOWN_RATIO, "share": 0.5},
        {"name": "slow", "compute_mult": 10.0, "bandwidth_mbps": 1.0, "down_bandwidth_mbps": 1.0 * DOWN_RATIO, "share": 0.2},
    ],
}
RUN = {"max_sim_time_h": 12.0, "eval_interval_h": 0.25, "client_eval_every": 0, "align_every": 0, "log_steps": False}
FB = {"name": "fedbuff", "params": {"buffer_size": 10, "server_lr": 1.0, "server_momentum": 0.0, "staleness_form": "none"}}


def sp(**kw: Any) -> Dict[str, Any]:
    return {"strategy": {"params": kw}}


def comp(**kw: Any) -> Dict[str, Any]:
    return {"compression": kw}


# method -> (base method yaml, [(trial label, server override)])
GRID: Dict[str, Tuple[str, List[Tuple[str, Dict[str, Any]]]]] = {
    # proposed: FedBuff aggregation + uplink top-K with EF + staleness-aware sparse downlink sync
    "stalesync": ("fedbuff", [(f"Ku{int(ku * 100)}_Kd{kd * 100:g}",
                               {"strategy": FB, **comp(topk=ku, error_feedback=True, downlink={"mode": "sync", "topk": kd})})
                              for ku, kd in itertools.product([0.02, 0.05], [0.01, 0.02])]),
    # uplink-only compression (dense download)
    "fedbuff_topk": ("fedbuff", [(f"K{int(k * 100)}_ef{int(ef)}", {"strategy": FB, **comp(topk=k, error_feedback=ef)})
                                 for k, ef in [(0.02, True), (0.05, True), (0.10, True), (0.05, False)]]),
    # QAFeL: quantised both ways, hidden state, no EF
    "qafel": ("fedbuff", [(f"b{b}", {"strategy": FB, **comp(topk=1.0, error_feedback=False, quant_bits=b,
                                                            downlink={"mode": "qafel", "bits": b})})
                          for b in (2, 4, 8)]),
    "fedbuff": ("fedbuff", [("default", {})]),
    "fedbuff_m": ("fedbuff_m", [(f"b{b}_lr{lr}", sp(server_momentum=b, server_lr=lr))
                                for b, lr in [(0.5, 0.5), (0.5, 1.0), (0.9, 0.1)]]),
    "fedasync": ("fedasync", [(f"alpha{al}", sp(alpha=al)) for al in (0.2, 0.4, 0.6)]),
    "ca2fl": ("ca2fl", [(f"eta{e}", sp(server_lr=e)) for e in (0.5, 1.0, 2.0)]),
    "fadas": ("fadas", [(f"eta{e}", sp(server_lr=e, tau_c=1)) for e in (3e-5, 1e-4, 3e-4)]),
    "seafl": ("seafl", [(f"alpha{al}", sp(alpha=al)) for al in (1.0, 3.0)]),
    "fedavg": ("fedavg", [("default", {})]),
    "fedprox": ("fedprox", [(f"mu{mu}", {"client": {"prox_mu": mu}}) for mu in (0.01, 0.1)]),
    "fedavgm": ("fedavgm", [(f"b{b}", sp(server_momentum=b)) for b in (0.5, 0.9)]),
    "selfdistillcore": ("selfdistillcore", [(f"lf{lf}", sp(l_final=lf)) for lf in (0.8, 0.9)]),
}


# Edge extension (rule fixed before pilot v2: a method whose selected trial sits on a grid edge gets that
# edge extended by one step). Edges found in pilot v2: stalesync (K_up 2%, K_down 1%, lr 0.1 all on an
# edge), fedbuff_topk (K 10% = upper edge), fadas (eta 3e-5 = lower edge). 8 extra trials; the cap
# becomes 19 for the methods concerned. method -> [(label, server override, lr)]
EXTRA: Dict[str, List[Tuple[str, Dict[str, Any], float]]] = {
    "stalesync": [
        ("Ku1_Kd1", {"strategy": FB, **comp(topk=0.01, error_feedback=True, downlink={"mode": "sync", "topk": 0.01})}, 0.1),
        ("Ku2_Kd0.5", {"strategy": FB, **comp(topk=0.02, error_feedback=True, downlink={"mode": "sync", "topk": 0.005})}, 0.1),
        ("Ku2_Kd1", {"strategy": FB, **comp(topk=0.02, error_feedback=True, downlink={"mode": "sync", "topk": 0.01})}, 0.3),
    ],
    "fedbuff_topk": [("K20_ef1", {"strategy": FB, **comp(topk=0.20, error_feedback=True)}, lr) for lr in (0.01, 0.03, 0.1)],
    "fadas": [("eta1e-05", sp(server_lr=1e-5, tau_c=1), lr) for lr in (0.01, 0.03)],
}


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def main() -> None:
    lines = ["# Pilot v2 trials (download time charged, downlink = 4x uplink)", "",
             "| method | server configs | x lr | trials |", "|---|---:|---:|---:|"]
    total = 0
    for method, (base, trials) in GRID.items():
        n = len(trials) * len(LR_GRID)
        assert n <= MAX_TRIALS, (method, n)
        os.makedirs(os.path.join(OUT, method), exist_ok=True)
        combos = [(label, server, lr) for (label, server), lr in itertools.product(trials, LR_GRID)]
        combos += EXTRA.get(method, [])
        n = len(combos)
        for label, server, lr in combos:
            trial = f"{label}__lr{lr}"
            cfg: Dict[str, Any] = {
                "_base_": ["../../datasets/cifar10_a0.1.yaml", f"../../methods/{base}.yaml"],
                "experiment": {"name": f"{method}__{trial}", "group": GROUP, "method": method,
                               "pilot": {"method": method, "trial": trial, "server": server, "lr": lr}},
                "seed": 42, "run": RUN, "system": SYSTEM,
            }
            cfg = merge(cfg, server)
            cfg = merge(cfg, {"client": {"lr": lr}, "compression": {"ef_offload": True}})
            with open(os.path.join(OUT, method, f"{trial}.yaml"), "w") as f:
                yaml.dump(cfg, f, Dumper=_NoAlias, sort_keys=False, default_flow_style=None, width=200)
        lines.append(f"| {method} | {len(trials)} | {len(LR_GRID)} | {n} (incl. {len(EXTRA.get(method, []))} edge) |")
        total += n
    lines.append(f"| **total** | | | **{total}** |")
    with open(os.path.join(OUT, "TRIALS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
