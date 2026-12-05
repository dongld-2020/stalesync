#!/usr/bin/env python
"""Generate every YAML config (spec v2: "Baselines", "Ablations", "Datasets/models", "Hyper-parameters:
pilot then lock"). Re-run after editing the tables below or after ``analysis/select_best.py`` wrote
``configs/locked/``; generated files are overwritten (do not hand-edit them).

configs/
  base.yaml                          system model + run defaults shared by everything
  datasets/<ds>.yaml                 data + model + local training + time model + budget
  methods/<method>.yaml              strategy + compression defaults (pre-pilot)
  locked/<method>.yaml               pilot-selected server hyper-params  (written by select_best.py)
  locked/<method>__lr.yaml           pilot-selected local lr (applied to the CIFAR datasets only, D-P3)
  main/<ds>/<method>.yaml            = datasets/<ds> + methods/<method> [+ locked/<method>[__lr]]
  ablation/<factor>_<value>.yaml     = datasets/<ABL_DS> + methods/stalebank + locked + one switch
  pilot/<method>/<trial>.yaml        pilot grid on CIFAR-10 Dir 0.1, 1 seed (validation accuracy)
  proto_pilot/<method>/<trial>.yaml  same grid on the numpy prototype (pipeline test)
  proto/*.yaml                       numpy prototype (hand-written)

python scripts/make_configs.py [--stalebank-grid equal|full]   # default equal: <= 18 pilot trials per method
"""
from __future__ import annotations

import argparse
import itertools
import os
import shutil
from typing import Any, Dict, List, Tuple

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.normpath(os.path.join(HERE, "..", "configs"))
SEEDS = (42, 84, 126)

BASE: Dict[str, Any] = {
    "system": {
        "concurrency": 20,           # spec: concurrency 20 (async); sync: clients aggregated per round
        "noise_sigma": 0.3,
        "latency_s": 0.05,
        "include_download_time": False,
        "over_selection": 0.3,       # sync only
        "device_classes": [
            {"name": "fast", "compute_mult": 1.0, "bandwidth_mbps": 10.0, "share": 0.3},
            {"name": "medium", "compute_mult": 3.0, "bandwidth_mbps": 5.0, "share": 0.5},
            {"name": "slow", "compute_mult": 10.0, "bandwidth_mbps": 1.0, "share": 0.2},
        ],
        "availability": {"type": "always"},
    },
    "compression": {"index_bytes": 4, "value_bytes": 4, "header_bytes_per_tensor": 0, "meta_bytes": 0},
    "run": {"eval_interval_h": 0.25, "client_eval_every": 4, "align_every": 50, "probe_size": 2048,
            "max_server_steps": 0, "max_uploads": 0, "log_steps": True, "stop_on_divergence": True,
            "target_acc": []},  # targets are set post hoc, relative to FedBuff (analysis/aggregate.py, D-M2)
    "backend": {"device": "cuda", "deterministic": True, "eval_batch_size": 1024},
}

# Budgets (D-T5) and sync deadlines (D-B4): deadline ~= 1.4 x the median-noise duration of a slow-class
# client with a dense upload (CIFAR: 65 s compute + 357 s upload = 422 s -> 600 s).
DATASETS: Dict[str, Dict[str, Any]] = {
    "femnist": {
        "data": {"dataset": "femnist", "root": "./data", "femnist_writers": 500, "local_test_frac": 0.2},
        "model": {"arch": "cnn_gn", "norm": "gn", "gn_groups": 2},
        "client": {"local_epochs": 1, "batch_size": 20, "lr": 0.05, "momentum": 0.0, "weight_decay": 0.0},
        "system": {"base_batch_time_s": 0.15, "deadline_s": 300.0},
        "run": {"max_sim_time_h": 12.0, "eval_interval_h": 0.1},
    },
    "cifar10_a0.1": {
        "data": {"dataset": "cifar10", "root": "./data", "num_clients": 100, "alpha": 0.1, "local_test_frac": 0.2,
                 "min_size": 20, "val_size": 5000},
        "model": {"arch": "resnet18", "norm": "gn", "gn_groups": 2},
        "client": {"local_epochs": 1, "batch_size": 32, "lr": 0.03, "momentum": 0.0, "weight_decay": 5e-4},
        "system": {"base_batch_time_s": 0.5, "deadline_s": 600.0},
        "run": {"max_sim_time_h": 24.0},
    },
    "cifar10_a0.5": {
        "data": {"dataset": "cifar10", "root": "./data", "num_clients": 100, "alpha": 0.5, "local_test_frac": 0.2,
                 "min_size": 20, "val_size": 5000},
        "model": {"arch": "resnet18", "norm": "gn", "gn_groups": 2},
        "client": {"local_epochs": 1, "batch_size": 32, "lr": 0.03, "momentum": 0.0, "weight_decay": 5e-4},
        "system": {"base_batch_time_s": 0.5, "deadline_s": 600.0},
        "run": {"max_sim_time_h": 24.0},
    },
    "cifar100_a0.3": {
        "data": {"dataset": "cifar100", "root": "./data", "num_clients": 100, "alpha": 0.3, "local_test_frac": 0.2,
                 "min_size": 20, "val_size": 5000},
        "model": {"arch": "resnet18", "norm": "gn", "gn_groups": 2},
        "client": {"local_epochs": 1, "batch_size": 32, "lr": 0.03, "momentum": 0.0, "weight_decay": 5e-4},
        "system": {"base_batch_time_s": 0.5, "deadline_s": 600.0},
        "run": {"max_sim_time_h": 24.0},
    },
    "bloodmnist_a0.3": {
        "data": {"dataset": "bloodmnist", "root": "./data", "num_clients": 100, "alpha": 0.3, "local_test_frac": 0.2,
                 "min_size": 10},
        "model": {"arch": "resnet20", "norm": "gn", "gn_groups": 2},
        "client": {"local_epochs": 2, "batch_size": 32, "lr": 0.05, "momentum": 0.0, "weight_decay": 5e-4},
        "system": {"base_batch_time_s": 0.1, "deadline_s": 120.0},
        "run": {"max_sim_time_h": 2.0, "eval_interval_h": 0.05},
    },
}
LR_TRANSFER = ("cifar10_a0.1", "cifar10_a0.5", "cifar100_a0.3")  # D-P3: pilot lr reused on same model/data family

M = 10  # spec: buffer M = 10
STALEBANK = {"buffer_size": M, "staleness_form": "poly", "a": 0.5, "b": 0.2, "quality": "lagged",
             "retention": "decoupled", "l_init": 0.5, "l_final": 0.9, "gamma": 0.01}
K_DEFAULT = 0.2

METHODS: Dict[str, Dict[str, Any]] = {
    "stalebank": {"strategy": {"name": "stalebank", "params": STALEBANK},
                  "compression": {"topk": K_DEFAULT, "error_feedback": False}},
    "fedbuff": {"strategy": {"name": "fedbuff", "params": {"buffer_size": M, "server_lr": 1.0, "server_momentum": 0.0,
                                                           "staleness_form": "none"}},
                "compression": {"topk": 1.0, "error_feedback": False}},
    "fedbuff_m": {"strategy": {"name": "fedbuff_m", "params": {"buffer_size": M, "server_lr": 1.0,
                                                               "server_momentum": 0.9, "staleness_form": "none"}},
                  "compression": {"topk": 1.0, "error_feedback": False}},
    "fedbuff_topk": {"strategy": {"name": "fedbuff", "params": {"buffer_size": M, "server_lr": 1.0,
                                                                "server_momentum": 0.0, "staleness_form": "none"}},
                     "compression": {"topk": K_DEFAULT, "error_feedback": False}},
    "fedasync": {"strategy": {"name": "fedasync", "params": {"alpha": 0.6, "staleness_form": "poly", "a": 0.5}},
                 "compression": {"topk": 1.0, "error_feedback": False}},
    "ca2fl": {"strategy": {"name": "ca2fl", "params": {"buffer_size": M, "server_lr": 1.0}},
              "compression": {"topk": 1.0, "error_feedback": False}},
    "fadas": {"strategy": {"name": "fadas", "params": {"buffer_size": M, "server_lr": 1e-3, "beta1": 0.9,
                                                       "beta2": 0.99, "eps": 1e-8, "tau_c": 1, "delay_adaptive": True}},
              "compression": {"topk": 1.0, "error_feedback": False}},
    "seafl": {"strategy": {"name": "seafl", "params": {"buffer_size": M, "alpha": 3.0, "beta": 10.0, "mu": 1.0,
                                                       "theta": 0.8, "importance_ref": "global_model"}},
              "compression": {"topk": 1.0, "error_feedback": False}},
    "fedavg": {"strategy": {"name": "fedavg", "params": {"server_lr": 1.0, "weighting": "samples"}},
               "compression": {"topk": 1.0, "error_feedback": False}},
    "fedprox": {"strategy": {"name": "fedprox", "params": {"server_lr": 1.0, "weighting": "samples"}},
                "client": {"prox_mu": 0.01}, "compression": {"topk": 1.0, "error_feedback": False}},
    "fedavgm": {"strategy": {"name": "fedavgm", "params": {"server_lr": 1.0, "server_momentum": 0.9,
                                                           "weighting": "samples"}},
                "compression": {"topk": 1.0, "error_feedback": False}},
    "selfdistillcore": {"strategy": {"name": "selfdistillcore", "params": {"l_init": 0.5, "l_final": 0.9,
                                                                           "gamma": 0.01, "weighting": "samples"}},
                        "compression": {"topk": 0.3, "error_feedback": False}},
}

# ------------------------------------------------------------------------------------------- pilot
PILOT_DS = "cifar10_a0.1"
PILOT_SEED = 42
PILOT_RUN = {"max_sim_time_h": 12.0, "eval_interval_h": 0.25, "client_eval_every": 0, "align_every": 0,
             "log_steps": False}
LR_GRID = [0.01, 0.03, 0.1]  # shared local-SGD grid for every method (equal tuning budget)


def _sp(**kw: Any) -> Dict[str, Any]:
    return {"strategy": {"params": kw}}


# Equal tuning budget (DEFAULT, decided 2026-11-12): every method gets at most MAX_TRIALS = 18 pilot trials
# (server grid x 3 shared local lrs). StaleBank's 18 are chosen by a fixed rule, stated before the pilot:
#   1. fix the switches that have their own ablation: EF = off, a = 0.5 (studied in ablation/EF_*, staleness_*);
#   2. grid the remaining server knobs K in {10,20,35}% x lambda_final in {0.8,0.9}  (6 configs);
#   3. cross with the shared lr grid -> 18 trials.
# The original 72-trial grid (adds a in {0.5,1} x EF in {off,on}) is kept as --stalebank-grid full (NOT
# equal budget; select_best.py refuses it unless --allow-unequal).
MAX_TRIALS = 18


def stalebank_grid(full: bool) -> List[Tuple[str, Dict[str, Any]]]:
    if full:
        return [(f"K{int(k * 100)}_a{a}_lf{lf}_ef{int(ef)}",
                 {"compression": {"topk": k, "error_feedback": ef}, **_sp(a=a, l_final=lf)})
                for k, a, lf, ef in itertools.product([0.10, 0.20, 0.35], [0.5, 1.0], [0.8, 0.9], [False, True])]
    return [(f"K{int(k * 100)}_lf{lf}", {"compression": {"topk": k, "error_feedback": False}, **_sp(a=0.5, l_final=lf)})
            for k, lf in itertools.product([0.10, 0.20, 0.35], [0.8, 0.9])]


# method -> list of (trial label, override); stalebank filled in main() (equal or full grid).
PILOT_GRID: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
    "stalebank": [],
    "fedbuff": [("default", {})],
    "fedbuff_m": [(f"b{b}_lr{lr}", _sp(server_momentum=b, server_lr=lr))
                  for b in (0.5, 0.9) for lr in (round(1 - b, 2), 1.0)],
    "fedbuff_topk": [(f"K{int(k * 100)}_ef{int(ef)}", {"compression": {"topk": k, "error_feedback": ef}})
                     for k, ef in itertools.product([0.10, 0.20, 0.35], [False, True])],
    "fedasync": [(f"alpha{al}", _sp(alpha=al)) for al in (0.4, 0.6, 0.8)],
    "ca2fl": [(f"eta{e}", _sp(server_lr=e)) for e in (0.1, 1.0, 2.0)],
    "fadas": [(f"eta{e}_tc{tc}", _sp(server_lr=e, tau_c=tc)) for e in (1e-4, 3e-4, 1e-3) for tc in (1, 8)],
    "seafl": [(f"alpha{al}", _sp(alpha=al)) for al in (1.0, 3.0, 5.0)],
    "fedavg": [("default", {})],
    "fedprox": [(f"mu{mu}", {"client": {"prox_mu": mu}}) for mu in (0.001, 0.01, 0.1)],
    "fedavgm": [(f"b{b}", _sp(server_momentum=b)) for b in (0.5, 0.9)],
    "selfdistillcore": [(f"lf{lf}", _sp(l_final=lf)) for lf in (0.8, 0.9)],
}

# ----------------------------------------------------------------------------------------- ablations
ABL_DS = "cifar10_a0.1"  # ablation dataset
# Entries equal to the (locked) StaleBank default are skipped at generation time.
ABLATIONS: Dict[str, list] = {
    "staleness": [("none", _sp(staleness_form="none")), ("poly0.5", _sp(staleness_form="poly", a=0.5)),
                  ("poly1", _sp(staleness_form="poly", a=1.0)), ("exp", _sp(staleness_form="exp", b=0.2))],
    "quality": [("off", _sp(quality="off")), ("current", _sp(quality="current")), ("lagged", _sp(quality="lagged"))],
    "retention": [("decoupled", _sp(retention="decoupled")), ("coupled", _sp(retention="coupled"))],
    "K": [(f"{k}", {"compression": {"topk": k / 100}}) for k in (5, 10, 20, 35, 50, 100)],
    "lambda": [(f"{lam}", _sp(l_init=lam, l_final=lam, gamma=0.0)) for lam in (0.0, 0.5, 0.8, 0.9)],
    "M": [(f"{m}", _sp(buffer_size=m)) for m in (5, 10, 20)],
    "EF": [("on", {"compression": {"error_feedback": True}}), ("off", {"compression": {"error_feedback": False}})],
    "norm": [("gn", {"model": {"norm": "gn"}}), ("bn", {"model": {"norm": "bn"}})],
    # spec special case, run on GPU too: must match main/<ABL_DS>/fedbuff up to fp32 round-off
    "special": [("eq_fedbuff", {"strategy": {"params": {"a": 0.0, "quality": "off", "l_init": 0.0, "l_final": 0.0,
                                                        "gamma": 0.0}}, "compression": {"topk": 1.0}})],
}


def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:  # no &id001 anchors in generated files
        return True


def dump(path: str, obj: Dict[str, Any], header: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        if header:
            f.write("".join(f"# {line}\n" for line in header.splitlines()))
        yaml.dump(obj, f, Dumper=_NoAlias, sort_keys=False, default_flow_style=None, width=110)


def load(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def locked_bases(method: str, ds: str, rel: str) -> List[str]:
    out = []
    if os.path.exists(os.path.join(CFG, "locked", f"{method}.yaml")):
        out.append(f"{rel}/locked/{method}.yaml")
    if ds in LR_TRANSFER and os.path.exists(os.path.join(CFG, "locked", f"{method}__lr.yaml")):
        out.append(f"{rel}/locked/{method}__lr.yaml")
    return out


def effective_stalebank() -> Dict[str, Any]:
    """StaleBank defaults after the lock (to skip ablation entries identical to the default)."""
    cfg = deep_merge(METHODS["stalebank"], {})
    p = os.path.join(CFG, "locked", "stalebank.yaml")
    if os.path.exists(p):
        cfg = deep_merge(cfg, load(p))
    return cfg


def is_default(over: Dict[str, Any], eff: Dict[str, Any], ds_model: Dict[str, Any]) -> bool:
    for sec, val in over.items():
        if sec == "model":
            if any(ds_model.get(k) != v for k, v in val.items()):
                return False
            continue
        if sec == "strategy":
            if any(eff["strategy"]["params"].get(k) != v for k, v in val["params"].items()):
                return False
            continue
        if any(eff.get(sec, {}).get(k) != v for k, v in val.items()):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stalebank-grid", choices=["equal", "full"], default="equal",
                    help="equal (default): 18 StaleBank trials by the documented rule; full: 72 trials (unequal budget)")
    args = ap.parse_args()
    PILOT_GRID["stalebank"] = stalebank_grid(args.stalebank_grid == "full")
    for d in ("main", "ablation", "pilot", "proto_pilot", "methods", "datasets"):
        shutil.rmtree(os.path.join(CFG, d), ignore_errors=True)
    dump(os.path.join(CFG, "base.yaml"), BASE, "Shared defaults (generated by scripts/make_configs.py)")
    for ds, d in DATASETS.items():
        dump(os.path.join(CFG, "datasets", f"{ds}.yaml"), {"_base_": "../base.yaml", **d})
    for m, d in METHODS.items():
        dump(os.path.join(CFG, "methods", f"{m}.yaml"), d)
    n_main = n_abl = n_pilot = 0
    for ds in DATASETS:
        for m in METHODS:
            dump(os.path.join(CFG, "main", ds, f"{m}.yaml"),
                 {"_base_": [f"../../datasets/{ds}.yaml", f"../../methods/{m}.yaml"] + locked_bases(m, ds, "../.."),
                  "experiment": {"name": m, "group": ds, "method": m}})
            n_main += 1
    eff = effective_stalebank()
    ds_model = DATASETS[ABL_DS]["model"]
    for factor, items in ABLATIONS.items():
        default_label = next((lab for lab, over in items if is_default(over, eff, ds_model)), None)
        for label, over in items:
            if factor != "special" and is_default(over, eff, ds_model):
                continue
            name = f"{factor}_{label}"
            dump(os.path.join(CFG, "ablation", f"{name}.yaml"),
                 {"_base_": [f"../datasets/{ABL_DS}.yaml", "../methods/stalebank.yaml"]
                  + locked_bases("stalebank", ABL_DS, ".."),
                  "experiment": {"name": name, "group": f"ablation_{ABL_DS}", "method": "stalebank",
                                 "ablation": {"factor": factor, "value": label, "default": default_label}},
                  **over})
            n_abl += 1
    trials_per_method = {}
    for m, grid in PILOT_GRID.items():
        trials_per_method[m] = len(grid) * len(LR_GRID)
        if trials_per_method[m] > MAX_TRIALS and args.stalebank_grid == "equal":
            raise SystemExit(f"{m}: {trials_per_method[m]} pilot trials > MAX_TRIALS={MAX_TRIALS}")
        for (label, over), lr in itertools.product(grid, LR_GRID):
            trial = f"{label}__lr{lr}"
            meta = {"method": m, "trial": trial, "server": over, "lr": lr}
            body = {"experiment": {"name": f"{m}__{trial}", "group": f"pilot_{PILOT_DS}", "method": m, "pilot": meta},
                    "seed": PILOT_SEED, "run": PILOT_RUN, **deep_merge(over, {"client": {"lr": lr}})}
            dump(os.path.join(CFG, "pilot", m, f"{trial}.yaml"),
                 {"_base_": [f"../../datasets/{PILOT_DS}.yaml", f"../../methods/{m}.yaml"], **body})
            # numpy-prototype twin (pipeline test only): same grid on configs/proto/base.yaml, M = 5
            pbody = deep_merge(body, {"experiment": {"group": "pilot_proto"},
                                      "run": {"max_sim_time_h": 1.0, "eval_interval_h": 0.05},
                                      "backend": {"device": "cpu"}})
            pm = deep_merge(METHODS[m], {"strategy": {"params": {"buffer_size": 5}}}) \
                if "buffer_size" in METHODS[m]["strategy"]["params"] else METHODS[m]
            dump(os.path.join(CFG, "proto_pilot", m, f"{trial}.yaml"),
                 {"_base_": ["../../proto/base.yaml"], **deep_merge(deep_merge(pm, {"data": {"val_size": 150}}), pbody)})
            n_pilot += 1
    with open(os.path.join(CFG, "pilot", "TRIALS.md"), "w") as f:
        f.write("| method | trials (server grid x lr grid) |\n|---|---:|\n")
        for m, n in trials_per_method.items():
            f.write(f"| {m} | {n} |\n")
        f.write(f"| **total** | **{sum(trials_per_method.values())}** |\n")
    print(f"wrote {n_main} main, {n_abl} ablation, {n_pilot} pilot (+{n_pilot} proto_pilot) configs under {CFG}")


if __name__ == "__main__":
    main()
