"""YAML config loading (with ``_base_`` inheritance + dotted CLI overrides) and the backend-agnostic
run orchestration shared by ``run_experiment.py`` (torch) and the numpy prototype."""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

DEFAULTS: Dict[str, Any] = {
    "experiment": {"name": "unnamed", "group": "default", "method": "stalebank"},
    "seed": 42,
    "data": {"dataset": "cifar10", "root": "./data", "num_clients": 100, "alpha": 0.5,
             "local_test_frac": 0.2, "min_size": 10, "data_seed": None, "femnist_writers": 500,
             "augment": None},
    "model": {"arch": "resnet18", "norm": "gn", "gn_groups": 2},
    "client": {"local_epochs": 1, "batch_size": 32, "lr": 0.05, "momentum": 0.0, "weight_decay": 0.0,
               "prox_mu": 0.0},
    "compression": {"topk": 1.0, "error_feedback": False, "ef_offload": False, "quant_bits": 0, "index_bytes": 4, "value_bytes": 4,
                    "header_bytes_per_tensor": 0, "meta_bytes": 0,
                    "downlink": {"mode": "full", "topk": 1.0}},
    "system": {"concurrency": 20, "noise_sigma": 0.3, "latency_s": 0.05, "base_batch_time_s": 0.1,
               "include_download_time": False, "over_selection": 0.3, "deadline_s": None,
               "availability": {"type": "always"}},
    "strategy": {"name": "stalebank", "params": {}},
    "run": {"max_sim_time_h": 24.0, "max_server_steps": 0, "max_uploads": 0, "eval_interval_h": 0.25,
            "client_eval_every": 4, "align_every": 0, "probe_size": 2048, "target_acc": [],
            "log_steps": True, "stop_on_divergence": True},
    "backend": {"device": "cuda", "deterministic": True, "eval_batch_size": 1024},
}


def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "params":
            out[k] = deep_merge(out[k], v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict) and k == "params":
            out[k] = {**out[k], **v}
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: Dict[str, Any] = {}
    for b in bases:
        merged = deep_merge(merged, load_yaml(os.path.join(os.path.dirname(path), b)))
    return deep_merge(merged, cfg)


def apply_overrides(cfg: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """``a.b.c=value`` (value parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def load_config(path: Optional[str], overrides: Optional[List[str]] = None) -> Dict[str, Any]:
    cfg = deep_merge(DEFAULTS, load_yaml(path) if path else {})
    return apply_overrides(cfg, overrides or [])


def run_dir(cfg: Dict[str, Any], out_root: str) -> str:
    e = cfg["experiment"]
    return os.path.join(out_root, str(e.get("group", "default")), str(e["name"]), f"seed{cfg['seed']}")


def execute(cfg: Dict[str, Any], task: Any, ops: Any, out_dir: Optional[str], verbose: bool = True,
            sim_hook: Any = None) -> Tuple[Dict[str, Any], Any]:
    """Build sparsifier/strategy/system/simulator around an already-built ``task`` and run.

    Returns (summary dict, strategy) -- the strategy holds the final global model.
    """
    from .availability import build_availability
    from .client_common import ClientRuntime
    from .metrics import Tracker
    from .server import build_strategy
    from .simulator import AsyncSimulator, Downlink, RunLimits, SyncSimulator, SystemModel
    from .sparsify import ByteModel, Sparsifier, total_numel

    seed = int(cfg["seed"])
    comp = cfg["compression"]
    bm = ByteModel(value_bytes=int(comp["value_bytes"]), index_bytes=int(comp["index_bytes"]),
                   header_bytes_per_tensor=int(comp["header_bytes_per_tensor"]),
                   meta_bytes=int(comp["meta_bytes"]))
    sp = Sparsifier(task.segments, float(comp["topk"]), ops, bm, bool(comp["error_feedback"]),
                    ef_offload=bool(comp.get("ef_offload", False)),
                    quant_bits=int(comp.get("quant_bits", 0) or 0))
    runtime = ClientRuntime(task, sp, seed, prox_mu=float(cfg["client"].get("prox_mu", 0.0)))
    w0 = task.init_weights(seed)
    strat = build_strategy(cfg["strategy"]["name"], w0, ops, dict(cfg["strategy"].get("params") or {}),
                           num_clients=task.num_clients)
    numel = total_numel(task.segments)
    model_bytes = numel * 4
    sysc = cfg["system"]
    system = SystemModel(sysc, task.num_clients, [task.local_steps(k) for k in range(task.num_clients)],
                         model_bytes, seed)
    limits = RunLimits.from_cfg(cfg["run"])
    avail = build_availability(sysc.get("availability"), task.num_clients, limits.max_sim_time_s, seed)
    tracker = Tracker(task, ops, system.class_names(), out_dir, cfg["run"], model_bytes, verbose=verbose)
    if out_dir:  # per-client metadata (n_k -> objective weights p_k; device class) for theory diagnostics
        with open(os.path.join(out_dir, "clients_meta.csv"), "w") as f:
            f.write("client,num_samples,device_class\n")
            for k, c in enumerate(system.class_names()):
                f.write(f"{k},{task.num_samples(k)},{c}\n")
    args = (strat, runtime, system, avail, tracker, limits, sp.expected_bytes(), int(sysc["concurrency"]))
    downlink = Downlink({**(comp.get("downlink") or {}), "seed": seed}, w0, task.segments, ops, bm, model_bytes)
    if strat.mode == "async":
        sim = AsyncSimulator(*args, downlink=downlink)
    else:
        if downlink.mode != "full":
            raise ValueError("compression.downlink.mode = sync is implemented for asynchronous strategies only")
        sim = SyncSimulator(*args, over_selection=float(sysc.get("over_selection", 0.3)),
                            deadline_s=sysc.get("deadline_s"))
    if sim_hook is not None:  # tests: inspect / instrument the simulator before it runs
        sim_hook(sim)
    summary = sim.run()
    summary.update({"num_params": numel, "model_mb": model_bytes / 1e6, "upload_mb_per_client": sp.expected_bytes() / 1e6,
                    "mode": strat.mode, "experiment": cfg["experiment"], "seed": seed,
                    "downlink": downlink.summary()})
    tracker.close()
    if out_dir:
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
    return summary, strat
