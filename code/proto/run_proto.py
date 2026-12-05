#!/usr/bin/env python
"""Run the numpy reference prototype end to end (CPU, ~1 min) and write proto/results/:

* runs/                          raw logs (same format as the GPU runs)
* main_proto.md / summary.csv    aggregated table (3 seeds, mean ± std)
* figs/*.png                     acc vs simulated time / bytes / steps, client-level, staleness
* sanity_checks.json             FedBuff-equivalence max |w_a - w_b|, divergence flags, test summary

python proto/run_proto.py [--skip-tests]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from proto.numpy_task import NumpyTask  # noqa: E402
from stalebank.backend import NumpyOps  # noqa: E402
from stalebank.config import execute, load_config, run_dir  # noqa: E402

METHODS = ["stalebank", "stalebank_as_fedbuff", "fedbuff", "fedbuff_m", "fedbuff_topk", "fedbuff_topk_ef",
           "fedasync", "ca2fl", "fadas", "seafl", "fedavg"]
SEEDS = [42, 84, 126]


def run_pilot(res: str) -> dict:
    """Pipeline test of the pilot -> select -> lock path on the numpy twin of the CIFAR pilot grid
    (configs/proto_pilot, 120 trials x 1 h simulated). Locked files go to proto/results/locked
    (NOT configs/locked)."""
    import glob

    import yaml

    from analysis.select_best import main as select_main
    pruns = os.path.join(res, "pilot_runs")
    shutil.rmtree(pruns, ignore_errors=True)
    paths = sorted(glob.glob(os.path.join(ROOT, "configs", "proto_pilot", "*", "*.yaml")))
    for p in paths:
        cfg = load_config(p)
        out = run_dir(cfg, pruns)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        execute(cfg, NumpyTask(cfg, int(cfg["seed"])), NumpyOps(), out, verbose=False)
    best = select_main(["--runs", pruns, "--group", "pilot_proto", "--budget-h", "1.0",
                        "--locked-dir", os.path.join(res, "locked"),
                        "--report", os.path.join(res, "pilot_selection.md"), "--no-regen"])
    shutil.rmtree(pruns, ignore_errors=True)  # keep only the selection report + locked files
    return {"trials": len(paths), "selected": {m: {"trial": r["trial"], "val_acc": r["score"]} for m, r in best.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-pilot", action="store_true")
    args = ap.parse_args()
    res = os.path.join(HERE, "results")
    runs = os.path.join(res, "runs")
    shutil.rmtree(runs, ignore_errors=True)
    os.makedirs(runs, exist_ok=True)
    checks: dict = {"runs": {}}
    finals = {}
    for m in METHODS:
        for s in SEEDS:
            cfg = load_config(os.path.join(ROOT, "configs", "proto", f"{m}.yaml"))
            cfg["seed"] = s
            out = run_dir(cfg, runs)
            os.makedirs(out, exist_ok=True)
            import yaml
            with open(os.path.join(out, "config.yaml"), "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            summ, strat = execute(cfg, NumpyTask(cfg, s), NumpyOps(), out, verbose=False)
            finals[(cfg["experiment"]["name"], s)] = strat.w
            checks["runs"][f"{cfg['experiment']['name']}/seed{s}"] = {
                "final_acc": summ["final"]["acc"], "diverged": summ["diverged"],
                "finite": bool(np.all(np.isfinite(strat.w))), "server_steps": summ["server_steps"],
                "uploads": summ["uploads"], "bytes_up_mb": round(summ["bytes_up_mb"], 3)}
            print(f"{cfg['experiment']['name']:>22s} seed={s} acc={summ['final']['acc']:.4f} "
                  f"steps={summ['server_steps']} up={summ['bytes_up_mb']:.2f}MB diverged={summ['diverged']}")
    checks["fedbuff_equivalence_max_abs_diff"] = {
        str(s): float(np.max(np.abs(finals[("stalebank_as_fedbuff", s)] - finals[("fedbuff", s)]))) for s in SEEDS}
    # stress setting (not plotted): large local lr, concurrency 40 -> heavy staleness
    stress = {}
    for m in ("stalebank", "fedbuff", "fedasync"):
        accs, div = [], []
        for s in SEEDS:
            cfg = load_config(os.path.join(ROOT, "configs", "proto", f"{m}.yaml"))
            cfg["seed"] = s
            cfg["client"]["lr"] = 0.3
            cfg["system"]["concurrency"] = 40
            cfg["run"]["max_sim_time_h"] = 1.0
            cfg["run"]["client_eval_every"] = 0
            summ, strat = execute(cfg, NumpyTask(cfg, s), NumpyOps(), None, verbose=False)
            accs.append(summ["final"]["acc"])
            div.append(bool(summ["diverged"]) or not bool(np.all(np.isfinite(strat.w))))
            if m == "stalebank":
                checks["runs"][f"stress_stalebank/seed{s}"] = {"final_acc": summ["final"]["acc"], "diverged": div[-1],
                                                               "finite": not div[-1]}
        stress[m] = {"final_acc_mean": float(np.mean([a for a in accs if a is not None])) if any(a is not None for a in accs) else None,
                     "final_acc_std": float(np.std([a for a in accs if a is not None], ddof=1)) if sum(a is not None for a in accs) > 1 else None,
                     "diverged_runs": int(sum(div))}
    checks["stress_lr0.3_concurrency40_1h"] = stress
    checks["stalebank_never_diverged"] = all(v["finite"] and not v["diverged"]
                                             for k, v in checks["runs"].items()
                                             if k.startswith("stalebank/") or k.startswith("stress_stalebank/"))
    if not args.skip_pilot:
        checks["pilot"] = run_pilot(res)
    from analysis.theory_diagnostics import main as td_main
    td = td_main(["--runs", runs, "--out", os.path.join(res, "theory_diagnostics.csv")])
    keys = ("T", "tau_mean", "tau_max", "tau2_s_Phi", "tau2_s_unweighted", "kappa_max", "Phi_min", "Phi_max",
            "eps_H10", "eps_H100", "delta_p", "W_T", "nu_p95", "theta_q", "ef_condition_nup95")
    checks["theory_diagnostics_seed42"] = {f"{r['experiment']}": {k: r.get(k) for k in keys}
                                           for r in td if r["seed"] == 42}
    subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "aggregate.py"), "--runs", runs, "--out", res],
                   check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "plots.py"), "--runs", runs, "--out",
                    os.path.join(res, "figs")], check=True)
    if not args.skip_tests:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", os.path.join(HERE, "tests")], cwd=ROOT,
                           capture_output=True, text=True)
        checks["pytest"] = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-500:]
        with open(os.path.join(res, "pytest_output.txt"), "w") as f:
            f.write(p.stdout + p.stderr)
    with open(os.path.join(res, "sanity_checks.json"), "w") as f:
        json.dump(checks, f, indent=1)
    print(json.dumps({k: v for k, v in checks.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
