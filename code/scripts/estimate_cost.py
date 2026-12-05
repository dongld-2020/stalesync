#!/usr/bin/env python
"""Estimate participations / server steps / GPU-hours per config WITHOUT training (numpy only).

It replays the simulator's timing model (``stalebank.simulator.SystemModel``, uniform client
selection, always-available clients) with the real model sizes (analytic parameter counts) and an
approximate client-size distribution, then converts local SGD steps into GPU time with assumed
per-step costs (``STEP_MS``; calibrate on your GPU: the per-run ``eval.jsonl`` logs ``wall_s``).

python scripts/estimate_cost.py               # all main + ablation configs, markdown table
"""
from __future__ import annotations

import glob
import heapq
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stalebank.config import load_config  # noqa: E402
from stalebank.partition import dirichlet_partition  # noqa: E402
from stalebank.simulator import SystemModel  # noqa: E402
from stalebank.sparsify import ByteModel, expected_upload_bytes, make_segments  # noqa: E402

ASYNC = ("stalebank", "fedbuff", "fedbuff_m", "fedasync", "ca2fl", "fadas", "seafl")

# assumed GPU cost (A100 / RTX 4090 class): ms per local SGD step, ms overhead per participation,
# seconds per evaluation (global test + amortised client eval)
STEP_MS = {"resnet18": 14.0, "cnn_gn": 2.0, "resnet20": 6.0}
PART_MS = {"resnet18": 25.0, "cnn_gn": 8.0, "resnet20": 4.0}
EVAL_S = {"resnet18": 3.0, "cnn_gn": 1.0, "resnet20": 0.5}


def _conv(ci: int, co: int, k: int, bias: bool = False) -> int:
    return ci * co * k * k + (co if bias else 0)


def param_segments(arch: str, num_classes: int, in_ch: int):
    segs: List[Tuple[str, int]] = []
    if arch == "cnn_gn":
        segs += [("c1", _conv(in_ch, 32, 5, True)), ("n1", 64), ("c2", _conv(32, 64, 5, True)), ("n2", 128),
                 ("fc1", 64 * 7 * 7 * 2048 + 2048), ("fc2", 2048 * num_classes + num_classes)]
        return make_segments(segs)
    blocks, widths = ([2, 2, 2, 2], [64, 128, 256, 512]) if arch == "resnet18" else ([3, 3, 3], [16, 32, 64])
    segs += [("stem", _conv(in_ch, widths[0], 3)), ("n0", 2 * widths[0])]
    cin = widths[0]
    for i, (nb, w) in enumerate(zip(blocks, widths)):
        for j in range(nb):
            stride = 2 if (i > 0 and j == 0) else 1
            segs += [("c1", _conv(cin, w, 3)), ("n1", 2 * w), ("c2", _conv(w, w, 3)), ("n2", 2 * w)]
            if stride != 1 or cin != w:
                segs += [("sc", _conv(cin, w, 1)), ("nsc", 2 * w)]
            cin = w
    segs += [("fc", cin * num_classes + num_classes)]
    return make_segments(segs)


def client_sizes(cfg) -> Tuple[List[int], int, int]:
    d = cfg["data"]
    rng = np.random.default_rng(0)
    ds = d["dataset"]
    if ds == "femnist":
        n = int(d.get("femnist_writers", 500))
        sizes = np.maximum(10, rng.lognormal(math.log(180), 0.5, size=n)).astype(int)  # ~LEAF train/writer
        return sizes.tolist(), 62, 1
    per_class = {"cifar10": [5000] * 10, "cifar100": [500] * 100,
                 "bloodmnist": [852, 2181, 1085, 2026, 849, 993, 2330, 1643]}[ds]
    labels = np.concatenate([np.full(c, i) for i, c in enumerate(per_class)])
    parts = dirichlet_partition(labels, int(d["num_clients"]), float(d["alpha"]), 0, min_size=int(d.get("min_size", 10)))
    sizes = [int(round(len(p) * (1 - float(d["local_test_frac"])))) for p in parts]
    return sizes, len(per_class), 3


def simulate(cfg, steps: List[int], up_bytes: int, model_bytes: int) -> Dict[str, float]:
    sysc = cfg["system"]
    N = len(steps)
    sm = SystemModel(sysc, N, steps, model_bytes, int(cfg["seed"]))
    T = float(cfg["run"]["max_sim_time_h"]) * 3600
    C = int(sysc["concurrency"])
    disp = [0] * N
    parts = local = 0
    name = cfg["strategy"]["name"]
    if name in ASYNC:
        heap, busy = [], set()
        buffered = name != "fedasync"
        Mb = int(cfg["strategy"]["params"].get("buffer_size", 10)) if buffered else 1
        in_buf: set = set()

        def fill(now):
            while len(busy) < C:
                cands = [k for k in range(N) if k not in busy and k not in in_buf]  # spec v2 buffer rule
                if not cands:
                    return
                k = cands[int(sm.rng.integers(len(cands)))]
                d = sm.duration(k, disp[k], up_bytes)
                disp[k] += 1
                busy.add(k)
                heapq.heappush(heap, (now + d, k))
        fill(0.0)
        while heap:
            t, k = heapq.heappop(heap)
            if t > T:
                break
            busy.discard(k)
            parts += 1
            local += steps[k]
            if buffered:
                in_buf.add(k)
                if len(in_buf) == Mb:
                    in_buf.clear()
            fill(t)
        return {"participations": parts, "local_steps": local, "server_steps": parts // Mb}
    now, rounds, over, dl = 0.0, 0, float(sysc.get("over_selection", 0.3)), sysc.get("deadline_s")
    while True:
        sel = sm.rng.choice(N, size=min(N, math.ceil(C * (1 + over))), replace=False)
        fin = sorted((sm.duration(int(k), disp[int(k)], up_bytes), int(k)) for k in sel)
        for k in sel:
            disp[int(k)] += 1
        if dl:
            fin = [f for f in fin if f[0] <= dl]
        agg = fin[:C]
        end = now + (agg[-1][0] if len(agg) == C else (dl if dl else fin[-1][0]))
        if end > T:
            break
        now, rounds = end, rounds + 1
        parts += len(agg)
        local += sum(steps[k] for _, k in agg)
    return {"participations": parts, "local_steps": local, "server_steps": rounds}


_MEMO: Dict[tuple, Dict[str, float]] = {}


def estimate(path: str) -> Dict[str, object]:
    cfg = load_config(path)
    key = (cfg["data"]["dataset"], cfg["data"].get("alpha"), cfg["strategy"]["name"],
           cfg["strategy"]["params"].get("buffer_size"), cfg["compression"]["topk"], cfg["run"]["max_sim_time_h"],
           cfg["model"].get("norm"), cfg["client"]["local_epochs"], cfg["run"].get("eval_interval_h"))
    if key in _MEMO:
        return {**_MEMO[key], "config": os.path.relpath(path)}
    sizes, ncls, inch = client_sizes(cfg)
    B, E = int(cfg["client"]["batch_size"]), int(cfg["client"]["local_epochs"])
    steps = [E * math.ceil(n / B) for n in sizes]
    arch = cfg["model"]["arch"]
    segs = param_segments(arch, ncls, inch)
    numel = segs[-1].offset + segs[-1].numel
    up = expected_upload_bytes(segs, float(cfg["compression"]["topk"]),
                               ByteModel(index_bytes=int(cfg["compression"]["index_bytes"])))
    r = simulate(cfg, steps, up, numel * 4)
    evals = float(cfg["run"]["max_sim_time_h"]) / float(cfg["run"]["eval_interval_h"])
    gpu_s = r["local_steps"] * STEP_MS[arch] / 1e3 + r["participations"] * PART_MS[arch] / 1e3 + evals * EVAL_S[arch]
    gpu_s *= 1.3 if cfg["model"].get("norm") == "bn" else 1.0
    out = {"config": os.path.relpath(path), "params_M": numel / 1e6, "upload_MB": up / 1e6, **r, "gpu_h": gpu_s / 3600}
    _MEMO[key] = out
    return out


def main() -> None:
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs")
    pilot = sorted(glob.glob(os.path.join(root, "pilot", "*", "*.yaml")))
    prow = [estimate(p) for p in pilot]
    per_m: Dict[str, list] = {}
    for p, r in zip(pilot, prow):
        per_m.setdefault(p.split(os.sep)[-2], []).append(r["gpu_h"])
    print("### Pilot (CIFAR-10 Dir 0.1, 1 seed, 12 h simulated, val-acc selection)\n")
    print("| method | trials | est. GPU-h |\n|---|---:|---:|")
    for m, v in per_m.items():
        print(f"| {m} | {len(v)} | {sum(v):.1f} |")
    print(f"| **total** | **{len(prow)}** | **{sum(r['gpu_h'] for r in prow):.1f}** |\n")
    paths = sorted(glob.glob(os.path.join(root, "main", "*", "*.yaml"))) + sorted(glob.glob(os.path.join(root, "ablation", "*.yaml")))
    rows = [estimate(p) for p in paths]
    print("### Main + ablations (per seed)\n")
    print("| config | params (M) | upload/client (MB) | participations | server steps | est. GPU-h / seed |")
    print("|---|---:|---:|---:|---:|---:|")
    tot = 0.0
    for r in rows:
        print(f"| {r['config'].split('configs/')[-1]} | {r['params_M']:.2f} | {r['upload_MB']:.1f} | {r['participations']} | "
              f"{r['server_steps']} | {r['gpu_h']:.2f} |")
        tot += r["gpu_h"]
    main_h = sum(r["gpu_h"] for r in rows if "/main/" in "/" + r["config"])
    print(f"\nTotal for one seed: {tot:.1f} GPU-h (main {main_h:.1f}, ablations {tot - main_h:.1f}); "
          f"x3 seeds = {3 * tot:.1f} GPU-h; + pilot {sum(r['gpu_h'] for r in prow):.1f} GPU-h")


if __name__ == "__main__":
    main()
