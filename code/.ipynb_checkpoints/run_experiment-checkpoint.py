#!/usr/bin/env python
"""Run one StaleBank / baseline experiment from a YAML config.

Examples
--------
python run_experiment.py --config configs/main/cifar10_a0.1/stalebank.yaml --seed 42
python run_experiment.py --config configs/proto/stalebank.yaml --seed 42          # numpy, no GPU
python run_experiment.py --config ... --set strategy.params.a=1.0 --set compression.topk=0.05

Outputs go to ``<out_root>/<experiment.group>/<experiment.name>/seed<seed>/`` (config.yaml,
eval.jsonl, eval.csv, steps.jsonl, clients_final.csv, summary.json, stdout.log via run_all.sh).
"""
from __future__ import annotations

import argparse
import os
import platform
import random
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stalebank.config import execute, load_config, run_dir  # noqa: E402

NUMPY_DATASETS = {"digits"}


def seed_everything(seed: int, deterministic: bool, use_torch: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if use_torch:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)


def build_task(cfg: Dict[str, Any]):
    seed = int(cfg["seed"])
    if cfg["data"]["dataset"] in NUMPY_DATASETS:
        from proto.numpy_task import NumpyTask
        from stalebank.backend import NumpyOps
        return NumpyTask(cfg, seed), NumpyOps()
    from stalebank.backend import TorchOps
    from stalebank.client import build_torch_task
    dev = cfg["backend"].get("device", "cuda")
    import torch
    if dev.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU", flush=True)
        dev = "cpu"
    return build_torch_task(cfg, seed, dev), TorchOps(dev)


def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"python": platform.python_version(), "numpy": str(np.__version__),
                            "host": platform.node(), "start_time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        info.update({"torch": str(torch.__version__),
                     "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
                     "gpu": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None})
    except ImportError:
        pass
    return info


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="dotted override, value parsed as YAML (repeatable)")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--skip-existing", action="store_true", help="skip if summary.json already exists")
    ap.add_argument("--dry-run", action="store_true", help="build data/model, print sizes, do not train")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    out = run_dir(cfg, args.out_root)
    if args.skip_existing and os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] {out}")
        return {}
    os.makedirs(out, exist_ok=True)
    use_torch = cfg["data"]["dataset"] not in NUMPY_DATASETS
    seed_everything(int(cfg["seed"]), bool(cfg["backend"].get("deterministic", True)), use_torch)
    cfg["_env"] = env_info()
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    task, ops = build_task(cfg)
    if args.dry_run:
        from stalebank.sparsify import ByteModel, expected_upload_bytes, total_numel
        n = total_numel(task.segments)
        bm = ByteModel(index_bytes=int(cfg["compression"]["index_bytes"]))
        steps = [task.local_steps(k) for k in range(task.num_clients)]
        print(f"[dry-run] clients={task.num_clients} params={n} model={n * 4 / 1e6:.2f}MB "
              f"upload={expected_upload_bytes(task.segments, float(cfg['compression']['topk']), bm) / 1e6:.2f}MB "
              f"local_steps mean={np.mean(steps):.1f} min={min(steps)} max={max(steps)}")
        return {}
    summary, _ = execute(cfg, task, ops, out, verbose=not args.quiet)
    print(f"[done] {out} acc={summary['final'].get('acc')} steps={summary['server_steps']} "
          f"stop={summary['stop_reason']} wall={summary['wall_time_s']:.0f}s", flush=True)
    return summary


if __name__ == "__main__":
    main()
