"""Metrics, logging and post-hoc helpers (spec "Metrics").

Logged per run (directory ``<out>/``):

* ``eval.jsonl`` / ``eval.csv`` -- one row per evaluation on the simulated-time grid: time_s,
  version (server steps), global acc/loss, cumulative upload/download bytes and uploads; when
  client metrics are due also client_acc_mean, client_acc_worst10 and acc_<device class>.
* ``steps.jsonl`` -- one row per server step: version, time, client ids, device classes, taus,
  mixing weights, strategy extras (sbar, lambda_t, lambda_eff, ...), optional alignment cosines.
* ``summary.json`` -- totals, staleness histogram, time-to-target / bytes-to-target, final metrics.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time as _time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .backend import cosine


def worst_fraction_mean(accs: Sequence[float], frac: float = 0.1) -> float:
    """Mean accuracy of the worst ``frac`` of clients (at least one client) -- OD-M1."""
    a = np.sort(np.asarray([x for x in accs if np.isfinite(x)], dtype=float))
    if a.size == 0:
        return float("nan")
    n = max(1, int(math.ceil(frac * a.size)))
    return float(a[:n].mean())


def first_crossing(xs: Sequence[float], accs: Sequence[float], target: float) -> Optional[float]:
    """First x (time or bytes) at which acc >= target on the evaluation grid (no smoothing, OD-M2)."""
    for x, a in zip(xs, accs):
        if a is not None and np.isfinite(a) and a >= target:
            return float(x)
    return None


class JsonlWriter:
    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self.f = open(path, "w") if path else None
        self.rows: List[dict] = []

    def write(self, row: dict) -> None:
        self.rows.append(row)
        if self.f:
            self.f.write(json.dumps(row) + "\n")
            self.f.flush()

    def close(self) -> None:
        if self.f:
            self.f.close()


def _jsonable(x: Any) -> Any:
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


class Tracker:
    def __init__(self, task: Any, ops: Any, class_names: List[str], out_dir: Optional[str],
                 run_cfg: Dict[str, Any], model_bytes: int, verbose: bool = True) -> None:
        self.task, self.ops = task, ops
        self.class_names = class_names
        self.classes = sorted(set(class_names), key=class_names.index)
        self.out_dir = out_dir
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        self.eval_log = JsonlWriter(os.path.join(out_dir, "eval.jsonl") if out_dir else None)
        self.step_log = JsonlWriter(os.path.join(out_dir, "steps.jsonl") if out_dir else None)
        self.client_eval_every = int(run_cfg.get("client_eval_every", 4))
        self.align_every = int(run_cfg.get("align_every", 0) or 0)
        self.targets = [float(x) for x in (run_cfg.get("target_acc") or [])]
        self.log_steps = bool(run_cfg.get("log_steps", True))
        self.model_bytes = int(model_bytes)
        self.verbose = verbose
        self.bytes_up = 0
        self.bytes_down = 0
        self.n_uploads = 0
        self.n_dispatch = 0
        self.n_fail = 0
        self.n_discard = 0
        self.n_eval = 0
        self.diverged = False
        self.stale_hist: Counter = Counter()
        self.uploads_per_class: Counter = Counter()
        self.last_eval: Dict[str, Any] = {}
        self.t0 = _time.time()

    # ---------------- counters ----------------
    def on_dispatch(self, k: int, nbytes: Any = None) -> None:
        self.n_dispatch += 1
        self.bytes_down += self.model_bytes if nbytes is None else int(nbytes)

    def on_fail(self, k: int) -> None:
        self.n_fail += 1

    def on_discard(self, k: int) -> None:
        self.n_discard += 1

    def on_upload(self, upd: Any) -> None:
        self.n_uploads += 1
        self.bytes_up += int(upd.up_bytes)
        self.uploads_per_class[upd.device_class] += 1

    def wants_capture(self, next_version: int) -> bool:
        return self.align_every > 0 and next_version % self.align_every == 0

    # ---------------- steps ----------------
    def on_step(self, rec: Any, strategy: Any) -> None:
        for tau in rec.taus:
            self.stale_hist[int(tau)] += 1
        row: Dict[str, Any] = {"version": rec.version, "time_s": rec.time, "n": len(rec.client_ids),
                               "bytes_up": self.bytes_up, "bytes_down": self.bytes_down}
        if self.log_steps:
            row.update({"clients": rec.client_ids, "classes": rec.device_classes, "taus": rec.taus,
                        "weights": [float(w) for w in rec.weights]})  # full precision (theory diagnostics)
        row.update({k: _jsonable(v) for k, v in rec.extra.items()})
        if rec.w_before is not None:
            g = self.task.probe_gradient(rec.w_before)
            neg = -g
            step = strategy.w - rec.w_before
            row["cos_step_neg_grad"] = _jsonable(cosine(self.ops, step, neg))
            if rec.delta_buf is not None:
                row["cos_buf_neg_grad"] = _jsonable(cosine(self.ops, rec.delta_buf, neg))
            row["grad_norm"] = self.ops.norm(g)
        self.step_log.write(row)

    # ---------------- evaluation ----------------
    def evaluate(self, t: float, w: Any, version: int, final: bool = False) -> Dict[str, Any]:
        finite = self.ops.all_finite(w)
        res = self.task.evaluate(w) if finite else {"acc": float("nan"), "loss": float("nan")}
        row: Dict[str, Any] = {"time_s": float(t), "time_h": float(t) / 3600.0, "version": int(version),
                               "acc": _jsonable(float(res["acc"])), "loss": _jsonable(float(res["loss"])),
                               "bytes_up": self.bytes_up, "bytes_down": self.bytes_down,
                               "uploads": self.n_uploads, "wall_s": round(_time.time() - self.t0, 2),
                               "final": bool(final)}
        if finite and getattr(self.task, "has_val", False):
            rv = self.task.evaluate(w, split="val")
            row["val_acc"] = _jsonable(float(rv["acc"]))
            row["val_loss"] = _jsonable(float(rv["loss"]))
        if finite and (final or (self.client_eval_every > 0 and self.n_eval % self.client_eval_every == 0)):
            accs = np.asarray(self.task.evaluate_clients(w), dtype=float)
            row["client_acc_mean"] = _jsonable(float(np.nanmean(accs)))
            row["client_acc_worst10"] = _jsonable(worst_fraction_mean(accs, 0.1))
            names = np.asarray(self.class_names)
            for c in self.classes:
                sel = accs[names == c]
                row[f"acc_{c}"] = _jsonable(float(np.nanmean(sel)) if np.isfinite(sel).any() else float("nan"))
            if final and self.out_dir:
                with open(os.path.join(self.out_dir, "clients_final.csv"), "w", newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow(["client", "device_class", "acc"])
                    for k, (c, a) in enumerate(zip(self.class_names, accs)):
                        wr.writerow([k, c, a])
        self.eval_log.write(row)
        self.last_eval = row
        self.n_eval += 1
        if self.verbose:
            print(f"[eval] t={t / 3600:7.2f}h v={version:6d} acc={row['acc']} up={self.bytes_up / 1e6:9.1f}MB "
                  f"uploads={self.n_uploads} wall={row['wall_s']}s", flush=True)
        return row

    # ---------------- summary ----------------
    def summary(self, stop_reason: str, sim_time_s: float, wall_time_s: float) -> Dict[str, Any]:
        rows = self.eval_log.rows
        times = [r["time_s"] for r in rows]
        bts = [r["bytes_up"] for r in rows]
        accs = [r["acc"] if r["acc"] is not None else float("nan") for r in rows]
        tt = {}
        for tgt in self.targets:
            tt[str(tgt)] = {"time_h": (lambda v: v / 3600.0 if v is not None else None)(first_crossing(times, accs, tgt)),
                            "bytes_up_mb": (lambda v: v / 1e6 if v is not None else None)(first_crossing(bts, accs, tgt))}
        out = {
            "stop_reason": stop_reason, "diverged": self.diverged, "sim_time_h": sim_time_s / 3600.0,
            "wall_time_s": wall_time_s, "server_steps": self.last_eval.get("version"),
            "uploads": self.n_uploads, "dispatches": self.n_dispatch, "failed": self.n_fail,
            "discarded": self.n_discard,
            "bytes_up_mb": self.bytes_up / 1e6, "bytes_down_mb": self.bytes_down / 1e6,
            "final": {k: v for k, v in self.last_eval.items() if k not in ("final",)},
            "best_acc": _jsonable(float(np.nanmax(accs))) if np.isfinite(accs).any() else None,
            "targets": tt,
            "staleness_hist": {str(k): v for k, v in sorted(self.stale_hist.items())},
            "uploads_per_class": dict(self.uploads_per_class),
        }
        return out

    def close(self) -> None:
        self.eval_log.close()
        self.step_log.close()
        if self.out_dir and self.eval_log.rows:
            keys: List[str] = []
            for r in self.eval_log.rows:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=keys)
                wr.writeheader()
                for r in self.eval_log.rows:
                    wr.writerow(r)


def load_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def staleness_summary(hist: Dict[str, int]) -> Dict[str, float]:
    if not hist:
        return {"mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "max": float("nan")}
    vals = np.repeat(np.array([int(k) for k in hist]), np.array(list(hist.values())))
    return {"mean": float(vals.mean()), "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 90)), "max": float(vals.max())}


def iter_runs(root: str) -> Iterable[str]:
    for d, _, files in os.walk(root):
        if "summary.json" in files:
            yield d
