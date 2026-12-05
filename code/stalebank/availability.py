"""Client availability models (spec: optional FedScale client-behaviour trace; otherwise an on/off
Markov chain per client). All models expose the same interface over simulated time (seconds):

* ``is_available(k, t)``
* ``online_through(k, t0, t1)``  -- online during the whole interval [t0, t1]
* ``next_offline(k, t)``         -- first time >= t at which k goes offline (inf if never)
* ``next_online(k, t)``          -- first time >= t at which k is online (inf if never)
"""
from __future__ import annotations

import bisect
import math
import pickle
from typing import Dict, List, Optional, Sequence

import numpy as np


class AlwaysAvailable:
    def is_available(self, k: int, t: float) -> bool:
        return True

    def online_through(self, k: int, t0: float, t1: float) -> bool:
        return True

    def next_offline(self, k: int, t: float) -> float:
        return math.inf

    def next_online(self, k: int, t: float) -> float:
        return t


class IntervalAvailability:
    """Availability given by per-client sorted, disjoint on-intervals [start, end).

    If ``period`` is set, the pattern repeats with that period (FedScale semantics:
    ``norm_time = t % finish_time``).
    """

    def __init__(self, intervals: Sequence[Sequence[tuple]], period: Optional[Sequence[float]] = None) -> None:
        self.starts: List[List[float]] = [[float(a) for a, _ in iv] for iv in intervals]
        self.ends: List[List[float]] = [[float(b) for _, b in iv] for iv in intervals]
        self.period = list(period) if period is not None else None

    def _locate(self, k: int, t: float):
        """Return (interval index or -1, offset) for time t (offset = period shift)."""
        off = 0.0
        if self.period is not None and self.period[k] > 0:
            p = self.period[k]
            off = math.floor(t / p) * p
            t = t - off
        i = bisect.bisect_right(self.starts[k], t) - 1
        if i >= 0 and t < self.ends[k][i]:
            return i, off
        return -1, off

    def is_available(self, k: int, t: float) -> bool:
        return self._locate(k, t)[0] >= 0

    def next_offline(self, k: int, t: float) -> float:
        i, off = self._locate(k, t)
        if i < 0:
            return t
        end = self.ends[k][i] + off
        p = self.period[k] if self.period is not None else 0.0
        if p > 0 and self.ends[k][i] >= p and self.starts[k][0] <= 0.0:
            # on-interval touches the period boundary and the next period starts "on": it wraps
            if len(self.starts[k]) == 1:
                return math.inf  # always on
            return off + p + self.ends[k][0]
        return end

    def online_through(self, k: int, t0: float, t1: float) -> bool:
        return self.is_available(k, t0) and self.next_offline(k, t0) >= t1

    def next_online(self, k: int, t: float) -> float:
        if self.is_available(k, t):
            return t
        _, off = self._locate(k, t)
        tt = t - off
        j = bisect.bisect_right(self.starts[k], tt)
        if j < len(self.starts[k]):
            return self.starts[k][j] + off
        if self.period is not None and self.period[k] > 0 and self.starts[k]:
            return self.starts[k][0] + off + self.period[k]
        return math.inf


def markov_availability(num_clients: int, mean_on_s: float, mean_off_s: float, horizon_s: float,
                        seed: int) -> IntervalAvailability:
    """Continuous-time two-state (on/off) Markov chain per client with exponential holding times;
    the initial state is drawn from the stationary distribution (OD-A1)."""
    rng = np.random.default_rng(seed + 104729)
    p_on = mean_on_s / (mean_on_s + mean_off_s)
    all_iv = []
    for _ in range(num_clients):
        t, on = 0.0, rng.random() < p_on
        iv = []
        while t < horizon_s * 1.05 + 1.0:
            dur = rng.exponential(mean_on_s if on else mean_off_s)
            if on:
                iv.append((t, t + dur))
            t += dur
            on = not on
        all_iv.append(iv)
    return IntervalAvailability(all_iv)


def load_fedscale_trace(path: str, num_clients: int, seed: int) -> IntervalAvailability:
    """Load a FedScale ``client_behave_trace`` pickle: {id: {'active': [...], 'inactive': [...],
    'finish_time': T, ...}}. Client k is mapped to a trace drawn without replacement (with
    replacement if there are fewer traces than clients) using ``seed`` (OD-A2)."""
    with open(path, "rb") as f:
        trace: Dict = pickle.load(f)
    keys = sorted(trace.keys())
    rng = np.random.default_rng(seed + 15485863)
    pick = rng.choice(len(keys), size=num_clients, replace=len(keys) < num_clients)
    intervals, periods = [], []
    for j in pick:
        tr = trace[keys[int(j)]]
        act, ina = list(tr["active"]), list(tr["inactive"])
        iv = [(float(a), float(b)) for a, b in zip(act, ina) if b > a]
        intervals.append(iv)
        periods.append(float(tr.get("finish_time", 0.0)) or 0.0)
    return IntervalAvailability(intervals, periods)


def build_availability(cfg: dict, num_clients: int, horizon_s: float, seed: int):
    kind = (cfg or {}).get("type", "always")
    if kind == "always":
        return AlwaysAvailable()
    if kind == "markov":
        return markov_availability(num_clients, float(cfg.get("mean_on_s", 3600.0)),
                                   float(cfg.get("mean_off_s", 1800.0)), horizon_s, seed)
    if kind == "fedscale":
        return load_fedscale_trace(cfg["trace_path"], num_clients, seed)
    raise ValueError(f"unknown availability type {kind!r}")
