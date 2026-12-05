"""End-to-end checks of the event-driven simulator on the numpy digits task."""
import copy
import math

import numpy as np
import pytest

from proto.numpy_task import NumpyTask
from stalebank.availability import IntervalAvailability, markov_availability
from stalebank.backend import NumpyOps
from stalebank.config import execute, load_config
import os

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "proto")


def cfg_for(name, **over):
    cfg = load_config(os.path.join(CFG_DIR, f"{name}.yaml"))
    cfg["run"]["max_sim_time_h"] = over.pop("hours", 1.0)
    cfg["run"]["client_eval_every"] = 0
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    return cfg


def run(cfg, seed=42):
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = seed
    task = NumpyTask(cfg, seed)
    summary, strat = execute(cfg, task, NumpyOps(), None, verbose=False)
    return summary, strat, task


def test_stalebank_special_case_reproduces_fedbuff_end_to_end():
    """a=0, quality off, K=100%, lambda=0 must reproduce FedBuff (same events, same model)."""
    s1, st1, _ = run(cfg_for("stalebank_as_fedbuff"))
    s2, st2, _ = run(cfg_for("fedbuff"))
    for k in ("uploads", "server_steps", "bytes_up_mb", "bytes_down_mb", "staleness_hist", "uploads_per_class"):
        assert s1[k] == s2[k], k
    np.testing.assert_allclose(st1.w, st2.w, rtol=0, atol=1e-10)
    assert s1["final"]["acc"] == s2["final"]["acc"]


def test_determinism_same_seed():
    a, sa, _ = run(cfg_for("stalebank"))
    b, sb, _ = run(cfg_for("stalebank"))
    np.testing.assert_array_equal(sa.w, sb.w)
    assert a["staleness_hist"] == b["staleness_hist"]
    c, sc, _ = run(cfg_for("stalebank"), seed=84)
    assert not np.array_equal(sa.w, sc.w)


@pytest.mark.parametrize("name", ["stalebank", "fedbuff", "fedasync", "fedavg"])
def test_no_divergence_and_learns(name):
    s, st, task = run(cfg_for(name))
    assert not s["diverged"] and np.all(np.isfinite(st.w))
    assert s["final"]["acc"] > 0.85, s["final"]["acc"]


def test_stalebank_stable_under_aggressive_settings():
    """Large lr, heavy staleness (concurrency 40, slow devices), K=5%: still finite."""
    cfg = cfg_for("stalebank", hours=2.0)
    cfg["client"]["lr"] = 0.3
    cfg["system"]["concurrency"] = 40
    cfg["compression"]["topk"] = 0.05
    s, st, _ = run(cfg)
    assert not s["diverged"] and np.all(np.isfinite(st.w))
    assert max(int(k) for k in s["staleness_hist"]) >= 10  # the setting really is stale


def test_staleness_and_concurrency_bookkeeping():
    from stalebank.metrics import Tracker
    seen = {"max_active": 0}
    orig_d, orig_u, orig_f = Tracker.on_dispatch, Tracker.on_upload, Tracker.on_fail

    def act(self):
        return self.n_dispatch - self.n_uploads - self.n_fail

    def on_dispatch(self, k, nbytes=None):
        orig_d(self, k, nbytes)
        seen["max_active"] = max(seen["max_active"], act(self))

    Tracker.on_dispatch = on_dispatch
    try:
        cfg = cfg_for("stalebank")
        cfg["system"]["availability"] = {"type": "markov", "mean_on_s": 900, "mean_off_s": 600}
        s, _, _ = run(cfg)
    finally:
        Tracker.on_dispatch = orig_d
    assert seen["max_active"] <= cfg["system"]["concurrency"]
    assert s["failed"] > 0  # some clients dropped offline mid-training
    assert sum(s["staleness_hist"].values()) == s["server_steps"] * cfg["strategy"]["params"]["buffer_size"]


def test_sync_over_selection_and_deadline():
    cfg = cfg_for("fedavg")
    s, _, _ = run(cfg)
    C = cfg["system"]["concurrency"]
    sel = math.ceil(C * 1.3)
    assert s["dispatches"] == s["server_steps"] * sel or s["dispatches"] - sel == s["server_steps"] * sel
    assert s["uploads"] == s["server_steps"] * C
    assert set(s["staleness_hist"]) == {"0"}
    cfg["system"]["deadline_s"] = 30.0  # tight deadline: fewer than C aggregated in some rounds
    s2, _, _ = run(cfg)
    assert s2["uploads"] < s2["server_steps"] * C


def test_interval_availability_semantics():
    av = IntervalAvailability([[(0, 10), (20, 30)]])
    assert av.is_available(0, 5) and not av.is_available(0, 15)
    assert av.online_through(0, 2, 9) and not av.online_through(0, 2, 12)
    assert av.next_online(0, 12) == 20 and av.next_offline(0, 21) == 30
    assert av.next_online(0, 31) == math.inf
    per = IntervalAvailability([[(0, 10), (50, 100)]], period=[100])  # FedScale-style periodic trace
    assert per.is_available(0, 105) and not per.is_available(0, 130)
    assert per.next_offline(0, 60) == 110  # [50,100) wraps into [100,110)
    assert per.next_online(0, 130) == 150
    mk = markov_availability(200, 100.0, 50.0, 10_000, seed=0)
    frac = np.mean([mk.is_available(k, 5000.0) for k in range(200)])
    assert 0.5 < frac < 0.8  # stationary on-probability 2/3


@pytest.mark.parametrize("name", ["stalebank", "fedbuff", "fedbuff_m", "ca2fl", "fadas", "seafl"])
def test_buffer_rule_one_update_per_client_and_saturation(name):
    """Spec v2: at most one update per client per buffer; buffered clients get no new work until the
    next flush; idle slots go to other eligible clients so concurrency stays saturated."""
    cfg = cfg_for(name, hours=0.5)
    # small population so that the rule binds: N=13, concurrency 10, M=5 -> busy + buffered can reach
    # 10 + 4 > 13, i.e. the eligible pool runs dry and a slot must stay idle until the next flush
    N = 13
    cfg["data"]["num_clients"] = N
    cfg["data"]["min_size"] = 5
    sims = []
    task = NumpyTask(cfg, 7)
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = 7

    def hook(sim):
        sim.occupancy_log = []
        sims.append(sim)
        orig = sim.strategy._flush

        def checked(buf, now):
            ids = [u.client_id for u in buf]
            assert len(ids) == len(set(ids)), f"duplicate client in buffer {ids}"
            return orig(buf, now)
        sim.strategy._flush = checked

    summ, _ = execute(cfg, task, NumpyOps(), None, verbose=False, sim_hook=hook)
    log = sims[0].occupancy_log
    assert summ["server_steps"] > 20
    C = cfg["system"]["concurrency"]
    starved = 0
    for t, busy, eligible, busy_set, in_buf in log:
        assert not (busy_set & in_buf), "a client is training while its update sits in the buffer"
        assert busy < C  # fill() only logs when a slot is free
        if eligible == 0:
            starved += 1  # legitimately idle: every idle client is in the buffer
            assert len(in_buf) + busy == N  # every client is either training or buffered
    # whenever an eligible client existed, fill dispatched it (the next log entry has busy+1 or a flush)
    for (t0, b0, e0, _, _), (t1, b1, _, _, _) in zip(log, log[1:]):
        if e0 > 0 and t1 == t0:
            assert b1 == b0 + 1
    assert starved > 0  # the scenario really exercised the starvation path


def test_flush_unlocks_buffered_clients():
    """After each flush the buffered clients are eligible again (no permanent starvation)."""
    cfg = cfg_for("stalebank", hours=0.5)
    cfg["data"]["num_clients"] = 12
    cfg["data"]["min_size"] = 5
    cfg["seed"] = 3
    s, st = execute(cfg, NumpyTask(cfg, 3), NumpyOps(), None, verbose=False)
    assert s["server_steps"] > 20 and s["uploads"] >= s["server_steps"] * 5


@pytest.mark.parametrize("name", ["fedbuff_m", "fedbuff_topk_ef", "ca2fl", "fadas", "seafl"])
def test_new_baselines_learn(name):
    s, st, _ = run(cfg_for(name))
    assert not s["diverged"] and np.all(np.isfinite(st.w))
    assert s["final"]["acc"] > 0.85, s["final"]["acc"]


def test_validation_split_logged():
    cfg = cfg_for("stalebank", hours=0.2)
    cfg["data"]["val_size"] = 150
    s, _, task = run(cfg)
    assert task.has_val and len(task.yv) == 150
    assert s["final"]["val_acc"] is not None
