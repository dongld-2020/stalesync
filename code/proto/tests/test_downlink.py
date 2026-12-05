"""Downlink "sync" (spec v3): staleness-aware sparse synchronisation of a public model."""
import copy
import os

import numpy as np
import pytest

from proto.numpy_task import NumpyTask
from stalebank.backend import NumpyOps
from stalebank.config import execute, load_config
from stalebank.simulator import Downlink
from stalebank.sparsify import ByteModel, Segment

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "proto")


def cfg_for(name, hours=1.0):
    cfg = load_config(os.path.join(CFG_DIR, f"{name}.yaml"))
    cfg["run"]["max_sim_time_h"] = hours
    cfg["run"]["client_eval_every"] = 0
    return cfg


def run(cfg, seed=42, hook=None):
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = seed
    task = NumpyTask(cfg, seed)
    summary, strat = execute(cfg, task, NumpyOps(), None, verbose=False, sim_hook=hook)
    return summary, strat


def test_default_is_full_download():
    s, _ = run(cfg_for("fedbuff"))
    assert s["downlink"]["mode"] == "full" and s["downlink"]["mean_download_frac"] == 1.0
    assert abs(s["bytes_down_mb"] - s["dispatches"] * s["model_mb"]) < 1e-6


def test_lossless_sync_same_model_fewer_bytes():
    """topk_down = 1: clients train from exactly w_t, so the trajectory equals the dense-download run
    (download time is not charged in the proto configs); only the download volume changes."""
    base = cfg_for("fedbuff")
    base["compression"]["topk"] = 0.05
    base["compression"]["error_feedback"] = True
    a, sa = run(base)
    c = copy.deepcopy(base)
    c["compression"]["downlink"] = {"mode": "sync", "topk": 1.0}
    b, sb = run(c)
    np.testing.assert_array_equal(sa.w, sb.w)
    assert a["uploads"] == b["uploads"] and a["final"]["acc"] == b["final"]["acc"]
    assert b["bytes_down_mb"] < a["bytes_down_mb"]
    assert b["downlink"]["dense_downloads"] <= b["dispatches"]


def test_lossy_sync_learns_and_cuts_download():
    c = cfg_for("fedbuff", hours=2.0)
    c["compression"]["topk"] = 0.1
    c["compression"]["error_feedback"] = True
    c["compression"]["downlink"] = {"mode": "sync", "topk": 0.1}
    s, st = run(c)
    assert not s["diverged"] and np.all(np.isfinite(st.w))
    assert s["final"]["acc"] > 0.85, s["final"]["acc"]
    assert s["downlink"]["mean_download_frac"] < 0.6
    assert s["downlink"]["mean_refresh_density"] <= 0.11


def test_download_time_shortens_rounds_with_sync():
    base = cfg_for("fedbuff")
    base["compression"]["topk"] = 0.1
    base["compression"]["error_feedback"] = True
    base["system"]["include_download_time"] = True
    a, _ = run(base)
    c = copy.deepcopy(base)
    c["compression"]["downlink"] = {"mode": "sync", "topk": 0.1}
    b, _ = run(c)
    assert b["uploads"] >= a["uploads"]


def test_stamp_union_semantics():
    ops = NumpyOps()
    n = 1000
    segs = [Segment(name="a", offset=0, numel=n, shape=(n,))] if "shape" in Segment.__dataclass_fields__ else None
    if segs is None:
        segs = [Segment("a", 0, n)]
    bm = ByteModel()
    w = np.zeros(n)
    d = Downlink({"mode": "sync", "topk": 0.1}, w, segs, ops, bm, n * 4)
    assert d.download_bytes(None) == n * 4          # first download is dense
    rng = np.random.default_rng(0)
    w1 = w + rng.standard_normal(n)
    d.on_step(w1, 1)
    assert int((d.stamp == 1).sum()) == 100
    assert np.count_nonzero(d.pub) == 100
    b_fresh = d.download_bytes(1)                    # holds version 1 -> nothing to fetch
    assert b_fresh == 0
    d.on_step(w1, 2)                                 # same target: next-largest 100 coords of the gap
    assert np.count_nonzero(d.pub) == 200
    b1 = d.download_bytes(1)
    b0 = d.download_bytes(0)
    assert 0 < b1 < b0 <= n * 4                      # staler client downloads more, never above dense
    for v in range(3, 40):
        d.on_step(w1, v)
    np.testing.assert_allclose(d.pub, w1)            # the gap is fully transmitted eventually
    assert d.download_bytes(0) <= n * 4


def test_sync_rejected_for_synchronous_strategies():
    c = cfg_for("fedavg")
    c["compression"]["downlink"] = {"mode": "sync", "topk": 0.1}
    with pytest.raises(ValueError):
        run(c)


# ------------------------------------------------------------------ QAFeL baseline (QSGD both ways)
def test_scalar_quantiser_error_bound_and_bytes():
    from stalebank.sparsify import make_segments, qsgd_bytes, qsgd_per_tensor
    ops = NumpyOps()
    segs = make_segments([("a", 300), ("b", 50)])
    x = np.random.default_rng(1).standard_normal(350)
    q = qsgd_per_tensor(x, segs, 4, ops)
    for sg in segs:
        seg, qs = x[sg.offset:sg.offset + sg.numel], q[sg.offset:sg.offset + sg.numel]
        step = (seg.max() - seg.min()) / 15
        assert np.max(np.abs(qs - seg)) <= step / 2 + 1e-12
        assert len(np.unique(np.round((qs - seg.min()) / step))) <= 16
    assert np.linalg.norm(q - x) < 0.2 * np.linalg.norm(x)         # contractive on this input
    assert qsgd_bytes(segs, 4) == 150 + 8 + 25 + 8
    acc = sum(qsgd_per_tensor(x, segs, 4, ops, seed=s, stochastic=True) for s in range(400)) / 400
    np.testing.assert_allclose(acc, x, atol=0.05)                   # stochastic variant is unbiased


def test_qafel_runs_learns_and_costs():
    c = cfg_for("fedbuff", hours=2.0)
    c["compression"]["quant_bits"] = 4
    c["compression"]["downlink"] = {"mode": "qafel", "bits": 4}
    s, st = run(c)
    assert not s["diverged"] and np.all(np.isfinite(st.w))
    assert s["final"]["acc"] > 0.85, s["final"]["acc"]
    assert abs(s["upload_mb_per_client"] / s["model_mb"] - 0.125) < 0.03     # 4 of 32 bits + headers
    assert 0.125 <= s["downlink"]["mean_download_frac"] <= 1.0
    a, sa = run(c)
    np.testing.assert_array_equal(st.w, sa.w)                                 # deterministic


def test_qafel_download_gap_rule():
    from stalebank.sparsify import make_segments, qsgd_bytes
    ops = NumpyOps()
    segs = make_segments([("a", 1000)])
    d = Downlink({"mode": "qafel", "bits": 4}, np.zeros(1000), segs, ops, ByteModel(), 4000)
    w = np.random.default_rng(0).standard_normal(1000)
    for v in range(1, 12):
        d.on_step(w, v)
    q = qsgd_bytes(segs, 4)
    assert d.c_max == 8
    assert d.download_bytes(11) == 0
    assert d.download_bytes(9) == 2 * q
    assert d.download_bytes(1) == 4000 and d.download_bytes(None) == 4000
    assert np.linalg.norm(w - d.pub) < 0.2 * np.linalg.norm(w)   # hidden state tracks the server model


# ------------------------------------------------- ablation: coordinate stamps vs an update log
def test_log_variant_same_model_more_bytes():
    """send="log" bills each missed refresh separately: identical weights at equal download *budget*
    is not expected (download time differs), but with download time off the trajectory must match."""
    base = cfg_for("fedbuff")
    base["compression"].update({"topk": 0.05, "error_feedback": True,
                                "downlink": {"mode": "sync", "topk": 0.05}})
    a, sa = run(base)
    c = copy.deepcopy(base)
    c["compression"]["downlink"]["send"] = "log"
    b, sb = run(c)
    np.testing.assert_array_equal(sa.w, sb.w)                       # same model
    assert b["bytes_down_mb"] > a["bytes_down_mb"]                  # strictly more expensive
    assert b["downlink"]["send"] == "log" and a["downlink"]["send"] == "union"


def test_log_variant_cost_rule():
    from stalebank.sparsify import make_segments
    ops = NumpyOps()
    segs = make_segments([("a", 1000)])
    bm = ByteModel()
    d = Downlink({"mode": "sync", "topk": 0.1, "send": "log", "c_max": 3}, np.zeros(1000), segs, ops, bm, 4000)
    w = np.random.default_rng(0).standard_normal(1000)
    for v in range(1, 6):
        d.on_step(w, v)
    assert d.refresh_nnz == [100, 100, 100]        # only the last c_max refreshes are kept
    one = min(100 * 8, 100 * 4 + 125)
    assert d.download_bytes(5) == 0
    assert d.download_bytes(4) == one
    assert d.download_bytes(3) == 2 * one
    assert d.download_bytes(1) == 4000             # gap 4 > c_max 3 -> dense


# ------------------------------------------------- FEMNIST validation hold-out (stage-2 pilot)
def test_femnist_val_holdout_logic():
    """holdout_val on the pooled TRAIN indices: stratified, seeded, disjoint from the writers' test
    splits, and it removes the held-out samples from every writer's train split."""
    pytest.importorskip("torch")   # stalebank.data imports torch; skipped on the numpy-only prototype box
    from stalebank.data import holdout_val
    rng = np.random.default_rng(0)
    y = rng.integers(0, 62, size=4000)
    tr_idx = [np.arange(i * 200, i * 200 + 150) for i in range(20)]          # 150 train / 50 test per writer
    te_idx = [np.arange(i * 200 + 150, (i + 1) * 200) for i in range(20)]
    all_tr = np.concatenate(tr_idx)
    keep, val_rel = holdout_val(y[all_tr], 600, 42)
    val_abs = all_tr[val_rel]
    assert len(val_abs) == 600 and len(set(val_abs.tolist())) == 600
    assert not set(val_abs.tolist()) & set(np.concatenate(te_idx).tolist())   # never touches test
    drop = np.zeros(len(y), dtype=bool)
    drop[val_abs] = True
    new_tr = [a[~drop[a]] for a in tr_idx]
    assert sum(len(a) for a in new_tr) == len(all_tr) - 600
    assert all(len(a) >= 5 for a in new_tr)
    _, again = holdout_val(y[all_tr], 600, 42)
    np.testing.assert_array_equal(val_rel, again)                            # seeded
    assert not np.array_equal(val_rel, holdout_val(y[all_tr], 600, 43)[1])
