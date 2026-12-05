"""analysis/theory_diagnostics.py: definitions of theory/convergence.tex checked on synthetic sequences
and on prototype runs."""
import copy
import json
import math
import os

import numpy as np
import pytest

from analysis.theory_diagnostics import diagnose_run, kappa_phi, weight_drift, window_balance
from proto.numpy_task import NumpyTask
from stalebank.backend import NumpyOps
from stalebank.config import execute, load_config

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "proto")


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9])
def test_constant_retention_unit_gain(lam):
    kappa, phi = kappa_phi([lam] * 50)
    np.testing.assert_allclose(kappa, lam / (1 - lam), atol=1e-12)
    np.testing.assert_allclose(phi, 1.0, atol=1e-12)  # unit steady-state gain: Phi_t == 1


def test_kappa_matches_definition():
    rng = np.random.default_rng(0)
    lam = rng.uniform(0.0, 0.8, size=30)
    kappa, phi = kappa_phi(lam)
    ext = np.concatenate([lam, np.full(5000, lam[-1])])  # lambda_r := lambda_{T-1} for r >= T
    for t in (0, 7, 29):
        brute = sum(np.prod(ext[t:t + j + 1]) for j in range(4000))
        assert kappa[t] == pytest.approx(brute, rel=1e-9)
        assert phi[t] == pytest.approx((1 - lam[t]) * (1 + kappa[t + 1]))


def test_window_balance_definitions():
    N, M, T = 6, 3, 40
    # round-robin with uniform weights and Phi = 1: perfectly balanced over windows of 2 flushes
    entries = [{"t": t, "k": (t * M + i) % N, "c": 1.0 / M} for t in range(T) for i in range(M)]
    phi = np.ones(T)
    assert window_balance(entries, phi, 2, N)["eps_H"] == pytest.approx(0.0, abs=1e-12)
    assert window_balance(entries, phi, 1, N)["eps_H"] == pytest.approx(1.0)  # half the clients missing
    # eps_H <= 2 always; one window over the whole run is balanced by construction of p~
    rng = np.random.default_rng(1)
    ent = [{"t": t, "k": int(rng.integers(N)), "c": float(rng.uniform())} for t in range(T) for _ in range(M)]
    ph = np.zeros(T)
    for e in ent:
        ph[e["t"]] += e["c"]
    for H in (1, 4, 10):
        assert 0.0 <= window_balance(ent, ph, H, N)["eps_H"] <= 2.0 + 1e-12
    assert window_balance(ent, ph, T, N)["eps_H"] == pytest.approx(0.0, abs=1e-12)


def test_weight_drift_definition():
    entries = [{"t": 0, "k": 0, "c": 0.2}, {"t": 3, "k": 0, "c": 0.3}, {"t": 5, "k": 0, "c": 0.3},
               {"t": 1, "k": 1, "c": 0.5}]
    wd = weight_drift(entries, T=10)
    assert wd["W_T"] == pytest.approx((0.1 + 0.0) / 10)  # last entries contribute 0 (c^{t,+} := c^t)
    assert wd["nu_max"] == pytest.approx(0.5) and wd["n_pairs"] == 2


def _run(tmp_path, name, overrides=None, seed=42, hours=1.0):
    cfg = load_config(os.path.join(CFG_DIR, f"{name}.yaml"))
    cfg["seed"] = seed
    cfg["run"]["max_sim_time_h"] = hours
    cfg["run"]["client_eval_every"] = 0
    for sec, kv in (overrides or {}).items():
        if sec == "params":
            cfg["strategy"]["params"].update(kv)
        else:
            cfg[sec].update(kv)
    out = str(tmp_path / name)
    os.makedirs(out, exist_ok=True)
    import yaml
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    summ, _ = execute(cfg, NumpyTask(cfg, seed), NumpyOps(), out, verbose=False)
    return out, summ, cfg


def test_logged_weights_are_consistent(tmp_path):
    out, summ, cfg = _run(tmp_path, "stalebank")
    from stalebank.metrics import load_jsonl
    steps = load_jsonl(os.path.join(out, "steps.jsonl"))
    for st in steps[:200]:
        s, q, a = map(np.asarray, (st["s"], st["q"], st["weights"]))
        np.testing.assert_allclose(a, s * q / (s * q).sum(), rtol=1e-12)
        np.testing.assert_allclose(s, (1.0 + np.asarray(st["taus"])) ** -0.5, rtol=1e-12)
        assert st["sbar_dec"] == pytest.approx(s.mean())
        assert st["lambda_dec"] == pytest.approx(1 - (1 - st["lambda_t"]) * s.mean())
        assert st["lambda_eff"] == pytest.approx(st["lambda_dec"])  # decoupled is the default
        assert len(set(st["clients"])) == len(st["clients"])
    d = diagnose_run(out)
    hist = summ["staleness_hist"]
    assert d["tau_max"] == max(int(k) for k in hist)
    assert d["tau_mean"] == pytest.approx(sum(int(k) * v for k, v in hist.items()) / sum(hist.values()))
    assert d["q_bound_ok"]                                  # Lemma sb:lem:weights (a)
    assert d["rho_min"] >= d["rho_min_theory"] - 1e-12      # Lemma sb:lem:weights (c)
    assert d["kappa_max"] <= d["kappa_max_theory"] + 1e-9   # Prop. sb:prop:lambda (c)
    assert d["delta_max"] <= d["delta_bound"] + 1e-12       # Lemma sb:lem:weights (d)
    assert d["tau2_s_Phi"] <= d["tau_max"] ** 2
    assert 0 <= d["eps_H10"] <= 2 and d["eps_H100"] <= d["eps_H1"]
    assert os.path.exists(os.path.join(out, "theory_diagnostics.json"))


def test_fedbuff_and_constant_retention_have_zero_weight_drift(tmp_path):
    """Prop. sb:prop:ef (c): quality off, a = 0, constant lambda^s -> c_i = Phi_t / M, W_T = 0."""
    out, _, _ = _run(tmp_path, "fedbuff")
    d = diagnose_run(out)
    assert d["W_T"] == 0.0 and d["Phi_min"] == d["Phi_max"] == 1.0 and d["kappa_max"] == 0.0
    out2, _, _ = _run(tmp_path, "stalebank", {"params": {"a": 0.0, "quality": "off", "l_init": 0.8,
                                                        "l_final": 0.8, "gamma": 0.0}})
    d2 = diagnose_run(out2)
    assert d2["W_T"] == pytest.approx(0.0, abs=1e-12)
    assert d2["Phi_min"] == pytest.approx(1.0) and d2["Phi_max"] == pytest.approx(1.0)
    assert d2["kappa_max"] == pytest.approx(0.8 / 0.2)


def test_coupled_run_uses_decoupled_lambda_for_phi(tmp_path):
    out, _, _ = _run(tmp_path, "stalebank", {"params": {"retention": "coupled"}})
    from stalebank.metrics import load_jsonl
    steps = load_jsonl(os.path.join(out, "steps.jsonl"))
    assert all(st["lambda_eff"] == pytest.approx(st["lambda_cpl"]) for st in steps)
    d = diagnose_run(out)
    assert d["retention"] == "coupled" and d["delta_max"] > 0
