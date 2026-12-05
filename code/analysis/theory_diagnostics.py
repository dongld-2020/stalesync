#!/usr/bin/env python
"""Empirical counterparts of the quantities in theory/convergence.tex (StaleBank analysis), computed from
run logs (steps.jsonl, clients_meta.csv, config.yaml). Expectations in the paper are replaced by the
realised values of one run; report mean ± std over seeds.

Per flush t (buffer B_t, entries i with client k_i, staleness tau_i):
  s_i, q_i, a_i                    logged by the server (eq. sb:eq:weights)
  lambda_t = 1 - (1 - lambda^s_t) sbar_t,  sbar_t = mean_i s_i       DECOUPLED retention (eq. sb:eq:kb);
                                   used for kappa/Phi even in coupled runs (Prop. sb:prop:coupled)
  rho_t = 1 - lambda_t
  kappa_t = sum_{j>=0} prod_{r=t}^{t+j} lambda_r  (lambda_r := lambda_{T-1}, r >= T)
          = lambda_t (1 + kappa_{t+1}),  kappa_T = lambda_{T-1} / (1 - lambda_{T-1})   (eq. sb:eq:phi)
  Phi_t = rho_t (1 + kappa_{t+1}) ;  c_i^t = Phi_t a_i^t

Reported (keys of the output dict / CSV columns):
  T, M, tau_mean, tau_max, tau2_s_Phi (= bar tau_T^2), tau2_s_unweighted, s_min_theory=(1+tau_max)^-a
  rho_min/rho_max (realised), rho_min_theory = (1 - lambda^s_max) s_min
  kappa_max (realised), kappa_max_theory = (1 - rho_min)/rho_min, Phi_min/Phi_max/Phi_bar
  R = max_t max_i L_i / min_i L_i (lagged losses), theta_q = (M-1+R)/(M-1), q bound check (Lemma sb:lem:weights a)
  eps_H[H] = max_j sum_k |P_k^j - p~_k Phi^j| / Phi^j for H in --windows (Assumption sb:ass:window), with
           p~_k = sum_j P_k^j / sum_j Phi^j (realised long-run share); delta_p = ||p~ - p||_1, p_k = n_k / n
  W_T = (1/T) sum_t sum_i |c_i^{t,+} - c_i^t|   (weight drift; realised |.| in place of E[(.)^2]^{1/2})
  nu_max, nu_p95, nu_median = relative weight stability |c^{t,+} - c^t| / c^t over entries with a successor
  ef_condition: theta_q * nu < K sqrt(1-K) / sqrt(2)   (Prop. sb:prop:ef (b), sufficient form), with nu_max and nu_p95
  delta_max = max_t |lambda^c_t - lambda_t| and its bound bar delta (Lemma sb:lem:weights d)
For non-StaleBank buffered methods (FedBuff, ...) only staleness statistics and eps_H with Phi_t = 1,
c_i^t = a_i^t (the logged weights) are reported.

python analysis/theory_diagnostics.py --runs runs --out results/theory_diagnostics.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stalebank.metrics import iter_runs, load_jsonl  # noqa: E402

DEFAULT_WINDOWS = (1, 5, 10, 20, 50, 100)


# ------------------------------------------------------------------------------- core quantities
def kappa_phi(lambdas: Sequence[float]) -> tuple:
    """kappa_t (t = 0..T) and Phi_t (t = 0..T-1) from the decoupled retention sequence."""
    lam = np.asarray(lambdas, dtype=float)
    T = len(lam)
    kappa = np.zeros(T + 1)
    last = lam[-1] if T else 0.0
    kappa[T] = last / (1.0 - last) if last < 1.0 else math.inf
    for t in range(T - 1, -1, -1):
        kappa[t] = lam[t] * (1.0 + kappa[t + 1])
    phi = (1.0 - lam) * (1.0 + kappa[1:])
    return kappa, phi


def window_balance(entries: List[dict], phi: np.ndarray, H: int, N: int,
                   p_tilde: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """eps_H of Assumption sb:ass:window. entries: {t, k, c}. Uses the first floor(T/H)*H flushes."""
    T = len(phi)
    J = T // H
    if J == 0:
        return {"eps_H": math.nan, "windows": 0}
    P = np.zeros((J, N))
    for e in entries:
        j = e["t"] // H
        if j < J:
            P[j, e["k"]] += e["c"]
    Phi_j = phi[: J * H].reshape(J, H).sum(1)
    if p_tilde is None:
        p_tilde = P.sum(0) / Phi_j.sum()
    dev = np.abs(P - p_tilde[None, :] * Phi_j[:, None]).sum(1) / Phi_j
    return {"eps_H": float(dev.max()), "eps_H_mean": float(dev.mean()), "windows": J, "p_tilde": p_tilde}


def weight_drift(entries: List[dict], T: int) -> Dict[str, Any]:
    """W_T and relative stability nu from the per-client sequence of coefficients c (time-ordered)."""
    by_client: Dict[int, List[dict]] = defaultdict(list)
    for e in entries:
        by_client[e["k"]].append(e)
    tot = 0.0
    rel: List[float] = []
    for seq in by_client.values():
        seq.sort(key=lambda e: e["t"])
        for cur, nxt in zip(seq, seq[1:]):
            d = abs(nxt["c"] - cur["c"])
            tot += d
            if cur["c"] > 0:
                rel.append(d / cur["c"])
        # last entry of each client: c^{t,+} := c^t -> contributes 0
    r = np.asarray(rel) if rel else np.asarray([math.nan])
    return {"W_T": tot / max(T, 1), "nu_max": float(np.nanmax(r)), "nu_p95": float(np.nanpercentile(r, 95)),
            "nu_median": float(np.nanmedian(r)), "n_pairs": len(rel)}


def diagnose(steps: List[dict], n_samples: Sequence[int], cfg: Dict[str, Any],
             windows: Sequence[int] = DEFAULT_WINDOWS) -> Dict[str, Any]:
    strat = cfg["strategy"]["name"]
    params = cfg["strategy"].get("params") or {}
    steps = [s for s in steps if "clients" in s and s.get("n", 0) > 0]
    if not steps:
        raise ValueError("no per-flush client lists in steps.jsonl (run with run.log_steps: true)")
    T = len(steps)
    N = len(n_samples)
    M = max(len(s["clients"]) for s in steps)
    is_sb = strat == "stalebank" and "s" in steps[0]
    taus = np.concatenate([np.asarray(s["taus"], float) for s in steps])
    out: Dict[str, Any] = {"strategy": strat, "T": T, "M": M, "N": N,
                           "tau_mean": float(taus.mean()), "tau_max": float(taus.max())}
    if is_sb:
        lam = np.array([s["lambda_dec"] for s in steps])
        lam_s = np.array([s["lambda_t"] for s in steps])
    else:
        lam = np.zeros(T)
        lam_s = np.zeros(T)
    kappa, phi = kappa_phi(lam)
    rho = 1.0 - lam
    out.update({"rho_min": float(rho.min()), "rho_max": float(rho.max()),
                "kappa_max": float(kappa[:T].max()), "Phi_min": float(phi.min()), "Phi_max": float(phi.max()),
                "Phi_bar": float(phi.mean())})
    # staleness: bar tau_T^2 (Phi-weighted mean of s-weighted squared buffer staleness)
    tau2_s = []
    for st in steps:
        tt = np.asarray(st["taus"], float)
        ss = np.asarray(st["s"], float) if is_sb else np.ones_like(tt)
        tau2_s.append(float((ss * tt ** 2).sum() / ss.sum()))
    tau2_s = np.asarray(tau2_s)
    out["tau2_s_Phi"] = float((phi * tau2_s).sum() / phi.sum())
    out["tau2_s_unweighted"] = float(tau2_s.mean())
    entries = []
    for t, st in enumerate(steps):
        for k, a in zip(st["clients"], st["weights"]):
            entries.append({"t": t, "k": int(k), "c": float(phi[t] * a), "a": float(a)})
    # window balance + objective inconsistency
    p = np.asarray(n_samples, float) / float(np.sum(n_samples))
    full = window_balance(entries, phi, T, N)  # one window = whole run -> realised long-run share
    p_tilde = full["p_tilde"]
    out["delta_p"] = float(np.abs(p_tilde - p).sum())
    for H in windows:
        wb = window_balance(entries, phi, int(H), N, p_tilde)
        out[f"eps_H{H}"] = wb["eps_H"]
        out[f"eps_H{H}_mean"] = wb.get("eps_H_mean", math.nan)
    out.update(weight_drift(entries, T))
    if is_sb:
        a_exp = float(params.get("a", 0.5)) if params.get("staleness_form", "poly") == "poly" else math.nan
        s_min_th = (1.0 + out["tau_max"]) ** (-a_exp) if math.isfinite(a_exp) else float(min(min(s["s"]) for s in steps))
        out["s_min_theory"] = s_min_th
        out["rho_min_theory"] = (1.0 - float(lam_s.max())) * s_min_th
        out["kappa_max_theory"] = (1.0 - out["rho_min_theory"]) / out["rho_min_theory"]
        Ls = [s["L"] for s in steps if s.get("L")]
        if Ls:
            R = max(max(L) / min(L) for L in Ls if min(L) > 0)
            q_all = np.concatenate([np.asarray(s["q"], float) for s in steps])
            out.update({"R": float(R), "theta_q": (M - 1 + R) / (M - 1),
                        "q_min": float(q_all.min()), "q_max": float(q_all.max()),
                        "q_bound_ok": bool(q_all.min() >= 1.0 / (M - 1 + R) - 1e-12
                                           and q_all.max() <= 1.0 / (M - 1) + 1e-12)})
        else:
            R = 1.0
            out.update({"R": 1.0, "theta_q": 1.0})
        delta = np.array([s["lambda_cpl"] - s["lambda_dec"] for s in steps])
        out["delta_max"] = float(np.abs(delta).max())
        out["delta_bound"] = (1.0 - float(lam_s.min())) * (1.0 - s_min_th) * (R - 1.0) / (2.0 * (M - 1))
        out["retention"] = steps[0].get("retention", "decoupled")
    K = float(cfg["compression"]["topk"])
    thr = K * math.sqrt(max(1.0 - K, 0.0)) / math.sqrt(2.0)
    th = out.get("theta_q", 1.0)
    out.update({"K": K, "error_feedback": bool(cfg["compression"].get("error_feedback", False)),
                "ef_threshold": thr, "ef_condition_numax": bool(th * out["nu_max"] < thr),
                "ef_condition_nup95": bool(th * out["nu_p95"] < thr)})
    return out


# ------------------------------------------------------------------------------------- run level
def diagnose_run(d: str, windows: Sequence[int] = DEFAULT_WINDOWS, write: bool = True) -> Dict[str, Any]:
    with open(os.path.join(d, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    steps = load_jsonl(os.path.join(d, "steps.jsonl"))
    with open(os.path.join(d, "clients_meta.csv")) as f:
        n = [int(r["num_samples"]) for r in csv.DictReader(f)]
    out = diagnose(steps, n, cfg, windows)
    out.update({"group": cfg["experiment"].get("group"), "experiment": cfg["experiment"]["name"],
                "seed": cfg["seed"], "dir": d})
    if write:
        with open(os.path.join(d, "theory_diagnostics.json"), "w") as f:
            json.dump({k: v for k, v in out.items() if not isinstance(v, np.ndarray)}, f, indent=1)
    return out


def main(argv: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/theory_diagnostics.csv")
    ap.add_argument("--windows", type=int, nargs="+", default=list(DEFAULT_WINDOWS))
    args = ap.parse_args(argv)
    rows = []
    for d in iter_runs(args.runs):
        try:
            with open(os.path.join(d, "config.yaml")) as f:
                cfg = yaml.safe_load(f)
            if cfg["strategy"]["name"] not in ("stalebank", "fedbuff", "fedbuff_m", "ca2fl", "fadas", "seafl"):
                continue
            rows.append(diagnose_run(d, args.windows))
        except (ValueError, FileNotFoundError) as e:
            print(f"[skip] {d}: {e}")
    if not rows:
        print("no buffered runs with step logs found")
        return rows
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{len(rows)} runs -> {args.out}")
    return rows


if __name__ == "__main__":
    main()
