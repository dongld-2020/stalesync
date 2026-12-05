"""Weighting rules and the unit steady-state gain of the Knowledge Bank."""
import math

import numpy as np
import pytest

from stalebank.backend import NumpyOps
from stalebank.weights import (fednolowe_quality, lambda_effective, lambda_schedule, staleness_discount,
                               stalebank_mixing)


def test_staleness_forms():
    assert staleness_discount(0, "poly", 0.5) == 1.0
    assert staleness_discount(3, "poly", 0.5) == pytest.approx(0.5)
    assert staleness_discount(3, "poly", 1.0) == pytest.approx(0.25)
    assert staleness_discount(7, "none") == 1.0
    assert staleness_discount(2, "exp", b=0.5) == pytest.approx(math.exp(-1.0))
    assert staleness_discount(5, "poly", 0.0) == 1.0


def test_fednolowe_matches_spec_formula():
    L = [0.5, 1.0, 2.0, 0.25]
    lt = [x / sum(L) for x in L]
    expect = [(1 - a) / sum(1 - b for b in lt) for a in lt]
    q = fednolowe_quality(L)
    np.testing.assert_allclose(q, expect)
    assert sum(q) == pytest.approx(1.0)
    assert q[3] > q[0] > q[1] > q[2]  # lower loss -> higher quality
    assert fednolowe_quality([0.7]) == [1.0]
    assert fednolowe_quality([0.0, 0.0]) == [0.5, 0.5]


def test_mixing_sbar_in_unit_interval():
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = int(rng.integers(2, 20))
        taus = rng.integers(0, 50, size=m).tolist()
        L = rng.uniform(0.01, 5, size=m).tolist()
        for form in ("none", "poly", "exp"):
            mix = stalebank_mixing(taus, L, form, 0.5, 0.1, ["decoupled", "coupled"][int(rng.integers(2))])
            assert 0 < mix.sbar <= 1 + 1e-12
            assert sum(mix.a) == pytest.approx(1.0)
            assert min(mix.a) >= 0
            for lam in (0.0, 0.5, 0.9):
                le = lambda_effective(lam, mix.sbar)
                assert lam - 1e-12 <= le < 1.0  # stale buffers -> retention closer to 1
    # quality off + no staleness discount -> sbar == 1 -> lambda_eff == lambda_t
    for ret in ("decoupled", "coupled"):
        mix = stalebank_mixing([0, 3, 9], None, "poly", 0.0, 0.1, ret)
        assert mix.sbar == pytest.approx(1.0) and lambda_effective(0.8, mix.sbar) == pytest.approx(0.8)
    # v2 default: decoupled sbar = plain mean of s_k, independent of the quality weights
    mix = stalebank_mixing([0, 3, 8], [0.1, 1.0, 5.0], "poly", 1.0, 0.1)
    assert mix.sbar == pytest.approx((1 + 1 / 4 + 1 / 9) / 3)
    mixc = stalebank_mixing([0, 3, 8], [0.1, 1.0, 5.0], "poly", 1.0, 0.1, "coupled")
    assert mixc.sbar == pytest.approx(sum(q * s for q, s in zip(mixc.q, mixc.s)))


def test_lambda_schedule():
    assert lambda_schedule(0, 0.5, 0.9, 0.01) == pytest.approx(0.5)
    assert lambda_schedule(10_000, 0.5, 0.9, 0.01) == pytest.approx(0.9)
    vals = [lambda_schedule(t, 0.5, 0.9, 0.01) for t in range(0, 500, 10)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))


def test_kb_unit_steady_state_gain():
    """KB <- lam KB + (1 - lam) D with a constant D converges to D (gain 1, no amplification),
    for any sequence lam_eff in [0, 1) bounded away from 1, and stays in the convex hull."""
    rng = np.random.default_rng(1)
    d = rng.normal(size=50)
    kb = np.zeros(50)
    max_norm = 0.0
    for t in range(3000):
        lam = float(rng.uniform(0.0, 0.95))
        kb = lam * kb + (1 - lam) * d
        max_norm = max(max_norm, np.linalg.norm(kb))
    np.testing.assert_allclose(kb, d, atol=1e-10)
    assert max_norm <= np.linalg.norm(d) + 1e-12  # never amplified beyond the input
    # DC gain of the linear filter with constant lambda is exactly sum_i (1-lam) lam^i = 1
    for lam in (0.0, 0.5, 0.8, 0.9, 0.99):
        assert sum((1 - lam) * lam ** i for i in range(20000)) == pytest.approx(1.0, abs=1e-9)


def test_kb_convex_hull_with_varying_inputs():
    """Each coordinate of KB stays within [min, max] of the Delta_buf history (and 0)."""
    rng = np.random.default_rng(2)
    kb, hist = np.zeros(10), [np.zeros(10)]
    for _ in range(500):
        dbuf = rng.normal(size=10)
        hist.append(dbuf)
        lam = lambda_effective(float(rng.uniform(0, 0.9)), float(rng.uniform(0.05, 1.0)))
        kb = lam * kb + (1 - lam) * dbuf
        H = np.stack(hist)
        assert np.all(kb <= H.max(0) + 1e-12) and np.all(kb >= H.min(0) - 1e-12)
