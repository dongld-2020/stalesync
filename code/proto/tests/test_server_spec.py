"""server.py vs an independent re-implementation of spec v1 'Server flush', and the special cases
(a=0, quality off, K=100%): lambda=0 -> FedBuff; lambda fixed -> buffered FedAvgM (beta=lambda,
server lr 1-lambda)."""
import math

import numpy as np
import pytest

from stalebank.backend import NumpyOps
from stalebank.server import CA2FL, FADAS, SEAFL, ClientUpdate, FedAsync, FedBuff, SelfDistillCore, StaleBank
from stalebank.sparsify import ByteModel, make_segments, topk_per_tensor

OPS = NumpyOps()
SEGS = make_segments([("a", 30), ("b", 12)])
P = 42


def make_updates(rng, n, version_hi, frac=1.0, lagged=True):
    ups = []
    for i in range(n):
        d = rng.normal(size=P)
        sv = topk_per_tensor(d, SEGS, frac, OPS, ByteModel())
        ups.append(ClientUpdate(client_id=i, base_version=int(rng.integers(0, version_hi + 1)), delta=sv,
                                loss=float(rng.uniform(0.1, 3)),
                                lagged_loss=float(rng.uniform(0.1, 3)) if lagged and rng.random() < 0.8 else None,
                                num_samples=int(rng.integers(5, 50)), device_class="fast", up_bytes=sv.nbytes,
                                arrival_time=0.0))
    return ups


def spec_flush(w, kb, t, buf, a, form, quality, l_init, l_final, gamma, b=0.1, retention="decoupled"):
    """Literal transcription of spec v2 (written independently of stalebank.weights)."""
    M = len(buf)
    taus = [t - u.base_version for u in buf]
    if form == "poly":
        s = [(1 + x) ** (-a) for x in taus]
    elif form == "exp":
        s = [math.exp(-b * x) for x in taus]
    else:
        s = [1.0] * M
    if quality == "off":
        q = [1.0 / M] * M
    else:
        L = [u.loss if quality == "current" else (u.lagged_loss if u.lagged_loss is not None else u.loss) for u in buf]
        Lt = [x / sum(L) for x in L]
        q = [(1 - x) / sum(1 - y for y in Lt) for x in Lt]
    ak = [si * qi / sum(sj * qj for sj, qj in zip(s, q)) for si, qi in zip(s, q)]
    dbuf = sum(ak_ * u.delta.to_dense(OPS) for ak_, u in zip(ak, buf))
    sbar = sum(s) / M if retention == "decoupled" else sum(qi * si for qi, si in zip(q, s))
    lam_t = l_init + (l_final - l_init) * (1 - math.exp(-gamma * t))
    lam_eff = 1 - (1 - lam_t) * sbar
    kb = lam_eff * kb + (1 - lam_eff) * dbuf
    return w + kb, kb


@pytest.mark.parametrize("form,a", [("none", 0.0), ("poly", 0.5), ("poly", 1.0), ("exp", 0.0)])
@pytest.mark.parametrize("quality", ["off", "current", "lagged"])
@pytest.mark.parametrize("frac", [1.0, 0.2])
@pytest.mark.parametrize("retention", ["decoupled", "coupled"])
def test_stalebank_flush_matches_spec(form, a, quality, frac, retention):
    rng = np.random.default_rng(abs(hash((form, a, quality, frac, retention))) % 2**32)
    M = 5
    w0 = rng.normal(size=P)
    sb = StaleBank(w0, OPS, buffer_size=M, staleness_form=form, a=a, b=0.1, quality=quality,
                   l_init=0.3, l_final=0.9, gamma=0.05, retention=retention)
    w, kb = w0.copy(), np.zeros(P)
    for step in range(30):
        ups = make_updates(rng, M, sb.version, frac)
        recs = [sb.receive(u, 0.0) for u in ups]
        assert all(r is None for r in recs[:-1]) and recs[-1] is not None
        assert recs[-1].taus == [step - u.base_version for u in ups]
        w, kb = spec_flush(w, kb, step, ups, a, form, quality, 0.3, 0.9, 0.05, retention=retention)
        np.testing.assert_allclose(sb.w, w, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sb.kb, kb, rtol=1e-12, atol=1e-12)
    assert sb.version == 30


def _run_pair(strat_a, strat_b, M, steps=50, seed=3):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        for u in make_updates(rng, M, strat_a.version):
            strat_a.receive(u, 0.0)
            strat_b.receive(u, 0.0)
        assert strat_a.version == strat_b.version
    return strat_a.w, strat_b.w


def test_special_case_lambda0_equals_fedbuff():
    w0 = np.random.default_rng(0).normal(size=P)
    sb = StaleBank(w0, OPS, buffer_size=10, staleness_form="poly", a=0.0, quality="off", l_init=0.0, l_final=0.0, gamma=0.0)
    fb = FedBuff(w0, OPS, buffer_size=10, server_lr=1.0, staleness_form="none")
    wa, wb = _run_pair(sb, fb, 10)
    np.testing.assert_allclose(wa, wb, rtol=0, atol=1e-12)


@pytest.mark.parametrize("lam", [0.5, 0.8, 0.9])
def test_special_case_fixed_lambda_equals_buffered_fedavgm(lam):
    w0 = np.random.default_rng(1).normal(size=P)
    sb = StaleBank(w0, OPS, buffer_size=5, a=0.0, quality="off", l_init=lam, l_final=lam, gamma=0.0)
    fbm = FedBuff(w0, OPS, buffer_size=5, server_lr=1.0 - lam, server_momentum=lam, staleness_form="none")
    wa, wb = _run_pair(sb, fbm, 5)
    np.testing.assert_allclose(wa, wb, rtol=1e-11, atol=1e-11)


def test_fedasync_rule():
    rng = np.random.default_rng(5)
    w0 = rng.normal(size=P)
    fa = FedAsync(w0, OPS, alpha=0.6, staleness_form="poly", a=0.5)
    base = w0.copy()
    fa.version = 3
    u = make_updates(rng, 1, 0)[0]
    u.base_version = 0
    u.base_model = base
    fa.receive(u, 0.0)
    alpha_t = 0.6 * (1 + 3) ** -0.5
    np.testing.assert_allclose(fa.w, (1 - alpha_t) * w0 + alpha_t * (base + u.delta.to_dense(OPS)))


def test_selfdistillcore_sync_kb():
    rng = np.random.default_rng(6)
    w0 = rng.normal(size=P)
    sd = SelfDistillCore(w0, OPS, l_init=0.5, l_final=0.5, gamma=0.0, weighting="uniform")
    ups = make_updates(rng, 4, 0)
    sd.aggregate(ups, 0.0)
    agg = sum(u.delta.to_dense(OPS) for u in ups) / 4
    np.testing.assert_allclose(sd.w, w0 + 0.5 * agg)


def test_decoupled_vs_coupled_retention_differ_only_in_sbar():
    rng = np.random.default_rng(11)
    w0 = rng.normal(size=P)
    ups = make_updates(rng, 5, 0)
    for u, v in zip(ups, [4, 3, 1, 0, 2]):
        u.base_version = v
    s = [(1 + (4 - u.base_version)) ** -0.5 for u in ups]
    recs = {}
    for ret in ("decoupled", "coupled"):
        sb = StaleBank(w0, OPS, buffer_size=5, a=0.5, quality="current", retention=ret)
        sb.version = 4
        recs[ret] = [sb.receive(u, 0.0) for u in ups][-1]
    assert recs["decoupled"].extra["sbar"] == pytest.approx(np.mean(s))
    q = [recs["coupled"].extra["q_min"], recs["coupled"].extra["q_max"]]
    assert recs["coupled"].extra["sbar"] != pytest.approx(np.mean(s))
    assert recs["decoupled"].weights == recs["coupled"].weights  # mixing weights a_k unchanged
    assert min(q) < max(q)


def test_buffer_rule_guard():
    rng = np.random.default_rng(12)
    for cls, kw in ((StaleBank, {}), (FedBuff, {}), (FADAS, {}), (CA2FL, {"num_clients": 10})):
        st = cls(np.zeros(P), OPS, buffer_size=3, **kw)
        u1, u2 = make_updates(rng, 2, 0)
        u2.client_id = u1.client_id
        st.receive(u1, 0.0)
        with pytest.raises(RuntimeError):
            st.receive(u2, 0.0)


def _flush_all(st, groups):
    for g in groups:
        for u in g:
            st.receive(u, 0.0)


def test_ca2fl_matches_algorithm2():
    """Independent transcription of CA2FL Alg. 2 (caches over all N clients)."""
    rng = np.random.default_rng(13)
    N, M, eta = 7, 3, 0.7
    w0 = rng.normal(size=P)
    st = CA2FL(w0, OPS, num_clients=N, buffer_size=M, server_lr=eta)
    fb = FedBuff(w0, OPS, buffer_size=M, server_lr=eta)
    x, h = w0.copy(), np.zeros((N, P))
    for r in range(12):
        ids = rng.choice(N, size=M, replace=False)
        ups = make_updates(rng, M, st.version)
        for u, i in zip(ups, ids):
            u.client_id = int(i)
        if r == 0:  # first flush: all caches zero -> identical to FedBuff
            for u in ups:
                fb.receive(u, 0.0)
        hbar = h.mean(0)
        v = hbar + np.mean([u.delta.to_dense(OPS) - h[u.client_id] for u in ups], axis=0)
        x = x + eta * v
        for u in ups:
            h[u.client_id] = u.delta.to_dense(OPS)
        for u in ups:
            st.receive(u, 0.0)
        if r == 0:
            np.testing.assert_allclose(st.w, fb.w, atol=1e-12)
        np.testing.assert_allclose(st.w, x, atol=1e-10)
        np.testing.assert_allclose(st.h_mean, h.mean(0), atol=1e-10)


@pytest.mark.parametrize("tau_c", [0, 100])
def test_fadas_matches_amsgrad_with_delay_adaptive_lr(tau_c):
    rng = np.random.default_rng(14)
    M = 4
    w0 = rng.normal(size=P)
    st = FADAS(w0, OPS, buffer_size=M, server_lr=0.5, beta1=0.9, beta2=0.99, eps=1e-8, tau_c=tau_c)
    x, m, v, vh = w0.copy(), np.zeros(P), np.zeros(P), np.zeros(P)
    for r in range(10):
        ups = make_updates(rng, M, st.version)
        taus = [st.version - u.base_version for u in ups]
        d = np.mean([u.delta.to_dense(OPS) for u in ups], axis=0)
        m = 0.9 * m + 0.1 * d
        v = 0.99 * v + 0.01 * d * d
        vh = np.maximum(vh, v)
        tm = max(taus)
        lr = 0.5 if tm <= tau_c else min(0.5, 1.0 / tm)
        x = x + lr * m / (np.sqrt(vh) + 1e-8)
        for u in ups:
            st.receive(u, 0.0)
        np.testing.assert_allclose(st.w, x, rtol=1e-10, atol=1e-10)


def test_seafl_weights_and_blend():
    rng = np.random.default_rng(15)
    M = 4
    w0 = rng.normal(size=P)
    st = SEAFL(w0, OPS, buffer_size=M, alpha=3.0, beta=10.0, mu=1.0, theta=0.8)
    st.version = 6
    ups = make_updates(rng, M, 6)
    bases = [rng.normal(size=P) for _ in ups]
    for u, b in zip(ups, bases):
        u.base_model = b
    g = w0.copy()
    raw = []
    ntot = sum(u.num_samples for u in ups)
    for u in ups:
        d = u.delta.to_dense(OPS)
        gam = 3.0 * 10.0 / ((6 - u.base_version) + 10.0)
        cs = d @ g / (np.linalg.norm(d) * np.linalg.norm(g))
        raw.append(u.num_samples / ntot * (gam + (cs + 1) / 2))
    p = np.array(raw) / sum(raw)
    wnew = sum(pk * (b + u.delta.to_dense(OPS)) for pk, b, u in zip(p, bases, ups))
    for u in ups:
        st.receive(u, 0.0)
    np.testing.assert_allclose(st.w, 0.2 * g + 0.8 * wnew, atol=1e-12)
