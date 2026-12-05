"""Server strategies (backend-agnostic: operate on flat numpy or torch vectors).

Async (event-driven, ``receive`` one upload at a time). All buffered methods obey the spec-v2 buffer
rule (at most one update per client per buffer):
  * ``StaleBank``  -- spec v2 "Server flush" steps 1-7, all switches
  * ``FedBuff``    -- Nguyen et al. 2022: buffer of M, w += eta_g * (1/M) sum s(tau) Delta,
                       optional server momentum (=> FedBuff-M / "buffered FedAvgM")
  * ``CA2FL``      -- Wang et al. ICLR 2024: cached update calibration (O(N d) cache)
  * ``FADAS``      -- Wang et al. ICML 2024: buffered AMSGrad server + delay-adaptive lr
  * ``SEAFL``      -- Islam et al. IPDPS 2025: staleness + cosine importance weights, fixed blend theta
  * ``FedAsync``   -- Xie et al. 2019: w <- (1 - alpha_t) w + alpha_t w_k, alpha_t = alpha (1+tau)^-a
Sync (``aggregate`` a list of round updates):
  * ``FedAvg`` (also used for FedProx: proximal term lives in the client), ``FedAvgM``,
    ``SelfDistillCore`` (sync KB with lambda_t schedule, sparse uploads)

Sign convention: Delta_k = w_k - w^{v_k} (already a descent direction), so the server *adds*.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .backend import Array, ArrayOps
from .sparsify import SparseVector
from .weights import (QUALITY_MODES, RETENTION_MODES, STALENESS_FORMS, lambda_effective, lambda_schedule,
                      staleness_discount, stalebank_mixing)


@dataclass
class ClientUpdate:
    client_id: int
    base_version: int
    delta: SparseVector
    loss: float
    lagged_loss: Optional[float]
    num_samples: int
    device_class: str
    up_bytes: int
    arrival_time: float
    base_model: Optional[Array] = None  # only kept for strategies with requires_base_model


@dataclass
class StepRecord:
    """One server step (flush / async apply / sync round). ``version`` is the version *after* it."""

    version: int
    time: float
    client_ids: List[int]
    device_classes: List[str]
    taus: List[int]
    weights: List[float]
    extra: Dict[str, float] = field(default_factory=dict)
    # filled only when strategy.capture is True (alignment diagnostics); never serialized
    w_before: Optional[Array] = None
    delta_buf: Optional[Array] = None


class Strategy:
    mode = "async"
    requires_base_model = False

    def __init__(self, w0: Array, ops: ArrayOps) -> None:
        self.ops = ops
        self.w = ops.copy(w0)
        self.version = 0
        self.capture = False  # set by the simulator before a step whose diagnostics are wanted

    # --- async API ---
    def receive(self, upd: ClientUpdate, now: float) -> Optional[StepRecord]:
        raise NotImplementedError

    # --- sync API ---
    def aggregate(self, updates: List[ClientUpdate], now: float) -> Optional[StepRecord]:
        raise NotImplementedError

    def pending(self) -> int:
        return 0

    def buffered_clients(self) -> set:
        """Clients whose update sits in the current buffer (spec v2 buffer rule); empty if unbuffered."""
        return set()

    def _record(self, ups: List[ClientUpdate], taus: List[int], weights: List[float], now: float,
                extra: Dict[str, float], w_before: Optional[Array], delta_buf: Optional[Array]) -> StepRecord:
        return StepRecord(version=self.version, time=now, client_ids=[u.client_id for u in ups],
                          device_classes=[u.device_class for u in ups], taus=taus, weights=weights,
                          extra=extra, w_before=w_before if self.capture else None,
                          delta_buf=delta_buf if self.capture else None)


# ----------------------------------------------------------------------------------------------
# Async strategies
# ----------------------------------------------------------------------------------------------
class _Buffered(Strategy):
    """Common buffer logic (spec v2 buffer rule): each client contributes at most ONE update per
    buffer. The simulator enforces it by not dispatching clients in ``buffered_clients()``; the
    strategy re-checks it and raises if it is ever violated."""

    def __init__(self, w0: Array, ops: ArrayOps, buffer_size: int = 10) -> None:
        super().__init__(w0, ops)
        if int(buffer_size) < 1:
            raise ValueError("buffer_size >= 1")
        self.M = int(buffer_size)
        self.buffer: List[ClientUpdate] = []
        self._in_buf: set = set()

    def pending(self) -> int:
        return len(self.buffer)

    def buffered_clients(self) -> set:
        return self._in_buf

    def _on_receive(self, upd: ClientUpdate) -> None:
        """Hook (e.g. SEAFL materialises w_k = w^{v_k} + Delta_k and drops the base model)."""

    def receive(self, upd: ClientUpdate, now: float) -> Optional[StepRecord]:
        if upd.client_id in self._in_buf:
            raise RuntimeError(f"buffer rule violated: client {upd.client_id} already in the current buffer")
        self._on_receive(upd)
        self.buffer.append(upd)
        self._in_buf.add(upd.client_id)
        if len(self.buffer) < self.M:
            return None
        buf, self.buffer, self._in_buf = self.buffer, [], set()
        return self._flush(buf, now)

    def _flush(self, buf: List[ClientUpdate], now: float) -> StepRecord:
        raise NotImplementedError


class StaleBank(_Buffered):
    """Spec v2 StaleBank. Switches:

    buffer_size M; staleness_form in {none, poly, exp} with a (poly) / b (exp);
    quality in {off, current, lagged}; retention in {decoupled (v2 default), coupled};
    lambda schedule (l_init, l_final, gamma) -- a fixed lambda is l_init == l_final;
    top-K and EF are client-side (``Sparsifier``).
    """

    def __init__(self, w0: Array, ops: ArrayOps, buffer_size: int = 10, staleness_form: str = "poly",
                 a: float = 0.5, b: float = 0.1, quality: str = "lagged", l_init: float = 0.5,
                 l_final: float = 0.9, gamma: float = 0.01, retention: str = "decoupled") -> None:
        super().__init__(w0, ops, buffer_size)
        if quality is False or quality is None:  # YAML 1.1 parses a bare `off` as False
            quality = "off"
        if staleness_form not in STALENESS_FORMS:
            raise ValueError(staleness_form)
        if quality not in QUALITY_MODES:
            raise ValueError(quality)
        if retention not in RETENTION_MODES:
            raise ValueError(retention)
        self.form, self.a, self.b, self.quality, self.retention = staleness_form, a, b, quality, retention
        self.l_init, self.l_final, self.gamma = l_init, l_final, gamma
        self.kb = ops.zeros(int(self.w.shape[0]))

    def _quality_signal(self, u: ClientUpdate) -> float:
        if self.quality == "current":
            return u.loss
        # lagged: previous successful participation's loss; first participation -> current loss (README D-Q2)
        return u.lagged_loss if u.lagged_loss is not None else u.loss

    def _flush(self, buf: List[ClientUpdate], now: float) -> StepRecord:
        t = self.version
        taus = [t - u.base_version for u in buf]
        losses = None if self.quality == "off" else [self._quality_signal(u) for u in buf]
        mix = stalebank_mixing(taus, losses, self.form, self.a, self.b, self.retention)
        delta_buf = self.ops.zeros(int(self.w.shape[0]))
        for u, ak in zip(buf, mix.a):
            u.delta.add_to(delta_buf, ak)
        lam_t = lambda_schedule(t, self.l_init, self.l_final, self.gamma)
        lam_eff = lambda_effective(lam_t, mix.sbar)
        w_before = self.ops.copy(self.w) if self.capture else None
        self.kb = lam_eff * self.kb + (1.0 - lam_eff) * delta_buf
        self.w = self.w + self.kb
        self.version = t + 1
        sbar_dec = sum(mix.s) / len(mix.s)
        sbar_cpl = sum(qk * sk for qk, sk in zip(mix.q, mix.s))
        extra = {"sbar": mix.sbar, "lambda_t": lam_t, "lambda_eff": lam_eff,
                 "kb_norm": self.ops.norm(self.kb),
                 "q_min": min(mix.q), "q_max": max(mix.q), "s_min": min(mix.s), "s_mean": sbar_dec,
                 # raw per-flush quantities for analysis/theory_diagnostics.py (theory/convergence.tex):
                 # s_i, q_i, quality signal L_i (lagged loss actually used; null if quality off), both
                 # retentions; lambda_dec = 1 - (1 - lambda^s_t) * sbar_dec defines kappa_t / Phi_t
                 "s": list(mix.s), "q": list(mix.q), "L": losses,
                 "loss_current": [u.loss for u in buf], "retention": self.retention,
                 "sbar_dec": sbar_dec, "sbar_cpl": sbar_cpl,
                 "lambda_dec": lambda_effective(lam_t, sbar_dec), "lambda_cpl": lambda_effective(lam_t, sbar_cpl)}
        return self._record(buf, taus, mix.a, now, extra, w_before, delta_buf)


class FedBuff(_Buffered):
    """FedBuff (Nguyen et al. 2022): w += eta_g * m, m = beta m + (1/M) sum_k s(tau_k) Delta_k.
    beta = 0: plain FedBuff; beta > 0: FedBuff-M (buffered FedAvgM, Hsu et al. heavy-ball form)."""

    def __init__(self, w0: Array, ops: ArrayOps, buffer_size: int = 10, server_lr: float = 1.0,
                 server_momentum: float = 0.0, staleness_form: str = "none", a: float = 0.5,
                 b: float = 0.1) -> None:
        super().__init__(w0, ops, buffer_size)
        self.lr, self.beta = server_lr, server_momentum
        self.form, self.a, self.b = staleness_form, a, b
        self.m = ops.zeros(int(self.w.shape[0])) if server_momentum > 0 else None

    def _flush(self, buf: List[ClientUpdate], now: float) -> StepRecord:
        t = self.version
        taus = [t - u.base_version for u in buf]
        s = [staleness_discount(x, self.form, self.a, self.b) for x in taus]
        weights = [sk / len(buf) for sk in s]
        agg = self.ops.zeros(int(self.w.shape[0]))
        for u, wk in zip(buf, weights):
            u.delta.add_to(agg, wk)
        w_before = self.ops.copy(self.w) if self.capture else None
        if self.m is not None:
            self.m = self.beta * self.m + agg
            self.w = self.w + self.lr * self.m
        else:
            self.w = self.w + self.lr * agg
        self.version = t + 1
        return self._record(buf, taus, weights, now, {}, w_before, agg)


class CA2FL(_Buffered):
    """CA2FL (Wang et al., ICLR 2024, Alg. 2 "cached update calibration").

    Server keeps the latest update h_i of every client (h_i = 0 initially) and h = (1/N) sum_i h_i
    over ALL N clients. At a flush with buffer S:
        v_t = h_t + (1/|S|) sum_{i in S} (Delta_i - h_i^t) ;  x_{t+1} = x_t + eta v_t
        h_i^{t+1} = Delta_i (i in S), unchanged otherwise ;  h_{t+1} = (1/N) sum_i h_i^{t+1}
    No staleness weights. Caches live on the host (``ops.to_host``): O(N d) server memory;
    h is kept on device and updated incrementally (h += (Delta_i - h_i)/N).
    """

    needs_num_clients = True

    def __init__(self, w0: Array, ops: ArrayOps, num_clients: int, buffer_size: int = 10,
                 server_lr: float = 1.0) -> None:
        super().__init__(w0, ops, buffer_size)
        self.N = int(num_clients)
        self.lr = server_lr
        self.h_mean = ops.zeros(int(self.w.shape[0]))
        self.cache: Dict[int, Array] = {}  # missing key == zero cache

    def _flush(self, buf: List[ClientUpdate], now: float) -> StepRecord:
        t = self.version
        taus = [t - u.base_version for u in buf]
        d = int(self.w.shape[0])
        corr = self.ops.zeros(d)
        new: List[tuple] = []
        for u in buf:
            dk = self.ops.copy(u.delta.to_dense(self.ops))
            hk = self.ops.to_device(self.cache[u.client_id]) if u.client_id in self.cache else None
            diff = dk - hk if hk is not None else self.ops.copy(dk)
            corr = corr + diff
            new.append((u.client_id, dk, diff))
        v = self.h_mean + corr * (1.0 / len(buf))
        w_before = self.ops.copy(self.w) if self.capture else None
        self.w = self.w + self.lr * v
        for cid, dk, diff in new:  # cache refresh after the update (h_{t+1})
            self.h_mean = self.h_mean + diff * (1.0 / self.N)
            self.cache[cid] = self.ops.to_host(dk)
        self.version = t + 1
        return self._record(buf, taus, [1.0 / len(buf)] * len(buf), now,
                            {"cache_clients": len(self.cache), "h_norm": self.ops.norm(self.h_mean)}, w_before, v)


class FADAS(_Buffered):
    """FADAS (Wang et al., ICML 2024, Alg. 1 + Eq. 4): buffered AMSGrad server, delay-adaptive lr.

        Delta_t = (1/M) sum_{i in buffer} Delta_i
        m_t = b1 m + (1-b1) Delta_t ; v_t = b2 v + (1-b2) Delta_t^2 ; vhat_t = max(vhat, v_t)
        eta_t = eta if tau_max <= tau_c else min(eta, 1/tau_max)   (delay_adaptive=True)
        x_{t+1} = x_t + eta_t m_t / (sqrt(vhat_t) + eps)
    No bias correction (AMSGrad / FedAMS form). beta1, beta2, eps are NOT given in the paper:
    assumed 0.9 / 0.99 / 1e-8 (FedAMS defaults; README D-F1).
    """

    def __init__(self, w0: Array, ops: ArrayOps, buffer_size: int = 10, server_lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.99, eps: float = 1e-8, tau_c: int = 1,
                 delay_adaptive: bool = True) -> None:
        super().__init__(w0, ops, buffer_size)
        self.lr, self.b1, self.b2, self.eps = server_lr, beta1, beta2, eps
        self.tau_c, self.delay_adaptive = int(tau_c), bool(delay_adaptive)
        n = int(self.w.shape[0])
        self.m, self.v, self.vhat = ops.zeros(n), ops.zeros(n), ops.zeros(n)

    def _flush(self, buf: List[ClientUpdate], now: float) -> StepRecord:
        t = self.version
        taus = [t - u.base_version for u in buf]
        agg = self.ops.zeros(int(self.w.shape[0]))
        for u in buf:
            u.delta.add_to(agg, 1.0 / len(buf))
        tau_max = max(taus)
        lr_t = self.lr
        if self.delay_adaptive and tau_max > self.tau_c:
            lr_t = min(self.lr, 1.0 / tau_max)
        self.m = self.b1 * self.m + (1.0 - self.b1) * agg
        self.v = self.b2 * self.v + (1.0 - self.b2) * (agg * agg)
        self.vhat = self.ops.maximum(self.vhat, self.v)
        w_before = self.ops.copy(self.w) if self.capture else None
        self.w = self.w + lr_t * self.m / (self.ops.sqrt(self.vhat) + self.eps)
        self.version = t + 1
        return self._record(buf, taus, [1.0 / len(buf)] * len(buf), now,
                            {"lr_t": lr_t, "tau_max": tau_max}, w_before, agg)


class SEAFL(_Buffered):
    """SEAFL (Islam et al., IPDPS 2025), base variant (no selective/partial training).

        gamma_k = alpha * beta / (tau_k + beta)                         (Eq. 4)
        s_k     = mu * (cos(Delta_k, w_t^g) + 1) / 2                     (Eq. 5, w_t^g = current global)
        p_k     ∝ (|D_k| / |D|) (gamma_k + s_k), normalised to sum 1      (Eq. 6, D = buffer samples)
        w_new   = sum_k p_k w_k ,  w_k = w^{v_k} + Delta_k (uploaded local model)
        w      <- (1 - theta) w + theta w_new                             (Eq. 8)
    Defaults alpha=3, mu=1, theta=0.8, beta=10 (paper). The paper's synchronous wait for devices whose
    staleness exceeds beta is NOT simulated (README D-S2); beta only enters gamma.
    ``importance_ref``: "global_model" (Eq. 5 literally) or "global_update" (last global step).
    """

    requires_base_model = True

    def __init__(self, w0: Array, ops: ArrayOps, buffer_size: int = 10, alpha: float = 3.0, beta: float = 10.0,
                 mu: float = 1.0, theta: float = 0.8, importance_ref: str = "global_model") -> None:
        super().__init__(w0, ops, buffer_size)
        self.alpha, self.beta, self.mu, self.theta = alpha, beta, mu, theta
        if importance_ref not in ("global_model", "global_update"):
            raise ValueError(importance_ref)
        self.importance_ref = importance_ref
        self.last_step = ops.zeros(int(self.w.shape[0]))
        self._wk: Dict[int, Array] = {}

    def _on_receive(self, upd: ClientUpdate) -> None:
        if upd.base_model is None:
            raise ValueError("SEAFL needs the base model w^{v_k}")
        self._wk[upd.client_id] = upd.delta.add_to(self.ops.copy(upd.base_model), 1.0)
        upd.base_model = None

    def _flush(self, buf: List[ClientUpdate], now: float) -> StepRecord:
        from .backend import cosine
        t = self.version
        taus = [t - u.base_version for u in buf]
        ref = self.w if self.importance_ref == "global_model" else self.last_step
        n_tot = float(sum(u.num_samples for u in buf))
        raw = []
        for u, tau in zip(buf, taus):
            gamma = self.alpha * self.beta / (tau + self.beta)
            c = cosine(self.ops, u.delta.to_dense(self.ops), ref)
            c = 0.0 if c != c else c  # nan (zero vector) -> neutral
            s_k = self.mu * (c + 1.0) / 2.0
            raw.append((u.num_samples / n_tot) * (gamma + s_k))
        z = sum(raw)
        p = [r / z for r in raw]
        w_new = self.ops.zeros(int(self.w.shape[0]))
        for u, pk in zip(buf, p):
            w_new = w_new + pk * self._wk.pop(u.client_id)
        w_before = self.ops.copy(self.w)
        self.w = (1.0 - self.theta) * self.w + self.theta * w_new
        self.last_step = self.w - w_before
        self.version = t + 1
        return self._record(buf, taus, p, now, {}, w_before if self.capture else None, None)


class FedAsync(Strategy):
    """FedAsync (Xie et al. 2019) with polynomial staleness: alpha_t = alpha * (1+tau)^-a.
    w <- (1 - alpha_t) w + alpha_t (w^{v_k} + Delta_k)."""

    requires_base_model = True

    def __init__(self, w0: Array, ops: ArrayOps, alpha: float = 0.6, staleness_form: str = "poly",
                 a: float = 0.5, b: float = 0.1) -> None:
        super().__init__(w0, ops)
        self.alpha, self.form, self.a, self.b = alpha, staleness_form, a, b

    def receive(self, upd: ClientUpdate, now: float) -> Optional[StepRecord]:
        if upd.base_model is None:
            raise ValueError("FedAsync needs the base model w^{v_k}")
        t = self.version
        tau = t - upd.base_version
        alpha_t = self.alpha * staleness_discount(tau, self.form, self.a, self.b)
        w_k = upd.delta.add_to(self.ops.copy(upd.base_model), 1.0)
        w_before = self.ops.copy(self.w) if self.capture else None
        self.w = (1.0 - alpha_t) * self.w + alpha_t * w_k
        self.version = t + 1
        upd.base_model = None
        return self._record([upd], [tau], [alpha_t], now, {"alpha_t": alpha_t}, w_before, None)


# ----------------------------------------------------------------------------------------------
# Sync strategies
# ----------------------------------------------------------------------------------------------
class _SyncBase(Strategy):
    mode = "sync"

    def __init__(self, w0: Array, ops: ArrayOps, weighting: str = "samples") -> None:
        super().__init__(w0, ops)
        if weighting not in ("samples", "uniform"):
            raise ValueError(weighting)
        self.weighting = weighting

    def _avg(self, updates: List[ClientUpdate]):
        if self.weighting == "samples":
            tot = float(sum(u.num_samples for u in updates))
            weights = [u.num_samples / tot for u in updates]
        else:
            weights = [1.0 / len(updates)] * len(updates)
        agg = self.ops.zeros(int(self.w.shape[0]))
        for u, wk in zip(updates, weights):
            u.delta.add_to(agg, wk)
        return agg, weights

    def aggregate(self, updates: List[ClientUpdate], now: float) -> Optional[StepRecord]:
        if not updates:
            return None
        t = self.version
        agg, weights = self._avg(updates)
        w_before = self.ops.copy(self.w) if self.capture else None
        extra = self._apply(agg, t)
        self.version = t + 1
        return self._record(updates, [t - u.base_version for u in updates], weights, now, extra, w_before, agg)

    def _apply(self, agg: Array, t: int) -> Dict[str, float]:
        raise NotImplementedError


class FedAvg(_SyncBase):
    """FedAvg / FedProx server: w += eta * sum_k (n_k / n) Delta_k."""

    def __init__(self, w0: Array, ops: ArrayOps, server_lr: float = 1.0, weighting: str = "samples") -> None:
        super().__init__(w0, ops, weighting)
        self.lr = server_lr

    def _apply(self, agg: Array, t: int) -> Dict[str, float]:
        self.w = self.w + self.lr * agg
        return {}


class FedAvgM(_SyncBase):
    """FedAvgM (Hsu et al. 2019): m = beta m + Delta_agg ; w += eta m."""

    def __init__(self, w0: Array, ops: ArrayOps, server_lr: float = 1.0, server_momentum: float = 0.9,
                 weighting: str = "samples") -> None:
        super().__init__(w0, ops, weighting)
        self.lr, self.beta = server_lr, server_momentum
        self.m = ops.zeros(int(self.w.shape[0]))

    def _apply(self, agg: Array, t: int) -> Dict[str, float]:
        self.m = self.beta * self.m + agg
        self.w = self.w + self.lr * self.m
        return {}


class SelfDistillCore(_SyncBase):
    """Synchronous Knowledge Bank: KB = lambda_t KB + (1 - lambda_t) Delta_agg ; w += KB (OD-B3)."""

    def __init__(self, w0: Array, ops: ArrayOps, l_init: float = 0.5, l_final: float = 0.9,
                 gamma: float = 0.01, weighting: str = "samples") -> None:
        super().__init__(w0, ops, weighting)
        self.l_init, self.l_final, self.gamma = l_init, l_final, gamma
        self.kb = ops.zeros(int(self.w.shape[0]))

    def _apply(self, agg: Array, t: int) -> Dict[str, float]:
        lam = lambda_schedule(t, self.l_init, self.l_final, self.gamma)
        self.kb = lam * self.kb + (1.0 - lam) * agg
        self.w = self.w + self.kb
        return {"lambda_t": lam, "kb_norm": self.ops.norm(self.kb)}


STRATEGIES = {
    "stalebank": StaleBank, "fedbuff": FedBuff, "fedbuff_m": FedBuff, "fedasync": FedAsync,
    "ca2fl": CA2FL, "fadas": FADAS, "seafl": SEAFL,
    "fedavg": FedAvg, "fedprox": FedAvg, "fedavgm": FedAvgM, "selfdistillcore": SelfDistillCore,
}


def build_strategy(name: str, w0: Array, ops: ArrayOps, params: Dict[str, Any],
                   num_clients: Optional[int] = None) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}")
    cls = STRATEGIES[name]
    params = dict(params)
    if getattr(cls, "needs_num_clients", False):
        if num_clients is None:
            raise ValueError(f"{name} needs num_clients")
        params["num_clients"] = int(num_clients)
    return cls(w0, ops, **params)
