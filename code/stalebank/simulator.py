"""Event-driven discrete-event simulation of system heterogeneity (spec "Simulation of system
heterogeneity") for asynchronous and synchronous FL.

Time model of one participation of client k of device class c (seconds of *simulated* time):

    download  = model_bytes * 8 / (down_bw_c * 1e6) + latency      (only if include_download_time)
    compute   = base_batch_time_s * local_steps_k * mult_c * exp(sigma * z),  z ~ N(0, 1)
    upload    = upload_bytes * 8 / (bw_c * 1e6) + latency

Defaults follow the spec: classes fast/medium/slow, multipliers 1/3/10, shares 30/50/20 %,
bandwidth 10/5/1 Mbps, sigma = 0.3.

Async: at most ``concurrency`` clients train at once; when a slot frees (upload arrives or client
drops offline) a new client is drawn uniformly from the idle *available* clients and receives the
current global model and version. Spec v2 buffer rule: for buffered strategies, a client whose update
sits in the current buffer is not eligible until the next flush, so each buffer holds at most one
update per client; its slot goes to another eligible client, and a slot left idle because no client
is eligible is refilled right after the next arrival/flush. Local training is executed eagerly at dispatch time (the result
depends only on w^{v} and the client's own randomness) and delivered at its simulated arrival time
through a heap of completion events.

Sync: per round, ceil((1 + over_selection) * clients_per_round) available clients are selected; the
first ``clients_per_round`` that finish before the deadline are aggregated (FedScale-style
over-commitment); the round ends when the last aggregated client arrives, or at the deadline.
Only the aggregated clients are actually trained (stragglers' results would be discarded).
"""
from __future__ import annotations

import heapq
import math
import time as _time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .client_common import ClientRuntime, ClientState
from .metrics import Tracker
from .server import ClientUpdate, Strategy

DEFAULT_DEVICE_CLASSES = [
    {"name": "fast", "compute_mult": 1.0, "bandwidth_mbps": 10.0, "share": 0.3},
    {"name": "medium", "compute_mult": 3.0, "bandwidth_mbps": 5.0, "share": 0.5},
    {"name": "slow", "compute_mult": 10.0, "bandwidth_mbps": 1.0, "share": 0.2},
]


@dataclass
class DeviceClass:
    name: str
    compute_mult: float
    bandwidth_mbps: float
    share: float
    down_bandwidth_mbps: Optional[float] = None


def _largest_remainder(shares: List[float], n: int) -> List[int]:
    tot = sum(shares)
    raw = [s / tot * n for s in shares]
    base = [int(math.floor(r)) for r in raw]
    rem = n - sum(base)
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] - base[i]))
    for i in order[:rem]:
        base[i] += 1
    return base


class SystemModel:
    def __init__(self, cfg: Dict[str, Any], num_clients: int, local_steps: List[int], model_bytes: int,
                 seed: int) -> None:
        self.classes = [DeviceClass(**c) for c in cfg.get("device_classes", DEFAULT_DEVICE_CLASSES)]
        self.sigma = float(cfg.get("noise_sigma", 0.3))
        self.latency = float(cfg.get("latency_s", 0.05))
        self.base = float(cfg.get("base_batch_time_s", 0.1))
        self.include_download = bool(cfg.get("include_download_time", False))
        self.model_bytes = int(model_bytes)
        self.local_steps = list(local_steps)
        self.seed = int(seed)
        counts = _largest_remainder([c.share for c in self.classes], num_clients)
        labels = np.concatenate([np.full(n, i) for i, n in enumerate(counts)]).astype(int)
        rng = np.random.default_rng(self.seed + 3)
        rng.shuffle(labels)
        self.class_idx: List[int] = labels.tolist()
        self.rng = np.random.default_rng(self.seed + 5)  # client selection stream

    def device_class(self, k: int) -> DeviceClass:
        return self.classes[self.class_idx[k]]

    def class_names(self) -> List[str]:
        return [self.classes[i].name for i in self.class_idx]

    def compute_time(self, k: int, dispatch_idx: int) -> float:
        z = np.random.default_rng(np.random.SeedSequence([self.seed, k, dispatch_idx, 17])).standard_normal()
        return self.base * self.local_steps[k] * self.device_class(k).compute_mult * math.exp(self.sigma * z)

    def upload_time(self, k: int, nbytes: int) -> float:
        return nbytes * 8.0 / (self.device_class(k).bandwidth_mbps * 1e6) + self.latency

    def download_time(self, k: int, nbytes: Optional[int] = None) -> float:
        if not self.include_download:
            return 0.0
        dc = self.device_class(k)
        bw = dc.down_bandwidth_mbps or dc.bandwidth_mbps
        nb = self.model_bytes if nbytes is None else int(nbytes)
        return nb * 8.0 / (bw * 1e6) + self.latency

    def duration(self, k: int, dispatch_idx: int, up_bytes: int, down_bytes: Optional[int] = None) -> float:
        return (self.download_time(k, down_bytes) + self.compute_time(k, dispatch_idx)
                + self.upload_time(k, up_bytes))


class Downlink:
    """Server -> client synchronisation (spec v3 "staleness-aware sparse synchronisation").

    mode "full" (default, all baselines): every dispatch downloads the dense global model w_t.

    mode "sync": server and clients share a *public model* xhat (clients keep their copy between
    participations). After every server step t -> t+1 the server publishes a compressed refresh

        u = topK_down(w_{t+1} - xhat) ;  xhat[idx(u)] <- w_{t+1}[idx(u)] ;  stamp[idx(u)] <- t+1

    (topk = 1.0: lossless, xhat = w and only coordinates that actually changed are stamped). The part
    of w - xhat that is not sent stays in the difference and is re-offered at the next step (the
    server-side analogue of error feedback / a preserved central model). A client that holds the
    public model of version v and is dispatched at version t downloads exactly the coordinates with
    stamp > v -- the *union* of the refreshes it missed, each coordinate once -- so its download
    grows with its own staleness and never exceeds the dense model. Server memory: xhat + one
    stamp per coordinate (O(d), no per-client state, no update log). A client's first download is
    dense.

    ``send: "log"`` (ablation): the server instead keeps the sizes of its last ``c_max`` refreshes and
    bills a client for the (t - v) refreshes it missed *individually* -- a coordinate that changed in
    several of them is paid for several times -- or for the dense model when t - v > c_max. The model
    trajectory is identical to "union" (the client still ends up holding xhat_t): the arm isolates the
    byte saving of the coordinate stamps, in the shape QAFeL's App. B.1 update log would have. Clients train from xhat_t; the server keeps and evaluates w_t.
    Cost model: min(dense, n*(value+index), n*value + d/8 bitmap) bytes for n changed coordinates.

    mode "qafel" (baseline: Ortega & Jafarkhani 2023, non-broadcast variant of their App. B.1): hidden
    state xhat <- xhat + Q_s(w - xhat) with a b-bit per-tensor scalar quantiser at every server step; a dispatched
    client that holds version v fetches the (t - v) missed quantised refreshes, or the full hidden
    state when t - v > c_max (default: the break-even 32 / bits).
    """

    def __init__(self, cfg: Optional[Dict[str, Any]], w0: Any, segments: Any, ops: Any, byte_model: Any,
                 model_bytes: int) -> None:
        cfg = cfg or {}
        self.mode = str(cfg.get("mode", "full"))
        if self.mode not in ("full", "sync", "qafel"):
            raise ValueError(f"compression.downlink.mode: {self.mode}")
        self.frac = float(cfg.get("topk", 1.0))
        self.segments, self.ops, self.bm = segments, ops, byte_model
        self.model_bytes = int(model_bytes)
        self.numel = int(w0.shape[0])
        self.pub = w0
        self.stamp = ops.zeros(self.numel) if self.mode == "sync" else None
        self.send = str(cfg.get("send", "union"))
        if self.send not in ("union", "log"):
            raise ValueError(f"compression.downlink.send: {self.send}")
        self.refresh_nnz: List[int] = []
        self.bits = int(cfg.get("bits", 4))
        self.c_max = int(cfg.get("c_max", 0) or max(1, 32 // self.bits))
        self.seed = int(cfg.get("seed", 0))
        self.version = 0
        self.n_dispatch = 0
        self.n_dense = 0
        self.sum_frac = 0.0
        self.sum_refresh = 0.0
        self.n_refresh = 0

    def model(self, w: Any) -> Any:
        """Model a dispatched client trains from."""
        return w if self.mode == "full" else self.pub

    def on_step(self, w: Any, version: int) -> None:
        self.version = int(version)
        if self.mode == "full":
            return
        from .sparsify import qsgd_per_tensor, topk_per_tensor
        if self.mode == "qafel":
            self.pub = self.pub + qsgd_per_tensor(w - self.pub, self.segments, self.bits, self.ops,
                                                  self.seed * 1000003 + int(version))
            self.sum_refresh += 1.0
            self.n_refresh += 1
            return
        diff = w - self.pub
        if self.frac >= 1.0:
            mask = diff != 0
            self.stamp[mask] = float(version)
            self.pub = w
            n = int(mask.sum())
        else:
            sv = topk_per_tensor(diff, self.segments, self.frac, self.ops, self.bm)
            pub = self.ops.copy(self.pub)   # dispatched clients keep a reference to the old xhat
            pub[sv.idx] = w[sv.idx]
            self.pub = pub
            self.stamp[sv.idx] = float(version)
            n = int(sv.idx.shape[0])
        self.sum_refresh += n / self.numel
        self.n_refresh += 1
        if self.send == "log":
            self.refresh_nnz.append(n)
            del self.refresh_nnz[:-self.c_max]

    def download_bytes(self, held_version: Optional[int]) -> int:
        self.n_dispatch += 1
        if self.mode == "full" or held_version is None:
            self.n_dense += 1
            self.sum_frac += 1.0
            return self.model_bytes
        if self.mode == "qafel":
            from .sparsify import qsgd_bytes
            gap = self.version - int(held_version)
            nb = self.model_bytes if gap > self.c_max else min(self.model_bytes,
                                                               gap * qsgd_bytes(self.segments, self.bits))
            self.n_dense += int(nb >= self.model_bytes)
            self.sum_frac += nb / self.model_bytes
            return int(nb)
        vb, ib = self.bm.value_bytes, self.bm.index_bytes

        def _sparse(n: int) -> int:
            return min(n * (vb + ib), n * vb + (self.numel + 7) // 8)

        if self.send == "log":
            gap = self.version - int(held_version)
            nb = (self.model_bytes if gap > min(self.c_max, len(self.refresh_nnz))
                  else min(self.model_bytes, sum(_sparse(n) for n in self.refresh_nnz[len(self.refresh_nnz) - gap:])))
            self.n_dense += int(nb >= self.model_bytes)
            self.sum_frac += nb / self.model_bytes
            return int(nb)
        n = int((self.stamp > float(held_version)).sum())
        nb = min(self.model_bytes, _sparse(n))
        self.sum_frac += nb / self.model_bytes
        return int(nb)

    def summary(self) -> Dict[str, Any]:
        return {"mode": self.mode, "topk": self.frac, "send": self.send, "bits": self.bits if self.mode == "qafel" else None,
                "dispatches": self.n_dispatch,
                "dense_downloads": self.n_dense,
                "mean_download_frac": self.sum_frac / max(1, self.n_dispatch),
                "mean_refresh_density": self.sum_refresh / max(1, self.n_refresh)}


@dataclass
class RunLimits:
    max_sim_time_s: float = 24 * 3600.0
    max_server_steps: int = 0   # 0 = unlimited
    max_uploads: int = 0        # 0 = unlimited
    eval_interval_s: float = 900.0
    stop_on_divergence: bool = True

    @classmethod
    def from_cfg(cls, run: Dict[str, Any]) -> "RunLimits":
        return cls(max_sim_time_s=float(run.get("max_sim_time_h", 24.0)) * 3600.0,
                   max_server_steps=int(run.get("max_server_steps", 0) or 0),
                   max_uploads=int(run.get("max_uploads", 0) or 0),
                   eval_interval_s=float(run.get("eval_interval_h", 0.25)) * 3600.0,
                   stop_on_divergence=bool(run.get("stop_on_divergence", True)))


class _Base:
    def __init__(self, strategy: Strategy, runtime: ClientRuntime, system: SystemModel, availability: Any,
                 tracker: Tracker, limits: RunLimits, upload_bytes: int, concurrency: int,
                 downlink: Optional["Downlink"] = None) -> None:
        self.downlink = downlink
        self.strategy = strategy
        self.runtime = runtime
        self.system = system
        self.avail = availability
        self.tracker = tracker
        self.limits = limits
        self.upload_bytes = int(upload_bytes)
        self.concurrency = int(concurrency)
        self.N = runtime.task.num_clients
        self.states: List[ClientState] = [ClientState() for _ in range(self.N)]
        self.next_eval = 0.0
        self.stop_reason = ""
        self.occupancy_log: Optional[list] = None  # tests: set to [] to record (t, busy, eligible, ...)
        self.wall0 = _time.time()

    def _evals_before(self, t: float) -> None:
        """Evaluate the current global model at all grid times < t (and <= max time)."""
        while self.next_eval < t and self.next_eval <= self.limits.max_sim_time_s:
            self.tracker.evaluate(self.next_eval, self.strategy.w, self.strategy.version)
            self.next_eval += self.limits.eval_interval_s

    def _limits_hit(self) -> bool:
        L = self.limits
        if L.max_server_steps and self.strategy.version >= L.max_server_steps:
            self.stop_reason = "max_server_steps"
            return True
        if L.max_uploads and self.tracker.n_uploads >= L.max_uploads:
            self.stop_reason = "max_uploads"
            return True
        return False

    def _after_step(self, rec) -> bool:
        """Log a server step; return True if the run must stop (divergence)."""
        self.tracker.on_step(rec, self.strategy)
        if not self.strategy.ops.all_finite(self.strategy.w):
            self.tracker.diverged = True
            if self.limits.stop_on_divergence:
                self.stop_reason = "diverged"
                return True
        return False

    def _set_capture(self) -> None:
        self.strategy.capture = self.tracker.wants_capture(self.strategy.version + 1)

    def _make_update(self, k: int, res, base_version: int, arrival: float, base_model) -> ClientUpdate:
        return ClientUpdate(client_id=k, base_version=base_version, delta=res.delta, loss=res.loss,
                            lagged_loss=res.lagged_loss, num_samples=res.num_samples,
                            device_class=self.system.device_class(k).name, up_bytes=res.delta.nbytes,
                            arrival_time=arrival, base_model=base_model)

    def _finish(self, now: float) -> Dict[str, Any]:
        t_end = min(now, self.limits.max_sim_time_s)
        if not self.stop_reason:
            self.stop_reason = "max_sim_time"
        self._evals_before(t_end)  # remaining grid points
        self.tracker.evaluate(t_end, self.strategy.w, self.strategy.version, final=True)
        return self.tracker.summary(stop_reason=self.stop_reason, sim_time_s=t_end,
                                    wall_time_s=_time.time() - self.wall0)


class AsyncSimulator(_Base):
    def run(self) -> Dict[str, Any]:
        heap: list = []
        seq = 0
        busy: set = set()
        wake_pending = [False]
        now = 0.0
        T = self.limits.max_sim_time_s

        def push(t: float, kind: str, data: Any) -> None:
            nonlocal seq
            heapq.heappush(heap, (t, seq, kind, data))
            seq += 1

        def fill(now_: float) -> None:
            # spec v2 buffer rule: a client whose update is in the current buffer gets no new work
            # until the next flush; its slot is given to another eligible client (fill is re-run after
            # every arrival, so slots left idle for lack of eligible clients refill right after a flush)
            while len(busy) < self.concurrency:
                in_buf = self.strategy.buffered_clients()
                idle = [k for k in range(self.N) if k not in busy and k not in in_buf]
                cands = [k for k in idle if self.avail.is_available(k, now_)]
                if self.occupancy_log is not None:
                    self.occupancy_log.append((now_, len(busy), len(cands), frozenset(busy), frozenset(in_buf)))
                if not cands:
                    nxt = min((self.avail.next_online(k, now_) for k in idle), default=math.inf)
                    if nxt < T and not wake_pending[0]:
                        wake_pending[0] = True
                        push(max(nxt, now_ + 1e-6), "wake", None)
                    return
                k = int(cands[int(self.system.rng.integers(len(cands)))])
                st = self.states[k]
                dl = self.downlink
                down_bytes = dl.download_bytes(st.held_version) if dl is not None else None
                dur = self.system.duration(k, st.dispatches, self.upload_bytes, down_bytes)
                end = now_ + dur
                busy.add(k)
                self.tracker.on_dispatch(k, down_bytes)
                if not self.avail.online_through(k, now_, end):
                    st.dispatches += 1  # client randomness consumed even if it drops
                    push(self.avail.next_offline(k, now_), "fail", k)
                    continue
                base_v = self.strategy.version
                w_snap = self.strategy.w  # strategies never mutate w in place
                if dl is not None:
                    w_snap = dl.model(w_snap)
                res = self.runtime.run(k, w_snap, st)
                res.new_state.held_version = base_v if (dl is not None and dl.mode != "full") else None
                upd = self._make_update(k, res, base_v, end,
                                        self.strategy.ops.copy(w_snap) if self.strategy.requires_base_model else None)
                push(end, "arrival", (upd, res.new_state))

        fill(0.0)
        stopped_early = False
        while heap:
            t, _, kind, data = heapq.heappop(heap)
            if t > T:
                break
            self._evals_before(t)
            now = t
            if kind == "wake":
                wake_pending[0] = False
            elif kind == "fail":
                busy.discard(data)
                self.tracker.on_fail(data)
            else:
                upd, new_state = data
                busy.discard(upd.client_id)
                self.states[upd.client_id] = new_state
                self.tracker.on_upload(upd)
                self._set_capture()
                rec = self.strategy.receive(upd, now)
                if rec is not None and self.downlink is not None:
                    self.downlink.on_step(self.strategy.w, self.strategy.version)
                if (rec is not None and self._after_step(rec)) or self._limits_hit():
                    stopped_early = True
                    break
            fill(now)
        return self._finish(now if stopped_early else T)


class SyncSimulator(_Base):
    def __init__(self, *args: Any, over_selection: float = 0.3, deadline_s: Optional[float] = None,
                 **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.over = float(over_selection)
        self.deadline = float(deadline_s) if deadline_s else None

    def run(self) -> Dict[str, Any]:
        now = 0.0
        T = self.limits.max_sim_time_s
        C = self.concurrency  # clients aggregated per round
        while now < T:
            self._evals_before(now)
            avail = [k for k in range(self.N) if self.avail.is_available(k, now)]
            if not avail:
                nxt = min((self.avail.next_online(k, now) for k in range(self.N)), default=math.inf)
                if not math.isfinite(nxt):
                    break
                now = max(nxt, now + 1e-6)
                continue
            n_sel = min(len(avail), int(math.ceil(C * (1.0 + self.over))))
            sel = self.system.rng.choice(np.asarray(avail), size=n_sel, replace=False).tolist()
            finish: List[tuple] = []
            resolve_times = []
            for k in sel:
                st = self.states[k]
                end = now + self.system.duration(k, st.dispatches, self.upload_bytes)
                self.tracker.on_dispatch(k)
                if self.avail.online_through(k, now, end):
                    finish.append((end, k))
                    resolve_times.append(end)
                else:
                    st.dispatches += 1
                    self.tracker.on_fail(k)
                    resolve_times.append(self.avail.next_offline(k, now))
            finish.sort()
            in_time = finish if self.deadline is None else [f for f in finish if f[0] <= now + self.deadline]
            agg = in_time[:C]
            if len(agg) == C:
                round_end = agg[-1][0]
            elif self.deadline is not None:
                round_end = now + self.deadline
            else:
                round_end = max(resolve_times)
            agg_ids = {k for _, k in agg}
            stragglers = [k for _, k in finish if k not in agg_ids]
            if round_end > T:
                now = T
                break
            base_v = self.strategy.version
            updates = []
            for end, k in agg:
                st = self.states[k]
                res = self.runtime.run(k, self.strategy.w, st)
                self.states[k] = res.new_state
                updates.append(self._make_update(k, res, base_v, end, None))
            for k in stragglers:
                self.states[k].dispatches += 1  # straggler: cancelled at round end, result discarded
                self.tracker.on_discard(k)
            self._evals_before(round_end)  # model during the round is the old one
            for upd in updates:
                self.tracker.on_upload(upd)
            now = round_end
            self._set_capture()
            rec = self.strategy.aggregate(updates, now)
            if rec is not None and self._after_step(rec):
                break
            if self._limits_hit():
                break
        return self._finish(now)
