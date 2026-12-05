"""numpy-only reference task for the prototype: small MLP (or multinomial logistic regression when
``hidden == 0``) on sklearn ``digits`` (8x8, 10 classes) partitioned label-Dirichlet across clients.
Implements the ``Task`` protocol of ``stalebank.client_common`` so that the *same* simulator,
sparsifier and server code as the GPU runs is exercised here.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from stalebank.partition import dirichlet_partition, split_local
from stalebank.sparsify import Segment, make_segments


def load_digits_arrays(seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from sklearn.datasets import load_digits
        d = load_digits()
        x, y = d.data.astype(np.float64), d.target.astype(np.int64)
    except Exception:  # pragma: no cover - synthetic fallback (Gaussian mixture, 10 classes)
        rng = np.random.default_rng(0)
        centers = rng.normal(0, 3, size=(10, 64))
        y = rng.integers(0, 10, size=1800)
        x = centers[y] + rng.normal(0, 4, size=(1800, 64))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_test = int(0.25 * len(y))
    te, tr = perm[:n_test], perm[n_test:]
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    x = (x - mu) / sd
    return x[tr], y[tr], x[te], y[te]


class NumpyTask:
    def __init__(self, cfg: Dict, seed: int) -> None:
        d, m, c = cfg["data"], cfg["model"], cfg["client"]
        data_seed = int(d.get("data_seed") if d.get("data_seed") is not None else seed)
        self.x, self.y, self.xt, self.yt = load_digits_arrays(data_seed)
        self.num_classes = 10
        n_val = int(d.get("val_size", 0) or 0)
        self.has_val = n_val > 0
        if self.has_val:  # held out from the training pool before partitioning (as for CIFAR)
            rng_v = np.random.default_rng(data_seed + 31337)
            perm = rng_v.permutation(len(self.y))
            v, keep = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            self.xv, self.yv = self.x[v], self.y[v]
            self.x, self.y = self.x[keep], self.y[keep]
        self.num_clients = int(d["num_clients"])
        parts = dirichlet_partition(self.y, self.num_clients, float(d["alpha"]), data_seed,
                                    min_size=int(d.get("min_size", 5)))
        self.train_idx, self.test_idx = split_local(parts, float(d.get("local_test_frac", 0.2)), data_seed)
        self.hidden = int(m.get("hidden", 32))
        self.dim = self.x.shape[1]
        sizes = ([("fc1.weight", self.dim * self.hidden), ("fc1.bias", self.hidden),
                  ("fc2.weight", self.hidden * self.num_classes), ("fc2.bias", self.num_classes)]
                 if self.hidden > 0 else
                 [("fc.weight", self.dim * self.num_classes), ("fc.bias", self.num_classes)])
        self.segments: List[Segment] = make_segments(sizes)
        self.E = int(c["local_epochs"])
        self.B = int(c["batch_size"])
        self.lr = float(c["lr"])
        self.wd = float(c.get("weight_decay", 0.0))
        rng = np.random.default_rng(data_seed + 11)
        probe_n = min(int(cfg["run"].get("probe_size", 512)), len(self.y))
        self.probe = rng.choice(len(self.y), size=probe_n, replace=False)

    # ------------------------------------------------------------------ protocol
    def num_samples(self, k: int) -> int:
        return int(len(self.train_idx[k]))

    def local_steps(self, k: int) -> int:
        return self.E * int(math.ceil(self.num_samples(k) / self.B))

    def init_weights(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed + 99)
        parts = []
        for s in self.segments:
            if s.name.endswith("bias"):
                parts.append(np.zeros(s.numel))
            else:
                fan_in = self.dim if s.name.startswith("fc1") or self.hidden == 0 else self.hidden
                parts.append(rng.normal(0, 1.0 / math.sqrt(fan_in), size=s.numel))
        return np.concatenate(parts)

    def _unpack(self, w: np.ndarray):
        out = []
        for s in self.segments:
            out.append(w[s.offset:s.offset + s.numel])
        if self.hidden > 0:
            W1, b1, W2, b2 = out
            return W1.reshape(self.dim, self.hidden), b1, W2.reshape(self.hidden, self.num_classes), b2
        W, b = out
        return W.reshape(self.dim, self.num_classes), b

    def _forward(self, w: np.ndarray, x: np.ndarray):
        p = self._unpack(w)
        if self.hidden > 0:
            W1, b1, W2, b2 = p
            h_pre = x @ W1 + b1
            h = np.maximum(h_pre, 0.0)
            logits = h @ W2 + b2
            return logits, (h_pre, h)
        W, b = p
        return x @ W + b, None

    def _loss_grad(self, w: np.ndarray, x: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
        logits, cache = self._forward(w, x)
        z = logits - logits.max(1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True)
        n = len(y)
        loss = float(-np.log(pr[np.arange(n), y] + 1e-12).mean())
        d = pr
        d[np.arange(n), y] -= 1.0
        d /= n
        if self.hidden > 0:
            W1, b1, W2, b2 = self._unpack(w)
            h_pre, h = cache
            gW2 = h.T @ d
            gb2 = d.sum(0)
            dh = d @ W2.T
            dh[h_pre <= 0] = 0.0
            gW1 = x.T @ dh
            gb1 = dh.sum(0)
            g = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])
        else:
            g = np.concatenate([(x.T @ d).ravel(), d.sum(0)])
        return loss, g

    def local_train(self, k: int, w: np.ndarray, seed: int, prox_mu: float = 0.0) -> Tuple[np.ndarray, float]:
        rng = np.random.default_rng(seed)
        idx = self.train_idx[k]
        wk = np.array(w, copy=True)
        tot, cnt = 0.0, 0
        for _ in range(self.E):
            perm = rng.permutation(idx)
            for s in range(0, len(perm), self.B):
                bi = perm[s:s + self.B]
                loss, g = self._loss_grad(wk, self.x[bi], self.y[bi])
                if self.wd:
                    g = g + self.wd * wk
                if prox_mu:
                    g = g + prox_mu * (wk - w)
                wk -= self.lr * g
                tot += loss * len(bi)
                cnt += len(bi)
        return wk - w, tot / max(cnt, 1)

    def evaluate(self, w: np.ndarray, split: str = "test") -> Dict[str, float]:
        x, y = (self.xv, self.yv) if split == "val" else (self.xt, self.yt)
        logits, _ = self._forward(w, x)
        z = logits - logits.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return {"acc": float((logits.argmax(1) == y).mean()),
                "loss": float(-lp[np.arange(len(y)), y].mean())}

    def evaluate_clients(self, w: np.ndarray) -> np.ndarray:
        logits, _ = self._forward(w, self.x)
        correct = logits.argmax(1) == self.y
        return np.array([correct[i].mean() if len(i) else np.nan for i in self.test_idx])

    def probe_gradient(self, w: np.ndarray) -> np.ndarray:
        _, g = self._loss_grad(w, self.x[self.probe], self.y[self.probe])
        return g
