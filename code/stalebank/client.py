"""torch client side: local SGD for E epochs on GPU-resident data, returning the model delta and the
mean training loss (sparsification / error feedback / lagged loss: ``client_common.ClientRuntime``).

``TorchTask`` implements the ``Task`` protocol of ``client_common`` (see there).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import FederatedData, load_federated
from .models import build_model
from .sparsify import Segment, make_segments


class FlatView:
    """Flat fp32 view of a model: all parameters, then all floating-point buffers (BN running
    statistics in the BN variant; ``num_batches_tracked`` is integer and excluded, OD-M5)."""

    def __init__(self, model: nn.Module) -> None:
        self.params: List[Tuple[str, torch.Tensor]] = list(model.named_parameters())
        self.buffers: List[Tuple[str, torch.Tensor]] = [(n, b) for n, b in model.named_buffers()
                                                        if b.is_floating_point()]
        self.tensors = self.params + self.buffers
        self.segments: List[Segment] = make_segments([(n, t.numel()) for n, t in self.tensors])
        self.n_param_entries = sum(t.numel() for _, t in self.params)

    @torch.no_grad()
    def get(self) -> torch.Tensor:
        return torch.cat([t.detach().reshape(-1).float() for _, t in self.tensors])

    @torch.no_grad()
    def set(self, v: torch.Tensor) -> None:
        for (_, t), s in zip(self.tensors, self.segments):
            t.copy_(v[s.offset:s.offset + s.numel].view_as(t))

    def grad(self) -> torch.Tensor:
        parts = []
        for _, p in self.params:
            parts.append(p.grad.reshape(-1).float() if p.grad is not None else torch.zeros_like(p).reshape(-1))
        for _, b in self.buffers:
            parts.append(torch.zeros(b.numel(), device=b.device))
        return torch.cat(parts)


def random_crop_flip(x: torch.Tensor, gen: torch.Generator, pad: int = 4) -> torch.Tensor:
    """Per-sample random crop (zero padding ``pad``) + horizontal flip, vectorised on device.
    Randomness drawn from the CPU generator ``gen`` for reproducibility."""
    n, c, h, w = x.shape
    dy = torch.randint(0, 2 * pad + 1, (n,), generator=gen).to(x.device)
    dx = torch.randint(0, 2 * pad + 1, (n,), generator=gen).to(x.device)
    flip = (torch.rand(n, generator=gen) < 0.5).to(x.device)
    xp = F.pad(x, (pad, pad, pad, pad))
    rows = (torch.arange(h, device=x.device)[None, :] + dy[:, None])                  # (n, h)
    cols = torch.arange(w, device=x.device)[None, :].expand(n, w)
    cols = torch.where(flip[:, None], (w - 1) - cols, cols) + dx[:, None]              # (n, w)
    ni = torch.arange(n, device=x.device)[:, None, None, None]
    ci = torch.arange(c, device=x.device)[None, :, None, None]
    return xp[ni, ci, rows[:, None, :, None], cols[:, None, None, :]]


class TorchTask:
    def __init__(self, data: FederatedData, cfg: Dict[str, Any], device: str, seed: int) -> None:
        self.data = data
        self.device = torch.device(device)
        self.cfg = cfg
        m, c = cfg["model"], cfg["client"]
        self.model_args = dict(arch=m["arch"], num_classes=data.num_classes, in_channels=data.in_channels,
                               norm=m.get("norm", "gn"), gn_groups=int(m.get("gn_groups", 2)))
        self.model = build_model(**self.model_args).to(self.device)
        self.flat = FlatView(self.model)
        self.segments = self.flat.segments
        self.num_clients = data.num_clients
        self.E, self.B = int(c["local_epochs"]), int(c["batch_size"])
        self.lr, self.mom, self.wd = float(c["lr"]), float(c.get("momentum", 0.0)), float(c.get("weight_decay", 0.0))
        self.eval_bs = int(cfg["backend"].get("eval_batch_size", 1024))
        self.x = data.x_pool.to(self.device)
        self.y = data.y_pool.to(self.device)
        self.xt = data.x_test.to(self.device)
        self.yt = data.y_test.to(self.device)
        self.has_val = data.x_val is not None
        self.xv = data.x_val.to(self.device) if self.has_val else None
        self.yv = data.y_val.to(self.device) if self.has_val else None
        self.train_idx = [torch.as_tensor(i, dtype=torch.long, device=self.device) for i in data.train_idx]
        # local test sets, concatenated once (client id of each sample kept for grouping)
        te = [np.asarray(i, dtype=np.int64) for i in data.test_idx]
        self.te_all = torch.as_tensor(np.concatenate(te) if te else np.zeros(0, np.int64), device=self.device)
        self.te_owner = np.concatenate([np.full(len(i), k) for k, i in enumerate(te)]) if te else np.zeros(0, int)
        # fixed probe set for the alignment diagnostic: uniform subset of all clients' train data
        rng = np.random.default_rng(seed + 11)
        all_tr = np.concatenate([np.asarray(i) for i in data.train_idx])
        n_probe = min(int(cfg["run"].get("probe_size", 2048)), len(all_tr))
        self.probe = torch.as_tensor(np.sort(rng.choice(all_tr, size=n_probe, replace=False)), device=self.device)

    # ------------------------------------------------------------------ protocol
    def num_samples(self, k: int) -> int:
        return int(self.train_idx[k].numel())

    def local_steps(self, k: int) -> int:
        return self.E * int(math.ceil(self.num_samples(k) / self.B))

    def init_weights(self, seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        fresh = build_model(**self.model_args).to(self.device)
        self.model.load_state_dict(fresh.state_dict())
        return self.flat.get()

    def local_train(self, k: int, w: torch.Tensor, seed: int, prox_mu: float = 0.0) -> Tuple[torch.Tensor, float]:
        self.flat.set(w)
        model = self.model
        model.train()
        params = [p for _, p in self.flat.params]
        opt = torch.optim.SGD(params, lr=self.lr, momentum=self.mom, weight_decay=self.wd)
        anchor = [p.detach().clone() for p in params] if prox_mu > 0 else None
        gen = torch.Generator().manual_seed(int(seed) % (2**63 - 1))
        idx = self.train_idx[k]
        n = idx.numel()
        tot = torch.zeros((), device=self.device)
        cnt = 0
        for _ in range(self.E):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, self.B):
                bi = idx[perm[s:s + self.B]]
                xb, yb = self.x[bi], self.y[bi]
                if self.data.augment:
                    xb = random_crop_flip(xb, gen)
                ce = F.cross_entropy(model(xb), yb)
                loss = ce
                if anchor is not None:
                    loss = loss + 0.5 * prox_mu * sum(((p - a) ** 2).sum() for p, a in zip(params, anchor))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += ce.detach() * bi.numel()
                cnt += bi.numel()
        delta = self.flat.get() - w
        return delta, float((tot / max(cnt, 1)).item())

    @torch.no_grad()
    def _predict(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        outs = [self.model(x[s:s + self.eval_bs]) for s in range(0, x.shape[0], self.eval_bs)]
        return torch.cat(outs) if outs else torch.zeros(0, self.data.num_classes, device=self.device)

    def evaluate(self, w: torch.Tensor, split: str = "test") -> Dict[str, float]:
        self.flat.set(w)
        x, y = (self.xv, self.yv) if split == "val" else (self.xt, self.yt)
        logits = self._predict(x)
        return {"acc": float((logits.argmax(1) == y).float().mean().item()),
                "loss": float(F.cross_entropy(logits, y).item())}

    def evaluate_clients(self, w: torch.Tensor) -> np.ndarray:
        self.flat.set(w)
        if self.te_all.numel() == 0:
            return np.full(self.num_clients, np.nan)
        correct = np.zeros(self.te_all.numel())
        for s in range(0, self.te_all.numel(), self.eval_bs):
            bi = self.te_all[s:s + self.eval_bs]
            with torch.no_grad():
                self.model.eval()
                pred = self.model(self.x[bi]).argmax(1)
            correct[s:s + bi.numel()] = (pred == self.y[bi]).float().cpu().numpy()
        hits = np.bincount(self.te_owner, weights=correct, minlength=self.num_clients)
        cnt = np.bincount(self.te_owner, minlength=self.num_clients)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, hits / np.maximum(cnt, 1), np.nan)

    def probe_gradient(self, w: torch.Tensor) -> torch.Tensor:
        """Full-batch gradient of the mean CE loss on the probe set at w (eval mode, OD-M6)."""
        self.flat.set(w)
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        n = self.probe.numel()
        for s in range(0, n, self.eval_bs):
            bi = self.probe[s:s + self.eval_bs]
            loss = F.cross_entropy(self.model(self.x[bi]), self.y[bi], reduction="sum") / n
            loss.backward()
        g = self.flat.grad()
        self.model.zero_grad(set_to_none=True)
        return g


def build_torch_task(cfg: Dict[str, Any], seed: int, device: str) -> TorchTask:
    data = load_federated(cfg["data"], seed)
    return TorchTask(data, cfg, device, seed)
