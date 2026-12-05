"""Federated datasets (spec "Datasets/models").

* FEMNIST: natural writer partition. Sources, in order:
  1. LEAF json (``<root>/femnist/data/{train,test}/*.json``, produced by LEAF's
     ``./preprocess.sh -s niid --sf 1.0 -k 0 -t sample``) -- LEAF's own per-writer train/test split
     is used as the client's local train/test split;
  2. TFF h5 (``<root>/fed_emnist_train.h5`` + ``fed_emnist_test.h5`` from TensorFlow Federated's
     ``fed_emnist.tar.bz2``; needs h5py) -- same 3 400 writers, also naturally split;
  3. torchvision EMNIST-byclass with a *synthetic* Dirichlet "writer" partition -- torchvision has
     no writer ids, so this is NOT the natural partition; only used if
     ``data.allow_synthetic_writers: true`` (OD-D3).
  ``femnist_writers`` (500) writers are sampled with the data seed; the global test set is the union
  of the sampled writers' test splits.
* CIFAR-10 / CIFAR-100 (torchvision): ``val_size`` images (class-stratified, seeded) are held out
  as the global validation set used for pilot model selection; label-Dirichlet(alpha) over the
  remaining training images, each client's data split ``local_test_frac`` into local train/test;
  global test = official test set.
* BloodMNIST (medmnist, 28x28 RGB, 8 classes): Dirichlet over the official train split; global
  test = official test split; global validation = official val split.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .partition import dirichlet_partition, split_local


@dataclass
class FederatedData:
    name: str
    x_pool: torch.Tensor          # (N, C, H, W) float32, normalised
    y_pool: torch.Tensor          # (N,) int64
    train_idx: List[np.ndarray]   # per client, indices into the pool
    test_idx: List[np.ndarray]    # per client local test split, indices into the pool
    x_test: torch.Tensor          # global test set
    y_test: torch.Tensor
    num_classes: int
    in_channels: int
    augment: bool
    x_val: Optional[torch.Tensor] = None  # global validation set (pilot model selection), held out
    y_val: Optional[torch.Tensor] = None  # from the training pool BEFORE partitioning

    @property
    def num_clients(self) -> int:
        return len(self.train_idx)


def holdout_val(y: np.ndarray, val_size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Class-stratified hold-out of ``val_size`` training samples (seeded). Returns (keep, val) indices."""
    if val_size <= 0:
        return np.arange(len(y)), np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed + 31337)
    classes, counts = np.unique(y, return_counts=True)
    per = np.floor(counts / counts.sum() * val_size).astype(int)
    per[: val_size - per.sum()] += 1
    val = np.concatenate([rng.choice(np.flatnonzero(y == c), size=n, replace=False) for c, n in zip(classes, per)])
    val = np.sort(val)
    keep = np.setdiff1d(np.arange(len(y)), val)
    return keep, val


def _normalise_with_val(x_pool: np.ndarray, x_test: np.ndarray, x_val: Optional[np.ndarray]):
    if x_val is None or len(x_val) == 0:
        p, t = _normalise(x_pool, x_test)
        return p, t, None
    p, tv = _normalise(x_pool, np.concatenate([x_test, x_val]))
    return p, tv[: len(x_test)], tv[len(x_test):]


def _normalise(x_pool: np.ndarray, x_test: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """uint8/float NHWC or NCHW arrays -> float32 NCHW tensors standardised with pool statistics."""
    def to_nchw(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float32)
        if a.max() > 1.5:
            a /= 255.0
        if a.ndim == 3:
            a = a[:, None]
        elif a.shape[-1] in (1, 3) and a.shape[1] not in (1, 3):
            a = a.transpose(0, 3, 1, 2)
        return np.ascontiguousarray(a)
    p, t = to_nchw(x_pool), to_nchw(x_test)
    mean = p.mean(axis=(0, 2, 3), keepdims=True)
    std = p.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    return torch.from_numpy((p - mean) / std), torch.from_numpy((t - mean) / std)


# ---------------------------------------------------------------------------------------- CIFAR
def load_cifar(name: str, root: str, num_clients: int, alpha: float, test_frac: float, seed: int,
               min_size: int, val_size: int = 0) -> FederatedData:
    import torchvision
    cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
    tr = cls(root, train=True, download=True)
    te = cls(root, train=False, download=True)
    y_all = np.asarray(tr.targets, dtype=np.int64)
    keep, val = holdout_val(y_all, val_size, seed)
    y = y_all[keep]
    parts = dirichlet_partition(y, num_clients, alpha, seed, min_size=min_size)
    tr_idx, te_idx = split_local(parts, test_frac, seed)
    xp, xt, xv = _normalise_with_val(tr.data[keep], te.data, tr.data[val] if len(val) else None)
    return FederatedData(name, xp, torch.from_numpy(y), tr_idx, te_idx, xt,
                         torch.as_tensor(te.targets, dtype=torch.int64), 10 if name == "cifar10" else 100, 3, True,
                         xv, torch.from_numpy(y_all[val]) if len(val) else None)


# ------------------------------------------------------------------------------------ BloodMNIST
def load_bloodmnist(root: str, num_clients: int, alpha: float, test_frac: float, seed: int,
                    min_size: int, size: int = 28) -> FederatedData:
    import medmnist
    os.makedirs(root, exist_ok=True)
    kw: Dict[str, Any] = {"download": True, "root": root}
    if size != 28:
        kw["size"] = size
    tr = medmnist.BloodMNIST(split="train", **kw)
    te = medmnist.BloodMNIST(split="test", **kw)
    va = medmnist.BloodMNIST(split="val", **kw)  # official val split = global validation set
    y = tr.labels.reshape(-1).astype(np.int64)
    parts = dirichlet_partition(y, num_clients, alpha, seed, min_size=min_size)
    tr_idx, te_idx = split_local(parts, test_frac, seed)
    xp, xt, xv = _normalise_with_val(tr.imgs, te.imgs, va.imgs)
    return FederatedData("bloodmnist", xp, torch.from_numpy(y), tr_idx, te_idx, xt,
                         torch.from_numpy(te.labels.reshape(-1).astype(np.int64)), 8, 3, False,
                         xv, torch.from_numpy(va.labels.reshape(-1).astype(np.int64)))


# --------------------------------------------------------------------------------------- FEMNIST
def _femnist_leaf(dirpath: str) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"train": {}, "test": {}}
    for split in ("train", "test"):
        files = sorted(glob.glob(os.path.join(dirpath, split, "*.json")))
        if not files:
            raise FileNotFoundError(os.path.join(dirpath, split))
        for fp in files:
            with open(fp) as f:
                js = json.load(f)
            for u in js["users"]:
                ud = js["user_data"][u]
                x = (np.asarray(ud["x"], dtype=np.float32).reshape(-1, 28, 28) * 255).round().astype(np.uint8)
                out[split][u] = (x, np.asarray(ud["y"], dtype=np.int64))
    return out


def _femnist_tff(root: str) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    import h5py
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"train": {}, "test": {}}
    for split in ("train", "test"):
        with h5py.File(os.path.join(root, f"fed_emnist_{split}.h5"), "r") as f:
            for u in f["examples"]:
                g = f["examples"][u]
                x = (np.asarray(g["pixels"], dtype=np.float32) * 255).round().astype(np.uint8)
                out[split][u] = (x, np.asarray(g["label"], dtype=np.int64))
    return out


def load_femnist(cfg: Dict[str, Any], seed: int) -> FederatedData:
    root = cfg["root"]
    n_writers = int(cfg.get("femnist_writers", 500))
    cache = os.path.join(root, f"femnist_cache_w{n_writers}_s{seed}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        xp, yp = z["x"], z["y"]
        tr_idx = np.split(z["tr"], np.cumsum(z["tr_len"])[:-1])
        te_idx = np.split(z["te"], np.cumsum(z["te_len"])[:-1])
    else:
        leaf_dir = cfg.get("femnist_dir") or os.path.join(root, "femnist", "data")
        if os.path.isdir(os.path.join(leaf_dir, "train")):
            raw = _femnist_leaf(leaf_dir)
        elif os.path.exists(os.path.join(root, "fed_emnist_train.h5")):
            raw = _femnist_tff(root)
        elif cfg.get("allow_synthetic_writers", False):
            return _femnist_synthetic(cfg, seed)
        else:
            raise FileNotFoundError("FEMNIST not found: provide LEAF json under <root>/femnist/data/{train,test} "
                                    "or TFF fed_emnist_{train,test}.h5 under <root> (see README).")
        users = sorted(set(raw["train"]) & set(raw["test"]))
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(len(users), size=min(n_writers, len(users)), replace=False).tolist())
        xs, ys, tr_idx, te_idx, off = [], [], [], [], 0
        for j in chosen:
            u = users[j]
            for split, lst in (("train", tr_idx), ("test", te_idx)):
                x, y = raw[split][u]
                xs.append(x)
                ys.append(y)
                lst.append(np.arange(off, off + len(y), dtype=np.int64))
                off += len(y)
        xp, yp = np.concatenate(xs), np.concatenate(ys)
        os.makedirs(root, exist_ok=True)
        np.savez_compressed(cache, x=xp, y=yp, tr=np.concatenate(tr_idx), te=np.concatenate(te_idx),
                            tr_len=np.array([len(a) for a in tr_idx]), te_len=np.array([len(a) for a in te_idx]))
    all_te = np.concatenate(te_idx)
    x_pool, x_test = _normalise(xp, xp[all_te])
    y_pool = torch.from_numpy(yp.astype(np.int64))
    # Global validation set for hyper-parameter selection (OD-D4): a class-stratified, seeded hold-out
    # from the union of the writers' TRAIN splits; the writers' natural test splits stay untouched.
    x_val = y_val = None
    val_size = int(cfg.get("val_size", 0) or 0)
    if val_size > 0:
        all_tr = np.concatenate(tr_idx)
        _, val_rel = holdout_val(yp[all_tr].astype(np.int64), val_size, seed)
        val_abs = all_tr[val_rel]
        drop = np.zeros(len(yp), dtype=bool)
        drop[val_abs] = True
        tr_idx = [a[~drop[a]] for a in tr_idx]
        small = [k for k, a in enumerate(tr_idx) if len(a) < 5]
        if small:
            raise ValueError(f"val_size={val_size} leaves {len(small)} writer(s) with <5 training samples; "
                             "lower data.val_size")
        x_val, y_val = x_pool[torch.from_numpy(val_abs)], y_pool[torch.from_numpy(val_abs)]
    return FederatedData("femnist", x_pool, y_pool, tr_idx, te_idx, x_test, y_pool[torch.from_numpy(all_te)],
                         62, 1, False, x_val=x_val, y_val=y_val)


def _femnist_synthetic(cfg: Dict[str, Any], seed: int) -> FederatedData:
    import torchvision
    print("[WARN] FEMNIST natural writer partition unavailable: using EMNIST-byclass with a SYNTHETIC "
          "Dirichlet writer partition. Do NOT report these numbers as FEMNIST.", flush=True)
    tr = torchvision.datasets.EMNIST(cfg["root"], split="byclass", train=True, download=True)
    te = torchvision.datasets.EMNIST(cfg["root"], split="byclass", train=False, download=True)
    n = int(cfg.get("femnist_writers", 500))
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(tr.targets), size=n * 226, replace=False))  # ~LEAF mean samples/writer
    y = tr.targets.numpy()[sub].astype(np.int64)
    parts = dirichlet_partition(y, n, float(cfg.get("alpha", 0.3)), seed, min_size=10)
    tr_idx, te_idx = split_local(parts, float(cfg.get("local_test_frac", 0.2)), seed)
    x = tr.data.numpy()[sub].transpose(0, 2, 1)  # torchvision EMNIST images are transposed
    xt = te.data.numpy().transpose(0, 2, 1)
    xp, xtt = _normalise(x, xt)
    return FederatedData("femnist_synthetic", xp, torch.from_numpy(y), tr_idx, te_idx, xtt,
                         te.targets.long(), 62, 1, False)


def load_federated(cfg: Dict[str, Any], seed: int) -> FederatedData:
    d = cfg
    ds = d["dataset"].lower()
    dseed = int(d["data_seed"]) if d.get("data_seed") is not None else seed
    if ds in ("cifar10", "cifar100"):
        fd = load_cifar(ds, d["root"], int(d["num_clients"]), float(d["alpha"]), float(d["local_test_frac"]),
                        dseed, int(d.get("min_size", 10)), int(d.get("val_size", 0) or 0))
    elif ds == "bloodmnist":
        fd = load_bloodmnist(d["root"], int(d["num_clients"]), float(d["alpha"]), float(d["local_test_frac"]),
                             dseed, int(d.get("min_size", 10)), int(d.get("image_size", 28)))
    elif ds == "femnist":
        fd = load_femnist(d, dseed)
    else:
        raise ValueError(f"unknown dataset {ds!r}")
    if d.get("augment") is not None:
        fd.augment = bool(d["augment"])
    return fd
