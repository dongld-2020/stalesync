"""Label-Dirichlet partitioning and per-client local train/test splits (numpy only, seeded)."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int,
                        min_size: int = 10, max_retries: int = 1000) -> List[np.ndarray]:
    """Per-class Dirichlet split (Hsu et al. 2019): for each class c draw p_c ~ Dir(alpha * 1_N) and
    split the (shuffled) indices of class c by p_c. Resample everything until every client holds at
    least ``min_size`` samples (OD-D1: plain per-class Dirichlet + min-size rejection; no balancing
    trick). Returns a list of sorted index arrays.
    """
    labels = np.asarray(labels).reshape(-1)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    for _ in range(max_retries):
        parts: List[List[np.ndarray]] = [[] for _ in range(num_clients)]
        for c in classes:
            idx_c = np.flatnonzero(labels == c)
            rng.shuffle(idx_c)
            p = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(p) * len(idx_c)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx_c, cuts)):
                parts[k].append(chunk)
        out = [np.sort(np.concatenate(p)) if p else np.zeros(0, dtype=np.int64) for p in parts]
        if min(len(o) for o in out) >= min_size:
            return [o.astype(np.int64) for o in out]
    raise RuntimeError(f"could not reach min_size={min_size} after {max_retries} retries "
                       f"(alpha={alpha}, N={num_clients}); lower min_size")


def split_local(client_idx: Sequence[np.ndarray], test_frac: float, seed: int,
                min_test: int = 1) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Per-client random train/test split used for client-level metrics (OD-D2: the local test split
    is carved out of the client's own data, so it follows the client's label distribution)."""
    rng = np.random.default_rng(seed + 7919)
    tr, te = [], []
    for idx in client_idx:
        idx = np.array(idx, copy=True)
        rng.shuffle(idx)
        n_te = max(min_test, int(round(test_frac * len(idx)))) if test_frac > 0 else 0
        n_te = min(n_te, max(len(idx) - 1, 0))
        te.append(np.sort(idx[:n_te]))
        tr.append(np.sort(idx[n_te:]))
    return tr, te
