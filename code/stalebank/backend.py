"""Minimal array-backend abstraction so that the *same* server / sparsifier / simulator code runs on
numpy (reference prototype + unit tests, no GPU) and on torch (real experiments).

Only flat 1-D float vectors are manipulated by the server; every model is viewed as one flat
vector plus a list of ``Segment`` s (one per tensor) -- see ``sparsify.Segment``.
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np

Array = Any  # np.ndarray or torch.Tensor


class ArrayOps(Protocol):
    name: str

    def zeros(self, n: int) -> Array: ...
    def copy(self, x: Array) -> Array: ...
    def abs(self, x: Array) -> Array: ...
    def topk_abs_indices(self, x: Array, k: int) -> Array: ...
    def arange_like_index(self, n: int) -> Array: ...
    def cat(self, xs: Sequence[Array]) -> Array: ...
    def dot(self, x: Array, y: Array) -> float: ...
    def norm(self, x: Array) -> float: ...
    def all_finite(self, x: Array) -> bool: ...
    def to_numpy(self, x: Array) -> np.ndarray: ...
    def from_numpy(self, x: np.ndarray) -> Array: ...
    def index_array(self, x: np.ndarray) -> Array: ...
    def sqrt(self, x: Array) -> Array: ...
    def maximum(self, x: Array, y: Array) -> Array: ...
    def to_host(self, x: Array) -> Array: ...
    def to_device(self, x: Array) -> Array: ...
    def floor(self, x: Array) -> Array: ...
    def uniform(self, n: int, seed: int) -> Array: ...


class NumpyOps:
    """numpy backend. ``dtype`` float64 by default so unit-test equalities are tight."""

    name = "numpy"

    def __init__(self, dtype: Any = np.float64) -> None:
        self.dtype = dtype

    def zeros(self, n: int) -> np.ndarray:
        return np.zeros(n, dtype=self.dtype)

    def copy(self, x: np.ndarray) -> np.ndarray:
        return np.array(x, copy=True)

    def abs(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def topk_abs_indices(self, x: np.ndarray, k: int) -> np.ndarray:
        n = x.shape[0]
        if k >= n:
            return np.arange(n, dtype=np.int64)
        # argpartition is deterministic for a given input; result sorted for reproducibility
        idx = np.argpartition(-np.abs(x), k - 1)[:k]
        return np.sort(idx).astype(np.int64)

    def arange_like_index(self, n: int) -> np.ndarray:
        return np.arange(n, dtype=np.int64)

    def cat(self, xs: Sequence[np.ndarray]) -> np.ndarray:
        return np.concatenate(list(xs)) if len(xs) else np.zeros(0, dtype=self.dtype)

    def dot(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.dot(x, y))

    def norm(self, x: np.ndarray) -> float:
        return float(np.linalg.norm(x))

    def all_finite(self, x: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(x)))

    def to_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x)

    def from_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=self.dtype)

    def index_array(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.int64)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(x)

    def maximum(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.maximum(x, y)

    def to_host(self, x: np.ndarray) -> np.ndarray:
        return x

    def to_device(self, x: np.ndarray) -> np.ndarray:
        return x

    def floor(self, x: np.ndarray) -> np.ndarray:
        return np.floor(x)

    def uniform(self, n: int, seed: int) -> np.ndarray:
        """U[0,1) vector from its own seeded stream (stochastic quantisation)."""
        return np.random.default_rng(int(seed)).random(n).astype(self.dtype)


class TorchOps:
    """torch backend (float32 on ``device``). torch is imported lazily."""

    name = "torch"

    def __init__(self, device: str = "cuda", dtype: Any = None) -> None:
        import torch  # noqa: WPS433 (lazy import on purpose)

        self.torch = torch
        self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else torch.float32

    def zeros(self, n: int):
        return self.torch.zeros(n, dtype=self.dtype, device=self.device)

    def copy(self, x):
        return x.detach().clone()

    def abs(self, x):
        return x.abs()

    def topk_abs_indices(self, x, k: int):
        n = x.shape[0]
        if k >= n:
            return self.torch.arange(n, device=x.device, dtype=self.torch.int64)
        idx = self.torch.topk(x.abs(), k, sorted=False).indices
        return self.torch.sort(idx).values

    def arange_like_index(self, n: int):
        return self.torch.arange(n, device=self.device, dtype=self.torch.int64)

    def cat(self, xs):
        return self.torch.cat(list(xs)) if len(xs) else self.zeros(0)

    def dot(self, x, y) -> float:
        return float(self.torch.dot(x.double(), y.double()).item())

    def norm(self, x) -> float:
        return float(self.torch.linalg.vector_norm(x.double()).item())

    def all_finite(self, x) -> bool:
        return bool(self.torch.isfinite(x).all().item())

    def to_numpy(self, x) -> np.ndarray:
        return x.detach().cpu().numpy()

    def from_numpy(self, x: np.ndarray):
        return self.torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def index_array(self, x: np.ndarray):
        return self.torch.as_tensor(x, dtype=self.torch.int64, device=self.device)

    def sqrt(self, x):
        return self.torch.sqrt(x)

    def maximum(self, x, y):
        return self.torch.maximum(x, y)

    def to_host(self, x):
        """Move a (large) server-side cache tensor to pinned host memory (CA2FL caches)."""
        return x.detach().to("cpu", non_blocking=False)

    def to_device(self, x):
        return x.to(self.device, non_blocking=True)

    def floor(self, x):
        return self.torch.floor(x)

    def uniform(self, n: int, seed: int):
        g = self.torch.Generator(device=self.device)
        g.manual_seed(int(seed) % (2 ** 63 - 1))
        return self.torch.rand(n, generator=g, device=self.device, dtype=self.dtype)


def cosine(ops: ArrayOps, x: Array, y: Array, eps: float = 1e-12) -> float:
    nx, ny = ops.norm(x), ops.norm(y)
    if nx < eps or ny < eps:
        return float("nan")
    return ops.dot(x, y) / (nx * ny)
