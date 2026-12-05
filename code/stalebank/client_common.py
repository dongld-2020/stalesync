"""Backend-agnostic client procedure (spec "Client k"): local training is delegated to a ``Task``;
this module handles the sparse delta, error feedback and the current/lagged quality signal.

A ``Task`` (torch: ``stalebank.client.TorchTask``; numpy: ``proto.numpy_task.NumpyTask``) provides:

* ``num_clients``, ``segments``, ``num_samples(k)``, ``local_steps(k)``
* ``init_weights(seed) -> flat``
* ``local_train(k, w, seed, prox_mu) -> (delta_flat, mean_train_loss)``
  (E epochs of SGD from w; delta = w_k - w)
* ``evaluate(w, split="test"|"val") -> {"acc": .., "loss": ..}`` on the global test / validation set
  (``has_val`` tells whether a held-out validation set exists)
* ``evaluate_clients(w) -> np.ndarray`` of per-client local-test accuracies (nan if none)
* ``probe_gradient(w) -> flat`` full-batch gradient of F on the fixed probe set
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol

import numpy as np

from .backend import Array
from .sparsify import Segment, Sparsifier, SparseVector


class Task(Protocol):
    num_clients: int
    segments: List[Segment]

    def num_samples(self, k: int) -> int: ...
    def local_steps(self, k: int) -> int: ...
    def init_weights(self, seed: int) -> Array: ...
    def local_train(self, k: int, w: Array, seed: int, prox_mu: float = 0.0) -> tuple: ...
    def evaluate(self, w: Array, split: str = "test") -> dict: ...
    def evaluate_clients(self, w: Array) -> np.ndarray: ...
    def probe_gradient(self, w: Array) -> Array: ...


@dataclass
class ClientState:
    residual: Optional[Array] = None   # EF memory e_k
    last_loss: Optional[float] = None  # L_k of the previous *successful* participation
    participations: int = 0            # successful participations
    dispatches: int = 0                # all dispatches (used for seeding)
    held_version: Optional[int] = None  # version of the public model the client holds (downlink "sync")


@dataclass
class ClientResult:
    client_id: int
    delta: SparseVector
    loss: float                 # L_k of this run ("current")
    lagged_loss: Optional[float]  # L_k^{prev} (None on first participation)
    num_samples: int
    new_state: ClientState


def participation_seed(seed: int, client_id: int, dispatch_idx: int) -> int:
    """Seed of one local run; depends only on (run seed, client, dispatch count), not on event
    order, so different strategies see identical client randomness."""
    return int(np.random.SeedSequence([int(seed), int(client_id), int(dispatch_idx)]).generate_state(1)[0])


class ClientRuntime:
    def __init__(self, task: Task, sparsifier: Sparsifier, run_seed: int, prox_mu: float = 0.0) -> None:
        self.task = task
        self.sparsifier = sparsifier
        self.run_seed = run_seed
        self.prox_mu = prox_mu

    def run(self, k: int, w: Array, state: ClientState) -> ClientResult:
        seed = participation_seed(self.run_seed, k, state.dispatches)
        delta, loss = self.task.local_train(k, w, seed, self.prox_mu)
        sv, new_res = self.sparsifier.compress(delta, state.residual, seed=seed + 7919)
        new_state = ClientState(
            residual=new_res if self.sparsifier.error_feedback else None,
            last_loss=float(loss),
            participations=state.participations + 1,
            dispatches=state.dispatches + 1,
            held_version=state.held_version,
        )
        return ClientResult(client_id=k, delta=sv, loss=float(loss), lagged_loss=state.last_loss,
                            num_samples=self.task.num_samples(k), new_state=new_state)
