"""Per-tensor top-K sparsification, byte accounting and error feedback (spec, Client step 3).

A model is a flat vector partitioned into ``Segment`` s (one per parameter tensor / float buffer).
``topk_per_tensor`` keeps, in *each* segment, the k_i = max(1, ceil(K * n_i)) entries of largest
magnitude with their sign (OD-S1: ceil rounding). K >= 1 (100 %) means "dense": no indices are
sent and the upload costs 4 bytes per parameter.

Byte accounting (OD-S2): sparse upload = sum_i k_i * (value_bytes + index_bytes); index_bytes is 4
(int32 per-tensor local index) or 8 (int64); value_bytes = 4 (fp32). Optional fixed per-tensor
header and per-message metadata bytes (default 0) can be configured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

from .backend import Array, ArrayOps


@dataclass(frozen=True)
class Segment:
    name: str
    offset: int
    numel: int


def make_segments(named_sizes: Sequence[Tuple[str, int]]) -> List[Segment]:
    segs, off = [], 0
    for name, n in named_sizes:
        segs.append(Segment(name, off, int(n)))
        off += int(n)
    return segs


def total_numel(segments: Sequence[Segment]) -> int:
    return segments[-1].offset + segments[-1].numel if segments else 0


@dataclass
class ByteModel:
    value_bytes: int = 4
    index_bytes: int = 4  # 4 = int32, 8 = int64
    header_bytes_per_tensor: int = 0
    meta_bytes: int = 0  # loss, version, ... per message

    def sparse_bytes(self, counts: Sequence[int]) -> int:
        return int(sum(c * (self.value_bytes + self.index_bytes) + self.header_bytes_per_tensor for c in counts)
                   + self.meta_bytes)

    def dense_bytes(self, numel: int) -> int:
        return int(numel * self.value_bytes + self.meta_bytes)


@dataclass
class SparseVector:
    """Either dense (``dense`` set) or sparse (global flat ``idx`` + ``vals``)."""

    numel: int
    counts: List[int]
    nbytes: int
    dense: Optional[Array] = None
    idx: Optional[Array] = None
    vals: Optional[Array] = None

    @property
    def is_dense(self) -> bool:
        return self.dense is not None

    @property
    def nnz(self) -> int:
        return int(sum(self.counts))

    def add_to(self, dst: Array, coeff: float = 1.0) -> Array:
        """dst += coeff * self (in place, returns dst). Indices within one vector are unique."""
        if self.dense is not None:
            dst += coeff * self.dense
        else:
            dst[self.idx] += coeff * self.vals
        return dst

    def to_dense(self, ops: ArrayOps) -> Array:
        if self.dense is not None:
            return self.dense
        out = ops.zeros(self.numel)
        out[self.idx] = self.vals
        return out


def k_for(numel: int, frac: float) -> int:
    if frac >= 1.0:
        return numel
    if frac <= 0.0:
        raise ValueError("top-K fraction must be > 0")
    return max(1, min(numel, int(math.ceil(frac * numel))))


def expected_upload_bytes(segments: Sequence[Segment], frac: float, bm: ByteModel) -> int:
    """Upload size known *before* training (used by the simulator for durations)."""
    n = total_numel(segments)
    if frac >= 1.0:
        return bm.dense_bytes(n)
    return bm.sparse_bytes([k_for(s.numel, frac) for s in segments])


def topk_per_tensor(x: Array, segments: Sequence[Segment], frac: float, ops: ArrayOps,
                    bm: ByteModel) -> SparseVector:
    n = total_numel(segments)
    if frac >= 1.0:
        return SparseVector(numel=n, counts=[s.numel for s in segments], nbytes=bm.dense_bytes(n),
                            dense=x)
    idx_parts, val_parts, counts = [], [], []
    for s in segments:
        seg = x[s.offset:s.offset + s.numel]
        k = k_for(s.numel, frac)
        loc = ops.topk_abs_indices(seg, k)
        idx_parts.append(loc + s.offset)
        val_parts.append(seg[loc])
        counts.append(k)
    idx = ops.cat(idx_parts)
    vals = ops.cat(val_parts)
    return SparseVector(numel=n, counts=counts, nbytes=bm.sparse_bytes(counts), idx=idx, vals=vals)


def qsgd_bytes(segments: Sequence[Segment], bits: int) -> int:
    """b-bit scalar quantisation message: b bits per coordinate + (min, max) fp32 per tensor."""
    return int(sum((s.numel * bits + 7) // 8 + 8 for s in segments))


def qsgd_per_tensor(x: Array, segments: Sequence[Segment], bits: int, ops: ArrayOps, seed: int = 0,
                    stochastic: bool = False) -> Array:
    """b-bit uniform scalar quantiser per tensor (2^b levels between the tensor's min and max), the
    quantiser family of the QAFeL experiments ("b-bit" channels of FLSim). Default: deterministic
    nearest-level rounding, |Q(v)_j - v_j| <= (max - min) / (2 (2^b - 1)), which is contractive in
    practice (D-Q1). ``stochastic=True`` rounds up with probability equal to the fractional part
    (unbiased, QSGD-style) -- NOT contractive for large tensors at low b, so not used for the hidden
    state. Returns a dense vector."""
    if bits < 1:
        raise ValueError("bits must be >= 1")
    levels = float(2 ** bits - 1)
    u = ops.uniform(total_numel(segments), seed) if stochastic else None
    out = ops.zeros(total_numel(segments))
    for sg in segments:
        seg = x[sg.offset:sg.offset + sg.numel]
        lo, hi = float(seg.min()), float(seg.max())
        if hi <= lo:
            out[sg.offset:sg.offset + sg.numel] = seg
            continue
        y = (seg - lo) * (levels / (hi - lo))
        if stochastic:
            low = ops.floor(y)
            q = low + (u[sg.offset:sg.offset + sg.numel] < (y - low))
        else:
            q = ops.floor(y + 0.5)
        out[sg.offset:sg.offset + sg.numel] = lo + q * ((hi - lo) / levels)
    return out


@dataclass
class Sparsifier:
    """Client-side compressor with optional error feedback (EF).

    EF (spec): Delta <- Delta + e ; S = topK(Delta) ; e <- Delta - S.
    The residual is client state, returned (not mutated) so the simulator can commit it only if
    the upload actually arrives (OD-S3).
    """

    segments: List[Segment]
    frac: float
    ops: Any
    byte_model: ByteModel = field(default_factory=ByteModel)
    error_feedback: bool = False
    ef_offload: bool = False   # keep EF residuals in host RAM (torch only); numerically identical
    quant_bits: int = 0        # > 0: b-bit scalar-quantised upload instead of top-K (QAFeL; no EF)

    def compress(self, delta: Array, residual: Optional[Array],
                 seed: int = 0) -> Tuple[SparseVector, Optional[Array]]:
        if self.quant_bits > 0:
            q = qsgd_per_tensor(delta, self.segments, self.quant_bits, self.ops, seed)
            return SparseVector(numel=total_numel(self.segments), counts=[s.numel for s in self.segments],
                                nbytes=qsgd_bytes(self.segments, self.quant_bits), dense=q), None
        if self.error_feedback and self.frac < 1.0:
            if residual is not None and self.ef_offload and hasattr(residual, "to"):
                residual = residual.to(delta.device)
            acc = delta + residual if residual is not None else delta
            sv = topk_per_tensor(acc, self.segments, self.frac, self.ops, self.byte_model)
            new_res = self.ops.copy(acc)
            new_res[sv.idx] = 0.0  # acc - S
            if self.ef_offload and hasattr(new_res, "to"):
                new_res = new_res.to("cpu")
            return sv, new_res
        sv = topk_per_tensor(delta, self.segments, self.frac, self.ops, self.byte_model)
        return sv, None

    def expected_bytes(self) -> int:
        if self.quant_bits > 0:
            return qsgd_bytes(self.segments, self.quant_bits)
        return expected_upload_bytes(self.segments, self.frac, self.byte_model)
