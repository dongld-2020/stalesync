"""Top-K per tensor: selection, byte accounting (int32 / int64 indices, fp32 values), error feedback."""
import math

import numpy as np
import pytest

from stalebank.backend import NumpyOps
from stalebank.sparsify import (ByteModel, Sparsifier, expected_upload_bytes, k_for, make_segments,
                                topk_per_tensor, total_numel)

OPS = NumpyOps()
SEGS = make_segments([("conv.weight", 1000), ("conv.bias", 7), ("fc.weight", 250), ("fc.bias", 1)])


def rand(n, seed=0):
    return np.random.default_rng(seed).normal(size=n)


@pytest.mark.parametrize("frac", [0.05, 0.1, 0.2, 0.35, 0.5])
def test_per_tensor_counts_and_values(frac):
    x = rand(total_numel(SEGS))
    sv = topk_per_tensor(x, SEGS, frac, OPS, ByteModel())
    assert sv.counts == [max(1, math.ceil(frac * s.numel)) for s in SEGS]
    dense = sv.to_dense(OPS)
    for s in SEGS:
        seg, dseg = x[s.offset:s.offset + s.numel], dense[s.offset:s.offset + s.numel]
        kept = np.flatnonzero(dseg)
        assert len(kept) == k_for(s.numel, frac)
        np.testing.assert_array_equal(dseg[kept], seg[kept])  # values and signs preserved
        # every kept |value| >= every dropped |value| within the same tensor
        dropped = np.setdiff1d(np.arange(s.numel), kept)
        if len(dropped):
            assert np.abs(seg[kept]).min() >= np.abs(seg[dropped]).max()


def test_byte_accounting_int32_int64():
    x = rand(total_numel(SEGS), 1)
    counts = [k_for(s.numel, 0.1) for s in SEGS]  # [100, 1, 25, 1]
    assert counts == [100, 1, 25, 1]
    nnz = sum(counts)
    assert topk_per_tensor(x, SEGS, 0.1, OPS, ByteModel(index_bytes=4)).nbytes == nnz * 8
    assert topk_per_tensor(x, SEGS, 0.1, OPS, ByteModel(index_bytes=8)).nbytes == nnz * 12
    bm = ByteModel(index_bytes=4, header_bytes_per_tensor=4, meta_bytes=16)
    assert topk_per_tensor(x, SEGS, 0.1, OPS, bm).nbytes == nnz * 8 + 4 * len(SEGS) + 16
    # K = 100 % is sent dense: fp32 values only, no indices
    sv = topk_per_tensor(x, SEGS, 1.0, OPS, ByteModel(index_bytes=8))
    assert sv.is_dense and sv.nbytes == 4 * total_numel(SEGS)
    # expected bytes (used by the simulator before training) match actual
    for f in (0.05, 0.2, 1.0):
        assert expected_upload_bytes(SEGS, f, ByteModel()) == topk_per_tensor(x, SEGS, f, OPS, ByteModel()).nbytes


def test_error_feedback_invariant():
    sp = Sparsifier(SEGS, 0.1, OPS, ByteModel(), error_feedback=True)
    res = None
    total_in, total_sent = np.zeros(total_numel(SEGS)), np.zeros(total_numel(SEGS))
    for t in range(20):
        d = rand(total_numel(SEGS), 10 + t)
        prev = np.zeros_like(d) if res is None else res
        sv, res = sp.compress(d, res)
        S = sv.to_dense(OPS)
        np.testing.assert_allclose(S + res, d + prev, atol=1e-12)  # e_new = (Delta + e) - S
        total_in += d
        total_sent += S
    np.testing.assert_allclose(total_sent + res, total_in, atol=1e-10)  # nothing is lost


def test_no_ef_has_no_residual():
    sp = Sparsifier(SEGS, 0.1, OPS, ByteModel(), error_feedback=False)
    sv, res = sp.compress(rand(total_numel(SEGS)), None)
    assert res is None and sv.nnz == 127
