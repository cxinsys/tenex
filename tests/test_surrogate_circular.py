from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Tests for the circular-shift surrogate (``shuffle_method='circular'``)."""

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference.surrogate_testing import _shift_gather
from tenex.inference.surrogate_testing import _shift_index
from tenex.inference.surrogate_testing import _shift_offsets

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def _step_series(n, T, seg, rng, noise=0.3):
    """Independent, strongly autocorrelated (piecewise-constant) series."""
    X = np.zeros((n, T), np.float32)
    for i in range(n):
        levels = rng.normal(0, 1, T // seg + 1)
        X[i] = np.repeat(levels, seg)[:T] + noise * rng.normal(0, 1, T)
    return X


@cuda
def test_circular_perm_is_rotation():
    offsets = _shift_offsets(3, 5, 100, False, 1)[0]
    perm = _shift_index(offsets.cuda(), 100, False).cpu().numpy()
    for row in perm:
        s = row[0]
        assert 10 <= s <= 90                       # offset in [g, T - g], g = ceil(0.1 T)
        np.testing.assert_array_equal(row, (np.arange(100) + s) % 100)


@cuda
def test_circular_shift_preserves_marginals():
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.integers(0, 6, (4, 500, 1)).astype(np.int32)).cuda()
    y = _shift_gather(x, _shift_offsets(1, 4, 500, False, 1)[0].cuda(), False)
    for i in range(4):
        assert torch.equal(torch.sort(x[i, :, 0]).values, torch.sort(y[i, :, 0]).values)


@cuda
def test_circular_fewer_false_positives_than_block_on_autocorrelated_null():
    rng = np.random.default_rng(2)
    X = _step_series(30, 1000, 20, rng)            # independent: every edge is false
    names = np.array([f'g{i}' for i in range(30)])
    res = _TransferEntropyEngine(data=X, variable_names=names).compute(
        accelerator='cuda', devices=0)
    n_edges = {}
    for meth in ('block', 'circular'):
        st = _NetWeaver(res, fdr=0.05).infer(
            'surrogate_test', n_surrogates=200, shuffle_method=meth, seed=7)
        n_edges[meth] = len(st.grn.source)
    assert n_edges['circular'] <= n_edges['block']


def test_invalid_shuffle_method_rejected():
    X = np.random.default_rng(0).normal(size=(3, 50)).astype(np.float32)
    names = np.array(['a', 'b', 'c'])
    nw = _NetWeaver(_TransferEntropyEngine(X, names, accelerator='cpu').compute())
    with pytest.raises(ValueError, match='circular'):
        nw.infer('surrogate_test', shuffle_method='bogus')
