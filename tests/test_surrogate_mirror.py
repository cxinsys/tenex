"""Tests for the mirrored-window surrogate (``shuffle_method='mirror'``)."""

import numpy as np
import pytest
import torch

from tenex.inference.surrogate_testing import _shift_gather
from tenex.inference.surrogate_testing import _shift_index
from tenex.inference.surrogate_testing import _shift_offsets

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def test_mirror_perm_has_no_jump_and_stays_in_range():
    T = 200
    offsets = _shift_offsets(3, 50, T, True, 1)[0]
    perm = _shift_index(offsets, T, True).numpy()
    assert perm.min() >= 0 and perm.max() < T
    # consecutive indices differ by at most one time point (0 at a reflection)
    assert np.abs(np.diff(perm, axis=1)).max() <= 1
    # windows differ from the original alignment
    assert not np.any(np.all(perm == np.arange(T)[None, :], axis=1))


@cuda
def test_mirror_shift_gpu_matches_perm():
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.integers(0, 6, (4, 300, 1)).astype(np.int32)).cuda()
    offsets = _shift_offsets(9, 4, 300, True, 1)[0]
    y = _shift_gather(x, offsets.cuda(), True)
    perm = _shift_index(offsets, 300, True).cuda()
    for i in range(4):
        assert torch.equal(y[i, :, 0], x[i, perm[i], 0])


def test_shift_gather_in_blocks_matches_full_gather():
    rng = np.random.default_rng(3)
    x = torch.from_numpy(rng.integers(0, 6, (37, 120, 1)).astype(np.int8))
    s = torch.from_numpy(rng.integers(12, 228, 37))
    for mirror in (True, False):
        full = torch.gather(x, 1, _shift_index(s, 120, mirror)[:, :, None])
        # an index budget of three rows forces 13 blocks
        blocks = _shift_gather(x, s, mirror, max_index_bytes=3 * 8 * 120)
        assert torch.equal(full, blocks)


def test_shift_index_in_place_is_the_shift():
    # the index of a block is made in one buffer: the same values as (t + s) mod T and the mirrored window
    rng = np.random.default_rng(4)
    for T in (1, 2, 3, 7, 10, 997):
        t = torch.arange(T)
        s = torch.from_numpy(rng.integers(0, 2 * T, 9))
        circular = (t[None, :] + s[:, None]) % T
        mirrored = (t[None, :] + s[:, None]) % (2 * T)
        mirrored = torch.where(mirrored < T, mirrored, 2 * T - 1 - mirrored)
        buffer = torch.full((12, T), -1, dtype=torch.int64)
        assert torch.equal(_shift_index(s, T, False), circular)
        assert torch.equal(_shift_index(s, T, True), mirrored)
        assert torch.equal(_shift_index(s, T, True, buffer), mirrored)
        assert torch.equal(buffer.reshape(-1)[:9 * T].view(9, T), mirrored)
        x = torch.from_numpy(rng.integers(0, 6, (9, T, 2)).astype(np.int16))
        out = torch.empty_like(x)
        for mirror, index in ((False, circular), (True, mirrored)):
            expected = torch.gather(x, 1, index[:, :, None].expand(-1, -1, 2))
            assert torch.equal(_shift_gather(x, s, mirror, max_index_bytes=2 * 8 * T * 2, out=out,
                                             index=torch.empty((2, T), dtype=torch.int64)), expected)
            assert torch.equal(out, expected)
