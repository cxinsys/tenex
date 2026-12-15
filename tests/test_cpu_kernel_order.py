"""The CPU TE kernel gives every pair the same bits whatever the order and grouping of the pairs (the target-only
histograms are reused within a run of pairs of one target), on the dense and the sorted (large bin space) paths."""
import numpy as np
import pytest
import torch

from tenex.kernels.cpu_kernel import _load_module


def _bins(seed, n, T, kernels, top):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, top, size=n).astype(np.int32)
    x = np.stack([rng.integers(0, s, size=(T, kernels)) for s in sizes]).astype(np.int16)
    sizes = (x.reshape(n, -1).max(axis=1) + 1).astype(np.int32)
    return torch.from_numpy(x), torch.from_numpy(sizes)


@pytest.mark.parametrize('seed,n,T,kernels,top', [(0, 9, 120, 1, 12), (1, 7, 90, 3, 20), (2, 4, 400, 1, 140)])
@pytest.mark.parametrize('libm_log2', [False, True])
def test_pair_values_do_not_depend_on_the_pair_order(seed, n, T, kernels, top, libm_log2):
    module = _load_module()
    x, sizes = _bins(seed, n, T, kernels, top)
    pairs = np.array([(t, s) for t in range(n) for s in range(n) if s != t], dtype=np.int64)
    reference = module.compute_pairfree(x, sizes, 2, 0, -1, libm_log2=libm_log2)
    order = np.random.default_rng(seed).permutation(len(pairs))
    shuffled = module.compute(x, torch.from_numpy(pairs[order]), sizes, 2, libm_log2=libm_log2)
    assert torch.equal(shuffled.view(torch.int32), reference[torch.from_numpy(order)].view(torch.int32))
    single = torch.cat([module.compute(x, torch.from_numpy(pairs[i:i + 1]), sizes, 2, libm_log2=libm_log2)
                        for i in range(len(pairs))])
    assert torch.equal(single.view(torch.int32), reference.view(torch.int32))
    original = torch.get_num_threads()
    try:
        for threads in (1, 3):
            torch.set_num_threads(threads)
            again = module.compute_pairfree(x, sizes, 2, 0, -1, libm_log2=libm_log2)
            assert torch.equal(again.view(torch.int32), reference.view(torch.int32))
    finally:
        torch.set_num_threads(original)
