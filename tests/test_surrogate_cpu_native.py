from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""The pooled surrogate test with the default shifts (the window of the mirrored series) on the CPU runs natively
without the store of the surrogate values: the moments, p-values and edges of the established loop bit for bit, with
one tile or several."""
import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference import NetWeaver
from tenex.inference import surrogate_testing as st


def _result(seed, n, T, sources=None):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.8, 2.0, size=(n, T))
    x[rng.random((n, T)) < 0.5] = 0
    for k in range(n // 3):
        x[k + 1, 1:] = 0.6 * x[k, :-1] + 0.4 * x[k + 1, 1:]
    names = np.array([f"g{i}" for i in range(n)])
    src = None if sources is None else names[:sources]
    return _TransferEntropyEngine(x.astype(np.float32), names, sources=src, accelerator='cpu').compute()


def _same(a, b):
    for name in ('mean_surrogate_te', 'std_surrogate_te', 'effective_te', 'p_values', 'observed_te'):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x.view(np.uint32), y.view(np.uint32)), name
    assert np.array_equal(a.grn.source, b.grn.source) and np.array_equal(a.grn.target, b.grn.target)
    assert np.array_equal(np.asarray(a.grn.edge_scores).view(np.uint32), np.asarray(b.grn.edge_scores).view(np.uint32))


@pytest.mark.parametrize('seed,n,T,sources,S,options', [
    (0, 12, 150, None, 10, {}),
    (1, 15, 220, 4, 12, {'min_distinct': 3}),
    (2, 10, 120, None, 5, {'n_strata': 3}),
    (3, 9, 300, None, 8, {'strata_key': np.linspace(0, 1, 9)}),
    # thousands of pooled values in each stratum (the rank tables have many buckets) and the distinct-value test at
    # its bounds: all S values distinct required, or one
    (5, 60, 160, None, 12, {'min_distinct': 12}),
    (6, 56, 140, 9, 10, {'n_strata': 1, 'min_distinct': 1}),
])
@pytest.mark.parametrize('tiles', ['one', 'several'])
@pytest.mark.slow
def test_native_cpu_pooled_equals_the_loop(monkeypatch, hooks, seed, n, T, sources, S, options, tiles):
    result = _result(seed, n, T, sources)
    kwargs = dict(n_surrogates=S, fdr=0.2, **options)
    hooks(surrogate_cpu='python')
    reference = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    hooks(surrogate_cpu=None)
    if tiles == 'several':
        # the host memory of the other arrays of the test and of tiles of 23 pairs (4 S + 20 bytes each)
        tested = (n if sources is None else sources) * (n - 1)
        held = 8 * n * T + 12 * n * n + 9 * tested
        monkeypatch.setattr(st, '_available_host_bytes', lambda: held + 23 * (4 * S + 20))
    calls = []
    from tenex.kernels import cpu_kernel
    module = cpu_kernel._load_module()

    class Spy:
        def __getattr__(self, name):
            return getattr(module, name)

        def surrogate_pooled(self, *args, **kwargs):
            calls.append(args[-1])
            return module.surrogate_pooled(*args, **kwargs)

    monkeypatch.setattr(cpu_kernel, '_load_module', lambda: Spy())
    native = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    assert len(calls) == 1 and (calls[0] == 23 if tiles == 'several' else calls[0] >= n * (n - 1))
    _same(reference, native)


@pytest.mark.parametrize('tile', [1, 7, 23])
def test_native_cpu_tile_bytes_switch(monkeypatch, hooks, tile):
    # Tiles of `tile` pairs set by the hook surrogate_cpu_tile_bytes (110 pairs: several tiles, the last one partial)
    # give the bits of one tile and of the loop.
    S = 6
    result = _result(4, 11, 180)
    kwargs = dict(n_surrogates=S, fdr=0.2)
    hooks(surrogate_cpu_tile_bytes=None, surrogate_cpu='python')
    loop = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    hooks(surrogate_cpu=None)
    from tenex.kernels import cpu_kernel
    module = cpu_kernel._load_module()
    calls = []

    class Spy:
        def __getattr__(self, name):
            return getattr(module, name)

        def surrogate_pooled(self, *args, **kwargs):
            calls.append(args[-1])
            return module.surrogate_pooled(*args, **kwargs)

    monkeypatch.setattr(cpu_kernel, '_load_module', lambda: Spy())
    one = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    hooks(surrogate_cpu_tile_bytes=4 * S * tile)
    tiled = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    assert len(calls) == 2 and calls[0] >= 110 and calls[1] == tile
    _same(loop, one)
    _same(one, tiled)


@pytest.mark.parametrize('n,n_strata,sources', [(7, 4, None), (40, 4, None), (33, 5, 6), (300, 3, None), (257, 4, 20)])
def test_edges_of_the_mask_equal_the_edges_of_the_pairs(n, n_strata, sources):
    # The native path takes the strata edges from the mask (no pair indices): the same float64 values.
    rng = np.random.default_rng(n)
    key = np.round(rng.random(n), 2)                     # ties among the keys
    if sources is None:
        mask = ~np.eye(n, dtype=bool)
    else:
        mask = np.zeros((n, n), dtype=bool)
        mask[:sources] = True
        np.fill_diagonal(mask, False)
    src, tgt = np.divmod(np.flatnonzero(mask), n)
    expected = st._strata_edges(key, src, tgt, n_strata)
    got = st._strata_edges_of_mask(key, mask, n_strata)
    assert got.dtype == expected.dtype and got.tobytes() == expected.tobytes()


def test_native_cpu_pooled_with_several_stratum_groups(hooks):
    # More than 2^20 standardized pairs in 4 strata: the second sweep counts the strata in two groups.
    result = _result(7, 1030, 40)
    kwargs = dict(n_surrogates=4, fdr=0.2, n_strata=4, min_distinct=1)
    hooks(surrogate_cpu='python')
    reference = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    hooks(surrogate_cpu=None)
    native = NetWeaver(result, fdr=0.2).infer('surrogate_test', devices='cpu', **kwargs)
    assert np.count_nonzero(native.p_values < 1) > (1 << 20)
    _same(reference, native)
