from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""infer_network(method='point'): POINT (Julian Lee, 2025) on the histogram bins of the engine, and Gaussian POINT
on the continuous values."""
import numpy as np
import pytest
import torch

import tenex as tnx

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _chain(n=8, t=600, seed=1):
    """x1 drives x2 drives x3 (lag 1), x0 drives x4; the others are noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, t)).astype(np.float32)
    for (s, d) in ((1, 2), (2, 3), (0, 4)):
        x[d, 1:] = 0.9 * x[s, :-1] + 0.3 * rng.normal(size=t - 1)
    return x, np.asarray([f"g{i}" for i in range(n)])


def _edges(net):
    return sorted(zip(net.grn.source.tolist(), net.grn.target.tolist()))


def test_point_network_is_deterministic_and_finds_the_chain():
    x, names = _chain()
    engine = _TransferEntropyEngine(x, names, devices=[0])
    first = engine.infer_network(method='point', n_surrogates=50)
    again = engine.infer_network(method='point', n_surrogates=50)
    assert first.method == 'point' and first.point is not None
    assert _edges(first) == _edges(again)
    assert first.point.steps == again.point.steps
    edges = set(_edges(first))
    assert {('g1', 'g2'), ('g2', 'g3'), ('g0', 'g4')} <= edges


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("density", ["histogram", "gaussian"])
def test_point_network_does_not_depend_on_the_gpu_count(density):
    x, names = _chain()
    opts = dict(method='point', density=density, n_surrogates=30)
    one = _TransferEntropyEngine(x, names, devices=[0]).infer_network(**opts)
    two = _TransferEntropyEngine(x, names, devices=[0, 1]).infer_network(**opts)
    assert _edges(one) == _edges(two)


@pytest.mark.parametrize("n", [2, 7, 1024, 1025, 4097, 100003])
def test_point_bijection_rows_are_permutations_equal_on_device_and_host(n):
    """random_stream='bijection': Fisher-Yates rows up to 1,024 values, the keyed Feistel network above; every row is a
    permutation and the device gives the values of the host code."""
    from tenex.inference.point import native_module
    module = native_module()
    rows = 3 if n > 5000 else 17
    device = module.bij_perm(0x1234_5678_9ABC_DEF0, 11, rows, n, 8, 1024, 0).cpu().numpy()
    host = np.asarray(module.bij_perm_host(0x1234_5678_9ABC_DEF0, 11, rows, n, 8, 1024)).reshape(rows, n)
    np.testing.assert_array_equal(device, host)
    np.testing.assert_array_equal(np.sort(device, axis=1), np.broadcast_to(np.arange(n), (rows, n)))
    assert module.bij_dom(n, 8, 1024)[4] == (1 if n <= 1024 else 0)


def test_point_streams_find_the_chain_and_bijection_is_the_default():
    x, names = _chain()
    engine = _TransferEntropyEngine(x, names, devices=[0])
    default = engine.infer_network(method='point', n_surrogates=50)
    for stream in ('bijection', 'device', 'shared'):
        net = engine.infer_network(method='point', n_surrogates=50, random_stream=stream)
        assert {('g1', 'g2'), ('g2', 'g3'), ('g0', 'g4')} <= set(_edges(net)), stream
        assert net.point.random_stream == stream
        if stream == 'bijection':
            assert _edges(net) == _edges(default) and net.point.steps == default.point.steps
    with pytest.raises(ValueError, match="random_stream must be one of"):
        engine.infer_network(method='point', random_stream='other')


@pytest.mark.parametrize("test,stream", [("paper", "bijection"), ("max_statistic", "bijection"),
                                        ("paper", "device"), ("paper", "shared")])
def test_point_gaussian_finds_the_chain(test, stream):
    x, names = _chain()
    engine = _TransferEntropyEngine(x, names, devices=[0])
    opts = dict(density='gaussian', n_surrogates=30, test=test, random_stream=stream)
    first = engine.infer_network('point', **opts)
    again = engine.infer_network('point', **opts)
    assert first.density == 'gaussian'
    assert {('g1', 'g2'), ('g2', 'g3'), ('g0', 'g4')} <= set(_edges(first))
    assert first.point.steps == again.point.steps


def test_point_gaussian_conditional_and_joint_scores_with_segments():
    rng = np.random.default_rng(437)
    cells = rng.normal(size=(8, 61, 4)).astype(np.float32)
    cells[:, 1:, 2] = (
        1.8 * cells[:, :-1, 0] + cells[:, :-1, 1]
        + 0.9 * cells[:, 1:, 3] + 0.5 * cells[:, 1:, 2]
    )
    names = ["a", "b", "target", "confounder"]
    engine = _TransferEntropyEngine(list(cells), names, sources=["a", "b"], devices=[0])
    net = engine.infer_network(
        'point', density='gaussian', shuffle_method='segment', segment_standardize=False,
        n_surrogates=39, conditions=cells[:, :, 3].reshape(-1),
    )
    assert {('a', 'target'), ('b', 'target')} <= set(_edges(net))
    before = cells[:, :-1, :].reshape(-1, 4).astype(float)
    after = cells[:, 1:, :].reshape(-1, 4).astype(float)
    y = after[:, 2]
    base = np.column_stack((np.ones(len(y)), before[:, 2], after[:, 3], before[:, 3]))

    def rss(features):
        residual = y - features @ np.linalg.lstsq(features, y, rcond=None)[0]
        return residual @ residual

    selected = []
    for _, stage, src, score, _ in (row for row in net.point.steps if row.target == 2):
        if stage == 'forward':
            reduced = np.column_stack((base, before[:, selected]))
            full = np.column_stack((reduced, before[:, src]))
            assert score == pytest.approx(0.5 * np.log2(rss(reduced) / rss(full)), abs=1e-10)
            selected.append(src)
        if stage == 'final':
            assert set(src) == {0, 1}
            assert score == pytest.approx(0.5 * np.log2(rss(base) / rss(np.column_stack((base, before[:, src])))),
                                          abs=1e-10)


def test_point_is_a_method_of_the_engine_and_of_netweaver():
    assert 'point' in _TransferEntropyEngine.available_methods()
    assert {'point', 'trace', 'clr', 'nd'} <= set(_NetWeaver.available_methods())


@pytest.mark.parametrize("n", [1025, 4097, 100003])
def test_point_bijection_network_rows_have_their_elementwise_inverse(n):
    """The inverse of a network row, value by value (rounds backwards, cycle walking backwards), undoes the row."""
    from tenex.inference.point import native_module
    module = native_module()
    rows = 3
    perm = module.bij_perm(0x0F1E_2D3C_4B5A_6978, 5, rows, n, 8, 1024, 0).cpu().numpy()
    inv = module.bij_inv(0x0F1E_2D3C_4B5A_6978, 5, rows, n, 8, 1024, 0).cpu().numpy()
    for q in range(rows):
        np.testing.assert_array_equal(inv[q][perm[q]], np.arange(n))


def _sparse_bins(n=24, t=5001, seed=3):
    """mostly-zero bins (as single-cell expression) with lagged drivers: x1 -> x2 -> x3, x0 -> x4"""
    rng = np.random.default_rng(seed)
    x = np.where(rng.random((n, t)) < 0.06, rng.integers(1, 6, size=(n, t)), 0)
    for s, d in ((1, 2), (2, 3), (0, 4)):
        on = (x[s, :-1] > 0) & (rng.random(t - 1) < 0.85)
        x[d, 1:] = np.where(on, x[s, :-1], x[d, 1:])
    return x.astype(np.uint8)


@pytest.mark.parametrize("extra", [dict(test=1), dict(surrogate=1, seg_len=2, n_seg=2500), dict(seq_test=True)])
def test_point_bijection_surrogates_of_the_non_mode_samples_give_the_same_logs(extra):
    """random_stream='bijection' on network rows: paper-test surrogates through the inverse permutation and the final
    joint test from the permuted non-mode samples give the logs, networks and p-values of the full permutations."""
    from tenex.inference.point import native_module
    module = native_module()
    x = _sparse_bins()
    dev = torch.device('cuda', 0)
    dt = torch.as_tensor(x, device=dev)
    L = x.shape[1] - 1
    P, F = dt[:, :L], dt[:, 1:1 + L]
    base = dict(alpha=0.05, n_surrogates=40, seed=11, rng=2, test=0, max_steps=-1, pruning=True, final_test=True,
                surrogate=0, seg_len=1, n_seg=L, workers=2)
    base.update(extra)
    pool, targets = list(range(x.shape[0])), list(range(6))

    def logs(**opts):
        engine = module.Engine(P, F, [], int(x.max()) + 1, dict(base, **opts))
        return [(y, list(net), list(net_all), p, log) for y, net, net_all, p, log, _ in
                module.run_many([engine], targets, pool)]

    ref = logs(inverse=False)
    assert any(log for *_, log in ref)
    for opts in (dict(), dict(final_sparse_share=1.0), dict(inverse_factor=0.0), dict(final_bytes=1 << 12)):
        assert logs(**opts) == ref, opts


def _rows_of_all_sizes(n=20, t=30001, seed=5):
    """bins whose rows have from a few to most samples away from the mode (shared-memory sort classes and rows
    sorted in global memory), with lagged drivers x1 -> x2 -> x3, x0 -> x4"""
    rng = np.random.default_rng(seed)
    dens = np.geomspace(0.0004, 0.7, n)
    rng.shuffle(dens)
    x = np.where(rng.random((n, t)) < dens[:, None], rng.integers(1, 9, size=(n, t)), 0)
    for s, d in ((1, 2), (2, 3), (0, 4)):
        on = (x[s, :-1] > 0) & (rng.random(t - 1) < 0.85)
        x[d, 1:] = np.where(on, x[s, :-1], x[d, 1:])
    return x.astype(np.uint8)


@pytest.mark.parametrize("extra", [dict(), dict(path=3), dict(test=1), dict(rng=0), dict(backward_mode=0)])
def test_point_sparse_counts_by_sorting_give_the_logs_of_the_hash_tables(extra):
    """The sparse numerators counted by sorting the keys of each row (shared-memory classes, rows sorted in global
    memory, chunks of rows) and the dense batches that send their rows with few visited samples to the sparse path
    give the logs, networks and p-values of the hash tables; so do the final test from slices of the non-mode index
    and the cached ids of the base fields."""
    from tenex.inference.point import native_module
    module = native_module()
    x = _rows_of_all_sizes()
    dev = torch.device('cuda', 0)
    dt = torch.as_tensor(x, device=dev)
    L = x.shape[1] - 1
    P, F = dt[:, :L], dt[:, 1:1 + L]
    base = dict(alpha=0.05, n_surrogates=30, seed=13, rng=2, test=0, max_steps=-1, pruning=True, final_test=True,
                surrogate=0, seg_len=1, n_seg=L, workers=2)
    base.update(extra)
    pool, targets = list(range(x.shape[0])), list(range(8))

    def logs(**opts):
        engine = module.Engine(P, F, [], int(x.max()) + 1, dict(base, **opts))
        return [(y, list(net), list(net_all), p, log) for y, net, net_all, p, log, _ in
                module.run_many([engine], targets, pool)]

    ref = logs(sparse_count=0, sparse_rows=0.0)
    assert any(log for *_, log in ref)
    for opts in (dict(), dict(sparse_rows=0.0), dict(sparse_rows=1e-6), dict(sort_smem_cap=0, sparse_rows=1e-6),
                 dict(sort_smem_cap=0, sparse_rows=1e-6, global_elems=1 << 12), dict(sort_smem_cap=600),
                 dict(sparse=False)):
        assert logs(**opts) == ref, opts


@pytest.mark.parametrize("extra", [dict(), dict(test=1), dict(rng=0), dict(rng=1, workers=1), dict(cond=True),
                                   dict(surrogate=1, seg_len=2, n_seg=2500)])
def test_point_one_launch_folds_and_prefix_tables_give_the_same_logs(extra):
    """Series of at most 8,192 samples: the folds, the pair ids, the prefix tables and the one-row sums in one launch
    each, and the tiles built on first use, give the logs, networks and p-values of the separate kernels."""
    from tenex.inference.point import native_module
    module = native_module()
    x = _sparse_bins()
    dev = torch.device('cuda', 0)
    dt = torch.as_tensor(x, device=dev)
    L = x.shape[1] - 1
    P, F = dt[:, :L], dt[:, 1:1 + L]
    extra = dict(extra)
    cz = []
    if extra.pop('cond', False):
        c = np.random.default_rng(4).integers(0, 3, size=x.shape[1]).astype(np.uint8)
        cz = [torch.as_tensor(c[1:1 + L].copy(), device=dev), torch.as_tensor(c[:L].copy(), device=dev)]
    base = dict(alpha=0.05, n_surrogates=40, seed=17, rng=2, test=0, max_steps=-1, pruning=True, final_test=True,
                surrogate=0, seg_len=1, n_seg=L, workers=2)
    base.update(extra)
    pool, targets = list(range(x.shape[0])), list(range(8))

    def logs(**opts):
        engine = module.Engine(P, F, cz, int(x.max()) + 1, dict(base, **opts))
        return [(y, list(net), list(net_all), p, log) for y, net, net_all, p, log, _ in
                module.run_many([engine], targets, pool)]

    ref = logs(fold_block=False)
    assert any(log for *_, log in ref)
    assert logs() == ref
    assert logs(backward_mode=0) == logs(backward_mode=0, fold_block=False)
    # the batched final-test folds of chunks of one surrogate, and the number of worker threads
    assert logs(final_bytes=1 << 12) == ref
    assert logs(workers=1) == ref and logs(workers=4) == ref
