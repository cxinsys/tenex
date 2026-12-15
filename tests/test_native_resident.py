from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Device-resident results and TransferEntropyEngine.infer_network: the same values as the host path."""

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import _hooks
from pairwise_reference import reference_moments
from pairwise_reference import reference_pairwise_sum

# np.add.reduce, mean() and std() sum a vector of more than 8,192 values as one pairwise tree from NumPy 2.3 on
NUMPY_WHOLE_TREE = tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 3)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _data(n=24, t=400, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, t)).astype(np.float32)
    for i in range(1, n, 3):
        x[i, 1:] = x[i - 1, :-1] + rng.normal(0.0, 0.05, t - 1).astype(np.float32)
    names = np.asarray([f"g{i}" for i in range(n)])
    return np.ascontiguousarray(x), names


def _host_result(data, names, sources=None):
    """The TE result of the host path: the native outputs copied to NumPy, as before."""
    from tenex.native import _run_native_pipeline
    native = _run_native_pipeline(data, names, sources, device=0, return_te=True, return_bins=True,
                                  infer_network=False)
    bins = np.asarray(native.bin_arrs)
    bins = bins.astype(np.int8) if native.bin_max <= 127 else bins.astype(np.int16)
    n_per_var = bins.max(axis=(1, 2)).astype(np.int32) + 1
    kernel = _TransferEntropyEngine(data, names, sources=sources).compute(
        accelerator='cuda', devices=[0]).kernel
    from tenex.result import TransferEntropyResult
    return TransferEntropyResult(native.matrix, names, bins=bins, n_bins=n_per_var,
                                 bin_max=native.bin_max, bin_max_alg=native.bin_max_alg,
                                 kernel=kernel, sources=sources, backend='native')


def _same_grn(a, b):
    assert np.asarray(a.pairs).dtype == np.asarray(b.pairs).dtype
    np.testing.assert_array_equal(a.pairs, b.pairs)
    np.testing.assert_array_equal(np.asarray(a.edge_scores).view(np.uint32), np.asarray(b.edge_scores).view(np.uint32))
    np.testing.assert_array_equal(a.source, b.source)


def test_compute_result_is_device_resident_with_identical_host_copies():
    data, names = _data()
    result = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    assert result.matrix_device is not None and result.matrix_device.is_cuda
    assert result.bins_device is not None
    # metadata without a host copy
    assert result.shape == (24, 24) and result.n_vars == 24 and len(result) == 24
    assert result._matrix.host is None
    host = _host_result(data, names)
    np.testing.assert_array_equal(result.matrix.view(np.uint32), host.matrix.view(np.uint32))
    assert result.bins.dtype == host.bins.dtype
    np.testing.assert_array_equal(result.bins, host.bins)
    np.testing.assert_array_equal(result.n_bins, host.n_bins)
    assert result.n_bins.dtype == np.int32
    assert torch.from_dlpack(result).data_ptr() == result.matrix_device.data_ptr()
    result.release_device()
    assert result.matrix_device is None and result.bins_device is None
    np.testing.assert_array_equal(result.matrix, host.matrix)


@pytest.mark.parametrize("sources", [None, ["g5", "g1", "g13", "g2"]])
@pytest.mark.parametrize("numpy_path", [False, True])
def test_netweaver_fdr_on_device_matches_host(monkeypatch, sources, numpy_path):
    import tenex.inference.fdr as fdr_module
    if numpy_path:
        # the arithmetic of NumPy and SciPy used above GPU_PAIR_LIMIT pairs
        monkeypatch.setattr(fdr_module, "GPU_PAIR_LIMIT", 0)
    data, names = _data()
    resident = _TransferEntropyEngine(data, names, sources=sources).compute(accelerator='cuda', devices=[0])
    assert resident.matrix_device is not None
    host = _host_result(data, names, sources=sources)
    for fdr in (0.01, 0.2):
        ref = _NetWeaver(host, fdr=fdr).infer('fdr', devices='cuda:0')
        got = _NetWeaver(resident, fdr=fdr).infer('fdr', devices='cuda:0')
        _same_grn(ref.pre_trim_grn, got.pre_trim_grn)
        _same_grn(ref.grn, got.grn)
    assert resident._matrix.host is None, "fdr must not copy the matrix to the host"


@pytest.mark.parametrize("count", [1, 7, 8, 9, 127, 128, 129, 1000, 4097, 250_001])
def test_numpy_pairwise_sum_matches_numpy(count):
    """The native sums and moments are those of the pairwise sum of the whole vector (tests/pairwise_reference.py,
    the same on every NumPy version), which are np.add.reduce, mean() and std() from NumPy 2.3 on."""
    from tenex.native import _native_extension
    native = _native_extension()
    rng = np.random.default_rng(count)
    values = (rng.standard_normal(count) * 3 + 1).astype(np.float32)
    tensor = torch.from_numpy(values).cuda()
    total = np.float32(native.numpy_pairwise_sum(tensor))
    assert total.tobytes() == reference_pairwise_sum(values).tobytes()
    mean = np.float32(np.float64(total) / np.float64(count))
    squares = np.float32(native.numpy_pairwise_sum(tensor, True, float(mean)))
    std = np.sqrt(np.float32(np.float64(squares) / np.float64(count)))
    assert np.asarray((mean, std)).tobytes() == np.asarray(reference_moments(values)).tobytes()
    if NUMPY_WHOLE_TREE:
        assert total == np.add.reduce(values)
        assert mean == values.mean()
        assert std == values.std()


def test_infer_network_fdr_matches_netweaver():
    data, names = _data()
    engine = _TransferEntropyEngine(data, names)
    net = engine.infer_network('fdr', devices=0, outputs=('edges', 'te'))
    assert net.backend == 'native' and net.te_result is not None and net.te_result.matrix_device is not None
    ref = _NetWeaver(_host_result(data, names)).infer('fdr', devices='cuda:0')
    _same_grn(net.pre_trim_grn, ref.pre_trim_grn)
    _same_grn(net.grn, ref.grn)
    plain = engine.infer_network('fdr', devices=0, dpi_trim=False)
    assert plain.pre_trim_grn is None
    _same_grn(plain.grn, ref.pre_trim_grn)


@pytest.mark.parametrize("shuffle", [None, "circular"])
@pytest.mark.parametrize("sources", [None, ["g4", "g0", "g9"]])
def test_infer_network_surrogate_matches_netweaver(sources, shuffle):
    data, names = _data(n=12, t=160)
    engine = _TransferEntropyEngine(data, names, sources=sources)
    chosen = {} if shuffle is None else {'shuffle_method': shuffle}
    net = engine.infer_network('surrogate_test', devices=0, n_surrogates=16, fdr=0.5, n_strata=3,
                               min_distinct=3, outputs=('te', 'statistics'), **chosen)
    # the default of one series follows the series length and the bins (surrogate_testing.default_shuffle)
    from tenex.inference.surrogate_testing import default_shuffle
    expected = shuffle or default_shuffle(None, int(net.te_result.bins.shape[1])
                                          if net.te_result.bins is not None else data.shape[1],
                                          int(net.te_result.bin_max))
    assert net.plan['shuffle_method'] == expected
    with _hooks.override(surrogate_path='loop'):
        ref = _NetWeaver(_host_result(data, names, sources=sources), fdr=0.5, dpi_trim=False).infer(
            'surrogate_test', devices=[0], n_surrogates=16, shuffle_method=expected,
            p_method='pooled', n_strata=3, min_distinct=3)
    np.testing.assert_array_equal(net.te_result.matrix, ref.observed_te)
    np.testing.assert_array_equal(net.p_values.view(np.uint32), ref.p_values.view(np.uint32))
    # The tested pairs. With sources, the established path also reports surrogate moments of the pairs it
    # does not test (from surrogates of every pair); the native test computes the tested pairs only and
    # reports 0 there.
    tested = ~np.eye(len(names), dtype=bool)
    if sources is not None:
        rows = np.isin(names, sources)
        tested &= rows[:, None]
        for key in ('mean_surrogate_te', 'std_surrogate_te', 'effective_te'):
            assert not getattr(net, key)[~tested & ~np.eye(len(names), dtype=bool)].any()
    for key in ('mean_surrogate_te', 'std_surrogate_te', 'effective_te'):
        np.testing.assert_array_equal(getattr(net, key)[tested].view(np.uint32),
                                      getattr(ref, key)[tested].view(np.uint32))
    _same_grn(net.grn, ref.grn)
    assert net.effective_te_device is not None


def test_infer_network_options_and_methods():
    data, names = _data(n=8, t=120)
    engine = _TransferEntropyEngine(data, names)
    with pytest.raises(TypeError):
        engine.infer_network('fdr', devices=0, n_surrogates=10)
    # The histogram surrogate test is the pooled test with the mirrored window or the circular shift: no p-value
    # option, and no other shuffle.
    with pytest.raises(TypeError):
        engine.infer_network('surrogate_test', devices=0, p_method='pooled')
    with pytest.raises(ValueError, match="shuffle_method 'mirror' or 'circular'"):
        engine.infer_network('surrogate_test', devices=0, shuffle_method='block')
    # POINT also runs on the continuous values (Gaussian POINT)
    gaussian_point = engine.infer_network('point', devices=0, density='gaussian', n_surrogates=8)
    assert gaussian_point.density == 'gaussian' and gaussian_point.method == 'point'
    with pytest.raises(ValueError):
        engine.infer_network('fdr', devices=0, outputs=('graph',))


def test_pickled_result_holds_host_copies():
    import pickle
    data, names = _data(n=8, t=120)
    result = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    assert result.matrix_device is not None
    restored = pickle.loads(pickle.dumps(result))
    assert restored.matrix_device is None and restored.bins_device is None
    np.testing.assert_array_equal(restored.matrix, result.matrix)
    np.testing.assert_array_equal(restored.bins, result.bins)


def test_engine_does_not_hold_device_arrays():
    data, names = _data(n=8, t=120)
    engine = _TransferEntropyEngine(data, names)
    result = engine.compute(accelerator='cuda', devices=[0])
    assert engine._result_matrix is None and engine._last_bin_arrs is None
    assert engine._last_result is result
    engine.infer_network('fdr', devices=0)
    assert engine._last_result is None


two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices are required")


@two_gpus
def test_native_call_keeps_the_current_device():
    data, names = _data(n=8, t=120)
    torch.cuda.set_device(0)
    _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[1])
    assert torch.cuda.current_device() == 0


@two_gpus
def test_trace_on_another_device_matches_device_0():
    data, names = _data(n=30, t=300)
    torch.cuda.set_device(0)
    out = []
    for gpu in (0, 1):
        result = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[gpu])
        out.append(_NetWeaver(result).infer('trace', devices=[gpu]))
    torch.cuda.synchronize(1)
    np.testing.assert_array_equal(out[0].trace.out_te, out[1].trace.out_te)
    np.testing.assert_array_equal(out[0].trace.in_te, out[1].trace.in_te)
    np.testing.assert_array_equal(out[0].grn.pairs, out[1].grn.pairs)


def test_netweaver_surrogate_runs_natively_on_device_bins():
    data, names = _data(n=12, t=160)
    resident = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    options = dict(devices=[0], n_surrogates=16, n_strata=3, min_distinct=3)
    got = _NetWeaver(resident, fdr=0.5, dpi_trim=False).infer('surrogate_test', **options)
    assert resident._matrix.host is None and resident._bins.host is None, "no host copy on the native path"
    ref = _NetWeaver(_host_result(data, names), fdr=0.5, dpi_trim=False).infer('surrogate_test', **options)
    for key in ('observed_te', 'mean_surrogate_te', 'std_surrogate_te', 'effective_te', 'p_values'):
        np.testing.assert_array_equal(getattr(got, key).view(np.uint32), getattr(ref, key).view(np.uint32))
    _same_grn(got.grn, ref.grn)
    # the default of one series follows the series length and the bins (surrogate_testing.default_shuffle)
    from tenex.inference.surrogate_testing import default_shuffle
    expected = default_shuffle(None, data.shape[1], int(resident.bin_max))
    assert (got.shuffle_method, got.p_method, got.n_surrogates, got.plan['path']) == (expected, 'pooled', 16,
                                                                                     'native')
    # both shifts run natively when given, with the bits of the established path
    for shift in ('circular', 'mirror'):
        given = _NetWeaver(resident, fdr=0.5).infer('surrogate_test', shuffle_method=shift, **options)
        given_ref = _NetWeaver(_host_result(data, names), fdr=0.5).infer('surrogate_test', shuffle_method=shift,
                                                                           **options)
        assert given.shuffle_method == shift and given.plan['path'] == 'native'
        np.testing.assert_array_equal(given.p_values.view(np.uint32), given_ref.p_values.view(np.uint32))
    # a request the native test does not reproduce runs the established path
    block = _NetWeaver(resident, fdr=0.5).infer('surrogate_test', shuffle_method='block', **options)
    assert block.shuffle_method == 'block' and block.plan['path'] == 'established'


def test_trace_on_device_resident_result_matches_host():
    data, names = _data(n=30, t=300)
    resident = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    got = _NetWeaver(resident).infer('trace', devices='cuda:0')
    assert resident._matrix.host is None and resident._bins.host is None, "no host copy on the device path"
    ref = _NetWeaver(_host_result(data, names)).infer('trace', devices='cuda:0')
    np.testing.assert_array_equal(got.trace.out_te.view(np.uint32), ref.trace.out_te.view(np.uint32))
    np.testing.assert_array_equal(got.trace.in_te.view(np.uint32), ref.trace.in_te.view(np.uint32))
    _same_grn(got.grn, ref.grn)
    net = _TransferEntropyEngine(data, names).infer_network('trace', devices=0)
    np.testing.assert_array_equal(net.trace.out_te, ref.trace.out_te)
    np.testing.assert_array_equal(net.trace.in_te, ref.trace.in_te)
    _same_grn(net.grn, ref.grn)


# ── memory plan: no n x n temporaries in fdr, DPI and TRACE; clr / nd on the device ──────────────────────

@pytest.mark.parametrize("sources", [None, [7, 2, 30, 31, 5]])
@pytest.mark.parametrize("fdr", [0.001, 0.01, 0.2, 0.45])
def test_fdr_select_matrix_matches_numpy(sources, fdr):
    from tenex.inference import _source_index, fdr_select_cpu, pair_values
    from tenex.inference.fdr import _fdr_select_matrix
    rng = np.random.default_rng(11)
    n = 61
    m = rng.gamma(0.6, 0.02, size=(n, n)).astype(np.float32)
    m[3] = m[3, 0]                      # ties
    m[rng.random((n, n)) < 0.05] = 0.0
    names = np.asarray([f"g{i}" for i in range(n)])
    src = None if sources is None else names[sources]
    src_idx = _source_index(names, src)
    ref = fdr_select_cpu(pair_values(m, src_idx), fdr)
    got = _fdr_select_matrix(torch.as_tensor(m, device='cuda:0'), n, src_idx, fdr)
    np.testing.assert_array_equal(ref, got)


@pytest.mark.parametrize("count", [1, 7, 8, 127, 128, 129, 1000, 4097])
def test_numpy_pairwise_sum_pairs_reads_the_matrix_in_place(count):
    from tenex.native import _native_extension
    native = _native_extension()
    rng = np.random.default_rng(count)
    n = int(np.ceil(np.sqrt(count))) + 2
    m = rng.normal(size=(n, n)).astype(np.float32)
    flat = np.ascontiguousarray(m).reshape(-1)
    values = np.ascontiguousarray(flat[1:].reshape(n - 1, n + 1)[:, :n]).reshape(-1)
    dev = torch.as_tensor(m, device='cuda:0')
    assert np.float32(native.numpy_pairwise_sum_pairs(dev)) == np.add.reduce(values)
    rows = np.asarray([n - 1, 0, 2], dtype=np.int64)
    keep = np.ones((3, n), dtype=bool)
    keep[np.arange(3), rows] = False
    sub = m[rows][keep]
    got = native.numpy_pairwise_sum_pairs(dev, torch.as_tensor(rows, device='cuda:0'), True, 0.25)
    assert np.float32(got) == np.add.reduce(np.square(sub - np.float32(0.25)))


@pytest.mark.parametrize("trim_threshold", [0.0, 0.003, -0.002])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sparse_dpi_matches_dense(trim_threshold, device):
    import tenex.inference.fdr as fdr_module
    rng = np.random.default_rng(5)
    n = 90
    mask = rng.random((n, n)) < 0.15
    np.fill_diagonal(mask, False)
    pairs = np.argwhere(mask).astype(np.int32)
    te = rng.gamma(1.0, 0.01, size=len(pairs)).astype(np.float32)
    te[::17] = te[0]                    # ties
    names = np.asarray([f"g{i}" for i in range(n)])
    dev = torch.device(device)
    dense_input = te.copy()
    dense_input[-1] = 0.0               # a zero value takes the dense path: the reference below
    sparse = fdr_module._trim(np.zeros((n, n), np.float32), names, pairs, te, dev, 16, trim_threshold)
    # the dense evaluation of the same edges
    ref = fdr_module._trim_dense_reference(n, names, pairs, te, dev, 16, trim_threshold)
    _same_grn(ref, sparse)
    # an edge with value 0 or a negative value keeps the dense evaluation
    fdr_module._trim(np.zeros((n, n), np.float32), names, pairs, dense_input, dev, 16, trim_threshold)


@pytest.mark.parametrize("trim_threshold", [0.0, 0.003, -0.002, 1e-7])
@pytest.mark.parametrize("density", [0.03, 0.2, 0.6])
def test_dpi_existence_test_matches_the_maximum_evaluation(hooks, trim_threshold, density):
    # The native existence test against the PyTorch maximum evaluation and the dense evaluation, with ties, hubs
    # and values at the rounding boundary fl(TE(i -> k) + t) == TE(i -> j).
    import tenex.inference.fdr as fdr_module
    from tenex.native import _native_extension
    rng = np.random.default_rng(int(density * 100) + 7)
    n = 160
    mask = rng.random((n, n)) < density
    mask[:3] = rng.random((3, n)) < 0.9                 # hubs
    np.fill_diagonal(mask, False)
    pairs = np.argwhere(mask).astype(np.int32)
    te = rng.gamma(1.0, 0.01, size=len(pairs)).astype(np.float32) + np.float32(1e-6)
    te[::13] = te[1]                                    # ties
    t32 = np.float32(trim_threshold)
    pick = rng.choice(len(pairs), size=len(pairs) // 10, replace=False)
    a, b = pick[: len(pick) // 2], pick[len(pick) // 2: 2 * (len(pick) // 2)]
    boundary = te[b] + t32                              # fl(TE + t) of other edges as values
    te[a[boundary > 0]] = boundary[boundary > 0]
    names = np.asarray([f"g{i}" for i in range(n)])
    dev = torch.device("cuda:0")
    hooks(fdr_dpi=None)
    native = fdr_module._trim(np.zeros((n, n), np.float32), names, pairs, te, dev, 16, trim_threshold)
    hooks(fdr_dpi="torch")
    maximum = fdr_module._trim(np.zeros((n, n), np.float32), names, pairs, te, dev, 16, trim_threshold)
    hooks(fdr_dpi=None)
    dense = fdr_module._trim_dense_reference(n, names, pairs, te, dev, 16, trim_threshold)
    _same_grn(maximum, native)
    _same_grn(dense, native)
    removed, counts = _native_extension().dpi_removed(
        torch.as_tensor(pairs[:, 0], device=dev), torch.as_tensor(pairs[:, 1], device=dev),
        torch.as_tensor(te, device=dev), n, trim_threshold, True)
    assert int(removed.sum()) == len(pairs) - len(native)
    assert counts["visited"] <= counts["min_candidates"] <= min(counts["out_candidates"], counts["in_candidates"])


@pytest.mark.parametrize("method", ["clr", "nd"])
@pytest.mark.parametrize("sources", [None, ["g5", "g1", "g13", "g2"]])
def test_clr_nd_on_device_resident_result_match_host(method, sources):
    data, names = _data()
    resident = _TransferEntropyEngine(data, names, sources=sources).compute(accelerator='cuda', devices=[0])
    host = _host_result(data, names, sources=sources)
    for fdr, top_k in ((0.01, 0), (0.2, 0), (0.01, 15)):
        ref = _NetWeaver(host, fdr=fdr, top_k=top_k).infer(method, devices='cuda:0')
        got = _NetWeaver(resident, fdr=fdr, top_k=top_k).infer(method, devices='cuda:0')
        _same_grn(ref.grn, got.grn)
    assert resident.matrix_device is not None, f"{method} must not release the device copies"
    assert resident._matrix.host is None, f"{method} must not copy the matrix to the host"


def test_trace_reads_one_byte_bins_in_place():
    from tenex.inference.trace import _get_trace_sort_module
    data, names = _data(n=30, t=500)
    result = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    te = result.matrix_device.contiguous()
    bins = result.bins_device
    bins = (bins[:, :, 0] if bins.ndim == 3 else bins).contiguous()
    assert bins.element_size() == 1
    mod = _get_trace_sort_module()
    a = mod.trace_run(te, bins, 0.01, 1)
    b = mod.trace_run(te, bins.to(torch.int16), 0.01, 1)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_released_result_returns_to_the_device_for_the_next_method():
    data, names = _data()
    resident = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    host = _host_result(data, names)
    nw = _NetWeaver(resident, fdr=0.01)
    # the circular-shuffle test runs on host arrays: the device copies are released for it
    nw.infer('surrogate_test', devices='cuda:0', n_surrogates=4, shuffle_method='circular', p_method='mc')
    assert resident.matrix_device is None
    got = nw.infer('fdr', devices='cuda:0')
    assert resident.matrix_device is not None and resident.bins_device is not None
    ref = _NetWeaver(host, fdr=0.01).infer('fdr', devices='cuda:0')
    _same_grn(ref.pre_trim_grn, got.pre_trim_grn)
    _same_grn(ref.grn, got.grn)


@pytest.mark.parametrize("sources", [None, ["g5", "g1", "g13", "g2", "g30"]])
@pytest.mark.parametrize("n_surrogates", [0, 5])
@pytest.mark.parametrize("dpi,trim", [(False, 0.0), (True, 0.0), (True, 0.002)])
@pytest.mark.parametrize("fdr", [0.01, 0.3, 1.0])
def test_native_sparse_dpi_and_candidate_bh_match_the_full_evaluation(hooks, sources, n_surrogates, dpi, trim, fdr):
    """The native BH from the p-value histograms and the DPI on the selected edges give the edges of the full
    sort and of the dense n x n evaluation (the hooks native_bh='sort' and dpi_dense='1')."""
    from tenex.native import _run_native_pipeline
    data, names = _data(n=40, t=600, seed=7)
    kw = dict(device=0, fdr=fdr, dpi=dpi, trim_threshold=trim, n_surrogates=n_surrogates, return_te=False)
    hooks(native_bh="sort", dpi_dense="1")
    ref = _run_native_pipeline(data, names, sources, **kw)
    hooks(native_bh=None, dpi_dense=None)
    got = _run_native_pipeline(data, names, sources, **kw)
    np.testing.assert_array_equal(np.asarray(ref.edge_sources), np.asarray(got.edge_sources))
    np.testing.assert_array_equal(np.asarray(ref.edge_targets), np.asarray(got.edge_targets))
    np.testing.assert_array_equal(np.asarray(ref.edge_scores).view(np.uint32),
                                  np.asarray(got.edge_scores).view(np.uint32))
    if dpi and fdr >= 0.3 and n_surrogates == 0:
        assert len(got.edge_scores) > 0          # the comparison covers a nonempty network


def _rooms(monkeypatch, resident, with_copy, without_copy):
    """The room of the plans on the device of the result (tenex._memory_plan.device_room): ``with_copy`` while the
    device copy of the TE matrix is there, ``without_copy`` after it moved to the host."""
    import tenex._memory_plan as memory_plan
    monkeypatch.setattr(memory_plan, "device_room",
                        lambda device, launch=0: with_copy if resident.matrix_device is not None else without_copy)


def test_native_surrogate_test_frees_the_device_matrix_and_the_next_method_gets_it_back(monkeypatch):
    data, names = _data()
    resident = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    host = _host_result(data, names)
    nw = _NetWeaver(resident, fdr=0.01)
    # a device on which the native test fits in memory only without the device matrix (the room of the plans, which
    # the page rule makes whole pages of the free memory, before and after the copy goes to the host)
    from tenex.inference.surrogate_testing import _native_test_bytes
    need = _native_test_bytes(resident, dict(n_surrogates=5))
    _rooms(monkeypatch, resident, need - 1, need)
    nw.infer('surrogate_test', devices='cuda:0', n_surrogates=5)
    monkeypatch.undo()
    assert resident.matrix_device is None and resident.bins_device is not None
    assert resident._bins.host is None, "the bins stay on the device without a host copy"
    got = nw.infer('fdr', devices='cuda:0')
    assert resident.matrix_device is not None
    ref = _NetWeaver(host, fdr=0.01).infer('fdr', devices='cuda:0')
    _same_grn(ref.pre_trim_grn, got.pre_trim_grn)
    _same_grn(ref.grn, got.grn)


@pytest.mark.parametrize("with_copy, without_copy", [(0, 0), (-1, -1)])
def test_native_surrogate_test_keeps_the_device_matrix_unless_it_fits_only_without_it(monkeypatch, with_copy,
                                                                                    without_copy):
    # rooms of need + with_copy and need + without_copy bytes: the test fits with the copy, or does not fit without it
    # either (the native test then plans its own memory); the copy stays on the device
    data, names = _data()
    resident = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    from tenex.inference.surrogate_testing import _native_test_bytes
    need = _native_test_bytes(resident, dict(n_surrogates=5))
    matrix = resident.matrix_device.clone()
    _rooms(monkeypatch, resident, need + with_copy, need + without_copy)
    _NetWeaver(resident, fdr=0.01).infer('surrogate_test', devices='cuda:0', n_surrogates=5)
    monkeypatch.undo()
    assert resident.matrix_device is not None
    assert torch.equal(resident.matrix_device, matrix)


# ── FDR p-values and Benjamini-Hochberg step in the native extension ─────────────────────────────────────

def _native_build():
    import tenex.inference.fdr as fdr_module
    build = fdr_module._native_upper_tail(torch.device('cuda:0'))
    if build is None:
        pytest.skip("the native p-values differ from SciPy in this process (another C library or SciPy build)")
    return build


def test_upper_tail_pvalues_match_scipy_bit_for_bit():
    import scipy.stats
    from tenex.native import _native_extension
    build = _native_build()
    rng = np.random.default_rng(5)
    special = np.asarray([0.0, -0.0, 1e-45, -1e-45, 1e-30, 1.0, 1.41421354, 1.41421366, 1.4142135, -1.4142135,
                          2.0693805, 8.0, 11.3137083, 11.3137093, 26.0, 37.5, 37.6, 38.0, 1e30, -1e30, 3.4e38,
                          np.inf, -np.inf, -0.25, -40.0], dtype=np.float32)
    z = np.concatenate((special, rng.standard_normal(200_000).astype(np.float32) * 6,
                        np.arange(0x400470bb, 0x400470bb + 50_000, dtype=np.uint32).view(np.float32)))
    got = _native_extension().upper_tail_pvalues(torch.as_tensor(z, device='cuda:0'), build).cpu().numpy()
    ref = 1.0 - scipy.stats.norm.cdf(z)
    np.testing.assert_array_equal(got.view(np.uint64), ref.view(np.uint64))


@pytest.mark.parametrize("fdr", [1e-300, 1e-12, 0.001, 0.01, 0.2, 0.45, 0.4999])
@pytest.mark.parametrize("pattern", ["normal", "ties", "zeros", "few"])
def test_native_bh_selection_matches_scipy(monkeypatch, fdr, pattern):
    import tenex.inference.fdr as fdr_module
    build = _native_build()
    rng = np.random.default_rng(int(fdr * 1e4) + len(pattern))
    count = 200_003
    if pattern == "normal":
        values = rng.standard_normal(count).astype(np.float32)
    elif pattern == "ties":
        values = np.round(rng.standard_normal(count) * 8).astype(np.float32) / 8   # many equal z-scores
    elif pattern == "zeros":
        values = rng.gamma(0.2, 1.0, count).astype(np.float32)                      # far tail: p-values 0
        values[rng.random(count) < 0.02] = 400.0
    else:
        values = np.zeros(count, dtype=np.float32)
        values[:5] = [9.0, 9.0, 1.0, 0.5, 30.0]
    dev = torch.device('cuda:0')
    got = fdr_module._fdr_select_values(torch.as_tensor(values, device=dev), fdr)
    monkeypatch.setitem(fdr_module._UPPER_TAIL_BUILD, (dev.type, dev.index), None)   # SciPy conversion
    ref = fdr_module._fdr_select_values(torch.as_tensor(values, device=dev), fdr)
    assert got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)
    monkeypatch.setitem(fdr_module._UPPER_TAIL_BUILD, (dev.type, dev.index), build)
    on_device = fdr_module._fdr_select_values(torch.as_tensor(values, device=dev), fdr, on_device=True)
    assert on_device.is_cuda
    np.testing.assert_array_equal(on_device.cpu().numpy(), ref)


def test_scipy_fallback_is_noted_once_and_selects_the_same_pairs(monkeypatch):
    """When the bit check of the native p-values against SciPy fails, the FDR step keeps the SciPy conversion,
    says so once in the process, and selects the pairs of the host path."""
    import warnings
    import tenex.inference as inference
    import tenex.inference.fdr as fdr_module
    from tenex.native import _native_extension
    native = _native_extension()
    if not hasattr(native, 'bh_select'):
        pytest.skip("the native extension has no bh_select")
    real = native.upper_tail_pvalues
    monkeypatch.setattr(native, 'upper_tail_pvalues',
                        lambda z, build: torch.nextafter(real(z, build), torch.tensor(float('inf'), dtype=torch.float64,
                                                                                       device=z.device)))
    monkeypatch.setattr(fdr_module, '_UPPER_TAIL_BUILD', {})
    monkeypatch.setattr(inference, '_SCIPY_FALLBACK_NOTED', set())
    dev = torch.device('cuda:0')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert fdr_module._native_upper_tail(dev) is None
        monkeypatch.setattr(fdr_module, '_UPPER_TAIL_BUILD', {})
        assert fdr_module._native_upper_tail(dev) is None
    noted = [w for w in caught if issubclass(w.category, RuntimeWarning) and 'SciPy' in str(w.message)]
    assert len(noted) == 1
    values = np.random.default_rng(3).standard_normal(100_003).astype(np.float32)
    got = fdr_module._fdr_select_values(torch.as_tensor(values, device=dev), 0.01)
    np.testing.assert_array_equal(got, inference.fdr_select_cpu(values, 0.01))


def test_bh_select_positions_and_cutoff():
    import scipy.stats
    from tenex.native import _native_extension
    build = _native_build()
    rng = np.random.default_rng(9)
    z = (rng.standard_normal(50_000) * 2 + 1).astype(np.float32)
    ids = torch.as_tensor(np.arange(50_000, dtype=np.int64) * 3 + 7, device='cuda:0')
    m = 400_000
    selected, info = _native_extension().bh_select(torch.as_tensor(z, device='cuda:0'), ids, m, 0.05, build)
    pval = 1.0 - scipy.stats.norm.cdf(z)
    small = np.sort(pval[pval < 0.05])
    ok = np.flatnonzero(small / (np.arange(1, len(small) + 1) / float(m)) < 0.05)
    cutoff = small[ok[-1]]
    assert info["cutoff"] == cutoff and info["rank"] == ok[-1] + 1 and info["below_fdr"] == len(small)
    np.testing.assert_array_equal(selected.cpu().numpy(), np.flatnonzero(pval <= cutoff) * 3 + 7)
    positions, _ = _native_extension().bh_select(torch.as_tensor(z, device='cuda:0'), None, m, 0.05, build)
    np.testing.assert_array_equal(positions.cpu().numpy(), np.flatnonzero(pval <= cutoff))


@pytest.mark.parametrize("count", [16383, 16384, 16385, 32775, 1_000_003])
def test_numpy_pairwise_sum_across_tasks_matches_numpy(count):
    from tenex.native import _native_extension
    native = _native_extension()
    rng = np.random.default_rng(count)
    values = (rng.standard_normal(count) * 10.0 ** rng.integers(-4, 4, count)).astype(np.float32)
    tensor = torch.from_numpy(values).cuda()
    total = np.float32(native.numpy_pairwise_sum(tensor))
    center = np.float32(0.125)
    squares = np.float32(native.numpy_pairwise_sum(tensor, True, float(center)))
    deviations = (values - center) * (values - center)
    assert total.view(np.uint32) == reference_pairwise_sum(values).view(np.uint32)
    assert squares.view(np.uint32) == reference_pairwise_sum(deviations).view(np.uint32)
    if NUMPY_WHOLE_TREE:
        assert total.view(np.uint32) == np.add.reduce(values).view(np.uint32)
        assert squares.view(np.uint32) == np.add.reduce(deviations).view(np.uint32)


def test_grn_names_are_made_on_first_access():
    import pickle
    from tenex.inference import make_grn, GRN
    names = np.asarray(["a", "bb", "ccc", "dddd"])
    pairs = np.asarray([[0, 1], [2, 3], [3, 0]], dtype=np.int32)
    grn = make_grn(names, pairs, np.asarray([0.5, 0.25, 0.125]))
    assert "source" not in grn.__dict__ and "target" not in grn.__dict__
    np.testing.assert_array_equal(grn.source, names[pairs[:, 0]])
    np.testing.assert_array_equal(grn.target, names[pairs[:, 1]])
    assert grn.source.dtype == names.dtype and grn.edge_scores.dtype == torch.float32
    copy = pickle.loads(pickle.dumps(make_grn(names, pairs, np.asarray([0.5, 0.25, 0.125]))))
    np.testing.assert_array_equal(copy.to_sif(), grn.to_sif())
    assert copy.to_edge_list() == grn.to_edge_list()
    eager = GRN(source=names[pairs[:, 0]], target=names[pairs[:, 1]], edge_scores=grn.edge_scores, pairs=pairs)
    assert repr(eager) == repr(grn)
    with pytest.raises(AttributeError):
        grn.missing


def test_native_surrogate_test_reads_the_observed_te_of_the_result():
    """run_bins with the TE matrix of the result (no TE pass over the observed bins) gives the outputs of the
    run that recomputes it."""
    from tenex.native import _native_extension
    native = _native_extension()
    data, names = _data(n=30, t=300)
    result = _TransferEntropyEngine(data, names).compute(accelerator='cuda', devices=[0])
    bins = result.bins_device
    bins = (bins.view(torch.uint8) if bins.dtype == torch.int8 else bins.to(torch.uint8)).contiguous()
    n_per_var = torch.as_tensor(np.asarray(result.n_bins, dtype=np.int32), device=bins.device)
    args = (bins, n_per_var, int(result.bin_max_alg), int(result.tau), None, 0.3, False, 0.0, 12, 5, 4, 6,
            True, True, True)
    recomputed = native.run_bins(*args)
    read = native.run_bins(*args, observed=result.matrix_device.contiguous())
    for key in ("te_matrix", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values",
                "edge_sources", "edge_targets", "edge_te"):
        a = np.asarray(recomputed[key].cpu() if isinstance(recomputed[key], torch.Tensor) else recomputed[key])
        b = np.asarray(read[key].cpu() if isinstance(read[key], torch.Tensor) else read[key])
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        native.run_bins(*args, observed=result.matrix_device[:5].contiguous())


def test_fdr_uses_the_same_top_k_and_dpi_options_in_both_entry_points():
    data, names = _data()
    engine = _TransferEntropyEngine(data, names, devices=[0])
    net = engine.infer_network('fdr', top_k=12, dpi_trim=False, outputs=('te',), tau=3)
    assert net.te_result.tau == 3 and len(net.grn) == 12 and net.pre_trim_grn is None
    weaver = _NetWeaver(net.te_result)
    _same_grn(net.grn, weaver.infer('fdr', top_k=12, dpi_trim=False).grn)
    with pytest.raises(TypeError, match="dpi"):
        weaver.infer('fdr', dpi=False)


@pytest.mark.parametrize("method", ["fdr", "point", "trace", "surrogate_test", "clr", "nd"])
def test_numeric_export_preserves_the_selected_network(method):
    data, names = _data(n=8, t=120)
    engine = _TransferEntropyEngine(data, names, sources=names[:3] if method == "fdr" else None)
    if method in ("clr", "nd"):
        result = engine.compute(accelerator="cuda", devices=[0])
        network = _NetWeaver(result).infer(method, devices="cuda:0")
        grn = network.grn
        exported = network.to_numpy(output_dtype="float16", index_dtype="auto")["grn"]
    else:
        options = ({"n_surrogates": 8} if method in ("point", "surrogate_test") else
                   {"n_cutoff_draws": 8} if method == "trace" else {})
        outputs = ("bins",) if method == "point" else ("te", "statistics") if method == "surrogate_test" else ("te",)
        network = engine.infer_network(method, devices=0, outputs=outputs, **options)
        grn = network.grn
        arrays = network.to_numpy(output_dtype=torch.float16, index_dtype="auto")
        exported = arrays["grn"]
        if method != "point":
            assert arrays["te_result"]["matrix"].dtype == np.float16
            assert network.te_result._matrix.host is None
            np.testing.assert_array_equal(arrays["te_result"]["matrix"], network.te_result.matrix.astype(np.float16))
        if method == "surrogate_test":
            assert arrays["effective_te"].dtype == np.float16
            np.testing.assert_array_equal(arrays["p_values"], network.p_values)
        elif method == "trace":
            assert arrays["trace"]["out_te"].dtype == np.float16
        elif method == "point":
            assert arrays["point"]["p_values"].dtype == np.float16
            np.testing.assert_array_equal(arrays["point"]["p_values"],
                                          network.point.to_numpy()["p_values"].astype(np.float16))
    assert grn.pairs.dtype == torch.int64 and exported["pairs"].dtype == np.uint8
    assert exported["edge_scores"].dtype == np.float16
    np.testing.assert_array_equal(exported["pairs"], np.asarray(grn.pairs))
    np.testing.assert_array_equal(exported["edge_scores"], np.asarray(grn.edge_scores).astype(np.float16))


def test_compact_index_export_rejects_overflow():
    from tenex.inference import GRN
    grn = GRN(np.array(["a"]), np.array(["b"]), np.array([0.5]), np.array([[0, 256]]))
    assert grn.to_numpy(index_dtype="auto")["pairs"].dtype == np.uint16
    with pytest.raises(ValueError, match="cannot hold values"):
        grn.to_numpy(index_dtype=np.uint8)
