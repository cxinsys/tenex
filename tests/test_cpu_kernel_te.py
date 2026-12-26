"""The CPU wheel must execute optimized C++ TE without a CUDA provider."""
import importlib

import numpy as np
import pytest
import torch

from pairwise_reference import reference_pairwise_sum

from tenex.transferentropy import TransferEntropyEngine
from tenex.kernels.cpu_kernel import _load_module
from tenex.kernels.scatter_add import _compute_te_batch

# np.add.reduce sums a vector of more than 8,192 values as one pairwise tree from NumPy 2.3 on
NUMPY_WHOLE_TREE = tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 3)


def inputs(dtype=torch.int32, kernels=1):
    rng = np.random.default_rng(1704)
    sizes = np.array([2, 3, 5, 7, 4], dtype=np.int32)
    x = np.stack([rng.integers(0, b, (71, kernels), dtype=np.int32) for b in sizes])
    pairs = np.array([(i, j) for i in range(5) for j in range(5) if i != j], dtype=np.int64)
    return torch.tensor(x, dtype=dtype), torch.from_numpy(pairs), torch.from_numpy(sizes)


@pytest.mark.parametrize('dtype', [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize('tau,kernels', [(1, 1), (3, 4)])
def test_cpp_matches_independent_float64_histograms_and_legacy(dtype, tau, kernels):
    x, pairs, sizes = inputs(dtype, kernels)
    result = _load_module().compute(x, pairs, sizes, tau).numpy()
    expected = []
    for i, j in pairs.tolist():
        shape = (int(sizes[i]), int(sizes[i]), int(sizes[j]))
        joint = np.zeros(shape, dtype=np.float64)
        np.add.at(joint, (x[i, tau:].numpy().ravel(), x[i, :-tau].numpy().ravel(), x[j, :-tau].numpy().ravel()), 1)
        a = joint.sum(axis=2)
        b = joint.sum(axis=0)
        c = joint.sum(axis=(0, 2))
        aa, bb, cc = np.nonzero(joint)
        counts = joint[aa, bb, cc]
        expected.append(np.sum(counts * np.log2(counts*c[bb]/(a[aa, bb]*b[bb, cc]))) / joint.sum())
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)
    legacy = _compute_te_batch(x.to(torch.int32), pairs[:, 0], pairs[:, 1], int(sizes.max()), tau).numpy()
    np.testing.assert_allclose(result, legacy, rtol=1e-5, atol=3e-7)


def test_pairfree_chunks_and_thread_counts_are_identical():
    x, pairs, sizes = inputs()
    module = _load_module()
    reference = module.compute(x, pairs, sizes, 1)
    original = torch.get_num_threads()
    try:
        for threads in (1, 4):
            torch.set_num_threads(threads)
            actual = module.compute_pairfree(x, sizes, 1, 0, -1)
            assert torch.equal(actual, reference)
            chunks = torch.cat([module.compute_pairfree(x, sizes, 1, 0, 7),
                                module.compute_pairfree(x, sizes, 1, 7, len(pairs)-7)])
            assert torch.equal(chunks, reference)
    finally:
        torch.set_num_threads(original)


def test_large_declared_bin_spaces_do_not_allocate_cubic_storage():
    from collections import Counter
    rng = np.random.default_rng(71)
    x = torch.from_numpy(rng.integers(0, 1024, size=(2, 73, 2), dtype=np.int32))
    sizes = torch.tensor([1024, 1024], dtype=torch.int32)
    pairs = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    actual = _load_module().compute(x, pairs, sizes, 3).numpy()
    expected = []
    for i, j in pairs.tolist():
        states = list(zip(x[i, 3:].flatten().tolist(), x[i, :-3].flatten().tolist(),
                          x[j, :-3].flatten().tolist()))
        joint = Counter(states)
        ab = Counter((a, b) for a, b, c in states)
        bc = Counter((b, c) for a, b, c in states)
        past = Counter(b for a, b, c in states)
        expected.append(sum(n * np.log2(n * past[b] / (ab[a, b] * bc[b, c]))
                            for (a, b, c), n in sorted(joint.items())) / len(states))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('invalid', ['negative_bin', 'large_bin', 'large_pair', 'bad_tau', 'bad_size', 'float_bins'])
def test_invalid_native_inputs_fail(invalid):
    x, pairs, sizes = inputs()
    tau = 1
    if invalid == 'negative_bin': x[0, 0, 0] = -1
    if invalid == 'large_bin': x[0, 0, 0] = sizes[0]
    if invalid == 'large_pair': pairs[0, 0] = len(sizes)
    if invalid == 'bad_tau': tau = x.shape[1]
    if invalid == 'bad_size': sizes[0] = 0
    if invalid == 'float_bins': x = x.float()
    with pytest.raises(RuntimeError):
        _load_module().compute(x, pairs, sizes, tau)


def test_throughput_omits_rate_when_the_clock_has_not_advanced(monkeypatch):
    from types import SimpleNamespace
    from tenex import transferentropy

    messages = []
    monkeypatch.setattr(transferentropy, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    monkeypatch.setattr(transferentropy, "vprint", messages.append)
    transferentropy._report_throughput(12, 1.0)
    assert len(messages) == 1 and "pairs/s" not in messages[0]
    transferentropy._report_throughput(12, 0.5)
    assert "24 pairs/s" in messages[1]


def test_engine_cpu_selects_cpp_and_preserves_source_filter():
    data = np.random.default_rng(31).normal(size=(8, 141)).astype(np.float32)
    names = np.array([f'g{i}' for i in range(len(data))])
    for sources in (None, names[[1, 4]]):
        native = TransferEntropyEngine(data, names, sources=sources).compute(accelerator='cpu')
        legacy = TransferEntropyEngine(data, names, sources=sources).compute(accelerator='cpu', backend='torch', kernel='Scatter-Add')
        assert native.kernel == 'CPU-Kernel'
        np.testing.assert_allclose(native.matrix, legacy.matrix, rtol=1e-5, atol=5e-7)
        if sources is not None:
            assert np.count_nonzero(native.matrix[[0, 2, 3, 5, 6, 7]]) == 0


def test_missing_cpp_aot_does_not_run_scatter_or_jit(monkeypatch):
    module = importlib.import_module('tenex.kernels.cpu_kernel')
    module._load_module.cache_clear()
    def missing(*args, **kwargs):
        raise RuntimeError('CPU AOT deliberately unavailable')
    monkeypatch.setattr(module, 'selected_aot', missing)
    try:
        with pytest.raises(RuntimeError, match='CPU AOT deliberately unavailable'):
            module._load_module()
    finally:
        module._load_module.cache_clear()


def test_empty_pairs_return_a_valid_empty_result():
    x, pairs, sizes = inputs()
    assert _load_module().compute(x, pairs[:0], sizes, 1).shape == (0,)


@pytest.mark.parametrize("sources", [None, [7, 2, 30, 31, 5]])
@pytest.mark.parametrize("fdr", [0.001, 0.01, 0.2, 0.45])
@pytest.mark.parametrize("n", [2, 61, 300])
def test_native_cpu_fdr_selection_matches_numpy(sources, fdr, n):
    """The native CPU FDR selection (pair sums in place, candidates in C++) equals the NumPy / SciPy one."""
    from tenex.inference import _source_index, fdr_select_cpu, fdr_select_native_cpu, pair_values
    rng = np.random.default_rng(n)
    m = rng.gamma(0.6, 0.02, size=(n, n)).astype(np.float32)
    m[rng.random((n, n)) < 0.05] = 0.0
    if n > 3:
        m[3] = m[3, 0]
    names = np.asarray([f"g{i}" for i in range(n)])
    src = None if sources is None or n < 32 else names[sources]
    src_idx = _source_index(names, src)
    ref = fdr_select_cpu(pair_values(m, src_idx), fdr)
    got = fdr_select_native_cpu(m, src_idx, fdr)
    np.testing.assert_array_equal(ref, got)


@pytest.mark.parametrize("count", [1, 7, 8, 127, 128, 129, 1000, 100_003])
def test_native_cpu_pairwise_sum_matches_numpy(count):
    """The native pair sums are the pairwise sum of the whole vector of the pair values (tests/pairwise_reference.py,
    the same on every NumPy version), which is np.add.reduce from NumPy 2.3 on."""
    from tenex.inference import _cpu_extension
    native = _cpu_extension()
    rng = np.random.default_rng(count)
    n = int(np.ceil(np.sqrt(count))) + 2
    m = rng.normal(size=(n, n)).astype(np.float32)
    flat = m.reshape(-1)
    values = np.ascontiguousarray(flat[1:].reshape(n - 1, n + 1)[:, :n]).reshape(-1)
    squares = np.square(values - np.float32(0.5))
    t = torch.from_numpy(m)
    total = np.float32(native.numpy_pairwise_sum_pairs(t))
    squared = np.float32(native.numpy_pairwise_sum_pairs(t, None, True, 0.5))
    assert total.tobytes() == reference_pairwise_sum(values).tobytes()
    assert squared.tobytes() == reference_pairwise_sum(squares).tobytes()
    if NUMPY_WHOLE_TREE:
        assert total.tobytes() == np.add.reduce(values).tobytes()
        assert squared.tobytes() == np.add.reduce(squares).tobytes()


@pytest.mark.parametrize("fdr", [1e-300, 0.001, 0.01, 0.2, 0.4999])
@pytest.mark.parametrize("pattern", ["normal", "ties", "zeros"])
def test_native_cpu_bh_selection_matches_scipy(monkeypatch, fdr, pattern):
    """The CPU p-values and Benjamini-Hochberg step (te_cpu.bh_select) select what SciPy and NumPy select."""
    import scipy.stats
    import tenex.inference as inference
    native = inference._native_bh_cpu()
    if native is None:
        pytest.skip("the native CPU p-values differ from SciPy in this process")
    rng = np.random.default_rng(int(fdr * 1e4) + len(pattern))
    count = 100_003
    if pattern == "normal":
        te = rng.standard_normal(count).astype(np.float32)
    elif pattern == "ties":
        te = (np.round(rng.standard_normal(count) * 8) / 8).astype(np.float32)
    else:
        te = rng.gamma(0.2, 1.0, count).astype(np.float32)
        te[rng.random(count) < 0.02] = 400.0
    got = inference.fdr_select_cpu(te, fdr)
    monkeypatch.setattr(inference, "_CPU_UPPER_TAIL", [None])
    ref = inference.fdr_select_cpu(te, fdr)
    assert got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)
    z = rng.standard_normal(5000).astype(np.float32) * 9
    np.testing.assert_array_equal(native.upper_tail_pvalues(torch.from_numpy(z)).numpy().view(np.uint64),
                                  (1.0 - scipy.stats.norm.cdf(z)).view(np.uint64))


def test_native_cpu_scipy_fallback_is_noted_once(monkeypatch):
    """A failed bit check of the CPU p-values keeps the SciPy conversion and says so once in the process."""
    import warnings
    from importlib import import_module
    import tenex.inference as inference
    module = import_module('tenex._ext.te_cpu')
    if not hasattr(module, 'bh_select'):
        pytest.skip("the CPU extension has no bh_select")
    real = module.upper_tail_pvalues
    monkeypatch.setattr(module, 'upper_tail_pvalues',
                        lambda z: torch.nextafter(real(z), torch.tensor(float('inf'), dtype=torch.float64)))
    monkeypatch.setattr(inference, '_CPU_UPPER_TAIL', [])
    monkeypatch.setattr(inference, '_SCIPY_FALLBACK_NOTED', set())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert inference._native_bh_cpu() is None
        monkeypatch.setattr(inference, '_CPU_UPPER_TAIL', [])
        assert inference._native_bh_cpu() is None
    assert len([w for w in caught if issubclass(w.category, RuntimeWarning) and 'SciPy' in str(w.message)]) == 1


@pytest.mark.parametrize("observations", [63, 64, 65, 66, 67, 4097])
def test_dense_histogram_matches_scalar_counts(observations):
    """Exercise the NEON boundary, repeated keys and every vector tail."""
    module = _load_module()
    sizes = torch.tensor([4, 4, 2, 1, 3, 4])
    tau = 3
    rng = torch.Generator().manual_seed(31)
    x = torch.stack([torch.randint(int(b), (observations + tau, 1), generator=rng,
                                   dtype=torch.int8) for b in sizes])
    x[0, :observations // 4] = 0
    pairs = torch.tensor([(i, j) for i in range(len(x)) for j in range(len(x)) if i != j])
    # Extra empty bins preserve summation order and make the table larger
    # than the sample stream, selecting the scalar counter on Apple Silicon.
    expected = module.compute(x, pairs, torch.full_like(sizes, 17), tau)
    assert torch.equal(module.compute(x, pairs, sizes, tau), expected)
    assert torch.equal(module.compute_pairfree(x, sizes, tau, 3, 19), expected[3:22])
