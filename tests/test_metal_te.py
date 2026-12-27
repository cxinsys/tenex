"""Apple Silicon histogram dispatch, host results, and legacy selector compatibility."""
import platform

import numpy as np
import pytest
import torch

import tenex as tx
from tenex.apple import _calibrate
from tenex.kernels import TEKernel, get_kernel, register, select_kernel
from tenex.transferentropy import TransferEntropyEngine

metal = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64"
    or not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
    reason="requires Apple Silicon with Metal shader support",
)


def test_metal_histogram_kernel_names():
    for name in ("MTL-HTE", "MTL-HTE-B2", "MTL-HTE-EX", "MTL-HTE-MPS"):
        assert get_kernel(name).name == name
    for retired in ("Metal-Histogram", "Metal-Binary", "Metal-Exact", "Metal"):
        with pytest.raises(KeyError):
            get_kernel(retired)


def sample():
    return np.random.default_rng(33).normal(size=(16, 289)).astype(np.float32)


def test_legacy_registration_and_explicit_selection(monkeypatch):
    import tenex.kernels as kernels

    class Custom(TEKernel):
        name = "custom"
        def supports(self, b_max, on_cuda, smem_optin, smem_bytes, n_per_var, source_filter):
            return not on_cuda

        def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var, tau, batch_size, device, **kwargs):
            return np.full(len(pairs), 0.25, dtype=np.float32)

    monkeypatch.setattr(kernels, "_REGISTRY", kernels.registered_kernels())
    register(Custom())
    result = tx.HistogramTE(kernel="custom", backend="torch")(sample(), device="cpu")
    assert result.kernel == "custom" and result.matrix[0, 1] == 0.25
    assert select_kernel(2, False, 0, 0, None, False).name == "CPU-Kernel"
    with pytest.raises(ValueError, match="does not support"):
        tx.HistogramTE(kernel="MTL-HTE", backend="torch")(sample(), device="cpu")


def test_staged_metal_dispatch_returns_host_scores(monkeypatch):
    """Exercise selection and assembly on any host, replacing only the shader call."""
    from tenex.kernels.backends import backends

    def compute(bins, b_max, sizes, tau, offset, count, pairs):
        assert bins.device.type == "cpu"
        return np.full(count, 0.25, dtype=np.float32)

    monkeypatch.setattr(backends.get("metal"), "is_available", lambda: True)
    monkeypatch.setattr(get_kernel("MTL-HTE"), "_run", compute)
    result = tx.HistogramTE()(sample(), device="metal")
    assert result.kernel == "MTL-HTE" and result.device.type == "cpu"
    assert result.matrix[0, 1] == 0.25
    assert get_kernel("MTL-HTE-MPS") is not get_kernel("MTL-HTE")


def test_explicit_metal_cannot_fall_back(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal requires"):
        tx.HistogramTE()(sample(), device="metal")
    with pytest.raises(ValueError, match="Metal"):
        tx.HistogramTE(backend="native")(sample(), device="metal")
    assert TransferEntropyEngine._check_accelerator("gpu") == "cuda"


@metal
@pytest.mark.parametrize("options", [{}, {"tau": 3, "binning": "FSBW-B"},
                                    {"bin_max_fix": 2}, {"bin_max_fix": 2, "tau": 7,
                                                        "kernel": "mtl_hte"}])
@pytest.mark.parametrize("sources", [None, ["x0", "x4"]])
def test_metal_scores(options, sources):
    kwargs = dict(variable_names=[f"x{i}" for i in range(16)], sources=sources)
    gpu = tx.HistogramTE(**options)(sample(), device="metal", profile=True, **kwargs)
    cpu_opts = {k: v for k, v in options.items() if k != "kernel"}
    cpu = tx.HistogramTE(backend="torch", **cpu_opts)(sample(), device="cpu", **kwargs)
    assert gpu.kernel == ("MTL-HTE-B2" if options == {"bin_max_fix": 2} else "MTL-HTE")
    assert gpu.timings["te"] > 0 and gpu.device.type == "cpu"
    assert torch.equal(gpu.bins, cpu.bins)
    torch.testing.assert_close(gpu.matrix, cpu.matrix, atol=8e-7, rtol=1e-5)


@metal
@pytest.mark.parametrize("b, t", [(1, 2), (2, 32), (2, 33), (2, 34), (16, 411), (23, 7490), (32, 500), (55, 1000), (64, 200)])
def test_kernel_chunks_and_pair_lists(b, t):
    x = torch.randint(b, (11, t, 1), dtype=torch.int8, generator=torch.Generator().manual_seed(33))
    x[0] = 0
    sizes = torch.full((len(x),), b)
    args = (x, len(x), b, sizes, 1, "cpu")
    cpu = get_kernel("CPU-Kernel").compute_pairfree(*args)
    kernel = get_kernel("MTL-HTE-B2" if b == 2 else "MTL-HTE")
    np.testing.assert_allclose(kernel.compute_pairfree(*args, 3, 88), cpu[3:91], atol=8e-7, rtol=1e-5)
    pairs = torch.tensor([[1, 0], [8, 7], [8, 7], [10, 9]])
    actual = kernel.compute_single_gpu(x, pairs, b, sizes, 1, None, "cpu")
    np.testing.assert_allclose(actual, cpu[[10, 87, 87, 109]], atol=8e-7, rtol=1e-5)


@metal
def test_pipeline_engine_and_limits():
    pipe = tx.HistogramTE() | tx.FDR()
    assert pipe.explain(device="metal")["mode"] == "metal_te_host_result"
    assert pipe(sample(), device="metal").method == "fdr"
    engine = TransferEntropyEngine(sample(), np.arange(16).astype(str))
    assert engine.compute(accelerator="metal").accelerator == "metal"
    assert engine.compute().kernel == "CPU-Kernel"
    with pytest.raises(ValueError, match="MTL-HTE-B2"):
        engine.compute(accelerator="metal", kernel="MTL-HTE-B2")
    result = engine.compute(accelerator="metal", density="gaussian")
    assert result.accelerator == "metal" and result.kernel == "MTL-GTE"
    with pytest.raises(ValueError, match="segment_standardize"):
        engine.compute(accelerator="metal", density="gaussian", segment_standardize=False)
    with pytest.raises(ValueError, match="devices"):
        engine.compute(accelerator="metal", devices=[0])
    plan = (tx.GaussianTE() | tx.SurrogateTest()).explain(device="metal")
    assert plan["mode"] == "host_gaussian_surrogate" and plan["device"] == "metal"


@metal
def test_dispatch_boundaries_and_bad_indices():
    kernel = get_kernel("MTL-HTE-B2")
    x = torch.randint(2, (513, 67, 1), dtype=torch.int8, generator=torch.Generator().manual_seed(51))
    sizes = torch.full((len(x),), 2)
    args = x, len(x), 2, sizes, 2, "cpu"
    values = kernel.compute_pairfree(*args)
    start = 2**18 - 11
    part = get_kernel("CPU-Kernel").compute_pairfree(*args, start, 25)
    np.testing.assert_allclose(values[start:start+25], part, atol=8e-7, rtol=1e-5)
    with pytest.raises(ValueError, match="range"):
        kernel.compute_pairfree(*args, -1, 8)
    with pytest.raises(ValueError, match="index"):
        kernel.compute_single_gpu(x, torch.tensor([[0, 513]]), 2, sizes, 1, None, "cpu")
    x[4, 4, 0] = 2
    with pytest.raises(ValueError, match="declared"):
        kernel.compute_pairfree(*args, 0, 1)


@metal
def test_explicit_backend_and_series_boundaries():
    names = np.arange(16).astype(str)
    engine = TransferEntropyEngine(sample(), names, accelerator='metal', backend='native')
    with pytest.raises(ValueError, match="backend"):
        engine.compute()
    series = [sample()[:, :140].T, sample()[:, 140:].T]
    est = tx.HistogramTE(tau=2, backend="torch")
    cpu = est(series, variable_names=names, device="cpu")
    gpu = est(series, variable_names=names, device="metal")
    torch.testing.assert_close(cpu.matrix, gpu.matrix, atol=8e-7, rtol=1e-5)


@metal
@pytest.mark.parametrize("constant", [False, True])
def test_compact_transitions_and_nonzero_modes(constant):
    b, t, tau = 23, 701, 3
    x = torch.arange(12, dtype=torch.int8).view(-1, 1, 1).expand(-1, t, 1).clone()
    if not constant:
        rare = x[1:, ::17]
        rare.random_(b, generator=torch.Generator().manual_seed(7))
    sizes = torch.full((len(x),), b)
    args = x, len(x), b, sizes, tau, "cpu"
    kernel = get_kernel("MTL-HTE")
    assert kernel._input(x[:, :, 0], tau, b)[0] == "compact"
    cpu = get_kernel("CPU-Kernel").compute_pairfree(*args)
    np.testing.assert_allclose(kernel.compute_pairfree(*args, 5, 114), cpu[5:119], atol=8e-7, rtol=1e-5)
    pairs = torch.tensor([[1, 0], [8, 7], [8, 7], [10, 11]])
    result = kernel.compute_single_gpu(x, pairs, b, sizes, tau, None, "cpu")
    np.testing.assert_allclose(result, cpu[[11, 95, 95, 120]], atol=8e-7, rtol=1e-5)


@pytest.mark.skipif(platform.system() != "Darwin", reason="Darwin fenv ABI")
def test_apple_host_arithmetic_restores_denormal_mode():
    from tenex._host_arithmetic import default_host_arithmetic, flushes_subnormals

    original = flushes_subnormals()
    try:
        assert torch.set_flush_denormal(True)
        assert flushes_subnormals()
        with default_host_arithmetic():
            assert not flushes_subnormals()
            with default_host_arithmetic():
                assert not flushes_subnormals()
        assert flushes_subnormals()
    finally:
        torch.set_flush_denormal(original)


@metal
@pytest.mark.parametrize("b,t", [(1, 2), (2, 40), (11, 459), (20, 127), (23, 7490), (1024, 159)])
def test_metal_exact_joint_counts(b, t):
    x = torch.randint(b, (9, t, 2), dtype=torch.int16, generator=torch.Generator().manual_seed(32))
    x[0] = 0
    sizes = torch.full((len(x),), b)
    args = x, len(x), b, sizes, 1, "cpu"
    cpu = get_kernel("CPU-Kernel").compute_pairfree(*args)
    exact = get_kernel("MTL-HTE-EX")
    np.testing.assert_array_equal(exact.compute_pairfree(*args, 4, 36), cpu[4:40])
    pairs = torch.tensor([[1, 0], [5, 6], [5, 6], [8, 7]])
    actual = exact.compute_single_gpu(x, pairs, b, sizes, 1, None, "cpu")
    np.testing.assert_array_equal(actual, cpu[[8, 45, 45, 71]])


@metal
@pytest.mark.parametrize("mapped", [False, True])
def test_gaussian_bitwise(mapped, tmp_path):
    x = sample().astype(np.float64)
    x[4] = 0
    x[7, 2:] = x[2, :-2]
    options = dict(sources=["v1", "v2", "v4", "v7"])
    if mapped:
        options.update(storage="mmap", storage_dir=tmp_path)
    for est in (tx.GaussianTE(tau=2), tx.GaussianTE(history=3, source_lags=(0, 2), history_step=2,
                                                  conditions=x[:1], segments=[0, 101], target_tile=7)):
        a = est(x, device="metal", **options)
        b = est(x, device="cpu", **options)
        assert a.kernel == "MTL-GTE"
        for key in ("matrix", "partial_correlation", "p_values"):
            assert torch.equal(getattr(a, key), getattr(b, key))


@metal
def test_gaussian_products_tiling_and_subnormals():
    from tenex.kernels.metal_gaussian import MetalMoments
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(18, 71)), rng.normal(size=(13, 71))
    x[0] *= 1e-308
    expected = np.zeros((len(x), len(y)))
    for i in range(x.shape[1]):
        expected += x[:, i, None] * y[:, i]
    out = np.empty_like(expected)
    arguments = tuple(map(torch.from_numpy, (x, y, out)))
    MetalMoments(4096)(*arguments)
    np.testing.assert_array_equal(out.view("uint64"), (expected / x.shape[1]).view("uint64"))
    with pytest.raises(ValueError, match="two rows"):
        MetalMoments(100)(*arguments)


@metal
@pytest.mark.parametrize("mode", ["target", "summaries"])
@pytest.mark.parametrize("bins", [2, 3, 4])
def test_multivariate_joint_counts(mode, bins):
    x = np.random.default_rng(4).poisson(3, (20, 11, 9))
    est = tx.MultivariateHistogramTE(conditioning=mode, num_bins=bins, clr=True, batch_cells=6,
                                     batch_targets=3, n_components=2 if mode == "summaries" else 0)
    a, b = [est(x, device=d, sources=[1, 2, 4]) for d in ("metal", "cpu")]
    assert a.kernel == ("MTL-mHTE" if mode == "summaries" else "MTL-HTE")
    assert torch.equal(a.matrix, b.matrix)
    assert torch.equal(a.clr, b.clr)


@metal
@pytest.mark.parametrize("method,taus", [("mc", None), ("pooled", None), ("scaled_chi2", (1, 3))])
def test_metal_surrogate_scores(monkeypatch, method, taus):
    from tenex.kernels.metal import MetalExactKernel
    calls = []
    original = MetalExactKernel.compute_single_gpu

    def record(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MetalExactKernel, "compute_single_gpu", record)
    sel = tx.SurrogateTest(n_surrogates=10, p_method=method, taus=taus, alpha=0.5)
    a = (tx.HistogramTE(kernel="MTL-HTE-EX") | sel)(sample(), device="metal", keep_statistics=True)
    b = (tx.HistogramTE() | sel)(sample(), device="cpu", keep_statistics=True)
    assert len(calls) >= 10
    for field in ("observed_te", "effective_te", "p_values"):
        torch.testing.assert_close(getattr(a, field), getattr(b, field), atol=1e-7, rtol=1e-6, equal_nan=True)
    assert torch.equal(a.grn.pairs, b.grn.pairs)


@metal
def test_metal_transforms_and_selectors():
    x = sample()
    m = tx.HistogramTE(kernel="MTL-HTE-EX")
    cpu = tx.HistogramTE()(x, device="cpu")
    assert torch.equal((m | tx.CLR())(x, device="metal").matrix, tx.CLR()(cpu, device="cpu").matrix)
    nd = tx.NetworkDeconvolution(solve="library")
    torch.testing.assert_close((m | nd)(x, device="metal").matrix, nd(cpu, device="cpu").matrix,
                               rtol=1e-5, atol=1e-6)
    assert (m | tx.TRACE(n_surrogates=4))(x, device="metal").method == "trace"
    assert (tx.GaussianTE() | tx.FDR(use_p_values=True))(x, device="metal").method == "fdr"


@metal
def test_exact_occupied_rows_and_variable_bin_counts():
    rng = np.random.default_rng(51)
    x = rng.integers(0, 37, size=(17, 753, 1), dtype=np.int16)
    x[:, ::2] = 0
    x[1::2] %= 12
    bins = torch.from_numpy(x)
    args = (bins, len(x), 37, bins.amax(dim=(1, 2)).long() + 1, 1, "cpu")
    cpu = get_kernel("CPU-Kernel").compute_pairfree(*args)
    np.testing.assert_array_equal(cpu, get_kernel("MTL-HTE-EX").compute_pairfree(*args))


def test_metal_extended_paths_require_hardware(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for est in (tx.GaussianTE(), tx.CLR(), tx.NetworkDeconvolution()):
        with pytest.raises(RuntimeError, match="Metal requires"):
            est(sample(), device="metal")
    with pytest.raises(RuntimeError, match="Metal requires"):
        tx.MultivariateHistogramTE()(np.ones((2, 10, 5)), sources=[0], device="metal")


@metal
@pytest.mark.parametrize("samples", [1, 31, 32, 33, 458, 1024, 1025, 2049])
def test_binary_word_boundaries(samples):
    x = torch.randint(2, (12, samples + 3, 1), dtype=torch.int8,
                      generator=torch.Generator().manual_seed(1234))
    sizes = torch.full((12,), 2)
    args = x, len(x), 2, sizes, 3, "cpu"
    expected = get_kernel("CPU-Kernel").compute_pairfree(*args)
    binary = get_kernel("MTL-HTE-B2")
    np.testing.assert_allclose(binary.compute_pairfree(*args, 5, 67), expected[5:72],
                               rtol=1e-5, atol=8e-7)
    pairs = torch.tensor([[0, 1], [11, 9], [0, 1]])
    actual = binary.compute_single_gpu(x, pairs, 2, sizes, 3, None, "cpu")
    np.testing.assert_allclose(actual, expected[[0, 130, 0]], rtol=1e-5, atol=8e-7)


@metal
@pytest.mark.parametrize("width", [32, 1024, 1025, 2051])
def test_shared_binary_public_api(width):
    # Cross both a packed-word and a SIMD layout boundary with non-unit lag.
    x = np.random.default_rng(711).normal(size=(129, width+3)).astype("f")
    x[0], x[1] = 1, 0
    est = tx.HistogramTE(binarization="detection", tau=3, backend="torch")
    expected = est(x, device="cpu")
    actual = est(x, device="metal")
    assert actual.kernel == "MTL-HTE-B2"
    torch.testing.assert_close(actual.matrix, expected.matrix, atol=1e-6, rtol=1e-5)
    assert torch.equal(actual.bins, expected.bins)
    view = actual.matrix.T
    saved = view.clone()
    del actual
    est(-x, device="metal")
    assert torch.equal(view, saved)


@metal
@pytest.mark.parametrize("small", [95, 96, 110, 128])
def test_mixed_histogram_tables(small):
    n = 128
    rng = np.random.default_rng(42)
    x = rng.integers(0, 9, size=(n, 243, 2), dtype=np.int8)
    x[rng.permutation(n)[:small]] %= 4
    data = torch.from_numpy(x)
    counts = data.amax((1, 2)).int() + 1
    args = (data, n, 9, counts, 3, "cpu")
    ref = get_kernel("CPU-Kernel").compute_pairfree(*args)
    out = get_kernel("MTL-HTE").compute_pairfree(*args)
    np.testing.assert_allclose(out, ref, atol=1e-6, rtol=1e-5)


@metal
def test_plan_threadgroup_reuse_and_isolation():
    from tenex.kernels.metal import _calibration
    x = np.random.default_rng(50).normal(size=(96, 211)).astype("f")
    pipe = tx.Pipeline([tx.HistogramTE(binning="FSBQ", num_bins=4, backend="torch")])
    plan = _calibrate(pipe, x, exact=False, repeats=1)
    assert plan.explain()["threadgroups"]
    assert all(g in (32, 64, 128, 256) for _, g in plan.threadgroups)
    torch.testing.assert_close(plan(x).matrix, pipe(x, device="cpu").matrix, atol=1e-6, rtol=1e-5)
    assert _calibration.get() is None


@metal
@pytest.mark.parametrize("b", [3, 4, 5, 16, 21, 64])
def test_sparse_zero_cell_with_tiles_and_offsets(b):
    rng = np.random.default_rng(830)
    a = np.zeros((18, 1025, 1), np.int8)
    a[:, ::7, 0] = rng.integers(b, size=a[:, ::7, 0].shape)
    a[:, :b, 0] = np.arange(b)
    a[0] = 0
    x = torch.from_numpy(a)
    counts = x.amax((1, 2)).int()+1
    args = (x, len(x), b, counts, 7, "cpu")
    expected = get_kernel("CPU-Kernel").compute_pairfree(*args, 33, 45)
    result = get_kernel("MTL-HTE").compute_pairfree(*args, 33, 45)
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-5)


@metal
def test_concurrent_shared_matrices_across_dispatch_boundaries():
    from concurrent.futures import ThreadPoolExecutor
    from tenex.kernels.cpu_kernel import _load_module
    from pathlib import Path

    native = _load_module()
    if not hasattr(native, "apple_packed_scores"):
        pytest.skip("requires Apple native wheel")
    rng = np.random.default_rng(64)
    cases = [torch.from_numpy(rng.normal(size=(width+2, 514)).astype("f").T)
             for width in (128, 1025, 1056)]
    indices = torch.tensor([[0, 2], [511, 512], [512, 511], [513, 510], [513, 512]])

    def score(x):
        return native.apple_packed_scores(x, 2, str(Path(tx.__file__).parent))

    references = [score(x) for x in cases]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for x, ref, result in zip(cases, references, pool.map(score, cases)):
            assert torch.equal(result, ref)
            assert not result.diagonal().count_nonzero()
            bins = (x > 0).to(torch.int8).contiguous()[:, :, None]
            expected = get_kernel("CPU-Kernel").compute_single_gpu(
                bins, indices, 2, torch.full((len(x),), 2), 2, None, "cpu")
            np.testing.assert_allclose(result[indices[:, 1], indices[:, 0]], expected,
                                       atol=1e-6, rtol=1e-5)


@metal
@pytest.mark.parametrize("bins,length,lag,rate", [
    (3, 255, 1, 0.1), (4, 256, 3, 0.0), (5, 459, 7, 0.06),
    (3, 1024, 2, 0.25), (4, 2048, 9, 0.45), (5, 257, 1, 1.0)])
def test_native_histogram_sparse_and_strided(bins, length, lag, rate):
    from tenex.kernels.cpu_kernel import _load_module
    from pathlib import Path

    native = _load_module()
    if not hasattr(native, "apple_histogram_scores"):
        pytest.skip("requires native Metal histogram")
    rng = np.random.default_rng(49)
    x = rng.integers(1, bins, size=(length+lag, 129), dtype=np.int8)
    x[rng.random(x.shape) >= rate] = 0
    x[:, 0] = 0
    x[-lag:, 1] = bins-1
    data = torch.from_numpy(x.T)
    args = (data.contiguous()[:, :, None], len(data), bins, torch.full((len(data),), bins), lag, "cpu")
    expected = get_kernel("CPU-Kernel").compute_pairfree(*args)
    matrices = []
    for group in (32, 64, 128, 256):
        matrix = native.apple_histogram_scores(data, lag, bins, group, True, str(Path(tx.__file__).parent))
        assert not matrix.diagonal().count_nonzero()
        matrices.append(matrix)
    for matrix in matrices:
        np.testing.assert_allclose(matrix.T.numpy()[~np.eye(len(data), dtype=bool)], expected,
                                   atol=1e-6, rtol=1e-5)
    data[0, 0] = -1
    with pytest.raises(RuntimeError, match="bin out of range"):
        native.apple_histogram_scores(data, lag, bins, 64, True, str(Path(tx.__file__).parent))


@metal
def test_native_histogram_public_output_and_tune():
    from tenex.kernels.cpu_kernel import _load_module

    if not hasattr(_load_module(), "apple_histogram_scores"):
        pytest.skip("requires native Metal histogram")
    x = np.random.default_rng(404).normal(size=(514, 301)).astype("f")
    est = tx.HistogramTE(binning="FSBN", num_bins=4, backend="torch")
    ref = est(x, device="cpu")
    result = est(x, device="metal")
    assert "shared matrix" in result.backend_reason
    torch.testing.assert_close(result.matrix, ref.matrix, rtol=1e-5, atol=1e-6)
    plan = _calibrate(tx.Pipeline([est]), x, exact=False, repeats=1)
    assert plan.threadgroups
    torch.testing.assert_close(plan(x).matrix, ref.matrix, rtol=1e-5, atol=1e-6)


@metal
def test_native_gaussian_workspace_budget_and_tail(monkeypatch):
    from tenex import gaussian_te as gt
    from tenex.kernels.metal_gaussian import MetalMoments

    if not getattr(gt._module(False), "apple_moment_plan", False):
        pytest.skip("requires native Gaussian Metal extension")

    def unexpected(*args):
        pytest.fail("the native Metal plan must not call the staged Python product")

    monkeypatch.setattr(MetalMoments, "__call__", unexpected)
    x = np.random.default_rng(207).normal(size=(13, 79)).astype("f")
    src = np.array([0, 1, 4, 8, 11])
    opts = dict(segments=[0, 35], source_lags=(0, 2), history=3, history_step=2, target_tile=5)
    expected = gt.compute(x, src, [], **opts)
    for room in (4096, 65536):
        got = gt.compute(x, src, [], metal=True, max_gpu_memory=room, **opts)
        for key in ("te_bits", "partial_correlation", "p_value"):
            np.testing.assert_array_equal(got[key].view("u1"), expected[key].view("u1"))
    with pytest.raises(ValueError, match="two rows"):
        gt.compute(x, src, [], metal=True, max_gpu_memory=32, **opts)


@metal
def test_native_gaussian_parallel_fits():
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(115)
    series = [rng.normal(size=(27, t)).astype("f") for t in (127, 167, 199)]
    estimator = tx.GaussianTE(target_tile=7, history=2)
    expected = [estimator(x, device="cpu") for x in series]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for cpu, gpu in zip(expected, pool.map(lambda x: estimator(x, device="metal"), series)):
            for field in ("matrix", "partial_correlation", "p_values"):
                torch.testing.assert_close(getattr(cpu, field), getattr(gpu, field), rtol=0, atol=0)


@metal
@pytest.mark.parametrize("history,tile,room,reverse", [
    (1, 37, 1 << 20, False),
    (3, 37, 1 << 20, False),
    (2, 9, 1 << 20, False),
    (1, 37, 8192, False),
    (3, 37, 1 << 20, True),
])
def test_gaussian_shared_lag_zero(history, tile, room, reverse):
    from tenex import gaussian_te as gt
    if not getattr(gt._module(False), "apple_moment_plan", False):
        pytest.skip("requires native Gaussian Metal extension")
    rng = np.random.default_rng(714)
    x = rng.normal(size=(37, 193))
    x[2] = 1
    x[13] = x[6]
    src = np.arange(len(x))
    if reverse:
        src = src[::-1].copy()
    opts = dict(history=history, target_tile=tile, segments=[0, 97],
                conditions=rng.normal(size=(2, 193)))
    cpu = gt.compute(x, src, [], **opts)
    gpu = gt.compute(x, src, [], metal=True, max_gpu_memory=room, **opts)
    for name in ("te_bits", "partial_correlation", "p_value"):
        np.testing.assert_array_equal(cpu[name].view("u8"), gpu[name].view("u8"))


@metal
def test_gaussian_shared_future_short_segments_and_tail():
    from tenex import gaussian_te as gt
    if not getattr(gt._module(False), "apple_moment_plan", False):
        pytest.skip("requires native Gaussian Metal extension")
    x = np.random.default_rng(421).standard_normal((205, 23)).T
    original = x.copy()
    options = dict(tau=4, segments=[0, 3, 83, 87, 153], target_tile=7)
    src = np.arange(len(x))
    cpu = gt.compute(x, src, [], **options)
    gpu = gt.compute(x, src, [], metal=True, **options)
    for name in ("te_bits", "partial_correlation", "p_value"):
        np.testing.assert_array_equal(cpu[name].view("u8"), gpu[name].view("u8"))
    np.testing.assert_array_equal(x, original)


@metal
def test_gaussian_shared_history_budget_boundaries():
    """Exercise staged, product-only, input-only and fully shared panels."""
    from tenex import gaussian_te as gt
    if not getattr(gt._module(False), "apple_moment_plan", False):
        pytest.skip("requires native Gaussian Metal extension")
    x = np.random.default_rng(511).standard_normal((23, 133))
    src = np.arange(23)
    opts = dict(history=3, history_step=2, tau=2, segments=[0, 3, 75], target_tile=7)
    ref = gt.compute(x, src, [], **opts)
    samples = (72 - 6) + (58 - 6)
    base = (23 + 7) * samples + 23 * 7
    extra_targets, extra_products = 2 * 7 * samples, 3 * 23 * 7
    for words in (base - 1, base, base + extra_products, base + extra_targets,
                  base + extra_targets + extra_products - 1, base + extra_targets + extra_products):
        got = gt.compute(x, src, [], metal=True, max_gpu_memory=8 * words, **opts)
        for key in ("te_bits", "partial_correlation", "p_value"):
            np.testing.assert_array_equal(got[key].view("u8"), ref[key].view("u8"))


@metal
def test_shared_gaussian_strides_filtered_lags_and_conditions():
    from pathlib import Path
    from tenex import gaussian_te as gt
    native = gt._module(False)
    if not getattr(native, "apple_moment_plan", False):
        pytest.skip("requires native Gaussian Metal extension")
    rng = np.random.default_rng(953)
    x = torch.from_numpy(rng.normal(size=(283, 27))).T[1::2]
    cond = torch.from_numpy(rng.normal(size=(566, 3)))[::2].T
    old_x, old_cond = x.clone(), cond.clone()
    args = (x, cond, torch.tensor([0, 5, 104, 108, 176]), torch.tensor([9, 0, 4, 2]),
            3, 3, True, 2, torch.tensor([1, 5]), False, 5)
    ref = native.compute(*args)
    for room in (8192, 2**20):
        gpu = native.compute(*args, cross_moments=(str(Path(tx.__file__).parent), room))
        assert gpu[-1] == ref[-1]
        for a, b in zip(gpu[:3], ref[:3]):
            assert torch.equal(a.view(torch.int64), b.view(torch.int64))
    assert torch.equal(x, old_x)
    assert torch.equal(cond, old_cond)


@metal
@pytest.mark.parametrize("sample_major", [True, False])
def test_gaussian_metal_preserves_sample_major_storage(monkeypatch, sample_major):
    from tenex import gaussian_te as gt
    native = gt._module(False)
    if not getattr(native, "apple_moment_plan", False):
        pytest.skip("requires native Gaussian Metal extension")
    data = np.random.default_rng(665).standard_normal((163, 17))
    data.flags.writeable = False
    arr = data if sample_major else data.T
    src = np.array([1, 7, 3])
    opts = dict(history=2, sample_major=sample_major, segments=[0, 73], conditions=data[:, 4])
    ref = gt.compute(arr, src, [], **opts)
    original = native.compute
    seen = []

    def check_storage(rows, *args, **kwargs):
        seen.append(rows.data_ptr())
        return original(rows, *args, **kwargs)

    monkeypatch.setattr(native, "compute", check_storage)
    got = gt.compute(arr, src, [], metal=True, **opts)
    assert seen == [data.ctypes.data]
    for key in ("te_bits", "partial_correlation", "p_value"):
        np.testing.assert_array_equal(got[key].view("u8"), ref[key].view("u8"))


@metal
@pytest.mark.parametrize("bins,length,hot", [(10, 4095, False), (10, 4096, True),
                                              (12, 4517, False), (16, 8193, True)])
def test_histogram_unrolled_tail(bins, length, hot):
    from pathlib import Path
    from tenex.kernels.cpu_kernel import _load_module

    native = _load_module()
    if not hasattr(native, "apple_histogram_scores"):
        pytest.skip("requires native Metal histogram")
    rng = np.random.default_rng(411)
    lag = 5
    x = rng.integers(0, bins, size=(17, length + lag), dtype=np.int8)
    if hot:
        x[rng.random(x.shape) < .8] = 0
    data = torch.from_numpy(x)
    expected = get_kernel("CPU-Kernel").compute_pairfree(
        data[:, :, None], len(data), bins, torch.full((len(data),), bins), lag, "cpu")
    for group in (32, 64, 128, 256):
        matrix = native.apple_histogram_scores(data, lag, bins, group, hot, str(Path(tx.__file__).parent))
        np.testing.assert_allclose(matrix.T.numpy()[~np.eye(len(data), dtype=bool)], expected,
                                   atol=1e-6, rtol=1e-5)
