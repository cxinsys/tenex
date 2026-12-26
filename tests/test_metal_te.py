"""Apple Silicon histogram dispatch, host results, and legacy selector compatibility."""
import platform

import numpy as np
import pytest
import torch

import tenex as tx
from tenex.kernels import TEKernel, get_kernel, register, select_kernel
from tenex.transferentropy import TransferEntropyEngine

metal = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64"
    or not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
    reason="requires Apple Silicon with Metal shader support",
)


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
        tx.HistogramTE(kernel="Metal-Histogram", backend="torch")(sample(), device="cpu")


def test_staged_metal_dispatch_returns_host_scores(monkeypatch):
    """Exercise selection and assembly on any host, replacing only the shader call."""
    from tenex.kernels.backends import backends

    def compute(bins, b_max, sizes, tau, offset, count, pairs):
        assert bins.device.type == "cpu"
        return np.full(count, 0.25, dtype=np.float32)

    monkeypatch.setattr(backends.get("metal"), "is_available", lambda: True)
    monkeypatch.setattr(get_kernel("Metal-Histogram"), "_run", compute)
    result = tx.HistogramTE()(sample(), device="metal")
    assert result.kernel == "Metal-Histogram" and result.device.type == "cpu"
    assert result.matrix[0, 1] == 0.25
    assert get_kernel("Metal") is not get_kernel("Metal-Histogram")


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
                                                        "kernel": "metal_histogram"}])
@pytest.mark.parametrize("sources", [None, ["x0", "x4"]])
def test_metal_scores(options, sources):
    kwargs = dict(variable_names=[f"x{i}" for i in range(16)], sources=sources)
    gpu = tx.HistogramTE(**options)(sample(), device="metal", profile=True, **kwargs)
    cpu_opts = {k: v for k, v in options.items() if k != "kernel"}
    cpu = tx.HistogramTE(backend="torch", **cpu_opts)(sample(), device="cpu", **kwargs)
    assert gpu.kernel == ("Metal-Binary" if options == {"bin_max_fix": 2} else "Metal-Histogram")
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
    kernel = get_kernel("Metal-Binary" if b == 2 else "Metal-Histogram")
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
    with pytest.raises(ValueError, match="Metal-Binary"):
        engine.compute(accelerator="metal", kernel="Metal-Binary")
    result = engine.compute(accelerator="metal", density="gaussian")
    assert result.accelerator == "metal" and result.kernel == "Gaussian-Metal"
    with pytest.raises(ValueError, match="segment_standardize"):
        engine.compute(accelerator="metal", density="gaussian", segment_standardize=False)
    with pytest.raises(ValueError, match="devices"):
        engine.compute(accelerator="metal", devices=[0])
    with pytest.raises(ValueError, match="Metal"):
        (tx.GaussianTE() | tx.SurrogateTest()).explain(device="metal")


@metal
def test_dispatch_boundaries_and_bad_indices():
    kernel = get_kernel("Metal-Binary")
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
    kernel = get_kernel("Metal-Histogram")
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
    exact = get_kernel("Metal-Exact")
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
        assert a.kernel == "Gaussian-Metal"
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
    assert a.kernel.endswith("-Metal")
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
    a = (tx.HistogramTE(kernel="Metal-Exact") | sel)(sample(), device="metal", keep_statistics=True)
    b = (tx.HistogramTE() | sel)(sample(), device="cpu", keep_statistics=True)
    assert len(calls) >= 10
    for field in ("observed_te", "effective_te", "p_values"):
        torch.testing.assert_close(getattr(a, field), getattr(b, field), atol=1e-7, rtol=1e-6, equal_nan=True)
    assert torch.equal(a.grn.pairs, b.grn.pairs)


@metal
def test_metal_transforms_and_selectors():
    x = sample()
    m = tx.HistogramTE(kernel="Metal-Exact")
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
    np.testing.assert_array_equal(cpu, get_kernel("Metal-Exact").compute_pairfree(*args))


def test_metal_extended_paths_require_hardware(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for est in (tx.GaussianTE(), tx.CLR(), tx.NetworkDeconvolution()):
        with pytest.raises(RuntimeError, match="Metal requires"):
            est(sample(), device="metal")
    with pytest.raises(RuntimeError, match="Metal requires"):
        tx.MultivariateHistogramTE()(np.ones((2, 10, 5)), sources=[0], device="metal")
