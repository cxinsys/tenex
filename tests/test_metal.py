"""Apple HTE routing, arithmetic, and GPU parity when an Apple GPU is available."""

import os
import platform
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.kernels import get_kernel, select_kernel
from tenex.kernels import _loader, mps as metal
from tenex.transferentropy import TransferEntropyEngine


_HAS_METAL = (sys.platform == "darwin" and platform.machine() == "arm64"
              and torch.backends.mps.is_available())


def _native_installed():
    return _HAS_METAL and hasattr(_loader.load_compiled("te_cpu"), "te_matrix_metal")


@pytest.mark.skipif(os.environ.get("TENEX_METAL") != "1", reason="requires a Metal build")
def test_metal_wheel_has_native_entry():
    assert hasattr(_loader.load_compiled("te_cpu"), "te_matrix_metal")


def _data():
    x = np.random.default_rng(93).normal(size=(6, 509)).astype("f")
    x[1, 2:] = x[0, :-2]
    x[2, ::2] = 0
    x[4] = 1
    return tnx.ExpressionData(x, variable_names=list("ABCDEF"), sources=["F", "A", "E"],
                              segments=[0, 31, 72, 318])


def test_metal_is_explicit():
    assert not get_kernel("MTL-HTE-MPS").auto_selectable
    assert select_kernel(4, False, 0, 0, None, False).name == "CPU-Kernel"
    with pytest.raises(ValueError, match="requires device='mps'"):
        tnx.HistogramTE(backend="torch", kernel="MTL-HTE-MPS")(_data(), device="cpu")
    with pytest.raises(ValueError, match="Native Metal"):
        tnx.HistogramTE(backend="native", binning="FSBW-B")(_data(), device="mps")
    with pytest.raises(ValueError, match="kernel='MTL-HTE-MPS'"):
        tnx.HistogramTE(kernel="CPU-Kernel")(_data(), device="mps")
    with pytest.raises(ValueError, match="mps"):
        tnx.HistogramTE()(_data(), device="mps:1")
    with pytest.raises(ValueError, match="mps"):
        tnx.GaussianTE()(_data(), device="mps")
    with pytest.raises(ValueError, match="mps"):
        TransferEntropyEngine(_data().values, list("ABCDEF"), accelerator="mps").compute(density="gaussian")


@pytest.mark.skipif(_HAS_METAL, reason="needs a host without Metal")
def test_missing_metal_is_an_error():
    with pytest.raises(RuntimeError, match="Apple silicon|Metal GPU"):
        tnx.transfer_entropy(_data(), device=torch.device("mps"))


@pytest.mark.parametrize("options", [{"backend": "torch"}, {"binning": "FSBW-B"},
                                     {"binarization": "mean"}, {"binning_backend": "numpy"}])
def test_failed_staged_dispatch_is_not_retried(monkeypatch, options):
    def fail(*args, **kwargs):
        raise RuntimeError("Metal launch failed")

    monkeypatch.setattr(metal, "require_mps", lambda: None)
    monkeypatch.setattr(get_kernel("MTL-HTE-MPS"), "compute_matrix", fail)
    with pytest.raises(RuntimeError, match="Metal launch failed"):
        tnx.HistogramTE(**options)(_data(), device="mps")


@pytest.mark.parametrize("backend", ["native", "auto"])
@pytest.mark.parametrize("binary", [None, "detection", "median", "quantile"])
def test_native_metal_single_call(monkeypatch, backend, binary):
    calls = []

    def run(data, kp, lag, limit, merge, sources, segments, method, q):
        calls.append(method)
        assert data.shape == (6, 509) and data.is_contiguous() and data.dtype == torch.float32
        assert sorted(sources.tolist()) == [0, 4, 5] and segments.tolist() == [0, 31, 72, 318]
        assert (kp, lag, limit, merge, q) == (0.5, 2, 0, 4, 0.75)
        raise RuntimeError("native launch failed")

    monkeypatch.setattr(metal, "require_mps", lambda: None)
    monkeypatch.setattr(_loader, "load_compiled", lambda name: SimpleNamespace(te_matrix_metal=run))
    for name in ("_binarize", "_discretize"):
        monkeypatch.setattr(TransferEntropyEngine, name, lambda *a, **kw: pytest.fail("staged binning"))
    with pytest.raises(RuntimeError, match="native launch failed"):
        tnx.HistogramTE(backend=backend, tau=2, kernel="MTL-HTE-MPS", bin_max_fix=4,
                        binarization=binary, binarization_kwargs={"q": 0.75})(_data(), device="mps")
    assert calls == [binary or ""]


def test_missing_metal_extension_is_an_error(monkeypatch):
    monkeypatch.setattr(metal, "require_mps", lambda: None)
    monkeypatch.setattr(_loader, "load_compiled", lambda name: SimpleNamespace())
    with pytest.raises(RuntimeError, match="TENEX_METAL=1"):
        tnx.HistogramTE()(_data(), device="mps")


@pytest.mark.parametrize("method", ["fdr", "clr", "nd"])
@pytest.mark.parametrize("devices", [None, "cpu"])
def test_netweaver_reads_metal_scores_on_host(method, devices):
    from tenex.inference.netweaver import NetWeaver
    from tenex.result import TransferEntropyResult

    class MetalTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("mps:0")

        def __array__(self, *args, **kwargs):
            raise AssertionError("MPS scores reached NumPy before the host copy")

        def cpu(self, *args, **kwargs):
            return self.as_subclass(torch.Tensor)

    names = np.array(list("ABCDEF"))
    matrix = torch.rand((6, 6), generator=torch.Generator().manual_seed(9)).fill_diagonal_(0)
    held = matrix.to("mps") if _HAS_METAL else matrix.as_subclass(MetalTensor)
    result = TransferEntropyResult(held, names, accelerator="mps", kernel="MTL-HTE-MPS")
    ref = NetWeaver(matrix.numpy(), variable_names=names, top_k=5).infer(method, devices="cpu")
    for weaver in (NetWeaver(result, top_k=5), NetWeaver(held, variable_names=names, top_k=5)):
        got = weaver.infer(method, devices=devices)
        assert got.plan["device"] == "cpu"
        np.testing.assert_array_equal(got.grn.pairs, ref.grn.pairs)
        np.testing.assert_array_equal(got.grn.edge_scores, ref.grn.edge_scores)
        with pytest.raises(ValueError, match="devices"):
            weaver.infer(method, devices="mps")
    assert result.matrix_device is held


def test_histogram_storage_selection():
    counts = np.array([1, 2, 3, 8, 9, 16, 17, 128, 255], dtype=np.int32)
    rows = np.array([7, 1, 5, 0, 2, 8])
    groups = list(metal._buckets(counts, rows))
    assert sorted(i for _, indices in groups for i in indices.tolist()) == [1, 2, 5, 7, 8]
    assert all(bound == counts[indices.numpy()].max() for bound, indices in groups)
    assert metal._plan(512, 3, 1) == (512, 3)
    assert metal._plan(4096, 3, 1) == (4096, 3)
    assert metal._plan(4097, 7, 4 * 4097 * 2) == (0, 2)
    with pytest.raises(ValueError, match="scratch"):
        metal._plan(4097, 7, 4 * 4097 - 1)
    for n in (0, 2**31):
        with pytest.raises(ValueError, match="lag pairs"):
            metal._terms(n)


@pytest.mark.parametrize("observations", [1, 133, 1_140_000])
def test_fixed_point_sums_match_direct_conditional_information(observations):
    x = np.random.default_rng(41).multinomial(observations, np.full(60, 1/60)).reshape(3, 4, 5)
    ab, bc, b = x.sum(2), x.sum(0), x.sum((0, 2))
    terms = metal._terms(observations).numpy()
    total = terms[x].sum() - terms[ab].sum() - terms[bc].sum() + terms[b].sum()
    a, j, c = np.nonzero(x)
    n = x[a, j, c].astype(np.float64)
    direct = np.sum(n * np.log2(n * b[j] / (ab[a, j] * bc[j, c]))) / observations
    assert abs(total / (1 << 57) - direct) < 1e-13


@pytest.mark.skipif(not _HAS_METAL, reason="requires Apple silicon with an available MPS device")
@pytest.mark.parametrize("options", [
    {}, {"bin_max_fix": 3}, {"bin_max_fix": 4, "coarsening": False}, {"backend": "torch"},
    {"binarization": "detection"}, {"binarization": "median"}, {"bin_max_fix": 2},
    {"binning": "FSBW-B"}, {"binarization": "quantile"},
    {"binning": "FSBQ", "num_bins": 13}, {"binning": "FSBQ", "num_bins": 24},
])
def test_apple_gpu_matches_cpu(options):
    data = _data()
    native = "binning" not in options and "backend" not in options
    if native and not _native_installed():
        pytest.skip("requires a native Metal wheel")
    reference = tnx.HistogramTE(tau=2, **{**options, "backend": "torch"})(data, device="cpu")
    actual = tnx.transfer_entropy(data, tau=2, device="mps", profile=True, **options)
    assert actual.device.type == "mps" and actual.kernel == "MTL-HTE-MPS"
    assert actual.backend == ("native" if native else "torch")
    assert actual.timings["te"] >= 0 and actual.bin_max_alg == reference.bin_max_alg
    assert actual.matrix_numpy(dtype="float64").dtype == np.float64
    host = actual.cpu()
    np.testing.assert_array_equal(host.segments, reference.segments)
    assert torch.equal(host.bins, reference.bins)
    assert torch.equal(host.n_per_var, reference.n_per_var)
    torch.testing.assert_close(host.matrix, reference.matrix, rtol=1e-6, atol=1e-7)
    assert host.matrix[0, 1] > 0
    assert torch.count_nonzero(host.matrix[[1, 2, 3, 4]]) == 0
    assert torch.count_nonzero(host.matrix[:, 4]) == 0
    assert torch.count_nonzero(host.matrix.diag()) == 0
    with pytest.raises(ValueError, match="cpu"):
        tnx.FDR()(actual)
    select = tnx.FDR(top_k=3, dpi_trim=False)
    assert torch.equal(select(host).grn.pairs, select(reference).grn.pairs)


@pytest.mark.skipif(not _HAS_METAL, reason="requires Apple silicon with an available MPS device")
def test_apple_gpu_unfiltered_and_repeatable():
    if not _native_installed():
        pytest.skip("requires a native Metal wheel")
    x = _data().values
    names = list("ABCDEF")
    te = tnx.HistogramTE(tau=2, coarsening=False)
    first = te(x, variable_names=names, device="mps")
    repeat = te(torch.from_numpy(x).to("mps"), variable_names=names, device=torch.device("mps"))
    assert torch.equal(first.cpu().matrix, repeat.cpu().matrix)
    ref = te(x, variable_names=names, device="cpu")
    torch.testing.assert_close(first.cpu().matrix, ref.matrix, rtol=1e-6, atol=1e-7)


def test_metal_shader_is_packaged_and_specialized(monkeypatch):
    # Check the packaged source even on build runners without a Metal device.
    monkeypatch.setattr(torch.mps, "compile_shader", lambda source: source, raising=False)
    for dtype, name in [(torch.int8, "char"), (torch.int16, "short"), (torch.int32, "int")]:
        for local in (0, 512, 4096):
            source = metal._shader.__wrapped__(dtype, local)
            assert "kernel void tenex_hte(" in source
            assert f"#define TNX_BIN {name}\n" in source
            assert f"#define TNX_LOCAL {local}\n" in source


@pytest.mark.skipif(not _HAS_METAL, reason="requires Apple silicon with an available MPS device")
def test_metal_large_tables_and_explicit_limit():
    data = _data().values[:3]
    te = tnx.HistogramTE(binning="FSBQ", num_bins=128, backend="torch")
    result = te(data, device="mps")
    assert result.bin_max == 128 and result.bins.dtype == torch.int16
    torch.testing.assert_close(result.cpu().matrix, te(data, device="cpu").matrix, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="255"):
        tnx.HistogramTE(binning="FSBQ", num_bins=256)(data, device="mps")


@pytest.mark.skipif(not _HAS_METAL, reason="requires Apple silicon with an available MPS device")
@pytest.mark.parametrize("observations", [1, 31, 32, 33, 65, 1023, 1024, 1025])
def test_metal_binary_tail(observations, monkeypatch):
    if not _native_installed():
        pytest.skip("requires a native Metal wheel")
    x = np.random.default_rng(17).integers(0, 2, (4, observations + 2)).astype("f")
    x[-1] = 1
    options = dict(tau=2, binarization="detection")
    ref = tnx.HistogramTE(backend="torch", **options)(x, device="cpu")
    monkeypatch.setattr(torch.mps, "compile_shader", lambda *a: pytest.fail("runtime compilation"), raising=False)
    result = tnx.HistogramTE(backend="native", **options)(x, device="mps")
    assert result.backend == "native" and torch.equal(result.bins, ref.bins)
    torch.testing.assert_close(result.cpu().matrix, ref.matrix, rtol=1e-6, atol=1e-7)
    result.release_device()
    assert result.device.type == "cpu"


@pytest.mark.skipif(not _HAS_METAL, reason="requires Apple silicon with an available MPS device")
def test_native_metal_large_histogram():
    if not _native_installed():
        pytest.skip("requires a native Metal wheel")
    x = np.zeros((4, 4096), dtype="f")
    x[:, :32] = np.arange(1, 33)
    np.random.default_rng(93).shuffle(x[0])
    x[1] = np.roll(x[0], 1)
    x[2] = np.roll(x[0], 2)
    x[3] = 0
    ref = tnx.HistogramTE(backend="torch")(x, device="cpu")
    actual = tnx.HistogramTE()(x, device="mps")
    assert actual.bin_max > 16 and actual.bin_max == ref.bin_max
    torch.testing.assert_close(actual.cpu().matrix, ref.matrix, rtol=1e-6, atol=1e-7)
