from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Accelerator and backend selection of TransferEntropyEngine."""

import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tenex as tnx

native_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("tenex._ext.native_pipeline") is None,
    reason="the native CUDA extension is not installed",
)


def _data(seed=11, n=12, t=211):
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 0.9, size=(n, t)).astype(np.float32)
    data[rng.random(data.shape) < 0.5] = 0.0
    return np.ascontiguousarray(data), np.array([f"g{i}" for i in range(n)])


def _many_bins(seed=5, n=10, t=4000):
    # Heavy tails give genes with more bins than any device limit.
    rng = np.random.default_rng(seed)
    data = np.abs(rng.standard_cauchy(size=(n, t))).astype(np.float32)
    return np.ascontiguousarray(data), np.array([f"g{i}" for i in range(n)])


def test_engine_rejects_unknown_accelerator_and_backend():
    data, names = _data()
    with pytest.raises(ValueError, match="accelerator"):
        _TransferEntropyEngine(data, names, accelerator="tpu")
    with pytest.raises(ValueError, match="backend"):
        _TransferEntropyEngine(data, names, backend="jax")
    engine = _TransferEntropyEngine(data, names)
    with pytest.raises(ValueError, match="backend"):
        engine.compute(accelerator="cpu", backend="jax")


def test_native_backend_on_cpu_and_rejects_torch_settings():
    data, names = _data()
    engine = _TransferEntropyEngine(data, names, accelerator="cpu")
    assert engine.compute(backend="native").backend == "native"
    with pytest.raises(ValueError, match="CPU"):
        engine.compute(backend="native", binning_method="FSBQ")
    with pytest.raises(ValueError, match="kernel"):
        engine.compute(backend="native", kernel="Scatter-Add")


def test_engine_accelerator_is_the_default_of_compute():
    data, names = _data()
    engine = _TransferEntropyEngine(data, names, accelerator="cpu")
    result = engine.compute()
    assert result.backend == "native"
    assert result.kernel == "CPU-Kernel"


@native_cuda
@pytest.mark.parametrize(
    "options",
    [{}, {"coarsening": False}, {"bin_max_fix": 24}],
    ids=["auto", "exact", "max24"],
)
@pytest.mark.parametrize("make", [_data, _many_bins], ids=["few", "many"])
def test_native_backend_matches_torch_backend(make, options):
    data, names = make()
    engine = _TransferEntropyEngine(
        data, names, accelerator="cuda", devices=[0])
    native = engine.compute(**options)
    reference = engine.compute(backend="torch", **options)

    assert native.backend == "native"
    assert native.kernel == reference.kernel
    assert reference.backend == "torch"
    np.testing.assert_array_equal(native.matrix, reference.matrix)
    np.testing.assert_array_equal(native.bins, np.asarray(reference.bins))
    assert native.bins.dtype == np.asarray(reference.bins).dtype
    np.testing.assert_array_equal(native.n_bins, np.asarray(reference.n_bins))
    assert native.bin_max == reference.bin_max
    assert native.bin_max_alg == reference.bin_max_alg


@native_cuda
def test_native_backend_with_sources_matches_torch_backend():
    data, names = _data()
    engine = _TransferEntropyEngine(
        data, names, sources=names[:4], accelerator="cuda", devices=[0])
    native = engine.compute(coarsening=False)
    reference = engine.compute(backend="torch", coarsening=False)
    np.testing.assert_array_equal(native.matrix, reference.matrix)


@native_cuda
@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="two CUDA devices are required")
@pytest.mark.parametrize(
    "options", [{}, {"coarsening": False}], ids=["auto", "exact"])
def test_native_backend_on_two_gpus_matches_one_gpu(options):
    data, names = _many_bins()
    single = _TransferEntropyEngine(
        data, names, accelerator="cuda", devices=[0]).compute(**options)
    multi = _TransferEntropyEngine(
        data, names, accelerator="cuda", devices=[0, 1]).compute(**options)
    assert multi.backend == "native"
    np.testing.assert_array_equal(multi.matrix, single.matrix)
    np.testing.assert_array_equal(multi.bins, single.bins)


@native_cuda
def test_native_result_supports_the_surrogate_test():
    data, names = _data()
    result = _TransferEntropyEngine(
        data, names, accelerator="cuda", devices=[0]).compute()
    reference = _TransferEntropyEngine(
        data, names, accelerator="cuda", devices=[0]).compute(backend="torch")
    native_test = _NetWeaver(result, fdr=0.05).infer(
        "surrogate_test", n_surrogates=20, seed=2)
    torch_test = _NetWeaver(reference, fdr=0.05).infer(
        "surrogate_test", n_surrogates=20, seed=2)
    np.testing.assert_array_equal(native_test.p_values, torch_test.p_values)
