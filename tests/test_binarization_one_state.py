from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Binarized variables with one state: a gene nonzero in every cell ('detection' gives 1 in every sample) and a constant
gene. The TE kernels read dense ranks below the bin count, as the native pipeline: such a gene has bin 0 and one
state, on the CPU and on the GPU, for every binarization of the native pipeline."""
import numpy as np
import pytest
import torch

import tenex as tnx

METHODS = ["detection", "mean", "median", "quantile"]


def _data():
    rng = np.random.default_rng(3)
    x = rng.gamma(0.5, 2.0, size=(7, 300)).astype(np.float32)
    x[rng.random(x.shape) < 0.6] = 0.0
    x[2] = rng.gamma(2.0, 1.0, size=300).astype(np.float32) + 0.1     # nonzero in every cell
    x[4] = 3.0                                                          # constant and nonzero
    x[6] = 0.0                                                          # zero in every cell
    return np.ascontiguousarray(x), np.array([f"g{i}" for i in range(x.shape[0])])


def _dense_ranks(raw):
    out = np.empty(raw.shape, dtype=np.int64)
    for g in range(raw.shape[0]):
        _, out[g] = np.unique(raw[g], return_inverse=True)
    return out


def _expected_bins(x, method):
    raw = tnx.io.binarize(x, method=method, device=torch.device("cpu"), quantile=0.5)[0].numpy()[..., 0]
    return _dense_ranks(raw)


@pytest.mark.parametrize("method", METHODS)
def test_cpu_binarization_with_one_state_variables(method):
    x, names = _data()
    result = _TransferEntropyEngine(x, names, accelerator="cpu").compute(
        backend="torch", binarization=method, quantile=0.5)
    bins = np.asarray(result.bins)[..., 0].astype(np.int64)
    np.testing.assert_array_equal(bins, _expected_bins(x, method))
    n_per_var = np.asarray(result.n_bins)
    np.testing.assert_array_equal(n_per_var, bins.max(axis=1) + 1)
    one_state = np.flatnonzero(n_per_var == 1)
    assert {4, 6} <= set(one_state.tolist()) and (method != "detection" or 2 in one_state)
    matrix = np.asarray(result.matrix)
    assert not matrix[one_state].any() and not matrix[:, one_state].any()
    if method == "detection":
        # the gene nonzero in every cell has the bins of a gene zero in every cell: the same TE matrix
        zeroed = x.copy()
        zeroed[2] = 0.0
        other = _TransferEntropyEngine(zeroed, names, accelerator="cpu").compute(backend="torch",
                                                                                   binarization=method)
        assert np.array_equal(matrix.view(np.uint32), np.asarray(other.matrix).view(np.uint32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("method", METHODS)
def test_gpu_binarization_with_one_state_variables(method):
    x, names = _data()
    native = tnx.native._run_native_pipeline(x, names, device=0, binarization=method, quantile=0.5, coarsening=False,
                                             dpi=False, return_bins=True)
    torch_path = _TransferEntropyEngine(x, names).compute(
        backend="torch", accelerator="cuda", devices=[0], binarization=method, binarization_backend="cuda",
        quantile=0.5, kernel="Adaptive-SMEM", coarsening=False)
    expected = _expected_bins(x, method)
    np.testing.assert_array_equal(np.asarray(native.bin_arrs)[..., 0], expected)
    np.testing.assert_array_equal(np.asarray(torch_path.bins)[..., 0], expected)
    a, b = np.asarray(native.matrix), np.asarray(torch_path.matrix)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    cpu = _TransferEntropyEngine(x, names, accelerator="cpu").compute(
        backend="torch", binarization=method, quantile=0.5)
    np.testing.assert_array_equal(np.asarray(cpu.bins)[..., 0], expected)
