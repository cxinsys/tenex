"""Direct NVIDIA solver gates, separate from full-pipeline certification."""
from pathlib import Path

import numpy as np
import pytest
import torch

from tenex.pseudotime._ext import ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


@pytest.mark.parametrize("shape", [(80, 3), (151, 129), (129, 151), (17, 1), (2, 3)])
def test_direct_cuda_pc1_axis_matches_svd_and_is_repeatable(shape):
    x = np.random.default_rng(174).normal(size=shape)
    centered = x - x.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    expected = 10 * singular[0] / np.sqrt(shape[0] - 1) * vt[0]
    device_x = torch.tensor(x, device="cuda")
    actual = ext("cuda").slingshot_pc1_displacement_cuda(device_x)
    repeated = ext("cuda").slingshot_pc1_displacement_cuda(device_x)
    assert actual.is_cuda
    assert torch.equal(actual, repeated)
    # Singular-vector signs are mathematically arbitrary. Full Slingshot
    # orientation is a separate gate and is NOT certified by this axis test.
    aligned = actual.cpu().numpy()
    if np.dot(aligned, expected) < 0:
        aligned = -aligned
    np.testing.assert_allclose(aligned, expected, atol=1e-11, rtol=1e-10)


def _covariance_inputs(d=10):
    rng = np.random.default_rng(643)
    x = rng.normal(size=(4, 31, d)) + np.arange(4)[:, None, None]
    return x.mean(axis=1), np.stack([np.cov(part, rowvar=False) for part in x]), np.full(4, 31)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("regularized", [False, True])
def test_direct_cuda_covariance_matches_reference_solve(full, regularized):
    centers, covariance, counts = _covariance_inputs()
    c, v, n = [torch.tensor(value, device="cuda") for value in (centers, covariance, counts)]
    result = ext("cuda").slingshot_covariance_distances_cuda(c, v, n, full, regularized)
    repeated = ext("cuda").slingshot_covariance_distances_cuda(c, v, n, full, regularized)
    assert all(value.is_cuda for value in result)
    for first, second in zip(result, repeated):
        if first.dtype == torch.bool:
            assert torch.equal(first, second)
        else:
            assert torch.equal(first.view(torch.int64), second.view(torch.int64))
    raw, floored, rcond, flags = [value.cpu().numpy() for value in result]
    assert not flags.any()
    for i in range(4):
        for j in range(i):
            matrix = covariance[i] + covariance[j]
            if not full:
                matrix = np.diag(np.diag(matrix))
            distance, _, _ = ext("cpu").slingshot_reference_solve_native(
                torch.tensor(matrix), torch.tensor(centers[i] - centers[j]))
            assert raw[i, j] == pytest.approx(distance.item(), rel=1e-12, abs=1e-12)
            assert rcond[i, j] == pytest.approx(1 / np.linalg.cond(matrix, 1), rel=1e-12)
    np.testing.assert_array_equal(raw, raw.T)
    np.testing.assert_array_equal(raw, floored)


def test_direct_cuda_regularized_singular_covariance():
    centers = torch.tensor([[0., 0.], [1., 1.]], dtype=torch.float64, device="cuda")
    covariance = torch.zeros((2, 2, 2), dtype=torch.float64, device="cuda")
    counts = torch.tensor([1, 1], device="cuda")
    with pytest.raises(RuntimeError, match="zero pivot"):
        ext("cuda").slingshot_covariance_distances_cuda(centers, covariance, counts, True, False)
    raw, _, _, flags = ext("cuda").slingshot_covariance_distances_cuda(
        centers, covariance, counts, True, True)
    assert flags[0, 1] and flags[1, 0]
    assert torch.isfinite(raw).all()


def test_direct_cuda_pc1_rejects_nonfinite_without_fallback():
    x = torch.randn((12, 3), dtype=torch.float64, device="cuda")
    x[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="finite"):
        ext("cuda").slingshot_pc1_displacement_cuda(x)


@pytest.mark.parametrize("seed", [1, 174, 20261016])
def test_one_coordinate_pc1_preserves_dgesdd_positive_rotation(seed):
    x = np.random.default_rng(seed).normal(size=(17, 1))
    actual = ext("cuda").slingshot_pc1_displacement_cuda(torch.tensor(x, device="cuda"))
    assert actual.item() > 0.
    assert actual.item() == pytest.approx(10 * x.std(ddof=1), rel=1e-12)


def test_direct_cuda_linalg_uses_callers_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(60, dtype=torch.float64, device="cuda").reshape(20, 3)
        actual = ext("cuda").slingshot_pc1_displacement_cuda(x)
    stream.synchronize()
    assert torch.isfinite(actual).all()


@pytest.mark.source_tree
def test_direct_cuda_solver_source_has_no_host_numeric_path():
    source = Path(__file__).resolve().parents[1] / "tenex/csrc/slingshot_linalg_cuda.cu"
    text = source.read_text()
    assert text.count("cudaMemcpyDeviceToHost") == 1
    assert "int status_on_host(const int* flag" in text
    for forbidden in ("torch::kCPU", "linalg_solve", "linalg_svd", "dgesdd(", "dgesv("):
        assert forbidden not in text
