"""CUDA neighbor validation and float32 candidate-overflow regression tests."""

import numpy as np
import pytest
import torch

from tenex.pseudotime._ext import ext


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize("scale", [1e20, 1e30])
@pytest.mark.parametrize("dimensions", [3, 20])
def test_brute_metric_candidate_overflow_matches_reference(scale, dimensions):
    """Brute-force candidates near overflow against scikit-learn."""
    neighbors = pytest.importorskip("sklearn.neighbors")
    data = np.random.default_rng(561).normal(size=(93, dimensions)) * scale
    reference_distance, reference_indices = neighbors.NearestNeighbors(
        n_neighbors=15, algorithm="brute", n_jobs=1).fit(data).kneighbors(data)
    # the ddot order of the SciPy BLAS that scikit-learn calls on this CPU
    from tenex.pseudotime._blas import blas_profile
    tensor = torch.as_tensor(data, device="cuda")
    raw = ext().knn(tensor, 15, 15, 32, blas_profile("scipy")[0], False, 1, 256, 1, 0)
    assert int(raw[3][0]) == len(data)
    np.testing.assert_array_equal(raw[0].cpu().numpy(), reference_indices)
    np.testing.assert_array_equal(raw[1].cpu().numpy().view(np.uint32),
                                  reference_distance.astype(np.float32).view(np.uint32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale", [1e20, 1e30])
@pytest.mark.parametrize("n,dimensions,k,candidates", [(4, 1, 2, 4), (93, 3, 15, 16), (93, 3, 15, 64)])
def test_candidate_overflow_uses_gpu_float64_scan(dtype, scale, n, dimensions, k, candidates):
    neighbors = pytest.importorskip("sklearn.neighbors")
    data = (np.random.default_rng(214).normal(size=(n, dimensions)) * scale).astype(dtype)
    reference_distance, reference_indices = neighbors.KDTree(data, leaf_size=30).query(data, k=k)
    tensor = torch.as_tensor(data, device="cuda")
    raw = ext().knn(tensor, k, k, candidates, 0, False, 1, 256, 1, 1)
    assert int(raw[3][0]) == n
    np.testing.assert_array_equal(raw[0].cpu().numpy(), reference_indices)
    np.testing.assert_array_equal(np.sqrt(raw[2].cpu().numpy()).view(np.uint64),
                                  reference_distance.view(np.uint64))
    assert torch.isfinite(raw[1]).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_cuda_knn_rejects_nonfinite_before_computation(dtype, bad):
    data = torch.tensor([[0.0], [bad], [1.0]], dtype=dtype, device="cuda")
    with pytest.raises(ValueError, match="only finite"):
        ext().knn(data, 2, 2, 3, 0, False, 1, 256, 1, 1)
    valid = torch.tensor([[0.0], [1.0], [2.0]], dtype=dtype, device="cuda")
    assert torch.isfinite(ext().knn(valid, 2, 2, 3, 0, False, 1, 256, 1, 1)[2]).all()


@pytest.mark.parametrize("metric", [0, 1])
def test_unrepresentable_float64_distances_fail_without_poisoning_device(metric):
    data = torch.tensor([[-1e200], [0.0], [1e200]], dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="finite|nonfinite"):
        ext().knn(data, 2, 2, 3, 0, False, 1, 256, 1, metric)
    valid = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64, device="cuda")
    assert torch.isfinite(ext().knn(valid, 2, 2, 3, 0, False, 1, 256, 1, metric)[2]).all()


@pytest.mark.parametrize("shape", [(0, 4), (4, 0)])
def test_empty_knn_input_is_rejected(shape):
    with pytest.raises(ValueError, match="rows.*column"):
        ext().knn(torch.empty(shape, device="cuda"), 1, 1, 2, 0, False, 1, 256, 1, 1)


@pytest.mark.parametrize("metric", [0, 1])
def test_nondefault_stream_and_noncontiguous_input(metric):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        matrix = torch.arange(128 * 12, device="cuda", dtype=torch.float64).reshape(128, 12)
        data = torch.sin(matrix[:, ::2] * 0.071)
        # Retain a genuinely strided input after the elementwise calculation.
        data = torch.stack([data, data], dim=2)[:, :, 0]
        assert not data.is_contiguous()
        actual = ext().knn(data, 15, 15, 32, 0, False, 1, 256, 1, metric)
        expected = ext().knn(data.contiguous(), 15, 15, 32, 0, False, 1, 256, 1, metric)
    stream.synchronize()
    for index in (0, 1, 2):
        assert torch.equal(actual[index], expected[index])
