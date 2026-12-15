from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Tests for the bin limit applied during FSBW-L binning (TENEX-NCB).

``bin_max_fix`` with ``coarsening=False`` gives a gene whose FSBW-L bins
occupy more values than the limit a wider bin width, so the limit holds without
merging bins.  The other genes keep their FSBW-L bins.
"""

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.fasttenet_discretizer import discretize

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def _heavy_tailed(n=12, T=6000, seed=0):
    """Expression with many FSBW-L bins in some genes and few in others."""
    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(0, 0.01, (n, T)))
    frac = np.linspace(0.0, 0.01, n)[:, None]
    spread = rng.random((n, T)) < frac
    X[spread] = rng.uniform(0, 10, spread.sum())
    X[1] = 3.0  # constant gene
    X[2, : T // 2] = 0.0  # gene with ties
    return X.astype(np.float32), np.array([f'g{i}' for i in range(n)])


def _occupied(values):
    return np.array([np.unique(row).size for row in values[..., 0]])


@pytest.mark.parametrize('limit', [2, 8, 24])
def test_bin_limit_bounds_the_occupied_bins(limit):
    X, _ = _heavy_tailed()
    values, _ = discretize(X, 'fsbw-l', kp=0.5, bin_limit=limit)
    assert values.min() >= 0
    assert _occupied(values).max() <= limit


@pytest.mark.parametrize('limit', [2, 8, 24])
def test_bin_limit_keeps_genes_within_the_limit(limit):
    X, _ = _heavy_tailed()
    reference, _ = discretize(X, 'fsbw-l', kp=0.5)
    limited, _ = discretize(X, 'fsbw-l', kp=0.5, bin_limit=limit)
    within = _occupied(reference) <= limit
    assert within.any()
    np.testing.assert_array_equal(limited[within], reference[within])


def test_bin_limit_keeps_a_wide_gene_with_few_occupied_bins():
    # One outlier gives 32 raw FSBW-L bins, of which only 2 are occupied.
    X = np.zeros((2, 1000), dtype=np.float32)
    X[0, 0] = 100.0
    X[1] = np.linspace(0, 1, 1000, dtype=np.float32)
    reference, _ = discretize(X, 'fsbw-l', kp=0.5)
    assert reference[0, :, 0].max() >= 24
    limited, _ = discretize(X, 'fsbw-l', kp=0.5, bin_limit=24)
    np.testing.assert_array_equal(limited, reference)


def test_bin_limit_widens_genes_beyond_the_limit():
    X, _ = _heavy_tailed()
    reference, _ = discretize(X, 'fsbw-l', kp=0.5)
    limited, _ = discretize(X, 'fsbw-l', kp=0.5, bin_limit=8)
    beyond = _occupied(reference) > 8
    assert beyond.any()
    for gene in np.flatnonzero(beyond):
        # A wider width keeps the order of the values: bins never decrease
        # with the expression value.
        order = np.argsort(X[gene], kind='stable')
        assert np.all(np.diff(limited[gene, order, 0]) >= 0)
        assert limited[gene, :, 0].max() <= 7


def test_bin_limit_none_is_the_default_discretization():
    X, _ = _heavy_tailed()
    reference = discretize(X, 'fsbw-l', kp=0.5)
    explicit = discretize(X, 'fsbw-l', kp=0.5, bin_limit=None)
    np.testing.assert_array_equal(reference[0], explicit[0])
    np.testing.assert_array_equal(reference[1], explicit[1])


@pytest.mark.parametrize('limit', [1, 256, True, 2.5])
def test_bin_limit_rejects_invalid_values(limit):
    X, _ = _heavy_tailed(n=4, T=100)
    with pytest.raises(ValueError, match='bin_limit'):
        discretize(X, 'fsbw-l', kp=0.5, bin_limit=limit)


def test_bin_limit_rejects_other_methods():
    X, _ = _heavy_tailed(n=4, T=100)
    with pytest.raises(ValueError, match='FSBW-L'):
        discretize(X, 'fsbn', kp=0.5, bin_limit=8)


def test_compute_without_coarsening_limits_bins_on_cpu():
    X, names = _heavy_tailed()
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    matrix = np.asarray(eng.compute(
        accelerator='cpu', coarsening=False, bin_max_fix=8).matrix)
    info = dict(eng._last_run_info)
    assert info['bin_max_fix'] == 8
    assert info['bin_max_alg'] > 8
    assert info['bin_max'] <= 8
    assert np.isfinite(matrix).all()


def test_binning_limit_differs_from_coarsening_limit():
    X, names = _heavy_tailed()
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    coarsened = np.asarray(eng.compute(accelerator='cpu', bin_max_fix=8).matrix)
    assert eng._last_run_info['bin_max_fix'] == 8
    limited = np.asarray(eng.compute(
        accelerator='cpu', coarsening=False, bin_max_fix=8).matrix)
    assert not np.array_equal(coarsened, limited)


def test_bin_limit_above_the_largest_bin_count_changes_nothing():
    X, names = _heavy_tailed()
    eng = _TransferEntropyEngine(data=X, variable_names=names)
    exact = np.asarray(eng.compute(accelerator='cpu', coarsening=False).matrix)
    b_max = eng._last_run_info['bin_max']
    limited = np.asarray(eng.compute(
        accelerator='cpu', coarsening=False, bin_max_fix=b_max).matrix)
    np.testing.assert_array_equal(limited, exact)


@cuda
@pytest.mark.parametrize('limit', [2, 8, 24])
def test_cuda_bin_limit_matches_numpy_reference(limit):
    from tenex.preprocess import discretize as discretize_backend

    X, _ = _heavy_tailed()
    results = {
        backend: discretize_backend(
            X, method='fsbw-l', kp=0.5, device=torch.device('cuda:0'),
            binning_backend=backend, bin_limit=limit,
        )
        for backend in ('numpy', 'cuda')
    }
    numpy_bins, numpy_counts, numpy_max, numpy_per_var = results['numpy']
    cuda_bins, cuda_counts, cuda_max, cuda_per_var = results['cuda']
    assert torch.equal(numpy_bins.to(torch.int32).cpu(), cuda_bins.to(torch.int32).cpu())
    assert torch.equal(numpy_counts.cpu(), cuda_counts.cpu())
    assert torch.equal(numpy_per_var.cpu(), cuda_per_var.cpu())
    assert numpy_max == cuda_max <= limit


@cuda
@pytest.mark.parametrize('limit', [2, 8, 24])
def test_native_bin_limit_matches_torch_backend(limit):
    X, names = _heavy_tailed()
    native = _TransferEntropyEngine(data=X, variable_names=names)
    native_result = native.compute(
        accelerator='cuda', devices=0, backend='native',
        coarsening=False, bin_max_fix=limit)
    native_matrix = np.asarray(native_result.matrix)
    native_info = dict(native._last_run_info)
    reference = _TransferEntropyEngine(data=X, variable_names=names)
    reference_matrix = np.asarray(reference.compute(
        accelerator='cuda', devices=0, backend='torch', binning_backend='numpy',
        coarsening=False, bin_max_fix=limit).matrix)
    assert native_info['bin_max_fix'] == limit
    assert native_info['bin_max'] <= limit
    assert native_info['global_memory_pairs'] == 0
    np.testing.assert_array_equal(
        np.asarray(native_result.bins, dtype=np.int32),
        np.asarray(reference._last_bin_arrs.cpu()
                   if hasattr(reference._last_bin_arrs, 'cpu')
                   else reference._last_bin_arrs, dtype=np.int32),
    )
    np.testing.assert_allclose(native_matrix, reference_matrix, atol=1e-6)


@cuda
def test_native_without_bin_limit_is_unchanged():
    X, names = _heavy_tailed()
    first = _TransferEntropyEngine(data=X, variable_names=names)
    exact = np.asarray(first.compute(
        accelerator='cuda', devices=0, backend='native', coarsening=False).matrix)
    reference = _TransferEntropyEngine(data=X, variable_names=names)
    torch_exact = np.asarray(reference.compute(
        accelerator='cuda', devices=0, backend='torch', binning_backend='numpy',
        coarsening=False).matrix)
    np.testing.assert_allclose(exact, torch_exact, atol=1e-6)
