"""Device contract for segmented TE with a shared source design."""
import numpy as np
import pytest
import torch

import tenex as tx
from tenex._multivariate_devices import target_ranges
from tenex.multivariate import multivariate_gaussian_te
from tenex.multivariate_histogram import multivariate_histogram_te
from test_multivariate_gaussian_te import _dense_nd, _reference


def _counts(cells=7):
    return np.random.default_rng(113).poisson(4, (cells, 37, 11)).astype(np.int32)


SOURCES = [8, 1, 7, 3]


@pytest.mark.parametrize("cells", [7, 24])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_host_scores_against_independent_regressions(cells, precision):
    x = _counts(cells)
    rows = np.arange(0, cells * x.shape[1], 3)
    r = _reference(x, SOURCES, 2, 3, 6., 2, rows)
    kwargs = dict(tau=2, half_life=6., n_components=2, burn_in=3, pca_sample_indices=rows,
                  deconvolve=True, nd_scale=0.8, gemm_precision=precision, output_dtype="float64")
    fit = tx.MultivariateGaussianTE(**kwargs, batch_cells=2, p_values=True)(x, sources=SOURCES, device="cpu")
    assert fit.device.type == "cpu" and fit.source_indices == tuple(SOURCES)
    assert fit.matrix.dtype == fit.partial_correlation.dtype == fit.p_values.dtype == torch.float64
    tol = 1e-11 if precision == "float64" else 3e-6
    np.testing.assert_allclose(fit.partial_correlation, r, rtol=0, atol=tol)
    np.testing.assert_allclose(fit.matrix, -0.5 * np.log2(1 - r**2), rtol=0, atol=tol)
    np.testing.assert_allclose(fit.deconvolved, _dense_nd(r, SOURCES, 0.8), atol=max(tol, 2e-7))
    other = tx.MultivariateGaussianTE(**kwargs)(torch.from_numpy(x), sources=SOURCES, device="cpu")
    assert other.p_values is None
    for attr in ("matrix", "partial_correlation", "deconvolved"):
        assert torch.equal(getattr(other, attr), getattr(fit, attr))
    if precision == "float32":
        exact = tx.MultivariateGaussianTE(**dict(kwargs, gemm_precision="float64"), p_values=True)(
            x, sources=SOURCES, device="cpu")
        assert torch.equal(fit.p_values, exact.p_values)


def test_host_degenerate_sources_and_network(monkeypatch):
    def forbidden():
        pytest.fail("explicit CPU call queried CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    x = _counts(24)
    x[:, :, 2] = np.roll(x[:, :, 8], 1, axis=1)
    x[:, :, 7] = x[:, :, 3]
    x[:, :, 4] = 7
    names = np.array([f"g{i}" for i in range(11)])
    est = tx.MultivariateGaussianTE(exact_form=True, p_values=True)
    s = est(x, sources=names[SOURCES], variable_names=names, device="cpu")
    assert torch.isfinite(s.matrix).all()
    assert s.partial_correlation[0, 2] == 1 and s.p_values[0, 2] == 2.0**-149
    assert torch.all(s.partial_correlation[1:, 2] == 0)
    assert torch.all(s.p_values[:, 4] == 1) and torch.all(s.p_values[2:, 5] == 1)
    assert torch.all(s.matrix[range(len(SOURCES)), SOURCES] == 0)
    pipe = est | tx.FDR(use_p_values=True, dpi_trim=False)
    assert pipe.explain(device="cpu")["device"] == "cpu"
    net = pipe(x, sources=names[SOURCES], variable_names=names, device="cpu")
    assert ("g8", "g2") in set(zip(net.grn.source, net.grn.target))
    with pytest.raises(ValueError, match="FP32 cross products"):
        tx.MultivariateGaussianTE(gemm_precision="float32")(x, sources=SOURCES, device="cpu")


def test_host_validation_and_auto(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    x = _counts()
    result = tx.transfer_entropy(x, method="multivariate_gaussian", sources=SOURCES)
    assert result.device.type == "cpu" and result.shape == (4, 11)
    with pytest.raises(ValueError, match="distinct"):
        tx.MultivariateGaussianTE(n_components=1, pca_sample_indices=[0, 0])(x, sources=SOURCES, device="cpu")
    x[-1, -1, -1] = -1
    with pytest.raises(ValueError, match="finite and nonnegative"):
        tx.MultivariateGaussianTE()(x, sources=SOURCES, device="cpu")


def test_uneven_target_ranges():
    assert target_ranges(11, [2, 0, 1]) == [(2, 0, 3), (0, 3, 7), (1, 7, 11)]
    assert target_ranges(1, [1, 0]) == [(1, 0, 1)]


@pytest.mark.cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("mode", ["summaries", "target", "exact", "default", "mixed", "fragile"])
def test_cuda_shards_and_global_transforms(mode):
    x = _counts()
    gaussian = mode not in ("summaries", "target")
    if mode == "fragile":
        x[:, :, 10] = np.roll(x[:, :, 1], 1, axis=1)
    kwargs = dict(sources=SOURCES, n_components=0 if mode in ("target", "fragile") else 2,
                  batch_cells=2, output_dtype="float64")
    if gaussian:
        run = multivariate_gaussian_te
        kwargs.update(deconvolve=True, exact_form=mode == "exact", p_values=True,
                      gemm_precision="float32" if mode == "mixed" else "float64")
    else:
        run = multivariate_histogram_te
        kwargs.update(conditioning=mode, batch_targets=2, num_bins=3, clr=True)
    before = torch.cuda.current_device()
    full = run(x, device=1, **kwargs)
    for data in (x, torch.from_numpy(x).to("cuda:0")):
        split = run(data, device=[1, 0], **kwargs)
        assert split.memory_plan["target_ranges"] == ((1, 0, 5), (0, 5, 11))
        for name in ("matrix_device", "partial_correlation_device", "deconvolved_matrix_device",
                     "p_values_device", "clr_matrix_device"):
            if getattr(full, name) is None:
                continue
            value = getattr(split, name)
            assert value.device == torch.device("cuda:1")
            tol = 1e-5 if mode == "default" and name != "p_values_device" else 0
            torch.testing.assert_close(value, getattr(full, name), atol=tol, rtol=tol)
    assert torch.cuda.current_device() == before
    if mode in ("exact", "summaries"):
        est = (tx.MultivariateGaussianTE(exact_form=True, p_values=True) if gaussian
               else tx.MultivariateHistogramTE())
        pipe = est | tx.FDR(top_k=7, use_p_values=gaussian, dpi_trim=False)
        assert "cuda:1" in pipe.explain(device=[1, 0])["device"]
        network = pipe(x, sources=SOURCES, device="cuda:all")
        single = pipe(x, sources=SOURCES, device=0)
        assert torch.equal(network.grn.pairs, single.grn.pairs)


def test_score_only_does_not_reserve_test_workspace():
    from tenex import _hooks

    with _hooks.override(multivariate_p_value_bytes=1):
        multivariate_gaussian_te(_counts(), SOURCES, device="cpu", p_values=False)
        with pytest.raises(ValueError, match="TNX-mGTE p-values"):
            multivariate_gaussian_te(_counts(), SOURCES, device="cpu", p_values=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_host_and_cuda_gaussian_scores():
    x = _counts()
    opts = dict(sources=SOURCES, n_components=2, batch_cells=2, exact_form=True, output_dtype="float64",
                p_values=True)
    host = multivariate_gaussian_te(x, device="cpu", **opts)
    gpu = multivariate_gaussian_te(x, device=0, **opts)
    for name in ("matrix_device", "partial_correlation_device", "p_values_device"):
        torch.testing.assert_close(getattr(host, name), getattr(gpu, name).cpu(), rtol=1e-9, atol=1e-11)
