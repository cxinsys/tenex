import numpy as np
import pytest
import torch

import tenex as tnx


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def _standardize(x):
    sd = x.std(1, keepdims=True)
    return (x - x.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)


def _reference(counts, sources, tau, burn, half_life, n_pc, rows):
    """Regress both variables of each pair on its exact conditioning set."""
    y = _standardize(np.log1p(counts.astype(float)))
    if half_life is None:
        s = y[:, :, sources]
    else:
        s = counts[:, :, sources].astype(float)
        decay = 2 ** (-1 / half_life)
        for t in range(1, s.shape[1]):
            s[:, t, :] += decay * s[:, t - 1, :]
        s = _standardize(np.log1p(s))
    now = slice(burn, y.shape[1] - tau)
    pc = np.empty((s[:, now].shape[0] * s[:, now].shape[1], 0))
    if n_pc:
        flat = y.reshape(-1, y.shape[2])
        center = flat[rows].mean(0)
        _, _, vt = np.linalg.svd(flat[rows] - center, full_matrices=False)
        projected = ((flat - center) @ vt[:n_pc].T).reshape(*y.shape[:2], n_pc)
        pc = projected[:, now].reshape(-1, n_pc)
    source_now = s[:, now].reshape(-1, len(sources))
    r = np.zeros((len(sources), y.shape[2]))
    for j, source in enumerate(sources):
        for g in range(y.shape[2]):
            if source == g:
                continue
            others = [i for i, other in enumerate(sources) if other != source and other != g]
            z = np.column_stack((y[:, now, g].ravel(), source_now[:, others], pc))
            pair = np.column_stack((source_now[:, j], y[:, burn + tau:, g].ravel()))
            errors = pair - z @ np.linalg.lstsq(z, pair, rcond=None)[0]
            norm = np.linalg.norm(errors, axis=0).prod()
            if norm > 1e-10:
                r[j, g] = errors[:, 0] @ errors[:, 1] / norm
    return r


def _dense_nd(r, sources, nd_scale=0.99):
    m = np.zeros((r.shape[1], r.shape[1]), dtype=np.float32)
    m[sources] = np.abs(r)
    norm = np.float32(np.linalg.norm(m.astype(float), ord=2))
    g = m / (norm / np.float32(nd_scale)) if norm > 0 else m
    result = np.linalg.solve(np.eye(len(m), dtype=g.dtype) + g, g)
    return np.where(m > 0, np.maximum(result, 0), 0)[sources]


@pytest.mark.parametrize("nd_scale", [0.99, 0.5])
def test_filtered_pca_and_nd_match_dense_reference(nd_scale):
    rng = np.random.default_rng(789)
    counts = rng.poisson(rng.uniform(1, 18, (7, 49, 35))).astype(np.int32)
    sources = [7, 3, 30, 12]
    names = np.array([f"g{i}" for i in range(35)])
    rows = rng.choice(7 * 49, 137, replace=False)
    reference = _reference(counts, sources, 4, 19, 24.0, 5, rows)
    expected = -0.5 * np.log2(1.0 - reference**2)
    opts = dict(
        tau=4, half_life=24, n_components=5, burn_in=19,
        pca_sample_indices=rows, deconvolve=True, nd_scale=nd_scale, output_dtype=torch.float64,
    )
    native = tnx.MultivariateGaussianTE(batch_cells=3, **opts)(counts, sources=sources, device=0)
    on_device = tnx.MultivariateGaussianTE(batch_cells=7, **opts)(
        torch.from_numpy(counts).cuda(0), sources=names[sources], variable_names=names, device=0
    )
    assert isinstance(native, tnx.ScoreMatrix)
    assert native.source_indices == tuple(sources)
    assert native.matrix.is_cuda
    assert torch.from_dlpack(native).data_ptr() == native.matrix.data_ptr()
    for result in (native, on_device):
        assert result.matrix.dtype == result.partial_correlation.dtype == torch.float64
        np.testing.assert_allclose(result.partial_correlation.cpu(), reference, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(result.matrix.cpu(), expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(result.deconvolved.cpu(), _dense_nd(reference, sources, nd_scale), atol=2e-7)
    compact = tnx.MultivariateGaussianTE(batch_cells=3, **(opts | {"output_dtype": np.float32}))(
        counts, sources=sources, device=0
    )
    assert compact.matrix.dtype == compact.partial_correlation.dtype == torch.float32
    assert compact.deconvolved.dtype == torch.float32
    torch.testing.assert_close(compact.matrix, native.matrix.float(), atol=0, rtol=0)
    torch.testing.assert_close(compact.partial_correlation, native.partial_correlation.float(), atol=0, rtol=0)
    torch.testing.assert_close(compact.deconvolved, native.deconvolved, atol=0, rtol=0)
    mixed = tnx.MultivariateGaussianTE(batch_cells=3, gemm_precision="float32", **opts)(
        counts, sources=sources, device=0
    )
    torch.testing.assert_close(mixed.partial_correlation, native.partial_correlation, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(mixed.matrix, native.matrix, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(mixed.deconvolved, native.deconvolved, atol=2e-6, rtol=1e-5)


def test_constant_self_and_redundant_sources():
    rng = np.random.default_rng(123)
    counts = rng.poisson(4.0, (2, 41, 6)).astype(np.uint16)
    counts[:, :, 1] = counts[:, :, 0]
    counts[:, :, 3] = 7
    result = tnx.MultivariateGaussianTE()(counts, sources=[1, 0, 3, 4], device=0)
    r = result.partial_correlation.cpu().numpy()
    np.testing.assert_array_equal(r[:, 3], 0.0)
    np.testing.assert_array_equal(r[:2, 2], 0.0)
    np.testing.assert_array_equal(r[2], 0.0)
    np.testing.assert_array_equal(r[np.arange(4), [1, 0, 3, 4]], 0.0)
    assert np.isfinite(r).all()
    assert result.deconvolved is None


def test_nonfinite_counts_and_invalid_lag_are_rejected():
    counts = np.ones((2, 12, 5))
    counts[0, -1, -1] = np.nan
    with pytest.raises(ValueError, match="finite and nonnegative"):
        tnx.MultivariateGaussianTE()(counts, sources=[0, 1], device=0)
    with pytest.raises(ValueError, match="valid lagged row"):
        tnx.MultivariateGaussianTE(tau=12)(counts, sources=[0, 1], device=0)
    with pytest.raises(ValueError, match="output_dtype must be one of float32, float64"):
        tnx.MultivariateGaussianTE(output_dtype="float16")(counts, sources=[0, 1], device=0)
    with pytest.raises(ValueError, match="scale"):
        tnx.MultivariateGaussianTE(deconvolve=True, nd_scale=1.0)(counts, sources=[0, 1], device=0)


def test_fully_explained_target_does_not_score_irrelevant_source():
    rng = np.random.default_rng(911)
    counts = rng.poisson(6.0, (4, 47, 3)).astype(np.int32)
    counts[:, 1:, 2] = counts[:, :-1, 0]
    counts[:, 0, 2] = counts[:, -1, 0]
    result = tnx.MultivariateGaussianTE()(counts, sources=[0, 1], device=0)
    r = result.partial_correlation.cpu().numpy()
    assert r[0, 2] == pytest.approx(1.0, abs=1e-7)
    assert r[1, 2] == 0.0
    with pytest.raises(ValueError, match='Use gemm_precision="float64"'):
        tnx.MultivariateGaussianTE(gemm_precision="float32")(counts, sources=[0, 1], device=0)


def test_cupy_input_and_zero_copy_outputs():
    cp = pytest.importorskip("cupy")
    counts = np.random.default_rng(151).poisson(4.0, (3, 37, 8)).astype(np.float32)
    with cp.cuda.Device(0):
        device_counts = cp.asarray(counts)
        native = tnx.MultivariateGaussianTE(tau=2, deconvolve=True)(device_counts, sources=[0, 2, 5])
        expected = tnx.MultivariateGaussianTE(tau=2, deconvolve=True)(counts, sources=[0, 2, 5], device=0)
        assert cp.from_dlpack(native).data.ptr == native.matrix.data_ptr()
        for attr, dtype in (("matrix", cp.float32), ("partial_correlation", cp.float32), ("deconvolved", cp.float32)):
            tensor = getattr(native, attr)
            array = cp.from_dlpack(tensor)
            assert array.data.ptr == tensor.data_ptr()
            assert array.dtype == dtype
            np.testing.assert_array_equal(array.get(), getattr(expected, attr).cpu())


@pytest.mark.parametrize("cells,steps", [(25, 80), (1, 8)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_p_values_for_rounded_and_exact_partial_correlations(cells, steps, sign):
    """Both output precisions must distinguish rounding from a perfect lagged copy."""
    from tenex.gaussian_te import SMALLEST_P_VALUE

    rng = np.random.default_rng(301)
    z = rng.normal(size=(1, steps, 3))
    z[:, :, 2] = sign * np.roll(z[:, :, 0], 1, axis=1)
    z[:, :, 1] = z[:, :, 2] + 1e-4 * rng.normal(size=(1, steps))
    counts = np.repeat(np.expm1(z + 6.), cells, axis=0)
    results = [
        tnx.MultivariateGaussianTE(p_values=True, output_dtype=dtype, exact_form=True)(
            counts, sources=[0], device=0
        )
        for dtype in ("float32", "float64")
    ]
    assert results[0].partial_correlation[0, 1] == sign
    assert 0 < sign * results[1].partial_correlation[0, 1] < 1
    torch.testing.assert_close(results[0].p_values, results[1].p_values, rtol=1e-10, atol=0.)
    p = results[0].p_values[0]
    assert p[0] == 1 and p[2] == SMALLEST_P_VALUE
    if cells == 25:
        assert p[1] == 1
    else:
        assert SMALLEST_P_VALUE < p[1] < 1


def test_p_values_cluster_and_bartlett_regimes_and_fdr_selection():
    rng = np.random.default_rng(2026)
    # 1. Default p_values=False keeps p_values as None (zero overhead path).
    small = rng.poisson(4.0, (4, 30, 6)).astype(np.float32)
    res_off = tnx.MultivariateGaussianTE()(small, sources=[0, 1], device=0)
    assert res_off.p_values is None
    with pytest.raises(ValueError, match="requires scores.p_values"):
        tnx.FDR(alpha=0.01, dpi_trim=False, use_p_values=True)(res_off)

    # 2. Small-C Bartlett fallback (C=1 and C=4): self/constant/redundant -> 1.0, exact fit -> tiny.
    exact = rng.poisson(6.0, (4, 47, 4)).astype(np.int32)
    exact[:, 1:, 2] = exact[:, :-1, 0]
    exact[:, 0, 2] = exact[:, -1, 0]
    exact[:, :, 3] = 5  # constant target
    res_small = tnx.MultivariateGaussianTE(p_values=True)(exact, sources=[0, 1], device=0)
    p_small = res_small.p_values.cpu().numpy()
    assert res_small.p_values.dtype == torch.float64 and res_small.p_values.is_cuda
    assert p_small.shape == (2, 4)
    assert np.isfinite(p_small).all() and (p_small > 0.0).all() and (p_small <= 1.0).all()
    assert p_small[0, 0] == 1.0 and p_small[1, 1] == 1.0
    assert p_small[0, 2] <= 1e-12
    assert p_small[1, 2] == 1.0
    np.testing.assert_array_equal(p_small[:, 3], 1.0)

    single = rng.poisson(5.0, (1, 160, 10)).astype(np.float32)
    single[:, 1:, 4] += 2.0 * single[:, :-1, 0]
    res_c1 = tnx.MultivariateGaussianTE(tau=1, n_components=2, p_values=True)(
        single, sources=[0, 1], device=0
    )
    p_c1 = res_c1.p_values.cpu().numpy()
    assert np.isfinite(p_c1).all() and p_c1[0, 4] < 1e-4 and p_c1[0, 0] == 1.0

    # 3. Cluster-robust regime (C=60 >= max(20, p_reg+2)): AR(1) autocorrelated null + injected causal edges.
    cells, steps, genes = 60, 80, 25
    lat = np.zeros((cells, steps, genes), dtype=np.float64)
    for t in range(1, steps):
        lat[:, t, :] = 0.85 * lat[:, t - 1, :] + rng.normal(0.0, 1.0, size=(cells, genes))
    null_counts = np.exp(0.4 * lat + 1.0).astype(np.float32)
    names = np.array([f"g{i}" for i in range(genes)])
    srcs = [0, 1, 2, 3, 4]

    # Batch invariance between chunked and single-chunk execution
    r_full = tnx.MultivariateGaussianTE(tau=2, half_life=10.0, n_components=4, burn_in=5, p_values=True)(
        null_counts, sources=srcs, variable_names=names, device=0
    )
    r_chunk = tnx.MultivariateGaussianTE(
        tau=2, half_life=10.0, n_components=4, burn_in=5, batch_cells=17, p_values=True
    )(null_counts, sources=srcs, variable_names=names, device=0)
    torch.testing.assert_close(r_chunk.p_values, r_full.p_values, rtol=1e-10, atol=1e-12)

    net_null = tnx.FDR(alpha=0.01, dpi_trim=False, use_p_values=True)(r_full)
    assert len(net_null.grn) == 0
    assert net_null.plan["use_p_values"] is True

    # Inject two strong causal links (g0 -> g10, g2 -> g15) and verify pipeline detects them cleanly.
    sig_counts = null_counts.copy()
    sig_counts[:, 2:, 10] += 1.5 * sig_counts[:, :-2, 0]
    sig_counts[:, 2:, 15] += 1.5 * sig_counts[:, :-2, 2]
    pipe = tnx.MultivariateGaussianTE(tau=2, n_components=4, p_values=True) | tnx.FDR(
        alpha=0.01, dpi_trim=False, use_p_values=True
    )
    net_sig = pipe(sig_counts, sources=srcs, variable_names=names, device=0)
    found = set(zip(net_sig.grn.source.tolist(), net_sig.grn.target.tolist()))
    assert ("g0", "g10") in found and ("g2", "g15") in found

    # DPI trimming with use_p_values=True works on rectangular multivariate ScoreMatrix.
    net_dpi = tnx.FDR(alpha=0.01, dpi_trim=True, use_p_values=True)(
        tnx.MultivariateGaussianTE(tau=2, n_components=4, p_values=True)(
            sig_counts, sources=srcs, variable_names=names, device=0
        )
    )
    assert net_dpi.pre_trim_grn is not None and len(net_dpi.grn) <= len(net_dpi.pre_trim_grn)

    # Also works on pairwise GaussianTE ScoreMatrix.
    x_2d = rng.normal(size=(8, 200)).astype(np.float64)
    x_2d[3, 1:] += 1.2 * x_2d[0, :-1]
    g_net = (tnx.GaussianTE(tau=1) | tnx.FDR(alpha=0.01, dpi_trim=False, use_p_values=True))(
        x_2d, variable_names=np.array([f"v{i}" for i in range(8)]), device="cuda:0"
    )
    g_found = set(zip(g_net.grn.source.tolist(), g_net.grn.target.tolist()))
    assert ("v0", "v3") in g_found


def _same_bits(a, b):
    view = torch.int64 if a.dtype == torch.float64 else torch.int32
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.cpu().contiguous().view(view), b.cpu().contiguous().view(view))


@pytest.mark.parametrize("f32_elements", [None, "800"])
def test_default_form_bits_do_not_depend_on_the_memory_plan(hooks, f32_elements):
    """The binary32 products of the default form run over canonical segments and tiles of the shape: the free memory
    and batch_cells change only the cells of a launch (whole segments, a cell at a segment boundary in two launches),
    never a bit of the scores. 300 cells x 113 lagged rows: three segments of 16,384 rows whose boundaries fall inside
    cells, 146 cells at most in one segment. f32_elements="800" (the test hook of the canonical tile) splits the regression columns into tiles of 16 and
    the PCA covariance into two tiles of 20 genes."""
    from tenex.multivariate import multivariate_gaussian_te

    if f32_elements is not None:
        hooks(multivariate_gte_f32_elements=f32_elements)
    rng = np.random.default_rng(1114)
    counts = rng.poisson(rng.gamma(2.0, 3.0, size=(300, 1, 40)), size=(300, 120, 40)).astype(np.float32)
    opts = dict(sources=[1, 4, 9, 17, 22, 30], tau=3, burn_in=4, n_components=5, device=0, output_dtype="float64")
    whole = multivariate_gaussian_te(counts, **opts)
    plan = whole.memory_plan
    assert plan["float32_products"] == 1 and plan["cells_per_launch"] == 300
    assert plan["rows_per_segment"] == 16384 and plan["columns_per_tile"] == (96 if f32_elements is None else 16)
    runs = [multivariate_gaussian_te(counts, batch_cells=batch_cells, **opts) for batch_cells in (1, 150, 299)]
    smallest, planned = plan["smallest_bytes"], plan["planned_bytes"]
    for fraction in (0.0, 0.05, 0.2, 0.5):
        hooks(multivariate_device_bytes=str(int(smallest + fraction * (planned - smallest))))
        runs.append(multivariate_gaussian_te(counts, **opts))
    hooks(multivariate_device_bytes=None)
    launches = {run.memory_plan["cells_per_launch"] for run in runs}
    assert min(launches) >= 146 and len(launches) > 1
    for run in runs:
        assert run.memory_plan["float32_products"] == 1
        _same_bits(whole.matrix_device, run.matrix_device)
        _same_bits(whole.partial_correlation_device, run.partial_correlation_device)
    # the default form stays within the float32 rounding of the exact form
    exact = multivariate_gaussian_te(counts, exact_form=True, **opts)
    torch.testing.assert_close(whole.partial_correlation_device, exact.partial_correlation_device, rtol=0, atol=1e-5)
    # below the cells of one segment with the staging of one tile the call refuses before any work
    # (the smallest plan of a warm call: its setup takes no new handle)
    hooks(multivariate_device_bytes=str(runs[-1].memory_plan["smallest_bytes"] - (2 << 20)))
    with pytest.raises(ValueError, match="parts that do not split"):
        multivariate_gaussian_te(counts, **opts)
