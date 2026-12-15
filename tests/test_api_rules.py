"""Regression tests of the selector, estimator, pipeline and loader rules (multi-lag surrogate test, source rows,
multivariate FDR, POINT options, surrogate counts, binarization keys, segments, loader checks)."""

import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference import check_sources

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def chain(n=10, T=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, T)).astype(np.float32)
    X[1, 1:] = 0.8 * X[0, :-1] + 0.2 * X[1, 1:]
    X[2, 1:] = 0.8 * X[1, :-1] + 0.2 * X[2, 1:]
    X[5, 1:] = 0.8 * X[3, :-1] + 0.2 * X[5, 1:]
    return X, np.array([f"g{i}" for i in range(n)])


def gaussian_chain(n=10, T=400, seed=6):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, T)).astype(np.float32)
    X[1, 1:] += 0.5 * X[0, :-1]
    X[3, 1:] += 0.5 * X[7, :-1]
    return X, np.array([f"g{i}" for i in range(n)])


def edges(result):
    g = result.grn.to_numpy()
    return g["pairs"].tolist(), g["edge_scores"].tolist()


# ── multi-lag SurrogateTest ──────────────────────────────────────────────────


@pytest.mark.parametrize("combine", ["max", "adaptive_select", "weighted_sum"])
def test_multi_lag_runs_for_every_combine(combine):
    X, names = chain()
    sel = tnx.SurrogateTest(n_surrogates=30, alpha=0.2, taus=(1, 2), lag_combine=combine)
    res = tnx.Pipeline([tnx.HistogramTE(), sel])(X, variable_names=names, device="cpu", keep_statistics=True)
    assert res.plan["taus"] == [1, 2] and res.plan["lag_combine"] == combine
    assert ("g0", "g1") in {(a, b) for a, b, _ in res.grn.to_edge_list()}
    assert res.p_values.shape == (10, 10)


def test_multi_lag_tests_only_the_source_rows():
    X, names = chain()
    src = ["g1", "g0", "g3"]
    sel = tnx.SurrogateTest(n_surrogates=50, alpha=0.2)
    single = tnx.Pipeline([tnx.HistogramTE(), sel])(X, variable_names=names, sources=src, device="cpu",
                                                    keep_statistics=True)
    multi = tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(n_surrogates=50, alpha=0.2, taus=(1,))])(
        X, variable_names=names, sources=src, device="cpu", keep_statistics=True)
    assert len(single.grn) > 0
    assert edges(multi)[0] == edges(single)[0]
    rows = check_sources(names, np.array(src))
    untested = np.setdiff1d(np.arange(10), rows)
    assert np.all(multi.p_values.numpy()[untested] == 1.0)


def test_multi_lag_trims_and_keeps_scores_and_intermediates():
    X, names = chain()
    sel = tnx.SurrogateTest(n_surrogates=30, alpha=0.2, taus=(1, 2), dpi_trim=True)
    res = tnx.Pipeline([tnx.HistogramTE(), sel])(X, variable_names=names, device="cpu", keep_scores=True,
                                                 return_intermediates=True)
    assert res.pre_trim_grn is not None and len(res.grn) <= len(res.pre_trim_grn)
    assert res.scores is not None and res.scores.transforms == ("lag_combine",) and res.scores.bins is None
    assert {"te_tau1", "te_tau2", "te", "surrogate_test"} <= set(res.intermediates)
    assert res.intermediates["te_tau2"].tau == 2


def test_weighted_sum_uses_alpha():
    X, names = chain(seed=3)
    sel = tnx.SurrogateTest(n_surrogates=20, alpha=1e-12, taus=(1, 2), lag_combine="weighted_sum")
    with pytest.raises(ValueError, match="alpha"):
        tnx.Pipeline([tnx.HistogramTE(), sel])(X, variable_names=names, device="cpu")


def test_gaussian_with_taus_is_refused():
    with pytest.raises(ValueError, match="HistogramTE"):
        tnx.Pipeline([tnx.GaussianTE(), tnx.SurrogateTest(taus=(1, 2))])


@cuda
def test_multi_lag_on_cuda():
    X, names = chain()
    sel = tnx.SurrogateTest(n_surrogates=30, alpha=0.2, taus=(1, 2))
    res = tnx.Pipeline([tnx.HistogramTE(), sel])(X, variable_names=names, device="cuda:0")
    assert res.grn.device == torch.device("cuda:0")
    assert ("g0", "g1") in {(a, b) for a, b, _ in res.grn.to_edge_list()}


# ── surrogate counts ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("count", [1, 2])
def test_too_few_surrogates_refused_at_construction(count):
    with pytest.raises(ValueError, match="at least 3"):
        tnx.SurrogateTest(n_surrogates=count)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
def test_pooled_needs_min_distinct_surrogates(device):
    X, names = chain()
    with pytest.raises(ValueError, match="min_distinct"):
        tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(n_surrogates=5)])(X, variable_names=names, device=device)
    res = tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(n_surrogates=5, min_distinct=5)])(
        X, variable_names=names, device=device)
    assert res.n_surrogates == 5


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
@pytest.mark.parametrize("shuffle", ["auto", "circular", "mirror"])
def test_pooled_refuses_a_series_with_fewer_offsets_than_min_distinct(device, shuffle):
    X, names = chain(n=6, T=5)           # R = 4 offsets of the circular shift, 9 of the mirrored window
    for sel in (tnx.SurrogateTest(shuffle=shuffle), tnx.SurrogateTest(n_surrogates=50, shuffle=shuffle)):
        with pytest.raises(ValueError, match="min_distinct"):
            tnx.Pipeline([tnx.HistogramTE(), sel])(X, variable_names=names, device=device)
        with pytest.raises(ValueError, match="min_distinct"):
            sel(tnx.HistogramTE()(X, variable_names=names, device=device))
    # the Monte Carlo p-values take any count, and a lower min_distinct admits the offsets of the series
    tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(p_method="mc", shuffle=shuffle)])(
        X, variable_names=names, device=device)
    res = tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(min_distinct=3, shuffle="circular")])(
        X, variable_names=names, device=device, keep_statistics=True)
    assert res.n_surrogates >= 3


def test_explicit_pooled_checked_at_construction():
    with pytest.raises(ValueError, match="min_distinct"):
        tnx.SurrogateTest(n_surrogates=5, p_method="pooled")
    assert tnx.SurrogateTest(n_surrogates=5, p_method="mc").n_surrogates == 5


@pytest.mark.parametrize("kwargs", [dict(taus=(1.5,)), dict(block_length=2.5), dict(n_surrogates=20.0),
                                    dict(taus=(True,))])
def test_surrogate_options_are_not_coerced(kwargs):
    with pytest.raises(TypeError):
        tnx.SurrogateTest(**kwargs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
def test_pre_trim_grn_without_edges(device):
    rng = np.random.default_rng(5)
    X = rng.random((6, 300)).astype(np.float32)
    names = np.array([f"g{i}" for i in range(6)])
    res = tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(n_surrogates=30, alpha=1e-9, dpi_trim=True)])(
        X, variable_names=names, device=device)
    assert len(res.grn) == 0
    assert res.pre_trim_grn is not None and len(res.pre_trim_grn) == 0


# ── Gaussian TE with sources: (n, n) outputs on every device ─────────────────


@cuda
@pytest.mark.parametrize("output_dtype", [None, "float64"])
def test_gaussian_sources_shapes_match_cpu(output_dtype):
    X, names = gaussian_chain()
    src = ["g7", "g0"]
    est = tnx.GaussianTE(output_dtype=output_dtype)
    a = est(X, variable_names=names, sources=src, device="cpu").to_numpy()
    b = est(X, variable_names=names, sources=src, device="cuda:0").to_numpy()
    for key in ("matrix", "partial_correlation", "p_values"):
        assert a[key].shape == b[key].shape == (10, 10)
        np.testing.assert_array_equal(np.flatnonzero(np.abs(a[key] - (key == "p_values")).sum(1)),
                                      np.flatnonzero(np.abs(b[key] - (key == "p_values")).sum(1)))
    np.testing.assert_allclose(a["matrix"], b["matrix"], rtol=1e-5, atol=1e-7)
    assert np.all(b["p_values"][[1, 2, 3, 4, 5, 6, 8, 9]] == 1.0)
    assert b["matrix"][0, 1] > 0.1


@cuda
def test_gaussian_sources_fdr_with_infinite_values():
    X, names = chain(n=12, T=600)
    X[1, 1:] = X[0, :-1]
    scores = tnx.GaussianTE(output_dtype="float64")(X, variable_names=names, sources=["g0", "g3"], device="cuda:0")
    res = tnx.FDR(alpha=0.05)(scores)
    found = {(a, b): s for a, b, s in res.grn.to_edge_list()}
    assert np.isinf(found[("g0", "g1")])


# ── multivariate ScoreMatrix and FDR / transforms ───────────────────────────


def multivariate_counts():
    rng = np.random.default_rng(123)
    counts = rng.poisson(2.0, size=(12, 20, 6)).astype(np.float32)
    counts[:, 1:, 2] += 3.0 * counts[:, :-1, 0]
    return counts, np.array([f"g{i}" for i in range(6)])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
def test_fdr_reads_multivariate_source_rows(device):
    counts, names = multivariate_counts()
    s = tnx.MultivariateHistogramTE(num_bins=2)(counts, sources=["g1", "g0"], variable_names=names, device=device)
    assert s.shape == (2, 6)
    res = tnx.FDR(alpha=0.5, dpi_trim=False)(s)
    full = np.zeros((6, 6), dtype=np.float32)
    full[list(s.source_indices)] = s.matrix_numpy()
    ref = tnx.FDR(alpha=0.5, dpi_trim=False)(
        tnx.te.ScoreMatrix(torch.from_numpy(full), names, sources=np.array(["g1", "g0"])))
    assert edges(res) == edges(ref)
    piped = tnx.Pipeline([tnx.MultivariateHistogramTE(num_bins=2), tnx.FDR(alpha=0.5, top_k=3)])(
        counts, sources=["g1", "g0"], variable_names=names, device=device)
    assert len(piped.grn) <= 3


@pytest.mark.parametrize("transform", [tnx.CLR(), tnx.NetworkDeconvolution()])
def test_score_transforms_refuse_source_rows(transform):
    counts, names = multivariate_counts()
    s = tnx.MultivariateHistogramTE(num_bins=2)(counts, sources=["g1", "g0"], variable_names=names, device="cpu")
    with pytest.raises(ValueError, match="FDR"):
        transform(s)


def test_fdr_method_refuses_non_square_matrix():
    from tenex.inference.fdr import FDRMethod
    names = np.array([f"g{i}" for i in range(5)])
    with pytest.raises(ValueError, match=r"\(n, n\)"):
        FDRMethod().infer(np.zeros((2, 5), dtype=np.float32), names, torch.device("cpu"), sources=["g0", "g1"])


def test_fdr_sources_must_be_computed():
    X, names = chain()
    s = tnx.HistogramTE()(X, variable_names=names, sources=["g0", "g3"], device="cpu")
    with pytest.raises(ValueError, match="not computed"):
        tnx.FDR()(s, sources=["g0", "g1", "g2", "g3"])
    assert len(tnx.FDR(alpha=0.5)(s, sources=["g0"]).grn) >= 1


def test_multivariate_source_errors():
    counts, names = multivariate_counts()
    with pytest.raises(ValueError, match="MultivariateHistogramTE requires"):
        tnx.MultivariateHistogramTE()(counts, variable_names=names, device="cpu")
    with pytest.raises(ValueError, match="outside"):
        tnx.MultivariateHistogramTE()(counts, sources=[9], variable_names=names, device="cpu")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
def test_mhte_clr_rows_match_padded_clr(device):
    from tenex.inference.clr import clr_scores
    from tenex.multivariate_histogram import _clr_source_rows
    rng = np.random.default_rng(2)
    genes = 37
    for rows in ([0], [5, 2, 30], list(range(genes))):
        values = torch.as_tensor(rng.random((len(rows), genes)).astype(np.float32), device=device)
        padded = torch.zeros((genes, genes), dtype=torch.float32, device=device)
        padded[torch.as_tensor(rows, device=device)] = values
        expect = clr_scores(padded)[torch.as_tensor(rows, device=device)]
        got = _clr_source_rows(None, values, np.asarray(rows), genes)
        assert torch.equal(got.cpu().view(torch.int32), expect.cpu().view(torch.int32))


# ── POINT ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kwargs, error", [(dict(tau=1.7), TypeError), (dict(n_surrogates=20.9), TypeError),
                                           (dict(pruning="no"), TypeError), (dict(alpha=1.0), ValueError),
                                           (dict(alpha=1.0, density="gaussian"), ValueError),
                                           (dict(binarization_kwargs={"quantile": 0.5}), ValueError)])
def test_point_options_checked_at_construction(kwargs, error):
    with pytest.raises(error):
        tnx.POINT(**kwargs)


@pytest.mark.parametrize("steps", [
    [tnx.GaussianTE(history=2), tnx.POINT()],
    [tnx.GaussianTE(source_lags=(1, 2)), tnx.POINT()],
    [tnx.HistogramTE(bin_max_fix=4), tnx.POINT()],
    [tnx.HistogramTE(coarsening=True), tnx.POINT()],
    [tnx.GaussianTE(gemm_precision="float32"), tnx.POINT()],
    [tnx.HistogramTE(tau=1), tnx.POINT(tau=3)],
    [tnx.HistogramTE(), tnx.POINT(kp=0.3)],
    [tnx.HistogramTE(), tnx.POINT(density="gaussian")],
])
def test_point_pipeline_refuses_dropped_settings(steps):
    X, names = chain()
    with pytest.raises(ValueError):
        tnx.Pipeline(steps)(X, variable_names=names, device="cuda:0" if torch.cuda.is_available() else "cpu")


@cuda
@pytest.mark.parametrize("steps, alone", [
    ([tnx.HistogramTE(coarsening=False), tnx.POINT(n_surrogates=30)], tnx.POINT(n_surrogates=30)),
    ([tnx.GaussianTE(gemm_precision=np.float64), tnx.POINT(n_surrogates=30)],
     tnx.POINT(density="gaussian", n_surrogates=30)),
    ([tnx.GaussianTE(gemm_precision=torch.float64, outputs=["te", "partial_correlation", "p_values"]),
      tnx.POINT(n_surrogates=30)], tnx.POINT(density="gaussian", n_surrogates=30)),
])
def test_point_pipeline_accepts_settings_of_the_same_meaning(steps, alone):
    X, names = chain(n=8, T=300)
    piped = tnx.Pipeline(steps)(X, variable_names=names, device="cuda:0")
    assert edges(piped) == edges(alone(X, variable_names=names, device="cuda:0"))


def test_changed_fields_compare_resolved_values():
    from tenex.pipeline import _changed_fields

    for value in ("float64", np.float64, np.dtype("float64"), torch.float64, "double", float):
        assert _changed_fields(tnx.GaussianTE(gemm_precision=value), ("gemm_precision",)) == []
    assert _changed_fields(tnx.GaussianTE(gemm_precision=np.float32), ("gemm_precision",)) == ["gemm_precision"]
    assert _changed_fields(tnx.GaussianTE(outputs=["te", "partial_correlation", "p_values"]), ("outputs",)) == []
    assert _changed_fields(tnx.GaussianTE(outputs=("te",)), ("outputs",)) == ["outputs"]
    assert _changed_fields(tnx.POINT(segments=np.array([0, 150])), ("segments",)) == ["segments"]


@cuda
def test_point_segments_after_histogram_name_the_input():
    X, names = chain()
    with pytest.raises(ValueError, match=r"ExpressionData\(values, segments=\.\.\.\)"):
        tnx.Pipeline([tnx.HistogramTE(), tnx.POINT(segments=np.array([0, 200]))])(
            X, variable_names=names, device="cuda:0")


@cuda
@pytest.mark.parametrize("selector_kwargs, estimator, direct", [
    (dict(n_surrogates=30, tau=2), "histogram", dict(n_surrogates=30, tau=2)),
    (dict(n_surrogates=30, density="gaussian"), "histogram", dict(n_surrogates=30, density="gaussian")),
    (dict(n_surrogates=30), "gaussian", dict(n_surrogates=30, density="gaussian")),
    (dict(n_surrogates=30), "histogram", dict(n_surrogates=30)),
])
def test_infer_network_point_runs_point_alone(selector_kwargs, estimator, direct):
    X, names = chain(n=8, T=300)
    X[4, 2:] = 0.8 * X[3, :-2] + 0.2 * X[4, 2:]
    res = tnx.infer_network(X, variable_names=names, estimator=estimator, selector="point",
                            selector_kwargs=selector_kwargs, device="cuda:0")
    assert isinstance(res, tnx.inference.POINTResult)
    assert edges(res) == edges(tnx.POINT(**direct)(X, variable_names=names, device="cuda:0"))
    instance = tnx.infer_network(X, variable_names=names, estimator=estimator, selector=tnx.POINT(**selector_kwargs),
                                 device="cuda:0")
    assert edges(instance) == edges(res)


@cuda
def test_infer_network_point_with_estimator_kwargs_takes_the_estimator():
    X, names = chain(n=8, T=300)
    with pytest.raises(ValueError, match="give the lag once"):
        tnx.infer_network(X, variable_names=names, selector="point", estimator_kwargs=dict(tau=1),
                          selector_kwargs=dict(n_surrogates=30, tau=2), device="cuda:0")
    res = tnx.infer_network(X, variable_names=names, selector="point", estimator_kwargs=dict(tau=2),
                            selector_kwargs=dict(n_surrogates=30), device="cuda:0")
    assert edges(res) == edges(tnx.POINT(tau=2, n_surrogates=30)(X, variable_names=names, device="cuda:0"))


@cuda
def test_point_pipeline_takes_segments_of_the_input():
    X, names = chain(n=8, T=400)
    seg = np.array([0, 200])
    data = tnx.ExpressionData(X, variable_names=names, segments=seg)
    direct = tnx.POINT(density="gaussian", n_surrogates=30)(data, device="cuda:0")
    piped = tnx.Pipeline([tnx.GaussianTE(), tnx.POINT(n_surrogates=30)])(data, device="cuda:0")
    assert edges(direct) == edges(piped)


# ── HistogramTE inputs and options ─────────────────────────────────────────


def test_binarization_kwargs_keys():
    with pytest.raises(ValueError, match="'q'"):
        tnx.HistogramTE(binarization="quantile", binarization_kwargs={"quantile": 0.75})
    X, names = chain()
    a = tnx.HistogramTE(binarization="quantile", binarization_kwargs={"q": 0.75}, backend="torch")(
        X, variable_names=names, device="cpu")
    b = tnx.HistogramTE(binarization="quantile", backend="torch")(X, variable_names=names, device="cpu")
    assert not np.array_equal(a.matrix_numpy(), b.matrix_numpy())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
def test_histogram_segments_split_the_series(device):
    X, names = chain(n=6, T=200)
    seg = np.array([0, 100])
    segmented = tnx.HistogramTE()(tnx.ExpressionData(X, variable_names=names, segments=seg), device=device)
    by_ids = tnx.HistogramTE()(tnx.ExpressionData(X, variable_names=names, segment_ids=np.repeat([0, 1], 100)),
                               device=device)
    series = tnx.HistogramTE()([X[:, :100].T.copy(), X[:, 100:].T.copy()], variable_names=names, device=device)
    plain = tnx.HistogramTE()(X, variable_names=names, device=device)
    np.testing.assert_array_equal(segmented.matrix_numpy(), series.matrix_numpy())
    np.testing.assert_array_equal(by_ids.matrix_numpy(), series.matrix_numpy())
    assert not np.array_equal(segmented.matrix_numpy(), plain.matrix_numpy())


def test_histogram_samples_first_on_the_host():
    X, names = chain()
    a = tnx.HistogramTE()(tnx.ExpressionData(X.T.copy(), variable_names=names, layout="samples_first"),
                          device="cpu")
    b = tnx.HistogramTE()(X, variable_names=names, device="cpu")
    np.testing.assert_array_equal(a.matrix_numpy(), b.matrix_numpy())


@cuda
def test_histogram_surrogate_on_series_inputs_on_cuda():
    X, names = chain(n=8, T=600)
    pieces = [X[:, :300].T.copy(), X[:, 300:].T.copy()]
    pipe = tnx.Pipeline([tnx.HistogramTE(), tnx.SurrogateTest(n_surrogates=30, alpha=0.3)])
    listed = pipe(pieces, variable_names=names, device="cuda:0")
    stacked = pipe(np.stack(pieces), variable_names=names, device="cuda:0")
    on_cpu = pipe(pieces, variable_names=names, device="cpu")
    assert edges(listed)[0] == edges(stacked)[0] == edges(on_cpu)[0]


@pytest.mark.parametrize("device, kwargs", [
    pytest.param("cuda:0", dict(binning_backend="numpy"), marks=cuda),
    pytest.param("cuda:0", dict(kernel="Full-SMEM"), marks=cuda),
    ("cpu", dict(binarization="detection")),
    ("cpu", dict(binning="FSBW-R")),
])
def test_auto_backend_is_native_and_names_torch_settings(device, kwargs):
    X, names = chain()
    for backend in ("auto", "native"):
        with pytest.raises(ValueError, match="backend='torch'"):
            tnx.HistogramTE(backend=backend, **kwargs)(X, variable_names=names, device=device)
    assert tnx.HistogramTE(backend="torch", **kwargs)(X, variable_names=names, device=device).backend == "torch"
    assert tnx.HistogramTE()(X, variable_names=names, device=device).backend == "native"


@cuda
def test_explicit_kernel_keeps_default_coarsening():
    rng = np.random.default_rng(9)
    X = rng.lognormal(0, 2, (6, 100)).astype(np.float32)
    ref = tnx.HistogramTE(backend="torch", binning="FSBW-I")(X, device="cuda:0")
    for kernel in ("Scatter-Add", "Full-SMEM", "Adaptive-SMEM"):
        s = tnx.HistogramTE(backend="torch", binning="FSBW-I", kernel=kernel)(X, device="cuda:0")
        assert s.bin_max == ref.bin_max < s.bin_max_alg
        np.testing.assert_allclose(s.matrix_numpy(), ref.matrix_numpy(), rtol=1e-6, atol=1e-7)


def test_trace_refuses_source_subset_scores():
    X, names = chain()
    s = tnx.HistogramTE()(X, variable_names=names, sources=["g0", "g3"], device="cpu")
    with pytest.raises(ValueError, match="every pair"):
        tnx.TRACE(n_surrogates=20)(s)


def test_gaussian_source_lags_not_coerced():
    with pytest.raises(TypeError):
        tnx.GaussianTE(source_lags=(1.5, 2))


# ── load_scrna ───────────────────────────────────────────────────────────────


def test_load_scrna_drops_sources_that_are_not_genes():
    X = np.ones((3, 4), dtype=np.float32)
    with pytest.warns(UserWarning, match="1 of the 3 sources"):
        d = tnx.load_scrna(X, [0.1, 0.2, 0.3, 0.4], [1, 1, 1, 1], gene_names=["a", "b", "c"],
                           sources=["c", "zz", "a"])
    assert d.sources.tolist() == ["c", "a"]
    with pytest.raises(ValueError, match="none of the"):
        tnx.load_scrna(X, [0.1, 0.2, 0.3, 0.4], [1, 1, 1, 1], gene_names=["a", "b", "c"], sources=["zz"])


def test_load_scrna_nan_pseudotime_and_branch_labels():
    X = np.arange(8, dtype=np.float32).reshape(2, 4)
    with pytest.raises(ValueError, match="NaN pseudotime"):
        tnx.load_scrna(X, [0.1, np.nan, 0.2, 0.3], [1, 1, 2, 1], gene_names=["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = tnx.load_scrna(X, [0.1, np.nan, 0.2, 0.3], [1, 2, 1, 1], gene_names=["a", "b"])
    assert d.values.shape == (2, 3)
    with pytest.raises(ValueError, match="integers"):
        tnx.load_scrna(X, [0.1, 0.5, 0.2, 0.3], [1, 1.7, 1, 1], gene_names=["a", "b"])
    d = tnx.load_scrna(X, [0.1, 0.5, 0.2, 0.3], np.array([1.0, 2.0, 1.0, 1.0]), gene_names=["a", "b"])
    assert d.values.shape == (2, 3)


def test_trajectory_sources_documented_as_names():
    doc = tnx.trajectory_grn.__doc__
    assert "integer positions are not accepted" in " ".join(doc.split())


# ── TRACE on several series ─────────────────────────────────────────────────


@cuda
def test_trace_selector_counts_the_lag_pairs_of_the_series():
    from tenex.transferentropy import TransferEntropyEngine

    X, names = chain(n=8, T=300)
    series = [X[:, :150].T.copy(), X[:, 150:].T.copy()]
    segmented = tnx.ExpressionData(X, variable_names=names, segments=[0, 150])
    for device in ("cpu", "cuda:0"):
        scores = tnx.HistogramTE()(segmented, device=device)
        np.testing.assert_array_equal(scores.segments, [0, 150])
        staged = tnx.TRACE(n_surrogates=100)(scores, device=device)
        piped = tnx.Pipeline([tnx.HistogramTE(), tnx.TRACE(n_surrogates=100)])(segmented, device=device)
        whole = tnx.Pipeline([tnx.HistogramTE(), tnx.TRACE(n_surrogates=100)])(X, variable_names=names,
                                                                                device=device)
        np.testing.assert_array_equal(staged.out_te.cpu().numpy(), piped.out_te.cpu().numpy())
        assert not np.array_equal(staged.out_te.cpu().numpy(), whole.out_te.cpu().numpy())
        if device == "cpu":
            continue
        engine = TransferEntropyEngine(data=series, variable_names=names, accelerator="cuda", devices=[0])
        net = engine.infer_network("trace", devices=[0])
        np.testing.assert_array_equal(staged.out_te.cpu().numpy(), np.asarray(net.trace.out_te, dtype=np.float32))
        np.testing.assert_array_equal(staged.in_te.cpu().numpy(), np.asarray(net.trace.in_te, dtype=np.float32))


# ── Gaussian TE with sources on a GPU: the rows of the sources stay rows ─────


@cuda
@pytest.mark.parametrize("output_dtype", [None, "float64"])
def test_gaussian_source_rows_stay_rows_until_read(output_dtype):
    from tenex.te.result import _SourceRowsOutput

    X, names = gaussian_chain(n=40, T=300)
    src = ["g7", "g0", "g3"]
    est = tnx.GaussianTE(output_dtype=output_dtype)
    host = est(X, variable_names=names, sources=src, device="cpu").to_numpy()
    scores = est(X, variable_names=names, sources=src, device="cuda:0")
    held = [scores._partial_correlation, scores._p_values] + ([scores._te_rows] if output_dtype else [])
    assert all(isinstance(value, _SourceRowsOutput) and value.rows.shape == (3, 40) for value in held)
    assert scores.shape == (40, 40) and scores.device.type == "cuda"
    exported = scores.to_numpy()
    cpu = scores.cpu().to_numpy()
    assert isinstance(scores._partial_correlation, _SourceRowsOutput)      # the exports leave the rows
    for key in ("matrix", "partial_correlation", "p_values"):
        assert exported[key].shape == cpu[key].shape == host[key].shape == (40, 40)
        np.testing.assert_array_equal(exported[key], cpu[key])
        np.testing.assert_array_equal(np.flatnonzero(np.abs(exported[key] - (key == "p_values")).sum(1)),
                                      np.flatnonzero(np.abs(host[key] - (key == "p_values")).sum(1)))
    pc = scores.partial_correlation
    assert pc.shape == (40, 40) and pc.is_cuda and scores.partial_correlation is pc
    np.testing.assert_array_equal(pc.cpu().numpy(), exported["partial_correlation"])
    assert scores.p_values.shape == (40, 40) and scores.matrix.shape == (40, 40)
    fdr = tnx.FDR(alpha=0.05)
    assert edges(fdr(est(X, variable_names=names, sources=src, device="cuda:0"))) == edges(fdr(scores))


@cuda
def test_gaussian_source_rows_with_a_host_copy_keep_the_full_shape():
    from tenex.gaussian_te import SourceRows
    from tenex.te.histogram import _device_output

    rows = torch.arange(6, dtype=torch.float64, device="cuda:0").reshape(2, 3)
    held = SourceRows(rows, [2, 0], 3, 1.0)
    held.get()                                       # a host copy beside the device rows
    out = _device_output(held)
    assert out.shape == (3, 3)
    expected = np.array([[3.0, 4.0, 5.0], [1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])
    np.testing.assert_array_equal(out.expand().cpu().numpy(), expected)
    np.testing.assert_array_equal(out.host(), expected)


# ── Gaussian TE without standardization within segments: CPU accuracy ───────


def test_cpu_unstandardized_partial_correlation_with_far_segment_offsets():
    from fractions import Fraction
    import math

    rng = np.random.default_rng(3)
    base = rng.standard_normal((4, 800))
    base[1, 1:] += 0.5 * base[0, :-1]
    starts = [0, 200, 450, 640]
    X = base.copy()
    X[:, :200] += 1e6
    X[:, 450:640] -= 5e5
    data = X.astype(np.float32)
    pc = tnx.GaussianTE(segments=starts, segment_standardize=False, output_dtype="float64")(
        data, device="cpu").to_numpy()["partial_correlation"]
    bounds = starts + [800]
    times = [t for a, b in zip(bounds[:-1], bounds[1:]) for t in range(a, b - 1)]

    def exact(source, target):
        cols = [[Fraction(1)] * len(times), [Fraction(float(data[target, t])) for t in times],
                [Fraction(float(data[source, t])) for t in times], [Fraction(float(data[target, t + 1])) for t in times]]
        gram = [[sum(a * b for a, b in zip(cols[i], cols[j])) for j in range(4)] for i in range(4)]
        for p in range(2):
            for i in range(p + 1, 4):
                factor = gram[i][p] / gram[p][p]
                for j in range(p, 4):
                    gram[i][j] -= factor * gram[p][j]
        return float(gram[2][3]) / math.sqrt(float(gram[2][2]) * float(gram[3][3]))

    for source, target in ((0, 1), (2, 3)):
        assert abs(pc[source, target] - exact(source, target)) < 1e-10
