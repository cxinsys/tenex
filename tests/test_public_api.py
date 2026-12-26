"""Comprehensive contract tests for the unified TENEX public API."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex._device import SmallDataCUDAWarning, resolve_device


def _synthetic_expression(n_vars: int = 16, n_samples: int = 240, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.lognormal(size=(n_vars, n_samples)).astype(np.float32)
    X[1, 1:] += 4.0 * X[0, :-1]
    X[2, 1:] += 4.0 * X[1, :-1]
    names = np.array([f"g{i}" for i in range(n_vars)])
    return X, names


# ── 1. Namespace & Exports ───────────────────────────────────────────────────


def test_clean_namespace_structure():
    for name in (
        "io",
        "te",
        "transforms",
        "inference",
        "pseudotime",
        "kernels",
        "ExpressionData",
        "ScoreMatrix",
        "GRN",
        "NetworkResult",
        "SurrogateResult",
        "TRACEResult",
        "POINTResult",
        "TrajectoryResult",
        "HistogramTE",
        "GaussianTE",
        "MultivariateGaussianTE",
        "MultivariateHistogramTE",
        "NetworkDeconvolution",
        "CLR",
        "FDR",
        "SurrogateTest",
        "TRACE",
        "POINT",
        "Pipeline",
        "load_scrna",
        "log_total_counts",
        "transfer_entropy",
        "infer_network",
        "trajectory_grn",
        "SmallDataCUDAWarning",
        "set_verbose",
        "is_verbose",
        "verbose_mode",
    ):
        assert hasattr(tnx, name), f"missing top-level symbol: {name}"

    # Legacy fragmented symbols are removed from top-level namespace
    for legacy in (
        "TransferEntropyEngine",
        "TransferEntropyResult",
        "NetWeaver",
        "PipelineResult",
        "CudaScores",
        "CudaGraph",
        "CudaRun",
        "ContextLikelihoodRelatedness",
        "NativePipelineResult",
        "run_native_pipeline",
        "run_native_te_multi",
        "MultivariateGaussianTEResult",
        "multivariate_gaussian_te",
        "ScRNAData",
    ):
        assert legacy not in tnx.__all__, f"legacy symbol leaked into __all__: {legacy}"

    # Low-level pseudotime building blocks live in tenex.pseudotime.ops
    assert hasattr(tnx.pseudotime, "ops")
    for op in ("knn", "scanpy_neighbors", "umap_connectivities", "diffusion_map", "to_cupy",
               "umap_embedding", "cluster_cells", "UMAPEmbedding", "CellClusters", "estimate_size_factors",
               "preprocess_cds", "SizeFactors", "PrincipalComponents", "LatentSemanticIndexing"):
        assert hasattr(tnx.pseudotime.ops, op)
        assert op in tnx.pseudotime.ops.__all__
        assert op not in tnx.pseudotime.__all__
        assert not hasattr(tnx.pseudotime, op), op
    # The ops names are the step functions of tenex.pseudotime.steps
    assert sorted(tnx.pseudotime.ops.__all__) == sorted(tnx.pseudotime.steps.__all__)
    assert tnx.pseudotime.ops.umap_embedding is tnx.pseudotime.steps.umap_embedding


# ── 2. Scoped Verbosity (Never Clobbers Global State) ────────────────────────


def test_verbose_mode_never_clobbered():
    prev = tnx.is_verbose()
    try:
        tnx.set_verbose(True)
        assert tnx.is_verbose() is True
        X, names = _synthetic_expression(6, 80)
        _ = tnx.HistogramTE(tau=1)(X, variable_names=names, device="cpu")
        assert tnx.is_verbose() is True

        with tnx.verbose_mode(False):
            assert tnx.is_verbose() is False
        assert tnx.is_verbose() is True

        _ = tnx.HistogramTE(tau=1)(X, variable_names=names, device="cpu", verbose=False)
        assert tnx.is_verbose() is True
    finally:
        tnx.set_verbose(prev)


# ── 3. Unified Device Resolution & Validation ────────────────────────────────


def test_device_resolution_rules():
    assert resolve_device("cpu").is_cpu
    assert resolve_device(torch.device("cpu")).is_cpu

    with pytest.raises(ValueError, match="CPU execution is not supported"):
        resolve_device("cpu", allow_cpu=False, context="gpu_only")

    with pytest.raises(TypeError, match="must not be a bool"):
        resolve_device(True)

    with pytest.raises(ValueError, match="must not be empty"):
        resolve_device([])

    if torch.cuda.is_available():
        r = resolve_device("cuda")
        assert r.is_cuda and not r.is_multi
        r0 = resolve_device(0)
        assert r0.indices == (0,)
        r_all = resolve_device("cuda:all")
        assert len(r_all.indices) == torch.cuda.device_count()
        if torch.cuda.device_count() >= 2:
            with pytest.raises(ValueError, match="supports a single CUDA device"):
                resolve_device([0, 1], allow_multi=False, context="single_only")
            with pytest.raises(ValueError, match="does not silently copy tensors between GPUs"):
                resolve_device(1, input_device=torch.device("cuda:0"), context="x")
        with pytest.raises(ValueError, match="CPU only"):
            resolve_device("cuda", allow_cuda=False, context="monocle3")


# ── 4. Pipeline Validation & Pipe Operator ───────────────────────────────────


def test_pipeline_execution_api_is_device_independent():
    public_methods = {name for name, value in vars(tnx.Pipeline).items()
                      if not name.startswith("_") and callable(value)}
    assert public_methods == {"add", "explain", "run"}
    pipe = tnx.HistogramTE() | tnx.FDR()
    plan = pipe.explain(device="cpu")
    assert plan["device"] == "cpu"
    assert plan["estimator"] == pipe.estimator.name
    assert plan["selector"] == pipe.selector.name


def test_pipeline_structure_and_validation():
    te = tnx.HistogramTE(tau=1)
    nd = tnx.NetworkDeconvolution(scale=0.95)
    clr = tnx.CLR()
    fdr = tnx.FDR(alpha=0.05)

    p1 = tnx.Pipeline([te, nd, clr, fdr])
    p2 = te | nd | clr | fdr
    assert p1.steps == p2.steps
    assert p1.estimator == te
    assert p1.pre_transforms == (nd, clr)
    assert p1.selector == fdr
    assert p1.post_transforms == ()

    # Post-selection edge reweighting with ND is allowed
    p_post = te | fdr | nd
    assert p_post.post_transforms == (nd,)

    # CLR after selector is rejected upfront
    with pytest.raises(ValueError, match="cannot run after selector"):
        _ = te | fdr | clr

    # SurrogateTest / TRACE / POINT after score transforms rejected upfront
    with pytest.raises(ValueError, match="cannot follow score transforms"):
        _ = te | nd | tnx.SurrogateTest(n_surrogates=20)
    with pytest.raises(ValueError, match="cannot follow score transforms"):
        _ = te | clr | tnx.TRACE()
    with pytest.raises(ValueError, match="cannot follow score transforms"):
        _ = te | nd | tnx.POINT()

    # TRACE after GaussianTE rejected upfront
    with pytest.raises(ValueError, match="TRACE requires histogram bins"):
        _ = tnx.GaussianTE() | tnx.TRACE()

    # Duplicate estimator or selector rejected
    with pytest.raises(ValueError, match="at most once"):
        _ = tnx.Pipeline([te, tnx.GaussianTE()])
    with pytest.raises(ValueError, match="at most one Selector"):
        _ = tnx.Pipeline([te, fdr, tnx.SurrogateTest()])


# ── 5. CPU End-to-End & Bit-for-Bit Parity ───────────────────────────────────


def test_cpu_histogram_pipeline_and_device_native_results():
    X, names = _synthetic_expression(10, 150)
    sources = names[:5]
    data = tnx.ExpressionData(values=X, variable_names=names, sources=sources)

    # Eager execution
    te = tnx.HistogramTE(tau=1)
    scores = te(data, device="cpu")
    assert isinstance(scores, tnx.ScoreMatrix)
    assert isinstance(scores.matrix, torch.Tensor)
    assert scores.device == torch.device("cpu")
    assert scores.shape == (10, 10)
    assert scores.bins is not None and isinstance(scores.bins, torch.Tensor)

    # Functional shortcut parity
    scores_fn = tnx.transfer_entropy(data, method="histogram", tau=1, device="cpu")
    torch.testing.assert_close(scores.matrix, scores_fn.matrix, rtol=0, atol=0)

    # ND + CLR + FDR eager vs Pipeline parity
    nd = tnx.NetworkDeconvolution(scale=0.99)
    clr = tnx.CLR()
    fdr = tnx.FDR(alpha=0.2, dpi_trim=True)

    res_eager = fdr(clr(nd(scores)))
    res_pipe = (te | nd | clr | fdr)(data, device="cpu", keep_scores=True, return_intermediates=True)

    assert isinstance(res_eager, tnx.NetworkResult)
    assert isinstance(res_eager.grn, tnx.GRN)
    assert isinstance(res_eager.grn.pairs, torch.Tensor)
    assert isinstance(res_eager.grn.edge_scores, torch.Tensor)
    assert res_eager.pre_trim_grn is not None
    assert res_eager.grn == res_pipe.grn
    assert res_pipe.scores is not None
    assert set(res_pipe.intermediates.keys()) == {"te", "deconvolution", "clr", "fdr"}

    # Post-selection edge ND
    res_reweighted = (te | fdr | nd)(data, device="cpu")
    res_manual = nd(fdr(scores))
    assert res_reweighted.raw_grn is not None
    assert res_reweighted.grn == res_manual.grn

    # Export methods
    exported = res_eager.to_numpy(dtype="float32", index_dtype="auto")
    assert "grn" in exported and "pairs" in exported["grn"]
    if len(res_eager.grn) > 0:
        sif = res_eager.grn.to_sif()
        assert sif.shape == (len(res_eager.grn), 3)
        edges = res_eager.grn.to_edge_list()
        assert len(edges) == len(res_eager.grn)


def test_cpu_gaussian_te_and_nd_consistency():
    X, names = _synthetic_expression(8, 120)
    gte = tnx.GaussianTE(tau=1, history=1)
    scores = gte(X, variable_names=names, device="cpu")
    assert scores.estimator == "gaussian"
    assert isinstance(scores.matrix, torch.Tensor)
    assert isinstance(scores.partial_correlation, torch.Tensor)
    assert isinstance(scores.p_values, torch.Tensor)

    # ND(spectral_norm='auto') uses Lanczos consistently
    nd = tnx.NetworkDeconvolution(scale=0.99)
    nd_lanczos = tnx.NetworkDeconvolution(scale=0.99, spectral_norm="lanczos")
    torch.testing.assert_close(nd(scores).matrix, nd_lanczos(scores).matrix, rtol=0, atol=0)


# ── 6. CUDA Zero-Copy, Fused Workflow & SmallDataCUDAWarning ─────────────────


@pytest.mark.cuda
def test_small_data_cuda_warning_emitted_once():
    from tenex._log import _warned

    _warned.discard("small_data_cuda")
    X, names = _synthetic_expression(8, 100)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scores = tnx.HistogramTE(tau=1)(X, variable_names=names, device="cuda:0")
    assert scores.device == torch.device("cuda:0")
    small_warns = [w for w in caught if issubclass(w.category, SmallDataCUDAWarning)]
    assert len(small_warns) == 1
    assert "device='cpu'" in str(small_warns[0].message)


@pytest.mark.cuda
def test_cuda_zero_copy_device_residency_and_fusion():
    X, names = _synthetic_expression(20, 320)
    X_gpu = torch.as_tensor(X, device="cuda:0")

    te = tnx.HistogramTE(tau=1)
    scores = te(X_gpu, variable_names=names)
    assert scores.device == torch.device("cuda:0")
    assert scores.matrix.is_cuda
    assert scores.bins is not None and scores.bins.is_cuda
    # DLPack shares GPU storage without copying
    dl = torch.from_dlpack(scores)
    assert dl.is_cuda and dl.data_ptr() == scores.matrix.data_ptr()

    # Eager GPU chaining stays on GPU
    nd_lanczos = tnx.NetworkDeconvolution(scale=0.99)
    clr = tnx.CLR()
    fdr = tnx.FDR(alpha=0.15, dpi_trim=False)

    s_nd = nd_lanczos(scores)
    assert s_nd.device == torch.device("cuda:0")
    s_clr = clr(s_nd)
    assert s_clr.device == torch.device("cuda:0")
    res_eager = fdr(s_clr)
    assert res_eager.device == torch.device("cuda:0")
    assert res_eager.grn.pairs.is_cuda and res_eager.grn.edge_scores.is_cuda

    # Pipeline with Lanczos ND produces identical result to eager
    res_pipe = (te | nd_lanczos | clr | fdr)(X_gpu, variable_names=names)
    assert res_pipe.device == torch.device("cuda:0")
    torch.testing.assert_close(res_pipe.grn.pairs, res_eager.grn.pairs, rtol=0, atol=0)
    torch.testing.assert_close(res_pipe.grn.edge_scores, res_eager.grn.edge_scores, rtol=0, atol=0)

    # Explicit SVD ND runs device-resident on GPU with exact intermediates
    nd_svd = tnx.NetworkDeconvolution(scale=0.99, spectral_norm="svd")
    pipe_svd = te | nd_svd | clr | fdr
    assert pipe_svd.explain(device="cuda:0")["mode"] == "staged_device"
    res_svd = pipe_svd(X_gpu, variable_names=names, return_intermediates=True)
    assert res_svd.device == torch.device("cuda:0")
    assert res_svd.grn.pairs.is_cuda
    assert res_svd.intermediates is not None
    assert tuple(res_svd.intermediates.keys()) == ("te", "deconvolution", "clr", "fdr")
    assert res_svd.intermediates["clr"].device == torch.device("cuda:0")

    # Post-selection edge ND on GPU stays on GPU
    res_post = (te | fdr | nd_lanczos)(X_gpu, variable_names=names)
    assert res_post.grn.pairs.is_cuda and res_post.grn.edge_scores.is_cuda
    assert res_post.raw_grn is not None


@pytest.mark.cuda
def test_cuda_surrogate_trace_point_and_trajectory():
    X, names = _synthetic_expression(14, 240)
    X_gpu = torch.as_tensor(X, device="cuda:0")

    # Histogram SurrogateTest (single native CUDA call)
    surr_pipe = tnx.HistogramTE(tau=1) | tnx.SurrogateTest(n_surrogates=20, alpha=0.25)
    surr_res = surr_pipe(X_gpu, variable_names=names, keep_statistics=True)
    assert isinstance(surr_res, tnx.SurrogateResult)
    assert surr_res.device == torch.device("cuda:0")
    assert surr_res.p_values is not None and surr_res.p_values.is_cuda

    # TRACE reusing device-resident ScoreMatrix
    scores = tnx.HistogramTE(tau=1)(X_gpu, variable_names=names)
    tr_res = tnx.TRACE(n_surrogates=20)(scores)
    assert isinstance(tr_res, tnx.TRACEResult)
    assert tr_res.out_te.is_cuda and tr_res.in_te.is_cuda
    assert len(tr_res.top_drivers(3)) == 3

    # Gaussian POINT
    pt_res = tnx.POINT(density="gaussian", n_surrogates=20, alpha=0.1)(X, variable_names=names, device="cuda:0")
    assert isinstance(pt_res, tnx.POINTResult)
    assert pt_res.device == torch.device("cuda:0")
    assert isinstance(pt_res.selected_sources, dict)

    # Trajectory -> GRN on GPU
    pca = torch.randn((240, 6), device="cuda:0", dtype=torch.float32)
    pt = tnx.pseudotime.run("dpt", pca, root=0, device="cuda:0")
    assert pt.device == torch.device("cuda:0")
    traj_res = tnx.trajectory_grn(
        X_gpu,
        pt,
        pipeline=tnx.HistogramTE(tau=1) | tnx.FDR(alpha=0.25, dpi_trim=True),
        variable_names=names,
        keep_scores=True,
    )
    assert isinstance(traj_res, tnx.TrajectoryResult)
    assert traj_res.device == torch.device("cuda:0")
    assert traj_res.cell_order.is_cuda
    assert traj_res.scores is not None and traj_res.scores.device == torch.device("cuda:0")


def test_multivariate_histogram_te_cpu_and_cuda_parity():
    rng = np.random.default_rng(123)
    counts = rng.poisson(2.0, size=(12, 20, 6)).astype(np.float32)
    counts[:, 1:, 2] += 3.0 * counts[:, :-1, 0]
    names = np.array([f"g{i}" for i in range(6)])
    sources = ["g0", "g1"]

    mvhte = tnx.MultivariateHistogramTE(tau=1, num_bins=2, clr=True)
    res_cpu = mvhte(counts, sources=sources, variable_names=names, device="cpu")
    assert isinstance(res_cpu, tnx.ScoreMatrix)
    assert res_cpu.estimator == "multivariate_histogram"
    assert res_cpu.device == torch.device("cpu")
    assert res_cpu.shape == (2, 6)
    assert res_cpu.clr is not None and res_cpu.clr.shape == (2, 6)

    # Functional shortcut parity
    res_fn = tnx.transfer_entropy(
        counts, method="multivariate_histogram", sources=sources, variable_names=names, device="cpu", clr=True
    )
    torch.testing.assert_close(res_cpu.matrix, res_fn.matrix, rtol=0, atol=0)

    if torch.cuda.is_available():
        res_gpu = mvhte(counts, sources=sources, variable_names=names, device="cuda:0")
        assert res_gpu.device == torch.device("cuda:0")
        assert res_gpu.clr is not None and res_gpu.clr.is_cuda
        torch.testing.assert_close(res_gpu.matrix.cpu(), res_cpu.matrix, rtol=0, atol=0)
        torch.testing.assert_close(res_gpu.clr.cpu(), res_cpu.clr, rtol=0, atol=0)


@pytest.mark.cuda
def test_multivariate_gaussian_te_and_surrogate_defaults():
    rng = np.random.default_rng(42)
    counts = rng.poisson(3.0, size=(16, 25, 6)).astype(np.float32)
    counts[:, 1:, 3] += 2.0 * counts[:, :-1, 0]
    names = np.array([f"g{i}" for i in range(6)])

    mvgte = tnx.MultivariateGaussianTE(tau=1, deconvolve=True, nd_scale=0.95, exact_form=True)
    res = mvgte(counts, sources=["g0", "g1"], variable_names=names, device="cuda:0")
    assert res.device == torch.device("cuda:0")
    assert res.matrix.shape == (2, 6)
    assert res.partial_correlation is not None and res.partial_correlation.is_cuda
    assert res.deconvolved is not None and res.deconvolved.is_cuda

    # SurrogateTest paper defaults: n_surrogates=None, shuffle='auto', scaled_chi2 on both histogram & Gaussian
    X, gnames = _synthetic_expression(10, 180)
    h_auto = (tnx.HistogramTE(tau=1) | tnx.SurrogateTest(alpha=0.1))(X, variable_names=gnames, device="cuda:0", keep_statistics=True)
    assert h_auto.n_surrogates > 0
    assert h_auto.shuffle in ("mirror", "circular")
    assert h_auto.p_values is not None and h_auto.p_values.is_cuda

    h_chi2 = (tnx.HistogramTE(tau=1) | tnx.SurrogateTest(n_surrogates=20, p_method="scaled_chi2", alpha=0.1))(
        X, variable_names=gnames, device="cuda:0", keep_statistics=True
    )
    assert h_chi2.p_method == "scaled_chi2"
    assert h_chi2.p_values is not None

    g_chi2 = (tnx.GaussianTE(tau=1) | tnx.SurrogateTest(n_surrogates=20, alpha=0.1))(
        X, variable_names=gnames, device="cuda:0", keep_statistics=True
    )
    assert g_chi2.p_method == "scaled_chi2"
    assert g_chi2.shuffle == "mirror"
    assert g_chi2.p_values is not None and g_chi2.p_values.is_cuda


def test_gaussian_exact_collinearity_and_bartlett_pvalues():
    rng = np.random.default_rng(99)
    n_samples = 120
    X = rng.standard_normal((5, n_samples)).astype(np.float32)
    # Exact linear copy with lag 1 -> |r| = 1 -> TE = +inf, p = 0
    X[1, 1:] = 2.0 * X[0, :-1]
    names = np.array([f"g{i}" for i in range(5)])
    res = tnx.GaussianTE(tau=1, history=1)(X, variable_names=names, device="cpu")
    assert torch.isinf(res.matrix[0, 1]) and res.matrix[0, 1] > 0
    assert float(res.p_values[0, 1]) == 0.0
    # FDR still handles +inf pairs gracefully
    fdr_res = tnx.FDR(alpha=0.05, dpi_trim=False)(res)
    assert (0, 1) in {(int(p[0]), int(p[1])) for p in fdr_res.grn.pairs.tolist()}
