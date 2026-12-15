import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference.clr import clr_scores
from tenex.inference.nd import reference_deconvolution
from tenex.native import _native_extension


pytestmark = pytest.mark.cuda


def expression(n=28):
    values = np.random.default_rng(21).lognormal(size=(n, 400)).astype(np.float32)
    values[1, 1:] += 4 * values[0, :-1]
    values[2, 1:] += 4 * values[1, :-1]
    return values, np.array([f"g{i}" for i in range(n)])


def same_graph(a, b):
    ga = a.grn if isinstance(a, tnx.NetworkResult) else a
    gb = b.grn if isinstance(b, tnx.NetworkResult) else b
    assert ga.device == gb.device == torch.device("cuda:0")
    torch.testing.assert_close(ga.pairs, gb.pairs, rtol=0, atol=0)
    torch.testing.assert_close(ga.edge_scores, gb.edge_scores, rtol=0, atol=0)


@pytest.mark.parametrize("top_k", [0, 7])
def test_composed_eager_and_pipeline_share_cuda_operators(top_k):
    data, names = expression()
    sources = names[:15]
    te = tnx.HistogramTE(tau=1)
    nd_svd = tnx.NetworkDeconvolution(spectral_norm="svd")
    clr = tnx.CLR()
    fdr = tnx.FDR(alpha=0.15, top_k=top_k, dpi_trim=False)

    scores = te(data, variable_names=names, sources=sources, device=0)
    assert scores.device == torch.device("cuda:0")
    old_scores = clr_scores(reference_deconvolution(scores.matrix))
    new_scores = clr(nd_svd(scores))
    torch.testing.assert_close(new_scores.matrix, old_scores, rtol=2e-6, atol=1e-6)

    eager = fdr(new_scores)
    assert len(eager) > 0

    pipe = te | nd_svd | clr | fdr
    assert pipe.explain(device=0)["mode"] == "staged_device"
    fused = pipe(data, variable_names=names, sources=sources, device=0)
    functional = tnx.infer_network(
        data,
        estimator=te,
        transforms=(nd_svd, clr),
        selector=fdr,
        variable_names=names,
        sources=sources,
        device=0,
    )
    same_graph(fused, eager)
    same_graph(functional, eager)

    # CPU reference parity
    cpu_ref = fdr(new_scores.cpu(), device="cpu")
    np.testing.assert_array_equal(eager.grn.to_numpy()["pairs"], cpu_ref.grn.to_numpy()["pairs"])
    np.testing.assert_array_equal(eager.grn.to_numpy()["edge_scores"], cpu_ref.grn.to_numpy()["edge_scores"])


def test_cuda_input_and_deconvolution_after_surrogate_selection():
    data, names = expression()
    gpu_data = torch.as_tensor(data, device="cuda:0")
    te = tnx.HistogramTE(tau=1)
    surr = tnx.SurrogateTest(alpha=0.25, n_surrogates=20)
    nd_svd = tnx.NetworkDeconvolution(spectral_norm="svd", solve="fixed")

    sel_pipe = te | surr
    assert sel_pipe.explain(device=0)["mode"] == "native_surrogate"
    res = sel_pipe(gpu_data, variable_names=names)
    assert len(res) > 0
    composed = (sel_pipe | nd_svd)(gpu_data, variable_names=names)
    same_graph(composed, nd_svd(res))
    torch.testing.assert_close(res.grn.pairs, composed.grn.pairs, rtol=0, atol=0)

    # Host input matches CUDA input bit-for-bit
    host_res = sel_pipe(data, variable_names=names, device=0)
    same_graph(res, host_res)


def test_pipeline_rejects_unsupported_orders_and_keeps_empty_graph():
    data, names = expression()
    te = tnx.HistogramTE()
    nd = tnx.NetworkDeconvolution()
    clr = tnx.CLR()
    with pytest.raises(ValueError, match="cannot run after selector"):
        _ = te | tnx.FDR() | clr
    with pytest.raises(ValueError, match="cannot follow score transforms"):
        _ = te | nd | tnx.SurrogateTest()

    empty_scores = tnx.ScoreMatrix(torch.zeros((len(names), len(names)), device="cuda:0"), names)
    res = nd(tnx.FDR()(empty_scores))
    assert res.device == torch.device("cuda:0")
    assert res.grn.pairs.shape == (0, 2)
    assert len(res) == 0


def test_intermediates_stay_device_resident_and_share_pytorch_storage():
    data, names = expression()
    gpu_data = torch.as_tensor(data, device="cuda:0")
    nd_svd = tnx.NetworkDeconvolution(spectral_norm="svd")
    clr = tnx.CLR()
    pipe = tnx.HistogramTE() | nd_svd | clr | tnx.FDR(top_k=7, dpi_trim=False)
    run = pipe(gpu_data, variable_names=names, return_intermediates=True)
    assert tuple(run.intermediates.keys()) == ("te", "deconvolution", "clr", "fdr")
    clr_sm = run.intermediates["clr"]
    assert clr_sm.matrix.is_cuda
    assert clr_sm.matrix.data_ptr() == torch.from_dlpack(clr_sm).data_ptr()

    surr_pipe = tnx.HistogramTE() | tnx.SurrogateTest(n_surrogates=20, alpha=0.25) | nd_svd
    surr_run = surr_pipe(gpu_data, variable_names=names, keep_statistics=True, return_intermediates=True)
    assert len(surr_run) > 0
    assert surr_run.effective_te is not None and surr_run.effective_te.is_cuda
    assert surr_run.p_values is not None and surr_run.p_values.shape == (len(names), len(names))
    same_graph(surr_run, nd_svd(surr_run.raw_grn))


def test_cupy_shares_native_cuda_buffers():
    pytest.importorskip("cupy")
    data, names = expression()
    gpu_data = torch.as_tensor(data, device="cuda:0")
    scores = tnx.HistogramTE()(gpu_data, variable_names=names)
    assert scores.to_cupy().data.ptr == scores.to_torch().data_ptr()
    res = tnx.FDR(top_k=8, dpi_trim=False)(scores)
    for key, value in res.grn.to_cupy().items():
        assert value.data.ptr == res.grn.to_torch()[key].data_ptr()


def test_gaussian_cuda_input_and_segmented_reference():
    data, names = expression(9)
    sources = names[::2]
    starts = [0, 109, 191, 296]
    gte = tnx.GaussianTE(tau=3, segments=starts, outputs=("te",))
    gpu_data = torch.as_tensor(data, device="cuda:0")

    eager = gte(gpu_data, variable_names=names, sources=sources)
    expected = gte(data, variable_names=names, sources=sources, device="cpu")
    np.testing.assert_allclose(eager.matrix_numpy(), expected.matrix_numpy(), rtol=2e-5, atol=1e-7)

    nd_svd = tnx.NetworkDeconvolution(spectral_norm="svd")
    fdr = tnx.FDR(top_k=7, dpi_trim=False)
    same_graph(
        (gte | nd_svd | fdr)(gpu_data, variable_names=names, sources=sources),
        fdr(nd_svd(eager)),
    )

    surr = tnx.SurrogateTest(alpha=0.25, n_surrogates=15, p_method="parametric", shuffle="circular")
    host_surr = (gte | surr)(data, variable_names=names, sources=sources, device=0, keep_statistics=True)
    gpu_surr = (gte | surr)(gpu_data, variable_names=names, sources=sources, keep_statistics=True)
    same_graph(gpu_surr, host_surr)
    np.testing.assert_allclose(
        gpu_surr.p_values.cpu().numpy(), host_surr.p_values.cpu().numpy(), rtol=2e-5, atol=1e-7
    )
