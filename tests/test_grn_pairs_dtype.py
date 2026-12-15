"""The public type of GRN pairs: int64 (n_edges, 2) on GPU and CPU for FDR (pre_trim_grn), DPI (grn),
top_k, CLR, ND, TRACE, and Pipeline, with and without sources; GPU pairs and values equal CPU bit-for-bit."""

import numpy as np
import pytest
import torch

import tenex as tnx
import tenex.inference.fdr as fdr_module

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _data(n=40, t=500, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.random((n, t)).astype(np.float32)
    for k in range(0, n - 1, 3):
        x[k + 1, 1:] += 3.0 * x[k, :-1]
    return x, np.array([f"g{i}" for i in range(n)])


def _scores(device, sources=None):
    x, names = _data()
    return tnx.HistogramTE(tau=1)(x, variable_names=names, sources=sources, device=device), names


def _check(grn: tnx.GRN):
    assert isinstance(grn.pairs, torch.Tensor)
    assert grn.pairs.dtype == torch.int64, grn.pairs.dtype
    assert grn.pairs.ndim == 2 and grn.pairs.shape[1] == 2 and len(grn.pairs) == len(grn)
    return grn.pairs.detach().cpu().numpy()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sources", [None, ["g9", "g0", "g3", "g6"]])
def test_fdr_dpi_and_top_links_pairs_are_int64(device, sources):
    scores, _ = _scores(device, sources)
    res = tnx.FDR(alpha=0.2, dpi_trim=True)(scores, device=device)
    assert len(res.pre_trim_grn) > 0
    _check(res.pre_trim_grn)
    _check(res.grn)

    top = tnx.FDR(top_k=50, dpi_trim=False)(scores, device=device)
    assert len(top.grn) == 50
    _check(top.grn)

    for tr in (tnx.CLR(), tnx.NetworkDeconvolution()):
        for top_k in (0, 30):
            r = tnx.FDR(alpha=0.2, top_k=top_k, dpi_trim=False)(tr(scores, device=device), device=device)
            _check(r.grn)

    if sources is None:
        _check(tnx.TRACE()(scores, device=device).grn)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("sources", [None, ["g9", "g0", "g3", "g6"]])
def test_gpu_pairs_equal_cpu_pairs(monkeypatch, sources):
    cpu_scores, names = _scores("cpu", sources)
    for limit in (fdr_module.GPU_PAIR_LIMIT, 0):
        monkeypatch.setattr(fdr_module, "GPU_PAIR_LIMIT", limit)
        gpu_scores, _ = _scores("cuda:0", sources)
        for scores_in in (cpu_scores, gpu_scores):
            ref = tnx.FDR(alpha=0.2, dpi_trim=True)(scores_in.cpu(), device="cpu")
            got = tnx.FDR(alpha=0.2, dpi_trim=True)(scores_in, device="cuda:0")
            for g, r in ((got.pre_trim_grn, ref.pre_trim_grn), (got.grn, ref.grn)):
                np.testing.assert_array_equal(_check(g), _check(r))
                np.testing.assert_array_equal(
                    g.edge_scores.cpu().numpy().view(np.uint32),
                    r.edge_scores.cpu().numpy().view(np.uint32),
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_pipeline_fdr_pairs_are_int64():
    eager = tnx.GRN(
        source=np.array(["a"]),
        target=np.array(["b"]),
        edge_scores=np.ones(1, np.float32),
        pairs=np.array([[0, 1]], dtype=np.int32),
    )
    assert eager.pairs.dtype == torch.int64
    x, names = _data()
    net = (tnx.HistogramTE() | tnx.FDR(alpha=0.2, dpi_trim=True))(x, variable_names=names, device=0)
    _check(net.pre_trim_grn)
    _check(net.grn)
