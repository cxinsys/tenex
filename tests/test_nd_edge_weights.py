import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference import make_grn


def test_nd_reweights_the_same_directed_edges_as_the_standalone_matrix():
    names = np.array(["a", "isolated", "b", "c"])
    pairs = np.array([[2, 3], [0, 3], [0, 2]])
    weights = np.array([0.9, 0.01, 1.0], dtype=np.float32)
    grn = make_grn(names, pairs, weights)
    scores = np.zeros((len(names), len(names)), dtype=np.float32)
    sources, targets = pairs.T
    scores[sources, targets] = weights

    nd = tnx.NetworkDeconvolution(spectral_norm="svd")
    result = nd(grn, device="cpu")
    expected = nd(scores, device="cpu").numpy()[sources, targets]
    np.testing.assert_allclose(result.edge_scores.numpy(), expected, rtol=1e-6)
    np.testing.assert_array_equal(result.pairs.numpy(), pairs)
    np.testing.assert_array_equal(result.source, names[sources])
    np.testing.assert_array_equal(result.target, names[targets])
    np.testing.assert_array_equal(grn.edge_scores.numpy(), scores[sources, targets])
    assert float(result.edge_scores[1]) == 0.0


def test_nd_on_an_empty_graph_and_invalid_input():
    names = np.array(["a", "b"])
    nd = tnx.NetworkDeconvolution()
    empty = make_grn(names, np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32))
    assert nd(empty, device="cpu") == empty
    assert nd(np.empty((0, 0), dtype=np.float32), device="cpu").shape == (0, 0)
    with pytest.raises(ValueError, match="square"):
        nd(np.ones((2, 3), dtype=np.float32), device="cpu")
    with pytest.raises(ValueError, match="finite"):
        nd(np.array([[0, np.nan], [0, 0]], dtype=np.float32), device="cpu")
    duplicate = make_grn(names, np.array([[0, 1], [0, 1]]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="unique directed edges"):
        nd(duplicate, device="cpu")
    for scale in (0.0, 1.0, float("nan"), np.nextafter(1.0, 0.0)):
        with pytest.raises(ValueError, match="scale"):
            tnx.NetworkDeconvolution(scale=scale)


def test_nd_scale_changes_indirect_edge_weights():
    matrix = np.array([[0, 0.9, 0.6], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
    norm = np.linalg.norm(matrix, ord=2)
    for scale in (0.5, 0.99):
        scaled = matrix * (scale / norm)
        expected = np.maximum(scaled - scaled @ scaled, 0)
        result = tnx.NetworkDeconvolution(spectral_norm="svd", scale=scale)(matrix, device="cpu")
        np.testing.assert_allclose(result.numpy(), expected, atol=1e-7)


def _chain():
    rng = np.random.default_rng(111)
    data = rng.normal(size=(8, 700)).astype(np.float32)
    data[1, 1:] += 3 * data[0, :-1]
    data[2, 1:] += 3 * data[1, :-1]
    return data, np.array([f"g{i}" for i in range(len(data))])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "base_pipe",
    [
        tnx.HistogramTE() | tnx.FDR(alpha=0.2),
        tnx.HistogramTE() | tnx.TRACE(n_surrogates=5),
        tnx.HistogramTE() | tnx.SurrogateTest(n_surrogates=6, min_distinct=6, alpha=0.2),
        tnx.GaussianTE() | tnx.SurrogateTest(n_surrogates=6, alpha=0.2),
        tnx.Pipeline([tnx.POINT(density="histogram", n_surrogates=39)]),
        tnx.Pipeline([tnx.POINT(density="gaussian", n_surrogates=39)]),
    ],
)
def test_post_selection_nd_preserves_inference_and_reweights_edges(base_pipe):
    data, names = _chain()
    raw = base_pipe(data, variable_names=names, device=0, keep_statistics=True)
    nd = tnx.NetworkDeconvolution(scale=0.5)
    result = (base_pipe | nd)(data, variable_names=names, device=0, keep_statistics=True)

    assert raw.raw_grn is None
    assert result.raw_grn == raw.grn
    torch.testing.assert_close(result.grn.pairs, raw.grn.pairs, rtol=0, atol=0)
    svd = tnx.NetworkDeconvolution(spectral_norm="svd", scale=0.5)
    expected = svd(raw.grn, device="cuda:0")
    torch.testing.assert_close(result.grn.edge_scores, expected.edge_scores, atol=5e-7, rtol=1e-5)
    assert result.plan["edge_deconvolution"]["stage"] == "selected_edges"
    assert result.plan["edge_deconvolution"]["scale"] == 0.5
    if isinstance(raw, tnx.POINTResult):
        assert len(raw.grn) >= 2
        assert result.selected_sources == raw.selected_sources
    if isinstance(raw, tnx.SurrogateResult):
        torch.testing.assert_close(result.effective_te, raw.effective_te, rtol=0, atol=0)
        torch.testing.assert_close(result.p_values, raw.p_values, rtol=0, atol=0)
    if isinstance(raw, tnx.TRACEResult):
        torch.testing.assert_close(result.out_te, raw.out_te, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_point_only_pipeline_runs_with_custom_nd_and_without_shared_te():
    data, names = _chain()
    nd = tnx.NetworkDeconvolution(spectral_norm="svd", solve="library")
    pipe = tnx.POINT(density="gaussian", n_surrogates=39) | nd
    res = pipe(data, variable_names=names, device=0)
    assert res.scores is None
    assert res.plan["edge_deconvolution"]["spectral_norm"] == "svd"
    torch.testing.assert_close(res.grn.pairs, res.raw_grn.pairs, rtol=0, atol=0)
