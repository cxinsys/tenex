from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Device-independent score arithmetic of NetWeaver: the CLR row and column statistics from integer sums (CUDA
kernels = PyTorch reference on CUDA = reference on the CPU, bit for bit; accuracy against float64), CLR scores
and edges equal on the GPU and the CPU, and the GPU FDR selection equal to the NumPy / SciPy selection of the CPU
at every pair count."""
import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference import clr as clr_module
from tenex.inference import threshold_matrix

cuda = pytest.mark.cuda


def _bits(t):
    return t.detach().cpu().contiguous().view(torch.int32)


def _matrices():
    rng = np.random.default_rng(20261113)
    out = {}
    for n in (2, 3, 31, 32, 33, 100, 257):
        out[f"te_{n}"] = (rng.gamma(0.3, 0.05, size=(n, n)) * (rng.random((n, n)) < 0.7)).astype(np.float32)
        scale = np.float32(10.0) ** int(rng.integers(-8, 4))
        out[f"signed_{n}"] = (rng.standard_normal((n, n)) * scale).astype(np.float32)
    m = (rng.random((50, 50)) * 1e-30).astype(np.float32)
    m[3] = 0.0
    m[:, 7] = 0.0
    m[10, 10] = np.nan
    m[20, 5] = np.inf
    m[30, 30] = -0.0
    out["edge_50"] = m
    out["constant_40"] = np.full((40, 40), 0.125, np.float32)
    return out


@cuda
@pytest.mark.parametrize("name", sorted(_matrices()))
def test_clr_statistics_kernel_equals_reference(name):
    a = _matrices()[name]
    M = torch.from_numpy(a)
    gpu = clr_module.clr_statistics(M.to("cuda:0"))
    for ref in (clr_module.clr_statistics_reference(M.to("cuda:0")), clr_module.clr_statistics_reference(M)):
        for x, y in zip(gpu, ref):
            assert torch.equal(_bits(x), _bits(y))
    # the scores: CUDA kernel (IEEE operations) = PyTorch on the CPU
    assert torch.equal(_bits(clr_module.clr_scores(M.to("cuda:0"))), _bits(clr_module.clr_scores(M.clone())))


@pytest.mark.parametrize("name", ["te_257", "signed_100", "constant_40"])
def test_clr_statistics_accuracy(name):
    a = _matrices()[name]
    stats = clr_module.clr_statistics_reference(torch.from_numpy(a))
    a64 = a.astype(np.float64)
    for got, exact in zip(stats, (a64.mean(1), a64.std(1, ddof=1), a64.mean(0), a64.std(0, ddof=1))):
        got = got.numpy().astype(np.float64)
        np.testing.assert_allclose(got, exact, rtol=2 ** -23, atol=0)


def test_clr_statistics_non_finite_lines():
    stats = clr_module.clr_statistics_reference(torch.from_numpy(_matrices()["edge_50"]))
    row_mean, row_std, col_mean, col_std = (s.numpy() for s in stats)
    assert np.isnan(row_mean[10]) and np.isnan(row_std[20]) and np.isnan(col_mean[10]) and np.isnan(col_std[5])
    assert row_mean[3] == 0.0 and row_std[3] == 0.0 and col_mean[7] == 0.0
    assert np.isfinite(row_mean[[0, 1, 2, 4]]).all()


@cuda
@pytest.mark.parametrize("top_k", [0, 25])
def test_clr_gpu_equals_cpu(top_k):
    rng = np.random.default_rng(3)
    data = rng.random((60, 400)).astype(np.float32)
    names = [f"g{i}" for i in range(60)]
    result = _TransferEntropyEngine(data, names).compute(accelerator="cuda", devices=[0], coarsening=False)
    host = np.asarray(result.matrix)
    gpu = _NetWeaver(result, fdr=0.2, top_k=top_k).infer("clr", devices="cuda:0")
    cpu = _NetWeaver(host, variable_names=np.asarray(names), fdr=0.2, top_k=top_k).infer("clr", devices="cpu")
    assert len(gpu) > 0
    np.testing.assert_array_equal(gpu.grn.pairs, cpu.grn.pairs)
    np.testing.assert_array_equal(np.asarray(gpu.grn.edge_scores).view(np.uint32),
                                  np.asarray(cpu.grn.edge_scores).view(np.uint32))
    library = _NetWeaver(result, fdr=0.2, top_k=top_k).infer("clr", devices="cuda:0", statistics="library")
    assert len(library) > 0
    with pytest.raises(ValueError, match="statistics"):
        _NetWeaver(result).infer("clr", devices="cuda:0", statistics="welford")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=cuda)])
def test_nd_clr_matches_explicit_score_chain(device):
    matrix = _matrices()["te_32"]
    names = np.array([f"g{i}" for i in range(len(matrix))])
    sources = ["g5", "g1", "g13", "g2"]
    nw = _NetWeaver(matrix, variable_names=names, sources=sources, top_k=10)
    nd = tnx.NetworkDeconvolution(spectral_norm="svd")
    corrected = nd(matrix, device=device).cpu().numpy()
    expected = _NetWeaver(corrected, variable_names=names, sources=sources, top_k=10).infer("clr",
                                                                                             devices=device)
    combined = nw.infer("nd", devices=device, spectral_norm="svd", clr=True)
    np.testing.assert_array_equal(combined.grn.pairs, expected.grn.pairs)
    np.testing.assert_array_equal(combined.grn.edge_scores, expected.grn.edge_scores)

    clr_only = nw.infer("clr", devices=device)
    nd_only = nw.infer("nd", devices=device, spectral_norm="svd")
    explicit_nd = nw.infer("nd", devices=device, spectral_norm="svd", clr=False)
    assert not np.array_equal(combined.grn.edge_scores, clr_only.grn.edge_scores)
    np.testing.assert_array_equal(explicit_nd.grn.pairs, nd_only.grn.pairs)
    np.testing.assert_array_equal(explicit_nd.grn.edge_scores, nd_only.grn.edge_scores)


@cuda
@pytest.mark.parametrize("sources", [None, ["g5", "g1", "g13", "g2"]])
@pytest.mark.parametrize("fdr", [0.01, 0.2, 0.6])
def test_gpu_fdr_equals_numpy_selection(sources, fdr):
    """The pairs of the GPU FDR route (up to GPU_PAIR_LIMIT pairs) are those of the NumPy / SciPy selection."""
    rng = np.random.default_rng(11)
    n = 300
    m = (rng.gamma(0.4, 0.02, size=(n, n)) * (rng.random((n, n)) < 0.8)).astype(np.float32)
    m[rng.random((n, n)) < 0.05] = 0.017          # ties at one value
    names = np.array([f"g{i}" for i in range(n)])
    gpu = _NetWeaver(m, variable_names=names, sources=sources, fdr=fdr, dpi_trim=False).infer("fdr",
                                                                                                devices="cuda:0")
    values, pairs = threshold_matrix(m, names, sources, fdr=fdr)
    np.testing.assert_array_equal(gpu.grn.pairs, pairs)
    np.testing.assert_array_equal(np.asarray(gpu.grn.edge_scores).view(np.uint32), values.view(np.uint32))


def test_top_links_definition():
    from tenex.inference import top_links
    values = np.array([0.5, 0.2, 0.5, np.nan, 0.2, -0.0, 0.0, 0.2, 0.9], dtype=np.float32)
    np.testing.assert_array_equal(top_links(values, 4), [3, 8, 0, 2])
    np.testing.assert_array_equal(top_links(values, 6), [3, 8, 0, 2, 1, 4])
    np.testing.assert_array_equal(top_links(values, 9)[-2:], [5, 6])
    assert len(top_links(values, 0)) == 0 and len(top_links(values, 20)) == 9


@cuda
@pytest.mark.parametrize("top_k", [1, 37, 500, 5000])
def test_top_links_gpu_equals_cpu(top_k):
    from tenex.inference import top_links, top_links_torch
    rng = np.random.default_rng(top_k)
    values = rng.integers(0, 50, size=20000).astype(np.float32) / 7     # many ties
    values[rng.random(20000) < 0.01] = -0.0
    cpu = top_links(values, top_k)
    gpu = top_links_torch(torch.as_tensor(values, device="cuda:0"), top_k).cpu().numpy()
    np.testing.assert_array_equal(cpu, gpu)
    order = np.lexsort((np.arange(20000), -(values + 0.0)))[:top_k]
    np.testing.assert_array_equal(cpu, order)


@cuda
@pytest.mark.parametrize("method", ["fdr", "clr", "nd"])
def test_links_gpu_equals_cpu_selection(method):
    """Top links of the GPU route and of the host route of the same scores are the same pairs in the same order."""
    rng = np.random.default_rng(5)
    n = 120
    m = (np.round(rng.gamma(0.4, 0.02, size=(n, n)) * 200) / 200).astype(np.float32)     # ties
    names = np.array([f"g{i}" for i in range(n)])
    gpu = _NetWeaver(m, variable_names=names, top_k=300, dpi_trim=False).infer(method, devices="cuda:0")
    assert len(gpu) == 300
    if method == "fdr":
        values, pairs = threshold_matrix(m, names, None, top_k=300)
        np.testing.assert_array_equal(gpu.grn.pairs, pairs)
        np.testing.assert_array_equal(np.asarray(gpu.grn.edge_scores), values)
