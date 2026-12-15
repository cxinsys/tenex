from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""The z-score test of the 'fdr' method has one definition on every route (fdr_select_cpu, the native CPU and GPU
selections, a device-resident matrix, NetWeaver of a result and of an array, infer_network, the native pipeline and
trajectory_grn).

- Benjamini-Hochberg: adjusted_k = p_k / fl(k / m) in float64 (statsmodels fdr_bh, as TENET), the native and the
  Python step alike, also at a level that lies between p_k / fl(k / m) and (p_k * m) / k.
- Moments: the float32 mean and standard deviation of the whole pairwise tree (tenex._pairwise_sum.pairwise_moments,
  values.mean() and values.std() of NumPy 2.3 and later, on every NumPy version) where their error bound is at most
  2^-10 of the standard deviation (_float32_moments_trusted), the float64 two-pass moments otherwise (squares that
  overflow float32, a spread of a few units in the last place); equal values select no pair."""
import warnings

import numpy as np
import pytest
import scipy.stats
import torch

import tenex as tnx
import tenex.native as native_module
import tenex.inference as inference
import tenex.inference.fdr as fdr_module
from tenex.inference import NetWeaver
from tenex.inference.fdr import FDRMethod
from tenex._pairwise_sum import pairwise_moments

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda:0", marks=cuda)]


def _tenet_count(values, fdr):
    """Edges of the definition from the float32 moments of pairwise_moments (the inputs below are trusted): z-score,
    upper tail p of SciPy, adjusted p_k / fl(k / m) with the reverse cumulative minimum, adjusted < fdr."""
    mean, std = pairwise_moments(values)
    z = (values - mean) / std
    p = np.sort(1.0 - scipy.stats.norm.cdf(z))
    m = len(p)
    adjusted = np.minimum.accumulate((p / (np.arange(1, m + 1, dtype=np.int64) / float(m)))[::-1])[::-1]
    return int((adjusted < fdr).sum())


def _boundary_case():
    """A 60 x 60 matrix and a level between p_k / fl(k / m) and (p_k * m) / k of a rank k, where the two
    formulas select different numbers of pairs."""
    n = 60
    rng = np.random.default_rng(0)
    matrix = rng.gamma(1.0, 1.0, size=(n, n)).astype(np.float32)
    matrix[rng.random((n, n)) < 0.02] *= 6
    np.fill_diagonal(matrix, 0)
    return matrix, np.array([f"g{i}" for i in range(n)]), 0.3802487036116436


def _route(monkeypatch, route, device):
    """The native step of the device, or the Python step (the route taken when the native p-values are not
    those of SciPy)."""
    inference._CPU_UPPER_TAIL.clear()
    fdr_module._UPPER_TAIL_BUILD.clear()
    if route == "python":
        monkeypatch.setattr(inference, "_CPU_UPPER_TAIL", [None])
        if device.startswith("cuda"):
            monkeypatch.setitem(fdr_module._UPPER_TAIL_BUILD, ("cuda", torch.device(device).index or 0), None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("route", ["native", "python"])
def test_benjamini_hochberg_of_the_fdr_method_divides_by_the_rounded_factor(monkeypatch, device, route):
    matrix, names, level = _boundary_case()
    values = matrix[~np.eye(len(names), dtype=bool)]
    expected = _tenet_count(values, level)
    mean, std = pairwise_moments(values)
    p = np.sort(1.0 - scipy.stats.norm.cdf((values - mean) / std))
    product_first = (p * np.float64(len(p))) / np.arange(1, len(p) + 1, dtype=np.float64)
    assert int((np.minimum.accumulate(product_first[::-1])[::-1] < level).sum()) != expected   # a boundary level
    _route(monkeypatch, route, device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        grn = NetWeaver(matrix, variable_names=names, fdr=level, dpi_trim=False).infer("fdr", devices=device)
    inference._CPU_UPPER_TAIL.clear()
    fdr_module._UPPER_TAIL_BUILD.clear()
    assert len(grn) == expected == 66


def _cases():
    n = 30
    huge = np.full((n, n), 1e30, np.float32)
    np.fill_diagonal(huge, 0)
    one_ulp = np.full((n, n), 0.37, np.float32)
    one_ulp[0, 1] = np.nextafter(np.float32(0.37), np.float32(1))
    np.fill_diagonal(one_ulp, 0)
    return n, {"squares that overflow": (huge, {0.01: 0, 0.3: 0, 0.6: 0, 1.0: 0}),
               "one unit in the last place": (one_ulp, {0.01: 1, 0.3: 1, 0.6: 870, 1.0: 870})}


@pytest.mark.parametrize("case", ["squares that overflow", "one unit in the last place"])
@pytest.mark.parametrize("device,resident", [("cpu", False), pytest.param("cuda:0", False, marks=cuda),
                                             pytest.param("cuda:0", True, marks=cuda)])
def test_moments_that_float32_cannot_be_trusted_with_are_taken_in_float64(case, device, resident):
    n, cases = _cases()
    matrix, expected = cases[case]
    names = np.array([f"g{i}" for i in range(n)])
    values = matrix[~np.eye(n, dtype=bool)]
    with np.errstate(over='ignore'):
        assert not inference._float32_moments_trusted(values.size, *pairwise_moments(values))
    for level, count in expected.items():
        given = torch.from_numpy(matrix).to(device) if resident else matrix
        grn = FDRMethod().infer(given, names, torch.device(device), fdr=level, top_k=0, dpi_trim=False)
        assert len(grn) == count, (level, len(grn))
    if case == "one unit in the last place":
        assert set(map(tuple, grn.pairs.tolist())) >= {(0, 1)}


def test_float64_z_scores_follow_their_definition():
    rng = np.random.default_rng(3)
    values = (1000.0 + rng.random(5000) * 1e-3).astype(np.float32)        # a mean large against the spread
    assert not inference._float32_moments_trusted(values.size, *pairwise_moments(values))
    z = inference._float64_zscores(values)
    d = values.astype(np.float64) - np.float64(values[0])
    center = d.sum() / d.size
    scale = np.sqrt(((d - center) ** 2).sum() / d.size)
    assert z.dtype == np.float32 and np.array_equal(z, ((d - center) / scale).astype(np.float32))
    assert inference._float64_zscores(np.full(1000, 0.37, np.float32)) is None


def test_trusted_moments_keep_the_float32_z_scores():
    rng = np.random.default_rng(1)
    values = rng.gamma(2.0, 0.02, 200000).astype(np.float32)
    assert inference._float32_moments_trusted(values.size, *pairwise_moments(values))
    for fdr in (0.01, 0.05, 0.3):
        assert len(inference.fdr_select_cpu(values, fdr)) == _tenet_count(values, fdr)


@pytest.mark.parametrize("device", DEVICES)
def test_a_large_offset_gives_the_same_pairs_on_every_route(device):
    rng = np.random.default_rng(8)
    n = 50
    matrix = (1000.0 + rng.random((n, n)) * 1e-3).astype(np.float32)
    matrix[rng.random((n, n)) < 0.02] += np.float32(0.01)
    names = np.array([f"g{i}" for i in range(n)])
    expected = inference.fdr_select_cpu(matrix[~np.eye(n, dtype=bool)], 0.05)
    assert len(expected) > 0
    for resident in ((False, True) if device != "cpu" else (False,)):
        given = torch.from_numpy(matrix).to(device) if resident else matrix
        grn = FDRMethod().infer(given, names, torch.device(device), fdr=0.05, top_k=0, dpi_trim=False)
        assert np.array_equal(grn.pairs, inference.pairs_at(expected, n, None).astype(np.int64))


@cuda
@pytest.mark.parametrize("sources", [None, ["g7", "g2", "g11", "g5"]])
@pytest.mark.parametrize("dpi", [True, False])
def test_native_pipeline_and_trajectory_routes_select_the_edges_of_the_fdr_method(sources, dpi):
    from tenex.pseudotime import PseudotimeResult
    rng = np.random.default_rng(7)
    n, cells = 16, 420
    data = rng.lognormal(0.0, 0.8, size=(n, cells)).astype(np.float32)
    data[rng.random(data.shape) < 0.5] = 0.0
    for target in range(1, 6):
        data[target, 1:] = 0.7 * data[target - 1, :-1] + 0.3 * data[target, 1:]
    names = np.array([f"g{i}" for i in range(n)])
    engine = _TransferEntropyEngine(data, names, sources=sources, devices=[0])
    net = engine.infer_network("fdr", fdr=0.2, dpi_trim=dpi)
    expected = net.grn
    res = _TransferEntropyEngine(data, names, sources=sources, devices=[0]).compute()
    woven = NetWeaver(res, fdr=0.2, dpi_trim=dpi).infer("fdr").grn
    assert np.array_equal(woven.pairs, expected.pairs)
    native = native_module._run_native_pipeline(data, names, sources, device=0, fdr=0.2, dpi=dpi)
    # a pseudotime in the order of the cells: the device route sees the cells of the engine
    trajectory = PseudotimeResult("custom", torch.as_tensor(np.arange(cells, dtype=np.float32), device="cuda"))
    device_route = tnx.trajectory_grn(torch.as_tensor(data, device="cuda"), trajectory, variable_names=names,
                                      sources=sources, fdr=0.2, dpi_trim=dpi, keep_scores=True)
    assert native.edge_sources.dtype == np.int32
    routes = [(np.stack((native.edge_sources, native.edge_targets), axis=1).astype(np.int64), native.edge_scores,
               native.timings, native.matrix),
              (device_route.grn.pairs.detach().cpu().numpy(), device_route.grn.edge_scores.detach().cpu().numpy(),
               device_route.timings, device_route.scores.matrix_numpy())]
    for pairs, values, timings, matrix in routes:
        values = np.asarray(values)
        assert values.dtype == np.float32
        key = np.lexsort((pairs[:, 1], pairs[:, 0]))
        assert np.array_equal(pairs[key], expected.pairs)
        assert np.array_equal(values[key].view(np.uint32), np.asarray(expected.edge_scores).view(np.uint32))
        # the pair order of the native backend: the targets ascending (the sources for each target) without
        # sources, the sources in the given order (the targets for each source) with them
        if sources is None:
            assert np.array_equal(np.lexsort((pairs[:, 0], pairs[:, 1])), np.arange(len(pairs)))
        else:
            slot = {name: i for i, name in enumerate(sources)}
            ranks = [(slot[names[s]], t) for s, t in pairs]
            assert ranks == sorted(ranks)
        assert timings["fdr"] >= 0.0 and "dpi" in timings and matrix is not None
    assert len(expected) > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sources", [None, ["g7", "g2", "g11", "g5"]])
@pytest.mark.parametrize("options", [dict(), dict(dpi_trim=False), dict(fdr=0.3), dict(top_k=25),
                                     dict(dpi_trim_threshold=0.01)])
def test_netweaver_of_an_array_equals_netweaver_of_the_result(device, sources, options):
    """The FDR rule of NetWeaver on the TE matrix given as an array (NumPy, and a CUDA tensor on a GPU) with its
    variable names selects the edges of NetWeaver on the TransferEntropyResult, bit for bit (pairs, scores, the
    edges before trimming), on the CPU and on a GPU."""
    rng = np.random.default_rng(17)
    n, cells = 16, 400
    data = rng.lognormal(0.0, 0.8, size=(n, cells)).astype(np.float32)
    for target in range(1, 6):
        data[target, 1:] = 0.7 * data[target - 1, :-1] + 0.3 * data[target, 1:]
    names = np.array([f"g{i}" for i in range(n)])
    accelerator = "cpu" if device == "cpu" else "cuda"
    result = _TransferEntropyEngine(data, names, accelerator=accelerator).compute()
    want = NetWeaver(result, sources=sources, **options).infer("fdr", devices=device)
    matrix = np.asarray(result.matrix)
    arrays = [matrix] + ([torch.as_tensor(matrix, device=device)] if device != "cpu" else [])
    assert len(want.grn) > 0
    for given in arrays:
        got = NetWeaver(given, variable_names=names, sources=sources, **options).infer("fdr", devices=device)
        assert got.method == want.method == "fdr" and got.fdr == want.fdr
        assert np.array_equal(got.variable_names, want.variable_names)
        for a, b in ((got.grn, want.grn), (got.pre_trim_grn, want.pre_trim_grn)):
            if b is None:
                assert a is None
                continue
            assert np.array_equal(a.pairs, b.pairs) and a.pairs.dtype == b.pairs.dtype
            assert np.array_equal(np.asarray(a.edge_scores).view(np.uint32),
                                  np.asarray(b.edge_scores).view(np.uint32))


@cuda
def test_pipeline_network_without_surrogates_is_refused_by_the_extension():
    from tenex.native import _native_extension
    n = 8
    device = torch.device("cuda:0")
    bins = torch.zeros((n, 3, 1), dtype=torch.uint8, device=device)
    bins[:, 1, 0] = 1
    counts = torch.full((n,), 2, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="z-score test is the 'fdr' method"):
        _native_extension().run_bins(bins, counts, 2, 1, None, 0.01, False, 0.0, 0, 42, 10, 10, False, True, True)


@pytest.mark.parametrize("device", DEVICES)
def test_benjamini_hochberg_rank_is_exact_above_2_24_pairs(device):
    # 4,097 variables: m = 16,781,312 pairs, K = 2^24 + 1 of them hold 1 and share the smallest p-value. The level
    # just above the adjusted value of rank K selects the K pairs, the adjusted value itself none.
    n = 4097
    m = n * (n - 1)
    k = 2**24 + 1
    matrix = np.ones((n, n), dtype=np.float32)
    rows, cols = np.nonzero(~np.eye(n, dtype=bool))
    matrix[rows[:m - k], cols[:m - k]] = 0.0
    names = np.arange(n).astype(str)
    values = matrix[rows, cols]
    mean, std = pairwise_moments(values)
    z = (values - mean) / std
    p = 1.0 - scipy.stats.norm.cdf(z[-1])
    adjusted = p / (np.int64(k) / float(m))
    for level, selected in ((float(np.nextafter(adjusted, 1.0)), k), (float(adjusted), 0)):
        grn = FDRMethod().infer(matrix, names, torch.device(device), fdr=level, top_k=0, dpi_trim=False)
        assert len(grn) == selected
