"""Native Apple transfers must agree with the public staged estimator and selector."""
import platform
import sys

import numpy as np
import pytest
import torch
import tenex as tx
from tenex.apple import _benchmark_network

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64", reason="Apple Silicon build required")


@pytest.mark.parametrize("mode,route", [
    ("binary", "cpu"), ("binary", "metal"), ("binary", "metal_exact"),
    ("binary", "coreml"), ("binary", "cpu_coreml"), ("binary", "hybrid"), ("binary", "triple"), ("histogram", "cpu"),
    ("histogram", "metal"), ("histogram", "metal_exact"),
    ("gaussian", "cpu"), ("gaussian", "metal")])
def test_native_network(mode, route):
    if route in ("hybrid", "coreml", "cpu_coreml", "triple") and int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("the Core ML model requires macOS 15")
    rng = np.random.default_rng(121)
    x = rng.normal(size=(43, 536)).astype("f")
    x[0] = 0
    x[3, 2:] += 2*x[8, :-2]
    gaussian = mode == "gaussian"
    est = tx.GaussianTE(tau=2) if gaussian else tx.HistogramTE(
        tau=2, backend="torch", coarsening=False, binarization="detection" if mode == "binary" else None)
    ref = (est | tx.FDR(use_p_values=gaussian))(x, device="cpu", keep_scores=True)
    result = _benchmark_network(x, mode=mode, route=route, tau=2)
    fast = route == "metal" and not gaussian
    for attr in (("partial_correlation", "p_values") if gaussian else ("bins", "n_per_var")):
        a, b = getattr(result.scores, attr), getattr(ref.scores, attr)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in [(result.scores.matrix, ref.scores.matrix),
                 (result.grn.edge_scores, ref.grn.edge_scores),
                 (result.pre_trim_grn.edge_scores, ref.pre_trim_grn.edge_scores)]:
        torch.testing.assert_close(a, b, rtol=1e-5 if fast else 0, atol=8e-7 if fast else 0)
    for field in ("grn", "pre_trim_grn"):
        assert torch.equal(getattr(result, field).pairs, getattr(ref, field).pairs)


def test_native_api_validation():
    x = np.ones((3, 71), dtype="f")
    assert not len(_benchmark_network(x, mode="binary", route="cpu").grn)
    with pytest.raises(RuntimeError, match="unsupported"):
        _benchmark_network(x, mode="histogram", route="hybrid")
    with pytest.raises(TypeError, match="float32"):
        _benchmark_network(x.astype("d"))
    with pytest.raises(RuntimeError, match="non-finite"):
        _benchmark_network(x * np.inf)


@pytest.mark.parametrize("route", ["cpu", "metal"])
def test_gaussian_selection_order(route):
    x = np.random.default_rng(38).normal(size=(65, 513)).astype("f")
    x[1:, 1:] += x[:-1, :-1] * 1.25
    ref = (tx.GaussianTE() | tx.FDR(use_p_values=True))(x, device="cpu", keep_scores=True)
    net = _benchmark_network(x, mode="gaussian", route=route)
    assert len(net.grn) > 1
    for field in ("grn", "pre_trim_grn"):
        a, b = getattr(net, field), getattr(ref, field)
        assert torch.equal(a.pairs, b.pairs)
        assert torch.equal(a.edge_scores, b.edge_scores)
    assert torch.equal(net.scores.p_values, ref.scores.p_values)


@pytest.mark.parametrize("history", [31, 32, 33, 1024, 1025])
def test_binary_metal_matrix_storage(history):
    rng = np.random.default_rng(284)
    x = rng.normal(size=(67, history + 2)).astype("f")
    x[0] = 1
    x[2, 2:] += x[9, :-2]
    expected = _benchmark_network(x, mode="binary", route="cpu", tau=2).scores.matrix
    matrix = _benchmark_network(x, mode="binary", route="metal", tau=2).scores.matrix
    assert matrix.is_contiguous()
    assert not matrix.diagonal().count_nonzero()
    torch.testing.assert_close(matrix, expected, rtol=1e-5, atol=8e-7)
    # A surviving view must keep the Metal storage alive across subsequent calls.
    view = matrix.T
    saved = view.clone()
    del matrix
    for _ in range(3):
        other = _benchmark_network(rng.normal(size=x.shape).astype("f"), mode="binary", route="metal", tau=2)
        assert other.scores.matrix.data_ptr() != view.data_ptr()
        assert torch.equal(view, saved)


@pytest.mark.parametrize("n,length", [(2, 64), (3, 65), (39, 129)])
def test_triple_partition(n, length):
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("the Core ML model requires macOS 15")
    x = np.random.default_rng(448).normal(size=(n, length + 1)).astype("f")
    x[1] = 0
    ref = _benchmark_network(x, mode="binary", route="cpu")
    got = _benchmark_network(x, mode="binary", route="triple")
    assert torch.equal(got.scores.matrix, ref.scores.matrix)
    assert torch.equal(got.grn.pairs, ref.grn.pairs)


@pytest.mark.parametrize("n,time", [(2, 65), (39, 514), (1027, 36)])
def test_cpu_coreml_shared_tiles(n, time):
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("the Core ML model requires macOS 15")
    x = np.random.default_rng(216).normal(size=(n, time)).astype("f")
    x[0] = 1
    ref = _benchmark_network(x, mode="binary", route="cpu")
    got = _benchmark_network(x, mode="binary", route="cpu_coreml")
    assert torch.equal(got.scores.matrix, ref.scores.matrix)
    for field in ("pre_trim_grn", "grn"):
        assert torch.equal(getattr(got, field).pairs, getattr(ref, field).pairs)


@pytest.mark.parametrize("method", ["detection", "median", "quantile"])
def test_automatic_public_api(method):
    assert not hasattr(tx, "apple_network")
    x = np.random.default_rng(374).normal(size=(53, 133)).astype("f")
    x[0] = 1
    names = [f"gene{i}" for i in range(len(x))]
    est = tx.HistogramTE(binarization=method, tau=2)
    opts = dict(binarization=method, tau=2)
    ref = tx.HistogramTE(**opts, backend="torch")(x, variable_names=names, device="cpu")
    for result in (est(x, variable_names=names), tx.transfer_entropy(x, variable_names=names, **opts),
                   tx.Pipeline([est])(x, variable_names=names, device=None)):
        assert "packed CPU" in result.backend_reason
        assert np.array_equal(result.variable_names, names)
        for field in ("matrix", "bins", "n_per_var"):
            assert torch.equal(getattr(result, field), getattr(ref, field))
    pipe = est | tx.CLR() | tx.FDR(top_k=15, dpi_trim=False)
    expected = (tx.HistogramTE(**opts, backend="torch") | tx.CLR() | tx.FDR(top_k=15, dpi_trim=False))(
        x, device="cpu", keep_scores=True)
    net = pipe(x, return_intermediates=True)
    assert net.scores is None
    assert "packed CPU" in net.intermediates["te"].backend_reason
    assert torch.equal(net.grn.pairs, expected.grn.pairs)
    assert torch.equal(net.grn.edge_scores, expected.grn.edge_scores)
    net = tx.infer_network(x, estimator_kwargs=opts, keep_scores=True)
    assert torch.equal(net.scores.matrix, ref.matrix)
    assert "packed CPU" in net.scores.backend_reason


def test_apple_auto_respects_constraints(monkeypatch):
    from tenex.kernels import cpu_kernel
    x = np.random.default_rng(453).normal(size=(24, 91)).astype("f")
    est = tx.HistogramTE(binarization="detection")

    def fail(*args):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(cpu_kernel, "automatic_binary_scores", fail)
    for scores in (tx.HistogramTE(binarization="detection", backend="torch")(x, device="cpu"),
                   est(x, sources=["v1", "v3"]),
                   tx.HistogramTE(binarization="detection", kernel="CPU-Kernel")(x)):
        assert scores.kernel == "CPU-Kernel"
    with pytest.raises(RuntimeError, match="injected failure"):
        est(x)
    with pytest.raises(ValueError, match="native backend"):
        tx.HistogramTE(backend="native", binarization="detection")(x)


def test_apple_auto_native_tiles():
    x = np.random.default_rng(45).normal(size=(1100, 514)).astype("f")
    pipe = tx.HistogramTE(binarization="detection") | tx.FDR()
    actual = pipe(x, keep_scores=True)
    expected = (tx.HistogramTE(binarization="detection", backend="torch") | tx.FDR())(
        x, device="cpu", keep_scores=True)
    assert torch.equal(actual.scores.matrix, expected.scores.matrix)
    for field in ("pre_trim_grn", "grn"):
        assert torch.equal(getattr(actual, field).pairs, getattr(expected, field).pairs)
        assert torch.equal(getattr(actual, field).edge_scores, getattr(expected, field).edge_scores)


@pytest.mark.parametrize("mode,route,sparse", [
    ("binary", "metal", False),
    ("histogram", "metal", False),
    ("histogram", "metal", True),
    ("histogram", "metal_exact", True),
])
def test_shared_network_result_lifetime(mode, route, sparse):
    rng = np.random.default_rng(413)
    x = rng.normal(size=(1027, 35)).astype("f").T
    if sparse:
        x[rng.random(x.shape) < .94] = 0
    x[0] = 1
    x[1] = 0
    ref = _benchmark_network(x, mode=mode, route="cpu", tau=3).scores
    got = _benchmark_network(x, mode=mode, route=route, tau=3).scores
    # Hold only tensor views across a second dispatch and input mutation.
    states = got.bins[:, ::2]
    counts = got.n_per_var[:]
    scores = got.matrix[:, 1:]
    del got
    x.fill(0)
    other = _benchmark_network(x, mode=mode, route=route, tau=3).scores
    assert not torch.count_nonzero(other.matrix)
    torch.testing.assert_close(states, ref.bins[:, ::2], rtol=0, atol=0)
    torch.testing.assert_close(counts, ref.n_per_var, rtol=0, atol=0)
    torch.testing.assert_close(scores, ref.matrix[:, 1:], rtol=1e-5, atol=8e-7)


@pytest.mark.parametrize("length,lag", [(1, 1), (63, 3), (64, 1), (65, 2), (127, 7),
                                        (128, 3), (129, 65), (255, 2), (256, 1), (517, 17)])
def test_binary_packed_counts_and_score_cache(length, lag):
    from tenex.kernels.cpu_kernel import _load_module

    module = _load_module()
    rng = np.random.default_rng(length)
    x = rng.binomial(1, 0.08, (41, length + lag, 1)).astype("i")
    x[0] = 0
    x[1] = 1
    x[2:6] = 0
    # Repeated source totals on either side of the cache boundary. Different
    # targets distinguish equal marginals with different joint counts.
    for i, count in enumerate((255, 256, 255, 256), start=2):
        x[i, :min(count, length)] = 1
    x[6, ::2] = 1
    x[6, 1::2] = 0
    bins = torch.from_numpy(x)
    states = bins.amax((1, 2)).long() + 1
    expected = module.compute_pairfree(bins, states, lag, 0, -1, libm_log2=False)
    previous = torch.get_num_threads()
    try:
        for workers in (1, 4):
            torch.set_num_threads(workers)
            actual, shared = module.apple_binary_scores(bins, lag, "")
            assert not shared
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize("stride", [1, 2])
def test_binary_input_storage(dtype, stride):
    from tenex.kernels.cpu_kernel import _load_module

    module = _load_module()
    rng = torch.Generator().manual_seed(83)
    storage = torch.randint(2, (31, 133 * stride, 1), dtype=dtype, generator=rng)
    before = storage.clone()
    bins = storage[:, ::stride]
    states = bins.amax((1, 2)).long() + 1
    expected = module.compute_pairfree(bins.int().contiguous(), states, 5, 0, -1, libm_log2=False)
    scores, _ = module.apple_binary_scores(bins, 5, "")
    assert torch.equal(scores.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(storage, before)
    bins[0, 0, 0] = 2 if dtype in (torch.uint8, torch.int8) else 256
    with pytest.raises(RuntimeError, match="invalid binary states"):
        module.apple_binary_scores(bins, 5, "")


@pytest.mark.parametrize("length", [1, 31, 32, 33, 63, 64, 65, 96, 97, 128, 129, 1025])
def test_grouped_metal_binary_word_boundaries(length):
    from tenex.kernels.cpu_kernel import _load_module, grouped_binary_scores

    lag = 3
    bins = torch.randint(2, (35, length + lag, 1), dtype=torch.int8,
                         generator=torch.Generator().manual_seed(length))
    bins[0] = 0
    bins[1] = 1
    states = bins.amax((1, 2)).long() + 1
    expected = _load_module().compute_pairfree(bins.int(), states, lag, 0, -1, libm_log2=False)
    actual, _ = grouped_binary_scores(bins, lag, ["cpu", "metal"])
    np.testing.assert_array_equal(actual.view("u4"), expected.numpy().view("u4"))


@pytest.mark.parametrize("n,length,lag", [
    (3, 1, 65), (4, 31, 31), (31, 32, 32), (32, 33, 32),
    (33, 63, 64), (63, 65, 63), (64, 66, 64), (65, 130, 127),
    (97, 513, 33), (293, 513, 31), (295, 513, 512), (297, 513, 514),
    (295, 1024, 3), (295, 1025, 3), (321, 4097, 32),
])
def test_grouped_binary_shared_panels(n, length, lag):
    from tenex.kernels.cpu_kernel import _load_module, grouped_binary_scores

    # Exercise strided input, partial panels and disjoint time windows.
    gen = torch.Generator().manual_seed(1000 * n + lag)
    bins = torch.randint(2, (n, length + lag, 2), dtype=torch.int8, generator=gen)[:, :, :1]
    bins[0] = 0
    bins[-1] = 1
    states = bins.amax((1, 2)).long() + 1
    expected = _load_module().compute_pairfree(
        bins.int().contiguous(), states, lag, 0, -1, libm_log2=False)
    actual, _ = grouped_binary_scores(bins, lag, ["cpu", "metal"])
    np.testing.assert_array_equal(actual.view("u4"), expected.numpy().view("u4"))


@pytest.mark.parametrize("length", [192, 193, 256, 257, 511, 512, 513, 2048])
def test_sparse_source_crossover(length):
    from tenex.kernels.cpu_kernel import _load_module

    lag = 7
    module = _load_module()
    bins = torch.zeros((24, length + lag, 1), dtype=torch.int8)
    limit = ((length + 63) // 64) // 4
    for i in range(24):
        # Include the final source position and vary the future independently.
        count = max(0, limit + i % 5 - 2)
        bins[i, length - count:length] = 1
        bins[i, length + i % lag] = 1
    bins[-1, ::2] = 1
    states = bins.amax((1, 2)).long() + 1
    expected = module.compute_pairfree(bins.int(), states, lag, 0, -1, libm_log2=False)
    actual, _ = module.apple_binary_scores(bins, lag, "")
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("n", [292, 293, 294, 295, 296, 297, 1801])
def test_grouped_target_tiles(n):
    from tenex.kernels.cpu_kernel import _load_module, grouped_binary_scores

    # Include every target remainder and a scan spanning two command buffers.
    bins = torch.randint(2, (n, 523, 1), dtype=torch.int8, generator=torch.Generator().manual_seed(n))
    scores, _ = grouped_binary_scores(bins, 3, ["cpu", "metal"])
    if n < 1000:
        states = bins.amax((1, 2)).long() + 1
        ref = _load_module().compute_pairfree(bins.int(), states, 3, 0, -1, libm_log2=False)
        np.testing.assert_array_equal(scores.view("u4"), ref.numpy().view("u4"))
    else:
        # Check the boundary and final rows without running a full scalar reference.
        boundary = n // 8 + ((1 << 23) // 3 // (4 * n)) * 4
        states = bins.amax((1, 2)).long() + 1
        for t in (boundary - 1, boundary, n - 1):
            start = t * (n - 1)
            ref = _load_module().compute_pairfree(bins.int(), states, 3, start, n - 1, libm_log2=False)
            np.testing.assert_array_equal(scores[start:start+n-1].view("u4"), ref.numpy().view("u4"))


@pytest.mark.parametrize("length", [1023, 1024, 65535, 65536])
def test_grouped_count_storage_width(length):
    from tenex.kernels.cpu_kernel import _load_module, grouped_binary_scores

    bins = torch.randint(2, (13, length + 3, 1), dtype=torch.int8,
                         generator=torch.Generator().manual_seed(length))
    bins[1] = 0
    bins[2] = 1
    bins[3, ::2] = 0
    bins[3, 1::2] = 1
    states = bins.amax((1, 2)).long() + 1
    expected = _load_module().compute_pairfree(bins.int(), states, 3, 0, -1, libm_log2=False)
    actual, _ = grouped_binary_scores(bins, 3, ["cpu", "metal"])
    np.testing.assert_array_equal(actual.view("u4"), expected.numpy().view("u4"))


def test_grouped_sparse_scores_are_local_to_each_target():
    from tenex.kernels.cpu_kernel import _load_module, grouped_binary_scores

    n, length, lag = 307, 1031, 3
    bins = torch.zeros((n, length + lag, 1), dtype=torch.int8)
    # The first sources repeat counts either side of the score cache limit.
    for s in range(24):
        bins[s, :62 + s % 4] = 1
    # Distinct targets share zero overlap with those sources but different
    # marginals. Later sources overlap and must take the general path.
    bins[24:, 128:] = torch.randint(2, bins[24:, 128:].shape, dtype=torch.int8,
                                    generator=torch.Generator().manual_seed(67))
    states = bins.amax((1, 2)).long() + 1
    expected = _load_module().compute_pairfree(bins.int(), states, lag, 0, -1, libm_log2=False)
    actual, _ = grouped_binary_scores(bins, lag, ["cpu", "metal"])
    np.testing.assert_array_equal(actual.view("u4"), expected.numpy().view("u4"))


@pytest.mark.parametrize("history", [1, 3])
@pytest.mark.parametrize("pattern", ["dense", "mixed", "constant", "tiny"])
def test_gaussian_adaptive_moments_match_scalar(history, pattern, monkeypatch):
    from tenex import gaussian_te

    gen = torch.Generator().manual_seed(314)
    x = torch.randn((67, 131), generator=gen, dtype=torch.float64)
    if pattern == "mixed":
        x[::3] = 7.0
        x[17:34] = -0.0
    elif pattern == "constant":
        x.fill_(2.5)
    elif pattern == "tiny":
        x *= 1e-12
    # Seven targets use the scalar loop. Seventeen exercise partial NEON
    # panels, including a full panel of constant targets in the mixed case.
    def run(block):
        monkeypatch.setattr(gaussian_te, "CPU_TARGET_BLOCK", block)
        return tx.GaussianTE(history=history, output_dtype="float64")(x, device="cpu")

    ref = run(7)
    for actual in (run(8), run(17), run(256)):
        for field in ("matrix", "partial_correlation", "p_values"):
            assert torch.equal(getattr(actual, field).view(torch.int64), getattr(ref, field).view(torch.int64))


@pytest.mark.parametrize("block", [8, 17])
def test_gaussian_shards_preserve_sample_order(block):
    from tenex.gaussian_te import _module

    native = _module(False)
    x = torch.randn((193, 1027), dtype=torch.float64, generator=torch.Generator().manual_seed(42))
    x[::11] = 0
    args = (x, x[:0], torch.tensor([0]), torch.arange(len(x)), 1, 1, True, 1, torch.tensor([0]), False)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        ref = native.compute(*args, block)
        torch.set_num_threads(4)
        for _ in range(3):
            actual = native.compute(*args, block)
            for a, b in zip(actual[:3], ref[:3]):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    finally:
        torch.set_num_threads(threads)
