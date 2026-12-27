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
