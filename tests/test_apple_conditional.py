"""Apple host execution of conditional network estimators through the public API."""
import platform
import sys

import numpy as np
import pytest
import torch

import tenex as tx
from tenex.inference.netweaver import NetWeaver
from tenex.transferentropy import TransferEntropyEngine
from .test_point_native import _chain
from .test_multivariate_gaussian_te import _reference, _dense_nd
from .test_multivariate_p_values import _reference as regression

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64",
                                reason="Apple Silicon host extensions")


@pytest.mark.parametrize("density", ["histogram", "gaussian"])
@pytest.mark.parametrize("stream", ["bijection", "shared", "device"])
def test_point_chain(density, stream):
    x, names = _chain()
    opts = dict(n_surrogates=39, rng=stream)
    direct = tx.POINT(density=density, **opts)(x, variable_names=names)
    pipe = tx.infer_network(x, estimator=density, selector="point", selector_kwargs=opts,
                            variable_names=names, device="cpu")
    assert direct.selection_log == pipe.selection_log
    assert direct.plan["devices"] == ["cpu"]
    for src, dst in [(1, 2), (2, 3), (0, 4)]:
        assert src in direct.selected_sources[dst]


def test_point_engine_and_netweaver():
    x, names = _chain(t=1030)
    engine = TransferEntropyEngine(x, names, sources=["g0", "g1"])
    opts = dict(n_surrogates=29, max_steps=1, test="max_statistic", fdr=0.5)
    a = engine.infer_network("point", **opts)
    b = NetWeaver(engine.compute(coarsening=False)).infer("point", **opts)
    assert a.point.steps == b.point.steps
    assert a.point.network == b.point.network


def test_segmented_gaussian_point():
    cells = np.random.default_rng(437).normal(size=(8, 61, 4)).astype("f")
    cells[:, 1:, 2] = (1.8*cells[:, :-1, 0] + cells[:, :-1, 1] + 0.9*cells[:, 1:, 3] + 0.5*cells[:, 1:, 2])
    before, after = (v.reshape(-1, 4).astype(float) for v in (cells[:, :-1], cells[:, 1:]))
    x = np.ascontiguousarray(cells.reshape(-1, 4).T)
    net = tx.POINT(density="gaussian", surrogate="segment", segment_standardize=False, n_surrogates=39,
                   conditions=x[3], segments=np.arange(0, x.shape[1], 61))(
                       x, variable_names=list("abcd"), sources=["a", "b"])
    assert set(net.selected_sources[2]) == {0, 1}
    base = np.column_stack((np.ones(len(before)), before[:, 2], after[:, 3], before[:, 3]))
    def rss(z):
        v = after[:, 2]
        e = v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
        return e @ e
    expected = 0.5*np.log2(rss(base)/rss(np.column_stack((base, before[:, :2]))))
    score, = [s.cmi_bits for s in net.selection_log if s.target == 2 and s.stage == "final"]
    assert score == pytest.approx(expected, abs=1e-10)


def test_conditional_pca():
    rng = np.random.default_rng(789)
    counts = rng.poisson(rng.uniform(1, 18, (7, 49, 35))).astype(np.int32)
    sources = [7, 3, 30, 12]
    rows = rng.choice(343, 137, replace=False)
    r = _reference(counts, sources, 4, 19, 24., 5, rows)
    s = tx.transfer_entropy(counts, method="multivariate_gaussian", sources=sources, tau=4, half_life=24,
                            n_components=5, burn_in=19, pca_sample_indices=rows, deconvolve=True,
                            batch_cells=3, output_dtype="float64")
    np.testing.assert_allclose(s.partial_correlation, r, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(s.matrix, -0.5*np.log2(1-r*r), atol=1e-12)
    np.testing.assert_allclose(s.deconvolved, _dense_nd(r, sources), atol=2e-7)


@pytest.mark.parametrize("cells", [4, 30])
def test_conditional_inference(cells):
    x = np.random.default_rng(33).poisson(4, (cells, 56, 9)).astype(np.int32)
    x[:, 1:, 5] += x[:, :-1, 0]
    src = [0, 3, 4]
    r, p = regression(x, src, cluster=cells >= 20)
    p[np.arange(len(src)), src] = 1
    est = tx.MultivariateGaussianTE(p_values=True, output_dtype="float64", exact_form=True)
    pipe = est | tx.FDR(use_p_values=True, dpi_trim=False)
    result = pipe(x, sources=src, keep_scores=True)
    np.testing.assert_allclose(result.scores.partial_correlation, r, atol=1e-10)
    np.testing.assert_allclose(np.log(result.scores.p_values.numpy()), np.log(p), atol=1e-9)
    assert (0, 5) in map(tuple, result.grn.pairs.tolist())
    assert torch.equal(result.scores.matrix, est(x, sources=src, device="cpu").matrix)


@pytest.mark.parametrize("maxstat", [False, True])
def test_point_histogram_state_labels(maxstat):
    """Widening the alphabet forces sparse counts without changing any partition."""
    from tenex.kernels.cpu_kernel import _load_module

    x = torch.randint(2, (5, 512), generator=torch.Generator().manual_seed(10), dtype=torch.uint8)
    x[2, 1:] = x[0, :-1] ^ x[1, :-1]
    x[3, 1:] = x[0, :-1] | x[1, :-1]

    def evaluate(bins):
        return _load_module().point_host(
            bins, bins[4:], [0, 256], [0, 1], [2, 3], 1, False, False, False,
            2, 42, 39, 0.1, maxstat, True, True, 2, "", ())[0]

    compact = evaluate(x)
    assert compact[1][1]
    assert compact == evaluate(x * 255)


@pytest.mark.parametrize("n,time", [(257, 163), (2048, 521)])
def test_binary_point_accelerated_first_scan(n, time):

    x = np.random.default_rng(93).integers(2, size=(n, time)).astype("f")
    x[1] = x[0]  # tied sources across different rows
    x[2, 3:] = x[0, :-3]
    x[-1] = 0
    est = tx.POINT(binarization="detection", tau=3, n_surrogates=21, max_steps=1)
    baseline = est(x, device="cpu")
    auto = est(x)
    assert "first_scan" not in baseline.plan
    assert auto.selection_log == baseline.selection_log
    assert auto.selected_sources == baseline.selected_sources
    assert auto.target_p_values == baseline.target_p_values
    assert auto.selected_sources[2] == [0]
    scan = auto.plan["first_scan"]
    assert scan["metal_targets"] > 0
    assert sum(scan.values()) == n
    if n == 257:
        pipeline = tx.HistogramTE(binarization="detection", tau=3) | tx.POINT(n_surrogates=21, max_steps=1)
        assert pipeline(x).plan["first_scan"] == scan
        assert "first_scan" not in pipeline(x, device="cpu").plan


@pytest.mark.parametrize("devices", [
    ["cpu", "metal"], ["cpu", "coreml"], ["metal", "coreml"], ["cpu", "metal", "coreml"],
])
def test_explicit_apple_groups(devices):
    if "coreml" in devices and int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    x = np.random.default_rng(119).integers(0, 2, (33, 521)).astype("f")
    x[1] = x[0]
    x[2, 2:] = x[0, :-2]
    hist = tx.HistogramTE(binarization="detection", tau=2)
    ref = tx.HistogramTE(binarization="detection", tau=2, backend="torch")(x, device="cpu")
    actual = hist(x, device=devices)
    assert torch.equal(actual.matrix, ref.matrix)
    pipe = hist | tx.FDR()
    assert pipe.explain(device=devices)["device"] == devices
    result = pipe(x, device=devices[::-1], keep_scores=True)
    assert result.scores.backend_reason == actual.backend_reason
    assert torch.equal(result.scores.matrix, ref.matrix)
    point = tx.POINT(n_surrogates=21, max_steps=2)
    expected = (hist | point)(x, device="cpu")
    grouped = (hist | point)(x, device=devices)
    assert grouped.selection_log == expected.selection_log
    assert grouped.target_p_values == expected.target_p_values
    assert grouped.selected_sources == expected.selected_sources
    scan = grouped.plan["first_scan"]
    assert sum(scan.values()) == len(x)
    for name in ("cpu", "metal", "coreml"):
        rows = scan.get(name + "_targets", 0)
        assert (rows > 0) == (name in devices)
        assert f"{name}={rows}" in actual.backend_reason


def test_apple_groups_reject_unsupported_requests():
    x = np.random.default_rng(4).normal(size=(12, 80)).astype("f")
    for invalid in [["cpu", "cpu"], ["metal", "cuda:0"], ["coreml", 0], ["metal", "other"]]:
        with pytest.raises(ValueError, match="distinct names"):
            tx.HistogramTE()(x, device=invalid)
    devices = ["cpu", "metal"]
    for estimator in (tx.POINT(density="gaussian"), tx.HistogramTE(), tx.POINT()):
        with pytest.raises(ValueError, match="Apple"):
            estimator(x, device=devices)
    with pytest.raises(ValueError, match="all sources"):
        tx.HistogramTE(binarization="detection")(x, sources=["v1"], device=devices)
    with pytest.raises(ValueError, match="one target"):
        tx.POINT(binarization="detection")(x[:2], device=["cpu", "metal", "coreml"])


@pytest.mark.parametrize("devices", [
    ["cpu", "metal"], ["cpu", "coreml"], ["metal", "coreml"], ["cpu", "metal", "coreml"],
])
@pytest.mark.parametrize("multi", [False, True])
def test_gaussian_group_scores_and_fdr(devices, multi):
    if "coreml" in devices and int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    rng = np.random.default_rng(129)
    if multi:
        x = rng.poisson(3, (5, 68, 14)).astype("i")
        x[:, :, 0] = 0
        x[:, 2:, 9] += x[:, :-2, 1]
        est = tx.MultivariateGaussianTE(tau=2, n_components=2, half_life=7, batch_cells=2,
                                         p_values=True, output_dtype="float64")
        opts = dict(sources=[1, 4, 6])
    else:
        x = rng.normal(size=(13, 620)).astype("f")
        x[0] = 0
        x[2, 3:] += x[1, :-3]
        est = tx.GaussianTE(tau=3, history=2, conditions=x[10], segments=[0, 300], output_dtype="float64")
        opts = {}
    pipe = est | tx.FDR(use_p_values=True, dpi_trim=False)
    assert pipe.explain(device=devices)["device"] == devices
    cpu = pipe(x, device="cpu", keep_scores=True, **opts)
    actual = pipe(x, device=devices[::-1], keep_scores=True, **opts)
    prefix = "MTL" if "metal" in devices else "TNX"
    family = "mGTE" if multi else "GTE"
    assert actual.scores.kernel == f"{prefix}-{family}-" + "+".join(devices)
    for key in ("matrix", "partial_correlation", "p_values"):
        torch.testing.assert_close(getattr(actual.scores, key), getattr(cpu.scores, key),
                                   rtol=0, atol=0, equal_nan=True)
    assert torch.equal(actual.grn.pairs, cpu.grn.pairs)


def test_multivariate_gaussian_batched_device_groups():
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    x = np.random.default_rng(404).poisson(5, (12, 55, 17)).astype("i")
    x[::2, :, 0] = 0
    opts = dict(method="multivariate_gaussian", sources=[0, 2], p_values=True,
                output_dtype="float64", batch_cells=12)
    cpu = tx.transfer_entropy(x, device="cpu", **opts)
    result = tx.transfer_entropy(x, device=["cpu", "metal", "coreml"], **opts)
    for key in ("matrix", "partial_correlation", "p_values"):
        torch.testing.assert_close(getattr(cpu, key), getattr(result, key), atol=0, rtol=0)


@pytest.mark.parametrize("group", [["metal", "coreml"], ["cpu", "metal", "coreml"]])
def test_gaussian_sparse_support_pipeline(group):
    """Nonzero overlap occurs only in the last chunk for some pairs."""
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    from pathlib import Path
    from tenex import gaussian_te as gt
    native = gt._module(False)
    # 515 sources and a short final panel. Balanced signs keep exact zeros
    # after centering. The last sample is excluded from the current lag.
    x = torch.zeros((515, 1031), dtype=torch.float64)
    for r in range(len(x)):
        j = 512 + 2*(r % 16)
        x[r, j:j+2] = torch.tensor([1., -1.])
    x[::29] = 0
    args = (x, x[:0], torch.tensor([0]), torch.arange(len(x)), 1, 1, True,
            1, torch.tensor([0]), False, 253)
    expected = native.compute(*args)
    actual = native.compute(*args, cross_moments=(str(Path(tx.__file__).parent), group))
    for a, b in zip(expected[:3], actual[:3]):
        assert torch.equal(a.view(torch.int64), b.view(torch.int64))


@pytest.mark.parametrize("group", [["cpu", "metal"], ["cpu", "coreml"], ["metal", "coreml"]])
def test_gaussian_group_rectangular_tail(group):
    if "coreml" in group and int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    x = np.random.default_rng(592).normal(size=(43, 1037))
    x[::3] = 0
    est = tx.GaussianTE(history=3, output_dtype="float64")
    args = dict(variable_names=np.arange(43), sources=[0, 1, 4, 8, 9, 10, 12])
    ref = est(x, device="cpu", **args)
    got = est(x, device=group, **args)
    for field in ("matrix", "partial_correlation", "p_values"):
        assert torch.equal(getattr(ref, field).view(torch.int64), getattr(got, field).view(torch.int64))


@pytest.mark.parametrize("sparse", [False, True])
def test_gaussian_dynamic_group_shards(sparse):
    """Exercise shared row claims and the bounded Core ML to Metal queue."""
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    from pathlib import Path
    from tenex import gaussian_te as gt

    native = gt._module(False)
    x = torch.zeros((659, 1031), dtype=torch.float64)
    if sparse:
        # Zero-sum pairs keep disjoint support after standardization.
        # Leave some entire panels empty and other panels partly active.
        for r in range(130, len(x)):
            j = 513 + 2 * (r % 32)
            x[r, j:j+2] = torch.tensor([1., -1.])
    else:
        x.normal_(generator=torch.Generator().manual_seed(827))
    args = (x, x[:0], torch.tensor([0]), torch.arange(len(x)), 1, 1, True,
            1, torch.tensor([0]), False, 509)
    expected = native.compute(*args)
    group = (str(Path(tx.__file__).parent), ["cpu", "metal", "coreml"])
    for _ in range(2):
        actual = native.compute(*args, cross_moments=group)
        for a, b in zip(expected[:3], actual[:3]):
            assert torch.equal(a.view(torch.int64), b.view(torch.int64))


def test_multivariate_gaussian_dynamic_cell_shards():
    if int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("Core ML tile model requires macOS 15")
    # 36 cells with a 16 by 64 product each, including a partial model batch.
    x = np.random.default_rng(404).poisson(5, (36, 1026, 24)).astype("i")
    opts = dict(method="multivariate_gaussian", sources=list(range(16)), p_values=True,
                output_dtype="float64", batch_cells=36, tau=1)
    expected = tx.transfer_entropy(x, device="cpu", **opts)
    for group in (["cpu", "metal"], ["cpu", "coreml"], ["metal", "coreml"], ["cpu", "metal", "coreml"]):
        actual = tx.transfer_entropy(x, device=group, **opts)
        for field in ("matrix", "partial_correlation", "p_values"):
            a = getattr(actual, field).contiguous().view(torch.uint8)
            b = getattr(expected, field).contiguous().view(torch.uint8)
            assert torch.equal(a, b)
