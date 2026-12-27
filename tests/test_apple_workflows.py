"""Apple Silicon staged trajectory and Gaussian surrogate integration."""
import platform
import sys

import numpy as np
import pytest
import torch

import tenex as tx
from tenex.pseudotime import PseudotimeResult
from tenex.transferentropy import TransferEntropyEngine
from .test_gaussian_surrogate import reference_surrogate_te

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64",
                                reason="Apple Silicon native extensions")


@pytest.mark.parametrize("device", ["auto", "cpu", "metal", ["cpu", "metal"]])
@pytest.mark.parametrize("surrogate", [False, True])
def test_lineage(device, surrogate):
    x = np.random.default_rng(53).integers(0, 2, (9, 140)).astype("f")
    t = torch.arange(140).flip(0).float() // 3
    weights = torch.stack(((t > 3).float(), (t < 24).float()), 1)
    pt = PseudotimeResult("custom", torch.stack((t, t), 1), weights, ("a", "b"))
    idx = np.flatnonzero(weights[:, 0].numpy())
    order = idx[np.argsort(t.numpy()[idx], kind="stable")]
    est = tx.HistogramTE(binarization="detection", backend="torch")
    sel = tx.SurrogateTest(n_surrogates=11) if surrogate else tx.FDR()
    pipe = est | sel
    ref = pipe(x[:, order], device="cpu", keep_scores=True, keep_statistics=True)
    out = pipe(x, trajectory=pt, lineage="a", keep_scores=True, keep_statistics=True, device=device)
    assert pipe.explain(trajectory=True, device=device)["mode"] == "staged_trajectory"
    np.testing.assert_array_equal(out.cell_order.numpy(), order)
    assert out.lineage == "a"
    torch.testing.assert_close(out.observed_te, ref.scores.matrix, rtol=1e-5, atol=1e-6)
    assert torch.equal(out.grn.pairs, ref.grn.pairs)
    if surrogate:
        torch.testing.assert_close(out.p_values, ref.p_values, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", ["mirror", "circular"])
def test_gaussian_surrogate_reference(method):
    x = np.random.default_rng(33).normal(size=(6, 105)).astype("f")
    starts = np.array([0, 30, 70])
    src = np.array([1, 3])
    cond = x[5:].astype(float)
    null = reference_surrogate_te(x, src, 42, 7, starts, method, conditions=cond).astype("f")
    net = TransferEntropyEngine(x, list("abcdef"), sources=["b", "d"]).infer_network(
        "surrogate_test", density="gaussian", outputs=("edges", "statistics"),
        segments=starts, conditions=cond, p_method="mc", n_surrogates=7, shuffle_method=method)
    valid = src[:, None] != np.arange(len(x))
    np.testing.assert_allclose(net.mean_surrogate_te[src][valid], null.astype(float).mean(2)[valid], atol=1e-7)
    np.testing.assert_allclose(net.std_surrogate_te[src][valid], null.astype(float).std(2, ddof=1)[valid], atol=1e-7)
    np.testing.assert_array_equal(net.p_values[src][valid], ((1+(null >= net.observed_te[src,:,None]).sum(2))/8)[valid])


@pytest.mark.parametrize("method", ["pooled", "mc", "scaled_chi2"])
def test_accelerated_gaussian_surrogate(method):
    x = np.random.default_rng(9).normal(size=(9, 121)).astype("f")
    x[3, 1:] += x[1, :-1]
    pipe = tx.GaussianTE() | tx.SurrogateTest(n_surrogates=25, p_method=method, dpi_trim=True)
    cpu = pipe(x, keep_statistics=True, device="cpu")
    for group in ("metal", ["cpu", "metal"], ["cpu", "metal", "coreml"]):
        if "coreml" in group and int(platform.mac_ver()[0].split(".")[0]) < 15:
            continue
        out = pipe(x, device=group, keep_statistics=True)
        assert torch.equal(out.grn.pairs, cpu.grn.pairs)
        for key in ("observed_te", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
            torch.testing.assert_close(getattr(cpu, key), getattr(out, key), rtol=0, atol=0)


@pytest.mark.parametrize("dof", [1, 4])
def test_native_gaussian_tail(dof):
    from scipy.special import fdtrc
    from tenex import gaussian_te

    rng = np.random.default_rng(41)
    draws = rng.exponential(0.03, (101, 3, 5)).astype("f")
    obs = rng.exponential(0.08, (3, 5)).astype("f")
    stats = gaussian_te._module(False).gaussian_null_stats(
        torch.from_numpy(obs), torch.from_numpy(draws), dof)
    null = -np.expm1(-2 * np.log(2) * draws.astype(float))
    ratio = -np.expm1(-2 * np.log(2) * obs.astype(float)) / null.mean(0)
    df = np.clip(2 * null.mean(0)**2 / null.var(0, ddof=1), 1, dof)
    np.testing.assert_allclose(stats[4].numpy(), fdtrc(df, df * len(draws), ratio), rtol=1e-6)


def test_gaussian_target_and_conditions_shift_together():
    from .test_gaussian_surrogate import reference_block_shift

    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 124)).astype("f")
    cond = rng.normal(size=(2, 124))
    src = np.array([1, 3])
    starts = np.array([0, 55])
    ref = reference_block_shift(x, src, 42, 5, starts, cond, source_lags=[0, 1])
    net = TransferEntropyEngine(x, list("abcde"), sources=["b", "d"]).infer_network(
        "surrogate_test", density="gaussian", outputs=("edges", "statistics"),
        segments=starts, conditions=cond, p_method="mc", shift_targets=True,
        source_lags=[0, 1], n_surrogates=5, shuffle_method="mirror")
    valid = src[:, None] != np.arange(len(x))
    np.testing.assert_allclose(net.mean_surrogate_te[src][valid], ref.mean(2)[valid], atol=1e-7)
