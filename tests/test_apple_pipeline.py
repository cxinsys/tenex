"""Portable dispatch tests plus hardware verification of the Apple plans."""
import importlib.util
import sys

import numpy as np
import pytest
import torch

import tenex as tx
from tenex.apple import _check
from tenex.kernels import get_kernel, select_kernel
from tenex.kernels.backends import backends

metal = pytest.mark.skipif(not backends.get("metal").is_available(), reason="requires Apple Silicon Metal")


def sample():
    return np.random.default_rng(51).normal(size=(31, 187)).astype(np.float32)


def test_coreml_is_explicit_only():
    core = get_kernel("CoreML-Binary")
    assert not core.auto_selectable
    assert not core.supports_components(2)
    assert not core.supports(2, True, 0, 0, None, False)
    assert not core.supports(2, False, 0, 0, None, True)
    assert not core.supports(3, False, 0, 0, None, False)
    assert select_kernel(2, False, 0, 0, None, False).name == "CPU-Kernel"


@pytest.mark.parametrize("n,t,lag", [(5, 4, 1), (17, 514, 1), (21, 1029, 3)])
def test_coreml_counts_and_pair_order(monkeypatch, n, t, lag):
    from tenex.kernels import coreml_binary as core

    class Product:
        def predict(self, inputs):
            x, y = (inputs[key].astype(np.float32) for key in ("x", "y"))
            return {"counts": (x @ y.transpose(0, 2, 1)).astype(np.float16)}

    monkeypatch.setattr(core, "_TILE", 7)
    monkeypatch.setattr(core, "_model", Product)
    x = torch.randint(2, (n, t, 1), dtype=torch.int8, generator=torch.Generator().manual_seed(123))
    x[0] = 0
    args = (x, n, 2, x.amax((1, 2)).long()+1, lag, "cpu")
    expected = get_kernel("CPU-Kernel").compute_pairfree(*args)
    kernel = get_kernel("CoreML-Binary")
    np.testing.assert_array_equal(kernel.compute_pairfree(*args), expected)
    np.testing.assert_array_equal(kernel.compute_pairfree(*args, 3, len(expected)-6), expected[3:-3])
    with pytest.raises(ValueError, match="pair range"):
        kernel.compute_pairfree(*args, -1, 1)


def test_apple_rejects_incompatible_plans_before_timing():
    pipe = tx.HistogramTE() | tx.FDR()
    with pytest.raises(ValueError, match="positive"):
        pipe.tune_apple(sample(), repeats=0)
    with pytest.raises(ValueError, match="binarization"):
        pipe.tune_apple(sample(), coreml=True)
    with pytest.raises(ValueError, match="all sources"):
        (tx.HistogramTE(binarization="detection") | tx.FDR()).tune_apple(sample(), sources=[1], coreml=True)
    with pytest.raises(ValueError, match="unpinned"):
        (tx.HistogramTE(kernel="CPU-Kernel") | tx.FDR()).tune_apple(sample())
    with pytest.raises(ValueError, match="FDR"):
        (tx.HistogramTE() | tx.SurrogateTest()).tune_apple(sample())
    with pytest.raises(RuntimeError, match="scores"):
        _check(torch.tensor([0.]), torch.tensor([-0.]), "scores", True)
    with pytest.raises(RuntimeError, match="edges"):
        _check(torch.tensor([[3, 1]]), torch.tensor([[1, 3]]), "edges", True)


def test_no_implicit_cpu_retry(monkeypatch):
    monkeypatch.setattr(backends.get("metal"), "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal requires"):
        (tx.HistogramTE() | tx.FDR()).tune_apple(sample())


@metal
@pytest.mark.parametrize("est,fast", [(tx.HistogramTE(), False), (tx.HistogramTE(), True),
                                      (tx.GaussianTE(), False)])
def test_apple_plan_reuse(est, fast):
    x = sample()
    pipe = est | tx.FDR(top_k=17)
    plan = pipe.tune_apple(x, exact=not fast, repeats=2)
    info = plan.explain()
    assert set(info["seconds"]) == {"metal", "cpu"}
    assert all(len(times) == 2 for times in info["seconds"].values())
    assert plan.route == min(info["median_seconds"], key=info["median_seconds"].get)
    assert torch.equal(plan(x).grn.pairs, pipe(x, device="cpu").grn.pairs)
    assert pipe.estimator is est
    with pytest.raises(ValueError, match="tune_apple"):
        plan(x[:, :-1])


@metal
def test_apple_filtered_scores_and_clr():
    x = sample()
    est = tx.HistogramTE()
    pipe = tx.Pipeline([est])
    plan = pipe.tune_apple(x, sources=["v0", "v3"], repeats=1)
    expected = est(x, sources=["v0", "v3"], device="cpu")
    assert torch.equal(plan(x, sources=["v0", "v3"]).matrix, expected.matrix)
    with pytest.raises(ValueError, match="source count"):
        plan(x)
    clr = est | tx.CLR() | tx.FDR(top_k=10)
    assert len(clr.tune_apple(x, repeats=1)(x)) == 10


@metal
@pytest.mark.skipif(importlib.util.find_spec("coremltools") is None, reason="optional Core ML package")
def test_apple_coreml_binary():
    x = sample()
    pipe = tx.HistogramTE(binarization="detection") | tx.FDR(top_k=12)
    plan = pipe.tune_apple(x, coreml=True, repeats=1)
    assert "coreml" in plan.explain()["seconds"]
    assert len(plan(x)) == 12


def test_te_only_excludes_native_pseudotime():
    from tenex._ext import TE_ONLY
    if not TE_ONLY:
        pytest.skip("requires the separate TE-only wheel")
    from tenex.pseudotime._ext import _load
    assert importlib.util.find_spec("tenex._ext.pseudotime_cpu") is None
    with pytest.raises(RuntimeError, match="TE-only"):
        _load("cpu")
    tx.HistogramTE()(sample(), device="cpu")
    assert "tenex._ext.pseudotime_cpu" not in sys.modules
