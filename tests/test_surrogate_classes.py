"""The pair-free class execution of the torch backend (te_pairfree_classes_launch) gives the TE values of the
single-launch pair-free Full-SMEM and Adaptive-SMEM kernels bit for bit, and the surrogate test is unchanged."""
import os

import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _bins(n, T, K, b_max, seed, dominant=0.85):
    rng = np.random.default_rng(seed)
    n_per_var = rng.integers(2, b_max + 1, size=n).astype(np.int32)
    n_per_var[0] = b_max
    bins = np.empty((n, T, K), dtype=np.int8)
    for g in range(n):
        b = n_per_var[g]
        x = rng.integers(0, b, size=(T, K))
        x[rng.random((T, K)) < dominant] = rng.integers(0, b)        # a dominant bin, as sparse expression gives
        x[0, 0] = b - 1                                               # every bin present at least once
        x[1 % T, 0] = 0
        bins[g] = x
    return bins, n_per_var


def _next_pow2(x):
    return 1 << max(0, (x - 1).bit_length())


@cuda
@pytest.mark.parametrize("n,T,K,tau,b_max", [(40, 300, 1, 1, 9), (37, 2100, 1, 3, 14), (25, 900, 3, 2, 7),
                                             (30, 5000, 1, 1, 21)])
@pytest.mark.parametrize("bound", [None, "0", "0.001"])
def test_classes_equal_single_launch(n, T, K, tau, b_max, bound, hooks):
    from tenex.kernels.full_smem import _load_module as load_full
    from tenex.kernels.adaptive_smem import _load_module as load_adaptive
    full, adaptive = load_full(), load_adaptive()
    if bound is not None:
        hooks(histogram_list_bound_mb=bound)
    bins, npv = _bins(n, T, K, b_max, seed=n + T)
    dev = torch.device("cuda:0")
    b = torch.as_tensor(bins, device=dev)
    nv = torch.as_tensor(npv, device=dev)
    nv_host = torch.as_tensor(npv)
    N = (T - tau) * K
    B = int(npv.max())
    pairs = n * (n - 1)
    bs_full = max(128, min(1024, _next_pow2(max(N, 2 * B * B))))
    shared_full = (B ** 3 + 2 * B * B + B + bs_full // 32) * 4
    ref = full.te_smem_launch_pairfree(b, T, K, tau, B, B * B, B ** 3, bs_full, n, 0, pairs)
    new = adaptive.te_pairfree_classes_launch(b, nv, nv_host, T, K, tau, bs_full, True, B, shared_full)
    assert new.numel() == pairs
    assert torch.equal(ref.view(torch.int32), new.view(torch.int32))
    bs_ada = max(128, min(1024, _next_pow2(max(N, 1))))
    shared_ada = (B ** 3 + 2 * B * B + B) * 4 + (bs_ada // 32) * 4
    ref = adaptive.te_adaptive_smem_launch_pairfree(b, nv, T, K, tau, bs_ada, shared_ada, n, 0, pairs)
    new = adaptive.te_pairfree_classes_launch(b, nv, nv_host, T, K, tau, bs_ada, False, B, shared_ada)
    assert new.numel() == pairs
    assert torch.equal(ref.view(torch.int32), new.view(torch.int32))


@cuda
def test_classes_not_applicable_returns_empty():
    from tenex import _hooks
    from tenex.kernels.adaptive_smem import _load_module as load_adaptive
    adaptive = load_adaptive()
    bins, npv = _bins(8, 200, 1, 5, seed=1)
    dev = torch.device("cuda:0")
    b, nv, nv_host = torch.as_tensor(bins, device=dev), torch.as_tensor(npv, device=dev), torch.as_tensor(npv)
    with _hooks.override(histogram_te="established"):
        assert adaptive.te_pairfree_classes_launch(b, nv, nv_host, 200, 1, 1, 256, True, 5, 1 << 16).numel() == 0
    # bins above the given global bin count: not applicable, the caller runs the single launch
    assert adaptive.te_pairfree_classes_launch(b, nv, nv_host, 200, 1, 1, 256, True, 4, 1 << 16).numel() == 0
    # a block size the single launch never uses
    assert adaptive.te_pairfree_classes_launch(b, nv, nv_host, 200, 1, 1, 192, True, 5, 1 << 16).numel() == 0


@cuda
@pytest.mark.parametrize("case", [dict(p_method="pooled", shuffle_method="mirror"),
                                  dict(p_method="mc", shuffle_method="random")])
def test_surrogate_test_unchanged(case, hooks):
    from tenex.inference import NetWeaver
    from tenex.transferentropy import TransferEntropyEngine
    rng = np.random.default_rng(3)
    x = rng.gamma(0.3, 1.0, size=(30, 1600)).astype(np.float32)
    x[rng.random(x.shape) < 0.8] = 0.0
    names = np.array([f"g{i}" for i in range(30)])
    res = TransferEntropyEngine(data=x, variable_names=names).compute(
        accelerator="cuda", devices=[0], backend="torch")
    nw = NetWeaver(res, fdr=0.05)
    out = nw.infer("surrogate_test", devices=torch.device("cuda:0"), n_surrogates=8, **case)
    hooks(histogram_te="established")
    ref = nw.infer("surrogate_test", devices=torch.device("cuda:0"), n_surrogates=8, **case)
    for name in ("p_values", "effective_te"):
        a, b = np.asarray(getattr(out, name)), np.asarray(getattr(ref, name))
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8))
    assert np.array_equal(np.asarray(out.grn.pairs), np.asarray(ref.grn.pairs))
    assert np.array_equal(np.asarray(out.grn.edge_scores).view(np.uint8), np.asarray(ref.grn.edge_scores).view(np.uint8))
