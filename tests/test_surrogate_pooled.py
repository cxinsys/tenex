from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Tests for the pooled empirical null of the surrogate test (``p_method='pooled'``)."""

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference.surrogate_testing import _bin_sparsity
from tenex.inference.surrogate_testing import _pair_strata
from tenex.inference.surrogate_testing import _pooled_p_values

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def _reference_pooled(obs, sur, strata, min_distinct=10):
    """Direct implementation on the full (N, P) array, as in the calibration study."""
    N = sur.shape[0]
    mu = sur.mean(0)
    c = sur - mu
    ss = (c ** 2).sum(0)
    sd = np.sqrt(ss / (N - 1))
    n_distinct = (np.diff(np.sort(sur, axis=0), axis=0) != 0).sum(0) + 1
    ok = (sd > 0) & (n_distinct >= min_distinct)
    z_obs = np.where(ok, (obs - mu) / np.where(ok, sd, 1.0), -np.inf)
    mu_l = mu - c / (N - 1)
    sd_l = np.sqrt(np.clip(ss - c ** 2 * N / (N - 1), 0, None) / (N - 2))
    z_sur = (sur - mu_l) / np.where(sd_l > 0, sd_l, np.inf)
    p = np.ones(len(obs))
    for k in np.unique(strata[ok]):
        m = ok & (strata == k)
        pool = np.sort(z_sur[:, m].ravel())
        ge = len(pool) - np.searchsorted(pool, z_obs[m], side='left')
        p[m] = (1 + ge) / (1 + len(pool))
    return p


def _smooth_series(n, T, width, rng):
    k = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    k /= k.sum()
    return np.stack([np.convolve(rng.normal(0, 1, T + 6 * width), k, mode='valid')[:T]
                     for _ in range(n)]).astype(np.float32)


def test_pooled_matches_reference_with_chunks_and_degenerate_pairs():
    rng = np.random.default_rng(0)
    N, P = 40, 3000
    sur = rng.gamma(2.0, 0.01, size=(N, P)).astype(np.float32)
    sur[:, :50] = 0.02                                   # zero spread
    sur[:, 50:100] = rng.integers(0, 3, (N, 50)) * 0.01  # three distinct values
    obs = (sur.mean(0) + rng.normal(0, 0.02, P)).astype(np.float32)
    strata = rng.integers(0, 5, P)
    ref = _reference_pooled(obs.astype(np.float64), sur.astype(np.float64), strata)
    got = _pooled_p_values(obs, sur, strata, pair_chunk=257)
    np.testing.assert_allclose(got, ref, rtol=0, atol=0)
    assert np.all(got[:100] == 1.0)
    assert got.min() >= 1.0 / (1 + N * P)


def test_pooled_p_values_are_uniform_under_exchangeability():
    # Observed values drawn from the same distribution as the surrogates.
    rng = np.random.default_rng(1)
    N, P = 50, 4000
    scale = rng.uniform(0.5, 2.0, P)
    sur = (rng.gamma(2.0, 1.0, size=(N + 1, P)) * scale).astype(np.float64)
    p = _pooled_p_values(sur[0], sur[1:], np.zeros(P, int))
    for a in (0.01, 0.05, 0.2):
        assert abs(np.mean(p <= a) - a) < 3 * np.sqrt(a * (1 - a) / P) + 0.005


def test_bin_sparsity_and_strata():
    bins = np.array([[0, 0, 0, 1], [0, 1, 2, 3], [2, 2, 2, 2]], dtype=np.int8)
    np.testing.assert_allclose(_bin_sparsity(bins), [0.25, 0.75, 0.0])
    np.testing.assert_allclose(_bin_sparsity(bins[..., None]), [0.25, 0.75, 0.0])
    key = np.linspace(0, 1, 20)
    src = np.repeat(np.arange(20), 20)
    tgt = np.tile(np.arange(20), 20)
    s = _pair_strata(key, src, tgt, 4)
    assert s.min() == 0 and s.max() == 3
    # the stratum depends on the sparser of the two variables only
    assert np.all(s[(src == 0)] == 0)


@cuda
def test_pooled_default_end_to_end_and_null_calibration():
    rng = np.random.default_rng(2)
    n = 30
    X = _smooth_series(n, 1200, 30, rng)               # independent: every edge is false
    names = np.array([f'g{i}' for i in range(n)])
    res = _TransferEntropyEngine(data=X, variable_names=names).compute(
        accelerator='cuda', devices=0)
    st = _NetWeaver(res, fdr=0.05).infer('surrogate_test', n_surrogates=60, seed=3)
    from tenex.inference.surrogate_testing import default_shuffle
    assert st.p_method == 'pooled' and st.shuffle_method == default_shuffle(None, X.shape[1], int(res.bin_max))
    off = ~np.eye(n, dtype=bool)
    assert np.all(st.p_values[~off] == 1.0)
    assert st.p_values[off].min() > 0
    assert len(st.grn.source) <= 3


@cuda
def test_pooled_sources_restrict_tested_pairs_and_strata_key():
    rng = np.random.default_rng(4)
    n = 16
    X = _smooth_series(n, 800, 20, rng)
    names = np.array([f'g{i}' for i in range(n)])
    res = _TransferEntropyEngine(data=X, variable_names=names).compute(
        accelerator='cuda', devices=0)
    src = names[:4]
    st = _NetWeaver(res, sources=src, fdr=0.05).infer(
        'surrogate_test', n_surrogates=30, seed=1)
    assert np.all(st.p_values[4:, :] == 1.0)
    key = (X > np.median(X, axis=1, keepdims=True)).mean(1)
    st2 = _NetWeaver(res, sources=src, fdr=0.05).infer(
        'surrogate_test', n_surrogates=30, seed=1, strata_key=key)
    np.testing.assert_array_equal(st.mean_surrogate_te, st2.mean_surrogate_te)
    with pytest.raises(ValueError, match='strata_key'):
        _NetWeaver(res, fdr=0.05).infer('surrogate_test', n_surrogates=10,
                                           strata_key=np.zeros(3))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two GPUs')
def test_pooled_two_gpus_match_one():
    rng = np.random.default_rng(6)
    n = 12
    X = _smooth_series(n, 600, 20, rng)
    names = np.array([f'g{i}' for i in range(n)])
    res = _TransferEntropyEngine(data=X, variable_names=names).compute(
        accelerator='cuda', devices=0)
    kw = dict(n_surrogates=24, seed=9)
    a = _NetWeaver(res, fdr=0.05).infer('surrogate_test', devices=[0], **kw)
    b = _NetWeaver(res, fdr=0.05).infer('surrogate_test', devices=[0, 1], **kw)
    np.testing.assert_array_equal(a.p_values, b.p_values)
