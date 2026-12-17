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


# Arguments of the fitted tail where the fixed exp of the native routes and the exp of glibc (2.28 and later) differ
# in the last bit, with the fixed exp of each: lead * exp lies between the two bounds of the p-values for the pool of
# the test below, so the p-values of the two differ too.
_TAIL_EXP_ARGUMENTS = (
    ('-0x1.1f419a9c50400p+3', '0x1.08e50cf2dc148p-13'),
    ('-0x1.3ffd9f882d600p+4', '0x1.1b727d8813b7cp-29'),
    ('-0x1.17e26f766ba80p+5', '0x1.70c00e226f99cp-51'),
    ('-0x1.8fe7567915f80p+5', '0x1.d7fe27de9c39ep-73'),
    ('-0x1.17fdbc46bc9c0p+6', '0x1.0297b9bc7009ep-101'),
    ('-0x1.7bf8ccbacfd00p+6', '0x1.eff8e2329cb4ap-138'),
)


def test_the_fitted_tail_takes_the_fixed_exp_of_the_native_routes():
    """The Python routes of the pooled p-values take the exponential of the fitted tail from the fixed exp of the
    native routes (the binding fixed_math of the CPU Gaussian extension), not from the C library: every value is
    min(1 / (1 + n_pool), max(m, lead * exp(-(z - u) / e))) with that exp. Every pool value lies in the first cell, so
    u = 0 and e = 1 / (2 grid), a power of two, and the arguments are exact. The arguments of _TAIL_EXP_ARGUMENTS give
    fitted values between m and 1 / (1 + n_pool), where neither bound hides the exp, and there the exp of glibc gives
    other p-values, which the test checks on glibc hosts."""
    import math
    import platform
    from tenex import gaussian_te
    from tenex.inference.surrogate_testing import _TAIL_CELLS
    from tenex.inference.surrogate_testing import _TAIL_GRID
    from tenex.inference.surrogate_testing import _TAIL_SMALLEST
    from tenex.inference.surrogate_testing import _tail_p_values
    counts = np.zeros(_TAIL_CELLS + 1, dtype=np.int64)
    counts[0] = 2000
    n_pool = 10_000
    scale = 1.0 / (2.0 * _TAIL_GRID)
    lead = 2000.0 / (1.0 + n_pool)
    floor_p = 1.0 / (1.0 + n_pool)
    special = np.array([float.fromhex(a) for a, _ in _TAIL_EXP_ARGUMENTS])
    special_exp = np.array([float.fromhex(e) for _, e in _TAIL_EXP_ARGUMENTS])
    argument = np.concatenate([-np.linspace(0.01, 30.0, 999), special])
    z = -argument * scale
    assert np.array_equal(-(z - 0.0) / scale, argument)
    got = _tail_p_values(z, counts, n_pool)
    fixed = gaussian_te._module(False).fixed_math('exp', torch.from_numpy(argument)).numpy()
    assert np.array_equal(fixed[-len(special):], special_exp)
    want = np.minimum(floor_p, np.maximum(_TAIL_SMALLEST, lead * fixed))
    assert np.array_equal(got, want)
    # the special arguments lie inside both bounds, so the p-values there are lead * exp itself
    assert np.all((lead * special_exp > _TAIL_SMALLEST) & (lead * special_exp < floor_p))
    assert np.array_equal(got[-len(special):], lead * special_exp)
    library, version = platform.libc_ver()
    if library == 'glibc' and tuple(int(v) for v in version.split('.')[:2]) >= (2, 28):
        with_library_exp = np.array([lead * math.exp(float(a)) for a in special])
        assert np.all(with_library_exp != got[-len(special):])
