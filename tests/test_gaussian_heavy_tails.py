from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Gaussian TE: the p-value of a pair of two heavy-tailed variables.

The Gaussian-theory law of the partial correlation of a pair without coupling holds in the far tail while the index
tail_factor(source) x tail_factor(target) / samples is small. Above gaussian_te.heavy_tail_bound (the tail of a
Poisson reference at the threshold of one edge among the tested pairs) the analytic p-value of compute() is 1 and the
'scaled_chi2' p-value of the surrogate test is the Monte Carlo p-value of the pair. 'parametric' (deprecated) returns
the p-values of 'mc'. A pair at or below the bound keeps the bits of its p-value, and no other value of a result
changes."""
import pickle

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import gaussian_te
from tenex.inference import gaussian_surrogate

CUDA = torch.cuda.is_available()
GPU = pytest.mark.skipif(not CUDA, reason='needs a CUDA device')
ROUTES = ['cpu'] + (['dense', 'dense_sample_major', 'sparse'] if CUDA else [])
SEGMENTS = np.array([0, 300, 700])
N_TIME = 1000
LAYOUTS = {'one_segment': dict(), 'segments': dict(segments=SEGMENTS),
           'segments_not_standardized': dict(segments=SEGMENTS, segment_standardize=False)}
pytestmark = pytest.mark.filterwarnings('ignore:n_surrogates=[0-9]+ is few for:UserWarning')


def names_of(n):
    return np.array([f'g{i}' for i in range(n)])


def sparse_values(n=40, seed=3):
    """log1p of independent Poisson counts with about 20 nonzero values among 1,000, and one row of zeros."""
    rng = np.random.default_rng(seed)
    x = np.log1p(rng.poisson(0.02, size=(n, N_TIME)).astype(np.float64)).astype(np.float32)
    x[7] = 0.0
    return x


def dense_values(n=40, seed=4):
    return np.random.default_rng(seed).normal(size=(n, N_TIME)).astype(np.float32)


def mixed_values():
    """40 sparse variables (one without variation), 20 dense ones and one constant away from zero."""
    x = np.concatenate([sparse_values(), dense_values(20)])
    x[8] = 0.3
    return x


def host_kurtosis(x, starts, standardize):
    """The definition in numpy: the fourth moment over the squared second moment of the float64 values centered and
    scaled within each segment (standardize), or centered over the whole series. 0 for a row without variation."""
    x = np.asarray(x, dtype=np.float64)
    z = np.zeros_like(x)
    bounds = (list(starts) if standardize else [0]) + [x.shape[1]]
    for a, b in zip(bounds[:-1], bounds[1:]):
        mean = x[:, a:b].mean(1, keepdims=True)
        dev = x[:, a:b] - mean
        var = (dev * dev).mean(1, keepdims=True)
        varies = (x[:, a:b].max(1, keepdims=True) > x[:, a:b].min(1, keepdims=True)) & (var > 0)
        z[:, a:b] = np.where(varies, dev / np.sqrt(np.where(varies, var, 1.0)) if standardize else dev, 0.0)
    second, fourth = (z ** 2).sum(1), (z ** 4).sum(1)
    return np.where(second > 0, x.shape[1] * fourth / np.where(second > 0, second * second, 1.0), 0.0)


def kurtosis_of(x, kw):
    """The tail factor of every variable as the estimator reads it (the index of a pair is a product of factors)."""
    return gaussian_te.tail_factor(x, kw.get('segments', np.array([0])), kw.get('segment_standardize', True))


def analytic_bound(factor, sources, n_samples):
    return gaussian_te.heavy_tail_bound(factor, sources, n_samples, gaussian_te.HEAVY_TAIL_FDR)


def host_moments(x, starts, standardize):
    """Kurtosis and skewness in numpy: the moments of the float64 values centered and scaled within each segment
    (standardize), or centered over the whole series. 0 for a row without variation."""
    x = np.asarray(x, dtype=np.float64)
    z = np.zeros_like(x)
    bounds = (list(starts) if standardize else [0]) + [x.shape[1]]
    for a, b in zip(bounds[:-1], bounds[1:]):
        dev = x[:, a:b] - x[:, a:b].mean(1, keepdims=True)
        var = (dev * dev).mean(1, keepdims=True)
        varies = (x[:, a:b].max(1, keepdims=True) > x[:, a:b].min(1, keepdims=True)) & (var > 0)
        z[:, a:b] = np.where(varies, dev / np.sqrt(np.where(varies, var, 1.0)) if standardize else dev, 0.0)
    m2, m3, m4 = (z ** 2).mean(1), (z ** 3).mean(1), (z ** 4).mean(1)
    ok = m2 > 0
    return (np.where(ok, m4 / np.where(ok, m2 * m2, 1.0), 0.0), np.where(ok, m3 / np.where(ok, m2 ** 1.5, 1.0), 0.0))


def poisson_excess(index, p_star):
    """Two-sided tail of the standardized Poisson sum of mean 1 / index at the normal quantile of p_star, less p_star."""
    from scipy.special import ndtri, pdtr, pdtrc
    z = -ndtri(p_star / 2)
    lam = 1.0 / np.asarray(index, dtype=np.float64)
    up = pdtrc(np.ceil(lam + z * np.sqrt(lam)) - 1, lam)
    low = np.floor(lam - z * np.sqrt(lam))
    return np.maximum(up + np.where(low >= 0, pdtr(np.maximum(low, 0), lam), 0.0) - p_star, 0.0)


def pairs_above(kurtosis, sources, n_samples, bound):
    """The mask (sources x variables) of the pairs above the bound."""
    k = np.asarray(kurtosis, dtype=np.float64)
    above = k[sources][:, None] * k[None, :] > bound * n_samples
    above[np.arange(len(sources)), sources] = False
    return above


def route_te(route, x, sources=None, **kw):
    """gaussian_te.compute on one route of the estimator."""
    src = np.arange(x.shape[0]) if sources is None else sources
    if route == 'cpu':
        return gaussian_te.compute(x, src, [], **kw)
    if route == 'dense':
        return gaussian_te.compute(x, src, [0], sparse=False, **kw)
    if route == 'dense_sample_major':
        return gaussian_te.compute(np.ascontiguousarray(x.T), src, [0], sparse=False, sample_major=True, **kw)
    return gaussian_te.compute(x, src, [0], sparse=True, **kw)


def run_test(x, sources=None, n_surrogates=20, **kw):
    engine = _TransferEntropyEngine(data=x, variable_names=names_of(len(x)), devices=[0],
                                       sources=None if sources is None else names_of(len(x))[sources])
    return engine.infer_network('surrogate_test', density='gaussian', outputs=('edges', 'statistics'),
                                n_surrogates=n_surrogates, **kw)


def benjamini_hochberg_count(p, fdr):
    """The number of rejections of the Benjamini-Hochberg procedure."""
    p = np.sort(np.asarray(p, dtype=np.float64))
    passed = np.flatnonzero(p <= fdr * np.arange(1, len(p) + 1) / len(p))
    return 0 if len(passed) == 0 else int(passed[-1]) + 1


@pytest.mark.parametrize('layout', list(LAYOUTS))
def test_series_kurtosis_is_the_definition_with_the_same_bits_on_every_copy(layout):
    kw = LAYOUTS[layout]
    x = mixed_values()
    x[9, 300:700] = 0.7                                      # constant within the second segment only
    starts, standardize = kw.get('segments', np.array([0])), kw.get('segment_standardize', True)
    expected = host_kurtosis(x, starts, standardize)
    threads = torch.get_num_threads()
    results = []
    try:
        for count in (1, 3, threads):
            torch.set_num_threads(count)
            for dtype in (np.float32, np.float64):
                copy = x.astype(dtype)
                results.append(gaussian_te.series_kurtosis(copy, starts, standardize))
                results.append(gaussian_te.series_kurtosis(np.ascontiguousarray(copy.T), starts, standardize, True))
    finally:
        torch.set_num_threads(threads)
    assert results[0].dtype == np.float64 and results[0].shape == (len(x),)
    for other in results[1:]:
        assert np.array_equal(other, results[0])
    np.testing.assert_allclose(results[0], expected, rtol=1e-11, atol=0)
    assert results[0][7] == 0 and results[0][8] == 0 and np.all(results[0][np.arange(len(x)) > 8] >= 1)
    assert results[0][:7].min() > 20 and results[0][40:].max() < 4      # sparse rows and Gaussian rows


def test_series_kurtosis_does_not_depend_on_the_unit_of_the_values():
    x = mixed_values().astype(np.float64)
    starts = np.array([0])
    reference = gaussian_te.series_kurtosis(x, starts, True)
    for scale in (2.0 ** 300, 2.0 ** -300):                  # exact scalings: the same bits
        assert np.array_equal(gaussian_te.series_kurtosis(x * scale, starts, True), reference)
    for scale in (1.0e150, 1.0e-150, 3.0):
        np.testing.assert_allclose(gaussian_te.series_kurtosis(x * scale, starts, True), reference, rtol=1e-11)
        np.testing.assert_allclose(gaussian_te.series_kurtosis(x * scale, starts, False), reference, rtol=1e-11)


def test_heavy_tail_blocks_hold_the_pairs_above_the_bound(monkeypatch):
    rng = np.random.default_rng(0)
    kurtosis = np.exp(rng.uniform(np.log(1.5), np.log(400.0), size=300))
    kurtosis[[4, 9, 250]] = 0.0                              # variables without variation
    for sources in (np.arange(300), np.array([299, 0, 4, 17, 120])):
        for n_samples in (200, 2000, 20000):
            for bound in (0.2, 0.0):
                expected = pairs_above(kurtosis, sources, n_samples, bound)
                assert expected.any() and not expected[:, [4, 9, 250]].any()
                for block_pairs in (1 << 24, 700):           # one block, and blocks of two source rows
                    monkeypatch.setattr(gaussian_te, 'HEAVY_TAIL_BLOCK_PAIRS', block_pairs)
                    found = np.zeros_like(expected)
                    for a, b, above in gaussian_te.heavy_tail_blocks(kurtosis, sources, n_samples, bound):
                        assert above.shape == (b - a, 300) and above.any() and not found[a:b].any()
                        found[a:b] = above
                    assert np.array_equal(found, expected)
    # at a bound of 0 every pair of two variables with variation is above
    assert pairs_above(kurtosis, np.arange(300), 2000, 0.0).sum() == 297 * 296
    # exactly at the bound a pair keeps its p-value
    assert list(gaussian_te.heavy_tail_blocks(np.array([4.0, 5.0]), np.arange(2), 100, 0.2)) == []
    assert len(list(gaussian_te.heavy_tail_blocks(np.array([4.0, 5.0]), np.arange(2), 99, 0.2))) == 1
    assert list(gaussian_te.heavy_tail_blocks(np.zeros(4), np.arange(4), 100, 0.0)) == []


@pytest.mark.parametrize('layout', list(LAYOUTS))
def test_series_moments_are_the_definition_with_the_kurtosis_bits(layout):
    kw = LAYOUTS[layout]
    x = mixed_values()
    starts, standardize = kw.get('segments', np.array([0])), kw.get('segment_standardize', True)
    k, g = gaussian_te.series_moments(x, starts, standardize)
    assert np.array_equal(k, gaussian_te.series_kurtosis(x, starts, standardize))
    k_ref, g_ref = host_moments(x, starts, standardize)
    np.testing.assert_allclose(g, g_ref, rtol=1e-10, atol=1e-12)
    for copy in (x.astype(np.float64), np.ascontiguousarray(x.T)):
        sample_major = copy.shape[0] != x.shape[0]
        kc, gc = gaussian_te.series_moments(copy, starts, standardize, sample_major)
        assert np.array_equal(kc, k) and np.array_equal(gc, g)
    factor = gaussian_te.tail_factor(x, starts, standardize)
    assert np.array_equal(factor, np.maximum(np.maximum(g * g, k - 3.0), 0.0))
    assert factor[7] == 0 and factor[8] == 0 and factor[:7].min() > 20 and factor[40:].max() < 1


def test_the_bound_holds_the_poisson_excess_of_the_kept_pairs():
    """heavy_tail_bound: the pairs at or below the bound hold at most HEAVY_TAIL_SHARE x fdr of Poisson excess at the
    threshold of one edge (counted pair by pair here), and the bound falls with the number of tested pairs."""
    rng = np.random.default_rng(4)
    factor = np.exp(rng.uniform(np.log(0.01), np.log(300.0), size=150))
    factor[[3, 30]] = 0.0
    n_samples = 2000
    for sources, fdr in ((np.arange(150), 0.01), (np.arange(150), 0.05), (np.array([0, 9, 77]), 0.01)):
        bound = gaussian_te.heavy_tail_bound(factor, sources, n_samples, fdr)
        index = np.outer(factor[sources], factor) / n_samples
        index[np.arange(len(sources)), sources] = np.inf
        m = len(sources) * (len(factor) - 1)
        kept = index[(index <= bound) & (index > 0)]
        assert kept.size > 0 and (index > bound).any()
        assert poisson_excess(kept, fdr / m).sum() <= gaussian_te.HEAVY_TAIL_SHARE * fdr
        # one more pair in the order of the index would overspend the share (up to the bins of the factors)
        order = np.sort(index[np.isfinite(index) & (index > 0)])
        spent = np.cumsum(poisson_excess(order, fdr / m))
        assert bound <= order[np.searchsorted(spent, gaussian_te.HEAVY_TAIL_SHARE * fdr, side='right')]
    more = np.concatenate([factor] * 4)
    assert gaussian_te.heavy_tail_bound(more, np.arange(600), n_samples, 0.01) < \
        gaussian_te.heavy_tail_bound(factor, np.arange(150), n_samples, 0.01)
    assert gaussian_te.heavy_tail_bound(factor, np.arange(150), n_samples, 0.05) >= \
        gaussian_te.heavy_tail_bound(factor, np.arange(150), n_samples, 0.01)
    assert gaussian_te.heavy_tail_bound(np.zeros(10), np.arange(10), n_samples, 0.01) == float('inf')
    assert gaussian_te.HEAVY_TAIL_BOUND is None and gaussian_surrogate.MONTE_CARLO_BOUND == {'scaled_chi2': None}


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('layout', list(LAYOUTS))
def test_analytic_p_value_is_one_above_the_bound_and_keeps_its_bits_elsewhere(route, layout, monkeypatch):
    kw = LAYOUTS[layout]
    x = mixed_values()
    got = route_te(route, x, **kw)
    factor = kurtosis_of(x, kw)
    above = pairs_above(factor, np.arange(len(x)), got['n_samples'],
                        analytic_bound(factor, np.arange(len(x)), got['n_samples']))
    assert above.sum() > 1000 and (~above).sum() > 400
    assert got['pairs_above_bound'] == above.sum()
    monkeypatch.setattr(gaussian_te, 'HEAVY_TAIL_BOUND', float('inf'))           # the p-values of the formula
    plain = route_te(route, x, **kw)
    assert plain['pairs_above_bound'] == 0
    p, p_plain = np.asarray(got['p_value']), np.asarray(plain['p_value'])
    assert np.all(p[above] == 1) and (p_plain[above] < 1).sum() > 1000
    assert np.array_equal(p[~above], p_plain[~above])
    for key in ('te_bits', 'partial_correlation'):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key


@pytest.mark.parametrize('route', ROUTES)
def test_analytic_rule_follows_the_sources_and_the_outputs(route):
    x = mixed_values()
    sources = np.array([50, 0, 7, 45, 1])
    got = route_te(route, x, sources=sources)
    factor = kurtosis_of(x, {})
    above = pairs_above(factor, sources, got['n_samples'], analytic_bound(factor, sources, got['n_samples']))
    assert got['pairs_above_bound'] == above.sum() > 0
    assert np.all(np.asarray(got['p_value'])[above] == 1)
    assert not above[2].any() and above[1].sum() > 20 and above[4].sum() > 20    # a constant source, sparse sources
    only_te = route_te(route, x, sources=sources, outputs=('te',))
    assert only_te['pairs_above_bound'] is None and only_te['p_value'] is None
    assert np.array_equal(np.asarray(only_te['te_bits']), np.asarray(got['te_bits']))


@pytest.mark.parametrize('accelerator', ['cpu'] + (['cuda'] if CUDA else []))
def test_engine_p_value_is_one_above_the_bound(accelerator):
    x = mixed_values()
    engine = _TransferEntropyEngine(data=x, variable_names=names_of(len(x)))
    res = engine.compute(accelerator=accelerator, density='gaussian', segments=SEGMENTS)
    p = torch.as_tensor(res.p_values).cpu().numpy()
    factor = gaussian_te.tail_factor(x, SEGMENTS, True)
    n_samples = N_TIME - len(SEGMENTS)
    above = pairs_above(factor, np.arange(len(x)), n_samples, analytic_bound(factor, np.arange(len(x)), n_samples))
    assert above.sum() > 1000 and np.all(p[above] == 1) and (p[~above] < 1).sum() > 400
    assert res.pairs_above_bound == above.sum()


@pytest.mark.parametrize('accelerator', ['cpu'] + (['cuda'] if CUDA else []))
def test_engine_result_counts_the_pairs_above_the_bound(accelerator):
    dense, sparse = dense_values(), sparse_values()
    engine = _TransferEntropyEngine(data=dense, variable_names=names_of(len(dense)))
    assert engine.compute(accelerator=accelerator, density='gaussian').pairs_above_bound == 0
    assert engine.compute(accelerator=accelerator, density='gaussian', outputs=('te',)).pairs_above_bound is None
    engine = _TransferEntropyEngine(data=sparse, variable_names=names_of(len(sparse)))
    res = engine.compute(accelerator=accelerator, density='gaussian')
    assert res.pairs_above_bound > 1000
    # a copy made through pickle keeps the count
    assert pickle.loads(pickle.dumps(res)).pairs_above_bound == res.pairs_above_bound


def test_result_without_the_count_of_pairs_above_the_bound():
    from tenex.result import TransferEntropyResult
    res = TransferEntropyResult(np.zeros((3, 3), dtype=np.float32), names_of(3))
    assert res.pairs_above_bound is None
    # a result stored before the field existed holds no value for it
    del res._pairs_above_bound
    old = pickle.loads(pickle.dumps(res))
    assert old.pairs_above_bound is None and old.matrix.shape == (3, 3)
    if CUDA:
        counts = np.random.default_rng(5).poisson(3.0, size=(6, 200)).astype(np.float32)
        engine = _TransferEntropyEngine(data=counts, variable_names=names_of(6), devices=[0])
        assert engine.compute().pairs_above_bound is None


@pytest.mark.parametrize('accelerator', ['cpu'] + (['cuda'] if CUDA else []))
def test_analytic_p_values_of_independent_sparse_variables_give_no_rejection(accelerator):
    rng = np.random.default_rng(900)
    x = np.log1p(rng.poisson(0.02, size=(200, N_TIME)).astype(np.float64)).astype(np.float32)
    engine = _TransferEntropyEngine(data=x, variable_names=names_of(len(x)))
    res = engine.compute(accelerator=accelerator, density='gaussian')
    p = torch.as_tensor(res.p_values).cpu().numpy()[~np.eye(len(x), dtype=bool)]
    assert benjamini_hochberg_count(p, 0.01) == 0


@GPU
@pytest.mark.parametrize('p_method', ['scaled_chi2'])
@pytest.mark.parametrize('layout', list(LAYOUTS) + ['from_host', 'targets_not_shifted'])
def test_pairs_above_the_bound_take_the_monte_carlo_p_value(p_method, layout, monkeypatch):
    x = mixed_values()
    kw = LAYOUTS.get(layout, {})
    if layout == 'from_host':
        monkeypatch.setattr(gaussian_surrogate, 'RESIDENT_DATA_SHARE', 0.0)      # the rows of each block from the host
    extra = dict(shift_targets=False) if layout == 'targets_not_shifted' else {}
    net = run_test(x, p_method=p_method, **kw, **extra)
    assert net.plan['input_on_device'] == (layout != 'from_host')
    monte_carlo = run_test(x, p_method='mc', **kw, **extra)
    bound = gaussian_te.heavy_tail_bound(kurtosis_of(x, kw), np.arange(len(x)), net.plan['n_samples'], 0.01)
    assert net.plan['heavy_tail_bound'] == bound
    above = pairs_above(kurtosis_of(x, kw), np.arange(len(x)), net.plan['n_samples'], bound)
    assert net.plan['pairs_monte_carlo'] == above.sum() > 1000
    monkeypatch.setitem(gaussian_surrogate.MONTE_CARLO_BOUND, p_method, float('inf'))   # the p-values of the p_method
    plain = run_test(x, p_method=p_method, **kw, **extra)
    assert plain.plan['pairs_monte_carlo'] == 0
    p, p_plain, p_mc = (np.asarray(v.p_values) for v in (net, plain, monte_carlo))
    assert np.array_equal(p[above], p_mc[above]) and (p_plain[above] != p_mc[above]).sum() > 1000
    assert np.array_equal(p[~above], p_plain[~above])
    for name in ('mean_surrogate_te', 'std_surrogate_te', 'effective_te'):
        assert np.array_equal(np.asarray(getattr(net, name)), np.asarray(getattr(plain, name))), name


@GPU
def test_the_rule_of_the_surrogate_test_follows_the_sources():
    x = mixed_values()
    sources = np.array([0, 1, 7, 45, 50])
    net = run_test(x, sources=sources)
    above = pairs_above(kurtosis_of(x, {}), sources, net.plan['n_samples'], net.plan['heavy_tail_bound'])
    assert net.plan['pairs_monte_carlo'] == above.sum() > 0
    monte_carlo = run_test(x, sources=sources, p_method='mc')
    p, p_mc = np.asarray(net.p_values)[sources], np.asarray(monte_carlo.p_values)[sources]
    assert np.array_equal(p[above], p_mc[above]) and not np.array_equal(p[~above], p_mc[~above])


@GPU
@pytest.mark.parametrize('p_method', ['pooled', 'mc'])
def test_pooled_and_mc_do_not_take_the_rule(p_method, monkeypatch):
    x = mixed_values()
    net = run_test(x, p_method=p_method)
    assert net.plan['pairs_monte_carlo'] == 0

    def not_called(*args, **kwargs):
        raise AssertionError('the tail factors are not read for this p_method')
    monkeypatch.setattr(gaussian_te, 'tail_factor', not_called)
    again = run_test(x, p_method=p_method)
    assert np.array_equal(np.asarray(net.p_values), np.asarray(again.p_values))


@GPU
def test_dense_gaussian_values_keep_the_p_values_of_scaled_chi2(monkeypatch):
    x = dense_values()
    net = run_test(x)
    assert net.plan['pairs_monte_carlo'] == 0
    monkeypatch.setitem(gaussian_surrogate.MONTE_CARLO_BOUND, 'scaled_chi2', float('inf'))
    plain = run_test(x)
    assert np.array_equal(np.asarray(net.p_values), np.asarray(plain.p_values))
    assert np.array_equal(np.asarray(net.grn.pairs), np.asarray(plain.grn.pairs))


@GPU
def test_independent_sparse_variables_give_no_edge():
    rng = np.random.default_rng(900)
    x = np.log1p(rng.poisson(0.02, size=(200, N_TIME)).astype(np.float64)).astype(np.float32)
    net = run_test(x, n_surrogates=100, fdr=0.01)
    assert len(np.asarray(net.grn.pairs)) == 0
    assert net.plan['pairs_monte_carlo'] > 30000


def coupled_pair(n_time=3000):
    """Six series, x1(t) += 0.9 x0(t - 1): the tail of the pair 0 -> 1 lies far below the smallest float32."""
    rng = np.random.default_rng(12)
    x = rng.normal(size=(6, n_time))
    x[1, 1:] += 0.9 * x[0, :-1]
    return x.astype(np.float32)


@pytest.mark.parametrize('route', ROUTES)
def test_a_p_value_is_never_zero(route):
    """A tail below the smallest positive float32 (or below the range of float64) is stored as that value."""
    x = coupled_pair()
    for n_time in (3000, 20000):
        y = np.random.default_rng(3).normal(size=(6, n_time)).astype(np.float32)
        y[1, 1:] += 0.9 * y[0, :-1]
        p = np.asarray(route_te(route, y)['p_value'])
        assert p[0, 1] == gaussian_te.SMALLEST_P_VALUE and (p > 0).all()
    plain = np.asarray(route_te(route, x, source_lags=(0, 1))['p_value'])
    assert plain[0, 1] == gaussian_te.SMALLEST_P_VALUE and (plain > 0).all()
    assert gaussian_te.SMALLEST_P_VALUE == float(np.nextafter(np.float32(0), np.float32(1)))


@GPU
def test_the_surrogate_test_never_stores_a_p_value_of_zero():
    net = run_test(coupled_pair(), n_surrogates=100)
    p = np.asarray(net.p_values)
    assert p.dtype == np.float32 and p[0, 1] == np.float32(gaussian_te.SMALLEST_P_VALUE) and (p > 0).all()
    assert (0, 1) in {tuple(v) for v in np.asarray(net.grn.pairs).tolist()}


@pytest.mark.parametrize('accelerator', ['cpu'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('rep', [0, 4, 13])
def test_independent_binary_variables_near_the_old_bound_give_no_edge(accelerator, rep):
    """300 independent variables with 5% ones over 2,000 samples (89,700 pairs, pair index k_s k_t / T about 0.16):
    the threshold of one edge, 0.01 / 89,700, lies in the far tail, where the Gaussian-theory law is too light. A
    bound on the index that does not follow the number of pairs (0.2) leaves 2 to 4 false edges in these datasets."""
    x = (np.random.default_rng(31000 + rep).random((300, 2000)) < 0.05).astype(np.float32)
    engine = _TransferEntropyEngine(data=x, variable_names=names_of(300))
    res = engine.compute(accelerator=accelerator, density='gaussian')
    p = torch.as_tensor(res.p_values).cpu().numpy()[~np.eye(300, dtype=bool)]
    assert benjamini_hochberg_count(p, 0.01) == 0 and res.pairs_above_bound > 80000


# Two-sided tails P(N >= ceil(lam + z sqrt(lam))) + P(N <= floor(lam - z sqrt(lam))) of a Poisson N of mean lam, z the
# normal quantile of p* / 2: 60-digit values of mpmath (upper incomplete gamma ratios)
POISSON_TAILS = [(1e-07, 2e5, 9.973477373980312531e-8), (1e-07, 1e6, 1.0014811750035919143e-7),
                 (1e-07, 1e7, 1.000163952985482341e-7), (1e-07, 1e9, 1.0000523655560649274e-7),
                 (1e-07, 1e12, 1.0000021265608176429e-7), (1e-07, 1e14, 1.0000002002298317194e-7),
                 (1e-10, 2e5, 9.9853996255322379545e-11), (1e-10, 1e6, 1.0038575643090907988e-10),
                 (1e-10, 1e7, 9.9965783746666168689e-11), (1e-10, 1e9, 1.0000949045393350371e-10),
                 (1e-10, 1e12, 9.9999727048962705619e-11), (1e-10, 1e14, 1.0000002463526444704e-10)]


def test_the_poisson_tails_of_the_rule_are_right_at_large_means():
    """The upper tail of scipy's pdtrc falls short above a mean of about 1e5 (a third at 1e8) and both tails of scipy
    are 0.5 from about 1e34 on, which would put every pair of a variable with a tiny factor above the bound: the
    expansion above 1e5, the normal limit (excess 0) above 2^52 and for an index of 0."""
    from scipy.special import ndtri
    for p_star, lam, exact in POISSON_TAILS:
        z = -ndtri(p_star / 2)
        got = gaussian_te._poisson_tails(np.array([lam]), z)[0]
        assert abs(got - exact) <= 1e-12 * exact, (p_star, lam)
        excess = gaussian_te._poisson_excess(np.array([1.0 / lam]), p_star, z)[0]
        assert abs(excess - max(exact - p_star, 0.0)) <= 1e-12 * p_star, (p_star, lam)
    z = -ndtri(0.5e-7)
    with np.errstate(all='raise'):
        assert not gaussian_te._poisson_excess(np.array([0.0, 5e-324, 1e-300, 1e-34, 1e-20]), 1e-7, z).any()


def test_a_tail_factor_of_rounding_size_is_zero():
    """A whole number of periods of a sinusoid has the skewness 0 and the kurtosis 1.5: its float64 skewness lies
    within the rounding bound of series_moments, so its factor is 0, also far from zero, in segments and in float32
    (a factor of about 1e-35 would put the bound below every index). Other factors keep their bits."""
    t = np.arange(2000)
    rng = np.random.default_rng(6)
    x = np.vstack([np.sin(2 * np.pi * t / 100), np.cos(2 * np.pi * t / 400), np.sin(2 * np.pi * t / 2000),
                   1e6 + np.sin(2 * np.pi * t / 100), rng.normal(size=2000), rng.exponential(size=2000),
                   np.sin(2 * np.pi * t / 300), (t % 50 - 24.5)])
    for values in (x, x.astype(np.float32)):
        for starts in (np.array([0]), np.array([0, 400, 1200])):
            k, g = gaussian_te.series_moments(values, starts, True)
            factor = gaussian_te.tail_factor(values, starts, True)
            whole = [0, 1, 3, 7] + ([2] if len(starts) == 1 else [])
            assert np.all(factor[whole] == 0) and np.all(np.abs(g[whole]) < 1e-6)
            plain = np.maximum(np.maximum(g * g, k - 3.0), 0.0)
            assert np.array_equal(factor[4:7], plain[4:7]) and np.all(factor[4:7] > 1e-4)
    assert gaussian_te.tail_factor(x, np.array([0]), False)[[0, 1, 2, 3, 7]].max() == 0


def test_rounding_level_factors_leave_the_bound_as_zeros_do():
    rng = np.random.default_rng(0)
    base = np.exp(rng.uniform(np.log(0.5), np.log(50.0), 300))
    zeros = base.copy()
    zeros[:100] = 0.0
    bound = gaussian_te.heavy_tail_bound(zeros, np.arange(300), 2000, 0.01)
    assert 0.0 < bound < 1.0
    for tiny in (1e-30, 1e-100, 1e-200, 1e-300, 5e-324):
        factor = base.copy()
        factor[:100] = tiny
        with np.errstate(all='raise'):
            assert gaussian_te.heavy_tail_bound(factor, np.arange(300), 2000, 0.01) == bound, tiny
    # every pair of a mean above 2^52: no excess, no bound
    assert gaussian_te.heavy_tail_bound(np.full(300, 1e-9), np.arange(300), 2000, 0.01) == float('inf')


@pytest.mark.parametrize('route', ['cpu', 'dense'] if CUDA else ['cpu'])
def test_a_periodic_variable_keeps_the_rule_of_the_other_pairs(route):
    """60 Gaussian AR(1) series with 8 couplings and one sinusoid with a whole number of periods: no pair above the
    bound and the p-values of the pairs of the other variables as without the sinusoid. With history 2 the sinusoid
    is explained by its own lags and the edges are the couplings."""
    rng = np.random.default_rng(1)
    n, T = 60, 2000
    x = np.zeros((n, T))
    e = rng.normal(size=(n, T))
    a = rng.choice(n, 8, replace=False)
    b = (a + 1 + rng.integers(0, n - 1, 8)) % n
    for t in range(1, T):
        x[:, t] = 0.5 * x[:, t - 1] + e[:, t]
        x[b, t] += 0.3 * x[a, t - 1]
    y = np.vstack([x, np.sin(2 * np.pi * np.arange(T) / 100)[None]]).astype(np.float32)
    x = x.astype(np.float32)
    for history in (1, 2):
        got = route_te(route, y, history=history)
        ref = route_te(route, x, history=history)
        assert got['pairs_above_bound'] == 0 and ref['pairs_above_bound'] == 0
        p = np.asarray(got['p_value'])
        assert np.array_equal(p[:n, :n], np.asarray(ref['p_value']))
        if history == 2:
            off = ~np.eye(n + 1, dtype=bool)
            q = np.sort(p[off])
            ok = np.flatnonzero(q <= 0.01 * np.arange(1, len(q) + 1) / len(q))
            edges = set(zip(*np.nonzero((p <= q[ok[-1]]) & off)))
            assert edges == set(zip(a.tolist(), b.tolist()))


def spikes(n=60, T=2000, seed=880003):
    """Independent heavy-tailed variables: N(0, 1) plus 12 with probability 0.001."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, T)) + 12.0 * (rng.random((n, T)) < 0.001)


@pytest.mark.parametrize('standardize', [True, False])
def test_the_tail_factor_does_not_depend_on_an_offset(standardize):
    """The moments of the factor take the mean in two passes and their rounding bounds follow the spread of the
    values, not their distance from zero: a float64 variable 3e12 sd from zero keeps its factor (the bound of one
    pass set it to 0)."""
    x = spikes()
    starts = np.array([0])
    near = gaussian_te.tail_factor(x, starts, standardize)
    far = gaussian_te.tail_factor(x + 4e12, starts, standardize)     # the values rounded to multiples of 2^-11
    large = near > 0.1
    assert large.sum() > 40 and np.array_equal(far > 0.1, large)
    np.testing.assert_allclose(far[large], near[large], rtol=1e-2)


@pytest.mark.parametrize('route', ROUTES)
def test_pairs_above_the_bound_do_not_depend_on_an_offset_or_the_route(route):
    """Every route takes the factors of the values scaled by read_values (never a centered copy), so a float64 input
    far from zero has the pairs above the bound of the CPU route, and no false edge."""
    x = spikes() + 4e12
    cpu = route_te('cpu', x, outputs=('te', 'p_values'))
    out = route_te(route, x, outputs=('te', 'p_values'))
    assert out['pairs_above_bound'] == cpu['pairs_above_bound'] > 1000
    p = np.asarray(out['p_value'])[~np.eye(len(x), dtype=bool)]
    assert benjamini_hochberg_count(p, 0.01) == 0
