from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""Gaussian TE: the analytic p-values of compute(density='gaussian') (docs/compute.md, "Analytic p-values").

The partial correlation of a pair is tested against the t law (F law for several source lags) at the effective number
of samples N / f, f the Bartlett factor of the residual of the target future and the source series given the
conditions, with the Satterthwaite degrees of freedom of f; several segments take the larger factor and the smaller
degrees of freedom of a segment, tau >= 2 divides the degrees of freedom by tau, and the heavy-tail rule follows
(with conditions on the series given the conditions). The tests compare the native code with the float64 reference
of gaussian_analytic_reference.py, the CPU with the CUDA code (the same bits), and check the null on autocorrelated
independent series."""
import numpy as np
import pytest
import torch

import gaussian_analytic_reference as REF
from tenex import gaussian_te

CUDA = torch.cuda.is_available()
GPU = pytest.mark.skipif(not CUDA, reason='needs a CUDA device')
NO_DETAILS = torch.empty(0, dtype=torch.float64)


def ar(rng, n, T, rho):
    x = np.empty((n, T))
    e = rng.normal(size=(n, T))
    x[:, 0] = e[:, 0]
    for t in range(1, T):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho * rho) * e[:, t]
    return x


def sigmoid(rng, n, T):
    """Monotone sigmoid trends (midpoint U(0.15, 0.85), slope logU(4, 40), either direction) plus N(0, 0.8^2)."""
    t = np.linspace(0, 1, T)
    mid = rng.uniform(0.15, 0.85, (n, 1))
    slope = np.exp(rng.uniform(np.log(4.0), np.log(40.0), (n, 1)))
    sign = np.where(rng.uniform(size=(n, 1)) < 0.5, -1.0, 1.0)
    return sign * np.tanh(slope * (t[None] - mid) / 2.0) + 0.8 * rng.standard_normal((n, T))


def counts(rng, n, T):
    rate = rng.gamma(0.5, 2.0, size=(n, 1)) + 0.05
    return rng.poisson(rate * np.exp(ar(rng, n, T, 0.9) - 0.5)).astype(np.float64)


def bh_count(p, fdr=0.01):
    p = np.sort(np.asarray(p, dtype=np.float64).ravel())
    ok = np.flatnonzero(p <= fdr * np.arange(1, len(p) + 1) / len(p))
    return 0 if len(ok) == 0 else int(ok[-1]) + 1


def moments(x, src, kw):
    """The partial correlations and the codes of the moments of the CPU route (1: p-value 1, -m: m degrees of
    freedom), the series of the p-values and the conditioning regressors q."""
    n_time = x.shape[1]
    starts = gaussian_te.segment_starts(kw.get('segments'), n_time)
    c = gaussian_te._conditions(kw.get('conditions'), n_time)
    lags = gaussian_te.source_lag_tuple(kw.get('source_lags'))
    tau, history, step = kw.get('tau', 1), kw.get('history', 1), kw.get('history_step', 1)
    xr, cr, info = gaussian_te.read_values(np.ascontiguousarray(x, dtype=np.float64), c, starts, True, False,
                                           'float64', cpu=True)
    _, pc, code, _ = gaussian_te._module(False).compute(torch.from_numpy(xr), torch.from_numpy(cr),
                                                        torch.from_numpy(starts), torch.from_numpy(src), tau, history,
                                                        True, step, torch.tensor(lags), False)
    series = gaussian_te.analytic_series(info['scaled_data'], info['scaled_condition_values'], starts, True, False,
                                         src, tau=tau, history=history, history_step=step, lags=lags)
    return pc.numpy(), code.numpy(), series, history + 2 * c.shape[0], lags


def native(series, src, lags, q, tau, pc, code, device=None):
    """p and the details (f, nu, df, F(0), V) of every pair from the native functions (CPU or a CUDA device)."""
    lag_t = torch.tensor(sorted(lags), dtype=torch.int64)
    span = int(lag_t.max() - lag_t.min())
    e, s, counts_t = series['e'], series['s'], series['counts']
    if device is None:
        module = gaussian_te._module(False)
        Ae, Aes = module.bartlett_periodograms(e, counts_t, span)
        As, Ass = module.bartlett_periodograms(s, counts_t, span)
        det = torch.empty((len(src), e.shape[0], 5), dtype=torch.float64)
        p = module.bartlett_p_values(Ae.t().contiguous(), As.t().contiguous(), Aes.t().contiguous(),
                                     Ass.t().contiguous(), torch.from_numpy(pc), torch.from_numpy(code),
                                     torch.from_numpy(src), 0, counts_t, q, tau, lag_t, det)
        return p.numpy(), det.numpy(), Ae.numpy()
    module = gaussian_te._module(True)
    dev = torch.device('cuda', device)
    Ae, Aes = module.bartlett_periodograms(e.to(dev), counts_t, span, 5)
    As, Ass = module.bartlett_periodograms(s.to(dev), counts_t, span, 3)
    det = torch.empty((len(src), e.shape[0], 5), dtype=torch.float64, device=dev)
    p = module.bartlett_p_values(Ae.t().contiguous(), As.t().contiguous(), Aes.t().contiguous(), Ass.t().contiguous(),
                                 torch.from_numpy(pc).to(dev), torch.from_numpy(code).to(dev),
                                 torch.from_numpy(src).to(dev), 0, counts_t, q, tau, lag_t, det)
    return p.cpu().numpy(), det.cpu().numpy(), Ae.cpu().numpy()


def dataset(name):
    rng = np.random.default_rng([ord(ch) for ch in name])
    T = 600
    if name == 'white':
        return rng.normal(size=(16, 300)), {}
    if name == 'ar095':
        return ar(rng, 16, 300, 0.95), {}
    if name == 'sigmoid':
        return sigmoid(rng, 16, T), {}
    if name == 'history2':
        return np.cumsum(rng.normal(size=(16, T)), axis=1) * 0.1 + ar(rng, 16, T, 0.5), dict(history=2)
    if name == 'history_step':
        return ar(rng, 16, T, 0.9), dict(history=2, history_step=2)
    c = rng.normal(size=(1, T))
    if name == 'condition':
        return ar(rng, 16, T, 0.9) + rng.uniform(0.5, 1.5, (16, 1)) * c, dict(conditions=c)
    if name == 'segments':
        return sigmoid(rng, 16, T), dict(segments=np.array([0, 200, 400]))
    if name == 'lags':
        return ar(rng, 16, T, 0.9), dict(source_lags=(0, 1))
    if name == 'tau':
        return ar(rng, 16, T, 0.95), dict(tau=2)
    if name == 'combined':
        return (ar(rng, 16, T, 0.9) + rng.uniform(0.5, 1.5, (16, 1)) * c,
                dict(history=2, conditions=c, segments=np.array([0, 200, 400]), source_lags=(0, 2)))
    if name == 'unequal_segments':
        return ar(rng, 16, 1000, 0.5), dict(segments=np.array([0, 100, 300, 600]), tau=3, source_lags=(2, 0, 1))
    if name == 'counts_conditions':
        c2 = rng.normal(size=(2, 500))
        return counts(rng, 16, 500) + rng.uniform(0.5, 1.5, (16, 2)) @ c2, dict(conditions=c2, tau=2)
    raise ValueError(name)


CASES = ['white', 'ar095', 'sigmoid', 'history2', 'history_step', 'condition', 'segments', 'lags', 'tau', 'combined',
         'unequal_segments', 'counts_conditions']


def test_fft_is_that_of_numpy():
    module = gaussian_te._module(False)
    rng = np.random.default_rng(0)
    for L in (1, 2, 8, 256, 4096):
        x = rng.normal(size=(3, L))
        re, im = (v.numpy() for v in module.bartlett_fft(torch.from_numpy(x)))
        ref = np.fft.fft(x, axis=1)
        assert np.abs(re + 1j * im - ref).max() <= 1e-14 * max(1.0, np.abs(ref).max()), L
        if L > 1:
            rr, ri = REF.fft(x)
            assert np.array_equal(re, rr) and np.array_equal(im, ri), L


def test_tail_is_the_f_distribution():
    """Check the F survival function for m = 1 through 4 and df from 1 to 2e6."""
    from scipy.special import betaincc
    module = gaussian_te._module(False)
    rng = np.random.default_rng(1)
    for m in (1, 2, 3, 4):
        df = np.exp(rng.uniform(0.0, np.log(2e6), 2000))
        Q = np.exp(rng.uniform(np.log(1e-6), np.log(4000.0), 2000))
        p, it = (v.numpy() for v in module.bartlett_tail(torch.from_numpy(Q), torch.from_numpy(df), m))
        # Evaluate P(F(m, df) > Q/m) directly. Older scipy.stats.f.sf loses
        # precision for small Q and large df when computing the complement.
        ref = betaincc(m / 2, df / 2, Q / (df + Q))
        ok = ref > 1e-40                                          # p-values are at least 2^-149
        assert np.max(np.abs(p[ok] - ref[ok]) / ref[ok]) < 1e-9, m
        assert it.max() < 200
        assert np.max(np.abs(p - REF.f_tail(Q, df, m)) / REF.f_tail(Q, df, m)) < 1e-12, m
    p, _ = (v.numpy() for v in module.bartlett_tail(torch.tensor([0.0, 1e300, 4.0]), torch.tensor([10.0, 10.0, 1.0]),
                                                    1))
    assert p[0] == 1.0 and p[1] == gaussian_te.SMALLEST_P_VALUE and 0.0 < p[2] < 1.0


def test_invalid_degrees_of_freedom_give_no_p_value():
    """Degrees of freedom that are NaN, infinite, at most 0 or so large that the tail overflows give NaN, never the
    smallest p-value; Q <= 0 or NaN gives 1, and a valid tiny tail is clamped to the smallest p-value."""
    module = gaussian_te._module(False)
    df = torch.tensor([np.nan, np.inf, -np.inf, 0.0, -1.0, 1e308])
    p, it = (v.numpy() for v in module.bartlett_tail(torch.ones(6, dtype=torch.float64), df, 1))
    assert np.isnan(p).all() and (it == 0)[:5].all()
    p, _ = (v.numpy() for v in module.bartlett_tail(torch.tensor([0.0, -2.0, np.nan, 1e300]),
                                                    torch.full((4,), 10.0), 1))
    assert p.tolist()[:3] == [1.0, 1.0, 1.0] and p[3] == gaussian_te.SMALLEST_P_VALUE


def test_largest_eigenvalue_of_several_lags():
    """Cholesky of S and six Jacobi sweeps: the largest eigenvalue of S^-1 G within 1e-13 of NumPy, for unit-diagonal
    S and symmetric positive G with condition numbers up to 1e8."""
    module = gaussian_te._module(False)
    rng = np.random.default_rng(2)
    for m in (2, 3, 4):
        S, G, want = [], [], []
        for _ in range(200):
            Q, _ = np.linalg.qr(rng.normal(size=(m, m)))
            g = (Q * (np.exp(rng.uniform(np.log(1e-8), 0, m)) * rng.uniform(1, 50))) @ Q.T
            g = 0.5 * (g + g.T)
            a = rng.normal(size=(m, m + 3))
            s = a @ a.T
            s = s / np.sqrt(np.outer(np.diag(s), np.diag(s)))
            S.append(s)
            G.append(g)
            want.append(np.linalg.eigvals(np.linalg.solve(s, g)).real.max())
        got = module.bartlett_largest_eigenvalue(torch.from_numpy(np.stack(S)), torch.from_numpy(np.stack(G))).numpy()
        assert np.max(np.abs(got - want) / np.abs(want)) < 1e-12, m


@pytest.mark.parametrize('name', CASES)
def test_p_values_are_those_of_the_reference(name, monkeypatch):
    """With the series of the native code the reference gives f, nu and df within 1e-13 and p within 1e-12; with
    its own series (least squares of NumPy) within 1e-12 and 1e-9. compute() returns these p-values."""
    x, kw = dataset(name)
    x = x.astype(np.float32).astype(np.float64)
    n = x.shape[0]
    src = np.arange(n)
    pc, code, series, q, lags = moments(x, src, kw)
    tau = kw.get('tau', 1)
    p, det, _ = native(series, src, lags, q, tau, pc, code)
    monkeypatch.setattr(gaussian_te, 'HEAVY_TAIL_BOUND', float('inf'))      # the p-values without the rule
    res = gaussian_te.compute(x, src, [], **kw)
    assert np.array_equal(res['p_value'], p) and np.array_equal(res['partial_correlation'], pc)
    rank = np.where(code < 0, -code, 0).astype(int)
    counts_list = [int(v) for v in series['counts']]
    pair = (code < 0) & ~np.eye(n, dtype=bool)
    same = REF.p_values(pc, rank, src, counts_list, series['e'].numpy(), series['s'].numpy(), tau=tau, q=q,
                        source_lags=lags)
    for key, column, tol in (('f', 0, 1e-13), ('nu', 1, 1e-13), ('df', 2, 1e-13)):
        a, b = det[..., column][pair], same[key][pair]
        assert np.array_equal(np.isinf(a), np.isinf(b)), key
        fin = np.isfinite(b)
        assert np.max(np.abs(a[fin] - b[fin]) / np.abs(b[fin]), initial=0.0) < tol, key
    assert np.max(np.abs(p[pair] - same['p'][pair]) / same['p'][pair]) < 1e-12
    e, s, c = REF.series(x, src, tau=tau, history=kw.get('history', 1), history_step=kw.get('history_step', 1),
                         source_lags=lags, conditions=kw.get('conditions'), segments=kw.get('segments'))
    own = REF.p_values(pc, rank, src, c, e, s, tau=tau, q=q, source_lags=lags)
    for key, column in (('f', 0), ('nu', 1), ('df', 2)):
        a, b = det[..., column][pair], own[key][pair]
        fin = np.isfinite(b)
        assert np.max(np.abs(a[fin] - b[fin]) / np.abs(b[fin]), initial=0.0) < 1e-12, key
    assert np.max(np.abs(p[pair] - own['p'][pair]) / own['p'][pair]) < 1e-9


@GPU
@pytest.mark.parametrize('name', ['ar095', 'segments', 'lags', 'combined', 'unequal_segments', 'counts_conditions'])
def test_cpu_and_cuda_give_the_same_bits(name):
    """The same series give the same periodograms, details and p-values on the CPU and on the GPU."""
    x, kw = dataset(name)
    src = np.arange(x.shape[0])
    pc, code, series, q, lags = moments(x.astype(np.float32).astype(np.float64), src, kw)
    cpu = native(series, src, lags, q, kw.get('tau', 1), pc, code)
    gpu = native(series, src, lags, q, kw.get('tau', 1), pc, code, device=0)
    assert np.array_equal(cpu[0], gpu[0]) and np.array_equal(cpu[1], gpu[1], equal_nan=True)
    assert np.array_equal(cpu[2], gpu[2])


@GPU
@pytest.mark.parametrize('name', ['white', 'combined', 'counts_conditions'])
def test_routes_differ_only_through_the_partial_correlation(name):
    """The GPU routes read the same series: their p-values differ from those of the CPU only through r."""
    x, kw = dataset(name)
    x = x.astype(np.float32)
    src = np.arange(x.shape[0])
    ref = gaussian_te.compute(x, src, [], **kw)
    for route in (dict(gemm_path='int8'), dict(gemm_path='fp64'), dict(sparse=True), dict(outputs=('te', 'p_values'))):
        res = gaussian_te.compute(x, src, [0], **route, **kw)
        p, q = np.asarray(res['p_value']), ref['p_value']
        assert np.array_equal(p >= 1.0, q >= 1.0) and res['pairs_above_bound'] == ref['pairs_above_bound']
        live = q < 1.0
        assert np.max(np.abs(p[live] - q[live]) / q[live]) < 1e-9, route


def test_segments_without_samples_keep_the_bits_of_one_segment():
    """A segment without samples changes nothing: the p-values of one segment, bit for bit."""
    rng = np.random.default_rng(5)
    x = sigmoid(rng, 12, 401)
    one = gaussian_te.compute(x[:, 1:], np.arange(12), [])
    two = gaussian_te.compute(x, np.arange(12), [], segments=np.array([0, 1]))
    assert np.array_equal(one['p_value'], two['p_value'])
    assert np.array_equal(one['partial_correlation'], two['partial_correlation'])


@pytest.mark.parametrize('generator', ['sigmoid', 'random_walk', 'ar095'])
def test_autocorrelated_independent_series_give_no_false_edge(generator):
    """Independent autocorrelated series (history 1, one segment): the share of p <= 0.05 is at most 0.05 and BH at
    fdr 0.01 selects no pair. The chi-square at N selected most pairs of the sigmoid trends."""
    rng = np.random.default_rng(11)
    x = {'sigmoid': lambda: sigmoid(rng, 24, 300), 'random_walk': lambda: np.cumsum(rng.normal(size=(24, 1000)), 1),
         'ar095': lambda: ar(rng, 24, 300, 0.95)}[generator]()
    p = gaussian_te.compute(x.astype(np.float32), np.arange(24), [])['p_value'][~np.eye(24, dtype=bool)]
    assert np.mean(p <= 0.05) <= 0.05 and bh_count(p) == 0


def test_a_sinusoid_takes_no_edge_and_the_planted_couplings_stay():
    """200 AR(0.5) variables with 20 planted couplings x[b, t] += 0.3 x[a, t - 1] and a sinusoid without noise of
    period 400 at index 200, T 2,000: BH at fdr 0.01 selects the planted pairs and no pair into the sinusoid."""
    rng = np.random.default_rng(1)
    n, T = 200, 2000
    x = np.zeros((n, T))
    e = rng.normal(size=(n, T))
    a = rng.integers(0, n, 20)
    b = (a + 1 + rng.integers(0, n - 1, 20)) % n
    for t in range(1, T):
        x[:, t] = 0.5 * x[:, t - 1] + e[:, t]
        np.add.at(x[:, t], b, 0.3 * x[a, t - 1])
    x = np.vstack([x, np.sin(2 * np.pi * np.arange(T) / 400.0)[None]])
    p = gaussian_te.compute(x.astype(np.float32), np.arange(n + 1), [])['p_value']
    mask = ~np.eye(n + 1, dtype=bool)
    k = bh_count(p[mask])
    threshold = np.sort(p[mask])[k - 1]
    edges = mask & (p <= threshold)
    assert not edges[:, n].any()
    assert sum(edges[i, j] for i, j in set(zip(a.tolist(), b.tolist()))) >= 18


def test_without_conditions_the_heavy_tail_rule_reads_the_values(monkeypatch):
    """Without conditions both roles take tail_factor of the values: the pairs above the bound are those of the
    one-vector rule (raw counts, tau 1 and 2, three segments)."""
    rng = np.random.default_rng(3)
    for kw in ({}, {'tau': 2}, {'segments': np.array([0, 300, 600])}):
        x = counts(rng, 24, 900).astype(np.float32)
        src = np.arange(24)
        with_rule = gaussian_te.compute(x, src, [], **kw)
        with monkeypatch.context() as patch:
            patch.setattr(gaussian_te, 'HEAVY_TAIL_BOUND', float('inf'))
            without = gaussian_te.compute(x, src, [], **kw)
        above = (with_rule['p_value'] >= 1.0) & (without['p_value'] < 1.0)
        starts = gaussian_te.segment_starts(kw.get('segments'), 900)
        factor = gaussian_te.tail_factor(x, starts, True)
        n_samples = with_rule['n_samples']
        b = gaussian_te.heavy_tail_bound(factor, src, n_samples, gaussian_te.HEAVY_TAIL_FDR)
        expected = factor[:, None] * factor[None, :] > b * n_samples
        expected[src, src] = False
        assert np.array_equal(above, expected & (without['p_value'] < 1.0)) and with_rule['pairs_above_bound'] > 0


def test_the_bound_of_two_vectors_with_one_vector_is_the_bound_of_one_vector():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = np.where(rng.uniform(size=50) < 0.3, 0.0, np.exp(rng.normal(0, 2, 50)))
        src = np.sort(rng.choice(50, 20, replace=False))
        one = gaussian_te.heavy_tail_bound(a, src, 300, 0.01)
        two = gaussian_te.heavy_tail_bound(a, src, 300, 0.01, a.copy())
        assert one == two
        assert list(map(lambda v: v[2].tolist(), gaussian_te.heavy_tail_blocks(a, src, 300, one))) == \
            list(map(lambda v: v[2].tolist(), gaussian_te.heavy_tail_blocks(a, src, 300, one, a.copy())))


def test_with_conditions_the_heavy_tail_rule_reads_the_series_given_the_conditions():
    """Raw counts with a white condition: the factor of a variable in the source role is that of y(t) given the
    conditions, in the target role that of x(t + tau) given the conditions (higher than the factors of the values,
    which the Gaussian condition lowers), so most pairs of the heavy-tailed counts are above the bound and BH
    selects none."""
    rng = np.random.default_rng(7)
    T = 1000
    c = rng.normal(size=(1, T))
    x = (counts(rng, 24, T) + rng.uniform(0.5, 1.5, (24, 1)) * c).astype(np.float32)
    src = np.arange(24)
    res = gaussian_te.compute(x, src, [], conditions=c)
    starts = np.zeros(1, dtype=np.int64)
    source, target = gaussian_te.heavy_tail_factors_of(x, c, starts, True, False, src, tau=1, history=1,
                                                       history_step=1, lags=(0,))
    lead_t = np.arange(0, T - 1)
    xs = REF._standardize(x.astype(np.float64), [(0, T)])
    cs = REF._standardize(c, [(0, T)])
    cond = np.vstack([cs[:, lead_t + 1], cs[:, lead_t]])
    target_ref = gaussian_te.tail_factor(REF._residual(xs[:, lead_t + 1], cond), starts, True)
    source_ref = gaussian_te.tail_factor(REF._residual(xs[:, lead_t], cond), starts, True)
    np.testing.assert_allclose(target, target_ref, rtol=1e-9)
    np.testing.assert_allclose(source, source_ref, rtol=1e-9)
    values = gaussian_te.tail_factor(x, starts, True)
    assert np.median(target) > 2 * np.median(values)
    assert res['pairs_above_bound'] > 0.8 * 24 * 23 and bh_count(res['p_value'][~np.eye(24, dtype=bool)]) == 0


@GPU
def test_the_surrogate_test_takes_the_factors_of_compute():
    """With conditions the bound of the surrogate test is that of the two factor vectors of compute()."""
    rng = np.random.default_rng(8)
    T = 600
    c = rng.normal(size=T)
    x = (counts(rng, 20, T) + rng.uniform(0.5, 1.5, (20, 1)) * c[None]).astype(np.float32)
    names = np.array([f'g{i}' for i in range(20)])
    engine = _TransferEntropyEngine(data=x, variable_names=names, devices=[0])
    net = engine.infer_network('surrogate_test', density='gaussian', outputs=('edges', 'statistics'), n_surrogates=20,
                               conditions=c)
    source, target = gaussian_te.heavy_tail_factors_of(x, c[None], np.zeros(1, dtype=np.int64), True, False,
                                                       np.arange(20), tau=1, history=1, history_step=1, lags=(0,))
    bound = gaussian_te.heavy_tail_bound(source, np.arange(20), net.plan['n_samples'], 0.01, target)
    assert net.plan['heavy_tail_bound'] == bound
    assert bound != gaussian_te.heavy_tail_bound(gaussian_te.tail_factor(x, np.zeros(1, dtype=np.int64), True),
                                                 np.arange(20), net.plan['n_samples'], 0.01)


@GPU
def test_launches_and_blocks_of_the_gpu_pair_values_keep_the_bits(monkeypatch):
    """A small memory bound splits the periodograms into launches of few rows, stages them on the host and takes one
    source row at a time: the same p-values bit for bit."""
    x, kw = dataset('combined')
    x = x.astype(np.float32)
    src = np.arange(x.shape[0])
    ref = gaussian_te.compute(x, src, [0], **kw)
    monkeypatch.setattr(gaussian_te, 'ANALYTIC_SHARE', 1e5 / gaussian_te.device_bound(0))
    small = gaussian_te.compute(x, src, [0], **kw)
    assert np.array_equal(small['p_value'], ref['p_value']) and np.array_equal(small['te_bits'], ref['te_bits'])


def test_cpu_threads_keep_the_bits():
    """The series, the periodograms and the pair values do not depend on the CPU thread count."""
    x, kw = dataset('combined')
    src = np.arange(x.shape[0])
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = gaussian_te.compute(x, src, [], **kw)
        torch.set_num_threads(max(2, threads))
        many = gaussian_te.compute(x, src, [], **kw)
    finally:
        torch.set_num_threads(threads)
    assert np.array_equal(one['p_value'], many['p_value'])


def _series_rows(monkeypatch):
    """Records the variables of every native series call of the step (targets of the range and source rows)."""
    rows = []
    inner = gaussian_te._series_call

    def recorded(*args, **kw):
        out = inner(*args, **kw)
        rows.append(int(out[0].shape[0]) + int(out[1].shape[0]) + int(out[3].shape[0]))
        return out
    monkeypatch.setattr(gaussian_te, '_series_call', recorded)
    return rows


def _block_rules_only(monkeypatch):
    """The blocks of the given host bound on a GPU without the refusal of a bound below the smallest blocks (tested in
    test_gaussian_te.py), so that a test of the block rules sees the bound it sets."""
    monkeypatch.setattr(gaussian_te, 'check_analytic_host', lambda *args, **kwargs: None)


def _small_bounds(monkeypatch):
    """Blocks of one row, the source periodograms made again for every block of targets."""
    _block_rules_only(monkeypatch)
    # Supply a known budget even where /proc/meminfo is unavailable.
    monkeypatch.setattr('tenex._memory_plan.host_room', lambda: 8 << 30)
    monkeypatch.setattr(gaussian_te, 'ANALYTIC_HOST_SHARE', 1e-12)
    if CUDA:
        monkeypatch.setattr(gaussian_te, 'ANALYTIC_SHARE', 2e5 / gaussian_te.device_bound(0))


@pytest.mark.parametrize('name', ['combined', 'counts_conditions', 'unequal_segments'])
def test_the_p_value_step_runs_in_blocks_of_rows_with_the_bits_of_one_block(name, monkeypatch):
    """The analytic p-values and the factors of the heavy-tail rule are made in blocks of variables within the host
    bound (one row a block here, the source periodograms made again for every block of targets): the p-values of the
    call bit for bit, and no series call holds more than two rows."""
    x, kw = dataset(name)
    x = x.astype(np.float32)
    src = np.arange(x.shape[0])
    ref = gaussian_te.compute(x, src, [], **kw)
    with monkeypatch.context() as patch:
        _small_bounds(patch)
        rows = _series_rows(patch)
        small = gaussian_te.compute(x, src, [], **kw)
    assert np.array_equal(small['p_value'], ref['p_value']) and small['pairs_above_bound'] == ref['pairs_above_bound']
    assert rows and max(rows) <= 2
    c = kw.get('conditions')
    if c is not None:
        starts = gaussian_te.segment_starts(kw.get('segments'), x.shape[1])
        lags = gaussian_te.source_lag_tuple(kw.get('source_lags'))
        args = (x, c, starts, True, False, src)
        opts = dict(tau=kw.get('tau', 1), history=kw.get('history', 1), history_step=1, lags=lags)
        whole = gaussian_te.heavy_tail_factors(x, starts, True, False, src, gaussian_te.analytic_series(
            *args, condition_series=True, **opts))
        with monkeypatch.context() as patch:
            _small_bounds(patch)
            blocks = gaussian_te.heavy_tail_factors_of(*args, **opts)
        assert all(np.array_equal(a, b) for a, b in zip(whole, blocks))


@GPU
@pytest.mark.parametrize('route', [dict(), dict(outputs=('te', 'p_values')), dict(sample_major=True)])
def test_the_gpu_p_value_step_runs_in_blocks_of_rows_with_the_bits_of_one_block(route, monkeypatch):
    """The same on the GPU: blocks of one target, the source periodograms neither on the device nor on the host."""
    x, kw = dataset('combined')
    x = x.astype(np.float32)
    if route.get('sample_major'):
        x = np.ascontiguousarray(x.T)
    src = np.arange(16)
    ref = gaussian_te.compute(x, src, [0], **route, **kw)
    with monkeypatch.context() as patch:
        _small_bounds(patch)
        rows = _series_rows(patch)
        small = gaussian_te.compute(x, src, [0], **route, **kw)
    assert np.array_equal(np.asarray(small['p_value']), np.asarray(ref['p_value']))
    assert rows and max(rows) <= 2


def test_the_host_bound_of_the_p_value_step_reads_the_available_memory(monkeypatch):
    """The available host memory (MemAvailable or the room of a cgroup limit), a fixed size when it is unknown: the
    bound of the blocks of the step."""
    from tenex.inference import surrogate_testing
    monkeypatch.setattr(surrogate_testing, '_available_host_bytes', lambda: 8 << 30)
    assert gaussian_te.analytic_host_bound() == 8 << 30
    monkeypatch.setattr(surrogate_testing, '_available_host_bytes', lambda: None)
    assert gaussian_te.analytic_host_bound() == gaussian_te.ANALYTIC_HOST_UNKNOWN
    monkeypatch.setattr(surrogate_testing, '_available_host_bytes', lambda: 0)      # a cgroup at its limit: no room
    assert gaussian_te.analytic_host_bound() == 0


def _pair_blocks(monkeypatch, store):
    """Records the shapes of the copies of r (source rows x targets) of the pair blocks and where they lie."""
    inner = gaussian_te._rows_of

    def recorded(array, rows, g0, g1):
        out = inner(array, rows, g0, g1)
        store.append((len(rows), g1 - g0, out.device.type))
        return out
    monkeypatch.setattr(gaussian_te, '_rows_of', recorded)


@pytest.mark.parametrize('route', ['cpu', 'gpu'])
def test_the_pair_blocks_stay_within_the_host_bound(route, monkeypatch):
    """Many sources and short series: the host copies of r, the codes and the p-values of a pair block stay within the
    host bound on every route (the GPU routes sized them by the device bound only: 600 sources x 8 targets), with the
    bits of one block."""
    if route == 'gpu' and not CUDA:
        pytest.skip('needs a CUDA device')
    x = np.random.default_rng(6).normal(size=(600, 60)).astype(np.float32)
    src = np.arange(600)
    devices = [0] if route == 'gpu' else []
    ref = gaussian_te.compute(x, src, devices)
    N, L, K, Ks = gaussian_te.analytic_geometry([59], 0)
    host = 8 * (N * 8 + 2 * (K + Ks) * 8 + 24)                    # the series of 8 targets with their pairs
    monkeypatch.setattr(gaussian_te, 'analytic_host_bound', lambda: host)
    _block_rules_only(monkeypatch)
    blocks = []
    _pair_blocks(monkeypatch, blocks)
    small = gaussian_te.compute(x, src, devices)
    assert np.array_equal(small['p_value'], ref['p_value'])
    host_pairs = [a * b for a, b, kind in blocks if kind == 'cpu']
    assert host_pairs and max(host_pairs) * 24 <= host


@pytest.mark.parametrize('route', ['cpu', 'gpu'])
def test_the_source_periodograms_that_fit_are_kept_and_the_others_made_once_for_each_block(route, monkeypatch):
    """When the source periodograms do not all fit: on the CPU none is kept (a larger block of targets makes fewer
    rows again than a part of the rows kept), on a GPU whose device holds none of them the host keeps those that fit
    besides one block of targets and one source row made again; the others are made again for every block of
    targets: the rows made are kept + (sources - kept) x blocks of targets, with the bits of one block."""
    if route == 'gpu' and not CUDA:
        pytest.skip('needs a CUDA device')
    x, kw = dataset('white')
    x = x.astype(np.float32)
    src = np.arange(16)
    devices = [0] if route == 'gpu' else []
    ref = gaussian_te.compute(x, src, devices, **kw)
    N, L, K, Ks = gaussian_te.analytic_geometry([x.shape[1] - 1], 0)
    row = (K + Ks) * 8
    host = 2 * row * 6                                            # 12 rows: not all 16 sources
    monkeypatch.setattr(gaussian_te, 'analytic_host_bound', lambda: host)
    _block_rules_only(monkeypatch)
    if route == 'gpu':                                            # the device holds no source row
        monkeypatch.setattr(gaussian_te, 'ANALYTIC_SHARE', 2e4 / gaussian_te.device_bound(0))
    made = []
    inner = gaussian_te._series_call

    def recorded(*args, **options):
        out = inner(*args, **options)
        if options.get('target_end') == 0:
            made.append(int(out[1].shape[0]))
        return out
    monkeypatch.setattr(gaussian_te, '_series_call', recorded)
    small = gaussian_te.compute(x, src, devices, **kw)
    assert np.array_equal(small['p_value'], ref['p_value'])
    if route == 'cpu':
        kept = 0
        tb = (host - (N * 8 + 2 * row)) // (N * 8 + 2 * row + 24)
    else:                                                         # one target a block on the device
        kept = (host - N * 8 - N * 8 - 24) // row
        tb = 1
    assert 0 <= kept < 16 and tb >= 1
    blocks = -(-x.shape[0] // tb)
    assert sum(made) == kept + (16 - kept) * blocks               # the kept rows once, the others once a block


def _step_device_peak(monkeypatch, record):
    """Wraps analytic_stream: the device peak of the step above its start and its bound (ANALYTIC_SHARE of
    device_bound) at the start."""
    inner = gaussian_te.analytic_stream

    def measured(*args, **options):
        d = int(args[11][0])
        torch.cuda.synchronize(d)
        record['bound'] = gaussian_te.ANALYTIC_SHARE * gaussian_te.device_bound(d, args[12])
        start = torch.cuda.memory_allocated(d)
        torch.cuda.reset_peak_memory_stats(d)
        out = inner(*args, **options)
        record['peak'] = torch.cuda.max_memory_allocated(d) - start
        return out
    monkeypatch.setattr(gaussian_te, 'analytic_stream', measured)


@GPU
def test_the_step_keeps_its_device_memory_within_its_bound(monkeypatch):
    """The source periodograms kept on the device (half of the bound of the step), a block of targets (a quarter) and
    a block of rows made again with the work space of the launches that make them: the blocks count that work space
    and the tables of a launch, and the kept periodograms are made straight into their store, so the step stays
    within its bound, with the bits of one block."""
    x = np.random.default_rng(8).normal(size=(500, 3001)).astype(np.float32)
    src = np.arange(500)
    ref = gaussian_te.compute(x, src, [0])
    N, L, K, Ks = gaussian_te.analytic_geometry([3000], 0)
    row = (K + Ks) * 8
    monkeypatch.setattr(gaussian_te, 'analytic_host_bound', lambda: 2 * row * 200)     # the host keeps 200 rows
    _block_rules_only(monkeypatch)
    monkeypatch.setattr(gaussian_te, 'ANALYTIC_SHARE', 2e7 / gaussian_te.device_bound(0))   # a bound of 20 MB
    record = {}
    _step_device_peak(monkeypatch, record)
    small = gaussian_te.compute(x, src, [0])
    assert np.array_equal(small['p_value'], ref['p_value'])
    assert int((record['bound'] // 2) // row) > 200                 # the device keeps more rows than the host
    assert record['peak'] <= record['bound'], (record['peak'], record['bound'])


@GPU
@pytest.mark.parametrize('bound', [2e7, 4e7])
def test_the_step_stays_within_its_bound_from_an_empty_cache(monkeypatch, bound):
    """The device plan of the step counts the bytes that the PyTorch allocator adds to each tensor (a block of a new
    segment keeps the rest of the segment when it is 1 MiB or less): starting from an empty cache the step stays
    within its bound (20 MB: the bytes of every source row on the device and of the blocks would take every byte;
    40 MB: every source row kept on the device), with the bits of one block."""
    x = np.random.default_rng(8).normal(size=(500, 3001)).astype(np.float32)
    src = np.arange(500)
    ref = gaussian_te.compute(x, src, [0])
    N, L, K, Ks = gaussian_te.analytic_geometry([3000], 0)
    row = (K + Ks) * 8
    monkeypatch.setattr(gaussian_te, 'analytic_host_bound', lambda: 2 * row * 200)     # the host keeps 200 rows
    _block_rules_only(monkeypatch)
    monkeypatch.setattr(gaussian_te, 'ANALYTIC_SHARE', bound / gaussian_te.device_bound(0))
    record = {}
    inner = gaussian_te.analytic_stream

    def from_an_empty_cache(*args, **options):
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        stores = []
        empty = torch.empty

        def recorded(*shape, **kw):
            out = empty(*shape, **kw)
            stores.append((tuple(out.shape), out.is_cuda))
            return out
        with monkeypatch.context() as patch:
            patch.setattr(torch, 'empty', recorded)
            out = inner(*args, **options)
        record['stores'] = stores
        return out
    monkeypatch.setattr(gaussian_te, 'analytic_stream', from_an_empty_cache)
    _step_device_peak(monkeypatch, record)
    small = gaussian_te.compute(x, src, [0])
    assert np.array_equal(small['p_value'], ref['p_value'])
    if bound == 4e7:
        assert record['stores'][0] == ((K, len(src)), True)          # every source row kept on the device
    assert record['peak'] <= record['bound'], (record['peak'], record['bound'])


@GPU
def test_the_fill_of_a_host_store_stays_within_the_host_bound(monkeypatch):
    """On a GPU route with the kept periodograms on the host, a block of source rows made for the store holds their
    series and the host copy of the periodograms of a launch: the blocks count both within the host bound left by the
    store, with the bits of one block."""
    x, kw = dataset('white')
    x = x.astype(np.float32)
    src = np.arange(16)
    ref = gaussian_te.compute(x, src, [0], **kw)
    N, L, K, Ks = gaussian_te.analytic_geometry([x.shape[1] - 1], 0)
    row = (K + Ks) * 8
    host = row * 12                                               # the host keeps fewer than the 16 source rows
    monkeypatch.setattr(gaussian_te, 'analytic_host_bound', lambda: host)
    _block_rules_only(monkeypatch)
    monkeypatch.setattr(gaussian_te, 'ANALYTIC_SHARE', 2e4 / gaussian_te.device_bound(0))  # the device keeps none
    fill, targets = [], []
    inner = gaussian_te._series_call

    def recorded(*args, **options):
        out = inner(*args, **options)
        if options.get('target_end') == 0 and options.get('residuals') is False and not targets:
            fill.append(int(out[1].shape[0]))
        elif options.get('target_end') != 0:
            targets.append(1)
        return out
    monkeypatch.setattr(gaussian_te, '_series_call', recorded)
    small = gaussian_te.compute(x, src, [0], **kw)
    assert np.array_equal(small['p_value'], ref['p_value'])
    kept = (host - N * 8 - N * 8 - 24) // row                     # besides one target and one source row made again
    assert 0 < kept < 16 and sum(fill) >= kept
    assert max(fill) * (N * 8 + row) + kept * row <= host, (fill, N, row, host)

def _tail_60_digits(Q, df, m):
    """The upper tail of F(m, df) at Q / m, I_x(df / 2, m / 2) with x = df / (df + Q), at 60 digits: the regularized
    incomplete beta function of mpmath (betainc), independent of the continued fraction of the native code."""
    import mpmath as mp
    with mp.workdps(60):
        df_mp = mp.mpf(float(df))
        x = df_mp / (df_mp + mp.mpf(float(Q)))
        return float(mp.betainc(df_mp / 2, mp.mpf(m) / 2, 0, x, regularized=True))


TAIL_ERROR_FLOOR = 1e-13


def tail_error_bound(df):
    """The relative error bound of the tail: 1e-13 + df 2^-52. Near the switch point x = (a + 1) / (a + b + 2) the
    fraction cancels to about 1 / a, so its rounding error grows with df; 0.64 of this bound measured against 60-digit
    values over 1,395,360 points (m 1 to 4, df 1 to 1e8, Q 1e-12 to 1e6 and 1e300, Q on both sides of the switch)."""
    return TAIL_ERROR_FLOOR + np.asarray(df) * 2.0 ** -52


def test_tail_is_within_its_bound_of_60_digit_values():
    """The tail of the p-values against 60-digit values (mpmath) for one to four source lags, df from 1 to 2e6 and
    p-values from 1 down to 2^-149: within tail_error_bound(df) relative (0.18 of it at most on these 480 points)."""
    pytest.importorskip('mpmath')
    module = gaussian_te._module(False)
    rng = np.random.default_rng(12)
    for m in (1, 2, 3, 4):
        df = np.concatenate([[1.0, 2.0, 1.98e6, 2e6], np.exp(rng.uniform(0.0, np.log(2e6), 16))])
        Q = np.exp(rng.uniform(np.log(1e-6), np.log(4000.0), len(df) * 6))
        df = np.repeat(df, 6)
        p, _ = (v.numpy() for v in module.bartlett_tail(torch.from_numpy(Q), torch.from_numpy(df), m))
        exact = np.array([min(1.0, max(gaussian_te.SMALLEST_P_VALUE, _tail_60_digits(q, d, m)))
                          for q, d in zip(Q, df)])
        assert np.all(np.abs(p - exact) / exact < tail_error_bound(df)), m


def test_the_fraction_of_two_and_four_lags_ends_at_its_zero_term():
    """For m = 2 and 4 (b = 1 and 2) the term c_(2b) of the fraction of I_x(df / 2, m / 2) is zero, so on the side
    where x < (a + 1) / (a + b + 2) the fraction ends after 2b terms, and the tail is the closed form
    I_x(a, 1) = x^a and I_x(a, 2) = x^a (1 + a (1 - x)) (40-digit values), within tail_error_bound(df) relative for df
    from 1 to 2e6 (0.14 of it at most on these 800 points)."""
    mp = pytest.importorskip('mpmath')
    module = gaussian_te._module(False)
    rng = np.random.default_rng(23)
    df = np.concatenate([[1.0, 2.0, 3.0, 1.98e6, 2e6], np.exp(rng.uniform(0.0, np.log(2e6), 395))])
    Q = np.exp(rng.uniform(np.log(1e-6), np.log(4000.0), len(df)))
    for m in (2, 4):
        p, it = (v.numpy() for v in module.bartlett_tail(torch.from_numpy(Q), torch.from_numpy(df), m))
        exact = []
        with mp.workdps(40):
            for q, d in zip(Q, df):
                a, x = mp.mpf(float(d)) / 2, mp.mpf(float(d)) / (mp.mpf(float(d)) + mp.mpf(float(q)))
                value = x ** a if m == 2 else x ** a * (1 + a * (1 - x))
                exact.append(min(1.0, max(gaussian_te.SMALLEST_P_VALUE, float(value))))
        exact = np.array(exact)
        assert np.all(np.abs(p - exact) / exact < tail_error_bound(df)), m
        direct = df / (df + Q) < (0.5 * df + 1.0) / (0.5 * df + 0.5 * m + 2.0)
        assert direct.any() and (~direct).any() and it[direct].max() <= m, m
