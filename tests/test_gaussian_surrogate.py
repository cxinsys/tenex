from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""infer_network('surrogate_test', density='gaussian'): shift surrogates of the source for the Gaussian TE."""
import os

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import gaussian_te
from tenex.inference import gaussian_surrogate as gs
from tenex.inference.surrogate_testing import _pooled_p_values
from tenex.inference.surrogate_testing import _TAIL_CELLS
from tenex.inference.surrogate_testing import _tail_p_values

CUDA = torch.cuda.is_available()
GPU = pytest.mark.skipif(not CUDA, reason='needs a CUDA device')
MULTI = pytest.mark.skipif(not CUDA or torch.cuda.device_count() < 2, reason='needs two GPUs')
# the tests of the kernels run with few surrogates on purpose (the warning has its own test)
pytestmark = pytest.mark.filterwarnings('ignore:n_surrogates=[0-9]+ is few for:UserWarning')

M0, M1, W0, W1, MASK = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85, 0xFFFFFFFF


# ---------------------------------------------------------------- reference
def philox_output(key, subsequence, j=0):
    """Output j of the Philox4x32-10 stream (tenex/csrc/philox4x32.h): word j % 4 of the block at counter
    (j // 4, 0, subsequence), key, for an array of subsequences."""
    sub = np.asarray(subsequence, dtype=np.uint64)
    block = np.uint64(j // 4)
    c0, c1 = np.full_like(sub, block & np.uint64(MASK)), np.full_like(sub, block >> np.uint64(32))
    c2, c3 = sub & MASK, sub >> np.uint64(32)
    k0, k1 = np.uint64(key & MASK), np.uint64((key >> 32) & MASK)
    for _ in range(10):
        p0, p1 = np.uint64(M0) * c0, np.uint64(M1) * c2
        c0, c1, c2, c3 = ((p1 >> np.uint64(32)) ^ c1 ^ k0) & MASK, p1 & MASK, ((p0 >> np.uint64(32)) ^ c3 ^ k1) & MASK, \
            p0 & MASK
        k0, k1 = (k0 + np.uint64(W0)) & MASK, (k1 + np.uint64(W1)) & MASK
    return (c0, c1, c2, c3)[j % 4]


def philox_first(key, subsequence):
    """First 32-bit output of Philox4x32-10 (counter (0, 0, subsequence), key) for an array of subsequences."""
    return philox_output(key, subsequence, 0)


def offset_range(L, method):
    lo = max(1, int(np.ceil(0.1 * L)))
    if method == 'mirror':
        return lo, max(lo, min(2 * L - 1, int(np.floor(1.9 * L))))
    hi = min(L - 1, int(np.floor(0.9 * L)))
    return (lo, hi) if hi >= lo else (1, max(1, L - 1))


def reference_offsets(n, src, seed, s, lengths, method, pair_len=0):
    """(len(src), segments) offsets of surrogate s: with one segment the range of the segment from the first output;
    with several the first draw j whose offsets (output j mod the offsets of each segment) leave a segment of at least
    pair_len samples at its guard or more (offset_range)."""
    key = gs.surrogate_key(seed, s)
    src = np.asarray(src, dtype=np.uint64)
    if len(lengths) == 1:
        lo, hi = offset_range(int(lengths[0]), method)
        return (lo + (philox_first(key, src) % np.uint64(hi - lo + 1)).astype(np.int64))[:, None]
    counts = [2 * int(L) if method == 'mirror' else int(L) for L in lengths]
    out = np.empty((len(src), len(lengths)), dtype=np.int64)
    for i, v in enumerate(src):
        j = 0
        while True:
            taken = False
            for g, L in enumerate(lengths):
                if L < pair_len:
                    continue
                lo, hi = offset_range(int(L), method)
                o = int(philox_output(key, np.uint64(g) * np.uint64(n) + v, j)) % counts[g]
                taken = taken or lo <= o <= hi
            if taken:
                break
            j += 1
        out[i] = [int(philox_output(key, np.uint64(g) * np.uint64(n) + v, j)) % counts[g] for g in range(len(lengths))]
    return out


def reference_rows(x, src, seed, n_surrogates, starts, method, standardize):
    """Surrogate rows (len(src) * S, T): row i * S + s is source src[i] in surrogate s."""
    n, T = x.shape
    ends = np.append(starts[1:], T)
    lengths = np.asarray(ends) - np.asarray(starts)
    out = np.empty((len(src) * n_surrogates, T))
    for s in range(n_surrogates):
        offsets = reference_offsets(n, src, seed, s, lengths, method)
        for g, (a, b) in enumerate(zip(starts, ends)):
            L = b - a
            off = offsets[:, g]
            t = np.arange(L)
            for i, v in enumerate(src):
                if method == 'mirror':
                    p = (t + off[i]) % (2 * L)
                    p = np.where(p < L, p, 2 * L - 1 - p)
                else:
                    p = (t + off[i]) % L
                seg = x[v, a:b].astype(np.float64)[p]
                if standardize:
                    sd = seg.std()
                    seg = (seg - seg.mean()) / sd if sd > 0 else np.zeros(L)
                out[i * n_surrogates + s, a:b] = seg
    return out


def reference_surrogate_te(x, src, seed, S, starts, method='mirror', standardize=True, conditions=None, **kw):
    """(len(src), n, S) surrogate TE from the CPU Gaussian TE of the data with the surrogate rows appended as
    sources: the TE of compute(density='gaussian') with the source series replaced."""
    n, T = x.shape
    rows = reference_rows(x, src, seed, S, starts, method, standardize)
    aug = np.vstack([x.astype(np.float64), rows])
    out = gaussian_te.compute(aug, np.arange(n, n + len(rows)), torch.device('cpu'), segments=starts,
                              conditions=conditions, segment_standardize=standardize, **kw)
    return out['te_bits'][:, :n].reshape(len(src), S, n).transpose(0, 2, 1)


def unit_values(x, src, S, seed, starts, path='crt', method='mirror', standardize=True, conditions=None,
                sample_major=False, shift_targets=False, **kw):
    """(len(src), n, S) surrogate TE of the native units."""
    n, T = x.shape
    inputs = dict(data=np.ascontiguousarray(x.T) if sample_major else x, sample_major=sample_major, src_idx=src,
                  segments=starts, conditions=conditions, tau=kw.get('tau', 1), history=kw.get('history', 1),
                  history_step=kw.get('history_step', 1), source_lags=kw.get('source_lags'),
                  segment_standardize=standardize)
    run = gs._Run(inputs, dict(n_surrogates=S, seed=seed, shuffle_method=method, min_distinct=3), path, [0],
                  np.zeros((len(src), n), np.float32), shift_targets=shift_targets)
    dev = gs._Device(run.module, 0, run.cond, run.geometry, torch.from_numpy(run.host_rows(None, index=run.src)))
    dev.data = None
    out = np.zeros((len(src), n, S), np.float32)
    for j0, j1 in run.blocks:
        for _, i0, i1, store in run.block_stores(dev, j0, j1):
            out[i0:i1, j0:j1] = store.reshape(i1 - i0, j1 - j0, S).cpu().numpy()
    return out


def reference_shifted_targets(x, src, seed, S, starts, method='mirror', **kw):
    """(len(src), n, S): every variable replaced by its surrogate series in surrogate s (the TE of compute() on the
    data of surrogate s, the convention of the histogram surrogate test)."""
    n, T = x.shape
    out = np.empty((len(src), n, S))
    for s in range(S):
        data = np.vstack([reference_rows(x, [v], seed, s + 1, starts, method, True)[s] for v in range(n)])
        r = gaussian_te.compute(data, np.asarray(src), torch.device('cpu'), segments=starts, **kw)
        out[:, :, s] = r['te_bits']
    return out


def reference_block_shift(x, src, seed, S, starts, cond, method='mirror', **kw):
    """(len(src), n, S): every variable replaced by its surrogate series in surrogate s and the conditions of each
    target read at the offsets of the target, standardized again within the segments (the block shift)."""
    n, T = x.shape
    out = np.empty((len(src), n, S))
    for s in range(S):
        data = np.vstack([reference_rows(x, [v], seed, s + 1, starts, method, True)[s] for v in range(n)])
        for j in range(n):
            cj = []
            for c in cond:
                xc = x.astype(np.float64).copy()
                xc[j] = c                                   # condition c at the offsets of variable j
                cj.append(reference_rows(xc, [j], seed, s + 1, starts, method, True)[s])
            r = gaussian_te.compute(data, np.asarray(src), torch.device('cpu'), segments=starts,
                                    conditions=np.vstack(cj), **kw)
            out[:, j, s] = r['te_bits'][:, j]
    return out


def make_data(seed=0, n=14, T=600):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T))
    e = rng.normal(size=(n, T))
    for t in range(1, T):
        x[:, t] = 0.6 * x[:, t - 1] + e[:, t]
    x[1, 1:] += 0.6 * x[0, :-1]                     # x0 -> x1
    x[5] = np.maximum(x[5] - 1.0, 0.0)              # a sparse row
    return x.astype(np.float32)


def names_of(n):
    return np.array([f'g{i}' for i in range(n)])


def network(x, devices=(0,), **kw):
    kw.setdefault('n_surrogates', 40)
    kw.setdefault('gemm_path', 'int8')
    outputs = ('edges', 'statistics', 'te') if kw.pop('outputs_te', False) else ('edges', 'statistics')
    engine = _TransferEntropyEngine(x, names_of(x.shape[0] if x.ndim == 2 else x.shape[-1]),
                                       sources=kw.pop('sources', None), devices=list(devices))
    return engine.infer_network('surrogate_test', density='gaussian', outputs=outputs, **kw)


def same(a, b):
    return all(np.array_equal(np.asarray(getattr(a, k)), np.asarray(getattr(b, k)))
               for k in ('p_values', 'effective_te', 'mean_surrogate_te', 'std_surrogate_te')) and \
        np.array_equal(a.grn.pairs, b.grn.pairs)


# ---------------------------------------------------------------- tests
@GPU
@pytest.mark.parametrize('method', ['mirror', 'circular'])
def test_offsets_are_the_randint_stream_of_the_key_for_one_segment(method):
    module = gs._module()
    dev = torch.device('cuda', 0)
    for n_vars, T in ((7, 459), (3281, 26022)):
        variables = torch.arange(n_vars, device=dev)
        for s in (0, 3):
            off = module.offsets(variables, torch.full((n_vars,), s, dtype=torch.int32, device=dev),
                                 torch.tensor([T], device=dev), n_vars, 42, gs.SHUFFLE_METHODS[method])
            gen = torch.Generator(device=dev)
            gen.manual_seed(gs.surrogate_key(42, s))
            lo, hi = offset_range(T, method)
            ref = torch.randint(lo, hi + 1, (n_vars,), device=dev, generator=gen)
            assert torch.equal(off[:, 0].long(), ref)


@GPU
@pytest.mark.parametrize('method', ['mirror', 'circular'])
def test_offsets_of_several_segments_follow_the_combination_guard(method):
    """Several segments: the first draw whose offsets leave a segment that holds a lag pair at its guard or more (the
    reference draws of reference_offsets); no combination has every such segment within its guard, and a segment
    without a lag pair (shorter than pair_len) does not count."""
    module = gs._module()
    dev = torch.device('cuda', 0)
    n_vars = 40
    lengths = [30, 30, 2, 17]
    seg_len = torch.tensor(lengths, device=dev)
    variables = torch.arange(n_vars, device=dev)
    for pair_len in (0, 3, 25):
        for s in range(6):
            off = module.offsets(variables, torch.full((n_vars,), s, dtype=torch.int32, device=dev), seg_len, n_vars,
                                 42, gs.SHUFFLE_METHODS[method], pair_len).cpu().numpy()
            ref = reference_offsets(n_vars, np.arange(n_vars), 42, s, lengths, method, pair_len)
            assert np.array_equal(off, ref), (pair_len, s)
            guarded = np.zeros(n_vars, dtype=bool)
            for g, L in enumerate(lengths):
                if L >= pair_len:
                    lo, hi = offset_range(L, method)
                    guarded |= (off[:, g] >= lo) & (off[:, g] <= hi)
            assert guarded.all()


@GPU
def test_combination_guard_takes_combinations_within_the_guard_of_one_segment():
    """Two segments of 30 (circular): 250 of the 875 allowed combinations (875 of 900) hold one segment within its
    guard; the guard of every segment would never draw them."""
    module = gs._module()
    dev = torch.device('cuda', 0)
    n_vars, S = 2000, 8
    var = torch.arange(n_vars, device=dev).repeat(S)
    surr = torch.repeat_interleave(torch.arange(S, dtype=torch.int32, device=dev), n_vars)
    off = module.offsets(var, surr, torch.tensor([30, 30], device=dev), n_vars, 3, gs.SHUFFLE_METHODS['circular'],
                         3).cpu().numpy()
    inside = (off >= 3) & (off <= 27)
    assert inside.any(axis=1).all()
    share = np.mean(~inside.all(axis=1))
    assert abs(share - 250 / 875) < 0.02, share


@GPU
@pytest.mark.parametrize('case', [
    dict(),
    dict(starts=[0, 150, 380]),
    dict(starts=[0, 200], method='circular'),
    dict(starts=[0, 300], history=3, history_step=2),
    dict(tau=2),
    dict(starts=[0, 290], source_lags=[0, 2]),
    dict(source_lags=[1, 3, 4]),
    dict(starts=[0, 310], conditions=1),
    dict(conditions=2, history=2),
    dict(starts=[0, 300], standardize=False),
    dict(starts=[0, 280], sample_major=True),
])
@pytest.mark.parametrize('path', ['crt', 'dgemm'])
def test_surrogate_te_equals_the_te_with_the_source_replaced(case, path):
    x = make_data()
    n, T = x.shape
    src = np.array([0, 3, 5, 13])
    case = dict(case)
    starts = np.array(case.pop('starts', [0]))
    method = case.pop('method', 'mirror')
    standardize = case.pop('standardize', True)
    sample_major = case.pop('sample_major', False)
    m = case.pop('conditions', 0)
    cond = np.random.default_rng(9).normal(size=(m, T)) if m else None
    S, seed = 6, 17
    got = unit_values(x, src, S, seed, starts, path, method, standardize, cond, sample_major, **case)
    ref = reference_surrogate_te(x, src, seed, S, starts, method, standardize, cond, **case)
    tested = np.ones((len(src), n), bool)
    tested[np.arange(len(src)), src] = False
    np.testing.assert_allclose(got[tested], ref[tested], rtol=2e-7, atol=1e-9)


@GPU
@pytest.mark.parametrize('case', [dict(), dict(starts=[0, 170, 400], history=2), dict(starts=[0, 300], source_lags=[0, 2]),
                                  dict(method='circular')])
@pytest.mark.parametrize('path', ['crt', 'dgemm'])
def test_shifted_targets_equal_the_te_of_the_shifted_data(case, path):
    x = make_data(7, n=11, T=600)
    n = x.shape[0]
    src = np.array([0, 4, 10])
    case = dict(case)
    starts = np.array(case.pop('starts', [0]))
    method = case.pop('method', 'mirror')
    got = unit_values(x, src, 4, 13, starts, path, method, shift_targets=True, **case)
    ref = reference_shifted_targets(x, src, 13, 4, starts, method, **case)
    tested = np.ones((len(src), n), bool)
    tested[np.arange(len(src)), src] = False
    np.testing.assert_allclose(got[tested], ref[tested], rtol=2e-7, atol=1e-9)


@GPU
@pytest.mark.parametrize('case', [dict(), dict(conditions=2, history=2), dict(source_lags=[0, 2]),
                                  dict(method='circular'), dict(starts=[0, 170, 400]),
                                  dict(starts=[0, 300], conditions=2, source_lags=[0, 1])])
@pytest.mark.parametrize('path', ['crt', 'dgemm'])
def test_block_shift_equals_the_te_of_the_shifted_targets_and_conditions(case, path):
    x = make_data(5, n=9, T=500)
    n, T = x.shape
    src = np.array([0, 4, 8])
    case = dict(case)
    starts = np.array(case.pop('starts', [0]))
    method = case.pop('method', 'mirror')
    m = case.pop('conditions', 1)
    cond = np.random.default_rng(3).normal(size=(m, T)).cumsum(1) * 0.1 + np.random.default_rng(4).normal(size=(m, T))
    got = unit_values(x, src, 3, 21, starts, path, method, conditions=cond, shift_targets=True, **case)
    ref = reference_block_shift(x, src, 21, 3, starts, cond, method, **case)
    tested = np.ones((len(src), n), bool)
    tested[np.arange(len(src)), src] = False
    np.testing.assert_allclose(got[tested], ref[tested], rtol=2e-7, atol=1e-9)


def tree_of(v):
    """Segment tree of the values v (leaves t[P + u], node i = t[2i] + t[2i + 1] by heap levels from the deepest)."""
    P = len(v)
    t = np.zeros(2 * P)
    t[P:] = v
    top = 0
    while (1 << (top + 1)) <= P - 1:
        top += 1
    for k in range(top, -1, -1):
        i = np.arange(1 << k, min(1 << (k + 1), P))
        t[i] = t[2 * i] + t[2 * i + 1]
    return t


def tree_sum(t, P, l, r):
    left, right = 0.0, []
    l, r = l + P, r + P
    while l < r:
        if l & 1:
            left += t[l]
            l += 1
        if r & 1:
            r -= 1
            right.append(t[r])
        l, r = l >> 1, r >> 1
    for x in reversed(right):
        left += x
    return left


def cyclic_sum(t, P, start, N):
    if start + N <= P:
        return tree_sum(t, P, start, start + N)
    return tree_sum(t, P, start, P) + tree_sum(t, P, 0, start + N - P)


def reference_moments(values, tb, kv, m, tau, step, lead, N, offsets, method):
    """The moments (tb, kw + kw (kw + 1) / 2) of a shifted block of one segment by their definition: range sums of the
    period sequences of its rows (values: (tb + m, T) series, targets then conditions; offsets (tb,))."""
    T = values.shape[1]
    seq = np.concatenate([values, values[:, ::-1]], axis=1) if method == 0 else values
    P = seq.shape[1]
    kw = kv + 2 * m
    delta = [tau] + [-(a - 1) * step for a in range(1, kv)] + [tau] * m + [0] * m
    out = np.zeros((tb, kw + kw * (kw + 1) // 2))
    for j in range(tb):
        src = [j] * kv + [tb + c for c in range(m)] * 2
        q = 0
        for a in range(kw):
            out[j, q] = cyclic_sum(tree_of(seq[src[a]]), P, (lead + delta[a] + int(offsets[j])) % P, N)
            q += 1
        for a in range(kw):
            for b in range(a, kw):
                prod = seq[src[a]] * np.roll(seq[src[b]], -(delta[b] - delta[a]))
                out[j, q] = cyclic_sum(tree_of(prod), P, (lead + delta[a] + int(offsets[j])) % P, N)
                q += 1
    return out


@GPU
@pytest.mark.parametrize('m', [0, 2])
def test_gathered_residues_and_moments_equal_those_of_the_rows(m):
    module = gs._module()
    gte = gaussian_te._module(True)
    dev = torch.device('cuda', 0)
    rng = np.random.default_rng(2)
    tb, T, kv, tau, step = 37, 700, 3, 1, 2
    raw = torch.as_tensor(rng.gamma(0.5, size=(tb, T)).astype(np.float32), device=dev)
    raw[3] = 0.0                                          # a constant series
    cond = torch.as_tensor(rng.normal(size=(m, T)), device=dev) if m else torch.zeros(0, dtype=torch.float64,
                                                                                         device=dev)
    rows = torch.arange(tb, dtype=torch.int32, device=dev)
    seg_start, seg_len = torch.tensor([0], device=dev), torch.tensor([T], device=dev)
    mean, sd = module.segment_stats(raw, rows, None, seg_start, seg_len, 0)
    sd = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, 1.0), 0.0)        # the scale of the series
    cols = torch.arange(4, T - tau, device=dev)
    for method in (0, 1):
        off = module.offsets(torch.arange(tb, device=dev), torch.full((tb,), 2, dtype=torch.int32, device=dev),
                             seg_len, tb, 5, method).reshape(-1).contiguous()
        TP = module.shifted_rows(raw, mean, sd, True, cond, kv, tau, step, cols, off, method)
        # the moments by range sums of segment trees, against their definition computed on the host
        geo = gs.Geometry([0], T, tau, kv - 1, step, (0,))
        run = gs._Run.__new__(gs._Run)
        run.geometry, run.kv, run.m, run.block_shift = geo, kv, m, m > 0
        tspec, sspec, table = run.moment_specs()
        P = (2 if method == 0 else 1) * T
        trees = module.build_trees(raw, mean, sd, True, cond, method, torch.tensor(tspec, dtype=torch.int32,
                                                                                   device=dev).reshape(-1, 5), 0, tb,
                                   False)
        shared = module.build_trees(raw, mean, sd, True, cond, method, torch.tensor(sspec, dtype=torch.int32,
                                                                                    device=dev).reshape(-1, 5), 0, 1,
                                    True) if sspec else torch.zeros(0, dtype=torch.float64, device=dev)
        acc = torch.empty((1, tb, len(table)), dtype=torch.float64, device=dev)
        module.query_moments(trees, shared, torch.tensor(table, dtype=torch.int32, device=dev), len(tspec), 0, tb,
                             off.reshape(1, -1).contiguous(), geo.lead, geo.n_samples, P, acc)
        values = module.series_columns(raw, mean, sd, True, cond, 0, T).cpu().numpy()
        ref = reference_moments(values, tb, kv, m, tau, step, geo.lead, geo.n_samples, off.cpu().numpy(), method)
        assert np.array_equal(acc[0].cpu().numpy(), ref)
        # the same moments as summing the rows (to float64 rounding)
        kw = kv + 2 * m
        direct = torch.zeros(tb * (kw + kw * (kw + 1) // 2), dtype=torch.float64, device=dev)
        module.target_moments(module.shifted_rows(raw, mean, sd, True, cond, kv, tau, step,
                                                  torch.arange(geo.lead, T - tau, device=dev), off, method), kw,
                              torch.zeros(0, dtype=torch.float64, device=dev), direct)
        np.testing.assert_allclose(acc[0].cpu().numpy().ravel(), direct.cpu().numpy(), rtol=1e-11, atol=1e-9)
        e = module.series_exponents(raw, mean, sd, True, cond)
        bits = int(gte.crt_bits(6, T))
        Z = torch.empty((6, tb + m, T), dtype=torch.int8, device=dev)
        for p0 in range(0, T, 256):                        # the planes of the series in parts
            w = min(256, T - p0)
            planes, _ = gte.crt_residues(module.series_columns(raw, mean, sd, True, cond, p0, w), 6, bits, expo=e)
            Z[:, :, p0:p0 + w] = planes[:, :tb + m, :w]
        whole, e_whole = gte.crt_residues(module.series_columns(raw, mean, sd, True, cond, 0, T), 6, bits)
        assert torch.equal(e_whole, e) and torch.equal(whole[:, :tb + m, :T], Z)
        gp, ge = module.gather_residues(Z[:, :tb].contiguous(), e[:tb].contiguous(), Z[:, tb:].contiguous(),
                                        e[tb:].contiguous(), kv, tau, step, cols, off, method)
        rp, re = gte.crt_residues(TP, 6, bits, expo=ge)
        assert torch.equal(gp, rp)


def make_sparse(seed=0, n=40, T=600, rate=0.02):
    """Sparse counts (most values zero): every variable nonzero at a few samples, a few denser variables."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T), np.float32)
    for v in range(n):
        k = int(T * (rate if v % 7 else 6 * rate))
        at = rng.choice(T, size=k, replace=False)
        x[v, at] = np.log1p(rng.poisson(3.0, size=k) + 1).astype(np.float32)
    x[1, 1:] += 0.8 * x[0, :-1]                     # x0 -> x1
    return x


@GPU
@pytest.mark.parametrize('method', [0, 1])
def test_shifted_csr_rows_are_the_shifted_series(method):
    module = gs._module()
    dev = torch.device('cuda', 0)
    x = make_sparse(3, n=9, T=301)
    n, T = x.shape
    nz = [np.flatnonzero(x[v]) for v in range(n)]
    gptr = torch.tensor(np.concatenate([[0], np.cumsum([len(a) for a in nz])]), device=dev)
    gidx = torch.tensor(np.concatenate(nz).astype(np.int32), device=dev)
    gval = torch.tensor(np.concatenate([x[v, a] for v, a in enumerate(nz)]).astype(np.float64), device=dev)
    var = torch.arange(n, device=dev).repeat(3)
    off = module.offsets(var, torch.repeat_interleave(torch.arange(3, dtype=torch.int32, device=dev), n),
                         torch.tensor([T], device=dev), n, 11, method).reshape(-1).contiguous()
    optr, oidx, oval = module.shifted_csr(gptr, gidx, gval, var, off, T, method)
    name = 'mirror' if method == 0 else 'circular'
    for c in range(len(var)):
        v, o = int(var[c]), int(off[c])
        t = np.arange(T)
        if name == 'mirror':
            q = (t + o) % (2 * T)
            q = np.where(q < T, q, 2 * T - 1 - q)
        else:
            q = (t + o) % T
        ref = x[v, q].astype(np.float64)
        a, b = int(optr[c]), int(optr[c + 1])
        got = np.zeros(T)
        got[oidx[a:b].cpu().numpy()] = oval[a:b].cpu().numpy()
        assert np.array_equal(got, ref) and np.all(np.diff(oidx[a:b].cpu().numpy()) > 0)
    tptr, tidx, tval = module.target_csr(gptr, gidx, gval, 2, 5, off[2:7].contiguous(), T, method)
    dense = np.zeros((5, T))
    for t in range(T):
        for k in range(int(tptr[t]), int(tptr[t + 1])):
            dense[int(tidx[k]), t] = float(tval[k])
    for j in range(5):
        o = int(off[2 + j])
        t = np.arange(T)
        q = ((t + o) % (2 * T)) if name == 'mirror' else (t + o) % T
        if name == 'mirror':
            q = np.where(q < T, q, 2 * T - 1 - q)
        assert np.array_equal(dense[j], x[2 + j, q].astype(np.float64))


@GPU
@pytest.mark.parametrize('case', [dict(), dict(shift_targets=False), dict(shift_targets=False, conditions=True),
                                  dict(source_lags=[0, 2]), dict(shuffle_method='circular'), dict(history=2),
                                  dict(shift_targets=True, conditions=True),
                                  dict(shift_targets=True, conditions=True, source_lags=[0, 1])])
def test_sparse_sources_take_the_sparse_products(case):
    x = make_sparse()
    case = dict(case)
    if case.pop('conditions', False):
        case['conditions'] = np.log1p(np.expm1(x).sum(0))
    res = network(x, n_surrogates=12, **case)
    assert res.plan['sparse_sources'] > 0 and res.plan['sparse_sources'] < x.shape[0]
    again = network(x, n_surrogates=12, **case)
    assert same(res, again)
    dense = network(x, n_surrogates=12, sparse_sources=False, **case)     # the observed TE and its surrogates on the GEMM path
    assert dense.plan['sparse_sources'] == 0
    m1, m2 = np.asarray(res.mean_surrogate_te, np.float64), np.asarray(dense.mean_surrogate_te, np.float64)
    np.testing.assert_allclose(m1, m2, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(np.asarray(res.p_values), np.asarray(dense.p_values), rtol=1e-4, atol=1e-6)


@GPU
@pytest.mark.parametrize('case', [dict(), dict(sparse_sources=False), dict(shift_targets=False), dict(source_lags=[0, 2]),
                                  dict(gemm_path='fp64'), dict(p_method='pooled', history=2)])
def test_result_does_not_depend_on_the_units_of_the_data(case):
    """A positive factor on a variable changes nothing: with a power of two for each variable every statistic,
    p-value and edge keeps its bits, on the sparse route and on the GEMM route."""
    x = make_sparse(3)
    factor = np.ldexp(1.0, np.random.default_rng(1).integers(-40, 41, size=x.shape[0]))
    ref = network(x, n_surrogates=12, **case)
    assert (ref.plan['sparse_sources'] > 0) == (case.get('sparse_sources', True) is True)
    assert np.count_nonzero(np.asarray(ref.p_values) < 1) > 0.9 * x.shape[0] * (x.shape[0] - 1)
    out = network((x * factor[:, None]).astype(np.float32), n_surrogates=12, **case)
    assert out.plan['sparse_sources'] == ref.plan['sparse_sources'] and same(ref, out)


@GPU
def test_sparse_route_bits_do_not_depend_on_the_units(monkeypatch):
    x = make_sparse(5, n=100)
    for shift in (True, False):
        ref = network(x, n_surrogates=10, p_method='pooled', shift_targets=shift)
        plan = gs.plan_units
        monkeypatch.setattr(gs, 'plan_units', lambda *a, **k: (min(3, plan(*a, **k)[0]), 64))
        monkeypatch.setattr(gs, 'SPARSE_L2_BYTES', 4096)
        monkeypatch.setattr(gs, 'SPARSE_LAUNCH_ROWS', 3)
        monkeypatch.setattr(gs, 'SPARSE_BATCH_BYTES', 1)
        small = network(x, n_surrogates=10, p_method='pooled', shift_targets=shift)
        monkeypatch.undo()
        assert small.plan['units'] > ref.plan['units'] and ref.plan['sparse_sources'] > 0
        assert same(ref, small)


def materialized_block(self, d, j0, j1, base, offsets, tacc):
    """Test-only reference of the shifted rows of one segment: the series standardized once and read at the shifted
    positions, made as float64 rows (shifted_rows), their moments by their definition on the host (reference_moments;
    the production tacc is ignored) and, on the CRT path, their residues converted with the exponent of each whole
    series (crt_residues). The window products (or gather_residues) and the segment trees compute the same arithmetic
    without the rows."""
    mod, g = self.module, self.geometry
    tb = j1 - j0
    offsets = offsets.reshape(-1).contiguous()          # (targets,): one segment
    cond = d.cond if self.block_shift else d.C_none
    values = mod.series_columns(base['raw'], base['mean'], base['scale'], self.standardize, cond, 0, self.T)
    tacc = torch.as_tensor(reference_moments(values.cpu().numpy(), tb, self.kv, self.m if self.block_shift else 0,
                                             g.tau, g.d, g.lead, g.n_samples, offsets.cpu().numpy(), self.method),
                           device=d.dev).reshape(-1).contiguous()
    TP = []
    for cols in d.cols:
        rows = mod.shifted_rows(base['raw'], base['mean'], base['scale'], self.standardize, cond, self.kv, g.tau, g.d,
                                cols, offsets, self.method)
        if self.residues:                          # the exponent of each whole series (targets, then conditions)
            e = mod.series_exponents(base['raw'], base['mean'], base['scale'], self.standardize, cond).to(torch.int32)
            parts = [e[:tb]] * self.kv + ([e[tb + c:tb + c + 1].expand(tb) for c in range(self.m)] * 2
                                          if self.block_shift else [])
            rows = self.gte.crt_residues(rows, self.n_moduli, self.crt_bits, expo=torch.cat(parts).contiguous())
        TP.append(rows)
    L, keep, wF, rF = mod.target_factor(tacc, d.C_none, tb, self.k_eff, 0, float(g.n_samples))
    blk = dict(j0=j0, j1=j1, tb=tb, TP=TP, tacc=tacc, L=L, keep=keep, wF=wF, rF=rF)
    if self.sparse is not None:
        blk.update(self.target_csr(d, j0, j1, offsets), mean=base['mean'].reshape(-1).contiguous(),
                   scale=base['scale'].reshape(-1).contiguous(), offsets=offsets)
    return blk


@GPU
@pytest.mark.parametrize('path', ['int8', 'int8_slices', 'fp64'])
@pytest.mark.parametrize('case', [dict(), dict(conditions=True), dict(source_lags=[0, 2], history=2),
                                  dict(shuffle_method='circular', conditions=True)])
def test_gathered_rows_equal_the_materialized_rows_bit_for_bit(monkeypatch, path, case):
    """One segment: the gathered rows (production) and the materialized reference give the same bits."""
    x = make_data(4, n=40)
    case = dict(case)
    if case.pop('conditions', False):
        case.update(conditions=np.random.default_rng(1).normal(size=(2, x.shape[1])), shift_targets=True)
    gathered = network(x, n_surrogates=8, gemm_path=path, p_method='pooled', **case)
    assert gathered.plan['shifted_rows'] == 'gathered'
    monkeypatch.setattr(gs._Run, 'shifted_block', materialized_block)
    assert same(gathered, network(x, n_surrogates=8, gemm_path=path, p_method='pooled', **case))


@GPU
@pytest.mark.parametrize('case', [dict(), dict(conditions=True), dict(source_lags=[0, 2], history=2),
                                  dict(shuffle_method='circular', conditions=True)])
def test_window_products_equal_the_gathered_residues(monkeypatch, case):
    """One segment, CRT path: the products read from the window planes (crt_cross_windows) and the products of the
    gathered residues (gather_residues, the route of modules without window products) give the same bits."""
    x = make_data(5, n=40)
    case = dict(case)
    if case.pop('conditions', False):
        case.update(conditions=np.random.default_rng(1).normal(size=(2, x.shape[1])), shift_targets=True)
    module = gaussian_te._module(True)
    calls = []
    products = module.crt_cross_windows
    monkeypatch.setattr(module, 'crt_cross_windows', lambda *a: calls.append(1) or products(*a))
    windows = network(x, n_surrogates=8, p_method='pooled', **case)
    assert calls
    monkeypatch.delattr(module, 'crt_cross_windows')
    assert same(windows, network(x, n_surrogates=8, p_method='pooled', **case))

@GPU
def test_internal_choices_are_recorded_and_not_options(monkeypatch):
    x = make_data(4, n=10)
    cond = np.random.default_rng(1).normal(size=x.shape[1])
    plan = network(x, n_surrogates=8).plan
    assert plan['shifted_rows'] == 'gathered' and plan['store'] == 'none' and plan['sparse_sources'] == 0
    assert network(x, n_surrogates=8, segments=[0, 300]).plan['shifted_rows'] == 'rebuilt'
    assert network(x, n_surrogates=8, conditions=cond).plan['shifted_rows'] is None
    ref = network(x, n_surrogates=8, p_method='pooled', conditions=cond)
    run = gs.run
    for mode in ('device', 'host', 'recompute'):                  # the store of the pooled null: a test switch only
        monkeypatch.setattr(gs, 'run', lambda *a, mode=mode, **k: run(*a, **dict(k, store_mode=mode)))
        net = network(x, n_surrogates=8, p_method='pooled', conditions=cond)
        assert net.plan['store'] == mode and same(ref, net)
    monkeypatch.setattr(gs, 'run', run)
    for removed in ('scaled_dof', 'store_mode', 'residue_reuse', 'shifted_rows', 'sparse_route', 'strata_key'):
        with pytest.raises(TypeError):
            network(x, n_surrogates=8, **{removed: None})
    with pytest.raises(ValueError, match='n_strata'):
        network(x, n_surrogates=8, n_strata=0)
    for bad in (2.5, True, 'nonzero'):                          # a wrong type
        with pytest.raises(TypeError, match='n_strata'):
            network(x, n_surrogates=8, n_strata=bad)


@GPU
def test_n_strata_selects_the_nonzero_strata():
    x = make_data(9, n=24)
    one = network(x, n_surrogates=20, p_method='pooled')
    assert same(one, network(x, n_surrogates=20, p_method='pooled', n_strata=1))
    ten = network(x, n_surrogates=20, p_method='pooled', n_strata=10)
    assert not np.array_equal(np.asarray(one.p_values), np.asarray(ten.p_values))
    assert np.array_equal(np.asarray(one.mean_surrogate_te), np.asarray(ten.mean_surrogate_te))


@GPU
def test_streamed_csr_keeps_the_sparse_route(monkeypatch):
    """The route of a source follows the data rule only: a CSR that the observed call streams gives the same bits."""
    x = make_sparse(7)
    ref = network(x, n_surrogates=10, p_method='pooled')
    monkeypatch.setattr(gaussian_te, 'SPARSE_RESIDENT_SHARE', 0.0)
    streamed = network(x, n_surrogates=10, p_method='pooled')
    assert streamed.plan['sparse_sources'] == ref.plan['sparse_sources'] > 0
    assert same(ref, streamed)


@GPU
def test_several_segments_keep_the_surrogates_on_the_gemm_path():
    """Several segments: the observed TE of sparse sources takes the sparse route, their surrogates the GEMM path,
    so the surrogates do not depend on sparse_sources= and the observed TE differs from the GEMM path in its last bits."""
    x = make_sparse(8, T=900)
    seg = [0, 300, 600]
    on = network(x, n_surrogates=10, segments=seg, sparse_sources=True, outputs_te=True)
    off = network(x, n_surrogates=10, segments=seg, sparse_sources=False, outputs_te=True)
    assert on.plan['sparse_sources'] == 0 and on.te_result.path_choice['sparse']['n_sparse'] > 0
    assert np.array_equal(np.asarray(on.mean_surrogate_te), np.asarray(off.mean_surrogate_te))
    assert np.array_equal(np.asarray(on.std_surrogate_te), np.asarray(off.std_surrogate_te))
    # the observed TE (float64) of the two routes: the same values within float64 rounding, other last bits
    src = np.arange(x.shape[0])
    te_on, te_off = (gaussian_te.compute(x, src, [0], segments=seg, gemm_path='int8', sparse=sp)['te_bits']
                     for sp in (True, False))
    assert not np.array_equal(te_on, te_off)
    np.testing.assert_allclose(te_on, te_off, rtol=1e-9, atol=1e-15)


@GPU
def test_shift_targets_follows_the_conditions():
    x = make_data(9, n=8)
    engine = _TransferEntropyEngine(x, names_of(8), devices=[0])
    run = engine.infer_network
    assert run('surrogate_test', density='gaussian', n_surrogates=10).plan['shift_targets'] is True
    cond = np.random.default_rng(1).normal(size=x.shape[1])
    assert run('surrogate_test', density='gaussian', n_surrogates=10, conditions=cond).plan['shift_targets'] is False
    assert run('surrogate_test', density='gaussian', n_surrogates=10, shift_targets=False).plan['shift_targets'] is False
    assert run('surrogate_test', density='gaussian', n_surrogates=10, conditions=cond,
               shift_targets=True).plan['shift_targets'] is True
    with pytest.raises(ValueError, match='shift_targets'):
        run('surrogate_test', density='gaussian', n_surrogates=10, shift_targets='yes')


@GPU
def test_pooled_counts_and_statistics_match_the_reference():
    module = gs._module()
    dev = torch.device('cuda', 0)
    rng = np.random.default_rng(3)
    P, S = 3000, 50
    store = (rng.gamma(0.5, 0.01, size=(P, S))).astype(np.float32)
    store[:40, :] = store[:40, :1]                                   # pairs without spread or distinct values
    store[40:80, 9:] = store[40:80, :1]                               # 9 distinct values
    obs = (rng.gamma(0.5, 0.012, size=P)).astype(np.float32)
    strata = rng.integers(0, 4, P).astype(np.int32)
    tested = np.ones(P, np.uint8)
    out = module.pair_statistics(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(obs, device=dev),
                                 torch.as_tensor(tested, device=dev), S, 10, 1, True)
    mean32, std32, eff32, z, mean64, ss, valid, ge, scaled = (o.cpu().numpy() for o in out)
    fast = module.pair_statistics(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(obs, device=dev),
                                  torch.as_tensor(tested, device=dev), S, 10, 1, False)
    for i, (a, b) in enumerate(zip(out, fast)):          # the same values; valid (and z) from the spread only
        if i not in (3, 6):
            assert torch.equal(a, b)
    assert fast[6].cpu().numpy()[40:80].all() and torch.equal(out[3][80:], fast[3][80:])
    np.testing.assert_array_equal(mean32, (store.astype(np.float64).sum(1) / S).astype(np.float32))
    assert np.array_equal(ge, (store >= obs[:, None]).sum(1))
    assert not valid[:80].any() and valid[80:].all()
    # the pooled null against _pooled_p_values (the arithmetic of the histogram surrogate test)
    ok = valid.astype(bool)
    groups, first = [], [0]
    for h in range(4):
        idx = np.flatnonzero(ok & (strata == h))
        q_sorted, q_order = torch.sort(torch.as_tensor(z[idx], device=dev))
        groups.append((idx, q_sorted, q_order))
        first.append(first[-1] + len(idx))
    hits = torch.zeros(first[-1] + 4, dtype=torch.int64, device=dev)
    tail = torch.zeros(4 * (_TAIL_CELLS + 1), dtype=torch.int64, device=dev)
    module.pooled_hits(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(mean64, device=dev),
                       torch.as_tensor(ss, device=dev), torch.as_tensor(valid, device=dev),
                       torch.as_tensor(strata, device=dev), S, torch.cat([g[1] for g in groups]),
                       torch.as_tensor(np.asarray(first), device=dev), hits, tail)
    p = np.ones(P)
    hits = hits.cpu()
    tail = tail.cpu().numpy().reshape(4, _TAIL_CELLS + 1)
    n_beyond = 0
    for h, (idx, _, q_order) in enumerate(groups):
        n_pool = len(idx) * S
        ge_sorted = n_pool - torch.cumsum(hits[first[h] + h:first[h + 1] + h + 1], 0)[:-1]
        g = torch.empty_like(ge_sorted)
        g[q_order.cpu()] = ge_sorted
        g = g.numpy()
        p[idx] = (1.0 + g) / (1.0 + n_pool)
        beyond = g == 0                                   # above every pool value: the fitted tail
        p[idx[beyond]] = _tail_p_values(z[idx[beyond]], tail[h], n_pool)
        n_beyond += int(beyond.sum())
    ref = _pooled_p_values(obs, store.T.copy(), strata, min_distinct=10, device=dev)
    assert n_beyond > 0
    np.testing.assert_array_equal(p, ref)
    # scaled chi-square: R^2 = 1 - 2^(-2 TE), one degree of freedom, the scale from the S surrogates: F(1, S)
    from scipy.stats import f as f_distribution
    r2 = -np.expm1(-2 * np.log(2) * store.astype(np.float64))
    r2_obs = -np.expm1(-2 * np.log(2) * obs.astype(np.float64))
    want = f_distribution.sf(r2_obs / r2.mean(1), 1, S)
    np.testing.assert_allclose(scaled, want, rtol=1e-9, atol=1e-300)
    # several lags: Satterthwaite degrees of freedom 2 mean^2 / variance of the surrogate R^2, in [1, lags]
    for dof in (2, 3):
        out = module.pair_statistics(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(obs, device=dev),
                                     torch.as_tensor(tested, device=dev), S, 10, dof, False)
        d_eff = np.clip(2 * r2.mean(1) ** 2 / np.maximum(r2.var(1, ddof=1), 1e-300), 1, dof)
        d_eff[r2.var(1, ddof=1) == 0] = dof
        ratio = r2_obs / np.where(r2.mean(1) > 0, r2.mean(1), 1)
        want = np.where(r2.mean(1) > 0, f_distribution.sf(ratio, d_eff, d_eff * S), 1.0)
        np.testing.assert_allclose(out[8].cpu().numpy(), want, rtol=1e-9, atol=1e-300)


@GPU
@pytest.mark.parametrize('shift_targets', [False, True])
def test_end_to_end_is_deterministic_and_the_store_modes_agree(monkeypatch, shift_targets):
    x = make_data(1, n=20)
    first = network(x, seed=5, p_method='pooled', shift_targets=shift_targets)
    assert same(first, network(x, seed=5, p_method='pooled', shift_targets=shift_targets))
    assert not np.array_equal(np.asarray(first.p_values),
                              np.asarray(network(x, seed=6, p_method='pooled', shift_targets=shift_targets).p_values))
    run = gs.run
    for mode in ('device', 'host', 'recompute'):
        monkeypatch.setattr(gs, 'run', lambda *a, mode=mode, **k: run(*a, **dict(k, store_mode=mode)))
        net = network(x, seed=5, p_method='pooled', shift_targets=shift_targets)
        assert net.plan['store'] == mode
        assert same(first, net)


@GPU
@pytest.mark.parametrize('shift_targets', [False, True])
def test_int8_bits_do_not_depend_on_the_units(monkeypatch, shift_targets):
    x = make_data(2, n=150, T=500)
    src = names_of(150)[::3]
    ref = network(x, sources=src, p_method='pooled', shift_targets=shift_targets)
    monkeypatch.setattr(gs, 'INT8_TARGET_BLOCK', 64)
    monkeypatch.setattr(gs, 'INT8_UNIT_SHARE', 0.0)
    monkeypatch.setattr(gs, 'UNIT_BYTES', 1 << 20)
    small = network(x, sources=src, p_method='pooled', shift_targets=shift_targets)
    assert small.plan['units'] > ref.plan['units'] > 0
    assert same(ref, small)


@MULTI
@pytest.mark.parametrize('p_method', ['pooled', 'scaled_chi2'])
@pytest.mark.parametrize('shift_targets', [False, True])
def test_one_and_two_gpus_give_the_same_bits(monkeypatch, p_method, shift_targets):
    monkeypatch.setattr(gs, 'INT8_TARGET_BLOCK', 64)
    x = make_data(3, n=200, T=700)
    one = network(x, devices=(0,), p_method=p_method, shift_targets=shift_targets)
    two = network(x, devices=(0, 1), p_method=p_method, shift_targets=shift_targets)
    assert two.plan['devices'] == ['cuda:0', 'cuda:1'] and two.plan['units'] >= 2
    assert same(one, two)


@MULTI
def test_fixed_units_of_the_other_paths_on_one_and_two_gpus(monkeypatch):
    monkeypatch.setattr(gs, 'TARGET_BLOCK', 64)
    x = make_data(6, n=150, T=500)
    one = network(x, devices=(0,), gemm_path='fp64', p_method='pooled')
    two = network(x, devices=(0, 1), gemm_path='fp64', p_method='pooled')
    assert one.plan['units'] == two.plan['units'] >= 2 and one.plan['unit_bytes'] == gs.UNIT_BYTES
    assert same(one, two)


@GPU
def test_layouts_and_segments_give_the_same_network():
    rng = np.random.default_rng(4)
    n_seg, n_steps, n = 6, 120, 12
    cube = rng.normal(size=(n_seg, n_steps, n)).cumsum(1).astype(np.float32)
    cube[:, 1:, 2] += 0.7 * cube[:, :-1, 1]
    flat = cube.reshape(-1, n)
    starts = np.arange(0, n_seg * n_steps, n_steps)
    kw = dict(seed=3, n_surrogates=30, p_method='pooled')
    ref = network(np.ascontiguousarray(flat.T), segments=starts, **kw)
    engines = [_TransferEntropyEngine(cube, names_of(n), devices=[0]),
               _TransferEntropyEngine(list(cube), names_of(n), devices=[0]),
               _TransferEntropyEngine(flat, names_of(n), devices=[0], layout='samples_first')]
    for i, engine in enumerate(engines):
        extra = dict(segments=starts) if i == 2 else {}
        net = engine.infer_network('surrogate_test', density='gaussian', outputs=('edges', 'statistics'),
                                   gemm_path='int8', **extra, **kw)
        assert same(ref, net)
    # segment_ids give the segments
    ids = np.repeat(np.arange(n_seg), n_steps)
    assert same(ref, network(np.ascontiguousarray(flat.T), segment_ids=ids, **kw))


@GPU
def test_null_and_coupled_pairs_calibration_smoke():
    rng = np.random.default_rng(11)
    n, T = 30, 1500
    x = np.zeros((n, T))
    e = rng.normal(size=(n, T))
    for t in range(1, T):
        x[:, t] = 0.9 * x[:, t - 1] + e[:, t]
        x[1, t] += 0.25 * x[0, t - 1]                              # one coupled pair
    x = x.astype(np.float32)
    mask = ~np.eye(n, dtype=bool)
    mask[0, 1] = False
    for p_method in ('scaled_chi2', 'pooled'):
        net = network(x, n_surrogates=100, p_method=p_method)
        p = np.asarray(net.p_values)
        assert p[0, 1] < 1e-3
        assert 0.01 <= (p[mask] < 0.05).mean() <= 0.10
        assert (('g0', 'g1') in set(zip(net.grn.source, net.grn.target)))


@GPU
def test_options_and_errors():
    x = make_data(5, n=8)
    engine = _TransferEntropyEngine(x, names_of(8), devices=[0])
    run = engine.infer_network
    with pytest.raises(ValueError, match='shuffle_method'):
        run('surrogate_test', density='gaussian', shuffle_method='block')
    with pytest.raises(ValueError, match='p_method'):
        run('surrogate_test', density='gaussian', p_method='fused')
    with pytest.raises(ValueError, match='n_surrogates'):
        run('surrogate_test', density='gaussian', n_surrogates=2)
    with pytest.raises(ValueError, match='bins'):
        run('surrogate_test', density='gaussian', outputs=('bins',))
    with pytest.raises(ValueError, match="method='trace'"):
        run('trace', density='gaussian')
    net = run('surrogate_test', density='gaussian', outputs=('edges', 'te', 'statistics'), n_surrogates=20,
              conditions={'size': np.linspace(0, 1, x.shape[1])}, history=2,
              te_outputs=('te', 'partial_correlation', 'p_values'))
    assert net.density == 'gaussian' and net.te_result.density == 'gaussian'
    assert net.te_result.condition_names == ['size'] and net.te_result.p_values is not None
    assert np.all(np.diag(np.asarray(net.p_values)) == 1.0)
    result = engine.compute(density='gaussian', accelerator='cuda', devices=[0])
    with pytest.raises(ValueError, match='infer_network'):
        _NetWeaver(result).infer('surrogate_test')


@GPU
def test_log_total_counts_condition_is_resolved_as_in_compute():
    rng = np.random.default_rng(8)
    n, T = 12, 400
    size = np.exp(np.convolve(rng.normal(size=T + 40), np.ones(41) / 41, 'valid')[:T])
    counts = rng.poisson(np.exp(rng.normal(size=(n, 1))) * size[None]).astype(np.float32)
    engine = _TransferEntropyEngine(counts, names_of(n), devices=[0], total_counts_over_given_genes=True)
    net = engine.infer_network('surrogate_test', density='gaussian', conditions='log_total_counts',
                               outputs=('edges', 'te', 'statistics'), n_surrogates=30, gemm_path='int8')
    assert net.te_result.condition_names == ['log_total_counts']
    rows = np.log1p(counts.astype(np.float64).sum(0))[None]
    again = engine.infer_network('surrogate_test', density='gaussian', conditions=rows,
                                 outputs=('edges', 'statistics'), n_surrogates=30, gemm_path='int8')
    assert same(net, again)


# ---------------------------------------------------------------- shifted targets of several segments
def shifted_position(u, o, L, method):
    p = (u + o) % (2 * L if method == 0 else L)
    return np.where(p < L, p, 2 * L - 1 - p) if method == 0 else p


def reference_segment_moments(values, starts, T, tb, kv, m, tau, step, lead, offsets, method):
    """The moments (tb, n_mom) of a shifted block by their definition: for every segment the range sum of the period
    sequence of the segment from (lead + delta + offset) mod P_g over L_g - lead - tau samples, added in segment
    order (values: (tb + m, T) series, targets then conditions; offsets (tb, G))."""
    ends = np.append(starts[1:], T)
    kw = kv + 2 * m
    delta = [tau] + [-(a - 1) * step for a in range(1, kv)] + [tau] * m + [0] * m
    out = np.zeros((tb, kw + kw * (kw + 1) // 2))
    for j in range(tb):
        src = [j] * kv + [tb + c for c in range(m)] * 2
        sums = []
        for a in range(kw):
            sums.append((a, None))
        for a in range(kw):
            for b in range(a, kw):
                sums.append((a, b))
        for q, (a, b) in enumerate(sums):
            total = None
            for g, (s0, s1) in enumerate(zip(starts, ends)):
                L = s1 - s0
                N = L - lead - tau
                if N <= 0:
                    continue
                seg = values[:, s0:s1]
                seq = np.concatenate([seg, seg[:, ::-1]], axis=1) if method == 0 else seg
                P = seq.shape[1]
                v = seq[src[a]] if b is None else seq[src[a]] * np.roll(seq[src[b]], -(delta[b] - delta[a]))
                part = cyclic_sum(tree_of(v), P, (lead + delta[a] + int(offsets[j, g])) % P, N)
                total = part if total is None else total + part
            out[j, q] = total
    return out


def materialized_rows(values, starts, T, tb, kv, m, tau, step, cols, offsets, method):
    """((kv + 2m) tb, len(cols)) float64 rows of a shifted block, read on the host from the series values."""
    ends = np.append(starts[1:], T)
    seg = np.searchsorted(starts, cols, side='right') - 1
    rows = np.empty(((kv + 2 * m) * tb, len(cols)))
    for row in range(rows.shape[0]):
        a, j = divmod(row, tb)
        if a < kv:
            src, delta = j, (tau if a == 0 else -(a - 1) * step)
        else:
            c = a - kv
            src, delta = tb + (c if c < m else c - m), (tau if c < m else 0)
        s0 = starts[seg]
        L = (ends - starts)[seg]
        p = s0 + shifted_position(cols - s0 + delta, offsets[j, seg], L, method)
        rows[row] = values[src, p]
    return rows


def materialized_segment_block(self, d, j0, j1, base, offsets, tacc):
    """Test-only reference of a shifted block of any segments: the series standardized once within each segment and
    read at the shifted positions on the host, its moments by their definition on the host, and on the CRT path the
    residues of the rows with the exponent of each whole series (crt_residues)."""
    g = self.geometry
    tb = j1 - j0
    m = self.m if self.block_shift else 0
    cond = d.cond if self.block_shift else d.C_none
    values = self.module.segment_columns(base['raw'], base['mean'], base['scale'], self.standardize, cond, d.seg_of,
                                         0, self.T).cpu().numpy()
    off = offsets.reshape(tb, -1).cpu().numpy()
    tacc = torch.as_tensor(reference_segment_moments(values, g.starts, self.T, tb, self.kv, m, g.tau, g.d, g.lead, off,
                                                     self.method), device=d.dev).reshape(-1).contiguous()
    TP = []
    for a, b in g.chunks:
        rows = torch.as_tensor(materialized_rows(values, g.starts, self.T, tb, self.kv, m, g.tau, g.d, g.cols[a:b],
                                                 off, self.method), device=d.dev)
        if self.residues:
            e_t = base['et'].to(torch.int32)
            parts = [e_t] * self.kv + ([base['ec'][c:c + 1].expand(tb) for c in range(m)] * 2 if m else [])
            rows = self.gte.crt_residues(rows, self.n_moduli, self.crt_bits, expo=torch.cat(parts).contiguous())
        TP.append(rows)
    L, keep, wF, rF = self.module.target_factor(tacc, d.C_none, tb, self.k_eff, 0, float(g.n_samples))
    return dict(j0=j0, j1=j1, tb=tb, TP=TP, tacc=tacc, L=L, keep=keep, wF=wF, rF=rF)


@GPU
@pytest.mark.parametrize('path', ['int8', 'int8_slices', 'fp64'])
@pytest.mark.parametrize('case', [dict(segments=[0, 170, 400]), dict(segments=[0, 200, 230, 450], history=2),
                                  dict(segments=[0, 300], conditions=True),
                                  dict(segments=[0, 150, 380], source_lags=[0, 2])])
def test_gathered_segment_rows_equal_the_materialized_rows_bit_for_bit(monkeypatch, path, case):
    x = make_data(4, n=40)
    case = dict(case)
    if case.pop('conditions', False):
        case.update(conditions=np.random.default_rng(1).normal(size=(2, x.shape[1])), shift_targets=True)
    gathered = network(x, n_surrogates=8, gemm_path=path, p_method='pooled', shuffle_method='circular', **case)
    assert gathered.plan['shifted_rows'] == 'gathered'
    monkeypatch.setattr(gs._Run, 'shifted_block', materialized_segment_block)
    assert same(gathered, network(x, n_surrogates=8, gemm_path=path, p_method='pooled', shuffle_method='circular',
                                  **case))


@GPU
@pytest.mark.parametrize('method', [0, 1])
@pytest.mark.parametrize('starts', [[0], [0, 170, 400], [0, 5, 300, 304, 410]])
def test_segment_trees_and_gather_against_their_definition(method, starts):
    module = sm = gs._module()
    gte = gaussian_te._module(True)
    dev = torch.device('cuda', 0)
    rng = np.random.default_rng(2)
    tb, T, kv, tau, step, m = 21, 600, 3, 1, 2, 1
    starts = np.asarray(starts)
    G = len(starts)
    lengths = np.diff(np.append(starts, T))
    raw = torch.as_tensor(rng.gamma(0.5, size=(tb, T)).astype(np.float32), device=dev)
    raw[3] = 0.0
    cond = torch.as_tensor(rng.normal(size=(m, T)), device=dev)
    rows = torch.arange(tb, dtype=torch.int32, device=dev)
    seg_start, seg_len = torch.as_tensor(starts, device=dev), torch.as_tensor(lengths, device=dev)
    seg_of = torch.as_tensor(np.repeat(np.arange(G, dtype=np.int32), lengths), device=dev)
    mean, sd = module.segment_stats(raw, rows, None, seg_start, seg_len, method)
    scale = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, 1.0), 0.0)
    geo = gs.Geometry(starts, T, tau, kv - 1, step, (0,))
    cols = torch.as_tensor(geo.cols, device=dev)
    segv = torch.as_tensor(geo.segv, device=dev)
    S = 2
    off = module.offsets(torch.arange(tb, device=dev).repeat(S),
                         torch.repeat_interleave(torch.arange(S, dtype=torch.int32, device=dev), tb), seg_len, tb, 5,
                         method).reshape(S, tb, G).contiguous()
    run = gs._Run.__new__(gs._Run)
    run.geometry, run.kv, run.m, run.block_shift = geo, kv, m, True
    tspec, sspec, table = run.moment_specs()
    periods = (2 if method == 0 else 1) * lengths
    Ptot = int(periods.sum())
    poff = torch.as_tensor(np.concatenate([[0], np.cumsum(periods)[:-1]]).astype(np.int64), device=dev)
    trees = sm.segment_build_trees(raw, mean, scale, True, cond, method,
                           torch.tensor(tspec, dtype=torch.int32, device=dev).reshape(-1, 5), 0, tb, False, seg_start,
                           seg_len, poff, Ptot)
    shared = sm.segment_build_trees(raw, mean, scale, True, cond, method,
                            torch.tensor(sspec, dtype=torch.int32, device=dev).reshape(-1, 5), 0, 1, True, seg_start,
                            seg_len, poff, Ptot)
    acc = torch.empty((S, tb, len(table)), dtype=torch.float64, device=dev)
    sm.segment_query_moments(trees, shared, torch.tensor(table, dtype=torch.int32, device=dev), len(tspec), 0, tb, off,
                             geo.lead, tau, seg_len, poff, Ptot, method, acc)
    values = sm.segment_columns(raw, mean, scale, True, cond, seg_of, 0, T).cpu().numpy()
    e = sm.segment_exponents(raw, mean, scale, True, cond, seg_of)
    bits = int(gte.crt_bits(6, T))
    Z, _ = gte.crt_residues(sm.segment_columns(raw, mean, scale, True, cond, seg_of, 0, T), 6, bits, expo=e)
    Z = Z[:, :tb + m, :T].contiguous()
    for s in range(S):
        o = off[s].cpu().numpy()
        ref = reference_segment_moments(values, starts, T, tb, kv, m, tau, step, geo.lead, o, method)
        assert np.array_equal(acc[s].cpu().numpy(), ref)
        TP = materialized_rows(values, starts, T, tb, kv, m, tau, step, geo.cols, o, method)
        got = sm.segment_shifted_rows(raw, mean, scale, True, cond, kv, tau, step, cols, segv, off[s].contiguous(),
                                      seg_start, seg_len, method)
        assert np.array_equal(got.cpu().numpy(), TP)
        gp, ge = sm.segment_gather_residues(Z[:, :tb].contiguous(), e[:tb].contiguous(), Z[:, tb:].contiguous(),
                                            e[tb:].contiguous(), kv, tau, step, cols, segv, off[s].contiguous(),
                                            seg_start, seg_len, method)
        rp, _ = gte.crt_residues(torch.as_tensor(TP, device=dev), 6, bits, expo=ge)
        assert torch.equal(gp, rp) and torch.equal(sm.rows_residues(torch.as_tensor(TP, device=dev), ge, 6, bits), rp)
        if G == 1:                                  # the live one-segment kernels give the same bits
            o1 = off[s].reshape(-1).contiguous()
            assert torch.equal(module.series_exponents(raw, mean, scale, True, cond), e)
            assert torch.equal(module.shifted_rows(raw, mean, scale, True, cond, kv, tau, step, cols, o1, method), got)
            lp, le = module.gather_residues(Z[:, :tb].contiguous(), e[:tb].contiguous(), Z[:, tb:].contiguous(),
                                            e[tb:].contiguous(), kv, tau, step, cols, o1, method)
            assert torch.equal(lp, gp) and torch.equal(le, ge)
    if G == 1:
        P = int(periods[0])
        lt = module.build_trees(raw, mean, scale, True, cond, method,
                                torch.tensor(tspec, dtype=torch.int32, device=dev).reshape(-1, 5), 0, tb, False)
        ls = module.build_trees(raw, mean, scale, True, cond, method,
                                torch.tensor(sspec, dtype=torch.int32, device=dev).reshape(-1, 5), 0, 1, True)
        lacc = torch.empty_like(acc)
        module.query_moments(lt, ls, torch.tensor(table, dtype=torch.int32, device=dev), len(tspec), 0, tb,
                             off.reshape(S, tb).contiguous(), geo.lead, geo.n_samples, P, lacc)
        assert torch.equal(lt[:, 1:], trees[:, 1:]) and torch.equal(lacc, acc)      # node 0 is not used


@GPU
@pytest.mark.parametrize('path', ['crt', 'dgemm'])
def test_circular_segments_equal_the_te_of_the_shifted_data(path):
    """Several segments, circular shift: the window of a segment holds the values of the segment, so the series
    standardized once (gathered) and each window standardized again give the same TE (to rounding)."""
    x = make_data(7, n=11, T=600)
    n = x.shape[0]
    src = np.array([0, 4, 10])
    starts = np.array([0, 170, 400])
    got = unit_values(x, src, 4, 13, starts, path, 'circular', shift_targets=True, history=2)
    ref = reference_shifted_targets(x, src, 13, 4, starts, 'circular', history=2)
    tested = np.ones((len(src), n), bool)
    tested[np.arange(len(src)), src] = False
    np.testing.assert_allclose(got[tested], ref[tested], rtol=2e-7, atol=1e-9)


@GPU
def test_mirror_segments_keep_the_rebuilt_rows():
    """Several segments, mirror shift: each window is standardized again (the series standardized once inflates the
    false positives on smooth segmented series), so the rows are rebuilt."""
    x = make_data(4, n=12)
    res = network(x, n_surrogates=5, segments=[0, 300])
    assert res.plan['shifted_rows'] == 'rebuilt'
    res = network(x, n_surrogates=5, segments=[0, 300], shuffle_method='circular')
    assert res.plan['shifted_rows'] == 'gathered'


@GPU
@pytest.mark.parametrize('path', ['int8', 'int8_slices', 'fp64'])
@pytest.mark.parametrize('case', [dict(segments=[0, 170, 400]), dict(segments=[0, 200, 230, 450], history=2),
                                  dict(segments=[0, 150, 380], source_lags=[0, 2], p_method='scaled_chi2'),
                                  dict(segments=[0, 300], history=3, history_step=2)])
def test_fused_rebuild_gives_the_bits_of_the_rebuilt_rows(monkeypatch, path, case):
    """Several segments, mirror: the rebuilt rows, moments and residues of the two fused kernels equal those of
    target_rows, target_moments and crt_residues bit for bit."""
    x = make_data(4, n=40)
    case = dict(case)
    kw = dict(n_surrogates=8, gemm_path=path, p_method=case.pop('p_method', 'pooled'), **case)
    monkeypatch.setattr(gs, 'FUSED_REBUILD', True)
    fused = network(x, **kw)
    monkeypatch.setattr(gs, 'FUSED_REBUILD', False)
    live = network(x, **kw)
    assert fused.plan['shifted_rows'] == live.plan['shifted_rows'] == 'rebuilt'
    assert same(fused, live)


@GPU
@pytest.mark.parametrize('n_conditions, history', [(31, 2), (32, 8)])
def test_block_shift_takes_the_largest_conditioning_sets(monkeypatch, n_conditions, history):
    """Shifted targets with conditions: a target has history + 2 x conditions + 1 block rows, up to 73 at the limits
    of compute(). The window products serve every such count and equal the products of the gathered residues."""
    x = make_data(5, n=12, T=400)
    cond = np.random.default_rng(1).normal(size=(n_conditions, x.shape[1]))
    case = dict(conditions=cond, shift_targets=True, history=history, n_surrogates=8, p_method='pooled')
    module = gaussian_te._module(True)
    rows = []
    products = module.crt_cross_windows
    monkeypatch.setattr(module, 'crt_cross_windows', lambda *a: rows.append(len(a[4])) or products(*a))
    windows = network(x, **case)
    assert rows and set(rows) == {history + 2 * n_conditions + 1}
    assert windows.plan['block_shift'] and np.isfinite(np.asarray(windows.p_values)).all()
    monkeypatch.delattr(module, 'crt_cross_windows')
    assert same(windows, network(x, **case))


def test_seed_key_and_settings():
    """seed: an integer in [-2^63, 2^64 - 1], a seed of 2^63 or more with the key of seed - 2^64; fdr in (0, 1]."""
    assert [gs.seed_key(v) for v in (42, -5, 2 ** 63 - 1, 2 ** 63, 2 ** 64 - 5, np.int64(7))] == \
        [42, -5, 2 ** 63 - 1, -2 ** 63, -5, 7]
    for bad in (2 ** 64, -2 ** 63 - 1):
        with pytest.raises(ValueError, match='seed must be an integer'):
            gs.seed_key(bad)
    for bad in (1.5, float('nan'), None):
        with pytest.raises(TypeError, match='seed must be an integer'):
            gs.seed_key(bad)
    gs.check_settings(dict(n_surrogates=3, fdr=1, seed=0))
    for bad in (0, 2, -0.1, float('nan')):
        with pytest.raises(ValueError, match='fdr must lie in'):
            gs.check_settings(dict(n_surrogates=100, fdr=bad, seed=42))
    with pytest.raises(TypeError, match='fdr must be a number'):
        gs.check_settings(dict(n_surrogates=100, fdr=None, seed=42))
    with pytest.raises(ValueError, match='n_surrogates'):
        gs.check_settings(dict(n_surrogates=2, fdr=0.01, seed=42))


@GPU
def test_fdr_and_seed_of_the_test_are_checked():
    """fdr outside (0, 1] and a seed outside the 64-bit range raise; a seed of 2^63 or more runs with the 64-bit key
    of seed - 2^64."""
    x = make_data(5, n=8)
    for bad in (0, 2):
        with pytest.raises(ValueError, match='fdr'):
            network(x, n_surrogates=8, fdr=bad)
    with pytest.raises(ValueError, match='seed'):
        network(x, n_surrogates=8, seed=2 ** 64)
    assert same(network(x, n_surrogates=8, seed=2 ** 64 - 5), network(x, n_surrogates=8, seed=-5))
    assert not same(network(x, n_surrogates=8, seed=2 ** 64 - 5), network(x, n_surrogates=8, seed=-6))


def te_of_r2(r2):
    return (-0.5 * np.log2(1.0 - r2)).astype(np.float32)


@GPU
def test_scaled_p_value_is_the_f_tail_of_the_ratio():
    """'scaled_chi2' refers R^2 / mean(R^2 of the S surrogates) to F(d, d S), because the scale is an estimate from S
    values: the values equal the F tail for few and many surrogates and far into the tail, and with 5 surrogates of
    a scaled chi-square null the share of p-values below a level is that level (the chi-square tail gives 5 times
    0.01 and 115 times 0.0001 there)."""
    from scipy.stats import f as f_distribution
    module = gs._module()
    dev = torch.device('cuda', 0)
    rng = np.random.default_rng(17)

    def scaled_p(store, obs, S, dof):
        out = module.pair_statistics(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(obs, device=dev),
                                     torch.ones(len(obs), dtype=torch.uint8, device=dev), S, 10, dof, False)
        return out[8].cpu().numpy()

    for S in (3, 10, 100, 1000):
        P = 400
        store = te_of_r2(1e-3 * rng.chisquare(1, size=(P, S)))
        obs = te_of_r2(np.minimum(1e-3 * rng.chisquare(1, size=P) * np.logspace(-3, 2.5, P), 0.999))
        r2 = -np.expm1(-2 * np.log(2) * store.astype(np.float64))
        r2_obs = -np.expm1(-2 * np.log(2) * obs.astype(np.float64))
        ratio = r2_obs / r2.mean(1)
        np.testing.assert_allclose(scaled_p(store, obs, S, 1), f_distribution.sf(ratio, 1, S), rtol=1e-9, atol=1e-300)
        for dof in (2, 3):
            d_eff = np.clip(2 * r2.mean(1) ** 2 / r2.var(1, ddof=1), 1, dof)
            np.testing.assert_allclose(scaled_p(store, obs, S, dof), f_distribution.sf(ratio, d_eff, d_eff * S),
                                       rtol=1e-9, atol=1e-300)
    # the level of the test under its own model with 5 surrogates: 200,000 null pairs
    P, S = 200_000, 5
    store = te_of_r2(1e-3 * rng.chisquare(1, size=(P, S)))
    obs = te_of_r2(1e-3 * rng.chisquare(1, size=P))
    p = scaled_p(store, obs, S, 1)
    for level in (0.05, 0.01, 1e-3):
        share = (p < level).mean()
        assert abs(share - level) < 4 * np.sqrt(level * (1 - level) / P), (level, share)
    assert 4 <= (p < 1e-4).sum() <= 40                 # expected 20 (the chi-square tail: about 2,300)


def test_the_f_tail_of_the_host_is_the_f_distribution():
    """The F tail of the test (f_ratio_tail of gaussian_te_bartlett.h, with the fixed log1p and exp) on the host: the
    upper tail of F(d, d S) for real d from 1 to 4 and 3 to 1,000 surrogates, from the bulk far into the tail, within
    1e-12 of the regularized incomplete beta function of SciPy (evaluated on the side where it converges, I_x(a, b) or
    1 - I_(1-x)(b, a), as the tail itself; the direct form of SciPy loses up to 4e-11 near 1); 1 at f <= 0 and NaN, 0 at
    f = inf, NaN for invalid degrees of freedom or surrogate counts."""
    from scipy.special import betainc
    module = gaussian_te._module(False)
    rng = np.random.default_rng(23)
    for S in (3.0, 10.0, 100.0, 1000.0):
        for d in (1.0, 1.37, 2.0, 2.8, 4.0):
            f = np.exp(rng.uniform(np.log(1e-6), np.log(1e4), 400))
            got = module.surrogate_f_tail(torch.from_numpy(f), torch.full((400,), d, dtype=torch.float64), S).numpy()
            a, b, x = d * S / 2, d / 2, S / (S + f)
            want = np.where(x < (a + 1) / (a + b + 2), betainc(a, b, x), 1.0 - betainc(b, a, f / (S + f)))
            use = want > 1e-280
            assert np.max(np.abs(got[use] - want[use]) / want[use]) < 1e-12, (S, d)
    edge = module.surrogate_f_tail(torch.tensor([0.0, -1.0, np.nan, np.inf]), torch.ones(4, dtype=torch.float64),
                                   100.0).numpy()
    assert edge[:3].tolist() == [1.0, 1.0, 1.0] and edge[3] == 0.0
    # degrees of freedom or surrogate counts that are NaN, infinite or at most 0: NaN, never a significant value
    bad_d = module.surrogate_f_tail(torch.full((4,), 2.0), torch.tensor([np.nan, np.inf, 0.0, -1.0]), 100.0).numpy()
    assert np.isnan(bad_d).all()
    for S in (np.nan, np.inf, 0.0, -3.0):
        assert np.isnan(module.surrogate_f_tail(torch.tensor([2.0]), torch.tensor([1.0]), S).numpy()).all()


@GPU
def test_the_f_tail_of_the_kernel_is_the_bits_of_the_host():
    """The CUDA kernel of the pair statistics takes R^2 = -expm1(-2 ln(2) TE) and the F tail of the host functions
    (the fixed expm1 and f_ratio_tail): with the same sums in surrogate order, the tail of every pair with one source
    lag is the bits of the host function, so it does not depend on the math library of the CUDA version."""
    module = gs._module()
    host = gaussian_te._module(False)
    dev = torch.device('cuda', 0)
    rng = np.random.default_rng(29)
    for S in (3, 100, 1000):
        P = 300
        store = te_of_r2(1e-3 * rng.chisquare(1, size=(P, S)))
        obs = te_of_r2(np.minimum(1e-3 * rng.chisquare(1, size=P) * np.logspace(-3, 2.5, P), 0.999))
        out = module.pair_statistics(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(obs, device=dev),
                                     torch.ones(P, dtype=torch.uint8, device=dev), S, 10, 1, False)
        kernel = out[8].cpu().numpy()
        k = -2.0 * 0.69314718055994530942
        r2 = -host.fixed_math('expm1', torch.from_numpy(k * store.astype(np.float64).reshape(-1))).numpy().reshape(P, S)
        r2_obs = -host.fixed_math('expm1', torch.from_numpy(k * obs.astype(np.float64))).numpy()
        mean = np.empty(P)
        for i in range(P):                                         # the sum of the kernel, in surrogate order
            total = 0.0
            for v in r2[i]:
                total += float(v)
            mean[i] = total / float(S)
        tail = host.surrogate_f_tail(torch.from_numpy(r2_obs / mean), torch.ones(P, dtype=torch.float64),
                                     float(S)).numpy()
        assert np.array_equal(kernel, np.where(mean > 0.0, tail, 1.0)), S


def test_few_surrogates_notice():
    """The warning of 'scaled_chi2' comes when P(F(1, S) > S), the p-value of a pair whose observed R^2 equals the
    sum of the R^2 of its S surrogates, is above the Benjamini-Hochberg threshold of one edge, fdr / tested pairs."""
    from scipy.stats import f as f_distribution
    for S in (3, 10, 43, 100):
        assert np.isclose(gs.sum_tail(S), f_distribution.sf(S, 1, S), rtol=1e-12)
    assert np.isclose(gs.sum_tail(10), 0.0101196, rtol=1e-5)
    # 400 variables, every pair: fdr / pairs = 6.3e-8 lies between the values of 42 and of 43 surrogates
    assert gs.sum_tail(43) < 0.01 / 159_600 < gs.sum_tail(42)
    assert gs.few_surrogates_notice(43, 159_600, 0.01) is None
    assert gs.few_surrogates_notice(100, 159_600, 0.01) is None
    assert gs.few_surrogates_notice(100, 26_620_440, 0.01) is None
    for S in (3, 10, 42):
        notice = gs.few_surrogates_notice(S, 159_600, 0.01)
        assert f'n_surrogates={S} is few for 159,600 tested pairs' in notice and 'n_surrogates >= 43' in notice
    assert 'n_surrogates >= 29' in gs.few_surrogates_notice(8, 870, 0.01)
    assert 'n_surrogates >= 24' in gs.few_surrogates_notice(8, 870, 0.05)
    assert gs.few_surrogates_notice(3, 0, 0.01) is None


@GPU
def test_few_surrogates_warn_with_the_scaled_p_value_only():
    import warnings
    x = make_data(5, n=8)
    with pytest.warns(UserWarning, match='n_surrogates=8 is few for 56 tested pairs'):
        network(x, n_surrogates=8)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='n_surrogates=')
        network(x, n_surrogates=8, p_method='pooled')
        network(x, n_surrogates=40)


@GPU
def test_std_surrogate_te_is_the_sample_sd():
    module = gs._module()
    dev = torch.device('cuda', 0)
    rng = np.random.default_rng(8)
    P, S = 500, 20
    store = rng.gamma(0.5, 0.01, size=(P, S)).astype(np.float32)
    obs = rng.gamma(0.5, 0.012, size=P).astype(np.float32)
    out = module.pair_statistics(torch.as_tensor(store.reshape(-1), device=dev), torch.as_tensor(obs, device=dev),
                                 torch.as_tensor(np.ones(P, np.uint8), device=dev), S, 10, 1, False)
    std32, mean64, ss = out[1].cpu().numpy(), out[4].cpu().numpy(), out[5].cpu().numpy()
    v = store.astype(np.float64)
    np.testing.assert_allclose(ss, ((v - v.mean(1, keepdims=True)) ** 2).sum(1), rtol=1e-12)
    assert np.array_equal(std32, np.sqrt(ss / (S - 1)).astype(np.float32))
    np.testing.assert_allclose(std32, v.std(1, ddof=1), rtol=1e-6)
    # through the test: std_surrogate_te holds that sd for every p_method
    x = np.random.default_rng(9).normal(size=(12, 400)).astype(np.float32)
    names = np.array([f'g{i}' for i in range(len(x))])
    net = _TransferEntropyEngine(data=x, variable_names=names, devices=[0]).infer_network(
        'surrogate_test', density='gaussian', outputs=('edges', 'statistics'), n_surrogates=S)
    mc = _TransferEntropyEngine(data=x, variable_names=names, devices=[0]).infer_network(
        'surrogate_test', density='gaussian', outputs=('edges', 'statistics'), n_surrogates=S, p_method='mc')
    assert np.array_equal(np.asarray(net.std_surrogate_te), np.asarray(mc.std_surrogate_te))
    off = ~np.eye(len(x), dtype=bool)
    sd = np.asarray(net.std_surrogate_te)[off]
    assert np.all(sd > 0)
