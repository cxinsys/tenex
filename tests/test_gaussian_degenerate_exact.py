"""The exact test of the Gaussian pairs with |r| = 1 (gaussian_te_degenerate): the pooled group of the filter in
F_(p^2) for standardized segments with fewer samples than the projection rows, and the span test with pinned
coefficients for irrational scale ratios. Each test checks that the filter keeps every degenerate pair (find gives
the pairs that Checker.check finds degenerate over all pairs) within a time limit, and the mutation tests show that a
wrong root rule, a skipped fallback or a decision from a residue breaks that property."""
import math
import time

import numpy as np
import pytest
import torch

from tenex import gaussian_te_degenerate as D


def test_interval_signs_refine_without_changing_global_precision():
    from fractions import Fraction
    import mpmath

    before = mpmath.mp.prec, mpmath.iv.prec
    n = 1 << 180
    # sqrt(n^2 + 1) is strictly greater than n, but the first two enclosures overlap n.
    roots = D._SquareRoots([n * n + 1])
    assert roots.sign({0: -n, 1: 1}) == 1
    surds = D._Surds()
    one, _ = surds.root(Fraction(1))
    other, _ = surds.root(Fraction(n * n + 1))
    assert surds.sign({one: Fraction(n), other: Fraction(-1)}) == -1
    rows = [[(n + 1, None), (n, None)], [(n, None), (n - 1, None)]]
    assert D._interval_sign_det(rows) == -1
    assert D._interval_sign_det(rows[::-1]) == 1
    assert (mpmath.mp.prec, mpmath.iv.prec) == before


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_gaussian_segment_sign_with_nearly_cancelling_terms(device):
    import tenex as tnx
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    data = np.array([[0, 1, 2, 3, 1, 0, 0, 0], [2, 3, 0, 1, 0, 0, 1, 2.0**-60]], dtype=np.float32)
    scores = tnx.GaussianTE(segments=[0, 4], source_lags=[1])(data, device=device)
    assert scores.matrix[1, 0].item() == math.inf
    assert scores.partial_correlation[1, 0].item() == 1
    assert scores.p_values[1, 0].item() == 0


def zero_autocorrelation_vector(rng, length, shift):
    """An integer vector, sum 0, with circular autocorrelation 0 at `shift` and a nonzero square sum."""
    while True:
        v = rng.integers(-3, 4, size=length)
        v[-1] -= v.sum()
        if (v * v).sum() and int((v * np.roll(v, shift)).sum()) == 0:
            return v


def sqrt2_args(seed, length, segments=6, extra=3, tau=1, lag=1, d=3):
    """A degenerate pair 1 -> 0 with the coefficients 1 / sqrt(2) over standardized segments of `length` whose scale
    ratios are irrational: in each segment y (row 1) has its own square sum, the condition c is y shifted by d and the
    target x (row 0) is y shifted by tau + lag plus c shifted by tau (circularly), so that x(t + tau) = y(t - lag) +
    c(t) and the standardized x is (y + c) / sqrt(2) (in every other segment x is half of that sum, the same
    standardized column)."""
    rng = np.random.default_rng(seed)
    T = length * segments
    x, y, c = np.zeros(T), np.zeros(T), np.zeros(T)
    for g in range(segments):
        yg = zero_autocorrelation_vector(rng, length, (d - lag) % length)
        cg = np.roll(yg, d)
        part = slice(g * length, (g + 1) * length)
        y[part], c[part], x[part] = yg, cg, (np.roll(yg, tau + lag) + np.roll(cg, tau)) / (1 + g % 2)
    data = np.vstack([x, y, rng.normal(size=(1 + extra, T))]).astype(np.float32)
    return dict(data=data, conditions=c[None, :], starts=np.arange(0, T, length), n_time=T, tau=tau, history=1,
                history_step=1, lags=(lag,), segment_standardize=True, sample_major=False)


def periodic_args(seed, length=8, n=8, segments=6, conditions=1, shift=2):
    """Rows 1 and 0 with a period of the segment length and row 0 the circular copy of row 1 shifted by `shift`
    (tau + lag; rational scale ratios): the pair 1 -> 0 is degenerate."""
    rng = np.random.default_rng(seed)
    T = length * segments
    x = rng.normal(size=(n, T))
    x[1] = np.tile(rng.normal(size=length), segments)
    x[0] = np.roll(x[1], shift)
    cond = rng.normal(size=(conditions, T)) if conditions else None
    return dict(data=x.astype(np.float32), conditions=cond, starts=np.arange(0, T, length), n_time=T, tau=1,
                history=1, history_step=1, lags=(1,), segment_standardize=True, sample_major=False)


def brute_force(args):
    """{(source, target): sign} of every degenerate pair by Checker.check over all pairs."""
    checker = D.Checker(**args)
    n = args['data'].shape[0]
    out = {}
    for s in range(n):
        for t in range(n):
            if s != t:
                found, sign = checker.check(s, t)
                if found:
                    out[(s, t)] = sign
    return out


def found_pairs(args):
    n = args['data'].shape[0]
    i, j, sign = D.find(np.arange(n), args)
    return {(int(a), int(b)): int(c) for a, b, c in zip(i, j, sign)}


def find_matches_brute_force(args) -> bool:
    return found_pairs(args) == brute_force(args)


SATURATED = [(sqrt2_args, 0, 5), (sqrt2_args, 0, 6), (sqrt2_args, 3, 6), (periodic_args, 0, 5),
             (periodic_args, 1, 7)]


def test_field_roots_and_coprime_base():
    rng = np.random.default_rng(0)
    for p in D.PRIMES:
        nu = D.field_nonresidue(p)
        assert pow(nu, (p - 1) // 2, p) == p - 1
        for b in [0, 1, 2, p, p + 3, 10 ** 30 + 7] + [int(v) for v in rng.integers(1, 1 << 62, size=200)]:
            root = D.field_root(b, p, nu)
            assert D._field_mul(root, root, p, nu) == (b % p, 0)
    values = [12, 18, 2 * 3 * 1000003, 1000003 ** 2 * 7, 2 ** 61 - 1, (2 ** 61 - 1) * 5, 49, 1031 * 1033]
    base, factors = D._coprime_base_many(values)
    for a in range(len(base)):
        assert math.isqrt(base[a]) ** 2 != base[a]
        for b in range(a):
            assert math.gcd(base[a], base[b]) == 1
    for v in values:
        f, chosen = factors[v]
        assert f * f * math.prod(base[i] for i in chosen) == v


@pytest.mark.parametrize("make, seed, length", SATURATED)
def test_the_pooled_group_keeps_every_degenerate_pair_of_saturated_segments(make, seed, length):
    """Segments with fewer samples than the projection rows: the segment groups pass every pair, the pooled group
    decides, and find gives exactly the degenerate pairs of the exact test (the planted pair 1 -> 0 among them)."""
    args = make(seed, length)
    m = 2 + args['history'] + 2 * (0 if args['conditions'] is None else args['conditions'].shape[0]) + \
        len(args['lags'])
    counts = D._Samples(args['starts'], args['n_time'], args['tau'], max(args['lags'])).counts
    assert D.pooled_needed(counts, m)
    found = found_pairs(args)
    assert (1, 0) in found and found[(1, 0)] == 1
    assert found == brute_force(args)


def test_saturated_segments_with_many_variables_take_seconds(monkeypatch):
    """13 conditions, source lags 1 to 4 and history 4 (m = 36) over segments of 40 times (35 samples): the pooled
    group leaves out every pair of random data, so no pair reaches Checker.check, for 50 variables within a time
    limit (the per-pair test took about 0.9 s a pair)."""
    calls = []
    real = D.Checker.check
    monkeypatch.setattr(D.Checker, 'check', lambda self, s, t: (calls.append((s, t)), real(self, s, t))[1])
    rng = np.random.default_rng(3)
    T = 400
    args = dict(data=rng.normal(size=(50, T)).astype(np.float32), conditions=rng.normal(size=(13, T)),
                starts=np.arange(0, T, 40), n_time=T, tau=1, history=4, history_step=1, lags=(1, 2, 3, 4),
                segment_standardize=True, sample_major=False)
    t0 = time.perf_counter()
    i, j, sign = D.find(np.arange(50), args)
    assert time.perf_counter() - t0 < 60.0
    assert len(i) == 0 and not calls


def lag_copy_args(conditions):
    """60 periodic and random rows over 12 standardized segments of 40 times with `conditions` random conditions
    (irrational scale ratios): the pairs 35 -> 34 and 37 -> 36 are circular lag copies (degenerate)."""
    rng = np.random.default_rng(11)
    T = 480
    x = rng.normal(size=(60, T)).astype(np.float32)
    for i, j, lag in [(34, 35, 2), (36, 37, 3)]:
        x[j] = np.tile(rng.normal(size=40).astype(np.float32), T // 40)
        x[i] = np.roll(x[j], lag)
    cond = np.random.default_rng(5).normal(size=(conditions, T))
    return dict(data=x, conditions=cond, starts=np.arange(0, T, 40), n_time=T, tau=1, history=1, history_step=1,
                lags=(1, 2), segment_standardize=True, sample_major=False)


@pytest.mark.parametrize("conditions", [3, 4, 6, 13])
def test_irrational_scales_are_decided_without_the_minors(monkeypatch, conditions):
    """Degenerate lag copies with several conditions: the coefficients are pinned by a segment and checked class by
    class of square roots, so the minors of every column set (exponential in the columns) are never made."""
    def refuse(*args):
        raise AssertionError("the minors of every column set")
    monkeypatch.setattr(D, '_extend_minors', refuse)
    args = lag_copy_args(conditions)
    t0 = time.perf_counter()
    found = found_pairs(args)
    assert time.perf_counter() - t0 < 60.0
    assert found == {(35, 34): 1, (37, 36): 1}


def test_another_root_rule_changes_no_pair(monkeypatch):
    """The roots are a fixed rule, but any root of each base element defines a homomorphism: the other root of every
    element gives the same pairs."""
    expected = [found_pairs(make(seed, length)) for make, seed, length in SATURATED]
    real = D.field_root
    monkeypatch.setattr(D, 'field_root', lambda b, p, nu: tuple((p - v) % p for v in real(b, p, nu)))
    assert [found_pairs(make(seed, length)) for make, seed, length in SATURATED] == expected


def test_the_pooled_group_gives_the_same_pairs_for_every_thread_count():
    """The native steps of the pooled group run threads over the targets on exact residues: the same pairs with one
    thread and with several."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = [found_pairs(make(seed, length)) for make, seed, length in SATURATED]
        torch.set_num_threads(max(2, threads))
        several = [found_pairs(make(seed, length)) for make, seed, length in SATURATED]
    finally:
        torch.set_num_threads(threads)
    assert one == several


def test_mutation_a_wrong_root_rule_is_caught(monkeypatch):
    """Roots taken for each radicand on its own (without the coprime base) are not the images of one homomorphism:
    the images of sqrt(2 R) and sqrt(R) lose their ratio sqrt(2), the pooled group then loses degenerate pairs and
    find_matches_brute_force fails."""
    args = [make(seed, length) for make, seed, length in SATURATED if make is sqrt2_args]
    assert all(find_matches_brute_force(a) for a in args)

    def own_bases(values):
        distinct = sorted({int(v) for v in values if int(v) > 1})
        return distinct, {v: (1, [k]) for k, v in enumerate(distinct)}
    monkeypatch.setattr(D, '_coprime_base_many', own_bases)
    assert not all(find_matches_brute_force(a) for a in args)


def test_mutation_a_skipped_fallback_is_caught(monkeypatch):
    """When no polynomial certificate applies, the bordering of minors decides; taking 'not in the span' instead of
    that fallback (or of a certificate that cannot decide) loses the degenerate pair."""
    args = sqrt2_args(0, 5)
    assert found_pairs(args) == {(1, 0): 1}
    with monkeypatch.context() as patch:
        patch.setattr(D, '_certified_span', lambda *a: None)
        assert found_pairs(args) == {(1, 0): 1}                     # the bordering of minors alone
        patch.setattr(D._SquareRootRows, 'in_span', lambda self, columns, x: (False, [], [], []))
        assert (1, 0) not in found_pairs(args)
    real = D._pinned_span
    monkeypatch.setattr(D, '_pinned_span', lambda *a: real(*a) or (False, None))
    assert (1, 0) not in found_pairs(args)


def test_the_bordering_is_planned_before_it_runs(monkeypatch):
    """prepare_find leaves the pairs that need the bordering of minors pending with their bound (fallback_bound),
    check_fallback refuses before the work when the bound does not fit beside the held bytes of a call, and
    finish_find gives the pairs of find."""
    from tenex._memory_plan import MemoryRefusal
    monkeypatch.setattr(D, '_certified_span', lambda *a: None)
    args = sqrt2_args(0, 5)
    n = args['data'].shape[0]
    prepared = D.prepare_find(np.arange(n), args)
    assert prepared['pending'] and D.fallback_bytes(prepared) > 0
    with pytest.raises(MemoryRefusal):
        D.check_fallback(prepared, held=1 << 62)
    D.check_fallback(prepared)
    i, j, sign = D.finish_find(prepared)
    assert {(int(a), int(b)): int(c) for a, b, c in zip(i, j, sign)} == found_pairs(args) == {(1, 0): 1}


def test_saturated_lag_copies_with_many_columns_need_no_bordering(monkeypatch):
    """Segments with fewer samples than columns, six conditions, history 2 of step 2, tau 2, source lags 1 and 2: the
    polynomial certificates decide every pair (the bordering of minors would take 2^18 column sets)."""
    def refuse(*args):
        raise AssertionError("the bordering of minors")
    monkeypatch.setattr(D.Checker, '_square_root_rows', refuse)
    args = periodic_args(0, length=20, n=6, segments=7, conditions=6, shift=3)
    args.update(history=2, history_step=2, tau=2, lags=(1, 2))
    found = found_pairs(args)
    assert found == brute_force(args) and (1, 0) in found


def test_mutation_a_decision_from_residues_is_caught(monkeypatch):
    """Pairs pass the filter that are not degenerate (a target whose future is a condition: s(x | 1, z) = 0), so
    taking every pair that passes as degenerate differs from the exact test."""
    args = periodic_args(0, length=12, conditions=2)
    args['conditions'][1, :-1] = args['data'][5, 1:]               # the future of target 5 is a condition
    found = found_pairs(args)
    assert found == brute_force(args) and (1, 0) in found and not any(t == 5 for _, t in found)
    monkeypatch.setattr(D.Checker, 'check', lambda self, s, t: (True, 1))
    assert found_pairs(args) != found


@pytest.mark.cuda
def test_the_pooled_flags_of_a_gpu_are_those_of_the_cpu():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    gen = torch.Generator().manual_seed(1)
    nus = [D.field_nonresidue(p) for p in D.PRIMES]
    for trial in range(20):
        nt, ns, l, m = (int(v) for v in torch.randint(1, 9, (4,), generator=gen))
        m += l

        def parts(rows):
            out = []
            for p in D.PRIMES:
                v = torch.randint(0, p, (rows, l, m), generator=gen)
                if trial % 2:
                    v[torch.rand(v.shape, generator=gen) < 0.8] = 0
                out.append(v)
            return out
        Ua, Ub, Ya, Yb = parts(nt), parts(nt), parts(ns), parts(ns)
        full = [torch.rand(nt, generator=gen) < 0.8 for _ in D.PRIMES]
        usable = [torch.rand(ns, generator=gen) < 0.8 for _ in D.PRIMES]
        cpu = D._field_module(False).degenerate_field_flags(Ua, Ub, full, Ya, Yb, usable, list(D.PRIMES), nus)
        gpu = D._field_module(True).degenerate_field_flags(*[[v.cuda() for v in group] for group in
                                                             (Ua, Ub, full, Ya, Yb, usable)], list(D.PRIMES), nus)
        assert torch.equal(cpu, gpu.cpu())
    for make, seed, length in SATURATED:
        args = make(seed, length)
        n = args['data'].shape[0]
        on_gpu = D.find(np.arange(n), args, torch.device('cuda'))
        assert all(np.array_equal(a, b) for a, b in zip(on_gpu, D.find(np.arange(n), args)))


def surrogate_marks(monkeypatch, data, conditions, segments, n_surrogates, shuffle, pooled=True):
    """(the sorted inputs of the degenerate surrogate pairs that the exact test found, their number of tests): a
    pipeline of GaussianTE and SurrogateTest on a GPU, with the pooled group of the filter, or without it."""
    import hashlib
    import tenex as tnx
    found, tests = [], [0]
    real = D.Checker.check

    def check(self, s, t):
        result = real(self, s, t)
        if self.data.shape[0] == 2:                  # (the tests of the surrogate pairs: two rows)
            tests[0] += 1
            if result[0]:
                found.append(hashlib.sha1(np.ascontiguousarray(self.data).tobytes() + repr(result).encode())
                             .hexdigest())
        return result
    with monkeypatch.context() as patch:
        patch.setattr(D.Checker, 'check', check)
        if not pooled:
            patch.setattr(D, 'pooled_needed', lambda counts, m: False)
        names = np.array([f"g{i}" for i in range(data.shape[0])])
        (tnx.GaussianTE(conditions=conditions, segments=segments, source_lags=(1,), history=1) |
         tnx.SurrogateTest(n_surrogates=n_surrogates, alpha=0.05, shuffle=shuffle))(
            tnx.ExpressionData(data, variable_names=names), device="cuda")
    return sorted(found), tests[0]


@pytest.mark.cuda
@pytest.mark.parametrize("shuffle", ["mirror", "circular"])
def test_the_surrogate_filter_finds_the_same_pairs_with_the_pooled_group(monkeypatch, shuffle):
    """Sparse series (one cell each, so that shifted pairs align by chance) over segments of 6 times (4 samples, m = 6
    with one condition): the block filter of the surrogate test with the pooled group finds the degenerate surrogate
    pairs that it finds without it, with fewer tests."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    x, cond, segments = sparse_surrogate_case()
    with_group, tests = surrogate_marks(monkeypatch, x, cond, segments, 5, shuffle)
    without, tests_without = surrogate_marks(monkeypatch, x, cond, segments, 5, shuffle, pooled=False)
    assert with_group == without and with_group and tests < tests_without


def sparse_surrogate_case():
    """Sparse series (one cell each, so that shifted pairs align by chance) over segments of 6 times (4 samples, m = 6
    with one condition)."""
    rng = np.random.default_rng(7)
    T, seg = 396, 6
    x = np.zeros((10, T), dtype=np.float32)
    for i in range(10):
        x[i, rng.integers(0, 2 * seg)] = float(rng.integers(1, 4))
    return x, rng.normal(size=(1, T)), list(range(0, T, seg))


@pytest.mark.cuda
def test_pooled_preparation_splits_before_allocating_all_targets(monkeypatch):
    """A tight byte limit should split the input before the first residue allocation."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from tenex.inference import gaussian_surrogate as gs
    n, T = 64, 200
    x = np.random.default_rng(42).normal(size=(n, T)).astype(np.float32)
    inputs = dict(data=x, sample_major=False, src_idx=np.arange(4), segments=np.arange(0, T, 5),
                  conditions=None, tau=1, history=1, history_step=1, source_lags=(1,), segment_standardize=True)
    settings = dict(n_surrogates=3, seed=2, shuffle_method="circular", min_distinct=3)
    run = gs._Run(inputs, settings, "crt", [0], np.zeros((4, n), np.float32))
    dev = gs._Device(run.module, 0, run.cond, run.geometry, None)
    assert run.filter_pooled()
    limit = run.exact_filter_least(segments=False, unit=(4, n)) + 32768
    monkeypatch.setattr(gs, "EXACT_FILTER_BYTES", limit)
    batches = []
    original = D.residue_rows

    def count(rows):
        batches.append(len(rows))
        return original(rows)

    monkeypatch.setattr(D, "residue_rows", count)
    # Stop when every series has been prepared. The following rank tests have separate workspaces.
    class Prepared(Exception):
        pass

    def check(rows, count, starts, ends, radicands):
        assert count == n + 4 * run.S
        assert all(row is not None for row in radicands)
        raise Prepared

    monkeypatch.setattr(D, "_FieldScales", check)
    D.prepare(dev.dev)
    start = torch.cuda.memory_allocated(dev.dev)
    torch.cuda.reset_peak_memory_stats(dev.dev)
    with pytest.raises(Prepared):
        run.mark_degenerate(dev, 0, n, 0, 4, None, candidates=[])
    assert sum(batches) == n + 4 * run.S and max(batches) < n
    assert torch.cuda.max_memory_allocated(dev.dev) - start <= limit


@pytest.mark.cuda
@pytest.mark.parametrize("shift_targets", [False, True])
def test_pooled_surrogates_retry_smaller_rows_and_preserve_order(monkeypatch, shift_targets):
    """Force failures while computing the segment sums of targets, conditions and sources."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from tenex.inference import gaussian_surrogate as gs
    x, cond, segments = sparse_surrogate_case()
    src = np.array([8, 2, 1, 6, 7, 0, 3])
    inputs = dict(data=x, sample_major=False, src_idx=src, segments=segments,
                  conditions=np.repeat(cond, 3, axis=0), tau=1, history=1, history_step=1,
                  source_lags=(1,), segment_standardize=True)
    settings = dict(n_surrogates=3, seed=1, shuffle_method="mirror", min_distinct=3)
    run = gs._Run(inputs, settings, "crt", [0], np.zeros((len(src), len(x)), np.float32),
                  shift_targets=shift_targets)
    dev = gs._Device(run.module, 0, run.cond, run.geometry, None)
    assert run.filter_pooled()

    def candidates():
        hits = []
        run.mark_degenerate(dev, 1, 10, 1, 6, None, candidates=hits)
        return sorted(tuple(row) for batch in hits for row in batch)

    expected = candidates()
    assert expected
    sizes = []
    original = D._segment_residue_sums

    def limited(rows, *args):
        sizes.append(len(rows))
        if len(rows) > 2:
            raise torch.cuda.OutOfMemoryError("test allocation limit")
        return original(rows, *args)

    monkeypatch.setattr(D, "_segment_residue_sums", limited)
    assert candidates() == expected
    assert [n for n in sizes if n > 2] == [9, 4, 3, 5]
    # The shared tables still have to fit when the input is split all the way to a single row.
    sizes.clear()
    minimum = run.exact_filter_least(made=True, segments=False, unit=(5, 9))
    monkeypatch.setattr(gs, "EXACT_FILTER_BYTES", minimum - 1)
    with pytest.raises(ValueError, match="pooled tables"):
        candidates()
    assert not sizes


@pytest.mark.cuda
def test_surrogate_pairs_left_to_the_minors_are_decided_after_the_exact_pass(monkeypatch):
    """Without the certificates the degenerate surrogate pairs need the bordering of minors: the exact pass before
    the scores holds them with their caches dropped, finish_marks decides them one at a time after its check, and
    the marks are those of the certificates."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from tenex.inference import gaussian_surrogate as GS
    x, cond, segments = sparse_surrogate_case()
    certified, _ = surrogate_marks(monkeypatch, x, cond, segments, 5, "mirror")
    pending = []
    real = GS._Run.finish_marks

    def finish(self, found_lists, held=0):
        pending.append(sum(len(found['pending']) for found in found_lists))
        assert all(not test._series and not test._vectors for found in found_lists for *_, test in found['pending'])
        return real(self, found_lists, held)
    monkeypatch.setattr(GS._Run, 'finish_marks', finish)
    monkeypatch.setattr(D, '_certified_span', lambda *a: None)
    minors, _ = surrogate_marks(monkeypatch, x, cond, segments, 5, "mirror")
    assert minors == certified and certified and sum(pending) > 0


@pytest.mark.cuda
def test_the_exact_pass_of_the_surrogate_test_leaves_the_host_arrays_of_its_passes(monkeypatch):
    """The exact test of the surrogate pairs runs before the host arrays of the passes and checks its host bytes
    (exact_host_bytes, at least the targets of one surrogate and the test of a pair) beside theirs: one byte short,
    the run refuses before its scores; at the edge it runs."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    import tenex as tnx
    from tenex import _memory_plan
    from tenex.inference import gaussian_surrogate as GS
    x, cond, segments = sparse_surrogate_case()
    seen, passes = {}, []
    real_check, real_apply = GS._Run.check_exact_host, GS._Run.apply_marks

    def check(self, held=0):
        seen['need'], seen['held'] = self.exact_host_bytes(), int(held)
        assert seen['need'] >= self.tb * self.T * 8 + self.pair_check_bytes() > 0 and seen['held'] > 0
        with monkeypatch.context() as patch:
            patch.setattr(_memory_plan, 'host_room', lambda: seen['need'] + seen['held'] - seen['short'])
            return real_check(self, held)
    monkeypatch.setattr(GS._Run, 'check_exact_host', check)
    monkeypatch.setattr(GS._Run, 'apply_marks', lambda *a: passes.append(1) or real_apply(*a))

    def run():
        names = np.array([f"g{i}" for i in range(x.shape[0])])
        return (tnx.GaussianTE(conditions=cond, segments=segments, source_lags=(1,), history=1) |
                tnx.SurrogateTest(n_surrogates=5, alpha=0.05))(tnx.ExpressionData(x, variable_names=names),
                                                               device="cuda")
    seen['short'] = 1
    with pytest.raises(ValueError, match="exact test of the surrogate pairs"):
        run()
    assert not passes
    seen['short'] = 0
    run()
    assert passes


@pytest.mark.cuda
def test_saturated_surrogate_units_take_seconds(monkeypatch):
    """13 conditions, history 4, source lags 1 to 4, segments of 40 times (35 samples < m = 36): no surrogate pair of
    random data reaches the exact test (each took about 0.9 s), within a time limit."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    import tenex as tnx
    tests = [0]
    real = D.Checker.check
    monkeypatch.setattr(D.Checker, 'check',
                        lambda self, s, t: (tests.__setitem__(0, tests[0] + (self.data.shape[0] == 2)),
                                            real(self, s, t))[1])
    rng = np.random.default_rng(3)
    T = 400
    x = rng.normal(size=(6, T)).astype(np.float32)
    t0 = time.perf_counter()
    (tnx.GaussianTE(conditions=rng.normal(size=(13, T)), segments=list(range(0, T, 40)), source_lags=(1, 2, 3, 4),
                    history=4) | tnx.SurrogateTest(n_surrogates=3, alpha=0.05))(
        tnx.ExpressionData(x, variable_names=np.array([f"g{i}" for i in range(6)])), device="cuda")
    assert time.perf_counter() - t0 < 120.0 and tests[0] == 0


def test_find_gives_the_same_pairs_with_and_without_the_pooled_group(monkeypatch):
    """The pooled group only leaves out pairs that are not degenerate: find gives the same pairs and signs when the
    group is not used (the filter of the segments alone)."""
    cases = [make(seed, length) for make, seed, length in SATURATED]
    with_group = [found_pairs(a) for a in cases]
    monkeypatch.setattr(D, 'pooled_needed', lambda counts, m: False)
    assert [found_pairs(a) for a in cases] == with_group


def joint_case(shift: int = 0):
    """Two segments with equal scales: in the first (6 samples) the column 2 is twice the column 1, so x = 3 a holds
    with one free parameter; the second (2 samples, fewer than the 3 columns) fixes it, x = c1 + c2 there (plus
    `shift` in its second sample, which leaves no solution)."""
    a = np.array([1, -2, 4, 0, 3, -1], dtype=object)
    first = np.array([[1] * 6, a, 2 * a, 3 * a], dtype=object)
    second = np.array([[1, 1], [5, 2], [-7, 3], [5 - 7, 2 + 3 + shift]], dtype=object)
    squares = [[0, 50, 50, 50], [0, 50, 50, 50]]
    return [first, second], squares, [10, 10]


def test_joint_pinning_decides_a_dependent_segment_beside_a_single_sample(monkeypatch):
    """No segment pins the coefficients alone (a dependent column in the long segment, two samples in the other):
    _pinned_joint fixes the free parameter with the second segment, inside the span with the signs of beta = (0, 1,
    1), and outside it when the second segment breaks the relation; without it no certificate decides."""
    locals_, squares, lengths = joint_case()
    found = D._certified_span(locals_, squares, lengths, [0, 1, 2], 3)
    assert found[0] and [int(v) for v in found[1]] == [0, 1, 1]
    locals_, squares, lengths = joint_case(shift=1)
    assert D._certified_span(locals_, squares, lengths, [0, 1, 2], 3)[0] is False
    monkeypatch.setattr(D, '_pinned_joint', lambda *a: None)
    locals_, squares, lengths = joint_case()
    assert D._pinned_span(locals_, squares, lengths, [0, 1, 2], 3) is None


def test_the_fallback_bound_holds_the_bordering(monkeypatch):
    """The bound of the bordering of minors (fallback_bound) is at least the peak of the Python allocations that it
    makes, for the pairs that reach it when the certificates are off."""
    import tracemalloc
    monkeypatch.setattr(D, '_certified_span', lambda *a: None)
    for make, seed, length in SATURATED[:3]:
        args = make(seed, length)
        checker = D.Checker(**args)
        n = args['data'].shape[0]
        for s in range(n):
            for t in range(n):
                if s == t:
                    continue
                checker.defer_fallback = True
                try:
                    checker.check(s, t)
                    continue
                except D.FallbackDeferred as deferred:
                    bound = deferred.bytes
                checker.defer_fallback = False
                tracemalloc.start()
                checker.check(s, t)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                assert 0 < peak <= bound


@pytest.mark.parametrize("x_values", [[2, 5, -1], [-3, 1, 4], [7, -2, 2]])
def test_square_pooled_systems_get_their_sign_by_cramer(x_values):
    """As many pooled samples as columns (segments of 2 and 1 samples, three columns, irrational scale ratios): the
    columns span the samples, and the sign of the coefficient of the last column from two determinants, proved
    nonzero in F_(p^2) and signed in intervals (_square_sign), is that of a float64 solve of the small system, as is
    the sign of the certificate (joint pinning here)."""
    first = np.array([[1, 1], [3, -2], [1, 4], x_values[:2]], dtype=object)
    second = np.array([[1], [-5], [2], x_values[2:]], dtype=object)
    squares = [[0, 70, 110, 130], [0, 204, 228, 276]]        # Q = L R
    lengths = [10, 12]
    locals_ = [first, second]
    found = D._certified_span(locals_, squares, lengths, [0, 1, 2], 3)
    assert found[0]
    real = np.array([[1.0] + [float(loc[c, r]) * (lengths[h] / squares[h][c]) ** 0.5 for c in (1, 2, 3)]
                     for h, loc in enumerate(locals_) for r in range(loc.shape[1])])
    beta = np.linalg.solve(real[:, :3], real[:, 3])
    assert D._square_sign(locals_, squares, lengths, [0, 1, 2], 3, 2) == int(np.sign(beta[2]))
    assert found[1] is None or int(found[1][2]) == int(np.sign(beta[2]))
