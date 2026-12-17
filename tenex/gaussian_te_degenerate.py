"""Pairs of the Gaussian TE whose partial correlation is exactly +-1 (gaussian_te.compute and the surrogate test).

The Gaussian TE of a pair is -0.5 log2(1 - r^2), and r = +-1 exactly when the target future x(t + tau) is a linear
combination of an intercept, the conditioning set z (the own lags of the target and the conditions at t + tau and t)
and the source (each of its lags) while it is not one of the intercept and z alone. Then the residual of the source
given z is proportional to that of the target future and the TE is +inf. Such pairs arise in sparse data, for example
a source and a target that are each nonzero in one cell, at adjacent cells of the time order. Floating-point moments
give them a finite value (or 0 below the residual floor) that depends on the rounding of the route, so they are
decided here exactly from the values of the input, never from a value of a route, and set to TE = +inf, partial
correlation +-1 (R = 1 for several source lags) and p-value 0 on every route.

Candidates (candidates). Every pair with |r| = 1 passes an exact filter of modular projections, and the pairs that pass
it are decided by the exact test below. The filter cannot miss such a pair (the proof is in the comment of PRIMES); a
pair that is not degenerate passes it only by chance (about 1 / 131,071 for each of two primes), and the test then
rejects it.

Test (Checker). A pair is degenerate when s(x | 1, z) > 0 and s(x | 1, z, y) = 0, with s(v | w) the residual sum of
squares of v given the columns w over the samples of the call (the Schur complement of the Gram matrix of the columns),
for the values the model reads: the input values, standardized within each segment by default. The Gram matrix is
built from the input values in exact integer arithmetic (every float32 or float64 value is an integer times a power
of two, and the powers of two of one series and the factors of a column are column scalings, which leave the residual
sums zero or not zero) and eliminated in rational numbers. With one segment, or with segment_standardize=False, the
model columns are affine maps of the input series and the pooled intercept is a column, so this decides the criterion
exactly. With several standardized segments, column i in segment g is (L_g v_i - S_ig) sqrt(L_g / Q_ig) up to its
power of two, with L_g the segment length, S_ig the sum of the series over the segment and Q_ig the sum of
(L_g v - S_ig)^2 there (the population standard deviation of the segment). When the ratio of sqrt(L_g / Q_ig) between
the segments is rational for every series (a perfect square test), a column scaling makes every entry rational.
Otherwise the minors of the model columns are sums of square roots of integers, decided exactly over a coprime base
(Checker.decide_square_roots): the criterion is exact in every case. A pair is first tested in rationals within every
segment (a necessary condition), then its target alone (Checker.target_explained, in rationals), and with interval
enclosures of the entries, which prove most residual sums nonzero without the square roots.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from fractions import Fraction

import numpy as np
import torch



def _integers(values: np.ndarray):
    """(positions of the nonzero values, their integers as a Python int array, exponent E): value = integer * 2^E
    exactly for every value (float64 input, so float32 values too)."""
    nz = np.flatnonzero(values)
    if nz.size == 0:
        return nz, np.empty(0, dtype=object), 0
    mantissa, exponent = np.frexp(values[nz])
    m = (mantissa * 2.0 ** 53).astype(np.int64)          # exact: |mantissa| in [0.5, 1)
    e = exponent.astype(np.int64) - 53
    low = m & -m                                          # the lowest set bit (positive)
    zeros = np.round(np.log2(low.astype(np.float64))).astype(np.int64)
    m = m >> zeros                                        # exact: divisible
    e = e + zeros
    base = int(e.min())
    shift = e - base
    ints = np.array([int(a) << int(s) for a, s in zip(m.tolist(), shift.tolist())], dtype=object)
    return nz, ints, base


class _Samples:
    """The samples of a call: sample k at time t of segment g (lag pairs within the segment)."""

    def __init__(self, starts: np.ndarray, n_time: int, tau: int, lead: int):
        a = np.asarray(starts, dtype=np.int64)
        b = np.append(a[1:], n_time)
        self.starts, self.ends = a, b
        self.counts = np.maximum(0, b - a - lead - tau)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)
        self.n = int(self.offsets[-1])
        self.tau, self.lead = int(tau), int(lead)

    def column(self, times: np.ndarray, ints: np.ndarray, delta: int):
        """Sample positions (ascending) and values of the column that reads the series at t + delta, from the
        nonzero times of the series and their integers."""
        t = times - delta
        g = np.searchsorted(self.starts, t, side='right') - 1
        ok = g >= 0
        g = np.where(ok, g, 0)
        first = self.starts[g] + self.lead
        ok &= (t >= first) & (t < first + self.counts[g])
        k = self.offsets[g] + (t - first)
        return k[ok], ints[ok]

    def segment_of(self, positions: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.offsets, positions, side='right') - 1


_INT64_SAFE = 1 << 62


def _vector(positions, values):
    """A column as (positions, Python int values, the same as int64 or None, the largest magnitude)."""
    top = max(int(values.max()), -int(values.min())) if len(values) else 0
    fast = np.asarray(values, dtype=np.int64) if top < _INT64_SAFE else None
    return positions, values, fast, top


def _products(a, b):
    """(common positions, the products of the values there), in int64 when no sum of them can overflow it."""
    pa, va, fa, ta = a
    pb, vb, fb, tb = b
    if len(pa) == 0 or len(pb) == 0:
        return None
    common, ia, ib = np.intersect1d(pa, pb, assume_unique=True, return_indices=True)
    if len(common) == 0:
        return None
    if fa is not None and fb is not None and ta * tb * len(common) < _INT64_SAFE:
        return common, fa[ia] * fb[ib]
    return common, va[ia] * vb[ib]


def _values(v):
    """(positions, values) of a column, the values in int64 when their sum cannot overflow it."""
    pos, values, fast, top = v
    return (pos, fast) if fast is not None and top * max(1, len(pos)) < _INT64_SAFE else (pos, values)


def _dot(a, b) -> int:
    found = _products(a, b)
    return 0 if found is None else int(found[1].sum())


def _segment_sums(samples: _Samples, positions, values) -> dict:
    """{segment: sum of the values at its sample positions} (Python ints)."""
    if len(positions) == 0:
        return {}
    seg = samples.segment_of(positions)
    keys, first = np.unique(seg, return_index=True)
    sums = np.add.reduceat(values, first) if len(values) else []
    return {int(k): int(s) for k, s in zip(keys, sums)}


def _segment_dot(samples: _Samples, a, b) -> dict:
    found = _products(a, b)
    return {} if found is None else _segment_sums(samples, *found)


# Odd primes for the quadratic characters of _characters: a perfect square is a residue (or 0) modulo each of them.
_CHARACTER_PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
                     101, 103, 107, 109, 113, 127, 131, 137)


def _characters(value: int) -> tuple:
    """(nonresidue bits, zero bits) of a positive integer over _CHARACTER_PRIMES: the product of two integers is not a
    square when one of them is a quadratic nonresidue and the other a nonzero residue modulo one of the primes."""
    nonresidue = zero = 0
    for k, p in enumerate(_CHARACTER_PRIMES):
        r = value % p
        if r == 0:
            zero |= 1 << k
        elif pow(r, (p - 1) // 2, p) != 1:
            nonresidue |= 1 << k
    return nonresidue, zero


def _is_square(value: Fraction):
    """The rational square root of a non-negative rational, or None when it is irrational."""
    p, q = value.numerator, value.denominator
    rp, rq = math.isqrt(p), math.isqrt(q)
    if rp * rp == p and rq * rq == q:
        return Fraction(rp, rq)
    return None


def _residuals(gram, columns: list):
    """Elimination of the symmetric Gram matrix in the order of ``columns`` (indices into gram): the residual sums
    s(c_k | c_0 .. c_(k-1)) as the pivots, and the matrix after each step. An exact zero pivot (or one at or below
    tolerance times the diagonal of its column, for high-precision values) marks a column in the span of the
    previous ones, whose entries are then zero and which is skipped. Returns (pivots, the residual covariances of
    every column with the column of each step before that step, the residual sum of the last column before each
    step)."""
    q = len(columns)
    a = [[gram[i][j] for j in columns] for i in columns]
    diag = [a[k][k] for k in range(q)]
    pivots, cross, last = [], [], []
    for k in range(q):
        last.append(a[q - 1][q - 1])
        d = a[k][k]
        zero = d == 0
        pivots.append(0 if zero else d)
        cross.append([a[i][k] for i in range(q)])
        if zero:
            continue
        for i in range(k + 1, q):
            f = a[i][k] / d
            if f == 0:
                continue
            for j in range(k + 1, q):
                a[i][j] = a[i][j] - f * a[k][j]
    return pivots, cross, last


def _residuals_integer(gram, q: int):
    """_residuals of an integer Gram matrix by Bareiss elimination (exact integer divisions): the entries after step k
    are the residual sums and covariances times the product of the earlier positive pivots, so zero tests and signs
    are those of _residuals. A zero pivot marks a column in the span of the earlier ones; its row and column of the
    residual matrix are zero, so it is skipped and the divisor stays the last nonzero pivot."""
    a = [[int(gram[i][j]) for j in range(q)] for i in range(q)]
    pivots, cross, last = [], [], []
    prev = 1
    for k in range(q):
        last.append(a[q - 1][q - 1])
        d = a[k][k]
        pivots.append(d)
        cross.append([a[i][k] for i in range(q)])
        if d == 0:
            continue
        for i in range(k + 1, q):
            f = a[i][k]
            row = a[i]
            pk = a[k]
            for j in range(k + 1, q):
                row[j] = (d * row[j] - f * pk[j]) // prev
        prev = d
    return pivots, cross, last


def _interval_nonzero(gram, q: int) -> bool:
    """Whether the elimination of an interval Gram matrix (mpmath intervals) proves the last residual sum nonzero:
    False when a pivot or that sum has an enclosure that holds 0 (undecided)."""
    import mpmath
    a = [[mpmath.iv.mpf(gram[i][j]) for j in range(q)] for i in range(q)]
    for k in range(q - 1):
        d = a[k][k]
        if d.a == 0 and d.b == 0:
            continue                     # exactly 0: a column in the span of the earlier ones (a zero row)
        if not (d.a > 0):
            return False
        for i in range(k + 1, q):
            f = a[i][k] / d
            for j in range(k + 1, q):
                a[i][j] = a[i][j] - f * a[k][j]
    last = a[q - 1][q - 1]
    return bool(last.a > 0 or last.b < 0)


def _coprime_base(values) -> list:
    """Pairwise coprime integers > 1, none of them a perfect square, such that every given positive integer is a
    product of their powers (split by greatest common divisors until coprime, then squares by their roots)."""
    pending = sorted({int(v) for v in values if int(v) > 1})
    base = []
    while pending:
        x = pending.pop()
        for k, b in enumerate(base):
            g = math.gcd(x, b)
            if g > 1:
                break
        else:
            base.append(x)
            continue
        if x == b:
            continue                                   # in the base already
        base.pop(k)
        pending.extend(v for v in (g, x // g, b // g) if v > 1)
    out = []
    for b in base:
        r = math.isqrt(b)
        while r * r == b:
            b, r = r, math.isqrt(r)
        out.append(b)
    return sorted(out)


class _SquareRoots:
    """Exact sums of square roots of integers over a coprime base B (pairwise coprime integers, none a perfect
    square). A sum is a dict {mask: c} for the sum of c sqrt(P(mask)), with P(mask) the product of the elements of B
    in the bit mask and c a nonzero integer. A product of pairwise coprime integers is a square only when each of
    them is, so the classes of the P(mask) are distinct and their square roots linearly independent over the
    rationals: a sum is 0 exactly when it is empty. A product of two terms is c c' P(m & m') sqrt(P(m ^ m'))."""

    def __init__(self, values):
        self.base = _coprime_base(values)
        self._products = {0: 1}
        self._roots = {}

    def product(self, mask: int) -> int:
        found = self._products.get(mask)
        if found is None:
            found, rest = 1, mask
            while rest:
                low = rest & -rest
                found *= self.base[low.bit_length() - 1]
                rest ^= low
            self._products[mask] = found
        return found

    def root(self, value: int) -> tuple:
        """(f, mask) with sqrt(value) = f sqrt(P(mask)) for a positive integer of the given values."""
        found = self._roots.get(value)
        if found is None:
            f, mask, rest = 1, 0, int(value)
            for k, b in enumerate(self.base):
                if rest == 1:
                    break
                e = 0
                while rest % b == 0:
                    rest //= b
                    e += 1
                if e:
                    f *= b ** (e // 2)
                    if e % 2:
                        mask |= 1 << k
            if rest != 1:
                raise ValueError("a value outside the coprime base")
            found = (f, mask)
            self._roots[value] = found
        return found

    def times(self, out: dict, coefficient: int, mask: int, total: dict) -> None:
        """out += coefficient sqrt(P(mask)) total."""
        for m, c in total.items():
            k = mask ^ m
            v = out.get(k, 0) + coefficient * c * self.product(mask & m)
            if v:
                out[k] = v
            else:
                out.pop(k, None)

    def sign(self, total: dict) -> int:
        """The sign of a nonzero sum: evaluated in intervals with increasing precision until 0 is excluded."""
        import mpmath
        if not total:
            raise ValueError("the sign of a sum that is 0")
        bits = 128
        while True:
            with mpmath.workprec(bits):
                v = mpmath.iv.mpf(0)
                for m, c in total.items():
                    v += mpmath.iv.mpf(c) * mpmath.iv.sqrt(mpmath.iv.mpf(self.product(m)))
                if v.a > 0:
                    return 1
                if v.b < 0:
                    return -1
            bits *= 2


def _log2(value: int) -> float:
    """log2 of a positive integer (any size)."""
    shift = max(0, value.bit_length() - 60)
    return math.log2(value >> shift) + shift


def _numeric_pivots(approx: np.ndarray, columns: list) -> list:
    """(row, column) pivots of a Gaussian elimination of approx[:, columns] in float64 (the largest entry of each
    column among the rows left, the columns in order, a column skipped when that entry is at most 2^-30 of its
    largest entry before the elimination). The pivots only order the exact work: every minor is decided exactly.
    float64 because the threshold 2^-30 is below the resolution of float32 (2^-24); a wrong pivot costs only an
    exact minor more."""
    a = np.array(approx[:, columns], dtype=np.float64)
    top = np.abs(a).max(axis=0) if len(a) else np.zeros(len(columns))
    a /= np.where(top > 0, top, 1.0)
    used = np.zeros(len(a), dtype=bool)
    pivots = []
    for k, c in enumerate(columns):
        size = np.where(used, 0.0, np.abs(a[:, k]))
        if len(size) == 0:
            break
        i = int(size.argmax())
        if not size[i] > 2.0 ** -30:
            continue
        f = a[:, k] / a[i, k]
        f[i] = 0.0
        a -= f[:, None] * a[i][None, :]
        used[i] = True
        pivots.append((i, c))
    return pivots


def _extend_minors(field: _SquareRoots, level: dict, row: list, n: int, t: int) -> dict:
    """The t x t minors of the rows so far and row (the last row) for every set of t of the n columns (bit masks),
    from the minors of t - 1 columns of the rows so far (Laplace expansion along the new row)."""
    import itertools
    out = {}
    for chosen in itertools.combinations(range(n), t):
        total = {}
        full = sum(1 << c for c in chosen)
        for pos, c in enumerate(chosen):
            coefficient, mask = row[c]
            prev = level.get(full & ~(1 << c))
            if coefficient and prev:
                field.times(total, coefficient if (t - 1 + pos) % 2 == 0 else -coefficient, mask, prev)
        if total:
            out[full] = total
    return out


class _SquareRootRows:
    """Rows that span the row space of the model columns of a pair with several standardized segments, and the
    exact span test of a column over them (Checker.decide_square_roots)."""

    def __init__(self, field: _SquareRoots, grams: list, scales: list, approx: np.ndarray):
        self.field, self.grams, self.scales, self.approx = field, grams, scales, approx
        n = len(scales[0]) if scales else 0
        self.n = n
        self.rows = [(g, i, [(int(grams[g][i][c]) * scales[g][c][0], scales[g][c][1]) for c in range(n)])
                     for g in range(len(grams)) for i in range(n)]
        self._kernels = {}

    def _kernel_rows(self, g: int, chosen: tuple):
        """The nonzero rows (Fractions) of the reduced row echelon form of the Gram matrix of segment g on the
        columns chosen: a vector of those columns is in the null space of the samples of g exactly when every row
        gives 0."""
        key = (g, chosen)
        found = self._kernels.get(key)
        if found is None:
            a = [[Fraction(int(self.grams[g][r][c])) for c in chosen] for r in chosen]
            lead = 0
            for col in range(len(chosen)):
                pick = next((r for r in range(lead, len(a)) if a[r][col] != 0), None)
                if pick is None:
                    continue
                a[lead], a[pick] = a[pick], a[lead]
                d = a[lead][col]
                a[lead] = [v / d for v in a[lead]]
                for r in range(len(a)):
                    if r != lead and a[r][col] != 0:
                        f = a[r][col]
                        a[r] = [v - f * w for v, w in zip(a[r], a[lead])]
                lead += 1
            found = a[:lead]
            self._kernels[key] = found
        return found

    def failing_row(self, level: dict, J: list, j: int):
        """With the r x r minors (level) of the rows I of a nonsingular minor on the columns J: the index of a row
        whose bordered minor with column j is not 0, or None when every row gives 0 (j in the span of J when J is
        a basis). The bordered minor of row (g, i) is sum over c of G_g[i, c] T_gc, with T_gc the cofactor times
        the scale of column c in segment g: it is 0 for every row of g exactly when the coefficients of every
        square root class of the T_gc form a null vector of the samples of g."""
        chosen = tuple(sorted(J + [j]))
        r = len(J)
        full = sum(1 << c for c in chosen)
        cofactors = [(pos, c, level.get(full & ~(1 << c))) for pos, c in enumerate(chosen)]
        for g in range(len(self.grams)):
            classes = {}
            for pos, c, cofactor in cofactors:
                coefficient, mask = self.scales[g][c]
                if not cofactor or not coefficient:
                    continue
                part = {}
                self.field.times(part, coefficient if (r + pos) % 2 == 0 else -coefficient, mask, cofactor)
                for e, v in part.items():
                    classes.setdefault(e, {})[pos] = v
            if not classes:
                continue
            echelon = self._kernel_rows(g, chosen)
            for vector in classes.values():
                for row in echelon:
                    if sum(w * vector.get(pos, 0) for pos, w in enumerate(row) if w):
                        # a row of the Gram matrix of g whose bordered minor is not 0
                        for i in chosen:
                            if sum(int(self.grams[g][i][c]) * vector.get(pos, 0) for pos, c in enumerate(chosen)):
                                return g * self.n + i
        return None

    def in_span(self, columns: list, x: int):
        """(x in the span of the columns, rows I, columns J, the minors of each order of the rows I): exact, with
        a nonsingular minor A_IJ of the largest order (the bordering theorem: the rank is |J| when every bordered
        minor of A_IJ with another column vanishes). The pivots of a float64 elimination are tried first, each
        kept only when its minor is not 0, and every column that a row shows outside the span of J is added."""
        n = self.n
        levels = [{0: {0: 1}}]
        I, J = [], []
        for i, c in _numeric_pivots(self.approx, columns):
            new = _extend_minors(self.field, levels[-1], self.rows[i][2], n, len(I) + 1)
            if sum(1 << v for v in J + [c]) in new:
                levels.append(new)
                I.append(i)
                J.append(c)
        while True:
            for c in columns:
                if c in J:
                    continue
                i = self.failing_row(levels[-1], J, c)
                if i is not None:
                    levels.append(_extend_minors(self.field, levels[-1], self.rows[i][2], n, len(I) + 1))
                    I.append(i)
                    J.append(c)
                    break
            else:
                break
        return self.failing_row(levels[-1], J, x) is None, I, J, levels


class Checker:
    """The exact criterion for the pairs of one call (module docstring)."""

    def __init__(self, data: np.ndarray, conditions: np.ndarray, starts: np.ndarray, n_time: int, *, tau: int,
                 history: int, history_step: int, lags: tuple, segment_standardize: bool, sample_major: bool):
        self.data, self.sample_major = data, bool(sample_major)
        self.conditions = np.zeros((0, n_time)) if conditions is None else np.asarray(conditions, dtype=np.float64)
        self.lags = tuple(int(v) for v in lags)
        lead = max((int(history) - 1) * int(history_step), max(self.lags))
        self.samples = _Samples(starts, n_time, tau, lead)
        self.tau, self.history, self.step = int(tau), int(history), int(history_step)
        self.segmented = bool(segment_standardize) and len(self.samples.starts) > 1
        self._series = {}
        self._vectors = {}
        self._explained = {}

    def _column(self, key, delta):
        """The column of a series at t + delta over the samples (_vector), made once."""
        found = self._vectors.get((key, delta))
        if found is None:
            times, ints = self._series_of(key)[:2]
            found = _vector(*self.samples.column(times, ints, delta))
            self._vectors[(key, delta)] = found
        return found

    def _series_of(self, key):
        """(nonzero times, integers, the sums S and the centered squares Q of the series over each whole segment):
        ('v', variable) or ('c', condition)."""
        if key in self._series:
            return self._series[key]
        kind, index = key
        if kind == 'v':
            row = self.data[:, index] if self.sample_major else self.data[index]
        else:
            row = self.conditions[index]
        values = np.asarray(row, dtype=np.float64)
        times, ints, _ = _integers(values)
        sums = squares = None
        if self.segmented:
            sums, squares = {}, {}
            seg = np.searchsorted(self.samples.starts, times, side='right') - 1
            for g in range(len(self.samples.starts)):
                part = ints[seg == g]
                length = int(self.samples.ends[g] - self.samples.starts[g])
                s = int(part.sum()) if len(part) else 0
                s2 = int((part * part).sum()) if len(part) else 0
                sums[g] = s
                squares[g] = length * length * s2 - length * s * s     # sum over the segment of (L v - S)^2
        out = (times, ints, sums, squares)
        self._series[key] = out
        return out

    def _columns(self, source: int, target: int):
        """[(series key, delta)] of the columns: the conditioning set, the source lags and the target future."""
        z = [(('v', target), -j * self.step) for j in range(self.history)]
        for r in range(self.conditions.shape[0]):
            z += [(('c', r), self.tau), (('c', r), 0)]
        y = [(('v', source), -lag) for lag in self.lags]
        return z, y, [(('v', target), self.tau)]

    def _gram_global(self, cols):
        """Exact Gram matrix of [intercept] + cols (raw integer series, intercept)."""
        vecs = []
        for key, delta in cols:
            vecs.append(self._column(key, delta))
        q = len(vecs) + 1
        gram = [[0] * q for _ in range(q)]
        gram[0][0] = self.samples.n
        for i, v in enumerate(vecs):
            s = int(v[1].sum()) if len(v[1]) else 0
            gram[0][i + 1] = gram[i + 1][0] = s
            for j in range(i, len(vecs)):
                d = _dot(v, vecs[j])
                gram[i + 1][j + 1] = gram[j + 1][i + 1] = d
        return gram, None

    def _gram_segmented(self, cols):
        """Gram matrix of [intercept] + cols with several standardized segments: exact rationals when the scale
        ratios between the segments are rational for every series (field None), else the enclosures of the
        entries (mpmath intervals at the working precision, field 'interval'; decide_square_roots decides such a
        pair exactly)."""
        samples = self.samples
        vecs, keys = [], []
        for key, delta in cols:
            vecs.append(self._column(key, delta))
            keys.append(key)
        n_seg = len(samples.starts)
        lengths = (samples.ends - samples.starts).astype(np.int64)
        counts = samples.counts
        # the scale sqrt(L_g / Q_kg) of every series in each segment where it varies, as a rational ratio to that
        # of its first such segment when every ratio is rational
        ratio = {}
        exact = True
        for key in set(keys):
            _, _, _, squares = self._series_of(key)
            ref = None
            r = {}
            for g in range(n_seg):
                if squares[g] == 0:
                    continue
                if ref is None:
                    ref = g
                    r[g] = Fraction(1)
                    continue
                root = _is_square(Fraction(int(lengths[g]) * squares[ref], int(lengths[ref]) * squares[g]))
                if root is None:
                    exact = False
                    break
                r[g] = root
            ratio[key] = r
            if not exact:
                break
        field = None if exact else 'interval'
        if field == 'interval':
            import mpmath
            iv = mpmath.iv

        def scale(key, g):
            return ratio[key].get(g, 0)

        def term(ki, kj, g, u):
            """f_i f_j u in segment g (kj None: f_i u, the intercept row)."""
            if exact:
                f = scale(ki, g) * (1 if kj is None else scale(kj, g))
                return f * u
            qi = self._series_of(ki)[3][g]
            qj = 1 if kj is None else self._series_of(kj)[3][g]
            top = int(lengths[g]) if kj is None else int(lengths[g]) ** 2
            return iv.mpf(u) * iv.sqrt(iv.mpf(top) / iv.mpf(qi * qj))

        def varies(key, g):
            return self._series_of(key)[3][g] != 0

        def accumulate(total, value):
            return total + value
        # sums over the samples of each segment: of each column, and of the products of two columns
        col_sums = [_segment_sums(samples, *_values(v)) for v in vecs]
        q = len(vecs) + 1
        zero = 0
        gram = [[zero] * q for _ in range(q)]
        gram[0][0] = samples.n
        for i, v in enumerate(vecs):
            si = self._series_of(keys[i])[2]
            total = zero
            for g in range(n_seg):
                if counts[g] == 0 or not varies(keys[i], g):
                    continue
                u = int(lengths[g]) * col_sums[i].get(g, 0) - si[g] * int(counts[g])     # sum of L v - S
                if u:
                    total = accumulate(total, term(keys[i], None, g, u))
            gram[0][i + 1] = gram[i + 1][0] = total
            for j in range(i, len(vecs)):
                sj = self._series_of(keys[j])[2]
                cross = _segment_dot(samples, v, vecs[j])
                total = zero
                for g in range(n_seg):
                    if counts[g] == 0 or not varies(keys[i], g) or not varies(keys[j], g):
                        continue
                    length = int(lengths[g])
                    u = (length * length * cross.get(g, 0) - length * sj[g] * col_sums[i].get(g, 0)
                         - length * si[g] * col_sums[j].get(g, 0) + si[g] * sj[g] * int(counts[g]))
                    if u:
                        total = accumulate(total, term(keys[i], keys[j], g, u))
                gram[i + 1][j + 1] = gram[j + 1][i + 1] = total
        return gram, field

    def _within_segments(self, cols) -> bool:
        """Whether in every segment the last column lies in the span of the intercept and the other columns over the
        samples of that segment (exact integers). A segment where the last column is constant passes (the
        intercept). The others are read one at a time (their columns as Python integers) until one fails."""
        samples = self.samples
        vecs = [self._column(key, delta) for key, delta in cols]
        positions, values = vecs[-1][0], vecs[-1][1]
        q = len(vecs) + 1
        keys, first, nonzero = np.unique(samples.segment_of(positions), return_index=True, return_counts=True)
        for g, f, c in zip(keys.tolist(), first.tolist(), nonzero.tolist()):
            count = int(samples.counts[g])
            if c == count and all(values[f + t] == values[f] for t in range(1, c)):
                continue                       # every sample of the segment nonzero with one value
            start = int(samples.offsets[g])
            local = np.zeros((len(vecs), count), dtype=object)
            for i, v in enumerate(vecs):
                lo, hi = np.searchsorted(v[0], (start, start + count))
                local[i, v[0][lo:hi] - start] = v[1][lo:hi]          # Python integers
            products = local.dot(local.T)
            sums = local.sum(axis=1)
            gram = [[count] + [int(v) for v in sums]]
            gram += [[int(sums[i])] + [int(v) for v in products[i]] for i in range(len(vecs))]
            if _residuals_integer(gram, q)[0][-1] != 0:
                return False
        return True

    def target_columns(self, target: int, segments) -> list | None:
        """Exact rank analysis of the target columns [intercept, z, future] over the samples of the given segments
        (raw columns: within one segment, or over the pooled samples, the model columns are affine maps of them):
        None when the future lies in the span of the others, else the positions (0 the intercept, 1.. the columns
        of z) of the columns that are independent of the ones before them."""
        z, _, x = self._columns(target, target)
        cols = z + x
        samples = self.samples
        vecs = [self._column(key, delta) for key, delta in cols]
        segs = set(int(g) for g in segments)
        q = len(vecs) + 1

        def total(d):
            return sum(v for g, v in d.items() if g in segs)
        gram = [[0] * q for _ in range(q)]
        gram[0][0] = int(sum(int(samples.counts[g]) for g in segs))
        for i in range(len(vecs)):
            gram[0][i + 1] = gram[i + 1][0] = int(total(_segment_sums(samples, *_values(vecs[i]))))
            for j in range(i, len(vecs)):
                gram[i + 1][j + 1] = gram[j + 1][i + 1] = int(total(_segment_dot(samples, vecs[i], vecs[j])))
        pivots = _residuals_integer(gram, q)[0]
        if pivots[-1] == 0:
            return None
        return [i for i in range(q - 1) if pivots[i] != 0]

    def target_explained(self, target: int) -> bool:
        """Whether the target future x lies in the span of the intercept and the own lags of the target over the
        samples of the call (exact). Then s(x | 1, z) = 0 for every conditioning set z that holds the own lags, and
        no pair with this target is degenerate. Cached for each target.

        With one segment, or with segment_standardize=False, the model columns are affine maps of the input series
        and the test is the rank of the integer Gram matrix. With several standardized segments the columns of the
        target in segment g are a_g w with w = L_g v - S_g (integers) and a_g = sqrt(L_g / Q_g) (0 where the series
        is constant over the whole segment), and the intercept is 1. A segment with samples where a_g = 0 forces the
        coefficient of the intercept to 0. In the other segments the rows divided by a_g leave the own lags and x as
        integer columns and make the intercept a column u with the value sqrt(Q_g / L_g) in segment g, that is
        u = sum over the square classes e of these values of sqrt(e) u_e with rational columns u_e. With r_x and r_e
        the residuals of x and of u_e given the own lags (rational), x lies in the span when r_x = 0, or (when the
        intercept is not forced to 0) when every r_e is a rational multiple m_e r_x and some m_e is not 0. This is
        also necessary, because square roots of rationals of distinct square classes are linearly independent over
        the rationals: x - t u in the span of the own lags with t != 0 gives r_x / t = sum of sqrt(e) r_e."""
        target = int(target)
        found = self._explained.get(target)
        if found is not None:
            return found
        key = ('v', target)
        _, _, sums, squares = self._series_of(key)
        vecs = [self._column(key, -j * self.step) for j in range(self.history)] + [self._column(key, self.tau)]
        samples = self.samples
        q = len(vecs)                                  # the own lags and x
        n_seg = len(samples.starts)
        if not self.segmented:
            gram = [[0] * (q + 1) for _ in range(q + 1)]
            gram[0][0] = samples.n
            for i in range(q):
                gram[0][i + 1] = gram[i + 1][0] = int(vecs[i][1].sum()) if len(vecs[i][1]) else 0
                for j in range(i, q):
                    gram[i + 1][j + 1] = gram[j + 1][i + 1] = _dot(vecs[i], vecs[j])
            found = _residuals_integer(gram, q + 1)[0][-1] == 0
            self._explained[target] = found
            return found
        lengths = (samples.ends - samples.starts).astype(np.int64)
        counts = samples.counts
        live = [g for g in range(n_seg) if counts[g] > 0 and squares[g] != 0]
        forced = any(counts[g] > 0 and squares[g] == 0 for g in range(n_seg))
        col_sums = [_segment_sums(samples, *_values(v)) for v in vecs]

        def column_sum(i, g):
            """The sum of w = L_g v - S_g of column i over the samples of segment g."""
            return int(lengths[g]) * col_sums[i].get(g, 0) - sums[g] * int(counts[g])
        gram = [[0] * q for _ in range(q)]
        for i in range(q):
            for j in range(i, q):
                cross = _segment_dot(samples, vecs[i], vecs[j])
                total = 0
                for g in live:
                    length = int(lengths[g])
                    total += (length * length * cross.get(g, 0) - length * sums[g] * col_sums[j].get(g, 0)
                              - length * sums[g] * col_sums[i].get(g, 0) + sums[g] * sums[g] * int(counts[g]))
                gram[i][j] = gram[j][i] = total
        # the square classes of Q_g / L_g (of Q_g L_g): segment g of the class of segment h has the value
        # sqrt(Q_g / L_g) = f sqrt(Q_h / L_h) with f = sqrt(Q_g L_g Q_h L_h) / (L_g Q_h)
        classes = []                                   # [(Q_h L_h, Q_h, its characters, [(g, f)])]
        for g in live:
            radicand = squares[g] * int(lengths[g])
            mark = _characters(radicand)
            for rep, q_h, mark_h, members in classes:
                if (mark[0] ^ mark_h[0]) & ~(mark[1] | mark_h[1]):
                    continue                           # a quadratic nonresidue modulo a prime: not a square
                root = math.isqrt(radicand * rep)
                if root * root == radicand * rep:
                    members.append((g, Fraction(root, int(lengths[g]) * q_h)))
                    break
            else:
                classes.append((radicand, squares[g], mark, [(g, Fraction(1))]))

        def trailing(column, diagonal):
            """The trailing 2 x 2 entries (x, x), (x, u) and (u, u) after the own lags are eliminated from the
            integer Gram matrix of [own lags, x, u] (Bareiss: every entry times one positive factor)."""
            a = [row[:] + [column[i]] for i, row in enumerate(gram)] + [list(column) + [diagonal]]
            size = q + 1
            prev = 1
            for k in range(q - 1):
                d = a[k][k]
                if d == 0:
                    continue
                for i in range(k + 1, size):
                    f = a[i][k]
                    row = a[i]
                    for j in range(k + 1, size):
                        row[j] = (d * row[j] - f * a[k][j]) // prev
                prev = d
            return a[q - 1][q - 1], a[q - 1][q], a[q][q]
        r_xx = trailing([0] * q, 0)[0]
        if r_xx == 0:
            found = True                               # x in the span of the own lags
        elif forced or not classes:
            found = False
        else:
            found, some = True, False
            for _, _, _, members in classes:
                scale = math.lcm(*(f.denominator for _, f in members))
                column = [0] * q
                diagonal = 0
                for g, f in members:
                    c = int(f * scale)                 # u_e times scale in segment g (an integer)
                    diagonal += c * c * int(counts[g])
                    for i in range(q):
                        column[i] += c * column_sum(i, g)
                xx, xu, uu = trailing(column, diagonal)
                if uu * xx != xu * xu:
                    found = False
                    break
                some = some or uu != 0
            found = found and some
        self._explained[target] = found
        return found

    def decide_square_roots(self, cols, nz: int, ny: int):
        """(degenerate, sign) of the columns [intercept] + cols (z, y, x) with several standardized segments whose
        scale ratios are not all rational: x in the span of [1, z, y] and not of [1, z], exactly, over rows that
        span the samples (for each segment the rows of the integer Gram matrix G_g of [1, w_1, ...] over its
        samples, w = L_g v - S_g, the column c times the scale sqrt(L_g / Q_cg) of its series, the rows of a
        segment times the least common multiple of its Q_cg). Every minor is a sum of products of one entry of
        each row, a sum of square roots over a coprime base of the L_g Q_cg (_SquareRoots), and the span test
        takes minors of at most the number of columns plus one (_SquareRootRows.in_span): the work grows with the
        number of segments times a power of the number of columns, never with the number of square roots. With
        one source lag the sign of r is that of the coefficient of y (Cramer: a ratio of two minors)."""
        conditions = self.conditions.shape[0] > 0
        if not conditions and self.target_explained(int(cols[-1][0][1])):
            return False, 0                            # x in the span of [1, z] (z the own lags)
        samples = self.samples
        lengths = (samples.ends - samples.starts).astype(np.int64)
        keys = [None] + [key for key, _ in cols]
        vecs = [None] + [self._column(key, delta) for key, delta in cols]
        n = len(keys)
        live = [g for g in range(len(samples.starts)) if samples.counts[g] > 0]
        radicands = [int(lengths[g]) * self._series_of(key)[3][g] for key in set(keys[1:]) for g in live
                     if self._series_of(key)[3][g] != 0]
        field = _SquareRoots(radicands)
        grams, scales, approx = [], [], []
        for g in live:
            start, count, length = int(samples.offsets[g]), int(samples.counts[g]), int(lengths[g])
            local = np.zeros((n, count), dtype=object)
            local[0] = 1
            squares = [self._series_of(key)[3][g] if key is not None else 0 for key in keys]
            rho = math.lcm(*(q for q in squares if q)) if any(squares) else 1
            scale, logs = [(rho, 0)], [_log2(rho)]
            for c in range(1, n):
                q = squares[c]
                if q == 0:
                    scale.append((0, 0))               # a series constant over the segment: the column is 0
                    logs.append(0.0)
                    continue
                total = self._series_of(keys[c])[2][g]
                local[c] = -total
                lo, hi = np.searchsorted(vecs[c][0], (start, start + count))
                local[c, vecs[c][0][lo:hi] - start] = length * vecs[c][1][lo:hi] - total
                f, mask = field.root(length * q)
                scale.append((f * (rho // q), mask))   # rho sqrt(L / Q) = f (rho / Q) sqrt(P(mask))
                logs.append(_log2(rho) + 0.5 * (_log2(length) - _log2(q)))
            gram = local.dot(local.T)
            grams.append(gram)
            scales.append(scale)
            for i in range(n):
                # float64 values of the row (scaled to its largest entry) for the order of the pivots only
                parts = [(gram[i][c] * scale[c][0] != 0, int(gram[i][c]), logs[c]) for c in range(n)]
                exps = [_log2(abs(v)) + lg for nonzero, v, lg in parts if nonzero]
                top = max(exps) if exps else 0.0
                approx.append([math.copysign(2.0 ** (_log2(abs(v)) + lg - top), v) if nonzero else 0.0
                               for nonzero, v, lg in parts])
        rows = _SquareRootRows(field, grams, scales, np.array(approx, dtype=np.float64).reshape(-1, n))
        x = n - 1
        if conditions and rows.in_span(list(range(1 + nz)), x)[0]:
            return False, 0                            # x in the span of [1, z] (z with the conditions)
        found, _, J, levels = rows.in_span(list(range(1 + nz + ny)), x)
        if not found:
            return False, 0
        sign = 1
        if ny == 1:
            y = 1 + nz
            order = sorted(J)
            level = levels[len(J)]
            den = level[sum(1 << c for c in order)]
            num = level[sum(1 << c for c in order if c != y) | (1 << x)]
            flip = (len(order) - 1 - order.index(y)) % 2
            sign = field.sign(num) * field.sign(den) * (-1 if flip else 1)
        return True, sign

    def check(self, source: int, target: int):
        """(degenerate, sign of r) of the pair source -> target. The sign is +1 for several source lags (R)."""
        z, y, x = self._columns(source, target)
        cols = z + y + x
        field = None
        if self.segmented:
            # a necessary condition in rationals first: within every segment the target future is a linear
            # combination of the intercept, z and y there (the standardization of a segment is an affine map of
            # each column, which keeps that span)
            if not self._within_segments(cols):
                return False, 0
            # then the target alone: a target future in the span of the intercept and the own lags gives
            # s(x | 1, z) = 0 with every source (no pair of this target is degenerate)
            if self.target_explained(target):
                return False, 0
            # enclosures of the entries first: a residual sum whose enclosure excludes 0 is certainly not 0, which
            # decides most pairs without the square roots
            import mpmath
            with mpmath.workprec(256):
                gram, field = self._gram_segmented(cols)
                if field == 'interval' and _interval_nonzero(gram, len(cols) + 1):
                    return False, 0
            if field == 'interval':
                return self.decide_square_roots(cols, len(z), len(y))
        else:
            gram, _ = self._gram_global(cols)
        q = len(cols) + 1
        nz, ny = len(z), len(y)
        ix = q - 1
        if all(isinstance(v, int) for row in gram for v in row):
            pivots, cross, last = _residuals_integer(gram, q)
        else:
            gram = [[Fraction(v) for v in row] for row in gram]
            pivots, cross, last = _residuals(gram, list(range(q)))
        # s(x | 1, z) is the entry (x, x) after the intercept and z are eliminated, before the first source lag
        s_given_z = last[1 + nz]
        if not s_given_z or pivots[-1]:
            return False, 0
        sign = 1
        if ny == 1:
            # the residual covariance of x and y given 1, z: the entry (x, y) when y is eliminated
            c = cross[1 + nz][ix]
            sign = 1 if c > 0 else -1
        return True, sign


# ---------------------------------------------------------------- the exact candidate filter
# Proof that the filter keeps every pair with |r| = 1. Let the columns of a pair over the samples of a group be the
# intercept, the k own lags, the 2 c conditions and the target future (the target part, q = 2 + k + 2 c columns) and
# the l source lags, as integer vectors (each float32 or float64 value an integer times a power of two, the power of
# two of a series a column scaling). A group is the pooled samples, or with several standardized segments one segment,
# where the standardization is an affine map of every column, so that the span with the intercept is that of the
# integer columns. |r| = 1 puts the target future in the span of the other columns over the pooled samples, so over
# the samples of every group, and the m = q + l columns of a group are linearly dependent. Their projections onto
# m integer rows R are then dependent too: det [R w_1 .. R w_q, R y_1 .. R y_l] = 0 over the integers, and so modulo
# every prime p. When the target part W = [R w] has rank q mod p, its left null space U (l x m) mod p gives
# det [W | R Y] = 0 mod p exactly when det(U R Y) = 0 mod p, and with several groups the sum of these determinants with
# nonzero weights is 0 as each of them is. A target part of lower rank mod p in every group of both primes gives no
# condition: either the exact rank analysis of its columns (Checker.target_columns) removes the columns that depend on
# the ones before them exactly (the same span, so the argument holds for the remaining columns on the first q' + l
# rows), or the target passes with every source. The pairs left out are not degenerate: a source or a target whose
# columns lie in the span of the intercept, a target future in the span of the intercept and z (one group), and a
# source whose lags are own lag columns of the target (the same series). So every pair with |r| = 1 passes, whatever
# R and the weights are, and a pair that is not degenerate passes only by chance (about 1 / p for each prime). The
# exact test of Checker decides every pair that passes.
PRIMES = (131071, 131063)          # 2^17 - 1 and the next prime below: products of two residues and a sum of 2^19
                                    # of them are exact in float64
PROJECTION_SEED = 0x5EED


def _pow_mod(x: torch.Tensor, e: int, p: int) -> torch.Tensor:
    out = torch.ones_like(x)
    base = x % p
    while e:
        if e & 1:
            out = out * base % p
        base = base * base % p
        e >>= 1
    return out


_POW2 = {}


def _pow2_table(p: int, size: int, device) -> torch.Tensor:
    key = (p, size, str(device))
    if key not in _POW2:
        table = torch.empty(size, dtype=torch.int64)
        v = 1
        for e in range(size):
            table[e] = v
            v = v * 2 % p
        _POW2[key] = table.to(device)
    return _POW2[key]


def residue_rows(rows: torch.Tensor) -> list:
    """The integers of the values (a float32 or float64 tensor) mod each prime, as int64 tensors of the same shape:
    a float32 value is an integer M times 2^(E - 150) with its biased exponent E (E >= 1, or E = 1 for subnormals) and
    M of 24 bits, so value * 2^150 = M 2^(E - 1) (2^1075 and 53 bits for float64): one power of two for every value,
    a scaling of every column alike. On a GPU one kernel of the module (degenerate_residues) for both primes, with no
    tensor beyond the two outputs."""
    if rows.device.type == 'cuda' and rows.dtype in (torch.float32, torch.float64):
        from tenex import gaussian_te
        size = 256 if rows.dtype == torch.float32 else 2048
        flat = rows.reshape(-1, rows.shape[-1]) if rows.dim() != 2 else rows
        out = gaussian_te._module(True).degenerate_residues(
            flat, *[_pow2_table(p, size, rows.device) for p in PRIMES], list(PRIMES))
        return [o.reshape(rows.shape) for o in out]
    if rows.dtype == torch.float32:
        bits = rows.contiguous().view(torch.int32).to(torch.int64)
        e = (bits >> 23) & 0xFF
        m = (bits & 0x7FFFFF) | torch.where(e > 0, 1 << 23, 0)
        sign = bits < 0
        size = 256
    else:
        bits = rows.to(torch.float64).contiguous().view(torch.int64)
        e = (bits >> 52) & 0x7FF
        m = (bits & 0xFFFFFFFFFFFFF) | torch.where(e > 0, 1 << 52, 0)
        sign = bits < 0
        size = 2048
    shift = torch.clamp(e - 1, min=0)
    out = []
    for p in PRIMES:
        v = torch.remainder(m, p) * _pow2_table(p, size, rows.device)[shift] % p
        out.append(torch.where(sign & (v != 0), p - v, v))
    return out


def _modp_product(rows: torch.Tensor, columns: torch.Tensor, p: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """(rows x K) times (K x N) mod p as int64, rows and columns int64 residues below p, added mod p into ``out`` (a
    rows x N int64 tensor or view of residues, in place) when given: one kernel of the native module of the device
    (degenerate_product_add of gaussian_te_cuda or gaussian_te_cpu), with exact integer sums, no buffer beyond the
    output and no kernel chosen for the shapes of the block."""
    if out is None:
        out = torch.zeros((rows.shape[0], columns.shape[1]), dtype=torch.int64, device=rows.device)
    from tenex import gaussian_te
    gaussian_te._module(rows.device.type == 'cuda').degenerate_product_add(rows, columns, int(p), out)
    return out


class Projector:
    """Projections mod each prime of the columns of a call onto the random rows of each group of samples."""

    def __init__(self, starts, n_time: int, tau: int, lead: int, m: int, groups_by_segment: bool, device):
        self.samples = _Samples(starts, n_time, tau, lead)
        self.device = device
        self.m = int(m)
        n = self.samples.n
        gen = torch.Generator().manual_seed(PROJECTION_SEED)
        self.R = [torch.randint(1, p, (self.m, max(1, n)), generator=gen, dtype=torch.int64).to(device)
                  for p in PRIMES]
        n_seg = len(self.samples.starts)
        self.groups = [[g] for g in range(n_seg)] if groups_by_segment else [list(range(n_seg))]
        self.weights = [torch.randint(1, p, (len(self.groups),), generator=gen, dtype=torch.int64).to(device)
                        for p in PRIMES]
        self._placed = {}

    def project(self, res: list, delta: int) -> list:
        """(b x G x m) projections mod each prime of the columns that read the rows (residues of each prime, b x T)
        at t + delta over the samples of each group."""
        smp = self.samples
        out = []
        for pi, p in enumerate(PRIMES):
            r = res[pi]
            acc = torch.zeros((r.shape[0], len(self.groups), self.m), dtype=torch.int64, device=self.device)
            for gi, group in enumerate(self.groups):
                for g in group:
                    count = int(smp.counts[g])
                    t0 = int(smp.starts[g]) + smp.lead + int(delta)
                    k0 = int(smp.offsets[g])
                    if count:
                        _modp_product(r[:, t0:t0 + count], self.R[pi][:, k0:k0 + count].t(), p, acc[:, gi])
            out.append(acc)
        return out

    def project_many(self, res: list, deltas: list) -> dict:
        """{delta: project(res, delta)} with one product for each prime over every delta (one group: the rows of R
        placed at the times t + delta of each sample; values of res below p, float64 or int64)."""
        if len(self.groups) != 1:
            return {d: self.project(res, d) for d in deltas}
        smp = self.samples
        T = res[0].shape[1]
        out = {d: [] for d in deltas}
        for pi, p in enumerate(PRIMES):
            key = (pi, tuple(deltas), T)
            if key not in self._placed:
                placed = torch.zeros((T, self.m * len(deltas)), dtype=torch.int64, device=self.device)
                for di, d in enumerate(deltas):
                    for g in range(len(smp.starts)):
                        count = int(smp.counts[g])
                        t0 = int(smp.starts[g]) + smp.lead + int(d)
                        k0 = int(smp.offsets[g])
                        placed[t0:t0 + count, di * self.m:(di + 1) * self.m] = self.R[pi][:, k0:k0 + count].t()
                self._placed[key] = placed
            placed = self._placed[key]
            acc = _modp_product(res[pi], placed, p)
            for di, d in enumerate(deltas):
                out[d].append(acc[:, di * self.m:(di + 1) * self.m][:, None, :])
        return out

    def ones(self) -> list:
        """(G x m) projections of the intercept."""
        smp = self.samples
        out = []
        for pi, p in enumerate(PRIMES):
            acc = torch.zeros((len(self.groups), self.m), dtype=torch.int64, device=self.device)
            for gi, group in enumerate(self.groups):
                for g in group:
                    k0, count = int(smp.offsets[g]), int(smp.counts[g])
                    acc[gi] = (acc[gi] + self.R[pi][:, k0:k0 + count].sum(dim=1)) % p
            out.append(acc)
        return out


def _csr_projections(proj: Projector, csr, deltas: list, chunk: int | None = None):
    """Projections (one group: the pooled samples) and the constant flags of every variable at each delta from the
    CSR of the data by variable on the device (ptr, time index and value of the nonzero entries; exact input
    values): {delta: ([n x 1 x m] for each prime, constant n)}. Only the nonzero entries are read. On a GPU one kernel
    of the module (degenerate_csr_projections) reads every entry, with exact integer sums and no tensor beyond the
    projections and the flags it gives and the small tables of the segments and the deltas (int32 or int64 times,
    float32 or float64 values); elsewhere the entries go through PyTorch, chunk of them at a time (every entry when
    None: _csr_projections_entries). Both give the same integers."""
    ptr, idx, val = csr
    dev = val.device
    if dev.type != 'cuda' or val.dtype not in (torch.float32, torch.float64) or \
            idx.dtype not in (torch.int32, torch.int64):
        return _csr_projections_entries(proj, csr, deltas, chunk)
    from tenex import gaussian_te
    smp = proj.samples
    size = 256 if val.dtype == torch.float32 else 2048
    # the segments of the samples: the start of each, the time of its first sample, its samples and the index of its
    # first sample
    seg = torch.as_tensor(np.stack([smp.starts, smp.starts + smp.lead, smp.counts, smp.offsets[:-1]]).astype(np.int64),
                          device=dev)
    P0, P1, constant = gaussian_te._module(True).degenerate_csr_projections(
        ptr.to(torch.int64), idx, val, proj.R[0], proj.R[1], seg,
        torch.as_tensor([int(d) for d in deltas], dtype=torch.int64, device=dev),
        *[_pow2_table(p, size, dev) for p in PRIMES], list(PRIMES), int(smp.n))
    return {d: ([P0[di][:, None, :], P1[di][:, None, :]], constant[di]) for di, d in enumerate(deltas)}


def _csr_projections_entries(proj: Projector, csr, deltas: list, chunk: int | None = None):
    """_csr_projections with PyTorch on any device: the entries in chunks of `chunk` (every entry when None), each
    with its row, time, segment, position and residues, the gathered projection rows and their products summed by
    row (index_add_), and the hits and bounds of its row (scatter_reduce_)."""
    ptr, idx, val = csr
    chunk = max(1, idx.numel()) if chunk is None else int(chunk)
    dev = val.device
    n = ptr.numel() - 1
    smp = proj.samples
    starts = torch.as_tensor(smp.starts, device=dev)
    first = torch.as_tensor(smp.starts + smp.lead, device=dev)
    seg_count = torch.as_tensor(smp.counts, device=dev)
    seg_off = torch.as_tensor(smp.offsets[:-1], device=dev)
    out = {}
    for d in deltas:
        acc = [torch.zeros((n, proj.m), dtype=torch.int64, device=dev) for _ in PRIMES]
        hits = torch.zeros(n, dtype=torch.int64, device=dev)
        low = torch.full((n,), float('inf'), dtype=torch.float64, device=dev)
        high = torch.full((n,), float('-inf'), dtype=torch.float64, device=dev)
        for c0 in range(0, idx.numel(), chunk):
            c1 = min(idx.numel(), c0 + chunk)
            # the variable of each entry of the chunk (the row of the CSR that holds it) and the residues of its value,
            # made for the chunk (elementwise: the same integers as for every entry at once)
            rows = torch.searchsorted(ptr, torch.arange(c0, c1, device=dev), right=True) - 1
            res = residue_rows(val[c0:c1])
            t = idx[c0:c1].to(torch.int64) - int(d)
            g = torch.searchsorted(starts, t, right=True) - 1
            g = g.clamp(min=0)
            ok = (t >= first[g]) & (t < first[g] + seg_count[g])
            k = (seg_off[g] + t - first[g])[ok]
            r = rows[ok]
            for pi, p in enumerate(PRIMES):
                contrib = proj.R[pi][:, k].t() * res[pi][ok][:, None]                  # below 2^34 each
                acc[pi].index_add_(0, r, contrib)
            v = val[c0:c1][ok].to(torch.float64)
            hits.index_add_(0, r, torch.ones_like(r))
            low.scatter_reduce_(0, r, v, reduce='amin')
            high.scatter_reduce_(0, r, v, reduce='amax')
            del rows, res
        total = smp.n
        # constant over the samples: no nonzero there, or every sample nonzero with one value
        constant = (hits == 0) | ((hits == total) & (low == high))
        out[d] = ([(a % p)[:, None, :] for a, p in zip(acc, PRIMES)], constant)
    return out


# Dense projections default to the row-wise path (NATIVE_PROJECTIONS = False), whose
# device memory is accounted for by the filter memory planner.
NATIVE_PROJECTIONS = False
NATIVE_PIECE_BYTES = 40 * 1024     # shared memory of the rows of R of a piece, at most (kPieceSharedBytes)


def native_fits(m: int, deltas: list) -> bool:
    """True when the native pass takes these projection rows and deltas (native_projections): the rows of R of both
    primes for 256 times and the range of the deltas fit NATIVE_PIECE_BYTES."""
    return len(deltas) > 0 and 8 * m * (256 + max(deltas) - min(deltas)) <= NATIVE_PIECE_BYTES


def native_projections(data: np.ndarray, sample_major: bool, proj: Projector, deltas: list, devices: list,
                       available: int | None = None):
    """The projections and the constant flags of every variable at each delta over the pooled samples (one group),
    from one pass over the dense input (a C-contiguous float32 or float64 array, variables x time, or time x variables
    when sample_major) on the CUDA devices `devices`: {delta: ([n x 1 x m] for each prime, constant n)} on
    proj.device, as _csr_projections gives them. The variables (or, sample_major, the times) are split over the
    devices; every value is an exact integer (a residue mod p, or a flag from the smallest and largest value of the
    samples), so the split, the tiles and the devices change no value. available: the bytes the pass may take on
    proj.device (memory_available of each other device)."""
    import warnings
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)          # a read-only input: the pass only reads it
        x = torch.from_numpy(data)
    n_vars = int(data.shape[1] if sample_major else data.shape[0])
    n_time = int(data.shape[0] if sample_major else data.shape[1])
    smp = proj.samples
    m = proj.m
    rows_host = torch.stack([r.to('cpu', torch.int32) for r in proj.R]).reshape(2 * m, -1).contiguous()
    starts_t = torch.from_numpy(np.ascontiguousarray(smp.starts, dtype=np.int64))
    counts_t = torch.from_numpy(np.ascontiguousarray(smp.counts, dtype=np.int64))
    offsets_t = torch.from_numpy(np.ascontiguousarray(smp.offsets, dtype=np.int64))
    devices = [int(d) for d in dict.fromkeys(devices)]
    n_dev = len(devices)
    extent = n_time if sample_major else n_vars
    bounds = [extent * i // n_dev for i in range(n_dev + 1)]
    threads = max(1, gaussian_te._host_threads() // n_dev)
    staging = gaussian_te.staging_piece_bytes(n_dev)
    home = proj.device.index if proj.device.type == 'cuda' else None
    results, errors = [None] * n_dev, []

    def run(i):
        dev = devices[i]
        try:
            with torch.cuda.device(dev):
                rows_dev = rows_host.to(torch.device('cuda', dev))
                room = available - 4 * rows_dev.numel() if (dev == home and available is not None) else \
                    memory_available(torch.device('cuda', dev))
                lo, hi = bounds[i], bounds[i + 1]
                v0, v1, u0, u1 = (0, n_vars, lo, hi) if sample_major else (lo, hi, 0, n_time)
                part = module.degenerate_projections(x, bool(sample_major), v0, v1, u0, u1, rows_dev, starts_t,
                                                     counts_t, offsets_t, int(smp.lead), [int(d) for d in deltas],
                                                     list(PRIMES), int(threads), int(staging), int(room))
                results[i] = tuple(v.cpu() for v in part)         # host copies (no copy between GPUs)
                del rows_dev, part
        except Exception as e:      # noqa: BLE001 (re-raised in the caller thread)
            errors.append(e)
    if n_dev == 1:
        run(0)
    else:
        # the pool of the devices (tenex._worker_pool: the workers run under the lease of the call, and the first
        # error of a device is raised after the join)
        from tenex._worker_pool import run_threads
        run_threads(run, [(i,) for i in range(n_dev)], errors)
    if errors:
        raise errors[0]
    missing = [i for i, part in enumerate(results) if part is None]
    if missing:
        raise RuntimeError(f"the native projections of the exact filter: the devices {missing} gave no result, and "
                           f"none raised an error")
    if sample_major:                # sums of the times of each device (mod p), bounds over the devices
        P = results[0][0].clone()
        low, high = results[0][1][..., 0].clone(), results[0][1][..., 1].clone()
        for part, b in results[1:]:
            P += part
            low = torch.fmin(low, b[..., 0])
            high = torch.fmax(high, b[..., 1])
        for pi, p in enumerate(PRIMES):
            P[:, pi] %= p
    else:
        P = torch.cat([r[0] for r in results])
        b = torch.cat([r[1] for r in results])
        low, high = b[..., 0], b[..., 1]
    constant = (low == high) | (smp.n == 0)                   # n x deltas
    P = P.to(proj.device)
    constant = constant.to(proj.device)
    return {int(d): ([P[:, pi, di][:, None, :] for pi in range(len(PRIMES))], constant[:, di].contiguous())
            for di, d in enumerate(deltas)}


def _left_null(W: torch.Tensor, l: int, p: int):
    """(U, full): the left null space U (B x l x m) of W (B x m x q, q = m - l) mod p where W has rank q, and the
    flag of those batches (U is 0 elsewhere). On a GPU one kernel of the module (degenerate_left_null: a thread for
    each batch, the same elimination)."""
    if W.device.type == 'cuda':
        from tenex import gaussian_te
        U, full = gaussian_te._module(True).degenerate_left_null(W.to(torch.int64), int(l), int(p))
        return U, full
    B, m, q = W.shape
    A = W.transpose(1, 2).contiguous() % p                   # B x q x m: U^T solves A u = 0
    rank = torch.zeros(B, dtype=torch.int64, device=W.device)
    pivcol = torch.full((B, q), -1, dtype=torch.int64, device=W.device)
    rows = torch.arange(q, device=W.device)
    for j in range(m):
        if not bool((rank < q).any()):
            break
        mask = (A[:, :, j] != 0) & (rows[None, :] >= rank[:, None])
        has = mask.any(dim=1) & (rank < q)
        if not bool(has.any()):
            continue
        b = torch.nonzero(has).reshape(-1)
        piv = mask[b].to(torch.int64).argmax(dim=1)
        r = rank[b]
        top, chosen = A[b, r].clone(), A[b, piv].clone()
        A[b, piv] = top
        A[b, r] = chosen
        inv = _pow_mod(A[b, r, j], p - 2, p)
        A[b, r] = A[b, r] * inv[:, None] % p
        f = A[b, :, j].clone()
        f[torch.arange(len(b), device=W.device), r] = 0
        A[b] = torch.remainder(A[b] - f[:, :, None] * A[b, r][:, None, :] % p, p)
        pivcol[b, r] = j
        rank[b] = r + 1
    full = rank == q
    U = torch.zeros((B, l, m), dtype=torch.int64, device=W.device)
    if bool(full.any()):
        b = torch.nonzero(full).reshape(-1)
        is_pivot = torch.zeros((len(b), m), dtype=torch.bool, device=W.device)
        is_pivot.scatter_(1, pivcol[b], True)
        free = torch.nonzero(~is_pivot)[:, 1].reshape(len(b), m - q)[:, :l]          # the l free columns
        sub = A[b]                                                                   # RREF rows
        for a in range(l):
            fc = free[:, a]
            u = torch.zeros((len(b), m), dtype=torch.int64, device=W.device)
            u[torch.arange(len(b), device=W.device), fc] = 1
            val = torch.remainder(-sub[torch.arange(len(b), device=W.device)[:, None],
                                       torch.arange(q, device=W.device)[None, :], fc[:, None]], p)
            u.scatter_(1, pivcol[b], val)
            U[b, a] = u
    return U, full


def _det_mod(M: torch.Tensor, p: int) -> torch.Tensor:
    """Determinants mod p of the trailing l x l matrices of M (entries in [0, p), l <= 4): for l = 3 and 4 by the
    Laplace expansion along the 2 x 2 minors of the first two rows (9 and 30 products instead of the 18 and 96 of
    the permutations). Every product of two values below p (2^34) and every sum of at most six of them is exact in
    int64."""
    import itertools
    l = M.shape[-1]
    if l == 1:
        return M[..., 0, 0] % p

    def minor(r0, r1, a, b):
        return (M[..., r0, a] * M[..., r1, b] - M[..., r0, b] * M[..., r1, a]) % p
    if l == 2:
        return minor(0, 1, 0, 1)
    if l == 3:
        return (M[..., 2, 0] * minor(0, 1, 1, 2) - M[..., 2, 1] * minor(0, 1, 0, 2)
                + M[..., 2, 2] * minor(0, 1, 0, 1)) % p
    if l == 4:
        out = torch.zeros(M.shape[:-2], dtype=torch.int64, device=M.device)
        for a, b in itertools.combinations(range(4), 2):
            c, d = (j for j in range(4) if j not in (a, b))
            term = minor(0, 1, a, b) * minor(2, 3, c, d)
            out = out - term if (a + b) % 2 == 0 else out + term          # sign (-1)^(rows 1 + 2, columns a + b + 2)
        return out % p
    out = torch.zeros(M.shape[:-2], dtype=torch.int64, device=M.device)
    for perm in itertools.permutations(range(l)):
        sign = 1
        for i in range(l):
            for j in range(i + 1, l):
                if perm[i] > perm[j]:
                    sign = -sign
        term = torch.ones_like(out)
        for i in range(l):
            term = term * M[..., i, perm[i]] % p
        out = (out + sign * term) % p
    return out


def _stack_primes(parts: list) -> list:
    """[(b x G x m) for each prime] of each part -> (b x G x len(parts) x m) for each prime."""
    return [torch.stack([part[pi] for part in parts], dim=2) for pi in range(len(PRIMES))]


# ---------------------------------------------------------------- the rules of the filter, shared by its two callers
# candidates (compute) and the blocked filter of the Gaussian surrogate test (gaussian_surrogate._Run.mark_degenerate)
# take the projections and the flags of their rows in their own parts, and both decide the pairs by these functions:
# the flags of the samples of each group (group_bounds, group_bounds_piece, group_constant), the target side
# (target_nulls) and the pairs (pair_mask). Every flag and determinant is exact, so the parts change no pair.

def group_bounds(n_rows: int, n_groups: int, n_deltas: int, dtype, device) -> tuple:
    """(low, high) ((n_rows x n_groups x n_deltas), of the dtype of the rows): the running smallest and largest value
    of the samples of each segment (a group of a Projector by segment) at each delta, for group_bounds_piece."""
    low = torch.full((n_rows, n_groups, n_deltas), float('inf'), dtype=dtype, device=device)
    high = torch.full((n_rows, n_groups, n_deltas), float('-inf'), dtype=dtype, device=device)
    return low, high


def group_bounds_piece(proj: Projector, values: torch.Tensor, deltas: list, c0: int, low: torch.Tensor,
                       high: torch.Tensor) -> None:
    """Updates (low, high) of group_bounds (groups by segment) with the columns c0 .. c0 + P - 1 of the rows (values:
    rows x P, read in place in their own dtype): one reduction of each row over the alternating ranges between and
    of the samples of the segments, for each delta."""
    smp = proj.samples
    rows, width = int(values.shape[0]), int(values.shape[1])
    n_seg = len(smp.starts)
    if rows == 0 or width == 0:
        return
    for di, d in enumerate(deltas):
        first = smp.starts + smp.lead + int(d)                       # the time of the first sample of each segment
        bounds = np.clip(np.stack([first, first + smp.counts], axis=1).reshape(-1), c0, c0 + width) - c0
        bounds = np.maximum.accumulate(bounds)
        lengths = np.diff(np.concatenate([[0], bounds, [width]]))   # before, samples of segment 0, between, ...
        inside = np.flatnonzero(lengths[1:2 * n_seg:2] > 0)
        if len(inside) == 0:
            continue
        lengths = torch.as_tensor(lengths, device=values.device)[None].expand(rows, len(lengths))
        sel = torch.as_tensor(inside, device=values.device)
        hi = torch.segment_reduce(values, 'max', lengths=lengths, axis=1)[:, 1:2 * n_seg:2][:, sel]
        lo = torch.segment_reduce(values, 'min', lengths=lengths, axis=1)[:, 1:2 * n_seg:2][:, sel]
        high[:, sel, di] = torch.maximum(high[:, sel, di], hi)
        low[:, sel, di] = torch.minimum(low[:, sel, di], lo)
        del hi, lo


def group_constant(low: torch.Tensor, high: torch.Tensor, proj: Projector) -> torch.Tensor:
    """(rows x G x n_deltas) flags from the bounds of group_bounds_piece: the column at each delta is constant over
    the samples of each segment (in the span of the intercept there, which the standardization of the segment
    keeps), or the segment has no samples."""
    empty = torch.as_tensor(proj.samples.counts == 0, device=low.device)
    return (low == high) | empty[None, :, None]


def target_nulls(Ws: list, proj: Projector, l: int, constant: torch.Tensor, *, reduce=None, explained=None,
                 flat=None, codes=None, k: int = 0) -> tuple:
    """The target side of the filter for B targets: (U, kind, constrained). Ws holds for each prime the projections
    of the target part W (B x G x m x q: the intercept, the k own lags, the conditions at tau and 0, the future).
    U (for each prime B x G x l x m, times the weight of each group): in a group of kind 1, the left null space of W
    (W of full rank: the future is not in the span of the intercept and z there); in a group of kind 2 (several
    groups: the future constant over the samples there, flat), the left null space V (l x m') of the columns of the
    intercept, of the own lags that are not constant there (codes, bit j: own lag j constant) and of the conditions
    on the first m' = q' + l rows (zeros after them). constrained: a group of kind 1. For a target with neither a
    group of kind 1 nor the flag constant, reduce(b, group) (the exact rank analysis of its columns in the group,
    Checker.target_columns) gives the columns that are linearly independent, whose null space on the first rows
    makes the group of kind 1 when it has full rank; a target that reduce explains in every group is set constant
    when there is one group, or (several groups) when explained(b) (its future in the span of the intercept and its
    own lags over the pooled samples, Checker.target_explained). constant is updated in place."""
    B, G, m, q = (int(v) for v in Ws[0].shape)
    dev = constant.device
    U_all, kind, constrained = [], torch.zeros((B, G), dtype=torch.int8, device=dev), \
        torch.zeros(B, dtype=torch.bool, device=dev)
    for pi, p in enumerate(PRIMES):
        U, full = _left_null(Ws[pi].reshape(-1, m, q), l, p)
        kind[full.reshape(B, G)] = 1
        U_all.append(U.reshape(B, G, l, m) * proj.weights[pi][None, :, None, None] % p)
        del U, full
    constrained |= (kind == 1).any(dim=1)
    if reduce is not None:
        for b in torch.nonzero(~constrained & ~constant).reshape(-1).tolist():
            any_kept = False
            for gi in range(G):
                kept = reduce(b, gi)
                if kept is None:
                    continue                           # the future in the span of the others in this group
                any_kept = True
                sel = list(kept) + [q - 1]
                m2 = len(sel) + l
                for pi, p in enumerate(PRIMES):
                    U2, full2 = _left_null(Ws[pi][b, gi][:m2][:, sel][None], l, p)
                    if bool(full2[0]):
                        U_all[pi][b, gi] = 0
                        U_all[pi][b, gi, :, :m2] = U2[0] * proj.weights[pi][gi] % p
                        constrained[b] = True
                        kind[b, gi] = 1
            if not any_kept and (G == 1 or (explained is not None and explained(b))):
                constant[b] = True                     # the future in the span of the intercept and z: TE not +inf
    if G > 1 and flat is not None and bool(flat.any()):
        # groups of kind 2: x = c 1 there; det(V R y) != 0 puts the kept columns and y at full column rank over the
        # samples of the group, where x and the dropped own lags are constants: every solution of
        # x = b_0 + z b_z + y b_y then has b_y = 0, so s(x | 1, z) = 0 when s(x | 1, z, y) = 0 (not degenerate)
        code = codes if codes is not None else torch.zeros((B, G), dtype=torch.int64, device=dev)
        for value in torch.unique(code[flat]).tolist():
            kept = [0] + [1 + j for j in range(k) if not (value >> j) & 1] + list(range(1 + k, q - 1))
            m2 = len(kept) + l
            where = torch.nonzero(flat & (code == value))
            bi, gi = where[:, 0], where[:, 1]
            for pi, p in enumerate(PRIMES):
                W = Ws[pi][bi, gi][:, :m2][:, :, kept]                             # n x m' x q'
                V, full = _left_null(W, l, p)
                V = V * proj.weights[pi][gi][:, None, None] % p
                slot = U_all[pi][bi[full], gi[full]]
                slot[:, :, :m2] = V[full]
                U_all[pi][bi[full], gi[full]] = slot
                kind[bi[full], gi[full]] = 2
                del W, V, full, slot
    return U_all, kind, constrained


def _native_cpu():
    from tenex import gaussian_te
    return gaussian_te._module(False)


def _pair_flags(U: list, Y: list, kind: torch.Tensor, constant=None, all_constant=None):
    """(d_zero, flat_free) of X sets of pairs, (X x ns x nt) bool tensors: d_zero, the sum over the groups g of kind 1
    of det(U[t, g] Y[s, g]^T), weighted, is 0 modulo each prime; flat_free, no group of kind 2 has a determinant
    other than 0 modulo either prime (None when no target has a group of kind 2). Y holds for each prime the
    (X x ns x G x l x m) residues of the sources; U, for each prime, (nt x G x l x m) with kind (nt x G) shared by the
    X sets, or (X x nt x G x l x m) with kind (X x nt x G); constant (X x ns x G, or None): the groups where a column
    of the source is constant, a multiple of the intercept, so that every determinant there is 0. On the CPU the
    native step of gaussian_te_cpu for each set (degenerate_pair_flags: threads over the targets; the groups of kind 0
    and the constant groups of a source not read, a pair left out by a group of kind 2 not computed further); on a
    GPU one product of every pair for each group that holds a target of kind 1 or 2 (_det_mod). Both give the flags of
    exact integer residues, so the same pairs for every device, thread count and part. d_zero is not decided where
    flat_free is false. all_constant (X x ns x G, or None), on a GPU only: the groups where every column of the source
    is constant; d_zero is then also false for a pair with such a group of kind 1 (the condition of pair_mask). On a
    GPU each set runs in one kernel of the module (degenerate_pair_flags): integer determinants of every pair, no
    product of a library and no l x l matrices of the pairs."""
    shared = kind.dim() == 2
    X, ns, G = int(Y[0].shape[0]), int(Y[0].shape[1]), int(Y[0].shape[2])
    nt = int(kind.shape[-2])
    two = bool((kind == 2).any())
    dev = Y[0].device
    if dev.type == 'cpu':
        native = _native_cpu()
        d_zero = torch.zeros((X, ns, nt), dtype=torch.bool)
        flat_free = torch.ones((X, ns, nt), dtype=torch.bool)
        for x in range(X):
            skip = constant[x] if constant is not None else torch.zeros((ns, G), dtype=torch.bool)
            d_zero[x], flat_free[x] = native.degenerate_pair_flags(
                [u if shared else u[x] for u in U], [y[x] for y in Y], kind if shared else kind[x], skip,
                list(PRIMES))
        return d_zero, (flat_free if two else None)
    from tenex import gaussian_te
    module = gaussian_te._module(True)
    d_zero = torch.empty((X, ns, nt), dtype=torch.bool, device=dev)
    flat_free = torch.empty_like(d_zero)
    none = torch.empty(0, dtype=torch.bool, device=dev)
    for x in range(X):
        skip = constant[x] if constant is not None else torch.zeros((ns, G), dtype=torch.bool, device=dev)
        d_zero[x], flat_free[x] = module.degenerate_pair_flags(
            [u if shared else u[x] for u in U], [y[x] for y in Y], kind if shared else kind[x], skip,
            all_constant[x] if all_constant is not None else none, list(PRIMES))
    return d_zero, (flat_free if two else None)


def _pair_flags_products(U: list, Y: list, kind: torch.Tensor, constant=None):
    """The flags of _pair_flags from products of PyTorch on any device (the reference of the tests): one product of
    every pair for each group that holds a target of kind 1 or 2 (_det_mod)."""
    shared = kind.dim() == 2
    X, ns, G = int(Y[0].shape[0]), int(Y[0].shape[1]), int(Y[0].shape[2])
    nt = int(kind.shape[-2])
    two = bool((kind == 2).any())
    dev = Y[0].device
    d_zero = torch.ones((X, ns, nt), dtype=torch.bool, device=dev)
    flat_free = torch.ones_like(d_zero) if two else None
    used = (kind != 0).reshape(-1, G).any(dim=0).tolist()
    for pi, p in enumerate(PRIMES):
        D = torch.zeros((X, ns, nt), dtype=torch.int64, device=dev)
        for gi in range(G):
            if not used[gi]:
                continue                               # no condition from this group (U is 0 there)
            Y_g = Y[pi][:, :, gi].to(torch.float64)                                 # X x ns x l x m
            # M[x, s, t, a, b] = U_t[a] . Y_s[b] (sums of m products below 2^34: exact in float64), with the l x l
            # entries as the outer axes (each entry of every pair in one contiguous plane)
            if shared:
                M = torch.einsum('tam,xsbm->abxst', U[pi][:, gi].to(torch.float64), Y_g)
                g_kind = kind[:, gi][None, None, :]
            else:
                M = torch.einsum('xtam,xsbm->abxst', U[pi][:, :, gi].to(torch.float64), Y_g)
                g_kind = kind[:, :, gi][:, None, :]
            det = _det_mod(M.permute(2, 3, 4, 0, 1).to(torch.int64) % p, p)
            del M, Y_g
            if two:
                D = (D + det * (g_kind == 1)) % p
                flat_free &= (det == 0) | (g_kind != 2)
            else:
                D = (D + det) % p
            del det
        d_zero &= D == 0
        del D
    return d_zero, flat_free


def pair_mask(P_src: list, src_constant: torch.Tensor, src_groups, target_nulls: list, kind: torch.Tensor,
              constrained: torch.Tensor, tgt_constant: torch.Tensor, same=None) -> torch.Tensor:
    """(X x ns x nt) bool: the pairs (source i of set x, target j) that pass the filter. P_src: for each prime the
    (X x ns x G x l x m) projections of the sources; src_constant (X x ns): sources whose columns lie in the span of
    the intercept; src_groups (X x ns x G x l, or None with one group): the source column of each lag constant over
    the samples of each group. target_nulls, kind (target_nulls) with constrained and tgt_constant (nt) shared by the sets, or
    (X x nt ...) for each set; same (ns x nt, or None): the pairs left out (self pairs). The rules: a pair passes when
    every group of kind 1 of its target has the determinant 0 modulo both primes (in a weighted sum), and none of
    the following holds: a group of kind 1 where every source column is constant (the future outside the span of
    the other columns there), a group of kind 2 with a determinant other than 0, a constant source or target, the
    self pair. A target without a group of kind 1 gives no condition of the first kind."""
    shared = constrained.dim() == 1
    X, ns = int(src_constant.shape[0]), int(src_constant.shape[1])
    nt = int(constrained.shape[-1])
    zero = torch.ones((X, ns, nt), dtype=torch.bool, device=src_constant.device)
    some = all_constant = None
    if src_groups is not None:
        some = src_groups.any(dim=3)
        if src_constant.device.type == 'cuda':
            all_constant = src_groups.all(dim=3)                               # X x ns x G (in the kernel)
        else:
            flat = src_groups.all(dim=3).to(torch.float32)
            full = (kind == 1).to(torch.float32)
            zero &= (flat @ (full.t() if shared else full.transpose(1, 2))) == 0
            del flat, full
    d_zero, flat_free = _pair_flags(target_nulls, P_src, kind, some, all_constant)
    zero &= d_zero
    del d_zero
    if shared:
        zero[:, :, ~constrained] = True
    else:
        zero |= ~constrained[:, None, :]
    if flat_free is not None:
        zero &= flat_free
    if shared:
        zero[:, :, tgt_constant] = False
    else:
        zero &= ~tgt_constant[:, None, :]
    zero &= ~src_constant[:, :, None]
    if same is not None:
        zero &= ~same[None]
    return zero


def candidates(n_src: int, src_rows, n_tgt: int, tgt_rows, cond_rows, *, starts, n_time: int, tau: int,
               history: int, history_step: int, lags: tuple, segment_standardize: bool, device, same=None,
               reduce=None, source_of=None, csr=None, target_block: int | None = None,
               source_block: int | None = None, row_block: int | None = None, available: int | None = None,
               projector=None):
    """The (i, j) pairs (source i, target j) that pass the exact filter. src_rows(a, b) and tgt_rows(a, b) give the
    input series of the sources and targets a .. b - 1 as tensors (rows x T) on device; cond_rows is None, a (c x T)
    tensor of the conditions of every target or a function (a, b) -> ((b - a) x c x T) of the conditions of each
    target. same(i0, i1, j0, j1): an ((i1 - i0) x (j1 - j0)) bool tensor of the pairs left out (the self pairs, whose
    TE no route computes), or None. source_of: for sources that are targets as well, an int64 array of
    the source index of each target (-1 for none), so that their series are read once. Sources and targets whose
    columns lie in the span of the intercept are left out: their pairs are not degenerate. reduce(j, group): for a
    target whose target part has a lower rank mod both primes in every group, the exact rank analysis of its
    columns [intercept, z, future] over the samples of the group (Checker.target_columns): None when the future lies
    in the span of the others there, else the positions of the columns of the intercept and z that are linearly
    independent (exactly). The test then takes those columns and the future on the first m' = q' + l projection
    rows. Without reduce such targets pass with every source. csr: the CSR of the targets by variable on device
    (ptr, time index, value: the exact input values) with one group (one segment, or segment_standardize=False): the
    projections of the targets, and of the sources that are targets (source_of), are made from its nonzero entries
    instead of rows. row_block (rows of the series made into residues at a time) and target_block x source_block (the
    pairs of one determinant step) follow the memory that is available on device when the call starts (available
    bytes, or memory_available(device)): every row and every pair at once when they fit, else blocks that fit
    (block_plan). Every value is exact, so the blocks change no result. projector(proj, deltas): the projections
    and constant flags of every target at the deltas (native_projections), or None; with one group, conditions shared
    by the targets (or none) and no csr, its projections take the place of those from the rows."""
    lags = tuple(int(v) for v in lags)
    k, l, step, tau = int(history), len(lags), int(history_step), int(tau)
    per_target = callable(cond_rows)
    c = 0 if cond_rows is None else (int(cond_rows(0, 1).shape[1]) if per_target else int(cond_rows.shape[0]))
    q = 2 + k + 2 * c
    m = q + l
    lead = max((k - 1) * step, max(lags))
    by_segment = bool(segment_standardize) and len(starts) > 1
    if torch.device(device).type == 'cuda':
        prepare(device)                          # (before the room is read: what the steps keep once is made)
    if available is None:
        available = memory_available(device)
    proj = Projector(starts, n_time, tau, lead, m, by_segment, device)
    ones = proj.ones()
    G = len(proj.groups)
    target_deltas = sorted({tau} | {-j * step for j in range(k)})
    on_device = torch.device(device).type == 'cuda'
    pair_block_given = target_block if target_block is not None and source_block is not None else None
    row_block_given = row_block
    # (the rows in the type the filter reads them: float64 rows take the residue tensors of float64, RESIDUE_TENSORS)
    rows_of = src_rows if n_src >= n_tgt else tgt_rows
    itemsize = 8 if csr is None and max(n_src, n_tgt) and rows_of(0, 1).dtype == torch.float64 else 4
    given_blocks = (row_block, target_block, source_block)
    # (on a GPU the host copies of the rows of a block take the available host memory beside the float64 row of the
    # exact test of a target and its copy, which the filter holds with them)
    host_rows = max(0, memory_available(None) - 16 * (1 + c) * int(n_time)) if on_device else None
    row_block, target_block, source_block, entry_block = block_plan(
        n_src, n_tgt, n_time, G, l, m, c if per_target else 0, len(target_deltas) + l, available,
        row_block, target_block, source_block, host_rows,
        matrices=False, segments=on_device, itemsize=itemsize, same=same is not None,
        device=device if on_device else None)
    # on a GPU the blocks are the smallest that run at its rate (measured once for the GPU model and the shape), at
    # most those of the memory plan: one wave of the GPU (the threads that it runs at once) is the smallest candidate
    measure_blocks = on_device and MEASURED_BLOCKS
    wave = device_wave(device) if measure_blocks else 0
    # the row block serves the sources and the targets: measured on the rows of the larger of the two
    rows_of = src_rows if n_src >= n_tgt else tgt_rows
    rows_n = max(n_src, n_tgt)
    use_projector = projector is not None and csr is None and G == 1 and not per_target
    if measure_blocks and row_block_given is None and rows_n and csr is None and not use_projector:
        def row_step(size):
            rows = rows_of(0, size)
            return (lambda: residue_rows(rows)), size
        row_key = f"rows/{n_time}/{c if per_target else 0}/{str(rows_of(0, 1).dtype).replace('torch.', '')}"
        row_block = measured_block(device, row_key, max(1, -(-wave // max(1, n_time))), min(row_block, rows_n),
                                   row_step)
    P_src = [torch.zeros((n_src, G, l, m), dtype=torch.int64, device=device) for _ in PRIMES]
    src_constant = torch.zeros(n_src, dtype=torch.bool, device=device)
    # the column of each lag of each source constant over the samples of each group (several groups)
    src_groups = torch.zeros((n_src, G, l), dtype=torch.bool, device=device) if G > 1 else None
    src_lag_deltas = [-lag for lag in lags]

    def source_part(rows, res, index):
        many = proj.project_many(res, src_lag_deltas)
        part = _stack_primes([many[d] for d in src_lag_deltas])
        for pi in range(len(PRIMES)):
            P_src[pi][index] = part[pi]
        src_constant[index] = _in_intercept_span(rows, proj, src_lag_deltas, by_segment)
        if G > 1:
            low, high = group_bounds(rows.shape[0], G, l, rows.dtype, device)
            group_bounds_piece(proj, rows, src_lag_deltas, 0, low, high)
            src_groups[index] = group_constant(low, high, proj)
            del low, high

    pre = None
    if csr is not None:
        pre = _csr_projections(proj, csr, sorted({tau} | {-j * step for j in range(k)} | set(src_lag_deltas)),
                               chunk=entry_block)
    elif use_projector:
        pre = projector(proj, sorted({tau} | {-j * step for j in range(k)} | set(src_lag_deltas)))

    block_many = {}

    def target_cols(d, a, b, res):
        if pre is not None:
            return [part[a:b] for part in pre[d][0]]
        if block_many.get('key') != a:
            block_many.clear()
            block_many.update(proj.project_many(res, target_deltas), key=a)
        return block_many[d]

    # the plans count the tensors of a step in the room with the cached segments of the PyTorch allocator: the cached
    # segments without a tensor go back to the device before the rows and before the pairs when the blocks do not fit
    # the new segments of the device beside them, so that a step does not place its tensors in a cached segment of
    # another size and find no room for the next (one failed allocation of the pair step of the TE at 0.25 of its peak
    # under a memory fraction, RTX PRO 6000). Blocks that the room without those segments holds as well release
    # nothing: a release takes the cached segments of every device and waits for the work on each
    # (gaussian_te.release_device_cache, whose comment states why no release of one device is taken).
    release = lambda: None                                          # noqa: E731
    if on_device:
        from tenex import gaussian_te
        cache_device = gaussian_te._cuda_index(device)
        # (the blocks of the room without the cached segments: the new segments of the device, within the room the
        # plan was given; the kernels of the filter belong to no stack group)
        new = gaussian_te.room_parts(cache_device, gaussian_te.launch_growth(cache_device))[0]
        plain = block_plan(n_src, n_tgt, n_time, G, l, m, c if per_target else 0, len(target_deltas) + l,
                           min(int(available), int(new)), *given_blocks, host_rows, matrices=False,
                           segments=True, itemsize=itemsize, same=same is not None, device=device)
        needs = row_block > plain[0] or target_block * source_block > plain[1] * plain[2] or \
            (csr is not None and entry_block > plain[3])            # (the entries of a step from the CSR only)
        if needs:
            release = lambda: gaussian_te.release_device_cache(cache_device)   # noqa: E731
    release()
    covered = np.zeros(n_src, dtype=bool)
    if source_of is not None:
        covered[np.asarray(source_of)[np.asarray(source_of) >= 0]] = True
    for a in range(0, n_src, row_block):
        idx = np.flatnonzero(~covered[a:min(n_src, a + row_block)]) + a
        if len(idx) == 0:
            continue
        rows = src_rows(int(idx[0]), int(idx[-1]) + 1)[torch.as_tensor(idx - idx[0], device=device)]
        source_part(rows, residue_rows(rows), torch.as_tensor(idx, device=device))
        del rows
    shared_cond = None
    if c and not per_target:
        cres = residue_rows(cond_rows)
        shared_cond = _stack_primes([proj.project(cres, tau), proj.project(cres, 0)])          # c x G x 2 x m
        del cres
    U_all = [torch.zeros((n_tgt, G, l, m), dtype=torch.int64, device=device) for _ in PRIMES]
    constrained = torch.zeros(n_tgt, dtype=torch.bool, device=device)
    kind = torch.zeros((n_tgt, G), dtype=torch.int8, device=device)           # target_nulls: 1 full rank, 2 flat
    tgt_constant = torch.zeros(n_tgt, dtype=torch.bool, device=device)
    # (the rows of a block hold the tensors of their target side, which row_block counts)
    for a in range(0, n_tgt, row_block):
        b = min(n_tgt, a + row_block)
        rows = res = None
        if pre is None:
            rows = tgt_rows(a, b)
            res = residue_rows(rows)
        if source_of is not None:
            own = np.asarray(source_of[a:b])
            sel = np.flatnonzero(own >= 0)
            if len(sel):
                index = torch.as_tensor(own[sel], device=device)
                if pre is None:
                    source_part(rows[sel], [r[sel] for r in res], index)
                else:
                    sel_t = torch.as_tensor(sel + a, device=device)
                    for pi in range(len(PRIMES)):
                        P_src[pi][index] = torch.stack([pre[d][0][pi][sel_t] for d in src_lag_deltas], dim=2)
                    flag = torch.ones(len(sel), dtype=torch.bool, device=device)
                    for d in src_lag_deltas:
                        flag &= pre[d][1][sel_t]
                    src_constant[index] = flag
        cols = [[o[None].expand(b - a, G, m)] for o in ones]
        for d in [-j * step for j in range(k)]:
            pr = target_cols(d, a, b, res)
            for pi in range(len(PRIMES)):
                cols[pi].append(pr[pi])
        if c:
            if per_target:
                cres = residue_rows(cond_rows(a, b).reshape(-1, n_time))
                cf, cn = proj.project(cres, tau), proj.project(cres, 0)
                for r in range(c):
                    for pi in range(len(PRIMES)):
                        cols[pi].append(cf[pi].reshape(b - a, c, G, m)[:, r])
                        cols[pi].append(cn[pi].reshape(b - a, c, G, m)[:, r])
                del cres
            else:
                for r in range(c):
                    for pi in range(len(PRIMES)):
                        cols[pi].append(shared_cond[pi][r, :, 0][None].expand(b - a, G, m))
                        cols[pi].append(shared_cond[pi][r, :, 1][None].expand(b - a, G, m))
        pr = target_cols(tau, a, b, res)
        Ws = []
        for pi in range(len(PRIMES)):
            cols[pi].append(pr[pi])
            Ws.append(torch.stack(cols[pi], dim=3))                              # rows x G x m x q
        constant = _in_intercept_span(rows, proj, [tau], by_segment) if pre is None else pre[tau][1][a:b].clone()
        flat = codes = None
        if G > 1:
            # the own lags (bit j: own lag j) and the future constant over the samples of each group
            own_deltas = [-j * step for j in range(k)]
            low, high = group_bounds(b - a, G, k + 1, rows.dtype, device)
            group_bounds_piece(proj, rows, own_deltas + [tau], 0, low, high)
            each = group_constant(low, high, proj)
            flat = each[:, :, k]
            codes = (each[:, :, :k].to(torch.int64) << torch.arange(k, device=device)).sum(dim=2)
            del low, high, each
        U, kind[a:b], constrained[a:b] = target_nulls(
            Ws, proj, l, constant, reduce=None if reduce is None else (lambda jj, gi: reduce(a + jj, gi)),
            explained=lambda jj: _explained_row(rows[jj], proj, tau, k, step, lags), flat=flat, codes=codes, k=k)
        tgt_constant[a:b] = constant
        for dst, part in zip(U_all, U):
            dst[a:b] = part
        del rows, res, cols, Ws, U, constant, flat, codes
    def zero_block(i0, i1, j0, j1):
        """The pairs of sources i0 .. i1 and targets j0 .. j1 that pass the filter (pair_mask)."""
        return pair_mask([y[i0:i1][None] for y in P_src], src_constant[i0:i1][None],
                         None if src_groups is None else src_groups[i0:i1][None], [u[j0:j1] for u in U_all],
                         kind[j0:j1], constrained[j0:j1], tgt_constant[j0:j1],
                         None if same is None else same(i0, i1, j0, j1))[0]
    if measure_blocks and pair_block_given is None and n_src and n_tgt:
        # the smallest block of pairs that runs at the rate of the GPU (measured_block), within the memory plan
        def pair_step(size):
            tb, sb = pair_shape(size, n_src, n_tgt)
            return (lambda: zero_block(0, sb, 0, tb)), tb * sb
        pairs = measured_block(device, f"pairs/{G}/{l}/{m}", wave, target_block * source_block, pair_step)
        if pairs < target_block * source_block:
            target_block, source_block = pair_shape(pairs, n_src, n_tgt)
    with torch.cuda.device(device) if on_device else contextlib.nullcontext():
        release()
    found_i, found_j = [], []
    for j0 in range(0, n_tgt, target_block):
        j1 = min(n_tgt, j0 + target_block)
        for i0 in range(0, n_src, source_block):
            i1 = min(n_src, i0 + source_block)
            zero = zero_block(i0, i1, j0, j1)
            hit = torch.nonzero(zero)
            if hit.numel():
                found_i.append(hit[:, 0] + i0)
                found_j.append(hit[:, 1] + j0)
    if not found_i:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return torch.cat(found_i).cpu().numpy(), torch.cat(found_j).cpu().numpy()


# The device tensors of the steps of candidates at their peaks, for each value, pair or entry (the allocator trace of
# PyTorch 2.12 on the RTX PRO 6000: the tensors alive at the peak of the bytes of each step), counted in the segments
# of the PyTorch allocator tensor by tensor:
#   - RESIDUE_TENSORS: a value of the rows made into residues at once (residue_rows) on the CPU: nine int64
#     intermediates and one bool for float32 rows (73 bytes), eight int64 and one bool for float64 rows (65 bytes), in
#     the order of their allocation (the tables of the powers of two are made before the plans: prepare); on a GPU the
#     kernel of the residues makes only the two int64 outputs, which these tensors bound; beside them the rows
#     themselves (twice, the gathered copy) and their pooled copy (the intercept test) at 8 bytes each
#   - a pair of the determinant step (pair_mask, pair_tensors): its three bool flags and its int64 determinant sum
#     (PAIR_TENSORS), then the products of its l x l matrix (float64, int64 and the modulus, 8 l^2 bytes each, on a
#     GPU), and with the pairs left out (same) their mask and its negation; beside one table of 512 l m bytes for the
#     call (PAIR_TABLE_BYTES)
#   - entry_tensors(m): an entry of a chunk of the projections from the CSR (_csr_projections): its row, time,
#     segment, position and flag temporaries (nine int64 and one bool) and its m projection rows gathered, multiplied
#     and summed (three of 8 m bytes)
# RESIDUE_BYTES_PER_VALUE, PAIR_BYTES and ENTRY_BYTES are their sums (float32 rows) beside the rows of a value.
RESIDUE_TENSORS = {4: (8, 8, 8, 1, 8, 8, 8, 8, 8, 8), 8: (8, 8, 1, 8, 8, 8, 8, 8, 8)}
PAIR_TENSORS = (1, 1, 1, 8)
PAIR_TABLE_BYTES = 512
RESIDUE_BYTES_PER_VALUE = sum(RESIDUE_TENSORS[4]) + 3 * 8
PAIR_BYTES = sum(PAIR_TENSORS)


def pair_tensors(l: int, matrices: bool = True, same: bool = False) -> tuple:
    """The device tensors of a pair of the determinant step at its peak (bytes, in the order of their allocation)."""
    return PAIR_TENSORS + ((8 * l * l,) * 3 if matrices else ()) + ((1, 1) if same else ())


def entry_tensors(m: int) -> tuple:
    """The device tensors of an entry of a chunk of the CSR projections at their peak (bytes, in the order of their
    allocation)."""
    return (8,) * 6 + (1, 8, 8, 8 * m, 8 * m, 8, 8 * m)


ENTRY_BYTES = sum(entry_tensors(0))


def prepare(device) -> None:
    """What the steps of the filter make once on a CUDA device and keep, made before a plan reads the room: the
    tables of the powers of two of residue_rows (both primes, float32 and float64 rows), so that the room the plans
    read is the room the steps have. (The products of the filter on a GPU are kernels of the module, which take no
    cuBLAS workspace: _modp_product, _pair_flags.)"""
    dev = torch.device(device)
    if dev.type != 'cuda':
        return
    with torch.cuda.device(dev):
        for p in PRIMES:
            for size in (256, 2048):
                _pow2_table(p, size, dev)
    # (the kernels of PyTorch that the filter launches, launched once on tiny inputs before the room is read: under lazy
    # module loading a first launch loads its code outside the allocator, and a launch whose code did not fit left the
    # advanced index of candidates unusable, "CUDA error: out of memory": the first call of a fresh process at 28 pages
    # of the observed TE of the gaussian_surrogate family, RTX 2080 Ti)
    from tenex import gaussian_te
    from tenex._memory_plan import first_launches
    first_launches(dev, 'gaussian exact filter', _FILTER_LAUNCHES, gaussian_te.FILTER_FIRST_LAUNCH_BYTES,
                   'the exact filter of the Gaussian TE')


def _filter_launch(dtype, conditions: bool, segments: bool):
    """A find of the filter on a tiny input with float `dtype` rows, a condition row or none, one series or two
    standardized segments, every variable a source and one pair with |r| = 1: the kernels that the filter of a call of
    these kinds launches (first_launches)."""
    def launch(dev):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3, 48)).astype(dtype)
        x[2] = x[0]
        args = dict(data=x, conditions=rng.normal(size=(1, 48)) if conditions else None,
                    starts=np.array([0, 24]) if segments else np.array([0]), n_time=48, tau=1, history=1,
                    history_step=1, lags=(0,), segment_standardize=segments, sample_major=False)
        find(np.arange(3), args, dev)
    return launch


_FILTER_LAUNCHES = [_filter_launch(dtype, conditions, segments) for dtype in (np.float32, np.float64)
                    for conditions in (False, True) for segments in (False, True)]


def memory_available(device) -> int:
    """Bytes that the filter may take on device: the free memory of a CUDA device and the blocks that PyTorch holds
    there unused, or the available host memory (MemAvailable, or a cgroup limit) for the CPU."""
    if device is not None and torch.device(device).type == 'cuda':
        from tenex import gaussian_te
        index = gaussian_te._cuda_index(device)
        # (the kernels of the filter belong to no stack group: gaussian_te.launch_growth)
        return sum(gaussian_te.room_parts(index, gaussian_te.launch_growth(index)))
    from tenex._memory_plan import host_room
    available = host_room()
    return int(available) if available is not None else 1 << 62


# Blocks of the filter on a GPU. Every value of the filter is exact, so its blocks change no result. A step (the
# residues of a block of rows, the determinants of a block of pairs) runs at the rate of the GPU from some block on;
# larger blocks take more memory and no less time (and leave large blocks in the cache of PyTorch). A call measures,
# once for each GPU model, driver, cuBLAS and shape class, one step of blocks from one wave of the GPU (the threads
# that it runs at once) up, doubling, until a doubling no longer shortens the time of a unit by more than the
# run-to-run variation of the two, and takes the smaller block; the memory plan (block_plan) bounds the block, and a
# block that the memory plan cuts is measured again by a later call with more memory. MEASURED_BLOCKS False (tests):
# the blocks of the memory plan.
MEASURED_BLOCKS = True
FILTER_RUNS = 2                    # timed runs of each measured block after a warm-up run (the faster one counts)
_measured_blocks: dict = {}        # cache key -> {'info', 'shapes': {shape key: {'units', 'reached', 'limit'}}}
_measured_blocks_local: dict = {}  # cache key -> the shapes measured with another process on the GPU (not on disk)


def device_wave(device) -> int:
    """The threads that a CUDA device runs at once: its multiprocessors x the threads of one multiprocessor."""
    props = torch.cuda.get_device_properties(torch.device(device))
    return int(props.multi_processor_count * props.max_threads_per_multi_processor)


def pair_shape(pairs: int, n_src: int, n_tgt: int) -> tuple:
    """(target_block, source_block) of a step of about `pairs` pairs, as block_plan makes them: every target when the
    pairs allow, else square blocks."""
    pairs = max(1, int(pairs))
    target_block = int(max(1, min(max(n_tgt, 1), max(math.isqrt(pairs), pairs // max(1, n_src)))))
    return target_block, int(max(1, min(max(n_src, 1), pairs // target_block)))


def measured_block(device, shape_key: str, first: int, limit: int, step) -> int:
    """The units (rows or pairs) of a block of the filter on device: the smallest of first, 2 first, 4 first, ... at
    which step runs at the rate of the next doubling (within the run-to-run variation of both), at most limit (the
    memory plan). step(units) gives (a function that runs one step, the units it takes). Cached for each GPU model,
    driver, cuBLAS and shape class (gaussian_te_paths cache, as the path rates): a search that the limit cut is
    made again only for a larger limit, and one that ran with another process on the GPU serves this process
    only."""
    from tenex import gaussian_te
    from tenex import gaussian_te_paths
    limit = max(1, int(limit))
    first = max(1, int(first))
    if limit < 2 * first:                   # a single candidate (the call is smaller than two waves): nothing to measure
        return limit
    index = gaussian_te._cuda_index(device)
    info = gaussian_te_paths.device_profile(gaussian_te._module(True), index)['info']
    key = gaussian_te_paths._cache_key(info, 'filter_blocks')
    known = _measured_blocks.get(key)
    if known is None:
        known = gaussian_te_paths._cache_read(key)
        if known is None or known.get('info') != info or not isinstance(known.get('shapes'), dict):
            known = dict(info=info, shapes={})
        _measured_blocks[key] = known
    cached = known['shapes'].get(shape_key)
    if isinstance(cached, dict) and isinstance(cached.get('units'), int) and cached['units'] > 0 and \
            isinstance(cached.get('limit'), int) and (cached.get('reached') is True or limit <= cached['limit']):
        return min(cached['units'], limit)     # the rate reached, or no larger block than the search could take

    def timed(units):
        run, actual = step(units)
        times = []
        for _ in range(1 + FILTER_RUNS):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            run()
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
        times = times[1:]
        return min(times) / max(1, actual), max(times) / max(min(times), 1e-12)
    others_before = gaussian_te_paths.other_processes([index])
    units, (rate, spread) = first, timed(first)
    reached = False
    while 2 * units <= limit:
        rate2, spread2 = timed(2 * units)
        if rate2 * max(spread, spread2) >= rate:        # no shorter time a unit beyond the variation: the rate
            reached = True
            break
        units, rate, spread = 2 * units, rate2, spread2
    others = [o for o in (others_before, gaussian_te_paths.other_processes([index])) if o]
    entry = dict(units=int(units), reached=bool(reached), limit=int(limit))
    if any(c for o in others for c in o.values()):
        local = _measured_blocks_local.setdefault(key, {})       # for this process only
        local[shape_key] = entry
        known = dict(known, shapes=dict(known['shapes'], **local))
        _measured_blocks[key] = known
    else:
        known['shapes'][shape_key] = entry
        gaussian_te_paths._cache_write(key, json.loads(json.dumps(
            dict(known, shapes={k: v for k, v in known['shapes'].items()
                                if k not in _measured_blocks_local.get(key, {})}))))
    gaussian_te.release_device_cache(device)            # (the blocks of the measurement, when the device caches them)
    return int(units)


def _target_row_tensors(n_groups: int, l: int, m: int, on_device: bool) -> tuple:
    """The tensors of the target side of one row of a block of candidates (bytes): the projections of its q = m - l
    columns for each prime (cols: at most one G x m int64 tensor a column), their stack W (G x m x q int64) for each
    prime, and the work of target_nulls for one prime: the two gathers of W of the groups of kind 2, the elimination
    of a left null space (on the CPU the transposed copy of W and the three temporaries of a step of _left_null, on a
    GPU the copy and the pivot columns of degenerate_left_null and its flags), and the null space U (G x l x m) with
    its two weighted copies."""
    G, q = int(n_groups), int(m) - int(l)
    column = 8 * G * int(m)
    work = (column * q, 8 * G * q, G) if on_device else (column * q,) * 4
    return (column,) * (2 * q) + (column * q,) * 2 + (column * q,) * 2 + work + (8 * G * int(l) * int(m),) * 3


def _block_sizes(n_src: int, n_tgt: int, n_time: int, n_groups: int, l: int, m: int, c: int, n_deltas: int,
                 matrices: bool, itemsize: int, same: bool, on_device: bool = False) -> tuple:
    """(kept, row, pair, entry): the bytes of the tensors that candidates keeps for the whole call, and of the tensors
    of one row of a block (with the tensors of its target side, _target_row_tensors; on_device: the filter runs on a
    GPU), one pair of a determinant step and one entry of a chunk of the CSR projections (block_plan)."""
    groups = (n_src * n_groups * l * m, n_tgt * n_groups * l * m, n_tgt * m * n_deltas, m * n_time * (1 + n_deltas))
    # (with the table of the pair step, and the accumulators of the CSR projections of one delta: their projections,
    # hits and bounds of every target)
    kept_sizes = tuple(8 * size for size in groups) * 2 + ((l + 6) * (n_src + n_tgt) * n_groups, PAIR_TABLE_BYTES * l * m,
                                                            *(8 * m * n_tgt,) * 2, *(8 * n_tgt,) * 3)
    values = (1 + c) * n_time
    # the tensors of a row of a block (its residues, the row itself twice and its pooled copy, the bounds of the
    # samples of each group), of a pair of a determinant step (its l x l matrices of float64, int64 and the modulus,
    # its sum and flags) and of an entry of a chunk of the projections from a CSR
    row_sizes = tuple(values * size for size in RESIDUE_TENSORS[8 if itemsize == 8 else 4]) + \
        (values * 8, values * 8, values * 8, 16 * n_groups * n_deltas if n_groups > 1 else 0) + \
        _target_row_tensors(n_groups, l, m, on_device)
    return kept_sizes, row_sizes, pair_tensors(l, matrices, same), entry_tensors(m)


def least_filter_bytes(n_src: int, n_vars: int, n_time: int, n_segments: int, history: int, history_step: int,
                       tau: int, lags: tuple, n_conditions: int, segment_standardize: bool, itemsize: int) -> int:
    """The host bytes of the least blocks of the exact filter of find on the CPU (candidates with one row, one pair
    and one entry of each step, beside what it keeps for the call), from the shape of the call alone: its part of the
    plan of the CPU route (gaussian_te.cpu_host_plan)."""
    k, l = int(history), len(lags)
    q = 2 + k + 2 * int(n_conditions)
    m = q + l
    n_groups = int(n_segments) if bool(segment_standardize) and int(n_segments) > 1 else 1
    n_deltas = len({int(tau)} | {-j * int(history_step) for j in range(k)}) + l
    kept, row, pair, entry = _block_sizes(int(n_src), int(n_vars), int(n_time), n_groups, l, m, 0, n_deltas, False,
                                          int(itemsize), True)
    return int(sum(kept) + sum(row) + sum(pair) + sum(entry))


def block_plan(n_src: int, n_tgt: int, n_time: int, n_groups: int, l: int, m: int, c: int, n_deltas: int, available: int,
               row_block=None, target_block=None, source_block=None, host_available=None,
               matrices: bool = True, segments: bool = False, itemsize: int = 4, same: bool = False,
               device=None) -> tuple:
    """(row_block, target_block, source_block, entry_block) of candidates within `available` bytes: the arrays kept for
    the whole call (projections of the sources and of the targets, the projection rows and their copies placed at each
    delta) first, then the rows of a block (1 + c rows of each target with conditions of their own), the pairs of a
    determinant step and the nonzero entries of a step of the projections from a CSR from what remains, every row,
    pair or entry at once when they fit; host_available bounds the host copy of the rows of a block (8 bytes a value)
    for a filter on a GPU. Given blocks are kept. The flags of each group (the constant source column of each lag, the
    kind of each target) and their float32 copies of a determinant step take l + 6 bytes for each variable and group,
    and the bounds of the samples of each group (group_bounds) of a row of a block 16 bytes for each delta and group.
    matrices: the pairs of a step hold their l x l matrices of products of PyTorch (the native steps of the CPU and
    of a GPU do not).
    itemsize: bytes of a value of the rows (4 float32, 8 float64: their residue tensors, RESIDUE_TENSORS). same: the
    pairs of a step come with the mask of the pairs left out (pair_tensors).
    segments: `available` is the room of a CUDA device, where every tensor counts in the segments of the PyTorch
    allocator (reserved_bytes), beside the held free blocks of ``device`` (the CUDA device of the room, fitting_items;
    None: from an empty cache)."""
    from tenex._memory_plan import tensor_items
    kept_sizes, row_sizes, pair_sizes, entry_sizes = _block_sizes(n_src, n_tgt, n_time, n_groups, l, m, c, n_deltas,
                                                                  matrices, itemsize, same, on_device=segments)
    kept = sum(kept_sizes)
    left = max(0, int(available) - kept)
    values = (1 + c) * n_time

    def count(total, sizes):
        if segments:
            return tensor_items(total, sizes, int(available), held=kept_sizes, device=device)
        return max(1, min(total, left // max(1, sum(sizes))))
    if row_block is None:
        row_block = count(max(n_src, n_tgt, 1), row_sizes)
        if host_available is not None:
            row_block = int(max(1, min(row_block, int(host_available) // max(1, values * 8))))
    if target_block is None or source_block is None:
        pairs = count(max(1, n_src) * max(1, n_tgt), pair_sizes)
        if target_block is None:                 # every target when the pairs allow, else square blocks
            target_block = int(max(1, min(max(n_tgt, 1), max(math.isqrt(pairs), pairs // max(1, n_src)))))
        if source_block is None:
            source_block = int(max(1, min(max(n_src, 1), pairs // target_block)))
    entry_block = count(max(1, left // sum(entry_sizes)), entry_sizes)
    return int(row_block), int(target_block), int(source_block), int(entry_block)


def _in_intercept_span(rows: torch.Tensor, proj: Projector, deltas: list, by_segment: bool) -> torch.Tensor:
    """Rows whose model columns at every delta lie in the span of the intercept: with several standardized segments
    a series constant within every whole segment (standardized to 0), else a column with one value over the pooled
    samples."""
    smp = proj.samples
    out = torch.ones(rows.shape[0], dtype=torch.bool, device=rows.device)
    if by_segment:
        for g in range(len(smp.starts)):
            seg = rows[:, int(smp.starts[g]):int(smp.ends[g])]
            out &= seg.max(dim=1).values == seg.min(dim=1).values
        return out
    for delta in deltas:
        parts = []
        for g in range(len(smp.starts)):
            t0 = int(smp.starts[g]) + smp.lead + int(delta)
            count = int(smp.counts[g])
            if count:
                parts.append(rows[:, t0:t0 + count])
        block = torch.cat(parts, dim=1)
        out &= block.max(dim=1).values == block.min(dim=1).values
    return out


def _explained_row(row: torch.Tensor, proj: Projector, tau: int, history: int, history_step: int,
                   lags: tuple) -> bool:
    """Checker.target_explained of one target series (a row of input values on any device) with the samples of
    proj: with several standardized segments, a target whose future lies in the span of the intercept and z in
    every segment can still have s(x | 1, z) > 0 over the pooled samples (other scales in each segment), so the
    rank analysis of each segment (reduce) leaves it with every source. This exact test of the pooled samples
    leaves it out when its future lies in the span of the intercept and its own lags (s(x | 1, z) = 0)."""
    values = row.detach().to('cpu', torch.float64).numpy()[None]
    checker = Checker(values, None, proj.samples.starts, values.shape[1], tau=tau, history=history,
                      history_step=history_step, lags=lags, segment_standardize=True, sample_major=False)
    return checker.target_explained(0)


def _rows_copy(data, index, sample_major: bool) -> np.ndarray:
    """The rows ``index`` of the input (variables x time, or time x variables when sample_major; compressed gene rows
    are read through their own row reads) as a C-contiguous (len(index) x time) array of float32 or float64 values
    (float64 for other types). A dense input is copied into pages of an anonymous mapping of the copy's own, which go
    back to the system when the copy is freed: a copy from the heap of the C library made by the thread of the
    filter stays in the arena of that thread after it is freed (malloc_trim gives back no top of such an arena), so
    the memory of the largest block of rows would stay taken for the process after every filter."""
    if not isinstance(data, np.ndarray):
        x = np.ascontiguousarray(data[:, index].T if sample_major else data[index])
        return x if x.dtype in (np.float32, np.float64) else x.astype(np.float64)
    index = np.asarray(index, dtype=np.int64)
    n_time = int(data.shape[0] if sample_major else data.shape[1])
    dtype = data.dtype if data.dtype in (np.float32, np.float64) else np.dtype(np.float64)
    size = int(len(index)) * n_time * dtype.itemsize
    if size == 0:
        return np.empty((len(index), n_time), dtype=dtype)
    import mmap
    out = np.frombuffer(mmap.mmap(-1, size), dtype=dtype).reshape(len(index), n_time)
    if data.dtype == dtype:
        # (mode 'clip': the indices lie in range, and a take of mode 'raise' writes through a buffer of the size of out)
        np.take(data.T if sample_major else data, index, axis=0, out=out, mode='clip')
    else:
        out[...] = (data[:, index].T if sample_major else data[index])
    return out


def find(source_index, checker_args: dict, device=None, device_csr=None, available: int | None = None,
         devices=None):
    """The degenerate pairs of a call: (i, target, sign) arrays, i the index into source_index. The candidates are the
    pairs that pass the exact filter (candidates), on device (a torch.device, the CPU by default), and the exact test
    of Checker decides each of them. The result reads the input values only, never the values of a route.
    device_csr: the CSR of the data by variable on device (the exact input values), read instead of the rows.
    available: the bytes the filter may take on device (memory_available(device) when None). devices: the CUDA
    device indices that share the pass of native_projections over a dense input (device alone when None)."""
    device = torch.device('cpu') if device is None else device
    data, sample_major = checker_args['data'], checker_args['sample_major']
    n_time = int(checker_args['n_time'])
    n_vars = data.shape[1] if sample_major else data.shape[0]
    src = np.asarray(source_index, dtype=np.int64)
    starts = np.asarray(checker_args['starts'], dtype=np.int64)
    lags = tuple(int(v) for v in checker_args['lags'])
    history, step = int(checker_args['history']), int(checker_args['history_step'])
    checker = Checker(**checker_args)

    def rows_of(index):
        return torch.from_numpy(_rows_copy(data, index, sample_major)).to(device)

    cond = checker_args['conditions']
    cond_t = None if cond is None or np.shape(cond)[0] == 0 else \
        torch.from_numpy(np.ascontiguousarray(cond, dtype=np.float64)).to(device)
    # self pairs are left out: the routes never compute the TE of a variable with itself (0 in every output)
    src_t = torch.as_tensor(src, device=device)

    def same(i0, i1, j0, j1):
        return src_t[i0:i1, None] == torch.arange(j0, j1, device=device)[None, :]
    by_segment = bool(checker_args['segment_standardize']) and len(starts) > 1
    source_of = np.full(n_vars, -1, dtype=np.int64)
    first = np.unique(src, return_index=True)
    source_of[first[0]] = first[1]                    # each source read with the targets (the first of repeats)

    def reduce(j, gi):
        return checker.target_columns(int(j), [gi] if by_segment else range(len(starts)))
    projector = None
    if NATIVE_PROJECTIONS and device.type == 'cuda' and not by_segment and device_csr is None and \
            isinstance(data, np.ndarray) and data.dtype in (np.float32, np.float64) and data.flags.c_contiguous:
        pass_devices = [device.index or 0] + [int(d) for d in (devices or []) if int(d) != (device.index or 0)]

        def projector(proj, deltas):
            if proj.samples.n == 0 or not native_fits(proj.m, deltas):
                return None
            return native_projections(data, sample_major, proj, deltas, pass_devices, available)
    ci, cj = candidates(len(src), lambda a, b: rows_of(src[a:b]), n_vars, lambda a, b: rows_of(np.arange(a, b)),
                        cond_t, starts=starts, n_time=n_time, tau=int(checker_args['tau']), history=history,
                        history_step=step, lags=lags, segment_standardize=bool(checker_args['segment_standardize']),
                        device=device, same=same, reduce=reduce, source_of=source_of,
                        csr=None if by_segment or device_csr is None else device_csr, available=available,
                        projector=projector)
    keep, signs = [], []
    for i, j in zip(ci.tolist(), cj.tolist()):
        degenerate, sign = checker.check(int(src[i]), int(j))
        keep.append(degenerate)
        signs.append(sign)
    keep = np.asarray(keep, dtype=bool)
    if len(keep) == 0:
        return ci, cj, np.empty(0, dtype=np.int64)
    return ci[keep], cj[keep], np.asarray(signs, dtype=np.int64)[keep]


def _put(array, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
    if array is None or len(rows) == 0:
        return
    if torch.is_tensor(array):
        r = torch.as_tensor(rows, device=array.device)
        c = torch.as_tensor(cols, device=array.device)
        array[r, c] = torch.as_tensor(values, dtype=array.dtype, device=array.device)
    else:
        array[rows, cols] = values.astype(array.dtype)


def write(out, out_rows, found, p_value: bool = True) -> None:
    """TE = +inf and partial correlation +-1 (R = 1 for several lags) of the degenerate pairs in the outputs (te,
    partial correlation, p-value), and p-value 0 when p_value."""
    i, j, sign = found
    if len(i) == 0:
        return
    rows = np.asarray(out_rows, dtype=np.int64)[i]
    _put(out[0], rows, j, np.full(len(i), np.inf))
    _put(out[1], rows, j, sign.astype(np.float64))
    if p_value:
        _put(out[2], rows, j, np.zeros(len(i)))
