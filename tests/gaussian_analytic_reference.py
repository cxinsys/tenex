"""Float64 NumPy reference of the analytic p-values of compute(density='gaussian') for the tests (docs/compute.md,
"Analytic p-values"). It follows the arithmetic of the native code in the same order (fixed-order sums in blocks of
64, the radix-2 FFT with the table of cos and sin of pi / 2^m, the Lentz continued fraction of the incomplete beta)
with NumPy log1p and exp, and least squares of NumPy for the series. p_values() takes the series of the native code
when they are given (the arithmetic of the p-values alone), else its own."""
import math

import numpy as np

SMALLEST_P = float(np.nextafter(np.float32(0), np.float32(1)))
BLOCK = 64
VARIANCE_FLOOR = 1e-12
H = float.fromhex
# cos(pi / 2^m), sin(pi / 2^m), m = 0 .. 40, correctly rounded
ANGLE = [
    (H('-0x1.0000000000000p+0'), H('0x0.0p+0')), (H('0x0.0p+0'), H('0x1.0000000000000p+0')),
    (H('0x1.6a09e667f3bcdp-1'), H('0x1.6a09e667f3bcdp-1')), (H('0x1.d906bcf328d46p-1'), H('0x1.87de2a6aea963p-2')),
    (H('0x1.f6297cff75cb0p-1'), H('0x1.8f8b83c69a60bp-3')), (H('0x1.fd88da3d12526p-1'), H('0x1.917a6bc29b42cp-4')),
    (H('0x1.ff621e3796d7ep-1'), H('0x1.91f65f10dd814p-5')), (H('0x1.ffd886084cd0dp-1'), H('0x1.92155f7a3667ep-6')),
    (H('0x1.fff62169b92dbp-1'), H('0x1.921d1fcdec784p-7')), (H('0x1.fffd8858e8a92p-1'), H('0x1.921f0fe670071p-8')),
    (H('0x1.ffff621621d02p-1'), H('0x1.921f8becca4bap-9')), (H('0x1.ffffd88586ee6p-1'), H('0x1.921faaee6472dp-10')),
    (H('0x1.fffff62161a34p-1'), H('0x1.921fb2aecb360p-11')), (H('0x1.fffffd8858675p-1'), H('0x1.921fb49ee4ea6p-12')),
    (H('0x1.ffffff6216186p-1'), H('0x1.921fb51aeb57bp-13')), (H('0x1.ffffffd885862p-1'), H('0x1.921fb539ecf31p-14')),
    (H('0x1.fffffff621619p-1'), H('0x1.921fb541ad59ep-15')), (H('0x1.fffffffd88586p-1'), H('0x1.921fb5439d73ap-16')),
    (H('0x1.ffffffff62162p-1'), H('0x1.921fb544197a1p-17')), (H('0x1.ffffffffd8858p-1'), H('0x1.921fb544387bap-18')),
    (H('0x1.fffffffff6216p-1'), H('0x1.921fb544403c1p-19')), (H('0x1.fffffffffd886p-1'), H('0x1.921fb544422c2p-20')),
    (H('0x1.ffffffffff621p-1'), H('0x1.921fb54442a83p-21')), (H('0x1.ffffffffffd88p-1'), H('0x1.921fb54442c73p-22')),
    (H('0x1.fffffffffff62p-1'), H('0x1.921fb54442cefp-23')), (H('0x1.fffffffffffd9p-1'), H('0x1.921fb54442d0ep-24')),
    (H('0x1.ffffffffffff6p-1'), H('0x1.921fb54442d16p-25')), (H('0x1.ffffffffffffep-1'), H('0x1.921fb54442d18p-26')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-27')), (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-28')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-29')), (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-30')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-31')), (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-32')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-33')), (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-34')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-35')), (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-36')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-37')), (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-38')),
    (H('0x1.0000000000000p+0'), H('0x1.921fb54442d18p-39'))]
STIRLING = (H('0x1.5555555555555p-4'), H('-0x1.6c16c16c16c17p-9'), H('0x1.a01a01a01a01ap-11'),
            H('-0x1.3813813813814p-11'), H('0x1.b951e2b18ff23p-11'), H('-0x1.f6ab0d9993c7dp-10'),
            H('0x1.a41a41a41a41ap-8'), H('-0x1.e4286cb0f5398p-6'))
LGAMMA_HALF = {1: H('0x1.250d048e7a1bdp-1'), 2: 0.0, 3: H('-0x1.eeb95b094c191p-4'), 4: 0.0}


def fixed_sum(x):
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    nb = -(-n // BLOCK)
    if nb * BLOCK - n:
        x = np.concatenate([x, np.zeros(x.shape[:-1] + (nb * BLOCK - n,))], axis=-1)
    xr = x.reshape(x.shape[:-1] + (nb, BLOCK))
    acc = np.zeros(xr.shape[:-1])
    for i in range(BLOCK):
        acc = acc + xr[..., i]
    tot = np.zeros(x.shape[:-1])
    for b in range(nb):
        tot = tot + acc[..., b]
    return tot


def twiddles(L):
    p = int(L).bit_length() - 1
    j = np.arange(L // 2, dtype=np.int64)
    wr, wi = np.ones(L // 2), np.zeros(L // 2)
    for bit in range(p - 1):
        c, s = ANGLE[p - 1 - bit]
        on = ((j >> bit) & 1).astype(bool)
        nr = wr[on] * c - wi[on] * (-s)
        ni = wr[on] * (-s) + wi[on] * c
        wr[on], wi[on] = nr, ni
    return wr, wi


def fft(xr):
    xr = np.array(xr, dtype=np.float64)
    L = xr.shape[-1]
    xi = np.zeros_like(xr)
    p = L.bit_length() - 1
    rev = np.zeros(L, dtype=np.int64)
    for b in range(p):
        rev |= ((np.arange(L) >> b) & 1) << (p - 1 - b)
    xr, xi = xr[..., rev], xi[..., rev]
    wr, wi = twiddles(L)
    half = 1
    while half < L:
        step = L // (2 * half)
        tr, ti = wr[::step][:half], wi[::step][:half]
        shape = xr.shape[:-1] + (L // (2 * half), 2, half)
        ar, ai = xr.reshape(shape), xi.reshape(shape)
        br = ar[..., 1, :] * tr - ai[..., 1, :] * ti
        bi = ar[..., 1, :] * ti + ai[..., 1, :] * tr
        xr = np.stack([ar[..., 0, :] + br, ar[..., 0, :] - br], axis=-2).reshape(xr.shape)
        xi = np.stack([ai[..., 0, :] + bi, ai[..., 0, :] - bi], axis=-2).reshape(xi.shape)
        half *= 2
    return xr, xi


def cos_table(L, D):
    wr, _ = twiddles(L)
    j = (np.arange(L // 2 + 1, dtype=np.int64) * int(D)) % L
    return np.where(j < L // 2, wr[j % (L // 2)], -wr[(j - L // 2) % (L // 2)])


def log_beta_difference(a, b):
    a = np.asarray(a, dtype=np.float64)
    n = np.where(a < 10.0, np.ceil(10.0 - a), 0.0)
    shift = np.zeros_like(a)
    for i in range(int(n.max()) if n.size else 0):
        shift = np.where(i < n, shift + np.log1p(b / (a + i)), shift)
    z = a + n

    def phi(v):
        y = 1.0 / (v * v)
        s = STIRLING[7]
        for c in STIRLING[6::-1]:
            s = c + y * s
        return s / v
    return (z - 0.5) * np.log1p(b / z) + b * np.log1p((z + b) - 1.0) - b + (phi(z + b) - phi(z)) - shift


FRACTION_TOLERANCE = 2.0 ** -52
FRACTION_FLOOR = 2.0 ** -1000
FRACTION_MAX_TERMS = 1 << 18


def incomplete_beta_fraction(a, b, x):
    """S of I_x(a, b) = x^a (1 - x)^b / (a B(a, b) S), S = 1 + c_1 / (1 + c_2 / (1 + ...)) (DLMF 8.17.22 and 8.17.23),
    by the modified Lentz method with the operations of the native code in its order (gaussian_te_bartlett.h,
    incomplete_beta_fraction), element by element."""
    a, b, x = (np.atleast_1d(np.array(v, dtype=np.float64)) for v in np.broadcast_arrays(a, b, x))
    value = np.ones_like(x)
    numerator_ratio = np.ones_like(x)
    denominator_ratio = np.zeros_like(x)
    active = np.flatnonzero(np.ones(x.shape, dtype=bool))
    flat = [v.reshape(-1) for v in (a, b, x, value, numerator_ratio, denominator_ratio)]
    av, bv, xv, value_f, numerator_f, denominator_f = flat
    n = 0
    while active.size and n < FRACTION_MAX_TERMS:
        n += 1
        k = float(n // 2)
        ai, bi = av[active], bv[active]
        e = k * (bi - k) if n % 2 == 0 else -((ai + k) * ((ai + bi) + k))
        c = (e * xv[active]) / ((ai + float(n - 1)) * (ai + float(n)))
        numerator = 1.0 + c / numerator_f[active]
        numerator = np.where(numerator == 0.0, FRACTION_FLOOR, numerator)
        inverse = 1.0 + c * denominator_f[active]
        inverse = np.where(inverse == 0.0, FRACTION_FLOOR, inverse)
        denominator = 1.0 / inverse
        step = numerator * denominator
        value_f[active] = value_f[active] * step
        numerator_f[active] = numerator
        denominator_f[active] = denominator
        change = step - 1.0
        active = active[(change >= FRACTION_TOLERANCE) | (change <= -FRACTION_TOLERANCE)]
    return value_f.reshape(x.shape)


def f_tail(Q, df, m):
    """Upper tail of F(m, df) at Q / m: I_x(df / 2, m / 2), x = df / (df + Q), on the side where the fraction converges
    fast (DLMF 8.17(v)), with I_x(a, b) = 1 - I_(1-x)(b, a) on the other (DLMF 8.17.4)."""
    Q, df = np.asarray(Q, dtype=np.float64), np.asarray(df, dtype=np.float64)
    a, b = 0.5 * df, 0.5 * float(m)
    pos = Q > 0.0
    Qs = np.where(pos, Q, 1.0)
    x = df / (df + Qs)
    log_beta = LGAMMA_HALF[int(m)] - log_beta_difference(a, b)
    factor = np.exp((a * -np.log1p(Qs / df) + b * -np.log1p(df / Qs)) - log_beta)
    direct = x < (a + 1.0) / (a + b + 2.0)
    s_direct = incomplete_beta_fraction(a, b, np.where(direct, x, 0.0))
    s_other = incomplete_beta_fraction(b, a, np.where(direct, 0.0, Qs / (df + Qs)))
    p = np.where(direct, factor / (a * s_direct), 1.0 - factor / (b * s_other))
    return np.where(pos, np.clip(p, SMALLEST_P, 1.0), 1.0)


def _residual(Y, Z):
    Y = np.atleast_2d(Y)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    if Z is None or len(Z) == 0:
        out = Yc
    else:
        Zc = Z - Z.mean(axis=1, keepdims=True)
        out = Yc - np.linalg.lstsq(Zc.T, Yc.T, rcond=1e-12)[0].T @ Zc
    out[(out * out).sum(axis=1) <= VARIANCE_FLOOR * (Yc * Yc).sum(axis=1)] = 0.0
    return out


def _standardize(x, bounds):
    x = np.array(x, dtype=np.float64)
    for a, b in bounds:
        seg = x[:, a:b]
        mu = seg.mean(axis=1, keepdims=True)
        sd = np.sqrt(((seg - mu) ** 2).mean(axis=1, keepdims=True))
        x[:, a:b] = np.where(sd > 0, (seg - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    return x


def series(data, source_index, *, tau=1, history=1, history_step=1, source_lags=(0,), conditions=None, segments=None):
    """e (variables x N), s (sources x N) and the samples of each segment, as the native analytic_series."""
    x = np.asarray(data, dtype=np.float64)
    n, T = x.shape
    s0 = [0] if segments is None else [int(v) for v in segments]
    bounds = list(zip(s0, s0[1:] + [T]))
    c = np.zeros((0, T)) if conditions is None else np.atleast_2d(np.asarray(conditions, dtype=np.float64))
    x = _standardize(x, bounds)
    c = _standardize(c, bounds) if len(c) else c
    lead = max((history - 1) * history_step, max(source_lags))
    ts = [np.arange(a + lead, b - tau) for a, b in bounds]
    counts = [len(t) for t in ts]
    t = np.concatenate(ts)
    cond = np.vstack([c[:, t + tau], c[:, t]]) if len(c) else np.zeros((0, len(t)))
    e = np.stack([_residual(x[j, t + tau], np.vstack([x[j, t - i * history_step] for i in range(history)] +
                                                     ([cond] if len(cond) else [])))[0] for j in range(n)])
    s = _residual(x[np.asarray(source_index)][:, t], cond if len(cond) else None)
    return e, s, counts


def normalized_periodograms(v, counts, L):
    v = np.atleast_2d(v)
    P = np.zeros((v.shape[0], L // 2 + 1))
    start = 0
    for ng in counts:
        seg = np.zeros((v.shape[0], L))
        seg[:, :ng] = v[:, start:start + ng]
        xr, xi = fft(seg)
        P = P + (xr[:, :L // 2 + 1] * xr[:, :L // 2 + 1] + xi[:, :L // 2 + 1] * xi[:, :L // 2 + 1])
        start += ng
    S = fixed_sum(v * v)
    return np.where(S[:, None] > 0, P / np.where(S > 0, S, 1.0)[:, None], 0.0)


def bartlett_terms(Ae, As, L, N, D=0):
    w = np.full(L // 2 + 1, 2.0)
    w[0] = w[-1] = 1.0
    ck = cos_table(L, D) if D else None
    F = np.empty((As.shape[0], Ae.shape[0]))
    V = np.empty_like(F)
    for i in range(As.shape[0]):
        prod = Ae * As[i]
        if ck is not None:
            prod = prod * ck
        F[i] = fixed_sum(w * prod) / L
        V[i] = fixed_sum(w * ((Ae * Ae) * (As[i] * As[i]))) / (float(N) * float(L))
    return F, V


def p_values(r, rank, source_index, counts, e, s, *, tau=1, q=1, source_lags=(0,)):
    """The analytic p-values (sources x variables) with f, nu and df, from the statistic r (R), the rank of each
    pair (rank 0: p = 1), the series e, s and the samples of each segment."""
    lags = tuple(sorted(int(v) for v in source_lags))
    span = lags[-1] - lags[0]
    N = sum(counts)
    pad = lambda v: 1 << int(math.ceil(math.log2(v)))                      # noqa: E731
    several = len(counts) > 1
    pcounts = counts if several else [N]
    L = pad(2 * max(pcounts) + span)
    Ae, As = normalized_periodograms(e, pcounts, L), normalized_periodograms(s, pcounts, L)
    F0, V = bartlett_terms(Ae, As, L, N)
    nu = np.where(V > 0, ((2.0 * F0) * F0) / np.where(V > 0, V, 1.0), np.inf)
    if several:
        Fg, nug, start = [], [], 0
        for ng in counts:
            if ng > 1:
                Lg = pad(2 * ng + span)
                fg, vg = bartlett_terms(normalized_periodograms(e[:, start:start + ng], [ng], Lg),
                                        normalized_periodograms(s[:, start:start + ng], [ng], Lg), Lg, ng)
                Fg.append(fg)
                nug.append(np.where(vg > 0, ((2.0 * fg) * fg) / np.where(vg > 0, vg, 1.0), np.inf))
            start += ng
        if Fg:
            F0 = np.maximum(F0, np.max(np.stack(Fg), axis=0))
            nu = np.min(np.stack(nug), axis=0)
        else:
            nu = np.full_like(F0, np.inf)
    if len(lags) == 1:
        f = np.maximum(1.0, F0)
    else:
        diffs = sorted({abs(a - b) for a in lags for b in lags} - {0})
        G = {0: F0}
        Sd = {0: np.ones(As.shape[0])}
        for D in diffs:
            G[D] = bartlett_terms(Ae, As, L, N, D)[0]
            Sd[D] = bartlett_terms(np.ones((1, L // 2 + 1)), As, L, N, D)[0][:, 0]
        f = np.empty_like(F0)
        for i in range(As.shape[0]):
            S = np.array([[Sd[abs(a - b)][i] for b in lags] for a in lags])
            w_, V_ = np.linalg.eigh(S)
            ok = w_ > 1e-12 * w_.max()
            Sih = V_[:, ok] / np.sqrt(w_[ok])
            for j in range(Ae.shape[0]):
                Gm = np.array([[G[abs(a - b)][i, j] for b in lags] for a in lags])
                f[i, j] = max(1.0, np.linalg.eigvalsh(Sih.T @ Gm @ Sih).max())
    if tau >= 2:
        nu = nu / float(tau)
    mm = np.maximum(np.asarray(rank), 1)
    df_r = np.maximum(1.0, N / f - q - mm - 1)
    df = np.maximum(1.0, np.minimum(df_r, nu))
    R2 = np.minimum(np.asarray(r) ** 2, 1.0)
    Q = np.where(R2 < 1.0, df_r * (R2 / np.where(R2 < 1.0, 1.0 - R2, 1.0)), 1e300)
    p = np.ones_like(f)
    for mval in np.unique(mm):
        on = mm == mval
        p[on] = f_tail(Q[on], df[on], int(mval))
    p = np.where((R2 > 0) & (np.asarray(rank) > 0), p, 1.0)
    p[np.arange(len(source_index)), np.asarray(source_index)] = 1.0
    return dict(p=p, f=f, nu=nu, df=df, F0=F0, V=V, L=L)
