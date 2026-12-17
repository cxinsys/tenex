// Analytic p-values of the Gaussian TE: the arithmetic shared by the CPU and the CUDA code (host and device
// functions; the CPU extension is compiled with -ffp-contract=off and the CUDA extension with --fmad=false, so every
// product is rounded before its sum and the same inputs give the same bits on both).
//
// The partial correlation r of a pair (the multiple partial correlation R of l source lags) is tested against the
// t law (F law) at an effective number of samples N / f. f is the Bartlett factor of the two series of the pair: the
// residual e of the target future given its conditioning set and the source series s given the conditions, both
// over the samples of the call (the series of bartlett_series). With rho the sample autocorrelations of a series
// pooled within the segments (a lag never crosses a segment),
//   F(D) = sum over every lag k of rho_e(k) rho_s(k + D),  f = max(1, F(0))        (one source lag)
// computed from zero-padded periodograms: A_v(k) = P_v(k) / sum v^2, P_v the sum over the segments of |FFT_L|^2 of
// the samples of v in the segment, L = 2^ceil(log2(2 N_max + span)) (N_max the samples of the longest segment, span
// the largest minus the smallest source lag), so that F(D) = sum over k = 0 .. L/2 of w_k A_e(k) A_s(k) c_k(D) / L
// (w_0 = w_(L/2) = 1, w_k = 2 otherwise, c_k(D) = cos(2 pi k D / L)) is the exact lag sum (no circular wrap). The
// uncertainty of F(0) gives the Satterthwaite degrees of freedom nu = 2 F(0)^2 / V, V = sum w_k (A_e A_e)(A_s A_s) /
// (N L). With several segments F(0) is the larger of the pooled value and the largest value of a segment, and nu the
// smallest nu of a segment (each segment with more than one sample by these formulas on its own samples); for
// tau >= 2 nu is divided by tau. Several source lags: f = max(1, largest eigenvalue of S^-1 G), G_ab = F(l_a - l_b)
// (G_aa = F(0)), S_ab = rho_s(l_a - l_b). Then df_r = max(1, N / f - q - m - 1) (q conditioning regressors, m the
// lags that are not degenerate), df = max(1, min(df_r, nu)), Q = df_r R^2 / (1 - R^2) and p = I_x(df / 2, m / 2),
// x = df / (df + Q): the upper tail of F(m, df) at Q / m (the two-sided t tail for m = 1), at least kSmallestPValue.
//
// Fixed order: every sum over the frequencies or the samples is a FixedSum (blocks of kBlock consecutive terms in
// index order, then the block sums in block order). The FFT is the iterative radix-2 decimation in time with the
// bit-reversed input and the twiddles W_L^j built from the table of cos and sin of pi / 2^m. The tail is the
// modified Lentz continued fraction of the incomplete beta with log B(a, b) from the Stirling series, log1p and exp
// of gaussian_te_fixed_math.h. The largest eigenvalue: a Cholesky factorization of S and kJacobiSweeps cyclic
// Jacobi sweeps.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "gaussian_te_common.h"
#include "gaussian_te_fixed_math.h"

namespace gaussian_te {
namespace bartlett {

constexpr int kBlock = 64;                                   // terms of a block of a FixedSum
constexpr int kMaxDifferences = kMaxSourceLags * (kMaxSourceLags - 1) / 2;   // distinct lag differences
constexpr int kJacobiSweeps = 6;
constexpr double kStirlingFrom = 10.0;                       // log B(a, b) by the Stirling series from a = 10 on
constexpr int kMaxAngle = 41;                                // FFT lengths up to 2^41

struct Constants {
    double angle_cos[kMaxAngle];                             // cos(pi / 2^m), m = 0 .. 40, correctly rounded
    double angle_sin[kMaxAngle];                             // sin(pi / 2^m)
    double stirling[8];                                      // B_2k / (2k (2k - 1)), k = 1 .. 8
    double lgamma_half[5];                                   // lgamma(m / 2), m = 1 .. 4 (index m)
};

constexpr Constants kConstants = {
    {-0x1.0000000000000p+0, 0x0.0p+0, 0x1.6a09e667f3bcdp-1, 0x1.d906bcf328d46p-1, 0x1.f6297cff75cb0p-1,
     0x1.fd88da3d12526p-1, 0x1.ff621e3796d7ep-1, 0x1.ffd886084cd0dp-1, 0x1.fff62169b92dbp-1, 0x1.fffd8858e8a92p-1,
     0x1.ffff621621d02p-1, 0x1.ffffd88586ee6p-1, 0x1.fffff62161a34p-1, 0x1.fffffd8858675p-1, 0x1.ffffff6216186p-1,
     0x1.ffffffd885862p-1, 0x1.fffffff621619p-1, 0x1.fffffffd88586p-1, 0x1.ffffffff62162p-1, 0x1.ffffffffd8858p-1,
     0x1.fffffffff6216p-1, 0x1.fffffffffd886p-1, 0x1.ffffffffff621p-1, 0x1.ffffffffffd88p-1, 0x1.fffffffffff62p-1,
     0x1.fffffffffffd9p-1, 0x1.ffffffffffff6p-1, 0x1.ffffffffffffep-1, 0x1.0000000000000p+0, 0x1.0000000000000p+0,
     0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0,
     0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p+0,
     0x1.0000000000000p+0},
    {0x0.0p+0, 0x1.0000000000000p+0, 0x1.6a09e667f3bcdp-1, 0x1.87de2a6aea963p-2, 0x1.8f8b83c69a60bp-3,
     0x1.917a6bc29b42cp-4, 0x1.91f65f10dd814p-5, 0x1.92155f7a3667ep-6, 0x1.921d1fcdec784p-7, 0x1.921f0fe670071p-8,
     0x1.921f8becca4bap-9, 0x1.921faaee6472dp-10, 0x1.921fb2aecb360p-11, 0x1.921fb49ee4ea6p-12,
     0x1.921fb51aeb57bp-13, 0x1.921fb539ecf31p-14, 0x1.921fb541ad59ep-15, 0x1.921fb5439d73ap-16,
     0x1.921fb544197a1p-17, 0x1.921fb544387bap-18, 0x1.921fb544403c1p-19, 0x1.921fb544422c2p-20,
     0x1.921fb54442a83p-21, 0x1.921fb54442c73p-22, 0x1.921fb54442cefp-23, 0x1.921fb54442d0ep-24,
     0x1.921fb54442d16p-25, 0x1.921fb54442d18p-26, 0x1.921fb54442d18p-27, 0x1.921fb54442d18p-28,
     0x1.921fb54442d18p-29, 0x1.921fb54442d18p-30, 0x1.921fb54442d18p-31, 0x1.921fb54442d18p-32,
     0x1.921fb54442d18p-33, 0x1.921fb54442d18p-34, 0x1.921fb54442d18p-35, 0x1.921fb54442d18p-36,
     0x1.921fb54442d18p-37, 0x1.921fb54442d18p-38, 0x1.921fb54442d18p-39},
    {0x1.5555555555555p-4, -0x1.6c16c16c16c17p-9, 0x1.a01a01a01a01ap-11, -0x1.3813813813814p-11,
     0x1.b951e2b18ff23p-11, -0x1.f6ab0d9993c7dp-10, 0x1.a41a41a41a41ap-8, -0x1.e4286cb0f5398p-6},
    {0.0, 0x1.250d048e7a1bdp-1, 0.0, -0x1.eeb95b094c191p-4, 0.0}};

#if defined(__CUDACC__)
__device__ const Constants kDeviceConstants = kConstants;
#endif

GTE_HOST_DEVICE const Constants& constants() {
#if defined(__CUDA_ARCH__)
    return kDeviceConstants;
#else
    return kConstants;
#endif
}

GTE_HOST_DEVICE double infinity() { return std::numeric_limits<double>::infinity(); }

// A sum in fixed order: blocks of kBlock consecutive terms added in index order, the block sums in block order.
struct FixedSum {
    double total = 0.0;
    double block = 0.0;
    int count = 0;
    GTE_HOST_DEVICE void add(double v) {
        block = block + v;
        if (++count == kBlock) {
            total = total + block;
            block = 0.0;
            count = 0;
        }
    }
    GTE_HOST_DEVICE double value() const { return count ? total + block : total; }
};

// The smallest power of two at or above v (v >= 1).
GTE_HOST_DEVICE int64_t padded_length(int64_t v) {
    int64_t L = 1;
    while (L < v) L <<= 1;
    return L;
}

GTE_HOST_DEVICE int log2_of(int64_t L) {
    int p = 0;
    while ((int64_t(1) << p) < L) ++p;
    return p;
}

// W_L^j = exp(-2 pi i j / L), 0 <= j < L / 2, L = 2^p: the product over the set bits of j (lowest first) of
// (cos, -sin)(pi / 2^(p - 1 - bit)), each complex product (a c - b d, a d + b c) with its four products rounded.
GTE_HOST_DEVICE void twiddle(int64_t j, int p, double& wr, double& wi) {
    const Constants& k = constants();
    wr = 1.0;
    wi = 0.0;
    for (int bit = 0; bit < p - 1; ++bit) {
        if (!((j >> bit) & 1)) continue;
        const double c = k.angle_cos[p - 1 - bit], ms = -k.angle_sin[p - 1 - bit];
        const double nr = wr * c - wi * ms;
        const double ni = wr * ms + wi * c;
        wr = nr;
        wi = ni;
    }
}

GTE_HOST_DEVICE int64_t bit_reverse(int64_t i, int p) {
    int64_t r = 0;
    for (int b = 0; b < p; ++b) r |= ((i >> b) & 1) << (p - 1 - b);
    return r;
}

// One butterfly of the radix-2 FFT: the bottom element times the twiddle, then top + t and top - t.
GTE_HOST_DEVICE void butterfly(double* re, double* im, int64_t top, int64_t bottom, double wr, double wi) {
    const double ar = re[bottom], ai = im[bottom];
    const double br = ar * wr - ai * wi;
    const double bi = ar * wi + ai * wr;
    const double tr = re[top], ti = im[top];
    re[top] = tr + br;
    im[top] = ti + bi;
    re[bottom] = tr - br;
    im[bottom] = ti - bi;
}

// The butterfly b (0 <= b < L / 2) of the stage of half-length `half`: its top and bottom index and its twiddle index
// in the table of W_L^j (j < L / 2).
GTE_HOST_DEVICE void butterfly_of(int64_t b, int64_t half, int64_t L, int64_t& top, int64_t& bottom, int64_t& j) {
    const int64_t group = b / half, t = b - group * half;
    top = group * 2 * half + t;
    bottom = top + half;
    j = t * (L / (2 * half));
}

// c_k(D) = Re W_L^(k D mod L) from the table of the real parts of W_L^j, j < L / 2 (W^(j + L/2) = -W^j). L is a power
// of two, so k D mod L is the low bits of the product (exact in unsigned 64-bit arithmetic).
GTE_HOST_DEVICE double cos_weight(const double* wr, int64_t k, int64_t D, int64_t L) {
    const int64_t j = int64_t((uint64_t(k) * uint64_t(D)) & uint64_t(L - 1));
    return j < L / 2 ? wr[j] : -wr[j - L / 2];
}

// The frequency weight: 1 at k = 0 and k = L / 2, 2 otherwise (an exact product).
GTE_HOST_DEVICE double frequency_weight(int64_t k, int64_t half) { return (k == 0 || k == half) ? 1.0 : 2.0; }

// ---------------------------------------------------------------- t / F tail
// D(a, b) = lgamma(a + b) - lgamma(a), a > 0, b > 0 (b in {1/2, 1, 3/2, 2} for f_tail): for a >= 10
// (a - 1/2) log1p(b / a) + b log1p((a + b) - 1) - b + phi(a + b) - phi(a), phi(z) = (1 / z) sum_k stirling[k] / z^(2k)
// (Horner in 1 / z^2 from the last term); below 10 D(a, b) = D(a + n, b) - sum_{i < n} log1p(b / (a + i)),
// n = ceil(10 - a), the sum in order of i.
GTE_HOST_DEVICE double stirling_phi(double v) {
    const Constants& k = constants();
    const double y = 1.0 / (v * v);
    double s = k.stirling[7];
    for (int i = 6; i >= 0; --i) s = k.stirling[i] + y * s;
    return s / v;
}

GTE_HOST_DEVICE double log_beta_difference(double a, double b) {
    const double n = a < kStirlingFrom ? ceil(kStirlingFrom - a) : 0.0;
    double shift = 0.0;
    for (int i = 0; double(i) < n; ++i) shift = shift + fixed_math::log1p(b / (a + double(i)));
    const double z = a + n;
    const double d = (z - 0.5) * fixed_math::log1p(b / z) + b * fixed_math::log1p((z + b) - 1.0) - b +
                     (stirling_phi(z + b) - stirling_phi(z));
    return d - shift;
}

// ---------------------------------------------------------------- regularized incomplete beta
// For 0 < x < 1 (Abramowitz and Stegun 1964, 26.5.8; DLMF 8.17.22 and 8.17.23)
//   I_x(a, b) = x^a (1 - x)^b / (a B(a, b) S),   S = 1 + c_1 / (1 + c_2 / (1 + c_3 / (1 + ...))),
//   c_n = e_n x / ((a + n - 1)(a + n)),   e_n = k (b - k) for n = 2k,   e_n = -(a + k)(a + b + k) for n = 2k + 1.
// S converges fast for x < (a + 1) / (a + b + 2) (DLMF 8.17(v)); above, the symmetry I_x(a, b) = 1 - I_(1-x)(b, a)
// (DLMF 8.17.4) takes the fraction of the other side.
// S is evaluated forward by the modified Lentz method (W. J. Lentz, Appl. Opt. 15, 668, 1976; I. J. Thompson and
// A. R. Barnett, J. Comput. Phys. 64, 490, 1986). With the convergents S_n = A_n / B_n of the three-term recurrences
// A_n = A_(n-1) + c_n A_(n-2), B_n = B_(n-1) + c_n B_(n-2) (A_0 = B_0 = 1, A_(-1) = 1, B_(-1) = 0), the ratios
// numerator_ratio_n = A_n / A_(n-1) = 1 + c_n / numerator_ratio_(n-1) (numerator_ratio_0 = 1) and
// denominator_ratio_n = B_(n-1) / B_n = 1 / (1 + c_n denominator_ratio_(n-1)) (denominator_ratio_0 = 0) give
// S_n = S_(n-1) step_n, step_n = numerator_ratio_n denominator_ratio_n, from S_0 = 1. A ratio whose value or
// denominator is exactly zero takes kFractionFloor instead (Thompson and Barnett). The evaluation stops at the first n
// with |step_n - 1| < kFractionTolerance, the spacing of the float64 values at 1 (or with a NaN step), or at
// n = kFractionMaxTerms, a bound on the work only: the tails of F(m, df), m = 1 .. 4, df = 1 .. 1e8 take at most 114
// terms (1,395,360 points of Q from 1e-12 to 1e300).
constexpr double kFractionTolerance = 0x1p-52;
constexpr double kFractionFloor = 0x1p-1000;
constexpr int kFractionMaxTerms = 1 << 18;

// c_n of the fraction S of I_x(a, b), n >= 1.
GTE_HOST_DEVICE double incomplete_beta_coefficient(double a, double b, double x, int n) {
    const double k = double(n / 2);
    const double e = (n % 2 == 0) ? k * (b - k) : -((a + k) * ((a + b) + k));
    return (e * x) / ((a + double(n - 1)) * (a + double(n)));
}

// S of I_x(a, b) by the modified Lentz method; terms (null, or a counter) receives the number of terms taken.
GTE_HOST_DEVICE double incomplete_beta_fraction(double a, double b, double x, int* terms) {
    double value = 1.0, numerator_ratio = 1.0, denominator_ratio = 0.0;
    int n = 0;
    while (n < kFractionMaxTerms) {
        ++n;
        const double c = incomplete_beta_coefficient(a, b, x, n);
        numerator_ratio = 1.0 + c / numerator_ratio;
        if (numerator_ratio == 0.0) numerator_ratio = kFractionFloor;
        double inverse_ratio = 1.0 + c * denominator_ratio;
        if (inverse_ratio == 0.0) inverse_ratio = kFractionFloor;
        denominator_ratio = 1.0 / inverse_ratio;
        const double step = numerator_ratio * denominator_ratio;
        value = value * step;
        const double change = step - 1.0;
        if (!(change >= kFractionTolerance) && !(change <= -kFractionTolerance)) break;   // also stops on a NaN
    }
    if (terms) *terms = n;
    return value;
}

// ---------------------------------------------------------------- t / F tail
// Upper tail of F(m, df) at Q / m (the two-sided t tail at sqrt(Q) for m = 1): p = I_x(a, b), a = df / 2, b = m / 2,
// x = df / (df + Q). The common factor x^a (1 - x)^b / B(a, b) is exp(a log x + b log(1 - x) - log B(a, b)) with
// log x = -log1p(Q / df), log(1 - x) = -log1p(df / Q) and log B(a, b) = lgamma(m / 2) - D(a, b); then
// p = factor / (a S(a, b, x)) for x < (a + 1) / (a + b + 2), else p = 1 - factor / (b S(b, a, 1 - x)) with
// 1 - x = Q / (df + Q). p is clamped to [kSmallestPValue, 1]; 1 for Q <= 0 (or NaN). Degrees of freedom that are NaN,
// infinite or at most 0 give NaN, and so does a tail that the arithmetic cannot evaluate (a NaN from an overflow at
// df near the float64 limit): never the smallest p-value. iterations (null, or a counter) receives the number of
// terms of the fraction (0 when none is evaluated).
GTE_HOST_DEVICE double f_tail(double Q, double df, int m, int* iterations = nullptr) {
    if (iterations) *iterations = 0;
    if (!(df > 0.0 && df <= std::numeric_limits<double>::max())) return std::numeric_limits<double>::quiet_NaN();
    if (!(Q > 0.0)) return 1.0;
    const double a = 0.5 * df, b = 0.5 * double(m);
    const double log_x = -fixed_math::log1p(Q / df);
    const double log_one_minus_x = -fixed_math::log1p(df / Q);
    const double log_beta = constants().lgamma_half[m] - log_beta_difference(a, b);
    const double factor = fixed_math::exp((a * log_x + b * log_one_minus_x) - log_beta);
    const double x = df / (df + Q);
    double p;
    if (x < (a + 1.0) / (a + b + 2.0)) {
        p = factor / (a * incomplete_beta_fraction(a, b, x, iterations));
    } else {
        p = 1.0 - factor / (b * incomplete_beta_fraction(b, a, Q / (df + Q), iterations));
    }
    if (p != p) return p;
    if (!(p >= kSmallestPValue)) p = kSmallestPValue;
    if (p > 1.0) p = 1.0;
    return p;
}

// ---------------------------------------------------------------- F tail of real degrees of freedom
// log(2 pi) / 2 (mpmath at 200 bits, rounded).
constexpr double kHalfLogTwoPi = 0x1.d67f1c864beb5p-1;

// lgamma(v) for v >= 1/2: with w = v + n, n = ceil(kStirlingFrom - v) for v below kStirlingFrom (else 0),
// lgamma(w) = (w - 1/2) log w - w + log(2 pi) / 2 + phi(w) (stirling_phi), log w = log1p(w - 1), minus the sum over
// i < n, in order of i, of log(v + i) = log1p((v + i) - 1). Each difference with 1 is exact: v + i and w are at least
// 1/2.
GTE_HOST_DEVICE double log_gamma(double v) {
    const double n = v < kStirlingFrom ? ceil(kStirlingFrom - v) : 0.0;
    double shift = 0.0;
    for (int i = 0; double(i) < n; ++i) shift = shift + fixed_math::log1p((v + double(i)) - 1.0);
    const double w = v + n;
    return ((((w - 0.5) * fixed_math::log1p(w - 1.0)) - w) + (kHalfLogTwoPi + stirling_phi(w))) - shift;
}

// Upper tail of F(d, d S) at f for real d >= 1 and S >= 1 (the F law of the Gaussian surrogate test: a scaled chi-square
// variable of d degrees of freedom over the mean of S independent draws of the same law): p = I_x(a, b), a = d S / 2,
// b = d / 2, x = S / (S + f). The common factor x^a (1 - x)^b / B(a, b) is exp(a log x + b log(1 - x) - log B(a, b))
// with log x = -log1p(f / S), log(1 - x) = -log1p(S / f) and log B(a, b) = log_gamma(b) - D(a, b); then, with the
// fraction of incomplete_beta_fraction on the side where it converges, p = factor / (a S(a, b, x)) for
// x < (a + 1) / (a + b + 2), else p = 1 - factor / (b S(b, a, 1 - x)) with 1 - x = f / (S + f). p is 1 for f <= 0 (or
// NaN), 0 when x is 0, and otherwise clamped to [0, 1]. d or S NaN, infinite or at most 0 give NaN, and a NaN of the
// arithmetic stays NaN: never a significant value.
GTE_HOST_DEVICE double f_ratio_tail(double f, double d, double S) {
    const double largest = std::numeric_limits<double>::max();
    if (!(d > 0.0 && d <= largest && S > 0.0 && S <= largest)) return std::numeric_limits<double>::quiet_NaN();
    if (!(f > 0.0)) return 1.0;
    const double x = S / (S + f);
    if (!(x > 0.0)) return 0.0;
    const double a = 0.5 * d * S, b = 0.5 * d;
    const double log_x = -fixed_math::log1p(f / S);
    const double log_one_minus_x = -fixed_math::log1p(S / f);
    const double log_beta = log_gamma(b) - log_beta_difference(a, b);
    const double factor = fixed_math::exp((a * log_x + b * log_one_minus_x) - log_beta);
    double p;
    if (x < (a + 1.0) / (a + b + 2.0)) {
        p = factor / (a * incomplete_beta_fraction(a, b, x, nullptr));
    } else {
        p = 1.0 - factor / (b * incomplete_beta_fraction(b, a, f / (S + f), nullptr));
    }
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

// ---------------------------------------------------------------- several source lags
// The largest eigenvalue of S^-1 G (m x m, symmetric; S with unit diagonal): S = C C' (cholesky_drop, a pivot at or
// below the floor drops its dimension), M = C^-1 G C^-T, then kJacobiSweeps cyclic sweeps (p < q in order; a zero
// off-diagonal element is skipped); the largest diagonal element of M.
GTE_HOST_DEVICE double largest_eigenvalue(const double* S_in, const double* G, int m) {
    double C[kMaxSourceLags * kMaxSourceLags], W[kMaxSourceLags * kMaxSourceLags], M[kMaxSourceLags * kMaxSourceLags];
    double col[kMaxSourceLags], out[kMaxSourceLags];
    int keep[kMaxSourceLags];
    for (int i = 0; i < m * m; ++i) C[i] = S_in[i];
    cholesky_drop(C, m, keep);
    for (int b = 0; b < m; ++b) {                            // W = C^-1 G, column by column
        for (int a = 0; a < m; ++a) col[a] = G[a * m + b];
        forward_solve(C, keep, m, col, out);
        for (int a = 0; a < m; ++a) W[a * m + b] = out[a];
    }
    for (int a = 0; a < m; ++a) {                            // M = (C^-1 W')' = W C^-T, row by row
        for (int b = 0; b < m; ++b) col[b] = W[a * m + b];
        forward_solve(C, keep, m, col, out);
        for (int b = 0; b < m; ++b) M[a * m + b] = out[b];
    }
    for (int a = 0; a < m; ++a)                              // symmetric up to rounding: the upper triangle
        for (int b = 0; b < a; ++b) M[a * m + b] = M[b * m + a];
    for (int sweep = 0; sweep < kJacobiSweeps; ++sweep)
        for (int p = 0; p < m - 1; ++p)
            for (int q = p + 1; q < m; ++q) {
                const double apq = M[p * m + q];
                if (apq == 0.0) continue;
                const double th = (M[q * m + q] - M[p * m + p]) / (2.0 * apq);
                const double t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0));
                const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < m; ++k) {                // M J
                    const double mp = M[k * m + p], mq = M[k * m + q];
                    M[k * m + p] = c * mp - s * mq;
                    M[k * m + q] = s * mp + c * mq;
                }
                for (int k = 0; k < m; ++k) {                // J' (M J)
                    const double mp = M[p * m + k], mq = M[q * m + k];
                    M[p * m + k] = c * mp - s * mq;
                    M[q * m + k] = s * mp + c * mq;
                }
            }
    double largest = M[0];
    for (int a = 1; a < m; ++a)
        if (M[a * m + a] > largest) largest = M[a * m + a];
    return largest;
}

// ---------------------------------------------------------------- the p-value of a pair
// The sums of a pair (each a FixedSum over the frequencies, divided as below):
//   F0 = sum w A_e A_s / L, V = sum w (A_e A_e)(A_s A_s) / (N L) (pooled periodograms),
//   segment_f = the largest F_g(0), segment_nu = the smallest nu_g of the segments (several segments; -inf and +inf
//   when no segment has more than one sample),
//   G[d] = sum w (A_e A_s) c_k(D_d) / L for the distinct lag differences D_d, S[d] the same with A_e = 1.
// lag_difference[a * m + b] is the index d of |l_a - l_b| (a != b). code: the output of the moments, 1 for a pair
// whose residual has no variation (p = 1), -m (m >= 1, the lags that are not degenerate) otherwise; r: the partial
// correlation (R for several lags). q: history + 2 conditions.
struct PairSums {
    double F0;
    double V;
    double segment_f;
    double segment_nu;
    double G[kMaxDifferences];
};

// details (null, or kDetails values): f, nu, df, F(0) (after the segment rule), V; NaN for a pair with the code 1.
constexpr int kDetails = 5;

GTE_HOST_DEVICE double pair_p_value(const PairSums& sums, bool several, int n_lags, const int* lag_difference,
                                    const double* S_differences, double r, double code, double n_samples, double q,
                                    int64_t tau, int* iterations = nullptr, double* details = nullptr) {
    if (iterations) *iterations = 0;
    if (details)
        for (int i = 0; i < kDetails; ++i) details[i] = std::numeric_limits<double>::quiet_NaN();
    if (!(code < 0.0)) return 1.0;
    double F0 = sums.F0, nu;
    if (several) {
        if (sums.segment_f > F0) F0 = sums.segment_f;
        nu = sums.segment_nu;
    } else {
        nu = sums.V > 0.0 ? ((2.0 * F0) * F0) / sums.V : infinity();
    }
    double f;
    if (n_lags == 1) {
        f = F0 > 1.0 ? F0 : 1.0;
    } else {
        double S[kMaxSourceLags * kMaxSourceLags], G[kMaxSourceLags * kMaxSourceLags];
        for (int a = 0; a < n_lags; ++a)
            for (int b = 0; b < n_lags; ++b) {
                const int d = lag_difference[a * n_lags + b];
                S[a * n_lags + b] = a == b ? 1.0 : S_differences[d];
                G[a * n_lags + b] = a == b ? F0 : sums.G[d];
            }
        const double largest = largest_eigenvalue(S, G, n_lags);
        f = largest > 1.0 ? largest : 1.0;
    }
    if (tau >= 2) nu = nu / double(tau);
    const int m = int(-code);
    const double n_eff = n_samples / f;
    double df_r = ((n_eff - q) - double(m)) - 1.0;
    if (!(df_r > 1.0)) df_r = 1.0;
    double df = df_r < nu ? df_r : nu;
    if (!(df > 1.0)) df = 1.0;
    if (details) {
        details[0] = f;
        details[1] = nu;
        details[2] = df;
        details[3] = F0;
        details[4] = sums.V;
    }
    double r2 = r * r;
    if (r2 > 1.0) r2 = 1.0;
    if (!(r2 > 0.0)) return 1.0;
    const double Q = r2 < 1.0 ? df_r * (r2 / (1.0 - r2)) : 1e300;
    return f_tail(Q, df, m, iterations);
}

}  // namespace bartlett
}  // namespace gaussian_te
