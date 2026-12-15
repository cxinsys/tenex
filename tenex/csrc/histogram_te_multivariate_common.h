// Multivariate histogram transfer entropy (mHTE): arithmetic shared by the CPU and CUDA paths.
//
// For a target g and a candidate source TF i, D is the conditioning design [y_g(t), TFs other than i, PCs, 1] (the
// TF of the target itself left out). The score is the histogram conditional mutual information
//   I(x_i(t); F_g | yhat, xhat)   (bits)
// with F_g the future of the target (its change y_g(t + tau) - y_g(t), or its level y_g(t + tau)), xhat the linear
// prediction of x_i from D and yhat the linear prediction of the future level y_g(t + tau) from D, less y_g(t) in the
// change form (the regression is on the level: in exact arithmetic this is the prediction of the change, and on the
// rounded standardized values, where the change is not z(t + tau) - z(t), the scores follow this definition). x_i and F_g are binned at the quantile cuts
// of the pairwise histogram TE, yhat and xhat at quantile cuts of each pair. With one moment matrix of the full design
// [y_g(t), all TFs, PCs, 1] for each target (the design part factored once for the call, y_g(t) its border),
// Frisch-Waugh-Lovell gives every source from one inverse:
//   e_x = D a_i (the residual of x_i on the other columns; a_i = column i of the inverse over its diagonal),
//   r = F_level - D beta (the residual of the full fit), e_y = r + beta_i e_x (the residual of F without x_i),
//   xhat = x_i - e_x = -sum_{c != 1 + i} a_ic d_c,
//   yhat = F_level - e_y = sum_{c != 1 + i} (beta_c - beta_i a_ic) d_c (less y_g(t) in the change form).
// The summaries are the doubles nearest to the exact values of the last two sums over the conditioning row alone (the
// coefficient of the column of the source is 0), so that rows with the same conditioning row have the same summaries
// and a quantile cut never separates them (exact_summaries).
// The functions here are compiled for the host and the device with the same IEEE operations in the same order (a fused
// multiply-add only where fma() is written; no contraction elsewhere: the host code of both extensions is compiled
// with -ffp-contract=off, the device code with --fmad=false), so the factorization, the coefficients of the summaries,
// the quantile rule and the information of the counts give the same bits on both.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "gaussian_te_common.h"
#include "gaussian_te_fixed_math.h"
#include "histogram_te_canonical.h"

#if defined(__CUDACC__)
#define HTE_HD __host__ __device__ __forceinline__
#else
#define HTE_HD inline
#endif

namespace histogram_te {

// Flags of a (target, source) pair whose score is 0: the TF of the target itself, a TF column that the factorization
// drops (no variation left given the columns before it) and a TF in a linear dependence with a dropped column (no
// unique residual).
constexpr unsigned char kScored = 0, kSelf = 1, kDropped = 2, kUnidentifiable = 3;

// The quantile levels l / nb (l = 1 .. nb - 1) of m values with linear interpolation, as NumPy's quantile (method
// "linear"): the virtual index v = (m - 1) l / nb, the order statistics lo = floor(v) and hi = lo + 1 (both the last
// one when v reaches it) and the weight gamma = v - lo.
HTE_HD void quantile_position(int64_t m, int level, int nb, int64_t& lo, int64_t& hi, double& gamma) {
    const double q = double(level) / double(nb);
    const double v = double(m - 1) * q;
    if (v >= double(m - 1)) {
        lo = hi = m - 1;
        gamma = 0.0;
        return;
    }
    const double f = floor(v);
    lo = int64_t(f);
    hi = lo + 1;
    gamma = v - f;
}

// The interpolation of NumPy (_lerp): a + (b - a) gamma, and b - (b - a) (1 - gamma) for gamma >= 0.5.
HTE_HD double quantile_value(double a, double b, double gamma) {
    const double d = b - a;
    return gamma >= 0.5 ? b - d * (1.0 - gamma) : a + d * gamma;
}

// The bin of a value at its nb - 1 ascending cuts: the number of cuts below the value (value > cut).
HTE_HD int bin_of(double value, const double* cuts, int nb) {
    int b = 0;
    for (int j = 0; j < nb - 1; ++j) b += value > cuts[j] ? 1 : 0;
    return b;
}

// An unsigned key with the order of the doubles (finite values; -0 before +0, which compare equal as values).
HTE_HD uint64_t order_key(double v) {
    uint64_t b;
    memcpy(&b, &v, sizeof b);
    return (b >> 63) ? ~b : (b | 0x8000000000000000ULL);
}

HTE_HD double key_value(uint64_t key) {
    const uint64_t b = (key >> 63) ? (key & 0x7fffffffffffffffULL) : ~key;
    double v;
    memcpy(&v, &b, sizeof v);
    return v;
}

// ---------------------------------------------------------------- the design factored once for the call
// The Gram matrix C'C of the design C = [TFs, PCs, 1] is the same for every target: it is factored once for the call
// (Cholesky with the drop rule), and each target appends y_g(t) as the last row of the factor (a border: one forward
// solve, O(q^2) work and O(q) memory). A target that is itself a TF with a kept column first removes that column from
// a copy of the factor (a rank-one update of the rows after it, O(q^2), stable). Columns of a target in the arrays: 0
// the current target, 1 .. k the TFs, then the PCs and the constant (q design columns after the target, p = q + 1).

// Workspace of the design factor (doubles): the Cholesky factor L (q x q, lower) and the original diagonal (q).
HTE_HD int64_t design_doubles(int q) { return int64_t(q) * q + q; }
// Workspace of one target (doubles): the border row l = L^-1 C'y (q), a vector of q, and the border pivot r.
HTE_HD int64_t target_doubles(int q) { return 2 * int64_t(q) + 1; }

// The design factor from the Gram matrix (q x q, sums over the n rows; scale = 1 / n): the Cholesky factorization with
// the drop rule of gaussian_te::cholesky_drop (a pivot at or below the floor relative to the original diagonal drops
// its column; a dropped column is 0), right-looking, each element the same subtractions in the same order (the CUDA
// kernel shares the elements of each step among its threads). keep_c (q) the kept design columns. skip >= 0: the
// design without that column (its row and column 0, so it is dropped): the conditioning set of a target whose own TF
// it is.
HTE_HD double design_element(const double* gram, int q, double scale, int skip, int a, int b) {
    return a == skip || b == skip ? 0.0 : gram[int64_t(a) * q + b] * scale;
}
HTE_HD void design_factor(const double* gram, int q, double scale, double* work, int* keep_c, int skip = -1) {
    double* lower = work;
    double* original = work + int64_t(q) * q;
    for (int a = 0; a < q; ++a) {
        for (int b = 0; b <= a; ++b) lower[int64_t(a) * q + b] = design_element(gram, q, scale, skip, a, b);
        original[a] = lower[int64_t(a) * q + a];
    }
    for (int j = 0; j < q; ++j) {
        const double d = lower[int64_t(j) * q + j];
        const int kept = d > gaussian_te::kVarianceFloor * original[j] ? 1 : 0;
        keep_c[j] = kept;
        const double pivot = kept ? sqrt(d) : 0.0;
        lower[int64_t(j) * q + j] = pivot;
        for (int i = j + 1; i < q; ++i) {
            double& x = lower[int64_t(i) * q + j];
            x = kept ? x / pivot : 0.0;
        }
        for (int i = j + 1; i < q; ++i)
            for (int c = j + 1; c <= i; ++c)
                lower[int64_t(i) * q + c] -= lower[int64_t(i) * q + j] * lower[int64_t(c) * q + j];
    }
}
// x = (L L')^-1 b over the kept columns (forward, then back substitution; 0 at dropped columns); w: scratch of q
HTE_HD void design_solve(const double* lower, const int* keep, int q, const double* b, double* w, double* x) {
    gaussian_te::forward_solve(lower, keep, q, b, w);
    for (int i = q - 1; i >= 0; --i) {
        if (!keep[i]) {
            x[i] = 0.0;
            continue;
        }
        double value = w[i];
        for (int j = i + 1; j < q; ++j) value -= lower[int64_t(j) * q + i] * x[j];
        x[i] = value / lower[int64_t(i) * q + i];
    }
}
// An estimate of the error of the float coefficients v of a relation for the flags, in the scale of the original
// columns: (q + 1) eps kappa M with kappa = max over the kept columns of original_a / pivot_a^2 and M = max |v_a|
// sqrt(original_a) (the largest coefficient in that scale); original is the diagonal of the factor (lower + q^2).
// kappa is a lower bound of the condition number of the kept Gram matrix scaled to unit diagonal (each 1 / pivot_a^2
// is at most 1 / lambda_min), so this is an estimate, not a rigorous bound (the factor q + 1 is its slack; the floor
// keeps kappa below 1e12). A TF coefficient v_i counts as nonzero above the larger of this estimate / sqrt(original_i)
// and sqrt of the floor (1e-6): near the floor the error of the float coefficients reaches about 1e-4 of M, so the
// absolute 1e-6 alone turns that error into flags. Exact relations take their exact coefficients instead
// (histogram_te::zero::ZeroTest::design_exact, target_exact).
HTE_HD double relation_error(const double* lower, const int* keep, int q, const double* v) {
    const double* original = lower + int64_t(q) * q;
    double kappa = 1.0, largest = 0.0;
    for (int a = 0; a < q; ++a) {
        if (!keep[a]) continue;
        const double pivot = lower[int64_t(a) * q + a];
        const double ratio = original[a] / (pivot * pivot);
        if (ratio > kappa) kappa = ratio;
        const double size = fabs(v[a]) * sqrt(original[a]);
        if (size > largest) largest = size;
    }
    return double(q + 1) * 2.220446049250313e-16 * kappa * largest;
}
HTE_HD bool relation_nonzero(double value, double error, double original) {
    const double bound = error / sqrt(original), floor_bound = sqrt(gaussian_te::kVarianceFloor);
    return fabs(value) > (bound > floor_bound ? bound : floor_bound);
}
// The flags of the TFs for a factor of the design: kDropped for a dropped column, kUnidentifiable for a TF with a
// nonzero coefficient in the relation of a dropped column of nonzero mean square to the kept columns, else kScored. A
// relation that the zero test showed exact (exact, q + k entries: exact[dep] = 1, and exact[q + i] = 1 for each TF i
// with a nonzero exact coefficient in such a relation; histogram_te::zero::ZeroTest::design_exact) takes its exact
// coefficients; every other relation its float coefficients above the error estimate (relation_error). scratch: 3 q.
// skip: the
// column left out of that factor (design_factor), whose own relations do not count.
HTE_HD void design_flags(const double* gram, const double* work, const int* keep_c, int q, int k, double scale,
                         unsigned char* tf_flags, double* scratch, int skip = -1,
                         const unsigned char* exact = nullptr) {
    const double* lower = work;
    const double* original = work + int64_t(q) * q;
    for (int i = 0; i < k; ++i) tf_flags[i] = keep_c[i] ? kScored : kDropped;
    double* right = scratch;
    double* w = scratch + q;
    double* v = scratch + 2 * int64_t(q);
    for (int dep = 0; dep < q; ++dep) {
        if (keep_c[dep] || original[dep] <= gaussian_te::kVarianceFloor) continue;
        if (exact && exact[dep]) continue;
        for (int a = 0; a < q; ++a) right[a] = design_element(gram, q, scale, skip, a, dep);
        design_solve(lower, keep_c, q, right, w, v);
        const double error = relation_error(lower, keep_c, q, v);
        for (int i = 0; i < k; ++i)
            if (tf_flags[i] == kScored && relation_nonzero(v[i], error, original[i])) tf_flags[i] = kUnidentifiable;
    }
    if (exact)
        for (int i = 0; i < k; ++i)
            if (tf_flags[i] == kScored && exact[q + i]) tf_flags[i] = kUnidentifiable;
}

// Whether a target that is TF j takes its own factor of the design without its column (design_factor with skip = j,
// and design_flags of that factor): only with a half-life, and only when TF j takes part in a relation of the design
// (a nonzero coefficient in the relation of a dropped column: flag kUnidentifiable; or a dropped column of nonzero
// mean square itself). Without a half-life y_g(t) is the own column, so the conditioning set spans the same space as the
// design with it and the flags of the design hold; a TF in no relation frees no column when it leaves. Otherwise a kept
// own column is removed from the factor (own_column) and a dropped one leaves the design factor as it is.
HTE_HD bool own_factor_needed(bool half_life, unsigned char flag, int kept, double original) {
    return half_life && (flag == kUnidentifiable || (!kept && original > gaussian_te::kVarianceFloor));
}
// The factor without the target's own TF column j (kept) when it needs no factor of its own (own_factor_needed):
// out = L (with the original diagonal after it, design_doubles) with row and column j set to 0, and the rows after j
// updated by the rank-one update of the column of j, as Givens rotations (for each later kept column kk in order:
// r = sqrt(a^2 + b^2) of its pivot a and the carried value b, c = a / r, s = b / r, then every row below it: L' =
// c L + s x, x' = c x - s L). x: scratch of q. The CUDA kernel runs the rows of each column on its threads.
HTE_HD void own_column_start(const double* lower, int q, int j, double* out, double* x) {
    for (int64_t e = 0; e < design_doubles(q); ++e) out[e] = lower[e];
    for (int i = 0; i < q; ++i) {
        x[i] = i > j ? lower[int64_t(i) * q + j] : 0.0;
        out[int64_t(i) * q + j] = 0.0;
        out[int64_t(j) * q + i] = 0.0;
    }
}
// the pivot step of column kk (rotation r, c, s into rot[0 .. 2]); false for a dropped column
HTE_HD bool own_column_pivot(double* out, const double* x, const int* keep_c, int q, int kk, double* rot) {
    if (!keep_c[kk]) return false;
    const double a = out[int64_t(kk) * q + kk], b = x[kk];
    const double r = sqrt(a * a + b * b);
    rot[0] = r;
    rot[1] = a / r;
    rot[2] = b / r;
    out[int64_t(kk) * q + kk] = r;
    return true;
}
HTE_HD void own_column_row(double* out, double* x, int q, int kk, int i, const double* rot) {
    const double c = rot[1], s = rot[2];
    const double l = out[int64_t(i) * q + kk], xi = x[i];
    out[int64_t(i) * q + kk] = c * l + s * xi;
    x[i] = c * xi - s * l;
}
HTE_HD void own_column(const double* lower, const int* keep_c, int q, int j, double* out, double* x) {
    own_column_start(lower, q, j, out, x);
    double rot[3];
    for (int kk = j + 1; kk < q; ++kk) {
        if (!own_column_pivot(out, x, keep_c, q, kk, rot)) continue;
        for (int i = kk + 1; i < q; ++i) own_column_row(out, x, q, kk, i, rot);
    }
}

// One target from its factor (the design factor, or own_column's for a TF target with a kept column): own (q:
// products of the design columns with the current target), future (q: with the future level) and moments (current x
// current, current x future) are sums over the rows; keep_t (q) the kept design columns of the target. The border:
// l = L^-1 C'y, r^2 = y'y - l'l, kept when above the floor relative to y'y. beta (p) the fit of the future level on
// [y_g(t), C] (0 for dropped columns) by forward and back substitution through the bordered factor; keep (p).
HTE_HD void target_solve(const double* lower, const int* keep_t, const double* own, const double* future,
                         const double* moments, int q, double scale, double* work_t, double* beta, int* keep) {
    double* l = work_t;
    double* z = work_t + q;
    const double yy = moments[0] * scale, yf = moments[1] * scale;
    for (int i = 0; i < q; ++i) {
        if (!keep_t[i]) {
            l[i] = 0.0;
            z[i] = 0.0;
            continue;
        }
        double vl = own[i] * scale, vz = future[i] * scale;
        for (int c = 0; c < i; ++c) {
            vl -= lower[int64_t(i) * q + c] * l[c];
            vz -= lower[int64_t(i) * q + c] * z[c];
        }
        l[i] = vl / lower[int64_t(i) * q + i];
        z[i] = vz / lower[int64_t(i) * q + i];
    }
    double s = yy, zy = yf;
    for (int c = 0; c < q; ++c) {
        s -= l[c] * l[c];
        zy -= l[c] * z[c];
    }
    const int kept0 = s > gaussian_te::kVarianceFloor * yy ? 1 : 0;
    const double r = kept0 ? sqrt(s) : 0.0;
    work_t[2 * int64_t(q)] = r;
    const double beta0 = kept0 ? (zy / r) / r : 0.0;
    keep[0] = kept0;
    beta[0] = beta0;
    for (int i = q - 1; i >= 0; --i) {
        keep[1 + i] = keep_t[i];
        if (!keep_t[i]) {
            beta[1 + i] = 0.0;
            continue;
        }
        double value = z[i] - l[i] * beta0;
        for (int c = i + 1; c < q; ++c) value -= lower[int64_t(c) * q + i] * beta[1 + c];
        beta[1 + i] = value / lower[int64_t(i) * q + i];
    }
}
// The flags of a target from those of the design (kSelf for its own TF). When the design determines y_g(t) (its
// border dropped although y_g(t) varies), y_g(t) = sum_c theta_c d_c over the kept columns (L' theta = l, in place of
// the second vector of work_t), and every TF with theta_i above the error estimate (relation_error) predicts its own x_i
// exactly from y_g(t) and the other columns of its pair: kUnidentifiable, as the drop rule with y_g(t) first gives it
// (the conditioning set of the other pairs spans the same space with or without y_g(t)). The host then replaces these
// flags by the exact ones when the zero test shows the relation exact (histogram_te::zero::ZeroTest::target_exact).
HTE_HD void target_flags(const double* lower, const int* keep_t, const unsigned char* tf_flags, int self, int k,
                         int q, const double* moments, double* work_t, const int* keep, unsigned char* flags) {
    for (int i = 0; i < k; ++i) flags[i] = i == self ? kSelf : tf_flags[i];
    if (keep[0] || !(moments[0] > 0.0)) return;
    const double* l = work_t;
    double* theta = work_t + q;
    for (int i = q - 1; i >= 0; --i) {
        if (!keep_t[i]) {
            theta[i] = 0.0;
            continue;
        }
        double value = l[i];
        for (int c = i + 1; c < q; ++c) value -= lower[int64_t(c) * q + i] * theta[c];
        theta[i] = value / lower[int64_t(i) * q + i];
    }
    const double error = relation_error(lower, keep_t, q, theta);
    const double* original = lower + int64_t(q) * q;
    for (int i = 0; i < k; ++i)
        if (flags[i] == kScored && relation_nonzero(theta[i], error, original[i])) flags[i] = kUnidentifiable;
}
// a_i = H e_at / H_at,at (H the inverse of the bordered moment matrix, at = 1 + i a scored source): column[c stride],
// c < p, 1 at the source, 0 at dropped columns. The forward solve of e_at through the bordered factor (rows from at,
// then the border row), its squared norm H_at,at, then the back solve in place.
HTE_HD void target_column(const double* lower, const int* keep, int q, int at, const double* work_t, double* column,
                          int64_t stride) {
    const double* l = work_t;
    const double r = work_t[2 * int64_t(q)];
    const int a = at - 1;
    double diagonal = 0.0;
    for (int i = 0; i < q; ++i) {
        double& wi = column[int64_t(1 + i) * stride];
        if (i < a || !keep[1 + i]) {
            wi = 0.0;
            continue;
        }
        double value = i == a ? 1.0 : 0.0;
        for (int c = a; c < i; ++c) value -= lower[int64_t(i) * q + c] * column[int64_t(1 + c) * stride];
        wi = value / lower[int64_t(i) * q + i];
        diagonal += wi * wi;
    }
    double wy = 0.0;
    if (keep[0]) {
        double value = 0.0;
        for (int c = 0; c < q; ++c) value -= l[c] * column[int64_t(1 + c) * stride];
        wy = value / r;
        diagonal += wy * wy;
    }
    const double vy = keep[0] ? wy / r : 0.0;
    for (int i = q - 1; i >= 0; --i) {
        double& vi = column[int64_t(1 + i) * stride];
        if (!keep[1 + i]) {
            vi = 0.0;
            continue;
        }
        double value = vi - l[i] * vy;
        for (int c = i + 1; c < q; ++c) value -= lower[int64_t(c) * q + i] * column[int64_t(1 + c) * stride];
        vi = value / lower[int64_t(i) * q + i];
    }
    column[0] = vy;
    for (int c = 0; c < q + 1; ++c)
        column[int64_t(c) * stride] = c == at ? 1.0 : column[int64_t(c) * stride] / diagonal;
}

// The coefficients of the summaries of a source (at = 1 + i) from a_i (in u, as target_column left it): u_c = -a_ic, 0
// at the column of the source and for a pair that is not scored (u then needs no a_i). v holds the coefficients of
// yhat that the zero test fixes (an exact zero or short dyadic value, with the -1 of c = 0 in the change form) and NaN
// for the others, whose terms are beta_c + b u_c (exact_summaries). beta and change are kept in the signature.
HTE_HD void summary_column(double* u, int64_t u_stride, double* v, int64_t v_stride, const double* beta, int p,
                           int at, bool scored, bool change) {
    (void)beta;
    (void)change;
    for (int c = 0; c < p; ++c) {
        u[int64_t(c) * u_stride] = scored && c != at ? -u[int64_t(c) * u_stride] : 0.0;
        v[int64_t(c) * v_stride] = NAN;            // not decided: the summaries take beta_c + b u_c (exact_summaries)
    }
}

// ---------------------------------------------------------------- the summaries, exact
// For target g and source i (at = 1 + i) with beta (the fit of the future level on the full design, b = beta_at), the
// coefficients u = -a_i of xhat (summary_column, 0 at at) and the coefficients v of yhat where the zero test decided
// them (histogram_te::zero: exact zeros and exact short dyadic values; NaN elsewhere):
//   xhat = sum_{c != at} u_c d_c,
//   yhat = sum_{c != at, v_c decided} v_c d_c + sum_{c != at, v_c not decided} (beta_c + b u_c) d_c
//          (less d_0 in the change form when v_0 is not decided; a decided v_0 holds it)
// over the design row d. Both are the doubles nearest to the exact sums of the exact products of the doubles (ties to
// even): functions of the conditioning row alone, independent of the order of the terms, the device and the method.
// The count passes form them by a float64 filter with a rigorous error bound (approximate_summaries,
// summary_bounds) and take the exact sums (exact_summaries) only for the rows whose bins the bound cannot decide; the
// cuts are the exact order statistics of the exact summaries of the sample.

// The bound of a design column (|d_c| < 2^e_c, the exponents of the regression products): the current target and
// the TFs (standardized within cells: |z| <= sqrt(steps - 1)), the PCs and the constant.
HTE_HD double column_bound(int c, int k, int n_pc, int e_z, int e_pc) {
    const int e = c <= k ? e_z : c <= k + n_pc ? e_pc : 1;
    return ldexp(1.0, e);
}

// The error bounds of the filter of one pair: |xhat_f - xhat| <= eps[0] and |yhat_f - yhat| <= eps[1] for the values
// of approximate_summaries (inf when a bound is not finite: every row then takes the exact sums). A chain of n
// fused multiply-adds is within gamma sum |terms| of the exact sum, gamma <= (n + 4) 2^-52 here (n < 2^20), and
// sum |terms| <= sum |coefficient| bound (column_bound); 2^-1000 covers every underflow. A decided v_c differs from
// the term beta_c + b u_c (- 1) of the filter by at most |v_c - f_c| + 2^-52 (|f| + |f_c|) + 2^-1074, f = fma(b, u_c,
// beta_c) and f_c = f (- 1), times its column bound. u and v (NaN where not decided): p entries of stride `stride`.
HTE_HD void summary_bounds(const double* u, const double* v, int64_t stride, const double* beta, int p, int at, int k,
                           int n_pc, int e_z, int e_pc, bool change, double* eps) {
    const double b_signed = beta[at];
    double m_u = 0.0, m_t = 0.0, m_d = 0.0;
    for (int c = 0; c < p; ++c) {
        const double bound = column_bound(c, k, n_pc, e_z, e_pc);
        m_t += fabs(beta[c]) * bound;
        if (c == at) continue;
        const double uc = u[int64_t(c) * stride];
        m_u += fabs(uc) * bound;
        const double vc = v[int64_t(c) * stride];
        if (vc == vc) {                                       // a decided coefficient (not NaN)
            const double f = fma(b_signed, uc, beta[c]);
            const double fc = change && c == 0 ? f - 1.0 : f;
            m_d += (fabs(vc - fc) + ldexp(1.0, -52) * (fabs(f) + fabs(fc)) + ldexp(1.0, -1074)) *
                   bound;
        }
    }
    const double margin = 1.0 + ldexp(1.0, -30);              // the rounding of these sums (p < 2^20 terms)
    m_u *= margin;
    m_t *= margin;
    m_d *= margin;
    const double b = fabs(b_signed);
    const double g = double(p + 4) * ldexp(1.0, -52);
    const double tiny = ldexp(1.0, -1000);
    const double x_bound = column_bound(at, k, n_pc, e_z, e_pc), own_bound = column_bound(0, k, n_pc, e_z, e_pc);
    eps[0] = (g * m_u + tiny) * margin;
    // the chains of T and of U, then the four roundings of yhat_f (each within 2^-53 of a value below the sum s), and
    // the decided coefficients
    const double s = m_t + b * (x_bound + m_u) + own_bound;
    eps[1] = (g * (m_t + b * m_u) + ldexp(1.0, -50) * s + m_d + tiny) * margin;
    for (int j = 0; j < 2; ++j)
        if (!(eps[j] < HUGE_VAL)) eps[j] = HUGE_VAL;
}

// Whether the coefficients of a pair are finite (u at its columns, beta). A pair with a coefficient that is not finite
// has no summaries: it counts as unidentifiable (score 0) on both paths (the factor's floor keeps every coefficient
// finite for counts; a test hook reaches this).
HTE_HD bool coefficients_finite(const double* u, int64_t stride, const double* beta, int p) {
    for (int c = 0; c < p; ++c)
        if (!(fabs(u[int64_t(c) * stride]) < HUGE_VAL) || !(fabs(beta[c]) < HUGE_VAL)) return false;
    return true;
}

// The filter values: xhat_f = U_f and yhat_f = (T_f - b (x - U_f)) [- d_0] with the chains U_f = sum_{c != at} u_c d_c
// and T_f = sum_c beta_c d_c (one fused multiply-add for each column, in their order, zero coefficient at at).
HTE_HD void approximate_summaries(double u_chain, double t_chain, double b, double x, double own, bool change,
                                  double& xhat, double& yhat) {
    xhat = u_chain;
    double y = t_chain - b * (x - u_chain);
    if (change) y = y - own;
    yhat = y;
}

// The bin of the exact value of a summary from its filter value v (|v - exact| <= eps), when the bound decides it
// for every cut: the double nearest to the exact value lies above a cut c when v - eps reaches the next double above c,
// and at or below it when v + eps is at most c (both sides widened by the rounding of v -+ eps). False otherwise.
HTE_HD bool certain_bin(double v, double eps, const double* cuts, int nb, int& bin) {
    if (!(eps < HUGE_VAL) || !(fabs(v) < HUGE_VAL)) return false;
    const double wide = eps + ldexp(1.0, -52) * (fabs(v) + eps) + ldexp(1.0, -1074);
    const double low = v - wide, high = v + wide;
    int b = 0;
    for (int j = 0; j < nb - 1; ++j) {
        if (low >= nextafter(cuts[j], HUGE_VAL)) ++b;
        else if (!(high <= cuts[j])) return false;
    }
    bin = b;
    return true;
}

// An order key of a double with -0 read as +0: for values that are not NaN the order of the keys is the numeric order,
// and equal values have equal keys.
HTE_HD uint64_t sort_key(double v) {
    uint64_t b;
    memcpy(&b, &v, sizeof b);
    if (b == 0x8000000000000000ull) b = 0;
    return (b >> 63) ? ~b : (b | 0x8000000000000000ull);
}

// The bin of a value from the keys of its nb - 1 ascending cuts (value > cut as keys).
HTE_HD int key_bin(uint64_t key, const uint64_t* cut_keys, int nb) {
    int b = 0;
    for (int j = 0; j < nb - 1; ++j) b += key > cut_keys[j] ? 1 : 0;
    return b;
}

// The thresholds of the filter at a cut for filter values within eps of their exact values: the double nearest to the
// exact value lies above the cut when key(v) >= high (v >= next double above the cut + eps), and at or below it when
// key(v) <= low (v <= cut - eps); both rounded outward. Without a finite bound no finite v passes either.
HTE_HD void filter_thresholds(double cut, double eps, uint64_t& high, uint64_t& low) {
    if (!(eps < HUGE_VAL)) {
        high = ~0ull;
        low = 0ull;
        return;
    }
    high = sort_key(nextafter(nextafter(cut, HUGE_VAL) + eps, HUGE_VAL));
    low = sort_key(nextafter(cut - eps, -HUGE_VAL));
}

// The bin of the exact value from the filter thresholds (high[j], low[j] of each cut), when they decide it.
HTE_HD bool certain_key_bin(uint64_t key, const uint64_t* high, const uint64_t* low, int nb, int& bin) {
    int b = 0;
    for (int j = 0; j < nb - 1; ++j) {
        if (key >= high[j]) ++b;
        else if (key > low[j]) return false;
    }
    bin = b;
    return true;
}

// The window of the exact order statistics of rank lo .. hi of m values from the same order statistics v_lo, v_hi of
// their filter values (each within eps of its exact value, so every order statistic is within eps too): a value
// whose filter value lies below `below` is exactly below both, one above `above` exactly above both, and the exact
// statistics are those of rank lo - (number below) and hi - (number below) among the exact values of the rest.
HTE_HD void order_window(double v_lo, double v_hi, double eps, double& below, double& above) {
    below = nextafter(v_lo - 2.0 * eps, -HUGE_VAL);
    above = nextafter(v_hi + 2.0 * eps, HUGE_VAL);
}

// ---------------------------------------------------------------- exact sums of products of doubles
// A sum of products of two or three finite doubles and of doubles, held exactly: the positive and the negative terms
// as fixed-point magnitudes of 64-bit limbs whose bit 0 weighs 2^kExactBase (kExactLimbs limbs cover every such sum:
// every product is a multiple of 2^-3222 below 2^3072, and a sum of fewer than 2^20 terms stays below the top limb),
// with the range [lo, hi] of the limbs in use. ExactRing<W> keeps W of those limbs, limb j in slot j mod W: with
// W = kExactLimbs (ExactAcc) every sum; with a smaller W (a power of 2) the sums whose limbs in use span at most W
// limbs, and it marks the others as wide (their value is then not held). exact_round gives the double nearest to the
// sum (ties to even; +0 for an exact 0), the same double from every ring that holds the sum.
constexpr int kExactLimbs = 104;
constexpr int kExactBase = -3328;
template <int W>
struct ExactRing {
    static_assert(W == kExactLimbs || (W > 0 && W < kExactLimbs && (W & (W - 1)) == 0),
                  "a ring holds every limb or a power of 2 of them");
    uint64_t pos[W];
    uint64_t neg[W];
    int lo, hi;                                // limbs in use [lo, hi]; none when hi < lo
    bool wide;                                 // the limbs in use would span more than W limbs
};
using ExactAcc = ExactRing<kExactLimbs>;
template <int W>
HTE_HD int exact_slot(int j) {
    return W == kExactLimbs ? j : (j & (W - 1));
}
template <int W>
HTE_HD void exact_clear(ExactRing<W>& s) {
    s.lo = kExactLimbs;
    s.hi = -1;
    s.wide = false;
}
// limbs [l0, l1] in use (the new ones zeroed)
template <int W>
HTE_HD void exact_touch(ExactRing<W>& s, int l0, int l1) {
    if (l1 > kExactLimbs - 1) l1 = kExactLimbs - 1;
    if (s.hi < s.lo) {
        for (int j = l0; j <= l1; ++j) s.pos[exact_slot<W>(j)] = s.neg[exact_slot<W>(j)] = 0;
        s.lo = l0;
        s.hi = l1;
        return;
    }
    const int lo = l0 < s.lo ? l0 : s.lo, hi = l1 > s.hi ? l1 : s.hi;
    if (hi - lo >= W) {
        s.wide = true;
        return;
    }
    for (int j = l0; j < s.lo; ++j) s.pos[exact_slot<W>(j)] = s.neg[exact_slot<W>(j)] = 0;
    for (int j = s.hi + 1; j <= l1; ++j) s.pos[exact_slot<W>(j)] = s.neg[exact_slot<W>(j)] = 0;
    s.lo = lo;
    s.hi = hi;
}
// x = (-1)^negative m 2^e for a finite double (m < 2^53; m = 0 for 0)
HTE_HD void exact_split(double x, uint64_t& m, int& e, bool& negative) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    negative = (bits >> 63) != 0;
    const int biased = int((bits >> 52) & 0x7ff);
    m = bits & ((1ull << 52) - 1);
    if (biased) {
        m |= 1ull << 52;
        e = biased - 1075;
    } else {
        e = -1074;
    }
}
// the integer t[0] + t[1] 2^64 + t[2] 2^128 times 2^e added to the positive or the negative terms
template <int W>
HTE_HD void exact_add(ExactRing<W>& s, uint64_t t0, uint64_t t1, uint64_t t2, int e, bool negative) {
    if ((t0 | t1 | t2) == 0 || s.wide) return;
    const int position = e - kExactBase;
    const int limb = position >> 6, sh = position & 63;
    uint64_t v[4];
    v[0] = t0 << sh;
    v[1] = sh ? (t1 << sh) | (t0 >> (64 - sh)) : t1;
    v[2] = sh ? (t2 << sh) | (t1 >> (64 - sh)) : t2;
    v[3] = sh ? t2 >> (64 - sh) : 0;
    exact_touch(s, limb, limb + 4);
    if (s.wide) return;
    uint64_t* w = negative ? s.neg : s.pos;
    uint64_t carry = 0;
    for (int j = 0; j < 4 && limb + j < kExactLimbs; ++j) {
        uint64_t& word = w[exact_slot<W>(limb + j)];
        const uint64_t before = word;
        const uint64_t sum = before + v[j];
        const uint64_t c1 = sum < before ? 1ull : 0ull;
        const uint64_t total = sum + carry;
        carry = c1 | (total < sum ? 1ull : 0ull);
        word = total;
    }
    for (int j = limb + 4; carry && j < kExactLimbs; ++j) {
        if (j > s.hi) {
            exact_touch(s, s.lo, j);
            if (s.wide) return;
        }
        uint64_t& word = w[exact_slot<W>(j)];
        word += 1;
        carry = word == 0 ? 1ull : 0ull;
    }
}
// x (negated when negate)
template <int W>
HTE_HD void exact_add_double(ExactRing<W>& s, double x, bool negate) {
    uint64_t m;
    int e;
    bool negative;
    exact_split(x, m, e, negative);
    exact_add(s, m, 0, 0, e, negative != negate);
}
// x y (negated when negate)
template <int W>
HTE_HD void exact_add_product(ExactRing<W>& s, double x, double y, bool negate) {
    uint64_t mx, my, hi, lo;
    int ex, ey;
    bool nx, ny;
    exact_split(x, mx, ex, nx);
    exact_split(y, my, ey, ny);
    canonical::mul64(mx, my, hi, lo);
    exact_add(s, lo, hi, 0, ex + ey, (nx != ny) != negate);
}
// b times the sum held in src (negated when negate), added to dst: each limb of src times the mantissa of b
template <int W>
HTE_HD void exact_add_scaled(ExactRing<W>& dst, const ExactRing<W>& src, double b, bool negate) {
    if (src.wide) dst.wide = true;
    if (dst.wide) return;
    uint64_t mb;
    int eb;
    bool nb;
    exact_split(b, mb, eb, nb);
    if (mb == 0 || src.hi < src.lo) return;
    for (int part = 0; part < 2; ++part) {
        const uint64_t* w = part == 0 ? src.pos : src.neg;
        const bool negative = ((part == 1) != nb) != negate;
        for (int j = src.lo; j <= src.hi; ++j) {
            const uint64_t word = w[exact_slot<W>(j)];
            if (word == 0) continue;
            uint64_t hi, lo;
            canonical::mul64(word, mb, hi, lo);
            // limb j weighs 2^(64 j + kExactBase): the product weighs 2^(64 j + kExactBase + eb)
            exact_add(dst, lo, hi, 0, 64 * j + kExactBase + eb, negative);
        }
    }
}
// the double nearest to the sum (ties to even), +0 for 0; the limbs of s are used as scratch (0 for a wide ring)
template <int W>
HTE_HD double exact_round(ExactRing<W>& s) {
    if (s.hi < s.lo || s.wide) return 0.0;
    int sign = 0;
    for (int j = s.hi; j >= s.lo; --j)
        if (s.pos[exact_slot<W>(j)] != s.neg[exact_slot<W>(j)]) {
            sign = s.pos[exact_slot<W>(j)] > s.neg[exact_slot<W>(j)] ? 1 : -1;
            break;
        }
    if (sign == 0) return 0.0;
    uint64_t* big = sign > 0 ? s.pos : s.neg;
    const uint64_t* small = sign > 0 ? s.neg : s.pos;
    uint64_t borrow = 0;
    for (int j = s.lo; j <= s.hi; ++j) {
        const uint64_t x = big[exact_slot<W>(j)], y = small[exact_slot<W>(j)];
        const uint64_t d = x - y - borrow;
        borrow = (x < y || (x == y && borrow)) ? 1ull : 0ull;
        big[exact_slot<W>(j)] = d;
    }
    int top_limb = s.hi;
    while (big[exact_slot<W>(top_limb)] == 0) --top_limb;
    int lead = 63;
    while (!((big[exact_slot<W>(top_limb)] >> lead) & 1ull)) --lead;
    const int top = 64 * top_limb + lead;                       // bit index of the leading bit
    int ulp = top + kExactBase - 52;                            // the last place of the double
    if (ulp < -1074) ulp = -1074;
    const int cut = ulp - kExactBase;                           // bit index of the last place (>= 2254)
    auto bit = [&](int i) -> uint64_t {
        const int l = i >> 6;
        return (l < s.lo || l > s.hi) ? 0ull : (big[exact_slot<W>(l)] >> (i & 63)) & 1ull;
    };
    uint64_t q = 0;
    for (int i = top; i >= cut; --i) q = (q << 1) | bit(i);
    const uint64_t guard = bit(cut - 1);
    bool sticky = false;
    const int guard_limb = (cut - 1) >> 6;
    for (int l = s.lo; l <= guard_limb && !sticky; ++l) {
        uint64_t w = big[exact_slot<W>(l)];
        if (l == guard_limb) {
            const int keep = (cut - 1) & 63;                    // bits below the guard bit in this limb
            w = keep ? (w & ((1ull << keep) - 1)) : 0ull;
        }
        sticky = w != 0;
    }
    if (guard && (sticky || (q & 1ull))) ++q;
    const double v = ldexp(double(q), ulp);
    return sign > 0 ? v : -v;
}

// The exact summaries of one row d and one pair (scratch accumulators u_sum and y_sum): see the top of this section.
// The row: d_0 = own (the current target) and d_c = design_row[c - 1]. u and v (NaN where not decided): p entries of
// stride `stride`. need: 1 for xhat, 2 for yhat, 3 for both (the selection of a cut needs one of them). False when a
// sum is wide for the rings (never for ExactAcc): the summaries are then not set.
template <int W>
HTE_HD bool exact_summaries(double own, const double* design_row, const double* u, const double* v, int64_t stride,
                            const double* beta, int p, int at, bool change, int need, ExactRing<W>& u_sum,
                            ExactRing<W>& y_sum, double& xhat, double& yhat) {
    exact_clear(u_sum);
    if (need & 2) {
        // yhat: the decided terms and beta_c d_c, then b times the sum of u_c d_c of the other columns (exact_round
        // consumes its accumulator, so the sum of u is completed and rounded last)
        exact_clear(y_sum);
        bool own_decided = false;
        for (int c = 0; c < p; ++c) {
            if (c == at) continue;
            const double dc = c == 0 ? own : design_row[c - 1];
            const double vc = v[int64_t(c) * stride];
            if (vc == vc) {
                exact_add_product(y_sum, vc, dc, false);
                if (c == 0) own_decided = true;
            } else {
                exact_add_product(y_sum, beta[c], dc, false);
                exact_add_product(u_sum, u[int64_t(c) * stride], dc, false);
            }
        }
        exact_add_scaled(y_sum, u_sum, beta[at], false);         // + b U
        if (change && !own_decided) exact_add_double(y_sum, own, true);
        if (y_sum.wide) return false;
        yhat = exact_round(y_sum);
        if (need & 1)                                            // xhat: the terms of the decided columns too
            for (int c = 0; c < p; ++c) {
                if (c == at) continue;
                const double vc = v[int64_t(c) * stride];
                if (vc == vc) exact_add_product(u_sum, u[int64_t(c) * stride], c == 0 ? own : design_row[c - 1], false);
            }
    } else {
        for (int c = 0; c < p; ++c)
            if (c != at) exact_add_product(u_sum, u[int64_t(c) * stride], c == 0 ? own : design_row[c - 1], false);
    }
    if (u_sum.wide) return false;
    if (need & 1) xhat = exact_round(u_sum);
    return true;
}

// n log n of a count in nats (0 for 0): log n = log1p(n - 1), exact arguments below 2^53.
HTE_HD double count_log_count(uint64_t n) {
    return n == 0 ? 0.0 : double(n) * gaussian_te::fixed_math::log1p(double(n - 1));
}

// The conditional mutual information in bits of a table of counts laid out as (condition, future, source) with
// n_conditions conditions and nb bins of the future and of the source: (sum n log n of the cells + sum of the
// conditions - sum of (condition, future) - sum of (condition, source)) / (n ln 2), at least 0, with n the total.
// Each sum in the order of the table.
HTE_HD double conditional_information(const unsigned long long* t, int n_conditions, int nb) {
    double cells = 0.0, conditions = 0.0, futures = 0.0, sources = 0.0;
    uint64_t total = 0;
    for (int c = 0; c < n_conditions; ++c) {
        const unsigned long long* base = t + int64_t(c) * nb * nb;
        uint64_t condition = 0;
        for (int y = 0; y < nb; ++y) {
            uint64_t row = 0;
            for (int x = 0; x < nb; ++x) {
                cells += count_log_count(base[y * nb + x]);
                row += base[y * nb + x];
            }
            futures += count_log_count(row);
            condition += row;
        }
        for (int x = 0; x < nb; ++x) {
            uint64_t column = 0;
            for (int y = 0; y < nb; ++y) column += base[y * nb + x];
            sources += count_log_count(column);
        }
        conditions += count_log_count(condition);
        total += condition;
    }
    if (total == 0) return 0.0;
    const double value = ((cells + conditions) - (futures + sources)) / (double(total) * 0.69314718055994530942);
    return value > 0.0 ? value : 0.0;
}

// ---------------------------------------------------------------- exact integer sums of products, rounded once
// A signed 192-bit integer (two's complement, w[0] the low limb) that holds an exact sum of products of 63-bit integers
// (the rounded values of the int8 digit products), and its correctly rounded double (nearest, ties to even) times
// 2^exponent. The CUDA path forms the integer from the exact order sums of the digit products, the CPU path from 128-bit
// products of the same integers: the same integer, so the same double.
struct Wide {
    uint64_t w[3] = {0, 0, 0};
};

// value 2^shift (0 <= shift <= 120) added to x
HTE_HD void wide_add_shifted(Wide& x, int64_t value, int shift) {
    const uint64_t sign = value < 0 ? ~0ull : 0ull;
    uint64_t part[3] = {uint64_t(value), sign, sign};
    // shift left the 192-bit two's complement value
    const int words = shift / 64, bits = shift % 64;
    uint64_t shifted[3] = {0, 0, 0};
    for (int i = 2; i >= 0; --i) {
        const int from = i - words;
        if (from < 0) continue;
        uint64_t v = part[from] << bits;
        if (bits && from > 0) v |= part[from - 1] >> (64 - bits);
        shifted[i] = v;
    }
    uint64_t carry = 0;
    for (int i = 0; i < 3; ++i) {
        const uint64_t a = x.w[i], b = shifted[i];
        const uint64_t s = a + b;
        const uint64_t c1 = s < a ? 1ull : 0ull;
        const uint64_t t = s + carry;
        const uint64_t c2 = t < s ? 1ull : 0ull;
        x.w[i] = t;
        carry = c1 | c2;
    }
}

// The exponent e of the 63-bit integers of a column (m = rint(x 2^(63 - e)), |m| < 2^63): 2^e above the bound of its
// values (as multivariate_scale_exponent of mGTE: frexp of the bound enlarged by 2^-20).
inline int scale_exponent(double bound) {
    int e = 0;
    std::frexp(bound * (1.0 + std::ldexp(1.0, -20)), &e);
    return e;
}

// the nearest double to x 2^exponent (ties to even)
HTE_HD double wide_to_double(const Wide& x, int exponent) {
    const bool negative = (x.w[2] >> 63) != 0;
    uint64_t m[3] = {x.w[0], x.w[1], x.w[2]};
    if (negative) {   // magnitude: two's complement negation
        uint64_t carry = 1;
        for (int i = 0; i < 3; ++i) {
            const uint64_t v = ~m[i] + carry;
            carry = (carry && v == 0) ? 1ull : 0ull;
            m[i] = v;
        }
    }
    int top = -1;   // index of the highest set bit (0 .. 191)
    for (int i = 2; i >= 0 && top < 0; --i)
        if (m[i])
            for (int b = 63; b >= 0; --b)
                if ((m[i] >> b) & 1ull) {
                    top = 64 * i + b;
                    break;
                }
    if (top < 0) return 0.0;
    auto bit = [&](int i) -> uint64_t { return i < 0 ? 0ull : (m[i / 64] >> (i % 64)) & 1ull; };
    uint64_t mant = 0;
    const int low = top - 52;     // lowest bit kept
    for (int i = top; i >= low; --i) mant = (mant << 1) | bit(i);
    if (low > 0) {
        const uint64_t guard = bit(low - 1);
        bool sticky = false;
        for (int i = low - 2; i >= 0 && !sticky; --i) sticky = bit(i) != 0;
        if (guard && (sticky || (mant & 1ull))) ++mant;
    }
    const double value = ldexp(double(mant), (low > 0 ? low : 0) + exponent - (low < 0 ? -low : 0));
    return negative ? -value : value;
}

}  // namespace histogram_te
