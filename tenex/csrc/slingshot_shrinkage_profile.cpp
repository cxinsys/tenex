// Shrinkage profile of the Slingshot curve stage, computed (host): the default profile of
// the curve stage (see slingshot_shrinkage_profile.h).
//
// Procedure (one data point at 0, bandwidth 1, exact arithmetic):
//   1. binning grid G_j = -7 + 14 j / 511 (j = 0..511); the point 0 lies midway between
//      G_255 and G_256, which receive mass 1/2 each;
//   2. binned estimate F_j = (K(G_j - G_255) + K(G_j - G_256)) / 2;
//   3. output grid X_k = -3 + 6 k / 511 (k = 0..511); Y_k = linear interpolation of
//      (G_j, F_j) at X_k, rounded once to binary64;
//   4. s_k = (S - C_k) / S with S the extended-precision sum of Y and C_k the
//      extended-precision cumulative sum (binary80 accumulation from +0 in index order,
//      each result converted once to binary64), then a binary64 difference and quotient.
// The unit grid is u_k = (x_k + 3) / 6 with the binary64 output grid
// x_k = -3 + (k * (6 / 511)) (each operation rounded; this gives the grid of the recorded
// grid of the curve stage in all 512 entries).
//
// Kernel: the cosine kernel with unit standard deviation,
//   K(t) = (1 + cos(pi t / c)) / (2 c) for |t| < c, 0 otherwise, c = 1 / sqrt(1/3 - 2/pi^2)
// (the bandwidth is the standard deviation of the kernel). With
// s = sqrt(pi^2 / 3 - 2) = pi / c and 1 + cos(theta) = 2 cos^2(theta / 2),
//   K(t) = (s / pi) cos^2(s t / 2), and |t| < c exactly when |s t / 2| < pi / 2.
// At the grid differences t = 14 i / 511 the argument is s * 7 i / 511.
//
// Steps 1 to 3 are evaluated in double-double arithmetic (about 106 significant bits,
// error-free transformations of Knuth and Dekker, Taylor series of cos and sin on
// [0, pi/4]); every Y_k agrees with a 60-digit evaluation, so the rounding of step 3 is the
// correct rounding of the exact value. Step 4 uses the binary80 format: long double where it
// is the x87 format, the integer binary80 arithmetic of reference_float80.h elsewhere (the
// same results).
//
// Build: -ffp-contract=off, no fast-math (the error-free transformations require one
// rounding per operation).
#include "slingshot_shrinkage_profile.h"

#include <cmath>
#include <cstdint>

#include "reference_float80.h"

namespace tnx_pt {
namespace {

// ---------------------------------------------------------------- double-double numbers

struct Wide {
    double hi;
    double lo;
};

Wide exact_sum(double a, double b) {   // Knuth: a + b = s + e exactly
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    return {s, e};
}

Wide ordered_sum(double a, double b) {   // |a| >= |b| (or a == 0): a + b = s + e exactly
    const double s = a + b;
    const double e = b - (s - a);
    return {s, e};
}

Wide halves(double a) {   // Dekker: a = h + l with 26-bit halves
    const double t = 134217729.0 * a;   // 2^27 + 1
    const double h = t - (t - a);
    return {h, a - h};
}

Wide exact_product(double a, double b) {   // Dekker: a * b = p + e exactly
    const double p = a * b;
    const Wide x = halves(a);
    const Wide y = halves(b);
    const double e = (((x.hi * y.hi - p) + x.hi * y.lo) + x.lo * y.hi) + x.lo * y.lo;
    return {p, e};
}

Wide plus(Wide a, Wide b) {
    Wide s = exact_sum(a.hi, b.hi);
    const Wide t = exact_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = ordered_sum(s.hi, s.lo);
    s.lo += t.lo;
    return ordered_sum(s.hi, s.lo);
}

Wide negate(Wide a) { return {-a.hi, -a.lo}; }
Wide minus(Wide a, Wide b) { return plus(a, negate(b)); }

Wide times(Wide a, Wide b) {
    Wide p = exact_product(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return ordered_sum(p.hi, p.lo);
}

Wide times(Wide a, double b) { return times(a, Wide{b, 0.0}); }

Wide divide(Wide a, Wide b) {
    const double q1 = a.hi / b.hi;
    Wide r = minus(a, times(b, q1));
    const double q2 = r.hi / b.hi;
    r = minus(r, times(b, q2));
    const double q3 = r.hi / b.hi;
    return plus(ordered_sum(q1, q2), Wide{q3, 0.0});
}

Wide divide(Wide a, double b) { return divide(a, Wide{b, 0.0}); }

Wide square_root(Wide a) {   // one Newton correction of the correctly rounded binary64 root
    const double x = std::sqrt(a.hi);
    const Wide r = minus(a, exact_product(x, x));
    return ordered_sum(x, r.hi / (2.0 * x));
}

Wide from_int(int64_t n) { return {static_cast<double>(n), 0.0}; }   // |n| < 2^53

const Wide k_pi = {0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};

// cos(z) for 0 <= z <= pi/4: sum of (-1)^k z^(2k) / (2k)!, Horner form, 20 terms.
Wide cos_reduced(Wide z) {
    const Wide z2 = times(z, z);
    Wide acc = {1.0, 0.0};
    for (int k = 20; k >= 1; --k) {
        const Wide term = divide(times(z2, acc), static_cast<double>((2 * k - 1) * (2 * k)));
        acc = minus(Wide{1.0, 0.0}, term);
    }
    return acc;
}

// sin(z) for 0 <= z <= pi/4: z * sum of (-1)^k z^(2k) / (2k+1)!, Horner form, 20 terms.
Wide sin_reduced(Wide z) {
    const Wide z2 = times(z, z);
    Wide acc = {1.0, 0.0};
    for (int k = 20; k >= 1; --k) {
        const Wide term = divide(times(z2, acc), static_cast<double>((2 * k) * (2 * k + 1)));
        acc = minus(Wide{1.0, 0.0}, term);
    }
    return times(z, acc);
}

// ---------------------------------------------------------------- the profile

constexpr int64_t k_points = k_shrinkage_profile_points;   // 512 grid points
constexpr int64_t k_cells = k_points - 1;                  // 511 grid steps

struct Kernel {
    Wide s;              // sqrt(pi^2 / 3 - 2)
    Wide s_over_pi;      // kernel scale s / pi
    Wide half_pi;
    Wide quarter_pi;
};

Kernel make_kernel() {
    Kernel k;
    k.s = square_root(minus(divide(times(k_pi, k_pi), 3.0), Wide{2.0, 0.0}));
    k.s_over_pi = divide(k.s, k_pi);
    k.half_pi = times(k_pi, 0.5);
    k.quarter_pi = times(k_pi, 0.25);
    return k;
}

// K(14 i / 511) for an integer i.
Wide kernel_at_step(const Kernel& k, int64_t i) {
    const int64_t m = i < 0 ? -i : i;
    const Wide z = divide(times(k.s, from_int(7 * m)), static_cast<double>(k_cells));   // |s t / 2|
    if (!(z.hi < k.half_pi.hi || (z.hi == k.half_pi.hi && z.lo < k.half_pi.lo))) return {0.0, 0.0};
    const Wide c = (z.hi <= k.quarter_pi.hi) ? cos_reduced(z) : sin_reduced(minus(k.half_pi, z));
    return times(k.s_over_pi, times(c, c));
}

// F_j of step 2.
Wide binned_estimate(const Kernel& k, int64_t j) {
    return times(plus(kernel_at_step(k, j - 255), kernel_at_step(k, j - 256)), 0.5);
}

}  // namespace

namespace shrinkage_profile_detail {

void density(double* y) {
    const Kernel kernel = make_kernel();
    for (int64_t k = 0; k < k_points; ++k) {
        // 511 (X_k - G_0) = 6 k + 2044 = 14 j + r with 0 <= r < 14, so
        // Y_k = ((14 - r) F_j + r F_{j+1}) / 14 exactly.
        const int64_t m = 6 * k + 2044;
        const int64_t j = m / 14;
        const int64_t r = m % 14;
        Wide value = times(binned_estimate(kernel, j), static_cast<double>(14 - r));
        if (r != 0) value = plus(value, times(binned_estimate(kernel, j + 1), static_cast<double>(r)));
        value = divide(value, 14.0);
        y[k] = value.hi;   // normalized double-double: hi is the nearest binary64 value
    }
}

void survival_from_density(const double* y, double* survival) {
    using tnx_cpu::ReferenceFloat;
    ReferenceFloat total = 0.0;
    for (int64_t k = 0; k < k_points; ++k) total += static_cast<ReferenceFloat>(y[k]);
    const double sum = static_cast<double>(total);
    ReferenceFloat running = 0.0;
    for (int64_t k = 0; k < k_points; ++k) {
        running += static_cast<ReferenceFloat>(y[k]);
        const double cumulative = static_cast<double>(running);
        survival[k] = (sum - cumulative) / sum;
    }
}

void unit_grid(double* u) {
    const double step = 6.0 / static_cast<double>(k_cells);
    for (int64_t k = 0; k < k_points; ++k) {
        const double x = -3.0 + static_cast<double>(k) * step;
        u[k] = (x + 3.0) / 6.0;
    }
}

}  // namespace shrinkage_profile_detail

void shrinkage_profile_table(double* survival, double* unit_grid) {
    double y[k_points];
    shrinkage_profile_detail::density(y);
    shrinkage_profile_detail::survival_from_density(y, survival);
    shrinkage_profile_detail::unit_grid(unit_grid);
}

}  // namespace tnx_pt
