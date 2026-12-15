// Upper normal tail Q(x; s) = P(X > x), X ~ N(0, s^2), with the results of the Monocle 3
// reference.
//
// Algorithm: W. J. Cody, "Rational Chebyshev approximations for the error function",
// Math. Comp. 23 (1969) 631-637, in the evaluation scheme of his routine ANORM (ACM TOMS
// Algorithm 715, 1993). The coefficients are the published decimal constants of these
// references, reproduced as data. The range boundaries are the values for which the results
// equal those of the reference.
#include <cmath>
#include <cstdint>
#include <cstring>

#include "partition_stats.h"

namespace tnx_traj::ppt {
namespace {

// Central range (index 0 holds A1/B1).
constexpr double k_a[5] = {2.2352520354606839287E00, 1.6102823106855587881E02,
                           1.0676894854603709582E03, 1.8154981253343561249E04,
                           6.5682337918207449113E-2};
constexpr double k_b[4] = {4.7202581904688241870E01, 9.7609855173777669322E02,
                           1.0260932208618978205E04, 4.5507789335026729956E04};
// Intermediate range.
constexpr double k_c[9] = {3.9894151208813466764E-1, 8.8831497943883759412E00,
                           9.3506656132177855979E01, 5.9727027639480026226E02,
                           2.4945375852903726711E03, 6.8481904505362823326E03,
                           1.1602651437647350124E04, 9.8427148383839780218E03,
                           1.0765576773720192317E-8};
constexpr double k_d[8] = {2.2266688044328115691E01, 2.3538790178262499861E02,
                           1.5193775994075548050E03, 6.4855582982667607550E03,
                           1.8615571640885098091E04, 3.4900952721145977266E04,
                           3.8912003286093271411E04, 1.9685429676859990727E04};
// Tail range.
constexpr double k_p[6] = {2.1589853405795699E-1, 1.274011611602473639E-1,
                           2.2235277870649807E-2, 1.421619193227893466E-3,
                           2.9112874951168792E-5, 2.307344176494017303E-2};
constexpr double k_q[5] = {1.28426009614491121E00, 4.68238212480865118E-1,
                           6.59881378689285515E-2, 3.78239633202758244E-3,
                           7.29751555083966205E-5};
constexpr double k_inv_sqrt_2pi = 3.9894228040143267794E-1;
constexpr double k_sixteen = 16.0;
constexpr double k_half = 0.5;

// Range thresholds; with these the results equal those of the reference.
constexpr double k_central_limit = 0.67448975;
constexpr double k_poly_cut = 0x1p-53;
constexpr double k_tail_lower = -8.2924;
constexpr double k_tail_upper = 37.5193;

// exp(-u*u/2) * exp(-w/2) * r with u = trunc(16 v)/16, w = (v - u)(v + u).
double gaussian_factor_times(double v, double r) {
    const double u = std::trunc(v * k_sixteen) / k_sixteen;
    const double w = (v - u) * (v + u);
    const double first = std::exp(((-u) * u) * k_half);
    const double second = std::exp((-w) * k_half);
    return (first * second) * r;
}

// The two NaN results that the reference returns, as measured: its canonical NaN and its
// missing value.
constexpr uint64_t k_canonical_nan_bits = 0x7ff8000000000000ULL;
constexpr uint64_t k_missing_value_bits = 0x7ff00000000007a2ULL;

double from_bits(uint64_t bits) {
    double v;
    std::memcpy(&v, &bits, sizeof v);
    return v;
}

// A NaN that the reference treats as its missing value, as measured: low 32 bits 0x7a2, for
// any sign, quiet bit and high payload bits.
bool is_missing_value(double v) {
    if (!std::isnan(v)) return false;
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return (bits & 0xffffffffULL) == 0x7a2ULL;
}

}  // namespace

double normal_upper_tail(double x, double s) {
    // A NaN input gives the missing value if x or s is one, else the canonical NaN, whatever
    // the sign and payload of the input NaN and also for s < 0, as the reference returns them.
    if (std::isnan(x) || std::isnan(s)) {
        return from_bits(is_missing_value(x) || is_missing_value(s) ? k_missing_value_bits
                                                                    : k_canonical_nan_bits);
    }
    // s < 0: the reference returns its canonical NaN with a warning; the same NaN is returned
    // here, without a warning.
    if (s < 0.0) return from_bits(k_canonical_nan_bits);
    const double z = x / s;
    // z = +-inf (also s = 0 with x != 0) and z = NaN (x = +-inf with s = +inf, x = 0 with
    // s = 0): the limits 1 for x < 0 and 0 otherwise, as the reference returns them.
    if (!std::isfinite(z)) return x < 0.0 ? 1.0 : 0.0;
    const double y = std::fabs(z);

    if (y <= k_central_limit) {
        const double t = (y > k_poly_cut) ? z * z : 0.0;
        double num = k_a[4] * t;
        double den = t;
        for (int i = 0; i < 3; ++i) {
            num = (num + k_a[i]) * t;
            den = (den + k_b[i]) * t;
        }
        const double r = (z * (num + k_a[3])) / (den + k_b[3]);
        return k_half - r;
    }

    // Intermediate limit: the correctly rounded binary64 sqrt(32).
    const double root32 = std::sqrt(32.0);
    double far;
    if (y <= root32) {
        double num = k_c[8] * y;
        double den = y;
        for (int i = 0; i < 7; ++i) {
            num = (num + k_c[i]) * y;
            den = (den + k_d[i]) * y;
        }
        const double r = (num + k_c[7]) / (den + k_d[7]);
        far = gaussian_factor_times(y, r);
    } else {
        if (!(z > k_tail_lower)) return 1.0;
        if (!(z < k_tail_upper)) return 0.0;
        const double t = 1.0 / (z * z);
        double num = k_p[5] * t;
        double den = t;
        for (int i = 0; i < 4; ++i) {
            num = (num + k_p[i]) * t;
            den = (den + k_q[i]) * t;
        }
        double r = (t * (num + k_p[4])) / (den + k_q[4]);
        r = (k_inv_sqrt_2pi - r) / y;
        far = gaussian_factor_times(z, r);
    }
    return z > 0.0 ? far : 1.0 - far;
}

}  // namespace tnx_traj::ppt
