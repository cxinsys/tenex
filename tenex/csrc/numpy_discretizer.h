#pragma once

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define TENEX_NUMPY_HOST_DEVICE __host__ __device__
#else
#define TENEX_NUMPY_HOST_DEVICE
#endif

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <string>

// FastTENET/MATE-compatible float32 reductions.
//
// FastTENET aligns cells with NumPy column-wise advanced indexing.  The
// resulting expression matrix is F-contiguous, so reduction along axis 1 sees
// a strided row.  NumPy evaluates that reduction element by element rather
// than with the pairwise tree used for a C-contiguous row.  One CUDA thread per
// gene reproduces both float32 passes in the same left-to-right order.
namespace tenex_numpy {

// When the float32 statistics of a row can be trusted. The sequential float32 sum of n values errs by at most
// gamma(n - 1) sum |x| (gamma(k) = k u / (1 - k u), u = 2^-24), so the float32 mean errs from the exact mean by at
// most delta = gamma(n + 1) |mean| / (1 - gamma(n + 1)) for a row of one sign and gamma(n + 1) max(|min|, |max|)
// otherwise, plus 2^-149 for an underflow. The sum of squared deviations about that mean is the exact one plus
// n delta^2, and its float32 evaluation (subtraction, square, sequential sum, division by n - 1) errs by at most
// gamma(n + 5) relative plus 2 n 2^-149 absolute. These bounds give an interval for the exact variance, and the
// float32 statistics are kept when the float32 standard deviation lies within a quarter of the exact one for every
// value of that interval (a row of one value always is). Otherwise the bound cannot exclude a wrong width (a large
// offset against the spread, squares that overflow or underflow, or n + 5 >= 2^23) and the row takes the float64
// standard deviation of float64_standard_deviation. The test uses only the count, the float32 mean and variance
// and the extrema, with the same float64 operations in every implementation.
TENEX_NUMPY_HOST_DEVICE inline bool float32_statistics_trusted(
    int64_t count,
    float mean,
    float variance,
    float minimum,
    float maximum) {
    if (minimum == maximum) return true;
    if (!(fabsf(mean) <= FLT_MAX) || !(fabsf(variance) <= FLT_MAX)) return false;
    const double unit = 0x1p-24;
    const double tiny = 0x1p-149;
    const double tolerance = 0.25;
    const double n = static_cast<double>(count);
    if (!((n + 5.0) * unit < 0.5)) return false;
    const double gamma_sum = ((n + 1.0) * unit) / (1.0 - (n + 1.0) * unit);
    const double gamma_squares = ((n + 5.0) * unit) / (1.0 - (n + 5.0) * unit);
    const double low = static_cast<double>(minimum);
    const double high = static_cast<double>(maximum);
    const double largest = fabs(low) > fabs(high) ? fabs(low) : fabs(high);
    double size = largest;
    if (low >= 0.0 || high <= 0.0) {
        const double from_mean = fabs(static_cast<double>(mean)) / (1.0 - gamma_sum);
        size = from_mean < largest ? from_mean : largest;
    }
    const double delta = gamma_sum * size + tiny;
    const double sum = (n - 1.0) * static_cast<double>(variance);
    const double underflow = n * (2.0 * tiny);
    const double lower = (sum - underflow) / (1.0 + gamma_squares) - n * delta * delta;
    const double upper = (sum + underflow) / (1.0 - gamma_squares);
    if (!(lower > 0.0)) return false;
    const double above = (1.0 + unit) * (1.0 + unit);
    const double below = (1.0 - unit) * (1.0 - unit);
    return sum * above <= (1.0 + tolerance) * (1.0 + tolerance) * lower &&
           sum * below >= (1.0 - tolerance) * (1.0 - tolerance) * upper;
}

// The float64 standard deviation of a row (two passes about its minimum, the sums in the order of the row), rounded
// to float32: the width of a row whose float32 statistics cannot be trusted. The float64 squares neither overflow
// nor underflow for float32 values.
TENEX_NUMPY_HOST_DEVICE inline float float64_standard_deviation(const float* row, int64_t count, float minimum) {
    const double pivot = static_cast<double>(minimum);
    double sum = 0.0;
    for (int64_t index = 0; index < count; ++index) sum += static_cast<double>(row[index]) - pivot;
    const double center = sum / static_cast<double>(count);
    double squares = 0.0;
    for (int64_t index = 0; index < count; ++index) {
        const double deviation = (static_cast<double>(row[index]) - pivot) - center;
        squares += deviation * deviation;
    }
    return static_cast<float>(sqrt(squares / static_cast<double>(count - 1)));
}

// Whether a float32 FSBW-L geometry represents a row of more than one value with the float64 width: a positive
// finite width and a finite spread.
TENEX_NUMPY_HOST_DEVICE inline bool float32_geometry_exists(float standard_deviation, float minimum, float maximum) {
    return standard_deviation > 0.0f && standard_deviation <= FLT_MAX && fabsf(maximum - minimum) <= FLT_MAX;
}

// Raw span and formula bins that mark a row without a float32 geometry (formula bins are never negative otherwise).
constexpr int32_t kNoGeometrySpan = INT32_MAX;
constexpr int32_t kNoGeometryBins = -1;

// The largest magnitude of a raw bin: float32 holds every integer up to 2^24, so a floored float32 quotient of at most
// 2^24 in magnitude is the raw bin of its value exactly (and an int32). Above it the quotient no longer resolves bins
// one unit apart, and beyond the int32 range the conversion gives every value one raw bin.
constexpr float kRawBinLimit = 16777216.0f;

// Whether the raw bins floor((x - origin) / width) of a row with the extrema `minimum` and `maximum` are representable
// (host code, the test of tenex.fasttenet_discretizer._require_representable_bins on the same float32 values). The
// float32 quotient does not decrease with x for a positive width, so the floored quotients of the extrema bound those
// of every value of the row: the origin and the width are finite, the width is positive and both floored quotients
// lie in [-2^24, 2^24]. Otherwise an origin or a difference that overflows to infinity, a quotient beyond the int32
// range or a quotient that float32 no longer resolves to one unit gives distinct values one raw bin. A row of one
// value has one bin in any case.
inline bool raw_bins_representable(float minimum, float maximum, float origin, float width) {
    if (minimum == maximum) return true;
    if (!(std::isfinite(origin) && std::isfinite(width) && width > 0.0f)) return false;
    const float lowest = std::floor((minimum - origin) / width);
    const float highest = std::floor((maximum - origin) / width);
    return lowest >= -kRawBinLimit && highest <= kRawBinLimit;
}

// The message of the ValueError for a row whose raw bins are not representable (the text of
// tenex.fasttenet_discretizer.unrepresentable_bins_message; `rows` names the rows on a route that bins a selection).
inline std::string unrepresentable_bins_message(const char* method, int64_t row, const char* rows) {
    return std::string("the ") + method + " bins of the gene in row " + std::to_string(row) + rows +
           " are not representable: its shifted bin boundary or a raw bin index (the floor of (value - boundary) / "
           "width in float32) is not finite or exceeds 2^24 in magnitude (the integers that float32 represents "
           "exactly), so distinct values would fall into one bin; scale the values or change kp";
}

// Double-double numbers (hi + lo, |lo| <= ulp(hi) / 2) for power_of_ten. Every step is a correctly rounded float64
// operation or an explicit fused multiply-add, so the results are the same on every device and host (the units
// that include this file are compiled without contraction).
struct DoubleDouble {
    double hi;
    double lo;
};

TENEX_NUMPY_HOST_DEVICE inline DoubleDouble two_sum(double a, double b) {
    const double sum = a + b;
    const double part = sum - a;
    return {sum, (a - (sum - part)) + (b - part)};
}

TENEX_NUMPY_HOST_DEVICE inline DoubleDouble quick_two_sum(double a, double b) {
    const double sum = a + b;
    return {sum, b - (sum - a)};
}

TENEX_NUMPY_HOST_DEVICE inline DoubleDouble two_product(double a, double b) {
    const double product = a * b;
    return {product, fma(a, b, -product)};
}

TENEX_NUMPY_HOST_DEVICE inline DoubleDouble double_double_multiply(DoubleDouble a, DoubleDouble b) {
    DoubleDouble product = two_product(a.hi, b.hi);
    product.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(product.hi, product.lo);
}

TENEX_NUMPY_HOST_DEVICE inline DoubleDouble double_double_add(DoubleDouble a, DoubleDouble b) {
    DoubleDouble high = two_sum(a.hi, b.hi);
    const DoubleDouble low = two_sum(a.lo, b.lo);
    high.lo += low.hi;
    high = quick_two_sum(high.hi, high.lo);
    high.lo += low.lo;
    return quick_two_sum(high.hi, high.lo);
}

// a / divisor for a small positive integer divisor.
TENEX_NUMPY_HOST_DEVICE inline DoubleDouble double_double_divide(DoubleDouble a, double divisor) {
    const double first = a.hi / divisor;
    const DoubleDouble product = two_product(first, divisor);
    DoubleDouble remainder = two_sum(a.hi, -product.hi);
    remainder.lo = (remainder.lo - product.lo) + a.lo;
    const double second = (remainder.hi + remainder.lo) / divisor;
    return quick_two_sum(first, second);
}

// 10^exponent rounded to float64, for |exponent| <= 300: 2^k 2^r with k the integer nearest to exponent log2(10)
// and 2^r = exp(r ln 2) from the Taylor series of exp at r ln 2 / 256 (terms up to the tenth power) squared eight
// times, all in double-double arithmetic. The relative error before the final rounding stays below 2^-90, so the
// result is the correctly rounded power except for an exponent whose power lies that close to a midpoint of two
// float64 values. The same operations run on every route of the log discretizer, so its edges, and with them the
// bins, are the same on every device, host and instruction set.
TENEX_NUMPY_HOST_DEVICE inline double power_of_ten(double exponent) {
    const DoubleDouble log2_of_10{0x1.a934f0979a371p+1, 0x1.7f2495fb7fa6dp-53};
    const DoubleDouble natural_log_of_2{0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};
    DoubleDouble scaled = two_product(exponent, log2_of_10.hi);
    scaled.lo += exponent * log2_of_10.lo;
    scaled = quick_two_sum(scaled.hi, scaled.lo);
    const double integer_part = floor(scaled.hi + 0.5);
    const DoubleDouble fraction = two_sum(scaled.hi - integer_part, scaled.lo);   // the subtraction is exact
    DoubleDouble argument = double_double_multiply(fraction, natural_log_of_2);
    argument.hi *= 0x1p-8;
    argument.lo *= 0x1p-8;
    DoubleDouble value{1.0, 0.0};
    for (int term = 10; term >= 1; --term) {
        value = double_double_add(
            double_double_divide(double_double_multiply(value, argument), static_cast<double>(term)),
            DoubleDouble{1.0, 0.0});
    }
    for (int square = 0; square < 8; ++square) value = double_double_multiply(value, value);
    return ldexp(value.hi, static_cast<int>(integer_part));
}

// Edge `index` of np.logspace(log_minimum, log_maximum, bins) with its exponents as np.linspace computes them in
// float64: step = (log_maximum - log_minimum) / (bins - 1), exponent = index * step + log_minimum
// (index / (bins - 1) * (log_maximum - log_minimum) + log_minimum when step is zero), and the last exponent
// log_maximum. The power is power_of_ten, the one computation of these edges on every route.
TENEX_NUMPY_HOST_DEVICE inline double log_edge(double log_minimum, double log_maximum, int bins, int index) {
    double exponent = log_minimum;
    if (bins > 1) {
        if (index == bins - 1) {
            exponent = log_maximum;
        } else {
            const double delta = log_maximum - log_minimum;
            const double divisor = static_cast<double>(bins - 1);
            const double step = delta / divisor;
            const double position = static_cast<double>(index);
            const double scaled = step == 0.0 ? (position / divisor) * delta : position * step;
            exponent = scaled + log_minimum;
        }
    }
    return power_of_ten(exponent);
}

#if defined(__CUDACC__)
struct RowStatistics {
    float mean;
    float standard_deviation;
    float minimum;
    float maximum;
    bool geometry = true;   // false: no float32 geometry represents the row
};

// The statistics of a row from its two float32 reductions: the standard deviation sqrt(squares / (n - 1)), or for a
// row whose float32 statistics cannot be trusted (float32_statistics_trusted) the float64 one; 1 when it is 0.
__device__ __forceinline__ RowStatistics checked_statistics(
    const float* row,
    int64_t count,
    float mean,
    float squares,
    float minimum,
    float maximum) {
    const float variance = squares / static_cast<float>(count - 1);
    float standard_deviation = sqrtf(variance);
    bool geometry = true;
    if (!float32_statistics_trusted(count, mean, variance, minimum, maximum)) {
        standard_deviation = float64_standard_deviation(row, count, minimum);
        geometry = float32_geometry_exists(standard_deviation, minimum, maximum);
    }
    if (standard_deviation == 0.0f) standard_deviation = 1.0f;
    return {mean, standard_deviation, minimum, maximum, geometry};
}

__device__ __forceinline__ RowStatistics row_statistics(
    const float* row,
    int64_t count) {
    float sum = -0.0f;
    float minimum = FLT_MAX;
    float maximum = -FLT_MAX;
    for (int64_t index = 0; index < count; ++index) {
        const float value = row[index];
        sum += value;
        minimum = value < minimum ? value : minimum;
        maximum = value > maximum ? value : maximum;
    }

    const float mean = sum / static_cast<float>(count);
    float squares = -0.0f;
    for (int64_t index = 0; index < count; ++index) {
        float deviation = row[index] - mean;
        deviation *= deviation;
        squares += deviation;
    }
    return checked_statistics(row, count, mean, squares, minimum, maximum);
}

struct FsbwLGeometry {
    float width;
    float shifted_minimum;
    int32_t raw_span;
    int32_t formula_bins;
};

// FSBW-L bins of one gene: the width is one standard deviation and the origin
// lies kp widths below the minimum.
__device__ __forceinline__ FsbwLGeometry fsbw_l_geometry(
    const RowStatistics& statistics,
    float kp) {
    if (!statistics.geometry) return {1.0f, statistics.minimum, kNoGeometrySpan, kNoGeometryBins};
    const float width = statistics.standard_deviation;
    const float shifted_minimum = statistics.minimum - kp * width;
    const float max_raw = floorf((statistics.maximum - shifted_minimum) / width);
    const float range = statistics.maximum - statistics.minimum;
    return {
        width,
        shifted_minimum,
        static_cast<int32_t>(fmaxf(1.0f, max_raw + 1.0f)),
        static_cast<int32_t>(ceilf(range / width)),
    };
}

// FSBW-L bins of a gene whose FastTENET bins occupy more than bin_limit
// values.  The width (maximum - minimum) / (bin_limit - 1) leaves at most
// bin_limit bins, so that no bins are merged afterwards.  Such a gene has
// maximum > minimum because it occupies at least two bins.
__device__ __forceinline__ FsbwLGeometry fsbw_l_limited_geometry(
    float minimum,
    float maximum,
    float kp,
    int bin_limit) {
    const float width = (maximum - minimum) / static_cast<float>(bin_limit - 1);
    const float shifted_minimum = minimum - kp * width;
    const float max_raw = fminf(
        floorf((maximum - shifted_minimum) / width),
        static_cast<float>(bin_limit - 1));
    return {
        width,
        shifted_minimum,
        static_cast<int32_t>(fmaxf(1.0f, max_raw + 1.0f)),
        static_cast<int32_t>(ceilf((maximum - minimum) / width)),
    };
}

#endif  // __CUDACC__

}  // namespace tenex_numpy
