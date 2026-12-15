// Range of coordinates whose squared distances stay finite in binary64.
//
// Finite coordinates can have squared distances above the largest binary64 number M. A
// distance computation then gives +inf, or a wrong finite value where a difference of two
// overflowed terms is clamped, and the searches that follow have no valid candidate. The
// neighbor search, the principal graph and the first principal component of a single
// cluster therefore check one quantity before they compute a distance and raise an error
// with a text from this file. Each limit is the bound of the formula it protects, less a
// margin for the rounding of sums over d coordinates (g = (d + 4) 2^-52 bounds the relative
// rounding of such a sum and of a few further operations).
//
//   Neighbor search. A pair value is fl(fl(xx + m) + yy) with the computed squared row
//   norms xx and yy and m the computed -2 x.y. With xx, yy <= L the exact squared norms are
//   at most L (1 + g), so by the Cauchy-Schwarz inequality every partial sum of the dot
//   product stays below L (1 + g)^2 in magnitude, |m| below 2 L (1 + g)^3 and the pair value
//   below 4 L (1 + g)^3. L = M / 4 (1 - 4 g) keeps this below M (largest_squared_norm).
//
//   Dense principal graph. It adds two pair values of this kind, so its limit is half that
//   of the neighbor search.
//
//   Tiled principal graph and spanning tree of points. Their squared distances add squared
//   coordinate differences of points inside a box. Each computed difference is at most the
//   computed span of its coordinate (rounding is monotone), so every squared distance is at
//   most the squared diagonal S of the box up to the rounding of its sum, and the projection
//   onto an edge leaves the box by a few units in the last place. S <= M (1 - 4 g) keeps every
//   one finite (largest_squared_diagonal).
//
// The centered coordinates of the principal component only have to be finite themselves: the
// factorization scales them before it squares them.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace tnx_traj {

// Relative rounding margin of sums over d coordinates (see above).
inline double rounding_margin(int64_t d) {
    return 4.0 * (static_cast<double>(d) + 4.0) * 0x1p-52;
}

// Largest squared row norm of the neighbor search with d coordinates.
inline double largest_squared_norm(int64_t d) {
    return 0x1.fffffffffffffp1021 * (1.0 - rounding_margin(d));
}

// Largest squared diagonal of a box of points with d coordinates.
inline double largest_squared_diagonal(int64_t d) {
    return 0x1.fffffffffffffp1023 * (1.0 - rounding_margin(d));
}

// False for a value above the limit, for +inf and for NaN.
inline bool squared_length_in_range(double value, double limit) { return value <= limit; }

inline bool squared_lengths_in_range(const double* values, int64_t count, double limit) {
    for (int64_t i = 0; i < count; ++i)
        if (!squared_length_in_range(values[i], limit)) return false;
    return true;
}

// False when a value is +inf, -inf or NaN.
inline bool all_values_finite(const double* values, int64_t count) {
    for (int64_t i = 0; i < count; ++i)
        if (!std::isfinite(values[i])) return false;
    return true;
}

// "<stage>: squared distances would exceed the finite float64 range: <quantity> is above
// <limit> (a length above about <sqrt(limit)>). <advice>"
inline std::string squared_length_message(const char* stage, const char* quantity, double limit,
                                          const char* advice) {
    char text[96];
    std::snprintf(text, sizeof text, " is above %.3g (a length above about %.2g). ", limit,
                  std::sqrt(limit));
    return std::string(stage) + ": squared distances would exceed the finite float64 range: " +
           quantity + text + advice;
}

// "<stage>: <values> exceed the finite float64 range. <advice>"
inline std::string finite_range_message(const char* stage, const char* values,
                                        const char* advice) {
    return std::string(stage) + ": " + values + " exceed the finite float64 range. " + advice;
}

// Text for finite coordinates whose difference from the mean of their column is not finite.
inline std::string centered_range_message(const char* stage) {
    return finite_range_message(stage, "the centered coordinates",
                                "Shift or rescale the coordinates.");
}

}  // namespace tnx_traj
