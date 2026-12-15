// Vector form of the leaf candidates (curve_leaf.h), written once for an Ops type with the
// lane-wise operations of one instruction set; included by curve_leaf_avx2.cpp and
// curve_leaf_avx512.cpp after their target pragma. Each lane runs the steps of
// segment_candidate (curve_projection_core.h) for one segment.
#pragma once

#include <cstdint>
#include <limits>

#include "curve_leaf.h"

namespace tnx_traj::curve::leaf::vector_form {

template <class O>
void evaluate(const double* x, int64_t d, const double* start, const double* direction, const double* length,
              int64_t first_segment, Best* best) {
    using D = typename O::D;
    using M = typename O::M;
    const D zero = O::zero(), one = O::set1(1.0), infinity = O::set1(std::numeric_limits<double>::infinity());
    D lane_distance = infinity, lane_index = infinity, lane_fraction = zero;
    M lane_finite = O::all_true();
    for (int64_t v = 0; v < k_leaf; v += O::W) {
        const D segment_length = O::load(length + v);
        const M valid = O::gt(segment_length, zero);
        if (!O::any(valid)) continue;
        D numerator = zero;
        for (int64_t c = 0; c < d; ++c)
            numerator = O::add(numerator, O::mul(O::load(direction + c * k_leaf + v),
                                                 O::sub(O::set1(x[c]), O::load(start + c * k_leaf + v))));
        D fraction = O::div(numerator, segment_length);
        fraction = O::blend(fraction, zero, O::lt(fraction, zero));
        fraction = O::blend(fraction, one, O::gt(fraction, one));
        D distance = zero;
        for (int64_t c = 0; c < d; ++c) {
            const D coordinate = O::add(O::load(start + c * k_leaf + v),
                                        O::mul(fraction, O::load(direction + c * k_leaf + v)));
            const D diff = O::sub(coordinate, O::set1(x[c]));
            distance = O::add(distance, O::mul(diff, diff));
        }
        // finite(v) as v - v == 0 (inf and NaN give NaN).
        const M finite_values = O::and_(O::eq(O::sub(numerator, numerator), zero),
                                        O::eq(O::sub(distance, distance), zero));
        lane_finite = O::and_(lane_finite, O::or_(finite_values, O::not_(valid)));
        const D index = O::add(O::set1(static_cast<double>(first_segment + v)), O::iota());
        const M better = O::and_(valid, O::or_(O::lt(distance, lane_distance),
                                               O::and_(O::eq(distance, lane_distance), O::lt(index, lane_index))));
        lane_distance = O::blend(lane_distance, distance, better);
        lane_index = O::blend(lane_index, index, better);
        lane_fraction = O::blend(lane_fraction, fraction, better);
    }
    if (!O::all(lane_finite)) best->finite = false;
    alignas(64) double distances[O::W], indices[O::W], fractions[O::W];
    O::store(distances, lane_distance);
    O::store(indices, lane_index);
    O::store(fractions, lane_fraction);
    for (int lane = 0; lane < O::W; ++lane) {
        if (!(indices[lane] < std::numeric_limits<double>::infinity())) continue;   // no candidate in this lane
        const int64_t k = static_cast<int64_t>(indices[lane]);
        if (distances[lane] < best->distance || (distances[lane] == best->distance && k < best->segment)) {
            best->distance = distances[lane];
            best->segment = k;
            best->fraction = fractions[lane];
        }
    }
}

}  // namespace tnx_traj::curve::leaf::vector_form
