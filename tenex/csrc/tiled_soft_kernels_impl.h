// Vector forms of the soft-pass loops (tiled_soft_kernels.h), written once for an Ops type
// with the lane-wise operations of one instruction set; included by tiled_soft_kernels_avx2.cpp
// and tiled_soft_kernels_avx512.cpp after their target pragma. Every arithmetic step is the
// scalar step of tiled_principal_graph_core.h or trajectory/elementary (exp_body without
// fused multiply-add) applied to each lane.
#pragma once

#include <cstdint>
#include <limits>

#include "tiled_principal_graph_core.h"
#include "tiled_soft_kernels.h"

namespace tnx_pt::tiled_graph::soft_kernels::vector_forms {

constexpr int64_t kMaxDims = 16;   // larger d takes the scalar loops

// exp_ref(z, false) of every active lane. The lanes with 2^-54 <= |z| < 512 take the main
// path of exp_body, those with |z| < 2^-54 return 1 + z, and those with 512 <= |z| < 1024 and
// z < 0 take the negative-k branch of exp_outside_normal; any other active lane (z >= 512,
// infinite or NaN) calls the scalar exp_ref.
template <class O>
typename O::D exp_lanes(typename O::D z, typename O::M active) {
    using D = typename O::D;
    using M = typename O::M;
    using I = typename O::I;
    namespace k = tnx_traj::elem::k;
    const uint64_t* table = tnx_traj::elem::detail::elem_host_exp_table;
    const I abstop = O::and_i(O::template srl<52>(O::as_int(z)), 0x7ff);
    const M tiny = O::ilt(abstop, 0x3c9);
    const M big = O::igt(abstop, 0x407);
    const M huge = O::igt(abstop, 0x408);
    const M negative = O::lt(z, O::zero());
    const M fallback = O::and_(active, O::or_(huge, O::andnot(negative, big)));
    // exp(z) = 2^(k/N) exp(r), z = k ln2/N + r.
    D kd = O::add(O::mul(O::set1(k::exp_inv_ln2_n), z), O::set1(k::exp_round_shift));
    const I ki = O::as_int(kd);
    kd = O::sub(kd, O::set1(k::exp_round_shift));
    const D r = O::add(O::mul(kd, O::set1(k::exp_neg_ln2_lo_n)),
                       O::add(O::mul(kd, O::set1(k::exp_neg_ln2_hi_n)), z));
    const I index = O::template sll<1>(O::and_i(ki, 127));
    const I top = O::template sll<52 - k::exp_bits>(ki);
    const D tail = O::as_double(O::gather(table, index));
    const I sbits = O::add_i(O::gather(table, O::add_i(index, O::set1_i(1))), top);
    const D r2 = O::mul(r, r);
    const D tmp = O::add(O::mul(O::mul(r2, r2), O::add(O::mul(r, O::set1(k::exp_c5)), O::set1(k::exp_c4))),
                         O::add(O::mul(r2, O::add(O::mul(r, O::set1(k::exp_c3)), O::set1(k::exp_c2))),
                                O::add(tail, r)));
    const D scale = O::as_double(sbits);
    D result = O::add(O::mul(scale, tmp), scale);
    // Negative k (512 <= |z| < 1024): rounded to 53 bits before the scaling into the
    // subnormal range. Computed for every lane without branches and selected by mask.
    const D lower = O::as_double(O::add_i(sbits, O::set1_i(int64_t{1022} << 52)));
    const D st = O::mul(lower, tmp);
    const D y = O::add(lower, st);
    D lo = O::add(O::sub(lower, y), st);
    const D hi = O::add(O::set1(1.0), y);
    lo = O::add(O::add(O::sub(O::set1(1.0), hi), y), lo);
    D fixed = O::sub(O::add(hi, lo), O::set1(1.0));
    fixed = O::blend(fixed, O::zero(), O::eq(fixed, O::zero()));
    const D scaled = O::mul(O::blend(y, fixed, O::lt(y, O::set1(1.0))), O::set1(0x1p-1022));
    result = O::blend(result, scaled, big);
    result = O::blend(result, O::add(O::set1(1.0), z), tiny);
    if (O::any(fallback)) {
        alignas(64) double zs[O::W], rs[O::W];
        O::store(zs, z);
        O::store(rs, result);
        for (int lane = 0; lane < O::W; ++lane)
            if (O::lane(fallback, lane)) rs[lane] = tnx_traj::elem::exp_ref(zs[lane], false);
        result = O::load(rs);
    }
    return result;
}

// soft_weight(distance, m, sigma, gap) of every lane.
template <class O>
typename O::D weight_lanes(typename O::D distance, typename O::D m, typename O::D sigma,
                           typename O::D gap) {
    using D = typename O::D;
    using M = typename O::M;
    const D t = O::sub(distance, m);
    const D z = O::div(O::neg(t), sigma);
    const M zero = O::or_(O::gt(t, gap), O::lt(z, O::set1(kSoftUnderflow)));
    if (O::all(zero)) return O::zero();
    const D e = exp_lanes<O>(z, O::not_(zero));
    return O::blend(e, O::zero(), zero);
}

template <class O>
void normalizers(const double* cells, const double* m, int64_t count, const double* centers,
                 int64_t listed, int64_t d, double sigma, double gap, double* out) {
    using D = typename O::D;
    if (d > kMaxDims) return kScalar.normalizers(cells, m, count, centers, listed, d, sigma, gap, out);
    const D sigma_v = O::set1(sigma), gap_v = O::set1(gap);
    alignas(64) double lanes_buffer[O::W];
    D xs[kMaxDims];
    for (int64_t q0 = 0; q0 < count; q0 += O::W) {
        const int64_t lanes = (count - q0 < O::W ? count - q0 : O::W);
        for (int64_t t = 0; t < d; ++t) {
            for (int lane = 0; lane < O::W; ++lane)
                lanes_buffer[lane] = cells[(q0 + (lane < lanes - 1 ? lane : lanes - 1)) * d + t];
            xs[t] = O::load(lanes_buffer);
        }
        for (int lane = 0; lane < O::W; ++lane) lanes_buffer[lane] = m[q0 + (lane < lanes - 1 ? lane : lanes - 1)];
        const D mv = O::load(lanes_buffer);
        D sum = O::zero();
        for (int64_t c = 0; c < listed; ++c) {
            const double* center = centers + c * d;
            D distance = O::zero();
            for (int64_t t = 0; t < d; ++t) {
                const D difference = O::sub(xs[t], O::set1(center[t]));
                distance = O::add(distance, O::mul(difference, difference));
            }
            const D w = weight_lanes<O>(distance, mv, sigma_v, gap_v);
            sum = O::blend(sum, O::add(sum, w), O::neq(w, O::zero()));
        }
        O::store(lanes_buffer, sum);
        for (int64_t lane = 0; lane < lanes; ++lane) out[q0 + lane] = lanes_buffer[lane];
    }
}

template <class O>
void bucket_sums(const double* cells, const int64_t* chunk, int64_t n, const double* centers,
                 int64_t members, int64_t d, double sigma, double gap, double* total) {
    using D = typename O::D;
    using M = typename O::M;
    if (d > kMaxDims) return kScalar.bucket_sums(cells, chunk, n, centers, members, d, sigma, gap, total);
    const int64_t width = d + 1, stride = d + 2;
    const D sigma_v = O::set1(sigma), gap_v = O::set1(gap);
    alignas(64) double lanes_buffer[O::W];
    D cs[kMaxDims], part[kMaxDims + 1], sums[kMaxDims + 1];
    for (int64_t b0 = 0; b0 < members; b0 += O::W) {
        const int64_t lanes = (members - b0 < O::W ? members - b0 : O::W);
        for (int64_t t = 0; t < d; ++t) {
            for (int lane = 0; lane < O::W; ++lane)
                lanes_buffer[lane] = centers[(b0 + (lane < lanes - 1 ? lane : lanes - 1)) * d + t];
            cs[t] = O::load(lanes_buffer);
        }
        for (int64_t e = 0; e < width; ++e) {
            for (int lane = 0; lane < O::W; ++lane)
                lanes_buffer[lane] = total[(b0 + (lane < lanes - 1 ? lane : lanes - 1)) * width + e];
            sums[e] = O::load(lanes_buffer);
            part[e] = O::zero();
        }
        int64_t current = -1;
        for (int64_t q = 0; q < n; ++q) {
            if (chunk[q] != current) {
                for (int64_t e = 0; e < width; ++e) {
                    sums[e] = O::add(sums[e], part[e]);
                    part[e] = O::zero();
                }
                current = chunk[q];
            }
            const double* xi = cells + q * stride;
            D distance = O::zero();
            for (int64_t t = 0; t < d; ++t) {
                const D difference = O::sub(O::set1(xi[t]), cs[t]);
                distance = O::add(distance, O::mul(difference, difference));
            }
            const D w = weight_lanes<O>(distance, O::set1(xi[d]), sigma_v, gap_v);
            const M nonzero = O::neq(w, O::zero());
            if (!O::any(nonzero)) continue;
            const D r = O::div(w, O::set1(xi[d + 1]));
            part[0] = O::blend(part[0], O::add(part[0], r), nonzero);
            for (int64_t t = 0; t < d; ++t)
                part[1 + t] = O::blend(part[1 + t], O::add(part[1 + t], O::mul(r, O::set1(xi[t]))), nonzero);
        }
        for (int64_t e = 0; e < width; ++e) {
            sums[e] = O::add(sums[e], part[e]);
            O::store(lanes_buffer, sums[e]);
            for (int64_t lane = 0; lane < lanes; ++lane) total[(b0 + lane) * width + e] = lanes_buffer[lane];
        }
    }
}

// Each lane keeps the smallest (value, id) of the slots it sees; the lanes are then merged
// into best, arg in lane order. The smallest pair does not depend on the order.
template <class O>
void nearest_bucket(const double* cells, int64_t count, const unsigned char* skip, const double* coordinates,
                    const int64_t* ids, int64_t d, double* best, int64_t* arg) {
    using D = typename O::D;
    using M = typename O::M;
    using I = typename O::I;
    if (d > kMaxDims) return kScalar.nearest_bucket(cells, count, skip, coordinates, ids, d, best, arg);
    constexpr int64_t kVectors = kBucketSlots / O::W;
    alignas(64) double values[O::W];
    alignas(64) int64_t indices[O::W];
    for (int64_t q = 0; q < count; ++q) {
        if (skip[q]) continue;
        const double* xi = cells + q * d;
        D lane_best = O::set1(std::numeric_limits<double>::infinity());
        I lane_arg = O::set1_i(INT64_MAX);
        for (int64_t v = 0; v < kVectors; ++v) {
            D value = O::zero();
            for (int64_t t = 0; t < d; ++t) {
                const D difference = O::sub(O::set1(xi[t]), O::load(coordinates + t * kBucketSlots + v * O::W));
                value = O::add(value, O::mul(difference, difference));
            }
            const I id = O::load_i(ids + v * O::W);
            const M smaller = O::or_(O::lt(value, lane_best), O::and_(O::eq(value, lane_best), O::ilt_v(id, lane_arg)));
            lane_best = O::blend(lane_best, value, smaller);
            lane_arg = O::blend_i(lane_arg, id, smaller);
        }
        O::store(values, lane_best);
        O::store_i(indices, lane_arg);
        for (int lane = 0; lane < O::W; ++lane)
            if (values[lane] < best[q] || (values[lane] == best[q] && indices[lane] < arg[q])) {
                best[q] = values[lane];
                arg[q] = indices[lane];
            }
    }
}

}  // namespace tnx_pt::tiled_graph::soft_kernels::vector_forms
