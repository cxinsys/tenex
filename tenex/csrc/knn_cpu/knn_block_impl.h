// Block kernels of knn_block.h, shared by the scalar, AVX2 and AVX-512
// translation units. Each unit defines KNN_ISA_NS and one of KNN_ISA_SCALAR,
// KNN_ISA_AVX2 or KNN_ISA_AVX512 (with the matching "#pragma GCC target")
// before it includes this file. A lane of a vector holds one pair and gets
// the operations of pair_value_sk for that pair, in the same order, so every
// unit gives the same bits. Compile with -ffp-contract=off.
#include <cmath>
#include <cstdint>

#if defined(KNN_ISA_AVX2) || defined(KNN_ISA_AVX512)
#include <immintrin.h>
#endif

#include "knn_block.h"
// (the bit counts of the vector paths, tnx_wide of portable_int128.h, which the instantiating file includes before
// its target pragma)

#if defined(__clang__)
#define KNN_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define KNN_UNROLL _Pragma("GCC unroll 16")
#else
#define KNN_UNROLL
#endif

namespace tnx_pt {
namespace knn_block {
namespace KNN_ISA_NS {

#if defined(KNN_ISA_AVX512)
struct Vec {
    using T = __m512d;
    static constexpr int W = 8;
    static T load(const double* p) { return _mm512_loadu_pd(p); }
    static void store(double* p, T v) { _mm512_storeu_pd(p, v); }
    static T set1(double x) { return _mm512_set1_pd(x); }
    static T zero() { return _mm512_setzero_pd(); }
    static T fma(T a, T b, T c) { return _mm512_fmadd_pd(a, b, c); }
    static T mul(T a, T b) { return _mm512_mul_pd(a, b); }
    static T add(T a, T b) { return _mm512_add_pd(a, b); }
    static T sub(T a, T b) { return _mm512_sub_pd(a, b); }
    // (0 > v) ? 0 : v
    static T max0(T v) {
        const __mmask8 negative = _mm512_cmp_pd_mask(v, _mm512_setzero_pd(), _CMP_LT_OQ);
        return _mm512_mask_blend_pd(negative, v, _mm512_setzero_pd());
    }
};
constexpr int kUnroll = 2;
#elif defined(KNN_ISA_AVX2)
struct Vec {
    using T = __m256d;
    static constexpr int W = 4;
    static T load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, T v) { _mm256_storeu_pd(p, v); }
    static T set1(double x) { return _mm256_set1_pd(x); }
    static T zero() { return _mm256_setzero_pd(); }
    static T fma(T a, T b, T c) { return _mm256_fmadd_pd(a, b, c); }
    static T mul(T a, T b) { return _mm256_mul_pd(a, b); }
    static T add(T a, T b) { return _mm256_add_pd(a, b); }
    static T sub(T a, T b) { return _mm256_sub_pd(a, b); }
    static T max0(T v) {
        const __m256d negative = _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_LT_OQ);
        return _mm256_blendv_pd(v, _mm256_setzero_pd(), negative);
    }
};
constexpr int kUnroll = 2;
#else
struct Vec {
    using T = double;
    static constexpr int W = 1;
    static T load(const double* p) { return *p; }
    static void store(double* p, T v) { *p = v; }
    static T set1(double x) { return x; }
    static T zero() { return 0.0; }
    static T fma(T a, T b, T c) { return std::fma(a, b, c); }
    static T mul(T a, T b) { return a * b; }
    static T add(T a, T b) { return a + b; }
    static T sub(T a, T b) { return a - b; }
    static T max0(T v) { return (0.0 > v) ? 0.0 : v; }
};
constexpr int kUnroll = 4;
#endif

constexpr int kGroup = Vec::W * kUnroll;   // points per inner step
static_assert(kPointGroup % kGroup == 0, "the point group must hold whole inner steps");

template <int KIND>
void block_kind(const BlockArgs& a) {
    using T = Vec::T;
    constexpr int R = kQueryRows;
    constexpr int W = Vec::W;
    const int64_t d = a.d;
    const int64_t width = a.width;
    const double* xq = a.xq;
    const int64_t n_panels = KIND == kSkPanels ? a.n_panels : 1;
    for (int64_t p0 = 0; p0 < width; p0 += kGroup) {
        const double* column = a.panel + p0;
        T c[R][kUnroll];
        KNN_UNROLL for (int r = 0; r < R; ++r)
            KNN_UNROLL for (int u = 0; u < kUnroll; ++u) c[r][u] = Vec::zero();
        int64_t f0 = 0;
        for (int64_t panel = 0; panel < n_panels; ++panel) {
            const int64_t f1 = KIND == kSkPanels ? a.panel_ends[panel] : d;
            T s[R][kUnroll];
            KNN_UNROLL for (int r = 0; r < R; ++r)
                KNN_UNROLL for (int u = 0; u < kUnroll; ++u) s[r][u] = Vec::zero();
            for (int64_t f = f0; f < f1; ++f) {
                const double* row = column + f * width;
                T y[kUnroll];
                KNN_UNROLL for (int u = 0; u < kUnroll; ++u) y[u] = Vec::load(row + u * W);
                KNN_UNROLL for (int r = 0; r < R; ++r) {
                    const T x = Vec::set1(xq[r * d + f]);
                    KNN_UNROLL for (int u = 0; u < kUnroll; ++u) {
                        if (KIND == kTree) {
                            const T t = Vec::sub(x, y[u]);
                            s[r][u] = Vec::add(s[r][u], Vec::mul(t, t));
                        } else {
                            s[r][u] = Vec::fma(x, y[u], s[r][u]);
                        }
                    }
                }
            }
            KNN_UNROLL for (int r = 0; r < R; ++r)
                KNN_UNROLL for (int u = 0; u < kUnroll; ++u)
                    c[r][u] = KIND == kSkPanels ? Vec::fma(Vec::set1(-2.0), s[r][u], c[r][u]) : s[r][u];
            f0 = f1;
        }
        KNN_UNROLL for (int r = 0; r < R; ++r) {
            KNN_UNROLL for (int u = 0; u < kUnroll; ++u) {
                T v = c[r][u];
                if (KIND != kTree) {
                    const T mid = KIND == kSkPanels ? v : Vec::mul(Vec::set1(-2.0), v);
                    v = Vec::add(Vec::add(Vec::set1(a.xxq[r]), mid), Vec::load(a.yy + p0 + u * W));
                    v = Vec::max0(v);
                }
                Vec::store(a.out + r * width + p0 + u * W, v);
            }
        }
    }
}

// Lower bounds (no exact arithmetic required; the caller adds the margin of its own
// rounding analysis) of the squared distance of `rows` points held dimension-major
// (xt[f * rows + r], rows a multiple of 8) to the box [lo, hi]:
// out[r] = sum over f of (max(0, lo_f - x) + max(0, x - hi_f))^2.
inline void box_rows(int64_t d, int64_t rows, const double* xt, const double* lo, const double* hi,
                     double* out) {
    using T = Vec::T;
    for (int64_t r0 = 0; r0 < rows; r0 += Vec::W) {
        T acc = Vec::zero();
        for (int64_t f = 0; f < d; ++f) {
            const T x = Vec::load(xt + f * rows + r0);
            const T g = Vec::add(Vec::max0(Vec::sub(Vec::set1(lo[f]), x)), Vec::max0(Vec::sub(x, Vec::set1(hi[f]))));
            acc = Vec::fma(g, g, acc);
        }
        Vec::store(out + r0, acc);
    }
}

// The same bound in binary32 for binary32 coordinates (rows a multiple of 16): the gaps
// as above, their squares summed by fused multiply-adds in feature order (products and
// additions in the scalar version).
inline void box_rows_f32(int64_t d, int64_t rows, const float* xt, const float* lo, const float* hi, float* out) {
#if defined(KNN_ISA_AVX512)
    const __m512 zero = _mm512_setzero_ps();
    int64_t r0 = 0;
    for (; r0 + 64 <= rows; r0 += 64) {
        __m512 acc[4] = {zero, zero, zero, zero};
        for (int64_t f = 0; f < d; ++f) {
            const __m512 l = _mm512_set1_ps(lo[f]), h = _mm512_set1_ps(hi[f]);
            KNN_UNROLL for (int u = 0; u < 4; ++u) {
                const __m512 x = _mm512_loadu_ps(xt + f * rows + r0 + 16 * u);
                const __m512 g =
                    _mm512_add_ps(_mm512_max_ps(_mm512_sub_ps(l, x), zero), _mm512_max_ps(_mm512_sub_ps(x, h), zero));
                acc[u] = _mm512_fmadd_ps(g, g, acc[u]);
            }
        }
        KNN_UNROLL for (int u = 0; u < 4; ++u) _mm512_storeu_ps(out + r0 + 16 * u, acc[u]);
    }
    for (; r0 < rows; r0 += 16) {
        __m512 acc = zero;
        for (int64_t f = 0; f < d; ++f) {
            const __m512 x = _mm512_loadu_ps(xt + f * rows + r0);
            const __m512 g = _mm512_add_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_set1_ps(lo[f]), x), zero),
                                           _mm512_max_ps(_mm512_sub_ps(x, _mm512_set1_ps(hi[f])), zero));
            acc = _mm512_fmadd_ps(g, g, acc);
        }
        _mm512_storeu_ps(out + r0, acc);
    }
#elif defined(KNN_ISA_AVX2)
    const __m256 zero = _mm256_setzero_ps();
    int64_t r0 = 0;
    for (; r0 + 32 <= rows; r0 += 32) {
        __m256 acc[4] = {zero, zero, zero, zero};
        for (int64_t f = 0; f < d; ++f) {
            const __m256 l = _mm256_set1_ps(lo[f]), h = _mm256_set1_ps(hi[f]);
            KNN_UNROLL for (int u = 0; u < 4; ++u) {
                const __m256 x = _mm256_loadu_ps(xt + f * rows + r0 + 8 * u);
                const __m256 g =
                    _mm256_add_ps(_mm256_max_ps(_mm256_sub_ps(l, x), zero), _mm256_max_ps(_mm256_sub_ps(x, h), zero));
                acc[u] = _mm256_fmadd_ps(g, g, acc[u]);
            }
        }
        KNN_UNROLL for (int u = 0; u < 4; ++u) _mm256_storeu_ps(out + r0 + 8 * u, acc[u]);
    }
    for (; r0 < rows; r0 += 8) {
        __m256 acc = zero;
        for (int64_t f = 0; f < d; ++f) {
            const __m256 x = _mm256_loadu_ps(xt + f * rows + r0);
            const __m256 g = _mm256_add_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_set1_ps(lo[f]), x), zero),
                                           _mm256_max_ps(_mm256_sub_ps(x, _mm256_set1_ps(hi[f])), zero));
            acc = _mm256_fmadd_ps(g, g, acc);
        }
        _mm256_storeu_ps(out + r0, acc);
    }
#else
    for (int64_t r = 0; r < rows; ++r) out[r] = 0.0f;
    for (int64_t f = 0; f < d; ++f)
        for (int64_t r = 0; r < rows; ++r) {
            const float a0 = lo[f] - xt[f * rows + r], a1 = xt[f * rows + r] - hi[f];
            const float g = (a0 > 0.0f ? a0 : 0.0f) + (a1 > 0.0f ? a1 : 0.0f);
            out[r] = out[r] + g * g;
        }
#endif
}

// The same bound between two boxes: sum over f of (max(0, lo_f - qhi_f) + max(0, qlo_f -
// hi_f))^2.
inline double box_box(int64_t d, const double* lo, const double* hi, const double* qlo, const double* qhi) {
    using T = Vec::T;
    T acc = Vec::zero();
    int64_t f = 0;
    for (; f + Vec::W <= d; f += Vec::W) {
        const T g = Vec::add(Vec::max0(Vec::sub(Vec::load(lo + f), Vec::load(qhi + f))),
                             Vec::max0(Vec::sub(Vec::load(qlo + f), Vec::load(hi + f))));
        acc = Vec::fma(g, g, acc);
    }
    double lanes[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    Vec::store(lanes, acc);
    double sum = 0.0;
    for (int q = 0; q < Vec::W; ++q) sum += lanes[q];
    for (; f < d; ++f) {
        const double a0 = lo[f] - qhi[f], a1 = qlo[f] - hi[f];
        const double g = (a0 > 0.0 ? a0 : 0.0) + (a1 > 0.0 ? a1 : 0.0);
        sum += g * g;
    }
    return sum;
}

inline void prescore_f32(const PrescoreArgs& a) {
    const int64_t d = a.d, width = a.width, ns = a.n_stages;
    for (int r = 0; r < kQueryRows; ++r) a.n_cand[r] = 0;
#if defined(KNN_ISA_AVX512)
    const __m512 two = _mm512_set1_ps(2.0f), fmax = _mm512_set1_ps(3.4028234663852886e38f);
    for (int64_t p0 = 0; p0 < width; p0 += 16) {
        __m512 acc[kQueryRows], acc2[kQueryRows];
        KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) acc[r] = acc2[r] = _mm512_setzero_ps();
        const __m512i lanes = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(p0)),
                                               _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        const __mmask16 valid = _mm512_cmplt_epi32_mask(lanes, _mm512_set1_epi32(static_cast<int>(a.count)));
        int64_t f = 0;
        bool dropped = false;
        for (int64_t s = 0; s <= ns && !dropped; ++s) {
            // Features [f, e) into the two chains (e even before the last stretch).
            const int64_t e = s < ns ? a.stage_end[s] : d;
            for (; f + 1 < e; f += 2) {
                const __m512 y0 = _mm512_loadu_ps(a.panel + f * width + p0);
                const __m512 y1 = _mm512_loadu_ps(a.panel + (f + 1) * width + p0);
                KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) {
                    acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(a.xq[r][f]), y0, acc[r]);
                    acc2[r] = _mm512_fmadd_ps(_mm512_set1_ps(a.xq[r][f + 1]), y1, acc2[r]);
                }
            }
            if (f < e) {
                const __m512 y0 = _mm512_loadu_ps(a.panel + f * width + p0);
                KNN_UNROLL for (int r = 0; r < kQueryRows; ++r)
                    acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(a.xq[r][f]), y0, acc[r]);
                ++f;
            }
            if (s == ns) break;
            const __m512 ys = _mm512_loadu_ps(a.ys + s * width + p0);
            __mmask16 keep = 0;
            KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) {
                const __m512 partial = _mm512_add_ps(_mm512_set1_ps(a.xs[r][s]), ys);
                const __m512 v = _mm512_fnmadd_ps(two, _mm512_add_ps(acc[r], acc2[r]), partial);
                keep |= _mm512_cmp_ps_mask(v, _mm512_set1_ps(a.thr[r]), _CMP_LE_OQ);
            }
            dropped = (keep & valid) == 0;
        }
        if (dropped) continue;
        const __m512 yn = _mm512_loadu_ps(a.yn + p0);
        KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) {
            const __m512 dot = _mm512_add_ps(acc[r], acc2[r]);
            const __m512 v = _mm512_sub_ps(_mm512_add_ps(_mm512_set1_ps(a.xn[r]), yn), _mm512_mul_ps(two, dot));
            _mm512_storeu_ps(a.out + r * width + p0, v);
            const __mmask16 above = _mm512_cmp_ps_mask(v, _mm512_set1_ps(a.thr[r]), _CMP_GT_OQ);
            const __mmask16 skip = _mm512_mask_cmp_ps_mask(above, v, fmax, _CMP_LE_OQ);
            const __mmask16 keep = static_cast<__mmask16>(~skip & valid);
            _mm512_mask_compressstoreu_epi32(a.cand + r * width + a.n_cand[r], keep, lanes);
            a.n_cand[r] += tnx_wide::count_set_bits32(static_cast<unsigned>(keep));
        }
    }
#elif defined(KNN_ISA_AVX2)
    const __m256 two = _mm256_set1_ps(2.0f), fmax = _mm256_set1_ps(3.4028234663852886e38f);
    for (int64_t p0 = 0; p0 < width; p0 += 8) {
        __m256 acc[kQueryRows], acc2[kQueryRows];
        KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) acc[r] = acc2[r] = _mm256_setzero_ps();
        const int64_t left = a.count - p0;
        const unsigned valid = left >= 8 ? 0xffu : left > 0 ? (1u << left) - 1u : 0u;
        int64_t f = 0;
        bool dropped = false;
        for (int64_t s = 0; s <= ns && !dropped; ++s) {
            // Features [f, e) into the two chains (e even before the last stretch).
            const int64_t e = s < ns ? a.stage_end[s] : d;
            for (; f + 1 < e; f += 2) {
                const __m256 y0 = _mm256_loadu_ps(a.panel + f * width + p0);
                const __m256 y1 = _mm256_loadu_ps(a.panel + (f + 1) * width + p0);
                KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) {
                    acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(a.xq[r][f]), y0, acc[r]);
                    acc2[r] = _mm256_fmadd_ps(_mm256_set1_ps(a.xq[r][f + 1]), y1, acc2[r]);
                }
            }
            if (f < e) {
                const __m256 y0 = _mm256_loadu_ps(a.panel + f * width + p0);
                KNN_UNROLL for (int r = 0; r < kQueryRows; ++r)
                    acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(a.xq[r][f]), y0, acc[r]);
                ++f;
            }
            if (s == ns) break;
            const __m256 ys = _mm256_loadu_ps(a.ys + s * width + p0);
            unsigned keep = 0;
            KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) {
                const __m256 partial = _mm256_add_ps(_mm256_set1_ps(a.xs[r][s]), ys);
                const __m256 v = _mm256_fnmadd_ps(two, _mm256_add_ps(acc[r], acc2[r]), partial);
                const __m256 not_above = _mm256_cmp_ps(v, _mm256_set1_ps(a.thr[r]), _CMP_LE_OQ);
                keep |= static_cast<unsigned>(_mm256_movemask_ps(not_above));
            }
            dropped = (keep & valid) == 0;
        }
        if (dropped) continue;
        const __m256 yn = _mm256_loadu_ps(a.yn + p0);
        KNN_UNROLL for (int r = 0; r < kQueryRows; ++r) {
            const __m256 dot = _mm256_add_ps(acc[r], acc2[r]);
            const __m256 v = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(a.xn[r]), yn), _mm256_mul_ps(two, dot));
            _mm256_storeu_ps(a.out + r * width + p0, v);
            const __m256 skip = _mm256_and_ps(_mm256_cmp_ps(v, _mm256_set1_ps(a.thr[r]), _CMP_GT_OQ),
                                              _mm256_cmp_ps(v, fmax, _CMP_LE_OQ));
            unsigned keep = ~static_cast<unsigned>(_mm256_movemask_ps(skip)) & valid;
            while (keep != 0) {
                const int lane = tnx_wide::count_trailing_zeros32(keep);
                keep &= keep - 1;
                a.cand[r * width + a.n_cand[r]++] = static_cast<int32_t>(p0 + lane);
            }
        }
    }
#else
    for (int r = 0; r < kQueryRows; ++r)
        for (int64_t p = 0; p < width; ++p) a.out[r * width + p] = 0.0f;
    for (int64_t f = 0; f < d; ++f)
        for (int r = 0; r < kQueryRows; ++r) {
            const float x = a.xq[r][f];
            float* out = a.out + r * width;
            for (int64_t p = 0; p < width; ++p) out[p] = out[p] + x * a.panel[f * width + p];
        }
    for (int r = 0; r < kQueryRows; ++r)
        for (int64_t p = 0; p < width; ++p) {
            float& v = a.out[r * width + p];
            v = (a.xn[r] + a.yn[p]) - 2.0f * v;
            const bool skip = v > a.thr[r] && v <= 3.4028234663852886e38f;
            if (!skip && p < a.count) a.cand[r * width + a.n_cand[r]++] = static_cast<int32_t>(p);
        }
#endif
}

inline void block(const BlockArgs& a) {
    switch (a.kind) {
        case kSkPanels: block_kind<kSkPanels>(a); break;
        case kExact: block_kind<kExact>(a); break;
        default: block_kind<kTree>(a); break;
    }
}

}  // namespace KNN_ISA_NS
}  // namespace knn_block
}  // namespace tnx_pt
