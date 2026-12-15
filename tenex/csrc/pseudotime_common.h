// Numerical building blocks of tenex.pseudotime, shared by the CPU (C++) and
// GPU (CUDA) implementations.
//
// Every function reproduces, operation by operation, the floating-point
// computation of the reference implementation listed below, so that both
// devices return results bit-identical to the reference:
//
//   ddot_self        BLAS ddot of OpenBLAS (BSD-3-Clause), SkylakeX and
//                    Haswell kernels (kernel/x86_64/ddot*.c)
//   exact_sqdist     squared Euclidean distance of scikit-learn
//                    EuclideanArgKmin (BSD-3-Clause)
//   heap_push,       sklearn.utils._heap and sklearn.utils._sorting
//   simultaneous_sort
//   exp_f32,         expf and exp of Arm Optimized Routines (math/expf.c,
//   exp_f64          math/exp.c and their data tables, MIT), whose results
//                    equal those of the GNU C library (2.28 and later)
//   smooth_knn_row,  smooth_knn_dist and compute_membership_strengths of
//   membership       umap-learn (BSD-3-Clause)
//
// Third-party notices: the license texts of these sources are in
// THIRD_PARTY_NOTICES (top of the source distribution, installed as
// tenex/THIRD_PARTY_NOTICES) and in tenex/csrc/third_party/:
//   OpenBLAS                third_party/openblas/LICENSE
//   scikit-learn            third_party/scikit_learn/LICENSE
//   Arm Optimized Routines  third_party/arm_optimized_routines/LICENSE
//   umap-learn              third_party/umap_learn/LICENSE
//
// Each arithmetic operation is written with an explicit rounding (an
// intrinsic on the GPU, a plain operation compiled with -ffp-contract=off on
// the CPU) so that no compiler can fuse or reorder it.

#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define PT_HD __host__ __device__ __forceinline__
#define PT_HDR __host__ __device__ inline
#else
#define PT_HD inline
#define PT_HDR inline
#endif

namespace tnx_pt {

// ---------------------------------------------------------------------------
// IEEE-754 operations with a single rounding each
// ---------------------------------------------------------------------------

PT_HD double d_add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
PT_HD double d_sub(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
PT_HD double d_mul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
PT_HD double d_div(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
PT_HD double d_fma(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
PT_HD double d_sqrt(double a) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
PT_HD float f_add(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
PT_HD float f_sub(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
PT_HD float f_mul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
PT_HD float f_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
PT_HD float f_sqrt(float a) {
#if defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
PT_HD float d2f(double a) {
#if defined(__CUDA_ARCH__)
    return __double2float_rn(a);
#else
    return static_cast<float>(a);
#endif
}
PT_HD double u64_as_f64(uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d;
    std::memcpy(&d, &u, sizeof d);
    return d;
#endif
}
PT_HD uint64_t f64_as_u64(double d) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(d));
#else
    uint64_t u;
    std::memcpy(&u, &d, sizeof u);
    return u;
#endif
}
PT_HD uint32_t f32_as_u32(float f) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__float_as_uint(f));
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

PT_HD float f_inf() { return __builtin_huge_valf(); }
PT_HD double d_inf() { return __builtin_huge_val(); }

// ---------------------------------------------------------------------------
// OpenBLAS ddot of a row with itself
// ---------------------------------------------------------------------------
//
// kernel 0: SkylakeX (AVX-512, also Cooperlake and SapphireRapids)
// kernel 1: Haswell (AVX2 + FMA, also Zen)
// The accumulators use fused multiply-adds as the OpenBLAS kernels do. For
// rows of float32 values every product is exact in float64, so the result
// does not depend on whether the multiply-adds are fused.
template <typename T>
PT_HD double ddot_self(const T* a, int64_t d, int kernel, int tail = 0) {
    double dot = 0.0;
    const int64_t n1 = d & -16;
    if (n1) {
        if (kernel == 0) {
            double acc8[4][8];
            for (int q = 0; q < 4; ++q)
                for (int l = 0; l < 8; ++l) acc8[q][l] = 0.0;
            const int64_t n32 = n1 & ~int64_t(31);
            int64_t i = 0;
            for (; i < n32; i += 32)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 8; ++l) {
                        const double x = static_cast<double>(a[i + 8 * q + l]);
                        acc8[q][l] = d_fma(x, x, acc8[q][l]);
                    }
            double acc[4][4];
            for (int q = 0; q < 4; ++q)
                for (int l = 0; l < 4; ++l) acc[q][l] = d_add(acc8[q][l], acc8[q][l + 4]);
            for (; i < n1; i += 16)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 4; ++l) {
                        const double x = static_cast<double>(a[i + 4 * q + l]);
                        acc[q][l] = d_fma(x, x, acc[q][l]);
                    }
            double s4[4];
            for (int l = 0; l < 4; ++l)
                s4[l] = d_add(d_add(d_add(acc[0][l], acc[1][l]), acc[2][l]), acc[3][l]);
            dot = d_add(d_add(s4[0], s4[2]), d_add(s4[1], s4[3]));
        } else {
            double acc[4][4];
            for (int q = 0; q < 4; ++q)
                for (int l = 0; l < 4; ++l) acc[q][l] = 0.0;
            for (int64_t i = 0; i < n1; i += 16)
                for (int q = 0; q < 4; ++q)
                    for (int l = 0; l < 4; ++l) {
                        const double x = static_cast<double>(a[i + 4 * q + l]);
                        acc[q][l] = d_fma(x, x, acc[q][l]);
                    }
            double f[4][2];
            for (int q = 0; q < 4; ++q) {
                f[q][0] = d_add(acc[q][0], acc[q][2]);
                f[q][1] = d_add(acc[q][1], acc[q][3]);
            }
            double h[2];
            for (int l = 0; l < 2; ++l) h[l] = d_add(d_add(f[0][l], f[1][l]), d_add(f[2][l], f[3][l]));
            dot = d_add(h[0], h[1]);
        }
    }
    // tail: see openblas_dot_tail in pseudotime_numpy.h
    int64_t i = n1;
    if (tail == 2) {
        int64_t rem = d - i;
        if (rem >= 8) {
            const int64_t nb = rem >> 3;
            for (int64_t b = 0; b < nb; ++b, i += 8)
                for (int l = 0; l < 8; ++l) {
                    const double x = static_cast<double>(a[i + l]);
                    dot = d_add(dot, d_mul(x, x));
                }
            rem &= 7;
        }
        if (rem >= 4) {
            for (int l = 0; l < 4; ++l) {
                const double x = static_cast<double>(a[i + l]);
                dot = d_add(dot, d_mul(x, x));
            }
            i += 4;
        }
    }
    for (; i < d; ++i) {
        const double x = static_cast<double>(a[i]);
        dot = tail == 1 ? d_add(dot, d_mul(x, x)) : d_fma(x, x, dot);
    }
    return dot;
}

// Squared distance of scikit-learn: max(0, (|x|^2 + (-2 x.y)) + |y|^2), where
// the middle term is an element of a BLAS dgemm with alpha = -2 (accumulated
// in feature order).
template <typename T>
PT_HD double exact_sqdist(const T* x, const T* y, int64_t d, double xx, double yy) {
    double acc = 0.0;
    for (int64_t f = 0; f < d; ++f)
        acc = d_fma(static_cast<double>(x[f]), static_cast<double>(y[f]), acc);
    const double mid = d_mul(-2.0, acc);
    const double s = d_add(d_add(xx, mid), yy);
    return (0.0 > s) ? 0.0 : s;
}

// ---------------------------------------------------------------------------
// Position-dependent middle term of scikit-learn ArgKmin on OpenBLAS SkylakeX
// ---------------------------------------------------------------------------
// scikit-learn 1.9 splits the queries X and the points Y into chunks of
// min(n, chunk_size) rows and computes -2 X_c Y_c^T with
// _gemm(RowMajor, NoTrans, Trans), i.e. the Fortran call
// dgemm('T', 'N', M = |Y_c|, N = |X_c|, K = d, alpha = -2, beta = 0).
// OpenBLAS 0.3.31 (scipy_openblas, SkylakeX core, one thread) accumulates an
// element (Fortran row i = point position in Y_c, column j = query position
// in X_c) in one of these ways (OpenBLAS kernel/x86_64,
// dgemm_kernel_16x2_skylakex.c, dgemm_small_kernel_tn_skylakex.c,
// dgemm_small_kernel_permit_skylakex.c, driver/level3/level3.c):
//   * small kernel (K >= 32, M N <= 1200, M N K <= 1e6): eight lanes
//     l = k mod 8 of sequential FMAs (masked tail lanes add fma(0, 0, .)),
//     reduced ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)), or
//     ((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7)) when i and j are both in the
//     M mod 4 and N mod 4 tails; C = -2 * s
//   * packed 16x2 kernel: K panels of at most 384 (level3.c split), each a
//     sequential FMA chain and stored by C = fma(-2, s, C) from C = 0, except
//     when M > 192 for the last M mod 16 rows: rows of the 4-row group use
//     two k-interleaved accumulators and rows of the 2- and 1-row groups use
//     four ((a0+a1)+(a2+a3)), with the remaining K mod u terms added by FMA,
//     in the columns j < 12 floor(N / 12).
// The model was verified bit for bit against that library on 6.46e9 elements
// (K 1..64, M 1..256, N up to 256), larger K and chunks, and end to end with
// ArgKmin; it applies when TENEX detects the SkylakeX ddot family. Other
// OpenBLAS kernel families keep the sequential model of exact_sqdist.

struct SkGemmLayout {
    int64_t n;      // rows of X and of Y (the same matrix in the kNN graph)
    int64_t chunk;  // pairwise_dist_chunk_size of scikit-learn
    int family;     // OpenBLAS kernel family: 0 SkylakeX, 1 Haswell
};

PT_HD void sk_chunk_position(int64_t row, int64_t n, int64_t chunk, int64_t* size, int64_t* pos) {
    const int64_t cs = chunk < n ? chunk : n;
    const int64_t full = n / cs;
    const int64_t c = row / cs;
    *pos = row - c * cs;
    *size = c < full ? cs : n - full * cs;
}

template <typename T>
PT_HD double sk_dot_sequential(const T* x, const T* y, int64_t k0, int64_t k1) {
    double acc = 0.0;
    for (int64_t k = k0; k < k1; ++k)
        acc = d_fma(static_cast<double>(x[k]), static_cast<double>(y[k]), acc);
    return acc;
}

template <typename T>
PT_HD double sk_dot_split(const T* x, const T* y, int64_t k0, int64_t kl, int u) {
    const int64_t main = (kl / u) * u;
    if (main == 0) return sk_dot_sequential(x, y, k0, k0 + kl);
    double a[4] = {0.0, 0.0, 0.0, 0.0};
    for (int64_t k = 0; k < main; ++k)
        a[k % u] = d_fma(static_cast<double>(x[k0 + k]), static_cast<double>(y[k0 + k]), a[k % u]);
    double s = u == 2 ? d_add(a[0], a[1]) : d_add(d_add(a[0], a[1]), d_add(a[2], a[3]));
    for (int64_t k = main; k < kl; ++k)
        s = d_fma(static_cast<double>(x[k0 + k]), static_cast<double>(y[k0 + k]), s);
    return s;
}

// -2 x.y as the dgemm element at Fortran position (i, j) of an M x N block.
template <typename T>
PT_HD double sk_middle_term_skylakex(const T* x, const T* y, int64_t d, int64_t M, int64_t N,
                                     int64_t i, int64_t j) {
    if (d == 0) return 0.0;
    const bool small = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(d) <= 1.0e6 &&
                       M * N <= 1200 && d >= 32;
    if (small) {
        double lane[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const int64_t k8 = d & ~static_cast<int64_t>(7);
        for (int64_t k = 0; k < k8; ++k)
            lane[k & 7] = d_fma(static_cast<double>(y[k]), static_cast<double>(x[k]), lane[k & 7]);
        if (d - k8) {
            for (int l = 0; l < 8; ++l) {
                const int64_t k = k8 + l;
                lane[l] = k < d ? d_fma(static_cast<double>(y[k]), static_cast<double>(x[k]), lane[l])
                                : d_fma(0.0, 0.0, lane[l]);
            }
        }
        const bool tail = i >= (M & ~static_cast<int64_t>(3)) && j >= (N & ~static_cast<int64_t>(3));
        const double s = tail
            ? d_add(d_add(d_add(lane[0], lane[4]), d_add(lane[2], lane[6])),
                    d_add(d_add(lane[1], lane[5]), d_add(lane[3], lane[7])))
            : d_add(d_add(d_add(lane[0], lane[1]), d_add(lane[2], lane[3])),
                    d_add(d_add(lane[4], lane[5]), d_add(lane[6], lane[7])));
        return d_mul(-2.0, s);
    }
    int split = 0;  // 0 sequential, 2 or 4 interleaved accumulators
    if (M > 192 && j < 12 * (N / 12)) {
        const int64_t r = M % 16;
        int64_t off = i - (M - r);
        if (off >= 0) {
            int kind = 0;
            for (int w = 8; w >= 1; w >>= 1) {
                if (r & w) {
                    if (off < w) {
                        kind = w;
                        break;
                    }
                    off -= w;
                }
            }
            split = kind == 4 ? 2 : ((kind == 2 || kind == 1) ? 4 : 0);
        }
    }
    double c = 0.0;
    int64_t ls = 0;
    while (ls < d) {
        int64_t kl = d - ls;
        if (kl >= 768) kl = 384;
        else if (kl > 384) kl = ((kl / 2 + 15) / 16) * 16;
        const double s = split == 0 ? sk_dot_sequential(x, y, ls, ls + kl) : sk_dot_split(x, y, ls, kl, split);
        c = d_fma(-2.0, s, c);
        ls += kl;
    }
    return c;
}

// Squared distance of scikit-learn ArgKmin for query row q and point row c.
template <typename T>
PT_HD double sk_sqdist(const T* x, const T* y, int64_t d, double xx, double yy, int64_t q, int64_t c,
                       const SkGemmLayout& layout) {
    if (layout.family != 0 || layout.chunk < 1) return exact_sqdist(x, y, d, xx, yy);
    int64_t N, j, M, i;
    sk_chunk_position(q, layout.n, layout.chunk, &N, &j);
    sk_chunk_position(c, layout.n, layout.chunk, &M, &i);
    const double mid = sk_middle_term_skylakex(x, y, d, M, N, i, j);
    const double s = d_add(d_add(xx, mid), yy);
    return (0.0 > s) ? 0.0 : s;
}

// Reduced distance of the scikit-learn trees (KDTree, BallTree; Euclidean):
// the squared differences summed in feature order, as EuclideanDistance64.rdist
// computes it (no fused multiply-add).
template <typename T>
PT_HD double kd_rdist(const T* x, const T* y, int64_t d) {
    double acc = 0.0;
    for (int64_t f = 0; f < d; ++f) {
        const double t = d_sub(static_cast<double>(x[f]), static_cast<double>(y[f]));
        acc = d_add(acc, d_mul(t, t));
    }
    return acc;
}

// metric 0: brute force of scikit-learn (exact_sqdist), metric 1: trees (kd_rdist)
template <typename T>
PT_HD double pair_value(int metric, const T* x, const T* y, int64_t d, double xx, double yy) {
    return metric == 0 ? exact_sqdist(x, y, d, xx, yy) : kd_rdist(x, y, d);
}

// pair_value with the scikit-learn chunk position of query q and point c
template <typename T>
PT_HD double pair_value_sk(int metric, const T* x, const T* y, int64_t d, double xx, double yy,
                           int64_t q, int64_t c, const SkGemmLayout& layout) {
    return metric == 0 ? sk_sqdist(x, y, d, xx, yy, q, c, layout) : kd_rdist(x, y, d);
}

// The distance scikit-learn returns, cast to float32 as umap-learn does.
// float32 input: sqrt of the float32 squared distance in float32.
// float64 input: sqrt in float64, then rounded to float32.
PT_HD float sklearn_distance_f32(double d2, bool input_is_f32) {
    if (input_is_f32) return f_sqrt(d2f(d2));
    return d2f(d_sqrt(d2));
}

// (value, index) ordering used to rank candidates: by value, then by index.
PT_HD bool lex_less(double a, int64_t ia, double b, int64_t ib) {
    return a < b || (a == b && ia < ib);
}

// ---------------------------------------------------------------------------
// scikit-learn heap and sort (sklearn.utils._heap, sklearn.utils._sorting)
// ---------------------------------------------------------------------------

PT_HD void heap_push(double* values, int64_t* indices, int64_t size, double val, int64_t val_idx) {
    if (val >= values[0]) return;
    values[0] = val;
    indices[0] = val_idx;
    int64_t current = 0;
    while (true) {
        const int64_t left = 2 * current + 1;
        const int64_t right = left + 1;
        int64_t swap_idx;
        if (left >= size) {
            break;
        } else if (right >= size) {
            if (values[left] > val) swap_idx = left;
            else break;
        } else if (values[left] >= values[right]) {
            if (val < values[left]) swap_idx = left;
            else break;
        } else {
            if (val < values[right]) swap_idx = right;
            else break;
        }
        values[current] = values[swap_idx];
        indices[current] = indices[swap_idx];
        current = swap_idx;
    }
    values[current] = val;
    indices[current] = val_idx;
}

PT_HD void sk_swap(double* v, int64_t* ix, int64_t i, int64_t j) {
    const double tv = v[i];
    v[i] = v[j];
    v[j] = tv;
    const int64_t ti = ix[i];
    ix[i] = ix[j];
    ix[j] = ti;
}

PT_HD double sk_inplace_median3(double* v, int64_t* ix, int64_t n) {
    const int64_t pivot_idx = n / 2;
    if (v[0] > v[n - 1]) sk_swap(v, ix, 0, n - 1);
    if (v[n - 1] > v[pivot_idx]) {
        sk_swap(v, ix, n - 1, pivot_idx);
        if (v[0] > v[n - 1]) sk_swap(v, ix, 0, n - 1);
    }
    return v[n - 1];
}

PT_HD void sk_insertion_sort(double* v, int64_t* ix, int64_t n) {
    for (int64_t i = 1; i < n; ++i) {
        const double tv = v[i];
        const int64_t ti = ix[i];
        int64_t j = i;
        while (j > 0 && v[j - 1] > tv) {
            v[j] = v[j - 1];
            ix[j] = ix[j - 1];
            --j;
        }
        v[j] = tv;
        ix[j] = ti;
    }
}

PT_HD void sk_sift_down(double* v, int64_t* ix, int64_t start, int64_t end) {
    int64_t root = start;
    while (true) {
        const int64_t child = root * 2 + 1;
        int64_t maxind = root;
        if (child < end && v[maxind] < v[child]) maxind = child;
        if (child + 1 < end && v[maxind] < v[child + 1]) maxind = child + 1;
        if (maxind == root) break;
        sk_swap(v, ix, root, maxind);
        root = maxind;
    }
}

PT_HD void sk_heapsort(double* v, int64_t* ix, int64_t n) {
    int64_t start = (n - 2) / 2;
    int64_t end = n;
    while (true) {
        sk_sift_down(v, ix, start, end);
        if (start == 0) break;
        --start;
    }
    end = n - 1;
    while (end > 0) {
        sk_swap(v, ix, 0, end);
        sk_sift_down(v, ix, 0, end);
        end = end - 1;
    }
}

// introsort_2way, with an explicit stack instead of the recursion on the left
// part (same order of operations: the left part is sorted completely before
// the loop continues with the right part).
PT_HD void sk_introsort_2way(double* values, int64_t* indices, int64_t n, int64_t maxd) {
    struct Frame { double* v; int64_t* ix; int64_t n; int64_t maxd; int stage; int64_t pivot; };
    Frame stack[64];
    int top = 0;
    stack[0] = {values, indices, n, maxd, 0, 0};
    while (top >= 0) {
        Frame& f = stack[top];
        if (f.stage == 1) {
            // returning from the recursive call on the left part
            f.v += f.pivot + 1;
            f.ix += f.pivot + 1;
            f.n -= f.pivot + 1;
            f.stage = 0;
        }
        if (f.n > 15) {
            if (f.maxd <= 0) {
                sk_heapsort(f.v, f.ix, f.n);
                --top;
                continue;
            }
            f.maxd -= 1;
            const double pivot = sk_inplace_median3(f.v, f.ix, f.n);
            int64_t i = 1;
            int64_t j = f.n - 2;
            while (true) {
                while (i <= j && f.v[i] < pivot) ++i;
                while (i <= j && f.v[j] > pivot) --j;
                if (i >= j) break;
                sk_swap(f.v, f.ix, i, j);
                ++i;
                --j;
            }
            const int64_t pivot_idx = i;
            sk_swap(f.v, f.ix, pivot_idx, f.n - 1);
            f.pivot = pivot_idx;
            f.stage = 1;
            stack[top + 1] = {f.v, f.ix, pivot_idx, f.maxd, 0, 0};
            ++top;
            continue;
        }
        sk_insertion_sort(f.v, f.ix, f.n);
        --top;
    }
}

PT_HD int64_t sk_log2_floor(int64_t n) {
    // <intp_t>log2(n) for n >= 1 (truncation of the double log2)
    int64_t r = 0;
    while ((int64_t(1) << (r + 1)) <= n) ++r;
    return r;
}

// simultaneous_sort of scikit-learn < 1.9: a quicksort with a median-of-3
// pivot and Lomuto partition. The two recursive calls sort disjoint parts,
// so an explicit stack visits them in either order with the same result.
PT_HD void sk_legacy_sort(double* values, int64_t* indices, int64_t n) {
    struct Part { int64_t off, size; };
    Part stack[128];
    int top = 0;
    stack[0] = {0, n};
    while (top >= 0) {
        const Part p = stack[top--];
        double* v = values + p.off;
        int64_t* ix = indices + p.off;
        const int64_t size = p.size;
        if (size <= 1) continue;
        if (size == 2) {
            if (v[0] > v[1]) sk_swap(v, ix, 0, 1);
            continue;
        }
        if (size == 3) {
            if (v[0] > v[1]) sk_swap(v, ix, 0, 1);
            if (v[1] > v[2]) {
                sk_swap(v, ix, 1, 2);
                if (v[0] > v[1]) sk_swap(v, ix, 0, 1);
            }
            continue;
        }
        int64_t pivot_idx = size / 2;
        if (v[0] > v[size - 1]) sk_swap(v, ix, 0, size - 1);
        if (v[size - 1] > v[pivot_idx]) {
            sk_swap(v, ix, size - 1, pivot_idx);
            if (v[0] > v[size - 1]) sk_swap(v, ix, 0, size - 1);
        }
        const double pivot_val = v[size - 1];
        int64_t store_idx = 0;
        for (int64_t i = 0; i < size - 1; ++i)
            if (v[i] < pivot_val) {
                sk_swap(v, ix, i, store_idx);
                ++store_idx;
            }
        sk_swap(v, ix, store_idx, size - 1);
        pivot_idx = store_idx;
        if (pivot_idx > 1) stack[++top] = {p.off, pivot_idx};
        if (pivot_idx + 2 < size) stack[++top] = {p.off + pivot_idx + 1, size - pivot_idx - 1};
    }
}

// variant 1: introsort of scikit-learn >= 1.9, variant 0: quicksort of scikit-learn < 1.9
PT_HD void simultaneous_sort(double* values, int64_t* indices, int64_t n, int variant = 1) {
    if (n == 0) return;
    if (variant == 0) {
        sk_legacy_sort(values, indices, n);
        return;
    }
    const int64_t maxd = 2 * sk_log2_floor(n);
    sk_introsort_2way(values, indices, n, maxd);
}

// ---------------------------------------------------------------------------
// expf and exp of Arm Optimized Routines
// ---------------------------------------------------------------------------
//
// exp_f32, exp_f64, exp_specialcase and the tables PT_EXP2F_TAB_* and
// PT_EXP_TAB_* follow Arm Optimized Routines, commit
// 59afb6fed4275e2fc249df49fce43ee5e75af178 (https://github.com/ARM-software/
// optimized-routines): math/expf.c with math/exp2f_data.c, and math/exp.c with
// math/exp_data.c. The tables are generated from those data files. On systems
// with the GNU C library 2.28 or later the results equal those of the expf and
// exp of the process.
//
// Arm Optimized Routines is distributed under "MIT OR Apache-2.0 WITH
// LLVM-exception". TENEX uses it under the MIT License:
//
//   Copyright (c) 1999-2022, Arm Limited.
//   (math/expf.c: Copyright (c) 2017-2025, Arm Limited.
//    math/exp2f_data.c: Copyright (c) 2017-2018, Arm Limited.
//    math/exp.c: Copyright (c) 2018-2025, Arm Limited.
//    math/exp_data.c: Copyright (c) 2018-2023, Arm Limited.)
//
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the
//   "Software"), to deal in the Software without restriction, including
//   without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software, and to permit
//   persons to whom the Software is furnished to do so, subject to the
//   following conditions:
//
//   The above copyright notice and this permission notice shall be included
//   in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
//   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
//   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
//   USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The full upstream license file is third_party/arm_optimized_routines/LICENSE.

// ---------------------------------------------------------------------------
// expf (single precision): math/expf.c, EXP2F_TABLE_BITS = 5
// ---------------------------------------------------------------------------

// BEGIN GENERATED TABLE exp2f
// Generated from Arm Optimized Routines 59afb6f math/exp2f_data.c:
// __exp2f_data.tab, EXP2F_TABLE_BITS = 5 (N = 32).
// math/exp2f_data.c sha256 b8974df5886979f7bdd0fd83b0b7453786b9f715d36e593174ab94f0f9438d71
// Copyright (c) 2017-2018, Arm Limited. Used under the MIT License (see above).
// Do not edit by hand.
#if defined(__CUDACC__)
__constant__ uint64_t PT_EXP2F_TAB_DEV[32] = {
#else
static const uint64_t PT_EXP2F_TAB_HOST[32] = {
#endif
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};

#if defined(__CUDACC__)
// The host side of a .cu file needs its own copy of the table.
static const uint64_t PT_EXP2F_TAB_HOST[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};
#endif
// END GENERATED TABLE exp2f

PT_HD uint64_t exp2f_tab(uint64_t i) {
#if defined(__CUDA_ARCH__)
    return PT_EXP2F_TAB_DEV[i];
#else
    return PT_EXP2F_TAB_HOST[i];
#endif
}

// expf of math/expf.c (EXP2F_POLY_ORDER = 3, no TOINT_INTRINSICS). The
// constants are those of math/exp2f_data.c for N = 32 (shift, invln2_scaled,
// poly_scaled) and the overflow and underflow bounds of math/expf.c.
// fused = true evaluates each multiply-add of the algorithm as one fused
// operation, as a compiler does when it builds the routine for CPUs with FMA.
// Its results equal those of the expf of the GNU C library on x86-64 CPUs with
// FMA (Haswell and later) and on AArch64. fused = false evaluates every product
// and sum separately, as the build for CPUs without FMA does. The two differ
// for 2 of the 2^32 inputs.
PT_HD float exp_f32(float x, bool fused) {
    const uint32_t ux = f32_as_u32(x);
    const uint32_t abstop = (ux >> 20) & 0x7ff;
    if (abstop >= 0x42b) {                                    // |x| >= 88 or nan
        if (ux == 0xff800000u) return 0.0f;                   // -inf
        if (abstop >= 0x7f8) return f_add(x, x);              // inf or nan
        if (x > 0x1.62e42ep6f) return f_inf();                // overflow
        if (x < -0x1.9fe368p6f) return 0.0f;                  // underflow
    }
    const double SHIFT = 0x1.8p+52;
    const double INVLN2N = 0x1.71547652b82fep+0 * 32;
    const double C0 = 0x1.c6af84b912394p-5 / (32.0 * 32.0 * 32.0);
    const double C1 = 0x1.ebfce50fac4f3p-3 / (32.0 * 32.0);
    const double C2 = 0x1.62e42ff0c52d6p-1 / 32.0;
    const double xd = static_cast<double>(x);
    double kd, r;
    uint64_t ki;
    if (fused) {
        kd = d_fma(INVLN2N, xd, SHIFT);
        ki = f64_as_u64(kd);
        kd = d_sub(kd, SHIFT);
        r = d_fma(INVLN2N, xd, -kd);
    } else {
        const double z = d_mul(INVLN2N, xd);
        kd = d_add(z, SHIFT);
        ki = f64_as_u64(kd);
        kd = d_sub(kd, SHIFT);
        r = d_sub(z, kd);
    }
    uint64_t t = exp2f_tab(ki % 32);
    t += ki << 47;
    const double s = u64_as_f64(t);
    double z, y;
    const double r2 = d_mul(r, r);
    if (fused) {
        z = d_fma(C0, r, C1);
        y = d_fma(C2, r, 1.0);
        y = d_fma(z, r2, y);
    } else {
        z = d_add(d_mul(C0, r), C1);
        y = d_add(d_mul(C2, r), 1.0);
        y = d_add(d_mul(z, r2), y);
    }
    y = d_mul(y, s);
    return d2f(y);
}

// ---------------------------------------------------------------------------
// exp (double precision): math/exp.c, EXP_TABLE_BITS = 7
// ---------------------------------------------------------------------------
//
// math/exp.c and math/exp_data.c of Arm Optimized Routines (license above)
// with EXP_TABLE_BITS = 7 (N = 128 table entries), EXP_POLY_ORDER = 5 and
// EXP_POLY_WIDE = 0: a degree-5 polynomial and the special cases of the
// subnormal and overflow ranges.

// BEGIN GENERATED TABLE exp
// Generated from Arm Optimized Routines 59afb6f math/exp_data.c:
// __exp_data.tab, EXP_TABLE_BITS = 7 (N = 128).
// math/exp_data.c sha256 a5e84677e7693c7d22195f86faac5fdc6f92bff7ea2e54c0e7888203a78ffc24
// Copyright (c) 2018-2023, Arm Limited. Used under the MIT License (see above).
// Do not edit by hand.
#if defined(__CUDACC__)
__constant__ uint64_t PT_EXP_TAB_DEV[256] = {
#else
static const uint64_t PT_EXP_TAB_HOST[256] = {
#endif
    0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x3c9b3b4f1a88bf6eULL, 0x3feff63da9fb3335ULL,
    0xbc7160139cd8dc5dULL, 0x3fefec9a3e778061ULL, 0xbc905e7a108766d1ULL, 0x3fefe315e86e7f85ULL,
    0x3c8cd2523567f613ULL, 0x3fefd9b0d3158574ULL, 0xbc8bce8023f98efaULL, 0x3fefd06b29ddf6deULL,
    0x3c60f74e61e6c861ULL, 0x3fefc74518759bc8ULL, 0x3c90a3e45b33d399ULL, 0x3fefbe3ecac6f383ULL,
    0x3c979aa65d837b6dULL, 0x3fefb5586cf9890fULL, 0x3c8eb51a92fdeffcULL, 0x3fefac922b7247f7ULL,
    0x3c3ebe3d702f9cd1ULL, 0x3fefa3ec32d3d1a2ULL, 0xbc6a033489906e0bULL, 0x3fef9b66affed31bULL,
    0xbc9556522a2fbd0eULL, 0x3fef9301d0125b51ULL, 0xbc5080ef8c4eea55ULL, 0x3fef8abdc06c31ccULL,
    0xbc91c923b9d5f416ULL, 0x3fef829aaea92de0ULL, 0x3c80d3e3e95c55afULL, 0x3fef7a98c8a58e51ULL,
    0xbc801b15eaa59348ULL, 0x3fef72b83c7d517bULL, 0xbc8f1ff055de323dULL, 0x3fef6af9388c8deaULL,
    0x3c8b898c3f1353bfULL, 0x3fef635beb6fcb75ULL, 0xbc96d99c7611eb26ULL, 0x3fef5be084045cd4ULL,
    0x3c9aecf73e3a2f60ULL, 0x3fef54873168b9aaULL, 0xbc8fe782cb86389dULL, 0x3fef4d5022fcd91dULL,
    0x3c8a6f4144a6c38dULL, 0x3fef463b88628cd6ULL, 0x3c807a05b0e4047dULL, 0x3fef3f49917ddc96ULL,
    0x3c968efde3a8a894ULL, 0x3fef387a6e756238ULL, 0x3c875e18f274487dULL, 0x3fef31ce4fb2a63fULL,
    0x3c80472b981fe7f2ULL, 0x3fef2b4565e27cddULL, 0xbc96b87b3f71085eULL, 0x3fef24dfe1f56381ULL,
    0x3c82f7e16d09ab31ULL, 0x3fef1e9df51fdee1ULL, 0xbc3d219b1a6fbffaULL, 0x3fef187fd0dad990ULL,
    0x3c8b3782720c0ab4ULL, 0x3fef1285a6e4030bULL, 0x3c6e149289cecb8fULL, 0x3fef0cafa93e2f56ULL,
    0x3c834d754db0abb6ULL, 0x3fef06fe0a31b715ULL, 0x3c864201e2ac744cULL, 0x3fef0170fc4cd831ULL,
    0x3c8fdd395dd3f84aULL, 0x3feefc08b26416ffULL, 0xbc86a3803b8e5b04ULL, 0x3feef6c55f929ff1ULL,
    0xbc924aedcc4b5068ULL, 0x3feef1a7373aa9cbULL, 0xbc9907f81b512d8eULL, 0x3feeecae6d05d866ULL,
    0xbc71d1e83e9436d2ULL, 0x3feee7db34e59ff7ULL, 0xbc991919b3ce1b15ULL, 0x3feee32dc313a8e5ULL,
    0x3c859f48a72a4c6dULL, 0x3feedea64c123422ULL, 0xbc9312607a28698aULL, 0x3feeda4504ac801cULL,
    0xbc58a78f4817895bULL, 0x3feed60a21f72e2aULL, 0xbc7c2c9b67499a1bULL, 0x3feed1f5d950a897ULL,
    0x3c4363ed60c2ac11ULL, 0x3feece086061892dULL, 0x3c9666093b0664efULL, 0x3feeca41ed1d0057ULL,
    0x3c6ecce1daa10379ULL, 0x3feec6a2b5c13cd0ULL, 0x3c93ff8e3f0f1230ULL, 0x3feec32af0d7d3deULL,
    0x3c7690cebb7aafb0ULL, 0x3feebfdad5362a27ULL, 0x3c931dbdeb54e077ULL, 0x3feebcb299fddd0dULL,
    0xbc8f94340071a38eULL, 0x3feeb9b2769d2ca7ULL, 0xbc87deccdc93a349ULL, 0x3feeb6daa2cf6642ULL,
    0xbc78dec6bd0f385fULL, 0x3feeb42b569d4f82ULL, 0xbc861246ec7b5cf6ULL, 0x3feeb1a4ca5d920fULL,
    0x3c93350518fdd78eULL, 0x3feeaf4736b527daULL, 0x3c7b98b72f8a9b05ULL, 0x3feead12d497c7fdULL,
    0x3c9063e1e21c5409ULL, 0x3feeab07dd485429ULL, 0x3c34c7855019c6eaULL, 0x3feea9268a5946b7ULL,
    0x3c9432e62b64c035ULL, 0x3feea76f15ad2148ULL, 0xbc8ce44a6199769fULL, 0x3feea5e1b976dc09ULL,
    0xbc8c33c53bef4da8ULL, 0x3feea47eb03a5585ULL, 0xbc845378892be9aeULL, 0x3feea34634ccc320ULL,
    0xbc93cedd78565858ULL, 0x3feea23882552225ULL, 0x3c5710aa807e1964ULL, 0x3feea155d44ca973ULL,
    0xbc93b3efbf5e2228ULL, 0x3feea09e667f3bcdULL, 0xbc6a12ad8734b982ULL, 0x3feea012750bdabfULL,
    0xbc6367efb86da9eeULL, 0x3fee9fb23c651a2fULL, 0xbc80dc3d54e08851ULL, 0x3fee9f7df9519484ULL,
    0xbc781f647e5a3ecfULL, 0x3fee9f75e8ec5f74ULL, 0xbc86ee4ac08b7db0ULL, 0x3fee9f9a48a58174ULL,
    0xbc8619321e55e68aULL, 0x3fee9feb564267c9ULL, 0x3c909ccb5e09d4d3ULL, 0x3feea0694fde5d3fULL,
    0xbc7b32dcb94da51dULL, 0x3feea11473eb0187ULL, 0x3c94ecfd5467c06bULL, 0x3feea1ed0130c132ULL,
    0x3c65ebe1abd66c55ULL, 0x3feea2f336cf4e62ULL, 0xbc88a1c52fb3cf42ULL, 0x3feea427543e1a12ULL,
    0xbc9369b6f13b3734ULL, 0x3feea589994cce13ULL, 0xbc805e843a19ff1eULL, 0x3feea71a4623c7adULL,
    0xbc94d450d872576eULL, 0x3feea8d99b4492edULL, 0x3c90ad675b0e8a00ULL, 0x3feeaac7d98a6699ULL,
    0x3c8db72fc1f0eab4ULL, 0x3feeace5422aa0dbULL, 0xbc65b6609cc5e7ffULL, 0x3feeaf3216b5448cULL,
    0x3c7bf68359f35f44ULL, 0x3feeb1ae99157736ULL, 0xbc93091fa71e3d83ULL, 0x3feeb45b0b91ffc6ULL,
    0xbc5da9b88b6c1e29ULL, 0x3feeb737b0cdc5e5ULL, 0xbc6c23f97c90b959ULL, 0x3feeba44cbc8520fULL,
    0xbc92434322f4f9aaULL, 0x3feebd829fde4e50ULL, 0xbc85ca6cd7668e4bULL, 0x3feec0f170ca07baULL,
    0x3c71affc2b91ce27ULL, 0x3feec49182a3f090ULL, 0x3c6dd235e10a73bbULL, 0x3feec86319e32323ULL,
    0xbc87c50422622263ULL, 0x3feecc667b5de565ULL, 0x3c8b1c86e3e231d5ULL, 0x3feed09bec4a2d33ULL,
    0xbc91bbd1d3bcbb15ULL, 0x3feed503b23e255dULL, 0x3c90cc319cee31d2ULL, 0x3feed99e1330b358ULL,
    0x3c8469846e735ab3ULL, 0x3feede6b5579fdbfULL, 0xbc82dfcd978e9db4ULL, 0x3feee36bbfd3f37aULL,
    0x3c8c1a7792cb3387ULL, 0x3feee89f995ad3adULL, 0xbc907b8f4ad1d9faULL, 0x3feeee07298db666ULL,
    0xbc55c3d956dcaebaULL, 0x3feef3a2b84f15fbULL, 0xbc90a40e3da6f640ULL, 0x3feef9728de5593aULL,
    0xbc68d6f438ad9334ULL, 0x3feeff76f2fb5e47ULL, 0xbc91eee26b588a35ULL, 0x3fef05b030a1064aULL,
    0x3c74ffd70a5fddcdULL, 0x3fef0c1e904bc1d2ULL, 0xbc91bdfbfa9298acULL, 0x3fef12c25bd71e09ULL,
    0x3c736eae30af0cb3ULL, 0x3fef199bdd85529cULL, 0x3c8ee3325c9ffd94ULL, 0x3fef20ab5fffd07aULL,
    0x3c84e08fd10959acULL, 0x3fef27f12e57d14bULL, 0x3c63cdaf384e1a67ULL, 0x3fef2f6d9406e7b5ULL,
    0x3c676b2c6c921968ULL, 0x3fef3720dcef9069ULL, 0xbc808a1883ccb5d2ULL, 0x3fef3f0b555dc3faULL,
    0xbc8fad5d3ffffa6fULL, 0x3fef472d4a07897cULL, 0xbc900dae3875a949ULL, 0x3fef4f87080d89f2ULL,
    0x3c74a385a63d07a7ULL, 0x3fef5818dcfba487ULL, 0xbc82919e2040220fULL, 0x3fef60e316c98398ULL,
    0x3c8e5a50d5c192acULL, 0x3fef69e603db3285ULL, 0x3c843a59ac016b4bULL, 0x3fef7321f301b460ULL,
    0xbc82d52107b43e1fULL, 0x3fef7c97337b9b5fULL, 0xbc892ab93b470dc9ULL, 0x3fef864614f5a129ULL,
    0x3c74b604603a88d3ULL, 0x3fef902ee78b3ff6ULL, 0x3c83c5ec519d7271ULL, 0x3fef9a51fbc74c83ULL,
    0xbc8ff7128fd391f0ULL, 0x3fefa4afa2a490daULL, 0xbc8dae98e223747dULL, 0x3fefaf482d8e67f1ULL,
    0x3c8ec3bc41aa2008ULL, 0x3fefba1bee615a27ULL, 0x3c842b94c3a9eb32ULL, 0x3fefc52b376bba97ULL,
    0x3c8a64a931d185eeULL, 0x3fefd0765b6e4540ULL, 0xbc8e37bae43be3edULL, 0x3fefdbfdad9cbe14ULL,
    0x3c77893b4d91cd9dULL, 0x3fefe7c1819e90d8ULL, 0x3c5305c14160cc89ULL, 0x3feff3c22b8f71f1ULL,
};

#if defined(__CUDACC__)
// The host side of a .cu file needs its own copy of the table.
static const uint64_t PT_EXP_TAB_HOST[256] = {
    0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x3c9b3b4f1a88bf6eULL, 0x3feff63da9fb3335ULL,
    0xbc7160139cd8dc5dULL, 0x3fefec9a3e778061ULL, 0xbc905e7a108766d1ULL, 0x3fefe315e86e7f85ULL,
    0x3c8cd2523567f613ULL, 0x3fefd9b0d3158574ULL, 0xbc8bce8023f98efaULL, 0x3fefd06b29ddf6deULL,
    0x3c60f74e61e6c861ULL, 0x3fefc74518759bc8ULL, 0x3c90a3e45b33d399ULL, 0x3fefbe3ecac6f383ULL,
    0x3c979aa65d837b6dULL, 0x3fefb5586cf9890fULL, 0x3c8eb51a92fdeffcULL, 0x3fefac922b7247f7ULL,
    0x3c3ebe3d702f9cd1ULL, 0x3fefa3ec32d3d1a2ULL, 0xbc6a033489906e0bULL, 0x3fef9b66affed31bULL,
    0xbc9556522a2fbd0eULL, 0x3fef9301d0125b51ULL, 0xbc5080ef8c4eea55ULL, 0x3fef8abdc06c31ccULL,
    0xbc91c923b9d5f416ULL, 0x3fef829aaea92de0ULL, 0x3c80d3e3e95c55afULL, 0x3fef7a98c8a58e51ULL,
    0xbc801b15eaa59348ULL, 0x3fef72b83c7d517bULL, 0xbc8f1ff055de323dULL, 0x3fef6af9388c8deaULL,
    0x3c8b898c3f1353bfULL, 0x3fef635beb6fcb75ULL, 0xbc96d99c7611eb26ULL, 0x3fef5be084045cd4ULL,
    0x3c9aecf73e3a2f60ULL, 0x3fef54873168b9aaULL, 0xbc8fe782cb86389dULL, 0x3fef4d5022fcd91dULL,
    0x3c8a6f4144a6c38dULL, 0x3fef463b88628cd6ULL, 0x3c807a05b0e4047dULL, 0x3fef3f49917ddc96ULL,
    0x3c968efde3a8a894ULL, 0x3fef387a6e756238ULL, 0x3c875e18f274487dULL, 0x3fef31ce4fb2a63fULL,
    0x3c80472b981fe7f2ULL, 0x3fef2b4565e27cddULL, 0xbc96b87b3f71085eULL, 0x3fef24dfe1f56381ULL,
    0x3c82f7e16d09ab31ULL, 0x3fef1e9df51fdee1ULL, 0xbc3d219b1a6fbffaULL, 0x3fef187fd0dad990ULL,
    0x3c8b3782720c0ab4ULL, 0x3fef1285a6e4030bULL, 0x3c6e149289cecb8fULL, 0x3fef0cafa93e2f56ULL,
    0x3c834d754db0abb6ULL, 0x3fef06fe0a31b715ULL, 0x3c864201e2ac744cULL, 0x3fef0170fc4cd831ULL,
    0x3c8fdd395dd3f84aULL, 0x3feefc08b26416ffULL, 0xbc86a3803b8e5b04ULL, 0x3feef6c55f929ff1ULL,
    0xbc924aedcc4b5068ULL, 0x3feef1a7373aa9cbULL, 0xbc9907f81b512d8eULL, 0x3feeecae6d05d866ULL,
    0xbc71d1e83e9436d2ULL, 0x3feee7db34e59ff7ULL, 0xbc991919b3ce1b15ULL, 0x3feee32dc313a8e5ULL,
    0x3c859f48a72a4c6dULL, 0x3feedea64c123422ULL, 0xbc9312607a28698aULL, 0x3feeda4504ac801cULL,
    0xbc58a78f4817895bULL, 0x3feed60a21f72e2aULL, 0xbc7c2c9b67499a1bULL, 0x3feed1f5d950a897ULL,
    0x3c4363ed60c2ac11ULL, 0x3feece086061892dULL, 0x3c9666093b0664efULL, 0x3feeca41ed1d0057ULL,
    0x3c6ecce1daa10379ULL, 0x3feec6a2b5c13cd0ULL, 0x3c93ff8e3f0f1230ULL, 0x3feec32af0d7d3deULL,
    0x3c7690cebb7aafb0ULL, 0x3feebfdad5362a27ULL, 0x3c931dbdeb54e077ULL, 0x3feebcb299fddd0dULL,
    0xbc8f94340071a38eULL, 0x3feeb9b2769d2ca7ULL, 0xbc87deccdc93a349ULL, 0x3feeb6daa2cf6642ULL,
    0xbc78dec6bd0f385fULL, 0x3feeb42b569d4f82ULL, 0xbc861246ec7b5cf6ULL, 0x3feeb1a4ca5d920fULL,
    0x3c93350518fdd78eULL, 0x3feeaf4736b527daULL, 0x3c7b98b72f8a9b05ULL, 0x3feead12d497c7fdULL,
    0x3c9063e1e21c5409ULL, 0x3feeab07dd485429ULL, 0x3c34c7855019c6eaULL, 0x3feea9268a5946b7ULL,
    0x3c9432e62b64c035ULL, 0x3feea76f15ad2148ULL, 0xbc8ce44a6199769fULL, 0x3feea5e1b976dc09ULL,
    0xbc8c33c53bef4da8ULL, 0x3feea47eb03a5585ULL, 0xbc845378892be9aeULL, 0x3feea34634ccc320ULL,
    0xbc93cedd78565858ULL, 0x3feea23882552225ULL, 0x3c5710aa807e1964ULL, 0x3feea155d44ca973ULL,
    0xbc93b3efbf5e2228ULL, 0x3feea09e667f3bcdULL, 0xbc6a12ad8734b982ULL, 0x3feea012750bdabfULL,
    0xbc6367efb86da9eeULL, 0x3fee9fb23c651a2fULL, 0xbc80dc3d54e08851ULL, 0x3fee9f7df9519484ULL,
    0xbc781f647e5a3ecfULL, 0x3fee9f75e8ec5f74ULL, 0xbc86ee4ac08b7db0ULL, 0x3fee9f9a48a58174ULL,
    0xbc8619321e55e68aULL, 0x3fee9feb564267c9ULL, 0x3c909ccb5e09d4d3ULL, 0x3feea0694fde5d3fULL,
    0xbc7b32dcb94da51dULL, 0x3feea11473eb0187ULL, 0x3c94ecfd5467c06bULL, 0x3feea1ed0130c132ULL,
    0x3c65ebe1abd66c55ULL, 0x3feea2f336cf4e62ULL, 0xbc88a1c52fb3cf42ULL, 0x3feea427543e1a12ULL,
    0xbc9369b6f13b3734ULL, 0x3feea589994cce13ULL, 0xbc805e843a19ff1eULL, 0x3feea71a4623c7adULL,
    0xbc94d450d872576eULL, 0x3feea8d99b4492edULL, 0x3c90ad675b0e8a00ULL, 0x3feeaac7d98a6699ULL,
    0x3c8db72fc1f0eab4ULL, 0x3feeace5422aa0dbULL, 0xbc65b6609cc5e7ffULL, 0x3feeaf3216b5448cULL,
    0x3c7bf68359f35f44ULL, 0x3feeb1ae99157736ULL, 0xbc93091fa71e3d83ULL, 0x3feeb45b0b91ffc6ULL,
    0xbc5da9b88b6c1e29ULL, 0x3feeb737b0cdc5e5ULL, 0xbc6c23f97c90b959ULL, 0x3feeba44cbc8520fULL,
    0xbc92434322f4f9aaULL, 0x3feebd829fde4e50ULL, 0xbc85ca6cd7668e4bULL, 0x3feec0f170ca07baULL,
    0x3c71affc2b91ce27ULL, 0x3feec49182a3f090ULL, 0x3c6dd235e10a73bbULL, 0x3feec86319e32323ULL,
    0xbc87c50422622263ULL, 0x3feecc667b5de565ULL, 0x3c8b1c86e3e231d5ULL, 0x3feed09bec4a2d33ULL,
    0xbc91bbd1d3bcbb15ULL, 0x3feed503b23e255dULL, 0x3c90cc319cee31d2ULL, 0x3feed99e1330b358ULL,
    0x3c8469846e735ab3ULL, 0x3feede6b5579fdbfULL, 0xbc82dfcd978e9db4ULL, 0x3feee36bbfd3f37aULL,
    0x3c8c1a7792cb3387ULL, 0x3feee89f995ad3adULL, 0xbc907b8f4ad1d9faULL, 0x3feeee07298db666ULL,
    0xbc55c3d956dcaebaULL, 0x3feef3a2b84f15fbULL, 0xbc90a40e3da6f640ULL, 0x3feef9728de5593aULL,
    0xbc68d6f438ad9334ULL, 0x3feeff76f2fb5e47ULL, 0xbc91eee26b588a35ULL, 0x3fef05b030a1064aULL,
    0x3c74ffd70a5fddcdULL, 0x3fef0c1e904bc1d2ULL, 0xbc91bdfbfa9298acULL, 0x3fef12c25bd71e09ULL,
    0x3c736eae30af0cb3ULL, 0x3fef199bdd85529cULL, 0x3c8ee3325c9ffd94ULL, 0x3fef20ab5fffd07aULL,
    0x3c84e08fd10959acULL, 0x3fef27f12e57d14bULL, 0x3c63cdaf384e1a67ULL, 0x3fef2f6d9406e7b5ULL,
    0x3c676b2c6c921968ULL, 0x3fef3720dcef9069ULL, 0xbc808a1883ccb5d2ULL, 0x3fef3f0b555dc3faULL,
    0xbc8fad5d3ffffa6fULL, 0x3fef472d4a07897cULL, 0xbc900dae3875a949ULL, 0x3fef4f87080d89f2ULL,
    0x3c74a385a63d07a7ULL, 0x3fef5818dcfba487ULL, 0xbc82919e2040220fULL, 0x3fef60e316c98398ULL,
    0x3c8e5a50d5c192acULL, 0x3fef69e603db3285ULL, 0x3c843a59ac016b4bULL, 0x3fef7321f301b460ULL,
    0xbc82d52107b43e1fULL, 0x3fef7c97337b9b5fULL, 0xbc892ab93b470dc9ULL, 0x3fef864614f5a129ULL,
    0x3c74b604603a88d3ULL, 0x3fef902ee78b3ff6ULL, 0x3c83c5ec519d7271ULL, 0x3fef9a51fbc74c83ULL,
    0xbc8ff7128fd391f0ULL, 0x3fefa4afa2a490daULL, 0xbc8dae98e223747dULL, 0x3fefaf482d8e67f1ULL,
    0x3c8ec3bc41aa2008ULL, 0x3fefba1bee615a27ULL, 0x3c842b94c3a9eb32ULL, 0x3fefc52b376bba97ULL,
    0x3c8a64a931d185eeULL, 0x3fefd0765b6e4540ULL, 0xbc8e37bae43be3edULL, 0x3fefdbfdad9cbe14ULL,
    0x3c77893b4d91cd9dULL, 0x3fefe7c1819e90d8ULL, 0x3c5305c14160cc89ULL, 0x3feff3c22b8f71f1ULL,
};
#endif
// END GENERATED TABLE exp

PT_HD uint64_t exp_tab(uint64_t i) {
#if defined(__CUDA_ARCH__)
    return PT_EXP_TAB_DEV[i];
#else
    return PT_EXP_TAB_HOST[i];
#endif
}

// specialcase of math/exp.c: the result scale * (1 + tmp) when it may overflow
// or underflow.
PT_HD double exp_specialcase(double tmp, uint64_t sbits, uint64_t ki, bool fused) {
    if ((ki & 0x80000000) == 0) {
        // Positive k: the exponent field of sbits can exceed the binary64 range
        // by at most 460, so scale is built 2^1009 smaller and the result is
        // multiplied back by 2^1009.
        sbits -= 1009ULL << 52;
        const double scale = u64_as_f64(sbits);
        const double y = fused ? d_fma(scale, tmp, scale) : d_add(scale, d_mul(scale, tmp));
        return d_mul(0x1p1009, y);
    }
    // Negative k: the result can be subnormal. scale is built 2^1022 larger;
    // when y < 1 a compensated sum is formed first so that the final scaling
    // by 2^-1022 rounds only once. scale * tmp is also
    // used inside the branch below, in another basic block, so the compiler
    // keeps it a separate product in the FMA build as well.
    sbits += 1022ULL << 52;
    const double scale = u64_as_f64(sbits);
    const double st = d_mul(scale, tmp);
    double y = d_add(scale, st);
    if (y < 1.0) {
        double lo = d_add(d_sub(scale, y), st);
        const double hi = d_add(1.0, y);
        lo = d_add(d_add(d_sub(1.0, hi), y), lo);
        y = d_sub(d_add(hi, lo), 1.0);
        if (y == 0.0) y = 0.0;   // avoid -0.0
    }
    return d_mul(0x1p-1022, y);
}

// exp of math/exp.c. The constants are those of math/exp_data.c for N = 128
// (invln2N, shift, negln2hiN, negln2loN, the four last poly coefficients).
// fused: each multiply-add evaluated as one fused operation, as in the build
// for CPUs with FMA (see exp_f32).
PT_HD double exp_f64(double x, bool fused) {
    const double InvLn2N = 0x1.71547652b82fep0 * 128;
    const double Shift = 0x1.8p52;
    const double NegLn2hiN = -0x1.62e42fefa0000p-8;
    const double NegLn2loN = -0x1.cf79abc9e3b3ap-47;
    const double C2 = 0x1.ffffffffffdbdp-2;
    const double C3 = 0x1.555555555543cp-3;
    const double C4 = 0x1.55555cf172b91p-5;
    const double C5 = 0x1.1111167a4d017p-7;
    const uint64_t ux = f64_as_u64(x);
    uint32_t abstop = static_cast<uint32_t>(ux >> 52) & 0x7ff;
    if (abstop - 0x3c9u >= 0x408u - 0x3c9u) {                 // |x| < 2^-54 or |x| >= 512
        if (abstop - 0x3c9u >= 0x80000000u) return d_add(1.0, x);   // tiny x
        if (abstop >= 0x409u) {                               // |x| >= 1024
            if (ux == 0xfff0000000000000ULL) return 0.0;      // -inf
            if (abstop >= 0x7ffu) return d_add(1.0, x);       // inf or nan
            if (ux >> 63) return 0.0;                         // underflow
            return d_inf();                                   // overflow
        }
        abstop = 0;                                           // 512 <= |x| < 1024: exp_specialcase
    }
    double kd, r;
    uint64_t ki;
    if (fused) {
        kd = d_fma(InvLn2N, x, Shift);
        ki = f64_as_u64(kd);
        kd = d_sub(kd, Shift);
        r = d_fma(kd, NegLn2loN, d_fma(kd, NegLn2hiN, x));
    } else {
        const double z = d_mul(InvLn2N, x);
        kd = d_add(z, Shift);
        ki = f64_as_u64(kd);
        kd = d_sub(kd, Shift);
        r = d_add(d_add(x, d_mul(kd, NegLn2hiN)), d_mul(kd, NegLn2loN));
    }
    const uint64_t idx = 2 * (ki % 128);
    const uint64_t top = ki << 45;
    const double tail = u64_as_f64(exp_tab(idx));
    const uint64_t sbits = exp_tab(idx + 1) + top;
    const double r2 = d_mul(r, r);
    double tmp;
    if (fused) {
        tmp = d_fma(d_mul(r2, r2), d_fma(r, C5, C4), d_fma(r2, d_fma(r, C3, C2), d_add(tail, r)));
    } else {
        tmp = d_add(d_add(d_add(tail, r), d_mul(r2, d_add(C2, d_mul(r, C3)))),
                    d_mul(d_mul(r2, r2), d_add(C4, d_mul(r, C5))));
    }
    if (abstop == 0) return exp_specialcase(tmp, sbits, ki, fused);
    const double scale = u64_as_f64(sbits);
    return fused ? d_fma(scale, tmp, scale) : d_add(scale, d_mul(scale, tmp));
}

// ---------------------------------------------------------------------------
// umap-learn: smooth_knn_dist (one row) and compute_membership_strengths
// ---------------------------------------------------------------------------

constexpr double SMOOTH_K_TOLERANCE = 1e-5;
constexpr double MIN_K_DIST_SCALE = 1e-3;

// dist: the k distances of the row (sorted, as umap receives them).
// mean_all: np.mean of the whole distance matrix as numba computes it in a
// parallel function (see numba_parallel_mean in pseudotime.cpp).
PT_HD void smooth_knn_row(const float* dist, int64_t k, double target, int n_iter,
                          double local_connectivity, double mean_all, bool fused_exp,
                          float* sigma_out, float* rho_out) {
    float rho = 0.0f;
    // non_zero_dists = ith_distances[ith_distances > 0.0]
    int64_t n_nz = 0;
    for (int64_t j = 0; j < k; ++j)
        if (dist[j] > 0.0f) ++n_nz;
    auto nz_at = [&](int64_t pos) -> float {
        int64_t c = 0;
        for (int64_t j = 0; j < k; ++j)
            if (dist[j] > 0.0f) {
                if (c == pos) return dist[j];
                ++c;
            }
        return 0.0f;
    };
    if (static_cast<double>(n_nz) >= local_connectivity) {
        const int64_t index = static_cast<int64_t>(std::floor(local_connectivity));
        const double interpolation = local_connectivity - static_cast<double>(index);
        if (index > 0) {
            rho = nz_at(index - 1);
            if (interpolation > SMOOTH_K_TOLERANCE) {
                const float diff = f_sub(nz_at(index), nz_at(index - 1));
                rho = d2f(d_add(static_cast<double>(rho),
                                d_mul(interpolation, static_cast<double>(diff))));
            }
        } else {
            rho = d2f(d_mul(interpolation, static_cast<double>(nz_at(0))));
        }
    } else if (n_nz > 0) {
        float mx = nz_at(0);
        for (int64_t c = 1; c < n_nz; ++c) {
            const float v = nz_at(c);
            if (v > mx) mx = v;
        }
        rho = mx;
    }

    // Inside the prange loop numba does not apply the float32 declarations
    // of psum, lo, mid and hi (umap-learn 0.5), so the search runs in
    // float64: d is a float32 difference, d / mid and exp are float64.
    const double FLOATMAX = static_cast<double>(FLT_MAX);
    double lo = 0.0, hi = FLOATMAX, mid = 1.0;
    for (int it = 0; it < n_iter; ++it) {
        double psum = 0.0;
        for (int64_t j = 1; j < k; ++j) {
            const float d = f_sub(dist[j], rho);
            if (d > 0.0f) psum = d_add(psum, exp_f64(-d_div(static_cast<double>(d), mid), fused_exp));
            else psum = d_add(psum, 1.0);
        }
        if (std::fabs(d_sub(psum, target)) < SMOOTH_K_TOLERANCE) break;
        if (psum > target) {
            hi = mid;
            mid = d_div(d_add(lo, hi), 2.0);
        } else {
            lo = mid;
            if (hi >= FLOATMAX) mid = d_mul(mid, 2.0);
            else mid = d_div(d_add(lo, hi), 2.0);
        }
    }
    float result = d2f(mid);
    if (rho > 0.0f) {
        // np.mean of the row as the parfor pass of numba compiles it: a
        // float32 sum divided by the length in float64 (no float32 rounding)
        float c = 0.0f;
        for (int64_t j = 0; j < k; ++j) c = f_add(c, dist[j]);
        const double mean_row = d_div(static_cast<double>(c), static_cast<double>(k));
        const double floor_v = d_mul(MIN_K_DIST_SCALE, mean_row);
        if (static_cast<double>(result) < floor_v) result = d2f(floor_v);
    } else {
        const double floor_v = d_mul(MIN_K_DIST_SCALE, mean_all);
        if (static_cast<double>(result) < floor_v) result = d2f(floor_v);
    }
    *sigma_out = result;
    *rho_out = rho;
}

PT_HD float membership(float dist, float rho, float sigma, bool is_self, bool fused_exp) {
    if (is_self) return 0.0f;
    const float excess = f_sub(dist, rho);
    if (excess <= 0.0f || sigma == 0.0f) return 1.0f;
    return exp_f32(-f_div(excess, sigma), fused_exp);
}

// ---------------------------------------------------------------------------
// OpenMP schedule(static) without a chunk size: the block of iterations of
// thread t. Each thread gets n_iter / n_threads consecutive iterations and the
// first n_iter % n_threads threads one more, as the GCC OpenMP runtime assigns
// them.
// ---------------------------------------------------------------------------

PT_HD void omp_static_block(int64_t n_iter, int64_t n_threads, int64_t t, int64_t* lo, int64_t* hi) {
    const int64_t q = n_iter / n_threads;
    const int64_t r = n_iter % n_threads;
    const int64_t start = t * q + (t < r ? t : r);
    *lo = start;
    *hi = start + q + (t < r ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Residual norm ||A v - lambda v|| of an eigenpair of a float32 CSR matrix, in float64. The
// matrix values, the vector entries and the eigenvalue are taken as float64. Each entry of
// A v is summed over its row in the stored order. The squares of the entries are summed in
// kResidualLanes lanes (lane l holds the rows l, l + kResidualLanes, ... in increasing order),
// the lanes are added in a fixed tree (lane l + h into lane l for h = kResidualLanes / 2, ...,
// 1) and the square root is taken. The CPU and the GPU give the same bits.
// ---------------------------------------------------------------------------

constexpr int kResidualLanes = 256;

// Entry i of A v - lambda v for column c of the row-major (n x columns) vectors.
PT_HD double eigen_residual_entry(const int64_t* indptr, const int64_t* indices, const float* data,
                                  const float* vectors, int64_t columns, double value, int64_t i,
                                  int64_t c) {
    double s = 0.0;
    for (int64_t e = indptr[i]; e < indptr[i + 1]; ++e)
        s = d_add(s, d_mul(static_cast<double>(data[e]),
                           static_cast<double>(vectors[indices[e] * columns + c])));
    return d_sub(s, d_mul(static_cast<double>(vectors[i * columns + c]), value));
}

// Sum of squares of lane l of column c.
PT_HD double eigen_residual_lane(const int64_t* indptr, const int64_t* indices, const float* data,
                                 const float* vectors, int64_t n, int64_t columns, double value,
                                 int64_t c, int64_t lane) {
    double sum = 0.0;
    for (int64_t i = lane; i < n; i += kResidualLanes) {
        const double r = eigen_residual_entry(indptr, indices, data, vectors, columns, value, i, c);
        sum = d_add(sum, d_mul(r, r));
    }
    return sum;
}

}  // namespace tnx_pt
