// Element kernels shared by the scalar, AVX2 and AVX-512 translation units.
// Each TU defines OB033_ISA_NS and one of OB033_ISA_SCALAR / OB033_ISA_AVX2 /
// OB033_ISA_AVX512 (with the matching "#pragma GCC target") before including
// this file. Every element gets the same IEEE operations in every TU (the
// vector code only processes several independent elements at once), so the
// results do not depend on the ISA. Compile with -ffp-contract=off.
//
// Reproduces element orders of OpenBLAS 0.3.33 (BSD-3-Clause, The OpenBLAS
// Project): dgemm_kernel_16x2_skylakex.c / dgemm_small_kernel_nn_skylakex.c
// FMA chains, dgemv_n_microk_skylakex-4.c and dgemv_t_microk_haswell-4.c
// 4x4 kernels. See THIRD_PARTY_NOTICES.
#include <cmath>

#if defined(OB033_ISA_AVX2) || defined(OB033_ISA_AVX512)
#include <immintrin.h>
#endif

#include "ob033_internal.h"

// Full unrolling of the register-block loops (so that the accumulators live
// in registers at -O2).
#if defined(__clang__)
#define OB033_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define OB033_UNROLL _Pragma("GCC unroll 16")
#else
#define OB033_UNROLL
#endif

namespace tnx_ob033 {
namespace detail {
namespace OB033_ISA_NS {

// ---------------------------------------------------------------- scalar
inline double store_value(double acc, double alpha, double beta, int store, double c) {
    if (store == kStoreFma) return std::fma(acc, alpha, c);
    if (store == kStoreMul) return acc * alpha;
    return std::fma(c, beta, acc * alpha);
}

inline void chain_scalar(blaslong m, blaslong n, blaslong k, double alpha, double beta, int store,
                         const double* a, blaslong lda, const double* b, blaslong ldb, double* c,
                         blaslong ldc) {
    for (blaslong j = 0; j < n; ++j) {
        const double* bj = b + j * ldb;
        for (blaslong i = 0; i < m; ++i) {
            double acc = 0.0;
            for (blaslong l = 0; l < k; ++l) acc = std::fma(a[i + l * lda], bj[l], acc);
            double& cij = c[i + j * ldc];
            cij = store_value(acc, alpha, beta, store, cij);
        }
    }
}

#if defined(OB033_ISA_AVX512)
// ---------------------------------------------------------------- AVX-512
template <int MV, int NC>
inline void mk512(blaslong k, const double* a, blaslong lda, const double* b, blaslong ldb,
                  double* c, blaslong ldc, __mmask8 last, double alpha, double beta, int store) {
    __m512d acc[NC][MV];
    OB033_UNROLL for (int j = 0; j < NC; ++j)
        OB033_UNROLL for (int v = 0; v < MV; ++v) acc[j][v] = _mm512_setzero_pd();
    const double* bp[NC];
    OB033_UNROLL for (int j = 0; j < NC; ++j) bp[j] = b + j * ldb;
    for (blaslong l = 0; l < k; ++l) {
        const double* al = a + l * lda;
        __m512d av[MV];
        OB033_UNROLL for (int v = 0; v < MV; ++v)
            av[v] = (v == MV - 1) ? _mm512_maskz_loadu_pd(last, al + 8 * v) : _mm512_loadu_pd(al + 8 * v);
        OB033_UNROLL for (int j = 0; j < NC; ++j) {
            const __m512d bv = _mm512_set1_pd(bp[j][l]);
            OB033_UNROLL for (int v = 0; v < MV; ++v) acc[j][v] = _mm512_fmadd_pd(av[v], bv, acc[j][v]);
        }
    }
    const __m512d alv = _mm512_set1_pd(alpha);
    const __m512d bev = _mm512_set1_pd(beta);
    OB033_UNROLL for (int j = 0; j < NC; ++j) {
        double* cj = c + j * ldc;
        OB033_UNROLL for (int v = 0; v < MV; ++v) {
            const __mmask8 mk = (v == MV - 1) ? last : static_cast<__mmask8>(0xFF);
            __m512d r;
            if (store == kStoreMul) {
                r = _mm512_mul_pd(acc[j][v], alv);
            } else {
                const __m512d cv = _mm512_maskz_loadu_pd(mk, cj + 8 * v);
                r = (store == kStoreFma) ? _mm512_fmadd_pd(acc[j][v], alv, cv)
                                         : _mm512_fmadd_pd(cv, bev, _mm512_mul_pd(acc[j][v], alv));
            }
            _mm512_mask_storeu_pd(cj + 8 * v, mk, r);
        }
    }
}


template <int MV>
inline void cols512(blaslong nc, blaslong k, const double* a, blaslong lda, const double* b,
                    blaslong ldb, double* c, blaslong ldc, __mmask8 last, double alpha,
                    double beta, int store) {
    switch (nc) {
        case 8: mk512<MV, 8>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 7: mk512<MV, 7>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 6: mk512<MV, 6>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 5: mk512<MV, 5>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 4: mk512<MV, 4>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 3: mk512<MV, 3>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 2: mk512<MV, 2>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 1: mk512<MV, 1>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        default: break;
    }
}

inline void chain(blaslong m, blaslong n, blaslong k, double alpha, double beta, int store,
                  const double* a, blaslong lda, const double* b, blaslong ldb, double* c,
                  blaslong ldc) {
    if (m <= 0 || n <= 0) return;
    if (n < 16 || k < 4 || m < 8) {
        // No packing (little reuse); columns outer so that C is written
        // down whole column segments.
        for (blaslong j0 = 0; j0 < n; j0 += 8) {
            const blaslong nc = (n - j0 < 8) ? n - j0 : 8;
            const double* bj = b + j0 * ldb;
            double* cj = c + j0 * ldc;
            blaslong i = 0;
            for (; i + 16 <= m; i += 16)
                cols512<2>(nc, k, a + i, lda, bj, ldb, cj + i, ldc, 0xFF, alpha, beta, store);
            if (i + 8 <= m) {
                cols512<1>(nc, k, a + i, lda, bj, ldb, cj + i, ldc, 0xFF, alpha, beta, store);
                i += 8;
            }
            if (i < m) {
                const __mmask8 last = static_cast<__mmask8>((1u << (m - i)) - 1u);
                cols512<1>(nc, k, a + i, lda, bj, ldb, cj + i, ldc, last, alpha, beta, store);
            }
        }
        return;
    }
    // Pack A into 16-row panels (zero padded), then run the columns in the
    // outer loop so that each 8-column slice of B stays in cache. Only the
    // data layout changes; every element keeps its own FMA chain.
    const blaslong npan = (m + 15) / 16;
    double* ap = scratch(static_cast<std::size_t>(npan * 16 * k));
    for (blaslong p = 0; p < npan; ++p) {
        const blaslong r0 = 16 * p;
        const blaslong rows = (m - r0 < 16) ? m - r0 : 16;
        double* dst = ap + p * 16 * k;
        if (rows == 16) {
            for (blaslong l = 0; l < k; ++l) {
                _mm512_storeu_pd(dst + 16 * l, _mm512_loadu_pd(a + r0 + l * lda));
                _mm512_storeu_pd(dst + 16 * l + 8, _mm512_loadu_pd(a + r0 + 8 + l * lda));
            }
        } else {
            for (blaslong l = 0; l < k; ++l)
                for (blaslong rr = 0; rr < 16; ++rr) dst[16 * l + rr] = (rr < rows) ? a[r0 + rr + l * lda] : 0.0;
        }
    }
    for (blaslong j0 = 0; j0 < n; j0 += 8) {
        const blaslong nc = (n - j0 < 8) ? n - j0 : 8;
        const double* bj = b + j0 * ldb;
        double* cj = c + j0 * ldc;
        for (blaslong p = 0; p < npan; ++p) {
            const blaslong r0 = 16 * p;
            const blaslong rows = (m - r0 < 16) ? m - r0 : 16;
            const double* apan = ap + p * 16 * k;
            if (rows > 8) {
                const __mmask8 last = static_cast<__mmask8>((1u << (rows - 8)) - 1u);
                cols512<2>(nc, k, apan, 16, bj, ldb, cj + r0, ldc, last, alpha, beta, store);
            } else {
                const __mmask8 last = static_cast<__mmask8>((1u << rows) - 1u);
                cols512<1>(nc, k, apan, 16, bj, ldb, cj + r0, ldc, last, alpha, beta, store);
            }
        }
    }
}

// Triangular tile solves: the update of column j for pivot i runs over the
// contiguous rows of the tile as masked vectors; fnmadd keeps NaN signs like
// the library's vfnmadd.
inline __mmask8 range_mask(blaslong lo, blaslong hi, blaslong base) {
    // lanes q in [base, base+8) with lo <= q < hi
    unsigned m = 0;
    for (int q = 0; q < 8; ++q) {
        const blaslong r = base + q;
        if (r >= lo && r < hi) m |= 1u << q;
    }
    return static_cast<__mmask8>(m);
}

inline void trsm_solve_lt(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, int unit, const double* inv) {
    for (blaslong i = 0; i < h; ++i) {
        const double* ti = t + i * ldt;
        const __mmask8 m0 = range_mask(i + 1, h, 0), m1 = range_mask(i + 1, h, 8);
        const __m512d t0 = _mm512_maskz_loadu_pd(m0, ti), t1 = _mm512_maskz_loadu_pd(m1, ti + 8);
        for (blaslong j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            double bb = xj[i];
            if (!unit) bb = bb * inv[i];
            xj[i] = bb;
            const __m512d bv = _mm512_set1_pd(bb);
            if (m0) _mm512_mask_storeu_pd(xj, m0, _mm512_fnmadd_pd(bv, t0, _mm512_maskz_loadu_pd(m0, xj)));
            if (m1) _mm512_mask_storeu_pd(xj + 8, m1, _mm512_fnmadd_pd(bv, t1, _mm512_maskz_loadu_pd(m1, xj + 8)));
        }
    }
}

inline void trsm_solve_ln(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, const double* inv) {
    for (blaslong i = h - 1; i >= 0; --i) {
        const double* ti = t + i * ldt;
        const __mmask8 m0 = range_mask(0, i, 0), m1 = range_mask(0, i, 8);
        const __m512d t0 = _mm512_maskz_loadu_pd(m0, ti), t1 = _mm512_maskz_loadu_pd(m1, ti + 8);
        for (blaslong j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            const double bb = xj[i] * inv[i];
            xj[i] = bb;
            const __m512d bv = _mm512_set1_pd(bb);
            if (m0) _mm512_mask_storeu_pd(xj, m0, _mm512_fnmadd_pd(bv, t0, _mm512_maskz_loadu_pd(m0, xj)));
            if (m1) _mm512_mask_storeu_pd(xj + 8, m1, _mm512_fnmadd_pd(bv, t1, _mm512_maskz_loadu_pd(m1, xj + 8)));
        }
    }
}

inline void gemv_n_4x4(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y, double alpha) {
    const __m512d x0 = _mm512_set1_pd(x[0]), x1 = _mm512_set1_pd(x[1]);
    const __m512d x2 = _mm512_set1_pd(x[2]), x3 = _mm512_set1_pd(x[3]);
    const __m512d al = _mm512_set1_pd(alpha);
    blaslong i = 0;
    for (; i + 8 <= nb; i += 8) {
        __m512d s = _mm512_mul_pd(_mm512_loadu_pd(a1 + i), x1);
        s = _mm512_fmadd_pd(_mm512_loadu_pd(a0 + i), x0, s);
        s = _mm512_fmadd_pd(_mm512_loadu_pd(a2 + i), x2, s);
        s = _mm512_fmadd_pd(_mm512_loadu_pd(a3 + i), x3, s);
        _mm512_storeu_pd(y + i, _mm512_fmadd_pd(s, al, _mm512_loadu_pd(y + i)));
    }
    for (; i < nb; ++i) {
        double s = a1[i] * x[1];
        s = std::fma(a0[i], x[0], s);
        s = std::fma(a2[i], x[2], s);
        s = std::fma(a3[i], x[3], s);
        y[i] = std::fma(s, alpha, y[i]);
    }
}
#endif  // AVX512

#if defined(OB033_ISA_AVX2) || defined(OB033_ISA_AVX512)
// ---------------------------------------------------------------- AVX2 (also used by AVX-512 for 4-lane work)
inline __m256i mask4(blaslong cnt) {
    alignas(32) long long mm[4];
    for (int q = 0; q < 4; ++q) mm[q] = (q < cnt) ? -1LL : 0LL;
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(mm));
}

template <int MV, int NC>
inline void mk256(blaslong k, const double* a, blaslong lda, const double* b, blaslong ldb,
                  double* c, blaslong ldc, __m256i last, double alpha, double beta, int store) {
    __m256d acc[NC][MV];
    OB033_UNROLL for (int j = 0; j < NC; ++j)
        OB033_UNROLL for (int v = 0; v < MV; ++v) acc[j][v] = _mm256_setzero_pd();
    const double* bp[NC];
    OB033_UNROLL for (int j = 0; j < NC; ++j) bp[j] = b + j * ldb;
    for (blaslong l = 0; l < k; ++l) {
        const double* al = a + l * lda;
        __m256d av[MV];
        OB033_UNROLL for (int v = 0; v < MV; ++v)
            av[v] = (v == MV - 1) ? _mm256_maskload_pd(al + 4 * v, last) : _mm256_loadu_pd(al + 4 * v);
        OB033_UNROLL for (int j = 0; j < NC; ++j) {
            const __m256d bv = _mm256_broadcast_sd(bp[j] + l);
            OB033_UNROLL for (int v = 0; v < MV; ++v) acc[j][v] = _mm256_fmadd_pd(av[v], bv, acc[j][v]);
        }
    }
    const __m256d alv = _mm256_set1_pd(alpha);
    const __m256d bev = _mm256_set1_pd(beta);
    const __m256i full = _mm256_set1_epi64x(-1);
    OB033_UNROLL for (int j = 0; j < NC; ++j) {
        double* cj = c + j * ldc;
        OB033_UNROLL for (int v = 0; v < MV; ++v) {
            const __m256i mk = (v == MV - 1) ? last : full;
            __m256d r;
            if (store == kStoreMul) {
                r = _mm256_mul_pd(acc[j][v], alv);
            } else {
                const __m256d cv = _mm256_maskload_pd(cj + 4 * v, mk);
                r = (store == kStoreFma) ? _mm256_fmadd_pd(acc[j][v], alv, cv)
                                         : _mm256_fmadd_pd(cv, bev, _mm256_mul_pd(acc[j][v], alv));
            }
            _mm256_maskstore_pd(cj + 4 * v, mk, r);
        }
    }
}


inline void gemv_t_4x4(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y) {
    __m256d c0 = _mm256_setzero_pd(), c1 = c0, c2 = c0, c3 = c0;
    for (blaslong i = 0; i < nb; i += 4) {
        const __m256d xv = _mm256_loadu_pd(x + i);
        c0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), xv, c0);
        c1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + i), xv, c1);
        c2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), xv, c2);
        c3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), xv, c3);
    }
    alignas(32) double t[4][4];
    _mm256_store_pd(t[0], c0);
    _mm256_store_pd(t[1], c1);
    _mm256_store_pd(t[2], c2);
    _mm256_store_pd(t[3], c3);
    for (int q = 0; q < 4; ++q) {
        const double h0 = t[q][0] + t[q][2];
        const double h1 = t[q][1] + t[q][3];
        y[q] = h0 + h1;
    }
}
#endif

#if defined(OB033_ISA_AVX2)
template <int MV>
inline void cols256(blaslong nc, blaslong k, const double* a, blaslong lda, const double* b,
                    blaslong ldb, double* c, blaslong ldc, __m256i last, double alpha,
                    double beta, int store) {
    switch (nc) {
        case 6: mk256<MV, 6>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 5: mk256<MV, 5>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 4: mk256<MV, 4>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 3: mk256<MV, 3>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 2: mk256<MV, 2>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        case 1: mk256<MV, 1>(k, a, lda, b, ldb, c, ldc, last, alpha, beta, store); break;
        default: break;
    }
}

inline void chain(blaslong m, blaslong n, blaslong k, double alpha, double beta, int store,
                  const double* a, blaslong lda, const double* b, blaslong ldb, double* c,
                  blaslong ldc) {
    if (m <= 0 || n <= 0) return;
    const __m256i full = _mm256_set1_epi64x(-1);
    if (n < 12 || k < 4 || m < 4) {
        for (blaslong j0 = 0; j0 < n; j0 += 6) {
            const blaslong nc = (n - j0 < 6) ? n - j0 : 6;
            const double* bj = b + j0 * ldb;
            double* cj = c + j0 * ldc;
            blaslong i = 0;
            for (; i + 8 <= m; i += 8)
                cols256<2>(nc, k, a + i, lda, bj, ldb, cj + i, ldc, full, alpha, beta, store);
            if (i + 4 <= m) {
                cols256<1>(nc, k, a + i, lda, bj, ldb, cj + i, ldc, full, alpha, beta, store);
                i += 4;
            }
            if (i < m) cols256<1>(nc, k, a + i, lda, bj, ldb, cj + i, ldc, mask4(m - i), alpha, beta, store);
        }
        return;
    }
    const blaslong npan = (m + 7) / 8;
    double* ap = scratch(static_cast<std::size_t>(npan * 8 * k));
    for (blaslong p = 0; p < npan; ++p) {
        const blaslong r0 = 8 * p;
        const blaslong rows = (m - r0 < 8) ? m - r0 : 8;
        double* dst = ap + p * 8 * k;
        for (blaslong l = 0; l < k; ++l)
            for (blaslong rr = 0; rr < 8; ++rr) dst[8 * l + rr] = (rr < rows) ? a[r0 + rr + l * lda] : 0.0;
    }
    for (blaslong j0 = 0; j0 < n; j0 += 6) {
        const blaslong nc = (n - j0 < 6) ? n - j0 : 6;
        const double* bj = b + j0 * ldb;
        double* cj = c + j0 * ldc;
        for (blaslong p = 0; p < npan; ++p) {
            const blaslong r0 = 8 * p;
            const blaslong rows = (m - r0 < 8) ? m - r0 : 8;
            const double* apan = ap + p * 8 * k;
            if (rows > 4)
                cols256<2>(nc, k, apan, 8, bj, ldb, cj + r0, ldc, rows == 8 ? full : mask4(rows - 4), alpha, beta, store);
            else
                cols256<1>(nc, k, apan, 8, bj, ldb, cj + r0, ldc, rows == 4 ? full : mask4(rows), alpha, beta, store);
        }
    }
}

inline void trsm_solve_lt(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, int unit, const double* inv) {
    for (blaslong i = 0; i < h; ++i) {
        const double* ti = t + i * ldt;
        for (blaslong j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            double bb = xj[i];
            if (!unit) bb = bb * inv[i];
            xj[i] = bb;
            const __m256d bv = _mm256_set1_pd(bb);
            blaslong q = i + 1;
            for (; q + 4 <= h; q += 4)
                _mm256_storeu_pd(xj + q, _mm256_fnmadd_pd(bv, _mm256_loadu_pd(ti + q), _mm256_loadu_pd(xj + q)));
            if (q < h) {
                const __m256i mk = mask4(h - q);
                _mm256_maskstore_pd(xj + q, mk, _mm256_fnmadd_pd(bv, _mm256_maskload_pd(ti + q, mk), _mm256_maskload_pd(xj + q, mk)));
            }
        }
    }
}

inline void trsm_solve_ln(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, const double* inv) {
    for (blaslong i = h - 1; i >= 0; --i) {
        const double* ti = t + i * ldt;
        for (blaslong j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            const double bb = xj[i] * inv[i];
            xj[i] = bb;
            const __m256d bv = _mm256_set1_pd(bb);
            blaslong q = 0;
            for (; q + 4 <= i; q += 4)
                _mm256_storeu_pd(xj + q, _mm256_fnmadd_pd(bv, _mm256_loadu_pd(ti + q), _mm256_loadu_pd(xj + q)));
            if (q < i) {
                const __m256i mk = mask4(i - q);
                _mm256_maskstore_pd(xj + q, mk, _mm256_fnmadd_pd(bv, _mm256_maskload_pd(ti + q, mk), _mm256_maskload_pd(xj + q, mk)));
            }
        }
    }
}

inline void gemv_n_4x4(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y, double alpha) {
    const __m256d x0 = _mm256_set1_pd(x[0]), x1 = _mm256_set1_pd(x[1]);
    const __m256d x2 = _mm256_set1_pd(x[2]), x3 = _mm256_set1_pd(x[3]);
    const __m256d al = _mm256_set1_pd(alpha);
    for (blaslong i = 0; i < nb; i += 4) {
        __m256d s = _mm256_mul_pd(_mm256_loadu_pd(a1 + i), x1);
        s = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), x0, s);
        s = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), x2, s);
        s = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), x3, s);
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(s, al, _mm256_loadu_pd(y + i)));
    }
}
#endif

#if defined(OB033_ISA_SCALAR)
inline double fnmadd_s(double a, double b, double c) {
    return std::isnan(a) ? std::fma(a, b, c) : std::fma(-a, b, c);
}

inline void trsm_solve_lt(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, int unit, const double* inv) {
    for (blaslong i = 0; i < h; ++i) {
        const double* ti = t + i * ldt;
        for (blaslong j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            double bb = xj[i];
            if (!unit) bb = bb * inv[i];
            xj[i] = bb;
            for (blaslong q = i + 1; q < h; ++q) xj[q] = fnmadd_s(bb, ti[q], xj[q]);
        }
    }
}

inline void trsm_solve_ln(blaslong h, blaslong ncols, const double* t, blaslong ldt, double* x,
                          blaslong ldx, const double* inv) {
    for (blaslong i = h - 1; i >= 0; --i) {
        const double* ti = t + i * ldt;
        for (blaslong j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            const double bb = xj[i] * inv[i];
            xj[i] = bb;
            for (blaslong q = 0; q < i; ++q) xj[q] = fnmadd_s(bb, ti[q], xj[q]);
        }
    }
}

inline void chain(blaslong m, blaslong n, blaslong k, double alpha, double beta, int store,
                  const double* a, blaslong lda, const double* b, blaslong ldb, double* c,
                  blaslong ldc) {
    chain_scalar(m, n, k, alpha, beta, store, a, lda, b, ldb, c, ldc);
}

inline void gemv_n_4x4(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y, double alpha) {
    for (blaslong i = 0; i < nb; ++i) {
        double s = a1[i] * x[1];
        s = std::fma(a0[i], x[0], s);
        s = std::fma(a2[i], x[2], s);
        s = std::fma(a3[i], x[3], s);
        y[i] = std::fma(s, alpha, y[i]);
    }
}

inline void gemv_t_4x4(blaslong nb, const double* a0, const double* a1, const double* a2,
                       const double* a3, const double* x, double* y) {
    const double* ap[4] = {a0, a1, a2, a3};
    for (int q = 0; q < 4; ++q) {
        double l[4] = {0.0, 0.0, 0.0, 0.0};
        for (blaslong i = 0; i < nb; ++i) l[i & 3] = std::fma(ap[q][i], x[i], l[i & 3]);
        const double h0 = l[0] + l[2];
        const double h1 = l[1] + l[3];
        y[q] = h0 + h1;
    }
}
#endif

// y[i] = fma(da, x[i], y[i]) for contiguous x, y (the inc = 1 DAXPY kernel;
// identical per element on every ISA).
inline void axpy(blaslong n, double da, const double* x, double* y) {
    blaslong i = 0;
#if defined(OB033_ISA_AVX512)
    const __m512d va = _mm512_set1_pd(da);
    for (; i + 8 <= n; i += 8)
        _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
#elif defined(OB033_ISA_AVX2)
    const __m256d va = _mm256_set1_pd(da);
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
#endif
    for (; i < n; ++i) y[i] = std::fma(da, x[i], y[i]);
}

}  // namespace OB033_ISA_NS
}  // namespace detail
}  // namespace tnx_ob033
