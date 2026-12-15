// Covariance solve of the Slingshot cluster distances, shared by the CPU path and the CUDA
// path (one CUDA thread per cluster pair), so that both devices give the same bits.
//
// For one cluster pair with covariance sum S (d x d, column-major) and center difference
// delta, reference_pair_solve evaluates, operation by operation:
//   DLANGE('1', S), DGESV(S, I) (the inverse), DGECON('1') (the reciprocal condition
//   number), DGEMM(delta^T, S^-1) and DGEMM(that row, delta) (the quadratic form),
// with the operation order of the OpenBLAS 0.3.34 library (Cooperlake/SkylakeX kernels,
// one thread) and its LAPACK 3.12.0 that the reference results were computed with. The order
// is the one of TENEX's native reproduction in tenex/csrc/openblas_native (namespace
// tnx_ob034; the scalar kernel variants, which give the same bits as the AVX2 and AVX-512
// variants): getrf_single with its recursive blocking, getf2_k, LASWP_PLUS, the generic
// trsm kernels, the 16 x 2 GEMM kernel tiles, getrs_single, the trsv drivers, dgemv_n_4
// and dgemv_t_4 with the 0.3.34 tails, the level-1 kernels, the small-matrix DGEMM kernel
// and the level-3 driver, and dlange.f, dgecon.f, dlacn2.f, dlatrs.f and drscl.f.
// Differences in form only: the recursion of getrf_single is an explicit stack, the
// results of the dgemv_t_4 4x4 kernel are added to y right after each group of four
// columns (each y element receives the same operations), and only unit increments are
// implemented (every call in this file has them).
//
// The kernels of iamax_sse2.S and dasum_microk_skylakex-2.c take a branch that depends on
// the address of their vector (16-byte alignment for IDAMAX, 64-byte alignment for DASUM
// with at least 256 elements). The callers give every array a 64-byte aligned base on
// both devices, so both devices take the same branches.
//
// The regularized policy (rank_deficient, regularized_pair_solve) is a TENEX extension
// documented in docs/pseudotime.md; it uses the same solve.
//
// Every floating-point operation is one IEEE-754 operation with one rounding (d_add,
// d_mul, d_fma, ... of pseudotime_common.h: intrinsics on the device, plain operations
// compiled with -ffp-contract=off on the host). All index arithmetic is 64-bit.
//
// Ported from OpenBLAS 0.3.34 (BSD-3-Clause, The OpenBLAS Project; GotoBLAS files BSD,
// The University of Texas at Austin) and LAPACK 3.12.0 (modified BSD, Univ. of Tennessee,
// Univ. of California Berkeley, Univ. of Colorado Denver) through
// tenex/csrc/openblas_native. See THIRD_PARTY_NOTICES (entries 3 and 4).
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

#include "../pseudotime_common.h"

#if defined(__CUDACC__)
#define SG_HD __host__ __device__ inline
#else
#define SG_HD inline
#endif

namespace tnx_pt::slingshot_geometry {

using idx = int64_t;

// ---------------------------------------------------------------- parameters
// Cooperlake gotoblas parameters of the reproduced 0.3.34 library.
constexpr idx kGemmP = 512;
constexpr idx kGemmQ = 512;
constexpr idx kGemmR = 32240;
constexpr idx kUnrollM = 16;
constexpr idx kUnrollN = 2;
constexpr idx kDtbEntries = 64;
constexpr idx kGemvNbMax = 2048;
// GCC 15 vector copies of three dgemv m3-tail loops (0.3.34).
constexpr bool kGemvVectorTails = true;

enum Store : int { kStoreFma = 0, kStoreMul = 1, kStoreMulBeta = 2 };

// ------------------------------------------------------------ small helpers
SG_HD double sg_fabs(double a) {
#if defined(__CUDA_ARCH__)
    return fabs(a);
#else
    return std::fabs(a);
#endif
}
SG_HD bool sg_isnan(double a) { return a != a; }
SG_HD bool sg_isfinite(double a) {
#if defined(__CUDA_ARCH__)
    return isfinite(a);
#else
    return std::isfinite(a);
#endif
}
SG_HD void sg_swap(double& a, double& b) {
    const double t = a;
    a = b;
    b = t;
}
SG_HD idx sg_min(idx a, idx b) { return a < b ? a : b; }
SG_HD idx sg_max(idx a, idx b) { return a < b ? b : a; }
SG_HD double sg_infinity() {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(0x7ff0000000000000LL);
#else
    return std::numeric_limits<double>::infinity();
#endif
}
SG_HD uint64_t address_bits(const void* p) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

// ================================================================== level 1
// ABS_K of dasum.c: (a > 0) ? a : -a.
SG_HD double abs_k(double a) { return a > 0 ? a : -a; }

// GCC's expansion of _mm512_reduce_add_pd: ((w4+w0) + (w6+w2)) + ((w5+w1) + (w7+w3)).
SG_HD double reduce_add_8(const double* w) {
    const double t0 = d_add(w[4], w[0]), t1 = d_add(w[5], w[1]);
    const double t2 = d_add(w[6], w[2]), t3 = d_add(w[7], w[3]);
    const double u0 = d_add(t2, t0), u1 = d_add(t3, t1);
    return d_add(u0, u1);
}

// dasum_kernel of dasum_microk_skylakex-2.c (contiguous x).
SG_HD double dasum_kernel(idx n, const double* x1) {
    double sumf = 0.0;
    if (n >= 256) {
        const idx align_512 =
            static_cast<idx>(((64 - (address_bits(x1) & 0x3f)) >> 3) & 0x7);
        for (idx i = 0; i < align_512; ++i) sumf = d_add(sumf, abs_k(x1[i]));
        n -= align_512;
        x1 += align_512;
    }
    const idx tail_sse = n & ~idx{7};
    const idx tail_avx512 = n & ~idx{255};
    if (n >= 256) {
        double acc[4][8];
        for (int v = 0; v < 4; ++v)
            for (int l = 0; l < 8; ++l) acc[v][l] = 0.0;
        for (idx i = 0; i < tail_avx512; i += 32)
            for (int v = 0; v < 4; ++v)
                for (int l = 0; l < 8; ++l)
                    acc[v][l] = d_add(acc[v][l], sg_fabs(x1[i + 8 * v + l]));
        double sum8[8];
        for (int l = 0; l < 8; ++l)
            sum8[l] = d_add(d_add(d_add(acc[0][l], acc[1][l]), acc[2][l]), acc[3][l]);
        sumf = d_add(sumf, reduce_add_8(sum8));
    }
    if (n >= 8) {
        double acc[4][2];
        for (int v = 0; v < 4; ++v) acc[v][0] = acc[v][1] = 0.0;
        for (idx i = tail_avx512; i < tail_sse; i += 8)
            for (int v = 0; v < 4; ++v)
                for (int l = 0; l < 2; ++l)
                    acc[v][l] = d_add(acc[v][l], sg_fabs(x1[i + 2 * v + l]));
        double s[2];
        for (int l = 0; l < 2; ++l)
            s[l] = d_add(d_add(d_add(acc[0][l], acc[1][l]), acc[2][l]), acc[3][l]);
        sumf = d_add(sumf, d_add(s[0], s[1]));
    }
    for (idx i = tail_sse; i < n; ++i) sumf = d_add(sumf, abs_k(x1[i]));
    return sumf;
}

// DASUM interface with a unit increment.
SG_HD double dasum(idx n, const double* x) {
    if (n <= 0) return 0.0;
    return dasum_kernel(n, x);
}

// ddot_kernel_8 of ddot_microk_skylakex-2.c, n % 16 == 0.
SG_HD double ddot_kernel(idx n, const double* x, const double* y) {
    double acc[4][4];
    double acc5[4][8];
    for (int v = 0; v < 4; ++v)
        for (int l = 0; l < 8; ++l) acc5[v][l] = 0.0;
    idx i = 0;
    const idx n32 = n & ~idx{31};
    for (; i < n32; i += 32)
        for (int v = 0; v < 4; ++v)
            for (int l = 0; l < 8; ++l)
                acc5[v][l] = d_fma(x[i + 8 * v + l], y[i + 8 * v + l], acc5[v][l]);
    for (int v = 0; v < 4; ++v)
        for (int l = 0; l < 4; ++l) acc[v][l] = d_add(acc5[v][l], acc5[v][l + 4]);
    for (; i < n; i += 16)
        for (int v = 0; v < 4; ++v)
            for (int l = 0; l < 4; ++l)
                acc[v][l] = d_fma(x[i + 4 * v + l], y[i + 4 * v + l], acc[v][l]);
    double s[4];
    for (int l = 0; l < 4; ++l)
        s[l] = d_add(d_add(d_add(acc[0][l], acc[1][l]), acc[2][l]), acc[3][l]);
    const double h0 = d_add(s[0], s[2]), h1 = d_add(s[1], s[3]);
    return d_add(h0, h1);
}

// DDOT kernel entry (ddot.c), positive increments.
SG_HD double ddot_k(idx n, const double* x, idx incx, const double* y, idx incy) {
    double dot = 0.0;
    if (n <= 0) return dot;
    if (incx == 1 && incy == 1) {
        const idx n1 = n & -16;
        if (n1) dot = ddot_kernel(n1, x, y);
        // Tail as GCC 14 vectorized it for -march=cooperlake: a block of 8 and a block of
        // 4 products rounded separately and added in order, the last terms fused.
        idx i = n1;
        idx r = n - n1;
        if (r >= 8) {
            for (int q = 0; q < 8; ++q) dot = d_add(dot, d_mul(x[i + q], y[i + q]));
            i += 8;
            r -= 8;
        }
        if (r >= 4) {
            for (int q = 0; q < 4; ++q) dot = d_add(dot, d_mul(x[i + q], y[i + q]));
            i += 4;
        }
        for (; i < n; ++i) dot = d_fma(x[i], y[i], dot);
        return dot;
    }
    double temp1 = 0.0, temp2 = 0.0;
    idx i = 0, ix = 0, iy = 0;
    const idx n1 = n & -4;
    while (i < n1) {
        const double m3 = d_mul(y[iy + 2 * incy], x[ix + 2 * incx]);
        const double m4 = d_mul(y[iy + 3 * incy], x[ix + 3 * incx]);
        const double s13 = d_fma(y[iy], x[ix], m3);
        const double s24 = d_fma(y[iy + incy], x[ix + incx], m4);
        ix += incx * 4;
        iy += incy * 4;
        temp1 = d_add(temp1, s13);
        temp2 = d_add(temp2, s24);
        i += 4;
    }
    while (i < n) {
        temp1 = d_fma(y[iy], x[ix], temp1);
        ix += incx;
        iy += incy;
        ++i;
    }
    return d_add(temp1, temp2);
}

// DAXPY kernel, unit increments: y[i] = fma(da, x[i], y[i]).
SG_HD void daxpy_k(idx n, double da, const double* x, double* y) {
    for (idx i = 0; i < n; ++i) y[i] = d_fma(da, x[i], y[i]);
}

// DAXPY interface, unit increments.
SG_HD void daxpy(idx n, double alpha, const double* x, double* y) {
    if (n <= 0) return;
    if (alpha == 0.0) return;
    daxpy_k(n, alpha, x, y);
}

// DSCAL kernel. flag = 1: interface call (multiply also when da == 0); flag = 0: kernel
// call (da == 0 stores zeros). Unit increment.
SG_HD void dscal_k(idx n, double da, double* x, int flag) {
    if (n <= 0) return;
    if (flag == 1 && da == 0.0) {
        for (idx j = 0; j < n; ++j) x[j] = d_mul(x[j], da);
        return;
    }
    if (da == 0.0) {
        for (idx j = 0; j < n; ++j) x[j] = 0.0;
        return;
    }
    for (idx j = 0; j < n; ++j) x[j] = d_mul(x[j], da);
}

// DSCAL interface, unit increment.
SG_HD void dscal(idx n, double alpha, double* x) {
    if (n <= 0) return;
    if (alpha == 1.0) return;
    dscal_k(n, alpha, x, 1);
}

// maxpd / maxsd: dst = (dst > src) ? dst : src.
SG_HD double sse_max(double dst, double src) { return dst > src ? dst : src; }
// comisd + je: taken when equal or unordered.
SG_HD bool comisd_je(double a, double b) { return a == b || sg_isnan(a) || sg_isnan(b); }

struct Xmm {
    double lo, hi;
};
SG_HD void maxpd(Xmm& d, double s_lo, double s_hi) {
    d.lo = sse_max(d.lo, s_lo);
    d.hi = sse_max(d.hi, s_hi);
}

// IDAMAX kernel of iamax_sse2.S (USE_ABS), unit increment. One-based; may exceed n for
// NaN input.
SG_HD idx idamax_k(idx n, const double* x) {
    idx ret = 0;
    if (n <= 0) return 0;
    const double first = sg_fabs(x[0]);
    Xmm r0{first, first}, r1 = r0, r2 = r0, r3 = r0;
    idx p = 1;
    idx m = n - 1;
    const bool aligned = !(m <= 7) && ((address_bits(x + 1) & 7) == 0);
    if (aligned && (address_bits(x + 1) & 15)) {
        const double v = sg_fabs(x[p]);
        maxpd(r3, v, v);
        --m;
        ++p;
    }
    for (idx it = m >> 4; it > 0; --it) {
        maxpd(r0, sg_fabs(x[p + 0]), sg_fabs(x[p + 1]));
        maxpd(r1, sg_fabs(x[p + 2]), sg_fabs(x[p + 3]));
        maxpd(r2, sg_fabs(x[p + 4]), sg_fabs(x[p + 5]));
        maxpd(r3, sg_fabs(x[p + 6]), sg_fabs(x[p + 7]));
        maxpd(r0, sg_fabs(x[p + 8]), sg_fabs(x[p + 9]));
        maxpd(r1, sg_fabs(x[p + 10]), sg_fabs(x[p + 11]));
        maxpd(r2, sg_fabs(x[p + 12]), sg_fabs(x[p + 13]));
        maxpd(r3, sg_fabs(x[p + 14]), sg_fabs(x[p + 15]));
        p += 16;
    }
    m &= 15;
    if (m > 0) {
        if (m & 8) {
            maxpd(r0, sg_fabs(x[p + 0]), sg_fabs(x[p + 1]));
            maxpd(r1, sg_fabs(x[p + 2]), sg_fabs(x[p + 3]));
            maxpd(r2, sg_fabs(x[p + 4]), sg_fabs(x[p + 5]));
            maxpd(r3, sg_fabs(x[p + 6]), sg_fabs(x[p + 7]));
            p += 8;
        }
        if (m & 4) {
            maxpd(r0, sg_fabs(x[p + 0]), sg_fabs(x[p + 1]));
            maxpd(r1, sg_fabs(x[p + 2]), sg_fabs(x[p + 3]));
            p += 4;
        }
        if (m & 2) {
            maxpd(r2, sg_fabs(x[p]), sg_fabs(x[p + 1]));
            p += 2;
        }
        if (m & 1) {
            const double v = sg_fabs(x[p]);
            maxpd(r3, v, v);
        }
    }
    maxpd(r0, r1.lo, r1.hi);
    maxpd(r2, r3.lo, r3.hi);
    maxpd(r0, r2.lo, r2.hi);
    const double maxv = sse_max(r0.hi, r0.lo);
    // Second pass: index of the first element equal to the maximum.
    p = 0;
    m = n;
    if (aligned && (address_bits(x) & 15)) {
        ++ret;
        if (comisd_je(sg_fabs(x[0]), maxv)) return ret;
        ++p;
        --m;
    }
    for (idx it = m >> 3; it > 0; --it) {
        bool any = false;
        for (int q = 0; q < 8; ++q) any = any || (sg_fabs(x[p + q]) == maxv);
        if (any) {
            for (int q = 0; q < 7; ++q) {
                ++ret;
                if (comisd_je(sg_fabs(x[p + q]), maxv)) return ret;
            }
            ++ret;
            return ret;
        }
        p += 8;
        ret += 8;
    }
    if (m & 4) {
        for (int q = 0; q < 4; ++q) {
            ++ret;
            if (comisd_je(sg_fabs(x[p + q]), maxv)) return ret;
        }
        p += 4;
    }
    if (m & 2) {
        for (int q = 0; q < 2; ++q) {
            ++ret;
            if (comisd_je(sg_fabs(x[p + q]), maxv)) return ret;
        }
        p += 2;
    }
    ++ret;
    return ret;
}

// IDAMAX interface, unit increment.
SG_HD idx idamax(idx n, const double* x) {
    if (n <= 0) return 0;
    idx ret = idamax_k(n, x);
    if (ret > n) ret = n;
    return ret;
}

SG_HD void dcopy(idx n, const double* x, double* y) {
    for (idx i = 0; i < n; ++i) y[i] = x[i];
}

// ================================================================== level 2
// Iterations covered by GCC 15's vector copies of a loop: blocks of 8, then one block of
// 4 when at least 4 remain.
SG_HD idx vector_iterations_8_4(idx it) {
    return (it & ~idx{7}) + (((it & 7) >= 4) ? 4 : 0);
}

// dgemv_kernel_4x4 of dgemv_n_microk_skylakex-4.c (scalar form).
SG_HD void gemv_n_4x4(idx nb, const double* a0, const double* a1, const double* a2,
                      const double* a3, const double* x, double* y, double alpha) {
    for (idx i = 0; i < nb; ++i) {
        double s = d_mul(a1[i], x[1]);
        s = d_fma(a0[i], x[0], s);
        s = d_fma(a2[i], x[2], s);
        s = d_fma(a3[i], x[3], s);
        y[i] = d_fma(s, alpha, y[i]);
    }
}

// dgemv_kernel_4x2 of dgemv_n_microk_skylakex-4.c.
SG_HD void gemv_n_4x2(idx nb, const double* a0, const double* a1, const double* x, double* y,
                      double alpha) {
    const double x0 = x[0], x1 = x[1];
    for (idx i = 0; i < nb; ++i) {
        const double sum = d_fma(a0[i], x0, d_mul(a1[i], x1));
        y[i] = d_fma(sum, alpha, y[i]);
    }
}

// dgemv_kernel_4x1 (SSE2 code of dgemv_n_4.c): xa = x0 * alpha; y += a * xa.
SG_HD void gemv_n_4x1(idx nb, const double* a, const double* x, double* y, double alpha) {
    const double xa = d_mul(x[0], alpha);
    for (idx i = 0; i < nb; ++i) y[i] = d_add(y[i], d_mul(a[i], xa));
}

// dgemv_n_4.c with unit increments: y += alpha * A x, A m x n.
SG_HD void dgemv_n(idx m, idx n, double alpha, const double* a, idx lda, const double* x,
                   double* y) {
    if (m < 1 || n < 1) return;
    const idx n1 = n >> 2;
    const idx n2 = n & 3;
    const idx m3 = m & 3;
    idx m1 = m & -4;
    const idx m2 = (m & (kGemvNbMax - 1)) - m3;
    const idx lda4 = lda << 2;
    double* y_ptr = y;
    idx nb = kGemvNbMax;
    while (nb == kGemvNbMax) {
        m1 -= nb;
        if (m1 < 0) {
            if (m2 == 0) break;
            nb = m2;
        }
        const double* a_ptr = a;
        const double* x_ptr = x;
        const double* ap[4] = {a_ptr, a_ptr + lda, a_ptr + 2 * lda, a_ptr + 3 * lda};
        for (idx i = 0; i < n1; ++i) {
            gemv_n_4x4(nb, ap[0], ap[1], ap[2], ap[3], x_ptr, y_ptr, alpha);
            for (int q = 0; q < 4; ++q) ap[q] += lda4;
            a_ptr += lda4;
            x_ptr += 4;
        }
        if (n2 & 2) {
            gemv_n_4x2(nb, ap[0], ap[1], x_ptr, y_ptr, alpha);
            a_ptr += lda * 2;
            x_ptr += 2;
        }
        if (n2 & 1) gemv_n_4x1(nb, a_ptr, x_ptr, y_ptr, alpha);
        a += nb;
        y_ptr += nb;
    }
    if (m3 == 0) return;
    const double* a_ptr = a;
    const double* x_ptr = x;
    if (m3 == 3) {
        double temp0 = 0.0, temp1 = 0.0, temp2 = 0.0;
        if (lda == 3) {
            idx i = 0;
            for (; i < (n & -4); i += 4) {
                temp0 = d_add(temp0, d_fma(a_ptr[0], x_ptr[0], d_mul(a_ptr[3], x_ptr[1])));
                temp1 = d_add(temp1, d_fma(a_ptr[1], x_ptr[0], d_mul(a_ptr[4], x_ptr[1])));
                temp2 = d_add(temp2, d_fma(a_ptr[2], x_ptr[0], d_mul(a_ptr[5], x_ptr[1])));
                temp0 = d_add(temp0, d_fma(a_ptr[6], x_ptr[2], d_mul(a_ptr[9], x_ptr[3])));
                temp1 = d_add(temp1, d_fma(a_ptr[7], x_ptr[2], d_mul(a_ptr[10], x_ptr[3])));
                temp2 = d_add(temp2, d_fma(a_ptr[8], x_ptr[2], d_mul(a_ptr[11], x_ptr[3])));
                a_ptr += 12;
                x_ptr += 4;
            }
            for (; i < n; ++i) {
                temp0 = d_fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = d_fma(a_ptr[1], x_ptr[0], temp1);
                temp2 = d_fma(a_ptr[2], x_ptr[0], temp2);
                a_ptr += 3;
                x_ptr++;
            }
        } else {
            for (idx i = 0; i < n; ++i) {
                temp0 = d_fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = d_fma(a_ptr[1], x_ptr[0], temp1);
                temp2 = d_fma(a_ptr[2], x_ptr[0], temp2);
                a_ptr += lda;
                x_ptr += 1;
            }
        }
        y_ptr[0] = d_fma(alpha, temp0, y_ptr[0]);
        y_ptr[1] = d_fma(alpha, temp1, y_ptr[1]);
        y_ptr[2] = d_fma(alpha, temp2, y_ptr[2]);
        return;
    }
    if (m3 == 2) {
        double temp0 = 0.0, temp1 = 0.0;
        if (lda == 2) {
            idx i = 0;
            for (; i < (n & -4); i += 4) {
                temp0 = d_add(temp0, d_fma(a_ptr[0], x_ptr[0], d_mul(a_ptr[2], x_ptr[1])));
                temp1 = d_add(temp1, d_fma(a_ptr[1], x_ptr[0], d_mul(a_ptr[3], x_ptr[1])));
                temp0 = d_add(temp0, d_fma(a_ptr[4], x_ptr[2], d_mul(a_ptr[6], x_ptr[3])));
                temp1 = d_add(temp1, d_fma(a_ptr[5], x_ptr[2], d_mul(a_ptr[7], x_ptr[3])));
                a_ptr += 8;
                x_ptr += 4;
            }
            for (; i < n; ++i) {
                temp0 = d_fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = d_fma(a_ptr[1], x_ptr[0], temp1);
                a_ptr += 2;
                x_ptr++;
            }
        } else {
            for (idx i = 0; i < n; ++i) {
                temp0 = d_fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = d_fma(a_ptr[1], x_ptr[0], temp1);
                a_ptr += lda;
                x_ptr += 1;
            }
        }
        y_ptr[0] = d_fma(alpha, temp0, y_ptr[0]);
        y_ptr[1] = d_fma(alpha, temp1, y_ptr[1]);
        return;
    }
    double temp = 0.0;
    if (lda == 1) {
        idx i = 0;
        // The first vector_iterations_8_4(n/4) iterations run in the vectorized copy,
        // which fuses in source order.
        const idx vec_end = kGemvVectorTails ? 4 * vector_iterations_8_4((n & -4) / 4) : 0;
        for (; i < (n & -4); i += 4) {
            double t;
            if (i < vec_end)
                t = d_fma(a_ptr[i + 1], x_ptr[i + 1], d_mul(a_ptr[i], x_ptr[i]));
            else
                t = d_fma(a_ptr[i], x_ptr[i], d_mul(a_ptr[i + 1], x_ptr[i + 1]));
            t = d_fma(a_ptr[i + 2], x_ptr[i + 2], t);
            t = d_fma(a_ptr[i + 3], x_ptr[i + 3], t);
            temp = d_add(temp, t);
        }
        for (; i < n; ++i) temp = d_fma(a_ptr[i], x_ptr[i], temp);
    } else {
        for (idx i = 0; i < n; ++i) {
            temp = d_fma(a_ptr[0], x_ptr[0], temp);
            a_ptr += lda;
            x_ptr += 1;
        }
    }
    y_ptr[0] = d_fma(alpha, temp, y_ptr[0]);
}

// dgemv_kernel_4x4 of dgemv_t_microk_haswell-4.c (scalar form): four columns, four lanes
// (row mod 4), y[q] = (l0 + l2) + (l1 + l3). nb % 4 == 0.
SG_HD void gemv_t_4x4(idx nb, const double* a0, const double* a1, const double* a2,
                      const double* a3, const double* x, double* y) {
    const double* ap[4] = {a0, a1, a2, a3};
    for (int q = 0; q < 4; ++q) {
        double l[4] = {0.0, 0.0, 0.0, 0.0};
        for (idx i = 0; i < nb; ++i) l[i & 3] = d_fma(ap[q][i], x[i], l[i & 3]);
        const double h0 = d_add(l[0], l[2]);
        const double h1 = d_add(l[1], l[3]);
        y[q] = d_add(h0, h1);
    }
}

// dgemv_kernel_4x2 (SSE2): two columns, lanes = row parity, products rounded.
SG_HD void gemv_t_4x2(idx nb, const double* ap0, const double* ap1, const double* x, double* y) {
    double c0[2] = {0.0, 0.0}, c1[2] = {0.0, 0.0};
    for (idx i = 0; i < nb; ++i) {
        c0[i & 1] = d_add(c0[i & 1], d_mul(ap0[i], x[i]));
        c1[i & 1] = d_add(c1[i & 1], d_mul(ap1[i], x[i]));
    }
    y[0] = d_add(c0[0], c0[1]);
    y[1] = d_add(c1[0], c1[1]);
}

// dgemv_kernel_4x1 (SSE2): lanes rows mod 4, y = (s0 + s2) + (s1 + s3).
SG_HD void gemv_t_4x1(idx nb, const double* ap, const double* x, double* y) {
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (idx i = 0; i < nb; ++i) s[i & 3] = d_add(s[i & 3], d_mul(ap[i], x[i]));
    const double l0 = d_add(s[0], s[2]);
    const double l1 = d_add(s[1], s[3]);
    y[0] = d_add(l0, l1);
}

// dgemv_t_4.c with unit increments: y += alpha * A^T x, A m x n. The 4x4 results are
// added to y (add_y, inc 1: dest = dest + src * da) right after each group of columns.
SG_HD void dgemv_t(idx m, idx n, double alpha, const double* a, idx lda, const double* x,
                   double* y) {
    if (m < 1 || n < 1) return;
    const idx n0 = n / kGemvNbMax;
    const idx n1 = (n % kGemvNbMax) >> 2;
    const idx n2 = n & 3;
    const idx m3 = m & 3;
    idx m1 = m & -4;
    const idx m2 = (m & (kGemvNbMax - 1)) - m3;
    double ybuffer[4];
    idx nb = kGemvNbMax;
    while (nb == kGemvNbMax) {
        m1 -= nb;
        if (m1 < 0) {
            if (m2 == 0) break;
            nb = m2;
        }
        double* y_ptr = y;
        const double* a_ptr = a;
        const double* xbuffer = x;
        const idx lda4 = 4 * lda;
        const double* ap[4] = {a_ptr, a_ptr + lda, a_ptr + 2 * lda, a_ptr + 3 * lda};
        const idx groups = n0 * (kGemvNbMax / 4) + n1;
        for (idx g = 0; g < groups; ++g) {
            gemv_t_4x4(nb, ap[0], ap[1], ap[2], ap[3], xbuffer, ybuffer);
            for (int q = 0; q < 4; ++q) ap[q] += lda4;
            for (int q = 0; q < 4; ++q) y_ptr[q] = d_add(y_ptr[q], d_mul(ybuffer[q], alpha));
            y_ptr += 4;
            a_ptr += lda4;
        }
        if (n2 & 2) {
            gemv_t_4x2(nb, ap[0], ap[1], xbuffer, ybuffer);
            a_ptr += lda * 2;
            y_ptr[0] = d_fma(ybuffer[0], alpha, y_ptr[0]);
            y_ptr[1] = d_fma(ybuffer[1], alpha, y_ptr[1]);
            y_ptr += 2;
        }
        if (n2 & 1) {
            gemv_t_4x1(nb, a_ptr, xbuffer, ybuffer);
            y_ptr[0] = d_fma(ybuffer[0], alpha, y_ptr[0]);
        }
        a += nb;
        x += nb;
    }
    if (m3 == 0) return;
    const double* x_ptr = x;
    const double* aj = a;
    double* y_ptr = y;
    if (m3 == 3) {
        const double xtemp0 = d_mul(x_ptr[0], alpha);
        const double xtemp1 = d_mul(x_ptr[1], alpha);
        const double xtemp2 = d_mul(x_ptr[2], alpha);
        // Unit inc_y: lda == 3 stays scalar form; otherwise the unrolled loop vectorizes
        // in blocks of 8 then 4 iterations of 4 columns.
        idx vec_end = 0;
        if (kGemvVectorTails && lda != 3) vec_end = 4 * vector_iterations_8_4((n & -4) / 4);
        for (idx j = 0; j < n; ++j) {
            const double t =
                (j < vec_end)
                    ? d_fma(aj[2], xtemp2, d_fma(aj[1], xtemp1, d_mul(aj[0], xtemp0)))
                    : d_fma(aj[2], xtemp2, d_fma(aj[0], xtemp0, d_mul(aj[1], xtemp1)));
            y_ptr[0] = d_add(y_ptr[0], t);
            y_ptr += 1;
            aj += lda;
        }
        return;
    }
    if (m3 == 2) {
        const double xtemp0 = d_mul(x_ptr[0], alpha);
        const double xtemp1 = d_mul(x_ptr[1], alpha);
        for (idx j = 0; j < n; ++j) {
            const double t = d_fma(aj[0], xtemp0, d_mul(aj[1], xtemp1));
            y_ptr[0] = d_add(y_ptr[0], t);
            y_ptr += 1;
            aj += lda;
        }
        return;
    }
    const double xtemp = d_mul(x_ptr[0], alpha);
    for (idx j = 0; j < n; ++j) {
        y_ptr[0] = d_fma(aj[0], xtemp, y_ptr[0]);
        y_ptr += 1;
        aj += lda;
    }
}

// trsv_L.c without TRANSA, UNIT: forward substitution, unit lower (incb = 1).
SG_HD void dtrsv_nlu(idx m, const double* a, idx lda, double* b) {
    for (idx is = 0; is < m; is += kDtbEntries) {
        const idx min_i = sg_min(m - is, kDtbEntries);
        for (idx i = 0; i < min_i; ++i) {
            const double* aa = a + is + (i + is) * lda;
            double* bb = b + is;
            if (i < min_i - 1) daxpy_k(min_i - i - 1, -bb[i], aa + i + 1, bb + i + 1);
        }
        if (m - is > min_i)
            dgemv_n(m - is - min_i, min_i, -1.0, a + is + min_i + is * lda, lda, b + is,
                    b + (is + min_i));
    }
}

// trsv_L.c with TRANSA, non-unit: U^T x = b solved forward.
SG_HD void dtrsv_tun(idx m, const double* a, idx lda, double* b) {
    for (idx is = 0; is < m; is += kDtbEntries) {
        const idx min_i = sg_min(m - is, kDtbEntries);
        if (is > 0) dgemv_t(is, min_i, -1.0, a + is * lda, lda, b, b + is);
        for (idx i = 0; i < min_i; ++i) {
            const double* aa = a + is + (i + is) * lda;
            double* bb = b + is;
            if (i > 0) bb[i] = d_sub(bb[i], ddot_k(i, aa, 1, bb, 1));
            bb[i] = d_div(bb[i], aa[i]);
        }
    }
}

// trsv_U.c without TRANSA, non-unit: backward substitution, upper.
SG_HD void dtrsv_nun(idx m, const double* a, idx lda, double* b) {
    for (idx is = m; is > 0; is -= kDtbEntries) {
        const idx min_i = sg_min(is, kDtbEntries);
        for (idx i = 0; i < min_i; ++i) {
            const double* aa = a + (is - i - 1) + (is - i - 1) * lda;
            double* bb = b + (is - i - 1);
            bb[0] = d_div(bb[0], aa[0]);
            if (i < min_i - 1)
                daxpy_k(min_i - i - 1, -bb[0], aa - (min_i - i - 1), bb - (min_i - i - 1));
        }
        if (is - min_i > 0)
            dgemv_n(is - min_i, min_i, -1.0, a + (is - min_i) * lda, lda, b + is - min_i, b);
    }
}

// trsv_U.c with TRANSA, UNIT: L^T x = b solved backward, unit lower.
SG_HD void dtrsv_tlu(idx m, const double* a, idx lda, double* b) {
    for (idx is = m; is > 0; is -= kDtbEntries) {
        const idx min_i = sg_min(is, kDtbEntries);
        if (m - is > 0)
            dgemv_t(m - is, min_i, -1.0, a + is + (is - min_i) * lda, lda, b + is,
                    b + is - min_i);
        for (idx i = 0; i < min_i; ++i) {
            const double* aa = a + (is - i - 1) + (is - i - 1) * lda;
            double* bb = b + (is - i - 1);
            if (i > 0) bb[0] = d_sub(bb[0], ddot_k(i, aa + 1, 1, bb + 1, 1));
        }
    }
}

// interface/trsv.c for the four variants reached by DLATRS and GETRS (unit increment).
SG_HD void dtrsv(char uplo, char trans, char diag, idx n, const double* a, idx lda, double* x) {
    if (n == 0) return;
    const bool upper = (uplo == 'U');
    const bool tr = (trans != 'N');
    const bool unit = (diag == 'U');
    if (!tr && !upper && unit) return dtrsv_nlu(n, a, lda, x);
    if (!tr && upper && !unit) return dtrsv_nun(n, a, lda, x);
    if (tr && upper && !unit) return dtrsv_tun(n, a, lda, x);
    if (tr && !upper && unit) return dtrsv_tlu(n, a, lda, x);
}

// ================================================================== level 3
SG_HD double store_value(double acc, double alpha, double beta, int store, double c) {
    if (store == kStoreFma) return d_fma(acc, alpha, c);
    if (store == kStoreMul) return d_mul(acc, alpha);
    return d_fma(c, beta, d_mul(acc, alpha));
}

// One FMA chain per element: acc(i,j) = fma chain over l of A(i,l) * B(l,j) from +0, then
// the store. A(i,l) = a[i + l*lda], B(l,j) = b[l + j*ldb].
SG_HD void chain(idx m, idx n, idx k, double alpha, double beta, int store, const double* a,
                 idx lda, const double* b, idx ldb, double* c, idx ldc) {
    for (idx j = 0; j < n; ++j) {
        const double* bj = b + j * ldb;
        for (idx i = 0; i < m; ++i) {
            double acc = 0.0;
            for (idx l = 0; l < k; ++l) acc = d_fma(a[i + l * lda], bj[l], acc);
            double& cij = c[i + j * ldc];
            cij = store_value(acc, alpha, beta, store, cij);
        }
    }
}

// Accumulator of a 12-column tile with 2 (4-row tiles) or 4 (2- and 1-row tiles) partial
// sums.
SG_HD double lanes_accumulate(int lanes, idx k, const double* arow, idx lda, const double* bcol) {
    double w[4] = {0.0, 0.0, 0.0, 0.0};
    const idx grouped = k / lanes * lanes;
    for (idx l = 0; l < grouped; ++l) {
        const int q = static_cast<int>(l % lanes);
        w[q] = d_fma(arow[l * lda], bcol[l], w[q]);
    }
    w[0] = d_add(w[0], w[1]);
    if (lanes == 4) {
        w[2] = d_add(w[2], w[3]);
        w[0] = d_add(w[0], w[2]);
    }
    for (idx l = grouped; l < k; ++l) w[0] = d_fma(arow[l * lda], bcol[l], w[0]);
    return w[0];
}

// dgemm_kernel_16x2_skylakex tile structure: C(i,j) = fma(acc(i,j), alpha, C(i,j)).
SG_HD void gemm_kernel(idx m, idx n, idx k, double alpha, const double* a, idx lda,
                       const double* b, idx ldb, double* c, idx ldc) {
    if (m <= 0 || n <= 0) return;
    const idx rs = m & ~idx{7};
    const idx n12 = (n / 12) * 12;
    chain(rs, n, k, alpha, 0.0, kStoreFma, a, lda, b, ldb, c, ldc);
    if (rs < m) {
        if (n12 < n)
            chain(m - rs, n - n12, k, alpha, 0.0, kStoreFma, a + rs, lda, b + n12 * ldb, ldb,
                  c + rs + n12 * ldc, ldc);
        if (n12 > 0) {
            idx r = rs;
            const idx heights[3] = {4, 2, 1};
            const int lanes[3] = {2, 4, 4};
            for (int t = 0; t < 3; ++t) {
                const idx h = heights[t];
                if (!(m & h)) continue;
                for (idx j = 0; j < n12; ++j)
                    for (idx i = r; i < r + h; ++i) {
                        const double acc = lanes_accumulate(lanes[t], k, a + i, lda, b + j * ldb);
                        double& cij = c[i + j * ldc];
                        cij = d_fma(acc, alpha, cij);
                    }
                r += h;
            }
        }
    }
}

// REDUCE_4 of the small kernels: ((w0+w1)+(w2+w3)) + ((w4+w5)+(w6+w7)).
SG_HD double reduce_4(const double* w) {
    const double r0 = d_add(w[0], w[1]), r4 = d_add(w[4], w[5]);
    const double r1 = d_add(w[2], w[3]), r5 = d_add(w[6], w[7]);
    const double t0 = d_add(r0, r1), t4 = d_add(r4, r5);
    return d_add(t0, t4);
}

// Eight partial sums over l (lane l % 8).
SG_HD void dot8(idx k, const double* x, idx sx, const double* y, double* w) {
    for (int q = 0; q < 8; ++q) w[q] = 0.0;
    for (idx l = 0; l < k; ++l) w[l & 7] = d_fma(x[l * sx], y[l], w[l & 7]);
}

// Store of a dot-like element: REDUCE_4 (P) or _mm512_reduce_add_pd (G) forms.
SG_HD void dot_store(bool p_type, bool two_rows, const double* w, double alpha, double beta,
                     bool b0, double* cij) {
    if (p_type) {
        const double s = d_mul(alpha, reduce_4(w));
        *cij = b0 ? s : d_fma(*cij, beta, s);
    } else {
        const double g = reduce_add_8(w);
        if (b0)
            *cij = d_mul(alpha, g);
        else if (two_rows)
            *cij = d_fma(beta, *cij, d_mul(alpha, g));
        else
            *cij = d_fma(alpha, g, d_mul(beta, *cij));
    }
}

// Rows i0..M-1 of the NN small kernel in its dot-style block structure (row(i) = a + i,
// stride lda along l).
SG_HD void dot_rows_nn(idx i0, idx M, idx N, idx K, const double* a, idx lda, const double* b,
                       idx ldb, double alpha, double beta, bool b0, double* c, idx ldc) {
    double w[8];
    const idx rel = M - i0;
    const idx m4 = i0 + (rel & ~idx{3});
    const idx m2 = i0 + (rel & ~idx{1});
    const idx n4 = N & ~idx{3};
    idx i = i0;
    for (; i < m4; i += 4)
        for (idx j = 0; j < N; ++j)
            for (idx q = 0; q < 4; ++q) {
                dot8(K, a + (i + q), lda, b + j * ldb, w);
                dot_store(true, false, w, alpha, beta, b0, &c[(i + q) + j * ldc]);
            }
    for (; i < m2; i += 2)
        for (idx j = 0; j < N; ++j)
            for (idx q = 0; q < 2; ++q) {
                dot8(K, a + (i + q), lda, b + j * ldb, w);
                dot_store(j < n4, true, w, alpha, beta, b0, &c[(i + q) + j * ldc]);
            }
    for (; i < M; i += 1)
        for (idx j = 0; j < N; ++j) {
            dot8(K, a + i, lda, b + j * ldb, w);
            dot_store(j < n4, false, w, alpha, beta, b0, &c[i + j * ldc]);
        }
}

// dgemm_small_kernel_nn_skylakex (B0 and beta variants).
SG_HD void small_nn(idx M, idx N, idx K, const double* A, idx lda, double alpha, const double* B,
                    idx ldb, double beta, bool b0, double* C, idx ldc) {
    const int store = b0 ? kStoreMul : kStoreMulBeta;
    const idx m8 = M & ~idx{7};
    chain(m8, N, K, alpha, beta, store, A, lda, B, ldb, C, ldc);
    const idx mm = M - m8;
    if (!mm) return;
    if (mm > 4 || K < 16) {
        chain(mm, N, K, alpha, beta, store, A + m8, lda, B, ldb, C + m8, ldc);
        return;
    }
    dot_rows_nn(m8, M, N, K, A, lda, B, ldb, alpha, beta, b0, C, ldc);
}

// level3.c single-thread driver for TRANSA = TRANSB = 'N' (no packing is needed for the
// column-major views of this case).
SG_HD void gemm_driver_nn(idx M, idx N, idx K, double alpha, const double* a, idx lda,
                          const double* b, idx ldb, double beta, double* c, idx ldc) {
    if (beta != 1.0) {
        for (idx j = 0; j < N; ++j) {
            double* cj = c + j * ldc;
            if (beta == 0.0)
                for (idx i = 0; i < M; ++i) cj[i] = 0.0;
            else
                for (idx i = 0; i < M; ++i) cj[i] = d_mul(cj[i], beta);
        }
    }
    if (K == 0) return;
    if (alpha == 0.0) return;
    for (idx js = 0; js < N; js += kGemmR) {
        const idx min_j = sg_min(N - js, kGemmR);
        idx min_l = 0;
        for (idx ls = 0; ls < K; ls += min_l) {
            min_l = K - ls;
            if (min_l >= kGemmQ * 2)
                min_l = kGemmQ;
            else if (min_l > kGemmQ)
                min_l = ((min_l / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
            const double* bv = b + ls + js * ldb;
            idx min_i = M;
            if (min_i >= kGemmP * 2)
                min_i = kGemmP;
            else if (min_i > kGemmP)
                min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
            // First row block: column chunks of 3*GEMM_UNROLL_N columns, so every element is
            // one FMA chain.
            chain(min_i, min_j, min_l, alpha, 0.0, kStoreFma, a + ls * lda, lda, bv, ldb,
                  c + js * ldc, ldc);
            for (idx is = min_i; is < M; is += min_i) {
                min_i = M - is;
                if (min_i >= kGemmP * 2)
                    min_i = kGemmP;
                else if (min_i > kGemmP)
                    min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
                gemm_kernel(min_i, min_j, min_l, alpha, a + is + ls * lda, lda, bv, ldb,
                            c + is + js * ldc, ldc);
            }
        }
    }
}

// DGEMM('N', 'N') of the 0.3.34 library: small-matrix dispatch of
// dgemm_small_kernel_permit_skylakex.c, else the level-3 driver.
SG_HD void dgemm_nn(idx m, idx n, idx k, double alpha, const double* a, idx lda,
                    const double* b, idx ldb, double beta, double* c, idx ldc) {
    if (m == 0 || n == 0) return;
    const double mnk = d_mul(d_mul(static_cast<double>(m), static_cast<double>(n)),
                             static_cast<double>(k));
    if (!(mnk > 100.0 * 100.0 * 100.0)) {
        small_nn(m, n, k, a, lda, alpha, b, ldb, beta, beta == 0.0, c, ldc);
        return;
    }
    gemm_driver_nn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// ================================================================= GESV
// LASWP_PLUS over columns [col0, col0 + ncols): rows k <-> ipiv[k] - 1 for
// k = k1 - 1 .. k2 - 1, ascending.
SG_HD void laswp_plus(double* a, idx lda, idx col0, idx ncols, idx k1, idx k2,
                      const int32_t* ipiv) {
    for (idx j = col0; j < col0 + ncols; ++j) {
        double* aj = a + j * lda;
        for (idx k = k1 - 1; k <= k2 - 1; ++k) {
            const idx p = static_cast<idx>(ipiv[k]) - 1;
            if (p != k) sg_swap(aj[k], aj[p]);
        }
    }
}

// vfnmadd with the NaN sign rule of the library.
SG_HD double fnmadd(double a, double b, double c) {
    return sg_isnan(a) ? d_fma(a, b, c) : d_fma(-a, b, c);
}

// solve() of kernel/generic/trsm_kernel_LT.c for one diagonal tile.
SG_HD void trsm_solve_lt(idx h, idx ncols, const double* t, idx ldt, double* x, idx ldx, bool unit,
                         const double* inv) {
    for (idx i = 0; i < h; ++i) {
        const double* ti = t + i * ldt;
        for (idx j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            double bb = xj[i];
            if (!unit) bb = d_mul(bb, inv[i]);
            xj[i] = bb;
            for (idx q = i + 1; q < h; ++q) xj[q] = fnmadd(bb, ti[q], xj[q]);
        }
    }
}

// solve() of kernel/generic/trsm_kernel_LN.c.
SG_HD void trsm_solve_ln(idx h, idx ncols, const double* t, idx ldt, double* x, idx ldx,
                         const double* inv) {
    for (idx i = h - 1; i >= 0; --i) {
        const double* ti = t + i * ldt;
        for (idx j = 0; j < ncols; ++j) {
            double* xj = x + j * ldx;
            const double bb = d_mul(xj[i], inv[i]);
            xj[i] = bb;
            for (idx q = 0; q < i; ++q) xj[q] = fnmadd(bb, ti[q], xj[q]);
        }
    }
}

// TRSM_KERNEL_LT: forward solve of rows [row0, row0 + mrows) of X (columns
// [col0, col0 + ncols)) with the lower block whose solved rows start at base; tiles of
// 16 rows, then 8, 4, 2, 1.
SG_HD void trsm_kernel_lt(const double* t, idx ldt, double* x, idx ldx, idx base, idx row0,
                          idx mrows, idx col0, idx ncols, bool unit, const double* inv) {
    if (mrows <= 0 || ncols <= 0) return;
    double* xc = x + col0 * ldx;
    idx r = row0;
    auto tile = [&](idx h) {
        if (r > base)
            chain(h, ncols, r - base, -1.0, 0.0, kStoreFma, t + r + base * ldt, ldt, xc + base,
                  ldx, xc + r, ldx);
        trsm_solve_lt(h, ncols, t + r + r * ldt, ldt, xc + r, ldx, unit,
                      unit ? nullptr : inv + r);
        r += h;
    };
    while (row0 + mrows - r >= 16) tile(16);
    const idx heights[4] = {8, 4, 2, 1};
    for (int q = 0; q < 4; ++q)
        if (mrows & heights[q]) tile(heights[q]);
}

// TRSM_KERNEL_LN: backward solve with the upper block T[base, base + L); remainder tiles
// (1, 2, 4, 8) at the bottom first, then 16-row tiles upwards.
SG_HD void trsm_kernel_ln(const double* t, idx ldt, double* x, idx ldx, idx base, idx L, idx row0,
                          idx mrows, idx col0, idx ncols, const double* inv) {
    if (mrows <= 0 || ncols <= 0) return;
    double* xc = x + col0 * ldx;
    idx kk = mrows + (row0 - base);
    auto tile = [&](idx top_local, idx h) {
        const idx top = row0 + top_local;
        if (L - kk > 0)
            chain(h, ncols, L - kk, -1.0, 0.0, kStoreFma, t + top + (base + kk) * ldt, ldt,
                  xc + base + kk, ldx, xc + top, ldx);
        trsm_solve_ln(h, ncols, t + top + top * ldt, ldt, xc + top, ldx, inv + top);
        kk -= h;
    };
    for (idx h = 1; h < 16; h *= 2)
        if (mrows & h) tile((mrows & ~(h - 1)) - h, h);
    for (idx top = (mrows & ~idx{15}) - 16; top >= 0; top -= 16) tile(top, 16);
}

// getf2_k on columns [offset, offset + n), rows [offset, M); returns the first exactly
// zero pivot (one-based, relative to offset) or 0.
SG_HD int32_t getf2(double* a, idx lda, idx M, idx offset, idx n, int32_t* ipiv) {
    const idx m = M - offset;
    double* ap = a + offset * (lda + 1);
    int32_t info = 0;
    for (idx j = 0; j < n; ++j) {
        double* b = ap + j * lda;
        const idx len = sg_min(j, m);
        for (idx i = 0; i < len; ++i) {
            const idx ip = static_cast<idx>(ipiv[i + offset]) - 1 - offset;
            if (ip != i) sg_swap(b[i], b[ip]);
        }
        for (idx i = 1; i < len; ++i) b[i] = d_sub(b[i], ddot_k(i, ap + i, lda, b, 1));
        if (j < m) {
            dgemv_n(m - j, j, -1.0, ap + j, lda, b, b + j);
            idx jp = j + idamax_k(m - j, b + j);
            if (jp > m) jp = m;
            ipiv[j + offset] = static_cast<int32_t>(jp + offset);
            jp--;
            double temp1 = b[jp];
            if (temp1 != 0.0) {
                if (sg_fabs(temp1) >= DBL_MIN) {
                    temp1 = d_div(1.0, temp1);
                    if (jp != j)
                        for (idx c = 0; c <= j; ++c) sg_swap(ap[j + c * lda], ap[jp + c * lda]);
                    if (j + 1 < m) dscal_k(m - j - 1, temp1, b + j + 1, 0);
                }
            } else {
                if (!info) info = static_cast<int32_t>(j + 1);
            }
        }
    }
    return info;
}

// getrf_single (recursive panel blocking) with an explicit stack; returns the first
// exactly zero pivot (one-based) or 0.
SG_HD int32_t getrf(double* a, idx lda, idx M, idx n0, int32_t* ipiv) {
    struct Frame {
        idx offset, n, mn, blocking, j;
        int32_t info;
        int stage;   // 0: enter, 1: after the panel call
    };
    Frame stack[64];
    int top = 0;
    stack[0] = Frame{0, n0, 0, 0, 0, 0, 0};
    int32_t returned = 0;
    const idx real_gemm_r = kGemmR - sg_max(kGemmP, kGemmQ);
    while (top >= 0) {
        Frame& f = stack[top];
        if (f.stage == 0) {
            const idx m = M - f.offset;
            if (m <= 0 || f.n <= 0) {
                returned = 0;
                --top;
                continue;
            }
            f.mn = sg_min(m, f.n);
            idx blocking = ((f.mn / 2 + kUnrollN - 1) / kUnrollN) * kUnrollN;
            if (blocking > kGemmQ) blocking = kGemmQ;
            if (blocking <= kUnrollN * 2) {
                returned = getf2(a, lda, M, f.offset, f.n, ipiv);
                --top;
                continue;
            }
            f.blocking = blocking;
            f.info = 0;
            f.j = 0;
        } else {
            // The panel of columns [j, j + jb) has been factored; update the trailing
            // columns.
            const idx j = f.j;
            const idx jb = sg_min(f.mn - j, f.blocking);
            const int32_t iinfo = returned;
            if (iinfo && !f.info) f.info = static_cast<int32_t>(iinfo + j);
            if (j + jb < f.n) {
                const idx m = M - f.offset;
                const idx base = f.offset + j;
                for (idx js = j + jb; js < f.n; js += real_gemm_r) {
                    const idx jmin = sg_min(f.n - js, real_gemm_r);
                    laswp_plus(a, lda, f.offset + js, jmin, j + f.offset + 1, j + jb + f.offset,
                               ipiv);
                    for (idx jc = 0; jc < jb; jc += kGemmP) {
                        const idx jcmin = sg_min(jb - jc, kGemmP);
                        trsm_kernel_lt(a, lda, a, lda, base, base + jc, jcmin, f.offset + js,
                                       jmin, true, nullptr);
                    }
                    for (idx is = j + jb; is < m; is += kGemmP) {
                        const idx imin = sg_min(m - is, kGemmP);
                        gemm_kernel(imin, jmin, jb, -1.0, a + (f.offset + is) + base * lda, lda,
                                    a + base + (f.offset + js) * lda, lda,
                                    a + (f.offset + is) + (f.offset + js) * lda, lda);
                    }
                }
            }
            f.j += f.blocking;
        }
        if (f.j < f.mn) {
            const idx jb = sg_min(f.mn - f.j, f.blocking);
            f.stage = 1;
            ++top;
            stack[top] = Frame{f.offset + f.j, jb, 0, 0, 0, 0, 0};
            continue;
        }
        for (idx j = 0; j < f.mn; j += f.blocking) {
            const idx jb = sg_min(f.mn - j, f.blocking);
            laswp_plus(a, lda, f.offset + j, jb, j + jb + f.offset + 1, f.mn + f.offset, ipiv);
        }
        returned = f.info;
        --top;
    }
    return returned;
}

// TRSM_LNLU of driver/level3/trsm_L.c: L X = B, L unit lower (m x m), B m x nrhs.
SG_HD void trsm_lnlu(const double* a, idx lda, double* b, idx ldb, idx m, idx nrhs) {
    for (idx js = 0; js < nrhs; js += kGemmR) {
        const idx min_j = sg_min(nrhs - js, kGemmR);
        for (idx ls = 0; ls < m; ls += kGemmQ) {
            const idx min_l = sg_min(m - ls, kGemmQ);
            const idx min_i = sg_min(min_l, kGemmP);
            trsm_kernel_lt(a, lda, b, ldb, ls, ls, min_i, js, min_j, true, nullptr);
            for (idx is = ls + min_i; is < ls + min_l; is += kGemmP) {
                const idx mi = sg_min(ls + min_l - is, kGemmP);
                trsm_kernel_lt(a, lda, b, ldb, ls, is, mi, js, min_j, true, nullptr);
            }
            for (idx is = ls + min_l; is < m; is += kGemmP) {
                const idx mi = sg_min(m - is, kGemmP);
                gemm_kernel(mi, min_j, min_l, -1.0, a + is + ls * lda, lda, b + ls + js * ldb,
                            ldb, b + is + js * ldb, ldb);
            }
        }
    }
}

// TRSM_LNUN: U X = B, U non-unit upper; inv receives 1 / U(i, i) (m values).
SG_HD void trsm_lnun(const double* a, idx lda, double* b, idx ldb, idx m, idx nrhs, double* inv) {
    for (idx i = 0; i < m; ++i) inv[i] = d_div(1.0, a[i + i * lda]);
    for (idx js = 0; js < nrhs; js += kGemmR) {
        const idx min_j = sg_min(nrhs - js, kGemmR);
        for (idx ls = m; ls > 0; ls -= kGemmQ) {
            const idx min_l = sg_min(ls, kGemmQ);
            const idx base = ls - min_l;
            idx start_is = base;
            while (start_is + kGemmP < ls) start_is += kGemmP;
            const idx min_i = sg_min(ls - start_is, kGemmP);
            trsm_kernel_ln(a, lda, b, ldb, base, min_l, start_is, min_i, js, min_j, inv);
            for (idx is = start_is - kGemmP; is >= base; is -= kGemmP) {
                const idx mi = sg_min(ls - is, kGemmP);
                trsm_kernel_ln(a, lda, b, ldb, base, min_l, is, mi, js, min_j, inv);
            }
            for (idx is = 0; is < base; is += kGemmP) {
                const idx mi = sg_min(base - is, kGemmP);
                gemm_kernel(mi, min_j, min_l, -1.0, a + is + base * lda, lda, b + base + js * ldb,
                            ldb, b + is + js * ldb, ldb);
            }
        }
    }
}

// DGESV (getrf_single, then LASWP and getrs_single); inv: n doubles of workspace.
SG_HD int32_t dgesv(idx n, idx nrhs, double* a, idx lda, int32_t* ipiv, double* b, idx ldb,
                    double* inv) {
    if (n == 0) return 0;
    const int32_t info = getrf(a, lda, n, n, ipiv);
    if (info == 0 && nrhs > 0) {
        laswp_plus(b, ldb, 0, nrhs, 1, n, ipiv);
        if (nrhs == 1) {
            dtrsv_nlu(n, a, lda, b);
            dtrsv_nun(n, a, lda, b);
        } else {
            trsm_lnlu(a, lda, b, ldb, n, nrhs);
            trsm_lnun(a, lda, b, ldb, n, nrhs, inv);
        }
    }
    return info;
}

// =============================================================== DLANGE
// DLANGE for NORM = 'M' (max_abs = true) and NORM = '1'.
SG_HD double dlange(bool max_abs, idx m, idx n, const double* a, idx lda) {
    if (sg_min(m, n) == 0) return 0.0;
    double value = 0.0;
    if (max_abs) {
        for (idx j = 0; j < n; ++j)
            for (idx i = 0; i < m; ++i) {
                const double temp = sg_fabs(a[i + j * lda]);
                if (value < temp || sg_isnan(temp)) value = temp;
            }
        return value;
    }
    for (idx j = 0; j < n; ++j) {
        double sum = 0.0;
        for (idx i = 0; i < m; ++i) sum = d_add(sum, sg_fabs(a[i + j * lda]));
        if (value < sum || sg_isnan(sum)) value = sum;
    }
    return value;
}

// =============================================================== DGECON
constexpr double kSafeMin = 0x1p-1022;   // DLAMCH('S')
constexpr double kPrecision = 0x1p-52;   // DLAMCH('P')
constexpr double kOverflow = DBL_MAX;    // DLAMCH('O')

// gfortran MAX / MIN of two reals.
SG_HD double max_of_two(double a, double b) { return (a >= b || b != b) ? a : b; }
SG_HD double min_of_two(double a, double b) { return (a <= b || b != b) ? a : b; }

// Sign of DLACN2: +1 for x >= 0 (also -0), -1 otherwise (also NaN), the value NINT gives for
// the stored +-1.0. Taken from the comparison itself, not by converting the stored +-1.0 to an
// integer: with the double-to-integer conversion, ptxas (CUDA 13.2, -O2 and above) reused the
// conversion result of an earlier element of the unrolled sign loops when the select of +-1.0
// rewrote only the high word of the same register pair, so the device stored a wrong sign.
SG_HD int32_t dlacn2_sign(double x) { return (x >= 0.0) ? 1 : -1; }

// DLACN2 (reverse communication), one-based ISAVE semantics.
SG_HD void dlacn2(idx n, double* v, double* x, int32_t* isgn, double& est, int& kase,
                  idx* isave) {
    const idx itmax = 5;
    if (kase == 0) {
        for (idx i = 0; i < n; ++i) x[i] = d_div(1.0, static_cast<double>(n));
        kase = 1;
        isave[0] = 1;
        return;
    }
    auto label50 = [&]() {
        for (idx i = 0; i < n; ++i) x[i] = 0.0;
        x[isave[1] - 1] = 1.0;
        kase = 1;
        isave[0] = 3;
    };
    auto label120 = [&]() {
        double altsgn = 1.0;
        for (idx i = 1; i <= n; ++i) {
            x[i - 1] = d_mul(altsgn, d_add(1.0, d_div(static_cast<double>(i - 1),
                                                      static_cast<double>(n - 1))));
            altsgn = -altsgn;
        }
        kase = 1;
        isave[0] = 5;
    };
    switch (isave[0]) {
        case 1: {
            if (n == 1) {
                v[0] = x[0];
                est = sg_fabs(v[0]);
                kase = 0;
                return;
            }
            est = dasum(n, x);
            for (idx i = 0; i < n; ++i) {
                const int32_t sign = dlacn2_sign(x[i]);
                x[i] = (sign > 0) ? 1.0 : -1.0;
                isgn[i] = sign;
            }
            kase = 2;
            isave[0] = 2;
            return;
        }
        case 2: {
            isave[1] = idamax(n, x);
            isave[2] = 2;
            label50();
            return;
        }
        case 3: {
            dcopy(n, x, v);
            const double estold = est;
            est = dasum(n, v);
            bool changed = false;
            for (idx i = 0; i < n; ++i) {
                if (dlacn2_sign(x[i]) != isgn[i]) {
                    changed = true;
                    break;
                }
            }
            if (!changed || est <= estold) {
                label120();
                return;
            }
            for (idx i = 0; i < n; ++i) {
                const int32_t sign = dlacn2_sign(x[i]);
                x[i] = (sign > 0) ? 1.0 : -1.0;
                isgn[i] = sign;
            }
            kase = 2;
            isave[0] = 4;
            return;
        }
        case 4: {
            const idx jlast = isave[1];
            isave[1] = idamax(n, x);
            if ((x[jlast - 1] != sg_fabs(x[isave[1] - 1])) && (isave[2] < itmax)) {
                isave[2] = isave[2] + 1;
                label50();
                return;
            }
            label120();
            return;
        }
        case 5: {
            const double temp =
                d_mul(2.0, d_div(dasum(n, x), static_cast<double>(3 * n)));
            if (temp > est) {
                dcopy(n, x, v);
                est = temp;
            }
            kase = 0;
            return;
        }
        default:
            kase = 0;
            return;
    }
}

// DLATRS for the four (uplo, trans, diag) combinations of DGECON.
SG_HD void dlatrs(char uplo, char trans, char diag, char normin, idx n, const double* a, idx lda,
                  double* x, double& scale, double* cnorm, int& info) {
    info = 0;
    const bool upper = (uplo == 'U');
    const bool notran = (trans == 'N');
    const bool nounit = (diag == 'N');
    scale = 1.0;
    if (n == 0) return;
    auto A = [&](idx i, idx j) -> double { return a[(i - 1) + (j - 1) * lda]; };
    auto X = [&](idx i) -> double& { return x[i - 1]; };
    auto CN = [&](idx i) -> double& { return cnorm[i - 1]; };
    const double smlnum = d_div(kSafeMin, kPrecision);
    const double bignum = d_div(1.0, smlnum);
    if (normin == 'N') {
        if (upper) {
            for (idx j = 1; j <= n; ++j) CN(j) = dasum(j - 1, &a[(j - 1) * lda]);
        } else {
            for (idx j = 1; j <= n - 1; ++j) CN(j) = dasum(n - j, &a[j + (j - 1) * lda]);
            CN(n) = 0.0;
        }
    }
    const idx imax = idamax(n, cnorm);
    double tmax = CN(imax);
    double tscal;
    if (tmax <= bignum) {
        tscal = 1.0;
    } else {
        if (tmax <= kOverflow) {
            tscal = d_div(1.0, d_mul(smlnum, tmax));
            dscal(n, tscal, cnorm);
        } else {
            tmax = 0.0;
            if (upper) {
                for (idx j = 2; j <= n; ++j)
                    tmax = max_of_two(dlange(true, j - 1, 1, &a[(j - 1) * lda], 1), tmax);
            } else {
                for (idx j = 1; j <= n - 1; ++j)
                    tmax = max_of_two(dlange(true, n - j, 1, &a[j + (j - 1) * lda], 1), tmax);
            }
            if (tmax <= kOverflow) {
                tscal = d_div(1.0, d_mul(smlnum, tmax));
                for (idx j = 1; j <= n; ++j) {
                    if (CN(j) <= kOverflow) {
                        CN(j) = d_mul(CN(j), tscal);
                    } else {
                        CN(j) = 0.0;
                        if (upper) {
                            for (idx i = 1; i <= j - 1; ++i)
                                CN(j) = d_add(CN(j), d_mul(tscal, sg_fabs(A(i, j))));
                        } else {
                            for (idx i = j + 1; i <= n; ++i)
                                CN(j) = d_add(CN(j), d_mul(tscal, sg_fabs(A(i, j))));
                        }
                    }
                }
            } else {
                dtrsv(uplo, trans, diag, n, a, lda, x);
                return;
            }
        }
    }
    idx j = idamax(n, x);
    double xmax = sg_fabs(X(j));
    double xbnd = xmax;
    double grow = 0.0;
    idx jfirst, jlast, jinc;
    if (notran) {
        if (upper) {
            jfirst = n;
            jlast = 1;
            jinc = -1;
        } else {
            jfirst = 1;
            jlast = n;
            jinc = 1;
        }
        if (tscal != 1.0) {
            grow = 0.0;
        } else if (nounit) {
            grow = d_div(1.0, max_of_two(xbnd, smlnum));
            xbnd = grow;
            bool jumped = false;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    jumped = true;
                    break;
                }
                const double tjj = sg_fabs(A(j, j));
                xbnd = min_of_two(xbnd, d_mul(min_of_two(1.0, tjj), grow));
                if (d_add(tjj, CN(j)) >= smlnum)
                    grow = d_mul(grow, d_div(tjj, d_add(tjj, CN(j))));
                else
                    grow = 0.0;
            }
            if (!jumped) grow = xbnd;
        } else {
            grow = min_of_two(1.0, d_div(1.0, max_of_two(xbnd, smlnum)));
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) break;
                grow = d_mul(grow, d_div(1.0, d_add(1.0, CN(j))));
            }
        }
    } else {
        if (upper) {
            jfirst = 1;
            jlast = n;
            jinc = 1;
        } else {
            jfirst = n;
            jlast = 1;
            jinc = -1;
        }
        if (tscal != 1.0) {
            grow = 0.0;
        } else if (nounit) {
            grow = d_div(1.0, max_of_two(xbnd, smlnum));
            xbnd = grow;
            bool jumped = false;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    jumped = true;
                    break;
                }
                const double xj = d_add(1.0, CN(j));
                grow = min_of_two(grow, d_div(xbnd, xj));
                const double tjj = sg_fabs(A(j, j));
                if (xj > tjj) xbnd = d_mul(xbnd, d_div(tjj, xj));
            }
            if (!jumped) grow = min_of_two(grow, xbnd);
        } else {
            grow = min_of_two(1.0, d_div(1.0, max_of_two(xbnd, smlnum)));
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) break;
                const double xj = d_add(1.0, CN(j));
                grow = d_div(grow, xj);
            }
        }
    }
    if (d_mul(grow, tscal) > smlnum) {
        dtrsv(uplo, trans, diag, n, a, lda, x);
    } else {
        if (xmax > bignum) {
            scale = d_div(bignum, xmax);
            dscal(n, scale, x);
            xmax = bignum;
        }
        if (notran) {
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                double xj = sg_fabs(X(j));
                double tjjs;
                bool skip = false;
                if (nounit) {
                    tjjs = d_mul(A(j, j), tscal);
                } else {
                    tjjs = tscal;
                    if (tscal == 1.0) skip = true;
                }
                if (!skip) {
                    const double tjj = sg_fabs(tjjs);
                    if (tjj > smlnum) {
                        if (tjj < 1.0) {
                            if (xj > d_mul(tjj, bignum)) {
                                const double rec = d_div(1.0, xj);
                                dscal(n, rec, x);
                                scale = d_mul(scale, rec);
                                xmax = d_mul(xmax, rec);
                            }
                        }
                        X(j) = d_div(X(j), tjjs);
                        xj = sg_fabs(X(j));
                    } else if (tjj > 0.0) {
                        if (xj > d_mul(tjj, bignum)) {
                            double rec = d_div(d_mul(tjj, bignum), xj);
                            if (CN(j) > 1.0) rec = d_div(rec, CN(j));
                            dscal(n, rec, x);
                            scale = d_mul(scale, rec);
                            xmax = d_mul(xmax, rec);
                        }
                        X(j) = d_div(X(j), tjjs);
                        xj = sg_fabs(X(j));
                    } else {
                        for (idx i = 1; i <= n; ++i) X(i) = 0.0;
                        X(j) = 1.0;
                        xj = 1.0;
                        scale = 0.0;
                        xmax = 0.0;
                    }
                }
                if (xj > 1.0) {
                    double rec = d_div(1.0, xj);
                    if (CN(j) > d_mul(d_sub(bignum, xmax), rec)) {
                        rec = d_mul(rec, 0.5);
                        dscal(n, rec, x);
                        scale = d_mul(scale, rec);
                    }
                } else if (d_mul(xj, CN(j)) > d_sub(bignum, xmax)) {
                    dscal(n, 0.5, x);
                    scale = d_mul(scale, 0.5);
                }
                if (upper) {
                    if (j > 1) {
                        daxpy(j - 1, d_mul(-X(j), tscal), &a[(j - 1) * lda], x);
                        const idx i = idamax(j - 1, x);
                        xmax = sg_fabs(X(i));
                    }
                } else {
                    if (j < n) {
                        daxpy(n - j, d_mul(-X(j), tscal), &a[j + (j - 1) * lda], &X(j + 1));
                        const idx i = j + idamax(n - j, &X(j + 1));
                        xmax = sg_fabs(X(i));
                    }
                }
            }
        } else {
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                double xj = sg_fabs(X(j));
                double uscal = tscal;
                double rec = d_div(1.0, max_of_two(xmax, 1.0));
                double tjjs = 0.0;
                if (CN(j) > d_mul(d_sub(bignum, xj), rec)) {
                    rec = d_mul(rec, 0.5);
                    if (nounit)
                        tjjs = d_mul(A(j, j), tscal);
                    else
                        tjjs = tscal;
                    const double tjj = sg_fabs(tjjs);
                    if (tjj > 1.0) {
                        rec = min_of_two(1.0, d_mul(rec, tjj));
                        uscal = d_div(uscal, tjjs);
                    }
                    if (rec < 1.0) {
                        dscal(n, rec, x);
                        scale = d_mul(scale, rec);
                        xmax = d_mul(xmax, rec);
                    }
                }
                double sumj = 0.0;
                if (uscal == 1.0) {
                    if (upper)
                        sumj = ddot_k(j - 1, &a[(j - 1) * lda], 1, x, 1);
                    else if (j < n)
                        sumj = ddot_k(n - j, &a[j + (j - 1) * lda], 1, &X(j + 1), 1);
                } else {
                    if (upper) {
                        for (idx i = 1; i <= j - 1; ++i)
                            sumj = d_add(sumj, d_mul(d_mul(A(i, j), uscal), X(i)));
                    } else if (j < n) {
                        for (idx i = j + 1; i <= n; ++i)
                            sumj = d_add(sumj, d_mul(d_mul(A(i, j), uscal), X(i)));
                    }
                }
                if (uscal == tscal) {
                    X(j) = d_sub(X(j), sumj);
                    xj = sg_fabs(X(j));
                    bool skip = false;
                    if (nounit) {
                        tjjs = d_mul(A(j, j), tscal);
                    } else {
                        tjjs = tscal;
                        if (tscal == 1.0) skip = true;
                    }
                    if (!skip) {
                        const double tjj = sg_fabs(tjjs);
                        if (tjj > smlnum) {
                            if (tjj < 1.0) {
                                if (xj > d_mul(tjj, bignum)) {
                                    const double rr = d_div(1.0, xj);
                                    dscal(n, rr, x);
                                    scale = d_mul(scale, rr);
                                    xmax = d_mul(xmax, rr);
                                }
                            }
                            X(j) = d_div(X(j), tjjs);
                        } else if (tjj > 0.0) {
                            if (xj > d_mul(tjj, bignum)) {
                                const double rr = d_div(d_mul(tjj, bignum), xj);
                                dscal(n, rr, x);
                                scale = d_mul(scale, rr);
                                xmax = d_mul(xmax, rr);
                            }
                            X(j) = d_div(X(j), tjjs);
                        } else {
                            for (idx i = 1; i <= n; ++i) X(i) = 0.0;
                            X(j) = 1.0;
                            scale = 0.0;
                            xmax = 0.0;
                        }
                    }
                } else {
                    X(j) = d_sub(d_div(X(j), tjjs), sumj);
                }
                xmax = max_of_two(xmax, sg_fabs(X(j)));
            }
        }
        scale = d_div(scale, tscal);
    }
    if (tscal != 1.0) dscal(n, d_div(1.0, tscal), cnorm);
}

// DRSCL (DLABAD is a no-op for IEEE binary64).
SG_HD void drscl(idx n, double sa, double* sx) {
    if (n <= 0) return;
    const double smlnum = kSafeMin;
    const double bignum = d_div(1.0, smlnum);
    double cden = sa;
    double cnum = 1.0;
    for (;;) {
        const double cden1 = d_mul(cden, smlnum);
        const double cnum1 = d_div(cnum, bignum);
        double mul;
        bool done;
        if (sg_fabs(cden1) > sg_fabs(cnum) && cnum != 0.0) {
            mul = smlnum;
            done = false;
            cden = cden1;
        } else if (sg_fabs(cnum1) > sg_fabs(cden)) {
            mul = bignum;
            done = false;
            cnum = cnum1;
        } else {
            mul = d_div(cnum, cden);
            done = true;
        }
        dscal(n, mul, sx);
        if (done) break;
    }
}

// DGECON with NORM = '1' on the LU factors of a. work: 4n doubles, iwork: n values.
// Returns INFO (0, or 1 for an infinite or NaN estimate, or -5 for an invalid norm).
SG_HD int dgecon_one_norm(idx n, const double* a, idx lda, double anorm, double* rcond,
                          double* work, int32_t* iwork) {
    int info = 0;
    if (anorm < 0.0) return -5;
    *rcond = 0.0;
    if (n == 0) {
        *rcond = 1.0;
        return 0;
    } else if (anorm == 0.0) {
        return 0;
    } else if (sg_isnan(anorm)) {
        *rcond = anorm;
        return -5;
    } else if (anorm > kOverflow) {
        return -5;
    }
    const double smlnum = kSafeMin;
    double ainvnm = 0.0;
    char normin = 'N';
    const int kase1 = 1;
    int kase = 0;
    idx isave[3] = {0, 0, 0};
    double sl = 1.0, su = 1.0;
    for (;;) {
        dlacn2(n, work + n, work, iwork, ainvnm, kase, isave);
        if (kase == 0) break;
        if (kase == kase1) {
            dlatrs('L', 'N', 'U', normin, n, a, lda, work, sl, work + 2 * n, info);
            dlatrs('U', 'N', 'N', normin, n, a, lda, work, su, work + 3 * n, info);
        } else {
            dlatrs('U', 'T', 'N', normin, n, a, lda, work, su, work + 3 * n, info);
            dlatrs('L', 'T', 'U', normin, n, a, lda, work, sl, work + 2 * n, info);
        }
        const double scale = d_mul(sl, su);
        normin = 'Y';
        if (scale != 1.0) {
            const idx ix = idamax(n, work);
            if (scale < d_mul(sg_fabs(work[ix - 1]), smlnum) || scale == 0.0) return info;
            drscl(n, scale, work);
        }
    }
    if (ainvnm != 0.0) {
        *rcond = d_div(d_div(1.0, ainvnm), anorm);
    } else {
        return 1;
    }
    if (sg_isnan(*rcond) || *rcond > kOverflow) info = 1;
    return info;
}

// ====================================================== pair solve and policy
// Status of one cluster pair (0 = success). The host turns a status into the error
// message of the pair; detail carries the INFO value where one is reported.
enum PairStatus : int32_t {
    kPairOk = 0,
    kPairNonfiniteCovariance = 1,
    kPairNonfiniteCenters = 2,
    kPairExactlySingular = 3,
    kPairConditionFailed = 4,
    kPairNonfiniteCondition = 5,
    kPairBelowEpsilon = 6,
    kPairNonfiniteDistance = 8,
    kPairRegularizedSingular = 9,
    kPairInvalidQuadratic = 10,
};

// Workspace of one pair solve (d = dimension). Each array starts on a 64-byte boundary.
struct PairWork {
    double* factor;     // d*d: S on entry (column-major), LU factors on exit
    double* inverse;    // d*d: S^-1 on exit
    double* inv_diag;   // d
    double* cond_work;  // 4d
    double* left;       // d: delta^T S^-1
    int32_t* pivots;    // d
    int32_t* iwork;     // d
};

// Doubles of one PairWork array of n values, padded to 64 bytes.
SG_HD idx padded_doubles(idx n) { return (n + 7) & ~idx{7}; }

// Bytes of the workspace of one pair solve of dimension d (the arrays of PairWork and the
// center difference, each on a 64-byte boundary), and its binding to a base address.
SG_HD int64_t pair_work_bytes(int64_t d) {
    return 8 * (2 * padded_doubles(d * d) + 4 * padded_doubles(d) + padded_doubles(4 * d)) +
           2 * 8 * padded_doubles((d + 1) / 2);
}

SG_HD PairWork bind_pair_work(unsigned char* base, int64_t d, double** delta) {
    double* p = reinterpret_cast<double*>(base);
    PairWork w;
    w.factor = p;
    p += padded_doubles(d * d);
    w.inverse = p;
    p += padded_doubles(d * d);
    w.inv_diag = p;
    p += padded_doubles(d);
    w.cond_work = p;
    p += padded_doubles(4 * d);
    w.left = p;
    p += padded_doubles(d);
    *delta = p;
    p += padded_doubles(d);
    w.pivots = reinterpret_cast<int32_t*>(p);
    p += padded_doubles((d + 1) / 2);
    w.iwork = reinterpret_cast<int32_t*>(p);
    return w;
}

// Quadratic form delta^T S^-1 delta of the reference: the row vector delta^T S^-1 from one
// DGEMM, then that row times delta from a second DGEMM.
SG_HD double quadratic_form(idx d, const double* delta, const double* inverse, double* left) {
    dgemm_nn(1, d, d, 1.0, delta, 1, inverse, d, 0.0, left, 1);
    double quadratic = 0.0;
    dgemm_nn(1, 1, d, 1.0, left, 1, delta, d, 0.0, &quadratic, 1);
    return quadratic;
}

// Reference solve of one pair. work.factor holds S (column-major). Writes the reciprocal
// condition number, raises the error below DBL_EPSILON before the quadratic form (on both
// devices, which compute the same reciprocal condition number), and on success writes the
// distance sqrt(delta^T S^-1 delta).
SG_HD int32_t reference_pair_solve(idx d, const double* delta, const PairWork& work,
                                   double* rcond_out, double* distance_out, int32_t* detail) {
    *detail = 0;
    for (idx i = 0; i < d * d; ++i)
        if (!sg_isfinite(work.factor[i])) return kPairNonfiniteCovariance;
    for (idx i = 0; i < d; ++i)
        if (!sg_isfinite(delta[i])) return kPairNonfiniteCenters;
    for (idx i = 0; i < d * d; ++i) work.inverse[i] = 0.0;
    for (idx i = 0; i < d; ++i) work.inverse[i * d + i] = 1.0;
    const double matrix_norm = dlange(false, d, d, work.factor, d);
    const int32_t info = dgesv(d, d, work.factor, d, work.pivots, work.inverse, d, work.inv_diag);
    if (info > 0) {
        *detail = info;
        return kPairExactlySingular;
    }
    for (idx i = 0; i < 4 * d; ++i) work.cond_work[i] = 0.0;
    for (idx i = 0; i < d; ++i) work.iwork[i] = 0;
    double rcond = 0.0;
    const int cinfo = dgecon_one_norm(d, work.factor, d, matrix_norm, &rcond, work.cond_work,
                                      work.iwork);
    *rcond_out = rcond;
    if (cinfo != 0) {
        *detail = cinfo;
        return kPairConditionFailed;
    }
    if (!sg_isfinite(rcond)) return kPairNonfiniteCondition;
    if (rcond < DBL_EPSILON) return kPairBelowEpsilon;
    const double quadratic = quadratic_form(d, delta, work.inverse, work.left);
    const double distance = d_sqrt(quadratic);
    *distance_out = distance;
    if (!sg_isfinite(distance)) return kPairNonfiniteDistance;
    return kPairOk;
}

// Rank test of the regularized policy for a symmetric d x d matrix a (row- or
// column-major; overwritten). The singular values of a symmetric matrix are the absolute
// values of its eigenvalues, computed here by the cyclic Jacobi method (Rutishauser 1971;
// Golub and Van Loan, Matrix Computations, section 8.5): sweeps over the pairs
// (p, q), p < q, in row order; the rotation that zeroes a[p][q] uses
// tau = (a_qq - a_pp) / (2 a_pq), t = sign(tau) / (|tau| + sqrt(1 + tau^2)) (t = 1/(2 tau)
// for |tau| > 1e150), c = 1 / sqrt(1 + t^2), s = t c; after three sweeps an off-diagonal
// entry with |a_pp| + 100 |a_pq| == |a_pp| and |a_qq| + 100 |a_pq| == |a_qq| is set to 0.
// The iteration stops after a sweep without rotation, at most 100 sweeps. The matrix is
// rank deficient when an entry is not finite, the iteration does not stop, the largest
// singular value is at most DBL_EPSILON, or the smallest is at most 1e-12 times the
// largest.
SG_HD bool rank_deficient(idx d, double* a) {
    for (idx i = 0; i < d * d; ++i)
        if (!sg_isfinite(a[i])) return true;
    bool converged = d == 1;
    for (int sweep = 0; sweep < 100 && !converged; ++sweep) {
        bool rotated = false;
        for (idx p = 0; p + 1 < d; ++p) {
            for (idx q = p + 1; q < d; ++q) {
                const double apq = a[p * d + q];
                if (apq == 0.0) continue;
                const double app = a[p * d + p];
                const double aqq = a[q * d + q];
                const double g = d_mul(100.0, sg_fabs(apq));
                if (sweep > 2 && d_add(sg_fabs(app), g) == sg_fabs(app) &&
                    d_add(sg_fabs(aqq), g) == sg_fabs(aqq)) {
                    a[p * d + q] = 0.0;
                    a[q * d + p] = 0.0;
                    continue;
                }
                const double tau = d_div(d_sub(aqq, app), d_mul(2.0, apq));
                double t;
                if (sg_fabs(tau) > 1e150) {
                    t = d_div(0.5, tau);
                } else {
                    const double root = d_sqrt(d_add(1.0, d_mul(tau, tau)));
                    const double magnitude = d_div(1.0, d_add(sg_fabs(tau), root));
                    t = tau < 0.0 ? -magnitude : magnitude;
                }
                const double c = d_div(1.0, d_sqrt(d_add(1.0, d_mul(t, t))));
                const double s = d_mul(t, c);
                for (idx k = 0; k < d; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a[k * d + p];
                    const double akq = a[k * d + q];
                    const double new_kp = d_sub(d_mul(c, akp), d_mul(s, akq));
                    const double new_kq = d_add(d_mul(s, akp), d_mul(c, akq));
                    a[k * d + p] = new_kp;
                    a[p * d + k] = new_kp;
                    a[k * d + q] = new_kq;
                    a[q * d + k] = new_kq;
                }
                a[p * d + p] = d_sub(app, d_mul(t, apq));
                a[q * d + q] = d_add(aqq, d_mul(t, apq));
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;
                rotated = true;
            }
        }
        if (!rotated) converged = true;
    }
    if (!converged) return true;
    double largest = sg_fabs(a[0]);
    double smallest = largest;
    for (idx i = 1; i < d; ++i) {
        const double v = sg_fabs(a[i * d + i]);
        if (v > largest) largest = v;
        if (v < smallest) smallest = v;
    }
    return !sg_isfinite(largest) || !sg_isfinite(smallest) || largest <= DBL_EPSILON ||
           smallest <= d_mul(1e-12, largest);
}

// Regularized policy for one pair. work.factor holds S (column-major). The pair is
// regularized when full && structural_dof < d or rank_deficient(S); then
// S + 1e-8 * max(max_i |S_ii|, DBL_EPSILON) * I is solved instead of S (the maximum
// propagates NaN). The solve and the quadratic form are those of reference_pair_solve; no
// threshold applies to the reciprocal condition number, which is not computed.
SG_HD int32_t regularized_pair_solve(idx d, const double* delta, const PairWork& work, bool full,
                                     idx structural_dof, double* distance_out,
                                     bool* regularized_out, int32_t* detail) {
    *detail = 0;
    bool regularize = full && structural_dof < d;
    if (!regularize) {
        for (idx i = 0; i < d * d; ++i) work.inverse[i] = work.factor[i];
        regularize = rank_deficient(d, work.inverse);
    }
    *regularized_out = regularize;
    if (regularize) {
        double largest = sg_fabs(work.factor[0]);
        for (idx i = 1; i < d; ++i) {
            const double v = sg_fabs(work.factor[i * d + i]);
            if (sg_isnan(largest)) break;
            if (sg_isnan(v) || v > largest) largest = v;
        }
        const double scale = largest < DBL_EPSILON ? DBL_EPSILON : largest;
        // S + ridge * I with the identity entries multiplied by the ridge (a NaN ridge
        // reaches every entry).
        const double ridge = d_mul(1e-8, scale);
        for (idx column = 0; column < d; ++column)
            for (idx row = 0; row < d; ++row)
                work.factor[column * d + row] = d_add(
                    work.factor[column * d + row], d_mul(ridge, row == column ? 1.0 : 0.0));
    }
    for (idx i = 0; i < d * d; ++i) work.inverse[i] = 0.0;
    for (idx i = 0; i < d; ++i) work.inverse[i * d + i] = 1.0;
    const int32_t info = dgesv(d, d, work.factor, d, work.pivots, work.inverse, d, work.inv_diag);
    if (info > 0) {
        *detail = info;
        return kPairRegularizedSingular;
    }
    const double quadratic = quadratic_form(d, delta, work.inverse, work.left);
    if (!(sg_isfinite(quadratic) && quadratic >= 0.0)) return kPairInvalidQuadratic;
    *distance_out = d_sqrt(quadratic);
    return kPairOk;
}

// Euclidean distance of two center rows (the simple distance method): the squared
// differences summed in coordinate order, then the square root.
SG_HD double simple_distance(idx d, const double* left, const double* right) {
    double squared = 0.0;
    for (idx c = 0; c < d; ++c) {
        const double difference = d_sub(left[c], right[c]);
        squared = d_add(squared, d_mul(difference, difference));
    }
    return d_sqrt(squared);
}

// Positive-distance floor of a K x K distance matrix (row-major): floor = (smallest
// positive entry) / 1e6, the diagonal set to 0 and every other entry raised to the floor
// (std::max order). With no positive entry the floor is +inf.
SG_HD void floor_distances(idx k, const double* raw, double* floored) {
    double minimum_positive = sg_infinity();
    for (idx i = 0; i < k * k; ++i) {
        const double value = raw[i];
        if (value > 0.0 && value < minimum_positive) minimum_positive = value;
    }
    const double floor = d_div(minimum_positive, 1.0e6);
    for (idx row = 0; row < k; ++row)
        for (idx column = 0; column < k; ++column) {
            const double value = raw[row * k + column];
            floored[row * k + column] = row == column ? 0.0 : (value < floor ? floor : value);
        }
}

}  // namespace tnx_pt::slingshot_geometry
