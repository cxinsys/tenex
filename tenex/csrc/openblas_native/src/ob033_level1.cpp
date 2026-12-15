// Level-1 kernels of OpenBLAS 0.3.33 for the Cooperlake/SkylakeX core
// (KERNEL.COOPERLAKE -> KERNEL.SKYLAKEX -> KERNEL.HASWELL -> KERNEL):
//   dasum.c + dasum_microk_skylakex-2.c, ddot.c + ddot_microk_skylakex-2.c,
//   daxpy.c + daxpy_microk_skylakex-2.c, dscal.c + dscal_microk_skylakex-2.c,
//   iamax_sse2.S (USE_ABS), copy_sse2.S,
// and the argument handling of interface/{asum,dot,axpy,scal,imax,copy}.c.
// The C kernels are compiled by OpenBLAS with -march=cooperlake, so GCC
// contracts a*b+c into vfmadd; those places are explicit std::fma here.
// Compile with -ffp-contract=off.
//
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, Copyright (c) 2011-2014, The
// OpenBLAS Project; iamax_sse2.S and copy_sse2.S BSD, Copyright 2009, 2010
// The University of Texas at Austin). See THIRD_PARTY_NOTICES.
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "ob033_internal.h"

namespace tnx_ob033 {
namespace detail {

namespace {

// ABS_K of dasum.c: (a > 0) ? a : -a  (so ABS_K(+0) = -0).
inline double abs_k(double a) { return a > 0 ? a : -a; }
// andpd with 0x7fff...: clears the sign bit.
inline double abs_mask(double a) { return std::fabs(a); }

// GCC's _mm512_reduce_add_pd: ((w4+w0) + (w6+w2)) + ((w5+w1) + (w7+w3)).
inline double reduce_add_gcc8(const double* w) {
    const double t0 = w[4] + w[0], t1 = w[5] + w[1], t2 = w[6] + w[2], t3 = w[7] + w[3];
    const double u0 = t2 + t0, u1 = t3 + t1;
    return u0 + u1;
}

// dasum_kernel of dasum_microk_skylakex-2.c (contiguous x).
double dasum_kernel_skylakex(blaslong n, const double* x1) {
    double sumf = 0.0;
    if (n >= 256) {
        const blaslong align_512 =
            ((64 - (static_cast<blaslong>(reinterpret_cast<std::uintptr_t>(x1)) & 0x3f)) >> 3) & 0x7;
        for (blaslong i = 0; i < align_512; ++i) sumf += abs_k(x1[i]);
        n -= align_512;
        x1 += align_512;
    }
    const blaslong tail_sse = n & ~blaslong{7};
    const blaslong tail_avx512 = n & ~blaslong{255};
    if (n >= 256) {
        double acc[4][8] = {};
        for (blaslong i = 0; i < tail_avx512; i += 32)
            for (int v = 0; v < 4; ++v)
                for (int l = 0; l < 8; ++l) acc[v][l] = acc[v][l] + abs_mask(x1[i + 8 * v + l]);
        double sum8[8];
        for (int l = 0; l < 8; ++l) sum8[l] = ((acc[0][l] + acc[1][l]) + acc[2][l]) + acc[3][l];
        sumf += reduce_add_gcc8(sum8);
    }
    if (n >= 8) {
        double acc[4][2] = {};
        for (blaslong i = tail_avx512; i < tail_sse; i += 8)
            for (int v = 0; v < 4; ++v)
                for (int l = 0; l < 2; ++l) acc[v][l] = acc[v][l] + abs_mask(x1[i + 2 * v + l]);
        double s[2];
        for (int l = 0; l < 2; ++l) s[l] = ((acc[0][l] + acc[1][l]) + acc[2][l]) + acc[3][l];
        sumf += s[0] + s[1];  // _mm_hadd_pd lane 0
    }
    for (blaslong i = tail_sse; i < n; ++i) sumf += abs_k(x1[i]);
    return sumf;
}

// ddot_kernel_8 of ddot_microk_skylakex-2.c, n % 16 == 0.
double ddot_kernel_skylakex(blaslong n, const double* x, const double* y) {
    double acc[4][4] = {};
    blaslong i = 0;
    const blaslong n32 = n & ~blaslong{31};
    double acc5[4][8] = {};
    for (; i < n32; i += 32)
        for (int v = 0; v < 4; ++v)
            for (int l = 0; l < 8; ++l)
                acc5[v][l] = std::fma(x[i + 8 * v + l], y[i + 8 * v + l], acc5[v][l]);
    for (int v = 0; v < 4; ++v)
        for (int l = 0; l < 4; ++l) acc[v][l] = acc5[v][l] + acc5[v][l + 4];
    for (; i < n; i += 16)
        for (int v = 0; v < 4; ++v)
            for (int l = 0; l < 4; ++l)
                acc[v][l] = std::fma(x[i + 4 * v + l], y[i + 4 * v + l], acc[v][l]);
    double s[4];
    for (int l = 0; l < 4; ++l) s[l] = ((acc[0][l] + acc[1][l]) + acc[2][l]) + acc[3][l];
    const double h0 = s[0] + s[2], h1 = s[1] + s[3];
    return h0 + h1;
}

}  // namespace

// ------------------------------------------------------------------ DASUM
double dasum_k(blaslong n, const double* x, blaslong incx) {
    double sumf = 0.0;
    if (n <= 0 || incx <= 0) return sumf;
    if (incx == 1) return dasum_kernel_skylakex(n, x);
    const blaslong nn = n * incx;
    for (blaslong i = 0; i < nn; i += incx) sumf += abs_k(x[i]);
    return sumf;
}

double dasum_f(blasint n, const double* x, blasint incx) {
    if (n <= 0) return 0.0;
    return dasum_k(n, x, incx);
}

// ------------------------------------------------------------------- DDOT
double ddot_k(blaslong n, const double* x, blaslong incx, const double* y, blaslong incy) {
    double dot = 0.0;
    if (n <= 0) return dot;
    if (incx == 1 && incy == 1) {
        const blaslong n1 = n & -16;
        if (n1) dot = ddot_kernel_skylakex(n1, x, y);
        // Tail "while (i < n) dot += y[i] * x[i];" as GCC 14 vectorized it
        // for -march=cooperlake (in-order reduction): a block of 8 and then
        // a block of 4 products rounded separately and added in order, the
        // last 1..3 terms fused (scalar epilogue vfmadd231sd).
        blaslong i = n1;
        blaslong r = n - n1;
        if (r >= 8) {
            for (int q = 0; q < 8; ++q) dot = dot + x[i + q] * y[i + q];
            i += 8;
            r -= 8;
        }
        if (r >= 4) {
            for (int q = 0; q < 4; ++q) dot = dot + x[i + q] * y[i + q];
            i += 4;
        }
        for (; i < n; ++i) dot = std::fma(x[i], y[i], dot);
        return dot;
    }
    double temp1 = 0.0, temp2 = 0.0;
    blaslong i = 0, ix = 0, iy = 0;
    const blaslong n1 = n & -4;
    while (i < n1) {
        const double m3 = y[iy + 2 * incy] * x[ix + 2 * incx];
        const double m4 = y[iy + 3 * incy] * x[ix + 3 * incx];
        const double s13 = std::fma(y[iy], x[ix], m3);
        const double s24 = std::fma(y[iy + incy], x[ix + incx], m4);
        ix += incx * 4;
        iy += incy * 4;
        temp1 = temp1 + s13;
        temp2 = temp2 + s24;
        i += 4;
    }
    while (i < n) {
        temp1 = std::fma(y[iy], x[ix], temp1);
        ix += incx;
        iy += incy;
        ++i;
    }
    return temp1 + temp2;
}

double ddot_f(blasint n, const double* x, blasint incx, const double* y, blasint incy) {
    if (n <= 0) return 0.0;
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    if (incy < 0) y -= static_cast<blaslong>(n - 1) * incy;
    return ddot_k(n, x, incx, y, incy);
}

// ------------------------------------------------------------------ DAXPY
void daxpy_k(blaslong n, double da, const double* x, blaslong incx, double* y, blaslong incy) {
    if (n <= 0) return;
    if (incx == 1 && incy == 1) {
        kernels().axpy(n, da, x, y);
        return;
    }
    blaslong ix = 0, iy = 0;
    for (blaslong i = 0; i < n; ++i) {
        y[iy] = std::fma(da, x[ix], y[iy]);
        ix += incx;
        iy += incy;
    }
}

void daxpy_f(blasint n, double alpha, const double* x, blasint incx, double* y, blasint incy) {
    if (n <= 0) return;
    if (alpha == 0.0) return;
    if (incx == 0 && incy == 0) {
        *y += n * alpha * (*x);
        return;
    }
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    if (incy < 0) y -= static_cast<blaslong>(n - 1) * incy;
    daxpy_k(n, alpha, x, incx, y, incy);
}

// ------------------------------------------------------------------ DSCAL
void dscal_k(blaslong n, double da, double* x, blaslong incx, int flag) {
    if (n <= 0) return;
    if (flag == 1 && da == 0.0) {
        blaslong i = 0;
        for (blaslong j = 0; j < n; ++j, i += incx) x[i] *= da;
        return;
    }
    if (da == 0.0) {
        blaslong i = 0;
        for (blaslong j = 0; j < n; ++j, i += incx) x[i] = 0.0;
        return;
    }
    blaslong i = 0;
    for (blaslong j = 0; j < n; ++j, i += incx) x[i] *= da;
}

void dscal_f(blasint n, double alpha, double* x, blasint incx) {
    if (incx <= 0 || n <= 0) return;
    if (alpha == 1.0) return;
    dscal_k(n, alpha, x, incx, 1);
}

// ----------------------------------------------------------------- IDAMAX
namespace {

// maxpd / maxsd (AT&T "maxpd src, dst"): dst = (dst > src) ? dst : src.
inline double sse_max(double dst, double src) { return dst > src ? dst : src; }
// comisd + je: taken when equal or unordered.
inline bool comisd_je(double a, double b) { return a == b || std::isnan(a) || std::isnan(b); }

struct Xmm {
    double lo, hi;
};
inline void maxpd(Xmm& d, double s_lo, double s_hi) {
    d.lo = sse_max(d.lo, s_lo);
    d.hi = sse_max(d.hi, s_hi);
}

}  // namespace

blaslong idamax_k(blaslong n, const double* x, blaslong incx) {
    blaslong ret = 0;
    if (n <= 0) return 0;
    if (incx <= 0) return 0;
    if (incx != 1) {
        // Strided path (.L80) is not used by the routines reproduced here;
        // for finite input it returns the first index of max |x|.
        double best = abs_mask(x[0]);
        blaslong jb = 0;
        for (blaslong j = 1; j < n; ++j) {
            const double v = abs_mask(x[j * incx]);
            if (v > best) {
                best = v;
                jb = j;
            }
        }
        return jb + 1;
    }
    auto addr = [](const double* p) { return static_cast<std::uintptr_t>(reinterpret_cast<std::uintptr_t>(p)); };
    const double first = abs_mask(x[0]);
    Xmm r0{first, first}, r1 = r0, r2 = r0, r3 = r0;
    blaslong p = 1;
    blaslong m = n - 1;
    const bool aligned = !(m <= 7) && ((addr(x + 1) & 7) == 0);
    auto pair = [&](Xmm& r, blaslong q) { maxpd(r, abs_mask(x[q]), abs_mask(x[q + 1])); };
    if (aligned && (addr(x + 1) & 15)) {
        const double v = abs_mask(x[p]);
        maxpd(r3, v, v);
        --m;
        ++p;
    }
    for (blaslong it = m >> 4; it > 0; --it) {
        pair(r0, p + 0);
        pair(r1, p + 2);
        pair(r2, p + 4);
        pair(r3, p + 6);
        pair(r0, p + 8);
        pair(r1, p + 10);
        pair(r2, p + 12);
        pair(r3, p + 14);
        p += 16;
    }
    m &= 15;
    if (m > 0) {
        if (m & 8) {
            pair(r0, p + 0);
            pair(r1, p + 2);
            pair(r2, p + 4);
            pair(r3, p + 6);
            p += 8;
        }
        if (m & 4) {
            pair(r0, p + 0);
            pair(r1, p + 2);
            p += 4;
        }
        if (m & 2) {
            pair(r2, p);
            p += 2;
        }
        if (m & 1) {
            const double v = abs_mask(x[p]);
            maxpd(r3, v, v);
        }
    }
    // reduction
    maxpd(r0, r1.lo, r1.hi);
    maxpd(r2, r3.lo, r3.hi);
    maxpd(r0, r2.lo, r2.hi);
    const double maxv = sse_max(r0.hi, r0.lo);  // unpckhpd; maxsd r1(lo)
    // pass 2: index search
    p = 0;
    m = n;
    if (aligned && (addr(x) & 15)) {
        ++ret;
        if (comisd_je(abs_mask(x[0]), maxv)) return ret;
        ++p;
        --m;
    }
    for (blaslong it = m >> 3; it > 0; --it) {
        bool any = false;
        for (int q = 0; q < 8; ++q) any = any || (abs_mask(x[p + q]) == maxv);
        if (any) {
            for (int q = 0; q < 7; ++q) {
                ++ret;
                if (comisd_je(abs_mask(x[p + q]), maxv)) return ret;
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
            if (comisd_je(abs_mask(x[p + q]), maxv)) return ret;
        }
        p += 4;
    }
    if (m & 2) {
        for (int q = 0; q < 2; ++q) {
            ++ret;
            if (comisd_je(abs_mask(x[p + q]), maxv)) return ret;
        }
        p += 2;
    }
    ++ret;
    return ret;
}

blasint idamax_f(blasint n, const double* x, blasint incx) {
    if (n <= 0) return 0;
    blaslong ret = idamax_k(n, x, incx);
    if (ret > n) ret = n;
    return static_cast<blasint>(ret);
}

// ------------------------------------------------------------------ DCOPY
void dcopy_k(blaslong n, const double* x, blaslong incx, double* y, blaslong incy) {
    if (n <= 0) return;
    blaslong ix = 0, iy = 0;
    for (blaslong i = 0; i < n; ++i) {
        y[iy] = x[ix];
        ix += incx;
        iy += incy;
    }
}

void dcopy_f(blasint n, const double* x, blasint incx, double* y, blasint incy) {
    if (n <= 0) return;
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    if (incy < 0) y -= static_cast<blaslong>(n - 1) * incy;
    dcopy_k(n, x, incx, y, incy);
}

// ----------------------------------------------------------------- XERBLA
void xerbla(const char* name, blasint info) {
    std::printf(" ** On entry to %6s parameter number %2d had an illegal value\n", name, info);
}

}  // namespace detail
}  // namespace tnx_ob033
