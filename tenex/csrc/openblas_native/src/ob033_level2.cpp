// Level-2 code of OpenBLAS 0.3.33 for the Cooperlake/SkylakeX core:
//   kernel/x86_64/dgemv_n_4.c (+ dgemv_n_microk_skylakex-4.c for the 4x4 and
//   4x2 kernels; the 4x1 kernel and add_y are the SSE2 inline assembly of
//   dgemv_n_4.c), kernel/x86_64/dgemv_t_4.c (+ dgemv_t_microk_haswell-4.c
//   for the 4x4 kernel; 4x2, 4x1 and add_y are SSE2 inline assembly),
//   driver/level2/trsv_L.c and trsv_U.c (DTB_ENTRIES = 64; compiled once for
//   the DYNAMIC_ARCH build without FMA), interface/trsv.c.
// The C parts of the kernels are compiled with -march=cooperlake; GCC fuses
// the first product of each a*b + c*d + ... expression with the next
// addition (fma(a, b, c*d)) and y += alpha*t into fma(alpha, t, y). Those
// contractions are explicit std::fma calls here. Compile with
// -ffp-contract=off.
//
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, Copyright (c) 2011-2014, The
// OpenBLAS Project; trsv_L.c / trsv_U.c BSD, Copyright 2009, 2010 The
// University of Texas at Austin). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>

#include "ob033_internal.h"

namespace tnx_ob033 {
namespace detail {

// ================================================================ DGEMV N
namespace {

// Iterations covered by GCC 15's vector copies of a loop: blocks of 8
// iterations (zmm), then one block of 4 (ymm) when at least 4 remain.
inline blaslong vector_iterations_8_4(blaslong it) {
    return (it & ~blaslong{7}) + (((it & 7) >= 4) ? 4 : 0);
}

// dgemv_kernel_4x2 of dgemv_n_microk_skylakex-4.c (nb % 4 == 0).
inline void gemv_n_kernel_4x2(blaslong nb, const double* a0, const double* a1, const double* x,
                              double* y, double alpha) {
    const double x0 = x[0], x1 = x[1];
    for (blaslong i = 0; i < nb; ++i) {
        const double sum = std::fma(a0[i], x0, a1[i] * x1);
        y[i] = std::fma(sum, alpha, y[i]);
    }
}

// dgemv_kernel_4x1 (SSE2 asm of dgemv_n_4.c): xa = x0 * alpha; y += a * xa.
inline void gemv_n_kernel_4x1(blaslong nb, const double* a, const double* x, double* y,
                              double alpha) {
    const double xa = x[0] * alpha;
    for (blaslong i = 0; i < nb; ++i) y[i] = y[i] + a[i] * xa;
}

}  // namespace

void dgemv_n_k(blaslong m, blaslong n, double alpha, const double* a, blaslong lda,
               const double* x, blaslong inc_x, double* y, blaslong inc_y) {
    if (m < 1 || n < 1) return;
    const KernelTable& kt = kernels();
    const blaslong n1 = n >> 2;
    const blaslong n2 = n & 3;
    const blaslong m3 = m & 3;
    blaslong m1 = m & -4;
    const blaslong m2 = (m & (kGemvNbMax - 1)) - m3;
    const blaslong lda4 = lda << 2;
    double* y_ptr = y;
    blaslong nb = kGemvNbMax;
    std::vector<double> ybuffer_store;
    double xbuffer[8];
    while (nb == kGemvNbMax) {
        m1 -= nb;
        if (m1 < 0) {
            if (m2 == 0) break;
            nb = m2;
        }
        const double* a_ptr = a;
        const double* x_ptr = x;
        const double* ap[4] = {a_ptr, a_ptr + lda, a_ptr + 2 * lda, a_ptr + 3 * lda};
        double* ybuffer;
        if (inc_y != 1) {
            ybuffer_store.assign(static_cast<std::size_t>(nb), 0.0);
            ybuffer = ybuffer_store.data();
        } else {
            ybuffer = y_ptr;
        }
        if (inc_x == 1) {
            for (blaslong i = 0; i < n1; ++i) {
                kt.gemv_n_4x4(nb, ap[0], ap[1], ap[2], ap[3], x_ptr, ybuffer, alpha);
                for (auto& p : ap) p += lda4;
                a_ptr += lda4;
                x_ptr += 4;
            }
            if (n2 & 2) {
                gemv_n_kernel_4x2(nb, ap[0], ap[1], x_ptr, ybuffer, alpha);
                a_ptr += lda * 2;
                x_ptr += 2;
            }
            if (n2 & 1) gemv_n_kernel_4x1(nb, a_ptr, x_ptr, ybuffer, alpha);
        } else {
            for (blaslong i = 0; i < n1; ++i) {
                xbuffer[0] = x_ptr[0];
                x_ptr += inc_x;
                xbuffer[1] = x_ptr[0];
                x_ptr += inc_x;
                xbuffer[2] = x_ptr[0];
                x_ptr += inc_x;
                xbuffer[3] = x_ptr[0];
                x_ptr += inc_x;
                kt.gemv_n_4x4(nb, ap[0], ap[1], ap[2], ap[3], xbuffer, ybuffer, alpha);
                for (auto& p : ap) p += lda4;
                a_ptr += lda4;
            }
            for (blaslong i = 0; i < n2; ++i) {
                xbuffer[0] = x_ptr[0];
                x_ptr += inc_x;
                gemv_n_kernel_4x1(nb, a_ptr, xbuffer, ybuffer, alpha);
                a_ptr += lda;
            }
        }
        a += nb;
        if (inc_y != 1) {
            // add_y: *dest += *src
            double* dest = y_ptr;
            for (blaslong i = 0; i < nb; ++i) {
                *dest = *dest + ybuffer[i];
                dest += inc_y;
            }
            y_ptr += nb * inc_y;
        } else {
            y_ptr += nb;
        }
    }
    if (m3 == 0) return;
    const double* a_ptr = a;
    const double* x_ptr = x;
    if (m3 == 3) {
        double temp0 = 0.0, temp1 = 0.0, temp2 = 0.0;
        if (lda == 3 && inc_x == 1) {
            blaslong i = 0;
            for (; i < (n & -4); i += 4) {
                temp0 = temp0 + std::fma(a_ptr[0], x_ptr[0], a_ptr[3] * x_ptr[1]);
                temp1 = temp1 + std::fma(a_ptr[1], x_ptr[0], a_ptr[4] * x_ptr[1]);
                temp2 = temp2 + std::fma(a_ptr[2], x_ptr[0], a_ptr[5] * x_ptr[1]);
                temp0 = temp0 + std::fma(a_ptr[6], x_ptr[2], a_ptr[9] * x_ptr[3]);
                temp1 = temp1 + std::fma(a_ptr[7], x_ptr[2], a_ptr[10] * x_ptr[3]);
                temp2 = temp2 + std::fma(a_ptr[8], x_ptr[2], a_ptr[11] * x_ptr[3]);
                a_ptr += 12;
                x_ptr += 4;
            }
            for (; i < n; ++i) {
                temp0 = std::fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = std::fma(a_ptr[1], x_ptr[0], temp1);
                temp2 = std::fma(a_ptr[2], x_ptr[0], temp2);
                a_ptr += 3;
                x_ptr++;
            }
        } else {
            for (blaslong i = 0; i < n; ++i) {
                temp0 = std::fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = std::fma(a_ptr[1], x_ptr[0], temp1);
                temp2 = std::fma(a_ptr[2], x_ptr[0], temp2);
                a_ptr += lda;
                x_ptr += inc_x;
            }
        }
        y_ptr[0] = std::fma(alpha, temp0, y_ptr[0]);
        y_ptr += inc_y;
        y_ptr[0] = std::fma(alpha, temp1, y_ptr[0]);
        y_ptr += inc_y;
        y_ptr[0] = std::fma(alpha, temp2, y_ptr[0]);
        return;
    }
    if (m3 == 2) {
        double temp0 = 0.0, temp1 = 0.0;
        if (lda == 2 && inc_x == 1) {
            blaslong i = 0;
            for (; i < (n & -4); i += 4) {
                temp0 = temp0 + std::fma(a_ptr[0], x_ptr[0], a_ptr[2] * x_ptr[1]);
                temp1 = temp1 + std::fma(a_ptr[1], x_ptr[0], a_ptr[3] * x_ptr[1]);
                temp0 = temp0 + std::fma(a_ptr[4], x_ptr[2], a_ptr[6] * x_ptr[3]);
                temp1 = temp1 + std::fma(a_ptr[5], x_ptr[2], a_ptr[7] * x_ptr[3]);
                a_ptr += 8;
                x_ptr += 4;
            }
            for (; i < n; ++i) {
                temp0 = std::fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = std::fma(a_ptr[1], x_ptr[0], temp1);
                a_ptr += 2;
                x_ptr++;
            }
        } else {
            for (blaslong i = 0; i < n; ++i) {
                temp0 = std::fma(a_ptr[0], x_ptr[0], temp0);
                temp1 = std::fma(a_ptr[1], x_ptr[0], temp1);
                a_ptr += lda;
                x_ptr += inc_x;
            }
        }
        y_ptr[0] = std::fma(alpha, temp0, y_ptr[0]);
        y_ptr += inc_y;
        y_ptr[0] = std::fma(alpha, temp1, y_ptr[0]);
        return;
    }
    // m3 == 1
    double temp = 0.0;
    if (lda == 1 && inc_x == 1) {
        blaslong i = 0;
        // 0.3.34 (GCC 15): the first vector_iterations_8_4(n/4) iterations run
        // in the vectorized copy, which fuses in source order.
        const blaslong vec_end =
            cfg().gemv_vector_tails ? 4 * vector_iterations_8_4((n & -4) / 4) : 0;
        for (; i < (n & -4); i += 4) {
            double t;
            if (i < vec_end) {
                t = std::fma(a_ptr[i + 1], x_ptr[i + 1], a_ptr[i] * x_ptr[i]);
            } else {
                t = std::fma(a_ptr[i], x_ptr[i], a_ptr[i + 1] * x_ptr[i + 1]);
            }
            t = std::fma(a_ptr[i + 2], x_ptr[i + 2], t);
            t = std::fma(a_ptr[i + 3], x_ptr[i + 3], t);
            temp = temp + t;
        }
        for (; i < n; ++i) temp = std::fma(a_ptr[i], x_ptr[i], temp);
    } else {
        for (blaslong i = 0; i < n; ++i) {
            temp = std::fma(a_ptr[0], x_ptr[0], temp);
            a_ptr += lda;
            x_ptr += inc_x;
        }
    }
    y_ptr[0] = std::fma(alpha, temp, y_ptr[0]);
}

// ================================================================ DGEMV T
namespace {

// dgemv_kernel_4x2 (SSE2 asm): two columns, lanes = row parity, products
// rounded, y0 = l0 + l1. nb % 4 == 0.
inline void gemv_t_kernel_4x2(blaslong nb, const double* ap0, const double* ap1,
                              const double* x, double* y) {
    double c0[2] = {0.0, 0.0}, c1[2] = {0.0, 0.0};
    for (blaslong i = 0; i < nb; ++i) {
        c0[i & 1] = c0[i & 1] + ap0[i] * x[i];
        c1[i & 1] = c1[i & 1] + ap1[i] * x[i];
    }
    y[0] = c0[0] + c0[1];
    y[1] = c1[0] + c1[1];
}

// dgemv_kernel_4x1 (SSE2 asm): xmm10 takes rows 0,1 mod 4, xmm9 rows 2,3
// mod 4; y = (s0 + s2) + (s1 + s3). nb % 4 == 0.
inline void gemv_t_kernel_4x1(blaslong nb, const double* ap, const double* x, double* y) {
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (blaslong i = 0; i < nb; ++i) s[i & 3] = s[i & 3] + ap[i] * x[i];
    const double l0 = s[0] + s[2];
    const double l1 = s[1] + s[3];
    y[0] = l0 + l1;
}

// add_y: inc 1 -> SSE2 asm dest = dest + src*da (separately rounded);
// otherwise C dest += src*da, contracted to fma(src, da, dest).
inline void gemv_t_add_y(blaslong n, double da, const double* src, double* dest,
                         blaslong inc_dest) {
    if (inc_dest != 1) {
        for (blaslong i = 0; i < n; ++i) {
            *dest = std::fma(src[i], da, *dest);
            dest += inc_dest;
        }
        return;
    }
    for (blaslong i = 0; i < n; ++i) dest[i] = dest[i] + src[i] * da;
}

}  // namespace

void dgemv_t_k(blaslong m, blaslong n, double alpha, const double* a, blaslong lda,
               const double* x, blaslong inc_x, double* y, blaslong inc_y) {
    if (m < 1 || n < 1) return;
    const KernelTable& kt = kernels();
    const blaslong n0 = n / kGemvNbMax;
    const blaslong n1 = (n % kGemvNbMax) >> 2;
    const blaslong n2 = n & 3;
    const blaslong m3 = m & 3;
    blaslong m1 = m & -4;
    const blaslong m2 = (m & (kGemvNbMax - 1)) - m3;
    std::vector<double> xbuffer_store;
    double ytemp[kGemvNbMax];
    double ybuffer[4];
    blaslong nb = kGemvNbMax;
    while (nb == kGemvNbMax) {
        m1 -= nb;
        if (m1 < 0) {
            if (m2 == 0) break;
            nb = m2;
        }
        double* y_ptr = y;
        const double* a_ptr = a;
        const double* x_ptr = x;
        const double* xbuffer;
        if (inc_x == 1) {
            xbuffer = x_ptr;
        } else {
            xbuffer_store.resize(static_cast<std::size_t>(nb));
            for (blaslong i = 0; i < nb; ++i) xbuffer_store[static_cast<std::size_t>(i)] = x_ptr[i * inc_x];
            xbuffer = xbuffer_store.data();
        }
        const blaslong lda4 = 4 * lda;
        const double* ap[4] = {a_ptr, a_ptr + lda, a_ptr + 2 * lda, a_ptr + 3 * lda};
        if (n0 > 0) {
            const blaslong nb1 = kGemvNbMax / 4;
            for (blaslong j = 0; j < n0; ++j) {
                double* yp = ytemp;
                for (blaslong i = 0; i < nb1; ++i) {
                    kt.gemv_t_4x4(nb, ap[0], ap[1], ap[2], ap[3], xbuffer, yp);
                    for (auto& p : ap) p += lda4;
                    yp += 4;
                }
                gemv_t_add_y(nb1 * 4, alpha, ytemp, y_ptr, inc_y);
                y_ptr += nb1 * inc_y * 4;
                a_ptr += nb1 * lda4;
            }
        }
        double* yp = ytemp;
        for (blaslong i = 0; i < n1; ++i) {
            kt.gemv_t_4x4(nb, ap[0], ap[1], ap[2], ap[3], xbuffer, yp);
            for (auto& p : ap) p += lda4;
            yp += 4;
        }
        if (n1 > 0) {
            gemv_t_add_y(n1 * 4, alpha, ytemp, y_ptr, inc_y);
            y_ptr += n1 * inc_y * 4;
            a_ptr += n1 * lda4;
        }
        if (n2 & 2) {
            gemv_t_kernel_4x2(nb, ap[0], ap[1], xbuffer, ybuffer);
            a_ptr += lda * 2;
            *y_ptr = std::fma(ybuffer[0], alpha, *y_ptr);
            y_ptr += inc_y;
            *y_ptr = std::fma(ybuffer[1], alpha, *y_ptr);
            y_ptr += inc_y;
        }
        if (n2 & 1) {
            gemv_t_kernel_4x1(nb, a_ptr, xbuffer, ybuffer);
            *y_ptr = std::fma(ybuffer[0], alpha, *y_ptr);
        }
        a += nb;
        x += nb * inc_x;
    }
    if (m3 == 0) return;
    const double* x_ptr = x;
    const double* aj = a;
    double* y_ptr = y;
    if (m3 == 3) {
        const double xtemp0 = *x_ptr * alpha;
        x_ptr += inc_x;
        const double xtemp1 = *x_ptr * alpha;
        x_ptr += inc_x;
        const double xtemp2 = *x_ptr * alpha;
        // 0.3.34 (GCC 15): columns handled by the vectorized copies of the
        // loops fuse in source order. lda == 3 with unit inc_y stays scalar
        // form; the unrolled unit-inc_y loop vectorizes in blocks of 8 then 4
        // iterations of 4 columns (only when n/4 >= 4); the strided loop
        // vectorizes groups of 4 columns when n >= 16. The vectorized copy runs
        // only when the runtime alias check of GCC finds that the elements of
        // A and y that the loop touches lie in disjoint address ranges (the
        // n & -4 columns of the unrolled loop, all n columns of the strided
        // one); otherwise the scalar copy runs, as for a y in the row below
        // the rows of A (DLABRD).
        blaslong vec_end = 0;
        if (cfg().gemv_vector_tails && !(lda == 3 && inc_y == 1)) {
            const blaslong cols = (inc_y == 1) ? (n & -4) : n;
            if (inc_y == 1)
                vec_end = 4 * vector_iterations_8_4((n & -4) / 4);
            else
                vec_end = (n >= 16) ? (n & -4) : 0;
            if (vec_end > 0) {
                const auto at = [](const double* p) { return reinterpret_cast<std::uintptr_t>(p); };
                const std::uintptr_t a_lo = at(aj), a_hi = at(aj + (cols - 1) * lda + 3);
                const double* y_first = y_ptr;
                const double* y_last = y_ptr + (cols - 1) * inc_y;
                const std::uintptr_t y_lo = std::min(at(y_first), at(y_last));
                const std::uintptr_t y_hi = std::max(at(y_first), at(y_last)) + sizeof(double);
                if (a_lo < y_hi && y_lo < a_hi) vec_end = 0;
            }
        }
        for (blaslong j = 0; j < n; ++j) {
            const double t = (j < vec_end)
                                 ? std::fma(aj[2], xtemp2, std::fma(aj[1], xtemp1, aj[0] * xtemp0))
                                 : std::fma(aj[2], xtemp2, std::fma(aj[0], xtemp0, aj[1] * xtemp1));
            *y_ptr = *y_ptr + t;
            y_ptr += inc_y;
            aj += lda;
        }
        return;
    }
    if (m3 == 2) {
        const double xtemp0 = *x_ptr * alpha;
        x_ptr += inc_x;
        const double xtemp1 = *x_ptr * alpha;
        for (blaslong j = 0; j < n; ++j) {
            const double t = std::fma(aj[0], xtemp0, aj[1] * xtemp1);
            *y_ptr = *y_ptr + t;
            y_ptr += inc_y;
            aj += lda;
        }
        return;
    }
    const double xtemp = *x_ptr * alpha;
    for (blaslong j = 0; j < n; ++j) {
        *y_ptr = std::fma(*aj, xtemp, *y_ptr);
        y_ptr += inc_y;
        aj += lda;
    }
}

// ================================================================== DTRSV
// trsv_L.c without TRANSA, UNIT: forward substitution, unit lower.
void dtrsv_nlu(blaslong m, const double* a, blaslong lda, double* b, blaslong incb) {
    std::vector<double> copy;
    double* B = b;
    if (incb != 1) {
        copy.resize(static_cast<std::size_t>(m));
        dcopy_k(m, b, incb, copy.data(), 1);
        B = copy.data();
    }
    for (blaslong is = 0; is < m; is += kDtbEntries) {
        const blaslong min_i = std::min(m - is, kDtbEntries);
        for (blaslong i = 0; i < min_i; ++i) {
            const double* AA = a + is + (i + is) * lda;
            double* BB = B + is;
            if (i < min_i - 1) daxpy_k(min_i - i - 1, -BB[i], AA + i + 1, 1, BB + i + 1, 1);
        }
        if (m - is > min_i)
            dgemv_n_k(m - is - min_i, min_i, -1.0, a + is + min_i + is * lda, lda, B + is, 1,
                      B + (is + min_i), 1);
    }
    if (incb != 1) dcopy_k(m, B, 1, b, incb);
}

// trsv_L.c with TRANSA, non-unit: U^T x = b solved forward.
void dtrsv_tun(blaslong m, const double* a, blaslong lda, double* b, blaslong incb) {
    std::vector<double> copy;
    double* B = b;
    if (incb != 1) {
        copy.resize(static_cast<std::size_t>(m));
        dcopy_k(m, b, incb, copy.data(), 1);
        B = copy.data();
    }
    for (blaslong is = 0; is < m; is += kDtbEntries) {
        const blaslong min_i = std::min(m - is, kDtbEntries);
        if (is > 0) dgemv_t_k(is, min_i, -1.0, a + is * lda, lda, B, 1, B + is, 1);
        for (blaslong i = 0; i < min_i; ++i) {
            const double* AA = a + is + (i + is) * lda;
            double* BB = B + is;
            if (i > 0) BB[i] = BB[i] - ddot_k(i, AA, 1, BB, 1);
            BB[i] = BB[i] / AA[i];
        }
    }
    if (incb != 1) dcopy_k(m, B, 1, b, incb);
}

// trsv_U.c without TRANSA, non-unit: backward substitution, upper.
void dtrsv_nun(blaslong m, const double* a, blaslong lda, double* b, blaslong incb) {
    std::vector<double> copy;
    double* B = b;
    if (incb != 1) {
        copy.resize(static_cast<std::size_t>(m));
        dcopy_k(m, b, incb, copy.data(), 1);
        B = copy.data();
    }
    for (blaslong is = m; is > 0; is -= kDtbEntries) {
        const blaslong min_i = std::min(is, kDtbEntries);
        for (blaslong i = 0; i < min_i; ++i) {
            const double* AA = a + (is - i - 1) + (is - i - 1) * lda;
            double* BB = B + (is - i - 1);
            BB[0] = BB[0] / AA[0];
            if (i < min_i - 1)
                daxpy_k(min_i - i - 1, -BB[0], AA - (min_i - i - 1), 1, BB - (min_i - i - 1), 1);
        }
        if (is - min_i > 0)
            dgemv_n_k(is - min_i, min_i, -1.0, a + (is - min_i) * lda, lda, B + is - min_i, 1, B,
                      1);
    }
    if (incb != 1) dcopy_k(m, B, 1, b, incb);
}

// trsv_U.c with TRANSA, UNIT: L^T x = b solved backward, unit lower.
void dtrsv_tlu(blaslong m, const double* a, blaslong lda, double* b, blaslong incb) {
    std::vector<double> copy;
    double* B = b;
    if (incb != 1) {
        copy.resize(static_cast<std::size_t>(m));
        dcopy_k(m, b, incb, copy.data(), 1);
        B = copy.data();
    }
    for (blaslong is = m; is > 0; is -= kDtbEntries) {
        const blaslong min_i = std::min(is, kDtbEntries);
        if (m - is > 0)
            dgemv_t_k(m - is, min_i, -1.0, a + is + (is - min_i) * lda, lda, B + is, 1,
                      B + is - min_i, 1);
        for (blaslong i = 0; i < min_i; ++i) {
            const double* AA = a + (is - i - 1) + (is - i - 1) * lda;
            double* BB = B + (is - i - 1);
            if (i > 0) BB[0] = BB[0] - ddot_k(i, AA + 1, 1, BB + 1, 1);
        }
    }
    if (incb != 1) dcopy_k(m, B, 1, b, incb);
}

// interface/trsv.c for the four variants reached by DLATRS / GETRS.
void dtrsv_f(char uplo, char trans, char diag, blasint n, const double* a, blasint lda, double* x,
             blasint incx) {
    if (n == 0) return;
    if (incx < 0) x -= static_cast<blaslong>(n - 1) * incx;
    const bool upper = (uplo == 'U');
    const bool tr = (trans != 'N');
    const bool unit = (diag == 'U');
    if (!tr && !upper && unit) return dtrsv_nlu(n, a, lda, x, incx);
    if (!tr && upper && !unit) return dtrsv_nun(n, a, lda, x, incx);
    if (tr && upper && !unit) return dtrsv_tun(n, a, lda, x, incx);
    if (tr && !upper && unit) return dtrsv_tlu(n, a, lda, x, incx);
    // Other variants are not reached by DGECON / DGESV.
    xerbla("DTRSV ", 1);
}

}  // namespace detail
}  // namespace tnx_ob033
