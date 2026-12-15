// First principal component of the member rows of a single-cluster Slingshot lineage,
// shared by the CPU path and the CUDA path so that both devices give the same bits.
//
// The component is the first right singular vector and the first singular value of the
// column-centered rows, as the reference computes them: the column means (binary80
// sums in row order, one binary80 division, one rounding to binary64), then DGESDD with
// JOBZ = 'S' of LAPACK 3.12.0 over the OpenBLAS 0.3.34 kernels (Cooperlake/SkylakeX, one
// thread). The operation order is the one of TENEX's native reproduction
// tenex/csrc/openblas_native (tnx_ob034::dgesdd and the routines below it; the scalar
// kernel variants, which give the same bits as the AVX2 and AVX-512 variants) for
// min(rows, columns) <= 128, where every QR, LQ and bidiagonal reduction is unblocked:
//
//   rows >= columns, rows >= int(11/6 columns)   DGEQR2, then DGEBD2, DBDSDC and
//                                                DORMBR('P') of the triangle R
//   rows >= columns, fewer rows                  DGEBD2, DBDSDC, DORMBR('P')
//   rows < columns, columns >= int(11/6 rows)    DGELQ2, DORGL2, then DGEBD2, DBDSDC and
//                                                DORMBR('P') of the triangle L, and the
//                                                DGEMM of its VT with the rows of Q
//   rows < columns, fewer columns                DGEBD2, DBDSDC('L'), DORMBR('P')
//
// with DLANGE('M') and DLASCL around them as in DGESDD. Only the singular values and VT
// are used, so the work that only produces U is skipped: DORGQR, DORMBR('Q') and the
// product for U, and inside DBDSDC every update of U (the rotations of DBDSQR and DLASDQ,
// the U part of the deflation of DLASD2, the U products of DLASD3, the final sorting
// swaps and the back rotation of a lower bidiagonal). U is still written where DLASD4
// keeps its differences, which the computation of VT reads. No step of VT or of the
// singular values reads anything else of U, so their bits do not change.
//
// Every floating-point operation is one IEEE-754 operation with one rounding (d_add,
// d_mul, d_fma, ... of pseudotime_common.h: intrinsics on the device, plain operations
// compiled with -ffp-contract=off on the host). The two binary80 steps, the column sums
// of the centering and the DNRM2 kernel (nrm2.S: four extended-precision partial sums,
// fsqrt in extended precision, one rounding to binary64), use the x87 unit on an x86-64
// host and an exact integer emulation elsewhere (and on the device); both give the same
// bits. The constants that the reference computes with log() or pow() are evaluated
// here without a transcendental call (dlasdt, dlaed6, dbdsqr) and give the same values.
//
// Parallel form. A Team is a group of threads that run the same control flow: one
// thread on the host, one CUDA block on the device. Scalar code runs redundantly in
// every thread on values read after a barrier; memory written by scalar code is written
// by the leader (rank 0) before a barrier; the level-1, level-2 and level-3 kernels split
// their output elements over the team, each element with the operation sequence of the
// reference kernel. A team routine expects its inputs to be visible to all threads on
// entry and leaves its outputs visible on exit. Routines without a Team argument run in
// one thread. The steps over the cells of the tall and wide paths run on the device as
// grid kernels (pc1_device.cuh) that use the element functions of this file; the host
// evaluation (evaluate_on_host) runs the same functions in one thread and is the
// reference of the tests (tests/native/pc1_shared_test.cpp).
//
// Ported from OpenBLAS 0.3.34 (BSD-3-Clause, The OpenBLAS Project; GotoBLAS files BSD,
// The University of Texas at Austin) and LAPACK 3.12.0 / 3.12.1 (modified BSD, Univ. of
// Tennessee, Univ. of California Berkeley, Univ. of Colorado Denver, NAG Ltd.) through
// tenex/csrc/openblas_native. See THIRD_PARTY_NOTICES (entries 3 and 4).
#pragma once

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../pseudotime_common.h"
#include "../dpt_arnaud/f80.h"
#include "../trajectory/cluster_tree/cluster_tree_ext80.h"

#if defined(__CUDACC__)
#define PC1_HD __host__ __device__ inline
#else
#define PC1_HD inline
#endif
// The large LAPACK routines are called, not inlined, in device code: one copy of each in the kernel keeps the
// device code small (the compiler time of the kernel falls with it). Inlining changes no operation (every product
// and sum is a separate IEEE operation under --fmad=false), so the results are the same; host code is unchanged.
#if defined(__CUDA_ARCH__)
#define PC1_HD_CALL __host__ __device__ inline __noinline__
#elif defined(__CUDACC__)
#define PC1_HD_CALL __host__ __device__ inline
#else
#define PC1_HD_CALL inline
#endif

// The x87 policy is declared in both compilation passes of a CUDA translation unit (its
// functions are host functions).
#if defined(__x86_64__) && (LDBL_MANT_DIG == 64)
#define PC1_HOST_X87 1
#endif

namespace tnx_pt::slingshot_pc1 {

using idx = int64_t;

// ---------------------------------------------------------------- parameters
// Cooperlake gotoblas parameters of the reproduced 0.3.34 library.
constexpr idx kGemmP = 512;
constexpr idx kGemmQ = 512;
constexpr idx kGemmR = 32240;
constexpr idx kUnrollM = 16;
constexpr idx kGemvNbMax = 2048;
constexpr idx kDtbEntries = 64;
// GCC 15 vector copies of three dgemv m3-tail loops (0.3.34).
constexpr bool kGemvVectorTails = true;
// ILAENV values of the call tree.
constexpr idx kNb = 32;        // block size of GEBRD, ORMLQ, ...
constexpr idx kNbMin = 2;
constexpr idx kNxLarft = 64;
constexpr idx kLdt = 65;       // NBMAX + 1 of DORMLQ
constexpr idx kSmlsiz = 25;    // ILAENV(9, 'DBDSDC')
// Largest min(rows, columns) of the reproduced domain.
constexpr idx kMaxMinDimension = 128;

// DLAMCH values (binary64, rounding to nearest).
constexpr double kEpsilon = 0x1p-53;       // 'E'
constexpr double kPrecision = 0x1p-52;     // 'P'
constexpr double kSafeMinimum = 0x1p-1022; // 'S'
constexpr double kOverflow = DBL_MAX;      // 'O'
// max(10, min(100, eps**(-1/8))) of DBDSQR, as evaluated by the reference (pow of
// the GNU C library).
constexpr double kBdsqrTolmul = 0x1.8ace5422aa0dbp+6;

// Status bits of a run (beyond the INFO of DGESDD).
enum StatusBit : int32_t {
    kStatusNonfiniteInput = 1,
    kStatusOutsideDomain = 2,
    // A centered coordinate is infinite: the difference of a finite coordinate and the mean
    // of its column left the binary64 range.
    kStatusCenteredOverflow = 4,
};

// ------------------------------------------------------------ small helpers
PC1_HD double sg_fabs(double a) {
#if defined(__CUDA_ARCH__)
    return fabs(a);
#else
    return std::fabs(a);
#endif
}
PC1_HD double sg_copysign(double a, double b) {
#if defined(__CUDA_ARCH__)
    return copysign(a, b);
#else
    return std::copysign(a, b);
#endif
}
// Fortran SIGN(a, b): |a| with the sign bit of b.
PC1_HD double fsign(double a, double b) { return sg_copysign(sg_fabs(a), b); }
PC1_HD bool sg_isnan(double a) { return a != a; }
PC1_HD bool sg_isfinite(double a) {
#if defined(__CUDA_ARCH__)
    return isfinite(a);
#else
    return std::isfinite(a);
#endif
}
// std::max / std::min of the reference port.
PC1_HD double dmax(double a, double b) { return (a < b) ? b : a; }
PC1_HD double dmin(double a, double b) { return (b < a) ? b : a; }
PC1_HD double dmax3(double a, double b, double c) { return dmax(dmax(a, b), c); }
PC1_HD idx imax(idx a, idx b) { return (a < b) ? b : a; }
PC1_HD idx imin(idx a, idx b) { return (b < a) ? b : a; }
PC1_HD char upper_char(char c) { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c; }
PC1_HD bool lsame(char a, char b) { return upper_char(a) == upper_char(b); }
PC1_HD uintptr_t address_of(const void* p) { return reinterpret_cast<uintptr_t>(p); }

// Element access with Fortran (one-based, column-major) indices.
#define PC1_AE(arr, ld, i, j) (arr)[((i)-1) + static_cast<idx>((j)-1) * (ld)]

// ====================================================================== team
// Threads of one team: rank in [0, size). On the device a team is one block; scratch
// points to shared memory of at least kTeamScratchBytes bytes.
constexpr int kTeamScratchBytes = 256;

struct Team {
    int rank;
    int size;
    unsigned char* scratch;
    int32_t* flag;   // a shared int32 for failure flags (device: global memory)
    PC1_HD bool leader() const { return rank == 0; }
    PC1_HD void sync() const {
#if defined(__CUDA_ARCH__)
        __syncthreads();
#endif
    }
};

#define PC1_FOR(team, var, count) \
    for (idx var = (team).rank; var < (count); var += (team).size)

// The leader's value of v in every thread.
PC1_HD double share(const Team& t, double v) {
    double* slot = reinterpret_cast<double*>(t.scratch);
    if (t.leader()) *slot = v;
    t.sync();
    const double r = *slot;
    t.sync();
    return r;
}
PC1_HD idx share_index(const Team& t, idx v) {
    idx* slot = reinterpret_cast<idx*>(t.scratch) + 1;
    if (t.leader()) *slot = v;
    t.sync();
    const idx r = *slot;
    t.sync();
    return r;
}

// ================================================================== binary80
// Division of a finite binary80 value by a positive integer count < 2^32 with one
// binary80 rounding (round to nearest, ties to even).
PC1_HD tnx_traj::mst::detail::Ext80 ext80_divide_count(tnx_traj::mst::detail::Ext80 s,
                                                      uint64_t count) {
    if (s.sig == 0) return s;
    // Q = floor(sig * 2^64 / count) in four 32-bit digits, R the remainder.
    const uint64_t digits[4] = {s.sig >> 32, s.sig & 0xffffffffULL, 0, 0};
    uint64_t q[4];
    uint64_t r = 0;
    for (int d = 0; d < 4; ++d) {
        const uint64_t cur = (r << 32) | digits[d];
        q[d] = cur / count;
        r = cur % count;
    }
    uint64_t hi = (q[0] << 32) | q[1];
    uint64_t lo = (q[2] << 32) | q[3];
    // Q >= 2^127 / count >= 2^95: normalize so that bit 127 is set (shift < 64).
    int lz = 0;
    if (hi == 0) {
        hi = lo;
        lo = 0;
        lz = 64;
    }
    const int z = tnx_traj::mst::detail::ext80_clz64(hi);
    if (z > 0) {
        hi = (hi << z) | (lo >> (64 - z));
        lo <<= z;
    }
    lz += z;
    const bool guard = (lo >> 63) != 0;
    const bool rest = ((lo << 1) != 0) || (r != 0);
    int32_t exponent = s.exp - lz;   // value = hi * 2^exponent
    if (guard && (rest || (hi & 1))) {
        ++hi;
        if (hi == 0) {
            hi = 0x8000000000000000ULL;
            ++exponent;
        }
    }
    tnx_traj::mst::detail::Ext80 out;
    out.neg = s.neg;
    out.exp = exponent;
    out.sig = hi;
    return out;
}

// Element k of lane `lane` of nrm2.S for n elements: blocks of 8 elements give elements
// 8b + lane and 8b + lane + 4 to the lane; the n % 8 last elements go to lane 0.
PC1_HD idx nrm2_lane_length(idx n, int lane) {
    const idx blocks = n >> 3;
    return 2 * blocks + (lane == 0 ? n - 8 * blocks : 0);
}
PC1_HD idx nrm2_lane_element(idx n, int lane, idx k) {
    const idx blocks = n >> 3;
    if (k < 2 * blocks) return 8 * (k >> 1) + lane + 4 * (k & 1);
    return 8 * blocks + (k - 2 * blocks);
}

// One DNRM2 lane of the integer emulation: a non-negative binary80 sum of squares, with
// the special values of the x87 unit tracked separately.
struct SoftLane {
    tnx_dpt::F80 sum;
    int32_t special;   // bit 0: an infinite square was added; bit 1: a NaN
};

// Integer emulation of the binary80 steps (host and device).
struct SoftBinary80 {
    using Lane = SoftLane;
    // Mean of a column: binary80 sum in row order, one division, one rounding. The
    // values are loaded in batches of eight ahead of the sequential additions.
    static PC1_HD double column_mean(idx rows, const double* x, idx stride) {
        using namespace tnx_traj::mst::detail;
        Ext80 sum;
        idx r = 0;
        for (; r + 8 <= rows; r += 8) {
            double v[8];
            for (int q = 0; q < 8; ++q) v[q] = x[(r + q) * stride];
            for (int q = 0; q < 8; ++q) sum = ext80_add(sum, ext80_from_double(v[q]));
        }
        for (; r < rows; ++r) sum = ext80_add(sum, ext80_from_double(x[r * stride]));
        return ext80_to_double(ext80_divide_count(sum, static_cast<uint64_t>(rows)), false);
    }
    static PC1_HD Lane lane_zero() {
        Lane l;
        l.sum = tnx_dpt::F80{0, 0};
        l.special = 0;
        return l;
    }
    // lane = lane + v*v (x87 FMUL and FADD, each rounded to a 64-bit significand).
    static PC1_HD void add_square(Lane& l, double v) {
        const uint64_t bits = tnx_dpt::f80_double_bits(v);
        if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
            l.special |= (bits & 0x000fffffffffffffULL) ? 2 : 1;
            return;
        }
        l.sum = tnx_dpt::f80_add_nonnegative(l.sum, tnx_dpt::f80_square_double(v));
    }
    // a + b of two lanes.
    static PC1_HD Lane add(const Lane& a, const Lane& b) {
        Lane l;
        l.sum = tnx_dpt::f80_add_nonnegative(a.sum, b.sum);
        l.special = a.special | b.special;
        return l;
    }
    // Square of v rounded to a 64-bit significand (zero for the special values, which
    // are recorded in the lane).
    static PC1_HD tnx_dpt::F80 square_of(Lane& l, double v) {
        const uint64_t bits = tnx_dpt::f80_double_bits(v);
        if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
            l.special |= (bits & 0x000fffffffffffffULL) ? 2 : 1;
            return tnx_dpt::F80{0, 0};
        }
        return tnx_dpt::f80_square_double(v);
    }
    // The x87 addition of a square to the lane sum. While the sum keeps its binade and
    // the square is not a halfway case on its grid, the rounded sum is the sum plus the
    // square rounded to that grid (an integer increment, f80_window_increment); otherwise
    // the step runs the full binary80 addition. Both give the bits of the addition.
    static PC1_HD void add_rounded_square(Lane& l, const tnx_dpt::F80& square) {
        if (square.m == 0) return;
        if (l.sum.m != 0) {
            uint64_t q = 0;
            bool stop = false;
            tnx_dpt::f80_window_increment(square, l.sum.e, q, stop);
            if (!stop) {
                const uint64_t s = l.sum.m + q;
                if (s >= l.sum.m) {
                    l.sum.m = s;
                    return;
                }
            }
        }
        l.sum = tnx_dpt::f80_add_nonnegative(l.sum, square);
    }
    // One lane of nrm2.S over n elements (element k of the lane: x[element(k) * incx]),
    // in order; the elements and their squares are computed in batches of eight ahead of
    // the sequential additions.
    static PC1_HD Lane lane(idx n, const double* x, idx incx, int which) {
        Lane l = lane_zero();
        const idx len = nrm2_lane_length(n, which);
        idx k = 0;
        for (; k + 8 <= len; k += 8) {
            double v[8];
            for (int q = 0; q < 8; ++q) v[q] = x[nrm2_lane_element(n, which, k + q) * incx];
            tnx_dpt::F80 squares[8];
            for (int q = 0; q < 8; ++q) squares[q] = square_of(l, v[q]);
            for (int q = 0; q < 8; ++q) add_rounded_square(l, squares[q]);
        }
        for (; k < len; ++k)
            add_rounded_square(l, square_of(l, x[nrm2_lane_element(n, which, k) * incx]));
        return l;
    }
    // fsqrt and the store to binary64.
    static PC1_HD double finish(const Lane& l) {
        if (l.special & 2) return tnx_dpt::f80_bits_double(0x7ff8000000000000ULL);
        if (l.special & 1) return tnx_dpt::f80_bits_double(0x7ff0000000000000ULL);
        return tnx_dpt::f80_to_double(tnx_dpt::f80_sqrt(l.sum));
    }
};

#if defined(PC1_HOST_X87)
// The x87 unit of an x86-64 host (64-bit precision, rounding to nearest).
struct HostX87 {
    using Lane = long double;
    static double column_mean(idx rows, const double* x, idx stride) {
        long double sum = 0.0L;
        for (idx r = 0; r < rows; ++r) sum += static_cast<long double>(x[r * stride]);
        return static_cast<double>(sum / static_cast<long double>(rows));
    }
    static Lane lane_zero() { return 0.0L; }
    static void add_square(Lane& l, double v) {
        l = l + static_cast<long double>(v) * static_cast<long double>(v);
    }
    static Lane add(const Lane& a, const Lane& b) { return a + b; }
    static double finish(const Lane& l) { return static_cast<double>(sqrtl(l)); }
    static Lane lane(idx n, const double* x, idx incx, int which) {
        Lane l = lane_zero();
        const idx len = nrm2_lane_length(n, which);
        for (idx k = 0; k < len; ++k) add_square(l, x[nrm2_lane_element(n, which, k) * incx]);
        return l;
    }
};
using HostBinary80 = HostX87;
#else
using HostBinary80 = SoftBinary80;
#endif

// One lane of DNRM2 over x (n elements, increment incx > 0).
template <class P>
PC1_HD typename P::Lane nrm2_lane(idx n, const double* x, idx incx, int lane) {
    return P::lane(n, x, incx, lane);
}

// The combination of nrm2.S: c = c + a; c = c + b; d = d + c; fsqrt(d).
template <class P>
PC1_HD double nrm2_finish(const typename P::Lane* lanes) {
    typename P::Lane c = P::add(lanes[2], lanes[0]);
    c = P::add(c, lanes[1]);
    const typename P::Lane d = P::add(lanes[3], c);
    return P::finish(d);
}

// DNRM2 interface (dnrm2_f), one thread.
template <class P>
PC1_HD double dnrm2_s(idx n, const double* x, idx incx) {
    if (n <= 0) return 0.0;
    if (incx == 0) return d_mul(sg_fabs(x[0]), d_sqrt(static_cast<double>(n)));
    if (incx < 0) x -= (n - 1) * incx;
    typename P::Lane lanes[4];
    for (int l = 0; l < 4; ++l) lanes[l] = nrm2_lane<P>(n, x, incx, l);
    return nrm2_finish<P>(lanes);
}

// DNRM2 of a team: the four lanes in four threads when the team has them.
template <class P>
PC1_HD double dnrm2(const Team& t, idx n, const double* x, idx incx) {
    if (n <= 0) return 0.0;
    if (incx == 0) return d_mul(sg_fabs(x[0]), d_sqrt(static_cast<double>(n)));
    if (t.size < 4) return dnrm2_s<P>(n, x, incx);
    if (incx < 0) x -= (n - 1) * incx;
    typename P::Lane* lanes = reinterpret_cast<typename P::Lane*>(t.scratch + 64);
    if (t.rank < 4) lanes[t.rank] = nrm2_lane<P>(n, x, incx, t.rank);
    t.sync();
    double value = 0.0;
    if (t.leader()) value = nrm2_finish<P>(lanes);
    return share(t, value);
}

// ================================================================== level 1
// DSCAL interface: multiply (also by 0) unless alpha == 1.
PC1_HD void dscal_s(idx n, double alpha, double* x, idx incx) {
    if (incx <= 0 || n <= 0) return;
    if (alpha == 1.0) return;
    for (idx j = 0; j < n; ++j) x[j * incx] = d_mul(x[j * incx], alpha);
}
PC1_HD void dscal(const Team& t, idx n, double alpha, double* x, idx incx) {
    if (incx <= 0 || n <= 0) return;
    if (alpha == 1.0) return;
    PC1_FOR(t, j, n) x[j * incx] = d_mul(x[j * incx], alpha);
    t.sync();
}

// DAXPY interface: y = fma(alpha, x, y).
PC1_HD void daxpy_s(idx n, double alpha, const double* x, idx incx, double* y, idx incy) {
    if (n <= 0) return;
    if (alpha == 0.0) return;
    if (incx == 0 && incy == 0) {
        *y = d_add(*y, d_mul(d_mul(static_cast<double>(n), alpha), *x));
        return;
    }
    if (incx < 0) x -= (n - 1) * incx;
    if (incy < 0) y -= (n - 1) * incy;
    for (idx i = 0; i < n; ++i) y[i * incy] = d_fma(alpha, x[i * incx], y[i * incy]);
}
PC1_HD void daxpy(const Team& t, idx n, double alpha, const double* x, idx incx, double* y,
                  idx incy) {
    if (n <= 0) return;
    if (alpha == 0.0) return;
    if ((incx == 0 && incy == 0) || t.size == 1) {
        if (t.leader()) daxpy_s(n, alpha, x, incx, y, incy);
        t.sync();
        return;
    }
    if (incx < 0) x -= (n - 1) * incx;
    if (incy < 0) y -= (n - 1) * incy;
    PC1_FOR(t, i, n) y[i * incy] = d_fma(alpha, x[i * incx], y[i * incy]);
    t.sync();
}

// DCOPY interface.
PC1_HD void dcopy_s(idx n, const double* x, idx incx, double* y, idx incy) {
    if (n <= 0) return;
    if (incx < 0) x -= (n - 1) * incx;
    if (incy < 0) y -= (n - 1) * incy;
    for (idx i = 0; i < n; ++i) y[i * incy] = x[i * incx];
}
PC1_HD void dcopy(const Team& t, idx n, const double* x, idx incx, double* y, idx incy) {
    if (n <= 0) return;
    if (incx < 0) x -= (n - 1) * incx;
    if (incy < 0) y -= (n - 1) * incy;
    PC1_FOR(t, i, n) y[i * incy] = x[i * incx];
    t.sync();
}

// DSWAP interface (swap_sse2.S).
PC1_HD void dswap_s(idx n, double* x, idx incx, double* y, idx incy) {
    if (n <= 0) return;
    if (incx < 0) x -= (n - 1) * incx;
    if (incy < 0) y -= (n - 1) * incy;
    for (idx i = 0; i < n; ++i) {
        const double t = x[i * incx];
        x[i * incx] = y[i * incy];
        y[i * incy] = t;
    }
}

// DROT of kernel/x86_64/drot.c as built for COOPERLAKE:
//  scalar form x' = fma(c, x, s*y), y' = fma(c, y, -(s*x));
//  vector form x' = fma(c, x, s*y), y' = fma(-s, x, c*y).
PC1_HD void rot_scalar(double* x, double* y, double c, double s) {
    const double xv = *x, yv = *y;
    *x = d_fma(c, xv, d_mul(s, yv));
    *y = d_fma(c, yv, -d_mul(s, xv));
}
PC1_HD void rot_vector(double* x, double* y, double c, double s) {
    const double xv = *x, yv = *y;
    *x = d_fma(c, xv, d_mul(s, yv));
    *y = d_fma(-s, xv, d_mul(c, yv));
}
PC1_HD void drot_s(idx n, double* x, idx incx, double* y, idx incy, double c, double s) {
    if (n <= 0) return;
    if (incx < 0) x -= (n - 1) * incx;
    if (incy < 0) y -= (n - 1) * incy;
    if (incx == 1 && incy == 1) {
        const idx i0 = static_cast<idx>(static_cast<int>(n) & -8);
        idx i = 0;
        for (; i < i0; ++i) rot_scalar(x + i, y + i, c, s);
        const idx rem = n - i;
        if (rem >= 4) {
            const uintptr_t xa = address_of(x + i), ya = address_of(y + i);
            const bool apart = (xa >= ya + 64) || (ya >= xa + 64);
            if (apart)
                for (idx q = 0; q < 4; ++q, ++i) rot_vector(x + i, y + i, c, s);
        }
        for (; i < n; ++i) rot_scalar(x + i, y + i, c, s);
        return;
    }
    bool vec = n >= 5 && incx != 0 && incy != 0;
    if (vec) {
        const intptr_t xb = static_cast<intptr_t>(address_of(x));
        const intptr_t yb = static_cast<intptr_t>(address_of(y));
        const intptr_t dx = static_cast<intptr_t>(n - 1) * incx * 8;
        const intptr_t dy = static_cast<intptr_t>(n - 1) * incy * 8;
        const intptr_t x_hi = xb + (dx >= 0 ? dx : 0), x_lo = xb + (dx >= 0 ? 0 : dx);
        const intptr_t y_hi = yb + (dy >= 0 ? dy : 0), y_lo = yb + (dy >= 0 ? 0 : dy);
        vec = (static_cast<uintptr_t>(x_hi) < static_cast<uintptr_t>(y_lo)) ||
              (static_cast<uintptr_t>(y_hi) < static_cast<uintptr_t>(x_lo));
    }
    idx i = 0;
    if (vec) {
        const idx pairs = n >> 1;
        for (; i < 2 * pairs; ++i) rot_vector(x + i * incx, y + i * incy, c, s);
    }
    for (; i < n; ++i) rot_scalar(x + i * incx, y + i * incy, c, s);
}

// ================================================================== level 2
// Iterations covered by GCC 15's vector copies of a loop: blocks of 8, then one block of
// 4 when at least 4 remain.
PC1_HD idx vector_iterations_8_4(idx it) {
    return (it & ~idx{7}) + (((it & 7) >= 4) ? 4 : 0);
}

// One FMA chain over the n columns of a row (a: its first element, stride lda) from +0,
// with the operands loaded in batches of eight ahead of the chain.
PC1_HD double gemv_n_chain(idx n, const double* a, idx lda, const double* x, idx incx) {
    double temp = 0.0;
    idx i = 0;
    for (; i + 8 <= n; i += 8) {
        double av[8], xv[8];
        for (int q = 0; q < 8; ++q) {
            av[q] = a[(i + q) * lda];
            xv[q] = x[(i + q) * incx];
        }
        for (int q = 0; q < 8; ++q) temp = d_fma(av[q], xv[q], temp);
    }
    for (; i < n; ++i) temp = d_fma(a[i * lda], x[i * incx], temp);
    return temp;
}

// The 4x4 kernel value of row r and column group g (columns 4g .. 4g + 3) of
// dgemv_n_4.c: fma(a3, x3, fma(a2, x2, fma(a0, x0, a1 x1))).
PC1_HD double gemv_n_group(idx r, idx g, const double* a, idx lda, const double* x, idx incx) {
    const idx c = 4 * g;
    double s = d_mul(a[r + (c + 1) * lda], x[(c + 1) * incx]);
    s = d_fma(a[r + c * lda], x[c * incx], s);
    s = d_fma(a[r + (c + 2) * lda], x[(c + 2) * incx], s);
    s = d_fma(a[r + (c + 3) * lda], x[(c + 3) * incx], s);
    return s;
}

// Row r of dgemv_n_4.c (y = y + alpha A x, A m x n): the new value of y[r] from y0, its
// value after the beta scaling of the interface. Rows below m & -4 run in the blocked
// part (column groups of four with the 4x4 kernel, then the 4x2 and 4x1 kernels), the
// m % 4 last rows in the tail loops. groups (optional): the group values of the
// blocked rows, computed beforehand by gemv_n_group (value of row r and group g at
// groups[g * group_stride + r]); the row then reads them in the same order.
PC1_HD double gemv_n_row(idx r, idx m, idx n, double alpha, const double* a, idx lda,
                         const double* x, idx incx, double y0, idx incy,
                         const double* groups = nullptr, idx group_stride = 0) {
    const idx n1 = n >> 2;
    const idx n2 = n & 3;
    const idx m3 = m & 3;
    const idx m1 = m & -4;
#define PC1_A(row, col) a[(row) + static_cast<idx>(col) * lda]
    if (r < m1) {
        double acc = (incy == 1) ? y0 : 0.0;
        if (groups != nullptr) {
            idx i = 0;
            for (; i + 8 <= n1; i += 8) {
                double s[8];
                for (int q = 0; q < 8; ++q) s[q] = groups[(i + q) * group_stride + r];
                for (int q = 0; q < 8; ++q) acc = d_fma(s[q], alpha, acc);
            }
            for (; i < n1; ++i) acc = d_fma(groups[i * group_stride + r], alpha, acc);
        } else {
            for (idx i = 0; i < n1; ++i) acc = d_fma(gemv_n_group(r, i, a, lda, x, incx), alpha, acc);
        }
        if (incx == 1) {
            idx c = 4 * n1;
            if (n2 & 2) {
                const double sum = d_fma(PC1_A(r, c), x[c], d_mul(PC1_A(r, c + 1), x[c + 1]));
                acc = d_fma(sum, alpha, acc);
                c += 2;
            }
            if (n2 & 1) {
                const double xa = d_mul(x[c], alpha);
                acc = d_add(acc, d_mul(PC1_A(r, c), xa));
            }
        } else {
            for (idx q = 0; q < n2; ++q) {
                const idx c = 4 * n1 + q;
                const double xa = d_mul(x[c * incx], alpha);
                acc = d_add(acc, d_mul(PC1_A(r, c), xa));
            }
        }
        if (incy != 1) return d_add(y0, acc);
        return acc;
    }
    const idx q = r - m1;   // tail row index
    const double* a_ptr = a + m1;
    double temp = 0.0;
    if (m3 == 3) {
        if (lda == 3 && incx == 1) {
            idx i = 0;
            for (; i < (n & -4); i += 4) {
                const double* ap = a_ptr + 3 * i;
                temp = d_add(temp, d_fma(ap[q], x[i], d_mul(ap[q + 3], x[i + 1])));
                temp = d_add(temp, d_fma(ap[q + 6], x[i + 2], d_mul(ap[q + 9], x[i + 3])));
            }
            for (; i < n; ++i) temp = d_fma(a_ptr[3 * i + q], x[i], temp);
        } else {
            temp = gemv_n_chain(n, a_ptr + q, lda, x, incx);
        }
        return d_fma(alpha, temp, y0);
    }
    if (m3 == 2) {
        if (lda == 2 && incx == 1) {
            idx i = 0;
            for (; i < (n & -4); i += 4) {
                const double* ap = a_ptr + 2 * i;
                temp = d_add(temp, d_fma(ap[q], x[i], d_mul(ap[q + 2], x[i + 1])));
                temp = d_add(temp, d_fma(ap[q + 4], x[i + 2], d_mul(ap[q + 6], x[i + 3])));
            }
            for (; i < n; ++i) temp = d_fma(a_ptr[2 * i + q], x[i], temp);
        } else {
            temp = gemv_n_chain(n, a_ptr + q, lda, x, incx);
        }
        return d_fma(alpha, temp, y0);
    }
    if (lda == 1 && incx == 1) {
        idx i = 0;
        const idx vec_end = kGemvVectorTails ? 4 * vector_iterations_8_4((n & -4) / 4) : 0;
        for (; i < (n & -4); i += 4) {
            double tt;
            if (i < vec_end)
                tt = d_fma(a_ptr[i + 1], x[i + 1], d_mul(a_ptr[i], x[i]));
            else
                tt = d_fma(a_ptr[i], x[i], d_mul(a_ptr[i + 1], x[i + 1]));
            tt = d_fma(a_ptr[i + 2], x[i + 2], tt);
            tt = d_fma(a_ptr[i + 3], x[i + 3], tt);
            temp = d_add(temp, tt);
        }
        for (; i < n; ++i) temp = d_fma(a_ptr[i], x[i], temp);
    } else {
        temp = gemv_n_chain(n, a_ptr, lda, x, incx);
    }
    return d_fma(alpha, temp, y0);
#undef PC1_A
}

// dgemv_t_4.c (y = y + alpha A^T x, A m x n), split into its parts: the kernel of each
// column (4x4 for the column groups of four, then 4x2 and 4x1), the row blocks of at
// most 2048 rows (rows below m & -4), the value of one column in one block, its addition
// to y, and the m % 4 tail rows.
enum GemvTKernel : int { kGemvT4x4 = 0, kGemvT4x2 = 1, kGemvT4x1 = 2 };

PC1_HD int gemv_t_kernel(idx j, idx n) {
    const idx n0 = n / kGemvNbMax;
    const idx n1 = (n % kGemvNbMax) >> 2;
    const idx n2 = n & 3;
    const idx groups = 4 * (n0 * (kGemvNbMax / 4) + n1);
    if (j < groups) return kGemvT4x4;
    if ((n2 & 2) && j < groups + 2) return kGemvT4x2;
    return kGemvT4x1;
}
PC1_HD idx gemv_t_blocks(idx m) {
    const idx m1 = m & -4;
    return (m1 >> 11) + ((m1 & (kGemvNbMax - 1)) ? 1 : 0);
}
PC1_HD idx gemv_t_block_rows(idx b, idx m) {
    const idx m1 = m & -4;
    return (b < (m1 >> 11)) ? kGemvNbMax : (m1 & (kGemvNbMax - 1));
}
// Value of one column (acol, nb rows) of one block.
PC1_HD double gemv_t_block_value(int kernel, idx nb, const double* acol, const double* x,
                                 idx incx) {
    if (kernel == kGemvT4x4) {
        double l[4] = {0.0, 0.0, 0.0, 0.0};
#if defined(__CUDA_ARCH__)
#pragma unroll 4
#endif
        for (idx i = 0; i < nb; ++i) l[i & 3] = d_fma(acol[i], x[i * incx], l[i & 3]);
        const double h0 = d_add(l[0], l[2]);
        const double h1 = d_add(l[1], l[3]);
        return d_add(h0, h1);
    }
    if (kernel == kGemvT4x2) {
        double c[2] = {0.0, 0.0};
#if defined(__CUDA_ARCH__)
#pragma unroll 4
#endif
        for (idx i = 0; i < nb; ++i) c[i & 1] = d_add(c[i & 1], d_mul(acol[i], x[i * incx]));
        return d_add(c[0], c[1]);
    }
    double s[4] = {0.0, 0.0, 0.0, 0.0};
#if defined(__CUDA_ARCH__)
#pragma unroll 4
#endif
    for (idx i = 0; i < nb; ++i) s[i & 3] = d_add(s[i & 3], d_mul(acol[i], x[i * incx]));
    const double l0 = d_add(s[0], s[2]);
    const double l1 = d_add(s[1], s[3]);
    return d_add(l0, l1);
}
// y after the addition of a block value (add_y for the 4x4 columns).
PC1_HD double gemv_t_add_block(int kernel, double y, double value, double alpha, idx incy) {
    if (kernel == kGemvT4x4 && incy == 1) return d_add(y, d_mul(value, alpha));
    return d_fma(value, alpha, y);
}
// y after the tail rows (a and x at row m & -4 of the column-major A and of x).
PC1_HD double gemv_t_tail(idx j, idx m, idx n, double alpha, const double* a_tail, idx lda,
                          const double* x_tail, idx incx, idx incy, double y) {
    const idx m3 = m & 3;
    if (m3 == 0) return y;
    const double* aj = a_tail + j * lda;
    if (m3 == 3) {
        const double xt0 = d_mul(x_tail[0], alpha);
        const double xt1 = d_mul(x_tail[incx], alpha);
        const double xt2 = d_mul(x_tail[2 * incx], alpha);
        idx vec_end = 0;
        if (kGemvVectorTails && !(lda == 3 && incy == 1)) {
            if (incy == 1)
                vec_end = 4 * vector_iterations_8_4((n & -4) / 4);
            else
                vec_end = (n >= 16) ? (n & -4) : 0;
        }
        const double tt = (j < vec_end)
                              ? d_fma(aj[2], xt2, d_fma(aj[1], xt1, d_mul(aj[0], xt0)))
                              : d_fma(aj[2], xt2, d_fma(aj[0], xt0, d_mul(aj[1], xt1)));
        return d_add(y, tt);
    }
    if (m3 == 2) {
        const double xt0 = d_mul(x_tail[0], alpha);
        const double xt1 = d_mul(x_tail[incx], alpha);
        const double tt = d_fma(aj[0], xt0, d_mul(aj[1], xt1));
        return d_add(y, tt);
    }
    const double xt = d_mul(x_tail[0], alpha);
    return d_fma(aj[0], xt, y);
}
// Column j of dgemv_t (y0 after the beta scaling).
PC1_HD double gemv_t_column(idx j, idx m, idx n, double alpha, const double* a, idx lda,
                            const double* x, idx incx, double y0, idx incy) {
    const int kernel = gemv_t_kernel(j, n);
    double y = y0;
    const idx blocks = gemv_t_blocks(m);
    for (idx b = 0; b < blocks; ++b) {
        const idx row = b * kGemvNbMax;
        const double v = gemv_t_block_value(kernel, gemv_t_block_rows(b, m),
                                            a + row + j * lda, x + row * incx, incx);
        y = gemv_t_add_block(kernel, y, v, alpha, incy);
    }
    const idx m1 = m & -4;
    return gemv_t_tail(j, m, n, alpha, a + m1, lda, x + m1 * incx, incx, incy, y);
}

// DGEMV interface (beta scaling, then the kernel), positive increments.
PC1_HD void dgemv(const Team& t, char trans, idx m, idx n, double alpha, const double* a,
                  idx lda, const double* x, idx incx, double beta, double* y, idx incy) {
    if (m == 0 || n == 0) return;
    const bool transposed = (upper_char(trans) == 'T' || upper_char(trans) == 'C');
    const idx leny = transposed ? n : m;
    if (beta != 1.0) {
        PC1_FOR(t, i, leny) y[i * incy] = (beta == 0.0) ? 0.0 : d_mul(y[i * incy], beta);
        t.sync();
    }
    if (alpha == 0.0) return;
    if (transposed) {
        PC1_FOR(t, j, n)
        y[j * incy] = gemv_t_column(j, m, n, alpha, a, lda, x, incx, y[j * incy], incy);
    } else {
        PC1_FOR(t, r, m)
        y[r * incy] = gemv_n_row(r, m, n, alpha, a, lda, x, incx, y[r * incy], incy);
    }
    t.sync();
}

// DGER interface: A(r, j) = fma(alpha * y[j], x[r], A(r, j)).
PC1_HD void dger(const Team& t, idx m, idx n, double alpha, const double* x, idx incx,
                 const double* y, idx incy, double* a, idx lda) {
    if (m == 0 || n == 0) return;
    if (alpha == 0.0) return;
    if (incy < 0) y -= (n - 1) * incy;
    if (incx < 0) x -= (m - 1) * incx;
    PC1_FOR(t, e, m * n) {
        const idx r = e % m, j = e / m;
        a[r + j * lda] = d_fma(d_mul(alpha, y[j * incy]), x[r * incx], a[r + j * lda]);
    }
    t.sync();
}

// DTRMV 'U', 'N', 'N' (trmv_U.c), one thread, unit increment.
PC1_HD void dtrmv_unn_s(idx n, const double* a, idx lda, double* x) {
    if (n == 0) return;
    for (idx is = 0; is < n; is += kDtbEntries) {
        const idx min_i = imin(n - is, kDtbEntries);
        if (is > 0)
            for (idx r = 0; r < is; ++r)
                x[r] = gemv_n_row(r, is, min_i, 1.0, a + is * lda, lda, x + is, 1, x[r], 1);
        for (idx i = 0; i < min_i; ++i) {
            const double* aa = a + is + (i + is) * lda;
            double* bb = x + is;
            if (i > 0) {
                const double bi = bb[i];
                for (idx q = 0; q < i; ++q) bb[q] = d_fma(bi, aa[q], bb[q]);
            }
            bb[i] = d_mul(bb[i], aa[i]);
        }
    }
}

// ================================================================== level 3
enum Store : int { kStoreFma = 0, kStoreMul = 1, kStoreMulBeta = 2 };

PC1_HD double store_value(double acc, double alpha, double beta, int store, double c) {
    if (store == kStoreFma) return d_fma(acc, alpha, c);
    if (store == kStoreMul) return d_mul(acc, alpha);
    return d_fma(c, beta, d_mul(acc, alpha));
}

// Operands of one DGEMM call (column-major, op(A) m x k, op(B) k x n).
struct Gemm {
    bool ta, tb;
    idx m, n, k;
    double alpha, beta;
    const double* a;
    idx lda;
    const double* b;
    idx ldb;
    bool small;   // dgemm_small_kernel_permit_skylakex.c
};

PC1_HD Gemm make_gemm(char transa, char transb, idx m, idx n, idx k, double alpha,
                      const double* a, idx lda, const double* b, idx ldb, double beta) {
    Gemm g;
    g.ta = (upper_char(transa) == 'T' || upper_char(transa) == 'C');
    g.tb = (upper_char(transb) == 'T' || upper_char(transb) == 'C');
    g.m = m;
    g.n = n;
    g.k = k;
    g.alpha = alpha;
    g.beta = beta;
    g.a = a;
    g.lda = lda;
    g.b = b;
    g.ldb = ldb;
    const double mnk = d_mul(d_mul(static_cast<double>(m), static_cast<double>(n)),
                             static_cast<double>(k));
    bool small = !(mnk > 100.0 * 100.0 * 100.0);
    if (small && g.ta && !g.tb && (m * n > 1200 || k < 32)) small = false;
    g.small = small;
    return g;
}

PC1_HD double gemm_op_a(const Gemm& g, idx i, idx l) {
    return g.ta ? g.a[l + i * g.lda] : g.a[i + l * g.lda];
}
PC1_HD double gemm_op_b(const Gemm& g, idx l, idx j) {
    return g.tb ? g.b[j + l * g.ldb] : g.b[l + j * g.ldb];
}
// One FMA chain over l in [l0, l1) from +0.
PC1_HD double gemm_chain(const Gemm& g, idx i, idx j, idx l0, idx l1) {
    double acc = 0.0;
    for (idx l = l0; l < l1; ++l) acc = d_fma(gemm_op_a(g, i, l), gemm_op_b(g, l, j), acc);
    return acc;
}
// Accumulator of a 12-column tile of the GEMM kernel with 2 or 4 partial sums.
PC1_HD double gemm_lanes(const Gemm& g, int lanes, idx i, idx j, idx l0, idx len) {
    double w[4] = {0.0, 0.0, 0.0, 0.0};
    const idx grouped = len / lanes * lanes;
    for (idx q = 0; q < grouped; ++q) {
        const int s = static_cast<int>(q % lanes);
        w[s] = d_fma(gemm_op_a(g, i, l0 + q), gemm_op_b(g, l0 + q, j), w[s]);
    }
    w[0] = d_add(w[0], w[1]);
    if (lanes == 4) {
        w[2] = d_add(w[2], w[3]);
        w[0] = d_add(w[0], w[2]);
    }
    for (idx q = grouped; q < len; ++q)
        w[0] = d_fma(gemm_op_a(g, i, l0 + q), gemm_op_b(g, l0 + q, j), w[0]);
    return w[0];
}
// Element (i, j) of the dot-style rows of the small NN (last rows) and TN kernels.
PC1_HD double gemm_dot_rows(const Gemm& g, idx i0, idx i, idx j, double c) {
    double w[8];
    for (int q = 0; q < 8; ++q) w[q] = 0.0;
    for (idx l = 0; l < g.k; ++l) w[l & 7] = d_fma(gemm_op_a(g, i, l), gemm_op_b(g, l, j), w[l & 7]);
    const idx rel = g.m - i0;
    const idx m4 = i0 + (rel & ~idx{3});
    const idx m2 = i0 + (rel & ~idx{1});
    const idx n4 = g.n & ~idx{3};
    const bool b0 = (g.beta == 0.0);
    const bool p_type = (i < m4) || (j < n4);
    if (p_type) {
        // REDUCE_4: ((w0+w1)+(w2+w3)) + ((w4+w5)+(w6+w7)).
        const double r0 = d_add(w[0], w[1]), r4 = d_add(w[4], w[5]);
        const double r1 = d_add(w[2], w[3]), r5 = d_add(w[6], w[7]);
        const double t0 = d_add(r0, r1), t4 = d_add(r4, r5);
        const double s = d_mul(g.alpha, d_add(t0, t4));
        return b0 ? s : d_fma(c, g.beta, s);
    }
    // _mm512_reduce_add_pd: ((w4+w0)+(w6+w2)) + ((w5+w1)+(w7+w3)).
    const double t0 = d_add(w[4], w[0]), t1 = d_add(w[5], w[1]);
    const double t2 = d_add(w[6], w[2]), t3 = d_add(w[7], w[3]);
    const double sum = d_add(d_add(t2, t0), d_add(t3, t1));
    if (b0) return d_mul(g.alpha, sum);
    if (i < m2) return d_fma(g.beta, c, d_mul(g.alpha, sum));
    return d_fma(g.alpha, sum, d_mul(g.beta, c));
}
// Row block size of the level-3 driver.
PC1_HD idx gemm_row_block(idx rest) {
    idx min_i = rest;
    if (min_i >= kGemmP * 2)
        min_i = kGemmP;
    else if (min_i > kGemmP)
        min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
    return min_i;
}
// New value of C(i, j) (c on entry).
PC1_HD double gemm_element(const Gemm& g, idx i, idx j, double c) {
    if (g.small) {
        const int store = (g.beta == 0.0) ? kStoreMul : kStoreMulBeta;
        if (!g.ta && !g.tb) {
            const idx m8 = g.m & ~idx{7};
            const idx mm = g.m - m8;
            if (i < m8 || mm > 4 || g.k < 16)
                return store_value(gemm_chain(g, i, j, 0, g.k), g.alpha, g.beta, store, c);
            return gemm_dot_rows(g, m8, i, j, c);
        }
        if (g.ta && !g.tb) return gemm_dot_rows(g, 0, i, j, c);
        return store_value(gemm_chain(g, i, j, 0, g.k), g.alpha, g.beta, store, c);
    }
    if (g.beta != 1.0) c = (g.beta == 0.0) ? 0.0 : d_mul(c, g.beta);
    if (g.k == 0 || g.alpha == 0.0) return c;
    const idx js = (j / kGemmR) * kGemmR;
    const idx min_j = imin(g.n - js, kGemmR);
    const idx jj = j - js;
    idx min_l = 0;
    for (idx ls = 0; ls < g.k; ls += min_l) {
        min_l = g.k - ls;
        if (min_l >= kGemmQ * 2)
            min_l = kGemmQ;
        else if (min_l > kGemmQ)
            min_l = ((min_l / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
        double acc;
        idx is = 0;
        idx min_i = gemm_row_block(g.m);
        if (i < min_i) {
            acc = gemm_chain(g, i, j, ls, ls + min_l);
        } else {
            is = min_i;
            for (;;) {
                min_i = gemm_row_block(g.m - is);
                if (i < is + min_i) break;
                is += min_i;
            }
            const idx rel = i - is;
            const idx rs = min_i & ~idx{7};
            const idx n12 = (min_j / 12) * 12;
            if (rel < rs || jj >= n12) {
                acc = gemm_chain(g, i, j, ls, ls + min_l);
            } else {
                idx r = rs;
                int lanes = 4;
                if (min_i & 4) {
                    if (rel < r + 4) lanes = 2;
                    r += 4;
                }
                acc = gemm_lanes(g, lanes, i, j, ls, min_l);
            }
        }
        c = d_fma(acc, g.alpha, c);
    }
    return c;
}

// DGEMM of a team. C must not overlap A or B.
PC1_HD void dgemm(const Team& t, char transa, char transb, idx m, idx n, idx k, double alpha,
                  const double* a, idx lda, const double* b, idx ldb, double beta, double* c,
                  idx ldc) {
    if (m == 0 || n == 0) return;
    const Gemm g = make_gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta);
    PC1_FOR(t, e, m * n) {
        const idx i = e % m, j = e / m;
        c[i + j * ldc] = gemm_element(g, i, j, c[i + j * ldc]);
    }
    t.sync();
}

// DTRMM with SIDE = 'R' for one GEMM block (triangle n <= GEMM_Q, rows m <= GEMM_P):
// B := alpha B, then every element is one FMA chain over the triangle in ascending order
// (trmm_R.c with dtrmm_kernel_RN / RT). src: workspace of m*n doubles.
PC1_HD_CALL void dtrmm_right(const Team& t, char uplo, char transa, char diag, idx m, idx n,
                        double alpha, const double* a, idx lda, double* b, idx ldb,
                        double* src) {
    if (m == 0 || n == 0) return;
    const bool upper = upper_char(uplo) == 'U';
    const bool trans = upper_char(transa) == 'T' || upper_char(transa) == 'C';
    const bool unit = upper_char(diag) == 'U';
    if (n > kGemmQ || m > kGemmP) {
        if (t.leader()) *t.flag |= kStatusOutsideDomain;
        t.sync();
        return;
    }
    if (alpha != 1.0) {
        PC1_FOR(t, e, m * n) {
            double& v = b[e % m + (e / m) * ldb];
            v = (alpha == 0.0) ? 0.0 : d_mul(v, alpha);
        }
        t.sync();
        if (alpha == 0.0) return;
    }
    PC1_FOR(t, e, m * n) src[e] = b[e % m + (e / m) * ldb];
    t.sync();
    const bool op_upper = (upper != trans);
    PC1_FOR(t, e, m * n) {
        const idx i = e % m, j = e / m;
        idx l0, l1;
        if (op_upper) {
            l0 = 0;
            l1 = j + 1;
        } else {
            l0 = j;
            l1 = n;
        }
        double acc = 0.0;
        for (idx l = l0; l < l1; ++l) {
            double opa;
            if (l == j && unit)
                opa = 1.0;
            else
                opa = trans ? a[j + l * lda] : a[l + j * lda];
            acc = d_fma(src[i + l * m], opa, acc);
        }
        if (op_upper && (j % 2 == 0) && j + 1 < n) acc = d_fma(src[i + (j + 1) * m], 0.0, acc);
        b[i + j * ldb] = d_mul(acc, 1.0);
    }
    t.sync();
}

// ============================================================ LAPACK helpers
PC1_HD double dlapy2(double x, double y) {
    const bool x_is_nan = sg_isnan(x), y_is_nan = sg_isnan(y);
    double r = 0.0;
    if (x_is_nan) r = x;
    if (y_is_nan) r = y;
    if (!(x_is_nan || y_is_nan)) {
        const double xabs = sg_fabs(x), yabs = sg_fabs(y);
        const double w = dmax(xabs, yabs);
        const double z = dmin(xabs, yabs);
        if (z == 0.0 || w > kOverflow) {
            r = w;
        } else {
            const double q = d_div(z, w);
            r = d_mul(w, d_sqrt(d_add(1.0, d_mul(q, q))));
        }
    }
    return r;
}

PC1_HD idx iladlc(idx m, idx n, const double* a, idx lda) {
    if (n == 0) return n;
    if (PC1_AE(a, lda, 1, n) != 0.0 || PC1_AE(a, lda, m, n) != 0.0) return n;
    idx col;
    for (col = n; col >= 1; --col)
        for (idx i = 1; i <= m; ++i)
            if (PC1_AE(a, lda, i, col) != 0.0) return col;
    return col;
}

PC1_HD idx iladlr(idx m, idx n, const double* a, idx lda) {
    if (m == 0) return m;
    if (PC1_AE(a, lda, m, 1) != 0.0 || PC1_AE(a, lda, m, n) != 0.0) return m;
    idx r = 0;
    for (idx j = 1; j <= n; ++j) {
        idx i = m;
        while (PC1_AE(a, lda, imax(i, 1), j) == 0.0 && i >= 1) --i;
        r = imax(r, i);
    }
    return r;
}

// DLACPY and DLASET ('U', 'L' or all).
PC1_HD void dlacpy(const Team& t, char uplo, idx m, idx n, const double* a, idx lda, double* b,
                   idx ldb) {
    const char u = upper_char(uplo);
    PC1_FOR(t, e, m * n) {
        const idx i = e % m + 1, j = e / m + 1;
        const bool take = (u == 'U') ? (i <= imin(j, m)) : (u == 'L') ? (i >= j) : true;
        if (take) PC1_AE(b, ldb, i, j) = PC1_AE(a, lda, i, j);
    }
    t.sync();
}
PC1_HD void dlaset(const Team& t, char uplo, idx m, idx n, double alpha, double beta, double* a,
                   idx lda) {
    const char u = upper_char(uplo);
    PC1_FOR(t, e, m * n) {
        const idx i = e % m + 1, j = e / m + 1;
        if (i == j) {
            PC1_AE(a, lda, i, j) = beta;
        } else {
            const bool take = (u == 'U') ? (i < j) : (u == 'L') ? (i > j) : true;
            if (take) PC1_AE(a, lda, i, j) = alpha;
        }
    }
    t.sync();
}

// Multipliers of DLASCL from cfrom to cto, in pass order (each pass multiplies every
// element once). count = -1 for the argument errors of DLASCL (cfrom 0 or NaN, cto NaN),
// which leave the matrix unchanged.
struct ScaleSteps {
    double mul[6];
    int count;
};
PC1_HD_CALL ScaleSteps dlascl_steps(double cfrom, double cto) {
    ScaleSteps s;
    s.count = 0;
    if (cfrom == 0.0 || sg_isnan(cfrom) || sg_isnan(cto)) {
        s.count = -1;
        return s;
    }
    const double smlnum = kSafeMinimum;
    const double bignum = d_div(1.0, smlnum);
    double cfromc = cfrom, ctoc = cto;
    bool done;
    do {
        const double cfrom1 = d_mul(cfromc, smlnum);
        double mul;
        if (cfrom1 == cfromc) {
            mul = d_div(ctoc, cfromc);
            done = true;
        } else {
            const double cto1 = d_div(ctoc, bignum);
            if (cto1 == ctoc) {
                mul = ctoc;
                done = true;
                cfromc = 1.0;
            } else if (sg_fabs(cfrom1) > sg_fabs(ctoc) && ctoc != 0.0) {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if (sg_fabs(cto1) > sg_fabs(cfromc)) {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = d_div(ctoc, cfromc);
                done = true;
                if (mul == 1.0) return s;
            }
        }
        if (s.count < 6) s.mul[s.count] = mul;
        ++s.count;
    } while (!done);
    return s;
}
// DLASCL('G') of an m x n matrix, one thread. Returns false for more passes than the
// step list holds (not reached: at most three passes occur for binary64 arguments).
PC1_HD bool dlascl_g(double cfrom, double cto, idx m, idx n, double* a, idx lda) {
    const ScaleSteps s = dlascl_steps(cfrom, cto);
    if (s.count <= 0 || m == 0 || n == 0) return true;
    if (s.count > 6) return false;
    for (int p = 0; p < s.count; ++p)
        for (idx j = 1; j <= n; ++j)
            for (idx i = 1; i <= m; ++i)
                PC1_AE(a, lda, i, j) = d_mul(PC1_AE(a, lda, i, j), s.mul[p]);
    return true;
}

PC1_HD double dlange_m(idx m, idx n, const double* a, idx lda) {
    double value = 0.0;
    if (imin(m, n) == 0) return value;
    for (idx j = 1; j <= n; ++j)
        for (idx i = 1; i <= m; ++i) {
            const double temp = sg_fabs(PC1_AE(a, lda, i, j));
            if (value < temp || sg_isnan(temp)) value = temp;
        }
    return value;
}

PC1_HD double dlanst_m(idx n, const double* d, const double* e) {
    if (n <= 0) return 0.0;
    double anorm = sg_fabs(d[n - 1]);
    for (idx i = 1; i <= n - 1; ++i) {
        double sum = sg_fabs(d[i - 1]);
        if (anorm < sum || sg_isnan(sum)) anorm = sum;
        sum = sg_fabs(e[i - 1]);
        if (anorm < sum || sg_isnan(sum)) anorm = sum;
    }
    return anorm;
}

// =============================================================== Householder
// DLARFG.
template <class P>
PC1_HD_CALL void dlarfg(const Team& t, idx n, double* alpha, double* x, idx incx, double* tau) {
    if (n <= 1) {
        if (t.leader()) *tau = 0.0;
        t.sync();
        return;
    }
    double xnorm = dnrm2<P>(t, n - 1, x, incx);
    if (xnorm == 0.0) {
        if (t.leader()) *tau = 0.0;
        t.sync();
        return;
    }
    double a = *alpha;
    double beta = -fsign(dlapy2(a, xnorm), a);
    const double safmin = d_div(kSafeMinimum, kEpsilon);
    idx knt = 0;
    if (sg_fabs(beta) < safmin) {
        const double rsafmn = d_div(1.0, safmin);
        do {
            ++knt;
            dscal(t, n - 1, rsafmn, x, incx);
            beta = d_mul(beta, rsafmn);
            a = d_mul(a, rsafmn);
        } while (sg_fabs(beta) < safmin && knt < 20);
        xnorm = dnrm2<P>(t, n - 1, x, incx);
        beta = -fsign(dlapy2(a, xnorm), a);
    }
    const double tau_value = d_div(d_sub(beta, a), beta);
    dscal(t, n - 1, d_div(1.0, d_sub(a, beta)), x, incx);
    for (idx j = 1; j <= knt; ++j) beta = d_mul(beta, safmin);
    if (t.leader()) {
        *tau = tau_value;
        *alpha = beta;
    }
    t.sync();
}

// Last row or column of DLARF1F: lastv from the trailing zeros of v (v(1) = 1 is
// implicit), then lastc (ILADLC for the left side, ILADLR for the right side).
PC1_HD idx dlarf1f_lastv(bool applyleft, idx m, idx n, const double* v, idx incv) {
    idx lastv = applyleft ? m : n;
    idx i = (incv > 0) ? 1 + (lastv - 1) * incv : 1;
    while (lastv > 1 && v[i - 1] == 0.0) {
        --lastv;
        i -= incv;
    }
    return lastv;
}

// DLARF1F (LAPACK 3.12.1, as shipped in OpenBLAS 0.3.34): H = I - tau v v^T with v(1) = 1
// applied to C from the left or the right.
PC1_HD_CALL void dlarf1f(const Team& t, char side, idx m, idx n, const double* v, idx incv,
                    double tau, double* c, idx ldc, double* work) {
    const bool applyleft = lsame(side, 'L');
    idx lastv = 1;
    idx lastc = 0;
    if (tau != 0.0) {
        idx value = 0;
        if (t.leader()) {
            lastv = dlarf1f_lastv(applyleft, m, n, v, incv);
            value = applyleft ? iladlc(lastv, n, c, ldc) : iladlr(m, lastv, c, ldc);
            value = value * (int64_t{1} << 32) + lastv;
        }
        value = share_index(t, value);
        lastv = value & 0xffffffffLL;
        lastc = value >> 32;
    }
    if (lastc == 0) return;
    if (applyleft) {
        if (lastv == 1) {
            dscal(t, lastc, d_sub(1.0, tau), c, ldc);
        } else {
            dgemv(t, 'T', lastv - 1, lastc, 1.0, c + 1, ldc, v + incv, incv, 0.0, work, 1);
            daxpy(t, lastc, 1.0, c, ldc, work, 1);
            daxpy(t, lastc, -tau, work, 1, c, ldc);
            dger(t, lastv - 1, lastc, -tau, v + incv, incv, work, 1, c + 1, ldc);
        }
    } else {
        if (lastv == 1) {
            dscal(t, lastc, d_sub(1.0, tau), c, 1);
        } else {
            dgemv(t, 'N', lastc, lastv - 1, 1.0, c + ldc, ldc, v + incv, incv, 0.0, work, 1);
            daxpy(t, lastc, 1.0, c, 1, work, 1);
            daxpy(t, lastc, -tau, work, 1, c, 1);
            dger(t, lastc, lastv - 1, -tau, work, 1, v + incv, incv, c + ldc, ldc);
        }
    }
}

// DLARFT_LVL2 for DIRECT = 'F', STOREV = 'R' (k < 64), and DLARFT for those arguments.
PC1_HD_CALL void dlarft_forward_rows(const Team& t, idx n, idx k, const double* v, idx ldv,
                                const double* tau, double* tm, idx ldt) {
#define PC1_V(i, j) PC1_AE(v, ldv, i, j)
#define PC1_T(i, j) PC1_AE(tm, ldt, i, j)
    if (n == 0 || k == 0) return;
    if (n == 1 || k == 1) {
        if (t.leader()) tm[0] = tau[0];
        t.sync();
        return;
    }
    if (k >= kNxLarft) {
        if (t.leader()) *t.flag |= kStatusOutsideDomain;
        t.sync();
        return;
    }
    idx prevlastv = n;
    for (idx i = 1; i <= k; ++i) {
        prevlastv = imax(i, prevlastv);
        const double taui = tau[i - 1];
        if (taui == 0.0) {
            if (t.leader())
                for (idx j = 1; j <= i; ++j) PC1_T(j, i) = 0.0;
            t.sync();
        } else {
            idx lastv;
            for (lastv = n; lastv >= i + 1; --lastv)
                if (PC1_V(i, lastv) != 0.0) break;
            if (t.leader())
                for (idx j = 1; j <= i - 1; ++j) PC1_T(j, i) = d_mul(-taui, PC1_V(j, i));
            t.sync();
            const idx j = imin(lastv, prevlastv);
            dgemv(t, 'N', i - 1, j - i, -taui, &PC1_V(1, i + 1), ldv, &PC1_V(i, i + 1), ldv, 1.0,
                  &PC1_T(1, i), 1);
            if (t.leader()) {
                dtrmv_unn_s(i - 1, tm, ldt, &PC1_T(1, i));
                PC1_T(i, i) = taui;
            }
            t.sync();
            if (i > 1)
                prevlastv = imax(prevlastv, lastv);
            else
                prevlastv = lastv;
        }
    }
#undef PC1_V
#undef PC1_T
}

// DLARFB for SIDE = 'R', DIRECT = 'F', STOREV = 'R'. src: workspace of m*k doubles.
PC1_HD_CALL void dlarfb_right_forward_rows(const Team& t, char trans, idx m, idx n, idx k,
                                      const double* v, idx ldv, const double* tm, idx ldt,
                                      double* c, idx ldc, double* work, idx ldwork,
                                      double* src) {
#define PC1_V(i, j) PC1_AE(v, ldv, i, j)
#define PC1_C(i, j) PC1_AE(c, ldc, i, j)
#define PC1_W(i, j) PC1_AE(work, ldwork, i, j)
    if (m <= 0 || n <= 0) return;
    PC1_FOR(t, e, m * k) {
        const idx i = e % m + 1, j = e / m + 1;
        PC1_W(i, j) = PC1_C(i, j);
    }
    t.sync();
    dtrmm_right(t, 'U', 'T', 'U', m, k, 1.0, v, ldv, work, ldwork, src);
    if (n > k)
        dgemm(t, 'N', 'T', m, k, n - k, 1.0, &PC1_C(1, k + 1), ldc, &PC1_V(1, k + 1), ldv, 1.0,
              work, ldwork);
    dtrmm_right(t, 'U', trans, 'N', m, k, 1.0, tm, ldt, work, ldwork, src);
    if (n > k)
        dgemm(t, 'N', 'N', m, n - k, k, -1.0, work, ldwork, &PC1_V(1, k + 1), ldv, 1.0,
              &PC1_C(1, k + 1), ldc);
    dtrmm_right(t, 'U', 'N', 'U', m, k, 1.0, v, ldv, work, ldwork, src);
    PC1_FOR(t, e, m * k) {
        const idx i = e % m + 1, j = e / m + 1;
        PC1_C(i, j) = d_sub(PC1_C(i, j), PC1_W(i, j));
    }
    t.sync();
#undef PC1_V
#undef PC1_C
#undef PC1_W
}

// DGEBD2 (DGEBRD is unblocked for min(m, n) <= 128).
template <class P>
PC1_HD_CALL void dgebd2(const Team& t, idx m, idx n, double* a, idx lda, double* d, double* e,
                   double* tauq, double* taup, double* work) {
#define PC1_A(i, j) PC1_AE(a, lda, i, j)
    if (m >= n) {
        for (idx i = 1; i <= n; ++i) {
            dlarfg<P>(t, m - i + 1, &PC1_A(i, i), &PC1_A(imin(i + 1, m), i), 1, &tauq[i - 1]);
            if (t.leader()) d[i - 1] = PC1_A(i, i);
            t.sync();
            if (i < n)
                dlarf1f(t, 'L', m - i + 1, n - i, &PC1_A(i, i), 1, tauq[i - 1], &PC1_A(i, i + 1),
                        lda, work);
            if (i < n) {
                dlarfg<P>(t, n - i, &PC1_A(i, i + 1), &PC1_A(i, imin(i + 2, n)), lda,
                          &taup[i - 1]);
                if (t.leader()) e[i - 1] = PC1_A(i, i + 1);
                t.sync();
                dlarf1f(t, 'R', m - i, n - i, &PC1_A(i, i + 1), lda, taup[i - 1],
                        &PC1_A(i + 1, i + 1), lda, work);
            } else {
                if (t.leader()) taup[i - 1] = 0.0;
                t.sync();
            }
        }
    } else {
        for (idx i = 1; i <= m; ++i) {
            dlarfg<P>(t, n - i + 1, &PC1_A(i, i), &PC1_A(i, imin(i + 1, n)), lda, &taup[i - 1]);
            if (t.leader()) d[i - 1] = PC1_A(i, i);
            t.sync();
            if (i < m)
                dlarf1f(t, 'R', m - i, n - i + 1, &PC1_A(i, i), lda, taup[i - 1], &PC1_A(i + 1, i),
                        lda, work);
            if (i < m) {
                dlarfg<P>(t, m - i, &PC1_A(i + 1, i), &PC1_A(imin(i + 2, m), i), 1, &tauq[i - 1]);
                if (t.leader()) e[i - 1] = PC1_A(i + 1, i);
                t.sync();
                dlarf1f(t, 'L', m - i, n - i, &PC1_A(i + 1, i), 1, tauq[i - 1],
                        &PC1_A(i + 1, i + 1), lda, work);
            } else {
                if (t.leader()) tauq[i - 1] = 0.0;
                t.sync();
            }
        }
    }
#undef PC1_A
}

// DGEQR2, DGELQ2 and DORGL2 (DGEQRF, DGELQF and DORGLQ are unblocked for
// min(m, n) <= 128). The CUDA path runs the cell-scale steps of the tall and wide
// shapes as grid kernels with the same element functions.
template <class P>
PC1_HD void dgeqr2(const Team& t, idx m, idx n, double* a, idx lda, double* tau, double* work) {
#define PC1_A(i, j) PC1_AE(a, lda, i, j)
    const idx k = imin(m, n);
    for (idx i = 1; i <= k; ++i) {
        dlarfg<P>(t, m - i + 1, &PC1_A(i, i), &PC1_A(imin(i + 1, m), i), 1, &tau[i - 1]);
        if (i < n)
            dlarf1f(t, 'L', m - i + 1, n - i, &PC1_A(i, i), 1, tau[i - 1], &PC1_A(i, i + 1), lda,
                    work);
    }
#undef PC1_A
}
template <class P>
PC1_HD void dgelq2(const Team& t, idx m, idx n, double* a, idx lda, double* tau, double* work) {
#define PC1_A(i, j) PC1_AE(a, lda, i, j)
    const idx k = imin(m, n);
    for (idx i = 1; i <= k; ++i) {
        dlarfg<P>(t, n - i + 1, &PC1_A(i, i), &PC1_A(i, imin(i + 1, n)), lda, &tau[i - 1]);
        if (i < m)
            dlarf1f(t, 'R', m - i, n - i + 1, &PC1_A(i, i), lda, tau[i - 1], &PC1_A(i + 1, i), lda,
                    work);
    }
#undef PC1_A
}
PC1_HD_CALL void dorgl2(const Team& t, idx m, idx n, idx k, double* a, idx lda, const double* tau,
                   double* work) {
#define PC1_A(i, j) PC1_AE(a, lda, i, j)
    if (m <= 0) return;
    if (k < m) {
        PC1_FOR(t, jj, n) {
            const idx j = jj + 1;
            for (idx l = k + 1; l <= m; ++l) PC1_A(l, j) = 0.0;
            if (j > k && j <= m) PC1_A(j, j) = 1.0;
        }
        t.sync();
    }
    for (idx i = k; i >= 1; --i) {
        if (i < n) {
            if (i < m)
                dlarf1f(t, 'R', m - i, n - i + 1, &PC1_A(i, i), lda, tau[i - 1], &PC1_A(i + 1, i),
                        lda, work);
            dscal(t, n - i, -tau[i - 1], &PC1_A(i, i + 1), lda);
        }
        if (t.leader()) {
            PC1_A(i, i) = d_sub(1.0, tau[i - 1]);
            for (idx l = 1; l <= i - 1; ++l) PC1_A(i, l) = 0.0;
        }
        t.sync();
    }
#undef PC1_A
}

// DORML2 for SIDE = 'R'.
PC1_HD void dorml2_right(const Team& t, char trans, idx m, idx n, idx k, const double* a, idx lda,
                         const double* tau, double* c, idx ldc, double* work) {
    if (m == 0 || n == 0 || k == 0) return;
    const bool notran = lsame(trans, 'N');
    idx i1, i2, i3;
    if (!notran) {
        i1 = 1;
        i2 = k;
        i3 = 1;
    } else {
        i1 = k;
        i2 = 1;
        i3 = -1;
    }
    for (idx i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
        const idx ni = n - i + 1;
        dlarf1f(t, 'R', m, ni, &PC1_AE(a, lda, i, i), lda, tau[i - 1], &PC1_AE(c, ldc, 1, i), ldc,
                work);
    }
}

// DORMLQ for SIDE = 'R' (lwork as passed by DGESDD). work holds nw*nb + kLdt*nb doubles;
// src m*nb doubles.
PC1_HD_CALL void dormlq_right(const Team& t, char trans, idx m, idx n, idx k, const double* a,
                         idx lda, const double* tau, double* c, idx ldc, double* work, idx lwork,
                         double* src) {
    const bool notran = lsame(trans, 'N');
    const idx nq = n;
    const idx nw = imax(1, m);
    idx nb = imin(64, kNb);
    const idx lwkopt = nw * nb + kLdt * nb;
    if (m == 0 || n == 0 || k == 0) return;
    idx nbmin = 2;
    const idx ldwork = nw;
    if (nb > 1 && nb < k) {
        if (lwork < lwkopt) {
            nb = lwork / (ldwork + kLdt);
            nbmin = imax(2, kNbMin);
        }
    }
    if (nb < nbmin || nb >= k) {
        dorml2_right(t, trans, m, n, k, a, lda, tau, c, ldc, work);
        return;
    }
    const idx iwt = 1 + nw * nb;
    idx i1, i2, i3;
    if (!notran) {
        i1 = 1;
        i2 = k;
        i3 = nb;
    } else {
        i1 = ((k - 1) / nb) * nb + 1;
        i2 = 1;
        i3 = -nb;
    }
    const char transt = notran ? 'T' : 'N';
    for (idx i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
        const idx ib = imin(nb, k - i + 1);
        dlarft_forward_rows(t, nq - i + 1, ib, &PC1_AE(a, lda, i, i), lda, &tau[i - 1],
                            &work[iwt - 1], kLdt);
        const idx ni = n - i + 1;
        dlarfb_right_forward_rows(t, transt, m, ni, ib, &PC1_AE(a, lda, i, i), lda, &work[iwt - 1],
                                  kLdt, &PC1_AE(c, ldc, 1, i), ldc, work, ldwork, src);
    }
}

// DORMBR with VECT = 'P', SIDE = 'R', TRANS = 'T': C := C P^T.
PC1_HD void dormbr_prt(const Team& t, idx m, idx n, idx k, const double* a, idx lda,
                       const double* tau, double* c, idx ldc, double* work, idx lwork,
                       double* src) {
    if (m == 0 || n == 0) return;
    const idx nq = n;
    const char transt = 'N';
    if (nq > k) {
        dormlq_right(t, transt, m, n, k, a, lda, tau, c, ldc, work, lwork, src);
    } else if (nq > 1) {
        dormlq_right(t, transt, m, n - 1, nq - 1, &PC1_AE(a, lda, 1, 2), lda, tau,
                     &PC1_AE(c, ldc, 1, 2), ldc, work, lwork, src);
    }
}

// ====================================================== bidiagonal SVD (DBDSDC)
// Statement-by-statement port of the DBDSDC call tree for COMPQ = 'I' without the
// updates of U (see the header comment). The scalar routines below are written with
// plain operators as in tenex/csrc/openblas_native/src/ob_lapack_bdsdc.cpp; every
// translation unit of tenex.pseudotime is compiled without contraction
// (-ffp-contract=off on the host, --fmad=false on the device), so each operator is one
// IEEE-754 operation evaluated left to right.

// DLARTG (la_xlartg).
PC1_HD void dlartg(double f, double g, double* c, double* s, double* r) {
    const double safmin = kSafeMinimum;
    const double safmax = 1.0 / safmin;
    const double rtmin = d_sqrt(safmin);
    const double rtmax = d_sqrt(safmax / 2);
    const double f1 = sg_fabs(f);
    const double g1 = sg_fabs(g);
    if (g == 0.0) {
        *c = 1.0;
        *s = 0.0;
        *r = f;
    } else if (f == 0.0) {
        *c = 0.0;
        *s = fsign(1.0, g);
        *r = g1;
    } else if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) {
        const double d = d_sqrt(f * f + g * g);
        *c = f1 / d;
        *r = fsign(d, f);
        *s = g / *r;
    } else {
        const double u = dmin(safmax, dmax3(safmin, f1, g1));
        const double fs = f / u;
        const double gs = g / u;
        const double d = d_sqrt(fs * fs + gs * gs);
        *c = sg_fabs(fs) / d;
        *r = fsign(d, f);
        *s = gs / *r;
        *r = *r * u;
    }
}

// DLAS2.
PC1_HD_CALL void dlas2(double f, double g, double h, double* ssmin, double* ssmax) {
    const double fa = sg_fabs(f), ga = sg_fabs(g), ha = sg_fabs(h);
    const double fhmn = dmin(fa, ha);
    const double fhmx = dmax(fa, ha);
    if (fhmn == 0.0) {
        *ssmin = 0.0;
        if (fhmx == 0.0) {
            *ssmax = ga;
        } else {
            const double q = dmin(fhmx, ga) / dmax(fhmx, ga);
            *ssmax = dmax(fhmx, ga) * d_sqrt(1.0 + q * q);
        }
    } else {
        if (ga < fhmx) {
            const double as = 1.0 + fhmn / fhmx;
            const double at = (fhmx - fhmn) / fhmx;
            const double q = ga / fhmx;
            const double au = q * q;
            const double c = 2.0 / (d_sqrt(as * as + au) + d_sqrt(at * at + au));
            *ssmin = fhmn * c;
            *ssmax = fhmx / c;
        } else {
            const double au = fhmx / ga;
            if (au == 0.0) {
                *ssmin = (fhmn * fhmx) / ga;
                *ssmax = ga;
            } else {
                const double as = 1.0 + fhmn / fhmx;
                const double at = (fhmx - fhmn) / fhmx;
                const double p1 = as * au, p2 = at * au;
                const double c = 1.0 / (d_sqrt(1.0 + p1 * p1) + d_sqrt(1.0 + p2 * p2));
                *ssmin = (fhmn * c) * au;
                *ssmin = *ssmin + *ssmin;
                *ssmax = ga / (c + c);
            }
        }
    }
}

// DLASV2.
PC1_HD_CALL void dlasv2(double f, double g, double h, double* ssmin, double* ssmax, double* snr,
                   double* csr, double* snl, double* csl) {
    double ft = f, fa = sg_fabs(ft), ht = h, ha = sg_fabs(h);
    int pmax = 1;
    const bool swap = (ha > fa);
    if (swap) {
        pmax = 3;
        double temp = ft;
        ft = ht;
        ht = temp;
        temp = fa;
        fa = ha;
        ha = temp;
    }
    const double gt = g, ga = sg_fabs(gt);
    double clt = 0.0, crt = 0.0, slt = 0.0, srt = 0.0;
    if (ga == 0.0) {
        *ssmin = ha;
        *ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        bool gasmal = true;
        if (ga > fa) {
            pmax = 2;
            if ((fa / ga) < kEpsilon) {
                gasmal = false;
                *ssmax = ga;
                if (ha > 1.0)
                    *ssmin = fa / (ga / ha);
                else
                    *ssmin = (fa / ga) * ha;
                clt = 1.0;
                slt = ht / gt;
                srt = 1.0;
                crt = ft / gt;
            }
        }
        if (gasmal) {
            const double d = fa - ha;
            double l;
            if (d == fa)
                l = 1.0;
            else
                l = d / fa;
            const double m = gt / ft;
            double t = 2.0 - l;
            const double mm = m * m;
            const double tt = t * t;
            const double s = d_sqrt(tt + mm);
            double r;
            if (l == 0.0)
                r = sg_fabs(m);
            else
                r = d_sqrt(l * l + mm);
            const double a = 0.5 * (s + r);
            *ssmin = ha / a;
            *ssmax = fa * a;
            if (mm == 0.0) {
                if (l == 0.0)
                    t = fsign(2.0, ft) * fsign(1.0, gt);
                else
                    t = gt / fsign(d, ft) + m / t;
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            l = d_sqrt(t * t + 4.0);
            crt = 2.0 / l;
            srt = t / l;
            clt = (crt + srt * m) / a;
            slt = ((ht / ft) * srt) / a;
        }
    }
    if (swap) {
        *csl = srt;
        *snl = crt;
        *csr = slt;
        *snr = clt;
    } else {
        *csl = clt;
        *snl = slt;
        *csr = crt;
        *snr = srt;
    }
    double tsign = 0.0;
    if (pmax == 1) tsign = fsign(1.0, *csr) * fsign(1.0, *csl) * fsign(1.0, f);
    if (pmax == 2) tsign = fsign(1.0, *snr) * fsign(1.0, *csl) * fsign(1.0, g);
    if (pmax == 3) tsign = fsign(1.0, *snr) * fsign(1.0, *snl) * fsign(1.0, h);
    *ssmax = fsign(*ssmax, tsign);
    *ssmin = fsign(*ssmin, tsign * fsign(1.0, f) * fsign(1.0, h));
}

// DLASR with PIVOT = 'V'.
PC1_HD_CALL void dlasr(char side, char direct, idx m, idx n, const double* c, const double* s,
                  double* a, idx lda) {
#define PC1_A(i, j) PC1_AE(a, lda, i, j)
    if (m == 0 || n == 0) return;
    if (lsame(side, 'L')) {
        if (lsame(direct, 'F')) {
            for (idx j = 1; j <= m - 1; ++j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (idx i = 1; i <= n; ++i) {
                        const double temp = PC1_A(j + 1, i);
                        PC1_A(j + 1, i) = ctemp * temp - stemp * PC1_A(j, i);
                        PC1_A(j, i) = stemp * temp + ctemp * PC1_A(j, i);
                    }
                }
            }
        } else {
            for (idx j = m - 1; j >= 1; --j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (idx i = 1; i <= n; ++i) {
                        const double temp = PC1_A(j + 1, i);
                        PC1_A(j + 1, i) = ctemp * temp - stemp * PC1_A(j, i);
                        PC1_A(j, i) = stemp * temp + ctemp * PC1_A(j, i);
                    }
                }
            }
        }
    } else {
        if (lsame(direct, 'F')) {
            for (idx j = 1; j <= n - 1; ++j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (idx i = 1; i <= m; ++i) {
                        const double temp = PC1_A(i, j + 1);
                        PC1_A(i, j + 1) = ctemp * temp - stemp * PC1_A(i, j);
                        PC1_A(i, j) = stemp * temp + ctemp * PC1_A(i, j);
                    }
                }
            }
        } else {
            for (idx j = n - 1; j >= 1; --j) {
                const double ctemp = c[j - 1], stemp = s[j - 1];
                if (ctemp != 1.0 || stemp != 0.0) {
                    for (idx i = 1; i <= m; ++i) {
                        const double temp = PC1_A(i, j + 1);
                        PC1_A(i, j + 1) = ctemp * temp - stemp * PC1_A(i, j);
                        PC1_A(i, j) = stemp * temp + ctemp * PC1_A(i, j);
                    }
                }
            }
        }
    }
#undef PC1_A
}

// DLAMRG.
PC1_HD_CALL void dlamrg(idx n1, idx n2, const double* a, idx dtrd1, idx dtrd2, int32_t* index) {
    idx n1sv = n1, n2sv = n2;
    idx ind1 = (dtrd1 > 0) ? 1 : n1;
    idx ind2 = (dtrd2 > 0) ? 1 + n1 : n1 + n2;
    idx i = 1;
    while (n1sv > 0 && n2sv > 0) {
        if (a[ind1 - 1] <= a[ind2 - 1]) {
            index[i - 1] = static_cast<int32_t>(ind1);
            ++i;
            ind1 += dtrd1;
            --n1sv;
        } else {
            index[i - 1] = static_cast<int32_t>(ind2);
            ++i;
            ind2 += dtrd2;
            --n2sv;
        }
    }
    if (n1sv == 0) {
        for (idx q = 1; q <= n2sv; ++q) {
            index[i - 1] = static_cast<int32_t>(ind2);
            ++i;
            ind2 += dtrd2;
        }
    } else {
        for (idx q = 1; q <= n1sv; ++q) {
            index[i - 1] = static_cast<int32_t>(ind1);
            ++i;
            ind1 += dtrd1;
        }
    }
}

// Levels of DLASDT: INT(LOG(MAX(1, n) / (msub + 1)) / LOG(2)) + 1 without a logarithm,
// for the arguments DLASD0 passes (n > msub): the largest k with (msub + 1) 2^k <= n,
// plus one.
PC1_HD idx dlasdt_levels(idx n, idx msub) {
    const idx maxn = imax(1, n);
    idx k = 0;
    while ((msub + 1) * (idx{2} << k) <= maxn) ++k;
    return k + 1;
}
PC1_HD_CALL void dlasdt(idx n, idx* lvl, idx* nd, int32_t* inode, int32_t* ndiml, int32_t* ndimr,
                   idx msub) {
    *lvl = dlasdt_levels(n, msub);
    idx i = n / 2;
    inode[0] = static_cast<int32_t>(i + 1);
    ndiml[0] = static_cast<int32_t>(i);
    ndimr[0] = static_cast<int32_t>(n - i - 1);
    idx il = 0, ir = 1, llst = 1;
    for (idx nlvl = 1; nlvl <= *lvl - 1; ++nlvl) {
        for (i = 0; i <= llst - 1; ++i) {
            il += 2;
            ir += 2;
            const idx ncrnt = llst + i;
            ndiml[il - 1] = ndiml[ncrnt - 1] / 2;
            ndimr[il - 1] = ndiml[ncrnt - 1] - ndiml[il - 1] - 1;
            inode[il - 1] = inode[ncrnt - 1] - ndimr[il - 1] - 1;
            ndiml[ir - 1] = ndimr[ncrnt - 1] / 2;
            ndimr[ir - 1] = ndimr[ncrnt - 1] - ndiml[ir - 1] - 1;
            inode[ir - 1] = inode[ncrnt - 1] + ndiml[ir - 1] + 1;
        }
        llst = llst * 2;
    }
    *nd = llst * 2 - 1;
}

// DLAED6. The scale constants BASE**INT(LOG(SAFMIN)/LOG(BASE)/3) = 2^-340 and their
// powers are exact powers of two.
PC1_HD_CALL void dlaed6(idx kniter, bool orgati, double rho, const double* d, const double* z,
                   double finit, double* tau_out, int32_t* info) {
    const idx maxit = 40;
    double tau;
    *info = 0;
    double lbd, ubd;
    if (orgati) {
        lbd = d[1];
        ubd = d[2];
    } else {
        lbd = d[0];
        ubd = d[1];
    }
    if (finit < 0.0)
        lbd = 0.0;
    else
        ubd = 0.0;
    idx niter = 1;
    tau = 0.0;
    double a, b, c, temp;
    if (kniter == 2) {
        if (orgati) {
            temp = (d[2] - d[1]) / 2.0;
            c = rho + z[0] / ((d[0] - d[1]) - temp);
            a = c * (d[1] + d[2]) + z[1] + z[2];
            b = c * d[1] * d[2] + z[1] * d[2] + z[2] * d[1];
        } else {
            temp = (d[0] - d[1]) / 2.0;
            c = rho + z[2] / ((d[2] - d[1]) - temp);
            a = c * (d[0] + d[1]) + z[0] + z[1];
            b = c * d[0] * d[1] + z[0] * d[1] + z[1] * d[0];
        }
        temp = dmax3(sg_fabs(a), sg_fabs(b), sg_fabs(c));
        a = a / temp;
        b = b / temp;
        c = c / temp;
        if (c == 0.0)
            tau = b / a;
        else if (a <= 0.0)
            tau = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
        else
            tau = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
        if (tau < lbd || tau > ubd) tau = (lbd + ubd) / 2.0;
        if (d[0] == tau || d[1] == tau || d[2] == tau) {
            tau = 0.0;
        } else {
            temp = finit + tau * z[0] / (d[0] * (d[0] - tau)) + tau * z[1] / (d[1] * (d[1] - tau)) +
                   tau * z[2] / (d[2] * (d[2] - tau));
            if (temp <= 0.0)
                lbd = tau;
            else
                ubd = tau;
            if (sg_fabs(finit) <= sg_fabs(temp)) tau = 0.0;
        }
    }
    const double eps = kEpsilon;
    const double small1 = 0x1p-340;
    const double sminv1 = 1.0 / small1;
    const double small2 = small1 * small1;
    const double sminv2 = sminv1 * sminv1;
    if (orgati)
        temp = dmin(sg_fabs(d[1] - tau), sg_fabs(d[2] - tau));
    else
        temp = dmin(sg_fabs(d[0] - tau), sg_fabs(d[1] - tau));
    bool scale = false;
    double sclfac = 1.0, sclinv = 1.0;
    double dscale[3], zscale[3];
    if (temp <= small1) {
        scale = true;
        if (temp <= small2) {
            sclfac = sminv2;
            sclinv = small2;
        } else {
            sclfac = sminv1;
            sclinv = small1;
        }
        for (int i = 0; i < 3; ++i) {
            dscale[i] = d[i] * sclfac;
            zscale[i] = z[i] * sclfac;
        }
        tau = tau * sclfac;
        lbd = lbd * sclfac;
        ubd = ubd * sclfac;
    } else {
        for (int i = 0; i < 3; ++i) {
            dscale[i] = d[i];
            zscale[i] = z[i];
        }
    }
    double fc = 0.0, df = 0.0, ddf = 0.0;
    for (int i = 0; i < 3; ++i) {
        temp = 1.0 / (dscale[i] - tau);
        const double temp1 = zscale[i] * temp;
        const double temp2 = temp1 * temp;
        const double temp3 = temp2 * temp;
        fc = fc + temp1 / dscale[i];
        df = df + temp2;
        ddf = ddf + temp3;
    }
    double f = finit + tau * fc;
    if (sg_fabs(f) <= 0.0) goto done;
    if (f <= 0.0)
        lbd = tau;
    else
        ubd = tau;
    {
        const idx iter = niter + 1;
        for (niter = iter; niter <= maxit; ++niter) {
            double temp1, temp2;
            if (orgati) {
                temp1 = dscale[1] - tau;
                temp2 = dscale[2] - tau;
            } else {
                temp1 = dscale[0] - tau;
                temp2 = dscale[1] - tau;
            }
            a = (temp1 + temp2) * f - temp1 * temp2 * df;
            b = temp1 * temp2 * f;
            c = f - (temp1 + temp2) * df + temp1 * temp2 * ddf;
            temp = dmax3(sg_fabs(a), sg_fabs(b), sg_fabs(c));
            a = a / temp;
            b = b / temp;
            c = c / temp;
            double eta;
            if (c == 0.0)
                eta = b / a;
            else if (a <= 0.0)
                eta = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            else
                eta = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
            if (f * eta >= 0.0) eta = -f / df;
            tau = tau + eta;
            if (tau < lbd || tau > ubd) tau = (lbd + ubd) / 2.0;
            fc = 0.0;
            double erretm = 0.0;
            df = 0.0;
            ddf = 0.0;
            for (int i = 0; i < 3; ++i) {
                if ((dscale[i] - tau) != 0.0) {
                    temp = 1.0 / (dscale[i] - tau);
                    const double t1 = zscale[i] * temp;
                    const double t2 = t1 * temp;
                    const double t3 = t2 * temp;
                    const double t4 = t1 / dscale[i];
                    fc = fc + t4;
                    erretm = erretm + sg_fabs(t4);
                    df = df + t2;
                    ddf = ddf + t3;
                } else {
                    goto done;
                }
            }
            f = finit + tau * fc;
            erretm = 8.0 * (sg_fabs(finit) + sg_fabs(tau) * erretm) + sg_fabs(tau) * df;
            if ((sg_fabs(f) <= 4.0 * eps * erretm) || ((ubd - lbd) <= 4.0 * eps * sg_fabs(tau)))
                goto done;
            if (f <= 0.0)
                lbd = tau;
            else
                ubd = tau;
        }
        *info = 1;
    }
done:
    if (scale) tau = tau * sclinv;
    *tau_out = tau;
}

// DLASD5.
PC1_HD_CALL void dlasd5(idx i, const double* d, const double* z, double* delta, double rho,
                   double* dsigma, double* work) {
    const double del = d[1] - d[0];
    const double delsq = del * (d[1] + d[0]);
    double b, c, tau;
    if (i == 1) {
        const double w = 1.0 + 4.0 * rho *
                                   (z[1] * z[1] / (d[0] + 3.0 * d[1]) -
                                    z[0] * z[0] / (3.0 * d[0] + d[1])) /
                                   del;
        if (w > 0.0) {
            b = delsq + rho * (z[0] * z[0] + z[1] * z[1]);
            c = rho * z[0] * z[0] * delsq;
            tau = 2.0 * c / (b + d_sqrt(sg_fabs(b * b - 4.0 * c)));
            tau = tau / (d[0] + d_sqrt(d[0] * d[0] + tau));
            *dsigma = d[0] + tau;
            delta[0] = -tau;
            delta[1] = del - tau;
            work[0] = 2.0 * d[0] + tau;
            work[1] = (d[0] + tau) + d[1];
        } else {
            b = -delsq + rho * (z[0] * z[0] + z[1] * z[1]);
            c = rho * z[1] * z[1] * delsq;
            if (b > 0.0)
                tau = -2.0 * c / (b + d_sqrt(b * b + 4.0 * c));
            else
                tau = (b - d_sqrt(b * b + 4.0 * c)) / 2.0;
            tau = tau / (d[1] + d_sqrt(sg_fabs(d[1] * d[1] + tau)));
            *dsigma = d[1] + tau;
            delta[0] = -(del + tau);
            delta[1] = -tau;
            work[0] = d[0] + tau + d[1];
            work[1] = 2.0 * d[1] + tau;
        }
    } else {
        b = -delsq + rho * (z[0] * z[0] + z[1] * z[1]);
        c = rho * z[1] * z[1] * delsq;
        if (b > 0.0)
            tau = (b + d_sqrt(b * b + 4.0 * c)) / 2.0;
        else
            tau = 2.0 * c / (-b + d_sqrt(b * b + 4.0 * c));
        tau = tau / (d[1] + d_sqrt(d[1] * d[1] + tau));
        *dsigma = d[1] + tau;
        delta[0] = -(del + tau);
        delta[1] = -tau;
        work[0] = d[0] + tau + d[1];
        work[1] = 2.0 * d[1] + tau;
    }
}

// DLASD4.
PC1_HD_CALL void dlasd4(idx n, idx i, const double* d_, const double* z_, double* delta_, double rho,
            double* sigma, double* work_, int32_t* info) {
#define D(k) d_[(k)-1]
#define Z(k) z_[(k)-1]
#define DELTA(k) delta_[(k)-1]
#define WORK(k) work_[(k)-1]
    const idx maxit = 400;
    *info = 0;
    if (n == 1) {
        *sigma = d_sqrt(D(1) * D(1) + rho * Z(1) * Z(1));
        DELTA(1) = 1.0;
        WORK(1) = 1.0;
        return;
    }
    if (n == 2) {
        dlasd5(i, d_, z_, delta_, rho, sigma, work_);
        return;
    }
    const double eps = kEpsilon;
    const double rhoinv = 1.0 / rho;
    double tau2 = 0.0;
    double a, b, c, delsq, delsq2, dphi, dpsi, dtnsq, dtnsq1, erretm, eta, phi, psi, tau, temp,
        temp1, temp2, w, dw, prew, sglb, sgub, sq2, dtiim, dtiip, dtipsq, dtisq;
    double dd[3], zz[3];
    idx ii, iim1, iip1, ip1, iter, niter;
    bool orgati, swtch, swtch3, geomavg;
    if (i == n) {
        ii = n - 1;
        niter = 1;
        temp = rho / 2.0;
        temp1 = temp / (D(n) + d_sqrt(D(n) * D(n) + temp));
        for (idx j = 1; j <= n; ++j) {
            WORK(j) = D(j) + D(n) + temp1;
            DELTA(j) = (D(j) - D(n)) - temp1;
        }
        psi = 0.0;
        for (idx j = 1; j <= n - 2; ++j) psi = psi + Z(j) * Z(j) / (DELTA(j) * WORK(j));
        c = rhoinv + psi;
        w = c + Z(ii) * Z(ii) / (DELTA(ii) * WORK(ii)) + Z(n) * Z(n) / (DELTA(n) * WORK(n));
        if (w <= 0.0) {
            temp1 = d_sqrt(D(n) * D(n) + rho);
            temp = Z(n - 1) * Z(n - 1) /
                       ((D(n - 1) + temp1) * (D(n) - D(n - 1) + rho / (D(n) + temp1))) +
                   Z(n) * Z(n) / rho;
            if (c <= temp) {
                tau = rho;
            } else {
                delsq = (D(n) - D(n - 1)) * (D(n) + D(n - 1));
                a = -c * delsq + Z(n - 1) * Z(n - 1) + Z(n) * Z(n);
                b = Z(n) * Z(n) * delsq;
                if (a < 0.0)
                    tau2 = 2.0 * b / (d_sqrt(a * a + 4.0 * b * c) - a);
                else
                    tau2 = (a + d_sqrt(a * a + 4.0 * b * c)) / (2.0 * c);
                tau = tau2 / (D(n) + d_sqrt(D(n) * D(n) + tau2));
            }
        } else {
            delsq = (D(n) - D(n - 1)) * (D(n) + D(n - 1));
            a = -c * delsq + Z(n - 1) * Z(n - 1) + Z(n) * Z(n);
            b = Z(n) * Z(n) * delsq;
            if (a < 0.0)
                tau2 = 2.0 * b / (d_sqrt(a * a + 4.0 * b * c) - a);
            else
                tau2 = (a + d_sqrt(a * a + 4.0 * b * c)) / (2.0 * c);
            tau = tau2 / (D(n) + d_sqrt(D(n) * D(n) + tau2));
        }
        *sigma = D(n) + tau;
        for (idx j = 1; j <= n; ++j) {
            DELTA(j) = (D(j) - D(n)) - tau;
            WORK(j) = D(j) + D(n) + tau;
        }
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (idx j = 1; j <= ii; ++j) {
            temp = Z(j) / (DELTA(j) * WORK(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = sg_fabs(erretm);
        temp = Z(n) / (DELTA(n) * WORK(n));
        phi = Z(n) * temp;
        dphi = temp * temp;
        erretm = 8.0 * (-phi - psi) + erretm - phi + rhoinv;
        w = rhoinv + phi + psi;
        if (sg_fabs(w) <= eps * erretm) goto done;
        ++niter;
        dtnsq1 = WORK(n - 1) * DELTA(n - 1);
        dtnsq = WORK(n) * DELTA(n);
        c = w - dtnsq1 * dpsi - dtnsq * dphi;
        a = (dtnsq + dtnsq1) * w - dtnsq * dtnsq1 * (dpsi + dphi);
        b = dtnsq * dtnsq1 * w;
        if (c < 0.0) c = sg_fabs(c);
        if (c == 0.0)
            eta = rho - *sigma * *sigma;
        else if (a >= 0.0)
            eta = (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
        else
            eta = 2.0 * b / (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
        if (w * eta > 0.0) eta = -w / (dpsi + dphi);
        temp = eta - dtnsq;
        if (temp > rho) eta = rho + dtnsq;
        eta = eta / (*sigma + d_sqrt(eta + *sigma * *sigma));
        tau = tau + eta;
        *sigma = *sigma + eta;
        for (idx j = 1; j <= n; ++j) {
            DELTA(j) = DELTA(j) - eta;
            WORK(j) = WORK(j) + eta;
        }
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (idx j = 1; j <= ii; ++j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = sg_fabs(erretm);
        tau2 = WORK(n) * DELTA(n);
        temp = Z(n) / tau2;
        phi = Z(n) * temp;
        dphi = temp * temp;
        erretm = 8.0 * (-phi - psi) + erretm - phi + rhoinv;
        w = rhoinv + phi + psi;
        iter = niter + 1;
        for (niter = iter; niter <= maxit; ++niter) {
            if (sg_fabs(w) <= eps * erretm) goto done;
            dtnsq1 = WORK(n - 1) * DELTA(n - 1);
            dtnsq = WORK(n) * DELTA(n);
            c = w - dtnsq1 * dpsi - dtnsq * dphi;
            a = (dtnsq + dtnsq1) * w - dtnsq1 * dtnsq * (dpsi + dphi);
            b = dtnsq1 * dtnsq * w;
            if (a >= 0.0)
                eta = (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            else
                eta = 2.0 * b / (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
            if (w * eta > 0.0) eta = -w / (dpsi + dphi);
            temp = eta - dtnsq;
            if (temp <= 0.0) eta = eta / 2.0;
            eta = eta / (*sigma + d_sqrt(eta + *sigma * *sigma));
            tau = tau + eta;
            *sigma = *sigma + eta;
            for (idx j = 1; j <= n; ++j) {
                DELTA(j) = DELTA(j) - eta;
                WORK(j) = WORK(j) + eta;
            }
            dpsi = 0.0;
            psi = 0.0;
            erretm = 0.0;
            for (idx j = 1; j <= ii; ++j) {
                temp = Z(j) / (WORK(j) * DELTA(j));
                psi = psi + Z(j) * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = sg_fabs(erretm);
            tau2 = WORK(n) * DELTA(n);
            temp = Z(n) / tau2;
            phi = Z(n) * temp;
            dphi = temp * temp;
            erretm = 8.0 * (-phi - psi) + erretm - phi + rhoinv;
            w = rhoinv + phi + psi;
        }
        *info = 1;
        goto done;
    } else {
        niter = 1;
        ip1 = i + 1;
        delsq = (D(ip1) - D(i)) * (D(ip1) + D(i));
        delsq2 = delsq / 2.0;
        sq2 = d_sqrt((D(i) * D(i) + D(ip1) * D(ip1)) / 2.0);
        temp = delsq2 / (D(i) + sq2);
        for (idx j = 1; j <= n; ++j) {
            WORK(j) = D(j) + D(i) + temp;
            DELTA(j) = (D(j) - D(i)) - temp;
        }
        psi = 0.0;
        for (idx j = 1; j <= i - 1; ++j) psi = psi + Z(j) * Z(j) / (WORK(j) * DELTA(j));
        phi = 0.0;
        for (idx j = n; j >= i + 2; --j) phi = phi + Z(j) * Z(j) / (WORK(j) * DELTA(j));
        c = rhoinv + psi + phi;
        w = c + Z(i) * Z(i) / (WORK(i) * DELTA(i)) + Z(ip1) * Z(ip1) / (WORK(ip1) * DELTA(ip1));
        geomavg = false;
        if (w > 0.0) {
            orgati = true;
            ii = i;
            sglb = 0.0;
            sgub = delsq2 / (D(i) + sq2);
            a = c * delsq + Z(i) * Z(i) + Z(ip1) * Z(ip1);
            b = Z(i) * Z(i) * delsq;
            if (a > 0.0)
                tau2 = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
            else
                tau2 = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            tau = tau2 / (D(i) + d_sqrt(D(i) * D(i) + tau2));
            temp = d_sqrt(eps);
            if ((D(i) <= temp * D(ip1)) && (sg_fabs(Z(i)) <= temp) && (D(i) > 0.0)) {
                tau = dmin(10.0 * D(i), sgub);
                geomavg = true;
            }
        } else {
            orgati = false;
            ii = ip1;
            sglb = -delsq2 / (D(ii) + sq2);
            sgub = 0.0;
            a = c * delsq - Z(i) * Z(i) - Z(ip1) * Z(ip1);
            b = Z(ip1) * Z(ip1) * delsq;
            if (a < 0.0)
                tau2 = 2.0 * b / (a - d_sqrt(sg_fabs(a * a + 4.0 * b * c)));
            else
                tau2 = -(a + d_sqrt(sg_fabs(a * a + 4.0 * b * c))) / (2.0 * c);
            tau = tau2 / (D(ip1) + d_sqrt(sg_fabs(D(ip1) * D(ip1) + tau2)));
        }
        *sigma = D(ii) + tau;
        for (idx j = 1; j <= n; ++j) {
            WORK(j) = D(j) + D(ii) + tau;
            DELTA(j) = (D(j) - D(ii)) - tau;
        }
        iim1 = ii - 1;
        iip1 = ii + 1;
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (idx j = 1; j <= iim1; ++j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = sg_fabs(erretm);
        dphi = 0.0;
        phi = 0.0;
        for (idx j = n; j >= iip1; --j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            phi = phi + Z(j) * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
        }
        w = rhoinv + phi + psi;
        swtch3 = false;
        if (orgati) {
            if (w < 0.0) swtch3 = true;
        } else {
            if (w > 0.0) swtch3 = true;
        }
        if (ii == 1 || ii == n) swtch3 = false;
        temp = Z(ii) / (WORK(ii) * DELTA(ii));
        dw = dpsi + dphi + temp * temp;
        temp = Z(ii) * temp;
        w = w + temp;
        erretm = 8.0 * (phi - psi) + erretm + 2.0 * rhoinv + 3.0 * sg_fabs(temp);
        if (sg_fabs(w) <= eps * erretm) goto done;
        if (w <= 0.0)
            sglb = dmax(sglb, tau);
        else
            sgub = dmin(sgub, tau);
        ++niter;
        // ---- first iteration
        if (!swtch3) {
            dtipsq = WORK(ip1) * DELTA(ip1);
            dtisq = WORK(i) * DELTA(i);
            if (orgati) {
                const double q = Z(i) / dtisq;
                c = w - dtipsq * dw + delsq * (q * q);
            } else {
                const double q = Z(ip1) / dtipsq;
                c = w - dtisq * dw - delsq * (q * q);
            }
            a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
            b = dtipsq * dtisq * w;
            if (c == 0.0) {
                if (a == 0.0) {
                    if (orgati)
                        a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                    else
                        a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                }
                eta = b / a;
            } else if (a <= 0.0) {
                eta = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
            } else {
                eta = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
            }
        } else {
            dtiim = WORK(iim1) * DELTA(iim1);
            dtiip = WORK(iip1) * DELTA(iip1);
            temp = rhoinv + psi + phi;
            if (orgati) {
                temp1 = Z(iim1) / dtiim;
                temp1 = temp1 * temp1;
                c = (temp - dtiip * (dpsi + dphi)) -
                    (D(iim1) - D(iip1)) * (D(iim1) + D(iip1)) * temp1;
                zz[0] = Z(iim1) * Z(iim1);
                if (dpsi < temp1)
                    zz[2] = dtiip * dtiip * dphi;
                else
                    zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi);
            } else {
                temp1 = Z(iip1) / dtiip;
                temp1 = temp1 * temp1;
                c = (temp - dtiim * (dpsi + dphi)) -
                    (D(iip1) - D(iim1)) * (D(iim1) + D(iip1)) * temp1;
                if (dphi < temp1)
                    zz[0] = dtiim * dtiim * dpsi;
                else
                    zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1));
                zz[2] = Z(iip1) * Z(iip1);
            }
            zz[1] = Z(ii) * Z(ii);
            dd[0] = dtiim;
            dd[1] = DELTA(ii) * WORK(ii);
            dd[2] = dtiip;
            dlaed6(niter, orgati, c, dd, zz, w, &eta, info);
            if (*info != 0) {
                swtch3 = false;
                *info = 0;
                dtipsq = WORK(ip1) * DELTA(ip1);
                dtisq = WORK(i) * DELTA(i);
                if (orgati) {
                    const double q = Z(i) / dtisq;
                    c = w - dtipsq * dw + delsq * (q * q);
                } else {
                    const double q = Z(ip1) / dtipsq;
                    c = w - dtisq * dw - delsq * (q * q);
                }
                a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                b = dtipsq * dtisq * w;
                if (c == 0.0) {
                    if (a == 0.0) {
                        if (orgati)
                            a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                        else
                            a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                    }
                    eta = b / a;
                } else if (a <= 0.0) {
                    eta = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
                } else {
                    eta = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
                }
            }
        }
        if (w * eta >= 0.0) eta = -w / dw;
        eta = eta / (*sigma + d_sqrt(*sigma * *sigma + eta));
        temp = tau + eta;
        if (temp > sgub || temp < sglb) {
            if (w < 0.0)
                eta = (sgub - tau) / 2.0;
            else
                eta = (sglb - tau) / 2.0;
            if (geomavg) {
                if (w < 0.0) {
                    if (tau > 0.0) eta = d_sqrt(sgub * tau) - tau;
                } else {
                    if (sglb > 0.0) eta = d_sqrt(sglb * tau) - tau;
                }
            }
        }
        prew = w;
        tau = tau + eta;
        *sigma = *sigma + eta;
        for (idx j = 1; j <= n; ++j) {
            WORK(j) = WORK(j) + eta;
            DELTA(j) = DELTA(j) - eta;
        }
        dpsi = 0.0;
        psi = 0.0;
        erretm = 0.0;
        for (idx j = 1; j <= iim1; ++j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            psi = psi + Z(j) * temp;
            dpsi = dpsi + temp * temp;
            erretm = erretm + psi;
        }
        erretm = sg_fabs(erretm);
        dphi = 0.0;
        phi = 0.0;
        for (idx j = n; j >= iip1; --j) {
            temp = Z(j) / (WORK(j) * DELTA(j));
            phi = phi + Z(j) * temp;
            dphi = dphi + temp * temp;
            erretm = erretm + phi;
        }
        tau2 = WORK(ii) * DELTA(ii);
        temp = Z(ii) / tau2;
        dw = dpsi + dphi + temp * temp;
        temp = Z(ii) * temp;
        w = rhoinv + phi + psi + temp;
        erretm = 8.0 * (phi - psi) + erretm + 2.0 * rhoinv + 3.0 * sg_fabs(temp);
        swtch = false;
        if (orgati) {
            if (-w > sg_fabs(prew) / 10.0) swtch = true;
        } else {
            if (w > sg_fabs(prew) / 10.0) swtch = true;
        }
        iter = niter + 1;
        for (niter = iter; niter <= maxit; ++niter) {
            if (sg_fabs(w) <= eps * erretm) goto done;
            if (w <= 0.0)
                sglb = dmax(sglb, tau);
            else
                sgub = dmin(sgub, tau);
            if (!swtch3) {
                dtipsq = WORK(ip1) * DELTA(ip1);
                dtisq = WORK(i) * DELTA(i);
                if (!swtch) {
                    if (orgati) {
                        const double q = Z(i) / dtisq;
                        c = w - dtipsq * dw + delsq * (q * q);
                    } else {
                        const double q = Z(ip1) / dtipsq;
                        c = w - dtisq * dw - delsq * (q * q);
                    }
                } else {
                    temp = Z(ii) / (WORK(ii) * DELTA(ii));
                    if (orgati)
                        dpsi = dpsi + temp * temp;
                    else
                        dphi = dphi + temp * temp;
                    c = w - dtisq * dpsi - dtipsq * dphi;
                }
                a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                b = dtipsq * dtisq * w;
                if (c == 0.0) {
                    if (a == 0.0) {
                        if (!swtch) {
                            if (orgati)
                                a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                            else
                                a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                        } else {
                            a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi;
                        }
                    }
                    eta = b / a;
                } else if (a <= 0.0) {
                    eta = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
                } else {
                    eta = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
                }
            } else {
                dtiim = WORK(iim1) * DELTA(iim1);
                dtiip = WORK(iip1) * DELTA(iip1);
                temp = rhoinv + psi + phi;
                if (swtch) {
                    c = temp - dtiim * dpsi - dtiip * dphi;
                    zz[0] = dtiim * dtiim * dpsi;
                    zz[2] = dtiip * dtiip * dphi;
                } else {
                    if (orgati) {
                        temp1 = Z(iim1) / dtiim;
                        temp1 = temp1 * temp1;
                        temp2 = (D(iim1) - D(iip1)) * (D(iim1) + D(iip1)) * temp1;
                        c = temp - dtiip * (dpsi + dphi) - temp2;
                        zz[0] = Z(iim1) * Z(iim1);
                        if (dpsi < temp1)
                            zz[2] = dtiip * dtiip * dphi;
                        else
                            zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi);
                    } else {
                        temp1 = Z(iip1) / dtiip;
                        temp1 = temp1 * temp1;
                        temp2 = (D(iip1) - D(iim1)) * (D(iim1) + D(iip1)) * temp1;
                        c = temp - dtiim * (dpsi + dphi) - temp2;
                        if (dphi < temp1)
                            zz[0] = dtiim * dtiim * dpsi;
                        else
                            zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1));
                        zz[2] = Z(iip1) * Z(iip1);
                    }
                }
                dd[0] = dtiim;
                dd[1] = DELTA(ii) * WORK(ii);
                dd[2] = dtiip;
                dlaed6(niter, orgati, c, dd, zz, w, &eta, info);
                if (*info != 0) {
                    swtch3 = false;
                    *info = 0;
                    dtipsq = WORK(ip1) * DELTA(ip1);
                    dtisq = WORK(i) * DELTA(i);
                    if (!swtch) {
                        if (orgati) {
                            const double q = Z(i) / dtisq;
                            c = w - dtipsq * dw + delsq * (q * q);
                        } else {
                            const double q = Z(ip1) / dtipsq;
                            c = w - dtisq * dw - delsq * (q * q);
                        }
                    } else {
                        temp = Z(ii) / (WORK(ii) * DELTA(ii));
                        if (orgati)
                            dpsi = dpsi + temp * temp;
                        else
                            dphi = dphi + temp * temp;
                        c = w - dtisq * dpsi - dtipsq * dphi;
                    }
                    a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
                    b = dtipsq * dtisq * w;
                    if (c == 0.0) {
                        if (a == 0.0) {
                            if (!swtch) {
                                if (orgati)
                                    a = Z(i) * Z(i) + dtipsq * dtipsq * (dpsi + dphi);
                                else
                                    a = Z(ip1) * Z(ip1) + dtisq * dtisq * (dpsi + dphi);
                            } else {
                                a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi;
                            }
                        }
                        eta = b / a;
                    } else if (a <= 0.0) {
                        eta = (a - d_sqrt(sg_fabs(a * a - 4.0 * b * c))) / (2.0 * c);
                    } else {
                        eta = 2.0 * b / (a + d_sqrt(sg_fabs(a * a - 4.0 * b * c)));
                    }
                }
            }
            if (w * eta >= 0.0) eta = -w / dw;
            eta = eta / (*sigma + d_sqrt(*sigma * *sigma + eta));
            temp = tau + eta;
            if (temp > sgub || temp < sglb) {
                if (w < 0.0)
                    eta = (sgub - tau) / 2.0;
                else
                    eta = (sglb - tau) / 2.0;
                if (geomavg) {
                    if (w < 0.0) {
                        if (tau > 0.0) eta = d_sqrt(sgub * tau) - tau;
                    } else {
                        if (sglb > 0.0) eta = d_sqrt(sglb * tau) - tau;
                    }
                }
            }
            prew = w;
            tau = tau + eta;
            *sigma = *sigma + eta;
            for (idx j = 1; j <= n; ++j) {
                WORK(j) = WORK(j) + eta;
                DELTA(j) = DELTA(j) - eta;
            }
            dpsi = 0.0;
            psi = 0.0;
            erretm = 0.0;
            for (idx j = 1; j <= iim1; ++j) {
                temp = Z(j) / (WORK(j) * DELTA(j));
                psi = psi + Z(j) * temp;
                dpsi = dpsi + temp * temp;
                erretm = erretm + psi;
            }
            erretm = sg_fabs(erretm);
            dphi = 0.0;
            phi = 0.0;
            for (idx j = n; j >= iip1; --j) {
                temp = Z(j) / (WORK(j) * DELTA(j));
                phi = phi + Z(j) * temp;
                dphi = dphi + temp * temp;
                erretm = erretm + phi;
            }
            tau2 = WORK(ii) * DELTA(ii);
            temp = Z(ii) / tau2;
            dw = dpsi + dphi + temp * temp;
            temp = Z(ii) * temp;
            w = rhoinv + phi + psi + temp;
            erretm = 8.0 * (phi - psi) + erretm + 2.0 * rhoinv + 3.0 * sg_fabs(temp);
            if (w * prew > 0.0 && sg_fabs(w) > sg_fabs(prew) / 10.0) swtch = !swtch;
        }
        *info = 1;
    }
done:
    return;
#undef D
#undef Z
#undef DELTA
#undef WORK
}


// DLASD2 without the U part (U2 keeps its first column, which holds Z during the
// deflation).
PC1_HD_CALL void dlasd2(idx nl, idx nr, idx sqre, idx* k_out, double* d_, double* z_,
                   double alpha, double beta, double* vt, idx ldvt, double* dsigma_, double* u2,
                   idx ldu2, double* vt2, idx ldvt2, int32_t* idxp_, int32_t* idx_,
                   int32_t* idxc_, int32_t* idxq_, int32_t* coltyp_, int32_t* info) {
#define D(k) d_[(k)-1]
#define Z(k) z_[(k)-1]
#define DSIGMA(k) dsigma_[(k)-1]
#define IDXP(k) idxp_[(k)-1]
#define IDX(k) idx_[(k)-1]
#define IDXC(k) idxc_[(k)-1]
#define IDXQ(k) idxq_[(k)-1]
#define COLTYP(k) coltyp_[(k)-1]
#define VT(i, j) PC1_AE(vt, ldvt, i, j)
#define U2(i, j) PC1_AE(u2, ldu2, i, j)
#define VT2(i, j) PC1_AE(vt2, ldvt2, i, j)
    *info = 0;
    const idx n = nl + nr + 1;
    const idx m = n + sqre;
    const idx nlp1 = nl + 1, nlp2 = nl + 2;
    const double z1 = alpha * VT(nlp1, nlp1);
    Z(1) = z1;
    for (idx i = nl; i >= 1; --i) {
        Z(i + 1) = alpha * VT(i, nlp1);
        D(i + 1) = D(i);
        IDXQ(i + 1) = IDXQ(i) + 1;
    }
    for (idx i = nlp2; i <= m; ++i) Z(i) = beta * VT(i, nlp2);
    for (idx i = 2; i <= nlp1; ++i) COLTYP(i) = 1;
    for (idx i = nlp2; i <= n; ++i) COLTYP(i) = 2;
    for (idx i = nlp2; i <= n; ++i) IDXQ(i) = IDXQ(i) + nlp1;
    for (idx i = 2; i <= n; ++i) {
        DSIGMA(i) = D(IDXQ(i));
        U2(i, 1) = Z(IDXQ(i));
        IDXC(i) = COLTYP(IDXQ(i));
    }
    dlamrg(nl, nr, &DSIGMA(2), 1, 1, &IDX(2));
    for (idx i = 2; i <= n; ++i) {
        const idx idxi = 1 + IDX(i);
        D(i) = DSIGMA(idxi);
        Z(i) = U2(idxi, 1);
        COLTYP(i) = IDXC(idxi);
    }
    const double eps = kEpsilon;
    double tol = dmax(sg_fabs(alpha), sg_fabs(beta));
    tol = 8.0 * 8.0 * eps * dmax(sg_fabs(D(n)), tol);
    idx k = 1;
    idx k2 = n + 1;
    idx jprev = 0, j;
    double c = 1.0, s = 0.0;
    idx ctot[4], psm[4];
    for (j = 2; j <= n; ++j) {
        if (sg_fabs(Z(j)) <= tol) {
            --k2;
            IDXP(k2) = j;
            COLTYP(j) = 4;
            if (j == n) goto label120;
        } else {
            jprev = j;
            goto label90;
        }
    }
label90:
    j = jprev;
    for (;;) {
        ++j;
        if (j > n) break;
        if (sg_fabs(Z(j)) <= tol) {
            --k2;
            IDXP(k2) = j;
            COLTYP(j) = 4;
        } else {
            if ((D(j) - D(jprev)) <= tol) {
                s = Z(jprev);
                c = Z(j);
                const double tau = dlapy2(c, s);
                c = c / tau;
                s = -s / tau;
                Z(j) = tau;
                Z(jprev) = 0.0;
                idx idxjp = IDXQ(IDX(jprev) + 1);
                idx idxj = IDXQ(IDX(j) + 1);
                if (idxjp <= nlp1) --idxjp;
                if (idxj <= nlp1) --idxj;
                drot_s(m, &VT(idxjp, 1), ldvt, &VT(idxj, 1), ldvt, c, s);
                if (COLTYP(j) != COLTYP(jprev)) COLTYP(j) = 3;
                COLTYP(jprev) = 4;
                --k2;
                for (idx jp = jprev; jp <= j - 1; ++jp) IDXP(k2 + j - 1 - jp) = jp;
                jprev = j;
            } else {
                ++k;
                U2(k, 1) = Z(jprev);
                DSIGMA(k) = D(jprev);
                IDXP(k) = jprev;
                jprev = j;
            }
        }
    }
    // label 110
    ++k;
    U2(k, 1) = Z(jprev);
    DSIGMA(k) = D(jprev);
    IDXP(k) = jprev;
label120:
    for (j = 1; j <= 4; ++j) ctot[j - 1] = 0;
    for (j = 2; j <= n; ++j) {
        const idx ct = COLTYP(j);
        ctot[ct - 1] = ctot[ct - 1] + 1;
    }
    psm[0] = 2;
    psm[1] = 2 + ctot[0];
    psm[2] = psm[1] + ctot[1];
    psm[3] = psm[2] + ctot[2];
    for (j = 2; j <= n; ++j) {
        const idx jp = IDXP(j);
        const idx ct = COLTYP(jp);
        IDXC(psm[ct - 1]) = j;
        psm[ct - 1] = psm[ct - 1] + 1;
    }
    for (j = 2; j <= n; ++j) {
        const idx jp = IDXP(j);
        DSIGMA(j) = D(jp);
        idx idxj = IDXQ(IDX(IDXP(IDXC(j))) + 1);
        if (idxj <= nlp1) --idxj;
        dcopy_s(m, &VT(idxj, 1), ldvt, &VT2(j, 1), ldvt2);
    }
    DSIGMA(1) = 0.0;
    {
        const double hlftol = tol / 2.0;
        if (sg_fabs(DSIGMA(2)) <= hlftol) DSIGMA(2) = hlftol;
    }
    if (m > n) {
        Z(1) = dlapy2(z1, Z(m));
        if (Z(1) <= tol) {
            c = 1.0;
            s = 0.0;
            Z(1) = tol;
        } else {
            c = z1 / Z(1);
            s = Z(m) / Z(1);
        }
    } else {
        if (sg_fabs(z1) <= tol)
            Z(1) = tol;
        else
            Z(1) = z1;
    }
    dcopy_s(k - 1, &U2(2, 1), 1, &Z(2), 1);
    if (m > n) {
        for (idx i = 1; i <= nlp1; ++i) {
            VT(m, i) = -s * VT(nlp1, i);
            VT2(1, i) = c * VT(nlp1, i);
        }
        for (idx i = nlp2; i <= m; ++i) {
            VT2(1, i) = s * VT(m, i);
            VT(m, i) = c * VT(m, i);
        }
    } else {
        dcopy_s(m, &VT(nlp1, 1), ldvt, &VT2(1, 1), ldvt2);
    }
    if (m > n) dcopy_s(m, &VT(m, 1), ldvt, &VT2(m, 1), ldvt2);
    if (n > k) {
        dcopy_s(n - k, &DSIGMA(k + 1), 1, &D(k + 1), 1);
        for (idx jj = 1; jj <= m; ++jj)
            for (idx ii = 1; ii <= n - k; ++ii) VT(k + ii, jj) = VT2(k + ii, jj);
    }
    for (j = 1; j <= 4; ++j) COLTYP(j) = ctot[j - 1];
    *k_out = k;
#undef D
#undef Z
#undef DSIGMA
#undef IDXP
#undef IDX
#undef IDXC
#undef IDXQ
#undef COLTYP
#undef VT
#undef U2
#undef VT2
}


// DBDSQR with vectors.
PC1_HD_CALL void dbdsqr(char uplo, idx n, idx ncvt, idx nru, idx ncc, double* d_, double* e_,
            double* vt, idx ldvt, double* u, idx ldu, double* c_, idx ldc,
            double* work_, int32_t* info) {
#define D(k) d_[(k)-1]
#define E(k) e_[(k)-1]
#define WORK(k) work_[(k)-1]
#define VT(i, j) PC1_AE(vt, ldvt, i, j)
#define U(i, j) PC1_AE(u, ldu, i, j)
#define C(i, j) PC1_AE(c_, ldc, i, j)
    const double hndrth = 0.01;
    const idx maxitr = 6;
    *info = 0;
    const bool lower = lsame(uplo, 'L');
    if (n == 0) return;
    idx nm1 = 0, nm12 = 0, nm13 = 0, idir = 0, maxitdivn = 0, iterdivn = 0, iter = 0,
            oldll = 0, oldm = 0, m = 0, ll = 0;
    double eps = 0, unfl = 0, tolmul, tol = 0, smax, smin = 0, sminoa, mu, thresh = 0;
    double cs, sn, r, abss, abse, sigmn, sigmx, sinr, cosr, sinl, cosl, shift, sll, oldcs, oldsn,
        h, f, g;
    if (n == 1) goto label160;
    // Every call has ncvt > 0, so the rotations are always accumulated (no DLASQ1).
    nm1 = n - 1;
    nm12 = nm1 + nm1;
    nm13 = nm12 + nm1;
    idir = 0;
    eps = kEpsilon;
    unfl = kSafeMinimum;
    if (lower) {
        for (idx i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            WORK(i) = cs;
            WORK(nm1 + i) = sn;
        }
        if (nru > 0) dlasr('R', 'F', nru, n, &WORK(1), &WORK(n), u, ldu);
        if (ncc > 0) dlasr('L', 'F', n, ncc, &WORK(1), &WORK(n), c_, ldc);
    }
    tolmul = kBdsqrTolmul;
    tol = tolmul * eps;
    smax = 0.0;
    for (idx i = 1; i <= n; ++i) smax = dmax(smax, sg_fabs(D(i)));
    for (idx i = 1; i <= n - 1; ++i) smax = dmax(smax, sg_fabs(E(i)));
    smin = 0.0;
    if (tol >= 0.0) {
        sminoa = sg_fabs(D(1));
        if (sminoa != 0.0) {
            mu = sminoa;
            for (idx i = 2; i <= n; ++i) {
                mu = sg_fabs(D(i)) * (mu / (mu + sg_fabs(E(i - 1))));
                sminoa = dmin(sminoa, mu);
                if (sminoa == 0.0) break;
            }
        }
        sminoa = sminoa / d_sqrt(static_cast<double>(n));
        thresh = dmax(tol * sminoa,
                            static_cast<double>(maxitr) *
                           (static_cast<double>(n) * (static_cast<double>(n) * unfl)));
    } else {
        thresh = dmax(sg_fabs(tol) * smax,
                            static_cast<double>(maxitr) *
                           (static_cast<double>(n) * (static_cast<double>(n) * unfl)));
    }
    maxitdivn = maxitr * n;
    iterdivn = 0;
    iter = -1;
    oldll = -1;
    oldm = -1;
    m = n;
label60:
    if (m <= 1) goto label160;
    if (iter >= n) {
        iter = iter - n;
        ++iterdivn;
        if (iterdivn >= maxitdivn) goto label200;
    }
    if (tol < 0.0 && sg_fabs(D(m)) <= thresh) D(m) = 0.0;
    smax = sg_fabs(D(m));
    {
        bool found = false;
        for (idx lll = 1; lll <= m - 1; ++lll) {
            ll = m - lll;
            abss = sg_fabs(D(ll));
            abse = sg_fabs(E(ll));
            if (tol < 0.0 && abss <= thresh) D(ll) = 0.0;
            if (abse <= thresh) {
                found = true;
                break;
            }
            smax = dmax3(smax, abss, abse);
        }
        if (found) {
            E(ll) = 0.0;
            if (ll == m - 1) {
                m = m - 1;
                goto label60;
            }
        } else {
            ll = 0;
        }
    }
    // label 90
    ll = ll + 1;
    if (ll == m - 1) {
        dlasv2(D(m - 1), E(m - 1), D(m), &sigmn, &sigmx, &sinr, &cosr, &sinl, &cosl);
        D(m - 1) = sigmx;
        E(m - 1) = 0.0;
        D(m) = sigmn;
        if (ncvt > 0) drot_s(ncvt, &VT(m - 1, 1), ldvt, &VT(m, 1), ldvt, cosr, sinr);
        if (nru > 0) drot_s(nru, &U(1, m - 1), 1, &U(1, m), 1, cosl, sinl);
        if (ncc > 0) drot_s(ncc, &C(m - 1, 1), ldc, &C(m, 1), ldc, cosl, sinl);
        m = m - 2;
        goto label60;
    }
    if (ll > oldm || m < oldll) {
        if (sg_fabs(D(ll)) >= sg_fabs(D(m)))
            idir = 1;
        else
            idir = 2;
    }
    if (idir == 1) {
        if (sg_fabs(E(m - 1)) <= sg_fabs(tol) * sg_fabs(D(m)) ||
            (tol < 0.0 && sg_fabs(E(m - 1)) <= thresh)) {
            E(m - 1) = 0.0;
            goto label60;
        }
        if (tol >= 0.0) {
            mu = sg_fabs(D(ll));
            smin = mu;
            for (idx lll = ll; lll <= m - 1; ++lll) {
                if (sg_fabs(E(lll)) <= tol * mu) {
                    E(lll) = 0.0;
                    goto label60;
                }
                mu = sg_fabs(D(lll + 1)) * (mu / (mu + sg_fabs(E(lll))));
                smin = dmin(smin, mu);
            }
        }
    } else {
        if (sg_fabs(E(ll)) <= sg_fabs(tol) * sg_fabs(D(ll)) ||
            (tol < 0.0 && sg_fabs(E(ll)) <= thresh)) {
            E(ll) = 0.0;
            goto label60;
        }
        if (tol >= 0.0) {
            mu = sg_fabs(D(m));
            smin = mu;
            for (idx lll = m - 1; lll >= ll; --lll) {
                if (sg_fabs(E(lll)) <= tol * mu) {
                    E(lll) = 0.0;
                    goto label60;
                }
                mu = sg_fabs(D(lll)) * (mu / (mu + sg_fabs(E(lll))));
                smin = dmin(smin, mu);
            }
        }
    }
    oldll = ll;
    oldm = m;
    if (tol >= 0.0 &&
        static_cast<double>(n) * tol * (smin / smax) <= dmax(eps, hndrth * tol)) {
        shift = 0.0;
    } else {
        if (idir == 1) {
            sll = sg_fabs(D(ll));
            dlas2(D(m - 1), E(m - 1), D(m), &shift, &r);
        } else {
            sll = sg_fabs(D(m));
            dlas2(D(ll), E(ll), D(ll + 1), &shift, &r);
        }
        if (sll > 0.0) {
            const double q = shift / sll;
            if (q * q < eps) shift = 0.0;
        }
    }
    iter = iter + m - ll;
    if (shift == 0.0) {
        if (idir == 1) {
            cs = 1.0;
            oldcs = 1.0;
            oldsn = 0.0;
            for (idx i = ll; i <= m - 1; ++i) {
                dlartg(D(i) * cs, E(i), &cs, &sn, &r);
                if (i > ll) E(i - 1) = oldsn * r;
                dlartg(oldcs * r, D(i + 1) * sn, &oldcs, &oldsn, &D(i));
                WORK(i - ll + 1) = cs;
                WORK(i - ll + 1 + nm1) = sn;
                WORK(i - ll + 1 + nm12) = oldcs;
                WORK(i - ll + 1 + nm13) = oldsn;
            }
            h = D(m) * cs;
            D(m) = h * oldcs;
            E(m - 1) = h * oldsn;
            if (ncvt > 0) dlasr('L', 'F', m - ll + 1, ncvt, &WORK(1), &WORK(n), &VT(ll, 1), ldvt);
            if (nru > 0)
                dlasr('R', 'F', nru, m - ll + 1, &WORK(nm12 + 1), &WORK(nm13 + 1), &U(1, ll),
                      ldu);
            if (ncc > 0)
                dlasr('L', 'F', m - ll + 1, ncc, &WORK(nm12 + 1), &WORK(nm13 + 1), &C(ll, 1),
                      ldc);
            if (sg_fabs(E(m - 1)) <= thresh) E(m - 1) = 0.0;
        } else {
            cs = 1.0;
            oldcs = 1.0;
            oldsn = 0.0;
            for (idx i = m; i >= ll + 1; --i) {
                dlartg(D(i) * cs, E(i - 1), &cs, &sn, &r);
                if (i < m) E(i) = oldsn * r;
                dlartg(oldcs * r, D(i - 1) * sn, &oldcs, &oldsn, &D(i));
                WORK(i - ll) = cs;
                WORK(i - ll + nm1) = -sn;
                WORK(i - ll + nm12) = oldcs;
                WORK(i - ll + nm13) = -oldsn;
            }
            h = D(ll) * cs;
            D(ll) = h * oldcs;
            E(ll) = h * oldsn;
            if (ncvt > 0)
                dlasr('L', 'B', m - ll + 1, ncvt, &WORK(nm12 + 1), &WORK(nm13 + 1), &VT(ll, 1),
                      ldvt);
            if (nru > 0) dlasr('R', 'B', nru, m - ll + 1, &WORK(1), &WORK(n), &U(1, ll), ldu);
            if (ncc > 0) dlasr('L', 'B', m - ll + 1, ncc, &WORK(1), &WORK(n), &C(ll, 1), ldc);
            if (sg_fabs(E(ll)) <= thresh) E(ll) = 0.0;
        }
    } else {
        if (idir == 1) {
            f = (sg_fabs(D(ll)) - shift) * (fsign(1.0, D(ll)) + shift / D(ll));
            g = E(ll);
            for (idx i = ll; i <= m - 1; ++i) {
                dlartg(f, g, &cosr, &sinr, &r);
                if (i > ll) E(i - 1) = r;
                f = cosr * D(i) + sinr * E(i);
                E(i) = cosr * E(i) - sinr * D(i);
                g = sinr * D(i + 1);
                D(i + 1) = cosr * D(i + 1);
                dlartg(f, g, &cosl, &sinl, &r);
                D(i) = r;
                f = cosl * E(i) + sinl * D(i + 1);
                D(i + 1) = cosl * D(i + 1) - sinl * E(i);
                if (i < m - 1) {
                    g = sinl * E(i + 1);
                    E(i + 1) = cosl * E(i + 1);
                }
                WORK(i - ll + 1) = cosr;
                WORK(i - ll + 1 + nm1) = sinr;
                WORK(i - ll + 1 + nm12) = cosl;
                WORK(i - ll + 1 + nm13) = sinl;
            }
            E(m - 1) = f;
            if (ncvt > 0) dlasr('L', 'F', m - ll + 1, ncvt, &WORK(1), &WORK(n), &VT(ll, 1), ldvt);
            if (nru > 0)
                dlasr('R', 'F', nru, m - ll + 1, &WORK(nm12 + 1), &WORK(nm13 + 1), &U(1, ll),
                      ldu);
            if (ncc > 0)
                dlasr('L', 'F', m - ll + 1, ncc, &WORK(nm12 + 1), &WORK(nm13 + 1), &C(ll, 1),
                      ldc);
            if (sg_fabs(E(m - 1)) <= thresh) E(m - 1) = 0.0;
        } else {
            f = (sg_fabs(D(m)) - shift) * (fsign(1.0, D(m)) + shift / D(m));
            g = E(m - 1);
            for (idx i = m; i >= ll + 1; --i) {
                dlartg(f, g, &cosr, &sinr, &r);
                if (i < m) E(i) = r;
                f = cosr * D(i) + sinr * E(i - 1);
                E(i - 1) = cosr * E(i - 1) - sinr * D(i);
                g = sinr * D(i - 1);
                D(i - 1) = cosr * D(i - 1);
                dlartg(f, g, &cosl, &sinl, &r);
                D(i) = r;
                f = cosl * E(i - 1) + sinl * D(i - 1);
                D(i - 1) = cosl * D(i - 1) - sinl * E(i - 1);
                if (i > ll + 1) {
                    g = sinl * E(i - 2);
                    E(i - 2) = cosl * E(i - 2);
                }
                WORK(i - ll) = cosr;
                WORK(i - ll + nm1) = -sinr;
                WORK(i - ll + nm12) = cosl;
                WORK(i - ll + nm13) = -sinl;
            }
            E(ll) = f;
            if (sg_fabs(E(ll)) <= thresh) E(ll) = 0.0;
            if (ncvt > 0)
                dlasr('L', 'B', m - ll + 1, ncvt, &WORK(nm12 + 1), &WORK(nm13 + 1), &VT(ll, 1),
                      ldvt);
            if (nru > 0) dlasr('R', 'B', nru, m - ll + 1, &WORK(1), &WORK(n), &U(1, ll), ldu);
            if (ncc > 0) dlasr('L', 'B', m - ll + 1, ncc, &WORK(1), &WORK(n), &C(ll, 1), ldc);
        }
    }
    goto label60;
label160:
    for (idx i = 1; i <= n; ++i) {
        if (D(i) == 0.0) D(i) = 0.0;
        if (D(i) < 0.0) {
            D(i) = -D(i);
            if (ncvt > 0) dscal_s(ncvt, -1.0, &VT(i, 1), ldvt);
        }
    }
    for (idx i = 1; i <= n - 1; ++i) {
        idx isub = 1;
        smin = D(1);
        for (idx j = 2; j <= n + 1 - i; ++j) {
            if (D(j) <= smin) {
                isub = j;
                smin = D(j);
            }
        }
        if (isub != n + 1 - i) {
            D(isub) = D(n + 1 - i);
            D(n + 1 - i) = smin;
            if (ncvt > 0) dswap_s(ncvt, &VT(isub, 1), ldvt, &VT(n + 1 - i, 1), ldvt);
            if (nru > 0) dswap_s(nru, &U(1, isub), 1, &U(1, n + 1 - i), 1);
            if (ncc > 0) dswap_s(ncc, &C(isub, 1), ldc, &C(n + 1 - i, 1), ldc);
        }
    }
    return;
label200:
    *info = 0;
    for (idx i = 1; i <= n - 1; ++i)
        if (E(i) != 0.0) ++*info;
#undef D
#undef E
#undef WORK
#undef VT
#undef U
#undef C
}


// DLASDQ.
PC1_HD_CALL void dlasdq(char uplo, idx sqre, idx n, idx ncvt, idx nru, idx ncc,
            double* d_, double* e_, double* vt, idx ldvt, double* u, idx ldu, double* c_,
            idx ldc, double* work_, int32_t* info) {
#define D(k) d_[(k)-1]
#define E(k) e_[(k)-1]
#define WORK(k) work_[(k)-1]
#define VT(i, j) PC1_AE(vt, ldvt, i, j)
#define U(i, j) PC1_AE(u, ldu, i, j)
#define C(i, j) PC1_AE(c_, ldc, i, j)
    *info = 0;
    idx iuplo = 0;
    if (lsame(uplo, 'U')) iuplo = 1;
    if (lsame(uplo, 'L')) iuplo = 2;
    if (n == 0) return;
    const bool rotate = (ncvt > 0) || (nru > 0) || (ncc > 0);
    const idx np1 = n + 1;
    idx sqre1 = sqre;
    double cs, sn, r;
    if (iuplo == 1 && sqre1 == 1) {
        for (idx i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            if (rotate) {
                WORK(i) = cs;
                WORK(n + i) = sn;
            }
        }
        dlartg(D(n), E(n), &cs, &sn, &r);
        D(n) = r;
        E(n) = 0.0;
        if (rotate) {
            WORK(n) = cs;
            WORK(n + n) = sn;
        }
        iuplo = 2;
        sqre1 = 0;
        if (ncvt > 0) dlasr('L', 'F', np1, ncvt, &WORK(1), &WORK(np1), vt, ldvt);
    }
    if (iuplo == 2) {
        for (idx i = 1; i <= n - 1; ++i) {
            dlartg(D(i), E(i), &cs, &sn, &r);
            D(i) = r;
            E(i) = sn * D(i + 1);
            D(i + 1) = cs * D(i + 1);
            if (rotate) {
                WORK(i) = cs;
                WORK(n + i) = sn;
            }
        }
        if (sqre1 == 1) {
            dlartg(D(n), E(n), &cs, &sn, &r);
            D(n) = r;
            if (rotate) {
                WORK(n) = cs;
                WORK(n + n) = sn;
            }
        }
        if (nru > 0) {
            if (sqre1 == 0)
                dlasr('R', 'F', nru, n, &WORK(1), &WORK(np1), u, ldu);
            else
                dlasr('R', 'F', nru, np1, &WORK(1), &WORK(np1), u, ldu);
        }
        if (ncc > 0) {
            if (sqre1 == 0)
                dlasr('L', 'F', n, ncc, &WORK(1), &WORK(np1), c_, ldc);
            else
                dlasr('L', 'F', np1, ncc, &WORK(1), &WORK(np1), c_, ldc);
        }
    }
    dbdsqr('U', n, ncvt, nru, ncc, d_, e_, vt, ldvt, u, ldu, c_, ldc, work_, info);
    for (idx i = 1; i <= n; ++i) {
        idx isub = i;
        double smin = D(i);
        for (idx j = i + 1; j <= n; ++j) {
            if (D(j) < smin) {
                isub = j;
                smin = D(j);
            }
        }
        if (isub != i) {
            D(isub) = D(i);
            D(i) = smin;
            if (ncvt > 0) dswap_s(ncvt, &VT(isub, 1), ldvt, &VT(i, 1), ldvt);
            if (nru > 0) dswap_s(nru, &U(1, isub), 1, &U(1, i), 1);
            if (ncc > 0) dswap_s(ncc, &C(isub, 1), ldc, &C(i, 1), ldc);
        }
    }
#undef D
#undef E
#undef WORK
#undef VT
#undef U
#undef C
}


// DLASD3 without the U part: the roots (DLASD4, one thread per root), the updated Z,
// the right singular vectors of the modified problem and their products with VT2. U
// keeps the DLASD4 differences, which the Z and VT steps read.
template <class P>
PC1_HD_CALL void dlasd3(const Team& t, idx nl, idx nr, idx sqre, idx k, double* d_, double* q,
                   idx ldq, double* dsigma_, double* u, idx ldu, double* vt, idx ldvt,
                   double* vt2, idx ldvt2, const int32_t* idxc_, const int32_t* ctot_,
                   double* z_, int32_t* info) {
#define D(k_) d_[(k_)-1]
#define Z(k_) z_[(k_)-1]
#define DSIGMA(k_) dsigma_[(k_)-1]
#define IDXC(k_) idxc_[(k_)-1]
#define CTOT(k_) ctot_[(k_)-1]
#define Q(i, j) PC1_AE(q, ldq, i, j)
#define U(i, j) PC1_AE(u, ldu, i, j)
#define VT(i, j) PC1_AE(vt, ldvt, i, j)
#define VT2(i, j) PC1_AE(vt2, ldvt2, i, j)
    if (t.leader()) *info = 0;
    const idx n = nl + nr + 1;
    const idx m = n + sqre;
    const idx nlp1 = nl + 1, nlp2 = nl + 2;
    if (k == 1) {
        if (t.leader()) {
            D(1) = sg_fabs(Z(1));
            dcopy_s(m, &VT2(1, 1), ldvt2, &VT(1, 1), ldvt);
        }
        t.sync();
        return;
    }
    dcopy(t, k, z_, 1, q, 1);
    double rho = dnrm2<P>(t, k, z_, 1);
    if (t.leader()) {
        dlascl_g(rho, 1.0, k, 1, z_, k);
        *t.flag &= ~int32_t{0x40000000};
    }
    t.sync();
    rho = rho * rho;
    PC1_FOR(t, jj, k) {
        const idx j = jj + 1;
        int32_t status = 0;
        dlasd4(k, j, dsigma_, z_, &U(1, j), rho, &D(j), &VT(1, j), &status);
        if (status != 0) {
#if defined(__CUDA_ARCH__)
            atomicOr(t.flag, int32_t{0x40000000});
#else
            *t.flag |= int32_t{0x40000000};
#endif
        }
    }
    t.sync();
    if (*t.flag & int32_t{0x40000000}) {
        t.sync();
        if (t.leader()) {
            *t.flag &= ~int32_t{0x40000000};
            *info = 1;
        }
        t.sync();
        return;
    }
    PC1_FOR(t, ii, k) {
        const idx i = ii + 1;
        double zi = U(i, k) * VT(i, k);
        for (idx j = 1; j <= i - 1; ++j)
            zi = zi * (U(i, j) * VT(i, j) / (DSIGMA(i) - DSIGMA(j)) / (DSIGMA(i) + DSIGMA(j)));
        for (idx j = i; j <= k - 1; ++j)
            zi = zi * (U(i, j) * VT(i, j) / (DSIGMA(i) - DSIGMA(j + 1)) / (DSIGMA(i) + DSIGMA(j + 1)));
        Z(i) = fsign(d_sqrt(sg_fabs(zi)), Q(i, 1));
    }
    t.sync();
    PC1_FOR(t, ii, k) {
        const idx i = ii + 1;
        VT(1, i) = Z(1) / U(1, i) / VT(1, i);
        for (idx j = 2; j <= k; ++j) VT(j, i) = Z(j) / U(j, i) / VT(j, i);
    }
    t.sync();
    PC1_FOR(t, ii, k) {
        const idx i = ii + 1;
        const double temp = dnrm2_s<P>(k, &VT(1, i), 1);
        Q(i, 1) = VT(1, i) / temp;
        for (idx j = 2; j <= k; ++j) {
            const idx jc = IDXC(j);
            Q(i, j) = VT(jc, i) / temp;
        }
    }
    t.sync();
    if (k == 2) {
        dgemm(t, 'N', 'N', k, m, k, 1.0, q, ldq, vt2, ldvt2, 0.0, vt, ldvt);
        return;
    }
    idx ktemp = 1 + CTOT(1);
    dgemm(t, 'N', 'N', k, nlp1, ktemp, 1.0, &Q(1, 1), ldq, &VT2(1, 1), ldvt2, 0.0, &VT(1, 1),
          ldvt);
    ktemp = 2 + CTOT(1) + CTOT(2);
    if (ktemp <= ldvt2)
        dgemm(t, 'N', 'N', k, nlp1, CTOT(3), 1.0, &Q(1, ktemp), ldq, &VT2(ktemp, 1), ldvt2, 1.0,
              &VT(1, 1), ldvt);
    ktemp = CTOT(1) + 1;
    const idx nrp1 = nr + sqre;
    if (ktemp > 1) {
        PC1_FOR(t, ii, k) Q(ii + 1, ktemp) = Q(ii + 1, 1);
        PC1_FOR(t, ii, m - nlp2 + 1) VT2(ktemp, nlp2 + ii) = VT2(1, nlp2 + ii);
        t.sync();
    }
    const idx ctemp = 1 + CTOT(2) + CTOT(3);
    dgemm(t, 'N', 'N', k, nrp1, ctemp, 1.0, &Q(1, ktemp), ldq, &VT2(ktemp, nlp2), ldvt2, 0.0,
          &VT(1, nlp2), ldvt);
#undef D
#undef Z
#undef DSIGMA
#undef IDXC
#undef CTOT
#undef Q
#undef U
#undef VT
#undef VT2
}

// DLASD1 (merge of two subproblems), U part skipped.
template <class P>
PC1_HD_CALL void dlasd1(const Team& t, idx nl, idx nr, idx sqre, double* d, double alpha, double beta,
                   double* u, idx ldu, double* vt, idx ldvt, int32_t* idxq, int32_t* iwork,
                   double* work, int32_t* info) {
    const idx n = nl + nr + 1;
    const idx m = n + sqre;
    const idx ldu2 = n, ldvt2 = m;
    const idx iz = 1, isigma = iz + m, iu2 = isigma + n, ivt2 = iu2 + ldu2 * n,
              iq = ivt2 + ldvt2 * m;
    const idx idx1 = 1, idxc = idx1 + n, coltyp = idxc + n, idxp = coltyp + n;
    double orgnrm = dmax(sg_fabs(alpha), sg_fabs(beta));
    if (t.leader()) d[nl] = 0.0;
    t.sync();
    for (idx i = 1; i <= n; ++i)
        if (sg_fabs(d[i - 1]) > orgnrm) orgnrm = sg_fabs(d[i - 1]);
    t.sync();
    idx k = 0;
    if (t.leader()) {
        dlascl_g(orgnrm, 1.0, n, 1, d, n);
        *info = 0;
        alpha = alpha / orgnrm;
        beta = beta / orgnrm;
        dlasd2(nl, nr, sqre, &k, d, &work[iz - 1], alpha, beta, vt, ldvt, &work[isigma - 1],
               &work[iu2 - 1], ldu2, &work[ivt2 - 1], ldvt2, &iwork[idxp - 1], &iwork[idx1 - 1],
               &iwork[idxc - 1], idxq, &iwork[coltyp - 1], info);
    }
    k = share_index(t, k);
    const idx ldq = k;
    dlasd3<P>(t, nl, nr, sqre, k, d, &work[iq - 1], ldq, &work[isigma - 1], u, ldu, vt, ldvt,
              &work[ivt2 - 1], ldvt2, &iwork[idxc - 1], &iwork[coltyp - 1], &work[iz - 1], info);
    if (*info != 0) return;
    if (t.leader()) {
        dlascl_g(1.0, orgnrm, n, 1, d, n);
        dlamrg(k, n - k, d, 1, -1, idxq);
    }
    t.sync();
}

// DLASD0 (divide and conquer of an upper bidiagonal matrix), U part skipped. The
// leaves (DLASDQ) run in the leader in the order of the reference.
template <class P>
PC1_HD_CALL void dlasd0(const Team& t, idx n, idx sqre, double* d, double* e, double* u, idx ldu,
                   double* vt, idx ldvt, idx smlsiz, int32_t* iwork, double* work,
                   int32_t* info) {
#define PC1_U(i, j) PC1_AE(u, ldu, i, j)
#define PC1_VT(i, j) PC1_AE(vt, ldvt, i, j)
#define PC1_IW(k) iwork[(k)-1]
    if (t.leader()) *info = 0;
    t.sync();
    const idx m = n + sqre;
    if (n <= smlsiz) {
        if (t.leader()) dlasdq('U', sqre, n, m, 0, 0, d, e, vt, ldvt, u, ldu, u, ldu, work, info);
        t.sync();
        return;
    }
    const idx inode = 1, ndiml = inode + n, ndimr = ndiml + n, idxq = ndimr + n, iwk = idxq + n;
    idx nlvl = 0, nd = 0;
    if (t.leader()) {
        dlasdt(n, &nlvl, &nd, &PC1_IW(inode), &PC1_IW(ndiml), &PC1_IW(ndimr), smlsiz);
        const idx ndb1 = (nd + 1) / 2;
        const idx ncc = 0;
        for (idx i = ndb1; i <= nd; ++i) {
            const idx i1 = i - 1;
            const idx ic = PC1_IW(inode + i1);
            const idx nl = PC1_IW(ndiml + i1);
            const idx nlp1 = nl + 1;
            const idx nr = PC1_IW(ndimr + i1);
            const idx nlf = ic - nl;
            const idx nrf = ic + 1;
            idx sqrei = 1;
            dlasdq('U', sqrei, nl, nlp1, 0, ncc, &d[nlf - 1], &e[nlf - 1], &PC1_VT(nlf, nlf), ldvt,
                   &PC1_U(nlf, nlf), ldu, &PC1_U(nlf, nlf), ldu, work, info);
            if (*info != 0) break;
            idx itemp = idxq + nlf - 2;
            for (idx j = 1; j <= nl; ++j) PC1_IW(itemp + j) = static_cast<int32_t>(j);
            if (i == nd)
                sqrei = sqre;
            else
                sqrei = 1;
            const idx nrp1 = nr + sqrei;
            dlasdq('U', sqrei, nr, nrp1, 0, ncc, &d[nrf - 1], &e[nrf - 1], &PC1_VT(nrf, nrf), ldvt,
                   &PC1_U(nrf, nrf), ldu, &PC1_U(nrf, nrf), ldu, work, info);
            if (*info != 0) break;
            itemp = idxq + ic;
            for (idx j = 1; j <= nr; ++j) PC1_IW(itemp + j - 1) = static_cast<int32_t>(j);
        }
    }
    nlvl = share_index(t, nlvl);
    if (*info != 0) return;
    for (idx lvl = nlvl; lvl >= 1; --lvl) {
        idx lf, ll;
        if (lvl == 1) {
            lf = 1;
            ll = 1;
        } else {
            lf = idx{1} << (lvl - 1);
            ll = 2 * lf - 1;
        }
        for (idx i = lf; i <= ll; ++i) {
            const idx im1 = i - 1;
            const idx ic = PC1_IW(inode + im1);
            const idx nl = PC1_IW(ndiml + im1);
            const idx nr = PC1_IW(ndimr + im1);
            const idx nlf = ic - nl;
            idx sqrei;
            if (sqre == 0 && i == ll)
                sqrei = sqre;
            else
                sqrei = 1;
            const idx idxqc = idxq + nlf - 1;
            const double alpha = d[ic - 1];
            const double beta = e[ic - 1];
            t.sync();
            dlasd1<P>(t, nl, nr, sqrei, &d[nlf - 1], alpha, beta, &PC1_U(nlf, nlf), ldu,
                      &PC1_VT(nlf, nlf), ldvt, &PC1_IW(idxqc), &PC1_IW(iwk), work, info);
            if (*info != 0) return;
        }
    }
#undef PC1_U
#undef PC1_VT
#undef PC1_IW
}

// DBDSDC with COMPQ = 'I', U part skipped: singular values in d (descending) and the
// right singular vectors in vt. u (n x n, leading dimension ldu) is workspace.
template <class P>
PC1_HD_CALL void dbdsdc(const Team& t, char uplo, idx n, double* d_, double* e_, double* u, idx ldu,
                   double* vt, idx ldvt, double* work_, int32_t* iwork, int32_t* info) {
#define D(k) d_[(k)-1]
#define E(k) e_[(k)-1]
#define WORK(k) work_[(k)-1]
#define VT(i, j) PC1_AE(vt, ldvt, i, j)
    if (t.leader()) *info = 0;
    t.sync();
    const idx iuplo = lsame(uplo, 'U') ? 1 : (lsame(uplo, 'L') ? 2 : 0);
    if (n == 0) return;
    const idx smlsiz = kSmlsiz;
    if (n == 1) {
        if (t.leader()) {
            VT(1, 1) = 1.0;
            D(1) = sg_fabs(D(1));
        }
        t.sync();
        return;
    }
    const idx nm1 = n - 1;
    idx wstart = 1;
    if (iuplo == 2) {
        wstart = 2 * n - 1;
        if (t.leader()) {
            for (idx i = 1; i <= n - 1; ++i) {
                double cs, sn, r;
                dlartg(D(i), E(i), &cs, &sn, &r);
                D(i) = r;
                E(i) = sn * D(i + 1);
                D(i + 1) = cs * D(i + 1);
                WORK(i) = cs;
                WORK(nm1 + i) = -sn;
            }
        }
        t.sync();
    }
    if (n <= smlsiz) {
        dlaset(t, 'A', n, n, 0.0, 1.0, vt, ldvt);
        if (t.leader())
            dlasdq('U', 0, n, n, 0, 0, d_, e_, vt, ldvt, u, ldu, u, ldu, &WORK(wstart), info);
        t.sync();
    } else {
        dlaset(t, 'A', n, n, 0.0, 1.0, vt, ldvt);
        const double orgnrm = dlanst_m(n, d_, e_);
        if (orgnrm == 0.0) return;
        const double eps = 0.9 * kEpsilon;
        if (t.leader()) {
            dlascl_g(orgnrm, 1.0, n, 1, d_, n);
            dlascl_g(orgnrm, 1.0, nm1, 1, e_, nm1);
            for (idx i = 1; i <= n; ++i)
                if (sg_fabs(D(i)) < eps) D(i) = fsign(eps, D(i));
        }
        t.sync();
        idx start = 1;
        const idx sqre = 0;
        for (idx i = 1; i <= nm1; ++i) {
            if ((sg_fabs(E(i)) < eps) || (i == nm1)) {
                idx nsize;
                if (i < nm1) {
                    nsize = i - start + 1;
                } else if (sg_fabs(E(i)) >= eps) {
                    nsize = n - start + 1;
                } else {
                    nsize = i - start + 1;
                    t.sync();
                    if (t.leader()) {
                        VT(n, n) = 1.0;
                        D(n) = sg_fabs(D(n));
                    }
                    t.sync();
                }
                dlasd0<P>(t, nsize, sqre, &D(start), &E(start), &PC1_AE(u, ldu, start, start), ldu,
                          &VT(start, start), ldvt, smlsiz, iwork, &WORK(wstart), info);
                if (*info != 0) return;
                start = i + 1;
            }
        }
        if (t.leader()) dlascl_g(1.0, orgnrm, n, 1, d_, n);
        t.sync();
    }
    if (t.leader()) {
        for (idx ii = 2; ii <= n; ++ii) {
            const idx i = ii - 1;
            idx kk = i;
            double p = D(i);
            for (idx j = ii; j <= n; ++j) {
                if (D(j) > p) {
                    kk = j;
                    p = D(j);
                }
            }
            if (kk != i) {
                D(kk) = D(i);
                D(i) = p;
                dswap_s(n, &VT(i, 1), ldvt, &VT(kk, 1), ldvt);
            }
        }
    }
    t.sync();
#undef D
#undef E
#undef WORK
#undef VT
}

// ===================================================================== DGESDD
// Paths of DGESDD with JOBZ = 'S' (numbering of the reference routine).
enum Path : int32_t {
    kPathTall = 3,         // rows >= int(11/6 columns): DGEQR2 first
    kPathTallShort = 5,    // columns <= rows < int(11/6 columns)
    kPathWide = 31,        // columns >= int(11/6 rows): DGELQ2 and DORGL2 first
    kPathWideShort = 51,   // rows < columns < int(11/6 rows)
};

// Shape-only quantities of one call (integers; the same on both devices).
struct Plan {
    idx rows, cols, minmn;
    int32_t path;
    idx lwork;        // LWORK of the call (the result of the workspace query)
    idx lwork_tail;   // LWORK - NWORK + 1, passed to DGEBRD and DORMBR
    idx bm, bn;       // matrix that enters DGEBRD (leading dimension bm)
    idx vt_cols;      // columns of VT of the bidiagonal phase (rows: minmn)
};

PC1_HD idx gesdd_mnthr(idx minmn) {
    return static_cast<idx>(static_cast<double>(minmn) * 11.0 / 6.0);
}

// The workspace query of DGESDD for JOBZ = 'S' (MAXWRK from the queries of DGEBRD,
// DGEQRF, DGELQF, DORGQR, DORGLQ and DORMBR).
PC1_HD idx gesdd_lwork(idx m, idx n) {
    const idx minmn = imin(m, n);
    const idx mnthr = gesdd_mnthr(minmn);
    idx minwrk = 1, maxwrk = 1;
    if (m >= n && minmn > 0) {
        const idx bdspac = 3 * n * n + 4 * n;
        const idx lwork_dgebrd_mn = (m + n) * kNb;
        const idx lwork_dgebrd_nn = (n + n) * kNb;
        const idx lwork_dgeqrf_mn = n * kNb;
        const idx lwork_dorgqr_mn = imax(1, n) * kNb;
        const idx lwork_dormbr_prt_nn = imax(1, n) * kNb;
        const idx lwork_dormbr_qln_nn = imax(1, n) * kNb;
        const idx lwork_dormbr_qln_mn = imax(1, n) * kNb;
        if (m >= mnthr) {
            idx wrkbl = n + lwork_dgeqrf_mn;
            wrkbl = imax(wrkbl, n + lwork_dorgqr_mn);
            wrkbl = imax(wrkbl, 3 * n + lwork_dgebrd_nn);
            wrkbl = imax(wrkbl, 3 * n + lwork_dormbr_qln_nn);
            wrkbl = imax(wrkbl, 3 * n + lwork_dormbr_prt_nn);
            wrkbl = imax(wrkbl, 3 * n + bdspac);
            maxwrk = wrkbl + n * n;
            minwrk = bdspac + n * n + 3 * n;
        } else {
            idx wrkbl = 3 * n + lwork_dgebrd_mn;
            wrkbl = imax(wrkbl, 3 * n + lwork_dormbr_qln_mn);
            wrkbl = imax(wrkbl, 3 * n + lwork_dormbr_prt_nn);
            maxwrk = imax(wrkbl, 3 * n + bdspac);
            minwrk = 3 * n + imax(m, bdspac);
        }
    } else if (minmn > 0) {
        const idx bdspac = 3 * m * m + 4 * m;
        const idx lwork_dgebrd_mn = (m + n) * kNb;
        const idx lwork_dgebrd_mm = (m + m) * kNb;
        const idx lwork_dgelqf_mn = m * kNb;
        const idx lwork_dorglq_mn = imax(1, m) * kNb;
        const idx lwork_dormbr_prt_mm = imax(1, m) * kNb;
        const idx lwork_dormbr_prt_mn = imax(1, m) * kNb;
        const idx lwork_dormbr_qln_mm = imax(1, m) * kNb;
        if (n >= mnthr) {
            idx wrkbl = m + lwork_dgelqf_mn;
            wrkbl = imax(wrkbl, m + lwork_dorglq_mn);
            wrkbl = imax(wrkbl, 3 * m + lwork_dgebrd_mm);
            wrkbl = imax(wrkbl, 3 * m + lwork_dormbr_qln_mm);
            wrkbl = imax(wrkbl, 3 * m + lwork_dormbr_prt_mm);
            wrkbl = imax(wrkbl, 3 * m + bdspac);
            maxwrk = wrkbl + m * m;
            minwrk = bdspac + m * m + 3 * m;
        } else {
            idx wrkbl = 3 * m + lwork_dgebrd_mn;
            wrkbl = imax(wrkbl, 3 * m + lwork_dormbr_qln_mm);
            wrkbl = imax(wrkbl, 3 * m + lwork_dormbr_prt_mn);
            maxwrk = imax(wrkbl, 3 * m + bdspac);
            minwrk = 3 * m + imax(n, bdspac);
        }
    }
    return imax(maxwrk, minwrk);
}

PC1_HD Plan make_plan(idx m, idx n) {
    Plan p;
    p.rows = m;
    p.cols = n;
    p.minmn = imin(m, n);
    p.lwork = gesdd_lwork(m, n);
    const idx mnthr = gesdd_mnthr(p.minmn);
    if (m >= n) {
        if (m >= mnthr) {
            p.path = kPathTall;
            p.lwork_tail = p.lwork - (1 + n * n + 3 * n) + 1;
            p.bm = n;
            p.bn = n;
        } else {
            p.path = kPathTallShort;
            p.lwork_tail = p.lwork - (1 + 3 * n) + 1;
            p.bm = m;
            p.bn = n;
        }
        p.vt_cols = n;
    } else {
        if (n >= mnthr) {
            p.path = kPathWide;
            p.lwork_tail = p.lwork - (1 + m * m + 3 * m) + 1;
            p.bm = m;
            p.bn = m;
            p.vt_cols = m;
        } else {
            p.path = kPathWideShort;
            p.lwork_tail = p.lwork - (1 + 3 * m) + 1;
            p.bm = m;
            p.bn = n;
            p.vt_cols = n;
        }
    }
    return p;
}

// Workspace of the bidiagonal phase (column-major arrays).
struct SmallWork {
    double* b;        // bm x bn, leading dimension bm: the matrix entering DGEBRD
    double* d;        // minmn: singular values on exit
    double* e;        // minmn
    double* tauq;     // minmn
    double* taup;     // minmn
    double* gework;   // max(bm, bn)
    double* u;        // minmn x minmn (DLASD4 differences)
    double* vt;       // minmn x vt_cols, leading dimension minmn
    double* bdwork;   // 3 minmn^2 + 4 minmn
    int32_t* iwork;   // 8 minmn
    double* ormwork;  // minmn * kNb + kLdt * kNb
    double* src;      // minmn * kNb
};

// Doubles and int32 values of a SmallWork (each array padded to 8 doubles).
PC1_HD idx padded8(idx n) { return (n + 7) & ~idx{7}; }
PC1_HD idx small_work_doubles(const Plan& p) {
    const idx k = p.minmn;
    return padded8(p.bm * p.bn) + 4 * padded8(k) + padded8(imax(p.bm, p.bn)) + padded8(k * k) +
           padded8(k * p.vt_cols) + padded8(3 * k * k + 4 * k) + padded8(k * kNb + kLdt * kNb) +
           padded8(k * kNb) + padded8(8 * k) / 2 + 8;
}
PC1_HD SmallWork bind_small_work(double* base, const Plan& p) {
    const idx k = p.minmn;
    SmallWork w;
    double* q = base;
    w.b = q;
    q += padded8(p.bm * p.bn);
    w.d = q;
    q += padded8(k);
    w.e = q;
    q += padded8(k);
    w.tauq = q;
    q += padded8(k);
    w.taup = q;
    q += padded8(k);
    w.gework = q;
    q += padded8(imax(p.bm, p.bn));
    w.u = q;
    q += padded8(k * k);
    w.vt = q;
    q += padded8(k * p.vt_cols);
    w.bdwork = q;
    q += padded8(3 * k * k + 4 * k);
    w.ormwork = q;
    q += padded8(k * kNb + kLdt * kNb);
    w.src = q;
    q += padded8(k * kNb);
    w.iwork = reinterpret_cast<int32_t*>(q);
    return w;
}

// Constants of the scaling of DGESDD.
constexpr double kGesddSmall = 0x1p-459;   // sqrt(DLAMCH('S')) / DLAMCH('P')
constexpr double kGesddBig = 0x1p459;      // 1 / kGesddSmall
// Scaling decision of DGESDD from ANRM = DLANGE('M'): 0 none, 1 up to kGesddSmall,
// 2 down to kGesddBig.
PC1_HD int32_t gesdd_scaling(double anrm) {
    if (anrm > 0.0 && anrm < kGesddSmall) return 1;
    if (anrm > kGesddBig) return 2;
    return 0;
}

// The bidiagonal phase of every path: DGEBD2 of w.b, DBDSDC, DORMBR('P'); then the
// back scaling of the singular values. info receives the INFO of DBDSDC.
template <class P>
PC1_HD void bidiagonal_phase(const Team& t, const Plan& p, const SmallWork& w, double anrm,
                             int32_t scaling, int32_t* info) {
    const idx k = p.minmn;
    dgebd2<P>(t, p.bm, p.bn, w.b, p.bm, w.d, w.e, w.tauq, w.taup, w.gework);
    if (p.path == kPathWideShort) {
        dlaset(t, 'F', k, p.vt_cols, 0.0, 0.0, w.vt, k);
        dbdsdc<P>(t, 'L', k, w.d, w.e, w.u, k, w.vt, k, w.bdwork, w.iwork, info);
        dormbr_prt(t, k, p.vt_cols, k, w.b, p.bm, w.taup, w.vt, k, w.ormwork, p.lwork_tail,
                   w.src);
    } else {
        dbdsdc<P>(t, 'U', k, w.d, w.e, w.u, k, w.vt, k, w.bdwork, w.iwork, info);
        dormbr_prt(t, k, k, k, w.b, p.bm, w.taup, w.vt, k, w.ormwork, p.lwork_tail, w.src);
    }
    if (scaling != 0) {
        if (t.leader()) {
            if (anrm > kGesddBig) dlascl_g(kGesddBig, anrm, k, 1, w.d, k);
            if (anrm < kGesddSmall) dlascl_g(kGesddSmall, anrm, k, 1, w.d, k);
        }
        t.sync();
    }
}

// Standard deviation of the first component: s[0] / sqrt(max(1, rows - 1)).
PC1_HD double first_standard_deviation(double s0, idx rows) {
    return d_div(s0, d_sqrt(static_cast<double>(imax(1, rows - 1))));
}

// Element (i, j) of the product VT = VT_L Q of the wide path (DGEMM('N', 'N', m, n, m, 1,
// VT_L, m, Q, m, 0, VT, m)).
PC1_HD double wide_vt_element(idx m, idx n, const double* vtl, const double* q, idx i, idx j) {
    const Gemm g = make_gemm('N', 'N', m, n, m, 1.0, vtl, m, q, m, 0.0);
    return gemm_element(g, i, j, 0.0);
}

// ======================================================= host evaluation
// Result of one evaluation. vt (minmn x columns, column-major) is filled only when the
// full right singular vectors are requested; loading is its first row.
struct Pc1Values {
    std::vector<double> singular_values;
    std::vector<double> vt;
    std::vector<double> loading;
    double standard_deviation = 0.0;
    int32_t info = 0;
    int32_t status = 0;
};

// The whole computation in one thread on the host: x is rows x columns, row-major.
template <class P>
inline Pc1Values evaluate_on_host(idx rows, idx cols, const double* x, bool full) {
    Pc1Values out;
    for (idx e = 0; e < rows * cols; ++e)
        if (!sg_isfinite(x[e])) {
            out.status = kStatusNonfiniteInput;
            return out;
        }
    const Plan p = make_plan(rows, cols);
    if (p.minmn > kMaxMinDimension) {
        out.status = kStatusOutsideDomain;
        return out;
    }
    std::vector<double> a(static_cast<size_t>(rows * cols));
    for (idx c = 0; c < cols; ++c) {
        const double mean = P::column_mean(rows, x + c, cols);
        for (idx r = 0; r < rows; ++r) a[c * rows + r] = d_sub(x[r * cols + c], mean);
    }
    const double anrm = dlange_m(rows, cols, a.data(), rows);
    if (sg_isnan(anrm)) {
        out.info = -4;
        return out;
    }
    if (!sg_isfinite(anrm)) {
        out.status = kStatusCenteredOverflow;
        out.info = -4;
        return out;
    }
    const int32_t scaling = gesdd_scaling(anrm);
    if (scaling == 1) dlascl_g(anrm, kGesddSmall, rows, cols, a.data(), rows);
    if (scaling == 2) dlascl_g(anrm, kGesddBig, rows, cols, a.data(), rows);

    alignas(64) unsigned char scratch[kTeamScratchBytes];
    int32_t flag = 0;
    const Team t{0, 1, scratch, &flag};
    std::vector<double> small(static_cast<size_t>(small_work_doubles(p)), 0.0);
    const SmallWork w = bind_small_work(small.data(), p);
    const idx k = p.minmn;
    std::vector<double> tau(static_cast<size_t>(k)), work(static_cast<size_t>(imax(rows, cols)));
    if (p.path == kPathTall) {
        dgeqr2<P>(t, rows, cols, a.data(), rows, tau.data(), work.data());
        for (idx j = 1; j <= cols; ++j)
            for (idx i = 1; i <= cols; ++i)
                PC1_AE(w.b, cols, i, j) = (i <= j) ? PC1_AE(a.data(), rows, i, j) : 0.0;
    } else if (p.path == kPathWide) {
        dgelq2<P>(t, rows, cols, a.data(), rows, tau.data(), work.data());
        for (idx j = 1; j <= rows; ++j)
            for (idx i = 1; i <= rows; ++i)
                PC1_AE(w.b, rows, i, j) = (i >= j) ? PC1_AE(a.data(), rows, i, j) : 0.0;
        dorgl2(t, rows, cols, rows, a.data(), rows, tau.data(), work.data());
    } else {
        std::memcpy(w.b, a.data(), sizeof(double) * static_cast<size_t>(rows * cols));
    }
    int32_t info = 0;
    bidiagonal_phase<P>(t, p, w, anrm, scaling, &info);
    out.info = info;
    out.status = flag & (kStatusNonfiniteInput | kStatusOutsideDomain);
    out.singular_values.assign(w.d, w.d + k);
    out.loading.resize(static_cast<size_t>(cols));
    if (full) out.vt.resize(static_cast<size_t>(k * cols));
    for (idx j = 0; j < cols; ++j) {
        if (p.path == kPathWide) {
            const idx last = full ? k : 1;
            for (idx i = 0; i < last; ++i) {
                const double v = wide_vt_element(rows, cols, w.vt, a.data(), i, j);
                if (i == 0) out.loading[j] = v;
                if (full) out.vt[j * k + i] = v;
            }
        } else {
            out.loading[j] = w.vt[j * k];
            if (full)
                for (idx i = 0; i < k; ++i) out.vt[j * k + i] = w.vt[j * k + i];
        }
    }
    out.standard_deviation = first_standard_deviation(w.d[0], rows);
    return out;
}

}  // namespace tnx_pt::slingshot_pc1
