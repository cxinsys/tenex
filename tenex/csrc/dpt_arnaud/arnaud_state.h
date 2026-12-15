/* Shared host/device state machine of the SciPy 1.18.1 Arnaud symmetric
 * eigensolver (dsaupd/dsaup2/dsaitr/dsapps/dseigt/dsgets/dsconv/dseupd,
 * mode 1, bmat 'I', which 'LM', exact shifts, rvec with howmny 'A').
 *
 * Reference: SciPy 1.18.1 scipy/sparse/linalg/_eigen/arpack/arnaud/src/
 * arnaud_s_double.c (BSD-3; ARNAUD and ARPACK notices in dense/NOTICE.txt and
 * THIRD_PARTY_NOTICES). The control flow below follows that file statement by
 * statement; every step that touches an n-length vector is delegated to a
 * backend (CPU loops or CUDA kernels). All other scalar and ncv-sized work
 * lives in ArnaudState and runs in the functions below, on the host for the
 * CPU path and in single-thread kernels for the CUDA path, so the CUDA path
 * keeps every floating-point intermediate in device memory.
 *
 * Small dense primitives (dstqrb, dlartgp rotations, dsortr, dsteqr) are the
 * verified routines in dense/ (raw-bit equal on 11 data sets).
 *
 * Compile with floating-point contraction disabled (-ffp-contract=off,
 * nvcc --fmad=false).
 */
#pragma once
// random_state.h undefines DPT_HD at its end, so it must precede the others.
#include "dense/random_state.h"
#include "dense/projected.h"
#include "dense/restart.h"
#include "dense/shifts.h"
#include "dense/full_projected.h"
#include "f80.h"
#include "openblas_order.h"
#include <cstdint>

#if defined(__CUDACC__)
#define AR_HD __host__ __device__
#else
#define AR_HD
#endif

namespace tnx_dpt {

// Largest Krylov dimension (ncv) whose ncv-sized arrays the CUDA kernels stage in shared
// memory. A larger ncv reads them in place, with the same operations. The arrays of a state
// live in storage that the backend sizes for its ncv (ar_storage_bytes, ar_bind_storage).
constexpr int kMaxNcv = 128;

// pow(DBL_EPSILON, 2.0 / 3.0) as the x86-64 C library of the reference system
// (version 2.39) returns it (the value Arnaud computes at run time). As a
// constant it does not depend on the host libm.
constexpr double kEps23 = 0x1.428a2f98d7292p-35;

enum ArnaudAction : std::int32_t {
    kActNone = 0,
    kActColumnDone = 1,
    kActRefine = 2,
    kActZeroResidual = 3,
    kActNextColumn = 4,
    kActAitrDone = 5,
    kActRestart = 6,
    kActExit = 7,
    kActError = 8,
};

enum ArnaudStatus : std::int32_t {
    kStatusOk = 0,
    kStatusInvalidArgument = -1,
    kStatusNonFinite = -3,
    kStatusDstqrbFailed = -8,           // dseigt info != 0 (Arnaud info -8)
    kStatusZeroStart = -9,              // initial residual norm zero (Arnaud info -9)
    kStatusDsteqrFailed = -10,          // dseupd dsteqr ierr != 0 (Arnaud info -8 in dseupd)
    kStatusSelectMismatch = -17,        // dseupd numcnv != nconv
    kStatusInvariantSubspace = -20,     // dgetv0 random restart needed: unsupported, fail closed
    kStatusNegativeSubdiagonal = -21,   // dead branch in dsaitr, fail closed if reached
    kStatusNotConverged = -30,          // info 1 (maxiter) or 3 (no shifts) or nconv < nev
    kStatusRotation = -31,              // dsapps rotations rejected non-finite input
    kStatusHostPinned = -101,           // the page-locked control block of the device run: host memory (dpt_arnaud.h)
};

struct QOp;
struct ZOp;

struct ArnaudState {
    // Configuration.
    std::int64_t n;
    std::int32_t nev, ncv;
    std::int64_t maxiter;
    double tol;
    // dsaup2.
    std::int32_t kev, np, nev0, np0, kplusp, nconv, info;
    std::int64_t iter;
    double rnorm;
    // dsaitr.
    std::int32_t j, k_end, aitr_iter, aitr_restart;
    double wnorm, rnorm1;
    // Inputs of the n-length column scaling (dscal or dlascl factors).
    std::int32_t scale_mode, scale_count;
    double scale_value;
    double scale_factors[8];
    // dgemv 'T' coefficients (ncv values). Every ncv-sized array of the state lives in the
    // storage of the backend (ar_bind_storage).
    double *coef;
    // Decision and error.
    std::int32_t action, status;
    // Arnaud workl (ncv * (ncv + 8) values), dsaupd layout: ih=0, ritz=2ncv, bounds=3ncv,
    // iq=4ncv, iw=4ncv+ncv^2; dseupd reuses it with ihd=4ncv, ihb=5ncv, iq=6ncv.
    double *workl;
    // Working pointer of workl for the heavy ncv-sized steps (bookkeeping,
    // extraction): normally &workl[0]; the CUDA backend points it to a
    // shared-memory copy for the duration of one single-thread step.
    double *wl;
    // dseupd (ncv values each).
    double *d;
    std::int32_t *select;
    std::int32_t reord;
    // One Householder reflector of dorm2r('R','N') on V (ncv values each).
    std::int32_t refl_index, refl_lastv;
    std::int64_t refl_lastc;
    double *refl_v;
    double *refl_factor;
    // Rotation lists of one dsapps step (2 ncv) and of one extraction (ncv) when a single
    // thread runs these steps.
    QOp *qops;
    ZOp *zops;
    // Diagnostics (integers only).
    std::int64_t operator_calls, refinements, columns;
    // Device clock64 marks of the heavy steps (diagnostics only; written only
    // when compiled with TNX_DPT_PROFILE).
    long long prof[8];
};

#if defined(TNX_DPT_PROFILE) && defined(__CUDA_ARCH__)
#define AR_PROF(S, k) ((S).prof[k] = clock64())
#else
#define AR_PROF(S, k) ((void)0)
#endif

AR_HD inline void ar_fail(ArnaudState &S, std::int32_t status) {
    if (S.status == kStatusOk) S.status = status;
    S.action = kActError;
}

// dsaupd argument checks and initialization for mode 1, bmat 'I', which 'LM',
// ishift 1, user initial vector (info = 1 on entry).
AR_HD inline void ar_init(ArnaudState &S, std::int64_t n, std::int32_t nev, std::int32_t ncv,
                          std::int64_t maxiter, double tol) {
    S.status = kStatusOk;
    S.action = kActNone;
    S.n = n; S.nev = nev; S.ncv = ncv; S.maxiter = maxiter;
    S.operator_calls = 0; S.refinements = 0; S.columns = 0;
    if (n <= 0 || nev <= 0 || ncv < nev + 1 || ncv > n || S.workl == nullptr || maxiter <= 0) {
        ar_fail(S, kStatusInvalidArgument);
        return;
    }
    if (!(tol > 0.0)) tol = DBL_EPSILON;  // Arnaud: tol <= 0 becomes ulp
    S.tol = tol;
    S.np = ncv - nev;
    for (int i = 0; i < ncv * (ncv + 8); ++i) S.workl[i] = 0.0;
    S.wl = S.workl;
    S.kev = nev;
    S.nev0 = nev;
    S.np0 = S.np;
    S.kplusp = S.kev + S.np;
    S.nconv = 0;
    S.iter = 0;
    S.info = 0;
    S.rnorm = 0.0;
    S.reord = 0;
}

// dgetv0, itry 1, after resid = OP*v0 and rnorm0 = dnrm2(resid); j == 0.
AR_HD inline void ar_after_initial_norm(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    if (S.rnorm == 0.0) { ar_fail(S, kStatusZeroStart); return; }
    // dsaitr(k = 0, np = nev0) with ido == FIRST.
    S.j = 0;
    S.k_end = S.nev0;
    S.aitr_restart = 0;
    S.info = 0;
    S.action = kActNextColumn;
}

// dsaitr LINE1000 and STEP 2 inputs.
AR_HD inline void ar_column_begin(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    if (S.action != kActNextColumn) { ar_fail(S, kStatusInvalidArgument); return; }
    if (!(S.rnorm > 0.0)) { ar_fail(S, kStatusInvariantSubspace); return; }
    if (S.rnorm >= DBL_MIN) {
        S.scale_mode = 0;
        S.scale_value = 1.0 / S.rnorm;
        S.scale_count = 0;
        return;
    }
    // dlascl('G', ..., cfrom = rnorm, cto = 1): the factor sequence.
    S.scale_mode = 1;
    S.scale_count = 0;
    double from = S.rnorm, to = 1.0;
    const double small = DBL_MIN, big = 1.0 / small;
    bool done = false;
    while (!done && S.scale_count < 8) {
        const double from_small = from * small;
        double factor;
        if (from_small == from) {
            factor = to / from;
            done = true;
        } else {
            const double to_big = to / big;
            if (to_big == to) { factor = to; from = 1.0; done = true; }
            else if (fabs(from_small) > fabs(to) && to != 0.0) { factor = small; from = from_small; }
            else if (fabs(to_big) > fabs(from)) { factor = big; to = to_big; }
            else { factor = to / from; done = true; }
        }
        S.scale_factors[S.scale_count++] = factor;
    }
    if (!done) ar_fail(S, kStatusNonFinite);
}

// After r = OP*v_j, wnorm = ||r||, coef = V_j' r and r = r - V_j coef.
AR_HD inline void ar_after_cgs(ArnaudState &S) {
    double *h = S.workl;
    const int ldh = S.ncv;
    h[S.j + ldh] = S.coef[S.j];
    h[S.j] = (S.j == 0 || S.aitr_restart) ? 0.0 : S.rnorm;
    S.aitr_iter = 0;
    S.operator_calls += 1;
}

// After rnorm = ||r||: DGKS refinement test.
AR_HD inline void ar_decide(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    const double sq2o2 = sqrt(2.0) / 2.0;
    S.action = (S.rnorm > sq2o2 * S.wnorm) ? kActColumnDone : kActRefine;
}

// After a refinement s = V_j' r, r = r - V_j s.
AR_HD inline void ar_after_refine(ArnaudState &S) {
    double *h = S.workl;
    const int ldh = S.ncv;
    if (S.j == 0 || S.aitr_restart) h[S.j] = 0.0;
    h[S.j + ldh] += S.coef[S.j];
    S.refinements += 1;
}

// After rnorm1 = ||r|| of the corrected residual.
AR_HD inline void ar_refine_decide(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    const double sq2o2 = sqrt(2.0) / 2.0;
    if (S.rnorm1 > sq2o2 * S.rnorm) {
        S.rnorm = S.rnorm1;
        S.action = kActColumnDone;
        return;
    }
    S.rnorm = S.rnorm1;
    S.aitr_iter += 1;
    if (S.aitr_iter < 2) { S.action = kActRefine; return; }
    // Both refinement passes left the residual norm below sqrt(2)/2 of its value
    // before the pass: the residual counts as linearly dependent on the columns of
    // V, and the backend sets it to zero.
    S.rnorm = 0.0;
    S.action = kActZeroResidual;
}

// dsaitr LINE100 and STEP 6.
AR_HD inline void ar_column_end(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    if (S.action != kActColumnDone && S.action != kActZeroResidual) {
        ar_fail(S, kStatusInvalidArgument);
        return;
    }
    S.aitr_restart = 0;
    if (S.workl[S.j] < 0.0) { ar_fail(S, kStatusNegativeSubdiagonal); return; }
    S.columns += 1;
    S.j += 1;
    S.action = (S.j >= S.k_end) ? kActAitrDone : kActNextColumn;
}

// dsaup2 LINE1000: start extending by np columns from kev.
AR_HD inline void ar_iteration_begin(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    if (S.action != kActAitrDone && S.action != kActRestart) { ar_fail(S, kStatusInvalidArgument); return; }
    S.iter += 1;
    S.j = S.kev;
    S.k_end = S.kev + S.np;
    S.aitr_restart = 0;
    S.action = (S.j >= S.k_end) ? kActAitrDone : kActNextColumn;
}

// dsaup2 after dsaitr: dseigt, dsgets, dsconv, exit test and nev adjustment.
// On kActRestart, dsapps follows (ar_dsapps_rotations for H and Q, then the
// backend restart_update for V and the residual).
AR_HD inline void ar_bookkeeping(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    if (S.action != kActAitrDone) { ar_fail(S, kStatusInvalidArgument); return; }
    const int ncv = S.ncv, ldh = ncv, kplusp = S.kplusp;
    double *h = S.wl;
    double *ritz = S.wl + 2 * ncv;
    double *bounds = S.wl + 3 * ncv;
    double *wl = S.wl + 4 * ncv + ncv * ncv;  // dsaup2 workl = &workl[iw]
    // dseigt
    for (int i = 0; i < kplusp; ++i) ritz[i] = h[ldh + i];
    for (int i = 0; i < kplusp - 1; ++i) wl[i] = h[1 + i];
    const int ierr = tnx_dpt_dense::projected(kplusp, ritz, wl, bounds, wl + kplusp);
    if (ierr != 0) { ar_fail(S, ierr < 0 ? kStatusNonFinite : kStatusDstqrbFailed); return; }
    for (int i = 0; i < kplusp; ++i) bounds[i] = S.rnorm * fabs(bounds[i]);
    for (int i = 0; i < kplusp; ++i) wl[kplusp + i] = ritz[i];
    for (int i = 0; i < kplusp; ++i) wl[2 * kplusp + i] = bounds[i];
    S.kev = S.nev0;
    S.np = S.np0;
    if (tnx_dpt_dense::select_shifts(0, 1, S.kev, S.np, ritz, bounds, wl) != 0) {
        ar_fail(S, kStatusNonFinite);
        return;
    }
    // dsconv on copies of the wanted bounds.
    for (int i = 0; i < S.kev; ++i) wl[S.np + i] = bounds[S.np + i];
    int nconv = 0;
    for (int i = 0; i < S.kev; ++i) {
        const double temp = fmax(kEps23, fabs(ritz[S.np + i]));
        if (fabs(wl[S.np + i]) <= S.tol * temp) nconv += 1;
    }
    S.nconv = nconv;
    const int np_before = S.np;
    for (int i = 0; i < np_before; ++i) {
        if (bounds[i] == 0.0) { S.np -= 1; S.kev += 1; }
    }
    if (S.nconv >= S.nev0 || S.iter > S.maxiter || S.np == 0) {
        // LM: sort opposite to WHICH (SM), then by scaled Ritz estimates.
        tnx_dpt_dense::shell_pairs(1, kplusp, ritz, bounds);
        for (int i = 0; i < S.nev0; ++i) bounds[i] = bounds[i] / fmax(kEps23, fabs(ritz[i]));
        tnx_dpt_dense::shell_pairs(6, S.nev0, bounds, ritz);
        for (int i = 0; i < S.nev0; ++i) bounds[i] = bounds[i] * fmax(kEps23, fabs(ritz[i]));
        tnx_dpt_dense::shell_pairs(0, S.nconv, ritz, bounds);
        h[0] = S.rnorm;
        if (S.iter > S.maxiter && S.nconv < S.kev) S.info = 1;
        if (S.np == 0 && S.nconv < S.nev0) S.info = 2;
        S.np = S.nconv;
        S.kev = S.nconv;
        if (S.info == 2) S.info = 3;  // dsaupd
        S.action = kActExit;
        return;
    }
    if (S.nconv < S.kev) {
        const int nevbef = S.kev;
        S.kev += (S.nconv > (S.np / 2) ? (S.np / 2) : S.nconv);
        if (S.kev == 1 && kplusp >= 6) S.kev = kplusp / 2;
        else if (S.kev == 1 && kplusp > 2) S.kev = 2;
        S.np = kplusp - S.kev;
        if (nevbef < S.kev) {
            if (tnx_dpt_dense::select_shifts(0, 1, S.kev, S.np, ritz, bounds, wl) != 0) {
                ar_fail(S, kStatusNonFinite);
                return;
            }
        }
    }
    S.action = kActRestart;  // dsapps follows (ar_dsapps_rotations)
}

// One recorded operation on Q: a plane rotation of columns j, j+1 over the
// first `limit` rows (Arnaud drot length i+jj+2 capped at kplusp), or, when
// limit < 0, the sign flip of column j (dscal by -1 over all rows).
struct QOp {
    double c, s;
    std::int32_t j, limit;
};

#if defined(__CUDA_ARCH__)
#define AR_SYNCWARP() __syncwarp()
#else
#define AR_SYNCWARP() ((void)0)
#endif

// Scalar part of one dsapps shift (lane 0 only): deflation tests, dlartgp
// bulge chase on H, recording the Q operations in their original order.
// Same scalar expressions as dense/restart.h restart_rotations.
AR_HD inline int ar_dsapps_shift_scalar(int order, int shift, double sigma, double *h, QOp *ops) {
    int count = 0, begin = 0;
    while (begin < order - 1) {
        int end = begin;
        for (; end < order - 1; ++end) {
            const double threshold = DBL_EPSILON * (fabs(h[order + end]) + fabs(h[order + end + 1]));
            if (h[end + 1] <= threshold) { h[end + 1] = 0.0; break; }
        }
        if (begin != end) {
            double f = h[order + begin] - sigma, g = h[begin + 1];
            for (int j = begin; j < end; ++j) {
                double c, s, r;
                tnx_dpt_dense::positive_rotation(f, g, c, s, r);
                if (j > begin) h[j] = r;
                const double a = c * h[order + j] + s * h[j + 1];
                const double b = c * h[j + 1] + s * h[order + j + 1];
                const double d = c * h[order + j + 1] - s * h[j + 1];
                const double e = c * h[j + 1] - s * h[order + j];
                h[order + j] = c * a + s * b;
                h[order + j + 1] = c * d - s * e;
                h[j + 1] = c * e + s * d;
                ops[count].c = c; ops[count].s = s; ops[count].j = j;
                ops[count].limit = j + shift + 2 < order ? j + shift + 2 : order;
                ++count;
                if (j < end - 1) {
                    f = h[j + 1]; g = s * h[j + 2]; h[j + 2] = c * h[j + 2];
                }
            }
        }
        if (h[end] < 0.0) {
            h[end] = -h[end];
            ops[count].c = 0.0; ops[count].s = 0.0; ops[count].j = end; ops[count].limit = -1;
            ++count;
        }
        begin = end + 1;
    }
    return count;
}

// Q updates of one shift for rows lane, lane+width, ... (OpenBLAS SkylakeX
// drot order: left = fma(c, left, s*right), right = fma(c, right, -(s*left))).
AR_HD inline void ar_apply_qops(int order, double *q, const QOp *ops, int count, int lane, int width) {
    for (int row = lane; row < order; row += width) {
        for (int k = 0; k < count; ++k) {
            const QOp op = ops[k];
            if (op.limit < 0) {
                q[row + order * op.j] = -q[row + order * op.j];
            } else if (row < op.limit) {
                double &left = q[row + order * op.j];
                double &right = q[row + order * (op.j + 1)];
                const double old = left;
                left = fma(op.c, old, op.s * right);
                right = fma(op.c, right, -(op.s * old));
            }
        }
    }
}

// dsapps rotations of H and Q (Q = I, np shifts, final deflation test),
// executed by `width` cooperating lanes (width 1 on the CPU, one warp on the
// GPU). Lane 0 owns H and the scalar sweep; all lanes update rows of Q.
// `ops` holds at least 2 * kplusp entries and is shared by the lanes.
AR_HD inline void ar_dsapps_rotations(ArnaudState &S, QOp *ops, int lane, int width) {
    if (S.status != kStatusOk || S.action != kActRestart) return;
    const int order = S.kplusp, ncv = S.ncv, removed = order - S.kev;
    double *h = S.wl;
    const double *shifts = S.wl + 2 * ncv;  // ritz[0..np)
    double *q = S.wl + 4 * ncv;
    for (int i = lane; i < order * order; i += width) q[i] = (i % (order + 1) == 0) ? 1.0 : 0.0;
    int ok = 1;
    for (int j = 0; j < removed; ++j) ok = ok && std::isfinite(shifts[j]);
    for (int j = 0; j < 2 * order; ++j) ok = ok && std::isfinite(h[j]);
    AR_SYNCWARP();
    if (!ok) {
        if (lane == 0) ar_fail(S, kStatusRotation);
        return;
    }
    for (int shift = 0; shift < removed; ++shift) {
        int count = 0;
        if (lane == 0) count = ar_dsapps_shift_scalar(order, shift, shifts[shift], h, ops);
#if defined(__CUDA_ARCH__)
        count = __shfl_sync(0xffffffffu, count, 0);
#endif
        AR_SYNCWARP();
        ar_apply_qops(order, q, ops, count, lane, width);
        AR_SYNCWARP();
    }
    if (lane == 0) {
        for (int j = 0; j < order - 1; ++j) {
            const double threshold = DBL_EPSILON * (fabs(h[order + j]) + fabs(h[order + j + 1]));
            if (h[j + 1] <= threshold) h[j + 1] = 0.0;
        }
    }
    AR_SYNCWARP();
}

// ---------------------------------------------------------------- dseupd

// DSTEQR('I') with the eigenvector matrix Z updated by `width` cooperating
// lanes. Lane 0 executes dense/full_projected.h statement by statement on d
// and e; every Z update (plane rotation of columns col, col+1 with the
// rotate_pair expressions, or a column swap of the final selection sort) is
// recorded in `ops` and applied by all lanes to their rows in the original
// order, batch by batch (one QL/QR sweep, 2x2 block or swap per batch). The
// lanes meet in __syncwarp; `ctrl` (shared) carries the batch size (-1 ends).
// With width 1 (CPU) the protocol reduces to full_projected itself.
struct ZOp {
    double c, s;
    std::int32_t col, other;  // other < 0: rotation; otherwise swap col <-> other
};

// Bytes of the storage of the ncv-sized arrays of a state (8-byte aligned pieces).
AR_HD inline unsigned long long ar_storage_bytes(int ncv) {
    const unsigned long long c = static_cast<unsigned long long>(ncv);
    return 8ULL * (c * (c + 8) + 5 * c) + 8ULL * ((c + 1) / 2) + 2 * c * sizeof(QOp) +
           c * sizeof(ZOp);
}

// Points the ncv-sized arrays of S into storage of ar_storage_bytes(ncv) bytes (8-byte
// aligned), in this order: workl, coef, d, refl_v, refl_factor, select, the dsapps and the
// extraction rotations. Called before ar_init.
AR_HD inline void ar_bind_storage(ArnaudState &S, void *storage, int ncv) {
    double *p = static_cast<double *>(storage);
    const long long c = ncv;
    S.workl = p; p += c * (c + 8);
    S.coef = p; p += c;
    S.d = p; p += c;
    S.refl_v = p; p += c;
    S.refl_factor = p; p += c;
    S.select = reinterpret_cast<std::int32_t *>(p); p += (c + 1) / 2;
    S.qops = reinterpret_cast<QOp *>(p);
    S.zops = reinterpret_cast<ZOp *>(S.qops + 2 * c);
}

AR_HD inline void ar_apply_zops(int n, double *z, const ZOp *ops, int count, int lane, int width) {
    for (int row = lane; row < n; row += width) {
        for (int k = 0; k < count; ++k) {
            const ZOp op = ops[k];
            if (op.other < 0) {
                tnx_dpt_dense::rotate_pair(z[row + std::size_t(n) * op.col],
                                                 z[row + std::size_t(n) * (op.col + 1)], op.c, op.s);
            } else {
                const double t = z[row + std::size_t(n) * op.col];
                z[row + std::size_t(n) * op.col] = z[row + std::size_t(n) * op.other];
                z[row + std::size_t(n) * op.other] = t;
            }
        }
    }
}

// Lane 0 publishes a batch and applies its own rows; returns after the batch.
AR_HD inline void ar_zops_publish(int n, double *z, const ZOp *ops, int count, volatile int *ctrl, int width) {
    *ctrl = count;
    AR_SYNCWARP();
    ar_apply_zops(n, z, ops, count, 0, width);
    AR_SYNCWARP();
}

// Lanes 1..width-1: apply published batches until lane 0 signals the end.
AR_HD inline void ar_zops_follow(int n, double *z, const ZOp *ops, volatile int *ctrl, int lane, int width) {
    for (;;) {
        AR_SYNCWARP();
        const int count = *ctrl;
        if (count < 0) break;
        ar_apply_zops(n, z, ops, count, lane, width);
        AR_SYNCWARP();
    }
}

// Lane 0 part. Returns the full_projected status. z must already hold I.
AR_HD inline int ar_dsteqr_lane0(int n, double *d, double *e, double *z, double *work, ZOp *ops,
                                 volatile int *ctrl, int width) {
    using tnx_dpt_dense::eigen2;
    using tnx_dpt_dense::larger;
    using tnx_dpt_dense::rotation;
    using tnx_dpt_dense::scale_array;
    using tnx_dpt_dense::scaled_hypot;
    const double eps = DBL_EPSILON * 0.5;
    const double eps2 = eps * eps;
    const double max_norm = sqrt(1.0 / DBL_MIN) / 3.0;
    const double min_norm = sqrt(DBL_MIN) / eps2;
    int iterations = 0, begin = 0;
    while (begin < n) {
        if (begin) e[begin - 1] = 0.0;
        int end = begin;
        for (; end < n - 1; ++end) {
            const double off = fabs(e[end]);
            if (off == 0.0) break;
            if (off <= (sqrt(fabs(d[end])) * sqrt(fabs(d[end + 1]))) * eps) {
                e[end] = 0.0;
                break;
            }
        }
        const int low = begin, high = end;
        begin = end + 1;
        if (low == high) continue;
        double anorm = 0.0;
        for (int i = low; i <= high; ++i) anorm = larger(anorm, fabs(d[i]));
        for (int i = low; i < high; ++i) anorm = larger(anorm, fabs(e[i]));
        if (anorm == 0.0) continue;
        const double target = anorm > max_norm ? max_norm : (anorm < min_norm ? min_norm : anorm);
        if (target != anorm) {
            scale_array(high - low + 1, d + low, anorm, target);
            scale_array(high - low, e + low, anorm, target);
        }
        const bool ql = fabs(d[high]) >= fabs(d[low]);
        int current = ql ? low : high;
        const int stop = ql ? high : low, step = ql ? 1 : -1;
        while (ql ? current <= stop : current >= stop) {
            int split = current;
            for (; split != stop; split += step) {
                const int off = ql ? split : split - 1;
                const double test = fabs(e[off]);
                if (test * test <= (eps2 * fabs(d[split])) * fabs(d[split + step]) + DBL_MIN) break;
            }
            if (split != stop) e[ql ? split : split - 1] = 0.0;
            if (split == current) { current += step; continue; }
            if (split == current + step) {
                const int pair = ql ? current : current - 1;
                double hi, lo, c, s;
                eigen2(d[pair], e[pair], d[pair + 1], hi, lo, c, s);
                work[pair] = c; work[n - 1 + pair] = s;
                ops[0].c = c; ops[0].s = s; ops[0].col = pair; ops[0].other = -1;
                ar_zops_publish(n, z, ops, 1, ctrl, width);
                d[pair] = hi; d[pair + 1] = lo; e[pair] = 0.0;
                current += 2 * step;
                continue;
            }
            if (iterations == 30 * n) break;
            ++iterations;
            const int off_current = ql ? current : current - 1;
            double g = (d[current + step] - d[current]) / (2.0 * e[off_current]);
            double r = scaled_hypot(g, 1.0);
            g = d[split] - d[current] + e[off_current] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = ql ? split - 1 : split; ql ? i >= current : i < current; i -= step) {
                const double f = s * e[i], b = c * e[i];
                rotation(g, f, c, s, r);
                if (ql ? i != split - 1 : i != split) e[ql ? i + 1 : i - 1] = r;
                const int updated = ql ? i + 1 : i;
                const int neighbor = ql ? i : i + 1;
                g = d[updated] - p;
                r = (d[neighbor] - g) * s + (2.0 * c) * b;
                p = s * r;
                d[updated] = g + p;
                g = c * r - b;
                work[i] = c;
                work[n - 1 + i] = ql ? -s : s;
            }
            int count = 0;
            for (int i = ql ? split - 1 : split; ql ? i >= current : i < current; i -= step) {
                c = work[i]; s = work[n - 1 + i];
                if (c != 1.0 || s != 0.0) {
                    ops[count].c = c; ops[count].s = s; ops[count].col = i; ops[count].other = -1;
                    ++count;
                }
            }
            if (count) ar_zops_publish(n, z, ops, count, ctrl, width);
            d[current] = d[current] - p;
            e[off_current] = g;
        }
        if (target != anorm) {
            scale_array(high - low + 1, d + low, target, anorm);
            scale_array(high - low, e + low, target, anorm);
        }
        if (iterations >= 30 * n) {
            int nonzero = 0;
            for (int i = 0; i < n - 1; ++i) nonzero += e[i] != 0.0;
            return nonzero;
        }
    }
    for (int i = 0; i < n - 1; ++i) {
        int selected = i;
        for (int j = i + 1; j < n; ++j) if (d[j] < d[selected]) selected = j;
        if (selected != i) {
            const double tmp = d[selected]; d[selected] = d[i]; d[i] = tmp;
            ops[0].c = 0.0; ops[0].s = 0.0; ops[0].col = selected; ops[0].other = i;
            ar_zops_publish(n, z, ops, 1, ctrl, width);
        }
    }
    return 0;
}

// Cooperative DSTEQR('I'): all `width` lanes call it; returns the status on
// lane 0 (other lanes return 0). Same results as prior full_projected.
AR_HD inline int ar_dsteqr(int n, double *d, double *e, double *z, double *work, ZOp *ops, volatile int *ctrl,
                           int lane, int width) {
    int status = 0;
    if (lane == 0) {
        if (n < 0 || n > INT_MAX / 30) status = -1;
        else if (n > 0) {
            for (int i = 0; i < n && !status; ++i) if (!std::isfinite(d[i])) status = -3;
            for (int i = 0; i < n - 1 && !status; ++i) if (!std::isfinite(e[i])) status = -3;
        }
        *ctrl = status;  // nonzero: no work for the other lanes
    }
    AR_SYNCWARP();
    if (*ctrl != 0 || n == 0) return lane == 0 ? status : 0;
    for (int i = lane; i < n * n; i += width) z[i] = (i % (n + 1) == 0) ? 1.0 : 0.0;
    AR_SYNCWARP();
    if (n == 1) return 0;
    if (lane == 0) {
        status = ar_dsteqr_lane0(n, d, e, z, work, ops, ctrl, width);
        *ctrl = -1;
        AR_SYNCWARP();
        return status;
    }
    ar_zops_follow(n, z, ops, ctrl, lane, width);
    return 0;
}


AR_HD inline void ar_householder(int count, double &alpha, double *tail, double &tau) {
    // LAPACK 3.12 DLARFG with the x87 DNRM2 order.
    if (count <= 1) { tau = 0.0; return; }
    double norm = f80_nrm2_sequential(count - 1, tail);
    if (norm == 0.0) { tau = 0.0; return; }
    double beta = -copysign(tnx_dpt_dense::scaled_hypot(alpha, norm), alpha);
    const double small = DBL_MIN / (DBL_EPSILON * 0.5), big = 1.0 / small;
    int rescale = 0;
    if (fabs(beta) < small) {
        do {
            ++rescale;
            for (int i = 0; i < count - 1; ++i) tail[i] *= big;
            beta *= big;
            alpha *= big;
        } while (fabs(beta) < small && rescale < 20);
        norm = f80_nrm2_sequential(count - 1, tail);
        beta = -copysign(tnx_dpt_dense::scaled_hypot(alpha, norm), alpha);
    }
    tau = (beta - alpha) / beta;
    const double multiplier = 1.0 / (alpha - beta);
    for (int i = 0; i < count - 1; ++i) tail[i] *= multiplier;
    for (int i = 0; i < rescale; ++i) beta *= small;
    alpha = beta;
}

// DLARF('L') on a small column-major C (rows x cols, leading dimension ld).
AR_HD inline void ar_reflector_left(int rows, int cols, const double *v, double tau, double *c,
                                    int ld, double *work) {
    if (tau == 0.0 || rows == 0 || cols == 0) return;
    int last_v = rows, last_c = cols;
    while (last_v > 0 && v[last_v - 1] == 0.0) --last_v;
    for (; last_c > 0; --last_c) {
        bool nonzero = false;
        for (int row = 0; row < last_v; ++row) nonzero = nonzero || c[row + ld * (last_c - 1)] != 0.0;
        if (nonzero) break;
    }
    if (last_c == 0 || last_v == 0) return;
    ob_gemv_t(c, ld, last_v, last_c, v, work);
    for (int col = 0; col < last_c; ++col) {
        const double factor = -tau * work[col];
        for (int row = 0; row < last_v; ++row)
            c[row + ld * col] = fma(factor, v[row], c[row + ld * col]);
    }
}

// DGEQR2 on the small ncv x nconv Q (unblocked LAPACK order).
AR_HD inline int ar_unblocked_qr(int rows, int cols, int ld, double *a, double *tau, double *work) {
    for (int col = 0; col < cols; ++col)
        for (int row = 0; row < rows; ++row)
            if (!std::isfinite(a[row + ld * col])) return kStatusNonFinite;
    const int kmin = rows < cols ? rows : cols;
    for (int col = 0; col < kmin; ++col) {
        double *v = a + col + ld * col;
        ar_householder(rows - col, *v, v + 1, tau[col]);
        if (col + 1 < cols) {
            const double saved = *v;
            *v = 1.0;
            ar_reflector_left(rows - col, cols - col - 1, v, tau[col], a + col + ld * (col + 1), ld, work);
            *v = saved;
        }
    }
    return 0;
}

// dseupd up to and including dgeqr2 (before dorm2r on V).
AR_HD inline void ar_extract_part1(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    const int ncv = S.ncv, ldh = ncv;
    double *w = S.wl;
    const int ih = 0, bounds = 3 * ncv;
    const int ihd = bounds + ldh, ihb = ihd + ldh;
    const int irz = (4 * ncv + ncv * ncv) + ncv, ibd = irz + ncv;
    if (S.nconv == 0) { ar_fail(S, kStatusNotConverged); return; }
    for (int i = 0; i < ncv * (ncv + 8); ++i)
        if (!std::isfinite(w[i])) { ar_fail(S, kStatusNonFinite); return; }
    for (int j = 0; j < ncv; ++j) { w[bounds + j] = j; S.select[j] = 0; }
    const int np = ncv - S.nev;
    if (tnx_dpt_dense::select_shifts(0, 0, S.nev, np, w + irz, w + bounds, w) != 0) {
        ar_fail(S, kStatusNonFinite);
        return;
    }
    int numcnv = 0;
    S.reord = 0;
    for (int j = 1; j <= ncv; ++j) {
        const double temp1 = fmax(kEps23, fabs(w[irz + ncv - j]));
        const int jj = static_cast<int>(w[bounds + ncv - j]);
        if (numcnv < S.nconv && w[ibd + jj] <= S.tol * temp1) {
            S.select[jj] = 1;
            numcnv += 1;
            if (jj > S.nconv - 1) S.reord = 1;
        }
    }
    if (numcnv != S.nconv) { ar_fail(S, kStatusSelectMismatch); return; }
    for (int i = 0; i < ncv - 1; ++i) w[ihb + i] = w[ih + 1 + i];
    for (int i = 0; i < ncv; ++i) w[ihd + i] = w[ih + ldh + i];
    S.action = kActNone;
}

// dseupd dsteqr('I', ncv, workl(ihd), workl(ihb), workl(iq), ldq, workl(iw)),
// executed by `width` cooperating lanes (see ar_dsteqr).
AR_HD inline void ar_extract_dsteqr(ArnaudState &S, ZOp *ops, volatile int *ctrl, int lane, int width) {
    if (S.status != kStatusOk) return;  // uniform: written before the lanes meet
    const int ncv = S.ncv, ldh = ncv;
    double *w = S.wl;
    const int bounds = 3 * ncv, ihd = bounds + ldh, ihb = ihd + ldh, iq = ihb + ldh, iw = iq + ldh * ncv;
    AR_PROF(S, 0);
    const int ierr = ar_dsteqr(ncv, w + ihd, w + ihb, w + iq, w + iw, ops, ctrl, lane, width);
    AR_PROF(S, 1);
    if (lane == 0 && ierr != 0) ar_fail(S, kStatusDsteqrFailed);
}

// dseupd after dsteqr up to and including dgeqr2 (before dorm2r on V).
AR_HD inline void ar_extract_part1b(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    const int ncv = S.ncv, ldh = ncv, ldq = ncv;
    double *w = S.wl;
    const int bounds = 3 * ncv;
    const int ihd = bounds + ldh, ihb = ihd + ldh, iq = ihb + ldh, iw = iq + ldh * ncv;
    if (S.reord && ncv > 1) {
        int left = 0, right = ncv - 1;
        do {
            if (S.select[left]) {
                left += 1;
            } else if (!S.select[right]) {
                right -= 1;
            } else {
                const double temp = w[ihd + left];
                w[ihd + left] = w[ihd + right];
                w[ihd + right] = temp;
                for (int r = 0; r < ncv; ++r) w[iw + r] = w[iq + ncv * left + r];
                for (int r = 0; r < ncv; ++r) w[iq + ncv * left + r] = w[iq + ncv * right + r];
                for (int r = 0; r < ncv; ++r) w[iq + ncv * right + r] = w[iw + r];
                left += 1;
                right -= 1;
            }
        } while (left < right);
    }
    for (int i = 0; i < S.nconv; ++i) S.d[i] = w[ihd + i];
    // dsesrt('LA', rvec, nconv, d, ncv, Q, ldq)
    for (int gap = S.nconv / 2; gap != 0; gap /= 2) {
        for (int i = gap; i < S.nconv; ++i) {
            for (int pos = i - gap; pos >= 0 && S.d[pos] > S.d[pos + gap]; pos -= gap) {
                const double temp = S.d[pos];
                S.d[pos] = S.d[pos + gap];
                S.d[pos + gap] = temp;
                for (int r = 0; r < ncv; ++r) {
                    const double t = w[iq + ldq * pos + r];
                    w[iq + ldq * pos + r] = w[iq + ldq * (pos + gap) + r];
                    w[iq + ldq * (pos + gap) + r] = t;
                }
            }
        }
    }
    AR_PROF(S, 2);
    const int qr = ar_unblocked_qr(ncv, S.nconv, ldq, w + iq, w + iw + ncv, w + ihb);
    AR_PROF(S, 3);
    if (qr != 0) { ar_fail(S, qr); return; }
    S.refl_index = 0;
    S.action = kActNone;
}

// Inputs of reflector i of dorm2r('R','N', n, ncv, nconv, Q, tau, V): the
// reflector v (v(1) = 1), its trimmed length lastv and the dger factors.
AR_HD inline void ar_reflector_prepare(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    const int ncv = S.ncv;
    const int iq = 6 * ncv, iw = iq + ncv * ncv;
    const int i = S.refl_index;
    const int count = ncv - i;
    const double tau = S.workl[iw + ncv + i];
    for (int c = 0; c < count; ++c) S.refl_v[c] = S.workl[iq + i + ncv * i + c];
    S.refl_v[0] = 1.0;
    int lastv = 0;
    if (tau != 0.0) {
        lastv = count;
        while (lastv > 0 && S.refl_v[lastv - 1] == 0.0) --lastv;
    }
    S.refl_lastv = lastv;
    for (int c = 0; c < lastv; ++c) S.refl_factor[c] = -tau * S.refl_v[c];
    S.refl_lastc = 0;
}

// dseupd after dorm2r on V and z = V(:, 1:nconv).
AR_HD inline void ar_extract_part2(ArnaudState &S) {
    if (S.status != kStatusOk) { S.action = kActError; return; }
    const int ncv = S.ncv, ldq = ncv;
    double *w = S.wl;
    const int ihb = 5 * ncv, iq = 6 * ncv, iw = iq + ncv * ncv;
    const double rnorm = w[0];
    for (int j = 0; j < ncv - 1; ++j) w[ihb + j] = 0.0;
    w[ihb + ncv - 1] = 1.0;
    double temp = 0.0;
    for (int i = 0; i < S.nconv; ++i) {
        double *reflector = w + iq + i + ldq * i;
        const double saved = *reflector;
        *reflector = 1.0;
        ar_reflector_left(ncv - i, 1, reflector, w[iw + ncv + i], w + ihb + i, ncv, &temp);
        *reflector = saved;
    }
    for (int j = 0; j < S.nconv; ++j) w[iw + ncv + j] = w[ihb + j];
    for (int j = 0; j < ncv; ++j) w[ihb + j] = rnorm * fabs(w[ihb + j]);
    S.action = kActNone;
}

}  // namespace tnx_dpt
