/* Host control flow of the Arnaud replay, shared by the CPU and CUDA
 * backends. It only sequences backend operations and reads integer control
 * words (action, status, column index, kept count, converged count); every
 * floating-point decision is taken inside the state functions of
 * arnaud_state.h, which the CUDA backend runs on the device.
 *
 * Backend interface (all member functions):
 *   void set_predicate(int action)      later operations run only while
 *                                       S.action == action (-1: always)
 *   void small(SmallStep step)          run one ArnaudState step function
 *   Control control()                   read the integer control words
 *   void initial_operator()             resid <- OP * resid (v0 -> OP*v0)
 *   void norm(NormTarget target)        target <- dnrm2(resid) (x87 order)
 *   void scale_column(int j)            V(:,j) <- resid * scale
 *   void column_operator(int j)         resid <- OP * V(:,j)
 *   void gemv_t(int cols)               coef <- V(:,0:cols)' resid
 *   void gemv_n_subtract(int cols)      resid <- resid - V(:,0:cols) coef
 *   void zero_residual()
 *   void restart_update(int kev, int kplusp)   dsapps V*Q and resid update
 *   void reflector_apply()              dlarf('R') of the prepared reflector
 *   void copy_eigenvectors(int nconv)   z <- V(:, 0:nconv)
 *   void trace_column()                 optional diagnostics after a column
 */
#pragma once
#include "arnaud_state.h"

namespace tnx_dpt {

enum class SmallStep : int {
    AfterInitialNorm,
    ColumnBegin,
    AfterCgs,
    Decide,
    AfterRefine,
    RefineDecide,
    ColumnEnd,
    IterationBegin,
    Bookkeeping,
    Dsapps,
    ExtractPart1,
    ReflectorPrepare,
    ExtractPart2,
};

enum class NormTarget : int { Rnorm, Wnorm, Rnorm1 };

struct Control {
    std::int32_t action, status, j, kev, kplusp, nconv, info, refl_index;
    std::int64_t iter;
};

AR_HD inline void ar_run_small(ArnaudState &S, SmallStep step) {
    switch (step) {
        case SmallStep::AfterInitialNorm: ar_after_initial_norm(S); break;
        case SmallStep::ColumnBegin: ar_column_begin(S); break;
        case SmallStep::AfterCgs: ar_after_cgs(S); break;
        case SmallStep::Decide: ar_decide(S); break;
        case SmallStep::AfterRefine: ar_after_refine(S); break;
        case SmallStep::RefineDecide: ar_refine_decide(S); break;
        case SmallStep::ColumnEnd: ar_column_end(S); break;
        case SmallStep::IterationBegin: ar_iteration_begin(S); break;
        case SmallStep::Bookkeeping: ar_bookkeeping(S); break;
        case SmallStep::Dsapps: {
            ar_dsapps_rotations(S, S.qops, 0, 1);
            break;
        }
        case SmallStep::ExtractPart1: {
            ar_extract_part1(S);
            int ctrl = 0;
            ar_extract_dsteqr(S, S.zops, &ctrl, 0, 1);
            ar_extract_part1b(S);
            break;
        }
        case SmallStep::ReflectorPrepare: ar_reflector_prepare(S); break;
        case SmallStep::ExtractPart2: ar_extract_part2(S); break;
    }
}

AR_HD inline Control ar_control(const ArnaudState &S) {
    Control c;
    c.action = S.action; c.status = S.status; c.j = S.j; c.kev = S.kev;
    c.kplusp = S.kplusp; c.nconv = S.nconv; c.info = S.info;
    c.refl_index = S.refl_index; c.iter = S.iter;
    return c;
}

// dsaitr columns j_begin..j_end-1, enqueued without reading control words.
// Every branch of dsaitr is taken on the device: the refinement rounds and
// the zeroing of the residual are predicated on S.action (set_predicate),
// and every backend operation is a no-op once S.status records an error.
// At most two refinement rounds exist (Arnaud NITER_REF), so the predicated
// sequence is the complete dsaitr control flow.
template <class Backend>
void ar_extend(Backend &b, int j_begin, int j_end) {
    for (int j = j_begin; j < j_end; ++j) {
        b.set_predicate(-1);
        b.small(SmallStep::ColumnBegin);
        b.scale_column(j);
        b.column_operator(j);
        b.norm(NormTarget::Wnorm);
        b.gemv_t(j + 1);
        b.gemv_n_subtract(j + 1);
        b.small(SmallStep::AfterCgs);
        b.norm(NormTarget::Rnorm);
        b.small(SmallStep::Decide);
        for (int round = 0; round < 2; ++round) {
            b.set_predicate(kActRefine);
            b.gemv_t(j + 1);
            b.gemv_n_subtract(j + 1);
            b.small(SmallStep::AfterRefine);
            b.norm(NormTarget::Rnorm1);
            b.small(SmallStep::RefineDecide);
        }
        b.set_predicate(kActZeroResidual);
        b.zero_residual();
        b.set_predicate(-1);
        b.small(SmallStep::ColumnEnd);
        b.trace_column();
    }
}

// Full eigsh replay. On entry the backend state is initialized by ar_init and
// resid holds v0. On success the eigenvalues are S.d[0:nconv] (ascending) and
// the eigenvectors were copied by copy_eigenvectors. Control words are read
// once per implicit restart.
template <class Backend>
int ar_run(Backend &b) {
    Control c = b.control();
    if (c.status != kStatusOk) return c.status;
    b.set_predicate(-1);
    b.initial_operator();
    b.norm(NormTarget::Rnorm);
    b.small(SmallStep::AfterInitialNorm);
    ar_extend(b, 0, c.kev);  // dsaitr(0, nev0): kev == nev0 here
    int kev = c.kev;
    const int kplusp = c.kplusp;
    for (;;) {
        b.small(SmallStep::IterationBegin);
        ar_extend(b, kev, kplusp);
        b.small(SmallStep::Bookkeeping);
        b.set_predicate(kActRestart);
        b.small(SmallStep::Dsapps);
        b.set_predicate(-1);
        c = b.control();
        if (c.action == kActExit) break;
        if (c.action != kActRestart) return c.status ? c.status : kStatusInvalidArgument;
        kev = c.kev;
        b.restart_update(c.kev, c.kplusp);
        b.norm(NormTarget::Rnorm);
    }
    if (c.info != 0 || c.nconv < b.wanted()) return kStatusNotConverged;
    b.small(SmallStep::ExtractPart1);
    c = b.control();
    if (c.status != kStatusOk) return c.status;
    for (int i = 0; i < c.nconv; ++i) {
        b.set_reflector_index(i);
        b.small(SmallStep::ReflectorPrepare);
        b.reflector_apply();
    }
    b.copy_eigenvectors(c.nconv);
    b.small(SmallStep::ExtractPart2);
    c = b.control();
    return c.status;
}

}  // namespace tnx_dpt
