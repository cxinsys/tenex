// DGESDD of LAPACK 3.12.0 as shipped in OpenBLAS 0.3.34 lapack-netlib,
// reproduced for JOBZ = 'S' (paths 3, 5, 3t and 5t of the reference
// routine): argument checks for every JOBZ, the workspace query (from the
// queries of DGEBRD, DGEQRF, DGELQF, DORGQR, DORGLQ and DORMBR) and the
// computation. Statement-by-statement port; compile with -ffp-contract=off.
//
// Ported from LAPACK (modified BSD; Univ. of Tennessee, Univ. of California
// Berkeley, Univ. of Colorado Denver, NAG Ltd.). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ob_lapack_internal.h"

namespace tnx_ob033 {
namespace lapack {

namespace {
inline char up(char c) { return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 32) : c; }
[[noreturn]] void not_reproduced(const char* what) {
    throw std::runtime_error(std::string("DGESDD: ") + what + " is outside the supported domain");
}
}  // namespace

void dgesdd(char jobz, blasint m, blasint n, double* a, blasint lda, double* s, double* u,
            blasint ldu, double* vt, blasint ldvt, double* work, blasint lwork, blasint* iwork,
            blasint* info) {
#define A(i, j) a[((i)-1) + static_cast<blaslong>((j)-1) * lda]
#define WORK(k) work[(k)-1]
    *info = 0;
    const blasint minmn = std::min(m, n);
    const char jz = up(jobz);
    const bool wntqa = jz == 'A', wntqs = jz == 'S', wntqas = wntqa || wntqs;
    const bool wntqo = jz == 'O', wntqn = jz == 'N';
    const bool lquery = (lwork == -1);
    if (!(wntqa || wntqs || wntqo || wntqn)) *info = -1;
    else if (m < 0) *info = -2;
    else if (n < 0) *info = -3;
    else if (lda < std::max(1, m)) *info = -5;
    else if (ldu < 1 || (wntqas && ldu < m) || (wntqo && m < n && ldu < m)) *info = -8;
    else if (ldvt < 1 || (wntqa && ldvt < n) || (wntqs && ldvt < minmn) ||
             (wntqo && m >= n && ldvt < n))
        *info = -10;
    blasint minwrk = 1, maxwrk = 1, bdspac = 0, mnthr = 0;
    if (*info == 0) {
        if (!wntqs) not_reproduced("DGESDD with JOBZ other than 'S'");
        minwrk = 1;
        maxwrk = 1;
        bdspac = 0;
        mnthr = static_cast<blasint>(minmn * 11.0 / 6.0);
        double dum[1];
        blasint ierr;
        if (m >= n && minmn > 0) {
            bdspac = 3 * n * n + 4 * n;
            dgebrd(m, n, dum, m, dum, dum, dum, dum, dum, -1, &ierr);
            const blasint lwork_dgebrd_mn = static_cast<blasint>(dum[0]);
            dgebrd(n, n, dum, n, dum, dum, dum, dum, dum, -1, &ierr);
            const blasint lwork_dgebrd_nn = static_cast<blasint>(dum[0]);
            dgeqrf(m, n, dum, m, dum, dum, -1, &ierr);
            const blasint lwork_dgeqrf_mn = static_cast<blasint>(dum[0]);
            dorgqr(m, n, n, dum, m, dum, dum, -1, &ierr);
            const blasint lwork_dorgqr_mn = static_cast<blasint>(dum[0]);
            dormbr('P', 'R', 'T', n, n, n, dum, n, dum, dum, n, dum, -1, &ierr);
            const blasint lwork_dormbr_prt_nn = static_cast<blasint>(dum[0]);
            dormbr('Q', 'L', 'N', n, n, n, dum, n, dum, dum, n, dum, -1, &ierr);
            const blasint lwork_dormbr_qln_nn = static_cast<blasint>(dum[0]);
            dormbr('Q', 'L', 'N', m, n, n, dum, m, dum, dum, m, dum, -1, &ierr);
            const blasint lwork_dormbr_qln_mn = static_cast<blasint>(dum[0]);
            if (m >= mnthr) {
                blasint wrkbl = n + lwork_dgeqrf_mn;
                wrkbl = std::max(wrkbl, n + lwork_dorgqr_mn);
                wrkbl = std::max(wrkbl, 3 * n + lwork_dgebrd_nn);
                wrkbl = std::max(wrkbl, 3 * n + lwork_dormbr_qln_nn);
                wrkbl = std::max(wrkbl, 3 * n + lwork_dormbr_prt_nn);
                wrkbl = std::max(wrkbl, 3 * n + bdspac);
                maxwrk = wrkbl + n * n;
                minwrk = bdspac + n * n + 3 * n;
            } else {
                blasint wrkbl = 3 * n + lwork_dgebrd_mn;
                wrkbl = std::max(wrkbl, 3 * n + lwork_dormbr_qln_mn);
                wrkbl = std::max(wrkbl, 3 * n + lwork_dormbr_prt_nn);
                maxwrk = std::max(wrkbl, 3 * n + bdspac);
                minwrk = 3 * n + std::max(m, bdspac);
            }
        } else if (minmn > 0) {
            bdspac = 3 * m * m + 4 * m;
            dgebrd(m, n, dum, m, dum, dum, dum, dum, dum, -1, &ierr);
            const blasint lwork_dgebrd_mn = static_cast<blasint>(dum[0]);
            dgebrd(m, m, a, m, s, dum, dum, dum, dum, -1, &ierr);
            const blasint lwork_dgebrd_mm = static_cast<blasint>(dum[0]);
            dgelqf(m, n, a, m, dum, dum, -1, &ierr);
            const blasint lwork_dgelqf_mn = static_cast<blasint>(dum[0]);
            dorglq(m, n, m, a, m, dum, dum, -1, &ierr);
            const blasint lwork_dorglq_mn = static_cast<blasint>(dum[0]);
            dormbr('P', 'R', 'T', m, m, m, dum, m, dum, dum, m, dum, -1, &ierr);
            const blasint lwork_dormbr_prt_mm = static_cast<blasint>(dum[0]);
            dormbr('P', 'R', 'T', m, n, m, dum, m, dum, dum, m, dum, -1, &ierr);
            const blasint lwork_dormbr_prt_mn = static_cast<blasint>(dum[0]);
            dormbr('Q', 'L', 'N', m, m, m, dum, m, dum, dum, m, dum, -1, &ierr);
            const blasint lwork_dormbr_qln_mm = static_cast<blasint>(dum[0]);
            if (n >= mnthr) {
                blasint wrkbl = m + lwork_dgelqf_mn;
                wrkbl = std::max(wrkbl, m + lwork_dorglq_mn);
                wrkbl = std::max(wrkbl, 3 * m + lwork_dgebrd_mm);
                wrkbl = std::max(wrkbl, 3 * m + lwork_dormbr_qln_mm);
                wrkbl = std::max(wrkbl, 3 * m + lwork_dormbr_prt_mm);
                wrkbl = std::max(wrkbl, 3 * m + bdspac);
                maxwrk = wrkbl + m * m;
                minwrk = bdspac + m * m + 3 * m;
            } else {
                blasint wrkbl = 3 * m + lwork_dgebrd_mn;
                wrkbl = std::max(wrkbl, 3 * m + lwork_dormbr_qln_mm);
                wrkbl = std::max(wrkbl, 3 * m + lwork_dormbr_prt_mn);
                maxwrk = std::max(wrkbl, 3 * m + bdspac);
                minwrk = 3 * m + std::max(n, bdspac);
            }
        }
        maxwrk = std::max(maxwrk, minwrk);
        WORK(1) = droundup_lwork(maxwrk);
        if (lwork < minwrk && !lquery) *info = -12;
    }
    if (*info != 0) {
        detail::xerbla("DGESDD", -*info);
        return;
    } else if (lquery) {
        return;
    }
    if (m == 0 || n == 0) return;
    const double eps = dlamch('P');
    const double smlnum = std::sqrt(dlamch('S')) / eps;
    const double bignum = 1.0 / smlnum;
    const double anrm = dlange_m(m, n, a, lda);
    if (disnan(anrm)) {
        *info = -4;
        return;
    }
    int iscl = 0;
    blasint ierr;
    if (anrm > 0.0 && anrm < smlnum) {
        iscl = 1;
        dlascl('G', 0, 0, anrm, smlnum, m, n, a, lda, &ierr);
    } else if (anrm > bignum) {
        iscl = 1;
        dlascl('G', 0, 0, anrm, bignum, m, n, a, lda, &ierr);
    }
    double dum[1];
    blasint idum[1];
    if (m >= n) {
        if (m >= mnthr) {
            // Path 3 (JOBZ = 'S', M >> N).
            const blasint ir = 1;
            const blasint ldwrkr = n;
            const blasint itau = ir + ldwrkr * n;
            blasint nwork = itau + n;
            dgeqrf(m, n, a, lda, &WORK(itau), &WORK(nwork), lwork - nwork + 1, &ierr);
            dlacpy('U', n, n, a, lda, &WORK(ir), ldwrkr);
            dlaset('L', n - 1, n - 1, 0.0, 0.0, &WORK(ir + 1), ldwrkr);
            dorgqr(m, n, n, a, lda, &WORK(itau), &WORK(nwork), lwork - nwork + 1, &ierr);
            const blasint ie = itau;
            const blasint itauq = ie + n;
            const blasint itaup = itauq + n;
            nwork = itaup + n;
            dgebrd(n, n, &WORK(ir), ldwrkr, s, &WORK(ie), &WORK(itauq), &WORK(itaup), &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dbdsdc('U', 'I', n, s, &WORK(ie), u, ldu, vt, ldvt, dum, idum, &WORK(nwork), iwork,
                   info);
            dormbr('Q', 'L', 'N', n, n, n, &WORK(ir), ldwrkr, &WORK(itauq), u, ldu, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dormbr('P', 'R', 'T', n, n, n, &WORK(ir), ldwrkr, &WORK(itaup), vt, ldvt, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dlacpy('F', n, n, u, ldu, &WORK(ir), ldwrkr);
            dgemm('N', 'N', m, n, n, 1.0, a, lda, &WORK(ir), ldwrkr, 0.0, u, ldu);
        } else {
            // Path 5 (JOBZ = 'S', M >= N, not much larger).
            const blasint ie = 1;
            const blasint itauq = ie + n;
            const blasint itaup = itauq + n;
            const blasint nwork = itaup + n;
            dgebrd(m, n, a, lda, s, &WORK(ie), &WORK(itauq), &WORK(itaup), &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dlaset('F', m, n, 0.0, 0.0, u, ldu);
            dbdsdc('U', 'I', n, s, &WORK(ie), u, ldu, vt, ldvt, dum, idum, &WORK(nwork), iwork,
                   info);
            dormbr('Q', 'L', 'N', m, n, n, a, lda, &WORK(itauq), u, ldu, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dormbr('P', 'R', 'T', n, n, n, a, lda, &WORK(itaup), vt, ldvt, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
        }
    } else {
        if (n >= mnthr) {
            // Path 3t (JOBZ = 'S', N >> M).
            const blasint il = 1;
            const blasint ldwrkl = m;
            const blasint itau = il + ldwrkl * m;
            blasint nwork = itau + m;
            dgelqf(m, n, a, lda, &WORK(itau), &WORK(nwork), lwork - nwork + 1, &ierr);
            dlacpy('L', m, m, a, lda, &WORK(il), ldwrkl);
            dlaset('U', m - 1, m - 1, 0.0, 0.0, &WORK(il + ldwrkl), ldwrkl);
            dorglq(m, n, m, a, lda, &WORK(itau), &WORK(nwork), lwork - nwork + 1, &ierr);
            const blasint ie = itau;
            const blasint itauq = ie + m;
            const blasint itaup = itauq + m;
            nwork = itaup + m;
            dgebrd(m, m, &WORK(il), ldwrkl, s, &WORK(ie), &WORK(itauq), &WORK(itaup), &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dbdsdc('U', 'I', m, s, &WORK(ie), u, ldu, vt, ldvt, dum, idum, &WORK(nwork), iwork,
                   info);
            dormbr('Q', 'L', 'N', m, m, m, &WORK(il), ldwrkl, &WORK(itauq), u, ldu, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dormbr('P', 'R', 'T', m, m, m, &WORK(il), ldwrkl, &WORK(itaup), vt, ldvt, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dlacpy('F', m, m, vt, ldvt, &WORK(il), ldwrkl);
            dgemm('N', 'N', m, n, m, 1.0, &WORK(il), ldwrkl, a, lda, 0.0, vt, ldvt);
        } else {
            // Path 5t (JOBZ = 'S', N > M, not much larger).
            const blasint ie = 1;
            const blasint itauq = ie + m;
            const blasint itaup = itauq + m;
            const blasint nwork = itaup + m;
            dgebrd(m, n, a, lda, s, &WORK(ie), &WORK(itauq), &WORK(itaup), &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dlaset('F', m, n, 0.0, 0.0, vt, ldvt);
            dbdsdc('L', 'I', m, s, &WORK(ie), u, ldu, vt, ldvt, dum, idum, &WORK(nwork), iwork,
                   info);
            dormbr('Q', 'L', 'N', m, m, n, a, lda, &WORK(itauq), u, ldu, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
            dormbr('P', 'R', 'T', m, n, m, a, lda, &WORK(itaup), vt, ldvt, &WORK(nwork),
                   lwork - nwork + 1, &ierr);
        }
    }
    if (iscl == 1) {
        if (anrm > bignum) dlascl('G', 0, 0, bignum, anrm, minmn, 1, s, minmn, &ierr);
        if (anrm < smlnum) dlascl('G', 0, 0, smlnum, anrm, minmn, 1, s, minmn, &ierr);
    }
    WORK(1) = droundup_lwork(maxwrk);
#undef A
#undef WORK
}

}  // namespace lapack
}  // namespace tnx_ob033
