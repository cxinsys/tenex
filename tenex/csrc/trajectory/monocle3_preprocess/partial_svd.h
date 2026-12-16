// The truncated SVD of preprocess_cds: the leading k singular triplets of an m x n matrix A (cells x kept genes),
// centered and scaled implicitly, Ac = (A - 1 c^T) diag(1/s), by the augmented implicitly restarted Lanczos
// bidiagonalisation of J. Baglama and L. Reichel, "Augmented implicitly restarted Lanczos bidiagonalization methods",
// SIAM J. Sci. Comput. 27 (2005) 19-42, with full reorthogonalisation of both bases and thick restarts.
//
// Method. With a working dimension w > k, one sweep extends the bidiagonalisation
//     Ac P = Q B,   Ac^T Q = P B^T + r e_w^T
// (P: n x w and Q: m x w orthonormal, B: w x w upper bidiagonal after a restart's leading block) by Lanczos steps,
// each new vector made orthogonal to all earlier ones by one classical Gram-Schmidt pass. The SVD B = U_B S V_B^T
// gives the Ritz triplets; the residual of triplet q is |r| U_B(w - 1, q). A triplet is accepted when its residual
// is below tol times the largest Ritz value and its value moved by less than movement_tolerance (relative) since the last sweep;
// the method stops when k triplets are accepted or the last diagonal entry of the sweep vanished. Otherwise the next
// sweep keeps kk Ritz vectors (at least k plus the accepted ones, at most w - 3): P <- [P V_B(:, 0:kk), r / |r|],
// Q <- Q U_B(:, 0:kk), B <- [diag(S(0:kk)) | residuals]. A vector of norm below eta = (2^-52)^(4/5) is a breakdown:
// it is replaced by a random direction orthogonal to the basis (and its coupling set to 0). After the last allowed
// sweep the bases already hold the restarted vectors while the Ritz data are those of the last sweep, and the
// results are formed from both as they are (as the reference does).
//
// The driver below holds the control flow, the projected matrix, its SVD (DGESDD of OpenBLAS 0.3.33 with a
// workspace of 7 w (w + 1), so w is at most kLargestWorkingDimension) and the random draws; the vector operations are those of an Ops object (the host
// operations reproduce the arithmetic of the reference, the CUDA operations run on a GPU):
//   load_p(j, v), load_q(j, v), load_r(v)        host values into P_j, Q_j, r
//   norm_p(j), norm_q(j), norm_r()               Euclidean norms
//   scale_p(j, s), scale_q(j, s), scale_r(s)     x <- x s
//   left(jp, jq)                                 Q_jq <- Ac P_jp
//   right(jq)                                    r <- Ac^T Q_jq
//   axpy_r(a, jp)                                r <- a P_jp + r (one fused operation per element on the host)
//   axpy_q(a, src, dst)                          Q_dst <- a Q_src + Q_dst
//   orth_q(cols, j)                              Q_j <- Q_j - Q(:, 0:cols) (Q(:, 0:cols)^T Q_j)
//   orth_r(cols)                                 r <- r - P(:, 0:cols) (P(:, 0:cols)^T r)
//   p_from_r(j, s)                               P_j <- r s
//   restart(kk, vt, u)                           P(:, 0:kk) <- P V_B(:, 0:kk), P_kk <- r, Q(:, 0:kk) <- Q U_B(:, 0:kk)
//   finish(k, vt, u, U, V)                       U <- Q U_B(:, 0:k) (m x k), V <- P V_B(:, 0:k) (n x k), column-major
// (vt: V_B^T, w x w; u: U_B, w x w; both column-major.)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../common/host_loops.h"
#include "../common/traj_common.h"
#include "../reference_rng/reference_rng.h"

namespace tnx_traj::mprep {

constexpr double kBreakdown = 0x1.51cb453b95363p-42;   // (2^-52)^(4/5)

// The messages of the truncated SVD (shared by its sparse and dense forms).
inline constexpr const char* kZeroStartMessage =
    "the truncated SVD cannot start: the matrix maps its random start vector to numerically zero (for example when "
    "every cell has the same values)";
inline constexpr const char* kTinyToleranceWarning =
    "preprocess_cds: the tolerance of the truncated SVD times its largest singular value is smaller than 2^-52, so "
    "the acceptance test of its singular triplets cannot be met to that accuracy";
inline std::string unmet_tolerance_warning(int64_t restarts) {
    return "preprocess_cds: the truncated SVD stopped after " + std::to_string(restarts) +
           " restarts without meeting its tolerance; the components may be inaccurate";
}

// The largest working dimension of the truncated SVD: the workspace of the small SVD of every restart, 7 w (w + 1)
// values, is counted in 32-bit integers.
constexpr int64_t kLargestWorkingDimension = 17514;

struct SvdControl {
    int64_t k = 0;               // triplets
    int64_t w = 0;               // working dimension
    int64_t max_restarts = 1000;
    double tol = 1e-5;           // residual, relative to the largest Ritz value
    double movement_tolerance = 1e-5;   // movement of a Ritz value between sweeps, relative
};

struct SvdOutcome {
    std::vector<double> d;       // k
    std::vector<double> U;       // m x k, column-major
    std::vector<double> V;       // n x k, column-major
    std::vector<double> start;   // n: the start vector (before normalization)
    int64_t restarts = 0;
    int64_t products = 0;
    bool converged = false;
};

// The SVD of the w x w projected matrix b (column-major): singular values sv (w), left vectors u (w x w) and right
// vectors as rows vt (w x w), by DGESDD of OpenBLAS 0.3.33 (JOBZ 'S', workspace 7 w (w + 1)). Returns its INFO.
int projected_svd(int64_t w, const std::vector<double>& b, std::vector<double>* sv, std::vector<double>* u,
                  std::vector<double>* vt);

// n normal draws of the generator (rnorm(n)).
inline std::vector<double> normal_draws(reference_rng::RngState* rng, int64_t n) {
    std::vector<double> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) v[static_cast<size_t>(i)] = 0.0 + 1.0 * rng->norm();
    return v;
}

template <class Ops>
Status lanczos_svd(Ops& ops, int64_t m, int64_t n, const SvdControl& control, reference_rng::RngState* rng,
                   SvdOutcome* out, Diagnostics* diagnostics) {
    const int64_t k = control.k, w = control.w;
    auto fail = [&](Status status, const char* why) {
        if (diagnostics) diagnostics->message = why;
        return status;
    };
    std::vector<double> b(static_cast<size_t>(w * w), 0.0), previous(static_cast<size_t>(w), 0.0);
    std::vector<double> coupling(static_cast<size_t>(w), 0.0), sv, u, vt;
    auto at = [&](int64_t row, int64_t col) -> double& { return b[static_cast<size_t>(row + col * w)]; };

    out->start = normal_draws(rng, n);
    ops.load_p(0, out->start.data());
    const double start_norm = ops.norm_p(0);
    if (start_norm < kBreakdown) return fail(Status::reference_error, kZeroStartMessage);
    ops.scale_p(0, 1.0 / start_norm);

    int64_t kept = 0, restarts = 0, products = 0;
    bool converged = false;
    for (;;) {
        throw_if_stopped();
        const int64_t first = restarts == 0 ? 0 : kept;
        ops.left(first, first);
        ++products;
        if (restarts > 0) ops.orth_q(first, first);
        double alpha = ops.norm_q(first);
        if (alpha < kBreakdown && first == 0) return fail(Status::reference_error, kZeroStartMessage);
        ops.scale_q(first, 1.0 / alpha);
        for (int64_t j = first; j < w; ++j) {
            ops.right(j);
            ++products;
            ops.axpy_r(-alpha, j);
            ops.orth_r(j + 1);
            if (j + 1 == w) {
                at(w - 1, w - 1) = alpha;
                break;
            }
            double beta = ops.norm_r();
            if (beta < kBreakdown) {
                // a breakdown on the right: a random direction orthogonal to P(:, 0:j+1)
                const std::vector<double> draw = normal_draws(rng, n);
                ops.load_r(draw.data());
                ops.orth_r(j + 1);
                ops.p_from_r(j + 1, 1.0 / ops.norm_r());
                beta = 0.0;
            } else {
                ops.p_from_r(j + 1, 1.0 / beta);
            }
            at(j, j) = alpha;
            at(j, j + 1) = beta;
            ops.left(j + 1, j + 1);
            ++products;
            ops.axpy_q(-beta, j, j + 1);
            ops.orth_q(j + 1, j + 1);
            alpha = ops.norm_q(j + 1);
            if (alpha < kBreakdown) {
                // a breakdown on the left: a random direction orthogonal to Q(:, 0:j+1)
                const std::vector<double> draw = normal_draws(rng, m);
                ops.load_q(j + 1, draw.data());
                ops.orth_q(j + 1, j + 1);
                ops.scale_q(j + 1, 1.0 / ops.norm_q(j + 1));
                alpha = 0.0;
            } else {
                ops.scale_q(j + 1, 1.0 / alpha);
            }
        }
        const double closing = alpha;
        double residual = ops.norm_r();
        ops.scale_r(1.0 / residual);
        if (residual < kBreakdown) residual = 0.0;
        const int info = projected_svd(w, b, &sv, &u, &vt);
        if (info != 0) return fail(Status::numerical_failure, "the projected matrix of the truncated SVD is not finite");
        double largest = 0.0;
        for (int64_t q = 0; q < w; ++q)
            if (sv[static_cast<size_t>(q)] > largest) largest = sv[static_cast<size_t>(q)];
        const double bound = control.tol * largest;
        int64_t accepted = 0;
        for (int64_t q = 0; q < w; ++q) {
            const double value = sv[static_cast<size_t>(q)];
            const double moved = std::fabs(previous[static_cast<size_t>(q)] - value) / value;
            const double rho = residual * u[static_cast<size_t>((w - 1) + q * w)];
            coupling[static_cast<size_t>(q)] = rho;
            if (std::fabs(rho) < bound && moved < control.movement_tolerance) ++accepted;
        }
        if (accepted >= k || closing == 0.0) {
            ++restarts;
            converged = true;
            break;
        }
        kept = std::max(kept, k + accepted);
        if (kept > w - 3) kept = w - 3;
        if (kept < 1) kept = 1;
        previous = sv;
        ops.restart(kept, vt.data(), u.data());
        std::fill(b.begin(), b.end(), 0.0);
        for (int64_t q = 0; q < kept; ++q) {
            at(q, q) = sv[static_cast<size_t>(q)];
            at(q, kept) = coupling[static_cast<size_t>(q)];
        }
        ++restarts;
        if (restarts >= control.max_restarts) break;
    }
    out->d.assign(sv.begin(), sv.begin() + k);
    out->U.assign(static_cast<size_t>(m * k), 0.0);
    out->V.assign(static_cast<size_t>(n * k), 0.0);
    ops.finish(k, vt.data(), u.data(), out->U.data(), out->V.data());
    out->restarts = restarts;
    out->products = products;
    out->converged = converged;
    if (diagnostics) {
        if (control.tol * out->d[0] < 0x1p-52) diagnostics->warnings.push_back(kTinyToleranceWarning);
        if (!converged) diagnostics->warnings.push_back(unmet_tolerance_warning(control.max_restarts));
    }
    return Status::ok;
}

}  // namespace tnx_traj::mprep
