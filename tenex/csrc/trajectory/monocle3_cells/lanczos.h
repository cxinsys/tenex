// The eigenvectors of the largest eigenvalues of a sparse symmetric matrix by a thick-restart Lanczos method with full
// reorthogonalisation (K. Wu and H. Simon, SIAM J. Matrix Anal. Appl. 22 (2000) 602-616), for the spectral start of the
// CUDA path of the UMAP step. The method is written once over a set of operations (Ops) that the device
// (monocle3_cells_cuda.cu) and the host (lanczos_host.cpp) implement with the same arithmetic: every value is formed in
// a fixed order (a row of a product in column order; a dot product over fixed blocks of rows, a fixed reduction tree in
// each block, then the blocks in order), so the two give the same bits and the start does not depend on where the
// memory plan runs it.
//
// Ops: spmv(j) sets w = A v_j; dots(count, h) sets h = V[:, 0..count)^T w; subtract(h, count) sets w -= V[:, 0..count) h;
// norm_w() returns ||w||; scale_w_into(column, factor) sets v_column = w factor; start(x) sets w = x;
// combine(S, m, l) sets the scratch columns 0..l) to V[:, 0..m) S; keep(kept, from) sets V[:, 0..kept) to the scratch
// columns and v_kept to v_from; result(count, out) copies the scratch columns 0..count) to the host (n x count,
// column-major).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace tnx_traj::mcells::lanczos {

constexpr int kBlockRows = 4096;      // the rows of a block of the dot products
constexpr int kBlockLanes = 256;      // the lanes of a block (a lane sums every 256th row of the block)

// The eigenpairs of a small symmetric matrix by cyclic Jacobi rotations in a fixed order: values in decreasing order,
// vectors as the columns of the m x m column-major result in that order.
inline void small_eigen(const std::vector<double>& h, int m, std::vector<double>* values, std::vector<double>* vectors) {
    std::vector<double> a(h), v(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < m; ++i) v[static_cast<size_t>(i) * m + i] = 1.0;
    auto A = [&](int r, int c) -> double& { return a[static_cast<size_t>(c) * m + r]; };
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int c = 0; c < m; ++c)
            for (int r = 0; r < m; ++r)
                if (r != c) off += A(r, c) * A(r, c);
        if (off < 1e-30) break;
        for (int p = 0; p < m - 1; ++p)
            for (int q = p + 1; q < m; ++q) {
                const double apq = A(p, q);
                if (apq == 0.0) continue;
                const double theta = (A(q, q) - A(p, p)) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < m; ++k) {
                    const double akp = A(k, p), akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < m; ++k) {
                    const double apk = A(p, k), aqk = A(q, k);
                    A(p, k) = c * apk - s * aqk;
                    A(q, k) = s * apk + c * aqk;
                }
                for (int k = 0; k < m; ++k) {
                    const double vkp = v[static_cast<size_t>(p) * m + k], vkq = v[static_cast<size_t>(q) * m + k];
                    v[static_cast<size_t>(p) * m + k] = c * vkp - s * vkq;
                    v[static_cast<size_t>(q) * m + k] = s * vkp + c * vkq;
                }
            }
    }
    std::vector<int> order(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return A(x, x) > A(y, y); });
    values->resize(static_cast<size_t>(m));
    vectors->resize(static_cast<size_t>(m) * m);
    for (int i = 0; i < m; ++i) {
        const int o = order[static_cast<size_t>(i)];
        (*values)[static_cast<size_t>(i)] = A(o, o);
        for (int r = 0; r < m; ++r)
            (*vectors)[static_cast<size_t>(i) * m + r] = v[static_cast<size_t>(o) * m + r];
    }
}

// The start vector: a fixed pseudo-random sequence (xorshift64) of values in [-0.5, 0.5).
inline std::vector<double> start_vector(int64_t n) {
    std::vector<double> start(static_cast<size_t>(n));
    uint64_t s = 0x2545F4914F6CDD1DULL;
    for (int64_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        start[static_cast<size_t>(i)] = static_cast<double>(s >> 11) * 0x1p-53 - 0.5;
    }
    return start;
}

// The `wanted` eigenpairs of the largest eigenvalues (vectors n x wanted column-major, values decreasing) with a basis
// of m vectors (the operations hold m + 1 columns); false without convergence within max_restarts or at an invariant
// subspace (the caller then uses another solver).
template <class Ops>
bool largest_eigenpairs(Ops& ops, int64_t n, int m, int wanted, double tolerance, int max_restarts,
                        std::vector<double>* vectors, std::vector<double>* values) {
    if (m <= wanted || m > 64) return false;
    ops.start(start_vector(n));
    {
        const double norm = ops.norm_w();
        if (!(norm > 0.0) || !std::isfinite(norm)) return false;
        ops.scale_w_into(0, 1.0 / norm);
    }
    std::vector<double> H(static_cast<size_t>(m) * m, 0.0), h, h2, theta, S;
    int kept = 0;
    double beta = 0.0;
    const double eps23 = std::pow(std::numeric_limits<double>::epsilon(), 2.0 / 3.0);
    for (int restart = 0; restart <= max_restarts; ++restart) {
        for (int j = kept; j < m; ++j) {
            ops.spmv(j);
            ops.dots(j + 1, &h);
            ops.subtract(h, j + 1);
            ops.dots(j + 1, &h2);
            ops.subtract(h2, j + 1);
            for (int i = 0; i <= j; ++i) {
                const double value = h[static_cast<size_t>(i)] + h2[static_cast<size_t>(i)];
                H[static_cast<size_t>(j) * m + i] = value;
                H[static_cast<size_t>(i) * m + j] = value;
            }
            beta = ops.norm_w();
            if (!(beta > 0.0) || !std::isfinite(beta)) return false;
            ops.scale_w_into(j + 1, 1.0 / beta);
        }
        small_eigen(H, m, &theta, &S);
        bool converged = true;
        for (int i = 0; i < wanted; ++i) {
            const double residual = std::fabs(beta * S[static_cast<size_t>(i) * m + (m - 1)]);
            if (!(residual < tolerance * std::max(std::fabs(theta[static_cast<size_t>(i)]), eps23))) converged = false;
        }
        if (converged) {
            ops.combine(S, m, wanted);
            ops.result(wanted, vectors);
            values->assign(theta.begin(), theta.begin() + wanted);
            return true;
        }
        if (restart == max_restarts) break;
        // thick restart: the leading Ritz vectors, then the residual direction (column m)
        kept = std::min(m - 2, wanted + (m - wanted) / 2);
        ops.combine(S, m, kept);
        ops.keep(kept, m);
        std::fill(H.begin(), H.end(), 0.0);
        for (int i = 0; i < kept; ++i) {
            H[static_cast<size_t>(i) * m + i] = theta[static_cast<size_t>(i)];
            const double arrow = beta * S[static_cast<size_t>(i) * m + (m - 1)];
            H[static_cast<size_t>(kept) * m + i] = arrow;
            H[static_cast<size_t>(i) * m + kept] = arrow;
        }
    }
    return false;
}

// The host operations (lanczos_host.cpp): A in CSR (row_ptr n + 1), on up to `threads` threads (the same bits).
bool largest_eigenpairs_host(const int64_t* row_ptr, const int32_t* col, const double* val, int64_t n, int m,
                             int wanted, double tolerance, int max_restarts, int64_t threads,
                             std::vector<double>* vectors, std::vector<double>* values);

}  // namespace tnx_traj::mcells::lanczos
