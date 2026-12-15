/*
 * Host parts of the Lanczos spectral norm of network deconvolution, shared by the CUDA module
 * (network_deconvolution.cu) and the CPU module (network_deconvolution_cpu.cpp), so that both evaluate the same
 * operations: the start vector, the block size and row chunks that fix the order of the sums, and the largest
 * singular pair of the bidiagonal matrix. Compiled without contraction (-ffp-contract=off) in both modules.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define TNX_ND_HD __host__ __device__
#else
#define TNX_ND_HD
#endif

namespace tnx_nd {

// Partial sums of a dot product or a row product: kLanczosThreads strided accumulators added by a halving tree;
// column products: chunks of kLanczosChunkRows rows, the chunks added in order.
constexpr int kLanczosThreads = 256;
constexpr int64_t kLanczosChunkRows = 256;

// Start vector of the Lanczos process, entries in [0.5, 1.5): positive, so it overlaps the Perron vector of a
// nonnegative matrix, and generic otherwise.
TNX_ND_HD inline double start_value(int64_t i) {
    uint64_t z = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return 0.5 + static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------------------------------------------------------
// Largest singular value of the k x k upper bidiagonal B (diagonal a, superdiagonal b) and the last component of
// its left singular vector, from T = B B^T (symmetric tridiagonal), in float64 on the host.
// ---------------------------------------------------------------------------------------------------------------

// Number of eigenvalues of T below x (Sturm sequence of the LDL^T factorization).
inline int count_below(const std::vector<double>& d, const std::vector<double>& e2, double x) {
    int count = 0;
    double q = 1.0;
    const double tiny = std::numeric_limits<double>::min();
    for (size_t i = 0; i < d.size(); ++i) {
        q = d[i] - x - (i > 0 ? e2[i - 1] / q : 0.0);
        if (q == 0.0) q = -tiny;
        if (q < 0.0) ++count;
    }
    return count;
}

inline std::tuple<double, double> top_singular_pair(const std::vector<double>& a, const std::vector<double>& b) {
    const size_t k = a.size();
    std::vector<double> d(k), e(k > 0 ? k - 1 : 0), e2(e.size());
    for (size_t i = 0; i < k; ++i) d[i] = a[i] * a[i] + (i + 1 < k ? b[i] * b[i] : 0.0);
    for (size_t i = 0; i + 1 < k; ++i) {
        e[i] = a[i + 1] * b[i];
        e2[i] = e[i] * e[i];
    }
    // Gershgorin bounds, then bisection to the largest eigenvalue.
    double lo = 0.0, hi = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const double r = (i > 0 ? std::fabs(e[i - 1]) : 0.0) + (i + 1 < k ? std::fabs(e[i]) : 0.0);
        hi = std::max(hi, d[i] + r);
    }
    if (hi == 0.0) return {0.0, 0.0};
    hi *= 1.0 + 4.0 * std::numeric_limits<double>::epsilon();
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        if (count_below(d, e2, mid) == static_cast<int>(k)) hi = mid; else lo = mid;
    }
    const double lambda = hi;
    // Eigenvector by inverse iteration: (T - shift I) x = rhs, tridiagonal elimination with partial pivoting.
    const double shift = lambda * (1.0 + 2.0 * std::numeric_limits<double>::epsilon());
    std::vector<double> x(k, 1.0);
    const double floor_pivot = std::numeric_limits<double>::epsilon() * hi;
    for (int iteration = 0; iteration < 3; ++iteration) {
        // Rows: sub (l), diag (m), super (u), second super (u2) after pivoting.
        std::vector<double> l(k, 0.0), m(k), u(k, 0.0), u2(k, 0.0), rhs = x;
        for (size_t i = 0; i < k; ++i) {
            m[i] = d[i] - shift;
            if (i + 1 < k) u[i] = e[i];
            if (i > 0) l[i] = e[i - 1];
        }
        for (size_t i = 0; i + 1 < k; ++i) {
            if (std::fabs(l[i + 1]) > std::fabs(m[i])) {
                std::swap(m[i], l[i + 1]);
                std::swap(u[i], m[i + 1]);
                std::swap(u2[i], u[i + 1]);
                std::swap(rhs[i], rhs[i + 1]);
            }
            if (m[i] == 0.0) m[i] = floor_pivot;
            const double f = l[i + 1] / m[i];
            m[i + 1] -= f * u[i];
            u[i + 1] -= f * u2[i];
            rhs[i + 1] -= f * rhs[i];
        }
        if (m[k - 1] == 0.0) m[k - 1] = floor_pivot;
        for (size_t ii = k; ii-- > 0;) {
            double s = rhs[ii];
            if (ii + 1 < k) s -= u[ii] * x[ii + 1];
            if (ii + 2 < k) s -= u2[ii] * x[ii + 2];
            x[ii] = s / m[ii];
        }
        double norm = 0.0;
        for (double value : x) norm += value * value;
        norm = std::sqrt(norm);
        if (!(norm > 0.0) || !std::isfinite(norm)) break;
        for (double& value : x) value /= norm;
    }
    return {std::sqrt(lambda), std::fabs(x[k - 1])};
}

// Largest singular value of G when alpha_j = 0 at step j > 0 of the Lanczos process. Then
// G v_j = beta_{j-1} u_{j-1}: the span of v_0 .. v_j is invariant under G^T G, and G acts on it as the
// j x (j + 1) bidiagonal matrix with the diagonal alpha_0 .. alpha_{j-1} and the superdiagonal
// beta_0 .. beta_{j-1}. Its singular values are those of the square bidiagonal matrix that has the zero alpha_j
// as its last diagonal entry, so a holds alpha_0 .. alpha_j and b holds beta_0 .. beta_{j-1}.
inline double invariant_subspace_norm(const std::vector<double>& a, const std::vector<double>& b) {
    return std::get<0>(top_singular_pair(a, b));
}

}  // namespace tnx_nd
