// The symmetric eigensolver of the PCA of mGTE (gaussian_te_multivariate.cuh: Householder reduction, multisection of
// Sturm counts, inverse iteration, back transformation) on the host, with the same IEEE operations in the same order:
// a reduction of a block of kEigenThreads threads is the partial sum of each thread over its stride (in the order of
// its elements) followed by the tree of strides 128, 64, .., 1; a warp reduction is the FMA chain of each of the 32
// lanes followed by the shuffle tree of offsets 16, 8, .., 1. The module is compiled without contraction
// (-ffp-contract=off), and fma is the correctly rounded std::fma, so the eigenvalues and eigenvectors have the bits of
// the CUDA kernels. Rows, columns and vectors that the kernels compute in parallel are independent here too and run on
// the threads of PyTorch.
#pragma once

#include <ATen/Parallel.h>

#include "histogram_te_host_fpu.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace histogram_te {
namespace eigen_host {

constexpr int kThreads = 256;      // threads of a block of the eigen kernels (kEigenThreads)
constexpr int kPoints = 128;       // points of a multisection round (kEigenPoints)

// block_sum: partial[t] for t < kThreads, then the tree
inline double tree(std::vector<double>& partial) {
    for (int stride = kThreads / 2; stride > 0; stride >>= 1)
        for (int t = 0; t < stride; ++t) partial[t] += partial[t + stride];
    return partial[0];
}

// sum over k in [first, last) of f(k), with thread t taking k = first + t, first + t + kThreads, ...
template <typename F>
inline double block_reduce(int64_t first, int64_t last, const F& f) {
    std::vector<double> partial(kThreads, 0.0);
    for (int t = 0; t < kThreads; ++t) {
        double s = 0.0;
        for (int64_t k = first + t; k < last; k += kThreads) s += f(k);
        partial[t] = s;
    }
    return tree(partial);
}

// eigen_reflect
inline void reflect(double* a, int n, int i, double* v, double* tau, double* d, double* e) {
    const int m = n - i - 1;
    double* col = a + int64_t(i) * n;
    const double ss = block_reduce(i + 2, n, [&](int64_t r) { return col[r] * col[r]; });
    const double alpha = col[i + 1];
    double beta = alpha, t = 0.0;
    if (ss > 0.0) {
        beta = -std::copysign(std::sqrt(alpha * alpha + ss), alpha);
        t = (beta - alpha) / beta;
    }
    const double scale = alpha - beta;
    for (int r = 0; r < m; ++r) {
        const double value = r == 0 ? 1.0 : (t != 0.0 ? col[i + 1 + r] / scale : 0.0);
        v[r] = value;
        if (r > 0) col[i + 1 + r] = value;
    }
    tau[i] = t;
    d[i] = col[i];
    e[i] = beta;
    col[i + 1] = beta;
    if (i == n - 2) d[n - 1] = a[int64_t(n - 1) * n + n - 1];
}

// eigen_symv: one warp for each row
inline void symv(const double* a, int n, int i, const double* v, const double* tau, double* p) {
    const int m = n - i - 1;
    const double t = tau[i];
    histogram_te::parallel_for(0, m, 16, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            double s[32];
            for (int lane = 0; lane < 32; ++lane) {
                double x = 0.0;
                if (t != 0.0) {
                    const double* col = a + int64_t(i + 1 + r) * n + (i + 1);
                    for (int c = lane; c < m; c += 32) x = std::fma(col[c], v[c], x);
                }
                s[lane] = x;
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                for (int lane = 0; lane < offset; ++lane) s[lane] = s[lane] + s[lane + offset];
            p[r] = t * s[0];
        }
    });
}

// eigen_wvector and eigen_update
inline void update(double* a, int n, int i, const double* v, const double* p, const double* tau, double* w) {
    const int m = n - i - 1;
    const double s = block_reduce(0, m, [&](int64_t r) { return p[r] * v[r]; });
    const double k = 0.5 * tau[i] * s;
    for (int r = 0; r < m; ++r) w[r] = p[r] - k * v[r];
    if (tau[i] == 0.0) return;
    histogram_te::parallel_for(0, m, 16, [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
            const double vc = v[c], wc = w[c];
            for (int r = 0; r < m; ++r) {
                double& x = a[int64_t(i + 1 + c) * n + (i + 1 + r)];
                x = x - (v[r] * wc + w[r] * vc);
            }
        }
    });
}

inline int count_below(const double* d, const double* e2, int n, double x, double pivmin) {
    int count = 0;
    double q = d[0] - x;
    if (std::fabs(q) < pivmin) q = -pivmin;
    if (q < 0.0) ++count;
    for (int i = 1; i < n; ++i) {
        q = (d[i] - x) - e2[i - 1] / q;
        if (std::fabs(q) < pivmin) q = -pivmin;
        if (q < 0.0) ++count;
    }
    return count;
}

// eigen_bounds
inline void bounds_of(const double* d, const double* e, int n, double* e2, double* bounds) {
    double lower = d[0], upper = d[0], emax = 0.0, norm = 0.0;
    for (int i = 0; i < n; ++i) {
        const double left = i > 0 ? std::fabs(e[i - 1]) : 0.0, right = i < n - 1 ? std::fabs(e[i]) : 0.0;
        lower = std::fmin(lower, d[i] - left - right);
        upper = std::fmax(upper, d[i] + left + right);
        norm = std::fmax(norm, std::fabs(d[i]) + left + right);
        if (i < n - 1) {
            e2[i] = e[i] * e[i];
            emax = std::fmax(emax, e2[i]);
        }
    }
    const double pivmin = DBL_MIN * std::fmax(1.0, emax);
    const double widen = 2.0 * DBL_EPSILON * std::fmax(std::fabs(lower), std::fabs(upper)) * n + 2.0 * pivmin;
    bounds[0] = lower - widen;
    bounds[1] = upper + widen;
    bounds[2] = pivmin;
    bounds[3] = norm;
}

// eigen_values: eigenvalue index of the tridiagonal by multisection
inline double eigenvalue(const double* d, const double* e2, const double* bounds, int n, int index) {
    const double pivmin = bounds[2];
    double low = bounds[0], high = bounds[1];
    double points[kPoints];
    int state[kPoints];
    for (int round = 0; round < 4096; ++round) {
        const double lo = low, hi = high;
        for (int l = 0; l < kPoints; ++l) {
            const double x = lo + (hi - lo) * (double(l + 1) / double(kPoints + 1));
            int status = 0;
            if (x > lo && x < hi) status = count_below(d, e2, n, x, pivmin) > index ? 2 : 1;
            points[l] = x;
            state[l] = status;
        }
        int first_up = -1, last_below = -1, inside = 0;
        for (int l = 0; l < kPoints; ++l) {
            inside |= state[l];
            if (state[l] == 2) {
                first_up = l;
                break;
            }
            if (state[l] == 1) last_below = l;
        }
        const bool done = inside == 0;
        if (first_up >= 0) high = points[first_up];
        if (last_below >= 0) low = points[last_below];
        if (done) break;
    }
    return 0.5 * (low + high);
}

// eigen_vectors: the cluster that starts at j0
inline void cluster_vectors(const double* d, const double* e, const double* bounds, const double* values, int n,
                            int count, int j0, double* z) {
    const double norm = bounds[3];
    const double ortol = 1e-3 * norm;         // the cluster threshold of LAPACK dstein, as on the device
    int cluster_end = j0 + 1;
    while (cluster_end < count && values[cluster_end] - values[cluster_end - 1] <= ortol) ++cluster_end;
    if (norm == 0.0) {
        // the zero matrix: every eigenvalue is 0 and no direction has any variance; the vectors are 0
        for (int j = j0; j < cluster_end; ++j)
            for (int k = 0; k < n; ++k) z[int64_t(j) * n + k] = 0.0;
        return;
    }
    std::vector<double> dl(n), dd(n), du(n), du2(n), pivot(n);
    const double eps = DBL_EPSILON;
    double previous = 0.0;
    for (int j = j0; j < cluster_end; ++j) {
        double* x = z + int64_t(j) * n;
        double value = values[j];
        if (j > j0 && value - previous < 10.0 * eps * std::fabs(value)) value = previous + 10.0 * eps * std::fabs(previous);
        previous = value;
        for (int k = 0; k < n; ++k) {
            uint64_t h = (uint64_t(j) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(k) * 0xD1B54A32D192ED03ull);
            h ^= h >> 31;
            h *= 0x94D049BB133111EBull;
            h ^= h >> 29;
            x[k] = double(int64_t(h >> 11) - (int64_t(1) << 52)) / double(int64_t(1) << 52);
        }
        for (int i = 0; i < n; ++i) {
            dd[i] = d[i] - value;
            if (i < n - 1) dl[i] = du[i] = e[i];
            if (i < n - 2) du2[i] = 0.0;
            pivot[i] = 0.0;
        }
        for (int i = 0; i < n - 1; ++i) {
            if (std::fabs(dd[i]) >= std::fabs(dl[i])) {
                if (dd[i] != 0.0) {
                    const double fact = dl[i] / dd[i];
                    dl[i] = fact;
                    dd[i + 1] = dd[i + 1] - fact * du[i];
                }
            } else {
                const double fact = dd[i] / dl[i];
                dd[i] = dl[i];
                dl[i] = fact;
                const double temp = du[i];
                du[i] = dd[i + 1];
                dd[i + 1] = temp - fact * dd[i + 1];
                if (i < n - 2) {
                    du2[i] = du[i + 1];
                    du[i + 1] = -fact * du[i + 1];
                }
                pivot[i] = 1.0;
            }
        }
        const double tiny = eps * norm > 0.0 ? eps * norm : DBL_MIN;
        for (int i = 0; i < n; ++i)
            if (std::fabs(dd[i]) < tiny) dd[i] = dd[i] < 0.0 ? -tiny : tiny;
        // each iteration: the solve, the reorthogonalization against the earlier vectors of the cluster (modified
        // Gram-Schmidt in their order), the normalization (the order of dstein, as on the device)
        for (int iteration = 0; iteration < 5; ++iteration) {
            for (int i = 0; i < n - 1; ++i) {
                if (pivot[i] == 0.0) {
                    x[i + 1] = x[i + 1] - dl[i] * x[i];
                } else {
                    const double temp = x[i];
                    x[i] = x[i + 1];
                    x[i + 1] = temp - dl[i] * x[i];
                }
            }
            x[n - 1] = x[n - 1] / dd[n - 1];
            if (n > 1) x[n - 2] = (x[n - 2] - du[n - 2] * x[n - 1]) / dd[n - 2];
            for (int i = n - 3; i >= 0; --i) x[i] = (x[i] - du[i] * x[i + 1] - du2[i] * x[i + 2]) / dd[i];
            for (int other = j0; other < j; ++other) {
                const double* y = z + int64_t(other) * n;
                const double dot = block_reduce(0, n, [&](int64_t k) { return x[k] * y[k]; });
                for (int k = 0; k < n; ++k) x[k] = x[k] - dot * y[k];
            }
            const double s = std::sqrt(block_reduce(0, n, [&](int64_t k) { return x[k] * x[k]; }));
            for (int k = 0; k < n; ++k) x[k] = x[k] / s;
        }
    }
}

// eigen_back: vector t of the matrix from the tridiagonal one, unit norm, the component of the largest magnitude
// positive
inline void back(const double* a, const double* tau, const double* z, int n, int t, double* out) {
    double* y = out + int64_t(t) * n;
    for (int k = 0; k < n; ++k) y[k] = z[int64_t(t) * n + k];
    for (int i = n - 2; i >= 0; --i) {
        const double h = tau[i];
        if (h == 0.0) continue;
        const double* col = a + int64_t(i) * n;
        const double s = block_reduce(i + 1, n, [&](int64_t k) { return (k == i + 1 ? 1.0 : col[k]) * y[k]; });
        const double f = h * s;
        for (int k = i + 1; k < n; ++k) y[k] = y[k] - f * (k == i + 1 ? 1.0 : col[k]);
    }
    const double s = std::sqrt(block_reduce(0, n, [&](int64_t k) { return y[k] * y[k]; }));
    if (!(s > 0.0)) {                             // a zero vector (the zero matrix) stays 0
        for (int k = 0; k < n; ++k) y[k] = 0.0;
        return;
    }
    std::vector<double> best(kThreads, -1.0);
    std::vector<int> best_index(kThreads, n);
    for (int th = 0; th < kThreads; ++th)
        for (int k = th; k < n; k += kThreads)
            if (std::fabs(y[k]) > best[th]) {
                best[th] = std::fabs(y[k]);
                best_index[th] = k;
            }
    for (int stride = kThreads / 2; stride > 0; stride >>= 1)
        for (int th = 0; th < stride; ++th) {
            const double other = best[th + stride];
            const int other_index = best_index[th + stride];
            if (other > best[th] || (other == best[th] && other_index < best_index[th])) {
                best[th] = other;
                best_index[th] = other_index;
            }
        }
    // never an index past the vector
    const int largest = best_index[0] < n ? best_index[0] : 0;
    const bool negative = y[largest] < 0.0;
    for (int k = 0; k < n; ++k) {
        const double value = y[k] / s;
        y[k] = negative ? -value : value;
    }
}

// multivariate_symmetric_eigen: the `count` largest eigenvalues of the symmetric n x n matrix a (column-major, both
// triangles; destroyed) in ascending order and their unit eigenvectors (vector t at vectors + t n).
// A matrix whose largest magnitude lies outside [2^-400, 2^400] is scaled by the even power of two 2^s that brings it
// into [0.25, 1) before the reduction and its eigenvalues by 2^-s after (exact), as on the device; any other matrix
// keeps every operation.
inline void symmetric_eigen(double* a, int n, int count, double* values, double* vectors) {
    std::vector<double> d(n), e(std::max(n, 1), 0.0), tau(std::max(n, 1), 0.0), v(n), p(n), w(n), e2(std::max(n, 1)),
        bounds(4);
    double largest = 0.0;
    for (int64_t i = 0; i < int64_t(n) * n; ++i) largest = std::fmax(largest, std::fabs(a[i]));
    int shift = 0;
    if (largest > 0.0 && (largest < 0x1p-400 || largest > 0x1p400)) {
        int exponent = 0;
        std::frexp(largest, &exponent);
        shift = -exponent;
        shift -= shift & 1;                               // even
        for (int64_t i = 0; i < int64_t(n) * n; ++i) a[i] = std::ldexp(a[i], shift);
    }
    if (n == 1) d[0] = a[0];
    for (int i = 0; i + 1 < n; ++i) {
        reflect(a, n, i, v.data(), tau.data(), d.data(), e.data());
        symv(a, n, i, v.data(), tau.data(), p.data());
        update(a, n, i, v.data(), p.data(), tau.data(), w.data());
    }
    bounds_of(d.data(), e.data(), n, e2.data(), bounds.data());
    histogram_te::parallel_for(0, count, 1, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) values[t] = eigenvalue(d.data(), e2.data(), bounds.data(), n, int(n - count + t));
    });
    std::vector<double> z(size_t(count) * n);
    std::vector<int> starts;
    const double ortol = 1e-3 * bounds[3];
    for (int j = 0; j < count; ++j)
        if (j == 0 || values[j] - values[j - 1] > ortol) starts.push_back(j);
    histogram_te::parallel_for(0, int64_t(starts.size()), 1, [&](int64_t s0, int64_t s1) {
        for (int64_t s = s0; s < s1; ++s)
            cluster_vectors(d.data(), e.data(), bounds.data(), values, n, count, starts[s], z.data());
    });
    histogram_te::parallel_for(0, count, 1, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) back(a, tau.data(), z.data(), n, int(t), vectors);
    });
    if (shift != 0)
        for (int t = 0; t < count; ++t) values[t] = std::ldexp(values[t], -shift);
}

}  // namespace eigen_host
}  // namespace histogram_te
