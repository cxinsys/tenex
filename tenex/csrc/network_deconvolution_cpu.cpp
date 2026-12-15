/*
 * Network deconvolution on the CPU (tenex.inference.nd): the Lanczos spectral norm.
 *
 * spectral_norm_lanczos evaluates the operations of the CUDA function of the same name
 * (network_deconvolution.cu) in the same order: every row product and dot product is the sum of 256 strided
 * fused multiply-add chains added by the same halving tree, every column product the sum of 256-row chunks in
 * order, and the Ritz values come from the shared host code of network_deconvolution_lanczos.h. The value is
 * therefore the same bits on every CPU, with any number of threads, and on every GPU. Compiled without
 * contraction; std::fma is correctly rounded on every host.
 */
#include <torch/extension.h>
#include <ATen/Parallel.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include "network_deconvolution_lanczos.h"

namespace {

constexpr int kThreads = tnx_nd::kLanczosThreads;
constexpr int64_t kChunkRows = tnx_nd::kLanczosChunkRows;

// The halving tree of block_sum (CUDA) over the kThreads partial sums.
double tree_sum(std::array<double, kThreads>& s) {
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        for (int t = 0; t < w; ++t) s[t] = s[t] + s[t + w];
    }
    return s[0];
}

// y(i) = sum_j G(i, j) x(j), G = M without its diagonal.
void rows_product(const float* m, const double* x, double* y, int64_t n) {
    at::parallel_for(0, n, 16, [&](int64_t begin, int64_t end) {
        std::array<double, kThreads> acc;
        for (int64_t i = begin; i < end; ++i) {
            acc.fill(0.0);
            const float* row = m + i * n;
            for (int64_t j = 0; j < n; ++j) {
                if (j != i) acc[j % kThreads] = std::fma(static_cast<double>(row[j]), x[j], acc[j % kThreads]);
            }
            y[i] = tree_sum(acc);
        }
    });
}

// z(j) = sum_i G(i, j) y(i): chunks of kChunkRows rows, then the chunks in order.
void columns_product(const float* m, const double* y, double* z, double* partial, int64_t n) {
    const int64_t chunks = (n + kChunkRows - 1) / kChunkRows;
    at::parallel_for(0, chunks, 1, [&](int64_t begin, int64_t end) {
        for (int64_t c = begin; c < end; ++c) {
            double* p = partial + c * n;
            for (int64_t j = 0; j < n; ++j) p[j] = 0.0;
            const int64_t r1 = std::min(n, (c + 1) * kChunkRows);
            for (int64_t i = c * kChunkRows; i < r1; ++i) {
                const float* row = m + i * n;
                const double yi = y[i];
                for (int64_t j = 0; j < n; ++j) {
                    if (j != i) p[j] = std::fma(static_cast<double>(row[j]), yi, p[j]);
                }
            }
        }
    });
    at::parallel_for(0, n, 4096, [&](int64_t begin, int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            double acc = 0.0;
            for (int64_t c = 0; c < chunks; ++c) acc = acc + partial[c * n + j];
            z[j] = acc;
        }
    });
}

double dot(const double* a, const double* b, int64_t n) {
    std::array<double, kThreads> acc;
    acc.fill(0.0);
    for (int64_t i = 0; i < n; ++i) acc[i % kThreads] = std::fma(a[i], b[i], acc[i % kThreads]);
    return tree_sum(acc);
}

double norm(const double* x, int64_t n) {
    return std::sqrt(dot(x, x, n));
}

// Two Gram-Schmidt passes against basis rows 0 .. count - 1 (dots_kernel, then subtract_projection_kernel).
void orthogonalize(double* x, const double* basis, int count, int64_t n, std::vector<double>& h) {
    if (count <= 0) return;
    for (int pass = 0; pass < 2; ++pass) {
        at::parallel_for(0, count, 1, [&](int64_t begin, int64_t end) {
            for (int64_t c = begin; c < end; ++c) h[c] = dot(basis + c * n, x, n);
        });
        at::parallel_for(0, n, 4096, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                double p = 0.0;
                for (int c = 0; c < count; ++c) p = std::fma(h[c], basis[static_cast<int64_t>(c) * n + i], p);
                x[i] = x[i] - p;
            }
        });
    }
}

void axpy(double* w, const double* other, double coefficient, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const double product = coefficient * other[i];
        w[i] = w[i] - product;
    }
}

void scale(const double* w, double* out, double factor, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = w[i] * factor;
}

}  // namespace

// Largest singular value of G (the float32 row-major CPU matrix M without its diagonal): the Lanczos process of
// the CUDA module, the same stopping rule. Returns (theta, steps, relative residual).
std::tuple<double, int64_t, double> spectral_norm_lanczos(const at::Tensor& M, double tol, int64_t max_steps) {
    TORCH_CHECK(!M.is_cuda() && M.scalar_type() == at::kFloat && M.dim() == 2 && M.size(0) == M.size(1),
                "M must be a square float32 CPU matrix");
    TORCH_CHECK(M.is_contiguous(), "M must be row-major contiguous");
    TORCH_CHECK(tol > 0.0, "tol must be positive");
    const int64_t n = M.size(0);
    if (n == 0) return {0.0, 0, 0.0};
    const int64_t steps_cap = std::max<int64_t>(1, std::min<int64_t>(max_steps, n));
    const int64_t chunks = (n + kChunkRows - 1) / kChunkRows;
    std::vector<double> V((steps_cap + 1) * n), U(steps_cap * n), w(n), h(steps_cap + 1), partial(chunks * n);
    const float* m = M.data_ptr<float>();
    double* v_all = V.data();
    double* u_all = U.data();
    for (int64_t i = 0; i < n; ++i) v_all[i] = tnx_nd::start_value(i);
    {
        const double nv = norm(v_all, n);
        scale(v_all, v_all, 1.0 / nv, n);
    }
    std::vector<double> alpha, beta;
    double theta = 0.0, residual = 0.0;
    int64_t steps = 0;
    for (int64_t j = 0; j < steps_cap; ++j) {
        double* vj = v_all + j * n;
        double* uj = u_all + j * n;
        rows_product(m, vj, uj, n);
        if (j > 0) axpy(uj, uj - n, beta[j - 1], n);
        orthogonalize(uj, u_all, static_cast<int>(j), n, h);
        const double a = norm(uj, n);
        alpha.push_back(a);
        steps = j + 1;
        if (!(a > 0.0) || !std::isfinite(a)) {
            if (!std::isfinite(a)) theta = a;
            else if (j == 0) theta = 0.0;
            else theta = tnx_nd::invariant_subspace_norm(alpha, beta);
            residual = 0.0;
            break;
        }
        scale(uj, uj, 1.0 / a, n);
        columns_product(m, uj, w.data(), partial.data(), n);
        axpy(w.data(), vj, a, n);
        orthogonalize(w.data(), v_all, static_cast<int>(j + 1), n, h);
        const double b = norm(w.data(), n);
        beta.push_back(b);
        auto pair = tnx_nd::top_singular_pair(alpha, beta);
        theta = std::get<0>(pair);
        residual = theta > 0.0 ? std::fabs(b) * std::get<1>(pair) / theta : 0.0;
        if (!std::isfinite(theta)) break;
        if (residual <= tol || !(b > 0.0)) break;
        scale(w.data(), v_all + (j + 1) * n, 1.0 / b, n);
    }
    return {theta, steps, residual};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("spectral_norm_lanczos", &spectral_norm_lanczos);
}
