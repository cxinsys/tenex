// Included by the CPU extension after the shared Gaussian regression driver.
#pragma once

namespace mgte_host {
namespace mp = gaussian_te::mgte_p;

// CrossPartOp in float32. Each cell contributes one rounded dot product to
// the ordered float64 sum, just as in the explicit CUDA float32 profile.
inline void mixed_product(const mp::CrossPartOp& op, int64_t i) {
    const int64_t width = op.m + 2 * op.genes;
    const int64_t c = op.first_cell + i / (op.m * width);
    const int64_t a = (i / width) % op.m, col = i % width;
    const double* z = op.z + c * op.t_eff * op.m;
    const bool future = col < op.m + op.genes;
    const int64_t t = future ? op.first_future : op.first_now;
    const int64_t stride = col < op.m ? op.m : op.genes;
    const double* b = col < op.m ? z + col : op.u + (c * op.steps + t) * op.genes +
                                               (col - op.m - (future ? 0 : op.genes));
    float total = 0;
    for (int64_t r = 0; r < op.t_eff; ++r)
        total = std::fma(float(z[r * op.m + a]), float(b[r * stride]), total);
    op.part[i] = total;
}

// A predictor's unique contribution is beta / sqrt(diag((X'X)^-1)).
// Use the directly accumulated residual norm even for nearly exact fits.
template <typename T>
void score(const mp::Cross& x, const mp::Fits& fit, const double* rss, T* corr, T* te, bool mixed) {
    constexpr double floor = gaussian_te::kVarianceFloor;
    const int64_t G = x.genes;
    histogram_te::parallel_for(0, G, 1, [&](int64_t first, int64_t last) {
        for (int64_t g = first; g < last; ++g) {
            const double yy = x.moments[2 * G + g];
            bool fragile = yy > floor * x.n_obs && rss[g] <= 0x1p-11 * yy;
            for (int64_t j = 0; j < x.k; ++j) {
                const int64_t i = j * G + g;
                const double diag = fit.pdiag[i];
                if (mixed && x.source_of_gene[g] != j && x.zz[j * x.m + j] > floor * x.n_obs)
                    fragile |= !(diag > 0.0 && 1.0 / diag > 0x1p-11 * x.zz[j * x.m + j]);
                double r = 0.0;
                if (fit.tested[i] && diag > 0.0) {
                    const double contribution = fit.beta[G + i] / std::sqrt(diag);
                    const double reduced = rss[g] + contribution * contribution;
                    if (reduced > floor * x.n_obs)
                        r = std::clamp(contribution / std::sqrt(reduced), -1.0, 1.0);
                }
                TORCH_CHECK_VALUE(std::isfinite(r) && std::isfinite(rss[g]), "nonfinite regression for target ", g);
                corr[i] = T(r);
                const double square = r * r;
                te[i] = T(-0.5 * (square < 1.0 ? gaussian_te::fixed_math::log1p(-square) : -746.0)
                          / 0.69314718055994530942);
            }
            TORCH_CHECK_VALUE(!mixed || !fragile, "FP32 cross products cannot resolve the fit of target ", g,
                              ". Use gemm_precision=\"float64\" for collinear predictors or nearly exact predictions.");
        }
    });
}

// Only the source rows of the padded gene network are nonzero. Solve the
// source-sized system once and apply it to each target, keeping O(k G) storage.
template <typename T>
void deconvolve(const T* corr, const std::vector<int64_t>& sources, int64_t G, float scale, float* out) {
    const int64_t k = int64_t(sources.size());
    auto weight = [&](int64_t i, int64_t g) { return std::abs(float(corr[i * G + g])); };
    std::vector<double> a(k * k), vector(k);
    histogram_te::parallel_for(0, k, 1, [&](int64_t first, int64_t last) {
        for (int64_t i = first; i < last; ++i) {
            for (int64_t j = 0; j <= i; ++j) {
                double lanes[32] = {};
                for (int64_t g = 0; g < G; ++g)
                    lanes[g % 32] = std::fma(double(weight(i, g)), double(weight(j, g)), lanes[g % 32]);
                for (int d = 16; d; d /= 2)
                    for (int l = 0; l < d; ++l) lanes[l] += lanes[l + d];
                a[i * k + j] = a[j * k + i] = lanes[0];
            }
        }
    });
    double largest;
    histogram_te::eigen_host::symmetric_eigen(a.data(), int(k), 1, &largest, vector.data());
    const float divisor = float(std::sqrt(std::max(0.0, largest))) / scale;
    auto normalized = [&](int64_t i, int64_t g) { return divisor > 0 ? weight(i, g) / divisor : weight(i, g); };
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < k; ++j) a[i * k + j] = normalized(i, sources[j]) + float(i == j);
    std::vector<int64_t> pivots(k);
    for (int64_t j = 0; j < k; ++j) {
        int64_t p = j;
        for (int64_t i = j + 1; i < k; ++i)
            if (std::abs(a[i * k + j]) > std::abs(a[p * k + j])) p = i;
        pivots[j] = p;
        if (p != j)
            for (int64_t i = 0; i < k; ++i) std::swap(a[p * k + i], a[j * k + i]);
        TORCH_CHECK_VALUE(a[j * k + j] != 0.0, "singular network deconvolution system");
        for (int64_t i = j + 1; i < k; ++i) {
            const double l = (a[i * k + j] /= a[j * k + j]);
            for (int64_t c = j + 1; c < k; ++c)
                a[i * k + c] = std::fma(-l, a[j * k + c], a[i * k + c]);
        }
    }
    histogram_te::parallel_for(0, G, 1, [&](int64_t first, int64_t last) {
        std::vector<double> b(k);
        for (int64_t g = first; g < last; ++g) {
            for (int64_t j = 0; j < k; ++j) b[j] = normalized(j, g);
            for (int64_t j = 0; j < k; ++j) std::swap(b[j], b[pivots[j]]);
            for (int64_t i = 1; i < k; ++i)
                for (int64_t j = 0; j < i; ++j) b[i] = std::fma(-a[i * k + j], b[j], b[i]);
            for (int64_t i = k - 1; i >= 0; --i) {
                for (int64_t j = i + 1; j < k; ++j) b[i] = std::fma(-a[i * k + j], b[j], b[i]);
                b[i] /= a[i * k + i];
                out[i * G + g] = weight(i, g) > 0 ? float(std::max(0.0, b[i])) : 0.0f;
            }
        }
    });
}
}  // namespace mgte_host
