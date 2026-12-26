#pragma once
#include "apple_device.h"
#include <torch/library.h>

// Single-segment Gaussian estimator, one history and source lag zero.
// Keep the native Bartlett series, FFT and fixed-math pair kernels.
namespace apple_gaussian {
using torch::Tensor;
struct Cross {
    std::string root;
    bool is_none() const { return root.empty(); }
    void operator()(Tensor a, Tensor b, Tensor out) const {
        apple_te::moments_gpu(root, a.data_ptr<double>(), b.data_ptr<double>(), out.data_ptr<double>(), a.size(0),
                              b.size(0), a.size(1));
    }
};

// Same large-mean expansion and coefficients as gaussian_te._gamma_ratio_large.
inline double gamma_tail(double a, double x, bool lower) {
    double mu = (x - a) / a;
    double half = mu - std::log1p(mu);
    if (std::abs(mu) < .01) {
        double v = 0;
        for (int j = 9; j >= 0; --j)
            v = v * mu + (j % 2 ? -1. : 1.) / (j + 2);
        half = v * mu * mu;
    }
    double eta = std::copysign(std::sqrt(2 * std::max(0., half)), mu);
    double t = eta * std::sqrt(.5 * a);
    double c0 = 0, c1 = 0;
    for (double c : {163879. / 197522841600., -281. / 151559100, -571. / 261273600, 1. / 25515, -139. / 777600,
                     1. / 2835, 1. / 864, -2. / 135, 1. / 12, -1. / 3})
        c0 = c0 * eta + c;
    for (double c : {-1. / 2488320, 1. / 4860, -77. / 77760, 1. / 378, -1. / 288, -1. / 540})
        c1 = c1 * eta + c;
    double r = std::exp(-a * half) / std::sqrt(2 * std::acos(-1.) * a) * (c0 + c1 / a + 25. / 6048 / (a * a));
    return lower ? .5 * std::erfc(-t) - r : .5 * std::erfc(t) + r;
}

inline double poisson(double lambda, double z) {
    double offset = z * std::sqrt(lambda);
    double hi = std::ceil(lambda + offset), lo = std::floor(lambda - offset);
    if (lambda > 1e5)
        return gamma_tail(hi, lambda, true) + gamma_tail(lo + 1, lambda, false);
    auto series = [&](double k, bool up) {
        if (k < 0)
            return 0.;
        double term = std::exp(k * std::log(lambda) - lambda - std::lgamma(k + 1)), sum = term;
        while (term > sum * 1e-16) {
            if (up)
                term *= lambda / (++k);
            else {
                term *= k / lambda;
                --k;
            }
            sum += term;
        }
        return sum;
    };
    return series(hi, true) + series(lo, false);
}

inline void adjust(Tensor p, Tensor moments, int64_t samples) {
    int64_t n = p.size(0);
    auto v = moments.data_ptr<double>();
    std::vector<double> factor(n);
    double mx = 0, mn = INFINITY;
    for (int i = 0; i < n; ++i) {
        auto a = v + 4 * i;
        double skew = std::abs(a[1]) > a[2] ? a[1] * a[1] : 0;
        factor[i] = std::max(skew, a[0] - 3 > a[3] ? a[0] - 3 : 0.);
        mx = std::max(mx, factor[i]);
    }
    if (!mx)
        return;
    for (double f : factor)
        if (f >= samples / (0x1p52 * mx))
            mn = std::min(mn, f);
    if (!std::isfinite(mn))
        return;
    double pstar = .01 / (double(n) * (n - 1)), lo = 0, hi = 16;
    for (int it = 0; it < 64; ++it) {
        double mid = (lo + hi) / 2;
        if (std::erfc(mid / std::sqrt(2.)) > pstar)
            lo = mid;
        else
            hi = mid;
    }
    int bins = mx > mn ? 1024 : 1;
    std::vector<double> edge(bins + 1, mn);
    if (mx > mn) {
        double start = std::log(mn), end = std::log(mx);
        double step = (end + 1e-12 * std::max(1., std::abs(end)) - start) / bins;
        for (int i = 0; i <= bins; ++i)
            edge[i] = std::exp(start + i * step);
    }
    std::vector<int64_t> freq(bins);
    for (double f : factor)
        if (f >= mn) {
            int index = int(std::upper_bound(edge.begin(), edge.end(), f) - edge.begin()) - 1;
            ++freq[std::clamp(index, 0, bins - 1)];
        }
    struct Cell {
        double top, bottom;
        int64_t count;
    };
    std::vector<Cell> cells;
    for (int i = 0; i < bins; ++i)
        if (freq[i])
            for (int j = 0; j < bins; ++j) {
                int64_t count = freq[i] * (freq[j] - (i == j));
                if (count)
                    cells.push_back({edge[i + 1] * edge[j + 1] / samples, edge[i] * edge[j] / samples, count});
            }
    std::stable_sort(cells.begin(), cells.end(), [](auto x, auto y) { return x.top < y.top; });
    double sum = 0, excess = 0, bound = INFINITY;
    for (auto c : cells) {
        if (sum <= .0025) {
            if (c.top >= 0x1p-52)
                excess = std::max(excess, poisson(1 / c.top, hi) - pstar);
            sum += c.count * excess;
        }
        if (sum > .0025)
            bound = std::min(bound, c.bottom);
    }
    if (!std::isfinite(bound))
        return;
    double limit = std::nextafter(bound, 0.) * samples;
    auto values = p.data_ptr<double>();
    pair_rows(0, n, 8, [&](int64_t a, int64_t b) {
        for (auto i = a; i < b; ++i)
            for (int j = 0; j < n; ++j)
                if (i != j && factor[i] * factor[j] > limit)
                    values[i * n + j] = 1;
    });
}

using Output = std::tuple<Tensor, Tensor, Tensor>;
Output scores(const Tensor &data, int64_t lag, const std::string &root) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                    data.scalar_type() == torch::kFloat32 && data.size(0) >= 2 && data.numel() <= INT32_MAX &&
                    lag > 0 && lag < data.size(1) - 3,
                "invalid native Gaussian input");
    int64_t n = data.size(0);
    auto x = data.to(torch::kFloat64), conditions = torch::empty({0, x.size(1)}, torch::kFloat64);
    auto starts = torch::zeros({1}, torch::kInt64), src = torch::arange(n, torch::kInt64);
    auto [te, pc, code, samples] =
        compute_impl(x, conditions, starts, src, lag, 1, true, 1, starts, false, 256, {}, Cross{root});
    TORCH_CHECK(pc.abs().max().item<double>() < 1. - 1e-10,
                "near-perfect correlation requires the general GaussianTE degeneracy checker");
    auto series = bartlett_series(x, conditions, starts, src, lag, 1, 1, starts, true, false, false, 0, n, true);
    auto e = bartlett_periodograms(series[0], series[2], 0);
    auto s = bartlett_periodograms(series[1], series[2], 0);
    auto p = bartlett_p_values(e[0].t().contiguous(), s[0].t().contiguous(), e[1].t().contiguous(),
                               s[1].t().contiguous(), pc, code, src, 0, series[2], 1, lag, starts,
                               torch::empty({0}, torch::kFloat64));
    adjust(p, series_moments(x, starts, true, false), samples);
    return {te.to(torch::kFloat32), pc, p};
}
} // namespace apple_gaussian
TORCH_LIBRARY_FRAGMENT(tenex_apple, m) {
    m.def("gaussian(Tensor data, int lag, str root) -> (Tensor, Tensor, Tensor)", &apple_gaussian::scores);
}
