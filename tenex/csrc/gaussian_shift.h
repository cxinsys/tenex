#pragma once
#include "philox4x32.h"

// Match the Gaussian CUDA shift schedule. A multi-segment draw is accepted
// if at least one segment contributing a lag pair passes its distance guard.
inline torch::Tensor gaussian_shift_indices(int64_t n, int64_t time, std::vector<int64_t> starts, int64_t span,
                                            uint64_t key, bool mirror) {
    TORCH_CHECK(n > 0 && time > 0 && time <= INT32_MAX && span > 0 && !starts.empty() && starts.front() == 0,
                "invalid Gaussian shift dimensions");
    starts.push_back(time);
    const int64_t segments = starts.size() - 1;
    struct Range {
        int64_t length, period, lo, hi;
    };
    std::vector<Range> ranges;
    bool usable = false;
    for (int64_t g = 0; g < segments; ++g) {
        const auto len = starts[g + 1] - starts[g];
        TORCH_CHECK(len > 0 && starts[g + 1] <= time, "invalid Gaussian segment");
        usable |= len >= span;
        int64_t lo = std::max<int64_t>(1, std::ceil(.1 * len));
        int64_t hi = std::floor((mirror ? 1.9 : .9) * len);
        if (hi < lo) {
            lo = 1;
            hi = std::max<int64_t>(1, len - 1);
        }
        ranges.push_back({len, mirror ? 2 * len : len, lo, hi});
    }
    TORCH_CHECK(usable, "no segment has a lag pair");
    auto indices = torch::empty({n, time}, torch::kInt64);
    auto dst = indices.data_ptr<int64_t>();
    for (int64_t v = 0; v < n; ++v) {
        auto draw = [&](int64_t g, int j) {
            const auto &r = ranges[g];
            auto u = tenex_philox::stream_output(key, uint64_t(g) * n + v, j);
            return segments == 1 ? r.lo + u % (r.hi - r.lo + 1) : u % r.period;
        };
        int j = 0;
        if (segments > 1) {
            for (; j < 65535; ++j) {
                bool accepted = false;
                for (int64_t g = 0; g < segments && !accepted; ++g) {
                    const auto &r = ranges[g];
                    auto o = draw(g, j);
                    accepted = r.length >= span && o >= r.lo && o <= r.hi;
                }
                if (accepted)
                    break;
            }
        }
        for (int64_t g = 0; g < segments; ++g) {
            const auto &r = ranges[g];
            auto o = draw(g, j);
            for (int64_t t = 0; t < r.length; ++t) {
                auto p = (t + o) % r.period;
                dst[v * time + starts[g] + t] = starts[g] + (p < r.length ? p : r.period - 1 - p);
            }
        }
    }
    return indices;
}

// Accumulate in surrogate order, matching the CUDA Gaussian F test.
inline torch::Tensor gaussian_null_stats(torch::Tensor observed, torch::Tensor draws, int dof) {
    TORCH_CHECK(observed.device().is_cpu() && draws.device().is_cpu() && observed.is_contiguous() &&
                    draws.is_contiguous() && observed.dim() == 2 && draws.dim() == 3 && draws.size(0) >= 3 &&
                    draws.size(0) <= 1024 && draws.size(1) == observed.size(0) && draws.size(2) == observed.size(1) &&
                    dof >= 1,
                "invalid Gaussian null");
    auto n = observed.numel(), count = draws.size(0);
    auto obs = observed.data_ptr<float>(), v = draws.data_ptr<float>();
    auto result = torch::empty({5, observed.size(0), observed.size(1)}, observed.options());
    auto dst = result.data_ptr<float>();
    auto r2 = [](double x) { return -gaussian_te::fixed_math::expm1(-1.3862943611198906 * x); };
    at::parallel_for(0, n, 256, [&](int64_t begin, int64_t end) {
        for (auto p = begin; p < end; ++p) {
            double sum = 0, r = 0, ss = 0, rs = 0, ge = 0;
            for (int s = 0; s < count; ++s) {
                double t = v[s * n + p];
                sum += t;
                r += r2(t);
                ge += t >= obs[p];
            }
            r /= count;
            for (int s = 0; s < count; ++s) {
                double d = v[s * n + p] - sum * (1. / count);
                ss += d * d;
                if (dof > 1) {
                    double u = r2(v[s * n + p]) - r;
                    rs += u * u;
                }
            }
            double df = rs > 0 ? std::clamp(2 * r * r / (rs / (count - 1)), 1., double(dof)) : dof;
            double prob = r > 0 ? gaussian_te::bartlett::f_ratio_tail(r2(obs[p]) / r, df, double(count)) : 1.;
            dst[p] = sum / count;
            dst[n + p] = std::sqrt(ss / (count - 1));
            dst[2 * n + p] = std::isinf(obs[p]) && std::isinf(sum) ? 0.f : obs[p] - dst[p];
            dst[3 * n + p] = (1 + ge) / (1 + count);
            dst[4 * n + p] = std::max(std::numeric_limits<float>::denorm_min(), float(prob));
        }
    });
    return result;
}
