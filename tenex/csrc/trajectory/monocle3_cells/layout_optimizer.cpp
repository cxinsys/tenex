// The stochastic gradient descent of the UMAP layout (layout_optimizer.h). Build with -ffp-contract=off: every
// binary32 and binary64 operation is rounded on its own; powf and the mixed binary32 / binary64 steps decide the bits.
#include "layout_optimizer.h"
#include "layout_power.h"

#include <cfloat>
#include <cmath>

#include "../common/host_loops.h"

namespace tnx_traj::mcells {

namespace {
// Pcg32 follows the PCG C library of M. E. O'Neill (MIT License; THIRD_PARTY_NOTICES, entry 24).
constexpr uint64_t kPcgMultiplier = 6364136223846793005ULL;
constexpr uint64_t kPcgIncrement = 1442695040888963407ULL;

inline float clamp4(float g) {
    if (g < -4.0f) g = -4.0f;
    if (g > 4.0f) g = 4.0f;
    return g;
}

inline float squared_distance(float d0, float d1) {
    float d2 = 0.0f;
    d2 = d2 + d0 * d0;
    d2 = d2 + d1 * d1;
    return d2 < FLT_EPSILON ? FLT_EPSILON : d2;
}
}  // namespace

CurveConstants::CurveConstants(double a64, double b64, double gamma)
    : a(static_cast<float>(a64)), b(static_cast<float>(b64)),
      attract(static_cast<float>((-2.0 * static_cast<double>(static_cast<float>(a64))) *
                                 static_cast<double>(static_cast<float>(b64)))),
      repulse(static_cast<float>(2.0 * gamma * static_cast<double>(static_cast<float>(b64)))) {}

Pcg32::Pcg32(uint64_t seed) {
    state_ = 0;
    state_ = state_ * kPcgMultiplier + kPcgIncrement;
    state_ += seed;
    state_ = state_ * kPcgMultiplier + kPcgIncrement;
}

uint32_t Pcg32::next() {
    const uint64_t old = state_;
    state_ = old * kPcgMultiplier + kPcgIncrement;
    const uint32_t x = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
    const uint32_t rot = static_cast<uint32_t>(old >> 59u);
    return (x >> rot) | (x << ((-rot) & 31u));
}

uint32_t Pcg32::below(uint32_t bound) {
    const uint32_t threshold = (0u - bound) % bound;
    for (;;) {
        const uint32_t r = next();
        if (r >= threshold) return r % bound;
    }
}

uint64_t epoch_seed(double u, int64_t edges) {
    const uint32_t high = static_cast<uint32_t>(u * 4294967295.0);
    return (static_cast<uint64_t>(high) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(edges));
}

Status optimize_layout(float* coords, int64_t n, const float* fixed, int64_t n_tail, const EdgeList& edges,
                       const CurveConstants& curve, const OptimizeSettings& settings,
                       reference_rng::RngState* rng) {
    if (coords == nullptr || rng == nullptr || n < 1 || settings.n_epochs < 1 || settings.negative_sample_rate < 1)
        return Status::invalid_argument;
    if (n_tail < 1 || n_tail > 4294967295LL) return Status::unsupported;
    const bool moves_tail = fixed == nullptr;
    const float* tails = moves_tail ? coords : fixed;
    const int64_t m = static_cast<int64_t>(edges.head.size());
    const float negative_scale = static_cast<float>(1.0 / static_cast<double>(settings.negative_sample_rate));
    std::vector<float> next(edges.period.begin(), edges.period.end());
    std::vector<float> negative_period(static_cast<size_t>(m)), next_negative(static_cast<size_t>(m));
    for (int64_t e = 0; e < m; ++e) {
        negative_period[static_cast<size_t>(e)] = edges.period[static_cast<size_t>(e)] * negative_scale;
        next_negative[static_cast<size_t>(e)] = negative_period[static_cast<size_t>(e)];
    }
    const float a = curve.a, b = curve.b, attract = curve.attract;
    const double repulse = static_cast<double>(curve.repulse);
    const double initial_alpha = settings.initial_alpha;
    float alpha = static_cast<float>(initial_alpha);
    const float epochs32 = static_cast<float>(settings.n_epochs);
    const uint32_t tail_count = static_cast<uint32_t>(n_tail);
    rng->unif();   // (the draw of the set-up, overwritten by the first epoch)
    for (int64_t epoch = 0; epoch < settings.n_epochs; ++epoch) {
        throw_if_stopped();
        const float epoch32 = static_cast<float>(epoch);
        Pcg32 random(epoch_seed(rng->unif(), m));
        for (int64_t e = 0; e < m; ++e) {
            if (next[static_cast<size_t>(e)] > epoch32) continue;
            const int64_t j = edges.head[static_cast<size_t>(e)];
            const int64_t k = edges.tail[static_cast<size_t>(e)];
            float* y = coords + 2 * j;
            float* t = moves_tail ? coords + 2 * k : nullptr;
            const float* tk = tails + 2 * k;
            {
                const float d0 = y[0] - tk[0], d1 = y[1] - tk[1];
                const float d2 = squared_distance(d0, d1);
                const float pw = layout_power(d2, b);
                const float coef = static_cast<float>(
                    static_cast<double>(attract * pw) /
                    (static_cast<double>(d2) * (static_cast<double>(a * pw) + 1.0)));
                const float g0 = clamp4(coef * d0), g1 = clamp4(coef * d1);
                const float u0 = alpha * g0, u1 = alpha * g1;
                y[0] += u0;
                if (t != nullptr) t[0] += -u0;
                y[1] += u1;
                if (t != nullptr) t[1] += -u1;
            }
            const float steps = (epoch32 - next_negative[static_cast<size_t>(e)]) / negative_period[static_cast<size_t>(e)];
            const size_t count = static_cast<size_t>(steps);
            for (size_t p = 0; p < count; ++p) {
                const uint32_t r = random.below(tail_count);
                if (static_cast<int64_t>(r) == j) continue;
                const float* q = tails + 2 * static_cast<int64_t>(r);
                const float d0 = y[0] - q[0], d1 = y[1] - q[1];
                const float d2 = squared_distance(d0, d1);
                const float coef = static_cast<float>(
                    repulse / ((0.001 + static_cast<double>(d2)) *
                               (static_cast<double>(a * layout_power(d2, b)) + 1.0)));
                const float g0 = clamp4(coef * d0), g1 = clamp4(coef * d1);
                y[0] += alpha * g0;
                y[1] += alpha * g1;
            }
            next[static_cast<size_t>(e)] += edges.period[static_cast<size_t>(e)];
            next_negative[static_cast<size_t>(e)] += static_cast<float>(count) * negative_period[static_cast<size_t>(e)];
        }
        alpha = static_cast<float>(initial_alpha * (1.0 - static_cast<double>(epoch32 / epochs32)));
    }
    return Status::ok;
}

}  // namespace tnx_traj::mcells
