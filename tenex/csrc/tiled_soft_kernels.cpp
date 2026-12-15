// Scalar inner loops of the soft passes of the tiled CPU engine, and the choice of form
// (tiled_soft_kernels.h).
#include "tiled_soft_kernels.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "tiled_principal_graph_core.h"
#include "test_hooks.h"

namespace tnx_pt::tiled_graph::soft_kernels {
namespace {

void normalizers_scalar(const double* cells, const double* m, int64_t count, const double* centers,
                        int64_t listed, int64_t d, double sigma, double gap, double* out) {
    for (int64_t q = 0; q < count; ++q) {
        const double* xi = cells + q * d;
        double normalizer = 0.0;
        for (int64_t c = 0; c < listed; ++c) {
            const double w = soft_weight(squared_distance(xi, centers + c * d, d), m[q], sigma, gap);
            if (w != 0.0) normalizer = normalizer + w;
        }
        out[q] = normalizer;
    }
}

void bucket_sums_scalar(const double* cells, const int64_t* chunk, int64_t n, const double* centers,
                        int64_t members, int64_t d, double sigma, double gap, double* total) {
    const int64_t width = d + 1, stride = d + 2;
    std::vector<double> part(static_cast<size_t>(members * width), 0.0);
    int64_t current = -1;
    for (int64_t q = 0; q < n; ++q) {
        if (chunk[q] != current) {
            for (size_t e = 0; e < part.size(); ++e) {
                total[e] = total[e] + part[e];
                part[e] = 0.0;
            }
            current = chunk[q];
        }
        const double* xi = cells + q * stride;
        const double m = xi[d], z = xi[d + 1];
        for (int64_t member = 0; member < members; ++member) {
            const double w = soft_weight(squared_distance(xi, centers + member * d, d), m, sigma, gap);
            if (w == 0.0) continue;
            const double r = w / z;
            double* p = part.data() + member * width;
            p[0] = p[0] + r;
            for (int64_t t = 0; t < d; ++t) p[1 + t] = p[1 + t] + r * xi[t];
        }
    }
    for (size_t e = 0; e < part.size(); ++e) total[e] = total[e] + part[e];
}

void nearest_bucket_scalar(const double* cells, int64_t count, const unsigned char* skip,
                           const double* coordinates, const int64_t* ids, int64_t d, double* best,
                           int64_t* arg) {
    for (int64_t q = 0; q < count; ++q) {
        if (skip[q]) continue;
        const double* xi = cells + q * d;
        for (int64_t slot = 0; slot < kBucketSlots; ++slot) {
            double value = 0.0;
            for (int64_t t = 0; t < d; ++t) {
                const double difference = xi[t] - coordinates[t * kBucketSlots + slot];
                value = value + difference * difference;
            }
            const int64_t j = ids[slot];
            if (value < best[q] || (value == best[q] && j < arg[q])) {
                best[q] = value;
                arg[q] = j;
            }
        }
    }
}

}  // namespace

const Kernels kScalar = {&normalizers_scalar, &bucket_sums_scalar, &nearest_bucket_scalar, "scalar"};

const Kernels& select() {
    int best = 0;   // 0 scalar, 1 AVX2, 2 AVX-512
#if defined(TNX_TILED_SOFT_X86)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) best = 1;
    if (best == 1 && __builtin_cpu_supports("avx512f")) best = 2;
#endif
    int want = best;
    if (const char* env = tenex_hooks::get("tiled_isa")) {
        if (std::strcmp(env, "scalar") == 0) want = 0;
        else if (std::strcmp(env, "avx2") == 0) want = 1;
        else if (std::strcmp(env, "avx512") == 0) want = 2;
        else throw std::invalid_argument("the hook tiled_isa must be scalar, avx2 or avx512");
        if (want > best)
            throw std::runtime_error("the hook tiled_isa requests an instruction set this CPU or build does not "
                                     "support. Automatic substitution is disabled");
    }
#if defined(TNX_TILED_SOFT_X86)
    if (want == 2) return kAvx512;
    if (want == 1) return kAvx2;
#endif
    return kScalar;
}

}  // namespace tnx_pt::tiled_graph::soft_kernels
