// Scalar leaf candidates of the host projection and the choice of form (curve_leaf.h).
#include "curve_leaf.h"

#include <cstdlib>
#include <cstring>

#include "curve_projection_core.h"
#include "../../test_hooks.h"

namespace tnx_traj::curve::leaf {
namespace {

void evaluate_scalar(const double* x, int64_t d, const double* start, const double* direction,
                     const double* length, int64_t first_segment, Best* best) {
    using namespace detail;
    for (int64_t slot = 0; slot < k_leaf; ++slot) {
        const double segment_length = length[slot];
        if (!(segment_length > 0.0)) continue;
        double numerator = 0.0;
        for (int64_t c = 0; c < d; ++c)
            numerator = op_add(numerator, op_mul(direction[c * k_leaf + slot],
                                                 op_sub(x[c], start[c * k_leaf + slot])));
        double fraction = op_div(numerator, segment_length);
        if (fraction < 0.0) fraction = 0.0;
        else if (fraction > 1.0) fraction = 1.0;
        double distance = 0.0;
        for (int64_t c = 0; c < d; ++c) {
            const double coordinate = op_add(start[c * k_leaf + slot],
                                             op_mul(fraction, direction[c * k_leaf + slot]));
            const double diff = op_sub(coordinate, x[c]);
            distance = op_add(distance, op_mul(diff, diff));
        }
        if (!finite(numerator) || !finite(distance)) best->finite = false;
        const int64_t k = first_segment + slot;
        if (distance < best->distance || (distance == best->distance && k < best->segment)) {
            best->distance = distance;
            best->segment = k;
            best->fraction = fraction;
        }
    }
}

}  // namespace

const Kernels kScalar = {&evaluate_scalar, "scalar"};

const Kernels* select(Status* status, std::string* message) {
    int available = 0;   // 0 scalar, 1 AVX2, 2 AVX-512
#if defined(TNX_CURVE_LEAF_X86)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) available = 1;
    if (available == 1 && __builtin_cpu_supports("avx512f")) available = 2;
#endif
    int want = available;
    *status = Status::ok;
    if (const char* env = tenex_hooks::get("curve_isa")) {
        if (std::strcmp(env, "scalar") == 0) want = 0;
        else if (std::strcmp(env, "avx2") == 0) want = 1;
        else if (std::strcmp(env, "avx512") == 0) want = 2;
        else {
            *status = Status::invalid_argument;
            *message = std::string("the hook curve_isa=") + env + ": the form must be scalar, avx2 or avx512";
            return nullptr;
        }
        if (want > available) {
            *status = Status::instruction_set_unavailable;
            *message = want == 2 ? "the hook curve_isa=avx512 requests the AVX-512 form, which needs AVX-512F, and "
                                   "this CPU or build does not support it, and the form is not substituted"
                                 : "the hook curve_isa=avx2 requests the AVX2 form, which needs AVX2, and this CPU or "
                                   "build does not support it, and the form is not substituted";
            return nullptr;
        }
    }
#if defined(TNX_CURVE_LEAF_X86)
    if (want == 2) return &kAvx512;
    if (want == 1) return &kAvx2;
#endif
    return &kScalar;
}

}  // namespace tnx_traj::curve::leaf
