// Candidates of one leaf of the culling tree of the host projection (curve_projection.cpp):
// up to 32 consecutive segments in coordinate-major layout, in scalar, AVX2 and AVX-512 forms.
// The vector forms evaluate four or eight segments at once with the operations of
// segment_candidate (curve_projection_core.h) lane by lane (no fused multiply-add) and merge
// the lanes by (squared distance, segment index), so every form gives the same result.
#pragma once

#include <cstdint>
#include <string>

#include "../common/traj_common.h"

namespace tnx_traj::curve::leaf {

constexpr int64_t k_leaf = 32;   // segments of a leaf

// The best candidate so far: squared distance, segment (-1: none) and fraction; finite becomes
// false when a projection numerator or squared distance is not finite.
struct Best {
    double distance;
    int64_t segment;
    double fraction;
    bool finite;
};

// x: d coordinates; start, direction: d x k_leaf (coordinate-major); length: k_leaf squared
// lengths (segments without positive length, and unused slots, are skipped); the slots are the
// segments first_segment, first_segment + 1, ....
using LeafFn = void (*)(const double* x, int64_t d, const double* start, const double* direction,
                        const double* length, int64_t first_segment, Best* best);

struct Kernels {
    LeafFn evaluate;
    const char* name;
};

extern const Kernels kScalar;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
#define TNX_CURVE_LEAF_X86 1
extern const Kernels kAvx2;
extern const Kernels kAvx512;
#endif

// The widest form this CPU and build support (AVX-512F, AVX2, scalar). Test switch:
// The test hook curve_isa = scalar, avx2 or avx512, read at each call. Returns nullptr with *status
// invalid_argument for an unknown form, or instruction_set_unavailable for a form that the
// CPU or build lacks (no automatic substitution), and *message naming the form and the
// instruction set; otherwise *status ok.
const Kernels* select(Status* status, std::string* message);

}  // namespace tnx_traj::curve::leaf
