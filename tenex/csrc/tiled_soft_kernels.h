// Inner loops of the soft-assignment passes of the CPU engine of the tiled approximate
// SimplePPT core (tiled_principal_graph.cpp), in scalar, AVX2 and AVX-512 forms. The vector
// forms evaluate several cells (normalizers) or principal points (bucket_sums) at once with
// the scalar operations lane by lane: every step is one IEEE binary64 operation (no fused
// multiply-add), the table exp of trajectory/elementary is evaluated with the same steps,
// and its ranges outside the vector path (|z| < 2^-54, 512 <= |z| < 1024 for z < 0) take the
// same operations per lane; anything else takes the scalar exp. All forms give the same bits.
#pragma once

#include <cstdint>

namespace tnx_pt::tiled_graph::soft_kernels {

// Normalizers of `count` cells (cells: count x d, their minima m) against `listed` centers
// (centers: listed x d, in center index order): out[q] is the sum, in center order from +0,
// of the nonzero soft weights soft_weight(squared_distance(cell q, center), m[q], sigma, gap).
using NormalizersFn = void (*)(const double* cells, const double* m, int64_t count,
                               const double* centers, int64_t listed, int64_t d, double sigma,
                               double gap, double* out);

// Sums of `members` centers (centers: members x d) over `n` cells in index order (cells:
// n x (d + 2) with the coordinates, m and Z; chunk: the chunk of each cell). For every center
// each chunk sum adds r = w / Z and r x_t of the cells with a nonzero weight w, in cell order
// from +0, and total (members x (d + 1), +0 on entry) adds the chunk sums in chunk order.
using BucketSumsFn = void (*)(const double* cells, const int64_t* chunk, int64_t n,
                              const double* centers, int64_t members, int64_t d, double sigma,
                              double gap, double* total);

// Nearest center of `count` cells (cells: count x d) among the `slots` centers of one bucket
// (coordinates: d x 32, coordinate-major, unused slots NaN; ids: 32, unused INT64_MAX), for the
// cells with skip[q] == 0: best[q], arg[q] become the smallest (squared distance, center id)
// of the pair they hold and the bucket's pairs (comparisons that NaN fails).
using NearestBucketFn = void (*)(const double* cells, int64_t count, const unsigned char* skip,
                                 const double* coordinates, const int64_t* ids, int64_t d, double* best,
                                 int64_t* arg);

struct Kernels {
    NormalizersFn normalizers;
    BucketSumsFn bucket_sums;
    NearestBucketFn nearest_bucket;
    const char* name;
};

constexpr int64_t kBucketSlots = 32;   // centers of a bucket (the layout of nearest_bucket)

extern const Kernels kScalar;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
#define TNX_TILED_SOFT_X86 1
extern const Kernels kAvx2;
extern const Kernels kAvx512;
#endif

// The widest form this CPU and build support (AVX-512F, AVX2, scalar). Test switch:
// The test hook tiled_isa = scalar, avx2 or avx512, read at each call; a form the CPU or build lacks is an
// error (no automatic substitution).
const Kernels& select();

}  // namespace tnx_pt::tiled_graph::soft_kernels
