// AVX2 + FMA instantiation of the kNN block kernels (knn_block_impl.h): the
// same arithmetic per pair as the scalar version. The target is selected by
// pragma, so the file compiles with the common flags; it runs only when the
// CPU supports AVX2 and FMA. System and project headers come first, so that
// only this file's kernels get the target attribute.
#include <cmath>
#include <cstdint>
#include <immintrin.h>

#include "knn_block.h"
#include "../portable_int128.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2,fma")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#endif
#define KNN_ISA_NS isa_avx2
#define KNN_ISA_AVX2 1
#include "knn_block_impl.h"

namespace tnx_pt {
namespace knn_block {
const KernelTable kAvx2Kernels = {&isa_avx2::block, &isa_avx2::box_rows, &isa_avx2::box_box,
                                    &isa_avx2::prescore_f32, &isa_avx2::box_rows_f32};
}  // namespace knn_block
}  // namespace tnx_pt
#if defined(__clang__)
#pragma clang attribute pop
#endif
