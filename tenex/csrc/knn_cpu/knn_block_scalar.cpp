// Scalar instantiation of the kNN block kernels (knn_block_impl.h).
#define KNN_ISA_NS isa_scalar
#define KNN_ISA_SCALAR 1
#include "knn_block_impl.h"

namespace tnx_pt {
namespace knn_block {
const KernelTable kScalarKernels = {&isa_scalar::block, &isa_scalar::box_rows, &isa_scalar::box_box,
                                    &isa_scalar::prescore_f32, &isa_scalar::box_rows_f32};
}  // namespace knn_block
}  // namespace tnx_pt
