// Interface of the CUDA evaluation of the first principal component of a single-cluster
// Slingshot lineage (shared code: pc1_svd.h, kernels: pc1_device.cuh) for
// min(rows, columns) <= 128, and the error texts of a failed evaluation. The CPU path
// keeps tnx_ob034::dgesdd, whose results the shared code reproduces bit for bit (checked
// by tests/native/pc1_shared_test.cpp); on the CPU the shared code is slower than the
// SIMD kernels of that reproduction.
#pragma once

#include "../torch_bindings.h"

#include <cstdint>
#include <string>

#include "pc1_svd.h"
#include "trajectory/common/coordinate_range.h"

namespace tnx_pt::slingshot_pc1 {

// Results on the device of the rows: the standard deviation (0-dim) and the loading (the
// first row of VT); with full, also every singular value and VT (minmn x columns).
struct Pc1Tensors {
    torch::Tensor standard_deviation;
    torch::Tensor loading;
    torch::Tensor singular_values;
    torch::Tensor vt;
};

// Error text for finite coordinates whose centered values are not finite (the CPU path and
// the device path raise the same text).
inline std::string centered_range_message() {
    return tnx_traj::centered_range_message("single-cluster Slingshot PC1");
}

// Raises the error of a failed evaluation in the order of the reference checks.
inline void raise_failure(int32_t status, int32_t info, bool first_value_finite) {
    TORCH_CHECK(!(status & kStatusNonfiniteInput),
                "single-cluster Slingshot PC1 coordinates must be finite");
    TORCH_CHECK_VALUE(!(status & kStatusCenteredOverflow), centered_range_message());
    TORCH_CHECK(!(status & kStatusOutsideDomain),
                "single-cluster Slingshot PC1: input outside the reproduced DGESDD domain");
    TORCH_CHECK(info >= 0,
                "single-cluster Slingshot PC1 LAPACK dgesdd received invalid "
                "argument ", -info);
    TORCH_CHECK(info == 0,
                "single-cluster Slingshot PC1 LAPACK dgesdd did not converge, "
                "info=", info);
    TORCH_CHECK(first_value_finite,
                "single-cluster Slingshot PC1 produced a nonfinite singular "
                "value");
}

#if defined(TENEX_WITH_CUDA)
// rows: n x p on a CUDA device with min(n, p) <= 128 (checked by the caller). Every
// number stays on the device; the host reads one int32 status record.
Pc1Tensors principal_component_cuda(const torch::Tensor& rows, bool full);
#endif

}  // namespace tnx_pt::slingshot_pc1
