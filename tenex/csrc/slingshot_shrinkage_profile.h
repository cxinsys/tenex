// Shrinkage profile of the Slingshot curve stage, computed once at start-up (host): the
// default profile of the curve stage on the CPU and on CUDA. A caller can supply other
// values instead (slingshot(shrinkage_profile=...)).
//
// The table is the discrete survival function, on the regular 512-point output grid from
// -3 to 3, of the density estimate of one point at 0 with the cosine kernel of unit
// standard deviation, evaluated by linear
// binning on a 512-point grid extended by 4 bandwidths, exact convolution with the kernel,
// linear interpolation at the output points, each density value correctly rounded.
#pragma once

#include <cstdint>

namespace tnx_pt {

constexpr int64_t k_shrinkage_profile_points = 512;

// Writes the 512 survival values and the 512 unit-grid values (caller-allocated arrays of
// k_shrinkage_profile_points doubles). Thread-safe, no global state.
void shrinkage_profile_table(double* survival, double* unit_grid);

// Diagnostics for tests: the two stages of the table.
namespace shrinkage_profile_detail {
// Steps 1 to 3 (see slingshot_shrinkage_profile.cpp): the 512 density values Y_k, each the
// correctly rounded value of the exact binned and interpolated estimate.
void density(double* y);
// Step 4: survival values from 512 density values.
void survival_from_density(const double* y, double* survival);
// The unit grid u_k = (x_k + 3) / 6 on the binary64 output grid.
void unit_grid(double* u);
}  // namespace shrinkage_profile_detail

}  // namespace tnx_pt
