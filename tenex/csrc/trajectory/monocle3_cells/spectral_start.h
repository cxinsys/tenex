// The spectral initial coordinates of the UMAP layout of Monocle 3 1.4.27 reduce_dimension: the eigenvectors of
// the normalized Laplacian I - D^-1/2 V D^-1/2 of the fuzzy graph for its three eigenvalues of smallest magnitude,
// computed by the implicitly restarted Lanczos method of Spectra 0.9.0 (Yixuan Qiu, MPL-2.0) on Eigen 3.4.0
// (MPL-2.0), both vendored in tenex/csrc/third_party: Eigen unmodified, Spectra unmodified except one constructor
// declaration in MatOp/internal/ArnoldiOp.h written with the plain class name for C++20 (THIRD_PARTY_NOTICES,
// entry 23). That translation unit is compiled without contraction and with the SSE2 vector width of the x86-64
// baseline (no AVX), the arithmetic of the reference.
//
// Host only, reentrant, never throws.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "embedding_graph.h"

namespace tnx_traj::mcells {

// The two eigenvector columns of the start (n x 2 row-major, before the scaling and the jitter) and the converged
// eigenvalues in the order of the solver (decreasing). solved = false when fewer than two eigenpairs converged in
// the smallest-magnitude mode and in the shift-invert retry (the caller then starts from uniform coordinates).
struct SpectralStart {
    bool solved = false;
    bool shift_invert = false;
    std::vector<double> vectors;     // n x 2 row-major
    std::vector<double> values;      // the converged eigenvalues
};
Status spectral_start(const Csc& v, SpectralStart* out, Diagnostics* diagnostics);

}  // namespace tnx_traj::mcells
