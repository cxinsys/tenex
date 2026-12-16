// The initial coordinates of the UMAP layout of Monocle 3 1.4.27 reduce_dimension when the fuzzy graph has more
// than one component: the scores of the first two principal components of the centered input (a truncated SVD by
// the implicitly restarted Lanczos bidiagonalisation of J. Baglama and L. Reichel, SIAM J. Sci. Comput. 27 (2005)
// 19-42, with full reorthogonalisation), each column then centered and divided by its standard deviation.
//
// The matrix-vector products are the OpenBLAS 0.3.33 dgemv at one thread and the SVD of the small projected matrix
// (upper bidiagonal in the first sweep, after a restart a diagonal with one coupling column and the bidiagonal
// continuation) is the OpenBLAS 0.3.34 dgesdd (JOBZ = 'S'), both as tenex/csrc/openblas_native reproduces them;
// the norms, inner products, vector updates and small matrix products follow the kernel forms of dnrm2, ddot, daxpy
// and dgemm of that library on the reference machine. The means and the variance use the x87 extended format.
//
// Host only, reentrant, never throws.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "../reference_rng/reference_rng.h"

namespace tnx_traj::mcells {

// X: n x p row-major. The start vector draws p normals from `rng` (and the replacement vectors of an invariant
// subspace draw further normals). out: n x 2 row-major. p < 6 -> unsupported (the dense SVD of those widths is not
// part of this path); a start vector that the input or the centered input maps to numerically zero (constant data)
// -> reference_error.
struct PcaStart {
    std::vector<double> coords;   // n x 2 row-major, the scaled scores
    std::vector<double> singular_values;
    int64_t restarts = 0;
    bool converged = false;
};
Status pca_start(const double* X, int64_t n, int64_t p, reference_rng::RngState* rng, PcaStart* out,
                 Diagnostics* diagnostics);

}  // namespace tnx_traj::mcells
