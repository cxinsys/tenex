// Slingshot smoothing spline (df = 5), public interface.
//
// The fit reproduces, bit for bit, the Slingshot smoothing step: the weighted cubic
// smoothing spline of y on lambda with 5 degrees of freedom (pseudotimes pooled within
// 1e-4) and its prediction at lambda, as the reference computes them.
#pragma once
#include <cstdint>
#include <vector>
#include "../common/traj_common.h"   // tnx_traj::Status, Diagnostics, DeviceAllocator

namespace tnx_traj::spline {

struct Options {
    double target_df = 5.0;           // > 1; tested with 5 only
    double pooling_tolerance = 1e-4;  // > 0; tested with 1e-4 only
    bool allow_gcv = false;           // nx < target_df: GCV as the reference; false: unsupported
    // Host only: the stable ascending order of the abscissae (ties in increasing index), when the
    // caller has it; it replaces the sort of the pooling step after a check (a permutation in
    // that order), and the sort runs as before otherwise.
    const int64_t* sorted_order = nullptr;
};

// The criterion of the smoothing parameter search: the squared distance of the degrees of
// freedom to the target, or generalized cross-validation.
enum class Criterion : int32_t { df_match, gcv };

// Per-call details of the fit (all binary64 unless stated). Filled only when requested.
struct FitDetails {
    int64_t nx = 0, nk = 0;
    std::vector<double> unique_x;       // nx   (u, pooled x values)
    std::vector<double> unique_w;       // nx   (W)
    std::vector<double> unique_mean_y;  // nx * d, row-major (ybar)
    std::vector<double> knots;          // nk + 4
    std::vector<double> coef;           // nk * d, row-major
    std::vector<double> lev;            // nx, leverages of the last trial
    double df = 0;                      // ext-sum of lev (as the reference reports it)
    double lambda = 0, spar = 0, ratio = 0;
    double criterion_value = 0;         // the criterion at the chosen smoothing parameter
    double x_origin = 0, x_span = 0;    // u_0 and rho of the scaled abscissae (u - u_0) / rho
    int64_t iterations = 0;
    Criterion criterion = Criterion::df_match;
};

// Host. lambda[n], y[n*d] row-major (column j = coordinate j), w[n]; fitted[n*d] row-major.
// column_details (nullable): one FitDetails per data column, each as a single-column fit
// of that column would report it (unique_mean_y nx x 1, coef nk x 1). With GCV every
// column has its own search; with the df criterion the search fields repeat. `details`
// stays the column-0 view of all columns.
Status smoothing_spline_host(const double* lambda, const double* y, const double* w,
                          int64_t n, int64_t d, const Options& options,
                          double* fitted, FitDetails* details /*nullable*/,
                          Diagnostics* diagnostics /*nullable*/,
                          std::vector<FitDetails>* column_details = nullptr);

#if defined(TNX_TRAJ_WITH_CUDA)
// CUDA. Device pointers for lambda, y, w, fitted (same layouts); details, diagnostics and
// column_details are host objects. Must return bits identical to smoothing_spline_host.
// n <= 2^31 - 1 (larger n returns invalid_argument).
Status smoothing_spline_cuda(const double* lambda, const double* y, const double* w,
                          int64_t n, int64_t d, const Options& options,
                          double* fitted, cudaStream_t stream,
                          const DeviceAllocator& allocator,
                          FitDetails* details /*nullable, host*/,
                          Diagnostics* diagnostics /*nullable*/,
                          std::vector<FitDetails>* column_details = nullptr);

// The bytes of the one device workspace that smoothing_spline_cuda allocates for n points and d responses (a
// host-side size query, no device work); a workspace that the allocator cannot provide gives out_of_memory.
Status smoothing_spline_workspace_bytes(int64_t n, int64_t d, int64_t* bytes);
#endif
}  // namespace tnx_traj::spline
