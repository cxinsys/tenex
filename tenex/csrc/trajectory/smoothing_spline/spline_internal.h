// Slingshot smoothing spline (df = 5).
//
// Internal entry points (not part of the public interface in smoothing_spline.h). The
// public functions call them with default InternalOptions. all_knots = true places a
// knot at every pooled point (the reference option of a knot at every point); it is not used by
// the public functions and serves only to validate the GCV path against the reference.
#pragma once

#include <string>

#include "smoothing_spline.h"

namespace tnx_traj::spline::detail {

struct InternalOptions {
    bool all_knots = false;
};

Status smoothing_spline_host_impl(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                               const Options& options, const InternalOptions& internal, double* fitted,
                               FitDetails* details, Diagnostics* diagnostics,
                               std::vector<FitDetails>* column_details = nullptr);

#if defined(TNX_TRAJ_WITH_CUDA)
Status smoothing_spline_cuda_impl(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                               const Options& options, const InternalOptions& internal, double* fitted,
                               cudaStream_t stream, const DeviceAllocator& allocator, FitDetails* details,
                               Diagnostics* diagnostics, std::vector<FitDetails>* column_details = nullptr);

#endif

// Fills the per-column view (FitDetails of column c as a single-column fit would report it)
// from the all-column details and the per-column search results.
struct ColumnSearch {
    double spar = 0, criterion_value = 0, lambda = 0, df = 0;
    int64_t iterations = 0;
    std::vector<double> lev;
};
inline void make_column_details(const FitDetails& all, int64_t d, const std::vector<ColumnSearch>& searches,
                                std::vector<FitDetails>* out) {
    out->assign(static_cast<size_t>(d), FitDetails());
    for (int64_t c = 0; c < d; ++c) {
        FitDetails& f = (*out)[c];
        const ColumnSearch& s = searches[static_cast<size_t>(c)];
        f.nx = all.nx;
        f.nk = all.nk;
        f.unique_x = all.unique_x;
        f.unique_w = all.unique_w;
        f.knots = all.knots;
        f.unique_mean_y.resize(static_cast<size_t>(all.nx));
        for (int64_t g = 0; g < all.nx; ++g) f.unique_mean_y[g] = all.unique_mean_y[g * d + c];
        f.coef.resize(static_cast<size_t>(all.nk));
        for (int64_t j = 0; j < all.nk; ++j) f.coef[j] = all.coef[j * d + c];
        f.lev = s.lev;
        f.df = s.df;
        f.lambda = s.lambda;
        f.spar = s.spar;
        f.ratio = all.ratio;
        f.criterion_value = s.criterion_value;
        f.x_origin = all.x_origin;
        f.x_span = all.x_span;
        f.iterations = s.iterations;
        f.criterion = all.criterion;
    }
}

// Warning when the target df exceeds the number of distinct x values, so that the fit
// uses generalized cross-validation; it is emitted once per data column.
inline std::string gcv_warning(int64_t nx) {
    return "smoothing spline: target df is larger than the number of distinct x values, "
           "the smoothing parameter is chosen by generalized cross-validation. Distinct x "
           "values: " + std::to_string(nx);
}

}  // namespace tnx_traj::spline::detail
