// Monocle 3 initialization of one partition: seed rows, jitter, k-means with retry and
// density medoids, with the results of Monocle 3 1.4.27 learn_graph.
//
// Follows the control flow of Monocle 3 1.4.27, R/learn_graph.R, multi_component_RGE
// (MIT license):
//   Copyright (c) 2019 Cole Trapnell
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the
//   Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
//   and to permit persons to whom the Software is furnished to do so, subject to the
//   following conditions: The above copyright notice and this permission notice shall be
//   included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// Each density row mean is the x87 binary80 (`long double`) sum of the row in column
// order, divided by the column count in binary80 and converted once to binary64. The
// inputs are finite, so no NaN handling is needed; the values equal the reference row means.
// Build with -ffp-contract=off and without fast-math.

#include "graph_initialization.h"
#include "../../reference_float80.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tnx_traj::kmeans {
using tnx_cpu::ReferenceFloat;
namespace {

// Rounding to an integer: half to even, independent of the dynamic rounding mode.
double round_half_even(double v) {
    const double f = std::floor(v);
    const double frac = v - f;  // exact for |v| < 2^52
    if (frac > 0.5) return f + 1.0;
    if (frac < 0.5) return f;
    return (std::fmod(f, 2.0) == 0.0) ? f : f + 1.0;
}

}  // namespace

Status initialize_partition(const double* X, int64_t d, int64_t m, const double* nn_dist,
                            int64_t q, const InitSettings& settings, reference_rng::RngState* state,
                            InitResult* out, Diagnostics* diagnostics) {
    try {
        if (X == nullptr || nn_dist == nullptr || state == nullptr || out == nullptr || d < 1 ||
            m < 1 || q < 1)
            return Status::invalid_argument;
        const int64_t k = settings.center_count;
        if (k < 2 || k > m - 1 || q < 2) return Status::unsupported;
        for (int64_t i = 0; i < m * q; ++i)
            if (!std::isfinite(nn_dist[i])) return Status::unsupported;
        const Status s = kmeans_partition(X, d, m, q, settings, state, out, diagnostics);
        if (s != Status::ok) return s;
        return medoid_partition(X, d, m, nn_dist, q, settings, out);
    } catch (...) {
        return Status::internal_error;
    }
}

Status kmeans_partition(const double* X, int64_t d, int64_t m, int64_t q, const InitSettings& settings,
                        reference_rng::RngState* state, InitResult* out, Diagnostics* diagnostics) {
    try {
        if (X == nullptr || state == nullptr || out == nullptr || d < 1 || m < 1 || q < 1)
            return Status::invalid_argument;
        const int64_t k = settings.center_count;
        if (k < 2 || k > m - 1 || q < 2) return Status::unsupported;
        *out = InitResult();

        // k-means on X^T with seed rows, jitter and Monocle's retry.
        std::vector<double> xt(static_cast<size_t>(m * d));
        for (int64_t i = 0; i < m; ++i)
            for (int64_t j = 0; j < d; ++j) xt[i + m * j] = X[j + d * i];
        Status s = monocle_kmeans(xt.data(), m, d, k, settings.iter_max, settings.jitter_sd, state,
                                  &out->kmeans, &out->trace, diagnostics, settings.threads, settings.assignment);
        out->state_after.assign(reference_rng::kStateWords, 0);
        state->to_vector(out->state_after.data());
        return s;
    } catch (...) {
        return Status::internal_error;
    }
}

Status medoid_partition(const double* X, int64_t d, int64_t m, const double* nn_dist, int64_t q,
                        const InitSettings& settings, InitResult* out) {
    try {
        if (X == nullptr || nn_dist == nullptr || out == nullptr || d < 1 || m < 1 || q < 1)
            return Status::invalid_argument;
        const int64_t k = settings.center_count;
        if (k < 2 || k > m - 1 || q < 2) return Status::unsupported;
        if (static_cast<int64_t>(out->kmeans.cluster.size()) != m) return Status::invalid_argument;
        for (int64_t i = 0; i < m * q; ++i)
            if (!std::isfinite(nn_dist[i])) return Status::unsupported;

        // Density rho_i = exp(-(row mean of nn.dist)): binary80 row sum from +0 in column order,
        // binary80 division by q, one conversion, then the system exp.
        out->density.assign(static_cast<size_t>(m), 0.0);
        const ReferenceFloat columns = static_cast<ReferenceFloat>(q);
        for (int64_t i = 0; i < m; ++i) {
            ReferenceFloat acc = 0.0L;
            for (int64_t c = 0; c < q; ++c) acc = acc + static_cast<ReferenceFloat>(nn_dist[i + m * c]);
            acc = acc / columns;
            out->density[i] = std::exp(-static_cast<double>(acc));
        }

        // top_n(n = 1, wt = density) per cluster (all tied maxima), ordered by cluster.
        const std::vector<int32_t>& label = out->kmeans.cluster;
        std::vector<double> best(static_cast<size_t>(k), -std::numeric_limits<double>::infinity());
        for (int64_t i = 0; i < m; ++i) {
            const int64_t l = label[i] - 1;
            if (out->density[i] > best[l]) best[l] = out->density[i];
        }
        std::vector<std::vector<int32_t>> members(static_cast<size_t>(k));
        for (int64_t i = 0; i < m; ++i) {
            const int64_t l = label[i] - 1;
            if (out->density[i] == best[l]) members[l].push_back(static_cast<int32_t>(i + 1));
        }
        out->medoid_cells.clear();
        out->medoid_clusters.clear();
        for (int64_t l = 0; l < k; ++l) {
            for (int32_t cell : members[l]) {
                out->medoid_cells.push_back(cell);
                out->medoid_clusters.push_back(static_cast<int32_t>(l + 1));
            }
        }
        const int64_t K = static_cast<int64_t>(out->medoid_cells.size());
        out->initial_centers.assign(static_cast<size_t>(d * K), 0.0);
        for (int64_t t = 0; t < K; ++t)
            for (int64_t j = 0; j < d; ++j)
                out->initial_centers[j + d * t] = X[j + d * (out->medoid_cells[t] - 1)];
        out->medioids = out->initial_centers;
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status monocle_center_count(int64_t communities, int64_t cells, int64_t ncenter,
                            int64_t* k_out) {
    if (k_out == nullptr || cells < 1 || communities < 1) return Status::invalid_argument;
    if (ncenter > 0) {
        *k_out = std::min(cells - 1, ncenter);
        return Status::ok;
    }
    const double v =
        (static_cast<double>(communities) * 15.0) * std::log10(static_cast<double>(cells));
    int64_t k = static_cast<int64_t>(round_half_even(v));
    if (k >= cells) k = cells - 1;
    *k_out = k;
    return Status::ok;
}

}  // namespace tnx_traj::kmeans
