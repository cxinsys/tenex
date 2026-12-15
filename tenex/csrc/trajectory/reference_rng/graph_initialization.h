// Monocle 3 initialization of one partition (seed rows, jitter, k-means with retry,
// density medoids); the `medioids` output holds the density medoids.
// Follows Monocle 3 1.4.27 R/learn_graph.R, multi_component_RGE (MIT license,
// Copyright (c) 2019 Cole Trapnell; notice in graph_initialization.cpp).
//
// Host only, reentrant, never throws, never prints (the k-means initial assignment runs
// on settings.threads workers).
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "hartigan_wong_kmeans.h"
#include "reference_rng.h"

namespace tnx_traj::kmeans {

struct InitSettings {
    int64_t center_count = 0;        // k-means k, already resolved (monocle_center_count), >= 2
    int32_t iter_max = 100;
    double jitter_sd = 1e-10;
    int64_t threads = 1;             // worker threads of the k-means (the results do not depend on it)
    // Another form of the initial assignment of the k-means (nullptr: the scan of the engine; the
    // same results).
    const InitialAssignment* assignment = nullptr;
};

struct InitResult {
    Result kmeans;
    MonocleTrace trace;
    // Density medoids: per k-means cluster (increasing label) every cell whose density
    // equals the cluster maximum (all tied maxima, increasing cell index). d x K,
    // column-major; equal to initial_centers (Monocle's medioids).
    std::vector<double> medioids;
    std::vector<double> initial_centers;    // d x K, column-major (C0)
    // Optional diagnostic (unique nearest cells of the k-means centers). Not computed
    // (it reaches no output); always empty.
    std::vector<int32_t> kmeans_nearest_cells;
    std::vector<int32_t> state_after;       // 626, the state at the SimplePPT core entry
    // Diagnostics: one-based cell index and cluster label of each medoid, and the density
    // exp(-(row mean of nn_dist)) of every cell.
    std::vector<int32_t> medoid_cells;      // K
    std::vector<int32_t> medoid_clusters;   // K
    std::vector<double> density;            // m
};

// X: d x m column-major (cells are columns).
// nn_dist: m x q column-major, the density-kNN distances with the self column removed,
// computed by the caller (as in Monocle, q + 1 = min(nn.k, m - 1) neighbors, nn.k = 25
// by default). This function does not use Annoy.
// Requirements: 2 <= center_count <= m - 1 and q >= 2 (q = 1 makes the reference row means fail);
// otherwise unsupported. nn_dist must be finite.
// On success *state is the state at the SimplePPT core entry (also in state_after).
// A k-means retry error is returned as reference_error with the k-means message.
Status initialize_partition(const double* X, int64_t d, int64_t m,
                            const double* nn_dist, int64_t q,
                            const InitSettings& settings, reference_rng::RngState* state,
                            InitResult* out, Diagnostics* diagnostics);

// initialize_partition in two steps, for a caller that forms nn_dist while the k-means
// runs: kmeans_partition (the argument rules on k and q, the k-means and state_after;
// *out is reset first) and then medoid_partition (the finite nn_dist rule, the densities
// and the medoids). Their results equal those of initialize_partition when nn_dist is
// finite; with a non-finite nn_dist the status is the same (unsupported), but the
// k-means has already run.
Status kmeans_partition(const double* X, int64_t d, int64_t m, int64_t q, const InitSettings& settings,
                        reference_rng::RngState* state, InitResult* out, Diagnostics* diagnostics);
Status medoid_partition(const double* X, int64_t d, int64_t m, const double* nn_dist, int64_t q,
                        const InitSettings& settings, InitResult* out);

// ---- Helpers ----

// Monocle's center count: ncenter <= 0 selects round((communities * 15) *
// log10(cells)) (half to even, system log10) capped at cells - 1; ncenter > 0 gives
// min(cells - 1, ncenter). communities >= 1, cells >= 1.
Status monocle_center_count(int64_t communities, int64_t cells, int64_t ncenter,
                            int64_t* k_out);

}  // namespace tnx_traj::kmeans
