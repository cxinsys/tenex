// Hartigan-Wong k-means, its start from k random rows and Monocle 3's
// seed-rows / jitter / retry sequence.
// The algorithm follows J. A. Hartigan and M. A. Wong, "Algorithm AS 136: A K-Means
// Clustering Algorithm", Applied Statistics 28(1), 100-108 (1979); the results equal
// those of the reference. The Monocle sequence follows Monocle 3 1.4.27 (MIT license,
// Copyright (c) 2019 Cole Trapnell; notice in hartigan_wong_kmeans.cpp).
//
// Matrices are column-major: element (i, j) of a rows x cols matrix is at
// i + j*rows. Labels are one-based.
//
// All functions are reentrant, never throw and never print. The algorithm is sequential;
// only the initial assignment of the points to their nearest centers (independent points)
// runs on up to `threads` worker threads, so no result depends on the thread count.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "reference_rng.h"

namespace tnx_traj::kmeans {

// Another form of the initial assignment of the Hartigan-Wong engine (the CUDA path): for each of
// the m points x (m x 2, row-major) the nearest and the second nearest of the k centers c
// (k x 2, row-major), the two least (squared distance, index) pairs with the squared distances of
// the engine, so the same assignment as the scan of the engine. Used for d == 2 only.
// grid_scan: the optimal-transfer steps scan only the centers that a grid of the centers does not
// rule out (the same results as the scan over all centers; d == 2).
struct InitialAssignment {
    void* context = nullptr;
    void (*assign)(void* context, const double* x, int64_t m, const double* c, int64_t k, int64_t* own,
                   int64_t* second) = nullptr;
    bool grid_scan = false;
};

struct Result {
    std::vector<int32_t> cluster;   // m, one-based
    std::vector<double> centers;    // k x d, column-major
    std::vector<int32_t> size;      // k
    std::vector<double> within_cluster_ss;   // k (diagnostic)
    int32_t iter = 0;               // iteration count, as the reference counts it
    int32_t ifault = 0;             // 0, 2 or 4 when status is ok
};

// k-means from given centers, with the results of the reference for a center matrix and
// iter_max. x: m x d, centers: k x d (column-major).
// Errors -> reference_error with the reason in diagnostics->message, tested in this order:
//   equal initial centers; k > m; (k == 1 -> unsupported); k == m; a cluster that becomes
//   empty during the initial assignment.
// Warnings -> diagnostics->warnings (status ok): no convergence within iter_max
// iterations (ifault 2) and the quick-transfer step limit of 50 m reached (ifault 4).
// Also unsupported: non-finite input, d < 1, k < 1, iter_max < 1.
Status hartigan_wong(const double* x, int64_t m, int64_t d,
                     const double* centers, int64_t k, int32_t iter_max,
                     Result* out, Diagnostics* diagnostics, int64_t threads = 1);

// k-means from k random rows of x, with the results of the reference for a center count
// k and iter_max. *state ends in the generator state of the reference afterwards, also
// on the error paths that draw before they fail:
//   k = 0 -> reference_error (center count out of range), no draws;
//   k > m -> the sampling error, no draws; k = m -> k draws, then the center count error;
//   k drawn rows with duplicates and fewer than k distinct rows in x -> k draws, then
//   reference_error (too few distinct rows); k = 1 or m > 2^31 - 1 -> unsupported.
Status kmeans_number(const double* x, int64_t m, int64_t d, int64_t k, int32_t iter_max,
                     reference_rng::RngState* state, Result* out, Diagnostics* diagnostics,
                     int64_t threads = 1);

// Monocle's sequence: seed rows evenly spaced from 1 to m (k rows), jitter of k*d normal
// draws with standard deviation jitter_sd (column-major), matrix call, retry on any error.
struct MonocleTrace {
    std::vector<int32_t> seed_rows;          // k, one-based
    std::vector<double> jitter;              // k x d column-major
    std::vector<double> centers_in;          // k x d column-major
    std::vector<int32_t> state_before_kmeans;// 626
    bool retried = false;
};
// x: m x d column-major (X^T in Monocle). k >= 1, jitter_sd finite and > 0
// (otherwise unsupported, nothing drawn). A retry error is returned as reference_error
// (Monocle stops); the trace and *state are then still filled. Warnings of the call that
// produced the result are returned with Status::ok.
// assignment (nullable): the form of the initial assignment of every k-means call (d == 2).
Status monocle_kmeans(const double* x, int64_t m, int64_t d, int64_t k, int32_t iter_max,
                      double jitter_sd, reference_rng::RngState* state, Result* out,
                      MonocleTrace* trace /*nullable*/, Diagnostics* diagnostics,
                      int64_t threads = 1, const InitialAssignment* assignment = nullptr);

}  // namespace tnx_traj::kmeans
