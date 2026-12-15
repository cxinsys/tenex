// SimplePPT principal-graph core (Monocle 3 1.4.27 calc_principal_graph,
// soft_assignment, generate_centers; MIT).
//
// The control flow follows Monocle 3 1.4.27, R/learn_graph.R (Copyright (c) 2019 Cole
// Trapnell, MIT license; notice in simpleppt.cpp). Host only; the m x K steps run on
// params.threads workers (BLAS calls go through the caller's BlasLapack).
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "matrix_ops.h"

namespace tnx_traj::ppt {

struct PptParams {
    int64_t maxiter = 10; double eps = 1e-5; double gamma = 0.5; double sigma = 0.01;
    // Worker threads of the m x K steps (the results do not depend on the count).
    int64_t threads = 1;
    // Return the m x K assignment P. Without it, and with the product pieces of the
    // provider (BlasLapack::dgemm_nn_part), P is held one row tile at a time.
    bool keep_assignment = true;
};

struct PptResult {
    std::vector<double> centers;       // d x K   (Y), column-major
    std::vector<double> tree_weights;  // K x K   (W): the tree indicator stree != 0 as 0/1
                                       //          (the reference returns the logical matrix)
    std::vector<double> assignment;    // m x K   (R / P), column-major
    std::vector<double> objectives;    // one per iteration performed
};

// X: d x m, C0: d x K (column-major). maxiter < 1 -> unsupported (the reference warns
// and runs a degenerate loop). Non-finite inputs or intermediate products -> unsupported.
// Errors of the matrix inverse or of the graph construction -> reference_error with the
// reason in diagnostics->message. K = 1 -> reference_error: k_empty_graph_message when the
// single cost is exactly 0, otherwise k_single_point_message (simpleppt.cpp).
Status simpleppt(const BlasLapack& blas, const double* X, int64_t d, int64_t m,
                 const double* C0, int64_t K, const PptParams& params,
                 PptResult* out, Diagnostics* diagnostics);

}  // namespace tnx_traj::ppt
