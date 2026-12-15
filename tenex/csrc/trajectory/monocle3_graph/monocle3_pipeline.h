// Exact Monocle 3 pipeline, one or several partitions (learn_graph partition loop, connect_tips,
// prune_tree, project2MST, findNearestPointOnMST, order_cells,
// extract_general_graph_ordering).
// Adapted from Monocle 3 1.4.27, R/learn_graph.R and R/order_cells.R (MIT license,
// Copyright (c) 2019 Cole Trapnell); notice in monocle3_pipeline.cpp.
//
// Host only, reentrant, runs on the calling thread, never throws, never prints.
// All matrices are column-major.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../common/traj_common.h"
#include "../reference_rng/reference_rng.h"
#include "../principal_graph/matrix_ops.h"
#include "named_graph.h"
#include "annoy_knn.h"

namespace tnx_traj::mgraph {

struct ExactSettings {
    bool use_partition = true, close_loop = true, prune_graph = true;
    int64_t ncenter = 0;                     // 0 = Monocle default node count
    int64_t minimal_branch_len = 10;
    double euclidean_distance_ratio = 1.0, geodesic_distance_ratio = 1.0 / 3.0;
    int64_t maxiter = 10; double eps = 1e-5, gamma = 0.5, sigma = 0.01;   // L1.* of SimplePPT
    double partition_qval = 0.05;
    // Worker threads of the cell-level steps (the results do not depend on the count).
    int64_t threads = 1;
    // Keep the m x K SimplePPT assignment of each partition in PartitionTrace::P. Without
    // it the assignment is processed in row tiles and PartitionTrace::P stays empty.
    bool keep_assignment = true;
};

// connect_tips post-processing for one partition: returns the loop-closed tree (K x K
// edge counts; an added edge found twice counts twice). X: d x m partition cells,
// C: d x K final principal points, W: K x K tree indicator, kmeans_cluster: m one-based.
// blas is not used (kept for the interface).
Status connect_tips(const tnx_traj::ppt::BlasLapack& blas, const double* X, int64_t d, int64_t m,
                    const double* C, const double* W, int64_t K,
                    const std::vector<int32_t>& kmeans_cluster, const ExactSettings& s,
                    std::vector<double>* loop_tree, Diagnostics* diagnostics);

// prune_tree: names are the K principal-point names before pruning (any distinct names;
// Monocle uses the cell names of the density medoids).
Status prune_tree(const double* original_tree, const double* loop_tree, int64_t K,
                  const std::vector<std::string>& names, int64_t minimal_branch_len,
                  std::vector<double>* pruned, std::vector<std::string>* pruned_names);

struct PartitionTrace {                 // per partition, for diagnostics and tests
    std::vector<int32_t> kmeans_cluster; std::vector<double> kmeans_centers, medioids, C0, C, W, P,
        objectives, loop_tree, pruned_tree;
    std::vector<std::string> pruned_names; std::vector<int32_t> rng_at_core_entry;
};
struct ExactResult {
    std::vector<double> principal_points;          // 2 x K
    std::vector<std::string> principal_point_names, principal_graph_vertices;
    std::vector<std::pair<std::string,std::string>> principal_graph_edges;
    std::vector<int32_t> closest_vertex;           // cells, one-based
    std::vector<double> projection;                // 2 x cells
    NamedGraph projected_graph;
    std::vector<std::string> root_pr_nodes;
    std::vector<double> pseudotime;                // cells (+inf allowed)
    std::vector<PartitionTrace> partitions;
};

// embedding: cells x 2; clusters, partitions: one-based per cell; roots: zero-based cells.
// cell_names: one name per cell; nullptr = "c<zero-based cell index>". Every cell name in
// the output (medoid principal-point names before renaming, projected_graph vertices)
// uses these names. Given names must be distinct, non-empty, free of newlines and
// different from the principal-point names "Y_<k>" (otherwise unsupported).
// Several partitions are supported with and without close_loop; with close_loop the
// Louvain draws of each partition come from tnx_traj::louvain::advance_state. *state is
// left at the state after the last partition (the generator state after learn_graph).
// Built without the Louvain module (TNX_TRAJ_WITH_LOUVAIN undefined): several partitions
// with close_loop -> unsupported; one partition with close_loop runs, but *state then
// lacks the Louvain draws.
Status run_exact(const tnx_traj::ppt::BlasLapack& blas, const double* embedding, int64_t cells,
                 const std::vector<int32_t>& clusters, const std::vector<int32_t>& partitions,
                 const std::vector<int64_t>& roots, tnx_traj::reference_rng::RngState* state,
                 const ExactSettings& settings, ExactResult* out, Diagnostics* diagnostics,
                 const std::vector<std::string>* cell_names = nullptr);

// ---- Stage entry points (used by the tests) ----

// Name of cell i (zero-based) in the projected graph and in the medoid names: "c<i>".
std::string cell_name(int64_t i);

// Loop closure from a given connection graph (one-based edges, as connection_graph).
Status connect_tips_with_graph(const double* C, const double* W, int64_t K,
                               const std::vector<int32_t>& kmeans_cluster,
                               const std::vector<std::pair<int32_t,int32_t>>& connection_edges,
                               int64_t m, const ExactSettings& s,
                               std::vector<double>* loop_tree, Diagnostics* diagnostics);

// Monocle's candidate tip connections (connect_tips): the index pairs with q < qval on
// the Holm-adjusted q matrix (km x km, column-major) in column-major order, with the
// strict comparison and the diagonal included (unlike PartitionStats::significant, which
// uses <= and excludes the diagonal), kept when both module indices are tip vertex indices
// (tip: K flags, Monocle compares module indices with vertex indices). any_zero reports
// whether some q is exactly 0 (Monocle's PAGA matrix G is non-zero exactly there).
struct TipConnections { std::vector<std::pair<int64_t,int64_t>> pairs; bool any_zero = false; };
TipConnections select_tip_connections(const std::vector<double>& q, int64_t km,
                                      const std::vector<char>& tip, double qval);

// Louvain random-draw hook (signature of tnx_traj::louvain::advance_state).
using LouvainAdvanceFn = Status (*)(int64_t vertex_count,
                                    const std::vector<std::pair<int32_t,int32_t>>& edges,
                                    tnx_traj::reference_rng::RngState* state, int64_t* uniforms_consumed);
// &tnx_traj::louvain::advance_state when built with TNX_TRAJ_WITH_LOUVAIN, otherwise nullptr.
LouvainAdvanceFn default_louvain_advance();
// run_exact with an explicit Louvain hook (nullptr = none). *state_final (nullable) tells
// whether *state ends at the reference's state after learn_graph (false when close_loop
// is set and no hook is given).
Status run_exact_with_louvain(const tnx_traj::ppt::BlasLapack& blas, const double* embedding,
                              int64_t cells, const std::vector<int32_t>& clusters,
                              const std::vector<int32_t>& partitions,
                              const std::vector<int64_t>& roots, tnx_traj::reference_rng::RngState* state,
                              const ExactSettings& settings, ExactResult* out,
                              Diagnostics* diagnostics, const std::vector<std::string>* cell_names,
                              LouvainAdvanceFn louvain, bool* state_final);

// Stages "projection and graph" and "ordering" for a principal graph pg (vertex names
// Y_1..Y_K, union edge order) with points Y (2 x K), cell names one per cell.
Status project_graph_and_order(const double* Y, const NamedGraph& pg, const double* embedding,
                               int64_t cells, const std::vector<int32_t>& partitions,
                               const std::vector<int64_t>& roots,
                               const std::vector<std::string>& names, ExactResult* out,
                               Diagnostics* diagnostics);

// One-partition form: principal points Y (2 x K, names Y_1..Y_K), final tree T (K x K,
// non-zero = edge), the cell embedding (cells x 2), the per-cell partition labels of the
// data set and the root cells; cell names "c<i>". Fills every ExactResult field except
// `partitions`.
Status project_and_order(const double* Y, int64_t K, const double* T,
                         const double* embedding, int64_t cells,
                         const std::vector<int32_t>& partitions,
                         const std::vector<int64_t>& roots, ExactResult* out,
                         Diagnostics* diagnostics);

}  // namespace tnx_traj::mgraph
