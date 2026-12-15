// Cluster minimum spanning tree with the tie rule of the reference, edge gains, endpoint
// constraint and lineages (host only), matching Slingshot 2.20.0 (getLineages).
//
// Conventions (all functions):
//   * Matrices are K x K binary64, row-major (w[r * K + c] is W[r, c], zero-based) unless
//     an overload takes a Layout argument.
//   * Vertex / cluster indices are zero-based int64_t.
//   * Functions are thread-safe and reentrant, run on the calling thread, never throw,
//     never print, and keep no global or static mutable state.
//   * Diagnostics pointers may be nullptr.
//
// Behavior summary:
//   * Catalog::upper: pairs (i, j), j >= i, row-major scan; Catalog::lower: rows
//     r = 0..K-1, columns c = 0..r. A zero entry (+0 or -0) means "no edge". A non-zero
//     diagonal entry is a self-loop: it is numbered in the catalog like any other
//     entry (so it shifts the ids of later edges) but never becomes a tree edge.
//   * The tree is grown by Prim's algorithm on a binary heap (PrimHeap in
//     cluster_tree.cpp). Its rules for equal keys make the edge set and the acceptance
//     order deterministic when weights tie, with the trees that Slingshot 2.20.0
//     returns; forests arise when the graph is disconnected. The same tree is first
//     sought by an O(K^2) dense scan, which gives the heap's result whenever the compared
//     weights are distinct; on equal weights the heap version runs.
//   * NaN in the entries the catalog reads (whole matrix for upper, the lower triangle
//     with the diagonal for lower) -> invalid_argument with kMessageNaN.
//     A matrix with no cataloged entry -> reference_error with kMessageNoEdges.
//   * upper with an asymmetric matrix: the pair {i, j} gets max(W[i, j], W[j, i])
//     (0 = no edge); the result is ok, Tree::asymmetric_input is set and the warning
//     kWarningAsymmetric is appended to Diagnostics::warnings, once per call, when
//     diagnostics are given.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mst {

enum class Catalog { upper, lower };   // scan order of the edge catalog (see above)

// Storage order of the input matrix, so that the column-major Monocle 3 matrices need no
// transposed copy.
enum class Layout { row_major, col_major };

struct Edge { int64_t first, second, edge_id; double weight; };   // first < second (both catalogs)

struct Tree {
    std::vector<Edge> edges;                      // tree edges in increasing edge_id
    std::vector<int64_t> acceptance;              // edge ids in Prim acceptance order
    std::vector<std::vector<int64_t>> adjacency;  // per vertex, neighbors sorted ascending
    int64_t catalog_size = 0;                   // number of cataloged edges (self-loops included)
    bool asymmetric_input = false;                // warning flag (upper, W != W^T; max rule used)
};

// Minimum spanning tree (forest) of the graph cataloged from w.
// O(K^2) time without equal weights, O(E log E) otherwise; w is read in place and never
// copied. Heap memory (equal weights only) is 16 bytes per pending heap entry (at most one
// entry per cataloged edge). Error messages and the asymmetry warning go to *diagnostics
// when it is given.
Status minimum_spanning_tree(const double* w, int64_t K, Catalog catalog, Tree* out,
                             Diagnostics* diagnostics = nullptr);

// Same, with the storage order of w selectable (Layout::col_major reads
// W[r, c] at w[r + c * K]).
Status minimum_spanning_tree(const double* w, int64_t K, Catalog catalog, Tree* out,
                             Layout layout, Diagnostics* diagnostics);

// Minimum spanning tree (forest) of K points of dimension D (row-major K x D, finite), with
// the squared Euclidean distance as the pair weight (squared coordinate differences added
// in coordinate order). The tree equals that of minimum_spanning_tree with Catalog::upper
// on the K x K matrix of these weights (equal points have weight zero: no edge), without
// forming the matrix: O(K D) memory, O(K^2 D) time without equal weights (with equal
// weights the heap version runs, as there). The edges come in increasing (first, second)
// order, which is the edge-id order of that catalog; their edge_id is -1.
// Non-finite coordinates -> invalid_argument; all points equal -> reference_error with the
// message of minimum_spanning_tree for a matrix without edges.
struct PointTree {
    std::vector<Edge> edges;                      // increasing (first, second), edge_id = -1
    std::vector<std::vector<int64_t>> adjacency;  // per vertex, neighbors sorted ascending
};
Status points_spanning_tree(const double* points, int64_t K, int64_t D, PointTree* out,
                            Diagnostics* diagnostics = nullptr);
// The minimum spanning tree (forest) of the same weights under the strict order of the edges
// by (weight, smaller vertex index, larger vertex index), which makes it unique: Kruskal's
// algorithm with that order gives the same edges. Without equal weights it is the tree of
// points_spanning_tree; with them it is the one tree of minimum total weight that the order
// selects. O(K D) memory and O(K^2 D) time. Errors as for points_spanning_tree.
Status points_spanning_tree_ordered(const double* points, int64_t K, int64_t D, PointTree* out,
                                    Diagnostics* diagnostics = nullptr);

// Dense tree weight matrix (K x K, row-major; symmetric) with the accepted weights at
// (a, b) and (b, a) and +0 elsewhere.
void tree_weight_matrix(const Tree& tree, int64_t K, double* out);

// Edge gains for tree = minimum_spanning_tree(w, K, upper): for each tree edge e,
// (R_e - T) / (w_e + min tree weight / 1e8), with T the ext-sum of the tree weights and
// R_e that of the minimum spanning forest of the graph without edge e (+inf when an
// endpoint of e has degree <= 1 in the graph). out receives tree.edges.size() values in
// edge-id order. invalid_argument if tree is not that tree; unsupported for a non-zero
// diagonal or non-finite tree weights.
Status edge_gains(const double* w, int64_t K, const Tree& tree, double* out);

// Endpoint constraint (end clusters become leaves, as with Slingshot's end.clus), with the
// rule and the code of the cluster graph stage (slingshot_geometry/cluster_graph.h).
// d: K x K row-major (floored; finite, non-negative entries). endpoints: zero-based
// cluster indices in the user's order, repeats allowed (removed internally, first
// occurrence kept). On success writes the constrained matrix (K x K row-major).
// If no choice of partners makes every end cluster a leaf, returns reference_error with
// kMessageNoSolvableTree (cluster_tree.cpp).
Status endpoint_constraint(const double* d, int64_t K, const int64_t* endpoints,
                           int64_t endpoint_count, bool allow_end_pairs,
                           double* constrained, Diagnostics* diagnostics);

// Full cluster-graph step of Slingshot from the distance matrix before flooring: floor,
// endpoint constraint (allow_end_pairs = K == 2), tree, gains, components, roots, lineages.
struct LineageResult {
    std::vector<double> floored;                  // K x K row-major (after the floor, before the constraint)
    Tree tree;
    std::vector<double> gains;                    // per tree edge, edge-id order
    std::vector<std::vector<int64_t>> lineages;   // zero-based clusters, root first, final order
};
// K == 1: floored = {+0}, empty tree, no gains, lineages = {{0}}.
// K >= 2: the input must be finite and non-negative with at least one positive entry
// (otherwise unsupported).
Status slingshot_lineages(const double* distance_before_floor, int64_t K,
                          const int64_t* start_clusters, int64_t start_count,
                          const int64_t* end_clusters, int64_t end_count,
                          LineageResult* out, Diagnostics* diagnostics);

// Outgroup (Slingshot's omega and omega_scale arguments). omega_mode 0 = FALSE (same as
// slingshot_lineages), 1 = numeric omega (the outgroup distance itself), 2 = TRUE
// (median rule x omega_scale).
// Modes 1 and 2: end pairs are allowed in the endpoint constraint, and an extra vertex K is
// placed at distance omega from every cluster. omega is the given value (mode 1) or
// median(tree weights of the minimum spanning tree of the constrained matrix) *
// omega_scale (mode 2; even count: two-pass binary80 mean of the two middle values). The tree
// and the gains are computed on the (K+1) x (K+1) matrix; the extra vertex and its edges
// are then removed (the remaining edges keep their order and their ids in the enlarged
// catalog; catalog_size is the enlarged one) and the lineages are formed on the
// resulting forest. omega = 0 gives the extra vertex no edges.
// Errors: mode 1 with omega < 0 -> reference_error with kMessageOmegaNegative; NaN or
// infinite omega, a non-finite omega_scale (mode 2) or a negative median-rule omega ->
// unsupported; another mode -> invalid_argument.
Status slingshot_lineages_outgroup(const double* distance_before_floor, int64_t K,
                                   const int64_t* start_clusters, int64_t start_count,
                                   const int64_t* end_clusters, int64_t end_count,
                                   int omega_mode, double omega, double omega_scale,
                                   LineageResult* out, Diagnostics* diagnostics);

}  // namespace tnx_traj::mst
