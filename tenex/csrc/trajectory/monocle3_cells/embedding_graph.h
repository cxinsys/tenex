// The fuzzy neighbor graph of the UMAP step of Monocle 3 1.4.27 reduce_dimension with its defaults:
// the cosine distances of the neighbor lists, the bandwidth sigma and offset rho of every cell, the membership
// strengths, their fuzzy union, the connected components, the pruning by the epoch count and the edge list with
// its sampling periods; and the graph of the stored-coordinate step (the same cells placed into the fixed layout).
//
// The running means are kept in the x87 extended format (long double on x86-64 Linux), the rest in binary64,
// exp from the C library. Host only, reentrant, never throws.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mcells {

// The curve constants a and b of the defaults (min_dist 0.1, spread 1).
constexpr double kCurveA = 0x1.93b2910df3d69p+0;
constexpr double kCurveB = 0x1.ca456b5e9829cp-1;

// The cosine distances 0.5 * a * a of the binary32 angular distances a (n x k row-major).
void cosine_distances(const float* angular, int64_t count, double* out);

// sigma and rho of every cell and the membership strength of every neighbor (n x k row-major), for
// local_connectivity 1 (the graph of the layout) or 0 (the graph of the placement), bandwidth 1. The rows run on up
// to `threads` threads (independent rows).
struct Strengths {
    std::vector<double> sigma, rho, weight;
};
Status membership_strengths(const double* dist, int64_t n, int64_t k, int local_connectivity, int64_t threads,
                            Strengths* out);

// A sparse matrix in compressed columns (rows ascending in each column).
struct Csc {
    int64_t n = 0;
    std::vector<int64_t> col_ptr;    // n + 1
    std::vector<int32_t> row;
    std::vector<double> value;
};

// The fuzzy union V = P + P^T - P o P^T of the strengths P(i, idx[i][j]) = w, without the diagonal and the zero
// entries. V is symmetric.
Status fuzzy_union(const int32_t* idx, const double* weight, int64_t n, int64_t k, Csc* out);

// The connected components of the graph of the nonzero entries of a symmetric matrix.
int64_t component_count(const Csc& v);

// The edges of the optimization: the entries of V of at least max(V) / n_epochs in column-major order, head the row,
// tail the column, with their binary32 sampling periods n_epochs / (n_epochs * (w / max)).
struct EdgeList {
    std::vector<int32_t> head, tail;
    std::vector<float> period;
    double max_weight = 0.0;
};
Status layout_edges(const Csc& v, int64_t n_epochs, EdgeList* out);

// The graph of the placement step G(i, idx[i][j]) = w (rows placed cells, columns layout cells; no symmetrisation,
// the diagonal kept) as its edges, pruned and ordered as layout_edges orders the edges of V.
Status placement_edges(const int32_t* idx, const double* weight, int64_t n, int64_t k, int64_t n_epochs,
                       EdgeList* out);

}  // namespace tnx_traj::mcells
