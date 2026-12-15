// Tiled approximate SimplePPT core: the algorithm of monocle3_principal_graph_native with
// memory that grows as O(N D + K D) plus one tile, instead of the N x K and K x K matrices
// of the dense path. The passes over the cells run on the CPU or on one GPU (Engine), the
// steps over the K principal points run on the host (Lloyd update, spanning tree from the
// points, tree-structured solve). The results do not depend on the tile size, the device or
// the GPU model: every sum has a fixed order (sum convention in
// tiled_principal_graph_core.h) and every operation is shared host/device arithmetic.
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "trajectory/cluster_tree/cluster_tree.h"

namespace tnx_pt::tiled_graph {

struct Options {
    int64_t n_nodes = 0;
    int64_t kmeans_iterations = 0;
    int64_t max_iterations = 0;
    double eps = 0.0;
    double gamma = 0.0;
    double sigma = 0.0;
    int64_t tile_cells = 0;   // cells per tile of the soft sums; 0: automatic
};

// The passes over the cells. x is N x D binary64, contiguous, on the device of the engine;
// centers are K x D row-major on the host.
class Engine {
public:
    virtual ~Engine() = default;
    // Lloyd step: every cell joins its nearest center (first minimum in center order); per
    // center the number of member cells and the sums of their coordinates.
    virtual void kmeans_sums(const std::vector<double>& centers, std::vector<double>* sums,
                             std::vector<int64_t>* counts) = 0;
    // Soft assignment: per cell the minimum squared distance m and the normalizer
    // Z = sum_j exp(-(d_j - m) / sigma) (kept for soft_sums); returns the sum over cells of
    // log(Z) - m / sigma.
    virtual double soft_normalizers(const std::vector<double>& centers) = 0;
    // Responsibility sums s_j = sum_i r_ij and b_jt = sum_i r_ij x_it (K and K x D), with
    // r_ij = exp(-(d_ij - m_i) / sigma) / Z_i from the last soft_normalizers.
    virtual void soft_sums(const std::vector<double>& centers, std::vector<double>* s,
                           std::vector<double>* b) = 0;
    // Whether the normalizer Z of every cell of the last soft_normalizers equals `value`.
    virtual bool every_normalizer_equals(double value) = 0;
    // Spanning tree of the centers on the device, the tree of points_spanning_tree_ordered
    // (the one minimum spanning tree under the order by weight, smaller index, larger index):
    // returns false when the engine has no such step or the points give no edge, and the
    // host computes it then.
    virtual bool spanning_tree(const std::vector<double>& centers,
                               tnx_traj::mst::PointTree* tree) {
        (void)centers;
        (void)tree;
        return false;
    }
    // Closest edge of every cell (first minimum in edge order) for edges from a (E x D) along
    // ab (E x D) with squared lengths len2 (E): edge index, fraction, squared distance.
    virtual void project(const std::vector<double>& a, const std::vector<double>& ab,
                         const std::vector<double>& len2, torch::Tensor* best_edge,
                         torch::Tensor* best_fraction, torch::Tensor* best_d2) = 0;
};

std::unique_ptr<Engine> make_cpu_engine(const torch::Tensor& x, int64_t n_nodes, double sigma,
                                        int64_t tile_cells);
#if defined(TENEX_WITH_CUDA)
std::unique_ptr<Engine> make_cuda_engine(const torch::Tensor& x, int64_t n_nodes, double sigma,
                                         int64_t tile_cells);
// Coordinate sums of the cells of every center (x: N x D binary64 on a CUDA device, assignment:
// N center indices in [0, k), int64): each sum adds the rows of the member cells one after the
// other in cell order from +0, the order of a serial accumulation on the host, so every run
// gives the same bits. Returns K x D binary64 on the device of x (zero rows for centers without
// cells).
torch::Tensor member_sums_in_cell_order_cuda(const torch::Tensor& x, const torch::Tensor& assignment,
                                             int64_t k);
#endif

struct Result {
    std::vector<double> centers;           // K x D
    tnx_traj::mst::PointTree tree;          // tree of the final principal points
    std::vector<double> edge_lengths;       // per tree edge
    std::vector<double> objectives;
    int64_t iterations = 0;
    torch::Tensor best_edge, best_fraction, best_d2;
};

// The PointTree of a list of accepted edges (pairs in either order), as the host scans build it.
tnx_traj::mst::PointTree tree_from_edges(const std::vector<tnx_traj::mst::Edge>& accepted,
                                         int64_t k);

// x: N x D binary64, contiguous, finite, on the CPU or a CUDA device.
Result run(const torch::Tensor& x, const Options& options);

// The spanning tree of points (K x D binary64, contiguous, finite, on the CPU or a CUDA
// device) by the spanning tree step of the engine of their device: the tree of
// points_spanning_tree_ordered. Throws when the points give no edge.
tnx_traj::mst::PointTree points_tree(const torch::Tensor& points);

// Throws when a squared distance between two of the points (K rows of D finite binary64
// coordinates) can exceed the range of trajectory/common/coordinate_range.h: the squared
// diagonal of their bounding box is above the limit. Overflowed squared distances are all
// equal, so a spanning tree taken from them is not the minimum spanning tree of the points.
void require_tree_points_in_range(const double* points, int64_t k, int64_t d);

}  // namespace tnx_pt::tiled_graph
