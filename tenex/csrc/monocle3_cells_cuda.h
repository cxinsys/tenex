// The CUDA stages of the UMAP step and of the cell clusters of the Monocle 3 pathway (monocle3_cells_cuda.cu): the
// exact angular nearest neighbors of every cell, the Lanczos eigenvectors of the spectral start and a deterministic
// parallel gradient descent of the layout. The host orchestration is monocle3_cells_device.cpp.
//
// Every stage plans its device memory from its need and the room of the device (pseudotime_memory.h) and splits its
// work into batches when the whole does not fit; the least unit that does not fit is refused before the stage with
// tenex_memory::DeviceRefusal. No value depends on the batches: each value is computed by one thread in a fixed order.
#pragma once

#include <c10/core/Device.h>

#include <cstdint>
#include <vector>

namespace tnx_pt::mcells_cuda {

// The batches of the last run of each stage (for the tests: a forced small plan must split).
struct PlanReport {
    int64_t knn_query_batches = 0, knn_candidate_chunks = 0;
    int64_t index_query_batches = 0, index_host_rows = 0;
    int64_t layout_node_batches = 0, placement_batches = 0;
    bool spectral_on_device = false;
};
PlanReport& last_plan();

// The k nearest rows of every row of X (n x d row-major binary32) by the angular distance of the Annoy index of the
// exact path (sqrt(max(0, 2 - 2 u.v / sqrt(|u|^2 |v|^2))) with the binary32 sums of its scalar loops), the
// candidates ranked by the distance before the square root and then by id. idx: n x k zero-based, dist: n x k.
void angular_knn(c10::DeviceIndex device, const float* X, int64_t n, int64_t d, int64_t k, int32_t* idx,
                 float* dist);

// The self search of a built angular Annoy index (trajectory/monocle3_cells/angular_index.h: its node array) by every
// row of X (n x d row-major binary32, the rows of the index): the walk of the trees with the priority queue, search_k
// candidates and the k least (distance, id) of the candidates of the host search of the index, so its neighbor lists
// and distances. A query whose queue outgrows its device heap is not searched here: its row is put in `host_rows` (the
// caller searches it on the host).
struct AngularIndexView {
    const unsigned char* nodes = nullptr;
    int64_t node_bytes = 0, node_count = 0, items = 0, leaf_capacity = 0;
    std::vector<int32_t> roots;
};
void angular_index_search(c10::DeviceIndex device, const AngularIndexView& index, const float* X, int64_t n, int64_t d,
                          int64_t k, int64_t search_k, int32_t* idx, float* dist, std::vector<int64_t>* host_rows);

// The eigenvectors of the three largest eigenvalues of the symmetric matrix A (CSR, row_ptr n + 1, binary64), by a
// thick-restart Lanczos method with full reorthogonalisation (basis size `basis`, relative tolerance `tolerance`).
// vectors: n x 3 column-major, values: the three eigenvalues in decreasing order. Returns false when it did not
// converge within max_restarts or when the matrix does not fit the device (the caller then solves on the host).
bool largest_eigenvectors(c10::DeviceIndex device, const int64_t* row_ptr, const int32_t* col, const double* val,
                          int64_t n, int basis, double tolerance, int max_restarts, std::vector<double>* vectors,
                          std::vector<double>* values);

// The stochastic gradient descent of the layout with the arithmetic of the serial method of the exact path, in
// parallel: the directed edges are colored so that the edges of a color touch distinct points (greedy, in edge
// order), and each epoch runs the colors in order, every active edge of a color moving its head and its tail in
// place. The negative samples come from a counter-based generator keyed by the seed, the epoch, the edge and the
// sample (no state shared between the edges) and are read from the layout at the start of the epoch. So a run gives
// the same bits on one GPU model whatever its memory plan (the edges of a color in chunks when they do not fit).
// coords: n x 2 binary32, moved; head, tail, period: the edges of the exact path (layout_edges).
struct LayoutSchedule {
    int64_t n_epochs = 0;
    double alpha = 1.0;
    int negative_sample_rate = 5;
    double a = 0.0, b = 0.0;
    uint64_t seed = 0;
};
void optimize_layout(c10::DeviceIndex device, float* coords, int64_t n, const std::vector<int32_t>& head,
                     const std::vector<int32_t>& tail, const std::vector<float>& period, const LayoutSchedule& schedule);

// The placement of n points into a fixed layout (n_fixed x 2): each point alone moves itself, so one thread runs the
// serial method for each point over its edges in order (row_ptr n + 1, tails and periods by point); the negative
// samples as in optimize_layout, against the fixed layout.
void optimize_placement(c10::DeviceIndex device, float* coords, int64_t n, const float* fixed, int64_t n_fixed,
                        const std::vector<int64_t>& row_ptr, const std::vector<int32_t>& tail,
                        const std::vector<float>& period, const LayoutSchedule& schedule);

}  // namespace tnx_pt::mcells_cuda
