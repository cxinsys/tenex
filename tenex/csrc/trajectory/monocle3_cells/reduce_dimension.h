// Monocle 3 1.4.27 reduce_dimension(reduction_method = "UMAP") with its defaults, on the CPU, with the results of
// the reference for the same input bit for bit: the random-number stream set from the seed (2016), the UMAP layout of
// the principal components (angular neighbors, fuzzy graph, spectral or principal-component start, stochastic
// gradient descent), the stream set from the seed again, and the placement of the same cells into the fixed layout,
// whose coordinates Monocle stores. The generator state after the step is the state that learn_graph starts from.
//
// Host only, reentrant, never throws (Stopped from a stopped host call excepted).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../common/traj_common.h"
#include "../reference_rng/reference_rng.h"
#include "angular_index.h"
#include "embedding_graph.h"

namespace tnx_traj::mcells {

struct ReduceSettings {
    int64_t n_neighbors = 15;
    int32_t n_trees = 50;
    int64_t search_k = -1;           // -1: 2 * n_neighbors * n_trees
    int32_t seed = 2016;
    int64_t n_epochs = -1;           // -1: 500 for at most 10,000 cells, else 200
    int64_t threads = 1;             // the neighbor search and the strengths (the results do not depend on it)
    bool keep_details = false;       // keep the intermediates in the result
    // (the CUDA path) the exact nearest cells by the angular distance of the index instead of the search of the
    // Annoy index of the exact path (the same lists wherever that index finds the nearest cells; no index to build)
    bool exact_neighbors = false;
    // (the CUDA path) the layout and the placement: 0 the serial gradient descent of the exact path on the host (with
    // the start of the exact path), 1 the parallel descent on the GPU, -1 the serial one up to kSerialLayoutCells
    // cells, else the parallel one
    int parallel_layout = -1;
};

// The cells up to which the CUDA path runs the serial layout of the exact path by default (its host time grows with
// the cells: about 20 s for 100,000 cells and 50 s for 200,000 on one core).
constexpr int64_t kSerialLayoutCells = 200000;

struct ReduceResult {
    int64_t n = 0, n_epochs = 0, n_epochs_placement = 0;
    std::vector<double> umap;                 // n x 2 row-major: the stored coordinates
    std::vector<int32_t> rng_after;           // the generator state after the step (626 words)
    std::string start;                        // "spectral", "pca" or "random"
    std::string layout_kind = "serial";       // "serial" (the method of the exact path) or "parallel" (CUDA path)
    int64_t components = 0;
    // details (keep_details)
    AngularKnn knn;
    std::vector<double> knn_dist;             // n x k cosine distances
    Strengths layout_strengths, placement_strengths;
    Csc fuzzy;
    EdgeList layout_edges, placement_edges;
    std::vector<double> start_coords;         // n x 2 row-major
    std::vector<double> layout;               // n x 2 row-major, the centered layout
    std::vector<double> eigenvalues;
    // the wall-clock seconds of the stages (index, search, graph, start, layout, placement)
    double seconds[6] = {0, 0, 0, 0, 0, 0};
};

// X: n x d row-major principal components (binary64).
Status reduce_dimension_umap(const double* X, int64_t n, int64_t d, const ReduceSettings& settings,
                             ReduceResult* out, Diagnostics* diagnostics);

// The parts of the step after the neighbor search, for a search made elsewhere (the CUDA path reuses the
// placement): the layout from the given lists (zero-based ids, binary32 angular distances, n x k row-major).
Status reduce_dimension_from_knn(const double* X, int64_t n, int64_t d, const AngularKnn& knn,
                                 const ReduceSettings& settings, ReduceResult* out, Diagnostics* diagnostics);

}  // namespace tnx_traj::mcells
