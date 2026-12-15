// Python binding of the UMAP step and of cluster_cells of the Monocle 3 pathway; see monocle3_cells_torch.cpp.
#pragma once

#include <torch/extension.h>

namespace tnx_pt {

// pcs: cells x dimensions float64. device -1: the exact path on the CPU; a GPU index: the CUDA path.
pybind11::dict monocle3_reduce_dimension_native(const torch::Tensor& pcs, int64_t n_neighbors, int64_t n_trees,
                                                int64_t search_k, int64_t seed, int64_t n_epochs, bool return_details,
                                                int64_t device, bool exact_neighbors, int64_t parallel_layout);

// umap: cells x 2 float64.
pybind11::dict monocle3_cluster_cells_native(const torch::Tensor& umap, int64_t k, double resolution, int64_t num_iter,
                                             int64_t random_seed, double partition_qval, bool return_details,
                                             int64_t device, bool exact_neighbors);

void register_monocle3_cells_bindings(pybind11::module& m);

}  // namespace tnx_pt
