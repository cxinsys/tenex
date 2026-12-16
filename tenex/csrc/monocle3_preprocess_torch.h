// Python binding of estimate_size_factors() and preprocess_cds(method = "PCA" or "LSI") of the Monocle 3 pathway; see
// monocle3_preprocess_torch.cpp.
#pragma once

#include <torch/extension.h>

namespace tnx_pt {

// The counts: n_cells x n_genes in compressed rows (row_ptr int64 n_cells + 1, col int32, value float64), host tensors.
// device -1: the host path on the CPU; a GPU index: the CUDA path. method 0: "PCA", 1: "LSI".
pybind11::dict monocle3_size_factors_native(const torch::Tensor& row_ptr, const torch::Tensor& col,
                                            const torch::Tensor& value, int64_t n_genes, bool round_exprs,
                                            int64_t method, int64_t device);

pybind11::dict monocle3_preprocess_native(const torch::Tensor& row_ptr, const torch::Tensor& col,
                                          const torch::Tensor& value, int64_t n_genes,
                                          const torch::Tensor& size_factors, int64_t method, int64_t num_dim,
                                          int64_t norm_method, bool pseudo_count_given, double pseudo_count,
                                          bool scaling,
                                          const torch::Tensor& use_genes, bool use_genes_given, bool return_details,
                                          int64_t device);

void register_monocle3_preprocess_bindings(pybind11::module& m);

}  // namespace tnx_pt
