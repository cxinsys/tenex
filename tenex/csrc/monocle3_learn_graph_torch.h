// Python binding of the exact Monocle 3 path (CPU only); see
// monocle3_learn_graph_torch.cpp.
#pragma once

#include <torch/extension.h>

namespace tnx_pt {

pybind11::dict monocle3_exact_cpu_native(
    const torch::Tensor& embedding, const torch::Tensor& clusters,
    const torch::Tensor& partitions, const torch::Tensor& roots,
    const torch::Tensor& rng_state, int64_t seed, const pybind11::object& cell_names,
    bool use_partition, bool close_loop, bool prune_graph, int64_t ncenter,
    int64_t minimal_branch_len, double euclidean_distance_ratio,
    double geodesic_distance_ratio, int64_t maxiter, double eps, double gamma,
    double sigma, double partition_qval, bool return_details);

// Raises the ValueError of monocle3_exact_cpu_native for every input that the exact path
// rejects without numerical work (tnx_traj::mgraph::check_scope); returns otherwise.
void monocle3_exact_check_scope(const torch::Tensor& embedding, const torch::Tensor& clusters,
                                const torch::Tensor& partitions,
                                const pybind11::object& cell_names, bool use_partition,
                                bool close_loop, int64_t ncenter, int64_t maxiter);

void register_monocle3_exact_bindings(pybind11::module& m);

}  // namespace tnx_pt
