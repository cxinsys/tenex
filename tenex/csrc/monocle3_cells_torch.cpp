// Python binding of the UMAP step (reduce_dimension) and of cluster_cells of the Monocle 3 pathway: the exact path
// on the CPU (trajectory/monocle3_cells/) and the CUDA path (monocle3_cells_device.h). This file converts tensors,
// maps statuses to Python errors and runs the native code under the default floating-point state with the GIL
// released.
#include "monocle3_cells_torch.h"

#include <ATen/Context.h>
#include <ATen/Parallel.h>

#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "host_worker_threads.h"
#include "trajectory/common/host_arithmetic.h"
#include "trajectory/monocle3_cells/cell_clusters.h"
#include "trajectory/monocle3_cells/reduce_dimension.h"
#include "trajectory_bridge.h"
#if defined(TENEX_WITH_CUDA)
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include "kernel_stack_stage.h"
#include "memory_refusal.h"
#include "monocle3_cells_cuda.h"
#include "monocle3_cells_device.h"
#endif

namespace tnx_pt {
namespace {

using torch::Tensor;
namespace mc = tnx_traj::mcells;

template <class T>
Tensor host_tensor(const std::vector<T>& values, std::vector<int64_t> shape, c10::ScalarType type) {
    Tensor out = torch::empty(shape, torch::TensorOptions().dtype(type));
    if (!values.empty()) std::memcpy(out.data_ptr(), values.data(), sizeof(T) * values.size());
    return out;
}

void raise_cells_status(tnx_traj::Status status, const tnx_traj::Diagnostics& diagnostics, const char* step) {
    if (status == tnx_traj::Status::ok) return;
    const std::string message = diagnostics.message.empty() ? std::string(step) + ": " + bridge::status_name(status)
                                                            : std::string(step) + ": " + diagnostics.message;
    switch (status) {
        case tnx_traj::Status::invalid_argument:
        case tnx_traj::Status::unsupported:
            throw pybind11::value_error(message);
        case tnx_traj::Status::out_of_memory:
            throw std::bad_alloc();
        default:
            throw std::runtime_error(message);
    }
}

// The row-major binary64 matrix of a host tensor.
Tensor host_rows(const Tensor& input, const char* what, int64_t columns) {
    TORCH_CHECK(input.dim() == 2, what, " must be a cells x dimensions matrix");
    TORCH_CHECK(input.scalar_type() == torch::kFloat64, what, " must be float64");
    TORCH_CHECK(columns < 0 || input.size(1) == columns, what, " must have ", columns, " columns");
    return input.to(torch::kCPU).contiguous();
}

pybind11::dict reduce_result_dict(const mc::ReduceResult& r, int64_t n, bool details) {
    pybind11::dict out;
    out["umap"] = host_tensor(r.umap, {n, 2}, torch::kFloat64);
    out["rng_state"] = host_tensor(r.rng_after, {static_cast<int64_t>(r.rng_after.size())}, torch::kInt32);
    out["start"] = r.start;
    out["layout_kind"] = r.layout_kind;
    out["components"] = r.components;
    out["n_epochs"] = r.n_epochs;
    out["n_epochs_placement"] = r.n_epochs_placement;
    pybind11::dict seconds;
    const char* names[6] = {"index", "search", "graph", "start", "layout", "placement"};
    for (int i = 0; i < 6; ++i) seconds[names[i]] = r.seconds[i];
    out["seconds"] = seconds;
    if (details) {
        const int64_t k = r.knn.k;
        std::vector<int64_t> rows, cols;
        rows.reserve(r.fuzzy.row.size());
        cols.reserve(r.fuzzy.row.size());
        for (int64_t c = 0; c < r.fuzzy.n; ++c)
            for (int64_t e = r.fuzzy.col_ptr[static_cast<size_t>(c)]; e < r.fuzzy.col_ptr[static_cast<size_t>(c + 1)]; ++e) {
                rows.push_back(r.fuzzy.row[static_cast<size_t>(e)]);
                cols.push_back(c);
            }
        out["knn_index"] = host_tensor(r.knn.idx, {n, k}, torch::kInt32).to(torch::kInt64);
        out["knn_distance"] = host_tensor(r.knn_dist, {n, k}, torch::kFloat64);
        out["sigma"] = host_tensor(r.layout_strengths.sigma, {n}, torch::kFloat64);
        out["rho"] = host_tensor(r.layout_strengths.rho, {n}, torch::kFloat64);
        out["placement_sigma"] = host_tensor(r.placement_strengths.sigma, {n}, torch::kFloat64);
        out["placement_rho"] = host_tensor(r.placement_strengths.rho, {n}, torch::kFloat64);
        out["graph_row"] = host_tensor(rows, {static_cast<int64_t>(rows.size())}, torch::kInt64);
        out["graph_col"] = host_tensor(cols, {static_cast<int64_t>(cols.size())}, torch::kInt64);
        out["graph_weight"] = host_tensor(r.fuzzy.value, {static_cast<int64_t>(r.fuzzy.value.size())}, torch::kFloat64);
        out["initial_coordinates"] = host_tensor(r.start_coords, {n, 2}, torch::kFloat64);
        out["layout"] = host_tensor(r.layout, {n, 2}, torch::kFloat64);
    }
    return out;
}

pybind11::dict cluster_result_dict(const mc::ClusterResult& c, int64_t n, bool details) {
    pybind11::dict out;
    out["clusters"] = host_tensor(c.clusters, {n}, torch::kInt32);
    out["partitions"] = host_tensor(c.partitions, {n}, torch::kInt32);
    out["n_clusters"] = c.leiden.communities;
    out["n_partitions"] = c.partition_count;
    out["modularity"] = c.leiden.modularity;
    out["quality"] = c.leiden.quality;
    out["k"] = c.k;
    pybind11::dict seconds;
    seconds["graph"] = c.seconds[0];
    seconds["communities"] = c.seconds[1];
    seconds["partitions"] = c.seconds[2];
    out["seconds"] = seconds;
    if (details) {
        const int64_t edges = static_cast<int64_t>(c.edge_from.size());
        out["edge_from"] = host_tensor(c.edge_from, {edges}, torch::kInt32).to(torch::kInt64);
        out["edge_to"] = host_tensor(c.edge_to, {edges}, torch::kInt32).to(torch::kInt64);
        out["knn_distance"] = host_tensor(c.knn_dist, {n, c.k}, torch::kFloat64);
        const int64_t kk = c.leiden.communities;
        if (!c.num_links.empty()) {
            out["partition_num_links"] = host_tensor(c.num_links, {kk, kk}, torch::kFloat64).t().contiguous();
            out["partition_qvalues"] = host_tensor(c.qvalues, {kk, kk}, torch::kFloat64).t().contiguous();
        } else {
            out["partition_num_links"] = pybind11::none();
            out["partition_qvalues"] = pybind11::none();
        }
    }
    return out;
}

}  // namespace

pybind11::dict monocle3_reduce_dimension_native(const Tensor& pcs_input, int64_t n_neighbors, int64_t n_trees,
                                                int64_t search_k, int64_t seed, int64_t n_epochs, bool return_details,
                                                int64_t device, bool exact_neighbors, int64_t parallel_layout) {
    const Tensor pcs = host_rows(pcs_input, "the principal components", -1);
    const int64_t n = pcs.size(0), d = pcs.size(1);
    TORCH_CHECK(n >= 2 && d >= 1, "the principal components must hold at least 2 cells and 1 dimension");
    TORCH_CHECK(n <= std::numeric_limits<int32_t>::max(), "too many cells");
    if (seed <= std::numeric_limits<int32_t>::min() || seed > std::numeric_limits<int32_t>::max())
        throw pybind11::value_error("seed must be a signed 32-bit integer other than INT32_MIN");
    mc::ReduceSettings settings;
    settings.n_neighbors = n_neighbors;
    settings.n_trees = static_cast<int32_t>(n_trees);
    settings.search_k = search_k;
    settings.seed = static_cast<int32_t>(seed);
    settings.n_epochs = n_epochs;
    settings.keep_details = return_details;
    settings.threads = bridge::host_threads();
    TORCH_CHECK(!exact_neighbors || device >= 0, "the exact neighbor search is an option of the CUDA path");
    settings.exact_neighbors = exact_neighbors;
    TORCH_CHECK(parallel_layout <= 0 || device >= 0, "the parallel layout is an option of the CUDA path");
    settings.parallel_layout = static_cast<int>(parallel_layout);
    mc::ReduceResult result;
    tnx_traj::Status status = tnx_traj::Status::ok;
    tnx_traj::Diagnostics diagnostics;
    const tnx_traj::HostThreads call_threads(settings.threads);
    const tnx_traj::StopScope stop(&bridge::stop_requested);
    if (device < 0) {
        pybind11::gil_scoped_release release;
        const tnx_traj::HostArithmeticScope arithmetic;
        try {
            status = mc::reduce_dimension_umap(pcs.data_ptr<double>(), n, d, settings, &result, &diagnostics);
        } catch (const tnx_traj::Stopped&) {
        }
    } else {
#if defined(TENEX_WITH_CUDA)
        const tenex_stack::StageEntry stage;
        at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
        TORCH_CHECK(device < c10::cuda::device_count(), "the CUDA UMAP step needs a valid GPU index");
        std::exception_ptr failure;
        {
            pybind11::gil_scoped_release release;
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            const tnx_traj::HostArithmeticScope arithmetic;
            try {
                status = mcells_device::reduce_dimension(static_cast<c10::DeviceIndex>(device), pcs.data_ptr<double>(),
                                                         n, d, settings, &result, &diagnostics);
            } catch (const tnx_traj::Stopped&) {
            } catch (...) {
                failure = std::current_exception();
            }
        }
        if (stop.stopped()) bridge::raise_pending_error();
        if (failure) std::rethrow_exception(failure);
#else
        throw std::runtime_error("this TENEX extension has no CUDA path");
#endif
    }
    if (stop.stopped()) bridge::raise_pending_error();
    bridge::emit_warnings(diagnostics);
    raise_cells_status(status, diagnostics, "Monocle 3 reduce_dimension (UMAP)");
    return reduce_result_dict(result, n, return_details);
}

pybind11::dict monocle3_cluster_cells_native(const Tensor& umap_input, int64_t k, double resolution, int64_t num_iter,
                                             int64_t random_seed, double partition_qval, bool return_details,
                                             int64_t device, bool exact_neighbors) {
    const Tensor umap = host_rows(umap_input, "the UMAP coordinates", 2);
    const int64_t n = umap.size(0);
    TORCH_CHECK(n <= std::numeric_limits<int32_t>::max(), "too many cells");
    TORCH_CHECK(random_seed >= 1 && random_seed <= std::numeric_limits<int32_t>::max(),
                "random_seed must be an integer from 1 to 2**31 - 1");
    mc::ClusterSettings settings;
    settings.k = k;
    settings.leiden.resolution = resolution;
    settings.leiden.iterations = num_iter;
    settings.leiden.seed = static_cast<uint32_t>(random_seed);
    settings.partition_qval = partition_qval;
    settings.threads = bridge::host_threads();
    TORCH_CHECK(!exact_neighbors || device >= 0, "the exact neighbor search is an option of the CUDA path");
    mc::ClusterResult result;
    tnx_traj::Status status = tnx_traj::Status::ok;
    tnx_traj::Diagnostics diagnostics;
    const tnx_traj::HostThreads call_threads(settings.threads);
    const tnx_traj::StopScope stop(&bridge::stop_requested);
    std::exception_ptr failure;
    {
#if defined(TENEX_WITH_CUDA)
        std::optional<tenex_stack::StageEntry> stage;
        if (device >= 0) {
            stage.emplace();
            at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
            TORCH_CHECK(device < c10::cuda::device_count(), "the CUDA cluster_cells needs a valid GPU index");
        }
#endif
        pybind11::gil_scoped_release release;
        const tnx_traj::HostArithmeticScope arithmetic;
        try {
            if (device < 0) {
                status = mc::cluster_cells(umap.data_ptr<double>(), n, settings, &result, &diagnostics);
            } else {
#if defined(TENEX_WITH_CUDA)
                const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
                status = mcells_device::cluster_cells(static_cast<c10::DeviceIndex>(device), umap.data_ptr<double>(), n,
                                                      settings, exact_neighbors, &result, &diagnostics);
#else
                throw std::runtime_error("this TENEX extension has no CUDA path");
#endif
            }
        } catch (const tnx_traj::Stopped&) {
        } catch (...) {
            failure = std::current_exception();
        }
    }
    if (stop.stopped()) bridge::raise_pending_error();
    if (failure) std::rethrow_exception(failure);
    bridge::emit_warnings(diagnostics);
    raise_cells_status(status, diagnostics, "Monocle 3 cluster_cells");
    return cluster_result_dict(result, n, return_details);
}

void register_monocle3_cells_bindings(pybind11::module& m) {
    m.def("monocle3_reduce_dimension_native", &monocle3_reduce_dimension_native,
          "Monocle 3 1.4.27 reduce_dimension (UMAP) of principal components: exact on the CPU (device -1), the main "
          "results on a CUDA device; returns the stored coordinates and the generator state after the step");
    m.def("monocle3_cluster_cells_native", &monocle3_cluster_cells_native,
          "Monocle 3 1.4.27 cluster_cells (Leiden CPM, partitions) of UMAP coordinates: exact on the CPU (device -1); "
          "on a CUDA device the neighbor search of the same index on the GPU (the same graph)");
#if defined(TENEX_WITH_CUDA)
    // (the batches of the last CUDA UMAP call of this thread, for the tests)
    m.def("last_umap_plan", []() {
        const mcells_cuda::PlanReport& report = mcells_cuda::last_plan();
        pybind11::dict out;
        out["knn_query_batches"] = report.knn_query_batches;
        out["knn_candidate_chunks"] = report.knn_candidate_chunks;
        out["layout_node_batches"] = report.layout_node_batches;
        out["placement_batches"] = report.placement_batches;
        out["index_query_batches"] = report.index_query_batches;
        out["index_host_rows"] = report.index_host_rows;
        out["spectral_on_device"] = report.spectral_on_device;
        return out;
    });
#endif
}

}  // namespace tnx_pt
