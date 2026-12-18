// Python binding of the exact Monocle 3 path (CPU only).
//
// This file converts tensors and Python objects, maps statuses to Python errors and runs
// the native Monocle 3 path (tnx_traj::mgraph::run_exact in tenex/csrc/trajectory/) under
// the default floating-point state with the GIL released. The native path computes
// Monocle 3 1.4.27 learn_graph (partition loop, k-means initialization, SimplePPT,
// connect_tips with the Louvain random draws, prune_tree) and order_cells, with the
// Mersenne-Twister random-number stream of the reference. BLAS and LAPACK come from the
// native reproduction of OpenBLAS 0.3.33 (monocle3_blas_provider.h).
#include "monocle3_learn_graph_torch.h"

#include <ATen/Context.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "trajectory/reference_rng/kmeans_scan.h"
#include "trajectory/principal_graph/soft_window.h"
#include "trajectory/reference_rng/reference_rng.h"
#include "trajectory/monocle3_graph/monocle3_pipeline.h"
#include "trajectory/monocle3_graph/monocle3_scope.h"
#include "trajectory_bridge.h"
#include "monocle3_blas_provider.h"
#include "test_hooks.h"
#if defined(TENEX_WITH_CUDA)
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include "kernel_stack_stage.h"
#include "memory_refusal.h"
#include "monocle3_cuda.h"
#include "monocle3_plan_report.h"
#include "trajectory/monocle3_graph/monocle3_device.h"
#endif

namespace tnx_pt {
namespace {

using torch::Tensor;

std::vector<int32_t> one_based_labels(const Tensor& labels, int64_t cells, const char* what) {
    TORCH_CHECK(labels.dim() == 1 && labels.numel() == cells, what,
                " must contain one label per cell");
    Tensor values = labels.to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* data = values.data_ptr<int64_t>();
    std::vector<int32_t> out(static_cast<size_t>(cells));
    for (int64_t i = 0; i < cells; ++i) {
        if (data[i] < 1 || data[i] > std::numeric_limits<int32_t>::max())
            throw pybind11::value_error(std::string(what) +
                                        " must be one-based integer codes (1 to 2**31 - 1)");
        out[static_cast<size_t>(i)] = static_cast<int32_t>(data[i]);
    }
    return out;
}

Tensor double_tensor(const std::vector<double>& values, std::vector<int64_t> shape) {
    Tensor out = torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat64));
    if (!values.empty())
        std::memcpy(out.data_ptr<double>(), values.data(), sizeof(double) * values.size());
    return out;
}

// A float64 tensor that takes over the storage of values (no copy; for the large
// SimplePPT assignments of the details).
Tensor double_tensor_moved(std::vector<double>&& values, std::vector<int64_t> shape) {
    if (values.empty()) return torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat64));
    auto* holder = new std::vector<double>(std::move(values));
    return torch::from_blob(holder->data(), shape, [holder](void*) { delete holder; },
                            torch::TensorOptions().dtype(torch::kFloat64));
}

Tensor int32_tensor(const std::vector<int32_t>& values) {
    Tensor out = torch::empty({static_cast<int64_t>(values.size())},
                              torch::TensorOptions().dtype(torch::kInt32));
    if (!values.empty())
        std::memcpy(out.data_ptr<int32_t>(), values.data(), sizeof(int32_t) * values.size());
    return out;
}

pybind11::list string_list(const std::vector<std::string>& values) {
    pybind11::list out;
    for (const std::string& value : values) out.append(pybind11::str(value));
    return out;
}

// Cell names as strings (false for None); one name per cell.
bool string_vector(const pybind11::object& input, int64_t cells, std::vector<std::string>* out) {
    out->clear();
    if (input.is_none()) return false;
    for (auto item : pybind11::iterable(input))
        out->push_back(pybind11::cast<std::string>(pybind11::str(item)));
    TORCH_CHECK(static_cast<int64_t>(out->size()) == cells,
                "cell_names must contain one name per cell");
    return true;
}

void raise_status(tnx_traj::Status status, const tnx_traj::Diagnostics& diagnostics) {
    switch (status) {
        case tnx_traj::Status::ok:
            return;
        case tnx_traj::Status::reference_error:
            throw std::runtime_error(diagnostics.message.empty()
                                         ? std::string("Monocle 3: the reference stops with an error")
                                         : diagnostics.message);
        case tnx_traj::Status::invalid_argument:
            throw pybind11::value_error(
                diagnostics.message.empty() ? std::string("Monocle 3: invalid argument")
                                            : "Monocle 3: invalid argument: " + diagnostics.message);
        case tnx_traj::Status::unsupported:
            throw pybind11::value_error(
                diagnostics.message.empty()
                    ? std::string("Monocle 3: input outside the supported reference scope: a "
                                  "quantity of learn_graph is not finite or leaves the range "
                                  "that the reference handles, which an embedding at a very "
                                  "large or very small scale for the given sigma and gamma "
                                  "causes. Rescale the embedding or change sigma and gamma")
                    : "Monocle 3: input outside the supported reference scope: " +
                          diagnostics.message);
        default:
            throw std::runtime_error(std::string("Monocle 3: ") +
                                     bridge::status_name(status) +
                                     (diagnostics.message.empty() ? "" : " (" + diagnostics.message + ")"));
    }
}

}  // namespace

namespace {

// The parsed inputs of a Monocle 3 call (both paths).
struct Inputs {
    int64_t cells = 0;
    Tensor embedding;                    // column-major cells x 2 (a contiguous 2 x cells tensor)
    std::vector<int32_t> clusters, partitions;
    std::vector<int64_t> roots;
    tnx_traj::reference_rng::RngState state;
    std::vector<std::string> cell_names;
    bool have_names = false;
    tnx_traj::mgraph::ExactSettings settings;
};

Inputs parse_inputs(const Tensor& embedding_input, const Tensor& clusters_input,
                    const Tensor& partitions_input, const Tensor& roots_input,
                    const Tensor& rng_state_input, int64_t seed, const pybind11::object& cell_names_input,
                    bool use_partition, bool close_loop, bool prune_graph, int64_t ncenter,
                    int64_t minimal_branch_len, double euclidean_distance_ratio,
                    double geodesic_distance_ratio, int64_t maxiter, double eps, double gamma,
                    double sigma, double partition_qval, const char* path) {
    TORCH_CHECK(!embedding_input.is_cuda(), "the ", path, " takes the embedding on the CPU");
    TORCH_CHECK(embedding_input.dim() == 2 && embedding_input.size(1) == 2,
                "embedding must be a cells x 2 UMAP matrix");
    TORCH_CHECK(embedding_input.scalar_type() == torch::kFloat64,
                "the ", path, " requires a float64 embedding");
    Inputs in;
    in.cells = embedding_input.size(0);
    const int64_t cells = in.cells;
    TORCH_CHECK(cells >= 3, "embedding must contain at least three cells");
    TORCH_CHECK(cells <= std::numeric_limits<int32_t>::max(), "too many cells");
    // The native path stores the embedding column-major (cells x 2): transpose the row-major tensor.
    in.embedding = embedding_input.transpose(0, 1).contiguous();
    in.clusters = one_based_labels(clusters_input, cells, "clusters");
    in.partitions = one_based_labels(partitions_input, cells, "partitions");
    TORCH_CHECK(roots_input.dim() == 1 && roots_input.numel() >= 1,
                "root_cells must contain at least one cell");
    Tensor root_values = roots_input.to(torch::kCPU, torch::kInt64).contiguous();
    in.roots.assign(root_values.data_ptr<int64_t>(), root_values.data_ptr<int64_t>() + root_values.numel());
    for (const int64_t root : in.roots)
        if (root < 0 || root >= cells)
            throw pybind11::index_error("root cell outside the cell range");

    tnx_traj::Status status;
    tnx_traj::Diagnostics diagnostics;
    if (rng_state_input.numel() > 0) {
        TORCH_CHECK(rng_state_input.dim() == 1 && rng_state_input.numel() == tnx_traj::reference_rng::kStateWords &&
                        rng_state_input.scalar_type() == torch::kInt32,
                    "rng_state must be the int32[626] generator state");
        Tensor words = rng_state_input.to(torch::kCPU).contiguous();
        status = tnx_traj::reference_rng::RngState::from_vector(words.data_ptr<int32_t>(), &in.state);
        if (status != tnx_traj::Status::ok)
            throw pybind11::value_error(
                "rng_state is not a Mersenne-Twister state with inversion normals and rejection "
                "sampling (kind 10403, position from 0 to 624 or above 625, Mersenne-Twister words not all zero)");
    } else {
        if (seed <= std::numeric_limits<int32_t>::min() || seed > std::numeric_limits<int32_t>::max())
            throw pybind11::value_error("random_seed must be a signed 32-bit integer other than INT32_MIN");
        status = tnx_traj::reference_rng::RngState::from_seed(static_cast<int32_t>(seed), &in.state);
        raise_status(status, diagnostics);
    }
    in.have_names = string_vector(cell_names_input, cells, &in.cell_names);

    tnx_traj::mgraph::ExactSettings& settings = in.settings;
    settings.use_partition = use_partition;
    settings.close_loop = close_loop;
    settings.prune_graph = prune_graph;
    settings.ncenter = ncenter;
    settings.minimal_branch_len = minimal_branch_len;
    settings.euclidean_distance_ratio = euclidean_distance_ratio;
    settings.geodesic_distance_ratio = geodesic_distance_ratio;
    settings.maxiter = maxiter;
    settings.eps = eps;
    settings.gamma = gamma;
    settings.sigma = sigma;
    settings.partition_qval = partition_qval;
    return in;
}

// The outputs of a Monocle 3 call (both paths): host tensors, names and the per-partition details.
pybind11::dict result_dict(tnx_traj::mgraph::ExactResult& result, const tnx_traj::reference_rng::RngState& state,
                           int64_t cells, bool return_details) {
    const int64_t points = static_cast<int64_t>(result.principal_point_names.size());
    pybind11::dict out;
    out["pseudotime"] = double_tensor(result.pseudotime, {cells});
    // principal_points is 2 x K column-major and projection 2 x cells column-major,
    // which are the row-major K x 2 and cells x 2 tensors.
    out["principal_points"] = double_tensor(result.principal_points, {points, 2});
    out["principal_point_names"] = string_list(result.principal_point_names);
    out["principal_graph_vertices"] = string_list(result.principal_graph_vertices);
    pybind11::list edges;
    for (const auto& edge : result.principal_graph_edges)
        edges.append(pybind11::make_tuple(edge.first, edge.second));
    out["principal_graph_edges"] = edges;
    out["closest_vertex"] = int32_tensor(result.closest_vertex);
    out["projection"] = double_tensor(result.projection, {cells, 2});
    out["projected_graph_vertices"] = string_list(result.projected_graph.vertex_names);
    Tensor graph_edges = torch::empty({static_cast<int64_t>(result.projected_graph.edges.size()), 2},
                                      torch::TensorOptions().dtype(torch::kInt64));
    int64_t* edge_data = graph_edges.data_ptr<int64_t>();
    for (size_t e = 0; e < result.projected_graph.edges.size(); ++e) {
        edge_data[2 * e] = result.projected_graph.edges[e].first;
        edge_data[2 * e + 1] = result.projected_graph.edges[e].second;
    }
    out["projected_graph_edges"] = graph_edges;
    out["projected_graph_edge_weights"] = double_tensor(
        result.projected_graph.weights, {static_cast<int64_t>(result.projected_graph.weights.size())});
    out["root_pr_nodes"] = string_list(result.root_pr_nodes);
    std::vector<int32_t> words(tnx_traj::reference_rng::kStateWords);
    state.to_vector(words.data());
    out["rng_state_after"] = int32_tensor(words);
    if (return_details) {
        pybind11::list traces;
        for (auto& trace : result.partitions) {
            pybind11::dict part;
            const auto flat = [](const std::vector<double>& v) {
                return double_tensor(v, {static_cast<int64_t>(v.size())});
            };
            part["kmeans_cluster"] = int32_tensor(trace.kmeans_cluster);
            part["kmeans_centers"] = flat(trace.kmeans_centers);
            part["medioids"] = flat(trace.medioids);
            part["C0"] = flat(trace.C0);
            part["C"] = flat(trace.C);
            part["W"] = flat(trace.W);
            const int64_t assignment_size = static_cast<int64_t>(trace.P.size());
            part["P"] = double_tensor_moved(std::move(trace.P), {assignment_size});
            part["objectives"] = flat(trace.objectives);
            part["loop_tree"] = flat(trace.loop_tree);
            part["pruned_tree"] = flat(trace.pruned_tree);
            part["pruned_names"] = string_list(trace.pruned_names);
            part["rng_at_core_entry"] = int32_tensor(trace.rng_at_core_entry);
            traces.append(part);
        }
        out["partitions"] = traces;
    }
    return out;
}

}  // namespace

pybind11::dict monocle3_exact_cpu_native(
        const Tensor& embedding_input, const Tensor& clusters_input,
        const Tensor& partitions_input, const Tensor& roots_input,
        const Tensor& rng_state_input, int64_t seed, const pybind11::object& cell_names_input,
        bool use_partition, bool close_loop, bool prune_graph, int64_t ncenter,
        int64_t minimal_branch_len, double euclidean_distance_ratio,
        double geodesic_distance_ratio, int64_t maxiter, double eps, double gamma,
        double sigma, double partition_qval, bool return_details) {
    TORCH_CHECK(!embedding_input.is_cuda(), "the exact Monocle 3 path runs on the CPU only");
    Inputs in = parse_inputs(embedding_input, clusters_input, partitions_input, roots_input, rng_state_input, seed,
                             cell_names_input, use_partition, close_loop, prune_graph, ncenter, minimal_branch_len,
                             euclidean_distance_ratio, geodesic_distance_ratio, maxiter, eps, gamma, sigma,
                             partition_qval, "exact Monocle 3 path");
    // The cell-level steps run on as many threads of the host pool as the documented setting,
    // torch.get_num_threads() (host_loops.h; the results do not depend on their number). The
    // SimplePPT assignment of each partition is kept only for the details.
    in.settings.threads = bridge::host_threads();
    in.settings.keep_assignment = return_details;

    const tnx_traj::ppt::BlasLapack& blas = monocle3_blas_provider();
    // An explicit request of the hook kmeans_isa is checked here, before the status-returning
    // pipeline, so that an invalid or unavailable request raises its own message.
    (void)tnx_traj::kmeans::scan::selected();
    // Likewise the test hooks simpleppt_window and simpleppt_isa.
    (void)tnx_traj::ppt::window::requested_mode();
    (void)tnx_traj::ppt::window::selected_kernels();

    tnx_traj::mgraph::ExactResult result;
    tnx_traj::Status status;
    tnx_traj::Diagnostics diagnostics;
    // (the thread count of the loops of the call, and its stop by a pending signal of the interpreter, Ctrl-C, which
    // its loops poll: a stopped call raises that error, host_loops.h)
    const tnx_traj::HostThreads call_threads(in.settings.threads);
    const tnx_traj::StopScope stop(&bridge::stop_requested);
    {
        pybind11::gil_scoped_release release;
        // The default SSE state and, for the binary80 sums of the density step, the default
        // x87 state (64-bit precision, round to nearest) on the calling thread. Each parallel
        // step gives its worker threads the SSE state of the calling thread for the step, and
        // the only x87 arithmetic (the density step) runs on the calling thread, so no result
        // depends on the state of a worker thread. A call whose steps run on one thread starts
        // no thread pool.
        const tnx_traj::HostArithmeticScope arithmetic;
        status = tnx_traj::mgraph::run_exact(blas, in.embedding.data_ptr<double>(), in.cells, in.clusters,
                                           in.partitions, in.roots, &in.state, in.settings, &result,
                                           &diagnostics, in.have_names ? &in.cell_names : nullptr);
    }
    if (stop.stopped()) bridge::raise_pending_error();
    bridge::emit_warnings(diagnostics);
    raise_status(status, diagnostics);
    return result_dict(result, in.state, in.cells, return_details);
}

#if defined(TENEX_WITH_CUDA)
namespace {

// The test hook monocle3_cuda_exact_decides (DeviceSettings::exact_decides_at): a positive integer, or 0
// when it is unset.
int64_t exact_decides_at() {
    const char* value = tenex_hooks::get("monocle3_cuda_exact_decides");
    if (value == nullptr) return 0;
    char* end = nullptr;
    const long long at = std::strtoll(value, &end, 10);
    if (value[0] == '\0' || *end != '\0' || at < 1)
        throw pybind11::value_error("the hook monocle3_cuda_exact_decides must be a positive integer");
    return at;
}

}  // namespace

pybind11::dict monocle3_cuda_native(
        const Tensor& embedding_input, const Tensor& clusters_input,
        const Tensor& partitions_input, const Tensor& roots_input,
        const Tensor& rng_state_input, int64_t seed, const pybind11::object& cell_names_input,
        bool use_partition, bool close_loop, bool prune_graph, int64_t ncenter,
        int64_t minimal_branch_len, double euclidean_distance_ratio,
        double geodesic_distance_ratio, int64_t maxiter, double eps, double gamma,
        double sigma, double partition_qval, bool return_details, int64_t device, bool exact_search,
        bool louvain_draws, bool reference_simpleppt) {
    // (the stage of the entry point for the launch reserve of the plans, kernel_stack_stage.h: the kernels of the
    // engine belong to no group, their frames are below the default stack limit)
    const tenex_stack::StageEntry stage;
    // (the CUDA state of PyTorch, which a call whose inputs are all on the host has not made yet)
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "the CUDA Monocle 3 path needs a valid GPU index");
    Inputs in = parse_inputs(embedding_input, clusters_input, partitions_input, roots_input, rng_state_input, seed,
                             cell_names_input, use_partition, close_loop, prune_graph, ncenter, minimal_branch_len,
                             euclidean_distance_ratio, geodesic_distance_ratio, maxiter, eps, gamma, sigma,
                             partition_qval, "CUDA Monocle 3 path");
    // The test hooks of the host steps (kmeans_isa, simpleppt_window, simpleppt_isa) are
    // checked here as on the exact path, so that an invalid or unavailable request raises its own message.
    (void)tnx_traj::kmeans::scan::selected();
    (void)tnx_traj::ppt::window::requested_mode();
    (void)tnx_traj::ppt::window::selected_kernels();
    in.settings.threads = 1;
    in.settings.keep_assignment = false;
    tnx_traj::mgraph::device::DeviceSettings settings;
    settings.exact = in.settings;
    settings.blas = &monocle3_blas_provider();
    tnx_pt::monocle3_plan::report() = tnx_pt::monocle3_plan::Report{};   // (the plans of this call)
    // the opt-in replacements (within the variation of Monocle 3 across its seeds), and the state
    // after learn_graph, returned with the details
    // only and not without the Louvain draws
    settings.exact_search = exact_search;
    settings.louvain_draws = louvain_draws;
    settings.reference_simpleppt = reference_simpleppt;
    // (without loop closure no Louvain draw runs: the state is the state after learn_graph)
    settings.final_state = return_details && (louvain_draws || !close_loop);
    // the host threads of the call (the Annoy builds, the Louvain draws and the next k-means beside the
    // partitions) are the ATen intra-op threads (torch.get_num_threads()); the results do not depend on their
    // number
    settings.host_threads = std::max<int64_t>(1, at::get_num_threads());
    // (an interrupt from the keyboard ends the call in the partition it reaches, after the Annoy indices that
    // are being built)
    bool stopped = false;
    settings.stop_requested = [] { return tnx_pt::bridge::stop_requested(); };
    settings.stopped = &stopped;
    settings.build_workers = &tnx_pt::monocle3_plan::report().annoy_build_workers;
    settings.searches = tnx_pt::monocle3_plan::report().annoy_searches;
    settings.host_searches = &tnx_pt::monocle3_plan::report().host_searches;
    settings.helper_tasks = tnx_pt::monocle3_plan::report().helper_tasks;
    settings.exact_decides_at = exact_decides_at();
    tnx_traj::mgraph::ExactResult result;
    tnx_traj::Status status = tnx_traj::Status::ok;
    tnx_traj::Diagnostics diagnostics;
    std::exception_ptr failure;   // an error of the engine (a refusal, an error of the device)
    {
        pybind11::gil_scoped_release release;
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        const tnx_traj::HostArithmeticScope arithmetic;
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        try {
            status = tnx_traj::mgraph::device::run_device(*engine, in.embedding.data_ptr<double>(), in.cells,
                                                          in.clusters, in.partitions, in.roots, &in.state, settings,
                                                          &result, &diagnostics,
                                                          in.have_names ? &in.cell_names : nullptr);
        } catch (const tenex_memory::DeviceRefusal&) {
            failure = std::current_exception();
        } catch (const std::bad_alloc&) {
            // (host memory and internal errors of the host steps end as on the exact path: internal_error)
            status = tnx_traj::Status::internal_error;
        } catch (const std::logic_error&) {
            status = tnx_traj::Status::internal_error;
        } catch (...) {
            failure = std::current_exception();
        }
    }
    // The warnings of the partitions before an error or a stop come first, as on the exact path; a stop
    // keeps the interrupt of the interpreter set meanwhile.
    if (stopped) {
        pybind11::gil_scoped_acquire gil;
        {
            const pybind11::error_scope pending;
            bridge::emit_warnings(diagnostics);
        }
        throw pybind11::error_already_set();
    }
    bridge::emit_warnings(diagnostics);
    if (failure) std::rethrow_exception(failure);
    raise_status(status, diagnostics);
    pybind11::dict out = result_dict(result, in.state, in.cells, return_details);
    if (!settings.final_state) out["rng_state_after"] = pybind11::none();
    return out;
}
#endif

#if defined(TENEX_WITH_CUDA)
// One step of the CUDA path against the same step of the exact path, for the tests
// (tnx_traj::mgraph::device::check_*), by op, with its tensors and options:
//  - "spanning_tree", "costs", "largest_edge": C, K x 2.
//  - "annoy_search": the cells of each partition, m x 2. Options: k.
//  - "tree_solve": the forest edges E x 2, col_p, B as K x 2. Options: gamma.
//  - "tip_connections": the one-based edges E x 2, the module of each vertex, the tip flag of each principal
//    point. Options: vertex_count, qval.
//  - "kmeans_scan": the cells, m x 2. Options: k, seed.
//  - "soft_assign": the cells, m x 2, and C, K x 2. Options: sigma.
//  - "simpleppt": the cells, m x 2, and C0, K x 2. Options: maxiter, eps, gamma, sigma and decide_at (0 when
//    not given).
//  - "nearest_points": the cells, cells x 2, the points, K x 2, the group of each point and of each cell.
//  - "exact_search": the cells, m x 2. Options: k.
//  - "connect_tips": C, K x 2, the zero-based forest edges E x 2, the one-based k-means cluster of each cell,
//    the one-based connection edges. Options: qval, euclidean_distance_ratio, geodesic_distance_ratio.
//  - "projection": Y, K x 2, the zero-based edges E x 2, the cells, cells x 2, the one-based partition of
//    each cell, the root cells.
// Host tensors. The ops with an engine run it on GPU `device` ("tree_solve" and "tip_connections" have none).
// Returns a, b (int64), x, y (float64), status_a, status_b, message_a, message_b.
pybind11::dict monocle3_cuda_step_check(const std::string& op, const std::vector<Tensor>& tensors,
                                        const pybind11::dict& options, int64_t device) {
    namespace dev = tnx_traj::mgraph::device;
    auto host = [&](size_t i, c10::ScalarType type) {
        TORCH_CHECK(i < tensors.size(), "monocle3_cuda_step_check: missing input ", i);
        return tensors[i].to(torch::kCPU, type).contiguous();
    };
    auto option = [&](const char* name) { return options[name]; };
    dev::StepCheck check;
    const tenex_stack::StageEntry stage;
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "monocle3_cuda_step_check needs a valid GPU index");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const tnx_traj::HostArithmeticScope arithmetic;
    auto shape = [](const Tensor& t, int64_t columns, const char* name) {
        TORCH_CHECK(t.dim() == 2 && t.size(1) == columns && t.size(0) >= 1, "monocle3_cuda_step_check: ", name,
                    " must be a non-empty n x ", columns, " tensor");
    };
    if (op == "spanning_tree") {
        const Tensor C = host(0, torch::kFloat64);
        shape(C, 2, "C");
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_spanning_tree(*engine, monocle3_blas_provider(), C.data_ptr<double>(), C.size(0), &check);
    } else if (op == "simpleppt") {
        const Tensor X = host(0, torch::kFloat64), C0 = host(1, torch::kFloat64);
        shape(X, 2, "the cells");
        shape(C0, 2, "C0");
        tnx_traj::ppt::PptParams pp;
        pp.maxiter = option("maxiter").cast<int64_t>();
        pp.eps = option("eps").cast<double>();
        pp.gamma = option("gamma").cast<double>();
        pp.sigma = option("sigma").cast<double>();
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        const int64_t decide_at = options.contains("decide_at") ? option("decide_at").cast<int64_t>() : 0;
        dev::check_simpleppt(*engine, monocle3_blas_provider(), X.data_ptr<double>(), X.size(0), C0.data_ptr<double>(),
                             C0.size(0), pp, decide_at, &check);
    } else if (op == "soft_assign") {
        const Tensor X = host(0, torch::kFloat64), C = host(1, torch::kFloat64);
        shape(X, 2, "the cells");
        shape(C, 2, "C");
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_soft_assign(*engine, X.data_ptr<double>(), X.size(0), C.data_ptr<double>(), C.size(0),
                               option("sigma").cast<double>(), &check);
    } else if (op == "nearest_points") {
        const Tensor cells = host(0, torch::kFloat64), Y = host(1, torch::kFloat64);
        const Tensor point_group = host(2, torch::kInt64), cell_group = host(3, torch::kInt64);
        shape(cells, 2, "the cells");
        shape(Y, 2, "Y");
        TORCH_CHECK(point_group.dim() == 1 && point_group.numel() == Y.size(0) && cell_group.dim() == 1 &&
                        cell_group.numel() == cells.size(0),
                    "monocle3_cuda_step_check: one group for each point and each cell");
        const int64_t groups = point_group.max().item<int64_t>() + 1;
        TORCH_CHECK(point_group.min().item<int64_t>() >= 0 && cell_group.min().item<int64_t>() >= 0 &&
                        cell_group.max().item<int64_t>() < groups,
                    "monocle3_cuda_step_check: a group outside the groups of the points");
        for (int64_t g = 0; g < groups; ++g)
            TORCH_CHECK((point_group == g).any().item<bool>(), "monocle3_cuda_step_check: a group without points");
        const Tensor column_major = cells.t().contiguous();
        const std::vector<int64_t> pg(point_group.data_ptr<int64_t>(), point_group.data_ptr<int64_t>() + point_group.numel());
        const std::vector<int64_t> cg(cell_group.data_ptr<int64_t>(), cell_group.data_ptr<int64_t>() + cell_group.numel());
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_nearest_points(*engine, column_major.data_ptr<double>(), cells.size(0), Y.data_ptr<double>(),
                                  Y.size(0), pg, cg, &check);
    } else if (op == "largest_edge") {
        const Tensor C = host(0, torch::kFloat64);
        shape(C, 2, "C");
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_largest_edge(*engine, C.data_ptr<double>(), C.size(0), &check);
    } else if (op == "connect_tips") {
        const Tensor C = host(0, torch::kFloat64), tree = host(1, torch::kInt64), cluster = host(2, torch::kInt32);
        const Tensor connection = host(3, torch::kInt32);
        shape(C, 2, "C");
        const int64_t K = C.size(0), m = cluster.numel();
        TORCH_CHECK(cluster.dim() == 1 && m >= 1, "monocle3_cuda_step_check: one cluster for each cell");
        TORCH_CHECK(tree.numel() == 0 || (tree.dim() == 2 && tree.size(1) == 2 && tree.size(0) < K),
                    "monocle3_cuda_step_check: the forest edges must be at most K - 1 pairs");
        std::vector<dev::TreeEdge> edges;
        for (int64_t e = 0; e < (tree.numel() == 0 ? 0 : tree.size(0)); ++e) {
            const int64_t a = tree[e][0].item<int64_t>(), b = tree[e][1].item<int64_t>();
            TORCH_CHECK(a >= 0 && b >= 0 && a < K && b < K && a != b,
                        "monocle3_cuda_step_check: a forest edge outside the K points");
            edges.push_back({std::min(a, b), std::max(a, b), 0.0});
        }
        shape(connection, 2, "the connection edges");
        TORCH_CHECK(connection.min().item<int32_t>() >= 1 && connection.max().item<int64_t>() <= m,
                    "monocle3_cuda_step_check: a connection edge outside the cells");
        std::vector<std::pair<int32_t, int32_t>> pairs;
        for (int64_t e = 0; e < connection.size(0); ++e)
            pairs.emplace_back(connection[e][0].item<int32_t>(), connection[e][1].item<int32_t>());
        const std::vector<int32_t> clusters(cluster.data_ptr<int32_t>(), cluster.data_ptr<int32_t>() + m);
        tnx_traj::mgraph::ExactSettings s;
        s.partition_qval = option("qval").cast<double>();
        s.euclidean_distance_ratio = option("euclidean_distance_ratio").cast<double>();
        s.geodesic_distance_ratio = option("geodesic_distance_ratio").cast<double>();
        s.threads = 1;
        const Tensor points = C.contiguous();
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_connect_tips(*engine, points.data_ptr<double>(), K, edges, clusters, pairs, m, s, &check);
    } else if (op == "projection") {
        const Tensor Y = host(0, torch::kFloat64), edges = host(1, torch::kInt64), cells = host(2, torch::kFloat64);
        const Tensor partition = host(3, torch::kInt32), roots = host(4, torch::kInt64);
        shape(Y, 2, "Y");
        shape(cells, 2, "the cells");
        const int64_t K = Y.size(0), n = cells.size(0);
        TORCH_CHECK(partition.dim() == 1 && partition.numel() == n && partition.min().item<int32_t>() >= 1,
                    "monocle3_cuda_step_check: one one-based partition for each cell");
        TORCH_CHECK(roots.dim() == 1 && roots.numel() >= 1 && roots.min().item<int64_t>() >= 0 &&
                        roots.max().item<int64_t>() < n,
                    "monocle3_cuda_step_check: the roots must be cells");
        std::vector<std::pair<int64_t, int64_t>> pairs;
        for (int64_t e = 0; e < (edges.numel() == 0 ? 0 : edges.size(0)); ++e) {
            const int64_t a = edges[e][0].item<int64_t>(), b = edges[e][1].item<int64_t>();
            TORCH_CHECK(a >= 0 && b >= 0 && a < K && b < K && a != b,
                        "monocle3_cuda_step_check: an edge outside the K points");
            pairs.emplace_back(std::min(a, b), std::max(a, b));
        }
        const std::vector<int32_t> partitions(partition.data_ptr<int32_t>(), partition.data_ptr<int32_t>() + n);
        const std::vector<int64_t> root_cells(roots.data_ptr<int64_t>(), roots.data_ptr<int64_t>() + roots.numel());
        // (the cells column-major (cells x 2), as the real path stores the embedding: monocle3_cuda_native)
        const Tensor cells_column_major = cells.transpose(0, 1).contiguous();
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_projection(*engine, Y.data_ptr<double>(), K, pairs, cells_column_major.data_ptr<double>(), n,
                              partitions, root_cells, &check);
    } else if (op == "costs") {
        const Tensor C = host(0, torch::kFloat64);
        shape(C, 2, "C");
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_costs(*engine, monocle3_blas_provider(), C.data_ptr<double>(), C.size(0), &check);
    } else if (op == "exact_search") {
        const Tensor X = host(0, torch::kFloat64);
        shape(X, 2, "the cells");
        const int64_t k = option("k").cast<int64_t>();
        TORCH_CHECK(k >= 1 && k <= X.size(0), "monocle3_cuda_step_check: k must lie in 1..m");
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_exact_search(*engine, X.data_ptr<double>(), X.size(0), k, &check);
    } else if (op == "annoy_search") {
        std::vector<Tensor> cells;
        std::vector<const double*> X;
        std::vector<int64_t> m;
        TORCH_CHECK(!tensors.empty(), "monocle3_cuda_step_check: no cells");
        TORCH_CHECK(option("k").cast<int64_t>() >= 1, "monocle3_cuda_step_check: k must be at least 1");
        for (size_t i = 0; i < tensors.size(); ++i) {
            cells.push_back(host(i, torch::kFloat64));
            shape(cells.back(), 2, "the cells");
            X.push_back(cells.back().data_ptr<double>());
            m.push_back(cells.back().size(0));
        }
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_annoy_search(*engine, X, m, option("k").cast<int64_t>(), &check);
    } else if (op == "tree_solve") {
        const Tensor edges = host(0, torch::kInt64), col_p = host(1, torch::kFloat64), B = host(2, torch::kFloat64);
        const int64_t K = col_p.numel();
        TORCH_CHECK(K >= 1 && col_p.dim() == 1, "monocle3_cuda_step_check: col_p must be a non-empty vector");
        TORCH_CHECK(edges.numel() == 0 || (edges.dim() == 2 && edges.size(1) == 2 && edges.size(0) < K),
                    "monocle3_cuda_step_check: the forest edges must be at most K - 1 pairs");
        shape(B, 2, "B");
        TORCH_CHECK(B.size(0) == K, "monocle3_cuda_step_check: B must have K rows");
        std::vector<dev::TreeEdge> tree;
        for (int64_t e = 0; e < (edges.numel() == 0 ? 0 : edges.size(0)); ++e) {
            const int64_t a = edges[e][0].item<int64_t>(), b = edges[e][1].item<int64_t>();
            TORCH_CHECK(a >= 0 && b >= 0 && a < K && b < K && a != b,
                        "monocle3_cuda_step_check: a forest edge outside the K points");
            tree.push_back({std::min(a, b), std::max(a, b), 0.0});
        }
        dev::check_tree_solve(monocle3_blas_provider(), tree, col_p.data_ptr<double>(), col_p.size(0),
                              option("gamma").cast<double>(), B.data_ptr<double>(), &check);
    } else if (op == "tip_connections") {
        const Tensor edges = host(0, torch::kInt32), membership = host(1, torch::kInt32), tip = host(2, torch::kInt8);
        const int64_t vertices = option("vertex_count").cast<int64_t>();
        shape(edges, 2, "the edges");
        TORCH_CHECK(membership.dim() == 1 && membership.numel() == vertices && vertices >= 1,
                    "monocle3_cuda_step_check: one module for each vertex");
        TORCH_CHECK(tip.dim() == 1 && tip.numel() >= 1, "monocle3_cuda_step_check: one tip flag for each module");
        TORCH_CHECK(edges.min().item<int32_t>() >= 1 && edges.max().item<int64_t>() <= vertices,
                    "monocle3_cuda_step_check: an edge outside the vertices");
        TORCH_CHECK(membership.min().item<int32_t>() >= 1 && membership.max().item<int64_t>() <= tip.numel(),
                    "monocle3_cuda_step_check: a module without a tip flag");
        std::vector<std::pair<int32_t, int32_t>> pairs;
        for (int64_t e = 0; e < edges.size(0); ++e)
            pairs.emplace_back(edges[e][0].item<int32_t>(), edges[e][1].item<int32_t>());
        const std::vector<int32_t> modules(membership.data_ptr<int32_t>(),
                                           membership.data_ptr<int32_t>() + membership.numel());
        const std::vector<char> tips(tip.data_ptr<int8_t>(), tip.data_ptr<int8_t>() + tip.numel());
        dev::check_tip_connections(option("vertex_count").cast<int64_t>(), pairs, modules, tips,
                                   option("qval").cast<double>(), &check);
    } else if (op == "kmeans_scan") {
        const Tensor X = host(0, torch::kFloat64);
        shape(X, 2, "the cells");
        TORCH_CHECK(option("k").cast<int64_t>() >= 1 && option("k").cast<int64_t>() <= X.size(0),
                    "monocle3_cuda_step_check: k must lie in 1..m");
        auto engine = monocle3_cuda::make_engine(static_cast<c10::DeviceIndex>(device));
        dev::check_kmeans_scan(*engine, X.data_ptr<double>(), X.size(0), option("k").cast<int64_t>(),
                               option("seed").cast<int32_t>(), &check);
    } else {
        throw pybind11::value_error("monocle3_cuda_step_check: unknown step " + op);
    }
    auto longs = [](const std::vector<int64_t>& v) {
        Tensor t = torch::empty({static_cast<int64_t>(v.size())}, torch::kInt64);
        std::copy(v.begin(), v.end(), t.data_ptr<int64_t>());
        return t;
    };
    pybind11::dict out;
    out["a"] = longs(check.a);
    out["b"] = longs(check.b);
    out["x"] = double_tensor(check.x, {static_cast<int64_t>(check.x.size())});
    out["y"] = double_tensor(check.y, {static_cast<int64_t>(check.y.size())});
    out["status_a"] = static_cast<int>(check.status_a);
    out["status_b"] = static_cast<int>(check.status_b);
    out["message_a"] = check.message_a;
    out["message_b"] = check.message_b;
    return out;
}
#endif

void monocle3_exact_check_scope(const Tensor& embedding_input, const Tensor& clusters_input,
                                const Tensor& partitions_input,
                                const pybind11::object& cell_names_input, bool use_partition,
                                bool close_loop, int64_t ncenter, int64_t maxiter) {
    TORCH_CHECK(embedding_input.dim() == 2 && embedding_input.size(1) == 2,
                "embedding must be a cells x 2 UMAP matrix");
    TORCH_CHECK(embedding_input.scalar_type() == torch::kFloat64,
                "the exact Monocle 3 path requires a float64 embedding");
    const int64_t cells = embedding_input.size(0);
    TORCH_CHECK(cells >= 3, "embedding must contain at least three cells");
    TORCH_CHECK(cells <= std::numeric_limits<int32_t>::max(), "too many cells");
    // Only the finiteness of the coordinates is checked, so the layout does not matter.
    Tensor embedding = embedding_input.to(torch::kCPU).contiguous();
    const std::vector<int32_t> clusters = one_based_labels(clusters_input, cells, "clusters");
    const std::vector<int32_t> partitions = one_based_labels(partitions_input, cells, "partitions");
    std::vector<std::string> cell_names;
    const bool have_names = string_vector(cell_names_input, cells, &cell_names);

    tnx_traj::mgraph::ScopeInput scope;
    scope.cells = cells;
    scope.embedding = embedding.data_ptr<double>();
    scope.clusters = &clusters;
    scope.partitions = &partitions;
    scope.cell_names = have_names ? &cell_names : nullptr;
    scope.use_partition = use_partition;
    scope.close_loop = close_loop;
    scope.louvain_available = tnx_traj::mgraph::default_louvain_advance() != nullptr;
    scope.ncenter = ncenter;
    scope.maxiter = maxiter;
    tnx_traj::Diagnostics diagnostics;
    const tnx_traj::Status status = tnx_traj::mgraph::check_scope(scope, &diagnostics);
    raise_status(status, diagnostics);
}

void register_monocle3_exact_bindings(pybind11::module& m) {
    m.def("monocle3_exact_cpu_native", &monocle3_exact_cpu_native,
          "exact Monocle 3 1.4.27 learn_graph + order_cells (native, CPU); rng_state "
          "int32[626] or an empty tensor to start from the state of the integer seed");
    m.def("monocle3_exact_check_scope", &monocle3_exact_check_scope,
          "input scope of the exact Monocle 3 path: raises the error the CPU path raises for "
          "inputs it rejects without numerical work, and returns None otherwise");
#if defined(TENEX_WITH_CUDA)
    m.def("monocle3_cuda_native", &monocle3_cuda_native,
          "Monocle 3 1.4.27 learn_graph + order_cells with the stages that work on every cell on a CUDA "
          "device (the main results of the exact path, not its bits); the arguments of "
          "monocle3_exact_cpu_native, then the GPU index, whether the exact nearest cells replace the "
          "Annoy index, whether the Louvain draws of connect_tips run, and whether to use "
          "the reference CPU arithmetic for SimplePPT");
    // The plans of the last CUDA Monocle 3 call of this thread (monocle3_plan_report.h; for the tests and the edge
    // gates): for each step that runs in batches, the most pieces of a run (<step>_pieces) and the least rows that
    // its plan gave a piece (<step>_rows), 0 for a step that did not run; "split", whether any step did not run
    // in one piece; tree_blocks_beside_soft (spanning-tree steps with a block of their own while a soft assignment
    // held its buffers); annoy_build_workers (worker threads started for the Annoy builds beside the calling
    // thread); annoy_searches and annoy_search_most_indices (the searches of Annoy indices on the device and the
    // most indices of one of them); host_searches (partitions searched on the host); helper_draws,
    // helper_kmeans_ahead and helper_threads (partitions whose Louvain draws, and whose next k-means, were
    // scheduled before their SimplePPT, on the helper or on the calling thread without one, and the helper
    // threads started for those).
    m.def("last_monocle3_plan", []() {
        const tnx_pt::monocle3_plan::Report report = tnx_pt::monocle3_plan::report();
        pybind11::dict out;
        bool split = false;
        const std::pair<const char*, const tnx_pt::monocle3_plan::Step*> steps[] = {
            {"annoy_groups", &report.annoy_groups}, {"annoy_search", &report.annoy_search},
            {"exact_search", &report.exact_search}, {"soft_assign", &report.soft_assign},
            {"kmeans_assign", &report.kmeans_assign}, {"nearest_points", &report.nearest_points}};
        for (const auto& [name, step] : steps) {
            out[(std::string(name) + "_pieces").c_str()] = step->pieces;
            out[(std::string(name) + "_rows").c_str()] = step->rows;
            split = split || step->pieces > 1;
        }
        out["split"] = split;
        out["tree_blocks_beside_soft"] = report.tree_blocks_beside_soft;
        out["annoy_build_workers"] = report.annoy_build_workers;
        out["annoy_searches"] = report.annoy_searches[0];
        out["annoy_search_most_indices"] = report.annoy_searches[1];
        out["host_searches"] = report.host_searches;
        out["helper_draws"] = report.helper_tasks[0];
        out["helper_kmeans_ahead"] = report.helper_tasks[1];
        out["helper_threads"] = report.helper_tasks[2];
        return out;
    });
    m.def("monocle3_cuda_step_check", &monocle3_cuda_step_check,
          "one step of the CUDA Monocle 3 path against the same step of the exact path, for the tests");
#endif
    m.def("monocle3_exact_blas_isa", []() { return std::string(monocle3_blas_isa()); },
          "instruction set of the native OpenBLAS 0.3.33 kernels of the exact Monocle 3 path "
          "(avx512, avx2 or scalar; identical results)");
}

}  // namespace tnx_pt
