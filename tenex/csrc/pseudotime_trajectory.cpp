// Native trajectory algorithms used by tenex.pseudotime.
//
// The public Python wrappers enter each routine once. Large arrays stay in
// ATen tensors on the selected device. On CUDA, reductions, distance
// calculations, soft assignments, curve fitting, and linear solves dispatch
// to CUDA kernels. In the Slingshot path the cluster distances, the cluster
// graph and the scalars of the curve stage are computed on the device with the
// code that the CPU path runs (slingshot_geometry/); the host reads back only
// integer status codes, flags and the lineage cluster indices. The first
// principal component of a one-cluster lineage is computed on the host. The
// Monocle 3 principal-point graph is copied to host memory for its traversal.

#include <ATen/Parallel.h>
#include "torch_bindings.h"

#include "dpt_arnaud/dpt_arnaud_torch.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>
#endif

#include <ATen/ops/searchsorted.h>
#include <ATen/ops/unique_consecutive.h>
#if defined(TENEX_WITH_CUDA)
#include <c10/cuda/CUDAGuard.h>

#include "kernel_code.h"
#include "solver_handle_room.h"
#include "torch_blas_image.h"
#include "torch_solver_handle.h"
#endif

#include "openblas_native/include/openblas033_native.h"
#include "openblas_native/include/openblas034_native.h"
#include "one_thread_scope.h"
#include "reference_float80.h"
#include "pseudotime_memory.h"
#include "pseudotime_ops.h"
#include "trajectory_bridge.h"
#include "tiled_principal_graph.h"
#include "tiled_principal_graph_core.h"
#include "trajectory/cluster_tree/cluster_tree.h"
#include "trajectory/curve/curve_projection.h"
#include "trajectory/curve/curve_reductions.h"
#include "trajectory/elementary/elementary.h"
#include "trajectory/smoothing_spline/smoothing_spline.h"
#include "slingshot_curves/slingshot_curves.h"
#include "slingshot_geometry/geometry.h"
#include "slingshot_pc1/pc1_svd.h"   // (the workspace query of DGESDD, gesdd_lwork, also for the CPU path)
#if defined(TENEX_WITH_CUDA)
#include "slingshot_pc1/pc1.h"
#endif
#include "slingshot_plan_report.h"
#include "stage_plan_report.h"
#include "slingshot_shrinkage_profile.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace tnx_pt {
namespace bridge {

bool inside_parallel_region() {
    // (a loop on the host pool, host_loops.h, or a parallel region of OpenMP or ATen)
    if (tnx_host::host_loop_depth() > 0) return true;
#if defined(_OPENMP)
    if (omp_in_parallel() != 0) return true;
#endif
    return at::in_parallel_region();
}

namespace {
// The state that WorkerArithmeticScope saved on a thread of the pool, and the scope that saved it.
thread_local std::optional<tnx_traj::HostArithmeticScope> pool_thread_arithmetic;
thread_local const WorkerArithmeticScope* pool_thread_owner = nullptr;
// The scope of the host call that runs on this thread (the innermost one).
thread_local WorkerArithmeticScope* running_call_scope = nullptr;
}  // namespace

WorkerArithmeticScope::WorkerArithmeticScope(bool host) {
#if defined(_OPENMP)
    // The thread count of the tensor library at the start of the call: a region of the calling
    // thread with this count reaches every thread that a later region of the call can use (a
    // region with fewer threads uses the first of them), because the runtime keeps the threads
    // of the pool in their order. The region runs only in open(), before the first parallel
    // region of the call, so that a call on one thread starts no pool.
    const int threads = at::get_num_threads();
    // (a child of fork() runs no region of the pool of OpenMP: host_loops.h forked_child)
    if (!host || threads < 2 || inside_parallel_region() || tnx_traj::forked_child()) return;
    threads_ = threads;
    previous_ = running_call_scope;
    running_call_scope = this;
#else
    (void)host;
#endif
}

void WorkerArithmeticScope::open() {
#if defined(_OPENMP)
    if (threads_ < 2 || opened_threads_ > 0 || inside_parallel_region()) return;
    opened_threads_ = threads_;
#pragma omp parallel num_threads(opened_threads_)
    {
        if (omp_get_thread_num() != 0 && !pool_thread_arithmetic.has_value()) {
            pool_thread_arithmetic.emplace();
            pool_thread_owner = this;
        }
    }
#endif
}

WorkerArithmeticScope::~WorkerArithmeticScope() {
#if defined(_OPENMP)
    if (threads_ < 2) return;
    running_call_scope = previous_;
    if (opened_threads_ < 2) return;
#pragma omp parallel num_threads(opened_threads_)
    {
        if (pool_thread_owner == this) {
            pool_thread_arithmetic.reset();
            pool_thread_owner = nullptr;
        }
    }
#endif
}

void prepare_worker_threads() {
    if (running_call_scope != nullptr) running_call_scope->open();
}

bool worker_threads_in_default_arithmetic() {
#if defined(_OPENMP)
    // Every thread of the team that a region of this thread gets runs the block once. A
    // thread that joins the pool later is created by this thread and starts in its state.
    const int threads = at::get_num_threads();
    if (threads < 2 || inside_parallel_region()) return true;
    int other = 0;
#pragma omp parallel num_threads(threads) reduction(| : other)
    {
        if (!tnx_traj::host_arithmetic_is_default()) other = 1;
    }
    return other == 0;
#else
    return true;
#endif
}

}  // namespace bridge

namespace {

using torch::Tensor;
using tnx_cpu::ReferenceFloat;
using torch::indexing::None;
using torch::indexing::Slice;

uint64_t splitmix64_host(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct MstResult {
    std::vector<std::pair<int64_t, int64_t>> edges;
    std::vector<std::vector<int64_t>> adjacency;
    std::vector<int64_t> acceptance_edge_ids;
};

// Cluster minimum spanning tree (forest) of a symmetric weight matrix: a zero entry
// means "no edge", and tied weights give the same tree and acceptance order as the
// cluster tree of Slingshot 2.20.0. edges are reported in catalog (edge-id) order with
// the smaller vertex first, adjacency lists are sorted, acceptance_edge_ids is the order
// in which the edges joined the tree. An asymmetric matrix uses max(W[i, j], W[j, i])
// per pair and warns.
MstResult cluster_mst(const Tensor& distances) {
    Tensor host;
    if (distances.is_cuda()) {
        // A matrix on a GPU (the cluster distances of a Slingshot call on CUDA) is copied to
        // page-locked host memory with its values unchanged. The approximate Monocle 3 core
        // computes its principal-point distances on the host and does not come here.
        host = torch::empty(distances.sizes(), torch::TensorOptions().dtype(torch::kFloat64).pinned_memory(true));
        host.copy_(distances.to(torch::kFloat64).contiguous());
    } else {
        host = distances.to(torch::kCPU, torch::kFloat64).contiguous();
    }
    TORCH_CHECK(host.dim() == 2 && host.size(0) == host.size(1),
                "distance matrix must be square");
    const int64_t n = host.size(0);
    MstResult out;
    out.adjacency.resize(n);
    if (n <= 1) return out;
    bridge::HostFpuGuard fpu_guard;
    tnx_traj::Diagnostics diagnostics;
    tnx_traj::mst::Tree tree;
    const tnx_traj::Status status = tnx_traj::mst::minimum_spanning_tree(
        host.data_ptr<double>(), n, tnx_traj::mst::Catalog::upper, &tree,
        tnx_traj::mst::Layout::row_major, &diagnostics);
    bridge::finish(status, diagnostics, "cluster minimum spanning tree");
    out.edges.reserve(tree.edges.size());
    for (const tnx_traj::mst::Edge& edge : tree.edges)
        out.edges.emplace_back(edge.first, edge.second);
    out.adjacency = std::move(tree.adjacency);
    out.acceptance_edge_ids = std::move(tree.acceptance);
    return out;
}

// Endpoint constraint of the cluster graph (each end cluster keeps one neighbor, chosen
// by the minimum total distance). Two end clusters may be paired with each other when the
// outgroup option is on or when there are two clusters.
Tensor constrain_cluster_endpoints(
        const Tensor& distances, const std::vector<int64_t>& endpoints,
        bool outgroup_enabled = false) {
    if (endpoints.empty()) return distances;
    Tensor host = distances.to(torch::kCPU, torch::kFloat64).contiguous();
    TORCH_CHECK(host.dim() == 2 && host.size(0) == host.size(1),
                "distance matrix must be square");
    const int64_t n = host.size(0);
    for (const int64_t endpoint : endpoints)
        TORCH_CHECK(endpoint >= 0 && endpoint < n,
                    "end_cluster is outside the cluster range");
    Tensor constrained = torch::empty_like(host);
    bridge::HostFpuGuard fpu_guard;
    tnx_traj::Diagnostics diagnostics;
    const tnx_traj::Status status = tnx_traj::mst::endpoint_constraint(
        host.data_ptr<double>(), n, endpoints.data(),
        static_cast<int64_t>(endpoints.size()), outgroup_enabled || n == 2,
        constrained.data_ptr<double>(), &diagnostics);
    bridge::finish(status, diagnostics, "Slingshot endpoint constraint");
    return constrained.to(distances.device());
}

Tensor edges_tensor(const std::vector<std::pair<int64_t, int64_t>>& edges,
                    const torch::Device& device) {
    std::vector<int64_t> flat;
    flat.reserve(edges.size() * 2);
    for (const auto& e : edges) {
        flat.push_back(e.first);
        flat.push_back(e.second);
    }
    if (flat.empty()) {
        return torch::empty({0, 2}, torch::TensorOptions().dtype(torch::kInt64).device(device));
    }
    return torch::from_blob(flat.data(), {static_cast<int64_t>(edges.size()), 2},
                            torch::TensorOptions().dtype(torch::kInt64))
        .clone().to(device);
}

Tensor int64_vector_tensor(
        const std::vector<int64_t>& values, const torch::Device& device) {
    const auto options = torch::TensorOptions()
                             .dtype(torch::kInt64)
                             .device(torch::kCPU);
    if (values.empty()) return torch::empty({0}, options).to(device);
    return torch::from_blob(
               const_cast<int64_t*>(values.data()),
               {static_cast<int64_t>(values.size())}, options)
        .clone()
        .to(device);
}

Tensor double_vector_tensor(
        const std::vector<double>& values, const torch::Device& device) {
    const auto options = torch::TensorOptions()
                             .dtype(torch::kFloat64)
                             .device(torch::kCPU);
    if (values.empty()) return torch::empty({0}, options).to(device);
    return torch::from_blob(
               const_cast<double*>(values.data()),
               {static_cast<int64_t>(values.size())}, options)
        .clone()
        .to(device);
}

Tensor pairwise_squared(const Tensor& a, const Tensor& b) {
#if defined(TENEX_WITH_CUDA)
    // (the cuBLAS handle of PyTorch, with the image of cuBLAS under eager loading, before its first product)
    tenex_code::require_torch_blas_image(a, "the distances of a trajectory");
#endif
    Tensor aa = (a * a).sum(1, true);
    Tensor bb = (b * b).sum(1, true).transpose(0, 1);
    return (aa + bb - 2.0 * at::matmul(a, b.transpose(0, 1))).clamp_min(0.0);
}

// Squared distances of the rows of points (K x D) to each other, on the host: the squared
// differences of the coordinates added in coordinate order, each operation rounded once
// (this file is compiled without contraction). The values depend only on the coordinates of
// the two points, not on the device or on their distance from the origin.
Tensor point_squared_distances_host(const Tensor& points) {
    const Tensor host = points.to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t k = host.size(0), d = host.size(1);
    Tensor out = torch::zeros({k, k}, host.options());
    const double* p = host.data_ptr<double>();
    double* o = out.data_ptr<double>();
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = i + 1; j < k; ++j) {
            double sum = 0.0;
            for (int64_t t = 0; t < d; ++t) {
                const double difference = p[i * d + t] - p[j * d + t];
                sum = sum + difference * difference;
            }
            o[i * k + j] = sum;
            o[j * k + i] = sum;
        }
    return out;
}

struct CurveProjection {
    Tensor points;
    Tensor order;
    Tensor lambda;
    Tensor squared_distance;
};

enum class SlingshotExtendMode : int64_t {
    Extend = 0,
    Truncate = 1,
    PrincipalComponent = 2,
};

enum class SlingshotDistanceMethod : int64_t {
    Slingshot = 0,
    Simple = 1,
    ScaledFull = 2,
    ScaledDiagonal = 3,
};

struct SlingshotCurveOptions {
    // Explicit diagnostic selection, never a recovery from the reference path.
    bool nvidia_linalg_diagnostic = false;
    bool reweight = true;
    bool reassign = true;
    bool allow_breaks = true;
    double stretch = 2.0;
    double shrink = 1.0;
    double spline_df = 5.0;
    double spline_tolerance = 1.0e-4;
    SlingshotExtendMode extend = SlingshotExtendMode::Extend;
    SlingshotDistanceMethod distance_method =
        SlingshotDistanceMethod::Slingshot;
    bool use_median = false;
    std::vector<int64_t> start_clusters;
    int64_t omega_mode = 0;
    double omega = 0.0;
    double omega_scale = 1.5;
    // Survival values of the shrinkage profile (512); empty: the computed profile.
    std::vector<double> shrinkage_survival;
};

// Iteration trace of the curve fitting stage in the layout of the iteration-trace
// bindings, filled only by those bindings (so production calls keep no iteration-sized
// tensors): states (polygons L x N x p; pseudotimes, squared distances and weights n x L)
// after the initialization and after every iteration, the smoothed polylines and the
// states after the per-lineage fit of every iteration, and the losses.
struct SlingshotTraceBuffers {
    std::vector<Tensor> state_polygons;
    std::vector<Tensor> state_lambda;
    std::vector<Tensor> state_distances;
    std::vector<Tensor> state_weights;
    std::vector<Tensor> smoothed_polygons;
    std::vector<Tensor> projected_polygons;
    std::vector<Tensor> projected_lambda;
    std::vector<Tensor> projected_distances;
    std::vector<Tensor> projected_weights;
    std::vector<double> losses;
};

// Projection of every row of x onto the polygonal curve (the end segments stretched by
// `stretch`): projected points, the cell order along the curve (zero-based), arc-length
// lambda and squared distances, with the results of the curve projection that
// Slingshot 2.20.0 uses. On CUDA, keys with ties are put into the host order on one
// CPU core with the host form of trajectory/curve/curve_host_order.h, so the order equals
// the CPU order for every key array; the sequential arc-length and distance sums run on
// that core as well.
CurveProjection project_onto_curve(const Tensor& x_input, const Tensor& curve_input,
                                  double stretch,
                                  const std::string& curve_name = "the curve") {
    // (the projection kernels on a device, whose stack frames exceed the default stack limit; kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(x_input.is_cuda() ? tenex_stack::groups::kCurveProjection : 0u);
    TORCH_CHECK(x_input.dim() == 2 && curve_input.dim() == 2 &&
                    x_input.size(1) == curve_input.size(1),
                "Slingshot curve projection: x and the curve must be matrices with "
                "the same number of columns");
#ifdef TENEX_WITH_CUDA
    if (x_input.is_cuda()) {
        // (refused before any of its blocks is made when the device cannot hold them with the stack of the projection
        // kernels: the float64 copies of the cells and of the curve when they are not float64 in order, the projected
        // points, the order, the arc lengths, the squared distances, their total and the workspace of the projection)
        const int64_t n = x_input.size(0), d = x_input.size(1), m = curve_input.size(0);
        int64_t workspace = 0;
        bridge::check(tnx_traj::curve::projection_workspace_bytes(n, d, m, &workspace), tnx_traj::Diagnostics(),
                      "Slingshot curve projection workspace");
        const bool x_copy = x_input.scalar_type() != torch::kFloat64 || !x_input.is_contiguous();
        const bool curve_copy = curve_input.scalar_type() != torch::kFloat64 || !curve_input.is_contiguous() ||
                                curve_input.device() != x_input.device();
        memory::require_blocks_room(
            "Slingshot: the projection of " + std::to_string(n) + " cells onto " + curve_name,
            {x_copy ? 8 * n * d : 0, curve_copy ? 8 * m * d : 0, 8 * n * d, 8 * n, 8 * n, 8 * n, 8, workspace},
            x_input.device().index(), "", ". Use a device with more memory or device='cpu'");
    }
#endif
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor curve = curve_input.to(x.device(), torch::kFloat64).contiguous();
    const int64_t n = x.size(0);
    const int64_t d = x.size(1);
    const int64_t m = curve.size(0);
    Tensor projected = torch::empty({n, d}, x.options());
    Tensor order = torch::empty({n}, x.options().dtype(torch::kInt64));
    Tensor lambda = torch::empty({n}, x.options());
    Tensor squared_distance = torch::empty({n}, x.options());
    Tensor total_distance = torch::empty({1}, x.options());
    tnx_traj::Status status = tnx_traj::Status::internal_error;
    tnx_traj::Diagnostics diagnostics;
    if (!x.is_cuda()) {
        bridge::HostFpuGuard fpu_guard;
        status = tnx_traj::curve::project_onto_polyline_host(
            x.data_ptr<double>(), n, d, curve.data_ptr<double>(), m, stretch,
            projected.data_ptr<double>(), order.data_ptr<int64_t>(),
            lambda.data_ptr<double>(), squared_distance.data_ptr<double>(),
            total_distance.data_ptr<double>(), &diagnostics);
    } else {
#ifdef TENEX_WITH_CUDA
        const c10::cuda::CUDAGuard device_guard(x.device());
        bridge::HostFpuGuard fpu_guard;
        status = tnx_traj::curve::project_onto_polyline_cuda(
            x.data_ptr<double>(), n, d, curve.data_ptr<double>(), m, stretch,
            projected.data_ptr<double>(), order.data_ptr<int64_t>(),
            lambda.data_ptr<double>(), squared_distance.data_ptr<double>(),
            total_distance.data_ptr<double>(), bridge::current_stream(x),
            bridge::device_allocator());
#else
        TORCH_CHECK(false, "Slingshot CUDA support is not compiled");
#endif
    }
    TORCH_CHECK(status != tnx_traj::Status::tie_conflict,
                "Slingshot curve projection on CUDA (", curve_name,
                "): unsupported input for the device sort: equal projection keys of "
                "different projected points whose order reaches the depth limit of the "
                "host sort, which the device sort does not provide (run this input on "
                "the CPU)");
    TORCH_CHECK(status != tnx_traj::Status::unsupported,
                "Slingshot curve projection (", curve_name, "): input outside the "
                "supported scope: the curve requires at least two points and at "
                "least one finite positive-length segment, x, the curve and the "
                "stretch must be finite (stretch non-negative), and every cell "
                "requires at least one finite projection candidate");
    bridge::check(status, diagnostics, "Slingshot curve projection", x.is_cuda() ? x.device().index() : -1);
    return {projected, order, lambda, squared_distance};
}

Tensor slingshot_reference_linspace(
        double from, double to, int64_t count, const Tensor& reference) {
    TORCH_CHECK(std::isfinite(from) && std::isfinite(to) && count >= 1,
                "invalid Slingshot reference linspace arguments");
#ifdef TENEX_WITH_CUDA
    if (reference.is_cuda())
        return slingshot_reference_linspace_cuda(reference, from, to, count);
#endif
    Tensor output = torch::empty(
        {count}, reference.options().dtype(torch::kFloat64));
    double* values = output.data_ptr<double>();
    values[0] = from;
    if (count == 1) return output;
    values[count - 1] = to;
    const double step = (to - from) / static_cast<double>(count - 1);
    for (int64_t index = 1; index < count - 1; ++index)
        values[index] = from + static_cast<double>(index) * step;
    return output;
}

Tensor slingshot_curve_mean(const std::vector<Tensor>& curves) {
    TORCH_CHECK(!curves.empty(), "at least one curve is required");
    Tensor stacked = torch::stack(curves, 0);
#ifdef TENEX_WITH_CUDA
    if (stacked.is_cuda()) return slingshot_curve_mean_cuda(stacked);
#endif
    Tensor output = torch::empty(stacked.sizes().slice(1), stacked.options());
    const int64_t values_per_curve = output.numel();
    const double* input = stacked.data_ptr<double>();
    double* result = output.data_ptr<double>();
    for (int64_t value = 0; value < values_per_curve; ++value) {
        ReferenceFloat sum = 0.0L;
        for (int64_t curve = 0; curve < stacked.size(0); ++curve)
            sum += static_cast<ReferenceFloat>(
                input[curve * values_per_curve + value]);
        result[value] = static_cast<double>(
            sum / static_cast<ReferenceFloat>(stacked.size(0)));
    }
    return output;
}

// Linear interpolation of the rows of y (k x c) at the queries xout, for non-decreasing
// abscissae x (k), ties taken in the given order, constant beyond the end abscissae:
// - a query below x[0] returns the first row and a query above x[k-1] the last row, bit
//   for bit;
// - a query inside [x[0], x[k-1]] lies in the bracket x[lo] <= q < x[lo+1] (the last
//   bracket for q == x[k-1]) and gives y[lo] + t (y[lo+1] - y[lo]) with
//   t = (q - x[lo]) / (x[lo+1] - x[lo]), each operation rounded once;
// - a query equal to x[lo] or x[lo+1] returns that row unchanged (y[lo] + (y[lo+1] - y[lo])
//   can differ from y[lo+1] by one or two units in the last place).
Tensor interpolate_sorted(const Tensor& x, const Tensor& y, const Tensor& xout) {
    TORCH_CHECK(x.dim() == 1 && y.size(0) == x.numel(), "invalid interpolation arrays");
    const int64_t k = x.numel();
    if (k == 1) return y.index({0}).unsqueeze(0).expand({xout.numel(), y.size(1)}).clone();
    Tensor right = at::searchsorted(x.contiguous(), xout.contiguous(), false, true);
    Tensor lo = (right - 1).clamp(0, k - 2);
    Tensor hi = lo + 1;
    Tensor x0 = x.index_select(0, lo), x1 = x.index_select(0, hi);
    Tensor y0 = y.index_select(0, lo), y1 = y.index_select(0, hi);
    Tensor denom = x1 - x0;
    Tensor t = torch::where(denom != 0.0, (xout - x0) / denom, torch::ones_like(denom))
                   .clamp(0.0, 1.0);
    Tensor interpolated = y0 + t.unsqueeze(1) * (y1 - y0);
    Tensor exact_lo = (xout == x0).unsqueeze(1);
    Tensor exact_hi = (xout == x1).unsqueeze(1);
    Tensor inside = torch::where(exact_hi, y1, torch::where(exact_lo, y0, interpolated));
    Tensor below = (xout < x.index({0})).unsqueeze(1);
    Tensor above = (xout > x.index({k - 1})).unsqueeze(1);
    return torch::where(above, y.index({k - 1}).unsqueeze(0),
                        torch::where(below, y.index({0}).unsqueeze(0), inside));
}

// Linear interpolation with tied abscissae replaced by their mean ordinate, constant beyond
// the end abscissae, for an ordinate matrix: when x has tied
// values, the rows of y are grouped by equal x, each group (a single row included) is
// reduced to its two-pass binary80 mean (host or CUDA), and the group means are
// interpolated at xout by interpolate_sorted; without ties the rows are interpolated as given
// (so a -0 ordinate stays -0).
Tensor interpolate_tie_means(const Tensor& x, const Tensor& y,
                        const Tensor& xout) {
    TORCH_CHECK(x.dim() == 1 && y.dim() == 2 && y.size(0) == x.numel(),
                "invalid interpolation arrays");
    TORCH_CHECK(y.scalar_type() == torch::kFloat64 && x.numel() > 0 && y.size(1) > 0,
                "tie means need a nonempty float64 ordinate matrix");
    Tensor order = torch::argsort(x, true, 0, false);
    Tensor sorted_x = x.index_select(0, order);
    Tensor sorted_y = y.index_select(0, order).contiguous();
    auto unique_result = at::unique_consecutive(
        sorted_x, false, true, std::nullopt);
    Tensor counts = std::get<2>(unique_result).to(torch::kInt64).contiguous();
    const int64_t groups = counts.numel();
    Tensor starts = torch::cat({
        torch::zeros({1}, counts.options()),
        torch::cumsum(counts, 0).index({Slice(0, groups - 1)})}).contiguous();
    Tensor unique_x = sorted_x.index_select(0, starts);
    if (groups == x.numel()) return interpolate_sorted(sorted_x, sorted_y, xout);
    const int64_t dimensions = y.size(1);
    Tensor means = torch::empty({groups, dimensions}, y.options());
    if (sorted_y.is_cuda()) {
#ifdef TENEX_WITH_CUDA
        const c10::cuda::CUDAGuard device_guard(sorted_y.device());
        const tnx_traj::Status status = tnx_traj::curve::group_means_cuda(
            sorted_y.data_ptr<double>(), dimensions, starts.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(), groups, means.data_ptr<double>(),
            bridge::current_stream(sorted_y), bridge::device_allocator());
        bridge::check(status, tnx_traj::Diagnostics{}, "Slingshot tie means");
#else
        TORCH_CHECK(false, "Slingshot CUDA support is not compiled");
#endif
    } else {
        bridge::HostFpuGuard fpu_guard;
        tnx_traj::curve::group_means_host(
            sorted_y.data_ptr<double>(), dimensions, starts.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(), groups, means.data_ptr<double>());
    }
    return interpolate_sorted(unique_x, means, xout);
}

Tensor bspline_basis(const Tensor& x, const Tensor& knots, int degree) {
    const int64_t intervals = knots.numel() - 1;
    Tensor left = x.unsqueeze(1) >= knots.index({Slice(0, knots.numel() - 1)}).unsqueeze(0);
    Tensor right = x.unsqueeze(1) < knots.index({Slice(1)}).unsqueeze(0);
    Tensor b = (left & right).to(x.scalar_type());
    // The normalized maximum can land one rounding unit below the final knot
    // on CUDA even though it is the same source value used to construct that
    // knot. Treat that narrow interval as the closed right endpoint. Integer
    // row indices also avoid mixed boolean/integer index_put behavior that
    // can differ between CPU and CUDA for the final basis column.
    const double endpoint = knots.index({knots.numel() - 1}).item<double>();
    const double endpoint_tolerance = 64.0 *
        std::numeric_limits<double>::epsilon() *
        std::max(1.0, std::abs(endpoint));
    Tensor at_end = x >= endpoint - endpoint_tolerance;
    Tensor end_rows = torch::nonzero(at_end).reshape({-1});
    if (end_rows.numel() > 0)
        b.index_put_({end_rows, intervals - 1}, 1.0);
    for (int p = 1; p <= degree; ++p) {
        const int64_t count = intervals - p;
        std::vector<Tensor> columns;
        columns.reserve(count);
        for (int64_t i = 0; i < count; ++i) {
            const double dl = (knots[i + p] - knots[i]).item<double>();
            const double dr = (knots[i + p + 1] - knots[i + 1]).item<double>();
            Tensor value = torch::zeros_like(x);
            if (dl > 0.0) value += (x - knots[i]) / dl * b.index({Slice(), i});
            if (dr > 0.0) value += (knots[i + p + 1] - x) / dr * b.index({Slice(), i + 1});
            columns.push_back(value);
        }
        b = torch::stack(columns, 1);
    }
    // The half-open Cox-de Boor intervals exclude the final knot. Restore the
    // conventional closed right boundary after recursion so the last sample
    // evaluates to the final basis function instead of an all-zero row.
    if (end_rows.numel() > 0) {
        b.index_put_({end_rows}, 0.0);
        b.index_put_({end_rows, b.size(1) - 1}, 1.0);
    }
    return b;
}

void require_nearest_rounding() {
    // The host curve accessors and the binary80 test bindings accumulate in
    // ReferenceFloat: native x87 binary80 where available, otherwise integer
    // binary80 arithmetic selected at build time. Both require nearest rounding
    // for binary64 inputs and outputs.
    TORCH_CHECK(
        std::fegetround() == FE_TONEAREST,
        "the extended-precision reductions require round-to-nearest arithmetic");
}

// Slingshot's smoothing spline (host or CUDA): the weighted cubic smoothing spline of y on
// lambda with target_df degrees of freedom (pseudotimes pooled within pooling_tolerance)
// evaluated at lambda, for every column of y.
// With more requested degrees of freedom than unique pseudotimes the smoothing parameter
// is selected by GCV with one warning per column, as the reference does; the warnings
// are recorded for the entry point of the call, which issues them as Python UserWarning
// (this function also runs on worker threads). Inputs on which a factorization fails are
// outside the supported scope and raise.
Tensor smoothing_spline_df5(const Tensor& lambda_input, const Tensor& y_input,
                         const Tensor& weights_input,
                         double target_df = 5.0,
                         double pooling_tolerance = 1.0e-4,
                         const Tensor& sorted_order = Tensor(),
                         tnx_traj::Status* failed_status = nullptr,
                         bool emit_warnings = true) {
    TORCH_CHECK(lambda_input.dim() == 1 && y_input.dim() == 2 &&
                    weights_input.dim() == 1,
                "invalid banded spline input shapes");
    Tensor lambda = lambda_input.to(torch::kFloat64).contiguous();
    Tensor y = y_input.to(lambda.device(), torch::kFloat64).contiguous();
    Tensor weights = weights_input.to(lambda.device(), torch::kFloat64).contiguous();
    const int64_t n = lambda.numel();
    const int64_t dimensions = y.size(1);
    TORCH_CHECK(y.size(0) == n && weights.numel() == n,
                "banded spline inputs must have matching rows");
    TORCH_CHECK(n > 0 && dimensions > 0,
                "a banded spline requires observations and responses");
    TORCH_CHECK(std::isfinite(target_df) && target_df > 1.0,
                "spline df must be finite and greater than one");
    TORCH_CHECK(std::isfinite(pooling_tolerance) && pooling_tolerance > 0.0,
                "spline tolerance must be finite and positive");
    TORCH_CHECK(torch::isfinite(lambda).all().item<bool>(),
                "banded spline pseudotimes must be finite");
    TORCH_CHECK(torch::isfinite(weights).all().item<bool>(),
                "banded spline weights must be finite");
    TORCH_CHECK((weights >= 0.0).all().item<bool>(),
                "banded spline weights must be non-negative");
    TORCH_CHECK(torch::isfinite(y).all().item<bool>(),
                "banded spline responses must be finite");

    tnx_traj::spline::Options options;
    options.target_df = target_df;
    options.pooling_tolerance = pooling_tolerance;
    options.allow_gcv = true;
    Tensor fitted = torch::empty_like(y);
    tnx_traj::Diagnostics diagnostics;
    tnx_traj::Status status = tnx_traj::Status::internal_error;
    if (!lambda.is_cuda()) {
        bridge::HostFpuGuard fpu_guard;
        Tensor order;
        if (sorted_order.defined() && !sorted_order.is_cuda() && sorted_order.numel() == n) {
            order = sorted_order.to(torch::kInt64).contiguous();
            options.sorted_order = order.data_ptr<int64_t>();
        }
        status = tnx_traj::spline::smoothing_spline_host(
            lambda.data_ptr<double>(), y.data_ptr<double>(),
            weights.data_ptr<double>(), n, dimensions, options,
            fitted.data_ptr<double>(), nullptr, &diagnostics);
    } else {
#ifdef TENEX_WITH_CUDA
        const c10::cuda::CUDAGuard device_guard(lambda.device());
        bridge::HostFpuGuard fpu_guard;
        status = tnx_traj::spline::smoothing_spline_cuda(
            lambda.data_ptr<double>(), y.data_ptr<double>(),
            weights.data_ptr<double>(), n, dimensions, options,
            fitted.data_ptr<double>(), bridge::current_stream(lambda),
            bridge::device_allocator(), nullptr, &diagnostics);
#else
        TORCH_CHECK(false, "Slingshot CUDA support is not compiled");
#endif
    }
    if (emit_warnings) bridge::emit_warnings(diagnostics);
    if (failed_status != nullptr) *failed_status = status;
    TORCH_CHECK(status != tnx_traj::Status::unsupported,
                "smoothing-spline input outside the supported reference scope "
                "(the reference fallback after a failed factorization is not reproduced): ",
                diagnostics.message);
    bridge::check(status, diagnostics, "Slingshot smoothing spline", lambda.is_cuda() ? lambda.device().index() : -1);
    return fitted.to(y_input.scalar_type());
}

Tensor resample_polyline_cpu(const Tensor& points, int64_t n_out,
                             const torch::Device& device) {
    Tensor p = points.to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t n = p.size(0), d = p.size(1);
    const double* src = p.data_ptr<double>();
    std::vector<double> cumulative(n, 0.0);
    for (int64_t i = 1; i < n; ++i) {
        double s = 0.0;
        for (int64_t j = 0; j < d; ++j) {
            const double v = src[i * d + j] - src[(i - 1) * d + j];
            s += v * v;
        }
        cumulative[i] = cumulative[i - 1] + std::sqrt(s);
    }
    std::vector<double> out(n_out * d, 0.0);
    const double total = cumulative.back();
    if (!(total > 0.0)) {
        for (int64_t i = 0; i < n_out; ++i)
            std::copy(src, src + d, out.data() + i * d);
    } else {
        int64_t seg = 0;
        for (int64_t i = 0; i < n_out; ++i) {
            const double target = total * i / std::max<int64_t>(1, n_out - 1);
            while (seg + 1 < n - 1 && cumulative[seg + 1] < target) ++seg;
            const double width = cumulative[seg + 1] - cumulative[seg];
            const double t = width > 0.0 ? (target - cumulative[seg]) / width : 0.0;
            for (int64_t j = 0; j < d; ++j) {
                out[i * d + j] = (1.0 - t) * src[seg * d + j] + t * src[(seg + 1) * d + j];
            }
        }
    }
    return torch::from_blob(out.data(), {n_out, d}, torch::kFloat64).clone().to(device);
}

Tensor smooth_curve(const Tensor& x, const Tensor& lambda, const Tensor& weights,
                    int64_t n_points, double bandwidth_fraction) {
    Tensor active = weights > 0.0;
    TORCH_CHECK(active.any().item<bool>(), "a lineage has no cells");
    Tensor lam = lambda.index({active});
    Tensor w = weights.index({active});
    Tensor xa = x.index({active});
    const double lo = lam.min().item<double>();
    const double hi = lam.max().item<double>();
    const double span = std::max(hi - lo, 1e-12);
    const double bw = std::max(span * bandwidth_fraction, span / std::max<int64_t>(n_points - 1, 1));
    Tensor targets = torch::linspace(lo, hi, n_points, x.options());
    std::vector<Tensor> fitted;
    fitted.reserve(n_points);
    for (int64_t i = 0; i < n_points; ++i) {
        Tensor z = (lam - targets[i]) / bw;
        Tensor kw = torch::exp(-0.5 * z * z) * w;
        Tensor denom = kw.sum().clamp_min(std::numeric_limits<double>::epsilon());
        fitted.push_back((kw.unsqueeze(1) * xa).sum(0) / denom);
    }
    return torch::stack(fitted, 0);
}

enum class SlingshotSingularPolicy : int64_t {
    Reference = 0,
    Regularized = 1,
};

struct SlingshotReferenceSolve {
    std::vector<double> inverse;
    double reciprocal_condition_number;
    double distance;
};

struct SlingshotClusterGeometry {
    Tensor centers;
    Tensor counts;
    Tensor raw_distances;
    Tensor floored_distances;
    Tensor reciprocal_condition_numbers;
    Tensor regularized_pairs;
    bool full_covariance;
};

// First principal component of the member rows, on the device of the rows: the standard
// deviation (0-dim) and the loading; with full, also the singular values and VT.
struct SlingshotReferencePc1 {
    Tensor standard_deviation;
    Tensor loading;
    Tensor singular_values;
    Tensor vt;
};

SlingshotReferencePc1 slingshot_reference_pc1(const Tensor& member_x, bool full = false) {
    TORCH_CHECK(member_x.dim() == 2 && member_x.size(0) >= 2 &&
                    member_x.size(1) >= 1,
                "single-cluster Slingshot PC1 needs at least two cells and "
                "one coordinate");
    const int64_t rows64 = member_x.size(0);
    const int64_t columns64 = member_x.size(1);
    const bool device_domain = std::min(rows64, columns64) <= 128;
    TORCH_CHECK(!member_x.is_cuda() || device_domain,
                "wide single-cluster CUDA PC1 requires a native CUDA SVD (CPU fallback is disabled)");
    TORCH_CHECK(rows64 <= std::numeric_limits<int>::max() &&
                    columns64 <= std::numeric_limits<int>::max(),
                "single-cluster Slingshot PC1 exceeds LP64 LAPACK limits");
#if defined(TENEX_WITH_CUDA)
    if (member_x.is_cuda()) {
        // The shared code of slingshot_pc1/ on the device: the rows stay on the device,
        // with the bits of the CPU path below.
        slingshot_pc1::Pc1Tensors pc1 = slingshot_pc1::principal_component_cuda(member_x, full);
        return {pc1.standard_deviation, pc1.loading, pc1.singular_values, pc1.vt};
    }
#endif
    {
        // The CPU path runs tnx_ob034::dgesdd, whose workspace sizes are 32-bit integers (as in the reference): the
        // workspace of the call (its query for JOBZ = 'S', slingshot_pc1::gesdd_lwork in 64-bit integers) and the
        // queries of its blocked reductions ((cells + coordinates) times the block size) have to stay at most
        // 2^31 - 1. Checked before the rows are copied.
        const int64_t workspace = std::max(slingshot_pc1::gesdd_lwork(rows64, columns64),
                                           (rows64 + columns64) * slingshot_pc1::kNb);
        TORCH_CHECK_VALUE(workspace <= static_cast<int64_t>(std::numeric_limits<int>::max()),
                          "single-cluster Slingshot PC1: ", rows64, " cells x ", columns64,
                          " coordinates need a LAPACK DGESDD workspace of ", workspace,
                          " values, above the 32-bit limit of its sizes (2^31 - 1); reduce the coordinates, for "
                          "example with PCA");
    }
    Tensor host = member_x.to(torch::kCPU, torch::kFloat64).contiguous();
    const double* input = host.data_ptr<double>();
    for (int64_t index = 0; index < host.numel(); ++index)
        TORCH_CHECK(std::isfinite(input[index]),
                    "single-cluster Slingshot PC1 coordinates must be finite");

    const int rows = static_cast<int>(rows64);
    const int columns = static_cast<int>(columns64);
    const int minimum = std::min(rows, columns);
    std::vector<double> centered(rows64 * columns64);
    for (int64_t column = 0; column < columns64; ++column) {
        ReferenceFloat sum = 0.0L;
        for (int64_t row = 0; row < rows64; ++row)
            sum += static_cast<ReferenceFloat>(
                input[row * columns64 + column]);
        const double center =
            static_cast<double>(sum / static_cast<ReferenceFloat>(rows64));
        for (int64_t row = 0; row < rows64; ++row)
            centered[column * rows64 + row] =
                input[row * columns64 + column] - center;
    }
    // The difference of a finite coordinate and the mean of its column can leave the
    // binary64 range; the factorization needs finite values.
    TORCH_CHECK_VALUE(tnx_traj::all_values_finite(centered.data(),
                                                  static_cast<int64_t>(centered.size())),
                      tnx_traj::centered_range_message("single-cluster Slingshot PC1"));

    // The first principal component equals that of the reference (centered, not
    // scaled): the first right singular vector and singular value of the centered
    // coordinates from DGESDD with jobz = 'S'. tnx_ob034::dgesdd is the native
    // OpenBLAS 0.3.34 reproduction with its lapack-netlib (the SkylakeX kernels with the
    // blocking of the reference system, DGEMM P = Q = 512), which gives the bits of
    // the reference for every shape (the blocked QR, LQ and bidiagonalisation above
    // 128) on every CPU, whatever instruction set its kernels use.
    auto svd = &tnx_ob034::dgesdd;
    const char some_vectors = 'S';
    const int leading_rows = rows;
    const int leading_u = rows;
    const int leading_vt = minimum;
    std::vector<double> singular_values(minimum);
    std::vector<double> left_vectors(rows64 * minimum);
    std::vector<double> right_vectors_transposed(minimum * columns64);
    std::vector<int> integer_work(
        static_cast<size_t>(8) * static_cast<size_t>(minimum));
    std::vector<double> matrix = centered;
    double workspace_query = 0.0;
    int workspace_size = -1;
    int info = 0;
    svd(
        &some_vectors, &rows, &columns, matrix.data(), &leading_rows,
        singular_values.data(), left_vectors.data(), &leading_u,
        right_vectors_transposed.data(), &leading_vt, &workspace_query,
        &workspace_size, integer_work.data(), &info, 1);
    TORCH_CHECK(
        info == 0 && std::isfinite(workspace_query) &&
            workspace_query >= 1.0 &&
            workspace_query <=
                static_cast<double>(std::numeric_limits<int>::max()),
        "single-cluster Slingshot PC1 LAPACK dgesdd workspace query failed "
        "with info=", info);
    workspace_size = static_cast<int>(workspace_query);
    std::vector<double> workspace(workspace_size);
    matrix = centered;
    info = 0;
    svd(
        &some_vectors, &rows, &columns, matrix.data(), &leading_rows,
        singular_values.data(), left_vectors.data(), &leading_u,
        right_vectors_transposed.data(), &leading_vt, workspace.data(),
        &workspace_size, integer_work.data(), &info, 1);
    TORCH_CHECK(info >= 0,
                "single-cluster Slingshot PC1 LAPACK dgesdd received invalid "
                "argument ", -info);
    TORCH_CHECK(info == 0,
                "single-cluster Slingshot PC1 LAPACK dgesdd did not converge, "
                "info=", info);
    TORCH_CHECK(std::isfinite(singular_values[0]),
                "single-cluster Slingshot PC1 produced a nonfinite singular "
                "value");
    std::vector<double> direction(columns64);
    for (int64_t column = 0; column < columns64; ++column)
        direction[column] =
            right_vectors_transposed[column * minimum];
    const double standard_deviation =
        singular_values[0] /
        std::sqrt(static_cast<double>(std::max<int64_t>(1, rows64 - 1)));
    const auto real = torch::TensorOptions().dtype(torch::kFloat64);
    SlingshotReferencePc1 out;
    out.standard_deviation = torch::full({}, standard_deviation, real);
    out.loading = double_vector_tensor(direction, torch::kCPU);
    if (full) {
        out.singular_values = double_vector_tensor(singular_values, torch::kCPU);
        // VT is column-major (minimum x columns): the transpose of a columns x minimum
        // row-major array.
        out.vt = double_vector_tensor(right_vectors_transposed, torch::kCPU)
                     .view({columns64, static_cast<int64_t>(minimum)})
                     .t()
                     .contiguous();
    }
    return out;
}

// Reference solve of one covariance sum (column-major) and center difference with the
// shared code of slingshot_geometry/reference_solve.h: the inverse, the reciprocal
// condition number (an error below DBL_EPSILON) and the scaled distance.
SlingshotReferenceSolve slingshot_reference_solve(
        const std::vector<double>& matrix_column_major,
        const std::vector<double>& delta) {
    const int64_t dimensions = static_cast<int64_t>(delta.size());
    TORCH_CHECK(dimensions >= 1 &&
                dimensions <= std::numeric_limits<int>::max(),
                "invalid Slingshot covariance dimension");
    TORCH_CHECK(static_cast<int64_t>(matrix_column_major.size()) ==
                    dimensions * dimensions,
                "Slingshot covariance matrix has an invalid size");
    namespace sg = slingshot_geometry;
    const int64_t bytes = sg::pair_work_bytes(dimensions);
#if defined(_WIN32)
    std::unique_ptr<unsigned char, void (*)(void*)> buffer(
        static_cast<unsigned char*>(_aligned_malloc(static_cast<size_t>((bytes + 63) / 64 * 64), 64)), _aligned_free);
#else
    std::unique_ptr<unsigned char, void (*)(void*)> buffer(
        static_cast<unsigned char*>(std::aligned_alloc(64, (bytes + 63) / 64 * 64)), std::free);
#endif
    TORCH_CHECK(buffer != nullptr, "Slingshot reference solve: workspace allocation failed");
    double* delta_values = nullptr;
    const sg::PairWork work = sg::bind_pair_work(buffer.get(), dimensions, &delta_values);
    std::copy(matrix_column_major.begin(), matrix_column_major.end(), work.factor);
    std::copy(delta.begin(), delta.end(), delta_values);
    double reciprocal = 0.0;
    double distance = 0.0;
    int32_t detail = 0;
    const int32_t status = sg::reference_pair_solve(
        dimensions, delta_values, work, &reciprocal, &distance, &detail);
    sg::raise_pair_status(status, detail, reciprocal, false, sg::kWordingHard);
    return {std::vector<double>(work.inverse, work.inverse + dimensions * dimensions),
            reciprocal, distance};
}

std::tuple<Tensor, Tensor, Tensor> slingshot_cluster_moments_cpu(
        const Tensor& x, const Tensor& labels, int64_t k) {
    TORCH_INTERNAL_ASSERT(!x.is_cuda() && !labels.is_cuda());
    TORCH_INTERNAL_ASSERT(x.scalar_type() == torch::kFloat64 &&
                          labels.scalar_type() == torch::kInt64 &&
                          x.is_contiguous() && labels.is_contiguous());
    const int64_t n = x.size(0);
    const int64_t d = x.size(1);
    const double* coordinates = x.data_ptr<double>();
    const int64_t* codes = labels.data_ptr<int64_t>();
    const auto integer_options =
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
    Tensor counts = torch::zeros({k}, integer_options);
    int64_t* count_values = counts.data_ptr<int64_t>();
    int64_t observed = 0;
    for (int64_t row = 0; row < n; ++row) {
        const int64_t cluster = codes[row];
        if (cluster >= 0) {
            ++count_values[cluster];
            ++observed;
        }
    }

    std::vector<int64_t> offsets(k + 1, 0);
    for (int64_t cluster = 0; cluster < k; ++cluster)
        offsets[cluster + 1] = offsets[cluster] + count_values[cluster];
    std::vector<int64_t> next = offsets;
    std::vector<int64_t> rows(observed, 0);
    for (int64_t row = 0; row < n; ++row) {
        const int64_t cluster = codes[row];
        if (cluster >= 0) rows[next[cluster]++] = row;
    }

    const auto real_options =
        torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    Tensor centers = torch::empty({k, d}, real_options);
    Tensor covariance = torch::empty({k, d, d}, real_options);
    double* center_values = centers.data_ptr<double>();
    double* covariance_values = covariance.data_ptr<double>();

    // The centers equal the Slingshot centers (weighted column means with the
    // cluster indicator as weights). They are computed on the rows of
    // each cluster, gathered in row order, with unit weights.
    {
        std::vector<double> gathered(static_cast<size_t>(observed) * d);
        for (int64_t position = 0; position < observed; ++position)
            std::copy(coordinates + rows[position] * d,
                      coordinates + (rows[position] + 1) * d,
                      gathered.begin() + position * d);
        int64_t largest = 0;
        for (int64_t cluster = 0; cluster < k; ++cluster)
            largest = std::max(largest, count_values[cluster]);
        const std::vector<double> unit_weights(static_cast<size_t>(largest), 1.0);
        bridge::HostFpuGuard fpu_guard;
        for (int64_t cluster = 0; cluster < k; ++cluster) {
            tnx_traj::curve::weighted_column_means_host(
                gathered.data() + offsets[cluster] * d, count_values[cluster], d,
                unit_weights.data(), center_values + cluster * d);
        }
    }

    // For one-hot Slingshot labels the products of the centered coordinates
    // are summed in the original row order in binary80, rounded once to
    // binary64 and only then divided by n_c - 1. This matches the covariance
    // of the reference at rounding boundaries.
    tnx_pt::bridge::parallel_for(0, k * d, 1, [&](int64_t begin_output,
                                      int64_t end_output) {
        const tnx_traj::HostArithmeticScope arithmetic;
        for (int64_t output = begin_output; output < end_output; ++output) {
            const int64_t cluster = output / d;
            const int64_t row_coordinate = output - cluster * d;
            const int64_t begin = offsets[cluster];
            const int64_t end = offsets[cluster + 1];
            const int64_t count = end - begin;
            for (int64_t column_coordinate = 0;
                 column_coordinate <= row_coordinate; ++column_coordinate) {
                double value = std::numeric_limits<double>::quiet_NaN();
                if (count > 1) {
                    ReferenceFloat sum = 0.0L;
                    const double row_center =
                        center_values[cluster * d + row_coordinate];
                    const double column_center =
                        center_values[cluster * d + column_coordinate];
                    for (int64_t position = begin; position < end;
                         ++position) {
                        const int64_t data_row = rows[position];
                        const double left =
                            coordinates[data_row * d + row_coordinate] -
                            row_center;
                        const double right =
                            coordinates[data_row * d + column_coordinate] -
                            column_center;
                        sum += static_cast<ReferenceFloat>(left) *
                               static_cast<ReferenceFloat>(right);
                    }
                    const double cross_product = static_cast<double>(sum);
                    value = cross_product /
                            static_cast<double>(count - 1);
                }
                covariance_values[
                    (cluster * d + row_coordinate) * d +
                    column_coordinate] = value;
                covariance_values[
                    (cluster * d + column_coordinate) * d +
                    row_coordinate] = value;
            }
        }
    });
    return {centers, covariance, counts};
}

// A step of Slingshot on a device, refused (tenex_memory::DeviceRefusal, MemoryRefusalError in Python) before it
// allocates when the device cannot hold its blocks (in the order it makes them, held at one time) beside what the call
// holds (tnx_pt::memory::require_blocks_room).
void require_slingshot_step(const Tensor& like, const std::vector<int64_t>& blocks, const std::string& step) {
#if defined(TENEX_WITH_CUDA)
    if (like.is_cuda())
        memory::require_blocks_room("Slingshot: " + step, blocks, like.device().index(), "",
                                    ". Use a device with more memory or device='cpu'");
#else
    (void)like;
    (void)blocks;
    (void)step;
#endif
}

Tensor slingshot_hard_cluster_medians(
        const Tensor& x, const Tensor& labels, int64_t k, int64_t largest) {
    {
        // The blocks of the median of the largest cluster of `largest` cells: the centers, the flags of its cells,
        // their positions, its rows, their sort along the cells (at most eight copies of the rows, a temporary of 2.05
        // times the rows and one of a fortieth of them with 4 KiB, as the PyTorch allocator records the sort of 1e3 to
        // 1e7 rows of 1 to 50 columns, at most 80.5 bytes an entry) and the median row.
        const int64_t n = x.size(0), d = x.size(1);
        const int64_t rows = 8 * largest * d;
        std::vector<int64_t> blocks{8 * k * d, n};
        memory::append_nonzero_blocks(blocks, n, largest);
        blocks.push_back(rows);
        blocks.insert(blocks.end(), 8, rows);
        blocks.insert(blocks.end(), {rows / 20 * 41, rows / 40 + 4096, 8 * d, 8 * d, 8 * d});
        require_slingshot_step(x, blocks, "the cluster medians of " + std::to_string(n) + " cells");
    }
    Tensor centers = torch::empty({k, x.size(1)}, x.options());
    for (int64_t cluster = 0; cluster < k; ++cluster) {
        Tensor members = x.index({labels == cluster});
        TORCH_CHECK(members.size(0) > 0,
                    "every cluster code must be represented");
        Tensor sorted = std::get<0>(members.sort(0));
        const int64_t count = sorted.size(0);
        Tensor median = sorted.index({count / 2});
        if (count % 2 == 0) {
            median = (sorted.index({count / 2 - 1}) + median) / 2.0;
        }
        centers.index_put_({cluster}, median);
    }
    return centers;
}

struct SlingshotSoftMembership {
    Tensor stored;
    Tensor topology;
    Tensor observed;
};

SlingshotSoftMembership prepare_slingshot_soft_membership_host(
        const Tensor& membership_input, const Tensor& x, int64_t k) {
    TORCH_CHECK_VALUE(membership_input.dim() == 2 &&
                          membership_input.size(0) == x.size(0) &&
                          membership_input.size(1) == k,
                      "cluster membership must have shape (cells, clusters)");
    Tensor host = membership_input.to(
        torch::kCPU, torch::kFloat64).contiguous();
    const int64_t n = host.size(0);
    const double* input = host.data_ptr<double>();
    std::vector<double> stored(input, input + n * k);
    std::vector<double> row_sums(n, 0.0);
    bool normalize_stored = false;
    for (int64_t row = 0; row < n; ++row) {
        ReferenceFloat sum = 0.0L;
        for (int64_t cluster = 0; cluster < k; ++cluster) {
            const double value = stored[row * k + cluster];
            TORCH_CHECK_VALUE(std::isfinite(value) && value >= 0.0,
                              "cluster membership must be finite and non-negative");
            sum += static_cast<ReferenceFloat>(value);
        }
        row_sums[row] = static_cast<double>(sum);
        if (row_sums[row] > 1.0) normalize_stored = true;
    }
    if (normalize_stored) {
        for (int64_t row = 0; row < n; ++row) {
            TORCH_CHECK_VALUE(row_sums[row] > 0.0,
                              "normalizing memberships with an empty row would "
                              "produce nonfinite reference weights");
            for (int64_t cluster = 0; cluster < k; ++cluster)
                stored[row * k + cluster] /= row_sums[row];
            row_sums[row] = 1.0;
        }
    }

    std::vector<double> topology(stored);
    std::vector<uint8_t> observed_values(n, 0);
    std::vector<ReferenceFloat> column_sums(k, 0.0L);
    for (int64_t row = 0; row < n; ++row) {
        ReferenceFloat sum = 0.0L;
        for (int64_t cluster = 0; cluster < k; ++cluster)
            sum += static_cast<ReferenceFloat>(stored[row * k + cluster]);
        const double row_sum = static_cast<double>(sum);
        if (row_sum <= 0.0) continue;
        observed_values[row] = 1;
        for (int64_t cluster = 0; cluster < k; ++cluster) {
            topology[row * k + cluster] /= row_sum;
            column_sums[cluster] += static_cast<ReferenceFloat>(
                topology[row * k + cluster]);
        }
    }
    for (int64_t cluster = 0; cluster < k; ++cluster)
        TORCH_CHECK_VALUE(column_sums[cluster] > 0.0L,
                          "every membership column must be represented");

    const auto double_options = torch::TensorOptions()
                                    .dtype(torch::kFloat64)
                                    .device(torch::kCPU);
    const auto byte_options = torch::TensorOptions()
                                  .dtype(torch::kUInt8)
                                  .device(torch::kCPU);
    Tensor stored_tensor = torch::from_blob(
        stored.data(), {n, k}, double_options).clone().to(x.device());
    Tensor topology_tensor = torch::from_blob(
        topology.data(), {n, k}, double_options).clone().to(x.device());
    Tensor observed_tensor = torch::from_blob(
        observed_values.data(), {n}, byte_options).clone()
                                 .to(torch::kBool).to(x.device());
    return {stored_tensor, topology_tensor, observed_tensor};
}

SlingshotSoftMembership prepare_slingshot_soft_membership(
        const Tensor& membership_input, const Tensor& x, int64_t k) {
#ifdef TENEX_WITH_CUDA
    if (x.is_cuda()) {
        Tensor stored;
        Tensor topology;
        Tensor observed;
        std::tie(stored, topology, observed) =
            slingshot_prepare_soft_membership_cuda(
                membership_input.to(x.device(), torch::kFloat64).contiguous(),
                k);
        return {stored, topology, observed};
    }
#else
    TORCH_CHECK(!x.is_cuda(), "Slingshot CUDA support is not compiled");
#endif
    return prepare_slingshot_soft_membership_host(membership_input, x, k);
}

std::pair<Tensor, Tensor> slingshot_weighted_centers_host(
        const Tensor& x, const Tensor& membership) {
    Tensor x_host = x.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor membership_host = membership.to(
        torch::kCPU, torch::kFloat64).contiguous();
    const int64_t n = x_host.size(0);
    const int64_t d = x_host.size(1);
    const int64_t k = membership_host.size(1);
    const double* coordinates = x_host.data_ptr<double>();
    const double* weights = membership_host.data_ptr<double>();
    std::vector<double> centers(k * d, 0.0);
    std::vector<double> sums(k, 0.0);
    for (int64_t cluster = 0; cluster < k; ++cluster) {
        ReferenceFloat sum = 0.0L;
        for (int64_t row = 0; row < n; ++row)
            sum += static_cast<ReferenceFloat>(weights[row * k + cluster]);
        sums[cluster] = static_cast<double>(sum);
        TORCH_CHECK_VALUE(sums[cluster] > 0.0 && std::isfinite(sums[cluster]),
                          "every membership column must have positive finite weight");
        for (int64_t coordinate = 0; coordinate < d; ++coordinate) {
            ReferenceFloat weighted_sum = 0.0L;
            for (int64_t row = 0; row < n; ++row) {
                const double normalized =
                    weights[row * k + cluster] / sums[cluster];
                const double product =
                    coordinates[row * d + coordinate] * normalized;
                weighted_sum += static_cast<ReferenceFloat>(product);
            }
            centers[cluster * d + coordinate] =
                static_cast<double>(weighted_sum);
        }
    }
    const auto options = torch::TensorOptions()
                             .dtype(torch::kFloat64)
                             .device(torch::kCPU);
    return {
        torch::from_blob(centers.data(), {k, d}, options).clone()
            .to(x.device()),
        torch::from_blob(sums.data(), {k}, options).clone()
            .to(x.device())
    };
}

std::pair<Tensor, Tensor> slingshot_weighted_centers(
        const Tensor& x, const Tensor& membership) {
#ifdef TENEX_WITH_CUDA
    if (x.is_cuda()) {
        Tensor centers;
        Tensor sums;
        std::tie(centers, sums) =
            slingshot_weighted_centers_cuda(x, membership);
        return {centers, sums};
    }
#else
    TORCH_CHECK(!x.is_cuda(), "Slingshot CUDA support is not compiled");
#endif
    return slingshot_weighted_centers_host(x, membership);
}

int64_t slingshot_soft_table_min_frequency_host(const Tensor& membership,
                                                 const Tensor& observed) {
    Tensor weights = membership.to(
        torch::kCPU, torch::kFloat64).contiguous();
    Tensor keep = observed.to(torch::kCPU, torch::kBool).contiguous();
    const int64_t n = weights.size(0);
    const int64_t k = weights.size(1);
    const double* values = weights.data_ptr<double>();
    const bool* keep_values = keep.data_ptr<bool>();
    std::unordered_map<uint64_t, int64_t> frequencies;
    for (int64_t row = 0; row < n; ++row) {
        if (!keep_values[row]) continue;
        for (int64_t cluster = 0; cluster < k; ++cluster) {
            const double value = values[row * k + cluster];
            uint64_t bits = 0;
            if (value != 0.0)
                std::memcpy(&bits, &value, sizeof(bits));
            ++frequencies[bits];
        }
    }
    TORCH_CHECK(!frequencies.empty(),
                "soft membership table must not be empty");
    int64_t minimum = std::numeric_limits<int64_t>::max();
    for (const auto& item : frequencies)
        minimum = std::min(minimum, item.second);
    return minimum;
}

int64_t slingshot_soft_table_min_frequency(const Tensor& membership,
                                            const Tensor& observed) {
#ifdef TENEX_WITH_CUDA
    if (membership.is_cuda())
        return slingshot_soft_table_min_frequency_cuda(
            membership, observed);
#else
    TORCH_CHECK(!membership.is_cuda(),
                "Slingshot CUDA support is not compiled");
#endif
    return slingshot_soft_table_min_frequency_host(membership, observed);
}

// The weighted covariance of a soft cluster divides by the sum of its normalized memberships
// less one: a column whose memberships sum to one (for example a single cell that belongs
// to that cluster only) has no covariance.
constexpr const char* kSoftCovarianceWithoutDegrees =
    "membership: the normalized memberships of a cluster sum to one (for example a single cell "
    "that belongs to that cluster only), so its weighted covariance has zero degrees of "
    "freedom. Give the cluster more cells or use dist_method='simple'";

Tensor slingshot_soft_covariance_openblas_host(
        const Tensor& x, const Tensor& topology_membership,
        const Tensor& centers, const Tensor& weight_sums) {
    Tensor x_host = x.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor weights_host = topology_membership.to(
        torch::kCPU, torch::kFloat64).contiguous();
    Tensor centers_host = centers.to(
        torch::kCPU, torch::kFloat64).contiguous();
    Tensor sums_host = weight_sums.to(
        torch::kCPU, torch::kFloat64).contiguous();
    const int64_t n = x_host.size(0);
    const int64_t d = x_host.size(1);
    const int64_t k = weights_host.size(1);
    const double* coordinates = x_host.data_ptr<double>();
    const double* weights = weights_host.data_ptr<double>();
    const double* center_values = centers_host.data_ptr<double>();
    const double* sums = sums_host.data_ptr<double>();
    std::vector<double> covariance(k * d * d, 0.0);
    std::vector<double> transformed(n * d, 0.0);
    for (int64_t cluster = 0; cluster < k; ++cluster) {
        for (int64_t row = 0; row < n; ++row) {
            const double root_weight =
                std::sqrt(weights[row * k + cluster]);
            for (int64_t coordinate = 0; coordinate < d; ++coordinate) {
                const double centered =
                    coordinates[row * d + coordinate] -
                    center_values[cluster * d + coordinate];
                transformed[row * d + coordinate] =
                    centered * root_weight;
            }
        }
        const double denominator = sums[cluster] - 1.0;
        TORCH_CHECK_VALUE(denominator != 0.0, kSoftCovarianceWithoutDegrees);
        for (int64_t right = 0; right < d; ++right) {
            for (int64_t left = 0; left <= right; ++left) {
                double total = 0.0;
                int64_t offset = 0;
                while (offset < n) {
                    const int64_t remaining = n - offset;
                    const int64_t block_size = remaining >= 1024
                        ? 512
                        : (remaining > 512 ? (remaining + 1) / 2 : remaining);
                    double partial = 0.0;
                    const int64_t tile_start = (right / 32) * 32;
                    const int64_t tile_width = std::min<int64_t>(
                        32, d - tile_start);
                    const bool split_lanes =
                        tile_width >= 12 && tile_width <= 15 &&
                        left >= tile_start + 8 && left <= tile_start + 11 &&
                        right >= tile_start + 8 && right <= tile_start + 11;
                    if (split_lanes) {
                        double even = 0.0;
                        double odd = 0.0;
                        const int64_t paired = block_size & ~int64_t{1};
                        for (int64_t index = 0; index < paired; index += 2) {
                            const int64_t even_row = offset + index;
                            const int64_t odd_row = even_row + 1;
                            even = std::fma(
                                transformed[even_row * d + left],
                                transformed[even_row * d + right], even);
                            odd = std::fma(
                                transformed[odd_row * d + left],
                                transformed[odd_row * d + right], odd);
                        }
                        partial = even + odd;
                        if (block_size != paired) {
                            const int64_t tail = offset + block_size - 1;
                            partial = std::fma(
                                transformed[tail * d + left],
                                transformed[tail * d + right], partial);
                        }
                    } else {
                        for (int64_t row = offset;
                             row < offset + block_size; ++row) {
                            partial = std::fma(
                                transformed[row * d + left],
                                transformed[row * d + right], partial);
                        }
                    }
                    total += partial;
                    offset += block_size;
                }
                const double value = total / denominator;
                covariance[(cluster * d + left) * d + right] = value;
                covariance[(cluster * d + right) * d + left] = value;
            }
        }
    }
    const auto options = torch::TensorOptions()
                             .dtype(torch::kFloat64)
                             .device(torch::kCPU);
    return torch::from_blob(
               covariance.data(), {k, d, d}, options)
        .clone().to(x.device());
}

Tensor slingshot_soft_covariance_openblas(
        const Tensor& x, const Tensor& topology_membership,
        const Tensor& centers, const Tensor& weight_sums) {
#ifdef TENEX_WITH_CUDA
    if (x.is_cuda())
        return slingshot_soft_covariance_cuda(
            x, topology_membership, centers, weight_sums);
#else
    TORCH_CHECK(!x.is_cuda(), "Slingshot CUDA support is not compiled");
#endif
    return slingshot_soft_covariance_openblas_host(
        x, topology_membership, centers, weight_sums);
}

// Cluster distances on the device of the centers (shared code on both devices); the
// results are on that device.
slingshot_geometry::DistanceResult cluster_distances(
        const Tensor& centers, const Tensor& covariance, const Tensor& counts, bool full,
        slingshot_geometry::DistanceKind kind, slingshot_geometry::DistanceWording wording) {
#ifdef TENEX_WITH_CUDA
    if (centers.is_cuda())
        return slingshot_geometry::cluster_distances_cuda(centers, covariance, counts, full,
                                                          kind, wording);
#else
    TORCH_CHECK(!centers.is_cuda(), "Slingshot CUDA support is not compiled");
#endif
    return slingshot_geometry::cluster_distances_host(centers, covariance, counts, full, kind,
                                                      wording);
}

// Euclidean cluster distances and their floor (no check of the distances).
std::pair<Tensor, Tensor> slingshot_simple_distances(
        const Tensor& centers) {
    slingshot_geometry::DistanceResult result = cluster_distances(
        centers, Tensor(), Tensor(), false, slingshot_geometry::kDistanceSimpleUnchecked,
        slingshot_geometry::kWordingSoft);
    return {result.raw, result.floored};
}

// Cluster graph stage of Slingshot on the device of the distances (shared code on both
// devices): the endpoint constraint of the floored distances (the topology distances),
// then the lineage step from the distances before the floor, with start_clusters and
// end_clusters zero-based and the outgroup option (omega_mode 1: the given omega, 2: the
// median tree weight times omega_scale). The errors are raised by the two functions
// below, in the order of the Slingshot driver.
slingshot_geometry::GraphRun run_cluster_graph(
        const Tensor& raw_distances, const Tensor& floored_distances,
        const std::vector<int64_t>& start_clusters,
        const std::vector<int64_t>& end_clusters, int64_t n_clusters,
        const SlingshotCurveOptions& options) {
    const slingshot_geometry::GraphArguments arguments{
        n_clusters, start_clusters.data(), static_cast<int64_t>(start_clusters.size()),
        end_clusters.data(), static_cast<int64_t>(end_clusters.size()), options.omega_mode,
        options.omega, options.omega_scale};
    // The pairing of the end clusters asks for a pending interrupt from time to time, on both
    // devices. The error that the signal handler raised is the error of the call.
#ifdef TENEX_WITH_CUDA
    slingshot_geometry::GraphRun run =
        raw_distances.is_cuda()
            ? slingshot_geometry::cluster_graph_cuda(raw_distances, floored_distances, arguments,
                                                     &bridge::stop_requested)
            : slingshot_geometry::cluster_graph_host(raw_distances, floored_distances, arguments,
                                                     &bridge::stop_requested);
#else
    TORCH_CHECK(!raw_distances.is_cuda(), "Slingshot CUDA support is not compiled");
    slingshot_geometry::GraphRun run = slingshot_geometry::cluster_graph_host(
        raw_distances, floored_distances, arguments, &bridge::stop_requested);
#endif
    if (run.control.message == slingshot_geometry::kGraphMessageStopped)
        bridge::raise_pending_error();
    return run;
}

void raise_graph_failure(const slingshot_geometry::GraphControl& control, const char* step) {
    tnx_traj::Diagnostics diagnostics;
    diagnostics.message = slingshot_geometry::graph_message_text(control.message);
    bridge::check(static_cast<tnx_traj::Status>(control.status), diagnostics, step);
}

// Error of the endpoint constraint (raised before the checks of the start clusters).
void raise_endpoint_failure(const slingshot_geometry::GraphControl& control) {
    if (control.status != 0 && control.stage == slingshot_geometry::kGraphStageEndpoints)
        raise_graph_failure(control, "Slingshot endpoint constraint");
}

// Checks of the outgroup options, the warning and the errors of the lineage step.
void raise_lineage_failure(const slingshot_geometry::GraphControl& control,
                           const SlingshotCurveOptions& options) {
    TORCH_CHECK(options.omega_mode >= 0 && options.omega_mode <= 2,
                "omega mode must be false, numeric, or automatic");
    TORCH_CHECK(std::isfinite(options.omega) && options.omega >= 0.0,
                "numeric omega must be finite and non-negative");
    TORCH_CHECK(std::isfinite(options.omega_scale) && options.omega_scale >= 0.0,
                "omega_scale must be finite and non-negative");
    if (control.asymmetric != 0) {
        tnx_traj::Diagnostics diagnostics;
        diagnostics.warnings.emplace_back(
            "cluster weight matrix is not symmetric, so each cluster pair uses the larger of its "
            "two entries");
        bridge::emit_warnings(diagnostics);
    }
    if (control.status == 0) return;
    if (control.stage == slingshot_geometry::kGraphStageLineages)
        raise_graph_failure(control, "Slingshot cluster lineages");
    TORCH_CHECK(control.stage != slingshot_geometry::kGraphStageFloor,
                "Slingshot cluster distances: the floored matrix of the geometry step "
                "differs from the floor of the lineage step");
    TORCH_CHECK(control.stage != slingshot_geometry::kGraphStageEdge,
                "Slingshot cluster tree edge outside the cluster range");
    TORCH_CHECK(false, "Slingshot cluster graph: internal status ", control.status);
}

SlingshotClusterGeometry cluster_geometry(
        const Tensor& x, const Tensor& labels, int64_t k,
        SlingshotSingularPolicy singular_policy,
        SlingshotDistanceMethod distance_method,
        bool nvidia_linalg_diagnostic = false) {
    const int64_t d = x.size(1);
    Tensor centers;
    Tensor cov;
    Tensor counts_i;
#ifdef TENEX_WITH_CUDA
    if (x.is_cuda()) {
        std::tie(centers, cov, counts_i) =
            slingshot_cluster_moments_cuda(x, labels, k);
    } else {
        std::tie(centers, cov, counts_i) =
            slingshot_cluster_moments_cpu(x, labels, k);
    }
#else
    TORCH_CHECK(!x.is_cuda(), "Slingshot CUDA support is not compiled");
    std::tie(centers, cov, counts_i) =
        slingshot_cluster_moments_cpu(x, labels, k);
#endif
    TORCH_CHECK((counts_i > 0).all().item<bool>(),
                "every cluster code must be represented");

    // With the default distance method the full covariance is used when the
    // number of clustered cells exceeds the number of coordinates; the smallest cluster size
    // does not decide and unclustered rows are not counted. This matches the
    // results of Slingshot 2.20.0 with hard labels.
    bool full = (counts_i.sum() > d).item<bool>();
    if (distance_method == SlingshotDistanceMethod::ScaledFull)
        full = true;
    else if (distance_method == SlingshotDistanceMethod::ScaledDiagonal ||
             distance_method == SlingshotDistanceMethod::Simple)
        full = false;
    if (singular_policy == SlingshotSingularPolicy::Regularized) {
        Tensor singleton = (counts_i <= 1).view({k, 1, 1});
        cov = torch::where(singleton, torch::zeros_like(cov), cov);
    }
    if (!full)
        cov = torch::diag_embed(torch::diagonal(cov, 0, -2, -1));

#ifdef TENEX_WITH_CUDA
    if (nvidia_linalg_diagnostic) {
        TORCH_CHECK(x.is_cuda(), "the NVIDIA linear algebra diagnostic requires CUDA");
        TORCH_CHECK(distance_method != SlingshotDistanceMethod::Simple,
                    "the NVIDIA covariance diagnostic requires a covariance distance");
        Tensor raw, floored, reciprocal, regularized;
        std::tie(raw, floored, reciprocal, regularized) =
            slingshot_covariance_distances_cuda(centers, cov, counts_i, full,
                singular_policy == SlingshotSingularPolicy::Regularized);
        return {centers, counts_i, raw, floored, reciprocal, regularized, full};
    }
#endif
    // Pair distances and their floor on the device of x (shared code on both devices).
    const slingshot_geometry::DistanceKind kind =
        distance_method == SlingshotDistanceMethod::Simple
            ? slingshot_geometry::kDistanceSimple
            : (singular_policy == SlingshotSingularPolicy::Reference
                   ? slingshot_geometry::kDistanceReference
                   : slingshot_geometry::kDistanceRegularized);
    slingshot_geometry::DistanceResult distances = cluster_distances(
        centers, cov, counts_i, full, kind, slingshot_geometry::kWordingHard);
    return {centers, counts_i, distances.raw, distances.floored,
            distances.reciprocal, distances.regularized, full};
}

SlingshotClusterGeometry slingshot_soft_cluster_geometry(
        const Tensor& x, const Tensor& stored_membership,
        const Tensor& topology_membership, const Tensor& observed,
        SlingshotSingularPolicy singular_policy,
        SlingshotDistanceMethod distance_method,
        bool nvidia_linalg_diagnostic = false) {
    TORCH_CHECK(singular_policy == SlingshotSingularPolicy::Reference,
                "soft membership currently requires singular_policy='reference'");
    Tensor centers;
    Tensor weight_sums;
    std::tie(centers, weight_sums) = slingshot_weighted_centers(
        x, topology_membership);
    const int64_t k = centers.size(0);
    const int64_t d = centers.size(1);
    if (distance_method == SlingshotDistanceMethod::Simple) {
        Tensor raw;
        Tensor floored;
        std::tie(raw, floored) = slingshot_simple_distances(centers);
        return {
            centers,
            weight_sums,
            raw,
            floored,
            torch::full({k, k}, std::numeric_limits<double>::quiet_NaN(),
                        x.options()),
            torch::zeros({k, k}, x.options().dtype(torch::kBool)),
            false,
        };
    }

    bool full = slingshot_soft_table_min_frequency(
        stored_membership, observed) > d;
    if (distance_method == SlingshotDistanceMethod::ScaledFull)
        full = true;
    else if (distance_method == SlingshotDistanceMethod::ScaledDiagonal)
        full = false;
    Tensor covariance = slingshot_soft_covariance_openblas(
        x, topology_membership, centers, weight_sums);
    if (!full)
        covariance = torch::diag_embed(
            torch::diagonal(covariance, 0, -2, -1));

#ifdef TENEX_WITH_CUDA
    if (nvidia_linalg_diagnostic) {
        TORCH_CHECK(x.is_cuda(), "the NVIDIA linear algebra diagnostic requires CUDA");
        Tensor raw, floored, reciprocal, regularized;
        std::tie(raw, floored, reciprocal, regularized) =
            slingshot_covariance_distances_cuda(centers, covariance, Tensor(), full, false);
        return {centers, weight_sums, raw, floored, reciprocal, regularized, full};
    }
#endif

    slingshot_geometry::DistanceResult distances = cluster_distances(
        centers, covariance, Tensor(), full, slingshot_geometry::kDistanceReference,
        slingshot_geometry::kWordingSoft);
    return {
        centers,
        weight_sums,
        distances.raw,
        distances.floored,
        distances.reciprocal,
        torch::zeros({k, k}, x.options().dtype(torch::kBool)),
        full,
    };
}

// ---- Slingshot curve fitting stage (slingshot_curves/slingshot_curves.h) ----
//
// The stage itself (weights, initial curves, iterations, shrinkage, break events) is
// tnx_pt::curves::fit_lineage_curves. The services below supply its numerical building
// blocks from the helpers of this file and the trajectory modules.

constexpr int64_t kShrinkageProfilePoints = 512;

// Shrinkage profile of the curve stage: the 512 survival values and the unit grid
// u_k = (x_k + 3) / 6 of the regular 512-point grid x_k from -3 to 3. The default
// survival values are computed (slingshot_shrinkage_profile.h); a caller can supply its
// own 512 values instead (SlingshotCurveOptions::shrinkage_survival). The unit grid is
// the same for both.
struct ShrinkageProfile {
    std::array<double, kShrinkageProfilePoints> survival;
    std::array<double, kShrinkageProfilePoints> unit_grid;
};

const ShrinkageProfile& shrinkage_profile() {
    static const ShrinkageProfile profile = [] {
        bridge::HostFpuGuard fpu_guard;
        ShrinkageProfile values{};
        std::array<double, kShrinkageProfilePoints> density{};
        shrinkage_profile_detail::density(density.data());
        shrinkage_profile_detail::survival_from_density(density.data(), values.survival.data());
        const Tensor grid = slingshot_reference_linspace(
            -3.0, 3.0, kShrinkageProfilePoints,
            torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64)));
        const double* x = grid.data_ptr<double>();
        for (int64_t k = 0; k < kShrinkageProfilePoints; ++k)
            values.unit_grid[static_cast<size_t>(k)] = (x[k] + 3.0) / 6.0;
        return values;
    }();
    return profile;
}

// Extended-precision row sums of m over the listed columns, in the listed order.
Tensor curve_row_sums(const Tensor& m, const std::vector<int64_t>& columns) {
    TORCH_CHECK(m.dim() == 2 && m.scalar_type() == torch::kFloat64,
                "Slingshot curve row sums need a float64 matrix");
    for (const int64_t column : columns)
        TORCH_CHECK(column >= 0 && column < m.size(1),
                    "Slingshot curve row sums: column ", column, " is outside [0, ",
                    m.size(1), ")");
    const int64_t rows = m.size(0);
    const int64_t count = static_cast<int64_t>(columns.size());
    Tensor index = int64_vector_tensor(columns, m.device());
    // The listed columns, in the listed order, as a contiguous rows x count matrix.
    Tensor selected = m.index_select(1, index).contiguous();
    Tensor out = torch::empty({rows}, m.options());
    if (rows == 0) return out;
    if (!m.is_cuda()) {
        tnx_traj::curve::row_sums_host(selected.data_ptr<double>(), rows, count,
                                       out.data_ptr<double>());
        return out;
    }
#if defined(TENEX_WITH_CUDA)
    const c10::cuda::CUDAGuard device_guard(m.device());
    const tnx_traj::Status status = tnx_traj::curve::row_sums_cuda(
        count > 0 ? selected.data_ptr<double>() : nullptr, rows, count,
        out.data_ptr<double>(), bridge::current_stream(m), bridge::device_allocator());
    bridge::check(status, tnx_traj::Diagnostics{}, "Slingshot curve row sums");
    return out;
#else
    TORCH_CHECK(false, "Slingshot CUDA support is not compiled");
#endif
}

// Extended-precision cumulative sum of a vector, in index order.
Tensor curve_cumulative_sum(const Tensor& v) {
    TORCH_CHECK(v.dim() == 1 && v.scalar_type() == torch::kFloat64,
                "Slingshot curve cumulative sums need a float64 vector");
    Tensor values = v.contiguous();
    Tensor out = torch::empty_like(values);
    const int64_t n = values.numel();
    if (n == 0) return out;
    if (!values.is_cuda()) {
        tnx_traj::curve::cumulative_sum_host(values.data_ptr<double>(), n,
                                             out.data_ptr<double>());
        return out;
    }
#if defined(TENEX_WITH_CUDA)
    const c10::cuda::CUDAGuard device_guard(values.device());
    const tnx_traj::Status status = tnx_traj::curve::cumulative_sum_cuda(
        values.data_ptr<double>(), n, out.data_ptr<double>(), bridge::current_stream(values),
        bridge::device_allocator());
    bridge::check(status, tnx_traj::Diagnostics{}, "Slingshot curve cumulative sum");
    return out;
#else
    TORCH_CHECK(false, "Slingshot CUDA support is not compiled");
#endif
}

// Extended-precision sum of v over the entries where mask is true, in index order (a 0-dim
// float64 tensor on the device of v).
Tensor curve_masked_sum(const Tensor& v, const Tensor& mask) {
    TORCH_CHECK(v.dim() == 1 && mask.dim() == 1 && v.numel() == mask.numel() &&
                    v.scalar_type() == torch::kFloat64 && v.device() == mask.device(),
                "Slingshot curve sums need a float64 vector and a mask of equal length");
    Tensor keep = mask.scalar_type() == torch::kBool ? mask : (mask != 0);
    // The selected entries in index order (masked_select keeps the order).
    Tensor selected = v.masked_select(keep).contiguous();
    const int64_t n = selected.numel();
    if (!selected.is_cuda()) {
        const double sum = tnx_traj::curve::extended_sum(
            n > 0 ? selected.data_ptr<double>() : nullptr, n, 1, false);
        return torch::full({}, sum, selected.options());
    }
#if defined(TENEX_WITH_CUDA)
    const c10::cuda::CUDAGuard device_guard(selected.device());
    Tensor out = torch::empty({1}, selected.options());
    const tnx_traj::Status status = tnx_traj::curve::extended_sum_cuda(
        n > 0 ? selected.data_ptr<double>() : nullptr, n, false, out.data_ptr<double>(),
        bridge::current_stream(selected), bridge::device_allocator());
    bridge::check(status, tnx_traj::Diagnostics{}, "Slingshot curve sum");
    return out.reshape({});
#else
    TORCH_CHECK(false, "Slingshot CUDA support is not compiled");
#endif
}

// Extended-precision sum of the entries of the n x L matrix m in lineage-major order (column after
// column, rows in increasing order): of the binary64 quotients m[i, l] / divisor[i] (at::div) when
// divisor is defined, over the entries with select[i, l] > 0 when select is defined. The binary80
// accumulation of curve_masked_sum (discipline M, one rounding at the end) runs on the host over
// parts of columns, so no lineage-major copy of m is formed; a part of b rows takes about 25 b bytes
// of the device (the quotients, the selection flags, the positions and the selected terms;
// Services::lineage_major_sum), in new segments or in the free parts of the segments that hold tensors
// (memory::placed_items).
Tensor curve_lineage_major_sum(const Tensor& m, const Tensor& divisor, const Tensor& select,
                               int64_t part_rows = -1) {
    TORCH_CHECK(m.dim() == 2 && m.scalar_type() == torch::kFloat64 &&
                    (!divisor.defined() || (divisor.dim() == 1 && divisor.numel() == m.size(0))) &&
                    (!select.defined() || select.sizes() == m.sizes()),
                "Slingshot curve sums need a float64 matrix, row divisors and a selection of its shape");
    const int64_t rows = m.size(0), lineages = m.size(1);
    int64_t part = rows;
#if defined(TENEX_WITH_CUDA)
    if (m.is_cuda())   // the terms of a part, their quotients, the selection and the selected terms
        part = memory::placed_items(
            rows, [](int64_t items) { return std::vector<int64_t>{8 * items, items, 8 * items, 8 * items}; },
            memory::device_room(m.device().index()), m.device().index(), 25);
#endif
    if (part_rows > 0) part = std::min<int64_t>(rows, part_rows);   // (the diagnostic binding)
    // (the report of the plans of a call on a device, slingshot_plan_report.h)
    if (m.is_cuda()) slingshot_plan::record(slingshot_plan::report().lineage_major_sum, rows, part);
    tnx_traj::curve::Ext80 total = tnx_traj::curve::ext80_zero();
    for (int64_t l = 0; l < lineages; ++l) {
        for (int64_t r0 = 0; r0 < rows; r0 += part) {
            const int64_t b = std::min<int64_t>(part, rows - r0);
            Tensor values = m.select(1, l).narrow(0, r0, b);
            if (divisor.defined()) values = at::div(values, divisor.narrow(0, r0, b));
            if (select.defined()) values = values.masked_select(select.select(1, l).narrow(0, r0, b) > 0);
            const Tensor host = values.to(torch::kCPU).contiguous();
            const double* terms = host.data_ptr<double>();
            for (int64_t k = 0; k < host.numel(); ++k) total = tnx_traj::curve::ext80_add_m(total, terms[k]);
        }
    }
    const double sum = tnx_traj::curve::detail::to_double_sum_rule(total);
    return torch::full({}, sum, torch::TensorOptions().dtype(torch::kFloat64)).to(m.device());
}

#if defined(TENEX_WITH_CUDA)
// The quantiles of the weight update of the curve stage in parts (Services::ranked_quantiles): for
// the distances D and weights W (n x L), the row totals t of W and the total s of the shares, the
// quantile of entry (i, l) is the extended-precision cumulative sum of the shares W / t in the stable
// order of the lineage-major distances (ties in lineage-major index order), divided by s.
//
// The stable order is formed in buckets of the 64-bit keys by which the radix sort of the device
// orders the distances (slingshot_ordered_key_histogram_cuda: the sign bit flipped for a positive
// value, every bit flipped for a negative one, -0 as +0). Byte histograms of the keys split them into
// ranges of at most `capacity` entries (a range of one key value may hold more); the ranges are taken
// in increasing key order, the entries of each are gathered in lineage-major index order and sorted
// stably by their distance, so their concatenation is the stable order of all entries. A range of one
// key value is already in that order and is taken in pieces of `capacity` entries. The cumulative
// sum carries its binary80 state from piece to piece, so every share is added in the order and with
// the arithmetic of curve_cumulative_sum, and the quotients by s are those of at::div. The entries of
// a range are gathered from tiles of consecutive lineage-major indices (slingshot_ordered_key_tiles):
// one launch counts the entries of the range in each tile and one launch for each piece writes those
// of its ranks, so a piece reads the matrix once whatever the room of the device.
Tensor curve_ranked_quantiles(const Tensor& distances, const Tensor& weights, const Tensor& totals,
                              const Tensor& total, int64_t piece_entries = -1, const Tensor& out = Tensor()) {
    TORCH_CHECK(distances.is_cuda() && distances.dim() == 2 && distances.scalar_type() == torch::kFloat64 &&
                    weights.sizes() == distances.sizes() && totals.numel() == distances.size(0),
                "Slingshot weight quantiles need CUDA float64 distances and weights of one shape");
    const c10::cuda::CUDAGuard device_guard(distances.device());
    const Tensor values = distances.contiguous();
    const Tensor flat_weights = weights.contiguous().view(-1);
    const int64_t rows = values.size(0), lineages = values.size(1);
    const int64_t entries = rows * lineages;
    // (the quantiles in `out` when it is given: an n x L float64 matrix of the device, written in place)
    TORCH_CHECK(!out.defined() || (out.sizes() == values.sizes() && out.scalar_type() == torch::kFloat64 &&
                                   out.device() == values.device() && out.is_contiguous()),
                "Slingshot weight quantiles: the output must be a contiguous float64 matrix of the shape of the "
                "distances on their device");
    Tensor quantiles = out.defined() ? out : torch::empty({rows, lineages}, values.options());
    Tensor flat_quantiles = quantiles.view(-1);
    const int64_t room = memory::device_room(values.device().index());
    // A piece of the order holds, beside the counts of the tiles and their running sums, fifteen blocks of 8 bytes an
    // entry (positions, keys, cells and places, the gathered values, the shares, the cumulative sums and the
    // quantiles) and the stable sort of the piece with its temporary storage, in new segments of the allocator or in
    // the free parts of its segments that hold tensors (memory::placed_items).
    const int64_t tiles = slingshot_ordered_key_tiles(entries);
    const auto piece_blocks = [&](int64_t piece) {
        std::vector<int64_t> blocks(2, 8 * tiles);
        blocks.insert(blocks.end(), 15, 8 * piece);
        for (int64_t size : slingshot_stable_order_blocks(piece)) blocks.push_back(size);
        return blocks;
    };
    // (not even one entry in new segments: the entries that the bytes of the room hold, about 176 bytes an entry)
    const int64_t fit = piece_entries > 0 ? piece_entries
                                          : memory::placed_items(std::max<int64_t>(1, entries), piece_blocks, room,
                                                                 values.device().index(), 176);
    // (piece_entries > 0: the pieces of the diagnostic binding slingshot_weight_quantiles_native.)
    const int64_t capacity = piece_entries > 0 ? piece_entries : fit;
    // Ranges of the keys of at most `capacity` entries.
    struct Range {
        uint64_t lo, hi;
        int64_t count;
        bool one_key;
    };
    std::vector<Range> leaves;
    std::function<void(uint64_t, int, int64_t)> refine = [&](uint64_t prefix, int depth, int64_t count) {
        const int shift = 64 - 8 * depth;
        const uint64_t lo = depth == 0 ? 0 : prefix << shift;
        const uint64_t hi = depth == 0 ? ~uint64_t{0} : (lo | ((uint64_t{1} << shift) - 1));
        if (count <= capacity || depth == 8) {
            leaves.push_back(Range{lo, depth == 8 ? lo : hi, count, depth == 8});
            return;
        }
        const Tensor bins = slingshot_ordered_key_histogram_cuda(values, depth, static_cast<int64_t>(prefix));
        const int64_t* counts = bins.data_ptr<int64_t>();
        for (int b = 0; b < 256; ++b)
            if (counts[b] > 0) refine((prefix << 8) | static_cast<uint64_t>(b), depth + 1, counts[b]);
    };
    refine(0, 0, entries);
    std::vector<Range> buckets;
    for (const Range& leaf : leaves) {
        if (leaf.count <= capacity && !buckets.empty() && !buckets.back().one_key &&
            buckets.back().count + leaf.count <= capacity) {
            buckets.back().hi = leaf.hi;
            buckets.back().count += leaf.count;
        } else {
            buckets.push_back(Range{leaf.lo, leaf.hi, leaf.count, leaf.count > capacity});
        }
    }
    // (the pieces of the order, for the report of the plans: slingshot_plan_report.h)
    int64_t pieces = 0;
    for (const Range& bucket : buckets) {
        const int64_t piece = bucket.one_key ? capacity : bucket.count;
        pieces += piece > 0 ? (bucket.count + piece - 1) / piece : 0;
    }
    slingshot_plan::record_pieces(slingshot_plan::report().ranked_quantiles, pieces, capacity);
    tnx_traj::curve::CumsumState state = tnx_traj::curve::cumsum_start();
    Tensor counts = torch::empty({tiles}, values.options().dtype(torch::kInt64));
    Tensor ends = torch::empty_like(counts);
    int64_t done = 0;
    for (const Range& bucket : buckets) {
        slingshot_ordered_key_tile_counts_cuda(values, static_cast<int64_t>(bucket.lo), static_cast<int64_t>(bucket.hi),
                                               counts);
        at::cumsum_out(ends, counts, 0);
        const int64_t found = tiles > 0 ? ends[tiles - 1].item<int64_t>() : 0;
        TORCH_CHECK(found == bucket.count, "Slingshot weight quantiles: a key range holds other entries than counted");
        const int64_t piece = bucket.one_key ? capacity : bucket.count;
        Tensor positions = torch::empty({piece}, values.options().dtype(torch::kInt64));
        // The quantiles of the gathered entries (lineage-major indices e = l n + i, increasing).
        const auto take = [&](int64_t filled, bool sort) {
            const Tensor e = positions.narrow(0, 0, filled);
            const Tensor lineage = at::div(e, rows, "floor");
            Tensor cell = at::sub(e, at::mul(lineage, rows));
            Tensor place = at::add(at::mul(cell, lineages), lineage);   // i L + l
            if (sort) {
                const Tensor order =
                    slingshot_stable_nonnegative_order_cuda(values.view(-1).index_select(0, place));
                cell = cell.index_select(0, order);
                place = place.index_select(0, order);
            }
            const Tensor shares =
                at::div(flat_weights.index_select(0, place), totals.index_select(0, cell));
            Tensor host = shares.to(torch::kCPU).contiguous();
            double* running = host.data_ptr<double>();
            for (int64_t k = 0; k < host.numel(); ++k)
                running[k] = tnx_traj::curve::cumsum_step(state, running[k]);
            flat_quantiles.index_copy_(0, place, at::div(host.to(values.device()), total));
            done += filled;
        };
        for (int64_t first = 0; first < found; first += piece) {
            const int64_t filled = std::min<int64_t>(piece, found - first);
            Tensor written = positions.narrow(0, 0, filled);
            slingshot_ordered_key_tile_select_cuda(values, static_cast<int64_t>(bucket.lo),
                                                   static_cast<int64_t>(bucket.hi), counts, ends, first, written);
            take(filled, !bucket.one_key);
        }
    }
    TORCH_CHECK(done == entries, "Slingshot weight quantiles: the key ranges do not hold every entry");
    return quantiles;
}
#endif

// The services of one call. spline_df and spline_tolerance are the smoothing-spline
// options of the call. With nvidia_linalg_diagnostic the first principal component of a
// one-cluster lineage comes from the cuSOLVER diagnostic path instead of the native
// OpenBLAS/LAPACK reproduction.
curves::Services slingshot_curve_services(const SlingshotCurveOptions& options) {
    curves::Services services;
    services.project = [](const Tensor& rows, const Tensor& polyline, double stretch,
                          const std::string& what) {
        CurveProjection projection = project_onto_curve(rows, polyline, stretch, what);
        return curves::Projection{projection.points, projection.order, projection.lambda,
                                  projection.squared_distance};
    };
    const double spline_df = options.spline_df;
    const double spline_tolerance = options.spline_tolerance;
    services.smooth = [spline_df, spline_tolerance](const Tensor& pseudotime,
                                                    const Tensor& responses,
                                                    const Tensor& weights, const Tensor& order) {
        // The cause of a failed fit goes to the curve stage as a curves::CurveError. unsupported:
        // the reference fits only through its fallback after a failed factorization, which is not
        // reproduced. few_distinct_values: fewer than four distinct pseudotimes after pooling
        // within the tolerance where the pooling is not the cause, that is fewer than four
        // distinct values also without pooling (the curve stage says whether tol made these
        // pseudotimes). Otherwise (at least four distinct values, which a smaller tolerance keeps
        // apart) the error that names the tolerance is raised with that count (reference_error
        // when the fit with that tolerance fails as well), and the other errors are kept.
        tnx_traj::Status status = tnx_traj::Status::ok;
        try {
            return smoothing_spline_df5(pseudotime, responses, weights, spline_df, spline_tolerance,
                                     order, &status);
        } catch (const c10::Error& error) {
            static const std::string few_values = "smoothing spline: fewer than four distinct x";
            const std::string message = error.what_without_backtrace();
            if (status == tnx_traj::Status::unsupported)
                throw curves::CurveError(curves::ErrorKind::unsupported, message);
            if (status == tnx_traj::Status::reference_error &&
                message.compare(0, few_values.size(), few_values) == 0) {
                const Tensor values = std::get<0>(at::unique_consecutive(
                    std::get<0>(at::sort(pseudotime.to(torch::kFloat64)))));
                const int64_t distinct = values.numel();
                if (distinct < 4)
                    throw curves::CurveError(
                        curves::ErrorKind::few_distinct_values,
                        "its curve gives the cells " + std::to_string(distinct) +
                        " distinct pseudotimes, also without pooling within tol");
                // Pooling within tol is the cause. The spline is fitted once more with a quarter
                // of the smallest gap between the distinct pseudotimes as the tolerance, which
                // keeps them apart, so that the error says what a smaller tol gives (no warning
                // of that fit is issued).
                const double gap = (values.slice(0, 1) - values.slice(0, 0, distinct - 1))
                                       .min().item<double>();
                const double trial = gap / 4.0;
                std::string trial_failure = "the tolerance is zero in double precision";
                bool fits = false;
                if (trial > 0.0 && std::isfinite(trial)) {
                    tnx_traj::Status trial_status = tnx_traj::Status::ok;
                    try {
                        smoothing_spline_df5(pseudotime, responses, weights, spline_df, trial, order,
                                          &trial_status, false);
                        fits = true;
                    } catch (const c10::Error& trial_error) {
                        trial_failure = trial_error.what_without_backtrace();
                    }
                }
                std::ostringstream detail;
                detail.precision(6);
                detail << "its cells have " << distinct << " distinct pseudotimes, which pooling "
                       << "within tol=" << spline_tolerance << " leaves at fewer than four "
                       << "values (pseudotimes closer than tol, from coordinates on a small scale "
                       << "or from cells at a few places of the curve)";
                if (fits) {
                    detail << ". With tol=" << trial << " (a quarter of their smallest gap, "
                           << gap << ") this spline has a fit, so these pseudotimes need a "
                           << "smaller tol (the curve iterations then use it as well)";
                    TORCH_CHECK(false, message, ". Slingshot: ", detail.str());
                }
                detail << ", and with tol=" << trial << " (a quarter of their smallest gap, "
                       << gap << "), which keeps them apart, the spline has no fit either ("
                       << trial_failure << ")";
                throw curves::CurveError(curves::ErrorKind::reference_error, detail.str());
            }
            throw;
        }
    };
    services.grid = [](const Tensor& from, const Tensor& to, int64_t count,
                       const Tensor& like) {
#ifdef TENEX_WITH_CUDA
        if (like.is_cuda())
            return slingshot_geometry::reference_linspace_device(
                from.to(like.device(), torch::kFloat64), to.to(like.device(), torch::kFloat64),
                count);
#endif
        return slingshot_reference_linspace(from.item<double>(), to.item<double>(), count, like);
    };
    services.interp_ordered = [](const Tensor& x, const Tensor& y, const Tensor& z) {
        return interpolate_sorted(x, y, z);
    };
    services.interp_tie_means = [](const Tensor& x, const Tensor& y, const Tensor& z) {
        return interpolate_tie_means(x, y, z);
    };
    services.order = [](const Tensor& v) {
#ifdef TENEX_WITH_CUDA
        if (v.is_cuda()) return slingshot_stable_nonnegative_order_cuda(v);
#endif
        return torch::argsort(v, true, 0, false);
    };
    services.mean = [](const std::vector<Tensor>& parts) {
        return slingshot_curve_mean(parts);
    };
    services.row_sums = &curve_row_sums;
    services.cumsum = &curve_cumulative_sum;
    services.masked_sum = &curve_masked_sum;
    const bool linalg_diagnostic = options.nvidia_linalg_diagnostic;
    services.principal_component = [linalg_diagnostic](const Tensor& rows, int64_t) {
#ifdef TENEX_WITH_CUDA
        if (linalg_diagnostic) {
            TORCH_CHECK(rows.is_cuda(), "the NVIDIA linear algebra diagnostic requires CUDA");
            Tensor components = slingshot_pc1_components_cuda(rows.contiguous());
            return curves::PrincipalComponent{
                components.select(0, 0), components.narrow(0, 1, components.numel() - 1)};
        }
#else
        TORCH_CHECK(!linalg_diagnostic, "the NVIDIA linear algebra diagnostic requires CUDA");
#endif
        // Native DGESDD on the CPU; on CUDA the same computation on the device. The
        // component is on the device of the rows.
        SlingshotReferencePc1 pc1 = slingshot_reference_pc1(rows);
        return curves::PrincipalComponent{pc1.standard_deviation, pc1.loading};
    };
    services.survival = options.shrinkage_survival.empty()
                            ? shrinkage_profile().survival.data()
                            : options.shrinkage_survival.data();
    services.unit_grid = shrinkage_profile().unit_grid.data();
#if defined(TENEX_WITH_CUDA)
    // The memory plan of the stage on CUDA (on the CPU every step forms its matrices at once).
    services.device_room = [](const Tensor& like, bool refusal) -> int64_t {
        if (!like.is_cuda()) return -1;
        return refusal ? memory::device_capacity(like.device().index()) : memory::device_room(like.device().index());
    };
    services.lineage_major_sum = [](const Tensor& m, const Tensor& divisor, const Tensor& select) {
        return curve_lineage_major_sum(m, divisor, select);
    };
    services.ranked_quantiles = [](const Tensor& distances, const Tensor& weights, const Tensor& totals,
                                   const Tensor& total, const Tensor& out) {
        return curve_ranked_quantiles(distances, weights, totals, total, -1, out);
    };
    services.projection_workspace = [](int64_t n, int64_t d, int64_t m) -> int64_t {
        int64_t bytes = 0;
        bridge::check(tnx_traj::curve::projection_workspace_bytes(n, d, m, &bytes), tnx_traj::Diagnostics(),
                      "Slingshot curve projection workspace");
        return bytes;
    };
    services.smooth_workspace = [](int64_t n, int64_t d) -> int64_t {
        int64_t bytes = 0;
        bridge::check(tnx_traj::spline::smoothing_spline_workspace_bytes(n, d, &bytes), tnx_traj::Diagnostics(),
                      "Slingshot smoothing spline workspace");
        return bytes;
    };
    services.held_bytes = [](const Tensor& like) -> int64_t {
        return like.is_cuda() ? memory::call_held_bytes(like.device().index()) : 0;
    };
    services.segment_bytes = [](const Tensor& like, const std::vector<int64_t>& sizes) {
        // (an emulated device or plan holds none of the free parts of the segments of this process: every block then
        // takes new segments; memory::plan_free_blocks)
        std::vector<int64_t> small_free, large_free;
        memory::plan_free_blocks(like.device().index(), &small_free, &large_free);
        return memory::new_segment_bytes(sizes, small_free, large_free);
    };
    services.require_blocks = [](const Tensor& like, const std::vector<int64_t>& sizes, const std::string& what) {
        require_slingshot_step(like, sizes, what);
    };
    services.order_blocks = [](int64_t count) { return slingshot_stable_order_blocks(count); };
    services.release_cache = [](const Tensor& like) {
        return like.is_cuda() && memory::release_cache_for(like.device().index(), 1);
    };
    services.require_need = [](const Tensor& like, int64_t need, const std::string& what, const std::string& detail,
                               const std::string& advice) {
        if (!like.is_cuda()) return;
        const c10::DeviceIndex device = like.device().index();
        const memory::CapacityCheck check = memory::check_capacity([need] { return need; }, device);
        if (!check.fits) throw memory::capacity_refusal(what, check, device, detail, advice);
    };
#endif
    return services;
}

// fit_lineage_curves with its errors raised as c10 errors (RuntimeError in Python).
curves::Result run_curve_stage(const curves::Inputs& inputs, const curves::Options& options,
                               const curves::Services& services, curves::Trace* trace) {
    bridge::HostFpuGuard fpu_guard;
    try {
        return curves::fit_lineage_curves(inputs, options, services, trace);
    } catch (const curves::CurveError& error) {
        TORCH_CHECK(false, error.what());
    }
}

void capture_curve_states(const std::vector<curves::CurveState>& states,
                          SlingshotTraceBuffers* trace, bool projected) {
    std::vector<Tensor> polygons, pseudotimes, distances, weights;
    for (const curves::CurveState& state : states) {
        polygons.push_back(state.polygon);
        pseudotimes.push_back(state.pseudotime);
        distances.push_back(state.squared_distance);
        weights.push_back(state.weights);
    }
    (projected ? trace->projected_polygons : trace->state_polygons)
        .push_back(torch::stack(polygons, 0));
    (projected ? trace->projected_lambda : trace->state_lambda)
        .push_back(torch::stack(pseudotimes, 1));
    (projected ? trace->projected_distances : trace->state_distances)
        .push_back(torch::stack(distances, 1));
    (projected ? trace->projected_weights : trace->state_weights)
        .push_back(torch::stack(weights, 1));
}

// The trace of the curve stage in the layout of SlingshotTraceBuffers.
void record_curve_trace(const curves::Trace& source, SlingshotTraceBuffers* trace) {
    capture_curve_states(source.initial, trace, false);
    trace->losses.push_back(source.initial_loss);
    for (const curves::IterationTrace& iteration : source.iterations) {
        trace->smoothed_polygons.push_back(torch::stack(iteration.smoothed, 0));
        capture_curve_states(iteration.projected, trace, true);
        capture_curve_states(iteration.states, trace, false);
        trace->losses.push_back(iteration.loss);
    }
}

// The group list of the curve stage for the Python messages: one row (group, 0, lineage)
// or (group, 1, group of the average) per member, and one row (group, lineage) per
// lineage of each group's set.
std::pair<Tensor, Tensor> curve_group_tensors(const std::vector<curves::Group>& groups,
                                              const torch::Device& device) {
    std::vector<int64_t> members, lineage_sets;
    for (size_t group = 0; group < groups.size(); ++group) {
        for (const curves::GroupMember& member : groups[group].members) {
            members.push_back(static_cast<int64_t>(group));
            members.push_back(member.is_average ? 1 : 0);
            members.push_back(member.index);
        }
        for (const int64_t lineage : groups[group].lineage_set) {
            lineage_sets.push_back(static_cast<int64_t>(group));
            lineage_sets.push_back(lineage);
        }
    }
    return {int64_vector_tensor(members, device).reshape({-1, 3}),
            int64_vector_tensor(lineage_sets, device).reshape({-1, 2})};
}

std::vector<double> dijkstra_centers(
    int64_t n, const std::vector<std::pair<int64_t, int64_t>>& edges,
    const std::vector<double>& lengths,
    int64_t root_edge, double root_fraction) {
    std::vector<std::vector<std::pair<int64_t, double>>> graph(n);
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto [u, v] = edges[i];
        graph[u].push_back({v, lengths[i]});
        graph[v].push_back({u, lengths[i]});
    }
    std::vector<double> dist(n, std::numeric_limits<double>::infinity());
    using Item = std::pair<double, int64_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
    const auto [ru, rv] = edges[root_edge];
    dist[ru] = root_fraction * lengths[root_edge];
    dist[rv] = (1.0 - root_fraction) * lengths[root_edge];
    q.push({dist[ru], ru});
    q.push({dist[rv], rv});
    while (!q.empty()) {
        const auto [du, u] = q.top();
        q.pop();
        if (du != dist[u]) continue;
        for (const auto& [v, w] : graph[u]) {
            if (du + w < dist[v]) {
                dist[v] = du + w;
                q.push({dist[v], v});
            }
        }
    }
    return dist;
}

// Pseudotime of the cells from their closest principal-graph edges: the tree geodesic from
// the projection of the root cell, continued along each edge by the fraction of the cell
// (also the direct distance on the edge of the root), shifted to zero at the root.
Tensor principal_graph_pseudotime(const Tensor& best_edge, const Tensor& best_fraction,
                                  const Tensor& edge_tensor,
                                  const std::vector<std::pair<int64_t, int64_t>>& edges,
                                  std::vector<double> edge_lengths, int64_t n_nodes, int64_t root,
                                  const torch::Device& device) {
    const int64_t e_count = static_cast<int64_t>(edges.size());
    bridge::prepare_worker_threads_for(best_edge.numel());
    const int64_t root_edge = best_edge[root].item<int64_t>();
    const double root_fraction = best_fraction[root].item<double>();
    std::vector<double> center_root = dijkstra_centers(n_nodes, edges,
                                                       edge_lengths, root_edge,
                                                       root_fraction);
    Tensor center_root_t = torch::from_blob(center_root.data(), {n_nodes}, torch::kFloat64)
                               .clone().to(device);
    Tensor edge_length_t = torch::from_blob(edge_lengths.data(), {e_count}, torch::kFloat64)
                               .clone().to(device);
    Tensor edge_u = edge_tensor.index({Slice(), 0}).index_select(0, best_edge);
    Tensor edge_v = edge_tensor.index({Slice(), 1}).index_select(0, best_edge);
    Tensor cell_len = edge_length_t.index_select(0, best_edge);
    Tensor pseudotime = torch::minimum(
        center_root_t.index_select(0, edge_u) + best_fraction * cell_len,
        center_root_t.index_select(0, edge_v) + (1.0 - best_fraction) * cell_len);
    Tensor same_root_edge = best_edge == root_edge;
    Tensor direct = torch::abs(best_fraction - root_fraction) * cell_len;
    pseudotime = torch::where(same_root_edge, torch::minimum(pseudotime, direct), pseudotime);
    const double root_value = pseudotime[root].item<double>();
    pseudotime -= root_value;
    return pseudotime.clamp_min(0.0);
}

}  // namespace

std::tuple<Tensor, Tensor> slingshot_curve_accessors_native(
        const Tensor& raw_pseudotime_input,
        const Tensor& weights_input) {
    TORCH_CHECK(raw_pseudotime_input.dim() == 2 &&
                    raw_pseudotime_input.size(0) > 0 &&
                    raw_pseudotime_input.size(1) > 0,
                "raw_pseudotime must be a nonempty two-dimensional tensor");
    TORCH_CHECK(weights_input.dim() == 2 &&
                    weights_input.sizes() == raw_pseudotime_input.sizes(),
                "weights must have the same shape as raw_pseudotime");
    TORCH_CHECK(weights_input.device() == raw_pseudotime_input.device(),
                "weights and raw_pseudotime must use one device");
    Tensor raw_pseudotime =
        raw_pseudotime_input.to(torch::kFloat64).contiguous();
    Tensor weights = weights_input.to(
        raw_pseudotime.device(), torch::kFloat64).contiguous();
#ifdef TENEX_WITH_CUDA
    if (raw_pseudotime.is_cuda()) {
        return slingshot_curve_accessors_cuda(
            raw_pseudotime, weights);
    }
#else
    TORCH_CHECK(!raw_pseudotime.is_cuda(),
                "Slingshot CUDA support is not compiled");
#endif

    require_nearest_rounding();
    const int64_t cells = raw_pseudotime.size(0);
    const int64_t lineages = raw_pseudotime.size(1);
    const double* pseudotime_values = raw_pseudotime.data_ptr<double>();
    const double* weight_values = weights.data_ptr<double>();
    Tensor probabilities = torch::empty_like(raw_pseudotime);
    Tensor averaged = torch::empty({cells}, raw_pseudotime.options());
    double* probability_values = probabilities.data_ptr<double>();
    double* averaged_values = averaged.data_ptr<double>();
    tnx_pt::bridge::parallel_for(0, cells, 256, [&](int64_t begin, int64_t end) {
        const tnx_traj::HostArithmeticScope arithmetic;
        for (int64_t cell = begin; cell < end; ++cell) {
            ReferenceFloat row_total = 0.0L;
            for (int64_t lineage = 0; lineage < lineages; ++lineage) {
                row_total += static_cast<ReferenceFloat>(
                    weight_values[cell * lineages + lineage]);
            }
            const double denominator = static_cast<double>(row_total);
            // Match the reference and the CUDA accessor. ARM 0/0 has the opposite NaN sign.
            if (denominator == 0.0 || std::isnan(denominator)) {
                const double nan = -std::numeric_limits<double>::quiet_NaN();
                for (int64_t lineage = 0; lineage < lineages; ++lineage)
                    probability_values[cell * lineages + lineage] = nan;
                averaged_values[cell] = nan;
                continue;
            }
            ReferenceFloat weighted_total = 0.0L;
            for (int64_t lineage = 0; lineage < lineages; ++lineage) {
                const int64_t index = cell * lineages + lineage;
                const double probability =
                    weight_values[index] / denominator;
                probability_values[index] = probability;
                const double contribution =
                    pseudotime_values[index] * probability;
                weighted_total += static_cast<ReferenceFloat>(contribution);
            }
            averaged_values[cell] = static_cast<double>(weighted_total);
        }
    });
    return {probabilities, averaged};
}

Tensor slingshot_probability_weights_native(
        const Tensor& raw_pseudotime,
        const Tensor& weights) {
    return std::get<0>(slingshot_curve_accessors_native(
        raw_pseudotime, weights));
}

Tensor slingshot_average_pseudotime_native(
        const Tensor& raw_pseudotime,
        const Tensor& weights) {
    return std::get<1>(slingshot_curve_accessors_native(
        raw_pseudotime, weights));
}

// Diagnostic graph-stage entry point: the cluster tree edges (catalog order)
// and the order in which they joined the tree, without curve fitting.
std::tuple<Tensor, Tensor>
slingshot_mst_compat_native(const Tensor& distances_input,
                            const Tensor& end_clusters_input) {
    TORCH_CHECK(distances_input.dim() == 2 &&
                    distances_input.size(0) == distances_input.size(1),
                "distance matrix must be square");
    TORCH_CHECK(end_clusters_input.dim() == 1,
                "end_clusters must be a one-dimensional tensor");
    Tensor host_endpoints =
        end_clusters_input.to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* endpoint_values = host_endpoints.data_ptr<int64_t>();
    std::vector<int64_t> endpoints;
    endpoints.reserve(host_endpoints.numel());
    for (int64_t index = 0; index < host_endpoints.numel(); ++index)
        endpoints.push_back(endpoint_values[index]);

    Tensor effective = endpoints.empty()
        ? distances_input
        : constrain_cluster_endpoints(distances_input, endpoints);
    MstResult result = cluster_mst(effective);
    Tensor acceptance;
    const auto options = torch::TensorOptions()
                             .dtype(torch::kInt64)
                             .device(distances_input.device());
    if (result.acceptance_edge_ids.empty()) {
        acceptance = torch::empty({0}, options);
    } else {
        acceptance = torch::from_blob(
            result.acceptance_edge_ids.data(),
            {static_cast<int64_t>(result.acceptance_edge_ids.size())},
            torch::TensorOptions().dtype(torch::kInt64))
                         .clone()
                         .to(distances_input.device());
    }
    return {edges_tensor(result.edges, distances_input.device()), acceptance};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> slingshot_principal_component_native(
        const Tensor& rows, bool full) {
    SlingshotReferencePc1 pc1 = slingshot_reference_pc1(rows, full);
    const auto real = rows.options().dtype(torch::kFloat64);
    if (!full) {
        pc1.singular_values = torch::empty({0}, real);
        pc1.vt = torch::empty({0, 0}, real);
    }
    return {pc1.standard_deviation, pc1.loading, pc1.singular_values, pc1.vt};
}

std::string slingshot_reference_lapack_provider_native() {
    return std::string("native OpenBLAS 0.3.34 with its lapack-netlib (") +
           tnx_ob033::isa_name(tnx_ob033::current_isa()) + " kernels)";
}

std::tuple<Tensor, Tensor, Tensor>
slingshot_reference_solve_native(const Tensor& matrix_input,
                                 const Tensor& delta_input) {
    TORCH_CHECK(matrix_input.dim() == 2 &&
                    matrix_input.size(0) == matrix_input.size(1),
                "matrix must be square");
    TORCH_CHECK(delta_input.dim() == 1 &&
                    delta_input.numel() == matrix_input.size(0),
                "delta must have one value for each matrix row");
    const int64_t dimensions = matrix_input.size(0);
    TORCH_CHECK(dimensions >= 1, "matrix must be nonempty");
    Tensor matrix =
        matrix_input.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor delta = delta_input.to(torch::kCPU, torch::kFloat64).contiguous();
    const double* matrix_values = matrix.data_ptr<double>();
    const double* delta_values = delta.data_ptr<double>();
    std::vector<double> column_major(dimensions * dimensions, 0.0);
    for (int64_t row = 0; row < dimensions; ++row) {
        for (int64_t column = 0; column < dimensions; ++column) {
            column_major[column * dimensions + row] =
                matrix_values[row * dimensions + column];
        }
    }
    std::vector<double> delta_vector(
        delta_values, delta_values + dimensions);
    SlingshotReferenceSolve result =
        slingshot_reference_solve(column_major, delta_vector);
    std::vector<double> inverse_row_major(dimensions * dimensions, 0.0);
    for (int64_t row = 0; row < dimensions; ++row) {
        for (int64_t column = 0; column < dimensions; ++column) {
            inverse_row_major[row * dimensions + column] =
                result.inverse[column * dimensions + row];
        }
    }
    const auto cpu_double =
        torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    Tensor inverse = torch::from_blob(
        inverse_row_major.data(), {dimensions, dimensions}, cpu_double)
                         .clone().to(matrix_input.device());
    Tensor distance = torch::tensor(
        result.distance, cpu_double).to(matrix_input.device());
    Tensor reciprocal = torch::tensor(
        result.reciprocal_condition_number, cpu_double)
                            .to(matrix_input.device());
    return {distance, reciprocal, inverse};
}

std::vector<Tensor>
slingshot_cluster_geometry_native(const Tensor& x_input,
                                  const Tensor& labels_input,
                                  int64_t n_clusters,
                                  int64_t singular_policy_code) {
    TORCH_CHECK(x_input.dim() == 2 && x_input.size(1) >= 1,
                "x must be a two-dimensional nonempty representation");
    TORCH_CHECK(labels_input.dim() == 1 &&
                    labels_input.numel() == x_input.size(0),
                "one cluster label is required per cell");
    TORCH_CHECK(n_clusters >= 2 && n_clusters <= x_input.size(0),
                "cluster geometry requires at least two represented clusters");
    TORCH_CHECK(
        singular_policy_code ==
                static_cast<int64_t>(SlingshotSingularPolicy::Reference) ||
            singular_policy_code ==
                static_cast<int64_t>(SlingshotSingularPolicy::Regularized),
        "singular_policy code must be 0 (reference) or 1 (regularized)");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor labels = labels_input.to(x.device(), torch::kInt64).contiguous();
    TORCH_CHECK(labels.min().item<int64_t>() >= -1 &&
                    labels.max().item<int64_t>() < n_clusters,
                "cluster codes must be -1 or a contiguous non-negative code");
    Tensor observed = labels >= 0;
    Tensor represented = torch::bincount(
        labels.index({observed}), {}, n_clusters);
    TORCH_CHECK((represented > 0).all().item<bool>(),
                "every cluster code must be represented");
    SlingshotClusterGeometry geometry = cluster_geometry(
        x, labels, n_clusters,
        static_cast<SlingshotSingularPolicy>(singular_policy_code),
        SlingshotDistanceMethod::Slingshot);
    return {
        geometry.centers,
        geometry.counts,
        geometry.raw_distances,
        geometry.floored_distances,
        geometry.reciprocal_condition_numbers,
        geometry.regularized_pairs,
        torch::tensor(
            geometry.full_covariance ? 1 : 0,
            torch::TensorOptions().dtype(torch::kInt64).device(x.device())),
    };
}

std::vector<Tensor>
slingshot_cluster_distances_native(const Tensor& centers_input,
                                   const Tensor& covariance_input,
                                   const Tensor& counts_input, bool full,
                                   int64_t kind) {
    TORCH_CHECK(centers_input.dim() == 2 && centers_input.size(0) >= 2 &&
                    centers_input.size(1) >= 1,
                "centers must have shape (clusters, dimensions) with at least two clusters");
    TORCH_CHECK(kind >= slingshot_geometry::kDistanceReference &&
                    kind <= slingshot_geometry::kDistanceSimpleUnchecked,
                "kind must be 0 (reference), 1 (regularized), 2 (simple) or 3 "
                "(simple, unchecked)");
    const int64_t k = centers_input.size(0);
    const int64_t d = centers_input.size(1);
    const auto distance_kind = static_cast<slingshot_geometry::DistanceKind>(kind);
    Tensor centers = centers_input.to(torch::kFloat64).contiguous();
    Tensor covariance;
    if (!slingshot_geometry::simple_kind(distance_kind)) {
        TORCH_CHECK(covariance_input.dim() == 3 && covariance_input.size(0) == k &&
                        covariance_input.size(1) == d && covariance_input.size(2) == d,
                    "covariance must have shape (clusters, dimensions, dimensions)");
        covariance = covariance_input.to(centers.device(), torch::kFloat64).contiguous();
    }
    Tensor counts;
    if (distance_kind == slingshot_geometry::kDistanceRegularized) {
        TORCH_CHECK(counts_input.dim() == 1 && counts_input.numel() == k,
                    "counts must have one value for each cluster");
        counts = counts_input.to(centers.device(), torch::kInt64).contiguous();
    }
    slingshot_geometry::DistanceResult distances = cluster_distances(
        centers, covariance, counts, full, distance_kind,
        slingshot_geometry::kWordingHard);
    return {distances.raw, distances.floored, distances.reciprocal, distances.regularized};
}

std::vector<Tensor> slingshot_soft_geometry_diagnostic_native(
        const Tensor& x_input, const Tensor& membership_input) {
    TORCH_CHECK(x_input.dim() == 2 && x_input.size(0) >= 2 &&
                    x_input.size(1) >= 1,
                "x must be a nonempty two-dimensional representation");
    TORCH_CHECK(membership_input.dim() == 2 &&
                    membership_input.size(0) == x_input.size(0) &&
                    membership_input.size(1) >= 1,
                "membership must have shape (cells, clusters)");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor membership = membership_input.to(
        x.device(), torch::kFloat64).contiguous();
    SlingshotSoftMembership prepared = prepare_slingshot_soft_membership(
        membership, x, membership.size(1));
    Tensor centers;
    Tensor sums;
    std::tie(centers, sums) =
        slingshot_weighted_centers(x, prepared.topology);
    Tensor covariance = slingshot_soft_covariance_openblas(
        x, prepared.topology, centers, sums);
    const int64_t minimum = slingshot_soft_table_min_frequency(
        prepared.stored, prepared.observed);
    Tensor minimum_tensor = torch::tensor(
        minimum,
        torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    return {prepared.stored, prepared.topology, prepared.observed,
            centers, sums, covariance, minimum_tensor};
}

Tensor slingshot_openblas_dsyrk_diagnostic_native(
        const Tensor& x_input) {
    TORCH_CHECK(x_input.dim() == 2 && x_input.size(0) > 0 &&
                    x_input.size(1) > 0 && x_input.size(1) <= 64,
                "DSYRK diagnostic input must have 1 to 64 columns");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    TORCH_CHECK(torch::isfinite(x).all().item<bool>(),
                "DSYRK diagnostic input must be finite");
#ifdef TENEX_WITH_CUDA
    if (x.is_cuda()) return slingshot_openblas_dsyrk_cuda(x);
#else
    TORCH_CHECK(!x.is_cuda(), "Slingshot CUDA support is not compiled");
#endif
    Tensor membership = torch::ones({x.size(0), 1}, x.options());
    Tensor centers = torch::zeros({1, x.size(1)}, x.options());
    Tensor sums = torch::full({1}, 2.0, x.options());
    return slingshot_soft_covariance_openblas_host(
               x, membership, centers, sums)
        .index({0});
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
slingshot_project_native(const Tensor& x_input, const Tensor& curve_input,
                         double stretch) {
    TORCH_CHECK(x_input.dim() == 2 && curve_input.dim() == 2,
                "x and curve must be two-dimensional");
    TORCH_CHECK(x_input.size(0) > 0 && x_input.size(1) > 0,
                "x must have at least one row and one column");
    TORCH_CHECK(curve_input.size(0) >= 2 && curve_input.size(1) > 0,
                "a curve requires at least two points and one column");
    TORCH_CHECK(x_input.size(1) == curve_input.size(1),
                "x and curve must have the same number of columns");
    TORCH_CHECK(std::isfinite(stretch) && stretch >= 0.0,
                "stretch must be finite and non-negative");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor curve = curve_input.to(x.device(), torch::kFloat64).contiguous();
    TORCH_CHECK(torch::isfinite(x).all().item<bool>(),
                "x must contain only finite values");
    TORCH_CHECK(torch::isfinite(curve).all().item<bool>(),
                "curve must contain only finite values");
    CurveProjection result = project_onto_curve(x, curve, stretch, "the given curve");
    return {result.points, result.order, result.lambda,
            result.squared_distance};
}

std::tuple<Tensor, Tensor>
slingshot_project_diagnostics_native(
        const Tensor& x_input, const Tensor& curve_input, double stretch) {
    TORCH_CHECK(x_input.dim() == 2 && curve_input.dim() == 2,
                "x and curve must be two-dimensional");
    TORCH_CHECK(x_input.size(1) == curve_input.size(1),
                "x and curve must have the same number of columns");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor curve = curve_input.to(x.device(), torch::kFloat64).contiguous().clone();
    const int64_t n = x.size(0), m = curve.size(0);
    TORCH_CHECK(m >= 2, "a curve requires at least two points");
    if (stretch > 0.0) {
        Tensor first = curve[0].clone();
        Tensor second_endpoint = curve[1].clone();
        Tensor last = curve[m - 1].clone();
        Tensor penultimate = curve[m - 2].clone();
        curve.index_put_(
            {0}, first + stretch * (first - second_endpoint));
        curve.index_put_(
            {m - 1}, last + stretch * (last - penultimate));
    }
    Tensor best = torch::full(
        {n}, std::numeric_limits<double>::infinity(), x.options());
    Tensor second = best.clone();
    Tensor segment = torch::full(
        {n}, -1, x.options().dtype(torch::kInt64));
    for (int64_t s = 0; s < m - 1; ++s) {
        Tensor a = curve[s];
        Tensor ab = curve[s + 1] - a;
        const double len2 = (ab * ab).sum().item<double>();
        if (!(len2 > 0.0)) continue;
        Tensor t = ((x - a) * ab).sum(1).div(len2).clamp(0.0, 1.0);
        Tensor p = a.unsqueeze(0) + t.unsqueeze(1) * ab.unsqueeze(0);
        Tensor d2 = ((x - p) * (x - p)).sum(1);
        Tensor take = d2 < best;
        second = torch::where(take, best, torch::where(d2 < second, d2, second));
        best = torch::where(take, d2, best);
        segment = torch::where(take, torch::full_like(segment, s), segment);
    }
    return {segment, second - best};
}

Tensor slingshot_interpolate_tie_means_native(
        const Tensor& x_input, const Tensor& y_input,
        const Tensor& xout_input) {
    TORCH_CHECK(x_input.dim() == 1 && y_input.dim() == 2 &&
                    xout_input.dim() == 1 && x_input.numel() > 0 &&
                    y_input.size(0) == x_input.numel() &&
                    y_input.size(1) > 0 && xout_input.numel() > 0,
                "invalid Slingshot tie-mean interpolation arrays");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor y = y_input.to(x.device(), torch::kFloat64).contiguous();
    Tensor xout = xout_input.to(x.device(), torch::kFloat64).contiguous();
    TORCH_CHECK(torch::isfinite(x).all().item<bool>() &&
                    torch::isfinite(y).all().item<bool>() &&
                    torch::isfinite(xout).all().item<bool>(),
                "Slingshot tie-mean interpolation requires finite inputs");
    return interpolate_tie_means(x, y, xout);
}

Tensor slingshot_bspline_basis_native(
        const Tensor& x_input, const Tensor& knots_input, int64_t degree) {
    TORCH_CHECK(x_input.dim() == 1 && knots_input.dim() == 1,
                "x and knots must be one-dimensional");
    TORCH_CHECK(degree >= 0 && degree <= 3,
                "the diagnostic basis supports degrees zero through three");
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    Tensor knots = knots_input.to(x.device(), torch::kFloat64).contiguous();
    TORCH_CHECK(knots.numel() > degree + 1,
                "the knot vector is too short for the requested degree");
    return bspline_basis(x, knots, static_cast<int>(degree));
}

Tensor slingshot_ext80_arithmetic_native(
        const Tensor& left_input, const Tensor& right_input) {
    TORCH_CHECK(left_input.dim() == 1 && right_input.dim() == 1 &&
                    left_input.numel() == right_input.numel() &&
                    left_input.numel() > 0,
                "binary80 diagnostic inputs must be equal nonempty vectors");
    Tensor left = left_input.to(torch::kFloat64).contiguous();
    Tensor right = right_input.to(
        left.device(), torch::kFloat64).contiguous();
    TORCH_CHECK(torch::isfinite(left).all().item<bool>() &&
                    torch::isfinite(right).all().item<bool>(),
                "binary80 diagnostic inputs must be finite");
    TORCH_CHECK((right != 0.0).all().item<bool>(),
                "binary80 diagnostic divisors must be nonzero");
#ifdef TENEX_WITH_CUDA
    if (left.is_cuda()) return slingshot_ext80_arithmetic_cuda(left, right);
#endif
    require_nearest_rounding();
    Tensor output = torch::empty({left.numel(), 4}, left.options());
    const double* left_values = left.data_ptr<double>();
    const double* right_values = right.data_ptr<double>();
    double* result = output.data_ptr<double>();
    tnx_pt::bridge::parallel_for(0, left.numel(), 256, [&](int64_t begin, int64_t end) {
        const tnx_traj::HostArithmeticScope arithmetic;
        for (int64_t index = begin; index < end; ++index) {
            const ReferenceFloat a = static_cast<ReferenceFloat>(left_values[index]);
            const ReferenceFloat b = static_cast<ReferenceFloat>(right_values[index]);
            result[index * 4] = static_cast<double>(a + b);
            result[index * 4 + 1] = static_cast<double>(a - b);
            result[index * 4 + 2] = static_cast<double>(a * b);
            result[index * 4 + 3] = static_cast<double>(a / b);
        }
    });
    return output;
}

Tensor slingshot_ext80_prefix_native(const Tensor& values_input) {
    TORCH_CHECK(values_input.dim() == 1 && values_input.numel() > 0,
                "binary80 prefix input must be a nonempty vector");
    Tensor values = values_input.to(torch::kFloat64).contiguous();
    TORCH_CHECK(torch::isfinite(values).all().item<bool>(),
                "binary80 prefix input must be finite");
#ifdef TENEX_WITH_CUDA
    if (values.is_cuda()) return slingshot_ext80_prefix_cuda(values);
#endif
    require_nearest_rounding();
    Tensor output = torch::empty_like(values);
    const double* input = values.data_ptr<double>();
    double* result = output.data_ptr<double>();
    ReferenceFloat sum = 0.0L;
    for (int64_t index = 0; index < values.numel(); ++index) {
        sum += static_cast<ReferenceFloat>(input[index]);
        result[index] = static_cast<double>(sum);
    }
    return output;
}

// Diagnostic binding: the quantiles of the weight update of the curve stage for the distances and
// weights (n x L float64, positive row totals): formed at once with the steps of update_weights
// (pieces < 0; any device), or on CUDA in pieces of at most `pieces` entries of the rank order
// (curve_ranked_quantiles, the steps that update_weights takes when the device memory is short).
Tensor slingshot_weight_quantiles_native(const Tensor& distances_input, const Tensor& weights_input,
                                         int64_t pieces) {
    TORCH_CHECK(distances_input.dim() == 2 && weights_input.sizes() == distances_input.sizes(),
                "distances and weights must be matrices of one shape");
    const Tensor distances = distances_input.to(torch::kFloat64).contiguous();
    const Tensor weights = weights_input.to(distances.device(), torch::kFloat64).contiguous();
    const int64_t rows = distances.size(0), lineages = distances.size(1);
    std::vector<int64_t> all_columns(static_cast<size_t>(lineages));
    std::iota(all_columns.begin(), all_columns.end(), int64_t{0});
    const Tensor totals = curve_row_sums(weights, all_columns);
    TORCH_CHECK(!(totals == 0).any().item<bool>(), "every row of the weights needs a positive total");
    if (pieces > 0) {
#if defined(TENEX_WITH_CUDA)
        TORCH_CHECK(distances.is_cuda(), "the quantiles in pieces run on CUDA");
        const Tensor total = curve_lineage_major_sum(weights, totals, Tensor());
        return curve_ranked_quantiles(distances, weights, totals, total, pieces);
#else
        TORCH_CHECK(false, "the quantiles in pieces run on CUDA");
#endif
    }
    const auto lineage_major = [](const Tensor& m) { return m.t().contiguous().view(-1); };
    const Tensor shares_flat = lineage_major(at::div(weights, totals.unsqueeze(1)));
    const Tensor keys = lineage_major(distances);
    Tensor rank;
#if defined(TENEX_WITH_CUDA)
    if (keys.is_cuda()) rank = slingshot_stable_nonnegative_order_cuda(keys);
    else
#endif
        rank = torch::argsort(keys, true, 0, false);
    const Tensor running = curve_cumulative_sum(shares_flat.index_select(0, rank));
    const Tensor total = curve_masked_sum(shares_flat, torch::ones({shares_flat.numel()},
                                                                   shares_flat.options().dtype(torch::kBool)));
    const Tensor ranked = at::div(running, total);
    return at::empty_like(ranked).scatter_(0, rank, ranked).view({lineages, rows}).t().contiguous();
}

// Diagnostic binding: the loss of the curve stage, the extended-precision sum of the distances over
// the weights > 0 in lineage-major order, formed at once from the lineage-major copies (part_rows <= 0)
// or over parts of part_rows rows of each column (the steps that the loss takes when the device memory
// is short).
Tensor slingshot_curve_loss_native(const Tensor& distances_input, const Tensor& weights_input,
                                   int64_t part_rows) {
    TORCH_CHECK(distances_input.dim() == 2 && weights_input.sizes() == distances_input.sizes(),
                "distances and weights must be matrices of one shape");
    const Tensor distances = distances_input.to(torch::kFloat64).contiguous();
    const Tensor weights = weights_input.to(distances.device(), torch::kFloat64).contiguous();
    if (part_rows > 0) return curve_lineage_major_sum(distances, Tensor(), weights, part_rows);
    const auto lineage_major = [](const Tensor& m) { return m.t().contiguous().view(-1); };
    return curve_masked_sum(lineage_major(distances), lineage_major(weights > 0));
}

Tensor slingshot_smoothing_spline_native(
    const Tensor& lambda_input, const Tensor& y_input,
    const Tensor& weights_input) {
    TORCH_CHECK(lambda_input.dim() == 1 && y_input.dim() == 2 &&
                weights_input.dim() == 1, "invalid spline inputs");
    Tensor lambda = lambda_input.to(torch::kFloat64).contiguous();
    Tensor y = y_input.to(lambda.device(), torch::kFloat64).contiguous();
    Tensor weights = weights_input.to(lambda.device(), torch::kFloat64).contiguous();
    TORCH_CHECK(lambda.numel() == y.size(0) && lambda.numel() == weights.numel(),
                "spline inputs must have matching rows");
    return smoothing_spline_df5(lambda, y, weights);
}

Tensor slingshot_smoothing_spline_banded_native(
    const Tensor& lambda_input, const Tensor& y_input,
    const Tensor& weights_input) {
    TORCH_CHECK(lambda_input.dim() == 1 && y_input.dim() == 2 &&
                weights_input.dim() == 1, "invalid spline inputs");
    Tensor lambda = lambda_input.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor y = y_input.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor weights = weights_input.to(
        torch::kCPU, torch::kFloat64).contiguous();
    TORCH_CHECK(lambda.numel() == y.size(0) &&
                lambda.numel() == weights.numel(),
                "spline inputs must have matching rows");
    return smoothing_spline_df5(lambda, y, weights);
}

Tensor slingshot_smoothing_spline_options_native(
    const Tensor& lambda_input, const Tensor& y_input,
    const Tensor& weights_input, double target_df,
    double pooling_tolerance) {
    TORCH_CHECK(lambda_input.dim() == 1 && y_input.dim() == 2 &&
                weights_input.dim() == 1, "invalid spline inputs");
    Tensor lambda = lambda_input.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor y = y_input.to(torch::kCPU, torch::kFloat64).contiguous();
    Tensor weights = weights_input.to(
        torch::kCPU, torch::kFloat64).contiguous();
    TORCH_CHECK(lambda.numel() == y.size(0) &&
                lambda.numel() == weights.numel(),
                "spline inputs must have matching rows");
    return smoothing_spline_df5(
        lambda, y, weights, target_df, pooling_tolerance);
}

std::tuple<Tensor, Tensor, Tensor>
static symmetric_eigen_cpu_once(const Tensor& indptr_input, const Tensor& indices_input,
                                const Tensor& data_input, int64_t n_components,
                                int64_t seed, int64_t subspace_dim) {
    TORCH_CHECK(!data_input.is_cuda(), "symmetric_eigen_cpu requires CPU data");
    Tensor indptr = indptr_input.to(torch::kCPU, torch::kInt64).contiguous();
    Tensor indices = indices_input.to(torch::kCPU, torch::kInt64).contiguous();
    Tensor data = data_input.to(torch::kCPU).contiguous();
    const int64_t n = indptr.numel() - 1;
    TORCH_CHECK(n >= 2 && n_components >= 1 && n_components < n,
                "invalid matrix or component count");
    int64_t requested = subspace_dim > 0 ? subspace_dim : 256;
    requested = std::max<int64_t>(requested, n_components + 8);
    const int64_t m = std::min<int64_t>(n, std::min<int64_t>(requested, 2048));
    TORCH_CHECK(m > n_components, "the Lanczos subspace must exceed n_components");
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    Tensor basis = torch::zeros({n, m}, opts);
    std::vector<double> initial(n);
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t bits = splitmix64_host(static_cast<uint64_t>(seed) ^ static_cast<uint64_t>(i));
        initial[i] = static_cast<double>(bits >> 11) * 0x1.0p-53 - 0.5;
    }
    Tensor q0 = torch::from_blob(initial.data(), {n}, torch::kFloat64).clone();
    q0 /= torch::linalg_vector_norm(q0).clamp_min(1e-300);
    basis.index_put_({Slice(), 0}, q0);
    Tensor alpha = torch::zeros({m}, opts);
    Tensor beta = torch::zeros({m}, opts);
    for (int64_t j = 0; j < m; ++j) {
        Tensor vj = basis.index({Slice(), j});
        Tensor w = csr_matvec_cpu(indptr, indices, data, vj).to(torch::kFloat64);
        Tensor aj = (vj * w).sum();
        alpha.index_put_({j}, aj);
        w -= aj * vj;
        if (j > 0) w -= beta[j - 1] * basis.index({Slice(), j - 1});
        Tensor used = basis.index({Slice(), Slice(0, j + 1)});
        for (int pass = 0; pass < 2; ++pass) {
            Tensor coeff = at::matmul(used.transpose(0, 1), w);
            w -= at::matmul(used, coeff);
        }
        Tensor bj = torch::linalg_vector_norm(w);
        beta.index_put_({j}, bj);
        if (j + 1 < m) {
            const double b = bj.item<double>();
            if (b > 1e-300) basis.index_put_({Slice(), j + 1}, w / bj);
        }
    }
    Tensor h = torch::diag(alpha);
    if (m > 1) {
        Tensor off = beta.index({Slice(0, m - 1)});
        h += torch::diag(off, 1) + torch::diag(off, -1);
    }
#if defined(TENEX_WITH_CUDA)
    if (h.is_cuda()) {
        // (the cuSOLVER handle of PyTorch that the eigensolver makes, solver_handle_room.h)
        const c10::cuda::CUDAGuard handle_guard(h.device());
        tenex_code::require_torch_solver_handle_room("the Lanczos eigensolver");
    }
#endif
    auto [all_values, all_vectors] = at::linalg_eigh(h, "L");
#if defined(TENEX_WITH_CUDA)
    if (h.is_cuda()) {
        const c10::cuda::CUDAGuard handle_guard(h.device());
        tenex_code::note_torch_solver_handle();
    }
#endif
    Tensor order = torch::argsort(torch::abs(all_values), 0, true);
    Tensor selected = order.index({Slice(0, n_components)});
    Tensor selected_values = all_values.index_select(0, selected);
    Tensor algebraic = torch::argsort(selected_values, 0, true);
    selected = selected.index_select(0, algebraic);
    Tensor evals = all_values.index_select(0, selected);
    Tensor y = all_vectors.index_select(1, selected);
    Tensor evecs = at::matmul(basis, y);
    Tensor residuals = torch::abs(beta[m - 1] * y.index({m - 1, Slice()}));
    return {evals, evecs, residuals};
}

std::tuple<Tensor, Tensor, Tensor>
symmetric_eigen_cpu(const Tensor& indptr, const Tensor& indices,
                    const Tensor& data, int64_t n_components,
                    int64_t seed, int64_t subspace_dim) {
    // The Lanczos solver uses ATen reductions, BLAS products and the LAPACK
    // eigensolver of the projected matrix, whose results can depend on the
    // number of threads that run them. ATen splits a reduction of 32,768 or
    // more elements across its threads, so from that number of cells the
    // eigenvectors would change with the host thread count. The solver runs
    // with one thread, the arithmetic of the reference environment.
    const OneThreadScope one_thread;
    if (subspace_dim > 0) {
        return symmetric_eigen_cpu_once(
            indptr, indices, data, n_components, seed, subspace_dim);
    }

    const int64_t n = indptr.numel() - 1;
    int64_t current = n >= 500000 ? 2048 :
                      n >= 50000 ? 768 :
                      n >= 20000 ? 512 : 256;
    current = std::min<int64_t>(current, n);
    while (true) {
        auto result = symmetric_eigen_cpu_once(
            indptr, indices, data, n_components, seed, current);
        const double max_residual = std::get<2>(result).max().item<double>();
        if (max_residual <= 1.0e-8)
            return result;
        TORCH_CHECK(
            current < 2048 && current < n,
            "the native CPU eigensolver did not converge: maximum Ritz residual ",
            max_residual, " exceeds 1e-8 at Lanczos subspace dimension ", current,
            ". Use eigensolver='native' (the default), the replay of SciPy eigsh");
        current = std::min<int64_t>(std::min<int64_t>(current * 2, 2048), n);
    }
}

std::tuple<Tensor, Tensor, Tensor>
paga_connectivities_cpu(const Tensor& indices_input,
                        const Tensor& distances_input,
                        const Tensor& labels_input,
                        int64_t n_clusters) {
    Tensor indices = indices_input.to(torch::kCPU, torch::kInt64).contiguous();
    Tensor distances = distances_input.to(torch::kCPU, torch::kFloat32).contiguous();
    Tensor labels = labels_input.to(torch::kCPU, torch::kInt64).contiguous();
    TORCH_CHECK(indices.dim() == 2 && distances.sizes() == indices.sizes(),
                "indices and distances must be matching matrices");
    TORCH_CHECK(labels.numel() == indices.size(0) && n_clusters >= 1,
                "invalid labels or cluster count");
    const int64_t n = indices.size(0), k = indices.size(1), nc = n_clusters;
    const int64_t* ix = indices.data_ptr<int64_t>();
    const int64_t* lab = labels.data_ptr<int64_t>();
    // Scanpy _remove_self_column: at least one row must start with the cell
    // itself, and then the first column of every row is dropped. A duplicated
    // cell sorted before the query is therefore dropped instead of the query,
    // and the query stays as a self-loop edge of the PAGA cell graph.
    TORCH_CHECK_VALUE(n >= 1 && k >= 1, "the neighbor graph must have at least one cell and column");
    bool has_self_column = false;
    for (int64_t i = 0; i < n && !has_self_column; ++i) has_self_column = ix[i * k] == i;
    TORCH_CHECK_VALUE(has_self_column, "The first neighbor should be the cell itself.");
    std::vector<int64_t> sizes_v(nc, 0), directed(nc * nc, 0);
    for (int64_t i = 0; i < n; ++i) {
        TORCH_CHECK(lab[i] >= 0 && lab[i] < nc, "cluster code outside range");
        ++sizes_v[lab[i]];
        for (int64_t j = 1; j < k; ++j) {
            const int64_t col = ix[i * k + j];
            TORCH_CHECK(col >= 0 && col < n, "neighbor index outside range");
            ++directed[lab[i] * nc + lab[col]];
        }
    }
    // Only edges between different clusters enter the PAGA cluster graph;
    // with none, sc.tl.paga raises, so no PAGA graph exists for such a
    // partition.
    bool has_inter_cluster_edge = false;
    for (int64_t a = 0; a < nc && !has_inter_cluster_edge; ++a)
        for (int64_t b = 0; b < nc; ++b)
            if (a != b && directed[a * nc + b] != 0) {
                has_inter_cluster_edge = true;
                break;
            }
    TORCH_CHECK_VALUE(has_inter_cluster_edge,
                      "no neighbor edge joins two different clusters, so sc.tl.paga cannot build "
                      "a cluster graph for this partition");
    std::vector<double> conn_v(nc * nc, 0.0), tree_v(nc * nc, 0.0);
    // The edge count of every cluster (the row sums of the directed counts), once: exact integer sums, so the
    // connectivities are those of a sum for each pair, in O(n_clusters^2).
    std::vector<int64_t> edge_sums(nc, 0);
    for (int64_t i = 0; i < nc; ++i)
        for (int64_t c = 0; c < nc; ++c) edge_sums[i] += directed[i * nc + c];
    for (int64_t i = 0; i < nc; ++i) {
        const int64_t es_i = edge_sums[i];
        for (int64_t j = 0; j < nc; ++j) {
            if (i == j) continue;
            const int64_t es_j = edge_sums[j];
            const double observed = static_cast<double>(directed[i * nc + j] + directed[j * nc + i]);
            const double expected = n > 1
                ? (static_cast<double>(es_i) * sizes_v[j] +
                   static_cast<double>(es_j) * sizes_v[i]) / static_cast<double>(n - 1)
                : 0.0;
            conn_v[i * nc + j] = expected != 0.0
                ? std::min(observed / expected, 1.0)
                : (observed != 0.0 ? 1.0 : 0.0);
        }
    }
    // Scanpy forms 1 / connectivity and calls SciPy's Kruskal MST. SciPy
    // stable-sorts CSR data, whose order is row-major here. Preserve both the
    // stable tie order and the selected edge orientation so saturated edges
    // with connectivity 1 reproduce connectivities_tree exactly.
    struct PagaEdge {
        double inverse_weight;
        int64_t row;
        int64_t col;
    };
    std::vector<PagaEdge> edges;
    edges.reserve(nc * std::max<int64_t>(nc - 1, 0));
    for (int64_t i = 0; i < nc; ++i) {
        for (int64_t j = 0; j < nc; ++j) {
            const double weight = conn_v[i * nc + j];
            if (weight > 0.0)
                edges.push_back({1.0 / weight, i, j});
        }
    }
    std::stable_sort(
        edges.begin(), edges.end(),
        [](const PagaEdge& lhs, const PagaEdge& rhs) {
            return lhs.inverse_weight < rhs.inverse_weight;
        });
    std::vector<int64_t> predecessor(nc), rank(nc, 0);
    std::iota(predecessor.begin(), predecessor.end(), 0);
    const auto find_root = [&predecessor](int64_t vertex) {
        int64_t root = vertex;
        while (predecessor[root] != root) root = predecessor[root];
        while (predecessor[vertex] != root) {
            const int64_t next = predecessor[vertex];
            predecessor[vertex] = root;
            vertex = next;
        }
        return root;
    };
    int64_t accepted_edges = 0;
    for (const PagaEdge& edge : edges) {
        const int64_t root_a = find_root(edge.row);
        const int64_t root_b = find_root(edge.col);
        if (root_a == root_b) continue;
        tree_v[edge.row * nc + edge.col] = conn_v[edge.row * nc + edge.col];
        ++accepted_edges;
        if (rank[root_a] > rank[root_b]) {
            predecessor[root_b] = root_a;
        } else if (rank[root_a] < rank[root_b]) {
            predecessor[root_a] = root_b;
        } else {
            predecessor[root_b] = root_a;
            ++rank[root_a];
        }
        if (accepted_edges == nc - 1) break;
    }
    Tensor conn = torch::from_blob(conn_v.data(), {nc, nc}, torch::kFloat64).clone();
    Tensor tree = torch::from_blob(tree_v.data(), {nc, nc}, torch::kFloat64).clone();
    Tensor sizes = torch::from_blob(sizes_v.data(), {nc}, torch::kInt64).clone();
    return {conn, tree, sizes};
}

// Lineages whose weighted cells (cells with a positive initial weight, the cells of the clusters
// of the lineage) define no initial curve: one weighted cell (no first principal component of two
// cells, no segment of positive length) or weighted cells that all have the same coordinates (a
// first principal component of zero length and initial curves of one point). The curve stage would
// fail on them in its first step, so they raise ValueError after the lineages are built and before
// any curve is fitted, alike on every device. (A lineage whose smoothing spline fails is reported
// by the curve stage, slingshot_curves.cpp.)
// Hard labels (membership undefined) stand for their one-hot membership: the weighted cells of a
// lineage are the cells whose cluster lies in it.
void require_lineage_weighted_cells(const Tensor& membership, const Tensor& x,
                                    const std::vector<std::vector<int64_t>>& lineages,
                                    const Tensor& labels = Tensor(), int64_t n_clusters = 0) {
    {
        // The blocks of the lineage with the most clusters (the flags of the positive memberships are held for all):
        // its flags of the cells (by the memberships of its clusters, or by the labels with their table), their count
        // (an int64 copy of the flags and a reduction), their positions, the rows of these cells, their comparison with
        // the first row and its reduction.
        const int64_t n = x.size(0), d = x.size(1);
        int64_t widest = 0;
        for (const auto& lineage : lineages) widest = std::max<int64_t>(widest, static_cast<int64_t>(lineage.size()));
        std::vector<int64_t> blocks;
        if (membership.defined()) {
            blocks = {membership.numel(), 8 * widest, n * widest, n, 8192, 4};
        } else {
            blocks = {8 * n_clusters, n_clusters, n, 8 * n, n, n};
        }
        blocks.push_back(8 * n);
        memory::append_reduction_blocks(blocks, 8);
        memory::append_nonzero_blocks(blocks, n, n);
        blocks.insert(blocks.end(), {8 * n * d, n * d});
        memory::append_reduction_blocks(blocks, 1);
        require_slingshot_step(x, blocks, "the check of the weighted cells of the lineages of " + std::to_string(n) +
                                              " cells");
    }
    const Tensor positive = membership.defined() ? membership > 0.0 : Tensor();
    for (size_t lineage = 0; lineage < lineages.size(); ++lineage) {
        Tensor weighted;
        if (membership.defined()) {
            const Tensor columns = int64_vector_tensor(lineages[lineage], membership.device());
            weighted = positive.index_select(1, columns).any(1);
        } else {
            std::vector<int64_t> in_lineage(static_cast<size_t>(n_clusters), 0);
            for (const int64_t c : lineages[lineage]) in_lineage[static_cast<size_t>(c)] = 1;
            const Tensor table = int64_vector_tensor(in_lineage, labels.device()) > 0;
            weighted = torch::logical_and(labels >= 0, table.index_select(0, labels.clamp_min(0)));
        }
        const int64_t count = weighted.sum().item<int64_t>();
        const std::string name = "Slingshot: lineage " + std::to_string(lineage + 1);
        TORCH_CHECK_VALUE(
            count >= 2, name,
            " has one weighted cell (its clusters hold one cell, for example a cluster of one "
            "cell that start_cluster, end_cluster or omega makes a lineage of its own), and its "
            "initial curve needs the first principal component of at least two cells. Merge "
            "that cluster with another one, mark its cell unclustered (-1 or a missing label) "
            "or choose omega so that it joins another lineage");
        const Tensor rows = x.index_select(0, torch::nonzero(weighted).reshape({-1}));
        TORCH_CHECK_VALUE(
            !(rows == rows.narrow(0, 0, 1)).all().item<bool>(), name, " has ", count,
            " weighted cells, all with the same coordinates, which define no curve. Merge its "
            "clusters with another one or mark those cells unclustered");
    }
}

std::vector<Tensor>
slingshot_native_impl(const Tensor& x_input, const Tensor& labels_input,
                      int64_t n_clusters, int64_t start_cluster,
                      const std::vector<int64_t>& end_clusters,
                      int64_t curve_points, int64_t max_iterations,
                      double threshold, int64_t singular_policy_code,
                      const SlingshotCurveOptions& curve_options,
                      SlingshotTraceBuffers* trace,
                      const Tensor& membership_input = Tensor(),
                      Tensor* stored_membership_output = nullptr) {
    // (the kernels of the call above the default stack limit, declared before its plans: the cluster pair distances
    // with more than one cluster and the curve projection, on a device; kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(
        x_input.is_cuda() ? tenex_stack::groups::kCurveProjection |
                                (n_clusters > 1 ? tenex_stack::groups::kSlingshotGeometry : 0u)
                          : 0u);
    // (the report of the plans of this call starts empty, slingshot_plan_report.h; the call memory that its Python
    // entry began ends with the call, memory::call_memory)
    slingshot_plan::report() = slingshot_plan::Report{};
    // (the pieces of its steps go to the report of the call when it ends, stage_plan_report.h: the steps that split,
    // with their pieces, and the route of the weight update, in blocks or whole)
    const stage_plan::StagePlanScope plan_scope;
    struct SlingshotPieces {
        ~SlingshotPieces() {
            const slingshot_plan::Report& plan = slingshot_plan::report();
            const std::pair<const char*, const slingshot_plan::Step*> steps[] = {
                {"slingshot.row_totals", &plan.row_totals},
                {"slingshot.zero_weights", &plan.zero_weights},
                {"slingshot.reweighting", &plan.reweighting},
                {"slingshot.lineage_major_sum", &plan.lineage_major_sum},
                {"slingshot.ranked_quantiles", &plan.ranked_quantiles},
                {"slingshot.cluster_distances", &plan.cluster_distances},
                {"slingshot.tree_gains", &plan.tree_gains}};
            for (const auto& [name, step] : steps)
                if (step->pieces > 0) stage_plan::record(name, step->pieces);
            stage_plan::record_whole("slingshot.curves");
            stage_plan::set_route(plan.update_weights_in_blocks > 0 || plan.loss_in_parts > 0 ? "weights in blocks"
                                                                                               : "whole");
        }
    } slingshot_pieces;
#if defined(TENEX_WITH_CUDA)
    struct EndCallMemory {
        ~EndCallMemory() { memory::end_call_memory(); }
    } end_call_memory;
#endif
    TORCH_CHECK(x_input.dim() == 2, "x must be a two-dimensional tensor");
    TORCH_CHECK(x_input.size(0) >= 2, "at least two cells are required");
    TORCH_CHECK(x_input.size(1) >= 1, "x must contain at least one coordinate");
    TORCH_CHECK(n_clusters >= 1 && n_clusters <= x_input.size(0),
                "invalid number of clusters");
    TORCH_CHECK(curve_points == 0 || curve_points >= 2,
                "curve_points must be 0 or at least 2");
    TORCH_CHECK(max_iterations >= 0,
                "max_iterations must be non-negative");
    TORCH_CHECK(threshold > 0.0, "threshold must be positive");
    TORCH_CHECK(std::isfinite(curve_options.stretch) &&
                    curve_options.stretch >= 0.0,
                "stretch must be finite and non-negative");
    TORCH_CHECK(std::isfinite(curve_options.shrink) &&
                    curve_options.shrink >= 0.0 &&
                    curve_options.shrink <= 1.0,
                "shrink must be between zero and one");
    TORCH_CHECK(
        singular_policy_code ==
                static_cast<int64_t>(SlingshotSingularPolicy::Reference) ||
            singular_policy_code ==
                static_cast<int64_t>(SlingshotSingularPolicy::Regularized),
        "singular_policy code must be 0 (reference) or 1 (regularized)");
    const SlingshotSingularPolicy singular_policy =
        static_cast<SlingshotSingularPolicy>(singular_policy_code);

    Tensor x = x_input.to(torch::kFloat64).contiguous();
    std::pair<bool, bool> representation_validation;
#ifdef TENEX_WITH_CUDA
    if (x.is_cuda())
        representation_validation = validate_representation_cuda(x);
    else
        representation_validation = validate_representation_cpu(x);
#else
    TORCH_CHECK(!x.is_cuda(), "Slingshot CUDA support is not compiled");
    representation_validation = validate_representation_cpu(x);
#endif
    TORCH_CHECK_VALUE(!representation_validation.first,
                      "data must contain only finite coordinates");
    TORCH_CHECK_VALUE(representation_validation.second,
                      "constant embedding does not define a trajectory");

    const bool soft_membership = membership_input.defined();
    Tensor labels;
    Tensor observed;
    Tensor represented;
    Tensor stored_membership;
    Tensor topology_membership;
    if (soft_membership) {
        TORCH_CHECK(!curve_options.use_median,
                    "soft use_median has not passed weighted-median "
                    "reference tests");
        SlingshotSoftMembership prepared =
            prepare_slingshot_soft_membership(
                membership_input, x, n_clusters);
        stored_membership = std::move(prepared.stored);
        topology_membership = std::move(prepared.topology);
        observed = std::move(prepared.observed);
        Tensor ignored_centers;
        std::tie(ignored_centers, represented) =
            slingshot_weighted_centers(x, topology_membership);
        if (stored_membership_output != nullptr)
            *stored_membership_output = stored_membership;
    } else {
        TORCH_CHECK(labels_input.dim() == 1,
                    "cluster labels must be one-dimensional");
        labels = labels_input.to(
            x.device(), torch::kInt64).contiguous();
        TORCH_CHECK(labels.numel() == x.size(0),
                    "one cluster label is required per cell");
        {
            // The blocks of the checks of the codes: their least and largest value, the flags of the clustered
            // cells, the positions of these flags and the codes there, the counts of the codes (with the least and
            // largest code) and their reduction.
            const int64_t n = labels.numel();
            std::vector<int64_t> blocks;
            memory::append_reduction_blocks(blocks, 8);
            memory::append_reduction_blocks(blocks, 8);
            blocks.push_back(n);
            memory::append_nonzero_blocks(blocks, n, n);
            blocks.push_back(8 * n);
            memory::append_reduction_blocks(blocks, 8);
            memory::append_reduction_blocks(blocks, 8);
            blocks.insert(blocks.end(), {8 * n_clusters, n_clusters});
            memory::append_reduction_blocks(blocks, 1);
            require_slingshot_step(x, blocks, "the check of the cluster codes of " + std::to_string(n) + " cells");
        }
        TORCH_CHECK(labels.min().item<int64_t>() >= -1 &&
                    labels.max().item<int64_t>() < n_clusters,
                    "cluster codes must be -1 or a contiguous "
                    "non-negative code");
        observed = labels >= 0;
        represented = torch::bincount(
            labels.index({observed}), {}, n_clusters);
        TORCH_CHECK((represented > 0).all().item<bool>(),
                    "every cluster code must be represented");
    }
    TORCH_CHECK(start_cluster >= -1 && start_cluster < n_clusters,
                "start_cluster is outside the cluster range");
    for (const int64_t endpoint : end_clusters)
        TORCH_CHECK(endpoint >= 0 && endpoint < n_clusters,
                    "end_cluster is outside the cluster range");

    Tensor centers;
    Tensor topology_centers;
    Tensor topology_distances;
    SlingshotClusterGeometry geometry;
    int64_t covariance_rule_code = -1;
    Tensor mst_edges_tensor = torch::empty(
        {0, 2}, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    Tensor mst_gains_tensor;
    Tensor component_ids_tensor;
    if (n_clusters == 1) {
        if (soft_membership) {
            Tensor ignored;
            std::tie(centers, ignored) =
                slingshot_weighted_centers(x, stored_membership);
            std::tie(topology_centers, represented) =
                slingshot_weighted_centers(x, topology_membership);
        } else {
            // For a single cluster the center also equals the
            // weighted column mean of getCurves. The cluster
            // moment kernels (CPU and CUDA) multiply every row by the binary64
            // weight 1/n_observed and sum each column of products in binary80,
            // rounded once; an unweighted mean rounds differently.
            const Tensor x64 = x.to(torch::kFloat64).contiguous();
            const Tensor codes64 = labels.to(torch::kInt64).contiguous();
#ifdef TENEX_WITH_CUDA
            centers = x64.is_cuda()
                ? std::get<0>(slingshot_cluster_moments_cuda(x64, codes64, 1))
                : std::get<0>(slingshot_cluster_moments_cpu(x64, codes64, 1));
#else
            centers = std::get<0>(slingshot_cluster_moments_cpu(x64, codes64, 1));
#endif
            centers = centers.to(x.scalar_type());
            topology_centers = centers;
        }
        Tensor zeros = torch::zeros({1, 1}, x.options());
        Tensor reciprocal = torch::full(
            {1, 1}, std::numeric_limits<double>::quiet_NaN(), x.options());
        geometry = {topology_centers, represented, zeros, zeros.clone(), reciprocal,
                    torch::zeros({1, 1}, x.options().dtype(torch::kBool)),
                    false};
        topology_distances = geometry.floored_distances;
        mst_gains_tensor = torch::empty({0}, x.options());
        component_ids_tensor = torch::zeros(
            {1}, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    } else if (!soft_membership &&
               singular_policy == SlingshotSingularPolicy::Regularized &&
               x.size(0) == 2 && n_clusters == 2) {
        centers = torch::zeros({2, x.size(1)}, x.options());
        centers.index_add_(0, labels, x);
        Tensor difference = centers.index({0}) - centers.index({1});
        Tensor length = torch::sqrt((difference * difference).sum());
        Tensor raw = torch::zeros({2, 2}, x.options());
        raw.index_put_({0, 1}, length);
        raw.index_put_({1, 0}, length);
        geometry = {
            centers,
            represented,
            raw,
            raw.clone(),
            torch::full({2, 2},
                        std::numeric_limits<double>::quiet_NaN(), x.options()),
            torch::zeros({2, 2}, x.options().dtype(torch::kBool)),
            false,
        };
        topology_centers = centers;
        covariance_rule_code = 2;
    } else {
        if (soft_membership) {
            geometry = slingshot_soft_cluster_geometry(
                x, stored_membership, topology_membership, observed,
                singular_policy, curve_options.distance_method,
                curve_options.nvidia_linalg_diagnostic);
            topology_centers = geometry.centers;
            Tensor ignored;
            std::tie(centers, ignored) =
                slingshot_weighted_centers(x, stored_membership);
        } else {
            geometry = cluster_geometry(
                x, labels, n_clusters, singular_policy,
                curve_options.distance_method, curve_options.nvidia_linalg_diagnostic);
            centers = geometry.centers;
            topology_centers = curve_options.use_median
                ? slingshot_hard_cluster_medians(x, labels, n_clusters, represented.max().item<int64_t>())
                : centers;
        }
        if (!soft_membership && curve_options.use_median) {
            TORCH_CHECK(
                curve_options.distance_method ==
                    SlingshotDistanceMethod::Simple,
                "use_median is currently available only with "
                "dist_method='simple'");
            std::tie(geometry.raw_distances, geometry.floored_distances) =
                slingshot_simple_distances(topology_centers);
        }
        covariance_rule_code =
            curve_options.distance_method == SlingshotDistanceMethod::Simple
                ? -1
                : (geometry.full_covariance ? 1 : 0);
    }
    std::vector<int64_t> requested_roots = curve_options.start_clusters;
    if (requested_roots.empty() && start_cluster >= 0)
        requested_roots.push_back(start_cluster);
    // Cluster graph stage on the device of x: the endpoint constraint of the floored
    // distances (the topology distances), then the tree, the gains, the roots and the
    // lineages (root first, final order). One cluster: a single lineage holding it.
    slingshot_geometry::GraphRun graph;
    if (n_clusters > 1) {
        graph = run_cluster_graph(geometry.raw_distances, geometry.floored_distances,
                                  requested_roots, end_clusters, n_clusters, curve_options);
        raise_endpoint_failure(graph.control);
        topology_distances = graph.topology;
    }
    for (const int64_t requested : requested_roots)
        TORCH_CHECK(requested >= 0 && requested < n_clusters,
                    "start_cluster is outside the cluster range");
    std::vector<std::vector<int64_t>> lineages{{0}};
    if (n_clusters > 1) {
        raise_lineage_failure(graph.control, curve_options);
        mst_edges_tensor = graph.edges;
        mst_gains_tensor = graph.gains;
        component_ids_tensor = graph.components;
        lineages = graph.lineages;
    }
    const int64_t l_count = static_cast<int64_t>(lineages.size());
    int64_t max_path = 0;
    for (const auto& l : lineages) max_path = std::max<int64_t>(max_path, l.size());

    std::vector<int64_t> path_flat(l_count * max_path, -1);
    std::vector<int64_t> path_len(l_count, 0);
    for (int64_t l = 0; l < l_count; ++l) {
        path_len[l] = lineages[l].size();
        std::copy(lineages[l].begin(), lineages[l].end(),
                  path_flat.begin() + l * max_path);
    }
    Tensor path_tensor = torch::from_blob(path_flat.data(), {l_count, max_path}, torch::kInt64)
                             .clone().to(x.device());
    Tensor length_tensor = torch::from_blob(path_len.data(), {l_count}, torch::kInt64)
                               .clone().to(x.device());

    if (!soft_membership &&
        singular_policy == SlingshotSingularPolicy::Regularized &&
        x.size(0) == 2 && n_clusters == 2) {
        TORCH_CHECK(l_count == 1 && path_len[0] == 2,
                    "two-cell lineage construction failed");
        const int64_t root_cell =
            torch::nonzero(labels == lineages[0][0]).reshape({-1})
                .index({0}).item<int64_t>();
        const int64_t end_cell =
            torch::nonzero(labels == lineages[0][1]).reshape({-1})
                .index({0}).item<int64_t>();
        Tensor start = x.index({root_cell});
        Tensor displacement = x.index({end_cell}) - start;
        const Tensor length = torch::sqrt((displacement * displacement).sum());
        TORCH_CHECK(torch::logical_and(torch::isfinite(length), length > 0.0).item<bool>(),
                    "two-cell lineage requires distinct finite coordinates");
        Tensor pseudotime = torch::zeros({2, 1}, x.options());
        pseudotime.index_put_({end_cell, 0}, length);
        Tensor weights = torch::ones({2, 1}, x.options());
        Tensor distances = torch::zeros({2, 1}, x.options());
        const int64_t closed_form_points = curve_points > 0
            ? curve_points : x.size(0);
        Tensor fractions = slingshot_reference_linspace(
            0.0, 1.0, closed_form_points, x);
        Tensor curves = (start.unsqueeze(0) +
                         fractions.unsqueeze(1) * displacement.unsqueeze(0))
                            .unsqueeze(0);
        Tensor curve_orders = torch::arange(
            closed_form_points,
            torch::TensorOptions().dtype(torch::kInt64).device(x.device()))
                                  .unsqueeze(0);
        Tensor iterations = torch::zeros(
            {}, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
        Tensor probability_weights;
        Tensor averaged_pseudotime;
        std::tie(probability_weights, averaged_pseudotime) =
            slingshot_curve_accessors_native(pseudotime, weights);
        return {
            pseudotime,
            weights,
            path_tensor,
            length_tensor,
            mst_edges_tensor,
            curves,
            distances,
            iterations,
            topology_centers,
            geometry.counts,
            geometry.raw_distances,
            geometry.floored_distances,
            geometry.reciprocal_condition_numbers,
            geometry.regularized_pairs,
            torch::tensor(
                covariance_rule_code,
                torch::TensorOptions().dtype(torch::kInt64).device(x.device())),
            pseudotime.clone(),
            curve_orders,
            topology_distances,
            mst_gains_tensor,
            torch::empty(
                {0},
                torch::TensorOptions().dtype(torch::kInt64).device(x.device())),
            component_ids_tensor,
            averaged_pseudotime,
            probability_weights,
            torch::empty(
                {0, 3},
                torch::TensorOptions().dtype(torch::kInt64).device(x.device())),
            torch::empty(
                {0, 2},
                torch::TensorOptions().dtype(torch::kInt64).device(x.device())),
        };
    }

    TORCH_CHECK(
        curve_options.extend != SlingshotExtendMode::PrincipalComponent,
        "extend='pc1' is not yet available in the native Slingshot path");
    // Curve fitting stage. Hard labels enter as labels, which the stage reads as their one-hot
    // memberships (an all-zero row for an unclustered cell) without forming them, dense
    // memberships as processed above; the centers are those of the curves (mean centers, also
    // with use_median).
    curves::Inputs curve_inputs;
    curve_inputs.x = x;
    if (soft_membership) {
        curve_inputs.membership = stored_membership.to(torch::kFloat64).contiguous();
    } else {
        curve_inputs.labels = labels;
        curve_inputs.n_clusters = n_clusters;
    }
    require_lineage_weighted_cells(curve_inputs.membership, x, lineages, curve_inputs.labels, n_clusters);
    curve_inputs.centers = centers.to(x.device(), torch::kFloat64).contiguous();
    curve_inputs.lineages = lineages;
    curves::Options fit_options;
    fit_options.curve_points = curve_points;
    fit_options.max_iterations = max_iterations;
    fit_options.threshold = threshold;
    fit_options.stretch = curve_options.stretch;
    fit_options.shrink = curve_options.shrink;
    fit_options.reweight = curve_options.reweight;
    fit_options.reassign = curve_options.reassign;
    fit_options.allow_breaks = curve_options.allow_breaks;
    fit_options.extend_through_ends = curve_options.extend != SlingshotExtendMode::Truncate;
    const curves::Services services = slingshot_curve_services(curve_options);
    curves::Trace curve_trace;
    curves::Result fit = run_curve_stage(curve_inputs, fit_options, services,
                                         trace != nullptr ? &curve_trace : nullptr);
    if (trace != nullptr) record_curve_trace(curve_trace, trace);

    std::vector<int64_t> break_groups;
    break_groups.reserve(fit.breaks.size());
    for (const curves::BreakEvent& event : fit.breaks) break_groups.push_back(event.group);
    Tensor probability_weights;
    Tensor averaged_pseudotime;
    std::tie(probability_weights, averaged_pseudotime) =
        slingshot_curve_accessors_native(fit.raw_pseudotime, fit.weights);
    Tensor group_members;
    Tensor group_lineages;
    std::tie(group_members, group_lineages) = curve_group_tensors(fit.groups, x.device());
    Tensor iterations = torch::tensor(fit.iterations,
        torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    return {
        fit.pseudotime,
        fit.weights,
        path_tensor,
        length_tensor,
        mst_edges_tensor,
        fit.polygons,
        fit.squared_distances,
        iterations,
        topology_centers,
        geometry.counts,
        geometry.raw_distances,
        geometry.floored_distances,
        geometry.reciprocal_condition_numbers,
        geometry.regularized_pairs,
        torch::tensor(
            covariance_rule_code,
            torch::TensorOptions().dtype(torch::kInt64).device(x.device())),
        fit.raw_pseudotime,
        fit.orders,
        topology_distances,
        mst_gains_tensor,
        int64_vector_tensor(break_groups, x.device()),
        component_ids_tensor,
        averaged_pseudotime,
        probability_weights,
        group_members,
        group_lineages,
    };
}

Tensor slingshot_shrinkage_profile_native() {
    const ShrinkageProfile& profile = shrinkage_profile();
    Tensor out = torch::empty({2, kShrinkageProfilePoints},
                              torch::TensorOptions().dtype(torch::kFloat64));
    double* values = out.data_ptr<double>();
    std::copy(profile.survival.begin(), profile.survival.end(), values);
    std::copy(profile.unit_grid.begin(), profile.unit_grid.end(), values + kShrinkageProfilePoints);
    return out;
}

std::vector<Tensor>
slingshot_native(const Tensor& x_input, const Tensor& labels_input,
                 int64_t n_clusters, int64_t start_cluster,
                 int64_t curve_points, int64_t max_iterations,
                 double threshold, int64_t singular_policy) {
    return slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, {}, curve_points,
        max_iterations, threshold, singular_policy, SlingshotCurveOptions{},
        nullptr);
}

// The full Slingshot path with the cuSOLVER/cuBLAS diagnostic solvers for the cluster
// covariance distances and the first principal component of a one-cluster lineage.
// Graph traversal and the ATen orchestration run as in the other entry points, so this
// entry point is not a device-only end-to-end implementation.
std::vector<Tensor> slingshot_nvidia_linalg_diagnostic_native(
        const Tensor& x, const Tensor& labels, int64_t clusters, int64_t root,
        int64_t points, int64_t iterations, double threshold, int64_t policy) {
    TORCH_CHECK(x.is_cuda() && labels.is_cuda(), "the NVIDIA linear algebra diagnostic requires CUDA inputs");
#ifdef TENEX_WITH_CUDA
    // (the device of the cells for the whole call, its plans included)
    const c10::cuda::CUDAGuard device_guard(x.device());
    SlingshotCurveOptions options;
    options.nvidia_linalg_diagnostic = true;
    return slingshot_native_impl(x, labels, clusters, root, {}, points,
        iterations, threshold, policy, options, nullptr);
#else
    TORCH_CHECK(false, "CUDA support is not compiled");
#endif
}

std::vector<Tensor>
slingshot_native_endpoints(const Tensor& x_input, const Tensor& labels_input,
                           int64_t n_clusters, int64_t start_cluster,
                           const Tensor& end_clusters_input,
                           int64_t curve_points, int64_t max_iterations,
                           double threshold, int64_t singular_policy) {
    TORCH_CHECK(end_clusters_input.dim() == 1,
                "end_clusters must be a one-dimensional tensor");
    Tensor host = end_clusters_input.to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* values = host.data_ptr<int64_t>();
    std::vector<int64_t> end_clusters;
    end_clusters.reserve(host.numel());
    for (int64_t index = 0; index < host.numel(); ++index)
        end_clusters.push_back(values[index]);
    return slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, end_clusters,
        curve_points, max_iterations, threshold, singular_policy,
        SlingshotCurveOptions{}, nullptr);
}

SlingshotCurveOptions make_slingshot_curve_options(
        bool reweight, bool reassign, bool allow_breaks, double stretch,
        double shrink, double spline_df, double spline_tolerance,
        int64_t extend_mode, int64_t distance_method, bool use_median,
        const Tensor& start_clusters_input, int64_t omega_mode,
        double omega, double omega_scale, const Tensor& shrinkage_survival_input) {
    TORCH_CHECK(
        extend_mode >= static_cast<int64_t>(SlingshotExtendMode::Extend) &&
        extend_mode <=
            static_cast<int64_t>(SlingshotExtendMode::PrincipalComponent),
        "invalid Slingshot extend mode");
    TORCH_CHECK(
        distance_method >=
                static_cast<int64_t>(SlingshotDistanceMethod::Slingshot) &&
            distance_method <=
                static_cast<int64_t>(SlingshotDistanceMethod::ScaledDiagonal),
        "invalid Slingshot distance method");
    SlingshotCurveOptions options;
    options.reweight = reweight;
    options.reassign = reassign;
    options.allow_breaks = allow_breaks;
    options.stretch = stretch;
    options.shrink = shrink;
    options.spline_df = spline_df;
    options.spline_tolerance = spline_tolerance;
    options.extend = static_cast<SlingshotExtendMode>(extend_mode);
    options.distance_method =
        static_cast<SlingshotDistanceMethod>(distance_method);
    options.use_median = use_median;
    TORCH_CHECK(start_clusters_input.dim() == 1,
                "start_clusters must be a one-dimensional tensor");
    Tensor start_host = start_clusters_input.to(
        torch::kCPU, torch::kInt64).contiguous();
    const int64_t* start_values = start_host.data_ptr<int64_t>();
    options.start_clusters.reserve(start_host.numel());
    for (int64_t index = 0; index < start_host.numel(); ++index)
        options.start_clusters.push_back(start_values[index]);
    options.omega_mode = omega_mode;
    options.omega = omega;
    options.omega_scale = omega_scale;
    // An empty tensor selects the computed profile. Supplied values: 512 finite float64
    // values in [0, 1], non-increasing (the Python boundary checks the same rules first).
    if (shrinkage_survival_input.numel() > 0) {
        TORCH_CHECK(shrinkage_survival_input.dim() == 1 &&
                        shrinkage_survival_input.numel() == kShrinkageProfilePoints &&
                        shrinkage_survival_input.scalar_type() == torch::kFloat64,
                    "shrinkage_profile must hold 512 float64 values");
        Tensor survival = shrinkage_survival_input.to(torch::kCPU).contiguous();
        const double* values = survival.data_ptr<double>();
        options.shrinkage_survival.assign(values, values + kShrinkageProfilePoints);
        for (int64_t k = 0; k < kShrinkageProfilePoints; ++k) {
            const double value = options.shrinkage_survival[static_cast<size_t>(k)];
            TORCH_CHECK(std::isfinite(value) && value >= 0.0 && value <= 1.0,
                        "shrinkage_profile values must be finite and in [0, 1]");
            TORCH_CHECK(k == 0 || value <= options.shrinkage_survival[static_cast<size_t>(k - 1)],
                        "shrinkage_profile values must not increase");
        }
    }
    return options;
}

std::vector<Tensor>
slingshot_native_options(
        const Tensor& x_input, const Tensor& labels_input,
        int64_t n_clusters, int64_t start_cluster, int64_t curve_points,
        int64_t max_iterations, double threshold, int64_t singular_policy,
        bool reweight, bool reassign, bool allow_breaks, double stretch,
        double shrink, double spline_df, double spline_tolerance,
        int64_t extend_mode, int64_t distance_method, bool use_median,
        const Tensor& start_clusters_input, int64_t omega_mode,
        double omega, double omega_scale, const Tensor& shrinkage_survival) {
    SlingshotCurveOptions options = make_slingshot_curve_options(
        reweight, reassign, allow_breaks, stretch, shrink, spline_df,
        spline_tolerance, extend_mode, distance_method, use_median,
        start_clusters_input, omega_mode, omega, omega_scale, shrinkage_survival);
    return slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, {}, curve_points,
        max_iterations, threshold, singular_policy, options, nullptr);
}

std::vector<Tensor>
slingshot_native_endpoints_options(
        const Tensor& x_input, const Tensor& labels_input,
        int64_t n_clusters, int64_t start_cluster,
        const Tensor& end_clusters_input, int64_t curve_points,
        int64_t max_iterations, double threshold, int64_t singular_policy,
        bool reweight, bool reassign, bool allow_breaks, double stretch,
        double shrink, double spline_df, double spline_tolerance,
        int64_t extend_mode, int64_t distance_method, bool use_median,
        const Tensor& start_clusters_input, int64_t omega_mode,
        double omega, double omega_scale, const Tensor& shrinkage_survival) {
    TORCH_CHECK(end_clusters_input.dim() == 1,
                "end_clusters must be a one-dimensional tensor");
    Tensor host = end_clusters_input.to(
        torch::kCPU, torch::kInt64).contiguous();
    const int64_t* values = host.data_ptr<int64_t>();
    std::vector<int64_t> end_clusters;
    end_clusters.reserve(host.numel());
    for (int64_t index = 0; index < host.numel(); ++index)
        end_clusters.push_back(values[index]);
    SlingshotCurveOptions options = make_slingshot_curve_options(
        reweight, reassign, allow_breaks, stretch, shrink, spline_df,
        spline_tolerance, extend_mode, distance_method, use_median,
        start_clusters_input, omega_mode, omega, omega_scale, shrinkage_survival);
    return slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, end_clusters,
        curve_points, max_iterations, threshold, singular_policy, options,
        nullptr);
}

std::vector<Tensor>
slingshot_native_membership_options(
        const Tensor& x_input, const Tensor& membership_input,
        const Tensor& excluded_clusters_input,
        int64_t n_clusters, int64_t start_cluster,
        const Tensor& end_clusters_input, int64_t curve_points,
        int64_t max_iterations, double threshold, int64_t singular_policy,
        bool reweight, bool reassign, bool allow_breaks, double stretch,
        double shrink, double spline_df, double spline_tolerance,
        int64_t extend_mode, int64_t distance_method, bool use_median,
        const Tensor& start_clusters_input, int64_t omega_mode,
        double omega, double omega_scale, const Tensor& shrinkage_survival) {
    TORCH_CHECK(membership_input.dim() == 2 &&
                    membership_input.size(1) == n_clusters,
                "membership must contain n_clusters columns");
    TORCH_CHECK(excluded_clusters_input.dim() == 1 &&
                    excluded_clusters_input.numel() == n_clusters,
                "excluded_clusters must contain one flag per input column");
    {
        // The blocks of the selection of the columns: the memberships as float64 on the device of the cells (when they
        // are not), the excluded columns, the flags of the nonzero memberships and their reduction over the cells, the
        // flags of the kept columns, their positions and the kept columns.
        const int64_t n = membership_input.size(0), k = n_clusters;
        std::vector<int64_t> blocks;
        if (membership_input.device() != x_input.device() || membership_input.scalar_type() != torch::kFloat64 ||
            !membership_input.is_contiguous())
            blocks.push_back(8 * n * k);
        blocks.insert(blocks.end(), {k, n * k});
        memory::append_reduction_blocks(blocks, k);
        blocks.insert(blocks.end(), {k, k});
        memory::append_nonzero_blocks(blocks, k, k);
        blocks.push_back(8 * n * k);
        require_slingshot_step(x_input, blocks, "the membership columns of " + std::to_string(n) + " cells");
    }
    Tensor membership = membership_input.to(
        x_input.device(), torch::kFloat64).contiguous();
    Tensor excluded = excluded_clusters_input.to(
        membership.device(), torch::kBool).contiguous();
    Tensor represented = torch::any(membership != 0.0, 0);
    Tensor keep = represented & ~excluded;
    Tensor kept_indices = torch::nonzero(keep).reshape({-1});
    TORCH_CHECK_VALUE(kept_indices.numel() > 0,
                      "membership must retain at least one cluster");
    Tensor filtered_membership = membership.index_select(1, kept_indices)
                                     .contiguous();
    Tensor kept_host = kept_indices.to(
        torch::kCPU, torch::kInt64).contiguous();
    const int64_t* kept_values = kept_host.data_ptr<int64_t>();
    std::vector<int64_t> old_to_new(n_clusters, -1);
    for (int64_t index = 0; index < kept_host.numel(); ++index)
        old_to_new[kept_values[index]] = index;
    const auto remap = [&](int64_t value) {
        return value >= 0 && value < n_clusters
            ? old_to_new[value]
            : int64_t{-1};
    };

    TORCH_CHECK(end_clusters_input.dim() == 1,
                "end_clusters must be a one-dimensional tensor");
    Tensor host = end_clusters_input.to(
        torch::kCPU, torch::kInt64).contiguous();
    const int64_t* values = host.data_ptr<int64_t>();
    std::vector<int64_t> end_clusters;
    end_clusters.reserve(host.numel());
    for (int64_t index = 0; index < host.numel(); ++index) {
        const int64_t mapped = remap(values[index]);
        if (mapped >= 0) end_clusters.push_back(mapped);
    }
    SlingshotCurveOptions options = make_slingshot_curve_options(
        reweight, reassign, allow_breaks, stretch, shrink, spline_df,
        spline_tolerance, extend_mode, distance_method, use_median,
        start_clusters_input, omega_mode, omega, omega_scale, shrinkage_survival);
    std::vector<int64_t> mapped_starts;
    mapped_starts.reserve(options.start_clusters.size());
    for (const int64_t value : options.start_clusters) {
        const int64_t mapped = remap(value);
        if (mapped >= 0) mapped_starts.push_back(mapped);
    }
    options.start_clusters = std::move(mapped_starts);
    Tensor stored_membership;
    std::vector<Tensor> output = slingshot_native_impl(
        x_input, Tensor(), kept_indices.numel(), remap(start_cluster),
        end_clusters,
        curve_points, max_iterations, threshold, singular_policy, options,
        nullptr, filtered_membership, &stored_membership);
    output.push_back(stored_membership);
    output.push_back(kept_indices);
    return output;
}

std::vector<Tensor>
slingshot_trace_native(const Tensor& x_input, const Tensor& labels_input,
                       int64_t n_clusters, int64_t start_cluster,
                       int64_t curve_points, int64_t max_iterations,
                       double threshold) {
    TORCH_CHECK(max_iterations > 0,
                "the iteration trace requires max_iterations greater than zero");
    TORCH_CHECK(!(x_input.dim() == 2 && x_input.size(0) == 2 &&
                  n_clusters == 2),
                "the iteration trace is unavailable for the closed-form "
                "two-cell Slingshot lineage");
    SlingshotTraceBuffers trace;
    auto output = slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, {}, curve_points,
        max_iterations, threshold,
        static_cast<int64_t>(SlingshotSingularPolicy::Reference),
        SlingshotCurveOptions{}, &trace);
    std::vector<Tensor> result = {
        output[0], output[1], output[2], output[3],
        output[4], output[5], output[6], output[7],
        torch::stack(trace.state_polygons, 0),
        torch::stack(trace.state_lambda, 0),
        torch::stack(trace.state_distances, 0),
        torch::stack(trace.state_weights, 0),
        torch::stack(trace.smoothed_polygons, 0),
        torch::stack(trace.projected_polygons, 0),
        torch::stack(trace.projected_lambda, 0),
        torch::stack(trace.projected_distances, 0),
        torch::stack(trace.projected_weights, 0),
        torch::tensor(trace.losses, x_input.options().dtype(torch::kFloat64))
    };
    return result;
}

std::vector<Tensor>
slingshot_trace_options_native(
        const Tensor& x_input, const Tensor& labels_input,
        int64_t n_clusters, int64_t start_cluster, int64_t curve_points,
        int64_t max_iterations, double threshold, bool reweight,
        bool reassign, bool allow_breaks) {
    TORCH_CHECK(max_iterations > 0,
                "the iteration trace requires max_iterations greater than zero");
    TORCH_CHECK(!(x_input.dim() == 2 && x_input.size(0) == 2 &&
                  n_clusters == 2),
                "the iteration trace is unavailable for the closed-form "
                "two-cell Slingshot lineage");
    SlingshotCurveOptions options;
    options.reweight = reweight;
    options.reassign = reassign;
    options.allow_breaks = allow_breaks;
    SlingshotTraceBuffers trace;
    auto output = slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, {}, curve_points,
        max_iterations, threshold,
        static_cast<int64_t>(SlingshotSingularPolicy::Reference), options,
        &trace);
    return {
        output[0], output[1], output[2], output[3],
        output[4], output[5], output[6], output[7],
        torch::stack(trace.state_polygons, 0),
        torch::stack(trace.state_lambda, 0),
        torch::stack(trace.state_distances, 0),
        torch::stack(trace.state_weights, 0),
        torch::stack(trace.smoothed_polygons, 0),
        torch::stack(trace.projected_polygons, 0),
        torch::stack(trace.projected_lambda, 0),
        torch::stack(trace.projected_distances, 0),
        torch::stack(trace.projected_weights, 0),
        torch::tensor(trace.losses,
                      x_input.options().dtype(torch::kFloat64))
    };
}

std::vector<Tensor>
slingshot_trace_endpoints_options_native(
        const Tensor& x_input, const Tensor& labels_input,
        int64_t n_clusters, int64_t start_cluster,
        const Tensor& end_clusters_input, int64_t curve_points,
        int64_t max_iterations, double threshold, int64_t singular_policy,
        bool reweight, bool reassign, bool allow_breaks) {
    TORCH_CHECK(max_iterations > 0,
                "the iteration trace requires max_iterations greater than zero");
    TORCH_CHECK(end_clusters_input.dim() == 1,
                "end_clusters must be a one-dimensional tensor");
    TORCH_CHECK(!(x_input.dim() == 2 && x_input.size(0) == 2 &&
                  n_clusters == 2),
                "the iteration trace is unavailable for the closed-form "
                "two-cell Slingshot lineage");
    Tensor host = end_clusters_input.to(
        torch::kCPU, torch::kInt64).contiguous();
    const int64_t* values = host.data_ptr<int64_t>();
    std::vector<int64_t> end_clusters;
    end_clusters.reserve(host.numel());
    for (int64_t index = 0; index < host.numel(); ++index)
        end_clusters.push_back(values[index]);
    SlingshotCurveOptions options;
    options.reweight = reweight;
    options.reassign = reassign;
    options.allow_breaks = allow_breaks;
    SlingshotTraceBuffers trace;
    auto output = slingshot_native_impl(
        x_input, labels_input, n_clusters, start_cluster, end_clusters,
        curve_points, max_iterations, threshold, singular_policy, options,
        &trace);
    return {
        output[0], output[1], output[2], output[3],
        output[4], output[5], output[6], output[7],
        torch::stack(trace.state_polygons, 0),
        torch::stack(trace.state_lambda, 0),
        torch::stack(trace.state_distances, 0),
        torch::stack(trace.state_weights, 0),
        torch::stack(trace.smoothed_polygons, 0),
        torch::stack(trace.projected_polygons, 0),
        torch::stack(trace.projected_lambda, 0),
        torch::stack(trace.projected_distances, 0),
        torch::stack(trace.projected_weights, 0),
        torch::tensor(trace.losses,
                      x_input.options().dtype(torch::kFloat64))
    };
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
monocle3_principal_graph_native(const Tensor& x_input, int64_t root,
                               int64_t n_nodes, int64_t kmeans_iterations,
                               int64_t max_iterations, double eps,
                               double gamma, double sigma) {
    // (the report of its pieces, stage_plan_report.h: the dense path does not split, and the tiled path of its check
    // adds its tiles)
    const stage_plan::StagePlanScope plan_scope;
    stage_plan::record_whole("principal_graph.dense");
    TORCH_CHECK_VALUE(x_input.dim() == 2, "x must be a two-dimensional UMAP embedding");
    const int64_t n = x_input.size(0), d = x_input.size(1);
    TORCH_CHECK_VALUE(n >= 3 && d >= 1, "at least three cells are required");
    TORCH_CHECK_VALUE(root >= 0 && root < n, "root is outside the cell range");
    TORCH_CHECK_VALUE(n_nodes >= 2 && n_nodes < n, "n_nodes must be between 2 and n_cells - 1");
    TORCH_CHECK_VALUE(kmeans_iterations >= 1 && max_iterations >= 1,
                      "iteration counts must be positive");
    TORCH_CHECK_VALUE(std::isfinite(eps) && eps > 0.0 && std::isfinite(gamma) && gamma > 0.0 &&
                          std::isfinite(sigma) && sigma > 0.0,
                      "eps, gamma, and sigma must be finite and positive");
    // The CPU stages run with one ATen thread, so that their reductions, products and solves
    // round alike at every thread count.
    std::optional<OneThreadScope> one_thread;
    if (!x_input.is_cuda()) one_thread.emplace();
#if defined(TENEX_WITH_CUDA)
    // Each step of the dense path on a device is refused before it allocates when the device cannot hold its blocks
    // (in the order it makes them, held at one time) beside what the call holds (tnx_pt::memory::blocks_need).
    const auto require_step = [&](const std::vector<int64_t>& blocks, const std::string& step) {
        if (!x_input.is_cuda()) return;
        const c10::DeviceIndex index = x_input.device().index();
        const memory::CapacityCheck check = memory::check_capacity([&] { return memory::blocks_need(blocks, index); },
                                                                   index);
        if (!check.fits)
            throw memory::capacity_refusal(
                "principal graph: the dense path", check, index,
                " for " + step + " of " + std::to_string(n) + " cells and " + std::to_string(n_nodes) +
                    " principal points",
                ". Use path='tiled' (the default), which splits into tiles of the memory that is available");
    };
    // The blocks of pairwise_squared of a rows x d and b_rows x d: the squares and the squared norms of both, the
    // product, its double, the sums of the norms, their difference and its clamp (the temporaries of one expression).
    const auto pairwise_blocks = [&](int64_t rows, int64_t b_rows) {
        return std::vector<int64_t>{8 * rows * d, 8 * rows, 8 * b_rows * d, 8 * b_rows, 8 * rows * b_rows,
                                    8 * rows * b_rows, 8 * rows * b_rows, 8 * rows * b_rows, 8 * rows * b_rows};
    };
#else
    const auto require_step = [](const std::vector<int64_t>&, const std::string&) {};
    const auto pairwise_blocks = [](int64_t, int64_t) { return std::vector<int64_t>{}; };
#endif
#if defined(TENEX_WITH_CUDA)
    if (x_input.is_cuda()) {
        // The dense path does not split (its products over the cells round in the order of the matrix library). Its
        // largest step holds six cells x nodes float64 matrices at once: the distances, their shifted form and the
        // soft assignment with the negated and divided distances and the differences of the log-sum-exp (or, in a
        // later iteration, the previous assignment beside the five matrices of the distances: the product, its
        // double, the sums of the squared norms, their difference and its clamp). Beside them: the float64 copy of
        // the embedding, the mask of the check of the first assignment, the vectors of the cells (the minimum
        // distances with their positions, the maxima, their magnitudes with the mask of the infinite ones and the
        // sums of the log-sum-exp). They are refused before any work when the device cannot hold them. The products
        // take the workspace of cuBLAS for the stream, which PyTorch keeps once it is made: a product of 1 x 1 makes
        // it first when this process has none yet, and a device that cannot hold it is refused with its size (the
        // size of the allocation that failed).
        const c10::DeviceIndex device = x_input.device().index();
        {
            const c10::cuda::CUDAGuard guard(x_input.device());
            // (the code of the kernels of this extension first, before the handles and the probe: refused typed when
            // the device cannot hold it, kernel_code.h)
            tenex_code::preload_module_code();
            // The handles of cuBLAS and cuSOLVER of PyTorch take device memory when they are made, outside the
            // allocator (measured on an RTX PRO 6000: about 66 MiB for cuBLAS beside its 32 MiB workspace from the
            // allocator, 96 MiB for cuSOLVER): they are made first, by a solve and a product of 1 x 1. A handle that
            // does not fit makes the cache of the device released when it holds segments without a tensor
            // (memory::release_cache_for) and is made again; a device that still cannot hold it is refused (its
            // library does not state its size: the stated need is the free memory of the device that it did not fit,
            // and one byte more).
            const auto refuse_handle = [&](const char* library) {
                (void)cudaGetLastError();
                size_t free_bytes = 0, total_bytes = 0;
                C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
                const memory::RoomParts parts = memory::device_capacity_parts(device);
                return tenex_memory::DeviceRefusal(
                    "principal graph: " +
                    tenex_memory::refusal("the dense path", static_cast<uint64_t>(free_bytes) + 1, parts.room,
                                          static_cast<int>(device),
                                          std::string(" (at least) for the handle of ") + library +
                                              " of its products and solves, which did not fit the " +
                                              tenex_memory::grouped(static_cast<uint64_t>(free_bytes)) +
                                              " bytes of free memory of the device") +
                    ". Use path='tiled' (the default), which splits into tiles of the memory that is available");
            };
            // (the library of a handle that could not be made, from the error of PyTorch; none for another error)
            const auto handle_library = [](const c10::Error& error) -> const char* {
                const std::string text = error.what_without_backtrace();
                const auto has = [&](const char* part) { return text.find(part) != std::string::npos; };
                if (has("cusolverDnCreate") || has("CUSOLVER_STATUS_ALLOC_FAILED")) return "cuSOLVER";
                if (has("cublasLtCreate")) return "cuBLASLt";
                if (has("cublasCreate") || has("CUBLAS_STATUS_ALLOC_FAILED") || has("CUBLAS_STATUS_NOT_INITIALIZED"))
                    return "cuBLAS";
                return nullptr;
            };
            // (the cuSOLVER handle of PyTorch first, refused before it is made when the device cannot hold it,
            // solver_handle_room.h, and made by itself, torch_solver_handle.h; then the cuBLAS handle of PyTorch, with
            // the image of cuBLAS under eager loading, torch_blas_image.h; then the solve and the product of 1 x 1.
            // Both handles take free memory only, and the workspace that PyTorch gives the cuBLAS handle comes from the
            // allocator: made before the cuSOLVER handle, it would hold a cached segment that the release before that
            // handle needs. The solve makes no handle of its own then: the LU factorization of PyTorch also takes the
            // cuBLAS handle and its workspace, which a solve before the check of cuBLAS made outside that check)
            tenex_code::require_torch_solver_handle_room("principal graph: the dense path");
            for (int attempt = 0;; ++attempt) {
                try {
                    (void)tenex_code::torch_solver_handle();
                    tenex_code::note_torch_solver_handle();
                    tenex_code::require_torch_blas_image(x_input, "principal graph: the dense path",
                                                         tenex_code::kBlasFloat64);   // (with the float64 probe)
                    const Tensor probe = torch::ones({1, 1}, x_input.options().dtype(torch::kFloat64));
                    (void)at::linalg_solve(probe, probe);
                    (void)at::matmul(probe, probe);
                    break;
                } catch (const c10::OutOfMemoryError& error) {
                    // (the workspace of cuBLAS, from the allocator: refused with its size when it does not fit, else
                    // made again)
                    if (attempt > 0) throw;
                    const std::string text = error.what_without_backtrace();
                    const auto at = text.find("Tried to allocate ");
                    double size = 0.0;
                    char unit[8] = {0};
                    if (at != std::string::npos)
                        std::sscanf(text.c_str() + at + 18, "%lf %7s", &size, unit);
                    const std::string units(unit);
                    const double scale = units.rfind("GiB", 0) == 0 ? 1073741824.0 : units.rfind("MiB", 0) == 0
                        ? 1048576.0 : units.rfind("KiB", 0) == 0 ? 1024.0 : 1.0;
                    const int64_t workspace = static_cast<int64_t>(size * scale + 0.5);
                    memory::require_bytes_room(
                        "principal graph: the dense path", workspace, device,
                        " for the workspace of cuBLAS of its products",
                        ". Use path='tiled' (the default), which splits into tiles of the memory that is available");
                } catch (const c10::Error& error) {
                    const char* library = handle_library(error);
                    if (library == nullptr) throw;
                    if (attempt == 0 && memory::release_cache_for(device, 1)) continue;
                    throw refuse_handle(library);
                }
            }
        }
        const int64_t pairs = n * n_nodes;
        std::vector<int64_t> blocks{x_input.scalar_type() == torch::kFloat64 && x_input.is_contiguous() ? 0 : 8 * n * d};
        for (int i = 0; i < 6; ++i) blocks.push_back(8 * pairs);
        for (const int64_t bytes : {pairs, 8 * n, 8 * n, 8 * n, 8 * n, n, 8 * n}) blocks.push_back(bytes);
        memory::require_blocks_room(
            "principal graph: the dense path", blocks, device,
            " for its cells x nodes matrices of " + std::to_string(n) + " x " + std::to_string(n_nodes) + " values",
            ". Use path='tiled' (the default), which splits into tiles of the memory that is available");
    }
#endif
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    // pairwise_squared adds the squared norms of two rows to a multiple of their product, and
    // the distance matrix of the principal points adds two of these pair values. For squared
    // row norms of at most L every pair value is below 4 L (the bound of the neighbor search
    // in trajectory/common/coordinate_range.h) and the sum of two below 8 L, up to rounding,
    // so L is half the limit of that file. The cells are checked here and the principal
    // points after each of their updates (they are weighted means of the cells, up to the
    // rounding of the means and of the solve).
    // (the check of the embedding, isfinite of the tensor library: the flags of x == x, the magnitudes, the flags of
    // the finite magnitudes and their product, then the conjunction; then the squares of the coordinates, their sums
    // and the maximum)
    require_step({n * d, 8 * n * d, n * d, n * d, 1}, "the check of the embedding");
    if (!torch::isfinite(x).all().item<bool>())
        throw std::invalid_argument("principal graph: the embedding must be finite");
    require_step({8 * n * d, 8 * n, 8}, "the squared norms of the cells");
    const double norm_limit = 0.5 * tnx_traj::largest_squared_norm(d);
    if (!((x * x).sum(1).max().item<double>() <= norm_limit))
        throw std::invalid_argument(tnx_traj::squared_length_message(
            "principal graph", "the squared norm of a cell of the embedding", norm_limit,
            "Shift or rescale the embedding."));
    const auto require_points_in_range = [&](const Tensor& points) {
        if (!((points * points).sum(1).max().item<double>() <= norm_limit))
            throw std::runtime_error(tnx_traj::squared_length_message(
                "principal graph", "the squared norm of a principal point", norm_limit,
                "Shift or rescale the embedding or check gamma and sigma."));
    };
    // The spanning tree of the principal points from their squared coordinate differences. The
    // cluster tree reads a zero weight as a missing edge (as the tree of the tiled path does), so
    // coinciding points are joined through the other points. A coordinate difference below about
    // 1.5e-162 has a zero square although the points differ, and such zero distances are not
    // transitive (0 and 1.5e-162 give zero, 1.5e-162 and 3e-162 give zero, 0 and 3e-162 do not),
    // so they can split the points into groups that no positive distance joins. When all points
    // coincide, or the positive distances do not join them, the tree is not defined: ValueError.
    const auto spanning_tree_of = [&](const Tensor& points) {
        const Tensor distances = point_squared_distances_host(points);
        TORCH_CHECK_VALUE((distances > 0.0).any().item<bool>(),
                          "principal graph: all principal points coincide (their squared "
                          "distances are zero, as for identical cells or for coordinate "
                          "differences below about 1.5e-162), so their spanning tree is not "
                          "defined. Remove duplicate cells or rescale the embedding");
        MstResult tree = cluster_mst(distances);
        TORCH_CHECK_VALUE(static_cast<int64_t>(tree.edges.size()) == n_nodes - 1,
                          "principal graph: the positive squared distances of the principal "
                          "points do not join all of them (coordinate differences below about "
                          "1.5e-162 have a zero square although the points differ), so their "
                          "spanning tree is not defined. Rescale the embedding");
        return tree;
    };

    Tensor seed_idx = torch::linspace(0, n - 1, n_nodes, x.options().dtype(torch::kFloat64))
                          .round().to(torch::kInt64);
    Tensor centers = x.index_select(0, seed_idx).clone();
    Tensor assignment;
    for (int64_t iter = 0; iter < kmeans_iterations; ++iter) {
        {
            // (the distances with the nearest center of each cell; then the member sums: the stable sort of the
            // assignment with its positions and the workspace of the sort of the tensor library, at most 27 bytes a
            // cell measured from 7,000 to 40,000 cells, the counts and their offsets and the sums)
            std::vector<int64_t> blocks = pairwise_blocks(n, n_nodes);
            blocks.push_back(8 * n);
            require_step(blocks, "the distances of the k-means");
            require_step({8 * n, 8 * n, 32 * n, 8 * n_nodes, 8 * n_nodes, 8 * n_nodes, 8 * n_nodes, 8 * n_nodes * d},
                         "the member sums of the k-means");
        }
        assignment = pairwise_squared(x, centers).argmin(1);
        Tensor counts = torch::bincount(assignment, {}, n_nodes).to(x.scalar_type());
        // Member sums in cell order on both devices (the host accumulation is serial; on CUDA
        // a fixed-order kernel replaces the atomic accumulation of index_add_).
        Tensor updated;
#ifdef TENEX_WITH_CUDA
        if (x.is_cuda()) {
            updated = tnx_pt::tiled_graph::member_sums_in_cell_order_cuda(x, assignment, n_nodes);
        } else
#endif
        {
            updated = torch::zeros_like(centers);
            updated.index_add_(0, assignment, x);
        }
        Tensor nonempty = counts > 0.0;
        updated = torch::where(nonempty.unsqueeze(1),
                               updated / counts.clamp_min(1.0).unsqueeze(1), centers);
        const double shift = ((updated - centers) * (updated - centers)).sum().item<double>();
        centers = updated;
        require_points_in_range(centers);
        if (shift <= 1e-12) break;
    }

    // Divisions by sigma and by the squared length of an edge divide by a tensor on the device of
    // the cells. A CUDA division by a host number multiplies by its reciprocal, which overflows
    // for a divisor below about 5.6e-309 (and rounds differently), while the CPU divides; a
    // divisor on the device is divided by on CUDA as on the CPU.
    const Tensor sigma_value = torch::full({}, sigma, x.options());
    std::vector<double> objectives;
    MstResult mst;
    double previous = std::numeric_limits<double>::quiet_NaN();
    int64_t completed = 0;
    Tensor responsibility;
    for (int64_t iter = 0; iter < max_iterations; ++iter) {
        Tensor cc_raw = pairwise_squared(centers, centers);
        // The GEMM used by pairwise_squared can round (i, j) and (j, i)
        // differently, especially on CUDA. The objective reads the symmetric
        // matrix. The spanning tree is built from the squared coordinate
        // differences of the points, whose rounding does not grow with the
        // distance of the points from the origin and is the same on every device.
        Tensor cc = 0.5 * (cc_raw + cc_raw.transpose(0, 1));
        mst = spanning_tree_of(centers);
        Tensor edges = edges_tensor(mst.edges, x.device());
        Tensor adjacency = torch::zeros({n_nodes, n_nodes}, x.options());
        if (edges.numel() > 0) {
            Tensor u = edges.index({Slice(), 0});
            Tensor v = edges.index({Slice(), 1});
            adjacency.index_put_({u, v}, 1.0);
            adjacency.index_put_({v, u}, 1.0);
        }
        const int64_t pairs = n * n_nodes;
        {
            // (the distances beside the assignment of the previous iteration, the minima with their positions and
            // the shifted distances)
            std::vector<int64_t> blocks = pairwise_blocks(n, n_nodes);
            for (const int64_t bytes : {8 * n, 8 * n, 8 * pairs}) blocks.push_back(bytes);
            require_step(blocks, "the distances of an iteration");
        }
        Tensor dx = pairwise_squared(x, centers);
        Tensor min_dx = std::get<0>(dx.min(1, true));
        Tensor shifted = dx - min_dx;
        // (the negated and divided distances and the soft assignment, beside the previous one)
        require_step({8 * pairs, 8 * pairs, 8 * pairs}, "the soft assignment");
        responsibility = torch::softmax(at::div(-shifted, sigma_value), 1);
        // With every responsibility equal (sigma far above the squared distances) the soft
        // assignment carries no information and the update puts every principal point at the
        // mean of the cells; the graph is then defined by rounding only.
        if (iter == 0) require_step({pairs, 8, 1}, "the check of the first soft assignment");
        if (iter == 0)
            TORCH_CHECK_VALUE(!(responsibility == responsibility.reshape({-1})[0]).all().item<bool>(),
                              "principal graph: sigma is so large that every cell is assigned "
                              "equally to every principal point. Choose a smaller sigma (it is "
                              "on the scale of the squared distances)");
        // (the negated and divided distances, the maxima of the log-sum-exp, the differences from them, which the
        // tensor library makes as one temporary of the size of its input, and the sums with the result)
        require_step({8 * pairs, 8 * pairs, 8 * n, 8 * pairs, 8 * n, 8 * n}, "the log-sum-exp");
        Tensor logsum = torch::logsumexp(at::div(-shifted, sigma_value), 1);
        const double obj_p =
            (-sigma * (logsum - at::div(min_dx.squeeze(1), sigma_value)).sum()).item<double>();
        const double obj_w = cc.index({adjacency > 0.0}).sum().item<double>() * 0.5;
        const double objective = obj_w + gamma * obj_p;
        objectives.push_back(objective);
        completed = iter + 1;
        if (iter > 0 && std::abs(previous - objective) /
                              std::max(std::abs(previous), 1e-12) < eps) break;
        previous = objective;

        Tensor degree = adjacency.sum(1);
        // (on a device the column sums of the soft assignment are one product with a vector of ones: a reduction of
        // the tensor library over the cells can take a workspace of up to twice the matrix, which depends on its
        // launch, and the product takes only the output; the steps from here take fewer blocks than the
        // log-sum-exp freed)
        const Tensor column_sums = x.is_cuda()
            ? at::mv(responsibility.transpose(0, 1), torch::ones({n}, x.options()))
            : responsibility.sum(0);
        Tensor q = 2.0 * (torch::diag(degree) - adjacency) + gamma * torch::diag(column_sums);
#if defined(TENEX_WITH_CUDA)
        tenex_code::require_torch_blas_image(x, "principal graph");
#endif
        Tensor b = gamma * at::matmul(responsibility.transpose(0, 1), x);
        centers = at::linalg_solve(q, b);
        require_points_in_range(centers);
    }

    mst = spanning_tree_of(centers);
    Tensor edge_tensor = edges_tensor(mst.edges, x.device());
    const int64_t e_count = edge_tensor.size(0);
    TORCH_CHECK(e_count > 0, "principal graph has no edge");
    Tensor best_d2 = torch::full({n}, std::numeric_limits<double>::infinity(), x.options());
    Tensor best_edge = torch::zeros({n}, x.options().dtype(torch::kInt64));
    Tensor best_fraction = torch::zeros({n}, x.options());
    std::vector<double> edge_lengths(e_count, 0.0);
    // (the projection of the cells onto an edge: their differences from its start, the products, the positions, the
    // projections and the differences from them with the squared distances, the flags of the nearer edge and the
    // three selections)
    require_step({8 * n * d, 8 * n * d, 8 * n, 8 * n, 8 * n, 8 * n * d, 8 * n * d, 8 * n * d, 8 * n * d, 8 * n, n,
                  8 * n, 8 * n, 8 * n},
                 "the projection onto the edges");
    for (int64_t e = 0; e < e_count; ++e) {
        // The endpoints from the host tree (the rows of edge_tensor), without a device read.
        const int64_t u = mst.edges[static_cast<size_t>(e)].first;
        const int64_t v = mst.edges[static_cast<size_t>(e)].second;
        Tensor a = centers[u];
        Tensor ab = centers[v] - a;
        const double len2 = (ab * ab).sum().item<double>();
        edge_lengths[e] = std::sqrt(std::max(len2, 0.0));
        Tensor t = len2 > 0.0 ? ((x - a) * ab).sum(1).div(torch::full({}, len2, x.options()))
                                    .clamp(0.0, 1.0)
                              : torch::zeros({n}, x.options());
        Tensor projection = a.unsqueeze(0) + t.unsqueeze(1) * ab.unsqueeze(0);
        Tensor d2 = ((x - projection) * (x - projection)).sum(1);
        Tensor take = d2 < best_d2;
        best_d2 = torch::where(take, d2, best_d2);
        best_edge = torch::where(take, torch::full_like(best_edge, e), best_edge);
        best_fraction = torch::where(take, t, best_fraction);
    }

    Tensor pseudotime = principal_graph_pseudotime(best_edge, best_fraction, edge_tensor,
                                                   mst.edges, edge_lengths, n_nodes, root,
                                                   x.device());

    // The dense matrices round differently on the CPU and on each GPU model, and a near tie of
    // a discrete choice (a k-means assignment, an edge of the tree, the iteration that meets
    // the tolerance) or principal points drawn close together can turn that rounding into a
    // larger difference. The tiled path computes the same algorithm with the same bits on every
    // device, so the result is returned only when its pseudotime differs from the tiled one by
    // at most 2^-25 of the largest tiled pseudotime: then the results of any two devices that
    // both return differ by at most 2^-24 of it. The tiled path runs on the device of the call
    // (on the CPU inside the one-thread scope above).
    // An error of the tiled path keeps its class: a typed refusal stays a MemoryRefusalError and a device out of
    // memory stays a torch.OutOfMemoryError (so that the retry of the stage tells them apart), other errors stay a
    // ValueError or a RuntimeError.
    const std::string tiled_failed =
        "principal graph: the dense result is compared with the tiled path, which raised: ";
    Tensor tiled_pseudotime;
    try {
        tiled_pseudotime = std::get<0>(monocle3_principal_graph_tiled_native(
            x_input, root, n_nodes, kmeans_iterations, max_iterations, eps, gamma, sigma, 0));
    } catch (const tenex_memory::DeviceRefusal& error) {
        throw tenex_memory::DeviceRefusal(tiled_failed + error.what());
    } catch (const c10::OutOfMemoryError& error) {
        TORCH_CHECK_WITH(OutOfMemoryError, false, tiled_failed, error.what_without_backtrace());
    } catch (const c10::ValueError& error) {
        throw std::invalid_argument(tiled_failed + error.what_without_backtrace());
    } catch (const c10::Error& error) {
        throw std::runtime_error(tiled_failed + error.what_without_backtrace());
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(tiled_failed + error.what());
    } catch (const std::exception& error) {
        throw std::runtime_error(tiled_failed + error.what());
    }
    const double tiled_largest = tiled_pseudotime.abs().max().item<double>();
    const double difference = (pseudotime - tiled_pseudotime).abs().max().item<double>();
    TORCH_CHECK_VALUE(difference <= std::ldexp(1.0, -25) * tiled_largest,
                      "principal graph: the pseudotime of the dense path differs from that of the "
                      "tiled path by ", difference, " (largest tiled pseudotime ", tiled_largest,
                      "), more than 2^-25 of the largest one. The tiled path gives the same bits "
                      "on every device, so this dense result depends on the rounding of the "
                      "device. Use path='tiled' (the default)");

    Tensor objective_tensor;
    if (objectives.empty()) {
        objective_tensor = torch::empty({0}, x.options());
    } else {
        objective_tensor = torch::from_blob(objectives.data(),
                                             {static_cast<int64_t>(objectives.size())},
                                             torch::kFloat64).clone().to(x.device());
    }
    Tensor iterations = torch::tensor(completed,
        torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    return {pseudotime, centers, edge_tensor, best_edge, best_fraction,
            best_d2, objective_tensor, iterations};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
monocle3_principal_graph_tiled_native(const Tensor& x_input, int64_t root, int64_t n_nodes,
                                      int64_t kmeans_iterations, int64_t max_iterations,
                                      double eps, double gamma, double sigma,
                                      int64_t tile_cells) {
    // (the report of its pieces, stage_plan_report.h: the tiles of chunks of its passes over the cells)
    const stage_plan::StagePlanScope plan_scope;
    TORCH_CHECK_VALUE(x_input.dim() == 2, "x must be a two-dimensional UMAP embedding");
    const int64_t n = x_input.size(0), d = x_input.size(1);
    TORCH_CHECK_VALUE(n >= 3 && d >= 1, "at least three cells are required");
    TORCH_CHECK_VALUE(root >= 0 && root < n, "root is outside the cell range");
    TORCH_CHECK_VALUE(n_nodes >= 2 && n_nodes < n, "n_nodes must be between 2 and n_cells - 1");
    TORCH_CHECK_VALUE(kmeans_iterations >= 1 && max_iterations >= 1,
                      "iteration counts must be positive");
    TORCH_CHECK_VALUE(std::isfinite(eps) && eps > 0.0 && std::isfinite(gamma) && gamma > 0.0 &&
                          std::isfinite(sigma) && sigma > 0.0,
                      "eps, gamma, and sigma must be finite and positive");
    TORCH_CHECK_VALUE(tile_cells >= 0 && tile_cells % tnx_pt::tiled_graph::kChunkCells == 0,
                      "tile_cells must be a positive multiple of 256");
    // A call on the CPU whose embedding holds at most at::internal::GRAIN_SIZE values (the size
    // from which the tensor library splits an elementwise operation) computes on the calling
    // thread, so it starts no thread pool. The results do not depend on the thread count. (A build
    // of the tensor library with another thread pool cannot change its thread count at run time,
    // see OneThreadScope.)
    std::optional<OneThreadScope> one_thread;
#if AT_PARALLEL_OPENMP
    if (!x_input.is_cuda() && x_input.numel() <= at::internal::GRAIN_SIZE) one_thread.emplace();
#endif
#if defined(TENEX_WITH_CUDA)
    // (the float64 copy of the embedding when it is not float64 in order, and its check, isfinite of the tensor
    // library: the flags of x == x, the magnitudes, the flags of the finite magnitudes and their product, then the
    // conjunction; refused before any is made when the device cannot hold them)
    if (x_input.is_cuda())
        memory::require_blocks_room(
            "the principal graph",
            {x_input.scalar_type() == torch::kFloat64 && x_input.is_contiguous() ? int64_t{0} : 8 * n * d, n * d,
             8 * n * d, n * d, n * d, int64_t{1}},
            x_input.device().index(), " for the float64 embedding of " + std::to_string(n) + " cells");
#endif
    Tensor x = x_input.to(torch::kFloat64).contiguous();
    TORCH_CHECK_VALUE(torch::isfinite(x).all().item<bool>(), "the embedding must be finite");
    tnx_pt::tiled_graph::Options options;
    options.n_nodes = n_nodes;
    options.kmeans_iterations = kmeans_iterations;
    options.max_iterations = max_iterations;
    options.eps = eps;
    options.gamma = gamma;
    options.sigma = sigma;
    options.tile_cells = tile_cells;
    tnx_pt::tiled_graph::Result result = tnx_pt::tiled_graph::run(x, options);

    std::vector<std::pair<int64_t, int64_t>> edges;
    edges.reserve(result.tree.edges.size());
    std::vector<int64_t> flat;
    flat.reserve(2 * result.tree.edges.size());
    for (const tnx_traj::mst::Edge& edge : result.tree.edges) {
        edges.emplace_back(edge.first, edge.second);
        flat.push_back(edge.first);
        flat.push_back(edge.second);
    }
    const int64_t e_count = static_cast<int64_t>(edges.size());
    TORCH_CHECK(e_count > 0, "principal graph has no edge");
    Tensor edge_tensor = torch::from_blob(flat.data(), {e_count, 2}, torch::kInt64)
                             .clone().to(x.device());
    Tensor centers = torch::from_blob(result.centers.data(), {n_nodes, d}, torch::kFloat64)
                         .clone().to(x.device());
    Tensor pseudotime = principal_graph_pseudotime(result.best_edge, result.best_fraction,
                                                   edge_tensor, edges, result.edge_lengths,
                                                   n_nodes, root, x.device());
    Tensor objective_tensor = torch::from_blob(result.objectives.data(),
                                               {static_cast<int64_t>(result.objectives.size())},
                                               torch::kFloat64).clone().to(x.device());
    Tensor iterations = torch::tensor(result.iterations,
        torch::TensorOptions().dtype(torch::kInt64).device(x.device()));
    return {pseudotime, centers, edge_tensor, result.best_edge, result.best_fraction,
            result.best_d2, objective_tensor, iterations};
}

std::tuple<Tensor, Tensor> principal_points_tree_native(const Tensor& points_input, bool use_engine) {
    TORCH_CHECK(points_input.dim() == 2, "points must be a two-dimensional tensor");
    Tensor points = points_input.to(torch::kCPU, torch::kFloat64).contiguous();
    tnx_traj::mst::PointTree tree;
    const double* values = points.data_ptr<double>();
    const bool finite = std::all_of(values, values + points.numel(),
                                    [](double v) { return std::isfinite(v); });
    // One rule for both paths and every device: the squared distances between finite points
    // have to be finite.
    if (finite && points.size(0) >= 1 && points.size(1) >= 1)
        tnx_pt::tiled_graph::require_tree_points_in_range(values, points.size(0), points.size(1));
    if (use_engine && finite && points.size(0) >= 1 && points.size(1) >= 1) {
        // The spanning tree step of the engine of the tiled path on the device of the points
        // (Boruvka rounds); otherwise the dense scan of points_spanning_tree_ordered. Both
        // give the same tree.
        tree = tnx_pt::tiled_graph::points_tree(points_input.is_cuda()
                                                    ? points_input.to(torch::kFloat64).contiguous()
                                                    : points);
    } else {
        tnx_traj::Diagnostics diagnostics;
        const tnx_traj::Status status = tnx_traj::mst::points_spanning_tree_ordered(
            values, points.size(0), points.size(1), &tree, &diagnostics);
        bridge::finish(status, diagnostics, "principal graph spanning tree");
    }
    const int64_t e_count = static_cast<int64_t>(tree.edges.size());
    Tensor edges = torch::empty({e_count, 2}, torch::kInt64);
    Tensor weights = torch::empty({e_count}, torch::kFloat64);
    for (int64_t e = 0; e < e_count; ++e) {
        edges[e][0] = tree.edges[static_cast<size_t>(e)].first;
        edges[e][1] = tree.edges[static_cast<size_t>(e)].second;
        weights[e] = tree.edges[static_cast<size_t>(e)].weight;
    }
    return {edges, weights};
}

namespace {

struct DptCoreResult {
    Tensor pseudotime;
    Tensor neighbor_indices;
    Tensor neighbor_distances;
    // Kept for the PAGA detail outputs; they are produced by the same
    // stages and do not change the DPT computation.
    Tensor neighbor_distances64;
    Tensor connectivities_indptr;
    Tensor connectivities_indices;
    Tensor connectivities_data;
    Tensor transitions_indptr;
    Tensor transitions_indices;
    Tensor transitions_data;
    Tensor eigenvalues;
    Tensor eigenvectors;
};

DptCoreResult dpt_core(
    const Tensor& x, int64_t root, int64_t n_neighbors,
    int64_t n_components, int64_t n_dcs, int64_t seed,
    int64_t subspace_dim, int64_t n_candidates, int64_t ddot_kernel,
    bool parallel_on_y, int64_t n_threads, int64_t chunk_size,
    int64_t sort_variant, double smooth_target, bool fused_exp,
    int64_t numba_threads, int64_t eigensolver) {
    // (the DPT plans its steps before the neighbor search runs: its plans count the kernels of the search,
    // kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(tenex_stack::groups::kKnn);
    // (the report of its pieces, stage_plan_report.h: the steps of its neighbor search, and its eigensolver, whose
    // Krylov basis and copies of the matrix are taken at once and do not split)
    const stage_plan::StagePlanScope plan_scope;
    stage_plan::record_whole("dpt.eigensolver");
    const int64_t n = x.size(0);
    // Argument checks before any stage runs (ValueError, the rules of the Python functions).
    TORCH_CHECK_VALUE(x.dim() == 2 && x.size(1) >= 1,
                      "X must hold at least one coordinate for each cell");
    TORCH_CHECK_VALUE(n >= 3, "at least three cells are required, got ", n);
    TORCH_CHECK_VALUE(root >= 0 && root < n, "root ", root, " is outside the ", n, " cells");
    TORCH_CHECK_VALUE(eigensolver == kDptEigensolverArnaud || eigensolver == kDptEigensolverLanczos,
                      "eigensolver must be 0 (native eigsh replay) or 1 (Lanczos)");
    TORCH_CHECK_VALUE(n_neighbors >= 2, "n_neighbors must be at least 2, got ", n_neighbors);
    TORCH_CHECK_VALUE(n_components >= 1, "n_comps must be at least 1, got ", n_components);
    {
        const int64_t count = std::min<int64_t>(n - 1, n_components);
        TORCH_CHECK_VALUE(n_dcs >= 1 && n_dcs <= count, "n_dcs must be in [1, ", count,
                          "] (the diffusion components that are computed), got ", n_dcs);
        TORCH_CHECK_VALUE(!(x.is_cuda() && eigensolver == kDptEigensolverLanczos && count > 64),
                          "eigensolver='lanczos' computes at most 64 diffusion components on CUDA, "
                          "got n_comps=", n_components);
        TORCH_CHECK_VALUE(subspace_dim >= 0, "subspace_dim must not be negative, got ",
                          subspace_dim);
#if defined(TENEX_WITH_CUDA)
        // The Krylov basis of the first run of the CUDA Lanczos solver does not split: a device
        // that cannot hold it is refused before the stages run (the solver checks each run again).
        if (x.is_cuda() && eigensolver == kDptEigensolverLanczos)
            require_lanczos_cuda_room(
                n, count, lanczos_cuda_subspace(n, count, lanczos_cuda_first_subspace(n, subspace_dim)),
                x.device().index());
        // The buffers of the native eigensolver do not split either: a device that cannot hold them beside the
        // transition matrix of the neighbors of every cell (each cell with its n_neighbors - 1 neighbors, before
        // the entries of zero weight are dropped and before the matrix is made symmetric) is refused before the
        // stages run; the eigensolver checks the room again with the stored values of its matrix.
        if (x.is_cuda() && eigensolver == kDptEigensolverArnaud)
            require_dpt_eigensolver_room(
                n, n * std::max<int64_t>(1, std::min<int64_t>(n - 1, n_neighbors) - 1), count, x.device().index(),
                " (the neighbors of every cell, before the neighbor search: dropping an entry of zero weight takes 12 "
                "bytes off, and the symmetric matrix can hold up to twice as many)");
#endif
    }
    // (each step of the DPT on a device that does not split is refused before it allocates when the device cannot
    // hold its blocks beside what the call holds; the stages check their own steps)
    const auto require_step = [&](const std::vector<int64_t>& blocks, const std::string& step) {
#if defined(TENEX_WITH_CUDA)
        if (x.is_cuda())
            memory::require_blocks_room("the DPT", blocks, x.device().index(),
                                        " for " + step + " of " + std::to_string(n) + " cells");
#else
        (void)blocks;
        (void)step;
#endif
    };
    const int64_t k = std::min<int64_t>(n - 1, n_neighbors);
    KnnOptions options{k + 1, std::min<int64_t>(k + 1, n_neighbors),
                       n_candidates, ddot_kernel, parallel_on_y, n_threads,
                       chunk_size, sort_variant, 0};
    KnnResult knn;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) knn = knn_cuda(x, options);
    else
#endif
        knn = knn_cpu(x, options);
    Tensor idx = std::get<0>(knn);
    Tensor dist = std::get<1>(knn);
    Tensor d2 = std::get<2>(knn);
    // (the check of the distances, isfinite of the tensor library: the flags of x == x, the magnitudes, the flags of
    // the finite magnitudes and their product, then the conjunction)
    require_step({dist.numel(), dist.numel() * static_cast<int64_t>(dist.element_size()), dist.numel(), dist.numel(),
                  1},
                 "the check of the distances");
    require_float32_distances(dist);
    std::tuple<Tensor, Tensor> scanpy;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) scanpy = scanpy_post_cuda(idx, dist, d2, x.scalar_type() == torch::kFloat32, true);
    else
#endif
        scanpy = scanpy_post_cpu(idx, dist, d2, x.scalar_type() == torch::kFloat32, true);
    dist = std::get<0>(scanpy);
    // Cells whose neighbors are all at distance zero, by the float64 squared distances of the
    // search (the entry of the cell itself left out), have no distance scale: their
    // connectivities do not depend on the coordinates. When every cell is such a cell the
    // graph defines no diffusion. Otherwise the call computes them as the reference does,
    // unless they form a component of the neighbor graph apart from the other cells (below),
    // which would leave the cells outside the component of the root without a pseudotime
    // because of the copies. The float32 distances that the connectivities read can be
    // zero for distinct cells (below about 1.4e-45), whose graph keeps its topology.
#if defined(TENEX_WITH_CUDA)
    // (the cell numbers, the mask of the cells themselves, the masked squared distances, their row maxima with the
    // positions and the flags, refused before any of them is made when the device cannot hold them)
    if (x.is_cuda())
        memory::require_blocks_room("the check of the cells without a distance scale",
                                    {8 * n, idx.numel(), 8 * d2.numel(), 8 * n, 8 * n, n, 8}, x.device().index(),
                                    " for " + std::to_string(idx.numel()) + " neighbor pairs");
#endif
    const Tensor isolated =
        std::get<0>(d2.masked_fill(idx == torch::arange(n, idx.options()).unsqueeze(1), 0.0)
                        .max(1)) <= 0.0;
    const int64_t isolated_count = isolated.sum().item<int64_t>();
    // True when every neighbor of every cell of the mask has the coordinates of the cell.
    const auto cells_are_copies = [&](const Tensor& mask) {
        Tensor same = torch::ones({n}, mask.options());
        for (int64_t s = 0; s < idx.size(1); ++s)
            same = same.logical_and((x.index_select(0, idx.select(1, s)) == x).all(1));
        return same.logical_or(mask.logical_not()).all().item<bool>();
    };
    const auto isolated_cells_are_copies = [&]() { return cells_are_copies(isolated); };
    // The first ten cells of a mask and the number of the others.
    const auto first_cells = [&](const Tensor& mask) {
        const int64_t count = mask.sum().item<int64_t>();
        const Tensor first = torch::nonzero(mask).reshape({-1}).narrow(
            0, 0, std::min<int64_t>(count, 10)).to(torch::kCPU);
        std::string cells = count > 1 ? "s " : " ";
        for (int64_t i = 0; i < first.numel(); ++i)
            cells += (i ? ", " : "") + std::to_string(first[i].item<int64_t>());
        if (count > first.numel())
            cells += " and " + std::to_string(count - first.numel()) + " more";
        return cells;
    };
    if (isolated_count == n) {
        TORCH_CHECK_VALUE(!isolated_cells_are_copies(),
                          "every neighbor of every cell is at distance zero (identical "
                          "coordinates), so the neighbor graph defines no diffusion. Remove "
                          "duplicate cells or search more neighbors");
        TORCH_CHECK_VALUE(false,
                          "the float64 squared distance of every cell to each of its neighbors "
                          "is zero although the cells differ: the differences of their "
                          "coordinates are below the resolution of the squared distances (about "
                          "1e-154, or the rounding of the squared norms of cells far from the "
                          "origin), so the neighbor graph defines no diffusion. Rescale or center "
                          "the coordinates");
    }
    std::tuple<Tensor, Tensor> smooth;
    // (the bandwidths: the schedule of the threads, their partial sums and the mean, sigma and rho of each cell)
    require_step({8 * 4 * std::max<int64_t>(numba_threads, 1), 4 * std::max<int64_t>(numba_threads, 1), 8, 4 * n,
                  4 * n},
                 "the bandwidths of the neighbors");
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) smooth = smooth_knn_cuda(dist, smooth_target, 64, 1.0,
                                              fused_exp, numba_threads);
    else
#endif
        smooth = smooth_knn_cpu(dist, smooth_target, 64, 1.0,
                                fused_exp, numba_threads);
    std::tuple<Tensor, Tensor, Tensor> graph;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) graph = fuzzy_graph_cuda(idx, dist, std::get<0>(smooth),
                                               std::get<1>(smooth), 1.0, fused_exp);
    else
#endif
        graph = fuzzy_graph_cpu(idx, dist, std::get<0>(smooth),
                                std::get<1>(smooth), 1.0, fused_exp);
    if (isolated_count > 0) {
        Tensor labels;
#if defined(TENEX_WITH_CUDA)
        if (x.is_cuda()) labels = components_cuda(std::get<0>(graph), std::get<1>(graph));
        else
#endif
            labels = components_cpu(std::get<0>(graph), std::get<1>(graph));
        // The label of a cell is the smallest cell of its component: all zero when connected.
        // A graph that is not connected is refused only when the cells at distance zero form a
        // component apart from the rest: a component in which every edge joins one of them (the
        // copies, and cells whose neighbors are only copies). A component with an edge between
        // two other cells, and a graph that is not connected for another reason, is computed as
        // the reference computes it.
        if (labels.max().item<int64_t>() != 0) {
            const Tensor indptr = std::get<0>(graph), indices = std::get<1>(graph);
            const Tensor rows = torch::repeat_interleave(indptr.diff());
            const Tensor plain = isolated.index_select(0, rows).logical_not().logical_and(
                isolated.index_select(0, indices).logical_not());
            const Tensor joined_by_other_cells = torch::zeros({n}, isolated.options()).index_fill_(
                0, labels.index_select(0, rows.masked_select(plain)), true);
            const Tensor holds_copies = torch::zeros({n}, isolated.options()).index_fill_(
                0, labels.masked_select(isolated), true);
            const Tensor apart = isolated.logical_and(
                holds_copies.logical_and(joined_by_other_cells.logical_not()).index_select(0, labels));
            TORCH_CHECK_VALUE(!apart.any().item<bool>(), "the neighbors of cell", first_cells(apart),
                              " are all at distance zero (",
                              cells_are_copies(apart) ? "identical coordinates"
                                                      : "float64 squared distance zero",
                              "), and they form a component of the neighbor graph of their own "
                              "(every edge of the component joins one of them). The cells "
                              "outside that component would get no pseudotime from a root "
                              "inside it, and its cells none from a root outside. Remove "
                              "duplicate cells or search more neighbors than there are copies "
                              "of a cell");
        }
    }
    std::tuple<Tensor, Tensor, Tensor> transition;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) transition = transitions_sym_cuda(
        std::get<0>(graph), std::get<1>(graph), std::get<2>(graph));
    else
#endif
        transition = transitions_sym_cpu(
            std::get<0>(graph), std::get<1>(graph), std::get<2>(graph));
    n_components = std::min<int64_t>(n - 1, n_components);
    // Cells whose bandwidth search (umap-learn smooth_knn_dist: 64 doublings from 1) never
    // exceeded its target end at 2^64, about 1.8e19, below the scale of their kNN distances.
    // The search is the reference one. Such a graph can leave the eigensolver without a
    // result, and its error then names this cause. A result is checked below, with every
    // eigensolver.
    require_step({n, 8}, "the count of the bandwidths that fell short");
    const int64_t unbracketed =
        (std::get<0>(smooth) >= std::ldexp(1.0, 64)).sum().item<int64_t>();
    std::tuple<Tensor, Tensor, Tensor> eigen;
    try {
    if (eigensolver == kDptEigensolverArnaud) {
        // Default: native replay of SciPy 1.18.1 eigsh as called by Scanpy
        // Neighbors.compute_eigen (RandomState(seed) start vector).
        TORCH_CHECK(subspace_dim <= 0,
                    "subspace_dim applies only to the Lanczos eigensolver");
#if defined(TENEX_WITH_CUDA)
        if (x.is_cuda()) eigen = symmetric_eigen_arnaud_cuda(
            std::get<0>(transition), std::get<1>(transition), std::get<2>(transition),
            n_components, seed);
        else
#endif
            eigen = symmetric_eigen_arnaud_cpu(
                std::get<0>(transition), std::get<1>(transition), std::get<2>(transition),
                n_components, seed);
    } else {
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) eigen = symmetric_eigen_cuda(
        std::get<0>(transition), std::get<1>(transition), std::get<2>(transition),
        n_components, seed, subspace_dim);
    else
#endif
        eigen = symmetric_eigen_cpu(
            std::get<0>(transition), std::get<1>(transition), std::get<2>(transition),
            n_components, seed, subspace_dim);
    }
    } catch (const c10::OutOfMemoryError&) {
        throw;                          // (out of memory: the retry of the stage answers it)
    } catch (const c10::Error& error) {
        if (unbracketed == 0) throw;
        TORCH_CHECK_VALUE(false, "the diffusion map has no result: for ", unbracketed,
                          " cells the kNN distances exceed the scale that the bandwidth search of "
                          "the connectivities reaches (64 doublings from 1, about 1.8e19). Rescale "
                          "the coordinates. (", error.msg(), ")");
    }
    bridge::prepare_worker_threads_for(std::get<1>(eigen).numel());
    // (the float32 eigenpairs and the connected components: the parent and the label of each cell)
    require_step({4 * std::get<0>(eigen).numel(), 4 * std::get<1>(eigen).numel(), 8 * n, 8 * n},
                 "the float32 diffusion components");
    Tensor evals = std::get<0>(eigen).to(torch::kFloat32);
    Tensor evecs = std::get<1>(eigen).to(torch::kFloat32);
    Tensor components;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) components = components_cuda(std::get<0>(graph), std::get<1>(graph));
    else
#endif
        components = components_cpu(std::get<0>(graph), std::get<1>(graph));
    if (unbracketed > 0) {
        // The result of a graph with cells whose bandwidth search fell short is kept only when
        // it passes four checks, decided by the graph and the result and the same for every
        // eigensolver.
        // 1. Residuals. The pairs are float32 roundings of pairs (lambda, v), |v| = 1, with
        //    |T v - lambda v| <= rho (rho at most 1e-8 for the Lanczos solver, far less for the
        //    eigsh replay). |T| <= 1 (the eigenvalues of the symmetric transition matrix lie in
        //    [-1, 1]) and rounding to float32 moves v by at most 2^-24 and lambda by at most
        //    2^-24 |lambda|, so the residual of a returned pair is at most
        //    2^-24 (1 + 2 |lambda|) + 2^-26.
        // 2. Stationary components. The pseudotime gives the components with an eigenvalue of
        //    at least 0.9994 the weight of a stationary state. A graph has one eigenvalue 1 for
        //    each connected component, so more such components among the returned ones than
        //    connected components means that the short bandwidths nearly cut the graph (the
        //    pseudotime then no longer follows the coordinates), and fewer, or more than the
        //    n_dcs used ones, means that the used components miss a part of the stationary
        //    space (their basis is then arbitrary). The count is complete by check 4.
        // (the residuals with their bound, the cell numbers and flags of the components, the components of the
        // neighbor graph with its row offsets, and the flags of the eigenvalues)
        require_step({8 * n_components, 8 * n_components, 8 * n_components, n_components, 8 * n, n, 8,
                      8 * (n + 1), 8 * n, 8 * n, 8 * n, n, 8, n_components, n_components, 8},
                     "the checks of the diffusion components");
        Tensor residuals;
#if defined(TENEX_WITH_CUDA)
        if (x.is_cuda()) residuals = eigen_residual_norms_cuda(
            std::get<0>(transition), std::get<1>(transition), std::get<2>(transition), evals, evecs);
        else
#endif
            residuals = eigen_residual_norms_cpu(
                std::get<0>(transition), std::get<1>(transition), std::get<2>(transition), evals,
                evecs);
        const Tensor bound = evals.to(torch::kFloat64).abs().mul(2.0).add(1.0).mul(
                                 std::ldexp(1.0, -24)).add(std::ldexp(1.0, -26));
        const bool accurate = (residuals <= bound).all().item<bool>();
        const int64_t groups =
            (components == torch::arange(n, components.options())).sum().item<int64_t>();
        // 3. Cut by weights. The connected components of the kNN graph with every edge of the
        //    search, whatever its weight. A short bandwidth can give the edges between two parts
        //    of a connected kNN graph the weight zero, and the cells outside the component of the
        //    root would then get no pseudotime because of the short search.
        const Tensor neighbor_indptr =
            torch::arange(0, idx.numel() + 1, idx.size(1), idx.options());
        Tensor neighbor_labels;
#if defined(TENEX_WITH_CUDA)
        if (x.is_cuda()) neighbor_labels = components_cuda(neighbor_indptr, idx.reshape({-1}));
        else
#endif
            neighbor_labels = components_cpu(neighbor_indptr, idx.reshape({-1}));
        const int64_t neighbor_groups =
            (neighbor_labels == torch::arange(n, neighbor_labels.options())).sum().item<int64_t>();
        // 4. Separated components. The eigensolvers return the n_comps pairs of largest
        //    |lambda|. When every returned eigenvalue lies within 6e-4 of 1 or -1 (|lambda| at
        //    least 0.9994), further eigenvalues of that size can exist, and which of them are
        //    returned is arbitrary. A returned eigenvalue below that size shows that the result
        //    holds every eigenvalue of at least 0.9994, so their number is the number of
        //    stationary components of the graph.
        const bool separated = (evals.abs() < 0.9994f).any().item<bool>();
        const int64_t stationary = torch::logical_not(evals < 0.9994f).sum().item<int64_t>();
        std::string reason;
        if (!accurate) {
            reason = "the residuals of the eigenpairs exceed their bound";
        } else if (groups != neighbor_groups) {
            reason = "the zero weights of the short bandwidths cut the neighbor graph into " +
                     std::to_string(groups) + " connected components, where the kNN graph with "
                     "every neighbor has " + std::to_string(neighbor_groups);
        } else if (!separated) {
            reason = "every one of the " + std::to_string(n_components) +
                     " diffusion components has an eigenvalue within 6e-4 of 1 or -1, so the "
                     "components of largest magnitude are not separated from further ones";
        } else if (stationary != groups || stationary > n_dcs) {
            reason = std::to_string(stationary) + " of the " + std::to_string(n_components) +
                     " diffusion components are stationary for " + std::to_string(groups) +
                     " connected component" + (groups == 1 ? "" : "s") + " and n_dcs=" +
                     std::to_string(n_dcs) + " used components";
        }
        TORCH_CHECK_VALUE(reason.empty(),
                          "the diffusion map has no reliable result: for ", unbracketed,
                          " cells the kNN distances exceed the scale that the bandwidth search of "
                          "the connectivities reaches (64 doublings from 1, about 1.8e19), and ",
                          reason, ". Rescale the coordinates");
    }
    Tensor pseudotime;
    // (the used components in order, the pseudotime with its finite values, their maximum and the workspace of the
    // reduction)
    {
        size_t max_bytes = 0;
#if defined(TENEX_WITH_CUDA)
        if (x.is_cuda()) max_bytes = dpt_max_workspace_bytes(n, x.device());
#endif
        require_step({4 * n * n_dcs, 4 * n, 4 * n, 4, static_cast<int64_t>(std::max<size_t>(1, max_bytes))},
                     "the pseudotime");
    }
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) pseudotime = dpt_cuda(
        evals.index({Slice(0, n_dcs)}), evecs.index({Slice(), Slice(0, n_dcs)}).contiguous(),
        root, components);
    else
#endif
        pseudotime = dpt_cpu(
            evals.index({Slice(0, n_dcs)}), evecs.index({Slice(), Slice(0, n_dcs)}).contiguous(),
            root, components);
    return {pseudotime, idx, dist, std::get<1>(scanpy),
            std::get<0>(graph), std::get<1>(graph), std::get<2>(graph),
            std::get<0>(transition), std::get<1>(transition), std::get<2>(transition),
            evals, evecs};
}

}  // namespace

Tensor dpt_pipeline_native(
    const Tensor& x, int64_t root, int64_t n_neighbors,
    int64_t n_components, int64_t n_dcs, int64_t seed,
    int64_t subspace_dim, int64_t n_candidates, int64_t ddot_kernel,
    bool parallel_on_y, int64_t n_threads, int64_t chunk_size,
    int64_t sort_variant, double smooth_target, bool fused_exp,
    int64_t numba_threads, int64_t eigensolver) {
    return dpt_core(x, root, n_neighbors, n_components, n_dcs, seed,
                    subspace_dim, n_candidates, ddot_kernel, parallel_on_y,
                    n_threads, chunk_size, sort_variant, smooth_target,
                    fused_exp, numba_threads, eigensolver).pseudotime;
}

// Single-call detail outputs of dpt(return_details=True). Every device runs
// the dpt_core stages above, so CUDA uses the Arnaud replay of
// dpt_arnaud_cuda.cu (or the Lanczos solver) exactly as dpt_pipeline_native.
// The outputs are the tensors the stages produced; they leave the extension
// only after the pseudotime has been computed.
std::vector<Tensor> dpt_pipeline_details_native(
    const Tensor& x, int64_t root, int64_t n_neighbors,
    int64_t n_components, int64_t n_dcs, int64_t seed,
    int64_t subspace_dim, int64_t n_candidates, int64_t ddot_kernel,
    bool parallel_on_y, int64_t n_threads, int64_t chunk_size,
    int64_t sort_variant, double smooth_target, bool fused_exp,
    int64_t numba_threads, int64_t eigensolver) {
    DptCoreResult core = dpt_core(
        x, root, n_neighbors, n_components, n_dcs, seed, subspace_dim,
        n_candidates, ddot_kernel, parallel_on_y, n_threads, chunk_size,
        sort_variant, smooth_target, fused_exp, numba_threads, eigensolver);
    return {core.pseudotime, core.neighbor_indices, core.neighbor_distances,
            core.connectivities_indptr, core.connectivities_indices, core.connectivities_data,
            core.transitions_indptr, core.transitions_indices, core.transitions_data,
            core.eigenvalues, core.eigenvectors};
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
paga_dpt_pipeline_native(
    const Tensor& x, const Tensor& labels, int64_t n_clusters,
    int64_t root, int64_t n_neighbors, int64_t n_components,
    int64_t n_dcs, int64_t seed, int64_t subspace_dim,
    int64_t n_candidates, int64_t ddot_kernel, bool parallel_on_y,
    int64_t n_threads, int64_t chunk_size, int64_t sort_variant,
    double smooth_target, bool fused_exp, int64_t numba_threads,
    int64_t eigensolver) {
    DptCoreResult core = dpt_core(
        x, root, n_neighbors, n_components, n_dcs, seed, subspace_dim,
        n_candidates, ddot_kernel, parallel_on_y, n_threads, chunk_size,
        sort_variant, smooth_target, fused_exp, numba_threads, eigensolver);
    std::tuple<Tensor, Tensor, Tensor> paga;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) paga = paga_connectivities_cuda(
        core.neighbor_indices, core.neighbor_distances, labels, n_clusters);
    else
#endif
        paga = paga_connectivities_cpu(
            core.neighbor_indices, core.neighbor_distances, labels, n_clusters);
    return {core.pseudotime, std::get<0>(paga), std::get<1>(paga), std::get<2>(paga)};
}

std::vector<Tensor>
paga_pipeline_native(
    const Tensor& x, const Tensor& codes, int64_t n_clusters,
    int64_t root, int64_t n_neighbors, int64_t n_components,
    int64_t n_dcs, int64_t seed, int64_t subspace_dim,
    int64_t n_candidates, int64_t ddot_kernel, bool parallel_on_y,
    int64_t n_threads, int64_t chunk_size, int64_t sort_variant,
    double smooth_target, bool fused_exp, int64_t numba_threads,
    int64_t eigensolver, bool details) {
    TORCH_CHECK(codes.device() == x.device(), "cluster codes must be on the device of the cells");
    TORCH_CHECK(codes.dim() == 1 && codes.size(0) == x.size(0),
                "clusters must contain one label per cell");
    TORCH_CHECK(n_clusters >= 1, "at least one cluster is required");
    DptCoreResult core = dpt_core(
        x, root, n_neighbors, n_components, n_dcs, seed, subspace_dim,
        n_candidates, ddot_kernel, parallel_on_y, n_threads, chunk_size,
        sort_variant, smooth_target, fused_exp, numba_threads, eigensolver);
    std::tuple<Tensor, Tensor, Tensor> paga;
#if defined(TENEX_WITH_CUDA)
    if (x.is_cuda()) paga = paga_connectivities_cuda(
        core.neighbor_indices, core.neighbor_distances, codes, n_clusters);
    else
#endif
        paga = paga_connectivities_cpu(
            core.neighbor_indices, core.neighbor_distances, codes, n_clusters);
    // The cluster graph is always built: its Scanpy checks (self column, an
    // edge between two clusters) decide whether sc.tl.paga succeeds. Without
    // details only the pseudotime is returned.
    if (!details) return {core.pseudotime};
    return {core.pseudotime, std::get<0>(paga), std::get<1>(paga), std::get<2>(paga),
            core.neighbor_indices, core.neighbor_distances, core.neighbor_distances64,
            core.connectivities_indptr, core.connectivities_indices, core.connectivities_data,
            core.transitions_indptr, core.transitions_indices, core.transitions_data,
            core.eigenvalues, core.eigenvectors};
}

}  // namespace tnx_pt
