// Torch-facing code of the CUDA cluster distances and cluster graph of the Slingshot path:
// argument checks, tensors, and the integer status read back to the host; the kernels and
// their launchers are in geometry_cuda.cu, whose device compile then does not parse the torch
// headers. Every number stays on the device; the host reads back only the integer status of
// the pairs, the integer control block of the graph and the lineage cluster indices (and, to
// word one error message, the reciprocal condition number of the failed pair). Compiled only
// in the CUDA build (TENEX_WITH_CUDA).
#if defined(TENEX_WITH_CUDA)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <thread>
#include <vector>

#include "geometry.h"
#include "../pseudotime_memory.h"
#include "../slingshot_plan_report.h"

namespace tnx_pt::slingshot_geometry {

namespace {
// Device bytes that a workspace on the device of `tensor` can take now (tnx_pt::memory::device_room:
// the free memory within the memory fraction of the process and the cached memory of PyTorch that
// holds no tensor, beside the `local` bytes that the launches reserve on the device), less `held`, the
// bytes that the call still allocates while the workspace lives.
int64_t available_device_bytes(const torch::Tensor& tensor, int64_t held, int64_t local) {
    return std::max<int64_t>(0, memory::device_room(tensor.device().index(), local) - held);
}
}  // namespace

DistanceResult cluster_distances_cuda(const torch::Tensor& centers_input,
                                      const torch::Tensor& covariance_input,
                                      const torch::Tensor& counts_input, bool full,
                                      DistanceKind kind, DistanceWording wording) {
    // (the pair distance kernel, whose stack frame exceeds the default stack limit; kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(tenex_stack::groups::kSlingshotGeometry);
    TORCH_CHECK(centers_input.is_cuda(), "Slingshot cluster distances: CUDA centers expected");
    const c10::cuda::CUDAGuard guard(centers_input.device());
    const torch::Tensor centers = centers_input.to(torch::kFloat64).contiguous();
    const int64_t k = centers.size(0);
    const int64_t d = centers.size(1);
    torch::Tensor covariance;
    if (!simple_kind(kind)) {
        covariance = covariance_input.to(centers.device(), torch::kFloat64).contiguous();
        TORCH_CHECK(covariance.dim() == 3 && covariance.size(0) == k && covariance.size(1) == d &&
                        covariance.size(2) == d,
                    "Slingshot cluster distances: covariance must be K x d x d");
    }
    torch::Tensor counts;
    if (kind == kDistanceRegularized)
        counts = counts_input.to(centers.device(), torch::kInt64).contiguous();
    const auto real = centers.options();
    {
        // The least unit, refused before any of it is made when the device cannot hold it with the stack of the pair
        // distance kernel (memory::require_blocks_room): the distances, their reciprocal condition numbers, the flags
        // of the regularized pairs, the status of the pairs, the workspace of one pair, the floored distances and the
        // flags as booleans.
        const int64_t pairs = k * (k - 1) / 2;
        memory::require_blocks_room(
            "Slingshot: the cluster distances of " + std::to_string(k) + " clusters",
            {8 * k * k, 8 * k * k, k * k, 8 * std::max<int64_t>(pairs, 1),
             std::max<int64_t>(simple_kind(kind) ? 0 : pair_work_bytes(d), 64), 8 * k * k, k * k},
            centers.device().index(), "", ". Use a device with more memory or device='cpu'");
    }
    torch::Tensor raw = torch::zeros({k, k}, real);
    torch::Tensor reciprocal = torch::full({k, k}, std::numeric_limits<double>::quiet_NaN(), real);
    torch::Tensor regularized = torch::zeros({k, k}, real.dtype(torch::kUInt8));
    const int64_t pairs = k * (k - 1) / 2;
    torch::Tensor status = torch::zeros({std::max<int64_t>(pairs, 1), 2},
                                        real.dtype(torch::kInt32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (pairs > 0) {
        const int64_t stride = simple_kind(kind) ? 0 : pair_work_bytes(d);
        // While the workspace lives the call still allocates the floored distances (K x K float64)
        // and their flags as booleans (K x K bytes), in the segments that the allocator takes for them,
        // and its launches reserve their local memory.
        const int64_t held = memory::allocator_bytes({8 * k * k, k * k});
        // (the workspace is one block of per_launch x stride bytes, in a segment of the allocator)
        const int64_t per_launch =
            stride == 0 ? pairs
                        : memory::segment_items(pairs, stride, 1,
                                                available_device_bytes(centers, held, pair_launch_local_bytes()));
        // (the report of the plans, slingshot_plan_report.h)
        slingshot_plan::record(slingshot_plan::report().cluster_distances, pairs, per_launch);
        torch::Tensor workspace =
            torch::empty({std::max<int64_t>(per_launch * stride, 64)}, real.dtype(torch::kUInt8));
        for (int64_t first = 0; first < pairs; first += per_launch) {
            const int64_t count = std::min<int64_t>(per_launch, pairs - first);
            C10_CUDA_CHECK(launch_pair_distances(
                stream, centers.data_ptr<double>(),
                simple_kind(kind) ? nullptr : covariance.data_ptr<double>(),
                kind == kDistanceRegularized ? counts.data_ptr<int64_t>() : nullptr, k, d, full,
                kind, first, count, workspace.data_ptr<uint8_t>(), stride,
                raw.data_ptr<double>(), reciprocal.data_ptr<double>(),
                regularized.data_ptr<uint8_t>(), status.data_ptr<int32_t>()));
        }
    }
    torch::Tensor floored = torch::empty({k, k}, real);
    C10_CUDA_CHECK(launch_floor(stream, k, raw.data_ptr<double>(), floored.data_ptr<double>()));
    if (pairs > 0) {
        // Integer status of every pair; the first failure in pair order raises.
        const torch::Tensor host_status = status.to(torch::kCPU);
        const int32_t* codes = host_status.data_ptr<int32_t>();
        for (int64_t p = 0; p < pairs; ++p) {
            if (codes[2 * p] == kPairOk) continue;
            double rcond = std::numeric_limits<double>::quiet_NaN();
            if (codes[2 * p] == kPairBelowEpsilon) {
                int64_t i = 1;
                while ((i + 1) * i / 2 <= p) ++i;
                const int64_t j = p - i * (i - 1) / 2;
                // Error path only: the value is copied for the message text.
                rcond = reciprocal.index({i, j}).item<double>();
            }
            raise_pair_status(codes[2 * p], codes[2 * p + 1], rcond, true, wording);
        }
    }
    return {raw, floored, reciprocal, regularized.to(torch::kBool)};
}

namespace {

// One int32 flag in page-locked host memory that the device reads (mapped memory).
class StopFlag {
public:
    StopFlag() {
        void* host = nullptr;
        if (cudaHostAlloc(&host, sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        void* device = nullptr;
        if (cudaHostGetDevicePointer(&device, host, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFreeHost(host);
            return;
        }
        host_ = static_cast<volatile int32_t*>(host);
        device_ = static_cast<const volatile int32_t*>(device);
        *host_ = 0;
    }
    ~StopFlag() {
        if (host_ != nullptr) cudaFreeHost(const_cast<int32_t*>(host_));
    }
    StopFlag(const StopFlag&) = delete;
    StopFlag& operator=(const StopFlag&) = delete;
    const volatile int32_t* device() const { return device_; }
    void raise() { *host_ = 1; }

private:
    volatile int32_t* host_ = nullptr;
    const volatile int32_t* device_ = nullptr;
};

}  // namespace

GraphRun cluster_graph_cuda(const torch::Tensor& raw_input, const torch::Tensor& floored_input,
                            const GraphArguments& host_arguments, bool (*stop_requested)()) {
    TORCH_CHECK(raw_input.is_cuda(), "Slingshot cluster graph: CUDA distances expected");
    const c10::cuda::CUDAGuard guard(raw_input.device());
    const torch::Tensor raw = raw_input.to(torch::kFloat64).contiguous();
    const torch::Tensor floored = floored_input.to(raw.device(), torch::kFloat64).contiguous();
    const int64_t k = host_arguments.k;
    TORCH_CHECK(raw.dim() == 2 && raw.size(0) == k && raw.size(1) == k &&
                    floored.sizes() == raw.sizes(),
                "Slingshot cluster graph: distance matrices must be K x K");
    const auto real = raw.options();
    const auto integer = raw.options().dtype(torch::kInt64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // Cluster indices of the start and end clusters (host integers) on the device.
    std::vector<int64_t> indices(host_arguments.starts, host_arguments.starts + host_arguments.start_count);
    indices.insert(indices.end(), host_arguments.ends, host_arguments.ends + host_arguments.end_count);
    torch::Tensor index_tensor = torch::empty({std::max<int64_t>(1, indices.size())}, integer);
    if (!indices.empty())
        index_tensor.narrow(0, 0, static_cast<int64_t>(indices.size()))
            .copy_(torch::from_blob(indices.data(), {static_cast<int64_t>(indices.size())},
                                    torch::TensorOptions().dtype(torch::kInt64)));
    GraphArguments arguments = host_arguments;
    arguments.starts = index_tensor.data_ptr<int64_t>();
    arguments.ends = index_tensor.data_ptr<int64_t>() + host_arguments.start_count;
    // The pairing of the end clusters reads a stop flag in host memory.
    const int64_t end_pairs = graph_end_pair_capacity(arguments);
    std::optional<StopFlag> stop_flag;
    if (end_pairs > 0 && stop_requested != nullptr) {
        stop_flag.emplace();
        arguments.stop_flag = stop_flag->device();
    }

    GraphRun run;
    run.topology = torch::empty({k, k}, real);
    torch::Tensor edges = torch::empty({std::max<int64_t>(k - 1, 1), 2}, integer);
    torch::Tensor gains = torch::empty({std::max<int64_t>(k - 1, 1)}, real);
    run.components = torch::empty({k}, integer);
    torch::Tensor paths = torch::empty({k, k}, integer);
    torch::Tensor lengths = torch::empty({k}, integer);
    GraphOutput out{run.topology.data_ptr<double>(), edges.data_ptr<int64_t>(),
                    gains.data_ptr<double>(), run.components.data_ptr<int64_t>(),
                    paths.data_ptr<int64_t>(), lengths.data_ptr<int64_t>()};
    const GraphLayout layout = graph_layout(k, end_pairs);
    torch::Tensor workspace = torch::empty({layout.bytes}, real.dtype(torch::kUInt8));
    // Control block (integers) and scalars (doubles, device only) in separate buffers.
    torch::Tensor control = torch::zeros(
        {static_cast<int64_t>(sizeof(GraphControl) / sizeof(int64_t))}, integer);
    torch::Tensor scalars = torch::zeros(
        {static_cast<int64_t>(sizeof(GraphScalars) / sizeof(double))}, real);
    auto* control_ptr = reinterpret_cast<GraphControl*>(control.data_ptr<int64_t>());
    auto* scalars_ptr = reinterpret_cast<GraphScalars*>(scalars.data_ptr<double>());
    // (planned before the first launch: the plan reads the stack frames of the kernels of the extension, and loading a
    // kernel of another module waits for the kernels that run, here the pairing of the end clusters, which takes
    // minutes and stops only at the flag that the polling below raises)
    // One thread per tree edge (at most K edges with the outgroup vertex), in one launch when
    // the Prim workspaces of all of them fit the available device memory, else in launches of
    // as many as fit.
    const int64_t max_edges = k;
    const int64_t prim_stride = align64(prim_work_bytes(k + 1));
    // While the workspaces live the call still copies out the lineage paths (at most K x K int64),
    // the edges, gains and lengths (4 K values), in the segments that the allocator takes for them,
    // and its launches reserve their local memory.
    const int64_t held = memory::allocator_bytes({8 * k * k, 16 * k, 8 * k, 8 * k});
    // (the workspace is one block of per_launch x prim_stride bytes, in a segment of the allocator)
    const int64_t per_launch = memory::segment_items(max_edges, prim_stride, 1,
                                                     available_device_bytes(raw, held, graph_launch_local_bytes()));
    // (the report of the plans, slingshot_plan_report.h)
    slingshot_plan::record(slingshot_plan::report().tree_gains, max_edges, per_launch);
    torch::Tensor prim_workspace =
        torch::empty({per_launch * prim_stride}, real.dtype(torch::kUInt8));
    C10_CUDA_CHECK(launch_graph_tree(stream, arguments, raw.data_ptr<double>(),
                                     floored.data_ptr<double>(), workspace.data_ptr<uint8_t>(),
                                     control_ptr, scalars_ptr, out));
    for (int64_t first = 0; first < max_edges; first += per_launch) {
        const int64_t count = std::min<int64_t>(per_launch, max_edges - first);
        C10_CUDA_CHECK(launch_graph_gains(stream, k, first, count, workspace.data_ptr<uint8_t>(),
                                          prim_workspace.data_ptr<uint8_t>(), prim_stride,
                                          control_ptr));
    }
    C10_CUDA_CHECK(launch_graph_lineages(stream, arguments, floored.data_ptr<double>(),
                                         workspace.data_ptr<uint8_t>(), control_ptr, scalars_ptr,
                                         out));
    // While the kernels run, the calling thread asks whether to stop and passes a stop on to
    // the device. A stop that the device no longer sees still ends the run.
    bool stopped = false;
    if (arguments.stop_flag != nullptr) {
        for (;;) {
            const cudaError_t state = cudaStreamQuery(stream);
            if (state == cudaSuccess) break;
            if (state != cudaErrorNotReady) C10_CUDA_CHECK(state);
            if (!stopped && stop_requested()) {
                stop_flag->raise();
                stopped = true;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    }
    // Integer control block; then the lineage cluster indices (integers).
    const torch::Tensor host_control = control.to(torch::kCPU);
    std::memcpy(&run.control, host_control.data_ptr<int64_t>(), sizeof(GraphControl));
    if (stopped) {
        run.control.status = kStatusInvalid;
        run.control.message = kGraphMessageStopped;
    }
    if (run.control.status != 0) return run;
    const GraphControl& c = run.control;
    run.edges = edges.narrow(0, 0, c.edge_count).contiguous();
    run.gains = gains.narrow(0, 0, c.edge_count).contiguous();
    run.paths = paths.narrow(0, 0, c.lineage_count).narrow(1, 0, c.max_length).contiguous();
    run.lengths = lengths.narrow(0, 0, c.lineage_count).contiguous();
    const torch::Tensor host_paths = run.paths.to(torch::kCPU);
    const torch::Tensor host_lengths = run.lengths.to(torch::kCPU);
    const int64_t* path_values = host_paths.data_ptr<int64_t>();
    const int64_t* length_values = host_lengths.data_ptr<int64_t>();
    run.lineages.resize(static_cast<size_t>(c.lineage_count));
    for (int64_t l = 0; l < c.lineage_count; ++l)
        run.lineages[l].assign(path_values + l * c.max_length,
                               path_values + l * c.max_length + length_values[l]);
    return run;
}

torch::Tensor reference_linspace_device(const torch::Tensor& from, const torch::Tensor& to,
                                        int64_t count) {
    TORCH_CHECK(from.is_cuda() && to.is_cuda() && from.numel() == 1 && to.numel() == 1 &&
                    from.scalar_type() == torch::kFloat64 && to.scalar_type() == torch::kFloat64,
                "Slingshot reference linspace: 0-dim CUDA float64 bounds expected");
    const c10::cuda::CUDAGuard guard(from.device());
    TORCH_CHECK(count >= 1 && torch::logical_and(torch::isfinite(from), torch::isfinite(to))
                                  .item<bool>(),
                "invalid Slingshot reference linspace arguments");
    const torch::Tensor first = from.contiguous();
    const torch::Tensor last = to.to(from.device()).contiguous();
    torch::Tensor output = torch::empty({count}, from.options());
    C10_CUDA_CHECK(launch_linspace(at::cuda::getCurrentCUDAStream(), first.data_ptr<double>(),
                                   last.data_ptr<double>(), count, output.data_ptr<double>()));
    return output;
}

}  // namespace tnx_pt::slingshot_geometry
#endif  // TENEX_WITH_CUDA
