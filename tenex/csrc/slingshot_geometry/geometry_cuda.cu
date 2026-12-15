// CUDA kernels of the Slingshot cluster distances and cluster graph with the shared code of
// reference_solve.h and cluster_graph.h: one thread per cluster pair for the distances,
// single-thread kernels for the floor and the graph phases and one thread per tree edge for
// the edge gains, and their launchers. No torch header is included (the device compile then
// does not parse them); the torch-facing code is in geometry_cuda_host.cpp. Build with
// --fmad=false and without fast-math.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "cluster_graph.h"
#include "geometry_kernels.h"
#include "reference_solve.h"
#include "kernel_stack.h"

namespace tnx_pt::slingshot_geometry {
namespace {

// Pair p = i (i - 1) / 2 + j, j < i (the order of the host loop).
__device__ void pair_of(int64_t p, int64_t* i, int64_t* j) {
    int64_t row = static_cast<int64_t>((1.0 + sqrt(1.0 + 8.0 * static_cast<double>(p))) / 2.0);
    while (row * (row - 1) / 2 > p) --row;
    while ((row + 1) * row / 2 <= p) ++row;
    *i = row;
    *j = p - row * (row - 1) / 2;
}

__global__ void pair_distance_kernel(const double* __restrict__ centers,
                                     const double* __restrict__ covariance,
                                     const int64_t* __restrict__ counts, int64_t k, int64_t d,
                                     bool full, int64_t kind, int64_t first_pair,
                                     int64_t pair_count, unsigned char* workspace,
                                     int64_t stride, double* raw, double* reciprocal,
                                     uint8_t* regularized, int32_t* status) {
    const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (t >= pair_count) return;
    const int64_t p = first_pair + t;
    int64_t i = 0, j = 0;
    pair_of(p, &i, &j);
    double value = 0.0;
    int32_t code = kPairOk;
    int32_t detail = 0;
    if (kind == kDistanceSimple || kind == kDistanceSimpleUnchecked) {
        value = simple_distance(d, centers + i * d, centers + j * d);
        if (kind == kDistanceSimple && !sg_isfinite(value)) code = kPairNonfiniteValue;
    } else {
        double* delta = nullptr;
        const PairWork w = bind_pair_work(workspace + t * stride, d, &delta);
        for (int64_t row = 0; row < d; ++row) {
            delta[row] = d_sub(centers[i * d + row], centers[j * d + row]);
            for (int64_t column = 0; column < d; ++column)
                w.factor[column * d + row] = d_add(covariance[(i * d + row) * d + column],
                                                   covariance[(j * d + row) * d + column]);
        }
        if (kind == kDistanceReference) {
            double rcond = 0.0;
            code = reference_pair_solve(d, delta, w, &rcond, &value, &detail);
            reciprocal[i * k + j] = rcond;
            reciprocal[j * k + i] = rcond;
        } else {
            const int64_t left = counts[i] - 1 > 0 ? counts[i] - 1 : 0;
            const int64_t right = counts[j] - 1 > 0 ? counts[j] - 1 : 0;
            bool flagged = false;
            code = regularized_pair_solve(d, delta, w, full, left + right, &value, &flagged,
                                          &detail);
            regularized[i * k + j] = flagged ? 1 : 0;
            regularized[j * k + i] = flagged ? 1 : 0;
        }
    }
    raw[i * k + j] = value;
    raw[j * k + i] = value;
    status[2 * p] = code;
    status[2 * p + 1] = detail;
}

__global__ void floor_kernel(int64_t k, const double* raw, double* floored) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    floor_distances(k, raw, floored);
}

__global__ void graph_tree_kernel(GraphArguments arguments, const double* raw,
                                  const double* floored, unsigned char* workspace,
                                  GraphControl* control, GraphScalars* scalars, GraphOutput out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    GraphWork w = bind_graph_work(workspace, arguments.k, graph_end_pair_capacity(arguments));
    w.stop_flag = arguments.stop_flag;
    graph_phase_tree(arguments, raw, floored, w, *control, *scalars, out);
}

__global__ void graph_gain_kernel(int64_t k, int64_t first_edge, int64_t edge_count,
                                  unsigned char* workspace, unsigned char* prim_workspace,
                                  int64_t prim_stride, const GraphControl* control) {
    const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (t >= edge_count) return;
    const GraphWork w = bind_graph_work(workspace, k);
    const PrimWork prim = bind_prim_work(prim_workspace + t * prim_stride, k + 1);
    graph_phase_gain(first_edge + t, k, w, *control, prim);
}

__global__ void graph_lineage_kernel(GraphArguments arguments, const double* floored,
                                     unsigned char* workspace, GraphControl* control,
                                     const GraphScalars* scalars, GraphOutput out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    GraphWork w = bind_graph_work(workspace, arguments.k);
    graph_phase_lineages(arguments, floored, w, *control, *scalars, out);
}

__global__ void linspace_kernel(const double* from_value, const double* to_value, int64_t count,
                                double* output) {
    const int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (index >= count) return;
    const double from = *from_value;
    const double to = *to_value;
    if (index == 0) {
        output[index] = from;
        return;
    }
    if (index == count - 1) {
        output[index] = to;
        return;
    }
    const double step = d_div(d_sub(to, from), static_cast<double>(count - 1));
    output[index] = d_add(from, d_mul(static_cast<double>(index), step));
}

unsigned grid_for(int64_t n, int threads) {
    return static_cast<unsigned>(std::max<int64_t>(1, (n + threads - 1) / threads));
}

}  // namespace

cudaError_t launch_pair_distances(cudaStream_t stream, const double* centers,
                                  const double* covariance, const int64_t* counts, int64_t k,
                                  int64_t d, bool full, int64_t kind, int64_t first_pair,
                                  int64_t pair_count, unsigned char* workspace, int64_t stride,
                                  double* raw, double* reciprocal, uint8_t* regularized,
                                  int32_t* status) {
    tenex_stack::note_launch(tenex_stack::groups::kSlingshotGeometry);
    pair_distance_kernel<<<grid_for(pair_count, kPairThreads), kPairThreads, 0, stream>>>(
        centers, covariance, counts, k, d, full, kind, first_pair, pair_count, workspace, stride,
        raw, reciprocal, regularized, status);
    return cudaGetLastError();
}

cudaError_t launch_floor(cudaStream_t stream, int64_t k, const double* raw, double* floored) {
    floor_kernel<<<1, 1, 0, stream>>>(k, raw, floored);
    return cudaGetLastError();
}

cudaError_t launch_graph_tree(cudaStream_t stream, const GraphArguments& arguments,
                              const double* raw, const double* floored, unsigned char* workspace,
                              GraphControl* control, GraphScalars* scalars,
                              const GraphOutput& out) {
    graph_tree_kernel<<<1, 1, 0, stream>>>(arguments, raw, floored, workspace, control, scalars,
                                           out);
    return cudaGetLastError();
}

cudaError_t launch_graph_gains(cudaStream_t stream, int64_t k, int64_t first_edge,
                               int64_t edge_count, unsigned char* workspace,
                               unsigned char* prim_workspace, int64_t prim_stride,
                               const GraphControl* control) {
    graph_gain_kernel<<<grid_for(edge_count, kPairThreads), kPairThreads, 0, stream>>>(
        k, first_edge, edge_count, workspace, prim_workspace, prim_stride, control);
    return cudaGetLastError();
}

cudaError_t launch_graph_lineages(cudaStream_t stream, const GraphArguments& arguments,
                                  const double* floored, unsigned char* workspace,
                                  GraphControl* control, const GraphScalars* scalars,
                                  const GraphOutput& out) {
    graph_lineage_kernel<<<1, 1, 0, stream>>>(arguments, floored, workspace, control, scalars,
                                              out);
    return cudaGetLastError();
}

cudaError_t launch_linspace(cudaStream_t stream, const double* from_value,
                            const double* to_value, int64_t count, double* output) {
    linspace_kernel<<<grid_for(count, 256), 256, 0, stream>>>(from_value, to_value, count, output);
    return cudaGetLastError();
}

namespace {
// The local memory that a launch of `kernel` may still reserve on the current device: the growth of the stack
// reservation when its frame exceeds the stack limit (tenex_stack::stack_growth_bytes; 0 once the limit holds it, or
// when the attributes cannot be read).
int64_t local_bytes(const void* kernel) {
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return static_cast<int64_t>(tenex_stack::stack_growth_bytes(attributes.localSizeBytes));
}
}  // namespace

int64_t pair_launch_local_bytes() {
    return std::max(local_bytes(reinterpret_cast<const void*>(&pair_distance_kernel)),
                    local_bytes(reinterpret_cast<const void*>(&floor_kernel)));
}

int64_t graph_launch_local_bytes() {
    return std::max(local_bytes(reinterpret_cast<const void*>(&graph_gain_kernel)),
                    local_bytes(reinterpret_cast<const void*>(&graph_lineage_kernel)));
}

// (the kernels of this module, whose stack growth the plans of the pseudotime extension count: kernel_stack.h; that
// of the pair distances, 6,256 bytes with the code of sm_75 to sm_89, only in the stages that launch it,
// kernel_stack_stage.h)
TENEX_KERNEL_STACK_MODULE(floor_kernel);
TENEX_KERNEL_STACK_GROUP(pair_distance_kernel, tenex_stack::groups::kSlingshotGeometry);

}  // namespace tnx_pt::slingshot_geometry
