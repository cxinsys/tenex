// Distance kinds, the pair status of a non-finite value and the launchers of the CUDA kernels
// of the Slingshot cluster distances and cluster graph. No torch header: geometry_cuda.cu
// includes only this header, the shared code and the CUDA runtime, so its device compile
// does not parse the torch headers (the torch-facing code is in geometry_cuda_host.cpp).
#pragma once

#include <cstdint>

#if defined(TENEX_WITH_CUDA)
#include <cuda_runtime_api.h>
#endif

#include "cluster_graph.h"

namespace tnx_pt::slingshot_geometry {

// Distance method of one call of cluster_distances.
enum DistanceKind : int64_t {
    kDistanceReference = 0,     // reference covariance solve
    kDistanceRegularized = 1,   // regularized policy
    kDistanceSimple = 2,        // Euclidean distance of the centers, finite results required
    kDistanceSimpleUnchecked = 3,   // Euclidean distance of the centers, no check
};

inline bool simple_kind(DistanceKind kind) {
    return kind == kDistanceSimple || kind == kDistanceSimpleUnchecked;
}

// Status of a pair beyond the solve: a non-finite simple or regularized distance.
constexpr int32_t kPairNonfiniteValue = 11;

#if defined(TENEX_WITH_CUDA)
// Threads of a block of the pair and gain kernels.
constexpr int kPairThreads = 64;

// Launchers (geometry_cuda.cu): each enqueues its kernel on the stream and returns the
// launch error (cudaGetLastError).
cudaError_t launch_pair_distances(cudaStream_t stream, const double* centers,
                                  const double* covariance, const int64_t* counts, int64_t k,
                                  int64_t d, bool full, int64_t kind, int64_t first_pair,
                                  int64_t pair_count, unsigned char* workspace, int64_t stride,
                                  double* raw, double* reciprocal, uint8_t* regularized,
                                  int32_t* status);
cudaError_t launch_floor(cudaStream_t stream, int64_t k, const double* raw, double* floored);
cudaError_t launch_graph_tree(cudaStream_t stream, const GraphArguments& arguments,
                              const double* raw, const double* floored, unsigned char* workspace,
                              GraphControl* control, GraphScalars* scalars,
                              const GraphOutput& out);
cudaError_t launch_graph_gains(cudaStream_t stream, int64_t k, int64_t first_edge,
                               int64_t edge_count, unsigned char* workspace,
                               unsigned char* prim_workspace, int64_t prim_stride,
                               const GraphControl* control);
cudaError_t launch_graph_lineages(cudaStream_t stream, const GraphArguments& arguments,
                                  const double* floored, unsigned char* workspace,
                                  GraphControl* control, const GraphScalars* scalars,
                                  const GraphOutput& out);
cudaError_t launch_linspace(cudaStream_t stream, const double* from_value,
                            const double* to_value, int64_t count, double* output);
// The local memory that the launches of a step can reserve on the current device outside the PyTorch
// allocator (the local bytes of the largest frame for every thread that can be resident at once): the pair
// distances and their floor, or the edge gains and the lineages of the cluster graph. A plan of the
// workspaces of the step leaves it free.
int64_t pair_launch_local_bytes();
int64_t graph_launch_local_bytes();
#endif

}  // namespace tnx_pt::slingshot_geometry
