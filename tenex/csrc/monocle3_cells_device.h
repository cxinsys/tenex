// The UMAP step and the cell clusters of the Monocle 3 pathway with the stages over every cell on a CUDA device
// (monocle3_cells_device.cpp): the main results of the exact path (monocle3_cells/), not its bits.
//
//   - the exact angular nearest neighbors on the GPU (the distances of the Annoy index of the exact path, so the
//     lists equal the exact path wherever its index found the nearest cells);
//   - the membership strengths, the fuzzy graph and its edges on the host (the functions of the exact path);
//   - the spectral start from a Lanczos method on the GPU (the eigenvectors of the same matrix; the host solver of
//     the exact path when the device cannot hold the matrix or the method does not converge), the principal-
//     component start of a disconnected graph on the host;
//   - the layout and the placement by a deterministic parallel gradient descent on the GPU
//     (monocle3_cells_cuda.h);
//   - the neighbor graph of the clusters from the Annoy index of the exact path searched on the GPU (the
//     neighbors of the exact path), the Leiden communities and the partitions on the host (exact for that graph).
//
// The generator state after the step is that of the exact path (the seed and the uniforms of the placement), so
// learn_graph starts from the same state.
#pragma once

#if defined(TENEX_WITH_CUDA)
#include <c10/core/Device.h>

#include "trajectory/monocle3_cells/cell_clusters.h"
#include "trajectory/monocle3_cells/reduce_dimension.h"

namespace tnx_pt::mcells_device {

tnx_traj::Status reduce_dimension(c10::DeviceIndex device, const double* X, int64_t n, int64_t d,
                                  const tnx_traj::mcells::ReduceSettings& settings,
                                  tnx_traj::mcells::ReduceResult* out, tnx_traj::Diagnostics* diagnostics);

// exact_neighbors: the exact nearest cells by the binary32 distances of the index on the GPU instead of the search of
// the index (no index to build).
tnx_traj::Status cluster_cells(c10::DeviceIndex device, const double* coords, int64_t n,
                               const tnx_traj::mcells::ClusterSettings& settings, bool exact_neighbors,
                               tnx_traj::mcells::ClusterResult* out, tnx_traj::Diagnostics* diagnostics);

}  // namespace tnx_pt::mcells_device
#endif
