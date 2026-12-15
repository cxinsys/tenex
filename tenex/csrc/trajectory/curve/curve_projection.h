// Projection of points onto a polygonal curve, with the results of the curve projection
// that Slingshot 2.20.0 uses, and the ordering rules (stable order, NaN last).
#pragma once

#include <cstdint>

#include "../common/traj_common.h"

namespace tnx_traj::curve {

// x: n x d row-major; curve: m x d row-major. Outputs caller-allocated:
// projected n x d row-major, order n (ZERO-based permutation, sorted by key),
// lambda n, point_distance n, *dist scalar.
//
// Ordering:
// - host: std::sort of the index sequence 0..n-1 with the comparison key[a] < key[b].
//   Inside equal-key runs `order` is the order of the host standard library (validated
//   against Slingshot 2.20.0 with GCC 13); the host never returns tie_conflict.
// - CUDA: stable sort (ties by original index), which is the host order when no two keys
//   are equal. When two keys are equal, the order is recomputed on one CPU core with the
//   host form of the order of the host library sort (curve_host_order.h, depth-limit step
//   included), so every output, order included, equals the host for every key array; the
//   CUDA function does not return tie_conflict.
//
// Status: invalid_argument for negative sizes, d < 1 or null pointers; unsupported
// (fail closed) for n < 1, m < 2, a NaN, infinite or negative stretch, a
// non-finite coordinate in x or curve, a non-finite segment length, no segment of
// positive length, or a non-finite intermediate (projection numerator, squared
// distance or arc length).
//
// The host function reads the hook curve_isa (curve_leaf.h) at each call: an unknown form gives
// invalid_argument and a form that the CPU or build lacks instruction_set_unavailable, with
// the explanation in diagnostics (when given).
Status project_onto_polyline_host(const double* x, int64_t n, int64_t d,
                                  const double* curve, int64_t m, double stretch,
                                  double* projected, int64_t* order, double* lambda,
                                  double* point_distance, double* dist,
                                  Diagnostics* diagnostics = nullptr);

#if defined(TNX_TRAJ_WITH_CUDA)
// Device pointers for x, curve, projected, order, lambda, point_distance; dist is a device
// scalar. Identical bits to the host function for every output when the status is ok.
// The sequential steps (the order of tied keys, the arc lengths and the total squared
// distance) run on one CPU core with 16 n bytes of host memory (host_staging.h);
// synchronises its stream twice. Device workspace: about 64 bytes per point and, for at most
// 16 coordinates, (2 d + 2) binary32 values per segment.
// A workspace that the allocator cannot provide gives out_of_memory.
Status project_onto_polyline_cuda(const double* x, int64_t n, int64_t d,
                                  const double* curve, int64_t m, double stretch,
                                  double* projected, int64_t* order, double* lambda,
                                  double* point_distance, double* dist,
                                  cudaStream_t stream, const DeviceAllocator& allocator);

// The bytes of the one device workspace that project_onto_polyline_cuda allocates for n points, d coordinates and
// a curve of m points (its pieces and the sort buffer of the two-phase projection; a host-side size query, no
// device work).
Status projection_workspace_bytes(int64_t n, int64_t d, int64_t m, int64_t* bytes);
#endif

// Stable order of doubles: zero-based permutation, ties in increasing index, NaN last.
void stable_order_host(const double* x, int64_t n, bool decreasing, int64_t* order);

#if defined(TNX_TRAJ_WITH_CUDA)
// Device version of stable_order_host, same bits.
Status stable_order_cuda(const double* x, int64_t n, bool decreasing, int64_t* order,
                         cudaStream_t stream, const DeviceAllocator& allocator);
#endif

}  // namespace tnx_traj::curve
