// Cluster distances and cluster graph of the Slingshot path on the CPU and on CUDA. Both
// devices evaluate the shared code of reference_solve.h and cluster_graph.h, so both give
// the same bits; on CUDA every number stays on the device and the host reads back only
// integer status codes and the lineage cluster indices.
#pragma once

#include "../torch_bindings.h"

#include <cstdint>
#include <string>
#include <vector>

#include "cluster_graph.h"
#include "geometry_kernels.h"
#include "reference_solve.h"

namespace tnx_pt::slingshot_geometry {

// Wording of the error messages of the hard-label or the dense-membership path.
enum DistanceWording : int64_t { kWordingHard = 0, kWordingSoft = 1 };

struct DistanceResult {
    torch::Tensor raw;           // K x K float64
    torch::Tensor floored;       // K x K float64
    torch::Tensor reciprocal;    // K x K float64 (NaN where not computed)
    torch::Tensor regularized;   // K x K bool
};

// Raises the error of a failed pair (status of reference_solve.h). rcond is used only by
// the message of kPairBelowEpsilon.
inline void raise_pair_status(int32_t status, int32_t detail, double rcond, bool cuda,
                              DistanceWording wording) {
    switch (status) {
        case kPairOk: return;
        case kPairNonfiniteCovariance:
            TORCH_CHECK(false,
                        "Slingshot reference covariance contains nonfinite values: a cluster has fewer than two "
                        "observed cells (its covariance is not defined), or the coordinates are so large that the "
                        "covariance overflows the binary64 range (rescale the coordinates)");
        case kPairNonfiniteCenters:
            TORCH_CHECK(false, "Slingshot cluster centers must be finite");
        case kPairExactlySingular:
            TORCH_CHECK(false, "Slingshot reference covariance has a zero pivot in row ",
                        detail, " of its LU factorization");
        case kPairConditionFailed:
            TORCH_CHECK(false, "Slingshot reference LAPACK dgecon failed with info=", detail);
        case kPairNonfiniteCondition:
            TORCH_CHECK(false,
                        "Slingshot reference covariance has a nonfinite reciprocal "
                        "condition number");
        case kPairBelowEpsilon:
            if (cuda && wording == kWordingSoft)
                TORCH_CHECK(false, "Slingshot soft covariance is numerically singular");
            TORCH_CHECK(false,
                        "Slingshot reference covariance is numerically singular (rcond = ",
                        rcond, " < DBL_EPSILON)");
        case kPairNonfiniteDistance:
            TORCH_CHECK(false,
                        "Slingshot reference covariance produced a nonfinite scaled distance");
        case kPairRegularizedSingular:
            TORCH_CHECK(false,
                        "Slingshot regularized covariance solve failed: the regularized "
                        "covariance has a zero pivot in row ",
                        detail, " of its LU factorization");
        case kPairInvalidQuadratic:
            TORCH_CHECK(false,
                        "Slingshot regularized covariance produced an invalid quadratic form");
        case kPairNonfiniteValue:
            TORCH_CHECK(false, "Slingshot cluster distance solve produced a nonfinite value");
        default:
            TORCH_CHECK(false, "Slingshot cluster distances: internal status ", status);
    }
}

// Message text of a graph failure.
inline const char* graph_message_text(int64_t message) {
    switch (message) {
        case kGraphMessageInvalidArguments: return "invalid arguments";
        case kGraphMessageFiniteNonNegative:
            return "distance entries must be finite and non-negative";
        case kGraphMessageEndpointRange: return "endpoint out of range";
        case kGraphMessageNoSolvableTree:
            return "no cluster tree has every requested end cluster as a leaf. Request "
                   "fewer end clusters";
        case kGraphMessageNoPositive: return "no positive distance";
        case kGraphMessageNaN:
            return "cluster weight matrix contains NaN. Give a finite weight for every "
                   "cluster pair (0 means no edge)";
        case kGraphMessageNoEdges:
            return "cluster weight matrix has no non-zero entry, so the cluster graph has "
                   "no edge to build a tree from";
        case kGraphMessageOmegaRange: return "omega outside the supported range";
        case kGraphMessageNonfiniteWeight: return "non-finite tree weight";
        case kGraphMessageStartRange: return "start cluster out of range";
        case kGraphMessageEndRange: return "end cluster out of range";
        case kGraphMessageOmegaMode: return "omega_mode must be 0, 1 or 2";
        case kGraphMessageOmegaNaN: return "NaN omega is outside the scope";
        case kGraphMessageOmegaNegative:
            return "outgroup distance omega is negative. Pass a value >= 0";
        case kGraphMessageOmegaInfinite: return "infinite omega is outside the scope";
        case kGraphMessageOmegaScale: return "omega_scale must be finite";
        case kGraphMessageStopped: return "stopped by the caller";
        default: return "";
    }
}

// Result of one graph run.
struct GraphRun {
    GraphControl control{};
    torch::Tensor topology;      // K x K float64
    torch::Tensor edges;         // m x 2 int64
    torch::Tensor gains;         // m float64
    torch::Tensor components;    // K int64
    torch::Tensor paths;         // L x max_length int64 (-1 padded)
    torch::Tensor lengths;       // L int64
    std::vector<std::vector<int64_t>> lineages;   // host copy of the cluster indices
};

// Host evaluation (CPU tensors in, CPU tensors out).
DistanceResult cluster_distances_host(const torch::Tensor& centers, const torch::Tensor& covariance,
                                      const torch::Tensor& counts, bool full, DistanceKind kind,
                                      DistanceWording wording);
// stop_requested (optional) is asked from time to time during the pairing of the end clusters,
// on the calling thread. When it returns true the run ends with the message
// kGraphMessageStopped in its control block.
GraphRun cluster_graph_host(const torch::Tensor& raw, const torch::Tensor& floored,
                            const GraphArguments& arguments, bool (*stop_requested)() = nullptr);

#if defined(TENEX_WITH_CUDA)
// CUDA evaluation (tensors on one CUDA device). Raises the error of the first failed pair
// in the pair order of the host loop.
DistanceResult cluster_distances_cuda(const torch::Tensor& centers,
                                      const torch::Tensor& covariance,
                                      const torch::Tensor& counts, bool full, DistanceKind kind,
                                      DistanceWording wording);
// When end clusters may be paired, the calling thread waits for the graph kernels and asks
// stop_requested (optional) from time to time. When it returns true, the device ends the
// pairing at its next question and the run ends with the message kGraphMessageStopped.
GraphRun cluster_graph_cuda(const torch::Tensor& raw, const torch::Tensor& floored,
                            const GraphArguments& arguments, bool (*stop_requested)() = nullptr);
// Regular grid of `count` values from *from to *to (0-dim float64 tensors on the device),
// with the operations of the host grid.
torch::Tensor reference_linspace_device(const torch::Tensor& from, const torch::Tensor& to,
                                        int64_t count);
#endif

}  // namespace tnx_pt::slingshot_geometry
