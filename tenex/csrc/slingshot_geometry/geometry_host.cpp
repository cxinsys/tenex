// Host evaluation of the Slingshot cluster distances and cluster graph with the shared
// code of reference_solve.h and cluster_graph.h (the CPU path). Compile with
// -ffp-contract=off and without fast-math.
#include "geometry.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace tnx_pt::slingshot_geometry {
namespace {

// 64-byte aligned host buffer (the shared code expects 64-byte aligned array bases).
struct AlignedBuffer {
    unsigned char* data = nullptr;
    explicit AlignedBuffer(int64_t bytes) {
        const size_t size = static_cast<size_t>(((bytes > 0 ? bytes : 1) + 63) / 64 * 64);
#if defined(_WIN32)
        data = static_cast<unsigned char*>(_aligned_malloc(size, 64));
#else
        data = static_cast<unsigned char*>(std::aligned_alloc(64, size));
#endif
        TORCH_CHECK(data != nullptr, "Slingshot geometry: host workspace allocation failed");
        std::memset(data, 0, size);
    }
#if defined(_WIN32)
    ~AlignedBuffer() { _aligned_free(data); }
#else
    ~AlignedBuffer() { std::free(data); }
#endif
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
};

}  // namespace

DistanceResult cluster_distances_host(const torch::Tensor& centers_input,
                                      const torch::Tensor& covariance_input,
                                      const torch::Tensor& counts_input, bool full,
                                      DistanceKind kind, DistanceWording wording) {
    const torch::Tensor centers = centers_input.to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t k = centers.size(0);
    const int64_t d = centers.size(1);
    const double* center_values = centers.data_ptr<double>();
    torch::Tensor covariance;
    const double* covariance_values = nullptr;
    if (!simple_kind(kind)) {
        covariance = covariance_input.to(torch::kCPU, torch::kFloat64).contiguous();
        covariance_values = covariance.data_ptr<double>();
    }
    torch::Tensor counts;
    const int64_t* count_values = nullptr;
    if (kind == kDistanceRegularized) {
        counts = counts_input.to(torch::kCPU, torch::kInt64).contiguous();
        count_values = counts.data_ptr<int64_t>();
    }
    const auto real = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor raw = torch::zeros({k, k}, real);
    torch::Tensor reciprocal =
        torch::full({k, k}, std::numeric_limits<double>::quiet_NaN(), real);
    torch::Tensor regularized =
        torch::zeros({k, k}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    double* raw_values = raw.data_ptr<double>();
    double* reciprocal_values = reciprocal.data_ptr<double>();
    uint8_t* regularized_values = regularized.data_ptr<uint8_t>();
    AlignedBuffer buffer(simple_kind(kind) ? 64 : pair_work_bytes(d));
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < i; ++j) {
            double value = 0.0;
            int32_t status = kPairOk;
            int32_t detail = 0;
            double rcond = std::numeric_limits<double>::quiet_NaN();
            if (simple_kind(kind)) {
                value = simple_distance(d, center_values + i * d, center_values + j * d);
                if (kind == kDistanceSimple && !sg_isfinite(value)) status = kPairNonfiniteValue;
            } else {
                double* delta = nullptr;
                const PairWork w = bind_pair_work(buffer.data, d, &delta);
                for (int64_t row = 0; row < d; ++row) {
                    delta[row] = d_sub(center_values[i * d + row], center_values[j * d + row]);
                    for (int64_t column = 0; column < d; ++column)
                        w.factor[column * d + row] =
                            d_add(covariance_values[(i * d + row) * d + column],
                                  covariance_values[(j * d + row) * d + column]);
                }
                if (kind == kDistanceReference) {
                    status = reference_pair_solve(d, delta, w, &rcond, &value,
                                                  &detail);
                    reciprocal_values[i * k + j] = rcond;
                    reciprocal_values[j * k + i] = rcond;
                } else {
                    const int64_t dof = std::max<int64_t>(count_values[i] - 1, 0) +
                                        std::max<int64_t>(count_values[j] - 1, 0);
                    bool flagged = false;
                    status = regularized_pair_solve(d, delta, w, full, dof, &value, &flagged,
                                                    &detail);
                    regularized_values[i * k + j] = flagged ? 1 : 0;
                    regularized_values[j * k + i] = flagged ? 1 : 0;
                }
            }
            raise_pair_status(status, detail, rcond, false, wording);
            raw_values[i * k + j] = value;
            raw_values[j * k + i] = value;
        }
    }
    torch::Tensor floored = torch::empty({k, k}, real);
    floor_distances(k, raw_values, floored.data_ptr<double>());
    return {raw, floored, reciprocal, regularized.to(torch::kBool)};
}

GraphRun cluster_graph_host(const torch::Tensor& raw_input, const torch::Tensor& floored_input,
                            const GraphArguments& arguments, bool (*stop_requested)()) {
    const torch::Tensor raw = raw_input.to(torch::kCPU, torch::kFloat64).contiguous();
    const torch::Tensor floored = floored_input.to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t k = arguments.k;
    TORCH_CHECK(raw.dim() == 2 && raw.size(0) == k && raw.size(1) == k &&
                    floored.sizes() == raw.sizes(),
                "Slingshot cluster graph: distance matrices must be K x K");
    const auto real = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    const auto integer = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
    GraphRun run;
    run.topology = torch::empty({k, k}, real);
    torch::Tensor edges = torch::empty({std::max<int64_t>(k - 1, 0), 2}, integer);
    torch::Tensor gains = torch::empty({std::max<int64_t>(k - 1, 0)}, real);
    run.components = torch::empty({k}, integer);
    torch::Tensor paths = torch::empty({k, k}, integer);
    torch::Tensor lengths = torch::empty({k}, integer);
    GraphOutput out{run.topology.data_ptr<double>(), edges.data_ptr<int64_t>(),
                    gains.data_ptr<double>(), run.components.data_ptr<int64_t>(),
                    paths.data_ptr<int64_t>(), lengths.data_ptr<int64_t>()};
    const int64_t end_pairs = graph_end_pair_capacity(arguments);
    AlignedBuffer buffer(graph_layout(k, end_pairs).bytes);
    GraphWork work = bind_graph_work(buffer.data, k, end_pairs);
    work.stop_requested = stop_requested;
    GraphScalars scalars{};
    GraphControl& control = run.control;
    graph_phase_tree(arguments, raw.data_ptr<double>(), floored.data_ptr<double>(), work, control,
                     scalars, out);
    for (int64_t e = 0; e < control.tree_edges; ++e)
        graph_phase_gain(e, k, work, control, work.prim);
    graph_phase_lineages(arguments, floored.data_ptr<double>(), work, control, scalars, out);
    if (control.status != 0) return run;
    run.edges = edges.narrow(0, 0, control.edge_count).contiguous();
    run.gains = gains.narrow(0, 0, control.edge_count).contiguous();
    run.paths = paths.narrow(0, 0, control.lineage_count).narrow(1, 0, control.max_length)
                    .contiguous();
    run.lengths = lengths.narrow(0, 0, control.lineage_count).contiguous();
    const int64_t* path_values = paths.data_ptr<int64_t>();
    const int64_t* length_values = lengths.data_ptr<int64_t>();
    run.lineages.resize(static_cast<size_t>(control.lineage_count));
    for (int64_t l = 0; l < control.lineage_count; ++l)
        run.lineages[l].assign(path_values + l * k, path_values + l * k + length_values[l]);
    return run;
}

}  // namespace tnx_pt::slingshot_geometry
