// Slingshot curve fitting stage (getCurves of Slingshot 2.20.0): public
// interface. The declarations use the PyTorch C++ tensor library ATen (BSD-3-Clause).
#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tnx_pt::curves {

struct Options {
    int64_t curve_points = 0;       // P: 0 = no resampling, otherwise >= 2
    int64_t max_iterations = 15;    // T >= 0
    double threshold = 0.001;       // theta > 0
    double stretch = 2.0;           // s, finite and >= 0
    double shrink = 1.0;            // sigma in [0, 1]
    bool reweight = true;
    bool reassign = true;
    bool allow_breaks = true;
    bool extend_through_ends = true;  // "y" = true, "n" = false
};

struct Inputs {
    at::Tensor x;           // n x p float64, contiguous, device D
    at::Tensor membership;  // n x K float64, device D (undefined when labels are given)
    at::Tensor labels;      // n int64, device D: hard cluster codes in [0, K), -1 for a cell without a
                            // cluster; used when membership is undefined, as the one-hot membership
    int64_t n_clusters = 0; // K when labels are given
    at::Tensor centers;     // K x p float64, device D
    std::vector<std::vector<int64_t>> lineages;  // zero-based cluster indices, root first
};

struct CurveState {
    at::Tensor polygon;           // N x p float64
    at::Tensor order;             // N int64, zero-based
    at::Tensor pseudotime;        // n float64
    at::Tensor squared_distance;  // n float64
    at::Tensor weights;           // n float64 (for an average: positive where positive)
    at::Tensor cell_order;        // n int64: the projection order of the cells (pseudotime
                                  // non-decreasing along it); undefined when unknown
};

struct GroupMember {
    bool is_average;   // false: lineage `index`; true: average of group `index`
    int64_t index;
};
struct Group {
    std::vector<int64_t> lineage_set;   // increasing
    std::vector<GroupMember> members;   // lineages, then averages (see lineage_groups)
};
struct BreakEvent {
    int64_t iteration;   // 1-based
    int64_t group;       // index into the group list
};

struct Result {
    at::Tensor pseudotime;         // n x L, bit pattern 7ff00000000007a2 where weight is not > 0
    at::Tensor raw_pseudotime;     // n x L
    at::Tensor weights;            // n x L (final weights)
    at::Tensor polygons;           // L x N x p
    at::Tensor orders;             // L x N int64
    at::Tensor squared_distances;  // n x L
    int64_t iterations = 0;
    std::vector<Group> groups;
    std::vector<BreakEvent> breaks;
};

// Optional diagnostics. Filled only when a pointer is passed.
struct IterationTrace {
    std::vector<at::Tensor> smoothed;    // per lineage: the smoothed polyline
    std::vector<CurveState> projected;   // per lineage: state after the fit (before shrinkage)
    std::vector<CurveState> states;      // per lineage: state after the iteration, weights W_t
    double loss = 0;                     // L_t
};
struct Trace {
    std::vector<CurveState> initial;     // initial states (weights W0)
    double initial_loss = 0;             // L_0
    std::vector<IterationTrace> iterations;
};

// Errors raised by the stage itself. Service errors propagate as thrown. few_distinct_values: a
// spline fit of cells with fewer than four distinct pseudotimes also without pooling.
enum class ErrorKind { unsupported, reference_error, invalid_argument, few_distinct_values };
struct CurveError : std::runtime_error {
    ErrorKind kind;
    CurveError(ErrorKind k, const std::string& message) : std::runtime_error(message), kind(k) {}
};

struct Services;   // below

// Groups of lineages that share clusters, for the shrinkage (host only, no tensors).
std::vector<Group> lineage_groups(const std::vector<std::vector<int64_t>>& lineages,
                                  int64_t n_clusters);

// Fits the curves of all lineages. trace may be nullptr.
Result fit_lineage_curves(const Inputs& inputs, const Options& options,
                          const Services& services, Trace* trace);

}  // namespace tnx_pt::curves

namespace tnx_pt::curves {

struct Projection {
    at::Tensor points;            // n x p, projected points in row order
    at::Tensor order;             // n int64, zero-based, ascending along the curve
    at::Tensor pseudotime;        // n
    at::Tensor squared_distance;  // n
};
struct PrincipalComponent {
    at::Tensor sdev;      // first principal standard deviation (0-dim float64, device of rows)
    at::Tensor loading;   // first loading vector (p float64, device of rows)
};

struct Services {
    // Projection of the rows onto the polyline with the given stretch (tnx_traj::curve).
    // Throws (std::runtime_error or c10::Error) with a message on failure, including a
    // CUDA tie conflict and inputs outside the supported scope; `what` names the curve in
    // that message.
    std::function<Projection(const at::Tensor& rows, const at::Tensor& polyline,
                             double stretch, const std::string& what)> project;
    // Smoothing spline (tnx_traj::spline, df and pooling tolerance fixed by TENEX):
    // pseudotime (n), responses (n x p), weights (n) -> fitted values at the pseudotimes
    // (n x p).
    // order: the stable ascending order of the pseudotimes (ties by index) when the caller has it,
    // otherwise undefined; it only saves the sort of the pooling step on the host. A fit that
    // fails throws CurveError with kind unsupported (the fallback of the reference after a failed
    // factorization, not reproduced), few_distinct_values (fewer than four distinct values also
    // without pooling) or reference_error (no fit also with a tolerance that keeps the values
    // apart), other errors as thrown.
    std::function<at::Tensor(const at::Tensor& pseudotime, const at::Tensor& responses,
                             const at::Tensor& weights, const at::Tensor& order)> smooth;
    // Regular grid of `count` values from `from` to `to` (0-dim float64 tensors on the
    // device of `like`), float64 on the device of `like`.
    std::function<at::Tensor(const at::Tensor& from, const at::Tensor& to, int64_t count,
                             const at::Tensor& like)> grid;
    // Linear interpolation, ties in the given order, constant beyond the ends:
    // x (k, non-decreasing), y (k x c),
    // queries z (q) -> (q x c).
    std::function<at::Tensor(const at::Tensor& x, const at::Tensor& y,
                             const at::Tensor& z)> interp_ordered;
    // Linear interpolation, tied abscissae replaced by their mean ordinate, constant beyond
    // the ends (x in any order).
    std::function<at::Tensor(const at::Tensor& x, const at::Tensor& y,
                             const at::Tensor& z)> interp_tie_means;
    // Stable ascending order of a finite vector (ties by index), int64 zero-based.
    std::function<at::Tensor(const at::Tensor& v)> order;
    // Elementwise mean of equally shaped float64 tensors, in the given order: binary80
    // sum from +0, binary80 division by the count, one conversion to binary64.
    std::function<at::Tensor(const std::vector<at::Tensor>& parts)> mean;
    // Extended-precision row sums of m (n x c) over the listed columns, in the listed
    // order (n).
    std::function<at::Tensor(const at::Tensor& m, const std::vector<int64_t>& columns)> row_sums;
    // Extended-precision cumulative sum of a vector, in index order.
    std::function<at::Tensor(const at::Tensor& v)> cumsum;
    // Extended-precision sum of v[i] over the entries with mask[i] true, in index order
    // (a 0-dim float64 tensor on the device of v). v and mask are vectors of equal length.
    std::function<at::Tensor(const at::Tensor& v, const at::Tensor& mask)> masked_sum;
    // First principal component of the rows (centered, not scaled).
    // `lineage` is the index of the lineage being initialized (services may ignore it).
    std::function<PrincipalComponent(const at::Tensor& rows, int64_t lineage)> principal_component;
    // Shrinkage profile: 512 survival values (the computed default of
    // slingshot_shrinkage_profile.h or supplied values) and the 512-point unit grid
    // (host arrays, copied to the device once).
    const double* survival = nullptr;
    const double* unit_grid = nullptr;
    // Memory plan of the stage (optional; without it every step forms its n x L matrices at once). device_room:
    // the bytes that one more allocation on the device of `like` can take now, or -1 when the stage is not
    // planned there. lineage_major_sum: the extended-precision sum of the entries of an n x L matrix m in
    // lineage-major order (column after column, rows in increasing order), of the binary64 quotients
    // m[i, l] / divisor[i] when divisor is defined, over the entries with select[i, l] > 0 when select is
    // defined (masked_sum of those entries as one vector), formed in parts of the room (a 0-dim float64 tensor on
    // the device of m). ranked_quantiles: the n x L matrix of the quantiles of the weight update for the
    // distances D and weights W with row totals t and total s = the sum of all W[i, l] / t[i]: the extended-
    // precision cumulative sum of the shares W / t in the stable order of the lineage-major distances (ties in
    // lineage-major index order), divided by s, at the place of each entry; formed in parts of the room, in `out` (an
    // n x L float64 matrix of the device, written in place) when it is defined.
    // (device_room with refusal = true: the room that decides whether the stage can run at all.)
    std::function<int64_t(const at::Tensor& like, bool refusal)> device_room;
    std::function<at::Tensor(const at::Tensor& m, const at::Tensor& divisor, const at::Tensor& select)>
        lineage_major_sum;
    std::function<at::Tensor(const at::Tensor& distances, const at::Tensor& weights, const at::Tensor& totals,
                             const at::Tensor& total, const at::Tensor& out)>
        ranked_quantiles;
    // The plan of one curve (optional, with device_room): the bytes of the one device workspace of the projection of
    // n cells of d coordinates onto a curve of m points and of the smoothing spline of n cells and d responses, and
    // the bytes of the new segments of the allocator on the device of `like` that blocks of the given sizes, made in
    // that order and held at one time, take beside the free blocks of its segments that hold tensors.
    std::function<int64_t(int64_t n, int64_t d, int64_t m)> projection_workspace;
    std::function<int64_t(int64_t n, int64_t d)> smooth_workspace;
    std::function<int64_t(const at::Tensor& like, const std::vector<int64_t>& sizes)> segment_bytes;
    // A phase of the curve stage on the device of `like` (optional): its blocks of the given sizes (made in that order
    // and held at one time) refused before it makes any of them when they do not fit the device now beside the free
    // blocks of the segments and what the call holds then, with the typed refusal of `what` (DeviceRefusal).
    std::function<void(const at::Tensor& like, const std::vector<int64_t>& sizes, const std::string& what)>
        require_blocks;
    // The device blocks of `order` for `count` values (optional, with segment_bytes).
    std::function<std::vector<int64_t>(int64_t count)> order_blocks;
    // The device memory that the call holds on the device of `like` beside the room of device_room (optional: the
    // drop of its free memory since the call began, memory::call_held_bytes), which a refusal states with its need.
    std::function<int64_t(const at::Tensor& like)> held_bytes;
    // The release of the segments of the allocator that hold no tensor when the device of `like` holds such segments
    // (optional; memory::release_cache_for, which PyTorch 2.12.1 makes for every device: emptyCache has no form for
    // one device, so the release frees such segments on every GPU of the process, and its cudaFree may briefly
    // synchronize a call that runs on another GPU, at a cost of time, never of results), before the plan of the stage,
    // before the first update makes the second block of the weights and after each update: the plan counts those segments as room and places the blocks of the layout and of the fits in new
    // segments or in the free blocks of the segments that hold tensors, as the allocator then places them. Returns
    // whether it released.
    std::function<bool(const at::Tensor& like)> release_cache;
    // The refusal of the stage on the device of `like` (optional, with device_room): `need` bytes of new segments,
    // which do not split, refused with the typed refusal of `what` (DeviceRefusal) when they do not fit the room of
    // the device less the stack that the launches of the stage may still reserve outside the allocator; the stated
    // need holds that stack and what the call holds (memory::capacity_refusal), with `detail` and `advice`.
    std::function<void(const at::Tensor& like, int64_t need, const std::string& what, const std::string& detail,
                       const std::string& advice)>
        require_need;
};

}  // namespace tnx_pt::curves
