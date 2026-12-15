// Slingshot curve fitting stage (getCurves of Slingshot 2.20.0): weights,
// initial curves, iterations, shrinkage and break events. Uses the PyTorch C++ tensor
// library ATen (BSD-3-Clause) for element-wise work on either device; every numerical
// building block (projection, smoothing, grids, interpolation, ordering,
// extended-precision reductions, first principal component, survival table) is a
// service passed in Services (slingshot_curves.h).
//
// Arithmetic rules kept throughout this file:
//   - every element-wise operation is one ATen binary64 operation (one rounding); no
//     fused or compound ATen operations (addcmul, lerp, ...) are used;
//   - a divisor is always a tensor on the working device, never a host scalar (a CUDA
//     division by a host scalar may be carried out as a product with the reciprocal);
//   - the scalars that steer the fit (grid ends, shifts, hinges, whiskers, fences, the
//     shrinkage abscissae, the loss and its change, the principal-component step) are
//     0-dim tensors on the working device, computed with the same binary64 operations
//     as on the host; the host reads back only boolean flags for the control flow (and
//     the losses when a trace is requested).
#include "slingshot_curves.h"
#include "../memory_refusal.h"
#include "../slingshot_plan_report.h"

#include "../host_worker_threads.h"
#include "../trajectory/common/host_arithmetic.h"
#include "../trajectory/common/warning_log.h"

#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <exception>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace tnx_pt::curves {
namespace {

constexpr int64_t kTableSize = 512;
constexpr uint64_t kNaBits = 0x7ff00000000007a2ULL;   // NA (low 32 bits 1954)

[[noreturn]] void invalid(const std::string& what) {
    throw CurveError(ErrorKind::invalid_argument, "Slingshot curves: " + what);
}

std::string one_based(int64_t index) { return std::to_string(index + 1); }

// ---------------------------------------------------------------------------------------
// Argument checks.

void check_arguments(const Inputs& in, const Options& opt, const Services& sv) {
    const bool hard = !in.membership.defined();
    if (!in.x.defined() || (hard && !in.labels.defined()) || !in.centers.defined())
        invalid("x, membership (or labels) and centers must be defined tensors");
    if (in.x.scalar_type() != at::kDouble || (!hard && in.membership.scalar_type() != at::kDouble) ||
        in.centers.scalar_type() != at::kDouble)
        invalid("x, membership and centers must be float64");
    if (in.x.dim() != 2 || (!hard && in.membership.dim() != 2) || in.centers.dim() != 2)
        invalid("x, membership and centers must be matrices");
    if (hard && (in.labels.scalar_type() != at::kLong || in.labels.dim() != 1))
        invalid("labels must be an int64 vector");
    const at::Device device = in.x.device();
    if ((hard ? in.labels.device() : in.membership.device()) != device || in.centers.device() != device)
        invalid("x, membership and centers must be on one device");
    const int64_t n = in.x.size(0);
    const int64_t p = in.x.size(1);
    const int64_t k = hard ? in.n_clusters : in.membership.size(1);
    if (n < 2) invalid("at least two cells are required");
    if (p < 1) invalid("at least one coordinate is required");
    if (k < 1) invalid("at least one cluster is required");
    if ((hard ? in.labels.size(0) : in.membership.size(0)) != n)
        invalid("membership must have one row per cell");
    if (in.centers.size(0) != k || in.centers.size(1) != p)
        invalid("centers must have one row per cluster and one column per coordinate");
    if (in.lineages.empty()) invalid("at least one lineage is required");
    for (const auto& path : in.lineages) {
        if (path.empty()) invalid("every lineage must contain at least one cluster");
        for (int64_t c : path)
            if (c < 0 || c >= k) invalid("a lineage refers to a cluster outside [0, K)");
    }
    if (opt.curve_points != 0 && opt.curve_points < 2)
        invalid("curve_points must be 0 or at least 2");
    if (opt.max_iterations < 0) invalid("max_iterations must be 0 or more");
    if (!(opt.threshold > 0.0)) invalid("threshold must be positive");
    if (!std::isfinite(opt.stretch) || !(opt.stretch >= 0.0))
        invalid("stretch must be finite and not negative");
    if (!(opt.shrink >= 0.0 && opt.shrink <= 1.0)) invalid("shrink must lie in [0, 1]");
    if (!sv.project || !sv.smooth || !sv.grid || !sv.interp_ordered || !sv.interp_tie_means ||
        !sv.order || !sv.mean || !sv.row_sums || !sv.cumsum || !sv.masked_sum ||
        !sv.principal_component || sv.survival == nullptr || sv.unit_grid == nullptr)
        invalid("every service must be provided");
}

// ---------------------------------------------------------------------------------------
// The fitting state of one call. Everything stays on the input device; only boolean
// flags are read back with item().

class CurveFitter {
public:
    CurveFitter(const Inputs& in, const Options& opt, const Services& sv,
                std::vector<Group> groups)
        : sv_(sv),
          opt_(opt),
          lineages_(in.lineages),
          groups_(std::move(groups)),
          x_(in.x.contiguous()),
          membership_(in.membership.defined() ? in.membership.contiguous() : at::Tensor()),
          labels_(in.membership.defined() ? at::Tensor() : in.labels.contiguous()),
          centers_(in.centers.contiguous()),
          n_(in.x.size(0)),
          p_(in.x.size(1)),
          k_(in.membership.defined() ? in.membership.size(1) : in.n_clusters),
          n_lineages_(static_cast<int64_t>(in.lineages.size())),
          resample_points_(opt.curve_points),
          f64_(x_.options()),
          i64_(x_.options().dtype(at::kLong)),
          bool_(x_.options().dtype(at::kBool)) {
        // Survival table and unit grid on the device (512 x 1 and 512).
        survival_ = host_to_device(sv.survival, kTableSize).view({kTableSize, 1});
        unit_grid_ = host_to_device(sv.unit_grid, kTableSize);
        na_ = na_scalar();
        threshold_ = device_scalar(opt.threshold);
    }

    Result run(Trace* trace);

private:
    // ----- small helpers ----------------------------------------------------------------
    at::Tensor host_to_device(const double* values, int64_t count) const {
        at::Tensor host = at::empty({count}, at::TensorOptions().dtype(at::kDouble));
        if (count > 0) std::memcpy(host.data_ptr<double>(), values, sizeof(double) * count);
        return host.to(x_.device());
    }
    at::Tensor device_scalar(double value) const {
        return host_to_device(&value, 1).squeeze(0);   // 0-dim tensor on the device
    }
    at::Tensor na_scalar() const {
        double na;
        std::memcpy(&na, &kNaBits, sizeof(double));
        return device_scalar(na);
    }
    // Smallest and largest entries (0-dim tensors on the device of v).
    static at::Tensor min_of(const at::Tensor& v) { return v.min(); }
    static at::Tensor max_of(const at::Tensor& v) { return v.max(); }
    static at::Tensor masked_min(const at::Tensor& v, const at::Tensor& mask) {
        return at::where(mask, v, std::numeric_limits<double>::infinity()).min();
    }
    static at::Tensor masked_max(const at::Tensor& v, const at::Tensor& mask) {
        return at::where(mask, v, -std::numeric_limits<double>::infinity()).max();
    }
    // A boolean 0-dim tensor read back for the control flow.
    static bool flag(const at::Tensor& condition) { return condition.item<bool>(); }
    at::Tensor grid(const at::Tensor& from, const at::Tensor& to, int64_t count) const {
        return sv_.grid(from, to, count, x_);
    }
    bool resampled() const { return resample_points_ > 0; }
    int64_t polygon_rows() const { return resampled() ? resample_points_ : n_; }
    // Lineage-major flattening of an n x L matrix: entry (i, l) at position l * n + i.
    static at::Tensor lineage_major(const at::Tensor& m) { return m.t().contiguous().view(-1); }

    Projection project(const at::Tensor& polyline, double stretch, const std::string& what) const {
        // (the projection of all cells: the projected points, their order, pseudotimes and squared distances, a
        // scalar and the workspace of the projection onto a curve of the rows of the polyline)
        if (sv_.projection_workspace) {
            const int64_t f = 8, cells = f * n_;
            require_phase({f * n_ * p_, cells, cells, cells, f, sv_.projection_workspace(n_, p_, polyline.size(0))},
                          what + ": the projection of " + std::to_string(n_) + " cells");
        }
        return sv_.project(x_, polyline, stretch, what);
    }
    // A release of the segments that hold no tensor (Services::release_cache), counted in the report of the plans.
    void release_cache() const {
        if (sv_.release_cache && sv_.release_cache(x_)) ++slingshot_plan::report().cache_releases;
    }
    // A phase of the curve stage on a device (Services::require_blocks): its blocks, held at one time, refused before
    // it makes any of them when they do not fit the device beside the free blocks of the segments and what the call
    // holds then. The plan of the stage (require_room) counts every phase before any curve; this check is its guard.
    void require_phase(std::initializer_list<int64_t> sizes, const std::string& what) const {
        if (sv_.require_blocks && !x_.is_cpu()) sv_.require_blocks(x_, std::vector<int64_t>(sizes), what);
    }
    // The steps after a projection that form the polygon of the new state beside its outputs: in a fit the flags of
    // the positive weights and the shifted pseudotimes (the masked values of the shift and of the end of the polygon
    // are freed before the next block), then the pseudotimes of the cells in projection order (in place of the masked
    // values) and their points, the grid and the resampled polygon with its order (resample).
    void require_resample(bool fit, const std::string& what) const {
        if (!resampled()) return;
        const int64_t f = 8, cells = f * n_, rows = polygon_rows();
        if (fit) {
            require_phase({n_, cells, cells, f * n_ * p_, f * rows, f * rows * p_, f * rows, f * rows}, what);
        } else {
            require_phase({cells, f * n_ * p_, f * rows, f * rows * p_, f * rows, f * rows}, what);
        }
    }

    // Resample(q, o, lambda, a, b): the points q taken in the order o and interpolated, as
    // functions of lambda, at the regular grid of curve_points values on [a, b] (new order
    // 0, 1, ...). Without resampling (curve_points = 0) q and o are returned unchanged.
    std::pair<at::Tensor, at::Tensor> resample(const at::Tensor& points, const at::Tensor& order,
                                               const at::Tensor& pseudotime,
                                               const at::Tensor& from,
                                               const at::Tensor& to) const {
        if (!resampled()) return {points, order};
        at::Tensor abscissae = pseudotime.index_select(0, order);
        at::Tensor ordinates = points.index_select(0, order);
        at::Tensor polygon = sv_.interp_ordered(abscissae, ordinates, grid(from, to, resample_points_));
        return {polygon, at::arange(resample_points_, i64_)};
    }

    // The projection order of the cells, kept only on the CPU, where pseudotime_order uses it.
    at::Tensor cell_order_of(const Projection& pr) const { return x_.is_cpu() ? pr.order : at::Tensor(); }

    // A state from a projection, resampled over [min lambda, max lambda] (all cells).
    CurveState state_from_projection(const Projection& pr, const at::Tensor& weights) const {
        require_resample(false, "Slingshot curves: the polygon of a state of " + std::to_string(n_) + " cells");
        auto [polygon, order] =
            resample(pr.points, pr.order, pr.pseudotime, min_of(pr.pseudotime), max_of(pr.pseudotime));
        return CurveState{polygon, order, pr.pseudotime, pr.squared_distance, weights, cell_order_of(pr)};
    }

    // The memory plan of the stage (Services::device_room): the bytes that one more allocation can take now, or -1
    // when the stage is not planned on this device.
    int64_t device_room(bool refusal = false) const {
        return sv_.device_room ? sv_.device_room(x_, refusal) : -1;
    }
    // Rows of a step over blocks of cells whose device blocks for b rows are `blocks_of(b)` (bytes, in the order made
    // and held at one time): all rows when they fit `room` in the segments of the allocator (Services::segment_bytes:
    // new segments beside the free parts of the segments that hold tensors, which a block of the same pool takes
    // beside the room), else as many as fit, at least one. Without that service, or when not even one row fits, the
    // rows that the bytes of the room hold at `row_bytes` a row.
    template <typename BlocksOf>
    int64_t block_rows(int64_t row_bytes, int64_t room, const BlocksOf& blocks_of) const {
        const int64_t raw =
            std::max<int64_t>(1, std::min<int64_t>(n_, std::max<int64_t>(0, room) / std::max<int64_t>(1, row_bytes)));
        if (!sv_.segment_bytes) return raw;
        auto need = [&](int64_t rows) { return sv_.segment_bytes(x_, blocks_of(rows)); };
        if (need(1) > room) return raw;
        int64_t low = 1, high = n_;
        while (low < high) {
            const int64_t middle = low + (high - low + 1) / 2;
            if (need(middle) <= room) low = middle;
            else high = middle - 1;
        }
        return low;
    }
    // The device bytes of blocks of the given sizes held at one time: their segments in the allocator when the
    // services give them, else their sum.
    int64_t held_bytes(const std::vector<int64_t>& sizes) const {
        if (sv_.segment_bytes) return sv_.segment_bytes(x_, sizes);
        int64_t total = 0;
        for (int64_t size : sizes) total += std::max<int64_t>(0, size);
        return total;
    }
    void require_room() const;
    int64_t largest_lineage_cells() const;
    int64_t curve_stage_bytes() const;
    // The states hold the squared distances of their cells as columns of the n x L matrix, which is then kept once.
    static void share_distances(std::vector<CurveState>& states, const at::Tensor& distances) {
        for (std::size_t l = 0; l < states.size(); ++l)
            states[l].squared_distance = distances.select(1, static_cast<int64_t>(l));
    }
    at::Tensor update_weights_in_blocks(const at::Tensor& distances, const at::Tensor& weights,
                                        const at::Tensor& out) const;

    // ----- stages of the fit --------------------------------------------------------------
    at::Tensor initial_weights() const;
    CurveState initial_state(int64_t lineage, const at::Tensor& weights) const;
    at::Tensor update_weights(const at::Tensor& distances, const at::Tensor& weights,
                              const at::Tensor& out = at::Tensor()) const;
    at::Tensor loss(const at::Tensor& distances, const at::Tensor& weights) const;
    CurveState fit_lineage(int64_t lineage, const CurveState& state, const at::Tensor& new_weights,
                           at::Tensor* smoothed, int64_t iteration) const;
    void fit_lineages(std::vector<CurveState>& states, const at::Tensor& new_weights, IterationTrace* it,
                      int64_t iteration) const;
    at::Tensor pseudotime_order(const CurveState& state) const;
    void shrink(int64_t iteration, std::vector<CurveState>& states, std::vector<char>& active,
                std::vector<BreakEvent>& breaks) const;
    CurveState average(const std::vector<const CurveState*>& members, int64_t group) const;
    at::Tensor profile(const CurveState& state, const at::Tensor& shared, int64_t group) const;
    CurveState shrink_toward(const CurveState& state, const CurveState& average,
                             const at::Tensor& weights, const std::string& what) const;

    at::Tensor stack_column(const std::vector<CurveState>& states,
                            at::Tensor CurveState::*field) const {
        std::vector<at::Tensor> columns;
        columns.reserve(states.size());
        for (const CurveState& s : states) columns.push_back(s.*field);
        return at::stack(columns, 1);
    }

    const Services& sv_;
    const Options& opt_;
    const std::vector<std::vector<int64_t>>& lineages_;
    std::vector<Group> groups_;
    at::Tensor x_, membership_, labels_, centers_;
    int64_t n_, p_, k_, n_lineages_, resample_points_;
    at::TensorOptions f64_, i64_, bool_;
    // The fixed layout of the stage on a device (undefined on the CPU): every block that the stage holds from one
    // phase to the next is made once when the stage starts, in this order, and the phases make only blocks that they
    // free before the next phase. With the segments that hold no tensor released before the plan, before the second
    // block of the weights and after each update (release_cache), the free blocks that each phase sees are those of
    // the start beside these blocks, so the plan before the stage counts every phase exactly (curve_stage_bytes).
    // Made in turn by the phases, the held blocks took the rests that the blocks of earlier
    // phases left, and which rests a phase saw depended on the history of the stage: for 70,000 cells and 20 lineages
    // no count before the stage was exact (3 pages more or 1 page less than the least capacity, on the RTX 2080 Ti).
    //   weights_[2]:    the weights (n x L), used in turn: the update forms the weights of an iteration in the
    //                   block that the states of the last one do not hold (the smoothing of a fit takes the
    //                   weights of its state). The second block is made at the first update, after the release of
    //                   the segments that hold no tensor, so that the initial curves do not hold it (for one
    //                   lineage of 200,000 cells it took the room of a segment of 20 MiB from their projection);
    //   distances_:     the squared distances (n x L): the fits of an iteration write theirs over those of the last
    //                   one (keep_state), which only the update of the weights before the fits reads;
    //   pseudotimes_:   the pseudotimes of the states (L x n), a row for each lineage (keep_state);
    //   polygons_:      the polygons of the states (L x N x p) and orders_, their orders (L x N int64).
    //   losses_:        the losses of the last and of this iteration (two float64 values).
    mutable at::Tensor weights_[2], distances_, pseudotimes_, polygons_, orders_, losses_;
    mutable int weights_now_ = 0;
    bool fixed_layout() const { return pseudotimes_.defined(); }
    void make_fixed_layout() const {
        if (x_.is_cpu()) return;
        weights_[0] = at::empty({n_, n_lineages_}, f64_);
        distances_ = at::empty({n_, n_lineages_}, f64_);
        pseudotimes_ = at::empty({n_lineages_, n_}, f64_);
        polygons_ = at::empty({n_lineages_, polygon_rows(), p_}, f64_);
        orders_ = at::empty({n_lineages_, polygon_rows()}, i64_);
        losses_ = at::empty({2}, f64_);
    }
    // A loss kept in the layout (in slot `slot` of losses_), else the loss itself.
    at::Tensor kept_loss(const at::Tensor& value, int slot) const {
        return fixed_layout() ? losses_.select(0, slot).copy_(value) : value;
    }
    // The blocks of the layout in the order of make_fixed_layout (for the plan), then the second block of the weights,
    // which the first update makes.
    std::vector<int64_t> fixed_layout_blocks() const {
        const int64_t f = 8, rows = polygon_rows();
        return {f * n_ * n_lineages_, f * n_ * n_lineages_, f * n_lineages_ * n_, f * n_lineages_ * rows * p_,
                f * n_lineages_ * rows, 2 * f, f * n_ * n_lineages_};
    }
    // The block of the weights that the update of an iteration forms (the other one is held by the states). The first
    // update makes the second block, beside the layout alone: the blocks of the initial curves are freed by then, and
    // the segments that they leave without a tensor are released first.
    at::Tensor next_weights() const {
        if (!fixed_layout()) return at::Tensor();
        if (!weights_[1].defined()) {
            release_cache();
            weights_[1] = at::empty({n_, n_lineages_}, f64_);
        }
        weights_now_ = 1 - weights_now_;
        return weights_[weights_now_];
    }
    // A state of `lineage` kept in the layout: its pseudotimes, squared distances, polygon and order copied into its
    // row or column.
    void keep_state(CurveState& state, int64_t lineage) const {
        if (!fixed_layout()) return;
        TORCH_CHECK(state.pseudotime.scalar_type() == at::kDouble && state.pseudotime.numel() == n_ &&
                        state.squared_distance.scalar_type() == at::kDouble && state.squared_distance.numel() == n_,
                    "Slingshot curves: the pseudotimes and squared distances of a state are n float64 values");
        at::Tensor row = pseudotimes_.select(0, lineage);
        row.copy_(state.pseudotime);
        state.pseudotime = row;
        at::Tensor column = distances_.select(1, lineage);
        column.copy_(state.squared_distance);
        state.squared_distance = column;
        at::Tensor polygon = polygons_.select(0, lineage);
        TORCH_CHECK(state.polygon.sizes() == polygon.sizes() && state.order.numel() == polygon.size(0),
                    "Slingshot curves: the polygon of a state has the points of a polygon");
        polygon.copy_(state.polygon);
        state.polygon = polygon;
        at::Tensor order = orders_.select(0, lineage);
        order.copy_(state.order);
        state.order = order;
    }
    // The distances of the states as an n x L matrix whose columns the states hold: on a device the block of the
    // layout (keep_state), else the stacked copy of their columns.
    at::Tensor kept_distances(std::vector<CurveState>& states) const {
        if (!fixed_layout()) {
            at::Tensor distances = stack_column(states, &CurveState::squared_distance).contiguous();
            share_distances(states, distances);
            return distances;
        }
        return distances_;
    }
    // The states as a trace keeps them: copied out of the blocks of the layout, which the next fits overwrite.
    std::vector<CurveState> traced(const std::vector<CurveState>& states) const {
        std::vector<CurveState> copies = states;
        if (fixed_layout())
            for (CurveState& state : copies) {
                state.pseudotime = state.pseudotime.clone();
                state.squared_distance = state.squared_distance.clone();
                state.polygon = state.polygon.clone();
                state.order = state.order.clone();
                if (state.weights.defined()) state.weights = state.weights.clone();
            }
        return copies;
    }
    at::Tensor survival_;
    at::Tensor unit_grid_;
    at::Tensor na_;
    at::Tensor threshold_;
};

// Initial weights: W0[:, l] = extended-precision row sums over the clusters of lineage l,
// in lineage order. Hard labels stand for their one-hot membership: the row sum of a one-hot
// row over the clusters of a lineage is the number of times the cluster of the cell occurs in
// the lineage (an exact small integer, +0 when it does not occur and for a cell without a
// cluster), so the columns are formed from the labels without the n x K membership.
// On a device the weights are formed in the first block of the weights of the layout.
at::Tensor CurveFitter::initial_weights() const {
    if (membership_.defined()) {
        std::vector<at::Tensor> columns;
        columns.reserve(lineages_.size());
        for (const auto& path : lineages_) columns.push_back(sv_.row_sums(membership_, path));
        if (fixed_layout()) return weights_[weights_now_].copy_(at::stack(columns, 1));
        return at::stack(columns, 1).contiguous();
    }
    at::Tensor weights = fixed_layout() ? weights_[weights_now_] : at::empty({n_, n_lineages_}, f64_);
    const at::Tensor observed = labels_ >= 0;
    const at::Tensor codes = labels_.clamp_min(0);
    for (int64_t l = 0; l < n_lineages_; ++l) {
        std::vector<double> occurrences(static_cast<std::size_t>(k_), 0.0);
        for (int64_t c : lineages_[l]) occurrences[static_cast<std::size_t>(c)] += 1.0;
        const at::Tensor table = host_to_device(occurrences.data(), k_);
        weights.select(1, l).copy_(at::where(observed, table.index_select(0, codes), 0.0));
    }
    return weights;
}

// Initial curve of one lineage.
CurveState CurveFitter::initial_state(int64_t lineage, const at::Tensor& weights) const {
    const std::vector<int64_t>& path = lineages_[lineage];
    const std::string what = "Slingshot curves: initial curve of lineage " + one_based(lineage);
    // 1. Members: cells with positive initial weight, in increasing index.
    at::Tensor members = at::nonzero(weights > 0).view(-1);
    at::Tensor member_rows = x_.index_select(0, members);
    // 2. Starting polyline: the cluster centers in lineage order.
    at::Tensor clusters = at::tensor(at::ArrayRef<int64_t>(path), at::TensorOptions().dtype(at::kLong))
                              .to(x_.device());
    at::Tensor polyline = centers_.index_select(0, clusters);
    double first_stretch = opt_.extend_through_ends ? 9999.0 : 0.0;
    if (path.size() == 1) {
        // One cluster: mu - D, mu, mu + D with D_j = (10 * sigma1) * r1_j.
        const PrincipalComponent pc = sv_.principal_component(member_rows, lineage);
        if (pc.loading.numel() != p_)
            throw std::runtime_error(what + ": the principal component has the wrong length");
        const at::Tensor scale = at::mul(device_scalar(10.0), pc.sdev.to(x_.device()));
        at::Tensor d = at::mul(scale, pc.loading.to(x_.device())).view({1, p_});
        polyline = at::cat({at::sub(polyline, d), polyline, at::add(polyline, d)}, 0);
        first_stretch = 9999.0;
    }
    // 3. First projection of the members; 4. its points in projection order.
    if (sv_.projection_workspace) {
        const int64_t f = 8, m = member_rows.size(0);
        require_phase({f * m * p_, f * m, f * m, f * m, f, sv_.projection_workspace(m, p_, polyline.size(0)),
                       f * m * p_},
                      what + ": the projection of its " + std::to_string(m) + " member cells");
    }
    const Projection first = sv_.project(member_rows, polyline, first_stretch, what);
    at::Tensor initial_polyline = first.points.index_select(0, first.order);
    // 5. Second projection of all cells (no stretch); 6. the state.
    const Projection second = project(initial_polyline, 0.0, what);
    return state_from_projection(second, weights);
}

// Weight update U(D, W): reweighting and reassignment of the cells. The steps below form about
// thirteen n x L float64 matrices at once (the shares, their lineage-major copy, the rank order
// and its sort, the cumulative sum, the quantiles and the reweighting); when they do not fit the
// device memory that is available, update_weights_in_blocks computes the same values in parts.
// With `out` (an n x L float64 matrix, written in place) the updated weights are formed there: on a device the stage
// holds its weights in two fixed blocks used in turn (fixed_layout).
at::Tensor CurveFitter::update_weights(const at::Tensor& distances, const at::Tensor& weights,
                                       const at::Tensor& out) const {
    const auto into = [&out](const at::Tensor& values) { return out.defined() ? out.copy_(values) : values; };
    if (!opt_.reweight && !opt_.reassign) return into(weights);
    if (sv_.ranked_quantiles && sv_.lineage_major_sum) {
        const int64_t room = device_room();
        // the n x L matrices formed at once (ten float64 besides the rank order), the rank order with its sort and
        // the vectors of the cells
        const int64_t entries = n_ * n_lineages_;
        std::vector<int64_t> blocks(10, 8 * entries);
        if (sv_.order_blocks) {
            for (int64_t size : sv_.order_blocks(entries)) blocks.push_back(size);
        } else {
            blocks.insert(blocks.end(), {8 * entries, 8 * entries, 8 * entries});
        }
        blocks.push_back(32 * n_);
        if (room >= 0 && held_bytes(blocks) > room)
            return update_weights_in_blocks(distances, weights, out);
    }
    std::vector<int64_t> all_columns(static_cast<std::size_t>(n_lineages_));
    for (int64_t l = 0; l < n_lineages_; ++l) all_columns[l] = l;
    // 1. Row totals.
    at::Tensor totals = sv_.row_sums(weights, all_columns);
    at::Tensor positive = weights > 0;
    // 2. Cells without weight.
    if (flag((totals == 0).any())) {
        if (opt_.reweight) return into(positive.to(at::kDouble));   // exactly 1 and +0
        return into(weights);
    }
    // 3. Shares, rank order of the distances (lineage-major) and quantiles.
    at::Tensor shares = at::div(weights, totals.unsqueeze(1));
    at::Tensor shares_flat = lineage_major(shares);
    at::Tensor rank = sv_.order(lineage_major(distances));
    at::Tensor running = sv_.cumsum(shares_flat.index_select(0, rank));
    at::Tensor all = at::ones({shares_flat.numel()}, bool_);
    const at::Tensor total = sv_.masked_sum(shares_flat, all);
    at::Tensor quantile_ranked = at::div(running, total);
    at::Tensor quantile_flat = at::empty_like(quantile_ranked).scatter_(0, rank, quantile_ranked);
    at::Tensor quantile = quantile_flat.view({n_lineages_, n_}).t();   // n x L
    at::Tensor updated = weights;
    // 4. Reweighting.
    if (opt_.reweight) {
        at::Tensor y = at::sub(device_scalar(1.0), at::mul(quantile, quantile));
        at::Tensor largest =
            at::where(positive, y, -std::numeric_limits<double>::infinity()).amax(1, true);
        at::Tensor q = at::div(y, largest);
        q = at::where(at::isnan(q), 1.0, q);
        q = at::where(q < 0.0, 0.0, q);
        q = at::where(q > 1.0, 1.0, q);
        updated = at::where(positive, q, 0.0);
    }
    // 5. Reassignment.
    if (opt_.reassign) {
        updated = at::where(quantile < 0.5, 1.0, updated);
        at::Tensor top = quantile.amax(1, true);
        at::Tensor least = updated.amin(1, true);
        at::Tensor cells = at::logical_and(top > 0.9, least < 0.1);
        at::Tensor drop = at::logical_and(cells, at::logical_and(quantile > 0.9, updated < 0.1));
        updated = at::where(drop, 0.0, updated);
    }
    return into(updated.contiguous());
}

// The weight update in parts, with the values of update_weights: the row totals, the shares and the
// steps after the quantiles are row-local and run over blocks of cells; the total of the shares and
// the quantiles (the cumulative sum of the shares in the rank order of all lineage-major distances)
// come from the services lineage_major_sum and ranked_quantiles, which keep the order of the
// extended-precision sums and of the stable rank.
at::Tensor CurveFitter::update_weights_in_blocks(const at::Tensor& distances, const at::Tensor& weights,
                                                 const at::Tensor& out_matrix) const {
    const int64_t lineages = n_lineages_;
    std::vector<int64_t> all_columns(static_cast<std::size_t>(lineages));
    for (int64_t l = 0; l < lineages; ++l) all_columns[l] = l;
    slingshot_plan::Report& plan = slingshot_plan::report();   // (the report of the plans, slingshot_plan_report.h)
    ++plan.update_weights_in_blocks;
    // 1. Row totals (the column indices, a b x L copy of the weights and b totals for each block of b rows).
    at::Tensor totals = at::empty({n_}, f64_);
    int64_t rows = block_rows(8 * lineages + 8, device_room(), [&](int64_t b) {
        return std::vector<int64_t>{8 * lineages, 8 * b * lineages, 8 * b};
    });
    slingshot_plan::record(plan.row_totals, n_, rows);
    for (int64_t r0 = 0; r0 < n_; r0 += rows) {
        const int64_t b = std::min<int64_t>(rows, n_ - r0);
        totals.narrow(0, r0, b).copy_(sv_.row_sums(weights.narrow(0, r0, b), all_columns));
    }
    // 2. Cells without weight.
    if (flag((totals == 0).any())) {
        if (!opt_.reweight) return out_matrix.defined() ? out_matrix.copy_(weights) : weights;
        at::Tensor out = out_matrix.defined() ? out_matrix : at::empty_like(weights);
        rows = block_rows(9 * lineages, device_room(), [&](int64_t b) {
            return std::vector<int64_t>{b * lineages, 8 * b * lineages};   // the flags and their float64 values
        });
        slingshot_plan::record(plan.zero_weights, n_, rows);
        for (int64_t r0 = 0; r0 < n_; r0 += rows) {
            const int64_t b = std::min<int64_t>(rows, n_ - r0);
            out.narrow(0, r0, b).copy_((weights.narrow(0, r0, b) > 0).to(at::kDouble));   // exactly 1 and +0
        }
        return out;
    }
    // 3. The total of the shares (lineage-major) and the quantiles (n x L).
    const at::Tensor total = sv_.lineage_major_sum(weights, totals, at::Tensor());
    at::Tensor quantiles = sv_.ranked_quantiles(distances, weights, totals, total, out_matrix);
    // 4. and 5. Reweighting and reassignment, block by block (at most sixteen b x L float64 temporaries, eight b x L
    // and four b flags, four b float64 extremes and a scalar); the result replaces the quantiles of the block.
    rows = block_rows(136 * lineages + 36, device_room(), [&](int64_t b) {
        std::vector<int64_t> blocks(16, 8 * b * lineages);
        blocks.insert(blocks.end(), 8, b * lineages);
        blocks.insert(blocks.end(), 4, b);
        blocks.insert(blocks.end(), 4, 8 * b);
        blocks.push_back(8);
        return blocks;
    });
    slingshot_plan::record(plan.reweighting, n_, rows);
    for (int64_t r0 = 0; r0 < n_; r0 += rows) {
        const int64_t b = std::min<int64_t>(rows, n_ - r0);
        const at::Tensor quantile = quantiles.narrow(0, r0, b);
        const at::Tensor block_weights = weights.narrow(0, r0, b);
        const at::Tensor positive = block_weights > 0;
        at::Tensor updated = block_weights;
        if (opt_.reweight) {
            at::Tensor y = at::sub(device_scalar(1.0), at::mul(quantile, quantile));
            at::Tensor largest =
                at::where(positive, y, -std::numeric_limits<double>::infinity()).amax(1, true);
            at::Tensor q = at::div(y, largest);
            q = at::where(at::isnan(q), 1.0, q);
            q = at::where(q < 0.0, 0.0, q);
            q = at::where(q > 1.0, 1.0, q);
            updated = at::where(positive, q, 0.0);
        }
        if (opt_.reassign) {
            updated = at::where(quantile < 0.5, 1.0, updated);
            at::Tensor top = quantile.amax(1, true);
            at::Tensor least = updated.amin(1, true);
            at::Tensor cells = at::logical_and(top > 0.9, least < 0.1);
            at::Tensor drop = at::logical_and(cells, at::logical_and(quantile > 0.9, updated < 0.1));
            updated = at::where(drop, 0.0, updated);
        }
        quantiles.narrow(0, r0, b).copy_(updated);
    }
    return quantiles;
}

// Loss: extended-precision sum of D over W > 0, lineage-major (0-dim tensor). Its lineage-major
// copies (about three n x L float64 matrices) are formed only when they fit the device memory
// that is available; else the sum runs over parts in the same order (lineage_major_sum).
at::Tensor CurveFitter::loss(const at::Tensor& distances, const at::Tensor& weights) const {
    if (sv_.lineage_major_sum) {
        const int64_t room = device_room();
        const int64_t entries = n_ * n_lineages_;
        if (room >= 0 && held_bytes({8 * entries, 8 * entries, entries, 8 * entries}) > room) {
            ++slingshot_plan::report().loss_in_parts;   // (the report of the plans, slingshot_plan_report.h)
            return sv_.lineage_major_sum(distances, at::Tensor(), weights);
        }
    }
    return sv_.masked_sum(lineage_major(distances), lineage_major(weights > 0));
}

// The cells of the largest lineage: those with positive initial weight (their cluster occurs in the lineage, or a
// positive membership of its clusters).
int64_t CurveFitter::largest_lineage_cells() const {
    int64_t largest = 0;
    const at::Tensor observed = membership_.defined() ? at::Tensor() : labels_ >= 0;
    const at::Tensor codes = membership_.defined() ? at::Tensor() : labels_.clamp_min(0);
    for (int64_t l = 0; l < n_lineages_; ++l) {
        at::Tensor positive;
        if (membership_.defined()) {
            positive = sv_.row_sums(membership_, lineages_[l]) > 0;
        } else {
            std::vector<double> occurrences(static_cast<std::size_t>(k_), 0.0);
            for (int64_t c : lineages_[l]) occurrences[static_cast<std::size_t>(c)] += 1.0;
            const at::Tensor table = host_to_device(occurrences.data(), k_);
            positive = at::logical_and(observed, table.index_select(0, codes) > 0);
        }
        largest = std::max<int64_t>(largest, positive.sum().item<int64_t>());
    }
    return largest;
}

// The device memory that the stage allocates beside what the device holds when it starts (the coordinates and the
// clusters), at the largest of its phases, in the segments of the allocator beside the free blocks of its segments now
// (Services::segment_bytes): the blocks of the fixed layout, made first (fixed_layout_blocks; the second block of the
// weights from the first update on), then the blocks of a phase, which it frees before the next one, with the blocks
// of the earlier steps of its curve that it still holds:
//   weights:     the flags and codes of the clusters and the column of one lineage (with a membership matrix the
//                columns of every lineage and their stacked copy)
//   members:     the flags of the members of the largest lineage and their positions
//   first curve: the rows of the members, their projection onto the centers (with its workspace) and the first
//                polyline
//   all cells:   with them the projection of all cells onto the first polyline (with its workspace), and the steps
//                that form the polygon of the state (the pseudotimes and points in projection order, the grid, the
//                polygon and its order)
//   update:      the least piece of the weight update in blocks (it splits to the room otherwise)
//   order:       the stable order of the pseudotimes of all cells
//   smoothing:   the order, the contiguous weights, the fitted values (n x p) and the workspace of the smoothing
//                spline of all cells
//   polyline:    the order, the fitted values, their copy in the order of the pseudotimes and the polyline
//   projection:  the order, the fitted values and the polyline with the projection of all cells onto it (with its
//                workspace)
//   new state:   with the outputs of that projection the flags of the positive weights, the shifted pseudotimes and
//                the steps that form the polygon of the state
//   shrinkage:   the states of the average curves of the groups and their flags, the profiles of the members, and
//                the larger of an average curve (the curves of the members, their mean, its projection and polygon) and
//                of a shrunk curve (the curve toward the average, the blend, its projection and polygon)
//   outputs:     the raw pseudotime and the flags of the final weights (the other outputs take the blocks of the
//                layout)
// Each phase is checked again when it begins, beside the free blocks then (require_phase), as a guard of the plan.
// Without the segments of the allocator (Services) the earlier estimate is used: five n x L float64 matrices and one
// curve, below (24 p + 512) bytes a cell.
int64_t CurveFitter::curve_stage_bytes() const {
    const int64_t n = n_, p = p_, L = n_lineages_;
    if (!sv_.projection_workspace || !sv_.smooth_workspace || !sv_.segment_bytes)
        return 40 * n * L + (24 * p + 512) * n;
    const int64_t f = 8, rows = polygon_rows(), cells = f * n, matrix = f * n * p;
    const int64_t polygon = f * rows * p, order = f * rows, grid_bytes = f * rows;
    // (without resampling the polyline of a fit is the n x p fitted values in order, and the polygon is the points of
    // the projection)
    const int64_t polyline = resampled() ? polygon : matrix;
    const int64_t m = std::max<int64_t>(2, largest_lineage_cells());
    int64_t first_points = 3;   // (the points of a first polyline: the centers of the clusters of a lineage)
    for (const auto& path : lineages_) first_points = std::max<int64_t>(first_points, static_cast<int64_t>(path.size()));
    const std::vector<int64_t> layout = fixed_layout_blocks();
    // (the initial curves beside the layout without the second block of the weights, the later phases beside all of it)
    std::vector<int64_t> fixed(layout.begin(), layout.end() - 1);
    int64_t need = 0;
    auto phase = [&](const std::vector<int64_t>& blocks) {
        std::vector<int64_t> all = fixed;
        all.insert(all.end(), blocks.begin(), blocks.end());
        need = std::max(need, sv_.segment_bytes(x_, all));
    };
    const auto join = [](std::vector<int64_t> a, const std::vector<int64_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    // (the steps that form the polygon of a state from a projection: the pseudotimes and points in projection order,
    // the grid, the polygon and its order; resample)
    const std::vector<int64_t> resample_blocks =
        resampled() ? std::vector<int64_t>{cells, matrix, grid_bytes, polygon, order} : std::vector<int64_t>{};
    // weights
    if (membership_.defined()) phase(join(std::vector<int64_t>(static_cast<std::size_t>(L), cells), {f * n * L}));
    else phase({n, cells, f * k_, cells, cells});
    // members
    phase({n, 4, 23040, f * m, n / 256 + 1024});
    // first curve and all cells
    const std::vector<int64_t> first = {f * m, f * m * p, f * m * p, f * m, f * m, f * m, f,
                                        sv_.projection_workspace(m, p, first_points)};
    phase(first);
    const std::vector<int64_t> first_held = {f * m, f * m * p, f * m * p, f * m, f * m, f * m, f, f * m * p};
    const std::vector<int64_t> projected = {matrix, cells, cells, cells, f};
    phase(join(join(first_held, projected), {sv_.projection_workspace(n, p, m)}));
    phase(join(join(first_held, projected), resample_blocks));
    // update (its least piece; the update splits to the room), beside the second block of the weights from here on
    fixed = layout;
    phase({cells, cells, f * L, f * L, f});
    // order, smoothing, polyline and projection of a fit
    if (sv_.order_blocks) phase(sv_.order_blocks(n));
    phase({cells, cells, matrix, sv_.smooth_workspace(n, p)});
    phase(resampled() ? std::vector<int64_t>{cells, matrix, cells, matrix, grid_bytes, polygon}
                      : std::vector<int64_t>{cells, matrix, matrix});
    const std::vector<int64_t> fit_held = {cells, matrix, polyline};
    phase(join(join(fit_held, projected), {sv_.projection_workspace(n, p, resampled() ? rows : n)}));
    // new state of a fit
    phase(join(join(join(fit_held, projected), {n, cells, cells}), resample_blocks));
    // shrinkage
    {
        const int64_t groups = static_cast<int64_t>(groups_.size());
        if (groups > 0) {
            std::vector<int64_t> blocks;
            for (int64_t g = 0; g < groups; ++g)
                for (int64_t size : {cells, polygon, order, n}) blocks.push_back(size);
            for (int64_t i = 0; i < L + groups; ++i) blocks.push_back(grid_bytes);    // (the profiles)
            // (an average curve: the grid of its points, the curves of the members, their mean; or a shrunk curve:
            // the curve toward the average, the weights kept and the blend; then the projection and polygon)
            std::vector<int64_t> curve = {grid_bytes};
            for (int64_t l = 0; l < L; ++l) curve.push_back(polygon);
            curve.push_back(polygon);
            curve.push_back(polyline);
            phase(join(join(join(blocks, curve), projected),
                       join({sv_.projection_workspace(n, p, resampled() ? rows : n)}, resample_blocks)));
        }
    }
    // outputs
    phase({f * n * L, n * L});
    return need;
}

// A device on which the stage does not fit (curve_stage_bytes: its layout and the largest of its phases) is refused
// before any curve is fitted; each phase is checked again when it begins (require_phase).
void CurveFitter::require_room() const {
    const int64_t room = device_room(true);
    if (room < 0) return;
    const int64_t need = curve_stage_bytes();
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const std::string what = "Slingshot: the curve stage of " + std::to_string(n_lineages_) + " lineage" +
                             (n_lineages_ == 1 ? "" : "s") + " for " + std::to_string(n_) + " cells";
    const std::string detail = " (" + std::to_string(static_cast<double>(need) / gib) +
                               " GiB for the stage) for the weights, the distances and the states of the lineages and "
                               "the largest step of a curve, which does not split";
    const std::string advice =
        ". Use a device with more memory or device='cpu', or fewer clusters or end clusters (fewer lineages)";
    if (sv_.require_need) {
        // (the room of the device less the stack that the launches of the stage may still reserve, which the stated
        // need holds with what the call holds: Services::require_need)
        sv_.require_need(x_, need, what, detail, advice);
        return;
    }
    if (need > room) {
        // (the need and the memory of the call: what it holds since it began beside the stage, in both)
        const int64_t held = sv_.held_bytes ? std::max<int64_t>(0, sv_.held_bytes(x_)) : 0;
        throw tenex_memory::DeviceRefusal(
            "Slingshot: " +
            tenex_memory::refusal(
                "the curve stage of " + std::to_string(n_lineages_) + " lineage" + (n_lineages_ == 1 ? "" : "s") +
                    " for " + std::to_string(n_) + " cells",
                static_cast<uint64_t>(need + held), room + held, static_cast<int>(x_.device().index()),
                (held > 0 ? " (" + tenex_memory::grouped(static_cast<uint64_t>(held)) + " of them held by the call)"
                          : std::string()) +
                " (" + std::to_string(static_cast<double>(need) / gib) + " GiB for the stage) for the weights, the "
                "distances and the states of the lineages and the largest step of a curve, which does not split") +
            ". Use a device with more memory or device='cpu', or fewer clusters or end clusters (fewer lineages)");
    }
}

// Order of the pseudotimes of a state (stable ascending order, ties in increasing cell index).
// On the CPU it comes from the projection order of the state, along which the pseudotimes do not
// decrease (arc lengths, shifted by a constant): the cells are numbered by the run of equal values
// they belong to along that order, and one counting pass in increasing cell index places them,
// which puts every run in increasing index: O(n) instead of a sort. Without that order, on other
// devices, or when the values decrease somewhere along it, the order service sorts.
at::Tensor CurveFitter::pseudotime_order(const CurveState& state) const {
    const at::Tensor& values = state.pseudotime;
    if (!values.is_cpu() || !state.cell_order.defined() || !state.cell_order.is_cpu() ||
        state.cell_order.numel() != values.numel() || values.scalar_type() != at::kDouble)
        return sv_.order(values);
    const at::Tensor v = values.contiguous();
    const at::Tensor along = state.cell_order.to(at::kLong).contiguous();
    const double* pv = v.data_ptr<double>();
    const int64_t* pa = along.data_ptr<int64_t>();
    const int64_t n = v.numel();
    std::vector<int64_t> run(static_cast<std::size_t>(n), -1);
    int64_t runs = 0;
    for (int64_t r = 0; r < n; ++r) {
        const int64_t i = pa[r];
        if (i < 0 || i >= n || run[static_cast<std::size_t>(i)] >= 0) return sv_.order(values);
        if (r > 0) {
            const double previous = pv[pa[r - 1]], current = pv[i];
            if (!(previous <= current)) return sv_.order(values);   // decreasing, or NaN
            if (previous < current) ++runs;
        }
        run[static_cast<std::size_t>(i)] = runs;
    }
    std::vector<int64_t> next(static_cast<std::size_t>(runs + 2), 0);
    for (int64_t i = 0; i < n; ++i) ++next[static_cast<std::size_t>(run[static_cast<std::size_t>(i)] + 1)];
    for (int64_t k = 1; k < runs + 2; ++k) next[static_cast<std::size_t>(k)] += next[static_cast<std::size_t>(k - 1)];
    at::Tensor out = at::empty({n}, at::TensorOptions().dtype(at::kLong));
    int64_t* po = out.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) po[next[static_cast<std::size_t>(run[static_cast<std::size_t>(i)])]++] = i;
    return out;
}

// One iteration of the curve fit for one lineage (steps 1 to 6). iteration counts from 1.
CurveState CurveFitter::fit_lineage(int64_t lineage, const CurveState& state,
                                    const at::Tensor& new_weights, at::Tensor* smoothed,
                                    int64_t iteration) const {
    const std::string what = "Slingshot curves: curve of lineage " + one_based(lineage);
    const at::Tensor& lambda = state.pseudotime;
    // (the order of the pseudotimes, the contiguous weights, the fitted values and the workspace of the smoothing
    // spline of all cells)
    if (sv_.smooth_workspace) {
        const int64_t f = 8;
        require_phase({f * n_, f * n_, f * n_ * p_, sv_.smooth_workspace(n_, p_)},
                      what + ": the smoothing spline of " + std::to_string(n_) + " cells");
    }
    // 1. order of the pseudotimes, 2. smoothing (with that order on the CPU), 3. the smoothed
    // polyline.
    at::Tensor by_lambda = pseudotime_order(state);
    at::Tensor fitted;
    try {
        fitted = sv_.smooth(lambda, x_, state.weights, x_.is_cpu() ? by_lambda : at::Tensor());
    } catch (const CurveError& failure) {
        // The smoothing service reports the cause of a failed fit (slingshot_curves.h): a fit that
        // the reference reaches only through its fallback after a failed factorization
        // (unsupported), or cells with fewer than four distinct pseudotimes also without pooling
        // (few_distinct_values, where the reference raises an error as well) or no fit also with
        // a tolerance that keeps them apart (reference_error). None is reproduced:
        // NotImplementedError, whatever the number of weighted cells. Fewer than four distinct
        // pseudotimes only after pooling name the tolerance, and that error is raised by the
        // service as it is. The count is read only after a failure.
        if (failure.kind == ErrorKind::invalid_argument) throw;
        const int64_t weighted = (state.weights > 0).sum().item<int64_t>();
        const std::string head = "Slingshot: the smoothing spline of lineage " +
                                 one_based(lineage) + " (" + std::to_string(weighted) +
                                 " weighted cell" + (weighted == 1 ? "" : "s") + ") ";
        const char* advice =
            ". Give the clusters of the lineage more cells, merge them with another cluster, or "
            "set max_iterations=0 (no smoothing)";
        // The factorization depends on the pseudotimes after pooling, so another tol can give a
        // fit.
        const char* fallback_advice =
            ". Another tol can give a fit (a larger tol pools nearly equal pseudotimes, a "
            "smaller one keeps them apart). Otherwise give the clusters of the lineage more "
            "cells, merge them with another cluster, or set max_iterations=0 (no smoothing)";
        if (failure.kind == ErrorKind::unsupported)
            TORCH_CHECK_NOT_IMPLEMENTED(
                false, head, "has no fit without the fallback of the reference after a failed "
                "factorization, which is not reproduced (", failure.what(), ")",
                fallback_advice);
        // Fewer than four distinct pseudotimes also without pooling: tol does not change them in
        // the first iteration (the initial curves and weights do not depend on it). In a later
        // iteration they come from the curves of the spline fits before, which use tol, so
        // another tol can give other curves.
        std::string source;
        if (failure.kind == ErrorKind::few_distinct_values) {
            source = iteration <= 1
                ? std::string(". These pseudotimes come from the initial curve of iteration 1, "
                              "which tol does not change, so no tol gives this spline a fit")
                : ". These pseudotimes come from the curves that the spline fits of iterations "
                  "1 to " + std::to_string(iteration - 1) + " made with tol, so another tol "
                  "can give other curves and a fit, and max_iterations=" +
                  std::to_string(iteration - 1) + " stops before iteration " +
                  std::to_string(iteration);
        }
        TORCH_CHECK_NOT_IMPLEMENTED(
            false, head, "needs four distinct pseudotimes: ", failure.what(), ". The reference "
            "fits no spline here either (also not through its fallback), which is not reproduced",
            source, advice);
    }
    at::Tensor polyline;
    if (resampled()) {
        const at::Tensor from = min_of(lambda);
        const at::Tensor to = masked_max(lambda, state.weights > 0);
        polyline = sv_.interp_ordered(lambda.index_select(0, by_lambda),
                                      fitted.index_select(0, by_lambda),
                                      grid(from, to, resample_points_));
    } else {
        polyline = fitted.index_select(0, by_lambda);
    }
    if (smoothed != nullptr) *smoothed = polyline;
    // 4. projection with the stretch option.
    const Projection pr = project(polyline, opt_.stretch, what);
    require_resample(true, what + ": the new state of " + std::to_string(n_) + " cells");
    // 5. shift by the smallest pseudotime of the cells with positive new weight.
    at::Tensor positive = new_weights > 0;
    if (!flag(positive.any()))
        throw CurveError(ErrorKind::reference_error,
                         "Slingshot curves: lineage " + one_based(lineage) +
                             " has no cell with positive weight after the weight update");
    const at::Tensor shift = masked_min(pr.pseudotime, positive);
    at::Tensor shifted = at::sub(pr.pseudotime, shift);
    // 6. the new state.
    auto [polygon, order] = resample(pr.points, pr.order, shifted, min_of(shifted),
                                     masked_max(shifted, positive));
    return CurveState{polygon, order, shifted, pr.squared_distance, new_weights, cell_order_of(pr)};
}

// One iteration of the curve fit for every lineage. The lineages are independent; on the CPU
// they run on the threads of the caller (each lineage on one thread, with the arithmetic of
// the sequential loop, so the bits do not depend on the thread count), and a failure is
// reported for the first failing lineage in lineage order, as the sequential loop reports it.
// A warning of a lineage is recorded in the log of that lineage. The calling thread collects
// the logs in lineage order up to the first failing lineage, so the warnings are those of the
// sequential loop, in its order. No worker thread calls the Python interpreter.
void CurveFitter::fit_lineages(std::vector<CurveState>& states, const at::Tensor& new_weights,
                               IterationTrace* it, int64_t iteration) const {
    if (!x_.is_cpu() || n_lineages_ < 2 || bridge::host_threads() < 2) {
        for (int64_t l = 0; l < n_lineages_; ++l) {
            states[l] = fit_lineage(l, states[l], new_weights.select(1, l),
                                    it != nullptr ? &it->smoothed[l] : nullptr, iteration);
            keep_state(states[l], l);
        }
        return;
    }
    std::vector<CurveState> fitted(states.size());
    std::vector<std::exception_ptr> failures(states.size());
    tnx_traj::ItemWarningLogs warnings(states.size());
    bridge::parallel_for(0, n_lineages_, 1, [&](int64_t l0, int64_t l1) {
        const tnx_traj::HostArithmeticScope arithmetic;
        for (int64_t l = l0; l < l1; ++l) {
            const tnx_traj::WarningScope scope(warnings.item(static_cast<std::size_t>(l)));
            try {
                fitted[l] = fit_lineage(l, states[l], new_weights.select(1, l),
                                        it != nullptr ? &it->smoothed[l] : nullptr, iteration);
            } catch (...) {
                failures[l] = std::current_exception();
            }
        }
    });
    for (std::size_t l = 0; l < failures.size(); ++l) {
        warnings.collect(l);
        if (failures[l]) std::rethrow_exception(failures[l]);
    }
    states = std::move(fitted);
}

// Average curve of a group: the average of the member states, in member order.
CurveState CurveFitter::average(const std::vector<const CurveState*>& members, int64_t group) const {
    const int64_t rows = polygon_rows();
    // Smallest of the members' largest pseudotimes, in member order (std::min rule).
    at::Tensor common_end = device_scalar(std::numeric_limits<double>::infinity());
    for (const CurveState* m : members) {
        const at::Tensor end = max_of(m->pseudotime);
        common_end = at::where(at::lt(end, common_end), end, common_end);
    }
    at::Tensor targets = grid(device_scalar(0.0), common_end, rows);
    std::vector<at::Tensor> parts;
    parts.reserve(members.size());
    for (const CurveState* m : members) {
        if (resampled()) {
            at::Tensor abscissae = grid(min_of(m->pseudotime), max_of(m->pseudotime), resample_points_);
            parts.push_back(sv_.interp_ordered(abscissae, m->polygon, targets));
        } else {
            parts.push_back(sv_.interp_ordered(m->pseudotime.index_select(0, m->order),
                                               m->polygon.index_select(0, m->order), targets));
        }
    }
    at::Tensor mean_polyline = sv_.mean(parts);
    const Projection pr =
        project(mean_polyline, opt_.stretch,
                "Slingshot curves: average curve of lineage group " + one_based(group));
    return state_from_projection(pr, at::Tensor());
}

// The shrinkage profile of a state for the shared cells.
at::Tensor CurveFitter::profile(const CurveState& state, const at::Tensor& shared,
                                int64_t group) const {
    const at::Tensor& lambda = state.pseudotime;
    at::Tensor targets = resampled() ? grid(min_of(lambda), max_of(lambda), resample_points_) : lambda;
    // Box statistics (Tukey) of the pseudotimes of the shared cells.
    at::Tensor values = std::get<0>(at::sort(lambda.masked_select(shared)));
    const int64_t k = values.numel();
    if (k == 0)
        throw CurveError(ErrorKind::reference_error, "Slingshot curves: the members of lineage group " +
                                                         one_based(group) + " share no cell");
    // Depth of the median (k + 1) / 2 and of the hinges (floor(median depth) + 1) / 2,
    // one-based; the hinges average the order statistics at the floor and the ceiling of
    // their depth, counted from below and from above.
    const int64_t twice_hinge_depth = (k + 1) / 2 + 1;
    const int64_t depth_floor = twice_hinge_depth / 2;
    const int64_t depth_ceil = (twice_hinge_depth + 1) / 2;
    const std::array<int64_t, 4> positions = {depth_floor - 1, depth_ceil - 1, k - depth_ceil,
                                              k - depth_floor};
    const at::Tensor z =
        values.index_select(0, at::tensor(at::ArrayRef<int64_t>(positions.data(), positions.size()),
                                          at::TensorOptions().dtype(at::kLong))
                                   .to(values.device()));
    const bool same = depth_floor == depth_ceil;
    const at::Tensor half = device_scalar(0.5);
    const at::Tensor lower_hinge = same ? z.select(0, 0) : at::mul(at::add(z.select(0, 0), z.select(0, 1)), half);
    const at::Tensor upper_hinge = same ? z.select(0, 2) : at::mul(at::add(z.select(0, 2), z.select(0, 3)), half);
    const at::Tensor spread = at::sub(upper_hinge, lower_hinge);
    const at::Tensor reach = at::mul(device_scalar(1.5), spread);
    const at::Tensor fence_low = at::sub(lower_hinge, reach);
    const at::Tensor fence_high = at::add(upper_hinge, reach);
    const at::Tensor whisker_low = masked_min(values, at::ge(values, fence_low));
    const at::Tensor whisker_high = masked_max(values, at::le(values, fence_high));
    if (flag(at::eq(whisker_low, whisker_high))) {
        if (resampled() && resample_points_ != n_)
            throw CurveError(
                ErrorKind::reference_error,
                "Slingshot curves: the shared cells of lineage group " + one_based(group) +
                    " have a single pseudotime value, which is supported only without resampling "
                    "or with approx_points equal to the number of cells");
        return at::zeros({polygon_rows()}, f64_);
    }
    // Abscissae of the survival table on [whisker_low, whisker_high]: u_j * width, then
    // + whisker_low (two roundings).
    const at::Tensor width = at::sub(whisker_high, whisker_low);
    const at::Tensor xi = at::add(at::mul(unit_grid_, width), whisker_low);
    return sv_.interp_ordered(xi, survival_, targets).view(-1);
}

// ShrinkToward(C, A, phi): the curve C moved toward the average A with the weights phi,
// then projected again.
CurveState CurveFitter::shrink_toward(const CurveState& state, const CurveState& avg,
                                      const at::Tensor& weights, const std::string& what) const {
    at::Tensor at_state, at_average;
    if (resampled()) {
        at_state = grid(min_of(state.pseudotime), max_of(state.pseudotime), resample_points_);
        at_average = grid(min_of(avg.pseudotime), max_of(avg.pseudotime), resample_points_);
    } else {
        at_state = state.pseudotime;
        at_average = avg.pseudotime;
    }
    at::Tensor toward = sv_.interp_tie_means(at_average, avg.polygon, at_state);
    at::Tensor phi = weights.view({-1, 1});
    at::Tensor keep = at::sub(device_scalar(1.0), phi);
    at::Tensor blended = at::add(at::mul(toward, phi), at::mul(state.polygon, keep));
    at::Tensor polyline = resampled() ? blended : blended.index_select(0, state.order);
    const Projection pr = project(polyline, opt_.stretch, what);
    return state_from_projection(pr, state.weights);
}

// Shrinkage in one iteration.
void CurveFitter::shrink(int64_t iteration, std::vector<CurveState>& states,
                         std::vector<char>& active, std::vector<BreakEvent>& breaks) const {
    const int64_t n_groups = static_cast<int64_t>(groups_.size());
    int64_t last_active = -1;
    for (int64_t h = 0; h < n_groups; ++h)
        if (active[h]) last_active = h;
    if (last_active < 0) return;
    const std::vector<char> active_now = active;

    std::vector<CurveState> averages(static_cast<std::size_t>(n_groups));
    std::vector<at::Tensor> average_positive(static_cast<std::size_t>(n_groups));
    std::vector<std::vector<at::Tensor>> profiles(static_cast<std::size_t>(n_groups));

    // 1. averages and profiles, groups in increasing index.
    for (int64_t h = 0; h < n_groups; ++h) {
        if (!active_now[h]) continue;
        const Group& g = groups_[h];
        std::vector<const CurveState*> member_states;
        std::vector<at::Tensor> member_positive;
        for (const GroupMember& m : g.members) {
            if (m.is_average) {
                if (!active_now[m.index] || !averages[m.index].pseudotime.defined())
                    throw std::logic_error("Slingshot curves: an average member of an active group is missing");
                member_states.push_back(&averages[m.index]);
                member_positive.push_back(average_positive[m.index]);
            } else {
                member_states.push_back(&states[m.index]);
                member_positive.push_back(states[m.index].weights > 0);
            }
        }
        averages[h] = average(member_states, h);
        // An average curve is used through its pseudotimes and its polygon: its squared distances and
        // weights are not kept.
        averages[h].squared_distance = at::Tensor();
        // Positive weight of the average: some lineage of the set has positive weight.
        at::Tensor positive = at::zeros({n_}, bool_);
        for (int64_t l : g.lineage_set) positive = at::logical_or(positive, states[l].weights > 0);
        average_positive[h] = positive;
        // Shared cells: every member has positive weight.
        at::Tensor shared = member_positive[0];
        for (std::size_t m = 1; m < member_positive.size(); ++m)
            shared = at::logical_and(shared, member_positive[m]);
        // The weight update (reassign) can leave the lineages of a group without a cell of
        // positive weight in all of them. The shrinkage toward their average curve weighs by the
        // box statistics of such shared cells, which the reference cannot form from no cells (it
        // stops with an error as well). Not reproduced: NotImplementedError that names the
        // lineages and the ways to compute them.
        if (!flag(shared.any())) {
            std::string lineages;
            for (std::size_t i = 0; i < g.lineage_set.size(); ++i)
                lineages += (i == 0 ? "" : (i + 1 == g.lineage_set.size() ? " and " : ", ")) +
                            one_based(g.lineage_set[i]);
            TORCH_CHECK_NOT_IMPLEMENTED(
                false, "Slingshot: after the weight update of iteration ", iteration,
                " the lineages ", lineages, " (which share clusters) have no cell with positive "
                "weight in all of them, so the shrinkage toward their average curve has no shared "
                "cells to weigh by. The reference stops with an error here as well, which is not "
                "reproduced. Set reassign=False (the cells keep their lineages), shrink=False or "
                "max_iterations=", iteration - 1, ", or give the shared clusters more cells");
        }
        std::vector<at::Tensor>& group_profiles = profiles[h];
        bool any_flat = false;
        for (const CurveState* m : member_states) {
            group_profiles.push_back(profile(*m, shared, h));
            if (!any_flat && flag((group_profiles.back() == 0).all())) any_flat = true;
        }
        if (any_flat) {
            for (at::Tensor& pr : group_profiles) pr = at::zeros_like(pr);
            if (opt_.allow_breaks) {
                breaks.push_back(BreakEvent{iteration, h});
                if (h == last_active) active[h] = 0;   // inactive from the next iteration on
            }
        }
    }

    // 2. application, groups in decreasing index.
    at::Tensor sigma = device_scalar(opt_.shrink);
    for (int64_t h = n_groups - 1; h >= 0; --h) {
        if (!active_now[h]) continue;
        const Group& g = groups_[h];
        const CurveState target = averages[h];
        // The members of a group are distinct curves: on the CPU they are shrunk on the
        // threads of the caller (each on one thread), a failure reported for the first
        // failing member in member order.
        const int64_t member_count = static_cast<int64_t>(g.members.size());
        auto shrink_member = [&](int64_t mi) {
            const GroupMember& m = g.members[static_cast<std::size_t>(mi)];
            at::Tensor phi = at::mul(profiles[h][static_cast<std::size_t>(mi)], sigma);
            if (m.is_average) {
                averages[m.index] = shrink_toward(
                    averages[m.index], target, phi,
                    "Slingshot curves: shrunk average curve of lineage group " + one_based(m.index));
                averages[m.index].squared_distance = at::Tensor();
            } else {
                states[m.index] = shrink_toward(
                    states[m.index], target, phi,
                    "Slingshot curves: shrunk curve of lineage " + one_based(m.index));
                keep_state(states[m.index], m.index);
            }
        };
        if (!x_.is_cpu() || member_count < 2 || bridge::host_threads() < 2) {
            for (int64_t mi = 0; mi < member_count; ++mi) shrink_member(mi);
        } else {
            std::vector<std::exception_ptr> failures(static_cast<std::size_t>(member_count));
            tnx_traj::ItemWarningLogs warnings(failures.size());
            bridge::parallel_for(0, member_count, 1, [&](int64_t m0, int64_t m1) {
                const tnx_traj::HostArithmeticScope arithmetic;
                for (int64_t mi = m0; mi < m1; ++mi) {
                    const tnx_traj::WarningScope scope(warnings.item(static_cast<std::size_t>(mi)));
                    try {
                        shrink_member(mi);
                    } catch (...) {
                        failures[static_cast<std::size_t>(mi)] = std::current_exception();
                    }
                }
            });
            for (std::size_t mi = 0; mi < failures.size(); ++mi) {
                warnings.collect(mi);
                if (failures[mi]) std::rethrow_exception(failures[mi]);
            }
        }
    }
}

Result CurveFitter::run(Trace* trace) {
    const int64_t n_groups = static_cast<int64_t>(groups_.size());
    // Initial weights and states. A state holds its weights and squared distances as columns of
    // the n x L matrices, which are kept once. The segments that hold no tensor are released before the plan of the
    // stage (Services::release_cache): a segment of an earlier stage that held no tensor took a block of the layout
    // first, which the plan places in a new segment (for 1,136,218 cells and 6 lineages the first block split such a
    // segment of 88 MiB, and the projection of all cells in the first curve needed 14 MiB more than the plan, refused
    // after the stage began). The release changes neither the room of a plan (it counts those segments as room) nor
    // the free blocks of the segments that hold tensors, in which a plan places blocks.
    if (!x_.is_cpu()) release_cache();
    require_room();
    make_fixed_layout();
    at::Tensor weights = initial_weights();
    std::vector<CurveState> states;
    states.reserve(lineages_.size());
    for (int64_t l = 0; l < n_lineages_; ++l) {
        states.push_back(initial_state(l, weights.select(1, l)));
        keep_state(states.back(), l);
    }
    at::Tensor distances = kept_distances(states);
    int loss_slot = 0;
    at::Tensor previous_loss = kept_loss(loss(distances, weights), loss_slot);
    if (trace != nullptr) {
        trace->initial = traced(states);
        trace->initial_loss = previous_loss.item<double>();
        trace->iterations.clear();
    }

    // Iterations.
    std::vector<char> active(static_cast<std::size_t>(n_groups), 1);
    std::vector<BreakEvent> breaks;
    int64_t iterations = 0;
    for (int64_t t = 1; t <= opt_.max_iterations; ++t) {
        IterationTrace* it = nullptr;
        if (trace != nullptr) {
            trace->iterations.emplace_back();
            it = &trace->iterations.back();
            it->smoothed.resize(states.size());
        }
        // The weights and distances before the update are held only by the states until they are
        // fitted again.
        weights = update_weights(distances, weights, next_weights());
        distances = at::Tensor();
        // (the segments that the temporaries of the update leave without a tensor are released before the fits: the
        // update splits its steps to the room and the ranked quantiles to the keys of the distances, so the segments
        // that it leaves are not known before the stage; a fit that took them needed less than its plan, which counts
        // it beside the layout alone: for 70,000 cells and 20 lineages a call that the plan refused at 48 pages ran
        // there, and at 47 with plans that counted on more room)
        if (fixed_layout()) release_cache();
        fit_lineages(states, weights, it, t);
        if (it != nullptr) it->projected = traced(states);
        if (opt_.shrink > 0.0 && n_groups > 0) shrink(t, states, active, breaks);
        distances = kept_distances(states);
        loss_slot = 1 - loss_slot;
        const at::Tensor current_loss = kept_loss(loss(distances, weights), loss_slot);
        if (it != nullptr) {
            it->states = traced(states);
            it->loss = current_loss.item<double>();
        }
        iterations = t;
        // |L_{t-1} - L_t| <= threshold * L_{t-1}, evaluated on the device.
        const at::Tensor change = at::abs(at::sub(previous_loss, current_loss));
        const at::Tensor tolerance = at::mul(threshold_, previous_loss);
        previous_loss = current_loss;
        if (flag(at::le(change, tolerance))) break;
    }

    // Final weights (no further fitting) and outputs.
    const at::Tensor final_weights = update_weights(distances, weights, next_weights());
    Result r;
    if (fixed_layout()) {
        // (the outputs: the raw pseudotime in a block of its own, the pseudotime in the block of the weights before
        // the final update, beside the flags of the final weights; the distances, polygons and orders are those of
        // the states)
        const int64_t L = n_lineages_;
        require_phase({8 * n_ * L, n_ * L}, "Slingshot curves: the outputs of " + std::to_string(L) + " lineages for " +
                                                std::to_string(n_) + " cells");
        at::Tensor raw = at::empty({n_, L}, f64_);
        raw.copy_(pseudotimes_.t());
        at::Tensor pseudotime = weights_[1 - weights_now_];
        states.clear();
        weights = at::Tensor();
        at::where_out(pseudotime, final_weights > 0, raw, na_);
        r.raw_pseudotime = raw;
        r.pseudotime = pseudotime;
        r.polygons = polygons_;
        r.orders = orders_;
        pseudotimes_ = at::Tensor();
        polygons_ = at::Tensor();
        orders_ = at::Tensor();
        losses_ = at::Tensor();
        for (int i = 0; i < 2; ++i) weights_[i] = at::Tensor();
        distances_ = at::Tensor();
    } else {
        r.raw_pseudotime = stack_column(states, &CurveState::pseudotime).contiguous();
        std::vector<at::Tensor> polygons, orders;
        for (const CurveState& s : states) {
            polygons.push_back(s.polygon);
            orders.push_back(s.order);
        }
        r.polygons = at::stack(polygons, 0).contiguous();
        r.orders = at::stack(orders, 0).contiguous();
        // The pseudotimes and weights of the states are not needed any more.
        states.clear();
        weights = at::Tensor();
        r.pseudotime = at::where(final_weights > 0, r.raw_pseudotime, na_).contiguous();
    }
    r.weights = final_weights;
    r.squared_distances = distances;
    r.iterations = iterations;
    r.groups = groups_;
    r.breaks = std::move(breaks);
    return r;
}

}  // namespace

Result fit_lineage_curves(const Inputs& inputs, const Options& options, const Services& services,
                          Trace* trace) {
    check_arguments(inputs, options, services);
    std::vector<Group> groups = lineage_groups(
        inputs.lineages, inputs.membership.defined() ? inputs.membership.size(1) : inputs.n_clusters);
    CurveFitter fitter(inputs, options, services, std::move(groups));
    return fitter.run(trace);
}

}  // namespace tnx_pt::curves
