// Host projection onto a polygonal curve and stable ordering.
//
// Compile with -ffp-contract=off, no fast-math.
#include "curve_projection.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "../common/host_arithmetic.h"
#include "../common/parallel_ranges.h"
#include "curve_leaf.h"
#include "curve_projection_core.h"

namespace tnx_traj::curve {

namespace {

bool all_finite(const double* values, int64_t count) {
    for (int64_t i = 0; i < count; ++i)
        if (!detail::finite(values[i])) return false;
    return true;
}

double largest_magnitude(const double* values, int64_t count) {
    double largest = 0.0;
    for (int64_t i = 0; i < count; ++i) largest = std::max(largest, std::fabs(values[i]));
    return largest;
}

// The culling tree of the projection (curve_projection_core.h): the segments in leaves of
// k_fanout consecutive segments, the leaves in nodes of k_fanout consecutive leaves, and so on
// up to at most k_fanout nodes at the top. Each node has the center of the bounding box of the
// vertices of its segments and the radius of the ball around it that holds them.
constexpr int64_t k_fanout = 32;

struct CullTree {
    int64_t d = 0;
    std::vector<int64_t> offset;   // first node of each level (level 0: the leaves)
    std::vector<int64_t> count;    // nodes of each level
    std::vector<int64_t> span;     // segments of a full node of each level
    std::vector<double> center;    // nodes x d
    std::vector<double> radius;    // nodes
    // The segments of each leaf, coordinate-major (curve_leaf.h): start and direction
    // (leaves x d x k_fanout) and squared length (leaves x k_fanout; 0 for unused slots).
    std::vector<double> leaf_start, leaf_direction, leaf_length;
};

static_assert(k_fanout == leaf::k_leaf, "a leaf of the culling tree is a leaf of curve_leaf.h");

CullTree build_cull_tree(const double* s, const double* delta, const double* length, int64_t d,
                         int64_t segments, double magnitude) {
    CullTree tree;
    tree.d = d;
    const int64_t leaves = (segments + k_fanout - 1) / k_fanout;
    tree.leaf_start.assign(static_cast<size_t>(leaves * d * k_fanout), 0.0);
    tree.leaf_direction.assign(static_cast<size_t>(leaves * d * k_fanout), 0.0);
    tree.leaf_length.assign(static_cast<size_t>(leaves * k_fanout), 0.0);
    for (int64_t k = 0; k < segments; ++k) {
        const int64_t leaf = k / k_fanout, slot = k % k_fanout;
        for (int64_t c = 0; c < d; ++c) {
            tree.leaf_start[static_cast<size_t>((leaf * d + c) * k_fanout + slot)] = s[k * d + c];
            tree.leaf_direction[static_cast<size_t>((leaf * d + c) * k_fanout + slot)] = delta[k * d + c];
        }
        tree.leaf_length[static_cast<size_t>(leaf * k_fanout + slot)] = length[k];
    }
    int64_t nodes = 0;
    for (int64_t span = k_fanout;; span *= k_fanout) {
        const int64_t level_count = (segments + span - 1) / span;
        tree.offset.push_back(nodes);
        tree.count.push_back(level_count);
        tree.span.push_back(span);
        nodes += level_count;
        if (level_count <= k_fanout) break;
    }
    tree.center.resize(static_cast<size_t>(nodes * d));
    tree.radius.resize(static_cast<size_t>(nodes));
    for (size_t level = 0; level < tree.count.size(); ++level) {
        const int64_t span = tree.span[level];
        for (int64_t b = 0; b < tree.count[level]; ++b) {
            const int64_t v0 = b * span, v1 = std::min((b + 1) * span, segments);   // vertices v0..v1
            double* c = tree.center.data() + (tree.offset[level] + b) * d;
            for (int64_t j = 0; j < d; ++j) {
                double lo = s[v0 * d + j], hi = lo;
                for (int64_t v = v0 + 1; v <= v1; ++v) {
                    lo = std::min(lo, s[v * d + j]);
                    hi = std::max(hi, s[v * d + j]);
                }
                c[j] = 0.5 * lo + 0.5 * hi;
            }
            double largest = 0.0;
            for (int64_t v = v0; v <= v1; ++v) {
                double sum = 0.0;
                for (int64_t j = 0; j < d; ++j) {
                    const double diff = s[v * d + j] - c[j];
                    sum += diff * diff;
                }
                largest = std::max(largest, std::sqrt(sum));
            }
            tree.radius[static_cast<size_t>(tree.offset[level] + b)] = detail::cull_radius(largest, d, magnitude);
        }
    }
    return tree;
}

struct StackEntry {
    double bound;
    int32_t level;
    int64_t node;
};

// Projection step 3 for one point with the culling tree: the nodes nearest first (the children
// of a node by increasing bound), every node that its bound excludes skipped, the segments of the
// remaining leaves compared by (squared distance, segment index) with the leaf kernels of this
// CPU (curve_leaf.h, the same result in every form). Returns false when no segment of positive
// length gives a candidate.
bool project_point_culled(const double* x, int64_t d, const double* s, const double* delta,
                          const CullTree& tree, const leaf::Kernels& kernels, double e,
                          double e_magnitude, std::vector<StackEntry>& stack, double* q,
                          double* distance_out, double* key_out) {
    using namespace detail;
    leaf::Best found{double_of(k_pos_inf_bits), -1, 0.0, true};
    const double& best = found.distance;
    auto push_children = [&](int32_t level, int64_t first, int64_t last) {   // nodes [first, last) of level
        const size_t base = stack.size();
        for (int64_t b = first; b < last; ++b) {
            const int64_t global = tree.offset[static_cast<size_t>(level)] + b;
            stack.push_back(StackEntry{cull_lower_bound(x, d, tree.center.data() + global * d,
                                                        tree.radius[static_cast<size_t>(global)], e, e_magnitude),
                                       level, b});
        }
        // Largest bound deepest, so that the nearest node is taken first.
        std::sort(stack.begin() + static_cast<std::ptrdiff_t>(base), stack.end(),
                  [](const StackEntry& a, const StackEntry& b) { return a.bound > b.bound; });
    };
    stack.clear();
    const int32_t top = static_cast<int32_t>(tree.count.size()) - 1;
    push_children(top, 0, tree.count[static_cast<size_t>(top)]);
    while (!stack.empty()) {
        const StackEntry entry = stack.back();
        stack.pop_back();
        if (cull_excludes(entry.bound, e, best)) continue;
        if (entry.level == 0) {
            const size_t leaf = static_cast<size_t>(entry.node);
            kernels.evaluate(x, d, tree.leaf_start.data() + leaf * d * k_fanout,
                             tree.leaf_direction.data() + leaf * d * k_fanout,
                             tree.leaf_length.data() + leaf * k_fanout, entry.node * k_fanout, &found);
        } else {
            const int32_t child = entry.level - 1;
            push_children(child, entry.node * k_fanout,
                          std::min((entry.node + 1) * k_fanout, tree.count[static_cast<size_t>(child)]));
        }
    }
    if (!found.finite || found.segment < 0) return false;
    projection_result(d, s, delta, found.segment, found.fraction, found.distance, q, distance_out, key_out);
    return true;
}

}  // namespace

Status project_onto_polyline_host(const double* x, int64_t n, int64_t d, const double* curve,
                                  int64_t m, double stretch, double* projected, int64_t* order,
                                  double* lambda, double* point_distance, double* dist,
                                  Diagnostics* diagnostics) {
    using namespace detail;
    try {
        if (n < 0 || m < 0 || d < 1) return Status::invalid_argument;
        if (n < 1 || m < 2) return Status::unsupported;  // before the pointer checks: empty arrays may be null
        if (!x || !curve || !projected || !order || !lambda || !point_distance || !dist)
            return Status::invalid_argument;
        const uint64_t stretch_bits = bits_of(stretch);
        if (!is_finite_bits(stretch_bits) || (stretch < 0.0)) return Status::unsupported;
        if (!all_finite(x, n * d) || !all_finite(curve, m * d)) return Status::unsupported;

        // Step 1: stretched copy of the curve.
        std::vector<double> s(curve, curve + m * d);
        if (stretch > 0.0)
            for (int64_t c = 0; c < d; ++c)
                stretch_endpoints(curve, m, d, c, stretch, &s[c], &s[(m - 1) * d + c]);

        // Step 2: segments.
        const int64_t segments = m - 1;
        std::vector<double> delta(static_cast<size_t>(segments * d));
        std::vector<double> length(static_cast<size_t>(segments));
        bool any_positive = false;
        for (int64_t k = 0; k < segments; ++k) {
            length[k] = segment_setup(s.data(), d, k, &delta[k * d]);
            if (!finite(length[k])) return Status::unsupported;
            if (length[k] > 0.0) any_positive = true;
        }
        if (!any_positive) return Status::unsupported;

        // Step 3: closest point of every point. Points are independent and each one is
        // computed by the same sequential arithmetic, so the threads do not change bits. Curves
        // of more than k_fanout segments skip the segment groups that the culling bound excludes
        // (curve_projection_core.h) when every coordinate is at most k_cull_magnitude_limit;
        // the result is the first minimum of the scan of all segments.
        std::vector<double> key(static_cast<size_t>(n));
        const double magnitude = std::max(largest_magnitude(x, n * d), largest_magnitude(s.data(), m * d));
        const bool cull = segments > k_fanout && magnitude <= k_cull_magnitude_limit;
        const CullTree tree =
            cull ? build_cull_tree(s.data(), delta.data(), length.data(), d, segments, magnitude) : CullTree{};
        Status form_status = Status::ok;
        std::string form_message;
        const leaf::Kernels* kernels = leaf::select(&form_status, &form_message);
        if (kernels == nullptr) {
            if (diagnostics != nullptr) diagnostics->message = form_message;
            return form_status;
        }
        const double e = cull_margin(d), e_magnitude = e * magnitude;
        std::atomic<int> failed{0}, thrown{0};
        // (on the threads of the host pool, parallel_ranges, in ranges of at least 4,096 point-segment pairs; the
        // stop of a host call ends the loop with Stopped, which this function answers as an internal error, and the
        // entry raises the pending KeyboardInterrupt instead)
        parallel_ranges(n, host_call_threads(), std::max<int64_t>(1, 4096 / std::max<int64_t>(segments, 1)),
                        [&](int64_t i0, int64_t i1) {
            // Every thread computes in the default floating-point state.
            const HostArithmeticScope arithmetic;
            std::vector<StackEntry> stack;
            for (int64_t i = i0; i < i1; ++i) {
                // An exception must not leave the iteration (the stack of the culled search
                // allocates). It is recorded here and answered after the loop.
                try {
                    const bool ok =
                        cull ? project_point_culled(x + i * d, d, s.data(), delta.data(), tree, *kernels,
                                                    e, e_magnitude, stack, projected + i * d,
                                                    &point_distance[i], &key[i])
                             : project_point(x + i * d, d, s.data(), delta.data(), length.data(), segments,
                                             projected + i * d, &point_distance[i], &key[i]);
                    if (!ok) failed.store(1, std::memory_order_relaxed);
                } catch (...) {
                    thrown.store(1, std::memory_order_relaxed);
                }
            }
        });
        if (thrown.load()) return Status::internal_error;
        if (failed.load()) return Status::unsupported;

        // Step 4: the index sequence 0..n-1 sorted by std::sort with the comparison
        // key[a] < key[b]. Inside equal-key runs the order is the one the host standard
        // library gives (the release is validated with GCC 13); the host never reports
        // a tie conflict.
        std::iota(order, order + n, int64_t{0});
        std::sort(order, order + n, [&key](int64_t a, int64_t b) { return key[a] < key[b]; });

        // Step 5: arc length along the order.
        double arc = 0.0;
        lambda[order[0]] = arc;
        for (int64_t r = 1; r < n; ++r) {
            arc = op_add(arc, arc_increment(projected + order[r] * d,
                                            projected + order[r - 1] * d, d));
            lambda[order[r]] = arc;
        }
        if (!finite(arc)) return Status::unsupported;

        // Step 6: total squared distance (sequential binary64 sum in input order).
        double total = 0.0;
        for (int64_t i = 0; i < n; ++i) total = op_add(total, point_distance[i]);
        *dist = total;
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

void stable_order_host(const double* x, int64_t n, bool decreasing, int64_t* order) {
    if (n <= 0) return;
    // Keys are recomputed in the comparison so that this function allocates no key array
    // (std::stable_sort still completes, with more comparisons, without a temporary buffer).
    std::iota(order, order + n, int64_t{0});
    std::stable_sort(order, order + n, [x, decreasing](int64_t a, int64_t b) {
        return detail::order_key(x[a], decreasing) < detail::order_key(x[b], decreasing);
    });
}

}  // namespace tnx_traj::curve
