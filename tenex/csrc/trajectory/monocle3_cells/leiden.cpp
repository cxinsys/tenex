// Leiden community detection with the CPM quality (leiden.h). Build with -ffp-contract=off: the gains of the
// moves are compared after each product and sum is rounded on its own.
#include "leiden.h"

#include <algorithm>
#include <cfloat>
#include <new>
#include <random>

#include "../common/host_loops.h"

namespace tnx_traj::mcells {
namespace {

// An undirected multigraph of one level: edge e joins hi[e] >= lo[e]. The neighbor list of a node v holds the
// edges with hi = v by lo ascending, then the edges with lo = v by hi ascending (parallel edges by edge id
// descending in both parts); a loop appears in both parts.
struct LevelGraph {
    int64_t n = 0;
    std::vector<int32_t> hi, lo;
    std::vector<double> weight;
    std::vector<int64_t> size;          // node sizes (cells)
    std::vector<double> self_weight;    // the weight of a loop of the node, 0 without one
    std::vector<int64_t> adj_ptr;
    std::vector<int32_t> adj_node, adj_edge;

    int64_t edges() const { return static_cast<int64_t>(hi.size()); }

    void finish() {
        const int64_t m = edges();
        // edges by id descending, then stable counting sorts: by lo then by hi (part 1), by hi then by lo (part 2)
        std::vector<int32_t> order(static_cast<size_t>(m)), tmp(static_cast<size_t>(m));
        for (int64_t e = 0; e < m; ++e) order[static_cast<size_t>(e)] = static_cast<int32_t>(m - 1 - e);
        std::vector<int64_t> count(static_cast<size_t>(n + 1));
        auto sort_by = [&](const std::vector<int32_t>& in, const std::vector<int32_t>& key, std::vector<int32_t>& out) {
            std::fill(count.begin(), count.end(), 0);
            for (const int32_t e : in) ++count[static_cast<size_t>(key[static_cast<size_t>(e)] + 1)];
            for (int64_t v = 0; v < n; ++v) count[static_cast<size_t>(v + 1)] += count[static_cast<size_t>(v)];
            for (const int32_t e : in) out[static_cast<size_t>(count[static_cast<size_t>(key[static_cast<size_t>(e)])]++)] = e;
        };
        std::vector<int32_t> part1(static_cast<size_t>(m)), part2(static_cast<size_t>(m));
        sort_by(order, lo, tmp);
        sort_by(tmp, hi, part1);
        sort_by(order, hi, tmp);
        sort_by(tmp, lo, part2);
        std::vector<int64_t> degree(static_cast<size_t>(n + 1), 0);
        for (int64_t e = 0; e < m; ++e) {
            ++degree[static_cast<size_t>(hi[static_cast<size_t>(e)] + 1)];
            ++degree[static_cast<size_t>(lo[static_cast<size_t>(e)] + 1)];
        }
        adj_ptr.assign(static_cast<size_t>(n + 1), 0);
        for (int64_t v = 0; v < n; ++v) adj_ptr[static_cast<size_t>(v + 1)] = adj_ptr[static_cast<size_t>(v)] + degree[static_cast<size_t>(v + 1)];
        adj_node.assign(static_cast<size_t>(2 * m), 0);
        adj_edge.assign(static_cast<size_t>(2 * m), 0);
        std::vector<int64_t> fill(adj_ptr.begin(), adj_ptr.end() - 1);
        for (const int32_t e : part1) {
            const int32_t v = hi[static_cast<size_t>(e)];
            const int64_t at = fill[static_cast<size_t>(v)]++;
            adj_node[static_cast<size_t>(at)] = lo[static_cast<size_t>(e)];
            adj_edge[static_cast<size_t>(at)] = e;
        }
        for (const int32_t e : part2) {
            const int32_t v = lo[static_cast<size_t>(e)];
            const int64_t at = fill[static_cast<size_t>(v)]++;
            adj_node[static_cast<size_t>(at)] = hi[static_cast<size_t>(e)];
            adj_edge[static_cast<size_t>(at)] = e;
        }
        self_weight.assign(static_cast<size_t>(n), 0.0);
        std::vector<char> has_loop(static_cast<size_t>(n), 0);
        for (int64_t e = 0; e < m; ++e)
            if (hi[static_cast<size_t>(e)] == lo[static_cast<size_t>(e)] && !has_loop[static_cast<size_t>(hi[static_cast<size_t>(e)])]) {
                has_loop[static_cast<size_t>(hi[static_cast<size_t>(e)])] = 1;
                self_weight[static_cast<size_t>(hi[static_cast<size_t>(e)])] = weight[static_cast<size_t>(e)];
            }
    }
};

// A partition of a level graph: labels, label count K (one more than the largest label in use), the node count and
// size of every label, and a stack of the empty labels.
struct Partition {
    std::vector<int32_t> label;
    int64_t k = 0;
    std::vector<int64_t> count, size;
    std::vector<int32_t> empty;

    void recompute(const LevelGraph& g) {
        int32_t top = -1;
        for (const int32_t c : label) top = std::max(top, c);
        k = static_cast<int64_t>(top) + 1;
        count.assign(static_cast<size_t>(k), 0);
        size.assign(static_cast<size_t>(k), 0);
        for (int64_t v = 0; v < g.n; ++v) {
            ++count[static_cast<size_t>(label[static_cast<size_t>(v)])];
            size[static_cast<size_t>(label[static_cast<size_t>(v)])] += g.size[static_cast<size_t>(v)];
        }
        empty.clear();
        for (int64_t c = 0; c < k; ++c)
            if (count[static_cast<size_t>(c)] == 0) empty.push_back(static_cast<int32_t>(c));
    }

    // Labels by (size descending, node count descending, label ascending) relabeled from 0, empty labels dropped.
    void relabel_by_size(const LevelGraph& g) {
        std::vector<int32_t> order(static_cast<size_t>(k));
        for (int64_t c = 0; c < k; ++c) order[static_cast<size_t>(c)] = static_cast<int32_t>(c);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (size[static_cast<size_t>(a)] != size[static_cast<size_t>(b)]) return size[static_cast<size_t>(a)] > size[static_cast<size_t>(b)];
            if (count[static_cast<size_t>(a)] != count[static_cast<size_t>(b)]) return count[static_cast<size_t>(a)] > count[static_cast<size_t>(b)];
            return a < b;
        });
        std::vector<int32_t> renamed(static_cast<size_t>(k));
        for (int64_t i = 0; i < k; ++i) renamed[static_cast<size_t>(order[static_cast<size_t>(i)])] = static_cast<int32_t>(i);
        for (auto& c : label) c = renamed[static_cast<size_t>(c)];
        recompute(g);
    }

    // An empty label (a new one when none is left), kept on the stack.
    int32_t request_empty() {
        if (empty.empty()) {
            const int32_t c = static_cast<int32_t>(k++);
            count.push_back(0);
            size.push_back(0);
            empty.push_back(c);
        }
        return empty.back();
    }

    void move(int64_t v, int32_t to, int64_t node_size) {
        const int32_t from = label[static_cast<size_t>(v)];
        --count[static_cast<size_t>(from)];
        size[static_cast<size_t>(from)] -= node_size;
        if (count[static_cast<size_t>(from)] == 0) empty.push_back(from);
        if (count[static_cast<size_t>(to)] == 0) {
            // an empty label sits on the stack exactly once (pushed when its last node leaves, or when it is
            // created, and taken off here when it gains a node), so the first match is the only one
            const auto slot = std::find(empty.begin(), empty.end(), to);
            if (slot != empty.end()) empty.erase(slot);
        }
        ++count[static_cast<size_t>(to)];
        size[static_cast<size_t>(to)] += node_size;
        label[static_cast<size_t>(v)] = to;
    }
};

// The generator of the shuffles: one 32-bit output per draw, scaled to [0, hi].
class Shuffler {
public:
    explicit Shuffler(uint32_t seed) : mt_(seed == 0 ? 4357u : seed) {}
    int64_t up_to(int64_t hi) {
        const double r = static_cast<double>(mt_()) / 4294967296.0;
        return static_cast<int64_t>(r * static_cast<double>(hi + 1));
    }
    void shuffle(std::vector<int32_t>& list) {
        const int64_t n = static_cast<int64_t>(list.size());
        for (int64_t idx = n - 1; idx >= 1; --idx) std::swap(list[static_cast<size_t>(idx)], list[static_cast<size_t>(up_to(idx))]);
    }

private:
    std::mt19937 mt_;
};

// The weights from a node to the labels of its neighbors, in the order of first appearance in its neighbor list.
class LabelWeights {
public:
    explicit LabelWeights(int64_t capacity) : weight_(static_cast<size_t>(capacity) + 1, 0.0), seen_(static_cast<size_t>(capacity) + 1, 0) {}
    void grow(int64_t capacity) {
        if (static_cast<int64_t>(weight_.size()) <= capacity) {
            weight_.resize(static_cast<size_t>(capacity) + 1, 0.0);
            seen_.resize(static_cast<size_t>(capacity) + 1, 0);
        }
    }
    // Over the entries of v whose neighbor passes `keep`.
    template <class Keep>
    void collect(const LevelGraph& g, const std::vector<int32_t>& label, int64_t v, const Keep& keep) {
        for (const int32_t c : labels_) {
            weight_[static_cast<size_t>(c)] = 0.0;
            seen_[static_cast<size_t>(c)] = 0;
        }
        labels_.clear();
        for (int64_t a = g.adj_ptr[static_cast<size_t>(v)]; a < g.adj_ptr[static_cast<size_t>(v + 1)]; ++a) {
            const int32_t u = g.adj_node[static_cast<size_t>(a)];
            if (!keep(u)) continue;
            const int32_t c = label[static_cast<size_t>(u)];
            double w = g.weight[static_cast<size_t>(g.adj_edge[static_cast<size_t>(a)])];
            if (u == v) w = w / 2.0;
            if (!seen_[static_cast<size_t>(c)]) {
                seen_[static_cast<size_t>(c)] = 1;
                labels_.push_back(c);
            }
            weight_[static_cast<size_t>(c)] += w;
        }
    }
    const std::vector<int32_t>& labels() const { return labels_; }
    double to(int32_t c) const { return seen_[static_cast<size_t>(c)] ? weight_[static_cast<size_t>(c)] : 0.0; }

private:
    std::vector<double> weight_;
    std::vector<char> seen_;
    std::vector<int32_t> labels_;
};

// The CPM gain of moving node v (size sv, loop weight sw) from label A to label B.
inline double move_gain(double x_a, double x_b, double sv, double sw, double s_a, double s_b, double gamma) {
    const double p_a = sv * (((2.0 * s_a) - sv) - 1.0);
    const double old_term = ((x_a + x_a) - sw) - (gamma * p_a);
    const double p_b = sv * (((2.0 * s_b) + sv) - 1.0);
    const double new_term = ((x_b + x_b) + sw) - (gamma * p_b);
    return 0.0 + 1.0 * (new_term - old_term);
}

void local_moving_pass(const LevelGraph& g, Partition* p, Shuffler* random, double gamma, LabelWeights* weights) {
    const int64_t n = g.n;
    std::vector<int32_t> order(static_cast<size_t>(n));
    for (int64_t v = 0; v < n; ++v) order[static_cast<size_t>(v)] = static_cast<int32_t>(v);
    random->shuffle(order);
    std::vector<int32_t> queue(static_cast<size_t>(n));
    int64_t head = 0, queued = n;
    for (int64_t i = 0; i < n; ++i) queue[static_cast<size_t>(i)] = order[static_cast<size_t>(i)];
    std::vector<char> stable(static_cast<size_t>(n), 0);
    std::vector<int32_t> candidates;
    int64_t steps = 0;
    while (queued > 0) {
        if ((++steps & 0xFFFF) == 0) throw_if_stopped();
        const int32_t v = queue[static_cast<size_t>(head)];
        head = head + 1 == n ? 0 : head + 1;
        --queued;
        const int32_t a = p->label[static_cast<size_t>(v)];
        weights->collect(g, p->label, v, [](int32_t) { return true; });
        candidates.assign(weights->labels().begin(), weights->labels().end());
        if (p->count[static_cast<size_t>(a)] > 1) {
            candidates.push_back(p->request_empty());
            weights->grow(p->k);
        }
        const double sv = static_cast<double>(g.size[static_cast<size_t>(v)]);
        const double sw = g.self_weight[static_cast<size_t>(v)];
        const double x_a = weights->to(a);
        const double s_a = static_cast<double>(p->size[static_cast<size_t>(a)]);
        int32_t best = a;
        double best_gain = 10.0 * DBL_EPSILON;
        for (const int32_t b : candidates) {
            const double gain = b == a ? 0.0 : move_gain(x_a, weights->to(b), sv, sw, s_a,
                                                         static_cast<double>(p->size[static_cast<size_t>(b)]), gamma);
            if (gain > best_gain) {
                best = b;
                best_gain = gain;
            }
        }
        stable[static_cast<size_t>(v)] = 1;
        if (best != a) {
            p->move(v, best, g.size[static_cast<size_t>(v)]);
            for (int64_t e = g.adj_ptr[static_cast<size_t>(v)]; e < g.adj_ptr[static_cast<size_t>(v + 1)]; ++e) {
                const int32_t u = g.adj_node[static_cast<size_t>(e)];
                if (stable[static_cast<size_t>(u)] && p->label[static_cast<size_t>(u)] != best) {
                    stable[static_cast<size_t>(u)] = 0;
                    queue[static_cast<size_t>((head + queued) % n)] = u;
                    ++queued;
                }
            }
        }
    }
    p->relabel_by_size(g);
}

Partition refine(const LevelGraph& g, const Partition& constraint, Shuffler* random, double gamma,
                 LabelWeights* weights) {
    const int64_t n = g.n;
    Partition r;
    r.label.resize(static_cast<size_t>(n));
    for (int64_t v = 0; v < n; ++v) r.label[static_cast<size_t>(v)] = static_cast<int32_t>(v);
    r.recompute(g);
    std::vector<int32_t> order(static_cast<size_t>(n));
    for (int64_t v = 0; v < n; ++v) order[static_cast<size_t>(v)] = static_cast<int32_t>(v);
    random->shuffle(order);
    int64_t steps = 0;
    for (const int32_t v : order) {
        if ((++steps & 0xFFFF) == 0) throw_if_stopped();
        const int32_t a = r.label[static_cast<size_t>(v)];
        if (r.count[static_cast<size_t>(a)] != 1) continue;
        const int32_t community = constraint.label[static_cast<size_t>(v)];
        weights->collect(g, r.label, v, [&](int32_t u) { return constraint.label[static_cast<size_t>(u)] == community; });
        const double sv = static_cast<double>(g.size[static_cast<size_t>(v)]);
        const double sw = g.self_weight[static_cast<size_t>(v)];
        const double x_a = weights->to(a);
        const double s_a = static_cast<double>(r.size[static_cast<size_t>(a)]);
        int32_t best = a;
        double best_gain = 0.0;
        for (const int32_t b : weights->labels()) {
            const double gain = b == a ? 0.0 : move_gain(x_a, weights->to(b), sv, sw, s_a,
                                                         static_cast<double>(r.size[static_cast<size_t>(b)]), gamma);
            if (gain >= best_gain) {
                best = b;
                best_gain = gain;
            }
        }
        if (best != a) r.move(v, best, g.size[static_cast<size_t>(v)]);
    }
    r.relabel_by_size(g);
    return r;
}

// The graph of the refined communities, and its partition by the labels of the constraint.
void aggregate(const LevelGraph& g, const Partition& refined, const Partition& constraint, LevelGraph* out,
               Partition* out_partition) {
    const int64_t k = refined.k;
    std::vector<int64_t> ptr(static_cast<size_t>(k + 1), 0);
    for (int64_t v = 0; v < g.n; ++v) ++ptr[static_cast<size_t>(refined.label[static_cast<size_t>(v)] + 1)];
    for (int64_t c = 0; c < k; ++c) ptr[static_cast<size_t>(c + 1)] += ptr[static_cast<size_t>(c)];
    std::vector<int32_t> members(static_cast<size_t>(g.n));
    {
        std::vector<int64_t> fill(ptr.begin(), ptr.end() - 1);
        for (int64_t v = 0; v < g.n; ++v)
            members[static_cast<size_t>(fill[static_cast<size_t>(refined.label[static_cast<size_t>(v)])]++)] = static_cast<int32_t>(v);
    }
    LevelGraph next;
    next.n = k;
    next.size.assign(refined.size.begin(), refined.size.begin() + k);
    std::vector<double> sum(static_cast<size_t>(k), 0.0);
    std::vector<char> seen(static_cast<size_t>(k), 0);
    std::vector<int32_t> targets;
    for (int64_t c = 0; c < k; ++c) {
        targets.clear();
        for (int64_t i = ptr[static_cast<size_t>(c)]; i < ptr[static_cast<size_t>(c + 1)]; ++i) {
            const int32_t v = members[static_cast<size_t>(i)];
            for (int64_t a = g.adj_ptr[static_cast<size_t>(v)]; a < g.adj_ptr[static_cast<size_t>(v + 1)]; ++a) {
                const int32_t e = g.adj_edge[static_cast<size_t>(a)];
                if (g.hi[static_cast<size_t>(e)] != v) continue;
                const int32_t d = refined.label[static_cast<size_t>(g.lo[static_cast<size_t>(e)])];
                double value = g.weight[static_cast<size_t>(e)];
                if (g.hi[static_cast<size_t>(e)] == g.lo[static_cast<size_t>(e)]) value = value / 2.0;
                if (!seen[static_cast<size_t>(d)]) {
                    seen[static_cast<size_t>(d)] = 1;
                    targets.push_back(d);
                }
                sum[static_cast<size_t>(d)] += value;
            }
        }
        for (const int32_t d : targets) {
            next.hi.push_back(static_cast<int32_t>(std::max<int64_t>(c, d)));
            next.lo.push_back(static_cast<int32_t>(std::min<int64_t>(c, d)));
            next.weight.push_back(sum[static_cast<size_t>(d)]);
            sum[static_cast<size_t>(d)] = 0.0;
            seen[static_cast<size_t>(d)] = 0;
        }
    }
    next.finish();
    Partition p;
    p.label.assign(static_cast<size_t>(k), 0);
    for (int64_t c = 0; c < k; ++c)
        p.label[static_cast<size_t>(c)] = constraint.label[static_cast<size_t>(members[static_cast<size_t>(ptr[static_cast<size_t>(c)])])];
    p.recompute(next);
    *out = std::move(next);
    *out_partition = std::move(p);
}

}  // namespace

Status leiden_cpm(int64_t vertex_count, const std::vector<int32_t>& from, const std::vector<int32_t>& to,
                  const LeidenSettings& settings, LeidenResult* out, Diagnostics* diagnostics) {
    if (out == nullptr || vertex_count < 1 || from.size() != to.size() || settings.iterations < 1 ||
        !(settings.resolution > 0.0))
        return Status::invalid_argument;
    if (vertex_count > 2147483647LL || static_cast<int64_t>(from.size()) > 1073741823LL) return Status::unsupported;
    try {
        LevelGraph base;
        base.n = vertex_count;
        const int64_t m = static_cast<int64_t>(from.size());
        base.hi.resize(static_cast<size_t>(m));
        base.lo.resize(static_cast<size_t>(m));
        base.weight.assign(static_cast<size_t>(m), 1.0);
        for (int64_t e = 0; e < m; ++e) {
            const int32_t a = from[static_cast<size_t>(e)], b = to[static_cast<size_t>(e)];
            if (a < 0 || b < 0 || a >= vertex_count || b >= vertex_count) return Status::invalid_argument;
            base.hi[static_cast<size_t>(e)] = std::max(a, b);
            base.lo[static_cast<size_t>(e)] = std::min(a, b);
        }
        base.size.assign(static_cast<size_t>(vertex_count), 1);
        base.finish();
        double total = 0.0;
        for (int64_t e = 0; e < m; ++e) total = total + base.weight[static_cast<size_t>(e)];
        if (total == 0.0) {
            if (diagnostics) diagnostics->message = "the neighbor graph has no edges, so its modularity is not defined";
            return Status::reference_error;
        }
        const double gamma = settings.resolution;
        Shuffler random(settings.seed);
        LabelWeights weights(vertex_count + 1);
        Partition p0;
        p0.label.resize(static_cast<size_t>(vertex_count));
        for (int64_t v = 0; v < vertex_count; ++v) p0.label[static_cast<size_t>(v)] = static_cast<int32_t>(v);
        p0.recompute(base);
        std::vector<int32_t> agg(static_cast<size_t>(vertex_count));
        for (int64_t repetition = 0; repetition < settings.iterations; ++repetition) {
            for (int64_t v = 0; v < vertex_count; ++v) agg[static_cast<size_t>(v)] = static_cast<int32_t>(v);
            LevelGraph level_graph;           // levels above 0 (level 0 is `base`)
            Partition level_partition;        // levels above 0 (level 0 is p0)
            const LevelGraph* g = &base;
            Partition* p = &p0;
            for (int64_t level = 0;; ++level) {
                local_moving_pass(*g, p, &random, gamma, &weights);
                if (level >= 1) {
                    for (int64_t v = 0; v < vertex_count; ++v)
                        p0.label[static_cast<size_t>(v)] = p->label[static_cast<size_t>(agg[static_cast<size_t>(v)])];
                    p0.recompute(base);
                }
                const Partition refined = refine(*g, *p, &random, gamma, &weights);
                for (int64_t v = 0; v < vertex_count; ++v)
                    agg[static_cast<size_t>(v)] = refined.label[static_cast<size_t>(agg[static_cast<size_t>(v)])];
                LevelGraph next_graph;
                Partition next_partition;
                aggregate(*g, refined, *p, &next_graph, &next_partition);
                const bool more = refined.k < g->n && g->n > p->k;
                if (!more) break;
                level_graph = std::move(next_graph);
                level_partition = std::move(next_partition);
                g = &level_graph;
                p = &level_partition;
            }
            p0.relabel_by_size(base);
        }
        // the quality and the modularity of the final partition on the input graph
        const int64_t k = p0.k;
        std::vector<double> inside(static_cast<size_t>(k), 0.0), incident(static_cast<size_t>(k), 0.0);
        for (int64_t e = 0; e < m; ++e) {
            const int32_t a = p0.label[static_cast<size_t>(base.hi[static_cast<size_t>(e)])];
            const int32_t b = p0.label[static_cast<size_t>(base.lo[static_cast<size_t>(e)])];
            const double w = base.weight[static_cast<size_t>(e)];
            incident[static_cast<size_t>(a)] += w;
            incident[static_cast<size_t>(b)] += w;
            if (a == b) inside[static_cast<size_t>(a)] += w;
        }
        double quality = 0.0, modularity = 0.0;
        const double fac = 4.0 * total;
        for (int64_t c = 0; c < k; ++c) {
            const uint64_t s = static_cast<uint64_t>(p0.size[static_cast<size_t>(c)]);
            const uint64_t pairs = s * (s - 1) / 2;
            quality = quality + (inside[static_cast<size_t>(c)] - gamma * static_cast<double>(pairs));
            modularity = modularity + (inside[static_cast<size_t>(c)] -
                                       ((incident[static_cast<size_t>(c)] * incident[static_cast<size_t>(c)]) / fac));
        }
        out->membership.resize(static_cast<size_t>(vertex_count));
        for (int64_t v = 0; v < vertex_count; ++v) out->membership[static_cast<size_t>(v)] = p0.label[static_cast<size_t>(v)] + 1;
        out->communities = k;
        out->quality = 2.0 * quality;
        out->modularity = (2.0 * modularity) / (2.0 * total);
        return Status::ok;
    } catch (const Stopped&) {
        throw;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

}  // namespace tnx_traj::mcells
