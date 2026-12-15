// Random-number transition of the Louvain clustering that Monocle 3 1.4.27 connect_tips
// calls (resolution 1, unit edge weights): the code draws the same sequence of
// Mersenne-Twister uniforms as the reference and returns the same community labels.
//
// The algorithm is the multi-level modularity optimization of V. D. Blondel,
// J.-L. Guillaume, R. Lambiotte and E. Lefebvre, "Fast unfolding of communities in large
// networks", J. Stat. Mech. (2008) P10008. The comments below give the rules of this
// implementation that determine the number of uniforms drawn and the labels: the mapping
// of uniforms to integers, the vertex order, the choice among equal gains, the end of a
// sweep and of a level, and the renumbering between levels.
//
// Host only, reentrant, no global state, never throws, never prints.
// Compile with -ffp-contract=off (the gain and modularity expressions must be evaluated
// with one rounding per operation, in the written order).

#include "louvain_rng.h"

#include <algorithm>
#include <exception>
#include <new>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define TNX_LOUVAIN_SSE2 1
#endif
#if defined(__GNUC__)
#define TNX_LOUVAIN_PREFETCH(address) __builtin_prefetch(address)
#else
#define TNX_LOUVAIN_PREFETCH(address) ((void)0)
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tnx_traj::louvain {
namespace {

using tnx_traj::reference_rng::RngState;

// Largest vertex count accepted. The tests cover integer draws for ranges up to 2^24 + 3
// and shuffles of levels with up to 3e6 vertices; larger inputs are unsupported.
constexpr int64_t kMaxVertices = int64_t{1} << 24;
constexpr uint64_t kMaxEdges = uint64_t{1} << 40;

// ---------------------------------------------------------------------------------
// IntegerSource: unsigned integers from the uniform stream of RngState.
//   word():   reads two uniforms u1 = y1 * 2^-32 and u2 = y2 * 2^-32 (y1, y2 are 32-bit
//             values, recovered exactly) and returns (y1 & ~3) | (y2 >> 30).
//   below(n): 0 for n <= 1, without reading the stream; otherwise high32(w * n) for the
//             first word w with low32(w * n) >= 2^32 mod n.
class IntegerSource {
public:
    explicit IntegerSource(RngState* state) : state_(state) {}

    uint32_t below(uint32_t n) {
        if (n <= 1) return 0;
        const uint32_t threshold = static_cast<uint32_t>((uint64_t{1} << 32) % n);
        for (;;) {
            const uint64_t product = static_cast<uint64_t>(word()) * n;
            if (static_cast<uint32_t>(product) < threshold) continue;
            return static_cast<uint32_t>(product >> 32);
        }
    }

    int64_t uniforms_used() const { return used_; }

private:
    static uint32_t tempered_bits(double u) {
        // u is y * 2^-32 exactly; the value RngState::unif() returns for y = 0 (just
        // above 0) also maps back to 0.
        return static_cast<uint32_t>(u * 4294967296.0);
    }
    uint32_t word() {
        const uint32_t high = tempered_bits(state_->unif());
        const uint32_t low = tempered_bits(state_->unif());
        used_ += 2;
        return (high & ~uint32_t{3}) | (low >> 30);
    }

    RngState* state_;
    int64_t used_ = 0;
};

#if defined(TNX_LOUVAIN_SSE2)
// The place of the lowest set bit of a non-zero mask.
inline int lowest_set_bit(unsigned mask) {
#if defined(_MSC_VER)
    unsigned long place = 0;
    _BitScanForward(&place, mask);
    return static_cast<int>(place);
#else
    return __builtin_ctz(mask);
#endif
}
#endif

// ---------------------------------------------------------------------------------
// One level of the hierarchy: an undirected multigraph collapsed to a symmetric
// adjacency (neighbor, summed weight) without self entries, plus the self-loop weight
// of every vertex (an internal edge of a community counts once).
struct LevelGraph {
    int64_t n = 0;
    std::vector<int64_t> offset;     // n + 1
    std::vector<int32_t> neighbor;  // symmetric, sorted per vertex (below kMaxVertices)
    std::vector<double> weight;      // per adjacency entry
    std::vector<double> self_weight; // per vertex
};

LevelGraph build_first_level(int64_t n, const std::vector<std::pair<int32_t, int32_t>>& edges) {
    LevelGraph g;
    g.n = n;
    g.self_weight.assign(static_cast<size_t>(n), 0.0);
    std::vector<int64_t> count(static_cast<size_t>(n) + 1, 0);
    for (const auto& e : edges) {
        const int64_t a = e.first - 1, b = e.second - 1;
        if (a == b) continue;
        ++count[static_cast<size_t>(a) + 1];
        ++count[static_cast<size_t>(b) + 1];
    }
    for (int64_t v = 0; v < n; ++v) count[static_cast<size_t>(v) + 1] += count[static_cast<size_t>(v)];
    std::vector<int64_t> raw(static_cast<size_t>(count[static_cast<size_t>(n)]));
    std::vector<int64_t> fill(count.begin(), count.end() - 1);
    for (const auto& e : edges) {
        const int64_t a = e.first - 1, b = e.second - 1;
        if (a == b) {
            g.self_weight[static_cast<size_t>(a)] += 1.0;
            continue;
        }
        raw[static_cast<size_t>(fill[static_cast<size_t>(a)]++)] = b;
        raw[static_cast<size_t>(fill[static_cast<size_t>(b)]++)] = a;
    }
    g.offset.assign(static_cast<size_t>(n) + 1, 0);
    for (int64_t v = 0; v < n; ++v) {
        auto first = raw.begin() + count[static_cast<size_t>(v)];
        auto last = raw.begin() + count[static_cast<size_t>(v) + 1];
        std::sort(first, last);
        for (auto it = first; it != last;) {
            auto run_end = it;
            while (run_end != last && *run_end == *it) ++run_end;
            g.neighbor.push_back(static_cast<int32_t>(*it));
            g.weight.push_back(static_cast<double>(run_end - it));
            it = run_end;
        }
        g.offset[static_cast<size_t>(v) + 1] = static_cast<int64_t>(g.neighbor.size());
    }
    return g;
}

// Builds the next level graph: vertex c of the result is community c of g. `label` gives
// the community of every vertex of g, numbered 0..count-1 by first appearance in vertex
// order.
LevelGraph aggregate(const LevelGraph& g, const std::vector<int64_t>& label, int64_t count) {
    LevelGraph h;
    h.n = count;
    h.self_weight.assign(static_cast<size_t>(count), 0.0);
    h.offset.assign(static_cast<size_t>(count) + 1, 0);
    // members of every new vertex, in vertex order
    std::vector<int64_t> start(static_cast<size_t>(count) + 1, 0);
    for (int64_t v = 0; v < g.n; ++v) ++start[static_cast<size_t>(label[static_cast<size_t>(v)]) + 1];
    for (int64_t c = 0; c < count; ++c) start[static_cast<size_t>(c) + 1] += start[static_cast<size_t>(c)];
    std::vector<int64_t> members(static_cast<size_t>(g.n));
    std::vector<int64_t> fill(start.begin(), start.end() - 1);
    for (int64_t v = 0; v < g.n; ++v)
        members[static_cast<size_t>(fill[static_cast<size_t>(label[static_cast<size_t>(v)])]++)] = v;

    std::vector<double> acc(static_cast<size_t>(count), 0.0);
    std::vector<char> touched(static_cast<size_t>(count), 0);
    std::vector<int64_t> list;
    for (int64_t c = 0; c < count; ++c) {
        double internal_twice = 0.0;
        double self = 0.0;
        list.clear();
        for (int64_t p = start[static_cast<size_t>(c)]; p < start[static_cast<size_t>(c) + 1]; ++p) {
            const int64_t v = members[static_cast<size_t>(p)];
            self += g.self_weight[static_cast<size_t>(v)];
            for (int64_t q = g.offset[static_cast<size_t>(v)]; q < g.offset[static_cast<size_t>(v) + 1]; ++q) {
                const int64_t d = label[static_cast<size_t>(g.neighbor[static_cast<size_t>(q)])];
                const double w = g.weight[static_cast<size_t>(q)];
                if (d == c) {
                    internal_twice += w;
                } else {
                    if (!touched[static_cast<size_t>(d)]) {
                        touched[static_cast<size_t>(d)] = 1;
                        list.push_back(d);
                    }
                    acc[static_cast<size_t>(d)] += w;
                }
            }
        }
        h.self_weight[static_cast<size_t>(c)] = self + internal_twice / 2.0;
        std::sort(list.begin(), list.end());
        for (int64_t d : list) {
            h.neighbor.push_back(static_cast<int32_t>(d));
            h.weight.push_back(acc[static_cast<size_t>(d)]);
            acc[static_cast<size_t>(d)] = 0.0;
            touched[static_cast<size_t>(d)] = 0;
        }
        h.offset[static_cast<size_t>(c) + 1] = static_cast<int64_t>(h.neighbor.size());
    }
    return h;
}

// Modularity of the partition held in (tot, inside): (inside - tot * tot / m2) / m2
// summed over the community labels in increasing order, one rounding per operation.
// inside counts every internal edge twice (self-loops included).
double modularity(const std::vector<double>& tot, const std::vector<double>& inside, double m2) {
    double q = 0.0;
    for (size_t c = 0; c < tot.size(); ++c) q += (inside[c] - tot[c] * tot[c] / m2) / m2;
    return q;
}

Status run(int64_t vertex_count, const std::vector<std::pair<int32_t, int32_t>>& edges,
           RngState* state, int64_t* uniforms_consumed, Trace* trace) {
    if (uniforms_consumed != nullptr) *uniforms_consumed = 0;
    if (state == nullptr || vertex_count < 0) return Status::invalid_argument;
    if (vertex_count > kMaxVertices || static_cast<uint64_t>(edges.size()) > kMaxEdges)
        return Status::unsupported;
    for (const auto& e : edges) {
        if (e.first < 1 || e.second < 1 || e.first > vertex_count || e.second > vertex_count)
            return Status::invalid_argument;
    }

    RngState work = *state;               // the caller's state changes only on success
    IntegerSource rng(&work);
    Trace local;
    Trace* tr = trace != nullptr ? &local : nullptr;

    LevelGraph g = build_first_level(vertex_count, edges);
    std::vector<int64_t> member(static_cast<size_t>(vertex_count));
    for (int64_t v = 0; v < vertex_count; ++v) member[static_cast<size_t>(v)] = v;

    while (g.n > 1) {
        const int64_t n = g.n;
        const size_t un = static_cast<size_t>(n);
        std::vector<double> degree(un);
        double m2 = 0.0;
        for (int64_t v = 0; v < n; ++v) {
            double k = 2.0 * g.self_weight[static_cast<size_t>(v)];
            double s = 0.0;
            for (int64_t q = g.offset[static_cast<size_t>(v)]; q < g.offset[static_cast<size_t>(v) + 1]; ++q)
                s += g.weight[static_cast<size_t>(q)];
            k += s;
            degree[static_cast<size_t>(v)] = k;
            m2 += k;
        }
        std::vector<int32_t> comm(un);
        std::vector<double> tot(degree);
        std::vector<double> inside(un);
        for (int64_t v = 0; v < n; ++v) {
            comm[static_cast<size_t>(v)] = static_cast<int32_t>(v);
            inside[static_cast<size_t>(v)] = 2.0 * g.self_weight[static_cast<size_t>(v)];
        }

        // Vertex order of the level: the identity permutation shuffled by Fisher-Yates,
        // position n-1 first, with j = below(i + 1) for position i.
        std::vector<int64_t> order(un);
        for (int64_t v = 0; v < n; ++v) order[static_cast<size_t>(v)] = v;
        for (int64_t i = n - 1; i >= 1; --i) {
            const int64_t j = rng.below(static_cast<uint32_t>(i + 1));
            std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
        }

        double q_old = modularity(tot, inside, m2);
        bool improved_level = false;
        int64_t sweeps = 0;
        std::vector<double> acc(un, 0.0);
        std::vector<char> touched(un, 0);
        std::vector<int64_t> labels;
        constexpr int kLocal = 32;
        // the labels of the list; the places after the last label hold -1 (never a label), so the
        // list is searched four places at a time
        alignas(16) int32_t local_label[kLocal];
        double local_weight[kLocal];
        std::fill(local_label, local_label + kLocal, -1);
        int found = 0;
        std::vector<int32_t> keep_comm;
        std::vector<double> keep_tot, keep_inside;

        for (;;) {
            ++sweeps;
            // A sweep starts by swapping positions below(n) and below(n) (drawn in this
            // order) of the vertex order, which persists across the sweeps of the level.
            const int64_t a = rng.below(static_cast<uint32_t>(n));
            const int64_t b = rng.below(static_cast<uint32_t>(n));
            std::swap(order[static_cast<size_t>(a)], order[static_cast<size_t>(b)]);

            keep_comm = comm;
            keep_tot = tot;
            keep_inside = inside;
            int64_t moves = 0;
            for (int64_t idx = 0; idx < n; ++idx) {
                // (the data of the vertices of the next places of the order, read ahead: their
                // offsets, then their entries and their own communities; no value changes)
                if (idx + 16 < n) TNX_LOUVAIN_PREFETCH(&g.offset[static_cast<size_t>(order[static_cast<size_t>(idx + 16)])]);
                if (idx + 8 < n) {
                    const size_t ahead = static_cast<size_t>(order[static_cast<size_t>(idx + 8)]);
                    const int64_t q_end = g.offset[ahead + 1];
                    for (int64_t q = g.offset[ahead]; q < q_end; q += 8) {
                        TNX_LOUVAIN_PREFETCH(&g.neighbor[static_cast<size_t>(q)]);
                        TNX_LOUVAIN_PREFETCH(&g.weight[static_cast<size_t>(q)]);
                    }
                    TNX_LOUVAIN_PREFETCH(&comm[ahead]);
                    TNX_LOUVAIN_PREFETCH(&degree[ahead]);
                }
                if (idx + 4 < n) {
                    const size_t ahead = static_cast<size_t>(order[static_cast<size_t>(idx + 4)]);
                    TNX_LOUVAIN_PREFETCH(&g.self_weight[ahead]);
                    TNX_LOUVAIN_PREFETCH(&tot[static_cast<size_t>(comm[ahead])]);
                    TNX_LOUVAIN_PREFETCH(&inside[static_cast<size_t>(comm[ahead])]);
                }
                const int64_t v = order[static_cast<size_t>(idx)];
                const size_t uv = static_cast<size_t>(v);
                // The neighboring communities and their summed edge weights (each summed
                // in neighbor order), in increasing label order. A vertex has few of them:
                // they are collected in a short local list, and in the arrays indexed by
                // label once the list is full.
                found = 0;
                bool spill = false;
                for (int64_t q = g.offset[uv]; q < g.offset[uv + 1]; ++q) {
                    const int64_t c = comm[static_cast<size_t>(g.neighbor[static_cast<size_t>(q)])];
                    const double w = g.weight[static_cast<size_t>(q)];
                    if (!spill) {
                        int f = -1;
#if defined(TNX_LOUVAIN_SSE2)
                        const __m128i key = _mm_set1_epi32(static_cast<int32_t>(c));
                        for (int x = 0; x < found; x += 4) {
                            const int mask = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                                _mm_load_si128(reinterpret_cast<const __m128i*>(local_label + x)), key)));
                            if (mask != 0) {
                                f = x + lowest_set_bit(static_cast<unsigned>(mask));
                                break;
                            }
                        }
#else
                        for (int x = 0; x < found; ++x)
                            if (local_label[x] == c) {
                                f = x;
                                break;
                            }
#endif
                        if (f >= 0) {
                            local_weight[f] += w;
                            continue;
                        }
                        if (found < kLocal) {
                            local_label[found] = static_cast<int32_t>(c);
                            local_weight[found] = 0.0 + w;   // as acc[c] += w from 0
                            ++found;
                            continue;
                        }
                        // More communities than the list holds: continue in the arrays.
                        spill = true;
                        labels.clear();
                        for (int f2 = 0; f2 < found; ++f2) {
                            touched[static_cast<size_t>(local_label[f2])] = 1;
                            labels.push_back(local_label[f2]);
                            acc[static_cast<size_t>(local_label[f2])] = local_weight[f2];
                        }
                    }
                    if (!touched[static_cast<size_t>(c)]) {
                        touched[static_cast<size_t>(c)] = 1;
                        labels.push_back(c);
                    }
                    acc[static_cast<size_t>(c)] += w;
                }
                // Increasing labels (insertion sort; the labels are distinct).
                int64_t count = spill ? static_cast<int64_t>(labels.size()) : found;
                if (!spill) {
                    for (int x = 1; x < found; ++x) {
                        const int32_t value = local_label[x];
                        const double weight = local_weight[x];
                        int y = x;
                        for (; y > 0 && local_label[y - 1] > value; --y) {
                            local_label[y] = local_label[y - 1];
                            local_weight[y] = local_weight[y - 1];
                        }
                        local_label[y] = value;
                        local_weight[y] = weight;
                    }
                } else {
                    for (size_t x = 1; x < labels.size(); ++x) {
                        const int64_t value = labels[x];
                        size_t y = x;
                        for (; y > 0 && labels[y - 1] > value; --y) labels[y] = labels[y - 1];
                        labels[y] = value;
                    }
                }
                auto label_at = [&](int64_t i) { return spill ? labels[static_cast<size_t>(i)] : local_label[i]; };
                auto weight_at = [&](int64_t i) {
                    return spill ? acc[static_cast<size_t>(labels[static_cast<size_t>(i)])] : local_weight[i];
                };
                const int64_t own = comm[uv];
                const double k = degree[uv];
                const double self2 = 2.0 * g.self_weight[uv];
                double w_own = 0.0;
                for (int64_t i = 0; i < count; ++i)
                    if (label_at(i) == own) w_own = weight_at(i);
                tot[static_cast<size_t>(own)] -= k;
                inside[static_cast<size_t>(own)] -= 2.0 * w_own + self2;
                // The vertex is first removed from its community. The neighboring
                // communities (its own included when a neighbor belongs to it) are tried
                // in increasing label order; a later community must have a strictly larger
                // gain to replace an earlier one, and with no gain above 0 the vertex
                // returns to its own community.
                int64_t best = own;
                double best_gain = 0.0;
                double best_w = w_own;
                for (int64_t i = 0; i < count; ++i) {
                    const int64_t c = label_at(i);
                    const double w = weight_at(i);
                    const double gain = w - tot[static_cast<size_t>(c)] * k / m2;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best = c;
                        best_w = w;
                    }
                }
                tot[static_cast<size_t>(best)] += k;
                inside[static_cast<size_t>(best)] += 2.0 * best_w + self2;
                if (best != own) {
                    comm[uv] = static_cast<int32_t>(best);
                    ++moves;
                }
                if (spill)
                    for (int64_t c : labels) {
                        acc[static_cast<size_t>(c)] = 0.0;
                        touched[static_cast<size_t>(c)] = 0;
                    }
                std::fill(local_label, local_label + found, -1);
            }
            if (moves == 0) break;
            const double q_new = modularity(tot, inside, m2);
            if (q_new > q_old) {
                q_old = q_new;
                improved_level = true;
                continue;
            }
            // The sweep moved vertices without increasing the modularity: its moves
            // are reverted and the level ends.
            comm.swap(keep_comm);
            tot.swap(keep_tot);
            inside.swap(keep_inside);
            break;
        }
        if (tr != nullptr) {
            tr->sweeps.push_back(sweeps);
            tr->level_sizes.push_back(n);
        }
        if (!improved_level) break;

        // Number the communities by first appearance in vertex order, then aggregate.
        std::vector<int64_t> relabel(un, -1);
        std::vector<int64_t> label(un);
        int64_t count = 0;
        for (int64_t v = 0; v < n; ++v) {
            const int64_t c = comm[static_cast<size_t>(v)];
            if (relabel[static_cast<size_t>(c)] < 0) relabel[static_cast<size_t>(c)] = count++;
            label[static_cast<size_t>(v)] = relabel[static_cast<size_t>(c)];
        }
        for (auto& m : member) m = label[static_cast<size_t>(m)];
        if (tr != nullptr) {
            tr->memberships.emplace_back(member.begin(), member.end());
            tr->modularity.push_back(q_old);
        }
        g = aggregate(g, label, count);
    }

    *state = work;
    if (uniforms_consumed != nullptr) *uniforms_consumed = rng.uniforms_used();
    if (trace != nullptr) *trace = std::move(local);
    return Status::ok;
}

}  // namespace

bool within_scope(int64_t vertex_count, uint64_t edge_count) {
    return vertex_count <= kMaxVertices && edge_count <= kMaxEdges;
}

Status advance_state(int64_t vertex_count,
                     const std::vector<std::pair<int32_t, int32_t>>& edges,
                     tnx_traj::reference_rng::RngState* state, int64_t* uniforms_consumed) {
    try {
        return run(vertex_count, edges, state, uniforms_consumed, nullptr);
    } catch (const std::bad_alloc&) {
        return Status::internal_error;
    } catch (...) {
        return Status::internal_error;
    }
}

Status advance_state_traced(int64_t vertex_count,
                            const std::vector<std::pair<int32_t, int32_t>>& edges,
                            tnx_traj::reference_rng::RngState* state, int64_t* uniforms_consumed,
                            Trace* trace) {
    try {
        return run(vertex_count, edges, state, uniforms_consumed, trace);
    } catch (const std::bad_alloc&) {
        return Status::internal_error;
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace tnx_traj::louvain
