// Named undirected graphs (see named_graph.h).
// Algorithms: breadth-first search, Dijkstra (E. W. Dijkstra, 1959) with a binary heap
// (Cormen et al., Introduction to Algorithms, chapter 6), connected components.

#include "named_graph.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <unordered_map>

namespace tnx_traj::mgraph {
namespace {

std::vector<std::vector<int64_t>> incident_lists(const NamedGraph& g, int64_t n) {
    // Per vertex, the incident edge ids in increasing edge id.
    std::vector<std::vector<int64_t>> inc(static_cast<size_t>(n));
    for (size_t e = 0; e < g.edges.size(); ++e) {
        const int64_t a = g.edges[e].first, b = g.edges[e].second;
        inc[a].push_back(static_cast<int64_t>(e));
        if (b != a) inc[b].push_back(static_cast<int64_t>(e));
    }
    return inc;
}

int64_t vertex_count(const NamedGraph& g) {
    int64_t n = static_cast<int64_t>(g.vertex_names.size());
    for (const auto& e : g.edges) n = std::max(n, std::max(e.first, e.second) + 1);
    return n;
}

std::vector<std::vector<int64_t>> sorted_adjacency(const NamedGraph& g, int64_t n) {
    std::vector<std::vector<int64_t>> adj(static_cast<size_t>(n));
    for (const auto& e : g.edges) {
        adj[e.first].push_back(e.second);
        if (e.first != e.second) adj[e.second].push_back(e.first);
    }
    for (auto& a : adj) std::sort(a.begin(), a.end());
    return adj;
}

}  // namespace

NamedGraph graph_from_edge_rows(const std::vector<std::string>& from,
                                const std::vector<std::string>& to,
                                const std::vector<double>& weights) {
    NamedGraph g;
    try {
        if (from.size() != to.size()) return g;
        if (!weights.empty() && weights.size() != from.size()) return g;
        std::unordered_map<std::string, int64_t> id;
        id.reserve(from.size() * 2 + 1);
        auto intern = [&](const std::string& s) {
            auto it = id.find(s);
            if (it != id.end()) return it->second;
            const int64_t v = static_cast<int64_t>(g.vertex_names.size());
            id.emplace(s, v);
            g.vertex_names.push_back(s);
            return v;
        };
        for (const auto& s : from) intern(s);
        for (const auto& s : to) intern(s);
        g.edges.reserve(from.size());
        for (size_t r = 0; r < from.size(); ++r) {
            const int64_t a = id[from[r]], b = id[to[r]];
            g.edges.emplace_back(std::min(a, b), std::max(a, b));
        }
        g.weights = weights;
    } catch (...) {
        g = NamedGraph();
    }
    return g;
}

NamedGraph graph_from_dense_adjacency(const double* a, int64_t n,
                                      const std::vector<std::string>& names) {
    NamedGraph g;
    try {
        if (a == nullptr || n < 0) return g;
        if (!names.empty() && static_cast<int64_t>(names.size()) != n) return g;
        g.vertex_names = names;
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = i + 1; j < n; ++j) {
                const double v = std::max(a[i + j * n], a[j + i * n]);
                if (!(v != 0.0)) continue;
                int64_t count = 1;
                if (v > 0.0 && v == std::floor(v) && v < 1e9) count = static_cast<int64_t>(v);
                for (int64_t c = 0; c < count; ++c) g.edges.emplace_back(i, j);
            }
        }
    } catch (...) {
        g = NamedGraph();
    }
    return g;
}

Status distances(const NamedGraph& g, const std::vector<int64_t>& sources, double* out) {
    try {
        const int64_t n = vertex_count(g);
        if (out == nullptr && !sources.empty() && n > 0) return Status::invalid_argument;
        for (int64_t s : sources)
            if (s < 0 || s >= n) return Status::invalid_argument;
        const bool weighted = !g.weights.empty();
        if (weighted && g.weights.size() != g.edges.size()) return Status::invalid_argument;
        if (weighted)
            for (double w : g.weights)
                if (std::isnan(w) || w < 0.0) return Status::invalid_argument;
        const auto inc = incident_lists(g, n);
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<double> dist(static_cast<size_t>(n));
        std::vector<char> done(static_cast<size_t>(n));
        for (size_t si = 0; si < sources.size(); ++si) {
            std::fill(dist.begin(), dist.end(), inf);
            std::fill(done.begin(), done.end(), 0);
            const int64_t s = sources[si];
            dist[s] = 0.0;
            if (!weighted) {
                std::vector<int64_t> queue{s};
                for (size_t h = 0; h < queue.size(); ++h) {
                    const int64_t v = queue[h];
                    for (int64_t e : inc[v]) {
                        const int64_t w = g.edges[e].first == v ? g.edges[e].second : g.edges[e].first;
                        if (dist[w] == inf) { dist[w] = dist[v] + 1.0; queue.push_back(w); }
                    }
                }
            } else {
                using Item = std::pair<double, int64_t>;
                std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
                heap.emplace(0.0, s);
                while (!heap.empty()) {
                    const Item top = heap.top();
                    heap.pop();
                    const int64_t v = top.second;
                    if (done[v]) continue;
                    if (top.first != dist[v]) continue;
                    done[v] = 1;
                    for (int64_t e : inc[v]) {
                        const double w = g.weights[e];
                        if (w == inf) continue;
                        const int64_t u = g.edges[e].first == v ? g.edges[e].second : g.edges[e].first;
                        if (done[u]) continue;
                        const double cand = dist[v] + w;
                        if (cand < dist[u]) { dist[u] = cand; heap.emplace(cand, u); }
                    }
                }
            }
            for (int64_t v = 0; v < n; ++v) out[static_cast<int64_t>(si) * n + v] = dist[v];
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

std::vector<int64_t> neighbors(const NamedGraph& g, int64_t v) {
    std::vector<int64_t> r;
    try {
        for (const auto& e : g.edges) {
            if (e.first == v) r.push_back(e.second);
            else if (e.second == v) r.push_back(e.first);
        }
        std::sort(r.begin(), r.end());
    } catch (...) {
        r.clear();
    }
    return r;
}

int64_t diameter_unweighted(const NamedGraph& g) {
    try {
        const int64_t n = vertex_count(g);
        const auto adj = sorted_adjacency(g, n);
        int64_t best = 0;
        std::vector<int64_t> d(static_cast<size_t>(n));
        std::vector<int64_t> queue;
        queue.reserve(static_cast<size_t>(n));
        for (int64_t s = 0; s < n; ++s) {
            std::fill(d.begin(), d.end(), -1);
            queue.clear();
            d[s] = 0;
            queue.push_back(s);
            for (size_t h = 0; h < queue.size(); ++h) {
                const int64_t v = queue[h];
                for (int64_t w : adj[v])
                    if (d[w] < 0) { d[w] = d[v] + 1; best = std::max(best, d[w]); queue.push_back(w); }
            }
        }
        return best;
    } catch (...) {
        return -1;
    }
}

NamedGraph remove_vertices(const NamedGraph& g, const std::vector<int64_t>& ids) {
    NamedGraph r;
    try {
        const int64_t n = vertex_count(g);
        std::vector<char> gone(static_cast<size_t>(n), 0);
        for (int64_t v : ids)
            if (v >= 0 && v < n) gone[v] = 1;
        std::vector<int64_t> map(static_cast<size_t>(n), -1);
        int64_t next = 0;
        for (int64_t v = 0; v < n; ++v) {
            if (gone[v]) continue;
            map[v] = next++;
            if (v < static_cast<int64_t>(g.vertex_names.size())) r.vertex_names.push_back(g.vertex_names[v]);
        }
        const bool weighted = !g.weights.empty();
        for (size_t e = 0; e < g.edges.size(); ++e) {
            const int64_t a = map[g.edges[e].first], b = map[g.edges[e].second];
            if (a < 0 || b < 0) continue;
            r.edges.emplace_back(std::min(a, b), std::max(a, b));
            if (weighted) r.weights.push_back(g.weights[e]);
        }
    } catch (...) {
        r = NamedGraph();
    }
    return r;
}

std::vector<double> adjacency_matrix(const NamedGraph& g) {
    std::vector<double> a;
    try {
        const int64_t n = vertex_count(g);
        a.assign(static_cast<size_t>(n * n), 0.0);
        for (const auto& e : g.edges) {
            if (e.first == e.second) { a[e.first + e.first * n] += 1.0; continue; }
            a[e.first + e.second * n] += 1.0;
            a[e.second + e.first * n] += 1.0;
        }
    } catch (...) {
        a.clear();
    }
    return a;
}

NamedGraph graph_union(const std::vector<NamedGraph>& parts) {
    NamedGraph u;
    try {
        std::unordered_map<std::string, int64_t> id;
        for (const auto& p : parts)
            for (const auto& s : p.vertex_names)
                if (id.emplace(s, static_cast<int64_t>(u.vertex_names.size())).second)
                    u.vertex_names.push_back(s);
        std::vector<std::pair<int64_t,int64_t>> all;
        for (const auto& p : parts) {
            for (const auto& e : p.edges) {
                if (e.first >= static_cast<int64_t>(p.vertex_names.size()) ||
                    e.second >= static_cast<int64_t>(p.vertex_names.size()))
                    return NamedGraph();
                const int64_t a = id[p.vertex_names[e.first]], b = id[p.vertex_names[e.second]];
                all.emplace_back(std::min(a, b), std::max(a, b));
            }
        }
        std::sort(all.begin(), all.end(), std::greater<std::pair<int64_t,int64_t>>());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        u.edges = std::move(all);
    } catch (...) {
        u = NamedGraph();
    }
    return u;
}

std::vector<int64_t> component_membership(const NamedGraph& g, int64_t* component_count) {
    std::vector<int64_t> comp;
    try {
        const int64_t n = vertex_count(g);
        const auto adj = sorted_adjacency(g, n);
        comp.assign(static_cast<size_t>(n), -1);
        int64_t c = 0;
        std::vector<int64_t> queue;
        for (int64_t s = 0; s < n; ++s) {
            if (comp[s] >= 0) continue;
            queue.clear();
            queue.push_back(s);
            comp[s] = c;
            for (size_t h = 0; h < queue.size(); ++h)
                for (int64_t w : adj[queue[h]])
                    if (comp[w] < 0) { comp[w] = c; queue.push_back(w); }
            ++c;
        }
        if (component_count) *component_count = c;
    } catch (...) {
        comp.clear();
        if (component_count) *component_count = 0;
    }
    return comp;
}

std::vector<NamedGraph> decompose(const NamedGraph& g) {
    std::vector<NamedGraph> out;
    try {
        const int64_t n = vertex_count(g);
        int64_t count = 0;
        const auto comp = component_membership(g, &count);
        std::vector<int64_t> size(static_cast<size_t>(count), 0), local(static_cast<size_t>(n), -1);
        out.resize(static_cast<size_t>(count));
        for (int64_t v = 0; v < n; ++v) {
            local[v] = size[comp[v]]++;
            if (v < static_cast<int64_t>(g.vertex_names.size()))
                out[comp[v]].vertex_names.push_back(g.vertex_names[v]);
        }
        const bool weighted = !g.weights.empty();
        std::vector<std::vector<int64_t>> edge_ids(static_cast<size_t>(count));
        for (size_t e = 0; e < g.edges.size(); ++e)
            edge_ids[comp[g.edges[e].first]].push_back(static_cast<int64_t>(e));
        for (int64_t c = 0; c < count; ++c) {
            auto& ids = edge_ids[c];
            const bool keep_order = 2 * size[c] > n;   // edge order of the reference
            if (!keep_order) {
                std::stable_sort(ids.begin(), ids.end(), [&](int64_t x, int64_t y) {
                    const int64_t xa = std::min(local[g.edges[x].first], local[g.edges[x].second]);
                    const int64_t xb = std::max(local[g.edges[x].first], local[g.edges[x].second]);
                    const int64_t ya = std::min(local[g.edges[y].first], local[g.edges[y].second]);
                    const int64_t yb = std::max(local[g.edges[y].first], local[g.edges[y].second]);
                    if (xb != yb) return xb < yb;
                    return xa < ya;
                });
            }
            for (int64_t e : ids) {
                const int64_t a = local[g.edges[e].first], b = local[g.edges[e].second];
                out[c].edges.emplace_back(std::min(a, b), std::max(a, b));
                if (weighted) out[c].weights.push_back(g.weights[e]);
            }
        }
    } catch (...) {
        out.clear();
    }
    return out;
}

}  // namespace tnx_traj::mgraph
