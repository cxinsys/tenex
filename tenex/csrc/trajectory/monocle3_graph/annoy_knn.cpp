// kNN steps of the exact Monocle 3 pipeline.
// Adapted from Monocle 3 1.4.27, R/nearest_neighbors.R, R/cluster_cells.R and
// src/clustering.cpp (MIT license, Copyright (c) 2019 Cole Trapnell; full notice in
// monocle3_pipeline.cpp): the index of the cells in row order, the query of every cell by
// vector, the self-first normalization and the edge list of the connection graph.
// Uses the Annoy 1.17.3 release of spotify/annoy (Copyright (c) 2013 Spotify AB,
// Licensed under the Apache License, Version 2.0; see tenex/csrc/third_party/annoy/LICENSE):
// the Annoy headers with the changes stated in annoylib.h and
// tenex/csrc/third_party/annoy/README.md, and in this file QueryIndex::query, a modified
// adaptation of AnnoyIndex::_get_all_nns of that release. Changes made to it: the
// priority queue is a reused vector with the heap operations of std::priority_queue, the
// candidates are made unique with a stamped visited array instead of a sort (in item order
// when a distance is NaN), and the buffers are kept by the caller. Index type: 32-bit item
// ids, binary32 storage, Euclidean metric, Kiss64Random, single-threaded build; the
// neighbors equal those of the Annoy index that Monocle 3 1.4.27 builds.

#include "annoy_knn.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "../common/parallel_ranges.h"
#include "binary32.h"

// Annoy's diagnostic printer: route to a no-op so that interface functions never print.
namespace tnx_traj::mgraph::detail {
inline void annoy_silent(const char*, ...) {}
}  // namespace tnx_traj::mgraph::detail
#ifndef __ERROR_PRINTER_OVERRIDE__
#define __ERROR_PRINTER_OVERRIDE__ ::tnx_traj::mgraph::detail::annoy_silent
#endif
#ifndef NO_MANUAL_VECTORIZATION
#define NO_MANUAL_VECTORIZATION 1   // scalar loops; they give the reference distances
#endif
#include "../../third_party/annoy/kissrandom.h"
#include "../../third_party/annoy/annoylib.h"

namespace tnx_traj::mgraph {
namespace {

// The single-threaded build of Annoy (its AnnoyIndexSingleThreadedBuildPolicy: the same trees) that ends once the host
// call that runs it is stopped (host_loops.h StopScope, also on the background thread that builds an index for the
// call): the build takes the locks of its policy at every node that it makes, and a stopped call ends it there with
// Stopped, which build_index answers as a failure (the call then raises the pending KeyboardInterrupt).
class StoppableBuildPolicy {
public:
    template <typename S, typename T, typename D, typename Random>
    static void build(Annoy::AnnoyIndex<S, T, D, Random, StoppableBuildPolicy>* annoy, int q, int) {
        StoppableBuildPolicy policy;
        annoy->thread_build(q, 0, policy);
    }
    void lock_n_nodes() { stop_if_stopped(); }
    void unlock_n_nodes() {}
    void lock_nodes() {}
    void unlock_nodes() {}
    void lock_shared_nodes() { stop_if_stopped(); }
    void unlock_shared_nodes() {}
    void lock_roots() {}
    void unlock_roots() {}

private:
    void stop_if_stopped() const {
        if (scope_ != nullptr && scope_->stopped()) throw Stopped();
    }
    const StopScope* scope_ = StopScope::current();
};

using Index = Annoy::AnnoyIndex<int32_t, float, Annoy::Euclidean, Annoy::Kiss64Random, StoppableBuildPolicy>;

constexpr int64_t kMonocleNnK = 25;        // learn_graph nn.k default
constexpr int64_t kConnectK = 25;          // connect_tips k

// The index with a query that returns what Index::get_nns_by_vector returns. The query is
// a modified adaptation of AnnoyIndex::_get_all_nns of Annoy 1.17.3 (Copyright (c) 2013
// Spotify AB, Apache License 2.0): the same walk over the trees with a priority queue (the heap
// operations of std::priority_queue on a reused vector), so the same candidates, and the
// same distances and partial sort. The candidates are made unique with a visited array
// that holds a stamp per item (a new stamp for each query) instead of a sort, so they stay
// in the order in which they were found. The partial sort of distinct (distance, item)
// pairs gives the same first n pairs for every order of its input; with a NaN distance
// the pairs are first put in increasing item order, the order of the sorted candidates.
class QueryIndex : public Index {
public:
    explicit QueryIndex(int f) : Index(f) {}

    // The node array and roots (index_nodes).
    IndexNodes nodes() const {
        IndexNodes view;
        view.nodes = static_cast<const unsigned char*>(this->_nodes);
        view.node_bytes = static_cast<int64_t>(this->_s);
        view.node_count = static_cast<int64_t>(this->_n_nodes);
        view.items = static_cast<int64_t>(this->_n_items);
        view.leaf_capacity = static_cast<int64_t>(this->_K);
        view.dimension = this->_f;
        view.roots.assign(this->_roots.begin(), this->_roots.end());
        return view;
    }

    // Buffers of one querying thread.
    struct Work {
        std::vector<uint32_t> stamp;
        uint32_t current = 0;
        std::vector<std::pair<float, int32_t>> heap;
        std::vector<int32_t> nns;
        std::vector<std::pair<float, int32_t>> nns_dist;
        std::vector<float> node;
    };

    void query(const float* v, size_t n, int search_k, std::vector<int32_t>* result,
               std::vector<float>* distances, Work* w) const {
        using D = typename Index::D;
        using Node = typename Index::Node;
        using Pair = std::pair<float, int32_t>;
        w->node.assign((this->_s + sizeof(float) - 1) / sizeof(float), 0.0f);
        Node* v_node = reinterpret_cast<Node*>(w->node.data());
        D::template zero_value<Node>(v_node);
        std::memcpy(v_node->v, v, sizeof(float) * this->_f);
        D::init_node(v_node, this->_f);

        std::vector<Pair>& q = w->heap;
        q.clear();
        if (search_k == -1) search_k = static_cast<int>(n * this->_roots.size());
        for (size_t i = 0; i < this->_roots.size(); i++) {
            q.push_back(std::make_pair(D::template pq_initial_value<float>(), this->_roots[i]));
            std::push_heap(q.begin(), q.end());
        }
        std::vector<int32_t>& nns = w->nns;
        nns.clear();
        while (nns.size() < static_cast<size_t>(search_k) && !q.empty()) {
            const float d = q.front().first;
            const int32_t i = q.front().second;
            Node* nd = this->_get(i);
            std::pop_heap(q.begin(), q.end());
            q.pop_back();
            if (nd->n_descendants == 1 && i < this->_n_items) {
                nns.push_back(i);
            } else if (nd->n_descendants <= this->_K) {
                const int32_t* dst = nd->children;
                nns.insert(nns.end(), dst, &dst[nd->n_descendants]);
            } else {
                const float margin = D::margin(nd, v, this->_f);
                q.push_back(std::make_pair(D::pq_distance(d, margin, 1), static_cast<int32_t>(nd->children[1])));
                std::push_heap(q.begin(), q.end());
                q.push_back(std::make_pair(D::pq_distance(d, margin, 0), static_cast<int32_t>(nd->children[0])));
                std::push_heap(q.begin(), q.end());
            }
        }

        // The distance of every item once, at its first occurrence.
        if (w->stamp.size() != static_cast<size_t>(this->_n_items)) {
            w->stamp.assign(static_cast<size_t>(this->_n_items), 0);
            w->current = 0;
        }
        if (++w->current == 0) {
            std::fill(w->stamp.begin(), w->stamp.end(), 0);
            w->current = 1;
        }
        std::vector<Pair>& nns_dist = w->nns_dist;
        nns_dist.clear();
        bool unordered = false;
        for (const int32_t j : nns) {
            uint32_t& seen = w->stamp[static_cast<size_t>(j)];
            if (seen == w->current) continue;
            seen = w->current;
            if (this->_get(j)->n_descendants == 1) {
                const float dist = D::distance(v_node, this->_get(j), this->_f);
                if (dist != dist) unordered = true;
                nns_dist.push_back(std::make_pair(dist, j));
            }
        }
        if (unordered)
            std::sort(nns_dist.begin(), nns_dist.end(),
                      [](const Pair& a, const Pair& b) { return a.second < b.second; });
        const size_t m = nns_dist.size();
        const size_t p = n < m ? n : m;
        std::partial_sort(nns_dist.begin(), nns_dist.begin() + p, nns_dist.end());
        for (size_t i = 0; i < p; i++) {
            if (distances) distances->push_back(D::normalized_distance(nns_dist[i].first));
            result->push_back(nns_dist[i].second);
        }
    }
};

// The cells in the Morton (Z) order of their first two coordinates as binary32 (16 bits
// each over the range of the cells), ties in cell order.
std::vector<int64_t> morton_order(const double* X, int64_t d, int64_t m) {
    const int64_t axes = d >= 2 ? 2 : 1;
    float lo[2] = {0.0f, 0.0f}, hi[2] = {0.0f, 0.0f};
    for (int64_t a = 0; a < axes; ++a) {
        lo[a] = hi[a] = to_binary32(X[a]);
        for (int64_t i = 1; i < m; ++i) {
            const float v = to_binary32(X[a + i * d]);
            lo[a] = std::min(lo[a], v);
            hi[a] = std::max(hi[a], v);
        }
    }
    auto spread = [](uint64_t v) {
        v &= 0xffff;
        v = (v | (v << 8)) & 0x00ff00ff;
        v = (v | (v << 4)) & 0x0f0f0f0f;
        v = (v | (v << 2)) & 0x33333333;
        v = (v | (v << 1)) & 0x55555555;
        return v;
    };
    std::vector<std::pair<uint64_t, int64_t>> keyed(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; ++i) {
        uint64_t code = 0;
        for (int64_t a = 0; a < axes; ++a) {
            const double range = static_cast<double>(hi[a]) - static_cast<double>(lo[a]);
            const double t = range > 0.0 ? (static_cast<double>(to_binary32(X[a + i * d])) -
                                            static_cast<double>(lo[a])) / range
                                         : 0.0;
            const uint64_t cell = (t >= 0.0 && t <= 1.0) ? static_cast<uint64_t>(t * 65535.0) : 0;
            code |= spread(cell) << a;
        }
        keyed[static_cast<size_t>(i)] = {code, i};
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<int64_t> order(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; ++i) order[static_cast<size_t>(i)] = keyed[static_cast<size_t>(i)].second;
    return order;
}

}  // namespace

struct SelfSearchIndex {
    explicit SelfSearchIndex(int d) : index(d) {}
    QueryIndex index;
    const double* X = nullptr;
    int64_t d = 0, m = 0, k = 0, search_k = 0;
};

void SelfSearchIndexDeleter::operator()(SelfSearchIndex* p) const { delete p; }

namespace {

// The argument rules of self_search, before any work.
Status check_search(const SelfSearchRequest& r) {
    if (r.X == nullptr) return Status::invalid_argument;
    if (r.d < 1 || r.m < 1 || r.k < 1 || r.k > r.m || r.search_k < 1 || r.n_trees < 1)
        return Status::invalid_argument;
    if (r.m > 2147483647LL || r.d > 65536 || r.search_k > 2147483647LL) return Status::unsupported;
    return Status::ok;
}

// The index of the cells in row order, built on the calling thread.
Status build_index(const SelfSearchRequest& r, SelfSearchIndexPtr* out) {
    try {
        const Status st = check_search(r);
        if (st != Status::ok) return st;
        SelfSearchIndexPtr built(new SelfSearchIndex(static_cast<int>(r.d)));
        built->X = r.X;
        built->d = r.d;
        built->m = r.m;
        built->k = r.k;
        built->search_k = r.search_k;
        built->index.set_seed(static_cast<uint64_t>(static_cast<int64_t>(r.seed)));
        std::vector<float> row(static_cast<size_t>(r.d));
        for (int64_t i = 0; i < r.m; ++i) {
            for (int64_t z = 0; z < r.d; ++z) row[z] = to_binary32(r.X[z + i * r.d]);
            built->index.add_item(static_cast<int32_t>(i), row.data());
        }
        built->index.build(r.n_trees);
        *out = std::move(built);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::internal_error;
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace

std::vector<Status> build_self_search_indices(const std::vector<SelfSearchRequest>& requests,
                                              int64_t threads, std::vector<SelfSearchIndexPtr>* out) {
    const int64_t count = static_cast<int64_t>(requests.size());
    std::vector<Status> status(static_cast<size_t>(count), Status::internal_error);
    out->clear();
    out->resize(static_cast<size_t>(count));
    // Every index draws from its own seeded generator, so the sets can be built at the
    // same time; the largest sets start first.
    std::vector<int64_t> order(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return requests[static_cast<size_t>(a)].m > requests[static_cast<size_t>(b)].m;
    });
    std::atomic<int64_t> next{0};
    parallel_ranges(std::min<int64_t>(std::max<int64_t>(threads, 1), count), threads, 1,
                    [&](int64_t, int64_t) {
        for (int64_t position = next.fetch_add(1); position < count; position = next.fetch_add(1)) {
            if (call_stopped()) break;      // (host_loops.h: the indices left are not built)
            const int64_t i = order[static_cast<size_t>(position)];
            status[static_cast<size_t>(i)] = build_index(requests[static_cast<size_t>(i)], &(*out)[static_cast<size_t>(i)]);
        }
    });
    return status;
}

Status self_search_with_index(const SelfSearchIndex& built, int64_t threads, SelfSearch* out) {
    try {
        if (out == nullptr) return Status::invalid_argument;
        const int64_t m = built.m, k = built.k, d = built.d;
        const double* X = built.X;
        out->m = m;
        out->k = k;
        out->idx.assign(static_cast<size_t>(m * k), 0);
        out->dist.assign(static_cast<size_t>(m * k), 0.0);
        out->found.assign(static_cast<size_t>(m), 0);
        // Every query reads the built index only and keeps its own buffers, so the
        // cells can be queried on several threads. The cells are queried in Morton order,
        // so that consecutive queries walk nearby parts of the trees, in chunks that the
        // threads take in turn (the cost of a query depends on the region); each result
        // is kept by position and then written to its cell.
        const std::vector<int64_t> order = morton_order(X, d, m);
        constexpr int64_t kChunk = 64;
        const int64_t chunks = (m + kChunk - 1) / kChunk;
        const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(threads, m / 256));
        std::vector<int32_t> by_position_idx(static_cast<size_t>(m * k));
        std::vector<float> by_position_dist(static_cast<size_t>(m * k));
        std::vector<int32_t> by_position_found(static_cast<size_t>(m));
        std::vector<char> failed(static_cast<size_t>(workers), 0);
        std::atomic<int64_t> next_chunk{0};
        parallel_ranges(workers, threads, 1, [&](int64_t worker_begin, int64_t worker_end) {
            for (int64_t worker = worker_begin; worker < worker_end; ++worker) {
                try {
                    std::vector<float> row(static_cast<size_t>(d));
                    std::vector<int32_t> items;
                    std::vector<float> dists;
                    QueryIndex::Work work;
                    for (int64_t c = next_chunk.fetch_add(1); c < chunks; c = next_chunk.fetch_add(1)) {
                        if (call_stopped()) break;      // (host_loops.h: the queries left are not made)
                        for (int64_t position = c * kChunk; position < std::min(m, (c + 1) * kChunk); ++position) {
                            const int64_t i = order[static_cast<size_t>(position)];
                            for (int64_t z = 0; z < d; ++z) row[z] = to_binary32(X[z + i * d]);
                            items.clear();
                            dists.clear();
                            built.index.query(row.data(), static_cast<size_t>(k), static_cast<int>(built.search_k),
                                              &items, &dists, &work);
                            const int64_t found = std::min<int64_t>(k, static_cast<int64_t>(items.size()));
                            by_position_found[static_cast<size_t>(position)] = static_cast<int32_t>(found);
                            for (int64_t j = 0; j < found; ++j) {
                                by_position_idx[static_cast<size_t>(position * k + j)] = items[j];
                                by_position_dist[static_cast<size_t>(position * k + j)] = dists[j];
                            }
                        }
                    }
                } catch (...) {
                    failed[static_cast<size_t>(worker)] = 1;
                }
            }
        });
        for (char f : failed)
            if (f) return Status::internal_error;
        std::vector<int64_t> position_of(static_cast<size_t>(m));
        for (int64_t position = 0; position < m; ++position)
            position_of[static_cast<size_t>(order[static_cast<size_t>(position)])] = position;
        parallel_ranges(m, threads, 4096, [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const int64_t position = position_of[static_cast<size_t>(i)];
                const int32_t found = by_position_found[static_cast<size_t>(position)];
                out->found[i] = found;
                for (int64_t j = 0; j < found; ++j) {
                    out->idx[i + j * m] = by_position_idx[static_cast<size_t>(position * k + j)] + 1;
                    out->dist[i + j * m] = static_cast<double>(by_position_dist[static_cast<size_t>(position * k + j)]);
                }
            }
        });
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::internal_error;
    } catch (...) {
        return Status::internal_error;
    }
}

IndexNodes index_nodes(const SelfSearchIndex& built) {
    IndexNodes view = built.index.nodes();
    view.k = built.k;
    view.search_k = built.search_k;
    view.X = built.X;
    return view;
}

Status self_search(const double* X, int64_t d, int64_t m, int64_t k, int64_t search_k,
                   int32_t n_trees, int32_t seed, int64_t threads, SelfSearch* out) {
    if (out == nullptr) return Status::invalid_argument;
    SelfSearchIndexPtr built;
    const Status st = build_index(SelfSearchRequest{X, d, m, k, search_k, n_trees, seed}, &built);
    if (st != Status::ok) return st;
    return self_search_with_index(*built, threads, out);
}

Status self_knn_from_search(const SelfSearch& search, int64_t k, std::vector<int32_t>* idx,
                            std::vector<double>* dist, Diagnostics* diagnostics) {
    try {
        if (idx == nullptr || dist == nullptr) return Status::invalid_argument;
        const int64_t m = search.m;
        if (k < 1 || k > search.k) return Status::invalid_argument;
        // Annoy returns the k nearest of its candidates in increasing (distance, item)
        // order, and the candidates do not depend on k: the k nearest are the first k
        // of a larger query.
        int64_t bad = 0;
        for (int64_t i = 0; i < m; ++i)
            if (search.found[i] < k) ++bad;
        if (bad > 0) {
            if (diagnostics)
                diagnostics->message = "annoy was unable to find " + std::to_string(k) +
                    " nearest neighbors for " + std::to_string(bad) +
                    " rows. You may need to increase the n_trees and/or search_k parameter values.";
            return Status::reference_error;
        }
        idx->assign(search.idx.begin(), search.idx.begin() + m * k);
        dist->assign(search.dist.begin(), search.dist.begin() + m * k);
        // Monocle's self-first rule (swap_nn_row_index_point).
        bool all_first = true;
        for (int64_t i = 0; i < m && all_first; ++i)
            if ((*idx)[i] != i + 1) all_first = false;
        if (all_first) return Status::ok;
        for (int64_t i = 0; i < m; ++i) {
            const int32_t self = static_cast<int32_t>(i + 1);
            if ((*idx)[i] == self) continue;
            if (k == 1) continue;
            bool found = false;
            for (int64_t j = 1; j < k; ++j) {
                if ((*idx)[i + j * m] == self) {
                    (*idx)[i + j * m] = (*idx)[i];
                    (*idx)[i] = self;
                    found = true;
                    break;
                }
            }
            if (!found) {
                for (int64_t j = k - 1; j >= 1; --j) {
                    (*idx)[i + j * m] = (*idx)[i + (j - 1) * m];
                    (*dist)[i + j * m] = (*dist)[i + (j - 1) * m];
                }
                (*idx)[i] = self;
                (*dist)[i] = 0.0;
            }
        }
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::internal_error;
    } catch (...) {
        return Status::internal_error;
    }
}

Status self_knn(const double* X, int64_t d, int64_t m, int64_t k, int64_t search_k,
                int32_t n_trees, int32_t seed, std::vector<int32_t>* idx,
                std::vector<double>* dist, Diagnostics* diagnostics) {
    if (X == nullptr || idx == nullptr || dist == nullptr) return Status::invalid_argument;
    SelfSearch search;
    const Status st = self_search(X, d, m, k, search_k, n_trees, seed, 1, &search);
    if (st != Status::ok) return st;
    return self_knn_from_search(search, k, idx, dist, diagnostics);
}

int64_t density_query_count(int64_t m, int64_t nn_k) {
    const int64_t k_user = nn_k == 0 ? kMonocleNnK : nn_k;
    return std::min(k_user, m - 1);
}

int64_t connection_query_count(int64_t m) { return std::min(kConnectK, m - 2) + 1; }

Status density_knn_from_search(const SelfSearch& search, int64_t nn_k, std::vector<double>* out,
                               int64_t* q) {
    try {
        if (out == nullptr || q == nullptr) return Status::invalid_argument;
        const int64_t m = search.m;
        const int64_t kq = density_query_count(m, nn_k);
        if (kq < 1) return Status::unsupported;     // a single cell: nothing to query
        std::vector<int32_t> idx;
        std::vector<double> dist;
        Diagnostics diag;
        Status st = self_knn_from_search(search, kq, &idx, &dist, &diag);
        if (st != Status::ok) return st;
        const int64_t cols = kq - 1;
        out->assign(static_cast<size_t>(m * cols), 0.0);
        for (int64_t j = 0; j < cols; ++j)
            for (int64_t i = 0; i < m; ++i) (*out)[i + j * m] = dist[i + (j + 1) * m];
        *q = cols;
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status density_knn(const double* X, int64_t d, int64_t m, int64_t nn_k,
                   const AnnoySettings& s, std::vector<double>* out, int64_t* q) {
    try {
        if (X == nullptr || out == nullptr || q == nullptr) return Status::invalid_argument;
        if (d < 1 || m < 1 || nn_k < 0 || s.n_trees < 1) return Status::invalid_argument;
        const int64_t k_user = nn_k == 0 ? kMonocleNnK : nn_k;
        const int64_t kq = std::min(k_user, m - 1);
        if (kq < 1) return Status::unsupported;     // a single cell: nothing to query
        const int64_t search_k = s.search_k >= 0 ? s.search_k
                                                 : 2 * static_cast<int64_t>(s.n_trees) * k_user;
        if (search_k < 1) return Status::invalid_argument;
        SelfSearch search;
        Status st = self_search(X, d, m, kq, search_k, s.n_trees, s.seed, 1, &search);
        if (st != Status::ok) return st;
        return density_knn_from_search(search, nn_k, out, q);
    } catch (...) {
        return Status::internal_error;
    }
}

Status connection_graph_from_search(const SelfSearch& search,
                                    std::vector<std::pair<int32_t,int32_t>>* edges,
                                    Diagnostics* diagnostics) {
    try {
        if (edges == nullptr) return Status::invalid_argument;
        const int64_t m = search.m;
        // k = min(25, m - 2); with k < 2 Monocle's neighbor matrix loses its matrix shape
        // (m <= 3) and the reference errors: outside the supported scope.
        const int64_t k = std::min(kConnectK, m - 2);
        if (k < 2) return Status::unsupported;
        std::vector<int32_t> idx;
        std::vector<double> dist;
        Status st = self_knn_from_search(search, k + 1, &idx, &dist, diagnostics);
        if (st != Status::ok) return st;
        edges->clear();
        edges->reserve(static_cast<size_t>(m * k));
        for (int64_t i = 0; i < m; ++i)
            for (int64_t j = 1; j <= k; ++j)
                edges->emplace_back(static_cast<int32_t>(i + 1), idx[i + j * m]);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status connection_graph_k(const double* X, int64_t d, int64_t m, int64_t search_k,
                          int32_t n_trees, int32_t seed,
                          std::vector<std::pair<int32_t,int32_t>>* edges,
                          Diagnostics* diagnostics) {
    try {
        if (X == nullptr || edges == nullptr) return Status::invalid_argument;
        if (d < 1 || m < 1 || search_k < 1 || n_trees < 1) return Status::invalid_argument;
        const int64_t k = std::min(kConnectK, m - 2);
        if (k < 2) return Status::unsupported;
        SelfSearch search;
        Status st = self_search(X, d, m, k + 1, search_k, n_trees, seed, 1, &search);
        if (st != Status::ok) return st;
        return connection_graph_from_search(search, edges, diagnostics);
    } catch (...) {
        return Status::internal_error;
    }
}

Status connection_graph(const double* X, int64_t d, int64_t m, const AnnoySettings& s,
                        std::vector<std::pair<int32_t,int32_t>>* edges) {
    const int64_t search_k = s.search_k >= 0 ? s.search_k
                                             : 2 * static_cast<int64_t>(s.n_trees) * kMonocleNnK;
    return connection_graph_k(X, d, m, search_k, s.n_trees, s.seed, edges, nullptr);
}

}  // namespace tnx_traj::mgraph
