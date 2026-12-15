// The angular Annoy index of the UMAP step (angular_index.h).
//
// Uses the Annoy 1.17.3 release of spotify/annoy (Copyright (c) 2013 Spotify AB, Licensed under the Apache License,
// Version 2.0; see tenex/csrc/third_party/annoy/LICENSE), the Annoy headers with the changes stated in annoylib.h
// and tenex/csrc/third_party/annoy/README.md. The wrapper is TENEX code.
#include "angular_index.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <new>
#include <vector>

#include "../common/parallel_ranges.h"
#include "../monocle3_graph/binary32.h"

namespace tnx_traj::mcells::detail {
inline void annoy_quiet(const char*, ...) {}
}  // namespace tnx_traj::mcells::detail
#ifndef __ERROR_PRINTER_OVERRIDE__
#define __ERROR_PRINTER_OVERRIDE__ ::tnx_traj::mcells::detail::annoy_quiet
#endif
#ifndef NO_MANUAL_VECTORIZATION
#define NO_MANUAL_VECTORIZATION 1   // the scalar distance loops (binary32 sums in dimension order)
#endif
#include "../../third_party/annoy/kissrandom.h"
#include "../../third_party/annoy/annoylib.h"

namespace tnx_traj::mcells {
namespace {

// The build of all trees on the calling thread (the generator seeded with the seed of the index), which a stopped
// host call ends at the next node (host_loops.h StopScope).
class StoppableSingleThreadBuild {
public:
    template <typename S, typename T, typename D, typename Random>
    static void build(Annoy::AnnoyIndex<S, T, D, Random, StoppableSingleThreadBuild>* annoy, int q, int) {
        StoppableSingleThreadBuild policy;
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

using Index = Annoy::AnnoyIndex<int32_t, float, Annoy::Angular, Annoy::Kiss64Random, StoppableSingleThreadBuild>;

class ViewIndex : public Index {
public:
    explicit ViewIndex(int f) : Index(f) {}
    AngularNodes view() const {
        AngularNodes out;
        out.nodes = static_cast<const unsigned char*>(this->_nodes);
        out.node_bytes = static_cast<int64_t>(this->_s);
        out.node_count = static_cast<int64_t>(this->_n_nodes);
        out.items = static_cast<int64_t>(this->_n_items);
        out.leaf_capacity = static_cast<int64_t>(this->_K);
        out.dimension = this->_f;
        out.roots.assign(this->_roots.begin(), this->_roots.end());
        return out;
    }
};

}  // namespace

struct AngularIndex {
    explicit AngularIndex(int d) : index(d) {}
    ViewIndex index;
    int64_t n = 0, d = 0;
};

void AngularIndexDeleter::operator()(AngularIndex* p) const { delete p; }

Status build_angular_index(const double* X, int64_t n, int64_t d, int32_t n_trees, AngularIndexPtr* out,
                           Diagnostics* diagnostics) {
    if (X == nullptr || out == nullptr || n < 1 || d < 1 || n_trees < 1) return Status::invalid_argument;
    if (n > 2147483647LL || d > 65536) return Status::unsupported;
    try {
        AngularIndexPtr built(new AngularIndex(static_cast<int>(d)));
        built->n = n;
        built->d = d;
        std::vector<float> row(static_cast<size_t>(d));
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t z = 0; z < d; ++z) row[static_cast<size_t>(z)] = mgraph::to_binary32(X[i * d + z]);
            built->index.add_item(static_cast<int32_t>(i), row.data());
        }
        built->index.build(n_trees);
        *out = std::move(built);
        return Status::ok;
    } catch (const Stopped&) {
        throw;
    } catch (const std::bad_alloc&) {
        if (diagnostics) diagnostics->message = "the host memory is short for the angular index";
        return Status::out_of_memory;
    } catch (...) {
        return Status::internal_error;
    }
}

Status angular_self_knn(const AngularIndex& index, const double* X, int64_t k, int64_t search_k, int64_t threads,
                        AngularKnn* out, Diagnostics* diagnostics) {
    if (X == nullptr || out == nullptr || k < 1 || search_k < 1) return Status::invalid_argument;
    if (search_k > 2147483647LL) return Status::unsupported;
    const int64_t n = index.n, d = index.d;
    try {
        out->n = n;
        out->k = k;
        out->idx.assign(static_cast<size_t>(n * k), 0);
        out->dist.assign(static_cast<size_t>(n * k), 0.0f);
        std::atomic<int64_t> short_row{-1};
        // Each query reads the built index only, so the rows are queried on several threads in chunks.
        constexpr int64_t kChunk = 64;
        const int64_t chunks = (n + kChunk - 1) / kChunk;
        std::atomic<int64_t> next{0};
        const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(threads, chunks));
        parallel_ranges(workers, workers, 1, [&](int64_t, int64_t) {
            std::vector<float> row(static_cast<size_t>(d));
            std::vector<int32_t> items;
            std::vector<float> distances;
            for (int64_t c = next.fetch_add(1); c < chunks; c = next.fetch_add(1)) {
                if (stop_point()) break;
                const int64_t end = std::min(n, (c + 1) * kChunk);
                for (int64_t i = c * kChunk; i < end; ++i) {
                    for (int64_t z = 0; z < d; ++z) row[static_cast<size_t>(z)] = mgraph::to_binary32(X[i * d + z]);
                    items.clear();
                    distances.clear();
                    index.index.get_nns_by_vector(row.data(), static_cast<size_t>(k), static_cast<int>(search_k),
                                                  &items, &distances);
                    if (static_cast<int64_t>(items.size()) < k) {
                        int64_t expected = -1;
                        short_row.compare_exchange_strong(expected, i);
                        continue;
                    }
                    std::memcpy(&out->idx[static_cast<size_t>(i * k)], items.data(), sizeof(int32_t) * k);
                    std::memcpy(&out->dist[static_cast<size_t>(i * k)], distances.data(), sizeof(float) * k);
                }
            }
        });
        throw_if_stopped();
        if (short_row.load() >= 0) {
            if (diagnostics)
                diagnostics->message = "the angular index found fewer than " + std::to_string(k) +
                                       " neighbors for a cell (n_trees and search_k are too small)";
            return Status::reference_error;
        }
        return Status::ok;
    } catch (const Stopped&) {
        throw;
    } catch (const std::bad_alloc&) {
        if (diagnostics) diagnostics->message = "the host memory is short for the neighbor lists";
        return Status::out_of_memory;
    } catch (...) {
        return Status::internal_error;
    }
}

Status angular_query(const AngularIndex& index, const double* row, int64_t k, int64_t search_k, int32_t* idx,
                     float* dist) {
    if (row == nullptr || idx == nullptr || dist == nullptr || k < 1 || search_k < 1) return Status::invalid_argument;
    try {
        std::vector<float> query(static_cast<size_t>(index.d));
        for (int64_t z = 0; z < index.d; ++z) query[static_cast<size_t>(z)] = mgraph::to_binary32(row[z]);
        std::vector<int32_t> items;
        std::vector<float> distances;
        index.index.get_nns_by_vector(query.data(), static_cast<size_t>(k), static_cast<int>(search_k), &items,
                                      &distances);
        if (static_cast<int64_t>(items.size()) < k) return Status::reference_error;
        std::memcpy(idx, items.data(), sizeof(int32_t) * k);
        std::memcpy(dist, distances.data(), sizeof(float) * k);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

AngularNodes angular_nodes(const AngularIndex& index) { return index.index.view(); }

}  // namespace tnx_traj::mcells
