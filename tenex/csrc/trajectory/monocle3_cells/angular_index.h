// The nearest neighbors of the UMAP step of Monocle 3 reduce_dimension: an Annoy index with the angular metric
// over the rows of the principal-component matrix, queried with every row.
//
// Uses the Annoy 1.17.3 release of spotify/annoy (Copyright (c) 2013 Spotify AB, Apache License 2.0; see
// tenex/csrc/third_party/annoy/LICENSE), the Annoy headers with the changes stated in annoylib.h and
// tenex/csrc/third_party/annoy/README.md. Index type: 32-bit item ids, binary32 values, the
// angular metric, Kiss64Random with its default seed and the build of all trees on one thread, after the rows were
// added in row order. The distance loops are the scalar loops of the library (its vector loops are switched off),
// so the neighbors and distances do not depend on the instruction set of the host.
//
// Host only, reentrant, never throws, never prints.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mcells {

struct AngularKnn {
    int64_t n = 0, k = 0;
    std::vector<int32_t> idx;     // n x k row-major, zero-based item ids in the order of the search
    std::vector<float> dist;      // n x k row-major, the binary32 angular distance of the index
};

// The index of the n rows of X (n x d row-major, binary64 values converted to binary32), n_trees trees.
struct AngularIndex;
struct AngularIndexDeleter { void operator()(AngularIndex* p) const; };
using AngularIndexPtr = std::unique_ptr<AngularIndex, AngularIndexDeleter>;
Status build_angular_index(const double* X, int64_t n, int64_t d, int32_t n_trees, AngularIndexPtr* out,
                           Diagnostics* diagnostics);

// The k nearest items of every row of X (the rows of the index) with search_k candidates, on up to `threads`
// threads (the results do not depend on the count). Fewer than k items found for a row -> reference_error.
Status angular_self_knn(const AngularIndex& index, const double* X, int64_t k, int64_t search_k, int64_t threads,
                        AngularKnn* out, Diagnostics* diagnostics);

// The k nearest items of one query row (binary64 values converted to binary32), as angular_self_knn gives them.
Status angular_query(const AngularIndex& index, const double* row, int64_t k, int64_t search_k, int32_t* idx,
                     float* dist);

// The node array of a built index (Annoy's layout for the angular metric: the descendant count, two child ids, the
// vector of d binary32 values; a leaf of at most leaf_capacity items keeps their ids from the child ids on), for a
// search of the same index on a GPU.
struct AngularNodes {
    const unsigned char* nodes = nullptr;
    int64_t node_bytes = 0, node_count = 0, items = 0, leaf_capacity = 0, dimension = 0;
    std::vector<int32_t> roots;
};
AngularNodes angular_nodes(const AngularIndex& index);

}  // namespace tnx_traj::mcells
