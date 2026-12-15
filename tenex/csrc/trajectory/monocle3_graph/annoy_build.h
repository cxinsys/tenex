// The Annoy index of the exact path (annoy_knn.cpp) for the CUDA path, from a modified adaptation of the
// build of Annoy 1.17.3 (Copyright (c) 2013 Spotify AB, Apache License 2.0; annoy_build.cpp): the same
// node array and roots as that release gives for 32-bit ids, binary32 values, the Euclidean metric,
// Kiss64Random and the build on one thread, after add_item of every cell in row order and
// set_seed(seed). The tree construction follows AnnoyIndex::_make_tree and two_means of that release
// with the same random draws and the same binary32 operations, in place on one index buffer and
// without recursion.
//
// Host only, reentrant, never throws, never prints.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"
#include "annoy_knn.h"

namespace tnx_traj::mgraph {

struct AnnoyTrees {
    std::vector<unsigned char> nodes;   // node_count nodes of 24 bytes (Annoy's layout for two dimensions)
    int64_t node_count = 0, items = 0, leaf_capacity = 4;
    std::vector<int32_t> roots;
    // The splits computed ahead beside another split, and those kept (for the tests; the index does not depend
    // on them).
    int64_t speculations = 0, speculations_kept = 0;
};

// X: 2 x m column-major (the cells), n_trees >= 1, m >= 1. The node ids are 32-bit: an index of more
// than 2^31 - 1 nodes (about 34 m with 50 trees) is unsupported.
Status build_annoy_trees(const double* X, int64_t m, int32_t n_trees, uint64_t seed, AnnoyTrees* out);

// The view of index_nodes for these trees, with the query of a self search of k neighbors.
IndexNodes trees_view(const AnnoyTrees& trees, const double* X, int64_t k, int64_t search_k);

namespace detail {

// The remainder of a 64-bit value a by a fixed divisor d >= 1 with a multiplication by a reciprocal and one
// correction (Barrett reduction, Barrett 1986): with r = floor((2^64 - 1) / d), the quotient
// q = floor(a r / 2^64) is floor(a / d) or one less, because a r / 2^64 = a / d - a (1 + s) / (d 2^64) with
// s = (2^64 - 1) mod d < d and a < 2^64; so a - q d is below 2 d and one subtraction of d at most gives the
// remainder. The % operator where no 128-bit integer exists.
class Divisor {
public:
    explicit Divisor(uint64_t d) : d_(d), reciprocal_(~uint64_t{0} / d) {}
    uint64_t remainder(uint64_t a) const {
#if defined(__SIZEOF_INT128__)
        const uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(a) * reciprocal_) >> 64);
        const uint64_t rest = a - q * d_;
        return rest >= d_ ? rest - d_ : rest;
#else
        return a % d_;
#endif
    }

private:
    uint64_t d_, reciprocal_;
};

}  // namespace detail

}  // namespace tnx_traj::mgraph
