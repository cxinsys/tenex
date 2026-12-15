// Cluster graph stage of Slingshot (getLineages of Slingshot 2.20.0), shared
// by the CPU path and the CUDA path (single-thread kernels, plus one thread per tree edge
// for the edge gains), so that both devices give the same bits.
//
// The rules are those of tenex/csrc/trajectory/cluster_tree/cluster_tree.cpp
// (slingshot_lineages_outgroup, whose endpoint_constraint uses the code of this file) and of
// the Slingshot driver in pseudotime_trajectory.cpp: the endpoint constraint of the cluster
// distances (the pairs of end clusters by a weighted matching, see end_pair_partners), the
// positive-distance floor, the constraint of the floored matrix, the minimum spanning
// tree by Prim's algorithm on a binary heap with the equal-key rules of cluster_tree.cpp,
// the outgroup vertex (omega), the edge gains with binary80 sums, the components, the
// roots and the lineages. The code works on caller-provided arrays (no allocation, no
// recursion, no exceptions); every floating-point operation is one IEEE-754 operation
// (pseudotime_common.h) or the binary80 arithmetic of cluster_tree_ext80.h, and the pairing
// of the end clusters uses exact integer arithmetic.
// References: R. C. Prim, Bell System Technical Journal 36 (1957); Cormen et al.,
// Introduction to Algorithms, chapter 6 (binary heaps); K. Street et al., BMC Genomics 19
// (2018) 477 (cluster-based minimum spanning tree and lineages).
#pragma once

#include <cstdint>

#include "reference_solve.h"
#include "../trajectory/cluster_tree/cluster_tree_ext80.h"

namespace tnx_pt::slingshot_geometry {

// ----------------------------------------------------------- status and messages
// Stage of a failure, which selects the prefix of the error message on the host.
enum GraphStage : int64_t {
    kGraphStageNone = 0,
    kGraphStageEndpoints = 1,   // "Slingshot endpoint constraint"
    kGraphStageLineages = 2,    // "Slingshot cluster lineages"
    kGraphStageFloor = 3,       // floored matrices of the two steps differ
    kGraphStageEdge = 4,        // tree edge outside the cluster range
};

// Message of a failure (texts in graph_message_text of the host code).
enum GraphMessage : int64_t {
    kGraphMessageNone = 0,
    kGraphMessageInvalidArguments = 1,
    kGraphMessageFiniteNonNegative = 2,
    kGraphMessageEndpointRange = 3,
    kGraphMessageNoSolvableTree = 4,
    kGraphMessageNoPositive = 5,
    kGraphMessageNaN = 6,
    kGraphMessageNoEdges = 7,
    kGraphMessageOmegaRange = 8,
    kGraphMessageNonfiniteWeight = 9,
    kGraphMessageStartRange = 10,
    kGraphMessageEndRange = 11,
    kGraphMessageOmegaMode = 12,
    kGraphMessageOmegaNaN = 13,
    kGraphMessageOmegaNegative = 14,
    kGraphMessageOmegaInfinite = 15,
    kGraphMessageOmegaScale = 16,
    kGraphMessageStopped = 17,   // the caller asked to stop (host runs)
};

// Integer control block of a graph run (the only data the host reads back on CUDA).
struct GraphControl {
    int64_t status;          // tnx_traj::Status value
    int64_t stage;           // GraphStage
    int64_t message;         // GraphMessage
    int64_t asymmetric;      // warning flag of the tree step
    int64_t edge_count;      // tree edges reported (outgroup edges removed)
    int64_t lineage_count;
    int64_t max_length;      // longest lineage
    int64_t view_k;          // vertices of the tree step (K, or K + 1 with the outgroup)
    int64_t tree_edges;      // edges of the tree step (outgroup edges included)
};

// Floating-point scalars kept between the phases (never read by the host).
struct GraphScalars {
    double total;            // ext-sum of the tree weights
    double shifted_offset;   // smallest tree weight / 1e8
};

struct HeapEntry {
    double key;        // -weight
    uint32_t source;   // vertex that pushed the entry
    uint32_t target;   // opposite vertex
};

// One Prim run on up to n vertices.
struct PrimWork {
    HeapEntry* heap;       // n * (n - 1) / 2 entries (at least 1)
    uint8_t* in_tree;      // n
    int64_t* source;       // n: accepted edges in acceptance order
    int64_t* target;       // n
    double* weight;        // n
    int64_t* order;        // n: scratch of the gain sums
};

struct SearchFrame {
    double total;
    int64_t candidate;
    int64_t state;   // 0 enter, 1 loop over partners, 2 after the end pair
};

// Workspace of the pairing of up to `capacity` end clusters (end pairs), see end_pair_partners.
// Vertices 1..n are the end clusters, n + 1..2n the blossoms of the matching; index 0 is the
// null vertex. Exact integers take `words` 64-bit words each (two's complement).
struct EndPairWork {
    int64_t capacity;        // end clusters the arrays hold (0: no workspace)
    int64_t words;           // words of one exact integer (for `capacity` end clusters)
    uint64_t* dual;          // (2 * capacity + 1) * words
    uint64_t* alone;         // capacity * words: cost of an end cluster without a partner end
    uint64_t* scratch;       // 6 * words
    int32_t* best_edge;      // (2 * capacity + 1)^2 pairs (u, v) of vertices, (0, 0) = none
    int32_t* members;        // capacity * capacity: the sub-blossoms of each blossom
    int32_t* member_of;      // (2 * capacity + 1) * (capacity + 1)
    int32_t* integers;       // 10 * (2 * capacity + 2) + 4 * capacity + 4
    int64_t* nearest;        // capacity: nearest cluster that is not an end cluster
    double* nearest_distance;  // capacity
};

// Workspace of one graph run with K clusters (KA = K + 1).
struct GraphWork {
    double* floored;         // K*K, floor of the lineage step
    double* graph;           // K*K, constrained floored matrix
    double* augmented;       // KA*KA
    double* tree_weight;     // KA, tree edges in edge-id order
    double* replacement;     // KA, replacement-forest sums per tree edge
    int64_t* replacement_status;  // KA
    double* sort_scratch;    // KA
    int64_t* row_start;      // KA + 1
    int64_t* tree_first;     // KA
    int64_t* tree_second;    // KA
    int64_t* tree_id;        // KA
    int64_t* degree;         // KA
    int64_t* adj_start;      // KA + 1
    int64_t* adj;            // 2 * KA
    int64_t* ends;           // K
    int64_t* end_position;   // K
    int64_t* chosen_by;      // K
    int64_t* partner;        // K
    int64_t* best_partner;   // K
    SearchFrame* frames;     // K + 1
    int64_t* dist;           // K
    int64_t* parent;         // K
    int64_t* queue;          // K
    int64_t* leaf_dist;      // K
    int64_t* leaf_parent;    // K
    int64_t* members;        // K
    int64_t* leaves;         // K
    int64_t* lineage_start;  // K + 1
    int64_t* lineage_nodes;  // K*K
    int64_t* lineage_order;  // K
    PrimWork prim;           // KA vertices
    EndPairWork end_pair;           // pairs of end clusters (capacity 0 when end pairs are not allowed)
    // Host runs: asked from time to time during the pairing of the end clusters; true ends
    // the run with kGraphMessageStopped. Null on the device and when not set.
    bool (*stop_requested)();
    // Device runs: a flag in host memory that the device reads from time to time during the
    // pairing of the end clusters; a non-zero value ends the run with kGraphMessageStopped.
    // Null on the host and when not set.
    const volatile int32_t* stop_flag;
};

// Outputs of one graph run.
struct GraphOutput {
    double* topology;      // K*K: endpoint-constrained floored distances of the geometry
    int64_t* edges;        // (K - 1) x 2, edge-id order, smaller vertex first
    double* gains;         // K - 1
    int64_t* components;   // K
    int64_t* paths;        // K x K, lineages root first (final order), -1 padded
    int64_t* lengths;      // K
};

// ----------------------------------------------------------- workspace layout
// Byte offsets of a GraphWork and of the PrimWork of one gains thread, every array on a
// 64-byte boundary.
struct GraphLayout {
    int64_t offsets[40];
    int64_t bytes;
};

SG_HD int64_t align64(int64_t bytes) { return (bytes + 63) & ~int64_t{63}; }

SG_HD int64_t heap_capacity(int64_t n) { return n > 1 ? n * (n - 1) / 2 : 1; }

SG_HD int64_t prim_work_bytes(int64_t n) {
    return align64(heap_capacity(n) * static_cast<int64_t>(sizeof(HeapEntry))) + align64(n) +
           4 * align64(n * 8) + align64(n * 8);
}

SG_HD PrimWork bind_prim_work(unsigned char* base, int64_t n) {
    PrimWork w;
    int64_t at = 0;
    w.heap = reinterpret_cast<HeapEntry*>(base + at);
    at += align64(heap_capacity(n) * static_cast<int64_t>(sizeof(HeapEntry)));
    w.in_tree = base + at;
    at += align64(n);
    w.source = reinterpret_cast<int64_t*>(base + at);
    at += align64(n * 8);
    w.target = reinterpret_cast<int64_t*>(base + at);
    at += align64(n * 8);
    w.weight = reinterpret_cast<double*>(base + at);
    at += align64(n * 8);
    w.order = reinterpret_cast<int64_t*>(base + at);
    return w;
}

SG_HD int64_t bit_length(uint64_t x) {
    int64_t bits = 0;
    while (x != 0) {
        ++bits;
        x >>= 1;
    }
    return bits;
}

// Bits of the exact integers of a pairing of m end clusters among k clusters whose costs span
// value_bits bits (at most 2098 for binary64 values: from 2^-1074 to below 2^1024), see
// end_pair_partners: the costs, one digit of bit_length(k) bits for each end cluster below them,
// the cost of an end cluster that must be paired above them, and the bound of the duals.
SG_HD int64_t end_pair_top_bits(int64_t m, int64_t k, int64_t value_bits) {
    return value_bits + bit_length(static_cast<uint64_t>(k)) * m + 1 +
           bit_length(static_cast<uint64_t>(m)) + 1;
}

SG_HD int64_t end_pair_words(int64_t m, int64_t k, int64_t value_bits) {
    return (end_pair_top_bits(m, k, value_bits) + 8 + 63) / 64;
}

// Layout of a graph run with K clusters; end_pairs > 0 adds the pairing workspace of that many end
// clusters (graph_end_pair_capacity).
SG_HD GraphLayout graph_layout(int64_t k, int64_t end_pairs = 0) {
    const int64_t ka = k + 1;
    const int64_t side = 2 * end_pairs + 1;
    const int64_t words = end_pairs > 0 ? end_pair_words(end_pairs, k, 2098) : 0;
    const int64_t counts[38] = {
        k * k * 8, k * k * 8, ka * ka * 8, ka * 8, ka * 8, ka * 8, ka * 8,
        (ka + 1) * 8, ka * 8, ka * 8, ka * 8, ka * 8, (ka + 1) * 8, 2 * ka * 8,
        k * 8, k * 8, k * 8, k * 8, k * 8, (k + 1) * static_cast<int64_t>(sizeof(SearchFrame)),
        k * 8, k * 8, k * 8, k * 8, k * 8, k * 8, k * 8, (k + 1) * 8, k * k * 8, k * 8,
        prim_work_bytes(ka),
        end_pairs > 0 ? side * words * 8 : 0, end_pairs * words * 8, end_pairs > 0 ? 6 * words * 8 : 0,
        end_pairs > 0 ? side * side * 8 : 0, end_pairs * end_pairs * 4, end_pairs > 0 ? side * (end_pairs + 1) * 4 : 0,
        end_pairs > 0 ? align64((10 * (side + 1) + 4 * end_pairs + 4) * 4) + end_pairs * 16 : 0};
    GraphLayout layout{};
    int64_t at = 0;
    for (int i = 0; i < 38; ++i) {
        layout.offsets[i] = at;
        at += align64(counts[i]);
    }
    layout.bytes = at;
    return layout;
}

SG_HD GraphWork bind_graph_work(unsigned char* base, int64_t k, int64_t end_pairs = 0) {
    const GraphLayout l = graph_layout(k, end_pairs);
    auto d = [&](int i) { return reinterpret_cast<double*>(base + l.offsets[i]); };
    auto n = [&](int i) { return reinterpret_cast<int64_t*>(base + l.offsets[i]); };
    GraphWork w;
    w.floored = d(0);
    w.graph = d(1);
    w.augmented = d(2);
    w.tree_weight = d(3);
    w.replacement = d(4);
    w.replacement_status = n(5);
    w.sort_scratch = d(6);
    w.row_start = n(7);
    w.tree_first = n(8);
    w.tree_second = n(9);
    w.tree_id = n(10);
    w.degree = n(11);
    w.adj_start = n(12);
    w.adj = n(13);
    w.ends = n(14);
    w.end_position = n(15);
    w.chosen_by = n(16);
    w.partner = n(17);
    w.best_partner = n(18);
    w.frames = reinterpret_cast<SearchFrame*>(base + l.offsets[19]);
    w.dist = n(20);
    w.parent = n(21);
    w.queue = n(22);
    w.leaf_dist = n(23);
    w.leaf_parent = n(24);
    w.members = n(25);
    w.leaves = n(26);
    w.lineage_start = n(27);
    w.lineage_nodes = n(28);
    w.lineage_order = n(29);
    w.prim = bind_prim_work(base + l.offsets[30], k + 1);
    w.end_pair = EndPairWork{};
    if (end_pairs > 0) {
        w.end_pair.capacity = end_pairs;
        w.end_pair.words = end_pair_words(end_pairs, k, 2098);
        w.end_pair.dual = reinterpret_cast<uint64_t*>(base + l.offsets[31]);
        w.end_pair.alone = reinterpret_cast<uint64_t*>(base + l.offsets[32]);
        w.end_pair.scratch = reinterpret_cast<uint64_t*>(base + l.offsets[33]);
        w.end_pair.best_edge = reinterpret_cast<int32_t*>(base + l.offsets[34]);
        w.end_pair.members = reinterpret_cast<int32_t*>(base + l.offsets[35]);
        w.end_pair.member_of = reinterpret_cast<int32_t*>(base + l.offsets[36]);
        w.end_pair.integers = reinterpret_cast<int32_t*>(base + l.offsets[37]);
        const int64_t integer_count = 10 * (2 * end_pairs + 2) + 4 * end_pairs + 4;
        w.end_pair.nearest = reinterpret_cast<int64_t*>(base + l.offsets[37] +
                                                    align64(integer_count * 4));
        w.end_pair.nearest_distance = reinterpret_cast<double*>(w.end_pair.nearest + end_pairs);
    }
    w.stop_requested = nullptr;
    w.stop_flag = nullptr;
    return w;
}

// ------------------------------------------------------------- matrix view
// Upper catalog of a K x K row-major matrix: the pair {u, v} has the weight
// max(W[lo, hi], W[hi, lo]) (0 = no edge), with an optional excluded pair.
struct CatalogView {
    const double* w;
    int64_t k;
    int64_t exclude_a;
    int64_t exclude_b;
};

SG_HD double cataloged(const CatalogView& v, int64_t r, int64_t c) {
    if (r == c) return v.w[r * v.k + c];
    const double x = v.w[r * v.k + c], y = v.w[c * v.k + r];
    return x < y ? y : x;
}

SG_HD double pair_weight(const CatalogView& v, int64_t a, int64_t b) {
    if ((a == v.exclude_a && b == v.exclude_b) || (a == v.exclude_b && b == v.exclude_a))
        return 0.0;
    const int64_t lo = a < b ? a : b;
    const int64_t hi = a < b ? b : a;
    return cataloged(v, lo, hi);
}

// ------------------------------------------------------------- Prim on a heap
// Binary max-heap on key = -weight. push: append and swap upward while the parent key is
// not larger. pop: the last entry replaces the root and moves down; the candidate child
// is the left one unless a right child has a strictly larger key; a swap happens only for
// a strictly larger child key.
SG_HD void heap_push(HeapEntry* items, int64_t& size, const HeapEntry& entry) {
    items[size] = entry;
    int64_t i = size;
    ++size;
    while (i > 0) {
        const int64_t parent = (i - 1) / 2;
        if (items[i].key < items[parent].key) break;
        const HeapEntry t = items[i];
        items[i] = items[parent];
        items[parent] = t;
        i = parent;
    }
}

SG_HD HeapEntry heap_pop(HeapEntry* items, int64_t& size) {
    const HeapEntry top = items[0];
    const HeapEntry last = items[size - 1];
    --size;
    const int64_t n = size;
    if (n > 0) {
        items[0] = last;
        int64_t i = 0;
        for (;;) {
            const int64_t left = 2 * i + 1;
            if (left >= n) break;
            const int64_t right = left + 1;
            const int64_t child =
                (right >= n || items[left].key >= items[right].key) ? left : right;
            if (!(items[i].key < items[child].key)) break;
            const HeapEntry t = items[i];
            items[i] = items[child];
            items[child] = t;
            i = child;
        }
    }
    return top;
}

// Prim's algorithm over the catalog of the view: a vertex that joins the tree pushes
// its pairs with the vertices outside the tree in increasing vertex index; roots in
// increasing vertex index (a forest for a disconnected graph). Returns the number of
// accepted edges (work.source/target/weight in acceptance order).
SG_HD int64_t grow_forest(const CatalogView& view, const PrimWork& work) {
    const int64_t k = view.k;
    for (int64_t i = 0; i < k; ++i) work.in_tree[i] = 0;
    int64_t size = 0;
    int64_t joined = 0;
    int64_t accepted = 0;
    auto join = [&](int64_t v) {
        work.in_tree[v] = 1;
        ++joined;
        for (int64_t u = 0; u < k; ++u) {
            if (u == v || work.in_tree[u]) continue;
            const double x = pair_weight(view, v, u);
            if (x == 0.0) continue;
            heap_push(work.heap, size,
                      HeapEntry{-x, static_cast<uint32_t>(v), static_cast<uint32_t>(u)});
        }
    };
    for (int64_t root = 0; root < k; ++root) {
        if (work.in_tree[root]) continue;
        join(root);
        while (size > 0) {
            if (joined == k) {
                size = 0;
                break;
            }
            const HeapEntry entry = heap_pop(work.heap, size);
            if (work.in_tree[entry.target]) continue;
            work.source[accepted] = entry.source;
            work.target[accepted] = entry.target;
            work.weight[accepted] = -entry.key;
            ++accepted;
            join(entry.target);
        }
    }
    return accepted;
}

// ---------------------------------------------------------------- tree step
SG_HD bool graph_failed(const GraphControl& c) { return c.status != 0; }

SG_HD void graph_fail(GraphControl& c, int64_t stage, int64_t status, int64_t message) {
    if (c.status != 0) return;
    c.status = status;
    c.stage = stage;
    c.message = message;
}

constexpr int64_t kStatusInvalid = 1;      // tnx_traj::Status::invalid_argument
constexpr int64_t kStatusUnsupported = 2;  // tnx_traj::Status::unsupported
constexpr int64_t kStatusReference = 4;    // tnx_traj::Status::reference_error

// Catalog scan, Prim and the tree arrays (edges in edge-id order with the smaller
// vertex first; adjacency of the n vertices sorted ascending in CSR form). Returns the
// number of tree edges, or -1 after recording a failure.
SG_HD int64_t build_tree(const CatalogView& view, GraphWork& w, GraphControl& c) {
    const int64_t k = view.k;
    for (int64_t i = 0; i < k * k; ++i)
        if (sg_isnan(view.w[i])) {
            graph_fail(c, kGraphStageLineages, kStatusInvalid, kGraphMessageNaN);
            return -1;
        }
    bool asymmetric = false;
    for (int64_t r = 0; r < k && !asymmetric; ++r)
        for (int64_t col = r + 1; col < k; ++col)
            if (!(view.w[r * k + col] == view.w[col * k + r])) {
                asymmetric = true;
                break;
            }
    int64_t total = 0;
    for (int64_t r = 0; r < k; ++r) {
        w.row_start[r] = total;
        for (int64_t col = r; col < k; ++col) total += cataloged(view, r, col) != 0.0 ? 1 : 0;
    }
    w.row_start[k] = total;
    if (total == 0) {
        graph_fail(c, kGraphStageLineages, kStatusReference, kGraphMessageNoEdges);
        return -1;
    }
    if (asymmetric) c.asymmetric = 1;
    const int64_t m = grow_forest(view, w.prim);
    for (int64_t e = 0; e < m; ++e) {
        const int64_t s = w.prim.source[e], t = w.prim.target[e];
        const int64_t a = s < t ? s : t;
        const int64_t b = s < t ? t : s;
        int64_t id = w.row_start[a];
        for (int64_t col = a; col < b; ++col) id += cataloged(view, a, col) != 0.0 ? 1 : 0;
        // Insertion in edge-id order (ids are distinct).
        int64_t pos = e;
        while (pos > 0 && w.tree_id[pos - 1] > id) {
            w.tree_first[pos] = w.tree_first[pos - 1];
            w.tree_second[pos] = w.tree_second[pos - 1];
            w.tree_id[pos] = w.tree_id[pos - 1];
            w.tree_weight[pos] = w.tree_weight[pos - 1];
            --pos;
        }
        w.tree_first[pos] = a;
        w.tree_second[pos] = b;
        w.tree_id[pos] = id;
        w.tree_weight[pos] = w.prim.weight[e];
    }
    return m;
}

// Adjacency (CSR, neighbors ascending) of the first `count` tree edges on n vertices,
// skipping edges with an endpoint >= n.
SG_HD void build_adjacency(GraphWork& w, int64_t n, int64_t count) {
    for (int64_t v = 0; v <= n; ++v) w.adj_start[v] = 0;
    for (int64_t e = 0; e < count; ++e) {
        if (w.tree_second[e] >= n) continue;
        ++w.adj_start[w.tree_first[e] + 1];
        ++w.adj_start[w.tree_second[e] + 1];
    }
    for (int64_t v = 0; v < n; ++v) w.adj_start[v + 1] += w.adj_start[v];
    for (int64_t v = 0; v < n; ++v) w.degree[v] = 0;
    for (int64_t e = 0; e < count; ++e) {
        const int64_t a = w.tree_first[e], b = w.tree_second[e];
        if (b >= n) continue;
        w.adj[w.adj_start[a] + w.degree[a]++] = b;
        w.adj[w.adj_start[b] + w.degree[b]++] = a;
    }
    for (int64_t v = 0; v < n; ++v) {
        int64_t* list = w.adj + w.adj_start[v];
        const int64_t len = w.adj_start[v + 1] - w.adj_start[v];
        for (int64_t i = 1; i < len; ++i) {
            const int64_t x = list[i];
            int64_t j = i;
            while (j > 0 && list[j - 1] > x) {
                list[j] = list[j - 1];
                --j;
            }
            list[j] = x;
        }
    }
}

// ------------------------------------------------------------- floors
// Floor of the lineage step: the entries must be finite and non-negative; the smallest
// positive entry / 1e6 is the lower bound of every entry (std::max order), the diagonal
// is 0.
SG_HD bool lineage_floor(const double* d, int64_t k, double* floored, GraphControl& c) {
    double smallest = sg_infinity();
    for (int64_t i = 0; i < k * k; ++i) {
        if (!sg_isfinite(d[i]) || d[i] < 0.0) {
            graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageFiniteNonNegative);
            return false;
        }
        if (d[i] > 0.0 && d[i] < smallest) smallest = d[i];
    }
    if (!(smallest < sg_infinity())) {
        graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageNoPositive);
        return false;
    }
    const double lower_bound = d_div(smallest, 1e6);
    for (int64_t i = 0; i < k * k; ++i) floored[i] = d[i] < lower_bound ? lower_bound : d[i];
    for (int64_t i = 0; i < k; ++i) floored[i * k + i] = 0.0;
    return true;
}

// ------------------------------------------------------- endpoint constraint
// Partners of the end clusters for a given pairing of end clusters, or when end pairs are not
// allowed (paired == nullptr): the assignment that a depth first search in end-cluster order
// and partner index order keeps when it keeps the first assignment of the smallest binary64
// total, found without the search.
//
// An end cluster that is not paired keeps a cluster that is not an end cluster, so these
// choices do not restrict each other. A binary64 sum does not decrease when one of its terms
// grows. The smallest total that can follow a partial assignment is therefore its total plus,
// in end-cluster order, the term of every later end cluster at its smallest value, and the
// assignment with all the smallest distances reaches the smallest total of all. The search
// keeps the first assignment, in end-cluster order and partner index order, that reaches this
// total: for each end cluster in turn, the partner with the lowest index below which the
// smallest total is still reached. The earlier end cluster of a pair adds the distance of the
// pair, the later one adds zero.
//
// w.ends and w.end_position hold the end clusters; paired[i] is the position of the end
// cluster that end cluster i is paired with, or -1. Writes w.best_partner. Returns false when
// an end cluster that is not paired has no cluster to keep (every cluster is an end cluster).
SG_HD bool independent_partners(const double* d, int64_t k, int64_t count, GraphWork& w,
                                const int64_t* paired = nullptr) {
    for (int64_t i = 0; i < count; ++i) {
        const int64_t e = w.ends[i];
        if (paired != nullptr && paired[i] >= 0) {
            w.frames[i].total = paired[i] > i ? d[e * k + w.ends[paired[i]]] : 0.0;
            continue;
        }
        double smallest = sg_infinity();
        for (int64_t cand = 0; cand < k; ++cand) {
            if (w.end_position[cand] >= 0) continue;
            if (d[e * k + cand] < smallest) smallest = d[e * k + cand];
        }
        if (!(smallest < sg_infinity())) return false;
        w.frames[i].total = smallest;
    }
    double minimum = 0.0;
    for (int64_t i = 0; i < count; ++i) minimum = d_add(minimum, w.frames[i].total);
    double total = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        const int64_t e = w.ends[i];
        if (paired != nullptr && paired[i] >= 0) {
            w.best_partner[i] = w.ends[paired[i]];
            total = d_add(total, w.frames[i].total);
            continue;
        }
        int64_t keep = -1;
        for (int64_t cand = 0; cand < k && keep < 0; ++cand) {
            if (w.end_position[cand] >= 0) continue;
            double reached = d_add(total, d[e * k + cand]);
            for (int64_t later = i + 1; later < count; ++later)
                reached = d_add(reached, w.frames[later].total);
            if (reached == minimum) keep = cand;
        }
        if (keep < 0) return false;   // not reached: the smallest distance gives the minimum
        w.best_partner[i] = keep;
        total = d_add(total, d[e * k + keep]);
    }
    return true;
}

// ------------------------------------------------------------ exact integers
// Two's complement integers of `words` 64-bit words, least significant word first.
SG_HD void wide_zero(uint64_t* x, int64_t words) {
    for (int64_t i = 0; i < words; ++i) x[i] = 0;
}

SG_HD void wide_copy(uint64_t* x, const uint64_t* y, int64_t words) {
    for (int64_t i = 0; i < words; ++i) x[i] = y[i];
}

// x += y
SG_HD void wide_add(uint64_t* x, const uint64_t* y, int64_t words) {
    uint64_t carry = 0;
    for (int64_t i = 0; i < words; ++i) {
        const uint64_t sum = x[i] + y[i];
        const uint64_t out = sum + carry;
        carry = (sum < x[i] ? 1u : 0u) | (out < sum ? 1u : 0u);
        x[i] = out;
    }
}

// x -= y
SG_HD void wide_sub(uint64_t* x, const uint64_t* y, int64_t words) {
    uint64_t borrow = 0;
    for (int64_t i = 0; i < words; ++i) {
        const uint64_t difference = x[i] - y[i];
        const uint64_t out = difference - borrow;
        borrow = (x[i] < y[i] ? 1u : 0u) | (difference < borrow ? 1u : 0u);
        x[i] = out;
    }
}

// x += value * 2^shift (value and the result non-negative, shift < 64 * words)
SG_HD void wide_add_shifted(uint64_t* x, uint64_t value, int64_t shift, int64_t words) {
    if (value == 0) return;
    int64_t i = shift / 64;
    const int64_t bit = shift % 64;
    uint64_t part[2] = {value << bit, bit == 0 ? 0u : value >> (64 - bit)};
    uint64_t carry = 0;
    for (int p = 0; p < 2 && i < words; ++p, ++i) {
        const uint64_t sum = x[i] + part[p];
        const uint64_t out = sum + carry;
        carry = (sum < x[i] ? 1u : 0u) | (out < sum ? 1u : 0u);
        x[i] = out;
    }
    for (; carry != 0 && i < words; ++i) {
        x[i] += 1;
        carry = x[i] == 0 ? 1u : 0u;
    }
}

SG_HD bool wide_negative(const uint64_t* x, int64_t words) { return (x[words - 1] >> 63) != 0; }

SG_HD bool wide_is_zero(const uint64_t* x, int64_t words) {
    for (int64_t i = 0; i < words; ++i)
        if (x[i] != 0) return false;
    return true;
}

// Sign of x - y.
SG_HD int wide_compare(const uint64_t* x, const uint64_t* y, int64_t words) {
    const bool x_negative = wide_negative(x, words), y_negative = wide_negative(y, words);
    if (x_negative != y_negative) return x_negative ? -1 : 1;
    for (int64_t i = words - 1; i >= 0; --i)
        if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
}

// x /= 2 for an even x (false when x is odd).
SG_HD bool wide_halve(uint64_t* x, int64_t words) {
    if ((x[0] & 1u) != 0) return false;
    const uint64_t sign = x[words - 1] & (uint64_t{1} << 63);
    for (int64_t i = 0; i < words; ++i)
        x[i] = (x[i] >> 1) | (i + 1 < words ? x[i + 1] << 63 : sign);
    return true;
}

// ------------------------------------------------------ pairs of end clusters
// With end pairs allowed, two end clusters may keep each other (a pair). An end cluster that is
// not paired keeps a cluster that is not an end cluster, at its smallest distance. The pairs
// make the exact total of the kept distances smallest; among equal totals the first
// assignment in end-cluster order and cluster index order is taken. The partners of the end
// clusters that are not paired then follow from independent_partners.
//
// Each assignment is given one integer: its exact total, as a multiple of the lowest bit of
// the costs, in the high bits, and below them one digit of bit_length(K) bits for each end
// cluster, most significant first: the kept cluster index plus one, or zero for an end
// cluster that answers the choice of an earlier end cluster. Two assignments never share an
// integer: at the first end cluster where they differ both choose freely and choose
// differently. The smaller integer is the smaller total or, at equal totals, the first
// assignment. The integer is the sum of the costs of the end clusters that are not paired
// (the cost of an end cluster alone: its smallest distance and the digit of its nearest
// cluster) and of the costs of the pairs (the distance from the earlier to the later end
// cluster and the digit of the later end cluster at the place of the earlier one). The
// assignment with the smallest integer is therefore the maximum weight matching of the end
// clusters in which a pair has the weight (cost alone + cost alone - cost of the pair), and
// it is unique. When every cluster is an end cluster, an end cluster alone costs more than
// all pairs together, so that every end cluster is paired when the number of end clusters
// is even.
//
// The matching is found by the primal-dual blossom algorithm of J. Edmonds (Canadian Journal
// of Mathematics 17 (1965) 449; Journal of Research of the National Bureau of Standards 69B
// (1965) 125) in the O(n^3) form described by Z. Galil (ACM Computing Surveys 18 (1986) 23),
// on the complete graph with the weights max(weight, 0) and with exact integer duals that
// hold twice the dual values. A pair of weight zero or less is dropped from the result: the
// rest is a matching of the original weights with the same, largest total, so it is the
// unique optimum. Every operation is an exact integer operation, so the host and the device
// give the same pairs.

// Integer arrays of the matching (each 2n + 2 entries unless noted).
struct EndPairState {
    int64_t n;            // end clusters (vertices 1..n)
    int64_t side;         // 2n + 1
    int64_t words;
    int64_t blossoms;     // largest vertex or blossom index in use
    int64_t stamp;        // visit stamp of the common-ancestor walk
    int64_t queue_head;
    int64_t queue_tail;
    int64_t digit_bits;   // bits of one digit
    int64_t lowest_bit;   // exponent of the lowest bit of the costs
    bool all_ends;        // every cluster is an end cluster
    int32_t* mate;        // vertex of the matched edge on the other side, 0 = free
    int32_t* slack_from;  // vertex of the best edge into a top-level blossom, 0 = none
    int32_t* top;         // top-level blossom of a vertex or blossom, 0 = unused blossom
    int32_t* parent;      // vertex from which a T-blossom was reached
    int32_t* label;       // -1 free of the forest, 0 outer (S), 1 inner (T)
    int32_t* visit;
    int32_t* member_count;
    int32_t* queue;       // 2n + 2
    int32_t* stack;       // 4n + 4
    const double* d;
    int64_t k;
    const int64_t* ends;
    EndPairWork* work;
};

SG_HD uint64_t* end_pair_dual(const EndPairState& h, int64_t x) { return h.work->dual + x * h.words; }

SG_HD int32_t& edge_from(const EndPairState& h, int64_t a, int64_t b) {
    return h.work->best_edge[2 * (a * h.side + b)];
}

SG_HD int32_t& edge_to(const EndPairState& h, int64_t a, int64_t b) {
    return h.work->best_edge[2 * (a * h.side + b) + 1];
}

SG_HD int32_t& member(const EndPairState& h, int64_t b, int64_t i) {
    return h.work->members[(b - h.n - 1) * h.n + i];
}

SG_HD int32_t& member_of(const EndPairState& h, int64_t b, int64_t x) {
    return h.work->member_of[b * (h.n + 1) + x];
}

// Splits a positive binary64 value into an odd integer and the exponent of its lowest bit.
SG_HD void split_value(double value, uint64_t* odd, int64_t* exponent) {
    const uint64_t bits = tnx_traj::mst::detail::ext80_bits_of(value);
    const int64_t field = static_cast<int64_t>((bits >> 52) & 0x7ffu);
    uint64_t mantissa = bits & ((uint64_t{1} << 52) - 1);
    int64_t e = -1074;
    if (field != 0) {
        mantissa |= uint64_t{1} << 52;
        e = field - 1075;
    }
    while ((mantissa & 1u) == 0) {
        mantissa >>= 1;
        ++e;
    }
    *odd = mantissa;
    *exponent = e;
}

// x += value as an integer of the scale of h, placed above the digits (value >= 0).
SG_HD void add_value(const EndPairState& h, uint64_t* x, double value) {
    if (!(value > 0.0)) return;
    uint64_t odd = 0;
    int64_t exponent = 0;
    split_value(value, &odd, &exponent);
    wide_add_shifted(x, odd, exponent - h.lowest_bit + h.digit_bits * h.n, h.words);
}

// x += digit placed at the digit of end cluster i (0-based).
SG_HD void add_digit(const EndPairState& h, uint64_t* x, int64_t i, int64_t digit) {
    wide_add_shifted(x, static_cast<uint64_t>(digit), h.digit_bits * (h.n - 1 - i), h.words);
}

// out = max(weight of the pair of vertices u and v, 0); 0 for u == v.
SG_HD void pair_weight_of(const EndPairState& h, int64_t u, int64_t v, uint64_t* out,
                          uint64_t* cost) {
    wide_zero(out, h.words);
    if (u == v) return;
    const int64_t i = (u < v ? u : v) - 1, l = (u < v ? v : u) - 1;
    wide_copy(out, h.work->alone + i * h.words, h.words);
    wide_add(out, h.work->alone + l * h.words, h.words);
    wide_zero(cost, h.words);
    add_value(h, cost, h.d[h.ends[i] * h.k + h.ends[l]]);
    add_digit(h, cost, i, h.ends[l] + 1);
    wide_sub(out, cost, h.words);
    if (wide_negative(out, h.words)) wide_zero(out, h.words);
}

// out = dual(u) + dual(v) - 2 max(weight(u, v), 0) for the edge (u, v) of two vertices.
SG_HD void edge_slack(const EndPairState& h, int64_t u, int64_t v, uint64_t* out, uint64_t* weight,
                      uint64_t* cost) {
    pair_weight_of(h, u, v, weight, cost);
    wide_copy(out, end_pair_dual(h, u), h.words);
    wide_add(out, end_pair_dual(h, v), h.words);
    wide_sub(out, weight, h.words);
    wide_sub(out, weight, h.words);
}

// Slack of the best edge between a and b (scratch 0..2 used, result in scratch 0).
SG_HD const uint64_t* best_slack(const EndPairState& h, int64_t a, int64_t b) {
    uint64_t* s = h.work->scratch;
    edge_slack(h, edge_from(h, a, b), edge_to(h, a, b), s, s + h.words, s + 2 * h.words);
    return s;
}

// True when the edge (u, v) of two vertices has a smaller slack than the edge (x, y).
SG_HD bool slack_less(const EndPairState& h, int64_t u, int64_t v, int64_t x, int64_t y) {
    uint64_t* s = h.work->scratch;
    edge_slack(h, u, v, s, s + h.words, s + 2 * h.words);
    edge_slack(h, x, y, s + 3 * h.words, s + h.words, s + 2 * h.words);
    return wide_compare(s, s + 3 * h.words, h.words) < 0;
}

SG_HD bool queue_push_vertex(EndPairState& h, int64_t v) {
    if (h.queue_tail >= 2 * h.n + 2) return false;
    h.queue[h.queue_tail++] = static_cast<int32_t>(v);
    return true;
}

// Queues the vertices of the top-level blossom x.
SG_HD bool queue_push(EndPairState& h, int64_t x) {
    if (x <= h.n) return queue_push_vertex(h, x);
    for (int64_t v = 1; v <= h.n; ++v)
        if (h.top[v] == x && !queue_push_vertex(h, v)) return false;
    return true;
}

// Sets the top-level blossom of x and of everything inside x to b.
SG_HD void set_top(EndPairState& h, int64_t x, int64_t b) {
    int64_t size = 0;
    h.stack[size++] = static_cast<int32_t>(x);
    while (size > 0) {
        const int64_t y = h.stack[--size];
        h.top[y] = static_cast<int32_t>(b);
        if (y > h.n)
            for (int64_t i = 0; i < h.member_count[y]; ++i) h.stack[size++] = member(h, y, i);
    }
}

// Reverses the members first..last-1 of blossom b.
SG_HD void reverse_members(EndPairState& h, int64_t b, int64_t first, int64_t last) {
    for (int64_t lo = first, hi = last - 1; lo < hi; ++lo, --hi) {
        const int32_t t = member(h, b, lo);
        member(h, b, lo) = member(h, b, hi);
        member(h, b, hi) = t;
    }
}

// Position of the sub-blossom xr in the member list of b, the list reversed after its base
// when the position is odd, so that the returned position is even.
SG_HD int64_t member_position(EndPairState& h, int64_t b, int64_t xr) {
    const int64_t count = h.member_count[b];
    int64_t position = 0;
    while (member(h, b, position) != xr) ++position;
    if (position % 2 == 1) {
        reverse_members(h, b, 1, count);
        return count - position;
    }
    return position;
}

// Matches the top-level blossom u through its best edge to v, re-basing the blossoms inside.
SG_HD void set_mate(EndPairState& h, int64_t u0, int64_t v0) {
    int64_t size = 0;
    h.stack[size++] = static_cast<int32_t>(u0);
    h.stack[size++] = static_cast<int32_t>(v0);
    while (size > 0) {
        const int64_t v = h.stack[--size];
        const int64_t u = h.stack[--size];
        h.mate[u] = edge_to(h, u, v);
        if (u <= h.n) continue;
        const int64_t xr = member_of(h, u, edge_from(h, u, v));
        const int64_t position = member_position(h, u, xr);
        for (int64_t i = 0; i < position; ++i) {
            h.stack[size++] = member(h, u, i);
            h.stack[size++] = member(h, u, i ^ 1);
        }
        h.stack[size++] = static_cast<int32_t>(xr);
        h.stack[size++] = static_cast<int32_t>(v);
        // Rotate the member list left by `position` (three reversals), so that xr is the base.
        const int64_t count = h.member_count[u];
        reverse_members(h, u, 0, position);
        reverse_members(h, u, position, count);
        reverse_members(h, u, 0, count);
    }
}

SG_HD void augment(EndPairState& h, int64_t u, int64_t v) {
    for (;;) {
        const int64_t next = h.top[h.mate[u]];
        set_mate(h, u, v);
        if (next == 0) return;
        set_mate(h, next, h.top[h.parent[next]]);
        u = h.top[h.parent[next]];
        v = next;
    }
}

SG_HD int64_t common_ancestor(EndPairState& h, int64_t u, int64_t v) {
    ++h.stamp;
    while (u != 0 || v != 0) {
        if (u != 0) {
            if (h.visit[u] == h.stamp) return u;
            h.visit[u] = static_cast<int32_t>(h.stamp);
            u = h.top[h.mate[u]];
            if (u != 0) u = h.top[h.parent[u]];
        }
        const int64_t t = u;
        u = v;
        v = t;
    }
    return 0;
}

SG_HD void update_slack(EndPairState& h, int64_t u, int64_t x) {
    if (h.slack_from[x] == 0 ||
        slack_less(h, edge_from(h, u, x), edge_to(h, u, x), edge_from(h, h.slack_from[x], x),
                   edge_to(h, h.slack_from[x], x)))
        h.slack_from[x] = static_cast<int32_t>(u);
}

SG_HD void set_slack(EndPairState& h, int64_t x) {
    h.slack_from[x] = 0;
    for (int64_t u = 1; u <= h.n; ++u)
        if (edge_from(h, u, x) != 0 && h.top[u] != x && h.label[h.top[u]] == 0)
            update_slack(h, u, x);
}

SG_HD bool add_blossom(EndPairState& h, int64_t u, int64_t ancestor, int64_t v) {
    int64_t b = h.n + 1;
    while (b <= h.blossoms && h.top[b] != 0) ++b;
    if (b > h.blossoms) ++h.blossoms;
    wide_zero(end_pair_dual(h, b), h.words);
    h.label[b] = 0;
    h.mate[b] = h.mate[ancestor];
    int64_t count = 0;
    member(h, b, count++) = static_cast<int32_t>(ancestor);
    for (int64_t x = u; x != ancestor;) {
        const int64_t y = h.top[h.mate[x]];
        member(h, b, count++) = static_cast<int32_t>(x);
        member(h, b, count++) = static_cast<int32_t>(y);
        if (!queue_push(h, y)) return false;
        x = h.top[h.parent[y]];
    }
    reverse_members(h, b, 1, count);
    for (int64_t x = v; x != ancestor;) {
        const int64_t y = h.top[h.mate[x]];
        member(h, b, count++) = static_cast<int32_t>(x);
        member(h, b, count++) = static_cast<int32_t>(y);
        if (!queue_push(h, y)) return false;
        x = h.top[h.parent[y]];
    }
    h.member_count[b] = static_cast<int32_t>(count);
    set_top(h, b, b);
    for (int64_t x = 1; x <= h.blossoms; ++x) {
        edge_from(h, b, x) = edge_to(h, b, x) = 0;
        edge_from(h, x, b) = edge_to(h, x, b) = 0;
    }
    for (int64_t x = 1; x <= h.n; ++x) member_of(h, b, x) = 0;
    for (int64_t i = 0; i < count; ++i) {
        const int64_t xs = member(h, b, i);
        for (int64_t x = 1; x <= h.blossoms; ++x) {
            if (x == b || edge_from(h, xs, x) == 0) continue;
            if (edge_from(h, b, x) == 0 ||
                slack_less(h, edge_from(h, xs, x), edge_to(h, xs, x), edge_from(h, b, x),
                           edge_to(h, b, x))) {
                edge_from(h, b, x) = edge_from(h, xs, x);
                edge_to(h, b, x) = edge_to(h, xs, x);
                edge_from(h, x, b) = edge_from(h, x, xs);
                edge_to(h, x, b) = edge_to(h, x, xs);
            }
        }
        for (int64_t x = 1; x <= h.n; ++x)
            if (member_of(h, xs, x) != 0) member_of(h, b, x) = static_cast<int32_t>(xs);
    }
    set_slack(h, b);
    return true;
}

// Expands the inner blossom b whose dual reached zero.
SG_HD bool expand_blossom(EndPairState& h, int64_t b) {
    const int64_t count = h.member_count[b];
    for (int64_t i = 0; i < count; ++i) set_top(h, member(h, b, i), member(h, b, i));
    const int64_t xr = member_of(h, b, edge_from(h, b, h.parent[b]));
    const int64_t position = member_position(h, b, xr);
    for (int64_t i = 0; i < position; i += 2) {
        const int64_t xs = member(h, b, i), xns = member(h, b, i + 1);
        h.parent[xs] = edge_from(h, xns, xs);
        h.label[xs] = 1;
        h.label[xns] = 0;
        h.slack_from[xs] = 0;
        set_slack(h, xns);
        if (!queue_push(h, xns)) return false;
    }
    h.label[xr] = 1;
    h.parent[xr] = h.parent[b];
    for (int64_t i = position + 1; i < count; ++i) {
        const int64_t xs = member(h, b, i);
        h.label[xs] = -1;
        set_slack(h, xs);
    }
    h.top[b] = 0;
    return true;
}

// Outcome of one search for an augmenting path.
enum EndPairStep : int { kEndPairDone = 0, kEndPairAugmented = 1, kEndPairStopped = 2, kEndPairInternal = 3 };

// A tight edge (eu, ev) from an outer blossom: grows the forest, forms a blossom or augments.
SG_HD int found_edge(EndPairState& h, int64_t eu, int64_t ev) {
    const int64_t u = h.top[eu], v = h.top[ev];
    if (h.label[v] == -1) {
        h.parent[v] = static_cast<int32_t>(eu);
        h.label[v] = 1;
        const int64_t next = h.top[h.mate[v]];
        h.slack_from[v] = 0;
        h.slack_from[next] = 0;
        h.label[next] = 0;
        return queue_push(h, next) ? kEndPairDone : kEndPairInternal;
    }
    if (h.label[v] == 0) {
        const int64_t ancestor = common_ancestor(h, u, v);
        if (ancestor == 0) {
            augment(h, u, v);
            augment(h, v, u);
            return kEndPairAugmented;
        }
        if (!add_blossom(h, u, ancestor, v)) return kEndPairInternal;
    }
    return kEndPairDone;
}

// Asks the caller whether to stop (host: stop_requested, device: the flag in host memory).
SG_HD bool stop_asked(const GraphWork& w) {
#if defined(__CUDA_ARCH__)
    return w.stop_flag != nullptr && *w.stop_flag != 0;
#else
    return w.stop_requested != nullptr && w.stop_requested();
#endif
}

// On the device one thread runs the whole matching, and one round of dual changes can take
// many seconds there, so the device also reads the flag for every vertex it scans (a read of
// host memory). On the host the rounds ask (stop_asked), because asking takes the
// interpreter lock.
SG_HD bool stop_asked_on_device(const GraphWork& w) {
#if defined(__CUDA_ARCH__)
    return w.stop_flag != nullptr && *w.stop_flag != 0;
#else
    (void)w;
    return false;
#endif
}

// One search for an augmenting path with its dual changes.
SG_HD int end_pair_phase(EndPairState& h, const GraphWork& w) {
    const int64_t words = h.words;
    uint64_t* delta = h.work->scratch + 4 * words;
    uint64_t* candidate = h.work->scratch + 5 * words;
    for (int64_t x = 1; x <= h.blossoms; ++x) {
        h.label[x] = -1;
        h.slack_from[x] = 0;
    }
    h.queue_head = h.queue_tail = 0;
    for (int64_t x = 1; x <= h.blossoms; ++x)
        if (h.top[x] == x && h.mate[x] == 0) {
            h.parent[x] = 0;
            h.label[x] = 0;
            if (!queue_push(h, x)) return kEndPairInternal;
        }
    if (h.queue_tail == 0) return kEndPairDone;
    for (;;) {
        while (h.queue_head < h.queue_tail) {
            const int64_t u = h.queue[h.queue_head++];
            if (h.label[h.top[u]] == 1) continue;
            if (stop_asked_on_device(w)) return kEndPairStopped;
            for (int64_t v = 1; v <= h.n; ++v) {
                if (v == u || h.top[u] == h.top[v]) continue;
                uint64_t* s = h.work->scratch;
                edge_slack(h, u, v, s, s + words, s + 2 * words);
                if (wide_is_zero(s, words)) {
                    const int outcome = found_edge(h, u, v);
                    if (outcome != kEndPairDone) return outcome;
                } else {
                    update_slack(h, u, h.top[v]);
                }
            }
        }
        if (stop_asked(w)) return kEndPairStopped;
        bool have_delta = false;
        for (int64_t b = h.n + 1; b <= h.blossoms; ++b)
            if (h.top[b] == b && h.label[b] == 1) {
                wide_copy(candidate, end_pair_dual(h, b), words);
                if (!wide_halve(candidate, words)) return kEndPairInternal;
                if (!have_delta || wide_compare(candidate, delta, words) < 0) {
                    wide_copy(delta, candidate, words);
                    have_delta = true;
                }
            }
        for (int64_t x = 1; x <= h.blossoms; ++x)
            if (h.top[x] == x && h.slack_from[x] != 0 && h.label[x] != 1) {
                wide_copy(candidate, best_slack(h, h.slack_from[x], x), words);
                if (h.label[x] == 0 && !wide_halve(candidate, words)) return kEndPairInternal;
                if (!have_delta || wide_compare(candidate, delta, words) < 0) {
                    wide_copy(delta, candidate, words);
                    have_delta = true;
                }
            }
        for (int64_t u = 1; u <= h.n; ++u) {
            const int32_t l = h.label[h.top[u]];
            if (l == 0) {
                if (!have_delta || wide_compare(end_pair_dual(h, u), delta, words) <= 0)
                    return kEndPairDone;
                wide_sub(end_pair_dual(h, u), delta, words);
            } else if (l == 1) {
                wide_add(end_pair_dual(h, u), delta, words);
            }
        }
        for (int64_t b = h.n + 1; b <= h.blossoms; ++b)
            if (h.top[b] == b) {
                if (h.label[b] == 0) {
                    wide_add(end_pair_dual(h, b), delta, words);
                    wide_add(end_pair_dual(h, b), delta, words);
                } else if (h.label[b] == 1) {
                    wide_sub(end_pair_dual(h, b), delta, words);
                    wide_sub(end_pair_dual(h, b), delta, words);
                }
            }
        h.queue_head = h.queue_tail = 0;
        for (int64_t x = 1; x <= h.blossoms; ++x)
            if (h.top[x] == x && h.slack_from[x] != 0 && h.top[h.slack_from[x]] != x &&
                wide_is_zero(best_slack(h, h.slack_from[x], x), words)) {
                const int outcome = found_edge(h, edge_from(h, h.slack_from[x], x),
                                               edge_to(h, h.slack_from[x], x));
                if (outcome != kEndPairDone) return outcome;
            }
        for (int64_t b = h.n + 1; b <= h.blossoms; ++b)
            if (h.top[b] == b && h.label[b] == 1 && wide_is_zero(end_pair_dual(h, b), words) &&
                !expand_blossom(h, b))
                return kEndPairInternal;
    }
}

// Pairs of the `count` end clusters in w.ends with end pairs allowed. Writes paired[i] (the
// position of the end cluster that end cluster i keeps, or -1). Returns kEndPairDone, or
// kEndPairStopped / kEndPairInternal.
SG_HD int end_pair_partners(const double* d, int64_t k, int64_t count, GraphWork& w,
                        int64_t* paired) {
    EndPairWork& work = w.end_pair;
    const int64_t n = count;
    if (n > work.capacity) return kEndPairInternal;
    // Nearest cluster that is not an end cluster (lowest index among equal distances).
    bool all_ends = true;
    for (int64_t c = 0; c < k; ++c)
        if (w.end_position[c] < 0) all_ends = false;
    for (int64_t i = 0; i < n; ++i) {
        paired[i] = -1;
        work.nearest[i] = -1;
        work.nearest_distance[i] = 0.0;
        if (all_ends) continue;
        const int64_t e = w.ends[i];
        double smallest = sg_infinity();
        for (int64_t c = 0; c < k; ++c) {
            if (w.end_position[c] >= 0) continue;
            if (d[e * k + c] < smallest) {
                smallest = d[e * k + c];
                work.nearest[i] = c;
            }
        }
        work.nearest_distance[i] = smallest;
    }
    if (n < 2) return kEndPairDone;
    // Scale of the exact integers: the lowest and the highest bit of the positive costs.
    int64_t lowest = 0, highest = 0;
    bool any = false;
    auto cover = [&](double value) {
        if (!(value > 0.0)) return;
        uint64_t odd = 0;
        int64_t exponent = 0;
        split_value(value, &odd, &exponent);
        const int64_t top_bit = exponent + bit_length(odd);
        if (!any || exponent < lowest) lowest = exponent;
        if (!any || top_bit > highest) highest = top_bit;
        any = true;
    };
    for (int64_t i = 0; i < n; ++i) {
        if (!all_ends) cover(work.nearest_distance[i]);
        for (int64_t l = i + 1; l < n; ++l) cover(d[w.ends[i] * k + w.ends[l]]);
    }
    EndPairState h{};
    h.n = n;
    h.side = 2 * n + 1;
    h.digit_bits = bit_length(static_cast<uint64_t>(k));
    h.lowest_bit = lowest;
    h.all_ends = all_ends;
    h.words = end_pair_words(n, k, any ? highest - lowest : 0);
    h.d = d;
    h.k = k;
    h.ends = w.ends;
    if (h.words > end_pair_words(work.capacity, k, 2098)) return kEndPairInternal;
    // The dual arrays and the cost of an end cluster alone use the words of this run.
    work.words = h.words;
    h.work = &work;
    const int64_t slots = 2 * n + 2;
    int32_t* ints = work.integers;
    h.mate = ints;
    h.slack_from = ints + slots;
    h.top = ints + 2 * slots;
    h.parent = ints + 3 * slots;
    h.label = ints + 4 * slots;
    h.visit = ints + 5 * slots;
    h.member_count = ints + 6 * slots;
    h.queue = ints + 7 * slots;
    h.stack = ints + 8 * slots;
    for (int64_t x = 0; x < 7 * slots; ++x) ints[x] = 0;
    for (int64_t v = 0; v <= n; ++v) h.top[v] = static_cast<int32_t>(v);
    h.blossoms = n;
    h.stamp = 0;
    // Cost of each end cluster alone.
    const int64_t top_bits = end_pair_top_bits(n, k, any ? highest - lowest : 0);
    for (int64_t i = 0; i < n; ++i) {
        uint64_t* alone = work.alone + i * h.words;
        wide_zero(alone, h.words);
        if (all_ends) {
            wide_add_shifted(alone, 1u, top_bits - 1, h.words);
        } else {
            add_value(h, alone, work.nearest_distance[i]);
            add_digit(h, alone, i, work.nearest[i] + 1);
        }
    }
    // Edges and duals: the duals start at the largest weight.
    uint64_t* largest = work.scratch + 4 * h.words;
    uint64_t* weight = work.scratch + 5 * h.words;
    wide_zero(largest, h.words);
    for (int64_t u = 0; u < h.side; ++u)
        for (int64_t v = 0; v < h.side; ++v) {
            const bool edge = u >= 1 && u <= n && v >= 1 && v <= n && u != v;
            edge_from(h, u, v) = edge ? static_cast<int32_t>(u) : 0;
            edge_to(h, u, v) = edge ? static_cast<int32_t>(v) : 0;
        }
    for (int64_t u = 1; u <= n; ++u) {
        if (stop_asked_on_device(w)) return kEndPairStopped;
        for (int64_t v = u + 1; v <= n; ++v) {
            pair_weight_of(h, u, v, weight, work.scratch);
            if (wide_compare(weight, largest, h.words) > 0) wide_copy(largest, weight, h.words);
        }
    }
    for (int64_t x = 0; x < h.side; ++x) {
        const bool vertex = x >= 1 && x <= n;
        for (int64_t v = 0; v <= n; ++v)
            member_of(h, x, v) = (vertex && v == x) ? static_cast<int32_t>(x) : 0;
        if (vertex)
            wide_copy(end_pair_dual(h, x), largest, h.words);
        else
            wide_zero(end_pair_dual(h, x), h.words);
    }
    for (;;) {
        const int outcome = end_pair_phase(h, w);
        if (outcome == kEndPairAugmented) continue;
        if (outcome != kEndPairDone) return outcome;
        break;
    }
    // Pairs of positive weight (the others do not change the total).
    for (int64_t u = 1; u <= n; ++u) {
        const int64_t v = h.mate[u];
        if (v == 0) continue;
        if (v < 1 || v > n || h.mate[v] != u) return kEndPairInternal;
        uint64_t* exact = work.scratch;
        wide_copy(exact, work.alone + (u - 1) * h.words, h.words);
        wide_add(exact, work.alone + (v - 1) * h.words, h.words);
        uint64_t* cost = work.scratch + h.words;
        wide_zero(cost, h.words);
        const int64_t i = (u < v ? u : v) - 1, l = (u < v ? v : u) - 1;
        add_value(h, cost, d[w.ends[i] * k + w.ends[l]]);
        add_digit(h, cost, i, w.ends[l] + 1);
        wide_sub(exact, cost, h.words);
        if (wide_negative(exact, h.words) || wide_is_zero(exact, h.words)) continue;
        paired[u - 1] = v - 1;
    }
    return kEndPairDone;
}

// Every end cluster keeps one neighbor (or, with end pairs allowed, two end clusters may keep
// each other); see independent_partners and end_pair_partners for the choice. Entries of d must
// be finite and non-negative. Writes the constrained matrix to out (which may not alias d).
SG_HD bool endpoint_constraint(const double* d, int64_t k, const int64_t* endpoints,
                               int64_t endpoint_count, bool allow_end_pairs, double* out,
                               GraphWork& w, GraphControl& c, int64_t stage) {
    if (d == nullptr || out == nullptr || k < 1 || endpoint_count < 0 ||
        (endpoint_count > 0 && endpoints == nullptr)) {
        graph_fail(c, stage, kStatusInvalid, kGraphMessageInvalidArguments);
        return false;
    }
    for (int64_t i = 0; i < k * k; ++i)
        if (!sg_isfinite(d[i]) || d[i] < 0.0) {
            graph_fail(c, stage, kStatusUnsupported, kGraphMessageFiniteNonNegative);
            return false;
        }
    for (int64_t i = 0; i < k; ++i) {
        w.end_position[i] = -1;
        w.chosen_by[i] = -1;
    }
    int64_t count = 0;
    for (int64_t i = 0; i < endpoint_count; ++i) {
        const int64_t e = endpoints[i];
        if (e < 0 || e >= k) {
            graph_fail(c, stage, kStatusInvalid, kGraphMessageEndpointRange);
            return false;
        }
        if (w.end_position[e] >= 0) continue;
        w.end_position[e] = count;
        w.ends[count++] = e;
    }
    for (int64_t i = 0; i < count; ++i) w.partner[i] = -1;
    bool have_best = false;
    if (!allow_end_pairs) {
        have_best = independent_partners(d, k, count, w);
    } else {
        const int outcome = end_pair_partners(d, k, count, w, w.partner);
        if (outcome == kEndPairStopped) {
            graph_fail(c, stage, kStatusInvalid, kGraphMessageStopped);
            return false;
        }
        if (outcome != kEndPairDone) {
            graph_fail(c, stage, kStatusInvalid, kGraphMessageInvalidArguments);
            return false;
        }
        bool complete = true;
        for (int64_t i = 0; i < count; ++i)
            if (w.partner[i] < 0 && w.end_pair.nearest[i] < 0) complete = false;
        have_best = complete && independent_partners(d, k, count, w, w.partner);
    }
    if (!have_best) {
        graph_fail(c, stage, kStatusReference, kGraphMessageNoSolvableTree);
        return false;
    }
    for (int64_t i = 0; i < k * k; ++i) out[i] = d[i];
    for (int64_t i = 0; i < count; ++i) {
        const int64_t e = w.ends[i];
        const int64_t keep = w.best_partner[i];
        for (int64_t col = 0; col < k; ++col) {
            if (col == keep) continue;
            out[e * k + col] = 0.0;
            out[col * k + e] = 0.0;
        }
    }
    return true;
}

// ----------------------------------------------------------------- gains
// Degrees of the cataloged graph and the constants of the gains. Returns false after a
// failure (non-finite tree weight).
SG_HD bool gains_prepare(const CatalogView& view, int64_t m, GraphWork& w, GraphControl& c,
                         GraphScalars& s) {
    const int64_t k = view.k;
    if (m == 0) return true;
    for (int64_t i = 0; i < m; ++i)
        if (!sg_isfinite(w.tree_weight[i])) {
            graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageNonfiniteWeight);
            return false;
        }
    s.total = tnx_traj::mst::detail::ext_sum(w.tree_weight, m);
    double offset = w.tree_weight[0];
    for (int64_t i = 1; i < m; ++i) offset = w.tree_weight[i] < offset ? w.tree_weight[i] : offset;
    s.shifted_offset = d_div(offset, 1e8);
    for (int64_t v = 0; v < k; ++v) w.degree[v] = 0;
    for (int64_t r = 0; r < k; ++r)
        for (int64_t col = r + 1; col < k; ++col)
            if (pair_weight(view, r, col) != 0.0) {
                ++w.degree[r];
                ++w.degree[col];
            }
    return true;
}

// Sum of the minimum spanning forest of the graph without tree edge e (+inf when an
// endpoint of e has degree <= 1): the replacement edges in edge-id order (the
// lexicographic order of (smaller, larger) vertex), summed in binary80. Writes the sum
// and a status (0, or 2 for a non-finite replacement weight).
SG_HD void replacement_sum(const double* matrix, int64_t k, int64_t first, int64_t second,
                           const int64_t* degree, const PrimWork& work, double* sum,
                           int64_t* status) {
    *status = 0;
    if (degree[first] <= 1 || degree[second] <= 1) {
        *sum = sg_infinity();
        return;
    }
    const CatalogView reduced{matrix, k, first, second};
    const int64_t m = grow_forest(reduced, work);
    for (int64_t j = 0; j < m; ++j) {
        const int64_t a = work.source[j] < work.target[j] ? work.source[j] : work.target[j];
        const int64_t b = work.source[j] < work.target[j] ? work.target[j] : work.source[j];
        work.order[j] = a * k + b;
    }
    // Insertion sort of the keys with their weights (distinct keys).
    for (int64_t j = 1; j < m; ++j) {
        const int64_t key = work.order[j];
        const double weight = work.weight[j];
        int64_t pos = j;
        while (pos > 0 && work.order[pos - 1] > key) {
            work.order[pos] = work.order[pos - 1];
            work.weight[pos] = work.weight[pos - 1];
            --pos;
        }
        work.order[pos] = key;
        work.weight[pos] = weight;
    }
    for (int64_t j = 0; j < m; ++j)
        if (!sg_isfinite(work.weight[j])) {
            *status = 2;
            *sum = 0.0;
            return;
        }
    *sum = tnx_traj::mst::detail::ext_sum(work.weight, m);
}

// Gains (R_e - T) / (w_e + min weight / 1e8) in edge-id order.
SG_HD bool gains_finish(int64_t m, GraphWork& w, GraphControl& c, const GraphScalars& s,
                        double* gains) {
    for (int64_t i = 0; i < m; ++i)
        if (w.replacement_status[i] != 0) {
            graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageNonfiniteWeight);
            return false;
        }
    for (int64_t i = 0; i < m; ++i) {
        const double numerator = d_sub(w.replacement[i], s.total);
        const double denominator = d_add(w.tree_weight[i], s.shifted_offset);
        gains[i] = d_div(numerator, denominator);
    }
    return true;
}

// --------------------------------------------------------------- lineages
SG_HD void bfs(const GraphWork& w, int64_t k, int64_t source, int64_t* dist, int64_t* parent) {
    for (int64_t v = 0; v < k; ++v) {
        dist[v] = -1;
        parent[v] = -1;
    }
    int64_t head = 0, tail = 0;
    w.queue[tail++] = source;
    dist[source] = 0;
    while (head < tail) {
        const int64_t v = w.queue[head++];
        for (int64_t p = w.adj_start[v]; p < w.adj_start[v + 1]; ++p) {
            const int64_t u = w.adj[p];
            if (dist[u] >= 0) continue;
            dist[u] = dist[v] + 1;
            parent[u] = v;
            w.queue[tail++] = u;
        }
    }
}

// Components (numbered in the order of their smallest vertex), roots and lineages of the
// forest in w.adj (K vertices). The root of a component is the first start cluster in
// it, else the leaf with the largest average number of vertices on the paths to the
// other leaves (first in vertex order). Lineages run from the root to every other leaf,
// leaves in vertex order, components in order; a component of one vertex is its own
// lineage. The lineages are then ordered by decreasing length (stable).
SG_HD void form_lineages(GraphWork& w, int64_t k, const int64_t* starts, int64_t start_count,
                         GraphControl& c, GraphOutput& out) {
    for (int64_t v = 0; v < k; ++v) out.components[v] = -1;
    int64_t component_count = 0;
    int64_t lineage_count = 0;
    int64_t node_count = 0;
    w.lineage_start[0] = 0;
    for (int64_t seed = 0; seed < k; ++seed) {
        if (out.components[seed] >= 0) continue;
        bfs(w, k, seed, w.dist, w.parent);
        int64_t member_count = 0;
        for (int64_t v = 0; v < k; ++v)
            if (w.dist[v] >= 0) {
                w.members[member_count++] = v;
                out.components[v] = component_count;
            }
        ++component_count;
        if (member_count == 1) {
            w.lineage_nodes[node_count++] = seed;
            w.lineage_start[++lineage_count] = node_count;
            continue;
        }
        int64_t leaf_count = 0;
        for (int64_t i = 0; i < member_count; ++i) {
            const int64_t v = w.members[i];
            if (w.adj_start[v + 1] - w.adj_start[v] == 1) w.leaves[leaf_count++] = v;
        }
        int64_t root = -1;
        for (int64_t i = 0; i < start_count && root < 0; ++i)
            if (w.dist[starts[i]] >= 0) root = starts[i];
        if (root < 0) {
            double best = -1.0;
            for (int64_t i = 0; i < leaf_count; ++i) {
                const int64_t leaf = w.leaves[i];
                bfs(w, k, leaf, w.leaf_dist, w.leaf_parent);
                int64_t vertices = 0;
                for (int64_t q = 0; q < leaf_count; ++q)
                    if (w.leaves[q] != leaf) vertices += w.leaf_dist[w.leaves[q]] + 1;
                const double average = d_div(static_cast<double>(vertices),
                                             static_cast<double>(leaf_count - 1));
                if (average > best) {
                    best = average;
                    root = leaf;
                }
            }
        }
        bfs(w, k, root, w.dist, w.parent);
        for (int64_t i = 0; i < leaf_count; ++i) {
            const int64_t leaf = w.leaves[i];
            if (leaf == root) continue;
            const int64_t begin = node_count;
            for (int64_t v = leaf; v >= 0; v = w.parent[v]) w.lineage_nodes[node_count++] = v;
            for (int64_t a = begin, b = node_count - 1; a < b; ++a, --b) {
                const int64_t t = w.lineage_nodes[a];
                w.lineage_nodes[a] = w.lineage_nodes[b];
                w.lineage_nodes[b] = t;
            }
            w.lineage_start[++lineage_count] = node_count;
        }
    }
    // Stable order by decreasing length.
    for (int64_t i = 0; i < lineage_count; ++i) {
        const int64_t len = w.lineage_start[i + 1] - w.lineage_start[i];
        int64_t pos = i;
        while (pos > 0) {
            const int64_t prev = w.lineage_order[pos - 1];
            if (!(w.lineage_start[prev + 1] - w.lineage_start[prev] < len)) break;
            w.lineage_order[pos] = prev;
            --pos;
        }
        w.lineage_order[pos] = i;
    }
    int64_t longest = 0;
    for (int64_t i = 0; i < lineage_count; ++i) {
        const int64_t src = w.lineage_order[i];
        const int64_t begin = w.lineage_start[src];
        const int64_t len = w.lineage_start[src + 1] - begin;
        out.lengths[i] = len;
        if (len > longest) longest = len;
        for (int64_t q = 0; q < k; ++q)
            out.paths[i * k + q] = q < len ? w.lineage_nodes[begin + q] : -1;
    }
    c.lineage_count = lineage_count;
    c.max_length = longest;
}

// -------------------------------------------------------------- the phases
// Arguments of one graph run (host values; the device copy is passed by value).
struct GraphArguments {
    int64_t k;
    const int64_t* starts;        // start clusters (zero-based), start_count values
    int64_t start_count;
    const int64_t* ends;          // end clusters, end_count values
    int64_t end_count;
    int64_t omega_mode;           // 0 false, 1 numeric omega, 2 median rule
    double omega;
    double omega_scale;
    // Device runs: flag in host memory read during the pairing of the end clusters (see
    // GraphWork::stop_flag); null when the run cannot be stopped.
    const volatile int32_t* stop_flag = nullptr;
};

// End clusters of the pairing workspace of a graph run (graph_layout, bind_graph_work): the
// number of end clusters when two end clusters may keep each other (with the outgroup option
// or with two clusters), else 0.
SG_HD int64_t graph_end_pair_capacity(const GraphArguments& a) {
    if (a.end_count <= 0 || !(a.omega_mode != 0 || a.k == 2)) return 0;
    return a.end_count < a.k ? a.end_count : a.k;
}

// Phase 1 (one thread): the endpoint constraint of the geometry floor (topology output),
// then the lineage step up to the tree and the constants of the gains.
SG_HD void graph_phase_tree(const GraphArguments& a, const double* raw, const double* floored_geometry,
                            GraphWork& w, GraphControl& c, GraphScalars& s, GraphOutput& out) {
    const int64_t k = a.k;
    c = GraphControl{0, 0, 0, 0, 0, 0, 0, k, 0};
    s = GraphScalars{0.0, 0.0};
    const bool outgroup = a.omega_mode != 0;
    // Endpoint constraint of the geometry floor (the topology distances).
    if (a.end_count > 0) {
        if (!endpoint_constraint(floored_geometry, k, a.ends, a.end_count, outgroup || k == 2,
                                 out.topology, w, c, kGraphStageEndpoints))
            return;
    } else {
        for (int64_t i = 0; i < k * k; ++i) out.topology[i] = floored_geometry[i];
    }
    // Argument checks of the lineage step.
    if (a.omega_mode < 0 || a.omega_mode > 2) {
        graph_fail(c, kGraphStageLineages, kStatusInvalid, kGraphMessageOmegaMode);
        return;
    }
    if (a.omega_mode == 1) {
        if (sg_isnan(a.omega)) {
            graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageOmegaNaN);
            return;
        }
        if (a.omega < 0.0) {
            graph_fail(c, kGraphStageLineages, kStatusReference, kGraphMessageOmegaNegative);
            return;
        }
        if (!sg_isfinite(a.omega)) {
            graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageOmegaInfinite);
            return;
        }
    }
    if (a.omega_mode == 2 && !sg_isfinite(a.omega_scale)) {
        graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageOmegaScale);
        return;
    }
    if (k < 1 || k >= static_cast<int64_t>(UINT32_MAX)) {
        graph_fail(c, kGraphStageLineages, kStatusInvalid, kGraphMessageInvalidArguments);
        return;
    }
    for (int64_t i = 0; i < a.start_count; ++i)
        if (a.starts[i] < 0 || a.starts[i] >= k) {
            graph_fail(c, kGraphStageLineages, kStatusInvalid, kGraphMessageStartRange);
            return;
        }
    for (int64_t i = 0; i < a.end_count; ++i)
        if (a.ends[i] < 0 || a.ends[i] >= k) {
            graph_fail(c, kGraphStageLineages, kStatusInvalid, kGraphMessageEndRange);
            return;
        }
    // Floor and constraint of the lineage step.
    if (!lineage_floor(raw, k, w.floored, c)) return;
    if (a.end_count > 0) {
        if (!endpoint_constraint(w.floored, k, a.ends, a.end_count, outgroup || k == 2, w.graph, w,
                                 c, kGraphStageLineages))
            return;
    } else {
        for (int64_t i = 0; i < k * k; ++i) w.graph[i] = w.floored[i];
    }
    CatalogView view{w.graph, k, -1, -1};
    if (outgroup) {
        double omega = a.omega;
        if (a.omega_mode == 2) {
            const int64_t m = build_tree(view, w, c);
            if (m < 0) return;
            // A tree without an edge has no median weight. build_tree does not return one
            // here: it fails when no pair of clusters has a non-zero distance, and the
            // diagonal of the matrix is zero, so a counted pair gives an edge.
            if (m == 0) {
                graph_fail(c, kGraphStageLineages, kStatusReference, kGraphMessageNoEdges);
                return;
            }
            for (int64_t i = 0; i < m; ++i) {
                const double x = w.tree_weight[i];
                int64_t pos = i;
                while (pos > 0 && w.sort_scratch[pos - 1] > x) {
                    w.sort_scratch[pos] = w.sort_scratch[pos - 1];
                    --pos;
                }
                w.sort_scratch[pos] = x;
            }
            const double median =
                (m % 2 == 1) ? w.sort_scratch[m / 2]
                             : tnx_traj::mst::detail::mean_of_two(w.sort_scratch[m / 2 - 1],
                                                                  w.sort_scratch[m / 2]);
            omega = d_mul(median, a.omega_scale);
        }
        if (!sg_isfinite(omega) || omega < 0.0) {
            graph_fail(c, kGraphStageLineages, kStatusUnsupported, kGraphMessageOmegaRange);
            return;
        }
        const int64_t ka = k + 1;
        for (int64_t r = 0; r < k; ++r) {
            for (int64_t col = 0; col < k; ++col) w.augmented[r * ka + col] = w.graph[r * k + col];
            w.augmented[r * ka + k] = omega;
            w.augmented[k * ka + r] = omega;
        }
        w.augmented[k * ka + k] = 0.0;
        view = CatalogView{w.augmented, ka, -1, -1};
    }
    const int64_t m = build_tree(view, w, c);
    if (m < 0) return;
    c.view_k = view.k;
    c.tree_edges = m;
    for (int64_t i = 0; i < m; ++i) {
        w.replacement[i] = 0.0;
        w.replacement_status[i] = 0;
    }
    gains_prepare(view, m, w, c, s);
}

// Matrix of the tree step (graph, or the augmented matrix with the outgroup).
SG_HD const double* graph_view_matrix(const GraphWork& w, const GraphControl& c, int64_t k) {
    return c.view_k == k ? w.graph : w.augmented;
}

// Phase 2 (one call per tree edge e, any order): the replacement-forest sum of edge e.
SG_HD void graph_phase_gain(int64_t e, int64_t k, const GraphWork& w, const GraphControl& c,
                            const PrimWork& prim) {
    if (graph_failed(c) || e >= c.tree_edges) return;
    replacement_sum(graph_view_matrix(w, c, k), c.view_k, w.tree_first[e], w.tree_second[e],
                    w.degree, prim, &w.replacement[e], &w.replacement_status[e]);
}

// Phase 3 (one thread): gains, removal of the outgroup vertex, components, roots,
// lineages and the comparison of the two floors.
SG_HD void graph_phase_lineages(const GraphArguments& a, const double* floored_geometry, GraphWork& w,
                                GraphControl& c, const GraphScalars& s, GraphOutput& out) {
    if (graph_failed(c)) return;
    const int64_t k = a.k;
    const int64_t m = c.tree_edges;
    // Gains of the tree step (edge-id order), written in place over the replacement sums.
    if (m > 0 && !gains_finish(m, w, c, s, w.replacement)) return;
    // Edges and gains kept: those without the outgroup vertex (ids and order unchanged).
    int64_t kept = 0;
    for (int64_t i = 0; i < m; ++i) {
        if (w.tree_second[i] == k) continue;
        w.tree_first[kept] = w.tree_first[i];
        w.tree_second[kept] = w.tree_second[i];
        w.tree_id[kept] = w.tree_id[i];
        w.tree_weight[kept] = w.tree_weight[i];
        w.replacement[kept] = w.replacement[i];
        ++kept;
    }
    build_adjacency(w, k, kept);
    form_lineages(w, k, a.starts, a.start_count, c, out);
    // The floor of the geometry step must equal the floor of the lineage step (bits).
    for (int64_t i = 0; i < k * k; ++i) {
        const uint64_t x = tnx_traj::mst::detail::ext80_bits_of(floored_geometry[i]);
        const uint64_t y = tnx_traj::mst::detail::ext80_bits_of(w.floored[i]);
        if (x != y) {
            graph_fail(c, kGraphStageFloor, kStatusInvalid, kGraphMessageNone);
            return;
        }
    }
    for (int64_t i = 0; i < kept; ++i) {
        if (!(w.tree_first[i] >= 0 && w.tree_second[i] < k)) {
            graph_fail(c, kGraphStageEdge, kStatusInvalid, kGraphMessageNone);
            return;
        }
        out.edges[2 * i] = w.tree_first[i];
        out.edges[2 * i + 1] = w.tree_second[i];
        out.gains[i] = w.replacement[i];
    }
    c.edge_count = kept;
}

}  // namespace tnx_pt::slingshot_geometry
