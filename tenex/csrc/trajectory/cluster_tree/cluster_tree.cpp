// Cluster minimum spanning tree with the tie rule of the reference, edge gains, endpoint
// constraint and lineages (host only), matching Slingshot 2.20.0 (getLineages).
// References: R. C. Prim, Bell System Technical Journal 36 (1957); Cormen et al.,
// Introduction to Algorithms, chapter 6 (binary heaps); K. Street et al., BMC Genomics 19
// (2018) 477 (cluster-based minimum spanning tree and lineages).
// Compile with -ffp-contract=off and without fast-math.

#include "cluster_tree.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "cluster_tree_ext80.h"
#include "../../slingshot_geometry/cluster_graph.h"

namespace tnx_traj::mst {
namespace {

// Error and warning texts of this module.
constexpr const char* kMessageNaN =
    "cluster weight matrix contains NaN. Give a finite weight for every cluster pair "
    "(0 means no edge)";
constexpr const char* kMessagePointsNotFinite =
    "points must be finite";
constexpr const char* kMessageNoEdges =
    "cluster weight matrix has no non-zero entry, so the cluster graph has no edge "
    "to build a tree from";
constexpr const char* kMessageNoSolvableTree =
    "no cluster tree has every requested end cluster as a leaf. Request fewer end "
    "clusters";
constexpr const char* kMessageOmegaNegative =
    "outgroup distance omega is negative. Pass a value >= 0";   // outgroup
// Warning for an asymmetric matrix with catalog "upper" (the pair weight rule is
// described at MatrixView::cataloged).
constexpr const char* kWarningAsymmetric =
    "cluster weight matrix is not symmetric, so each cluster pair uses the larger of its "
    "two entries";

void add_warning_once(Diagnostics* diagnostics, const char* text) {
    if (diagnostics == nullptr) return;
    for (const std::string& w : diagnostics->warnings)
        if (w == text) return;
    diagnostics->warnings.emplace_back(text);
}

void set_message(Diagnostics* diagnostics, const char* text) {
    if (diagnostics != nullptr) diagnostics->message = text;
}

Status fail(Diagnostics* diagnostics, Status status, const char* text) {
    set_message(diagnostics, text);
    return status;
}

// ---------------------------------------------------------------------------------------
// Weight access. An accessor returns the cataloged weight of the unordered pair {u, v},
// u != v, or 0 when the pair is not an edge.

struct MatrixView {
    const double* w;
    int64_t k;
    Catalog catalog;
    Layout layout;
    // Entry W[r, c] (zero-based) in the given storage order.
    double at(int64_t r, int64_t c) const {
        return layout == Layout::row_major ? w[r * k + c] : w[c * k + r];
    }
    // The value cataloged at scan position (r, c): upper (c >= r) uses
    // max(W[r, c], W[c, r]) (the reference rule for asymmetric input; the identity for a
    // symmetric matrix), lower (c <= r) uses W[r, c].
    double cataloged(int64_t r, int64_t c) const {
        if (catalog == Catalog::lower || r == c) return at(r, c);
        const double x = at(r, c), y = at(c, r);
        return x < y ? y : x;
    }
    // The cataloged weight of the pair {u, v}.
    double pair(int64_t u, int64_t v) const {
        const int64_t lo = u < v ? u : v;
        const int64_t hi = u < v ? v : u;
        return catalog == Catalog::upper ? cataloged(lo, hi) : cataloged(hi, lo);
    }
};

// The pair weights of a symmetric matrix cataloged as upper: max(W[u, v], W[v, u]) is then
// W[u, v] (equal entries; for a zero pair both are zero), read along the contiguous storage
// direction of vertex u.
struct SymmetricView {
    const double* w;
    int64_t k;
    double pair(int64_t u, int64_t v) const { return w[u * k + v]; }
};

// The squared Euclidean distance of two points of K x D row-major coordinates: the squared
// coordinate differences added in coordinate order from +0. (a - b) and (b - a) differ only in
// sign, so pair(u, v) and pair(v, u) are equal bit for bit.
struct PointsView {
    const double* points;
    int64_t d;
    double pair(int64_t u, int64_t v) const {
        const double* a = points + u * d;
        const double* b = points + v * d;
        double sum = 0.0;
        for (int64_t t = 0; t < d; ++t) {
            const double difference = a[t] - b[t];
            sum = sum + difference * difference;
        }
        return sum;
    }
};

// Pair exclusion (for the replacement trees of the gains): the pair {ex_a, ex_b} reads as 0.
struct ExcludingView {
    const MatrixView* base;
    int64_t ex_a, ex_b;
    double pair(int64_t u, int64_t v) const {
        if ((u == ex_a && v == ex_b) || (u == ex_b && v == ex_a)) return 0.0;
        return base->pair(u, v);
    }
};

// ---------------------------------------------------------------------------------------
// Binary min-heap on the edge weight, so the lightest pending edge is at the root. The
// handling of equal weights in push and pop fixes which of several equal-weight edges is
// accepted first; tests/test_slingshot_mst_compat.py checks the resulting tree and
// acceptance order against Slingshot 2.20.0 results. Zero weights never enter (grow_forest
// skips them) and NaN weights neither (the views read validated matrices or finite points).

struct HeapEntry {
    double weight;
    uint32_t source;   // vertex that pushed the entry
    uint32_t target;   // opposite vertex
};

class PrimHeap {
public:
    bool empty() const { return items_.empty(); }
    void clear() { items_.clear(); }

    // Append at the end and swap upward as long as the parent weight is not smaller (an
    // entry with a weight equal to its parent's rises above it).
    void push(const HeapEntry& entry) {
        items_.push_back(entry);
        size_t i = items_.size() - 1;
        while (i > 0) {
            const size_t parent = (i - 1) / 2;
            if (items_[parent].weight < items_[i].weight) break;
            std::swap(items_[i], items_[parent]);
            i = parent;
        }
    }

    // Remove the root and put the last entry in its place. Then swap downward: the
    // candidate child is the left one unless a right child exists with a strictly smaller
    // weight; the swap is made only when that child's weight is strictly smaller.
    HeapEntry pop() {
        const HeapEntry top = items_.front();
        const HeapEntry last = items_.back();
        items_.pop_back();
        const size_t n = items_.size();
        if (n > 0) {
            items_[0] = last;
            size_t i = 0;
            for (;;) {
                const size_t left = 2 * i + 1;
                if (left >= n) break;
                const size_t right = left + 1;
                const size_t child =
                    (right >= n || items_[left].weight <= items_[right].weight) ? left : right;
                if (!(items_[child].weight < items_[i].weight)) break;
                std::swap(items_[i], items_[child]);
                i = child;
            }
        }
        return top;
    }

private:
    std::vector<HeapEntry> items_;
};

struct AcceptedEdge {
    int64_t source, target;
    double weight;
};

// Prim's algorithm over the implicit catalog of `view`. A vertex that joins the tree
// pushes its pairs with the vertices outside the tree in increasing vertex index.
template <class View>
void grow_forest(const View& view, int64_t k, std::vector<AcceptedEdge>* accepted) {
    accepted->clear();
    std::vector<unsigned char> in_tree(static_cast<size_t>(k), 0);
    PrimHeap heap;
    int64_t joined = 0;
    auto join = [&](int64_t v) {
        in_tree[static_cast<size_t>(v)] = 1;
        ++joined;
        for (int64_t u = 0; u < k; ++u) {
            if (u == v || in_tree[static_cast<size_t>(u)]) continue;
            const double x = view.pair(v, u);
            if (x == 0.0) continue;                              // +0 and -0: no edge
            heap.push(HeapEntry{x, static_cast<uint32_t>(v), static_cast<uint32_t>(u)});
        }
    };
    for (int64_t root = 0; root < k; ++root) {
        if (in_tree[static_cast<size_t>(root)]) continue;
        join(root);
        while (!heap.empty()) {
            if (joined == k) {                                   // every later pop would be discarded
                heap.clear();
                break;
            }
            const HeapEntry entry = heap.pop();
            if (in_tree[entry.target]) continue;                 // also covers already accepted edges
            accepted->push_back(AcceptedEdge{entry.source, entry.target, entry.weight});
            join(entry.target);
        }
    }
}

// The same forest by Prim's algorithm on the dense pair weights: every vertex outside the
// tree keeps its lightest edge to the tree, and each step accepts the lightest of these,
// O(k^2) operations instead of O(k^2 log k) heap operations. When all the compared weights
// are distinct, every step of grow_forest accepts the unique lightest edge between the tree
// and the other vertices, which is the edge chosen here, so the accepted sequence is the
// same. Equal weights would make the result depend on the heap's order of equal keys: the
// function then returns false and the caller runs grow_forest.
template <class View>
bool grow_forest_dense(const View& view, int64_t k, std::vector<AcceptedEdge>* accepted) {
    accepted->clear();
    std::vector<unsigned char> in_tree(static_cast<size_t>(k), 0), has(static_cast<size_t>(k), 0);
    std::vector<double> lightest(static_cast<size_t>(k), 0.0);
    std::vector<int64_t> source(static_cast<size_t>(k), -1);
    auto join = [&](int64_t v) {
        in_tree[static_cast<size_t>(v)] = 1;
        for (int64_t u = 0; u < k; ++u) {
            if (u == v || in_tree[static_cast<size_t>(u)]) continue;
            const double x = view.pair(v, u);
            if (x == 0.0) continue;                              // +0 and -0: no edge
            if (!has[static_cast<size_t>(u)] || x < lightest[static_cast<size_t>(u)]) {
                has[static_cast<size_t>(u)] = 1;
                lightest[static_cast<size_t>(u)] = x;
                source[static_cast<size_t>(u)] = v;
            } else if (x == lightest[static_cast<size_t>(u)]) {
                return false;                                    // two edges of equal weight
            }
        }
        return true;
    };
    for (int64_t root = 0; root < k; ++root) {
        if (in_tree[static_cast<size_t>(root)]) continue;
        if (!join(root)) return false;
        for (;;) {
            int64_t next = -1;
            bool tied = false;
            for (int64_t u = 0; u < k; ++u) {
                if (in_tree[static_cast<size_t>(u)] || !has[static_cast<size_t>(u)]) continue;
                if (next < 0 || lightest[static_cast<size_t>(u)] < lightest[static_cast<size_t>(next)]) {
                    next = u;
                    tied = false;
                } else if (lightest[static_cast<size_t>(u)] == lightest[static_cast<size_t>(next)]) {
                    tied = true;
                }
            }
            if (next < 0) break;                                 // the component is complete
            if (tied) return false;
            accepted->push_back(AcceptedEdge{source[static_cast<size_t>(next)], next,
                                             lightest[static_cast<size_t>(next)]});
            if (!join(next)) return false;
        }
    }
    return true;
}

// grow_forest_dense for PointsView, with the same accepted sequence: the vertices outside the
// tree are kept in contiguous slots (removal moves the last slot into the freed one), so the
// update and the selection run as branch-free loops over arrays. A slot keeps its vertex index
// in `id`; the selection takes the smallest index among the minima, as the scan in increasing
// vertex order does, and an equal weight in an update or a repeated minimum returns false.
bool points_forest_dense(const double* points, int64_t k, int64_t d,
                         std::vector<AcceptedEdge>* accepted) {
    accepted->clear();
    const size_t n = static_cast<size_t>(k);
    std::vector<double> coord(n * static_cast<size_t>(d));   // coord[t * k + slot]
    std::vector<int64_t> id(n), source(n, -1);
    std::vector<double> lightest(n, 0.0);
    std::vector<unsigned char> has(n, 0);
    for (int64_t m = 0; m < k; ++m) {
        id[static_cast<size_t>(m)] = m;
        for (int64_t t = 0; t < d; ++t)
            coord[static_cast<size_t>(t * k + m)] = points[m * d + t];
    }
    int64_t count = k;
    std::vector<double> vertex(static_cast<size_t>(d));
    auto join = [&](int64_t slot) {
        const int64_t v = id[static_cast<size_t>(slot)];
        for (int64_t t = 0; t < d; ++t) vertex[static_cast<size_t>(t)] = coord[static_cast<size_t>(t * k + slot)];
        --count;
        if (slot != count) {
            const size_t a = static_cast<size_t>(slot), b = static_cast<size_t>(count);
            id[a] = id[b];
            source[a] = source[b];
            lightest[a] = lightest[b];
            has[a] = has[b];
            for (int64_t t = 0; t < d; ++t)
                coord[static_cast<size_t>(t * k) + a] = coord[static_cast<size_t>(t * k) + b];
        }
        bool tie = false;
        auto update = [&](int64_t s, double x) {
            const size_t u = static_cast<size_t>(s);
            const bool edge = x != 0.0;                          // +0 and -0: no edge
            const bool better = edge && (!has[u] || x < lightest[u]);
            tie = tie || (edge && has[u] && x == lightest[u]);
            lightest[u] = better ? x : lightest[u];
            source[u] = better ? v : source[u];
            has[u] = static_cast<unsigned char>(has[u] | static_cast<unsigned char>(better));
        };
        if (d == 2) {                                            // the same sums, with fixed bounds
            const double v0 = vertex[0], v1 = vertex[1];
            const double* c0 = coord.data();
            const double* c1 = coord.data() + k;
            for (int64_t s = 0; s < count; ++s) {
                const double e0 = v0 - c0[s], e1 = v1 - c1[s];
                update(s, (0.0 + e0 * e0) + e1 * e1);
            }
        } else {
            for (int64_t s = 0; s < count; ++s) {
                double x = 0.0;
                for (int64_t t = 0; t < d; ++t) {
                    const double difference =
                        vertex[static_cast<size_t>(t)] - coord[static_cast<size_t>(t * k + s)];
                    x = x + difference * difference;
                }
                update(s, x);
            }
        }
        return !tie;
    };
    while (count > 0) {
        int64_t root_slot = 0;                                   // the smallest vertex outside the tree
        for (int64_t s = 1; s < count; ++s)
            if (id[static_cast<size_t>(s)] < id[static_cast<size_t>(root_slot)]) root_slot = s;
        if (!join(root_slot)) return false;
        for (;;) {
            double best = std::numeric_limits<double>::infinity();
            bool any = false;
            for (int64_t s = 0; s < count; ++s) {
                const size_t u = static_cast<size_t>(s);
                any = any || has[u];
                best = has[u] && lightest[u] < best ? lightest[u] : best;
            }
            if (!any) break;                                     // the component is complete
            int64_t next = -1, equal = 0;
            for (int64_t s = 0; s < count; ++s) {
                const size_t u = static_cast<size_t>(s);
                if (!has[u] || !(lightest[u] == best)) continue;
                ++equal;
                if (next < 0 || id[u] < id[static_cast<size_t>(next)]) next = s;
            }
            if (equal > 1) return false;
            const size_t chosen = static_cast<size_t>(next);
            accepted->push_back(AcceptedEdge{source[chosen], id[chosen], lightest[chosen]});
            if (!join(next)) return false;
        }
    }
    return true;
}

// The minimum spanning forest of the points under the strict order of the edges by
// (weight, smaller vertex index, larger vertex index), by Prim's algorithm on the dense
// weights: every vertex outside the tree keeps its smallest edge to the tree in that order,
// and each step adds the vertex whose edge is smallest. The order makes the forest unique, so
// any algorithm that follows it (Kruskal, Boruvka) gives the same edges.
struct EdgeKey {
    double weight;
    int64_t low, high;
    bool operator<(const EdgeKey& o) const {
        if (weight != o.weight) return weight < o.weight;
        if (low != o.low) return low < o.low;
        return high < o.high;
    }
};

void points_forest_ordered(const double* points, int64_t k, int64_t d,
                           std::vector<AcceptedEdge>* accepted) {
    accepted->clear();
    const size_t n = static_cast<size_t>(k);
    std::vector<double> coord(n * static_cast<size_t>(d));   // coord[t * k + slot]
    std::vector<int64_t> id(n), source(n, -1);
    std::vector<double> lightest(n, 0.0);
    std::vector<unsigned char> has(n, 0);
    for (int64_t m = 0; m < k; ++m) {
        id[static_cast<size_t>(m)] = m;
        for (int64_t t = 0; t < d; ++t)
            coord[static_cast<size_t>(t * k + m)] = points[m * d + t];
    }
    int64_t count = k;
    std::vector<double> vertex(static_cast<size_t>(d));
    auto key_of = [&](size_t u) {
        const int64_t a = source[u], b = id[u];
        return EdgeKey{lightest[u], a < b ? a : b, a < b ? b : a};
    };
    auto join = [&](int64_t slot) {
        const int64_t v = id[static_cast<size_t>(slot)];
        for (int64_t t = 0; t < d; ++t) vertex[static_cast<size_t>(t)] = coord[static_cast<size_t>(t * k + slot)];
        --count;
        if (slot != count) {
            const size_t a = static_cast<size_t>(slot), b = static_cast<size_t>(count);
            id[a] = id[b];
            source[a] = source[b];
            lightest[a] = lightest[b];
            has[a] = has[b];
            for (int64_t t = 0; t < d; ++t)
                coord[static_cast<size_t>(t * k) + a] = coord[static_cast<size_t>(t * k) + b];
        }
        for (int64_t s = 0; s < count; ++s) {
            double x = 0.0;
            for (int64_t t = 0; t < d; ++t) {
                const double difference =
                    vertex[static_cast<size_t>(t)] - coord[static_cast<size_t>(t * k + s)];
                x = x + difference * difference;
            }
            if (x == 0.0) continue;                              // +0 and -0: no edge
            const size_t u = static_cast<size_t>(s);
            const int64_t w = id[u];
            const EdgeKey candidate{x, v < w ? v : w, v < w ? w : v};
            if (!has[u] || candidate < key_of(u)) {
                lightest[u] = x;
                source[u] = v;
                has[u] = 1;
            }
        }
    };
    while (count > 0) {
        int64_t root_slot = 0;                                   // the smallest vertex outside the tree
        for (int64_t s = 1; s < count; ++s)
            if (id[static_cast<size_t>(s)] < id[static_cast<size_t>(root_slot)]) root_slot = s;
        join(root_slot);
        for (;;) {
            int64_t next = -1;
            for (int64_t s = 0; s < count; ++s) {
                const size_t u = static_cast<size_t>(s);
                if (has[u] && (next < 0 || key_of(u) < key_of(static_cast<size_t>(next)))) next = s;
            }
            if (next < 0) break;                                 // the component is complete
            const size_t chosen = static_cast<size_t>(next);
            accepted->push_back(AcceptedEdge{source[chosen], id[chosen], lightest[chosen]});
            join(next);
        }
    }
}

// Catalog edge id of the pair (a, b), a < b, given the per-row prefix counts.
int64_t edge_id_of(const MatrixView& view, const std::vector<int64_t>& row_start,
                   int64_t a, int64_t b) {
    int64_t id;
    if (view.catalog == Catalog::upper) {
        id = row_start[static_cast<size_t>(a)];                  // row a scans columns a..K-1
        for (int64_t c = a; c < b; ++c) id += view.cataloged(a, c) != 0.0 ? 1 : 0;
    } else {
        id = row_start[static_cast<size_t>(b)];                  // row b scans columns 0..b
        for (int64_t c = 0; c < a; ++c) id += view.cataloged(b, c) != 0.0 ? 1 : 0;
    }
    return id;
}

// Validates w and counts the catalog per row. Returns ok or the failure status;
// *asymmetric reports an "upper" matrix with W[r, c] != W[c, r] for some pair.
Status scan_catalog(const MatrixView& view, std::vector<int64_t>* row_start,
                      int64_t* catalog_size, bool* asymmetric, Diagnostics* diagnostics) {
    const int64_t k = view.k;
    row_start->assign(static_cast<size_t>(k) + 1, 0);
    *asymmetric = false;
    if (view.catalog == Catalog::upper) {
        for (int64_t i = 0; i < k * k; ++i)
            if (std::isnan(view.w[i])) return fail(diagnostics, Status::invalid_argument, kMessageNaN);
        for (int64_t r = 0; r < k && !*asymmetric; ++r)
            for (int64_t c = r + 1; c < k; ++c)
                if (!(view.at(r, c) == view.at(c, r))) {      // -0 == +0 counts as symmetric
                    *asymmetric = true;
                    break;
                }
    }
    int64_t total = 0;
    for (int64_t r = 0; r < k; ++r) {
        (*row_start)[static_cast<size_t>(r)] = total;
        const int64_t c0 = view.catalog == Catalog::upper ? r : 0;
        const int64_t c1 = view.catalog == Catalog::upper ? k : r + 1;
        for (int64_t c = c0; c < c1; ++c) {
            const double x = view.cataloged(r, c);
            if (view.catalog == Catalog::lower && std::isnan(x))
                return fail(diagnostics, Status::invalid_argument, kMessageNaN);
            total += x != 0.0 ? 1 : 0;
        }
    }
    (*row_start)[static_cast<size_t>(k)] = total;
    *catalog_size = total;
    if (total == 0) return fail(diagnostics, Status::reference_error, kMessageNoEdges);
    return Status::ok;
}

Status build_tree(const MatrixView& view, Tree* out, Diagnostics* diagnostics) {
    const int64_t k = view.k;
    std::vector<int64_t> row_start;
    int64_t catalog_size = 0;
    bool asymmetric = false;
    const Status scanned = scan_catalog(view, &row_start, &catalog_size, &asymmetric, diagnostics);
    if (scanned != Status::ok) return scanned;
    if (asymmetric) add_warning_once(diagnostics, kWarningAsymmetric);

    std::vector<AcceptedEdge> accepted;
    // Symmetric upper matrices are read along rows (row-major) or columns (column-major).
    const bool dense = view.catalog == Catalog::upper && !asymmetric
                           ? grow_forest_dense(SymmetricView{view.w, k}, k, &accepted)
                           : grow_forest_dense(view, k, &accepted);
    if (!dense) grow_forest(view, k, &accepted);

    Tree tree;
    tree.catalog_size = catalog_size;
    tree.asymmetric_input = asymmetric;
    tree.adjacency.assign(static_cast<size_t>(k), {});
    tree.edges.reserve(accepted.size());
    tree.acceptance.reserve(accepted.size());
    for (const AcceptedEdge& e : accepted) {
        const int64_t a = std::min(e.source, e.target);
        const int64_t b = std::max(e.source, e.target);
        const int64_t id = edge_id_of(view, row_start, a, b);
        tree.edges.push_back(Edge{a, b, id, e.weight});
        tree.acceptance.push_back(id);
        tree.adjacency[static_cast<size_t>(a)].push_back(b);
        tree.adjacency[static_cast<size_t>(b)].push_back(a);
    }
    std::sort(tree.edges.begin(), tree.edges.end(),
              [](const Edge& x, const Edge& y) { return x.edge_id < y.edge_id; });
    for (auto& neighbors : tree.adjacency) std::sort(neighbors.begin(), neighbors.end());
    *out = std::move(tree);
    return Status::ok;
}

// ---------------------------------------------------------------------------------------
// Edge gains (see edge_gains in cluster_tree.h).

Status compute_gains(const MatrixView& view, const Tree& tree, double* out) {
    const int64_t k = view.k;
    const size_t m = tree.edges.size();
    if (m == 0) return Status::ok;
    std::vector<double> weights(m);
    for (size_t i = 0; i < m; ++i) {
        weights[i] = tree.edges[i].weight;
        if (!std::isfinite(weights[i])) return Status::unsupported;
    }
    const double total = detail::ext_sum(weights.data(), static_cast<int64_t>(m));
    double offset = weights[0];
    for (size_t i = 1; i < m; ++i) offset = std::min(offset, weights[i]);
    const double shifted_offset = offset / 1e8;

    std::vector<int64_t> degree(static_cast<size_t>(k), 0);
    for (int64_t r = 0; r < k; ++r)
        for (int64_t c = r + 1; c < k; ++c)
            if (view.pair(r, c) != 0.0) {
                ++degree[static_cast<size_t>(r)];
                ++degree[static_cast<size_t>(c)];
            }

    std::vector<AcceptedEdge> accepted;
    std::vector<std::pair<int64_t, int64_t>> order;
    std::vector<double> replacement_weights;
    for (size_t i = 0; i < m; ++i) {
        const Edge& e = tree.edges[i];
        double replacement;
        if (degree[static_cast<size_t>(e.first)] <= 1 || degree[static_cast<size_t>(e.second)] <= 1) {
            replacement = std::numeric_limits<double>::infinity();
        } else {
            const ExcludingView reduced{&view, e.first, e.second};
            grow_forest(reduced, k, &accepted);
            // Edge-id order of the upper catalog = lexicographic order of (min, max).
            order.clear();
            replacement_weights.clear();
            for (size_t j = 0; j < accepted.size(); ++j)
                order.emplace_back(std::min(accepted[j].source, accepted[j].target) * k +
                                       std::max(accepted[j].source, accepted[j].target),
                                   static_cast<int64_t>(j));
            std::sort(order.begin(), order.end());
            for (const auto& entry : order)
                replacement_weights.push_back(accepted[static_cast<size_t>(entry.second)].weight);
            for (double x : replacement_weights)
                if (!std::isfinite(x)) return Status::unsupported;
            replacement = detail::ext_sum(replacement_weights.data(),
                                          static_cast<int64_t>(replacement_weights.size()));
        }
        const double numerator = replacement - total;
        const double denominator = e.weight + shifted_offset;
        out[i] = numerator / denominator;
    }
    return Status::ok;
}

// ---------------------------------------------------------------------------------------
// Endpoint constraint: the rule and the code of the cluster graph stage
// (slingshot_geometry/cluster_graph.h, endpoint_constraint), on a host workspace.

Status constrain(const double* d, int64_t k, const int64_t* endpoints, int64_t endpoint_count,
                 bool allow_end_pairs, double* constrained, Diagnostics* diagnostics) {
    namespace sg = tnx_pt::slingshot_geometry;
    if (d == nullptr || constrained == nullptr || k < 1 || endpoint_count < 0 ||
        (endpoint_count > 0 && endpoints == nullptr))
        return fail(diagnostics, Status::invalid_argument, "invalid arguments");
    const int64_t end_pairs = allow_end_pairs ? std::min(endpoint_count, k) : 0;
    const sg::GraphLayout layout = sg::graph_layout(k, end_pairs);
    std::vector<unsigned char> storage(static_cast<size_t>(layout.bytes) + 64, 0);
    unsigned char* base = storage.data();
    while (reinterpret_cast<std::uintptr_t>(base) % 64 != 0) ++base;
    sg::GraphWork work = sg::bind_graph_work(base, k, end_pairs);
    sg::GraphControl control{};
    if (sg::endpoint_constraint(d, k, endpoints, endpoint_count, allow_end_pairs, constrained, work,
                                control, sg::kGraphStageEndpoints))
        return Status::ok;
    switch (control.message) {
        case sg::kGraphMessageFiniteNonNegative:
            return fail(diagnostics, Status::unsupported,
                        "distance entries must be finite and non-negative");
        case sg::kGraphMessageEndpointRange:
            return fail(diagnostics, Status::invalid_argument, "endpoint out of range");
        case sg::kGraphMessageNoSolvableTree:
            return fail(diagnostics, Status::reference_error, kMessageNoSolvableTree);
        default:
            return fail(diagnostics, Status::invalid_argument, "invalid arguments");
    }
}

// ---------------------------------------------------------------------------------------
// Components, roots and lineages.

// Breadth-first distances (edge counts) and parents from `source` inside its component.
void bfs(const Tree& tree, int64_t source, std::vector<int64_t>* dist, std::vector<int64_t>* parent) {
    const size_t k = tree.adjacency.size();
    dist->assign(k, -1);
    parent->assign(k, -1);
    std::vector<int64_t> queue{source};
    (*dist)[static_cast<size_t>(source)] = 0;
    for (size_t head = 0; head < queue.size(); ++head) {
        const int64_t v = queue[head];
        for (int64_t u : tree.adjacency[static_cast<size_t>(v)]) {
            if ((*dist)[static_cast<size_t>(u)] >= 0) continue;
            (*dist)[static_cast<size_t>(u)] = (*dist)[static_cast<size_t>(v)] + 1;
            (*parent)[static_cast<size_t>(u)] = v;
            queue.push_back(u);
        }
    }
}

std::vector<std::vector<int64_t>> lineages_of(const Tree& tree, int64_t k,
                                              const int64_t* starts, int64_t start_count) {
    std::vector<std::vector<int64_t>> lineages;
    std::vector<int64_t> component(static_cast<size_t>(k), -1);
    std::vector<int64_t> dist, parent;
    int64_t component_count = 0;
    for (int64_t seed = 0; seed < k; ++seed) {
        if (component[static_cast<size_t>(seed)] >= 0) continue;
        // Members in increasing vertex order (components ordered by smallest vertex).
        bfs(tree, seed, &dist, &parent);
        std::vector<int64_t> members;
        for (int64_t v = 0; v < k; ++v)
            if (dist[static_cast<size_t>(v)] >= 0) {
                members.push_back(v);
                component[static_cast<size_t>(v)] = component_count;
            }
        ++component_count;
        if (members.size() == 1) {
            lineages.push_back({seed});
            continue;
        }
        std::vector<int64_t> leaves;
        for (int64_t v : members)
            if (tree.adjacency[static_cast<size_t>(v)].size() == 1) leaves.push_back(v);
        int64_t root = -1;
        for (int64_t i = 0; i < start_count && root < 0; ++i)
            if (dist[static_cast<size_t>(starts[i])] >= 0) root = starts[i];
        if (root < 0) {
            // Leaf with the largest average number of vertices on the paths to the other
            // leaves (both ends counted); the first such leaf in vertex order wins.
            double best = -1.0;
            for (int64_t leaf : leaves) {
                std::vector<int64_t> leaf_dist, leaf_parent;
                bfs(tree, leaf, &leaf_dist, &leaf_parent);
                int64_t vertices = 0;
                for (int64_t other : leaves)
                    if (other != leaf) vertices += leaf_dist[static_cast<size_t>(other)] + 1;
                const double average =
                    static_cast<double>(vertices) / static_cast<double>(leaves.size() - 1);
                if (average > best) {
                    best = average;
                    root = leaf;
                }
            }
        }
        bfs(tree, root, &dist, &parent);
        for (int64_t leaf : leaves) {
            if (leaf == root) continue;
            std::vector<int64_t> path;
            for (int64_t v = leaf; v >= 0; v = parent[static_cast<size_t>(v)]) path.push_back(v);
            std::reverse(path.begin(), path.end());
            lineages.push_back(std::move(path));
        }
    }
    std::stable_sort(lineages.begin(), lineages.end(),
                     [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
                         return a.size() > b.size();
                     });
    return lineages;
}

Status floor_distances(const double* d, int64_t k, std::vector<double>* floored,
                       Diagnostics* diagnostics) {
    double smallest = std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < k * k; ++i) {
        if (!std::isfinite(d[i]) || d[i] < 0.0)
            return fail(diagnostics, Status::unsupported,
                        "distance entries must be finite and non-negative");
        if (d[i] > 0.0 && d[i] < smallest) smallest = d[i];
    }
    if (!(smallest < std::numeric_limits<double>::infinity()))
        return fail(diagnostics, Status::unsupported, "no positive distance");
    const double lower_bound = smallest / 1e6;
    floored->resize(static_cast<size_t>(k * k));
    for (int64_t i = 0; i < k * k; ++i) (*floored)[static_cast<size_t>(i)] = std::max(d[i], lower_bound);
    for (int64_t i = 0; i < k; ++i) (*floored)[static_cast<size_t>(i * k + i)] = 0.0;
    return Status::ok;
}

Status check_lineage_arguments(const double* d, int64_t k, const int64_t* starts, int64_t start_count,
                               const int64_t* ends, int64_t end_count, const LineageResult* out,
                               Diagnostics* diagnostics) {
    if (d == nullptr || out == nullptr || k < 1 || k >= static_cast<int64_t>(UINT32_MAX) ||
        start_count < 0 || end_count < 0 || (start_count > 0 && starts == nullptr) ||
        (end_count > 0 && ends == nullptr))
        return fail(diagnostics, Status::invalid_argument, "invalid arguments");
    for (int64_t i = 0; i < start_count; ++i)
        if (starts[i] < 0 || starts[i] >= k)
            return fail(diagnostics, Status::invalid_argument, "start cluster out of range");
    for (int64_t i = 0; i < end_count; ++i)
        if (ends[i] < 0 || ends[i] >= k)
            return fail(diagnostics, Status::invalid_argument, "end cluster out of range");
    return Status::ok;
}

// Outgroup parameters (nullptr = no outgroup).
struct OutgroupParams {
    bool omega_given;      // omega_mode 1 (numeric omega) versus 2 (median rule)
    double omega;
    double omega_scale;
};

// Median of the tree weights: the middle value of an odd count, the two-pass binary80 mean
// of the two middle values of an even count.
double median_of_tree_weights(const Tree& tree) {
    std::vector<double> v;
    v.reserve(tree.edges.size());
    for (const Edge& e : tree.edges) v.push_back(e.weight);
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return detail::mean_of_two(v[n / 2 - 1], v[n / 2]);
}

// Floor, endpoint constraint, (outgroup), tree, gains and lineages on a validated input.
Status lineage_stage(const double* d_before, int64_t k, const int64_t* starts, int64_t start_count,
                     const int64_t* ends, int64_t end_count, const OutgroupParams* outgroup,
                     LineageResult* out, Diagnostics* diagnostics) {
    LineageResult result;
    if (k == 1) {                                                // one lineage, no tree
        result.floored.assign(1, 0.0);
        result.tree.adjacency.assign(1, {});
        result.lineages.push_back({0});
        *out = std::move(result);
        return Status::ok;
    }
    Status status = floor_distances(d_before, k, &result.floored, diagnostics);
    if (status != Status::ok) return status;

    std::vector<double> graph(result.floored);
    if (end_count > 0) {
        const bool allow_end_pairs = outgroup != nullptr || k == 2;
        status = constrain(result.floored.data(), k, ends, end_count, allow_end_pairs, graph.data(),
                           diagnostics);
        if (status != Status::ok) return status;
    }

    if (outgroup == nullptr) {
        const MatrixView view{graph.data(), k, Catalog::upper, Layout::row_major};
        status = build_tree(view, &result.tree, diagnostics);
        if (status != Status::ok) return status;
        result.gains.assign(result.tree.edges.size(), 0.0);
        status = compute_gains(view, result.tree, result.gains.data());
        if (status != Status::ok) return fail(diagnostics, status, "non-finite tree weight");
    } else {
        // Outgroup: omega is the given distance or median(tree weights of the constrained
        // matrix) * scale (one binary64 product); an extra vertex k at distance omega from
        // every cluster. omega = 0 leaves the extra vertex without edges.
        double omega = outgroup->omega;
        if (!outgroup->omega_given) {
            Tree plain;
            const MatrixView view{graph.data(), k, Catalog::upper, Layout::row_major};
            status = build_tree(view, &plain, diagnostics);
            if (status != Status::ok) return status;
            omega = median_of_tree_weights(plain) * outgroup->omega_scale;
        }
        if (!std::isfinite(omega) || omega < 0.0)
            return fail(diagnostics, Status::unsupported, "omega outside the supported range");
        const int64_t ka = k + 1;
        std::vector<double> augmented(static_cast<size_t>(ka * ka), 0.0);
        for (int64_t r = 0; r < k; ++r) {
            for (int64_t c = 0; c < k; ++c)
                augmented[static_cast<size_t>(r * ka + c)] = graph[static_cast<size_t>(r * k + c)];
            augmented[static_cast<size_t>(r * ka + k)] = omega;
            augmented[static_cast<size_t>(k * ka + r)] = omega;
        }
        const MatrixView view{augmented.data(), ka, Catalog::upper, Layout::row_major};
        Tree full;
        status = build_tree(view, &full, diagnostics);
        if (status != Status::ok) return status;
        std::vector<double> full_gains(full.edges.size(), 0.0);
        status = compute_gains(view, full, full_gains.data());
        if (status != Status::ok) return fail(diagnostics, status, "non-finite tree weight");
        // Remove the extra vertex and its edges; the remaining edges keep their order and
        // their ids in the augmented catalog.
        Tree& tree = result.tree;
        tree.catalog_size = full.catalog_size;
        tree.asymmetric_input = full.asymmetric_input;
        tree.adjacency.assign(static_cast<size_t>(k), {});
        std::vector<int64_t> removed_ids;
        for (size_t i = 0; i < full.edges.size(); ++i) {
            const Edge& e = full.edges[i];
            if (e.second == k) {
                removed_ids.push_back(e.edge_id);
                continue;
            }
            tree.edges.push_back(e);
            result.gains.push_back(full_gains[i]);
            tree.adjacency[static_cast<size_t>(e.first)].push_back(e.second);
            tree.adjacency[static_cast<size_t>(e.second)].push_back(e.first);
        }
        for (int64_t id : full.acceptance)
            if (std::find(removed_ids.begin(), removed_ids.end(), id) == removed_ids.end())
                tree.acceptance.push_back(id);
        for (auto& neighbors : tree.adjacency) std::sort(neighbors.begin(), neighbors.end());
    }
    result.lineages = lineages_of(result.tree, k, starts, start_count);
    *out = std::move(result);
    return Status::ok;
}

bool same_tree(const Tree& a, const Tree& b) {
    if (a.edges.size() != b.edges.size()) return false;
    for (size_t i = 0; i < a.edges.size(); ++i) {
        const Edge& x = a.edges[i];
        const Edge& y = b.edges[i];
        if (x.first != y.first || x.second != y.second || x.edge_id != y.edge_id) return false;
        if (std::memcmp(&x.weight, &y.weight, sizeof(double)) != 0) return false;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Public interface.

Status minimum_spanning_tree(const double* w, int64_t K, Catalog catalog, Tree* out,
                             Layout layout, Diagnostics* diagnostics) {
    try {
        if (w == nullptr || out == nullptr || K < 1 || K > static_cast<int64_t>(UINT32_MAX))
            return fail(diagnostics, Status::invalid_argument, "invalid arguments");
        const MatrixView view{w, K, catalog, layout};
        return build_tree(view, out, diagnostics);
    } catch (const std::bad_alloc&) {
        return fail(diagnostics, Status::internal_error, "out of memory");
    } catch (...) {
        return fail(diagnostics, Status::internal_error, "internal error");
    }
}

Status minimum_spanning_tree(const double* w, int64_t K, Catalog catalog, Tree* out,
                             Diagnostics* diagnostics) {
    return minimum_spanning_tree(w, K, catalog, out, Layout::row_major, diagnostics);
}

namespace {

Status points_tree(const double* points, int64_t K, int64_t D, PointTree* out,
                   Diagnostics* diagnostics) {
    try {
        if (points == nullptr || out == nullptr || K < 1 || D < 1 ||
            K > static_cast<int64_t>(UINT32_MAX))
            return fail(diagnostics, Status::invalid_argument, "invalid arguments");
        for (int64_t i = 0; i < K * D; ++i)
            if (!std::isfinite(points[i]))
                return fail(diagnostics, Status::invalid_argument, kMessagePointsNotFinite);
        const PointsView view{points, D};
        bool any_edge = false;
        for (int64_t v = 1; v < K && !any_edge; ++v) any_edge = view.pair(0, v) != 0.0;
        for (int64_t u = 1; u < K && !any_edge; ++u)     // all points equal to point 0?
            for (int64_t v = u + 1; v < K && !any_edge; ++v) any_edge = view.pair(u, v) != 0.0;
        if (!any_edge) return fail(diagnostics, Status::reference_error, kMessageNoEdges);
        std::vector<AcceptedEdge> accepted;
        if (!points_forest_dense(points, K, D, &accepted)) grow_forest(view, K, &accepted);
        PointTree tree;
        tree.adjacency.assign(static_cast<size_t>(K), {});
        tree.edges.reserve(accepted.size());
        for (const AcceptedEdge& e : accepted) {
            const int64_t a = std::min(e.source, e.target);
            const int64_t b = std::max(e.source, e.target);
            tree.edges.push_back(Edge{a, b, -1, e.weight});
            tree.adjacency[static_cast<size_t>(a)].push_back(b);
            tree.adjacency[static_cast<size_t>(b)].push_back(a);
        }
        std::sort(tree.edges.begin(), tree.edges.end(), [](const Edge& x, const Edge& y) {
            return x.first != y.first ? x.first < y.first : x.second < y.second;
        });
        for (auto& neighbors : tree.adjacency) std::sort(neighbors.begin(), neighbors.end());
        *out = std::move(tree);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return fail(diagnostics, Status::internal_error, "out of memory");
    } catch (...) {
        return fail(diagnostics, Status::internal_error, "internal error");
    }
}

}  // namespace

Status points_spanning_tree(const double* points, int64_t K, int64_t D, PointTree* out,
                            Diagnostics* diagnostics) {
    return points_tree(points, K, D, out, diagnostics);
}

Status points_spanning_tree_ordered(const double* points, int64_t K, int64_t D, PointTree* out,
                                    Diagnostics* diagnostics) {
    try {
        if (points == nullptr || out == nullptr || K < 1 || D < 1 ||
            K > static_cast<int64_t>(UINT32_MAX))
            return fail(diagnostics, Status::invalid_argument, "invalid arguments");
        for (int64_t i = 0; i < K * D; ++i)
            if (!std::isfinite(points[i]))
                return fail(diagnostics, Status::invalid_argument, kMessagePointsNotFinite);
        std::vector<AcceptedEdge> accepted;
        points_forest_ordered(points, K, D, &accepted);
        if (accepted.empty()) return fail(diagnostics, Status::reference_error, kMessageNoEdges);
        PointTree tree;
        tree.adjacency.assign(static_cast<size_t>(K), {});
        tree.edges.reserve(accepted.size());
        for (const AcceptedEdge& e : accepted) {
            const int64_t a = std::min(e.source, e.target);
            const int64_t b = std::max(e.source, e.target);
            tree.edges.push_back(Edge{a, b, -1, e.weight});
            tree.adjacency[static_cast<size_t>(a)].push_back(b);
            tree.adjacency[static_cast<size_t>(b)].push_back(a);
        }
        std::sort(tree.edges.begin(), tree.edges.end(), [](const Edge& x, const Edge& y) {
            return x.first != y.first ? x.first < y.first : x.second < y.second;
        });
        for (auto& neighbors : tree.adjacency) std::sort(neighbors.begin(), neighbors.end());
        *out = std::move(tree);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return fail(diagnostics, Status::internal_error, "out of memory");
    } catch (...) {
        return fail(diagnostics, Status::internal_error, "internal error");
    }
}

void tree_weight_matrix(const Tree& tree, int64_t K, double* out) {
    if (out == nullptr || K < 1) return;
    std::fill(out, out + K * K, 0.0);
    for (const Edge& e : tree.edges) {
        if (e.first < 0 || e.second < 0 || e.first >= K || e.second >= K) continue;
        out[e.first * K + e.second] = e.weight;
        out[e.second * K + e.first] = e.weight;
    }
}

Status edge_gains(const double* w, int64_t K, const Tree& tree, double* out) {
    try {
        if (w == nullptr || K < 1 || (out == nullptr && !tree.edges.empty()))
            return Status::invalid_argument;
        for (int64_t i = 0; i < K; ++i)
            if (w[i * K + i] != 0.0 && !std::isnan(w[i * K + i])) return Status::unsupported;
        Tree check;
        const MatrixView view{w, K, Catalog::upper, Layout::row_major};
        const Status built = build_tree(view, &check, nullptr);
        if (built == Status::reference_error) return tree.edges.empty() ? Status::ok : Status::invalid_argument;
        if (built != Status::ok) return built;
        if (!same_tree(check, tree)) return Status::invalid_argument;
        return compute_gains(view, check, out);
    } catch (...) {
        return Status::internal_error;
    }
}

Status endpoint_constraint(const double* d, int64_t K, const int64_t* endpoints,
                           int64_t endpoint_count, bool allow_end_pairs,
                           double* constrained, Diagnostics* diagnostics) {
    try {
        return constrain(d, K, endpoints, endpoint_count, allow_end_pairs, constrained, diagnostics);
    } catch (const std::bad_alloc&) {
        return fail(diagnostics, Status::internal_error, "out of memory");
    } catch (...) {
        return fail(diagnostics, Status::internal_error, "internal error");
    }
}

Status slingshot_lineages(const double* distance_before_floor, int64_t K,
                          const int64_t* start_clusters, int64_t start_count,
                          const int64_t* end_clusters, int64_t end_count,
                          LineageResult* out, Diagnostics* diagnostics) {
    try {
        const Status status = check_lineage_arguments(distance_before_floor, K, start_clusters,
                                                      start_count, end_clusters, end_count, out,
                                                      diagnostics);
        if (status != Status::ok) return status;
        return lineage_stage(distance_before_floor, K, start_clusters, start_count, end_clusters,
                             end_count, nullptr, out, diagnostics);
    } catch (const std::bad_alloc&) {
        return fail(diagnostics, Status::internal_error, "out of memory");
    } catch (...) {
        return fail(diagnostics, Status::internal_error, "internal error");
    }
}

Status slingshot_lineages_outgroup(const double* distance_before_floor, int64_t K,
                                   const int64_t* start_clusters, int64_t start_count,
                                   const int64_t* end_clusters, int64_t end_count,
                                   int omega_mode, double omega, double omega_scale,
                                   LineageResult* out, Diagnostics* diagnostics) {
    try {
        if (omega_mode < 0 || omega_mode > 2)
            return fail(diagnostics, Status::invalid_argument, "omega_mode must be 0, 1 or 2");
        // Slingshot checks omega before anything else. Its type and length errors cannot
        // be expressed through this signature.
        if (omega_mode == 1) {
            if (std::isnan(omega))
                return fail(diagnostics, Status::unsupported, "NaN omega is outside the scope");
            if (omega < 0.0) return fail(diagnostics, Status::reference_error, kMessageOmegaNegative);
            if (std::isinf(omega))
                return fail(diagnostics, Status::unsupported, "infinite omega is outside the scope");
        }
        if (omega_mode == 2 && !std::isfinite(omega_scale))
            return fail(diagnostics, Status::unsupported, "omega_scale must be finite");
        Status status = check_lineage_arguments(distance_before_floor, K, start_clusters, start_count,
                                                end_clusters, end_count, out, diagnostics);
        if (status != Status::ok) return status;
        const OutgroupParams outgroup_params{omega_mode == 1, omega, omega_scale};
        return lineage_stage(distance_before_floor, K, start_clusters, start_count, end_clusters,
                             end_count, omega_mode == 0 ? nullptr : &outgroup_params, out, diagnostics);
    } catch (const std::bad_alloc&) {
        return fail(diagnostics, Status::internal_error, "out of memory");
    } catch (...) {
        return fail(diagnostics, Status::internal_error, "internal error");
    }
}

}  // namespace tnx_traj::mst
