// The Annoy index of the exact path for the CUDA path (annoy_build.h).
//
// A modified adaptation of AnnoyIndex::build, thread_build, _make_tree and two_means and of
// Kiss64Random of Annoy 1.17.3 (Copyright (c) 2013 Spotify AB, Licensed under the Apache License,
// Version 2.0; see tenex/csrc/third_party/annoy/LICENSE), for 32-bit ids, binary32 values, the
// Euclidean metric and two dimensions. Changes made to it: the recursion of _make_tree is a loop over
// an explicit stack of frames, the index lists of the children are the two parts of the range of the
// parent in one index buffer (stable partition), the items are read from a contiguous coordinate
// array, no vector of node pointers is made, the steps of two_means update both centers without a
// branch (each keeps its value when the other moves), the side of an item is kept without a branch,
// the remainders of the draws use a reciprocal of the count instead of a division each
// (detail::Divisor in annoy_build.h), and the first split of the next node that draws is computed
// beside the split of a small node, from the draws that follow, and kept when the generator reaches
// those draws. The random draws, their order,
// every binary32 operation and the numbering of the nodes are those of the release, so the node
// array and the roots are those of the index that the exact path builds. Build with
// -ffp-contract=off and without fast-math.
#include "annoy_build.h"
#include "binary32.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define TNX_ANNOY_BUILD_SSE2 1
#endif

namespace tnx_traj::mgraph {
namespace {

// Kiss64Random of the release.
struct Kiss64 {
    uint64_t x, y = 362436362436362436ULL, z = 1066149217761810ULL, c = 123456123456123456ULL;
    explicit Kiss64(uint64_t seed) : x(seed) {}
    uint64_t next() {
        z = 6906969069ULL * z + 1234567;
        y ^= (y << 13);
        y ^= (y >> 17);
        y ^= (y << 43);
        const uint64_t t = (x << 58) + c;
        c = (x >> 6);
        x += t;
        c += (x < t);
        return x + y + z;
    }
    int flip() { return static_cast<int>(next() & 1); }
    uint64_t index(uint64_t n) { return next() % n; }
    bool same_state(const Kiss64& o) const { return x == o.x && y == o.y && z == o.z && c == o.c; }
};

// A node of the index (24 bytes): the descendant count, the offset, two child ids, the vector; a leaf
// keeps the ids of its items from the child ids on.
struct Node {
    int32_t n_descendants;
    float a;
    int32_t children[2];
    float v[2];
};
static_assert(sizeof(Node) == 24, "Annoy node layout");
constexpr int64_t kLeafCapacity = 4;   // (24 - offsetof(children)) / sizeof(int32_t)

// The split imbalance of the release: max(f, 1 - f) for f = left / (left + right + 1e-9), the sizes
// as binary32 and f as binary32.
double imbalance(int64_t left, int64_t right) {
    const double ls = static_cast<float>(left);
    const double rs = static_cast<float>(right);
    const float f = static_cast<float>(ls / (ls + rs + 1e-9));
    return std::max(f, 1 - f);
}

class Builder {
public:
    Builder(const double* X, int64_t m, uint64_t seed, AnnoyTrees* out)
        : m_(m), random_(seed), out_(out), fx_(static_cast<size_t>(m)), fy_(static_cast<size_t>(m)),
          buffer_(static_cast<size_t>(m)), left_(static_cast<size_t>(m)), right_(static_cast<size_t>(m)) {
        nodes_.reserve(static_cast<size_t>(m) * 2);
        for (int64_t i = 0; i < m; ++i) {
            Node n{};
            n.n_descendants = 1;
            n.v[0] = to_binary32(X[2 * i]);
            n.v[1] = to_binary32(X[2 * i + 1]);
            fx_[i] = n.v[0];
            fy_[i] = n.v[1];
            nodes_.push_back(n);
        }
    }

    // One tree over every item (the roots in build order).
    void tree() {
        for (int64_t i = 0; i < m_; ++i) buffer_[i] = static_cast<int32_t>(i);
        roots_.push_back(make_tree());
    }

    void finish() {
        // the copies of the roots at the end of the array
        for (const int32_t r : roots_) add(nodes_[static_cast<size_t>(r)]);
        out_->node_count = static_cast<int64_t>(nodes_.size());
        out_->items = m_;
        out_->leaf_capacity = kLeafCapacity;
        out_->roots = roots_;
        out_->nodes.resize(nodes_.size() * sizeof(Node));
        std::memcpy(out_->nodes.data(), nodes_.data(), out_->nodes.size());
    }

private:
    // The first split of the second child of a frame, computed beside the split of a small frame built
    // before it, from the draws that follow those of that split (speculation): it holds when the generator is
    // at `start` once the second child is reached, that is when nothing drew in between (the z part of the
    // generator is a linear congruential generator of full period 2^64, so an equal state after fewer than 2^64
    // draws is the same place in the stream).
    struct Ahead {
        bool valid = false;
        Kiss64 start{0}, end{0};
        float v[2] = {0.0f, 0.0f};
        float a = 0.0f;
    };

    struct Frame {
        int64_t lo, hi;
        bool root;
        int stage;
        int first;          // the child built first
        int64_t middle;     // the end of the part of child 0
        Node node;
        Ahead ahead;        // (the first split of the second child)
    };

    static constexpr int kSteps = 200;   // the steps of two_means

    // The draws of a split: the two seeds and the item of each step (raw values of the generator).
    struct Draws {
        uint64_t seed_i, seed_j;
        uint64_t steps[kSteps];
    };

    // A node at the end of the array; its id must be a 32-bit id of the index.
    int32_t add(const Node& n) {
        if (nodes_.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::length_error("Annoy node ids");
        nodes_.push_back(n);
        return static_cast<int32_t>(nodes_.size() - 1);
    }

    // two_means and the Euclidean create_split of the release on the items buffer_[lo, hi): two seeds
    // drawn, then one item drawn for each of the 200 steps. A step moves the center p (count ic) to
    // (p ic + y) / (ic + 1) when ic |p - y|^2 < jc |q - y|^2, the center q likewise when the reverse
    // holds, and neither otherwise (equal or unordered); both moves are computed and the comparison
    // keeps one or none, with the same binary32 values (the counts, at most 201, are exact as binary32;
    // the release adds the first square to +0, which gives the square itself, and y / 1 is y, the norm
    // of the Euclidean metric being 1).
    void split(int64_t lo, int64_t hi, Node* n) {
        const uint64_t seed_i = random_.next();
        const uint64_t seed_j = random_.next();
        Plane plane = start_plane(lo, hi, seed_i, seed_j);
        for (int l = 0; l < kSteps; ++l) step(&plane, random_.next());   // (each draw as its step comes)
        finish_plane(plane, n);
    }

    // The splits of two item ranges, the second from the draws that follow those of the first (the generator
    // of the second, `after`, starts where the first one ends), their steps interleaved: the two chains of
    // steps do not depend on each other.
    void split_pair(int64_t lo, int64_t hi, Node* n, int64_t lo2, int64_t hi2, Ahead* ahead) {
        Draws first;
        draw(random_, &first);
        Kiss64 after = random_;
        ahead->start = after;
        const uint64_t seed_i = after.next();
        const uint64_t seed_j = after.next();
        Plane p1 = start_plane(lo, hi, first.seed_i, first.seed_j), p2 = start_plane(lo2, hi2, seed_i, seed_j);
        for (int l = 0; l < kSteps; ++l) {
            step(&p1, first.steps[l]);
            step(&p2, after.next());   // (the draws of the second as its steps come)
        }
        ahead->end = after;
        finish_plane(p1, n);
        Node other{};
        finish_plane(p2, &other);
        ahead->v[0] = other.v[0];
        ahead->v[1] = other.v[1];
        ahead->a = other.a;
        ahead->valid = true;
    }

    static void draw(Kiss64& random, Draws* out) {
        out->seed_i = random.next();
        out->seed_j = random.next();
        for (int l = 0; l < kSteps; ++l) out->steps[l] = random.next();
    }

    // The state of two_means on a range: its items, the remainders by its count, the two centers and counts.
    struct Plane {
        const int32_t* items;
        detail::Divisor by_count{1};
#if defined(TNX_ANNOY_BUILD_SSE2)
        __m128 v, w;   // lanes (p0, p1, q0, q1), weights (ic, ic, jc, jc)
#else
        float p0, p1, q0, q1, fi, fj;
#endif
    };

    Plane start_plane(int64_t lo, int64_t hi, uint64_t seed_i, uint64_t seed_j) const {
        const uint64_t count = static_cast<uint64_t>(hi - lo);
        const uint64_t i = seed_i % count;
        uint64_t j = seed_j % (count - 1);
        j += (j >= i);
        Plane plane;
        plane.items = buffer_.data() + lo;
        plane.by_count = detail::Divisor(count);
        const int32_t* items = plane.items;
#if defined(TNX_ANNOY_BUILD_SSE2)
        plane.v = _mm_setr_ps(fx_[items[i]], fy_[items[i]], fx_[items[j]], fy_[items[j]]);
        plane.w = _mm_set1_ps(1.0f);
#else
        plane.p0 = fx_[items[i]];
        plane.p1 = fy_[items[i]];
        plane.q0 = fx_[items[j]];
        plane.q1 = fy_[items[j]];
        plane.fi = plane.fj = 1.0f;
#endif
        return plane;
    }

    void step(Plane* plane, uint64_t raw) const {
        const int32_t item = plane->items[plane->by_count.remainder(raw)];
        const float y0 = fx_[item], y1 = fy_[item];
#if defined(TNX_ANNOY_BUILD_SSE2)
        const __m128 one = _mm_set1_ps(1.0f);
        const __m128 v = plane->v, w = plane->w;
        const __m128 y = _mm_setr_ps(y0, y1, y0, y1);
        const __m128 t = _mm_sub_ps(v, y);
        const __m128 sq = _mm_mul_ps(t, t);
        // (|p - y|^2, |p - y|^2, |q - y|^2, |q - y|^2) (the sum of two binary32 terms either way round)
        const __m128 sums = _mm_add_ps(sq, _mm_shuffle_ps(sq, sq, _MM_SHUFFLE(2, 3, 0, 1)));
        const __m128 weighted = _mm_mul_ps(w, sums);                                      // (di, di, dj, dj)
        const __m128 other = _mm_shuffle_ps(weighted, weighted, _MM_SHUFFLE(1, 0, 3, 2));  // (dj, dj, di, di)
        const __m128 move = _mm_cmplt_ps(weighted, other);
        const __m128 moved = _mm_div_ps(_mm_add_ps(_mm_mul_ps(v, w), y), _mm_add_ps(w, one));
        plane->v = _mm_or_ps(_mm_and_ps(move, moved), _mm_andnot_ps(move, v));
        plane->w = _mm_add_ps(w, _mm_and_ps(move, one));
#else
        float& p0 = plane->p0; float& p1 = plane->p1; float& q0 = plane->q0; float& q1 = plane->q1;
        float& fi = plane->fi; float& fj = plane->fj;
        const float tp0 = p0 - y0, tp1 = p1 - y1;
        const float tq0 = q0 - y0, tq1 = q1 - y1;
        const float di = fi * (tp0 * tp0 + tp1 * tp1), dj = fj * (tq0 * tq0 + tq1 * tq1);
        const bool move_p = di < dj, move_q = dj < di;
        const float mp0 = (p0 * fi + y0) / (fi + 1.0f), mp1 = (p1 * fi + y1) / (fi + 1.0f);
        const float mq0 = (q0 * fj + y0) / (fj + 1.0f), mq1 = (q1 * fj + y1) / (fj + 1.0f);
        p0 = move_p ? mp0 : p0;
        p1 = move_p ? mp1 : p1;
        q0 = move_q ? mq0 : q0;
        q1 = move_q ? mq1 : q1;
        fi += move_p ? 1.0f : 0.0f;
        fj += move_q ? 1.0f : 0.0f;
#endif
    }

    static void finish_plane(const Plane& plane, Node* n) {
        float p0, p1, q0, q1;
#if defined(TNX_ANNOY_BUILD_SSE2)
        alignas(16) float lanes[4];
        _mm_store_ps(lanes, plane.v);
        p0 = lanes[0];
        p1 = lanes[1];
        q0 = lanes[2];
        q1 = lanes[3];
#else
        p0 = plane.p0;
        p1 = plane.p1;
        q0 = plane.q0;
        q1 = plane.q1;
#endif
        const float p[2] = {p0, p1}, q[2] = {q0, q1};
        for (int z = 0; z < 2; ++z) n->v[z] = p[z] - q[z];
        float s = 0;
        for (int z = 0; z < 2; ++z) s += n->v[z] * n->v[z];
        const float norm = std::sqrt(s);
        if (norm > 0)
            for (int z = 0; z < 2; ++z) n->v[z] /= norm;
        n->a = 0.0f;
        for (int z = 0; z < 2; ++z) n->a += -n->v[z] * (p[z] + q[z]) / 2;
    }

    // The sides of the items of buffer_[lo, hi) for the plane n into left_ and right_ (in order); a
    // zero margin draws its side.
    void sides(int64_t lo, int64_t hi, const Node& n, int64_t* left, int64_t* right) {
        int64_t l = 0, r = 0;
        for (int64_t t = lo; t < hi; ++t) {
            const int32_t item = buffer_[t];
            float s = 0;
            s += n.v[0] * fx_[item];
            s += n.v[1] * fy_[item];
            const float dot = n.a + s;
            const bool side = dot != 0 ? (dot > 0) : static_cast<bool>(random_.flip());
            // both places written, one kept
            right_[r] = item;
            left_[l] = item;
            r += side;
            l += !side;
        }
        *left = l;
        *right = r;
    }

    int32_t make_tree() {
        std::vector<Frame> stack;
        stack.push_back(Frame{0, m_, true, 0, 0, 0, Node{}});
        int32_t result = -1;
        while (!stack.empty()) {
            Frame& f = stack.back();
            const int64_t size = f.hi - f.lo;
            if (f.stage == 0) {
                if (size == 1 && !f.root) {
                    result = buffer_[f.lo];
                    stack.pop_back();
                    continue;
                }
                if (size <= kLeafCapacity && (!f.root || m_ <= kLeafCapacity || size == 1)) {
                    Node leaf{};
                    leaf.n_descendants = static_cast<int32_t>(f.root ? m_ : size);
                    // the ids from the child ids on (over the vector), as the release writes them
                    std::memcpy(reinterpret_cast<unsigned char*>(&leaf) + offsetof(Node, children),
                                buffer_.data() + f.lo, static_cast<size_t>(size) * sizeof(int32_t));
                    result = add(leaf);
                    stack.pop_back();
                    continue;
                }
                int64_t left = 0, right = 0;
                // The first attempt: the split of this frame computed beside an earlier one, when this frame is
                // the second child of its parent and the generator is where that split began; else this split,
                // beside the first split of the next frame that will draw once the subtree of this one drew for
                // this split only, when this frame has at most kAheadItems items (its children are then mostly
                // leaves): the second child of the nearest ancestor whose first child is being built and whose
                // second child splits (the frames between draw nothing: they are leaves or done).
                Frame* parent = stack.size() >= 2 ? &stack[stack.size() - 2] : nullptr;
                int attempt = 0;
                if (parent != nullptr && parent->stage == 2 && parent->ahead.valid &&
                    random_.same_state(parent->ahead.start)) {
                    f.node.v[0] = parent->ahead.v[0];
                    f.node.v[1] = parent->ahead.v[1];
                    f.node.a = parent->ahead.a;
                    random_ = parent->ahead.end;
                    ++out_->speculations_kept;
                    sides(f.lo, f.hi, f.node, &left, &right);
                    attempt = imbalance(left, right) < 0.95 ? 3 : 1;
                } else if (parent != nullptr && size <= kAheadItems) {
                    for (size_t up = stack.size() - 1; up-- > 0;) {
                        Frame& ancestor = stack[up];
                        if (ancestor.stage != 1) continue;   // (its second child is being built: it draws nothing more)
                        const int second = 1 - ancestor.first;
                        const int64_t lo2 = second == 0 ? ancestor.lo : ancestor.middle;
                        const int64_t hi2 = second == 0 ? ancestor.middle : ancestor.hi;
                        if (hi2 - lo2 <= kLeafCapacity) continue;   // (a leaf or an item: no draw)
                        split_pair(f.lo, f.hi, &f.node, lo2, hi2, &ancestor.ahead);
                        ++out_->speculations;
                        sides(f.lo, f.hi, f.node, &left, &right);
                        attempt = imbalance(left, right) < 0.95 ? 3 : 1;
                        break;
                    }
                }
                for (; attempt < 3; ++attempt) {
                    split(f.lo, f.hi, &f.node);
                    sides(f.lo, f.hi, f.node, &left, &right);
                    if (imbalance(left, right) < 0.95) break;
                }
                while (imbalance(left, right) > 0.99) {
                    left = right = 0;
                    for (int z = 0; z < 2; ++z) f.node.v[z] = 0;
                    for (int64_t t = f.lo; t < f.hi; ++t) {
                        const int32_t item = buffer_[t];
                        if (random_.flip()) right_[right++] = item;
                        else left_[left++] = item;
                    }
                }
                std::memcpy(buffer_.data() + f.lo, left_.data(), static_cast<size_t>(left) * sizeof(int32_t));
                std::memcpy(buffer_.data() + f.lo + left, right_.data(), static_cast<size_t>(right) * sizeof(int32_t));
                f.middle = f.lo + left;
                f.first = left > right ? 1 : 0;   // the smaller part first
                f.node.n_descendants = static_cast<int32_t>(f.root ? m_ : size);
                f.stage = 1;
                const int64_t lo = f.first == 0 ? f.lo : f.middle, hi = f.first == 0 ? f.middle : f.hi;
                stack.push_back(Frame{lo, hi, false, 0, 0, 0, Node{}});
                continue;
            }
            if (f.stage == 1) {
                f.node.children[f.first] = result;
                f.stage = 2;
                const int second = 1 - f.first;
                const int64_t lo = second == 0 ? f.lo : f.middle, hi = second == 0 ? f.middle : f.hi;
                stack.push_back(Frame{lo, hi, false, 0, 0, 0, Node{}});
                continue;
            }
            f.node.children[1 - f.first] = result;
            result = add(f.node);
            stack.pop_back();
        }
        return result;
    }

    int64_t m_;
    Kiss64 random_;
    AnnoyTrees* out_;
    std::vector<float> fx_, fy_;
    std::vector<int32_t> buffer_, left_, right_;
    // Maximum speculative lookahead items per build frame.
    static constexpr int64_t kAheadItems = 7;
    std::vector<Node> nodes_;
    std::vector<int32_t> roots_;
};

}  // namespace

Status build_annoy_trees(const double* X, int64_t m, int32_t n_trees, uint64_t seed, AnnoyTrees* out) {
    try {
        if (X == nullptr || out == nullptr || m < 1 || n_trees < 1) return Status::invalid_argument;
        if (m >= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) return Status::unsupported;
        out->speculations = out->speculations_kept = 0;
        Builder builder(X, m, seed, out);
        for (int32_t t = 0; t < n_trees; ++t) builder.tree();
        builder.finish();
        return Status::ok;
    } catch (const std::length_error&) {
        return Status::unsupported;   // more nodes than 32-bit ids number
    } catch (...) {
        return Status::internal_error;
    }
}

IndexNodes trees_view(const AnnoyTrees& trees, const double* X, int64_t k, int64_t search_k) {
    IndexNodes view;
    view.nodes = trees.nodes.data();
    view.node_bytes = 24;
    view.node_count = trees.node_count;
    view.items = trees.items;
    view.leaf_capacity = trees.leaf_capacity;
    view.dimension = 2;
    view.k = k;
    view.search_k = search_k;
    view.X = X;
    view.roots = trees.roots;
    return view;
}

}  // namespace tnx_traj::mgraph
