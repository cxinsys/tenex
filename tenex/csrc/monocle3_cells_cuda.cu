// The CUDA stages of the UMAP step and of the cell clusters of the Monocle 3 pathway (monocle3_cells_cuda.h).
//
// Determinism: every value is formed by one thread in a fixed order (the neighbor lists by a total order of
// (distance, id); the gradient of a node over its edges in edge order; the reductions of the Lanczos method over
// fixed row chunks, then over the chunks in order). No atomic operation adds floating-point values, so a run gives
// the same bits on the same GPU model whatever the batches of its memory plan. The arithmetic of the neighbor
// distances is that of the scalar loops of the Annoy index (binary32 products and sums, each rounded on its own).
//
// angular_index_kernel is a modified adaptation of AnnoyIndex::_get_all_nns of Annoy 1.17.3 (Copyright (c) 2013 Spotify
// AB, Licensed under the Apache License, Version 2.0; see tenex/csrc/third_party/annoy/LICENSE). Changes made to it: it
// runs on the GPU with one thread for each query and the angular metric, its priority queue is a binary heap of
// (priority, node) pairs in their total order in device memory, and the k least (distance, item) pairs of the
// candidates are kept as they come instead of sorting the candidates; the neighbors and distances are those of the
// release.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernel_stack.h"
#include "monocle3_cells_cuda.h"
#include "portable_int128.h"
#include "pseudotime_memory.h"
#include "test_hooks.h"
#include "trajectory/common/host_loops.h"
#include "trajectory/monocle3_cells/lanczos.h"

namespace tnx_pt::mcells_cuda {

PlanReport& last_plan() {
    thread_local PlanReport report;
    return report;
}

namespace {

constexpr int kKnnThreads = 128;          // queries of a block
constexpr int kTile = 32;                 // candidates of a tile
constexpr int kMaxK = 64;
constexpr int64_t kCandidatesPerLaunch = int64_t{1} << 18;
constexpr int kNodeThreads = 128;
constexpr int kReduceThreads = tnx_traj::mcells::lanczos::kBlockLanes;
constexpr int64_t kReduceRows = tnx_traj::mcells::lanczos::kBlockRows;

void check_launch() { C10_CUDA_KERNEL_LAUNCH_CHECK(); }

// The bound of the test hook umap_cuda_batch (a positive integer: the batches of every stage take at most that many
// rows, so that the tests reach several batches on small inputs), or 0.
int64_t batch_bound() {
    const char* value = tenex_hooks::get("umap_cuda_batch");
    if (value == nullptr) return 0;
    char* end = nullptr;
    const long long bound = std::strtoll(value, &end, 10);
    if (value[0] == '\0' || *end != '\0' || bound < 1)
        throw std::invalid_argument("the hook umap_cuda_batch must be a positive integer");
    return bound;
}

int64_t plan_room(c10::DeviceIndex device) {
    return std::min(tnx_pt::memory::device_room(device), tnx_pt::memory::device_capacity(device));
}

bool fits(const std::vector<int64_t>& blocks, c10::DeviceIndex device) {
    return tnx_pt::memory::blocks_need(blocks, device) <= plan_room(device);
}

// ---------------------------------------------------------------- neighbors

__device__ __forceinline__ float angular_raw(float pp, float qq, float pq) {
    const float ppqq = __fmul_rn(pp, qq);
    if (ppqq > 0.0f) return static_cast<float>(__dsub_rn(2.0, __ddiv_rn(__dmul_rn(2.0, static_cast<double>(pq)),
                                                                        static_cast<double>(sqrtf(ppqq)))));
    return 2.0f;
}

// The distance of angular_raw with a binary32 quotient: 2 pq is exact, the square root is the same, the quotient and
// the difference are each rounded to binary32 instead of formed in binary64, so it lies within 6e-7 of angular_raw for
// every cosine of magnitude at most 2.1 (the slack below is three times that).
constexpr float kEstimateSlack = 2e-6f;
__device__ __forceinline__ float estimate_raw(float pp, float qq, float pq) {
    const float ppqq = __fmul_rn(pp, qq);
    if (ppqq > 0.0f) return __fsub_rn(2.0f, __fdiv_rn(__fmul_rn(2.0f, pq), sqrtf(ppqq)));
    return 2.0f;
}

__global__ void norms_kernel(const float* __restrict__ X, int64_t n, int d, float* __restrict__ norms) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* x = X + i * d;
    float s = 0.0f;
    for (int z = 0; z < d; ++z) s = __fadd_rn(s, __fmul_rn(x[z], x[z]));
    norms[i] = s;
}

// The k least (raw distance, id) pairs of each query of the batch over the candidates of a chunk, merged into the
// lists of the batch (best_raw, best_id: q_count x k, kept between the chunks). A block takes 128 queries and walks the
// candidates in tiles of 128: each of its 256 threads forms the dot products of 8 queries and 8 candidates (16 apart) over the
// dimensions in order (one binary32 product and sum at a time, the arithmetic of the scalar loops of the index), the
// distances of a tile go through shared memory in quarters, and the thread of each query keeps its k least pairs.
constexpr int kTileRows = 128;            // queries and candidates of a tile
constexpr int kTileThreads = 256;
constexpr int kTileDims = 16;             // dimensions of a shared-memory chunk
constexpr int kTileStride = kTileRows + 1;
constexpr int kQuarter = kTileRows / 4;

__global__ void __launch_bounds__(kTileThreads, 2)
angular_topk_kernel(const float* __restrict__ Q, int64_t ld_q, const float* __restrict__ q_norms, int64_t q_count,
                    const float* __restrict__ C, int64_t ld_c, const float* __restrict__ c_norms, int64_t c_count,
                    int64_t c_offset, int d, int k, float* __restrict__ best_raw, int32_t* __restrict__ best_id) {
    __shared__ float qs[kTileDims * kTileStride];
    __shared__ float cs[kTileDims * kTileStride];
    __shared__ float dist[kQuarter * kTileStride];
    __shared__ float qn[kTileRows], cn[kTileRows];
    // the k-th pair of each query (its threshold), and for each query of a quarter the candidates of the tile that
    // pass it (their count, at most kPassing kept; the owner then inserts them; more: the owner scans the row)
    constexpr int kPassing = 16;
    __shared__ float worst_raw[kTileRows];
    __shared__ int32_t worst_id[kTileRows];
    __shared__ int passing_count[kQuarter];
    __shared__ int16_t passing[kQuarter * kPassing];
    const int t = threadIdx.x, tx = t % 16, ty = t / 16;
    const int64_t q_base = static_cast<int64_t>(blockIdx.x) * kTileRows;
    const bool owner = t < kTileRows && q_base + t < q_count;
    float raw[kMaxK];
    int32_t ids[kMaxK];
    if (owner)
        for (int j = 0; j < k; ++j) {
            raw[j] = best_raw[(q_base + t) * k + j];
            ids[j] = best_id[(q_base + t) * k + j];
        }
    if (t < kTileRows) {
        qn[t] = q_base + t < q_count ? q_norms[q_base + t] : 0.0f;
        worst_raw[t] = owner ? raw[k - 1] : -CUDART_INF_F;
        worst_id[t] = owner ? ids[k - 1] : -1;
    }
    for (int64_t c_base = 0; c_base < c_count; c_base += kTileRows) {
        float acc[8][8];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
        __syncthreads();
        if (t < kTileRows) cn[t] = c_base + t < c_count ? c_norms[c_base + t] : 0.0f;
        for (int z0 = 0; z0 < d; z0 += kTileDims) {
            const int dz = min(kTileDims, d - z0);
            __syncthreads();
            // (the rows are stored by dimension: element (i, z) at z * ld + i)
            for (int e = t; e < dz * kTileRows; e += kTileThreads) {
                const int z = e / kTileRows, i = e % kTileRows;
                qs[z * kTileStride + i] = q_base + i < q_count ? Q[(z0 + z) * ld_q + q_base + i] : 0.0f;
                cs[z * kTileStride + i] = c_base + i < c_count ? C[(z0 + z) * ld_c + c_base + i] : 0.0f;
            }
            __syncthreads();
            for (int z = 0; z < dz; ++z) {
                float qf[8], cf[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) qf[r] = qs[z * kTileStride + ty + 16 * r];
#pragma unroll
                for (int c = 0; c < 8; ++c) cf[c] = cs[z * kTileStride + tx + 16 * c];
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][c] = __fadd_rn(acc[r][c], __fmul_rn(qf[r], cf[c]));
            }
        }
        const int64_t tile = min(static_cast<int64_t>(kTileRows), c_count - c_base);
        for (int quarter = 0; quarter < 4; ++quarter) {
            __syncthreads();
            if (t < kQuarter) passing_count[t] = 0;
            __syncthreads();
            // every thread its entries of the quarter: the distance, and whether it passes the threshold of its query
            // (the slots of the passing candidates are taken in any order: the k least pairs do not depend on it)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r / 2 != quarter) continue;   // (the rows ty + 16 r of the quarter)
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int i = ty + 16 * r, j = tx + 16 * c;
                    dist[(i - quarter * kQuarter) * kTileStride + j] = acc[r][c];
                    // a binary32 estimate of the distance (within 6e-7 of the distance of the index, whose binary64
                    // quotient the owner forms only for the candidates that may pass)
                    if (j < tile && estimate_raw(qn[i], cn[j], acc[r][c]) <= worst_raw[i] + kEstimateSlack) {
                        const int slot = atomicAdd(&passing_count[i - quarter * kQuarter], 1);
                        if (slot < kPassing) passing[(i - quarter * kQuarter) * kPassing + slot] = static_cast<int16_t>(j);
                    }
                }
            }
            __syncthreads();
            if (!(owner && t / kQuarter == quarter)) continue;
            const int local_row = t - quarter * kQuarter;
            const int count = passing_count[local_row];
            const bool scan = count > kPassing;
            for (int e = 0; e < (scan ? static_cast<int>(tile) : count); ++e) {
                const int j = scan ? e : passing[local_row * kPassing + e];
                {
                    const float r = angular_raw(qn[t], cn[j], dist[local_row * kTileStride + j]);
                    const int32_t id = static_cast<int32_t>(c_offset + c_base + j);
                    if (!(r < raw[k - 1] || (r == raw[k - 1] && id < ids[k - 1]))) continue;
                    int pos = k - 1;
                    while (pos > 0 && (r < raw[pos - 1] || (r == raw[pos - 1] && id < ids[pos - 1]))) {
                        raw[pos] = raw[pos - 1];
                        ids[pos] = ids[pos - 1];
                        --pos;
                    }
                    raw[pos] = r;
                    ids[pos] = id;
                }
            }
            worst_raw[t] = raw[k - 1];
            worst_id[t] = ids[k - 1];
        }
    }
    if (owner)
        for (int j = 0; j < k; ++j) {
            best_raw[(q_base + t) * k + j] = raw[j];
            best_id[(q_base + t) * k + j] = ids[j];
        }
}

// The angular distance before the square root of a query (its row q, norm qq) to an item of the index (its node).
__device__ __forceinline__ float item_raw(const unsigned char* node, const float* q, float qq, int d) {
    const float* v = reinterpret_cast<const float*>(node + 12);
    float stored = *reinterpret_cast<const float*>(node + 4);
    if (stored == 0.0f) {
        stored = 0.0f;
        for (int z = 0; z < d; ++z) stored = __fadd_rn(stored, __fmul_rn(v[z], v[z]));
    }
    float pq = 0.0f;
    for (int z = 0; z < d; ++z) pq = __fadd_rn(pq, __fmul_rn(q[z], v[z]));
    return angular_raw(qq, stored, pq);
}

// The order of the priority queue: the larger priority first, then the larger node id.
__device__ __forceinline__ bool queue_less(float pa, int32_t na, float pb, int32_t nb) {
    return pa < pb || (pa == pb && na < nb);
}

// One query of the angular index for each thread: the walk of the trees with a binary max-heap of (priority, node)
// in its rows of `heap_priority` / `heap_node` (capacity places), the candidates kept as the k least distinct
// (distance, id) pairs as they come. A heap that outgrows its places marks the query in `overflow`.
__global__ void __launch_bounds__(kKnnThreads)
angular_index_kernel(const unsigned char* __restrict__ nodes, int64_t node_bytes, int64_t items, int64_t leaf_capacity,
                     const int32_t* __restrict__ roots, int n_roots, const float* __restrict__ Q, int64_t q_count,
                     int d, int k, int64_t search_k, float* __restrict__ heap_priority, int32_t* __restrict__ heap_node,
                     int capacity, float* __restrict__ out_raw, int32_t* __restrict__ out_id,
                     int32_t* __restrict__ overflow) {
    const int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= q_count) return;
    const float* q = Q + local * d;
    float* hp = heap_priority + local * capacity;
    int32_t* hn = heap_node + local * capacity;
    float qq = 0.0f;
    for (int z = 0; z < d; ++z) qq = __fadd_rn(qq, __fmul_rn(q[z], q[z]));
    float raw[kMaxK];
    int32_t ids[kMaxK];
    for (int j = 0; j < k; ++j) {
        raw[j] = CUDART_INF_F;
        ids[j] = INT32_MAX;
    }
    int size = 0;
    bool overflowed = false;
    auto push = [&](float p, int32_t node) {
        if (size >= capacity) {
            overflowed = true;
            return;
        }
        int at = size++;
        while (at > 0) {
            const int parent = (at - 1) / 2;
            if (!queue_less(hp[parent], hn[parent], p, node)) break;
            hp[at] = hp[parent];
            hn[at] = hn[parent];
            at = parent;
        }
        hp[at] = p;
        hn[at] = node;
    };
    auto candidate = [&](int32_t j) {
        const float r = item_raw(nodes + static_cast<int64_t>(j) * node_bytes, q, qq, d);
        if (!(r < raw[k - 1] || (r == raw[k - 1] && j < ids[k - 1]))) return;
        for (int c = 0; c < k; ++c)
            if (ids[c] == j) return;   // (a candidate met again)
        int pos = k - 1;
        while (pos > 0 && (r < raw[pos - 1] || (r == raw[pos - 1] && j < ids[pos - 1]))) {
            raw[pos] = raw[pos - 1];
            ids[pos] = ids[pos - 1];
            --pos;
        }
        raw[pos] = r;
        ids[pos] = j;
    };
    for (int r = 0; r < n_roots; ++r) push(CUDART_INF_F, roots[r]);
    int64_t found = 0;
    while (found < search_k && size > 0 && !overflowed) {
        const float d0 = hp[0];
        const int32_t i = hn[0];
        // pop the top
        --size;
        if (size > 0) {
            const float lp = hp[size];
            const int32_t ln = hn[size];
            int at = 0;
            for (;;) {
                const int left = 2 * at + 1, right = left + 1;
                int larger = at;
                float bp = lp;
                int32_t bn = ln;
                if (left < size && queue_less(bp, bn, hp[left], hn[left])) {
                    larger = left;
                    bp = hp[left];
                    bn = hn[left];
                }
                if (right < size && queue_less(bp, bn, hp[right], hn[right])) larger = right;
                if (larger == at) break;
                hp[at] = hp[larger];
                hn[at] = hn[larger];
                at = larger;
            }
            hp[at] = lp;
            hn[at] = ln;
        }
        const unsigned char* node = nodes + static_cast<int64_t>(i) * node_bytes;
        const int32_t descendants = *reinterpret_cast<const int32_t*>(node);
        const int32_t* children = reinterpret_cast<const int32_t*>(node + 4);
        if (descendants == 1 && i < items) {
            candidate(i);
            ++found;
        } else if (descendants <= leaf_capacity) {
            for (int c = 0; c < descendants; ++c) candidate(children[c]);
            found += descendants;
        } else {
            const float* v = reinterpret_cast<const float*>(node + 12);
            float margin = 0.0f;
            for (int z = 0; z < d; ++z) margin = __fadd_rn(margin, __fmul_rn(v[z], q[z]));
            push(fminf(d0, margin), children[1]);
            push(fminf(d0, -margin), children[0]);
        }
    }
    overflow[local] = overflowed ? 1 : 0;
    for (int j = 0; j < k; ++j) {
        out_raw[local * k + j] = raw[j];
        out_id[local * k + j] = ids[j];
    }
}

// ---------------------------------------------------------------- layout

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// A negative sample in [0, count) of an edge of an epoch, from a counter-based generator (no state shared between
// the edges).
__device__ __forceinline__ uint32_t negative_sample(uint64_t seed, int64_t epoch, int64_t edge, int64_t s,
                                                    uint32_t count) {
    const uint64_t h = mix64(seed ^ mix64(static_cast<uint64_t>(epoch) ^
                                          mix64(static_cast<uint64_t>(edge) ^ mix64(static_cast<uint64_t>(s)))));
    return static_cast<uint32_t>(((h >> 32) * static_cast<uint64_t>(count)) >> 32);
}

__device__ __forceinline__ float clamp4(float g) { return g < -4.0f ? -4.0f : (g > 4.0f ? 4.0f : g); }

__device__ __forceinline__ float squared(float d0, float d1) {
    float d2 = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(d0, d0)), __fmul_rn(d1, d1));
    return d2 < FLT_EPSILON ? FLT_EPSILON : d2;
}

struct Curve {
    float a, b, attract;
    double repulse;
};

// One active edge of the gradient descent with the arithmetic of the serial method: the attraction of the head j to
// the tail (and of the tail, moves_tail), then the negative samples of the head against `negatives` (the layout at
// the start of the epoch, or the fixed layout of the placement), then the sampling counters of the edge.
__device__ __forceinline__ void edge_step(float* __restrict__ y, float* __restrict__ t, const float* __restrict__ tk,
                                          const float* __restrict__ negatives, int64_t j, float period,
                                          float* __restrict__ next, float* __restrict__ next_negative,
                                          float negative_period, float epoch32, float alpha, const Curve& c,
                                          uint32_t n_tail, uint64_t seed, int64_t epoch, int64_t edge) {
    {
        const float d0 = __fsub_rn(y[0], tk[0]), d1 = __fsub_rn(y[1], tk[1]);
        const float d2 = squared(d0, d1);
        const float pw = powf(d2, c.b);
        const float coef = static_cast<float>(__ddiv_rn(static_cast<double>(__fmul_rn(c.attract, pw)),
                                                        __dmul_rn(static_cast<double>(d2),
                                                                  __dadd_rn(static_cast<double>(__fmul_rn(c.a, pw)), 1.0))));
        const float u0 = __fmul_rn(alpha, clamp4(__fmul_rn(coef, d0)));
        const float u1 = __fmul_rn(alpha, clamp4(__fmul_rn(coef, d1)));
        y[0] = __fadd_rn(y[0], u0);
        if (t != nullptr) t[0] = __fadd_rn(t[0], -u0);
        y[1] = __fadd_rn(y[1], u1);
        if (t != nullptr) t[1] = __fadd_rn(t[1], -u1);
    }
    const float steps = __fdiv_rn(__fsub_rn(epoch32, *next_negative), negative_period);
    const int64_t count = static_cast<int64_t>(steps);
    for (int64_t s = 0; s < count; ++s) {
        const uint32_t r = negative_sample(seed, epoch, edge, s, n_tail);
        if (static_cast<int64_t>(r) == j) continue;
        const float* q = negatives + 2 * static_cast<int64_t>(r);
        const float d0 = __fsub_rn(y[0], q[0]), d1 = __fsub_rn(y[1], q[1]);
        const float d2 = squared(d0, d1);
        const float coef = static_cast<float>(__ddiv_rn(
            c.repulse, __dmul_rn(__dadd_rn(0.001, static_cast<double>(d2)),
                                 __dadd_rn(static_cast<double>(__fmul_rn(c.a, powf(d2, c.b))), 1.0))));
        y[0] = __fadd_rn(y[0], __fmul_rn(alpha, clamp4(__fmul_rn(coef, d0))));
        y[1] = __fadd_rn(y[1], __fmul_rn(alpha, clamp4(__fmul_rn(coef, d1))));
    }
    *next = __fadd_rn(*next, period);
    *next_negative = __fadd_rn(*next_negative, __fmul_rn(static_cast<float>(count), negative_period));
}

// The edges of one color of the layout (no two touch the same point): each active edge moves its head and its tail
// in place. edge_base: the position of the first edge of the range in the color order (the counter of its samples).
__global__ void layout_round_kernel(float* __restrict__ Y, const float* __restrict__ snapshot,
                                    const int32_t* __restrict__ head, const int32_t* __restrict__ tail,
                                    const float* __restrict__ period, float* __restrict__ next,
                                    float* __restrict__ next_negative, int64_t count, int64_t edge_base,
                                    float epoch32, float alpha, Curve c, uint32_t n_tail, uint64_t seed,
                                    int64_t epoch, float negative_scale) {
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count || next[e] > epoch32) return;
    const int64_t j = head[e], k = tail[e];
    edge_step(Y + 2 * j, Y + 2 * k, Y + 2 * k, snapshot, j, period[e], next + e, next_negative + e,
              __fmul_rn(period[e], negative_scale), epoch32, alpha, c, n_tail, seed, epoch, edge_base + e);
}

// The placement into a fixed layout: one thread for each placed point, its edges in order (it alone moves it).
__global__ void placement_kernel(float* __restrict__ H, const float* __restrict__ Z, const int64_t* __restrict__ row_ptr,
                                 int64_t v_begin, int64_t v_end, int64_t edge_base, const int32_t* __restrict__ tail,
                                 const float* __restrict__ period, float* __restrict__ next,
                                 float* __restrict__ next_negative, float epoch32, float alpha, Curve c,
                                 uint32_t n_tail, uint64_t seed, int64_t epoch, float negative_scale) {
    const int64_t v = v_begin + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= v_end) return;
    for (int64_t e = row_ptr[v]; e < row_ptr[v + 1]; ++e) {
        const int64_t local = e - edge_base;
        if (next[local] > epoch32) continue;
        edge_step(H + 2 * v, nullptr, Z + 2 * static_cast<int64_t>(tail[local]), Z, v, period[local], next + local,
                  next_negative + local, __fmul_rn(period[local], negative_scale), epoch32, alpha, c, n_tail, seed,
                  epoch, e);
    }
}

// ---------------------------------------------------------------- Lanczos

__global__ void spmv_kernel(const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ col,
                            const double* __restrict__ val, const double* __restrict__ x, double* __restrict__ y,
                            int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = 0.0;
    for (int64_t e = row_ptr[i]; e < row_ptr[i + 1]; ++e) s = __dadd_rn(s, __dmul_rn(val[e], x[col[e]]));
    y[i] = s;
}

// partial[b * m + c] = sum over the rows of block b (kReduceRows rows) of V[:, c] * w, in a fixed order.
__global__ void block_dots_kernel(const double* __restrict__ V, const double* __restrict__ w, int64_t n, int m,
                                  double* __restrict__ partial) {
    __shared__ double shared[kReduceThreads];
    const int64_t r0 = static_cast<int64_t>(blockIdx.x) * kReduceRows;
    const int64_t r1 = min(n, r0 + kReduceRows);
    for (int c = 0; c < m; ++c) {
        double s = 0.0;
        for (int64_t i = r0 + threadIdx.x; i < r1; i += kReduceThreads) s = __dadd_rn(s, __dmul_rn(V[c * n + i], w[i]));
        shared[threadIdx.x] = s;
        __syncthreads();
        for (int stride = kReduceThreads / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) shared[threadIdx.x] = __dadd_rn(shared[threadIdx.x], shared[threadIdx.x + stride]);
            __syncthreads();
        }
        if (threadIdx.x == 0) partial[blockIdx.x * m + c] = shared[0];
        __syncthreads();
    }
}

__global__ void sum_partials_kernel(const double* __restrict__ partial, int64_t blocks, int m, double* __restrict__ out) {
    const int c = threadIdx.x;
    if (c >= m) return;
    double s = 0.0;
    for (int64_t b = 0; b < blocks; ++b) s = __dadd_rn(s, partial[b * m + c]);
    out[c] = s;
}

// w -= V[:, 0..m) h
__global__ void subtract_kernel(const double* __restrict__ V, const double* __restrict__ h, int64_t n, int m,
                                double* __restrict__ w) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = 0.0;
    for (int c = 0; c < m; ++c) s = __dadd_rn(s, __dmul_rn(V[c * n + i], h[c]));
    w[i] = __dsub_rn(w[i], s);
}

__global__ void scale_kernel(const double* __restrict__ w, double factor, int64_t n, double* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dmul_rn(w[i], factor);
}

// out[:, c] = V[:, 0..m) S[:, c] for c < l (S m x l column-major)
__global__ void combine_kernel(const double* __restrict__ V, const double* __restrict__ S, int64_t n, int m, int l,
                               double* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int c = 0; c < l; ++c) {
        double s = 0.0;
        for (int r = 0; r < m; ++r) s = __dadd_rn(s, __dmul_rn(V[r * n + i], S[c * m + r]));
        out[c * n + i] = s;
    }
}

int blocks_for(int64_t n, int threads) { return static_cast<int>((n + threads - 1) / threads); }

}  // namespace

void angular_knn(c10::DeviceIndex device, const float* X, int64_t n, int64_t d, int64_t k, int32_t* idx,
                 float* dist) {
    TORCH_CHECK(k >= 1 && k <= kMaxK && k <= n, "the angular neighbors need 1 <= k <= min(n, 64)");
    TORCH_CHECK(d >= 1 && d <= 65536 && n <= 2147483647LL, "the angular neighbors need 1 <= d <= 65536");
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    const auto floats = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kFloat32);
    const auto ints = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kInt32);
    PlanReport& report = last_plan();
    report.knn_query_batches = report.knn_candidate_chunks = 0;
    // The plan: every row resident (the queries and the candidates read one copy) with all queries in one batch,
    // else with fewer queries per batch, else the queries of a batch and the candidates in chunks; the test hook
    // umap_cuda_batch bounds the batches and the chunks (the streamed plan).
    const int64_t bound = batch_bound();
    const int64_t row_bytes = d * 4 + 4;
    const int64_t list_bytes = k * 8;
    const int64_t least = std::min<int64_t>(n, kKnnThreads);
    auto resident_need = [&](int64_t q) { return std::vector<int64_t>{n * d * 4, n * 4, q * list_bytes}; };
    auto streamed_need = [&](int64_t q, int64_t c) {
        return std::vector<int64_t>{q * d * 4, q * 4, q * list_bytes, c * d * 4, c * 4};
    };
    bool resident = false;
    int64_t queries = n, chunk = n;
    if (bound <= 0 && fits(resident_need(least), device)) {
        resident = true;
        int64_t low = least, high = n;
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(resident_need(mid), device)) low = mid; else high = mid - 1;
        }
        queries = low;
    } else {
        queries = bound > 0 ? std::max<int64_t>(least, std::min(n, bound)) : std::max<int64_t>(least, n / 4);
        chunk = bound > 0 ? std::max<int64_t>(std::min<int64_t>(n, kTile), std::min(n, bound)) : n;
        tnx_pt::memory::require_blocks_room("the angular neighbor search",
                                            streamed_need(least, std::min<int64_t>(n, kTile)), device);
        while (!fits(streamed_need(queries, chunk), device) && chunk > kTile) chunk = std::max<int64_t>(kTile, chunk / 2);
        while (!fits(streamed_need(queries, chunk), device) && queries > least)
            queries = std::max<int64_t>(least, queries / 2);
    }
    // norms on the host with the arithmetic of the kernel (binary32 products and sums in dimension order)
    std::vector<float> norms(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int64_t z = 0; z < d; ++z) {
            const volatile float p = X[i * d + z] * X[i * d + z];
            s = s + p;
        }
        norms[static_cast<size_t>(i)] = s;
    }
    // the rows stored by dimension (d x n), so that a tile loads each dimension of its rows in one sweep
    std::vector<float> by_dimension(static_cast<size_t>(n * d));
    for (int64_t i = 0; i < n; ++i)
        for (int64_t z = 0; z < d; ++z) by_dimension[static_cast<size_t>(z * n + i)] = X[i * d + z];
    torch::Tensor all_rows, all_norms;
    if (resident) {
        all_rows = torch::empty({n * d}, floats);
        all_norms = torch::empty({n}, floats);
        C10_CUDA_CHECK(cudaMemcpyAsync(all_rows.data_ptr<float>(), by_dimension.data(), sizeof(float) * n * d,
                                       cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(all_norms.data_ptr<float>(), norms.data(), sizeof(float) * n, cudaMemcpyHostToDevice, stream));
    }
    torch::Tensor q_rows, q_norms, c_rows, c_norms;
    if (!resident) {
        q_rows = torch::empty({queries * d}, floats);
        q_norms = torch::empty({queries}, floats);
        c_rows = torch::empty({chunk * d}, floats);
        c_norms = torch::empty({chunk}, floats);
    }
    torch::Tensor best_raw = torch::empty({queries * k}, floats);
    torch::Tensor best_id = torch::empty({queries * k}, ints);
    std::vector<float> host_raw(static_cast<size_t>(queries * k));
    std::vector<int32_t> host_id(static_cast<size_t>(queries * k));
    for (int64_t q0 = 0; q0 < n; q0 += queries) {
        tnx_traj::throw_if_stopped();
        const int64_t qc = std::min(queries, n - q0);
        ++report.knn_query_batches;
        best_raw.fill_(std::numeric_limits<float>::infinity());
        best_id.fill_(INT32_MAX);
        const float* Q = nullptr;
        const float* QN = nullptr;
        if (resident) {
            Q = all_rows.data_ptr<float>() + q0;
            QN = all_norms.data_ptr<float>() + q0;
        } else {
            C10_CUDA_CHECK(cudaMemcpy2DAsync(q_rows.data_ptr<float>(), sizeof(float) * qc, by_dimension.data() + q0,
                                             sizeof(float) * n, sizeof(float) * qc, d, cudaMemcpyHostToDevice, stream));
            C10_CUDA_CHECK(cudaMemcpyAsync(q_norms.data_ptr<float>(), norms.data() + q0, sizeof(float) * qc,
                                           cudaMemcpyHostToDevice, stream));
            Q = q_rows.data_ptr<float>();
            QN = q_norms.data_ptr<float>();
        }
        for (int64_t c0 = 0; c0 < n; c0 += chunk) {
            const int64_t cc = std::min(chunk, n - c0);
            if (q0 == 0) ++report.knn_candidate_chunks;
            const float* C = nullptr;
            const float* CN = nullptr;
            if (resident) {
                C = all_rows.data_ptr<float>() + c0;
                CN = all_norms.data_ptr<float>() + c0;
            } else {
                C10_CUDA_CHECK(cudaMemcpy2DAsync(c_rows.data_ptr<float>(), sizeof(float) * cc, by_dimension.data() + c0,
                                                 sizeof(float) * n, sizeof(float) * cc, d, cudaMemcpyHostToDevice,
                                                 stream));
                C10_CUDA_CHECK(cudaMemcpyAsync(c_norms.data_ptr<float>(), norms.data() + c0, sizeof(float) * cc,
                                               cudaMemcpyHostToDevice, stream));
                C = c_rows.data_ptr<float>();
                CN = c_norms.data_ptr<float>();
            }
            for (int64_t s0 = 0; s0 < cc; s0 += kCandidatesPerLaunch) {
                const int64_t sc = std::min(kCandidatesPerLaunch, cc - s0);
                angular_topk_kernel<<<blocks_for(qc, kTileRows), kTileThreads, 0, stream>>>(
                    Q, resident ? n : qc, QN, qc, C + s0, resident ? n : cc, CN + s0, sc, c0 + s0,
                    static_cast<int>(d), static_cast<int>(k),
                    best_raw.data_ptr<float>(), best_id.data_ptr<int32_t>());
                check_launch();
                if (!resident) C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                tnx_traj::throw_if_stopped();
            }
        }
        C10_CUDA_CHECK(cudaMemcpyAsync(host_raw.data(), best_raw.data_ptr<float>(), sizeof(float) * qc * k,
                                       cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(host_id.data(), best_id.data_ptr<int32_t>(), sizeof(int32_t) * qc * k,
                                       cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int64_t e = 0; e < qc * k; ++e) {
            idx[q0 * k + e] = host_id[static_cast<size_t>(e)];
            const float r = host_raw[static_cast<size_t>(e)];
            dist[q0 * k + e] = std::sqrt(std::max(r, 0.0f));
        }
    }
}

namespace {

// The device operations of the thick-restart Lanczos method (trajectory/monocle3_cells/lanczos.h), with the arithmetic
// of its host operations (lanczos_host.cpp).
class DeviceLanczos {
public:
    DeviceLanczos(c10::DeviceIndex device, const int64_t* row_ptr, const int32_t* col, const double* val, int64_t n,
                  int m)
        : n_(n), m_(m), blocks_((n + kReduceRows - 1) / kReduceRows), stream_(at::cuda::getCurrentCUDAStream(device)) {
        const auto doubles = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kFloat64);
        const int64_t nnz = row_ptr[n];
        ptr_ = torch::empty({n + 1}, torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kInt64));
        col_ = torch::empty({std::max<int64_t>(1, nnz)}, torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kInt32));
        val_ = torch::empty({std::max<int64_t>(1, nnz)}, doubles);
        C10_CUDA_CHECK(cudaMemcpyAsync(ptr_.data_ptr<int64_t>(), row_ptr, 8 * (n + 1), cudaMemcpyHostToDevice, stream_));
        C10_CUDA_CHECK(cudaMemcpyAsync(col_.data_ptr<int32_t>(), col, 4 * nnz, cudaMemcpyHostToDevice, stream_));
        C10_CUDA_CHECK(cudaMemcpyAsync(val_.data_ptr<double>(), val, 8 * nnz, cudaMemcpyHostToDevice, stream_));
        basis_ = torch::empty({(m + 1) * n}, doubles);
        scratch_ = torch::empty({m * n}, doubles);
        w_ = torch::empty({n}, doubles);
        partial_ = torch::empty({blocks_ * (m + 1)}, doubles);
        small_ = torch::empty({(m + 1) * (m + 1) + 2 * (m + 1)}, doubles);
    }
    // the device memory of the method (the plan)
    static std::vector<int64_t> need(int64_t n, int64_t nnz, int m) {
        const int64_t blocks = (n + kReduceRows - 1) / kReduceRows;
        return {(n + 1) * 8, std::max<int64_t>(1, nnz) * 4, std::max<int64_t>(1, nnz) * 8, (m + 1) * n * 8,
                m * n * 8, n * 8, blocks * (m + 1) * 8, ((m + 1) * (m + 1) + 2 * (m + 1)) * 8};
    }

    void start(const std::vector<double>& x) {
        C10_CUDA_CHECK(cudaMemcpyAsync(w(), x.data(), 8 * n_, cudaMemcpyHostToDevice, stream_));
    }
    void spmv(int j) {
        tnx_traj::throw_if_stopped();
        spmv_kernel<<<blocks_for(n_, 256), 256, 0, stream_>>>(ptr_.data_ptr<int64_t>(), col_.data_ptr<int32_t>(),
                                                             val_.data_ptr<double>(), column(j), w(), n_);
        check_launch();
    }
    void dots(int count, std::vector<double>* h) { block_dots(basis(), count, h); }
    double norm_w() {
        C10_CUDA_CHECK(cudaMemcpyAsync(column(m_), w(), 8 * n_, cudaMemcpyDeviceToDevice, stream_));
        std::vector<double> h;
        block_dots(column(m_), 1, &h);
        return std::sqrt(h[0]);
    }
    void subtract(const std::vector<double>& h, int count) {
        C10_CUDA_CHECK(cudaMemcpyAsync(hp(), h.data(), 8 * count, cudaMemcpyHostToDevice, stream_));
        subtract_kernel<<<blocks_for(n_, 256), 256, 0, stream_>>>(basis(), hp(), n_, count, w());
        check_launch();
    }
    void scale_w_into(int target, double factor) {
        scale_kernel<<<blocks_for(n_, 256), 256, 0, stream_>>>(w(), factor, n_, column(target));
        check_launch();
    }
    void combine(const std::vector<double>& S, int m, int l) {
        C10_CUDA_CHECK(cudaMemcpyAsync(sp(), S.data(), 8 * m * l, cudaMemcpyHostToDevice, stream_));
        combine_kernel<<<blocks_for(n_, 256), 256, 0, stream_>>>(basis(), sp(), n_, m, l, scratch_.data_ptr<double>());
        check_launch();
    }
    void keep(int kept, int from) {
        C10_CUDA_CHECK(cudaMemcpyAsync(basis(), scratch_.data_ptr<double>(), 8 * n_ * kept, cudaMemcpyDeviceToDevice,
                                       stream_));
        C10_CUDA_CHECK(cudaMemcpyAsync(column(kept), column(from), 8 * n_, cudaMemcpyDeviceToDevice, stream_));
    }
    void result(int count, std::vector<double>* out) {
        out->resize(static_cast<size_t>(count) * n_);
        C10_CUDA_CHECK(cudaMemcpyAsync(out->data(), scratch_.data_ptr<double>(), 8 * count * n_,
                                       cudaMemcpyDeviceToHost, stream_));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

private:
    double* basis() { return basis_.data_ptr<double>(); }
    double* column(int c) { return basis() + static_cast<int64_t>(c) * n_; }
    double* w() { return w_.data_ptr<double>(); }
    double* hp() { return small_.data_ptr<double>(); }
    double* sp() { return small_.data_ptr<double>() + 2 * (m_ + 1); }
    void block_dots(const double* V, int count, std::vector<double>* h) {
        block_dots_kernel<<<static_cast<int>(blocks_), kReduceThreads, 0, stream_>>>(V, w(), n_, count,
                                                                                    partial_.data_ptr<double>());
        check_launch();
        sum_partials_kernel<<<1, 64, 0, stream_>>>(partial_.data_ptr<double>(), blocks_, count, hp());
        check_launch();
        h->resize(static_cast<size_t>(count));
        C10_CUDA_CHECK(cudaMemcpyAsync(h->data(), hp(), 8 * count, cudaMemcpyDeviceToHost, stream_));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    int64_t n_;
    int m_;
    int64_t blocks_;
    cudaStream_t stream_;
    torch::Tensor ptr_, col_, val_, basis_, scratch_, w_, partial_, small_;
};

}  // namespace

void angular_index_search(c10::DeviceIndex device, const AngularIndexView& index, const float* X, int64_t n, int64_t d,
                          int64_t k, int64_t search_k, int32_t* idx, float* dist, std::vector<int64_t>* host_rows) {
    TORCH_CHECK(k >= 1 && k <= kMaxK && n >= 1 && d >= 1, "the index search needs 1 <= k <= 64");
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    PlanReport& report = last_plan();
    report.index_query_batches = report.index_host_rows = 0;
    host_rows->clear();
    // the heap of a query: twice the candidates of its leaves at most (each split pushes two), within 4096 places
    const int capacity = static_cast<int>(std::min<int64_t>(4096, std::max<int64_t>(1024, search_k + 256)));
    const int64_t node_array = index.node_count * index.node_bytes;
    auto need = [&](int64_t q) {
        return std::vector<int64_t>{node_array, static_cast<int64_t>(index.roots.size()) * 4, q * d * 4,
                                    q * capacity * 4, q * capacity * 4, q * k * 8, q * 4};
    };
    const int64_t least = std::min<int64_t>(n, kKnnThreads);
    tnx_pt::memory::require_blocks_room("the search of the angular Annoy index", need(least), device,
                                        " (the node array of the index does not split)");
    const int64_t bound = batch_bound();
    int64_t queries = std::min<int64_t>(n, bound > 0 ? std::max(least, bound) : n);
    if (!fits(need(queries), device)) {
        int64_t low = least, high = queries;
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(need(mid), device)) low = mid; else high = mid - 1;
        }
        queries = low;
    }
    const auto options = torch::TensorOptions().device(torch::kCUDA, device);
    torch::Tensor nodes = torch::empty({std::max<int64_t>(1, node_array)}, options.dtype(torch::kUInt8));
    torch::Tensor roots = torch::empty({static_cast<int64_t>(index.roots.size())}, options.dtype(torch::kInt32));
    C10_CUDA_CHECK(cudaMemcpyAsync(nodes.data_ptr<uint8_t>(), index.nodes, node_array, cudaMemcpyHostToDevice, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(roots.data_ptr<int32_t>(), index.roots.data(), 4 * index.roots.size(),
                                   cudaMemcpyHostToDevice, stream));
    torch::Tensor rows = torch::empty({queries * d}, options.dtype(torch::kFloat32));
    torch::Tensor heap_priority = torch::empty({queries * capacity}, options.dtype(torch::kFloat32));
    torch::Tensor heap_node = torch::empty({queries * capacity}, options.dtype(torch::kInt32));
    torch::Tensor out_raw = torch::empty({queries * k}, options.dtype(torch::kFloat32));
    torch::Tensor out_id = torch::empty({queries * k}, options.dtype(torch::kInt32));
    torch::Tensor overflow = torch::empty({queries}, options.dtype(torch::kInt32));
    std::vector<float> host_raw(static_cast<size_t>(queries * k));
    std::vector<int32_t> host_id(static_cast<size_t>(queries * k)), host_overflow(static_cast<size_t>(queries));
    for (int64_t q0 = 0; q0 < n; q0 += queries) {
        tnx_traj::throw_if_stopped();
        const int64_t qc = std::min(queries, n - q0);
        ++report.index_query_batches;
        C10_CUDA_CHECK(cudaMemcpyAsync(rows.data_ptr<float>(), X + q0 * d, sizeof(float) * qc * d,
                                       cudaMemcpyHostToDevice, stream));
        angular_index_kernel<<<blocks_for(qc, kKnnThreads), kKnnThreads, 0, stream>>>(
            nodes.data_ptr<uint8_t>(), index.node_bytes, index.items, index.leaf_capacity, roots.data_ptr<int32_t>(),
            static_cast<int>(index.roots.size()), rows.data_ptr<float>(), qc, static_cast<int>(d), static_cast<int>(k),
            search_k, heap_priority.data_ptr<float>(), heap_node.data_ptr<int32_t>(), capacity,
            out_raw.data_ptr<float>(), out_id.data_ptr<int32_t>(), overflow.data_ptr<int32_t>());
        check_launch();
        C10_CUDA_CHECK(cudaMemcpyAsync(host_raw.data(), out_raw.data_ptr<float>(), sizeof(float) * qc * k,
                                       cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(host_id.data(), out_id.data_ptr<int32_t>(), sizeof(int32_t) * qc * k,
                                       cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(host_overflow.data(), overflow.data_ptr<int32_t>(), sizeof(int32_t) * qc,
                                       cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int64_t r = 0; r < qc; ++r) {
            if (host_overflow[static_cast<size_t>(r)] != 0 || host_id[static_cast<size_t>(r * k + k - 1)] == INT32_MAX) {
                host_rows->push_back(q0 + r);
                continue;
            }
            for (int64_t j = 0; j < k; ++j) {
                idx[(q0 + r) * k + j] = host_id[static_cast<size_t>(r * k + j)];
                dist[(q0 + r) * k + j] = std::sqrt(std::max(host_raw[static_cast<size_t>(r * k + j)], 0.0f));
            }
        }
    }
    report.index_host_rows = static_cast<int64_t>(host_rows->size());
}

bool largest_eigenvectors(c10::DeviceIndex device, const int64_t* row_ptr, const int32_t* col, const double* val,
                          int64_t n, int basis, double tolerance, int max_restarts, std::vector<double>* vectors,
                          std::vector<double>* values) {
    constexpr int kWanted = 3;
    const int m = static_cast<int>(std::min<int64_t>(basis, n));
    if (m <= kWanted) return false;
    const c10::cuda::CUDAGuard guard(device);
    // (the same arithmetic on the host when the device cannot hold the method: the same bits; the test hook
    // umap_cuda_spectral=host takes that form on any device)
    const char* form = tenex_hooks::get("umap_cuda_spectral");
    if (form != nullptr && std::strcmp(form, "host") != 0 && std::strcmp(form, "device") != 0)
        throw std::invalid_argument("the hook umap_cuda_spectral must be host or device");
    const bool host = form != nullptr && std::strcmp(form, "host") == 0;
    last_plan().spectral_on_device = !host && fits(DeviceLanczos::need(n, row_ptr[n], m), device);
    if (!last_plan().spectral_on_device)
        return tnx_traj::mcells::lanczos::largest_eigenpairs_host(row_ptr, col, val, n, m, kWanted, tolerance,
                                                                  max_restarts, tnx_traj::host_call_threads(),
                                                                  vectors, values);
    DeviceLanczos ops(device, row_ptr, col, val, n, m);
    return tnx_traj::mcells::lanczos::largest_eigenpairs(ops, n, m, kWanted, tolerance, max_restarts, vectors, values);
}

namespace {

// The colors of the directed edges of the layout (greedy, in edge order: the least color that neither end has),
// so that the edges of a color move distinct points; the edges in color order and the start of each color.
void color_edges(int64_t n, const std::vector<int32_t>& head, const std::vector<int32_t>& tail,
                  std::vector<int64_t>* order, std::vector<int64_t>* starts) {
    const int64_t m = static_cast<int64_t>(head.size());
    std::vector<std::vector<uint64_t>> used(static_cast<size_t>(n));
    std::vector<int32_t> color(static_cast<size_t>(m));
    int32_t colors = 0;
    for (int64_t e = 0; e < m; ++e) {
        auto& a = used[static_cast<size_t>(head[static_cast<size_t>(e)])];
        auto& b = used[static_cast<size_t>(tail[static_cast<size_t>(e)])];
        int32_t c = 0;
        for (size_t w = 0;; ++w) {
            const uint64_t taken = (w < a.size() ? a[w] : 0) | (w < b.size() ? b[w] : 0);
            if (~taken != 0) {
                c = static_cast<int32_t>(w * 64 + static_cast<size_t>(tnx_wide::count_trailing_zeros64(~taken)));
                break;
            }
        }
        color[static_cast<size_t>(e)] = c;
        colors = std::max(colors, c + 1);
        const size_t word = static_cast<size_t>(c) / 64;
        if (a.size() <= word) a.resize(word + 1, 0);
        if (b.size() <= word) b.resize(word + 1, 0);
        a[word] |= uint64_t{1} << (c % 64);
        b[word] |= uint64_t{1} << (c % 64);
    }
    starts->assign(static_cast<size_t>(colors) + 1, 0);
    for (int64_t e = 0; e < m; ++e) ++(*starts)[static_cast<size_t>(color[static_cast<size_t>(e)]) + 1];
    for (int32_t c = 0; c < colors; ++c) (*starts)[static_cast<size_t>(c) + 1] += (*starts)[static_cast<size_t>(c)];
    std::vector<int64_t> fill(starts->begin(), starts->end() - 1);
    order->resize(static_cast<size_t>(m));
    for (int64_t e = 0; e < m; ++e) (*order)[static_cast<size_t>(fill[static_cast<size_t>(color[static_cast<size_t>(e)])]++)] = e;
}

Curve curve_of(const LayoutSchedule& schedule) {
    Curve c;
    c.a = static_cast<float>(schedule.a);
    c.b = static_cast<float>(schedule.b);
    c.attract = static_cast<float>((-2.0 * static_cast<double>(c.a)) * static_cast<double>(c.b));
    c.repulse = static_cast<double>(static_cast<float>(2.0 * static_cast<double>(c.b)));
    return c;
}

}  // namespace

void optimize_layout(c10::DeviceIndex device, float* coords, int64_t n, const std::vector<int32_t>& head,
                     const std::vector<int32_t>& tail, const std::vector<float>& period,
                     const LayoutSchedule& schedule) {
    TORCH_CHECK(n >= 1 && n <= 4294967295LL && head.size() == tail.size() && head.size() == period.size(),
                "invalid layout inputs");
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    const auto options = torch::TensorOptions().device(torch::kCUDA, device);
    std::vector<int64_t> order, starts;
    color_edges(n, head, tail, &order, &starts);
    const int64_t m = static_cast<int64_t>(order.size());
    const int64_t colors = static_cast<int64_t>(starts.size()) - 1;
    // the edges in color order: head, tail, period, and the two sampling counters
    std::vector<int32_t> h(static_cast<size_t>(m)), t(static_cast<size_t>(m));
    std::vector<float> p(static_cast<size_t>(m)), next(static_cast<size_t>(m)), next_negative(static_cast<size_t>(m));
    const float negative_scale = static_cast<float>(1.0 / static_cast<double>(schedule.negative_sample_rate));
    for (int64_t i = 0; i < m; ++i) {
        const int64_t e = order[static_cast<size_t>(i)];
        h[static_cast<size_t>(i)] = head[static_cast<size_t>(e)];
        t[static_cast<size_t>(i)] = tail[static_cast<size_t>(e)];
        p[static_cast<size_t>(i)] = period[static_cast<size_t>(e)];
        next[static_cast<size_t>(i)] = p[static_cast<size_t>(i)];
        next_negative[static_cast<size_t>(i)] = p[static_cast<size_t>(i)] * negative_scale;
    }
    // the plan: every edge resident, else the edges of a color in chunks (their counters copied back)
    const std::vector<int64_t> held = {2 * n * 4, 2 * n * 4};
    auto need = [&](int64_t edges) {
        std::vector<int64_t> blocks(held);
        for (int i = 0; i < 5; ++i) blocks.push_back(std::max<int64_t>(1, edges) * 4);
        return blocks;
    };
    tnx_pt::memory::require_blocks_room("the layout of the UMAP step", need(1), device);
    const int64_t bound = batch_bound();
    int64_t chunk = m;
    if (bound > 0 || !fits(need(m), device)) {
        int64_t low = 1, high = std::max<int64_t>(1, m);
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(need(mid), device)) low = mid; else high = mid - 1;
        }
        chunk = bound > 0 ? std::min(low, bound) : low;
    }
    const bool resident = chunk >= m;
    torch::Tensor Y = torch::empty({2 * n}, options.dtype(torch::kFloat32));
    torch::Tensor snapshot = torch::empty({2 * n}, options.dtype(torch::kFloat32));
    const int64_t slots = std::max<int64_t>(1, std::min(chunk, m));
    torch::Tensor dh = torch::empty({slots}, options.dtype(torch::kInt32)), dt = torch::empty({slots}, options.dtype(torch::kInt32));
    torch::Tensor dp = torch::empty({slots}, options.dtype(torch::kFloat32)), dn = torch::empty({slots}, options.dtype(torch::kFloat32));
    torch::Tensor dq = torch::empty({slots}, options.dtype(torch::kFloat32));
    C10_CUDA_CHECK(cudaMemcpyAsync(Y.data_ptr<float>(), coords, 8 * n, cudaMemcpyHostToDevice, stream));
    auto upload = [&](int64_t e0, int64_t count) {
        C10_CUDA_CHECK(cudaMemcpyAsync(dh.data_ptr<int32_t>(), h.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dt.data_ptr<int32_t>(), t.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dp.data_ptr<float>(), p.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dn.data_ptr<float>(), next.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dq.data_ptr<float>(), next_negative.data() + e0, 4 * count, cudaMemcpyHostToDevice,
                                       stream));
    };
    if (resident && m > 0) upload(0, m);
    int64_t pieces = 0;
    const Curve c = curve_of(schedule);
    const double initial = schedule.alpha;
    float alpha = static_cast<float>(initial);
    const float epochs32 = static_cast<float>(schedule.n_epochs);
    for (int64_t epoch = 0; epoch < schedule.n_epochs; ++epoch) {
        tnx_traj::throw_if_stopped();
        const float epoch32 = static_cast<float>(epoch);
        C10_CUDA_CHECK(cudaMemcpyAsync(snapshot.data_ptr<float>(), Y.data_ptr<float>(), 8 * n, cudaMemcpyDeviceToDevice,
                                       stream));
        for (int64_t color = 0; color < colors; ++color) {
            const int64_t c0 = starts[static_cast<size_t>(color)], c1 = starts[static_cast<size_t>(color) + 1];
            for (int64_t e0 = c0; e0 < c1; e0 += chunk) {
                const int64_t count = std::min(chunk, c1 - e0);
                const int64_t offset = resident ? e0 : 0;
                if (!resident) upload(e0, count);
                layout_round_kernel<<<blocks_for(count, kNodeThreads), kNodeThreads, 0, stream>>>(
                    Y.data_ptr<float>(), snapshot.data_ptr<float>(), dh.data_ptr<int32_t>() + offset,
                    dt.data_ptr<int32_t>() + offset, dp.data_ptr<float>() + offset, dn.data_ptr<float>() + offset,
                    dq.data_ptr<float>() + offset, count, e0, epoch32, alpha, c, static_cast<uint32_t>(n),
                    schedule.seed, epoch, negative_scale);
                check_launch();
                if (!resident) {
                    C10_CUDA_CHECK(cudaMemcpyAsync(next.data() + e0, dn.data_ptr<float>(), 4 * count,
                                                   cudaMemcpyDeviceToHost, stream));
                    C10_CUDA_CHECK(cudaMemcpyAsync(next_negative.data() + e0, dq.data_ptr<float>(), 4 * count,
                                                   cudaMemcpyDeviceToHost, stream));
                    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (epoch == 0) ++pieces;
                }
            }
        }
        alpha = static_cast<float>(initial * (1.0 - static_cast<double>(epoch32 / epochs32)));
    }
    last_plan().layout_node_batches = resident ? 1 : pieces;
    C10_CUDA_CHECK(cudaMemcpyAsync(coords, Y.data_ptr<float>(), 8 * n, cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void optimize_placement(c10::DeviceIndex device, float* coords, int64_t n, const float* fixed, int64_t n_fixed,
                        const std::vector<int64_t>& row_ptr, const std::vector<int32_t>& tail,
                        const std::vector<float>& period, const LayoutSchedule& schedule) {
    TORCH_CHECK(n >= 1 && n_fixed >= 1 && n_fixed <= 4294967295LL && static_cast<int64_t>(row_ptr.size()) == n + 1,
                "invalid placement inputs");
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    const auto options = torch::TensorOptions().device(torch::kCUDA, device);
    const int64_t m = row_ptr[static_cast<size_t>(n)];
    const float negative_scale = static_cast<float>(1.0 / static_cast<double>(schedule.negative_sample_rate));
    std::vector<float> next(period), next_negative(period.size());
    for (size_t e = 0; e < period.size(); ++e) next_negative[e] = period[e] * negative_scale;
    const std::vector<int64_t> held = {2 * n * 4, 2 * n_fixed * 4, (n + 1) * 8};
    auto need = [&](int64_t edges) {
        std::vector<int64_t> blocks(held);
        for (int i = 0; i < 4; ++i) blocks.push_back(std::max<int64_t>(1, edges) * 4);
        return blocks;
    };
    int64_t largest_row = 1;
    for (int64_t v = 0; v < n; ++v)
        largest_row = std::max(largest_row, row_ptr[static_cast<size_t>(v + 1)] - row_ptr[static_cast<size_t>(v)]);
    tnx_pt::memory::require_blocks_room("the placement of the UMAP step", need(largest_row), device);
    const int64_t bound = batch_bound();
    std::vector<int64_t> batch_starts = {0};
    int64_t edge_room = m;
    if (bound > 0 || !fits(need(m), device)) {
        int64_t low = largest_row, high = std::max<int64_t>(largest_row, m);
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(need(mid), device)) low = mid; else high = mid - 1;
        }
        edge_room = low;
        for (int64_t v = 0; v < n;) {
            int64_t end = v + 1;
            while (end < n && row_ptr[static_cast<size_t>(end + 1)] - row_ptr[static_cast<size_t>(v)] <= edge_room &&
                   (bound <= 0 || end - v < bound))
                ++end;
            batch_starts.push_back(end);
            v = end;
        }
    } else {
        batch_starts.push_back(n);
    }
    const int64_t batches = static_cast<int64_t>(batch_starts.size()) - 1;
    const bool resident = batches == 1;
    const int64_t slots = std::max<int64_t>(1, resident ? m : edge_room);
    torch::Tensor H = torch::empty({2 * n}, options.dtype(torch::kFloat32));
    torch::Tensor Z = torch::empty({2 * n_fixed}, options.dtype(torch::kFloat32));
    torch::Tensor ptr = torch::empty({n + 1}, options.dtype(torch::kInt64));
    torch::Tensor dt = torch::empty({slots}, options.dtype(torch::kInt32));
    torch::Tensor dp = torch::empty({slots}, options.dtype(torch::kFloat32)), dn = torch::empty({slots}, options.dtype(torch::kFloat32));
    torch::Tensor dq = torch::empty({slots}, options.dtype(torch::kFloat32));
    C10_CUDA_CHECK(cudaMemcpyAsync(H.data_ptr<float>(), coords, 8 * n, cudaMemcpyHostToDevice, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(Z.data_ptr<float>(), fixed, 8 * n_fixed, cudaMemcpyHostToDevice, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(ptr.data_ptr<int64_t>(), row_ptr.data(), 8 * (n + 1), cudaMemcpyHostToDevice, stream));
    auto upload = [&](int64_t e0, int64_t count) {
        if (count <= 0) return;
        C10_CUDA_CHECK(cudaMemcpyAsync(dt.data_ptr<int32_t>(), tail.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dp.data_ptr<float>(), period.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dn.data_ptr<float>(), next.data() + e0, 4 * count, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(dq.data_ptr<float>(), next_negative.data() + e0, 4 * count, cudaMemcpyHostToDevice,
                                       stream));
    };
    if (resident) upload(0, m);
    const Curve c = curve_of(schedule);
    const double initial = schedule.alpha;
    float alpha = static_cast<float>(initial);
    const float epochs32 = static_cast<float>(schedule.n_epochs);
    for (int64_t epoch = 0; epoch < schedule.n_epochs; ++epoch) {
        tnx_traj::throw_if_stopped();
        const float epoch32 = static_cast<float>(epoch);
        for (int64_t batch = 0; batch < batches; ++batch) {
            const int64_t v0 = batch_starts[static_cast<size_t>(batch)], v1 = batch_starts[static_cast<size_t>(batch) + 1];
            const int64_t e0 = row_ptr[static_cast<size_t>(v0)], e1 = row_ptr[static_cast<size_t>(v1)];
            if (!resident) upload(e0, e1 - e0);
            placement_kernel<<<blocks_for(v1 - v0, kNodeThreads), kNodeThreads, 0, stream>>>(
                H.data_ptr<float>(), Z.data_ptr<float>(), ptr.data_ptr<int64_t>(), v0, v1, resident ? 0 : e0,
                dt.data_ptr<int32_t>(), dp.data_ptr<float>(), dn.data_ptr<float>(), dq.data_ptr<float>(), epoch32,
                alpha, c, static_cast<uint32_t>(n_fixed), schedule.seed, epoch, negative_scale);
            check_launch();
            if (!resident && e1 > e0) {
                C10_CUDA_CHECK(cudaMemcpyAsync(next.data() + e0, dn.data_ptr<float>(), 4 * (e1 - e0),
                                               cudaMemcpyDeviceToHost, stream));
                C10_CUDA_CHECK(cudaMemcpyAsync(next_negative.data() + e0, dq.data_ptr<float>(), 4 * (e1 - e0),
                                               cudaMemcpyDeviceToHost, stream));
                C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        alpha = static_cast<float>(initial * (1.0 - static_cast<double>(epoch32 / epochs32)));
    }
    last_plan().placement_batches = batches;
    C10_CUDA_CHECK(cudaMemcpyAsync(coords, H.data_ptr<float>(), 8 * n, cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// (the kernels of this module, whose stack growth and code the plans of the pseudotime extension count)
TENEX_KERNEL_STACK_MODULE(angular_topk_kernel);

}  // namespace tnx_pt::mcells_cuda
