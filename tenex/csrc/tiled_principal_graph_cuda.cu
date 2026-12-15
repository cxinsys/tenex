// Tiled approximate SimplePPT core: the CUDA engine (see tiled_principal_graph.h). The
// kernels evaluate the arithmetic of tiled_principal_graph_core.h in the order of the sum
// convention, so they give the bits of the CPU engine. Memory on the device: the N x D
// cells, O(N) per-cell values and sort buffers, O(K D) for the centers, the sums and the
// spanning tree, and one tile of partial sums (tile chunks x K x (D + 1) values).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tiled_principal_graph.h"
#include "pseudotime_memory.h"
#include "stage_plan_report.h"
#include "tiled_principal_graph_core.h"
#include "kernel_code.h"

namespace tnx_pt::tiled_graph {
namespace {

constexpr int kThreads = 256;
// Centers or edges staged in shared memory per block: 16 KiB of coordinates.
constexpr int kStagedValues = 2048;

void check_launch() { C10_CUDA_KERNEL_LAUNCH_CHECK(); }

// Coordinates of a cell or a center: in registers for dimensions 2 and 3, else read in place.
template <int Dims>
struct CellPoint {
    double value[Dims > 0 ? Dims : 1];
    const double* source;
    __device__ void load(const double* x, int64_t i, int64_t d) {
        source = x + i * d;
        if (Dims > 0)
            for (int t = 0; t < Dims; ++t) value[t] = source[t];
    }
    __device__ const double* data() const { return Dims > 0 ? value : source; }
};

// The dimension as a compile-time constant where the kernel is specialized, so that the
// coordinate loops unroll and the coordinates stay in registers.
template <int Dims>
__device__ __forceinline__ int64_t dims(int64_t d) { return Dims > 0 ? Dims : d; }

__global__ void count_kernel(const int* __restrict__ assignment, int64_t n,
                             int* __restrict__ counts) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(counts + assignment[i], 1);
}

__global__ void iota_kernel(int* __restrict__ values, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) values[i] = static_cast<int>(i);
}

// Member coordinate sums of every center: the members in cell order (stable sort by
// center), chunk sums from +0 added to the total in chunk order.
__global__ void member_sum_kernel(const double* __restrict__ x, int64_t d,
                                  const int* __restrict__ sorted_cells,
                                  const int* __restrict__ offsets, const int* __restrict__ counts,
                                  int64_t k, double* __restrict__ sums) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= k) return;
    double* total = sums + j * (d + 1);                  // d sums, then the count (exact)
    for (int64_t t = 0; t < d; ++t) total[t] = 0.0;
    total[d] = static_cast<double>(counts[j]);
    const int begin = offsets[j], end = begin + counts[j];
    if (begin == end) return;
    constexpr int kMaxLocal = 8;
    double local[kMaxLocal];
    for (int64_t t0 = 0; t0 < d; t0 += kMaxLocal) {
        const int64_t width = d - t0 < kMaxLocal ? d - t0 : kMaxLocal;
        int64_t chunk = -1;
        for (int64_t t = 0; t < width; ++t) local[t] = 0.0;
        for (int m = begin; m < end; ++m) {
            const int64_t i = sorted_cells[m];
            const int64_t c = i / kChunkCells;
            if (c != chunk) {
                if (chunk >= 0)
                    for (int64_t t = 0; t < width; ++t) {
                        total[t0 + t] = total[t0 + t] + local[t];
                        local[t] = 0.0;
                    }
                chunk = c;
            }
            for (int64_t t = 0; t < width; ++t) local[t] = local[t] + x[i * d + t0 + t];
        }
        for (int64_t t = 0; t < width; ++t) total[t0 + t] = total[t0 + t] + local[t];
    }
}

// Per cell: minimum squared distance m, normalizer Z and the objective term.
template <int Dims>
__global__ void normalizer_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                                  const double* __restrict__ centers, int64_t k, double sigma,
                                  double* __restrict__ minimum, double* __restrict__ normalizer,
                                  double* __restrict__ term) {
    extern __shared__ double staged[];
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    CellPoint<Dims> cell;
    if (i < n) cell.load(x, i, d);
    const int64_t per_stage = kStagedValues / d;
    double m = CUDART_INF;
    if (per_stage == 0) {
        // One center does not fit the stage (d above kStagedValues): read the centers in
        // place, with the same arithmetic.
        if (i >= n) return;
        for (int64_t j = 0; j < k; ++j) {
            const double value = squared_distance(cell.data(), centers + j * d, dims<Dims>(d));
            m = value < m ? value : m;
        }
        double z = 0.0;
        for (int64_t j = 0; j < k; ++j) {
            const double w =
                soft_weight(squared_distance(cell.data(), centers + j * d, dims<Dims>(d)), m, sigma);
            if (w != 0.0) z = z + w;
        }
        minimum[i] = m;
        normalizer[i] = z;
        term[i] = soft_objective_term(z, m, sigma);
        return;
    }
    for (int64_t j0 = 0; j0 < k; j0 += per_stage) {
        const int64_t j1 = j0 + per_stage < k ? j0 + per_stage : k;
        __syncthreads();
        for (int64_t e = threadIdx.x; e < (j1 - j0) * d; e += blockDim.x)
            staged[e] = centers[j0 * d + e];
        __syncthreads();
        if (i < n)
            for (int64_t j = j0; j < j1; ++j) {
                const double value = squared_distance(cell.data(), staged + (j - j0) * d, dims<Dims>(d));
                m = value < m ? value : m;
            }
    }
    double z = 0.0;
    for (int64_t j0 = 0; j0 < k; j0 += per_stage) {
        const int64_t j1 = j0 + per_stage < k ? j0 + per_stage : k;
        __syncthreads();
        for (int64_t e = threadIdx.x; e < (j1 - j0) * d; e += blockDim.x)
            staged[e] = centers[j0 * d + e];
        __syncthreads();
        if (i < n)
            for (int64_t j = j0; j < j1; ++j) {
                const double w = soft_weight(
                    squared_distance(cell.data(), staged + (j - j0) * d, dims<Dims>(d)), m, sigma);
                if (w != 0.0) z = z + w;
            }
    }
    if (i < n) {
        minimum[i] = m;
        normalizer[i] = z;
        term[i] = soft_objective_term(z, m, sigma);
    }
}

// Chunk sums of per-cell terms (cell order from +0).
__global__ void chunk_sum_kernel(const double* __restrict__ term, int64_t n,
                                 double* __restrict__ chunk_sums, int64_t chunks) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    const int64_t begin = c * kChunkCells;
    const int64_t end = begin + kChunkCells < n ? begin + kChunkCells : n;
    double sum = 0.0;
    for (int64_t i = begin; i < end; ++i) sum = sum + term[i];
    chunk_sums[c] = sum;
}

// Per chunk of cells, 1 when the normalizer of a cell of the chunk differs from `value`, else 0.
__global__ void normalizer_differs_kernel(const double* __restrict__ normalizer, int64_t n, double value,
                                          double* __restrict__ chunk_flags, int64_t chunks) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    const int64_t begin = c * kChunkCells;
    const int64_t end = begin + kChunkCells < n ? begin + kChunkCells : n;
    double differs = 0.0;
    for (int64_t i = begin; i < end; ++i)
        if (normalizer[i] != value) differs = 1.0;
    chunk_flags[c] = differs;
}

// ---------------------------------------------------------------------------------------
// Spatial order. The cells (once) and the centers (each call) are ordered along a Morton curve
// of their first two coordinates, so that the 32 cells of a warp, and the 32 centers of a
// bucket, lie close together. The order decides only which threads work together and which
// groups the bounds of tiled_principal_graph_core.h prune; every result keeps its arithmetic
// and its order of summation (a sum runs in cell or center index order and skips only terms
// that are exactly zero), so the bits do not depend on it.

constexpr int kBucket = 32;   // centers in a bucket = threads in a warp

__device__ __forceinline__ double warp_max(double value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value = fmax(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
}

__global__ void morton_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                              const double* __restrict__ box, unsigned* __restrict__ keys) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = morton_key(x + i * d, box, box + d, d);
}

// Bounding box (lo, hi per coordinate) of the cells of every warp of the cell order.
__global__ void warp_box_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                                const int* __restrict__ order, double* __restrict__ boxes) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp = t >> 5;
    const int lane = threadIdx.x & 31;
    const bool active = t < n;
    const int64_t i = active ? order[t] : 0;
    for (int64_t c = 0; c < d; ++c) {
        double lo = active ? x[i * d + c] : CUDART_INF;
        double hi = active ? x[i * d + c] : -CUDART_INF;
        for (int offset = 16; offset > 0; offset >>= 1) {
            lo = fmin(lo, __shfl_xor_sync(0xffffffffu, lo, offset));
            hi = fmax(hi, __shfl_xor_sync(0xffffffffu, hi, offset));
        }
        if (lane == 0 && warp * 32 < n) {
            boxes[warp * 2 * d + c] = lo;
            boxes[warp * 2 * d + d + c] = hi;
        }
    }
}

// The centers in spatial order (CenterLayout on the host): coordinates, center indices, keys
// and the bounding boxes of the buckets of 32.
struct SortedCenters {
    const double* coords;    // K x d, spatial order
    const int* ids;          // center index of each slot
    const unsigned* keys;    // Morton keys, ascending
    const double* boxes;     // buckets x 2d
    const int* bucket_of;    // bucket of each center index
    int64_t k, buckets;
};

// Nearest center of every cell: the smallest (squared_distance, center index), as the scan
// of all centers in index order gives it (first minimum). The warps start from a hint (the
// previous nearest center) and the buckets around their position on the curve; a bucket is
// skipped when box_distance_bound shows that each of its centers is farther from each cell of
// the warp than the largest current minimum of the warp, so that none can be the minimum or
// tie with it.
template <int Dims>
__global__ void nearest_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                               const int* __restrict__ order, const unsigned* __restrict__ cell_keys,
                               const double* __restrict__ warp_boxes,
                               const double* __restrict__ centers, SortedCenters sc,
                               const int* __restrict__ hint, int* __restrict__ nearest,
                               double* __restrict__ minimum) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp = t >> 5;
    const int lane = threadIdx.x & 31;
    if (warp * 32 >= n) return;                                  // whole warp beyond the cells
    const bool active = t < n;
    const int64_t i = active ? order[t] : 0;
    CellPoint<Dims> cell;
    if (active) cell.load(x, i, d);
    double best = CUDART_INF;
    int arg = INT_MAX;
    auto consider = [&](const double* center, int j) {
        const double value = squared_distance(cell.data(), center, dims<Dims>(d));
        if (value < best || (value == best && j < arg)) {
            best = value;
            arg = j;
        }
    };
    auto visit = [&](int64_t b) {
        const int64_t s1 = (b + 1) * kBucket < sc.k ? (b + 1) * kBucket : sc.k;
        for (int64_t s = b * kBucket; s < s1; ++s)
            if (active) consider(sc.coords + s * d, sc.ids[s]);
    };
    if (active && hint != nullptr) {
        const int j = hint[i];
        if (j >= 0) consider(centers + static_cast<int64_t>(j) * d, j);
    }
    // The buckets around the position of the warp on the curve.
    const unsigned key = cell_keys[warp * 32];
    int64_t lo = 0, hi = sc.k;
    while (lo < hi) {
        const int64_t mid = (lo + hi) >> 1;
        if (sc.keys[mid] < key) lo = mid + 1; else hi = mid;
    }
    const int64_t home = (lo < sc.k ? lo : sc.k - 1) / kBucket;
    const int64_t first = home > 0 ? home - 1 : 0;
    const int64_t last = home + 1 < sc.buckets ? home + 1 : sc.buckets - 1;
    for (int64_t b = first; b <= last; ++b) visit(b);
    double limit = warp_max(active ? best : -CUDART_INF);
    const double* box = warp_boxes + warp * 2 * d;
    for (int64_t b0 = 0; b0 < sc.buckets; b0 += 32) {
        const int64_t b = b0 + lane;
        double bound = -1.0;
        bool candidate = false;
        if (b < sc.buckets && (b < first || b > last)) {
            bound = box_distance_bound(box, box + d, sc.boxes + b * 2 * d, sc.boxes + b * 2 * d + d, d);
            candidate = !(bound > limit);
        }
        unsigned mask = __ballot_sync(0xffffffffu, candidate);
        while (mask != 0u) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1u;
            if (__shfl_sync(0xffffffffu, bound, bit) > limit) continue;   // the same in every lane
            visit(b0 + bit);
            limit = warp_max(active ? best : -CUDART_INF);
        }
    }
    if (active) {
        nearest[i] = arg;
        if (minimum != nullptr) minimum[i] = best;
    }
}

// One Boruvka round of the spanning tree of the centers. For every center u it finds an edge
// to a center v of another component (weight squared_distance, zero weights are no edge),
// the smallest under the order of the edges by (weight, smaller index, larger index), which
// for a fixed u is the order by (weight, v), among the centers it visits. The threads take
// the centers in spatial order (a warp holds one bucket). The first launch (Home) visits the
// bucket of the warp and its two neighbors; the second visits the other buckets, split over
// `splits` warps for each bucket, and combine_splits_kernel takes the smallest result. Each component c keeps bound[c], the smallest weight found so far for an edge
// leaving it (atomicMin on the bits, which order nonnegative binary64 values like the
// values). A bucket is skipped when box_distance_bound shows that its centers are farther
// from every center u of the warp than min(the current minimum of u, bound[component of u]),
// or when it and the warp lie in one component. A skipped edge is thus heavier than an edge
// already found that leaves the same component, so it can neither be the smallest edge
// leaving that component nor tie with it; the center incident to that smallest edge visits
// it and reports it. The other centers report edges that leave their component, or none
// (best_target INT_MAX); the smallest per component is the same in every run.
template <int Dims, bool Home>
__global__ void component_nearest_kernel(SortedCenters sc, int64_t d,
                                         const int* __restrict__ comp_of_slot,
                                         const int* __restrict__ bucket_comp,
                                         unsigned long long* __restrict__ bound_bits,
                                         double* __restrict__ best_weight,
                                         int* __restrict__ best_target, int splits,
                                         double* __restrict__ split_weight,
                                         int* __restrict__ split_target) {
    // Home: one warp for each bucket. Otherwise `splits` warps for each bucket, warp `split`
    // visiting the groups of 32 buckets g with g % splits == split.
    const int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp_index = thread >> 5;
    const int64_t bucket = Home ? warp_index : warp_index / splits;
    const int split = Home ? 0 : static_cast<int>(warp_index % splits);
    const int lane = threadIdx.x & 31;
    const int64_t slot = bucket * 32 + lane;
    if (bucket >= sc.buckets) return;                            // whole warp beyond the centers
    const bool active = slot < sc.k;
    CellPoint<Dims> point;
    if (active) point.load(sc.coords, slot, d);
    const int mine = active ? comp_of_slot[slot] : -1;
    const int uniform = bucket_comp[bucket];
    const int u = active ? sc.ids[slot] : 0;
    double best = CUDART_INF;
    int arg = INT_MAX;
    if (!Home && active) {
        best = best_weight[u];
        arg = best_target[u];
    }
    auto visit = [&](int64_t b) {
        const int64_t s1 = (b + 1) * kBucket < sc.k ? (b + 1) * kBucket : sc.k;
        for (int64_t t = b * kBucket; t < s1; ++t) {
            if (!active || comp_of_slot[t] == mine) continue;
            const double w = squared_distance(point.data(), sc.coords + t * d, dims<Dims>(d));
            if (w == 0.0) continue;                              // equal points: no edge
            const int v = sc.ids[t];
            if (w < best || (w == best && v < arg)) {
                best = w;
                arg = v;
            }
        }
    };
    auto publish = [&]() {
        if (active && arg != INT_MAX)
            atomicMin(bound_bits + mine, static_cast<unsigned long long>(__double_as_longlong(best)));
    };
    const int64_t first = bucket > 0 ? bucket - 1 : 0;
    const int64_t last = bucket + 1 < sc.buckets ? bucket + 1 : sc.buckets - 1;
    if (Home) {
        for (int64_t b = first; b <= last; ++b) visit(b);
        publish();
        if (active) {
            best_weight[u] = best;
            best_target[u] = arg;
        }
        return;
    }
    auto limit_of = [&]() {
        double own = -CUDART_INF;
        if (active) {
            const unsigned long long bits = __ldcg(bound_bits + mine);
            const double component = bits == ~0ull ? CUDART_INF : __longlong_as_double(static_cast<long long>(bits));
            own = best < component ? best : component;
        }
        return warp_max(own);
    };
    double limit = limit_of();
    const double* box = sc.boxes + bucket * 2 * d;
    for (int64_t b0 = static_cast<int64_t>(split) * 32; b0 < sc.buckets; b0 += 32 * static_cast<int64_t>(splits)) {
        const int64_t b = b0 + lane;
        double bound = -1.0;
        bool candidate = false;
        if (b < sc.buckets && (b < first || b > last) && !(uniform >= 0 && bucket_comp[b] == uniform)) {
            bound = box_distance_bound(box, box + d, sc.boxes + b * 2 * d, sc.boxes + b * 2 * d + d, d);
            candidate = !(bound > limit);
        }
        unsigned mask = __ballot_sync(0xffffffffu, candidate);
        while (mask != 0u) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1u;
            if (__shfl_sync(0xffffffffu, bound, bit) > limit) continue;   // the same in every lane
            const double before = best;
            visit(b0 + bit);
            if (best < before) publish();
            limit = limit_of();
        }
    }
    if (active) {
        split_weight[static_cast<int64_t>(split) * sc.k + u] = best;
        split_target[static_cast<int64_t>(split) * sc.k + u] = arg;
    }
}

// The smallest (weight, target) of every center over the splits of the search.
__global__ void combine_splits_kernel(const double* __restrict__ split_weight,
                                      const int* __restrict__ split_target, int splits, int64_t k,
                                      double* __restrict__ best_weight, int* __restrict__ best_target) {
    const int64_t u = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= k) return;
    double best = CUDART_INF;
    int arg = INT_MAX;
    for (int s = 0; s < splits; ++s) {
        const int v = split_target[s * k + u];
        if (v == INT_MAX) continue;
        const double w = split_weight[s * k + u];
        if (w < best || (w == best && v < arg)) {
            best = w;
            arg = v;
        }
    }
    best_weight[u] = best;
    best_target[u] = arg;
}

// Normalizer Z and objective term of every cell from its minimum m: Z adds the soft weights
// in center index order and skips the zero weights. A bucket whose centers are all, by
// box_distance_bound and underflow_gap, too far from every cell of the warp for a nonzero
// weight is marked off (flags in shared memory, one bit per bucket and warp); its centers
// would add exactly nothing.
template <int Dims>
__global__ void zsum_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                            const int* __restrict__ order, const double* __restrict__ warp_boxes,
                            const double* __restrict__ minimum, const double* __restrict__ centers,
                            SortedCenters sc, double sigma, double gap,
                            double* __restrict__ normalizer, double* __restrict__ term) {
    extern __shared__ unsigned flags[];
    const int64_t words = (sc.buckets + 31) / 32;
    unsigned* mine = flags + (threadIdx.x >> 5) * words;
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp = t >> 5;
    const int lane = threadIdx.x & 31;
    if (warp * 32 >= n) return;
    const bool active = t < n;
    const int64_t i = active ? order[t] : 0;
    CellPoint<Dims> cell;
    if (active) cell.load(x, i, d);
    const double m = active ? minimum[i] : -CUDART_INF;
    const double top = warp_max(m);
    const double* box = warp_boxes + warp * 2 * d;
    for (int64_t w = 0; w < words; ++w) {
        const int64_t b = w * 32 + lane;
        bool candidate = false;
        if (b < sc.buckets) {
            const double bound = box_distance_bound(box, box + d, sc.boxes + b * 2 * d,
                                                    sc.boxes + b * 2 * d + d, d);
            candidate = !(bound - top > gap);
        }
        const unsigned bits = __ballot_sync(0xffffffffu, candidate);
        if (lane == 0) mine[w] = bits;
    }
    __syncwarp();
    // The weights of the next kAhead marked centers are computed independently (so that their
    // latencies overlap) and then added in center order.
    constexpr int kAhead = 4;
    double z = 0.0;
    int64_t next = 0;
    for (;;) {
        int64_t js[kAhead];
#pragma unroll
        for (int q = 0; q < kAhead; ++q) {
            while (next < sc.k) {
                const int b = sc.bucket_of[next];
                if ((mine[b >> 5] >> (b & 31)) & 1u) break;
                ++next;
            }
            js[q] = next < sc.k ? next++ : -1;
        }
        if (js[0] < 0) break;
        if (!active) continue;
        double w[kAhead];
#pragma unroll
        for (int q = 0; q < kAhead; ++q)
            w[q] = js[q] >= 0 ? soft_weight(squared_distance(cell.data(), centers + js[q] * d, dims<Dims>(d)), m, sigma)
                              : 0.0;
#pragma unroll
        for (int q = 0; q < kAhead; ++q)
            if (w[q] != 0.0) z = z + w[q];
    }
    if (active) {
        normalizer[i] = z;
        term[i] = soft_objective_term(z, m, sigma);
    }
}

// Partial responsibility sums of one chunk (blockIdx.y within the tile) for the centers of
// this block: partial[(chunk, j, 0)] = sum r, partial[(chunk, j, 1 + t)] = sum r x_t, the
// cells in order from +0. The threads take the centers in spatial order (a warp holds one
// bucket). The cells are staged in shared memory in groups of `group` cells; a cell whose
// weight is zero for every center of the bucket by box_distance_bound and underflow_gap is
// marked off for the warp and adds nothing, as its zero weight would not.
template <int Dims>
__global__ void soft_partial_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                                    SortedCenters sc, double sigma,
                                    const double* __restrict__ minimum,
                                    const double* __restrict__ normalizer, int64_t first_chunk,
                                    int64_t group, double gap, double* __restrict__ partial) {
    extern __shared__ double staged[];   // group x (d + 2): coordinates, m, Z; then the masks
    const int64_t chunk = first_chunk + blockIdx.y;
    const int64_t begin = chunk * kChunkCells;
    const int64_t end = begin + kChunkCells < n ? begin + kChunkCells : n;
    const int64_t width = d + 2;
    const int64_t words = (group + 31) / 32;
    unsigned* masks = reinterpret_cast<unsigned*>(staged + group * width) + (threadIdx.x >> 5) * words;
    const int lane = threadIdx.x & 31;
    const int64_t slot = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active = slot < sc.k;
    const int64_t bucket = slot / kBucket;
    const bool bucket_valid = bucket < sc.buckets;
    const double* box = sc.boxes + (bucket_valid ? bucket : 0) * 2 * d;
    const int64_t j = active ? sc.ids[slot] : 0;
    CellPoint<Dims> center;
    if (active) center.load(sc.coords, slot, d);
    constexpr int kMaxLocal = 8;
    // Coordinates in groups of kMaxLocal (one group for d <= 8); the sum of r with the first.
    for (int64_t t0 = 0; t0 < d; t0 += kMaxLocal) {
        const int64_t span = d - t0 < kMaxLocal ? d - t0 : kMaxLocal;
        double r_sum = 0.0;
        double local[kMaxLocal];
        for (int t = 0; t < kMaxLocal; ++t) local[t] = 0.0;
        for (int64_t g0 = begin; g0 < end; g0 += group) {
            const int64_t g1 = g0 + group < end ? g0 + group : end;
            __syncthreads();
            for (int64_t e = threadIdx.x; e < (g1 - g0) * d; e += blockDim.x) {
                const int64_t i = e / d, t = e % d;
                staged[i * width + t] = x[(g0 + i) * d + t];
            }
            for (int64_t i = threadIdx.x; i < g1 - g0; i += blockDim.x) {
                staged[i * width + d] = minimum[g0 + i];
                staged[i * width + d + 1] = normalizer[g0 + i];
            }
            __syncthreads();
            for (int64_t w = 0; w < (g1 - g0 + 31) / 32; ++w) {
                const int64_t i = w * 32 + lane;
                bool candidate = false;
                if (i < g1 - g0 && bucket_valid) {
                    const double* cell = staged + i * width;
                    const double bound = box_distance_bound(cell, cell, box, box + d, d);
                    candidate = !(bound - cell[d] > gap);
                }
                const unsigned bits = __ballot_sync(0xffffffffu, candidate);
                if (lane == 0) masks[w] = bits;
            }
            __syncwarp();
            if (!active) continue;
            // The weights of the next kAhead marked cells are computed independently and then
            // added in cell order.
            constexpr int kAhead = 4;
            int64_t next = 0;
            const int64_t count = g1 - g0;
            for (;;) {
                int64_t is[kAhead];
#pragma unroll
                for (int q = 0; q < kAhead; ++q) {
                    while (next < count && !((masks[next >> 5] >> (next & 31)) & 1u)) ++next;
                    is[q] = next < count ? next++ : -1;
                }
                if (is[0] < 0) break;
                double w[kAhead];
#pragma unroll
                for (int q = 0; q < kAhead; ++q) {
                    const double* cell = staged + (is[q] >= 0 ? is[q] : 0) * width;
                    w[q] = is[q] >= 0 ? soft_weight(squared_distance(cell, center.data(), dims<Dims>(d)),
                                                    cell[d], sigma)
                                      : 0.0;
                }
#pragma unroll
                for (int q = 0; q < kAhead; ++q) {
                    if (w[q] == 0.0) continue;
                    const double* cell = staged + is[q] * width;
                    const double r = w[q] / cell[d + 1];
                    r_sum = r_sum + r;
                    for (int64_t t = 0; t < span; ++t) local[t] = local[t] + r * cell[t0 + t];
                }
            }
        }
        if (!active) continue;
        double* out = partial + (static_cast<int64_t>(blockIdx.y) * sc.k + j) * (d + 1);
        if (t0 == 0) out[0] = r_sum;
        for (int64_t t = 0; t < span; ++t) out[1 + t0 + t] = local[t];
    }
}

// total[e] += partial[chunk][e] for the chunks of the tile in chunk order.
__global__ void fold_kernel(const double* __restrict__ partial, int64_t chunks, int64_t elements,
                            double* __restrict__ total) {
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= elements) return;
    double sum = total[e];
    for (int64_t c = 0; c < chunks; ++c) sum = sum + partial[c * elements + e];
    total[e] = sum;
}

// Closest edge of every cell: the smallest (squared distance, edge index), as the scan of all
// edges in index order gives it (first minimum). The edges are in buckets of 32 along the
// Morton curve of their midpoints; the box of a bucket holds every point that edge_projection
// can compute on its edges (the segment boxes widened by 2^-48 (|a| + |ab|) + 2^-1000 per
// coordinate, more than the rounding of a + t ab, at most 2^-51 (|a| + |ab|)). A bucket is
// skipped when box_distance_bound shows that each of its edges is farther from each cell of the
// warp than the largest current minimum of the warp, so none can be the minimum or tie with it.
struct SortedEdges {
    const double* table;      // E x (2d + 1): a, ab, len2, spatial order
    const int* ids;           // edge index of each slot
    const unsigned* keys;     // Morton keys, ascending
    const double* boxes;      // buckets x 2d
    int64_t e, buckets;
};

template <int Dims>
__global__ void nearest_edge_kernel(const double* __restrict__ x, int64_t n, int64_t d,
                                    const int* __restrict__ order, const unsigned* __restrict__ cell_keys,
                                    const double* __restrict__ warp_boxes, SortedEdges se,
                                    int64_t* __restrict__ best_edge, double* __restrict__ best_fraction,
                                    double* __restrict__ best_d2) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp = t >> 5;
    const int lane = threadIdx.x & 31;
    if (warp * 32 >= n) return;
    const bool active = t < n;
    const int64_t i = active ? order[t] : 0;
    CellPoint<Dims> cell;
    if (active) cell.load(x, i, d);
    const int64_t width = 2 * d + 1;
    double best = CUDART_INF, fraction = 0.0;
    int arg = INT_MAX;
    auto visit = [&](int64_t b) {
        const int64_t s1 = (b + 1) * kBucket < se.e ? (b + 1) * kBucket : se.e;
        for (int64_t s = b * kBucket; s < s1; ++s) {
            if (!active) continue;
            const double* edge = se.table + s * width;
            double f;
            const double value =
                edge_projection(cell.data(), edge, edge + d, edge[2 * d], dims<Dims>(d), &f);
            const int j = se.ids[s];
            if (value < best || (value == best && j < arg)) {
                best = value;
                arg = j;
                fraction = f;
            }
        }
    };
    const unsigned key = cell_keys[warp * 32];
    int64_t lo = 0, hi = se.e;
    while (lo < hi) {
        const int64_t mid = (lo + hi) >> 1;
        if (se.keys[mid] < key) lo = mid + 1; else hi = mid;
    }
    const int64_t home = (lo < se.e ? lo : se.e - 1) / kBucket;
    const int64_t first = home > 0 ? home - 1 : 0;
    const int64_t last = home + 1 < se.buckets ? home + 1 : se.buckets - 1;
    for (int64_t b = first; b <= last; ++b) visit(b);
    double limit = warp_max(active ? best : -CUDART_INF);
    const double* box = warp_boxes + warp * 2 * d;
    for (int64_t b0 = 0; b0 < se.buckets; b0 += 32) {
        const int64_t b = b0 + lane;
        double bound = -1.0;
        bool candidate = false;
        if (b < se.buckets && (b < first || b > last)) {
            bound = box_distance_bound(box, box + d, se.boxes + b * 2 * d, se.boxes + b * 2 * d + d, d);
            candidate = !(bound > limit);
        }
        unsigned mask = __ballot_sync(0xffffffffu, candidate);
        while (mask != 0u) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1u;
            if (__shfl_sync(0xffffffffu, bound, bit) > limit) continue;   // the same in every lane
            visit(b0 + bit);
            limit = warp_max(active ? best : -CUDART_INF);
        }
    }
    if (active) {
        best_edge[i] = arg;
        best_fraction[i] = fraction;
        best_d2[i] = best;
    }
}

int blocks_for(int64_t count) { return static_cast<int>((count + kThreads - 1) / kThreads); }

// The searches over the cells (one warp for 32 cells, of varying work) run in blocks of two
// warps: many small blocks spread the work evenly over the multiprocessors.
constexpr int kSmallThreads = 64;
int small_blocks(int64_t count) { return static_cast<int>((count + kSmallThreads - 1) / kSmallThreads); }

class CudaEngine final : public Engine {
public:
    CudaEngine(const torch::Tensor& x, int64_t k, double sigma, int64_t tile_cells)
        : x_(x), n_(x.size(0)), d_(x.size(1)), k_(k), sigma_(sigma) {
        TORCH_CHECK(n_ <= INT_MAX && k_ <= INT_MAX,
                    "the tiled path supports at most 2^31 - 1 cells and principal points");
        const auto doubles = x.options();
        const auto ints = x.options().dtype(torch::kInt32);
        chunks_ = (n_ + kChunkCells - 1) / kChunkCells;
        const int64_t row_bytes = k_ * (d_ + 1) * static_cast<int64_t>(sizeof(double));
        TORCH_CHECK(tile_cells <= 0 || std::min(tile_cells / kChunkCells, chunks_) <= 65535,
                    "tile_cells is too large (at most 65535 chunks)");
        key_bits_ = 1;
        while ((int64_t{1} << key_bits_) < k_) ++key_bits_;
        size_t sort_bytes = 0, scan_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, static_cast<int*>(nullptr),
                                        static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                        static_cast<int*>(nullptr), static_cast<int>(n_), 0, key_bits_);
        cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, static_cast<int*>(nullptr),
                                      static_cast<int*>(nullptr), static_cast<int>(k_));
        size_t order_sort_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, order_sort_bytes, static_cast<const unsigned*>(nullptr),
                                        static_cast<unsigned*>(nullptr), static_cast<const int*>(nullptr),
                                        static_cast<int*>(nullptr), static_cast<int>(n_), 0, 32);
        const int64_t buckets = (k_ + kBucket - 1) / kBucket;
        // What the engine allocates while a tile lives: the spatial order of the cells (their keys, sorted keys and
        // order, 12 bytes a cell, the temporary storage of that sort and the boxes of the warps), the nearest
        // centers (4 bytes a cell), the projection onto the edges (24 bytes a cell) and the tables of the centers,
        // of the spanning tree rounds and of the edges.
        const std::vector<int64_t> later{
            4 * n_, 4 * n_, 4 * n_, static_cast<int64_t>(order_sort_bytes),  // spatial order of the cells
            ((n_ + 31) / 32) * 2 * d_ * 8,                                    // boxes of the warps
            4 * n_,                                                           // nearest centers
            8 * n_, 8 * n_, 8 * n_,                                           // projection onto the edges
            (2 * k_ * d_ + buckets * 2 * d_) * 8 + 3 * k_ * 4,                // centers
            (2 * k_ + buckets) * 4, 8 * k_, 8 * k_, 16 * k_ * 8, 16 * k_ * 4,  // spanning tree rounds
            (k_ * (2 * d_ + 1) + buckets * 2 * d_) * 8 + 2 * k_ * 4};         // edges
        {
            // The least unit of the engine does not split: its arrays of the cells and of the centers, the
            // workspace of its sort and scan, the arrays above and the partial sums of a tile of one chunk, refused
            // before any of them is made when the device cannot hold them.
            std::vector<int64_t> blocks{4 * n_, 4 * n_, 4 * n_, 4 * n_, 4 * k_, 4 * k_, 8 * k_ * (d_ + 1), 8 * n_,
                                        8 * n_, 8 * n_, 8 * chunks_, 8 * k_ * (d_ + 1),
                                        static_cast<int64_t>(std::max(sort_bytes, scan_bytes))};
            blocks.insert(blocks.end(), later.begin(), later.end());
            blocks.push_back(k_ * (d_ + 1) * static_cast<int64_t>(sizeof(double)));
            tnx_pt::memory::require_blocks_room("the principal graph", blocks, x.device().index(),
                                                " for the tiled path of " + std::to_string(n_) + " cells and " +
                                                    std::to_string(k_) + " principal points (a tile of one chunk)");
        }
        assignment_ = torch::empty({n_}, ints);
        sorted_keys_ = torch::empty({n_}, ints);
        cells_ = torch::empty({n_}, ints);
        sorted_cells_ = torch::empty({n_}, ints);
        counts_ = torch::empty({k_}, ints);
        offsets_ = torch::empty({k_}, ints);
        sums_ = torch::empty({k_, d_ + 1}, doubles);   // member sums and the member count
        minimum_ = torch::empty({n_}, doubles);
        normalizer_ = torch::empty({n_}, doubles);
        term_ = torch::empty({n_}, doubles);
        chunk_sums_ = torch::empty({chunks_}, doubles);
        totals_ = torch::empty({k_, d_ + 1}, doubles);
        temp_ = torch::empty({static_cast<int64_t>(std::max(sort_bytes, scan_bytes))},
                             x.options().dtype(torch::kUInt8));
        // The partial sums of a tile of chunks: every chunk in one tile when they fit the device memory that is
        // available now (tnx_pt::memory::device_room: free memory within the memory fraction of the process and the
        // unused memory cached by PyTorch, which it releases when an allocation needs it), less what the call still
        // allocates while the tile lives: the spatial order of the cells (their keys, sorted keys and order, 12
        // bytes a cell, the temporary storage of that sort and the boxes of the warps), the nearest centers (4
        // bytes a cell), the projection onto the edges (24 bytes a cell) and the tables of the centers, of the
        // spanning tree rounds and of the edges; else as many chunks as fit. The tile is a grid dimension, so it
        // holds at most 65535 chunks (a launch limit). The values do not depend on the tile.
        int64_t tile_chunks = tile_cells > 0 ? tile_cells / kChunkCells : chunks_;
        if (tile_cells <= 0) {
            // (the most chunks whose partial sums fit beside the arrays that come later, at least one)
            const int64_t room = tnx_pt::memory::device_room(x.device().index());
            const auto fits = [&](int64_t chunks) {
                std::vector<int64_t> blocks(later);
                blocks.push_back(chunks * row_bytes);
                return tnx_pt::memory::blocks_need(blocks, x.device().index()) <= room;
            };
            if (!fits(tile_chunks)) {
                int64_t low = 1, high = tile_chunks;
                while (low < high) {
                    const int64_t middle = low + (high - low + 1) / 2;
                    if (fits(middle)) low = middle;
                    else high = middle - 1;
                }
                tile_chunks = low;
            }
        }
        tile_chunks_ = std::max<int64_t>(1, std::min({tile_chunks, chunks_, int64_t{65535}}));
        // (the tiles of the passes over the cells, stage_plan_report.h)
        tnx_pt::stage_plan::record("principal_graph.tiles", (chunks_ + tile_chunks_ - 1) / tile_chunks_);
        partial_ = torch::empty({tile_chunks_, k_, d_ + 1}, doubles);
        const c10::cuda::CUDAGuard guard(x.device());
        iota_kernel<<<blocks_for(n_), kThreads, 0, stream()>>>(cells_.data_ptr<int>(), n_);
        check_launch();
        build_cell_order();
    }

    void kmeans_sums(const std::vector<double>& centers, std::vector<double>* sums,
                     std::vector<int64_t>* counts) override {
        const c10::cuda::CUDAGuard guard(x_.device());
        prepare(centers);
        launch_nearest(have_assignment_ ? assignment_.data_ptr<int>() : nullptr,
                       assignment_.data_ptr<int>(), nullptr);
        have_assignment_ = true;
        C10_CUDA_CHECK(cudaMemsetAsync(counts_.data_ptr<int>(), 0, k_ * sizeof(int), stream()));
        count_kernel<<<blocks_for(n_), kThreads, 0, stream()>>>(assignment_.data_ptr<int>(), n_,
                                                                counts_.data_ptr<int>());
        check_launch();
        size_t bytes = static_cast<size_t>(temp_.numel());
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            temp_.data_ptr(), bytes, assignment_.data_ptr<int>(), sorted_keys_.data_ptr<int>(),
            cells_.data_ptr<int>(), sorted_cells_.data_ptr<int>(), static_cast<int>(n_), 0,
            key_bits_, stream()));
        bytes = static_cast<size_t>(temp_.numel());
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp_.data_ptr(), bytes,
                                                     counts_.data_ptr<int>(),
                                                     offsets_.data_ptr<int>(),
                                                     static_cast<int>(k_), stream()));
        member_sum_kernel<<<blocks_for(k_), kThreads, 0, stream()>>>(
            x_.data_ptr<double>(), d_, sorted_cells_.data_ptr<int>(), offsets_.data_ptr<int>(),
            counts_.data_ptr<int>(), k_, sums_.data_ptr<double>());
        check_launch();
        std::vector<double> rows(static_cast<size_t>(k_ * (d_ + 1)));
        download(rows.data(), sums_.data_ptr<double>(), rows.size() * sizeof(double));
        synchronize();
        sums->resize(static_cast<size_t>(k_ * d_));
        counts->resize(static_cast<size_t>(k_));
        for (int64_t j = 0; j < k_; ++j) {
            for (int64_t t = 0; t < d_; ++t)
                (*sums)[static_cast<size_t>(j * d_ + t)] = rows[static_cast<size_t>(j * (d_ + 1) + t)];
            (*counts)[static_cast<size_t>(j)] = static_cast<int64_t>(rows[static_cast<size_t>(j * (d_ + 1) + d_)]);
        }
    }

    double soft_normalizers(const std::vector<double>& centers) override {
        const c10::cuda::CUDAGuard guard(x_.device());
        prepare(centers);
        const size_t flag_bytes =
            static_cast<size_t>(kThreads / 32) * static_cast<size_t>((buckets_ + 31) / 32) * sizeof(unsigned);
        if (flag_bytes <= 48 * 1024) {
            // Minimum m by the pruned nearest-center search, then Z with zero-weight buckets
            // marked off; the bits equal those of normalizer_kernel.
            if (!nearest_.defined()) nearest_ = torch::empty({n_}, x_.options().dtype(torch::kInt32));
            launch_nearest(have_nearest_ ? nearest_.data_ptr<int>()
                                         : (have_assignment_ ? assignment_.data_ptr<int>() : nullptr),
                           nearest_.data_ptr<int>(), minimum_.data_ptr<double>());
            have_nearest_ = true;
            const SortedCenters sc = sorted_centers();
            const double gap = underflow_gap(sigma_);
            const size_t small_flag_bytes = flag_bytes / (kThreads / kSmallThreads);
            auto run = [&](auto kernel) {
                kernel<<<small_blocks(n_), kSmallThreads, small_flag_bytes, stream()>>>(
                    x_.data_ptr<double>(), n_, d_, cell_order_.data_ptr<int>(),
                    warp_boxes_.data_ptr<double>(), minimum_.data_ptr<double>(),
                    centers_device(), sc, sigma_, gap, normalizer_.data_ptr<double>(),
                    term_.data_ptr<double>());
                check_launch();
            };
            if (d_ == 2) run(&zsum_kernel<2>);
            else if (d_ == 3) run(&zsum_kernel<3>);
            else run(&zsum_kernel<0>);
        } else {
            launch_cells(&normalizer_kernel<2>, &normalizer_kernel<3>, &normalizer_kernel<0>,
                         stage_bytes(d_), centers_device(), k_, sigma_,
                         minimum_.data_ptr<double>(), normalizer_.data_ptr<double>(),
                         term_.data_ptr<double>());
        }
        chunk_sum_kernel<<<blocks_for(chunks_), kThreads, 0, stream()>>>(
            term_.data_ptr<double>(), n_, chunk_sums_.data_ptr<double>(), chunks_);
        check_launch();
        std::vector<double> chunk_sums(static_cast<size_t>(chunks_));
        download(chunk_sums.data(), chunk_sums_.data_ptr<double>(), chunks_ * sizeof(double));
        synchronize();
        double total = 0.0;
        for (const double value : chunk_sums) total = total + value;
        return total;
    }

    bool every_normalizer_equals(double value) override {
        const c10::cuda::CUDAGuard guard(x_.device());
        // (the chunk sums of the objective are read already: their array holds the flags of the chunks)
        normalizer_differs_kernel<<<blocks_for(chunks_), kThreads, 0, stream()>>>(
            normalizer_.data_ptr<double>(), n_, value, chunk_sums_.data_ptr<double>(), chunks_);
        check_launch();
        std::vector<double> flags(static_cast<size_t>(chunks_));
        download(flags.data(), chunk_sums_.data_ptr<double>(), chunks_ * sizeof(double));
        synchronize();
        for (const double flag : flags)
            if (flag != 0.0) return false;
        return true;
    }

    void soft_sums(const std::vector<double>& centers, std::vector<double>* s,
                   std::vector<double>* b) override {
        const c10::cuda::CUDAGuard guard(x_.device());
        prepare(centers);
        const int64_t elements = k_ * (d_ + 1);
        C10_CUDA_CHECK(cudaMemsetAsync(totals_.data_ptr<double>(), 0, elements * sizeof(double),
                                       stream()));
        const int64_t group = std::max<int64_t>(1, std::min<int64_t>(kChunkCells, 4096 / (d_ + 2)));
        const size_t shared = static_cast<size_t>(group * (d_ + 2)) * sizeof(double) +
                              static_cast<size_t>(kThreads / 32 * ((group + 31) / 32)) * sizeof(unsigned);
        for (int64_t first = 0; first < chunks_; first += tile_chunks_) {
            const int64_t count = std::min(tile_chunks_, chunks_ - first);
            const dim3 grid(static_cast<unsigned>(blocks_for(k_)), static_cast<unsigned>(count));
            if (d_ == 2)
                launch_partial(&soft_partial_kernel<2>, grid, shared, first, group);
            else if (d_ == 3)
                launch_partial(&soft_partial_kernel<3>, grid, shared, first, group);
            else
                launch_partial(&soft_partial_kernel<0>, grid, shared, first, group);
            fold_kernel<<<blocks_for(elements), kThreads, 0, stream()>>>(
                partial_.data_ptr<double>(), count, elements, totals_.data_ptr<double>());
            check_launch();
        }
        std::vector<double> totals(static_cast<size_t>(elements));
        download(totals.data(), totals_.data_ptr<double>(), elements * sizeof(double));
        synchronize();
        s->resize(static_cast<size_t>(k_));
        b->resize(static_cast<size_t>(k_ * d_));
        for (int64_t j = 0; j < k_; ++j) {
            (*s)[static_cast<size_t>(j)] = totals[static_cast<size_t>(j * (d_ + 1))];
            for (int64_t t = 0; t < d_; ++t)
                (*b)[static_cast<size_t>(j * d_ + t)] = totals[static_cast<size_t>(j * (d_ + 1) + 1 + t)];
        }
    }

    // Boruvka rounds on the device: each component adds its smallest edge to another component
    // under the order of the edges by (weight, smaller index, larger index). The order is
    // strict, so each such edge lies in the one minimum spanning tree (forest) of that order
    // (cut property), the tree of points_spanning_tree_ordered. Returns false when the points
    // give no edge, and the host then reports the error.
    bool spanning_tree(const std::vector<double>& centers,
                       tnx_traj::mst::PointTree* tree) override {
        const c10::cuda::CUDAGuard guard(x_.device());
        prepare(centers);
        const int64_t k = k_;
        if (!boruvka_ints_.defined()) {
            boruvka_ints_ = torch::empty({2 * k + buckets_}, x_.options().dtype(torch::kInt32));
            boruvka_weight_ = torch::empty({k}, x_.options());
            boruvka_bound_ = torch::empty({k}, x_.options().dtype(torch::kInt64));
            boruvka_splits_ = static_cast<int>(std::min<int64_t>(16, std::max<int64_t>(1, 4096 / buckets_)));
            boruvka_split_weight_ = torch::empty({boruvka_splits_ * k}, x_.options());
            boruvka_split_target_ = torch::empty({boruvka_splits_ * k}, x_.options().dtype(torch::kInt32));
        }
        unsigned long long* bound_bits =
            reinterpret_cast<unsigned long long*>(boruvka_bound_.data_ptr<int64_t>());
        int* comp_of_slot = boruvka_ints_.data_ptr<int>();
        int* target = comp_of_slot + k;
        int* bucket_comp = target + k;
        const SortedCenters sc = sorted_centers();
        const int* ids = reinterpret_cast<const int*>(packed_host_.data() +
            static_cast<size_t>(2 * k * d_ + buckets_ * 2 * d_) * sizeof(double));
        std::vector<int> parent(static_cast<size_t>(k));
        for (int64_t u = 0; u < k; ++u) parent[static_cast<size_t>(u)] = static_cast<int>(u);
        auto find = [&](int u) {
            while (parent[static_cast<size_t>(u)] != u) {
                parent[static_cast<size_t>(u)] = parent[static_cast<size_t>(parent[static_cast<size_t>(u)])];
                u = parent[static_cast<size_t>(u)];
            }
            return u;
        };
        struct Key {
            double weight;
            int low, high;
            bool operator<(const Key& o) const {
                if (weight != o.weight) return weight < o.weight;
                if (low != o.low) return low < o.low;
                return high < o.high;
            }
        };
        std::vector<int> labels(static_cast<size_t>(k + buckets_));
        std::vector<double> weight(static_cast<size_t>(k));
        std::vector<int> nearest(static_cast<size_t>(k));
        std::vector<Key> minimum(static_cast<size_t>(k));
        std::vector<int> pick(static_cast<size_t>(k));
        std::vector<tnx_traj::mst::Edge> edges;
        int64_t components = k;
        while (components > 1) {
            for (int64_t s = 0; s < k; ++s) labels[static_cast<size_t>(s)] = find(ids[s]);
            for (int64_t b = 0; b < buckets_; ++b) {
                const int64_t s0 = b * kBucket, s1 = std::min<int64_t>(k, s0 + kBucket);
                int c = labels[static_cast<size_t>(s0)];
                for (int64_t s = s0 + 1; s < s1 && c >= 0; ++s)
                    if (labels[static_cast<size_t>(s)] != c) c = -1;
                labels[static_cast<size_t>(k + b)] = c;
            }
            C10_CUDA_CHECK(cudaMemcpyAsync(comp_of_slot, labels.data(), k * sizeof(int),
                                           cudaMemcpyHostToDevice, stream()));
            C10_CUDA_CHECK(cudaMemcpyAsync(bucket_comp, labels.data() + k, buckets_ * sizeof(int),
                                           cudaMemcpyHostToDevice, stream()));
            C10_CUDA_CHECK(cudaMemsetAsync(bound_bits, 0xff, k * sizeof(unsigned long long), stream()));
            const int blocks = static_cast<int>((buckets_ * kBucket + kThreads - 1) / kThreads);
            const int splits = boruvka_splits_;
            double* split_weight = boruvka_split_weight_.data_ptr<double>();
            int* split_target = boruvka_split_target_.data_ptr<int>();
            auto run = [&](auto home, auto rest) {
                home<<<blocks, kThreads, 0, stream()>>>(sc, d_, comp_of_slot, bucket_comp, bound_bits,
                                                        boruvka_weight_.data_ptr<double>(), target,
                                                        1, split_weight, split_target);
                rest<<<blocks * splits, kThreads, 0, stream()>>>(sc, d_, comp_of_slot, bucket_comp, bound_bits,
                                                                 boruvka_weight_.data_ptr<double>(), target,
                                                                 splits, split_weight, split_target);
                combine_splits_kernel<<<blocks_for(k), kThreads, 0, stream()>>>(
                    split_weight, split_target, splits, k, boruvka_weight_.data_ptr<double>(), target);
                check_launch();
            };
            if (d_ == 2) run(&component_nearest_kernel<2, true>, &component_nearest_kernel<2, false>);
            else if (d_ == 3) run(&component_nearest_kernel<3, true>, &component_nearest_kernel<3, false>);
            else run(&component_nearest_kernel<0, true>, &component_nearest_kernel<0, false>);
            download(weight.data(), boruvka_weight_.data_ptr<double>(), k * sizeof(double));
            download(nearest.data(), target, k * sizeof(int));
            synchronize();
            std::fill(pick.begin(), pick.end(), -1);
            for (int64_t u = 0; u < k; ++u) {
                const int v = nearest[static_cast<size_t>(u)];
                if (v == INT_MAX) continue;                      // no edge to another component
                const double w = weight[static_cast<size_t>(u)];
                const int c = find(static_cast<int>(u));
                const Key key{w, std::min(static_cast<int>(u), v), std::max(static_cast<int>(u), v)};
                if (pick[static_cast<size_t>(c)] < 0 || key < minimum[static_cast<size_t>(c)]) {
                    minimum[static_cast<size_t>(c)] = key;
                    pick[static_cast<size_t>(c)] = static_cast<int>(u);
                }
            }
            bool merged = false;
            for (int64_t c = 0; c < k; ++c) {
                if (pick[static_cast<size_t>(c)] < 0) continue;
                const Key& key = minimum[static_cast<size_t>(c)];
                const int a = find(key.low), b = find(key.high);
                if (a == b) continue;                            // chosen by both components
                parent[static_cast<size_t>(std::max(a, b))] = std::min(a, b);
                edges.push_back(tnx_traj::mst::Edge{key.low, key.high, -1, key.weight});
                --components;
                merged = true;
            }
            if (!merged) break;                                  // no edge leaves any component
        }
        if (edges.empty()) return false;
        *tree = tree_from_edges(edges, k);
        return true;
    }

    void project(const std::vector<double>& a, const std::vector<double>& ab,
                 const std::vector<double>& len2, torch::Tensor* best_edge,
                 torch::Tensor* best_fraction, torch::Tensor* best_d2) override {
        const c10::cuda::CUDAGuard guard(x_.device());
        const int64_t e_count = static_cast<int64_t>(len2.size()), d = d_;
        const int64_t width = 2 * d + 1;
        const int64_t buckets = (e_count + kBucket - 1) / kBucket;
        // Edges in spatial order (Morton keys of their midpoints), with widened bucket boxes.
        std::vector<std::pair<unsigned, int>> keyed(static_cast<size_t>(e_count));
        std::vector<double> mid(static_cast<size_t>(d));
        for (int64_t e = 0; e < e_count; ++e) {
            for (int64_t t = 0; t < d; ++t)
                mid[static_cast<size_t>(t)] = a[static_cast<size_t>(e * d + t)] + 0.5 * ab[static_cast<size_t>(e * d + t)];
            keyed[static_cast<size_t>(e)] = {morton_key(mid.data(), cell_box_.data(), cell_box_.data() + d, d),
                                             static_cast<int>(e)};
        }
        std::sort(keyed.begin(), keyed.end());
        const size_t bytes = static_cast<size_t>(e_count * width + buckets * 2 * d) * sizeof(double) +
                             static_cast<size_t>(2 * e_count) * sizeof(int);
        std::vector<unsigned char> host(bytes);
        double* table = reinterpret_cast<double*>(host.data());
        double* boxes = table + e_count * width;
        int* ids = reinterpret_cast<int*>(boxes + buckets * 2 * d);
        unsigned* keys = reinterpret_cast<unsigned*>(ids + e_count);
        for (int64_t s = 0; s < e_count; ++s) {
            const int e = keyed[static_cast<size_t>(s)].second;
            ids[s] = e;
            keys[s] = keyed[static_cast<size_t>(s)].first;
            double* box = boxes + (s / kBucket) * 2 * d;
            for (int64_t t = 0; t < d; ++t) {
                const double at = a[static_cast<size_t>(e * d + t)];
                const double abt = ab[static_cast<size_t>(e * d + t)];
                table[s * width + t] = at;
                table[s * width + d + t] = abt;
                const double end = at + abt;
                const double widen = (std::fabs(at) + std::fabs(abt)) * 0x1p-48 + 0x1p-1000;
                const double low = std::min(at, end) - widen, high = std::max(at, end) + widen;
                if (s % kBucket == 0 || low < box[t]) box[t] = low;
                if (s % kBucket == 0 || high > box[d + t]) box[d + t] = high;
            }
            table[s * width + 2 * d] = len2[static_cast<size_t>(e)];
        }
        torch::Tensor packed = torch::empty({static_cast<int64_t>(bytes)}, x_.options().dtype(torch::kUInt8));
        C10_CUDA_CHECK(cudaMemcpyAsync(packed.data_ptr<uint8_t>(), host.data(), bytes,
                                       cudaMemcpyHostToDevice, stream()));
        const double* device_table = reinterpret_cast<const double*>(packed.data_ptr<uint8_t>());
        const double* device_boxes = device_table + e_count * width;
        const int* device_ids = reinterpret_cast<const int*>(device_boxes + buckets * 2 * d);
        const SortedEdges se{device_table, device_ids, reinterpret_cast<const unsigned*>(device_ids + e_count),
                             device_boxes, e_count, buckets};
        *best_edge = torch::empty({n_}, x_.options().dtype(torch::kInt64));
        *best_fraction = torch::empty({n_}, x_.options());
        *best_d2 = torch::empty({n_}, x_.options());
        auto run = [&](auto kernel) {
            kernel<<<small_blocks(n_), kSmallThreads, 0, stream()>>>(
                x_.data_ptr<double>(), n_, d_, cell_order_.data_ptr<int>(),
                reinterpret_cast<const unsigned*>(cell_keys_.data_ptr<int>()),
                warp_boxes_.data_ptr<double>(), se, best_edge->data_ptr<int64_t>(),
                best_fraction->data_ptr<double>(), best_d2->data_ptr<double>());
            check_launch();
        };
        if (d_ == 2)
            run(&nearest_edge_kernel<2>);
        else if (d_ == 3)
            run(&nearest_edge_kernel<3>);
        else
            run(&nearest_edge_kernel<0>);
    }

private:
    cudaStream_t stream() const { return at::cuda::getCurrentCUDAStream(x_.device().index()).stream(); }
    void synchronize() const { C10_CUDA_CHECK(cudaStreamSynchronize(stream())); }
    static size_t stage_bytes(int64_t d) {
        return static_cast<size_t>((kStagedValues / d) * d) * sizeof(double);
    }
    void download(void* host, const void* device, size_t bytes) const {
        C10_CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream()));
    }
    template <class K2, class K3, class KAny, class... Args>
    void launch_cells(K2 two, K3 three, KAny any, size_t shared, Args... args) {
        const double* x = x_.data_ptr<double>();
        if (d_ == 2)
            two<<<blocks_for(n_), kThreads, shared, stream()>>>(x, n_, d_, args...);
        else if (d_ == 3)
            three<<<blocks_for(n_), kThreads, shared, stream()>>>(x, n_, d_, args...);
        else
            any<<<blocks_for(n_), kThreads, shared, stream()>>>(x, n_, d_, args...);
        check_launch();
    }
    // Spatial order of the cells (once): Morton keys over the bounding box of the cells,
    // the cells sorted by key, and the bounding box of every warp of that order.
    void build_cell_order() {
        torch::Tensor lo = std::get<0>(x_.min(0)).contiguous();
        torch::Tensor hi = std::get<0>(x_.max(0)).contiguous();
        torch::Tensor box = torch::cat({lo, hi}).contiguous();
        torch::Tensor box_host = box.to(torch::kCPU);
        cell_box_.assign(box_host.data_ptr<double>(), box_host.data_ptr<double>() + 2 * d_);
        torch::Tensor keys = torch::empty({n_}, x_.options().dtype(torch::kInt32));
        morton_kernel<<<blocks_for(n_), kThreads, 0, stream()>>>(
            x_.data_ptr<double>(), n_, d_, box.data_ptr<double>(),
            reinterpret_cast<unsigned*>(keys.data_ptr<int>()));
        check_launch();
        cell_keys_ = torch::empty({n_}, x_.options().dtype(torch::kInt32));
        cell_order_ = torch::empty({n_}, x_.options().dtype(torch::kInt32));
        size_t bytes = 0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, bytes, reinterpret_cast<const unsigned*>(keys.data_ptr<int>()),
            reinterpret_cast<unsigned*>(cell_keys_.data_ptr<int>()), cells_.data_ptr<int>(),
            cell_order_.data_ptr<int>(), static_cast<int>(n_), 0, 32, stream()));
        torch::Tensor temp = torch::empty({static_cast<int64_t>(bytes)}, x_.options().dtype(torch::kUInt8));
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            temp.data_ptr(), bytes, reinterpret_cast<const unsigned*>(keys.data_ptr<int>()),
            reinterpret_cast<unsigned*>(cell_keys_.data_ptr<int>()), cells_.data_ptr<int>(),
            cell_order_.data_ptr<int>(), static_cast<int>(n_), 0, 32, stream()));
        warp_boxes_ = torch::empty({(n_ + 31) / 32, 2 * d_}, x_.options());
        warp_box_kernel<<<blocks_for(n_), kThreads, 0, stream()>>>(
            x_.data_ptr<double>(), n_, d_, cell_order_.data_ptr<int>(), warp_boxes_.data_ptr<double>());
        check_launch();
        synchronize();
    }


    // The centers of a call on the device, in index order and in spatial order (sorted by
    // (Morton key, index), in buckets of 32 with their bounding boxes, and the bucket of every
    // center index), packed into one buffer and sent with one copy. A call with the centers of
    // the previous call sends nothing. The copy from pageable memory returns once the host
    // buffer has been staged, so the buffer can be refilled by the next call.
    void prepare(const std::vector<double>& centers) {
        if (layout_valid_ && centers == layout_centers_) return;
        const int64_t k = k_, d = d_;
        buckets_ = (k + kBucket - 1) / kBucket;
        const size_t doubles = static_cast<size_t>(2 * k * d + buckets_ * 2 * d);
        const size_t bytes = doubles * sizeof(double) + static_cast<size_t>(3 * k) * sizeof(int);
        if (!packed_.defined()) {
            packed_ = torch::empty({static_cast<int64_t>(bytes)}, x_.options().dtype(torch::kUInt8));
            packed_host_.resize(bytes);
        }
        double* host_centers = reinterpret_cast<double*>(packed_host_.data());
        double* host_coords = host_centers + k * d;
        double* host_boxes = host_coords + k * d;
        int* host_ids = reinterpret_cast<int*>(host_boxes + buckets_ * 2 * d);
        unsigned* host_keys = reinterpret_cast<unsigned*>(host_ids + k);
        int* host_bucket_of = reinterpret_cast<int*>(host_keys + k);
        std::copy(centers.begin(), centers.end(), host_centers);
        std::vector<std::pair<unsigned, int>> keyed(static_cast<size_t>(k));
        for (int64_t j = 0; j < k; ++j)
            keyed[static_cast<size_t>(j)] = {morton_key(centers.data() + j * d, cell_box_.data(),
                                                        cell_box_.data() + d, d),
                                              static_cast<int>(j)};
        std::sort(keyed.begin(), keyed.end());
        for (int64_t s = 0; s < k; ++s) {
            const int j = keyed[static_cast<size_t>(s)].second;
            host_ids[s] = j;
            host_keys[s] = keyed[static_cast<size_t>(s)].first;
            host_bucket_of[j] = static_cast<int>(s / kBucket);
            double* box = host_boxes + (s / kBucket) * 2 * d;
            for (int64_t t = 0; t < d; ++t) {
                const double v = centers[static_cast<size_t>(j * d + t)];
                host_coords[s * d + t] = v;
                if (s % kBucket == 0 || v < box[t]) box[t] = v;
                if (s % kBucket == 0 || v > box[d + t]) box[d + t] = v;
            }
        }
        C10_CUDA_CHECK(cudaMemcpyAsync(packed_.data_ptr<uint8_t>(), packed_host_.data(), bytes,
                                       cudaMemcpyHostToDevice, stream()));
        layout_centers_ = centers;
        layout_valid_ = true;
    }

    const double* centers_device() { return reinterpret_cast<const double*>(packed_.data_ptr<uint8_t>()); }

    SortedCenters sorted_centers() {
        const double* base = centers_device();
        const double* coords = base + k_ * d_;
        const double* boxes = coords + k_ * d_;
        const int* ids = reinterpret_cast<const int*>(boxes + buckets_ * 2 * d_);
        return SortedCenters{coords, ids, reinterpret_cast<const unsigned*>(ids + k_), boxes,
                             ids + 2 * k_, k_, buckets_};
    }

    void launch_nearest(const int* hint, int* nearest, double* minimum) {
        const SortedCenters sc = sorted_centers();
        auto run = [&](auto kernel) {
            kernel<<<small_blocks(n_), kSmallThreads, 0, stream()>>>(
                x_.data_ptr<double>(), n_, d_, cell_order_.data_ptr<int>(),
                reinterpret_cast<const unsigned*>(cell_keys_.data_ptr<int>()),
                warp_boxes_.data_ptr<double>(), centers_device(), sc, hint, nearest,
                minimum);
            check_launch();
        };
        if (d_ == 2) run(&nearest_kernel<2>);
        else if (d_ == 3) run(&nearest_kernel<3>);
        else run(&nearest_kernel<0>);
    }

    template <class Kernel>
    void launch_partial(Kernel kernel, dim3 grid, size_t shared, int64_t first, int64_t group) {
        kernel<<<grid, kThreads, shared, stream()>>>(
            x_.data_ptr<double>(), n_, d_, sorted_centers(), sigma_,
            minimum_.data_ptr<double>(), normalizer_.data_ptr<double>(), first, group,
            underflow_gap(sigma_), partial_.data_ptr<double>());
        check_launch();
    }

    torch::Tensor x_;
    int64_t n_, d_, k_;
    double sigma_;
    int64_t chunks_ = 0, tile_chunks_ = 1;
    int key_bits_ = 1;
    torch::Tensor assignment_, sorted_keys_, cells_, sorted_cells_, counts_, offsets_;
    torch::Tensor sums_, minimum_, normalizer_, term_, chunk_sums_, partial_, totals_, temp_;
    torch::Tensor cell_order_, cell_keys_, warp_boxes_, nearest_;
    std::vector<double> cell_box_;
    bool have_assignment_ = false, have_nearest_ = false;
    torch::Tensor packed_;
    std::vector<unsigned char> packed_host_;
    int64_t buckets_ = 0;
    bool layout_valid_ = false;
    std::vector<double> layout_centers_;
    torch::Tensor boruvka_ints_, boruvka_weight_, boruvka_bound_, boruvka_split_weight_, boruvka_split_target_;
    int boruvka_splits_ = 1;
};

TENEX_KERNEL_CODE_MODULE(count_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

std::unique_ptr<Engine> make_cuda_engine(const torch::Tensor& x, int64_t n_nodes, double sigma,
                                         int64_t tile_cells) {
    const c10::cuda::CUDAGuard guard(x.device());
    return std::make_unique<CudaEngine>(x, n_nodes, sigma, tile_cells);
}

namespace {

// One thread for each center and coordinate: the member rows in cell order, added one after
// the other from +0.
__global__ void member_sum_in_order_kernel(const double* __restrict__ x, int64_t d,
                                           const int64_t* __restrict__ sorted_cells,
                                           const int64_t* __restrict__ offsets,
                                           const int64_t* __restrict__ counts, int64_t k,
                                           double* __restrict__ sums) {
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= k * d) return;
    const int64_t j = e / d, t = e % d;
    double sum = 0.0;
    const int64_t end = offsets[j] + counts[j];
    for (int64_t p = offsets[j]; p < end; ++p) sum = __dadd_rn(sum, x[sorted_cells[p] * d + t]);
    sums[e] = sum;
}

}  // namespace

torch::Tensor member_sums_in_cell_order_cuda(const torch::Tensor& x_input,
                                             const torch::Tensor& assignment_input, int64_t k) {
    TORCH_CHECK(x_input.is_cuda() && x_input.dim() == 2 && assignment_input.dim() == 1 &&
                    assignment_input.size(0) == x_input.size(0) && k >= 1,
                "member sums: x (N x D, CUDA) and N center indices expected");
    const c10::cuda::CUDAGuard guard(x_input.device());
    const torch::Tensor x = x_input.to(torch::kFloat64).contiguous();
    const torch::Tensor assignment = assignment_input.to(x.device(), torch::kInt64).contiguous();
    const int64_t d = x.size(1);
    // Cells sorted by center, cell order kept inside a center (stable sort).
    const torch::Tensor sorted_cells =
        std::get<1>(torch::sort(assignment, /*stable=*/true, /*dim=*/0, /*descending=*/false))
            .contiguous();
    const torch::Tensor counts = torch::bincount(assignment, {}, k).to(torch::kInt64).contiguous();
    const torch::Tensor offsets = (counts.cumsum(0) - counts).contiguous();
    torch::Tensor sums = torch::empty({k, d}, x.options());
    if (k * d > 0) {
        member_sum_in_order_kernel<<<blocks_for(k * d), kThreads, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<double>(), d, sorted_cells.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
            counts.data_ptr<int64_t>(), k, sums.data_ptr<double>());
        check_launch();
    }
    return sums;
}

}  // namespace tnx_pt::tiled_graph
