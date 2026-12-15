// The CUDA engine of the Monocle 3 device pipeline (trajectory/monocle3_graph/monocle3_device.h).
//
// The steps over the cells follow Monocle 3 1.4.27 (R/learn_graph.R, R/order_cells.R) (MIT license);
// notice below.
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell (monocle3 DESCRIPTION:
//   "License: MIT + file LICENSE").
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions: The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
//   WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
//   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
//   IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// annoy_search_kernel and annoy_search_warp_kernel are modified adaptations of AnnoyIndex::_get_all_nns
// of Annoy 1.17.3 (Copyright (c) 2013 Spotify AB, Licensed under the Apache License, Version 2.0; see
// tenex/csrc/third_party/annoy/LICENSE). Changes made to it: it runs on the GPU with one thread for each
// query (annoy_search_kernel) or one warp for each query (annoy_search_warp_kernel), its heap is an 8-ary
// heap of (priority, node) pairs in their total order in device memory (its first nine places in shared
// memory) or, as 64-bit keys, wholly in shared memory (with the children of a place compared in eight
// lanes), and the k least (distance, item) pairs
// of the candidates are kept as they come instead of sorting all candidates (one in each lane in the warp
// kernel); the neighbors and distances are those of the release.
//
// The searches of the soft assignment and of the nearest principal points run over a uniform grid
// of the points they search (built on the host, whose cells are visited ring by ring around the
// cell of the query): a ring search stops when the points outside the visited block are certified,
// with margins for the rounding of the distances and of the grid, to change nothing. So the minima
// and the sets of terms are those of the scans over all points. The search of the Annoy index walks
// its trees as the host search of the exact path does.
//
// Determinism: every reduction over the cells has a fixed order or is exact. The column sums
// of the soft assignment are added as 128-bit fixed-point integers (exact, so the order of the
// additions does not matter); the terms of the objective are summed on the host in cell order
// with the binary80 sum of the exact path. So the results do not depend on the launch, the
// scheduling or the batches.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <memory>
#include <numeric>
#include <vector>

#include "monocle3_cuda.h"
#include "monocle3_plan_report.h"
#include "pseudotime_memory.h"
#include "test_hooks.h"
#include "trajectory/monocle3_graph/binary32.h"
#include "trajectory/principal_graph/matrix_ops.h"

namespace tnx_pt::monocle3_cuda {
namespace {

using tnx_traj::mgraph::SelfSearch;
using tnx_traj::mgraph::device::SoftSums;

constexpr int kThreads = 256;
constexpr int kMaxNeighbors = 32;        // the self search asks for at most min(25, m - 2) + 1 <= 26
constexpr int64_t kAnnoyHeap = 4096;      // heap entries of an Annoy query (more for the queries that need them)
constexpr int kWarpHeap = 2048;           // heap entries of an Annoy query in shared memory (annoy_search_warp_kernel)
constexpr int kWarpQueries = 2;           // queries (warps) of a block of annoy_search_warp_kernel
// The first round of a search takes annoy_search_warp_kernel when all the queries of the search fill at most
// this many of its waves (the queries that the GPU holds at once), else annoy_search_kernel; the later rounds
// (the queries whose heaps outgrew the first) take annoy_search_kernel. On an RTX PRO 6000 Blackwell (1,128
// queries in a wave) a wave of the warp kernel took 2.1 to 2.8 ms (one query of each warp, 2,500 candidates),
// and the per-thread kernel 42 to 58 ms for up to 50,000 queries (459 to 50,000 queries of the CeNGEN,
// zebrafish and atlas inputs): they meet at about 21 waves.
constexpr int64_t kWarpWaves = 20;
// A weight exp(-(v - min) / sigma) with an exponent below kZeroExponent is +0 (simpleppt.cpp).
constexpr double kZeroExponent = -746.0;

void check_launch() { C10_CUDA_KERNEL_LAUNCH_CHECK(); }

int blocks_for(int64_t n, int threads = kThreads) {
    return static_cast<int>(std::max<int64_t>(1, (n + threads - 1) / threads));
}

// ---------------------------------------------------------------- uniform grid

// A grid of gx x gy square cells of side h from (x0, y0): the point indices sorted by cell
// (stable), and the start of each cell in that order.
struct HostGrid {
    double x0 = 0.0, y0 = 0.0, h = 1.0;
    int gx = 1, gy = 1;
    double margin = 0.0;            // rounding margin of the cell of a point (see ring_bound)
    std::vector<int32_t> start;     // gx * gy + 1
    std::vector<int32_t> order;     // n
};

constexpr double kMaxGridCells = 1073741824.0;   // 2^30

// The cell of a coordinate, clamped to the grid (the same arithmetic on the host and the device).
__host__ __device__ __forceinline__ int grid_cell(double v, double lo, double inv_h, int n) {
    const double t = floor((v - lo) * inv_h);
    if (!(t >= 0.0)) return 0;
    if (t >= static_cast<double>(n - 1)) return n - 1;
    return static_cast<int>(t);
}

// The grid over the box [lo_x, hi_x] x [lo_y, hi_y] (which holds the n points) with cells of
// about `per_cell` points at the density of the points: the side is set from the median, over
// the points, of the density of a coarse histogram, and at most min(4 n + 64, 2^30) cells are made
// (cell numbers and point positions fit int32).
HostGrid build_grid(const double* xs, const double* ys, int64_t stride, int64_t n, double lo_x, double lo_y,
                    double hi_x, double hi_y, double per_cell) {
    HostGrid g;
    g.x0 = lo_x;
    g.y0 = lo_y;
    const double w = std::max(hi_x - lo_x, 0.0), hgt = std::max(hi_y - lo_y, 0.0);
    const double extent = std::max(w, hgt);
    double h = extent > 0.0 ? extent : 1.0;
    const int coarse = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(4, static_cast<int64_t>(std::sqrt(static_cast<double>(n)) / 4))));
    const double ch = extent / coarse;
    // (a box too small for the cells of the histogram to be numbers: one side for the whole box)
    if (extent > 0.0 && n > 1 && ch > 0.0 && std::isfinite(w / ch) && std::isfinite(hgt / ch)) {
        // coarse histogram: the density around each point
        const double inv = 1.0 / ch;
        const int cx_n = std::max(1, static_cast<int>(std::ceil(w / ch))), cy_n = std::max(1, static_cast<int>(std::ceil(hgt / ch)));
        std::vector<int64_t> counts(static_cast<size_t>(cx_n) * cy_n, 0);
        std::vector<int32_t> cell(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const int a = grid_cell(xs[i * stride], lo_x, inv, cx_n), b = grid_cell(ys[i * stride], lo_y, inv, cy_n);
            cell[i] = b * cx_n + a;
            ++counts[cell[i]];
        }
        std::vector<int64_t> seen(counts.size(), 0);
        // the median of the per-point counts: counting sort of the counts
        std::vector<int64_t> per_point(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) per_point[i] = counts[cell[i]];
        std::nth_element(per_point.begin(), per_point.begin() + n / 2, per_point.end());
        const double density = static_cast<double>(per_point[n / 2]) / (ch * ch);
        h = std::sqrt(per_cell / density);
        // at most min(4 n + 64, 2^30) cells
        const double cells = std::ceil(w / h + 1.0) * std::ceil(hgt / h + 1.0);
        const double limit = std::min(4.0 * static_cast<double>(n) + 64.0, kMaxGridCells);
        if (cells > limit) h = h * std::sqrt(cells / limit);
        if (!(h > 0.0) || !std::isfinite(h)) h = extent;
    }
    for (;;) {
        g.gx = std::max(1, static_cast<int>(std::min(65535.0, std::floor(w / h) + 1.0)));
        g.gy = std::max(1, static_cast<int>(std::min(65535.0, std::floor(hgt / h) + 1.0)));
        if (static_cast<double>(g.gx) * g.gy <= kMaxGridCells) break;
        h *= 1.0625;   // (the rounding of the sides above)
    }
    g.h = h;
    // the cell of a point may lie a few rounding errors beyond its geometric box
    g.margin = 0x1p-40 * (std::fabs(lo_x) + std::fabs(lo_y) + std::fabs(hi_x) + std::fabs(hi_y) +
                          (static_cast<double>(g.gx) + g.gy) * h);
    const double inv_h = 1.0 / h;
    const size_t cells = static_cast<size_t>(g.gx) * g.gy;
    g.start.assign(cells + 1, 0);
    std::vector<int32_t> cell(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const int a = grid_cell(xs[i * stride], g.x0, inv_h, g.gx), b = grid_cell(ys[i * stride], g.y0, inv_h, g.gy);
        cell[i] = b * g.gx + a;
        ++g.start[static_cast<size_t>(cell[i]) + 1];
    }
    for (size_t c = 0; c < cells; ++c) g.start[c + 1] += g.start[c];
    g.order.resize(static_cast<size_t>(n));
    std::vector<int32_t> fill(g.start.begin(), g.start.end() - 1);
    for (int64_t i = 0; i < n; ++i) g.order[fill[cell[i]]++] = static_cast<int32_t>(i);
    return g;
}

struct GridView {
    double x0, y0, h, inv_h, margin;
    int gx, gy;
    const int32_t* start;
};

// The distance from (qx, qy), in cell (cx, cy), to the points outside the block of cells
// within ring r of it (+inf when the block holds the whole grid), less the rounding margin.
__device__ __forceinline__ double ring_bound(const GridView& g, double qx, double qy, int cx, int cy, int r,
                                             bool* covers) {
    double bound = CUDART_INF;
    if (cx - r > 0) bound = fmin(bound, qx - (g.x0 + (cx - r) * g.h));
    if (cx + r < g.gx - 1) bound = fmin(bound, (g.x0 + (cx + r + 1) * g.h) - qx);
    if (cy - r > 0) bound = fmin(bound, qy - (g.y0 + (cy - r) * g.h));
    if (cy + r < g.gy - 1) bound = fmin(bound, (g.y0 + (cy + r + 1) * g.h) - qy);
    *covers = bound == CUDART_INF;
    return fmax(0.0, bound - g.margin);
}

// The cells of ring r around (cx, cy) inside the grid, in a fixed order: f(first, end) for the
// point range of each.
template <class F>
__device__ __forceinline__ void for_ring(const GridView& g, int cx, int cy, int r, F&& f) {
    if (r == 0) {
        const int c = cy * g.gx + cx;
        f(g.start[c], g.start[c + 1]);
        return;
    }
    const int x_lo = max(cx - r, 0), x_hi = min(cx + r, g.gx - 1);
    for (int side = 0; side < 2; ++side) {
        const int y = side == 0 ? cy - r : cy + r;
        if (y < 0 || y >= g.gy) continue;
        const int row = y * g.gx;
        f(g.start[row + x_lo], g.start[row + x_hi + 1]);   // the cells of a row are consecutive
    }
    const int y_lo = max(cy - r + 1, 0), y_hi = min(cy + r - 1, g.gy - 1);
    for (int side = 0; side < 2; ++side) {
        const int x = side == 0 ? cx - r : cx + r;
        if (x < 0 || x >= g.gx) continue;
        for (int y = y_lo; y <= y_hi; ++y) {
            const int c = y * g.gx + x;
            f(g.start[c], g.start[c + 1]);
        }
    }
}

// ---------------------------------------------------------------- double-double sums

struct DoubleDouble {
    double hi, lo;
};

__host__ __device__ __forceinline__ void two_sum_add(DoubleDouble& s, double x) {
    const double a = s.hi;
    const double sum = a + x;
    const double bb = sum - a;
    const double err = (a - (sum - bb)) + (x - bb);
    s.hi = sum;
    s.lo = s.lo + err;
}

__host__ __device__ __forceinline__ double dd_value(const DoubleDouble& s) { return s.hi + s.lo; }

// ---------------------------------------------------------------- 128-bit fixed point

// v * 2^scale added to the 128-bit two's complement integer (lo, hi) at `slot`, rounded to the
// nearest integer (|v| 2^scale < 2^125 by the plan of the scale). A term that rounds to 0 adds
// nothing.
__device__ __forceinline__ void fixed_add(unsigned long long* slot, double v, int scale) {
    const double t = ldexp(fabs(v), scale);
    if (!(t >= 0.5)) return;
    const double h = floor(ldexp(t, -64));
    const double l = t - ldexp(h, 64);          // exact: t mod 2^64 needs at most 53 bits
    unsigned long long lo = __double2ull_rn(l);
    unsigned long long hi = static_cast<unsigned long long>(static_cast<long long>(h));
    if (v < 0.0) {
        hi = ~hi + (lo == 0 ? 1ull : 0ull);
        lo = ~lo + 1ull;
    }
    const unsigned long long old = atomicAdd(slot, lo);
    const unsigned long long carry = (old + lo < old) ? 1ull : 0ull;
    if (hi + carry != 0) atomicAdd(slot + 1, hi + carry);
}

__device__ __forceinline__ double fixed_value(unsigned long long lo, unsigned long long hi, int scale) {
    const bool negative = static_cast<long long>(hi) < 0;
    if (negative) {
        hi = ~hi + (lo == 0 ? 1ull : 0ull);
        lo = ~lo + 1ull;
    }
    double value = hi == 0 ? static_cast<double>(lo) : ldexp(static_cast<double>(hi), 64) + static_cast<double>(lo);
    value = ldexp(value, -scale);
    return negative ? -value : value;
}

// The scale of a fixed-point sum of at most `terms` terms of magnitude below 2^term_exponent:
// the sum stays below 2^124.
int fixed_scale(int term_exponent, int64_t terms) {
    int count_bits = 0;
    while ((int64_t{1} << count_bits) < std::max<int64_t>(terms, 1)) ++count_bits;
    return 124 - count_bits - term_exponent;
}

int exponent_above(double magnitude) {
    int e = 0;
    std::frexp(magnitude, &e);          // magnitude < 2^e
    return magnitude > 0.0 ? e : 0;
}

// ---------------------------------------------------------------- soft assignment

// The distance of the soft assignment: (norm_x + norm_c) - 2 (x.c), x.c as the FMA chain of the level-3 product
// of the exact path (its last few cells, whose two products the 4-row tile of its last row block sums apart, may
// differ from it in a rounding, as the exp and the sums of the soft assignment differ from those of the exact
// path).
__host__ __device__ __forceinline__ double soft_distance(double x0, double x1, double norm_x, double c0, double c1,
                                                         double norm_c) {
    const double dot = fma(x1, c1, x0 * c0);
    return (norm_x + norm_c) - 2.0 * dot;
}

struct SoftArgs {
    const double* cells;        // m x 3 (x0, x1, norm): the cells of a batch, in grid order of the cells
    int64_t m;
    const double* points;       // K x 3 (c0, c1, norm_c), sorted by grid cell
    const int32_t* point_ids;   // K
    GridView grid;
    double sigma;
    double error;               // |v - d^2| <= error (norm_x + largest norm_c)
    double largest_norm_c;
    double p_limit;             // P below 2^-(scale_p + 1) adds nothing to the fixed-point sums
    int scale_p, scale_x0, scale_x1;
    unsigned long long* sums;   // K x 6: P, x0 P, x1 P (two words each)
    double* log_terms;          // m, by place in the batch
    int* flags;                 // [0] a distance not finite, [1] a P not finite
    bool fast;                  // the weights exp(scaled) in binary32 (the host always passes false)
};

__device__ __forceinline__ double soft_weight(double scaled, bool fast) {
    return fast ? double(expf(float(scaled))) : exp(scaled);
}

// One cell per thread: pass 1 the minimum distance (rings until no outside point can be below
// it), pass 2 the row sum of the weights over the points whose weight can be non-zero (the
// rule of the exact path: +0 below an exponent of -746), pass 3 P over the points whose P adds
// to the fixed-point sums.
__global__ void soft_assign_kernel(SoftArgs a) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= a.m) return;
    const double x0 = a.cells[3 * t], x1 = a.cells[3 * t + 1], nx = a.cells[3 * t + 2];
    const GridView& g = a.grid;
    const int cx = grid_cell(x0, g.x0, g.inv_h, g.gx), cy = grid_cell(x1, g.y0, g.inv_h, g.gy);
    const double slack = 2.0 * a.error * (nx + a.largest_norm_c);
    bool finite = true;
    double lowest = CUDART_INF;
    for (int r = 0;; ++r) {
        for_ring(g, cx, cy, r, [&](int first, int end) {
            for (int j = first; j < end; ++j) {
                const double* c = a.points + 3 * j;
                const double v = soft_distance(x0, x1, nx, c[0], c[1], c[2]);
                if (!isfinite(v)) finite = false;
                lowest = fmin(lowest, v);
            }
        });
        bool covers = false;
        const double bound = ring_bound(g, x0, x1, cx, cy, r, &covers);
        if (covers || lowest < bound * bound - slack) break;
    }
    if (!finite) atomicOr(a.flags, 1);
    // pass 2: the points with (v - lowest) / sigma <= 746 (1 + 2^-40) can have a non-zero weight
    const double reach2 = lowest + 746.0 * a.sigma * (1.0 + 0x1p-40);
    DoubleDouble row{0.0, 0.0};
    for (int r = 0;; ++r) {
        for_ring(g, cx, cy, r, [&](int first, int end) {
            for (int j = first; j < end; ++j) {
                const double* c = a.points + 3 * j;
                const double v = soft_distance(x0, x1, nx, c[0], c[1], c[2]);
                const double scaled = (-(v - lowest)) / a.sigma;
                if (scaled < kZeroExponent) continue;
                two_sum_add(row, soft_weight(scaled, a.fast));
            }
        });
        bool covers = false;
        const double bound = ring_bound(g, x0, x1, cx, cy, r, &covers);
        if (covers || bound * bound - slack > reach2) break;
    }
    const double total = dd_value(row);
    a.log_terms[t] = log(total) - lowest / a.sigma;
    // pass 3: P >= 2^-(scale_p + 1) needs weight >= 2^-(scale_p + 1) (total >= 1)
    const double reach3 = lowest + a.p_limit * a.sigma * (1.0 + 0x1p-40);
    bool p_finite = true;
    for (int r = 0;; ++r) {
        for_ring(g, cx, cy, r, [&](int first, int end) {
            for (int j = first; j < end; ++j) {
                const double* c = a.points + 3 * j;
                const double v = soft_distance(x0, x1, nx, c[0], c[1], c[2]);
                const double scaled = (-(v - lowest)) / a.sigma;
                if (scaled < kZeroExponent) continue;
                double p = soft_weight(scaled, a.fast);
                if (!(p == 0.0 && total > 0.0)) p = p / total;
                if (!isfinite(p)) {
                    p_finite = false;
                    continue;
                }
                unsigned long long* slot = a.sums + 6 * a.point_ids[j];
                fixed_add(slot, p, a.scale_p);
                fixed_add(slot + 2, x0 * p, a.scale_x0);
                fixed_add(slot + 4, x1 * p, a.scale_x1);
            }
        });
        bool covers = false;
        const double bound = ring_bound(g, x0, x1, cx, cy, r, &covers);
        if (covers || bound * bound - slack > reach3) break;
    }
    if (!p_finite) atomicOr(a.flags + 1, 1);
}

// The fixed-point sums as doubles (K x 3: P, x0 P, x1 P).
__global__ void soft_finish_kernel(const unsigned long long* __restrict__ sums, int64_t K, int scale_p,
                                   int scale_x0, int scale_x1, double* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= K) return;
    const unsigned long long* s = sums + 6 * i;
    out[i] = fixed_value(s[0], s[1], scale_p);
    out[K + i] = fixed_value(s[2], s[3], scale_x0);
    out[2 * K + i] = fixed_value(s[4], s[5], scale_x1);
}

// ---------------------------------------------------------------- k-means initial assignment

// The Hartigan-Wong squared distance (the engine of the exact path): from +0, coordinate by
// coordinate.
__device__ __forceinline__ double kmeans_distance(double p0, double p1, double q0, double q1) {
    double s = 0.0;
    const double t0 = p0 - q0;
    s = s + t0 * t0;
    const double t1 = p1 - q1;
    s = s + t1 * t1;
    return s;
}

// The nearest and second nearest center of each point: the two least (distance, index) pairs, as
// the scan of the engine keeps them (centers staged in shared memory).
__global__ void nearest_two_kernel(const double* __restrict__ x, int64_t m, const double* __restrict__ c, int64_t k,
                                   int64_t* __restrict__ own, int64_t* __restrict__ second) {
    __shared__ double staged[2 * kThreads];
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const double p0 = i < m ? x[2 * i] : 0.0, p1 = i < m ? x[2 * i + 1] : 0.0;
    double dn = CUDART_INF, dx = CUDART_INF;
    int64_t nearest = -1, next = -1;
    for (int64_t l0 = 0; l0 < k; l0 += kThreads) {
        __syncthreads();
        if (l0 + threadIdx.x < k) {
            staged[2 * threadIdx.x] = c[2 * (l0 + threadIdx.x)];
            staged[2 * threadIdx.x + 1] = c[2 * (l0 + threadIdx.x) + 1];
        }
        __syncthreads();
        if (i >= m) continue;
        const int64_t l1 = l0 + kThreads < k ? l0 + kThreads : k;
        for (int64_t l = l0; l < l1; ++l) {
            const double dl = kmeans_distance(p0, p1, staged[2 * (l - l0)], staged[2 * (l - l0) + 1]);
            // increasing l: a later center takes a place only with a strictly smaller distance
            if (nearest < 0 || dl < dn) {
                dx = dn;
                next = nearest;
                dn = dl;
                nearest = l;
            } else if (next < 0 || dl < dx) {
                dx = dl;
                next = l;
            }
        }
    }
    if (i >= m) return;
    own[i] = nearest;
    second[i] = next;
}

// ---------------------------------------------------------------- minimum spanning forest

// The tail of C^T C of the exact path on the device (ProductTail): dot (count x K, column-major) for the
// rows from first on (first = K without a tail).
struct TailView {
    const double* dot;
    int64_t first;
    int64_t count;
};

// The weight of the pair (v, u) of the principal points (K x 3: c0, c1, norm_c): the cost of
// SimplePPT as the exact path forms it (tree_cost: (norm_c[v] + norm_c[u]) - 2 c_r.c_c for r = max(v, u),
// c = min(v, u), with the FMA chain or the tail of C^T C), or (for the largest edge of connect_tips) the
// Euclidean distance. Symmetric bit for bit. 0 means no edge.
template <bool Euclidean>
__device__ __forceinline__ double pair_weight(const double* __restrict__ points, const TailView& tail, int v, int u) {
    const double* a = points + 3 * v;
    const double* b = points + 3 * u;
    if (Euclidean) {
        double s = 0.0;
        const double t0 = a[0] - b[0];
        s += t0 * t0;
        const double t1 = a[1] - b[1];
        s += t1 * t1;
        return sqrt(s);
    }
    const int r = max(v, u), c = min(v, u);
    const double dot = r >= tail.first ? tail.dot[(r - tail.first) + static_cast<int64_t>(c) * tail.count]
                                       : fma(b[1], a[1], b[0] * a[0]);
    return (a[2] + b[2]) - 2.0 * dot;
}

// The edges are ordered by (weight, smaller end, larger end), a strict order, so Boruvka's
// lightest edges of the components form a forest and the result is the minimum spanning forest of
// that order (the minimum spanning forest when the weights are distinct).
__device__ __forceinline__ bool lighter(double w, int a, int b, double best_w, int best_a, int best_b) {
    if (best_a < 0) return true;
    if (w != best_w) return w < best_w;
    if (a != best_a) return a < best_a;
    return b < best_b;
}

__device__ __forceinline__ unsigned long long order_bits(double w) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(w));
    return (bits >> 63) ? ~bits : (bits | 0x8000000000000000ull);
}

// One warp per vertex: its lightest edge to another component.
template <bool Euclidean>
__global__ void lightest_edge_kernel(const double* __restrict__ points, TailView tail, int K,
                                     const int* __restrict__ comp, double* __restrict__ best_w,
                                     int* __restrict__ best_u) {
    const int warp = static_cast<int>((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= K) return;
    const int v = warp, cv = comp[v];
    double w_best = 0.0;
    int a_best = -1, b_best = -1;
    for (int u = lane; u < K; u += 32) {
        if (comp[u] == cv) continue;
        const double w = pair_weight<Euclidean>(points, tail, v, u);
        if (w == 0.0) continue;
        const int a = min(u, v), b = max(u, v);
        if (lighter(w, a, b, w_best, a_best, b_best)) {
            w_best = w;
            a_best = a;
            b_best = b;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double w = __shfl_down_sync(0xffffffffu, w_best, offset);
        const int a = __shfl_down_sync(0xffffffffu, a_best, offset);
        const int b = __shfl_down_sync(0xffffffffu, b_best, offset);
        if (a >= 0 && lighter(w, a, b, w_best, a_best, b_best)) {
            w_best = w;
            a_best = a;
            b_best = b;
        }
    }
    if (lane == 0) {
        best_w[v] = w_best;
        best_u[v] = a_best < 0 ? -1 : (a_best == v ? b_best : a_best);
    }
}

// The lightest edge of each component (keyed by its root): first the weight, then the pair.
__global__ void component_weight_kernel(int K, const int* __restrict__ comp, const double* __restrict__ best_w,
                                        const int* __restrict__ best_u, unsigned long long* __restrict__ key) {
    const int v = static_cast<int>(static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    if (v >= K || best_u[v] < 0) return;
    atomicMin(key + 2 * comp[v], order_bits(best_w[v]));
}

__global__ void component_pair_kernel(int K, const int* __restrict__ comp, const double* __restrict__ best_w,
                                      const int* __restrict__ best_u, unsigned long long* __restrict__ key) {
    const int v = static_cast<int>(static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    if (v >= K || best_u[v] < 0) return;
    const int c = comp[v];
    if (order_bits(best_w[v]) != key[2 * c]) return;
    const unsigned long long a = static_cast<unsigned long long>(min(v, best_u[v]));
    const unsigned long long b = static_cast<unsigned long long>(max(v, best_u[v]));
    atomicMin(key + 2 * c + 1, (a << 32) | b);
}

// Whether the spanning forest is the only minimum spanning forest: a pair (u, v) outside the
// forest with a non-zero weight equal to the largest weight on the forest path between u and v
// could replace that edge. One warp per u, the pairs v > u in the same tree. The path maxima come
// from binary lifting (levels x K tables of ancestors and of the largest weight up to them).
__global__ void alternative_edge_kernel(const double* __restrict__ points, TailView tail, int K, int levels,
                                        const int* __restrict__ comp, const int* __restrict__ depth,
                                        const int* __restrict__ up, const double* __restrict__ top,
                                        int* __restrict__ found) {
    const int u = static_cast<int>((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (u >= K) return;
    for (int v = u + 1 + lane; v < K; v += 32) {
        if (comp[v] != comp[u]) continue;
        if (up[u] == v || up[v] == u) continue;                  // a forest edge
        const double w = pair_weight<false>(points, tail, u, v);
        if (w == 0.0) continue;
        int a = u, b = v;
        double largest = -CUDART_INF;
        if (depth[a] < depth[b]) {
            const int t = a;
            a = b;
            b = t;
        }
        int diff = depth[a] - depth[b];
        for (int j = 0; diff > 0; ++j, diff >>= 1)
            if (diff & 1) {
                largest = fmax(largest, top[j * K + a]);
                a = up[j * K + a];
            }
        if (a != b) {
            for (int j = levels - 1; j >= 0; --j)
                if (up[j * K + a] != up[j * K + b]) {
                    largest = fmax(largest, fmax(top[j * K + a], top[j * K + b]));
                    a = up[j * K + a];
                    b = up[j * K + b];
                }
            largest = fmax(largest, fmax(top[a], top[b]));
        }
        if (w == largest) atomicOr(found, 1);
    }
}

// The weights pair_weight(r, c) of the rows [r0, r0 + rows) and every column c, row-major.
__global__ void pair_cost_kernel(const double* __restrict__ points, TailView tail, int K, int64_t r0, int64_t rows,
                                 double* __restrict__ out) {
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= rows * K) return;
    const int64_t r = r0 + e / K, c = e % K;
    out[e] = pair_weight<false>(points, tail, static_cast<int>(r), static_cast<int>(c));
}

// ---------------------------------------------------------------- nearest principal point

struct GroupGrid {
    GridView grid;
    int64_t first;       // the first point of the group in the sorted point arrays
};

// The Euclidean distance of the exact path (euclidean_distance_strided): squares summed from +0
// in coordinate order, then the square root.
__device__ __forceinline__ double euclidean(double a0, double a1, double b0, double b1) {
    double s = 0.0;
    const double t0 = a0 - b0;
    s += t0 * t0;
    const double t1 = a1 - b1;
    s += t1 * t1;
    return sqrt(s);
}

// For each cell the nearest point of its group by (distance, place in the group's list): rings
// until the points outside the visited block are farther (with a margin for the rounding of the
// distances) than the best one, so that no outside point ties with it either.
__global__ void nearest_point_kernel(const double* __restrict__ embedding, int64_t cells,
                                     const int64_t* __restrict__ group_of, const GroupGrid* __restrict__ grids,
                                     const double* __restrict__ points, const int64_t* __restrict__ place,
                                     int64_t* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const double z0 = embedding[i], z1 = embedding[i + cells];
    const GroupGrid gg = grids[group_of != nullptr ? group_of[i] : 0];
    const GridView& g = gg.grid;
    const int cx = grid_cell(z0, g.x0, g.inv_h, g.gx), cy = grid_cell(z1, g.y0, g.inv_h, g.gy);
    double best = CUDART_INF;
    int64_t at = -1;
    for (int r = 0;; ++r) {
        for_ring(g, cx, cy, r, [&](int first, int end) {
            for (int j = first; j < end; ++j) {
                const double* p = points + 2 * (gg.first + j);
                const double dd = euclidean(z0, z1, p[0], p[1]);
                const int64_t q = place[gg.first + j];
                if (at < 0 || dd < best || (dd == best && q < at)) {
                    best = dd;
                    at = q;
                }
            }
        });
        bool covers = false;
        const double bound = ring_bound(g, z0, z1, cx, cy, r, &covers);
        if (covers || (at >= 0 && best < bound * (1.0 - 0x1p-40))) break;
    }
    out[i] = at;
}

// ---------------------------------------------------------------- Annoy index search

// A node of the Annoy index (32-bit ids, binary32, Euclidean, two dimensions): 24 bytes, as the
// index of the exact path stores it.
struct AnnoyNode {
    int32_t n_descendants;
    float a;
    int32_t children[2];
    float v[2];
};
static_assert(sizeof(AnnoyNode) == 24, "Annoy node layout");

// ---------------------------------------------------------------- exact nearest neighbors (opt-in)

// Annoy's binary32 squared distance from the query q to the item p.
__device__ __forceinline__ float annoy_distance(float q0, float q1, float p0, float p1) {
    const float t0 = q0 - p0;
    float d = 0.0f;
    d += t0 * t0;
    const float t1 = q1 - p1;
    d += t1 * t1;
    return d;
}

// The k nearest points of the points at positions first .. first + count - 1 of the points sorted
// by grid cell (with their indices), by local position (k values each), in
// increasing (binary32 squared distance, index) order. A point outside the visited block has a
// true squared distance D of at least bound^2 and a binary32 one of at least D (1 - 2^-24)^4 - 2^-149
// (the difference, the two squares and their sum each rounded once: a relative error of at most 2^-24,
// or below the normal range an exact difference or sum and an absolute error of at most 2^-150 in a
// square; the coordinates are at most 2^62 in magnitude, so nothing overflows), which is more than
// bound^2 (1 - 2^-20) - 2^-147: so the search stops when the k-th is below that, at every scale, and
// otherwise visits the next ring. (Where every distance of a partition is +0, exact_neighbors takes
// the first k cells on the host.)
__global__ void grid_knn_kernel(const float2* __restrict__ points, const int32_t* __restrict__ ids, int64_t first,
                                int64_t queries, GridView g, int k, int32_t* __restrict__ idx, float* __restrict__ dist) {
    const int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= queries) return;
    const int64_t t = first + local;
    const float2 q = points[t];
    const double qx = q.x, qy = q.y;
    const int cx = grid_cell(qx, g.x0, g.inv_h, g.gx), cy = grid_cell(qy, g.y0, g.inv_h, g.gy);
    float best_d[kMaxNeighbors];
    int32_t best_i[kMaxNeighbors];
    int count = 0;
    for (int r = 0;; ++r) {
        for_ring(g, cx, cy, r, [&](int begin, int end) {
            for (int j = begin; j < end; ++j) {
                const float2 p = points[j];
                const float dj = annoy_distance(q.x, q.y, p.x, p.y);
                const int32_t ij = ids[j];
                if (count == k && !(dj < best_d[k - 1] || (dj == best_d[k - 1] && ij < best_i[k - 1]))) continue;
                int at = count < k ? count++ : k - 1;
                while (at > 0 && (dj < best_d[at - 1] || (dj == best_d[at - 1] && ij < best_i[at - 1]))) {
                    best_d[at] = best_d[at - 1];
                    best_i[at] = best_i[at - 1];
                    --at;
                }
                best_d[at] = dj;
                best_i[at] = ij;
            }
        });
        bool covers = false;
        const double bound = ring_bound(g, qx, qy, cx, cy, r, &covers);
        if (covers) break;
        if (count == k && static_cast<double>(best_d[k - 1]) < bound * bound * (1.0 - 0x1p-20) - 0x1p-147) break;
    }
    for (int j = 0; j < k; ++j) {
        idx[local * k + j] = best_i[j] + 1;
        dist[local * k + j] = sqrtf(fmaxf(best_d[j], 0.0f));
    }
}

// One index of a search: its nodes and roots in the arrays of the search, and its query.
struct AnnoyIndexView {
    int64_t node_first, root_first;
    int64_t items, leaf_capacity, n_roots, k, search_k;
};

struct AnnoyArgs {
    const AnnoyNode* all_nodes;
    const int32_t* all_roots;
    const AnnoyIndexView* indices;
    const int32_t* index_of;     // the index of each query of the batch
    const float* queries;        // the query vectors (2 per query) of the batch
    int64_t count, k_stride;     // queries; result places per query (the largest k)
    int64_t heap_capacity;       // heap places of each query (a multiple of 8)
    uint2* heap;                 // count x heap_capacity (priority bits, node id)
    int32_t* idx;                // count x k
    float* dist;
    int32_t* found;              // count; -1: the heap overflowed (the query runs again with a larger heap)
};

// (d, id) pairs as std::pair<float, int32_t> orders them
__device__ __forceinline__ bool pair_less(float d1, int32_t i1, float d2, int32_t i2) {
    return d1 < d2 || (!(d2 < d1) && i1 < i2);
}

__device__ __forceinline__ bool entry_less(uint2 a, uint2 b) {
    return pair_less(__uint_as_float(a.x), static_cast<int32_t>(a.y), __uint_as_float(b.x), static_cast<int32_t>(b.y));
}

// The search of QueryIndex::query in annoy_knn.cpp: the walk over the trees with a max-heap of
// (priority, node) pairs ordered as std::pair orders them (a total order: two equal pairs are the same
// node with the same priority, so their order changes nothing; an item that two trees reach directly
// is pushed twice, with equal or ±0 priorities, and counts as a candidate each time, as in the
// release), so every max-heap pops them in the same order as the binary heap of the release, until the
// candidates (with repeats) number search_k, then the k least (distance, item) pairs of the distinct
// candidates, with the binary32 margins and distances of the index. The heap of a query is 8-ary
// (the children of place p at 8 p + 1 .. 8 p + 8): its first nine places (the root and its children,
// which every pop reads) in shared memory, one column for each thread, and the others in device memory,
// contiguous per query and shifted by 7 places, so that the children of a place fill one 64-byte line.
// Launched with kThreads threads in a block (the columns of the shared places).
__global__ void __launch_bounds__(kThreads) annoy_search_kernel(AnnoyArgs a) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= a.count) return;
    const AnnoyIndexView view = a.indices[a.index_of[t]];
    const AnnoyNode* nodes = a.all_nodes + view.node_first;
    const int32_t* roots = a.all_roots + view.root_first;
    const float q0 = a.queries[2 * t], q1 = a.queries[2 * t + 1];
    uint2* deep = a.heap + t * a.heap_capacity + 7;
    const int64_t places = a.heap_capacity - 7;
    __shared__ uint2 top[9][kThreads];
    struct Heap {
        uint2* deep;
        uint2 (*top)[kThreads];
        int lane;
        __device__ __forceinline__ uint2 get(int64_t p) const { return p < 9 ? top[p][lane] : deep[p]; }
        __device__ __forceinline__ void set(int64_t p, uint2 e) const { if (p < 9) top[p][lane] = e; else deep[p] = e; }
    } heap{deep, top, static_cast<int>(threadIdx.x)};
    int64_t size = 0;
    auto push = [&](float d, int32_t id) {
        const uint2 e = make_uint2(__float_as_uint(d), static_cast<uint32_t>(id));
        int64_t at = size++;
        while (at > 0) {
            const int64_t parent = (at - 1) / 8;
            const uint2 pe = heap.get(parent);
            if (!entry_less(pe, e)) break;
            heap.set(at, pe);
            at = parent;
        }
        heap.set(at, e);
    };
    if (view.n_roots + 2 > places) {
        a.found[t] = -1;   // (the heap of the batch cannot hold the roots: a larger one)
        return;
    }
    for (int64_t r = 0; r < view.n_roots; ++r) push(CUDART_INF_F, roots[r]);
    float best_d[kMaxNeighbors];
    int32_t best_i[kMaxNeighbors];
    int filled = 0;
    const int k = static_cast<int>(view.k);
    auto consider = [&](int32_t j) {
        const AnnoyNode* item = nodes + j;
        const float t0 = q0 - item->v[0];
        float dj = 0.0f;
        dj += t0 * t0;
        const float t1 = q1 - item->v[1];
        dj += t1 * t1;
        if (filled == k && !pair_less(dj, j, best_d[k - 1], best_i[k - 1])) return;
        for (int f = 0; f < filled; ++f)
            if (best_d[f] == dj && best_i[f] == j) return;           // the same item from another tree
        int at = filled < k ? filled++ : k - 1;
        while (at > 0 && pair_less(dj, j, best_d[at - 1], best_i[at - 1])) {
            best_d[at] = best_d[at - 1];
            best_i[at] = best_i[at - 1];
            --at;
        }
        best_d[at] = dj;
        best_i[at] = j;
    };
    int64_t candidates = 0;
    while (candidates < view.search_k && size > 0) {
        const uint2 top_entry = heap.get(0);
        const float d = __uint_as_float(top_entry.x);
        const int32_t id = static_cast<int32_t>(top_entry.y);
        --size;
        if (size > 0) {
            // the last entry sifted down from the root
            const uint2 moving = heap.get(size);
            int64_t at = 0;
            for (;;) {
                const int64_t first = 8 * at + 1;
                if (first >= size) break;
                const int64_t stop = first + 8 < size ? first + 8 : size;
                int64_t child = first;
                uint2 ce = heap.get(first);
                for (int64_t c = first + 1; c < stop; ++c) {
                    const uint2 e = heap.get(c);
                    if (entry_less(ce, e)) {
                        ce = e;
                        child = c;
                    }
                }
                if (!entry_less(moving, ce)) break;
                heap.set(at, ce);
                at = child;
            }
            heap.set(at, moving);
        }
        const AnnoyNode node = nodes[id];
        if (node.n_descendants == 1 && id < view.items) {
            ++candidates;
            consider(id);
        } else if (node.n_descendants <= view.leaf_capacity) {
            // the ids of a leaf from the place of the child ids on, over the vector (Annoy's layout):
            // copied from the bytes of the node
            int32_t members[4];
            memcpy(members, reinterpret_cast<const unsigned char*>(nodes + id) + offsetof(AnnoyNode, children),
                   sizeof members);
            for (int32_t c = 0; c < node.n_descendants; ++c) consider(members[c]);
            candidates += node.n_descendants;
        } else {
            if (size + 2 > places) {
                a.found[t] = -1;
                return;
            }
            float s = 0.0f;
            s += node.v[0] * q0;
            s += node.v[1] * q1;
            const float margin = node.a + s;
            const float minus = -margin;
            push(margin < d ? margin : d, node.children[1]);
            push(minus < d ? minus : d, node.children[0]);
        }
    }
    for (int j = 0; j < filled; ++j) {
        a.idx[t * a.k_stride + j] = best_i[j] + 1;
        a.dist[t * a.k_stride + j] = sqrtf(fmaxf(best_d[j], 0.0f));
    }
    a.found[t] = filled;
}

// An entry of the heap of annoy_search_warp_kernel as one 64-bit key in the order of entry_less: the
// priority as order-preserving bits (-0 as +0, which that order takes as equal; the priorities are never
// NaN), then the node id (at least 0). A key of 0 is below every entry.
__device__ __forceinline__ unsigned long long entry_key(float d, int32_t id) {
    uint32_t b = __float_as_uint(d == 0.0f ? 0.0f : d);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<unsigned long long>(b) << 32) | static_cast<uint32_t>(id);
}

__device__ __forceinline__ float key_priority(unsigned long long key) {
    uint32_t b = static_cast<uint32_t>(key >> 32);
    b = (b & 0x80000000u) ? (b & 0x7fffffffu) : ~b;
    return __uint_as_float(b);
}

// annoy_search_kernel with one warp for each query: the 8-ary heap of the query in shared memory
// (a.heap_capacity places, at most kWarpHeap, shifted by 7 as there, entries as entry_key; a query whose
// heap would outgrow them gets found = -1 and runs again in annoy_search_kernel), the eight children of a
// place compared in eight lanes, the items of a leaf in as many lanes, the nodes of the pushed children
// fetched ahead, and the k least (distance, item) pairs held one in each lane in their order. The walk, the
// candidates and the pairs are those of annoy_search_kernel.
__global__ void __launch_bounds__(32 * kWarpQueries) annoy_search_warp_kernel(AnnoyArgs a) {
    __shared__ unsigned long long heaps[kWarpQueries][kWarpHeap];
    constexpr unsigned all = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int64_t t = static_cast<int64_t>(blockIdx.x) * kWarpQueries + warp;
    if (t >= a.count) return;   // (the whole warp)
    const AnnoyIndexView view = a.indices[a.index_of[t]];
    const AnnoyNode* nodes = a.all_nodes + view.node_first;
    const int32_t* roots = a.all_roots + view.root_first;
    const float q0 = a.queries[2 * t], q1 = a.queries[2 * t + 1];
    unsigned long long* heap = heaps[warp] + 7;
    const int places = static_cast<int>(a.heap_capacity) - 7;   // (at most kWarpHeap - 7)
    int size = 0;
    // a push: the entry sifted up from the new place (lane 0)
    auto push = [&](unsigned long long e) {
        if (lane == 0) {
            int at = size;
            while (at > 0) {
                const int parent = (at - 1) >> 3;
                const unsigned long long pk = heap[parent];
                if (!(pk < e)) break;
                heap[at] = pk;
                at = parent;
            }
            heap[at] = e;
        }
        ++size;
        __syncwarp();
    };
    if (view.n_roots + 2 > places) {
        if (lane == 0) a.found[t] = -1;
        return;
    }
    for (int64_t r = 0; r < view.n_roots; ++r) push(entry_key(CUDART_INF_F, roots[r]));
    // the k least pairs: lane j holds the pair of rank j (j < filled)
    float best_d = 0.0f;
    int32_t best_i = 0;
    int filled = 0;
    const int k = static_cast<int>(view.k);
    auto consider = [&](float dj, int32_t j) {
        const bool held = lane < filled;
        if (__any_sync(all, held && best_d == dj && best_i == j)) return;   // the same item from another tree
        const int rank = __popc(__ballot_sync(all, held && pair_less(best_d, best_i, dj, j)));
        if (rank >= k) return;
        const float up_d = __shfl_up_sync(all, best_d, 1);
        const int32_t up_i = __shfl_up_sync(all, best_i, 1);
        if (lane > rank && lane <= filled && lane < k) {
            best_d = up_d;
            best_i = up_i;
        }
        if (lane == rank) {
            best_d = dj;
            best_i = j;
        }
        filled = filled < k ? filled + 1 : k;
    };
    int64_t candidates = 0;
    while (candidates < view.search_k && size > 0) {
        const unsigned long long top = heap[0];
        const float d = key_priority(top);
        const int32_t id = static_cast<int32_t>(static_cast<uint32_t>(top));
        const AnnoyNode node = nodes[id];   // (in flight while the heap is restored)
        --size;
        const unsigned long long moving = size > 0 ? heap[size] : 0ull;
        __syncwarp();   // (the top and the last entry are read before the heap is written)
        if (size > 0) {
            // the last entry sifted down from the root: the eight children of a place in lanes 0..7
            int at = 0;
            for (;;) {
                const int first = 8 * at + 1;
                if (first >= size) break;
                const int c = first + lane;
                const unsigned long long key = lane < 8 && c < size ? heap[c] : 0ull;
                unsigned long long most = key;
                for (int width = 1; width < 8; width *= 2) {
                    const unsigned long long other = __shfl_xor_sync(all, most, width);
                    most = other > most ? other : most;
                }
                const unsigned hit = __ballot_sync(all, lane < 8 && key != 0ull && key == most);
                most = __shfl_sync(all, most, 0);
                if (!(moving < most)) break;
                if (lane == 0) heap[at] = most;
                at = first + __ffs(hit) - 1;
            }
            if (lane == 0) heap[at] = moving;
            __syncwarp();
        }
        if (node.n_descendants == 1 && id < view.items) {
            ++candidates;
            const float t0 = q0 - node.v[0];
            float dj = 0.0f;
            dj += t0 * t0;
            const float t1 = q1 - node.v[1];
            dj += t1 * t1;
            consider(dj, id);
        } else if (node.n_descendants <= view.leaf_capacity) {
            // the ids of a leaf from the place of the child ids on (Annoy's layout), one in each lane
            const int n = node.n_descendants;
            int32_t member = 0;
            float dj = 0.0f;
            if (lane < n) {
                memcpy(&member, reinterpret_cast<const unsigned char*>(nodes + id) + offsetof(AnnoyNode, children) +
                                    sizeof(int32_t) * lane,
                       sizeof member);
                const AnnoyNode item = nodes[member];
                const float t0 = q0 - item.v[0];
                dj += t0 * t0;
                const float t1 = q1 - item.v[1];
                dj += t1 * t1;
            }
            for (int c = 0; c < n; ++c) consider(__shfl_sync(all, dj, c), __shfl_sync(all, member, c));
            candidates += n;
        } else {
            if (size + 2 > places) {
                if (lane == 0) a.found[t] = -1;
                return;
            }
            if (lane < 2) {
                const AnnoyNode* child = nodes + node.children[lane];
                asm volatile("prefetch.global.L1 [%0];" ::"l"(child));
            }
            float s = 0.0f;
            s += node.v[0] * q0;
            s += node.v[1] * q1;
            const float margin = node.a + s;
            const float minus = -margin;
            push(entry_key(margin < d ? margin : d, node.children[1]));
            push(entry_key(minus < d ? minus : d, node.children[0]));
        }
    }
    if (lane < filled) {
        a.idx[t * a.k_stride + lane] = best_i + 1;
        a.dist[t * a.k_stride + lane] = sqrtf(fmaxf(best_d, 0.0f));
    }
    if (lane == 0) a.found[t] = filled;
}

template <class T>
T* device_data(torch::Tensor& t) {
    return reinterpret_cast<T*>(t.data_ptr());
}

void upload(void* device, const void* host, size_t bytes, cudaStream_t stream) {
    if (bytes > 0) C10_CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
}

void download(void* host, const void* device, size_t bytes, cudaStream_t stream) {
    if (bytes > 0) C10_CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
}

// The buffers of a step as the parts of one block of the allocator, in the order of its plan
// (plan_batch: the held parts, then the parts of the items): a block of one to ten MiB would take a
// segment of 20 MiB for itself, and the parts of several blocks could split between the pools of the
// allocator beside the segments that the steps before left in its cache, so one block takes every part.
// Each part is 256-byte aligned.
class BlockParts {
public:
    static int64_t part_bytes(int64_t bytes) { return (std::max<int64_t>(bytes, 8) + 255) / 256 * 256; }

    BlockParts(const std::vector<int64_t>& bytes, const torch::TensorOptions& options) {
        int64_t total = 0;
        for (const int64_t b : bytes) total += part_bytes(b);
        block_ = torch::empty({std::max<int64_t>(total, 256)}, options.dtype(torch::kUInt8));
    }

    // The parts inside `region`, a part of another block (uint8) that holds at least their bytes.
    explicit BlockParts(torch::Tensor region) : block_(std::move(region)) {}

    static int64_t total_bytes(const std::vector<int64_t>& bytes) {
        int64_t total = 0;
        for (const int64_t b : bytes) total += part_bytes(b);
        return total;
    }

    // The next part: `count` values of `type` (the parts in the order of the plan).
    torch::Tensor take(int64_t count, c10::ScalarType type) {
        const int64_t size = static_cast<int64_t>(c10::elementSize(type));
        const int64_t bytes = std::max<int64_t>(count, 1) * size;
        torch::Tensor part = block_.narrow(0, at_, bytes).view(type);
        at_ += part_bytes(count * size);
        return count == 0 ? part.narrow(0, 0, 0) : part;
    }

private:
    torch::Tensor block_;
    int64_t at_ = 0;
};

class CudaEngine final : public tnx_traj::mgraph::device::Engine {
public:
    // (the test switches are read and checked here, before any step: an invalid value raises before the call
    // computes anything)
    explicit CudaEngine(c10::DeviceIndex device)
        : device_(device), batch_bound_(batch_bound()), heap_start_(annoy_heap_start()), warp_heap_(warp_heap()),
          warp_heap_set_(tenex_hooks::get("monocle3_cuda_warp_heap") != nullptr), dense_trees_(dense_trees_switch()) {}

    bool dense_trees() const override { return dense_trees_; }

    void soft_cells(const double* X, const double* norm_x, int64_t m) override {
        TORCH_CHECK(m <= std::numeric_limits<int32_t>::max(), "Monocle 3 (CUDA): too many cells");
        m_ = m;
        // the box of the cells and their order on a grid (coherent searches of neighboring threads)
        cell_lo_[0] = cell_lo_[1] = std::numeric_limits<double>::infinity();
        cell_hi_[0] = cell_hi_[1] = -std::numeric_limits<double>::infinity();
        double largest[2] = {0.0, 0.0};
        largest_norm_x_ = 0.0;
        for (int64_t i = 0; i < m; ++i) {
            for (int a = 0; a < 2; ++a) {
                cell_lo_[a] = std::min(cell_lo_[a], X[2 * i + a]);
                cell_hi_[a] = std::max(cell_hi_[a], X[2 * i + a]);
                largest[a] = std::max(largest[a], std::fabs(X[2 * i + a]));
            }
            largest_norm_x_ = std::max(largest_norm_x_, norm_x[i]);
        }
        const HostGrid grid = build_grid(X, X + 1, 2, m, cell_lo_[0], cell_lo_[1], cell_hi_[0], cell_hi_[1], 8.0);
        cell_order_ = grid.order;
        host_cells_.resize(static_cast<size_t>(3 * m));
        for (int64_t t = 0; t < m; ++t) {
            const int64_t i = grid.order[t];
            host_cells_[3 * t] = X[2 * i];
            host_cells_[3 * t + 1] = X[2 * i + 1];
            host_cells_[3 * t + 2] = norm_x[i];
        }
        scale_p_ = fixed_scale(1, m);
        scale_x0_ = fixed_scale(exponent_above(largest[0]) + 1, m);
        scale_x1_ = fixed_scale(exponent_above(largest[1]) + 1, m);
        cells_ = torch::Tensor();
        log_terms_ = torch::Tensor();
        tree_scratch_ = torch::Tensor();
        batch_ = 0;
        capacity_ = grid_capacity_ = 0;
    }

    void end_soft() override {
        points_ = torch::Tensor();
        point_ids_ = torch::Tensor();
        start_ = torch::Tensor();
        sums_ = torch::Tensor();
        results_ = torch::Tensor();
        cells_ = torch::Tensor();
        log_terms_ = torch::Tensor();
        tree_scratch_ = torch::Tensor();
        capacity_ = grid_capacity_ = 0;
        batch_ = 0;
    }

    void soft_assign(const double* C, const double* norm_c, int64_t K, double sigma, SoftSums* out) override {
        TORCH_CHECK(K >= 1 && K <= std::numeric_limits<int32_t>::max() / 8, "Monocle 3 (CUDA): too many principal points");
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        // the grid of the principal points over the box of the cells and the points
        double lo[2] = {cell_lo_[0], cell_lo_[1]}, hi[2] = {cell_hi_[0], cell_hi_[1]};
        double largest_norm_c = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            for (int a = 0; a < 2; ++a) {
                lo[a] = std::min(lo[a], C[2 * k + a]);
                hi[a] = std::max(hi[a], C[2 * k + a]);
            }
            largest_norm_c = std::max(largest_norm_c, norm_c[k]);
        }
        TORCH_CHECK(!tnx_traj::mgraph::device::near_overflow(largest_norm_x_, largest_norm_c),
                    "Monocle 3 (CUDA): the soft assignment of norms near the overflow");
        TORCH_CHECK(sigma > 0.0, "Monocle 3 (CUDA): the soft assignment needs a positive sigma");
        const HostGrid grid = build_grid(C, C + 1, 2, K, lo[0], lo[1], hi[0], hi[1], 2.0);
        const int64_t cells = static_cast<int64_t>(grid.start.size());
        if (K > capacity_ || cells > grid_capacity_ || batch_ == 0) {
            // the principal points, their grid and sums (all at once: every cell reads them), the buffers of
            // the spanning-tree steps of the next iterations (they run while these buffers are held, so the
            // plan counts them), then the cells in batches (all of them at once when they fit: they stay on
            // the device)
            capacity_ = std::max(K, capacity_);
            grid_capacity_ = std::max(cells, grid_capacity_);
            points_ = torch::Tensor();
            point_ids_ = torch::Tensor();
            start_ = torch::Tensor();
            sums_ = torch::Tensor();
            results_ = torch::Tensor();
            cells_ = torch::Tensor();
            log_terms_ = torch::Tensor();
            tree_scratch_ = torch::Tensor();
            const std::vector<int64_t> held = {static_cast<int64_t>(sizeof(double) * 3 * capacity_),
                                               static_cast<int64_t>(sizeof(int32_t) * capacity_),
                                               static_cast<int64_t>(sizeof(int32_t) * grid_capacity_),
                                               static_cast<int64_t>(sizeof(int64_t) * (6 * capacity_ + 2)),
                                               static_cast<int64_t>(sizeof(double) * 3 * capacity_),
                                               tree_step_bytes(capacity_)};
            batch_ = plan_batch("the soft assignment of SimplePPT (CUDA)", m_, held,
                                {static_cast<int64_t>(sizeof(double) * 3), static_cast<int64_t>(sizeof(double))});
            BlockParts parts({held[0], held[1], held[2], held[3], held[4], held[5],
                              static_cast<int64_t>(sizeof(double)) * 3 * batch_, static_cast<int64_t>(sizeof(double)) * batch_},
                             options);
            points_ = parts.take(3 * capacity_, torch::kFloat64);
            point_ids_ = parts.take(capacity_, torch::kInt32);
            start_ = parts.take(grid_capacity_, torch::kInt32);
            sums_ = parts.take(6 * capacity_ + 2, torch::kInt64);
            results_ = parts.take(3 * capacity_, torch::kFloat64);
            tree_scratch_ = parts.take(held[5], torch::kUInt8);
            cells_ = parts.take(3 * batch_, torch::kFloat64);
            log_terms_ = parts.take(batch_, torch::kFloat64);
            if (batch_ == m_)
                upload(cells_.data_ptr(), host_cells_.data(), sizeof(double) * host_cells_.size(), stream);
        }
        host_points_.resize(static_cast<size_t>(3 * K));
        for (int64_t t = 0; t < K; ++t) {
            const int64_t k = grid.order[t];
            host_points_[3 * t] = C[2 * k];
            host_points_[3 * t + 1] = C[2 * k + 1];
            host_points_[3 * t + 2] = norm_c[k];
        }
        upload(points_.data_ptr(), host_points_.data(), sizeof(double) * host_points_.size(), stream);
        upload(point_ids_.data_ptr(), grid.order.data(), sizeof(int32_t) * K, stream);
        upload(start_.data_ptr(), grid.start.data(), sizeof(int32_t) * grid.start.size(), stream);
        C10_CUDA_CHECK(cudaMemsetAsync(sums_.data_ptr(), 0, sizeof(int64_t) * (6 * K + 2), stream));
        SoftArgs args;
        args.points = device_data<double>(points_);
        args.point_ids = device_data<int32_t>(point_ids_);
        args.grid = GridView{grid.x0, grid.y0, grid.h, 1.0 / grid.h, grid.margin, grid.gx, grid.gy,
                             device_data<int32_t>(start_)};
        args.sigma = sigma;
        // (the binary64 weights: the binary32 form of the device code was no faster on the 2080 Ti and the A5000, and
        // outside Tier 1 on two BEELINE-size inputs)
        args.fast = false;
        args.error = 0x1p-48;
        args.largest_norm_c = largest_norm_c;
        args.p_limit = (scale_p_ + 1) * 0.6931471805599453;
        args.scale_p = scale_p_;
        args.scale_x0 = scale_x0_;
        args.scale_x1 = scale_x1_;
        unsigned long long* sums = reinterpret_cast<unsigned long long*>(sums_.data_ptr());
        args.sums = sums;
        args.log_terms = device_data<double>(log_terms_);
        args.flags = reinterpret_cast<int*>(sums + 6 * K);
        args.cells = device_data<double>(cells_);
        host_log_terms_.resize(static_cast<size_t>(m_));
        std::vector<double> batch_terms(static_cast<size_t>(batch_));
        monocle3_plan::record(monocle3_plan::report().soft_assign, m_, batch_);
        for (int64_t t0 = 0; t0 < m_; t0 += batch_) {
            const int64_t count = std::min(batch_, m_ - t0);
            if (batch_ < m_)
                upload(cells_.data_ptr(), host_cells_.data() + 3 * t0, sizeof(double) * 3 * count, stream);
            args.m = count;
            soft_assign_kernel<<<blocks_for(count), kThreads, 0, stream>>>(args);
            check_launch();
            download(batch_terms.data(), log_terms_.data_ptr(), sizeof(double) * count, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int64_t t = 0; t < count; ++t) host_log_terms_[cell_order_[t0 + t]] = batch_terms[t];
        }
        soft_finish_kernel<<<blocks_for(K), kThreads, 0, stream>>>(sums, K, scale_p_, scale_x0_, scale_x1_,
                                                                  device_data<double>(results_));
        check_launch();
        host_results_.resize(static_cast<size_t>(3 * K));
        int flags[2] = {0, 0};
        download(host_results_.data(), results_.data_ptr(), sizeof(double) * host_results_.size(), stream);
        download(flags, sums + 6 * K, sizeof(flags), stream);
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        out->col_p.assign(host_results_.begin(), host_results_.begin() + K);
        out->xp.resize(static_cast<size_t>(2 * K));
        for (int64_t k = 0; k < K; ++k) {
            out->xp[2 * k] = host_results_[K + k];
            out->xp[2 * k + 1] = host_results_[2 * K + k];
        }
        // the objective: the sum of the exact path over the terms in cell order (binary80 and its rounding to
        // binary64, so a sum beyond the binary64 range and an infinite term give the infinity of the exact path)
        out->log_total = tnx_traj::ppt::extended_sum_all(host_log_terms_.data(), m_);
        // (every distance is finite, near_overflow; the flag of the kernel checks it)
        out->finite_distance = flags[0] == 0;
        out->finite_p = flags[1] == 0;
    }


    void exact_neighbors(const double* X, int64_t m, int64_t k, SelfSearch* out) override {
        TORCH_CHECK(k >= 1 && k <= m && k <= kMaxNeighbors, "Monocle 3 (CUDA): neighbor count out of range");
        TORCH_CHECK(m <= std::numeric_limits<int32_t>::max(), "Monocle 3 (CUDA): too many cells");
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        // binary32 coordinates as the Annoy index stores them, and their grid
        std::vector<double> xy(static_cast<size_t>(2 * m));
        constexpr double inf = std::numeric_limits<double>::infinity();
        double lo[2] = {inf, inf}, hi[2] = {-inf, -inf};
        for (int64_t i = 0; i < 2 * m; ++i) {
            xy[i] = static_cast<double>(tnx_traj::mgraph::to_binary32(X[i]));
            lo[i % 2] = std::min(lo[i % 2], xy[i]);
            hi[i % 2] = std::max(hi[i % 2], xy[i]);
        }
        out->m = m;
        out->k = k;
        out->found.assign(static_cast<size_t>(m), static_cast<int32_t>(k));
        // Every binary32 distance is +0 when those of the extent of the box are (the difference, the square
        // and the sum round monotonically): the k nearest of every cell are then the first k cells.
        const float extent[2] = {static_cast<float>(hi[0]) - static_cast<float>(lo[0]),
                                 static_cast<float>(hi[1]) - static_cast<float>(lo[1])};
        if (extent[0] * extent[0] == 0.0f && extent[1] * extent[1] == 0.0f) {
            out->idx.resize(static_cast<size_t>(m * k));
            out->dist.assign(static_cast<size_t>(m * k), 0.0);
            for (int64_t j = 0; j < k; ++j)
                std::fill(out->idx.begin() + j * m, out->idx.begin() + (j + 1) * m, static_cast<int32_t>(j + 1));
            monocle3_plan::record(monocle3_plan::report().exact_search, m, m);
            return;
        }
        const HostGrid grid = build_grid(xy.data(), xy.data() + 1, 2, m, lo[0], lo[1], hi[0], hi[1], 2.0);
        std::vector<float> sorted(static_cast<size_t>(2 * m));
        for (int64_t t = 0; t < m; ++t) {
            sorted[2 * t] = static_cast<float>(xy[2 * grid.order[t]]);
            sorted[2 * t + 1] = static_cast<float>(xy[2 * grid.order[t] + 1]);
        }
        // the cells and their grid stay on the device (every query reads them); the queries go in
        // batches of k neighbors (indices and distances) each
        const std::vector<int64_t> held = {static_cast<int64_t>(sizeof(float) * sorted.size()),
                                           static_cast<int64_t>(sizeof(int32_t) * m),
                                           static_cast<int64_t>(sizeof(int32_t) * grid.start.size())};
        const int64_t batch = plan_batch("the nearest-neighbor search of Monocle 3 (CUDA)", m, held,
                                         {static_cast<int64_t>(sizeof(int32_t) * k), static_cast<int64_t>(sizeof(float) * k)});
        monocle3_plan::record(monocle3_plan::report().exact_search, m, batch);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        BlockParts parts({held[0], held[1], held[2], static_cast<int64_t>(sizeof(int32_t)) * k * batch,
                          static_cast<int64_t>(sizeof(float)) * k * batch},
                         options);
        torch::Tensor points = parts.take(2 * m, torch::kFloat32);
        torch::Tensor ids = parts.take(m, torch::kInt32);
        torch::Tensor start = parts.take(static_cast<int64_t>(grid.start.size()), torch::kInt32);
        torch::Tensor idx = parts.take(k * batch, torch::kInt32);
        torch::Tensor dist = parts.take(k * batch, torch::kFloat32);
        upload(points.data_ptr(), sorted.data(), sizeof(float) * sorted.size(), stream);
        upload(ids.data_ptr(), grid.order.data(), sizeof(int32_t) * grid.order.size(), stream);
        upload(start.data_ptr(), grid.start.data(), sizeof(int32_t) * grid.start.size(), stream);
        const GridView view{grid.x0, grid.y0, grid.h, 1.0 / grid.h, grid.margin, grid.gx, grid.gy,
                            device_data<int32_t>(start)};
        out->idx.resize(static_cast<size_t>(m * k));
        out->dist.resize(static_cast<size_t>(m * k));
        std::vector<int32_t> host_idx(static_cast<size_t>(k * batch));
        std::vector<float> host_dist(static_cast<size_t>(k * batch));
        for (int64_t t0 = 0; t0 < m; t0 += batch) {
            const int64_t count = std::min(batch, m - t0);
            grid_knn_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
                reinterpret_cast<const float2*>(points.data_ptr()), device_data<int32_t>(ids), t0, count, view,
                static_cast<int>(k), device_data<int32_t>(idx), device_data<float>(dist));
            check_launch();
            download(host_idx.data(), idx.data_ptr(), sizeof(int32_t) * k * count, stream);
            download(host_dist.data(), dist.data_ptr(), sizeof(float) * k * count, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int64_t local = 0; local < count; ++local) {
                const int64_t i = grid.order[t0 + local];
                for (int64_t j = 0; j < k; ++j) {
                    out->idx[i + j * m] = host_idx[local * k + j];
                    out->dist[i + j * m] = static_cast<double>(host_dist[local * k + j]);
                }
            }
        }
    }

    void annoy_search(const std::vector<tnx_traj::mgraph::IndexNodes>& indices, std::vector<SelfSearch>* out,
                      std::vector<std::exception_ptr>* errors) override {
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        const int64_t n_indices = static_cast<int64_t>(indices.size());
        out->assign(static_cast<size_t>(n_indices), SelfSearch());
        errors->assign(static_cast<size_t>(n_indices), nullptr);
        // The queries of every index in the order of the grid of its cells (neighboring threads walk
        // nearby parts of the trees); the query vectors are the binary32 rows of the index.
        std::vector<std::vector<int32_t>> order(static_cast<size_t>(n_indices));
        std::vector<std::vector<float>> queries(static_cast<size_t>(n_indices));
        int64_t k_stride = 1;
        std::vector<char> prepared(static_cast<size_t>(n_indices), 0);
        for (int64_t x = 0; x < n_indices; ++x) try {
            // (an error in the preparation of an index is kept for it, as an error of its search)
            const tnx_traj::mgraph::IndexNodes& index = indices[x];
            const int64_t m = index.items, k = index.k;
            TORCH_CHECK(index.node_bytes == static_cast<int64_t>(sizeof(AnnoyNode)) && index.dimension == 2,
                        "Monocle 3 (CUDA): unexpected Annoy node layout");
            TORCH_CHECK(k >= 1 && k <= kMaxNeighbors && m <= std::numeric_limits<int32_t>::max(),
                        "Monocle 3 (CUDA): neighbor count out of range");
            k_stride = std::max(k_stride, k);
            std::vector<double> xy(static_cast<size_t>(2 * m));
            constexpr double inf = std::numeric_limits<double>::infinity();
            double lo[2] = {inf, inf}, hi[2] = {-inf, -inf};
            for (int64_t i = 0; i < 2 * m; ++i) {
                xy[i] = static_cast<double>(tnx_traj::mgraph::to_binary32(index.X[i]));
                lo[i % 2] = std::min(lo[i % 2], xy[i]);
                hi[i % 2] = std::max(hi[i % 2], xy[i]);
            }
            const HostGrid grid = build_grid(xy.data(), xy.data() + 1, 2, m, lo[0], lo[1], hi[0], hi[1], 8.0);
            order[x] = grid.order;
            queries[x].resize(static_cast<size_t>(2 * m));
            for (int64_t t = 0; t < m; ++t) {
                queries[x][2 * t] = static_cast<float>(xy[2 * grid.order[t]]);
                queries[x][2 * t + 1] = static_cast<float>(xy[2 * grid.order[t] + 1]);
            }
            SelfSearch& search = (*out)[x];
            search.m = m;
            search.k = k;
            search.idx.assign(static_cast<size_t>(m * k), 0);
            search.dist.assign(static_cast<size_t>(m * k), 0.0);
            search.found.assign(static_cast<size_t>(m), 0);
            prepared[x] = 1;
        } catch (...) {
            (*errors)[x] = std::current_exception();
        }
        // Rounds of the queries with a heap each: first one warp for each query with its heap in shared
        // memory (annoy_search_warp_kernel, warp_heap_ places, no heap in device memory), then the queries
        // that outgrew theirs again with heaps mostly in device memory (annoy_search_kernel) four times larger,
        // and so on until none does (the walk does not depend on the heap or the kernel); the test switch
        // the hook monocle3_cuda_annoy_heap starts with heaps of its places, mostly in device memory, instead
        // (annoy_heap_start). In each round the indices with queries left are searched
        // together (one launch for all of them) when their trees and every query fit at once, else one
        // index after another, its trees on the device (every query reads all trees of its index; the
        // nodes of one index do not split) and its queries in batches; an index that does not fit alone
        // is refused (its error is kept for it, the others go on), and so is every index of a group whose
        // search fails. The nodes and the buffers of a batch are one block of the allocator (a block of
        // one to ten MiB would take a segment of 20 MiB, which leaves few queries for a batch beside the
        // nodes when the memory is short).
        std::vector<std::vector<int32_t>> pending(static_cast<size_t>(n_indices));
        for (int64_t x = 0; x < n_indices; ++x) {
            if (!prepared[x]) continue;
            pending[x].resize(static_cast<size_t>(indices[x].items));
            std::iota(pending[x].begin(), pending[x].end(), 0);
        }
        // (the first round in shared memory when the test switch is unset and the queries take at most
        // kWarpWaves waves of the warp kernel, else heaps of kAnnoyHeap places, mostly in device memory)
        int64_t all_queries = 0;
        for (int64_t x = 0; x < n_indices; ++x) all_queries += static_cast<int64_t>(pending[x].size());
        bool shared = heap_start_ == 0 && (warp_heap_set_ || all_queries <= kWarpWaves * warp_wave());
        for (int64_t capacity = shared ? warp_heap_ : (heap_start_ == 0 ? kAnnoyHeap : heap_start_);;
             capacity *= 4, shared = false) {
            std::vector<int64_t> left;
            int64_t queries_left = 0;
            for (int64_t x = 0; x < n_indices; ++x)
                if (!pending[x].empty()) {
                    left.push_back(x);
                    queries_left += static_cast<int64_t>(pending[x].size());
                }
            if (left.empty()) break;
            // All the indices of the round in one group when their trees and every query fit at once,
            // else each index alone (its trees and its queries in batches): so a larger room never
            // takes more groups or more batches.
            const bool together =
                tnx_pt::memory::blocks_need({block_bytes(indices, left, queries_left, shared ? 0 : capacity, k_stride)},
                                            device_) <=
                plan_room();
            std::vector<std::vector<int64_t>> groups;
            if (together) groups.push_back(left);
            else
                for (const int64_t x : left) groups.push_back({x});
            int64_t least_group = static_cast<int64_t>(left.size());
            for (const std::vector<int64_t>& group : groups) {
                least_group = std::min<int64_t>(least_group, static_cast<int64_t>(group.size()));
                try {
                    search_group(indices, group, capacity, shared, k_stride, order, queries, &pending, out, stream,
                                 options);
                } catch (...) {
                    for (const int64_t x : group) {
                        (*errors)[x] = std::current_exception();
                        pending[x].clear();
                    }
                }
            }
            // (the most groups of a round, and the least indices of a group)
            monocle3_plan::Step& step = monocle3_plan::report().annoy_groups;
            step.pieces = std::max<int64_t>(step.pieces, static_cast<int64_t>(groups.size()));
            step.rows = step.rows == 0 ? least_group : std::min(step.rows, least_group);
        }
    }

    static int64_t aligned(int64_t bytes) { return (bytes + 255) / 256 * 256; }

    // The bytes of one query of a batch: its vector, its index, its heap, its neighbors, distances and
    // count.
    static int64_t query_bytes(int64_t capacity, int64_t k_stride) {
        return static_cast<int64_t>(sizeof(float) * 2 + sizeof(int32_t) + sizeof(uint2) * capacity +
                                    (sizeof(int32_t) + sizeof(float)) * k_stride + sizeof(int32_t));
    }

    // The block of a batch of `batch` queries of the indices `group`: their nodes, roots and views and
    // the buffers of the queries, each part 256-byte aligned (the parts of the batch with at most 6 x 255
    // bytes more).
    static int64_t block_bytes(const std::vector<tnx_traj::mgraph::IndexNodes>& indices,
                               const std::vector<int64_t>& group, int64_t batch, int64_t capacity, int64_t k_stride) {
        int64_t nodes = 0, roots = 0;
        for (const int64_t x : group) {
            nodes += indices[x].node_count * static_cast<int64_t>(sizeof(AnnoyNode));
            roots += static_cast<int64_t>(indices[x].roots.size());
        }
        return aligned(nodes) + aligned(static_cast<int64_t>(sizeof(int32_t)) * std::max<int64_t>(1, roots)) +
               aligned(static_cast<int64_t>(sizeof(AnnoyIndexView) * group.size())) + batch * query_bytes(capacity, k_stride) +
               6 * 256;
    }

    // The queries of a batch whose block fits the room: all `count` when they fit, else the most that
    // fit; the least unit (one query) is refused when it does not fit.
    int64_t plan_block(const char* what, int64_t count, const std::function<int64_t(int64_t)>& block_of) {
        count = std::max<int64_t>(1, count);
        tnx_pt::memory::require_blocks_room(what, {block_of(1)}, device_);
        if (batch_bound_ > 0) count = std::min<int64_t>(count, batch_bound_);
        const int64_t room = plan_room();
        if (tnx_pt::memory::blocks_need({block_of(count)}, device_) <= room) return count;
        int64_t low = 1, high = count;
        while (low < high) {
            const int64_t middle = low + (high - low + 1) / 2;
            if (tnx_pt::memory::blocks_need({block_of(middle)}, device_) <= room) low = middle;
            else high = middle - 1;
        }
        return low;
    }

    // One round of the search of the indices `group` with heaps of `capacity` places (in shared memory when
    // `shared`): the pending queries of these indices in batches; the queries whose heap overflowed stay
    // pending.
    void search_group(const std::vector<tnx_traj::mgraph::IndexNodes>& indices, const std::vector<int64_t>& group,
                      int64_t capacity, bool shared, int64_t k_stride, const std::vector<std::vector<int32_t>>& order,
                      const std::vector<std::vector<float>>& queries, std::vector<std::vector<int32_t>>* pending,
                      std::vector<SelfSearch>* out, cudaStream_t stream, const torch::TensorOptions& options) {
        std::vector<AnnoyIndexView> views;
        int64_t node_count = 0, root_count = 0;
        for (const int64_t x : group) {
            const tnx_traj::mgraph::IndexNodes& index = indices[x];
            views.push_back(AnnoyIndexView{node_count, root_count, index.items, index.leaf_capacity,
                                           static_cast<int64_t>(index.roots.size()), index.k, index.search_k});
            node_count += index.node_count;
            root_count += static_cast<int64_t>(index.roots.size());
        }
        // the queries of the round: (place in the group, place in the grid order of the index)
        std::vector<std::pair<int32_t, int32_t>> round;
        for (size_t g = 0; g < group.size(); ++g)
            for (const int32_t t : (*pending)[group[g]]) round.emplace_back(static_cast<int32_t>(g), t);
        for (const int64_t x : group) (*pending)[x].clear();
        const int64_t n = static_cast<int64_t>(round.size());
        const int64_t batch = std::min(n, plan_block("the Annoy index search of Monocle 3 (CUDA)", n, [&](int64_t b) {
            return block_bytes(indices, group, b, shared ? 0 : capacity, k_stride);
        }));
        monocle3_plan::record(monocle3_plan::report().annoy_search, n, batch);
        int64_t at = 0;
        auto part = [&](int64_t bytes) {
            const int64_t place = at;
            at += aligned(bytes);
            return place;
        };
        const int64_t p_nodes = part(node_count * static_cast<int64_t>(sizeof(AnnoyNode))),
                      p_roots = part(static_cast<int64_t>(sizeof(int32_t)) * std::max<int64_t>(1, root_count)),
                      p_views = part(static_cast<int64_t>(sizeof(AnnoyIndexView) * views.size()));
        const int64_t p_queries = part(static_cast<int64_t>(sizeof(float)) * 2 * batch),
                      p_index = part(static_cast<int64_t>(sizeof(int32_t)) * batch),
                      p_heap = part(static_cast<int64_t>(sizeof(uint2)) * batch * (shared ? 0 : capacity)),
                      p_idx = part(static_cast<int64_t>(sizeof(int32_t)) * batch * k_stride),
                      p_dist = part(static_cast<int64_t>(sizeof(float)) * batch * k_stride),
                      p_found = part(static_cast<int64_t>(sizeof(int32_t)) * batch);
        torch::Tensor block = torch::empty({at}, options.dtype(torch::kUInt8));
        unsigned char* base = static_cast<unsigned char*>(block.data_ptr());
        for (size_t g = 0; g < group.size(); ++g) {
            const tnx_traj::mgraph::IndexNodes& index = indices[group[g]];
            const AnnoyIndexView& v = views[g];
            upload(base + p_nodes + v.node_first * static_cast<int64_t>(sizeof(AnnoyNode)), index.nodes,
                   static_cast<size_t>(index.node_count) * sizeof(AnnoyNode), stream);
            upload(base + p_roots + static_cast<int64_t>(sizeof(int32_t)) * v.root_first, index.roots.data(),
                   sizeof(int32_t) * index.roots.size(), stream);
        }
        upload(base + p_views, views.data(), sizeof(AnnoyIndexView) * views.size(), stream);
        std::vector<float> batch_queries(static_cast<size_t>(2 * batch));
        std::vector<int32_t> batch_index(static_cast<size_t>(batch));
        std::vector<int32_t> host_idx(static_cast<size_t>(batch * k_stride)), host_found(static_cast<size_t>(batch));
        std::vector<float> host_dist(static_cast<size_t>(batch * k_stride));
        for (int64_t b0 = 0; b0 < n; b0 += batch) {
            const int64_t count = std::min(batch, n - b0);
            for (int64_t q = 0; q < count; ++q) {
                const auto [g, t] = round[b0 + q];
                batch_queries[2 * q] = queries[group[g]][2 * t];
                batch_queries[2 * q + 1] = queries[group[g]][2 * t + 1];
                batch_index[q] = g;
            }
            upload(base + p_queries, batch_queries.data(), sizeof(float) * 2 * count, stream);
            upload(base + p_index, batch_index.data(), sizeof(int32_t) * count, stream);
            AnnoyArgs args;
            args.all_nodes = reinterpret_cast<const AnnoyNode*>(base + p_nodes);
            args.all_roots = reinterpret_cast<const int32_t*>(base + p_roots);
            args.indices = reinterpret_cast<const AnnoyIndexView*>(base + p_views);
            args.index_of = reinterpret_cast<const int32_t*>(base + p_index);
            args.queries = reinterpret_cast<const float*>(base + p_queries);
            args.count = count;
            args.k_stride = k_stride;
            args.heap_capacity = capacity;
            args.heap = reinterpret_cast<uint2*>(base + p_heap);
            args.idx = reinterpret_cast<int32_t*>(base + p_idx);
            args.dist = reinterpret_cast<float*>(base + p_dist);
            args.found = reinterpret_cast<int32_t*>(base + p_found);
            if (shared) {
                args.heap = nullptr;
                annoy_search_warp_kernel<<<blocks_for(count, kWarpQueries), 32 * kWarpQueries, 0, stream>>>(args);
            } else {
                annoy_search_kernel<<<blocks_for(count), kThreads, 0, stream>>>(args);
            }
            check_launch();
            download(host_idx.data(), base + p_idx, sizeof(int32_t) * count * k_stride, stream);
            download(host_dist.data(), base + p_dist, sizeof(float) * count * k_stride, stream);
            download(host_found.data(), base + p_found, sizeof(int32_t) * count, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int64_t q = 0; q < count; ++q) {
                const auto [g, t] = round[b0 + q];
                const int64_t x = group[g];
                if (host_found[q] < 0) {
                    (*pending)[x].push_back(t);
                    continue;
                }
                SelfSearch& search = (*out)[x];
                const int64_t m = search.m;
                const int64_t i = order[x][t];
                search.found[i] = host_found[q];
                for (int64_t j = 0; j < host_found[q]; ++j) {
                    search.idx[i + j * m] = host_idx[q * k_stride + j];
                    search.dist[i + j * m] = static_cast<double>(host_dist[q * k_stride + j]);
                }
            }
        }
    }

    bool spanning_tree(const double* C, const double* norm_c, int64_t K, const tnx_traj::mgraph::device::ProductTail& tail,
                       std::vector<tnx_traj::mgraph::device::TreeEdge>* edges) override {
        check_tail(tail, K, K);
        boruvka(C, norm_c, K, false, tail, edges);
        return only_tree(C, norm_c, K, tail, *edges);
    }

    void pair_costs(const double* C, const double* norm_c, int64_t K, const tnx_traj::mgraph::device::ProductTail& tail,
                    int64_t r0, int64_t r1, std::vector<double>* out) override {
        TORCH_CHECK(K >= 1 && K <= std::numeric_limits<int>::max() / 64 && 0 <= r0 && r0 <= r1 && r1 <= K,
                    "Monocle 3 (CUDA): pair costs out of range");
        check_tail(tail, K, K);
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        std::vector<double> host(static_cast<size_t>(3 * K));
        for (int64_t i = 0; i < K; ++i) {
            host[3 * i] = C[2 * i];
            host[3 * i + 1] = C[2 * i + 1];
            host[3 * i + 2] = norm_c[i];
        }
        const std::vector<int64_t> held = {static_cast<int64_t>(sizeof(double)) * 3 * K,
                                           static_cast<int64_t>(sizeof(double)) * tail.count * K};
        const int64_t batch = plan_batch("the pair costs of SimplePPT (CUDA)", r1 - r0, held,
                                         {static_cast<int64_t>(sizeof(double)) * K});
        BlockParts parts({held[0], held[1], static_cast<int64_t>(sizeof(double)) * batch * K}, options);
        torch::Tensor points = parts.take(3 * K, torch::kFloat64);
        torch::Tensor tail_dot = parts.take(tail.count * K, torch::kFloat64);
        torch::Tensor rows = parts.take(batch * K, torch::kFloat64);
        upload(points.data_ptr(), host.data(), sizeof(double) * host.size(), stream);
        const TailView view = tail_view(tail, tail_dot, K, stream);
        out->assign(static_cast<size_t>((r1 - r0) * K), 0.0);
        for (int64_t q0 = r0; q0 < r1; q0 += batch) {
            const int64_t count = std::min(batch, r1 - q0);
            pair_cost_kernel<<<blocks_for(count * K), kThreads, 0, stream>>>(device_data<double>(points), view,
                                                                             static_cast<int>(K), q0, count,
                                                                             device_data<double>(rows));
            check_launch();
            download(out->data() + (q0 - r0) * K, rows.data_ptr(), sizeof(double) * count * K, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    double largest_tree_edge(const double* C, int64_t K) override {
        std::vector<tnx_traj::mgraph::device::TreeEdge> edges;
        tnx_traj::mgraph::device::ProductTail none;
        none.first = K;
        boruvka(C, nullptr, K, true, none, &edges);
        double largest = -std::numeric_limits<double>::infinity();
        for (const auto& e : edges) largest = std::max(largest, e.weight);
        return largest;
    }

    void nearest_two(const double* x, int64_t m, const double* c, int64_t k, int64_t* own, int64_t* second) override {
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        // the centers at once, the points in batches (a point, its two centers)
        const int64_t batch = plan_batch("the k-means assignment of Monocle 3 (CUDA)", m,
                                         {static_cast<int64_t>(sizeof(double) * 2 * k)},
                                         {static_cast<int64_t>(sizeof(double) * 2), static_cast<int64_t>(sizeof(int64_t) * 2)});
        monocle3_plan::record(monocle3_plan::report().kmeans_assign, m, batch);
        BlockParts parts({static_cast<int64_t>(sizeof(double)) * 2 * k, static_cast<int64_t>(sizeof(double)) * 2 * batch,
                          static_cast<int64_t>(sizeof(int64_t)) * 2 * batch},
                         options);
        torch::Tensor centers = parts.take(2 * k, torch::kFloat64);
        torch::Tensor points = parts.take(2 * batch, torch::kFloat64);
        torch::Tensor result = parts.take(2 * batch, torch::kInt64);
        upload(centers.data_ptr(), c, sizeof(double) * 2 * k, stream);
        for (int64_t i0 = 0; i0 < m; i0 += batch) {
            const int64_t count = std::min(batch, m - i0);
            upload(points.data_ptr(), x + 2 * i0, sizeof(double) * 2 * count, stream);
            nearest_two_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
                device_data<double>(points), count, device_data<double>(centers), k, device_data<int64_t>(result),
                device_data<int64_t>(result) + batch);
            check_launch();
            download(own + i0, result.data_ptr(), sizeof(int64_t) * count, stream);
            download(second + i0, device_data<int64_t>(result) + batch, sizeof(int64_t) * count, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    void nearest_points(const double* embedding, int64_t cells, const double* Y,
                        const std::vector<std::vector<int64_t>>& groups, const std::vector<int64_t>* group_of_cell,
                        std::vector<int64_t>* position) override {
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        std::vector<GroupGrid> grids;
        std::vector<double> points;
        std::vector<int64_t> place;
        std::vector<int32_t> starts;
        std::vector<int64_t> start_offsets;
        for (const auto& group : groups) {
            const int64_t n = static_cast<int64_t>(group.size());
            TORCH_CHECK(n >= 1, "Monocle 3 (CUDA): an empty group of principal points");
            std::vector<double> xy(static_cast<size_t>(2 * n));
            constexpr double inf = std::numeric_limits<double>::infinity();
            double lo[2] = {inf, inf}, hi[2] = {-inf, -inf};
            for (int64_t t = 0; t < n; ++t)
                for (int a = 0; a < 2; ++a) {
                    xy[2 * t + a] = Y[2 * group[t] + a];
                    lo[a] = std::min(lo[a], xy[2 * t + a]);
                    hi[a] = std::max(hi[a], xy[2 * t + a]);
                }
            // the box of the group's points, widened to the cells (a cell outside is clamped to an edge cell)
            const HostGrid grid = build_grid(xy.data(), xy.data() + 1, 2, n, lo[0], lo[1], hi[0], hi[1], 2.0);
            GroupGrid gg;
            gg.grid = GridView{grid.x0, grid.y0, grid.h, 1.0 / grid.h, grid.margin, grid.gx, grid.gy, nullptr};
            gg.first = static_cast<int64_t>(place.size());
            grids.push_back(gg);
            start_offsets.push_back(static_cast<int64_t>(starts.size()));
            starts.insert(starts.end(), grid.start.begin(), grid.start.end());
            for (int64_t t = 0; t < n; ++t) {
                const int64_t j = grid.order[t];
                points.push_back(xy[2 * j]);
                points.push_back(xy[2 * j + 1]);
                place.push_back(j);
            }
        }
        // the points of the groups and their grids at once, the cells in batches (two coordinates,
        // the group and the result)
        const int64_t batch = plan_batch(
            "the nearest principal points of Monocle 3 (CUDA)", cells,
            {static_cast<int64_t>(sizeof(int32_t) * starts.size()), static_cast<int64_t>(sizeof(GroupGrid) * grids.size()),
             static_cast<int64_t>(sizeof(double) * points.size()), static_cast<int64_t>(sizeof(int64_t) * place.size())},
            {static_cast<int64_t>(sizeof(double) * 2), static_cast<int64_t>(sizeof(int64_t)),
             static_cast<int64_t>(sizeof(int64_t))});
        monocle3_plan::record(monocle3_plan::report().nearest_points, cells, batch);
        BlockParts parts({static_cast<int64_t>(sizeof(int32_t) * starts.size()), static_cast<int64_t>(sizeof(GroupGrid) * grids.size()),
                          static_cast<int64_t>(sizeof(double) * points.size()), static_cast<int64_t>(sizeof(int64_t) * place.size()),
                          static_cast<int64_t>(sizeof(double)) * 2 * batch, static_cast<int64_t>(sizeof(int64_t)) * batch,
                          static_cast<int64_t>(sizeof(int64_t)) * batch},
                         options);
        torch::Tensor d_start = parts.take(static_cast<int64_t>(starts.size()), torch::kInt32);
        upload(d_start.data_ptr(), starts.data(), sizeof(int32_t) * starts.size(), stream);
        for (size_t g = 0; g < grids.size(); ++g) grids[g].grid.start = device_data<int32_t>(d_start) + start_offsets[g];
        torch::Tensor d_grids = parts.take(static_cast<int64_t>(sizeof(GroupGrid) * grids.size()), torch::kUInt8);
        torch::Tensor d_points = parts.take(static_cast<int64_t>(points.size()), torch::kFloat64);
        torch::Tensor d_place = parts.take(static_cast<int64_t>(place.size()), torch::kInt64);
        torch::Tensor d_embedding = parts.take(2 * batch, torch::kFloat64);
        torch::Tensor d_group = parts.take(batch, torch::kInt64);
        torch::Tensor d_out = parts.take(batch, torch::kInt64);
        upload(d_grids.data_ptr(), grids.data(), sizeof(GroupGrid) * grids.size(), stream);
        upload(d_points.data_ptr(), points.data(), sizeof(double) * points.size(), stream);
        upload(d_place.data_ptr(), place.data(), sizeof(int64_t) * place.size(), stream);
        position->resize(static_cast<size_t>(cells));
        for (int64_t i0 = 0; i0 < cells; i0 += batch) {
            const int64_t count = std::min(batch, cells - i0);
            // the batch as its own cells x 2 column-major block
            upload(d_embedding.data_ptr(), embedding + i0, sizeof(double) * count, stream);
            upload(device_data<double>(d_embedding) + count, embedding + cells + i0, sizeof(double) * count, stream);
            if (group_of_cell != nullptr)
                upload(d_group.data_ptr(), group_of_cell->data() + i0, sizeof(int64_t) * count, stream);
            nearest_point_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
                device_data<double>(d_embedding), count,
                group_of_cell != nullptr ? device_data<int64_t>(d_group) : nullptr,
                reinterpret_cast<const GroupGrid*>(d_grids.data_ptr()), device_data<double>(d_points),
                device_data<int64_t>(d_place), device_data<int64_t>(d_out));
            check_launch();
            download(position->data() + i0, d_out.data_ptr(), sizeof(int64_t) * count, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

private:
    // Whether `edges` is the only minimum spanning forest (alternative_edge_kernel).
    bool only_tree(const double* C, const double* norm_c, int64_t K, const tnx_traj::mgraph::device::ProductTail& tail,
                   const std::vector<tnx_traj::mgraph::device::TreeEdge>& edges) {
        const int k = static_cast<int>(K);
        if (edges.empty()) return true;
        std::vector<std::vector<std::pair<int, double>>> adj(static_cast<size_t>(K));
        for (const auto& e : edges) {
            adj[e.first].emplace_back(static_cast<int>(e.second), e.weight);
            adj[e.second].emplace_back(static_cast<int>(e.first), e.weight);
        }
        const int levels = tree_levels(K);
        std::vector<int> comp(static_cast<size_t>(K), -1), depth(static_cast<size_t>(K), 0);
        std::vector<int> up(static_cast<size_t>(levels) * K);
        std::vector<double> top(static_cast<size_t>(levels) * K, -std::numeric_limits<double>::infinity());
        std::vector<int> queue;
        for (int s0 = 0; s0 < k; ++s0) {
            if (comp[s0] >= 0) continue;
            comp[s0] = s0;
            up[s0] = s0;
            queue.assign(1, s0);
            for (size_t h = 0; h < queue.size(); ++h) {
                const int x = queue[h];
                for (const auto& [y, w] : adj[x])
                    if (comp[y] < 0) {
                        comp[y] = s0;
                        depth[y] = depth[x] + 1;
                        up[y] = x;
                        top[y] = w;
                        queue.push_back(y);
                    }
            }
        }
        for (int j = 1; j < levels; ++j)
            for (int v = 0; v < k; ++v) {
                const int half = up[(j - 1) * K + v];
                up[j * K + v] = up[(j - 1) * K + half];
                top[j * K + v] = std::max(top[(j - 1) * K + v], top[(j - 1) * K + half]);
            }
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        std::vector<double> host(static_cast<size_t>(3 * K));
        for (int64_t i = 0; i < K; ++i) {
            host[3 * i] = C[2 * i];
            host[3 * i + 1] = C[2 * i + 1];
            host[3 * i + 2] = norm_c[i];
        }
        BlockParts parts =
            tree_block("the spanning-tree check of SimplePPT (CUDA)", only_tree_sizes(K, tail.count), options);
        torch::Tensor points = parts.take(3 * K, torch::kFloat64);
        torch::Tensor tail_dot = parts.take(tail.count * K, torch::kFloat64);
        torch::Tensor tops = parts.take(static_cast<int64_t>(top.size()), torch::kFloat64);
        torch::Tensor ints = parts.take(static_cast<int64_t>(2 * K + up.size() + 1), torch::kInt32);
        int* d_comp = device_data<int>(ints);
        int* d_depth = d_comp + K;
        int* d_up = d_depth + K;
        int* d_found = d_up + up.size();
        upload(points.data_ptr(), host.data(), sizeof(double) * host.size(), stream);
        const TailView view = tail_view(tail, tail_dot, K, stream);
        upload(tops.data_ptr(), top.data(), sizeof(double) * top.size(), stream);
        upload(d_comp, comp.data(), sizeof(int) * K, stream);
        upload(d_depth, depth.data(), sizeof(int) * K, stream);
        upload(d_up, up.data(), sizeof(int) * up.size(), stream);
        C10_CUDA_CHECK(cudaMemsetAsync(d_found, 0, sizeof(int), stream));
        alternative_edge_kernel<<<blocks_for(32 * K), kThreads, 0, stream>>>(
            device_data<double>(points), view, k, levels, d_comp, d_depth, d_up, device_data<double>(tops), d_found);
        check_launch();
        int found = 0;
        download(&found, d_found, sizeof(int), stream);
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        return found == 0;
    }

    // Boruvka's algorithm on the dense pair weights: each round the lightest edge (in the strict
    // order of `lighter`) from every component to another joins them; the edges with their
    // weights (first < second), in the order they are found.
    void boruvka(const double* C, const double* norm_c, int64_t K, bool euclidean,
                 const tnx_traj::mgraph::device::ProductTail& tail, std::vector<tnx_traj::mgraph::device::TreeEdge>* edges) {
        TORCH_CHECK(K >= 1 && K <= std::numeric_limits<int>::max() / 64, "Monocle 3 (CUDA): too many principal points");
        const c10::cuda::CUDAGuard guard(device_);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_);
        const auto options = torch::TensorOptions().device(torch::kCUDA, device_);
        const int k = static_cast<int>(K);
        std::vector<double> host(static_cast<size_t>(3 * K));
        for (int64_t i = 0; i < K; ++i) {
            host[3 * i] = C[2 * i];
            host[3 * i + 1] = C[2 * i + 1];
            host[3 * i + 2] = norm_c != nullptr ? norm_c[i] : 0.0;
        }
        BlockParts parts = tree_block("the spanning tree of SimplePPT (CUDA)", boruvka_sizes(K, tail.count), options);
        torch::Tensor points = parts.take(3 * K, torch::kFloat64);
        torch::Tensor tail_dot = parts.take(tail.count * K, torch::kFloat64);
        torch::Tensor best_w = parts.take(K, torch::kFloat64);
        torch::Tensor ints = parts.take(2 * K, torch::kInt32);          // comp, best_u
        torch::Tensor key = parts.take(2 * K, torch::kInt64);
        upload(points.data_ptr(), host.data(), sizeof(double) * host.size(), stream);
        const TailView view = tail_view(tail, tail_dot, K, stream);
        int* comp = device_data<int>(ints);
        int* best_u = comp + K;
        unsigned long long* keys = reinterpret_cast<unsigned long long*>(key.data_ptr());
        std::vector<int> root(static_cast<size_t>(K)), labels(static_cast<size_t>(K));
        std::iota(root.begin(), root.end(), 0);
        std::vector<unsigned long long> found(static_cast<size_t>(2 * K));
        auto find = [&](int v) {
            while (root[v] != v) {
                root[v] = root[root[v]];
                v = root[v];
            }
            return v;
        };
        edges->clear();
        for (;;) {
            for (int v = 0; v < k; ++v) labels[v] = find(v);
            upload(comp, labels.data(), sizeof(int) * K, stream);
            C10_CUDA_CHECK(cudaMemsetAsync(keys, 0xff, sizeof(unsigned long long) * 2 * K, stream));
            const int64_t threads = 32 * K;
            if (euclidean)
                lightest_edge_kernel<true><<<blocks_for(threads), kThreads, 0, stream>>>(
                    device_data<double>(points), view, k, comp, device_data<double>(best_w), best_u);
            else
                lightest_edge_kernel<false><<<blocks_for(threads), kThreads, 0, stream>>>(
                    device_data<double>(points), view, k, comp, device_data<double>(best_w), best_u);
            check_launch();
            component_weight_kernel<<<blocks_for(K), kThreads, 0, stream>>>(k, comp, device_data<double>(best_w),
                                                                             best_u, keys);
            check_launch();
            component_pair_kernel<<<blocks_for(K), kThreads, 0, stream>>>(k, comp, device_data<double>(best_w),
                                                                           best_u, keys);
            check_launch();
            download(found.data(), keys, sizeof(unsigned long long) * 2 * K, stream);
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            bool joined = false;
            for (int c = 0; c < k; ++c) {
                const unsigned long long pair = found[2 * c + 1];
                if (labels[c] != c || pair == ~0ull) continue;
                const int a = static_cast<int>(pair >> 32), b = static_cast<int>(pair & 0xffffffffu);
                const int ra = find(a), rb = find(b);
                if (ra == rb) continue;   // the lightest edge of both components, found twice
                root[std::max(ra, rb)] = std::min(ra, rb);
                double w;
                if (euclidean) {
                    double s = 0.0;
                    const double t0 = C[2 * a] - C[2 * b];
                    s += t0 * t0;
                    const double t1 = C[2 * a + 1] - C[2 * b + 1];
                    s += t1 * t1;
                    w = std::sqrt(s);
                } else {
                    w = tnx_traj::mgraph::device::tree_cost(C, norm_c, tail, a, b);
                }
                edges->push_back({a, b, w});
                joined = true;
            }
            if (!joined) break;
        }
    }

    // The levels of the binary lifting of a forest of K points (only_tree).
    static int tree_levels(int64_t K) {
        int levels = 1;
        while ((int64_t{1} << levels) < K) ++levels;
        return levels;
    }

    // The parts of the block of boruvka (the points, the tail rows of C^T C, the lightest weight and edge of each
    // component, the components, the keys) and of only_tree (the points, the tail rows, the largest weights and
    // the ids of the binary lifting, the components, depths and the flag) for K points and tail_rows tail rows.
    static std::vector<int64_t> boruvka_sizes(int64_t K, int64_t tail_rows) {
        return {static_cast<int64_t>(sizeof(double)) * 3 * K, static_cast<int64_t>(sizeof(double)) * tail_rows * K,
                static_cast<int64_t>(sizeof(double)) * K, static_cast<int64_t>(sizeof(int32_t)) * 2 * K,
                static_cast<int64_t>(sizeof(int64_t)) * 2 * K};
    }
    static std::vector<int64_t> only_tree_sizes(int64_t K, int64_t tail_rows) {
        const int64_t lifted = static_cast<int64_t>(tree_levels(K)) * K;
        return {static_cast<int64_t>(sizeof(double)) * 3 * K, static_cast<int64_t>(sizeof(double)) * tail_rows * K,
                static_cast<int64_t>(sizeof(double)) * lifted, static_cast<int64_t>(sizeof(int32_t)) * (2 * K + lifted + 1)};
    }

    // A tail of C^T C (ProductTail) of `rows` rows and K columns: at most kTailRows rows, the last ones.
    static void check_tail(const tnx_traj::mgraph::device::ProductTail& tail, int64_t rows, int64_t K) {
        TORCH_CHECK(tail.count >= 0 && tail.count <= tnx_traj::mgraph::device::kTailRows &&
                        tail.first + tail.count == rows && tail.dot.size() == static_cast<size_t>(tail.count * K),
                    "Monocle 3 (CUDA): a product tail out of range");
    }

    // A tail of C^T C with K columns on the device: its rows uploaded to `part` (tail.count x K doubles).
    static TailView tail_view(const tnx_traj::mgraph::device::ProductTail& tail, torch::Tensor& part, int64_t K,
                              cudaStream_t stream) {
        upload(part.data_ptr(), tail.dot.data(), sizeof(double) * static_cast<size_t>(tail.count * K), stream);
        return TailView{device_data<double>(part), tail.first, tail.count};
    }

    // The bytes of the spanning-tree steps of a SimplePPT iteration for K points (boruvka, then only_tree:
    // one after the other in the same bytes).
    static int64_t tree_step_bytes(int64_t K) {
        constexpr int64_t rows = tnx_traj::mgraph::device::kTailRows;   // (the most tail rows: the bytes of any K)
        return std::max(BlockParts::total_bytes(boruvka_sizes(K, rows)), BlockParts::total_bytes(only_tree_sizes(K, rows)));
    }

    // The block of a spanning-tree step: the buffers that the soft assignment holds for it during SimplePPT
    // (soft_assign plans them with its own), else a block of its own, refused before the step when it does
    // not fit the device.
    BlockParts tree_block(const char* what, const std::vector<int64_t>& sizes, const torch::TensorOptions& options) {
        if (tree_scratch_.defined() && BlockParts::total_bytes(sizes) <= tree_scratch_.numel())
            return BlockParts(tree_scratch_);
        if (points_.defined()) ++monocle3_plan::report().tree_blocks_beside_soft;
        tnx_pt::memory::require_blocks_room(what, {BlockParts::total_bytes(sizes)}, device_);
        return BlockParts(sizes, options);
    }

    // The bound of the test hook monocle3_cuda_batch (test_hooks.h; a positive integer: the batches of every step take
    // at most that many items, so that tests reach several batches on small inputs; the values do not depend
    // on it), or 0 when it is unset.
    static int64_t batch_bound() {
        const char* bound = tenex_hooks::get("monocle3_cuda_batch");
        if (bound == nullptr) return 0;
        char* end = nullptr;
        const long long value = std::strtoll(bound, &end, 10);
        if (bound[0] == '\0' || *end != '\0' || value < 1)
            throw std::invalid_argument("the hook monocle3_cuda_batch must be a positive integer");
        return value;
    }

    // The queries that annoy_search_warp_kernel runs at once on the device (its blocks on each multiprocessor,
    // as many as its shared memory and threads let the device hold, times the multiprocessors).
    int64_t warp_wave() const {
        int blocks = 0, multiprocessors = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, annoy_search_warp_kernel, 32 * kWarpQueries, 0));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device_));
        return static_cast<int64_t>(std::max(1, blocks)) * multiprocessors * kWarpQueries;
    }

    // The heap places of a query in shared memory in the first round of a search (kWarpHeap), or those of the
    // test hook monocle3_cuda_warp_heap (a multiple of 8 from 16 to kWarpHeap), so that tests reach the
    // second round on small inputs (the neighbors do not depend on it).
    static int64_t warp_heap() {
        const char* value = tenex_hooks::get("monocle3_cuda_warp_heap");
        if (value == nullptr) return kWarpHeap;
        char* end = nullptr;
        const long long places = std::strtoll(value, &end, 10);
        if (value[0] == '\0' || *end != '\0' || places < 16 || places % 8 != 0 || places > kWarpHeap)
            throw std::invalid_argument("the hook monocle3_cuda_warp_heap must be a multiple of 8 from 16 to 2048");
        return places;
    }

    // The test hook monocle3_cuda_dense_trees (1: the spanning trees on equal weights from the dense cost
    // matrix, dense_trees), or false when it is unset.
    static bool dense_trees_switch() {
        const char* value = tenex_hooks::get("monocle3_cuda_dense_trees");
        if (value == nullptr) return false;
        if (std::strcmp(value, "1") != 0) throw std::invalid_argument("the hook monocle3_cuda_dense_trees must be 1");
        return true;
    }

    // The heap places of a query in device memory in the first round of a search: 0 (the heap in shared
    // memory, annoy_search_warp_kernel), or the places of the test hook monocle3_cuda_annoy_heap (a
    // multiple of 8 from 8 to kAnnoyHeap), so that tests reach the searches again with larger heaps on
    // small inputs (the neighbors do not depend on it).
    static int64_t annoy_heap_start() {
        const char* value = tenex_hooks::get("monocle3_cuda_annoy_heap");
        if (value == nullptr) return 0;
        char* end = nullptr;
        const long long places = std::strtoll(value, &end, 10);
        if (value[0] == '\0' || *end != '\0' || places < 8 || places % 8 != 0 || places > kAnnoyHeap)
            throw std::invalid_argument("the hook monocle3_cuda_annoy_heap must be a multiple of 8 from 8 to 4096");
        return places;
    }

    // The room of a plan: that of the shared layer (device_room), within the capacity of a device that the test
    // hook native_device_bytes emulates (device_capacity), so that the blocks that a plan leaves in the
    // cache of the allocator fit such a device too.
    int64_t plan_room() const {
        return std::min(tnx_pt::memory::device_room(device_), tnx_pt::memory::device_capacity(device_));
    }

    // The items of a batch of a step whose buffers are the parts of one block (BlockParts): the parts
    // `held` and, for each item, the parts `per_item`; every one of `count` items when the block fits the
    // room of the device (plan_room, in the segments of the allocator), else as many as fit. The block
    // with one item is the least unit of the step: when it does not fit the device, the step is refused
    // before any of its work (tnx_pt::memory::require_blocks_room). No value of a step depends on its
    // batches.
    int64_t plan_batch(const char* what, int64_t count, const std::vector<int64_t>& held,
                       const std::vector<int64_t>& per_item) {
        auto blocks = [&](int64_t items) {
            int64_t bytes = 0;
            for (const int64_t h : held) bytes += BlockParts::part_bytes(h);
            for (const int64_t p : per_item) bytes += BlockParts::part_bytes(items * p);
            return std::vector<int64_t>{bytes};
        };
        count = std::max<int64_t>(1, count);
        tnx_pt::memory::require_blocks_room(what, blocks(1), device_);
        // (the test hook monocle3_cuda_batch, batch_bound)
        if (batch_bound_ > 0) count = std::min<int64_t>(count, batch_bound_);
        const int64_t room = plan_room();
        if (tnx_pt::memory::blocks_need(blocks(count), device_) <= room) return count;
        int64_t low = 1, high = count;
        while (low < high) {
            const int64_t middle = low + (high - low + 1) / 2;
            if (tnx_pt::memory::blocks_need(blocks(middle), device_) <= room) low = middle;
            else high = middle - 1;
        }
        return low;
    }

    c10::DeviceIndex device_;
    int64_t batch_bound_ = 0;   // (the hook monocle3_cuda_batch, batch_bound)
    int64_t heap_start_ = 0;    // (annoy_heap_start)
    int64_t warp_heap_ = 0;     // (warp_heap)
    bool warp_heap_set_ = false;   // (the test switch of warp_heap is set: the first round in shared memory)
    bool dense_trees_ = false;     // (dense_trees_switch)
    int64_t m_ = 0;
    double cell_lo_[2] = {0.0, 0.0}, cell_hi_[2] = {0.0, 0.0};
    double largest_norm_x_ = 0.0;
    std::vector<int32_t> cell_order_;
    std::vector<double> host_cells_, host_log_terms_;
    torch::Tensor cells_, log_terms_;
    int64_t batch_ = 0;
    int scale_p_ = 0, scale_x0_ = 0, scale_x1_ = 0;
    int64_t capacity_ = 0, grid_capacity_ = 0;
    torch::Tensor points_, point_ids_, start_, sums_, results_;
    torch::Tensor tree_scratch_;   // (the bytes of the spanning-tree steps during SimplePPT, tree_block)
    std::vector<double> host_points_, host_results_;
};

}  // namespace

std::unique_ptr<tnx_traj::mgraph::device::Engine> make_engine(c10::DeviceIndex device) {
    return std::make_unique<CudaEngine>(device);
}

// (the kernels of this module, whose stack growth and code the plans of the pseudotime extension count:
// kernel_stack.h)
TENEX_KERNEL_STACK_MODULE(soft_finish_kernel);

}  // namespace tnx_pt::monocle3_cuda
