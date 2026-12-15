// Surrogate test of the Gaussian transfer entropy: the device passes around the source x target products.
//
// A surrogate of a source replaces its series, within each segment, by a window of the segment length taken from
// the mirrored segment [x, reversed(x)] at a random offset (or by a circular shift), standardized again within the
// segment. The target, its own lags and the conditions stay as they are, or are shifted too (shifted targets; the
// block shift reads the conditions at the offset of the target). The TE of a surrogate is the Gaussian TE of the
// engine (tenex/gaussian_te.py) with the series replaced: the same samples, centering and conditioning set, and the
// arithmetic of gaussian_te_common.h. The source x target products run on the GEMM paths of
// gaussian_te_cuda (called from Python); this extension makes the rows, the moments, the TE of every (surrogate,
// target) pair, the per-pair statistics of the surrogates and the counts of the pooled null.
//
// Every sum runs in a fixed order (lane-strided partial sums, then a fixed shuffle tree), every float64 operation is a
// separate IEEE operation (built with --fmad=false), and the pooled counts are integers, so the outputs do not depend
// on the GPU model, the number of GPUs or the order in which work items run.
#include "device_calls_api.h"
#include <torch/extension.h>
#include "test_hooks.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "philox4x32.h"

#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

#include "gaussian_te_common.h"
// (the stage state of the launch reserve of this extension: kernel_stack_stage.h)
#define TENEX_KERNEL_STACK_STAGE_DEFINE
#include "kernel_stack.h"
#include "kernel_stack_bindings.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxQ = gaussian_te::kMaxConditioning;
constexpr int kMaxLags = gaussian_te::kMaxSourceLags;

// the error of the call itself in the message (an out-of-memory error then reads as one, so the caller can split)
#define GS_CHECK(x)                                                                                                    \
    do {                                                                                                               \
        const cudaError_t gs_error = (x);                                                                              \
        TORCH_CHECK(gs_error == cudaSuccess, "CUDA error: ", cudaGetErrorString(gs_error));                            \
    } while (0)

inline unsigned blocks_for(int64_t count, int threads = kThreads) {
    return unsigned(std::max<int64_t>(1, std::min<int64_t>((count + threads - 1) / threads, 1 << 20)));
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;                                   // lane 0 holds the sum (fixed tree)
}

// Moment q of the kw rows of a target (the layout of acc): q < kw the sum of row q, then the products of the rows
// a <= b in order, then (mc > 0) the products of each row a with each condition c in order.
__device__ __forceinline__ void moment_rows(int q, int kw, int mc, int& a, int& b, int& c) {
    c = -1;
    if (q < kw) {
        a = q;
        b = -1;
        return;
    }
    q -= kw;
    const int np = kw * (kw + 1) / 2;
    if (q < np) {
        for (a = 0; a < kw; ++a) {
            if (q < kw - a) break;
            q -= kw - a;
        }
        b = a + q;
        return;
    }
    q -= np;
    a = q / mc;
    c = q % mc;
    b = -1;
}

// One moment of one target, summed over the samples: each thread the samples threadIdx.x + k blockDim.x in increasing
// order, then a fixed tree (a warp tree, then the warps in order), added to out.
__device__ __forceinline__ void block_sum_add(double v, double* out) {
    __shared__ double part[kThreads / 32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const double s = warp_sum(v);
    if (lane == 0) part[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int i = 0; i < kThreads / 32; ++i) t += part[i];
        *out += t;
    }
}

// ---------------------------------------------------------------- offsets
// Offset range of a segment of length L: mirror [ceil(0.1 L), floor(1.9 L)] within [1, 2L - 1]; circular
// [ceil(0.1 L), floor(0.9 L)], [1, L - 1] when that is empty.
__device__ __forceinline__ void offset_range(int64_t L, int method, int64_t& lo, int64_t& range) {
    const int64_t proposed_lower = static_cast<int64_t>(ceil(0.1 * double(L)));
    int64_t lower = proposed_lower > 1 ? proposed_lower : 1;
    int64_t upper;
    if (method == 0) {
        const int64_t proposed_upper = static_cast<int64_t>(floor(1.9 * double(L)));
        const int64_t bounded = proposed_upper < 2 * L - 1 ? proposed_upper : 2 * L - 1;
        upper = bounded > lower ? bounded : lower;
    } else {
        const int64_t proposed_upper = static_cast<int64_t>(floor(0.9 * double(L)));
        upper = proposed_upper < L - 1 ? proposed_upper : L - 1;
        if (upper < lower) {
            lower = 1;
            upper = L - 1 > 1 ? L - 1 : 1;
        }
    }
    lo = lower;
    range = upper - lower + 1;
}

// The 64-bit key of surrogate k of a test with seed u: the (k + 1)-th output of a SplitMix64 stream started at u, so
// two seeds share a key only when they differ by a multiple of its increment within the stream (seeds u and u + 1
// share none).
__device__ __forceinline__ uint64_t surrogate_key(uint64_t seed, uint64_t k) {
    uint64_t z = seed + (k + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Offset of (surrogate, variable, segment) with one segment: the first 32-bit output of Philox4x32-10 with the key of
// the surrogate (surrogate_key) at subsequence variable, reduced to the range of the segment (offset_range: at its guard
// or more from the observed alignment).
__global__ void offsets_kernel(const int64_t* __restrict__ variables, const int32_t* __restrict__ surrogates,
                               int64_t n_combos, const int64_t* __restrict__ seg_len, int64_t n_seg, int64_t n_vars,
                               uint64_t seed, int method, int32_t* __restrict__ out) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= n_combos * n_seg) return;
    const int64_t c = id / n_seg, g = id % n_seg;
    const uint32_t r = tenex_philox::stream_output(surrogate_key(seed, uint64_t(surrogates[c])),
                                                   uint64_t(g) * uint64_t(n_vars) + uint64_t(variables[c]), 0);
    int64_t lo, range;
    offset_range(seg_len[g], method, lo, range);
    out[id] = int32_t(lo + int64_t(r % uint32_t(range)));
}

// Output j (0, 1, ...) of the Philox4x32-10 stream of this key at this subsequence (philox4x32.h).
__device__ __forceinline__ uint32_t philox_output(uint64_t key, uint64_t subsequence, uint64_t j) {
    return tenex_philox::stream_output(key, subsequence, j);
}

// Draws of the combination rule before the last one is taken as it is (a guard of termination only: a draw is taken
// with a probability of at least one half when one segment holds a lag pair, so this many draws are never reached).
constexpr uint64_t kOffsetDraws = 1ull << 16;

// Offsets of (surrogate, variable) in every segment with several segments: the guard holds for the combination, not for
// each segment. In draw j = 0, 1, ... the offset of segment h is output j of Philox4x32-10 with the key of the surrogate
// at subsequence h * n_vars + variable, reduced modulo the offsets of the segment (L circular, 2L mirror); the draw
// taken is the first in which a segment that holds a lag pair (a length of at least pair_len) has an offset of its
// range (offset_range: at its guard or more from the observed alignment). The offsets are uniform on the combinations
// that leave at least one such segment at its guard or more; a combination with every segment within its guard (the
// observed alignment or a near copy of it in every segment) is never drawn.
__global__ void offsets_combination_kernel(const int64_t* __restrict__ variables,
                                           const int32_t* __restrict__ surrogates, int64_t n_combos,
                                           const int64_t* __restrict__ seg_len, int64_t n_seg, int64_t n_vars,
                                           uint64_t seed, int method, int64_t pair_len, int32_t* __restrict__ out) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= n_combos) return;
    const uint64_t key = surrogate_key(seed, uint64_t(surrogates[c]));
    const uint64_t v = uint64_t(variables[c]);
    uint64_t j = 0;
    for (; j + 1 < kOffsetDraws; ++j) {
        bool taken = false;
        for (int64_t h = 0; h < n_seg && !taken; ++h) {
            const int64_t L = seg_len[h];
            if (L < pair_len) continue;
            int64_t lo, range;
            offset_range(L, method, lo, range);
            const int64_t count = method == 0 ? 2 * L : L;
            const int64_t o = int64_t(philox_output(key, uint64_t(h) * uint64_t(n_vars) + v, j) % uint32_t(count));
            taken = o >= lo && o < lo + range;
        }
        if (taken) break;
    }
    for (int64_t h = 0; h < n_seg; ++h) {
        const int64_t L = seg_len[h];
        const int64_t count = method == 0 ? 2 * L : L;
        out[c * n_seg + h] = int32_t(philox_output(key, uint64_t(h) * uint64_t(n_vars) + v, j) % uint32_t(count));
    }
}

// Position in a segment of length L read by position u (0 <= u < L) of the surrogate with offset o (in the range of
// the method, below 2L): (u + o) mod 2L reflected (mirror) or (u + o) mod L, by subtraction.
__device__ __forceinline__ int64_t shifted(int64_t u, int64_t o, int64_t L, int method) {
    int64_t p = u + o;
    if (method == 0) {
        const int64_t L2 = 2 * L;
        while (p >= L2) p -= L2;
        return p < L ? p : L2 - 1 - p;
    }
    while (p >= L) p -= L;
    return p;
}

// ---------------------------------------------------------------- segment statistics
// mean and sd (population, two passes) of row r over segment g, one warp per (row, segment), of the series read at
// the shifted positions of the combo (offsets != nullptr) or as they are. rows of the raw block: row_of[r]. A row whose
// values read over the segment are all equal (gaussian_te::segment_sd from the smallest and the largest of them) has
// sd = 0, so its standardized values are 0 (zscore, and the scale 1 / sd of the gathered rows).
template <typename TIn>
__global__ void segment_stats_kernel(const TIn* __restrict__ raw, int64_t T, const int32_t* __restrict__ row_of,
                                     int64_t n_rows, const int32_t* __restrict__ offsets,
                                     const int64_t* __restrict__ seg_start, const int64_t* __restrict__ seg_len,
                                     int64_t n_seg, int method, double* __restrict__ mean, double* __restrict__ sd) {
    const int64_t warp = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= n_rows * n_seg) return;
    const int64_t r = warp / n_seg, g = warp % n_seg;
    const TIn* x = raw + int64_t(row_of[r]) * T + seg_start[g];
    const int64_t L = seg_len[g];
    const int64_t o = offsets != nullptr ? int64_t(offsets[warp]) : 0;
    double s = 0.0, lo = double(x[offsets != nullptr ? shifted(0, o, L, method) : 0]), hi = lo;
    for (int64_t u = lane; u < L; u += 32) {
        const double v = double(x[offsets != nullptr ? shifted(u, o, L, method) : u]);
        s += v;
        lo = fmin(lo, v);
        hi = fmax(hi, v);
    }
    s = warp_sum(s);
    for (int k = 16; k > 0; k >>= 1) {
        lo = fmin(lo, __shfl_xor_sync(0xffffffffu, lo, k));
        hi = fmax(hi, __shfl_xor_sync(0xffffffffu, hi, k));
    }
    const double mu = __shfl_sync(0xffffffffu, s, 0) / double(L);
    double q = 0.0;
    for (int64_t u = lane; u < L; u += 32) {
        const double d = double(x[offsets != nullptr ? shifted(u, o, L, method) : u]) - mu;
        q += d * d;
    }
    q = warp_sum(q);
    if (lane == 0) {
        const double var = q / double(L);
        mean[warp] = mu;
        sd[warp] = gaussian_te::segment_sd(var, lo, hi);
    }
}

__device__ __forceinline__ double zscore(double v, double mu, double sd, bool standardize) {
    if (!standardize) return v;
    return sd > 0.0 ? (v - mu) / sd : 0.0;
}

// ---------------------------------------------------------------- rows of a chunk
// Source rows: row r = combo * l + a (combo: a source and a surrogate; a: its lag index) at the samples of the chunk.
template <typename TIn>
__global__ void source_rows_kernel(const TIn* __restrict__ raw, int64_t T, const int32_t* __restrict__ row_of,
                                   const int32_t* __restrict__ offsets, const double* __restrict__ mean,
                                   const double* __restrict__ sd, int64_t n_combos, const int64_t* __restrict__ lags,
                                   int l, const int64_t* __restrict__ cols, const int32_t* __restrict__ segv, int64_t nc,
                                   const int64_t* __restrict__ seg_start, const int64_t* __restrict__ seg_len,
                                   int64_t n_seg, int method, bool standardize, bool shift, double* __restrict__ S) {
    for (int64_t r = blockIdx.y; r < n_combos * l; r += gridDim.y) {
        const int64_t c = r / l;
        const int64_t lag = lags[r % l];
        const TIn* x = raw + int64_t(row_of[c]) * T;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nc; i += int64_t(gridDim.x) * blockDim.x) {
            const int64_t g = segv[i];
            const int64_t a = seg_start[g];
            const int64_t u = cols[i] - a - lag;
            const int64_t p = shift ? shifted(u, int64_t(offsets[c * n_seg + g]), seg_len[g], method) : u;
            S[r * nc + i] = zscore(double(x[a + p]), mean[c * n_seg + g], sd[c * n_seg + g], standardize);
        }
    }
}

// Target rows of a block (tb targets), lag-major: row a * tb + j is x_j(t + tau) for a = 0 and x_j(t - (a - 1) d)
// for a = 1 .. k, standardized with the statistics of the target in the segment. With offsets (tb x segments), x_j is
// the surrogate series of the target (the window of each segment at its offset), as the source rows read theirs.
// x_j is row j of raw (raw_stride T) or, with raw_stride 0, the one row of raw for every target (a condition read at
// the offsets of the targets). Row a of target j goes to TP row (a_base + a a_step) tb + j.
template <typename TIn>
__global__ void target_rows_kernel(const TIn* __restrict__ raw, int64_t raw_stride, int64_t tb, int kv, int64_t tau,
                                   int64_t step, const double* __restrict__ mean, const double* __restrict__ sd,
                                   const int64_t* __restrict__ cols, const int32_t* __restrict__ segv, int64_t nc,
                                   int64_t n_seg, bool standardize, const int32_t* __restrict__ offsets,
                                   const int64_t* __restrict__ seg_start, const int64_t* __restrict__ seg_len,
                                   int method, int64_t a_base, int64_t a_step, double* __restrict__ TP) {
    for (int64_t row = blockIdx.y; row < int64_t(kv) * tb; row += gridDim.y) {
        const int64_t a = row / tb, j = row % tb;
        const int64_t shift_t = a == 0 ? tau : -(a - 1) * step;
        const TIn* x = raw + j * raw_stride;
        double* out = TP + ((a_base + a * a_step) * tb + j) * nc;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nc; i += int64_t(gridDim.x) * blockDim.x) {
            const int64_t g = segv[i];
            int64_t at = cols[i] + shift_t;
            if (offsets != nullptr) {
                const int64_t start = seg_start[g];
                at = start + shifted(at - start, int64_t(offsets[j * n_seg + g]), seg_len[g], method);
            }
            out[i] = zscore(double(x[at]), mean[j * n_seg + g], sd[j * n_seg + g], standardize);
        }
    }
}

// Condition rows of the chunk: rows 0 .. m - 1 at t + tau, rows m .. 2m - 1 at t (standardized by the caller).
__global__ void condition_rows_kernel(const double* __restrict__ cond, int64_t T, int64_t m, int64_t tau,
                                      const int64_t* __restrict__ cols, int64_t nc, double* __restrict__ C) {
    const int64_t row = blockIdx.y;
    if (row >= 2 * m) return;
    const int64_t src = row < m ? row : row - m, sh = row < m ? tau : 0;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nc; i += int64_t(gridDim.x) * blockDim.x)
        C[row * nc + i] = cond[src * T + cols[i] + sh];
}

// ---------------------------------------------------------------- shifted blocks of one segment
// With one segment an affine map of a series (the standardization of a window) leaves its TE unchanged: the moments
// are centered and the partial correlation does not depend on the scale. The surrogate rows of a target (and, with
// the block shift, of the conditions at the offset of the target) are then the standardized series of the segment
// read at the shifted positions, so their CRT residues are gathered from those of the series (made once per block)
// instead of being made again for every surrogate.
//
// Rows of a block with the block shift: kv' = kv + 2m rows per target, lag-major (row a tb + j): a < kv the target
// (future, own lags), then each condition at t + tau, then each condition at t. Series src of row a of target j:
// j for a < kv, else tb + c (condition c).
__device__ __forceinline__ void block_row(int64_t a, int64_t j, int64_t tb, int kv, int m, int64_t tau, int64_t step,
                                          int64_t& src, int64_t& delta) {
    if (a < kv) {
        src = j;
        delta = a == 0 ? tau : -(a - 1) * step;
    } else {
        const int64_t c = a - kv;
        src = tb + (c < m ? c : c - m);
        delta = c < m ? tau : 0;
    }
}

// Value of series src at position p of the segment: targets from raw, (x - mean) scale with the mean of the segment
// and scale = 1 / sd (0 for a constant series: zeros, as zscore), conditions from cond (already standardized).
template <typename TIn>
__device__ __forceinline__ double series_value(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                               const double* __restrict__ mean, const double* __restrict__ scale,
                                               bool standardize, const double* __restrict__ cond, int64_t src,
                                               int64_t p) {
    if (src < tb) return standardize ? (double(raw[src * T + p]) - mean[src]) * scale[src] : double(raw[src * T + p]);
    return cond[(src - tb) * T + p];
}

// Exponent of every series (2^e > max |value|, frexp; 0 for a series of zeros), one block per series: the exponent
// of the whole standardized series, so that the residues of every window are those of one conversion.
template <typename TIn>
__global__ void series_exponent_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                       const double* __restrict__ mean, const double* __restrict__ scale,
                                       bool standardize, const double* __restrict__ cond, int64_t n_series,
                                       int32_t* __restrict__ expo) {
    __shared__ double shared[kThreads];
    for (int64_t r = blockIdx.x; r < n_series; r += gridDim.x) {
        double mx = 0.0;
        for (int64_t p = threadIdx.x; p < T; p += blockDim.x)
            mx = fmax(mx, fabs(series_value(raw, T, tb, mean, scale, standardize, cond, r, p)));
        shared[threadIdx.x] = mx;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) shared[threadIdx.x] = fmax(shared[threadIdx.x], shared[threadIdx.x + stride]);
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int e = 0;
            if (shared[0] > 0.0) frexp(shared[0], &e);
            expo[r] = e;
        }
        __syncthreads();
    }
}

// Columns p0 .. p0 + w - 1 of every series as float64 rows (n_series x w), for the conversion to residues.
template <typename TIn>
__global__ void series_columns_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                      const double* __restrict__ mean, const double* __restrict__ scale, bool standardize,
                                      const double* __restrict__ cond, int64_t n_series, int64_t p0, int64_t w,
                                      double* __restrict__ out) {
    for (int64_t r = blockIdx.y; r < n_series; r += gridDim.y)
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < w; i += int64_t(gridDim.x) * blockDim.x)
            out[r * w + i] = series_value(raw, T, tb, mean, scale, standardize, cond, r, p0 + i);
}

// Residue planes of the rows of a block at the samples of a chunk, gathered from the planes of the series (Zt: the
// tb targets, Zc: the m conditions; [n_moduli][rows][T]); out [n_moduli][rows_pad][ncp] (every entry written once:
// the padding rows and columns as zeros, so the planes need no fill before), and the exponent of the series of every
// row.
__global__ void gather_residues_kernel(const int8_t* __restrict__ Zt, const int32_t* __restrict__ et,
                                       const int8_t* __restrict__ Zc, const int32_t* __restrict__ ec, int64_t T,
                                       int64_t tb, int kv, int m, int64_t tau, int64_t step,
                                       const int64_t* __restrict__ cols, int64_t nc,
                                       const int32_t* __restrict__ offsets, int64_t L, int method, int n_moduli,
                                       int8_t* __restrict__ out, int64_t rows_pad, int64_t ncp,
                                       int32_t* __restrict__ expo) {
    const int64_t rows = int64_t(kv + 2 * m) * tb;
    for (int64_t row = blockIdx.y; row < rows_pad; row += gridDim.y) {
        if (row >= rows) {                                           // padding rows
            for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < ncp;
                 i += int64_t(gridDim.x) * blockDim.x)
                for (int u = 0; u < n_moduli; ++u) out[(int64_t(u) * rows_pad + row) * ncp + i] = 0;
            continue;
        }
        const int64_t a = row / tb, j = row % tb;
        int64_t src, delta;
        block_row(a, j, tb, kv, m, tau, step, src, delta);
        const int8_t* z = src < tb ? Zt + src * T : Zc + (src - tb) * T;
        const int64_t zplane = src < tb ? tb * T : int64_t(m) * T;
        const int64_t o = offsets[j];
        if (blockIdx.x == 0 && threadIdx.x == 0) expo[row] = src < tb ? et[src] : ec[src - tb];
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < ncp; i += int64_t(gridDim.x) * blockDim.x) {
            if (i >= nc) {                                           // padding columns
                for (int u = 0; u < n_moduli; ++u) out[(int64_t(u) * rows_pad + row) * ncp + i] = 0;
                continue;
            }
            const int64_t p = shifted(cols[i] + delta, o, L, method);
            for (int u = 0; u < n_moduli; ++u) out[(int64_t(u) * rows_pad + row) * ncp + i] = z[u * zplane + p];
        }
    }
}

// Float64 rows of a block at the samples of a chunk (the GEMM paths without residues), layout of gather_residues.
template <typename TIn>
__global__ void shifted_rows_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                    const double* __restrict__ mean, const double* __restrict__ scale, bool standardize,
                                    const double* __restrict__ cond, int kv, int m, int64_t tau, int64_t step,
                                    const int64_t* __restrict__ cols, int64_t nc, const int32_t* __restrict__ offsets,
                                    int64_t L, int method, double* __restrict__ TP) {
    const int64_t rows = int64_t(kv + 2 * m) * tb;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t a = row / tb, j = row % tb;
        int64_t src, delta;
        block_row(a, j, tb, kv, m, tau, step, src, delta);
        const int64_t o = offsets[j];
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nc; i += int64_t(gridDim.x) * blockDim.x)
            TP[row * nc + i] = series_value(raw, T, tb, mean, scale, standardize, cond, src,
                                            shifted(cols[i] + delta, o, L, method));
    }
}

// ---------------------------------------------------------------- moments of shifted blocks by range sums
// With one segment every row of a shifted block reads a sequence of period P (mirror: P = 2L, the segment then its
// reverse; circular: P = L) over N consecutive positions from its start (lead + delta + offset, mod P). Its sum is a
// range sum of the sequence, and the product of two rows a <= b (delta_b - delta_a = D) a range sum of the product
// sequence q(u) = m_a(u) m_b(u + D mod P) from the start of row a. A segment tree over each sequence (leaves t[P + u],
// node i = t[2i] + t[2i + 1], made level by level of the heap) gives every range sum from O(log P) nodes, added left
// to right: O(n L) work for a block instead of O(S n L) for its surrogates, and the same bits for any chunking.
//
// Sequence specs (rows of `spec`, 5 ints): series of the first factor (0 the target of the tree, 1 condition c1), c1,
// second factor (-1 none: a sum; 0 the target; 1 condition c2), c2, D. Trees of the targets: one per (target, spec);
// shared trees: specs of conditions only, one per spec.
template <typename TIn>
__device__ __forceinline__ double cyc_value(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                            const double* __restrict__ mean, const double* __restrict__ scale,
                                            bool standardize, const double* __restrict__ cond, int64_t src, int64_t u,
                                            int method) {
    const int64_t p = method == 0 ? (u < T ? u : 2 * T - 1 - u) : u;      // position in the segment
    return series_value(raw, T, tb, mean, scale, standardize, cond, src, p);
}

template <typename TIn>
__global__ void build_trees_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                   const double* __restrict__ mean, const double* __restrict__ scale, bool standardize,
                                   const double* __restrict__ cond, int method, const int32_t* __restrict__ spec,
                                   int n_spec, int64_t j_first, bool shared, double* __restrict__ trees) {
    const int64_t tree = blockIdx.x;
    const int r = int(tree % n_spec);
    const int64_t j = j_first + tree / n_spec;                   // target of the tree (the block row)
    const int32_t* sp = spec + 5 * r;
    const int64_t P = method == 0 ? 2 * T : T;
    const int64_t src1 = sp[0] == 0 ? j : tb + sp[1];
    const int64_t src2 = sp[2] < 0 ? -1 : (sp[2] == 0 ? j : tb + sp[3]);
    int64_t D = sp[4] % P;
    if (D < 0) D += P;
    double* t = trees + tree * 2 * P;
    (void)shared;
    for (int64_t u = threadIdx.x; u < P; u += blockDim.x) {
        double v = cyc_value(raw, T, tb, mean, scale, standardize, cond, src1, u, method);
        if (src2 >= 0) {
            int64_t w = u + D;
            if (w >= P) w -= P;
            v = v * cyc_value(raw, T, tb, mean, scale, standardize, cond, src2, w, method);
        }
        t[P + u] = v;
    }
    __syncthreads();
    // heap levels from the deepest internal one up: node i (1 <= i < P) = t[2i] + t[2i + 1]
    int top = 0;
    while ((int64_t(1) << (top + 1)) <= P - 1) ++top;
    for (int k = top; k >= 0; --k) {
        const int64_t lo = int64_t(1) << k, hi = (int64_t(1) << (k + 1)) < P ? (int64_t(1) << (k + 1)) : P;
        for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) t[i] = t[2 * i] + t[2 * i + 1];
        __syncthreads();
    }
}

// Sum of the leaves [l, r) of a tree of P leaves: the nodes of the range from left to right.
__device__ __forceinline__ double tree_sum(const double* __restrict__ t, int64_t P, int64_t l, int64_t r) {
    double left = 0.0, right[64];
    int nr = 0;
    for (l += P, r += P; l < r; l >>= 1, r >>= 1) {
        if (l & 1) left += t[l++];
        if (r & 1) right[nr++] = t[--r];
    }
    while (nr > 0) left += right[--nr];
    return left;
}

// The N positions of a sequence from start (mod P): one range, or the end and the start of the period.
__device__ __forceinline__ double cyclic_sum(const double* __restrict__ t, int64_t P, int64_t start, int64_t N) {
    if (start + N <= P) return tree_sum(t, P, start, start + N);
    const double a = tree_sum(t, P, start, P);
    return a + tree_sum(t, P, 0, start + N - P);
}

// The moments of the targets j_first .. j_first + nt - 1 of a block for every surrogate s: acc[s][j][q] (layout of
// target_moments, mc = 0) for q of the moment table (per moment: spec, shared flag, delta of its first row); offsets
// (S, tb). One thread per (s, target, moment).
__global__ void query_moments_kernel(const double* __restrict__ trees, const double* __restrict__ shared_trees,
                                     const int32_t* __restrict__ table, int n_mom, int n_spec, int64_t j_first,
                                     int64_t nt, int64_t tb, int64_t S, const int32_t* __restrict__ offsets,
                                     int64_t lead, int64_t N, int64_t P, double* __restrict__ acc) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= S * nt * n_mom) return;
    const int q = int(id % n_mom);
    const int64_t jj = (id / n_mom) % nt, s = id / (n_mom * nt);
    const int32_t* row = table + 3 * q;                     // spec, shared, delta
    const double* t = row[1] ? shared_trees + int64_t(row[0]) * 2 * P : trees + (jj * n_spec + row[0]) * 2 * P;
    int64_t start = (lead + int64_t(row[2]) + int64_t(offsets[s * tb + j_first + jj])) % P;
    if (start < 0) start += P;
    acc[(s * tb + j_first + jj) * n_mom + q] = cyclic_sum(t, P, start, N);
}

// ---------------------------------------------------------------- moments
// Sums over the samples of the chunk, one warp per row, added to acc: row r of A (n_rows x nc) gets nv values
//   [sum A_r, sum A_r^2, sum A_r C_0 .. sum A_r C_{mc-1}].
__global__ void row_moments_kernel(const double* __restrict__ A, int64_t n_rows, int64_t nc,
                                   const double* __restrict__ C, int mc, double* __restrict__ acc) {
    const int64_t r = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= n_rows) return;
    const double* a = A + r * nc;
    const int nv = 2 + mc;
    double s = 0.0, q = 0.0;
    for (int64_t i = lane; i < nc; i += 32) {
        s += a[i];
        q += a[i] * a[i];
    }
    s = warp_sum(s);
    q = warp_sum(q);
    if (lane == 0) {
        acc[r * nv] += s;
        acc[r * nv + 1] += q;
    }
    for (int c = 0; c < mc; ++c) {
        const double* cc = C + int64_t(c) * nc;
        double v = 0.0;
        for (int64_t i = lane; i < nc; i += 32) v += a[i] * cc[i];
        v = warp_sum(v);
        if (lane == 0) acc[r * nv + 2 + c] += v;
    }
}

// Products of the lags of each source block (l rows): pairs a <= b in order, one warp per block.
__global__ void lag_gram_kernel(const double* __restrict__ S, int64_t n_blocks, int l, int64_t nc,
                                double* __restrict__ gram) {
    const int64_t b = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const int np = l * (l + 1) / 2;
    int q = 0;
    for (int x = 0; x < l; ++x)
        for (int y = x; y < l; ++y, ++q) {
            const double* u = S + (b * l + x) * nc;
            const double* v = S + (b * l + y) * nc;
            double s = 0.0;
            for (int64_t i = lane; i < nc; i += 32) s += u[i] * v[i];
            s = warp_sum(s);
            if (lane == 0) gram[b * np + q] += s;
        }
}

// Target moments of a block, one block per (target j, moment q): [kv sums, kv(kv+1)/2 products of the rows a <= b,
// kv x mc products with the conditions] of its rows a * tb + j.
__global__ void target_moments_kernel(const double* __restrict__ TP, int64_t tb, int kv, int64_t nc,
                                      const double* __restrict__ C, int mc, double* __restrict__ acc) {
    const int nvt = kv + kv * (kv + 1) / 2 + kv * mc;
    const int64_t j = int64_t(blockIdx.x) / nvt;
    const int q = int(int64_t(blockIdx.x) % nvt);
    int a, b, c;
    moment_rows(q, kv, mc, a, b, c);
    const double* x = TP + (int64_t(a) * tb + j) * nc;
    const double* y = c >= 0 ? C + int64_t(c) * nc : (b >= 0 ? TP + (int64_t(b) * tb + j) * nc : nullptr);
    double v = 0.0;
    if (y == nullptr)
        for (int64_t i = threadIdx.x; i < nc; i += blockDim.x) v += x[i];
    else
        for (int64_t i = threadIdx.x; i < nc; i += blockDim.x) v += x[i] * y[i];
    block_sum_add(v, acc + j * nvt + q);
}

// Condition moments of the chunk, one warp per value: [mc sums, mc(mc+1)/2 products of the pairs a <= b].
__global__ void condition_moments_kernel(const double* __restrict__ C, int mc, int64_t nc, double* __restrict__ acc) {
    const int64_t v = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t nv = mc + int64_t(mc) * (mc + 1) / 2;
    if (v >= nv) return;
    int a = 0, b = 0;
    if (v < mc) {
        a = b = int(v);
    } else {
        int q = int(v - mc);
        for (a = 0; a < mc; ++a) {
            if (q < mc - a) break;
            q -= mc - a;
        }
        b = a + q;
    }
    const double* x = C + int64_t(a) * nc;
    const double* y = C + int64_t(b) * nc;
    double s = 0.0;
    if (v < mc)
        for (int64_t i = lane; i < nc; i += 32) s += x[i];
    else
        for (int64_t i = lane; i < nc; i += 32) s += x[i] * y[i];
    s = warp_sum(s);
    if (lane == 0) acc[v] += s;
}

__device__ __forceinline__ double cen(double sab, double sa, double sb, double N) { return (sab - sa * (sb / N)) / N; }

__device__ __forceinline__ int pair_index(int n, int a, int b) {
    int q = 0;
    for (int x = 0; x < a; ++x) q += n - x;
    return q + (b - a);
}

// ---------------------------------------------------------------- per-target factor
// One thread per target: the covariance of the conditioning set z (k own lags, then the conditions at t + tau and t)
// factorized by cholesky_drop, the forward solution wF of its covariances with the future and the residual variance
// of the future. Factor rows of target j at L + j * q * q.
__global__ void target_factor_kernel(const double* __restrict__ tacc, const double* __restrict__ cacc, int64_t tb,
                                     int k, int mc, double N, double* __restrict__ Lf, int32_t* __restrict__ keep,
                                     double* __restrict__ wF, double* __restrict__ rF) {
    const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= tb) return;
    const int kv = k + 1, q = k + mc;
    const int nvt = kv + kv * (kv + 1) / 2 + kv * mc;
    const double* ts = tacc + j * nvt;
    const double* tp = ts + kv;
    const double* tc = tp + kv * (kv + 1) / 2;
    double* A = Lf + j * int64_t(q) * q;
    double bF[kMaxQ];
    for (int i = 0; i < k; ++i) {
        bF[i] = cen(tp[pair_index(kv, 0, 1 + i)], ts[0], ts[1 + i], N);
        for (int jj = 0; jj < k; ++jj) {
            const int lo = i < jj ? i : jj, hi = i < jj ? jj : i;
            const double raw = tp[pair_index(kv, 1 + lo, 1 + hi)];
            const double v = cen(raw, ts[1 + lo], ts[1 + hi], N);
            A[i * q + jj] = i == jj ? gaussian_te::variance_or_zero(v, raw / N) : v;
        }
        for (int c = 0; c < mc; ++c)
            A[i * q + k + c] = A[(k + c) * q + i] = cen(tc[(1 + i) * mc + c], ts[1 + i], cacc[c], N);
    }
    for (int a = 0; a < mc; ++a) {
        bF[k + a] = cen(tc[a], ts[0], cacc[a], N);
        for (int b = 0; b < mc; ++b) {
            const int lo = a < b ? a : b, hi = a < b ? b : a;
            const double raw = cacc[mc + pair_index(mc, lo, hi)];
            const double v = cen(raw, cacc[lo], cacc[hi], N);
            A[(k + a) * q + k + b] = a == b ? gaussian_te::variance_or_zero(v, raw / N) : v;
        }
    }
    int* kp = keep + j * q;
    double* w = wF + j * q;
    gaussian_te::cholesky_drop(A, q, kp);
    gaussian_te::forward_solve(A, kp, q, bF, w);
    const double variance = gaussian_te::variance_or_zero(cen(tp[pair_index(kv, 0, 0)], ts[0], ts[0], N),
                                                          tp[pair_index(kv, 0, 0)] / N);
    double r = variance;
    for (int i = 0; i < q; ++i) r -= w[i] * w[i];
    rF[j] = gaussian_te::residual_or_zero(r, variance);
}

// ---------------------------------------------------------------- pair values
// TE (bits, rounded to float32) of every (row block, target): G (n_rows x kv tb, row-major) holds the products of
// the rows with the target rows; sacc the row moments; gram the lag products (l > 1). Output store[(i * tb + j) * S
// + s] for the combo c = i * S + s; the self pair (variable of the row == target variable) gets 0.
__global__ void pair_te_kernel(const double* __restrict__ G, int64_t n_combos, int l, int64_t tb, int k, int mc,
                               double N, const double* __restrict__ sacc, const double* __restrict__ gram,
                               const double* __restrict__ tacc, const double* __restrict__ cacc,
                               const double* __restrict__ Lf, const int32_t* __restrict__ keep,
                               const double* __restrict__ wF, const double* __restrict__ rF,
                               const int64_t* __restrict__ combo_var, int64_t first_target, int64_t S,
                               int64_t S_total, int64_t s_base, float* __restrict__ store) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= n_combos * tb) return;
    const int64_t c = id / tb, j = id % tb;          // consecutive threads: consecutive targets of one combo
    const int64_t i = c / S, s = s_base + c % S;     // combo c: source i of the call, surrogate s of the store
    float* out = store + (i * tb + j) * S_total + s;
    if (combo_var[c] == first_target + j) {
        *out = 0.0f;
        return;
    }
    const int kv = k + 1, q = k + mc, nvs = 2 + mc;
    const int nvt = kv + kv * (kv + 1) / 2 + kv * mc;
    const int64_t W = int64_t(kv) * tb;
    const double* ts = tacc + j * nvt;
    const double* A = Lf + j * int64_t(q) * q;
    const int* kp = keep + j * q;
    const double* w = wF + j * q;
    double bS[kMaxQ], wS[kMaxQ];
    if (l == 1) {
        const int64_t r = c;
        const double* sa = sacc + r * nvs;
        const double* g = G + r * W;
        for (int a = 0; a < k; ++a) bS[a] = cen(g[(1 + a) * tb + j], sa[0], ts[1 + a], N);
        for (int a = 0; a < mc; ++a) bS[k + a] = cen(sa[2 + a], sa[0], cacc[a], N);
        gaussian_te::forward_solve(A, kp, q, bS, wS);
        const double variance_source = gaussian_te::variance_or_zero(cen(sa[1], sa[0], sa[0], N), sa[1] / N);
        double rS = variance_source, cov = cen(g[j], sa[0], ts[0], N);
        for (int a = 0; a < q; ++a) {
            rS -= wS[a] * wS[a];
            cov -= w[a] * wS[a];
        }
        rS = gaussian_te::residual_or_zero(rS, variance_source);
        *out = float(gaussian_te::pair_value(cov, rF[j], rS, N).te_bits);
        return;
    }
    double Wl[kMaxLags][kMaxQ], M[kMaxLags * kMaxLags], v[kMaxLags], lag_variance[kMaxLags];
    const int np = l * (l + 1) / 2;
    for (int a = 0; a < l; ++a) {
        const int64_t r = c * l + a;
        const double* sa = sacc + r * nvs;
        const double* g = G + r * W;
        for (int x = 0; x < k; ++x) bS[x] = cen(g[(1 + x) * tb + j], sa[0], ts[1 + x], N);
        for (int x = 0; x < mc; ++x) bS[k + x] = cen(sa[2 + x], sa[0], cacc[x], N);
        gaussian_te::forward_solve(A, kp, q, bS, Wl[a]);
        double cov = cen(g[j], sa[0], ts[0], N);
        for (int x = 0; x < q; ++x) cov -= w[x] * Wl[a][x];
        v[a] = cov;
        for (int b = 0; b <= a; ++b) {
            const double* sb = sacc + (c * l + b) * nvs;
            const double raw = gram[c * np + pair_index(l, b, a)];
            double mv = cen(raw, sb[0], sa[0], N);
            if (b == a) lag_variance[a] = mv = gaussian_te::variance_or_zero(mv, raw / N);
            for (int x = 0; x < q; ++x) mv -= Wl[a][x] * Wl[b][x];
            M[a * l + b] = M[b * l + a] = mv;
        }
    }
    *out = float(gaussian_te::block_value(M, v, l, rF[j], N, lag_variance).te_bits);
}

// ---------------------------------------------------------------- sparse sources (one segment)
// The sources that the observed Gaussian TE sums over their nonzero samples (the sparse rule of gaussian_te.py) take
// that route for their surrogates too: the products of a surrogate source row with the target rows come from the
// sparse products of gaussian_te_cuda (sparse_cross: one chain of fused multiply-adds over the nonzeros of the row in
// increasing order for each output) on a CSR of the shifted row, and its moments from its nonzeros. With one segment
// the row is the series as it is (no standardization of the window: the TE does not change under an affine map of
// the source), so a shift keeps its zeros. A shifted row reads the nonzeros of its series in at most two runs of
// positions p, each increasing or decreasing, at window position t:
//   mirror, o < L : p in [o, L) increasing (t = p - o), then p in [L - o, L) decreasing (t = 2L - 1 - o - p)
//   mirror, o >= L: p in [0, 2L - o) decreasing (t = 2L - 1 - o - p), then p in [0, o - L) increasing (t = p + 2L - o)
//   circular      : p in [o, L) increasing (t = p - o), then p in [0, o) increasing (t = p + L - o)
struct ShiftRun {
    int64_t lo, hi, a;           // positions [lo, hi); t = a + sign * p
    int sign;                    // +1: increasing p, -1: decreasing p
};

__device__ __forceinline__ void shift_runs(int64_t o, int64_t L, int method, ShiftRun* r) {
    if (method == 0 && o < L) {
        r[0] = ShiftRun{o, L, -o, 1};
        r[1] = ShiftRun{L - o, L, 2 * L - 1 - o, -1};
    } else if (method == 0) {
        r[0] = ShiftRun{0, 2 * L - o, 2 * L - 1 - o, -1};
        r[1] = ShiftRun{0, o - L, 2 * L - o, 1};
    } else {
        r[0] = ShiftRun{o, L, -o, 1};
        r[1] = ShiftRun{0, o, L - o, 1};
    }
}

// First k in [a, b) with idx[k] >= v.
__device__ __forceinline__ int64_t lower_bound_idx(const int32_t* __restrict__ idx, int64_t a, int64_t b, int64_t v) {
    while (a < b) {
        const int64_t mid = a + (b - a) / 2;
        if (int64_t(idx[mid]) < v) a = mid + 1;
        else b = mid;
    }
    return a;
}

// Nonzeros of the shifted row of each combo (variable var[c], offset off[c]; off == nullptr: not shifted).
__global__ void shifted_count_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                     const int64_t* __restrict__ var, const int32_t* __restrict__ off,
                                     int64_t n_combos, int64_t L, int method, int64_t* __restrict__ count) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= n_combos) return;
    const int64_t a = gptr[var[c]], b = gptr[var[c] + 1];
    if (off == nullptr) {
        count[c] = b - a;
        return;
    }
    ShiftRun r[2];
    shift_runs(int64_t(off[c]), L, method, r);
    int64_t n = 0;
    for (int q = 0; q < 2; ++q)
        if (r[q].hi > r[q].lo) n += lower_bound_idx(gidx, a, b, r[q].hi) - lower_bound_idx(gidx, a, b, r[q].lo);
    count[c] = n;
}

// The shifted rows (window positions increasing) at optr[c], one warp per combo.
__global__ void shifted_fill_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                    const double* __restrict__ gval, const int64_t* __restrict__ var,
                                    const int32_t* __restrict__ off, const int64_t* __restrict__ base,
                                    int64_t n_combos, int64_t L, int method, const int64_t* __restrict__ optr,
                                    int32_t* __restrict__ oidx, double* __restrict__ oval) {
    const int64_t c = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c >= n_combos) return;
    const int64_t a = gptr[var[c]], b = gptr[var[c] + 1];
    const int64_t b0 = base != nullptr ? base[c] : 0;
    int64_t w = optr[c];
    if (off == nullptr) {
        for (int64_t k = lane; k < b - a; k += 32) {
            oidx[w + k] = int32_t(b0 + gidx[a + k]);
            oval[w + k] = gval[a + k];
        }
        return;
    }
    ShiftRun r[2];
    shift_runs(int64_t(off[c]), L, method, r);
    for (int q = 0; q < 2; ++q) {
        if (r[q].hi <= r[q].lo) continue;
        const int64_t k0 = lower_bound_idx(gidx, a, b, r[q].lo), k1 = lower_bound_idx(gidx, a, b, r[q].hi);
        for (int64_t k = lane; k < k1 - k0; k += 32) {
            const int64_t src = r[q].sign > 0 ? k0 + k : k1 - 1 - k;
            oidx[w + k] = int32_t(b0 + r[q].a + r[q].sign * int64_t(gidx[src]));
            oval[w + k] = gval[src];
        }
        w += k1 - k0;
    }
}

// The by-window-position CSR of the (shifted) targets of a block: target j (variable first + j, offset off[j]) has
// its value at position p of its series at the window positions t with shifted(t, o) = p (mirror: up to two).
__device__ __forceinline__ int window_positions(int64_t p, int64_t o, int64_t L, int method, int64_t* t) {
    if (method == 0) {
        const int64_t L2 = 2 * L;
        int k = 0;
        int64_t t1 = p - o;
        while (t1 < 0) t1 += L2;
        if (t1 < L) t[k++] = t1;
        int64_t t2 = L2 - 1 - p - o;
        while (t2 < 0) t2 += L2;
        if (t2 < L) t[k++] = t2;
        return k;
    }
    int64_t t1 = p - o;
    while (t1 < 0) t1 += L;
    t[0] = t1;
    return 1;
}

__global__ void target_csr_count_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                        int64_t first, int64_t tb, const int32_t* __restrict__ off, int64_t L,
                                        int method, int32_t* __restrict__ count) {
    const int64_t j = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (j >= tb) return;
    const int64_t a = gptr[first + j], b = gptr[first + j + 1];
    for (int64_t k = a + lane; k < b; k += 32) {
        const int64_t p = gidx[k];
        if (off == nullptr) {
            atomicAdd(count + p, 1);
            continue;
        }
        int64_t t[2];
        const int nt = window_positions(p, int64_t(off[j]), L, method, t);
        for (int q = 0; q < nt; ++q) atomicAdd(count + t[q], 1);
    }
}

// Fill (the order of the targets within one position does not matter: each target has one value there, and
// sparse_cross adds every value of a position to a different output).
__global__ void target_csr_fill_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                       const double* __restrict__ gval, int64_t first, int64_t tb,
                                       const int32_t* __restrict__ off, int64_t L, int method,
                                       int64_t* __restrict__ cursor, int32_t* __restrict__ tidx,
                                       double* __restrict__ tval) {
    const int64_t j = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (j >= tb) return;
    const int64_t a = gptr[first + j], b = gptr[first + j + 1];
    for (int64_t k = a + lane; k < b; k += 32) {
        const int64_t p = gidx[k];
        int64_t t[2];
        int nt = 1;
        if (off == nullptr) t[0] = p;
        else nt = window_positions(p, int64_t(off[j]), L, method, t);
        for (int q = 0; q < nt; ++q) {
            const int64_t w = atomicAdd(reinterpret_cast<unsigned long long*>(cursor + t[q]), 1ull);
            tidx[w] = int32_t(j);
            tval[w] = gval[k];
        }
    }
}

// Moments of the sparse source rows: row r = combo r / l at lag lags[r % l]; over the valid samples t (the value
// y(t - L) at row position t - L): sacc[r] = [sum y, sum y^2, sum y cb_b(t) for b < mc] (cb: the condition rows, c
// at t + tau then at t), one thread per row in increasing order. gram (l > 1): sum y(t - L_a) y(t - L_b) of the
// pairs a <= b of each combo. Several surrogates in one call: the positions of combo c are offset by a multiple of
// the period (the length of the segment) and valid repeats the samples of the segment (T = copies x period).
__global__ void surrogate_sparse_moments_kernel(const int64_t* __restrict__ optr, const int32_t* __restrict__ oidx,
                                      const double* __restrict__ oval, int64_t n_combos, const int64_t* __restrict__ lags,
                                      int l, const uint8_t* __restrict__ valid, int64_t T, int64_t period,
                                      const double* __restrict__ cb, int mc, double* __restrict__ sacc,
                                      double* __restrict__ gram) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int np = l * (l + 1) / 2;
    const int64_t n_rows = n_combos * l;
    if (id < n_rows) {
        const int64_t c = id / l, L = lags[id % l];
        double acc[2 + 2 * kMaxQ];
        for (int q = 0; q < 2 + mc; ++q) acc[q] = 0.0;
        for (int64_t k = optr[c]; k < optr[c + 1]; ++k) {
            const int64_t t = int64_t(oidx[k]) + L;
            if (t >= T || !valid[t]) continue;
            const double v = oval[k];
            acc[0] += v;
            acc[1] += v * v;
            for (int b = 0; b < mc; ++b) acc[2 + b] += v * cb[int64_t(b) * period + t % period];
        }
        for (int q = 0; q < 2 + mc; ++q) sacc[id * (2 + mc) + q] = acc[q];
        return;
    }
    if (l < 2) return;
    const int64_t gid = id - n_rows;
    if (gid >= n_combos * np) return;
    const int64_t c = gid / np;
    int q = int(gid % np), x = 0;
    while (q >= l - x) {
        q -= l - x;
        ++x;
    }
    const int y = x + q;
    const int64_t Lx = lags[x], Ly = lags[y], a = optr[c], b = optr[c + 1];
    double s = 0.0;
    for (int64_t k = a; k < b; ++k) {            // y(t - Lx) at position oidx[k]: t = oidx[k] + Lx
        const int64_t t = int64_t(oidx[k]) + Lx;
        if (t >= T || !valid[t]) continue;
        const int64_t k2 = lower_bound_idx(oidx, a, b, t - Ly);
        if (k2 < b && int64_t(oidx[k2]) == t - Ly) s += oval[k] * oval[k2];
    }
    gram[gid] = s;
}

// The products of the series with the target rows as products with the rows of the block: G[r][a][j] = (G[r][a][j]
// - mean_j sum_r) scale_j for the kv target rows a of the kw rows of each target (the target rows (x - mean) scale;
// sum_r: the sum of row r); the rows of the conditions (a >= kv, the block shift) are products with the conditions
// as they are.
__global__ void sparse_rows_to_targets_kernel(double* __restrict__ G, int64_t n_rows, int kw, int kv, int64_t tb,
                                              const double* __restrict__ sacc, int nvs,
                                              const double* __restrict__ mean, const double* __restrict__ scale) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= n_rows * kw * tb) return;
    const int64_t r = id / (int64_t(kw) * tb), a = (id / tb) % kw, j = id % tb;
    if (a >= kv) return;
    G[id] = (G[id] - mean[j] * sacc[r * nvs]) * scale[j];
}

// The block shift with sparse rows: the products of each sparse row with the condition rows of every target of the
// block (condition c at t + tau, then at t, read at the offset of the target in the surrogate of the copy of the
// sample axis that t falls in, offsets (copies, tb); one segment, as in gather_residues),
// one block per row, each thread the targets j = threadIdx.x + k blockDim.x: one chain of fused multiply-adds over the
// nonzeros of the row in increasing order for each output (as sparse_cross). G: (rows, kw, tb), rows kv .. kw - 1.
__global__ void sparse_condition_products_kernel(const int64_t* __restrict__ optr, const int32_t* __restrict__ oidx,
                                                 const double* __restrict__ oval, const int64_t* __restrict__ row_of,
                                                 const int32_t* __restrict__ lag, const uint8_t* __restrict__ valid,
                                                 int64_t n_time, const double* __restrict__ cond, int m, int kv,
                                                 int64_t tau, const int32_t* __restrict__ offsets, int64_t L,
                                                 int method, int64_t tb, double* __restrict__ G) {
    const int64_t r = blockIdx.x;
    const int64_t c0 = row_of[r], Lg = lag[r];
    const int kw = kv + 2 * m;
    double* out = G + r * kw * tb;
    for (int64_t k = optr[c0]; k < optr[c0 + 1]; ++k) {
        const int64_t t = int64_t(oidx[k]) + Lg;
        if (t >= n_time || !valid[t]) continue;
        const int64_t copy = t / L, tl = t - copy * L;           // copy of the segment: surrogate of the batch
        const double v = oval[k];
        for (int64_t j = threadIdx.x; j < tb; j += blockDim.x) {
            const int64_t o = offsets[copy * tb + j];
            for (int b = 0; b < 2 * m; ++b) {
                const int64_t c = b < m ? b : b - m, delta = b < m ? tau : 0;
                const double x = cond[c * L + shifted(tl + delta, o, L, method)];
                double* y = out + int64_t(kv + b) * tb + j;
                *y = __fma_rn(v, x, *y);
            }
        }
    }
}

// ---------------------------------------------------------------- per-pair statistics
// The continued fraction 1 / (1 + t_1 / (1 + t_2 / (1 + ...))) of the regularized incomplete beta function I_x(a, b),
// with t_(2m) = m (b - m) x / ((a + 2m - 1)(a + 2m)) and t_(2m+1) = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)),
// by the modified Lentz method. It ends when two terms in a row change the value by less than 1e-15 of it (an exact
// zero term ends the fraction itself). Used for x < (a + 1) / (a + b + 2), where it needs O(sqrt(max(a, b))) terms.
__device__ double beta_fraction(double a, double b, double x) {
    constexpr double tiny = 1e-300;
    double ratio = 1.0, inverse = 0.0, value = 1.0;
    int settled = 0;
    for (int n = 1; n < 4000 && settled < 2; ++n) {
        const double m = double(n / 2);
        const double term = (n & 1) ? -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
                                    : m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        inverse = 1.0 + term * inverse;
        if (fabs(inverse) < tiny) inverse = tiny;
        inverse = 1.0 / inverse;
        ratio = 1.0 + term / ratio;
        if (fabs(ratio) < tiny) ratio = tiny;
        const double step = ratio * inverse;
        value *= step;
        settled = fabs(step - 1.0) < 1e-15 ? settled + 1 : 0;
    }
    return 1.0 / value;
}

// Upper tail of the F distribution with (d, d S) degrees of freedom at f: the regularized incomplete beta function
// I_x(d S / 2, d / 2) at x = S / (S + f). This is the reference of a variable with a scaled chi-square distribution of
// d degrees of freedom divided by the mean of S independent draws of the same distribution, whatever the scale. The
// front factor x^a (1 - x)^b / B(a, b) is formed in log space, with 1 - x = f / (S + f) taken directly, and the
// fraction runs on the side where it converges (I_x(a, b) = 1 - I_(1 - x)(b, a)), all in double precision.
__device__ double f_upper(double f, double d, double S) {
    if (!(f > 0.0)) return 1.0;
    const double a = 0.5 * d * S, b = 0.5 * d;
    const double x = S / (S + f), y = f / (S + f);
    if (!(x > 0.0)) return 0.0;
    const double log_front = -a * log1p(f / S) + b * log(y) + lgamma(a + b) - lgamma(a) - lgamma(b);
    if (x < (a + 1.0) / (a + b + 2.0)) {
        const double p = exp(log_front) * beta_fraction(a, b, x) / a;
        return p > 1.0 ? 1.0 : p;
    }
    const double q = exp(log_front) * beta_fraction(b, a, y) / b;
    return q > 1.0 ? 0.0 : 1.0 - q;
}

// The moments of the S surrogate values of pair p in surrogate order (sum, sum of R^2, the count >= the observed
// value), then the squared deviations about the mean (a second pass), and every output of the pair.
__device__ __forceinline__ void pair_moments(const float* values, float obs, int64_t p, int S, bool distinct_ok, int dof,
                                             float* mean_out, float* std_out, float* effective_out, double* z_out,
                                             double* mean64_out, double* ss_out, uint8_t* valid_out,
                                             int32_t* count_ge_out, double* scaled_out) {
    constexpr double kLn2 = 0.69314718055994530942;
    double sum = 0.0, r2 = 0.0;
    int32_t ge = 0;
    for (int s = 0; s < S; ++s) {
        const double v = double(values[s]);
        sum += v;
        r2 += -expm1(-2.0 * kLn2 * v);
        ge += values[s] >= obs ? 1 : 0;
    }
    const double r2_mean = r2 / double(S);
    const double r2_obs = -expm1(-2.0 * kLn2 * double(obs));
    // R^2 of a pair without coupling is taken as a scaled chi-square variable with d degrees of freedom, for the
    // observed value and for each surrogate alike, so the ratio of the observed R^2 to the mean of the S surrogate
    // values is referred to F(d, d S): the scale is an estimate from S values, which the F tail accounts for.
    if (dof == 1) {
        scaled_out[p] = r2_mean > 0.0 ? f_upper(r2_obs / r2_mean, 1.0, double(S)) : 1.0;
    } else {
        // several source lags: the degrees of freedom of the scaled chi-square from the mean and the variance of
        // the surrogate R^2 (Satterthwaite: 2 mean^2 / variance), at least 1 and at most the number of lags
        double r2_ss = 0.0;
        for (int s = 0; s < S; ++s) {
            const double d = -expm1(-2.0 * kLn2 * double(values[s])) - r2_mean;
            r2_ss += d * d;
        }
        const double r2_var = r2_ss / double(S - 1);
        double d_eff = r2_var > 0.0 ? 2.0 * r2_mean * r2_mean / r2_var : double(dof);
        d_eff = d_eff < 1.0 ? 1.0 : (d_eff > double(dof) ? double(dof) : d_eff);
        scaled_out[p] = r2_mean > 0.0 ? f_upper(r2_obs / r2_mean, d_eff, double(S)) : 1.0;
    }
    const double mean = sum / double(S);
    const double pooled_mean = sum * (1.0 / double(S));
    double ss = 0.0;
    for (int s = 0; s < S; ++s) {
        const double d = double(values[s]) - pooled_mean;
        ss += d * d;
    }
    const bool ok = ss > 0.0 && distinct_ok;
    const double sample_sd = sqrt(ss / double(S - 1));
    mean_out[p] = float(mean);
    std_out[p] = float(sample_sd);
    effective_out[p] = obs - float(mean);
    z_out[p] = ok ? (double(obs) - pooled_mean) / sample_sd : -INFINITY;
    mean64_out[p] = pooled_mean;
    ss_out[p] = ss;
    valid_out[p] = ok ? 1 : 0;
    count_ge_out[p] = ge;
}

// One block of `padded` threads (a power of two >= S, at least 32) per pair p of a unit (S values store[p * S ..]):
// bitonic sort for the number of distinct values; thread 0 adds the values in surrogate order (their sum), then the
// squared deviations about the mean (second pass). Outputs: the mean and the sample standard deviation (the squared
// deviations over S - 1, float32), observed - mean (float32), the z-score of the observed value against the
// surrogates (sample sd; -inf when the pair is not valid), the float64 mean and sum of squared deviations, the valid
// flag (spread > 0 and at least min_distinct distinct values), the number of surrogates >= the observed value, and
// the scaled chi-square p-value: with R^2 = 1 - 2^(-2 TE) (the squared partial correlation, or the squared multiple
// partial correlation of dof source lags), the upper tail of F(d, d S) at R^2_observed / mean(R^2 of the surrogates),
// with d = 1 for one source lag and the Satterthwaite value within [1, dof] for several (1 when that mean is 0). R^2
// of the null is taken as a scaled chi-square variable with d degrees of freedom whose scale the S surrogates
// estimate, which makes the ratio F(d, d S) and not chi-square(d) / d.
__global__ void pair_statistics_kernel(const float* __restrict__ store, const float* __restrict__ observed,
                                       const uint8_t* __restrict__ tested, int64_t n_pairs, int S, int padded,
                                       int min_distinct, int dof, float* __restrict__ mean_out,
                                       float* __restrict__ std_out, float* __restrict__ effective_out,
                                       double* __restrict__ z_out, double* __restrict__ mean64_out,
                                       double* __restrict__ ss_out, uint8_t* __restrict__ valid_out,
                                       int32_t* __restrict__ count_ge_out, double* __restrict__ scaled_out) {
    const int64_t p = blockIdx.x;
    if (p >= n_pairs) return;
    extern __shared__ unsigned char shared_bytes[];
    float* sorted = reinterpret_cast<float*>(shared_bytes);
    int32_t* flag = reinterpret_cast<int32_t*>(sorted + padded);
    const int tid = threadIdx.x;
    const float* values = store + p * S;
    const float obs = observed[p];
    if (!tested[p]) {
        if (tid == 0) {
            mean_out[p] = 0.0f;
            std_out[p] = 0.0f;
            effective_out[p] = 0.0f;
            z_out[p] = -INFINITY;
            mean64_out[p] = 0.0;
            ss_out[p] = 0.0;
            valid_out[p] = 0;
            count_ge_out[p] = 0;
            scaled_out[p] = 1.0;
        }
        return;
    }
    const float value = tid < S ? values[tid] : INFINITY;
    sorted[tid] = value;
    __syncthreads();
    for (int size = 2; size <= padded; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int partner = tid ^ stride;
            if (partner > tid) {
                const bool ascending = (tid & size) == 0;
                const float left = sorted[tid], right = sorted[partner];
                if ((ascending && left > right) || (!ascending && left < right)) {
                    sorted[tid] = right;
                    sorted[partner] = left;
                }
            }
            __syncthreads();
        }
    }
    flag[tid] = (tid < S && (tid == 0 || sorted[tid] != sorted[tid - 1])) ? 1 : 0;
    __syncthreads();
    for (int stride = padded / 2; stride > 0; stride >>= 1) {
        if (tid < stride) flag[tid] += flag[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
        pair_moments(values, obs, p, S, flag[0] >= min_distinct, dof, mean_out, std_out, effective_out, z_out,
                     mean64_out, ss_out, valid_out, count_ge_out, scaled_out);
}

// pair_statistics_kernel without the distinct count (valid: spread > 0), one thread per pair: the same arithmetic
// in the same order for every output.
__global__ void pair_moments_kernel(const float* __restrict__ store, const float* __restrict__ observed,
                                    const uint8_t* __restrict__ tested, int64_t n_pairs, int S, int dof,
                                    float* __restrict__ mean_out, float* __restrict__ std_out,
                                    float* __restrict__ effective_out, double* __restrict__ z_out,
                                    double* __restrict__ mean64_out, double* __restrict__ ss_out,
                                    uint8_t* __restrict__ valid_out, int32_t* __restrict__ count_ge_out,
                                    double* __restrict__ scaled_out) {
    const int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    if (!tested[p]) {
        mean_out[p] = 0.0f;
        std_out[p] = 0.0f;
        effective_out[p] = 0.0f;
        z_out[p] = -INFINITY;
        mean64_out[p] = 0.0;
        ss_out[p] = 0.0;
        valid_out[p] = 0;
        count_ge_out[p] = 0;
        scaled_out[p] = 1.0;
        return;
    }
    pair_moments(store + p * S, observed[p], p, S, true, dof, mean_out, std_out, effective_out, z_out, mean64_out,
                 ss_out, valid_out, count_ge_out, scaled_out);
}

// ---------------------------------------------------------------- pooled null
// Every surrogate value of a valid pair, standardized by the mean and sd of the other S - 1 surrogates of the pair,
// is located among the sorted observed z-scores of its stratum (the number of them at or below it); hits counts the
// locations: stratum h has its n_h + 1 counters at hits[first[h] + h ..]. The values from 0 on are also counted in
// the cells of width 1/16 of the fitted tail of the histogram test (tail[h * 4097 + min(floor(16 v), 4096)], see
// _tail_counts). One thread per (pair, surrogate).
__global__ void pooled_hits_kernel(const float* __restrict__ store, const double* __restrict__ mean64,
                                   const double* __restrict__ ss, const uint8_t* __restrict__ valid,
                                   const int32_t* __restrict__ strata, int64_t n_pairs, int S,
                                   const double* __restrict__ sorted_z, const int64_t* __restrict__ first,
                                   unsigned long long* __restrict__ hits, unsigned long long* __restrict__ tail) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= n_pairs * S) return;
    const int64_t p = id / S;
    if (!valid[p]) return;
    const double original = double(store[id]);
    const double inverse_n1 = 1.0 / double(S - 1);
    const double inverse_n2 = 1.0 / double(S - 2);
    const double mean = mean64[p];
    const double centered = original - mean;
    const double loo_mean = mean - centered * inverse_n1;
    const double loo_var = fmax(ss[p] - centered * centered * double(S) * inverse_n1, 0.0) * inverse_n2;
    const double loo_sd = sqrt(loo_var);
    const double value = loo_sd > 0.0 ? (original - loo_mean) / loo_sd : 0.0;
    const int h = strata[p];
    if (value >= 0.0) {
        const double cell = floor(value * 16.0);
        atomicAdd(tail + int64_t(h) * 4097 + (cell < 4096.0 ? int64_t(cell) : int64_t(4096)), 1ULL);
    }
    const int64_t a = first[h], b = first[h + 1];
    int64_t lo = a, hi = b;                              // first sorted value > value (searchsorted right)
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (sorted_z[mid] <= value) lo = mid + 1;
        else hi = mid;
    }
    atomicAdd(hits + (a + h) + (lo - a), 1ULL);
}

// ---------------------------------------------------------------- shifted blocks of several segments
// Circular shift (the window of a segment holds the values of the segment, so standardizing the series once within
// each segment gives the TE of standardizing every window again): row a of target j at sample t of segment g
// (start a_g, length L_g) is the series of the target standardized with the mean and sd of segment g, read at
// a_g + shifted(t - a_g + delta_a, o_jg, L_g) with the offset o_jg of the target in segment g. Its CRT residues, with
// the exponent of the whole series, are gathered from those of the series; the moments of every surrogate add the
// range sums of the segments in segment order (the first one as it is, then each next one added), each from the
// segment tree of the period sequence of that segment (one tree for each (target, sequence, segment)). With one
// segment these are the expressions of the one-segment kernels above, so they give their bits (tests).
template <typename TIn>
__device__ __forceinline__ double segment_value(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                                const double* __restrict__ mean, const double* __restrict__ scale,
                                                int64_t G, bool standardize, const double* __restrict__ cond,
                                                int64_t src, int64_t p, int64_t g) {
    if (src < tb)
        return standardize ? (double(raw[src * T + p]) - mean[src * G + g]) * scale[src * G + g]
                           : double(raw[src * T + p]);
    return cond[(src - tb) * T + p];
}

template <typename TIn>
__global__ void segment_exponent_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                        const double* __restrict__ mean, const double* __restrict__ scale, int64_t G,
                                        bool standardize, const double* __restrict__ cond,
                                        const int32_t* __restrict__ seg_of, int64_t n_series,
                                        int32_t* __restrict__ expo) {
    __shared__ double shared[kThreads];
    for (int64_t r = blockIdx.x; r < n_series; r += gridDim.x) {
        double mx = 0.0;
        for (int64_t p = threadIdx.x; p < T; p += blockDim.x)
            mx = fmax(mx, fabs(segment_value(raw, T, tb, mean, scale, G, standardize, cond, r, p, seg_of[p])));
        shared[threadIdx.x] = mx;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) shared[threadIdx.x] = fmax(shared[threadIdx.x], shared[threadIdx.x + stride]);
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int e = 0;
            if (shared[0] > 0.0) frexp(shared[0], &e);
            expo[r] = e;
        }
        __syncthreads();
    }
}

template <typename TIn>
__global__ void segment_columns_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                       const double* __restrict__ mean, const double* __restrict__ scale, int64_t G,
                                       bool standardize, const double* __restrict__ cond,
                                       const int32_t* __restrict__ seg_of, int64_t n_series, int64_t p0, int64_t w,
                                       double* __restrict__ out) {
    for (int64_t r = blockIdx.y; r < n_series; r += gridDim.y)
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < w; i += int64_t(gridDim.x) * blockDim.x)
            out[r * w + i] = segment_value(raw, T, tb, mean, scale, G, standardize, cond, r, p0 + i, seg_of[p0 + i]);
}

// Position of sample column t of segment g read by the shifted row (delta, offset o of the segment).
__device__ __forceinline__ int64_t segment_position(int64_t t, int64_t delta, int64_t o, int64_t s0, int64_t L,
                                                    int method) {
    return s0 + shifted(t - s0 + delta, o, L, method);
}

__global__ void segment_gather_kernel(const int8_t* __restrict__ Zt, const int32_t* __restrict__ et,
                                      const int8_t* __restrict__ Zc, const int32_t* __restrict__ ec, int64_t T,
                                      int64_t tb, int kv, int m, int64_t tau, int64_t step,
                                      const int64_t* __restrict__ cols, const int32_t* __restrict__ segv, int64_t nc,
                                      const int32_t* __restrict__ offsets, const int64_t* __restrict__ seg_start,
                                      const int64_t* __restrict__ seg_len, int64_t G, int method, int n_moduli,
                                      int8_t* __restrict__ out, int64_t rows_pad, int64_t ncp,
                                      int32_t* __restrict__ expo) {
    const int64_t rows = int64_t(kv + 2 * m) * tb;
    for (int64_t row = blockIdx.y; row < rows_pad; row += gridDim.y) {
        if (row >= rows) {
            for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < ncp;
                 i += int64_t(gridDim.x) * blockDim.x)
                for (int u = 0; u < n_moduli; ++u) out[(int64_t(u) * rows_pad + row) * ncp + i] = 0;
            continue;
        }
        const int64_t a = row / tb, j = row % tb;
        int64_t src, delta;
        block_row(a, j, tb, kv, m, tau, step, src, delta);
        const int8_t* z = src < tb ? Zt + src * T : Zc + (src - tb) * T;
        const int64_t zplane = src < tb ? tb * T : int64_t(m) * T;
        if (blockIdx.x == 0 && threadIdx.x == 0) expo[row] = src < tb ? et[src] : ec[src - tb];
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < ncp; i += int64_t(gridDim.x) * blockDim.x) {
            if (i >= nc) {
                for (int u = 0; u < n_moduli; ++u) out[(int64_t(u) * rows_pad + row) * ncp + i] = 0;
                continue;
            }
            const int64_t g = segv[i];
            const int64_t p = segment_position(cols[i], delta, offsets[j * G + g], seg_start[g], seg_len[g], method);
            for (int u = 0; u < n_moduli; ++u) out[(int64_t(u) * rows_pad + row) * ncp + i] = z[u * zplane + p];
        }
    }
}

template <typename TIn>
__global__ void segment_rows_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                    const double* __restrict__ mean, const double* __restrict__ scale, int64_t G,
                                    bool standardize, const double* __restrict__ cond, int kv, int m, int64_t tau,
                                    int64_t step, const int64_t* __restrict__ cols, const int32_t* __restrict__ segv,
                                    int64_t nc, const int32_t* __restrict__ offsets,
                                    const int64_t* __restrict__ seg_start, const int64_t* __restrict__ seg_len,
                                    int method, double* __restrict__ TP) {
    const int64_t rows = int64_t(kv + 2 * m) * tb;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t a = row / tb, j = row % tb;
        int64_t src, delta;
        block_row(a, j, tb, kv, m, tau, step, src, delta);
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < nc; i += int64_t(gridDim.x) * blockDim.x) {
            const int64_t g = segv[i];
            const int64_t p = segment_position(cols[i], delta, offsets[j * G + g], seg_start[g], seg_len[g], method);
            TP[row * nc + i] = segment_value(raw, T, tb, mean, scale, G, standardize, cond, src, p, g);
        }
    }
}

// The sequence of segment g has period P_g (mirror 2 L_g, circular L_g); its tree (2 P_g float64) starts at 2 poff_g
// in the trees of its (target, spec) (poff: the sum of the periods of the segments before g). One block per (tree,
// segment), the levels of build_trees_kernel.
template <typename TIn>
__global__ void segment_trees_kernel(const TIn* __restrict__ raw, int64_t T, int64_t tb,
                                     const double* __restrict__ mean, const double* __restrict__ scale, int64_t G,
                                     bool standardize, const double* __restrict__ cond, int method,
                                     const int32_t* __restrict__ spec, int n_spec, int64_t j_first,
                                     const int64_t* __restrict__ seg_start, const int64_t* __restrict__ seg_len,
                                     const int64_t* __restrict__ poff, int64_t Ptot, double* __restrict__ trees) {
    const int64_t g = blockIdx.x % G;
    const int64_t tree = blockIdx.x / G;
    const int r = int(tree % n_spec);
    const int64_t j = j_first + tree / n_spec;
    const int32_t* sp = spec + 5 * r;
    const int64_t L = seg_len[g], s0 = seg_start[g];
    const int64_t P = method == 0 ? 2 * L : L;
    const int64_t src1 = sp[0] == 0 ? j : tb + sp[1];
    const int64_t src2 = sp[2] < 0 ? -1 : (sp[2] == 0 ? j : tb + sp[3]);
    int64_t D = sp[4] % P;
    if (D < 0) D += P;
    double* t = trees + tree * 2 * Ptot + 2 * poff[g];
    for (int64_t u = threadIdx.x; u < P; u += blockDim.x) {
        const int64_t p1 = method == 0 ? (u < L ? u : 2 * L - 1 - u) : u;
        double v = segment_value(raw, T, tb, mean, scale, G, standardize, cond, src1, s0 + p1, g);
        if (src2 >= 0) {
            int64_t w = u + D;
            if (w >= P) w -= P;
            const int64_t p2 = method == 0 ? (w < L ? w : 2 * L - 1 - w) : w;
            v = v * segment_value(raw, T, tb, mean, scale, G, standardize, cond, src2, s0 + p2, g);
        }
        t[P + u] = v;
    }
    __syncthreads();
    int top = 0;
    while ((int64_t(1) << (top + 1)) <= P - 1) ++top;
    for (int k = top; k >= 0; --k) {
        const int64_t lo = int64_t(1) << k, hi = (int64_t(1) << (k + 1)) < P ? (int64_t(1) << (k + 1)) : P;
        for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) t[i] = t[2 * i] + t[2 * i + 1];
        __syncthreads();
    }
}

// acc[s][j][q]: the range sums of the segments with samples (N_g = L_g - lead - tau > 0) from (lead + delta + o_sjg)
// mod P_g, added in segment order. offsets (S, tb, G).
__global__ void segment_moments_kernel(const double* __restrict__ trees, const double* __restrict__ shared_trees,
                                       const int32_t* __restrict__ table, int n_mom, int n_spec, int64_t j_first,
                                       int64_t nt, int64_t tb, int64_t S, const int32_t* __restrict__ offsets,
                                       int64_t lead, int64_t tau, const int64_t* __restrict__ seg_len,
                                       const int64_t* __restrict__ poff, int64_t G, int64_t Ptot, int method,
                                       double* __restrict__ acc) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= S * nt * n_mom) return;
    const int q = int(id % n_mom);
    const int64_t jj = (id / n_mom) % nt, s = id / (n_mom * nt);
    const int32_t* row = table + 3 * q;
    const double* t0 = row[1] ? shared_trees + int64_t(row[0]) * 2 * Ptot : trees + (jj * n_spec + row[0]) * 2 * Ptot;
    const int32_t* off = offsets + (s * tb + j_first + jj) * G;
    double total = 0.0;
    bool first = true;
    for (int64_t g = 0; g < G; ++g) {
        const int64_t L = seg_len[g], N = L - lead - tau;
        if (N <= 0) continue;
        const int64_t P = method == 0 ? 2 * L : L;
        int64_t start = (lead + int64_t(row[2]) + int64_t(off[g])) % P;
        if (start < 0) start += P;
        const double v = cyclic_sum(t0 + 2 * poff[g], P, start, N);
        total = first ? v : total + v;
        first = false;
    }
    acc[(s * tb + j_first + jj) * n_mom + q] = total;
}

// ---------------------------------------------------------------- rebuilt shifted blocks (several segments, mirror)
// The rows of a shifted block whose windows are standardized again (target_rows with the window statistics,
// target_moments, crt_residues of gaussian_te_cuda) in two kernels with the same arithmetic: (A) one block per target
// makes its kv rows at the samples of the chunk (the expressions of target_rows_kernel), adds its moments in the
// order of target_moments_kernel (each thread the samples threadIdx.x + k blockDim.x, then block_sum_add) and takes
// the exponent of each row (frexp of max |x|, as the row exponents of crt_residues); (B) the residue planes of the
// rows with those exponents, every entry written once (the padding as zeros). The residues of X = rint(x 2^(bits -
// e)) are a function of X, here from the two 32-bit halves of |X| with one multiply-high reduction for each modulus.
constexpr int kMaxRebuildKv = 4;
constexpr int kMaxRebuildMoments = kMaxRebuildKv + kMaxRebuildKv * (kMaxRebuildKv + 1) / 2;
constexpr int kResidueModuli = 20;
__constant__ int c_res_m[kResidueModuli];          // the CRT moduli of gaussian_te_cuda (kCrtModuli)
__constant__ unsigned c_res_magic[kResidueModuli];  // ceil(2^32 / m)
__constant__ unsigned c_res_two32[kResidueModuli];  // 2^32 mod m

template <typename TIn>
__global__ void __launch_bounds__(kThreads) rebuild_rows_kernel(
        const TIn* __restrict__ raw, int64_t T, int64_t tb, int kv, int64_t tau, int64_t step,
        const double* __restrict__ mean, const double* __restrict__ sd, const int64_t* __restrict__ cols,
        const int32_t* __restrict__ segv, int64_t nc, int64_t G, bool standardize, const int32_t* __restrict__ offsets,
        const int64_t* __restrict__ seg_start, const int64_t* __restrict__ seg_len, int method,
        double* __restrict__ TP, double* __restrict__ acc, int32_t* __restrict__ expo) {
    __shared__ double red[kThreads];
    const int64_t j = blockIdx.x;
    const int nvt = kv + kv * (kv + 1) / 2;
    double part[kMaxRebuildMoments], mx[kMaxRebuildKv], v[kMaxRebuildKv];
    for (int q = 0; q < nvt; ++q) part[q] = 0.0;
    for (int a = 0; a < kv; ++a) mx[a] = 0.0;
    const TIn* x = raw + j * T;
    for (int64_t i = threadIdx.x; i < nc; i += blockDim.x) {
        const int64_t g = segv[i];
        const int64_t start = seg_start[g], o = offsets[j * G + g], L = seg_len[g];
        const double mu = mean[j * G + g], s = sd[j * G + g];
        for (int a = 0; a < kv; ++a) {
            const int64_t shift_t = a == 0 ? tau : -(a - 1) * step;
            const int64_t at = start + shifted(cols[i] + shift_t - start, o, L, method);
            v[a] = zscore(double(x[at]), mu, s, standardize);
            TP[(int64_t(a) * tb + j) * nc + i] = v[a];
            mx[a] = fmax(mx[a], fabs(v[a]));
            part[a] += v[a];
        }
        int q = kv;
        for (int a = 0; a < kv; ++a)
            for (int b = a; b < kv; ++b) part[q++] += v[a] * v[b];
    }
    for (int q = 0; q < nvt; ++q) {
        block_sum_add(part[q], acc + j * nvt + q);
        __syncthreads();
    }
    for (int a = 0; a < kv; ++a) {
        red[threadIdx.x] = mx[a];
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) red[threadIdx.x] = fmax(red[threadIdx.x], red[threadIdx.x + stride]);
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int e = 0;
            if (red[0] > 0.0) frexp(red[0], &e);
            expo[int64_t(a) * tb + j] = e;
        }
        __syncthreads();
    }
}

// u mod m for u < 2^32 (the quotient estimate of ceil(2^32 / m) is the quotient or one more)
__device__ __forceinline__ unsigned residue_mod32(unsigned u, int i) {
    const unsigned m = unsigned(c_res_m[i]);
    const unsigned qm = __umulhi(u, c_res_magic[i]) * m;
    return qm > u ? u - qm + m : u - qm;
}

__global__ void rows_residues_kernel(const double* __restrict__ X, int64_t nrows, int64_t nc,
                                     const int32_t* __restrict__ expo, int n_moduli, int bits, int8_t* __restrict__ out,
                                     int64_t rows_pad, int64_t ncp) {
    for (int64_t r = blockIdx.y; r < rows_pad; r += gridDim.y) {
        const int e = r < nrows ? expo[r] : 0;
        for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < ncp; k += int64_t(gridDim.x) * blockDim.x) {
            int8_t* o = out + r * ncp + k;
            if (r >= nrows || k >= nc) {
                for (int i = 0; i < n_moduli; ++i) o[int64_t(i) * rows_pad * ncp] = 0;
                continue;
            }
            const long long x = llrint(ldexp(X[r * nc + k], bits - e));
            const bool neg = x < 0;
            const unsigned long long u = neg ? 0ull - static_cast<unsigned long long>(x) : static_cast<unsigned long long>(x);
            const unsigned hi = unsigned(u >> 32), lo = unsigned(u);
            for (int i = 0; i < n_moduli; ++i) {
                const int m = c_res_m[i];
                int rr = int(residue_mod32(residue_mod32(hi, i) * c_res_two32[i] + residue_mod32(lo, i), i));
                if (neg && rr) rr = m - rr;
                o[int64_t(i) * rows_pad * ncp] = static_cast<int8_t>(rr > (m - 1) / 2 ? rr - m : rr);
            }
        }
    }
}

// ---------------------------------------------------------------- host entry points
void check_cuda(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
}

torch::Tensor offsets(torch::Tensor variables, torch::Tensor surrogates, torch::Tensor seg_len, int64_t n_vars,
                      int64_t seed, int64_t method, int64_t pair_len) {
    check_cuda(variables, "variables");
    check_cuda(surrogates, "surrogates");
    check_cuda(seg_len, "seg_len");
    const c10::cuda::CUDAGuard guard(variables.device());
    const int64_t n = variables.numel(), G = seg_len.numel();
    auto out = torch::empty({n, G}, variables.options().dtype(torch::kInt32));
    if (n * G == 0) return out;
    if (G == 1)
        offsets_kernel<<<blocks_for(n * G), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            variables.data_ptr<int64_t>(), surrogates.data_ptr<int32_t>(), n, seg_len.data_ptr<int64_t>(), G, n_vars,
            uint64_t(seed), int(method), out.data_ptr<int32_t>());
    else
        offsets_combination_kernel<<<blocks_for(n), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            variables.data_ptr<int64_t>(), surrogates.data_ptr<int32_t>(), n, seg_len.data_ptr<int64_t>(), G, n_vars,
            uint64_t(seed), int(method), pair_len, out.data_ptr<int32_t>());
    GS_CHECK(cudaGetLastError());
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> segment_stats(torch::Tensor raw, torch::Tensor row_of,
                                                       c10::optional<torch::Tensor> offsets_opt, torch::Tensor seg_start,
                                                       torch::Tensor seg_len, int64_t method) {
    check_cuda(raw, "raw");
    check_cuda(row_of, "row_of");
    TORCH_CHECK((raw.scalar_type() == torch::kFloat32 || raw.scalar_type() == torch::kFloat64) && raw.dim() == 2,
                "raw must be (rows, T) float32 or float64");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t n = row_of.numel(), G = seg_start.numel(), T = raw.size(1);
    const int32_t* off = nullptr;
    if (offsets_opt.has_value()) {
        check_cuda(*offsets_opt, "offsets");
        TORCH_CHECK(offsets_opt->numel() == n * G, "offsets must be (rows, segments)");
        off = offsets_opt->data_ptr<int32_t>();
    }
    auto dopt = raw.options().dtype(torch::kFloat64);
    auto mean = torch::empty({n, G}, dopt), sd = torch::empty({n, G}, dopt);
    if (n * G == 0) return {mean, sd};
    if (raw.scalar_type() == torch::kFloat32)
        segment_stats_kernel<float><<<blocks_for(n * G * 32), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<float>(), T, row_of.data_ptr<int32_t>(), n, off, seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), G, int(method), mean.data_ptr<double>(), sd.data_ptr<double>());
    else
        segment_stats_kernel<double><<<blocks_for(n * G * 32), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<double>(), T, row_of.data_ptr<int32_t>(), n, off, seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), G, int(method), mean.data_ptr<double>(), sd.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return {mean, sd};
}

// Source rows of a chunk: (n_combos * l, nc) float64.
torch::Tensor source_rows(torch::Tensor raw, torch::Tensor row_of, c10::optional<torch::Tensor> offsets_opt,
                          torch::Tensor mean, torch::Tensor sd, torch::Tensor lags, torch::Tensor cols,
                          torch::Tensor segv, torch::Tensor seg_start, torch::Tensor seg_len, int64_t method,
                          bool standardize) {
    check_cuda(raw, "raw");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t n = row_of.numel(), l = lags.numel(), nc = cols.numel(), G = seg_start.numel(), T = raw.size(1);
    TORCH_CHECK(l >= 1 && l <= kMaxLags, "1 to ", kMaxLags, " source lags");
    const bool shift = offsets_opt.has_value();
    auto S = torch::empty({n * l, nc}, raw.options().dtype(torch::kFloat64));
    if (n * l * nc == 0) return S;
    const unsigned gx = unsigned(std::min<int64_t>((nc + kThreads - 1) / kThreads, 64));
    dim3 grid(gx, unsigned(std::min<int64_t>(n * l, 65535)));
    TORCH_CHECK(raw.scalar_type() == torch::kFloat32 || raw.scalar_type() == torch::kFloat64,
                "raw must be float32 or float64");
    if (raw.scalar_type() == torch::kFloat32)
        source_rows_kernel<float><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<float>(), T, row_of.data_ptr<int32_t>(), shift ? offsets_opt->data_ptr<int32_t>() : nullptr,
            mean.data_ptr<double>(), sd.data_ptr<double>(), n, lags.data_ptr<int64_t>(), int(l),
            cols.data_ptr<int64_t>(), segv.data_ptr<int32_t>(), nc, seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), G, int(method), standardize, shift, S.data_ptr<double>());
    else
        source_rows_kernel<double><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<double>(), T, row_of.data_ptr<int32_t>(), shift ? offsets_opt->data_ptr<int32_t>() : nullptr,
            mean.data_ptr<double>(), sd.data_ptr<double>(), n, lags.data_ptr<int64_t>(), int(l),
            cols.data_ptr<int64_t>(), segv.data_ptr<int32_t>(), nc, seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), G, int(method), standardize, shift, S.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return S;
}

// Target rows of a block and chunk: (kv tb, nc) float64, or rows (a_base + a a_step) tb + j of out. raw: (tb, T)
// float32 or float64, or one row (raw_stride 0: a condition read at the offsets of each of the n_targets targets).
torch::Tensor target_rows(torch::Tensor raw, int64_t kv, int64_t tau, int64_t step, torch::Tensor mean,
                          torch::Tensor sd, torch::Tensor cols, torch::Tensor segv, bool standardize,
                          c10::optional<torch::Tensor> offsets_opt, c10::optional<torch::Tensor> seg_start_opt,
                          c10::optional<torch::Tensor> seg_len_opt, int64_t method, c10::optional<torch::Tensor> out_opt,
                          int64_t a_base, int64_t a_step, int64_t n_targets) {
    check_cuda(raw, "raw");
    TORCH_CHECK(raw.scalar_type() == torch::kFloat32 || raw.scalar_type() == torch::kFloat64,
                "raw must be float32 or float64");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t T = raw.size(1), nc = cols.numel(), G = mean.size(1);
    const int64_t tb = n_targets >= 0 ? n_targets : raw.size(0);
    const int64_t raw_stride = raw.size(0) == 1 && tb != 1 ? 0 : T;
    TORCH_CHECK(raw_stride == 0 || raw.size(0) == tb, "raw must have one row or one row for each target");
    TORCH_CHECK(mean.size(0) == tb && sd.size(0) == tb, "mean and sd must be (targets, segments)");
    const bool shift = offsets_opt.has_value();
    TORCH_CHECK(!shift || (seg_start_opt.has_value() && seg_len_opt.has_value() && offsets_opt->numel() == tb * G),
                "shifted target rows need offsets (targets x segments) and the segments");
    torch::Tensor TP;
    if (out_opt.has_value()) {
        TP = *out_opt;
        check_cuda(TP, "out");
        TORCH_CHECK(TP.scalar_type() == torch::kFloat64 && TP.dim() == 2 && TP.size(1) == nc &&
                        (a_base + (kv - 1) * a_step + 1) * tb <= TP.size(0),
                    "out must be float64 (rows, samples) and hold the rows of the map");
    } else {
        TORCH_CHECK(a_base == 0 && a_step == 1, "a row map needs out");
        TP = torch::empty({kv * tb, nc}, raw.options().dtype(torch::kFloat64));
    }
    if (kv * tb * nc == 0) return TP;
    const unsigned gx = unsigned(std::min<int64_t>((nc + kThreads - 1) / kThreads, 64));
    const dim3 grid(gx, unsigned(std::min<int64_t>(kv * tb, 65535)));
    const int32_t* off = shift ? offsets_opt->data_ptr<int32_t>() : nullptr;
    const int64_t* ss = shift ? seg_start_opt->data_ptr<int64_t>() : nullptr;
    const int64_t* sl = shift ? seg_len_opt->data_ptr<int64_t>() : nullptr;
    if (raw.scalar_type() == torch::kFloat32)
        target_rows_kernel<float><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<float>(), raw_stride, tb, int(kv), tau, step, mean.data_ptr<double>(), sd.data_ptr<double>(),
            cols.data_ptr<int64_t>(), segv.data_ptr<int32_t>(), nc, G, standardize, off, ss, sl, int(method), a_base,
            a_step, TP.data_ptr<double>());
    else
        target_rows_kernel<double><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            raw.data_ptr<double>(), raw_stride, tb, int(kv), tau, step, mean.data_ptr<double>(), sd.data_ptr<double>(),
            cols.data_ptr<int64_t>(), segv.data_ptr<int32_t>(), nc, G, standardize, off, ss, sl, int(method), a_base,
            a_step, TP.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return TP;
}

// ---- shifted blocks of one segment (see block_row): the series are raw (tb, T; float32 or float64, standardized as
// (x - mean) scale, mean and scale (tb, 1)) and cond (m, T) float64 (may be empty).
struct SeriesArgs {
    const void* raw;
    bool f32;
    int64_t T, tb, m;
    const double* mean;
    const double* scale;
    bool standardize;
    const double* cond;
};

SeriesArgs series_args(const torch::Tensor& raw, const torch::Tensor& mean, const torch::Tensor& scale, bool standardize,
                       const torch::Tensor& cond) {
    check_cuda(raw, "raw");
    check_cuda(mean, "mean");
    check_cuda(scale, "scale");
    TORCH_CHECK(raw.dim() == 2 && (raw.scalar_type() == torch::kFloat32 || raw.scalar_type() == torch::kFloat64),
                "raw must be (targets, T) float32 or float64");
    TORCH_CHECK(mean.numel() == raw.size(0) && scale.numel() == raw.size(0), "one segment: mean and scale (targets, 1)");
    const int64_t m = cond.numel() ? cond.size(0) : 0;
    if (m) {
        check_cuda(cond, "cond");
        TORCH_CHECK(cond.scalar_type() == torch::kFloat64 && cond.size(1) == raw.size(1), "cond must be (m, T) float64");
    }
    return SeriesArgs{raw.data_ptr(), raw.scalar_type() == torch::kFloat32, raw.size(1), raw.size(0), m,
                      mean.data_ptr<double>(), scale.data_ptr<double>(), standardize,
                      m ? cond.data_ptr<double>() : nullptr};
}

#define GS_SERIES(a, KERNEL, GRID, THREADS, ...)                                                                    \
    do {                                                                                                         \
        if ((a).f32)                                                                                             \
            KERNEL<float><<<GRID, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(                               \
                static_cast<const float*>((a).raw), (a).T, (a).tb, (a).mean, (a).scale, (a).standardize, (a).cond,  \
                __VA_ARGS__);                                                                                    \
        else                                                                                                     \
            KERNEL<double><<<GRID, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(                              \
                static_cast<const double*>((a).raw), (a).T, (a).tb, (a).mean, (a).scale, (a).standardize, (a).cond, \
                __VA_ARGS__);                                                                                    \
        GS_CHECK(cudaGetLastError());                                                                            \
    } while (0)

// Exponent of every series (the tb targets, then the m conditions).
torch::Tensor series_exponents(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                               torch::Tensor cond) {
    const SeriesArgs a = series_args(raw, mean, scale, standardize, cond);
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t n = a.tb + a.m;
    auto expo = torch::empty({n}, raw.options().dtype(torch::kInt32));
    if (n == 0) return expo;
    GS_SERIES(a, series_exponent_kernel, unsigned(std::min<int64_t>(n, 65535)), kThreads, n, expo.data_ptr<int32_t>());
    return expo;
}

// Columns p0 .. p0 + w - 1 of every series (tb + m, w) float64.
torch::Tensor series_columns(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                             torch::Tensor cond, int64_t p0, int64_t w) {
    const SeriesArgs a = series_args(raw, mean, scale, standardize, cond);
    const c10::cuda::CUDAGuard guard(raw.device());
    TORCH_CHECK(p0 >= 0 && w >= 0 && p0 + w <= a.T, "columns outside the series");
    const int64_t n = a.tb + a.m;
    auto out = torch::empty({n, w}, raw.options().dtype(torch::kFloat64));
    if (n * w == 0) return out;
    const dim3 grid(unsigned(std::min<int64_t>((w + kThreads - 1) / kThreads, 64)), unsigned(std::min<int64_t>(n, 65535)));
    GS_SERIES(a, series_columns_kernel, grid, kThreads, n, p0, w, out.data_ptr<double>());
    return out;
}

void check_block(const torch::Tensor& cols, const torch::Tensor& offsets, int64_t tb) {
    check_cuda(cols, "cols");
    check_cuda(offsets, "offsets");
    TORCH_CHECK(offsets.scalar_type() == torch::kInt32 && offsets.numel() == tb, "offsets: one for each target");
}

// Float64 rows ((kv + 2m) tb, nc) of a shifted block at the samples cols of a chunk.
torch::Tensor shifted_rows(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                           torch::Tensor cond, int64_t kv, int64_t tau, int64_t step, torch::Tensor cols,
                           torch::Tensor offsets, int64_t method) {
    const SeriesArgs a = series_args(raw, mean, scale, standardize, cond);
    check_block(cols, offsets, a.tb);
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t nc = cols.numel(), rows = (kv + 2 * a.m) * a.tb;
    auto TP = torch::empty({rows, nc}, raw.options().dtype(torch::kFloat64));
    if (rows * nc == 0) return TP;
    const dim3 grid(unsigned(std::min<int64_t>((nc + kThreads - 1) / kThreads, 64)),
                    unsigned(std::min<int64_t>(rows, 65535)));
    GS_SERIES(a, shifted_rows_kernel, grid, kThreads, int(kv), int(a.m), tau, step, cols.data_ptr<int64_t>(), nc,
              offsets.data_ptr<int32_t>(), a.T, int(method), TP.data_ptr<double>());
    return TP;
}

// Segment trees (n_targets x n_spec, or n_spec shared ones; 2P float64 each) of the sequences of the specs (n_spec x 5
// int32) for the targets j_first .. j_first + n_targets - 1 of the block (raw (tb, T) float32 or float64, mean, scale
// (tb, 1)), or of the conditions only (shared: n_targets 1).
torch::Tensor build_trees(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                          torch::Tensor cond, int64_t method, torch::Tensor spec, int64_t j_first, int64_t n_targets,
                          bool shared) {
    const SeriesArgs a = series_args(raw, mean, scale, standardize, cond);
    check_cuda(spec, "spec");
    TORCH_CHECK(spec.scalar_type() == torch::kInt32 && spec.dim() == 2 && spec.size(1) == 5, "spec (n, 5) int32");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t n_spec = spec.size(0), P = method == 0 ? 2 * a.T : a.T;
    const int64_t n_trees = (shared ? 1 : n_targets) * n_spec;
    auto trees = torch::empty({std::max<int64_t>(n_trees, 1), 2 * P}, raw.options().dtype(torch::kFloat64));
    if (n_trees == 0) return trees;
    TORCH_CHECK(n_trees <= 2147483647, "too many trees");
    if (a.f32)
        build_trees_kernel<float><<<unsigned(n_trees), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            static_cast<const float*>(a.raw), a.T, a.tb, a.mean, a.scale, a.standardize, a.cond, int(method),
            spec.data_ptr<int32_t>(), int(n_spec), j_first, shared, trees.data_ptr<double>());
    else
        build_trees_kernel<double><<<unsigned(n_trees), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            static_cast<const double*>(a.raw), a.T, a.tb, a.mean, a.scale, a.standardize, a.cond, int(method),
            spec.data_ptr<int32_t>(), int(n_spec), j_first, shared, trees.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return trees;
}

// acc (S, tb, n_mom) float64: the moments of the targets j_first .. j_first + nt - 1 for every surrogate.
void query_moments(torch::Tensor trees, torch::Tensor shared_trees, torch::Tensor table, int64_t n_spec,
                   int64_t j_first, int64_t nt, torch::Tensor offsets, int64_t lead, int64_t N, int64_t P,
                   torch::Tensor acc) {
    check_cuda(trees, "trees");
    check_cuda(table, "table");
    check_cuda(offsets, "offsets");
    check_cuda(acc, "acc");
    const c10::cuda::CUDAGuard guard(trees.device());
    TORCH_CHECK(table.scalar_type() == torch::kInt32 && table.dim() == 2 && table.size(1) == 3, "table (n_mom, 3)");
    TORCH_CHECK(acc.dim() == 3 && acc.size(2) == table.size(0) && offsets.numel() == acc.size(0) * acc.size(1) &&
                    j_first + nt <= acc.size(1), "acc (S, tb, n_mom), offsets (S, tb)");
    const int64_t S = acc.size(0), tb = acc.size(1), n_mom = table.size(0);
    if (S * nt * n_mom == 0) return;
    query_moments_kernel<<<blocks_for(S * nt * n_mom, 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        trees.data_ptr<double>(), shared_trees.numel() ? shared_trees.data_ptr<double>() : trees.data_ptr<double>(),
        table.data_ptr<int32_t>(), int(n_mom), int(n_spec), j_first, nt, tb, S, offsets.data_ptr<int32_t>(), lead, N,
        P, acc.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

// Residue planes [n_moduli][round16(rows)][round16(nc)] and exponents (rows) of a shifted block at the samples cols
// of a chunk, from the planes Zt (n_moduli, tb, T) and Zc (n_moduli, m, T) of the series and their exponents.
std::tuple<torch::Tensor, torch::Tensor> gather_residues(torch::Tensor Zt, torch::Tensor et, torch::Tensor Zc,
                                                         torch::Tensor ec, int64_t kv, int64_t tau, int64_t step,
                                                         torch::Tensor cols, torch::Tensor offsets, int64_t method) {
    check_cuda(Zt, "Zt");
    check_cuda(et, "et");
    TORCH_CHECK(Zt.scalar_type() == torch::kInt8 && Zt.dim() == 3, "Zt must be (n_moduli, targets, T) int8");
    const int64_t n_mod = Zt.size(0), tb = Zt.size(1), T = Zt.size(2);
    const int64_t m = Zc.numel() ? Zc.size(1) : 0;
    if (m) {
        check_cuda(Zc, "Zc");
        check_cuda(ec, "ec");
        TORCH_CHECK(Zc.scalar_type() == torch::kInt8 && Zc.size(0) == n_mod && Zc.size(2) == T && ec.numel() == m,
                    "Zc must be (n_moduli, m, T) int8 with m exponents");
    }
    check_block(cols, offsets, tb);
    const c10::cuda::CUDAGuard guard(Zt.device());
    auto r16 = [](int64_t v) { return (std::max<int64_t>(v, 1) + 15) / 16 * 16; };
    const int64_t nc = cols.numel(), rows = (kv + 2 * m) * tb, rows_pad = r16(rows), ncp = r16(nc);
    auto planes = torch::empty({n_mod, rows_pad, ncp}, Zt.options());   // every entry written by the kernel
    auto expo = torch::empty({std::max<int64_t>(rows, 1)}, Zt.options().dtype(torch::kInt32));
    if (rows * nc == 0) {
        planes.zero_();
    } else {
        const dim3 grid(unsigned(std::min<int64_t>((ncp + kThreads - 1) / kThreads, 64)),
                        unsigned(std::min<int64_t>(rows_pad, 65535)));
        gather_residues_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            Zt.data_ptr<int8_t>(), et.data_ptr<int32_t>(), m ? Zc.data_ptr<int8_t>() : nullptr,
            m ? ec.data_ptr<int32_t>() : nullptr, T, tb, int(kv), int(m), tau, step, cols.data_ptr<int64_t>(), nc,
            offsets.data_ptr<int32_t>(), T, int(method), int(n_mod), planes.data_ptr<int8_t>(), rows_pad, ncp,
            expo.data_ptr<int32_t>());
        GS_CHECK(cudaGetLastError());
    }
    return {planes, expo.narrow(0, 0, rows)};
}

torch::Tensor condition_rows(torch::Tensor cond, int64_t tau, torch::Tensor cols) {
    check_cuda(cond, "conditions");
    const c10::cuda::CUDAGuard guard(cond.device());
    const int64_t m = cond.size(0), T = cond.size(1), nc = cols.numel();
    auto C = torch::empty({2 * m, nc}, cond.options());
    if (m * nc == 0) return C;
    const unsigned gx = unsigned(std::min<int64_t>((nc + kThreads - 1) / kThreads, 64));
    condition_rows_kernel<<<dim3(gx, unsigned(2 * m)), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        cond.data_ptr<double>(), T, m, tau, cols.data_ptr<int64_t>(), nc, C.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return C;
}

// acc (rows, 2 + mc) += moments of the rows of A with the condition rows C (mc x nc; empty without conditions).
void row_moments(torch::Tensor A, torch::Tensor C, torch::Tensor acc) {
    check_cuda(A, "A");
    check_cuda(acc, "acc");
    const c10::cuda::CUDAGuard guard(A.device());
    const int64_t rows = A.size(0), nc = A.size(1);
    const int mc = C.numel() ? int(C.size(0)) : 0;
    TORCH_CHECK(acc.numel() == rows * (2 + mc), "acc must hold (rows, 2 + mc) values");
    if (rows == 0) return;
    row_moments_kernel<<<blocks_for(rows * 32), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<double>(), rows, nc, mc ? C.data_ptr<double>() : nullptr, mc, acc.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

void lag_gram(torch::Tensor S, int64_t l, torch::Tensor gram) {
    check_cuda(S, "S");
    const c10::cuda::CUDAGuard guard(S.device());
    const int64_t blocks = S.size(0) / l, nc = S.size(1);
    TORCH_CHECK(gram.numel() == blocks * l * (l + 1) / 2, "gram size");
    if (blocks == 0) return;
    lag_gram_kernel<<<blocks_for(blocks * 32), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        S.data_ptr<double>(), blocks, int(l), nc, gram.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

void target_moments(torch::Tensor TP, int64_t kv, torch::Tensor C, torch::Tensor acc) {
    check_cuda(TP, "TP");
    const c10::cuda::CUDAGuard guard(TP.device());
    const int64_t tb = TP.size(0) / kv, nc = TP.size(1);
    const int mc = C.numel() ? int(C.size(0)) : 0;
    TORCH_CHECK(acc.numel() == tb * (kv + kv * (kv + 1) / 2 + kv * mc), "acc size");
    if (tb == 0) return;
    const int64_t nvt = kv + kv * (kv + 1) / 2 + kv * mc;
    TORCH_CHECK(tb * nvt <= 2147483647, "too many target moments");
    target_moments_kernel<<<unsigned(tb * nvt), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        TP.data_ptr<double>(), tb, int(kv), nc, mc ? C.data_ptr<double>() : nullptr, mc, acc.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

void condition_moments(torch::Tensor C, torch::Tensor acc) {
    check_cuda(C, "C");
    const c10::cuda::CUDAGuard guard(C.device());
    const int mc = int(C.size(0));
    const int64_t nc = C.size(1), nv = mc + int64_t(mc) * (mc + 1) / 2;
    TORCH_CHECK(acc.numel() == nv, "acc size");
    if (nv == 0) return;
    condition_moments_kernel<<<blocks_for(nv * 32), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        C.data_ptr<double>(), mc, nc, acc.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> target_factor(torch::Tensor tacc,
                                                                                     torch::Tensor cacc, int64_t tb,
                                                                                     int64_t k, int64_t mc, double N) {
    check_cuda(tacc, "tacc");
    const c10::cuda::CUDAGuard guard(tacc.device());
    const int64_t q = k + mc;
    TORCH_CHECK(q >= 1 && q <= kMaxQ, "conditioning set of 1 to ", kMaxQ, " values");
    auto dopt = tacc.options();
    auto L = torch::zeros({tb, q * q}, dopt), w = torch::zeros({tb, q}, dopt), r = torch::empty({tb}, dopt);
    auto keep = torch::zeros({tb, q}, dopt.dtype(torch::kInt32));
    auto c = cacc.numel() ? cacc : torch::zeros({1}, dopt);
    if (tb == 0) return {L, keep, w, r};
    target_factor_kernel<<<blocks_for(tb, 64), 64, 0, at::cuda::getCurrentCUDAStream()>>>(
        tacc.data_ptr<double>(), c.data_ptr<double>(), tb, int(k), int(mc), N, L.data_ptr<double>(),
        keep.data_ptr<int32_t>(), w.data_ptr<double>(), r.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return {L, keep, w, r};
}

void pair_te(torch::Tensor G, int64_t n_combos, int64_t l, int64_t tb, int64_t k, int64_t mc, double N,
             torch::Tensor sacc, torch::Tensor gram, torch::Tensor tacc, torch::Tensor cacc, torch::Tensor L,
             torch::Tensor keep, torch::Tensor wF, torch::Tensor rF, torch::Tensor combo_var, int64_t first_target,
             int64_t S, torch::Tensor store, int64_t S_total, int64_t s_base) {
    check_cuda(G, "G");
    check_cuda(store, "store");
    const c10::cuda::CUDAGuard guard(G.device());
    TORCH_CHECK(G.numel() == n_combos * l * (k + 1) * tb, "G must be (rows, (k + 1) tb)");
    auto c = cacc.numel() ? cacc : torch::zeros({1}, G.options());
    auto gr = gram.numel() ? gram : torch::zeros({1}, G.options());
    if (n_combos * tb == 0) return;
    // (its kernel belongs to a stack group, gaussian_te_common.h: counted by the plans of the surrogate test)
    const tenex_stack::StageKernels stage(tenex_stack::groups::kGaussianSurrogatePairs);
    tenex_stack::note_launch(tenex_stack::groups::kGaussianSurrogatePairs);
    pair_te_kernel<<<blocks_for(n_combos * tb, 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        G.data_ptr<double>(), n_combos, int(l), tb, int(k), int(mc), N, sacc.data_ptr<double>(), gr.data_ptr<double>(),
        tacc.data_ptr<double>(), c.data_ptr<double>(), L.data_ptr<double>(), keep.data_ptr<int32_t>(),
        wF.data_ptr<double>(), rF.data_ptr<double>(), combo_var.data_ptr<int64_t>(), first_target, S,
        S_total > 0 ? S_total : S, s_base, store.data_ptr<float>());
    GS_CHECK(cudaGetLastError());
}

// CSR (optr, oidx, oval) of the rows of the combos (variables var, offsets off (one segment) or none) from the CSR
// by variable (gptr, gidx, gval) of the series. capacity: at least the nonzeros of the rows (known on the host, so no
// wait for the device), or -1 to read the count from the device.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> shifted_csr(torch::Tensor gptr, torch::Tensor gidx,
                                                                    torch::Tensor gval, torch::Tensor var,
                                                                    c10::optional<torch::Tensor> off_opt, int64_t L,
                                                                    int64_t method, int64_t capacity,
                                                                    c10::optional<torch::Tensor> base_opt) {
    check_cuda(gptr, "gptr");
    check_cuda(var, "var");
    const c10::cuda::CUDAGuard guard(gptr.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const int64_t n = var.numel();
    const int32_t* off = nullptr;
    if (off_opt.has_value()) {
        check_cuda(*off_opt, "offsets");
        TORCH_CHECK(off_opt->numel() == n && off_opt->scalar_type() == torch::kInt32, "one int32 offset per combo");
        off = off_opt->data_ptr<int32_t>();
    }
    auto count = torch::zeros({n + 1}, gptr.options());
    if (n) {
        shifted_count_kernel<<<blocks_for(n), kThreads, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),
                                                                  var.data_ptr<int64_t>(), off, n, L, int(method),
                                                                  count.data_ptr<int64_t>() + 1);
        GS_CHECK(cudaGetLastError());
    }
    auto optr = torch::cumsum(count, 0);
    const int64_t nnz = capacity >= 0 ? capacity : (n ? optr[n].item<int64_t>() : 0);
    auto oidx = torch::empty({std::max<int64_t>(nnz, 1)}, gidx.options());
    auto oval = torch::empty({std::max<int64_t>(nnz, 1)}, gval.options());
    if (nnz) {
        const int64_t* base = nullptr;
        if (base_opt.has_value()) {
            check_cuda(*base_opt, "base");
            TORCH_CHECK(base_opt->numel() == n && base_opt->scalar_type() == torch::kInt64, "one int64 base per combo");
            base = base_opt->data_ptr<int64_t>();
        }
        shifted_fill_kernel<<<blocks_for(n * 32), kThreads, 0, st>>>(
            gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(), gval.data_ptr<double>(), var.data_ptr<int64_t>(), off,
            base, n, L, int(method), optr.data_ptr<int64_t>(), oidx.data_ptr<int32_t>(), oval.data_ptr<double>());
        GS_CHECK(cudaGetLastError());
    }
    return {optr, oidx, oval};
}

// CSR by window position (tptr (L + 1), tidx (targets 0 .. tb - 1), tval) of the targets first .. first + tb - 1,
// each read at its offset (off: tb int32) or as it is. capacity as in shifted_csr.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> target_csr(torch::Tensor gptr, torch::Tensor gidx,
                                                                   torch::Tensor gval, int64_t first, int64_t tb,
                                                                   c10::optional<torch::Tensor> off_opt, int64_t L,
                                                                   int64_t method, int64_t capacity) {
    check_cuda(gptr, "gptr");
    const c10::cuda::CUDAGuard guard(gptr.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const int32_t* off = nullptr;
    if (off_opt.has_value()) {
        check_cuda(*off_opt, "offsets");
        TORCH_CHECK(off_opt->numel() == tb && off_opt->scalar_type() == torch::kInt32, "one int32 offset per target");
        off = off_opt->data_ptr<int32_t>();
    }
    auto count = torch::zeros({L + 1}, gptr.options().dtype(torch::kInt32));
    if (tb) {
        target_csr_count_kernel<<<blocks_for(tb * 32), kThreads, 0, st>>>(gptr.data_ptr<int64_t>(),
                                                                          gidx.data_ptr<int32_t>(), first, tb, off, L,
                                                                          int(method), count.data_ptr<int32_t>() + 1);
        GS_CHECK(cudaGetLastError());
    }
    auto tptr = torch::cumsum(count, 0, torch::kInt64);
    const int64_t nnz = capacity >= 0 ? capacity : tptr[L].item<int64_t>();
    auto tidx = torch::empty({std::max<int64_t>(nnz, 1)}, gidx.options());
    auto tval = torch::empty({std::max<int64_t>(nnz, 1)}, gval.options());
    if (nnz) {
        auto cursor = tptr.narrow(0, 0, L).clone();
        target_csr_fill_kernel<<<blocks_for(tb * 32), kThreads, 0, st>>>(
            gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(), gval.data_ptr<double>(), first, tb, off, L,
            int(method), cursor.data_ptr<int64_t>(), tidx.data_ptr<int32_t>(), tval.data_ptr<double>());
        GS_CHECK(cudaGetLastError());
    }
    return {tptr, tidx, tval};
}

// (sacc (rows, 2 + mc), gram (combos, l (l + 1) / 2) or empty) of the sparse rows of the combos.
std::tuple<torch::Tensor, torch::Tensor> sparse_moments(torch::Tensor optr, torch::Tensor oidx, torch::Tensor oval,
                                                        torch::Tensor lags, torch::Tensor valid, torch::Tensor cb,
                                                        int64_t period) {
    check_cuda(optr, "optr");
    check_cuda(valid, "valid");
    const c10::cuda::CUDAGuard guard(optr.device());
    const int64_t n = optr.numel() - 1, l = lags.numel(), T = valid.numel();
    if (period <= 0) period = T;
    const int mc = cb.numel() ? int(cb.size(0)) : 0;
    TORCH_CHECK(mc <= 2 * kMaxQ && (mc == 0 || cb.size(1) == period) && T % period == 0,
                "cb must be (mc, period) and valid copies of the period");
    auto f64 = optr.options().dtype(torch::kFloat64);
    auto sacc = torch::empty({n * l * (2 + mc)}, f64);
    auto gram = torch::empty({l > 1 ? n * l * (l + 1) / 2 : 0}, f64);
    const int64_t work = n * l + (l > 1 ? n * l * (l + 1) / 2 : 0);
    if (work) {
        const tenex_stack::StageKernels stage(tenex_stack::groups::kGaussianSurrogateSparse);   // (its stack group)
        tenex_stack::note_launch(tenex_stack::groups::kGaussianSurrogateSparse);
        surrogate_sparse_moments_kernel<<<blocks_for(work, 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            optr.data_ptr<int64_t>(), oidx.data_ptr<int32_t>(), oval.data_ptr<double>(), n, lags.data_ptr<int64_t>(),
            int(l), valid.data_ptr<uint8_t>(), T, period, mc ? cb.data_ptr<double>() : nullptr, mc,
            sacc.data_ptr<double>(),
            l > 1 ? gram.data_ptr<double>() : nullptr);
        GS_CHECK(cudaGetLastError());
    }
    return {sacc, gram};
}

void sparse_rows_to_targets(torch::Tensor G, int64_t kw, int64_t kv, int64_t tb, torch::Tensor sacc, int64_t nvs,
                            torch::Tensor mean, torch::Tensor scale) {
    check_cuda(G, "G");
    const c10::cuda::CUDAGuard guard(G.device());
    const int64_t rows = tb && kw ? G.numel() / (kw * tb) : 0;
    TORCH_CHECK(mean.numel() == tb && scale.numel() == tb && sacc.numel() == rows * nvs && kv <= kw, "sizes");
    if (rows == 0) return;
    sparse_rows_to_targets_kernel<<<blocks_for(G.numel()), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        G.data_ptr<double>(), rows, int(kw), int(kv), tb, sacc.data_ptr<double>(), int(nvs), mean.data_ptr<double>(),
        scale.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

void sparse_condition_products(torch::Tensor optr, torch::Tensor oidx, torch::Tensor oval, torch::Tensor row_of,
                               torch::Tensor lag, torch::Tensor valid, torch::Tensor cond, int64_t kv, int64_t tau,
                               torch::Tensor offsets, int64_t method, torch::Tensor G) {
    check_cuda(optr, "optr");
    check_cuda(G, "G");
    check_cuda(cond, "cond");
    const c10::cuda::CUDAGuard guard(optr.device());
    const int64_t rows = row_of.numel(), m = cond.size(0), L = cond.size(1);
    TORCH_CHECK(valid.numel() % L == 0 && offsets.numel() % (valid.numel() / L) == 0, "valid: copies of the segment");
    const int64_t tb = offsets.numel() / (valid.numel() / L);
    TORCH_CHECK(G.numel() == rows * (kv + 2 * m) * tb && lag.numel() == rows,
                "G must be (rows, kv + 2m, targets), offsets (copies, targets), one lag per row");
    if (rows * m * tb == 0) return;
    sparse_condition_products_kernel<<<unsigned(rows), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        optr.data_ptr<int64_t>(), oidx.data_ptr<int32_t>(), oval.data_ptr<double>(), row_of.data_ptr<int64_t>(),
        lag.data_ptr<int32_t>(), valid.data_ptr<uint8_t>(), valid.numel(), cond.data_ptr<double>(), int(m), int(kv),
        tau, offsets.data_ptr<int32_t>(), L, int(method), tb, G.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

std::vector<torch::Tensor> pair_statistics(torch::Tensor store, torch::Tensor observed, torch::Tensor tested,
                                           int64_t S, int64_t min_distinct, int64_t dof, bool distinct) {
    check_cuda(store, "store");
    check_cuda(observed, "observed");
    check_cuda(tested, "tested");
    TORCH_CHECK(S >= 3 && S <= 1024, "3 to 1024 surrogates");
    const c10::cuda::CUDAGuard guard(store.device());
    const int64_t P = observed.numel();
    TORCH_CHECK(store.numel() == P * S, "store must hold S values for each pair");
    auto f32 = store.options(), f64 = store.options().dtype(torch::kFloat64);
    auto mean = torch::empty({P}, f32), sd = torch::empty({P}, f32), eff = torch::empty({P}, f32);
    auto z = torch::empty({P}, f64), mean64 = torch::empty({P}, f64), ss = torch::empty({P}, f64);
    auto valid = torch::empty({P}, store.options().dtype(torch::kUInt8));
    auto ge = torch::empty({P}, store.options().dtype(torch::kInt32));
    auto scaled = torch::empty({P}, f64);
    if (P == 0) return {mean, sd, eff, z, mean64, ss, valid, ge, scaled};
    if (!distinct) {
        pair_moments_kernel<<<blocks_for(P, 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            store.data_ptr<float>(), observed.data_ptr<float>(), tested.data_ptr<uint8_t>(), P, int(S), int(dof),
            mean.data_ptr<float>(), sd.data_ptr<float>(), eff.data_ptr<float>(), z.data_ptr<double>(),
            mean64.data_ptr<double>(), ss.data_ptr<double>(), valid.data_ptr<uint8_t>(), ge.data_ptr<int32_t>(),
            scaled.data_ptr<double>());
        GS_CHECK(cudaGetLastError());
        return {mean, sd, eff, z, mean64, ss, valid, ge, scaled};
    }
    int padded = 32;
    while (padded < S) padded <<= 1;
    const size_t shared = size_t(padded) * (sizeof(float) + sizeof(int32_t));
    TORCH_CHECK(P <= int64_t(INT32_MAX), "too many pairs in one call");
    pair_statistics_kernel<<<unsigned(P), padded, shared, at::cuda::getCurrentCUDAStream()>>>(
        store.data_ptr<float>(), observed.data_ptr<float>(), tested.data_ptr<uint8_t>(), P, int(S), padded,
        int(min_distinct), int(dof), mean.data_ptr<float>(), sd.data_ptr<float>(), eff.data_ptr<float>(),
        z.data_ptr<double>(), mean64.data_ptr<double>(), ss.data_ptr<double>(), valid.data_ptr<uint8_t>(),
        ge.data_ptr<int32_t>(), scaled.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return {mean, sd, eff, z, mean64, ss, valid, ge, scaled};
}

void pooled_hits(torch::Tensor store, torch::Tensor mean64, torch::Tensor ss, torch::Tensor valid,
                 torch::Tensor strata, int64_t S, torch::Tensor sorted_z, torch::Tensor first, torch::Tensor hits,
                 torch::Tensor tail) {
    check_cuda(store, "store");
    check_cuda(hits, "hits");
    check_cuda(tail, "tail");
    const c10::cuda::CUDAGuard guard(store.device());
    const int64_t P = mean64.numel();
    if (P * S == 0) return;
    pooled_hits_kernel<<<blocks_for(P * S), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        store.data_ptr<float>(), mean64.data_ptr<double>(), ss.data_ptr<double>(), valid.data_ptr<uint8_t>(),
        strata.data_ptr<int32_t>(), P, int(S), sorted_z.data_ptr<double>(), first.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(hits.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(tail.data_ptr<int64_t>()));
    GS_CHECK(cudaGetLastError());
}


// ---- shifted blocks of several segments: the series raw (tb, T), mean and scale (tb, G), cond (m, T) float64
SeriesArgs segment_args(const torch::Tensor& raw, const torch::Tensor& mean, const torch::Tensor& scale,
                        bool standardize, const torch::Tensor& cond, int64_t& G) {
    check_cuda(raw, "raw");
    check_cuda(mean, "mean");
    check_cuda(scale, "scale");
    TORCH_CHECK(raw.dim() == 2 && (raw.scalar_type() == torch::kFloat32 || raw.scalar_type() == torch::kFloat64),
                "raw must be (targets, T) float32 or float64");
    G = raw.size(0) ? mean.numel() / raw.size(0) : 1;
    TORCH_CHECK(mean.numel() == raw.size(0) * G && scale.numel() == raw.size(0) * G, "mean and scale (targets, G)");
    const int64_t m = cond.numel() ? cond.size(0) : 0;
    if (m) {
        check_cuda(cond, "cond");
        TORCH_CHECK(cond.scalar_type() == torch::kFloat64 && cond.size(1) == raw.size(1), "cond must be (m, T) float64");
    }
    return SeriesArgs{raw.data_ptr(), raw.scalar_type() == torch::kFloat32, raw.size(1), raw.size(0), m,
                      mean.data_ptr<double>(), scale.data_ptr<double>(), standardize,
                      m ? cond.data_ptr<double>() : nullptr};
}

#define GS_SEGMENT(a, G, KERNEL, GRID, THREADS, ...)                                                               \
    do {                                                                                                         \
        if ((a).f32)                                                                                             \
            KERNEL<float><<<GRID, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(                               \
                static_cast<const float*>((a).raw), (a).T, (a).tb, (a).mean, (a).scale, G, (a).standardize,       \
                (a).cond, __VA_ARGS__);                                                                          \
        else                                                                                                     \
            KERNEL<double><<<GRID, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(                              \
                static_cast<const double*>((a).raw), (a).T, (a).tb, (a).mean, (a).scale, G, (a).standardize,      \
                (a).cond, __VA_ARGS__);                                                                          \
        GS_CHECK(cudaGetLastError());                                                                            \
    } while (0)

torch::Tensor segment_exponents(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                                torch::Tensor cond, torch::Tensor seg_of) {
    int64_t G = 1;
    const SeriesArgs a = segment_args(raw, mean, scale, standardize, cond, G);
    check_cuda(seg_of, "seg_of");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t n = a.tb + a.m;
    auto expo = torch::empty({n}, raw.options().dtype(torch::kInt32));
    if (n == 0) return expo;
    GS_SEGMENT(a, G, segment_exponent_kernel, unsigned(std::min<int64_t>(n, 65535)), kThreads,
               seg_of.data_ptr<int32_t>(), n, expo.data_ptr<int32_t>());
    return expo;
}

torch::Tensor segment_columns(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                              torch::Tensor cond, torch::Tensor seg_of, int64_t p0, int64_t w) {
    int64_t G = 1;
    const SeriesArgs a = segment_args(raw, mean, scale, standardize, cond, G);
    check_cuda(seg_of, "seg_of");
    const c10::cuda::CUDAGuard guard(raw.device());
    TORCH_CHECK(p0 >= 0 && w >= 0 && p0 + w <= a.T, "columns outside the series");
    const int64_t n = a.tb + a.m;
    auto out = torch::empty({n, w}, raw.options().dtype(torch::kFloat64));
    if (n * w == 0) return out;
    const dim3 grid(unsigned(std::min<int64_t>((w + kThreads - 1) / kThreads, 64)), unsigned(std::min<int64_t>(n, 65535)));
    GS_SEGMENT(a, G, segment_columns_kernel, grid, kThreads, seg_of.data_ptr<int32_t>(), n, p0, w,
               out.data_ptr<double>());
    return out;
}

void check_segment_block(const torch::Tensor& cols, const torch::Tensor& segv, const torch::Tensor& offsets,
                         const torch::Tensor& seg_start, const torch::Tensor& seg_len, int64_t tb) {
    check_cuda(cols, "cols");
    check_cuda(segv, "segv");
    check_cuda(offsets, "offsets");
    check_cuda(seg_start, "seg_start");
    check_cuda(seg_len, "seg_len");
    TORCH_CHECK(offsets.scalar_type() == torch::kInt32 && offsets.numel() == tb * seg_start.numel() &&
                    segv.numel() == cols.numel(), "offsets (targets, segments), a segment for every sample");
}

torch::Tensor segment_shifted_rows(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                                   torch::Tensor cond, int64_t kv, int64_t tau, int64_t step, torch::Tensor cols,
                                   torch::Tensor segv, torch::Tensor offsets, torch::Tensor seg_start,
                                   torch::Tensor seg_len, int64_t method) {
    int64_t G = 1;
    const SeriesArgs a = segment_args(raw, mean, scale, standardize, cond, G);
    TORCH_CHECK(G == seg_start.numel(), "mean and scale (targets, segments)");
    check_segment_block(cols, segv, offsets, seg_start, seg_len, a.tb);
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t nc = cols.numel(), rows = (kv + 2 * a.m) * a.tb;
    auto TP = torch::empty({rows, nc}, raw.options().dtype(torch::kFloat64));
    if (rows * nc == 0) return TP;
    const dim3 grid(unsigned(std::min<int64_t>((nc + kThreads - 1) / kThreads, 64)),
                    unsigned(std::min<int64_t>(rows, 65535)));
    GS_SEGMENT(a, G, segment_rows_kernel, grid, kThreads, int(kv), int(a.m), tau, step, cols.data_ptr<int64_t>(),
               segv.data_ptr<int32_t>(), nc, offsets.data_ptr<int32_t>(), seg_start.data_ptr<int64_t>(),
               seg_len.data_ptr<int64_t>(), int(method), TP.data_ptr<double>());
    return TP;
}

std::tuple<torch::Tensor, torch::Tensor> segment_gather_residues(torch::Tensor Zt, torch::Tensor et, torch::Tensor Zc,
                                                                 torch::Tensor ec, int64_t kv, int64_t tau,
                                                                 int64_t step, torch::Tensor cols, torch::Tensor segv,
                                                                 torch::Tensor offsets, torch::Tensor seg_start,
                                                                 torch::Tensor seg_len, int64_t method) {
    check_cuda(Zt, "Zt");
    check_cuda(et, "et");
    TORCH_CHECK(Zt.scalar_type() == torch::kInt8 && Zt.dim() == 3, "Zt must be (n_moduli, targets, T) int8");
    const int64_t n_mod = Zt.size(0), tb = Zt.size(1), T = Zt.size(2), G = seg_start.numel();
    const int64_t m = Zc.numel() ? Zc.size(1) : 0;
    if (m) {
        check_cuda(Zc, "Zc");
        check_cuda(ec, "ec");
        TORCH_CHECK(Zc.scalar_type() == torch::kInt8 && Zc.size(0) == n_mod && Zc.size(2) == T && ec.numel() == m,
                    "Zc must be (n_moduli, m, T) int8 with m exponents");
    }
    check_segment_block(cols, segv, offsets, seg_start, seg_len, tb);
    const c10::cuda::CUDAGuard guard(Zt.device());
    auto r16 = [](int64_t v) { return (std::max<int64_t>(v, 1) + 15) / 16 * 16; };
    const int64_t nc = cols.numel(), rows = (kv + 2 * m) * tb, rows_pad = r16(rows), ncp = r16(nc);
    auto planes = torch::empty({n_mod, rows_pad, ncp}, Zt.options());   // every entry written by the kernel
    auto expo = torch::empty({std::max<int64_t>(rows, 1)}, Zt.options().dtype(torch::kInt32));
    if (rows * nc == 0) {
        planes.zero_();
    } else {
        const dim3 grid(unsigned(std::min<int64_t>((ncp + kThreads - 1) / kThreads, 64)),
                        unsigned(std::min<int64_t>(rows_pad, 65535)));
        segment_gather_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            Zt.data_ptr<int8_t>(), et.data_ptr<int32_t>(), m ? Zc.data_ptr<int8_t>() : nullptr,
            m ? ec.data_ptr<int32_t>() : nullptr, T, tb, int(kv), int(m), tau, step, cols.data_ptr<int64_t>(),
            segv.data_ptr<int32_t>(), nc, offsets.data_ptr<int32_t>(), seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), G, int(method), int(n_mod), planes.data_ptr<int8_t>(), rows_pad, ncp,
            expo.data_ptr<int32_t>());
        GS_CHECK(cudaGetLastError());
    }
    return {planes, expo.narrow(0, 0, rows)};
}

// Trees (n_targets x n_spec, or n_spec shared) of 2 Ptot float64 each: the trees of the segments one after another.
torch::Tensor segment_build_trees(torch::Tensor raw, torch::Tensor mean, torch::Tensor scale, bool standardize,
                                  torch::Tensor cond, int64_t method, torch::Tensor spec, int64_t j_first,
                                  int64_t n_targets, bool shared, torch::Tensor seg_start, torch::Tensor seg_len,
                                  torch::Tensor poff, int64_t Ptot) {
    int64_t G = 1;
    const SeriesArgs a = segment_args(raw, mean, scale, standardize, cond, G);
    TORCH_CHECK(G == seg_start.numel() && poff.numel() == G, "mean and scale (targets, segments), poff (segments)");
    check_cuda(spec, "spec");
    TORCH_CHECK(spec.scalar_type() == torch::kInt32 && spec.dim() == 2 && spec.size(1) == 5, "spec (n, 5) int32");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t n_spec = spec.size(0), n_trees = (shared ? 1 : n_targets) * n_spec;
    auto trees = torch::empty({std::max<int64_t>(n_trees, 1), 2 * Ptot}, raw.options().dtype(torch::kFloat64));
    if (n_trees == 0) return trees;
    TORCH_CHECK(n_trees * G <= 2147483647, "too many trees");
    if (a.f32)
        segment_trees_kernel<float><<<unsigned(n_trees * G), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            static_cast<const float*>(a.raw), a.T, a.tb, a.mean, a.scale, G, a.standardize, a.cond, int(method),
            spec.data_ptr<int32_t>(), int(n_spec), j_first, seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), poff.data_ptr<int64_t>(), Ptot, trees.data_ptr<double>());
    else
        segment_trees_kernel<double><<<unsigned(n_trees * G), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
            static_cast<const double*>(a.raw), a.T, a.tb, a.mean, a.scale, G, a.standardize, a.cond, int(method),
            spec.data_ptr<int32_t>(), int(n_spec), j_first, seg_start.data_ptr<int64_t>(),
            seg_len.data_ptr<int64_t>(), poff.data_ptr<int64_t>(), Ptot, trees.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
    return trees;
}

void segment_query_moments(torch::Tensor trees, torch::Tensor shared_trees, torch::Tensor table, int64_t n_spec,
                           int64_t j_first, int64_t nt, torch::Tensor offsets, int64_t lead, int64_t tau,
                           torch::Tensor seg_len, torch::Tensor poff, int64_t Ptot, int64_t method, torch::Tensor acc) {
    check_cuda(trees, "trees");
    check_cuda(table, "table");
    check_cuda(offsets, "offsets");
    check_cuda(acc, "acc");
    const c10::cuda::CUDAGuard guard(trees.device());
    const int64_t G = seg_len.numel();
    TORCH_CHECK(table.scalar_type() == torch::kInt32 && table.dim() == 2 && table.size(1) == 3, "table (n_mom, 3)");
    TORCH_CHECK(acc.dim() == 3 && acc.size(2) == table.size(0) && offsets.numel() == acc.size(0) * acc.size(1) * G &&
                    j_first + nt <= acc.size(1), "acc (S, tb, n_mom), offsets (S, tb, G)");
    const int64_t S = acc.size(0), tb = acc.size(1), n_mom = table.size(0);
    if (S * nt * n_mom == 0) return;
    segment_moments_kernel<<<blocks_for(S * nt * n_mom, 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        trees.data_ptr<double>(), shared_trees.numel() ? shared_trees.data_ptr<double>() : trees.data_ptr<double>(),
        table.data_ptr<int32_t>(), int(n_mom), int(n_spec), j_first, nt, tb, S, offsets.data_ptr<int32_t>(), lead, tau,
        seg_len.data_ptr<int64_t>(), poff.data_ptr<int64_t>(), G, Ptot, int(method), acc.data_ptr<double>());
    GS_CHECK(cudaGetLastError());
}

// ---- rebuilt shifted blocks: rows (kv tb, nc) float64 with the window statistics mean, sd (tb, G), their moments
// added to acc (tb, kv + kv (kv + 1) / 2), the exponent of every row; then the residue planes of those rows.
std::tuple<torch::Tensor, torch::Tensor> rebuild_rows(torch::Tensor raw, int64_t kv, int64_t tau, int64_t step,
                                                      torch::Tensor mean, torch::Tensor sd, torch::Tensor cols,
                                                      torch::Tensor segv, bool standardize, torch::Tensor offsets,
                                                      torch::Tensor seg_start, torch::Tensor seg_len, int64_t method,
                                                      torch::Tensor acc) {
    check_cuda(raw, "raw");
    check_cuda(mean, "mean");
    check_cuda(sd, "sd");
    check_cuda(acc, "acc");
    TORCH_CHECK(raw.dim() == 2 && (raw.scalar_type() == torch::kFloat32 || raw.scalar_type() == torch::kFloat64),
                "raw must be (targets, T) float32 or float64");
    TORCH_CHECK(kv >= 1 && kv <= kMaxRebuildKv, "1 to ", kMaxRebuildKv, " rows of each target");
    const c10::cuda::CUDAGuard guard(raw.device());
    const int64_t tb = raw.size(0), T = raw.size(1), nc = cols.numel(), G = seg_start.numel();
    check_segment_block(cols, segv, offsets, seg_start, seg_len, tb);
    TORCH_CHECK(mean.numel() == tb * G && sd.numel() == tb * G, "mean and sd (targets, segments)");
    TORCH_CHECK(acc.scalar_type() == torch::kFloat64 && acc.numel() == tb * (kv + kv * (kv + 1) / 2),
                "acc (targets, moments) float64");
    auto TP = torch::empty({kv * tb, nc}, raw.options().dtype(torch::kFloat64));
    auto expo = torch::empty({kv * tb}, raw.options().dtype(torch::kInt32));
    if (tb == 0 || nc == 0) {
        expo.zero_();
        return {TP, expo};
    }
    TORCH_CHECK(tb <= 2147483647, "too many targets");
    auto st = at::cuda::getCurrentCUDAStream();
    if (raw.scalar_type() == torch::kFloat32)
        rebuild_rows_kernel<float><<<unsigned(tb), kThreads, 0, st>>>(
            raw.data_ptr<float>(), T, tb, int(kv), tau, step, mean.data_ptr<double>(), sd.data_ptr<double>(),
            cols.data_ptr<int64_t>(), segv.data_ptr<int32_t>(), nc, G, standardize, offsets.data_ptr<int32_t>(),
            seg_start.data_ptr<int64_t>(), seg_len.data_ptr<int64_t>(), int(method), TP.data_ptr<double>(),
            acc.data_ptr<double>(), expo.data_ptr<int32_t>());
    else
        rebuild_rows_kernel<double><<<unsigned(tb), kThreads, 0, st>>>(
            raw.data_ptr<double>(), T, tb, int(kv), tau, step, mean.data_ptr<double>(), sd.data_ptr<double>(),
            cols.data_ptr<int64_t>(), segv.data_ptr<int32_t>(), nc, G, standardize, offsets.data_ptr<int32_t>(),
            seg_start.data_ptr<int64_t>(), seg_len.data_ptr<int64_t>(), int(method), TP.data_ptr<double>(),
            acc.data_ptr<double>(), expo.data_ptr<int32_t>());
    GS_CHECK(cudaGetLastError());
    return {TP, expo};
}

void residue_tables(int device) {
    static std::mutex mu;
    static std::vector<char> done;
    std::lock_guard<std::mutex> lock(mu);
    if (int(done.size()) <= device) done.resize(size_t(device) + 1, 0);
    if (done[size_t(device)]) return;
    const int moduli[kResidueModuli] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                                        223, 211, 199, 197, 193, 191, 181, 179, 173, 167};
    unsigned magic[kResidueModuli], two32[kResidueModuli];
    for (int i = 0; i < kResidueModuli; ++i) {
        magic[i] = unsigned(((uint64_t(1) << 32) + uint64_t(moduli[i]) - 1) / uint64_t(moduli[i]));
        two32[i] = unsigned((uint64_t(1) << 32) % uint64_t(moduli[i]));
    }
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device)));
    GS_CHECK(cudaMemcpyToSymbol(c_res_m, moduli, sizeof(moduli)));
    GS_CHECK(cudaMemcpyToSymbol(c_res_magic, magic, sizeof(magic)));
    GS_CHECK(cudaMemcpyToSymbol(c_res_two32, two32, sizeof(two32)));
    done[size_t(device)] = 1;
}

// Residue planes [n_moduli][round16(rows)][round16(nc)] of float64 rows with their exponents: the planes of
// crt_residues(rows, n_moduli, bits, expo) of gaussian_te_cuda.
torch::Tensor rows_residues(torch::Tensor rows, torch::Tensor expo, int64_t n_moduli, int64_t bits) {
    check_cuda(rows, "rows");
    check_cuda(expo, "expo");
    TORCH_CHECK(rows.scalar_type() == torch::kFloat64 && rows.dim() == 2 && expo.scalar_type() == torch::kInt32 &&
                    expo.numel() == rows.size(0), "rows (n, samples) float64 and n int32 exponents");
    TORCH_CHECK(n_moduli >= 2 && n_moduli <= kResidueModuli && bits >= 1 && bits <= 53, "moduli and bits");
    const c10::cuda::CUDAGuard guard(rows.device());
    residue_tables(int(rows.device().index()));
    auto r16 = [](int64_t v) { return (std::max<int64_t>(v, 1) + 15) / 16 * 16; };
    const int64_t nr = rows.size(0), nc = rows.size(1), rows_pad = r16(nr), ncp = r16(nc);
    auto planes = torch::empty({n_moduli, rows_pad, ncp}, rows.options().dtype(torch::kInt8));
    const dim3 grid(unsigned(std::min<int64_t>((ncp + kThreads - 1) / kThreads, 64)),
                    unsigned(std::min<int64_t>(rows_pad, 65535)));
    rows_residues_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        rows.data_ptr<double>(), nr, nc, expo.data_ptr<int32_t>(), int(n_moduli), int(bits), planes.data_ptr<int8_t>(),
        rows_pad, ncp);
    GS_CHECK(cudaGetLastError());
    return planes;
}

}  // namespace

// (the kernels of this module, whose stack growth its plans count: kernel_stack.h; the kernels whose frame exceeds
// 1,024 bytes on some GPU belong to stack groups: gaussian_te_cuda.cu pair_stack_groups)
TENEX_KERNEL_STACK_MODULE(offsets_kernel);
TENEX_KERNEL_STACK_GROUP(pair_te_kernel, tenex_stack::groups::kGaussianSurrogatePairs);
TENEX_KERNEL_STACK_GROUP(surrogate_sparse_moments_kernel, tenex_stack::groups::kGaussianSurrogateSparse);

#include "kernel_code_bindings.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(module);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(module, true, true);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    module.def(
        "kernel_stack_growth",
        [](int64_t device, int64_t groups) {
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            return static_cast<int64_t>(tenex_stack::kernel_stack_growth(
                groups < 0 ? tenex_stack::groups::kAll : static_cast<unsigned>(groups)));
        },
        pybind11::arg("device"), pybind11::arg("groups") = -1,
        "The bytes that a launch of a kernel of this module may still add to the stack reservation of the device (the "
        "growth to their largest stack frame beyond the stack limit; 0 once the limit holds it): the kernels that "
        "belong to no stack group and those of `groups` (a mask of stack_groups; -1: every kernel).");
    module.def(
        "kernel_stack_frame",
        [](int64_t device, int64_t groups) {
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            return static_cast<int64_t>(tenex_stack::registered_frame_bytes(
                groups < 0 ? tenex_stack::groups::kAll : static_cast<unsigned>(groups)));
        },
        pybind11::arg("device"), pybind11::arg("groups") = -1,
        "The largest stack frame of the kernels of this module on the device that belong to no stack group and of "
        "those of `groups` (-1: every kernel; for the tests).");
    module.def(
        "stack_groups",
        [] {
            pybind11::dict groups;
            groups["surrogate_pairs"] = tenex_stack::groups::kGaussianSurrogatePairs;
            groups["surrogate_sparse"] = tenex_stack::groups::kGaussianSurrogateSparse;
            return groups;
        },
        "The stack groups of the kernels of this module (kernel_stack_stage.h tenex_stack::groups).");
    // The stage state of the launch reserve (kernel_stack_bindings.h; for the tests).
    tenex_stack::define_stage_bindings(module, +[](int64_t device) -> int64_t {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::stage_kernel_stack_growth());
    });
    module.def("offsets", &offsets, "offsets (combos x segments, int32) of the surrogates", pybind11::arg("variables"),
               pybind11::arg("surrogates"), pybind11::arg("seg_len"), pybind11::arg("n_vars"), pybind11::arg("seed"),
               pybind11::arg("method"), pybind11::arg("pair_len") = 0);
    module.def("segment_stats", &segment_stats, "mean and sd of rows over each segment (shifted when offsets given)");
    module.def("source_rows", &source_rows, "surrogate source rows of a chunk (combos x lags, samples) float64");
    module.def("target_rows", &target_rows, pybind11::arg("raw"), pybind11::arg("kv"), pybind11::arg("tau"),
               pybind11::arg("step"), pybind11::arg("mean"), pybind11::arg("sd"), pybind11::arg("cols"),
               pybind11::arg("segv"), pybind11::arg("standardize"), pybind11::arg("offsets") = pybind11::none(),
               pybind11::arg("seg_start") = pybind11::none(), pybind11::arg("seg_len") = pybind11::none(),
               pybind11::arg("method") = 0, pybind11::arg("out") = pybind11::none(), pybind11::arg("a_base") = 0,
               pybind11::arg("a_step") = 1, pybind11::arg("n_targets") = -1,
               "target rows of a block and chunk ((k + 1) x targets, samples) float64; with offsets the rows of the "
               "surrogate series of the targets; with out, row a of target j at row (a_base + a a_step) tb + j");
    module.def("series_exponents", &series_exponents, "exponent of every standardized series of one segment");
    module.def("series_columns", &series_columns, "columns of the standardized series of one segment (float64)");
    module.def("shifted_rows", &shifted_rows, "float64 rows of a shifted block (one segment) at the samples of a chunk");
    module.def("build_trees", &build_trees, "segment trees of the sequences of a shifted block (one segment)");
    module.def("query_moments", &query_moments, "moments of a shifted block for every surrogate from range sums");
    module.def("segment_exponents", &segment_exponents,
               "exponent of every series standardized within each segment (several segments)");
    module.def("segment_columns", &segment_columns, "columns of the series standardized within each segment");
    module.def("segment_shifted_rows", &segment_shifted_rows, "float64 rows of a shifted block (several segments)");
    module.def("segment_gather_residues", &segment_gather_residues,
               "residue planes and exponents of a shifted block (several segments), gathered from the series");
    module.def("segment_build_trees", &segment_build_trees, "segment trees of the period sequences of every segment");
    module.def("segment_query_moments", &segment_query_moments,
               "moments of a shifted block for every surrogate from the trees of every segment");
    module.def("rebuild_rows", &rebuild_rows,
               "rows of a shifted block with the window statistics, their moments and exponents (one kernel)");
    module.def("rows_residues", &rows_residues, "residue planes of float64 rows with their exponents");
    module.def("gather_residues", &gather_residues,
               "residue planes and exponents of a shifted block (one segment), gathered from those of the series");
    module.def("condition_rows", &condition_rows, "condition rows of a chunk (2 m, samples)");
    module.def("row_moments", &row_moments, "add the sums, sums of squares and condition products of rows");
    module.def("lag_gram", &lag_gram, "add the products of the lags of each source block");
    module.def("target_moments", &target_moments, "add the moments of the target rows of a block");
    module.def("condition_moments", &condition_moments, "add the sums and products of the condition rows");
    module.def("target_factor", &target_factor, "factor of the conditioning set of each target of a block");
    module.def("pair_te", &pair_te, pybind11::arg("G"), pybind11::arg("n_combos"), pybind11::arg("l"),
               pybind11::arg("tb"), pybind11::arg("k"), pybind11::arg("mc"), pybind11::arg("N"), pybind11::arg("sacc"),
               pybind11::arg("gram"), pybind11::arg("tacc"), pybind11::arg("cacc"), pybind11::arg("L"),
               pybind11::arg("keep"), pybind11::arg("wF"), pybind11::arg("rF"), pybind11::arg("combo_var"),
               pybind11::arg("first_target"), pybind11::arg("S"), pybind11::arg("store"),
               pybind11::arg("S_total") = 0, pybind11::arg("s_base") = 0,
               "TE of every (combo, target) of a unit into its store (float32): combo c is source c / S at surrogate "
               "s_base + c % S of the S_total surrogates of the store (S_total 0: S)");
    module.def("shifted_csr", &shifted_csr, pybind11::arg("gptr"), pybind11::arg("gidx"), pybind11::arg("gval"),
               pybind11::arg("var"), pybind11::arg("offsets"), pybind11::arg("L"), pybind11::arg("method"),
               pybind11::arg("capacity") = -1, pybind11::arg("base") = pybind11::none(),
               "CSR of the shifted rows (one segment) of the combos from the CSR by variable of the series (positions "
               "offset by base of each combo)");
    module.def("target_csr", &target_csr, pybind11::arg("gptr"), pybind11::arg("gidx"), pybind11::arg("gval"),
               pybind11::arg("first"), pybind11::arg("tb"), pybind11::arg("offsets"), pybind11::arg("L"),
               pybind11::arg("method"), pybind11::arg("capacity") = -1,
               "CSR by window position of the (shifted) targets of a block");
    module.def("sparse_moments", &sparse_moments, pybind11::arg("optr"), pybind11::arg("oidx"), pybind11::arg("oval"),
               pybind11::arg("lags"), pybind11::arg("valid"), pybind11::arg("cb"), pybind11::arg("period") = 0,
               "sums, squares, condition and lag products of the sparse rows");
    module.def("sparse_rows_to_targets", &sparse_rows_to_targets,
               "products with the series as products with the standardized target rows of the block");
    module.def("sparse_condition_products", &sparse_condition_products,
               "products of sparse rows with the conditions read at the offsets of the targets (the block shift)");
    module.def("pair_statistics", &pair_statistics,
               "per-pair statistics of the surrogates of a unit (dof: the source lags; distinct: the distinct count of "
               "the pooled null)");
    module.def("pooled_hits", &pooled_hits, "counts of the pooled null against the sorted observed z-scores and in the "
               "cells of the fitted tail");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(module, {{"kernel_stack_growth", 0, "device"}, {"kernel_stack_frame", 0, "device"}});
}
