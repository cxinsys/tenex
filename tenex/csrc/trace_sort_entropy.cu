/*
 * TRACE joint-state keys and entropies (CUDA).
 *
 * Hash kernels, templated on the data type (uint8 bins read in place, int16 when every value lies in
 *     [-32768, 32767], int32 otherwise; the launchers choose by the dtype of data_flat): the 64-bit keys of the
 *     four joint states of an OutTE or InTE estimate from one pass over the columns (4-way fusion).
 *
 * Entropy kernels: the entropy of a segment of L keys from the counts of its distinct keys, as an integer sum
 *     of the terms c * log2(c) (see "Entropy from exact counts" below). The entropies are float64 and do not
 *     depend on the route that counts the keys. The CPU path (tenex/csrc/te_cpu.cpp) sums p * log2(p) in
 *     float64 with a correctly rounded log2: OutTE and InTE of the two devices agree within the float32
 *     rounding of the result and are not the same bits in every case.
 *
 * trace_run: staged descriptor hashes (row lists of a group of variables staged in shared memory, four time
 *     steps per lane) and entropies from counted distinct keys; the keys are those of the kernels above, so the
 *     outputs are the same bits.
 *
 * Test switches (hooks of tenex._hooks, test_hooks.h; the outputs are the same with every value):
 *   trace_hash=window|tensor|staged (hash kernels), trace_entropy=sort (full sort of every segment),
 *   trace_list_cap (repeated-key list capacity), trace_edges=nonzero (int64 edge lists),
 *   trace_workspace_bytes (bound of the memory plans of trace_run), trace_sort=radix (segmented radix instead of
 *   merge sort), trace_window (time steps of the window-major kernels) and trace_refuse_launches (fault
 *   injection).
 *
 * Joint-state key
 * ---------------
 * The key of a joint state (v_1, ..., v_m) is h = (...(v_1 * P + v_2) * P + ...) * P + v_m modulo 2^64 with
 * P = HASH_P = 1,000,000,007 (int64 wrap-around). States with the same key are counted as one state. The key
 * is linear in the values: two states share a key exactly when their differences d_i solve
 * d_1 * P^(m-1) + ... + d_m = 0 modulo 2^64. For values in a range of B consecutive integers, distinct states
 * have distinct keys for every input while B is at most 1,000,000,007 (m = 2), 1,977,989 (3), 39,911 (4),
 * 4,282 (5), 1,014 (6), 275 (7), 134 (8), 63 (9), 37 (10), 31 (11), 17 (12), 16 (13), 11 (14), 8 (15), 7 (16 to
 * 18), 6 (19), 5 (20): the smallest largest entry of a nonzero solution, from an exhaustive enumeration of the
 * lattice of the solutions. One more value gives a pair of states with the same key, and such a pair exists for
 * any m when B - 1 >= 2^(64 / m) or B^m > 2^64. docs/inference.md (TRACE, joint-state key) says what this means
 * for a data set. The CPU path uses the same key.
 */

// (the one definition of the stage state of the launch reserve in this extension, kernel_stack_stage.h)
#define TENEX_KERNEL_STACK_STAGE_DEFINE
#include "kernel_stack_stage.h"
#include "memory_refusal.h"
#ifndef TENEX_WITH_CUDA
#define TENEX_WITH_CUDA 1       // (the CUDA part of the memory model below)
#endif
#include "pseudotime_memory.h"
#include "device_calls_api.h"
#include <cuda_runtime.h>
#include <torch/extension.h>
#include "test_hooks.h"
#include "kernel_stack_bindings.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/util/Exception.h>
#include <cub/cub.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <mma.h>
#include <cstring>
#include <climits>
#include <math.h>
#include <algorithm>
#include <cstdlib>
#include <functional>
#include "kernel_code.h"
#include "kernel_code_bindings.h"
#if defined(_WIN32)
// The thread support of the CUDA C++ library (included by CUB) includes <windows.h> in the host pass, which defines
// OUT as an empty macro. The hash kernels name a template parameter OUT.
#undef OUT
#endif

static constexpr int64_t HASH_P = 1000000007LL;

// ── Templated 4-way hash kernels ────────────────────────────────────

template <typename T>
__global__ void outte_4way_hash_kernel(
    const T*       __restrict__ data,
    const int64_t* __restrict__ yf_starts,
    const int64_t* __restrict__ yp_starts,
    const int64_t* __restrict__ xp_starts,
    const int32_t* __restrict__ d_vals,
    const int32_t* __restrict__ d_offsets,
    int64_t*       __restrict__ hashes,
    int start_gene, int n_batch, int L
) {
    int local = blockIdx.x;
    if (local >= n_batch) return;

    int g     = start_gene + local;
    int d     = d_vals[g];
    int cbase = d_offsets[g];

    int64_t P_d = 1;
    for (int j = 0; j < d; j++) P_d *= HASH_P;

    int64_t out_base = (int64_t)local * 4 * L;

    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        int64_t h_yf = 0, h_yp = 0;
        for (int j = 0; j < d; j++) {
            h_yf = h_yf * HASH_P + (int64_t)data[yf_starts[cbase + j] + t];
            h_yp = h_yp * HASH_P + (int64_t)data[yp_starts[cbase + j] + t];
        }
        int64_t h_xp = (int64_t)data[xp_starts[g] + t];

        hashes[out_base + 0*L + t] = h_yf * P_d + h_yp;
        hashes[out_base + 1*L + t] = h_yp;
        hashes[out_base + 2*L + t] = (h_yf * HASH_P + h_xp) * P_d + h_yp;
        hashes[out_base + 3*L + t] = h_xp * P_d + h_yp;
    }
}

template <typename T>
__global__ void inte_4way_hash_kernel(
    const T*       __restrict__ data,
    const int64_t* __restrict__ yp_starts,
    const int64_t* __restrict__ xf_starts,
    const int64_t* __restrict__ xp_starts,
    const int32_t* __restrict__ d_vals,
    const int32_t* __restrict__ d_offsets,
    int64_t*       __restrict__ hashes,
    int start_gene, int n_batch, int L
) {
    int local = blockIdx.x;
    if (local >= n_batch) return;

    int g     = start_gene + local;
    int d     = d_vals[g];
    int cbase = d_offsets[g];

    int64_t P_d = 1;
    for (int j = 0; j < d; j++) P_d *= HASH_P;

    int64_t out_base = (int64_t)local * 4 * L;

    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        int64_t h_yp = 0;
        for (int j = 0; j < d; j++)
            h_yp = h_yp * HASH_P + (int64_t)data[yp_starts[cbase + j] + t];

        int64_t h_xf = (int64_t)data[xf_starts[g] + t];
        int64_t h_xp = (int64_t)data[xp_starts[g] + t];
        int64_t h_xfxp = h_xf * HASH_P + h_xp;

        hashes[out_base + 0*L + t] = h_xfxp;
        hashes[out_base + 1*L + t] = h_xp;
        hashes[out_base + 2*L + t] = h_xfxp * P_d + h_yp;
        hashes[out_base + 3*L + t] = h_xp * P_d + h_yp;
    }
}


// ── Window-major 4-way hash kernels ─────────────────────────────────
//
// The same hashes as the kernels above, bit for bit, computed in a different order:
//   * the block of variable g covers one time window [t0, t0 + W); consecutive blocks take the other variables
//     of the batch over the same window, so the rows that the window reads stay in L2 for every variable;
//   * OutTE: the future-target hash of t is the past-target hash of t + tau over the same targets
//     (yf_starts = yp_starts + tau), so one hash over [t0, t0 + W + tau) gives both (half the arithmetic and
//     half the reads);
//   * P^d is formed by squaring (multiplication modulo 2^64 is associative, so the value equals the product
//     of d factors).

__device__ __forceinline__ int64_t pow_hash_p(int d) {
    unsigned long long r = 1ULL, b = (unsigned long long)HASH_P;
    unsigned int e = (unsigned int)d;
    while (e) {
        if (e & 1u) r *= b;
        b *= b;
        e >>= 1;
    }
    return (int64_t)r;
}

template <typename T>
__device__ __forceinline__ int64_t row_hash(const T* __restrict__ data, const int64_t* __restrict__ starts,
                                            int d, int t) {
    int64_t h = 0;
    int j = 0;
    for (; j + 4 <= d; j += 4) {
        int64_t v0 = (int64_t)data[starts[j] + t];
        int64_t v1 = (int64_t)data[starts[j + 1] + t];
        int64_t v2 = (int64_t)data[starts[j + 2] + t];
        int64_t v3 = (int64_t)data[starts[j + 3] + t];
        h = h * HASH_P + v0;
        h = h * HASH_P + v1;
        h = h * HASH_P + v2;
        h = h * HASH_P + v3;
    }
    for (; j < d; j++) h = h * HASH_P + (int64_t)data[starts[j] + t];
    return h;
}

template <typename T>
__global__ void outte_4way_hash_win_kernel(
    const T*       __restrict__ data,
    const int64_t* __restrict__ yp_starts,
    const int64_t* __restrict__ xp_starts,
    const int32_t* __restrict__ d_vals,
    const int32_t* __restrict__ d_offsets,
    int64_t*       __restrict__ hashes,
    int start_gene, int n_batch, int L, int tau, int W
) {
    extern __shared__ int64_t hs[];
    int w     = blockIdx.x / n_batch;
    int local = blockIdx.x - w * n_batch;
    int g     = start_gene + local;
    int d     = d_vals[g];
    const int64_t* starts = yp_starts + d_offsets[g];
    int t0    = w * W;
    int n_h   = min(W + tau, L + tau - t0);          // past-target hashes of t0 .. t0 + n_h - 1 (< T)
    for (int i = threadIdx.x; i < n_h; i += blockDim.x)
        hs[i] = row_hash(data, starts, d, t0 + i);
    __syncthreads();
    int64_t P_d = pow_hash_p(d);
    int64_t xb  = xp_starts[g];
    int64_t out_base = (int64_t)local * 4 * L;
    int n_t = min(W, L - t0);
    for (int i = threadIdx.x; i < n_t; i += blockDim.x) {
        int t = t0 + i;
        int64_t h_yp = hs[i];
        int64_t h_yf = hs[i + tau];
        int64_t h_xp = (int64_t)data[xb + t];
        hashes[out_base + 0*L + t] = h_yf * P_d + h_yp;
        hashes[out_base + 1*L + t] = h_yp;
        hashes[out_base + 2*L + t] = (h_yf * HASH_P + h_xp) * P_d + h_yp;
        hashes[out_base + 3*L + t] = h_xp * P_d + h_yp;
    }
}

template <typename T>
__global__ void inte_4way_hash_win_kernel(
    const T*       __restrict__ data,
    const int64_t* __restrict__ yp_starts,
    const int64_t* __restrict__ xf_starts,
    const int64_t* __restrict__ xp_starts,
    const int32_t* __restrict__ d_vals,
    const int32_t* __restrict__ d_offsets,
    int64_t*       __restrict__ hashes,
    int start_gene, int n_batch, int L, int W
) {
    int w     = blockIdx.x / n_batch;
    int local = blockIdx.x - w * n_batch;
    int g     = start_gene + local;
    int d     = d_vals[g];
    const int64_t* starts = yp_starts + d_offsets[g];
    int t0    = w * W;
    int n_t   = min(W, L - t0);
    int64_t P_d = pow_hash_p(d);
    int64_t fb = xf_starts[g], pb = xp_starts[g];
    int64_t out_base = (int64_t)local * 4 * L;
    for (int i = threadIdx.x; i < n_t; i += blockDim.x) {
        int t = t0 + i;
        int64_t h_yp = row_hash(data, starts, d, t);
        int64_t h_xf = (int64_t)data[fb + t];
        int64_t h_xp = (int64_t)data[pb + t];
        int64_t h_xfxp = h_xf * HASH_P + h_xp;
        hashes[out_base + 0*L + t] = h_xfxp;
        hashes[out_base + 1*L + t] = h_xp;
        hashes[out_base + 2*L + t] = h_xfxp * P_d + h_yp;
        hashes[out_base + 3*L + t] = h_xp * P_d + h_yp;
    }
}

// ── Staged descriptor hashes (trace_run) ─────────────────────────────
//
// The same integers as row_hash, h(t) = (...(v_0(t) P + v_1(t)) P + ...) P + v_{d-1}(t) modulo 2^64 over the
// rows of a descriptor list in ascending order, with the work arranged for reuse:
//   * a block takes a group of HG_VARS variables and a window of HG_WIN consecutive time steps; each lane keeps
//     four consecutive time steps of up to HG_VPW variables, so one value word read from shared memory serves
//     four Horner steps of one variable;
//   * the rows referred to by any variable of the group (their union, ascending) are staged into shared
//     memory in chunks of HG_ROWS rows; each variable advances its Horner chains through a chunk in row order,
//     which is its list order, so every chain sees its values in the original order;
//   * consecutive blocks take the other groups over the same window (the staged rows stay in L2).
// Every row value is read once from global memory per (group, window) instead of once per (variable, time step).
static constexpr int HG_WARPS = 16;
static constexpr int HG_VPW = 2;
static constexpr int HG_VARS = HG_WARPS * HG_VPW;
static constexpr int HG_WIN = 128;
static constexpr int HG_STAGE_BYTES = 16384;
static constexpr int TC_WARPS = 16;                     // tensor-core hashes: warps of a block (two variables each)
static constexpr int TC_VARS = TC_WARPS * 2;
static constexpr int TC_ROWS = 128;                     // union rows of a chunk of the tensor-core hashes

// One Horner step h * P + v modulo 2^64 as two 32-bit multiply-adds: hp = hi * P (low word), then the 64-bit
// lo * P + (v | hp << 32), which is h * P + v modulo 2^64 (P < 2^32).
__device__ __forceinline__ uint64_t hg_step(uint64_t h, uint32_t v) {
    uint64_t r;
    asm("{\n\t.reg .u32 lo, hi, hp;\n\t.reg .u64 a;\n\t"
        "mov.b64 {lo, hi}, %1;\n\t"
        "mul.lo.u32 hp, hi, 1000000007;\n\t"
        "mov.b64 a, {%2, hp};\n\t"
        "mad.wide.u32 %0, lo, 1000000007, a;\n\t}"
        : "=l"(r) : "l"(h), "r"(v));
    return r;
}

// Value i (0-3) of the four packed values of a lane, as the 64-bit integer (int64_t) value of the original
// kernels: one-byte values zero-extended, int16 and int32 values sign-extended.
template <typename T>
__device__ __forceinline__ uint64_t hg_value(const uint32_t* w, int i) {
    if (sizeof(T) == 1) return (uint64_t)__byte_perm(w[0], 0u, 0x4440u + (unsigned)i);
    if (sizeof(T) == 2) return (uint64_t)(int64_t)(int16_t)(uint16_t)(w[i >> 1] >> (16 * (i & 1)));
    return (uint64_t)(int64_t)(int32_t)w[i];
}

template <typename T>
__device__ __forceinline__ uint64_t hg_step_value(uint64_t h, const uint32_t* w, int i) {
    if (sizeof(T) == 1) return hg_step(h, __byte_perm(w[0], 0u, 0x4440u + (unsigned)i));
    return h * (uint64_t)HASH_P + hg_value<T>(w, i);
}

// Four values of one row starting at src (one-byte data: one 32-bit word per lane from the aligned words of
// the warp and a funnel shift; other types: element loads). Values past the end of the data are zero (they
// belong to time steps that are not written).
template <typename T>
__device__ __forceinline__ void hg_load4(const T* __restrict__ src, const T* __restrict__ end, int lane,
                                         uint32_t* out) {
    if (sizeof(T) == 1) {
        // src = row base + 4 * lane: the warp reads the aligned words al0 .. al0 + 32 (uniform shift)
        const uintptr_t a = reinterpret_cast<uintptr_t>(src);
        const uintptr_t a0 = a - 4 * (uintptr_t)lane;
        const uintptr_t al0 = a0 & ~(uintptr_t)3;
        const unsigned sh = (unsigned)(a0 - al0) * 8u;
        const uintptr_t e = (reinterpret_cast<uintptr_t>(end) + 3) & ~(uintptr_t)3;
        if (al0 + 4 * 33 <= e) {
            const uint32_t w = __ldg(reinterpret_cast<const unsigned int*>(al0) + lane);
            uint32_t nx = __shfl_down_sync(0xffffffffu, w, 1);
            if (lane == 31 && sh) nx = __ldg(reinterpret_cast<const unsigned int*>(al0) + 32);
            out[0] = __funnelshift_r(w, nx, sh);
        } else {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
            const uint8_t* pe = reinterpret_cast<const uint8_t*>(end);
            uint32_t w = 0;
            for (int i = 0; i < 4; i++) if (p + i < pe) w |= (uint32_t)__ldg(p + i) << (8 * i);
            out[0] = w;
        }
    } else {
        for (int i = 0; i < 4; i++) {
            uint32_t v = (src + i < end) ? (uint32_t)(int32_t)__ldg(src + i) : 0u;
            if (sizeof(T) == 2) {
                if (i & 1) out[i >> 1] |= (v & 0xffffu) << 16;
                else out[i >> 1] = v & 0xffffu;
            } else {
                out[i] = v;
            }
        }
    }
}

// Rows staged per chunk for data of type T (HG_WIN values of each row).
template <typename T>
__host__ __device__ constexpr int hg_rows() { return HG_STAGE_BYTES / (HG_WIN * (int)sizeof(T)); }

// Slots: slot s of the batch holds variable perm[s] (the batch's variables by decreasing list length, so the
// warps of a block get lists of similar lengths); group g = s / HG_VARS.
// The union of the rows of each group: bits of the rows of every list entry of the group.
__global__ void hg_bitmap_kernel(const int32_t* __restrict__ rows, const int64_t* __restrict__ offsets,
                                 const int32_t* __restrict__ perm, int start, int n_batch, int n_words,
                                 uint32_t* __restrict__ bitmap, int group_vars) {
    const int s = blockIdx.x;
    if (s >= n_batch) return;
    const int local = perm[s];
    uint32_t* bm = bitmap + (int64_t)(s / group_vars) * n_words;
    const int64_t b = offsets[start + local], e = offsets[start + local + 1];
    for (int64_t i = b + threadIdx.x; i < e; i += blockDim.x) {
        const int r = rows[i];
        atomicOr(&bm[r >> 5], 1u << (r & 31));
    }
}

// Per group: the exclusive prefix counts of the bitmap words, the union in ascending order and its size.
static constexpr int HG_SCAN_THREADS = 256;
__global__ void hg_union_kernel(const uint32_t* __restrict__ bitmap, int n_words, int32_t* __restrict__ prefix,
                                int32_t* __restrict__ union_rows, int64_t union_stride,
                                int32_t* __restrict__ union_count) {
    typedef cub::BlockScan<int, HG_SCAN_THREADS> Scan;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int running;
    const int g = blockIdx.x;
    const uint32_t* bm = bitmap + (int64_t)g * n_words;
    int32_t* pre = prefix + (int64_t)g * n_words;
    int32_t* out = union_rows + (int64_t)g * union_stride;
    if (threadIdx.x == 0) running = 0;
    __syncthreads();
    for (int w0 = 0; w0 < n_words; w0 += HG_SCAN_THREADS) {
        const int w = w0 + threadIdx.x;
        uint32_t word = w < n_words ? bm[w] : 0u;
        int pos, total;
        Scan(tmp).ExclusiveSum(__popc(word), pos, total);
        int base = running + pos;
        if (w < n_words) pre[w] = base;
        while (word) {
            const int bit = __ffs(word) - 1;
            out[base++] = w * 32 + bit;
            word &= word - 1;
        }
        __syncthreads();
        if (threadIdx.x == 0) running += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) union_count[g] = running;
}

// The rank of every list entry's row within the union of its group (batch-relative entries), and for every
// slot the first entry of each chunk of `chunk_rows` ranks: cpos[s][c] = first entry with rank >= c * chunk_rows
// (c = 0 .. n_chunk), the end of the list beyond its last chunk.
__device__ __forceinline__ int hg_rank_of(int r, const uint32_t* bm, const int32_t* pre) {
    return pre[r >> 5] + __popc(bm[r >> 5] & ((1u << (r & 31)) - 1u));
}

__global__ void hg_rank_kernel(const int32_t* __restrict__ rows, const int64_t* __restrict__ offsets,
                               const int32_t* __restrict__ perm, int start, int n_batch, int n_words,
                               const uint32_t* __restrict__ bitmap, const int32_t* __restrict__ prefix,
                               int32_t* __restrict__ ranks, int32_t* __restrict__ cpos, int n_chunk,
                               int chunk_rows, int group_vars) {
    const int s = blockIdx.x;
    if (s >= n_batch) return;
    const int local = perm[s];
    const int64_t g = s / group_vars;
    const uint32_t* bm = bitmap + g * n_words;
    const int32_t* pre = prefix + g * n_words;
    const int64_t base = offsets[start];
    const int64_t b = offsets[start + local], e = offsets[start + local + 1];
    int32_t* cp = cpos + (int64_t)s * (n_chunk + 1);
    if (b == e) {
        for (int c = threadIdx.x; c <= n_chunk; c += blockDim.x) cp[c] = (int)(b - base);
        return;
    }
    for (int64_t i = b + threadIdx.x; i < e; i += blockDim.x) {
        const int rk = hg_rank_of(rows[i], bm, pre);
        ranks[i - base] = rk;
        const int c = rk / chunk_rows;
        const int cprev = i == b ? -1 : hg_rank_of(rows[i - 1], bm, pre) / chunk_rows;
        for (int cc = cprev + 1; cc <= c; cc++) cp[cc] = (int)(i - base);
        if (i == e - 1)
            for (int cc = c + 1; cc <= n_chunk; cc++) cp[cc] = (int)(e - base);
    }
}

// Hash kernel. OUT: the past-target hash h(t) of every t < n_t = L + tau is kept, h(t) of t < L as role 1,
// role 3 = xp(t) P^d + h(t), and h(t) of t >= L in side (roles 0 and 2 follow in hg_outte_compose_kernel).
// IN: roles 0-3 of InTE (roles 0 and 1 only when own_roles is set).
// Software pipeline: the rows of chunk c + 1 and the ranks of the lists in it are loaded while chunk c is
// hashed from shared memory.
template <typename T, bool OUT>
__global__ void __launch_bounds__(HG_WARPS * 32) hg_hash_kernel(
    const T*       __restrict__ data,
    const T*       __restrict__ data_end,
    int64_t                     row_len,
    const int32_t* __restrict__ var_rows,
    const int32_t* __restrict__ d_vals,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ ranks,
    int                         n_entries,
    const int32_t* __restrict__ cpos,
    int                         n_chunk,
    const int32_t* __restrict__ union_rows,
    int64_t                     union_stride,
    const int32_t* __restrict__ union_count,
    int64_t*       __restrict__ hashes,
    int64_t*       __restrict__ side,
    int start, int n_batch, int n_groups, int L, int n_t, int tau, int own_roles,
    int64_t t_base, int w_first
) {
    constexpr int WORDS = sizeof(T);                       // words per lane per staged row (4 values)
    constexpr int ROW_WORDS = 32 * WORDS;
    constexpr int ROWS = hg_rows<T>();
    constexpr int PER_WARP = ROWS / HG_WARPS;
    static_assert(PER_WARP <= 32, "row indices are held one per lane");
    __shared__ uint32_t stage[ROWS * ROW_WORDS];
    const int g = blockIdx.x % n_groups;
    const int t0 = (w_first + blockIdx.x / n_groups) * HG_WIN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned FULL = 0xffffffffu;

    const int U = union_count[g];
    const int nch = (U + ROWS - 1) / ROWS;
    const int32_t* urows = union_rows + (int64_t)g * union_stride;
    const T* wbase = data + (t0 - t_base) + 4 * lane;

    int qb[HG_VPW], qe[HG_VPW], qn[HG_VPW], rk[HG_VPW];
    const int32_t* cp[HG_VPW];
    uint64_t acc[HG_VPW][4];
    #pragma unroll
    for (int k = 0; k < HG_VPW; k++) {
        const int s = g * HG_VARS + warp * HG_VPW + k;
        const int sv = s < n_batch ? s : 0;
        cp[k] = cpos + (int64_t)sv * (n_chunk + 1);
        if (s < n_batch) {
            qb[k] = cp[k][0];
            qe[k] = cp[k][min(1, n_chunk)];
        } else {
            qb[k] = qe[k] = 0;
        }
        rk[k] = (qb[k] + lane < qe[k]) ? __ldg(ranks + qb[k] + lane) * ROW_WORDS : 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[k][i] = 0;
    }

    // rows of chunk 0 (row indices one per lane), then the indices of chunk 1
    uint32_t w[PER_WARP][WORDS];
    int ridx = (lane < PER_WARP && warp + HG_WARPS * lane < U) ? __ldg(urows + warp + HG_WARPS * lane) : 0;
    #pragma unroll
    for (int j = 0; j < PER_WARP; j++) {
        const int row = __shfl_sync(FULL, ridx, j);
        if (warp + HG_WARPS * j < U) hg_load4<T>(wbase + (int64_t)row * row_len, data_end, lane, w[j]);
    }
    ridx = (lane < PER_WARP && ROWS + warp + HG_WARPS * lane < U) ? __ldg(urows + ROWS + warp + HG_WARPS * lane) : 0;

    for (int c = 0; c < nch; c++) {
        const int c0 = c * ROWS;
        const int nr = min(ROWS, U - c0);
        #pragma unroll
        for (int j = 0; j < PER_WARP; j++) {
            const int i = warp + HG_WARPS * j;
            if (i < nr) {
                #pragma unroll
                for (int u = 0; u < WORDS; u++) stage[i * ROW_WORDS + lane * WORDS + u] = w[j][u];
            }
        }
        __syncthreads();
        // prefetch: rows of chunk c + 1, row indices of chunk c + 2, list ranges and ranks of chunk c + 1
        if (c + 1 < nch) {
            const int c1 = c0 + ROWS;
            #pragma unroll
            for (int j = 0; j < PER_WARP; j++) {
                const int row = __shfl_sync(FULL, ridx, j);
                if (c1 + warp + HG_WARPS * j < U) hg_load4<T>(wbase + (int64_t)row * row_len, data_end, lane, w[j]);
            }
            const int c2 = c1 + ROWS + warp + HG_WARPS * lane;
            ridx = (lane < PER_WARP && c2 < U) ? __ldg(urows + c2) : 0;
        }
        int rn[HG_VPW];
        #pragma unroll
        for (int k = 0; k < HG_VPW; k++) {
            qn[k] = (c + 2 <= n_chunk && g * HG_VARS + warp * HG_VPW + k < n_batch) ? cp[k][c + 2] : qe[k];
            rn[k] = (qe[k] + lane < n_entries) ? __ldg(ranks + qe[k] + lane) * ROW_WORDS : 0;
        }
        // hash chunk c
        const uint32_t* lane_stage = stage + lane * WORDS - c0 * ROW_WORDS;
        #pragma unroll
        for (int k = 0; k < HG_VPW; k++) {
            int q = qb[k];
            int rw = rk[k];
            while (q < qe[k]) {
                const int cnt = min(32, qe[k] - q);
                #pragma unroll 4
                for (int j = 0; j < cnt; j++) {
                    const uint32_t* sp = lane_stage + __shfl_sync(FULL, rw, j);
                    uint32_t v[WORDS];
                    #pragma unroll
                    for (int u = 0; u < WORDS; u++) v[u] = sp[u];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) acc[k][i] = hg_step_value<T>(acc[k][i], v, i);
                }
                q += cnt;
                if (q < qe[k]) rw = (q + lane < qe[k]) ? __ldg(ranks + q + lane) * ROW_WORDS : 0;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < HG_VPW; k++) {
            qb[k] = qe[k];
            qe[k] = qn[k];
            rk[k] = rn[k];
        }
    }

    #pragma unroll
    for (int k = 0; k < HG_VPW; k++) {
        const int s = g * HG_VARS + warp * HG_VPW + k;
        if (s >= n_batch) continue;
        const int local = perm[s];
        const uint64_t P_d = (uint64_t)pow_hash_p(d_vals[start + local]);
        const T* x = data + (int64_t)var_rows[start + local] * row_len;
        int64_t* out = hashes + (int64_t)local * 4 * L;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = t0 + 4 * lane + i;
            const uint64_t h = acc[k][i];
            if (OUT) {
                if (t < L) {
                    const uint64_t xp = (uint64_t)(int64_t)x[t - t_base];
                    out[1 * (int64_t)L + t] = (int64_t)h;
                    out[3 * (int64_t)L + t] = (int64_t)(xp * P_d + h);
                } else if (t < n_t) {
                    side[(int64_t)local * tau + (t - L)] = (int64_t)h;
                }
            } else if (t < L) {
                const uint64_t xp = (uint64_t)(int64_t)x[t - t_base];
                const uint64_t xf = (uint64_t)(int64_t)x[t + tau - t_base];
                const uint64_t own = xf * (uint64_t)HASH_P + xp;
                if (own_roles) {
                    out[t] = (int64_t)own;
                    out[1 * (int64_t)L + t] = (int64_t)xp;
                }
                out[2 * (int64_t)L + t] = (int64_t)(own * P_d + h);
                out[3 * (int64_t)L + t] = (int64_t)(xp * P_d + h);
            }
        }
    }
}

// ── Descriptor hashes on the tensor cores (one-byte data) ─────────────
//
// The Horner polynomial is the sum h(t) = sum_j v_j(t) W_j modulo 2^64 with W_j = P^(d-1-j) (the same integer).
// With the bytes w_l of W (W = sum_l w_l 256^l), h(t) = sum_l 256^l S_l(t) modulo 2^64 and
// S_l(t) = sum_j w_l,j v_j(t): an exact integer product of one-byte matrices. A block of the staged layout
// (32 variables, 128 time steps, chunks of 128 union rows) takes, per chunk, the matrix of the weight bytes
// A (32 x 8 rows of (variable, byte), 128 columns of union rows, zero where a list does not hold the row) times the
// staged values B (128 union rows x 128 time steps) on the tensor cores (u8 x u8 -> s32). The int32 sums are exact
// while (union rows) x 255 x (largest value) < 2^31, which the host checks. Shared memory holds A and B as 16 x 16
// tiles in the operand layouts of the integer MMA (A row-major per warp: warp w owns the rows of its two variables;
// B column-major, the staged rows transposed in registers).
__global__ void hg_weight_kernel(const int64_t* __restrict__ offsets, int start, int n_batch,
                                 uint64_t* __restrict__ weights) {
    const int local = blockIdx.x;
    if (local >= n_batch) return;
    const int64_t base = offsets[start];
    const int64_t b = offsets[start + local], e = offsets[start + local + 1];
    for (int64_t i = b + threadIdx.x; i < e; i += blockDim.x)
        weights[i - base] = (uint64_t)pow_hash_p((int)(e - 1 - i));
}

template <bool OUT>
__global__ void __launch_bounds__(TC_WARPS * 32) hg_hash_mma_kernel(
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ data_end,
    int64_t                     row_len,
    const int32_t* __restrict__ var_rows,
    const int32_t* __restrict__ d_vals,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ ranks,
    const uint64_t* __restrict__ weights,
    const int32_t* __restrict__ cpos,
    int                         n_chunk,
    const int32_t* __restrict__ union_rows,
    int64_t                     union_stride,
    const int32_t* __restrict__ union_count,
    int64_t*       __restrict__ hashes,
    int64_t*       __restrict__ side,
    int start, int n_batch, int n_groups, int L, int n_t, int tau, int own_roles,
    int64_t t_base, int w_first
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    using namespace nvcuda;
    constexpr int ROWS = TC_ROWS;                         // union rows per chunk (128)
    constexpr int PER_WARP = ROWS / TC_WARPS;             // 8 consecutive rows per warp
    static_assert(HG_WIN == 128 && ROWS == 128 && PER_WARP == 8, "tile layout of the tensor-core hashes");
    // B tiles (ks, nt) column-major: element (union row k, step n) at n * 16 + k; A tiles per warp row-major:
    // element ((variable, byte) m, union row k) at m * 16 + k (the operand layouts of the integer MMA)
    __shared__ __align__(256) uint8_t bst[ROWS * HG_WIN];
    __shared__ __align__(256) uint8_t amat[TC_WARPS * 8 * 256];
    const int g = blockIdx.x % n_groups;
    const int t0 = (w_first + blockIdx.x / n_groups) * HG_WIN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned FULL = 0xffffffffu;
    const int U = union_count[g];
    const int nch = (U + ROWS - 1) / ROWS;
    const int32_t* urows = union_rows + (int64_t)g * union_stride;
    const uint8_t* wbase = data + (t0 - t_base) + 4 * lane;
    uint8_t* aw = amat + warp * 2048;

    int qb[2], qe[2];
    const int32_t* cp[2];
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const int s = g * TC_VARS + warp * 2 + k;
        cp[k] = cpos + (int64_t)(s < n_batch ? s : 0) * (n_chunk + 1);
        qb[k] = s < n_batch ? cp[k][0] : 0;
        qe[k] = s < n_batch ? cp[k][min(1, n_chunk)] : 0;
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[8];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) wmma::fill_fragment(acc[nt], 0);

    // warp w stages rows 8 w .. 8 w + 7 of a chunk; lane j < 8 holds the index of row 8 w + j
    uint32_t w[PER_WARP];
    int ridx = (lane < PER_WARP && PER_WARP * warp + lane < U) ? __ldg(urows + PER_WARP * warp + lane) : 0;
    #pragma unroll
    for (int j = 0; j < PER_WARP; j++) {
        const int row = __shfl_sync(FULL, ridx, j);
        w[j] = 0u;
        if (PER_WARP * warp + j < U) hg_load4<uint8_t>(wbase + (int64_t)row * row_len, data_end, lane, &w[j]);
    }
    ridx = (lane < PER_WARP && ROWS + PER_WARP * warp + lane < U) ? __ldg(urows + ROWS + PER_WARP * warp + lane) : 0;
    // column bytes of the lane's four steps go to tile (ks, nt) = (warp / 2, lane / 4), rows 8 (warp % 2) ..
    uint8_t* bcol = bst + ((warp >> 1) * 8 + (lane >> 2)) * 256 + (4 * (lane & 3)) * 16 + 8 * (warp & 1);

    for (int c = 0; c < nch; c++) {
        const int c0 = c * ROWS;
        const int nr = min(ROWS, U - c0);
        // B: the 8 rows x 4 steps of the lane, transposed to 4 columns of 8 row bytes (rows past nr are zero)
        #pragma unroll
        for (int j = 0; j < PER_WARP; j++)
            if (PER_WARP * warp + j >= nr) w[j] = 0u;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            const unsigned sel = (unsigned)b | ((unsigned)(4 + b) << 4);
            const uint32_t p01 = __byte_perm(w[0], w[1], sel), p23 = __byte_perm(w[2], w[3], sel);
            const uint32_t p45 = __byte_perm(w[4], w[5], sel), p67 = __byte_perm(w[6], w[7], sel);
            uint2 v;
            v.x = __byte_perm(p01, p23, 0x5410);
            v.y = __byte_perm(p45, p67, 0x5410);
            *reinterpret_cast<uint2*>(bcol + b * 16) = v;
        }
        // A: zero, then the weight bytes of the list entries in this chunk
        #pragma unroll
        for (int i = lane; i < 128; i += 32) reinterpret_cast<uint4*>(aw)[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 2; k++)
            for (int q = qb[k] + lane; q < qe[k]; q += 32) {
                const int u = __ldg(ranks + q) - c0;
                const uint64_t W = __ldg(weights + q);
                uint8_t* dst = aw + (u >> 4) * 256 + (8 * k) * 16 + (u & 15);
                #pragma unroll
                for (int l = 0; l < 8; l++) dst[l * 16] = (uint8_t)(W >> (8 * l));
            }
        __syncthreads();
        // prefetch the rows of chunk c + 1 and the row indices of chunk c + 2
        if (c + 1 < nch) {
            const int c1 = c0 + ROWS;
            #pragma unroll
            for (int j = 0; j < PER_WARP; j++) {
                const int row = __shfl_sync(FULL, ridx, j);
                if (c1 + PER_WARP * warp + j < U) hg_load4<uint8_t>(wbase + (int64_t)row * row_len, data_end, lane, &w[j]);
            }
            const int c2 = c1 + ROWS + PER_WARP * warp + lane;
            ridx = (lane < PER_WARP && c2 < U) ? __ldg(urows + c2) : 0;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, unsigned char, wmma::row_major> af;
            wmma::load_matrix_sync(af, aw + ks * 256, 16);
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, unsigned char, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, bst + (ks * 8 + nt) * 256, 16);
                wmma::mma_sync(acc[nt], af, bf, acc[nt]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int s = g * TC_VARS + warp * 2 + k;
            qb[k] = qe[k];
            qe[k] = (c + 2 <= n_chunk && s < n_batch) ? cp[k][c + 2] : qe[k];
        }
    }

    // h = sum_l S_l 256^l of the warp's two variables, one tile of 16 steps at a time (scratch in its A tiles)
    int* scr = reinterpret_cast<int*>(aw);
    const int kk = lane >> 4, col = lane & 15;
    const int s = g * TC_VARS + warp * 2 + kk;
    const int local = s < n_batch ? perm[s] : 0;
    const uint64_t P_d = s < n_batch ? (uint64_t)pow_hash_p(d_vals[start + local]) : 0ull;
    const uint8_t* x = data + (int64_t)var_rows[start + local] * row_len;
    int64_t* out = hashes + (int64_t)local * 4 * L;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        wmma::store_matrix_sync(scr, acc[nt], 16, wmma::mem_row_major);
        __syncwarp();
        uint64_t h = 0;
        #pragma unroll
        for (int l = 0; l < 8; l++) h += (uint64_t)(uint32_t)scr[(8 * kk + l) * 16 + col] << (8 * l);
        __syncwarp();
        const int t = t0 + nt * 16 + col;
        if (s < n_batch) {
            if (OUT) {
                if (t < L) {
                    const uint64_t xp = (uint64_t)x[t - t_base];
                    out[1 * (int64_t)L + t] = (int64_t)h;
                    out[3 * (int64_t)L + t] = (int64_t)(xp * P_d + h);
                } else if (t < n_t) {
                    side[(int64_t)local * tau + (t - L)] = (int64_t)h;
                }
            } else if (t < L) {
                const uint64_t xp = (uint64_t)x[t - t_base];
                const uint64_t xf = (uint64_t)x[t + tau - t_base];
                const uint64_t own = xf * (uint64_t)HASH_P + xp;
                if (own_roles) {
                    out[t] = (int64_t)own;
                    out[1 * (int64_t)L + t] = (int64_t)xp;
                }
                out[2 * (int64_t)L + t] = (int64_t)(own * P_d + h);
                out[3 * (int64_t)L + t] = (int64_t)(xp * P_d + h);
            }
        }
    }
#endif
}

// OutTE roles 0 and 2 from the past-target hashes: h_yf(t) = h(t + tau).
template <typename T>
__global__ void hg_outte_compose_kernel(const T* __restrict__ data, int64_t row_len,
                                        const int32_t* __restrict__ var_rows, const int32_t* __restrict__ d_vals,
                                        int64_t* __restrict__ hashes, const int64_t* __restrict__ side,
                                        int start, int n_batch, int L, int tau) {
    const int64_t total = (int64_t)n_batch * L;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int local = (int)(idx / L);
        const int t = (int)(idx - (int64_t)local * L);
        const uint64_t P_d = (uint64_t)pow_hash_p(d_vals[start + local]);
        const T* x = data + (int64_t)var_rows[start + local] * row_len;
        int64_t* out = hashes + (int64_t)local * 4 * L;
        const uint64_t h = (uint64_t)out[1 * (int64_t)L + t];
        const int tf = t + tau;
        const uint64_t hf = (uint64_t)(tf < L ? out[1 * (int64_t)L + tf] : side[(int64_t)local * tau + (tf - L)]);
        const uint64_t xp = (uint64_t)(int64_t)x[t];
        out[t] = (int64_t)(hf * P_d + h);
        out[2 * (int64_t)L + t] = (int64_t)((hf * (uint64_t)HASH_P + xp) * P_d + h);
    }
}

// The same roles 0 and 2 without the data (the windows of the streamed hashes of trace_run): role 3 holds
// xp P^d + h, and (h_yf P + xp) P^d + h = h_yf (P P^d) + (xp P^d + h) modulo 2^64, the same integers.
__global__ void hg_outte_compose_keys_kernel(const int32_t* __restrict__ d_vals, int64_t* __restrict__ hashes,
                                             const int64_t* __restrict__ side, int start, int n_batch, int L,
                                             int tau) {
    const int64_t total = (int64_t)n_batch * L;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int local = (int)(idx / L);
        const int t = (int)(idx - (int64_t)local * L);
        const uint64_t P_d = (uint64_t)pow_hash_p(d_vals[start + local]);
        int64_t* out = hashes + (int64_t)local * 4 * L;
        const uint64_t h = (uint64_t)out[1 * (int64_t)L + t];
        const int tf = t + tau;
        const uint64_t hf = (uint64_t)(tf < L ? out[1 * (int64_t)L + tf] : side[(int64_t)local * tau + (tf - L)]);
        out[t] = (int64_t)(hf * P_d + h);
        out[2 * (int64_t)L + t] = (int64_t)(hf * ((uint64_t)HASH_P * P_d) + (uint64_t)out[3 * (int64_t)L + t]);
    }
}

// min and max of a[j] - b[j] over the descriptors of variables start .. start + n - 1 (no temporary array)
__global__ void offset_range_kernel(const int64_t* __restrict__ a, const int64_t* __restrict__ b,
                                    const int32_t* __restrict__ offsets, int start, int n,
                                    int64_t* __restrict__ range) {
    int64_t j0 = offsets[start], j1 = offsets[start + n];
    long long lo = LLONG_MAX, hi = LLONG_MIN;
    for (int64_t j = j0 + blockIdx.x * (int64_t)blockDim.x + threadIdx.x; j < j1; j += (int64_t)gridDim.x * blockDim.x) {
        long long v = (long long)(a[j] - b[j]);
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
    }
    if (lo != LLONG_MAX) {
        atomicMin(reinterpret_cast<long long*>(range), lo);
        atomicMax(reinterpret_cast<long long*>(range + 1), hi);
    }
}

// Window of the window-major kernels: the time steps whose rows (all rows of the data) fit in L2, a power of
// two in [256, 2048] (blocks of fewer time steps cost more than the L2 misses they avoid); the hook trace_window
// overrides it.
static int hash_window(const torch::Tensor& data_flat, int T, int dev_index) {
    const char* env = tenex_hooks::get("trace_window");
    if (env && atoi(env) > 0) return atoi(env);
    int l2 = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev_index);
    int64_t rows = data_flat.numel() / std::max(T, 1);
    int64_t per_t = std::max<int64_t>(1, rows * (int64_t)data_flat.element_size());
    int64_t w = (int64_t)l2 / per_t;
    int W = 256;
    while ((int64_t)W * 2 <= w && W < 2048) W *= 2;
    return W;
}

// Legacy (non-templated, int32 only)
__global__ void poly_hash_kernel(
    const int32_t* __restrict__ data,
    const int64_t* __restrict__ col_starts,
    const int32_t* __restrict__ job_offsets,
    int64_t*       __restrict__ hashes,
    int start_job, int n_batch, int L
) {
    int local = blockIdx.x;
    if (local >= n_batch) return;
    int gj    = start_job + local;
    int d     = job_offsets[gj + 1] - job_offsets[gj];
    int cbase = job_offsets[gj];
    int64_t obase = (int64_t)local * L;
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        int64_t h = 0;
        for (int j = 0; j < d; j++)
            h = h * HASH_P + (int64_t)data[col_starts[cbase + j] + t];
        hashes[obase + t] = h;
    }
}


// ── Entropy from exact counts ───────────────────────────────────────
//
// The entropy of a segment of L keys, in bits, is H = log2(L) - (1 / L) * sum of c * log2(c) over the distinct
// keys, c the number of times a key occurs. A key that occurs once adds nothing. Every kernel adds the terms
// as integers: count_term(c) is c * log2(c) * 2^shift rounded to the nearest integer. An integer sum does not
// depend on the order of the terms or on the kernel that adds them, and two segments with the same counts
// have the same sum, so the entropies of every route are the same bits and the four-way differences of equal
// entropies are exactly 0. shift = 56 - (number of bits of L) keeps the sum below 2^61. A term is off by at
// most half a unit and by the float64 rounding of c * log2(c), so an entropy is off by less than 2^-shift bits
// (2^-35 at one million keys, 2^-25 at 2^31 keys) plus a few float64 roundings of log2(L).
// The terms and the entropies are computed in float64 with single rounded operations (no fused contraction).
__device__ __forceinline__ int count_shift(int L) { return 56 - (32 - __clz(L)); }

__device__ __noinline__ int64_t count_term(int count, int shift) {
    if (count < 2) return 0;
    const double c = (double)count;
    return __double2ll_rn(__dmul_rn(__dmul_rn(c, log2(c)), (double)(1LL << shift)));
}

// H of a segment of L keys from the sum of its count terms; exactly 0 when all keys are equal.
__device__ __noinline__ double entropy_from_sum(int64_t sum, int L, int shift) {
    if (sum >= count_term(L, shift)) return 0.0;
    const double n = (double)L;
    return __dsub_rn(log2(n), __ddiv_rn(__dmul_rn((double)sum, 1.0 / (double)(1LL << shift)), n));
}

// ── Entropy from sorted hashes ──────────────────────────────────────

__device__ __forceinline__ double sorted_entropy_seq(const int64_t* __restrict__ sorted, int64_t base, int L) {
    const int shift = count_shift(L);
    int64_t sum   = 0;
    int     count = 1;

    for (int t = 1; t < L; t++) {
        if (sorted[base + t] != sorted[base + t - 1]) {
            sum += count_term(count, shift);
            count = 1;
        } else {
            count++;
        }
    }
    sum += count_term(count, shift);
    return entropy_from_sum(sum, L, shift);
}

__global__ void sorted_entropy_kernel(
    const int64_t* __restrict__ sorted,
    double*        __restrict__ ent,
    int n_batch, int L
) {
    int job = blockIdx.x;
    if (job >= n_batch || threadIdx.x != 0) return;
    ent[job] = sorted_entropy_seq(sorted, (int64_t)job * L, L);
}

// The entropy of the sorted segments with a repeated key: the runs are found in parallel (coalesced tiles and
// a block scan), every thread adds the count terms of its runs, and the block adds the sums of its threads.
// Scratch: L int32 per segment at a stride of 2L (the run starts).
static constexpr int DUP_THREADS = 256;
__global__ void sorted_entropy_dup_kernel(
    const int64_t* __restrict__ sorted,
    const int32_t* __restrict__ runs,
    int32_t*       __restrict__ scratch,
    double*        __restrict__ ent,
    int n_batch, int L
) {
    typedef cub::BlockScan<int, DUP_THREADS> Scan;
    typedef cub::BlockReduce<long long, DUP_THREADS> Reduce;
    __shared__ typename Scan::TempStorage scan_tmp;
    __shared__ typename Reduce::TempStorage reduce_tmp;
    __shared__ int running;
    int job = blockIdx.x;
    if (job >= n_batch) return;
    int R = runs[job];
    if (R == L) return;
    const int64_t* s = sorted + (int64_t)job * L;
    int32_t* run_at = scratch + (int64_t)job * 2 * L;
    if (threadIdx.x == 0) running = 0;
    __syncthreads();
    for (int base = 0; base < L; base += DUP_THREADS) {
        int t = base + threadIdx.x;
        int flag = (t < L) && (t == 0 || s[t] != s[t - 1]);
        int pos, total;
        Scan(scan_tmp).ExclusiveSum(flag, pos, total);
        if (flag) run_at[running + pos] = t;
        __syncthreads();
        if (threadIdx.x == 0) running += total;
        __syncthreads();
    }
    const int shift = count_shift(L);
    long long mine = 0;
    for (int k = threadIdx.x; k < R; k += DUP_THREADS)
        mine += count_term((k + 1 < R ? run_at[k + 1] : L) - run_at[k], shift);
    const long long sum = Reduce(reduce_tmp).Sum(mine);
    if (threadIdx.x == 0) ent[job] = entropy_from_sum(sum, L, shift);
}

// Runs of equal keys of every sorted segment (one coalesced pass); a segment with L runs has all keys
// distinct, and its entropy is that of a sum of 0 (log2 L).
static constexpr int RUN_THREADS = 256;
__global__ void sorted_runs_kernel(
    const int64_t* __restrict__ sorted,
    const int32_t* __restrict__ repeat,
    int32_t*       __restrict__ runs,
    double*        __restrict__ ent,
    int n_batch, int L
) {
    typedef cub::BlockReduce<int, RUN_THREADS> Reduce;
    __shared__ typename Reduce::TempStorage tmp;
    int job = blockIdx.x;
    if (job >= n_batch) return;
    if (repeat != nullptr && repeat[job] != 1) {
        if (threadIdx.x == 0) {
            runs[job] = L;
            if (repeat[job] == 0) ent[job] = entropy_from_sum(0, L, count_shift(L));
        }
        return;
    }
    const int64_t* s = sorted + (int64_t)job * L;
    int mine = 0;
    for (int t = threadIdx.x; t < L; t += RUN_THREADS) mine += (t == 0 || s[t] != s[t - 1]);
    int R = Reduce(tmp).Sum(mine);
    if (threadIdx.x == 0) {
        runs[job] = R;
        if (R == L) ent[job] = entropy_from_sum(0, L, count_shift(L));
    }
}


// ── CUB segmented sort helper ───────────────────────────────────────

static void cub_segmented_sort(
    int64_t* d_keys_in, int64_t* d_keys_out,
    int n_segs, int L, cudaStream_t stream,
    torch::Device dev
) {
    int total = n_segs * L;
    auto seg_offsets = torch::arange(
        0, (int64_t)(n_segs + 1) * L, (int64_t)L,
        torch::TensorOptions().dtype(torch::kInt32).device(dev));
    const char* mode = tenex_hooks::get("trace_sort");
    bool merge = !(mode && strcmp(mode, "radix") == 0);

    size_t temp_bytes = 0;
    if (merge)
        cub::DeviceSegmentedSort::SortKeys(nullptr, temp_bytes, d_keys_in, d_keys_out, total, n_segs,
            seg_offsets.data_ptr<int32_t>(), seg_offsets.data_ptr<int32_t>() + 1, stream);
    else
        cub::DeviceSegmentedRadixSort::SortKeys(
            nullptr, temp_bytes,
            d_keys_in, d_keys_out, total, n_segs,
            seg_offsets.data_ptr<int32_t>(),
            seg_offsets.data_ptr<int32_t>() + 1,
            0, 64, stream);

    auto temp = torch::empty({(int64_t)temp_bytes},
        torch::TensorOptions().dtype(torch::kUInt8).device(dev));

    if (merge)
        cub::DeviceSegmentedSort::SortKeys(temp.data_ptr<uint8_t>(), temp_bytes, d_keys_in, d_keys_out, total,
            n_segs, seg_offsets.data_ptr<int32_t>(), seg_offsets.data_ptr<int32_t>() + 1, stream);
    else
        cub::DeviceSegmentedRadixSort::SortKeys(
            temp.data_ptr<uint8_t>(), temp_bytes,
            d_keys_in, d_keys_out, total, n_segs,
            seg_offsets.data_ptr<int32_t>(),
            seg_offsets.data_ptr<int32_t>() + 1,
            0, 64, stream);
}


// Segmented sort of the segments with a repeated key only (the others get empty ranges and are skipped).
__global__ void repeat_offsets_kernel(const int32_t* __restrict__ repeat, int32_t* __restrict__ b,
                                      int32_t* __restrict__ e, int n, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { b[i] = i * L; e[i] = i * L + (repeat[i] == 1 ? L : 0); }
}

// Entropies of sorted segments: one coalesced pass counts the runs; the segments whose keys are all distinct
// take the entropy of a sum of 0, and the others add the count terms of their runs (the hash buffer, no longer
// needed after the sort, holds the run starts).
// Exact detection of segments with a repeated key, before any sort: every key of a segment is inserted into
// an open-addressing table of 2L slots (linear probing, atomicCAS); a key found already present marks the
// segment. INT64_MIN marks an empty slot; keys equal to it are counted apart (a second one is a repeat).
// A segment without any repeat has all keys distinct, so its entropy is that of a sum of 0.
static constexpr int64_t EMPTY_KEY = INT64_MIN;

__global__ void fill_empty_kernel(int64_t* __restrict__ t, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        t[i] = EMPTY_KEY;
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

__global__ void repeat_detect_kernel(
    const int64_t* __restrict__ keys,        // n_segs x L
    int64_t*       __restrict__ tables,      // n_round x 2L
    int32_t*       __restrict__ repeat,      // n_segs: 1 when a key repeats
    int32_t*       __restrict__ sentinel,    // n_segs: count of keys equal to EMPTY_KEY
    int seg0, int n_round, int L, int blocks_per_seg
) {
    int r   = blockIdx.x / blocks_per_seg;
    int sub = blockIdx.x - r * blocks_per_seg;
    if (r >= n_round) return;
    int seg = seg0 + r;
    const int64_t* k = keys + (int64_t)seg * L;
    int64_t* tab = tables + (int64_t)r * 2 * L;
    uint64_t S = 2ULL * (uint64_t)L;
    for (int t = sub * blockDim.x + threadIdx.x; t < L; t += blocks_per_seg * blockDim.x) {
        if (*(volatile int32_t*)&repeat[seg]) return;
        int64_t key = k[t];
        if (key == EMPTY_KEY) {
            if (atomicAdd(&sentinel[seg], 1) >= 1) repeat[seg] = 1;
            continue;
        }
        uint64_t slot = __umul64hi(mix64((uint64_t)key), S);
        while (true) {
            unsigned long long prev = atomicCAS(reinterpret_cast<unsigned long long*>(tab + slot),
                                                (unsigned long long)EMPTY_KEY, (unsigned long long)key);
            if (prev == (unsigned long long)EMPTY_KEY) break;
            if (prev == (unsigned long long)key) { repeat[seg] = 1; break; }
            slot = (slot + 1 == S) ? 0 : slot + 1;
        }
    }
}

static torch::Tensor entropy_of_sorted(torch::Tensor& hashes, torch::Tensor& sorted, int n_segs, int L,
                                       cudaStream_t stream, torch::Device dev) {
    auto ent  = torch::zeros({n_segs}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    auto runs = torch::empty({n_segs}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    sorted_runs_kernel<<<n_segs, RUN_THREADS, 0, stream>>>(
        sorted.data_ptr<int64_t>(), nullptr, runs.data_ptr<int32_t>(), ent.data_ptr<double>(), n_segs, L);
    sorted_entropy_dup_kernel<<<n_segs, DUP_THREADS, 0, stream>>>(
        sorted.data_ptr<int64_t>(), runs.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(hashes.data_ptr<int64_t>()),
        ent.data_ptr<double>(), n_segs, L);
    return ent;
}



// Sort and entropy of n_segs hashed segments: repeat detection, sort of the segments with repeats only, runs
// and entropies; the segments without repeats take the entropy of a sum of 0. Memory: the sort output buffer
// (n_segs x L int64) holds the detection tables of half of the segments at a time; the CUB temporary storage
// covers only the segments with repeats.
static torch::Tensor sort_and_entropy(torch::Tensor& hashes, int n_segs, int L, cudaStream_t stream,
                                      torch::Device dev, torch::Tensor preset_repeat = torch::Tensor(),
                                      torch::Tensor preset_ent = torch::Tensor()) {
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto repeat   = preset_repeat.defined() ? preset_repeat : torch::zeros({n_segs}, i32);
    auto sentinel = torch::zeros({n_segs}, i32);
    auto sorted = torch::empty_like(hashes);
    int n_round = std::max(1, n_segs / 2);
    // the detection tables live in the sort output buffer (2L slots per segment of a round)
    torch::Tensor table_store = (2LL * n_round <= (int64_t)n_segs) ? sorted
        : torch::empty({2LL * n_round * L}, hashes.options());
    int bps = std::max(1, std::min(64, (L + 1023) / 1024));
    for (int s0 = 0; s0 < n_segs; s0 += n_round) {
        int nr = std::min(n_round, n_segs - s0);
        int64_t n_slots = (int64_t)nr * 2 * L;
        fill_empty_kernel<<<1024, 256, 0, stream>>>(table_store.data_ptr<int64_t>(), n_slots);
        repeat_detect_kernel<<<nr * bps, 256, 0, stream>>>(
            hashes.data_ptr<int64_t>(), table_store.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
            sentinel.data_ptr<int32_t>(), s0, nr, L, bps);
    }
    auto begins = torch::empty({n_segs}, i32), ends = torch::empty({n_segs}, i32);
    repeat_offsets_kernel<<<(n_segs + 255) / 256, 256, 0, stream>>>(
        repeat.data_ptr<int32_t>(), begins.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), n_segs, L);
    int n_rep = (repeat == 1).sum().item<int>();
    if (n_rep > 0) {
        size_t temp_bytes = 0;
        int64_t total = (int64_t)n_segs * L;
        cub::DeviceSegmentedSort::SortKeys(nullptr, temp_bytes, hashes.data_ptr<int64_t>(),
            sorted.data_ptr<int64_t>(), total, n_segs, begins.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), stream);
        // (the workspace of the sort of the segments with repeated keys, refused before it is made)
        tnx_pt::memory::require_blocks_room("TRACE", {std::max<int64_t>(1, (int64_t)temp_bytes)}, dev.index(),
                                            " for the sort of " + std::to_string(n_rep) + " segments of " +
                                                std::to_string(L) + " keys");
        auto temp = torch::empty({(int64_t)temp_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        cub::DeviceSegmentedSort::SortKeys(temp.data_ptr<uint8_t>(), temp_bytes, hashes.data_ptr<int64_t>(),
            sorted.data_ptr<int64_t>(), total, n_segs, begins.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), stream);
    }
    auto ent  = preset_ent.defined() ? preset_ent
        : torch::zeros({n_segs}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    auto runs = torch::empty({n_segs}, i32);
    sorted_runs_kernel<<<n_segs, RUN_THREADS, 0, stream>>>(
        sorted.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(), runs.data_ptr<int32_t>(),
        ent.data_ptr<double>(), n_segs, L);
    sorted_entropy_dup_kernel<<<n_segs, DUP_THREADS, 0, stream>>>(
        sorted.data_ptr<int64_t>(), runs.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(hashes.data_ptr<int64_t>()),
        ent.data_ptr<double>(), n_segs, L);
    return ent;
}


// ── Entropies from counted distinct keys (trace_run) ──────────────────
//
// The entropy of a segment needs the counts of the keys that occur more than once, in any order (see "Entropy
// from exact counts"). Hence:
//   1. partition: the keys of every segment into buckets by a mix of the key (a counting pass and a scatter);
//   2. buckets: every bucket into a shared-memory table, which finds the keys that occur more than once and
//      their counts (keys equal to the empty marker counted apart); a segment without any is all-distinct;
//   3. the block of a segment adds the count terms of its repeated keys.
// A segment whose repeated keys exceed the list capacity, or a bucket that overflows its table, takes the
// full sort of sort_and_entropy. Memory: the partition uses the n_segs x L buffer of the sort output; the
// lists hold the counts of L / 8 repeated keys per segment (int32).
static constexpr int CE_BUCKET_KEYS = 1024;             // mean keys per bucket
static constexpr int CE_TABLE = 2048;                   // shared-memory table slots per bucket
static constexpr int CE_THREADS = 256;
static constexpr int CE_MAX_LOG2B = 13;                 // at most 8192 buckets (L up to 8M)
static constexpr int CE_MIN_L = 64;                     // shorter segments: sort_and_entropy

// Capacity of the repeated-key list of a segment: L / 8, at least 4096, at most L / 2 - 1 (a segment has at
// most L / 2 repeated keys). The hook trace_list_cap lowers it (tests of the full-sort route).
static int ce_cap(int L) {
    int cap = std::max(1, std::min(L / 2 - 1, std::max(L / 8, 4096)));
    const char* env = tenex_hooks::get("trace_list_cap");
    if (env && atoi(env) > 0) cap = std::min(cap, atoi(env));
    return cap;
}

// bucket of a key: the top bits of a multiplicative hash (only the speed depends on it)
__device__ __forceinline__ int ce_bucket(int64_t k, int log2b) {
    return log2b == 0 ? 0 : (int)(((uint64_t)k * 0x9E3779B97F4A7C15ULL) >> (64 - log2b));
}

// 1. Partition: bucket sizes, offsets (B + 1 per segment) and the keys in bucket order.
__global__ void ce_partition_kernel(const int64_t* __restrict__ keys, int64_t* __restrict__ work,
                                    int32_t* __restrict__ bucket_off, const int32_t* __restrict__ repeat,
                                    int L, int log2b) {
    extern __shared__ int ce_sh[];
    typedef cub::BlockScan<int, CE_THREADS> Scan;
    __shared__ typename Scan::TempStorage scan_tmp;
    const int seg = blockIdx.x;
    if (repeat[seg] == 2) return;
    const int B = 1 << log2b;
    int* hist = ce_sh;
    for (int b = threadIdx.x; b < B; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const int64_t* k = keys + (int64_t)seg * L;
    // four keys per thread and step (independent loads in flight)
    const int step = 4 * CE_THREADS;
    int t0 = 0;
    for (; t0 + step <= L; t0 += step) {
        int64_t v[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) v[u] = __ldg(k + t0 + u * CE_THREADS + threadIdx.x);
        #pragma unroll
        for (int u = 0; u < 4; u++) atomicAdd(&hist[ce_bucket(v[u], log2b)], 1);
    }
    for (int t = t0 + threadIdx.x; t < L; t += CE_THREADS) atomicAdd(&hist[ce_bucket(__ldg(k + t), log2b)], 1);
    __syncthreads();
    // exclusive scan: every thread takes B / CE_THREADS consecutive buckets (at least one)
    const int per = (B + CE_THREADS - 1) / CE_THREADS;
    const int b0 = threadIdx.x * per;
    int local = 0;
    for (int b = b0; b < min(B, b0 + per); b++) local += hist[b];
    int pos, total;
    Scan(scan_tmp).ExclusiveSum(local, pos, total);
    __syncthreads();
    int32_t* off = bucket_off + (int64_t)seg * (B + 1);
    for (int b = b0; b < min(B, b0 + per); b++) {
        const int c = hist[b];
        hist[b] = pos;
        off[b] = pos;
        pos += c;
    }
    if (threadIdx.x == 0) off[B] = L;
    __syncthreads();
    int64_t* w = work + (int64_t)seg * L;
    for (t0 = 0; t0 + step <= L; t0 += step) {
        int64_t v[4];
        int p[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) v[u] = __ldg(k + t0 + u * CE_THREADS + threadIdx.x);
        #pragma unroll
        for (int u = 0; u < 4; u++) p[u] = atomicAdd(&hist[ce_bucket(v[u], log2b)], 1);
        #pragma unroll
        for (int u = 0; u < 4; u++) w[p[u]] = v[u];
    }
    for (int t = t0 + threadIdx.x; t < L; t += CE_THREADS) {
        const int64_t key = __ldg(k + t);
        w[atomicAdd(&hist[ce_bucket(key, log2b)], 1)] = key;
    }
}

// 2. Buckets: the keys of one bucket in a shared-memory table; the counts of the keys found more than once are
// appended to the list of their segment. Marks: rep[seg] = 1 (a repeated key), over[seg] = 1 (full table or
// list).
__global__ void ce_bucket_kernel(const int64_t* __restrict__ work, const int32_t* __restrict__ bucket_off,
                                 const int32_t* __restrict__ repeat, int L, int log2b,
                                 int32_t* __restrict__ special, int32_t* __restrict__ rep,
                                 int32_t* __restrict__ over, int32_t* __restrict__ list_cnt,
                                 int32_t* __restrict__ list_len, int cap) {
    __shared__ unsigned long long tk[CE_TABLE];
    __shared__ int tc[CE_TABLE];
    __shared__ int any_dup, full;
    const int B = 1 << log2b;
    const int seg = blockIdx.x >> log2b;
    const int b = blockIdx.x & (B - 1);
    if (repeat[seg] == 2) return;
    for (int i = threadIdx.x; i < CE_TABLE; i += blockDim.x) { tk[i] = (unsigned long long)EMPTY_KEY; tc[i] = 0; }
    if (threadIdx.x == 0) { any_dup = 0; full = 0; }
    __syncthreads();
    const int32_t* off = bucket_off + (int64_t)seg * (B + 1);
    const int64_t* w = work + (int64_t)seg * L;
    const int beg = off[b], end = off[b + 1];
    for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t key = w[i];
        if (key == EMPTY_KEY) { atomicAdd(&special[seg], 1); continue; }
        unsigned slot = (unsigned)mix64((uint64_t)key) & (CE_TABLE - 1);
        int probes = 0;
        while (true) {
            const unsigned long long prev = atomicCAS(&tk[slot], (unsigned long long)EMPTY_KEY,
                                                      (unsigned long long)key);
            if (prev == (unsigned long long)EMPTY_KEY) break;
            if (prev == (unsigned long long)key) { atomicAdd(&tc[slot], 1); any_dup = 1; break; }
            slot = (slot + 1) & (CE_TABLE - 1);
            if (++probes == CE_TABLE) { full = 1; break; }
        }
    }
    __syncthreads();
    if (full) {
        if (threadIdx.x == 0) over[seg] = 1;
        return;
    }
    if (!any_dup) return;
    if (threadIdx.x == 0) rep[seg] = 1;
    for (int i = threadIdx.x; i < CE_TABLE; i += blockDim.x) {
        const int c = tc[i];
        if (c > 0) {
            const int pos = atomicAdd(&list_len[seg], 1);
            if (pos < cap) list_cnt[(int64_t)seg * cap + pos] = c + 1;
            else over[seg] = 1;
        }
    }
}

// Keys equal to the empty marker: a repeated key when there are several; and the kind of every segment:
// 0 all distinct, 1 counted, 3 full sort, 2 preset.
__global__ void ce_finish_kernel(const int32_t* __restrict__ repeat, const int32_t* __restrict__ special,
                                 int32_t* __restrict__ rep, int32_t* __restrict__ over,
                                 int32_t* __restrict__ list_cnt, int32_t* __restrict__ list_len, int cap,
                                 int32_t* __restrict__ kind, int n_segs) {
    const int seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= n_segs) return;
    if (repeat[seg] == 2) { kind[seg] = 2; return; }
    if (special[seg] >= 2 && !over[seg]) {
        const int pos = list_len[seg]++;
        if (pos < cap) list_cnt[(int64_t)seg * cap + pos] = special[seg];
        else over[seg] = 1;
        rep[seg] = 1;
    }
    if (over[seg]) { kind[seg] = 3; return; }
    kind[seg] = rep[seg] ? 1 : 0;
}

// 3. The entropy of a counted segment: the count terms of its repeated keys, added by the block.
__global__ void ce_entropy_kernel(const int32_t* __restrict__ kind, const int32_t* __restrict__ list_cnt,
                                  const int32_t* __restrict__ list_len, double* __restrict__ ent, int cap, int L) {
    typedef cub::BlockReduce<long long, CE_THREADS> Reduce;
    __shared__ typename Reduce::TempStorage tmp;
    const int seg = blockIdx.x;
    if (kind[seg] != 1) return;
    const int r = list_len[seg];
    const int32_t* c = list_cnt + (int64_t)seg * cap;
    const int shift = count_shift(L);
    long long mine = 0;
    for (int i = threadIdx.x; i < r; i += CE_THREADS) mine += count_term(c[i], shift);
    const long long sum = Reduce(tmp).Sum(mine);
    if (threadIdx.x == 0) ent[seg] = entropy_from_sum(sum, L, shift);
}

// The full sort for the segments with repeat == 1 (the others keep their entropies when repeat == 2): sorted
// into work, runs, entropies from the runs (as sort_and_entropy after its detection).
static void full_sort_entropy(torch::Tensor& hashes, torch::Tensor& work, torch::Tensor& repeat, torch::Tensor& ent,
                              int n_segs, int L, cudaStream_t stream, torch::Device dev) {
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    size_t temp_bytes = 0;
    int64_t total = (int64_t)n_segs * L;
    cub::DeviceSegmentedSort::SortKeys(nullptr, temp_bytes, hashes.data_ptr<int64_t>(), work.data_ptr<int64_t>(),
        total, n_segs, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), stream);
    // (the begins, ends, workspace and runs of the full sort, refused before any of them is made)
    tnx_pt::memory::require_blocks_room(
        "TRACE", {4 * (int64_t)n_segs, 4 * (int64_t)n_segs, std::max<int64_t>(1, (int64_t)temp_bytes), 4 * (int64_t)n_segs},
        dev.index(), " for the full sort of the segments of " + std::to_string(L) + " keys");
    auto begins = torch::empty({n_segs}, i32), ends = torch::empty({n_segs}, i32);
    repeat_offsets_kernel<<<(n_segs + 255) / 256, 256, 0, stream>>>(
        repeat.data_ptr<int32_t>(), begins.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), n_segs, L);
    cub::DeviceSegmentedSort::SortKeys(nullptr, temp_bytes, hashes.data_ptr<int64_t>(), work.data_ptr<int64_t>(),
        total, n_segs, begins.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), stream);
    auto temp = torch::empty({(int64_t)temp_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    cub::DeviceSegmentedSort::SortKeys(temp.data_ptr<uint8_t>(), temp_bytes, hashes.data_ptr<int64_t>(),
        work.data_ptr<int64_t>(), total, n_segs, begins.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), stream);
    auto runs = torch::empty({n_segs}, i32);
    sorted_runs_kernel<<<n_segs, RUN_THREADS, 0, stream>>>(
        work.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(), runs.data_ptr<int32_t>(),
        ent.data_ptr<double>(), n_segs, L);
    sorted_entropy_dup_kernel<<<n_segs, DUP_THREADS, 0, stream>>>(
        work.data_ptr<int64_t>(), runs.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(hashes.data_ptr<int64_t>()),
        ent.data_ptr<double>(), n_segs, L);
}

__global__ void ce_all_distinct_kernel(const int32_t* __restrict__ kind, double* __restrict__ ent,
                                       int32_t* __restrict__ fallback, int n_segs, int L) {
    const int seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= n_segs) return;
    const int k = kind[seg];
    if (k == 0) ent[seg] = entropy_from_sum(0, L, count_shift(L));
    fallback[seg] = k == 3 ? 1 : 2;
}

// Entropies of n_segs segments of L keys by counting (above), float64; preset_repeat == 2 marks segments whose
// entropies are preset in preset_ent. Same values as sort_and_entropy.
static torch::Tensor count_and_entropy(torch::Tensor& hashes, int n_segs, int L, cudaStream_t stream,
                                       torch::Device dev, torch::Tensor preset_repeat = torch::Tensor(),
                                       torch::Tensor preset_ent = torch::Tensor()) {
    int log2b = 0;
    while ((int64_t)(1 << log2b) * CE_BUCKET_KEYS < (int64_t)L) log2b++;
    const char* mode = tenex_hooks::get("trace_entropy");
    if (log2b > CE_MAX_LOG2B || L < CE_MIN_L || (mode && strcmp(mode, "sort") == 0))
        return sort_and_entropy(hashes, n_segs, L, stream, dev, preset_repeat, preset_ent);
    const int B = 1 << log2b;
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto repeat = preset_repeat.defined() ? preset_repeat : torch::zeros({n_segs}, i32);
    auto ent = preset_ent.defined() ? preset_ent
        : torch::zeros({n_segs}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    const int cap = ce_cap(L);
    auto work = torch::empty_like(hashes);
    auto bucket_off = torch::empty({(int64_t)n_segs * (B + 1)}, i32);
    // per segment: special, rep, over, list_len, kind
    auto flags = torch::zeros({5, (int64_t)n_segs}, i32);
    int32_t* special = flags[0].data_ptr<int32_t>();
    int32_t* rep = flags[1].data_ptr<int32_t>();
    int32_t* over = flags[2].data_ptr<int32_t>();
    int32_t* list_len = flags[3].data_ptr<int32_t>();
    int32_t* kind = flags[4].data_ptr<int32_t>();
    auto list_cnt = torch::empty({(int64_t)n_segs * cap}, i32);

    ce_partition_kernel<<<n_segs, CE_THREADS, (size_t)B * sizeof(int), stream>>>(
        hashes.data_ptr<int64_t>(), work.data_ptr<int64_t>(), bucket_off.data_ptr<int32_t>(),
        repeat.data_ptr<int32_t>(), L, log2b);
    TORCH_CHECK((int64_t)n_segs * B < (int64_t)INT32_MAX, "TRACE bucket grid too large");
    ce_bucket_kernel<<<n_segs * B, CE_THREADS, 0, stream>>>(
        work.data_ptr<int64_t>(), bucket_off.data_ptr<int32_t>(), repeat.data_ptr<int32_t>(), L, log2b,
        special, rep, over, list_cnt.data_ptr<int32_t>(), list_len, cap);
    ce_finish_kernel<<<(n_segs + 255) / 256, 256, 0, stream>>>(
        repeat.data_ptr<int32_t>(), special, rep, over, list_cnt.data_ptr<int32_t>(), list_len, cap, kind, n_segs);
    // kinds: counted segments and full-sort segments
    auto kinds = torch::stack({(flags[4] == 1).sum(), (flags[4] == 3).sum()}).cpu();
    const int64_t n_counted = kinds[0].item<int64_t>(), n_full = kinds[1].item<int64_t>();

    auto fallback = torch::empty({n_segs}, i32);
    ce_all_distinct_kernel<<<(n_segs + 255) / 256, 256, 0, stream>>>(kind, ent.data_ptr<double>(),
                                                                     fallback.data_ptr<int32_t>(), n_segs, L);
    if (n_counted > 0)
        ce_entropy_kernel<<<n_segs, CE_THREADS, 0, stream>>>(kind, list_cnt.data_ptr<int32_t>(), list_len,
                                                             ent.data_ptr<double>(), cap, L);
    if (n_full > 0) full_sort_entropy(hashes, work, fallback, ent, n_segs, L, stream, dev);
    return ent;
}

// InTE roles 0 and 1 (the variable's own (future, past) state and its past state) from a shared-memory
// histogram, when every value lies in [0, V): the occupied cells of the V x V table and of its V column sums
// are the distinct keys xf * P + xp and xp with their counts, so the entropies are those of the sorted
// segments. Sets repeat = 2 for both segments.
template <typename T>
__global__ void inte_own_states_kernel(
    const T*       __restrict__ data,
    const int64_t* __restrict__ xf_starts,
    const int64_t* __restrict__ xp_starts,
    int32_t*       __restrict__ repeat,
    double*        __restrict__ ent,
    int start_gene, int n_batch, int L, int V
) {
    extern __shared__ int hist[];                 // V*V joint counts, then V past counts
    __shared__ unsigned long long sums[2];        // count terms of the joint states and of the past states
    int local = blockIdx.x;
    int g = start_gene + local;
    int VV = V * V;
    for (int i = threadIdx.x; i < VV + V; i += blockDim.x) hist[i] = 0;
    if (threadIdx.x == 0) { sums[0] = 0; sums[1] = 0; }
    __syncthreads();
    int64_t fb = xf_starts[g], pb = xp_starts[g];
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        int a = (int)data[fb + t], b = (int)data[pb + t];
        atomicAdd(&hist[a * V + b], 1);
        atomicAdd(&hist[VV + b], 1);
    }
    __syncthreads();
    const int shift = count_shift(L);
    unsigned long long joint = 0, past = 0;
    for (int i = threadIdx.x; i < VV; i += blockDim.x) joint += (unsigned long long)count_term(hist[i], shift);
    for (int b = threadIdx.x; b < V; b += blockDim.x) past += (unsigned long long)count_term(hist[VV + b], shift);
    if (joint) atomicAdd(&sums[0], joint);
    if (past) atomicAdd(&sums[1], past);
    __syncthreads();
    if (threadIdx.x == 0) {
        ent[local * 4 + 0] = entropy_from_sum((int64_t)sums[0], L, shift);
        repeat[local * 4 + 0] = 2;
        ent[local * 4 + 1] = entropy_from_sum((int64_t)sums[1], L, shift);
        repeat[local * 4 + 1] = 2;
    }
}

// ── Dtype-dispatching macro ─────────────────────────────────────────

#define DISPATCH_DATA_DTYPE(data_flat, KERNEL, ...)                       \
    do {                                                                  \
        if (data_flat.scalar_type() == torch::kUInt8) {                   \
            KERNEL<uint8_t><<<__VA_ARGS__>>>;                             \
        } else if (data_flat.scalar_type() == torch::kInt16) {            \
            KERNEL<int16_t><<<__VA_ARGS__>>>;                             \
        } else {                                                          \
            KERNEL<int32_t><<<__VA_ARGS__>>>;                             \
        }                                                                 \
    } while (0)


// ── Descriptor checks of the launchers ──────────────────────────────
//
// A launcher reads data[s + t], t in [0, L), for every start s in the lists of its variables. A start outside
// [0, numel - L], a list outside its array or a list length that differs from the offsets would read outside
// the arrays, so every launcher checks the descriptors of its batch first: the sizes on the host and the
// values on the device (one flag word is read back).

// Sets bit 0 of flag when a list of variables start .. start + n - 1 lies outside [0, n_list) or its length
// differs from d_vals, and bit 1 when a start lies outside [0, last_start]. d_vals, list_b, own_a and own_b
// may be null.
__global__ void descriptor_check_kernel(
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ d_vals,
    const int64_t* __restrict__ list_a, const int64_t* __restrict__ list_b, int64_t n_list,
    const int64_t* __restrict__ own_a, const int64_t* __restrict__ own_b,
    int start, int n, int64_t last_start, int32_t* __restrict__ flag
) {
    int bad = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t g = (int64_t)start + i;
        const int64_t j0 = offsets[g], j1 = offsets[g + 1];
        if (j0 < 0 || j1 < j0 || j1 > n_list || (d_vals && (int64_t)d_vals[g] != j1 - j0)) {
            bad |= 1;
            continue;
        }
        for (int64_t j = j0; j < j1; j++) {
            if (list_a[j] < 0 || list_a[j] > last_start) bad |= 2;
            if (list_b && (list_b[j] < 0 || list_b[j] > last_start)) bad |= 2;
        }
        if (own_a && (own_a[g] < 0 || own_a[g] > last_start)) bad |= 2;
        if (own_b && (own_b[g] < 0 || own_b[g] > last_start)) bad |= 2;
    }
    if (bad) atomicOr(flag, bad);
}

// Raises when the launcher `name` would read outside data_flat or outside a descriptor array for variables
// start .. start + n_batch - 1. offsets holds one more entry than the variables (list j of a variable g is
// offsets[g] .. offsets[g + 1] - 1 of list_a and list_b); own_a and own_b hold one start for each variable.
static void check_descriptors(
    const char* name, const torch::Tensor& data_flat, bool int32_data, const torch::Tensor& offsets,
    const torch::Tensor* d_vals, const torch::Tensor& list_a, const torch::Tensor* list_b,
    const torch::Tensor* own_a, const torch::Tensor* own_b, int start, int n_batch, int L
) {
    const auto data_type = data_flat.scalar_type();
    TORCH_CHECK(data_flat.is_cuda() && data_flat.is_contiguous() &&
                (data_type == torch::kInt32 ||
                 (!int32_data && (data_type == torch::kUInt8 || data_type == torch::kInt16))),
                name, ": data_flat must be a contiguous CUDA tensor of ",
                int32_data ? "int32" : "uint8, int16 or int32", " values");
    const auto dev = data_flat.device();
    auto index_array = [&](const torch::Tensor* t, torch::ScalarType type) {
        return !t || (t->device() == dev && t->scalar_type() == type && t->is_contiguous());
    };
    TORCH_CHECK(index_array(&offsets, torch::kInt32) && index_array(d_vals, torch::kInt32) &&
                index_array(&list_a, torch::kInt64) && index_array(list_b, torch::kInt64) &&
                index_array(own_a, torch::kInt64) && index_array(own_b, torch::kInt64),
                name, ": the descriptor arrays must be contiguous tensors on the device of data_flat, int32 "
                "for the offsets and the list lengths and int64 for the starts");
    TORCH_CHECK(start >= 0 && n_batch >= 1, name, ": the batch must start at variable 0 or above and hold at "
                "least one variable; got start ", start, " and ", n_batch, " variables");
    TORCH_CHECK(L >= 1 && (int64_t)L <= data_flat.numel(), name, ": L must lie in [1, number of values of "
                "data_flat]; got L = ", L, " and ", data_flat.numel(), " values");
    const int64_t end = (int64_t)start + n_batch;
    TORCH_CHECK(offsets.numel() > end && (!d_vals || d_vals->numel() >= end) &&
                (!own_a || own_a->numel() >= end) && (!own_b || own_b->numel() >= end),
                name, ": variables ", start, " to ", end - 1, " lie outside the descriptor arrays (the "
                "offsets hold one more entry than the variables)");
    const int64_t n_list = list_b ? std::min(list_a.numel(), list_b->numel()) : list_a.numel();
    const c10::cuda::CUDAGuard device_guard(dev);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto flag = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    const int threads = 256;
    const int blocks = (int)std::min<int64_t>(((int64_t)n_batch + threads - 1) / threads, 1024);
    descriptor_check_kernel<<<blocks, threads, 0, stream>>>(
        offsets.data_ptr<int32_t>(), d_vals ? d_vals->data_ptr<int32_t>() : nullptr,
        list_a.data_ptr<int64_t>(), list_b ? list_b->data_ptr<int64_t>() : nullptr, n_list,
        own_a ? own_a->data_ptr<int64_t>() : nullptr, own_b ? own_b->data_ptr<int64_t>() : nullptr,
        start, n_batch, data_flat.numel() - L, flag.data_ptr<int32_t>());
    const int bad = flag.item<int>();
    TORCH_CHECK(!(bad & 1), name, ": a descriptor list of variables ", start, " to ", end - 1,
                " lies outside its array or its length differs from the offsets");
    TORCH_CHECK(!(bad & 2), name, ": a descriptor start lies outside [0, number of values - L] of data_flat (",
                data_flat.numel(), " values, L = ", L, ")");
}


// ── Fused OutTE 4-way launch (int16/int32 adaptive) ─────────────────

torch::Tensor fused_outte_4way_launch(
    torch::Tensor data_flat,
    torch::Tensor yf_starts,
    torch::Tensor yp_starts,
    torch::Tensor xp_starts,
    torch::Tensor d_vals,
    torch::Tensor d_offsets,
    int start_gene, int n_batch, int L
) {
    check_descriptors("fused_outte_4way_launch", data_flat, false, d_offsets, &d_vals, yf_starts, &yp_starts,
                      &xp_starts, nullptr, start_gene, n_batch, L);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto dev = data_flat.device();
    int n_segs = n_batch * 4;

    auto hashes = torch::empty({n_segs, L},
        torch::TensorOptions().dtype(torch::kInt64).device(dev));

    // The window-major kernel needs yf_starts = yp_starts + tau with one tau for every target (as the TRACE
    // descriptors are built); otherwise the original kernel runs.
    int tau = -1;
    if (yf_starts.numel() > 0 && yf_starts.numel() == yp_starts.numel()) {
        auto range = torch::tensor({INT64_MAX, INT64_MIN},
            torch::TensorOptions().dtype(torch::kInt64)).to(dev);
        offset_range_kernel<<<256, 256, 0, stream>>>(yf_starts.data_ptr<int64_t>(), yp_starts.data_ptr<int64_t>(),
            d_offsets.data_ptr<int32_t>(), start_gene, n_batch, range.data_ptr<int64_t>());
        auto r = range.cpu();
        int64_t lo = r[0].item<int64_t>(), hi = r[1].item<int64_t>();
        if (lo == hi && lo >= 0 && lo < L) tau = (int)lo;
    }
    int W = 0;
    if (tau >= 0) {
        // A block of the window-major kernel keeps W + tau hashes in its shared memory (48 KB): a lag or a window
        // that does not fit there takes the original kernel, which writes the same hashes.
        W = hash_window(data_flat, L + tau, dev.index());
        if ((int64_t)W + tau > (int64_t)(48 * 1024 / sizeof(int64_t))) tau = -1;
    }
    if (tau >= 0) {
        int64_t n_win = (L + W - 1) / W;
        TORCH_CHECK(n_win * (int64_t)n_batch < (int64_t)INT32_MAX, "TRACE hash grid too large");
        int threads = std::min(W, 256);
        size_t smem = (size_t)(W + tau) * sizeof(int64_t);
        if (data_flat.scalar_type() == torch::kUInt8) {
            outte_4way_hash_win_kernel<uint8_t><<<(int)(n_win * n_batch), threads, smem, stream>>>(
                data_flat.data_ptr<uint8_t>(), yp_starts.data_ptr<int64_t>(), xp_starts.data_ptr<int64_t>(),
                d_vals.data_ptr<int32_t>(), d_offsets.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                start_gene, n_batch, L, tau, W);
        } else if (data_flat.scalar_type() == torch::kInt16) {
            outte_4way_hash_win_kernel<int16_t><<<(int)(n_win * n_batch), threads, smem, stream>>>(
                data_flat.data_ptr<int16_t>(), yp_starts.data_ptr<int64_t>(), xp_starts.data_ptr<int64_t>(),
                d_vals.data_ptr<int32_t>(), d_offsets.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                start_gene, n_batch, L, tau, W);
        } else {
            outte_4way_hash_win_kernel<int32_t><<<(int)(n_win * n_batch), threads, smem, stream>>>(
                data_flat.data_ptr<int32_t>(), yp_starts.data_ptr<int64_t>(), xp_starts.data_ptr<int64_t>(),
                d_vals.data_ptr<int32_t>(), d_offsets.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                start_gene, n_batch, L, tau, W);
        }
    } else if (data_flat.scalar_type() == torch::kUInt8) {
        outte_4way_hash_kernel<uint8_t><<<n_batch, 256, 0, stream>>>(
            data_flat.data_ptr<uint8_t>(),
            yf_starts.data_ptr<int64_t>(),
            yp_starts.data_ptr<int64_t>(),
            xp_starts.data_ptr<int64_t>(),
            d_vals.data_ptr<int32_t>(),
            d_offsets.data_ptr<int32_t>(),
            hashes.data_ptr<int64_t>(),
            start_gene, n_batch, L);
    } else if (data_flat.scalar_type() == torch::kInt16) {
        outte_4way_hash_kernel<int16_t><<<n_batch, 256, 0, stream>>>(
            data_flat.data_ptr<int16_t>(),
            yf_starts.data_ptr<int64_t>(),
            yp_starts.data_ptr<int64_t>(),
            xp_starts.data_ptr<int64_t>(),
            d_vals.data_ptr<int32_t>(),
            d_offsets.data_ptr<int32_t>(),
            hashes.data_ptr<int64_t>(),
            start_gene, n_batch, L);
    } else {
        outte_4way_hash_kernel<int32_t><<<n_batch, 256, 0, stream>>>(
            data_flat.data_ptr<int32_t>(),
            yf_starts.data_ptr<int64_t>(),
            yp_starts.data_ptr<int64_t>(),
            xp_starts.data_ptr<int64_t>(),
            d_vals.data_ptr<int32_t>(),
            d_offsets.data_ptr<int32_t>(),
            hashes.data_ptr<int64_t>(),
            start_gene, n_batch, L);
    }

    return count_and_entropy(hashes, n_segs, L, stream, dev);
}


// ── Fused InTE 4-way launch (int16/int32 adaptive) ──────────────────

torch::Tensor fused_inte_4way_launch(
    torch::Tensor data_flat,
    torch::Tensor yp_starts,
    torch::Tensor xf_starts,
    torch::Tensor xp_starts,
    torch::Tensor d_vals,
    torch::Tensor d_offsets,
    int start_gene, int n_batch, int L
) {
    check_descriptors("fused_inte_4way_launch", data_flat, false, d_offsets, &d_vals, yp_starts, nullptr,
                      &xf_starts, &xp_starts, start_gene, n_batch, L);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto dev = data_flat.device();
    int n_segs = n_batch * 4;

    auto hashes = torch::empty({n_segs, L},
        torch::TensorOptions().dtype(torch::kInt64).device(dev));

    // The time steps of a row: xf_starts = xp_starts + tau for the TRACE descriptors (any tau works here).
    int T = L;
    if (xf_starts.numel() > 0) {
        int64_t tau = (xf_starts.narrow(0, start_gene, 1) - xp_starts.narrow(0, start_gene, 1)).item<int64_t>();
        T = L + (int)std::max<int64_t>(tau, 0);
    }
    int W = hash_window(data_flat, T, dev.index());
    int64_t n_win = (L + W - 1) / W;
    TORCH_CHECK(n_win * (int64_t)n_batch < (int64_t)INT32_MAX, "TRACE hash grid too large");
    int threads = std::min(W, 256);
    if (data_flat.scalar_type() == torch::kUInt8) {
        inte_4way_hash_win_kernel<uint8_t><<<(int)(n_win * n_batch), threads, 0, stream>>>(
            data_flat.data_ptr<uint8_t>(), yp_starts.data_ptr<int64_t>(), xf_starts.data_ptr<int64_t>(),
            xp_starts.data_ptr<int64_t>(), d_vals.data_ptr<int32_t>(), d_offsets.data_ptr<int32_t>(),
            hashes.data_ptr<int64_t>(), start_gene, n_batch, L, W);
    } else if (data_flat.scalar_type() == torch::kInt16) {
        inte_4way_hash_win_kernel<int16_t><<<(int)(n_win * n_batch), threads, 0, stream>>>(
            data_flat.data_ptr<int16_t>(), yp_starts.data_ptr<int64_t>(), xf_starts.data_ptr<int64_t>(),
            xp_starts.data_ptr<int64_t>(), d_vals.data_ptr<int32_t>(), d_offsets.data_ptr<int32_t>(),
            hashes.data_ptr<int64_t>(), start_gene, n_batch, L, W);
    } else {
        inte_4way_hash_win_kernel<int32_t><<<(int)(n_win * n_batch), threads, 0, stream>>>(
            data_flat.data_ptr<int32_t>(), yp_starts.data_ptr<int64_t>(), xf_starts.data_ptr<int64_t>(),
            xp_starts.data_ptr<int64_t>(), d_vals.data_ptr<int32_t>(), d_offsets.data_ptr<int32_t>(),
            hashes.data_ptr<int64_t>(), start_gene, n_batch, L, W);
    }

    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto repeat = torch::zeros({n_segs}, i32);
    auto ent = torch::zeros({n_segs}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    auto mm = torch::aminmax(data_flat);
    int64_t vmin = std::get<0>(mm).item<int64_t>(), vmax = std::get<1>(mm).item<int64_t>();
    int V = (int)std::min<int64_t>(vmax + 1, INT32_MAX);
    size_t hsmem = (size_t)(V * (int64_t)V + V) * sizeof(int);
    if (vmin >= 0 && vmax < 4096 && hsmem <= 48 * 1024) {
        if (data_flat.scalar_type() == torch::kUInt8)
            inte_own_states_kernel<uint8_t><<<n_batch, 256, hsmem, stream>>>(data_flat.data_ptr<uint8_t>(),
                xf_starts.data_ptr<int64_t>(), xp_starts.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
                ent.data_ptr<double>(), start_gene, n_batch, L, V);
        else if (data_flat.scalar_type() == torch::kInt16)
            inte_own_states_kernel<int16_t><<<n_batch, 256, hsmem, stream>>>(data_flat.data_ptr<int16_t>(),
                xf_starts.data_ptr<int64_t>(), xp_starts.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
                ent.data_ptr<double>(), start_gene, n_batch, L, V);
        else
            inte_own_states_kernel<int32_t><<<n_batch, 256, hsmem, stream>>>(data_flat.data_ptr<int32_t>(),
                xf_starts.data_ptr<int64_t>(), xp_starts.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
                ent.data_ptr<double>(), start_gene, n_batch, L, V);
    }
    return count_and_entropy(hashes, n_segs, L, stream, dev, repeat, ent);
}


// ── Legacy launchers (int32 only, kept for compatibility) ───────────

torch::Tensor fused_hash_sort_entropy_launch(
    torch::Tensor data_flat,
    torch::Tensor col_starts,
    torch::Tensor job_offsets,
    int start_job, int n_batch, int L
) {
    check_descriptors("fused_hash_sort_entropy_launch", data_flat, true, job_offsets, nullptr, col_starts,
                      nullptr, nullptr, nullptr, start_job, n_batch, L);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto dev = data_flat.device();

    auto hashes = torch::empty({n_batch, L},
        data_flat.options().dtype(torch::kInt64));
    poly_hash_kernel<<<n_batch, 256, 0, stream>>>(
        data_flat.data_ptr<int32_t>(),
        col_starts.data_ptr<int64_t>(),
        job_offsets.data_ptr<int32_t>(),
        hashes.data_ptr<int64_t>(),
        start_job, n_batch, L);

    auto sorted = torch::empty_like(hashes);
    cub_segmented_sort(
        hashes.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(),
        n_batch, L, stream, dev);

    auto ent = torch::zeros({n_batch},
        data_flat.options().dtype(torch::kFloat64));
    sorted_entropy_kernel<<<n_batch, 1, 0, stream>>>(
        sorted.data_ptr<int64_t>(), ent.data_ptr<double>(), n_batch, L);
    return ent;
}

torch::Tensor poly_hash_launch(
    torch::Tensor data_flat, torch::Tensor col_starts,
    torch::Tensor job_offsets, int start_job, int n_batch, int L
) {
    check_descriptors("poly_hash_launch", data_flat, true, job_offsets, nullptr, col_starts, nullptr, nullptr,
                      nullptr, start_job, n_batch, L);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    auto hashes = torch::empty({n_batch, L},
        data_flat.options().dtype(torch::kInt64));
    poly_hash_kernel<<<n_batch, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        data_flat.data_ptr<int32_t>(),
        col_starts.data_ptr<int64_t>(),
        job_offsets.data_ptr<int32_t>(),
        hashes.data_ptr<int64_t>(),
        start_job, n_batch, L);
    return hashes;
}

torch::Tensor sorted_entropy_launch(
    torch::Tensor sorted_hashes, int n_batch, int L
) {
    TORCH_CHECK(sorted_hashes.is_cuda() && sorted_hashes.scalar_type() == torch::kInt64 &&
                sorted_hashes.is_contiguous(), "sorted_entropy_launch: sorted_hashes must be a contiguous int64 "
                "CUDA tensor");
    TORCH_CHECK(n_batch >= 1 && L >= 1 && (int64_t)n_batch * L <= sorted_hashes.numel(),
                "sorted_entropy_launch: sorted_hashes must hold n_batch segments of L keys; got ",
                sorted_hashes.numel(), " keys for ", n_batch, " segments of ", L);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(sorted_hashes.device());
    auto ent = torch::zeros({n_batch},
        sorted_hashes.options().dtype(torch::kFloat64));
    sorted_entropy_kernel<<<n_batch, 1, 0, c10::cuda::getCurrentCUDAStream()>>>(
        sorted_hashes.data_ptr<int64_t>(),
        ent.data_ptr<double>(), n_batch, L);
    return ent;
}

// ── Joint states with the same key (the check of the keys) ────────────
//
// The key of a joint state folds its columns as h = h * P + value modulo 2^64, as every hash kernel above does, and
// two distinct states can share a key. state_keys_launch gives the keys of the states of a list of column sets
// (segment b: the columns starts[offsets[b] .. offsets[b + 1]), value(t) = data[start + t]), and
// state_collisions_launch flags a segment in which two samples with the same key (adjacent in the key order of
// the segment) hold different states. Neither changes a value: a flagged segment gets its entropy from the states
// themselves (tenex/inference/trace.py). state_check_launch gives those flags in one call whose device memory
// state_check_bytes gives beforehand.
template <typename T>
__global__ void state_keys_kernel(const T* __restrict__ data, const int64_t* __restrict__ starts,
                                  const int64_t* __restrict__ offsets, int64_t* __restrict__ keys, int L) {
    const int64_t b = blockIdx.x;
    const int64_t c0 = offsets[b], c1 = offsets[b + 1];
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        uint64_t h = 0;
        for (int64_t c = c0; c < c1; ++c)
            h = h * (uint64_t)HASH_P + (uint64_t)(int64_t)data[starts[c] + t];
        keys[b * L + t] = (int64_t)h;
    }
}

template <typename T, typename I = int64_t>
__global__ void state_collisions_kernel(const T* __restrict__ data, const int64_t* __restrict__ starts,
                                        const int64_t* __restrict__ offsets, const int64_t* __restrict__ sorted,
                                        const I* __restrict__ order, int32_t* __restrict__ flags,
                                        int64_t total, int L) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        if (i % L == 0 || sorted[i] != sorted[i - 1]) continue;
        const int64_t b = i / L;
        const int64_t a = order[i - 1], c = order[i];
        for (int64_t k = offsets[b]; k < offsets[b + 1]; ++k)
            if (data[starts[k] + a] != data[starts[k] + c]) {
                flags[b] = 1;
                break;
            }
    }
}

// The checks of the two launchers: the columns of every segment lie inside data_flat for the L time points.
static void check_state_columns(const char* name, const torch::Tensor& data_flat, const torch::Tensor& starts,
                                const torch::Tensor& offsets, int64_t L) {
    const auto type = data_flat.scalar_type();
    TORCH_CHECK(data_flat.is_cuda() && data_flat.dim() == 1 && data_flat.is_contiguous() &&
                (type == torch::kUInt8 || type == torch::kInt16 || type == torch::kInt32 || type == torch::kInt64),
                name, ": data_flat must be a contiguous 1-D CUDA tensor of uint8, int16, int32 or int64 values");
    for (const torch::Tensor* t : {&starts, &offsets})
        TORCH_CHECK(t->is_cuda() && t->device() == data_flat.device() && t->scalar_type() == torch::kInt64 &&
                    t->dim() == 1 && t->is_contiguous(),
                    name, ": starts and offsets must be contiguous 1-D int64 tensors on the device of data_flat");
    TORCH_CHECK(L >= 1 && L <= INT_MAX, name, ": L must be in [1, 2^31 - 1]; got ", L);
    TORCH_CHECK(offsets.numel() >= 2, name, ": offsets must hold at least one segment");
    const auto bounds = offsets.cpu();
    const int64_t* o = bounds.data_ptr<int64_t>();
    TORCH_CHECK(o[0] == 0 && o[offsets.numel() - 1] == starts.numel(), name,
                ": offsets must start at 0 and end at the number of columns");
    for (int64_t b = 1; b < offsets.numel(); ++b)
        TORCH_CHECK(o[b] >= o[b - 1], name, ": offsets must not decrease");
    if (starts.numel() > 0) {
        const auto range = torch::aminmax(starts);
        const int64_t lo = std::get<0>(range).item<int64_t>(), hi = std::get<1>(range).item<int64_t>();
        TORCH_CHECK(lo >= 0 && hi <= data_flat.numel() - L, name, ": a column of ", L,
                    " time points starts outside data_flat (starts ", lo, " to ", hi, ", ", data_flat.numel(),
                    " values)");
    }
}

#define STATE_DISPATCH(KERNEL, ...)                                                       \
    do {                                                                                  \
        switch (data_flat.scalar_type()) {                                                \
            case torch::kUInt8: KERNEL<uint8_t><<<__VA_ARGS__>>>(data_flat.data_ptr<uint8_t>(), ARGS); break; \
            case torch::kInt16: KERNEL<int16_t><<<__VA_ARGS__>>>(data_flat.data_ptr<int16_t>(), ARGS); break; \
            case torch::kInt32: KERNEL<int32_t><<<__VA_ARGS__>>>(data_flat.data_ptr<int32_t>(), ARGS); break; \
            default: KERNEL<int64_t><<<__VA_ARGS__>>>(data_flat.data_ptr<int64_t>(), ARGS); break;           \
        }                                                                                 \
    } while (0)

torch::Tensor state_keys_launch(torch::Tensor data_flat, torch::Tensor starts, torch::Tensor offsets, int64_t L) {
    check_state_columns("state_keys_launch", data_flat, starts, offsets, L);
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    const int64_t n_batch = offsets.numel() - 1;
    TORCH_CHECK(n_batch <= INT_MAX, "state_keys_launch: too many segments");
    auto keys = torch::empty({n_batch, L}, data_flat.options().dtype(torch::kInt64));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
#define ARGS starts.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), keys.data_ptr<int64_t>(), (int)L
    STATE_DISPATCH(state_keys_kernel, (unsigned)n_batch, 256, 0, stream);
#undef ARGS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return keys;
}

torch::Tensor state_collisions_launch(torch::Tensor data_flat, torch::Tensor starts, torch::Tensor offsets,
                                      torch::Tensor sorted, torch::Tensor order, int64_t L) {
    check_state_columns("state_collisions_launch", data_flat, starts, offsets, L);
    const int64_t n_batch = offsets.numel() - 1;
    for (const torch::Tensor* t : {&sorted, &order})
        TORCH_CHECK(t->is_cuda() && t->device() == data_flat.device() && t->scalar_type() == torch::kInt64 &&
                    t->is_contiguous() && t->numel() == n_batch * L,
                    "state_collisions_launch: sorted and order must be contiguous int64 tensors of ", n_batch * L,
                    " values on the device of data_flat");
    if (n_batch * L > 0) {
        const auto range = torch::aminmax(order);
        TORCH_CHECK(std::get<0>(range).item<int64_t>() >= 0 && std::get<1>(range).item<int64_t>() < L,
                    "state_collisions_launch: order must hold time points in [0, L)");
    }
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    auto flags = torch::zeros({n_batch}, data_flat.options().dtype(torch::kInt32));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int64_t total = n_batch * L;
    const unsigned grid = (unsigned)std::min<int64_t>((total + 255) / 256, 65536);
#define ARGS starts.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(), \
             order.data_ptr<int64_t>(), flags.data_ptr<int32_t>(), total, (int)L
    STATE_DISPATCH(state_collisions_kernel, std::max(grid, 1u), 256, 0, stream);
#undef ARGS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return flags;
}

// the time point of every key of n_batch segments of L keys: i % L
__global__ void state_time_kernel(int32_t* __restrict__ time, int64_t total, int L) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x)
        time[i] = (int32_t)(i % L);
}

// The temporary storage of the stable segmented sort of state_check_launch (a query, no kernel runs).
static size_t state_sort_temp_bytes(int64_t n_batch, int64_t L, cudaStream_t stream) {
    size_t temp_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceSegmentedSort::StableSortPairs(
        nullptr, temp_bytes, static_cast<const int64_t*>(nullptr), static_cast<int64_t*>(nullptr),
        static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr), n_batch * L, n_batch,
        static_cast<const int64_t*>(nullptr), static_cast<const int64_t*>(nullptr), stream));
    return temp_bytes;
}

// The flags of state_collisions_launch for the keys of state_keys_launch in one call: the keys of every segment are
// sorted with their time points (int32) by the stable segmented sort of CUB, the order of torch.sort(keys, dim=1,
// stable=True), and two adjacent samples with the same key are compared as in state_collisions_launch. At most
// 2^31 - 1 keys in one call (int32 time points), a bound of correctness.
torch::Tensor state_check_launch(torch::Tensor data_flat, torch::Tensor starts, torch::Tensor offsets, int64_t L) {
    check_state_columns("state_check_launch", data_flat, starts, offsets, L);
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    const int64_t n_batch = offsets.numel() - 1;
    TORCH_CHECK(n_batch <= INT_MAX / L, "state_check_launch: at most 2^31 - 1 keys in one call; got ", n_batch,
                " segments of ", L, " keys");
    const int64_t total = n_batch * L;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto i64 = data_flat.options().dtype(torch::kInt64);
    auto i32 = data_flat.options().dtype(torch::kInt32);
    auto keys = torch::empty({total}, i64);
#define ARGS starts.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), keys.data_ptr<int64_t>(), (int)L
    STATE_DISPATCH(state_keys_kernel, (unsigned)n_batch, 256, 0, stream);
#undef ARGS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto sorted = torch::empty({total}, i64);
    auto time = torch::empty({total}, i32);
    auto order = torch::empty({total}, i32);
    const unsigned grid = (unsigned)std::max<int64_t>(1, std::min<int64_t>((total + 255) / 256, 65536));
    state_time_kernel<<<grid, 256, 0, stream>>>(time.data_ptr<int32_t>(), total, (int)L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto bounds = torch::arange(0, total + 1, L, i64);
    size_t temp_bytes = state_sort_temp_bytes(n_batch, L, stream);
    auto temp = torch::empty({(int64_t)std::max<size_t>(temp_bytes, 1)}, data_flat.options().dtype(torch::kUInt8));
    C10_CUDA_CHECK(cub::DeviceSegmentedSort::StableSortPairs(
        temp.data_ptr(), temp_bytes, keys.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(), time.data_ptr<int32_t>(),
        order.data_ptr<int32_t>(), total, n_batch, bounds.data_ptr<int64_t>(), bounds.data_ptr<int64_t>() + 1,
        stream));
    keys = torch::Tensor();
    time = torch::Tensor();
    temp = torch::Tensor();
    bounds = torch::Tensor();
    auto flags = torch::zeros({n_batch}, i32);
    const int64_t* sp = starts.data_ptr<int64_t>();
    const int64_t* op = offsets.data_ptr<int64_t>();
    switch (data_flat.scalar_type()) {
        case torch::kUInt8: state_collisions_kernel<uint8_t, int32_t><<<grid, 256, 0, stream>>>(
            data_flat.data_ptr<uint8_t>(), sp, op, sorted.data_ptr<int64_t>(), order.data_ptr<int32_t>(),
            flags.data_ptr<int32_t>(), total, (int)L); break;
        case torch::kInt16: state_collisions_kernel<int16_t, int32_t><<<grid, 256, 0, stream>>>(
            data_flat.data_ptr<int16_t>(), sp, op, sorted.data_ptr<int64_t>(), order.data_ptr<int32_t>(),
            flags.data_ptr<int32_t>(), total, (int)L); break;
        case torch::kInt32: state_collisions_kernel<int32_t, int32_t><<<grid, 256, 0, stream>>>(
            data_flat.data_ptr<int32_t>(), sp, op, sorted.data_ptr<int64_t>(), order.data_ptr<int32_t>(),
            flags.data_ptr<int32_t>(), total, (int)L); break;
        default: state_collisions_kernel<int64_t, int32_t><<<grid, 256, 0, stream>>>(
            data_flat.data_ptr<int64_t>(), sp, op, sorted.data_ptr<int64_t>(), order.data_ptr<int32_t>(),
            flags.data_ptr<int32_t>(), total, (int)L); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return flags;
}

// The bytes that the PyTorch allocator reserves at most for one allocation of `bytes` (a new segment): 2 MiB up to
// 1 MiB, 20 MiB below 10 MiB, else the size rounded up to 2 MiB.
static int64_t segment_bytes(int64_t bytes) {
    const int64_t mib = 1LL << 20;
    if (bytes <= mib) return 2 * mib;
    if (bytes < 10 * mib) return 20 * mib;
    return (bytes + 2 * mib - 1) / (2 * mib) * (2 * mib);
}

// The device bytes that state_check_launch takes at most for n_batch segments of L keys on CUDA device `device`:
// the segments of its allocations (the keys and their sorted copy in int64, the time points and their order in int32,
// the segment bounds, the temporary storage of the sort and the flags) and one small segment for the temporaries of
// the checks of the arguments.
int64_t state_check_bytes(int64_t device, int64_t n_batch, int64_t L) {
    TORCH_CHECK(n_batch >= 1 && L >= 1 && n_batch <= INT_MAX / L, "state_check_bytes: at most 2^31 - 1 keys in one "
                "call; got ", n_batch, " segments of ", L, " keys");
    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
    const int64_t total = n_batch * L;
    const int64_t temp_bytes = (int64_t)state_sort_temp_bytes(n_batch, L, c10::cuda::getCurrentCUDAStream().stream());
    return 2 * segment_bytes(8 * total) + 2 * segment_bytes(4 * total) + segment_bytes(8 * (n_batch + 1)) +
           segment_bytes(temp_bytes) + segment_bytes(4 * n_batch) + segment_bytes(1);
}

#undef STATE_DISPATCH

// ── Staged 4-way entropies of one batch (trace_run) ───────────────────
//
// The four entropies of variables start .. start + n_batch - 1 from descriptor lists of row indices: rows
// (ascending within each list, int32), offsets (int64, host copy host_offsets), var_rows (the variable's own
// row) and d_vals (list lengths). out: OutTE (lists of targets), else InTE (lists of sources). The keys are
// those of fused_outte_4way_launch / fused_inte_4way_launch on the matching start descriptors.
// Tensor-core hashes by default where they were measured faster than the staged kernel (development timings,
// CeNGEN inputs, hash kernels: RTX 2080 Ti, compute capability 7.5, 7.64 -> 6.53 s; RTX 4090, 8.9, 2.39 -> 1.78 s);
// RTX PRO 6000 Blackwell (12.0) measured 1.99 -> 1.97 s, so other devices keep the staged kernel.
// The hook trace_hash=tensor or =staged fixes the choice.
static bool hg_tensor_default(int device) {
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    const int cc = major * 10 + minor;
    return cc == 75 || cc == 89;
}

// The rows of the data in windows of consecutive time steps (trace_run when the rows do not fit on the device): the
// rows `ref` of `bins` (every row when undefined; on the device or the host), columns t0 .. t0 + w - 1 copied into
// `window` (rows x cols on the device, of the type of the hash kernels) through `stage` (pinned host memory, a
// host source) before each window of hashes. `steps` (a multiple of HG_WIN) time steps of hashes per window.
struct WindowSource {
    torch::Tensor bins, ref, window, stage;
    int64_t cols = 0, steps = 0;
};

static void fill_window(const WindowSource& src, int64_t t0, int64_t w, cudaStream_t stream) {
    const int64_t rows = src.window.size(0), elem = src.window.element_size();
    if (src.bins.is_cuda()) {
        auto part = src.bins.narrow(1, t0, w);
        src.window.narrow(1, 0, w).copy_(src.ref.defined() ? part.index_select(0, src.ref) : part);
        return;
    }
    auto part = src.bins.narrow(1, t0, w);
    if (src.ref.defined() && src.bins.scalar_type() != src.stage.scalar_type()) part = part.index_select(0, src.ref);
    auto stage = src.stage.reshape(-1).narrow(0, 0, rows * w).view({rows, w});
    if (src.ref.defined() && src.bins.scalar_type() == stage.scalar_type())
        torch::index_select_out(stage, src.bins.narrow(1, t0, w), 0, src.ref);   // gathered into the stage
    else
        stage.copy_(part);
    C10_CUDA_CHECK(cudaMemcpy2DAsync(src.window.data_ptr(), (size_t)(src.cols * elem), stage.data_ptr(),
                                     (size_t)(w * elem), (size_t)(w * elem), (size_t)rows, cudaMemcpyHostToDevice,
                                     stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));      // the stage is filled again for the next window
}

// Whether a batch of the staged hashes takes the tensor-core kernels: one-byte data whose int32 sums stay exact (rows
// x 255 x largest value < 2^31), unless the hook trace_hash selects the staged kernels.
static bool staged_tensor_mode(torch::ScalarType data_type, int64_t n_rows, int64_t vmax, int device) {
    if (data_type != torch::kUInt8 || (double)n_rows * 255.0 * (double)std::max<int64_t>(vmax, 1) >= 2147483647.0)
        return false;
    const char* mode = tenex_hooks::get("trace_hash");
    if (mode && strcmp(mode, "tensor") == 0) return true;
    if (mode && strcmp(mode, "staged") == 0) return false;
    return hg_tensor_default(device);
}

// The device blocks of a batch of n_batch variables of the staged hashes and their entropies, in the order in which
// staged_4way_batch and count_and_entropy (or sort_and_entropy) make them, all held until the batch returns: the hashes
// of its 4 segments of L keys, the order of the variables, the row bitmaps, prefixes and unions of its groups with
// their counts, the ranks of its n_entries list entries and the chunk positions, for InTE the repeat flags and the
// entropies of the own roles (with the positions of the own states), the side keys, the weights of the tensor-core
// hashes, then the work keys, the bucket offsets, the flags and the counts of the repeated keys of every segment with
// the small sums of the kinds and the fallback flags (or the sorted keys, begins, ends and runs of the sort route).
// The data-dependent full sorts of some segments check their own workspace before they make it. `stride` is the
// largest union of the rows of a group (at most n_rows).
static std::vector<int64_t> staged_batch_blocks(int64_t n_batch, int64_t n_entries, int64_t stride, int64_t n_rows,
                                                int64_t L, int64_t tau, bool out, bool own_roles, bool tensor,
                                                torch::ScalarType data_type) {
    const int64_t n_segs = 4 * n_batch;
    const int group_vars = tensor ? TC_VARS : HG_VARS;
    const int64_t n_groups = (n_batch + group_vars - 1) / group_vars;
    const int64_t n_words = (n_rows + 31) / 32;
    const int chunk_rows = tensor ? TC_ROWS : data_type == torch::kUInt8 ? hg_rows<uint8_t>()
        : data_type == torch::kInt16 ? hg_rows<int16_t>() : hg_rows<int32_t>();
    const int64_t n_chunk = (stride + chunk_rows - 1) / chunk_rows;
    std::vector<int64_t> blocks{8 * n_segs * L, 4 * n_batch, 4 * n_groups * n_words, 4 * n_groups * n_words,
                                4 * n_groups * stride, 4 * n_groups, 4 * std::max<int64_t>(1, n_entries),
                                4 * n_batch * (n_chunk + 1)};
    if (!out) {
        blocks.push_back(4 * n_segs);
        blocks.push_back(8 * n_segs);
        if (!own_roles) {
            blocks.push_back(8 * n_batch);
            blocks.push_back(8 * n_batch);
        }
    }
    blocks.push_back(8 * n_batch * std::max<int64_t>(tau, 1));
    if (tensor) blocks.push_back(8 * std::max<int64_t>(1, n_entries));
    int log2b = 0;
    while ((int64_t)(1 << log2b) * CE_BUCKET_KEYS < L) log2b++;
    const char* mode = tenex_hooks::get("trace_entropy");
    if (log2b > CE_MAX_LOG2B || L < CE_MIN_L || (mode && strcmp(mode, "sort") == 0)) {
        // sort_and_entropy: repeat (OutTE), sentinel, sorted keys, begins, ends, the count of the segments with
        // repeats, entropies (OutTE), runs
        if (out) blocks.push_back(4 * n_segs);
        for (int64_t bytes : {4 * n_segs, 8 * n_segs * L, 4 * n_segs, 4 * n_segs, n_segs, int64_t{8}})
            blocks.push_back(bytes);
        if (out) blocks.push_back(8 * n_segs);
        blocks.push_back(4 * n_segs);
        return blocks;
    }
    const int64_t B = int64_t{1} << log2b;
    if (out) {
        blocks.push_back(4 * n_segs);
        blocks.push_back(8 * n_segs);
    }
    // work, bucket offsets, the five flags of a segment, the repeated-key counts, the kind masks with their sums and
    // their host copy, the fallback flags
    for (int64_t bytes : {8 * n_segs * L, 4 * n_segs * (B + 1), 20 * n_segs, 4 * n_segs * (int64_t)ce_cap((int)L),
                          n_segs, int64_t{8}, n_segs, int64_t{8}, int64_t{16}, 4 * n_segs})
        blocks.push_back(bytes);
    return blocks;
}

// The bytes that the trace_run of the calling thread holds on its device now beyond what was held when it started (its
// tensors and the free parts of the segments that hold them: allocated and inactive split bytes of the PyTorch
// allocator), for the refusals of its units, which state the need of the call with what it holds.
static thread_local int64_t trace_call_start = -1;

static int64_t trace_in_use(c10::DeviceIndex device) {
    tnx_pt::memory::ensure_cuda_allocator();        // (the start of a call on host inputs is the first CUDA work)
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    const auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    return stats.allocated_bytes[all].current + stats.inactive_split_bytes[all].current;
}

static int64_t trace_held(c10::DeviceIndex device) {
    return trace_call_start < 0 ? 0 : std::max<int64_t>(0, trace_in_use(device) - trace_call_start);
}

// The refusal of a unit of trace_run that does not fit (tnx_pt::memory::require_blocks_room), whose need and room
// count the bytes that the call holds (trace_held): "(H of them held by the call)".
static void require_trace_room(const std::vector<int64_t>& sizes, c10::DeviceIndex device, const std::string& detail) {
    tnx_pt::memory::CapacityCheck check = tnx_pt::memory::check_capacity(
        [&] { return tnx_pt::memory::blocks_need(sizes, device); }, device);
    if (check.fits) return;
    const int64_t held = trace_held(device);
    if (held <= 0) throw tnx_pt::memory::capacity_refusal("TRACE", check, device, detail);
    check.need += held;
    check.parts.room += held;
    throw tnx_pt::memory::capacity_refusal(
        "TRACE", check, device, detail + " (" + tenex_memory::grouped(static_cast<uint64_t>(held)) +
                                    " of them held by the call)");
}

// The order of the variables start .. start + n_batch - 1 in a staged batch (by decreasing list length, stable) and
// the device blocks of the batch (staged_batch_blocks with the stride of its groups, and the rows that a window of
// device bins gathers while the batch is held): the plan of run_batches and the check of staged_4way_batch.
struct StagedBatch {
    std::vector<int32_t> order;
    bool tensor = false;
    int64_t stride = 1, n_entries = 0;
    std::vector<int64_t> blocks;
};

// The device blocks of the full sort of the segments of a batch, which the entropies check when their keys need it
// (sort_and_entropy for the segments with repeated keys, the fallback of count_and_entropy): the begins, the ends, the
// workspace of the segmented sort of all the keys (its size from cub::DeviceSegmentedSort without the data) and the
// runs. They come while the blocks of the batch are held; the plan of a batch counts them, so that a batch that the
// plan holds never fails at its sort.
static std::vector<int64_t> segment_sort_blocks(int64_t n_segs, int64_t L) {
    size_t temp_bytes = 0;
    cub::DeviceSegmentedSort::SortKeys(nullptr, temp_bytes, static_cast<const int64_t*>(nullptr),
                                       static_cast<int64_t*>(nullptr), n_segs * L, static_cast<int>(n_segs),
                                       static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                                       static_cast<cudaStream_t>(nullptr));
    return {4 * n_segs, 4 * n_segs, std::max<int64_t>(1, static_cast<int64_t>(temp_bytes)), 4 * n_segs};
}

static StagedBatch staged_batch_plan(const int64_t* host_offsets, int start, int n_batch, int64_t n_rows, int L,
                                     int tau, bool out, int64_t vmin, int64_t vmax, torch::ScalarType data_type,
                                     int device, const WindowSource* src) {
    StagedBatch plan;
    plan.order.resize(n_batch);
    for (int i = 0; i < n_batch; i++) plan.order[i] = i;
    std::stable_sort(plan.order.begin(), plan.order.end(), [&](int32_t x, int32_t y) {
        return host_offsets[start + x + 1] - host_offsets[start + x] > host_offsets[start + y + 1] - host_offsets[start + y];
    });
    plan.tensor = staged_tensor_mode(data_type, n_rows, vmax, device);
    const int group_vars = plan.tensor ? TC_VARS : HG_VARS;
    const int n_groups = (n_batch + group_vars - 1) / group_vars;
    for (int g = 0; g < n_groups; g++) {
        int64_t e = 0;
        for (int s = g * group_vars; s < std::min(n_batch, (g + 1) * group_vars); s++)
            e += host_offsets[start + plan.order[s] + 1] - host_offsets[start + plan.order[s]];
        plan.stride = std::max(plan.stride, std::min(n_rows, e));
    }
    plan.n_entries = host_offsets[start + n_batch] - host_offsets[start];
    const int V = (int)std::min<int64_t>(vmax + 1, INT32_MAX);
    const bool own_roles = out || src != nullptr || vmin < 0 || vmax >= 4096 ||
                           (size_t)(V * (int64_t)V + V) * sizeof(int) > 48 * 1024;
    plan.blocks = staged_batch_blocks(n_batch, plan.n_entries, plan.stride, n_rows, L, tau, out, own_roles, plan.tensor,
                                      data_type);
    if (src && src->bins.is_cuda() && src->ref.defined())
        plan.blocks.push_back(src->window.size(0) * src->cols * (int64_t)src->bins.element_size());
    const std::vector<int64_t> sort = segment_sort_blocks(4 * (int64_t)n_batch, L);
    plan.blocks.insert(plan.blocks.end(), sort.begin(), sort.end());
    return plan;
}

static torch::Tensor staged_4way_batch(const torch::Tensor& data_flat, int64_t row_len, int64_t n_rows,
                                       const torch::Tensor& rows, const torch::Tensor& var_rows,
                                       const torch::Tensor& d_vals, const torch::Tensor& offsets,
                                       const int64_t* host_offsets, int start, int n_batch, int L, int tau,
                                       bool out, int64_t vmin, int64_t vmax, const WindowSource* src = nullptr) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto dev = src ? src->window.device() : data_flat.device();
    const auto data_type = src ? src->window.scalar_type() : data_flat.scalar_type();
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    const int n_segs = n_batch * 4;

    // slots: the batch's variables by decreasing list length (stable), so that the lists of a block are alike; the
    // union of the rows of every group, the rank of every list entry in it and the chunk ranges of each list
    const StagedBatch plan = staged_batch_plan(host_offsets, start, n_batch, n_rows, L, tau, out, vmin, vmax, data_type,
                                               dev.index(), src);
    std::vector<int32_t> order = plan.order;
    // tensor-core hashes for one-byte data when the int32 sums stay exact (rows x 255 x largest value < 2^31)
    const bool tensor = plan.tensor;
    const int group_vars = tensor ? TC_VARS : HG_VARS;
    const int n_groups = (n_batch + group_vars - 1) / group_vars;
    const int n_words = (int)((n_rows + 31) / 32);
    const int64_t stride = plan.stride;
    const int chunk_rows = tensor ? TC_ROWS : data_type == torch::kUInt8 ? hg_rows<uint8_t>()
        : data_type == torch::kInt16 ? hg_rows<int16_t>() : hg_rows<int32_t>();
    const int n_chunk = (int)((stride + chunk_rows - 1) / chunk_rows);
    const int64_t n_entries = plan.n_entries;
    TORCH_CHECK(n_entries < (int64_t)INT32_MAX, "TRACE batch has too many list entries");
    // The blocks of the batch do not split: refused before any of them is made when the device cannot hold them
    // beside what the call holds (run_batches plans its batches so that they fit; the refusal of one variable goes to
    // the caller).
    require_trace_room(plan.blocks, dev.index(),
                       " for " + (n_batch == 1 ? std::string("one variable") : "a batch of " +
                                                                                std::to_string(n_batch) + " variables") +
                           " of " + std::to_string(L) + " lag pairs with " + std::to_string(n_entries) +
                           " list entries (its hashes, the work keys and the counts of its segments)");
    auto hashes = torch::empty({n_segs, L}, i64);
    auto perm = torch::from_blob(order.data(), {n_batch}, torch::kInt32).to(dev);
    auto bitmap = torch::zeros({(int64_t)n_groups * n_words}, i32);
    auto prefix = torch::empty({(int64_t)n_groups * n_words}, i32);
    auto union_rows = torch::empty({(int64_t)n_groups * stride}, i32);
    auto union_count = torch::empty({n_groups}, i32);
    auto ranks = torch::empty({std::max<int64_t>(1, n_entries)}, i32);
    auto cpos = torch::empty({(int64_t)n_batch * (n_chunk + 1)}, i32);
    auto bm = reinterpret_cast<uint32_t*>(bitmap.data_ptr<int32_t>());
    hg_bitmap_kernel<<<n_batch, 256, 0, stream>>>(rows.data_ptr<int32_t>(), offsets.data_ptr<int64_t>(),
                                                   perm.data_ptr<int32_t>(), start, n_batch, n_words, bm, group_vars);
    hg_union_kernel<<<n_groups, HG_SCAN_THREADS, 0, stream>>>(bm, n_words, prefix.data_ptr<int32_t>(),
        union_rows.data_ptr<int32_t>(), stride, union_count.data_ptr<int32_t>());
    hg_rank_kernel<<<n_batch, 256, 0, stream>>>(rows.data_ptr<int32_t>(), offsets.data_ptr<int64_t>(),
                                                 perm.data_ptr<int32_t>(), start, n_batch, n_words, bm,
                                                 prefix.data_ptr<int32_t>(), ranks.data_ptr<int32_t>(),
                                                 cpos.data_ptr<int32_t>(), n_chunk, chunk_rows, group_vars);

    // InTE roles 0 and 1 from the shared-memory histogram when the values allow it (as fused_inte_4way_launch);
    // windows of the data hash them with the other roles (the same counts give the same entropies)
    torch::Tensor repeat, ent;
    bool own_roles = true;
    if (!out) {
        repeat = torch::zeros({n_segs}, i32);
        ent = torch::zeros({n_segs}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
        int V = (int)std::min<int64_t>(vmax + 1, INT32_MAX);
        size_t hsmem = (size_t)(V * (int64_t)V + V) * sizeof(int);
        if (!src && vmin >= 0 && vmax < 4096 && hsmem <= 48 * 1024) {
            own_roles = false;
            auto xs = var_rows.narrow(0, start, n_batch).to(torch::kInt64) * row_len;
            auto xf = xs + tau;
            if (data_flat.scalar_type() == torch::kUInt8)
                inte_own_states_kernel<uint8_t><<<n_batch, 256, hsmem, stream>>>(data_flat.data_ptr<uint8_t>(),
                    xf.data_ptr<int64_t>(), xs.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
                    ent.data_ptr<double>(), 0, n_batch, L, V);
            else if (data_flat.scalar_type() == torch::kInt16)
                inte_own_states_kernel<int16_t><<<n_batch, 256, hsmem, stream>>>(data_flat.data_ptr<int16_t>(),
                    xf.data_ptr<int64_t>(), xs.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
                    ent.data_ptr<double>(), 0, n_batch, L, V);
            else
                inte_own_states_kernel<int32_t><<<n_batch, 256, hsmem, stream>>>(data_flat.data_ptr<int32_t>(),
                    xf.data_ptr<int64_t>(), xs.data_ptr<int64_t>(), repeat.data_ptr<int32_t>(),
                    ent.data_ptr<double>(), 0, n_batch, L, V);
        }
    }

    const int n_t = out ? L + tau : L;
    const int64_t n_win = (n_t + HG_WIN - 1) / HG_WIN;
    TORCH_CHECK(n_win * (int64_t)n_groups < (int64_t)INT32_MAX, "TRACE hash grid too large");
    auto side = torch::empty({(int64_t)n_batch * std::max(tau, 1)}, i64);
    const int64_t total = (int64_t)n_batch * L;
    const int compose_blocks = (int)std::min<int64_t>((total + 255) / 256, 65535LL * 8);
    torch::Tensor weights;
    if (tensor) {
        weights = torch::empty({std::max<int64_t>(1, n_entries)}, i64);
        hg_weight_kernel<<<n_batch, 256, 0, stream>>>(offsets.data_ptr<int64_t>(), start, n_batch,
                                                      reinterpret_cast<uint64_t*>(weights.data_ptr<int64_t>()));
    }
    // the hashes of the windows w_first .. w_first + n_wins - 1 of HG_WIN steps from data whose rows hold
    // row_length values from time step t_base
    auto hash_windows = [&](const torch::Tensor& dat, int64_t row_length, int64_t t_base, int w_first, int64_t n_wins) {
        const int grid = (int)(n_wins * n_groups);
#define HG_LAUNCH(T)                                                                                            \
    do {                                                                                                        \
        const T* d = dat.data_ptr<T>();                                                                         \
        const T* e = d + dat.numel();                                                                           \
        if (out) {                                                                                              \
            hg_hash_kernel<T, true><<<grid, HG_WARPS * 32, 0, stream>>>(d, e, row_length,                       \
                var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),             \
                ranks.data_ptr<int32_t>(), (int)n_entries, cpos.data_ptr<int32_t>(), n_chunk,                   \
                union_rows.data_ptr<int32_t>(), stride,                                                         \
                union_count.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(), side.data_ptr<int64_t>(),          \
                start, n_batch, n_groups, L, n_t, tau, 1, t_base, w_first);                                     \
        } else {                                                                                                \
            hg_hash_kernel<T, false><<<grid, HG_WARPS * 32, 0, stream>>>(d, e, row_length,                      \
                var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),             \
                ranks.data_ptr<int32_t>(), (int)n_entries, cpos.data_ptr<int32_t>(), n_chunk,                   \
                union_rows.data_ptr<int32_t>(), stride,                                                         \
                union_count.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(), side.data_ptr<int64_t>(),          \
                start, n_batch, n_groups, L, n_t, tau, own_roles ? 1 : 0, t_base, w_first);                     \
        }                                                                                                       \
    } while (0)
        if (tensor) {
            const uint8_t* d = dat.data_ptr<uint8_t>();
            const uint8_t* e = d + dat.numel();
            auto wp = reinterpret_cast<const uint64_t*>(weights.data_ptr<int64_t>());
            if (out)
                hg_hash_mma_kernel<true><<<grid, TC_WARPS * 32, 0, stream>>>(d, e, row_length,
                    var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
                    ranks.data_ptr<int32_t>(), wp, cpos.data_ptr<int32_t>(), n_chunk, union_rows.data_ptr<int32_t>(),
                    stride, union_count.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(), side.data_ptr<int64_t>(),
                    start, n_batch, n_groups, L, n_t, tau, 1, t_base, w_first);
            else
                hg_hash_mma_kernel<false><<<grid, TC_WARPS * 32, 0, stream>>>(d, e, row_length,
                    var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
                    ranks.data_ptr<int32_t>(), wp, cpos.data_ptr<int32_t>(), n_chunk, union_rows.data_ptr<int32_t>(),
                    stride, union_count.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(), side.data_ptr<int64_t>(),
                    start, n_batch, n_groups, L, n_t, tau, own_roles ? 1 : 0, t_base, w_first);
        } else if (data_type == torch::kUInt8) HG_LAUNCH(uint8_t);
        else if (data_type == torch::kInt16) HG_LAUNCH(int16_t);
        else HG_LAUNCH(int32_t);
#undef HG_LAUNCH
    };
    if (!src) {
        hash_windows(data_flat, row_len, 0, 0, n_win);
        if (out) {
            if (tensor)
                hg_outte_compose_kernel<uint8_t><<<compose_blocks, 256, 0, stream>>>(data_flat.data_ptr<uint8_t>(),
                    row_len, var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                    side.data_ptr<int64_t>(), start, n_batch, L, tau);
            else if (data_type == torch::kUInt8)
                hg_outte_compose_kernel<uint8_t><<<compose_blocks, 256, 0, stream>>>(data_flat.data_ptr<uint8_t>(),
                    row_len, var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                    side.data_ptr<int64_t>(), start, n_batch, L, tau);
            else if (data_type == torch::kInt16)
                hg_outte_compose_kernel<int16_t><<<compose_blocks, 256, 0, stream>>>(data_flat.data_ptr<int16_t>(),
                    row_len, var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                    side.data_ptr<int64_t>(), start, n_batch, L, tau);
            else
                hg_outte_compose_kernel<int32_t><<<compose_blocks, 256, 0, stream>>>(data_flat.data_ptr<int32_t>(),
                    row_len, var_rows.data_ptr<int32_t>(), d_vals.data_ptr<int32_t>(), hashes.data_ptr<int64_t>(),
                    side.data_ptr<int64_t>(), start, n_batch, L, tau);
        }
    } else {
        // the windows of the data in turn: the time steps t0 .. t0 + steps - 1 read the columns t0 .. of the window
        // (and tau more for the future values of InTE); every hash is that of the whole rows
        const int64_t T = src->bins.size(1);
        for (int64_t t0 = 0; t0 < n_t; t0 += src->steps) {
            const int64_t n_steps = std::min<int64_t>(src->steps, n_t - t0);
            fill_window(*src, t0, std::min<int64_t>(T - t0, n_steps + tau), stream);
            hash_windows(src->window, src->cols, t0, (int)(t0 / HG_WIN), (n_steps + HG_WIN - 1) / HG_WIN);
        }
        if (out)
            hg_outte_compose_keys_kernel<<<compose_blocks, 256, 0, stream>>>(d_vals.data_ptr<int32_t>(),
                hashes.data_ptr<int64_t>(), side.data_ptr<int64_t>(), start, n_batch, L, tau);
    }
    if (out) return count_and_entropy(hashes, n_segs, L, stream, dev);
    return count_and_entropy(hashes, n_segs, L, stream, dev, repeat, ent);
}


// ── TRACE in one call ─────────────────────────────────────────────────
//
// The causal edges of a TE matrix in device memory at a given cutoff, their
// source and target lists, the OutTE / InTE descriptors and the 4-way fused
// entropies, all on the device. The steps and the arithmetic are those of
// TRACEMethod.infer on host arrays with a CUDA device (tenex/inference/trace.py),
// so the outputs are the same bit for bit:
//   - edges: te > cutoff off the diagonal, never on the diagonal;
//     source-major and target-major nonzero orders;
//   - one-byte bins (values 0-255) in place; other bins as int16 (int32 when
//     a value lies outside [-32768, 32767]), all genes when their copy fits
//     beside what the call needs next in the memory that the process can take
//     on the device (trace_room), else only the genes with edges and their
//     partners (a remapped copy);
//   - batches of as many variables as that memory holds, all of them when they
//     fit, which do not change any value;
//   - TE = (h0 - h2) + (h3 - h1) of the four float64 entropies, clamped at 0
//     and rounded to float32.
// Returns (src, tgt, te) of the edges in target-major order, OutTE and InTE, and the four float64 entropies of the
// sources with targets and of the targets with sources (ascending).

// ── Edges of the TE matrix in int32 (trace_run) ───────────────────────
// edge (s, t): s != t and te[s, t] > cutoff in float32 (the comparison of te.gt(cutoff)). The diagonal is never
// an edge, for every cutoff.
// Per source row: its edge count; per target column: its edge count (atomics, exact integers).
__global__ void edge_count_kernel(const float* __restrict__ te, int n, float cut,
                                  int32_t* __restrict__ out_counts, int32_t* __restrict__ in_counts) {
    typedef cub::BlockReduce<int, 256> BR;
    __shared__ typename BR::TempStorage tmp;
    const int s = blockIdx.x;
    const float* row = te + (int64_t)s * n;
    int c = 0;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        const bool e = t != s && row[t] > cut;
        if (e) {
            c++;
            atomicAdd(&in_counts[t], 1);
        }
    }
    c = BR(tmp).Sum(c);
    if (threadIdx.x == 0) out_counts[s] = c;
}

// source-major edges: the targets of row s in ascending order at row_off[s]; their sources alongside
__global__ void edge_fill_kernel(const float* __restrict__ te, int n, float cut,
                                 const int32_t* __restrict__ row_off, int32_t* __restrict__ tgt_s,
                                 int32_t* __restrict__ src_s) {
    typedef cub::BlockScan<int, 256> BS;
    __shared__ typename BS::TempStorage tmp;
    const int s = blockIdx.x;
    const float* row = te + (int64_t)s * n;
    int base = row_off[s];
    for (int t0 = 0; t0 < n; t0 += 256) {
        const int t = t0 + threadIdx.x;
        const int f = t < n && t != s && row[t] > cut;
        int ex, tot;
        BS(tmp).ExclusiveSum(f, ex, tot);
        if (f) {
            tgt_s[base + ex] = t;
            src_s[base + ex] = s;
        }
        base += tot;
        __syncthreads();
    }
}

__global__ void edge_te_kernel(const float* __restrict__ te, int64_t n, const int32_t* __restrict__ src,
                               const int32_t* __restrict__ tgt, int64_t E, float* __restrict__ out) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < E; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = te[(int64_t)src[i] * n + tgt[i]];
}

struct TraceEdges {
    torch::Tensor src_s, tgt_s, src_t, tgt_t, te_t, out_counts, in_counts;
};

static int64_t trace_room(torch::Device device, bool release, bool bounded);

// the edges in both orders as int32 (n^2 < 2^31): source-major (rows ascending, targets ascending) and
// target-major (targets ascending, sources ascending; a stable radix sort of the source-major list by target), the
// order of nonzero(mask) and nonzero(mask.t()). Lists left undefined: the sort does not fit (trace_edges_tiled).
static bool trace_blocks_fit(torch::Device device, const std::vector<int64_t>& sizes, bool release, bool bounded);

static TraceEdges trace_edges_i32(const torch::Tensor& te, double cutoff) {
    const auto dev = te.device();
    const int n = (int)te.size(0);
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const float cut = static_cast<float>(cutoff);
    TraceEdges e;
    e.out_counts = torch::empty({n}, i32);
    e.in_counts = torch::zeros({n}, i32);
    const float* tp = te.data_ptr<float>();
    edge_count_kernel<<<n, 256, 0, stream>>>(tp, n, cut, e.out_counts.data_ptr<int32_t>(),
                                             e.in_counts.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto row_off = torch::cumsum(e.out_counts, 0, torch::kInt32);
    const int64_t E = n ? row_off[n - 1].item<int64_t>() : 0;
    if (E > 0) {
        // the sort holds the four int32 lists and its temporary storage at once; when they do not fit in the memory
        // that the process can take on the device, the tiles (trace_edges_tiled) give the same lists without it
        size_t need = 0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, need, static_cast<const int32_t*>(nullptr),
                                                       static_cast<int32_t*>(nullptr),
                                                       static_cast<const int32_t*>(nullptr),
                                                       static_cast<int32_t*>(nullptr), (int)E, 0, 32, stream));
        // (the source-major offsets, the four int32 lists and the workspace of the sort, in segments)
        if (!trace_blocks_fit(dev, {4 * (int64_t)n, 4 * E, 4 * E, 4 * E, 4 * E, (int64_t)need + 1}, false, true))
            return TraceEdges();
    }
    row_off = (row_off - e.out_counts).contiguous();
    e.tgt_s = torch::empty({E}, i32);
    e.src_s = torch::empty({E}, i32);
    if (E > 0) {
        edge_fill_kernel<<<n, 256, 0, stream>>>(tp, n, cut, row_off.data_ptr<int32_t>(),
                                                e.tgt_s.data_ptr<int32_t>(), e.src_s.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    e.tgt_t = torch::empty({E}, i32);
    e.src_t = torch::empty({E}, i32);
    if (E > 0) {
        int bits = 1;
        while ((1LL << bits) < n) bits++;
        size_t tmp = 0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tmp, e.tgt_s.data_ptr<int32_t>(),
                                                       e.tgt_t.data_ptr<int32_t>(), e.src_s.data_ptr<int32_t>(),
                                                       e.src_t.data_ptr<int32_t>(), (int)E, 0, bits, stream));
        auto w = torch::empty({(int64_t)tmp + 1}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(w.data_ptr(), tmp, e.tgt_s.data_ptr<int32_t>(),
                                                       e.tgt_t.data_ptr<int32_t>(), e.src_s.data_ptr<int32_t>(),
                                                       e.src_t.data_ptr<int32_t>(), (int)E, 0, bits, stream));
    }
    e.src_s = torch::Tensor();
    e.te_t = torch::empty({E}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    if (E > 0) {
        const int grid = (int)std::min<int64_t>((E + 255) / 256, 65536);
        edge_te_kernel<<<grid, 256, 0, stream>>>(tp, n, e.src_t.data_ptr<int32_t>(), e.tgt_t.data_ptr<int32_t>(), E,
                                                 e.te_t.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return e;
}

// ── Edges of the TE matrix in tiles of rows (trace_run) ──────────────
// The edges of trace_edges_i32 in the same orders without the sort of the edge list and without the source-major
// sources: a pass counts the edges of every row and of every column within each tile of ET_ROWS rows, the
// target-major positions follow from those counts (column offset plus the edges of the column in the tiles above),
// and a second pass writes the source-major targets (row by row) and the target-major sources, targets and values
// (column by column, the rows of a tile ascending). The matrix is read in chunks of whole tiles: in place on the
// device, or copied from host memory chunk by chunk. 16 bytes for each edge, any matrix size (int64 positions).
static constexpr int64_t ET_ROWS = 256;

__global__ void edge_row_count_kernel(const float* __restrict__ te, int64_t n, int64_t r0, float cut,
                                      int32_t* __restrict__ out_counts) {
    typedef cub::BlockReduce<int, 256> BR;
    __shared__ typename BR::TempStorage tmp;
    const int64_t s = r0 + blockIdx.x;
    const float* row = te + (int64_t)blockIdx.x * n;
    int c = 0;
    for (int64_t t = threadIdx.x; t < n; t += blockDim.x) c += (t != s && row[t] > cut);
    c = BR(tmp).Sum(c);
    if (threadIdx.x == 0) out_counts[s] = c;
}

// the edges of column t in tile blockIdx.y of the chunk of rows r0 .. r1 - 1 (te points at row r0)
__global__ void edge_tile_count_kernel(const float* __restrict__ te, int64_t n, int64_t r0, int64_t r1, float cut,
                                       int32_t* __restrict__ tile_counts) {
    const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int64_t a = r0 + (int64_t)blockIdx.y * ET_ROWS, b = min(r1, a + ET_ROWS);
    const float* p = te + (a - r0) * n + t;
    int c = 0;
    for (int64_t s = a; s < b; s++, p += n) c += (s != t && *p > cut);
    tile_counts[(int64_t)blockIdx.y * n + t] = c;
}

__global__ void edge_row_fill_kernel(const float* __restrict__ te, int64_t n, int64_t r0, float cut,
                                     const int64_t* __restrict__ row_off, int32_t* __restrict__ tgt_s) {
    typedef cub::BlockScan<int, 256> BS;
    __shared__ typename BS::TempStorage tmp;
    const int64_t s = r0 + blockIdx.x;
    const float* row = te + (int64_t)blockIdx.x * n;
    int64_t base = row_off[s];
    for (int64_t t0 = 0; t0 < n; t0 += 256) {
        const int64_t t = t0 + threadIdx.x;
        const int f = t < n && t != s && row[t] > cut;
        int ex, tot;
        BS(tmp).ExclusiveSum(f, ex, tot);
        if (f) tgt_s[base + ex] = (int32_t)t;
        base += tot;
        __syncthreads();
    }
}

__global__ void edge_tile_fill_kernel(const float* __restrict__ te, int64_t n, int64_t r0, int64_t r1, float cut,
                                      const int64_t* __restrict__ tile_off, int32_t* __restrict__ src_t,
                                      int32_t* __restrict__ tgt_t, float* __restrict__ te_t) {
    const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int64_t a = r0 + (int64_t)blockIdx.y * ET_ROWS, b = min(r1, a + ET_ROWS);
    const float* p = te + (a - r0) * n + t;
    int64_t pos = tile_off[(int64_t)blockIdx.y * n + t];
    for (int64_t s = a; s < b; s++, p += n) {
        const float v = *p;
        if (s != t && v > cut) {
            src_t[pos] = (int32_t)s;
            tgt_t[pos] = (int32_t)t;
            te_t[pos] = v;
            pos++;
        }
    }
}

// `later`: the device bytes that the call needs after the edges (held back from the chunks of a host matrix)
static TraceEdges trace_edges_tiled(const torch::Tensor& te, double cutoff, torch::Device dev, int64_t later) {
    const int64_t n = te.size(0);
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const float cut = static_cast<float>(cutoff);
    const bool host = !te.is_cuda();
    const int64_t n_tiles = std::max<int64_t>(1, (n + ET_ROWS - 1) / ET_ROWS);
    TORCH_CHECK(n_tiles <= 65535 * 65535LL, "TRACE: too many rows for the tiles of the edges");
    TraceEdges e;
    e.out_counts = torch::zeros({n}, i32);
    auto tile_counts = torch::zeros({n_tiles, std::max<int64_t>(n, 1)}, i32);
    // chunk rows: every row of a device matrix (read in place); for a host matrix as many whole tiles as the room
    // holds beside the offsets (12 bytes per tile and column) and what the call needs next, at least one tile
    int64_t chunk = n;
    torch::Tensor buffer;
    if (host && n > 0) {
        // (the most whole tiles of rows whose float32 buffer fits beside the int64 offsets of every tile and column,
        // the column counts and the bytes that the call needs next, in segments; at least one tile)
        const auto fits = [&](int64_t rows) {
            return trace_blocks_fit(dev, {rows * n * 4, 8 * n_tiles * n, 4 * n, later}, true, true);
        };
        int64_t low = 1, high = std::max<int64_t>(1, (n + ET_ROWS - 1) / ET_ROWS);
        while (low < high) {
            const int64_t middle = low + (high - low + 1) / 2;
            if (fits(std::min<int64_t>(n, middle * ET_ROWS))) low = middle;
            else high = middle - 1;
        }
        chunk = std::min<int64_t>(n, low * ET_ROWS);
        buffer = torch::empty({chunk, n}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
    int64_t loaded = -1;
    auto rows_of = [&](int64_t r0, int64_t r1) -> const float* {
        if (!host) return te.data_ptr<float>() + r0 * n;
        if (loaded != r0) {
            buffer.narrow(0, 0, r1 - r0).copy_(te.narrow(0, r0, r1 - r0));
            loaded = r0;
        }
        return buffer.data_ptr<float>();
    };
    const unsigned col_blocks = (unsigned)((n + 255) / 256);
    for (int64_t r0 = 0; r0 < n; r0 += chunk) {
        const int64_t r1 = std::min(n, r0 + chunk);
        const float* p = rows_of(r0, r1);
        // grid.y: the tiles of the chunk (at most 65535 per launch)
        edge_row_count_kernel<<<(unsigned)(r1 - r0), 256, 0, stream>>>(p, n, r0, cut, e.out_counts.data_ptr<int32_t>());
        for (int64_t a = r0; a < r1; a += 65535 * ET_ROWS) {
            const int64_t b = std::min(r1, a + 65535 * ET_ROWS);
            edge_tile_count_kernel<<<dim3(col_blocks, (unsigned)((b - a + ET_ROWS - 1) / ET_ROWS)), 256, 0, stream>>>(
                p + (a - r0) * n, n, a, b, cut, tile_counts.data_ptr<int32_t>() + (a / ET_ROWS) * n);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // target-major positions: the column offsets (exclusive sums of the column counts) plus the edges of the
    // column in the tiles above; source-major positions: the exclusive sums of the row counts. The column counts are
    // the last row of the inclusive sums over the tiles (a reduction over the tiles could take a workspace of the
    // size of the counts).
    auto tile_off = torch::cumsum(tile_counts, 0, torch::kInt64);
    e.in_counts = tile_off[n_tiles - 1].narrow(0, 0, n).to(torch::kInt32).contiguous();
    tile_off.sub_(tile_counts);
    tile_counts = torch::Tensor();
    auto col_base = torch::cumsum(e.in_counts, 0, torch::kInt64);
    col_base.sub_(e.in_counts);
    tile_off.add_(col_base.unsqueeze(0));
    col_base = torch::Tensor();
    auto row_off = torch::cumsum(e.out_counts, 0, torch::kInt64);
    const int64_t E = n ? row_off[n - 1].item<int64_t>() : 0;
    row_off.sub_(e.out_counts);
    e.tgt_s = torch::empty({E}, i32);
    e.src_t = torch::empty({E}, i32);
    e.tgt_t = torch::empty({E}, i32);
    e.te_t = torch::empty({E}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    if (E > 0) {
        for (int64_t r0 = 0; r0 < n; r0 += chunk) {
            const int64_t r1 = std::min(n, r0 + chunk);
            const float* p = rows_of(r0, r1);
            edge_row_fill_kernel<<<(unsigned)(r1 - r0), 256, 0, stream>>>(p, n, r0, cut, row_off.data_ptr<int64_t>(),
                                                                         e.tgt_s.data_ptr<int32_t>());
            for (int64_t a = r0; a < r1; a += 65535 * ET_ROWS) {
                const int64_t b = std::min(r1, a + 65535 * ET_ROWS);
                edge_tile_fill_kernel<<<dim3(col_blocks, (unsigned)((b - a + ET_ROWS - 1) / ET_ROWS)), 256, 0,
                                        stream>>>(p + (a - r0) * n, n, a, b, cut,
                                                  tile_off.data_ptr<int64_t>() + (a / ET_ROWS) * n,
                                                  e.src_t.data_ptr<int32_t>(), e.tgt_t.data_ptr<int32_t>(),
                                                  e.te_t.data_ptr<float>());
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    return e;
}

// The bytes that this process can take on the current device now for new segments of the PyTorch allocator, as the
// plans of the pseudotime stages count them (tnx_pt::memory::device_capacity): the free memory of the device less the
// part below a page and one page, in whole 2 MiB granules (under a memory fraction of the process, at most that
// fraction of the device less what the allocator reserves), and its cached segments that hold no tensor. The free
// parts of segments that also hold tensors are not in it: a plan counts them with its blocks (blocks_need). The unused
// cache is released first (unless `release` is false) when the device holds segments without a tensor
// (tnx_pt::memory::release_cache_for), as the plans of the host path of TRACE do. The test hook
// trace_workspace_bytes bounds it (unset or 0: no bound), so that the tests reach the compact copy of the bins
// and batches of one variable. The outputs do not depend on the plans.
static int64_t trace_room(torch::Device device, bool release = true, bool bounded = true) {
    if (release) tnx_pt::memory::release_cache_for(device.index(), 1);
    int64_t room = tnx_pt::memory::device_capacity(device.index());
    const char* env = bounded ? tenex_hooks::get("trace_workspace_bytes") : nullptr;
    if (env && *env) {
        const long long bound = atoll(env);
        if (bound > 0) room = std::min<int64_t>(room, static_cast<int64_t>(bound));
    }
    return room;
}

// Whether blocks of `sizes` bytes (made in this order and held at one time) fit trace_room in the segments of the
// PyTorch allocator beside the free blocks of its segments that hold tensors (tnx_pt::memory::blocks_need).
static bool trace_blocks_fit(torch::Device device, const std::vector<int64_t>& sizes, bool release = true,
                             bool bounded = true) {
    const int64_t room = trace_room(device, release, bounded);
    return tnx_pt::memory::blocks_need(sizes, device.index()) <= room;
}

// variables of a batch: as many as trace_room holds after `held` bytes still to come, all of them when they fit, at
// most max_vars (the int32 segment offsets of a batch, a bound of correctness); the outputs do not depend on the batch
static int64_t trace_batch(torch::Device device, int64_t per_var_bytes, int64_t max_vars, int64_t held = 0) {
    return std::max<int64_t>(1, std::min<int64_t>((trace_room(device) - held) / std::max<int64_t>(per_var_bytes, 1),
                                                  max_vars));
}

// The plan of the last trace_run of the calling thread (last_trace_plan, read only; reset at each call): where the
// rows of the data are ("in_place", "copy", "compact": the genes with edges, "windows": windows of time steps of
// them), the batches of variables of OutTE and InTE (launches of run_batches), the windows of a batch and their time
// steps (windows of the data only), and the batches that run_batches made smaller after a refusal or a failure of
// the device (recoveries inside the call).
struct TracePlan {
    std::string data;
    int64_t out_batches = 0, in_batches = 0, windows = 0, window_steps = 0, retries = 0;
    std::string retry_reason;           // (the error of the last launch that was made smaller, for the edge gates)
};
static thread_local TracePlan last_plan;
// (the test hook trace_refuse_launches, read at each trace_run: its first N launches of more than one variable
// are refused as the check of a batch refuses one, so that the tests see that a refused launch is never planned again
// at its size)
static thread_local int64_t trace_refuse_launches = 0;

std::vector<torch::Tensor> trace_run(torch::Tensor te, torch::Tensor bins, double cutoff, int64_t tau,
                                     int64_t device) {
    last_plan = TracePlan();
    trace_call_start = -1;
    {
        const char* env = tenex_hooks::get("trace_refuse_launches");
        trace_refuse_launches = env && *env ? std::max<long long>(0, atoll(env)) : 0;
    }
    TORCH_CHECK(te.scalar_type() == torch::kFloat32 && te.dim() == 2 && te.size(0) == te.size(1),
                "te must be a square float32 matrix");
    TORCH_CHECK(bins.dim() == 2, "bins must be (n, T)");
    TORCH_CHECK(!te.is_cuda() || !bins.is_cuda() || bins.device() == te.device(),
                "bins must be (n, T) on the device of te or in host memory");
    TORCH_CHECK(bins.size(0) == te.size(0), "bins must have one row for each row of te; got ", bins.size(0),
                " rows of bins and ", te.size(0), " rows of te");
    TORCH_CHECK(tau >= 1, "tau must be at least 1; got ", tau);
    // the device of the call: that of te, else that of the bins, else `device` (the current device when negative)
    const torch::Device dev = te.is_cuda() ? te.device() : bins.is_cuda() ? bins.device()
        : torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(device >= 0 ? device
                                                                     : (int64_t)c10::cuda::current_device()));
    const c10::cuda::CUDAGuard device_guard(dev);
    // (what the device holds of this process when the call starts: its refusals count what the call holds beyond)
    trace_call_start = trace_in_use(dev.index());
    const int64_t n = te.size(0);
    const int64_t T = bins.size(1);
    const int64_t L = T - tau;
    TORCH_CHECK(L > 0, "tau must be smaller than the number of time points; got tau = ", tau, " and ", T,
                " time points");
    TORCH_CHECK(L <= INT_MAX - HG_WIN && tau <= INT_MAX, "TRACE: at most 2^31 - 129 lag pairs (int32 time steps); got ",
                L);
    auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    // Before any work: the least unit of a call with L lag pairs, a batch of one variable with one list entry and a
    // window of one row (one-byte data, the staged hashes), which every call of these sizes holds at least; a device
    // that cannot hold it is refused here.
    tnx_pt::memory::require_blocks_room(
        "TRACE",
        [&] {
            std::vector<int64_t> least = staged_batch_blocks(1, 1, 1, 1, L, tau, true, true, false, torch::kUInt8);
            least.push_back(HG_WIN + tau);
            // (and the full sort of its segments, as staged_batch_plan counts it)
            const std::vector<int64_t> sort = segment_sort_blocks(4, L);
            least.insert(least.end(), sort.begin(), sort.end());
            return least;
        }(),
        dev.index(), " for one variable of " + std::to_string(L) + " lag pairs (at least, before any work)");
    te = te.contiguous();

    // Edges in both orders: int32 indices from two passes over a device matrix and a sort while n^2 < 2^31 and the
    // sort fits, else the int64 nonzero lists of the mask while they fit (test hook trace_edges=nonzero: those
    // at any n), else the tiles of trace_edges_tiled (also for a matrix in host memory). The same edges in the same
    // orders.
    torch::Tensor source_major, src_s, tgt_s, tgt_t, src_t, te_t, out_counts, in_counts;
    const char* edges_mode = tenex_hooks::get("trace_edges");
    const bool nonzero_mode = edges_mode && strcmp(edges_mode, "nonzero") == 0;
    auto take = [&](TraceEdges& e) {
        tgt_s = e.tgt_s;
        src_t = e.src_t;
        tgt_t = e.tgt_t;
        te_t = e.te_t;
        out_counts = e.out_counts;
        in_counts = e.in_counts;
    };
    bool have_edges = false;
    if (te.is_cuda() && n * n < (1LL << 31) && !nonzero_mode) {
        auto e = trace_edges_i32(te, cutoff);
        if (e.tgt_s.defined()) {
            take(e);
            have_edges = true;
        }
    } else if (te.is_cuda()) {
        // the mask, its nonzero lists in both orders (a contiguous copy of the transposed mask at most) and the values
        const float cut = static_cast<float>(cutoff);
        auto counts = torch::zeros({2, std::max<int64_t>(n, 1)}, i32);
        if (n > 0)
            edge_count_kernel<<<(unsigned)n, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
                te.data_ptr<float>(), (int)n, cut, counts[0].data_ptr<int32_t>(), counts[1].data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int64_t E = counts[0].sum(torch::kInt64).item<int64_t>();
        counts = torch::Tensor();
        // (the mask, its transposed copy, the int64 nonzero lists in both orders, the values and the counts, in
        // segments)
        if (trace_blocks_fit(dev, {n * n, n * n, 16 * E, 16 * E, 4 * E, 8 * n, 8 * n}, false, true)) {
            auto mask = te.gt(cutoff);
            mask.fill_diagonal_(false);
            source_major = torch::nonzero(mask);
            auto target_major = torch::nonzero(mask.t());
            mask = torch::Tensor();
            src_s = source_major.select(1, 0);
            tgt_s = source_major.select(1, 1);
            tgt_t = target_major.select(1, 0);
            src_t = target_major.select(1, 1);
            te_t = te.index({src_t, tgt_t});
            out_counts = torch::bincount(src_s, {}, n);
            in_counts = torch::bincount(tgt_t, {}, n);
            have_edges = true;
        }
    }
    // L, the largest list and the rows give the workspace of one variable of a batch (per_var_of below); the
    // device bytes that the call needs after the edges besides the lists and the data
    auto one_var_bytes = [&](int64_t d_max, int64_t rows) {
        return 4 * (17 * L + 12 * (int64_t)ce_cap((int)L) + 64) + 12 * d_max + rows * 4 + ((rows + 31) / 32) * 8;
    };
    if (!have_edges) {
        auto e = trace_edges_tiled(te, cutoff, dev, one_var_bytes(n, n) + 40 * n);
        take(e);
    }

    // Source and target lists (variables with edges, ascending; their partners in edge order).
    auto out_vars = torch::nonzero(out_counts).reshape(-1);
    auto in_vars = torch::nonzero(in_counts).reshape(-1);
    const int64_t n_out = out_vars.numel(), n_in = in_vars.numel();
    auto outte = torch::zeros({n}, f32);
    auto inte = torch::zeros({n}, f32);
    // the four float64 entropies of every source with targets and of every target with sources (ascending), for
    // the check of the keys of tenex/inference/trace.py
    auto out_ent = torch::zeros({0}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    auto in_ent = torch::zeros({0}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    if (n_out == 0 && n_in == 0) {
        return {src_t.contiguous(), tgt_t.contiguous(), te_t.contiguous(), outte, inte, out_ent, in_ent};
    }

    // One-byte bins with values in [0, 255] (the bins of the native backend) are read where they are, as
    // uint8; the hash and entropy kernels take the same integer values as from a copy. Other bins go to the
    // device in int16 (int32 when a value lies outside [-32768, 32767]; bins in host memory as uint8 when every
    // value lies in [0, 255]), compacted when the memory is tight, and in windows of time steps when even the rows
    // with edges do not fit (the hashes are those of the whole rows).
    const bool on_host = !bins.is_cuda();
    const auto range = torch::aminmax(bins);
    const int64_t min_val = std::get<0>(range).item<int64_t>();
    const int64_t max_val = std::get<1>(range).item<int64_t>();
    TORCH_CHECK(min_val >= INT32_MIN && max_val <= INT32_MAX, "bins must hold values in the int32 range; got ",
                min_val, " to ", max_val);
    const bool in_place = !on_host && (bins.scalar_type() == torch::kUInt8 || bins.scalar_type() == torch::kInt8) &&
                          min_val >= 0 && bins.is_contiguous();
    const bool small = min_val >= -32768 && max_val < 32768;
    const auto data_type = on_host && min_val >= 0 && max_val <= 255 ? torch::kUInt8
        : small ? torch::kInt16 : torch::kInt32;
    const int64_t elem_bytes = (int64_t)c10::elementSize(data_type);
    const int64_t n_edges = tgt_t.numel(), n_listed = n_out + n_in;
    const int64_t d_max = torch::maximum(out_counts.max(), in_counts.max()).item<int64_t>();
    // the lists (at most 24 bytes for each edge and each listed variable), the four float64 entropies of each
    // listed variable and the workspace of a batch of one variable (per_var_of below with every row and the longest
    // list)
    // The blocks that the call makes after the copy of the data, in order and held at one time: the int32 rows,
    // variables and counts with the int64 offsets of the source lists and of the target lists, the four float64
    // entropies of the listed variables of each side, and a batch of one variable with the longest list
    // (staged_batch_blocks, the larger of OutTE and InTE).
    std::vector<int64_t> later_blocks{4 * n_edges, 4 * n_out, 4 * n_out, 8 * (n_out + 1),
                                      4 * n_edges, 4 * n_in, 4 * n_in, 8 * (n_in + 1), 32 * n_out, 32 * n_in};
    {
        const bool tensor = staged_tensor_mode(data_type, n, max_val, dev.index());
        const auto outte_blocks = staged_batch_blocks(1, d_max, std::min<int64_t>(n, d_max), n, L, tau, true, true,
                                                      tensor, data_type);
        const auto inte_blocks = staged_batch_blocks(1, d_max, std::min<int64_t>(n, d_max), n, L, tau, false, true,
                                                     tensor, data_type);
        const auto& batch = tnx_pt::memory::shared_segment_bytes(outte_blocks) >=
                tnx_pt::memory::shared_segment_bytes(inte_blocks) ? outte_blocks : inte_blocks;
        later_blocks.insert(later_blocks.end(), batch.begin(), batch.end());
    }
    // (blocks of the data, then the blocks above)
    const auto with_later = [&](std::vector<int64_t> first) {
        first.insert(first.end(), later_blocks.begin(), later_blocks.end());
        return first;
    };
    // The target-major targets and values are outputs only: they go to host memory when the device cannot hold
    // them beside the rest of the call (its lists, one variable and one window of the rows with edges).
    if (!trace_blocks_fit(dev, with_later({tgt_t.numel() * (int64_t)tgt_t.element_size(),
                                           te_t.numel() * (int64_t)te_t.element_size(), (HG_WIN + tau) * n * elem_bytes}),
                          false, true)) {
        tgt_t = tgt_t.cpu();
        te_t = te_t.cpu();
    }
    // The copy of every gene (none when the bins have that type and layout already) when it fits in trace_room
    // beside what the call needs next; else, and when the copy runs out of memory, only the genes with edges
    // and their partners, when those fit; else the windows. The values are the same.
    const auto whole_copy_fits = [&]() {
        if (!on_host && bins.scalar_type() == data_type && bins.is_contiguous()) return true;
        return trace_blocks_fit(dev, with_later({n * T * elem_bytes}));
    };
    // the rows `rows_cpu` (every row when undefined) of host bins on the device in the type of the hashes: copied
    // as they are when they have that type, else in blocks of rows of their own type converted on the device, as
    // many rows as the room holds beside the copy and what the call needs next (at least one)
    auto upload_rows = [&](const torch::Tensor& rows_cpu) {
        const int64_t k = rows_cpu.defined() ? rows_cpu.numel() : n;
        auto out = torch::empty({k, T}, torch::TensorOptions().dtype(data_type).device(dev));
        if (!rows_cpu.defined() && bins.scalar_type() == data_type && bins.is_contiguous()) {
            out.copy_(bins);
            return out;
        }
        const int64_t row_bytes = std::max<int64_t>(1, T * (int64_t)bins.element_size());
        // (the most rows whose block of their own type fits beside the copy and the blocks that come later, at
        // least one)
        int64_t block = 1, above = k;
        while (block < above) {
            const int64_t middle = block + (above - block + 1) / 2;
            if (trace_blocks_fit(dev, with_later({middle * row_bytes}), false)) block = middle;
            else above = middle - 1;
        }
        for (int64_t r = 0; r < k; r += block) {
            const int64_t m = std::min(block, k - r);
            auto part = rows_cpu.defined() ? bins.index_select(0, rows_cpu.narrow(0, r, m)) : bins.narrow(0, r, m);
            out.narrow(0, r, m).copy_(part.contiguous().to(dev));
        }
        return out;
    };
    torch::Tensor data, remap;
    WindowSource window;
    bool streamed = false;
    if (in_place) {
        data = bins.scalar_type() == torch::kInt8 ? bins.view(torch::kUInt8) : bins;
        last_plan.data = "in_place";
    } else if (whole_copy_fits()) {
        try {
            data = on_host ? upload_rows(torch::Tensor()) : bins.to(data_type).contiguous();
            last_plan.data = "copy";
        } catch (const c10::OutOfMemoryError&) {
            // the room counts the unused cache, whose pieces can be too small for the copy: the compact copy below
            last_plan.retries += 1;
        }
    }
    if (!data.defined()) {
        // the genes with edges and their partners: a source has targets and a target has sources, so they are the
        // genes with an edge in either direction (ascending)
        auto ref = torch::nonzero((out_counts > 0).logical_or(in_counts > 0)).reshape(-1);
        remap = torch::full({n}, -1, i64);
        remap.index_put_({ref}, torch::arange(ref.numel(), i64));
        const int64_t n_ref = ref.numel();
        // the compact copy and, on the device, the gathered rows in their own type before the conversion
        const int64_t gathered = (on_host ? T : n_ref * T) * (int64_t)bins.element_size();
        if (trace_blocks_fit(dev, with_later(on_host ? std::vector<int64_t>{n_ref * T * elem_bytes, gathered}
                                                     : std::vector<int64_t>{gathered, n_ref * T * elem_bytes}))) {
            try {
                data = on_host ? upload_rows(ref.cpu()) : bins.index_select(0, ref).to(data_type).contiguous();
                last_plan.data = "compact";
            } catch (const c10::OutOfMemoryError&) {
                // the windows below
                last_plan.retries += 1;
            }
        }
        if (!data.defined()) {
            // Windows of the rows with edges: as many time steps as give one launch of the hashes at least the
            // blocks that the device holds at once for the batch that the rest of the room takes (a multiple of
            // HG_WIN, at most every step); the batches then take what remains.
            streamed = true;
            window.bins = bins;
            window.ref = on_host ? ref.cpu() : ref;
            int multiprocessors = 0, threads_sm = 0;
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, dev.index()));
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev.index()));
            const int64_t resident = (int64_t)multiprocessors * std::max(1, threads_sm / (HG_WARPS * 32));
            // the blocks of a window of `steps` time steps: the rows in the type of the hashes, and on the device the
            // rows gathered in their own type while a batch is held
            const int64_t max_steps = (T + HG_WIN - 1) / HG_WIN * HG_WIN;
            const auto window_blocks = [&](int64_t steps) {
                const int64_t cols = std::min<int64_t>(T, steps + tau);
                std::vector<int64_t> blocks{n_ref * cols * elem_bytes};
                if (!on_host) blocks.push_back(n_ref * cols * (int64_t)bins.element_size());
                return with_later(blocks);
            };
            // the smallest unit: one window of HG_WIN steps beside the lists, the entropies and a batch of one
            // variable, against the memory that the process can take (the test switch bounds the plans only)
            require_trace_room(
                window_blocks(HG_WIN), dev.index(),
                " for one variable of " + std::to_string(L) + " lag pairs and one window of " +
                    std::to_string(HG_WIN) + " time steps of the " + std::to_string(n_ref) + " genes with edges");
            const int64_t room = trace_room(dev);
            const int64_t per_col = n_ref * (elem_bytes + (on_host ? 0 : (int64_t)bins.element_size()));
            const int64_t per_var = one_var_bytes(d_max, n_ref);
            const int64_t unit = (HG_WIN + tau) * per_col + per_var;
            const int64_t batch = std::max<int64_t>(1, (room - unit) / std::max<int64_t>(per_var, 1) + 1);
            const int64_t groups = (std::min<int64_t>(batch, std::max(n_out, n_in)) + HG_VARS - 1) / HG_VARS;
            int64_t steps = HG_WIN * ((resident + groups - 1) / groups);
            steps = std::min(max_steps, std::max<int64_t>(HG_WIN, steps));
            // within the room beside what comes later: the most steps (in units of HG_WIN, at most the steps above)
            // whose window blocks fit, at least HG_WIN
            {
                int64_t low = 1, high = steps / HG_WIN;
                while (low < high) {
                    const int64_t middle = low + (high - low + 1) / 2;
                    if (trace_blocks_fit(dev, window_blocks(middle * HG_WIN), false)) low = middle;
                    else high = middle - 1;
                }
                steps = low * HG_WIN;
            }
            window.steps = steps;
            window.cols = std::min<int64_t>(T, steps + tau);
            last_plan.data = "windows";
            last_plan.window_steps = steps;
            // (the windows of a batch: those of the L + tau steps of OutTE, the more of the two)
            last_plan.windows = (L + tau + steps - 1) / steps;
            window.window = torch::empty({n_ref, window.cols}, torch::TensorOptions().dtype(data_type).device(dev));
            if (on_host)
                window.stage = torch::empty({n_ref * window.cols},
                                            torch::TensorOptions().dtype(data_type).pinned_memory(true));
        }
    }
    if (!streamed) {
        // the smallest unit: the lists, the entropies and a batch of one variable beside the data
        require_trace_room(later_blocks, dev.index(),
                           " for one variable of " + std::to_string(L) + " lag pairs beside the copy of the data");
    }
    auto data_flat = streamed ? torch::Tensor() : data.reshape(-1);
    auto at_remap = [&](const torch::Tensor& ids) {
        return remap.defined() ? remap.index({ids.to(torch::kInt64)}) : ids;
    };
    const int64_t n_rows = streamed ? window.window.size(0) : data.size(0);
    const int64_t row_len = streamed ? window.cols : T;
    // int32 segment offsets of a batch (4 segments of L keys for each variable), a bound of correctness
    const int64_t max_vars = std::max<int64_t>(1, (static_cast<int64_t>(INT_MAX)) / (4 * std::max<int64_t>(L, 1)));

    // float64: (h0 - h2) + (h3 - h1) is exactly 0 when the pairs of entropies are equal
    auto combine = [&](torch::Tensor& ent, int64_t count) {
        auto e = ent.view({count, 4});
        return ((e.select(1, 0) - e.select(1, 2)) + (e.select(1, 3) - e.select(1, 1)))
            .clamp_min(0.0).to(torch::kFloat32);
    };
    // the rows of a window gathered on the device in their own type, allocated while a batch is held
    const int64_t window_held = streamed && !on_host ? window.window.size(0) * window.cols * (int64_t)bins.element_size()
                                                     : 0;
    // (`batches`: the count of launches of the plan of the call, last_trace_plan. `fits(s, bs)`: whether the launch
    // of the variables s .. s + bs - 1 fits the device as its blocks are, when the launch can say so (the staged
    // hashes): each launch then takes the most variables that fit, so that no batch is refused or runs out of memory
    // and made smaller; else the batches follow the bytes of a variable, made smaller after a refusal or a failure.)
    auto run_batches = [&](int64_t count, int64_t per_var_base, int64_t& batches, auto launch,
                           const std::function<bool(int64_t, int64_t)>& fits = {}) {
        auto ent = torch::empty({count * 4}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
        int64_t per_var_bytes = per_var_base;
        int64_t batch = trace_batch(dev, per_var_bytes, max_vars, window_held);
        int64_t s = 0;
        // (with `fits`: the most variables of a launch after a launch that the device refused or ran out of memory
        // in, so that the next launch is smaller than that one)
        int64_t cap = max_vars;

        while (s < count) {
            int64_t bs = std::min(batch, count - s);
            if (fits) {
                // the most variables from s whose launch fits (its blocks grow with the variables), at least one
                int64_t low = 1, high = std::min(cap, count - s);
                if (fits(s, high)) {
                    low = high;
                } else {
                    while (low < high) {
                        const int64_t middle = low + (high - low + 1) / 2;
                        if (fits(s, middle)) low = middle;
                        else high = middle - 1;
                    }
                }
                bs = low;
            }
            bool smaller = false;
            try {
                if (trace_refuse_launches > 0 && bs > 1) {
                    --trace_refuse_launches;
                    throw tenex_memory::DeviceRefusal("a TRACE launch of " + std::to_string(bs) +
                                                      " variables refused by the hook trace_refuse_launches");
                }
                ent.narrow(0, s * 4, bs * 4).copy_(launch(static_cast<int>(s), static_cast<int>(bs)));
                s += bs;
                batches += 1;
            } catch (const tenex_memory::DeviceRefusal& error) {
                // a batch whose blocks the device cannot hold is refused before any of them is made: a smaller one;
                // the refusal of one variable goes to the caller
                if (bs <= 1) throw;
                smaller = true;
                last_plan.retry_reason = std::string(error.what()).substr(0, 600);
            } catch (const c10::OutOfMemoryError& error) {
                // (the device took less than its free memory shows, beside another context): a smaller batch too
                if (bs <= 1) throw;
                smaller = true;
                last_plan.retry_reason = std::string(error.what()).substr(0, 600);
            }
            if (smaller) {
                last_plan.retries += 1;
                cap = std::max<int64_t>(1, bs / 2);
                // at most half of the batch that did not fit
                per_var_bytes = per_var_bytes > INT64_MAX / 2 ? INT64_MAX : per_var_bytes * 2;
                batch = std::max<int64_t>(1, std::min(trace_batch(dev, per_var_bytes, max_vars, window_held), bs / 2));
            }
        }
        return ent;
    };

    // The hook trace_hash=window selects the window-major kernels on start descriptors (the same keys); they read the
    // rows on the device, so the windows of the data keep the staged kernels.
    const char* hash_mode = tenex_hooks::get("trace_hash");
    if (hash_mode && strcmp(hash_mode, "window") == 0 && !streamed) {
        auto offsets_of = [&](const torch::Tensor& counts) {
            auto d_vals = counts.to(torch::kInt32);
            auto d_offsets = torch::zeros({d_vals.numel() + 1}, i32);
            d_offsets.narrow(0, 1, d_vals.numel()).copy_(torch::cumsum(d_vals, 0, torch::kInt32));
            return std::make_pair(d_vals, d_offsets);
        };
        const int64_t per_var_base = L * 4 * 17;
        if (n_out > 0) {
            auto targets = at_remap(tgt_s.to(torch::kInt64));
            auto yf = targets * T + tau, yp = targets * T, xp = at_remap(out_vars) * T;
            const auto lists = offsets_of(out_counts.index({out_vars}));
            const torch::Tensor d_vals = lists.first, d_offsets = lists.second;
            auto ent = run_batches(n_out, per_var_base, last_plan.out_batches, [&](int s, int bs) {
                return fused_outte_4way_launch(data_flat, yf, yp, xp, d_vals, d_offsets, s, bs, static_cast<int>(L));
            });
            outte.index_put_({out_vars}, combine(ent, n_out));
            out_ent = ent;
        }
        if (n_in > 0) {
            auto sources = at_remap(src_t.to(torch::kInt64));
            auto yp = sources * T, xf = at_remap(in_vars) * T + tau, xp = at_remap(in_vars) * T;
            const auto lists = offsets_of(in_counts.index({in_vars}));
            const torch::Tensor d_vals = lists.first, d_offsets = lists.second;
            auto ent = run_batches(n_in, per_var_base, last_plan.in_batches, [&](int s, int bs) {
                return fused_inte_4way_launch(data_flat, yp, xf, xp, d_vals, d_offsets, s, bs, static_cast<int>(L));
            });
            inte.index_put_({in_vars}, combine(ent, n_in));
            in_ent = ent;
        }
        return {src_t.contiguous(), tgt_t.contiguous(), te_t.contiguous(), outte, inte, out_ent, in_ent};
    }

    // Staged hashes: the lists as int32 row indices (targets of each source, sources of each target, ascending),
    // int64 offsets with a host copy for the batch sizes; the source-major edge list is not needed after that.
    struct Lists { torch::Tensor rows, var_rows, d_vals, offsets; std::vector<int64_t> host; int64_t d_max = 0; };
    auto lists_of = [&](const torch::Tensor& partners, const torch::Tensor& vars, const torch::Tensor& counts) {
        Lists l;
        l.rows = at_remap(partners).to(torch::kInt32);
        l.var_rows = at_remap(vars).to(torch::kInt32);
        auto d = counts.index({vars});
        l.d_vals = d.to(torch::kInt32);
        l.offsets = torch::zeros({vars.numel() + 1}, i64);
        l.offsets.narrow(0, 1, vars.numel()).copy_(torch::cumsum(d, 0, torch::kInt64));
        auto h = l.offsets.cpu();
        l.host.assign(h.data_ptr<int64_t>(), h.data_ptr<int64_t>() + h.numel());
        for (size_t i = 1; i < l.host.size(); i++) l.d_max = std::max(l.d_max, l.host[i] - l.host[i - 1]);
        return l;
    };
    Lists out_lists, in_lists;
    if (n_out > 0) out_lists = lists_of(tgt_s, out_vars, out_counts);
    if (n_in > 0) in_lists = lists_of(src_t, in_vars, in_counts);
    src_s = torch::Tensor();
    tgt_s = torch::Tensor();
    source_major = torch::Tensor();
    // the value range of the data, once (the InTE own-state histogram; the windows take that of the bins)
    int64_t vmin = min_val, vmax = max_val;
    if (!streamed) {
        const auto data_range = torch::aminmax(data_flat);
        vmin = std::get<0>(data_range).item<int64_t>();
        vmax = std::get<1>(data_range).item<int64_t>();
    }
    const WindowSource* source = streamed ? &window : nullptr;
    // the variables start .. start + count - 1 in pieces of fewer than 2^30 list entries (int32 ranks)
    auto staged_batches = [&](const Lists& l, int start, int count, bool out) {
        std::vector<torch::Tensor> parts;
        int s = start;
        while (s < start + count) {
            int e = s + 1;
            while (e < start + count && l.host[e + 1] - l.host[s] < (1LL << 30)) e++;
            parts.push_back(staged_4way_batch(data_flat, row_len, n_rows, l.rows, l.var_rows, l.d_vals, l.offsets,
                                              l.host.data(), s, e - s, static_cast<int>(L),
                                              static_cast<int>(tau), out, vmin, vmax, source));
            s = e;
        }
        return parts.size() == 1 ? parts[0] : torch::cat(parts);
    };
    // whether the staged launch of the variables s .. s + bs - 1 of the lists `l` fits the device: each of its pieces
    // of fewer than 2^30 list entries (staged_batches) as staged_4way_batch checks it (staged_batch_plan,
    // check_capacity), within the test bound of the plans (the hook trace_workspace_bytes)
    const torch::ScalarType batch_type = streamed ? window.window.scalar_type() : data_flat.scalar_type();
    const int64_t plan_bound = [] {
        const char* env = tenex_hooks::get("trace_workspace_bytes");
        const long long bound = env && *env ? atoll(env) : 0;
        return static_cast<int64_t>(bound > 0 ? bound : 0);
    }();
    auto staged_fits = [&](const Lists& lists, bool out) {
        const Lists* l = &lists;
        return std::function<bool(int64_t, int64_t)>([&, l, out](int64_t s, int64_t bs) {
            int64_t p = s;
            // (the entropies of the earlier pieces of the launch, held while a later piece runs)
            int64_t held = 0;
            while (p < s + bs) {
                int64_t e = p + 1;
                while (e < s + bs && l->host[e + 1] - l->host[p] < (1LL << 30)) e++;
                StagedBatch plan = staged_batch_plan(l->host.data(), static_cast<int>(p), static_cast<int>(e - p),
                                                     n_rows, static_cast<int>(L), static_cast<int>(tau), out, vmin,
                                                     vmax, batch_type, dev.index(), source);
                if (held > 0) plan.blocks.insert(plan.blocks.begin(), held);
                held += 8 * 4 * (e - p);
                // (the check of the batch, check_capacity, within the test bound of the plans of the call,
                // the hook trace_workspace_bytes, as trace_room takes it)
                const int64_t need = tnx_pt::memory::blocks_need(plan.blocks, dev.index());
                if (plan_bound > 0 && need > plan_bound) return false;
                if (!tnx_pt::memory::check_capacity([&] { return need; }, dev.index()).fits) return false;
                p = e;
            }
            return true;
        });
    };
    auto per_var_of = [&](const Lists& l) {
        // hashes and work (8 L each), an allowance of 12 cap for the repeated-key lists (the counts take 4 cap),
        // CUB storage per segment; ranks and weights (12 bytes) per list entry; lists of the groups
        return 4 * (17 * L + 12 * (int64_t)ce_cap((int)L) + 64) + 12 * l.d_max +
               (n_rows * 4 + ((n_rows + 31) / 32) * 8) / HG_VARS;
    };

    // OutTE: each source with its targets.
    if (n_out > 0) {
        auto ent = run_batches(n_out, per_var_of(out_lists), last_plan.out_batches, [&](int s, int bs) {
            return staged_batches(out_lists, s, bs, true);
        }, staged_fits(out_lists, true));
        outte.index_put_({out_vars}, combine(ent, n_out));
        out_ent = ent;
        out_lists = Lists();
    }
    // InTE: each target with its sources.
    if (n_in > 0) {
        auto ent = run_batches(n_in, per_var_of(in_lists), last_plan.in_batches, [&](int s, int bs) {
            return staged_batches(in_lists, s, bs, false);
        }, staged_fits(in_lists, false));
        inte.index_put_({in_vars}, combine(ent, n_in));
        in_ent = ent;
    }
    return {src_t.contiguous(), tgt_t.contiguous(), te_t.contiguous(), outte, inte, out_ent, in_ent};
}

TENEX_KERNEL_CODE_MODULE(outte_4way_hash_kernel<uint8_t>);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(m);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, false, false);
    // (the stages of this extension in the registry of the process, whose groups its plans count; kernel_stack_bindings.h)
    tenex_stack::join_stage_registry();
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    // The refusal of a unit of TRACE that does not fit the memory of its device: typed, so that the retry of a stage
    // takes it as a refusal (tenex.inference.trace registers it with tenex._memory_plan.register_refusal_type when it
    // loads the module); local to this module, as the pseudotime extension registers the same C++ type.
    pybind11::register_local_exception<tenex_memory::DeviceRefusal>(m, "MemoryRefusalError", PyExc_ValueError);
    // The refusal of allocator settings whose segments the plans do not model (backend:cudaMallocAsync): a subclass of
    // tenex._memory_plan.UnsupportedAllocatorSettings, as the Python plans raise it.
    pybind11::register_local_exception<tenex_memory::UnsupportedAllocatorSettings>(
        m, "UnsupportedAllocatorSettings",
        pybind11::module_::import("tenex._memory_plan").attr("UnsupportedAllocatorSettings").ptr());
    // The share of the room of a device that the plans of this module count on (tenex/_memory_plan.py
    // set_plan_share: less while a stage runs again after the device ran out of memory).
    m.def("set_plan_share", [](int64_t device, int64_t share) { tnx_pt::memory::set_plan_share(device, share); });
    m.def("poly_hash_launch",               &poly_hash_launch);
    m.def("sorted_entropy_launch",          &sorted_entropy_launch);
    m.def("fused_hash_sort_entropy_launch", &fused_hash_sort_entropy_launch);
    m.def("fused_outte_4way_launch",        &fused_outte_4way_launch);
    m.def("fused_inte_4way_launch",         &fused_inte_4way_launch);
    m.def("state_keys_launch",              &state_keys_launch);
    m.def("state_collisions_launch",        &state_collisions_launch);
    m.def("state_check_launch",             &state_check_launch);
    m.def("state_check_bytes",              &state_check_bytes);
    m.def("trace_run",                      &trace_run,
          "TRACE in one call: edges, lists, descriptors and 4-way entropies on the device",
          py::arg("te"), py::arg("bins"), py::arg("cutoff"), py::arg("tau"), py::arg("device") = -1);
    // The plan of the last trace_run of the calling thread (TracePlan), read only: {"data", "out_batches",
    // "in_batches", "windows", "window_steps", "retries", and "retry_reason" after a retry}; empty before the first
    // call of the thread.
    m.def("last_trace_plan", []() {
        py::dict plan;
        if (last_plan.data.empty() && last_plan.out_batches == 0 && last_plan.in_batches == 0) return plan;
        plan["data"] = last_plan.data;
        plan["out_batches"] = last_plan.out_batches;
        plan["in_batches"] = last_plan.in_batches;
        plan["windows"] = last_plan.windows;
        plan["window_steps"] = last_plan.window_steps;
        plan["retries"] = last_plan.retries;
        if (!last_plan.retry_reason.empty()) plan["retry_reason"] = last_plan.retry_reason;
        return plan;
    });
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {{"trace_run", 4, nullptr}});
}
