"""
Global-memory kernel for Transfer Entropy — fallback for pairs exceeding SMEM budget.

Problems solved vs Adaptive-SMEM kernel (kernels/adaptive_smem.py)
---------------------------------------------------------
1. Overflow scatter_add bottleneck:
   - compute_te_scatter_add uses b_max³ tensors (584 MB for CeNGEN)
   - PyTorch TE formula on 584 MB tensors = ~5 GB intermediate global-memory traffic
   - GMEM kernel: dedicated CUDA kernel, per-pair global-memory cnt3 via prefix-sum offset table
     → marginals only in SMEM (≤ 22 KB, always fits 48 KB default SMEM)
     → global-memory traffic: ~5 GB → ~200 MB (~25× reduction)

2. bin_arrs int32 → int8 (optional, for b_max ≤ 127):
   - 4× smaller bin_arrs memory (9 GB → 2.3 GB for CeNGEN full set)
   - 4× less global-memory bandwidth during Phase 1 (histogram building)
   - Better L2 cache utilization

Kernel design
-------------
Grid:  (n_overflow,) — one block per overflow pair
Block: (BLOCK,)      — power of 2, 128–1024

SMEM layout (marginals only — cnt3 stays in global memory):
  [0             .. b_t²×4)       : float cnt2a[b_t*b_t]
  [b_t²×4         .. +b_tb_s×4)    : float cnt2b[b_t*b_s]
  [+b_tb_s×4       .. +b_t×4)      : float cnt1[b_t]
  [+b_t×4         .. +WARPS×4)   : float warp_buf[WARPS]

Max SMEM (b_t=b_s=53): 53²×8 + 53×4 + 32×4 = 22,472 + 212 + 128 = 22,812 B < 48 KB ✓

Phase 1: atomicAdd to global-memory cnt3 (per-pair region)
Phase 2: sequential read global-memory cnt3 → marginals in SMEM
Phase 3: sequential read global-memory cnt3 + SMEM marginals → TE formula → warp reduction
"""


import threading
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tenex.kernels import device_shared_limit as _device_shared_limit

# ── CUDA source ────────────────────────────────────────────────────────────────

_CUDA_SRC_GMEM = r"""#include "device_calls_api.h"

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <math.h>

// ── Warp-level sum reduction ─────────────────────────────────────────────────
__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v,  8);
    v += __shfl_down_sync(0xffffffff, v,  4);
    v += __shfl_down_sync(0xffffffff, v,  2);
    v += __shfl_down_sync(0xffffffff, v,  1);
    return v;
}

// Class execution of the torch-backend histogram TE kernels (Full-SMEM and
// Adaptive-SMEM). It gives the same bits as te_smem_kernel* and
// te_adaptive_smem_kernel*: every count is an exact integer, and the TE sum of
// each pair visits its nonzero cells in the order of the threads of the
// established kernels, followed by their reduction tree.
//   * The most frequent bin of each source over the present positions is not
//     counted. Its column follows exactly from the target pair marginal:
//     count3[a, d] = count2a(a) - sum_{c != d} count3[a, c].
//   * The target pair marginal, count1 and the occupied (future, past) rows of
//     a target are built once; counts are kept only for the occupied rows.
//   * One launch for each (target class, source class), with P <= 256 threads
//     per block replaying the TE loop of a block of V = block_size threads.
//   * A block takes one target and up to kSources sources.
//   * Per pair, one pass over the occupied rows (a group of lanes per row) derives the dominant column, adds the
//     (past, source) marginal and marks the nonzero cells in one bit mask per replayed thread; the TE sum of
//     replayed thread v then visits exactly its nonzero cells v + k V in increasing k, which are the cells with
//     a term in the established loop, in the same order. The sum resets each visited cell, so count3 needs no
//     clearing between pairs.
// The test hook histogram_te=established selects the established kernels;
// The source position lists follow the device memory available to the call
// (passes of sources when they do not all fit); the hook histogram_list_bound_mb
// sets their bytes for the tests (0 allowed; the result depends on neither).
// This header is included after the warp_reduce_sum of the including file.
#pragma once

#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <map>
#include <vector>

#include "test_hooks.h"

namespace te_classes {

constexpr int kSources = 32;
constexpr int64_t kExactLimit = 1LL << 24;
constexpr int kPrepBlock = 256;

// floor(n / d) for 0 <= n < 2^16 and 1 <= d <= 256, from m = ceil(2^24 / d): n m / 2^24 exceeds n / d by less
// than n / 2^24 < 1 / 256 <= 1 / d, which never reaches the next integer.
__device__ __forceinline__ int small_quotient(int n, unsigned int m) {
    return static_cast<int>((static_cast<unsigned long long>(static_cast<unsigned int>(n)) * m) >> 24);
}

__host__ __device__ __forceinline__ unsigned int small_divisor_multiplier(int d) {
    return static_cast<unsigned int>(((1u << 24) + static_cast<unsigned int>(d) - 1u) / static_cast<unsigned int>(d));
}

inline bool established_requested() {
    const char* value = tenex_hooks::get("histogram_te");
    return value != nullptr && std::string(value) == "established";
}

// The test hook histogram_list_bound_mb: the bytes the position lists of one pass may take, or -1
// when it is unset (the lists are then planned from the device memory available to the call). The values do not
// depend on it.
inline int64_t list_override_bytes() {
    const char* value = tenex_hooks::get("histogram_list_bound_mb");
    if (value == nullptr || *value == '\0') return -1;
    char* end = nullptr;
    const double megabytes = std::strtod(value, &end);
    TORCH_CHECK(end != value && *end == '\0' && megabytes >= 0.0,
                "the hook histogram_list_bound_mb must be a non-negative number");
    return static_cast<int64_t>(megabytes * 1024.0 * 1024.0);
}

// The device memory that new PyTorch allocations of the current device can take for a plan of `needed` bytes: the
// free memory, within the memory fraction of this process (torch.cuda.set_per_process_memory_fraction) less what
// the caching allocator holds. When that is short of `needed`, the unused cached memory is released first.
inline int64_t available_device_bytes(int64_t needed) {
    // (the statistics of the PyTorch allocator need its initialization, which PyTorch makes lazily at the first CUDA
    // operation of the process: before it they raise "Invalid device argument")
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    const auto measure = [&]() {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(static_cast<c10::DeviceIndex>(device));
        const int64_t reserved = stats.reserved_bytes[0].current;
        const double fraction = c10::cuda::CUDACachingAllocator::getMemoryFraction(static_cast<c10::DeviceIndex>(device));
        const int64_t allowed = static_cast<int64_t>(fraction * static_cast<double>(total_bytes)) - reserved;
        return std::max<int64_t>(0, std::min<int64_t>(static_cast<int64_t>(free_bytes), allowed));
    };
    int64_t available = measure();
    if (available < needed) {
        c10::cuda::CUDACachingAllocator::emptyCache();
        available = measure();
    }
    return available;
}

template <typename Bin>
__global__ void bins_in_use_kernel(const Bin* __restrict__ bins, int64_t row_length, int32_t* __restrict__ n_per_var) {
    __shared__ int largest;
    if (threadIdx.x == 0) largest = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(blockIdx.x) * row_length;
    int local = 0;
    for (int64_t p = threadIdx.x; p < row_length; p += blockDim.x) local = max(local, static_cast<int>(row[p]));
    atomicMax(&largest, local);
    __syncthreads();
    if (threadIdx.x == 0) n_per_var[blockIdx.x] = largest + 1;
}

template <typename Bin>
__global__ void dominant_bin_kernel(
    const Bin* __restrict__ bins, const int32_t* __restrict__ n_per_var, int64_t row_length, int64_t effective,
    int32_t* __restrict__ dominant, int64_t* __restrict__ others) {
    extern __shared__ int32_t histogram[];
    const int gene = blockIdx.x;
    const int b = n_per_var[gene];
    for (int index = threadIdx.x; index < b; index += blockDim.x) histogram[index] = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) atomicAdd(&histogram[static_cast<int>(row[p])], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int index = 1; index < b; ++index) {
            if (histogram[index] > histogram[best]) best = index;
        }
        dominant[gene] = best;
        others[gene] = effective - histogram[best];
    }
}

template <typename Bin>
__global__ void target_pair_count_kernel(
    const Bin* __restrict__ bins, const int32_t* __restrict__ n_per_var, const int64_t* __restrict__ pair_offsets,
    int64_t row_length, int64_t effective, int64_t lag, int32_t* __restrict__ count2) {
    extern __shared__ int32_t counts[];
    const int gene = blockIdx.x;
    const int b = n_per_var[gene];
    const int b2 = b * b;
    for (int index = threadIdx.x; index < b2; index += blockDim.x) counts[index] = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        atomicAdd(&counts[static_cast<int>(row[p + lag]) * b + static_cast<int>(row[p])], 1);
    }
    __syncthreads();
    int32_t* out = count2 + pair_offsets[gene];
    for (int index = threadIdx.x; index < b2; index += blockDim.x) out[index] = counts[index];
}

// Target pair counts in global memory, for genes with too many bins for the shared-memory version; count2 is
// zeroed by the caller.
template <typename Bin>
__global__ void target_pair_count_global_kernel(
    const Bin* __restrict__ bins, const int32_t* __restrict__ n_per_var, const int64_t* __restrict__ pair_offsets,
    int64_t row_length, int64_t effective, int64_t lag, int32_t* __restrict__ count2) {
    const int gene = blockIdx.x;
    const int b = n_per_var[gene];
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    int32_t* out = count2 + pair_offsets[gene];
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        atomicAdd(&out[static_cast<int>(row[p + lag]) * b + static_cast<int>(row[p])], 1);
    }
}

// Offsets of the target pair marginals (b_g^2 counts per gene); one thread, n_vars is small.
__global__ void pair_offsets_kernel(const int32_t* __restrict__ n_per_var, int n_vars, int64_t* __restrict__ offsets) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t total = 0;
    for (int gene = 0; gene < n_vars; ++gene) {
        offsets[gene] = total;
        total += static_cast<int64_t>(n_per_var[gene]) * n_per_var[gene];
    }
    offsets[n_vars] = total;
}

__global__ void occupied_count_kernel(
    const int32_t* __restrict__ n_per_var, const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2, int n_vars, int64_t* __restrict__ occupied) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= n_vars) return;
    const int b = n_per_var[gene];
    const int32_t* counts = count2 + pair_offsets[gene];
    int n = 0;
    for (int a = 0; a < b * b; ++a) n += counts[a] != 0;
    occupied[gene] = n;
}

__global__ void occupied_rows_kernel(
    const int32_t* __restrict__ n_per_var, const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2, const int64_t* __restrict__ row_offsets, int n_vars,
    int16_t* __restrict__ rows) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= n_vars) return;
    const int b = n_per_var[gene];
    const int32_t* counts = count2 + pair_offsets[gene];
    int16_t* out = rows + row_offsets[gene];
    int n = 0;
    for (int a = 0; a < b * b; ++a) {
        if (counts[a] != 0) out[n++] = static_cast<int16_t>(a);
    }
}

template <typename Bin>
__global__ void source_list_kernel(
    const Bin* __restrict__ bins, const int32_t* __restrict__ dominant, const int64_t* __restrict__ list_offsets,
    const uint8_t* __restrict__ use_list, int64_t row_length, int64_t effective, uint32_t* __restrict__ list) {
    __shared__ unsigned int position;
    const int gene = blockIdx.x;
    if (!use_list[gene]) return;
    if (threadIdx.x == 0) position = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    const int d = dominant[gene];
    uint32_t* out = list + list_offsets[gene];
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        const int value = static_cast<int>(row[p]);
        if (value != d) {
            // Entry order is free: the counts are integer sums.
            const unsigned int slot = atomicAdd(&position, 1u);
            out[slot] = static_cast<uint32_t>(p) | (static_cast<uint32_t>(value) << 24);
        }
    }
}

// Output of a pair: the pair-free index range [out_lo, out_hi) of target * (n_vars - 1) + source_local (or of the
// cross index of two row blocks), or the position of the pair in a pairs tensor through a (target slot, source
// slot) map (-1: not requested).
struct Output {
    float* te;
    int64_t out_lo;
    int64_t out_hi;
    const int32_t* target_slot;
    const int32_t* source_slot;
    const int64_t* pair_map;
    int64_t n_source_slots;
    int cross_targets;          // > 0: rows [0, cross_targets) are the targets and the rest the sources;
                                // pair = target * (n_vars - cross_targets) + (source - cross_targets)
};

template <typename Bin, bool FullOrder, int P, int J, int MinBlocks>
__global__ void __launch_bounds__(P, MinBlocks) class_te_kernel(
    const Bin* __restrict__ bins, const int32_t* __restrict__ n_per_var, const int32_t* __restrict__ dominant,
    const int64_t* __restrict__ list_offsets, const uint8_t* __restrict__ use_list, const uint32_t* __restrict__ list,
    const int64_t* __restrict__ pair_offsets, const int32_t* __restrict__ count2,
    const int64_t* __restrict__ row_offsets, const int16_t* __restrict__ occupied_rows,
    const uint8_t* __restrict__ dense, const int32_t* __restrict__ target_members, int n_targets,
    const int32_t* __restrict__ source_members, int n_class_sources, Output output, int n_vars, int64_t row_length,
    int64_t effective, int64_t lag, int global_bins, int use_cell_masks) {
    constexpr int V = P * J;
    const int n_chunks = (n_class_sources + kSources - 1) / kSources;
    const int64_t block = blockIdx.x;
    const int target = target_members[block / n_chunks];
    const int s0 = static_cast<int>(block % n_chunks) * kSources;
    const int s1 = min(n_class_sources, s0 + kSources);
    const int b_t = n_per_var[target];
    const int b_t2 = b_t * b_t;
    const int Bt = FullOrder ? global_bins : b_t;
    const int Bt2 = Bt * Bt;
    const bool is_dense = dense[target] != 0;
    const int R = is_dense ? b_t2 : static_cast<int>(row_offsets[target + 1] - row_offsets[target]);
    const int16_t* rows = occupied_rows + row_offsets[target];
    const int tid = threadIdx.x;

    int bs_max = 0;
    for (int index = s0; index < s1; ++index) bs_max = max(bs_max, n_per_var[source_members[index]]);
    // Shared layout: count2a [R] | count1 [b_t] | warp buffer [V/32] | count3 [R b_s] | count2b [b_t b_s] |
    // cell masks [V] (when use_cell_masks) | row information [Bt^2] (int16; non-dense targets).
    extern __shared__ unsigned char storage[];
    float* count2a = reinterpret_cast<float*>(storage);
    int32_t* count1 = reinterpret_cast<int32_t*>(count2a + R);
    float* warp_buffer = reinterpret_cast<float*>(count1 + b_t);
    int32_t* count3 = reinterpret_cast<int32_t*>(warp_buffer + V / 32);
    int32_t* count2b = count3 + R * bs_max;
    // Bit k of cell mask v marks a nonzero count3 cell at position v + k V of the index space.
    uint32_t* cell_masks = reinterpret_cast<uint32_t*>(count2b + b_t * bs_max);
    int16_t* row_info = reinterpret_cast<int16_t*>(cell_masks + (use_cell_masks ? V : 0));

    const int32_t* pair_counts = count2 + pair_offsets[target];
    for (int index = tid; index < b_t; index += P) count1[index] = 0;
    if (!is_dense) {
        // For every row of the index space: its slot, or -1 - (the next occupied row).
        for (int r = tid; r < Bt2; r += P) {
            const int future = r / Bt;
            const int past = r % Bt;
            const int a_low = future < b_t ? future * b_t + (past < b_t ? past : b_t) : b_t2;
            int low = 0;
            int high = R;
            while (low < high) {
                const int middle = (low + high) >> 1;
                if (rows[middle] < a_low) low = middle + 1; else high = middle;
            }
            int info;
            if (low < R && rows[low] == a_low && future < b_t && past < b_t) {
                info = low;
            } else if (low < R) {
                const int next = rows[low];
                info = -1 - ((next / b_t) * Bt + next % b_t);
            } else {
                info = -1 - Bt2;
            }
            row_info[r] = static_cast<int16_t>(info);
        }
    }
    __syncthreads();
    for (int slot = tid; slot < R; slot += P) {
        const int a = is_dense ? slot : rows[slot];
        const int32_t value = pair_counts[a];
        count2a[slot] = static_cast<float>(value);
        if (value) atomicAdd(&count1[a % b_t], value);
    }
    __syncthreads();
    float* count1f = reinterpret_cast<float*>(count1);
    for (int index = tid; index < b_t; index += P) count1f[index] = static_cast<float>(count1[index]);
    __syncthreads();

    const Bin* target_row = bins + static_cast<int64_t>(target) * row_length;
    const float n_samples = static_cast<float>(static_cast<int>(effective));
    const int lane = tid & 31;
    // Row pass geometry, fixed for the target: G lanes per occupied row (G a power of two, G R <= P) or, for
    // more rows than threads, one thread per row and several rows per thread. The rows of a thread, their
    // past bin and their row in the index space are kept in registers for all sources of the block.
    int group = 32;
    while (group > 1 && group * R > P) group >>= 1;
    const int group_lane = tid & (group - 1);
    const int row_stride = P / group;
    constexpr int kCachedRows = 2;
    int cached_past[kCachedRows];
    int cached_row[kCachedRows];
#pragma unroll
    for (int i = 0; i < kCachedRows; ++i) {
        const int slot = tid / group + i * row_stride;
        int a = 0;
        if (slot < R) a = is_dense ? slot : rows[slot];
        const int future = a / b_t;
        cached_past[i] = a - future * b_t;
        cached_row[i] = future * Bt + cached_past[i];
    }
    // The TE sum with cell masks reads every nonzero count3 cell and mask word once and sets it back to zero, so
    // count3 is cleared only below the extent that a pair without masks may have left nonzero.
    int dirty = R * bs_max;
    if (use_cell_masks) {
        for (int k = tid; k < V; k += P) cell_masks[k] = 0u;
    }
    constexpr int U = 4;                                      // entries per thread in flight in the counting
    for (int index = s0; index < s1; ++index) {
        const int source = source_members[index];
        if (source == target) continue;                       // the same for every thread of the block
        int64_t out_index;
        if (output.pair_map == nullptr) {
            const int64_t pair_id = output.cross_targets > 0
                ? static_cast<int64_t>(target) * (n_vars - output.cross_targets) + (source - output.cross_targets)
                : static_cast<int64_t>(target) * (n_vars - 1) + (source < target ? source : source - 1);
            if (pair_id < output.out_lo || pair_id >= output.out_hi) continue;
            out_index = pair_id - output.out_lo;
        } else {
            out_index = output.pair_map[static_cast<int64_t>(output.target_slot[target]) * output.n_source_slots +
                                        output.source_slot[source]];
            if (out_index < 0) continue;
        }
        const int b_s = n_per_var[source];
        const int Bs = FullOrder ? global_bins : b_s;
        const int cells = Bt2 * Bs;                           // at most 181^3, so int32 positions are exact
        const int extent = R * b_s;
        for (int k = tid; k < min(dirty, extent); k += P) count3[k] = 0;
        for (int k = tid; k < b_t * b_s; k += P) count2b[k] = 0;
        // Masks only when every cell of the pair has a bit (at most 32 cells per thread of the block).
        const bool masks = use_cell_masks && cells <= 32 * V;
        dirty = masks ? (dirty > extent ? dirty : 0) : max(dirty, extent);
        __syncthreads();
        const int d = dominant[source];
        if (use_list[source]) {
            const uint32_t* entries = list + list_offsets[source];
            const int n = static_cast<int>(list_offsets[source + 1] - list_offsets[source]);
            // U entries per thread in flight: all loads first, then the (order-free) integer atomics.
            for (int k0 = tid; k0 < n; k0 += U * P) {
                uint32_t entry[U];
                int future[U];
                int past[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    entry[u] = k0 + u * P < n ? __ldg(&entries[k0 + u * P]) : 0u;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    if (k0 + u * P < n) {
                        const int p = static_cast<int>(entry[u] & 0xFFFFFFu);
                        future[u] = static_cast<int>(__ldg(&target_row[p + lag]));
                        past[u] = static_cast<int>(__ldg(&target_row[p]));
                    }
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    if (k0 + u * P < n) {
                        const int slot = is_dense ? future[u] * b_t + past[u] : row_info[future[u] * Bt + past[u]];
                        atomicAdd(&count3[slot * b_s + static_cast<int>(entry[u] >> 24)], 1);
                    }
                }
            }
        } else {
            const Bin* source_row = bins + static_cast<int64_t>(source) * row_length;
            for (int64_t p = tid; p < effective; p += P) {
                const int other = static_cast<int>(__ldg(&source_row[p]));
                if (other == d) continue;
                const int future = static_cast<int>(__ldg(&target_row[p + lag]));
                const int past = static_cast<int>(__ldg(&target_row[p]));
                const int slot = is_dense ? future * b_t + past : row_info[future * Bt + past];
                atomicAdd(&count3[slot * b_s + other], 1);
            }
        }
        __syncthreads();
        // The dominant column from the exact integer subtraction, the (past, source) marginal count2b and the cell
        // masks, by G lanes per occupied row. Integer sums, so the thread mapping does not change any value.
        for (int i = 0; tid / group + i * row_stride < R; ++i) {
            const int slot = tid / group + i * row_stride;
            int past;
            int row;
            if (i < kCachedRows) {
                past = cached_past[0];
#pragma unroll
                for (int u = 1; u < kCachedRows; ++u) if (i == u) past = cached_past[u];
                row = cached_row[0];
#pragma unroll
                for (int u = 1; u < kCachedRows; ++u) if (i == u) row = cached_row[u];
            } else {
                const int a = is_dense ? slot : rows[slot];
                const int future = a / b_t;
                past = a - future * b_t;
                row = future * Bt + past;
            }
            int32_t* row3 = count3 + slot * b_s;
            int32_t rest = 0;
            for (int c = group_lane; c < b_s; c += group) if (c != d) rest += row3[c];
            // A group sits inside one warp; with G > 1 every thread has at most one row (G R <= P).
            const unsigned int group_mask = group == 32 ? 0xffffffffu
                : ((1u << group) - 1u) << (lane & ~(group - 1));
            for (int offset = group >> 1; offset > 0; offset >>= 1) {
                rest += __shfl_xor_sync(group_mask, rest, offset, group);
            }
            const int row_start = row * Bs;
            for (int c = group_lane; c < b_s; c += group) {
                int32_t value;
                if (c == d) {
                    // count2a holds the target pair count as an exact float.
                    value = static_cast<int32_t>(count2a[slot]) - rest;
                    row3[c] = value;
                } else {
                    value = row3[c];
                }
                if (value) {
                    atomicAdd(&count2b[past * b_s + c], value);
                    if (masks) {
                        const int cell = row_start + c;
                        atomicOr(&cell_masks[cell & (V - 1)], 1u << (cell / V));
                    }
                }
            }
        }
        __syncthreads();

        // Thread v of the established block (v = tid + j P) accumulates its cells v, v + V, ... in order,
        // skipping the rows without counts. The expression is that of the established kernels.
        float sums[J];
        if (masks) {
            // The nonzero cells of thread v in increasing order: the same terms, in the same order, as the scan.
            const unsigned int m_bs = small_divisor_multiplier(Bs);
            const unsigned int m_bt = small_divisor_multiplier(Bt);
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float te_local = 0.0f;
                const int v = tid + j * P;
                uint32_t m = cell_masks[v];
                cell_masks[v] = 0u;
                while (m) {
                    const int k = __ffs(m) - 1;
                    m &= m - 1u;
                    const int cell = v + k * V;                  // below 32 V <= 2^15
                    const int r = small_quotient(cell, m_bs);     // below Bt^2 < 2^16
                    const int other = cell - r * Bs;
                    const int future = small_quotient(r, m_bt);
                    const int past = r - future * Bt;
                    const int slot = is_dense ? (FullOrder ? future * b_t + past : r) : row_info[r];
                    float c3  = static_cast<float>(count3[slot * b_s + other]);
                    count3[slot * b_s + other] = 0;
                    float c2a = count2a[slot];
                    float c2b = static_cast<float>(count2b[past * b_s + other]);
                    float c1  = count1f[past];
                    float denom = c2a * c2b;
                    if (c3 > 0.0f && denom > 0.0f)
                        te_local += c3 * log2f(c3 * c1 / denom);
                }
                sums[j] = te_local;
            }
        } else {
            // The position (future, past, other) of the cell in the index space Bt x Bt x Bs advances by the
            // mixed-radix digits of V, without divisions.
            const int v_rows = V / Bs;
            const int v_other = V - v_rows * Bs;
            const int v_future = v_rows / Bt;
            const int v_past = v_rows - v_future * Bt;
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float te_local = 0.0f;
                int cell = tid + j * P;
                if (cell < cells) {
                    int r = cell / Bs;
                    int other = cell - r * Bs;
                    int future = r / Bt;
                    int past = r - future * Bt;
                    while (true) {
                        int slot;
                        if (is_dense) {
                            slot = (future < b_t && past < b_t) ? future * b_t + past : -1;
                        } else {
                            const int info = row_info[future * Bt + past];
                            if (info < 0) {
                                const int next = -1 - info;           // next occupied row, Bt^2 when none
                                if (next >= Bt2) break;
                                const int gap = next * Bs - cell;
                                if (gap > 2 * V) {
                                    cell += ((gap + V - 1) / V) * V;
                                    if (cell >= cells) break;
                                    r = cell / Bs;
                                    other = cell - r * Bs;
                                    future = r / Bt;
                                    past = r - future * Bt;
                                    continue;
                                }
                            }
                            slot = info;
                        }
                        if (slot >= 0 && other < b_s) {
                            float c3  = static_cast<float>(count3[slot * b_s + other]);
                            float c2a = count2a[slot];
                            float c2b = static_cast<float>(count2b[past * b_s + other]);
                            float c1  = count1f[past];
                            float denom = c2a * c2b;
                            if (c3 > 0.0f && denom > 0.0f)
                                te_local += c3 * log2f(c3 * c1 / denom);
                        }
                        cell += V;
                        if (cell >= cells) break;
                        other += v_other;
                        past += v_past;
                        future += v_future;
                        if (other >= Bs) { other -= Bs; ++past; }
                        if (past >= Bt) { past -= Bt; ++future; }
                    }
                }
                sums[j] = te_local;
            }
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float value = warp_reduce_sum(sums[j]);
            if (lane == 0) warp_buffer[(tid + j * P) >> 5] = value;
        }
        __syncthreads();
        if (tid < 32) {
            float te_local = tid < V / 32 ? warp_buffer[tid] : 0.0f;
            te_local = warp_reduce_sum(te_local);
            if (tid == 0) {
                // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
                const float te_value = te_local / n_samples;
                output.te[out_index] = te_value > 0.0f ? te_value : 0.0f;
            }
        }
        // The next pair writes warp_buffer only after two more barriers.
    }
}

// Class execution with multi-word cell masks (the global-memory pairs of a plan): the counts of class_te_kernel
// (source position lists without the dominant source bin, counts kept for the occupied target rows only, the
// dominant column from the target pair count), and the nonzero cells of the replayed thread v marked in the words
// w V + v (bit k of word w marks the cell v + (32 w + k) V of the b_t x b_t x b_s index space), so the TE sum of each
// replayed thread visits its nonzero cells in increasing order for any number of cells per pair. The arrays of a
// block live in shared memory (Global = false) or in its slice of a global workspace (Global = true). Blocks take
// (target, chunk of sources) items from a counter; count3 and the masks are cleared once per block, and every pair
// leaves them clear (the TE sum resets each cell and word that the pair set).
template <typename Bin, int P, int J, bool Global>
__global__ void __launch_bounds__(P) class_masked_te_kernel(
    const Bin* __restrict__ bins, const int32_t* __restrict__ n_per_var, const int32_t* __restrict__ dominant,
    const int64_t* __restrict__ list_offsets, const uint8_t* __restrict__ use_list, const uint32_t* __restrict__ list,
    const int64_t* __restrict__ pair_offsets, const int32_t* __restrict__ count2,
    const int64_t* __restrict__ row_offsets, const int16_t* __restrict__ occupied_rows,
    const int32_t* __restrict__ target_members, int n_targets, const int32_t* __restrict__ source_members,
    int n_class_sources, Output output, int n_vars, int64_t row_length, int64_t effective, int64_t lag, int r_max,
    int bt_max, int bs_max, int mask_words, unsigned int* __restrict__ next_item, unsigned char* __restrict__ workspace,
    size_t slice_bytes) {
    constexpr int V = P * J;
    static_assert(V == 128 || V == 256 || V == 512 || V == 1024, "replayed block of 128 to 1024 threads");
    constexpr int kLogV = V == 128 ? 7 : (V == 256 ? 8 : (V == 512 ? 9 : 10));
    __shared__ float warp_buffer[V / 32];
    __shared__ unsigned int item_shared;
    // Layout: count2a [r_max] (float) | count1 [bt_max] | count3 [r_max bs_max] | count2b [bt_max bs_max] |
    // masks [mask_words V] | slot of each occupied row [bt_max^2] (int16).
    extern __shared__ __align__(16) unsigned char masked_storage[];
    unsigned char* storage = Global ? workspace + static_cast<size_t>(blockIdx.x) * slice_bytes : masked_storage;
    float* count2a = reinterpret_cast<float*>(storage);
    int32_t* count1 = reinterpret_cast<int32_t*>(count2a + r_max);
    int32_t* count3 = count1 + bt_max;
    int32_t* count2b = count3 + r_max * bs_max;
    uint32_t* masks = reinterpret_cast<uint32_t*>(count2b + bt_max * bs_max);
    int16_t* row_slot = reinterpret_cast<int16_t*>(masks + mask_words * V);
    float* count1f = reinterpret_cast<float*>(count1);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float n_samples = static_cast<float>(static_cast<int>(effective));
    for (int k = tid; k < r_max * bs_max; k += P) count3[k] = 0;
    for (int k = tid; k < mask_words * V; k += P) masks[k] = 0u;
    const int n_chunks = (n_class_sources + kSources - 1) / kSources;
    const int64_t n_items = static_cast<int64_t>(n_targets) * n_chunks;
    while (true) {
        __syncthreads();                                      // the previous item is done with the shared arrays
        if (tid == 0) item_shared = atomicAdd(next_item, 1u);
        __syncthreads();
        const int64_t item = item_shared;
        if (item >= n_items) break;
        const int target = target_members[item / n_chunks];
        const int s0 = static_cast<int>(item % n_chunks) * kSources;
        const int s1 = min(n_class_sources, s0 + kSources);
        const int b_t = n_per_var[target];
        const int R = static_cast<int>(row_offsets[target + 1] - row_offsets[target]);
        const int16_t* rows = occupied_rows + row_offsets[target];
        const int32_t* pair_counts = count2 + pair_offsets[target];
        const Bin* target_row = bins + static_cast<int64_t>(target) * row_length;
        for (int index = tid; index < b_t; index += P) count1[index] = 0;
        // Samples and nonzero cells lie in occupied rows only, so only those rows need their slot.
        for (int slot = tid; slot < R; slot += P) row_slot[rows[slot]] = static_cast<int16_t>(slot);
        __syncthreads();
        for (int slot = tid; slot < R; slot += P) {
            const int a = rows[slot];
            const int32_t value = pair_counts[a];
            count2a[slot] = static_cast<float>(value);
            atomicAdd(&count1[a % b_t], value);
        }
        __syncthreads();
        for (int index = tid; index < b_t; index += P) count1f[index] = static_cast<float>(count1[index]);
        __syncthreads();
        int group = 32;
        while (group > 1 && group * R > P) group >>= 1;
        const int group_lane = tid & (group - 1);
        const int row_stride = P / group;
        const unsigned int group_mask = group == 32 ? 0xffffffffu
            : ((1u << group) - 1u) << (lane & ~(group - 1));
        constexpr int U = 4;
        for (int index = s0; index < s1; ++index) {
            const int source = source_members[index];
            if (source == target) continue;                   // the same for every thread of the block
            int64_t out_index;
            if (output.pair_map == nullptr) {
                const int64_t pair_id = output.cross_targets > 0
                    ? static_cast<int64_t>(target) * (n_vars - output.cross_targets) + (source - output.cross_targets)
                    : static_cast<int64_t>(target) * (n_vars - 1) + (source < target ? source : source - 1);
                if (pair_id < output.out_lo || pair_id >= output.out_hi) continue;
                out_index = pair_id - output.out_lo;
            } else {
                out_index = output.pair_map[static_cast<int64_t>(output.target_slot[target]) *
                                            output.n_source_slots + output.source_slot[source]];
                if (out_index < 0) continue;
            }
            const int b_s = n_per_var[source];
            const int cells = b_t * b_t * b_s;                // at most 181^2 255, so int32 positions are exact
            const int words = (cells + 32 * V - 1) / (32 * V);
            for (int k = tid; k < b_t * b_s; k += P) count2b[k] = 0;
            __syncthreads();
            const int d = dominant[source];
            if (use_list[source]) {
                const uint32_t* entries = list + list_offsets[source];
                const int n = static_cast<int>(list_offsets[source + 1] - list_offsets[source]);
                for (int k0 = tid; k0 < n; k0 += U * P) {
                    uint32_t entry[U];
                    int future[U];
                    int past[U];
#pragma unroll
                    for (int u = 0; u < U; ++u) entry[u] = k0 + u * P < n ? __ldg(&entries[k0 + u * P]) : 0u;
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (k0 + u * P < n) {
                            const int p = static_cast<int>(entry[u] & 0xFFFFFFu);
                            future[u] = static_cast<int>(__ldg(&target_row[p + lag]));
                            past[u] = static_cast<int>(__ldg(&target_row[p]));
                        }
                    }
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (k0 + u * P < n) {
                            const int slot = row_slot[future[u] * b_t + past[u]];
                            atomicAdd(&count3[slot * b_s + static_cast<int>(entry[u] >> 24)], 1);
                        }
                    }
                }
            } else {
                const Bin* source_row = bins + static_cast<int64_t>(source) * row_length;
                for (int64_t p = tid; p < effective; p += P) {
                    const int other = static_cast<int>(__ldg(&source_row[p]));
                    if (other == d) continue;
                    const int future = static_cast<int>(__ldg(&target_row[p + lag]));
                    const int past = static_cast<int>(__ldg(&target_row[p]));
                    atomicAdd(&count3[row_slot[future * b_t + past] * b_s + other], 1);
                }
            }
            __syncthreads();
            // The dominant column from the exact integer subtraction, the (past, source) marginal and the masks.
            for (int slot = tid / group; slot < R; slot += row_stride) {
                const int a = rows[slot];
                const int past = a % b_t;
                int32_t* row3 = count3 + slot * b_s;
                int32_t rest = 0;
                for (int c = group_lane; c < b_s; c += group) if (c != d) rest += row3[c];
                for (int offset = group >> 1; offset > 0; offset >>= 1) {
                    rest += __shfl_xor_sync(group_mask, rest, offset, group);
                }
                for (int c = group_lane; c < b_s; c += group) {
                    int32_t value;
                    if (c == d) {
                        value = static_cast<int32_t>(count2a[slot]) - rest;
                        row3[c] = value;
                    } else {
                        value = row3[c];
                    }
                    if (value) {
                        atomicAdd(&count2b[past * b_s + c], value);
                        const int cell = a * b_s + c;
                        atomicOr(&masks[((cell >> (kLogV + 5)) << kLogV) + (cell & (V - 1))],
                                 1u << ((cell >> kLogV) & 31));
                    }
                }
            }
            __syncthreads();
            // Replayed thread v = tid + j P: its nonzero cells in increasing order, each reset after its term.
            float sums[J];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float te_local = 0.0f;
                const int v = tid + j * P;
                for (int w = 0; w < words; ++w) {
                    uint32_t m = masks[(w << kLogV) + v];
                    if (m == 0u) continue;
                    masks[(w << kLogV) + v] = 0u;
                    while (m) {
                        const int k = __ffs(m) - 1;
                        m &= m - 1u;
                        const int cell = v + (((w << 5) + k) << kLogV);
                        const int r = cell / b_s;
                        const int other = cell - r * b_s;
                        const int past = r % b_t;
                        const int slot = row_slot[r];
                        float c3  = static_cast<float>(count3[slot * b_s + other]);
                        count3[slot * b_s + other] = 0;
                        float c2a = count2a[slot];
                        float c2b = static_cast<float>(count2b[past * b_s + other]);
                        float c1  = count1f[past];
                        float denom = c2a * c2b;
                        if (c3 > 0.0f && denom > 0.0f)
                            te_local += c3 * log2f(c3 * c1 / denom);
                    }
                }
                sums[j] = te_local;
            }
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const float value = warp_reduce_sum(sums[j]);
                if (lane == 0) warp_buffer[(tid + j * P) >> 5] = value;
            }
            __syncthreads();
            if (tid < 32) {
                float te_local = tid < V / 32 ? warp_buffer[tid] : 0.0f;
                te_local = warp_reduce_sum(te_local);
                if (tid == 0) {
                    // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
                    const float te_value = te_local / n_samples;
                    output.te[out_index] = te_value > 0.0f ? te_value : 0.0f;
                }
            }
            // The next pair writes warp_buffer only after two more barriers.
        }
    }
}

inline size_t masked_slice_bytes(int r_max, int bt_max, int bs_max, int mask_words, int block) {
    const size_t words = static_cast<size_t>(r_max) + bt_max + static_cast<size_t>(r_max) * bs_max +
        static_cast<size_t>(bt_max) * bs_max + static_cast<size_t>(mask_words) * block;
    return (4 * words + 2 * static_cast<size_t>(bt_max) * bt_max + 255) / 256 * 256;
}

inline int launch_grid(int n) { return (n + kPrepBlock - 1) / kPrepBlock; }

template <typename Bin, bool FullOrder, int P, int J>
void launch_class_kernel(
    size_t shared_bytes, unsigned int grid, cudaStream_t stream,
    const Bin* bins, const int32_t* n_per_var, const int32_t* dominant, const int64_t* list_offsets,
    const uint8_t* use_list, const uint32_t* list, const int64_t* pair_offsets, const int32_t* count2,
    const int64_t* row_offsets, const int16_t* rows, const uint8_t* dense,
    const int32_t* targets, int n_targets, const int32_t* sources, int n_sources, Output output, int n_vars,
    int64_t row_length, int64_t effective, int64_t lag, int global_bins, int use_cell_masks) {
    // 1024 threads per multiprocessor (four blocks of 256 or eight of 128): at most 64 registers per thread.
    auto kernel = class_te_kernel<Bin, FullOrder, P, J, 1024 / P>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(shared_bytes)));
    kernel<<<grid, P, shared_bytes, stream>>>(
        bins, n_per_var, dominant, list_offsets, use_list, list, pair_offsets, count2, row_offsets, rows, dense,
        targets, n_targets, sources, n_sources, output, n_vars, row_length, effective, lag, global_bins,
        use_cell_masks);
}

// Runs the TE of the requested pairs by classes and returns true, or returns false before any TE launch when the
// call is outside the exactness and layout conditions (the established kernel then runs).
//   bin_arrs        (n_vars, T, K) int8 / int16 / int32 on the device
//   n_bins          (n_vars,) int32 bins in use, or an undefined tensor (computed here as max + 1)
//   full_order      replay the Full-SMEM index space B^3 (else the per-pair b_t^2 b_s space of Adaptive-SMEM)
//   index_bins      B of the Full-SMEM index space (ignored for Adaptive-SMEM)
//   established_smem the dynamic shared memory of the established launch; no class uses more than this or 48 KB,
//                   whichever is larger (and never more than the opt-in)
//   te              output: (out_hi - out_lo) values for the pair-free range, or one value per row of pairs
//   pairs           (n_pairs, 2) int64 (target, source), or an undefined tensor for the pair-free range
//   cross_targets   > 0: the pair-free range runs over the cross index of rows [0, cross_targets) (targets) and
//                   [cross_targets, n_vars) (sources)
//   masked          run each class whose layout fits through class_masked_te_kernel (the global-memory pairs,
//                   whose b_t^2 b_s cells exceed the one-word masks of class_te_kernel), else class_te_kernel
//   gmem_block_size > 0: a mixed Adaptive-SMEM plan (pair-free range): the pairs whose Adaptive-SMEM layout fits
//                   established_smem replay its block of block_size threads, the others the block of
//                   gmem_block_size threads of the GMEM kernel (the partition of compute_te_adaptive_smem)
template <typename Bin>
bool run_classes(const torch::Tensor& bin_arrs, const torch::Tensor& n_bins, int T, int K, int tau, int block_size,
                 bool full_order, int index_bins, size_t established_smem, torch::Tensor& te, int64_t out_lo,
                 int64_t out_hi, const torch::Tensor& pairs, int cross_targets = 0, bool masked = false,
                 int gmem_block_size = 0) {
    if (established_requested()) return false;
    const int64_t row_length = static_cast<int64_t>(T) * K;
    if (row_length <= 0 || bin_arrs.numel() % row_length != 0 || !bin_arrs.is_contiguous()) return false;
    const int n_vars = static_cast<int>(n_bins.defined() ? n_bins.numel() : bin_arrs.numel() / row_length);
    if (static_cast<int64_t>(n_vars) * row_length != bin_arrs.numel()) return false;
    const int64_t effective = static_cast<int64_t>(T - tau) * K;
    const int64_t lag = static_cast<int64_t>(tau) * K;
    if (n_vars < 2 || effective <= 0 || effective > kExactLimit || tau < 1) return false;
    int P = 0;
    int J = 0;
    switch (block_size) {
        case 128: P = 128; J = 1; break;
        case 256: P = 256; J = 1; break;
        case 512: P = 256; J = 2; break;
        case 1024: P = 256; J = 4; break;
        default: return false;
    }
    const bool by_pairs = pairs.defined();
    const bool mixed = gmem_block_size > 0;
    if (mixed) {
        int gmem_P = 0;
        switch (gmem_block_size) {
            case 128: case 256: case 512: case 1024: gmem_P = 1; break;
            default: break;
        }
        if (gmem_P == 0 || full_order || by_pairs || cross_targets > 0) return false;
    }
    if (!by_pairs && out_hi <= out_lo) return false;
    if (by_pairs && pairs.size(0) == 0) return false;

    const c10::cuda::CUDAGuard guard(bin_arrs.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const Bin* bins = bin_arrs.data_ptr<Bin>();
    const auto int32_options = bin_arrs.options().dtype(torch::kInt32);
    const auto int64_options = bin_arrs.options().dtype(torch::kInt64);

    torch::Tensor npv;
    if (n_bins.defined()) {
        npv = n_bins.to(torch::kInt32).contiguous();
    } else {
        npv = torch::empty({n_vars}, int32_options);
        bins_in_use_kernel<Bin><<<n_vars, kPrepBlock, 0, stream>>>(bins, row_length, npv.data_ptr<int32_t>());
        C10_CUDA_CHECK(cudaGetLastError());
    }
    const torch::Tensor npv_host = npv.cpu();
    const int32_t* b = npv_host.data_ptr<int32_t>();
    int global_bins = 0;
    for (int gene = 0; gene < n_vars; ++gene) {
        if (b[gene] < 1) return false;
        global_bins = std::max(global_bins, b[gene]);
    }
    const int row_space_bins = full_order ? index_bins : global_bins;
    // Counts are exact integers below 2^24; positions are packed in 24 bits with bins below 256; rows fit int16.
    if (global_bins > 181 || (full_order && index_bins < global_bins) || row_space_bins * row_space_bins > 32767) {
        return false;
    }
    const bool shared_pair_counts = global_bins * global_bins * static_cast<int>(sizeof(int32_t)) <= 48 * 1024;

    // Requested targets and sources.
    std::vector<int32_t> targets_host;
    std::vector<int32_t> sources_host;
    torch::Tensor pair_list;
    torch::Tensor target_slot;
    int64_t n_target_slots = 0;
    if (by_pairs) {
        pair_list = pairs.to(torch::kInt64).contiguous();
        const torch::Tensor tgt = pair_list.select(1, 0);
        const torch::Tensor src = pair_list.select(1, 1);
        if (tgt.eq(src).any().item<bool>()) return false;          // self pairs: the established kernel
        const torch::Tensor keys = tgt * n_vars + src;
        if (std::get<0>(at::_unique(keys, /*sorted=*/true, /*return_inverse=*/false)).size(0) != keys.size(0)) {
            return false;                                           // repeated pairs: the established kernel
        }
        const torch::Tensor ut = std::get<0>(at::_unique(tgt, /*sorted=*/true, /*return_inverse=*/false));
        const torch::Tensor us = std::get<0>(at::_unique(src, /*sorted=*/true, /*return_inverse=*/false));
        n_target_slots = ut.size(0);
        target_slot = torch::full({n_vars}, -1, int32_options);
        target_slot.index_put_({ut}, torch::arange(n_target_slots, int32_options));
        const torch::Tensor ut_host = ut.to(torch::kInt32).cpu();
        const torch::Tensor us_host = us.to(torch::kInt32).cpu();
        targets_host.assign(ut_host.data_ptr<int32_t>(), ut_host.data_ptr<int32_t>() + ut_host.numel());
        sources_host.assign(us_host.data_ptr<int32_t>(), us_host.data_ptr<int32_t>() + us_host.numel());
    } else if (cross_targets > 0) {
        if (cross_targets >= n_vars) return false;
        const int64_t n_src = n_vars - cross_targets;
        const int64_t first = out_lo / n_src;
        const int64_t last = (out_hi - 1) / n_src;
        for (int64_t gene = first; gene <= last && gene < cross_targets; ++gene) {
            targets_host.push_back(static_cast<int32_t>(gene));
        }
        for (int gene = cross_targets; gene < n_vars; ++gene) sources_host.push_back(gene);
    } else {
        const int64_t first = out_lo / (n_vars - 1);
        const int64_t last = (out_hi - 1) / (n_vars - 1);
        for (int64_t gene = first; gene <= last && gene < n_vars; ++gene) targets_host.push_back(static_cast<int32_t>(gene));
        sources_host.resize(n_vars);
        for (int gene = 0; gene < n_vars; ++gene) sources_host[gene] = gene;
    }


    // Statistics: target pair marginals, dominant bins, occupied rows.
    int64_t count2_size = 0;
    for (int gene = 0; gene < n_vars; ++gene) count2_size += static_cast<int64_t>(b[gene]) * b[gene];
    {
        // The pair marginals (int32), the occupied rows (int16, at most as many) and the small per-gene arrays; when
        // the device memory available to this call does not hold them the established kernel runs, which needs none
        // of them.
        const int64_t workspace = count2_size * static_cast<int64_t>(sizeof(int32_t) + sizeof(int16_t)) +
                                  static_cast<int64_t>(n_vars) * 64;
        if (workspace > available_device_bytes(workspace)) return false;
    }
    torch::Tensor pair_offsets = torch::empty({n_vars + 1}, int64_options);
    torch::Tensor count2 = shared_pair_counts ? torch::empty({std::max<int64_t>(count2_size, 1)}, int32_options)
                                              : torch::zeros({std::max<int64_t>(count2_size, 1)}, int32_options);
    torch::Tensor dominant = torch::empty({n_vars}, int32_options);
    torch::Tensor statistics = torch::empty({2 * static_cast<int64_t>(n_vars)}, int64_options);
    pair_offsets_kernel<<<1, 1, 0, stream>>>(npv.data_ptr<int32_t>(), n_vars, pair_offsets.data_ptr<int64_t>());
    dominant_bin_kernel<Bin><<<n_vars, kPrepBlock, global_bins * sizeof(int32_t), stream>>>(
        bins, npv.data_ptr<int32_t>(), row_length, effective, dominant.data_ptr<int32_t>(),
        statistics.data_ptr<int64_t>());
    if (shared_pair_counts) {
        target_pair_count_kernel<Bin><<<n_vars, kPrepBlock, global_bins * global_bins * sizeof(int32_t), stream>>>(
            bins, npv.data_ptr<int32_t>(), pair_offsets.data_ptr<int64_t>(), row_length, effective, lag,
            count2.data_ptr<int32_t>());
    } else {
        target_pair_count_global_kernel<Bin><<<n_vars, kPrepBlock, 0, stream>>>(
            bins, npv.data_ptr<int32_t>(), pair_offsets.data_ptr<int64_t>(), row_length, effective, lag,
            count2.data_ptr<int32_t>());
    }
    occupied_count_kernel<<<launch_grid(n_vars), kPrepBlock, 0, stream>>>(
        npv.data_ptr<int32_t>(), pair_offsets.data_ptr<int64_t>(), count2.data_ptr<int32_t>(), n_vars,
        statistics.data_ptr<int64_t>() + n_vars);
    C10_CUDA_CHECK(cudaGetLastError());
    const torch::Tensor statistics_host = statistics.cpu();
    const int64_t* others_host = statistics_host.data_ptr<int64_t>();
    const int64_t* occupied_host = others_host + n_vars;

    // Occupied rows; a target whose occupied rows exceed 3/4 of b_t^2, or with at most 16 rows, keeps all rows.
    std::vector<uint8_t> dense(n_vars, 0);
    std::vector<int32_t> row_count(n_vars, 0);
    std::vector<int64_t> row_offsets(n_vars + 1, 0);
    for (int gene = 0; gene < n_vars; ++gene) {
        const int b2 = b[gene] * b[gene];
        dense[gene] = b2 <= 16 || occupied_host[gene] * 4 > static_cast<int64_t>(b2) * 3;
        row_count[gene] = dense[gene] ? b2 : static_cast<int32_t>(occupied_host[gene]);
        row_offsets[gene + 1] = row_offsets[gene] + occupied_host[gene];
    }
    // Source position lists (4 bytes for each sample outside the dominant bin), for the sources whose non-dominant
    // share is at most one half (the others skip the dominant samples of their full row).
    std::vector<int64_t> list_entries(n_vars, 0);
    for (int32_t source : sources_host) {
        if (others_host[source] * 2 <= effective) list_entries[source] = others_host[source];
    }

    // Classes: targets by occupied rows, sources by bins (width 4).
    const int64_t edges[] = {32, 64, 96, 128, 192, 256, 384, 512};
    std::vector<std::vector<int32_t>> target_groups(9);
    for (int32_t gene : targets_host) {
        int c = 0;
        while (c < 8 && row_count[gene] > edges[c]) ++c;
        target_groups[c].push_back(gene);
    }

    int optin = 0;
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    // No class uses more shared memory than the established launch, or than the 48 KB that every device grants
    // without opt-in, whichever is larger, and never more than the opt-in.
    const size_t shared_limit = std::min<size_t>(std::max<size_t>(established_smem, 48 * 1024),
                                                 static_cast<size_t>(optin));
    struct Launch {
        int64_t targets; int n_targets; int64_t sources; int n_sources; size_t shared; int masks;
        // class_masked_te_kernel: its layout bounds (occupied rows, bins, mask words), 0 rows for class_te_kernel;
        // global: its arrays in a slice of the global workspace
        int r_occupied = 0; int bt_max = 0; int bs_max = 0; int mask_words = 0; int global = 0;
        int block = 0;                                        // the replayed block (0: block_size)
    };
    std::vector<int32_t> members;
    std::vector<Launch> launches;
    const int warps = block_size / 32;
    // A masked part: class_masked_te_kernel in shared memory when its layout fits, else class_te_kernel when its
    // layout fits with one-word masks that cover every cell, else class_masked_te_kernel in a global workspace (the
    // scan of class_te_kernel over b_t^2 b_s cells costs more there; measured on skin without coarsening, FSBW kp
    // 0.1, 99 bins). Never declines on the layout.
    const auto add_part = [&](int64_t target_start, int n_targets, int64_t first_source, int n_sources, int block,
                              int64_t r_max, int r_occupied, int bt_max, int bs_max, bool has_info) {
        const int64_t cells = static_cast<int64_t>(bt_max) * bt_max * bs_max;
        const int mask_words = static_cast<int>((cells + 32LL * block - 1) / (32LL * block));
        const size_t slice = masked_slice_bytes(r_occupied, bt_max, bs_max, mask_words, block);
        Launch launch{target_start, n_targets, first_source, n_sources, slice, 0};
        launch.block = block;
        const size_t shared = static_cast<size_t>(4 * (r_max * bs_max + r_max + static_cast<int64_t>(bt_max) * bs_max +
                                                       bt_max + block / 32) +
                                                  (has_info ? 2 * static_cast<int64_t>(bt_max) * bt_max : 0));
        const size_t mask_bytes = 4 * static_cast<size_t>(block);
        if (slice + 256 > shared_limit && shared + mask_bytes <= shared_limit && cells <= 32LL * block) {
            launch.masks = 1;
            launch.shared = shared + mask_bytes;
        } else {
            launch.r_occupied = r_occupied;
            launch.bt_max = bt_max;
            launch.bs_max = bs_max;
            launch.mask_words = mask_words;
            launch.global = slice + 256 > shared_limit ? 1 : 0;
        }
        const int64_t grid = static_cast<int64_t>(n_targets) * ((n_sources + kSources - 1) / kSources);
        if (grid > std::numeric_limits<int32_t>::max()) return false;
        launches.push_back(launch);
        return true;
    };
    // The launches of the classes of a set of sources (all of them, or one pass of the plan below).
    const auto plan_launches = [&](const std::vector<int32_t>& part_sources) -> bool {
        members.clear();
        launches.clear();
        int source_classes = 0;
        for (int32_t source : part_sources) source_classes = std::max(source_classes, (b[source] - 1) / 4 + 1);
        std::vector<std::vector<int32_t>> source_groups(source_classes);
        for (int32_t source : part_sources) source_groups[(b[source] - 1) / 4].push_back(source);
        std::vector<int64_t> source_start(source_classes, 0);
        if (mixed) {
            // Sorted by bin count, the sources within the shared-memory bound of a target are a prefix of each class.
            for (std::vector<int32_t>& group : source_groups) {
                std::stable_sort(group.begin(), group.end(), [&](int32_t x, int32_t y) { return b[x] < b[y]; });
            }
        }
        for (int sc = 0; sc < source_classes; ++sc) {
            source_start[sc] = static_cast<int64_t>(members.size());
            members.insert(members.end(), source_groups[sc].begin(), source_groups[sc].end());
        }
        if (mixed) {
            // fit_source[b_t]: the largest source bin count whose Adaptive-SMEM layout fits (the bound of the partition).
            std::vector<int> fit_source(static_cast<size_t>(global_bins) + 1, 0);
            for (int bt = 1; bt <= global_bins; ++bt) {
                int fit = 0;
                for (int bs = 1; bs <= global_bins; ++bs) {
                    const int64_t bytes = (static_cast<int64_t>(bt) * bt * bs + static_cast<int64_t>(bt) * bt +
                                           static_cast<int64_t>(bt) * bs + bt) * 4 + warps * 4;
                    if (bytes <= static_cast<int64_t>(established_smem)) fit = bs;
                }
                fit_source[bt] = fit;
            }
            std::vector<int32_t> class_bins;
            for (int tc = 0; tc < 9; ++tc) {
                const std::vector<int32_t>& group = target_groups[tc];
                if (group.empty()) continue;
                for (int sc = 0; sc < source_classes; ++sc) {
                    const std::vector<int32_t>& class_sources = source_groups[sc];
                    const int m = static_cast<int>(class_sources.size());
                    if (m == 0) continue;
                    class_bins.resize(m);
                    for (int k = 0; k < m; ++k) class_bins[k] = b[class_sources[k]];
                    std::map<int, std::vector<int32_t>> parts;
                    for (int32_t gene : group) {
                        const int split = static_cast<int>(std::upper_bound(class_bins.begin(), class_bins.end(),
                                                                            fit_source[b[gene]]) - class_bins.begin());
                        parts[split].push_back(gene);
                    }
                    for (const auto& part : parts) {
                        const int split = part.first;
                        const std::vector<int32_t>& genes = part.second;
                        int64_t r_max = 0;
                        int r_occupied = 0;
                        int bt_max = 0;
                        bool has_info = false;
                        for (int32_t gene : genes) {
                            r_max = std::max<int64_t>(r_max, row_count[gene]);
                            r_occupied = std::max(r_occupied, static_cast<int>(occupied_host[gene]));
                            bt_max = std::max(bt_max, b[gene]);
                            has_info = has_info || !dense[gene];
                        }
                        const int64_t target_start = static_cast<int64_t>(members.size());
                        members.insert(members.end(), genes.begin(), genes.end());
                        if (split > 0 && !add_part(target_start, static_cast<int>(genes.size()), source_start[sc], split,
                                                   block_size, r_max, r_occupied, bt_max, class_bins[split - 1],
                                                   has_info)) {
                            return false;
                        }
                        if (split < m && !add_part(target_start, static_cast<int>(genes.size()), source_start[sc] + split,
                                                   m - split, gmem_block_size, r_max, r_occupied, bt_max,
                                                   class_bins[m - 1], has_info)) {
                            return false;
                        }
                    }
                }
            }
        }
        for (int tc = 0; tc < 9 && !mixed; ++tc) {
            const std::vector<int32_t>& group = target_groups[tc];
            if (group.empty()) continue;
            int64_t r_max = 0;
            int r_occupied = 0;
            int bt_max = 0;
            bool has_info = false;
            for (int32_t gene : group) {
                r_max = std::max<int64_t>(r_max, row_count[gene]);
                r_occupied = std::max(r_occupied, static_cast<int>(occupied_host[gene]));
                bt_max = std::max(bt_max, b[gene]);
                has_info = has_info || !dense[gene];
            }
            const int64_t row_space = full_order ? index_bins : bt_max;
            const int64_t target_start = static_cast<int64_t>(members.size());
            members.insert(members.end(), group.begin(), group.end());
            for (int sc = 0; sc < source_classes; ++sc) {
                if (source_groups[sc].empty()) continue;
                int bs_max = 0;
                for (int32_t source : source_groups[sc]) bs_max = std::max(bs_max, b[source]);
                size_t shared = static_cast<size_t>(4 * (r_max * bs_max + r_max + bt_max * bs_max + bt_max + warps) +
                                                    (has_info ? 2 * row_space * row_space : 0));
                if (masked && !full_order) {
                    if (!add_part(target_start, static_cast<int>(group.size()), source_start[sc],
                                  static_cast<int>(source_groups[sc].size()), block_size, r_max, r_occupied, bt_max, bs_max,
                                  has_info)) {
                        return false;
                    }
                    continue;
                }
                if (shared > shared_limit) return false;
                // Cell masks of the TE sum (one word per thread of the replayed block) when they fit the same bound.
                const size_t mask_bytes = 4 * static_cast<size_t>(block_size);
                const int masks = shared + mask_bytes <= shared_limit ? 1 : 0;
                if (masks) shared += mask_bytes;
                const int64_t grid = static_cast<int64_t>(group.size()) *
                    ((static_cast<int64_t>(source_groups[sc].size()) + kSources - 1) / kSources);
                if (grid > std::numeric_limits<int32_t>::max()) return false;
                launches.push_back(Launch{target_start, static_cast<int>(group.size()), source_start[sc],
                                          static_cast<int>(source_groups[sc].size()), shared, masks});
            }
        }
        return true;
    };

    if (!plan_launches(sources_host)) return false;
    int multiprocessors = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));

    // Memory plan. The lists and the pair map are planned from the bytes they need and the device memory available
    // to this call (free memory and the unused memory cached by PyTorch), after the other allocations of the call:
    // the plan copy, the occupied rows, the item counters, the global workspace of the masked launches and, with a
    // pair list, the temporaries that build the map. Each tensor is counted in the 2 MiB segments of the caching
    // allocator. When everything fits, one pass runs all sources with their lists; otherwise the sources run in
    // passes of consecutive sources whose lists (and map columns) fit, so that every source with a list candidate
    // has its list while memory exists. The values do not depend on the plan: every pass computes its pairs with
    // the same counts and the same order of the TE sum.
    const auto segments = [](int64_t bytes) {
        const int64_t segment = int64_t{2} << 20;
        return bytes <= 0 ? int64_t{0} : (bytes + segment - 1) / segment * segment;
    };
    auto align8 = [](size_t bytes) { return (bytes + 7) / 8 * 8; };
    const size_t at_rows = 0;
    const size_t at_lists = at_rows + align8((n_vars + 1) * sizeof(int64_t));
    const size_t at_members = at_lists + align8((n_vars + 1) * sizeof(int64_t));
    const auto packed_size = [&](size_t n_members) {
        return at_members + align8(n_members * sizeof(int32_t)) + align8(n_vars) + align8(n_vars);
    };
    int n_masked_all = 0;
    int64_t slice_max = 0;
    int64_t workspace_wanted = 0;
    for (const Launch& launch : launches) {
        n_masked_all += launch.r_occupied > 0;
        if (launch.global) {
            // the grid of a global-workspace launch: at most the items and multiprocessors x 8 resident blocks
            const int64_t items = static_cast<int64_t>(launch.n_targets) *
                ((launch.n_sources + kSources - 1) / kSources);
            slice_max = std::max<int64_t>(slice_max, static_cast<int64_t>(launch.shared));
            workspace_wanted = std::max<int64_t>(workspace_wanted, static_cast<int64_t>(launch.shared) *
                std::min<int64_t>(items, static_cast<int64_t>(multiprocessors) * 8));
        }
    }
    const int64_t n_pairs_listed = by_pairs ? pair_list.size(0) : 0;
    const int64_t fixed = segments(static_cast<int64_t>(packed_size(members.size()))) +
        segments(2 * std::max<int64_t>(row_offsets[n_vars], 1)) + segments(4 * static_cast<int64_t>(n_masked_all)) +
        (by_pairs ? segments(4 * static_cast<int64_t>(n_vars)) + segments(n_pairs_listed) +
                        3 * segments(8 * n_pairs_listed) + segments(4 * n_pairs_listed) : 0);
    const int64_t map_column = by_pairs ? 8 * n_target_slots : 0;
    int64_t lists_total = 0;
    int64_t largest_source = 0;
    for (int32_t source : sources_host) {
        lists_total += 4 * list_entries[source];
        largest_source = std::max(largest_source, segments(4 * list_entries[source]) + segments(map_column));
    }
    const int64_t map_total = map_column * static_cast<int64_t>(sources_host.size());
    const int64_t override_bytes = list_override_bytes();
    const int64_t available = available_device_bytes(
        fixed + segments(workspace_wanted) + segments(lists_total) + segments(map_total));
    const int64_t room = available - fixed;
    if (room < segments(slice_max) + segments(map_column)) return false;   // the established kernel needs none
    // The global workspace keeps its grid when the room also holds the costliest single source, else it takes what
    // that source leaves (whole slices, at least one).
    int64_t workspace_bytes = workspace_wanted;
    if (workspace_wanted > 0 && segments(workspace_wanted) + largest_source > room) {
        const int64_t rest = std::max<int64_t>(room - largest_source, segments(slice_max)) - (int64_t{2} << 20);
        workspace_bytes = std::max<int64_t>(slice_max, rest / slice_max * slice_max);
    }
    const int64_t pass_room = room - segments(workspace_bytes);
    if (pass_room < segments(map_column)) return false;
    struct Pass {
        std::vector<int32_t> sources;
        std::vector<uint8_t> use_list;
    };
    std::vector<Pass> passes(1);
    passes[0].use_list.assign(n_vars, 0);
    int64_t pass_lists = 0;
    int64_t pass_map = 0;
    for (int32_t source : sources_host) {
        const int64_t list_bytes = 4 * list_entries[source];
        const bool list_alone = list_bytes > 0 && segments(list_bytes) + segments(map_column) <= pass_room &&
            (override_bytes < 0 || list_bytes <= override_bytes);
        bool with_list = list_alone && segments(pass_lists + list_bytes) + segments(pass_map + map_column) <= pass_room &&
            (override_bytes < 0 || pass_lists + list_bytes <= override_bytes);
        const bool map_fits = segments(pass_lists + (with_list ? list_bytes : 0)) +
            segments(pass_map + map_column) <= pass_room;
        if ((list_alone && !with_list) || !map_fits) {
            passes.emplace_back();
            passes.back().use_list.assign(n_vars, 0);
            pass_lists = 0;
            pass_map = 0;
            with_list = list_alone;
        }
        passes.back().sources.push_back(source);
        if (with_list) {
            passes.back().use_list[source] = 1;
            pass_lists += list_bytes;
        }
        pass_map += map_column;
    }
    if (passes.front().sources.empty()) passes.erase(passes.begin());

    torch::Tensor workspace = workspace_bytes > 0
        ? torch::empty({workspace_bytes}, bin_arrs.options().dtype(torch::kUInt8))
        : torch::Tensor();
    for (const Pass& pass : passes) {
        if (passes.size() > 1 && !plan_launches(pass.sources)) {
            throw std::runtime_error("te_classes: the launches of a pass of sources could not be planned");
        }
        const std::vector<uint8_t>& use_list = pass.use_list;
        std::vector<int64_t> list_offsets(n_vars + 1, 0);
        for (int gene = 0; gene < n_vars; ++gene) {
            list_offsets[gene + 1] = list_offsets[gene] + (use_list[gene] ? list_entries[gene] : 0);
        }
        // Plan on the device (one copy): row offsets, list offsets (int64), members (int32), dense, list flags (uint8).
        const size_t at_dense = at_members + align8(members.size() * sizeof(int32_t));
        const size_t at_use = at_dense + align8(n_vars);
        const size_t packed_bytes = packed_size(members.size());
        torch::Tensor packed_host = torch::zeros({static_cast<int64_t>(packed_bytes)}, torch::kUInt8);
        unsigned char* packed = packed_host.data_ptr<uint8_t>();
        std::memcpy(packed + at_rows, row_offsets.data(), (n_vars + 1) * sizeof(int64_t));
        std::memcpy(packed + at_lists, list_offsets.data(), (n_vars + 1) * sizeof(int64_t));
        std::memcpy(packed + at_members, members.data(), members.size() * sizeof(int32_t));
        std::memcpy(packed + at_dense, dense.data(), n_vars);
        std::memcpy(packed + at_use, use_list.data(), n_vars);
        const torch::Tensor packed_device = packed_host.to(bin_arrs.device());
        const unsigned char* base = packed_device.data_ptr<uint8_t>();
        const int64_t* row_offsets_device = reinterpret_cast<const int64_t*>(base + at_rows);
        const int64_t* list_offsets_device = reinterpret_cast<const int64_t*>(base + at_lists);
        const int32_t* members_device = reinterpret_cast<const int32_t*>(base + at_members);
        const uint8_t* dense_device = base + at_dense;
        const uint8_t* use_list_device = base + at_use;
        torch::Tensor rows = torch::empty({std::max<int64_t>(row_offsets[n_vars], 1)},
                                          bin_arrs.options().dtype(torch::kInt16));
        torch::Tensor list = torch::empty({std::max<int64_t>(list_offsets[n_vars], 1)}, int32_options);
        occupied_rows_kernel<<<launch_grid(n_vars), kPrepBlock, 0, stream>>>(
            npv.data_ptr<int32_t>(), pair_offsets.data_ptr<int64_t>(), count2.data_ptr<int32_t>(), row_offsets_device,
            n_vars, rows.data_ptr<int16_t>());
        uint32_t* list_ptr = reinterpret_cast<uint32_t*>(list.data_ptr<int32_t>());
        if (list_offsets[n_vars] > 0) {
            source_list_kernel<Bin><<<n_vars, kPrepBlock, 0, stream>>>(
                bins, dominant.data_ptr<int32_t>(), list_offsets_device, use_list_device, row_length, effective,
                list_ptr);
        }
        C10_CUDA_CHECK(cudaGetLastError());

        // With a pair list: the map of this pass (its targets x its sources) to the rows of the pairs.
        torch::Tensor source_slot;
        torch::Tensor pair_map;
        const int64_t n_source_slots = static_cast<int64_t>(pass.sources.size());
        if (by_pairs) {
            source_slot = torch::full({n_vars}, -1, int32_options);
            const torch::Tensor pass_sources = torch::from_blob(const_cast<int32_t*>(pass.sources.data()),
                                                                {n_source_slots}, torch::kInt32)
                                                   .to(bin_arrs.device(), torch::kInt64);
            source_slot.index_put_({pass_sources}, torch::arange(n_source_slots, int32_options));
            const torch::Tensor pair_source_slot = source_slot.index({pair_list.select(1, 1)});
            const torch::Tensor selected = pair_source_slot.ge(0).nonzero().squeeze(1);
            pair_map = torch::full({n_target_slots * n_source_slots}, -1, int64_options);
            const torch::Tensor key =
                target_slot.index({pair_list.select(1, 0).index({selected})}).to(torch::kInt64) * n_source_slots +
                pair_source_slot.index({selected}).to(torch::kInt64);
            pair_map.index_put_({key}, selected);
        }
        Output output{te.data_ptr<float>(), out_lo, out_hi,
                      by_pairs ? target_slot.data_ptr<int32_t>() : nullptr,
                      by_pairs ? source_slot.data_ptr<int32_t>() : nullptr,
                      by_pairs ? pair_map.data_ptr<int64_t>() : nullptr, n_source_slots,
                      by_pairs ? 0 : cross_targets};
        // class_masked_te_kernel launches: as many blocks as can be resident, taking their items from a counter;
        // the global-workspace launches take as many slices as the workspace of the plan holds.
        int n_masked = 0;
        for (const Launch& launch : launches) n_masked += launch.r_occupied > 0;
        torch::Tensor counters = n_masked > 0 ? torch::zeros({n_masked}, int32_options) : torch::Tensor();
        int counter = 0;
        for (const Launch& launch : launches) {
            const int32_t* targets = members_device + launch.targets;
            const int32_t* class_sources = members_device + launch.sources;
            int launch_P = P;
            int launch_J = J;
            if (launch.block != 0) {
                launch_P = launch.block == 128 ? 128 : 256;
                launch_J = launch.block <= 256 ? 1 : launch.block / 256;
            }
            if (launch.r_occupied > 0) {
                unsigned int* next_item = reinterpret_cast<unsigned int*>(counters.data_ptr<int32_t>()) + counter++;
                const int64_t items = static_cast<int64_t>(launch.n_targets) *
                    ((launch.n_sources + kSources - 1) / kSources);
    #define TE_MASKED_LAUNCH(PP, JJ, GG)                                                                              \
                {                                                                                                     \
                    auto kernel = class_masked_te_kernel<Bin, PP, JJ, GG>;                                            \
                    const size_t dynamic = GG ? 0 : launch.shared;                                                    \
                    if (!GG) {                                                                                        \
                        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,      \
                                                            static_cast<int>(dynamic)));                              \
                    }                                                                                                 \
                    int resident = 0;                                                                                 \
                    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, PP, dynamic));    \
                    int64_t grid = std::min<int64_t>(items, static_cast<int64_t>(std::max(resident, 1)) *            \
                                                                multiprocessors);                                    \
                    if (GG) {                                                                                         \
                        grid = std::min<int64_t>(grid, static_cast<int64_t>(workspace_bytes / launch.shared));       \
                    }                                                                                                 \
                    kernel<<<static_cast<unsigned int>(std::max<int64_t>(1, grid)), PP, dynamic, stream>>>(           \
                        bins, npv.data_ptr<int32_t>(), dominant.data_ptr<int32_t>(), list_offsets_device,             \
                        use_list_device, list_ptr, pair_offsets.data_ptr<int64_t>(), count2.data_ptr<int32_t>(),      \
                        row_offsets_device, rows.data_ptr<int16_t>(), targets, launch.n_targets, class_sources,       \
                        launch.n_sources, output, n_vars, row_length, effective, lag, launch.r_occupied,              \
                        launch.bt_max, launch.bs_max, launch.mask_words, next_item,                                   \
                        GG ? workspace.data_ptr<uint8_t>() : nullptr, launch.shared);                                 \
                }
                if (launch.global) {
                    if (launch_P == 128) TE_MASKED_LAUNCH(128, 1, true)
                    else if (launch_J == 1) TE_MASKED_LAUNCH(256, 1, true)
                    else if (launch_J == 2) TE_MASKED_LAUNCH(256, 2, true)
                    else TE_MASKED_LAUNCH(256, 4, true)
                } else {
                    if (launch_P == 128) TE_MASKED_LAUNCH(128, 1, false)
                    else if (launch_J == 1) TE_MASKED_LAUNCH(256, 1, false)
                    else if (launch_J == 2) TE_MASKED_LAUNCH(256, 2, false)
                    else TE_MASKED_LAUNCH(256, 4, false)
                }
    #undef TE_MASKED_LAUNCH
                continue;
            }
            const unsigned int grid = static_cast<unsigned int>(static_cast<int64_t>(launch.n_targets) *
                ((launch.n_sources + kSources - 1) / kSources));
    #define TE_CLASS_LAUNCH(FO, PP, JJ)                                                                               \
            launch_class_kernel<Bin, FO, PP, JJ>(                                                                   \
                launch.shared, grid, stream, bins, npv.data_ptr<int32_t>(), dominant.data_ptr<int32_t>(),           \
                list_offsets_device, use_list_device, list_ptr, pair_offsets.data_ptr<int64_t>(),                   \
                count2.data_ptr<int32_t>(), row_offsets_device, rows.data_ptr<int16_t>(), dense_device, targets,    \
                launch.n_targets, class_sources, launch.n_sources, output, n_vars, row_length, effective, lag,      \
                static_cast<int>(row_space_bins), launch.masks)
            if (full_order) {
                if (P == 128) TE_CLASS_LAUNCH(true, 128, 1);
                else if (J == 1) TE_CLASS_LAUNCH(true, 256, 1);
                else if (J == 2) TE_CLASS_LAUNCH(true, 256, 2);
                else TE_CLASS_LAUNCH(true, 256, 4);
            } else {
                if (launch_P == 128) TE_CLASS_LAUNCH(false, 128, 1);
                else if (launch_J == 1) TE_CLASS_LAUNCH(false, 256, 1);
                else if (launch_J == 2) TE_CLASS_LAUNCH(false, 256, 2);
                else TE_CLASS_LAUNCH(false, 256, 4);
            }
    #undef TE_CLASS_LAUNCH
        }
        C10_CUDA_CHECK(cudaGetLastError());
    }
    // The device tensors above are released on return; the caching allocator orders the reuse on the stream.
    return true;
}

}  // namespace te_classes

// ── Global-memory kernel ─────────────────────────────────────────────────────
//
// bin_arrs stored as uint8 (bins 0..B-1, B <= 255; the pairs of a gene with more than 255 bins run
// te_gmem_global_kernel on int16 bins).
// Each block handles exactly one overflow pair.
// cnt3 in global memory (per-pair region via offset table); only marginals in SMEM.
//
// SMEM layout (dynamic, per-block):
//   float cnt2a[b_t*b_t]   at offset 0
//   float cnt2b[b_t*b_s]   after cnt2a
//   float cnt1[b_t]        after cnt2b
//   float warp_buf[WARPS] after cnt1
//
__global__ void te_gmem_kernel(
    const uint8_t* __restrict__ bin_arrs_u8, // (n_vars, T*K) uint8, row-major
    const int64_t* __restrict__ pairs,         // (n_overflow, 2) int64
    const int32_t* __restrict__ n_bins_arr,   // (n_vars,) int32
    const int64_t* __restrict__ cnt3_offsets,  // (n_overflow+1,) int64 prefix sum
    int32_t*       __restrict__ cnt3_gmem,     // (total_cnt3_cells,) int32, pre-zeroed
    float*         __restrict__ te_out,         // (n_overflow,) float32
    int T, int K, int tau, int L, int N
) {
    extern __shared__ char smem_buf[];

    const int pair_id = blockIdx.x;
    const int tid     = threadIdx.x;
    const int BLOCK   = blockDim.x;
    const int WARPS   = BLOCK / 32;
    const int TK      = T * K;

    const int target_var = (int)pairs[(int64_t)pair_id * 2    ];
    const int source_var = (int)pairs[(int64_t)pair_id * 2 + 1];
    const int b_t   = n_bins_arr[target_var];
    const int b_s   = n_bins_arr[source_var];
    const int b_t2  = b_t * b_t;
    const int b_t2_s = b_t2 * b_s;
    const int b_tb_s = b_t * b_s;

    // SMEM pointers (marginals only, cnt3 is in global memory)
    float* cnt2a    = (float*)smem_buf;
    float* cnt2b    = cnt2a + b_t2;
    float* cnt1_sm  = cnt2b + b_tb_s;
    float* warp_buf = cnt1_sm + b_t;

    // Global-memory cnt3 region for this pair (pre-zeroed by caller)
    int32_t* cnt3 = cnt3_gmem + cnt3_offsets[pair_id];

    // Per-pair bin_arrs base pointers (uint8)
    const uint8_t* target_base = bin_arrs_u8 + (int64_t)target_var * TK;
    const uint8_t* source_base = bin_arrs_u8 + (int64_t)source_var * TK;

    // ── Phase 0: clear SMEM marginals ─────────────────────────────────────────
    for (int b = tid; b < b_t2;  b += BLOCK) cnt2a[b]   = 0.0f;
    for (int b = tid; b < b_tb_s; b += BLOCK) cnt2b[b]   = 0.0f;
    for (int b = tid; b < b_t;   b += BLOCK) cnt1_sm[b] = 0.0f;
    __syncthreads();

    // ── Phase 1: build cnt3 in global memory via atomicAdd ──────────────────
    // Each block operates on its own cnt3 region → no inter-block conflicts.
    // L2 cache (~6 MB) can hold per-pair cnt3 (40-250 KB) for nearby pairs.
    if (K == 1) {
        for (int i = tid; i < L; i += BLOCK) {
            int xt1v = (int)__ldg(target_base + tau + i);
            int xtv  = (int)__ldg(target_base + i);
            int ytv  = (int)__ldg(source_base + i);
            atomicAdd(&cnt3[xt1v * b_tb_s + xtv * b_s + ytv], 1);
        }
    } else {
        for (int i = tid; i < N; i += BLOCK) {
            int t = i / K, c = i % K;
            int xt1v = (int)__ldg(target_base + (tau + t) * K + c);
            int xtv  = (int)__ldg(target_base + t * K + c);
            int ytv  = (int)__ldg(source_base + t * K + c);
            atomicAdd(&cnt3[xt1v * b_tb_s + xtv * b_s + ytv], 1);
        }
    }
    // __syncthreads() ensures all atomicAdds within this block are visible
    // to subsequent reads by threads in this same block.
    __syncthreads();

    // ── Phase 2: compute marginals from global-memory cnt3 ──────────────────
    // Each thread computes a subset of marginal cells.

    // cnt1[j] = sum_i sum_k cnt3[i,j,k]
    for (int j = tid; j < b_t; j += BLOCK) {
        int s = 0;
        for (int i = 0; i < b_t; i++)
            for (int k = 0; k < b_s; k++)
                s += cnt3[i * b_tb_s + j * b_s + k];
        cnt1_sm[j] = (float)s;
    }

    // cnt2a[i,j] = sum_k cnt3[i,j,k]
    for (int t = tid; t < b_t2; t += BLOCK) {
        int i = t / b_t, j = t % b_t;
        int s = 0;
        for (int k = 0; k < b_s; k++)
            s += cnt3[i * b_tb_s + j * b_s + k];
        cnt2a[t] = (float)s;
    }

    // cnt2b[j,k] = sum_i cnt3[i,j,k]
    for (int t = tid; t < b_tb_s; t += BLOCK) {
        int j = t / b_s, k = t % b_s;
        int s = 0;
        for (int i = 0; i < b_t; i++)
            s += cnt3[i * b_tb_s + j * b_s + k];
        cnt2b[t] = (float)s;
    }
    __syncthreads();

    // ── Phase 3: TE formula ───────────────────────────────────────────────────
    // Re-read cnt3 from global memory (sequential access → L2 friendly);
    // marginals from SMEM (fast).
    float te_local = 0.0f;
    for (int b = tid; b < b_t2_s; b += BLOCK) {
        int i  = b / b_tb_s;
        int jk = b % b_tb_s;
        int j  = jk / b_s;
        int k  = jk % b_s;

        float c3  = (float)cnt3[b];
        float c2a = cnt2a[i * b_t + j];
        float c2b = cnt2b[j * b_s + k];
        float c1  = cnt1_sm[j];
        float denom = c2a * c2b;

        if (c3 > 0.0f && denom > 0.0f)
            te_local += c3 * log2f(c3 * c1 / denom);
    }

    // ── Phase 4: block reduction ──────────────────────────────────────────────
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);
    if (tid == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = te_local / (float)N;
        te_out[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}


__global__ void te_gmem_skip_kernel(
    const uint8_t* __restrict__ bin_arrs_u8, // (n_vars, T*K) uint8, row-major
    const int64_t* __restrict__ pairs,         // (n_overflow, 2) int64
    const int32_t* __restrict__ n_bins_arr,   // (n_vars,) int32
    const int64_t* __restrict__ cnt3_offsets,  // (n_overflow+1,) int64 prefix sum
    int32_t*       __restrict__ cnt3_gmem,     // (total_cnt3_cells,) int32, pre-zeroed
    float*         __restrict__ te_out,         // (n_overflow,) float32
    int T, int K, int tau, int L, int N,
    const int32_t* __restrict__ dominant       // (n_vars,) most frequent bin of each variable over the sources
) {
    extern __shared__ char smem_buf[];

    const int pair_id = blockIdx.x;
    const int tid     = threadIdx.x;
    const int BLOCK   = blockDim.x;
    const int WARPS   = BLOCK / 32;
    const int TK      = T * K;

    const int target_var = (int)pairs[(int64_t)pair_id * 2    ];
    const int source_var = (int)pairs[(int64_t)pair_id * 2 + 1];
    const int b_t   = n_bins_arr[target_var];
    const int b_s   = n_bins_arr[source_var];
    const int b_t2  = b_t * b_t;
    const int b_t2_s = b_t2 * b_s;
    const int b_tb_s = b_t * b_s;

    // SMEM pointers (marginals only, cnt3 is in global memory)
    float* cnt2a    = (float*)smem_buf;
    float* cnt2b    = cnt2a + b_t2;
    float* cnt1_sm  = cnt2b + b_tb_s;
    float* warp_buf = cnt1_sm + b_t;

    // Global-memory cnt3 region for this pair (pre-zeroed by caller)
    int32_t* cnt3 = cnt3_gmem + cnt3_offsets[pair_id];

    // Per-pair bin_arrs base pointers (uint8)
    const uint8_t* target_base = bin_arrs_u8 + (int64_t)target_var * TK;
    const uint8_t* source_base = bin_arrs_u8 + (int64_t)source_var * TK;

    // ── Phase 0: clear SMEM marginals ─────────────────────────────────────────
    for (int b = tid; b < b_t2;  b += BLOCK) cnt2a[b]   = 0.0f;
    for (int b = tid; b < b_tb_s; b += BLOCK) cnt2b[b]   = 0.0f;
    for (int b = tid; b < b_t;   b += BLOCK) cnt1_sm[b] = 0.0f;
    __syncthreads();

    // ── Phase 1: build cnt3 in global memory via atomicAdd, except the samples of the dominant source bin d:
    // those are counted by (future, past) in shared memory (the cnt2a space, unused until Phase 2) and written
    // as the column d of cnt3 afterwards. The counts are the same integers.
    const int d = dominant[source_var];
    int32_t* dominant_counts = (int32_t*)cnt2a;     // b_t2 ints; Phase 0 set them to 0 (0.0f has the bits of 0)
    if (K == 1) {
        for (int i = tid; i < L; i += BLOCK) {
            int xt1v = (int)__ldg(target_base + tau + i);
            int xtv  = (int)__ldg(target_base + i);
            int ytv  = (int)__ldg(source_base + i);
            if (ytv == d) atomicAdd(&dominant_counts[xt1v * b_t + xtv], 1);
            else atomicAdd(&cnt3[xt1v * b_tb_s + xtv * b_s + ytv], 1);
        }
    } else {
        for (int i = tid; i < N; i += BLOCK) {
            int t = i / K, c = i % K;
            int xt1v = (int)__ldg(target_base + (tau + t) * K + c);
            int xtv  = (int)__ldg(target_base + t * K + c);
            int ytv  = (int)__ldg(source_base + t * K + c);
            if (ytv == d) atomicAdd(&dominant_counts[xt1v * b_t + xtv], 1);
            else atomicAdd(&cnt3[xt1v * b_tb_s + xtv * b_s + ytv], 1);
        }
    }
    __syncthreads();
    for (int a = tid; a < b_t2; a += BLOCK) cnt3[a * b_s + d] = dominant_counts[a];
    __syncthreads();

    // ── Phase 2: compute marginals from global-memory cnt3 ──────────────────
    // Each thread computes a subset of marginal cells.

    // cnt1[j] = sum_i sum_k cnt3[i,j,k]
    for (int j = tid; j < b_t; j += BLOCK) {
        int s = 0;
        for (int i = 0; i < b_t; i++)
            for (int k = 0; k < b_s; k++)
                s += cnt3[i * b_tb_s + j * b_s + k];
        cnt1_sm[j] = (float)s;
    }

    // cnt2a[i,j] = sum_k cnt3[i,j,k]
    for (int t = tid; t < b_t2; t += BLOCK) {
        int i = t / b_t, j = t % b_t;
        int s = 0;
        for (int k = 0; k < b_s; k++)
            s += cnt3[i * b_tb_s + j * b_s + k];
        cnt2a[t] = (float)s;
    }

    // cnt2b[j,k] = sum_i cnt3[i,j,k]
    for (int t = tid; t < b_tb_s; t += BLOCK) {
        int j = t / b_s, k = t % b_s;
        int s = 0;
        for (int i = 0; i < b_t; i++)
            s += cnt3[i * b_tb_s + j * b_s + k];
        cnt2b[t] = (float)s;
    }
    __syncthreads();

    // ── Phase 3: TE formula ───────────────────────────────────────────────────
    // Re-read cnt3 from global memory (sequential access → L2 friendly);
    // marginals from SMEM (fast).
    float te_local = 0.0f;
    for (int b = tid; b < b_t2_s; b += BLOCK) {
        int i  = b / b_tb_s;
        int jk = b % b_tb_s;
        int j  = jk / b_s;
        int k  = jk % b_s;

        float c3  = (float)cnt3[b];
        float c2a = cnt2a[i * b_t + j];
        float c2b = cnt2b[j * b_s + k];
        float c1  = cnt1_sm[j];
        float denom = c2a * c2b;

        if (c3 > 0.0f && denom > 0.0f)
            te_local += c3 * log2f(c3 * c1 / denom);
    }

    // ── Phase 4: block reduction ──────────────────────────────────────────────
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);
    if (tid == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = te_local / (float)N;
        te_out[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}


// ── Query SMEM opt-in limit ───────────────────────────────────────────────────
int64_t get_smem_optin() {
    int dev = 0, val = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return (int64_t)val;
}


// ── Compute per-pair cnt3 prefix-sum offsets (GPU) ────────────────────────────
torch::Tensor compute_cnt3_offsets(
    torch::Tensor pairs,        // (n_overflow, 2) int64 CUDA
    torch::Tensor n_bins_arr    // (n_vars,) int32 CUDA
) {
    const int64_t n = pairs.size(0);
    if (n == 0) {
        return torch::zeros({1}, pairs.options().dtype(torch::kInt64));
    }
    // sizes[i] = b_t[i]^2 * b_s[i]
    auto target_bins = n_bins_arr.index({pairs.select(1, 0)}).to(torch::kInt64);
    auto source_bins = n_bins_arr.index({pairs.select(1, 1)}).to(torch::kInt64);
    auto sizes = target_bins * target_bins * source_bins;  // (n,)

    // Build prefix sum: offsets[0]=0, offsets[i+1] = offsets[i] + sizes[i]
    auto offsets = torch::empty({n + 1}, pairs.options().dtype(torch::kInt64));
    offsets[0] = 0;
    offsets.slice(0, 1, n + 1).copy_(torch::cumsum(sizes, 0));
    return offsets;
}


// Class execution of overflow pairs (the global-memory pairs of the plan) without a cnt3 buffer: counts are kept for
// the occupied target rows only, so the layout of a class mostly fits the shared memory of a block, and the TE sum
// visits the nonzero cells through multi-word masks. It replays the block of block_size threads of te_gmem_launch
// (the same values). Returns an empty tensor, before any TE launch, when a class does not fit (or with
// the hook histogram_te=established); te_gmem_launch then runs.
torch::Tensor te_gmem_classes_launch(
    torch::Tensor bin_arrs_u8,   // (n_vars, T*K) uint8 CUDA
    torch::Tensor pairs,          // (n_overflow, 2) int64 CUDA
    torch::Tensor n_bins_arr,    // (n_vars,) int32 CUDA
    int T, int K, int tau,
    int block_size
) {
    const c10::cuda::CUDAGuard device_guard(bin_arrs_u8.device());   // the device of the data
    auto te = torch::empty({pairs.size(0)}, pairs.options().dtype(torch::kFloat32));
    if (pairs.size(0) > 0 &&
        te_classes::run_classes<uint8_t>(bin_arrs_u8, n_bins_arr, T, K, tau, block_size, false, 0,
                                         static_cast<size_t>(get_smem_optin()), te, 0, 0, pairs, 0, true)) {
        return te;
    }
    return torch::empty({0}, pairs.options().dtype(torch::kFloat32));
}


// ── Global-memory kernel with global marginals ───────────────────────────────
//
// For the pairs whose marginals do not fit the shared memory of a block (2 b_t^2 + b_t floats of te_gmem_kernel
// above the device limit, more than 181 bins on a GPU of 99 KB) and for the bins of a variable with more than 255
// bins (int16). cnt3 and the marginals of each pair are in global workspaces with 64-bit indices. The arithmetic
// and the order are those of te_gmem_kernel for the same block (thread tid sums the cells tid, tid + BLOCK, ... of
// the index (future b_t + past) b_s + other in increasing order, then the block reduction), so the values are those
// of that kernel and of the native backend.
template <typename Bin>
__global__ __launch_bounds__(1024, 1) void te_gmem_global_kernel(
    const Bin*     __restrict__ bins,              // (n_vars, T*K), row-major
    const int64_t* __restrict__ pairs,             // (n_pairs, 2) int64
    const int32_t* __restrict__ n_bins_arr,        // (n_vars,) int32
    const int64_t* __restrict__ cnt3_offsets,      // (n_pairs + 1,) prefix sum of b_t^2 b_s
    const int64_t* __restrict__ marginal_offsets,  // (n_pairs + 1,) prefix sum of b_t^2 + b_t b_s + b_t
    int32_t*       __restrict__ cnt3_gmem,         // pre-zeroed
    float*         __restrict__ marginal_gmem,
    float*         __restrict__ te_out,            // (n_pairs,) float32
    int T, int K, int tau, int L, int N
) {
    __shared__ float warp_buf[32];
    const int pair_id = blockIdx.x;
    const int tid     = threadIdx.x;
    const int BLOCK   = blockDim.x;
    const int WARPS   = BLOCK / 32;
    const int64_t TK  = (int64_t)T * K;

    const int target_var = (int)pairs[(int64_t)pair_id * 2    ];
    const int source_var = (int)pairs[(int64_t)pair_id * 2 + 1];
    const int b_t = n_bins_arr[target_var];
    const int b_s = n_bins_arr[source_var];
    const int64_t b_t2   = (int64_t)b_t * b_t;
    const int64_t b_tb_s = (int64_t)b_t * b_s;
    const int64_t b_t2_s = b_t2 * b_s;

    int32_t* cnt3  = cnt3_gmem + cnt3_offsets[pair_id];
    float*   cnt2a = marginal_gmem + marginal_offsets[pair_id];
    float*   cnt2b = cnt2a + b_t2;
    float*   cnt1  = cnt2b + b_tb_s;
    const Bin* target_base = bins + (int64_t)target_var * TK;
    const Bin* source_base = bins + (int64_t)source_var * TK;

    if (K == 1) {
        for (int i = tid; i < L; i += BLOCK) {
            const int xt1v = (int)target_base[tau + i];
            const int xtv  = (int)target_base[i];
            const int ytv  = (int)source_base[i];
            atomicAdd(&cnt3[xt1v * b_tb_s + xtv * (int64_t)b_s + ytv], 1);
        }
    } else {
        for (int i = tid; i < N; i += BLOCK) {
            const int t = i / K, c = i % K;
            const int xt1v = (int)target_base[(int64_t)(tau + t) * K + c];
            const int xtv  = (int)target_base[(int64_t)t * K + c];
            const int ytv  = (int)source_base[(int64_t)t * K + c];
            atomicAdd(&cnt3[xt1v * b_tb_s + xtv * (int64_t)b_s + ytv], 1);
        }
    }
    __syncthreads();

    // Marginals as exact integer sums, each rounded once to float32
    for (int j = tid; j < b_t; j += BLOCK) {
        int s = 0;
        for (int i = 0; i < b_t; i++)
            for (int k = 0; k < b_s; k++)
                s += cnt3[i * b_tb_s + j * (int64_t)b_s + k];
        cnt1[j] = (float)s;
    }
    for (int64_t t = tid; t < b_t2; t += BLOCK) {
        const int i = (int)(t / b_t), j = (int)(t % b_t);
        int s = 0;
        for (int k = 0; k < b_s; k++)
            s += cnt3[i * b_tb_s + j * (int64_t)b_s + k];
        cnt2a[t] = (float)s;
    }
    for (int64_t t = tid; t < b_tb_s; t += BLOCK) {
        const int j = (int)(t / b_s), k = (int)(t % b_s);
        int s = 0;
        for (int i = 0; i < b_t; i++)
            s += cnt3[i * b_tb_s + j * (int64_t)b_s + k];
        cnt2b[t] = (float)s;
    }
    __syncthreads();

    float te_local = 0.0f;
    for (int64_t b = tid; b < b_t2_s; b += BLOCK) {
        const int i = (int)(b / b_tb_s);
        const int64_t jk = b % b_tb_s;
        const int j = (int)(jk / b_s);
        const int k = (int)(jk % b_s);
        const float c3 = (float)cnt3[b];
        const float denom = cnt2a[i * (int64_t)b_t + j] * cnt2b[j * (int64_t)b_s + k];
        if (c3 > 0.0f && denom > 0.0f)
            te_local = fmaf(c3, __log2f(__fdividef(c3 * cnt1[j], denom)), te_local);
    }

    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);
    if (tid == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = __fdividef(te_local, (float)N);
        te_out[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}


// The pairs of te_gmem_global_kernel: one launch with workspaces sized from the bins of the pairs (the caller
// splits the pair list so that the workspaces fit the device memory).
torch::Tensor te_gmem_global_launch(
    torch::Tensor bins,          // (n_vars, T*K) uint8 or int16 CUDA
    torch::Tensor pairs,         // (n_pairs, 2) int64 CUDA
    torch::Tensor n_bins_arr,    // (n_vars,) int32 CUDA
    int T, int K, int tau,
    int block_size
) {
    const int64_t n_pairs64 = pairs.size(0);
    TORCH_CHECK(n_pairs64 <= (int64_t)INT_MAX,
        "n_pairs (", n_pairs64, ") exceeds INT_MAX grid limit; split into smaller batches");
    TORCH_CHECK(block_size >= 32 && block_size <= 1024 && block_size % 32 == 0, "block_size must be 32 to 1024");
    auto te = torch::empty({n_pairs64}, pairs.options().dtype(torch::kFloat32));
    if (n_pairs64 == 0) return te;
    const c10::cuda::CUDAGuard guard(bins.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto target_bins = n_bins_arr.index({pairs.select(1, 0)}).to(torch::kInt64);
    auto source_bins = n_bins_arr.index({pairs.select(1, 1)}).to(torch::kInt64);
    auto cnt3_sizes = target_bins * target_bins * source_bins;
    auto marginal_sizes = target_bins * target_bins + target_bins * source_bins + target_bins;
    auto cnt3_offsets = torch::zeros({n_pairs64 + 1}, pairs.options().dtype(torch::kInt64));
    auto marginal_offsets = torch::zeros({n_pairs64 + 1}, pairs.options().dtype(torch::kInt64));
    cnt3_offsets.slice(0, 1, n_pairs64 + 1).copy_(torch::cumsum(cnt3_sizes, 0));
    marginal_offsets.slice(0, 1, n_pairs64 + 1).copy_(torch::cumsum(marginal_sizes, 0));
    const int64_t total_cnt3 = cnt3_offsets[n_pairs64].item<int64_t>();
    const int64_t total_marginals = marginal_offsets[n_pairs64].item<int64_t>();
    auto cnt3_gmem = torch::zeros({total_cnt3}, pairs.options().dtype(torch::kInt32));
    auto marginal_gmem = torch::empty({total_marginals}, pairs.options().dtype(torch::kFloat32));
    const int L = T - tau;
    const int N = L * K;
#define TENEX_GMEM_GLOBAL(BinT)                                                                                   \
    te_gmem_global_kernel<BinT><<<(unsigned int)n_pairs64, block_size, 0, stream>>>(                              \
        bins.data_ptr<BinT>(), pairs.data_ptr<int64_t>(), n_bins_arr.data_ptr<int32_t>(),                        \
        cnt3_offsets.data_ptr<int64_t>(), marginal_offsets.data_ptr<int64_t>(), cnt3_gmem.data_ptr<int32_t>(),   \
        marginal_gmem.data_ptr<float>(), te.data_ptr<float>(), T, K, tau, L, N)
    if (bins.scalar_type() == torch::kUInt8) {
        TENEX_GMEM_GLOBAL(uint8_t);
    } else {
        TORCH_CHECK(bins.scalar_type() == torch::kInt16, "bins must be uint8 or int16");
        TENEX_GMEM_GLOBAL(int16_t);
    }
#undef TENEX_GMEM_GLOBAL
    C10_CUDA_CHECK(cudaGetLastError());
    return te;
}


// ── Python-facing launcher ─────────────────────────────────────────────────────
torch::Tensor te_gmem_launch(
    torch::Tensor bin_arrs_u8,   // (n_vars, T*K) uint8 CUDA
    torch::Tensor pairs,          // (n_overflow, 2) int64 CUDA
    torch::Tensor n_bins_arr,    // (n_vars,) int32 CUDA
    torch::Tensor cnt3_offsets,  // (n_overflow+1,) int64 CUDA
    int64_t total_cnt3,           // total cnt3 cells (= cnt3_offsets[-1])
    int T, int K, int tau,
    int block_size,
    int smem_bytes                // pre-computed SMEM size for marginals
) {
    const c10::cuda::CUDAGuard device_guard(bin_arrs_u8.device());   // the device of the data
    const int64_t n_pairs64 = pairs.size(0);
    TORCH_CHECK(n_pairs64 <= (int64_t)INT_MAX,
        "n_pairs (", n_pairs64, ") exceeds INT_MAX grid limit; split into smaller batches");
    int n_overflow = (int)n_pairs64;
    if (n_overflow == 0) {
        return torch::empty({0}, pairs.options().dtype(torch::kFloat32));
    }

    int L = T - tau;
    int N = L * K;

    // Allocate and zero global-memory cnt3 buffer
    auto cnt3_gmem = torch::zeros({total_cnt3},
                                  pairs.options().dtype(torch::kInt32));
    auto te = torch::empty({n_overflow},
                            pairs.options().dtype(torch::kFloat32));

    if (!te_classes::established_requested()) {
        // Most frequent bin of every variable over the source positions (no other buffer: the dominant samples
        // are counted in shared memory by the kernel).
        const c10::cuda::CUDAGuard guard(bin_arrs_u8.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int n_vars = (int)n_bins_arr.numel();
        const torch::Tensor npv = n_bins_arr.to(torch::kInt32).contiguous();
        const int global_bins = (int)npv.max().item<int32_t>();
        torch::Tensor dominant = torch::empty({n_vars}, pairs.options().dtype(torch::kInt32));
        torch::Tensor others = torch::empty({n_vars}, pairs.options().dtype(torch::kInt64));
        te_classes::dominant_bin_kernel<uint8_t><<<n_vars, te_classes::kPrepBlock, global_bins * sizeof(int32_t), stream>>>(
            bin_arrs_u8.data_ptr<uint8_t>(), npv.data_ptr<int32_t>(), (int64_t)T * K, (int64_t)N,
            dominant.data_ptr<int32_t>(), others.data_ptr<int64_t>());
        C10_CUDA_CHECK(cudaGetLastError());
        cudaFuncSetAttribute(te_gmem_skip_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        te_gmem_skip_kernel<<<n_overflow, block_size, smem_bytes, stream>>>(
            bin_arrs_u8.data_ptr<uint8_t>(), pairs.data_ptr<int64_t>(), n_bins_arr.data_ptr<int32_t>(),
            cnt3_offsets.data_ptr<int64_t>(), cnt3_gmem.data_ptr<int32_t>(), te.data_ptr<float>(),
            T, K, tau, L, N, dominant.data_ptr<int32_t>());
        C10_CUDA_CHECK(cudaGetLastError());
        return te;
    }

    cudaFuncSetAttribute(
        te_gmem_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );

    te_gmem_kernel<<<n_overflow, block_size, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        bin_arrs_u8.data_ptr<uint8_t>(),
        pairs.data_ptr<int64_t>(),
        n_bins_arr.data_ptr<int32_t>(),
        cnt3_offsets.data_ptr<int64_t>(),
        cnt3_gmem.data_ptr<int32_t>(),
        te.data_ptr<float>(),
        T, K, tau, L, N
    );
    return te;
}


// ── TE of binary data from exact counts (the GEMM-B2 kernel) ─────────────────
//
// For target i and source j: C = count(future_i = 1, past_i = 1, past_j = 1), D = count(past_i = 1, past_j = 1),
// E = count(future_i = 1, past_j = 1) (the three matrix products of GEMM-B2), n_f, n_p, n_fp = counts of
// future_i = 1, past_i = 1 and both, n_p_j = count of past_j = 1, N samples. Every count is an exact integer. The
// TE of a pair is formed with the arithmetic and the order of the histogram kernels of two bins (Full-SMEM, and
// the native backend): the term of the cell (future, past, other) is the one of thread future*4 + past*2 + other,
// fmaf(c3, __log2f(__fdividef(c3 c1, c2a c2b)), 0), and the warp reduction adds the eight terms as
// ((t0 + t4) + (t2 + t6)) + ((t1 + t5) + (t3 + t7)) before __fdividef by N.
__device__ __forceinline__ float binary_te_term(int64_t c3, int64_t c2a, int64_t c2b, int64_t c1) {
    const float count3 = static_cast<float>(c3);
    const float denominator = __fmul_rn(static_cast<float>(c2a), static_cast<float>(c2b));
    if (!(count3 > 0.0f && denominator > 0.0f)) return 0.0f;
    const float ratio = __fdividef(__fmul_rn(count3, static_cast<float>(c1)), denominator);
    return fmaf(count3, __log2f(ratio), 0.0f);
}

template <typename Count>
__global__ void te_binary_counts_kernel(
    const Count* __restrict__ C, const Count* __restrict__ D, const Count* __restrict__ E, int64_t ld,
    const int64_t* __restrict__ n_f, const int64_t* __restrict__ n_p, const int64_t* __restrict__ n_fp,
    const int64_t* __restrict__ n_p_j, float* __restrict__ te_out, int64_t n, int64_t m, int64_t N
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n * m) return;
    const int64_t i = index / m;
    const int64_t j = index - i * m;
    const int64_t c = static_cast<int64_t>(C[i * ld + j]);
    const int64_t d = static_cast<int64_t>(D[i * ld + j]);
    const int64_t e = static_cast<int64_t>(E[i * ld + j]);
    const int64_t nf = n_f[i], np = n_p[i], nfp = n_fp[i], npj = n_p_j[j];
    // cnt1[past], cnt2a[future, past] of the target and cnt2b[past, other] of the pair
    const int64_t c1_0 = N - np, c1_1 = np;
    const int64_t c2a00 = N - nf - np + nfp, c2a01 = np - nfp, c2a10 = nf - nfp, c2a11 = nfp;
    const int64_t c2b00 = N - np - npj + d, c2b01 = npj - d, c2b10 = np - d, c2b11 = d;
    const float t0 = binary_te_term(N - nf - np - npj + nfp + d + e - c, c2a00, c2b00, c1_0);   // [0,0,0]
    const float t1 = binary_te_term(npj - d - e + c, c2a00, c2b01, c1_0);                       // [0,0,1]
    const float t2 = binary_te_term(np - d - nfp + c, c2a01, c2b10, c1_1);                      // [0,1,0]
    const float t3 = binary_te_term(d - c, c2a01, c2b11, c1_1);                                 // [0,1,1]
    const float t4 = binary_te_term(nf - e - nfp + c, c2a10, c2b00, c1_0);                      // [1,0,0]
    const float t5 = binary_te_term(e - c, c2a10, c2b01, c1_0);                                 // [1,0,1]
    const float t6 = binary_te_term(nfp - c, c2a11, c2b10, c1_1);                               // [1,1,0]
    const float t7 = binary_te_term(c, c2a11, c2b11, c1_1);                                     // [1,1,1]
    const float te = __fadd_rn(__fadd_rn(__fadd_rn(t0, t4), __fadd_rn(t2, t6)),
                               __fadd_rn(__fadd_rn(t1, t5), __fadd_rn(t3, t7)));
    // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
    const float te_value = __fdividef(te, static_cast<float>(N));
    te_out[index] = te_value > 0.0f ? te_value : 0.0f;
}

torch::Tensor te_binary_counts_launch(
    torch::Tensor C, torch::Tensor D, torch::Tensor E,   // (n, m) counts: int32, int64 or float32 (exact integers)
    torch::Tensor n_f, torch::Tensor n_p, torch::Tensor n_fp,   // (n,) int64 counts of the targets
    torch::Tensor n_p_j,                                 // (m,) int64 counts of the sources
    int64_t N                                            // samples
) {
    TORCH_CHECK(C.is_cuda() && C.dim() == 2, "C must be a CUDA matrix");
    TORCH_CHECK(D.sizes() == C.sizes() && E.sizes() == C.sizes() && D.scalar_type() == C.scalar_type() &&
                E.scalar_type() == C.scalar_type(), "C, D and E must have one shape and one type");
    const int64_t n = C.size(0), m = C.size(1);
    if (!(C.stride(1) == 1 && D.strides() == C.strides() && E.strides() == C.strides())) {
        C = C.contiguous(); D = D.contiguous(); E = E.contiguous();
    }
    for (const torch::Tensor* t : {&n_f, &n_p, &n_fp, &n_p_j}) {
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kInt64 && t->dim() == 1 && t->is_contiguous(),
                    "the marginal counts must be contiguous CUDA int64 vectors");
    }
    TORCH_CHECK(n_f.numel() == n && n_p.numel() == n && n_fp.numel() == n && n_p_j.numel() == m,
                "the marginal counts do not match C");
    const c10::cuda::CUDAGuard guard(C.device());
    auto te = torch::empty({n, m}, C.options().dtype(torch::kFloat32));
    if (n * m == 0) return te;
    const int threads = 256;
    const int64_t blocks = (n * m + threads - 1) / threads;
    TORCH_CHECK(blocks <= (int64_t)INT_MAX, "te_binary_counts_launch: too many pairs for one launch");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t ld = C.stride(0);
#define TENEX_BINARY_COUNTS(T)                                                                                    \
    te_binary_counts_kernel<T><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(                         \
        C.data_ptr<T>(), D.data_ptr<T>(), E.data_ptr<T>(), ld, n_f.data_ptr<int64_t>(), n_p.data_ptr<int64_t>(),   \
        n_fp.data_ptr<int64_t>(), n_p_j.data_ptr<int64_t>(), te.data_ptr<float>(), n, m, N)
    if (C.scalar_type() == torch::kInt32) {
        TENEX_BINARY_COUNTS(int32_t);
    } else if (C.scalar_type() == torch::kInt64) {
        TENEX_BINARY_COUNTS(int64_t);
    } else {
        TORCH_CHECK(C.scalar_type() == torch::kFloat32, "C, D and E must be int32, int64 or float32 counts");
        TENEX_BINARY_COUNTS(float);
    }
#undef TENEX_BINARY_COUNTS
    C10_CUDA_CHECK(cudaGetLastError());
    return te;
}

#include "kernel_code.h"
#include "kernel_code_bindings.h"

TENEX_KERNEL_CODE_MODULE(te_gmem_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(m);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("te_gmem_classes_launch", &te_gmem_classes_launch,
          "Overflow pairs by classes (no cnt3 buffer; same values as te_gmem_launch), or an empty tensor");
    m.def("te_gmem_launch", &te_gmem_launch,
          "Global-memory kernel: cnt3 in device DRAM (per-pair offset table), SMEM marginals, uint8 bin_arrs");
    m.def("compute_cnt3_offsets", &compute_cnt3_offsets,
          "Compute prefix-sum offsets for per-pair global-memory cnt3 allocation");
    m.def("get_smem_optin", &get_smem_optin,
          "Max configurable dynamic SMEM per block for current device");
    m.def("te_gmem_global_launch", &te_gmem_global_launch,
          "Global-memory kernel with global marginals (any bin count of uint8 or int16 bins)");
    m.def("te_binary_counts_launch", &te_binary_counts_launch,
          "TE of binary data from the exact counts of the GEMM-B2 matrix products (native arithmetic)");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
"""

# ── Python module cache ────────────────────────────────────────────────────────

_te_gmem_module = None
_te_gmem_lock = threading.Lock()

def _load_module():
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _te_gmem_module
    if _te_gmem_module is not None:
        return _te_gmem_module

    with _te_gmem_lock:
        if _te_gmem_module is not None:
            return _te_gmem_module

        from ._loader import selected_aot
        _mod = selected_aot("te_gmem", ("te_gmem_global_launch", "te_binary_counts_launch"))
        if _mod is not None:
            _te_gmem_module = _mod
            return _te_gmem_module

        import torch.utils.cpp_extension as cpp_ext
        # (the developer and test switches of tenex._hooks are pushed into it, as into the compiled module)
        from ._loader import prepare_code
        _te_gmem_module = prepare_code(cpp_ext.load_inline(
            name='te_gmem',
            cpp_sources='',
            cuda_sources=_CUDA_SRC_GMEM,
            extra_include_paths=[str(Path(__file__).resolve().parents[1] / 'csrc')],
            extra_cuda_cflags=['-O3', '--use_fast_math'],
            verbose=False,
        ))
        return _te_gmem_module


# ── Public API ─────────────────────────────────────────────────────────────────

def compute_te_gmem(
    bin_arrs:    torch.Tensor,   # (n_vars, T, K) int32 or uint8 CUDA
    n_bins_arr:  torch.Tensor,   # (n_vars,) int32 CUDA
    pairs:       torch.Tensor,   # (n_overflow, 2) int64 CUDA
    tau:          int = 1,
    block_size:  Optional[int] = None,
) -> np.ndarray:
    """
    Compute TE for overflow pairs using the global-memory kernel.

    Replaces the scatter_add fallback for pairs that exceed the Adaptive-SMEM
    budget. Uses per-pair global-memory cnt3 with SMEM-only marginals, dramatically
    reducing intermediate tensor allocation (~25× memory traffic reduction).

    bin_arrs can be int32 or int16 (auto-converted), int8 or uint8 (preferred, 4× smaller). Bins below 256 are
    packed in 8 bits; a variable with more bins keeps int16 bins and its pairs run the global-marginal kernel.
    The pairs whose marginals do not fit the shared memory of a block, and that the class execution does not
    take, run that kernel too: every pair gets the values of the established kernel for the same block, the
    values of backend='native'.
    """
    if pairs.shape[0] == 0:
        return np.empty(0, dtype=np.float32)

    mod = _load_module()

    T = bin_arrs.shape[1]
    K = bin_arrs.shape[2]
    L = T - tau
    N = L * K

    # Ensure C-contiguous layout — CUDA kernel assumes row-major (var, time) strides.
    # bin_arrs from remap_bins/discretize may be Fortran-ordered (stride=(1, N_genes, ...))
    # which would cause raw pointer arithmetic to read from wrong memory locations.
    bin_arrs = bin_arrs.contiguous()

    # Convert bin_arrs to uint8, or to int16 when a bin value is 256 or more
    if bin_arrs.dtype in (torch.int32, torch.int16):
        _max_val = int(bin_arrs.max().item())
        if _max_val >= 32768:
            raise ValueError(f"GMEM kernel holds at most 32768 bins of one variable, got a bin value of {_max_val}")
        bin_arrs_u8 = (bin_arrs.to(torch.uint8) if _max_val < 256
                       else bin_arrs.to(torch.int16)).view(bin_arrs.shape[0], -1)
    elif bin_arrs.dtype == torch.uint8:
        bin_arrs_u8 = bin_arrs.view(bin_arrs.shape[0], -1)
    elif bin_arrs.dtype == torch.int8:
        bin_arrs_u8 = bin_arrs.view(torch.uint8).view(bin_arrs.shape[0], -1)
    else:
        raise ValueError(f"bin_arrs dtype must be int32/int16/int8/uint8, got {bin_arrs.dtype}")

    # Auto block size
    if block_size is None:
        from tenex.kernels import _next_pow2
        b_max = int(n_bins_arr.max().item())
        block_size = max(128, min(1024, _next_pow2(max(N, 2 * b_max * b_max))))

    # SMEM for marginals (pre-computed on Python side)
    b_max = int(n_bins_arr.max().item())
    WARPS = block_size // 32
    smem_bytes = (b_max * b_max * 4   # cnt2a (b_t*b_t floats)
                + b_max * b_max * 4   # cnt2b (b_t*b_s floats, overestimate with b_t)
                + b_max * 4           # cnt1
                + WARPS * 4)          # warp_buf

    n_pairs = pairs.shape[0]
    if bin_arrs_u8.dtype == torch.int16:
        # More than 255 bins: only the kernel with global marginals reads int16 bins.
        return _gmem_global(mod, bin_arrs_u8, pairs, n_bins_arr, T, K, tau, block_size)

    # Class execution first (no cnt3 buffer, one call for all pairs); an empty result means it declined.
    classes = getattr(mod, "te_gmem_classes_launch", None)
    if classes is not None:
        te_gpu = classes(bin_arrs_u8, pairs, n_bins_arr, T, K, tau, block_size)
        if te_gpu.numel() == n_pairs:
            return te_gpu.cpu().numpy()

    # The established kernel keeps the 2-D and 1-D marginals of the worst-case pair in shared memory: check that
    # footprint against the device limit (above it the kernel with global marginals runs).
    with torch.cuda.device(bin_arrs_u8.device):   # the device of the data, whatever the current device
        max_smem = _device_shared_limit(int(mod.get_smem_optin()))
    if max_smem <= 0:
        max_smem = torch.cuda.get_device_properties(bin_arrs_u8.device).shared_memory_per_block
    if smem_bytes > max_smem:
        # The marginals of the established kernel do not fit the shared memory here. The class execution runs
        # over groups of targets when it can take the pairs; otherwise the kernel with global marginals runs.
        # Both give the values of the established kernel for this block.
        if classes is not None and _class_execution_refusal(pairs, b_max, N, bin_arrs_u8.shape[0]) is None:
            te_groups = _classes_by_target_groups(classes, bin_arrs_u8, pairs, n_bins_arr, T, K, tau, block_size)
            if te_groups is not None:
                return te_groups
        return _gmem_global(mod, bin_arrs_u8, pairs, n_bins_arr, T, K, tau, block_size)

    # Compute per-pair cnt3 sizes (b_t*b_t*b_s int32 each).
    # The cnt3 buffer of a launch and its other arrays (two words of each variable; the offsets, bin products and TE
    # value of each pair: at most 64 bytes a pair) take the device memory available now, each counted in the
    # segments of the PyTorch allocator.
    from tenex._memory_plan import fits
    from tenex._memory_plan import fitting_items
    from tenex.kernels import available_device_bytes
    device = bin_arrs_u8.device
    room = available_device_bytes(device)
    per_variable = (16 * int(n_bins_arr.numel()),)

    # Compute per-pair cnt3 element counts on CPU for cheap batch splitting
    pairs_cpu   = pairs.cpu().numpy()
    n_arr_cpu   = n_bins_arr.cpu().numpy()
    Bt_arr      = n_arr_cpu[pairs_cpu[:, 0]].astype(np.int64)
    Bs_arr      = n_arr_cpu[pairs_cpu[:, 1]].astype(np.int64)
    cnt3_sizes  = Bt_arr * Bt_arr * Bs_arr        # (n_pairs,) int64

    # Check if all fits in one batch
    total_cnt3 = int(cnt3_sizes.sum())
    if fits(room, *per_variable, 64 * len(cnt3_sizes), 4 * total_cnt3, device=device):
        # Single-batch fast path
        cnt3_offsets = mod.compute_cnt3_offsets(pairs, n_bins_arr)
        te_gpu = mod.te_gmem_launch(
            bin_arrs_u8, pairs, n_bins_arr, cnt3_offsets,
            total_cnt3, T, K, tau, block_size, smem_bytes,
        )
        return te_gpu.cpu().numpy()

    # Multi-batch path: the most pairs from the start of a batch whose arrays fit the room (at least one pair)
    prefix     = np.concatenate([[0], np.cumsum(cnt3_sizes)])
    te_out     = np.empty(n_pairs, dtype=np.float32)
    batch_start = 0
    while batch_start < n_pairs:
        def sizes_of(count, start=batch_start):
            return 64 * count, 4 * int(prefix[start + count] - prefix[start])
        batch_end = batch_start + fitting_items(n_pairs - batch_start, sizes_of, room, held=per_variable, device=device)

        pairs_batch  = pairs[batch_start:batch_end]
        batch_total  = int(cnt3_sizes[batch_start:batch_end].sum())
        cnt3_off_b   = mod.compute_cnt3_offsets(pairs_batch, n_bins_arr)
        te_batch     = mod.te_gmem_launch(
            bin_arrs_u8, pairs_batch, n_bins_arr, cnt3_off_b,
            batch_total, T, K, tau, block_size, smem_bytes,
        )
        te_out[batch_start:batch_end] = te_batch.cpu().numpy()
        batch_start = batch_end

    return te_out


# Class execution of the pairs above the shared memory (te_gmem_classes_launch): the limits that do not follow the
# free memory of the device.
_CLASS_BIN_LIMIT = 181              # bins of one variable
_CLASS_SAMPLE_LIMIT = 1 << 24       # (T - tau) * K
# Test-only bound of the pair map (8 B for each target and source of one call) of a call that is repeated over
# groups of targets. None: the groups follow what the class execution takes on the device (a declined group is
# split in two).
_CLASS_PAIR_MAP_BYTES = None


def _class_execution_refusal(pairs, b_max, n_samples, n_vars):
    """Why the class execution cannot take these pairs whatever the free memory of the device, or None."""
    from tenex import _hooks
    if _hooks.get("histogram_te") == "established":
        return "the test hook histogram_te=established switches the class execution off"
    if b_max > _CLASS_BIN_LIMIT:
        return f"The class execution holds at most {_CLASS_BIN_LIMIT} bins of one variable"
    if n_samples > _CLASS_SAMPLE_LIMIT:
        return (f"The class execution counts at most 2^24 = {_CLASS_SAMPLE_LIMIT} samples and (T - tau) * K is "
                f"{n_samples}")
    targets = pairs[:, 0].to(torch.int64)
    sources = pairs[:, 1].to(torch.int64)
    if bool((targets == sources).any()):
        return "The pair list holds a pair of a variable with itself"
    if int(torch.unique(targets * n_vars + sources).numel()) != pairs.shape[0]:
        return "The pair list holds a pair more than once"
    return None


def _classes_by_target_groups(classes, bin_arrs_u8, pairs, n_bins_arr, T, K, tau, block_size):
    """The class execution over groups of targets, after a call for all pairs was declined (its pair map and
    workspaces did not fit the device memory available): the targets are halved where a call is declined, down to
    one target (with _CLASS_PAIR_MAP_BYTES set, groups whose pair map stays within it). A pair has the value of the
    single call. Returns None when the pairs are one group already or a group of one target is declined."""
    unique_targets, slot = torch.unique(pairs[:, 0], sorted=True, return_inverse=True)
    n_targets = int(unique_targets.numel())
    order = torch.argsort(slot, stable=True)
    if _CLASS_PAIR_MAP_BYTES is None:
        if n_targets <= 1:
            return None
        sorted_slot = slot[order].contiguous()
        te = torch.empty(pairs.shape[0], dtype=torch.float32, device=pairs.device)
        pending = [(n_targets // 2, n_targets), (0, n_targets // 2)]
        while pending:
            first, last = pending.pop()
            bounds = torch.searchsorted(
                sorted_slot, torch.tensor([first, last], dtype=sorted_slot.dtype, device=pairs.device)).tolist()
            if bounds[1] <= bounds[0]:
                continue
            index = order[bounds[0]:bounds[1]]
            part = classes(bin_arrs_u8, pairs[index].contiguous(), n_bins_arr, T, K, tau, block_size)
            if part.numel() == index.numel():
                te[index] = part
            elif last - first > 1:
                middle = (first + last) // 2
                pending += [(middle, last), (first, middle)]
            else:
                return None
        return te.cpu().numpy()
    n_sources = int(torch.unique(pairs[:, 1]).numel())
    targets_per_call = max(1, _CLASS_PAIR_MAP_BYTES // (8 * n_sources))
    if n_targets <= targets_per_call:
        return None
    starts = torch.arange(0, n_targets + targets_per_call, targets_per_call, device=pairs.device)
    bounds = torch.searchsorted(slot[order].contiguous(), starts).tolist()
    te = torch.empty(pairs.shape[0], dtype=torch.float32, device=pairs.device)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi <= lo:
            continue
        index = order[lo:hi]
        part = classes(bin_arrs_u8, pairs[index].contiguous(), n_bins_arr, T, K, tau, block_size)
        if part.numel() != index.numel():
            return None
        te[index] = part
    return te.cpu().numpy()


def _gmem_global(mod, bins, pairs, n_bins_arr, T, K, tau, block_size):
    """The pairs with te_gmem_global_launch (cnt3 and marginals of each pair in global memory), in launches whose
    workspaces fit the device memory available. The split follows the memory only; every pair has the same value in
    any launch."""
    from tenex.kernels import available_device_bytes
    n_arr = n_bins_arr.to(torch.int64).cpu().numpy()
    pairs_cpu = pairs.cpu().numpy()
    b_t = n_arr[pairs_cpu[:, 0]]
    b_s = n_arr[pairs_cpu[:, 1]]
    cells = b_t * b_t * b_s + b_t * b_t + b_t * b_s + b_t           # int32 counts and float32 marginals
    # bytes of a pair in a launch: its cells, and its copy of the pair, two offsets and its TE value (40 bytes)
    cells = cells + 10
    capacity = available_device_bytes(bins.device) // 4
    prefix = np.concatenate([[0], np.cumsum(cells)])
    out = np.empty(len(pairs_cpu), dtype=np.float32)
    begin = 0
    while begin < len(pairs_cpu):
        end = int(np.searchsorted(prefix, prefix[begin] + capacity, side='right')) - 1
        end = min(max(end, begin + 1), len(pairs_cpu), begin + (1 << 30))
        out[begin:end] = mod.te_gmem_global_launch(
            bins, pairs[begin:end].contiguous(), n_bins_arr, T, K, tau, block_size).cpu().numpy()
        begin = end
    return out
