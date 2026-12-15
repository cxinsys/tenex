"""
Adaptive-SMEM kernel for Transfer Entropy — per-var asymmetric bin sizing.

Problem solved
--------------
After per-var remap_bins, each variable g has n_per_var[g] unique bin values
in [0, n_per_var[g]).  The global b_max = max(n_per_var) may be large
(e.g. b_max=55 for CeNGEN), making b_max³ too large for shared memory.

BUT: for a pair (target variable i, source variable j):
  - xt+1, xt  ∈ [0, n_i)   where n_i = n_per_var[i]
  - yt        ∈ [0, n_j)   where n_j = n_per_var[j]
  - cnt3 dims: (n_i, n_i, n_j)  → size n_i² × n_j  (NOT global b_max³)

Example (CeNGEN, mean n_i=n_j=24):
  b_max³        = 55³ = 166,375  → 650 KB SMEM  → exceeds the 99 KB opt-in limit
  n_i²×n_j = 24² × 24 = 13,824 → 54 KB SMEM → fits on default 48 KB!

Coverage on RTX A5000 (GA102 Ampere, 99 KB opt-in SMEM):
  84 % of CeNGEN pairs fit in SMEM using asymmetric n_i² × n_j sizing.
  Remaining 16 % fall back to the global-memory kernel (gmem.py) automatically.

Key differences from the Full-SMEM kernel (te_cuda.py)
-------------------------------------------------------
- Accepts n_bins_arr (n_vars,) int32 — per-var bin count from remap_bins
- Each block reads its own b_t = n_bins_arr[target], b_s = n_bins_arr[source]
- SMEM layout uses b_t² × b_s for cnt3 (not global b_max³)
- Phase 1 indexing: xt1v * b_t * b_s + xtv * b_s + ytv
- Phase 2 marginals: loop-based (no tid < B2 conditions) → works for any BLOCK size
- block_size: _next_pow2(N) capped at 1024 (L dominates for large T datasets)
- Separate launch per SMEM group: Python side sorts pairs by smem need,
  launches groups with matching SMEM allocation

Mathematical correctness
------------------------
The asymmetric indexing is equivalent to the Full-SMEM indexing when n_i = n_j = b_max.
TE values are bit-for-bit identical to Full-SMEM for the same data (modulo fast-math
floating-point order, which differs by < 3×10⁻⁷ in practice).
"""


import math
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tenex._memory_plan import release_cache
from tenex.kernels import device_shared_limit as _device_shared_limit

from tenex._log import vprint
from tenex._device_calls import carried

# ── CUDA source ────────────────────────────────────────────────────────────────

_CUDA_SRC_ADAPTIVE_SMEM = r"""#include "device_calls_api.h"

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <math.h>

// ── Warp-level reduction ───────────────────────────────────────────────────────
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

// ── Adaptive-SMEM kernel: per-var asymmetric B (xt1,xt ~ b_t; yt ~ b_s) ────────
//
// Grid : (n_pairs,) — one block per variable pair
// Block: (BLOCK,)   — power of 2, >= 128, <= 1024
//
// SMEM layout (dynamic, sizes in bytes):
//   [0             .. b_t2_s*4)                    : int32  cnt3[b_t*b_t*b_s]
//   [b_t2_s*4        .. b_t2_s*4 + b_t2*4)            : float  cnt2a[b_t*b_t]   (xt1,xt)
//   [b_t2_s*4+b_t2*4  .. b_t2_s*4 + b_t2*4 + b_tb_s*4)  : float  cnt2b[b_t*b_s]   (xt,yt)
//   [.. + b_tb_s*4   .. + b_t*4)                    : float  cnt1[b_t]        (xt)
//   [.. + b_t*4     .. + WARPS*4)                 : float  warp_buf[WARPS]
//
// The kernel is launched in SMEM-sorted batches (Python side).
// All pairs in one batch satisfy: (b_t*b_t*b_s + b_t*b_t + b_t*b_s + b_t)*4 <= smem_budget.
//
template<typename BinType>
__global__ void te_adaptive_smem_kernel(
    const BinType*  __restrict__ bin_arrs,    // (n_vars * T * K,) int8/int16/int32, row-major
    const int64_t* __restrict__ pairs,        // (n_pairs * 2,)     int64
    const int32_t* __restrict__ n_bins_arr,  // (n_vars,)          int32
    float*         __restrict__ te_ptr,       // (n_pairs,)          float32 output
    int T, int K, int tau, int L              // L = T - tau
) {
    extern __shared__ char smem_buf[];

    const int pair_id = blockIdx.x;
    const int tid     = threadIdx.x;
    const int BLOCK   = blockDim.x;
    const int WARPS   = BLOCK / 32;
    const int N       = L * K;
    const int TK      = T * K;

    // Per-pair bin counts (read from n_bins_arr)
    int target_var = (int)pairs[pair_id * 2    ];
    int source_var = (int)pairs[pair_id * 2 + 1];
    int b_t  = n_bins_arr[target_var];   // bins for xt1, xt
    int b_s  = n_bins_arr[source_var];   // bins for yt
    int b_t2 = b_t * b_t;
    int b_t2_s = b_t2 * b_s;

    // SMEM pointers — offsets depend on this pair's b_t, b_s
    int32_t* cnt3    = (int32_t*)smem_buf;
    float*   cnt2a   = (float*)(cnt3 + b_t2_s);
    float*   cnt2b   = cnt2a + b_t2;
    float*   cnt1_sm = cnt2b + b_t * b_s;
    float*   warp_buf = cnt1_sm + b_t;

    // Base pointers into bin_arrs (BinType: int8/int16/int32 — widening to int is free)
    const BinType* target_base = bin_arrs + (int64_t)target_var * TK;
    const BinType* source_base = bin_arrs + (int64_t)source_var * TK;

    // ── Phase 0: clear cnt3 ────────────────────────────────────────────────
    for (int b = tid; b < b_t2_s; b += BLOCK)
        cnt3[b] = 0;
    __syncthreads();

    // ── Phase 1: build histogram (K==1 fast path) ──────────────────────────
    if (K == 1) {
        for (int i = tid; i < L; i += BLOCK) {
            int xt1v = __ldg(&target_base[tau + i]);
            int xtv  = __ldg(&target_base[i]);
            int ytv  = __ldg(&source_base[i]);
            atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
        }
    } else {
        for (int i = tid; i < N; i += BLOCK) {
            int t = i / K, c = i % K;
            int xt1v = __ldg(&target_base[(tau + t) * K + c]);
            int xtv  = __ldg(&target_base[t        * K + c]);
            int ytv  = __ldg(&source_base[t        * K + c]);
            atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
        }
    }
    __syncthreads();

    // ── Phase 2: marginals — loop-based, works for any BLOCK vs b_t2 ───────

    // cnt1[j] = Σ_{i,k} cnt3[i, j, k]
    for (int j = tid; j < b_t; j += BLOCK) {
        int s = 0;
        for (int i = 0; i < b_t; i++)
            for (int k = 0; k < b_s; k++)
                s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt1_sm[j] = (float)s;
    }

    // cnt2a[i, j] = Σ_k cnt3[i, j, k]
    for (int t = tid; t < b_t2; t += BLOCK) {
        int i = t / b_t, j = t % b_t;
        int s = 0;
        for (int k = 0; k < b_s; k++)
            s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt2a[t] = (float)s;
    }

    // cnt2b[j, k] = Σ_i cnt3[i, j, k]
    for (int t = tid; t < b_t * b_s; t += BLOCK) {
        int j = t / b_s, k = t % b_s;
        int s = 0;
        for (int i = 0; i < b_t; i++)
            s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt2b[t] = (float)s;
    }
    __syncthreads();

    // ── Phase 3: TE formula ────────────────────────────────────────────────
    float te_local = 0.0f;
    for (int b = tid; b < b_t2_s; b += BLOCK) {
        int i  = b / (b_t * b_s);
        int jk = b % (b_t * b_s);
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

    // ── Phase 4: block reduction ────────────────────────────────────────────
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);

    if (tid == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = te_local / (float)N;
        te_ptr[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}


// ── Pair-free kernel: compute (tgt, src) from linear pair_id ─────────────────
//
// Eliminates the need for an explicit pairs tensor.
// pair_id = tgt * (n_vars - 1) + src_local
// src = src_local + (src_local >= tgt ? 1 : 0)
//
template<typename BinType>
__global__ void te_adaptive_smem_kernel_pairfree(
    const BinType*  __restrict__ bin_arrs,    // (n_vars * T * K,) row-major
    const int32_t* __restrict__ n_bins_arr,  // (n_vars,) int32
    float*         __restrict__ te_ptr,       // (n_pairs_local,) float32 output
    int T, int K, int tau, int L,
    int n_vars,
    int64_t pair_offset
) {
    extern __shared__ char smem_buf[];

    const int local_id = blockIdx.x;
    const int tid      = threadIdx.x;
    const int BLOCK    = blockDim.x;
    const int WARPS    = BLOCK / 32;
    const int N        = L * K;
    const int TK       = T * K;

    // Compute (target_var, source_var) from linear index
    const int64_t global_pair_id = (int64_t)local_id + pair_offset;
    const int nm1 = n_vars - 1;
    int target_var = (int)(global_pair_id / nm1);
    int source_var = (int)(global_pair_id % nm1);
    if (source_var >= target_var) source_var++;

    int b_t  = n_bins_arr[target_var];
    int b_s  = n_bins_arr[source_var];
    int b_t2 = b_t * b_t;
    int b_t2_s = b_t2 * b_s;

    int32_t* cnt3    = (int32_t*)smem_buf;
    float*   cnt2a   = (float*)(cnt3 + b_t2_s);
    float*   cnt2b   = cnt2a + b_t2;
    float*   cnt1_sm = cnt2b + b_t * b_s;
    float*   warp_buf = cnt1_sm + b_t;

    const BinType* target_base = bin_arrs + (int64_t)target_var * TK;
    const BinType* source_base = bin_arrs + (int64_t)source_var * TK;

    // ── Phase 0: clear cnt3
    for (int b = tid; b < b_t2_s; b += BLOCK) cnt3[b] = 0;
    __syncthreads();

    // ── Phase 1: build histogram
    if (K == 1) {
        for (int i = tid; i < L; i += BLOCK) {
            int xt1v = (int)__ldg(&target_base[tau + i]);
            int xtv  = (int)__ldg(&target_base[i]);
            int ytv  = (int)__ldg(&source_base[i]);
            atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
        }
    } else {
        for (int i = tid; i < N; i += BLOCK) {
            int t = i / K, c = i % K;
            int xt1v = (int)__ldg(&target_base[(tau + t) * K + c]);
            int xtv  = (int)__ldg(&target_base[t        * K + c]);
            int ytv  = (int)__ldg(&source_base[t        * K + c]);
            atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
        }
    }
    __syncthreads();

    // ── Phase 2: marginals
    for (int j = tid; j < b_t; j += BLOCK) {
        int s = 0;
        for (int i = 0; i < b_t; i++)
            for (int k = 0; k < b_s; k++)
                s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt1_sm[j] = (float)s;
    }
    for (int t = tid; t < b_t2; t += BLOCK) {
        int i = t / b_t, j = t % b_t;
        int s = 0;
        for (int k = 0; k < b_s; k++)
            s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt2a[t] = (float)s;
    }
    for (int t = tid; t < b_t * b_s; t += BLOCK) {
        int j = t / b_s, k = t % b_s;
        int s = 0;
        for (int i = 0; i < b_t; i++)
            s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt2b[t] = (float)s;
    }
    __syncthreads();

    // ── Phase 3: TE formula
    float te_local = 0.0f;
    for (int b = tid; b < b_t2_s; b += BLOCK) {
        int i  = b / (b_t * b_s);
        int jk = b % (b_t * b_s);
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

    // ── Phase 4: block reduction
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);

    if (tid == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = te_local / (float)N;
        te_ptr[local_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}


// ── Opt-in shared memory query ─────────────────────────────────────────────────
int64_t get_smem_optin() {
    int dev = 0, val = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return (int64_t)val;
}


// ── Python-facing launcher ─────────────────────────────────────────────────────
// Dispatch by bin_arrs dtype: int8 (4× memory savings), int16 (2×), or int32.
template<typename BinType>
void _launch_kernel(
    torch::Tensor& bin_arrs, torch::Tensor& pairs, torch::Tensor& n_bins_arr,
    torch::Tensor& te, int T, int K, int tau, int L, int block_size, int smem_bytes
) {
    cudaFuncSetAttribute(
        te_adaptive_smem_kernel<BinType>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );
    int n_pairs = pairs.size(0);
    te_adaptive_smem_kernel<BinType><<<n_pairs, block_size, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        bin_arrs.data_ptr<BinType>(),
        pairs.data_ptr<int64_t>(),
        n_bins_arr.data_ptr<int32_t>(),
        te.data_ptr<float>(),
        T, K, tau, L
    );
}

torch::Tensor te_adaptive_smem_launch(
    torch::Tensor bin_arrs,    // (n_vars, T, K) int8/int16/int32 CUDA
    torch::Tensor pairs,       // (n_pairs, 2)    int64 CUDA
    torch::Tensor n_bins_arr,  // (n_vars,)      int32 CUDA
    int T, int K, int tau,
    int block_size,
    int smem_bytes             // max SMEM for this batch (pre-computed Python side)
) {
    const c10::cuda::CUDAGuard device_guard(bin_arrs.device());   // the device of the data
    // The kernel addresses the pair list as pairs[pair_id * 2 + 1] with a 32-bit pair_id, so one launch holds
    // at most 2^30 pairs. A longer list is split by the caller.
    const int64_t n_pairs_listed = pairs.size(0);
    TORCH_CHECK(n_pairs_listed <= ((int64_t)1 << 30),
        "te_adaptive_smem_launch: ", n_pairs_listed, " pairs in one launch, at most 1073741824 (2^30) pairs "
        "can be addressed. Split the pair list.");
    int n_pairs = (int)n_pairs_listed;
    auto te = torch::empty({n_pairs}, pairs.options().dtype(torch::kFloat32));
    if (n_pairs == 0) return te;   // no pair: a grid of zero blocks is an invalid launch
    int L = T - tau;

    auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        if (!te_classes::run_classes<int8_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                             (size_t)smem_bytes, te, 0, 0, pairs))
            _launch_kernel<int8_t>(bin_arrs, pairs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes);
    } else if (dtype == torch::kInt16) {
        if (!te_classes::run_classes<int16_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                              (size_t)smem_bytes, te, 0, 0, pairs))
            _launch_kernel<int16_t>(bin_arrs, pairs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes);
    } else {
        if (!te_classes::run_classes<int32_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                              (size_t)smem_bytes, te, 0, 0, pairs))
            _launch_kernel<int32_t>(bin_arrs, pairs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes);
    }
    return te;
}

// ── Pair-free launcher ──────────────────────────────────────────────────────
template<typename BinType>
void _launch_kernel_pairfree(
    torch::Tensor& bin_arrs, torch::Tensor& n_bins_arr, torch::Tensor& te,
    int T, int K, int tau, int L, int block_size, int smem_bytes,
    int n_vars, int64_t pair_offset, int64_t n_pairs_local
) {
    cudaFuncSetAttribute(
        te_adaptive_smem_kernel_pairfree<BinType>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );
    te_adaptive_smem_kernel_pairfree<BinType><<<(int)n_pairs_local, block_size, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        bin_arrs.data_ptr<BinType>(),
        n_bins_arr.data_ptr<int32_t>(),
        te.data_ptr<float>(),
        T, K, tau, L,
        n_vars, pair_offset
    );
}

torch::Tensor te_adaptive_smem_launch_pairfree(
    torch::Tensor bin_arrs,    // (n_vars, T, K) int8/int16/int32 CUDA
    torch::Tensor n_bins_arr,  // (n_vars,) int32 CUDA
    int T, int K, int tau,
    int block_size,
    int smem_bytes,
    int n_vars,
    int64_t pair_offset,
    int64_t n_pairs_local
) {
    const c10::cuda::CUDAGuard device_guard(bin_arrs.device());   // the device of the data
    TORCH_CHECK(n_pairs_local <= (int64_t)INT_MAX,
        "n_pairs_local (", n_pairs_local, ") exceeds INT_MAX grid limit");
    auto te = torch::empty({n_pairs_local},
                           bin_arrs.options().dtype(torch::kFloat32));
    if (n_pairs_local == 0) return te;   // no pair: a grid of zero blocks is an invalid launch
    int L = T - tau;

    auto dtype = bin_arrs.scalar_type();
    const torch::Tensor no_pairs;
    const int64_t pair_end = pair_offset + n_pairs_local;
    if (dtype == torch::kInt8) {
        if (!te_classes::run_classes<int8_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                             (size_t)smem_bytes, te, pair_offset, pair_end, no_pairs))
            _launch_kernel_pairfree<int8_t>(bin_arrs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes, n_vars, pair_offset, n_pairs_local);
    } else if (dtype == torch::kInt16) {
        if (!te_classes::run_classes<int16_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                              (size_t)smem_bytes, te, pair_offset, pair_end, no_pairs))
            _launch_kernel_pairfree<int16_t>(bin_arrs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes, n_vars, pair_offset, n_pairs_local);
    } else {
        if (!te_classes::run_classes<int32_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                              (size_t)smem_bytes, te, pair_offset, pair_end, no_pairs))
            _launch_kernel_pairfree<int32_t>(bin_arrs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes, n_vars, pair_offset, n_pairs_local);
    }
    return te;
}

// ── Cross pair-free kernel: TE between two disjoint variable blocks ───────────────
//
// Grid : (n_pairs_local,) — one block per (target, source) pair
// bin_arrs layout: [tgt_genes (n_tgt rows) | src_genes (n_src rows)]
// pair_id = tgt_local * n_src + src_local
// target reads from row tgt_local, source reads from row (n_tgt + src_local)
//
template<typename BinType>
__global__ void te_adaptive_smem_kernel_cross(
    const BinType*  __restrict__ bin_arrs,    // ((n_tgt + n_src) * T * K,) row-major
    const int32_t* __restrict__ n_bins_arr,  // (n_tgt + n_src,) int32
    float*         __restrict__ te_ptr,       // (n_pairs_local,) float32 output
    int T, int K, int tau, int L,
    int n_tgt, int n_src,
    int64_t pair_offset
) {
    extern __shared__ char smem_buf[];

    const int local_id = blockIdx.x;
    const int tid      = threadIdx.x;
    const int BLOCK    = blockDim.x;
    const int WARPS    = BLOCK / 32;
    const int N        = L * K;
    const int TK       = T * K;

    // Compute (target, source) from linear index within this block combination
    const int64_t global_pair_id = (int64_t)local_id + pair_offset;
    int target_local = (int)(global_pair_id / n_src);
    int source_local = (int)(global_pair_id % n_src);
    // target is in [0, n_tgt), source is in [n_tgt, n_tgt + n_src)
    int target_var = target_local;
    int source_var = n_tgt + source_local;

    int b_t  = n_bins_arr[target_var];
    int b_s  = n_bins_arr[source_var];
    int b_t2 = b_t * b_t;
    int b_t2_s = b_t2 * b_s;

    int32_t* cnt3    = (int32_t*)smem_buf;
    float*   cnt2a   = (float*)(cnt3 + b_t2_s);
    float*   cnt2b   = cnt2a + b_t2;
    float*   cnt1_sm = cnt2b + b_t * b_s;
    float*   warp_buf = cnt1_sm + b_t;

    const BinType* target_base = bin_arrs + (int64_t)target_var * TK;
    const BinType* source_base = bin_arrs + (int64_t)source_var * TK;

    // ── Phase 0: clear cnt3
    for (int b = tid; b < b_t2_s; b += BLOCK) cnt3[b] = 0;
    __syncthreads();

    // ── Phase 1: build histogram
    if (K == 1) {
        for (int i = tid; i < L; i += BLOCK) {
            int xt1v = (int)__ldg(&target_base[tau + i]);
            int xtv  = (int)__ldg(&target_base[i]);
            int ytv  = (int)__ldg(&source_base[i]);
            atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
        }
    } else {
        for (int i = tid; i < N; i += BLOCK) {
            int t = i / K, c = i % K;
            int xt1v = (int)__ldg(&target_base[(tau + t) * K + c]);
            int xtv  = (int)__ldg(&target_base[t        * K + c]);
            int ytv  = (int)__ldg(&source_base[t        * K + c]);
            atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
        }
    }
    __syncthreads();

    // ── Phase 2: marginals
    for (int j = tid; j < b_t; j += BLOCK) {
        int s = 0;
        for (int i = 0; i < b_t; i++)
            for (int k = 0; k < b_s; k++)
                s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt1_sm[j] = (float)s;
    }
    for (int t = tid; t < b_t2; t += BLOCK) {
        int i = t / b_t, j = t % b_t;
        int s = 0;
        for (int k = 0; k < b_s; k++)
            s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt2a[t] = (float)s;
    }
    for (int t = tid; t < b_t * b_s; t += BLOCK) {
        int j = t / b_s, k = t % b_s;
        int s = 0;
        for (int i = 0; i < b_t; i++)
            s += cnt3[i * b_t * b_s + j * b_s + k];
        cnt2b[t] = (float)s;
    }
    __syncthreads();

    // ── Phase 3: TE formula
    float te_local = 0.0f;
    for (int b = tid; b < b_t2_s; b += BLOCK) {
        int i  = b / (b_t * b_s);
        int jk = b % (b_t * b_s);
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

    // ── Phase 4: block reduction
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);

    if (tid == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = te_local / (float)N;
        te_ptr[local_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}


// ── Cross pair-free launcher ──────────────────────────────────────────────
template<typename BinType>
void _launch_kernel_cross(
    torch::Tensor& bin_arrs, torch::Tensor& n_bins_arr, torch::Tensor& te,
    int T, int K, int tau, int L, int block_size, int smem_bytes,
    int n_tgt, int n_src, int64_t pair_offset, int64_t n_pairs_local
) {
    cudaFuncSetAttribute(
        te_adaptive_smem_kernel_cross<BinType>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );
    te_adaptive_smem_kernel_cross<BinType><<<(int)n_pairs_local, block_size, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        bin_arrs.data_ptr<BinType>(),
        n_bins_arr.data_ptr<int32_t>(),
        te.data_ptr<float>(),
        T, K, tau, L,
        n_tgt, n_src, pair_offset
    );
}

torch::Tensor te_adaptive_smem_launch_cross(
    torch::Tensor bin_arrs,    // ((n_tgt + n_src) * T * K,) int8/int16/int32 CUDA
    torch::Tensor n_bins_arr,  // (n_tgt + n_src,) int32 CUDA
    int T, int K, int tau,
    int block_size,
    int smem_bytes,
    int n_tgt, int n_src,
    int64_t pair_offset,
    int64_t n_pairs_local
) {
    const c10::cuda::CUDAGuard device_guard(bin_arrs.device());   // the device of the data
    TORCH_CHECK(n_pairs_local <= (int64_t)INT_MAX,
        "n_pairs_local (", n_pairs_local, ") exceeds INT_MAX grid limit");
    auto te = torch::empty({n_pairs_local},
                           bin_arrs.options().dtype(torch::kFloat32));
    if (n_pairs_local == 0) return te;   // no pair: a grid of zero blocks is an invalid launch
    int L = T - tau;

    auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        if (!te_classes::run_classes<int8_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                             (size_t)smem_bytes, te, pair_offset, pair_offset + n_pairs_local,
                                             torch::Tensor(), n_tgt))
            _launch_kernel_cross<int8_t>(bin_arrs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes, n_tgt, n_src, pair_offset, n_pairs_local);
    } else if (dtype == torch::kInt16) {
        if (!te_classes::run_classes<int16_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                             (size_t)smem_bytes, te, pair_offset, pair_offset + n_pairs_local,
                                             torch::Tensor(), n_tgt))
            _launch_kernel_cross<int16_t>(bin_arrs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes, n_tgt, n_src, pair_offset, n_pairs_local);
    } else {
        if (!te_classes::run_classes<int32_t>(bin_arrs, n_bins_arr, T, K, tau, block_size, false, 0,
                                             (size_t)smem_bytes, te, pair_offset, pair_offset + n_pairs_local,
                                             torch::Tensor(), n_tgt))
            _launch_kernel_cross<int32_t>(bin_arrs, n_bins_arr, te, T, K, tau, L, block_size, smem_bytes, n_tgt, n_src, pair_offset, n_pairs_local);
    }
    return te;
}

// ── In-place bin coarsening kernel ───────────────────────────────────────────
// Zero extra memory: reads and writes bin_arr in-place.
// new_bin = old_bin * limit / n_per_var[var]
// Skips variables where n_per_var[var] <= limit (no coarsening needed).
// Grid: (n_vars,), Block: (256,)
__global__ void coarsen_bins_kernel(
    int8_t* __restrict__ bin_arr,        // (n_vars, TK) flattened
    const int32_t* __restrict__ n_per_var, // (n_vars,)
    int TK,                               // T * K
    int limit                             // smem_bin_limit
) {
    const int var = blockIdx.x;
    const int ng = n_per_var[var];
    if (ng <= limit) return;

    int8_t* row = bin_arr + (int64_t)var * (int64_t)TK;
    for (int i = threadIdx.x; i < TK; i += blockDim.x) {
        int old_bin = (int)row[i];
        row[i] = (int8_t)((old_bin * limit) / ng);
    }
}

void coarsen_bins_cuda(
    torch::Tensor bin_arr,       // (n_vars, T, K) int8 CUDA, modified in-place
    torch::Tensor n_per_var,    // (n_vars,) int32 CUDA
    int smem_bin_limit
) {
    TORCH_CHECK(bin_arr.scalar_type() == torch::kInt8,
        "coarsen_bins_cuda requires int8 bin_arr");
    TORCH_CHECK(bin_arr.is_cuda(), "bin_arr must be on CUDA");
    const c10::cuda::CUDAGuard device_guard(bin_arr.device());   // the device of the data

    int n_vars = bin_arr.size(0);
    int TK = 1;
    for (int d = 1; d < bin_arr.dim(); d++) TK *= bin_arr.size(d);

    coarsen_bins_kernel<<<n_vars, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        bin_arr.data_ptr<int8_t>(),
        n_per_var.data_ptr<int32_t>(),
        TK, smem_bin_limit
    );
}

// Python entry: the pair-free TE of all ordered pairs (n_vars (n_vars - 1) floats, the order of
// te_smem_launch_pairfree / te_adaptive_smem_launch_pairfree), or an empty tensor when the class execution does
// not apply (the caller then runs the single-launch kernel). full_order selects the Full-SMEM cell order with
// global_bins bins on every axis; otherwise the per-pair Adaptive-SMEM order. block_size is the block of that
// single-launch kernel and shared_limit its shared-memory size; no class uses more than that or the device
// opt-in. The class execution is that of te_classes.cuh, shared with the launchers above.
torch::Tensor te_pairfree_classes_launch(
    torch::Tensor bin_arrs, torch::Tensor n_per_var, torch::Tensor n_per_var_host, int T, int K, int tau,
    int block_size, bool full_order, int global_bins, int64_t shared_limit) {
    TORCH_CHECK(bin_arrs.is_cuda() && n_per_var.is_cuda(), "bin_arrs and n_per_var must be on CUDA");
    TORCH_CHECK(bin_arrs.is_contiguous() && n_per_var.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(n_per_var.scalar_type() == torch::kInt32 && n_per_var_host.scalar_type() == torch::kInt32 &&
                !n_per_var_host.is_cuda(), "n_per_var must be int32 (device) and n_per_var_host int32 (host)");
    const c10::cuda::CUDAGuard device_guard(bin_arrs.device());   // the device of the data
    const int n_vars = static_cast<int>(bin_arrs.size(0));
    const torch::Tensor empty = torch::empty({0}, bin_arrs.options().dtype(torch::kFloat32));
    if (te_classes::established_requested() || n_vars < 2) return empty;
    auto host = n_per_var_host.contiguous();
    const int32_t* b = host.data_ptr<int32_t>();
    for (int gene = 0; gene < n_vars; ++gene) {
        if (b[gene] < 1 || b[gene] > global_bins) return empty;
    }
    torch::Tensor te = torch::empty({int64_t(n_vars) * (n_vars - 1)}, bin_arrs.options().dtype(torch::kFloat32));
    const torch::Tensor no_pairs;
    const int64_t n_pairs = int64_t(n_vars) * (n_vars - 1);
    bool ran = false;
    const auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        ran = te_classes::run_classes<int8_t>(bin_arrs, n_per_var, T, K, tau, block_size, full_order, global_bins,
                                              static_cast<size_t>(shared_limit), te, 0, n_pairs, no_pairs);
    } else if (dtype == torch::kInt16) {
        ran = te_classes::run_classes<int16_t>(bin_arrs, n_per_var, T, K, tau, block_size, full_order, global_bins,
                                               static_cast<size_t>(shared_limit), te, 0, n_pairs, no_pairs);
    } else if (dtype == torch::kInt32) {
        ran = te_classes::run_classes<int32_t>(bin_arrs, n_per_var, T, K, tau, block_size, full_order, global_bins,
                                               static_cast<size_t>(shared_limit), te, 0, n_pairs, no_pairs);
    }
    return ran ? te : empty;
}


// All ordered pairs of a mixed Adaptive-SMEM plan (some pairs above the shared memory) by classes in one pair-free
// call: the pairs whose Adaptive-SMEM layout fits shared_limit replay the Adaptive-SMEM block of block_size threads,
// the others the GMEM block of gmem_block_size threads (the partition and the values of compute_te_adaptive_smem
// with its GMEM fallback). Empty when the class execution does not apply. The range variant takes the pairs
// pair_offset .. pair_offset + n_pairs_local - 1 of the pair-free order (each pair has the value of the whole call),
// so that the TE values of all ordered pairs need not be on the device at once.
static torch::Tensor mixed_classes_range(
    torch::Tensor bin_arrs, torch::Tensor n_per_var, torch::Tensor n_per_var_host, int T, int K, int tau,
    int block_size, int gmem_block_size, int64_t shared_limit, int64_t pair_offset, int64_t n_pairs_local) {
    TORCH_CHECK(bin_arrs.is_cuda() && n_per_var.is_cuda(), "bin_arrs and n_per_var must be on CUDA");
    TORCH_CHECK(bin_arrs.is_contiguous() && n_per_var.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(n_per_var.scalar_type() == torch::kInt32 && n_per_var_host.scalar_type() == torch::kInt32 &&
                !n_per_var_host.is_cuda(), "n_per_var must be int32 (device) and n_per_var_host int32 (host)");
    const c10::cuda::CUDAGuard device_guard(bin_arrs.device());   // the device of the data
    const int n_vars = static_cast<int>(bin_arrs.size(0));
    const torch::Tensor empty = torch::empty({0}, bin_arrs.options().dtype(torch::kFloat32));
    if (te_classes::established_requested() || n_vars < 2) return empty;
    const int64_t n_pairs = int64_t(n_vars) * (n_vars - 1);
    if (pair_offset < 0 || n_pairs_local < 1 || n_pairs_local > n_pairs - pair_offset) return empty;
    torch::Tensor te = torch::empty({n_pairs_local}, bin_arrs.options().dtype(torch::kFloat32));
    const torch::Tensor no_pairs;
    const int64_t pair_end = pair_offset + n_pairs_local;
    bool ran = false;
    const auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        ran = te_classes::run_classes<int8_t>(bin_arrs, n_per_var, T, K, tau, block_size, false, 0,
                                              static_cast<size_t>(shared_limit), te, pair_offset, pair_end,
                                              no_pairs, 0, true, gmem_block_size);
    } else if (dtype == torch::kInt16) {
        ran = te_classes::run_classes<int16_t>(bin_arrs, n_per_var, T, K, tau, block_size, false, 0,
                                               static_cast<size_t>(shared_limit), te, pair_offset, pair_end,
                                               no_pairs, 0, true, gmem_block_size);
    } else if (dtype == torch::kInt32) {
        ran = te_classes::run_classes<int32_t>(bin_arrs, n_per_var, T, K, tau, block_size, false, 0,
                                               static_cast<size_t>(shared_limit), te, pair_offset, pair_end,
                                               no_pairs, 0, true, gmem_block_size);
    }
    return ran ? te : empty;
}

torch::Tensor te_pairfree_mixed_classes_launch(
    torch::Tensor bin_arrs, torch::Tensor n_per_var, torch::Tensor n_per_var_host, int T, int K, int tau,
    int block_size, int gmem_block_size, int64_t shared_limit) {
    const int64_t n_vars = bin_arrs.dim() > 0 ? bin_arrs.size(0) : 0;
    return mixed_classes_range(bin_arrs, n_per_var, n_per_var_host, T, K, tau, block_size, gmem_block_size,
                               shared_limit, 0, n_vars * (n_vars - 1));
}

torch::Tensor te_pairfree_mixed_classes_launch_range(
    torch::Tensor bin_arrs, torch::Tensor n_per_var, torch::Tensor n_per_var_host, int T, int K, int tau,
    int block_size, int gmem_block_size, int64_t shared_limit, int64_t pair_offset, int64_t n_pairs_local) {
    return mixed_classes_range(bin_arrs, n_per_var, n_per_var_host, T, K, tau, block_size, gmem_block_size,
                               shared_limit, pair_offset, n_pairs_local);
}


// The pairs (target t, source n_targets + s) of a bins array whose first n_targets rows are the targets and whose
// other rows are the sources (the cross index: pair = t * n_sources + s), by classes as te_pairfree_classes_launch
// (full_order: the Full-SMEM cell order with global_bins bins on every axis). The surrogate test passes the observed
// genes and then their shifted copies, so that each source is shifted and its target is not. Empty when the class
// execution does not apply.
torch::Tensor te_pairfree_classes_launch_cross(
    torch::Tensor bin_arrs, torch::Tensor n_per_var, torch::Tensor n_per_var_host, int T, int K, int tau,
    int block_size, bool full_order, int global_bins, int64_t shared_limit, int n_targets) {
    TORCH_CHECK(bin_arrs.is_cuda() && n_per_var.is_cuda(), "bin_arrs and n_per_var must be on CUDA");
    TORCH_CHECK(bin_arrs.is_contiguous() && n_per_var.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(n_per_var.scalar_type() == torch::kInt32 && n_per_var_host.scalar_type() == torch::kInt32 &&
                !n_per_var_host.is_cuda(), "n_per_var must be int32 (device) and n_per_var_host int32 (host)");
    const c10::cuda::CUDAGuard device_guard(bin_arrs.device());   // the device of the data
    const int n_vars = static_cast<int>(bin_arrs.size(0));
    const torch::Tensor empty = torch::empty({0}, bin_arrs.options().dtype(torch::kFloat32));
    if (te_classes::established_requested() || n_targets < 1 || n_targets >= n_vars) return empty;
    auto host = n_per_var_host.contiguous();
    const int32_t* b = host.data_ptr<int32_t>();
    for (int gene = 0; gene < n_vars; ++gene) {
        if (b[gene] < 1 || b[gene] > global_bins) return empty;
    }
    const int64_t n_pairs = int64_t(n_targets) * (n_vars - n_targets);
    torch::Tensor te = torch::empty({n_pairs}, bin_arrs.options().dtype(torch::kFloat32));
    const torch::Tensor no_pairs;
    bool ran = false;
    const auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        ran = te_classes::run_classes<int8_t>(bin_arrs, n_per_var, T, K, tau, block_size, full_order, global_bins,
                                              static_cast<size_t>(shared_limit), te, 0, n_pairs, no_pairs,
                                              n_targets);
    } else if (dtype == torch::kInt16) {
        ran = te_classes::run_classes<int16_t>(bin_arrs, n_per_var, T, K, tau, block_size, full_order, global_bins,
                                               static_cast<size_t>(shared_limit), te, 0, n_pairs, no_pairs,
                                               n_targets);
    } else if (dtype == torch::kInt32) {
        ran = te_classes::run_classes<int32_t>(bin_arrs, n_per_var, T, K, tau, block_size, full_order, global_bins,
                                               static_cast<size_t>(shared_limit), te, 0, n_pairs, no_pairs,
                                               n_targets);
    }
    return ran ? te : empty;
}


#include "kernel_code.h"
#include "kernel_code_bindings.h"

TENEX_KERNEL_CODE_MODULE(te_adaptive_smem_kernel<uint8_t>);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(m);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("te_adaptive_smem_launch", &te_adaptive_smem_launch,
          "Adaptive-SMEM TE kernel: per-var asymmetric B (n_i^2 * n_j SMEM)");
    m.def("te_adaptive_smem_launch_pairfree", &te_adaptive_smem_launch_pairfree,
          "Adaptive-SMEM TE kernel — pair-free mode (no explicit pairs tensor)");
    m.def("te_adaptive_smem_launch_cross", &te_adaptive_smem_launch_cross,
          "Adaptive-SMEM TE kernel — cross pair-free mode (two disjoint variable blocks)");
    m.def("get_smem_optin", &get_smem_optin,
          "Max configurable dynamic shared memory per block for current device");
    m.def("coarsen_bins_cuda", &coarsen_bins_cuda,
          "In-place bin coarsening (zero extra memory)");
    m.def("te_pairfree_mixed_classes_launch", &te_pairfree_mixed_classes_launch,
          "Pair-free TE of all ordered pairs of a mixed Adaptive-SMEM plan by classes (same values as the "
          "Adaptive-SMEM kernel with its GMEM fallback); empty when it does not apply");
    m.def("te_pairfree_mixed_classes_launch_range", &te_pairfree_mixed_classes_launch_range,
          "Pair-free TE of a range of the ordered pairs of a mixed Adaptive-SMEM plan by classes (the values of "
          "te_pairfree_mixed_classes_launch); empty when it does not apply");
    m.def("te_pairfree_classes_launch", &te_pairfree_classes_launch,
          "Pair-free TE of all ordered pairs by classes with the dominant source bin skipped (same values as the "
          "pair-free Full-SMEM / Adaptive-SMEM kernels); empty when it does not apply");
    m.def("te_pairfree_classes_launch_cross", &te_pairfree_classes_launch_cross,
          "TE of the pairs (target, n_targets + source) of a bins array of targets and then sources by classes (the "
          "values of te_pairfree_classes_launch); empty when it does not apply");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
"""

# ── Module loading ─────────────────────────────────────────────────────────────

_te_adaptive_smem_module: object = None
_te_adaptive_smem_lock = threading.Lock()


def _load_module():
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _te_adaptive_smem_module
    if _te_adaptive_smem_module is not None:
        return _te_adaptive_smem_module

    with _te_adaptive_smem_lock:
        if _te_adaptive_smem_module is not None:
            return _te_adaptive_smem_module

        from ._loader import selected_aot
        _required = ['te_adaptive_smem_launch', 'te_adaptive_smem_launch_pairfree',
                     'te_adaptive_smem_launch_cross', 'coarsen_bins_cuda', 'get_smem_optin']
        _mod = selected_aot("te_adaptive_smem", _required)
        if _mod is not None:
            _te_adaptive_smem_module = _mod
            return _te_adaptive_smem_module

        from torch.utils.cpp_extension import load_inline
        # (the developer and test switches of tenex._hooks are pushed into it, as into the compiled module)
        from ._loader import prepare_code
        _te_adaptive_smem_module = prepare_code(load_inline(
            name='te_adaptive_smem',
            cpp_sources='',
            cuda_sources=_CUDA_SRC_ADAPTIVE_SMEM,
            extra_include_paths=[str(Path(__file__).resolve().parents[1] / 'csrc')],
            extra_cuda_cflags=['-O3', '--use_fast_math'],
            verbose=False,
        ))
        return _te_adaptive_smem_module


# ── Public API ─────────────────────────────────────────────────────────────────

def compute_smem_bin_limit(smem_optin: int, warps: int = 32) -> int:
    """
    Find the maximum smem_bin_limit such that a symmetric pair (b_t = b_s = smem_bin_limit)
    fits within the given SMEM budget.

    SMEM formula for the Adaptive-SMEM kernel (symmetric case):
        smem = (B³ + 2B² + B + warps) × 4  bytes

    smem_bin_limit = max B  s.t.  smem(B) ≤ smem_optin

    After applying coarsen_bins() with smem_bin_limit, all pairs are
    guaranteed to fit in SMEM → 0% overflow to global-memory kernel.

    Parameters
    ----------
    smem_optin : int — device SMEM opt-in limit in bytes (from get_smem_optin())
    warps      : int — warps per block (= block_size // 32)

    Returns
    -------
    smem_bin_limit : int ≥ 2
    """
    B = max(2, int((smem_optin / 4) ** (1.0 / 3.0)))   # rough upper bound
    while B > 2 and (B**3 + 2 * B**2 + B + warps) * 4 > smem_optin:
        B -= 1
    return B


# One launch of the pair-list kernel addresses at most 2^30 pairs (32-bit index into the pair list).
_MAX_PAIRS_PER_LAUNCH = 1 << 30


def compute_te_adaptive_smem(
    bin_arrs:    torch.Tensor,   # (n_vars, T, K) int32, on GPU
    n_bins_arr:  torch.Tensor,   # (n_vars,) int32, on GPU
    pairs:       torch.Tensor,   # (n_pairs, 2) int64, on GPU
    tau:          int = 1,
    batch_size:  Optional[int] = None,   # pairs of one launch planned by the caller (None: planned here)
) -> np.ndarray:
    """
    Adaptive-SMEM Transfer Entropy kernel with per-var asymmetric bin sizing.

    For each pair (i, j), uses cnt3 of size n_i² × n_j instead of global b_max³.
    This makes ~84% of CeNGEN pairs feasible on RTX A5000 (99 KB SMEM budget).

    Pairs that exceed the SMEM budget fall back to the global-memory kernel automatically.

    Parameters
    ----------
    bin_arrs   : (n_vars, T, K) int32 on CUDA — already remapped per-var
    n_bins_arr : (n_vars,) int32 on CUDA — unique bin count per variable
    pairs      : (n_pairs, 2) int64 on CUDA
    tau         : time delay
    batch_size  : the pairs of one launch when the caller has planned them (the blocks of tenex.kernels.pair_chunk
                  counted in its plan), else None: the launches are planned here from the device memory

    Returns
    -------
    entropies  : (n_pairs,) float32 numpy array
    """
    device = bin_arrs.device
    T, K   = bin_arrs.shape[1], bin_arrs.shape[2]
    L      = T - tau
    N      = L * K
    n_pairs = pairs.shape[0]
    if n_pairs == 0:
        # No pair: no kernel launch (a grid of zero blocks is an invalid launch).
        return np.empty(0, dtype=np.float32)

    # block_size: dominated by L for large T, capped at 1024
    block_size = max(128, min(1024, _next_pow2(N)))
    warps      = block_size // 32

    mod = _load_module()

    # Query device SMEM opt-in limit
    with torch.cuda.device(device):             # the device of the data, whatever the current device
        max_smem = _device_shared_limit(int(mod.get_smem_optin()))
    if max_smem <= 0:
        max_smem = torch.cuda.get_device_properties(device).shared_memory_per_block

    # Compute per-pair SMEM requirement from n_bins_arr (CPU-side).
    # smem_pair[p] = (b_t²×b_s + b_t² + b_t×b_s + b_t) × 4 + warps×4
    n_arr = n_bins_arr.cpu().numpy()          # (n_vars,) int32

    # Fast path: if global worst-case fits, skip per-pair computation
    b_max = int(n_arr.max())
    smem_worst = int((b_max**2 * b_max + b_max**2
                      + b_max * b_max + b_max) * 4 + warps * 4)

    entropies_out = np.empty(n_pairs, dtype=np.float32)

    # VRAM-aware: compute max pairs per kernel launch from available VRAM.
    # Each pair needs its row of the pair list, its TE value and the temporaries of the launch.
    from tenex.kernels import pair_chunk
    if device.type == 'cuda' and batch_size is not None:
        _max_pairs_per_launch = max(1, min(_MAX_PAIRS_PER_LAUNCH, int(batch_size)))
    elif device.type == 'cuda':
        release_cache(device)
        from tenex.kernels import available_device_bytes
        _available = available_device_bytes(device)   # free memory and the unused allocator cache
        _max_pairs_per_launch = min(_MAX_PAIRS_PER_LAUNCH, pair_chunk(n_pairs, _available, device=device))
    else:
        _max_pairs_per_launch = n_pairs
    from tenex._memory_plan import record_pieces
    record_pieces("hte_torch.launch_chunks", n_pairs, _max_pairs_per_launch)

    def _batched_launch(pairs_to_launch, smem, bin_c, n_bins_c):
        """Launch kernel in VRAM-sized batches, return CPU numpy."""
        n = len(pairs_to_launch)
        if n <= _max_pairs_per_launch:
            p_gpu = (pairs_to_launch if isinstance(pairs_to_launch, torch.Tensor)
                     else torch.from_numpy(pairs_to_launch).to(device))
            te = mod.te_adaptive_smem_launch(
                bin_c, p_gpu.contiguous(), n_bins_c,
                T, K, tau, block_size, smem,
            )
            return te.cpu().numpy()
        # Batched
        results = []
        pairs_np = (pairs_to_launch.cpu().numpy()
                    if isinstance(pairs_to_launch, torch.Tensor)
                    else pairs_to_launch)
        for beg in range(0, n, _max_pairs_per_launch):
            end = min(beg + _max_pairs_per_launch, n)
            p_gpu = torch.from_numpy(pairs_np[beg:end]).to(device)
            te_b = mod.te_adaptive_smem_launch(
                bin_c, p_gpu.contiguous(), n_bins_c,
                T, K, tau, block_size, smem,
            )
            results.append(te_b.cpu().numpy())
            del p_gpu
        return np.concatenate(results)

    bin_c = bin_arrs.contiguous()
    n_bins_c = n_bins_arr.contiguous()

    # Which pairs replay the Adaptive-SMEM block follows ORDER_SHARED_BYTES on every GPU; the pairs within it that
    # do not fit the shared memory of this GPU run the GMEM kernel with the same block.
    from tenex.kernels import ORDER_SHARED_BYTES
    if smem_worst <= min(max_smem, ORDER_SHARED_BYTES):
        # All pairs fit in SMEM — launch (with VRAM batching if needed)
        return _batched_launch(pairs, smem_worst, bin_c, n_bins_c)

    # General path: partition pairs by per-pair SMEM requirement
    pairs_cpu = pairs.cpu().numpy()           # (n_pairs, 2) int64
    Bt_arr = n_arr[pairs_cpu[:, 0]]           # target variable bins
    Bs_arr = n_arr[pairs_cpu[:, 1]]           # source variable bins
    smem_pair = ((Bt_arr.astype(np.int64) ** 2 * Bs_arr
                  + Bt_arr ** 2
                  + Bt_arr * Bs_arr
                  + Bt_arr) * 4
                 + warps * 4)

    order_mask = smem_pair <= ORDER_SHARED_BYTES
    fits_mask = order_mask & (smem_pair <= max_smem)
    n_fits    = int(fits_mask.sum())
    n_over    = n_pairs - n_fits

    if n_fits > 0:
        fits_idx  = np.where(fits_mask)[0]
        fits_smem = smem_pair[fits_mask]

        # Tiered launch: split fits into ≤48 KB (higher occupancy) and >48 KB
        t1_mask_f = fits_smem <= _SMEM_TIER1_BYTES   # within fits group
        t2_mask_f = ~t1_mask_f

        for tier_local, tier_name in [(np.where(t1_mask_f)[0], 'T1'),
                                      (np.where(t2_mask_f)[0], 'T2')]:
            if len(tier_local) == 0:
                continue
            g_idx       = fits_idx[tier_local]           # global pair indices
            tier_smem   = int(fits_smem[tier_local].max())
            te_np = _batched_launch(
                pairs_cpu[g_idx], tier_smem, bin_c, n_bins_c,
            )
            entropies_out[g_idx] = te_np

    if n_over > 0:
        from tenex.kernels import available_device_bytes
        from tenex.kernels.gmem import compute_te_gmem
        # the uint8 copy of int16 or int32 bins that compute_te_gmem makes, beside the pairs of a call
        held = bin_arrs.nelement() if bin_arrs.element_size() > 1 else 0
        for over_mask, block in ((order_mask & ~fits_mask, block_size), (~order_mask, None)):
            over_idx = np.where(over_mask)[0]
            if len(over_idx) == 0:
                continue
            # calls of as many pairs as the memory available holds (all of them when they fit); a pair has the
            # same value in any call
            release_cache(device)
            chunk = pair_chunk(len(over_idx), available_device_bytes(device) - held, device=device)
            for begin in range(0, len(over_idx), chunk):
                part = over_idx[begin:begin + chunk]
                pairs_over = torch.from_numpy(pairs_cpu[part]).to(device)
                entropies_out[part] = compute_te_gmem(
                    bin_arrs, n_bins_arr, pairs_over, tau=tau, block_size=block
                )
                del pairs_over

    return entropies_out


# Default (non-opt-in) SMEM per block on all CUDA devices.
# Pairs whose SMEM need is ≤ this limit allow ≥2 blocks/SM (higher occupancy).
def compute_te_adaptive_smem_mixed_classes(
    bin_arrs:   torch.Tensor,   # (n_vars, T, K) on GPU
    n_bins_arr: torch.Tensor,   # (n_vars,) int32 on GPU
    tau:         int = 1,
) -> Optional[np.ndarray]:
    """
    All ordered pairs of a mixed Adaptive-SMEM plan (some pairs above the shared memory, no coarsening) by classes
    in one pair-free call, in the pair-free order (pair = target * (n_vars - 1) + source_local).

    The pairs within the shared memory replay the Adaptive-SMEM block and the others the GMEM block of
    compute_te_gmem, so every value equals that of compute_te_adaptive_smem with its GMEM fallback. Returns None
    when the class execution does not apply (the pair-based path then runs).
    """
    if bin_arrs.device.type != 'cuda' or bin_arrs.dim() != 3:
        return None
    mod = _load_module()
    launch = getattr(mod, "te_pairfree_mixed_classes_launch", None)
    if launch is None:
        return None
    from tenex.kernels import _next_pow2
    n_vars, T, K = bin_arrs.shape
    N = (T - tau) * K
    block_size = max(128, min(1024, _next_pow2(N)))
    n_host = n_bins_arr.detach().to('cpu', torch.int32).contiguous()
    b_max = int(n_host.max())
    if b_max > 255:                     # the GMEM kernel packs the bins in 8 bits
        return None
    gmem_block_size = max(128, min(1024, _next_pow2(max(N, 2 * b_max * b_max))))
    # The split between the Adaptive-SMEM block and the GMEM block follows ORDER_SHARED_BYTES on every GPU; the
    # class execution keeps the arrays of a class within the opt-in shared memory of this GPU, else in its global
    # workspace.
    from tenex._memory_plan import fits
    from tenex._memory_plan import fitting_items
    from tenex.kernels import ORDER_SHARED_BYTES
    from tenex.kernels import available_device_bytes
    n_pairs = n_vars * (n_vars - 1)
    args = (bin_arrs.contiguous(), n_bins_arr.to(torch.int32).contiguous(), n_host, T, K, tau,
            block_size, gmem_block_size, ORDER_SHARED_BYTES)
    release_cache(bin_arrs.device)
    if fits(available_device_bytes(bin_arrs.device), 4 * n_pairs, device=bin_arrs.device):
        te = launch(*args)
        if te.numel() == n_pairs:
            return te.cpu().numpy()
    # The TE values of all pairs, or the class workspace beside them, do not fit the device: ranges of the pair-free
    # order, each copied to the host (a pair has the value of the whole call). A range starts as large as the memory
    # available holds beside the pair marginals of the class execution (six bytes for each bin pair of a gene) and is
    # halved where the class execution declines it; when a range of one target is declined the class execution
    # does not apply (the pair-based path then runs).
    ranged = getattr(mod, "te_pairfree_mixed_classes_launch_range", None)
    if ranged is None:
        return None
    one_target = n_vars - 1
    first = ranged(*args, 0, one_target)
    if first.numel() != one_target:
        return None
    out = np.empty(n_pairs, dtype=np.float32)
    out[:one_target] = first.cpu().numpy()
    del first
    # (the pair marginals and the arrays of each gene of the class execution, then the TE values of the range, in
    # the segments of the PyTorch allocator)
    workspace = (6 * int((n_host.to(torch.int64) ** 2).sum()), 64 * n_vars)
    release_cache(bin_arrs.device)
    size = fitting_items(n_pairs - one_target, lambda count: (4 * count,), available_device_bytes(bin_arrs.device),
                         held=workspace, minimum=min(one_target, n_pairs - one_target), device=bin_arrs.device)
    begin = one_target
    while begin < n_pairs:
        count = min(size, n_pairs - begin)
        te = ranged(*args, begin, count)
        if te.numel() == count:
            out[begin:begin + count] = te.cpu().numpy()
            begin += count
        elif count > one_target:
            size = max(one_target, count // 2)
        else:
            return None
        del te
    return out


_SMEM_TIER1_BYTES = 48 * 1024   # 48 KB


def compute_smem_partition(
    n_bins_arr:  np.ndarray,   # (n_vars,) int32 CPU numpy
    pairs_np:    np.ndarray,   # (n_pairs, 2) int64 CPU numpy
    n_time:      int,
    tau:          int = 1,
    max_smem:    Optional[int] = None,   # bytes; queried from device if None
    device_id:   int = 0,
    n_components: int = 1,               # sub-series of each variable (third axis of bin_arrs)
) -> dict:
    """
    Pre-compute SMEM partitioning for multi-GPU dispatch.

    Returns a dict with:
      fits_idx    : (n_fits,)  int64 — row indices into pairs_np that fit in SMEM
      over_idx    : (n_over,)  int64 — indices that exceed SMEM (global-memory kernel fallback)
      tier1_idx   : (n_t1,)   int64 — fits ≤ 48 KB (potentially 2 blocks/SM)
      tier2_idx   : (n_t2,)   int64 — fits > 48 KB, ≤ max_smem (1 block/SM)
      smem_max    : int              — max SMEM bytes for the entire fits group
      smem_max_t1 : int              — max SMEM bytes for tier-1 group
      smem_max_t2 : int              — max SMEM bytes for tier-2 group
      block_size  : int
      max_smem    : int              — device opt-in limit used
      b_max    : int              — max(n_bins_arr)
    """
    L  = n_time - tau
    N  = L * n_components   # the block follows the samples of one pair, as on the single-GPU route
    block_size = max(128, min(1024, _next_pow2(N)))
    warps = block_size // 32

    if max_smem is None:
        mod = _load_module()
        # the query on device_id; the current device of the caller is restored without a CUDA context on a device
        # that has none (torch.cuda.set_device makes one)
        with torch.cuda.device(device_id):
            max_smem = _device_shared_limit(int(mod.get_smem_optin()))
        if max_smem <= 0:
            max_smem = 48 * 1024  # default 48 KB fallback

    b_t = n_bins_arr[pairs_np[:, 0]].astype(np.int64)
    b_s = n_bins_arr[pairs_np[:, 1]].astype(np.int64)
    smem_pair = (b_t**2 * b_s + b_t**2 + b_t * b_s + b_t) * 4 + warps * 4

    from tenex.kernels import ORDER_SHARED_BYTES
    order_mask = smem_pair <= ORDER_SHARED_BYTES
    fits_mask  = order_mask & (smem_pair <= max_smem)
    tier1_mask = fits_mask & (smem_pair <= _SMEM_TIER1_BYTES)
    tier2_mask = fits_mask & ~tier1_mask

    fits_idx  = np.where(fits_mask)[0]
    over_idx  = np.where(~fits_mask)[0]
    tier1_idx = np.where(tier1_mask)[0]
    tier2_idx = np.where(tier2_mask)[0]

    smem_max_fits = int(smem_pair[fits_idx].max())  if len(fits_idx)  > 0 else 0
    smem_max_t1   = int(smem_pair[tier1_idx].max()) if len(tier1_idx) > 0 else 0
    smem_max_t2   = int(smem_pair[tier2_idx].max()) if len(tier2_idx) > 0 else 0

    return dict(
        fits_idx    = fits_idx,
        over_idx    = over_idx,
        tier1_idx   = tier1_idx,
        tier2_idx   = tier2_idx,
        smem_max    = smem_max_fits,
        smem_max_t1 = smem_max_t1,
        smem_max_t2 = smem_max_t2,
        block_size  = block_size,
        max_smem    = max_smem,
        b_max    = int(n_bins_arr.max()),
        # over pairs within ORDER_SHARED_BYTES: the GMEM kernel with the Adaptive-SMEM block (full length)
        over_adaptive = order_mask & ~fits_mask,
    )


def compute_te_adaptive_smem_prepartitioned(
    bin_arrs:    torch.Tensor,   # (n_vars, T, K) int32, already on GPU
    n_bins_arr:  torch.Tensor,   # (n_vars,) int32, already on GPU
    pairs_fits:  torch.Tensor,   # (n_fits, 2) int64, already on GPU
    pairs_over:  torch.Tensor,   # (n_over, 2) int64, already on GPU
    fits_idx:    np.ndarray,     # (n_fits,) original row indices
    over_idx:    np.ndarray,     # (n_over,) original row indices
    n_total:     int,            # total number of pairs
    block_size:  int,
    smem_max:    int,            # max SMEM bytes for fits group
    b_max:    int,
    tau:          int = 1,
) -> np.ndarray:
    """
    GPU-only transfer entropy computation with pre-computed pair partitioning.

    Skips the Python-side partitioning overhead (already done by caller).
    Designed for multi-GPU dispatch where partitioning is computed once.
    """
    mod = _load_module()
    T, K = bin_arrs.shape[1], bin_arrs.shape[2]

    entropies_out = np.empty(n_total, dtype=np.float32)

    if len(fits_idx) > 0:
        te_fits = mod.te_adaptive_smem_launch(
            bin_arrs.contiguous(),
            pairs_fits.contiguous(),
            n_bins_arr.contiguous(),
            T, K, tau, block_size, smem_max
        )
        entropies_out[fits_idx] = te_fits.cpu().numpy()

    if len(over_idx) > 0:
        from tenex.kernels.gmem import compute_te_gmem
        te_over = compute_te_gmem(bin_arrs, n_bins_arr, pairs_over, tau=tau)
        entropies_out[over_idx] = te_over

    return entropies_out


def smem_coverage(n_bins_arr: np.ndarray, pairs_np: np.ndarray,
                  tau: int = 1, n_time: int = 0) -> dict:
    """
    Estimate SMEM coverage stats for a set of variable pairs.

    Useful for benchmarking before launching a full run.

    Parameters
    ----------
    n_bins_arr : (n_vars,) int32 — from discretize()
    pairs_np   : (n_pairs, 2) int — target/source variable indices
    n_time     : number of time points (for warp_buf calculation)

    Returns
    -------
    dict with keys: pct_48kb, pct_99kb, pct_228kb, smem_mean_kb, smem_median_kb
    """
    _N = (n_time - tau) if n_time > 0 else 1000
    bs = max(128, min(1024, _next_pow2(_N)))
    warps = bs // 32

    b_t = n_bins_arr[pairs_np[:, 0]].astype(np.int64)
    b_s = n_bins_arr[pairs_np[:, 1]].astype(np.int64)
    smem = (b_t**2 * b_s + b_t**2 + b_t * b_s + b_t) * 4 + warps * 4

    return dict(
        pct_48kb   = float((smem <= 48  * 1024).mean() * 100),
        pct_99kb   = float((smem <= 99  * 1024).mean() * 100),
        pct_228kb  = float((smem <= 228 * 1024).mean() * 100),
        smem_mean_kb   = float(smem.mean() / 1024),
        smem_median_kb = float(np.median(smem) / 1024),
        smem_max_kb    = float(smem.max() / 1024),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pair-free API
# ─────────────────────────────────────────────────────────────────────────────

# Host bytes of a pair of a call of _range_as_pairs besides its value in the result: the int64 ids, targets and sources
# of its list and their stacked (2,) row (40, pairs_of), and in compute_te_adaptive_smem the host copy of the list (16),
# the bins of its target and source and its shared memory (16), its masks (2) and its value (4)
_RANGE_PAIR_HOST_BYTES = 40 + 16 + 16 + 2 + 4


def _range_as_pairs(bin_arrs, n_bins_arr, tau, n_pairs_local, pairs_of) -> np.ndarray:
    """The TE of a range of a pair-free order whose worst pair does not fit the shared memory of the device or the
    order (ORDER_SHARED_BYTES): its pairs (``pairs_of(begin, count)``, (count, 2) int64 target and source rows of
    the pairs begin .. begin + count - 1 of the range) through compute_te_adaptive_smem, whose partition follows
    the order on every GPU. The pairs within the shared memory of the device replay the Adaptive-SMEM block of the
    pair-free kernel, the others the GMEM block (the same block for the pairs within the order), so every value is
    that of the pair-free kernel on a device of the order. The pairs of a call are as many as the device memory
    holds with their list and the host memory holds with their arrays (_RANGE_PAIR_HOST_BYTES); a pair has the same
    value in any call."""
    from tenex._memory_plan import host_room
    from tenex._memory_plan import items
    from tenex.kernels import available_device_bytes
    from tenex.kernels import pair_chunk
    device = bin_arrs.device
    release_cache(device)
    chunk = min(pair_chunk(int(n_pairs_local), available_device_bytes(device), device=device),
                items(int(n_pairs_local), _RANGE_PAIR_HOST_BYTES, host_room()))
    out = np.empty(int(n_pairs_local), dtype=np.float32)
    for begin in range(0, int(n_pairs_local), chunk):
        count = min(chunk, int(n_pairs_local) - begin)
        pairs = torch.from_numpy(np.ascontiguousarray(pairs_of(begin, count), dtype=np.int64)).to(device)
        out[begin:begin + count] = compute_te_adaptive_smem(bin_arrs, n_bins_arr, pairs, tau=tau, batch_size=count)
        del pairs
    return out


def _pairfree_pairs(n_vars, pair_offset):
    """pairs_of of the pair-free order of n_vars variables from pair_offset: pair p is (p // (n - 1), its source
    index p % (n - 1) with the target skipped), as te_adaptive_smem_kernel_pairfree reads it."""
    def pairs_of(begin, count):
        ids = np.arange(pair_offset + begin, pair_offset + begin + count, dtype=np.int64)
        targets = ids // (n_vars - 1)
        sources = ids % (n_vars - 1)
        sources += sources >= targets
        return np.stack([targets, sources], axis=1)
    return pairs_of


def _cross_pairs(n_tgt, n_src, pair_offset):
    """pairs_of of the cross order (pair = target * n_src + source; the sources are the rows after the n_tgt
    targets), as te_adaptive_smem_kernel_cross reads it."""
    def pairs_of(begin, count):
        ids = np.arange(pair_offset + begin, pair_offset + begin + count, dtype=np.int64)
        return np.stack([ids // n_src, n_tgt + ids % n_src], axis=1)
    return pairs_of


def compute_te_adaptive_smem_pairfree(
    bin_arrs:      torch.Tensor,   # (n_vars, T, K) on GPU
    n_bins_arr:    torch.Tensor,   # (n_vars,) int32 on GPU
    n_vars:       int,
    tau:            int = 1,
    pair_offset:   int = 0,
    n_pairs_local: Optional[int] = None,
) -> np.ndarray:
    """
    Pair-free Adaptive-SMEM kernel.

    Computes (target, source) from linear pair index, eliminating the
    need for an explicit pairs tensor.  After bin coarsening, all pairs
    fit in SMEM. When the worst pair does not fit the shared memory of the
    device or the order (ORDER_SHARED_BYTES; bins without coarsening), the
    range runs as pairs with the GMEM fallback (_range_as_pairs), with the
    values of the pair-free kernel on a device of the order.
    """
    if n_pairs_local is None:
        n_pairs_local = n_vars * (n_vars - 1) - pair_offset
    if n_pairs_local <= 0:
        # No pair (one variable, or an empty range): no kernel launch.
        return np.empty(0, dtype=np.float32)

    device = bin_arrs.device
    T, K = bin_arrs.shape[1], bin_arrs.shape[2]
    L = T - tau
    N = L * K

    block_size = max(128, min(1024, _next_pow2(N)))
    warps = block_size // 32

    mod = _load_module()
    with torch.cuda.device(device):             # the device of the data, whatever the current device
        max_smem = _device_shared_limit(int(mod.get_smem_optin()))
    if max_smem <= 0:
        max_smem = torch.cuda.get_device_properties(device).shared_memory_per_block

    # After coarsening, worst-case SMEM fits; else the pairs whose layout does not fit the device or the order run
    # the GMEM block (the partition of compute_te_adaptive_smem), never a launch beyond the shared memory
    from tenex.kernels import ORDER_SHARED_BYTES
    n_arr = n_bins_arr.cpu().numpy()
    b_max = int(n_arr.max())
    smem_worst = int((b_max**2 * b_max + b_max**2
                      + b_max * b_max + b_max) * 4 + warps * 4)
    if smem_worst > min(max_smem, ORDER_SHARED_BYTES):
        return _range_as_pairs(bin_arrs, n_bins_arr, tau, n_pairs_local, _pairfree_pairs(n_vars, pair_offset))

    bin_arrs_c = bin_arrs.contiguous()
    n_bins_c = n_bins_arr.contiguous()
    MAX_GRID = 2**31 - 1

    # VRAM-aware chunking: output tensor = n_pairs_local * 4 bytes
    max_chunk = MAX_GRID
    if device.type == 'cuda':
        release_cache(device)
        from tenex.kernels import available_device_bytes
        _available = available_device_bytes(device)   # free memory and the unused allocator cache
        from tenex.kernels import planned_items
        # 4 bytes per output float, in the segments of the PyTorch allocator
        vram_chunk = planned_items(n_pairs_local, lambda pairs: (4 * pairs,), _available, device=device)
        max_chunk = min(max_chunk, vram_chunk)
    from tenex._memory_plan import record_pieces
    record_pieces("hte_torch.launch_chunks", n_pairs_local, max_chunk)

    if n_pairs_local <= max_chunk:
        te = mod.te_adaptive_smem_launch_pairfree(
            bin_arrs_c, n_bins_c,
            T, K, tau, block_size, smem_worst,
            n_vars, pair_offset, n_pairs_local,
        )
        return te.cpu().numpy()

    # Chunked launch
    chunks = []
    remaining = n_pairs_local
    cur_offset = pair_offset
    while remaining > 0:
        sz = min(remaining, max_chunk)
        te_chunk = mod.te_adaptive_smem_launch_pairfree(
            bin_arrs_c, n_bins_c,
            T, K, tau, block_size, smem_worst,
            n_vars, cur_offset, sz,
        )
        chunks.append(te_chunk.cpu())
        cur_offset += sz
        remaining -= sz
    return torch.cat(chunks).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Cross pair-free API (variable blocking)
# ─────────────────────────────────────────────────────────────────────────────

def compute_te_adaptive_smem_cross(
    bin_arrs:      torch.Tensor,   # ((n_tgt + n_src), T, K) on GPU
    n_bins_arr:    torch.Tensor,   # (n_tgt + n_src,) int32 on GPU
    n_tgt:         int,
    n_src:         int,
    tau:            int = 1,
    pair_offset:   int = 0,
    n_pairs_local: Optional[int] = None,
) -> np.ndarray:
    """
    Cross pair-free Adaptive-SMEM kernel for variable blocking.

    Computes TE between two disjoint variable sets without an explicit pairs tensor.
    bin_arrs layout: first n_tgt rows are targets, last n_src rows are sources.
    pair_id = tgt_local * n_src + src_local.
    """
    total_pairs = n_tgt * n_src
    if n_pairs_local is None:
        n_pairs_local = total_pairs - pair_offset
    if n_pairs_local <= 0:
        # No pair (an empty block, or an empty range): no kernel launch.
        return np.empty(0, dtype=np.float32)

    device = bin_arrs.device
    T, K = bin_arrs.shape[1], bin_arrs.shape[2]
    L = T - tau
    N = L * K

    block_size = max(128, min(1024, _next_pow2_local(N)))
    warps = block_size // 32

    mod = _load_module()
    with torch.cuda.device(device):             # the device of the data, whatever the current device
        max_smem = _device_shared_limit(int(mod.get_smem_optin()))
    if max_smem <= 0:
        max_smem = torch.cuda.get_device_properties(device).shared_memory_per_block

    # (the pairs of a worst pair beyond the shared memory of the device or the order: as pairs, _range_as_pairs)
    from tenex.kernels import ORDER_SHARED_BYTES
    n_arr = n_bins_arr.cpu().numpy()
    b_max = int(n_arr.max())
    smem_worst = int((b_max**2 * b_max + b_max**2
                      + b_max * b_max + b_max) * 4 + warps * 4)
    if smem_worst > min(max_smem, ORDER_SHARED_BYTES):
        return _range_as_pairs(bin_arrs, n_bins_arr, tau, n_pairs_local, _cross_pairs(n_tgt, n_src, pair_offset))

    bin_arrs_c = bin_arrs.contiguous()
    n_bins_c = n_bins_arr.contiguous()
    MAX_GRID = 2**31 - 1

    # VRAM-aware chunking
    max_chunk = MAX_GRID
    if device.type == 'cuda':
        release_cache(device)
        from tenex.kernels import available_device_bytes
        _available = available_device_bytes(device)   # free memory and the unused allocator cache
        from tenex.kernels import planned_items
        # 4 bytes per output float, in the segments of the PyTorch allocator
        vram_chunk = planned_items(n_pairs_local, lambda pairs: (4 * pairs,), _available, device=device)
        max_chunk = min(max_chunk, vram_chunk)
    from tenex._memory_plan import record_pieces
    record_pieces("hte_torch.launch_chunks", n_pairs_local, max_chunk)

    if n_pairs_local <= max_chunk:
        te = mod.te_adaptive_smem_launch_cross(
            bin_arrs_c, n_bins_c,
            T, K, tau, block_size, smem_worst,
            n_tgt, n_src, pair_offset, n_pairs_local,
        )
        return te.cpu().numpy()

    # Chunked launch
    chunks = []
    remaining = n_pairs_local
    cur_offset = pair_offset
    while remaining > 0:
        sz = min(remaining, max_chunk)
        te_chunk = mod.te_adaptive_smem_launch_cross(
            bin_arrs_c, n_bins_c,
            T, K, tau, block_size, smem_worst,
            n_tgt, n_src, cur_offset, sz,
        )
        chunks.append(te_chunk.cpu())
        cur_offset += sz
        remaining -= sz
    return torch.cat(chunks).numpy()


def _next_pow2_local(v):
    if v <= 1:
        return 1
    v -= 1
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16
    return v + 1


# ─────────────────────────────────────────────────────────────────────────────
# TEKernel interface
# ─────────────────────────────────────────────────────────────────────────────

from tenex.kernels import TEKernel
from tenex.kernels import _next_pow2


class AdaptiveSMEMKernel(TEKernel):
    """Adaptive-SMEM kernel: per-var asymmetric cnt3 in SMEM, any b_max."""

    @property
    def name(self) -> str:
        return "Adaptive-SMEM"

    @property
    def supports_pairfree(self) -> bool:
        return True

    def peak_bytes_per_pair(self, b_max, n_time, n_components, tau=1):
        # SMEM kernel: only output (4 B) in global memory for pair-free
        return 4

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes,
                 n_per_var, source_filter) -> bool:
        return on_cuda  # handles any b_max on CUDA

    def prepare(self, bin_arrs, n_per_var, b_max, **kwargs):
        """Apply bin coarsening if needed for Adaptive-SMEM kernel."""
        use_coarsening = kwargs.get('use_coarsening')
        on_cuda = kwargs.get('on_cuda', True)
        n_vars = kwargs.get('n_vars', bin_arrs.shape[0])
        tau = kwargs.get('tau', 1)

        if not on_cuda:
            return bin_arrs, n_per_var, b_max

        # Prefer the caller-supplied opt-in limit (the minimum across all
        # selected GPUs) so heterogeneous multi-GPU runs plan for the weakest
        # device. Fall back to the current device only when it is not provided.
        _smem_optin = kwargs.get('smem_optin')
        if _smem_optin is None or _smem_optin <= 0:
            # the device of the data (the current device for bins on the host)
            with torch.cuda.device(bin_arrs.device if bin_arrs.is_cuda else torch.cuda.current_device()):
                _smem_optin = _device_shared_limit(int(_load_module().get_smem_optin()))

        L = bin_arrs.shape[1] - tau
        K = bin_arrs.shape[2]
        N = L * K

        _apply = use_coarsening is not False  # True or None → apply
        if not _apply:
            # The pairs above the shared memory run by classes (te_classes.cuh, no shared marginals); the
            # established overflow kernel, which keeps the 2-D and 1-D marginals of the worst-case pair in shared
            # memory, runs only where the class execution does not apply, and compute_te_gmem checks that footprint
            # against the device limit there.
            vprint("[TENEX] bin coarsening disabled: using Adaptive-SMEM + global-memory overflow")
            return bin_arrs, n_per_var, b_max

        _warps = max(128, min(1024, _next_pow2(max(N, 1)))) // 32
        _smem_bin_limit = compute_smem_bin_limit(_smem_optin, warps=_warps)

        if b_max > _smem_bin_limit:
            from tenex.preprocess import coarsen_bins
            _n_coarsened = int((n_per_var > _smem_bin_limit).sum())
            vprint(f"[TENEX] bin coarsening: b_max={b_max}->{_smem_bin_limit} "
                  f"({_n_coarsened}/{n_vars} genes coarsened, "
                  f"smem_optin={_smem_optin // 1024} KB -> 0% overflow)")
            # No clone needed: caller (tenex.py compute()) already passes clones
            # to prepare(), so in-place modification by coarsen_bins is safe.
            bin_arrs, n_per_var, b_max = coarsen_bins(
                bin_arrs, n_per_var, _smem_bin_limit
            )

        return bin_arrs, n_per_var, b_max

    def peak_batch_bytes(self, b_max, n_time, n_components, batch_size, tau=1, item_bytes=4, held=(), device=None):
        # Adaptive-SMEM uses shared memory for cnt3; global memory is
        # only the output TE tensor (batch * 4 bytes) + pair indices.
        # te_out + pairs, in the segments of the PyTorch allocator (with the blocks held beside them)
        from tenex.kernels import reserved_bytes
        return reserved_bytes(*held, batch_size * 4, batch_size * 2 * 8, device=device)

    def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var,
                           tau, batch_size, device, **kwargs):
        return compute_te_adaptive_smem(bin_arrs, n_per_var, pairs, tau=tau)

    def compute_pairfree(self, bin_arrs, n_vars, b_max, n_per_var,
                         tau, device, pair_offset=0, n_pairs_local=None):
        """Single-GPU pair-free computation."""
        return compute_te_adaptive_smem_pairfree(
            bin_arrs, n_per_var, n_vars, tau=tau,
            pair_offset=pair_offset, n_pairs_local=n_pairs_local,
        )

    def compute_pairfree_cross(self, bin_arrs, n_per_var,
                               n_tgt, n_src, tau, device,
                               pair_offset=0, n_pairs_local=None):
        """Cross pair-free: TE between two disjoint variable blocks.

        bin_arrs: ((n_tgt + n_src), T, K) on GPU
        n_per_var: (n_tgt + n_src,) int32 on GPU
        """
        return compute_te_adaptive_smem_cross(
            bin_arrs, n_per_var, n_tgt, n_src, tau=tau,
            pair_offset=pair_offset, n_pairs_local=n_pairs_local,
        )

    def compute_multi_gpu(self, bin_arrs_cpu, pairs_np, b_max,
                          n_per_var_cpu, tau, batch_size, device_ids,
                          **kwargs):
        """Tiered multi-GPU dispatch with pre-partitioning for Adaptive-SMEM."""
        import math
        from tenex._worker_pool import ThreadPoolExecutor

        n_gpus = len(device_ids)
        n_pairs = len(pairs_np)
        if n_pairs == 0:
            return np.empty(0, dtype=np.float32)

        n_arr_cpu = n_per_var_cpu.numpy()
        # Partition using the minimum opt-in across the selected GPUs (passed
        # down from compute()) so a heterogeneous set plans for the weakest
        # device. Fall back to querying device_ids[0] when not supplied.
        _min_smem = kwargs.get('smem_optin')
        if _min_smem is not None and _min_smem <= 0:
            _min_smem = None
        part = compute_smem_partition(
            n_arr_cpu, pairs_np,
            T=bin_arrs_cpu.shape[1], tau=tau,
            max_smem=_min_smem,
            device_id=device_ids[0],
            K=bin_arrs_cpu.shape[2] if bin_arrs_cpu.dim() == 3 else 1,
        )
        tier1_idx_g = part['tier1_idx']
        tier2_idx_g = part['tier2_idx']
        over_idx_g = part['over_idx']
        smem_max_t1 = part['smem_max_t1']
        smem_max_t2 = part['smem_max_t2']
        blk_sz = part['block_size']
        _part_b_max = part['b_max']
        smem_max_f = part['smem_max']

        # Pre-transfer bin_arrs to all GPUs in parallel
        bin_per_gpu = {}
        npg_per_gpu = {}

        def _transfer(dev_id):
            dev = torch.device(f'cuda:{dev_id}')
            torch.cuda.set_device(dev_id)
            bin_per_gpu[dev_id] = bin_arrs_cpu.to(dev)
            npg_per_gpu[dev_id] = n_per_var_cpu.to(dev)
            torch.cuda.synchronize(dev)

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            list(pool.map(carried(_transfer), device_ids))

        # GPU pre-warming
        if len(part['fits_idx']) > 0:
            _smem_warmup = max(smem_max_f, 1)

            def _warmup(dev_id):
                dev = torch.device(f'cuda:{dev_id}')
                torch.cuda.set_device(dev_id)
                # one pair of the shared-memory group (a pair of its own size fits smem_max_f)
                dummy_fits = torch.from_numpy(
                    pairs_np[part['fits_idx'][:1]].astype(np.int64)).to(dev)
                dummy_over = torch.empty((0, 2), dtype=torch.int64, device=dev)
                compute_te_adaptive_smem_prepartitioned(
                    bin_per_gpu[dev_id], npg_per_gpu[dev_id],
                    dummy_fits, dummy_over,
                    np.array([0], dtype=np.int64),
                    np.array([], dtype=np.int64),
                    1, blk_sz, _smem_warmup, _part_b_max, tau=tau,
                )
                torch.cuda.synchronize(dev)

            with ThreadPoolExecutor(max_workers=n_gpus) as pool:
                list(pool.map(carried(_warmup), device_ids))

        # Split tiers across GPUs
        tier1_chunks = np.array_split(tier1_idx_g, n_gpus)
        tier2_chunks = np.array_split(tier2_idx_g, n_gpus)
        over_chunks = np.array_split(over_idx_g, n_gpus)
        _empty_idx = np.empty(0, dtype=np.int64)
        results = [None] * n_gpus

        def _run_gpu(rank):
            dev_id = device_ids[rank]
            torch.cuda.set_device(dev_id)
            dev = torch.device(f'cuda:{dev_id}')

            t1_local = tier1_chunks[rank]
            t2_local = tier2_chunks[rank]
            ov_local = over_chunks[rank]
            n_local = len(t1_local) + len(t2_local) + len(ov_local)

            if n_local == 0:
                return rank, np.empty(0, dtype=np.float32), t1_local, t2_local, ov_local

            arr_d = bin_per_gpu[dev_id]
            npg_d = npg_per_gpu[dev_id]
            ents = np.empty(n_local, dtype=np.float32)
            off = 0
            empty_over_d = torch.empty((0, 2), dtype=torch.int64, device=dev)

            # Bound each tier launch by the free memory on this device. The
            # working set per pair is the output float plus the (source,target)
            # int64 index pair, matching peak_batch_bytes(); a very large
            # filtered pair set would otherwise allocate it all at once and OOM.
            from tenex.kernels import available_device_bytes
            from tenex.kernels import pair_chunk
            free_b = available_device_bytes(dev)   # free memory and the unused allocator cache
            # At most _MAX_PAIRS_PER_LAUNCH pairs in one launch (the int pair index of the kernel); the pair rows,
            # the TE values and the temporaries of the launch fit the memory available.
            _tier_bs = min(_MAX_PAIRS_PER_LAUNCH, pair_chunk(max(1, n_local), free_b, device=dev))

            def _run_tier(local_idx, smem_max_tier):
                nonlocal off
                for _s in range(0, len(local_idx), _tier_bs):
                    sl = local_idx[_s:_s + _tier_bs]
                    p = torch.from_numpy(pairs_np[sl].astype(np.int64)).to(dev)
                    te_b = compute_te_adaptive_smem_prepartitioned(
                        arr_d, npg_d, p, empty_over_d,
                        np.arange(len(sl), dtype=np.int64), _empty_idx,
                        len(sl), blk_sz, smem_max_tier, _part_b_max, tau=tau,
                    )
                    ents[off:off + len(sl)] = te_b
                    off += len(sl)
                    del p

            if len(t1_local) > 0 and smem_max_t1 > 0:
                _run_tier(t1_local, smem_max_t1)

            if len(t2_local) > 0 and smem_max_t2 > 0:
                _run_tier(t2_local, smem_max_t2)

            if len(ov_local) > 0:
                from tenex.kernels.gmem import compute_te_gmem
                ov_te = np.empty(len(ov_local), dtype=np.float32)
                adaptive_block = part['over_adaptive'][ov_local]
                # the uint8 copy of int16 or int32 bins that compute_te_gmem makes, beside the pairs of a call
                held = arr_d.nelement() if arr_d.element_size() > 1 else 0
                for sel, block in ((adaptive_block, blk_sz), (~adaptive_block, None)):
                    if not sel.any():
                        continue
                    where = np.flatnonzero(sel)
                    release_cache(dev)
                    chunk = pair_chunk(len(where), int(available_device_bytes(dev)) - held, device=dev)
                    for begin in range(0, len(where), chunk):
                        # the pairs of one call (``part`` is the partition of the pairs above)
                        selected = where[begin:begin + chunk]
                        p = torch.from_numpy(pairs_np[ov_local[selected]].astype(np.int64)).to(dev)
                        ov_te[selected] = compute_te_gmem(arr_d, npg_d, p, tau=tau, block_size=block)
                        del p
                ents[off:off + len(ov_local)] = ov_te

            return rank, ents, t1_local, t2_local, ov_local

        from concurrent.futures import as_completed
        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futures = {pool.submit(carried(_run_gpu), i): i for i in range(n_gpus)}
            for fut in as_completed(futures):
                rank, ents, t1, t2, ov = fut.result()
                results[rank] = (ents, t1, t2, ov)

        # Gather results in original pair order
        entropies = np.empty(n_pairs, dtype=np.float32)
        for rank in range(n_gpus):
            if results[rank] is None:
                continue
            ents, t1, t2, ov = results[rank]
            off = 0
            if len(t1) > 0:
                entropies[t1] = ents[off:off + len(t1)]; off += len(t1)
            if len(t2) > 0:
                entropies[t2] = ents[off:off + len(t2)]; off += len(t2)
            if len(ov) > 0:
                entropies[ov] = ents[off:off + len(ov)]
        return entropies
