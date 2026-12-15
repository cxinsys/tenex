#include "device_calls_api.h"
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

#include "te_classes.cuh"
#include "kernel_code.h"
#include "kernel_code_bindings.h"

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
