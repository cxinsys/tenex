/*
 * POINT Fused Hash-Entropy CUDA kernel.
 *
 * Replaces the 3-step pipeline (poly_hash → torch.sort → sorted_entropy)
 * with a single fused kernel per batch:
 *   1. Polynomial hash: d columns → 1 int64 per time point
 *   2. Open-addressing hash table: count occurrences (no sort!)
 *   3. Entropy from counts: −Σ (c/L) log₂(c/L)
 *
 * Why this is faster than sort:
 *   - Sort is O(L log L) with large constant (CUB radix sort moves all L elements)
 *   - Hash table insert is O(L) with atomic adds
 *   - Entropy scan is O(U) where U = unique states << L
 *   - Total: O(L + U) vs O(L log L)
 *
 * Hash table size: 2 * L (load factor ~0.5) — fits easily in global memory.
 * Uses open addressing with linear probing on int64 keys.
 */

#include "device_calls_api.h"
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <math.h>
#include <algorithm>
#include "kernel_code.h"
#include "kernel_code_bindings.h"

// ── Fused hash-count-entropy kernel ─────────────────────────────────
//
// One block per job, 256 threads.
// Phase 1: polynomial hash + insert into per-job hash table
// Phase 2: scan hash table, compute entropy via warp reduction
//
// Hash table layout: keys[HT_SIZE], counts[HT_SIZE] per job
// Total memory per job: HT_SIZE * (8 + 4) = 12 * HT_SIZE bytes
//

__device__ __forceinline__ float warp_reduce_sum_ent(float v) {
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v,  8);
    v += __shfl_down_sync(0xffffffff, v,  4);
    v += __shfl_down_sync(0xffffffff, v,  2);
    v += __shfl_down_sync(0xffffffff, v,  1);
    return v;
}

static constexpr int64_t EMPTY_KEY = 0x7FFFFFFFFFFFFFFFLL;  // sentinel
static constexpr int64_t HASH_P    = 1000000007LL;

__global__ void fused_hash_entropy_kernel(
    const int32_t* __restrict__ data,        // (n_vars * T,) flat
    const int64_t* __restrict__ col_starts,  // (total_cols,)
    const int32_t* __restrict__ job_offsets, // (n_jobs_total + 1,)
    int64_t*       __restrict__ ht_keys,     // (n_batch, HT_SIZE)
    int32_t*       __restrict__ ht_counts,   // (n_batch, HT_SIZE)
    float*         __restrict__ ent,         // (n_batch,)
    int start_job, int n_batch, int L, int HT_SIZE
) {
    const int local = blockIdx.x;
    if (local >= n_batch) return;

    const int tid   = threadIdx.x;
    const int BLOCK = blockDim.x;
    const int WARPS = BLOCK / 32;

    extern __shared__ char smem[];
    float* warp_buf = (float*)smem;

    const int gj    = start_job + local;
    const int d     = job_offsets[gj + 1] - job_offsets[gj];
    const int cbase = job_offsets[gj];

    // Hash table base for this job
    int64_t* keys   = ht_keys   + (int64_t)local * HT_SIZE;
    int32_t* counts = ht_counts + (int64_t)local * HT_SIZE;

    // ── Phase 0: initialize hash table ──────────────────────
    for (int i = tid; i < HT_SIZE; i += BLOCK) {
        keys[i]   = EMPTY_KEY;
        counts[i] = 0;
    }
    __syncthreads();

    // ── Phase 1: hash + insert ──────────────────────────────
    for (int t = tid; t < L; t += BLOCK) {
        // Polynomial hash
        int64_t h = 0;
        for (int j = 0; j < d; j++)
            h = h * HASH_P + (int64_t)data[col_starts[cbase + j] + t];

        // Open addressing insert
        uint32_t slot = (uint32_t)(h * 0x9E3779B97F4A7C15ULL >> 32) % HT_SIZE;
        while (true) {
            int64_t old = atomicCAS((unsigned long long*)&keys[slot],
                                    (unsigned long long)EMPTY_KEY,
                                    (unsigned long long)h);
            if (old == EMPTY_KEY || old == h) {
                atomicAdd(&counts[slot], 1);
                break;
            }
            slot = (slot + 1) % HT_SIZE;
        }
    }
    __syncthreads();

    // ── Phase 2: entropy from counts ────────────────────────
    float inv_L = 1.0f / (float)L;
    float local_e = 0.0f;

    for (int i = tid; i < HT_SIZE; i += BLOCK) {
        int c = counts[i];
        if (c > 0) {
            float p = (float)c * inv_L;
            local_e -= p * log2f(p);
        }
    }

    // Warp reduction
    local_e = warp_reduce_sum_ent(local_e);
    if (tid % 32 == 0)
        warp_buf[tid / 32] = local_e;
    __syncthreads();

    local_e = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    local_e = warp_reduce_sum_ent(local_e);

    if (tid == 0)
        ent[local] = local_e;
}


// ── Launcher ────────────────────────────────────────────────────────

// Sets bit 0 of flag when the column list of a job start .. start + n - 1 lies outside [0, n_cols) and bit 1
// when a column start lies outside [0, last_start] (the kernel reads data[start + t], t in [0, L)).
__global__ void job_check_kernel(
    const int32_t* __restrict__ job_offsets, const int64_t* __restrict__ col_starts, int64_t n_cols,
    int start, int n, int64_t last_start, int32_t* __restrict__ flag
) {
    int bad = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t g = (int64_t)start + i;
        const int64_t j0 = job_offsets[g], j1 = job_offsets[g + 1];
        if (j0 < 0 || j1 < j0 || j1 > n_cols) {
            bad |= 1;
            continue;
        }
        for (int64_t j = j0; j < j1; j++)
            if (col_starts[j] < 0 || col_starts[j] > last_start) bad |= 2;
    }
    if (bad) atomicOr(flag, bad);
}

torch::Tensor fused_hash_entropy_launch(
    torch::Tensor data_flat,     // (n_vars * T,) int32 CUDA
    torch::Tensor col_starts,    // (total_cols,) int64 CUDA
    torch::Tensor job_offsets,   // (n_jobs_total + 1,) int32 CUDA
    torch::Tensor ht_keys,       // (n_batch, HT_SIZE) int64 CUDA
    torch::Tensor ht_counts,     // (n_batch, HT_SIZE) int32 CUDA
    int start_job, int n_batch, int L, int HT_SIZE
) {
    // The kernel reads L values from every column start of its jobs and fills HT_SIZE table slots for each
    // job, so the sizes are checked on the host and the offsets and starts on the device before the launch.
    TORCH_CHECK(data_flat.is_cuda() && data_flat.scalar_type() == torch::kInt32 && data_flat.is_contiguous(),
                "fused_hash_entropy_launch: data_flat must be a contiguous int32 CUDA tensor");
    const auto dev = data_flat.device();
    auto on_device = [&](const torch::Tensor& t, torch::ScalarType type) {
        return t.device() == dev && t.scalar_type() == type && t.is_contiguous();
    };
    TORCH_CHECK(on_device(col_starts, torch::kInt64) && on_device(job_offsets, torch::kInt32) &&
                on_device(ht_keys, torch::kInt64) && on_device(ht_counts, torch::kInt32),
                "fused_hash_entropy_launch: col_starts and ht_keys must be int64 and job_offsets and ht_counts "
                "int32, contiguous and on the device of data_flat");
    TORCH_CHECK(start_job >= 0 && n_batch >= 1 && job_offsets.numel() > (int64_t)start_job + n_batch,
                "fused_hash_entropy_launch: jobs ", start_job, " to ", (int64_t)start_job + n_batch - 1,
                " lie outside job_offsets (one more entry than the jobs; ", job_offsets.numel(), " entries)");
    TORCH_CHECK(L >= 1 && (int64_t)L <= data_flat.numel(), "fused_hash_entropy_launch: L must lie in [1, number "
                "of values of data_flat]; got L = ", L, " and ", data_flat.numel(), " values");
    TORCH_CHECK(HT_SIZE >= L && ht_keys.numel() >= (int64_t)n_batch * HT_SIZE &&
                ht_counts.numel() >= (int64_t)n_batch * HT_SIZE,
                "fused_hash_entropy_launch: HT_SIZE must be at least L and ht_keys and ht_counts must hold "
                "n_batch * HT_SIZE slots; got HT_SIZE = ", HT_SIZE, ", L = ", L, ", n_batch = ", n_batch);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(data_flat.device());
    {
        auto flag = torch::zeros({1}, data_flat.options().dtype(torch::kInt32));
        const int blocks = (int)std::min<int64_t>(((int64_t)n_batch + 255) / 256, 1024);
        job_check_kernel<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
            job_offsets.data_ptr<int32_t>(), col_starts.data_ptr<int64_t>(), col_starts.numel(),
            start_job, n_batch, data_flat.numel() - L, flag.data_ptr<int32_t>());
        const int bad = flag.item<int>();
        TORCH_CHECK(!(bad & 1), "fused_hash_entropy_launch: a column list of jobs ", start_job, " to ",
                    (int64_t)start_job + n_batch - 1, " lies outside col_starts");
        TORCH_CHECK(!(bad & 2), "fused_hash_entropy_launch: a column start lies outside [0, number of values "
                    "- L] of data_flat (", data_flat.numel(), " values, L = ", L, ")");
    }
    auto ent = torch::empty({n_batch},
        data_flat.options().dtype(torch::kFloat32));

    int smem = (256 / 32) * sizeof(float);  // warp_buf only

    fused_hash_entropy_kernel<<<n_batch, 256, smem, c10::cuda::getCurrentCUDAStream()>>>(
        data_flat.data_ptr<int32_t>(),
        col_starts.data_ptr<int64_t>(),
        job_offsets.data_ptr<int32_t>(),
        ht_keys.data_ptr<int64_t>(),
        ht_counts.data_ptr<int32_t>(),
        ent.data_ptr<float>(),
        start_job, n_batch, L, HT_SIZE);
    return ent;
}

TENEX_KERNEL_CODE_MODULE(fused_hash_entropy_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("fused_hash_entropy_launch", &fused_hash_entropy_launch);
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
