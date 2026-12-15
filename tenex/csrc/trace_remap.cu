/*
 * POINT Remap kernel — OutTE/InTE with multivariate state remapping.
 *
 * Key insight: for d connected variables with B bins each, the theoretical
 * state space is B^d (exponential). But with L time points, at most L unique
 * multivariate states are observed. By remapping observed states to dense
 * indices [0, U), the histogram size becomes U² × Bx where U ≤ L.
 *
 * This makes histogram size independent of d (connected-set size), bounded
 * only by L (time series length). All tasks can run on GPU regardless of d.
 *
 * Workflow per task:
 *   1. Python pre-computes remapped arrays: Y_future_remap[L], Y_past_remap[L]
 *      with values in [0, U_future) and [0, U_past) respectively.
 *   2. Kernel builds cnt3[U_future, U_past, Bx] in global memory.
 *   3. Kernel computes TE from cnt3 (same Phase 2-4 as Adaptive-SMEM).
 *
 * This approach mirrors TENEX's per-var remap_bins for pairwise TE,
 * applied to multivariate states.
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v,  8);
    v += __shfl_down_sync(0xffffffff, v,  4);
    v += __shfl_down_sync(0xffffffff, v,  2);
    v += __shfl_down_sync(0xffffffff, v,  1);
    return v;
}


// ── OutTE kernel with remapped multivariate states ──────────────────────────
//
// One block per task (variable).
// Inputs per task:
//   y_future_remap[L]  — remapped multivariate future, values in [0, Uf)
//   y_past_remap[L]    — remapped multivariate past,   values in [0, Up)
//   x_past[L]          — univariate past of var X,     values in [0, Bx)
//   Uf, Up, Bx         — dimensions
//
// cnt3[y_future, y_past, x_past] in global memory, size = Uf * Up * Bx
//
__global__ void trace_outte_remap_kernel(
    const int32_t* __restrict__ y_future_all,  // (total_L,) concatenated
    const int32_t* __restrict__ y_past_all,    // (total_L,)
    const int32_t* __restrict__ x_past_all,    // (total_L,)
    const int32_t* __restrict__ task_meta,     // (n_tasks, 5): [L, Uf, Up, Bx, data_offset]
    const int64_t* __restrict__ cnt3_offsets,  // (n_tasks+1,) prefix sum
    int32_t*       __restrict__ cnt3_gmem,     // pre-zeroed global cnt3
    float*         __restrict__ outte_ptr      // (n_tasks,) output
) {
    const int task_id = blockIdx.x;
    const int tid     = threadIdx.x;
    const int BLOCK   = blockDim.x;
    const int WARPS   = BLOCK / 32;

    extern __shared__ char smem[];
    float* warp_buf = (float*)smem;

    int L           = task_meta[task_id * 5 + 0];
    int Uf          = task_meta[task_id * 5 + 1];
    int Up          = task_meta[task_id * 5 + 2];
    int Bx          = task_meta[task_id * 5 + 3];
    int data_offset = task_meta[task_id * 5 + 4];

    if (L == 0 || Uf == 0 || Up == 0) {
        if (tid == 0) outte_ptr[task_id] = 0.0f;
        return;
    }

    int hist_size = Uf * Up * Bx;
    int32_t* cnt3 = cnt3_gmem + cnt3_offsets[task_id];

    const int32_t* yf = y_future_all + data_offset;
    const int32_t* yp = y_past_all   + data_offset;
    const int32_t* xp = x_past_all   + data_offset;

    // ── Phase 1: build histogram ────────────────────────────────────────
    for (int t = tid; t < L; t += BLOCK) {
        int a = yf[t];  // Y_future remapped
        int b = yp[t];  // Y_past remapped
        int c = xp[t];  // X_past raw
        atomicAdd(&cnt3[a * Up * Bx + b * Bx + c], 1);
    }
    __syncthreads();

    // ── Phase 2-3: marginals + TE in one pass ───────────────────────────
    float te_local = 0.0f;

    for (int flat = tid; flat < hist_size; flat += BLOCK) {
        int a   = flat / (Up * Bx);
        int rem = flat % (Up * Bx);
        int b   = rem / Bx;
        int c   = rem % Bx;

        float c3 = (float)cnt3[flat];
        if (c3 == 0.0f) continue;

        // cnt2a[a, b] = Σ_c cnt3[a, b, c]
        float c2a = 0.0f;
        for (int cc = 0; cc < Bx; cc++)
            c2a += (float)cnt3[a * Up * Bx + b * Bx + cc];

        // cnt2b[b, c] = Σ_a cnt3[a, b, c]
        float c2b = 0.0f;
        for (int aa = 0; aa < Uf; aa++)
            c2b += (float)cnt3[aa * Up * Bx + b * Bx + c];

        // cnt1[b] = Σ_{a,c} cnt3[a, b, c]
        float c1 = 0.0f;
        for (int aa = 0; aa < Uf; aa++)
            for (int cc = 0; cc < Bx; cc++)
                c1 += (float)cnt3[aa * Up * Bx + b * Bx + cc];

        float denom = c2a * c2b;
        if (denom > 0.0f)
            te_local += c3 * log2f(c3 * c1 / denom);
    }

    // ── Phase 4: reduction ──────────────────────────────────────────────
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0) warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);

    if (tid == 0)
        outte_ptr[task_id] = te_local / (float)L;
}


// ── InTE kernel with remapped multivariate states ───────────────────────────
//
// cnt3[X_future, X_past, Y_past_remap] — size = Bx * Bx * Up
//
__global__ void trace_inte_remap_kernel(
    const int32_t* __restrict__ x_future_all,  // (total_L,)
    const int32_t* __restrict__ x_past_all,    // (total_L,)
    const int32_t* __restrict__ y_past_all,    // (total_L,) remapped
    const int32_t* __restrict__ task_meta,     // (n_tasks, 4): [L, Bx, Up, data_offset]
    const int64_t* __restrict__ cnt3_offsets,
    int32_t*       __restrict__ cnt3_gmem,
    float*         __restrict__ inte_ptr
) {
    const int task_id = blockIdx.x;
    const int tid     = threadIdx.x;
    const int BLOCK   = blockDim.x;
    const int WARPS   = BLOCK / 32;

    extern __shared__ char smem[];
    float* warp_buf = (float*)smem;

    int L           = task_meta[task_id * 4 + 0];
    int Bx          = task_meta[task_id * 4 + 1];
    int Up          = task_meta[task_id * 4 + 2];
    int data_offset = task_meta[task_id * 4 + 3];

    if (L == 0 || Up == 0) {
        if (tid == 0) inte_ptr[task_id] = 0.0f;
        return;
    }

    int hist_size = Bx * Bx * Up;
    int32_t* cnt3 = cnt3_gmem + cnt3_offsets[task_id];

    const int32_t* xf = x_future_all + data_offset;
    const int32_t* xp = x_past_all   + data_offset;
    const int32_t* yp = y_past_all   + data_offset;

    // ── Phase 1: build histogram ────────────────────────────────────────
    for (int t = tid; t < L; t += BLOCK) {
        int a = xf[t];
        int b = xp[t];
        int c = yp[t];
        atomicAdd(&cnt3[a * Bx * Up + b * Up + c], 1);
    }
    __syncthreads();

    // ── Phase 2-3: marginals + TE ───────────────────────────────────────
    float te_local = 0.0f;

    for (int flat = tid; flat < hist_size; flat += BLOCK) {
        int a   = flat / (Bx * Up);
        int rem = flat % (Bx * Up);
        int b   = rem / Up;
        int c   = rem % Up;

        float c3 = (float)cnt3[flat];
        if (c3 == 0.0f) continue;

        float c2a = 0.0f;
        for (int cc = 0; cc < Up; cc++)
            c2a += (float)cnt3[a * Bx * Up + b * Up + cc];

        float c2b = 0.0f;
        for (int aa = 0; aa < Bx; aa++)
            c2b += (float)cnt3[aa * Bx * Up + b * Up + c];

        float c1 = 0.0f;
        for (int aa = 0; aa < Bx; aa++)
            for (int cc = 0; cc < Up; cc++)
                c1 += (float)cnt3[aa * Bx * Up + b * Up + cc];

        float denom = c2a * c2b;
        if (denom > 0.0f)
            te_local += c3 * log2f(c3 * c1 / denom);
    }

    // ── Phase 4: reduction ──────────────────────────────────────────────
    te_local = warp_reduce_sum(te_local);
    if (tid % 32 == 0) warp_buf[tid / 32] = te_local;
    __syncthreads();

    te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
    te_local = warp_reduce_sum(te_local);

    if (tid == 0)
        inte_ptr[task_id] = te_local / (float)L;
}


// ── Launchers ───────────────────────────────────────────────────────────────

// A task reads L values of each state array from its data_offset and counts them in the cells of cnt3_gmem
// from its offset, so the launchers check every task before the kernel runs: sizes on the host, the rows of
// task_meta and the state values on the device (one flag word is read back).
// Sets bit 0 of flag when the row of a task is outside the arrays (L, dimensions, data_offset, cells) and
// bit 1 when a state value lies outside its dimension. columns = 5: rows [L, Uf, Up, Bx, data_offset] with
// cells (Uf, Up, Bx); columns = 4: rows [L, Bx, Up, data_offset] with cells (Bx, Bx, Up).
__global__ void remap_check_kernel(
    const int32_t* __restrict__ a_all, const int32_t* __restrict__ b_all, const int32_t* __restrict__ c_all,
    int64_t n_values, const int32_t* __restrict__ task_meta, int columns,
    const int64_t* __restrict__ cnt3_offsets, int64_t n_cells, int32_t* __restrict__ flag
) {
    const int32_t* meta = task_meta + (int64_t)blockIdx.x * columns;
    const int L = meta[0];
    const int da = meta[1];
    const int db = columns == 5 ? meta[2] : meta[1];
    const int dc = columns == 5 ? meta[3] : meta[2];
    const int64_t data_offset = meta[columns - 1];
    // tasks the kernels answer with 0 before they read anything
    if (columns == 5 ? (L == 0 || da == 0 || db == 0) : (L == 0 || dc == 0)) return;
    int bad = 0;
    if (L < 0 || da < 1 || db < 1 || dc < 1 || data_offset < 0 || data_offset + L > n_values) {
        bad = 1;
    } else {
        const int64_t first = cnt3_offsets[blockIdx.x];
        const int64_t ab = (int64_t)da * db;
        if (ab > 2147483647LL || ab * dc > 2147483647LL || first < 0 || first + ab * dc > n_cells) bad = 1;
    }
    if (!bad) {
        for (int t = threadIdx.x; t < L; t += blockDim.x) {
            const int a = a_all[data_offset + t], b = b_all[data_offset + t], c = c_all[data_offset + t];
            if (a < 0 || a >= da || b < 0 || b >= db || c < 0 || c >= dc) bad = 2;
        }
    }
    if (bad) atomicOr(flag, bad);
}

static void check_remap_inputs(
    const char* name, const torch::Tensor& a_all, const torch::Tensor& b_all, const torch::Tensor& c_all,
    const torch::Tensor& task_meta, const torch::Tensor& cnt3_offsets, const torch::Tensor& cnt3_gmem,
    int block_size, int columns
) {
    TORCH_CHECK(cnt3_gmem.is_cuda() && cnt3_gmem.scalar_type() == torch::kInt32 && cnt3_gmem.is_contiguous(),
                name, ": cnt3_gmem must be a contiguous int32 CUDA tensor");
    const auto dev = cnt3_gmem.device();
    auto on_device = [&](const torch::Tensor& t, torch::ScalarType type) {
        return t.device() == dev && t.scalar_type() == type && t.is_contiguous();
    };
    TORCH_CHECK(on_device(a_all, torch::kInt32) && on_device(b_all, torch::kInt32) &&
                on_device(c_all, torch::kInt32) && on_device(task_meta, torch::kInt32) &&
                on_device(cnt3_offsets, torch::kInt64),
                name, ": the state arrays and task_meta must be int32 and cnt3_offsets int64, contiguous and "
                "on the device of cnt3_gmem");
    TORCH_CHECK(task_meta.dim() == 2 && task_meta.size(1) == columns && task_meta.size(0) >= 1 &&
                cnt3_offsets.numel() >= task_meta.size(0),
                name, ": task_meta must be (n_tasks, ", columns, ") with at least one task and cnt3_offsets "
                "must hold an offset for each task");
    TORCH_CHECK(block_size >= 32 && block_size <= 1024 && block_size % 32 == 0,
                name, ": block_size must be a multiple of 32 in [32, 1024]; got ", block_size);
    const int64_t n_values = std::min(a_all.numel(), std::min(b_all.numel(), c_all.numel()));
    const c10::cuda::CUDAGuard device_guard(dev);
    auto flag = torch::zeros({1}, cnt3_gmem.options().dtype(torch::kInt32));
    remap_check_kernel<<<(int)task_meta.size(0), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        a_all.data_ptr<int32_t>(), b_all.data_ptr<int32_t>(), c_all.data_ptr<int32_t>(), n_values,
        task_meta.data_ptr<int32_t>(), columns, cnt3_offsets.data_ptr<int64_t>(), cnt3_gmem.numel(),
        flag.data_ptr<int32_t>());
    const int bad = flag.item<int>();
    TORCH_CHECK(!(bad & 1), name, ": a row of task_meta points outside the state arrays or outside cnt3_gmem "
                "(L, the dimensions, data_offset or the cells from cnt3_offsets)");
    TORCH_CHECK(!(bad & 2), name, ": a state value lies outside the dimension given in task_meta");
}

torch::Tensor trace_outte_remap_launch(
    torch::Tensor y_future_all,
    torch::Tensor y_past_all,
    torch::Tensor x_past_all,
    torch::Tensor task_meta,
    torch::Tensor cnt3_offsets,
    torch::Tensor cnt3_gmem,
    int block_size
) {
    check_remap_inputs("trace_outte_remap_launch", y_future_all, y_past_all, x_past_all, task_meta, cnt3_offsets,
                       cnt3_gmem, block_size, 5);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(cnt3_gmem.device());
    int n_tasks = task_meta.size(0);
    auto outte = torch::zeros({n_tasks}, cnt3_gmem.options().dtype(torch::kFloat32));
    int smem = (block_size / 32) * 4;

    trace_outte_remap_kernel<<<n_tasks, block_size, smem, c10::cuda::getCurrentCUDAStream()>>>(
        y_future_all.data_ptr<int32_t>(),
        y_past_all.data_ptr<int32_t>(),
        x_past_all.data_ptr<int32_t>(),
        task_meta.data_ptr<int32_t>(),
        cnt3_offsets.data_ptr<int64_t>(),
        cnt3_gmem.data_ptr<int32_t>(),
        outte.data_ptr<float>());
    return outte;
}

torch::Tensor trace_inte_remap_launch(
    torch::Tensor x_future_all,
    torch::Tensor x_past_all,
    torch::Tensor y_past_all,
    torch::Tensor task_meta,
    torch::Tensor cnt3_offsets,
    torch::Tensor cnt3_gmem,
    int block_size
) {
    check_remap_inputs("trace_inte_remap_launch", x_future_all, x_past_all, y_past_all, task_meta, cnt3_offsets,
                       cnt3_gmem, block_size, 4);
    // Launch on the device of the inputs, whatever the current device is.
    const c10::cuda::CUDAGuard device_guard(cnt3_gmem.device());
    int n_tasks = task_meta.size(0);
    auto inte = torch::zeros({n_tasks}, cnt3_gmem.options().dtype(torch::kFloat32));
    int smem = (block_size / 32) * 4;

    trace_inte_remap_kernel<<<n_tasks, block_size, smem, c10::cuda::getCurrentCUDAStream()>>>(
        x_future_all.data_ptr<int32_t>(),
        x_past_all.data_ptr<int32_t>(),
        y_past_all.data_ptr<int32_t>(),
        task_meta.data_ptr<int32_t>(),
        cnt3_offsets.data_ptr<int64_t>(),
        cnt3_gmem.data_ptr<int32_t>(),
        inte.data_ptr<float>());
    return inte;
}

TENEX_KERNEL_CODE_MODULE(trace_outte_remap_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("trace_outte_remap_launch", &trace_outte_remap_launch);
    m.def("trace_inte_remap_launch", &trace_inte_remap_launch);
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
