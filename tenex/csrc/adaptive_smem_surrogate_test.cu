#include "device_calls_api.h"
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <math.h>
#include "kernel_code.h"
#include "kernel_code_bindings.h"

// ── Warp-level reduction ──────────────────────────────────────────────────────
__device__ __forceinline__ float warp_reduce_sum_adaptive_surr(float v) {
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v,  8);
    v += __shfl_down_sync(0xffffffff, v,  4);
    v += __shfl_down_sync(0xffffffff, v,  2);
    v += __shfl_down_sync(0xffffffff, v,  1);
    return v;
}

// ── Fused Adaptive-SMEM surrogate-test kernel ────────────────────────────────
//
// Grid : (n_pairs_local,)   — one block per (target, source) variable pair.
// Block: (BLOCK,)            — same sizing as te_adaptive_smem_kernel_pairfree.
//
// For each pair (target_var, source_var) this block iterates over
// ``n_surrogates`` block-shuffled copies of the target and source variables
// (mirroring ``_block_shuffle_gpu`` / ``_random_shuffle_gpu``), computes the
// TE formula fully inside shared memory, and accumulates
//   sum_te   [i, j] = Σ_k te_k
//   sum_sq_te[i, j] = Σ_k te_k²
//   count_ge [i, j] = #{k : te_k >= te_obs}
//   count_upper[i, j] = #{k : te_k >= upper_te[i, j]}
//   extremes[0][i, j] = min_k te_k, extremes[1][i, j] = max_k te_k
// entirely on the GPU (count_upper and the tie band of the Monte Carlo p-value, the extremes for the test of
// no spread). The two sums are double and continue from the values
// the caller passes in (zeros before the first launch), and count_ge is
// written; because one block uniquely owns each (i, j) slot no atomics are
// required for the final write. This mirrors ``full_smem_surrogate_test_kernel`` but uses the
// per-pair asymmetric bin layout from ``te_adaptive_smem_kernel_pairfree``.
//
// Shared memory layout (dynamic, sizes in bytes; b_t = n_per_var[target_var],
// b_s = n_per_var[source_var]):
//   [0                         .. b_t2_s*4)                   : int32 cnt3[b_t*b_t*b_s]
//   [b_t2_s*4                    .. b_t2_s*4 + b_t2*4)           : float cnt2a[b_t*b_t]
//   [b_t2_s*4 + b_t2*4            .. b_t2_s*4 + b_t2*4 + b_tb_s*4)  : float cnt2b[b_t*b_s]
//   [...                       .. + b_t*4)                    : float cnt1_sm[b_t]
//   [...                       .. + WARPS*4)                 : float warp_buf[WARPS]
//
// The launch bound is the largest block of its launch (compute_adaptive_smem_surrogate_test: up to 1,024 threads), so
// that the registers of a thread fit 1,024 threads on every architecture (without it sm_75 took 72 registers a
// thread, more than the 65,536 of a block at 1,024 threads: cudaErrorLaunchOutOfResources). The arithmetic and the
// bits do not change.
template<typename BinType>
__global__ void __launch_bounds__(1024) adaptive_smem_surrogate_test_kernel(
    const BinType*  __restrict__ bin_arrs,      // (n_vars * T * K,) row-major
    const int32_t*  __restrict__ n_per_var,     // (n_vars,) int32
    const int32_t*  __restrict__ block_perm,    // (n_surrogates, n_vars, n_blocks)
    const float*    __restrict__ observed_te,   // (n_vars * n_vars,) row-major
    double*         __restrict__ sum_te,        // (n_vars * n_vars,) inout
    double*         __restrict__ sum_sq_te,     // (n_vars * n_vars,) inout
    int32_t*        __restrict__ count_ge,      // (n_vars * n_vars,) inout
    const float*    __restrict__ upper_te,      // (n_vars * n_vars,) row-major
    int32_t*        __restrict__ count_upper,   // (n_vars * n_vars,) out
    float*          __restrict__ extremes,      // (2, n_vars * n_vars) inout: minimum, maximum
    int T, int K, int tau, int L,
    int block_length, int n_blocks,
    int n_surrogates, int n_vars,
    int64_t pair_offset
) {
    extern __shared__ char smem_buf[];

    const int local_id = blockIdx.x;
    const int tid      = threadIdx.x;
    const int BLOCK    = blockDim.x;
    const int WARPS    = BLOCK / 32;
    const int N        = L * K;
    const int TK       = T * K;

    // Map linear pair id → (target_var, source_var) (same scheme as pair-free).
    const int64_t global_pair_id = (int64_t)local_id + pair_offset;
    const int nm1 = n_vars - 1;
    int target_var = (int)(global_pair_id / nm1);
    int source_var = (int)(global_pair_id % nm1);
    if (source_var >= target_var) source_var++;

    // Per-pair bin counts (read from n_per_var)
    int b_t   = n_per_var[target_var];
    int b_s   = n_per_var[source_var];
    int b_t2  = b_t * b_t;
    int b_t2_s = b_t2 * b_s;
    int b_tb_s = b_t * b_s;

    // SMEM pointers — offsets depend on this pair's b_t, b_s
    int32_t* cnt3     = (int32_t*)smem_buf;
    float*   cnt2a    = (float*)(cnt3 + b_t2_s);
    float*   cnt2b    = cnt2a + b_t2;
    float*   cnt1_sm  = cnt2b + b_tb_s;
    float*   warp_buf = cnt1_sm + b_t;

    const BinType* target_base = bin_arrs + (int64_t)target_var * TK;
    const BinType* source_base = bin_arrs + (int64_t)source_var * TK;

    // Observed TE value for this pair (read once). Matrix convention:
    //   M[i, j] = TE(i -> j)   → source along rows, target along columns.
    // So this pair's slot is [source_var, target_var].
    const int64_t pair_slot = (int64_t)source_var * n_vars + target_var;
    float te_obs = observed_te[pair_slot];
    const float te_upper = upper_te[pair_slot];

    // Cover length of the "head" region the permutation touches.
    const int head_len = n_blocks * block_length;

    // Thread-0 registers: surrogate accumulators. The two sums are double and continue from the values
    // of the caller, so that a pair adds its surrogate values one after the other over all launches, as
    // the loop path adds them.
    double  loc_sum    = (tid == 0) ? sum_te[pair_slot] : 0.0;
    double  loc_sum_sq = (tid == 0) ? sum_sq_te[pair_slot] : 0.0;
    int32_t loc_count  = 0;
    int32_t loc_count_upper = 0;
    const int64_t n_slots = (int64_t)n_vars * n_vars;
    float loc_minimum = (tid == 0) ? extremes[pair_slot] : 0.0f;
    float loc_maximum = (tid == 0) ? extremes[n_slots + pair_slot] : 0.0f;

    for (int k = 0; k < n_surrogates; ++k) {
        // Per-surrogate base pointers into block_perm: each variable owns its
        // own block permutation (identical semantics to the existing
        // _block_shuffle_gpu / _random_shuffle_gpu Python paths).
        //   the target is read unshifted (xt1v / xtv)
        //   block_perm[k, source_var, :]  — drives ``ytv``
        const int32_t* perm_src = block_perm
            + ((int64_t)k * n_vars + (int64_t)source_var) * n_blocks;

        // ── Phase 0: clear cnt3 ───────────────────────────────────────────
        for (int b = tid; b < b_t2_s; b += BLOCK)
            cnt3[b] = 0;
        __syncthreads();

        // ── Phase 1: build histogram with the unshifted target and PERMUTED source reads ──
        if (K == 1) {
            for (int i = tid; i < L; i += BLOCK) {
                // tau + i indirection (target "next" sample). tau + i may fall
                // into the head or the tail depending on block alignment.
                // The target is read at its own time points (only the source is shifted).
                const int xt1_t = tau + i;
                const int xt_t = i;
                int y_t;
                if (i < head_len) {
                    int bi = i / block_length;
                    int of = i - bi * block_length;
                    y_t  = perm_src[bi] * block_length + of;
                } else {
                    y_t  = i;
                }

                int xt1v = (int)__ldg(&target_base[xt1_t]);
                int xtv  = (int)__ldg(&target_base[xt_t]);
                int ytv  = (int)__ldg(&source_base[y_t]);
                atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
            }
        } else {
            for (int i = tid; i < N; i += BLOCK) {
                int t = i / K, c = i % K;

                // The target is read at its own time points (only the source is shifted).
                const int xt1_t = tau + t;
                const int xt_t = t;
                int y_t;
                if (t < head_len) {
                    int bi = t / block_length;
                    int of = t - bi * block_length;
                    y_t  = perm_src[bi] * block_length + of;
                } else {
                    y_t  = t;
                }

                int xt1v = (int)__ldg(&target_base[xt1_t * K + c]);
                int xtv  = (int)__ldg(&target_base[xt_t  * K + c]);
                int ytv  = (int)__ldg(&source_base[y_t   * K + c]);
                atomicAdd(&cnt3[xt1v * b_t * b_s + xtv * b_s + ytv], 1);
            }
        }
        __syncthreads();

        // ── Phase 2: marginals — copy verbatim from pair-free Adaptive-SMEM
        // cnt1[j] = Σ_{i,k} cnt3[i, j, k]
        for (int j = tid; j < b_t; j += BLOCK) {
            int s = 0;
            for (int i = 0; i < b_t; i++)
                for (int kk = 0; kk < b_s; kk++)
                    s += cnt3[i * b_t * b_s + j * b_s + kk];
            cnt1_sm[j] = (float)s;
        }
        // cnt2a[i, j] = Σ_k cnt3[i, j, k]
        for (int t = tid; t < b_t2; t += BLOCK) {
            int i = t / b_t, j = t % b_t;
            int s = 0;
            for (int kk = 0; kk < b_s; kk++)
                s += cnt3[i * b_t * b_s + j * b_s + kk];
            cnt2a[t] = (float)s;
        }
        // cnt2b[j, k] = Σ_i cnt3[i, j, k]
        for (int t = tid; t < b_tb_s; t += BLOCK) {
            int j = t / b_s, kk = t % b_s;
            int s = 0;
            for (int i = 0; i < b_t; i++)
                s += cnt3[i * b_t * b_s + j * b_s + kk];
            cnt2b[t] = (float)s;
        }
        __syncthreads();

        // ── Phase 3: TE formula — copy verbatim
        float te_local = 0.0f;
        for (int b = tid; b < b_t2_s; b += BLOCK) {
            int i  = b / (b_t * b_s);
            int jk = b % (b_t * b_s);
            int j  = jk / b_s;
            int kk = jk % b_s;

            float c3  = (float)cnt3[b];
            float c2a = cnt2a[i * b_t + j];
            float c2b = cnt2b[j * b_s + kk];
            float c1  = cnt1_sm[j];
            float denom = c2a * c2b;

            if (c3 > 0.0f && denom > 0.0f)
                te_local += c3 * log2f(c3 * c1 / denom);
        }

        // ── Phase 4: warp + block reduction
        te_local = warp_reduce_sum_adaptive_surr(te_local);
        if (tid % 32 == 0)
            warp_buf[tid / 32] = te_local;
        __syncthreads();

        te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
        te_local = warp_reduce_sum_adaptive_surr(te_local);

        // Thread 0 updates accumulators (same normalization as base kernel:
        // divide by N = L * K).
        if (tid == 0) {
            float te_k = te_local / (float)N;
            // A plug-in TE is not negative: a value below 0 is float rounding and counts as 0, as in the TE
            // kernels whose values the loop path reads.
            te_k = te_k > 0.0f ? te_k : 0.0f;
            // Separate rounded operations (no fused multiply-add), as the loop path computes them.
            const double te_k_wide = (double)te_k;
            loc_sum    = __dadd_rn(loc_sum, te_k_wide);
            loc_sum_sq = __dadd_rn(loc_sum_sq, __dmul_rn(te_k_wide, te_k_wide));
            if (te_k >= te_obs) loc_count += 1;
            if (te_k >= te_upper) loc_count_upper += 1;
            loc_minimum = fminf(loc_minimum, te_k);
            loc_maximum = fmaxf(loc_maximum, te_k);
        }

        // Ensure all threads complete Phase 4 before the next iteration
        // overwrites cnt3/cnt2a/cnt2b/cnt1_sm/warp_buf.
        __syncthreads();
    }

    if (tid == 0) {
        sum_te   [pair_slot] = loc_sum;
        sum_sq_te[pair_slot] = loc_sum_sq;
        count_ge [pair_slot] = loc_count;
        count_upper[pair_slot] = loc_count_upper;
        extremes[pair_slot] = loc_minimum;
        extremes[n_slots + pair_slot] = loc_maximum;
    }
}


// ── Opt-in shared memory query ────────────────────────────────────────────────
// The opt-in shared memory of the CUDA device `device` (the current device when it is negative), read without
// making that device current.
int64_t get_smem_optin(int64_t device) {
    int dev = static_cast<int>(device), val = 0;
    if (device < 0) cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return (int64_t)val;
}

// ── Dtype dispatch helper ─────────────────────────────────────────────────────
template<typename BinType>
void _launch_adaptive_smem_surrogate_test(
    torch::Tensor& bin_arrs,
    torch::Tensor& n_per_var,
    torch::Tensor& block_perm,
    torch::Tensor& observed_te,
    torch::Tensor& sum_te,
    torch::Tensor& sum_sq_te,
    torch::Tensor& count_ge,
    torch::Tensor& upper_te,
    torch::Tensor& count_upper,
    torch::Tensor& extremes,
    int T, int K, int tau, int L,
    int block_length, int n_blocks,
    int n_surrogates, int n_vars,
    int64_t pair_offset, int64_t n_pairs_local,
    int block_size, size_t smem
) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        adaptive_smem_surrogate_test_kernel<BinType>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)smem
    );
    TORCH_CHECK(attr_err == cudaSuccess,
        "cudaFuncSetAttribute for adaptive_smem_surrogate_test_kernel failed: ",
        cudaGetErrorString(attr_err));
    adaptive_smem_surrogate_test_kernel<BinType><<<(int)n_pairs_local, block_size, smem, c10::cuda::getCurrentCUDAStream()>>>(
        bin_arrs.data_ptr<BinType>(),
        n_per_var.data_ptr<int32_t>(),
        block_perm.data_ptr<int32_t>(),
        observed_te.data_ptr<float>(),
        sum_te.data_ptr<double>(),
        sum_sq_te.data_ptr<double>(),
        count_ge.data_ptr<int32_t>(),
        upper_te.data_ptr<float>(),
        count_upper.data_ptr<int32_t>(),
        extremes.data_ptr<float>(),
        T, K, tau, L,
        block_length, n_blocks,
        n_surrogates, n_vars, pair_offset
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ── Python-facing launcher ────────────────────────────────────────────────────
void adaptive_smem_surrogate_test_launch(
    torch::Tensor bin_arrs,      // (n_vars, T, K) int{8,16,32} CUDA
    torch::Tensor n_per_var,     // (n_vars,) int32 CUDA
    torch::Tensor block_perm,    // (n_surrogates, n_vars, n_blocks) int32 CUDA
    torch::Tensor observed_te,   // (n_vars, n_vars) float32 CUDA
    torch::Tensor sum_te,        // (n_vars, n_vars) float64 CUDA, continued
    torch::Tensor sum_sq_te,     // (n_vars, n_vars) float64 CUDA, continued
    torch::Tensor count_ge,      // (n_vars, n_vars) int32 CUDA, pre-zeroed
    torch::Tensor upper_te,      // (n_vars, n_vars) float32 CUDA: the upper end of the tie band
    torch::Tensor count_upper,   // (n_vars, n_vars) int32 CUDA, written
    torch::Tensor extremes,      // (2, n_vars, n_vars) float32 CUDA: minimum and maximum, continued
    int T, int K, int tau,
    int block_length, int n_surrogates,
    int block_size,
    int smem_bytes,              // max SMEM for this pair range (pre-computed Python side)
    int n_vars,
    int64_t pair_offset,
    int64_t n_pairs_local
) {
    TORCH_CHECK(n_pairs_local <= (int64_t)INT_MAX,
        "n_pairs_local (", n_pairs_local, ") exceeds INT_MAX grid limit; "
        "use multi-GPU or call with smaller chunks");
    // Device & contiguity
    TORCH_CHECK(bin_arrs.is_cuda() && n_per_var.is_cuda() &&
                block_perm.is_cuda() && observed_te.is_cuda() &&
                sum_te.is_cuda() && sum_sq_te.is_cuda() && count_ge.is_cuda(),
        "all tensors must be on CUDA");
    auto dev = bin_arrs.device();
    // the kernel runs on the device of the bins (and of every other tensor), whatever device is current
    const c10::cuda::CUDAGuard device_guard(dev);
    TORCH_CHECK(n_per_var.device() == dev && block_perm.device() == dev &&
                observed_te.device() == dev && sum_te.device() == dev &&
                sum_sq_te.device() == dev && count_ge.device() == dev,
        "all tensors must be on the same CUDA device as bin_arrs");
    TORCH_CHECK(bin_arrs.is_contiguous() && n_per_var.is_contiguous() &&
                block_perm.is_contiguous() && observed_te.is_contiguous() &&
                sum_te.is_contiguous() && sum_sq_te.is_contiguous() &&
                count_ge.is_contiguous(),
        "all tensors must be contiguous");
    // Rank & shape
    TORCH_CHECK(bin_arrs.dim() == 3,
        "bin_arrs must have shape (n_vars, T, K)");
    TORCH_CHECK(n_per_var.dim() == 1 && n_per_var.size(0) == n_vars,
        "n_per_var must have shape (n_vars,)");
    TORCH_CHECK(block_perm.dim() == 3,
        "block_perm must have shape (n_surrogates, n_vars, n_blocks)");
    TORCH_CHECK(observed_te.dim() == 2 && observed_te.size(0) == n_vars &&
                observed_te.size(1) == n_vars,
        "observed_te must have shape (n_vars, n_vars)");
    TORCH_CHECK(sum_te.dim() == 2 && sum_te.size(0) == n_vars &&
                sum_te.size(1) == n_vars,
        "sum_te must have shape (n_vars, n_vars)");
    TORCH_CHECK(sum_sq_te.dim() == 2 && sum_sq_te.size(0) == n_vars &&
                sum_sq_te.size(1) == n_vars,
        "sum_sq_te must have shape (n_vars, n_vars)");
    TORCH_CHECK(count_ge.dim() == 2 && count_ge.size(0) == n_vars &&
                count_ge.size(1) == n_vars,
        "count_ge must have shape (n_vars, n_vars)");
    // Dtypes
    TORCH_CHECK(n_per_var.scalar_type() == torch::kInt32,
        "n_per_var must be int32");
    TORCH_CHECK(block_perm.scalar_type() == torch::kInt32,
        "block_perm must be int32");
    TORCH_CHECK(observed_te.scalar_type() == torch::kFloat32,
        "observed_te must be float32");
    TORCH_CHECK(sum_te.scalar_type() == torch::kFloat64,
        "sum_te must be float64");
    TORCH_CHECK(sum_sq_te.scalar_type() == torch::kFloat64,
        "sum_sq_te must be float64");
    TORCH_CHECK(count_ge.scalar_type() == torch::kInt32,
        "count_ge must be int32");

    TORCH_CHECK(upper_te.is_cuda() && count_upper.is_cuda() && extremes.is_cuda() &&
                upper_te.device() == dev && count_upper.device() == dev && extremes.device() == dev &&
                upper_te.is_contiguous() && count_upper.is_contiguous() && extremes.is_contiguous(),
        "upper_te, count_upper and extremes must be contiguous CUDA tensors on the device of bin_arrs");
    TORCH_CHECK(upper_te.dim() == 2 && upper_te.size(0) == n_vars && upper_te.size(1) == n_vars &&
                upper_te.scalar_type() == torch::kFloat32,
        "upper_te must be float32 with shape (n_vars, n_vars)");
    TORCH_CHECK(count_upper.dim() == 2 && count_upper.size(0) == n_vars && count_upper.size(1) == n_vars &&
                count_upper.scalar_type() == torch::kInt32,
        "count_upper must be int32 with shape (n_vars, n_vars)");
    TORCH_CHECK(extremes.dim() == 3 && extremes.size(0) == 2 && extremes.size(1) == n_vars &&
                extremes.size(2) == n_vars && extremes.scalar_type() == torch::kFloat32,
        "extremes must be float32 with shape (2, n_vars, n_vars)");
    const int n_blocks = (int)block_perm.size(2);
    int L     = T - tau;
    size_t smem = (size_t)smem_bytes;

    auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        _launch_adaptive_smem_surrogate_test<int8_t>(
            bin_arrs, n_per_var, block_perm, observed_te,
            sum_te, sum_sq_te, count_ge, upper_te, count_upper, extremes,
            T, K, tau, L, block_length, n_blocks,
            n_surrogates, n_vars, pair_offset, n_pairs_local,
            block_size, smem);
    } else if (dtype == torch::kInt16) {
        _launch_adaptive_smem_surrogate_test<int16_t>(
            bin_arrs, n_per_var, block_perm, observed_te,
            sum_te, sum_sq_te, count_ge, upper_te, count_upper, extremes,
            T, K, tau, L, block_length, n_blocks,
            n_surrogates, n_vars, pair_offset, n_pairs_local,
            block_size, smem);
    } else {
        _launch_adaptive_smem_surrogate_test<int32_t>(
            bin_arrs, n_per_var, block_perm, observed_te,
            sum_te, sum_sq_te, count_ge, upper_te, count_upper, extremes,
            T, K, tau, L, block_length, n_blocks,
            n_surrogates, n_vars, pair_offset, n_pairs_local,
            block_size, smem);
    }
}

TENEX_KERNEL_CODE_MODULE(adaptive_smem_surrogate_test_kernel<uint8_t>);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("adaptive_smem_surrogate_test_launch", &adaptive_smem_surrogate_test_launch,
          "Fused Adaptive-SMEM surrogate-test kernel (per-pair accumulators on GPU)");
    m.def("get_smem_optin", &get_smem_optin, pybind11::arg("device") = -1,
          "Max configurable dynamic shared memory per block (opt-in) of a CUDA device (default: the current one)");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
