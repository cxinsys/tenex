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
__device__ __forceinline__ float warp_reduce_sum_surr(float v) {
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v,  8);
    v += __shfl_down_sync(0xffffffff, v,  4);
    v += __shfl_down_sync(0xffffffff, v,  2);
    v += __shfl_down_sync(0xffffffff, v,  1);
    return v;
}

// ── Fused surrogate-test kernel ──────────────────────────────────────────────
//
// Grid : (n_pairs_local,)   — one block per (target, source) variable pair.
// Block: (BLOCK,)            — same sizing as te_smem_kernel_pairfree.
//
// For each pair (target_var, source_var) this block iterates over
// ``n_surrogates`` block-shuffled copies of the source variable, computes
// the TE formula fully inside shared memory, and accumulates
//   sum_te[i,j]    = Σ_k te_k
//   sum_sq_te[i,j] = Σ_k te_k²
//   count_ge[i,j]  = #{k : te_k >= te_obs}
//   count_upper[i,j] = #{k : te_k >= upper_te[i,j]}
//   extremes[0][i,j] = min_k te_k, extremes[1][i,j] = max_k te_k
// entirely on the GPU (count_upper and the tie band of the Monte Carlo p-value, the extremes for the test of
// no spread). The two sums are double and continue from the values
// the caller passes in (zeros before the first launch), and count_ge is
// written; because one block uniquely owns each (i,j) slot no atomics are
// required for the final write.
//
// Shared memory layout mirrors the pair-free Full-SMEM kernel exactly:
//   [0             .. B3*4)               : int32  cnt3[B3]
//   [B3*4          .. B3*4 + B2*4)        : float  cnt2a[B2]
//   [B3*4 + B2*4   .. B3*4 + 2*B2*4)      : float  cnt2b[B2]
//   [...           .. + B*4)              : float  cnt1_sm[B]
//   [...           .. + WARPS*4)          : float  warp_buf[WARPS]
//
template<typename BinType>
__global__ void full_smem_surrogate_test_kernel(
    const BinType*  __restrict__ bin_arrs,      // (n_vars * T * K,) row-major
    const int32_t*  __restrict__ block_perm,    // (n_surrogates, n_vars, n_blocks)
    const float*    __restrict__ observed_te,   // (n_vars * n_vars,) row-major
    double*         __restrict__ sum_te,        // (n_vars * n_vars,) inout
    double*         __restrict__ sum_sq_te,     // (n_vars * n_vars,) inout
    int32_t*        __restrict__ count_ge,      // (n_vars * n_vars,) inout
    const float*    __restrict__ upper_te,      // (n_vars * n_vars,) row-major
    int32_t*        __restrict__ count_upper,   // (n_vars * n_vars,) out
    float*          __restrict__ extremes,      // (2, n_vars * n_vars) inout: minimum, maximum
    int T, int K, int tau, int L,
    int B, int B2, int B3,
    int block_length, int n_blocks,
    int n_surrogates, int n_vars,
    int64_t pair_offset
) {
    extern __shared__ char smem[];

    int32_t* cnt3     = (int32_t*)smem;
    float*   cnt2a    = (float*)(cnt3 + B3);
    float*   cnt2b    = cnt2a + B2;
    float*   cnt1_sm  = cnt2b + B2;
    float*   warp_buf = cnt1_sm + B;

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

    const BinType* target_base = bin_arrs + (int64_t)target_var * TK;
    const BinType* source_base = bin_arrs + (int64_t)source_var * TK;

    // Observed TE value for this pair (read once). The surrogate-test
    // accumulators follow the matrix convention ``M[i, j] = TE(i -> j)``
    // used throughout TENEX (see ``_pairfree_to_matrix`` /
    // ``_assemble_result_pairfree``): source along rows, target along
    // columns. So for this pair (target_var, source_var) the slot is
    // ``[source_var, target_var]``.
    const int64_t pair_slot = (int64_t)source_var * n_vars + target_var;
    float te_obs = observed_te[pair_slot];
    const float te_upper = upper_te[pair_slot];

    // Cover length of the "head" region that the permutation touches.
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
        // Per-surrogate base pointers into block_perm: each variable owns
        // its own block permutation (identical semantics to the existing
        // _block_shuffle_gpu / _random_shuffle_gpu Python paths, which
        // shuffle every variable's time axis independently before calling
        // the pair-free kernel).
        //   the target is read unshifted (xt1v / xtv)
        //   block_perm[k, source_var, :]   — drives ``ytv``
        const int32_t* perm_src = block_perm
            + ((int64_t)k * n_vars + (int64_t)source_var) * n_blocks;

        // ── Phase 0: clear cnt3 ───────────────────────────────────────────
        for (int b = tid; b < B3; b += BLOCK)
            cnt3[b] = 0;
        __syncthreads();

        // ── Phase 1: build histogram with the unshifted target and PERMUTED source reads ──
        // The original pair-free kernel reads from ``bin_shuf`` at time
        // indices ``i`` / ``tau + i``; the fused kernel reproduces those
        // reads by indirecting through the per-variable block permutation.
        if (K == 1) {
            for (int i = tid; i < L; i += BLOCK) {
                // tau + i indirection (target "next" sample). tau + i may fall
                // in the head or tail depending on block alignment.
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
                atomicAdd(&cnt3[xt1v * B2 + xtv * B + ytv], 1);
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
                atomicAdd(&cnt3[xt1v * B2 + xtv * B + ytv], 1);
            }
        }
        __syncthreads();

        // ── Phase 2: marginals ───────────────────────────────────────────
        for (int j = tid; j < B; j += BLOCK) {
            int s = 0;
            for (int i = 0; i < B; i++)
                for (int kk = 0; kk < B; kk++)
                    s += cnt3[i * B2 + j * B + kk];
            cnt1_sm[j] = (float)s;
        }
        for (int t = tid; t < B2; t += BLOCK) {
            int i = t / B, j = t % B;
            int s = 0;
            for (int kk = 0; kk < B; kk++)
                s += cnt3[i * B2 + j * B + kk];
            cnt2a[t] = (float)s;
        }
        for (int t = tid; t < B2; t += BLOCK) {
            int j = t / B, kk = t % B;
            int s = 0;
            for (int i = 0; i < B; i++)
                s += cnt3[i * B2 + j * B + kk];
            cnt2b[t] = (float)s;
        }
        __syncthreads();

        // ── Phase 3: TE formula ──────────────────────────────────────────
        float te_local = 0.0f;
        for (int b = tid; b < B3; b += BLOCK) {
            int i = b / B2;
            int j = (b % B2) / B;
            int kk = b % B;

            float c3  = (float)cnt3[b];
            float c2a = cnt2a[i * B + j];
            float c2b = cnt2b[j * B + kk];
            float c1  = cnt1_sm[j];
            float denom = c2a * c2b;

            if (c3 > 0.0f && denom > 0.0f)
                te_local += c3 * log2f(c3 * c1 / denom);
        }

        // ── Phase 4: warp + block reduction ──────────────────────────────
        te_local = warp_reduce_sum_surr(te_local);
        if (tid % 32 == 0)
            warp_buf[tid / 32] = te_local;
        __syncthreads();

        te_local = (tid < WARPS) ? warp_buf[tid] : 0.0f;
        te_local = warp_reduce_sum_surr(te_local);

        // Thread 0 updates accumulators.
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
void _launch_full_smem_surrogate_test(
    torch::Tensor& bin_arrs,
    torch::Tensor& block_perm,
    torch::Tensor& observed_te,
    torch::Tensor& sum_te,
    torch::Tensor& sum_sq_te,
    torch::Tensor& count_ge,
    torch::Tensor& upper_te,
    torch::Tensor& count_upper,
    torch::Tensor& extremes,
    int T, int K, int tau, int L,
    int B, int B2, int B3,
    int block_length, int n_blocks,
    int n_surrogates, int n_vars,
    int64_t pair_offset, int64_t n_pairs_local,
    int block_size, size_t smem
) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        full_smem_surrogate_test_kernel<BinType>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)smem
    );
    TORCH_CHECK(attr_err == cudaSuccess,
        "cudaFuncSetAttribute for full_smem_surrogate_test_kernel failed: ",
        cudaGetErrorString(attr_err));
    full_smem_surrogate_test_kernel<BinType><<<(int)n_pairs_local, block_size, smem, c10::cuda::getCurrentCUDAStream()>>>(
        bin_arrs.data_ptr<BinType>(),
        block_perm.data_ptr<int32_t>(),
        observed_te.data_ptr<float>(),
        sum_te.data_ptr<double>(),
        sum_sq_te.data_ptr<double>(),
        count_ge.data_ptr<int32_t>(),
        upper_te.data_ptr<float>(),
        count_upper.data_ptr<int32_t>(),
        extremes.data_ptr<float>(),
        T, K, tau, L, B, B2, B3,
        block_length, n_blocks,
        n_surrogates, n_vars, pair_offset
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ── Python-facing launcher ────────────────────────────────────────────────────
void full_smem_surrogate_test_launch(
    torch::Tensor bin_arrs,      // (n_vars, T, K) int{8,16,32} CUDA
    torch::Tensor block_perm,    // (n_surrogates, n_vars, n_blocks) int32 CUDA
    torch::Tensor observed_te,   // (n_vars, n_vars) float32 CUDA
    torch::Tensor sum_te,        // (n_vars, n_vars) float64 CUDA, continued
    torch::Tensor sum_sq_te,     // (n_vars, n_vars) float64 CUDA, continued
    torch::Tensor count_ge,      // (n_vars, n_vars) int32 CUDA, pre-zeroed
    torch::Tensor upper_te,      // (n_vars, n_vars) float32 CUDA: the upper end of the tie band
    torch::Tensor count_upper,   // (n_vars, n_vars) int32 CUDA, written
    torch::Tensor extremes,      // (2, n_vars, n_vars) float32 CUDA: minimum and maximum, continued
    int T, int K, int tau,
    int B, int B2, int B3,
    int block_length, int n_surrogates,
    int block_size,
    int n_vars,
    int64_t pair_offset,
    int64_t n_pairs_local
) {
    TORCH_CHECK(n_pairs_local <= (int64_t)INT_MAX,
        "n_pairs_local (", n_pairs_local, ") exceeds INT_MAX grid limit; "
        "use multi-GPU or call with smaller chunks");
    // Device & contiguity — all tensors must live on the same CUDA device
    // and be contiguous (the kernel assumes row-major stride arithmetic).
    TORCH_CHECK(bin_arrs.is_cuda() && block_perm.is_cuda() &&
                observed_te.is_cuda() && sum_te.is_cuda() &&
                sum_sq_te.is_cuda() && count_ge.is_cuda(),
        "all tensors must be on CUDA");
    auto dev = bin_arrs.device();
    // the kernel runs on the device of the bins (and of every other tensor), whatever device is current
    const c10::cuda::CUDAGuard device_guard(dev);
    TORCH_CHECK(block_perm.device() == dev && observed_te.device() == dev &&
                sum_te.device() == dev && sum_sq_te.device() == dev &&
                count_ge.device() == dev,
        "all tensors must be on the same CUDA device as bin_arrs");
    TORCH_CHECK(bin_arrs.is_contiguous() && block_perm.is_contiguous() &&
                observed_te.is_contiguous() && sum_te.is_contiguous() &&
                sum_sq_te.is_contiguous() && count_ge.is_contiguous(),
        "all tensors must be contiguous");
    // Rank checks
    TORCH_CHECK(bin_arrs.dim() == 3,
        "bin_arrs must have shape (n_vars, T, K)");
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
    int warps = block_size / 32;
    size_t smem = (size_t)B3 * 4
                + (size_t)B2 * 4 * 2
                + (size_t)B  * 4
                + (size_t)warps * 4;

    auto dtype = bin_arrs.scalar_type();
    if (dtype == torch::kInt8) {
        _launch_full_smem_surrogate_test<int8_t>(
            bin_arrs, block_perm, observed_te,
            sum_te, sum_sq_te, count_ge, upper_te, count_upper, extremes,
            T, K, tau, L, B, B2, B3,
            block_length, n_blocks,
            n_surrogates, n_vars, pair_offset, n_pairs_local,
            block_size, smem);
    } else if (dtype == torch::kInt16) {
        _launch_full_smem_surrogate_test<int16_t>(
            bin_arrs, block_perm, observed_te,
            sum_te, sum_sq_te, count_ge, upper_te, count_upper, extremes,
            T, K, tau, L, B, B2, B3,
            block_length, n_blocks,
            n_surrogates, n_vars, pair_offset, n_pairs_local,
            block_size, smem);
    } else {
        _launch_full_smem_surrogate_test<int32_t>(
            bin_arrs, block_perm, observed_te,
            sum_te, sum_sq_te, count_ge, upper_te, count_upper, extremes,
            T, K, tau, L, B, B2, B3,
            block_length, n_blocks,
            n_surrogates, n_vars, pair_offset, n_pairs_local,
            block_size, smem);
    }
}

TENEX_KERNEL_CODE_MODULE(full_smem_surrogate_test_kernel<uint8_t>);   // (the module of this file, for the preload of its code, kernel_code.h)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("full_smem_surrogate_test_launch", &full_smem_surrogate_test_launch,
          "Fused Full-SMEM surrogate-test kernel (per-pair accumulators on GPU)");
    m.def("get_smem_optin", &get_smem_optin, pybind11::arg("device") = -1,
          "Max configurable dynamic shared memory per block (opt-in) of a CUDA device (default: the current one)");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {});
}
