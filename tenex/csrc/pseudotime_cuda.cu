// CUDA implementation of the tenex.pseudotime operators (see pseudotime_ops.h).
//
// Kernels with a source-level reference contract evaluate its fixed IEEE-754
// operation sequence (pseudotime_common.h). Slingshot reference reductions use
// a software binary80 accumulator matching the x87 64-bit-significand contract.
// Build without --use_fast_math.
//
// Third-party notices. The CUDA twins of the DPT, PAGA and UMAP
// operators of pseudotime.cpp port the same permissively licensed sources.
// Their license texts are in THIRD_PARTY_NOTICES and under
// tenex/csrc/third_party/:
//   numba (BSD-2-Clause)         numba/            numba schedule of np.mean
//   umap-learn (BSD-3-Clause)    umap_learn/       smooth_knn, fuzzy union
//   Scanpy (BSD-3-Clause)        scanpy/           transitions, DPT
//   scikit-learn (BSD-3-Clause)  scikit_learn/     ArgKmin heaps and merge
//   SciPy (BSD-3-Clause)         scipy/            minimum spanning tree tie
//                                                  rule (PAGA)
//   NumPy (BSD-3-Clause)         numpy_reduction/  pairwise summation
//   OpenBLAS (BSD-3-Clause)      openblas/         ddot order
//   Arm Optimized Routines (MIT) arm_optimized_routines/  expf, exp

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <cusolverDn.h>

#include <algorithm>
#include <climits>
#include <limits>
#include <optional>
#include <vector>

#include "pseudotime_common.h"
#include "memory_refusal.h"
#include "pseudotime_device_memory.cuh"
#include "pseudotime_memory.h"
#include "kernel_stack.h"
#include "blas_handle_room.h"
#include "solver_handle_room.h"
#include "stage_plan_report.h"
#include "pseudotime_numpy.h"
#include "pseudotime_ops.h"
#include "trajectory_bridge.h"
#include "slingshot_ext80_cuda.cuh"

namespace tnx_pt {
namespace {

constexpr int MAX_CAND = 64;      // float32 candidates of a row (and k_heap + 1)
constexpr int CAND_BLOCK = 128;   // queries of a block in the candidate kernel
constexpr int CAND_TILE = 32;     // points of a shared-memory tile
constexpr int SCAN_THREADS = 64;  // threads of a full-scan block

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline dim3 grid1d(int64_t n, int threads) {
    return dim3(static_cast<unsigned>(std::max<int64_t>(1, ceil_div(n, threads))));
}

#define TNX_CUDA_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()

// (a workspace that the library could not allocate is a failure for memory: tnx_pt::raise_device_out_of_memory)
#define TNX_CUBLAS_CHECK(expr)                                                        \
    do {                                                                               \
        const cublasStatus_t status_ = (expr);                                          \
        if (status_ == CUBLAS_STATUS_ALLOC_FAILED) tnx_pt::raise_device_out_of_memory(#expr, 0); \
        TORCH_CHECK(status_ == CUBLAS_STATUS_SUCCESS, #expr,                            \
                    " failed with cuBLAS status ", static_cast<int>(status_));          \
    } while (false)

#define TNX_CUSOLVER_CHECK(expr)                                                       \
    do {                                                                               \
        const cusolverStatus_t status_ = (expr);                                        \
        if (status_ == CUSOLVER_STATUS_ALLOC_FAILED) tnx_pt::raise_device_out_of_memory(#expr, 0); \
        TORCH_CHECK(status_ == CUSOLVER_STATUS_SUCCESS, #expr,                          \
                    " failed with cuSOLVER status ", static_cast<int>(status_));        \
    } while (false)

template <typename T>
class RawCudaBuffer {
public:
    RawCudaBuffer() = default;
    explicit RawCudaBuffer(size_t count) { reset(count); }
    ~RawCudaBuffer() { release(); }
    RawCudaBuffer(const RawCudaBuffer&) = delete;
    RawCudaBuffer& operator=(const RawCudaBuffer&) = delete;
    RawCudaBuffer(RawCudaBuffer&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    RawCudaBuffer& operator=(RawCudaBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }
    void reset(size_t count) {
        release();
        if (count != 0) ptr_ = static_cast<T*>(tnx_pt::device_malloc(count * sizeof(T), "a pseudotime stage"));
    }
    void release() {
        if (ptr_ != nullptr) cudaFree(ptr_);
        ptr_ = nullptr;
    }
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }

private:
    T* ptr_ = nullptr;
};

class CublasGuard {
public:
    explicit CublasGuard(cudaStream_t stream) {
        // (blas_handle_room.h; the float64 products and vector routines of cuBLAS)
        TNX_CUBLAS_CHECK(tenex_code::create_blas_handle(&handle_, "a pseudotime stage", tenex_code::kBlasFloat64));
        TNX_CUBLAS_CHECK(cublasSetStream(handle_, stream));
    }
    ~CublasGuard() { if (handle_ != nullptr) tenex_code::destroy_blas_handle(handle_); }
    operator cublasHandle_t() const { return handle_; }
private:
    cublasHandle_t handle_ = nullptr;
};

class CusolverGuard {
public:
    explicit CusolverGuard(cudaStream_t stream) {
        tenex_code::require_solver_handle_room("a pseudotime stage");   // (solver_handle_room.h)
        TNX_CUSOLVER_CHECK(cusolverDnCreate(&handle_));
        tenex_code::charge_solver_handle(handle_);
        TNX_CUSOLVER_CHECK(cusolverDnSetStream(handle_, stream));
    }
    ~CusolverGuard() { if (handle_ != nullptr) tenex_code::destroy_solver_handle(handle_); }
    operator cusolverDnHandle_t() const { return handle_; }
private:
    cusolverDnHandle_t handle_ = nullptr;
};

// ---------------------------------------------------------------------------
// device primitives (CUB and plain kernels); torch tensors only hold memory
// ---------------------------------------------------------------------------

inline torch::Tensor dev_bytes(int64_t bytes, const torch::Device& dev) {
    return torch::empty({std::max<int64_t>(1, bytes)}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
}

template <typename T>
inline torch::Tensor dev_empty(int64_t n, const torch::Device& dev, torch::ScalarType st) {
    return torch::empty({std::max<int64_t>(0, n)}, torch::TensorOptions().dtype(st).device(dev));
}

template <typename T>
inline T to_host(const T* dptr, cudaStream_t st) {
    T v;
    C10_CUDA_CHECK(cudaMemcpyAsync(&v, dptr, sizeof(T), cudaMemcpyDeviceToHost, st));
    C10_CUDA_CHECK(cudaStreamSynchronize(st));
    return v;
}

template <typename T>
inline void to_device(T* dptr, const T* hptr, int64_t n, cudaStream_t st) {
    C10_CUDA_CHECK(cudaMemcpyAsync(dptr, hptr, sizeof(T) * n, cudaMemcpyHostToDevice, st));
    C10_CUDA_CHECK(cudaStreamSynchronize(st));
}

// stable radix sort of (key, value) pairs
template <typename K, typename V>
void sort_pairs(const K* kin, K* kout, const V* vin, V* vout, int64_t n, const torch::Device& dev, cudaStream_t st) {
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tmp, kin, kout, vin, vout, n, 0, sizeof(K) * 8, st));
    torch::Tensor t = dev_bytes(static_cast<int64_t>(tmp), dev);
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(t.data_ptr<uint8_t>(), tmp, kin, kout, vin, vout, n, 0,
                                                   sizeof(K) * 8, st));
}

// the workspace bytes of sort_pairs for n pairs (the size query of CUB, made before its arrays exist)
template <typename K, typename V>
size_t sort_pairs_bytes(int64_t n, cudaStream_t st) {
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tmp, static_cast<const K*>(nullptr), static_cast<K*>(nullptr),
                                                   static_cast<const V*>(nullptr), static_cast<V*>(nullptr), n, 0,
                                                   sizeof(K) * 8, st));
    return tmp;
}

// out[i] = sum(in[0..i-1])
template <typename T>
void exclusive_sum(const T* in, T* out, int64_t n, const torch::Device& dev, cudaStream_t st) {
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tmp, in, out, n, st));
    torch::Tensor t = dev_bytes(static_cast<int64_t>(tmp), dev);
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(t.data_ptr<uint8_t>(), tmp, in, out, n, st));
}

// out = in[flags != 0] (order kept); returns the count
template <typename T>
int64_t select_flagged(const T* in, const uint8_t* flags, T* out, int64_t n, const torch::Device& dev,
                       cudaStream_t st) {
    torch::Tensor cnt = dev_empty<int64_t>(1, dev, torch::kInt64);
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, tmp, in, flags, out, cnt.data_ptr<int64_t>(), n, st));
    torch::Tensor t = dev_bytes(static_cast<int64_t>(tmp), dev);
    C10_CUDA_CHECK(cub::DeviceSelect::Flagged(t.data_ptr<uint8_t>(), tmp, in, flags, out, cnt.data_ptr<int64_t>(), n,
                                              st));
    return to_host(cnt.data_ptr<int64_t>(), st);
}

// the workspace bytes of select_flagged for n values (the size query of CUB)
template <typename T>
size_t select_flagged_bytes(int64_t n, cudaStream_t st) {
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, tmp, static_cast<const T*>(nullptr),
                                              static_cast<const uint8_t*>(nullptr), static_cast<T*>(nullptr),
                                              static_cast<int64_t*>(nullptr), n, st));
    return tmp;
}

__global__ void iota_kernel(int64_t* __restrict__ out, int64_t n);

// indices i (0..n-1) with flags[i] != 0
inline torch::Tensor flagged_indices(const uint8_t* flags, int64_t n, const torch::Device& dev, cudaStream_t st) {
    torch::Tensor iota = dev_empty<int64_t>(n, dev, torch::kInt64);
    iota_kernel<<<grid1d(n, 256), 256, 0, st>>>(iota.data_ptr<int64_t>(), n);
    TNX_CUDA_CHECK();
    torch::Tensor out = dev_empty<int64_t>(n, dev, torch::kInt64);
    const int64_t m = select_flagged(iota.data_ptr<int64_t>(), flags, out.data_ptr<int64_t>(), n, dev, st);
    return out.narrow(0, 0, m);
}

template <typename T>
torch::Tensor reduce_max_device(const T* in, int64_t n, const torch::Device& dev, cudaStream_t st) {
    torch::Tensor r = dev_bytes(sizeof(T), dev);
    T* rp = reinterpret_cast<T*>(r.data_ptr<uint8_t>());
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, tmp, in, rp, n, st));
    torch::Tensor t = dev_bytes(static_cast<int64_t>(tmp), dev);
    C10_CUDA_CHECK(cub::DeviceReduce::Max(t.data_ptr<uint8_t>(), tmp, in, rp, n, st));
    return r;
}

template <typename T>
torch::Tensor reduce_min_device(const T* in, int64_t n, const torch::Device& dev, cudaStream_t st) {
    torch::Tensor r = dev_bytes(sizeof(T), dev);
    T* rp = reinterpret_cast<T*>(r.data_ptr<uint8_t>());
    size_t tmp = 0;
    C10_CUDA_CHECK(cub::DeviceReduce::Min(nullptr, tmp, in, rp, n, st));
    torch::Tensor t = dev_bytes(static_cast<int64_t>(tmp), dev);
    C10_CUDA_CHECK(cub::DeviceReduce::Min(t.data_ptr<uint8_t>(), tmp, in, rp, n, st));
    return r;
}

template <typename T>
T reduce_min(const T* in, int64_t n, const torch::Device& dev, cudaStream_t st) {
    const torch::Tensor result = reduce_min_device(in, n, dev, st);
    return to_host(reinterpret_cast<const T*>(result.data_ptr<uint8_t>()), st);
}

__global__ void iota_kernel(int64_t* __restrict__ out, int64_t n) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = i;
}

// CSR row pointer of entries sorted by key = row * n + col (or by row)
__global__ void rowptr_from_sorted_kernel(const int64_t* __restrict__ keys, int64_t m, int64_t n, int64_t scale,
                                          int64_t* __restrict__ ptr) {
    const int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (r > n) return;
    const int64_t target = r * scale;
    int64_t lo = 0, hi = m;   // first position with key >= target
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (keys[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    ptr[r] = lo;
}

// rows and columns of keys = row * n + col
__global__ void split_keys_kernel(const int64_t* __restrict__ keys, int64_t m, int64_t n, int64_t* __restrict__ cols) {
    const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (p < m) cols[p] = keys[p] - (keys[p] / n) * n;
}

// row index of every entry of a CSR matrix
__global__ void csr_rows_kernel(const int64_t* __restrict__ indptr, int64_t n, int64_t* __restrict__ rows) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    for (int64_t e = indptr[i]; e < indptr[i + 1]; ++e) rows[e] = i;
}

template <typename T>
__global__ void gather_kernel(const T* __restrict__ in, const int64_t* __restrict__ idx, int64_t m, T* __restrict__ out) {
    const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (p < m) out[p] = in[idx[p]];
}

template <typename T>
__global__ void nonzero_flag_kernel(const T* __restrict__ v, int64_t m, uint8_t* __restrict__ flags) {
    const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (p < m) flags[p] = v[p] != T(0) ? 1 : 0;
}

__global__ void eq_flag_kernel(const int8_t* __restrict__ v, int64_t m, int8_t value, uint8_t* __restrict__ flags) {
    const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (p < m) flags[p] = v[p] == value ? 1 : 0;
}

// a CSR matrix without its zero entries (the order of the rest is kept)
template <typename T>
void drop_zeros(torch::Tensor& indptr, torch::Tensor& indices, torch::Tensor& data, int64_t n,
                const torch::Device& dev, cudaStream_t st) {
    const int64_t m = data.numel();
    torch::Tensor flags = dev_empty<uint8_t>(m, dev, torch::kUInt8);
    nonzero_flag_kernel<T><<<grid1d(m, 256), 256, 0, st>>>(data.data_ptr<T>(), m, flags.data_ptr<uint8_t>());
    TNX_CUDA_CHECK();
    torch::Tensor rows = dev_empty<int64_t>(m, dev, torch::kInt64);
    csr_rows_kernel<<<grid1d(n, 256), 256, 0, st>>>(indptr.data_ptr<int64_t>(), n, rows.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    torch::Tensor r2 = dev_empty<int64_t>(m, dev, torch::kInt64);
    torch::Tensor c2 = dev_empty<int64_t>(m, dev, torch::kInt64);
    torch::Tensor d2 = torch::empty({m}, data.options());
    const int64_t k = select_flagged(rows.data_ptr<int64_t>(), flags.data_ptr<uint8_t>(), r2.data_ptr<int64_t>(), m,
                                     dev, st);
    if (k == m) return;
    // (each later step refused before it allocates when the device cannot hold it beside the arrays above)
    const auto require = [&](const std::vector<int64_t>& blocks, const char* step) {
        memory::require_blocks_room("the CSR matrix without its zero entries", blocks, dev.index(),
                                    std::string(" for ") + step + " of its " + std::to_string(m) + " stored values");
    };
    require({8, static_cast<int64_t>(std::max<size_t>(1, select_flagged_bytes<int64_t>(m, st)))},
            "the selection of the columns");
    select_flagged(indices.data_ptr<int64_t>(), flags.data_ptr<uint8_t>(), c2.data_ptr<int64_t>(), m, dev, st);
    require({8, static_cast<int64_t>(std::max<size_t>(1, select_flagged_bytes<T>(m, st)))},
            "the selection of the values");
    select_flagged(data.data_ptr<T>(), flags.data_ptr<uint8_t>(), d2.data_ptr<T>(), m, dev, st);
    require({8 * (n + 1)}, "the row pointers");
    torch::Tensor ptr = dev_empty<int64_t>(n + 1, dev, torch::kInt64);
    rowptr_from_sorted_kernel<<<grid1d(n + 1, 256), 256, 0, st>>>(r2.data_ptr<int64_t>(), k, n, 1,
                                                                   ptr.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    indptr = ptr;
    indices = c2.narrow(0, 0, k);
    data = d2.narrow(0, 0, k);
}

// ---------------------------------------------------------------------------
// squared row norms (OpenBLAS ddot)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void row_norms_kernel(const T* __restrict__ X, int64_t n, int64_t d, int kernel,
                                 double* __restrict__ xx) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) xx[i] = ddot_self(X + i * d, d, kernel & 1, kernel >> 1);
}

// ---------------------------------------------------------------------------
// float32 candidates: the n_cand nearest points of every row by a direct
// float32 distance, ranked by (distance, index)
// ---------------------------------------------------------------------------

template <typename T, int DPAD>
__global__ void __launch_bounds__(CAND_BLOCK)
knn_candidates_kernel(const T* __restrict__ X, int64_t n, int64_t d, int m,
                      float* __restrict__ cand_d, int* __restrict__ cand_i) {
    __shared__ __align__(16) float tile[CAND_TILE * DPAD];
    const int64_t q = blockIdx.x * static_cast<int64_t>(CAND_BLOCK) + threadIdx.x;
    float qv[DPAD];
#pragma unroll
    for (int f = 0; f < DPAD; ++f)
        qv[f] = (q < n && f < d) ? static_cast<float>(X[q * d + f]) : 0.0f;
    float bd[MAX_CAND];
    int bi[MAX_CAND];
    for (int s = 0; s < m; ++s) {
        bd[s] = f_inf();
        bi[s] = INT_MAX;
    }
    float worst = f_inf();
    for (int64_t c0 = 0; c0 < n; c0 += CAND_TILE) {
        __syncthreads();
        for (int e = threadIdx.x; e < CAND_TILE * DPAD; e += CAND_BLOCK) {
            const int r = e / DPAD;
            const int f = e - r * DPAD;
            const int64_t c = c0 + r;
            tile[e] = (c < n && f < d) ? static_cast<float>(X[c * d + f]) : 0.0f;
        }
        __syncthreads();
        if (q < n) {
            const int cmax = static_cast<int>(min(static_cast<int64_t>(CAND_TILE), n - c0));
            for (int r = 0; r < cmax; ++r) {
                const float4* t4 = reinterpret_cast<const float4*>(tile + r * DPAD);
                float acc = 0.0f;
#pragma unroll
                for (int f4 = 0; f4 < DPAD / 4; ++f4) {
                    const float4 v = t4[f4];
                    float e0 = qv[4 * f4 + 0] - v.x;
                    acc = fmaf(e0, e0, acc);
                    e0 = qv[4 * f4 + 1] - v.y;
                    acc = fmaf(e0, e0, acc);
                    e0 = qv[4 * f4 + 2] - v.z;
                    acc = fmaf(e0, e0, acc);
                    e0 = qv[4 * f4 + 3] - v.w;
                    acc = fmaf(e0, e0, acc);
                }
                // points arrive in increasing index, so a strict comparison
                // keeps the smaller index among equal distances
                if (acc < worst) {
                    int pos = m - 1;
                    while (pos > 0 && bd[pos - 1] > acc) {
                        bd[pos] = bd[pos - 1];
                        bi[pos] = bi[pos - 1];
                        --pos;
                    }
                    bd[pos] = acc;
                    bi[pos] = static_cast<int>(c0 + r);
                    worst = bd[m - 1];
                }
            }
        }
    }
    if (q < n) {
        for (int s = 0; s < m; ++s) {
            cand_d[q * m + s] = bd[s];
            cand_i[q * m + s] = bi[s];
        }
    }
}

// ---------------------------------------------------------------------------
// exact rescoring of the candidates, certification and tie detection
// flag: 0 resolved, 1 needs a full scan, 2 needs the heap emulation
// ---------------------------------------------------------------------------

template <typename T>
__global__ void knn_rescore_kernel(const T* __restrict__ X, const double* __restrict__ xx, int64_t n,
                                   int64_t d, int m, int kk, int metric, const float* __restrict__ cand_d,
                                   const int* __restrict__ cand_i, double rel32, double conv, double rel64,
                                   double abs_coef, const double* __restrict__ max_norm, double* __restrict__ out_d2,
                                   int64_t* __restrict__ out_idx, int8_t* __restrict__ flag, SkGemmLayout layout) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    // Float32 candidate distances can overflow even for finite inputs whose
    // float64 distances are representable. Reject an incomplete candidate
    // list before dereferencing any candidate index, and rescan on the GPU.
    for (int s = 0; s < m; ++s) {
        const int64_t j = cand_i[i * m + s];
        if (j < 0 || j >= n) { flag[i] = 1; return; }
    }
    const double xx_max = *max_norm;
    double v[MAX_CAND];
    int64_t ix[MAX_CAND];
    const T* xi = X + i * d;
    for (int s = 0; s < m; ++s) {
        const int64_t j = cand_i[i * m + s];
        const double val = pair_value_sk(metric, xi, X + j * d, d, xx[i], xx[j], i, j, layout);
        int pos = s;
        while (pos > 0 && lex_less(val, j, v[pos - 1], ix[pos - 1])) {
            v[pos] = v[pos - 1];
            ix[pos] = ix[pos - 1];
            --pos;
        }
        v[pos] = val;
        ix[pos] = j;
    }
    bool certified = true;
    if (m < n) {
        const double dm = static_cast<double>(cand_d[i * m + m - 1]);
        if (!(dm < d_inf())) {
            certified = false;
        } else {
            // lower bound of the exact squared distance of every point that
            // is not a candidate (see knn() in pseudotime.cpp)
            double a = sqrt(dm / (1.0 + rel32));
            a -= conv * (sqrt(xx[i]) + sqrt(xx_max)) * (1.0 + 1e-6);
            if (a < 0.0) a = 0.0;
            const double lb = a * a * (1.0 - rel64) - abs_coef * (xx[i] + xx_max);
            certified = v[kk - 1] < lb;
        }
    }
    bool tie = false;
    for (int s = 0; s + 1 < kk; ++s)
        if (v[s] == v[s + 1]) tie = true;
    flag[i] = certified ? (tie ? 2 : 0) : 1;
    for (int s = 0; s < kk; ++s) {
        out_d2[i * kk + s] = v[s];
        out_idx[i * kk + s] = ix[s];
    }
}

// ---------------------------------------------------------------------------
// full exact scan of one row (a block per row)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void knn_fullscan_kernel(const T* __restrict__ X, const double* __restrict__ xx, int64_t n,
                                    int64_t d, int kk, int metric, const int64_t* __restrict__ rows,
                                    double* __restrict__ scratch_v, int64_t* __restrict__ scratch_i,
                                    double* __restrict__ out_d2, int64_t* __restrict__ out_idx,
                                    int8_t* __restrict__ flag, SkGemmLayout layout) {
    const int64_t i = rows[blockIdx.x];
    const int t = threadIdx.x;
    double v[MAX_CAND];
    int64_t ix[MAX_CAND];
    for (int s = 0; s < kk; ++s) {
        v[s] = d_inf();
        ix[s] = LLONG_MAX;
    }
    const T* xi = X + i * d;
    for (int64_t j = t; j < n; j += SCAN_THREADS) {
        const double val = pair_value_sk(metric, xi, X + j * d, d, xx[i], xx[j], i, j, layout);
        if (lex_less(val, j, v[kk - 1], ix[kk - 1])) {
            int pos = kk - 1;
            while (pos > 0 && lex_less(val, j, v[pos - 1], ix[pos - 1])) {
                v[pos] = v[pos - 1];
                ix[pos] = ix[pos - 1];
                --pos;
            }
            v[pos] = val;
            ix[pos] = j;
        }
    }
    double* sv = scratch_v + static_cast<int64_t>(blockIdx.x) * SCAN_THREADS * kk;
    int64_t* si = scratch_i + static_cast<int64_t>(blockIdx.x) * SCAN_THREADS * kk;
    for (int s = 0; s < kk; ++s) {
        sv[t * kk + s] = v[s];
        si[t * kk + s] = ix[s];
    }
    __syncthreads();
    if (t == 0) {
        int head[SCAN_THREADS];
        for (int u = 0; u < SCAN_THREADS; ++u) head[u] = 0;
        bool tie = false;
        double prev = 0.0;
        for (int s = 0; s < kk; ++s) {
            int best = -1;
            for (int u = 0; u < SCAN_THREADS; ++u) {
                if (head[u] >= kk) continue;
                const double cv = sv[u * kk + head[u]];
                const int64_t ci = si[u * kk + head[u]];
                if (best < 0 || lex_less(cv, ci, sv[best * kk + head[best]], si[best * kk + head[best]]))
                    best = u;
            }
            const double bv = sv[best * kk + head[best]];
            out_d2[i * kk + s] = bv;
            out_idx[i * kk + s] = si[best * kk + head[best]];
            if (s > 0 && bv == prev) tie = true;
            prev = bv;
            head[best] += 1;
        }
        flag[i] = tie ? 2 : 0;
    }
}

// ---------------------------------------------------------------------------
// emulation of the heaps of scikit-learn for rows with tied distances
// ---------------------------------------------------------------------------

template <typename T>
__global__ void sk_heaps_kernel(const T* __restrict__ X, const double* __restrict__ xx, int64_t n,
                                int64_t d, int64_t k_heap, int metric, const int64_t* __restrict__ rows,
                                int64_t n_rows, int64_t n_thr, int64_t chunk, int64_t n_chunks,
                                bool on_y, double* __restrict__ heap_v, int64_t* __restrict__ heap_i,
                                SkGemmLayout layout) {
    const int64_t g = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (g >= n_rows * n_thr) return;
    const int64_t r = g / n_thr;
    const int64_t t = g - r * n_thr;
    const int64_t i = rows[r];
    int64_t y0 = 0, y1 = n;
    if (on_y) {
        int64_t c_lo, c_hi;
        omp_static_block(n_chunks, n_thr, t, &c_lo, &c_hi);
        y0 = c_lo * chunk;
        y1 = min(n, c_hi * chunk);
    }
    double* hv = heap_v + g * k_heap;
    int64_t* hi = heap_i + g * k_heap;
    for (int64_t s = 0; s < k_heap; ++s) {
        hv[s] = DBL_MAX;
        hi[s] = on_y ? -1 : 0;
    }
    const T* xi = X + i * d;
    for (int64_t j = y0; j < y1; ++j)
        heap_push(hv, hi, k_heap, pair_value_sk(metric, xi, X + j * d, d, xx[i], xx[j], i, j, layout), j);
}

__global__ void sk_merge_sort_kernel(int64_t n_rows, int64_t n_thr, int64_t k_heap, bool on_y, int sort_variant,
                                     const double* __restrict__ heap_v, const int64_t* __restrict__ heap_i,
                                     double* __restrict__ out_v, int64_t* __restrict__ out_i) {
    const int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (r >= n_rows) return;
    double* fv = out_v + r * k_heap;
    int64_t* fi = out_i + r * k_heap;
    if (on_y) {
        for (int64_t s = 0; s < k_heap; ++s) {
            fv[s] = DBL_MAX;
            fi[s] = 0;
        }
        for (int64_t t = 0; t < n_thr; ++t)
            for (int64_t s = 0; s < k_heap; ++s)
                heap_push(fv, fi, k_heap, heap_v[(r * n_thr + t) * k_heap + s],
                          heap_i[(r * n_thr + t) * k_heap + s]);
    } else {
        for (int64_t s = 0; s < k_heap; ++s) {
            fv[s] = heap_v[r * k_heap + s];
            fi[s] = heap_i[r * k_heap + s];
        }
    }
    simultaneous_sort(fv, fi, k_heap, sort_variant);
}

// ---------------------------------------------------------------------------
// output: the first n_out neighbors and their float32 distances
// ---------------------------------------------------------------------------

__global__ void knn_finalize_kernel(int64_t n, int kk, int64_t n_out, const double* __restrict__ d2,
                                    const int64_t* __restrict__ idx, bool is_f32,
                                    int64_t* __restrict__ o_idx, float* __restrict__ o_dist,
                                    double* __restrict__ o_d2) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    for (int64_t s = 0; s < n_out; ++s) {
        const double v = d2[i * kk + s];
        o_idx[i * n_out + s] = idx[i * kk + s];
        o_d2[i * n_out + s] = v;
        o_dist[i * n_out + s] = sklearn_distance_f32(v, is_f32);
    }
}

__global__ void knn_finalize_tie_kernel(int64_t n_rows, const int64_t* __restrict__ rows, int64_t k_heap,
                                        int64_t n_out, const double* __restrict__ sv,
                                        const int64_t* __restrict__ si, bool is_f32,
                                        int64_t* __restrict__ o_idx, float* __restrict__ o_dist,
                                        double* __restrict__ o_d2) {
    const int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (r >= n_rows) return;
    const int64_t i = rows[r];
    for (int64_t s = 0; s < n_out; ++s) {
        const double v = sv[r * k_heap + s];
        o_idx[i * n_out + s] = si[r * k_heap + s];
        o_d2[i * n_out + s] = v;
        o_dist[i * n_out + s] = sklearn_distance_f32(v, is_f32);
    }
}

template <typename T>
__global__ void knn_validate_input_kernel(const T* input, int64_t count, int* invalid) {
    for (int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         at < count; at += int64_t(gridDim.x) * blockDim.x) {
        if (!isfinite(static_cast<double>(input[at]))) atomicExch(invalid, 1);
    }
}

__global__ void knn_validate_output_kernel(const int64_t* indices, const double* squared,
                                           int64_t count, int64_t n, int* invalid) {
    for (int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         at < count; at += int64_t(gridDim.x) * blockDim.x) {
        if (indices[at] < 0 || indices[at] >= n ||
            !isfinite(squared[at]) || squared[at] < 0.0) atomicExch(invalid, 1);
    }
}

template <typename T, int DPAD>
void launch_candidates(const T* X, int64_t n, int64_t d, int m, float* cd, int* ci, cudaStream_t st) {
    knn_candidates_kernel<T, DPAD><<<grid1d(n, CAND_BLOCK), CAND_BLOCK, 0, st>>>(X, n, d, m, cd, ci);
    TNX_CUDA_CHECK();
}

template <typename T>
KnnResult knn_cuda_impl(const torch::Tensor& Xc, const KnnOptions& opt) {
    const int64_t n = Xc.size(0);
    const int64_t d = Xc.size(1);
    const bool is_f32 = std::is_same<T, float>::value;
    auto st = at::cuda::getCurrentCUDAStream();
    auto dev = Xc.device();
    auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    const T* X = Xc.data_ptr<T>();

    const int64_t k_heap = opt.k_heap;
    const int kk = static_cast<int>(std::min<int64_t>(k_heap + 1, n));
    TORCH_CHECK_VALUE(k_heap >= 1 && k_heap <= n,
                      "the number of neighbors must be in [1, number of cells], got ", k_heap);
    TORCH_CHECK_VALUE(kk <= MAX_CAND, "the CUDA neighbor search keeps at most ", MAX_CAND - 1,
                      " neighbors of a cell (the cell itself included), got ", k_heap,
                      " (dpt, paga and scanpy_neighbors search n_neighbors + 1). Use "
                      "device=\"cpu\" for more neighbors.");
    TORCH_CHECK_VALUE(opt.n_out >= 1 && opt.n_out <= k_heap,
                      "the number of returned neighbors must be in [1, number of neighbors], got ",
                      opt.n_out);

    // The arrays of the search that do not split (the full scans below split into batches), each group refused before
    // it is made when the device cannot hold it beside the arrays above: the squared norms with their maximum and
    // the workspace of the reduction; the distances, neighbors and flags of every cell with the candidates.
    const c10::DeviceIndex device = dev.index();
    const auto require = [&](const std::vector<int64_t>& blocks, const std::string& detail) {
        memory::require_blocks_room("the neighbor search", blocks, device,
                                    " for " + detail + " of " + std::to_string(n) + " cells");
    };
    {
        size_t max_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, max_bytes, static_cast<const double*>(nullptr),
                                              static_cast<double*>(nullptr), n, st));
        require({8 * n, 8, static_cast<int64_t>(std::max<size_t>(1, max_bytes))}, "the squared norms");
    }
    torch::Tensor xx = torch::empty({n}, f64);
    row_norms_kernel<T><<<grid1d(n, 256), 256, 0, st>>>(X, n, d, static_cast<int>(opt.ddot_kernel),
                                                        xx.data_ptr<double>());
    TNX_CUDA_CHECK();
    const torch::Tensor max_norm = reduce_max_device(xx.data_ptr<double>(), n, dev, st);
    // Every pair value is finite for squared row norms inside the range of
    // trajectory/common/coordinate_range.h (the same check as knn_cpu).
    TORCH_CHECK_VALUE(tnx_traj::squared_length_in_range(
                          to_host(reinterpret_cast<const double*>(max_norm.data_ptr<uint8_t>()), st),
                          tnx_traj::largest_squared_norm(d)),
                      knn_range_message(d));

    int m = static_cast<int>(std::min<int64_t>(std::max<int64_t>(opt.n_cand, kk), n));
    m = std::min(m, MAX_CAND);
    int dpad = 0;
    for (int p : {16, 32, 64, 128, 256})
        if (d <= p) {
            dpad = p;
            break;
        }
    {
        std::vector<int64_t> blocks{8 * n * kk, 8 * n * kk, n};
        if (dpad > 0) {
            blocks.push_back(4 * n * m);
            blocks.push_back(4 * n * m);
        }
        require(blocks, "the distances, neighbors and candidates");
    }
    torch::Tensor d2 = torch::empty({n, kk}, f64);
    torch::Tensor idx = torch::empty({n, kk}, i64);
    torch::Tensor flag = torch::empty({n}, torch::TensorOptions().dtype(torch::kInt8).device(dev));
    if (dpad > 0) {
        torch::Tensor cd = torch::empty({n, m}, f64.dtype(torch::kFloat32));
        torch::Tensor ci = torch::empty({n, m}, i64.dtype(torch::kInt32));
        float* cdp = cd.data_ptr<float>();
        int* cip = ci.data_ptr<int>();
        switch (dpad) {
            case 16: launch_candidates<T, 16>(X, n, d, m, cdp, cip, st); break;
            case 32: launch_candidates<T, 32>(X, n, d, m, cdp, cip, st); break;
            case 64: launch_candidates<T, 64>(X, n, d, m, cdp, cip, st); break;
            case 128: launch_candidates<T, 128>(X, n, d, m, cdp, cip, st); break;
            default: launch_candidates<T, 256>(X, n, d, m, cdp, cip, st); break;
        }
        // error bounds (u = unit roundoff): the float32 distance has a
        // relative error below gamma_{d+3}(u32); the distance of
        // scikit-learn has an absolute error below 2.5 gamma_{d+3}(u64)
        // (|x|^2 + |y|^2); float64 input loses at most u32 |x| per point
        // when it is rounded to float32 for the candidate search
        const double u32 = std::ldexp(1.0, -24), u64 = std::ldexp(1.0, -53);
        const double g32 = (d + 3) * u32 / (1.0 - (d + 3) * u32) * 1.01;
        const double g64 = (d + 3) * u64 / (1.0 - (d + 3) * u64);
        const double conv = is_f32 ? 0.0 : u32 * 1.01;
        // metric 0: absolute error of the dot-product formula; metric 1:
        // relative error of the direct sum of squares
        const int metric = static_cast<int>(opt.metric);
        const double rel64 = metric == 0 ? 1e-12 : g64 * 1.01 + 1e-12;
        const double abs_coef = metric == 0 ? 2.5 * g64 * 1.01 : 0.0;
        tenex_stack::note_launch(tenex_stack::groups::kKnn);
        knn_rescore_kernel<T><<<grid1d(n, 128), 128, 0, st>>>(
            X, xx.data_ptr<double>(), n, d, m, kk, metric, cdp, cip, g32, conv, rel64, abs_coef,
            reinterpret_cast<const double*>(max_norm.data_ptr<uint8_t>()),
            d2.data_ptr<double>(), idx.data_ptr<int64_t>(), flag.data_ptr<int8_t>(),
            SkGemmLayout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)});
        TNX_CUDA_CHECK();
    } else {
        C10_CUDA_CHECK(cudaMemsetAsync(flag.data_ptr<int8_t>(), 1, n, st));
    }

    // rows the candidates could not certify: full exact scan
    require({n, 8 * n, 8 * n, 8, static_cast<int64_t>(std::max<size_t>(1, select_flagged_bytes<int64_t>(n, st)))},
            "the rows of the full scan");
    torch::Tensor rflags = dev_empty<uint8_t>(n, dev, torch::kUInt8);
    eq_flag_kernel<<<grid1d(n, 256), 256, 0, st>>>(flag.data_ptr<int8_t>(), n, 1, rflags.data_ptr<uint8_t>());
    TNX_CUDA_CHECK();
    torch::Tensor full_rows = flagged_indices(rflags.data_ptr<uint8_t>(), n, dev, st);
    const int64_t n_full = full_rows.numel();
    // Rows of a full-scan launch: all of them when their scratch (two blocks, of SCAN_THREADS x kk
    // values and of as many indices for each row, each in its own segment of the allocator) fits the
    // device memory available now, else as many as fit (at most 2^31 - 1 blocks, a launch bound). The
    // rows are independent, so the launches change no value. (The local memory that the launch
    // reserves stays free on the device.)
    // The plan reads the segments from the statistics of the allocator; a block that the allocator still cannot
    // place (its cached blocks of other streams or sizes) halves the batch, down to one row, which does not split.
    const int64_t scan_row_bytes = int64_t{SCAN_THREADS} * kk * 8;
    int64_t fullscan_batch =
        n_full > 0 ? memory::segment_items(n_full, {scan_row_bytes, scan_row_bytes},
                                           memory::device_room(dev.index(),
                                                               memory::launch_local_bytes(
                                                                   reinterpret_cast<const void*>(
                                                                       &knn_fullscan_kernel<T>),
                                                                   dev.index())),
                                           INT_MAX)
                   : 1;
    // (one row does not split: its two blocks are refused before any of them is made when the device cannot hold them)
    if (n_full > 0) require({scan_row_bytes, scan_row_bytes}, "one row of the full scan");
    int64_t fullscan_launches = 0;
    for (int64_t b0 = 0; b0 < n_full;) {
        const int64_t nb = std::min(fullscan_batch, n_full - b0);
        torch::Tensor sv, si;
        try {
            sv = torch::empty({nb, SCAN_THREADS, kk}, f64);
            si = torch::empty({nb, SCAN_THREADS, kk}, i64);
        } catch (const c10::OutOfMemoryError&) {
            if (nb == 1) throw;
            sv = torch::Tensor();
            si = torch::Tensor();
            // (the allocator released the cache of this device before it raised; memory::release_cache_for)
            memory::release_cache_for(dev.index(), 1);
            fullscan_batch = std::max<int64_t>(1, nb / 2);
            continue;
        }
        tenex_stack::note_launch(tenex_stack::groups::kKnn);
        knn_fullscan_kernel<T><<<static_cast<unsigned>(nb), SCAN_THREADS, 0, st>>>(
            X, xx.data_ptr<double>(), n, d, kk, static_cast<int>(opt.metric), full_rows.data_ptr<int64_t>() + b0,
            sv.data_ptr<double>(), si.data_ptr<int64_t>(), d2.data_ptr<double>(),
            idx.data_ptr<int64_t>(), flag.data_ptr<int8_t>(),
            SkGemmLayout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)});
        TNX_CUDA_CHECK();
        b0 += nb;
        ++fullscan_launches;
    }
    // (the batches of rows of the full scan, stage_plan_report.h)
    if (n_full > 0) stage_plan::record("knn.full_scan", fullscan_launches);

    const int64_t n_out = opt.n_out;
    require({8 * n * n_out, 4 * n * n_out, 8 * n * n_out}, "the neighbors, distances and squared distances");
    torch::Tensor o_idx = torch::empty({n, n_out}, i64);
    torch::Tensor o_dist = torch::empty({n, n_out}, f64.dtype(torch::kFloat32));
    torch::Tensor o_d2 = torch::empty({n, n_out}, f64);
    knn_finalize_kernel<<<grid1d(n, 256), 256, 0, st>>>(n, kk, n_out, d2.data_ptr<double>(),
                                                        idx.data_ptr<int64_t>(), is_f32 && opt.metric == 0,
                                                        o_idx.data_ptr<int64_t>(), o_dist.data_ptr<float>(),
                                                        o_d2.data_ptr<double>());
    TNX_CUDA_CHECK();

    // rows with tied distances: emulate scikit-learn
    eq_flag_kernel<<<grid1d(n, 256), 256, 0, st>>>(flag.data_ptr<int8_t>(), n, 2, rflags.data_ptr<uint8_t>());
    TNX_CUDA_CHECK();
    torch::Tensor tie_rows = flagged_indices(rflags.data_ptr<uint8_t>(), n, dev, st);
    const int64_t n_tie = tie_rows.numel();
    if (n_tie > 0 && opt.metric == 0) {
        const int64_t chunk = std::min(n, opt.chunk_size);
        const int64_t n_chunks = ceil_div(n, chunk);
        const int64_t n_thr = opt.on_y ? std::min(n_chunks, opt.n_threads) : 1;
        // Rows of a replay launch: all of them when their heaps (four blocks held at once: n_thr heaps
        // of k_heap values and of as many indices, and the merged heap of values and of indices, each in
        // its own segment of the allocator) fit the device memory available now, else as many as fit
        // (the launch of n_thr threads for each row stays within 2^31 - 1 blocks of 128). The rows
        // are independent, so the launches change no value.
        const int64_t replay_local = std::max(
            {memory::launch_local_bytes(reinterpret_cast<const void*>(&sk_heaps_kernel<T>), dev.index()),
             memory::launch_local_bytes(reinterpret_cast<const void*>(&sk_merge_sort_kernel), dev.index()),
             memory::launch_local_bytes(reinterpret_cast<const void*>(&knn_finalize_tie_kernel), dev.index())});
        const int64_t heap_bytes = n_thr * k_heap * 8, merged_bytes = k_heap * 8;
        int64_t emulate_batch = memory::segment_items(
            n_tie, {heap_bytes, heap_bytes, merged_bytes, merged_bytes},
            memory::device_room(dev.index(), replay_local),
            std::max<int64_t>(1, int64_t{INT_MAX} / std::max<int64_t>(1, n_thr)));
        // (one row does not split: its four blocks are refused before any of them is made when the device cannot hold
        // them)
        require({heap_bytes, heap_bytes, merged_bytes, merged_bytes}, "one row of the replay of equal distances");
        int64_t replay_launches = 0;
        for (int64_t b0 = 0; b0 < n_tie;) {
            const int64_t nb = std::min(emulate_batch, n_tie - b0);
            const int64_t* rp = tie_rows.data_ptr<int64_t>() + b0;
            // the four blocks before any launch; a block that the allocator cannot place halves the batch (as the
            // full scan above)
            torch::Tensor hv, hi, fv, fi;
            try {
                hv = torch::empty({nb, n_thr, k_heap}, f64);
                hi = torch::empty({nb, n_thr, k_heap}, i64);
                fv = torch::empty({nb, k_heap}, f64);
                fi = torch::empty({nb, k_heap}, i64);
            } catch (const c10::OutOfMemoryError&) {
                if (nb == 1) throw;
                hv = hi = fv = fi = torch::Tensor();
                // (the allocator released the cache of this device before it raised; memory::release_cache_for)
                memory::release_cache_for(dev.index(), 1);
                emulate_batch = std::max<int64_t>(1, nb / 2);
                continue;
            }
            sk_heaps_kernel<T><<<grid1d(nb * n_thr, 128), 128, 0, st>>>(
                X, xx.data_ptr<double>(), n, d, k_heap, static_cast<int>(opt.metric), rp, nb, n_thr, chunk, n_chunks,
                opt.on_y,
                hv.data_ptr<double>(), hi.data_ptr<int64_t>(),
                SkGemmLayout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)});
            TNX_CUDA_CHECK();
            tenex_stack::note_launch(tenex_stack::groups::kKnn);
            sk_merge_sort_kernel<<<grid1d(nb, 64), 64, 0, st>>>(nb, n_thr, k_heap, opt.on_y,
                                                                static_cast<int>(opt.sort_variant),
                                                                hv.data_ptr<double>(), hi.data_ptr<int64_t>(),
                                                                fv.data_ptr<double>(), fi.data_ptr<int64_t>());
            TNX_CUDA_CHECK();
            knn_finalize_tie_kernel<<<grid1d(nb, 64), 64, 0, st>>>(
                nb, rp, k_heap, n_out, fv.data_ptr<double>(), fi.data_ptr<int64_t>(), is_f32,
                o_idx.data_ptr<int64_t>(), o_dist.data_ptr<float>(), o_d2.data_ptr<double>());
            TNX_CUDA_CHECK();
            b0 += nb;
            ++replay_launches;
        }
        // (the batches of rows of the replay of equal distances, stage_plan_report.h)
        stage_plan::record("knn.equal_distances", replay_launches);
    }
    torch::Tensor invalid = dev_empty<int>(1, dev, torch::kInt32);
    C10_CUDA_CHECK(cudaMemsetAsync(invalid.data_ptr<int>(), 0, sizeof(int), st));
    knn_validate_output_kernel<<<grid1d(std::min<int64_t>(n * n_out, 65535 * 256), 256), 256, 0, st>>>(
        o_idx.data_ptr<int64_t>(), o_d2.data_ptr<double>(), n * n_out, n, invalid.data_ptr<int>());
    TNX_CUDA_CHECK();
    TORCH_CHECK(to_host(invalid.data_ptr<int>(), st) == 0,
                "kNN distances exceed the finite float64 range or neighbor indices are invalid");
    torch::Tensor stats = torch::tensor({n_full, n_tie, static_cast<int64_t>(m)}, torch::kInt64);
    return {o_idx, o_dist, o_d2, stats, tie_rows};
}

// ---------------------------------------------------------------------------
// umap-learn
// ---------------------------------------------------------------------------

// np.mean of the distance matrix in a parallel numba function (see
// numba_parallel_mean in pseudotime.cpp): one partial sum per numba worker
__global__ void numba_partial_kernel(const float* __restrict__ dist, int64_t cols,
                                     const int64_t* __restrict__ sched, int64_t n_threads,
                                     float* __restrict__ part) {
    const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (t >= n_threads) return;
    float s = 0.0f;
    for (int64_t i = sched[4 * t + 0]; i <= sched[4 * t + 1]; ++i)
        for (int64_t j = sched[4 * t + 2]; j <= sched[4 * t + 3]; ++j) s = f_add(s, dist[i * cols + j]);
    part[t] = s;
}

__global__ void numba_mean_kernel(const float* __restrict__ part, int64_t n_threads, int64_t size,
                                  double* __restrict__ out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float c = 0.0f;
    for (int64_t t = 0; t < n_threads; ++t) c = f_add(c, part[t]);
    *out = d_div(static_cast<double>(c), static_cast<double>(size));
}

__global__ void smooth_knn_kernel(const float* __restrict__ dist, int64_t n, int64_t k, double target,
                                  int n_iter, double local_connectivity, const double* __restrict__ mean_all,
                                  bool fused, float* __restrict__ sigma, float* __restrict__ rho) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    smooth_knn_row(dist + i * k, k, target, n_iter, local_connectivity, *mean_all, fused, sigma + i,
                   rho + i);
}

__global__ void membership_kernel(const int64_t* __restrict__ idx, const float* __restrict__ dist,
                                  const float* __restrict__ sigma, const float* __restrict__ rho, int64_t n,
                                  int64_t k, bool fused, float* __restrict__ val) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= n * k) return;
    const int64_t i = e / k;
    val[e] = membership(dist[e], rho[i], sigma[i], idx[e] == i, fused);
}

// fuzzy union  mix * (A + A^T - A o A^T) + (1 - mix) * (A o A^T)  with the
// float32 operations of scipy.sparse; zero entries are dropped as scipy does
__global__ void fuzzy_emit_kernel(const int64_t* __restrict__ idx, const float* __restrict__ val, int64_t n,
                                  int64_t k, float mix, float mix_c, int64_t* __restrict__ keys,
                                  float* __restrict__ out, unsigned long long* __restrict__ counter) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= n * k) return;
    const float a = val[e];
    if (a == 0.0f) return;
    const int64_t i = e / k;
    const int64_t j = idx[e];
    float b = 0.0f;
    for (int64_t s = 0; s < k; ++s)
        if (idx[j * k + s] == i) {
            b = val[j * k + s];
            break;
        }
    float v;
    if (b != 0.0f) {
        const float p = f_mul(a, b);
        v = f_add(f_mul(mix, f_sub(f_add(a, b), p)), f_mul(mix_c, p));
    } else {
        v = f_mul(mix, a);
    }
    if (v == 0.0f) return;
    unsigned long long slot = atomicAdd(counter, b != 0.0f ? 1ULL : 2ULL);
    keys[slot] = i * n + j;
    out[slot] = v;
    if (b == 0.0f) {
        keys[slot + 1] = j * n + i;
        out[slot + 1] = v;
    }
}

// ---------------------------------------------------------------------------
// Scanpy transitions_sym on a symmetric CSR matrix with sorted indices
// ---------------------------------------------------------------------------

// column sums in row order equal row sums in column order (symmetry)
__global__ void density_kernel(const int64_t* __restrict__ indptr, const float* __restrict__ data, int64_t n,
                               float* __restrict__ dinv) {
    const int64_t j = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (j >= n) return;
    float s = 0.0f;
    for (int64_t e = indptr[j]; e < indptr[j + 1]; ++e) s = f_add(s, data[e]);
    dinv[j] = f_div(1.0f, s);
}

// column sums of conn_norm[i, j] = (dinv[i] * c[i, j]) * dinv[j] in row order
__global__ void zsum_kernel(const int64_t* __restrict__ indptr, const int64_t* __restrict__ indices,
                            const float* __restrict__ data, const float* __restrict__ dinv, int64_t n,
                            float* __restrict__ zinv) {
    const int64_t j = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (j >= n) return;
    float s = 0.0f;
    for (int64_t e = indptr[j]; e < indptr[j + 1]; ++e)
        s = f_add(s, f_mul(f_mul(dinv[indices[e]], data[e]), dinv[j]));
    zinv[j] = f_div(1.0f, f_sqrt(s));
}

__global__ void tsym_kernel(const int64_t* __restrict__ indptr, const int64_t* __restrict__ indices,
                            const float* __restrict__ data, const float* __restrict__ dinv,
                            const float* __restrict__ zinv, int64_t n, float* __restrict__ out) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    for (int64_t e = indptr[i]; e < indptr[i + 1]; ++e) {
        const int64_t j = indices[e];
        const float cn = f_mul(f_mul(dinv[i], data[e]), dinv[j]);
        out[e] = f_mul(f_mul(zinv[i], cn), zinv[j]);
    }
}

// scipy csr_matvec (on the float64 copy of a float32 matrix, or float64)
template <typename T>
__global__ void csr_matvec_kernel(const int64_t* __restrict__ indptr, const int64_t* __restrict__ indices,
                                  const T* __restrict__ data, const double* __restrict__ x, int64_t n,
                                  double* __restrict__ y) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    double s = 0.0;
    for (int64_t e = indptr[i]; e < indptr[i + 1]; ++e)
        s = d_add(s, d_mul(static_cast<double>(data[e]), x[indices[e]]));
    y[i] = s;
}

// Residual norms of eigenpairs: one block of kResidualLanes threads for each column, thread
// l sums lane l (eigen_residual_lane), then the lanes are added in the fixed tree of the CPU.
__global__ void eigen_residual_norms_kernel(const int64_t* __restrict__ indptr,
                                            const int64_t* __restrict__ indices,
                                            const float* __restrict__ data,
                                            const float* __restrict__ values,
                                            const float* __restrict__ vectors, int64_t n,
                                            int64_t columns, double* __restrict__ out) {
    __shared__ double lanes[kResidualLanes];
    const int64_t c = blockIdx.x;
    const int lane = threadIdx.x;
    lanes[lane] = eigen_residual_lane(indptr, indices, data, vectors, n, columns,
                                      static_cast<double>(values[c]), c, lane);
    __syncthreads();
    for (int half = kResidualLanes / 2; half >= 1; half /= 2) {
        if (lane < half) lanes[lane] = d_add(lanes[lane], lanes[lane + half]);
        __syncthreads();
    }
    if (lane == 0) out[c] = d_sqrt(lanes[0]);
}

// ---------------------------------------------------------------------------
// connected components (union-find with atomic hooking; parents only ever
// point to smaller indices)
// ---------------------------------------------------------------------------

__device__ int64_t uf_find(unsigned long long* parent, int64_t x) {
    int64_t cur = static_cast<int64_t>(parent[x]);
    if (cur != x) {
        int64_t prev = x, next;
        while (cur > (next = static_cast<int64_t>(parent[cur]))) {
            parent[prev] = static_cast<unsigned long long>(next);
            prev = cur;
            cur = next;
        }
    }
    return cur;
}

__global__ void uf_init_kernel(unsigned long long* parent, int64_t n) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) parent[i] = static_cast<unsigned long long>(i);
}

__global__ void uf_hook_kernel(const int64_t* __restrict__ indptr, const int64_t* __restrict__ indices,
                               int64_t n, unsigned long long* parent) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    for (int64_t e = indptr[i]; e < indptr[i + 1]; ++e) {
        const int64_t j = indices[e];
        if (j == i) continue;   // both directions: the graph need not be symmetric
        int64_t a = uf_find(parent, i);
        int64_t b = uf_find(parent, j);
        while (a != b) {
            if (a < b) {
                const unsigned long long old = atomicCAS(parent + b, static_cast<unsigned long long>(b),
                                                         static_cast<unsigned long long>(a));
                if (old == static_cast<unsigned long long>(b)) break;
                b = static_cast<int64_t>(old);
            } else {
                const unsigned long long old = atomicCAS(parent + a, static_cast<unsigned long long>(a),
                                                         static_cast<unsigned long long>(b));
                if (old == static_cast<unsigned long long>(a)) break;
                a = static_cast<int64_t>(old);
            }
        }
    }
}

__global__ void uf_flatten_kernel(unsigned long long* parent, int64_t n, int64_t* __restrict__ labels) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    int64_t x = i;
    while (static_cast<int64_t>(parent[x]) != x) x = static_cast<int64_t>(parent[x]);
    labels[i] = x;
}

// ---------------------------------------------------------------------------
// DPT row of Scanpy
// ---------------------------------------------------------------------------

__global__ void dpt_row_kernel(const float* __restrict__ evals, const float* __restrict__ evecs, int64_t n,
                               int64_t nc, int64_t root, const int64_t* __restrict__ labels,
                               float* __restrict__ row) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    if (labels != nullptr && labels[i] != labels[root]) {
        row[i] = f_inf();
        return;
    }
    const float thr = 0.9994f;   // np.float32 compared with the Python float
    float s1 = 0.0f, s2 = 0.0f;
    bool any1 = false, any2 = false;
    for (int64_t j = 0; j < nc; ++j) {
        if (!(evals[j] < thr)) continue;
        const float c = f_div(evals[j], f_sub(1.0f, evals[j]));
        const float t = f_mul(c, f_sub(evecs[root * nc + j], evecs[i * nc + j]));
        const float t2 = f_mul(t, t);
        s1 = any1 ? f_add(s1, t2) : t2;
        any1 = true;
    }
    for (int64_t j = 0; j < nc; ++j) {
        if (evals[j] < thr) continue;
        const float t = f_sub(evecs[root * nc + j], evecs[i * nc + j]);
        const float t2 = f_mul(t, t);
        s2 = any2 ? f_add(s2, t2) : t2;
        any2 = true;
    }
    float r;
    if (any1 && any2) r = f_add(s1, s2);
    else if (any1) r = s1;
    else r = s2;
    row[i] = f_sqrt(r);
}

// row /= mx, with the divisor read from device memory
__global__ void scale_kernel(float* __restrict__ row, int64_t n, const float* __restrict__ mx) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) row[i] = f_div(row[i], *mx);
}

__global__ void finite_or_neg_kernel(const float* __restrict__ row, int64_t n, float* __restrict__ out) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = row[i] < f_inf() ? row[i] : -f_inf();
}

__global__ void exp_kernel(const double* __restrict__ x, int64_t n, bool fused, double* __restrict__ y) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) y[i] = exp_f64(x[i], fused);
}

// Nonfinite flag (flags[0]) and row-differs-from-first flag (flags[1]) of a
// representation, used to reject constant embeddings.
template <typename T>
__global__ void validate_representation_kernel(
    const T* __restrict__ x, int64_t count, int64_t dimensions,
    int* __restrict__ flags) {
    const int64_t offset = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (offset >= count) return;
    if (!isfinite(static_cast<double>(x[offset]))) atomicExch(flags, 1);
    if (offset >= dimensions && x[offset] != x[offset % dimensions])
        atomicExch(flags + 1, 1);
}

// leaves of the pairwise summation of NumPy
__global__ void npy_leaf_kernel(const double* __restrict__ a, const int64_t* __restrict__ off,
                                const int64_t* __restrict__ len, int64_t n_leaf, double* __restrict__ out) {
    const int64_t l = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (l < n_leaf) out[l] = npy_pairwise_sum(a + off[l], len[l], 1);
}

// The pairwise summation of NumPy splits a block of more than 128 values at
// n / 2 rounded down to a multiple of 8 and sums blocks of at most 128 values
// directly. The recursion depth is below 64 for every 64-bit length.
__host__ __device__ inline int64_t npy_pairwise_split(int64_t n) {
    int64_t half = n / 2;
    return half - half % 8;
}

// Offsets and lengths of the leaves in summation order (single thread).
__global__ void npy_leaf_layout_kernel(int64_t n, int64_t n_leaf, int64_t* __restrict__ off,
                                       int64_t* __restrict__ len, int* __restrict__ status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t stack_offset[64], stack_length[64];
    int top = 0;
    stack_offset[top] = 0;
    stack_length[top++] = n;
    int64_t leaf = 0;
    while (top > 0) {
        --top;
        const int64_t offset = stack_offset[top], length = stack_length[top];
        if (length <= 128) {
            if (leaf >= n_leaf) {
                atomicExch(status, 1);
                return;
            }
            off[leaf] = offset;
            len[leaf++] = length;
            continue;
        }
        if (top + 2 > 64) {
            atomicExch(status, 1);
            return;
        }
        const int64_t half = npy_pairwise_split(length);
        stack_offset[top] = offset + half;  // right block, summed second
        stack_length[top++] = length - half;
        stack_offset[top] = offset;         // left block, summed first
        stack_length[top++] = half;
    }
    if (leaf != n_leaf) atomicExch(status, 1);
}

// Combination of the leaf sums in the order of the recursion (single thread):
// every block of more than 128 values is the sum of its left and right parts.
__global__ void npy_combine_kernel(int64_t n, const double* __restrict__ leaf, int64_t n_leaf,
                                   double* __restrict__ out, int* __restrict__ status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t frame_length[64];
    double frame_left[64];
    int frame_state[64];  // 0: unvisited, 1: left part pending, 2: right part pending
    int top = 0;
    frame_length[top] = n;
    frame_state[top++] = 0;
    int64_t position = 0;
    double value = 0.0;
    bool have_value = false;
    while (true) {
        if (have_value) {
            if (top == 0) break;
            const int frame = top - 1;
            if (frame_state[frame] == 1) {
                frame_left[frame] = value;
                frame_state[frame] = 2;
                have_value = false;
                if (top >= 64) {
                    atomicExch(status, 1);
                    return;
                }
                frame_length[top] = frame_length[frame] - npy_pairwise_split(frame_length[frame]);
                frame_state[top++] = 0;
            } else {
                value = d_add(frame_left[frame], value);
                --top;
            }
            continue;
        }
        const int frame = top - 1;
        if (frame_length[frame] <= 128) {
            if (position >= n_leaf) {
                atomicExch(status, 1);
                return;
            }
            value = leaf[position++];
            --top;
            have_value = true;
            continue;
        }
        if (top >= 64) {
            atomicExch(status, 1);
            return;
        }
        frame_state[frame] = 1;
        frame_length[top] = npy_pairwise_split(frame_length[frame]);
        frame_state[top++] = 0;
    }
    if (position != n_leaf) atomicExch(status, 1);
    *out = value;
}

__global__ void at_most_kernel(const double* __restrict__ value, double limit, int* __restrict__ out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *out = *value <= limit ? 1 : 0;
}

__global__ void scanpy_post_kernel(const int64_t* __restrict__ idx, float* __restrict__ dist,
                                   const double* __restrict__ d2, int64_t n, int64_t k, bool is_f32,
                                   bool zero_self, double* __restrict__ d64) {
    const int64_t q = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (q >= n * k) return;
    const bool self = zero_self && idx[q] == q / k;
    d64[q] = self ? 0.0 : (is_f32 ? static_cast<double>(dist[q]) : d_sqrt(d2[q]));
    if (self) dist[q] = 0.0f;
}

__global__ void dsqrt_kernel(const double* __restrict__ x, int64_t n, double* __restrict__ y) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) y[i] = d_sqrt(x[i]);
}

__global__ void expf_kernel(const float* __restrict__ x, int64_t n, bool fused, float* __restrict__ y) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < n) y[i] = exp_f32(x[i], fused);
}


// ---------------------------------------------------------------------------
// Slingshot deterministic cluster moments
// ---------------------------------------------------------------------------
//
// Composite (label, row) radix keys group labels while retaining the original
// row order inside every cluster. One thread scans each (cluster, coordinate) or
// (cluster, coordinate pair) segment. The total work is O(n*d + n*d*d), not
// O(k*n*d). Every reduction uses software binary80 arithmetic so that the
// results equal the x87 binary80 results on x86-64.

void slingshot_sort_segment_keys(
        const uint64_t* keys, uint64_t* sorted_keys, int64_t n, int end_bit,
        const torch::Device& device, cudaStream_t stream) {
    size_t temporary_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        nullptr, temporary_bytes, keys, sorted_keys, n, 0, end_bit, stream));
    torch::Tensor temporary =
        dev_bytes(static_cast<int64_t>(temporary_bytes), device);
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        temporary.data_ptr<uint8_t>(), temporary_bytes, keys, sorted_keys, n,
        0, end_bit, stream));
}

__global__ void slingshot_pack_labels_kernel(
        const int64_t* __restrict__ labels, int64_t n, int64_t k,
        int row_bits, uint64_t* __restrict__ packed_keys,
        int64_t* __restrict__ counts) {
    const int64_t row =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (row >= n) return;
    const int64_t label = labels[row];
    packed_keys[row] =
        (static_cast<uint64_t>(label + 1) << row_bits) |
        static_cast<uint64_t>(row);
    if (label >= 0 && label < k) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(counts + label), 1ULL);
    }
}

__global__ void slingshot_segment_offsets_kernel(
        const int64_t* __restrict__ counts, int64_t n, int64_t k,
        int64_t* __restrict__ offsets) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t observed = 0;
    for (int64_t cluster = 0; cluster < k; ++cluster)
        observed += counts[cluster];
    int64_t cursor = n - observed;
    offsets[0] = cursor;
    for (int64_t cluster = 0; cluster < k; ++cluster) {
        cursor += counts[cluster];
        offsets[cluster + 1] = cursor;
    }
}

__global__ void slingshot_cluster_covariance_kernel(
        const double* __restrict__ x,
        const uint64_t* __restrict__ sorted_keys, uint64_t row_mask,
        const int64_t* __restrict__ offsets,
        const double* __restrict__ centers, int64_t k, int64_t dimensions,
        double* __restrict__ covariance) {
    const int64_t output =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (output >= k * dimensions * dimensions) return;
    const int64_t matrix_size = dimensions * dimensions;
    const int64_t cluster = output / matrix_size;
    const int64_t within = output - cluster * matrix_size;
    const int64_t row_coordinate = within / dimensions;
    const int64_t column_coordinate = within - row_coordinate * dimensions;
    if (column_coordinate > row_coordinate) return;
    const int64_t begin = offsets[cluster];
    const int64_t end = offsets[cluster + 1];
    if (end - begin <= 1) {
        const double invalid = nan("");
        covariance[output] = invalid;
        covariance[cluster * matrix_size +
                   column_coordinate * dimensions + row_coordinate] = invalid;
        return;
    }
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    const double row_center =
        centers[cluster * dimensions + row_coordinate];
    const double column_center =
        centers[cluster * dimensions + column_coordinate];
    for (int64_t position = begin; position < end; ++position) {
        const int64_t data_row = static_cast<int64_t>(
            sorted_keys[position] & row_mask);
        const double left = d_sub(
            x[data_row * dimensions + row_coordinate], row_center);
        const double right = d_sub(
            x[data_row * dimensions + column_coordinate], column_center);
        sum = slingshot_ext80::add(
            sum,
            slingshot_ext80::multiply(
                slingshot_ext80::from_double(left),
                slingshot_ext80::from_double(right)));
    }
    // The binary80 sum (the product of the centered rows with themselves) is rounded
    // to binary64 before the division by n_c - 1, which matches the reference results.
    const double value = d_div(
        slingshot_ext80::to_double(sum),
        static_cast<double>(end - begin - 1));
    covariance[output] = value;
    covariance[cluster * matrix_size +
               column_coordinate * dimensions + row_coordinate] = value;
}

// ---------------------------------------------------------------------------
// Slingshot dense-membership preprocessing and OpenBLAS-compatible moments
// ---------------------------------------------------------------------------

__global__ void slingshot_soft_row_sums_kernel(
        const double* __restrict__ membership, int64_t cells,
        int64_t clusters, double* __restrict__ row_sums,
        int* __restrict__ status) {
    const int64_t row =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (row >= cells) return;
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    bool invalid = false;
    for (int64_t cluster = 0; cluster < clusters; ++cluster) {
        const double value = membership[row * clusters + cluster];
        invalid = invalid || !isfinite(value) || value < 0.0;
        sum = slingshot_ext80::add_double(sum, value);
    }
    const double row_sum = slingshot_ext80::to_double(sum);
    row_sums[row] = row_sum;
    if (invalid) atomicOr(status, 1);
    if (row_sum > 1.0) atomicOr(status, 2);
    if (!(row_sum > 0.0)) atomicOr(status, 4);
}

__global__ void slingshot_soft_normalize_stored_kernel(
        double* __restrict__ membership,
        const double* __restrict__ row_sums,
        int64_t cells, int64_t clusters) {
    const int64_t index =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (index >= cells * clusters) return;
    membership[index] = d_div(
        membership[index], row_sums[index / clusters]);
}

__global__ void slingshot_soft_topology_kernel(
        const double* __restrict__ stored, int64_t cells,
        int64_t clusters, double* __restrict__ topology,
        bool* __restrict__ observed) {
    const int64_t row =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (row >= cells) return;
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    for (int64_t cluster = 0; cluster < clusters; ++cluster) {
        sum = slingshot_ext80::add_double(
            sum, stored[row * clusters + cluster]);
    }
    const double row_sum = slingshot_ext80::to_double(sum);
    const bool keep = row_sum > 0.0;
    observed[row] = keep;
    for (int64_t cluster = 0; cluster < clusters; ++cluster) {
        const int64_t index = row * clusters + cluster;
        topology[index] = keep ? d_div(stored[index], row_sum) : stored[index];
    }
}

__global__ void slingshot_soft_weight_sums_kernel(
        const double* __restrict__ membership, int64_t cells,
        int64_t clusters, double* __restrict__ weight_sums) {
    const int64_t cluster =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (cluster >= clusters) return;
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    for (int64_t row = 0; row < cells; ++row) {
        sum = slingshot_ext80::add_double(
            sum, membership[row * clusters + cluster]);
    }
    weight_sums[cluster] = slingshot_ext80::to_double(sum);
}

__global__ void slingshot_soft_weighted_centers_kernel(
        const double* __restrict__ x,
        const double* __restrict__ membership,
        const double* __restrict__ weight_sums,
        int64_t cells, int64_t dimensions, int64_t clusters,
        double* __restrict__ centers) {
    const int64_t output =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (output >= clusters * dimensions) return;
    const int64_t cluster = output / dimensions;
    const int64_t coordinate = output - cluster * dimensions;
    const double denominator = weight_sums[cluster];
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    for (int64_t row = 0; row < cells; ++row) {
        const double normalized = d_div(
            membership[row * clusters + cluster], denominator);
        const double product = d_mul(
            x[row * dimensions + coordinate], normalized);
        sum = slingshot_ext80::add_double(sum, product);
    }
    centers[output] = slingshot_ext80::to_double(sum);
}

__global__ void slingshot_soft_table_keys_kernel(
        const double* __restrict__ membership,
        const bool* __restrict__ observed,
        int64_t cells, int64_t clusters,
        uint64_t* __restrict__ keys,
        uint8_t* __restrict__ flags) {
    const int64_t index =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (index >= cells * clusters) return;
    const double value = membership[index];
    keys[index] = value == 0.0
        ? UINT64_C(0)
        : static_cast<uint64_t>(__double_as_longlong(value));
    flags[index] = static_cast<uint8_t>(observed[index / clusters]);
}

__global__ void slingshot_soft_min_frequency_kernel(
        const uint64_t* __restrict__ sorted_keys, int64_t count,
        int64_t* __restrict__ minimum_frequency) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (count <= 0) {
        minimum_frequency[0] = 0;
        return;
    }
    int64_t minimum = count;
    int64_t run = 1;
    for (int64_t index = 1; index < count; ++index) {
        if (sorted_keys[index] == sorted_keys[index - 1]) {
            ++run;
        } else {
            minimum = min(minimum, run);
            run = 1;
        }
    }
    minimum_frequency[0] = min(minimum, run);
}

__global__ void slingshot_soft_covariance_openblas_kernel(
        const double* __restrict__ x,
        const double* __restrict__ topology_membership,
        const double* __restrict__ centers,
        const double* __restrict__ weight_sums,
        int64_t cells, int64_t dimensions, int64_t clusters,
        double* __restrict__ covariance) {
    const int64_t output =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    const int64_t matrix_size = dimensions * dimensions;
    if (output >= clusters * matrix_size) return;
    const int64_t cluster = output / matrix_size;
    const int64_t within = output - cluster * matrix_size;
    const int64_t left = within / dimensions;
    const int64_t right = within - left * dimensions;
    if (left > right) return;

    double total = 0.0;
    int64_t offset = 0;
    while (offset < cells) {
        const int64_t remaining = cells - offset;
        const int64_t block_size = remaining >= 1024
            ? 512
            : (remaining > 512 ? (remaining + 1) / 2 : remaining);
        double partial = 0.0;
        const int64_t tile_start = (right / 32) * 32;
        const int64_t tile_width =
            dimensions - tile_start < 32 ? dimensions - tile_start : 32;
        const bool split_lanes =
            tile_width >= 12 && tile_width <= 15 &&
            left >= tile_start + 8 && left <= tile_start + 11 &&
            right >= tile_start + 8 && right <= tile_start + 11;
        if (split_lanes) {
            double even = 0.0;
            double odd = 0.0;
            const int64_t paired = block_size & ~int64_t{1};
            for (int64_t index = 0; index < paired; index += 2) {
                const int64_t even_row = offset + index;
                const int64_t odd_row = even_row + 1;
                const double even_root = d_sqrt(
                    topology_membership[even_row * clusters + cluster]);
                const double odd_root = d_sqrt(
                    topology_membership[odd_row * clusters + cluster]);
                const double even_left = d_mul(
                    d_sub(x[even_row * dimensions + left],
                          centers[cluster * dimensions + left]),
                    even_root);
                const double even_right = d_mul(
                    d_sub(x[even_row * dimensions + right],
                          centers[cluster * dimensions + right]),
                    even_root);
                const double odd_left = d_mul(
                    d_sub(x[odd_row * dimensions + left],
                          centers[cluster * dimensions + left]),
                    odd_root);
                const double odd_right = d_mul(
                    d_sub(x[odd_row * dimensions + right],
                          centers[cluster * dimensions + right]),
                    odd_root);
                even = d_fma(even_left, even_right, even);
                odd = d_fma(odd_left, odd_right, odd);
            }
            partial = d_add(even, odd);
            if (block_size != paired) {
                const int64_t row = offset + block_size - 1;
                const double root = d_sqrt(
                    topology_membership[row * clusters + cluster]);
                const double lhs = d_mul(
                    d_sub(x[row * dimensions + left],
                          centers[cluster * dimensions + left]), root);
                const double rhs = d_mul(
                    d_sub(x[row * dimensions + right],
                          centers[cluster * dimensions + right]), root);
                partial = d_fma(lhs, rhs, partial);
            }
        } else {
            for (int64_t row = offset; row < offset + block_size; ++row) {
                const double root = d_sqrt(
                    topology_membership[row * clusters + cluster]);
                const double lhs = d_mul(
                    d_sub(x[row * dimensions + left],
                          centers[cluster * dimensions + left]), root);
                const double rhs = d_mul(
                    d_sub(x[row * dimensions + right],
                          centers[cluster * dimensions + right]), root);
                partial = d_fma(lhs, rhs, partial);
            }
        }
        total = d_add(total, partial);
        offset += block_size;
    }
    const double value = d_div(
        total, d_sub(weight_sums[cluster], 1.0));
    covariance[(cluster * dimensions + left) * dimensions + right] = value;
    covariance[(cluster * dimensions + right) * dimensions + left] = value;
}

// ---------------------------------------------------------------------------
// Slingshot ordering helpers
// ---------------------------------------------------------------------------

void slingshot_sort_double_pairs(
        const double* keys, double* sorted_keys,
        const int64_t* values, int64_t* sorted_values,
        int64_t n, const torch::Device& device, cudaStream_t stream) {
    size_t temporary_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, temporary_bytes, keys, sorted_keys, values, sorted_values,
        n, 0, 64, stream));
    torch::Tensor temporary =
        dev_bytes(static_cast<int64_t>(temporary_bytes), device);
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        temporary.data_ptr<uint8_t>(), temporary_bytes,
        keys, sorted_keys, values, sorted_values, n, 0, 64, stream));
}

__global__ void slingshot_curve_accessors_kernel(
        const double* __restrict__ raw_pseudotime,
        const double* __restrict__ weights,
        int64_t cells, int64_t lineages,
        double* __restrict__ probability_weights,
        double* __restrict__ averaged_pseudotime) {
    const int64_t cell =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (cell >= cells) return;

    // Each row is accumulated column by column in binary80 and rounded once to
    // binary64, which matches the reference row sums. Software binary80
    // gives the same results on CUDA.
    slingshot_ext80::Value row_total = slingshot_ext80::zero();
    for (int64_t lineage = 0; lineage < lineages; ++lineage) {
        row_total = slingshot_ext80::add_double(
            row_total, weights[cell * lineages + lineage]);
    }
    const double denominator = slingshot_ext80::to_double(row_total);
    if (denominator == 0.0 || isnan(denominator)) {
        // 0/0 gives the x86-64 SSE default NaN, the negative quiet "indefinite"
        // 0xfff8000000000000, and the reference results keep that payload
        // (weights divided by their row sums, and slingAvgPseudotime).
        const double nan =
            __longlong_as_double(static_cast<long long>(UINT64_C(0xfff8000000000000)));
        for (int64_t lineage = 0; lineage < lineages; ++lineage)
            probability_weights[cell * lineages + lineage] = nan;
        averaged_pseudotime[cell] = nan;
        return;
    }

    slingshot_ext80::Value weighted_total = slingshot_ext80::zero();
    for (int64_t lineage = 0; lineage < lineages; ++lineage) {
        const int64_t index = cell * lineages + lineage;
        const double probability = d_div(weights[index], denominator);
        probability_weights[index] = probability;
        const double contribution =
            d_mul(raw_pseudotime[index], probability);
        weighted_total = slingshot_ext80::add_double(
            weighted_total, contribution);
    }
    averaged_pseudotime[cell] =
        slingshot_ext80::to_double(weighted_total);
}

__global__ void slingshot_reference_linspace_kernel(
        double from, double to, int64_t count,
        double* __restrict__ output) {
    const int64_t index =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (index >= count) return;
    if (index == 0) {
        output[index] = from;
        return;
    }
    if (index == count - 1) {
        output[index] = to;
        return;
    }
    const double step = d_div(
        d_sub(to, from), static_cast<double>(count - 1));
    output[index] = d_add(
        from, d_mul(static_cast<double>(index), step));
}

__global__ void slingshot_curve_mean_kernel(
        const double* __restrict__ stacked,
        int64_t curves, int64_t values_per_curve,
        double* __restrict__ output) {
    const int64_t value =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (value >= values_per_curve) return;
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    for (int64_t curve = 0; curve < curves; ++curve) {
        sum = slingshot_ext80::add_double(
            sum, stacked[curve * values_per_curve + value]);
    }
    output[value] = slingshot_ext80::to_double(slingshot_ext80::divide(
        sum, slingshot_ext80::from_double(static_cast<double>(curves))));
}

__global__ void slingshot_ext80_arithmetic_kernel(
        const double* __restrict__ left,
        const double* __restrict__ right,
        int64_t count, double* __restrict__ output) {
    const int64_t index =
        blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (index >= count) return;
    const slingshot_ext80::Value a =
        slingshot_ext80::from_double(left[index]);
    const slingshot_ext80::Value b =
        slingshot_ext80::from_double(right[index]);
    output[index * 4] =
        slingshot_ext80::to_double(slingshot_ext80::add(a, b));
    output[index * 4 + 1] =
        slingshot_ext80::to_double(slingshot_ext80::subtract(a, b));
    output[index * 4 + 2] =
        slingshot_ext80::to_double(slingshot_ext80::multiply(a, b));
    output[index * 4 + 3] =
        slingshot_ext80::to_double(slingshot_ext80::divide(a, b));
}

__global__ void slingshot_ext80_prefix_kernel(
        const double* __restrict__ values,
        int64_t count, double* __restrict__ output) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    slingshot_ext80::Value sum = slingshot_ext80::zero();
    for (int64_t index = 0; index < count; ++index) {
        sum = slingshot_ext80::add_double(sum, values[index]);
        output[index] = slingshot_ext80::to_double(sum);
    }
}

// ---------------------------------------------------------------------------
// CUDA-native sparse symmetric eigensolver
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void lanczos_initial_kernel(double* __restrict__ v, int64_t n, uint64_t seed) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const uint64_t bits = splitmix64(seed ^ static_cast<uint64_t>(i));
    // Deterministic nonzero vector in (-0.5, 0.5).  The Krylov subspace, not
    // a host RNG, determines the converged eigenpairs.
    v[i] = static_cast<double>(bits >> 11) * 0x1.0p-53 - 0.5;
}

template <typename T>
__global__ void csr_spmv_lanczos_kernel(const int64_t* __restrict__ indptr,
                                        const int64_t* __restrict__ indices,
                                        const T* __restrict__ data,
                                        const double* __restrict__ x,
                                        int64_t n, double* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    double sum = 0.0;
    for (int64_t e = indptr[row] + lane; e < indptr[row + 1]; e += 32)
        sum += static_cast<double>(data[e]) * x[indices[e]];
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) y[row] = sum;
}

__global__ void lanczos_recurrence_kernel(double* __restrict__ w,
                                           const double* __restrict__ v,
                                           const double* __restrict__ vprev,
                                           const double* __restrict__ alpha,
                                           const double* __restrict__ beta_prev,
                                           int64_t n, bool has_prev) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    double z = w[i] - (*alpha) * v[i];
    if (has_prev) z -= (*beta_prev) * vprev[i];
    w[i] = z;
}

__global__ void normalize_vector_kernel(const double* __restrict__ x,
                                        const double* __restrict__ norm,
                                        int64_t n, double* __restrict__ y) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double d = *norm;
    y[i] = d > 1.0e-300 ? x[i] / d : 0.0;
}

__global__ void build_tridiagonal_kernel(const double* __restrict__ alpha,
                                         const double* __restrict__ beta,
                                         int m, double* __restrict__ H) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= m * m) return;
    const int row = q % m;
    const int col = q / m;
    double v = 0.0;
    if (row == col) v = alpha[row];
    else if (row + 1 == col) v = beta[row];
    else if (col + 1 == row) v = beta[col];
    H[row + col * m] = v;
}

constexpr int LANCZOS_MAX_COMPONENTS = 64;
constexpr int LANCZOS_MAX_SUBSPACE = 2048;

__global__ void select_ritz_kernel(const double* __restrict__ all_evals,
                                   const double* __restrict__ all_evecs,
                                   const double* __restrict__ beta,
                                   int m, int k, double* __restrict__ evals,
                                   double* __restrict__ Y,
                                   double* __restrict__ residuals) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int selected[LANCZOS_MAX_COMPONENTS];
    for (int c = 0; c < k; ++c) {
        int best = -1;
        double best_abs = -1.0;
        for (int j = 0; j < m; ++j) {
            bool used = false;
            for (int p = 0; p < c; ++p) used = used || selected[p] == j;
            if (used) continue;
            const double a = fabs(all_evals[j]);
            if (a > best_abs || (a == best_abs && (best < 0 || all_evals[j] > all_evals[best]))) {
                best = j;
                best_abs = a;
            }
        }
        selected[c] = best;
    }
    // Scanpy exposes selected eigenvalues in decreasing algebraic
    // order, independently of the leading-magnitude selection criterion.
    for (int i = 1; i < k; ++i) {
        const int v = selected[i];
        int j = i;
        while (j > 0 && all_evals[selected[j - 1]] < all_evals[v]) {
            selected[j] = selected[j - 1];
            --j;
        }
        selected[j] = v;
    }
    for (int c = 0; c < k; ++c) {
        const int src = selected[c];
        evals[c] = all_evals[src];
        residuals[c] = fabs(beta[m - 1] * all_evecs[(m - 1) + src * m]);
        for (int r = 0; r < m; ++r) Y[r + c * m] = all_evecs[r + src * m];
    }
}

__global__ void colmajor_to_rowmajor_kernel(const double* __restrict__ in,
                                             int64_t n, int k,
                                             double* __restrict__ out) {
    const int64_t q = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (q >= n * k) return;
    const int64_t row = q / k;
    const int col = static_cast<int>(q - row * k);
    out[q] = in[row + static_cast<int64_t>(col) * n];
}

__global__ void paga_count_kernel(const int64_t* __restrict__ indices,
                                  const int64_t* __restrict__ labels,
                                  int64_t n, int64_t k, int64_t nc,
                                  int64_t* __restrict__ sizes,
                                  unsigned long long* __restrict__ directed,
                                  int* __restrict__ status) {
    const int64_t q = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (q < n) {
        const int64_t label = labels[q];
        if (label < 0 || label >= nc) {
            atomicOr(status, 2);
        } else {
            atomicAdd(reinterpret_cast<unsigned long long*>(sizes + label), 1ULL);
        }
        // Scanpy _has_self_column: some row must start with the cell itself.
        if (indices[q * k] == q) atomicOr(status, 1);
    }
    if (q >= n * k) return;
    const int64_t row = q / k;
    // Scanpy _remove_self_column drops the first column of every row, so a
    // duplicated cell sorted before the query is dropped and the query stays
    // as a self-loop; zero-distance neighbors remain graph edges.
    if (q - row * k == 0) return;
    const int64_t col = indices[q];
    if (col < 0 || col >= n) {
        atomicOr(status, 4);
        return;
    }
    const int64_t a = labels[row];
    const int64_t b = labels[col];
    if (a < 0 || a >= nc || b < 0 || b >= nc) return;
    if (a != b) atomicOr(status, 8);
    atomicAdd(directed + a * nc + b, 1ULL);
}

__global__ void paga_scale_kernel(const unsigned long long* __restrict__ directed,
                                  const int64_t* __restrict__ sizes,
                                  int64_t n, int64_t nc,
                                  double* __restrict__ conn) {
    const int64_t q = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (q >= nc * nc) return;
    const int64_t i = q / nc;
    const int64_t j = q - i * nc;
    if (i == j) {
        conn[q] = 0.0;
        return;
    }
    unsigned long long es_i = directed[i * nc + i];
    unsigned long long es_j = directed[j * nc + j];
    for (int64_t c = 0; c < nc; ++c) {
        if (c != i) es_i += directed[i * nc + c];
        if (c != j) es_j += directed[j * nc + c];
    }
    const double observed = static_cast<double>(directed[i * nc + j] + directed[j * nc + i]);
    const double expected = n > 1
        ? (static_cast<double>(es_i) * static_cast<double>(sizes[j])
           + static_cast<double>(es_j) * static_cast<double>(sizes[i]))
              / static_cast<double>(n - 1)
        : 0.0;
    conn[q] = expected != 0.0 ? fmin(observed / expected, 1.0) : (observed != 0.0 ? 1.0 : 0.0);
}

// Kruskal keys of SciPy minimum_spanning_tree on 1 / connectivities: the
// inverse weight of each stored (positive) entry, +inf for absent entries so
// that the stable radix sort keeps row-major order among equal weights and
// places absent entries last.
__global__ void paga_inverse_kernel(const double* __restrict__ conn, int64_t m,
                                    double* __restrict__ inverse,
                                    int64_t* __restrict__ order) {
    const int64_t q = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (q >= m) return;
    const double w = conn[q];
    inverse[q] = w > 0.0 ? 1.0 / w : __longlong_as_double(0x7ff0000000000000LL);
    order[q] = q;
}

// SciPy uses Kruskal with a stable weight sort. The sorted indices come from
// the CUB stable radix sort on the device, and this small serial control
// kernel applies the same union-find rule without transferring the cluster
// graph to the host.
__global__ void paga_kruskal_kernel(const double* __restrict__ conn,
                                    const int64_t* __restrict__ order,
                                    int64_t n_entries, int64_t nc,
                                    int64_t* __restrict__ predecessor,
                                    int64_t* __restrict__ rank,
                                    double* __restrict__ tree) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int64_t i = 0; i < nc; ++i) {
        predecessor[i] = i;
        rank[i] = 0;
    }

    int64_t accepted = 0;
    for (int64_t position = 0; position < n_entries; ++position) {
        const int64_t edge = order[position];
        if (!(conn[edge] > 0.0)) continue;
        const int64_t row = edge / nc;
        const int64_t col = edge - row * nc;
        int64_t root_a = row;
        int64_t root_b = col;
        while (predecessor[root_a] != root_a) root_a = predecessor[root_a];
        while (predecessor[root_b] != root_b) root_b = predecessor[root_b];
        if (root_a == root_b) continue;

        tree[edge] = conn[edge];
        ++accepted;
        if (rank[root_a] > rank[root_b]) {
            predecessor[root_b] = root_a;
        } else if (rank[root_a] < rank[root_b]) {
            predecessor[root_a] = root_b;
        } else {
            predecessor[root_b] = root_a;
            ++rank[root_a];
        }
        if (accepted == nc - 1) return;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// host entry points
// ---------------------------------------------------------------------------


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_cluster_moments_cuda(const torch::Tensor& x,
                               const torch::Tensor& labels,
                               int64_t n_clusters) {
    TORCH_CHECK(x.is_cuda() && labels.is_cuda(),
                "Slingshot moment inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == labels.device(),
                "Slingshot moment inputs must use one CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat64 && x.dim() == 2,
                "Slingshot coordinates must be a float64 matrix");
    TORCH_CHECK(labels.scalar_type() == torch::kInt64 && labels.dim() == 1 &&
                    labels.numel() == x.size(0),
                "Slingshot labels must be an int64 vector with one entry per row");
    TORCH_CHECK(n_clusters >= 1 &&
                    n_clusters <= std::numeric_limits<int32_t>::max() - 1,
                "invalid number of Slingshot clusters");
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor coordinates = x.contiguous();
    torch::Tensor codes = labels.contiguous();
    const int64_t n = coordinates.size(0);
    const int64_t dimensions = coordinates.size(1);
    TORCH_CHECK(n >= 1 && dimensions >= 1,
                "Slingshot moment inputs must be nonempty");
    TORCH_CHECK(dimensions <= std::numeric_limits<int64_t>::max() / dimensions &&
                    n_clusters <=
                        std::numeric_limits<int64_t>::max() /
                            (dimensions * dimensions),
                "Slingshot covariance dimensions overflow int64");
    int row_bits = 0;
    uint64_t row_span = 1;
    while (row_span < static_cast<uint64_t>(n)) {
        ++row_bits;
        row_span <<= 1;
    }
    int label_bits = 0;
    uint64_t label_span = 1;
    while (label_span < static_cast<uint64_t>(n_clusters + 1)) {
        ++label_bits;
        label_span <<= 1;
    }
    TORCH_CHECK(row_bits + label_bits <= 63,
                "Slingshot label-row radix keys exceed 63 bits");
    const uint64_t row_mask = row_span - 1;
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    {
        // The blocks of the moments, refused before they are made when the device cannot hold them beside what the
        // call holds: the counts and offsets of the codes, the packed and the sorted keys with the temporary storage
        // of their sort, the centers and covariances, the order of the rows, the gathered rows and the unit weights of
        // the largest cluster (at most one for each row).
        size_t sort_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
            nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr), n, 0,
            row_bits + label_bits, stream));
        memory::require_blocks_room(
            "Slingshot: the cluster moments of " + std::to_string(n) + " cells",
            {8 * n_clusters, 8 * (n_clusters + 1), 8 * n, 8 * n, static_cast<int64_t>(sort_bytes),
             8 * n_clusters * dimensions, 8 * n_clusters * dimensions * dimensions, 8 * n, 8 * n * dimensions, 8 * n},
            coordinates.device().index(), "", ". Use a device with more memory or device='cpu'");
    }
    const auto int_options =
        coordinates.options().dtype(torch::kInt64);
    torch::Tensor counts = torch::zeros({n_clusters}, int_options);
    torch::Tensor offsets = torch::empty({n_clusters + 1}, int_options);
    torch::Tensor packed_keys = torch::empty({n}, int_options);
    torch::Tensor sorted_keys = torch::empty({n}, int_options);

    slingshot_pack_labels_kernel<<<grid1d(n, 256), 256, 0, stream>>>(
        codes.data_ptr<int64_t>(), n, n_clusters, row_bits,
        reinterpret_cast<uint64_t*>(packed_keys.data_ptr<int64_t>()),
        counts.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    slingshot_segment_offsets_kernel<<<1, 1, 0, stream>>>(
        counts.data_ptr<int64_t>(), n, n_clusters,
        offsets.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    slingshot_sort_segment_keys(
        reinterpret_cast<const uint64_t*>(packed_keys.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(sorted_keys.data_ptr<int64_t>()), n,
        row_bits + label_bits, coordinates.device(), stream);

    torch::Tensor centers = torch::empty(
        {n_clusters, dimensions}, coordinates.options());
    torch::Tensor covariance = torch::empty(
        {n_clusters, dimensions, dimensions}, coordinates.options());
    const int64_t center_outputs = n_clusters * dimensions;
    const int64_t covariance_outputs =
        center_outputs * dimensions;
    // Centers: the weighted column means with the cluster
    // indicator as weights, computed by tnx_traj::curve::weighted_column_means_cuda
    // with unit weights on the rows of each cluster, which the stable order of the
    // codes gathers in row order on the device (unclustered rows, code -1, come
    // first): the rows of the sorted keys (code + 1, row), the order of a stable sort
    // of the codes.
    {
        torch::Tensor order = at::bitwise_and(sorted_keys, static_cast<int64_t>(row_mask));
        torch::Tensor gathered = coordinates.index_select(0, order).contiguous();
        torch::Tensor host_counts = counts.to(torch::kCPU);
        const int64_t* count_values = host_counts.data_ptr<int64_t>();
        int64_t clustered = 0;
        int64_t largest = 0;
        for (int64_t cluster = 0; cluster < n_clusters; ++cluster) {
            clustered += count_values[cluster];
            largest = std::max(largest, count_values[cluster]);
        }
        torch::Tensor unit_weights = torch::ones(
            {std::max<int64_t>(largest, 1)}, coordinates.options());
        const tnx_traj::DeviceAllocator allocator =
            tnx_pt::bridge::device_allocator();
        int64_t start = n - clustered;
        for (int64_t cluster = 0; cluster < n_clusters; ++cluster) {
            const tnx_traj::Status status =
                tnx_traj::curve::weighted_column_means_cuda(
                    gathered.data_ptr<double>() + start * dimensions,
                    count_values[cluster], dimensions,
                    unit_weights.data_ptr<double>(),
                    centers.data_ptr<double>() + cluster * dimensions, stream,
                    allocator);
            tnx_pt::bridge::check(status, tnx_traj::Diagnostics{},
                                     "Slingshot cluster centers");
            start += count_values[cluster];
        }
    }
    slingshot_cluster_covariance_kernel<<<
        grid1d(covariance_outputs, 256), 256, 0, stream>>>(
        coordinates.data_ptr<double>(),
        reinterpret_cast<const uint64_t*>(sorted_keys.data_ptr<int64_t>()),
        row_mask, offsets.data_ptr<int64_t>(), centers.data_ptr<double>(),
        n_clusters, dimensions, covariance.data_ptr<double>());
    TNX_CUDA_CHECK();
    return {centers, covariance, counts};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_prepare_soft_membership_cuda(
        const torch::Tensor& membership, int64_t n_clusters) {
    TORCH_CHECK(membership.is_cuda() && membership.scalar_type() == torch::kFloat64 &&
                    membership.dim() == 2 && membership.size(0) > 0 &&
                    membership.size(1) == n_clusters && n_clusters > 0,
                "invalid Slingshot CUDA soft membership matrix");
    const c10::cuda::CUDAGuard guard(membership.device());
    torch::Tensor input = membership.contiguous();
    const int64_t cells = input.size(0);
    TORCH_CHECK(cells <= std::numeric_limits<int64_t>::max() / n_clusters,
                "Slingshot soft membership dimensions overflow int64");
    const int64_t values = cells * n_clusters;
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // (refused before it allocates when the device cannot hold the row sums, the status, the stored and the topology
    // memberships and the flags of the observed cells beside what the call holds)
    memory::require_blocks_room("Slingshot: the memberships of " + std::to_string(cells) + " cells",
                                {8 * cells, 4, 8 * values, 8 * values, cells}, input.device().index(), "",
                                ". Use a device with more memory or device='cpu'");
    torch::Tensor row_sums = torch::empty({cells}, input.options());
    torch::Tensor status = torch::zeros(
        {1}, input.options().dtype(torch::kInt32));
    slingshot_soft_row_sums_kernel<<<
        grid1d(cells, 256), 256, 0, stream>>>(
            input.data_ptr<double>(), cells, n_clusters,
            row_sums.data_ptr<double>(), status.data_ptr<int>());
    TNX_CUDA_CHECK();
    const int flags = to_host(status.data_ptr<int>(), stream);
    TORCH_CHECK_VALUE((flags & 1) == 0,
                      "cluster membership must be finite and non-negative");
    const bool normalize_stored = (flags & 2) != 0;
    TORCH_CHECK_VALUE(!normalize_stored || (flags & 4) == 0,
                      "normalizing memberships with an empty row would produce "
                      "nonfinite reference weights");

    torch::Tensor stored = input.clone();
    if (normalize_stored) {
        slingshot_soft_normalize_stored_kernel<<<
            grid1d(values, 256), 256, 0, stream>>>(
                stored.data_ptr<double>(), row_sums.data_ptr<double>(),
                cells, n_clusters);
        TNX_CUDA_CHECK();
    }
    torch::Tensor topology = torch::empty_like(stored);
    torch::Tensor observed = torch::empty(
        {cells}, stored.options().dtype(torch::kBool));
    slingshot_soft_topology_kernel<<<
        grid1d(cells, 256), 256, 0, stream>>>(
            stored.data_ptr<double>(), cells, n_clusters,
            topology.data_ptr<double>(), observed.data_ptr<bool>());
    TNX_CUDA_CHECK();
    return {stored, topology, observed};
}

std::tuple<torch::Tensor, torch::Tensor>
slingshot_weighted_centers_cuda(const torch::Tensor& x,
                                const torch::Tensor& membership) {
    TORCH_CHECK(x.is_cuda() && membership.is_cuda() &&
                    x.device() == membership.device(),
                "Slingshot soft center inputs must use one CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat64 && x.dim() == 2 &&
                    membership.scalar_type() == torch::kFloat64 &&
                    membership.dim() == 2 &&
                    membership.size(0) == x.size(0),
                "invalid Slingshot CUDA weighted-center inputs");
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor coordinates = x.contiguous();
    torch::Tensor weights = membership.contiguous();
    const int64_t cells = coordinates.size(0);
    const int64_t dimensions = coordinates.size(1);
    const int64_t clusters = weights.size(1);
    TORCH_CHECK(cells > 0 && dimensions > 0 && clusters > 0 &&
                    clusters <= std::numeric_limits<int64_t>::max() / dimensions,
                "invalid Slingshot CUDA weighted-center dimensions");
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor sums = torch::empty({clusters}, coordinates.options());
    torch::Tensor centers = torch::empty(
        {clusters, dimensions}, coordinates.options());
    slingshot_soft_weight_sums_kernel<<<
        grid1d(clusters, 256), 256, 0, stream>>>(
            weights.data_ptr<double>(), cells, clusters,
            sums.data_ptr<double>());
    TNX_CUDA_CHECK();
    TORCH_CHECK_VALUE((torch::isfinite(sums) & (sums > 0.0)).all().item<bool>(),
                      "every membership column must have positive finite weight");
    slingshot_soft_weighted_centers_kernel<<<
        grid1d(clusters * dimensions, 256), 256, 0, stream>>>(
            coordinates.data_ptr<double>(), weights.data_ptr<double>(),
            sums.data_ptr<double>(), cells, dimensions, clusters,
            centers.data_ptr<double>());
    TNX_CUDA_CHECK();
    return {centers, sums};
}

int64_t slingshot_soft_table_min_frequency_cuda(
        const torch::Tensor& membership, const torch::Tensor& observed) {
    TORCH_CHECK(membership.is_cuda() && observed.is_cuda() &&
                    membership.device() == observed.device(),
                "Slingshot soft table inputs must use one CUDA device");
    TORCH_CHECK(membership.scalar_type() == torch::kFloat64 &&
                    membership.dim() == 2 &&
                    observed.scalar_type() == torch::kBool &&
                    observed.dim() == 1 &&
                    observed.numel() == membership.size(0),
                "invalid Slingshot CUDA soft table inputs");
    const c10::cuda::CUDAGuard guard(membership.device());
    torch::Tensor weights = membership.contiguous();
    torch::Tensor keep = observed.contiguous();
    const int64_t cells = weights.size(0);
    const int64_t clusters = weights.size(1);
    TORCH_CHECK(cells > 0 && clusters > 0 &&
                    cells <= std::numeric_limits<int64_t>::max() / clusters,
                "invalid Slingshot CUDA soft table dimensions");
    const int64_t count = cells * clusters;
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    {
        // The blocks of the table, refused before they are made when the device cannot hold them beside what the call
        // holds: the keys and flags of the entries, the selected keys with the count and the temporary storage of the
        // selection, their sorted copy with the temporary storage of the sort (at most every entry) and the minimum.
        size_t sort_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr),
                                                      static_cast<uint64_t*>(nullptr), count, 0, 64, stream));
        memory::require_blocks_room(
            "Slingshot: the membership table of " + std::to_string(cells) + " cells",
            {8 * count, count, 8 * count, 8, static_cast<int64_t>(select_flagged_bytes<uint64_t>(count, stream)),
             8 * count, static_cast<int64_t>(sort_bytes), 8},
            weights.device().index(), "", ". Use a device with more memory or device='cpu'");
    }
    const auto key_options = weights.options().dtype(torch::kInt64);
    torch::Tensor keys = torch::empty({count}, key_options);
    torch::Tensor flags = torch::empty(
        {count}, weights.options().dtype(torch::kUInt8));
    slingshot_soft_table_keys_kernel<<<
        grid1d(count, 256), 256, 0, stream>>>(
            weights.data_ptr<double>(), keep.data_ptr<bool>(), cells, clusters,
            reinterpret_cast<uint64_t*>(keys.data_ptr<int64_t>()),
            flags.data_ptr<uint8_t>());
    TNX_CUDA_CHECK();
    torch::Tensor selected = torch::empty_like(keys);
    const int64_t selected_count = select_flagged<uint64_t>(
        reinterpret_cast<const uint64_t*>(keys.data_ptr<int64_t>()),
        flags.data_ptr<uint8_t>(),
        reinterpret_cast<uint64_t*>(selected.data_ptr<int64_t>()),
        count, weights.device(), stream);
    TORCH_CHECK(selected_count > 0,
                "soft membership table must not be empty");
    torch::Tensor sorted = torch::empty({selected_count}, key_options);
    slingshot_sort_segment_keys(
        reinterpret_cast<const uint64_t*>(selected.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(sorted.data_ptr<int64_t>()),
        selected_count, 64, weights.device(), stream);
    torch::Tensor minimum = torch::empty({1}, key_options);
    slingshot_soft_min_frequency_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(sorted.data_ptr<int64_t>()),
        selected_count, minimum.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    return to_host(minimum.data_ptr<int64_t>(), stream);
}

torch::Tensor slingshot_soft_covariance_cuda(
        const torch::Tensor& x, const torch::Tensor& topology_membership,
        const torch::Tensor& centers, const torch::Tensor& weight_sums) {
    TORCH_CHECK(x.is_cuda() && topology_membership.is_cuda() &&
                    centers.is_cuda() && weight_sums.is_cuda() &&
                    x.device() == topology_membership.device() &&
                    x.device() == centers.device() &&
                    x.device() == weight_sums.device(),
                "Slingshot soft covariance inputs must use one CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat64 && x.dim() == 2 &&
                    topology_membership.scalar_type() == torch::kFloat64 &&
                    topology_membership.dim() == 2 &&
                    topology_membership.size(0) == x.size(0) &&
                    centers.scalar_type() == torch::kFloat64 &&
                    centers.dim() == 2 && centers.size(1) == x.size(1) &&
                    weight_sums.scalar_type() == torch::kFloat64 &&
                    weight_sums.dim() == 1 &&
                    weight_sums.numel() == topology_membership.size(1) &&
                    centers.size(0) == topology_membership.size(1),
                "invalid Slingshot CUDA soft covariance inputs");
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor coordinates = x.contiguous();
    torch::Tensor weights = topology_membership.contiguous();
    torch::Tensor center_values = centers.contiguous();
    torch::Tensor sums = weight_sums.contiguous();
    const int64_t cells = coordinates.size(0);
    const int64_t dimensions = coordinates.size(1);
    const int64_t clusters = weights.size(1);
    TORCH_CHECK(cells > 0 && dimensions > 0 && dimensions <= 64 &&
                    clusters > 0,
                "Slingshot soft covariance is validated for 1 to 64 dimensions");
    // A column whose normalized memberships sum to one has no weighted covariance.
    TORCH_CHECK_VALUE(!(sums == 1.0).any().item<bool>(),
                      "membership: the normalized memberships of a cluster sum to one (for "
                      "example a single cell that belongs to that cluster only), so its weighted "
                      "covariance has zero degrees of freedom. Give the cluster more cells or use "
                      "dist_method='simple'");
    TORCH_CHECK(dimensions <= std::numeric_limits<int64_t>::max() / dimensions &&
                    clusters <= std::numeric_limits<int64_t>::max() /
                        (dimensions * dimensions),
                "Slingshot soft covariance dimensions overflow int64");
    torch::Tensor covariance = torch::empty(
        {clusters, dimensions, dimensions}, coordinates.options());
    const int64_t outputs = clusters * dimensions * dimensions;
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    slingshot_soft_covariance_openblas_kernel<<<
        grid1d(outputs, 256), 256, 0, stream>>>(
            coordinates.data_ptr<double>(), weights.data_ptr<double>(),
            center_values.data_ptr<double>(), sums.data_ptr<double>(),
            cells, dimensions, clusters, covariance.data_ptr<double>());
    TNX_CUDA_CHECK();
    return covariance;
}

torch::Tensor slingshot_openblas_dsyrk_cuda(
        const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat64 &&
                    x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0,
                "invalid CUDA DSYRK diagnostic matrix");
    torch::Tensor coordinates = x.contiguous();
    torch::Tensor membership = torch::ones(
        {coordinates.size(0), 1}, coordinates.options());
    torch::Tensor centers = torch::zeros(
        {1, coordinates.size(1)}, coordinates.options());
    torch::Tensor sums = torch::full(
        {1}, 2.0, coordinates.options());
    return slingshot_soft_covariance_cuda(
               coordinates, membership, centers, sums)
        .index({0});
}

std::vector<int64_t> slingshot_stable_order_blocks(int64_t count) {
    size_t temporary_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, temporary_bytes, static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
        static_cast<const int64_t*>(nullptr), static_cast<int64_t*>(nullptr), count, 0, 64, cudaStream_t{}));
    return {8 * count, 8 * count, 8 * count, static_cast<int64_t>(temporary_bytes)};
}

torch::Tensor slingshot_stable_nonnegative_order_cuda(
        const torch::Tensor& values) {
    TORCH_CHECK(values.is_cuda() && values.dim() == 1,
                "Slingshot ordering input must be a CUDA vector");
    const c10::cuda::CUDAGuard guard(values.device());
    torch::Tensor vc = values.to(torch::kFloat64).contiguous();
    const int64_t count = vc.numel();
    torch::Tensor original_order = torch::arange(
        count, vc.options().dtype(torch::kInt64));
    torch::Tensor order = torch::empty_like(original_order);
    torch::Tensor sorted_values = torch::empty_like(vc);
    slingshot_sort_double_pairs(
        vc.data_ptr<double>(), sorted_values.data_ptr<double>(),
        original_order.data_ptr<int64_t>(), order.data_ptr<int64_t>(),
        count, values.device(), at::cuda::getCurrentCUDAStream());
    return order;
}

namespace {

// The ordered key of a float64 value (see pseudotime_ops.h): the key of the radix sort, with -0
// taken as +0 as the sort takes it.
__device__ __forceinline__ unsigned long long slingshot_ordered_key(double value) {
    const unsigned long long high = 0x8000000000000000ULL;
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(value));
    const unsigned long long key = (bits & high) ? ~bits : (bits ^ high);
    return key == ~high ? high : key;
}

// Byte `depth` of the keys whose higher bytes equal `prefix` (depth 0 to 7), counted in shared memory
// for each block (at most 2^32 - 1 entries a block) and added to the 64-bit counts.
__global__ void slingshot_key_histogram_kernel(const double* __restrict__ values, int64_t count, int depth,
                                               unsigned long long prefix,
                                               unsigned long long* __restrict__ bins) {
    __shared__ unsigned int local[256];
    for (int b = threadIdx.x; b < 256; b += blockDim.x) local[b] = 0u;
    __syncthreads();
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
        const unsigned long long key = slingshot_ordered_key(values[i]);
        if (depth > 0 && (key >> (64 - 8 * depth)) != prefix) continue;
        atomicAdd(&local[(key >> (56 - 8 * depth)) & 0xffULL], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x)
        if (local[b] != 0u) atomicAdd(&bins[b], static_cast<unsigned long long>(local[b]));
}

// The tiles of the key range selection: kSelectThreads threads of kSelectItems consecutive lineage-major entries.
constexpr int kSelectThreads = 256;
constexpr int kSelectItems = 8;
constexpr int64_t kSelectTile = int64_t{kSelectThreads} * kSelectItems;

// Whether the ordered key of lineage-major entry e = l * rows + i (at i * lineages + l of the row-major rows x
// lineages matrix) lies in [lo, hi].
__device__ __forceinline__ bool slingshot_key_in_range(const double* __restrict__ values, int64_t e, int64_t rows,
                                                       int64_t lineages, unsigned long long lo,
                                                       unsigned long long hi) {
    const int64_t l = e / rows;
    const unsigned long long key = slingshot_ordered_key(values[(e - l * rows) * lineages + l]);
    return key >= lo && key <= hi;
}

// The entries of each tile (block) whose ordered key lies in [lo, hi].
__global__ void slingshot_key_range_tile_counts_kernel(const double* __restrict__ values, int64_t rows,
                                                       int64_t lineages, unsigned long long lo,
                                                       unsigned long long hi, int64_t* __restrict__ counts) {
    using Reduce = cub::BlockReduce<int, kSelectThreads>;
    __shared__ typename Reduce::TempStorage storage;
    const int64_t entries = rows * lineages;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kSelectTile + static_cast<int64_t>(threadIdx.x) * kSelectItems;
    int found = 0;
    for (int k = 0; k < kSelectItems; ++k)
        if (base + k < entries && slingshot_key_in_range(values, base + k, rows, lineages, lo, hi)) ++found;
    const int total = Reduce(storage).Sum(found);
    if (threadIdx.x == 0) counts[blockIdx.x] = total;
}

// The entries of ranks first to first + limit - 1 (in increasing e) among those whose ordered key lies in [lo, hi],
// written as their e at their rank less first: a tile starts at the rank ends[tile] - counts[tile], and the threads of
// a tile take their entries in thread order.
__global__ void slingshot_key_range_tile_select_kernel(const double* __restrict__ values, int64_t rows,
                                                       int64_t lineages, unsigned long long lo,
                                                       unsigned long long hi, const int64_t* __restrict__ counts,
                                                       const int64_t* __restrict__ ends, int64_t first, int64_t limit,
                                                       int64_t* __restrict__ positions) {
    using Scan = cub::BlockScan<int, kSelectThreads>;
    __shared__ typename Scan::TempStorage storage;
    const int64_t tile_end = ends[blockIdx.x];
    const int64_t tile_start = tile_end - counts[blockIdx.x];
    if (tile_end <= first || tile_start >= first + limit) return;   // (the same for every thread of the block)
    const int64_t entries = rows * lineages;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kSelectTile + static_cast<int64_t>(threadIdx.x) * kSelectItems;
    unsigned int flags = 0u;
    int found = 0;
    for (int k = 0; k < kSelectItems; ++k)
        if (base + k < entries && slingshot_key_in_range(values, base + k, rows, lineages, lo, hi)) {
            flags |= 1u << k;
            ++found;
        }
    int offset = 0;
    Scan(storage).ExclusiveSum(found, offset);
    int64_t rank = tile_start + offset;
    for (int k = 0; k < kSelectItems; ++k)
        if (flags & (1u << k)) {
            if (rank >= first && rank < first + limit) positions[rank - first] = base + k;
            ++rank;
        }
}

}  // namespace

torch::Tensor slingshot_ordered_key_histogram_cuda(
        const torch::Tensor& values, int64_t depth, int64_t prefix) {
    TORCH_CHECK(values.is_cuda() && values.scalar_type() == torch::kFloat64 && values.is_contiguous() &&
                    depth >= 0 && depth < 8,
                "Slingshot key histogram: a contiguous CUDA float64 tensor and a byte 0 to 7 expected");
    const c10::cuda::CUDAGuard guard(values.device());
    const int64_t count = values.numel();
    torch::Tensor bins = torch::zeros({256}, values.options().dtype(torch::kInt64));
    if (count > 0) {
        // At most 65535 blocks (a launch bound); a block then counts at most count / 65535 + 4096 entries.
        const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>(65535, ceil_div(count, 256 * 16)));
        slingshot_key_histogram_kernel<<<static_cast<unsigned>(blocks), 256, 0,
                                         at::cuda::getCurrentCUDAStream()>>>(
            values.data_ptr<double>(), count, static_cast<int>(depth),
            static_cast<unsigned long long>(prefix),
            reinterpret_cast<unsigned long long*>(bins.data_ptr<int64_t>()));
        TNX_CUDA_CHECK();
    }
    return bins.to(torch::kCPU);
}

int64_t slingshot_ordered_key_tiles(int64_t entries) { return ceil_div(std::max<int64_t>(0, entries), kSelectTile); }

void slingshot_ordered_key_tile_counts_cuda(const torch::Tensor& values, int64_t lo, int64_t hi,
                                            torch::Tensor& counts) {
    TORCH_CHECK(values.is_cuda() && values.scalar_type() == torch::kFloat64 && values.dim() == 2 &&
                    values.is_contiguous() && counts.is_cuda() && counts.scalar_type() == torch::kInt64 &&
                    counts.numel() == slingshot_ordered_key_tiles(values.numel()),
                "Slingshot key ranges: a contiguous CUDA float64 matrix and an int64 count for each tile expected");
    const c10::cuda::CUDAGuard guard(values.device());
    const int64_t tiles = counts.numel();
    if (tiles == 0) return;
    TORCH_CHECK(tiles <= INT_MAX, "Slingshot key ranges: more tiles than one launch holds");
    slingshot_key_range_tile_counts_kernel<<<static_cast<unsigned>(tiles), kSelectThreads, 0,
                                             at::cuda::getCurrentCUDAStream()>>>(
        values.data_ptr<double>(), values.size(0), values.size(1), static_cast<unsigned long long>(lo),
        static_cast<unsigned long long>(hi), counts.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
}

void slingshot_ordered_key_tile_select_cuda(const torch::Tensor& values, int64_t lo, int64_t hi,
                                            const torch::Tensor& counts, const torch::Tensor& ends, int64_t first,
                                            torch::Tensor& positions) {
    TORCH_CHECK(values.is_cuda() && values.scalar_type() == torch::kFloat64 && values.dim() == 2 &&
                    values.is_contiguous() && counts.numel() == slingshot_ordered_key_tiles(values.numel()) &&
                    ends.numel() == counts.numel() && counts.scalar_type() == torch::kInt64 &&
                    ends.scalar_type() == torch::kInt64 && positions.is_cuda() &&
                    positions.scalar_type() == torch::kInt64 && positions.is_contiguous() && first >= 0,
                "Slingshot key ranges: the matrix, the counts and running sums of its tiles and int64 positions "
                "expected");
    const c10::cuda::CUDAGuard guard(values.device());
    const int64_t tiles = counts.numel();
    if (tiles == 0 || positions.numel() == 0) return;
    slingshot_key_range_tile_select_kernel<<<static_cast<unsigned>(tiles), kSelectThreads, 0,
                                             at::cuda::getCurrentCUDAStream()>>>(
        values.data_ptr<double>(), values.size(0), values.size(1), static_cast<unsigned long long>(lo),
        static_cast<unsigned long long>(hi), counts.data_ptr<int64_t>(), ends.data_ptr<int64_t>(), first,
        positions.numel(), positions.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> slingshot_curve_accessors_cuda(
        const torch::Tensor& raw_pseudotime,
        const torch::Tensor& weights) {
    TORCH_CHECK(raw_pseudotime.is_cuda() && weights.is_cuda(),
                "Slingshot average-pseudotime inputs must be CUDA tensors");
    TORCH_CHECK(raw_pseudotime.device() == weights.device(),
                "Slingshot average-pseudotime inputs must use one CUDA device");
    TORCH_CHECK(raw_pseudotime.scalar_type() == torch::kFloat64 &&
                    weights.scalar_type() == torch::kFloat64 &&
                    raw_pseudotime.dim() == 2 &&
                    raw_pseudotime.sizes() == weights.sizes() &&
                    raw_pseudotime.size(0) > 0 &&
                    raw_pseudotime.size(1) > 0,
                "Slingshot average-pseudotime inputs must be equal nonempty float64 matrices");
    const c10::cuda::CUDAGuard guard(raw_pseudotime.device());
    torch::Tensor pseudotime = raw_pseudotime.contiguous();
    torch::Tensor curve_weights = weights.contiguous();
    const int64_t cells = pseudotime.size(0);
    const int64_t lineages = pseudotime.size(1);
    torch::Tensor probabilities = torch::empty_like(pseudotime);
    torch::Tensor averaged = torch::empty({cells}, pseudotime.options());
    slingshot_curve_accessors_kernel<<<
        grid1d(cells, 256), 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(
            pseudotime.data_ptr<double>(),
            curve_weights.data_ptr<double>(), cells, lineages,
            probabilities.data_ptr<double>(),
            averaged.data_ptr<double>());
    TNX_CUDA_CHECK();
    return {probabilities, averaged};
}

torch::Tensor slingshot_reference_linspace_cuda(
        const torch::Tensor& reference, double from, double to,
        int64_t count) {
    TORCH_CHECK(reference.is_cuda(),
                "Slingshot reference linspace requires a CUDA tensor");
    TORCH_CHECK(std::isfinite(from) && std::isfinite(to) && count >= 1,
                "invalid Slingshot reference linspace arguments");
    const c10::cuda::CUDAGuard guard(reference.device());
    torch::Tensor output = torch::empty(
        {count}, reference.options().dtype(torch::kFloat64));
    if (count == 1) {
        output.fill_(from);
        return output;
    }
    slingshot_reference_linspace_kernel<<<
        grid1d(count, 256), 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(
            from, to, count, output.data_ptr<double>());
    TNX_CUDA_CHECK();
    return output;
}

torch::Tensor slingshot_curve_mean_cuda(
        const torch::Tensor& stacked) {
    TORCH_CHECK(stacked.is_cuda() && stacked.scalar_type() == torch::kFloat64 &&
                    stacked.dim() >= 2 && stacked.size(0) > 0,
                "Slingshot curve mean requires a nonempty CUDA float64 stack");
    const c10::cuda::CUDAGuard guard(stacked.device());
    torch::Tensor values = stacked.contiguous();
    torch::Tensor output = torch::empty(
        values.sizes().slice(1), values.options());
    const int64_t values_per_curve = output.numel();
    slingshot_curve_mean_kernel<<<
        grid1d(values_per_curve, 256), 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(
            values.data_ptr<double>(), values.size(0), values_per_curve,
            output.data_ptr<double>());
    TNX_CUDA_CHECK();
    return output;
}

torch::Tensor slingshot_ext80_arithmetic_cuda(
        const torch::Tensor& left, const torch::Tensor& right) {
    TORCH_CHECK(left.is_cuda() && right.is_cuda() &&
                    left.device() == right.device(),
                "binary80 diagnostic inputs must use one CUDA device");
    TORCH_CHECK(left.scalar_type() == torch::kFloat64 &&
                    right.scalar_type() == torch::kFloat64 &&
                    left.dim() == 1 && right.dim() == 1 &&
                    left.numel() == right.numel() && left.numel() > 0,
                "binary80 diagnostic inputs must be equal nonempty float64 vectors");
    const c10::cuda::CUDAGuard guard(left.device());
    torch::Tensor lc = left.contiguous();
    torch::Tensor rc = right.contiguous();
    torch::Tensor output = torch::empty({left.numel(), 4}, left.options());
    slingshot_ext80_arithmetic_kernel<<<
        grid1d(left.numel(), 256), 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(
            lc.data_ptr<double>(), rc.data_ptr<double>(), left.numel(),
            output.data_ptr<double>());
    TNX_CUDA_CHECK();
    return output;
}

torch::Tensor slingshot_ext80_prefix_cuda(const torch::Tensor& values) {
    TORCH_CHECK(values.is_cuda() &&
                    values.scalar_type() == torch::kFloat64 &&
                    values.dim() == 1 && values.numel() > 0,
                "binary80 prefix input must be a nonempty CUDA float64 vector");
    const c10::cuda::CUDAGuard guard(values.device());
    torch::Tensor vc = values.contiguous();
    torch::Tensor output = torch::empty_like(vc);
    slingshot_ext80_prefix_kernel<<<
        1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
            vc.data_ptr<double>(), vc.numel(), output.data_ptr<double>());
    TNX_CUDA_CHECK();
    return output;
}


KnnResult knn_cuda(const torch::Tensor& X, const KnnOptions& opt) {
    // (the kernels of the search, whose stack frames exceed the default stack limit; kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(tenex_stack::groups::kKnn);
    // (the report of its pieces, stage_plan_report.h: an entry of its own, or a step of the DPT and PAGA; the search of
    // the candidates is one launch, the full scan and the replay of equal distances run in batches of rows)
    const stage_plan::StagePlanScope plan_scope;
    stage_plan::record_whole("knn.candidates");
    TORCH_CHECK(X.is_cuda() && X.dim() == 2, "X must be a 2-D CUDA tensor");
    TORCH_CHECK_VALUE(X.size(0) > 0 && X.size(0) <= INT_MAX && X.size(1) > 0,
                      "kNN input must have between 1 and INT_MAX rows and at least one column");
    TORCH_CHECK(X.scalar_type() == torch::kFloat32 || X.scalar_type() == torch::kFloat64,
                "X must be float32 or float64");
    const c10::cuda::CUDAGuard guard(X.device());
    // (the copy of the coordinates when they are not in order and the flag of the check, before either is made)
    memory::require_blocks_room("the neighbor search",
                                {X.is_contiguous() ? int64_t{0} : X.numel() * static_cast<int64_t>(X.element_size()),
                                 int64_t{4}},
                                X.device().index(), " for the check of the coordinates of " +
                                                        std::to_string(X.size(0)) + " cells");
    torch::Tensor Xc = X.contiguous();
    auto stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor invalid = dev_empty<int>(1, X.device(), torch::kInt32);
    C10_CUDA_CHECK(cudaMemsetAsync(invalid.data_ptr<int>(), 0, sizeof(int), stream));
    const auto blocks = grid1d(std::min<int64_t>(Xc.numel(), 65535 * 256), 256);
    if (Xc.scalar_type() == torch::kFloat64)
        knn_validate_input_kernel<<<blocks, 256, 0, stream>>>(Xc.data_ptr<double>(), Xc.numel(), invalid.data_ptr<int>());
    else
        knn_validate_input_kernel<<<blocks, 256, 0, stream>>>(Xc.data_ptr<float>(), Xc.numel(), invalid.data_ptr<int>());
    TNX_CUDA_CHECK();
    TORCH_CHECK_VALUE(to_host(invalid.data_ptr<int>(), stream) == 0,
                      "kNN input must contain only finite values");
    if (Xc.scalar_type() == torch::kFloat64) return knn_cuda_impl<double>(Xc, opt);
    return knn_cuda_impl<float>(Xc, opt);
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_cuda_once(const torch::Tensor& indptr, const torch::Tensor& indices,
                          const torch::Tensor& data, int64_t n_components,
                          int64_t seed, int64_t subspace_dim) {
    TORCH_CHECK(indptr.is_cuda() && indices.is_cuda() && data.is_cuda(),
                "the CSR matrix must be on CUDA");
    TORCH_CHECK(indptr.device() == indices.device() && indptr.device() == data.device(),
                "the CSR arrays must use one CUDA device");
    TORCH_CHECK(indptr.scalar_type() == torch::kInt64 && indices.scalar_type() == torch::kInt64,
                "CSR indices must be int64");
    TORCH_CHECK(data.scalar_type() == torch::kFloat32 || data.scalar_type() == torch::kFloat64,
                "CSR values must be float32 or float64");
    TORCH_CHECK(indptr.dim() == 1 && indices.dim() == 1 && data.dim() == 1,
                "CSR arrays must be one-dimensional");
    TORCH_CHECK(indices.numel() == data.numel(), "CSR indices and values differ in length");

    const c10::cuda::CUDAGuard guard(data.device());
    const torch::Tensor ip = indptr.contiguous();
    const torch::Tensor ix = indices.contiguous();
    const torch::Tensor av = data.contiguous();
    const int64_t n = ip.numel() - 1;
    TORCH_CHECK(n >= 2, "the matrix must contain at least two rows");
    TORCH_CHECK(n_components >= 1 && n_components < n,
                "n_components must lie in [1, n_rows)");
    TORCH_CHECK(n_components <= LANCZOS_MAX_COMPONENTS,
                "at most ", LANCZOS_MAX_COMPONENTS, " eigenpairs are supported");
    TORCH_CHECK(n <= std::numeric_limits<int>::max(), "the matrix is too large for cuBLAS");

    // The default remains compact, while validation may request a larger
    // basis for clustered diffusion spectra. At 1.14 million cells, 2,048
    // float64 basis vectors require about 17.3 GiB.
    const int m = static_cast<int>(lanczos_cuda_subspace(n, n_components, subspace_dim));
    TORCH_CHECK(m > n_components, "the Lanczos subspace must exceed n_components");
    // (the handles of cuBLAS and cuSOLVER take their device memory when they are made, outside the allocator: they
    // are made before the buffers are planned, inside the plan, and the workspace of the eigendecomposition of the
    // projected matrix comes from cuSOLVER. A handle that does not fit makes the cache of the device released when it
    // holds segments without a tensor (memory::release_cache_for) and is made again; a device that still cannot hold
    // it is refused, with the free memory that it did not fit, and one byte more, as its need: its library does not
    // state its size.)
    const int ni = static_cast<int>(n);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const c10::DeviceIndex device = data.device().index();
    std::optional<CublasGuard> blas_handle;
    std::optional<CusolverGuard> solver_handle;
    for (int attempt = 0;; ++attempt) {
        const char* library = "cuBLAS";
        try {
            if (!blas_handle) blas_handle.emplace(stream);
            library = "cuSOLVER";
            if (!solver_handle) solver_handle.emplace(stream);
            break;
        } catch (const c10::Error&) {
            (void)cudaGetLastError();
            if (attempt == 0 && memory::release_cache_for(device, 1)) continue;
            size_t free_bytes = 0, total_bytes = 0;
            C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            throw tenex_memory::DeviceRefusal(
                tenex_memory::refusal("the CUDA Lanczos eigensolver (eigensolver='lanczos')",
                                      static_cast<uint64_t>(free_bytes) + 1, memory::device_capacity(device),
                                      static_cast<int>(device),
                                      std::string(" (at least) for the handle of ") + library +
                                          ", which did not fit the " +
                                          tenex_memory::grouped(static_cast<uint64_t>(free_bytes)) +
                                          " bytes of free memory of the device") +
                ". Use eigensolver='native' (the default) or device='cpu'");
        }
    }
    CublasGuard& blas = *blas_handle;
    CusolverGuard& solver = *solver_handle;
    int syevd_doubles = 0;
    TNX_CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m,
                                                   nullptr, m, nullptr, &syevd_doubles));
    require_lanczos_cuda_room(n, n_components, m, data.device().index(), syevd_doubles);

    // Column-major Krylov basis V (n x m).  Raw buffers deliberately avoid
    // exposing any intermediate through PyTorch or CuPy.
    RawCudaBuffer<double> V(static_cast<size_t>(n) * m);
    RawCudaBuffer<double> w(static_cast<size_t>(n));
    RawCudaBuffer<double> coeff(static_cast<size_t>(m));
    RawCudaBuffer<double> alpha(static_cast<size_t>(m));
    RawCudaBuffer<double> beta(static_cast<size_t>(m));
    RawCudaBuffer<double> H(static_cast<size_t>(m) * m);
    RawCudaBuffer<double> Y(static_cast<size_t>(m) * n_components);
    RawCudaBuffer<double> ritz_col(static_cast<size_t>(n) * n_components);

    lanczos_initial_kernel<<<grid1d(n, 256), 256, 0, stream>>>(
        V.get(), n, static_cast<uint64_t>(seed));
    TNX_CUDA_CHECK();
    TNX_CUBLAS_CHECK(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
    TNX_CUBLAS_CHECK(cublasDnrm2(blas, ni, V.get(), 1, beta.get()));
    normalize_vector_kernel<<<grid1d(n, 256), 256, 0, stream>>>(
        V.get(), beta.get(), n, V.get());
    TNX_CUDA_CHECK();

    const int warps_per_block = 8;
    const dim3 spmv_grid(static_cast<unsigned>(ceil_div(n, warps_per_block)));
    const double one = 1.0;
    const double minus_one = -1.0;
    for (int j = 0; j < m; ++j) {
        const double* vj = V.get() + static_cast<int64_t>(j) * n;
        if (av.scalar_type() == torch::kFloat32) {
            csr_spmv_lanczos_kernel<float><<<spmv_grid, 256, 0, stream>>>(
                ip.data_ptr<int64_t>(), ix.data_ptr<int64_t>(), av.data_ptr<float>(), vj, n, w.get());
        } else {
            csr_spmv_lanczos_kernel<double><<<spmv_grid, 256, 0, stream>>>(
                ip.data_ptr<int64_t>(), ix.data_ptr<int64_t>(), av.data_ptr<double>(), vj, n, w.get());
        }
        TNX_CUDA_CHECK();

        TNX_CUBLAS_CHECK(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
        TNX_CUBLAS_CHECK(cublasDdot(blas, ni, vj, 1, w.get(), 1, alpha.get() + j));
        const double* vprev = j == 0 ? vj : V.get() + static_cast<int64_t>(j - 1) * n;
        const double* bprev = j == 0 ? beta.get() : beta.get() + j - 1;
        lanczos_recurrence_kernel<<<grid1d(n, 256), 256, 0, stream>>>(
            w.get(), vj, vprev, alpha.get() + j, bprev, n, j != 0);
        TNX_CUDA_CHECK();

        // Two-pass classical Gram-Schmidt.  Batched GEMV keeps the expensive
        // orthogonalization on tuned CUDA kernels and prevents ghost Ritz
        // values near the repeated stationary eigenvalue.
        TNX_CUBLAS_CHECK(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
        for (int pass = 0; pass < 2; ++pass) {
            const double zero = 0.0;
            TNX_CUBLAS_CHECK(cublasDgemv(blas, CUBLAS_OP_T, ni, j + 1,
                                         &one, V.get(), ni, w.get(), 1,
                                         &zero, coeff.get(), 1));
            TNX_CUBLAS_CHECK(cublasDgemv(blas, CUBLAS_OP_N, ni, j + 1,
                                         &minus_one, V.get(), ni, coeff.get(), 1,
                                         &one, w.get(), 1));
        }
        TNX_CUBLAS_CHECK(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
        TNX_CUBLAS_CHECK(cublasDnrm2(blas, ni, w.get(), 1, beta.get() + j));
        if (j + 1 < m) {
            normalize_vector_kernel<<<grid1d(n, 256), 256, 0, stream>>>(
                w.get(), beta.get() + j, n, V.get() + static_cast<int64_t>(j + 1) * n);
            TNX_CUDA_CHECK();
        }
    }

    build_tridiagonal_kernel<<<grid1d(static_cast<int64_t>(m) * m, 256), 256, 0, stream>>>(
        alpha.get(), beta.get(), m, H.get());
    TNX_CUDA_CHECK();
    int lwork = 0;
    TNX_CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
        solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m,
        H.get(), m, alpha.get(), &lwork));
    RawCudaBuffer<double> work(static_cast<size_t>(lwork));
    RawCudaBuffer<int> info(1);
    TNX_CUSOLVER_CHECK(cusolverDnDsyevd(
        solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m,
        H.get(), m, alpha.get(), work.get(), lwork, info.get()));

    int host_info = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&host_info, info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK(host_info == 0, "cuSOLVER eigendecomposition failed with info=", host_info);

    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(data.device());
    torch::Tensor evals = torch::empty({n_components}, opts);
    torch::Tensor residuals = torch::empty({n_components}, opts);
    torch::Tensor evecs = torch::empty({n, n_components}, opts);
    select_ritz_kernel<<<1, 1, 0, stream>>>(
        alpha.get(), H.get(), beta.get(), m, static_cast<int>(n_components),
        evals.data_ptr<double>(), Y.get(), residuals.data_ptr<double>());
    TNX_CUDA_CHECK();

    TNX_CUBLAS_CHECK(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
    const double zero = 0.0;
    TNX_CUBLAS_CHECK(cublasDgemm(
        blas, CUBLAS_OP_N, CUBLAS_OP_N, ni, static_cast<int>(n_components), m,
        &one, V.get(), ni, Y.get(), m, &zero, ritz_col.get(), ni));
    colmajor_to_rowmajor_kernel<<<grid1d(n * n_components, 256), 256, 0, stream>>>(
        ritz_col.get(), n, static_cast<int>(n_components), evecs.data_ptr<double>());
    TNX_CUDA_CHECK();
    return {evals, evecs, residuals};
}

// The subspace dimension of a run of the CUDA Lanczos solver for the subspace argument of
// symmetric_eigen_cuda_once (0: the compact default of 256).
int64_t lanczos_cuda_subspace(int64_t n, int64_t n_components, int64_t subspace_dim) {
    int64_t requested = subspace_dim > 0 ? subspace_dim : 256;
    requested = std::max<int64_t>(requested, n_components + 8);
    return std::min<int64_t>(n, std::min<int64_t>(requested, LANCZOS_MAX_SUBSPACE));
}

// The subspace argument of the first run of symmetric_eigen_cuda (subspace_dim, or the first
// dimension of the automatic rule, which doubles it while the residuals stay above 1e-8).
int64_t lanczos_cuda_first_subspace(int64_t n, int64_t subspace_dim) {
    if (subspace_dim > 0) return subspace_dim;
    const int64_t current = n >= 500000 ? 2048 : n >= 50000 ? 768 : n >= 20000 ? 512 : 256;
    return std::min<int64_t>(current, n);
}

// The CUDA Lanczos solver keeps its Krylov basis (m vectors of n values) on the device. The basis
// does not split: the orthogonalisation of every step reads all of its vectors (a basis outside the
// device would be copied to it m times), and the order of the cuBLAS products over a part of the
// basis is not that over the whole. A run whose basis, tridiagonal eigenproblem and Ritz vectors do
// not fit the device memory available now is refused before it starts; the buffers are allocated
// outside the PyTorch allocator, so its unused cache is released first when the free memory is short.
void require_lanczos_cuda_room(int64_t n, int64_t n_components, int64_t m, c10::DeviceIndex device,
                               int64_t syevd_doubles) {
    // The buffers of a run, taken at once outside the PyTorch allocator: the basis (n x m), the work vector, the
    // coefficients, the diagonal and the subdiagonal, the projected matrix (m x m), its eigenvectors for the
    // components (m x n_components), the Ritz vectors (n x n_components), the workspace of the eigendecomposition
    // (from cuSOLVER, or the 1 + 6 m + 2 m^2 of LAPACK dsyevd before its handle is made) and its status; and the
    // outputs of PyTorch (the eigenvalues, the residuals and the eigenvectors). The handles of cuBLAS and cuSOLVER are
    // made before (their memory is out of the free memory that the check reads).
    const int64_t syevd = syevd_doubles >= 0 ? syevd_doubles : 1 + 6 * m + 2 * m * m;
    // (in their order of allocation: cudaMalloc takes whole pages, memory::cuda_malloc_bytes)
    const int64_t raw = memory::cuda_malloc_bytes({8 * n * m, 8 * n, 8 * m, 8 * m, 8 * m, 8 * m * m, 8 * m * n_components,
                                                   8 * n * n_components, 8 * syevd, 4});
    const std::vector<int64_t> outputs{8 * n_components, 8 * n_components, 8 * n * n_components};
    const memory::CapacityCheck check =
        memory::check_capacity([&] { return raw + memory::blocks_need(outputs, device); }, device);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    if (!check.fits)
        throw memory::capacity_refusal(
            "the CUDA Lanczos eigensolver (eigensolver='lanczos')", check, device,
            " (" + std::to_string(static_cast<double>(check.need) / gib) + " GiB) for a Krylov basis of " +
                std::to_string(m) + " vectors of " + std::to_string(n) + " values",
            " (without subspace_dim the basis grows while a smaller one does not converge). Use eigensolver='native' "
            "(the default, the replay of SciPy eigsh, which keeps max(2 n_comps + 1, 20) vectors), a smaller "
            "subspace_dim or device='cpu'");
    // (the raw buffers take free memory only, and the outputs take the cache as the allocator places them: the cache
    // of the device is released only when the free memory, less its part below a page and one page, does not hold
    // the raw buffers, memory::release_cache_for)
    const c10::cuda::CUDAGuard guard(device);
    size_t free_bytes = 0, total_bytes = 0;
    C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr int64_t page = int64_t{2} << 20;
    const int64_t fresh = std::max<int64_t>(0, static_cast<int64_t>(free_bytes) / page - 1) * page;
    memory::release_cache_for(device, raw - fresh);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                     const torch::Tensor& data, int64_t n_components,
                     int64_t seed, int64_t subspace_dim) {
    // (the device of the matrix for the whole call: the acceptance test of every run launches on its stream after the
    // run returns, whatever the current device of the caller)
    const c10::cuda::CUDAGuard device_guard(data.device());
    if (subspace_dim > 0) {
        return symmetric_eigen_cuda_once(
            indptr, indices, data, n_components, seed, subspace_dim);
    }

    const int64_t n = indptr.numel() - 1;
    int64_t current = n >= 500000 ? 2048 :
                      n >= 50000 ? 768 :
                      n >= 20000 ? 512 : 256;
    current = std::min<int64_t>(current, n);
    while (true) {
        auto result = symmetric_eigen_cuda_once(
            indptr, indices, data, n_components, seed, current);
        // The acceptance test runs on the device; only its decision is read.
        const torch::Tensor max_residual = std::get<2>(result).max().contiguous();
        auto stream = at::cuda::getCurrentCUDAStream(data.device().index());
        torch::Tensor accepted = torch::empty({1}, max_residual.options().dtype(torch::kInt32));
        at_most_kernel<<<1, 1, 0, stream>>>(max_residual.data_ptr<double>(), 1.0e-8, accepted.data_ptr<int>());
        TNX_CUDA_CHECK();
        if (to_host(accepted.data_ptr<int>(), stream) != 0)
            return result;
        TORCH_CHECK(
            current < LANCZOS_MAX_SUBSPACE && current < n,
            "the native CUDA eigensolver did not converge: maximum Ritz residual ",
            max_residual.item<double>(), " exceeds 1e-8 at Lanczos subspace dimension ", current,
            ". Use eigensolver='native' (the default), the replay of SciPy eigsh");
        current = std::min<int64_t>(
            std::min<int64_t>(current * 2, LANCZOS_MAX_SUBSPACE), n);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
paga_connectivities_cuda(const torch::Tensor& indices,
                         const torch::Tensor& distances,
                         const torch::Tensor& labels,
                         int64_t n_clusters) {
    // (the cluster graph does not split: its sort orders all cluster pairs at once; stage_plan_report.h)
    stage_plan::record_whole("paga.cluster_graph");
    TORCH_CHECK(indices.is_cuda() && distances.is_cuda() && labels.is_cuda(),
                "PAGA inputs must be CUDA tensors");
    TORCH_CHECK(indices.device() == distances.device() && indices.device() == labels.device(),
                "PAGA inputs must use one CUDA device");
    TORCH_CHECK(indices.dim() == 2 && distances.dim() == 2,
                "indices and distances must be two-dimensional");
    TORCH_CHECK(indices.sizes() == distances.sizes(),
                "indices and distances must have identical shapes");
    TORCH_CHECK(labels.dim() == 1 && labels.numel() == indices.size(0),
                "labels must contain one cluster index per cell");
    TORCH_CHECK(indices.scalar_type() == torch::kInt64 && labels.scalar_type() == torch::kInt64,
                "indices and labels must be int64");
    TORCH_CHECK(distances.scalar_type() == torch::kFloat32,
                "distances must be float32");
    TORCH_CHECK(n_clusters >= 1, "n_clusters must be positive");

    const c10::cuda::CUDAGuard guard(indices.device());
    {
        // The cluster graph does not split (its sort orders all nc^2 inverse connectivities at once): its blocks are
        // refused before any of them is made when the device cannot hold them beside what the call holds. These are
        // the copies of the neighbors and labels when they are not in order, the sizes, the directed counts, the
        // connectivities and the tree of the clusters, the predecessors and ranks of the forest, the status, the
        // inverse connectivities with their sorted copy, the entries with their order and the workspace of the sort.
        const int64_t m = n_clusters * n_clusters;
        TORCH_CHECK(n_clusters <= std::numeric_limits<int64_t>::max() / std::max<int64_t>(1, n_clusters) &&
                        m <= static_cast<int64_t>(INT_MAX),
                    "too many clusters for the PAGA forest sort");
        memory::require_blocks_room(
            "PAGA: the cluster graph",
            {indices.is_contiguous() ? int64_t{0} : 8 * indices.numel(),
             labels.is_contiguous() ? int64_t{0} : 8 * labels.numel(), 8 * n_clusters, 8 * m, 8 * m, 8 * m,
             8 * n_clusters, 8 * n_clusters, 4, 8 * m, 8 * m, 8 * m, 8 * m,
             static_cast<int64_t>(std::max<size_t>(1, sort_pairs_bytes<double, int64_t>(
                 m, at::cuda::getCurrentCUDAStream())))},
            indices.device().index(), " of " + std::to_string(n_clusters) + " clusters",
            ". Use a device with more memory or device='cpu', or fewer clusters");
    }
    const torch::Tensor ix = indices.contiguous();
    const torch::Tensor lab = labels.contiguous();
    const int64_t n = ix.size(0);
    const int64_t k = ix.size(1);
    const int64_t nc = n_clusters;
    auto int_opts = torch::TensorOptions().device(ix.device()).dtype(torch::kInt64);
    auto dbl_opts = torch::TensorOptions().device(ix.device()).dtype(torch::kFloat64);
    torch::Tensor sizes = torch::zeros({nc}, int_opts);
    torch::Tensor directed = torch::zeros({nc, nc}, int_opts);
    torch::Tensor conn = torch::zeros({nc, nc}, dbl_opts);
    torch::Tensor tree = torch::zeros({nc, nc}, dbl_opts);
    torch::Tensor predecessor = torch::empty({nc}, int_opts);
    torch::Tensor rank = torch::empty({nc}, int_opts);
    torch::Tensor status = torch::zeros({1}, int_opts.dtype(torch::kInt32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK_VALUE(n >= 1 && k >= 1, "the neighbor graph must have at least one cell and column");

    const int64_t count_work = std::max<int64_t>(n, n * k);
    paga_count_kernel<<<grid1d(count_work, 256), 256, 0, stream>>>(
        ix.data_ptr<int64_t>(), lab.data_ptr<int64_t>(),
        n, k, nc, sizes.data_ptr<int64_t>(),
        reinterpret_cast<unsigned long long*>(directed.data_ptr<int64_t>()),
        status.data_ptr<int>());
    TNX_CUDA_CHECK();
    int status_host = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&status_host, status.data_ptr<int>(), sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK((status_host & 2) == 0, "cluster code outside range");
    TORCH_CHECK((status_host & 4) == 0, "neighbor index outside range");
    TORCH_CHECK_VALUE((status_host & 1) != 0, "The first neighbor should be the cell itself.");
    // The PAGA cluster graph keeps only edges between different clusters; with
    // none, sc.tl.paga raises.
    TORCH_CHECK_VALUE((status_host & 8) != 0,
                      "no neighbor edge joins two different clusters, so sc.tl.paga cannot build "
                      "a cluster graph for this partition");
    paga_scale_kernel<<<grid1d(nc * nc, 256), 256, 0, stream>>>(
        reinterpret_cast<const unsigned long long*>(directed.data_ptr<int64_t>()),
        sizes.data_ptr<int64_t>(), n, nc, conn.data_ptr<double>());
    TNX_CUDA_CHECK();
    const int64_t m = nc * nc;
    TORCH_CHECK(m <= static_cast<int64_t>(INT_MAX), "too many clusters for the PAGA forest sort");
    torch::Tensor inverse = torch::empty({m}, dbl_opts);
    torch::Tensor inverse_sorted = torch::empty({m}, dbl_opts);
    torch::Tensor entries = torch::empty({m}, int_opts);
    torch::Tensor order = torch::empty({m}, int_opts);
    paga_inverse_kernel<<<grid1d(m, 256), 256, 0, stream>>>(
        conn.data_ptr<double>(), m, inverse.data_ptr<double>(), entries.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    sort_pairs<double, int64_t>(inverse.data_ptr<double>(), inverse_sorted.data_ptr<double>(),
                                entries.data_ptr<int64_t>(), order.data_ptr<int64_t>(), m,
                                ix.device(), stream);
    paga_kruskal_kernel<<<1, 1, 0, stream>>>(
        conn.data_ptr<double>(), order.data_ptr<int64_t>(), m, nc,
        predecessor.data_ptr<int64_t>(), rank.data_ptr<int64_t>(), tree.data_ptr<double>());
    TNX_CUDA_CHECK();
    return {conn, tree, sizes};
}

torch::Tensor row_norms_cuda(const torch::Tensor& X, int64_t ddot_kernel) {
    const c10::cuda::CUDAGuard guard(X.device());
    torch::Tensor Xc = X.contiguous();
    const int64_t n = Xc.size(0), d = Xc.size(1);
    torch::Tensor xx = torch::empty({n}, Xc.options().dtype(torch::kFloat64));
    auto st = at::cuda::getCurrentCUDAStream();
    if (Xc.scalar_type() == torch::kFloat64)
        row_norms_kernel<double><<<grid1d(n, 256), 256, 0, st>>>(Xc.data_ptr<double>(), n, d,
                                                                 static_cast<int>(ddot_kernel),
                                                                 xx.data_ptr<double>());
    else
        row_norms_kernel<float><<<grid1d(n, 256), 256, 0, st>>>(Xc.data_ptr<float>(), n, d,
                                                                static_cast<int>(ddot_kernel),
                                                                xx.data_ptr<double>());
    TNX_CUDA_CHECK();
    return xx;
}

std::tuple<torch::Tensor, torch::Tensor>
smooth_knn_cuda(const torch::Tensor& dist, double target, int64_t n_iter, double local_connectivity,
                bool fused_exp, int64_t numba_threads) {
    const c10::cuda::CUDAGuard guard(dist.device());
    torch::Tensor dc = dist.to(torch::kFloat32).contiguous();
    const int64_t n = dc.size(0), k = dc.size(1);
    auto st = at::cuda::getCurrentCUDAStream();
    const std::vector<int64_t> sched_h = numba_schedule_2d(n, k, numba_threads);
    torch::Tensor sched = dev_empty<int64_t>(static_cast<int64_t>(sched_h.size()), dc.device(), torch::kInt64);
    to_device(sched.data_ptr<int64_t>(), sched_h.data(), static_cast<int64_t>(sched_h.size()), st);
    torch::Tensor part = torch::empty({numba_threads}, dc.options());
    torch::Tensor mean_all = torch::empty({1}, dc.options().dtype(torch::kFloat64));
    numba_partial_kernel<<<grid1d(numba_threads, 64), 64, 0, st>>>(dc.data_ptr<float>(), k, sched.data_ptr<int64_t>(),
                                                                    numba_threads, part.data_ptr<float>());
    TNX_CUDA_CHECK();
    numba_mean_kernel<<<1, 1, 0, st>>>(part.data_ptr<float>(), numba_threads, n * k, mean_all.data_ptr<double>());
    TNX_CUDA_CHECK();
    torch::Tensor sigma = torch::empty({n}, dc.options());
    torch::Tensor rho = torch::empty({n}, dc.options());
    smooth_knn_kernel<<<grid1d(n, 128), 128, 0, st>>>(dc.data_ptr<float>(), n, k, target,
                                                      static_cast<int>(n_iter), local_connectivity,
                                                      mean_all.data_ptr<double>(), fused_exp,
                                                      sigma.data_ptr<float>(), rho.data_ptr<float>());
    TNX_CUDA_CHECK();
    return {sigma, rho};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fuzzy_graph_cuda(const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& sigma,
                 const torch::Tensor& rho, double mix_ratio, bool fused_exp) {
    const c10::cuda::CUDAGuard guard(dist.device());
    const c10::DeviceIndex device = dist.device().index();
    {
        // The arrays of the memberships do not split: the copies of the neighbors and distances (when they are not
        // int64 and float32 in order), the memberships, the keys and values of every pair and its transpose and the
        // counter, refused before any of them is made when the device cannot hold them.
        const int64_t pairs = dist.numel();
        std::vector<int64_t> blocks;
        if (idx.scalar_type() != torch::kInt64 || !idx.is_contiguous()) blocks.push_back(8 * pairs);
        if (dist.scalar_type() != torch::kFloat32 || !dist.is_contiguous()) blocks.push_back(4 * pairs);
        for (const int64_t bytes : {4 * pairs, 16 * pairs, 8 * pairs, int64_t{8}}) blocks.push_back(bytes);
        memory::require_blocks_room("the fuzzy graph of the neighbors", blocks, device,
                                    " for the memberships of " + std::to_string(pairs) +
                                        " neighbor pairs and their transposes");
    }
    torch::Tensor ic = idx.to(torch::kInt64).contiguous();
    torch::Tensor dc = dist.to(torch::kFloat32).contiguous();
    const int64_t n = dc.size(0), k = dc.size(1);
    auto st = at::cuda::getCurrentCUDAStream();
    torch::Tensor val = torch::empty({n, k}, dc.options());
    membership_kernel<<<grid1d(n * k, 256), 256, 0, st>>>(ic.data_ptr<int64_t>(), dc.data_ptr<float>(),
                                                          sigma.contiguous().data_ptr<float>(),
                                                          rho.contiguous().data_ptr<float>(), n, k,
                                                          fused_exp, val.data_ptr<float>());
    TNX_CUDA_CHECK();
    torch::Tensor keys = torch::empty({2 * n * k}, ic.options());
    torch::Tensor vals = torch::empty({2 * n * k}, dc.options());
    torch::Tensor counter = dev_empty<int64_t>(1, dc.device(), torch::kInt64);
    C10_CUDA_CHECK(cudaMemsetAsync(counter.data_ptr<int64_t>(), 0, sizeof(int64_t), st));
    // scipy multiplies the float32 data by the Python floats mix and 1 - mix
    const float mix = static_cast<float>(mix_ratio);
    const float mix_c = static_cast<float>(1.0 - mix_ratio);
    fuzzy_emit_kernel<<<grid1d(n * k, 256), 256, 0, st>>>(
        ic.data_ptr<int64_t>(), val.data_ptr<float>(), n, k, mix, mix_c, keys.data_ptr<int64_t>(),
        vals.data_ptr<float>(), reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()));
    TNX_CUDA_CHECK();
    const int64_t nnz = to_host(counter.data_ptr<int64_t>(), st);
    auto dev = dc.device();
    // (the sorted keys and values with the workspace of the sort, then the columns and the row pointers, each step
    // refused before it allocates when the device cannot hold it beside the arrays above)
    memory::require_blocks_room(
        "the fuzzy graph of the neighbors",
        {8 * nnz, 4 * nnz, static_cast<int64_t>(std::max<size_t>(1, sort_pairs_bytes<int64_t, float>(nnz, st)))},
        device, " for the sort of its " + std::to_string(nnz) + " entries");
    torch::Tensor skeys = dev_empty<int64_t>(nnz, dev, torch::kInt64);
    torch::Tensor svals = dev_empty<float>(nnz, dev, torch::kFloat32);
    sort_pairs(keys.data_ptr<int64_t>(), skeys.data_ptr<int64_t>(), vals.data_ptr<float>(), svals.data_ptr<float>(),
               nnz, dev, st);
    memory::require_blocks_room("the fuzzy graph of the neighbors", {8 * nnz, 8 * (n + 1)}, device,
                                " for the columns and the row pointers of its " + std::to_string(nnz) + " entries");
    torch::Tensor cols = dev_empty<int64_t>(nnz, dev, torch::kInt64);
    split_keys_kernel<<<grid1d(nnz, 256), 256, 0, st>>>(skeys.data_ptr<int64_t>(), nnz, n, cols.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    torch::Tensor indptr = dev_empty<int64_t>(n + 1, dev, torch::kInt64);
    rowptr_from_sorted_kernel<<<grid1d(n + 1, 256), 256, 0, st>>>(skeys.data_ptr<int64_t>(), nnz, n, n,
                                                                   indptr.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    return {indptr, cols, svals};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
transitions_sym_cuda(const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data) {
    const c10::cuda::CUDAGuard guard(data.device());
    {
        // The arrays of the transitions do not split: the copies of the matrix (when it is not int64 and float32 in
        // order), the inverse densities and sums, the products, and the flags, rows, kept rows, columns and values of
        // the drop of zero products with the count and the workspace of its first selection, refused before any of
        // them is made when the device cannot hold them.
        const int64_t rows = indptr.numel() - 1;
        const int64_t stored = data.numel();
        std::vector<int64_t> blocks;
        if (indptr.scalar_type() != torch::kInt64 || !indptr.is_contiguous()) blocks.push_back(8 * (rows + 1));
        if (indices.scalar_type() != torch::kInt64 || !indices.is_contiguous()) blocks.push_back(8 * stored);
        if (data.scalar_type() != torch::kFloat32 || !data.is_contiguous()) blocks.push_back(4 * stored);
        const int64_t select = static_cast<int64_t>(
            std::max<size_t>(1, select_flagged_bytes<int64_t>(stored, at::cuda::getCurrentCUDAStream())));
        for (const int64_t bytes : {4 * rows, 4 * rows, 4 * stored, stored, 8 * stored, 8 * stored, 8 * stored,
                                    4 * stored, int64_t{8}, select})
            blocks.push_back(bytes);
        memory::require_blocks_room("the transition matrix", blocks, data.device().index(),
                                    " of " + std::to_string(rows) + " cells and " + std::to_string(stored) +
                                        " stored values (its products and the arrays that drop the zero products)");
    }
    torch::Tensor ip = indptr.to(torch::kInt64).contiguous();
    torch::Tensor ix = indices.to(torch::kInt64).contiguous();
    torch::Tensor dt = data.to(torch::kFloat32).contiguous();
    const int64_t n = ip.numel() - 1;
    auto st = at::cuda::getCurrentCUDAStream();
    torch::Tensor dinv = torch::empty({n}, dt.options());
    torch::Tensor zinv = torch::empty({n}, dt.options());
    torch::Tensor out = torch::empty_like(dt);
    density_kernel<<<grid1d(n, 256), 256, 0, st>>>(ip.data_ptr<int64_t>(), dt.data_ptr<float>(), n,
                                                   dinv.data_ptr<float>());
    TNX_CUDA_CHECK();
    zsum_kernel<<<grid1d(n, 256), 256, 0, st>>>(ip.data_ptr<int64_t>(), ix.data_ptr<int64_t>(),
                                                dt.data_ptr<float>(), dinv.data_ptr<float>(), n,
                                                zinv.data_ptr<float>());
    TNX_CUDA_CHECK();
    tsym_kernel<<<grid1d(n, 256), 256, 0, st>>>(ip.data_ptr<int64_t>(), ix.data_ptr<int64_t>(),
                                                dt.data_ptr<float>(), dinv.data_ptr<float>(),
                                                zinv.data_ptr<float>(), n, out.data_ptr<float>());
    TNX_CUDA_CHECK();
    // scipy drops the products that underflow to zero
    drop_zeros<float>(ip, ix, out, n, dt.device(), st);
    return {ip, ix, out};
}

torch::Tensor csr_matvec_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                              const torch::Tensor& data, const torch::Tensor& x) {
    const c10::cuda::CUDAGuard guard(data.device());
    const int64_t n = indptr.numel() - 1;
    torch::Tensor xc = x.to(data.device(), torch::kFloat64).contiguous();
    torch::Tensor y = torch::empty({n}, xc.options());
    if (data.scalar_type() == torch::kFloat64)
        csr_matvec_kernel<double><<<grid1d(n, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            indptr.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), data.data_ptr<double>(),
            xc.data_ptr<double>(), n, y.data_ptr<double>());
    else
        csr_matvec_kernel<float><<<grid1d(n, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            indptr.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), data.data_ptr<float>(),
            xc.data_ptr<double>(), n, y.data_ptr<double>());
    TNX_CUDA_CHECK();
    return y;
}

torch::Tensor eigen_residual_norms_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                                        const torch::Tensor& data, const torch::Tensor& evals,
                                        const torch::Tensor& evecs) {
    const c10::cuda::CUDAGuard guard(data.device());
    const int64_t n = indptr.numel() - 1;
    const int64_t columns = evecs.size(1);
    torch::Tensor values = evals.contiguous();
    torch::Tensor vectors = evecs.contiguous();
    torch::Tensor out = torch::empty({columns}, data.options().dtype(torch::kFloat64));
    if (columns > 0) {
        eigen_residual_norms_kernel<<<static_cast<unsigned int>(columns), kResidualLanes, 0,
                                      at::cuda::getCurrentCUDAStream()>>>(
            indptr.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), data.data_ptr<float>(),
            values.data_ptr<float>(), vectors.data_ptr<float>(), n, columns, out.data_ptr<double>());
        TNX_CUDA_CHECK();
    }
    return out;
}

torch::Tensor components_cuda(const torch::Tensor& indptr, const torch::Tensor& indices) {
    const c10::cuda::CUDAGuard guard(indptr.device());
    torch::Tensor ip = indptr.to(torch::kInt64).contiguous();
    torch::Tensor ix = indices.to(torch::kInt64).contiguous();
    const int64_t n = ip.numel() - 1;
    auto st = at::cuda::getCurrentCUDAStream();
    torch::Tensor parent = torch::empty({n}, ip.options());
    auto* pp = reinterpret_cast<unsigned long long*>(parent.data_ptr<int64_t>());
    uf_init_kernel<<<grid1d(n, 256), 256, 0, st>>>(pp, n);
    TNX_CUDA_CHECK();
    uf_hook_kernel<<<grid1d(n, 256), 256, 0, st>>>(ip.data_ptr<int64_t>(), ix.data_ptr<int64_t>(), n, pp);
    TNX_CUDA_CHECK();
    torch::Tensor labels = torch::empty({n}, ip.options());
    uf_flatten_kernel<<<grid1d(n, 256), 256, 0, st>>>(pp, n, labels.data_ptr<int64_t>());
    TNX_CUDA_CHECK();
    return labels;
}

size_t dpt_max_workspace_bytes(int64_t n, const c10::Device& device) {
    // (on the device of the call: the stream of a thread without a current context would make one on GPU 0)
    const c10::cuda::CUDAGuard guard(device);
    size_t bytes = 0;
    C10_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, bytes, static_cast<const float*>(nullptr),
                                          static_cast<float*>(nullptr), n,
                                          at::cuda::getCurrentCUDAStream(device.index())));
    return bytes;
}

torch::Tensor dpt_cuda(const torch::Tensor& evals, const torch::Tensor& evecs, int64_t root,
                       const torch::Tensor& labels) {
    const c10::cuda::CUDAGuard guard(evecs.device());
    torch::Tensor ev = evals.to(evecs.device(), torch::kFloat32).contiguous();
    torch::Tensor B = evecs.to(torch::kFloat32).contiguous();
    torch::Tensor lab = labels.to(evecs.device(), torch::kInt64).contiguous();
    const int64_t n = B.size(0), nc = B.size(1);
    auto st = at::cuda::getCurrentCUDAStream();
    torch::Tensor row = torch::empty({n}, B.options());
    dpt_row_kernel<<<grid1d(n, 256), 256, 0, st>>>(ev.data_ptr<float>(), B.data_ptr<float>(), n, nc, root,
                                                   lab.numel() > 0 ? lab.data_ptr<int64_t>() : nullptr,
                                                   row.data_ptr<float>());
    TNX_CUDA_CHECK();
    // pseudotime /= max(pseudotime[pseudotime < inf])
    torch::Tensor fin = torch::empty_like(row);
    finite_or_neg_kernel<<<grid1d(n, 256), 256, 0, st>>>(row.data_ptr<float>(), n, fin.data_ptr<float>());
    TNX_CUDA_CHECK();
    const torch::Tensor mx = reduce_max_device(fin.data_ptr<float>(), n, B.device(), st);
    scale_kernel<<<grid1d(n, 256), 256, 0, st>>>(row.data_ptr<float>(), n,
                                                 reinterpret_cast<const float*>(mx.data_ptr<uint8_t>()));
    TNX_CUDA_CHECK();
    return row;
}

torch::Tensor expf_cuda(const torch::Tensor& x, bool fused) {
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor xc = x.to(torch::kFloat32).contiguous();
    torch::Tensor y = torch::empty_like(xc);
    expf_kernel<<<grid1d(xc.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        xc.data_ptr<float>(), xc.numel(), fused, y.data_ptr<float>());
    TNX_CUDA_CHECK();
    return y;
}

torch::Tensor exp_cuda(const torch::Tensor& x, bool fused) {
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor xc = x.to(torch::kFloat64).contiguous();
    torch::Tensor y = torch::empty_like(xc);
    exp_kernel<<<grid1d(xc.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        xc.data_ptr<double>(), xc.numel(), fused, y.data_ptr<double>());
    TNX_CUDA_CHECK();
    return y;
}

std::pair<bool, bool> validate_representation_cuda(const torch::Tensor& x) {
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor xc = x.contiguous();
    const int64_t count = xc.numel(), dimensions = xc.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor flags = dev_empty<int>(2, xc.device(), torch::kInt32);
    C10_CUDA_CHECK(cudaMemsetAsync(flags.data_ptr<int>(), 0, 2 * sizeof(int), stream));
    if (xc.scalar_type() == torch::kFloat32)
        validate_representation_kernel<float><<<grid1d(count, 256), 256, 0, stream>>>(
            xc.data_ptr<float>(), count, dimensions, flags.data_ptr<int>());
    else
        validate_representation_kernel<double><<<grid1d(count, 256), 256, 0, stream>>>(
            xc.data_ptr<double>(), count, dimensions, flags.data_ptr<int>());
    TNX_CUDA_CHECK();
    int host_flags[2];
    C10_CUDA_CHECK(cudaMemcpyAsync(host_flags, flags.data_ptr<int>(),
                                  2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    return {host_flags[0] != 0, host_flags[1] != 0};
}

namespace {
// Number of leaves of the NumPy pairwise summation of n values (a function of
// the element count only; the lengths of one recursion level take few values).
int64_t npy_leaf_count(int64_t n, std::vector<std::pair<int64_t, int64_t>>& memo) {
    if (n <= 128) return 1;
    for (const auto& entry : memo)
        if (entry.first == n) return entry.second;
    const int64_t half = npy_pairwise_split(n);
    const int64_t count = npy_leaf_count(half, memo) + npy_leaf_count(n - half, memo);
    memo.emplace_back(n, count);
    return count;
}

// The NumPy pairwise sum of a contiguous float64 device array, written to
// device memory: leaf layout, leaf sums and their combination run on the
// device. status receives a nonzero value on an internal layout error.
void npy_sum_device(const torch::Tensor& xc, double* out, int* status, cudaStream_t st) {
    const int64_t n = xc.numel();
    std::vector<std::pair<int64_t, int64_t>> memo;
    const int64_t nl = npy_leaf_count(n, memo);
    torch::Tensor off = dev_empty<int64_t>(nl, xc.device(), torch::kInt64);
    torch::Tensor len = dev_empty<int64_t>(nl, xc.device(), torch::kInt64);
    npy_leaf_layout_kernel<<<1, 1, 0, st>>>(n, nl, off.data_ptr<int64_t>(), len.data_ptr<int64_t>(), status);
    TNX_CUDA_CHECK();
    torch::Tensor leaf = torch::empty({nl}, xc.options());
    npy_leaf_kernel<<<grid1d(nl, 256), 256, 0, st>>>(xc.data_ptr<double>(), off.data_ptr<int64_t>(),
                                                     len.data_ptr<int64_t>(), nl, leaf.data_ptr<double>());
    TNX_CUDA_CHECK();
    tenex_stack::note_launch(tenex_stack::groups::kNumpySum);
    npy_combine_kernel<<<1, 1, 0, st>>>(n, leaf.data_ptr<double>(), nl, out, status);
    TNX_CUDA_CHECK();
}

}  // namespace

double npy_sum_cuda(const torch::Tensor& x) {
    // (the kernel of the combination of the leaf sums, whose stack frame exceeds the default stack limit)
    const tenex_stack::StageKernels stage(tenex_stack::groups::kNumpySum);
    const c10::cuda::CUDAGuard guard(x.device());
    {
        // (refused before any of its blocks is made when the device cannot hold them with the stack of the combination
        // kernel: the float64 copy when the values are not float64 in order, the result, the status, the offsets,
        // lengths and sums of the leaves)
        std::vector<std::pair<int64_t, int64_t>> memo;
        const int64_t leaves = npy_leaf_count(x.numel(), memo);
        memory::require_blocks_room(
            "the NumPy sum",
            {x.scalar_type() == torch::kFloat64 && x.is_contiguous() ? int64_t{0} : 8 * x.numel(), 8, 4, 8 * leaves,
             8 * leaves, 8 * leaves},
            x.device().index(), " of " + std::to_string(x.numel()) + " values");
    }
    torch::Tensor xc = x.to(torch::kFloat64).contiguous().view({-1});
    auto st = at::cuda::getCurrentCUDAStream();
    torch::Tensor result = torch::empty({1}, xc.options());
    torch::Tensor status = torch::zeros({1}, xc.options().dtype(torch::kInt32));
    npy_sum_device(xc, result.data_ptr<double>(), status.data_ptr<int>(), st);
    TORCH_CHECK(to_host(status.data_ptr<int>(), st) == 0,
                "internal NumPy pairwise-summation layout error");
    return to_host(result.data_ptr<double>(), st);
}

torch::Tensor dsqrt_cuda(const torch::Tensor& x) {
    const c10::cuda::CUDAGuard guard(x.device());
    torch::Tensor xc = x.to(torch::kFloat64).contiguous();
    torch::Tensor y = torch::empty_like(xc);
    dsqrt_kernel<<<grid1d(xc.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(xc.data_ptr<double>(),
                                                                                         xc.numel(),
                                                                                         y.data_ptr<double>());
    TNX_CUDA_CHECK();
    return y;
}

std::tuple<torch::Tensor, torch::Tensor> scanpy_post_cuda(const torch::Tensor& idx, const torch::Tensor& dist,
                                                          const torch::Tensor& d2, bool is_f32, bool zero_self) {
    const c10::cuda::CUDAGuard guard(dist.device());
    {
        // (the copies of the neighbors and squared distances when they are not in order, the copy of the distances
        // and the float64 distances, refused before any of them is made when the device cannot hold them)
        std::vector<int64_t> blocks;
        if (!idx.is_contiguous()) blocks.push_back(idx.numel() * idx.element_size());
        if (!dist.is_contiguous()) blocks.push_back(dist.numel() * dist.element_size());
        blocks.push_back(dist.numel() * dist.element_size());
        if (!d2.is_contiguous()) blocks.push_back(d2.numel() * d2.element_size());
        blocks.push_back(8 * idx.numel());
        memory::require_blocks_room("the distances of the neighbors", blocks, dist.device().index(),
                                    " for " + std::to_string(idx.numel()) + " neighbor pairs");
    }
    torch::Tensor ic = idx.contiguous(), dc = dist.contiguous().clone(), qc = d2.contiguous();
    const int64_t n = ic.size(0), k = ic.size(1);
    torch::Tensor d64 = torch::empty({n, k}, qc.options());
    scanpy_post_kernel<<<grid1d(n * k, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        ic.data_ptr<int64_t>(), dc.data_ptr<float>(), qc.data_ptr<double>(), n, k, is_f32, zero_self,
        d64.data_ptr<double>());
    TNX_CUDA_CHECK();
    return {dc, d64};
}

// (the kernels of this module, whose stack growth the plans of the pseudotime extension count: kernel_stack.h; those
// of the neighbor search and of the NumPy sum only in the stages that launch them, kernel_stack_stage.h)
TENEX_KERNEL_STACK_MODULE(iota_kernel);
TENEX_KERNEL_STACK_GROUP(knn_fullscan_kernel<float>, tenex_stack::groups::kKnn);
TENEX_KERNEL_STACK_GROUP(knn_fullscan_kernel<double>, tenex_stack::groups::kKnn);
TENEX_KERNEL_STACK_GROUP(knn_rescore_kernel<float>, tenex_stack::groups::kKnn);
TENEX_KERNEL_STACK_GROUP(knn_rescore_kernel<double>, tenex_stack::groups::kKnn);
TENEX_KERNEL_STACK_GROUP(sk_merge_sort_kernel, tenex_stack::groups::kKnn);
TENEX_KERNEL_STACK_GROUP(npy_combine_kernel, tenex_stack::groups::kNumpySum);

}  // namespace tnx_pt
