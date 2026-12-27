// Gaussian transfer entropy on the GPU (float64), end to end in C++/CUDA, in bounded device memory.
// The input stays on the host in its own dtype (float32 or float64). A call computes one block (a set of sources x a
// contiguous target range) over a list of chunks of the sample plan: for each chunk only the rows of the block and
// the columns of the chunk go to the device, through a pinned staging ring and a copy stream that overlaps the work.
// Within a chunk the targets go in steps (target_step, whole target tiles): the sources with the first step, the
// other steps with their targets only, so the device memory of a call depends on the sources, the step and the chunk
// length (and the accumulators on the block), never on the whole problem. A
// sample-major input (time x variables) goes to the device as the sample rows of the chunk and is turned into
// variable rows there (a copy, no arithmetic), so the caller never transposes the whole input on the host.
// For each chunk: z-scores within each segment (one warp for each row and segment, float64; a segment longer than a
// chunk is split over chunks and standardized with its mean and sd computed on the host), then one gather pass that
// forms the future F = z(t + tau) and the own lags P_j = z(t - j) of each target and sums all target, source and
// condition moments in registers. The source x target products S [F; P_1 .. P_k]^T run on one of these GEMM paths
// (0 to 3 float64-accurate, 4 the float32 level, 5 the float16 level):
//  * gemm_path 0, DGEMM: cuBLAS float64 (CUBLAS_DEFAULT_MATH);
//  * gemm_path 1, emulated: the FP64 fixed-point emulation of cuBLAS 13 (CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
//  * gemm_path 2, Ozaki slices: int8 tensor-core GEMMs of exact 7-bit slices with exact int32 sums (see below);
//  * gemm_path 3, Ozaki CRT: int8 tensor-core GEMMs of the residues of rounded integers modulo coprime moduli,
//    rebuilt by the Chinese remainder theorem (see below; fewer GEMMs than the slices for the same accuracy);
//  * gemm_path 4, SGEMM: cuBLAS float32 without TF32 (CUBLAS_PEDANTIC_MATH), the float32 level;
//  * gemm_path 5, FP16: half-precision tensor-core GEMMs with float32 sums, the float16 level.
// The moments of each chunk are added to the accumulators in chunk order (or returned for the caller to add in that
// order); centered moments come at the end, cov(a, b) = (sum ab - sum a sum b / N) / N; then one block per target:
// Cholesky factorization of the covariance of the conditioning set in shared memory and one thread per source.
// The sample plan (chunks), the source tiles and the target tiles are fixed by the problem; each DGEMM is one
// (source tile, target tile, chunk) product of a fixed shape into its own aligned block, and the Ozaki sums are
// exact, so every value is the same whichever blocks, devices and numbers of devices compute it.
#include <torch/extension.h>
#include "test_hooks.h"
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
// the system headers of the multivariate files, which this file includes inside its anonymous namespace (their own
// includes of these are then empty)
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "gaussian_te_bartlett.h"
#include "gaussian_te_multivariate_p_values.h"
// (the stage state of the launch reserve of this extension: kernel_stack_stage.h)
#define TENEX_KERNEL_STACK_STAGE_DEFINE
#include "kernel_stack.h"
#include "kernel_stack_bindings.h"
#include "thread_group.h"
#include "gaussian_te_common.h"
#include "portable_int128.h"
#include "blas_handle_room.h"
#include "cache_release.h"
#include "device_calls_api.h"
#include "trajectory/common/host_memory.h"

namespace {

using gaussian_te::kMaxConditioning;
using gaussian_te::kMaxHistory;

#define GTE_CUDA_CHECK(expr)                                                                       \
    do {                                                                                           \
        cudaError_t err_ = (expr);                                                                 \
        TORCH_CHECK(err_ == cudaSuccess, "CUDA error in ", #expr, ": ", cudaGetErrorString(err_)); \
    } while (0)

void blas_check(cublasStatus_t status, const char* what) {
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS error ", int(status), " in ", what);
}

// gemm_path 0: CUBLAS_DEFAULT_MATH (true float64). 1: the FP64 fixed-point emulation of cuBLAS 13, used whenever
// the library can (EAGER, so a measurement sees the emulated kernels and not a silent float64 fallback), with the
// mantissa bits chosen at run time for float64 accuracy or better (DYNAMIC). 2: the Ozaki path (int8 GEMMs; the
// handle keeps the float64 math of path 0 for the remaining DGEMMs), as do 3 and 5; 4: CUBLAS_PEDANTIC_MATH.
// The handle is made by create_blas_handle (blas_handle_room.h): a creation that fails for want of memory is refused
// typed (MemoryRefusalError), after one more try once the cached blocks of PyTorch are released.
// The kinds of cuBLAS products that a handle of the Gaussian TE runs (tenex_code::BlasProducts, whose modules eager
// loading loads at the first product of each kind): every kind, as the first call of the Gaussian TE reaches the
// float64 products of the moments (gemm_acc) and the products of the GEMM paths that the accuracy probes of the path
// choice run (int8 of the Ozaki paths, float32 and float16 of low_gemm) (the first call under EAGER less the same under
// LAZY: 192 MiB on the RTX A5000 and 216 MiB on the RTX 4090 beyond images of 160 and 182 MiB, more than the int8 and
// float64 kinds; readings eager_paths_sm*.jsonl, path gaussian).
unsigned blas_products(int64_t) { return tenex_code::kBlasAllProducts; }

struct BlasHandle {
    cublasHandle_t handle = nullptr;
    BlasHandle(cudaStream_t stream, int64_t gemm_path) {
        blas_check(tenex_code::create_blas_handle(&handle, "the Gaussian TE", blas_products(gemm_path)),
                   "cublasCreate");
        blas_check(cublasSetStream(handle, stream), "cublasSetStream");
        cublasMath_t mode = CUBLAS_DEFAULT_MATH;
        if (gemm_path == 1) {
#if defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR >= 13
            mode = CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH;
            blas_check(cublasSetMathMode(handle, mode), "cublasSetMathMode");
            blas_check(cublasSetEmulationStrategy(handle, CUBLAS_EMULATION_STRATEGY_EAGER), "cublasSetEmulationStrategy");
            blas_check(cublasSetFixedPointEmulationMantissaControl(handle, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC),
                       "cublasSetFixedPointEmulationMantissaControl");
            return;
#else
            TORCH_CHECK(false, "the emulated GEMM path needs cuBLAS 13 or later");
#endif
        } else if (gemm_path == 4) {
            mode = CUBLAS_PEDANTIC_MATH;           // float32 GEMMs without TF32 or any reduced-precision kernel
        } else {
            TORCH_CHECK(gemm_path == 0 || gemm_path == 2 || gemm_path == 3 || gemm_path == 5,
                        "gemm_path must be in [0, 5]");
        }
        blas_check(cublasSetMathMode(handle, mode), "cublasSetMathMode");
    }
    ~BlasHandle() {
        if (handle) tenex_code::destroy_blas_handle(handle);   // (its size off the call: live handles)
    }
};

constexpr int kThreads = 256;
constexpr int64_t kSamplesPerBlock = 4096;

// A grid holds at most 65,535 blocks in y. A launch whose y index is a row takes the rows [0, n) in pieces of at most
// that many rows: launch(first row of the piece, rows of the piece), and the kernel adds the first row to blockIdx.y.
// Every row is computed as in one launch, so the pieces change no value. launch_rows_limit sets a smaller piece (the
// tests run the pieces on small problems with it).
constexpr int64_t kGridRowsMax = 65535;
std::atomic<int64_t> g_launch_rows{kGridRowsMax};
template <typename F>
void row_pieces(int64_t n, F&& launch) {
    const int64_t piece = g_launch_rows.load();
    for (int64_t first = 0; first < n; first += piece)
        launch(first, static_cast<unsigned>(std::min<int64_t>(n - first, piece)));
}
int64_t launch_rows_limit(int64_t rows) {
    if (rows > 0) g_launch_rows.store(std::min<int64_t>(rows, kGridRowsMax));
    return g_launch_rows.load();
}

// gemm_path 2: the Ozaki scheme on int8 tensor cores. Each row (a source or a TP row) of a chunk is scaled by
// 2^-e with 2^e > max |x| of the row in the chunk (exact) and cut into `slices` exact int8 slices of 7 bits
// (|slice| <= 127). The products of the slice pairs (s, u) with s + u < slices are int8 GEMMs with exact int32 sums
// (cublasGemmEx, CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I, op T x op N, every size a multiple of 16 and every
// operand 256-byte aligned, as the IMMA kernels need on Turing; at most 131,072 samples per chunk keep
// k 127^2 < 2^31). The int32 products of one order d = s + u are added exactly in float64 (each < 2^31, at most
// `slices` of them), then the orders are added from the smallest up with the weights 2^(-7 (d + 2)) and the row
// scales 2^(e_i + e_r), and added to G1. Orders >= slices are dropped (their sum is below about
// 2^(-7 (slices + 1)) k max|S_i| max|TP_r|; 9 slices give about 1e-17 of the correctly rounded products in
// correlation units, below the error of DGEMM). Every sum before the last few float64 additions is exact, so the
// result depends neither on the tile shapes nor on the device count.
// Slicing (slices <= 9): base-128 digits of the int64 m = trunc(x 2^(7 slices - e)), equal bit for bit to the
// iterative rule (kept for slices > 9, with its residual in place in B). With one condition or none and every slice
// in memory, the gathers write the digits of S and TP directly (no float64 copy, no slicing pass); otherwise the TP
// slices are made in groups of `group` slices (every slice buffer reused), so the int8 copies need group bytes per
// TP value. GEMMs: one for each TP slice u against the stacked source slices 0 .. slices - 1 - u (9 GEMMs for
// 9 slices instead of 45 pair GEMMs; each TP slice is read once and the output is wide enough for the tensor cores).
constexpr int64_t kOzakiMaxReduction = 131072;
constexpr int kMaxSlices = 12;
constexpr int kDigitSlices = 9;      // 7 x 9 = 63 bits: the integer slicing fits int64
// Integer products of the int8 paths: the int32 sums of every modulus (CRT) or every order (Ozaki digits, with their
// float64 order sums) are made for product_tile sources (and every TP row of the block) at a time, given by the
// caller: the tile of gaussian_te.run_devices (measured fastest, or PRODUCT_TILE_SOURCES) within its memory bound
// (0: every source of the block), so that they take rows x tile x (4 n_moduli, or 12 slices) bytes and grow with
// the targets of a block, not with its pairs (gaussian_te.call_bytes counts the same bytes). Never a share of the free
// memory. The tile changes no value: every sum is an exact integer and each rebuild or combine reads only its own
// entry.

__host__ __device__ __forceinline__ int64_t round16(int64_t v) { return (v + 15) / 16 * 16; }

__host__ __device__ __forceinline__ int64_t round32(int64_t v) { return (v + 31) / 32 * 32; }

// Rows of a chunk for the slicing route: rows [0, ns_rows) are S rows, source r of source tile a = r / s_tile at
// s + a s_stride + (r % s_tile) nc; then the TP rows in target tile order, row r of tile t = r / tile_rows at
// tp + t tstride + (r % tile_rows) nc.
struct RowMap {
    double* s;
    int64_t ns_rows, s_tile, s_stride;
    double* tp;
    int64_t tile_rows, tstride, nc;
    __device__ __forceinline__ double* row(int64_t r) const {
        if (r < ns_rows) {
            const int64_t a = r / s_tile;
            return s + a * s_stride + (r - a * s_tile) * nc;
        }
        r -= ns_rows;
        const int64_t t = r / tile_rows;
        return tp + t * tstride + (r - t * tile_rows) * nc;
    }
};

// G1 (sources x the [F; P_1 .. P_k] rows of every target) in blocks: target tile t and source tile a at
// (t n_stiles + a) blk doubles (blk = s_tile kv tile rounded up to 256 bytes), each block row-major: the sources of
// the tile x the kv w TP rows of the target tile (w = tile, or fewer in the last tile; row in_tile = tile_tp_row).
struct G1Layout {
    int64_t s_tile, n_stiles, blk, kv, tile, nb;
    __host__ __device__ __forceinline__ int64_t at(int64_t i, int64_t in_tile, int64_t t) const {
        const int64_t a = i / s_tile, w = (nb - t * tile < tile) ? nb - t * tile : tile;
        return (t * n_stiles + a) * blk + (i - a * s_tile) * kv * w + in_tile;
    }
    int64_t size() const { return ((nb + tile - 1) / tile) * n_stiles * blk; }
};

// e of each row r0 <= r < nrows: 2^e > max |x| (frexp: max = f 2^e with f in [0.5, 1)), 0 for a row of zeros.
__global__ void row_exponent_kernel(RowMap rows, int64_t nrows, int* expo, int64_t r0 = 0) {
    __shared__ double shared[kThreads];
    for (int64_t r = r0 + blockIdx.x; r < nrows; r += gridDim.x) {
        const double* x = rows.row(r);
        double m = 0.0;
        for (int64_t k = threadIdx.x; k < rows.nc; k += blockDim.x) m = fmax(m, fabs(x[k]));
        shared[threadIdx.x] = m;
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

// Slices [u0, u1) of every row: v = x 2^-e for the first slice (u0 == 0), else the residual kept in x; slice
// u = trunc(128 v), v <- 128 v - slice (both exact). The residual is written back only when slices follow.
// out[(u - u0) rows_pad + r][k], padded entries left as they are (zeroed by the caller).
__global__ void slice_kernel(RowMap rows, int64_t nrows, const int* expo, int u0, int u1, bool keep_residual,
                             int8_t* out, int64_t rows_pad, int64_t ncp) {
    for (int64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        double* x = rows.row(r);
        const int e = expo[r];
        for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < rows.nc;
             k += int64_t(gridDim.x) * blockDim.x) {
            double v = x[k];
            if (u0 == 0) v = ldexp(v, -e);
            for (int u = u0; u < u1; ++u) {
                const double sc = v * 128.0;
                const double sl = trunc(sc);
                v = sc - sl;
                out[(int64_t(u - u0) * rows_pad + r) * ncp + k] = static_cast<int8_t>(sl);
            }
            if (keep_residual) x[k] = v;
        }
    }
}

// Slices [u0, u1) of every row as base-128 digits (slices <= 9): m = trunc(x 2^(7 slices - e)) is exact in int64
// (|x 2^-e| < 1, so |m| < 2^63), and digit u (from the top) of |m| with the sign of x equals the slice u of the
// iterative trunc rule of slice_kernel bit for bit (both are the base-128 expansion of x 2^-e truncated after
// `slices` digits). One float64 scaling per value instead of three float64 operations per slice (float64 is
// 1/32 to 1/64 of float32 on the consumer parts), and no residual to keep, so the groups need not be in order.
__global__ void slice_digits_kernel(RowMap rows, int64_t nrows, const int* expo, int slices, int u0, int u1,
                                    int8_t* out, int64_t rows_pad, int64_t ncp) {
    for (int64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        const double* x = rows.row(r);
        const int e = expo[r];
        for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < rows.nc;
             k += int64_t(gridDim.x) * blockDim.x) {
            const long long m = static_cast<long long>(ldexp(x[k], 7 * slices - e));   // truncation toward zero
            const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m) : static_cast<unsigned long long>(m);
            for (int u = u0; u < u1; ++u) {
                const int digit = int((a >> (7 * (slices - 1 - u))) & 127ull);
                out[(int64_t(u - u0) * rows_pad + r) * ncp + k] = static_cast<int8_t>(m < 0 ? -digit : digit);
            }
        }
    }
}

// C (rows_pad x n_src_slices nsp, column-major int32) is TP slice u times the stacked source slices 0 .. n - 1
// (n = slices - u); column j = s nsp + i belongs to order s + u: D[s + u] element (r, i) += C (exact below 2^53).
__global__ void add_orders_kernel(const int32_t* C, int64_t rows_pad, int64_t nsp, int n_src_slices, int u,
                                  double* D) {
    const int64_t count = rows_pad * nsp * n_src_slices;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < count; id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t j = id / rows_pad, r = id - j * rows_pad;
        const int64_t s = j / nsp, i = j - s * nsp;
        D[(s + u) * rows_pad * nsp + r + i * rows_pad] += double(C[id]);
    }
}

// G1 += (sum over d from slices - 1 down to 0 of D_d 2^(-7 (d + 2))) 2^(e_i + e_r), D_d element (r, i) at
// d rows_pad nsp + r + i rows_pad; TP row r of target tile t = r / tile_rows is row r % tile_rows of that tile.
// i0: the first source of D (D holds sources i0 .. i0 + ns; e_src starts at source i0).
__global__ void ozaki_combine_kernel(const double* D, int slices, int64_t ns, int64_t nrows, int64_t rows_pad,
                                     int64_t nsp, const int* e_src, const int* e_tp, int64_t tile_rows, G1Layout g1,
                                     double* G1, int64_t i0 = 0) {
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < ns * nrows;
         id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = id / nrows, r = id % nrows;
        double total = 0.0;
        for (int d = slices - 1; d >= 0; --d) total += ldexp(D[int64_t(d) * rows_pad * nsp + r + i * rows_pad], -7 * (d + 2));
        const double v = ldexp(total, e_src[i] + e_tp[r]);
        const int64_t t = r / tile_rows;
        G1[g1.at(i0 + i, r - t * tile_rows, t)] += v;
    }
}

// C (rows_pad x nsp, column-major, int32) = A (rows_pad x ncp, row-major int8) B (nsp x ncp, row-major int8)^T
void int8_gemm(cublasHandle_t handle, const int8_t* a, int64_t rows_pad, const int8_t* b, int64_t nsp, int64_t ncp,
               int32_t* c) {
    TORCH_CHECK(rows_pad <= INT32_MAX && nsp <= INT32_MAX && ncp <= INT32_MAX, "int8 GEMM exceeds int32 sizes");
    const int32_t alpha = 1, beta = 0;
    blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows_pad), int(nsp), int(ncp), &alpha, a, CUDA_R_8I,
                            int(ncp), b, CUDA_R_8I, int(ncp), &beta, c, CUDA_R_32I, int(rows_pad), CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx (int8)");
}

// gemm_path 3: the Ozaki scheme with the Chinese remainder theorem on int8 tensor cores. Each row of a chunk is
// scaled by 2^(bits - e) (2^e > max |x| of the row, as for the slices) and rounded to the nearest integer X
// (|X| <= 2^bits). The exact integer products C = sum X_s X_t over the samples of the chunk are computed modulo
// n_moduli pairwise coprime moduli m_i <= 256 by int8 GEMMs of the balanced residues, one strided batched GEMM for all
// the moduli. A chunk of at most 131,072 samples keeps every int32 sum right: the residues of the moduli up to 255
// are at most 127 in size (127^2 x 131,072 < 2^31), and the sum of the modulus 256 (residues down to -128) can reach
// 2^31 and wrap, which leaves its value modulo 256 unchanged. C is rebuilt
// from its residues by Garner's mixed-radix algorithm with balanced digits (every step in small integers, exact),
// evaluated in double-double and scaled by 2^(e_s + e_t - 2 bits). bits is fixed by the moduli and the longest chunk
// of the whole plan (K samples) so that M = prod m_i > 2 K 2^(2 bits) + 1: C is exact, and the only approximation
// is the rounding of the inputs to bits-bit integers (15 moduli give bits 50 for K = 65,536, below the error of a
// DGEMM; 8 moduli give bits 23, the float32 level). The GEMM count is the moduli count, against the slice pairs
// of gemm_path 2 (45 for 9 slices). Every step is exact integer arithmetic until the final rounding, so the result
// depends neither on the tiles, nor on the devices, nor on the architecture.
constexpr int kMaxModuli = 20;
const int kCrtModuli[kMaxModuli] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                                     223, 211, 199, 197, 193, 191, 181, 179, 173, 167};
__constant__ int c_crt_m[kMaxModuli];
__constant__ float c_crt_inv[kMaxModuli];               // 1 / m_i: a quotient estimate, corrected by one step
__constant__ int c_crt_p21[kMaxModuli];                 // 2^21 mod m_i
__constant__ int c_crt_p42[kMaxModuli];                 // 2^42 mod m_i
__constant__ int c_crt_garner[kMaxModuli][kMaxModuli];  // [i][j] = m_j^-1 mod m_i, j < i
__constant__ unsigned c_crt_magic[kMaxModuli];           // ceil(2^32 / m_i): residues of int32 sums without %

int crt_inverse(int a, int m) {
    int t = 0, nt = 1, r = m, nr = ((a % m) + m) % m;
    while (nr != 0) {
        const int q = r / nr;
        int tmp = t - q * nt;
        t = nt;
        nt = tmp;
        tmp = r - q * nr;
        r = nr;
        nr = tmp;
    }
    return t < 0 ? t + m : t;
}

// The tables of the moduli in the constant memory of a device (one copy for each device), uploaded once.
void crt_tables(int device) {
    static std::mutex mu;
    static std::vector<char> done;
    std::lock_guard<std::mutex> lock(mu);
    if (int(done.size()) <= device) done.resize(size_t(device) + 1, 0);
    if (done[size_t(device)]) return;
    int p21[kMaxModuli], p42[kMaxModuli], garner[kMaxModuli][kMaxModuli] = {};
    float inv[kMaxModuli];
    unsigned magic[kMaxModuli];
    for (int i = 0; i < kMaxModuli; ++i) {
        const int m = kCrtModuli[i];
        inv[i] = 1.0f / float(m);
        magic[i] = unsigned(((uint64_t(1) << 32) + uint64_t(m) - 1) / uint64_t(m));
        p21[i] = int((uint64_t(1) << 21) % uint64_t(m));
        p42[i] = int((uint64_t(1) << 42) % uint64_t(m));
        for (int j = 0; j < i; ++j) garner[i][j] = crt_inverse(kCrtModuli[j] % m, m);
    }
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device)));
    GTE_CUDA_CHECK(cudaMemcpyToSymbol(c_crt_m, kCrtModuli, sizeof(kCrtModuli)));
    GTE_CUDA_CHECK(cudaMemcpyToSymbol(c_crt_inv, inv, sizeof(inv)));
    GTE_CUDA_CHECK(cudaMemcpyToSymbol(c_crt_p21, p21, sizeof(p21)));
    GTE_CUDA_CHECK(cudaMemcpyToSymbol(c_crt_p42, p42, sizeof(p42)));
    GTE_CUDA_CHECK(cudaMemcpyToSymbol(c_crt_garner, garner, sizeof(garner)));
    GTE_CUDA_CHECK(cudaMemcpyToSymbol(c_crt_magic, magic, sizeof(magic)));
    done[size_t(device)] = 1;
}

// Largest bits (at most 53, the significand of a float64) with M > 2 K 2^(2 bits) + 1 for the first n moduli and
// chunks of at most K samples (0 or less when the moduli cannot hold such sums); the margin of 1e-6 in log2 keeps the
// strict inequality (checked against exact integers in the tests).
int crt_bits_for(int n, int64_t K) {
    long double lm = 0.0L;
    for (int i = 0; i < n; ++i) lm += log2l((long double)kCrtModuli[i]);
    const long double room = lm - 1.0L - log2l((long double)std::max<int64_t>(K, 1)) - 1e-6L;
    return std::min(53, int(floorl(room / 2.0L)));
}

// Top digits of the rebuild that are folded exactly in 128-bit integers (crt_combine_kernel): the largest F for which
// every partial value of the Horner sum of digits n - 1 .. n - F stays below 2^103 (|digit_i| <= floor(m_i / 2)).
int crt_fold_for(int n) {
    int best = 1;
    for (int F = 1; F <= n; ++F) {
        long double bound = 0.0L, prod = 1.0L;
        for (int i = n - F; i < n; ++i) {
            bound += (kCrtModuli[i] / 2) * prod;
            prod *= kCrtModuli[i];
        }
        if (bound < ldexpl(1.0L, 103)) best = F;
        else break;
    }
    return best;
}

// t mod m_i in [0, m_i) for 0 <= t < 2^22: a float quotient estimate (exact t, error below one) and one correction
__device__ __forceinline__ int crt_mod(int t, int i) {
    const int m = c_crt_m[i];
    const int q = __float2int_rz(float(t) * c_crt_inv[i]);
    int r = t - q * m;
    if (r < 0) r += m;
    else if (r >= m) r -= m;
    return r;
}

// The n_moduli balanced residues (in [-(m/2), (m - 1)/2], int8) of X = rint(v 2^shift), |X| <= 2^53, residue i at
// out[i * plane_stride]: |X| in three 21-bit limbs, each reduced, recombined with 2^21 and 2^42 mod m_i.
__device__ __forceinline__ void write_residues(double v, int shift, int n_moduli, int8_t* out, int64_t plane_stride) {
    const long long x = llrint(ldexp(v, shift));
    const bool neg = x < 0;
    const unsigned long long u = neg ? 0ull - static_cast<unsigned long long>(x) : static_cast<unsigned long long>(x);
    const int l0 = int(u & 0x1fffffull), l1 = int((u >> 21) & 0x1fffffull), l2 = int(u >> 42);
    for (int i = 0; i < n_moduli; ++i) {
        const int m = c_crt_m[i];
        int r = crt_mod(crt_mod(l2, i) * c_crt_p42[i] + crt_mod(l1, i) * c_crt_p21[i] + crt_mod(l0, i), i);
        if (neg && r) r = m - r;
        out[int64_t(i) * plane_stride] = static_cast<int8_t>(r > (m - 1) / 2 ? r - m : r);
    }
}

// Residues of every row of the float64 rows (the route without residues from the gathers): plane i, row r, sample k
// at out[(i rows_pad + r) ncp + k]; padded entries are left as they are (zeroed by the caller).
__global__ void residue_rows_kernel(RowMap rows, int64_t nrows, const int* expo, int n_moduli, int bits, int8_t* out,
                                    int64_t rows_pad, int64_t ncp) {
    for (int64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        const double* x = rows.row(r);
        const int e = expo[r];
        for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < rows.nc;
             k += int64_t(gridDim.x) * blockDim.x)
            write_residues(x[k], bits - e, n_moduli, out + r * ncp + k, rows_pad * ncp);
    }
}

__device__ __forceinline__ void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

// t mod m_i in [0, m_i) for an int32 t with |t| < 2^31 (a GEMM sum of residues): |t| reduced by a multiply-high with
// ceil(2^32 / m_i) (the quotient estimate is the true quotient or one more, so one correction), then the sign.
__device__ __forceinline__ int crt_mod_i32(int t, int i) {
    const int m = c_crt_m[i];
    const unsigned u = t < 0 ? 0u - unsigned(t) : unsigned(t);
    const unsigned q = __umulhi(u, c_crt_magic[i]);
    int r = int(u - q * unsigned(m));                     // the true remainder, or that minus m
    if (r < 0) r += m;
    return (t < 0 && r) ? m - r : r;
}

// (hi, lo) = (fl(X), X - fl(X)) for an integer |X| < 2^103: round to nearest even of the 128-bit value (a 64-bit
// window with the bits below it as a sticky bit), then the exact remainder (|lo| <= 2^50).
__device__ __forceinline__ void int128_to_double_double(tnx_int128 X, double& hi, double& lo) {
    const bool neg = X < 0;
    const tnx_uint128 u = neg ? (tnx_uint128)(-X) : (tnx_uint128)X;
    const unsigned long long top = (unsigned long long)(u >> 64);
    double d;
    if (top == 0) {
        d = __ull2double_rn((unsigned long long)u);
    } else {
        const int s = 64 - __clzll((long long)top);
        unsigned long long w = (unsigned long long)(u >> s);
        if (u & ((((tnx_uint128)1) << s) - 1)) w |= 1ull;
        d = ldexp(__ull2double_rn(w), s);
    }
    tnx_uint128 du = 0;                              // |d| as an exact integer
    const unsigned long long bits = (unsigned long long)__double_as_longlong(d);
    if (bits) {
        const int e = int((bits >> 52) & 0x7ff) - 1075;
        const unsigned long long mant = (bits & ((1ull << 52) - 1)) | (1ull << 52);
        du = e >= 0 ? ((tnx_uint128)mant) << e : (tnx_uint128)(mant >> -e);
    }
    const tnx_int128 dX = neg ? -(tnx_int128)du : (tnx_int128)du;
    hi = neg ? -d : d;
    lo = __ll2double_rn((long long)(X - dX));
}

// One Horner step of the rebuild in double-double: (hi, lo) <- (hi, lo) m + v.
__device__ __forceinline__ void crt_dd_step(double& hi, double& lo, double m, int v) {
    const double p = hi * m;
    const double pe = __fma_rn(hi, m, -p);
    const double q = __fma_rn(lo, m, pe);
    double s1, e1, s2, e2;
    two_sum(p, double(v), s1, e1);
    two_sum(s1, q + e1, s2, e2);
    hi = s2;
    lo = e2;
}

// G1 += C 2^(e_s + e_t - 2 bits) for the sources [s0, s0 + sn) and every TP row: C rebuilt from the int32 GEMM sums
// of its residues (plane q at q rows_pad nst, element (r, j) at j rows_pad + r) by Garner's algorithm with balanced
// digits, v_0 = r_0, v_i = (((r_i - v_0) c_i0 - v_1) c_i1 - ... - v_(i-1)) c_i,i-1 mod m_i (exact small integers; the
// difference is taken as r - v + 2 m_i, which has its residue and keeps the product below 2^22), and
// C = v_0 + m_0 (v_1 + m_1 (v_2 + ...)) (the unique value in [-M/2, M/2) with these residues), evaluated by Horner:
// the top FOLD digits exactly in 128-bit integers (every partial value below 2^103), turned into the double-double
// pair (fl(X), X - fl(X)), then the remaining steps in double-double. Below 2^103 every double-double step is exact
// and its pair is that same (fl(X), X - fl(X)), so the result equals a double-double evaluation of every step.
template <int N, int FOLD>
__global__ void crt_combine_n_kernel(const int32_t* C, int64_t s0, int64_t sn, int64_t nst, int64_t nrows,
                                     int64_t rows_pad, const int* e_src, const int* e_tp, int two_bits, int64_t tile_rows,
                                     G1Layout g1, double* G1) {
    const int64_t total = sn * nrows;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < total; id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t j = id / nrows, r = id - j * nrows;
        const int32_t* c = C + j * rows_pad + r;
        int v[N];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int m = c_crt_m[i];
            int t = crt_mod_i32(__ldg(c + int64_t(i) * nst * rows_pad), i);
#pragma unroll
            for (int q = 0; q < i; ++q) t = crt_mod((t - v[q] + 2 * m) * c_crt_garner[i][q], i);
            v[i] = t > (m - 1) / 2 ? t - m : t;
        }
        tnx_int128 X = v[N - 1];
#pragma unroll
        for (int i = N - 2; i >= N - FOLD; --i) X = X * c_crt_m[i] + v[i];
        double hi, lo;
        int128_to_double_double(X, hi, lo);
#pragma unroll
        for (int i = N - FOLD - 1; i >= 0; --i) crt_dd_step(hi, lo, double(c_crt_m[i]), v[i]);
        const int64_t i_src = s0 + j, t = r / tile_rows;
        G1[g1.at(i_src, r - t * tile_rows, t)] += ldexp(hi + lo, e_src[i_src] + e_tp[r] - two_bits);
    }
}

// The same for any moduli count (the probes and tests use 2 .. kMaxModuli): runtime loops.
__global__ void crt_combine_kernel(const int32_t* C, int n_moduli, int fold, int64_t s0, int64_t sn, int64_t nst,
                                   int64_t nrows, int64_t rows_pad, const int* e_src, const int* e_tp, int two_bits,
                                   int64_t tile_rows, G1Layout g1, double* G1) {
    const int64_t total = sn * nrows;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < total; id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t j = id / nrows, r = id - j * nrows;
        int v[kMaxModuli];
        for (int i = 0; i < n_moduli; ++i) {
            const int m = c_crt_m[i];
            int t = crt_mod_i32(C[(int64_t(i) * nst + j) * rows_pad + r], i);
            for (int q = 0; q < i; ++q) t = crt_mod((t - v[q] + 2 * m) * c_crt_garner[i][q], i);
            v[i] = t > (m - 1) / 2 ? t - m : t;
        }
        tnx_int128 X = v[n_moduli - 1];
        for (int i = n_moduli - 2; i >= n_moduli - fold; --i) X = X * c_crt_m[i] + v[i];
        double hi, lo;
        int128_to_double_double(X, hi, lo);
        for (int i = n_moduli - fold - 1; i >= 0; --i) crt_dd_step(hi, lo, double(c_crt_m[i]), v[i]);
        const int64_t i_src = s0 + j, t = r / tile_rows;
        G1[g1.at(i_src, r - t * tile_rows, t)] += ldexp(hi + lo, e_src[i_src] + e_tp[r] - two_bits);
    }
}

void launch_crt_combine(cudaStream_t stream, const int32_t* C, int n_moduli, int64_t s0, int64_t sn, int64_t nst,
                        int64_t nrows, int64_t rows_pad, const int* e_src, const int* e_tp, int two_bits,
                        int64_t tile_rows, const G1Layout& g1, double* G1) {
    const int fold = crt_fold_for(n_moduli);
    const unsigned grid = unsigned(std::min<int64_t>((sn * nrows + 255) / 256, 65535));
    if (n_moduli == 16 && fold == 13)
        crt_combine_n_kernel<16, 13><<<grid, 256, 0, stream>>>(C, s0, sn, nst, nrows, rows_pad, e_src, e_tp, two_bits,
                                                                tile_rows, g1, G1);
    else if (n_moduli == 8 && fold == 8)
        crt_combine_n_kernel<8, 8><<<grid, 256, 0, stream>>>(C, s0, sn, nst, nrows, rows_pad, e_src, e_tp, two_bits,
                                                              tile_rows, g1, G1);
    else if (n_moduli == 7 && fold == 7)
        crt_combine_n_kernel<7, 7><<<grid, 256, 0, stream>>>(C, s0, sn, nst, nrows, rows_pad, e_src, e_tp, two_bits,
                                                              tile_rows, g1, G1);
    else
        crt_combine_kernel<<<grid, 256, 0, stream>>>(C, n_moduli, fold, s0, sn, nst, nrows, rows_pad, e_src, e_tp,
                                                     two_bits, tile_rows, g1, G1);
    GTE_CUDA_CHECK(cudaGetLastError());
}

// C (n_moduli planes of rows_pad x nst int32, column-major) = TP planes (rows_pad x ncp int8, row-major, plane stride
// rows_pad ncp) times the source planes (nst rows from s, ncp each, plane stride nsp ncp)^T: one strided batched GEMM
// over the moduli (every size a multiple of 16 and every operand 256-byte aligned, as for the slices).
void crt_gemm(cublasHandle_t handle, const int8_t* tp, int64_t rows_pad, const int8_t* s, int64_t nsp, int64_t nst,
              int64_t ncp, int n_moduli, int32_t* C) {
    TORCH_CHECK(rows_pad <= INT32_MAX && nst <= INT32_MAX && ncp <= INT32_MAX, "int8 GEMM exceeds int32 sizes");
    const int32_t alpha = 1, beta = 0;
    blas_check(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows_pad), int(nst), int(ncp), &alpha,
                                          tp, CUDA_R_8I, int(ncp), rows_pad * ncp, s, CUDA_R_8I, int(ncp), nsp * ncp,
                                          &beta, C, CUDA_R_32I, int(rows_pad), rows_pad * nst, n_moduli,
                                          CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
               "cublasGemmStridedBatchedEx (int8)");
}

// Buffers of the Ozaki path, sized once for the largest chunk.
struct OzakiBuffers {
    torch::Tensor s_slices, tp_slices, order_sums, product, expo;
    int slices = 0, group = 0, bits = 0;   // slices: the slices (gemm_path 2) or the moduli (gemm_path 3, crt)
    bool crt = false;
    // rows_pad: the padded TP rows of the current target step (the row count of the TP planes and of the GEMMs);
    // rows_cap: those of the largest step, which sized the buffers
    int64_t nsp = 0, rows_pad = 0, rows_cap = 0, ncp_max = 0, crt_tile = 0;
};

// tile_sources: sources of the order sums and products at a time (the digit route, ozaki_products); 0 for every
// source of the block (the route of ozaki_chunk).
// The budget of ozaki_alloc for the TP slices of the non-digit route: twice the bytes of every slice of S and TP, so that
// a group holds max(1, min(slices, slices (nsp + rows) / (2 rows))) slices: a size of the problem only (the plans of the
// callers count it, gaussian_te.ozaki_group; the groups change no value).
double ozaki_slice_budget(int slices, int64_t ns, int64_t nrows, int64_t max_nc) {
    return 2.0 * (double(slices) * double(round16(std::max<int64_t>(ns, 1)) + round16(std::max<int64_t>(nrows, 1))) *
                  double(round16(std::max<int64_t>(max_nc, 1))));
}

OzakiBuffers ozaki_alloc(const torch::Device& dev, int slices, int64_t ns, int64_t nrows, int64_t max_nc,
                         double budget, int64_t tile_sources = 0) {
    OzakiBuffers o;
    o.slices = slices;
    o.nsp = round16(std::max<int64_t>(ns, 1));
    o.rows_pad = o.rows_cap = round16(std::max<int64_t>(nrows, 1));
    o.ncp_max = round16(std::max<int64_t>(max_nc, 1));
    // TP slices in groups: as many slices per pass as a quarter of the budget holds (at least one); the budget is a
    // size of the problem (ozaki_slice_budget, or four times every slice in digit mode), never the free memory
    const double per_slice = double(o.rows_pad) * double(o.ncp_max);
    o.group = int(std::max<int64_t>(1, std::min<int64_t>(slices, int64_t(0.25 * budget / per_slice))));
    auto i8 = torch::TensorOptions().dtype(torch::kInt8).device(dev);
    o.s_slices = torch::empty({int64_t(slices) * o.nsp * o.ncp_max}, i8);
    o.tp_slices = torch::empty({int64_t(o.group) * o.rows_pad * o.ncp_max}, i8);
    o.crt_tile = tile_sources > 0 ? std::min<int64_t>(o.nsp, round16(tile_sources)) : o.nsp;
    o.order_sums = torch::empty({int64_t(slices) * o.rows_pad * o.crt_tile},
                                torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    o.product = torch::empty({o.rows_pad * o.crt_tile * slices}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    o.expo = torch::empty({ns + nrows}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    return o;
}


// Buffers of the CRT path (gemm_path 3): every residue plane of S and TP (all the moduli enter one batched GEMM
// and the rebuild needs all of them), the int32 sums of crt_tile sources at a time (tile_sources, or every source of
// the block when tile_sources <= 0 or more) and the exponents.
OzakiBuffers crt_alloc(const torch::Device& dev, int n_moduli, int bits, int64_t ns, int64_t nrows, int64_t max_nc,
                       int64_t tile_sources = 0) {
    OzakiBuffers o;
    o.crt = true;
    o.slices = n_moduli;
    o.group = n_moduli;
    o.bits = bits;
    o.nsp = round16(std::max<int64_t>(ns, 1));
    o.rows_pad = o.rows_cap = round16(std::max<int64_t>(nrows, 1));
    o.ncp_max = round16(std::max<int64_t>(max_nc, 1));
    o.crt_tile = tile_sources > 0 ? std::min<int64_t>(o.nsp, round16(tile_sources)) : o.nsp;
    auto i8 = torch::TensorOptions().dtype(torch::kInt8).device(dev);
    o.s_slices = torch::empty({int64_t(n_moduli) * o.nsp * o.ncp_max}, i8);
    o.tp_slices = torch::empty({int64_t(n_moduli) * o.rows_pad * o.ncp_max}, i8);
    o.product = torch::empty({int64_t(n_moduli) * o.rows_pad * o.crt_tile},
                             torch::TensorOptions().dtype(torch::kInt32).device(dev));
    o.expo = torch::empty({ns + nrows}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    return o;
}

// GEMMs and rebuild of the CRT path when the residue planes of S (sources in order, nsp rows a plane) and TP (Ozaki
// row order, rows_pad rows a plane) and o.expo (sources, then TP rows) are filled: G1 += S TP^T.
void crt_products(cublasHandle_t handle, cudaStream_t stream, OzakiBuffers& o, int64_t ns, int64_t nrows,
                  int64_t tile_rows, const G1Layout& g1l, int64_t nc, double* G1, const std::function<void(int)>& stage) {
    const int64_t ncp = round16(nc);
    int32_t* C = o.product.data_ptr<int32_t>();
    const int* expo = o.expo.data_ptr<int>();
    for (int64_t s0 = 0; s0 < ns; s0 += o.crt_tile) {
        const int64_t sn = std::min(o.crt_tile, ns - s0), nst = round16(sn);
        stage(1);
        crt_gemm(handle, o.tp_slices.data_ptr<int8_t>(), o.rows_pad, o.s_slices.data_ptr<int8_t>() + s0 * ncp, o.nsp,
                 nst, ncp, o.slices, C);
        stage(2);
        launch_crt_combine(stream, C, o.slices, s0, sn, nst, nrows, o.rows_pad, expo, expo + ns, 2 * o.bits, tile_rows,
                           g1l, G1);
    }
    stage(3);
}

// The CRT path from float64 rows (more than one condition: no residues from the gathers): exponents of the rows of
// the chunk, the residues of every row, then crt_products. with_sources: the exponents and residues of the S rows too
// (the first target step of a chunk); the later steps of the chunk reuse them.
void crt_chunk(cublasHandle_t handle, cudaStream_t stream, OzakiBuffers& o, double* S, int64_t ns, int64_t s_tile,
               int64_t s_stride, double* TP, int64_t nrows, int64_t tile_rows, int64_t tstride, int64_t nc,
               const G1Layout& g1l, double* G1, const std::function<void(int)>& stage, bool with_sources = true) {
    const int64_t ncp = round16(nc), nsp = o.nsp, rows_pad = round16(std::max<int64_t>(nrows, 1));
    TORCH_CHECK(nc <= kOzakiMaxReduction && ncp <= o.ncp_max && rows_pad <= o.rows_cap, "CRT chunk too long: ", nc);
    o.rows_pad = rows_pad;
    int* expo = o.expo.data_ptr<int>();
    stage(0);
    RowMap all{S, ns, s_tile, s_stride, TP, tile_rows, tstride, nc};
    const int64_t r0 = with_sources ? 0 : ns;
    row_exponent_kernel<<<unsigned(std::min<int64_t>(ns + nrows - r0, 65535)), kThreads, 0, stream>>>(all, ns + nrows,
                                                                                                    expo, r0);
    const unsigned gx = unsigned(std::max<int64_t>(1, std::min<int64_t>((nc + kThreads - 1) / kThreads, 64)));
    if (with_sources)
        GTE_CUDA_CHECK(cudaMemsetAsync(o.s_slices.data_ptr<int8_t>(), 0, size_t(o.slices) * nsp * ncp, stream));
    GTE_CUDA_CHECK(cudaMemsetAsync(o.tp_slices.data_ptr<int8_t>(), 0, size_t(o.slices) * rows_pad * ncp, stream));
    RowMap srows{S, ns, s_tile, s_stride, nullptr, 1, 0, nc};
    if (with_sources)
        residue_rows_kernel<<<dim3(gx, unsigned(std::min<int64_t>(ns, 65535))), kThreads, 0, stream>>>(
            srows, ns, expo, o.slices, o.bits, o.s_slices.data_ptr<int8_t>(), nsp, ncp);
    RowMap trows{nullptr, 0, 1, 0, TP, tile_rows, tstride, nc};
    residue_rows_kernel<<<dim3(gx, unsigned(std::min<int64_t>(nrows, 65535))), kThreads, 0, stream>>>(
        trows, nrows, expo + ns, o.slices, o.bits, o.tp_slices.data_ptr<int8_t>(), rows_pad, ncp);
    GTE_CUDA_CHECK(cudaGetLastError());
    crt_products(handle, stream, o, ns, nrows, tile_rows, g1l, nc, G1, stage);
}

// G1 += S TP^T for one chunk (S: ns rows in source tiles, TP: nrows rows in tile order, both nc long; TP is
// overwritten by the residual when the slices come in more than one group). Stage events: slicing, GEMMs, combine.
void ozaki_chunk(cublasHandle_t handle, cudaStream_t stream, OzakiBuffers& o, double* S, int64_t ns, int64_t s_tile,
                 int64_t s_stride, double* TP, int64_t nrows, int64_t tile_rows, int64_t tstride, int64_t nc,
                 const G1Layout& g1l, double* G1, const std::function<void(int)>& stage, bool iterative = false,
                 bool with_sources = true) {
    const int64_t ncp = round16(nc), nsp = o.nsp, rows_pad = round16(std::max<int64_t>(nrows, 1));
    TORCH_CHECK(nc <= kOzakiMaxReduction && ncp <= o.ncp_max && rows_pad <= o.rows_cap, "Ozaki chunk too long: ", nc);
    o.rows_pad = rows_pad;
    int* expo = o.expo.data_ptr<int>();
    int8_t* ssl = o.s_slices.data_ptr<int8_t>();
    int8_t* tsl = o.tp_slices.data_ptr<int8_t>();
    double* D = o.order_sums.data_ptr<double>();
    int32_t* C = o.product.data_ptr<int32_t>();
    stage(0);
    RowMap all{S, ns, s_tile, s_stride, TP, tile_rows, tstride, nc};
    const int64_t r0 = with_sources ? 0 : ns;
    row_exponent_kernel<<<unsigned(std::min<int64_t>(ns + nrows - r0, 65535)), kThreads, 0, stream>>>(all, ns + nrows,
                                                                                                    expo, r0);
    const unsigned gx = unsigned(std::max<int64_t>(1, std::min<int64_t>((nc + kThreads - 1) / kThreads, 64)));
    RowMap srows{S, ns, s_tile, s_stride, nullptr, 1, 0, nc};
    const bool digits = o.slices <= kDigitSlices && !iterative;
    if (with_sources) {
        GTE_CUDA_CHECK(cudaMemsetAsync(ssl, 0, size_t(o.slices) * nsp * ncp, stream));
        if (digits)
            slice_digits_kernel<<<dim3(gx, unsigned(std::min<int64_t>(ns, 65535))), kThreads, 0, stream>>>(
                srows, ns, expo, o.slices, 0, o.slices, ssl, nsp, ncp);
        else
            slice_kernel<<<dim3(gx, unsigned(std::min<int64_t>(ns, 65535))), kThreads, 0, stream>>>(
                srows, ns, expo, 0, o.slices, false, ssl, nsp, ncp);
    }
    GTE_CUDA_CHECK(cudaMemsetAsync(D, 0, size_t(o.slices) * rows_pad * nsp * sizeof(double), stream));
    GTE_CUDA_CHECK(cudaGetLastError());
    RowMap trows{nullptr, 0, 1, 0, TP, tile_rows, tstride, nc};
    for (int u0 = 0; u0 < o.slices; u0 += o.group) {
        const int u1 = std::min(o.slices, u0 + o.group);
        stage(0);
        GTE_CUDA_CHECK(cudaMemsetAsync(tsl, 0, size_t(u1 - u0) * rows_pad * ncp, stream));
        if (digits)
            slice_digits_kernel<<<dim3(gx, unsigned(std::min<int64_t>(nrows, 65535))), kThreads, 0, stream>>>(
                trows, nrows, expo + ns, o.slices, u0, u1, tsl, rows_pad, ncp);
        else
            slice_kernel<<<dim3(gx, unsigned(std::min<int64_t>(nrows, 65535))), kThreads, 0, stream>>>(
                trows, nrows, expo + ns, u0, u1, u1 < o.slices, tsl, rows_pad, ncp);
        GTE_CUDA_CHECK(cudaGetLastError());
        stage(1);
        // one GEMM for each TP slice u against the stacked source slices 0 .. slices - 1 - u (contiguous in
        // s_slices): the TP slice is read once and the output is (slices - u) nsp wide (GEMM-B2 rule: fewest GEMMs)
        for (int u = u0; u < u1; ++u) {
            const int n_src = o.slices - u;
            int8_gemm(handle, tsl + int64_t(u - u0) * rows_pad * ncp, rows_pad, ssl, int64_t(n_src) * nsp, ncp, C);
            const int64_t count = rows_pad * nsp * n_src;
            add_orders_kernel<<<unsigned(std::min<int64_t>((count + 255) / 256, 8192)), 256, 0, stream>>>(
                C, rows_pad, nsp, n_src, u, D);
        }
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    stage(2);
    const int64_t total = ns * nrows;
    ozaki_combine_kernel<<<unsigned(std::min<int64_t>((total + 255) / 256, 65535)), 256, 0, stream>>>(
        D, o.slices, ns, nrows, rows_pad, nsp, expo, expo + ns, tile_rows, g1l, G1);
    GTE_CUDA_CHECK(cudaGetLastError());
    stage(3);
}

// out (ra x rb, row-major) = a (ra x n, row-major) b^T + beta out
void gemm_acc(BlasHandle& blas, const double* a, int64_t ra, const double* b, int64_t rb, int64_t n, double beta,
              double* out) {
    if (ra == 0 || rb == 0 || n == 0) return;
    TORCH_CHECK(n <= INT32_MAX && ra <= INT32_MAX && rb <= INT32_MAX, "moment block exceeds cuBLAS int32 sizes");
    const double alpha = 1.0;
    blas_check(cublasDgemm(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rb), int(ra), int(n), &alpha, b, int(n), a,
                           int(n), &beta, out, int(rb)),
               "cublasDgemm");
}


__device__ double block_sum(double v, double* shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const double out = shared[0];
    __syncthreads();
    return out;
}

// Tile-major layout: targets [t0, t0 + w) of tile t = gl / tile (w = tile, or fewer in the last tile); in TP the
// rows of a tile are shift-major ((a, target) -> a * w + target - t0) and the tile starts at t * tstride doubles
// (tstride = kv * tile * nc rounded up to 32 doubles = 256 bytes).
__host__ __device__ __forceinline__ int64_t tile_tp_row(int64_t a, int64_t gl, int64_t nb, int64_t tile) {
    const int64_t t0 = gl / tile * tile, w = (nb - t0 < tile) ? nb - t0 : tile;
    return a * w + (gl - t0);
}

// The centered covariance of source row i with target row a (0: future, 1 + j: own lag j) of target gl, from the
// summed raw moments of a block (G1 in the layout of G1Layout, the target and source sums), computed where the pair
// arithmetic uses it: no source x target buffer besides G1. The arithmetic is that of finalize_kernel (cen).
struct CrossView {
    const double* G1;
    G1Layout g1l;
    const double* tsum;
    const double* sstat;
    int64_t nvt, nvs, nb, tile;
    double N;
    __device__ __forceinline__ double cov(int64_t i, int a, int64_t gl) const {
        const double sab = G1[g1l.at(i, tile_tp_row(a, gl, nb, tile), gl / tile)];
        const double sa = sstat[i * nvs], sb = tsum[gl * nvt + a];
        return (sab - sa * (sb / N)) / N;
    }
};

// Store TE and optional partial correlation at their requested precision, rounding once.
// Optional p-values retain double precision.
struct PairOut {
    double* te;
    float* te32;
    double* pc;
    float* pc32;
    double* pv;
    // the residual share below which a pair of the float32 and float16 levels is marked (0: no pair is marked)
    double share;
    // the coupling share 1 - r^2 below which a pair of these levels is marked (0: no pair is marked)
    double coupling;
    __device__ __forceinline__ void put(int64_t at, const gaussian_te::PairValue& v) const {
        if (te32)
            te32[at] = __double2float_rn(v.te_bits);
        else
            te[at] = v.te_bits;
        if (pc32)
            pc32[at] = __double2float_rn(v.partial_correlation);
        else if (pc)
            pc[at] = v.partial_correlation;
        if (pv) pv[at] = v.p_value;
    }
    // A pair whose target future keeps less than share of its variance given the conditioning set, or given the
    // conditioning set and the source (target_residual (1 - r^2), r the partial correlation or R of the pair), or
    // whose source keeps less than share of its own given the conditioning set (with several lags: a lag given the
    // conditioning set and the lags before it, the pivot of the residual covariance of the lags): the products of
    // the float32 and float16 levels round each value against the largest of its row, which such a residual does
    // not resolve, so the TE of the pair is set to NaN, a mark that compute() reads (it then takes the float64
    // level). A pair whose 1 - r^2 lies below coupling is marked as well: its TE, -log2(1 - r^2) / 2, amplifies the
    // error of r by r / ((1 - r^2) ln 2). A target that the float64 moments find without variation, or without a
    // part outside the conditioning set, is not marked (its TE is 0 on every level). Called after put.
    __device__ __forceinline__ void mark(int64_t at, double target_residual, double target_variance,
                                         double source_residual, double source_variance, double correlation) const {
        if (share > 0.0 && target_residual > 0.0 &&
            (target_residual < share * target_variance || source_residual < share * source_variance ||
             target_residual * (1.0 - correlation * correlation) < share * target_variance ||
             1.0 - correlation * correlation < coupling)) {
            if (te32)
                te32[at] = __int_as_float(0x7fc00000);
            else
                te[at] = __longlong_as_double(0x7ff8000000000000LL);
        }
    }
};

// Condition values of one sample, from the conditions of the chunk (m rows of `cols` values, standardized by the
// caller): rows 0..m-1 at t + tau, rows m..2m-1 at t.
template <int MC>
__device__ __forceinline__ void cond_values(const double* c, int64_t cols, int64_t col, int64_t tau, double* cb) {
    constexpr int m = MC / 2;
#pragma unroll
    for (int b = 0; b < MC; ++b) cb[b] = c[int64_t(b < m ? b : b - m) * cols + col + (b < m ? tau : 0)];
}

// Conditions, fused path (MC > 0): partial sums of each condition value and of the products of the pairs a <= b.
template <int MC>
__global__ void condition_moments_kernel(const double* c, int64_t cols, const int32_t* ts_loc, int64_t nc, int64_t tau,
                                         double* partial) {
    constexpr int kNv = MC + MC * (MC + 1) / 2;
    __shared__ double shared[kThreads];
    const int64_t p = blockIdx.x, parts = gridDim.x;
    const int64_t s0 = p * nc / parts, s1 = (p + 1) * nc / parts;
    double acc[kNv];
#pragma unroll
    for (int a = 0; a < kNv; ++a) acc[a] = 0.0;
    for (int64_t s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
        double cb[MC];
        cond_values<MC>(c, cols, ts_loc[s], tau, cb);
        int q = MC;
#pragma unroll
        for (int a = 0; a < MC; ++a) {
            acc[a] += cb[a];
#pragma unroll
            for (int b = a; b < MC; ++b) acc[q++] += cb[a] * cb[b];
        }
    }
    double* out = partial + p * kNv;
#pragma unroll
    for (int a = 0; a < kNv; ++a) {
        const double t = block_sum(acc[a], shared);
        if (threadIdx.x == 0) out[a] = t;
    }
}

// Conditions, GEMM path (more than one condition): rows of Cb and their partial sums.
__global__ void gather_conditions_kernel(const double* c, int64_t cols, int64_t m, const int32_t* ts_loc, int64_t nc,
                                         int64_t tau, double* Cb, double* partial) {
    __shared__ double shared[kThreads];
    const int64_t row = blockIdx.y, p = blockIdx.x, parts = gridDim.x;
    const int64_t s0 = p * nc / parts, s1 = (p + 1) * nc / parts;
    const int64_t src_row = row < m ? row : row - m, shift = row < m ? tau : 0;
    double sum = 0.0;
    for (int64_t s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
        const double z = c[src_row * cols + ts_loc[s] + shift];
        Cb[row * nc + s] = z;
        sum += z;
    }
    sum = block_sum(sum, shared);
    if (threadIdx.x == 0) partial[row * parts + p] = sum;
}

// acc[r * nv + v] += sum over the parts of partial[(r * parts + p) * nv + v], in part order.
__global__ void reduce_partials_kernel(const double* partial, int64_t rows, int64_t parts, int64_t nv, double* acc) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= rows * nv) return;
    const int64_t r = id / nv, v = id % nv;
    double s = 0.0;
    for (int64_t p = 0; p < parts; ++p) s += partial[(r * parts + p) * nv + v];
    acc[id] += s;
}

// Centered moments / N from the raw sums. Every variance goes through gaussian_te::variance_or_zero with the mean
// square of its variable (its sum of squares / N), so a variable that is constant over the samples has variance 0.
// fused (conditions summed in the gather pass, mc of 0 or 2):
//   tsum [nb][(K+1) sums, (K+1)(K+2)/2 products of the pairs a <= b, (K+1) x mc products with the conditions];
//   sstat [ns][sum, sum of squares, mc products with the conditions]; csum [mc sums, mc(mc+1)/2 pair products].
// GEMM path (more conditions): no condition products in tsum and sstat; csum [mc sums]; G2 (ns + (K+1) nb) x mc
// and CCr mc x mc.
__global__ void finalize_kernel(int64_t ns, int64_t nb, int k, int64_t mc, bool fused, int64_t tile,
                                G1Layout g1l, double N, const double* tsum,
                                const double* sstat, const double* csum, const double* G1,
                                const double* G2, const double* CCr, double* vF, double* FP, double* PP, double* FC,
                                double* PC, double* CC, double* SC, double* vS) {
    const int kv = k + 1, kp = (k + 1) * (k + 2) / 2;
    const int64_t mcf = fused ? mc : 0;
    const int64_t nvt = kv + kp + kv * mcf, nvs = 2 + mcf;
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    auto cen = [N](double sab, double sa, double sb) { return (sab - sa * (sb / N)) / N; };
    // G2 (GEMM path): S rows, then the TP rows of each tile at ns + kv t0 + (a, target)
    auto g2row = [=](int64_t a, int64_t gl) { return ns + kv * (gl / tile * tile) + tile_tp_row(a, gl, nb, tile); };
    // index of the pair (a <= b) of n values in the order of the gather kernels
    auto pidx = [](int n, int a, int b) {
        int q = 0;
        for (int x = 0; x < a; ++x) q += n - x;
        return q + (b - a);
    };
    // target blocks: one thread per target
    if (id < nb) {
        const int64_t gl = id;
        const double* ts = tsum + gl * nvt;
        const double* tp = ts + kv;
        const double* tx = tp + kp;
        vF[gl] = gaussian_te::variance_or_zero(cen(tp[pidx(kv, 0, 0)], ts[0], ts[0]), tp[pidx(kv, 0, 0)] / N);
        for (int j = 0; j < k; ++j) FP[int64_t(j) * nb + gl] = cen(tp[pidx(kv, 0, 1 + j)], ts[0], ts[1 + j]);
        for (int i = 0; i < k; ++i)
            for (int j = i; j < k; ++j) {
                const double raw = tp[pidx(kv, 1 + i, 1 + j)];
                double v = cen(raw, ts[1 + i], ts[1 + j]);
                if (i == j) v = gaussian_te::variance_or_zero(v, raw / N);
                PP[(int64_t(i) * k + j) * nb + gl] = v;
                PP[(int64_t(j) * k + i) * nb + gl] = v;
            }
        for (int64_t a = 0; a < mc; ++a) {
            FC[gl * mc + a] = cen(fused ? tx[a] : G2[g2row(0, gl) * mc + a], ts[0], csum[a]);
            for (int j = 0; j < k; ++j)
                PC[(int64_t(j) * nb + gl) * mc + a] = cen(fused ? tx[(1 + j) * mc + a]
                                                                : G2[g2row(1 + j, gl) * mc + a],
                                                          ts[1 + j], csum[a]);
        }
    }
    // source x target covariances: computed where they are used (CrossView)
    if (id < ns) {
        const double* ss = sstat + id * nvs;
        vS[id] = gaussian_te::variance_or_zero(cen(ss[1], ss[0], ss[0]), ss[1] / N);
        for (int64_t a = 0; a < mc; ++a) SC[id * mc + a] = cen(fused ? ss[2 + a] : G2[id * mc + a], ss[0], csum[a]);
    }
    if (id < mc * mc) {
        const int a = int(id / mc), b = int(id % mc);
        const double raw = fused ? csum[mc + pidx(int(mc), a < b ? a : b, a < b ? b : a)] : CCr[id];
        const double v = cen(raw, csum[a], csum[b]);
        CC[id] = a == b ? gaussian_te::variance_or_zero(v, raw / N) : v;
    }
}

// One block per target of [g0, g0 + nb); the outputs are ns x nb (target gl in column gl). QM: the largest
// conditioning set the kernel holds (kMaxConditioningFast, or kMaxConditioning for larger sets; same arithmetic).
template <int QM>
__device__ __forceinline__ void pair_body(int64_t nb, int64_t g0, int64_t ns, int k, int mc, double n_samples,
                                          const double* vF, const double* FP, const double* PP, const double* FC,
                                          const double* PC, const double* CC, CrossView cv, const double* SC,
                                          const double* vS, const int64_t* src, PairOut po) {
    __shared__ double A[QM * QM];
    __shared__ double wF[QM];
    __shared__ int keep[QM];
    __shared__ double residual_target;
    const int64_t gl = blockIdx.x, g = g0 + gl;
    const int q = k + mc;
    if (threadIdx.x == 0) {
        double bF[QM];
        for (int i = 0; i < k; ++i) {
            bF[i] = FP[int64_t(i) * nb + gl];
            for (int j = 0; j < k; ++j) A[i * q + j] = PP[(int64_t(i) * k + j) * nb + gl];
            for (int c = 0; c < mc; ++c) A[i * q + k + c] = A[(k + c) * q + i] = PC[(int64_t(i) * nb + gl) * mc + c];
        }
        for (int a = 0; a < mc; ++a) {
            bF[k + a] = FC[gl * mc + a];
            for (int b = 0; b < mc; ++b) A[(k + a) * q + k + b] = CC[a * mc + b];
        }
        gaussian_te::cholesky_drop(A, q, keep);
        gaussian_te::forward_solve(A, keep, q, bF, wF);
        double r = vF[gl];
        for (int i = 0; i < q; ++i) r -= wF[i] * wF[i];
        residual_target = gaussian_te::residual_or_zero(r, vF[gl]);
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < ns; i += blockDim.x) {
        if (src[i] == g) continue;                                       // self-pairs are not computed
        double bS[QM], wS[QM];
        for (int j = 0; j < k; ++j) bS[j] = cv.cov(i, 1 + j, gl);
        for (int a = 0; a < mc; ++a) bS[k + a] = SC[i * mc + a];
        gaussian_te::forward_solve(A, keep, q, bS, wS);
        const double variance_source = vS[i];
        double rS = variance_source, cov = cv.cov(i, 0, gl);
        for (int j = 0; j < q; ++j) {
            rS -= wS[j] * wS[j];
            cov -= wF[j] * wS[j];
        }
        const gaussian_te::PairValue value = gaussian_te::pair_value(
            cov, residual_target, gaussian_te::residual_or_zero(rS, variance_source), n_samples);
        po.put(i * nb + gl, value);
        po.mark(i * nb + gl, residual_target, vF[gl], rS, variance_source, value.partial_correlation);
    }
}

// pair_body as a kernel: pair_kernel for conditioning sets of at most kMaxConditioningFast values (its frame takes at
// most 1,024 bytes, no stack group), wide_pair_kernel for the larger sets (stack group kGaussianWidePairs: its frame
// takes 1,152 to 1,728 bytes, counted only by the stages that launch it). Two kernel names, so that the group of a
// launch follows from the kernel it launches (tests/test_stack_stage_launch_notes.py); the same arithmetic.
template <int QM>
__global__ void pair_kernel(int64_t nb, int64_t g0, int64_t ns, int k, int mc, double n_samples, const double* vF,
                            const double* FP, const double* PP, const double* FC, const double* PC, const double* CC,
                            CrossView cv, const double* SC, const double* vS, const int64_t* src, PairOut po) {
    pair_body<QM>(nb, g0, ns, k, mc, n_samples, vF, FP, PP, FC, PC, CC, cv, SC, vS, src, po);
}

template <int QM>
__global__ void wide_pair_kernel(int64_t nb, int64_t g0, int64_t ns, int k, int mc, double n_samples,
                                 const double* vF, const double* FP, const double* PP, const double* FC,
                                 const double* PC, const double* CC, CrossView cv, const double* SC, const double* vS,
                                 const int64_t* src, PairOut po) {
    pair_body<QM>(nb, g0, ns, k, mc, n_samples, vF, FP, PP, FC, PC, CC, cv, SC, vS, src, po);
}

// Centered covariances of the l lags of each source block: SS[(i l + a) l + b] from the lag product sums (pairs
// a <= b in the order of source_lag_gram_kernel) and the row sums of the source statistics.
__global__ void lag_covariance_kernel(int64_t nr, int l, int64_t nvs, double N, const double* sstat,
                                      const double* gram, double* SS) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= nr * l * l) return;
    const int64_t i = id / (l * l);
    const int a = int(id % (l * l)) / l, b = int(id % l);
    const int lo = a < b ? a : b, hi = a < b ? b : a;
    int q = 0;
    for (int x = 0; x < lo; ++x) q += l - x;
    q += hi - lo;
    const double sa = sstat[(i * l + a) * nvs], sb = sstat[(i * l + b) * nvs];
    const double raw = gram[i * (l * (l + 1) / 2) + q];
    const double v = (raw - sa * (sb / N)) / N;
    SS[id] = a == b ? gaussian_te::variance_or_zero(v, raw / N) : v;
}

// pair_kernel for source blocks of l lags (source_lags): one block per target, one thread per source block. The
// target factor is that of pair_kernel; each lag row of the block gets its forward substitution, and the block
// value follows from the l x l residual covariance of the lags (gaussian_te::block_value). Outputs (ns / l) x nb.
template <int QM>
__device__ __forceinline__ void pair_block_body(int64_t nb, int64_t g0, int64_t ns, int l, int k, int mc,
                                                double n_samples, const double* vF, const double* FP, const double* PP,
                                                const double* FC, const double* PC, const double* CC, CrossView cv,
                                                const double* SC, const double* SS, const int64_t* src, PairOut po) {
    __shared__ double A[QM * QM];
    __shared__ double wF[QM];
    __shared__ int keep[QM];
    __shared__ double residual_target;
    const int64_t gl = blockIdx.x, g = g0 + gl;
    const int q = k + mc;
    if (threadIdx.x == 0) {
        double bF[QM];
        for (int i = 0; i < k; ++i) {
            bF[i] = FP[int64_t(i) * nb + gl];
            for (int j = 0; j < k; ++j) A[i * q + j] = PP[(int64_t(i) * k + j) * nb + gl];
            for (int c = 0; c < mc; ++c) A[i * q + k + c] = A[(k + c) * q + i] = PC[(int64_t(i) * nb + gl) * mc + c];
        }
        for (int a = 0; a < mc; ++a) {
            bF[k + a] = FC[gl * mc + a];
            for (int b = 0; b < mc; ++b) A[(k + a) * q + k + b] = CC[a * mc + b];
        }
        gaussian_te::cholesky_drop(A, q, keep);
        gaussian_te::forward_solve(A, keep, q, bF, wF);
        double r = vF[gl];
        for (int i = 0; i < q; ++i) r -= wF[i] * wF[i];
        residual_target = gaussian_te::residual_or_zero(r, vF[gl]);
    }
    __syncthreads();
    constexpr int LM = gaussian_te::kMaxSourceLags;
    const int64_t nr = ns / l;
    for (int64_t i = threadIdx.x; i < nr; i += blockDim.x) {
        if (src[i * l] == g) continue;                                   // self-pairs are not computed
        double W[LM][QM], M[LM * LM], v[LM], bS[QM], lag_variance[LM];
        for (int a = 0; a < l; ++a) {
            const int64_t row = i * l + a;
            lag_variance[a] = SS[(i * l + a) * l + a];
            for (int j = 0; j < k; ++j) bS[j] = cv.cov(row, 1 + j, gl);
            for (int c = 0; c < mc; ++c) bS[k + c] = SC[row * mc + c];
            gaussian_te::forward_solve(A, keep, q, bS, W[a]);
            double cov = cv.cov(row, 0, gl);
            for (int j = 0; j < q; ++j) cov -= wF[j] * W[a][j];
            v[a] = cov;
            for (int b = 0; b <= a; ++b) {
                double mv = SS[(i * l + a) * l + b];
                for (int j = 0; j < q; ++j) mv -= W[a][j] * W[b][j];
                M[a * l + b] = M[b * l + a] = mv;
            }
        }
        const gaussian_te::PairValue value = gaussian_te::block_value(M, v, l, residual_target, n_samples,
                                                                       lag_variance);
        po.put(i * nb + gl, value);
        // M holds the Cholesky factor of the residual covariance of the lags: its diagonal is the root of the pivot
        // of each lag (0 for a lag left out)
        for (int a = 0; a < l; ++a)
            po.mark(i * nb + gl, residual_target, vF[gl], M[a * l + a] * M[a * l + a], lag_variance[a],
                    value.partial_correlation);
    }
}

// pair_block_body as a kernel: pair_block_kernel for conditioning sets of at most kMaxConditioningFast values (stack
// group kGaussianLagPairs: 1,200 to 1,392 bytes), wide_pair_block_kernel for the larger sets (kGaussianWidePairs:
// 3,120 to 3,696 bytes); the same arithmetic.
template <int QM>
__global__ void pair_block_kernel(int64_t nb, int64_t g0, int64_t ns, int l, int k, int mc, double n_samples,
                                  const double* vF, const double* FP, const double* PP, const double* FC,
                                  const double* PC, const double* CC, CrossView cv, const double* SC,
                                  const double* SS, const int64_t* src, PairOut po) {
    pair_block_body<QM>(nb, g0, ns, l, k, mc, n_samples, vF, FP, PP, FC, PC, CC, cv, SC, SS, src, po);
}

template <int QM>
__global__ void wide_pair_block_kernel(int64_t nb, int64_t g0, int64_t ns, int l, int k, int mc, double n_samples,
                                       const double* vF, const double* FP, const double* PP, const double* FC,
                                       const double* PC, const double* CC, CrossView cv, const double* SC,
                                       const double* SS, const int64_t* src, PairOut po) {
    pair_block_body<QM>(nb, g0, ns, l, k, mc, n_samples, vF, FP, PP, FC, PC, CC, cv, SC, SS, src, po);
}

// pair_kernel for many sources: block (32, 8) holds 32 consecutive targets and a range of sources. Threads with
// threadIdx.y == 0 factor the conditioning block of their target as pair_kernel does (same cholesky_drop and
// forward_solve on the same values); the factors live in shared memory with the target as the fast index, and every
// (source, target) pair runs the arithmetic of pair_kernel in the same order with the target on threadIdx.x, so the
// G1 reads and the output writes are coalesced. Bit-identical to pair_kernel.
constexpr int kPairTile = 32;
constexpr int kPairRows = 8;
constexpr int kPairQ = 8;          // conditioning sets up to 8 (history + 2 conditions); larger sets use pair_kernel

__global__ void pair_tiled_kernel(int64_t nb, int64_t g0, int64_t ns, int k, int mc, double n_samples,
                                  int64_t sources_per_block, const double* vF, const double* FP, const double* PP,
                                  const double* FC, const double* PC, const double* CC, CrossView cv,
                                  const double* SC, const double* vS, const int64_t* src, PairOut po,
                                  int64_t first_block) {
    __shared__ double sL[kPairQ * kPairQ * kPairTile];
    __shared__ double swF[kPairQ * kPairTile];
    __shared__ int skeep[kPairQ * kPairTile];
    __shared__ double sres[kPairTile];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t gl = int64_t(blockIdx.x) * kPairTile + tx;
    const bool live = gl < nb;
    const int q = k + mc;
    if (ty == 0 && live) {
        double A[kPairQ * kPairQ], bF[kPairQ], wF[kPairQ];
        int keep[kPairQ];
        for (int i = 0; i < k; ++i) {
            bF[i] = FP[int64_t(i) * nb + gl];
            for (int j = 0; j < k; ++j) A[i * q + j] = PP[(int64_t(i) * k + j) * nb + gl];
            for (int c = 0; c < mc; ++c) A[i * q + k + c] = A[(k + c) * q + i] = PC[(int64_t(i) * nb + gl) * mc + c];
        }
        for (int a = 0; a < mc; ++a) {
            bF[k + a] = FC[gl * mc + a];
            for (int b = 0; b < mc; ++b) A[(k + a) * q + k + b] = CC[a * mc + b];
        }
        gaussian_te::cholesky_drop(A, q, keep);
        gaussian_te::forward_solve(A, keep, q, bF, wF);
        double r = vF[gl];
        for (int i = 0; i < q; ++i) r -= wF[i] * wF[i];
        for (int i = 0; i < q * q; ++i) sL[i * kPairTile + tx] = A[i];
        for (int i = 0; i < q; ++i) {
            swF[i * kPairTile + tx] = wF[i];
            skeep[i * kPairTile + tx] = keep[i];
        }
        sres[tx] = gaussian_te::residual_or_zero(r, vF[gl]);
    }
    __syncthreads();
    if (!live) return;
    const int64_t g = g0 + gl;
    const int64_t i0 = (first_block + blockIdx.y) * sources_per_block;
    const int64_t i1 = (i0 + sources_per_block < ns) ? i0 + sources_per_block : ns;
    const double residual_target = sres[tx];
    for (int64_t i = i0 + ty; i < i1; i += kPairRows) {
        if (src[i] == g) continue;                                       // self-pairs are not computed
        double bS[kPairQ], wS[kPairQ];
        for (int j = 0; j < k; ++j) bS[j] = cv.cov(i, 1 + j, gl);
        for (int a = 0; a < mc; ++a) bS[k + a] = SC[i * mc + a];
        // forward_solve of gaussian_te_common.h on the shared factor (same operations in the same order)
        for (int r = 0; r < q; ++r) {
            if (!skeep[r * kPairTile + tx]) {
                wS[r] = 0.0;
                continue;
            }
            double v = bS[r];
            for (int p = 0; p < r; ++p) v -= sL[(r * q + p) * kPairTile + tx] * wS[p];
            wS[r] = v / sL[(r * q + r) * kPairTile + tx];
        }
        const double variance_source = vS[i];
        double rS = variance_source, cov = cv.cov(i, 0, gl);
        for (int j = 0; j < q; ++j) {
            rS -= wS[j] * wS[j];
            cov -= swF[j * kPairTile + tx] * wS[j];
        }
        const gaussian_te::PairValue value = gaussian_te::pair_value(
            cov, residual_target, gaussian_te::residual_or_zero(rS, variance_source), n_samples);
        po.put(i * nb + gl, value);
        po.mark(i * nb + gl, residual_target, vF[gl], rS, variance_source, value.partial_correlation);
    }
}

// ---------------------------------------------------------------- fused passes
constexpr int kWarps = kThreads / 32;

// Sums over the block of kNv values held by every thread, in a fixed order: a shuffle tree inside each warp, then
// the warps in order (one shared-memory step); thread a < kNv writes sum a to out[a].
template <int kNv>
__device__ __forceinline__ void block_sums(const double (&acc)[kNv], double* shared, double* out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int a = 0; a < kNv; ++a) {
        double v = acc[a];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) shared[warp * kNv + a] = v;
    }
    __syncthreads();
    for (int a = threadIdx.x; a < kNv; a += blockDim.x) {
        double t = 0.0;
        for (int w = 0; w < kWarps; ++w) t += shared[w * kNv + a];
        out[a] = t;
    }
}

// x / d with the divisor part hoisted. The float64 division of the compiler (x / d, sm_75 to sm_120) is a seed y0
// (high word: the reciprocal approximation of the high word of d, low word 1), two Newton steps y2 that depend on d
// only, then q0 = x y2, r = fma(-d, q0, x), q1 = fma(y2, r, q0), accepted when the high words of x and q1 pass a
// range test, else a slow path. div_reciprocal gives y2 once for a divisor; div_by runs the per-value part with the
// same instructions in the same order and the same test and calls x / d where the test fails, so the quotient is
// x / d bit for bit (no mismatch on 4e9 random pairs on sm_75 and sm_120, every exponent range, subnormals).
__device__ __forceinline__ double div_reciprocal(double d) {
    double seed;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(seed) : "d"(d));
    const double y0 = __hiloint2double(__double2hiint(seed), 1);
    double e = __fma_rn(-d, y0, 1.0);
    e = __fma_rn(e, e, e);
    const double y1 = __fma_rn(y0, e, y0);
    const double e2 = __fma_rn(-d, y1, 1.0);
    return __fma_rn(y1, e2, y1);
}

// A separate function: inlined, the sm_120 compiler runs the fast path of x / d speculatively for every value.
__device__ __noinline__ double div_slow(double x, double d) { return x / d; }

__device__ __forceinline__ double div_by(double x, double d, double y) {
    const double q0 = __dmul_rn(x, y);
    const double r = __fma_rn(-d, q0, x);
    const double q1 = __fma_rn(y, r, q0);
    const float xh = __int_as_float(__double2hiint(x));
    const float qh = __fmaf_rn(0.0f, __int_as_float(__double2hiint(d)), __int_as_float(__double2hiint(q1)));
    const bool p5 = !(fabsf(xh) < 6.5827683646048100446e-37f);      // greater or equal, true when unordered
    const bool p6 = fabsf(qh) > 1.469367938527859385e-39f;
    return (p5 && p6) ? q1 : div_slow(x, d);
}

// Test entry: mismatches of div_by against x / d on n pseudo-random pairs (bit patterns from a hash of the index:
// the exponents of x and d drawn in [lo, hi] around 1023, random signs and significands).
__global__ void division_check_kernel(int64_t n, uint64_t seed, int lo, int hi, unsigned long long* bad,
                                      double* example) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        auto mix = [](uint64_t z) {
            z += 0x9e3779b97f4a7c15ull;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            return z ^ (z >> 31);
        };
        const uint64_t a = mix(seed ^ (2 * uint64_t(i))), b = mix(seed ^ (2 * uint64_t(i) + 1));
        const int span = hi - lo + 1;
        const uint64_t ex = uint64_t(lo + int((a >> 52) % uint64_t(span))), ed = uint64_t(lo + int((b >> 52) % uint64_t(span)));
        const double x = __longlong_as_double(static_cast<long long>((a & 0x8000000000000000ull) | (ex << 52) | (a & 0xfffffffffffffull)));
        const double d = __longlong_as_double(static_cast<long long>((b & 0x7fffffffffffffffull & ~(0x7ffull << 52)) | (ed << 52)));
        const double y = div_reciprocal(d);
        const double q = div_by(x, d, y), ref = x / d;
        if (__double_as_longlong(q) != __double_as_longlong(ref)) {
            if (atomicAdd(bad, 1ull) == 0ull) {
                example[0] = x;
                example[1] = d;
                example[2] = q;
                example[3] = ref;
            }
        }
    }
}


// trunc(v 2^shift) as an int64 from the IEEE fields of v, equal to static_cast<long long>(ldexp(v, shift)) whenever
// |v 2^shift| < 2^63 (here |v| < 2^e and shift = 7 slices - e): both are the significand times 2^(exponent + shift)
// truncated toward zero, and a value below 1 in magnitude gives 0 in both.
__device__ __forceinline__ long long scaled_trunc(double v, int shift) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));
    const int ex = int((bits >> 52) & 0x7ffull);
    const unsigned long long frac = bits & 0xfffffffffffffull;
    const unsigned long long sig = ex ? (frac | (1ull << 52)) : frac;
    const int sh = (ex ? ex : 1) - 1075 + shift;
    const unsigned long long mag = sh >= 0 ? (sig << sh) : (sh <= -64 ? 0ull : (sig >> -sh));
    return (bits >> 63) ? -static_cast<long long>(mag) : static_cast<long long>(mag);
}

// z-scores of a chunk: one warp for each (uploaded row, segment of the chunk); Z (rows x cols) = (x - mean) / sd
// (two passes over the segment; 0 for a constant segment, whose values are all equal: gaussian_te::segment_sd from
// the smallest and the largest value of the first pass), the mean and sd of a split segment (seg_stat >= 0) from
// smean / ssd (rows x n_split), or the raw value without standardization; rowmax[r] = largest |z| of the row in the
// chunk (bit pattern of a non-negative double, so atomicMax orders it as the value). R > 0: the values of a segment
// of at most 32 R values stay in registers (one read of the raw row); R = 0: any length, streamed. The quotient
// (x - m) / d uses the hoisted divisor (div_by, equal to x / d) and the largest |z| is the integer max of the bit
// patterns with the sign cleared (the numeric max of non-negative doubles).
template <typename T, int R>
__global__ void stats_z_kernel(const T* raw, int64_t cols, const int64_t* seg_off, const int32_t* seg_stat, int64_t nseg,
                               int64_t rows, bool standardize, const double* smean, const double* ssd, int64_t n_split,
                               double* Z, unsigned long long* rowmax) {
    const int lane = threadIdx.x & 31;
    const int64_t id = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (id >= rows * nseg) return;                       // whole warps leave together
    const int64_t r = id / nseg, sg = id % nseg;
    const int64_t a = seg_off[sg], b = seg_off[sg + 1];
    const T* x = raw + r * cols;
    double* z = Z + r * cols;
    constexpr int RC = R > 0 ? R : 1;
    double xv[RC];
    if (R > 0) {
#pragma unroll
        for (int i = 0; i < RC; ++i) {
            const int64_t t = a + lane + 32 * i;
            xv[i] = t < b ? double(x[t]) : 0.0;
        }
    }
    double m = 0.0, d = 1.0;
    if (standardize) {
        const int st = seg_stat[sg];
        if (st >= 0) {
            m = smean[r * n_split + st];
            d = ssd[r * n_split + st];
        } else {
            double s = 0.0, lo = double(x[a]), hi = lo;
            if (R > 0) {
#pragma unroll
                for (int i = 0; i < RC; ++i)
                    if (a + lane + 32 * i < b) {
                        s += xv[i];
                        lo = fmin(lo, xv[i]);
                        hi = fmax(hi, xv[i]);
                    }
            } else {
                for (int64_t t = a + lane; t < b; t += 32) {
                    const double xt = double(x[t]);
                    s += xt;
                    lo = fmin(lo, xt);
                    hi = fmax(hi, xt);
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, o);
                lo = fmin(lo, __shfl_xor_sync(0xffffffffu, lo, o));
                hi = fmax(hi, __shfl_xor_sync(0xffffffffu, hi, o));
            }
            m = __shfl_sync(0xffffffffu, s, 0) / double(b - a);
            double v = 0.0;
            if (R > 0) {
#pragma unroll
                for (int i = 0; i < RC; ++i)
                    if (a + lane + 32 * i < b) v += (xv[i] - m) * (xv[i] - m);
            } else {
                for (int64_t t = a + lane; t < b; t += 32) v += (double(x[t]) - m) * (double(x[t]) - m);
            }
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            const double var = __shfl_sync(0xffffffffu, v, 0) / double(b - a);
            d = gaussian_te::segment_sd(var, lo, hi);
        }
    }
    const double y = div_reciprocal(d);
    unsigned long long mx = 0ull;
    auto one = [&](int64_t t, double xt) {
        const double zt = standardize ? (d > 0.0 ? div_by(xt - m, d, y) : 0.0) : xt;
        z[t] = zt;
        const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(zt)) & 0x7fffffffffffffffull;
        mx = bits > mx ? bits : mx;
    };
    if (R > 0) {
#pragma unroll
        for (int i = 0; i < RC; ++i) {
            const int64_t t = a + lane + 32 * i;
            if (t < b) one(t, xv[i]);
        }
    } else {
        for (int64_t t = a + lane; t < b; t += 32) one(t, double(x[t]));
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, mx, o);
        mx = other > mx ? other : mx;
    }
    if (lane == 0 && mx > 0ull) atomicMax(rowmax + r, mx);
}

// The statistics of a chunk whose longest segment has max_len columns: registers up to 512 values, else streamed.
template <typename T>
void launch_stats_z(int64_t max_len, unsigned grid, cudaStream_t st, const T* raw, int64_t cols, const int64_t* seg_off,
                    const int32_t* seg_stat, int64_t nseg, int64_t rows, bool standardize, const double* smean,
                    const double* ssd, int64_t n_split, double* Z, unsigned long long* rowmax) {
#define GTE_STATS(RR) stats_z_kernel<T, RR><<<grid, kThreads, 0, st>>>(raw, cols, seg_off, seg_stat, nseg, rows,     \
                                                                       standardize, smean, ssd, n_split, Z, rowmax)
    if (max_len <= 32) GTE_STATS(1);
    else if (max_len <= 64) GTE_STATS(2);
    else if (max_len <= 128) GTE_STATS(4);
    else if (max_len <= 256) GTE_STATS(8);
    else if (max_len <= 512) GTE_STATS(16);
    else GTE_STATS(0);
#undef GTE_STATS
}

// e of each row: 2^e > max |z| (frexp), 0 for a row of zeros
__global__ void row_expo_kernel(const unsigned long long* rowmax, int64_t rows, int* expo) {
    const int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int e = 0;
    const double m = __longlong_as_double(static_cast<long long>(rowmax[r]));
    if (m > 0.0) frexp(m, &e);
    expo[r] = e;
}

// Exponents in the order of the Ozaki rows: sources, then the TP rows in tile order (row rr of tile t: lag
// a = (rr % (kv tile)) / w, target t tile + (rr % (kv tile)) % w, w the width of the tile).
__global__ void map_expo_kernel(const int* expo_up, const int64_t* src_up, int64_t ns, const int64_t* tgt_up,
                                int64_t nb, int kv, int64_t tile, int* expo, int64_t id0 = 0) {
    const int64_t id = id0 + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < ns) {
        expo[id] = expo_up[src_up[id]];
        return;
    }
    const int64_t rr = id - ns;
    if (rr >= int64_t(kv) * nb) return;
    const int64_t kvt = int64_t(kv) * tile, t = rr / kvt, in = rr - t * kvt;
    const int64_t w = (nb - t * tile < tile) ? nb - t * tile : tile;
    expo[id] = expo_up[tgt_up[t * tile + in % w]];
}



// The `slices` base-128 digits of v 2^-e (as slice_digits_kernel), slice u at out[u * slice_stride].
__device__ __forceinline__ void write_digits(double v, int e, int slices, int8_t* out, int64_t slice_stride) {
    const long long m = scaled_trunc(v, 7 * slices - e);
    const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m) : static_cast<unsigned long long>(m);
    for (int u = 0; u < slices; ++u) {
        const int digit = int((a >> (7 * (slices - 1 - u))) & 127ull);
        out[int64_t(u) * slice_stride] = static_cast<int8_t>(m < 0 ? -digit : digit);
    }
}

// Sources from the z-scores: S rows (float64, source tile a = i / s_tile at S + a s_stride, row i % s_tile of the
// tile) or their digits (DIGITS; their CRT residues when crt_bits > 0, `slices` moduli), sums of z, z^2 and z times
// each condition value.
template <int MC, bool DIGITS>
__global__ void gather_sources_z_kernel(const double* Z, int64_t cols, const int64_t* src_up, const int32_t* lag_v,
                                        const int32_t* ts_loc, int64_t nc, const double* c, int64_t tau, double* S,
                                        int64_t s_tile,
                                        int64_t s_stride, const int* expo_up, int slices, int crt_bits, int8_t* ssl,
                                        int64_t nsp, int64_t ncp, double* partial, int64_t first_row) {
    constexpr int kNv = 2 + MC;
    __shared__ double shared[kWarps * kNv];
    const int64_t i = first_row + blockIdx.y, p = blockIdx.x, parts = gridDim.x;
    const int64_t s0 = p * nc / parts, s1 = (p + 1) * nc / parts;
    const int64_t r = src_up[i], lag = lag_v[i];          // source row i: variable r at t - lag
    const double* z = Z + r * cols;
    const int e = DIGITS ? expo_up[r] : 0;
    double* srow = DIGITS ? nullptr : S + (i / s_tile) * s_stride + (i % s_tile) * nc;
    double acc[kNv];
#pragma unroll
    for (int a = 0; a < kNv; ++a) acc[a] = 0.0;
    for (int64_t s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
        const int64_t col = ts_loc[s];
        const double v = z[col - lag];
        if (DIGITS) {
            if (crt_bits)
                write_residues(v, crt_bits - e, slices, ssl + i * ncp + s, nsp * ncp);
            else
                write_digits(v, e, slices, ssl + i * ncp + s, nsp * ncp);
        } else {
            srow[s] = v;
        }
        acc[0] += v;
        acc[1] += v * v;
        if (MC > 0) {
            double cb[MC > 0 ? MC : 1];
            cond_values<MC>(c, cols, col, tau, cb);
#pragma unroll
            for (int b = 0; b < MC; ++b) acc[2 + b] += v * cb[b];
        }
    }
    block_sums<kNv>(acc, shared, partial + (i * parts + p) * kNv);
}

// Targets from the z-scores: F = z(t + tau) and P_j = z(t - j) as TP rows (float64, tile layout) or their digits
// (DIGITS, Ozaki row order: tile t rows at t kv tile + tile_tp_row; CRT residues when crt_bits > 0); partial sums
// of the K + 1 values, of their
// products (pairs a <= b) and (MC > 0) of their products with each condition value, all from registers.
template <int K, int MC, bool DIGITS>
__global__ void gather_targets_z_kernel(const double* Z, int64_t cols, const int64_t* tgt_up, int64_t nb,
                                        const int32_t* ts_loc, int64_t nc, int64_t tau, int64_t step, const double* c,
                                        int64_t tile, int64_t tstride, double* TP, const int* expo_up, int slices,
                                        int crt_bits, int8_t* tsl, int64_t rows_pad, int64_t ncp, double* partial,
                                        int64_t first_row) {
    constexpr int kV = K + 1, kP = (K + 1) * (K + 2) / 2, kX = (K + 1) * MC, kNv = kV + kP + kX;
    __shared__ double shared[kWarps * kNv];
    const int64_t gl = first_row + blockIdx.y, p = blockIdx.x, parts = gridDim.x;
    const int64_t s0 = p * nc / parts, s1 = (p + 1) * nc / parts;
    const int64_t r = tgt_up[gl];
    const double* z = Z + r * cols;
    const int e = DIGITS ? expo_up[r] : 0;
    double* tp_tile = DIGITS ? nullptr : TP + (gl / tile) * tstride;
    const int64_t tile_base = (gl / tile) * int64_t(kV) * tile;
    double acc[kNv];
#pragma unroll
    for (int a = 0; a < kNv; ++a) acc[a] = 0.0;
    for (int64_t s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
        const int64_t col = ts_loc[s];
        double v[kV];
        v[0] = z[col + tau];
#pragma unroll
        for (int j = 0; j < K; ++j) v[1 + j] = z[col - j * step];
#pragma unroll
        for (int a = 0; a < kV; ++a) {
            if (DIGITS && crt_bits)
                write_residues(v[a], crt_bits - e, slices, tsl + (tile_base + tile_tp_row(a, gl, nb, tile)) * ncp + s,
                               rows_pad * ncp);
            else if (DIGITS)
                write_digits(v[a], e, slices, tsl + (tile_base + tile_tp_row(a, gl, nb, tile)) * ncp + s, rows_pad * ncp);
            else
                tp_tile[tile_tp_row(a, gl, nb, tile) * nc + s] = v[a];
            acc[a] += v[a];
        }
        int q = kV;
#pragma unroll
        for (int a = 0; a < kV; ++a)
#pragma unroll
            for (int b = a; b < kV; ++b) acc[q++] += v[a] * v[b];
        if (MC > 0) {
            double cb[MC > 0 ? MC : 1];
            cond_values<MC>(c, cols, col, tau, cb);
#pragma unroll
            for (int a = 0; a < kV; ++a)
#pragma unroll
                for (int b = 0; b < MC; ++b) acc[kV + kP + a * MC + b] += v[a] * cb[b];
        }
    }
    block_sums<kNv>(acc, shared, partial + (gl * parts + p) * kNv);
}

// Targets with more own lags than the register kernel holds (history above kRegisterHistory): the K + 1 values of a
// tile of samples go to shared memory once (written as TP rows, digits or residues as in gather_targets_z_kernel),
// then each thread sums the moments it owns (the values, the products of pairs a <= b, the products with each
// condition value; the layout of gather_targets_z_kernel) over the tile. Every moment has one owner and a fixed
// order of samples, so the sums depend only on the chunk.
constexpr int kRegisterHistory = 8;
constexpr int kTileSamples = 64;
constexpr int kOwnedMax = 4;               // moments of one thread: kOwnedMax kThreads >= the moments of history 32
template <int MC, bool DIGITS>
__global__ void gather_targets_tiled_kernel(const double* Z, int64_t cols, const int64_t* tgt_up, int64_t nb,
                                            const int32_t* ts_loc, int64_t nc, int64_t tau, int64_t step,
                                            const double* c, int64_t tile, int64_t tstride, double* TP,
                                            const int* expo_up, int slices, int crt_bits, int8_t* tsl, int64_t rows_pad,
                                            int64_t ncp, int K, double* partial, int64_t first_row) {
    extern __shared__ double tiled_sm[];
    const int kV = K + 1, kP = kV * (kV + 1) / 2, kNv = kV + kP + kV * MC;
    double* vals = tiled_sm;                               // [kV][kTileSamples]
    double* cvals = tiled_sm + kV * kTileSamples;          // [MC][kTileSamples]
    const int64_t gl = first_row + blockIdx.y, p = blockIdx.x, parts = gridDim.x;
    const int64_t s0 = p * nc / parts, s1 = (p + 1) * nc / parts;
    const int64_t r = tgt_up[gl];
    const double* z = Z + r * cols;
    const int e = DIGITS ? expo_up[r] : 0;
    double* tp_tile = DIGITS ? nullptr : TP + (gl / tile) * tstride;
    const int64_t tile_base = (gl / tile) * int64_t(kV) * tile;
    // the moments this thread owns: (kind, a, b) of moment q = threadIdx.x + i blockDim.x
    int qa[kOwnedMax], qb[kOwnedMax];
    double acc[kOwnedMax];
#pragma unroll
    for (int i = 0; i < kOwnedMax; ++i) {
        const int q = int(threadIdx.x) + i * int(blockDim.x);
        acc[i] = 0.0;
        qa[i] = -1;
        qb[i] = -1;
        if (q < kV) {
            qa[i] = q;
        } else if (q < kV + kP) {
            int rest = q - kV, a = 0;
            while (rest >= kV - a) {
                rest -= kV - a;
                ++a;
            }
            qa[i] = a;
            qb[i] = a + rest;
        } else if (q < kNv) {
            const int x = q - kV - kP;
            qa[i] = x / (MC > 0 ? MC : 1);
            qb[i] = kV + x % (MC > 0 ? MC : 1);               // >= kV: a condition value
        }
    }
    for (int64_t base = s0; base < s1; base += kTileSamples) {
        const int n_here = int(s1 - base < kTileSamples ? s1 - base : kTileSamples);
        for (int idx = threadIdx.x; idx < kV * n_here; idx += blockDim.x) {
            const int a = idx / n_here, j = idx - a * n_here;
            const int64_t s = base + j, col = ts_loc[s];
            const double v = a == 0 ? z[col + tau] : z[col - int64_t(a - 1) * step];
            vals[a * kTileSamples + j] = v;
            const int64_t row = tile_tp_row(a, gl, nb, tile);
            if (DIGITS && crt_bits)
                write_residues(v, crt_bits - e, slices, tsl + (tile_base + row) * ncp + s, rows_pad * ncp);
            else if (DIGITS)
                write_digits(v, e, slices, tsl + (tile_base + row) * ncp + s, rows_pad * ncp);
            else
                tp_tile[row * nc + s] = v;
        }
        if (MC > 0) {
            for (int j = threadIdx.x; j < n_here; j += blockDim.x) {
                double cb[MC > 0 ? MC : 1];
                cond_values<MC>(c, cols, ts_loc[base + j], tau, cb);
#pragma unroll
                for (int b = 0; b < MC; ++b) cvals[b * kTileSamples + j] = cb[b];
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kOwnedMax; ++i) {
            if (qa[i] < 0) continue;
            const double* va = vals + qa[i] * kTileSamples;
            double t = 0.0;
            if (qb[i] < 0) {
                for (int j = 0; j < n_here; ++j) t += va[j];
            } else {
                const double* vb = qb[i] < kV ? vals + qb[i] * kTileSamples : cvals + (qb[i] - kV) * kTileSamples;
                for (int j = 0; j < n_here; ++j) t += va[j] * vb[j];
            }
            acc[i] += t;
        }
        __syncthreads();
    }
    double* out = partial + (gl * parts + p) * kNv;
#pragma unroll
    for (int i = 0; i < kOwnedMax; ++i)
        if (qa[i] >= 0) out[threadIdx.x + i * blockDim.x] = acc[i];
}

// Sums of the products (pairs a <= b) of the LL lags of each source block (source_lags): block i holds the rows
// i LL .. i LL + LL - 1 of one variable at t - lag_v[row].
template <int LL>
__global__ void source_lag_gram_kernel(const double* Z, int64_t cols, const int64_t* src_up, const int32_t* lag_v,
                                       const int32_t* ts_loc, int64_t nc, double* partial, int64_t first_row) {
    constexpr int kNv = LL * (LL + 1) / 2;
    __shared__ double shared[kWarps * kNv];
    const int64_t i = first_row + blockIdx.y, p = blockIdx.x, parts = gridDim.x;
    const int64_t s0 = p * nc / parts, s1 = (p + 1) * nc / parts;
    const double* z = Z + src_up[i * LL] * cols;
    int64_t lag[LL];
#pragma unroll
    for (int a = 0; a < LL; ++a) lag[a] = lag_v[i * LL + a];
    double acc[kNv];
#pragma unroll
    for (int a = 0; a < kNv; ++a) acc[a] = 0.0;
    for (int64_t s = s0 + threadIdx.x; s < s1; s += blockDim.x) {
        const int64_t col = ts_loc[s];
        double v[LL];
#pragma unroll
        for (int a = 0; a < LL; ++a) v[a] = z[col - lag[a]];
        int q = 0;
#pragma unroll
        for (int a = 0; a < LL; ++a)
#pragma unroll
            for (int b = a; b < LL; ++b) acc[q++] += v[a] * v[b];
    }
    block_sums<kNv>(acc, shared, partial + (i * parts + p) * kNv);
}

// The grid: parts x the nr source blocks, in pieces of rows.
void launch_source_lag_gram(int l, int64_t parts, int64_t nr, cudaStream_t st, const double* Z, int64_t cols,
                            const int64_t* src_up, const int32_t* lag_v, const int32_t* ts, int64_t nc,
                            double* partial) {
    TORCH_CHECK(l >= 2 && l <= 4, "source_lags must hold 1 to ", gaussian_te::kMaxSourceLags, " lags");
    row_pieces(nr, [&](int64_t first, unsigned rows) {
        const dim3 grid(static_cast<unsigned>(parts), rows);
        switch (l) {
            case 2:
                source_lag_gram_kernel<2><<<grid, kThreads, 0, st>>>(Z, cols, src_up, lag_v, ts, nc, partial, first);
                break;
            case 3:
                source_lag_gram_kernel<3><<<grid, kThreads, 0, st>>>(Z, cols, src_up, lag_v, ts, nc, partial, first);
                break;
            default:
                source_lag_gram_kernel<4><<<grid, kThreads, 0, st>>>(Z, cols, src_up, lag_v, ts, nc, partial, first);
        }
    });
}

// The grid: parts x the nb targets, in pieces of rows.
template <bool DIGITS>
void launch_targets_z(int k, int mcf, int64_t parts, cudaStream_t st, const double* Z, int64_t cols,
                      const int64_t* tgt_up, int64_t nb, const int32_t* ts, int64_t nc, int64_t tau, int64_t step,
                      const double* c, int64_t tile, int64_t tstride, double* TP, const int* expo_up, int slices,
                      int crt_bits, int8_t* tsl, int64_t rows_pad, int64_t ncp, double* partial) {
    TORCH_CHECK(mcf == 0 || mcf == 2, "fused conditions support one condition");
    if (k > kRegisterHistory) {
        const int kv = k + 1;
        TORCH_CHECK(kv + kv * (kv + 1) / 2 + kv * mcf <= kOwnedMax * kThreads, "history too large for the tiled gather");
        const size_t smem = size_t(kv + mcf) * kTileSamples * sizeof(double);
        row_pieces(nb, [&](int64_t first, unsigned rows) {
            const dim3 grid(static_cast<unsigned>(parts), rows);
            if (mcf == 2)
                gather_targets_tiled_kernel<2, DIGITS><<<grid, kThreads, smem, st>>>(
                    Z, cols, tgt_up, nb, ts, nc, tau, step, c, tile, tstride, TP, expo_up, slices, crt_bits, tsl,
                    rows_pad, ncp, k, partial, first);
            else
                gather_targets_tiled_kernel<0, DIGITS><<<grid, kThreads, smem, st>>>(
                    Z, cols, tgt_up, nb, ts, nc, tau, step, c, tile, tstride, TP, expo_up, slices, crt_bits, tsl,
                    rows_pad, ncp, k, partial, first);
        });
        return;
    }
    row_pieces(nb, [&](int64_t first, unsigned rows) {
        const dim3 grid(static_cast<unsigned>(parts), rows);
        switch (k * 10 + mcf) {
#define GTE_KZ(KK, MM)                                                                                              \
    case KK * 10 + MM:                                                                                              \
        gather_targets_z_kernel<KK, MM, DIGITS><<<grid, kThreads, 0, st>>>(Z, cols, tgt_up, nb, ts, nc, tau, step, c,\
                                                                          tile, tstride, TP, expo_up, slices,       \
                                                                          crt_bits, tsl, rows_pad, ncp, partial,    \
                                                                          first);                                   \
        break;
            GTE_KZ(1, 0) GTE_KZ(2, 0) GTE_KZ(3, 0) GTE_KZ(4, 0) GTE_KZ(5, 0) GTE_KZ(6, 0) GTE_KZ(7, 0) GTE_KZ(8, 0)
            GTE_KZ(1, 2) GTE_KZ(2, 2) GTE_KZ(3, 2) GTE_KZ(4, 2) GTE_KZ(5, 2) GTE_KZ(6, 2) GTE_KZ(7, 2) GTE_KZ(8, 2)
#undef GTE_KZ
            default: TORCH_CHECK(false, "history must be in [1, ", gaussian_te::kMaxHistory, "]");
        }
    });
}

// Zero the padding of a digit buffer of `slices` blocks of rows_pad x ncp bytes whose first `rows` rows and first nc
// columns are written by a gather: the columns [nc, ncp) of those rows and the rows [rows, rows_pad) (the GEMMs read
// the whole padded block), 16-byte stores for the row pad.
__global__ void zero_pads_kernel(int8_t* buf, int slices, int64_t rows, int64_t rows_pad, int64_t nc, int64_t ncp) {
    const int64_t cpad = ncp - nc;
    const int64_t per_c = rows * cpad, per_r = (rows_pad - rows) * ncp / 16, per = per_c + per_r;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < int64_t(slices) * per;
         id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t u = id / per, w = id - u * per;
        int8_t* blk = buf + u * rows_pad * ncp;
        if (w < per_c) {
            const int64_t r = w / cpad;
            blk[r * ncp + nc + (w - r * cpad)] = 0;
        } else {
            reinterpret_cast<int4*>(blk + rows * ncp)[w - per_c] = make_int4(0, 0, 0, 0);
        }
    }
}

void zero_pads(cudaStream_t st, int8_t* buf, int slices, int64_t rows, int64_t rows_pad, int64_t nc, int64_t ncp) {
    const int64_t total = int64_t(slices) * (rows * (ncp - nc) + (rows_pad - rows) * ncp / 16);
    if (total <= 0) return;
    zero_pads_kernel<<<unsigned(std::min<int64_t>((total + 255) / 256, 8192)), 256, 0, st>>>(buf, slices, rows, rows_pad,
                                                                                          nc, ncp);
}

// C (column-major, ldc rows_pad) = A B^T + beta C, int32 beta 0 or 1 (exact integer sums; the caller bounds them).
void int8_gemm_acc(cublasHandle_t handle, const int8_t* a, int64_t rows_pad, const int8_t* b, int64_t nsp, int64_t ncp,
                   int32_t* c, bool accumulate) {
    TORCH_CHECK(rows_pad <= INT32_MAX && nsp <= INT32_MAX && ncp <= INT32_MAX, "int8 GEMM exceeds int32 sizes");
    const int32_t alpha = 1, beta = accumulate ? 1 : 0;
    blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows_pad), int(nsp), int(ncp), &alpha, a, CUDA_R_8I,
                            int(ncp), b, CUDA_R_8I, int(ncp), &beta, c, CUDA_R_32I, int(rows_pad), CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx (int8, accumulate)");
}

// The same for the B operands of the source slices of a tile (b + k stride_b, k < batch) into the C blocks
// (c + k stride_c), one A operand: one cublasGemmEx for each slice. One strided batched GEMM with the same A for every
// batch (strideA 0) read past the end of A (cuBLAS 13 on compute capability 12.0: 27 of 45 shapes faulted with A at
// the end of a mapped range, some with 64 KiB mapped after it); the route was safe only because the next TP slice
// follows A in its buffer. Every sum is an exact integer, so the calls give the same values.
void int8_gemm_acc_slices(cublasHandle_t handle, const int8_t* a, int64_t rows_pad, const int8_t* b, int64_t stride_b,
                          int64_t nst, int64_t ncp, int32_t* c, int64_t stride_c, int batch, bool accumulate) {
    for (int k = 0; k < batch; ++k)
        int8_gemm_acc(handle, a, rows_pad, b + int64_t(k) * stride_b, nst, ncp, c + int64_t(k) * stride_c, accumulate);
}

// D[x] = C[x] (first) or D[x] += C[x] for x in [x0, x1): the int32 order sums of a group of GEMMs added exactly in
// float64 (C and D share the layout: order d, source i, row r at (d nsp + i) rows_pad + r).
__global__ void flush_orders_kernel(const int32_t* C, int64_t x0, int64_t x1, bool first, double* D) {
    for (int64_t x = x0 + int64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < x1; x += int64_t(gridDim.x) * blockDim.x)
        D[x] = first ? double(C[x]) : D[x] + double(C[x]);
}

// GEMMs and combine of the Ozaki path when every slice of S and TP is in memory (digits from the gathers):
// o.s_slices, o.tp_slices (all slices) and o.expo (sources, then TP rows) filled; G1 += S TP^T. The order sums are
// made for o.crt_tile sources at a time (the product tile of the call): each tile runs the GEMMs of every slice pair for its
// sources and its combine, so the int32 and float64 order sums take rows x tile, not rows x sources.
void ozaki_products(cublasHandle_t handle, cudaStream_t stream, OzakiBuffers& o, int64_t ns, int64_t nrows,
                    int64_t tile_rows, const G1Layout& g1l, int64_t nc, double* G1,
                    const std::function<void(int)>& stage) {
    const int64_t ncp = round16(nc), nsp = o.nsp, rows_pad = o.rows_pad;
    TORCH_CHECK(o.group == o.slices, "ozaki_products needs every slice in memory");
    double* D = o.order_sums.data_ptr<double>();
    int32_t* C = o.product.data_ptr<int32_t>();
    const int* expo = o.expo.data_ptr<int>();
    // GEMM u writes the order blocks s + u (C offset by u nst columns), so the products of one order add up in the
    // int32 output (beta 1) inside a group of g GEMMs while g ncp 127^2 < 2^31; each group is then added to D in
    // float64 once. Every sum is an exact integer, so D does not depend on the grouping or on the source tile.
    const int64_t per_gemm = std::max<int64_t>(ncp * 127 * 127, 1);
    const int g = int(std::max<int64_t>(1, std::min<int64_t>(o.slices, int64_t(INT32_MAX) / per_gemm)));
    for (int64_t s0 = 0; s0 < ns; s0 += o.crt_tile) {
        const int64_t sn = std::min(o.crt_tile, ns - s0), nst = round16(sn);
        stage(1);
        for (int u0 = 0; u0 < o.slices; u0 += g) {
            const int u1 = std::min(o.slices, u0 + g);
            for (int u = u0; u < u1; ++u) {
                if (nst == nsp)        // one tile: the stacked source slices are one operand
                    int8_gemm_acc(handle, o.tp_slices.data_ptr<int8_t>() + int64_t(u) * rows_pad * ncp, rows_pad,
                                  o.s_slices.data_ptr<int8_t>(), int64_t(o.slices - u) * nsp, ncp,
                                  C + int64_t(u) * nsp * rows_pad, u > u0);
                else                   // source slice s of the tile -> order block s + u
                    int8_gemm_acc_slices(handle, o.tp_slices.data_ptr<int8_t>() + int64_t(u) * rows_pad * ncp,
                                         rows_pad, o.s_slices.data_ptr<int8_t>() + s0 * ncp, nsp * ncp, nst, ncp,
                                         C + int64_t(u) * nst * rows_pad, nst * rows_pad, o.slices - u, u > u0);
            }
            const int64_t x0 = int64_t(u0) * nst * rows_pad, x1 = int64_t(o.slices) * nst * rows_pad;
            flush_orders_kernel<<<unsigned(std::min<int64_t>((x1 - x0 + 255) / 256, 8192)), 256, 0, stream>>>(
                C, x0, x1, u0 == 0, D);
        }
        GTE_CUDA_CHECK(cudaGetLastError());
        stage(2);
        const int64_t total = sn * nrows;
        ozaki_combine_kernel<<<unsigned(std::min<int64_t>((total + 255) / 256, 65535)), 256, 0, stream>>>(
            D, o.slices, sn, nrows, rows_pad, nst, expo + s0, expo + ns, tile_rows, g1l, G1, s0);
    }
    GTE_CUDA_CHECK(cudaGetLastError());
    stage(3);
}

// tests: the int8 products of one TP slice of the digit route (int8_gemm_acc_slices: A of rows_pad x ncp at `a`, the B
// operands of `batch` source slices of nst x ncp from `b` at a stride of stride_b, the C blocks of rows_pad x nst from
// `c` at a stride of stride_c) on device memory at the given addresses, with a handle of the route (BlasHandle) on the
// current stream of `device`; a test places an operand at the end of a mapped range so that a read past it faults.
void int8_slice_products_at(int64_t a, int64_t b, int64_t c, int64_t rows_pad, int64_t stride_b, int64_t nst,
                            int64_t ncp, int64_t stride_c, int64_t batch, bool accumulate, int64_t device) {
    TORCH_CHECK(rows_pad % 16 == 0 && nst % 16 == 0 && ncp % 16 == 0 && stride_b % 16 == 0 && batch >= 1,
                "int8_slice_products_at: shapes must be multiples of 16");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    {
        BlasHandle blas(stream, 2);
        int8_gemm_acc_slices(blas.handle, reinterpret_cast<const int8_t*>(a), rows_pad,
                             reinterpret_cast<const int8_t*>(b), stride_b, nst, ncp, reinterpret_cast<int32_t*>(c),
                             stride_c, int(batch), accumulate);
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

// tests: crt_gemm on device memory at the given addresses (n_moduli TP planes of rows_pad x ncp at `tp`, the source
// planes of a tile of nst rows from `s` at a plane stride of nsp ncp, the int32 planes of rows_pad x nst at `c`), with
// a handle of the CRT route on the current stream of `device`; a test places the last TP plane or the tile of the last
// source plane at the end of a mapped range.
void crt_gemm_at(int64_t tp, int64_t s, int64_t c, int64_t rows_pad, int64_t nsp, int64_t nst, int64_t ncp,
                 int64_t n_moduli, int64_t device) {
    TORCH_CHECK(rows_pad % 16 == 0 && nsp % 16 == 0 && nst % 16 == 0 && ncp % 16 == 0 && nst <= nsp &&
                    n_moduli >= 1 && n_moduli <= kMaxModuli, "crt_gemm_at: shapes must be multiples of 16");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    {
        BlasHandle blas(stream, 3);
        crt_gemm(blas.handle, reinterpret_cast<const int8_t*>(tp), rows_pad, reinterpret_cast<const int8_t*>(s), nsp,
                 nst, ncp, int(n_moduli), reinterpret_cast<int32_t*>(c));
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

// out (nrows x mc, row-major) = rows (nrows x nc, row-major, row r at rows + r rstride) times C (mc x nc)^T with a
// fixed order of additions (each thread a fixed stride of samples, then a fixed tree over the block): the condition
// products of the int8 paths, which then give the same bits on every architecture (a cuBLAS DGEMM picks its kernels
// and reduction order by the device). One block for each row, the conditions in groups of kCondGroup.
constexpr int kCondGroup = 16;
__global__ void cond_products_kernel(const double* rows, int64_t nrows, int64_t rstride, int64_t nc, const double* C,
                                    int64_t mc, double* out) {
    __shared__ double red[kCondGroup][kThreads];
    for (int64_t r = blockIdx.x; r < nrows; r += gridDim.x) {
        const double* x = rows + r * rstride;
        for (int64_t b0 = 0; b0 < mc; b0 += kCondGroup) {
            const int nbk = int(mc - b0 < kCondGroup ? mc - b0 : kCondGroup);
            double acc[kCondGroup];
#pragma unroll
            for (int b = 0; b < kCondGroup; ++b) acc[b] = 0.0;
            for (int64_t k = threadIdx.x; k < nc; k += blockDim.x) {
                const double v = x[k];
#pragma unroll
                for (int b = 0; b < kCondGroup; ++b)
                    if (b < nbk) acc[b] += v * C[(b0 + b) * nc + k];
            }
#pragma unroll
            for (int b = 0; b < kCondGroup; ++b) red[b][threadIdx.x] = acc[b];
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (threadIdx.x < stride)
                    for (int b = 0; b < nbk; ++b) red[b][threadIdx.x] += red[b][threadIdx.x + stride];
                __syncthreads();
            }
            if (threadIdx.x < nbk) out[r * mc + b0 + threadIdx.x] = red[threadIdx.x][0];
            __syncthreads();
        }
    }
}

void cond_products(cudaStream_t st, const double* rows, int64_t nrows, int64_t rstride, int64_t nc, const double* C,
                   int64_t mc, double* out) {
    if (nrows <= 0 || mc <= 0) return;
    cond_products_kernel<<<unsigned(std::min<int64_t>(nrows, 65535)), kThreads, 0, st>>>(rows, nrows, rstride, nc, C, mc,
                                                                                       out);
    GTE_CUDA_CHECK(cudaGetLastError());
}

// acc[i] += add[i]: the GEMM products of a chunk added to the accumulators, one float64 addition for each value
__global__ void add_kernel(double* acc, const double* add, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x)
        acc[i] += add[i];
}

// Accumulators of one block (sources x targets [g0, g1)), in one buffer so that the moments of a chunk can be
// copied to the host in one piece: [G1 | G2 | CCr | target sums | source sums | condition sums], each part starting
// on 256 bytes. G2 and CCr (condition products by GEMM) exist only with more than one condition.
struct AccLayout {
    int k = 0, kv = 0, kp = 0, mc = 0, mcf = 0, nvt = 0, nvs = 0, nvc = 0, l = 1, nq = 0;
    bool fused = true;
    int64_t ns = 0, nb = 0, W = 0, tile = 0, s_tile = 0, n_stiles = 0, ntiles = 0;
    G1Layout g1{};
    int64_t off_g1 = 0, off_g2 = 0, off_cc = 0, off_t = 0, off_s = 0, off_c = 0, off_q = 0, size = 0;
};

// ns: source rows (each source block of n_lags rows, n_lags >= 1).
AccLayout make_layout(int64_t ns, int64_t nb, int64_t history, int64_t n_conditions, int64_t source_tile,
                      int64_t tile, int64_t n_lags = 1) {
    AccLayout L;
    L.l = int(n_lags);
    L.nq = L.l > 1 ? L.l * (L.l + 1) / 2 : 0;
    L.k = int(history);
    L.kv = L.k + 1;
    L.kp = (L.k + 1) * (L.k + 2) / 2;
    L.mc = int(2 * n_conditions);
    // one condition (mc 2) or none: condition moments summed in the gather pass; more: by GEMM
    L.fused = L.mc == 0 || L.mc == 2;
    L.mcf = L.fused ? L.mc : 0;
    L.nvt = L.kv + L.kp + L.kv * L.mcf;
    L.nvs = 2 + L.mcf;
    L.nvc = L.fused ? L.mc + L.mc * (L.mc + 1) / 2 : L.mc;
    L.ns = ns;
    L.nb = nb;
    L.W = int64_t(L.kv) * nb;
    L.tile = tile;
    L.s_tile = std::max<int64_t>(1, std::min(source_tile, ns));
    L.n_stiles = (ns + L.s_tile - 1) / L.s_tile;
    L.ntiles = (nb + tile - 1) / tile;
    L.g1 = G1Layout{L.s_tile, L.n_stiles, round32(L.s_tile * L.kv * tile), L.kv, tile, nb};
    L.off_g1 = 0;
    L.off_g2 = round32(L.g1.size());
    L.off_cc = L.off_g2 + round32(L.fused ? 0 : (ns + L.W) * L.mc);
    L.off_t = L.off_cc + round32(L.fused ? 0 : int64_t(L.mc) * L.mc);
    L.off_s = L.off_t + round32(nb * L.nvt);
    L.off_c = L.off_s + round32(ns * L.nvs);
    L.off_q = L.off_c + round32(std::max(L.nvc, 1));
    // lag product sums of the source blocks (n_lags > 1 only; the layout of one lag is unchanged)
    L.size = L.off_q + (L.l > 1 ? round32(ns / L.l * L.nq) : 0);
    return L;
}

// Centered moments, Cholesky of each target and the pair values from the summed raw moments of a block.
// Outputs of finish_device: kOutPc and kOutPv add the partial correlation and the p-value (float64); kOutTe32 gives
// the TE in float32 (rounded once, as the float32 result arrays of the host) instead of float64, and kOutPc32 the
// partial correlation in float32. Not wanted outputs are undefined tensors (None in Python) and take no device memory.
constexpr int64_t kOutPc = 1, kOutPv = 2, kOutTe32 = 4, kOutPc32 = 8, kOutAll = kOutPc | kOutPv;
// Bits 8 to 15 of out_flags: v > 0 marks the pairs below the residual share 10^(-v / 10) (PairOut::mark, the float32
// and float16 levels of compute()); bits 16 to 23: w > 0 marks the pairs whose 1 - r^2 lies below 10^(-w / 10).
constexpr int kOutShareShift = 8;
constexpr int64_t kOutShareMask = int64_t(0xff) << kOutShareShift;
// 10^(-v / 10) of a share code v (gaussian_te.level_share_code, level_coupling_code): the fixed exp of
// gaussian_te_fixed_math.h at -(v / 10) ln 10, so the marks of the pairs do not depend on the C library.
inline double share_of_tenths(int64_t v) {
    constexpr double kLn10 = 0x1.26bb1bbb55516p+1;    // ln 10 (mpmath at 200 bits, rounded)
    return gaussian_te::fixed_math::exp(-(double(v) / 10.0) * kLn10);
}
constexpr int kOutCouplingShift = 16;
constexpr int64_t kOutCouplingMask = int64_t(0xff) << kOutCouplingShift;

// The kernels of the Gaussian modules whose stack frame exceeds the default stack limit of 1,024 bytes on some GPU
// belong to stack groups (kernel_stack_stage.h tenex_stack::groups; only the plans of a stage that launches them count
// their stack growth). The frames of 0.2.0, smallest to largest over sm_75, sm_86, sm_89 and sm_120 (cuobjdump
// -res-usage):
//   - kGaussianLagPairs: pair_block_kernel, the pairs of source blocks of several lags (1,200 to 1,392 bytes);
//   - kGaussianWidePairs: wide_pair_kernel (1,152 to 1,728) and wide_pair_block_kernel (3,120 to 3,696), the pairs
//     of a conditioning set above kMaxConditioningFast;
//   - kGaussianMultivariateScores: multivariate_scores (1,728), the scores of mGTE;
//   - kGaussianSurrogatePairs and kGaussianSurrogateSparse: pair_te_kernel (3,568 to 3,696), launched by every unit of
//     the surrogate test, and surrogate_sparse_moments_kernel (1,168), of its sparse sources
//     (gaussian_surrogate_cuda.cu).
// The other kernels of both modules take at most 1,024 bytes, so the default routes (one lag, conditioning sets of at
// most kMaxConditioningFast values) count no stack growth.
// The group of the pair kernel that finish_device launches for source blocks of `lags` lags and a conditioning set of
// k + mc values (0 for the kernels of no group); gaussian_te.pair_stack_groups is the same rule for the plans.
inline unsigned pair_stack_groups(int64_t lags, int64_t k, int64_t mc) {
    if (k + mc > gaussian_te::kMaxConditioningFast) return tenex_stack::groups::kGaussianWidePairs;
    return lags > 1 ? tenex_stack::groups::kGaussianLagPairs : 0u;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> finish_device(cudaStream_t stream, const torch::Device& dev,
                                                                      const AccLayout& L, const double* acc, double N,
                                                                      int64_t g0, const torch::Tensor& src_d,
                                                                      int64_t out_flags) {
    auto dopt = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    const int64_t ns = L.ns, nb = L.nb, k = L.k, mc = L.mc;
    torch::Tensor vF = torch::empty({std::max<int64_t>(nb, 1)}, dopt), FP = torch::empty({std::max<int64_t>(k * nb, 1)}, dopt),
                  PP = torch::empty({std::max<int64_t>(k * k * nb, 1)}, dopt);
    torch::Tensor FC = torch::zeros({std::max<int64_t>(nb * mc, 1)}, dopt), PC = torch::zeros({std::max<int64_t>(k * nb * mc, 1)}, dopt);
    torch::Tensor CC = torch::zeros({std::max<int64_t>(mc * mc, 1)}, dopt), SC = torch::zeros({std::max<int64_t>(ns * mc, 1)}, dopt);
    torch::Tensor vS = torch::empty({std::max<int64_t>(ns, 1)}, dopt);
    const int64_t fin_threads = std::max<int64_t>({nb, ns, mc * mc, 1});
    finalize_kernel<<<unsigned((fin_threads + 255) / 256), 256, 0, stream>>>(
        ns, nb, int(k), mc, L.fused, L.tile, L.g1, N, acc + L.off_t, acc + L.off_s, acc + L.off_c, acc + L.off_g1,
        acc + L.off_g2, acc + L.off_cc, vF.data_ptr<double>(), FP.data_ptr<double>(), PP.data_ptr<double>(),
        FC.data_ptr<double>(), PC.data_ptr<double>(), CC.data_ptr<double>(), SC.data_ptr<double>(),
        vS.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    const CrossView cv{acc + L.off_g1, L.g1, acc + L.off_t, acc + L.off_s, L.nvt, L.nvs, nb, L.tile, N};
    const int64_t rows = L.l > 1 ? ns / L.l : ns;
    // (the pair kernel of the stage: its group, which the plans of the call counted, gaussian_te.pair_stack_groups)
    const tenex_stack::StageKernels pair_stage(pair_stack_groups(L.l, k, mc));
    torch::Tensor te = torch::zeros({rows, nb}, dopt.dtype((out_flags & kOutTe32) ? torch::kFloat32 : torch::kFloat64));
    const bool pc32 = out_flags & kOutPc32;
    torch::Tensor pc = (out_flags & kOutPc)
        ? torch::zeros({rows, nb}, dopt.dtype(pc32 ? torch::kFloat32 : torch::kFloat64))
        : torch::Tensor();
    torch::Tensor pv = (out_flags & kOutPv) ? torch::ones({rows, nb}, dopt) : torch::Tensor();
    const int64_t share_tenths = (out_flags & kOutShareMask) >> kOutShareShift;
    const int64_t coupling_tenths = (out_flags & kOutCouplingMask) >> kOutCouplingShift;
    const PairOut po{(out_flags & kOutTe32) ? nullptr : te.data_ptr<double>(),
                     (out_flags & kOutTe32) ? te.data_ptr<float>() : nullptr,
                     pc.defined() && !pc32 ? pc.data_ptr<double>() : nullptr,
                     pc.defined() && pc32 ? pc.data_ptr<float>() : nullptr,
                     pv.defined() ? pv.data_ptr<double>() : nullptr,
                     share_tenths ? share_of_tenths(share_tenths) : 0.0,
                     coupling_tenths ? share_of_tenths(coupling_tenths) : 0.0};
    if (L.l > 1) {
        const int64_t nr = rows;
        torch::Tensor SS = torch::empty({std::max<int64_t>(nr * L.l * L.l, 1)}, dopt);
        lag_covariance_kernel<<<unsigned((nr * L.l * L.l + 255) / 256), 256, 0, stream>>>(
            nr, L.l, L.nvs, N, acc + L.off_s, acc + L.off_q, SS.data_ptr<double>());
#define GTE_BLOCK_PAIR_ARGS                                                                                         \
    nb, g0, ns, L.l, int(k), int(mc), N, vF.data_ptr<double>(), FP.data_ptr<double>(), PP.data_ptr<double>(),       \
        FC.data_ptr<double>(), PC.data_ptr<double>(), CC.data_ptr<double>(), cv, SC.data_ptr<double>(),             \
        SS.data_ptr<double>(), src_d.data_ptr<int64_t>(), po
        if (nb && k + mc <= gaussian_te::kMaxConditioningFast) {
            tenex_stack::note_launch(tenex_stack::groups::kGaussianLagPairs);
            pair_block_kernel<gaussian_te::kMaxConditioningFast><<<unsigned(nb), kThreads, 0, stream>>>(
                GTE_BLOCK_PAIR_ARGS);
        } else if (nb) {
            tenex_stack::note_launch(tenex_stack::groups::kGaussianWidePairs);
            wide_pair_block_kernel<kMaxConditioning><<<unsigned(nb), kThreads, 0, stream>>>(GTE_BLOCK_PAIR_ARGS);
        }
#undef GTE_BLOCK_PAIR_ARGS
        GTE_CUDA_CHECK(cudaGetLastError());
        return {te, pc, pv};
    }
    // the tiled pair kernel (same arithmetic, same bits) gains before sm_90 (measured on sm_75) and does not on
    // sm_120, so it is used on the older architectures only
    int major = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, int(dev.index())));
    if (nb && k + mc <= kPairQ && ns >= kPairTile && major < 9) {
        const int64_t per_block = 64;
        row_pieces((ns + per_block - 1) / per_block, [&](int64_t first, unsigned blocks) {
            const dim3 grid(unsigned((nb + kPairTile - 1) / kPairTile), blocks);
            pair_tiled_kernel<<<grid, dim3(kPairTile, kPairRows), 0, stream>>>(
                nb, g0, ns, int(k), int(mc), N, per_block, vF.data_ptr<double>(), FP.data_ptr<double>(),
                PP.data_ptr<double>(), FC.data_ptr<double>(), PC.data_ptr<double>(), CC.data_ptr<double>(), cv,
                SC.data_ptr<double>(), vS.data_ptr<double>(), src_d.data_ptr<int64_t>(), po, first);
        });
    } else if (nb) {
#define GTE_PAIR_ARGS                                                                                               \
    nb, g0, ns, int(k), int(mc), N, vF.data_ptr<double>(), FP.data_ptr<double>(), PP.data_ptr<double>(),            \
        FC.data_ptr<double>(), PC.data_ptr<double>(), CC.data_ptr<double>(), cv, SC.data_ptr<double>(),             \
        vS.data_ptr<double>(), src_d.data_ptr<int64_t>(), po
        if (k + mc <= gaussian_te::kMaxConditioningFast) {
            pair_kernel<gaussian_te::kMaxConditioningFast><<<unsigned(nb), kThreads, 0, stream>>>(GTE_PAIR_ARGS);
        } else {
            tenex_stack::note_launch(tenex_stack::groups::kGaussianWidePairs);
            wide_pair_kernel<kMaxConditioning><<<unsigned(nb), kThreads, 0, stream>>>(GTE_PAIR_ARGS);
        }
#undef GTE_PAIR_ARGS
    }
    GTE_CUDA_CHECK(cudaGetLastError());
    return {te, pc, pv};
}

// The float32 / float16 levels: float64 rows (RowMap) rounded to float (gemm_path 4) or half (gemm_path 5) into tiles
// of tile_rows rows, row r of tile t at out + t tstride + (r % tile_rows) ncp (elements), samples nc .. ncp zero.
template <typename TL>
__device__ __forceinline__ TL to_low(double v);
template <>
__device__ __forceinline__ float to_low<float>(double v) { return __double2float_rn(v); }
template <>
__device__ __forceinline__ __half to_low<__half>(double v) { return __double2half(v); }

// The power of two (its exponent) that multiplies a row before it is rounded to the element type, so that the unit of
// a variable does not decide what the type can hold. e is the exponent of the largest |value| of the row in the chunk
// (2^(e - 1) <= max < 2^e, 0 for a row of zeros). The products are multiplied back in float64 (widen_kernel), and a
// power of two changes no digit, so a row and the same row times any power of two give the same products in their
// units: every row goes to the same range, whatever its unit.
//   - float: the largest value goes to [0.5, 1). A product of two rows then stays far inside the float32 range for
//     any number of samples of a chunk.
//   - half: the largest value goes to [2^14, 2^15), within a factor of two of the largest finite value 65504, where
//     the elements that keep all their 11 significant bits reach down to 2^-28 of the largest.
constexpr int kHalfExponentHigh = 15;
__host__ __device__ __forceinline__ int low_shift(int e, bool half) {
    return half ? kHalfExponentHigh - e : -e;
}

// expo (one exponent for each row, or null for rows taken as they are): the rows are multiplied by 2^low_shift.
template <typename TL>
__global__ void low_rows_kernel(RowMap rows, int64_t nrows, int64_t tile_rows, int64_t tstride, int64_t ncp,
                                const int* expo, TL* out) {
    for (int64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        const double* x = rows.row(r);
        const int64_t t = r / tile_rows;
        TL* o = out + t * tstride + (r - t * tile_rows) * ncp;
        const double factor = expo != nullptr ? ldexp(1.0, low_shift(expo[r], sizeof(TL) == 2)) : 1.0;
        for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < ncp; k += int64_t(gridDim.x) * blockDim.x)
            o[k] = to_low<TL>(k < rows.nc ? x[k] * factor : 0.0);
    }
}

void low_rows(cudaStream_t st, int64_t gemm_path, RowMap rows, int64_t nrows, int64_t tile_rows, int64_t tstride,
              int64_t ncp, uint8_t* out, const int* expo = nullptr) {
    if (nrows <= 0) return;
    const dim3 grid(unsigned(std::max<int64_t>(1, std::min<int64_t>((ncp + kThreads - 1) / kThreads, 64))),
                    unsigned(std::min<int64_t>(nrows, 65535)));
    if (gemm_path == 4)
        low_rows_kernel<float><<<grid, kThreads, 0, st>>>(rows, nrows, tile_rows, tstride, ncp, expo,
                                                          reinterpret_cast<float*>(out));
    else
        low_rows_kernel<__half><<<grid, kThreads, 0, st>>>(rows, nrows, tile_rows, tstride, ncp, expo,
                                                           reinterpret_cast<__half*>(out));
    GTE_CUDA_CHECK(cudaGetLastError());
}

// out = in in float64 (s_rows x rows, row-major), times 2^-(shift of the S row + shift of the TP row) when the rows
// were multiplied by a power of two (expo_s, expo_t: the exponents given to low_rows; null: rows taken as they are).
__global__ void widen_kernel(const float* in, int64_t s_rows, int64_t rows, const int* expo_s, const int* expo_t,
                             bool half, double* out) {
    for (int64_t a = blockIdx.y; a < s_rows; a += gridDim.y) {
        const float* x = in + a * rows;
        double* o = out + a * rows;
        const int shift_s = expo_s != nullptr ? low_shift(expo_s[a], half) : 0;
        for (int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < rows; j += int64_t(gridDim.x) * blockDim.x) {
            const int shift = expo_s != nullptr ? shift_s + low_shift(expo_t[j], half) : 0;
            o[j] = shift != 0 ? ldexp(double(x[j]), -shift) : double(x[j]);
        }
    }
}

// out (s_rows x rows, row-major, float64) = S (s_rows x ncp) TP (rows x ncp)^T computed in float32: cuBLAS SGEMM under
// CUBLAS_PEDANTIC_MATH (gemm_path 4) or half inputs on the tensor cores with float32 sums (gemm_path 5), into block32,
// then widened (one fixed-shape GEMM for each block, so the values do not depend on the blocks of a call).
void low_gemm(cublasHandle_t handle, cudaStream_t stream, int64_t gemm_path, const uint8_t* s, int64_t s_rows,
              const uint8_t* tp, int64_t rows, int64_t ncp, float* block32, double* out, const int* expo_s = nullptr,
              const int* expo_t = nullptr) {
    if (s_rows <= 0 || rows <= 0) return;
    TORCH_CHECK(rows <= INT32_MAX && s_rows <= INT32_MAX && ncp <= INT32_MAX, "GEMM exceeds int32 sizes");
    const float alpha = 1.0f, beta = 0.0f;
    if (gemm_path == 4)
        blas_check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(s_rows), int(ncp), &alpha,
                               reinterpret_cast<const float*>(tp), int(ncp), reinterpret_cast<const float*>(s), int(ncp),
                               &beta, block32, int(rows)),
                   "cublasSgemm");
    else
        blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(s_rows), int(ncp), &alpha, tp,
                                CUDA_R_16F, int(ncp), s, CUDA_R_16F, int(ncp), &beta, block32, CUDA_R_32F, int(rows),
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                   "cublasGemmEx (fp16)");
    const dim3 grid(unsigned(std::min<int64_t>((rows + 255) / 256, 1024)), unsigned(std::min<int64_t>(s_rows, 65535)));
    widen_kernel<<<grid, 256, 0, stream>>>(block32, s_rows, rows, expo_s, expo_t, gemm_path == 5, out);
    GTE_CUDA_CHECK(cudaGetLastError());
}

// Stage times in ms (profile): 0 setup, 1 H2D (copy stream), 2 z-scores, 3 gather sources, 4 gather targets,
// 5 gather conditions, 6 partial reductions, 7 GEMM sources x targets, 8 GEMM conditions, 9 finalize, 10 pair kernel;
// then the chunks, the largest chunk, the uploaded rows (negative: Ozaki digits from the gathers), the Ozaki
// chunks, Ozaki slicing, Ozaki GEMMs, Ozaki combine and the host fill of the staging ring.
constexpr int kStages = 11;
constexpr int kPlanColumns = 7;     // chunk table: first column, columns, first sample, samples, offsets, stats, segments

// The sample plan of the whole problem, fixed by the segments, the history, tau and the chunk length (built by the
// caller, never by the device or the memory):
//   ts, sg      local column and local segment of every sample, in the global sample order;
//   tab         for each chunk: first column, columns, first sample, samples, position of its nseg + 1 column
//               offsets in seg_off, position of its nseg statistics entries in seg_stat, nseg;
//   seg_stat    -1 for a whole segment (mean and sd from the chunk), else the index of a split segment whose mean and
//               sd come from split_mean and split_sd (variables x split segments, over the whole segment).
// One call computes the block (sources, targets [g0, g1)) over the chunks in chunk_ids (ascending): with
// per_chunk false it accumulates every chunk in that order and returns te, partial correlation and p-value
// (ns x (g1 - g0)); with per_chunk true it returns the raw moments of each chunk (rows of `partials`, the layout of
// AccLayout), which the caller adds in chunk order and passes to finish.
// Sample-major input: a chunk arrives as `cols` sample rows of the `rup` uploaded variables and is turned into the
// variable rows that the passes read (32 x 32 tiles through shared memory, coalesced reads and writes).
template <typename T>
__global__ void sample_rows_to_variable_rows_kernel(const T* in, int64_t cols, int64_t rup, T* out,
                                                    int64_t first_tile) {
    __shared__ T tile[32][33];
    const int64_t c0 = int64_t(blockIdx.x) * 32, r0 = (first_tile + blockIdx.y) * 32;
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        const int64_t c = c0 + i, r = r0 + threadIdx.x;
        if (c < cols && r < rup) tile[i][threadIdx.x] = in[c * rup + r];
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        const int64_t r = r0 + i, c = c0 + threadIdx.x;
        if (r < rup && c < cols) out[r * cols + c] = tile[threadIdx.x][i];
    }
}

// Dense rows of a step from the CSR of the data by variable on the device (columns increasing within a row, float64
// values that are the input values): out (zeroed, nrows x cols, variable rows) row r = variable vars[r] over the
// columns [c0, c0 + cols). One block for each row: the first entry at or after c0 by a binary search, then the
// entries of the range by the threads. Each value is written once, converted back to the input type (exact: the
// CSR holds the input values), so the rows equal the staged rows bit for bit when the input has no NaN, infinity or
// -0.0 (the caller checks).
template <typename T>
__global__ void expand_rows_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                   const double* __restrict__ gval, const int64_t* __restrict__ vars, int64_t nrows,
                                   int64_t c0, int64_t cols, T* __restrict__ out) {
    __shared__ int64_t first;
    for (int64_t r = blockIdx.x; r < nrows; r += gridDim.x) {
        const int64_t v = vars[r], a = gptr[v], b = gptr[v + 1];
        if (threadIdx.x == 0) {
            int64_t lo = a, hi = b;
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (int64_t(gidx[mid]) < c0) lo = mid + 1;
                else hi = mid;
            }
            first = lo;
        }
        __syncthreads();
        T* row = out + r * cols;
        for (int64_t k = first + threadIdx.x; k < b; k += blockDim.x) {
            const int64_t col = int64_t(gidx[k]) - c0;
            if (col >= cols) break;
            row[col] = static_cast<T>(gval[k]);
        }
        __syncthreads();
    }
}

// A step of the targets of a call within a chunk (see compute_t): its targets and the rows it uploads.
struct TargetStep {
    int64_t h0 = 0, nbh = 0, rup = 0, up_off = 0;          // first target, targets, uploaded rows, offset of its rows
    std::vector<int64_t> need;                              // uploaded variables, sorted
    std::vector<std::pair<int64_t, int64_t>> runs;          // runs of consecutive uploaded variables (first, length)
};

// The input of a call as the staging reads it: the dense data (variables x time, or time x variables when
// sample_major; float32 or float64) or its compressed rows by variable (ptr int64, idx int32 with the samples
// increasing within a row, val float32; a sample without an entry holds 0), and, for each variable and segment of
// `units` (the segment starts), a power of two (expo, int64) and shifts (n_shift tables of float64), applied as a
// value is read: ldexp(x, expo), then minus each shift in turn, in float64 (the single operations of the float64
// copies of gaussian_te.scaled_copy and shifted_copy, so the staged values are the values of those copies; 0 leaves
// a value as it is). Without compressed rows, a power of two or a shift, the staging copies the rows as they are.
struct HostInput {
    int64_t n = 0, time = 0;
    const void* dense = nullptr;
    bool dense_wide = false;
    const int64_t* ptr = nullptr;
    const int32_t* idx = nullptr;
    const float* val = nullptr;
    const int64_t* expo = nullptr;
    const double* shift = nullptr;
    int64_t n_shift = 0;
    const int64_t* units = nullptr;
    int64_t n_units = 1;
    bool generic() const { return ptr != nullptr || expo != nullptr || n_shift > 0; }
    bool transformed() const { return expo != nullptr || n_shift > 0; }
    int64_t unit_of(int64_t t) const {                      // the segment that holds sample t
        return int64_t(std::upper_bound(units, units + n_units, t) - units) - 1;
    }
    int64_t unit_end(int64_t u) const { return u + 1 < n_units ? units[u + 1] : time; }
    double value(double y, int64_t v, int64_t u) const {
        if (expo != nullptr) {
            const int64_t e = expo[v * n_units + u];
            if (e != 0) y = std::ldexp(y, int(e));
        }
        for (int64_t k = 0; k < n_shift; ++k) {
            const double s = shift[(k * n + v) * n_units + u];
            if (s != 0.0) y -= s;
        }
        return y;
    }
    double input(int64_t v, int64_t t) const {              // a dense input value (variable v, sample t)
        const int64_t i = v * time + t;
        return dense_wide ? static_cast<const double*>(dense)[i] : double(static_cast<const float*>(dense)[i]);
    }
    double input_sample(int64_t t, int64_t v) const {       // a dense sample-major input value
        const int64_t i = t * n + v;
        return dense_wide ? static_cast<const double*>(dense)[i] : double(static_cast<const float*>(dense)[i]);
    }
    // variable v over the samples [c0, c0 + cols) into out (variable rows)
    template <typename T>
    void variable_row(int64_t v, int64_t c0, int64_t cols, T* out) const {
        const int64_t c1 = c0 + cols;
        if (ptr != nullptr) {
            if (transformed()) {
                for (int64_t u = unit_of(c0), a = c0; a < c1; ++u) {
                    const int64_t b = std::min<int64_t>(c1, unit_end(u));
                    const T zero = T(value(0.0, v, u));
                    for (int64_t t = a; t < b; ++t) out[t - c0] = zero;
                    a = b;
                }
            } else {
                std::fill(out, out + cols, T(0));
            }
            const int32_t* first = std::lower_bound(idx + ptr[v], idx + ptr[v + 1], int32_t(c0));
            int64_t u = transformed() ? unit_of(c0) : 0, end = transformed() ? unit_end(u) : c1;
            for (int64_t q = first - idx; q < ptr[v + 1] && idx[q] < c1; ++q) {
                const int64_t t = idx[q];
                if (t < c0) continue;
                if (!transformed()) {
                    out[t - c0] = T(val[q]);
                    continue;
                }
                while (t >= end) end = unit_end(++u);
                out[t - c0] = T(value(double(val[q]), v, u));
            }
            return;
        }
        for (int64_t u = unit_of(c0), a = c0; a < c1; ++u) {
            const int64_t b = std::min<int64_t>(c1, unit_end(u));
            for (int64_t t = a; t < b; ++t) out[t - c0] = T(value(input(v, t), v, u));
            a = b;
        }
    }
    // sample t (dense, sample-major) of the variables of runs into out
    template <typename T>
    void sample_row(int64_t t, const std::vector<std::pair<int64_t, int64_t>>& runs, T* out) const {
        const int64_t u = unit_of(t);
        for (const auto& run : runs)
            for (int64_t v = run.first; v < run.first + run.second; ++v) *out++ = T(value(input_sample(t, v), v, u));
    }
};

template <typename T>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t, torch::Tensor, torch::Tensor> compute_t(
        torch::Tensor data, torch::Tensor conditions, torch::Tensor ts_all, torch::Tensor sg_all, torch::Tensor tab_t,
        torch::Tensor seg_off_t, torch::Tensor seg_stat_t, torch::Tensor split_mean, torch::Tensor split_sd,
        torch::Tensor sources_t, int64_t g0, int64_t g1, torch::Tensor chunk_ids_t, int64_t tau, int64_t history,
        bool standardize, int64_t device_index, int64_t gemm_path, int64_t source_tile, int64_t tile,
        int64_t ozaki_slices, int64_t staging_threads, bool per_chunk, bool profile, bool sample_major,
        int64_t history_step, torch::Tensor lags_t, int64_t n_lags, int64_t staging_piece_bytes,
        int64_t out_flags, int64_t product_tile, int64_t target_step, torch::Tensor rows_ptr, torch::Tensor rows_idx,
        torch::Tensor rows_val, const HostInput& hin) {
    const int64_t n = hin.n;
    const int64_t time = hin.time, m = conditions.size(0);
    const int64_t nb = g1 - g0;
    auto src_cpu = sources_t.to(torch::kInt64).contiguous();
    const int64_t ns = src_cpu.numel();
    const int64_t* src_h = src_cpu.data_ptr<int64_t>();
    const AccLayout L = make_layout(ns, nb, history, m, source_tile, tile, n_lags);
    const int k = L.k, kv = L.kv, mc = L.mc, mcf = L.mcf;
    const bool fused = L.fused;
    const int64_t nr = ns / L.l;                            // source blocks (sources) of n_lags rows each
    const int64_t* tab = tab_t.data_ptr<int64_t>();
    const int64_t n_chunks = tab_t.size(0);
    const int64_t* ids = chunk_ids_t.data_ptr<int64_t>();
    const int64_t n_ids = chunk_ids_t.numel();
    const int64_t n_split = split_mean.numel() ? split_mean.size(1) : 0;
    int64_t N = 0, max_cols = 0, max_nc = 1, max_seg = 1;
    for (int64_t c = 0; c < n_chunks; ++c) N += tab[c * kPlanColumns + 3];
    for (int64_t j = 0; j < n_ids; ++j) {
        const int64_t c = ids[j];
        TORCH_CHECK(c >= 0 && c < n_chunks && (j == 0 || c > ids[j - 1]), "chunk_ids must be ascending chunk indices");
        max_cols = std::max(max_cols, tab[c * kPlanColumns + 1]);
        max_nc = std::max(max_nc, tab[c * kPlanColumns + 3]);
        max_seg = std::max(max_seg, tab[c * kPlanColumns + 6]);
    }
    TORCH_CHECK(N > k + mc + n_lags + 1, "too few samples for the conditioning set: ", N, " samples, ",
                k + mc + n_lags, " regressors");
    TORCH_CHECK((gemm_path != 2 && gemm_path != 3) || max_nc <= kOzakiMaxReduction, "Ozaki chunk too long: ", max_nc);
    // CRT path: the bits of the rounded integers from the moduli and the longest chunk of the whole plan (the same in
    // every call of the problem, whichever chunks a call takes)
    const bool ozaki_like = gemm_path == 2 || gemm_path == 3;
    int crt_b = 0;
    if (gemm_path == 3) {
        TORCH_CHECK(ozaki_slices >= 2 && ozaki_slices <= kMaxModuli, "the CRT path takes 2 to ", kMaxModuli, " moduli");
        int64_t plan_nc = 1;
        for (int64_t c = 0; c < n_chunks; ++c) plan_nc = std::max(plan_nc, tab[c * kPlanColumns + 3]);
        TORCH_CHECK(plan_nc <= kOzakiMaxReduction, "CRT chunk too long: ", plan_nc);
        crt_b = crt_bits_for(int(ozaki_slices), plan_nc);
        TORCH_CHECK(crt_b >= 8, "too few moduli for chunks of ", plan_nc, " samples");
    }

    // Target steps: the targets of the call go through each chunk in steps of hs targets (whole target tiles). Step 0
    // of a chunk uploads the sources with the targets of the first step (sorted, runs of consecutive rows copied
    // together), each later step only its own targets (one run). The S rows (or their digits or residues), the source,
    // lag and condition moments are made once per chunk, in step 0; the TP rows, the target moments and the products
    // in every step, into the accumulators of the whole target range of the call. Each moment gets the same
    // contribution of each chunk, in chunk order, as with one step: the values do not depend on the step. The chunk
    // buffers grow with the targets of a step, not with those of the call, so a call can take every target and the
    // sources (and their residues) go to the device once per chunk instead of once per target block.
    const int64_t hs = (target_step > 0 && target_step < nb) ? target_step : std::max<int64_t>(nb, 1);
    TORCH_CHECK(hs >= nb || hs % tile == 0, "target_step must be a multiple of the target tile");
    const int64_t n_sub = nb > 0 ? (nb + hs - 1) / hs : 1;
    std::vector<TargetStep> tsteps(static_cast<size_t>(n_sub));
    std::vector<int64_t> up_of(n, -1);
    std::vector<int64_t> src_up_h(ns), tgt_up_h(std::max<int64_t>(nb, 1), 0);
    int64_t rup_max = 1, up_total = 0, nbh_max = 0;
    for (int64_t h = 0; h < n_sub; ++h) {
        TargetStep& stp = tsteps[size_t(h)];
        stp.h0 = h * hs;
        stp.nbh = std::max<int64_t>(0, std::min<int64_t>(hs, nb - stp.h0));
        if (h == 0) stp.need.assign(src_h, src_h + ns);
        for (int64_t g = g0 + stp.h0; g < g0 + stp.h0 + stp.nbh; ++g) stp.need.push_back(g);
        std::sort(stp.need.begin(), stp.need.end());
        stp.need.erase(std::unique(stp.need.begin(), stp.need.end()), stp.need.end());
        stp.rup = int64_t(stp.need.size());
        stp.up_off = up_total;
        up_total += stp.rup;
        for (int64_t i = 0; i < stp.rup; ++i) up_of[stp.need[i]] = i;
        if (h == 0)
            for (int64_t i = 0; i < ns; ++i) src_up_h[i] = up_of[src_h[i]];
        for (int64_t g = 0; g < stp.nbh; ++g) tgt_up_h[stp.h0 + g] = up_of[g0 + stp.h0 + g];
        for (int64_t i = 0; i < stp.rup; ++i) {
            up_of[stp.need[i]] = -1;
            if (!stp.runs.empty() && stp.runs.back().first + stp.runs.back().second == stp.need[i]) ++stp.runs.back().second;
            else stp.runs.push_back({stp.need[i], 1});
        }
        rup_max = std::max(rup_max, stp.rup);
        nbh_max = std::max(nbh_max, stp.nbh);
    }
    // rows from the CSR of the data on the device (no staging of the rows from the host): the uploaded variables of
    // every step, in the order of the steps
    const bool expand = rows_ptr.numel() > 0;
    std::vector<int64_t> need_all;
    if (expand)
        for (const TargetStep& stp : tsteps) need_all.insert(need_all.end(), stp.need.begin(), stp.need.end());
    const int64_t W_max = int64_t(kv) * nbh_max;                        // TP rows of the largest step
    const int64_t ntiles_max = (nbh_max + tile - 1) / tile;            // target tiles of the largest step

    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device_index)));
    const auto dev = torch::Device(torch::kCUDA, c10::DeviceIndex(device_index));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(c10::DeviceIndex(device_index)).stream();
    // The cuBLAS handle of the call first, before its tensors: the handle takes the free memory outside the allocator of
    // PyTorch, which cannot give it the segments that it caches, while a tensor can take them. Made after the tensors,
    // it found the free memory taken by their segments and failed with status 3 although the plan counted the handle
    // (RTX PRO 6000, 85 to 160 pages of the gaussian family of the edge gate, a recovery in each call).
    BlasHandle blas(stream, gemm_path);
    // The stream of the host-to-device copies, owned by this call: its work ends before it is destroyed, on every path
    // out of the call (an exception too).
    struct OwnedStream {
        cudaStream_t handle = nullptr;
        ~OwnedStream() {
            if (handle != nullptr) {
                cudaStreamSynchronize(handle);
                cudaStreamDestroy(handle);
            }
        }
    } copy_owner;
    GTE_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_owner.handle, cudaStreamNonBlocking));
    const cudaStream_t copy_stream = copy_owner.handle;
    auto dopt = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    auto lopt = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(dev);

    std::vector<cudaEvent_t> events;
    std::mutex events_mutex;                                // the staging thread marks the copy stream too
    auto mark = [&](cudaStream_t st) {
        cudaEvent_t e = nullptr;
        if (!profile) return e;
        GTE_CUDA_CHECK(cudaEventCreate(&e));
        GTE_CUDA_CHECK(cudaEventRecord(e, st));
        std::lock_guard<std::mutex> hold(events_mutex);
        events.push_back(e);
        return e;
    };
    std::vector<std::tuple<int, cudaEvent_t, cudaEvent_t>> spans;   // (stage, begin, end)
    auto span = [&](int stage, cudaEvent_t a, cudaEvent_t b) {
        if (!profile) return;
        std::lock_guard<std::mutex> hold(events_mutex);
        spans.push_back({stage, a, b});
    };

    cudaEvent_t e_setup0 = mark(stream);
    torch::Tensor src_up = torch::from_blob(src_up_h.data(), {ns}, torch::kInt64).to(dev);
    torch::Tensor tgt_up = torch::from_blob(tgt_up_h.data(), {std::max<int64_t>(nb, 1)}, torch::kInt64).to(dev);
    torch::Tensor src_d = src_cpu.to(dev);
    torch::Tensor lag_d = lags_t.to(torch::kInt32).contiguous().to(dev);
    torch::Tensor need_d = expand ? torch::from_blob(need_all.data(), {int64_t(need_all.size())}, torch::kInt64).to(dev)
                                  : torch::empty({0}, lopt);
    // mean and sd of the split segments for the uploaded rows of every step, in the order of the tsteps
    std::vector<double> sm_h(std::max<int64_t>(up_total * n_split, 1)), sd_h(std::max<int64_t>(up_total * n_split, 1));
    for (const TargetStep& stp : tsteps)
        for (int64_t i = 0; i < stp.rup && n_split; ++i)
            for (int64_t j = 0; j < n_split; ++j) {
                sm_h[(stp.up_off + i) * n_split + j] = split_mean.data_ptr<double>()[stp.need[i] * n_split + j];
                sd_h[(stp.up_off + i) * n_split + j] = split_sd.data_ptr<double>()[stp.need[i] * n_split + j];
            }
    torch::Tensor smean_d = torch::from_blob(sm_h.data(), {int64_t(sm_h.size())}, torch::kFloat64).to(dev);
    torch::Tensor ssd_d = torch::from_blob(sd_h.data(), {int64_t(sd_h.size())}, torch::kFloat64).to(dev);

    torch::Tensor acc = torch::zeros({L.size}, dopt);
    double* acc_p = acc.data_ptr<double>();
    torch::Tensor partials;
    if (per_chunk)
        partials = torch::empty({n_ids, L.size}, torch::TensorOptions().dtype(torch::kFloat64).pinned_memory(true));
    // GEMM products of a chunk go to a product buffer and are then added to the accumulators when a call adds more
    // than one chunk, so the sum over the chunks is the same sequence of float64 additions as the caller's sum of
    // per-chunk moments (beta 1 inside cuBLAS could fold the old value into the product differently). The buffer holds
    // the G1 blocks of one target step (not on the int8 paths, whose combine adds to G1 itself) and G2 and CCr (more
    // than one condition), which are added once the last step of the chunk has written them.
    const bool use_prod = !per_chunk && n_ids > 1;
    const int64_t g1_tile_doubles = L.n_stiles * L.g1.blk;              // G1 of one target tile, every source tile
    const int64_t prod_g1 = (use_prod && !ozaki_like) ? g1_tile_doubles * ntiles_max : 0;
    const int64_t prod_rest = L.off_t - L.off_g2;                       // G2 and CCr (rounded parts of the layout)
    int64_t ozaki_chunks = 0;
    double fill_seconds = 0.0;
    bool digits_mode = false;
    {
        torch::Tensor prod = torch::empty({use_prod && prod_g1 + prod_rest > 0 ? prod_g1 + prod_rest : 1}, dopt);
        double* prod_p = prod.data_ptr<double>();
        double* out_g2 = use_prod ? prod_p + prod_g1 : acc_p + L.off_g2;
        double* out_cc = out_g2 + (L.off_cc - L.off_g2);

        // device buffers: two slots for the raw rows of a step and two for the conditions and the index arrays of a
        // chunk (one each when the call has one step), one set of work buffers; every size is bounded by the chunk
        // length, the sources and the targets of a step
        auto ropt = torch::TensorOptions().dtype(std::is_same<T, float>::value ? torch::kFloat32 : torch::kFloat64).device(dev);
        const int64_t n_steps = n_ids * n_sub;
        const int n_slots = (n_steps > 1 && !expand) ? 2 : 1, n_cslots = n_ids > 1 ? 2 : 1;
        torch::Tensor raw[2], cond_d[2], ts_d[2], off_d[2], stat_d[2];
        for (int i = 0; i < n_slots; ++i) raw[i] = torch::empty({std::max<int64_t>(rup_max * max_cols, 1)}, ropt);
        for (int i = 0; i < n_cslots; ++i) {
            cond_d[i] = torch::empty({std::max<int64_t>(m * max_cols, 1)}, dopt);
            ts_d[i] = torch::empty({max_nc}, iopt);
            off_d[i] = torch::empty({max_seg + 1}, lopt);
            stat_d[i] = torch::empty({max_seg}, iopt);
        }
        // variable rows of a sample-major step (the slot holds its sample rows)
        torch::Tensor rawv = torch::empty({sample_major && !expand ? std::max<int64_t>(rup_max * max_cols, 1) : int64_t(1)}, ropt);
        // z-scores of a step and the row maxima (Ozaki exponents)
        torch::Tensor Zd = torch::empty({std::max<int64_t>(rup_max * max_cols, 1)}, dopt);
        torch::Tensor rowmax = torch::empty({std::max<int64_t>(rup_max, 1)}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
        torch::Tensor expo_up = torch::empty({std::max<int64_t>(rup_max, 1)}, iopt);
        // Ozaki digits straight from the gathers with one condition or none and at most 9 slices (else float64 S and
        // TP, then the slicing pass). The choice depends on the problem only, never on the free memory, because the
        // two routes take the exponents of the TP rows from different maxima (the caller sizes the block to fit).
        OzakiBuffers oz;
        digits_mode = nb && fused && ((gemm_path == 2 && ozaki_slices <= kDigitSlices) || gemm_path == 3);
        if (gemm_path == 3 && nb) {
            crt_tables(int(device_index));
            oz = crt_alloc(dev, int(ozaki_slices), crt_b, ns, W_max, max_nc, product_tile);
        } else if (gemm_path == 2 && nb) {
            // non-digit route: the TP slices in groups of ozaki_slice_budget (every slice in digit mode)
            const double need_all = double(ozaki_slices) * double(round16(ns) + round16(W_max)) * double(round16(max_nc));
            oz = ozaki_alloc(dev, int(ozaki_slices), ns, W_max, max_nc,
                             digits_mode ? 4.0 * need_all : ozaki_slice_budget(int(ozaki_slices), ns, W_max, max_nc),
                             digits_mode ? product_tile : 0);
            if (digits_mode) TORCH_CHECK(oz.group == oz.slices, "digit mode needs every slice");
        }
        // float64 S and TP (not needed in digit mode): source tile a at a s_stride, target tile t of a step at
        // TP + t tstride, every tile 256-byte aligned for any chunk
        const int64_t s_stride_max = round32(L.s_tile * max_nc), tstride_max = round32(int64_t(kv) * tile * max_nc);
        torch::Tensor B = torch::empty({digits_mode ? int64_t(1) : L.n_stiles * s_stride_max + ntiles_max * tstride_max}, dopt);
        // the float32 / float16 levels (gemm_path 4, 5): the float64 rows rounded to the GEMM type, rows padded to a
        // multiple of 16 samples with zeros (tensor-core alignment), and a float32 block for one (target tile, source
        // tile) product before it goes to G1 in float64
        const bool low = gemm_path == 4 || gemm_path == 5;
        const size_t low_es = gemm_path == 5 ? 2 : 4;
        const int64_t ls_stride_max = round32(L.s_tile * round16(max_nc)), lt_stride_max = round32(int64_t(kv) * tile * round16(max_nc));
        torch::Tensor LB = torch::empty({low && nb ? int64_t((L.n_stiles * ls_stride_max + ntiles_max * lt_stride_max) * low_es) : int64_t(1)},
                                        torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        // exponents of the largest values of the S rows and of the TP rows of a step (low_shift)
        torch::Tensor low_expo = torch::empty({low && nb ? ns + W_max : int64_t(1)}, iopt);
        torch::Tensor block32 = torch::empty({low && nb ? L.s_tile * int64_t(kv) * tile : int64_t(1)},
                                             torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        torch::Tensor Cb = torch::empty({std::max<int64_t>(fused ? 1 : mc * max_nc, 1)}, dopt);
        const int64_t max_parts = std::max<int64_t>(1, (max_nc + kSamplesPerBlock - 1) / kSamplesPerBlock);
        torch::Tensor part_s = torch::empty({std::max<int64_t>(ns * max_parts * L.nvs, 1)}, dopt);
        torch::Tensor part_t = torch::empty({std::max<int64_t>(nbh_max * max_parts * L.nvt, 1)}, dopt);
        torch::Tensor part_c = torch::empty({std::max<int64_t>(fused ? max_parts * L.nvc : mc * max_parts, 1)}, dopt);
        torch::Tensor part_q = torch::empty({std::max<int64_t>(nr * max_parts * L.nq, 1)}, dopt);
        cudaEvent_t copied[2], consumed[2], chunk_used[2];
        for (int i = 0; i < 2; ++i) {
            GTE_CUDA_CHECK(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
            GTE_CUDA_CHECK(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
            GTE_CUDA_CHECK(cudaEventCreateWithFlags(&chunk_used[i], cudaEventDisableTiming));
        }
        cudaEvent_t e_setup1 = mark(stream);
        span(0, e_setup0, e_setup1);

        const size_t es = sizeof(T);
        // Local column of every sample of a chunk: from the plan (ts_all, a caller's per-sample array) or, when ts_all
        // is empty, made here for each chunk from its segment offsets into a page-locked buffer of the chunk slot:
        // sample i of chunk segment s at offset_s + lead + i, for max(0, offset_{s+1} - offset_s - lead - tau) samples
        // (the rule of gaussian_te.sample_plan). No array of the samples of the call is kept on the host.
        const bool plan_columns = ts_all.numel() > 0;
        const int32_t* ts_h = plan_columns ? ts_all.data_ptr<int32_t>() : nullptr;
        int64_t lead = int64_t(history - 1) * history_step;
        {
            const torch::Tensor lags_cpu = lags_t.to(torch::kCPU, torch::kInt64).contiguous();
            const int64_t* lv = lags_cpu.data_ptr<int64_t>();
            for (int64_t i = 0; i < lags_cpu.numel(); ++i) lead = std::max(lead, lv[i]);
        }
        torch::Tensor ts_pin[2];
        cudaEvent_t ts_copied[2];
        bool ts_used[2] = {false, false};
        if (!plan_columns)
            for (int i = 0; i < 2; ++i) {
                ts_pin[i] = torch::empty({std::max<int64_t>(max_nc, 1)}, torch::TensorOptions().dtype(torch::kInt32)
                                                                              .pinned_memory(true));
                GTE_CUDA_CHECK(cudaEventCreateWithFlags(&ts_copied[i], cudaEventDisableTiming));
            }
        const int64_t* soff_h = seg_off_t.data_ptr<int64_t>();
        const int32_t* sstat_h = seg_stat_t.data_ptr<int32_t>();
        const double* cond_h = conditions.data_ptr<double>();
        // Staging: helper threads copy the uploaded rows of a step from the pageable input into one of two pinned
        // piece buffers, and an async H2D moves each piece into the raw slot of the step while the next piece is
        // filled. The pieces bound the pinned memory (staging_piece_bytes each) whatever the chunk and block sizes; a
        // piece buffer is refilled only after the H2D that last read it has completed.
        auto piece_units_of = [&](int64_t rup_s) {          // staging rows of a piece for a step of rup_s rows
            const int64_t unit_bytes = (sample_major ? rup_s : max_cols) * int64_t(es);
            const int64_t units_max = sample_major ? max_cols : rup_s;
            return std::max<int64_t>(1, std::min<int64_t>(units_max, staging_piece_bytes / std::max<int64_t>(unit_bytes, 1)));
        };
        int64_t piece_bytes = 1;
        bool several_pieces = false;
        for (const TargetStep& stp : tsteps) {
            const int64_t pu = piece_units_of(stp.rup);
            piece_bytes = std::max<int64_t>(piece_bytes, pu * (sample_major ? stp.rup : max_cols) * int64_t(es));
            several_pieces = several_pieces || (sample_major ? max_cols : stp.rup) > pu;
        }
        torch::Tensor pinned[2];
        auto popt = torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true);
        // Page-locked input (the caller's array registered with cudaHostRegister, or pinned memory): the chunks are
        // copied straight from it with async (2-D) copies, without the staging pieces.
        bool direct = false;
        if (!hin.generic()) {
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, data.data_ptr()) == cudaSuccess)
                direct = attr.type == cudaMemoryTypeHost;
            else
                cudaGetLastError();                             // clears the error of an unknown pointer
        }
        // two piece buffers whenever a call copies more than one piece (pieces of a step, or the tsteps of a call):
        // the next piece is filled while the last one is copied
        const int n_pieces_buf = (direct || expand) ? 0 : ((several_pieces || n_steps > 1) ? 2 : 1);
        for (int i = 0; i < n_pieces_buf; ++i) pinned[i] = torch::empty({piece_bytes}, popt);
        cudaEvent_t piece_copied[2];
        bool piece_used[2] = {false, false};
        for (int i = 0; i < 2; ++i) GTE_CUDA_CHECK(cudaEventCreateWithFlags(&piece_copied[i], cudaEventDisableTiming));
        int piece_next = 0;
        auto stage = [&](int64_t j) {
            const int64_t jc = j / n_sub, h = j % n_sub;
            const int slot = int(j % 2), cs = int(jc % 2);
            const TargetStep& stp = tsteps[size_t(h)];
            const int64_t* c = tab + ids[jc] * kPlanColumns;
            GTE_CUDA_CHECK(cudaSetDevice(int(device_index)));
            // the raw slot of step j - 2 is free once its gathers have run; the chunk slot of chunk jc - 2 once the
            // last step of that chunk has run
            if (j >= 2) GTE_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, consumed[slot], 0));
            if (h == 0 && jc >= 2) GTE_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, chunk_used[cs], 0));
            cudaEvent_t a = mark(copy_stream);
            const char* src = static_cast<const char*>(data.data_ptr());
            const size_t row_bytes = size_t(c[1]) * es;
            char* dev_base = static_cast<char*>(raw[expand ? 0 : slot].data_ptr());
            const int64_t rup = stp.rup;
            const int64_t units = sample_major ? c[1] : rup;          // rows of the staging copy
            const size_t stride = sample_major ? size_t(rup) * es : row_bytes;
            const int64_t piece_units = piece_units_of(rup);
            if (direct && !expand) {                     // the same device layout, copied from the page-locked input
                const auto t0 = std::chrono::steady_clock::now();
                if (sample_major && rup == n) {
                    GTE_CUDA_CHECK(cudaMemcpyAsync(dev_base, src + size_t(c[0]) * size_t(n) * es, size_t(c[1]) * size_t(n) * es,
                                                   cudaMemcpyHostToDevice, copy_stream));
                } else {
                    int64_t i0 = 0;                      // uploaded position of the first variable of the run
                    for (const auto& run : stp.runs) {
                        if (sample_major)                // run.second variables of every sample of the chunk
                            GTE_CUDA_CHECK(cudaMemcpy2DAsync(dev_base + size_t(i0) * es, size_t(rup) * es,
                                                             src + (size_t(c[0]) * size_t(n) + size_t(run.first)) * es,
                                                             size_t(n) * es, size_t(run.second) * es, size_t(c[1]),
                                                             cudaMemcpyHostToDevice, copy_stream));
                        else                             // run.second whole variable rows, the columns of the chunk
                            GTE_CUDA_CHECK(cudaMemcpy2DAsync(dev_base + size_t(i0) * row_bytes, row_bytes,
                                                             src + (size_t(run.first) * size_t(time) + size_t(c[0])) * es,
                                                             size_t(time) * es, row_bytes, size_t(run.second),
                                                             cudaMemcpyHostToDevice, copy_stream));
                        i0 += run.second;
                    }
                }
                fill_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            for (int64_t u0 = 0; !direct && !expand && u0 < units; u0 += piece_units) {
                const int64_t u1 = std::min<int64_t>(units, u0 + piece_units);
                const int pb = piece_next;
                piece_next = (piece_next + 1) % n_pieces_buf;
                if (piece_used[pb]) GTE_CUDA_CHECK(cudaEventSynchronize(piece_copied[pb]));
                const auto t0 = std::chrono::steady_clock::now();
                char* dst = static_cast<char*>(pinned[pb].data_ptr());
                auto copy_rows = [&](int64_t r0, int64_t r1) {   // rows r0 .. r1 of the step into the piece
                    if (hin.generic()) {                // the values read from the input (HostInput)
                        if (sample_major)
                            for (int64_t t = r0; t < r1; ++t)
                                hin.sample_row(c[0] + t, stp.runs,
                                               reinterpret_cast<T*>(dst + size_t(t - u0) * size_t(rup) * es));
                        else
                            for (int64_t i = r0; i < r1; ++i)
                                hin.variable_row(stp.need[i], c[0], c[1],
                                                 reinterpret_cast<T*>(dst + size_t(i - u0) * row_bytes));
                        return;
                    }
                    if (sample_major) {                 // sample rows, the uploaded variables
                        if (rup == n) {                 // every variable: whole sample rows, one copy
                            std::memcpy(dst + size_t(r0 - u0) * size_t(n) * es,
                                        src + (size_t(c[0]) + size_t(r0)) * size_t(n) * es, size_t(r1 - r0) * size_t(n) * es);
                            return;
                        }
                        for (int64_t t = r0; t < r1; ++t) {
                            char* d = dst + size_t(t - u0) * size_t(rup) * es;
                            const char* srow = src + (size_t(c[0]) + size_t(t)) * size_t(n) * es;
                            for (const auto& run : stp.runs) {
                                std::memcpy(d, srow + size_t(run.first) * es, size_t(run.second) * es);
                                d += size_t(run.second) * es;
                            }
                        }
                        return;
                    }
                    for (int64_t i = r0; i < r1; ++i)
                        std::memcpy(dst + size_t(i - u0) * row_bytes, src + (size_t(stp.need[i]) * size_t(time) + size_t(c[0])) * es,
                                    row_bytes);
                };
                const int64_t pu = u1 - u0;
                const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(staging_threads, pu));
                std::vector<std::thread> pool;
                const tenex_threads::JoinOnExit joined_pool(pool);
                for (int64_t t = 1; t < nt; ++t) {
                    tenex_threads::start(pool, copy_rows, u0 + pu * t / nt, u0 + pu * (t + 1) / nt);
                }
                copy_rows(u0, u0 + pu / nt);
                tenex_threads::join_all(pool);
                fill_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                GTE_CUDA_CHECK(cudaMemcpyAsync(dev_base + size_t(u0) * stride, dst, size_t(pu) * stride,
                                               cudaMemcpyHostToDevice, copy_stream));
                GTE_CUDA_CHECK(cudaEventRecord(piece_copied[pb], copy_stream));
                piece_used[pb] = true;
            }
            if (h == 0) {                                // the arrays of the chunk, once for its tsteps
                if (m)
                    GTE_CUDA_CHECK(cudaMemcpy2DAsync(cond_d[cs].data_ptr(), size_t(c[1]) * 8, cond_h + c[0], size_t(time) * 8,
                                                     size_t(c[1]) * 8, size_t(m), cudaMemcpyHostToDevice, copy_stream));
                if (plan_columns) {
                    GTE_CUDA_CHECK(cudaMemcpyAsync(ts_d[cs].data_ptr<int32_t>(), ts_h + c[2], size_t(c[3]) * 4,
                                                   cudaMemcpyHostToDevice, copy_stream));
                } else {
                    if (ts_used[cs]) GTE_CUDA_CHECK(cudaEventSynchronize(ts_copied[cs]));   // its last H2D is done
                    int32_t* tsp = ts_pin[cs].data_ptr<int32_t>();
                    const int64_t* o = soff_h + c[4];
                    int64_t k = 0;
                    for (int64_t s = 0; s < c[6]; ++s) {
                        const int64_t n_s = std::max<int64_t>(0, o[s + 1] - o[s] - lead - tau);
                        for (int64_t i = 0; i < n_s; ++i) tsp[k + i] = int32_t(o[s] + lead + i);
                        k += n_s;
                    }
                    TORCH_CHECK(k == c[3], "sample plan: ", k, " samples from the segment offsets of a chunk of ", c[3]);
                    GTE_CUDA_CHECK(cudaMemcpyAsync(ts_d[cs].data_ptr<int32_t>(), tsp, size_t(c[3]) * 4,
                                                   cudaMemcpyHostToDevice, copy_stream));
                    GTE_CUDA_CHECK(cudaEventRecord(ts_copied[cs], copy_stream));
                    ts_used[cs] = true;
                }
                GTE_CUDA_CHECK(cudaMemcpyAsync(off_d[cs].data_ptr<int64_t>(), soff_h + c[4], size_t(c[6] + 1) * 8,
                                               cudaMemcpyHostToDevice, copy_stream));
                GTE_CUDA_CHECK(cudaMemcpyAsync(stat_d[cs].data_ptr<int32_t>(), sstat_h + c[5], size_t(c[6]) * 4,
                                               cudaMemcpyHostToDevice, copy_stream));
            }
            GTE_CUDA_CHECK(cudaEventRecord(copied[slot], copy_stream));
            cudaEvent_t b = mark(copy_stream);
            span(1, a, b);
        };

        // The buffers above come from the caching allocator in the order of `stream`: a block is given out again once
        // the work that used it is queued there, not done. The copy stream writes them after that work, and every
        // exit from this block (an exception too) waits for the copies before the buffers return to the allocator.
        {
            cudaEvent_t allocated = nullptr;
            GTE_CUDA_CHECK(cudaEventCreateWithFlags(&allocated, cudaEventDisableTiming));
            cudaError_t status = cudaEventRecord(allocated, stream);
            if (status == cudaSuccess) status = cudaStreamWaitEvent(copy_stream, allocated, 0);
            cudaEventDestroy(allocated);
            GTE_CUDA_CHECK(status);
        }
        struct CopiesDone {
            cudaStream_t copies;
            ~CopiesDone() { cudaStreamSynchronize(copies); }
        } copies_done{copy_stream};
        // The staging of step j + 1 runs in a thread of its own while step j runs: a thread of the pools of this module
        // (tenex_threads: counted, failed by the test-only switch, joined on every way out of this block), whose
        // exception goes to the caller after its join, as from a future.
        std::vector<std::thread> stager;
        std::exception_ptr stage_error;
        const tenex_threads::JoinOnExit joined_stager(stager);
        auto staged = [&] {                                   // stage(j) has issued its copies and recorded copied[slot]
            tenex_threads::join_all(stager);
            stager.clear();
            if (stage_error) {
                std::exception_ptr error = stage_error;
                stage_error = nullptr;
                std::rethrow_exception(error);
            }
        };
        stage(0);
        for (int64_t j = 0; j < n_steps; ++j) {
            const int64_t jc = j / n_sub, h = j % n_sub;
            const int slot = int(j % 2), cs = int(jc % 2);
            const TargetStep& stp = tsteps[size_t(h)];
            const bool first = h == 0, last = h == n_sub - 1;
            const int64_t* c = tab + ids[jc] * kPlanColumns;
            if (j >= 1) staged();
            if (j + 1 < n_steps)
                tenex_threads::start(stager, [&stage, &stage_error, j] {
                    try {
                        stage(j + 1);
                    } catch (...) {
                        stage_error = std::current_exception();
                    }
                });
            GTE_CUDA_CHECK(cudaStreamWaitEvent(stream, copied[slot], 0));
            const int64_t cols = c[1], nc = c[3], nseg = c[6];
            const int64_t rup_s = stp.rup, nbh = stp.nbh, W_s = int64_t(kv) * nbh;
            const int64_t t_first = stp.h0 / tile, ntiles_s = (nbh + tile - 1) / tile;
            const int64_t* tgt_up_s = tgt_up.data_ptr<int64_t>() + stp.h0;
            // G1 of the targets of the step: its target tiles are a contiguous range of G1 blocks, addressed as a block
            // of the remaining targets of the call (the width of its last tile follows)
            const G1Layout g1s{L.g1.s_tile, L.g1.n_stiles, L.g1.blk, L.g1.kv, L.g1.tile, nb - stp.h0};
            double* g1_acc = acc_p + L.off_g1 + t_first * g1_tile_doubles;
            double* out_g1 = (use_prod && !ozaki_like) ? prod_p : g1_acc;
            const T* rawp = static_cast<const T*>(raw[expand ? 0 : slot].data_ptr());
            if (expand && cols && rup_s) {            // the rows of the step from the CSR, as variable rows
                T* dst = static_cast<T*>(raw[0].data_ptr());
                GTE_CUDA_CHECK(cudaMemsetAsync(dst, 0, size_t(rup_s) * size_t(cols) * es, stream));
                expand_rows_kernel<T><<<unsigned(std::min<int64_t>(rup_s, 65535)), 256, 0, stream>>>(
                    rows_ptr.data_ptr<int64_t>(), rows_idx.data_ptr<int32_t>(), rows_val.data_ptr<double>(),
                    need_d.data_ptr<int64_t>() + stp.up_off, rup_s, c[0], cols, dst);
                GTE_CUDA_CHECK(cudaGetLastError());
            } else if (sample_major && cols && rup_s) {
                row_pieces((rup_s + 31) / 32, [&](int64_t first, unsigned tiles) {
                    const dim3 tgrid(unsigned((cols + 31) / 32), tiles);
                    sample_rows_to_variable_rows_kernel<T><<<tgrid, dim3(32, 8), 0, stream>>>(
                        rawp, cols, rup_s, static_cast<T*>(rawv.data_ptr()), first);
                });
                GTE_CUDA_CHECK(cudaGetLastError());
                rawp = static_cast<const T*>(rawv.data_ptr());
            }
            const double* cp = cond_d[cs].data_ptr<double>();
            const int64_t s_stride = round32(L.s_tile * nc), tstride = round32(int64_t(kv) * tile * nc);
            double* Sbuf = B.data_ptr<double>();
            double* TPbuf = Sbuf + L.n_stiles * s_stride;
            const int64_t parts = std::max<int64_t>(1, (nc + kSamplesPerBlock - 1) / kSamplesPerBlock);
            if (per_chunk && first) GTE_CUDA_CHECK(cudaMemsetAsync(acc_p, 0, size_t(L.size) * 8, stream));
            cudaEvent_t e0 = mark(stream);
            double* Zp = Zd.data_ptr<double>();
            const int64_t ncp = round16(std::max<int64_t>(nc, 1));
            if (digits_mode) oz.rows_pad = round16(std::max<int64_t>(W_s, 1));   // TP rows of the step's planes
            if (nc) {
                GTE_CUDA_CHECK(cudaMemsetAsync(rowmax.data_ptr(), 0, size_t(rup_s) * 8, stream));
                const int64_t pairs = rup_s * nseg;
                int64_t max_len = 0;
                for (int64_t q = 0; q < nseg; ++q) max_len = std::max(max_len, soff_h[c[4] + q + 1] - soff_h[c[4] + q]);
                launch_stats_z<T>(max_len, unsigned((pairs + kWarps - 1) / kWarps), stream, rawp, cols,
                                  off_d[cs].data_ptr<int64_t>(), stat_d[cs].data_ptr<int32_t>(), nseg, rup_s,
                                  standardize, smean_d.data_ptr<double>() + stp.up_off * n_split,
                                  ssd_d.data_ptr<double>() + stp.up_off * n_split, n_split, Zp,
                                  reinterpret_cast<unsigned long long*>(rowmax.data_ptr<int64_t>()));
                if (digits_mode || low)
                    row_expo_kernel<<<unsigned((rup_s + 255) / 256), 256, 0, stream>>>(
                        reinterpret_cast<const unsigned long long*>(rowmax.data_ptr<int64_t>()), rup_s, expo_up.data_ptr<int>());
                if (digits_mode) {
                    // only the padding: the gathers write every (row, sample) entry of the slices
                    if (first) zero_pads(stream, oz.s_slices.data_ptr<int8_t>(), oz.slices, ns, oz.nsp, nc, ncp);
                    zero_pads(stream, oz.tp_slices.data_ptr<int8_t>(), oz.slices, W_s, oz.rows_pad, nc, ncp);
                }
                GTE_CUDA_CHECK(cudaGetLastError());
            }
            cudaEvent_t e1 = mark(stream);
            int8_t* ssl = digits_mode ? oz.s_slices.data_ptr<int8_t>() : nullptr;
            int8_t* tsl = digits_mode ? oz.tp_slices.data_ptr<int8_t>() : nullptr;
            const int sl = int(ozaki_slices), cb = gemm_path == 3 ? crt_b : 0;
            if (first && nc && ns) {
#define GTE_SOURCES_Z(MM, DD)                                                                                       \
    gather_sources_z_kernel<MM, DD><<<grid, kThreads, 0, stream>>>(                                                 \
        Zp, cols, src_up.data_ptr<int64_t>(), lag_d.data_ptr<int32_t>(), ts_d[cs].data_ptr<int32_t>(), nc, cp, tau,   \
        Sbuf, L.s_tile, s_stride,                                                                                    \
        expo_up.data_ptr<int>(), sl, cb, ssl, oz.nsp, ncp, part_s.data_ptr<double>(), first_row)
                row_pieces(ns, [&](int64_t first_row, unsigned rows) {
                    const dim3 grid(static_cast<unsigned>(parts), rows);
                    if (mcf == 2 && digits_mode)
                        GTE_SOURCES_Z(2, true);
                    else if (mcf == 2)
                        GTE_SOURCES_Z(2, false);
                    else if (digits_mode)
                        GTE_SOURCES_Z(0, true);
                    else
                        GTE_SOURCES_Z(0, false);
                });
#undef GTE_SOURCES_Z
                if (L.l > 1)
                    launch_source_lag_gram(L.l, parts, nr, stream, Zp, cols, src_up.data_ptr<int64_t>(),
                                           lag_d.data_ptr<int32_t>(), ts_d[cs].data_ptr<int32_t>(), nc,
                                           part_q.data_ptr<double>());
            }
            cudaEvent_t e2 = mark(stream);
            if (nc && nbh) {
                if (digits_mode)
                    launch_targets_z<true>(k, mcf, parts, stream, Zp, cols, tgt_up_s, nbh,
                                           ts_d[cs].data_ptr<int32_t>(), nc, tau, history_step, cp, tile, tstride, TPbuf,
                                           expo_up.data_ptr<int>(), sl, cb, tsl, oz.rows_pad, ncp, part_t.data_ptr<double>());
                else
                    launch_targets_z<false>(k, mcf, parts, stream, Zp, cols, tgt_up_s, nbh,
                                            ts_d[cs].data_ptr<int32_t>(), nc, tau, history_step, cp, tile, tstride, TPbuf,
                                            expo_up.data_ptr<int>(), sl, 0, tsl, oz.rows_pad, ncp, part_t.data_ptr<double>());
            }
            cudaEvent_t e3 = mark(stream);
            if (first && nc && mc && fused)
                condition_moments_kernel<2><<<unsigned(parts), kThreads, 0, stream>>>(
                    cp, cols, ts_d[cs].data_ptr<int32_t>(), nc, tau, part_c.data_ptr<double>());
            else if (first && nc && mc)
                gather_conditions_kernel<<<dim3(unsigned(parts), unsigned(mc)), kThreads, 0, stream>>>(
                    cp, cols, m, ts_d[cs].data_ptr<int32_t>(), nc, tau, Cb.data_ptr<double>(), part_c.data_ptr<double>());
            GTE_CUDA_CHECK(cudaGetLastError());
            // the raw slot is free once the gathers have read it; the chunk slot once the last step has run
            GTE_CUDA_CHECK(cudaEventRecord(consumed[slot], stream));
            cudaEvent_t e4 = mark(stream);
            if (nc) {
                if (first && ns) reduce_partials_kernel<<<unsigned((ns * L.nvs + 255) / 256), 256, 0, stream>>>(
                    part_s.data_ptr<double>(), ns, parts, L.nvs, acc_p + L.off_s);
                if (nbh) reduce_partials_kernel<<<unsigned((nbh * L.nvt + 255) / 256), 256, 0, stream>>>(
                    part_t.data_ptr<double>(), nbh, parts, L.nvt, acc_p + L.off_t + stp.h0 * L.nvt);
                if (first && mc && fused) reduce_partials_kernel<<<1, 256, 0, stream>>>(
                    part_c.data_ptr<double>(), 1, parts, L.nvc, acc_p + L.off_c);
                else if (first && mc) reduce_partials_kernel<<<unsigned((mc + 255) / 256), 256, 0, stream>>>(
                    part_c.data_ptr<double>(), mc, parts, 1, acc_p + L.off_c);
                if (first && L.l > 1 && nr) reduce_partials_kernel<<<unsigned((nr * L.nq + 255) / 256), 256, 0, stream>>>(
                    part_q.data_ptr<double>(), nr, parts, L.nq, acc_p + L.off_q);
            }
            cudaEvent_t e5 = mark(stream);
            if (ozaki_like && nc && nbh) {
                // Ozaki int8 path: exact int32 sums for any grouping of the sources and targets; the combine adds
                // the value of the chunk to G1
                std::vector<std::pair<int, cudaEvent_t>> oe;
                auto ostage = [&](int tag) { oe.push_back({tag, mark(stream)}); };
                if (digits_mode) {
                    ostage(0);
                    const int64_t id0 = first ? 0 : ns;          // the source exponents of the chunk are kept
                    map_expo_kernel<<<unsigned((ns - id0 + W_s + 255) / 256), 256, 0, stream>>>(
                        expo_up.data_ptr<int>(), src_up.data_ptr<int64_t>(), ns, tgt_up_s, nbh, kv, tile,
                        oz.expo.data_ptr<int>(), id0);
                    if (gemm_path == 3)
                        crt_products(blas.handle, stream, oz, ns, W_s, int64_t(kv) * tile, g1s, nc, g1_acc, ostage);
                    else
                        ozaki_products(blas.handle, stream, oz, ns, W_s, int64_t(kv) * tile, g1s, nc, g1_acc, ostage);
                } else if (gemm_path == 3) {
                    crt_chunk(blas.handle, stream, oz, Sbuf, ns, L.s_tile, s_stride, TPbuf, W_s, int64_t(kv) * tile,
                              tstride, nc, g1s, g1_acc, ostage, first);
                } else {
                    ozaki_chunk(blas.handle, stream, oz, Sbuf, ns, L.s_tile, s_stride, TPbuf, W_s, int64_t(kv) * tile,
                                tstride, nc, g1s, g1_acc, ostage, false, first);
                }
                if (profile)
                    for (size_t q = 0; q + 1 < oe.size(); ++q) span(kStages + 4 + oe[q].first, oe[q].second, oe[q + 1].second);
                if (last) ++ozaki_chunks;
            } else if (low && nc && nbh) {
                // float32 / float16 levels: the rows rounded to the GEMM type once per chunk (S) and step (TP), then one
                // GEMM of a fixed shape for each (source tile, target tile) into a float32 block, written to G1 in float64
                const int64_t ncp16 = round16(nc);
                const int64_t ls_stride = round32(L.s_tile * ncp16), lt_stride = round32(int64_t(kv) * tile * ncp16);
                uint8_t* lb = LB.data_ptr<uint8_t>();
                uint8_t* lts = lb + size_t(L.n_stiles * ls_stride) * low_es;
                RowMap srows{Sbuf, ns, L.s_tile, s_stride, nullptr, 1, 0, nc};
                RowMap trows{nullptr, 0, 1, 0, TPbuf, int64_t(kv) * tile, tstride, nc};
                // every row in the unit of its largest value of the chunk (the source exponents of the chunk are kept)
                int* expo_s = low_expo.data_ptr<int>();
                int* expo_t = expo_s + ns;
                const int64_t id0 = first ? 0 : ns;
                map_expo_kernel<<<unsigned((ns - id0 + W_s + 255) / 256), 256, 0, stream>>>(
                    expo_up.data_ptr<int>(), src_up.data_ptr<int64_t>(), ns, tgt_up_s, nbh, kv, tile, expo_s, id0);
                if (first) low_rows(stream, gemm_path, srows, ns, L.s_tile, ls_stride, ncp16, lb, expo_s);
                low_rows(stream, gemm_path, trows, W_s, int64_t(kv) * tile, lt_stride, ncp16, lts, expo_t);
                for (int64_t t = 0; t < ntiles_s; ++t) {
                    const int64_t w = std::min(tile, nbh - t * tile);
                    for (int64_t a = 0; a < L.n_stiles; ++a) {
                        const int64_t s_rows = std::min(L.s_tile, ns - a * L.s_tile);
                        low_gemm(blas.handle, stream, gemm_path, lb + size_t(a * ls_stride) * low_es, s_rows,
                                 lts + size_t(t * lt_stride) * low_es, int64_t(kv) * w, ncp16, block32.data_ptr<float>(),
                                 out_g1 + (t * L.n_stiles + a) * L.g1.blk, expo_s + a * L.s_tile,
                                 expo_t + t * int64_t(kv) * tile);
                    }
                }
            } else if (nc && nbh) {
                // one DGEMM for each (source tile, target tile), each into its own aligned block: the same shapes
                // and alignment whatever the block, the step, the device or the number of devices
                for (int64_t t = 0; t < ntiles_s; ++t) {
                    const int64_t w = std::min(tile, nbh - t * tile);
                    for (int64_t a = 0; a < L.n_stiles; ++a)
                        gemm_acc(blas, Sbuf + a * s_stride, std::min(L.s_tile, ns - a * L.s_tile), TPbuf + t * tstride,
                                 int64_t(kv) * w, nc, 0.0, out_g1 + (t * L.n_stiles + a) * L.g1.blk);
                }
            }
            if (nc && mc && !fused) {
                for (int64_t t = 0; t < ntiles_s; ++t) {
                    const int64_t t0 = t * tile, w = std::min(tile, nbh - t0);
                    double* g2 = out_g2 + (ns + int64_t(kv) * (stp.h0 + t0)) * mc;
                    if (ozaki_like)          // int8 paths: fixed-order sums, the same bits on every architecture
                        cond_products(stream, TPbuf + t * tstride, int64_t(kv) * w, nc, nc, Cb.data_ptr<double>(), mc, g2);
                    else
                        gemm_acc(blas, TPbuf + t * tstride, int64_t(kv) * w, Cb.data_ptr<double>(), mc, nc, 0.0, g2);
                }
            }
            cudaEvent_t e6 = mark(stream);
            if (first && nc && mc && !fused) {
                for (int64_t a = 0; a < L.n_stiles; ++a) {
                    if (ozaki_like)
                        cond_products(stream, Sbuf + a * s_stride, std::min(L.s_tile, ns - a * L.s_tile), nc, nc,
                                      Cb.data_ptr<double>(), mc, out_g2 + a * L.s_tile * mc);
                    else
                        gemm_acc(blas, Sbuf + a * s_stride, std::min(L.s_tile, ns - a * L.s_tile), Cb.data_ptr<double>(),
                                 mc, nc, 0.0, out_g2 + a * L.s_tile * mc);
                }
                if (ozaki_like)
                    cond_products(stream, Cb.data_ptr<double>(), mc, nc, nc, Cb.data_ptr<double>(), mc, out_cc);
                else
                    gemm_acc(blas, Cb.data_ptr<double>(), mc, Cb.data_ptr<double>(), mc, nc, 0.0, out_cc);
            }
            if (use_prod && prod_g1 && nbh)                  // the G1 blocks of the step's target tiles
                add_kernel<<<unsigned(std::min<int64_t>((ntiles_s * g1_tile_doubles + 255) / 256, 65535)), 256, 0, stream>>>(
                    g1_acc, prod_p, ntiles_s * g1_tile_doubles);
            if (use_prod && last && prod_rest > 0)          // G2 and CCr, written by every step of the chunk
                add_kernel<<<unsigned(std::min<int64_t>((prod_rest + 255) / 256, 65535)), 256, 0, stream>>>(
                    acc_p + L.off_g2, out_g2, prod_rest);
            GTE_CUDA_CHECK(cudaGetLastError());
            if (last) GTE_CUDA_CHECK(cudaEventRecord(chunk_used[cs], stream));
            if (per_chunk && last)
                GTE_CUDA_CHECK(cudaMemcpyAsync(partials.data_ptr<double>() + jc * L.size, acc_p, size_t(L.size) * 8,
                                               cudaMemcpyDeviceToHost, stream));
            cudaEvent_t e7 = mark(stream);
            span(2, e0, e1);
            span(3, e1, e2);
            span(4, e2, e3);
            span(5, e3, e4);
            span(6, e4, e5);
            span(7, e5, e6);
            span(8, e6, e7);
        }
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        GTE_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        for (int i = 0; i < 2; ++i) {
            cudaEventDestroy(copied[i]);
            cudaEventDestroy(consumed[i]);
            cudaEventDestroy(chunk_used[i]);
            cudaEventDestroy(piece_copied[i]);
            if (!plan_columns) cudaEventDestroy(ts_copied[i]);
        }
    }   // the chunk buffers return to the allocator before the outputs are made

    torch::Tensor te, pc, pv;
    cudaEvent_t f0 = mark(stream), f1 = f0;
    if (!per_chunk) {
        std::tie(te, pc, pv) = finish_device(stream, dev, L, acc_p, double(N), g0, src_d, out_flags);
        f1 = mark(stream);
    }
    cudaEvent_t f2 = mark(stream);
    span(9, f0, f1);
    span(10, f1, f2);
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));

    torch::Tensor stage_ms = torch::zeros({kStages + 8}, torch::kFloat64);   // + Ozaki slicing, GEMMs, combine, host fill
    double* smp = stage_ms.data_ptr<double>();
    for (const auto& sp : spans) {
        float t = 0.f;
        GTE_CUDA_CHECK(cudaEventElapsedTime(&t, std::get<1>(sp), std::get<2>(sp)));
        smp[std::get<0>(sp)] += t;
    }
    smp[kStages] = double(n_ids);
    smp[kStages + 1] = double(max_nc);
    smp[kStages + 2] = digits_mode ? -double(rup_max) : double(rup_max);   // negative: Ozaki digits from the gathers
    smp[kStages + 3] = double(ozaki_chunks);
    smp[kStages + 7] = fill_seconds * 1e3;
    for (auto e : events) cudaEventDestroy(e);
    if (!per_chunk) partials = torch::empty({0}, torch::kFloat64);
    return {te, pc, pv, N, stage_ms, partials};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t, torch::Tensor, torch::Tensor> compute(
        torch::Tensor data, torch::Tensor conditions, torch::Tensor ts_all, torch::Tensor sg_all, torch::Tensor tab,
        torch::Tensor seg_off, torch::Tensor seg_stat, torch::Tensor split_mean, torch::Tensor split_sd,
        torch::Tensor sources_t, int64_t g0, int64_t g1, torch::Tensor chunk_ids, int64_t tau, int64_t history,
        bool standardize, int64_t device_index, int64_t gemm_path, int64_t source_tile, int64_t tile,
        int64_t ozaki_slices, int64_t staging_threads, bool per_chunk, bool profile, bool sample_major,
        int64_t history_step, torch::Tensor lags, int64_t n_lags, int64_t staging_piece_bytes, int64_t out_flags,
        int64_t product_tile, int64_t target_step, torch::Tensor rows_ptr, torch::Tensor rows_idx, torch::Tensor rows_val,
        torch::Tensor host_ptr, torch::Tensor host_idx, torch::Tensor host_val, int64_t host_time, torch::Tensor row_expo,
        torch::Tensor row_shift, torch::Tensor row_units) {
    TORCH_CHECK(gemm_path >= 0 && gemm_path <= 5, "gemm_path must be in [0, 5]");
    TORCH_CHECK(target_step >= 0 && (target_step == 0 || target_step % tile == 0),
                "target_step: targets of a step, a multiple of the tile (0 for every target of the call at once)");
    TORCH_CHECK(out_flags >= 0 &&
                    (out_flags & ~(kOutAll | kOutTe32 | kOutPc32 | kOutShareMask | kOutCouplingMask)) == 0,
                "out_flags: kOutPc 1, kOutPv 2, kOutTe32 4, kOutPc32 8, the residual share code in bits 8 to 15, the "
                "coupling share code in bits 16 to 23");
    TORCH_CHECK(staging_piece_bytes >= 1, "staging_piece_bytes must be positive");
    TORCH_CHECK(product_tile >= 0, "product_tile: sources of a product tile, 0 for every source of the block");
    if (gemm_path == 3) {
        TORCH_CHECK(ozaki_slices >= 2 && ozaki_slices <= kMaxModuli, "the CRT path takes 2 to ", kMaxModuli, " moduli");
    } else {
        TORCH_CHECK(ozaki_slices >= 1 && ozaki_slices <= kMaxSlices, "ozaki_slices must be in [1, ", kMaxSlices, "]");
    }
    TORCH_CHECK(tile >= 1 && g0 % tile == 0, "targets are split in whole tiles (g0 % tile == 0)");
    TORCH_CHECK(source_tile >= 1, "source_tile must be positive");
    // the input: the dense data, or its compressed rows by variable (host_ptr, host_idx, host_val, host_time samples)
    HostInput hin;
    if (host_ptr.numel()) {
        TORCH_CHECK(!sample_major && host_ptr.device().is_cpu() && host_ptr.scalar_type() == torch::kInt64 &&
                        host_ptr.is_contiguous() && host_ptr.dim() == 1 && host_idx.device().is_cpu() &&
                        host_idx.scalar_type() == torch::kInt32 && host_idx.is_contiguous() && host_val.device().is_cpu() &&
                        host_val.scalar_type() == torch::kFloat32 && host_val.is_contiguous() &&
                        host_idx.numel() == host_val.numel() && host_time >= 1 && host_time < (int64_t(1) << 31),
                    "host_ptr, host_idx, host_val: the compressed rows of the data by variable (int64 / int32 / "
                    "float32 CPU tensors, sample_major False), or empty tensors (dense data)");
        hin.n = host_ptr.numel() - 1;
        hin.time = host_time;
        hin.ptr = host_ptr.data_ptr<int64_t>();
        hin.idx = host_idx.data_ptr<int32_t>();
        hin.val = host_val.data_ptr<float>();
        // the samples of each row increasing within the series (the caller checks the entries once; a read never
        // leaves the row of the step)
        TORCH_CHECK(hin.ptr[0] == 0 && hin.ptr[hin.n] == host_idx.numel(), "host_ptr must run from 0 to the entries");
        for (int64_t v = 0; v < hin.n; ++v) TORCH_CHECK(hin.ptr[v] <= hin.ptr[v + 1], "host_ptr must not decrease");
    } else {
        TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                        (data.scalar_type() == torch::kFloat32 || data.scalar_type() == torch::kFloat64),
                    "data must be a contiguous 2-D float32 or float64 CPU tensor (variables x time, or time x variables "
                    "when sample_major)");
        hin.n = sample_major ? data.size(1) : data.size(0);
        hin.time = sample_major ? data.size(0) : data.size(1);
        hin.dense = data.data_ptr();
        hin.dense_wide = data.scalar_type() == torch::kFloat64;
    }
    const int64_t n_vars = hin.n;
    const int64_t n_time = hin.time;
    if (row_expo.numel() || row_shift.numel()) {
        TORCH_CHECK(row_units.device().is_cpu() && row_units.scalar_type() == torch::kInt64 && row_units.is_contiguous() &&
                        row_units.dim() == 1 && row_units.numel() >= 1, "row_units: the segment starts (int64)");
        hin.units = row_units.data_ptr<int64_t>();
        hin.n_units = row_units.numel();
        for (int64_t u = 0; u < hin.n_units; ++u)
            TORCH_CHECK(hin.units[u] >= 0 && hin.units[u] < n_time &&
                            (u == 0 ? hin.units[u] == 0 : hin.units[u] > hin.units[u - 1]),
                        "row_units: segment starts increasing from 0 within the series");
        if (row_expo.numel()) {
            TORCH_CHECK(row_expo.device().is_cpu() && row_expo.scalar_type() == torch::kInt64 && row_expo.is_contiguous() &&
                            row_expo.dim() == 2 && row_expo.size(0) == n_vars && row_expo.size(1) == hin.n_units,
                        "row_expo: the powers of two (variables x segments, int64)");
            hin.expo = row_expo.data_ptr<int64_t>();
        }
        if (row_shift.numel()) {
            TORCH_CHECK(row_shift.device().is_cpu() && row_shift.scalar_type() == torch::kFloat64 &&
                            row_shift.is_contiguous() && row_shift.dim() == 3 && row_shift.size(1) == n_vars && row_shift.size(2) == hin.n_units,
                        "row_shift: the shifts (tables x variables x segments, float64)");
            hin.shift = row_shift.data_ptr<double>();
            hin.n_shift = row_shift.size(0);
        }
    }
    // the own lags and tau within the series (and the products below in range): no sample reads before it otherwise
    TORCH_CHECK(tau < n_time && (history == 1 || history_step <= (n_time - 1) / (history - 1)),
                "too few samples for the conditioning set: tau and (history - 1) x history_step must be below the "
                "length of the series");
    TORCH_CHECK(conditions.device().is_cpu() && conditions.dim() == 2 && conditions.is_contiguous() &&
                    conditions.scalar_type() == torch::kFloat64 && conditions.size(1) == n_time,
                "conditions must be a contiguous float64 CPU tensor (conditions x time) with the time length of data");
    TORCH_CHECK(tab.device().is_cpu() && tab.scalar_type() == torch::kInt64 && tab.is_contiguous() && tab.dim() == 2 &&
                    tab.size(1) == kPlanColumns && tab.size(0) >= 1,
                "the chunk table must be a contiguous int64 CPU tensor of ", kPlanColumns, " columns");
    TORCH_CHECK(ts_all.scalar_type() == torch::kInt32 && sg_all.scalar_type() == torch::kInt32 && ts_all.is_contiguous() &&
                    sg_all.is_contiguous() && seg_off.scalar_type() == torch::kInt64 && seg_off.is_contiguous() &&
                    seg_stat.scalar_type() == torch::kInt32 && seg_stat.is_contiguous(),
                "plan index arrays have the wrong dtype or layout");
    TORCH_CHECK(split_mean.numel() == 0 || (split_mean.scalar_type() == torch::kFloat64 && split_mean.dim() == 2 &&
                                            split_mean.size(0) == n_vars && split_mean.is_contiguous() &&
                                            split_sd.sizes() == split_mean.sizes() && split_sd.is_contiguous()),
                "split segment statistics must be float64 (variables x split segments)");
    TORCH_CHECK(chunk_ids.scalar_type() == torch::kInt64 && chunk_ids.is_contiguous() && chunk_ids.numel() >= 1,
                "chunk_ids must be a non-empty int64 tensor");
    TORCH_CHECK(tau >= 1, "tau must be >= 1");
    TORCH_CHECK(history >= 1 && history <= gaussian_te::kMaxHistory, "history must be in [1, ", gaussian_te::kMaxHistory, "]");
    TORCH_CHECK(conditions.size(0) <= gaussian_te::kMaxConditions, "at most ", gaussian_te::kMaxConditions,
                " conditions are supported");
    TORCH_CHECK(history_step >= 1, "history_step must be >= 1");
    TORCH_CHECK(n_lags >= 1 && n_lags <= gaussian_te::kMaxSourceLags, "source_lags must hold 1 to ",
                gaussian_te::kMaxSourceLags, " lags");
    {   // the lag of every source row within the series (the sample times and their int32 copies in range): before
        // any work
        const torch::Tensor lag_check = lags.to(torch::kCPU, torch::kInt64).contiguous();
        const int64_t* lag_value = lag_check.data_ptr<int64_t>();
        for (int64_t i = 0; i < lag_check.numel(); ++i)
            TORCH_CHECK(lag_value[i] >= 0 && lag_value[i] < n_time,
                        "too few samples for the conditioning set: every source lag must be in [0, length of the "
                        "series)");
    }
    TORCH_CHECK(0 <= g0 && g0 <= g1 && g1 <= n_vars, "target range out of bounds");
    if (rows_ptr.numel()) {
        TORCH_CHECK(rows_ptr.is_cuda() && rows_ptr.scalar_type() == torch::kInt64 && rows_ptr.is_contiguous() &&
                        rows_ptr.numel() == n_vars + 1 && rows_idx.scalar_type() == torch::kInt32 &&
                        rows_val.scalar_type() == torch::kFloat64 && rows_idx.is_contiguous() &&
                        rows_val.is_contiguous() && rows_idx.device() == rows_ptr.device() &&
                        rows_val.device() == rows_ptr.device() && rows_ptr.device().index() == device_index,
                    "rows_ptr, rows_idx, rows_val: the CSR of the data by variable (int64 / int32 / float64) on the "
                    "device of the call, or empty tensors (rows staged from the host)");
    }
    auto src_cpu = sources_t.to(torch::kInt64).contiguous();
    TORCH_CHECK(src_cpu.numel() >= 1, "sources must be non-empty");
    for (int64_t i = 0; i < src_cpu.numel(); ++i)
        TORCH_CHECK(src_cpu.data_ptr<int64_t>()[i] >= 0 && src_cpu.data_ptr<int64_t>()[i] < n_vars,
                    "source index out of range");
    TORCH_CHECK(int(history) + 2 * int(conditions.size(0)) <= kMaxConditioning, "conditioning set too large");
    TORCH_CHECK(src_cpu.numel() % n_lags == 0 && lags.numel() == src_cpu.numel() && lags.device().is_cpu(),
                "sources must hold n_lags rows per source block, with one lag per row");
    auto lag_cpu = lags.to(torch::kInt64).contiguous();
    for (int64_t i = 0; i < lag_cpu.numel(); ++i) TORCH_CHECK(lag_cpu.data_ptr<int64_t>()[i] >= 0, "lags must be >= 0");
    // the rows on the device: float64 for float64 data and wherever a power of two or a shift is applied (the float64
    // copies of those values), else float32
    if (!hin.transformed() && !hin.dense_wide)
        return compute_t<float>(data, conditions, ts_all, sg_all, tab, seg_off, seg_stat, split_mean, split_sd, src_cpu,
                                g0, g1, chunk_ids, tau, history, standardize, device_index, gemm_path, source_tile, tile,
                                ozaki_slices, staging_threads, per_chunk, profile, sample_major, history_step, lags,
                                n_lags, staging_piece_bytes, out_flags, product_tile, target_step, rows_ptr, rows_idx,
                                rows_val, hin);
    return compute_t<double>(data, conditions, ts_all, sg_all, tab, seg_off, seg_stat, split_mean, split_sd, src_cpu,
                             g0, g1, chunk_ids, tau, history, standardize, device_index, gemm_path, source_tile, tile,
                             ozaki_slices, staging_threads, per_chunk, profile, sample_major, history_step, lags,
                             n_lags, staging_piece_bytes, out_flags, product_tile, target_step, rows_ptr, rows_idx,
                             rows_val, hin);
}

// ---------------------------------------------------------------- sparse products (snapshot data, history 1)
// For sparse data the cross products of a source y with every target x are sums over the samples where y is not zero:
// out_t[s, g] += y(t) x_g(t) and out_f[s, g] += y(t) x_g(t + lag) over the valid samples t, from two CSR copies of the
// (variables x time) matrix: by variable (sorted columns) and by column (sorted variables), float64 copies of the
// data. One block per source row walks its nonzero columns in increasing order; the terms of one column go to
// distinct targets, and a block barrier separates consecutive columns, so every output element is one chain of
// __fma_rn over the columns in increasing order. The bits depend only on the data and the valid columns, not on the
// thread count, the source tiling or the GPU. Products of float32 data are exact in float64.
__device__ __forceinline__ int64_t sparse_lower_bound(const int32_t* __restrict__ a, int64_t lo, int64_t hi, int key) {
    while (lo < hi) {
        const int64_t m = (lo + hi) >> 1;
        if (__ldg(a + m) < key) lo = m + 1; else hi = m;
    }
    return lo;
}

template <int NT>
__global__ void sparse_rows_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                   const double* __restrict__ gval, const int64_t* __restrict__ tptr,
                                   const int32_t* __restrict__ tidx, const double* __restrict__ tval,
                                   const uint8_t* __restrict__ valid, const int64_t* __restrict__ src, int64_t n,
                                   int lag, double* __restrict__ out_t, double* __restrict__ out_f) {
    const int64_t si = blockIdx.x;
    const int64_t s = src[si];
    double* ot = out_t + si * n;
    double* of = out_f + si * n;
    const int64_t p1 = gptr[s + 1];
    for (int64_t p = gptr[s]; p < p1; ++p) {
        const int t = __ldg(gidx + p);
        if (!__ldg(valid + t)) continue;                       // the same t for every thread of the block
        const double v = __ldg(gval + p);
        const int64_t b1 = tptr[t + 1], e0 = tptr[t + lag], e1 = tptr[t + lag + 1];
        for (int64_t q = tptr[t] + threadIdx.x; q < b1; q += NT) {
            const int32_t g = __ldg(tidx + q);
            ot[g] = __fma_rn(v, __ldg(tval + q), ot[g]);
        }
        for (int64_t q = e0 + threadIdx.x; q < e1; q += NT) {
            const int32_t g = __ldg(tidx + q);
            of[g] = __fma_rn(v, __ldg(tval + q), of[g]);
        }
        __syncthreads();
    }
}

// Sums of every variable over the valid samples t (one thread per variable, columns in increasing order):
// m[v] = (sum x(t), sum x(t)^2, sum x(t + lag), sum x(t + lag)^2, sum x(t + lag) x(t), min, max, nonzeros, varies)
// over the nonzero entries (zeros add nothing to the sums; min and max are those of the nonzero values). varies is 0
// when the variable is constant over all n_time columns, zeros included: no nonzero, or a nonzero in every column with
// one value (the rule of sparse_scale_kernel for one segment of n_time columns), else 1.
__global__ void sparse_moments_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                      const double* __restrict__ gval, const uint8_t* __restrict__ valid, int64_t n,
                                      int lag, int64_t n_time, double* __restrict__ m) {
    const int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= n) return;
    const int64_t p0 = gptr[v], p1 = gptr[v + 1];
    double s0 = 0.0, s1 = 0.0, f0 = 0.0, f1 = 0.0, fp = 0.0, lo = 0.0, hi = 0.0;
    int64_t q = p0;
    for (int64_t p = p0; p < p1; ++p) {
        const int u = gidx[p];
        const double x = gval[p];
        if (p == p0) { lo = x; hi = x; } else { lo = fmin(lo, x); hi = fmax(hi, x); }
        if (valid[u]) { s0 = __dadd_rn(s0, x); s1 = __fma_rn(x, x, s1); }
        const int t = u - lag;                                  // u as the future of sample t
        if (t >= 0 && valid[t]) {
            f0 = __dadd_rn(f0, x);
            f1 = __fma_rn(x, x, f1);
            while (q < p1 && gidx[q] < t) ++q;
            if (q < p1 && gidx[q] == t) fp = __fma_rn(x, gval[q], fp);
        }
    }
    double* o = m + v * 9;
    o[0] = s0; o[1] = s1; o[2] = f0; o[3] = f1; o[4] = fp; o[5] = lo; o[6] = hi; o[7] = double(p1 - p0);
    o[8] = (p1 == p0 || (p1 - p0 == n_time && lo == hi)) ? 0.0 : 1.0;
}

void sparse_rows(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor tptr, torch::Tensor tidx,
                 torch::Tensor tval, torch::Tensor valid, torch::Tensor src, int64_t lag, torch::Tensor out_t,
                 torch::Tensor out_f, int64_t threads) {
    const int64_t ns = src.numel(), n = gptr.numel() - 1;
    TORCH_CHECK(gptr.is_cuda() && gidx.scalar_type() == torch::kInt32 && tidx.scalar_type() == torch::kInt32 &&
                    gval.scalar_type() == torch::kFloat64 && tval.scalar_type() == torch::kFloat64 &&
                    valid.scalar_type() == torch::kUInt8 && src.scalar_type() == torch::kInt64 &&
                    out_t.scalar_type() == torch::kFloat64 && out_f.scalar_type() == torch::kFloat64 &&
                    out_t.numel() == ns * n && out_f.numel() == ns * n && out_t.is_contiguous() &&
                    out_f.is_contiguous() && valid.numel() == tptr.numel() - 1,
                "sparse_rows: CSR int32 / float64 on the device, valid uint8 of the columns, out ns x n float64");
    if (ns == 0) return;
    const c10::cuda::CUDAGuard guard(gptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
#define GTE_SPARSE_ROWS(NT)                                                                                         \
    sparse_rows_kernel<NT><<<unsigned(ns), NT, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),        \
        gval.data_ptr<double>(), tptr.data_ptr<int64_t>(), tidx.data_ptr<int32_t>(), tval.data_ptr<double>(),       \
        valid.data_ptr<uint8_t>(), src.data_ptr<int64_t>(), n, int(lag), out_t.data_ptr<double>(),                  \
        out_f.data_ptr<double>())
    if (threads == 128) GTE_SPARSE_ROWS(128); else if (threads == 512) GTE_SPARSE_ROWS(512); else GTE_SPARSE_ROWS(256);
#undef GTE_SPARSE_ROWS
    GTE_CUDA_CHECK(cudaGetLastError());
}

torch::Tensor sparse_moments(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor valid,
                             int64_t lag) {
    const int64_t n = gptr.numel() - 1;
    TORCH_CHECK(gptr.is_cuda() && gidx.scalar_type() == torch::kInt32 && gval.scalar_type() == torch::kFloat64 &&
                    valid.scalar_type() == torch::kUInt8, "sparse_moments: CSR by variable and valid on the device");
    const c10::cuda::CUDAGuard guard(gptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
    torch::Tensor m = torch::zeros({std::max<int64_t>(n, 1), 9}, gval.options());
    if (n)
        sparse_moments_kernel<<<unsigned((n + 127) / 128), 128, 0, st>>>(
            gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(), gval.data_ptr<double>(), valid.data_ptr<uint8_t>(), n,
            int(lag), valid.numel(), m.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    return m;
}

// ---------------------------------------------------------------- sparse moments of any shape
// The general sparse path (history k, history step d, source lags L_j, conditions, several segments). A sample t is
// valid when its window [t - lead, t + tau] lies in its segment. The target rows of a sample are x(t + alpha_a) with
// the shifts alpha = (tau, 0, -d, .., -(k - 1) d) (the order of the G1 rows), the source rows y(t - L_j).
// Values: the data as they are (one segment: the partial correlation does not change under the affine map of the
// standardization; several unstandardized segments: the dense path pools the raw values too), or, for several
// standardized segments, u = x / sd_s (the scale of the segment s of t, 0 for a constant segment) with the offset
// m_s = mean of u over the segment s, so that z = u - m_s is the standardized value. Zeros stay zeros in u, and the
// sums over the samples of z follow from the sums of u over the nonzeros and per-segment sums (the corrections):
//   sum_t z(t + a) z'(t + b) = sum_t u u' - sum_s [m_s U'_s(b) + m'_s (U_s(a) - |V_s| m_s)],
//   U_s(a) = sum over the valid samples t of segment s of u(t + a), |V_s| = valid samples of segment s.
// Every sum is one chain over the nonzeros in increasing order (then over the segments in increasing order), so the
// bits depend on the data only.

// Cross products of source rows (variable src[i] at t - lag[i]) with every target row x(t + shifts[a]):
// out[(i kv + a) n + g] += y(t - L) x_g(t + alpha_a) over the valid samples t, one block per source row and target
// slice; the terms of one nonzero of the source go to distinct outputs and a block barrier separates consecutive
// nonzeros, so every output element is one chain of __fma_rn over the nonzeros of its source in increasing order
// (with kv = 2, shifts (lag, 0) and lag 0 the chains of sparse_rows_kernel). Target slices (blockIdx.y < n_slices,
// cslice the first entry of each slice in each column of the by-column CSR): each target belongs to one slice, so its
// chain is the same whatever the slices; they only spread one source row over several blocks.
template <int NT>
__global__ void sparse_cross_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                    const double* __restrict__ gval, const int64_t* __restrict__ tptr,
                                    const int32_t* __restrict__ tidx, const double* __restrict__ tval,
                                    const uint8_t* __restrict__ valid, int64_t n_time, const int64_t* __restrict__ src,
                                    const int32_t* __restrict__ lag, const int32_t* __restrict__ shifts, int kv,
                                    int64_t n, double* __restrict__ out, const int64_t* __restrict__ cslice = nullptr,
                                    int n_slices = 1) {
    const int64_t si = blockIdx.x, ks = blockIdx.y;
    const int64_t y = src[si];
    const int64_t L = lag[si];
    double* o = out + si * kv * n;
    const int64_t p1 = gptr[y + 1];
    for (int64_t p = gptr[y]; p < p1; ++p) {
        const int64_t t = int64_t(__ldg(gidx + p)) + L;
        if (t >= n_time || !__ldg(valid + t)) continue;        // the same t for every thread of the block
        const double v = __ldg(gval + p);
        for (int a = 0; a < kv; ++a) {
            const int64_t c = t + shifts[a];
            double* oa = o + int64_t(a) * n;
            const int64_t q0 = cslice ? cslice[c * (n_slices + 1) + ks] : tptr[c];
            const int64_t q1 = cslice ? cslice[c * (n_slices + 1) + ks + 1] : tptr[c + 1];
            for (int64_t q = q0 + threadIdx.x; q < q1; q += NT) {
                const int32_t g = __ldg(tidx + q);
                oa[g] = __fma_rn(v, __ldg(tval + q), oa[g]);
            }
        }
        __syncthreads();
    }
}

// Shared memory of a block of sparse_cross_shared_kernel: its outputs (kv x width float64) and the entries of a batch
// of NT nonzeros (value, first entry in each of the kv target columns, running term counts, the list of the nonzeros
// with terms, the counts of the warps).
__host__ __device__ inline int64_t sparse_cross_shared_size(int64_t kv, int64_t width, int64_t nt) {
    return 8 * (kv * width + nt + nt * kv) + 4 * (nt * (kv + 1) + nt + nt / 32 + 1);
}

// sparse_cross_kernel with the outputs of a block in shared memory: a block (source row, target slice of
// width = ceil(n / n_slices) targets) loads its kv x width outputs, adds the terms of the nonzeros of its source in
// increasing order (a block barrier between two nonzeros) and stores them, so every output is the same chain of
// __fma_rn as in sparse_cross_kernel. The nonzeros go in batches of NT: thread b reads nonzero b of the batch (its
// sample, value and slice bounds in the kv target columns), the nonzeros with terms in the slice are listed in order,
// and the threads take the terms of a nonzero in turn; each thread loads the target value of its first term of the
// next nonzero before it adds those of the current one (global loads only, the outputs are not read ahead).
template <int NT>
__global__ void __launch_bounds__(NT) sparse_cross_shared_kernel(
        const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx, const double* __restrict__ gval,
        const int32_t* __restrict__ tidx, const double* __restrict__ tval, const uint8_t* __restrict__ valid,
        int64_t n_time, const int64_t* __restrict__ src, const int32_t* __restrict__ lag,
        const int32_t* __restrict__ shifts, int kv, int64_t n, double* __restrict__ out,
        const int64_t* __restrict__ cslice, int n_slices) {
    extern __shared__ __align__(16) unsigned char sc_smem[];
    const int64_t width = (n + n_slices - 1) / n_slices;
    const int64_t si = blockIdx.x, ks = blockIdx.y;
    const int64_t g0 = ks * width;
    const int64_t w = (g0 + width < n ? g0 + width : n) - g0;
    if (w <= 0) return;                                          // an empty last slice (the same for the block)
    double* so = reinterpret_cast<double*>(sc_smem);             // outputs: so[a width + g - g0]
    double* mv = so + kv * width;                                // value of nonzero b
    int64_t* mq = reinterpret_cast<int64_t*>(mv + NT);           // first entry of nonzero b in column a: mq[b kv + a]
    int* mc = reinterpret_cast<int*>(mq + NT * kv);              // terms of nonzero b before column a: mc[b (kv+1) + a]
    int* ml = mc + NT * (kv + 1);                                // the nonzeros with terms, in order
    int* wc = ml + NT;                                           // offsets of the warps in ml, total at NT / 32
    double* o = out + si * kv * n + g0;
    for (int64_t i = threadIdx.x; i < kv * w; i += NT) {
        const int64_t a = i / w, j = i - a * w;
        so[a * width + j] = o[a * n + j];
    }
    const int64_t y = src[si], L = lag[si];
    const int64_t pend = gptr[y + 1];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int64_t pb = gptr[y]; pb < pend; pb += NT) {
        __syncthreads();                    // the outputs are loaded, the terms of the previous batch are added
        const int b = threadIdx.x;
        int total = 0;
        if (pb + b < pend) {
            const int64_t t = int64_t(__ldg(gidx + pb + b)) + L;
            if (t < n_time && __ldg(valid + t)) {
                mv[b] = __ldg(gval + pb + b);
                for (int a = 0; a < kv; ++a) {
                    const int64_t c = t + shifts[a];
                    const int64_t q0 = __ldg(cslice + c * (n_slices + 1) + ks);
                    const int64_t q1 = __ldg(cslice + c * (n_slices + 1) + ks + 1);
                    mq[b * kv + a] = q0;
                    mc[b * (kv + 1) + a] = total;
                    total += int(q1 - q0);
                }
                mc[b * (kv + 1) + kv] = total;
            }
        }
        const unsigned ball = __ballot_sync(0xffffffffu, total > 0);
        if (lane == 0) wc[wid] = __popc(ball);
        __syncthreads();
        if (threadIdx.x == 0) {
            int s = 0;
            for (int k = 0; k < NT / 32; ++k) {
                const int cnt = wc[k];
                wc[k] = s;
                s += cnt;
            }
            wc[NT / 32] = s;
        }
        __syncthreads();
        if (total > 0) ml[wc[wid] + __popc(ball & ((1u << lane) - 1u))] = b;
        const int nl = wc[NT / 32];
        __syncthreads();
        // term i of nonzero b: column a with mc[b (kv+1) + a] <= i < mc[b (kv+1) + a + 1], entry mq + i - mc
        int a_next = 0;
        int32_t g_next = 0;
        double x_next = 0.0;
        bool h_next = false;
        if (nl > 0) {
            const int bn = ml[0];
            if (int(threadIdx.x) < mc[bn * (kv + 1) + kv]) {
                while (int(threadIdx.x) >= mc[bn * (kv + 1) + a_next + 1]) ++a_next;
                const int64_t q = mq[bn * kv + a_next] + threadIdx.x - mc[bn * (kv + 1) + a_next];
                g_next = __ldg(tidx + q);
                x_next = __ldg(tval + q);
                h_next = true;
            }
        }
        for (int e = 0; e < nl; ++e) {
            const int bc = ml[e];
            const int tot = mc[bc * (kv + 1) + kv];
            const double v = mv[bc];
            const int a_cur = a_next;
            const int32_t g_cur = g_next;
            const double x_cur = x_next;
            const bool h_cur = h_next;
            h_next = false;
            if (e + 1 < nl) {
                const int bn = ml[e + 1];
                if (int(threadIdx.x) < mc[bn * (kv + 1) + kv]) {
                    a_next = 0;
                    while (int(threadIdx.x) >= mc[bn * (kv + 1) + a_next + 1]) ++a_next;
                    const int64_t q = mq[bn * kv + a_next] + threadIdx.x - mc[bn * (kv + 1) + a_next];
                    g_next = __ldg(tidx + q);
                    x_next = __ldg(tval + q);
                    h_next = true;
                }
            }
            if (h_cur) {
                double* s = so + a_cur * width + (int64_t(g_cur) - g0);
                *s = __fma_rn(v, x_cur, *s);
            }
            int a = 0;
            for (int i = threadIdx.x + NT; i < tot; i += NT) {
                while (i >= mc[bc * (kv + 1) + a + 1]) ++a;
                const int64_t q = mq[bc * kv + a] + i - mc[bc * (kv + 1) + a];
                double* s = so + a * width + (int64_t(__ldg(tidx + q)) - g0);
                *s = __fma_rn(v, __ldg(tval + q), *s);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < kv * w; i += NT) {
        const int64_t a = i / w, j = i - a * w;
        o[a * n + j] = so[a * width + j];
    }
}

// The segment corrections of the cross products (several standardized segments): for every source row (y, L) and
// every segment s where y has nonzeros (increasing), out[(i kv + a) n + g] -= m_ys U_gs(alpha_a) + m_gs (U_ys(-L) -
// |V_s| m_ys) for the variables g with nonzeros in s. act: the active (variable, segment) entries by variable
// (aptr, aseg, aval) and by segment (sptr, svar, sval); an entry holds W = 1 + kv + l values: m, U(alpha_a) for each
// target shift, U(-L_j) for each source lag.
template <int NT>
__global__ void sparse_correct_kernel(const int64_t* __restrict__ aptr, const int32_t* __restrict__ aseg,
                                      const double* __restrict__ aval, const int64_t* __restrict__ sptr,
                                      const int32_t* __restrict__ svar, const double* __restrict__ sval,
                                      const double* __restrict__ seg_valid, const int64_t* __restrict__ src,
                                      const int32_t* __restrict__ lag_j, int kv, int W, int64_t n,
                                      double* __restrict__ out) {
    const int64_t si = blockIdx.x;
    const int64_t y = src[si];
    const int j = lag_j[si];
    double* o = out + si * kv * n;
    for (int64_t e = aptr[y]; e < aptr[y + 1]; ++e) {
        const int64_t s = aseg[e];
        const double my = aval[e * W], uy = aval[e * W + 1 + kv + j];
        const double w2 = __fma_rn(-seg_valid[s], my, uy);
        for (int64_t q = sptr[s] + threadIdx.x; q < sptr[s + 1]; q += NT) {
            const int32_t g = __ldg(svar + q);
            const double* sv = sval + q * W;
            const double mg = sv[0];
            for (int a = 0; a < kv; ++a) {
                double* oa = o + int64_t(a) * n + g;
                double v = __fma_rn(-my, sv[1 + a], *oa);
                *oa = __fma_rn(-w2, mg, v);
            }
        }
        __syncthreads();
    }
}

// Scale of each (variable, segment) for several standardized segments: one thread per variable walks its nonzeros
// segment by segment, takes the mean (sum over the nonzeros / segment length) and the population sd (two passes:
// the nonzeros, then the zeros as (length - nonzeros) mean^2) and replaces each value x by x / sd (0 for a constant
// segment: every value the same, zeros included, or a variance of 0, the rule of gaussian_te::segment_sd).
__global__ void sparse_scale_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                    double* __restrict__ gval, int64_t n, const int64_t* __restrict__ seg_bounds) {
    const int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= n) return;
    const int64_t p1 = gptr[v + 1];
    int64_t s = 0;
    for (int64_t p = gptr[v]; p < p1;) {
        const int64_t col = gidx[p];
        while (seg_bounds[s + 1] <= col) ++s;
        const int64_t b = seg_bounds[s + 1], len = b - seg_bounds[s];
        int64_t e = p;
        double sum = 0.0, lo = gval[p], hi = gval[p];
        for (; e < p1 && gidx[e] < b; ++e) {
            sum = __dadd_rn(sum, gval[e]);
            lo = fmin(lo, gval[e]);
            hi = fmax(hi, gval[e]);
        }
        const double mu = __ddiv_rn(sum, double(len));
        double q = 0.0;
        for (int64_t k = p; k < e; ++k) {
            const double d = __dsub_rn(gval[k], mu);
            q = __dadd_rn(q, __dmul_rn(d, d));
        }
        q = __dadd_rn(q, __dmul_rn(double(len - (e - p)), __dmul_rn(mu, mu)));
        const double var = __ddiv_rn(q, double(len));
        const bool constant = (e - p == len && lo == hi) || !(q > 0.0);
        const double sd = constant ? 0.0 : __dsqrt_rn(var);
        for (int64_t k = p; k < e; ++k) gval[k] = sd > 0.0 ? __ddiv_rn(gval[k], sd) : 0.0;
        p = e;
    }
}

// Sums of each variable over the valid samples, one thread per (variable, quantity). A quantity (kind, s1, s2, b):
//   kind 0: sum_t u(t + s1);  kind 1: sum_t u(t + s1) u(t + s2);  kind 2: sum_t u(t + s1) cb_b(t)
// (cb_b(t): condition value b of sample t, cb rows of n_time values). With correct (several standardized
// segments) the sum of z = u - m_s follows from the corrections of each segment s with nonzeros:
//   kind 0: - |V_s| m_s;  kind 1: - [m_s U_s(s1) + m_s U_s(s2) - |V_s| m_s^2];  kind 2: - m_s CB_s(b),
// CB_s(b) = sum of cb_b over the valid samples of s. Out: n x nq.
__global__ void sparse_var_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                  const double* __restrict__ gval, const uint8_t* __restrict__ valid, int64_t n_time,
                                  int64_t n, const int32_t* __restrict__ quant, int nq, const double* __restrict__ cb,
                                  const int64_t* __restrict__ seg_bounds, const double* __restrict__ seg_valid,
                                  const double* __restrict__ cb_seg, int mc, bool correct, double* __restrict__ out) {
    const int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (v >= n) return;
    const int kind = quant[4 * k], s1 = quant[4 * k + 1], s2 = quant[4 * k + 2], b = quant[4 * k + 3];
    const int64_t p0 = gptr[v], p1 = gptr[v + 1];
    double raw = 0.0, corr = 0.0;
    double seg_sum = 0.0, u1 = 0.0, u2 = 0.0;
    int64_t s = -1, q2 = p0;
    auto close_segment = [&]() {
        if (s < 0) return;
        const double ms = __ddiv_rn(seg_sum, double(seg_bounds[s + 1] - seg_bounds[s]));
        const double vs = seg_valid[s];
        if (kind == 0) {
            corr = __fma_rn(vs, ms, corr);
        } else if (kind == 1) {
            corr = __fma_rn(ms, u1, corr);
            corr = __fma_rn(ms, u2, corr);
            corr = __fma_rn(-vs * ms, ms, corr);
        } else {
            corr = __fma_rn(ms, cb_seg[s * mc + b], corr);
        }
    };
    for (int64_t p = p0; p < p1; ++p) {
        const int64_t col = gidx[p];
        const double u = gval[p];
        if (correct) {
            if (s < 0 || col >= seg_bounds[s + 1]) {
                close_segment();
                if (s < 0) s = 0;
                while (seg_bounds[s + 1] <= col) ++s;
                seg_sum = 0.0;
                u1 = 0.0;
                u2 = 0.0;
            }
            seg_sum = __dadd_rn(seg_sum, u);
        }
        const int64_t t = col - s1;
        if (t >= 0 && t < n_time && valid[t]) {
            if (kind == 0) {
                raw = __dadd_rn(raw, u);
            } else if (kind == 1) {
                const int64_t c2 = t + s2;
                while (q2 < p1 && gidx[q2] < c2) ++q2;
                if (q2 < p1 && gidx[q2] == c2) raw = __fma_rn(u, gval[q2], raw);
            } else {
                raw = __fma_rn(u, cb[int64_t(b) * n_time + t], raw);
            }
            if (correct) u1 = __dadd_rn(u1, u);
        }
        if (correct && kind == 1) {
            const int64_t t2 = col - s2;
            if (t2 >= 0 && t2 < n_time && valid[t2]) u2 = __dadd_rn(u2, u);
        }
    }
    if (correct) close_segment();
    out[v * nq + k] = correct ? __dsub_rn(raw, corr) : raw;
}

// Active (variable, segment) entries of several standardized segments: one thread per variable; count (vals null)
// or fill the entries of its segments with nonzeros (increasing): segment id, m_s, U_s(shift) for each shift (the
// target shifts, then -L_j for each source lag).
__global__ void sparse_activity_kernel(const int64_t* __restrict__ gptr, const int32_t* __restrict__ gidx,
                                       const double* __restrict__ gval, const uint8_t* __restrict__ valid,
                                       int64_t n_time, int64_t n, const int64_t* __restrict__ seg_bounds,
                                       const int32_t* __restrict__ shifts, int n_shifts,
                                       const int64_t* __restrict__ aptr, int64_t* __restrict__ count,
                                       int32_t* __restrict__ aseg, double* __restrict__ aval) {
    const int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= n) return;
    const int W = 1 + n_shifts;
    const int64_t p1 = gptr[v + 1];
    int64_t s = 0, e = aval ? aptr[v] : 0, cnt = 0;
    for (int64_t p = gptr[v]; p < p1;) {
        while (seg_bounds[s + 1] <= gidx[p]) ++s;
        const int64_t b = seg_bounds[s + 1];
        int64_t q = p;
        if (aval) {
            double sum = 0.0;
            double* ev = aval + e * W;
            for (int a = 0; a < n_shifts; ++a) ev[1 + a] = 0.0;
            for (; q < p1 && gidx[q] < b; ++q) {
                const double u = gval[q];
                sum = __dadd_rn(sum, u);
                for (int a = 0; a < n_shifts; ++a) {
                    const int64_t t = int64_t(gidx[q]) - shifts[a];
                    if (t >= 0 && t < n_time && valid[t]) ev[1 + a] = __dadd_rn(ev[1 + a], u);
                }
            }
            ev[0] = __ddiv_rn(sum, double(b - seg_bounds[s]));
            aseg[e] = int32_t(s);
            ++e;
        } else {
            while (q < p1 && gidx[q] < b) ++q;
            ++cnt;
        }
        p = q;
    }
    if (!aval) count[v] = cnt;
}

// Condition statistics over the valid samples (fixed order, one thread per value): sums of the mc condition values,
// their products (mc x mc) and the sums of each value over the valid samples of each segment (n_seg x mc).
__global__ void sparse_condition_kernel(const double* __restrict__ cb, int mc, int64_t n_time,
                                        const uint8_t* __restrict__ valid, const int64_t* __restrict__ seg_bounds,
                                        int64_t n_seg, double* __restrict__ csum, double* __restrict__ cprod,
                                        double* __restrict__ cseg) {
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < mc) {
        double acc = 0.0;
        for (int64_t t = 0; t < n_time; ++t)
            if (valid[t]) acc = __dadd_rn(acc, cb[id * n_time + t]);
        csum[id] = acc;
    } else if (id < mc + mc * mc) {
        const int64_t a = (id - mc) / mc, b2 = (id - mc) % mc;
        double acc = 0.0;
        for (int64_t t = 0; t < n_time; ++t)
            if (valid[t]) acc = __fma_rn(cb[a * n_time + t], cb[b2 * n_time + t], acc);
        cprod[a * mc + b2] = acc;
    } else if (id < mc + mc * mc + n_seg * mc) {
        const int64_t r = id - mc - mc * mc, sg = r / mc, b2 = r % mc;
        double acc = 0.0;
        for (int64_t t = seg_bounds[sg]; t < seg_bounds[sg + 1]; ++t)
            if (valid[t]) acc = __dadd_rn(acc, cb[b2 * n_time + t]);
        cseg[sg * mc + b2] = acc;
    }
}

// The raw moments of a source group in the layout of AccLayout (all targets [0, n), g0 = 0): G1 from the cross
// products (rows x kv x n), target sums from tq (n x (kv + kp + kv mc)), source sums from sq (n x l x (2 + mc)) of
// each source row's variable and lag, the lag products of each source block from lg (n x l (l + 1) / 2), condition
// sums and products (fused for mc <= 2, else G2 / CCr as the GEMM path of compute).
__global__ void sparse_fill_kernel(const double* __restrict__ cross, const double* __restrict__ tq,
                                   const double* __restrict__ sq, const double* __restrict__ lg,
                                   const double* __restrict__ csum, const double* __restrict__ cprod,
                                   const int64_t* __restrict__ src, const int32_t* __restrict__ lag_j, int64_t ns,
                                   int64_t n, int k, int mc, int l, bool fused, int64_t tile, G1Layout g1l,
                                   int64_t off_g2, int64_t off_cc, int64_t off_t, int64_t off_s, int64_t off_c,
                                   int64_t off_q, double* __restrict__ acc) {
    const int kv = k + 1, kp = kv * (kv + 1) / 2, mcf = fused ? mc : 0;
    const int nqt = kv + kp + kv * mc, nqs = 2 + mc, nql = l * (l + 1) / 2;
    const int nvt = kv + kp + kv * mcf, nvs = 2 + mcf;
    const int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_cross = ns * kv * n;
    if (id < n_cross) {
        const int64_t i = id / (kv * n), a = (id / n) % kv, g = id % n;
        acc[g1l.at(i, tile_tp_row(a, g, n, tile), g / tile)] = cross[id];
        return;
    }
    int64_t r = id - n_cross;
    if (r < n) {                                           // target sums of variable r
        const double* q = tq + r * nqt;
        double* t = acc + off_t + r * nvt;
        for (int x = 0; x < kv + kp; ++x) t[x] = q[x];
        for (int a = 0; a < kv; ++a)
            for (int b = 0; b < mc; ++b) {
                if (fused)
                    t[kv + kp + a * mc + b] = q[kv + kp + a * mc + b];
                else                                       // G2 target row ns + kv (r / tile) tile + tile_tp_row
                    acc[off_g2 + (ns + kv * (r / tile * tile) + tile_tp_row(a, r, n, tile)) * mc + b] =
                        q[kv + kp + a * mc + b];
            }
        return;
    }
    r -= n;
    if (r < ns) {                                          // source row r: variable src[r] at lag index lag_j[r]
        const double* q = sq + (src[r] * l + lag_j[r]) * nqs;
        double* t = acc + off_s + r * nvs;
        t[0] = q[0];
        t[1] = q[1];
        for (int b = 0; b < mc; ++b) {
            if (fused)
                t[2 + b] = q[2 + b];
            else
                acc[off_g2 + r * mc + b] = q[2 + b];
        }
        if (l > 1 && lag_j[r] == 0)                        // the first row of a source block: its lag products
            for (int x = 0; x < nql; ++x) acc[off_q + (r / l) * nql + x] = lg[src[r] * nql + x];
        return;
    }
    r -= ns;
    if (r == 0) {                                          // condition sums and products
        for (int a = 0; a < mc; ++a) acc[off_c + a] = csum[a];
        if (fused) {
            int x = mc;
            for (int a = 0; a < mc; ++a)
                for (int b = a; b < mc; ++b) acc[off_c + x++] = cprod[a * mc + b];
        } else {
            for (int a = 0; a < mc * mc; ++a) acc[off_cc + a] = cprod[a];
        }
    }
}

// CSR of a (rows x cols) host matrix by row (columns increasing within a row), float64 values and int32 column
// indices, built by host threads in two passes over the data (the nonzeros of each row, then the entries and the
// nonzeros of each column). The matrix is the (variables x time) data, or its (time x variables) transpose when
// sample_major (the CSR then holds the samples by row). Besides the CSR it returns the nonzeros of each column and
// the work of the sparse rule for each variable v: the multiply-adds of its cross products,
//   W(v) = sum over its lags L_j and its nonzero samples p with p + L_j valid of sum over the target shifts alpha_a
//          of the nonzeros of sample p + L_j + alpha_a,
// and, with segment starts (several standardized segments), A(v) = sum over the segments where v has nonzeros of the
// number of variables with nonzeros in that segment (the work of the segment corrections). A nonzero is a value that
// does not compare equal to 0 (as the device build: NaN counts, -0 does not). The values are the input values widened
// to float64. The CSR tensors are page-locked (the caching host allocator of PyTorch), so that every device copies
// them at the full link rate.
template <typename T>
void csr_host_t(const T* x, int64_t rows, int64_t cols, bool sample_major, const uint8_t* valid,
                const std::vector<int64_t>& shifts, const std::vector<int64_t>& lags,
                const std::vector<int64_t>& seg_starts, int64_t nt, torch::Tensor& ptr, torch::Tensor& idx,
                torch::Tensor& val, torch::Tensor& other, torch::Tensor& work, torch::Tensor& act_work,
                bool transpose, torch::Tensor& t_idx, torch::Tensor& t_val, int64_t& special) {
    const int64_t n_time = sample_major ? rows : cols, n_vars = sample_major ? cols : rows;
    const int64_t n_seg = int64_t(seg_starts.size());
    nt = std::max<int64_t>(1, std::min<int64_t>(nt, rows));
    auto par = [nt](const std::function<void(int64_t)>& f) {
        std::vector<std::thread> pool;
        const tenex_threads::JoinOnExit joined_pool(pool);
        for (int64_t t = 1; t < nt; ++t) tenex_threads::start(pool, f, t);
        f(0);
        tenex_threads::join_all(pool);
    };
    auto pin = [](torch::ScalarType st) { return torch::TensorOptions().dtype(st).pinned_memory(true); };
    ptr = torch::empty({rows + 1}, pin(torch::kInt64));
    int64_t* pp = ptr.data_ptr<int64_t>();
    pp[0] = 0;
    // pass 1: nonzeros of each row, and the values that a CSR does not give back bit for bit when the zeros are
    // filled in (NaN, infinities and -0.0, by their bit patterns)
    using Bits = typename std::conditional<sizeof(T) == 4, uint32_t, uint64_t>::type;
    constexpr Bits kExp = sizeof(T) == 4 ? Bits(0x7f800000u) : Bits(0x7ff0000000000000ull);
    constexpr Bits kNegZero = sizeof(T) == 4 ? Bits(0x80000000u) : Bits(0x8000000000000000ull);
    std::vector<int64_t> special_part(static_cast<size_t>(nt), 0);
    par([&](int64_t t) {
        int64_t sp = 0;
        for (int64_t r = rows * t / nt; r < rows * (t + 1) / nt; ++r) {
            const T* v = x + r * cols;
            const Bits* u = reinterpret_cast<const Bits*>(v);
            int64_t c = 0;
            for (int64_t j = 0; j < cols; ++j) {
                c += v[j] != T(0);
                sp += int64_t(((u[j] & kExp) == kExp) | (u[j] == kNegZero));
            }
            pp[r + 1] = c;
        }
        special_part[size_t(t)] = sp;
    });
    special = 0;
    for (const int64_t sp : special_part) special += sp;
    for (int64_t r = 0; r < rows; ++r) pp[r + 1] += pp[r];
    const int64_t nnz = pp[rows];
    TORCH_CHECK(nnz < (int64_t(1) << 31) - 1, "too many nonzero values for the sparse path");
    idx = torch::empty({std::max<int64_t>(nnz, 1)}, pin(torch::kInt32));
    val = torch::empty({std::max<int64_t>(nnz, 1)}, pin(torch::kFloat64));
    int32_t* ip = idx.data_ptr<int32_t>();
    double* vp = val.data_ptr<double>();
    // the work of a nonzero at sample p (from the nonzeros of every sample)
    std::vector<int64_t> wsamp(size_t(n_time), 0);
    int64_t* const wsp = wsamp.data();
    auto sample_work = [&](const int64_t* per_sample) {
        for (int64_t p = 0; p < n_time; ++p) {
            int64_t w = 0;
            for (const int64_t L : lags) {
                const int64_t t = p + L;
                if (t >= n_time || !valid[t]) continue;
                for (const int64_t a : shifts) w += per_sample[t + a];
            }
            wsp[p] = w;
        }
    };
    if (sample_major) {
        std::vector<int64_t> rc(static_cast<size_t>(rows), 0);
        int64_t* const rcp = rc.data();
        for (int64_t r = 0; r < rows; ++r) rcp[r] = pp[r + 1] - pp[r];
        sample_work(rcp);
    }
    std::vector<int64_t> col_part(size_t(nt * cols), 0), work_part(size_t(sample_major ? nt * n_vars : 0), 0);
    int64_t* const col_base = col_part.data();
    int64_t* const work_base = work_part.data();
    const int64_t* const ws = wsamp.data();
    par([&](int64_t t) {                                        // pass 2: entries and the nonzeros of each column
        int64_t* cc = col_base + t * cols;
        int64_t* wpart = sample_major ? work_base + t * n_vars : nullptr;
        for (int64_t r = rows * t / nt; r < rows * (t + 1) / nt; ++r) {
            const T* v = x + r * cols;
            int64_t q = pp[r];
            const int64_t w = sample_major ? ws[r] : 0;
            for (int64_t j = 0; j < cols; ++j)
                if (v[j] != T(0)) {
                    ip[q] = int32_t(j);
                    vp[q] = double(v[j]);
                    ++q;
                    ++cc[j];
                    if (sample_major) wpart[j] += w;
                }
        }
    });
    other = torch::empty({cols}, torch::kInt64);
    work = torch::empty({n_vars}, torch::kInt64);
    int64_t* oc = other.data_ptr<int64_t>();
    int64_t* wp = work.data_ptr<int64_t>();
    par([&](int64_t t) {
        for (int64_t j = cols * t / nt; j < cols * (t + 1) / nt; ++j) {
            int64_t s = 0;
            for (int64_t p = 0; p < nt; ++p) s += col_base[p * cols + j];
            oc[j] = s;
        }
        if (sample_major)
            for (int64_t j = n_vars * t / nt; j < n_vars * (t + 1) / nt; ++j) {
                int64_t s = 0;
                for (int64_t p = 0; p < nt; ++p) s += work_base[p * n_vars + j];
                wp[j] = s;
            }
    });
    if (transpose) {                                            // the CSR by column (rows increasing in each)
        t_idx = torch::empty({std::max<int64_t>(nnz, 1)}, pin(torch::kInt32));
        t_val = torch::empty({std::max<int64_t>(nnz, 1)}, pin(torch::kFloat64));
        int32_t* tip = t_idx.data_ptr<int32_t>();
        double* tvp = t_val.data_ptr<double>();
        par([&](int64_t t) {
            std::vector<int64_t> off_v(size_t(cols), 0);
            int64_t* off = off_v.data();
            int64_t base = 0;
            for (int64_t j = 0; j < cols; ++j) {                // column j starts after the earlier columns, and
                int64_t before = 0;                             // after the entries of the earlier threads
                for (int64_t q = 0; q < t; ++q) before += col_base[q * cols + j];
                off[j] = base + before;
                base += oc[j];
            }
            for (int64_t r = rows * t / nt; r < rows * (t + 1) / nt; ++r)
                for (int64_t q = pp[r]; q < pp[r + 1]; ++q) {
                    const int64_t pos = off[ip[q]]++;
                    tip[pos] = int32_t(r);
                    tvp[pos] = vp[q];
                }
        });
    }
    if (!sample_major) {
        sample_work(oc);
        par([&](int64_t t) {                                    // pass 3 (over the entries): the work of each row
            for (int64_t r = rows * t / nt; r < rows * (t + 1) / nt; ++r) {
                int64_t w = 0;
                for (int64_t q = pp[r]; q < pp[r + 1]; ++q) w += ws[ip[q]];
                wp[r] = w;
            }
        });
    }
    act_work = torch::zeros({n_seg > 1 ? n_vars : 0}, torch::kInt64);
    if (n_seg <= 1) return;
    // segment activity: the variables with nonzeros in each segment, then A(v)
    std::vector<int64_t> seg_count_v(size_t(n_seg), 0), bounds_v(seg_starts);
    bounds_v.push_back(n_time);
    int64_t* const seg_count = seg_count_v.data();
    const int64_t* const bounds = bounds_v.data();
    int64_t* aw = act_work.data_ptr<int64_t>();
    if (!sample_major) {
        std::vector<int64_t> seg_part(size_t(nt * n_seg), 0);
        int64_t* const sp = seg_part.data();
        auto walk = [&](int64_t r, const std::function<void(int64_t)>& on_segment) {
            int64_t s = -1;
            for (int64_t q = pp[r]; q < pp[r + 1]; ++q) {
                if (s >= 0 && ip[q] < bounds[s + 1]) continue;
                while (bounds[s + 1] <= ip[q]) ++s;
                on_segment(s);
            }
        };
        par([&](int64_t t) {
            for (int64_t r = rows * t / nt; r < rows * (t + 1) / nt; ++r)
                walk(r, [&](int64_t s) { ++sp[t * n_seg + s]; });
        });
        for (int64_t s = 0; s < n_seg; ++s)
            for (int64_t t = 0; t < nt; ++t) seg_count[s] += sp[t * n_seg + s];
        par([&](int64_t t) {
            for (int64_t r = rows * t / nt; r < rows * (t + 1) / nt; ++r) {
                int64_t a = 0;
                walk(r, [&](int64_t s) { a += seg_count[s]; });
                aw[r] = a;
            }
        });
        return;
    }
    // sample-major: each thread owns whole segments (rows bounds[s] .. bounds[s + 1])
    const int64_t ns_t = std::min<int64_t>(nt, n_seg);
    std::vector<int64_t> marks_v(size_t(ns_t * n_vars)), aparts_v(size_t(ns_t * n_vars), 0);
    int64_t* const marks = marks_v.data();
    int64_t* const aparts = aparts_v.data();
    auto seg_pass = [&](int64_t t, bool second) {
        int64_t* mk = marks + t * n_vars;
        std::fill(mk, mk + n_vars, int64_t(-1));
        for (int64_t s = n_seg * t / ns_t; s < n_seg * (t + 1) / ns_t; ++s)
            for (int64_t r = bounds[s]; r < bounds[s + 1]; ++r)
                for (int64_t q = pp[r]; q < pp[r + 1]; ++q) {
                    const int64_t v = ip[q];
                    if (mk[v] == s) continue;
                    mk[v] = s;
                    if (second)
                        aparts[t * n_vars + v] += seg_count[s];
                    else
                        ++seg_count[s];
                }
    };
    std::vector<std::thread> pool;
    const tenex_threads::JoinOnExit joined_pool(pool);
    for (int64_t t = 0; t < ns_t; ++t) tenex_threads::start(pool, seg_pass, t, false);
    tenex_threads::join_all(pool);
    pool.clear();
    for (int64_t t = 0; t < ns_t; ++t) tenex_threads::start(pool, seg_pass, t, true);
    tenex_threads::join_all(pool);
    for (int64_t v = 0; v < n_vars; ++v) {
        int64_t a = 0;
        for (int64_t t = 0; t < ns_t; ++t) a += aparts[t * n_vars + v];
        aw[v] = a;
    }
}

// Host CSR of the data for the sparse path (see csr_host_t): (ptr, idx, val, other_count, work, act_work, t_idx,
// t_val, special), special: the count of NaN, infinite and -0.0 values (0: the CSR gives the data back bit for bit).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, int64_t> csr_host(torch::Tensor data, torch::Tensor valid, torch::Tensor shifts, torch::Tensor lags,
                                   bool sample_major, int64_t threads, torch::Tensor seg_starts, bool transpose) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                    (data.scalar_type() == torch::kFloat32 || data.scalar_type() == torch::kFloat64),
                "csr_host: data must be a contiguous 2-D float32 or float64 CPU tensor");
    const int64_t rows = data.size(0), cols = data.size(1), n_time = sample_major ? rows : cols;
    TORCH_CHECK(valid.device().is_cpu() && valid.scalar_type() == torch::kUInt8 && valid.is_contiguous() &&
                    valid.numel() == n_time, "csr_host: valid must be a uint8 CPU vector of the samples");
    TORCH_CHECK(cols < (int64_t(1) << 31) - 1, "csr_host: too many columns");
    auto vec = [](const torch::Tensor& t) {
        auto c = t.to(torch::kInt64).contiguous();
        return std::vector<int64_t>(c.data_ptr<int64_t>(), c.data_ptr<int64_t>() + c.numel());
    };
    const auto sh = vec(shifts), lg = vec(lags), sg = vec(seg_starts);
    for (const int64_t L : lg) TORCH_CHECK(L >= 0 && L < n_time, "csr_host: source lags must be in [0, n_time)");
    for (size_t i = 0; i < sg.size(); ++i)
        TORCH_CHECK(sg[i] >= 0 && sg[i] < n_time && (i == 0 ? sg[i] == 0 : sg[i] > sg[i - 1]),
                    "csr_host: segment starts must increase from 0");
    torch::Tensor ptr, idx, val, other, work, act_work, t_idx, t_val;
    int64_t special = 0;
    if (data.scalar_type() == torch::kFloat32)
        csr_host_t(data.data_ptr<float>(), rows, cols, sample_major, valid.data_ptr<uint8_t>(), sh, lg, sg, threads,
                   ptr, idx, val, other, work, act_work, transpose, t_idx, t_val, special);
    else
        csr_host_t(data.data_ptr<double>(), rows, cols, sample_major, valid.data_ptr<uint8_t>(), sh, lg, sg, threads,
                   ptr, idx, val, other, work, act_work, transpose, t_idx, t_val, special);
    if (!transpose) t_idx = t_val = torch::empty({0}, torch::kFloat64);
    return {ptr, idx, val, other, work, act_work, t_idx, t_val, special};
}

void sparse_check_csr(const torch::Tensor& ptr, const torch::Tensor& idx, const torch::Tensor& val, const char* what) {
    TORCH_CHECK(ptr.is_cuda() && ptr.scalar_type() == torch::kInt64 && idx.scalar_type() == torch::kInt32 &&
                    val.scalar_type() == torch::kFloat64 && idx.device() == ptr.device() &&
                    val.device() == ptr.device() && ptr.is_contiguous() && idx.is_contiguous() && val.is_contiguous(),
                what, ": CSR int64 / int32 / float64 on one device");
}

// The first entry of each of n_slices target slices in each column of the by-column CSR (targets increasing in a
// column): cslice[c (S + 1) + k] = the first entry with target >= k ceil(n / S), cslice[c (S + 1) + S] = tptr[c + 1].
__global__ void sparse_column_slices_kernel(const int64_t* __restrict__ tptr, const int32_t* __restrict__ tidx,
                                            int64_t n_time, int64_t n, int n_slices, int64_t* __restrict__ cslice) {
    const int64_t width = (n + n_slices - 1) / n_slices;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < n_time * (n_slices + 1);
         id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t c = id / (n_slices + 1), k = id - c * (n_slices + 1);
        int64_t lo = tptr[c], hi = tptr[c + 1];
        const int64_t bound = k * width;
        if (k == n_slices) {
            lo = hi;
        } else {
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (int64_t(tidx[mid]) < bound) lo = mid + 1;
                else hi = mid;
            }
        }
        cslice[id] = lo;
    }
}

torch::Tensor sparse_column_slices(torch::Tensor tptr, torch::Tensor tidx, int64_t n, int64_t n_slices) {
    TORCH_CHECK(tptr.is_cuda() && tptr.scalar_type() == torch::kInt64 && tidx.scalar_type() == torch::kInt32 &&
                    tidx.device() == tptr.device() && n_slices >= 1 && n >= 1,
                "sparse_column_slices: tptr int64 and tidx int32 on one device, n >= 1 targets, n_slices >= 1");
    const int64_t n_time = tptr.numel() - 1;
    auto cslice = torch::empty({std::max<int64_t>(n_time * (n_slices + 1), 1)}, tptr.options());
    if (n_time == 0) return cslice;
    const c10::cuda::CUDAGuard guard(tptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(tptr.device().index()).stream();
    const int64_t total = n_time * (n_slices + 1);
    sparse_column_slices_kernel<<<unsigned(std::min<int64_t>((total + 255) / 256, 65535)), 256, 0, st>>>(
        tptr.data_ptr<int64_t>(), tidx.data_ptr<int32_t>(), n_time, n, int(n_slices), cslice.data_ptr<int64_t>());
    GTE_CUDA_CHECK(cudaGetLastError());
    return cslice;
}

void sparse_cross_t(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor tptr, torch::Tensor tidx,
                    torch::Tensor tval, torch::Tensor valid, torch::Tensor src, torch::Tensor lag, torch::Tensor shifts,
                    torch::Tensor out, int64_t threads, const torch::Tensor* cslice, int64_t n_slices);

void sparse_cross(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor tptr, torch::Tensor tidx,
                  torch::Tensor tval, torch::Tensor valid, torch::Tensor src, torch::Tensor lag, torch::Tensor shifts,
                  torch::Tensor out, int64_t threads) {
    sparse_cross_t(gptr, gidx, gval, tptr, tidx, tval, valid, src, lag, shifts, out, threads, nullptr, 1);
}

// sparse_cross with the target slices of sparse_column_slices (one block per source row and slice): the same values
// for any n_slices.
void sparse_cross_sliced(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor tptr,
                         torch::Tensor tidx, torch::Tensor tval, torch::Tensor valid, torch::Tensor src,
                         torch::Tensor lag, torch::Tensor shifts, torch::Tensor out, int64_t threads,
                         torch::Tensor cslice, int64_t n_slices) {
    TORCH_CHECK(n_slices >= 1 && cslice.is_cuda() && cslice.scalar_type() == torch::kInt64 &&
                    cslice.device() == tptr.device() && cslice.numel() == (tptr.numel() - 1) * (n_slices + 1),
                "sparse_cross_sliced: cslice of sparse_column_slices for n_slices slices, on the device of the CSR");
    sparse_cross_t(gptr, gidx, gval, tptr, tidx, tval, valid, src, lag, shifts, out, threads, &cslice, n_slices);
}

void sparse_cross_t(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor tptr, torch::Tensor tidx,
                    torch::Tensor tval, torch::Tensor valid, torch::Tensor src, torch::Tensor lag, torch::Tensor shifts,
                    torch::Tensor out, int64_t threads, const torch::Tensor* cslice, int64_t n_slices) {
    sparse_check_csr(gptr, gidx, gval, "sparse_cross");
    sparse_check_csr(tptr, tidx, tval, "sparse_cross");
    // out: source rows x kv x targets; the targets are the variable indices of the by-column CSR (all variables,
    // or the targets of a block, numbered from 0)
    const int64_t ns = src.numel(), kv = shifts.numel(), n_time = tptr.numel() - 1;
    const int64_t n = ns && kv ? out.numel() / (ns * kv) : 0;
    TORCH_CHECK(valid.scalar_type() == torch::kUInt8 && valid.numel() == n_time && src.scalar_type() == torch::kInt64 &&
                    lag.scalar_type() == torch::kInt32 && lag.numel() == ns && shifts.scalar_type() == torch::kInt32 &&
                    out.scalar_type() == torch::kFloat64 && out.is_contiguous() && out.numel() == ns * kv * n &&
                    out.device() == gptr.device() && src.device() == gptr.device(),
                "sparse_cross: valid uint8 of the samples, src int64, lag int32 of the rows, shifts int32, out rows x "
                "kv x n float64, on the device of the CSR");
    TORCH_CHECK(n_slices >= 1 && n_slices <= kGridRowsMax, "sparse_cross: 1 to 65,535 target slices");
    if (ns == 0) return;
    const c10::cuda::CUDAGuard guard(gptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
    const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(n_slices));
    const int64_t* cs = (cslice && n_slices > 1) ? cslice->data_ptr<int64_t>() : nullptr;
#define GTE_SPARSE_CROSS(NT)                                                                                        \
    sparse_cross_kernel<NT><<<grid, NT, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),               \
        gval.data_ptr<double>(), tptr.data_ptr<int64_t>(), tidx.data_ptr<int32_t>(), tval.data_ptr<double>(),       \
        valid.data_ptr<uint8_t>(), n_time, src.data_ptr<int64_t>(), lag.data_ptr<int32_t>(),                        \
        shifts.data_ptr<int32_t>(), int(kv), n, out.data_ptr<double>(), cs, cs ? int(n_slices) : 1)
    if (threads == 64) GTE_SPARSE_CROSS(64); else if (threads == 128) GTE_SPARSE_CROSS(128);
    else if (threads == 512) GTE_SPARSE_CROSS(512); else GTE_SPARSE_CROSS(256);
#undef GTE_SPARSE_CROSS
    GTE_CUDA_CHECK(cudaGetLastError());
}

// Bytes of shared memory of a block of sparse_cross_shared (kv target rows, n targets in n_slices slices, threads).
int64_t sparse_cross_shared_bytes(int64_t kv, int64_t n, int64_t n_slices, int64_t threads) {
    TORCH_CHECK(kv >= 1 && n >= 0 && n_slices >= 1 && (threads == 128 || threads == 256),
                "sparse_cross_shared_bytes: kv >= 1, n >= 0, n_slices >= 1, threads 128 or 256");
    return sparse_cross_shared_size(kv, (n + n_slices - 1) / n_slices, threads);
}

// sparse_cross_sliced with the outputs of each block in shared memory (sparse_cross_shared_kernel): the same values.
void sparse_cross_shared(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor tptr,
                         torch::Tensor tidx, torch::Tensor tval, torch::Tensor valid, torch::Tensor src,
                         torch::Tensor lag, torch::Tensor shifts, torch::Tensor out, int64_t threads,
                         torch::Tensor cslice, int64_t n_slices) {
    sparse_check_csr(gptr, gidx, gval, "sparse_cross_shared");
    sparse_check_csr(tptr, tidx, tval, "sparse_cross_shared");
    const int64_t ns = src.numel(), kv = shifts.numel(), n_time = tptr.numel() - 1;
    const int64_t n = ns && kv ? out.numel() / (ns * kv) : 0;
    TORCH_CHECK(valid.scalar_type() == torch::kUInt8 && valid.numel() == n_time && src.scalar_type() == torch::kInt64 &&
                    lag.scalar_type() == torch::kInt32 && lag.numel() == ns && shifts.scalar_type() == torch::kInt32 &&
                    out.scalar_type() == torch::kFloat64 && out.is_contiguous() && out.numel() == ns * kv * n &&
                    out.device() == gptr.device() && src.device() == gptr.device(),
                "sparse_cross_shared: valid uint8 of the samples, src int64, lag int32 of the rows, shifts int32, out "
                "rows x kv x n float64, on the device of the CSR");
    TORCH_CHECK(n_slices >= 1 && n_slices <= 65535 && cslice.is_cuda() && cslice.scalar_type() == torch::kInt64 &&
                    cslice.device() == tptr.device() && cslice.numel() == n_time * (n_slices + 1),
                "sparse_cross_shared: cslice of sparse_column_slices for n_slices slices, on the device of the CSR");
    TORCH_CHECK(kv * n < (int64_t(1) << 31), "sparse_cross_shared: kv n must be below 2^31");
    if (ns == 0 || n == 0) return;
    const int64_t bytes = sparse_cross_shared_bytes(kv, n, n_slices, threads);
    const c10::cuda::CUDAGuard guard(gptr.device());
    int dev = 0, optin = 0;
    GTE_CUDA_CHECK(cudaGetDevice(&dev));
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    TORCH_CHECK(bytes <= optin, "sparse_cross_shared: ", bytes, " bytes of shared memory for a block, above ", optin);
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
    const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(n_slices));
#define GTE_SPARSE_SHARED(NT)                                                                                       \
    do {                                                                                                            \
        if (bytes > 48 * 1024)                                                                                      \
            GTE_CUDA_CHECK(cudaFuncSetAttribute(sparse_cross_shared_kernel<NT>,                                     \
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));          \
        sparse_cross_shared_kernel<NT><<<grid, NT, size_t(bytes), st>>>(gptr.data_ptr<int64_t>(),                   \
            gidx.data_ptr<int32_t>(), gval.data_ptr<double>(), tidx.data_ptr<int32_t>(), tval.data_ptr<double>(),   \
            valid.data_ptr<uint8_t>(), n_time, src.data_ptr<int64_t>(), lag.data_ptr<int32_t>(),                    \
            shifts.data_ptr<int32_t>(), int(kv), n, out.data_ptr<double>(), cslice.data_ptr<int64_t>(),            \
            int(n_slices));                                                                                         \
    } while (0)
    if (threads == 256) GTE_SPARSE_SHARED(256); else GTE_SPARSE_SHARED(128);
#undef GTE_SPARSE_SHARED
    GTE_CUDA_CHECK(cudaGetLastError());
}

void sparse_correct(torch::Tensor aptr, torch::Tensor aseg, torch::Tensor aval, torch::Tensor sptr,
                    torch::Tensor svar, torch::Tensor sval, torch::Tensor seg_valid, torch::Tensor src,
                    torch::Tensor lag_j, int64_t kv, int64_t W, torch::Tensor out, int64_t threads) {
    const int64_t ns = src.numel(), n = ns && kv ? out.numel() / (ns * kv) : 0;
    TORCH_CHECK(aptr.is_cuda() && aptr.scalar_type() == torch::kInt64 && sptr.scalar_type() == torch::kInt64 &&
                    aseg.scalar_type() == torch::kInt32 && svar.scalar_type() == torch::kInt32 &&
                    aval.scalar_type() == torch::kFloat64 && sval.scalar_type() == torch::kFloat64 &&
                    seg_valid.scalar_type() == torch::kFloat64 && src.scalar_type() == torch::kInt64 &&
                    lag_j.scalar_type() == torch::kInt32 && out.scalar_type() == torch::kFloat64 &&
                    out.is_contiguous() && out.numel() == ns * kv * n,
                "sparse_correct: activity entries by variable and by segment, out rows x kv x n float64");
    if (ns == 0) return;
    const c10::cuda::CUDAGuard guard(aptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(aptr.device().index()).stream();
#define GTE_SPARSE_CORRECT(NT)                                                                                      \
    sparse_correct_kernel<NT><<<unsigned(ns), NT, 0, st>>>(aptr.data_ptr<int64_t>(), aseg.data_ptr<int32_t>(),     \
        aval.data_ptr<double>(), sptr.data_ptr<int64_t>(), svar.data_ptr<int32_t>(), sval.data_ptr<double>(),       \
        seg_valid.data_ptr<double>(), src.data_ptr<int64_t>(), lag_j.data_ptr<int32_t>(), int(kv), int(W), n,      \
        out.data_ptr<double>())
    if (threads == 128) GTE_SPARSE_CORRECT(128); else if (threads == 512) GTE_SPARSE_CORRECT(512); else GTE_SPARSE_CORRECT(256);
#undef GTE_SPARSE_CORRECT
    GTE_CUDA_CHECK(cudaGetLastError());
}

void sparse_scale(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor seg_bounds) {
    sparse_check_csr(gptr, gidx, gval, "sparse_scale");
    TORCH_CHECK(seg_bounds.scalar_type() == torch::kInt64 && seg_bounds.device() == gptr.device(),
                "sparse_scale: seg_bounds int64 on the device");
    const int64_t n = gptr.numel() - 1;
    if (n == 0) return;
    const c10::cuda::CUDAGuard guard(gptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
    sparse_scale_kernel<<<unsigned((n + 127) / 128), 128, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),
                                                                  gval.data_ptr<double>(), n,
                                                                  seg_bounds.data_ptr<int64_t>());
    GTE_CUDA_CHECK(cudaGetLastError());
}

torch::Tensor sparse_var(torch::Tensor gptr, torch::Tensor gidx, torch::Tensor gval, torch::Tensor valid,
                         torch::Tensor quant, torch::Tensor cb, torch::Tensor seg_bounds, torch::Tensor seg_valid,
                         torch::Tensor cb_seg, bool correct) {
    sparse_check_csr(gptr, gidx, gval, "sparse_var");
    const int64_t n = gptr.numel() - 1, nq = quant.numel() / 4, n_time = valid.numel();
    const int64_t mc = cb.numel() / std::max<int64_t>(n_time, 1);
    TORCH_CHECK(quant.scalar_type() == torch::kInt32 && quant.numel() == 4 * nq && valid.scalar_type() == torch::kUInt8 &&
                    cb.scalar_type() == torch::kFloat64 && seg_bounds.scalar_type() == torch::kInt64 &&
                    seg_valid.scalar_type() == torch::kFloat64 && cb_seg.scalar_type() == torch::kFloat64,
                "sparse_var: quantities int32 x 4, valid uint8, conditions float64, segments int64 / float64");
    TORCH_CHECK(nq <= kGridRowsMax, "sparse_var: at most 65,535 quantities");
    const c10::cuda::CUDAGuard guard(gptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
    torch::Tensor out = torch::zeros({n, nq}, gval.options());
    if (n && nq) {
        const dim3 grid(unsigned((n + 127) / 128), unsigned(nq));
        sparse_var_kernel<<<grid, 128, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),
                                                gval.data_ptr<double>(), valid.data_ptr<uint8_t>(), n_time, n,
                                                quant.data_ptr<int32_t>(), int(nq), cb.data_ptr<double>(),
                                                seg_bounds.data_ptr<int64_t>(), seg_valid.data_ptr<double>(),
                                                cb_seg.data_ptr<double>(), int(mc), correct, out.data_ptr<double>());
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sparse_activity(torch::Tensor gptr, torch::Tensor gidx,
                                                                        torch::Tensor gval, torch::Tensor valid,
                                                                        torch::Tensor seg_bounds,
                                                                        torch::Tensor shifts) {
    sparse_check_csr(gptr, gidx, gval, "sparse_activity");
    const int64_t n = gptr.numel() - 1, n_time = valid.numel(), n_shifts = shifts.numel();
    const c10::cuda::CUDAGuard guard(gptr.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(gptr.device().index()).stream();
    auto iopt = torch::TensorOptions().dtype(torch::kInt64).device(gptr.device());
    torch::Tensor count = torch::zeros({std::max<int64_t>(n, 1)}, iopt);
    const unsigned grid = unsigned((std::max<int64_t>(n, 1) + 127) / 128);
    sparse_activity_kernel<<<grid, 128, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),
                                                 gval.data_ptr<double>(), valid.data_ptr<uint8_t>(), n_time, n,
                                                 seg_bounds.data_ptr<int64_t>(), shifts.data_ptr<int32_t>(),
                                                 int(n_shifts), nullptr, count.data_ptr<int64_t>(), nullptr, nullptr);
    GTE_CUDA_CHECK(cudaGetLastError());
    torch::Tensor aptr = torch::zeros({n + 1}, iopt);
    if (n) aptr.slice(0, 1).copy_(torch::cumsum(count.slice(0, 0, n), 0));
    const int64_t total = aptr[n].item<int64_t>();
    torch::Tensor aseg = torch::empty({std::max<int64_t>(total, 1)}, iopt.dtype(torch::kInt32));
    torch::Tensor aval = torch::empty({std::max<int64_t>(total, 1) * (1 + n_shifts)}, gval.options());
    if (total)
        sparse_activity_kernel<<<grid, 128, 0, st>>>(gptr.data_ptr<int64_t>(), gidx.data_ptr<int32_t>(),
                                                     gval.data_ptr<double>(), valid.data_ptr<uint8_t>(), n_time, n,
                                                     seg_bounds.data_ptr<int64_t>(), shifts.data_ptr<int32_t>(),
                                                     int(n_shifts), aptr.data_ptr<int64_t>(), nullptr,
                                                     aseg.data_ptr<int32_t>(), aval.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    return {aptr, aseg.slice(0, 0, total), aval.slice(0, 0, total * (1 + n_shifts))};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sparse_conditions(torch::Tensor cb, torch::Tensor valid,
                                                                          torch::Tensor seg_bounds) {
    const int64_t n_time = valid.numel(), mc = cb.numel() / std::max<int64_t>(n_time, 1);
    const int64_t n_seg = seg_bounds.numel() - 1;
    TORCH_CHECK(cb.is_cuda() && cb.scalar_type() == torch::kFloat64 && cb.is_contiguous() &&
                    valid.scalar_type() == torch::kUInt8 && seg_bounds.scalar_type() == torch::kInt64,
                "sparse_conditions: condition values float64 (mc x n_time), valid uint8, segment bounds int64");
    const c10::cuda::CUDAGuard guard(cb.device());
    cudaStream_t st = c10::cuda::getCurrentCUDAStream(cb.device().index()).stream();
    torch::Tensor csum = torch::zeros({std::max<int64_t>(mc, 1)}, cb.options());
    torch::Tensor cprod = torch::zeros({std::max<int64_t>(mc * mc, 1)}, cb.options());
    torch::Tensor cseg = torch::zeros({std::max<int64_t>(n_seg * mc, 1)}, cb.options());
    const int64_t total = mc + mc * mc + n_seg * mc;
    if (total)
        sparse_condition_kernel<<<unsigned((total + 127) / 128), 128, 0, st>>>(
            cb.data_ptr<double>(), int(mc), n_time, valid.data_ptr<uint8_t>(), seg_bounds.data_ptr<int64_t>(), n_seg,
            csum.data_ptr<double>(), cprod.data_ptr<double>(), cseg.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    return {csum, cprod, cseg};
}

// te, partial correlation and p-value of a group of source rows of the sparse path and the targets g0 .. g0 + nb
// (nb = rows of tq, the target sums of those targets; sq and lg of every variable): the raw moments in the layout of
// AccLayout (sparse_fill_kernel), then the arithmetic of finish.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sparse_finish(
        torch::Tensor cross, torch::Tensor tq, torch::Tensor sq, torch::Tensor lg, torch::Tensor csum,
        torch::Tensor cprod, torch::Tensor src, torch::Tensor lag_j, int64_t history, int64_t n_conditions,
        int64_t n_lags, int64_t tile, int64_t n_samples, int64_t g0, int64_t out_flags) {
    const int64_t ns = src.numel(), n = tq.size(0), kv = history + 1;
    TORCH_CHECK(cross.is_cuda() && cross.scalar_type() == torch::kFloat64 && cross.numel() == ns * kv * n &&
                    src.scalar_type() == torch::kInt64 && lag_j.scalar_type() == torch::kInt32 && ns % n_lags == 0 &&
                    tq.is_contiguous() && sq.is_contiguous() && lg.is_contiguous(),
                "sparse_finish: cross products rows x kv x n float64, src int64 and lag index int32 of the rows "
                "(whole source blocks)");
    const auto dev = cross.device();
    const c10::cuda::CUDAGuard guard(dev);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
    const AccLayout L = make_layout(ns, n, history, n_conditions, ns, tile, n_lags);
    torch::Tensor acc = torch::zeros({L.size}, cross.options());
    const int64_t total = ns * kv * n + n + ns + 1;
    sparse_fill_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
        cross.data_ptr<double>(), tq.data_ptr<double>(), sq.data_ptr<double>(), lg.data_ptr<double>(),
        csum.data_ptr<double>(), cprod.data_ptr<double>(), src.data_ptr<int64_t>(), lag_j.data_ptr<int32_t>(), ns, n,
        int(history), L.mc, L.l, L.fused, tile, L.g1, L.off_g2, L.off_cc, L.off_t, L.off_s, L.off_c, L.off_q,
        acc.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    auto out = finish_device(stream, torch::Device(dev), L, acc.data_ptr<double>(), double(n_samples), g0, src,
                             out_flags);
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

// te, partial correlation and p-value of a block from its raw moments summed over every chunk (acc: the layout of
// AccLayout, float64 on the host), with the arithmetic of compute.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> finish(torch::Tensor acc, torch::Tensor sources_t, int64_t g0,
                                                               int64_t g1, int64_t n_samples, int64_t history,
                                                               int64_t n_conditions, int64_t source_tile, int64_t tile,
                                                               int64_t device_index, int64_t n_lags, int64_t out_flags) {
    auto src_cpu = sources_t.to(torch::kInt64).contiguous();
    const AccLayout L = make_layout(src_cpu.numel(), g1 - g0, history, n_conditions, source_tile, tile, n_lags);
    TORCH_CHECK((acc.device().is_cpu() || (acc.is_cuda() && acc.device().index() == device_index)) &&
                    acc.scalar_type() == torch::kFloat64 && acc.numel() == L.size,
                "acc must hold the ", L.size, " float64 moments of the block, on the host or on the device");
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device_index)));
    const auto dev = torch::Device(torch::kCUDA, c10::DeviceIndex(device_index));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(c10::DeviceIndex(device_index)).stream();
    torch::Tensor acc_d = acc.contiguous().to(dev);
    torch::Tensor src_d = src_cpu.to(dev);
    auto out = finish_device(stream, dev, L, acc_d.data_ptr<double>(), double(n_samples), g0, src_d, out_flags);
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

// Number of float64 moments of a block (the row length of the partials of compute and the size of acc of finish).
int64_t moments_size(int64_t ns, int64_t nb, int64_t history, int64_t n_conditions, int64_t source_tile, int64_t tile,
                     int64_t n_lags) {
    return make_layout(ns, nb, history, n_conditions, source_tile, tile, n_lags).size;
}

// Mean and standard deviation (population, two passes in float64 in column order) of every row of data over each
// column range [seg_a[j], seg_b[j]): the statistics of the segments that the sample plan splits over chunks. The sd
// of a row whose values are all equal over the range is 0 (gaussian_te::segment_sd).
// Variables by row: a thread takes kSegmentRows rows at once, each with its own sums in column order (the same chains
// as one row at a time), so that the additions of the rows overlap.
constexpr int kSegmentRows = 4;
template <typename T>
void segment_moments_t(const T* x, int64_t n, int64_t time, const int64_t* a, const int64_t* b, int64_t ns,
                       double* mean, double* sd, int64_t threads, bool sample_major) {
    auto rows = [&](int64_t r0, int64_t r1) {
        if (sample_major) {                     // the same sums of every row, in the same column order
            std::vector<double> s(size_t(r1 - r0)), q(size_t(r1 - r0)), lo(size_t(r1 - r0)), hi(size_t(r1 - r0));
            for (int64_t j = 0; j < ns; ++j) {
                std::fill(s.begin(), s.end(), 0.0);
                std::fill(q.begin(), q.end(), 0.0);
                for (int64_t r = r0; r < r1; ++r) lo[r - r0] = hi[r - r0] = double(x[a[j] * n + r]);
                for (int64_t t = a[j]; t < b[j]; ++t) {
                    const T* v = x + t * n;
                    for (int64_t r = r0; r < r1; ++r) {
                        s[r - r0] += double(v[r]);
                        lo[r - r0] = std::min(lo[r - r0], double(v[r]));
                        hi[r - r0] = std::max(hi[r - r0], double(v[r]));
                    }
                }
                const double len = double(b[j] - a[j]);
                for (int64_t t = a[j]; t < b[j]; ++t) {
                    const T* v = x + t * n;
                    for (int64_t r = r0; r < r1; ++r) {
                        const double mu = s[r - r0] / len;
                        q[r - r0] += (double(v[r]) - mu) * (double(v[r]) - mu);
                    }
                }
                for (int64_t r = r0; r < r1; ++r) {
                    mean[r * ns + j] = s[r - r0] / len;
                    sd[r * ns + j] = gaussian_te::segment_sd(q[r - r0] / len, lo[r - r0], hi[r - r0]);
                }
            }
            return;
        }
        int64_t r = r0;
        for (; r + kSegmentRows <= r1; r += kSegmentRows)
            for (int64_t j = 0; j < ns; ++j) {
                const T* v[kSegmentRows];
                double s[kSegmentRows], mu[kSegmentRows], q[kSegmentRows], lo[kSegmentRows], hi[kSegmentRows];
                for (int k = 0; k < kSegmentRows; ++k) {
                    v[k] = x + (r + k) * time;
                    s[k] = 0.0;
                    q[k] = 0.0;
                    lo[k] = hi[k] = double(v[k][a[j]]);
                }
                for (int64_t t = a[j]; t < b[j]; ++t)
                    for (int k = 0; k < kSegmentRows; ++k) {
                        s[k] += double(v[k][t]);
                        lo[k] = std::min(lo[k], double(v[k][t]));
                        hi[k] = std::max(hi[k], double(v[k][t]));
                    }
                for (int k = 0; k < kSegmentRows; ++k) mu[k] = s[k] / double(b[j] - a[j]);
                for (int64_t t = a[j]; t < b[j]; ++t)
                    for (int k = 0; k < kSegmentRows; ++k)
                        q[k] += (double(v[k][t]) - mu[k]) * (double(v[k][t]) - mu[k]);
                for (int k = 0; k < kSegmentRows; ++k) {
                    mean[(r + k) * ns + j] = mu[k];
                    sd[(r + k) * ns + j] = gaussian_te::segment_sd(q[k] / double(b[j] - a[j]), lo[k], hi[k]);
                }
            }
        for (; r < r1; ++r)
            for (int64_t j = 0; j < ns; ++j) {
                const T* v = x + r * time;
                double s = 0.0, lo = double(v[a[j]]), hi = lo;
                for (int64_t t = a[j]; t < b[j]; ++t) {
                    s += double(v[t]);
                    lo = std::min(lo, double(v[t]));
                    hi = std::max(hi, double(v[t]));
                }
                const double mu = s / double(b[j] - a[j]);
                double q = 0.0;
                for (int64_t t = a[j]; t < b[j]; ++t) q += (double(v[t]) - mu) * (double(v[t]) - mu);
                mean[r * ns + j] = mu;
                sd[r * ns + j] = gaussian_te::segment_sd(q / double(b[j] - a[j]), lo, hi);
            }
    };
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(threads, n));
    std::vector<std::thread> pool;
    const tenex_threads::JoinOnExit joined_pool(pool);
    for (int64_t t = 1; t < nt; ++t) tenex_threads::start(pool, rows, n * t / nt, n * (t + 1) / nt);
    rows(0, n / nt);
    tenex_threads::join_all(pool);
}

std::tuple<torch::Tensor, torch::Tensor> segment_moments(torch::Tensor data, torch::Tensor seg_a, torch::Tensor seg_b,
                                                         int64_t threads, bool sample_major) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                    (data.scalar_type() == torch::kFloat32 || data.scalar_type() == torch::kFloat64),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    auto a = seg_a.to(torch::kInt64).contiguous(), b = seg_b.to(torch::kInt64).contiguous();
    const int64_t n = sample_major ? data.size(1) : data.size(0), time = sample_major ? data.size(0) : data.size(1);
    const int64_t ns = a.numel();
    for (int64_t j = 0; j < ns; ++j)
        TORCH_CHECK(0 <= a.data_ptr<int64_t>()[j] && a.data_ptr<int64_t>()[j] < b.data_ptr<int64_t>()[j] &&
                        b.data_ptr<int64_t>()[j] <= time, "segment bounds out of range");
    torch::Tensor mean = torch::empty({n, ns}, torch::kFloat64), sd = torch::empty({n, ns}, torch::kFloat64);
    if (data.scalar_type() == torch::kFloat32)
        segment_moments_t(data.data_ptr<float>(), n, time, a.data_ptr<int64_t>(), b.data_ptr<int64_t>(), ns,
                          mean.data_ptr<double>(), sd.data_ptr<double>(), threads, sample_major);
    else
        segment_moments_t(data.data_ptr<double>(), n, time, a.data_ptr<int64_t>(), b.data_ptr<int64_t>(), ns,
                          mean.data_ptr<double>(), sd.data_ptr<double>(), threads, sample_major);
    return {mean, sd};
}


// S TP^T (S: ns x nc, TP: nrows x nc, float64 CUDA) by the Ozaki path of compute (one tile, G row-major
// ns x nrows) and by its cuBLAS call (gemm_path 0, 1, 4 or 5): the probes and the rate measurements of the path choice.
// The inputs are copied first because the Ozaki slicing may keep a residual in TP.
torch::Tensor ozaki_cross_product(torch::Tensor S, torch::Tensor TP, int64_t slices) {
    TORCH_CHECK(S.is_cuda() && TP.is_cuda() && S.scalar_type() == torch::kFloat64 && TP.scalar_type() == torch::kFloat64 &&
                    S.dim() == 2 && TP.dim() == 2 && S.size(1) == TP.size(1) && S.device() == TP.device(),
                "S and TP must be float64 CUDA matrices with the same number of columns on one device");
    TORCH_CHECK(slices >= 1 && slices <= kMaxSlices, "slices must be in [1, ", kMaxSlices, "]");
    const c10::cuda::CUDAGuard guard(S.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(S.device().index()).stream();
    auto s = S.contiguous().clone(), tp = TP.contiguous().clone();
    const int64_t ns = s.size(0), nr = tp.size(0), nc = s.size(1);
    // the TP slices in the groups of the non-digit route of compute (ozaki_slice_budget): a size of the problem, never
    // of the free memory, so that the plans of the callers count it (gaussian_te.ozaki_group)
    auto o = ozaki_alloc(S.device(), int(slices), ns, nr, nc, ozaki_slice_budget(int(slices), ns, nr, nc));
    BlasHandle blas(stream, 0);
    auto G = torch::zeros({ns, nr}, s.options());
    ozaki_chunk(blas.handle, stream, o, s.data_ptr<double>(), ns, ns, ns * nc, tp.data_ptr<double>(), nr, nr, nr * nc,
                nc, G1Layout{ns, 1, ns * nr, 1, nr, nr}, G.data_ptr<double>(), [](int) {});
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return G;
}

torch::Tensor blas_cross_product(torch::Tensor S, torch::Tensor TP, int64_t gemm_path) {
    TORCH_CHECK(S.is_cuda() && TP.is_cuda() && S.scalar_type() == torch::kFloat64 && TP.scalar_type() == torch::kFloat64 &&
                    S.size(1) == TP.size(1),
                "S and TP must be float64 CUDA matrices with the same number of columns");
    TORCH_CHECK(gemm_path == 0 || gemm_path == 1 || gemm_path == 4 || gemm_path == 5,
                "blas_cross_product takes gemm_path 0, 1, 4 or 5");
    const c10::cuda::CUDAGuard guard(S.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(S.device().index()).stream();
    auto s = S.contiguous(), tp = TP.contiguous();
    BlasHandle blas(stream, gemm_path);
    auto G = torch::zeros({s.size(0), tp.size(0)}, s.options());
    if (gemm_path == 4 || gemm_path == 5) {
        const int64_t ns = s.size(0), nr = tp.size(0), nc = s.size(1), ncp = round16(nc);
        const size_t es = gemm_path == 5 ? 2 : 4;
        auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(S.device());
        auto ls = torch::empty({int64_t(size_t(ns * ncp) * es)}, u8), lt = torch::empty({int64_t(size_t(nr * ncp) * es)}, u8);
        auto block32 = torch::empty({ns * nr}, torch::TensorOptions().dtype(torch::kFloat32).device(S.device()));
        low_rows(stream, gemm_path, RowMap{s.data_ptr<double>(), ns, ns, ns * nc, nullptr, 1, 0, nc}, ns, ns, ns * ncp, ncp,
                 ls.data_ptr<uint8_t>());
        low_rows(stream, gemm_path, RowMap{nullptr, 0, 1, 0, tp.data_ptr<double>(), nr, nr * nc, nc}, nr, nr, nr * ncp, ncp,
                 lt.data_ptr<uint8_t>());
        low_gemm(blas.handle, stream, gemm_path, ls.data_ptr<uint8_t>(), ns, lt.data_ptr<uint8_t>(), nr, ncp,
                 block32.data_ptr<float>(), G.data_ptr<double>());
    } else {
        gemm_acc(blas, s.data_ptr<double>(), s.size(0), tp.data_ptr<double>(), tp.size(0), s.size(1), 0.0,
                 G.data_ptr<double>());
    }
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return G;
}

// S TP^T by the CRT path of compute (n_moduli moduli; bits from the moduli and nc, or the given bits > 0): the probes,
// the rate measurements and the tests of the rebuild.
torch::Tensor crt_cross_product(torch::Tensor S, torch::Tensor TP, int64_t n_moduli, int64_t bits) {
    TORCH_CHECK(S.is_cuda() && TP.is_cuda() && S.scalar_type() == torch::kFloat64 && TP.scalar_type() == torch::kFloat64 &&
                    S.dim() == 2 && TP.dim() == 2 && S.size(1) == TP.size(1) && S.device() == TP.device(),
                "S and TP must be float64 CUDA matrices with the same number of columns on one device");
    TORCH_CHECK(n_moduli >= 2 && n_moduli <= kMaxModuli, "n_moduli must be in [2, ", kMaxModuli, "]");
    const int64_t ns = S.size(0), nr = TP.size(0), nc = S.size(1);
    TORCH_CHECK(nc <= kOzakiMaxReduction, "at most ", kOzakiMaxReduction, " samples");
    const int b = bits > 0 ? int(bits) : crt_bits_for(int(n_moduli), nc);
    TORCH_CHECK(b >= 1 && b <= crt_bits_for(int(n_moduli), nc), "bits outside the range of the moduli");
    const c10::cuda::CUDAGuard guard(S.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(S.device().index()).stream();
    crt_tables(int(S.device().index()));
    auto s = S.contiguous(), tp = TP.contiguous();
    auto o = crt_alloc(S.device(), int(n_moduli), b, ns, nr, nc);
    BlasHandle blas(stream, 3);
    auto G = torch::zeros({ns, nr}, s.options());
    crt_chunk(blas.handle, stream, o, s.data_ptr<double>(), ns, ns, ns * nc, tp.data_ptr<double>(), nr, nr, nr * nc, nc,
              G1Layout{ns, 1, ns * nr, 1, nr, nr}, G.data_ptr<double>(), [](int) {});
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return G;
}

// Window products of the CRT path: S TP^T where every TP row is a window of a longer series (the Gaussian surrogate
// test with one segment: the rows of a shifted block are the series read at the offset of their target). The TP
// operand is read straight from the residue planes of the series laid out as one period of the shifted sequence
// ('window planes': mirror [x, reversed(x)], P = 2 T columns; circular x, P = T), followed by its first columns again
// (the reads across the end), so that the row of target j and block row a is the run of the periodic sequence that
// starts at cols0 + delta_a + offset_j, and no gathered copy of the rows is made (the planes take 2 T or T columns
// for each series, against T for the series and 2 T for each gathered surrogate block before). The products are the
// int32 sums of the residues, as in crt_gemm: exact integers in any order, so the result is the same bits as
// crt_cross_residues on the gathered planes.
// Kernel: int8 tensor-core MMA (mma.sync m16n8k32 on sm_80 and later; four m8n8k16 on sm_75, signed dot products on sm_70) with int32 accumulators,
// C tiles of BM TP rows x BN sources, BK samples a step, two shared-memory buffers. Kernel row m is target
// j = m / kw, block row a = m % kw (the rows of a target together, so the overlapping windows of its future and lags
// come from the same cache lines); its products go to TP row a tb + j. The windows start at any byte, so the TP tile
// is staged through registers: five aligned four-byte loads and four funnel shifts give each aligned 16-byte chunk;
// the source tile (16-byte aligned rows) is copied by cp.async on sm_80 and later. Both tiles are kept in shared
// memory with an XOR swizzle of the 16-byte chunks (conflict-free ldmatrix).
constexpr int kWindowSlack = 192;              // columns after the period: the reads across its end (BK + 20 at most)

__host__ __device__ __forceinline__ int64_t window_period(int64_t T, int64_t method) { return method == 0 ? 2 * T : T; }

int64_t window_length(int64_t T, int64_t method) { return round16(window_period(T, method) + kWindowSlack); }

// The aligned word below the first byte of the 16-byte chunk at position p of the window axis and the shift to it, in
// a window plane row of Lp bytes and period P (32-bit positions: Lp < 2^30). Positions past the window of the samples
// (padding, multiplied by zero source residues) are clamped into the row.
__device__ __forceinline__ const uint32_t* window_chunk_words(const int8_t* row, int P, int Lp, int p, int& shift) {
    int a = p >= P ? p - P : p;                    // the continuation columns hold the next period
    a = min(a, Lp - 20);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row + a);
    shift = int(addr & 3) * 8;
    return reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
}

// The chunk from its five words and the shift of window_chunk_words.
__device__ __forceinline__ uint4 window_chunk_finish(const uint32_t (&w)[5], int s) {
    return make_uint4(__funnelshift_r(w[0], w[1], s), __funnelshift_r(w[1], w[2], s), __funnelshift_r(w[2], w[3], s),
                      __funnelshift_r(w[3], w[4], s));
}

__device__ __forceinline__ uint32_t window_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void window_ldmatrix(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    // Volta has no ldmatrix. Each group of four lanes reads one 16-byte row
    // from each of the four matrices, using the same addresses as ldmatrix.x4.
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t row = __shfl_sync(0xffffffffu, addr, 8 * i + (lane >> 2));
        const uint32_t word = row + 4 * (lane & 3);
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r[i]) : "r"(word));
    }
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
#endif
}

// c (16 x 8) += a (16 x 32, row-major fragment) b (32 x 8, column fragment), s8 x s8 -> s32
__device__ __forceinline__ void window_mma(int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c[2]), "+r"(c[3]) : "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c[2]), "+r"(c[3]) : "r"(a[3]), "r"(b1));
#else
    // On Volta, accumulate the same signed bytes with exact int32 dot products.
    // Lane 4*g+t owns rows g and g+8 and the two columns starting at 2*t.
    const int col = 2 * (threadIdx.x & 3);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int lhs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            lhs[i] = __shfl_sync(0xffffffffu, static_cast<int>(a[i]), k, 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int src = 4 * (col + j) + k;
            const int lo = __shfl_sync(0xffffffffu, static_cast<int>(b0), src);
            const int hi = __shfl_sync(0xffffffffu, static_cast<int>(b1), src);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int32_t& sum = c[2 * h + j];
                sum = __dp4a(lhs[h], lo, sum);
                sum = __dp4a(lhs[h + 2], hi, sum);
            }
        }
    }
#endif
}

__device__ __forceinline__ void window_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
#endif
}

__device__ __forceinline__ void window_cp_commit_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// 16-byte chunk c of tile row r in shared memory (rows of BK bytes)
template <int BK>
__device__ __forceinline__ int window_swizzle(int r, int c) {
    if constexpr (BK == 128) return c ^ (r & 7);
    else return c ^ ((r >> 1) & 3);
}

// The rows of a window block: target j of tb, block row a of kw; series of row a (< 0: the target itself, else that
// row of the window planes) and its position relative to the sample (delta); offset of each target; first sample
// column cols0 of the chunk; window plane rows of Lp bytes holding a period of P columns and its continuation.
// A target has at most kMaxConditioning + 1 block rows: its future value, its own lags and, when the conditions are
// read at the offset of the target, the conditions at the two times.
constexpr int kWindowMaxRows = kMaxConditioning + 1;
struct WindowRows {
    const int32_t* offsets;
    int64_t tb, cols0, Lp, P;
    int kw;
    int64_t series[kWindowMaxRows];
    int64_t delta[kWindowMaxRows];
};

// C[u] (rows_pad x nst int32, column-major, plane stride c_plane) = TP[u] S[u]^T for the modulus u = blockIdx.z.
// B_ASYNC: the source tile by cp.async (sm_80 and later; registers before).
template <int BM, int BN, int BK, int WM, int WN, bool B_ASYNC>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
window_gemm_kernel(const int8_t* __restrict__ W, int64_t w_plane, WindowRows wr, int64_t M,
                   const int8_t* __restrict__ S, int64_t s_plane, int64_t nsp, int64_t ncp, int64_t nst,
                   int32_t* __restrict__ C, int64_t ldc, int64_t c_plane, int n_tiles_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr bool kAsync = false;
#else
    constexpr bool kAsync = B_ASYNC;
#endif
    constexpr int WARPS_M = BM / WM, WARPS = WARPS_M * (BN / WN), THREADS = WARPS * 32;
    constexpr int MI = WM / 16, NI = WN / 8, CH = BK / 16;
    constexpr int A_PER = BM * CH / THREADS, B_PER = BN * CH / THREADS;
    static_assert(BM * CH % THREADS == 0 && BN * CH % THREADS == 0 && NI % 2 == 0, "window tile shape");
    extern __shared__ __align__(128) int8_t window_shared[];
    int8_t* sA = window_shared;                        // [2][BM BK]
    int8_t* sB = window_shared + 2 * BM * BK;          // [2][BN BK]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = (warp % WARPS_M) * WM, wn = (warp / WARPS_M) * WN;
    const int tile_n = int(blockIdx.x) % n_tiles_n, tile_m = int(blockIdx.x) / n_tiles_n;
    const int64_t m0 = int64_t(tile_m) * BM, n0 = int64_t(tile_n) * BN;
    const int8_t* Wu = W + int64_t(blockIdx.z) * w_plane;
    const int8_t* Su = S + int64_t(blockIdx.z) * s_plane;

    // TP rows of this thread: the window plane row and the position of the chunk in its period
    const int8_t* a_base[A_PER];
    int a_pos[A_PER];
    int a_row[A_PER], a_ch[A_PER];
    bool a_ok[A_PER];
#pragma unroll
    for (int i = 0; i < A_PER; ++i) {
        const int cid = tid + i * THREADS;
        a_row[i] = cid / CH;
        a_ch[i] = cid % CH;
        const int64_t m = m0 + a_row[i];
        a_ok[i] = m < M;
        int64_t s = 0, pos = 0;
        if (a_ok[i]) {
            const int64_t j = m / wr.kw, a = m - j * wr.kw;
            s = wr.series[a] < 0 ? j : wr.series[a];
            pos = wr.cols0 + wr.delta[a] + wr.offsets[j];
        }
        a_base[i] = Wu + s * wr.Lp;
        a_pos[i] = int(pos) + a_ch[i] * 16;
    }
    const int4* b_ptr[B_PER];
    int b_row[B_PER], b_ch[B_PER];
    bool b_ok[B_PER];
#pragma unroll
    for (int i = 0; i < B_PER; ++i) {
        const int cid = tid + i * THREADS;
        b_row[i] = cid / CH;
        b_ch[i] = cid % CH;
        b_ok[i] = n0 + b_row[i] < nsp;
        b_ptr[i] = reinterpret_cast<const int4*>(Su + (b_ok[i] ? n0 + b_row[i] : 0) * ncp + b_ch[i] * 16);
    }

    uint32_t raw[A_PER][5];
    int a_shift[A_PER];
    int4 rb[B_PER];
    auto load = [&](int64_t k0, int buf) {
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const uint32_t* q = window_chunk_words(a_base[i], int(wr.P), int(wr.Lp), a_pos[i] + int(k0), a_shift[i]);
#pragma unroll
            for (int w = 0; w < 5; ++w) raw[i][w] = a_ok[i] ? __ldg(q + w) : 0u;
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const bool ok = b_ok[i] && k0 + b_ch[i] * 16 < ncp;
            const int b_at = b_row[i] * BK + window_swizzle<BK>(b_row[i], b_ch[i]) * 16;
            if (kAsync)
                window_cp16(window_smem(sB + buf * BN * BK + b_at), b_ptr[i] + (k0 >> 4), ok);
            else
                rb[i] = ok ? __ldg(b_ptr[i] + (k0 >> 4)) : make_int4(0, 0, 0, 0);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const uint4 v = window_chunk_finish(raw[i], a_shift[i]);
            const int a_at = a_row[i] * BK + window_swizzle<BK>(a_row[i], a_ch[i]) * 16;
            *reinterpret_cast<uint4*>(sA + buf * BM * BK + a_at) = v;
        }
        if (!kAsync) {
#pragma unroll
            for (int i = 0; i < B_PER; ++i)
                *reinterpret_cast<int4*>(sB + buf * BN * BK + b_row[i] * BK +
                                         window_swizzle<BK>(b_row[i], b_ch[i]) * 16) = rb[i];
        }
        if (kAsync) window_cp_commit_wait();
    };

    int32_t acc[MI][NI][4];
#pragma unroll
    for (int a = 0; a < MI; ++a)
#pragma unroll
        for (int b = 0; b < NI; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0;

    const int64_t KT = (ncp + BK - 1) / BK;
    load(0, 0);
    store(0);
    __syncthreads();
    const int q = lane >> 3, rr = lane & 7;
    for (int64_t kt = 0; kt < KT; ++kt) {
        const int buf = int(kt & 1);
        if (kt + 1 < KT) load((kt + 1) * BK, buf ^ 1);
        const uint32_t baseA = window_smem(sA + buf * BM * BK), baseB = window_smem(sB + buf * BN * BK);
#pragma unroll
        for (int kk = 0; kk < BK / 32; ++kk) {
            uint32_t af[MI][4], bf[NI / 2][4];
#pragma unroll
            for (int a = 0; a < MI; ++a) {
                const int row = wm + a * 16 + rr + (q & 1) * 8, ch = kk * 2 + (q >> 1);
                window_ldmatrix(af[a], baseA + row * BK + window_swizzle<BK>(row, ch) * 16);
            }
#pragma unroll
            for (int b = 0; b < NI / 2; ++b) {
                const int row = wn + (2 * b + (q >> 1)) * 8 + rr, ch = kk * 2 + (q & 1);
                window_ldmatrix(bf[b], baseB + row * BK + window_swizzle<BK>(row, ch) * 16);
            }
#pragma unroll
            for (int a = 0; a < MI; ++a)
#pragma unroll
                for (int b = 0; b < NI; ++b)
                    window_mma(acc[a][b], af[a], bf[b / 2][(b & 1) * 2], bf[b / 2][(b & 1) * 2 + 1]);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }

    int32_t* Cu = C + int64_t(blockIdx.z) * c_plane;
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int a = 0; a < MI; ++a) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int64_t m = m0 + wm + a * 16 + g + h * 8;
            if (m >= M) continue;
            const int64_t j = m / wr.kw, r = (m - j * wr.kw) * wr.tb + j;
#pragma unroll
            for (int b = 0; b < NI; ++b) {
                const int64_t n = n0 + wn + b * 8 + t4 * 2;
                if (n < nst) Cu[n * ldc + r] = acc[a][b][h * 2];
                if (n + 1 < nst) Cu[(n + 1) * ldc + r] = acc[a][b][h * 2 + 1];
            }
        }
    }
}

template <int BM, int BN, int BK, int WM, int WN, bool B_ASYNC>
void launch_window_gemm(cudaStream_t stream, const int8_t* W, int64_t w_plane, const WindowRows& wr, int64_t M,
                        const int8_t* S, int64_t s_plane, int64_t nsp, int64_t ncp, int64_t nst, int n_moduli,
                        int32_t* C, int64_t ldc) {
    auto kernel = window_gemm_kernel<BM, BN, BK, WM, WN, B_ASYNC>;
    constexpr int threads = (BM / WM) * (BN / WN) * 32, smem = 2 * (BM + BN) * BK;
    static std::mutex mu;
    static std::vector<char> ready;
    int device = 0;
    GTE_CUDA_CHECK(cudaGetDevice(&device));
    {
        std::lock_guard<std::mutex> lock(mu);
        if (int(ready.size()) <= device) ready.resize(size_t(device) + 1, 0);
        if (!ready[size_t(device)]) {
            GTE_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            ready[size_t(device)] = 1;
        }
    }
    const int64_t tn = (nst + BN - 1) / BN, tm = (M + BM - 1) / BM;
    TORCH_CHECK(tn * tm <= INT32_MAX && n_moduli <= 65535, "window GEMM grid too large");
    kernel<<<dim3(unsigned(tn * tm), 1, unsigned(n_moduli)), threads, smem, stream>>>(
        W, w_plane, wr, M, S, s_plane, nsp, ncp, nst, C, ldc, ldc * nst, int(tn));
    GTE_CUDA_CHECK(cudaGetLastError());
}

// Tile shape of the window products: a fixed rule of the compute capability and the source count (no timing, and
// every shape gives the same integers). Wide tiles (256 x 128, register-staged) for many sources, square tiles of
// 128 samples a step otherwise. On sm_75 the window products serve fewer than kWindowSourcesSm75 sources
// (crt_window_route): from there the gathered rows and cuBLAS are faster on that architecture.
constexpr int64_t kWindowWideSources = 384;
constexpr int64_t kWindowSourcesSm75 = 512;

void window_gemm(cudaStream_t stream, int major, const int8_t* W, int64_t w_plane, const WindowRows& wr, int64_t M,
                 const int8_t* S, int64_t s_plane, int64_t nsp, int64_t ncp, int64_t nst, int n_moduli, int32_t* C,
                 int64_t ldc) {
    if (major >= 8 && nst >= kWindowWideSources)
        launch_window_gemm<256, 128, 64, 64, 64, false>(stream, W, w_plane, wr, M, S, s_plane, nsp, ncp, nst, n_moduli,
                                                        C, ldc);
    else
        launch_window_gemm<128, 128, 128, 64, 32, true>(stream, W, w_plane, wr, M, S, s_plane, nsp, ncp, nst, n_moduli,
                                                        C, ldc);
}

// Fills columns T .. Lp - 1 of window planes (n_moduli x rows x Lp int8) whose columns 0 .. T - 1 hold the residues
// of the series: the periodic sequence of the shuffle method, mirror (method 0) [x, reversed(x)] repeated, circular
// (1) x repeated.
__global__ void window_fill_kernel(int8_t* __restrict__ W, int64_t rows, int64_t T, int64_t Lp, int method) {
    const int64_t P = window_period(T, method);
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        int8_t* w = W + r * Lp;
        for (int64_t q = T + int64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < Lp;
             q += int64_t(gridDim.x) * blockDim.x) {
            const int64_t t = q % P;
            w[q] = w[t < T ? t : 2 * T - 1 - t];
        }
    }
}

// The CRT path in two steps, for callers that reuse the residues of one side of many products (the Gaussian
// surrogate test: the target rows of a block against every group of surrogate rows). crt_residues makes the exponent
// of every row (row_exponent_kernel) and its residue planes (residue_rows_kernel, padded entries zero), the conversion
// of crt_chunk; crt_cross_residues runs the GEMMs and the rebuild of crt_products on two such sets. Each row keeps
// its own exponent, so crt_cross_residues(crt_residues(S), crt_residues(TP)) equals crt_cross_product(S, TP) bit for
// bit for the same moduli and bits. expo (int32, one per row) replaces the exponents of row_exponent_kernel: a caller
// that converts the columns of long rows in parts gives the exponent of each whole row (2^e > max |x| of the row), so
// every part has the residues of one conversion of the whole row.
std::tuple<torch::Tensor, torch::Tensor> crt_residues(torch::Tensor rows, int64_t n_moduli, int64_t bits,
                                                      c10::optional<torch::Tensor> expo_opt) {
    TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == torch::kFloat64 && rows.dim() == 2,
                "rows must be a float64 CUDA matrix (rows x samples)");
    TORCH_CHECK(n_moduli >= 2 && n_moduli <= kMaxModuli, "n_moduli must be in [2, ", kMaxModuli, "]");
    const int64_t nr = rows.size(0), nc = rows.size(1);
    TORCH_CHECK(nc <= kOzakiMaxReduction, "at most ", kOzakiMaxReduction, " samples");
    TORCH_CHECK(bits >= 1 && bits <= crt_bits_for(int(n_moduli), nc), "bits outside the range of the moduli");
    const c10::cuda::CUDAGuard guard(rows.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(rows.device().index()).stream();
    crt_tables(int(rows.device().index()));            // the moduli constants of write_residues on this device
    auto x = rows.contiguous();
    const int64_t rows_pad = round16(std::max<int64_t>(nr, 1)), ncp = round16(std::max<int64_t>(nc, 1));
    auto planes = torch::zeros({n_moduli, rows_pad, ncp}, x.options().dtype(torch::kInt8));
    auto expo = torch::empty({std::max<int64_t>(nr, 1)}, x.options().dtype(torch::kInt32));
    if (expo_opt.has_value()) {
        TORCH_CHECK(expo_opt->is_cuda() && expo_opt->device() == rows.device() &&
                        expo_opt->scalar_type() == torch::kInt32 && expo_opt->numel() == nr,
                    "expo must be one int32 exponent for each row, on the device of the rows");
        if (nr) expo.narrow(0, 0, nr).copy_(*expo_opt);
    }
    if (nr && nc) {
        RowMap all{x.data_ptr<double>(), nr, nr, nr * nc, nullptr, 1, 0, nc};
        if (!expo_opt.has_value())
            row_exponent_kernel<<<unsigned(std::min<int64_t>(nr, 65535)), kThreads, 0, stream>>>(all, nr,
                                                                                                expo.data_ptr<int>());
        const unsigned gx = unsigned(std::max<int64_t>(1, std::min<int64_t>((nc + kThreads - 1) / kThreads, 64)));
        residue_rows_kernel<<<dim3(gx, unsigned(std::min<int64_t>(nr, 65535))), kThreads, 0, stream>>>(
            all, nr, expo.data_ptr<int>(), int(n_moduli), int(bits), planes.data_ptr<int8_t>(), rows_pad, ncp);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    return {planes, expo.narrow(0, 0, nr)};
}

torch::Tensor crt_cross_residues(torch::Tensor s_planes, torch::Tensor s_expo, torch::Tensor tp_planes,
                                 torch::Tensor tp_expo, int64_t n_moduli, int64_t bits, int64_t nc) {
    TORCH_CHECK(s_planes.is_cuda() && tp_planes.is_cuda() && s_planes.device() == tp_planes.device() &&
                    s_planes.scalar_type() == torch::kInt8 && tp_planes.scalar_type() == torch::kInt8 &&
                    s_planes.dim() == 3 && tp_planes.dim() == 3 && s_planes.size(0) == n_moduli &&
                    tp_planes.size(0) == n_moduli && s_planes.size(2) == round16(nc) && tp_planes.size(2) == round16(nc),
                "residue planes of crt_residues with n_moduli planes of round16(nc) samples on one device");
    TORCH_CHECK(nc >= 1 && nc <= kOzakiMaxReduction, "at most ", kOzakiMaxReduction, " samples");
    TORCH_CHECK(bits >= 1 && bits <= crt_bits_for(int(n_moduli), nc), "bits outside the range of the moduli");
    const int64_t ns = s_expo.numel(), nr = tp_expo.numel();
    TORCH_CHECK(round16(std::max<int64_t>(ns, 1)) == s_planes.size(1) &&
                    round16(std::max<int64_t>(nr, 1)) == tp_planes.size(1), "exponents and planes disagree");
    const c10::cuda::CUDAGuard guard(s_planes.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(s_planes.device().index()).stream();
    crt_tables(int(s_planes.device().index()));
    OzakiBuffers o;
    o.crt = true;
    o.slices = int(n_moduli);
    o.group = int(n_moduli);
    o.bits = int(bits);
    o.nsp = s_planes.size(1);
    o.rows_pad = o.rows_cap = tp_planes.size(1);
    o.ncp_max = round16(nc);
    o.crt_tile = o.nsp;
    o.s_slices = s_planes.contiguous();
    o.tp_slices = tp_planes.contiguous();
    o.product = torch::empty({n_moduli * o.rows_pad * o.crt_tile}, s_planes.options().dtype(torch::kInt32));
    o.expo = torch::cat({s_expo.to(torch::kInt32), tp_expo.to(torch::kInt32)}).contiguous();
    BlasHandle blas(stream, 3);
    auto G = torch::zeros({ns, nr}, s_planes.options().dtype(torch::kFloat64));
    if (ns && nr)
        crt_products(blas.handle, stream, o, ns, nr, nr, G1Layout{ns, 1, ns * nr, 1, nr, nr}, nc, G.data_ptr<double>(),
                     [](int) {});
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return G;
}

// The products of crt_cross_residues with the TP rows read from window planes (the window products above): s_planes,
// s_expo from crt_residues of the source rows; windows (n_moduli, n_series, Lp >= crt_window_length(T, method)) int8
// holding the residues of whole series in columns 0 .. T - 1 (each row converted with the exponent of its whole
// series) and filled by crt_window_fill with the same method (0 mirror, 1 circular); offsets (tb) int32, the window
// offset of each target (0 .. 2 T - 1 for the mirror, 0 .. T - 1 circular); row_series, row_delta (kw values each):
// block row a of target j is series row_series[a] (or j when < 0) read from position cols0 + row_delta[a] +
// offsets[j] of the periodic sequence for nc samples (cols0 + row_delta[a] in 0 .. T - nc); tp_expo (kw tb) the
// exponent of TP row a tb + j. G (ns, kw tb) equals crt_cross_residues(s_planes, s_expo, P, tp_expo, n_moduli, bits,
// nc) bit for bit, P the residue planes of the gathered rows (row a tb + j).
torch::Tensor crt_cross_windows(torch::Tensor s_planes, torch::Tensor s_expo, torch::Tensor windows,
                                torch::Tensor offsets, std::vector<int64_t> row_series, std::vector<int64_t> row_delta,
                                int64_t cols0, int64_t T, int64_t method, torch::Tensor tp_expo, int64_t n_moduli,
                                int64_t bits, int64_t nc) {
    TORCH_CHECK(s_planes.is_cuda() && s_planes.scalar_type() == torch::kInt8 && s_planes.dim() == 3 &&
                    s_planes.size(0) == n_moduli && s_planes.size(2) == round16(nc) && s_planes.is_contiguous(),
                "s_planes: residue planes of crt_residues with n_moduli planes of round16(nc) samples");
    TORCH_CHECK(windows.is_cuda() && windows.device() == s_planes.device() && windows.scalar_type() == torch::kInt8 &&
                    windows.dim() == 3 && windows.size(0) == n_moduli && windows.is_contiguous(),
                "windows: (n_moduli, series, Lp) int8 window planes on the device of s_planes");
    TORCH_CHECK(method == 0 || method == 1, "method: 0 mirror, 1 circular");
    TORCH_CHECK(T >= 1 && windows.size(2) >= window_length(T, method) && windows.size(2) < (int64_t(1) << 30),
                "windows: rows of at least crt_window_length(T, method) and below 2^30 bytes");
    TORCH_CHECK(offsets.is_cuda() && offsets.device() == s_planes.device() && offsets.scalar_type() == torch::kInt32 &&
                    offsets.is_contiguous(), "offsets: int32 on the device of s_planes");
    TORCH_CHECK(nc >= 1 && nc <= kOzakiMaxReduction && nc <= T, "at most ", kOzakiMaxReduction, " samples");
    TORCH_CHECK(bits >= 1 && bits <= crt_bits_for(int(n_moduli), nc), "bits outside the range of the moduli");
    const int64_t kw = int64_t(row_series.size()), tb = offsets.numel(), n_series = windows.size(1);
    TORCH_CHECK(kw >= 1 && kw <= kWindowMaxRows && int64_t(row_delta.size()) == kw, "row_series and row_delta: 1 .. ",
                kWindowMaxRows, " rows of a target");
    WindowRows wr{};
    wr.offsets = offsets.data_ptr<int32_t>();
    wr.tb = tb;
    wr.cols0 = cols0;
    wr.Lp = windows.size(2);
    wr.P = window_period(T, method);
    wr.kw = int(kw);
    for (int64_t a = 0; a < kw; ++a) {
        TORCH_CHECK(row_series[size_t(a)] < n_series && (row_series[size_t(a)] >= 0 || tb <= n_series),
                    "row_series outside the window planes");
        TORCH_CHECK(cols0 + row_delta[size_t(a)] >= 0 && cols0 + row_delta[size_t(a)] + nc <= T,
                    "the samples of a row must stay within the series");
        wr.series[a] = row_series[size_t(a)];
        wr.delta[a] = row_delta[size_t(a)];
    }
    const int64_t ns = s_expo.numel(), nr = tp_expo.numel();
    TORCH_CHECK(nr == kw * tb, "tp_expo: one exponent for each of the kw tb rows");
    TORCH_CHECK(round16(std::max<int64_t>(ns, 1)) == s_planes.size(1), "exponents and planes disagree");
    const c10::cuda::CUDAGuard guard(s_planes.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(s_planes.device().index()).stream();
    crt_tables(int(s_planes.device().index()));
    int major = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, int(s_planes.device().index())));
    OzakiBuffers o;
    o.crt = true;
    o.slices = int(n_moduli);
    o.group = int(n_moduli);
    o.bits = int(bits);
    o.nsp = s_planes.size(1);
    o.rows_pad = o.rows_cap = round16(std::max<int64_t>(nr, 1));
    o.ncp_max = round16(nc);
    o.crt_tile = o.nsp;
    o.s_slices = s_planes;
    o.product = torch::empty({n_moduli * o.rows_pad * o.crt_tile}, s_planes.options().dtype(torch::kInt32));
    o.expo = torch::cat({s_expo.to(torch::kInt32), tp_expo.to(torch::kInt32)}).contiguous();
    auto G = torch::zeros({ns, nr}, s_planes.options().dtype(torch::kFloat64));
    if (ns && nr) {
        const int64_t ncp = round16(nc), nst = o.nsp;
        window_gemm(stream, major, windows.data_ptr<int8_t>(), n_series * wr.Lp, wr, nr, s_planes.data_ptr<int8_t>(),
                    o.nsp * ncp, o.nsp, ncp, nst, int(n_moduli), o.product.data_ptr<int32_t>(), o.rows_pad);
        launch_crt_combine(stream, o.product.data_ptr<int32_t>(), int(n_moduli), 0, ns, nst, nr, o.rows_pad,
                           o.expo.data_ptr<int>(), o.expo.data_ptr<int>() + ns, 2 * int(bits), nr,
                           G1Layout{ns, 1, ns * nr, 1, nr, nr}, G.data_ptr<double>());
    }
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return G;
}

// Whether the window products serve n_sources sources on a device (the fixed rule of window_gemm; no timing): every
// source count from sm_80 on, fewer than kWindowSourcesSm75 on sm_75 (a caller that keeps the gathered rows there gets
// the same bits).
bool crt_window_route(int64_t device_index, int64_t n_sources) {
    int major = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, int(device_index)));
    return major >= 8 || round16(std::max<int64_t>(n_sources, 1)) < kWindowSourcesSm75;
}

// Length of a row of window planes for series of T samples: the period of the method (mirror 2 T, circular T) and
// its continuation for the reads across its end.
int64_t crt_window_length(int64_t T, int64_t method) {
    TORCH_CHECK(T >= 1, "T must be positive");
    TORCH_CHECK(method == 0 || method == 1, "method: 0 mirror, 1 circular");
    return window_length(T, method);
}

// Columns T .. Lp - 1 of window planes (n_moduli, rows, Lp) from their columns 0 .. T - 1: the periodic sequence of
// method 0 (mirror, [x, reversed(x)] repeated) or 1 (circular, x repeated).
void crt_window_fill(torch::Tensor windows, int64_t T, int64_t method) {
    TORCH_CHECK(windows.is_cuda() && windows.scalar_type() == torch::kInt8 && windows.dim() == 3 &&
                    windows.is_contiguous(), "windows: (n_moduli, rows, Lp) int8 CUDA tensor");
    TORCH_CHECK(method == 0 || method == 1, "method: 0 mirror, 1 circular");
    TORCH_CHECK(T >= 1 && windows.size(2) >= window_length(T, method),
                "windows: rows of at least crt_window_length(T, method)");
    const int64_t rows = windows.size(0) * windows.size(1), Lp = windows.size(2);
    if (rows == 0) return;
    const c10::cuda::CUDAGuard guard(windows.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(windows.device().index()).stream();
    const dim3 grid(unsigned(std::min<int64_t>((Lp - T + kThreads - 1) / kThreads, 64)),
                    unsigned(std::min<int64_t>(rows, 65535)));
    window_fill_kernel<<<grid, kThreads, 0, stream>>>(windows.data_ptr<int8_t>(), rows, T, Lp, int(method));
    GTE_CUDA_CHECK(cudaGetLastError());
}

// Largest bits of the CRT path for n moduli and chunks of at most K samples (the rule of compute).
int64_t crt_bits_of(int64_t n_moduli, int64_t K) {
    TORCH_CHECK(n_moduli >= 2 && n_moduli <= kMaxModuli, "n_moduli must be in [2, ", kMaxModuli, "]");
    return crt_bits_for(int(n_moduli), K);
}

// The device memory that the cuBLAS handle of a call takes on device `device_index` outside the allocator of PyTorch
// (its default workspace and its state; 66 MiB with cuBLAS 13 on an RTX PRO 6000), as the drop of the free memory
// around the creation of a handle of `gemm_path` (BlasHandle), the device idle before and after. Every native call of
// this module holds one handle while it runs (gaussian_te.blas_handle_bytes counts it once in the plans).
int64_t blas_handle_bytes(int64_t device_index, int64_t gemm_path) {
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device_index)));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(c10::DeviceIndex(device_index)).stream();
    size_t before = 0, after = 0, total = 0;
    GTE_CUDA_CHECK(cudaDeviceSynchronize());
    GTE_CUDA_CHECK(cudaMemGetInfo(&before, &total));
    {
        BlasHandle blas(stream, gemm_path);
        GTE_CUDA_CHECK(cudaDeviceSynchronize());
        GTE_CUDA_CHECK(cudaMemGetInfo(&after, &total));
    }
    return before > after ? int64_t(before - after) : 0;
}

// Device facts for the path choice (queried, never guessed): compute capability, name, SM count, shared memory
// opt-in, memory, driver / runtime / cuBLAS versions.
pybind11::dict device_info(int64_t device_index) {
    cudaDeviceProp prop;
    GTE_CUDA_CHECK(cudaGetDeviceProperties(&prop, int(device_index)));
    int optin = 0, driver = 0, runtime = 0, blas_version = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, int(device_index)));
    GTE_CUDA_CHECK(cudaDriverGetVersion(&driver));
    GTE_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    {
        // (the version of cuBLAS from the library, without a handle: no device memory, so the facts of a device
        // with little free memory are read as on any other; major x 10000 + minor x 100 + patch, the value of
        // cublasGetVersion, 130401 for cuBLAS 13.4)
        int major = 0, minor = 0, patch = 0;
        blas_check(cublasGetProperty(MAJOR_VERSION, &major), "cublasGetProperty");
        blas_check(cublasGetProperty(MINOR_VERSION, &minor), "cublasGetProperty");
        blas_check(cublasGetProperty(PATCH_LEVEL, &patch), "cublasGetProperty");
        blas_version = major * 10000 + minor * 100 + patch;
    }
    pybind11::dict d;
    d["name"] = std::string(prop.name);
    d["major"] = prop.major;
    d["minor"] = prop.minor;
    d["sm_count"] = prop.multiProcessorCount;
    d["smem_optin"] = optin;
    d["total_memory"] = int64_t(prop.totalGlobalMem);
    d["driver_version"] = driver;
    d["runtime_version"] = runtime;
    d["cublas_version"] = blas_version;
    d["cublas_header_version"] = int(CUBLAS_VER_MAJOR * 10000 + CUBLAS_VER_MINOR * 100 + CUBLAS_VER_PATCH);
    return d;
}

// Test entry: count of div_by results that differ from x / d over n pairs (and the first example).
std::tuple<int64_t, std::vector<double>> division_check(int64_t n, int64_t seed, int64_t lo, int64_t hi, int64_t device_index) {
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device_index)));
    auto dev = torch::Device(torch::kCUDA, c10::DeviceIndex(device_index));
    auto bad = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto ex = torch::zeros({4}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(c10::DeviceIndex(device_index)).stream();
    division_check_kernel<<<4096, 256, 0, stream>>>(n, uint64_t(seed), int(lo), int(hi),
                                                    reinterpret_cast<unsigned long long*>(bad.data_ptr<int64_t>()),
                                                    ex.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto e = ex.cpu();
    return {bad.cpu().item<int64_t>(), std::vector<double>(e.data_ptr<double>(), e.data_ptr<double>() + 4)};
}

#include "gaussian_te_multivariate.cuh"
#include "gaussian_te_multivariate_p_values.cuh"
#include "gaussian_te_degenerate.cuh"
#include "degenerate_field.cuh"
#include "histogram_te_multivariate.cuh"

}  // namespace

// ---------------------------------------------------------------- analytic p-values (gaussian_te_bartlett.h)
// The periodograms and the pair p-values of the rule on the device, with the arithmetic of the CPU extension (the
// same functions of gaussian_te_bartlett.h, each value in the same order), so the same series give the same bits.
namespace bartlett_device {

namespace bt = gaussian_te::bartlett;

constexpr int kThreads = 256;
constexpr int kTileTargets = 32, kTileSources = 8;           // a block of the pair kernel: 32 targets x 8 sources

__global__ void twiddle_kernel(int64_t half, int p, double* wr, double* wi) {
    const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < half) bt::twiddle(j, p, wr[j], wi[j]);
}

// The FFT of n values (zero-padded to L) of one row into re, im (length L) by the threads of a block. The twiddle
// W_L^j is the entry j (Lt / L) of the table of length Lt / 2 (the same bits: the same factors in the same order).
__device__ void block_fft(const double* v, int64_t n, int64_t L, int64_t Lt, const double* wr, const double* wi,
                          double* re, double* im) {
    const int p = bt::log2_of(L);
    for (int64_t i = threadIdx.x; i < L; i += blockDim.x) {
        re[i] = 0.0;
        im[i] = 0.0;
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) re[bt::bit_reverse(i, p)] = v[i];
    __syncthreads();
    const int64_t stride = Lt / L;
    for (int64_t half = 1; half < L; half <<= 1) {
        for (int64_t b = threadIdx.x; b < L / 2; b += blockDim.x) {
            int64_t top, bottom, j;
            bt::butterfly_of(b, half, L, top, bottom, j);
            bt::butterfly(re, im, top, bottom, wr[j * stride], wi[j * stride]);
        }
        __syncthreads();
    }
}

// The FixedSum of v[i] v[i], i < n, by the threads of a block (each block of kBlock terms by one thread, the block
// sums in order by thread 0); every thread returns it.
__device__ double block_square_sum(const double* v, int64_t n, double* sums, int64_t max_blocks) {
    __shared__ double result;
    const int64_t nb = (n + bt::kBlock - 1) / bt::kBlock;
    for (int64_t b0 = 0; b0 < nb; b0 += max_blocks) {
        const int64_t b1 = b0 + max_blocks < nb ? b0 + max_blocks : nb;
        for (int64_t b = b0 + threadIdx.x; b < b1; b += blockDim.x) {
            double s = 0.0;
            const int64_t e = (b + 1) * bt::kBlock < n ? (b + 1) * bt::kBlock : n;
            for (int64_t i = b * bt::kBlock; i < e; ++i) s = s + v[i] * v[i];
            sums[b - b0] = s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            double t = b0 == 0 ? 0.0 : result;
            for (int64_t b = b0; b < b1; ++b) t = t + sums[b - b0];
            result = t;
        }
        __syncthreads();
    }
    if (nb == 0) {
        if (threadIdx.x == 0) result = 0.0;
        __syncthreads();
    }
    const double out = result;
    __syncthreads();
    return out;
}

// One block per row of series (rows r0 .. r0 + gridDim.x): the pooled normalized periodogram (A, rows x K) and those
// of the segments of more than one sample (As, rows x Ks). seg: (samples, first sample) of each segment; sseg:
// (N_g, L_g, offset, K_g, first sample) of each segment of more than one sample.
__global__ void periodogram_kernel(const double* series, int64_t N, int n_seg, const int64_t* seg, int64_t L, int64_t K,
                                   const double* wr, const double* wi, int n_sseg, const int64_t* sseg, int64_t Ks,
                                   double* work, int64_t Lw, double* sums, int64_t max_blocks, double* A, double* As,
                                   int64_t r0) {
    const int64_t row = r0 + blockIdx.x;
    const double* v = series + row * N;
    double* re = work + int64_t(blockIdx.x) * 2 * Lw;
    double* im = re + Lw;
    double* bs = sums + int64_t(blockIdx.x) * max_blocks;
    double* P = A + row * K;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) P[k] = 0.0;
    __syncthreads();
    for (int g = 0; g < n_seg; ++g) {
        const int64_t n = seg[2 * g], first = seg[2 * g + 1];
        if (!n) continue;
        block_fft(v + first, n, L, L, wr, wi, re, im);
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) P[k] = P[k] + (re[k] * re[k] + im[k] * im[k]);
        __syncthreads();
    }
    const double sv = block_square_sum(v, N, bs, max_blocks);
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) P[k] = sv > 0.0 ? P[k] / sv : 0.0;
    __syncthreads();
    for (int g = 0; g < n_sseg; ++g) {
        const int64_t* d = sseg + 5 * g;
        const double* w = v + d[4];
        block_fft(w, d[0], d[1], L, wr, wi, re, im);
        const double sg = block_square_sum(w, d[0], bs, max_blocks);
        double* Q = As + row * Ks + d[2];
        for (int64_t k = threadIdx.x; k < d[3]; k += blockDim.x) {
            const double pk = re[k] * re[k] + im[k] * im[k];
            Q[k] = sg > 0.0 ? pk / sg : 0.0;
        }
        __syncthreads();
    }
}

// S of each source row and lag difference: the FixedSum over k of w_k (A_s(k) c_k(D)), divided by L.
__global__ void source_lag_kernel(const double* AsT, int64_t ns, int64_t K, int64_t L, const double* wr, int nd,
                                  const int64_t* D, double* S) {
    const int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= ns * nd) return;
    const int64_t i = at / nd;
    const int d = int(at - i * nd);
    bt::FixedSum sum;
    for (int64_t k = 0; k < K; ++k)
        sum.add(bt::frequency_weight(k, L / 2) * (AsT[k * ns + i] * bt::cos_weight(wr, k, D[d], L)));
    S[i * nd + d] = sum.value() / double(L);
}

struct PairArgs {
    const double* AeT;           // K x nt
    const double* AsT;           // K x ns
    const double* AesT;          // Ks x nt
    const double* AssT;          // Ks x ns
    int64_t nt, ns, K, L, N;
    int n_sseg;
    const int64_t* sseg;         // (N_g, L_g, offset, K_g, first sample)
    const double* wr;            // W_L^j, j < L / 2 (real parts)
    int nd;
    const int64_t* D;
    int n_lags;
    const int* diff_index;
    const double* S;             // ns x nd
    const double* r;             // ns x nt
    const double* code;          // ns x nt
    const int64_t* src;          // ns
    int64_t g0;
    double q;
    int64_t tau;
    bool several;
    double* p;                   // ns x nt
    double* details;             // ns x nt x kDetails, or null
};

// The tiles of a block of the pair kernel in shared memory (one set for every range of the block): the values of the
// periodograms, their squares and the frequency weights, made once for the block instead of once for each pair
// (the same products, so the same bits), and the lag weights.
struct PairTiles {
    double ae[bt::kBlock][kTileTargets], ae2[bt::kBlock][kTileTargets];
    double as[bt::kBlock][kTileSources], as2[bt::kBlock][kTileSources];
    double w[bt::kBlock];
    double c[bt::kBlock][bt::kMaxDifferences];
};

// The sums of one frequency range of a pair (FixedSum in blocks of kBlock = the tile of 64 frequencies), F and V and,
// with lags, the lag sums G; the tiles of the block in shared memory.
template <bool Lags>
__device__ void pair_sums(const PairArgs& a, PairTiles& tiles, const double* AeT, const double* AsT, int64_t K,
                          int64_t L, int64_t j, int64_t i, double& F, double& V, double* G) {
    auto& s_ae = tiles.ae;
    auto& s_ae2 = tiles.ae2;
    auto& s_as = tiles.as;
    auto& s_as2 = tiles.as2;
    auto& s_w = tiles.w;
    auto& s_c = tiles.c;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * kTileTargets + tx;
    const int64_t jb = int64_t(blockIdx.x) * kTileTargets, ib = int64_t(blockIdx.y) * kTileSources;
    const bool live = j < a.nt && i < a.ns;
    const int64_t half = L / 2;
    double tF = 0.0, tV = 0.0, tG[bt::kMaxDifferences];
    for (int d = 0; d < bt::kMaxDifferences; ++d) tG[d] = 0.0;
    for (int64_t k0 = 0; k0 < K; k0 += bt::kBlock) {
        const int64_t width = K - k0 < bt::kBlock ? K - k0 : bt::kBlock;
        for (int idx = tid; idx < bt::kBlock * kTileTargets; idx += kTileTargets * kTileSources) {
            const int kk = idx / kTileTargets, jj = idx % kTileTargets;
            const double v = (kk < width && jb + jj < a.nt) ? AeT[(k0 + kk) * a.nt + jb + jj] : 0.0;
            s_ae[kk][jj] = v;
            s_ae2[kk][jj] = v * v;
        }
        for (int idx = tid; idx < bt::kBlock * kTileSources; idx += kTileTargets * kTileSources) {
            const int kk = idx / kTileSources, ii = idx % kTileSources;
            const double v = (kk < width && ib + ii < a.ns) ? AsT[(k0 + kk) * a.ns + ib + ii] : 0.0;
            s_as[kk][ii] = v;
            s_as2[kk][ii] = v * v;
        }
        for (int kk = tid; kk < bt::kBlock; kk += kTileTargets * kTileSources)
            s_w[kk] = bt::frequency_weight(k0 + kk, half);
        if (Lags)
            for (int idx = tid; idx < bt::kBlock * a.nd; idx += kTileTargets * kTileSources) {
                const int kk = idx / a.nd, d = idx % a.nd;
                s_c[kk][d] = kk < width ? bt::cos_weight(a.wr, k0 + kk, a.D[d], L) : 0.0;
            }
        __syncthreads();
        if (live) {
            double bF = 0.0, bV = 0.0, bG[bt::kMaxDifferences];
            for (int d = 0; d < bt::kMaxDifferences; ++d) bG[d] = 0.0;
            // the weight w is 1 or 2, so w x (a product) is exact and the fused multiply-add rounds once, as the
            // addition of that exact product does: the same bits as w * prod + b in two operations
            for (int kk = 0; kk < width; ++kk) {
                const double w = s_w[kk], ae = s_ae[kk][tx], as = s_as[kk][ty];
                const double prod = ae * as;
                bF = fma(w, prod, bF);
                bV = fma(w, s_ae2[kk][tx] * s_as2[kk][ty], bV);
                if (Lags)
                    for (int d = 0; d < a.nd; ++d) bG[d] = fma(w, prod * s_c[kk][d], bG[d]);
            }
            tF = tF + bF;
            tV = tV + bV;
            if (Lags)
                for (int d = 0; d < a.nd; ++d) tG[d] = tG[d] + bG[d];
        }
        __syncthreads();
    }
    F = tF;
    V = tV;
    if (Lags)
        for (int d = 0; d < a.nd; ++d) G[d] = tG[d];
}

template <bool Lags>
__global__ void pair_kernel(PairArgs a) {
    const int64_t j = int64_t(blockIdx.x) * kTileTargets + threadIdx.x;
    const int64_t i = int64_t(blockIdx.y) * kTileSources + threadIdx.y;
    __shared__ PairTiles tiles;
    double F, V, G[bt::kMaxDifferences];
    pair_sums<Lags>(a, tiles, a.AeT, a.AsT, a.K, a.L, j, i, F, V, G);
    double seg_f = -bt::infinity(), seg_nu = bt::infinity();
    for (int g = 0; g < a.n_sseg; ++g) {
        const int64_t* d = a.sseg + 5 * g;
        double Fg, Vg;
        pair_sums<false>(a, tiles, a.AesT + d[2] * a.nt, a.AssT + d[2] * a.ns, d[3], d[1], j, i, Fg, Vg, nullptr);
        const double fg = Fg / double(d[1]), vg = Vg / (double(d[0]) * double(d[1]));
        const double nu = vg > 0.0 ? ((2.0 * fg) * fg) / vg : bt::infinity();
        if (fg > seg_f) seg_f = fg;
        if (nu < seg_nu) seg_nu = nu;
    }
    if (!(j < a.nt && i < a.ns)) return;
    double* info = a.details ? a.details + (i * a.nt + j) * bt::kDetails : nullptr;
    if (a.src[i] == a.g0 + j) {
        a.p[i * a.nt + j] = 1.0;
        if (info)
            for (int t = 0; t < bt::kDetails; ++t) info[t] = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    bt::PairSums sums;
    sums.F0 = F / double(a.L);
    sums.V = V / (double(a.N) * double(a.L));
    sums.segment_f = seg_f;
    sums.segment_nu = seg_nu;
    for (int d = 0; d < bt::kMaxDifferences; ++d) sums.G[d] = Lags && d < a.nd ? G[d] / double(a.L) : 0.0;
    a.p[i * a.nt + j] = bt::pair_p_value(sums, a.several, a.n_lags, a.diff_index, a.S + i * a.nd, a.r[i * a.nt + j],
                                         a.code[i * a.nt + j], double(a.N), a.q, a.tau, nullptr, info);
}

// (samples, first sample) of each segment and the table of the segments of more than one sample.
void segment_tables(const torch::Tensor& counts_t, int64_t span, int64_t& N, int64_t& L, int64_t& K, int64_t& Ks,
                    std::vector<int64_t>& seg, std::vector<int64_t>& sseg) {
    auto c = counts_t.to(torch::kInt64).contiguous();
    TORCH_CHECK(c.dim() == 1 && c.numel() >= 1, "counts must be a non-empty 1-D tensor");
    N = 0;
    int64_t longest = 0;
    seg.clear();
    for (int64_t g = 0; g < c.numel(); ++g) {
        const int64_t v = c.data_ptr<int64_t>()[g];
        TORCH_CHECK(v >= 0, "counts must be >= 0");
        seg.push_back(v);
        seg.push_back(N);
        N += v;
        longest = std::max(longest, v);
    }
    TORCH_CHECK(N >= 1, "the series hold no sample");
    L = bt::padded_length(2 * longest + span);
    K = L / 2 + 1;
    Ks = 0;
    sseg.clear();
    if (c.numel() > 1)
        for (int64_t g = 0; g < c.numel(); ++g)
            if (seg[2 * g] > 1) {
                const int64_t Lg = bt::padded_length(2 * seg[2 * g] + span);
                sseg.insert(sseg.end(), {seg[2 * g], Lg, Ks, Lg / 2 + 1, seg[2 * g + 1]});
                Ks += Lg / 2 + 1;
            }
}

torch::Tensor twiddle_table(int64_t L, const torch::Device& device, torch::Tensor* imag) {
    const int64_t half = std::max<int64_t>(1, L / 2);
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
    torch::Tensor wr = torch::ones({half}, opts), wi = torch::zeros({half}, opts);
    if (L >= 2) {
        auto stream = c10::cuda::getCurrentCUDAStream(device.index());
        twiddle_kernel<<<unsigned((half + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
            L / 2, bt::log2_of(L), wr.data_ptr<double>(), wi.data_ptr<double>());
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    if (imag) *imag = wi;
    return wr;
}

}  // namespace bartlett_device

// The normalized periodograms of the rows of series (rows x N, float64 on a CUDA device), as bartlett_periodograms of
// the CPU extension (the same bits): (pooled rows x K, segments rows x Ks). work_rows: rows of one launch (the work
// space holds 2 L float64 for each).
std::vector<torch::Tensor> bartlett_periodograms(torch::Tensor series, torch::Tensor counts, int64_t span,
                                                 int64_t work_rows) {
    namespace bd = bartlett_device;
    namespace bt = gaussian_te::bartlett;
    TORCH_CHECK(series.is_cuda() && series.dim() == 2 && series.scalar_type() == torch::kFloat64,
                "series must be a 2-D float64 CUDA tensor");
    const c10::cuda::CUDAGuard guard(series.device());
    int64_t N, L, K, Ks;
    std::vector<int64_t> seg, sseg;
    bd::segment_tables(counts, span, N, L, K, Ks, seg, sseg);
    TORCH_CHECK(series.size(1) == N, "series must hold the samples of counts");
    auto x = series.contiguous();
    const int64_t rows = x.size(0);
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(series.device());
    torch::Tensor A = torch::zeros({rows, K}, opts), As = torch::zeros({rows, Ks}, opts);
    if (!rows) return {A, As};
    torch::Tensor wi;
    torch::Tensor wr = bd::twiddle_table(L, series.device(), &wi);
    auto iopts = torch::TensorOptions().dtype(torch::kInt64);
    torch::Tensor seg_d = torch::from_blob(seg.data(), {int64_t(seg.size())}, iopts).to(series.device());
    torch::Tensor sseg_d =
        sseg.empty() ? torch::zeros({1}, iopts.device(series.device()))
                     : torch::from_blob(sseg.data(), {int64_t(sseg.size())}, iopts).to(series.device());
    const int64_t chunk = std::max<int64_t>(1, std::min(rows, work_rows));
    const int64_t max_blocks = std::min<int64_t>((N + bt::kBlock - 1) / bt::kBlock, 1 << 16);
    torch::Tensor work = torch::empty({chunk, 2 * L}, opts), sums = torch::empty({chunk, max_blocks}, opts);
    auto stream = c10::cuda::getCurrentCUDAStream(series.device().index());
    for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        const int64_t nr = std::min(chunk, rows - r0);
        bd::periodogram_kernel<<<unsigned(nr), bd::kThreads, 0, stream>>>(
            x.data_ptr<double>(), N, int(seg.size() / 2), seg_d.data_ptr<int64_t>(), L, K, wr.data_ptr<double>(),
            wi.data_ptr<double>(), int(sseg.size() / 5), sseg_d.data_ptr<int64_t>(), Ks, work.data_ptr<double>(), L,
            sums.data_ptr<double>(), max_blocks, A.data_ptr<double>(), Ks ? As.data_ptr<double>() : nullptr, r0);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    return {A, As};
}

// The analytic p-values of a block of pairs on the device, as bartlett_p_values of the CPU extension (the same bits):
// the transposed periodograms Ae (K x nt), As (K x ns), Aes (Ks x nt), Ass (Ks x ns), r and code (ns x nt), sources
// (ns, int64) on one CUDA device; counts, lags on the host.
torch::Tensor bartlett_p_values(torch::Tensor Ae, torch::Tensor As, torch::Tensor Aes, torch::Tensor Ass,
                                torch::Tensor r, torch::Tensor code, torch::Tensor sources, int64_t g0,
                                torch::Tensor counts, int64_t q, int64_t tau, torch::Tensor lags,
                                torch::Tensor details) {
    namespace bd = bartlett_device;
    namespace bt = gaussian_te::bartlett;
    for (const auto* t : {&Ae, &As, &Aes, &Ass, &r, &code})
        TORCH_CHECK(t->is_cuda() && t->dim() == 2 && t->scalar_type() == torch::kFloat64 && t->is_contiguous() &&
                        t->device() == Ae.device(),
                    "periodograms, r and code must be contiguous 2-D float64 tensors on one CUDA device");
    TORCH_CHECK(sources.is_cuda() && sources.scalar_type() == torch::kInt64 && sources.device() == Ae.device(),
                "sources must be an int64 tensor on the device of the periodograms");
    const c10::cuda::CUDAGuard guard(Ae.device());
    auto l = lags.to(torch::kInt64).contiguous();
    const int m = int(l.numel());
    TORCH_CHECK(m >= 1 && m <= gaussian_te::kMaxSourceLags, "source_lags must hold 1 to 4 lags");
    const int64_t* lv = l.data_ptr<int64_t>();
    int64_t lo = lv[0], hi = lv[0];
    for (int a = 0; a < m; ++a) {
        lo = std::min(lo, lv[a]);
        hi = std::max(hi, lv[a]);
    }
    std::vector<int64_t> D;
    for (int a = 0; a < m; ++a)
        for (int b = a + 1; b < m; ++b) {
            const int64_t d = lv[b] > lv[a] ? lv[b] - lv[a] : lv[a] - lv[b];
            TORCH_CHECK(d > 0, "source lags must be distinct");
            if (std::find(D.begin(), D.end(), d) == D.end()) D.push_back(d);
        }
    std::sort(D.begin(), D.end());
    std::vector<int> diff_index(m * m, 0);
    for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b)
            if (a != b) {
                const int64_t d = lv[b] > lv[a] ? lv[b] - lv[a] : lv[a] - lv[b];
                diff_index[a * m + b] = int(std::find(D.begin(), D.end(), d) - D.begin());
            }
    int64_t N, L, K, Ks;
    std::vector<int64_t> seg, sseg;
    bd::segment_tables(counts, hi - lo, N, L, K, Ks, seg, sseg);
    const int64_t nt = Ae.size(1), ns = As.size(1);
    TORCH_CHECK(Ae.size(0) == K && As.size(0) == K, "the pooled periodograms must have K rows");
    TORCH_CHECK(sseg.empty() || (Aes.size(0) == Ks && Ass.size(0) == Ks && Aes.size(1) == nt && Ass.size(1) == ns),
                "the segment periodograms must have Ks rows");
    TORCH_CHECK(r.size(0) == ns && r.size(1) == nt && code.size(0) == ns && code.size(1) == nt &&
                sources.numel() == ns, "r and code must be (sources x targets), one variable for each source row");
    const auto dev = Ae.device();
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    auto iopts = torch::TensorOptions().dtype(torch::kInt64);
    torch::Tensor p = torch::ones({ns, nt}, opts);
    if (!ns || !nt) return p;
    const int nd = int(D.size());
    torch::Tensor wr = nd ? bd::twiddle_table(L, dev, nullptr) : torch::zeros({1}, opts);
    torch::Tensor D_d = nd ? torch::from_blob(D.data(), {nd}, iopts).to(dev) : torch::zeros({1}, iopts.device(dev));
    torch::Tensor idx_d = torch::from_blob(diff_index.data(), {m * m}, torch::TensorOptions().dtype(torch::kInt32))
                              .to(dev);
    torch::Tensor sseg_d = sseg.empty() ? torch::zeros({1}, iopts.device(dev))
                                        : torch::from_blob(sseg.data(), {int64_t(sseg.size())}, iopts).to(dev);
    torch::Tensor S = torch::zeros({std::max<int64_t>(1, ns * nd)}, opts);
    auto stream = c10::cuda::getCurrentCUDAStream(dev.index());
    if (nd) {
        bd::source_lag_kernel<<<unsigned((ns * nd + bd::kThreads - 1) / bd::kThreads), bd::kThreads, 0, stream>>>(
            As.data_ptr<double>(), ns, K, L, wr.data_ptr<double>(), nd, D_d.data_ptr<int64_t>(),
            S.data_ptr<double>());
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    bd::PairArgs a;
    a.AeT = Ae.data_ptr<double>();
    a.AsT = As.data_ptr<double>();
    a.AesT = sseg.empty() ? nullptr : Aes.data_ptr<double>();
    a.AssT = sseg.empty() ? nullptr : Ass.data_ptr<double>();
    a.nt = nt;
    a.ns = ns;
    a.K = K;
    a.L = L;
    a.N = N;
    a.n_sseg = int(sseg.size() / 5);
    a.sseg = sseg_d.data_ptr<int64_t>();
    a.wr = wr.data_ptr<double>();
    a.nd = nd;
    a.D = D_d.data_ptr<int64_t>();
    a.n_lags = m;
    a.diff_index = idx_d.data_ptr<int>();
    a.S = S.data_ptr<double>();
    a.r = r.data_ptr<double>();
    a.code = code.data_ptr<double>();
    a.src = sources.data_ptr<int64_t>();
    a.g0 = g0;
    a.q = double(q);
    a.tau = tau;
    a.several = seg.size() / 2 > 1;
    a.p = p.data_ptr<double>();
    // details (tests): an (ns x nt x kDetails) float64 device tensor that receives f, nu, df, F(0) and V of every pair
    TORCH_CHECK(details.numel() == 0 || (details.is_cuda() && details.device() == dev &&
                                         details.scalar_type() == torch::kFloat64 && details.is_contiguous() &&
                                         details.numel() == ns * nt * bt::kDetails),
                "details must be a contiguous float64 tensor of (sources x targets x 5) values on the device");
    a.details = details.numel() ? details.data_ptr<double>() : nullptr;
    const dim3 grid(unsigned((nt + bd::kTileTargets - 1) / bd::kTileTargets),
                    unsigned((ns + bd::kTileSources - 1) / bd::kTileSources));
    const dim3 block(bd::kTileTargets, bd::kTileSources);
    TORCH_CHECK(grid.y <= 65535, "at most 524,280 source rows in one call");
    if (nd)
        bd::pair_kernel<true><<<grid, block, 0, stream>>>(a);
    else
        bd::pair_kernel<false><<<grid, block, 0, stream>>>(a);
    GTE_CUDA_CHECK(cudaGetLastError());
    return p;
}

// Page-locks host memory for every device (portable) so that the staging copies a chunk straight from it; returns the
// CUDA error code (0: registered) and clears it, so that a refused registration leaves no pending error behind.
int64_t host_register(int64_t ptr, int64_t bytes) {
    const cudaError_t err = cudaHostRegister(reinterpret_cast<void*>(ptr), size_t(bytes), cudaHostRegisterPortable);
    if (err != cudaSuccess) cudaGetLastError();
    return int64_t(err);
}

int64_t host_unregister(int64_t ptr) {
    const cudaError_t err = cudaHostUnregister(reinterpret_cast<void*>(ptr));
    if (err != cudaSuccess) cudaGetLastError();
    return int64_t(err);
}

// (the kernels of this module, whose stack growth its plans count: kernel_stack.h; the kernels whose frame exceeds
// 1,024 bytes on some GPU belong to stack groups, counted only by the stages that launch them: pair_stack_groups)
TENEX_KERNEL_STACK_MODULE(row_exponent_kernel);
TENEX_KERNEL_STACK_GROUP(pair_block_kernel<gaussian_te::kMaxConditioningFast>, tenex_stack::groups::kGaussianLagPairs);
TENEX_KERNEL_STACK_GROUP(wide_pair_block_kernel<gaussian_te::kMaxConditioning>,
                         tenex_stack::groups::kGaussianWidePairs);
TENEX_KERNEL_STACK_GROUP(wide_pair_kernel<gaussian_te::kMaxConditioning>, tenex_stack::groups::kGaussianWidePairs);
TENEX_KERNEL_STACK_GROUP(multivariate_scores<double>, tenex_stack::groups::kGaussianMultivariateScores);
TENEX_KERNEL_STACK_GROUP(multivariate_scores<float>, tenex_stack::groups::kGaussianMultivariateScores);

#include "kernel_code_bindings.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(module);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(module, true, true);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    module.def("thread_join_counts", [] { return tenex_threads::thread_join_counts(); },
               "The threads that the pools of this extension started and joined in this process so far, (started, joined): after a call that returned or raised, every started thread was joined (for the tests).");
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
            groups["lag_pairs"] = tenex_stack::groups::kGaussianLagPairs;
            groups["wide_pairs"] = tenex_stack::groups::kGaussianWidePairs;
            groups["multivariate_scores"] = tenex_stack::groups::kGaussianMultivariateScores;
            return groups;
        },
        "The stack groups of the kernels of this module (kernel_stack_stage.h tenex_stack::groups).");
    module.def(
        "pair_stack_groups",
        [](int64_t lags, int64_t k, int64_t mc) {
            return static_cast<int64_t>(pair_stack_groups(lags, k, mc));
        },
        pybind11::arg("lags"), pybind11::arg("k"), pybind11::arg("mc"),
        "The stack group of the pair kernel that a call launches for source blocks of `lags` lags and a conditioning "
        "set of k + mc values (0: a kernel of no group).");
    // The stage state of the launch reserve (kernel_stack_bindings.h; for the tests).
    tenex_stack::define_stage_bindings(module, +[](int64_t device) -> int64_t {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::stage_kernel_stack_growth());
    });
    module.def("multivariate", &multivariate, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Conditional Gaussian TE and optional network deconvolution of segmented count series on CUDA "
               "(exact_form: the exact form for the whole call; false: the default form)",
               pybind11::arg("counts"), pybind11::arg("sources"), pybind11::arg("tau"), pybind11::arg("burn_in"),
               pybind11::arg("half_life"), pybind11::arg("n_components"), pybind11::arg("pca_rows"),
               pybind11::arg("deconvolve"), pybind11::arg("output_float64"), pybind11::arg("gemm_float32"),
               pybind11::arg("device_index"), pybind11::arg("batch_cells"), pybind11::arg("deconvolution_scale"),
               pybind11::arg("exact_form") = false, pybind11::arg("target_begin") = 0,
               pybind11::arg("target_end") = -1);
    module.def("multivariate_nd", &multivariate_nd, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Deconvolve gathered source-by-target correlations on CUDA");
    module.def("multivariate_p_values", &multivariate_p_values_cuda,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the p-values of TNX-mGTE on a CUDA device: (p-values, tested pairs, plan report)");
    module.def("multivariate_p_values_setup", &multivariate_p_values_setup,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "makes the setup that the scores of a TNX-mGTE call keep (kernels, a cuBLAS handle of the pool) before "
               "the plan of its p-values; whether a handle was made");
    module.def("multivariate_p_values_drop_handle", &multivariate_p_values_drop_handle,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "destroys one cuBLAS handle of the pool of the device; whether there was one");
    module.def("multivariate_p_values_load", &multivariate_p_values_load,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "loads the kernels of the TNX-mGTE p-values: (local bytes of a thread, local bytes of the device)");
    module.def("multivariate_eigen", &multivariate_eigen, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the largest count eigenvalues (ascending) and unit eigenvectors of a symmetric float64 CUDA matrix by "
               "the eigensolver of mGTE (tests)");
    module.def("multivariate_handles_made", [] { return MultivariateBlas::handles_made().load(); },
               "tests: the cuBLAS handles that the multivariate calls of this process made");
    module.def("multivariate_int8_covariance_at", &multivariate_int8_covariance_at,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "tests: the int8 products of the PCA covariance of mGTE and mHTE on device memory at given addresses");
    module.def("multivariate_histogram_stack", &multivariate_histogram_stack,
               "Tests: the stack of each thread of a CUDA context, set first when the value is positive");
    module.def("multivariate_histogram_exact_summaries", &multivariate_histogram_exact_summaries,
               "tests: the exact summaries of mHTE for rows on the device (pool_slots > 0: that many slots of full "
               "accumulators for the wide sums)", pybind11::arg("own"), pybind11::arg("rows"), pybind11::arg("u"),
               pybind11::arg("v"), pybind11::arg("decided"), pybind11::arg("beta"), pybind11::arg("at"),
               pybind11::arg("change"), pybind11::arg("pool_slots") = 0);
    module.def("multivariate_histogram", &multivariate_histogram, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Conditional histogram TE (summary-conditioned) of segmented count series on CUDA",
               pybind11::arg("counts"), pybind11::arg("sources"), pybind11::arg("tau"), pybind11::arg("burn_in"),
               pybind11::arg("half_life"), pybind11::arg("n_components"), pybind11::arg("pca_rows"),
               pybind11::arg("level_rows"), pybind11::arg("change_rows"), pybind11::arg("summary_rows"),
               pybind11::arg("num_bins"), pybind11::arg("change"), pybind11::arg("summaries"),
               pybind11::arg("output_float64"), pybind11::arg("device_index"), pybind11::arg("batch_cells"),
               pybind11::arg("batch_targets"), pybind11::arg("host_pool"), pybind11::arg("target_begin") = 0,
               pybind11::arg("target_end") = -1);
    module.def("compute", &compute, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Gaussian transfer entropy of one block (sources x targets [g0, g1)) over the given chunks of the sample "
               "plan: (te_bits, partial_correlation, p_value as n_sources x (g1 - g0) device tensors, n_samples, "
               "stage_ms, per-chunk raw moments when per_chunk)");
    module.def("finish", &finish, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "te, partial correlation and p-value of a block from its raw moments summed over the chunks");
    module.def("degenerate_projections", &degenerate_projections, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "projections mod both primes and bounds of the samples of the exact filter of the pairs with |r| = 1, "
               "of variables v0 .. v1 (or of every variable over the times u0 .. u1 of a sample-major input)");
    module.def("degenerate_product_add", &degenerate_product_add, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "out = (out + A B) mod p in place, of int64 CUDA residues with exact integer sums (the projections of "
               "the exact filter)");
    module.def("degenerate_residues", &degenerate_residues, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the residues mod both primes of the integers of float32 or float64 CUDA values (the exact filter)");
    module.def("degenerate_csr_projections", &degenerate_csr_projections,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "(P0, P1, constant): the projections mod both primes and the constant flags of the variables of a CUDA "
               "CSR by variable at each delta (the exact filter), with exact integer sums");
    module.def("degenerate_left_null", &degenerate_left_null, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "(U, full) of the left null spaces mod p of int64 CUDA residues (the exact filter)");
    module.def("degenerate_pair_flags", &degenerate_pair_flags, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "(d_zero, flat_free) of the pairs of one set of the exact filter on a GPU (integer determinants mod "
               "both primes)");
    module.def("degenerate_field_null", &degenerate_field::null_spaces_cuda,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "(U_a, U_b, full): the left null spaces in F_(p^2) of the pooled target parts of the exact filter on a "
               "GPU");
    module.def("degenerate_field_flags", &degenerate_field::pair_flags_cuda,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the pairs that pass the pooled group of the exact filter on a GPU (determinants in F_(p^2))");
    module.def("moments_size", &moments_size, "float64 moments of a block (row length of the per-chunk moments)");
    module.def("sparse_rows", &sparse_rows, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "sparse cross products of a list of sources with every variable, over the valid columns (out_t: target "
               "at t, out_f: target at t + lag), added to the given float64 outputs");
    module.def("csr_host", &csr_host, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "page-locked host CSR of the data by row (ptr, idx, val), the nonzeros of each column and the work of "
               "the sparse rule of each variable (data, valid, lag, sample_major, threads)");
    module.def("sparse_column_slices", &sparse_column_slices, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the first entry of each of n_slices target slices (ceil(n / n_slices) targets each) in each column of "
               "the by-column CSR (tptr, tidx, n, n_slices)");
    module.def("sparse_cross_sliced", &sparse_cross_sliced, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "sparse_cross with one block per source row and target slice (cslice of sparse_column_slices): the same "
               "values for any n_slices");
    module.def("sparse_cross_shared", &sparse_cross_shared, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "sparse_cross_sliced with the outputs of each block (source row, target slice) in shared memory: the "
               "same values");
    module.def("sparse_cross_shared_bytes", &sparse_cross_shared_bytes,
               "bytes of shared memory of a block of sparse_cross_shared (kv, n, n_slices, threads)");
    module.def("sparse_cross", &sparse_cross, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "sparse cross products of source rows (variable, lag) with every target row x(t + shift) over the "
               "valid samples (out rows x kv x n, added to)");
    module.def("sparse_correct", &sparse_correct, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "segment corrections of the sparse cross products (several standardized segments)");
    module.def("sparse_scale", &sparse_scale, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "replace each value of a CSR by variable with value / sd of its segment (0 for a constant segment)");
    module.def("launch_rows_limit", &launch_rows_limit, pybind11::arg("rows") = 0,
               "rows of one launch of the kernels that take a row from the y index of the grid (at most 65,535, the "
               "default); a positive value sets it, and the value in use is returned. Changes no result.");
    module.def("sparse_var", &sparse_var, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "sums of each variable over the valid samples for each quantity (kind, s1, s2, b), with the segment "
               "corrections when asked");
    module.def("sparse_activity", &sparse_activity, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "active (variable, segment) entries: ptr, segment, (m, U of each shift)");
    module.def("sparse_conditions", &sparse_conditions, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "condition sums, products and segment sums over the valid samples");
    module.def("sparse_finish", &sparse_finish, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "te, partial correlation and p-value of a group of sparse source rows from its moments");
    module.def("sparse_moments", &sparse_moments, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "sums of every variable over the valid columns from its CSR: x, x^2, future x, future x^2, future x "
               "times x, min, max, nonzeros, and whether it varies over all columns");
    module.def("segment_moments", &segment_moments, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "mean and sd of every variable over each time range (the segments split over chunks)");
    module.def("division_check", &division_check, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "mismatches of the hoisted float64 division against x / d (n, seed, biased exponent range lo..hi, "
               "device): a test of the division sequence of the compiler");
    module.def("device_info", &device_info, "compute capability, name, SM count, SMEM opt-in, memory, versions");
    module.def("blas_handle_bytes", &blas_handle_bytes, pybind11::arg("device_index"), pybind11::arg("gemm_path") = 0,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "device bytes that the cuBLAS handle of a call takes outside the allocator of PyTorch (measured)");
    module.def("ozaki_cross_product", &ozaki_cross_product, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "S TP^T (float64 CUDA matrices, rows x samples) by the Ozaki int8 path of compute");
    module.def("int8_slice_products_at", &int8_slice_products_at, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "tests: the int8 products of one TP slice of the Ozaki digit route on device memory at given addresses");
    module.def("crt_gemm_at", &crt_gemm_at, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "tests: the int8 GEMM of the CRT route on device memory at given addresses");
    module.def("blas_cross_product", &blas_cross_product, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "S TP^T by the cuBLAS call of compute (gemm_path 0 DGEMM, 1 FP64 emulation, 4 SGEMM, 5 FP16)");
    module.def("crt_cross_product", &crt_cross_product, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "S TP^T by the CRT int8 path of compute (n_moduli, bits; bits <= 0: the largest for the moduli)");
    module.def("crt_residues", &crt_residues, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "(residue planes, row exponents) of float64 rows for the CRT path (n_moduli, bits; expo: the "
               "exponents of the rows instead of those of their columns)",
               pybind11::arg("rows"), pybind11::arg("n_moduli"), pybind11::arg("bits"),
               pybind11::arg("expo") = pybind11::none());
    module.def("crt_cross_residues", &crt_cross_residues, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "S TP^T from the residues of crt_residues: the products of crt_cross_product without the conversion");
    module.def("crt_cross_windows", &crt_cross_windows, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the products of crt_cross_residues with the TP rows read from window planes at the offset of their "
               "target (no gathered rows)",
               pybind11::arg("s_planes"), pybind11::arg("s_expo"), pybind11::arg("windows"), pybind11::arg("offsets"),
               pybind11::arg("row_series"), pybind11::arg("row_delta"), pybind11::arg("cols0"), pybind11::arg("T"),
               pybind11::arg("method"), pybind11::arg("tp_expo"), pybind11::arg("n_moduli"), pybind11::arg("bits"),
               pybind11::arg("nc"));
    module.def("crt_window_route", &crt_window_route,
               "whether the window products serve n_sources sources on a device (else gathered rows and cuBLAS)",
               pybind11::arg("device_index"), pybind11::arg("n_sources"));
    module.def("crt_window_length", &crt_window_length,
               "length of a row of window planes for series of T samples (method 0 mirror, 1 circular)");
    module.def("crt_window_fill", &crt_window_fill, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "columns T .. Lp - 1 of window planes from their first T columns (0 mirror, 1 circular)");
    module.def("crt_bits", &crt_bits_of, "largest bits of the CRT path for n_moduli moduli and chunks of K samples");
    module.def("host_register", &host_register, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "page-lock host memory (ptr, bytes) for every device; returns the CUDA error code, 0 when registered");
    module.def("host_unregister", &host_unregister, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "release a registration of host_register; returns the CUDA error code");
    module.def("bartlett_periodograms", &bartlett_periodograms, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "normalized periodograms of rows of series on the device: (pooled rows x K, segments rows x Ks), the "
               "bits of the CPU extension (series, counts, span, rows of one launch)");
    module.def("bartlett_p_values", &bartlett_p_values, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "analytic p-values of a block of pairs on the device from the transposed periodograms, r and the codes "
               "of the moments: the bits of the CPU extension");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(module, {{"kernel_stack_growth", 0, "device"}, {"kernel_stack_frame", 0, "device"},
                                             {"multivariate", 10, "device_index"}, {"multivariate_histogram", 14, "device_index"},
                                             {"compute", 16, nullptr}, {"division_check", 4, nullptr},
                                             {"finish", 9, nullptr}, {"blas_handle_bytes", 0, "device_index"},
                                             {"int8_slice_products_at", 10, nullptr}, {"crt_gemm_at", 8, nullptr},
                                             {"multivariate_int8_covariance_at", 6, nullptr},
                                             {"multivariate_histogram_stack", 0, nullptr}});
}
