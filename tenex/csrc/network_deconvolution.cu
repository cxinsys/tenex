/*
 * Network deconvolution on a CUDA device (tenex.inference.nd).
 *
 * NDMethod computes G_dir = (I + G)^{-1} G, where G is the TE matrix M without
 * its diagonal, divided by its spectral norm over 0.99. The functions below let
 * the method keep three n x n float32 matrices on the device: M, one buffer
 * that holds the singular value input and then the LU factors, and the
 * right-hand side that becomes G_dir.
 *
 * Spectral norm, two solvers:
 *   - "svd": the largest singular value from the cuSOLVER gesvdj call of
 *     torch.linalg.matrix_norm(G, ord=2), with its parameters (econ, no
 *     vectors, tolerance FLT_EPSILON, 400 sweeps), on a buffer this module
 *     fills; the singular values are the same bits. O(n^3) operations.
 *   - "lanczos": Golub-Kahan-Lanczos bidiagonalization of G with full
 *     reorthogonalization, the matrix-vector products and every reduction in
 *     float64 in a fixed order (the same bits on every GPU), stopped when the
 *     residual of the largest Ritz pair is at most tol times its value.
 *     O(n^2) operations for each step.
 *
 * Linear solve "fixed" (lu_factor_fixed, lu_solve_fixed): blocked LU with
 * partial pivoting and the two triangular solves in kernels of this module,
 * with a fixed order of operations for every element (solve_fixed_reference
 * gives it on the host), so G_dir is the same bits on every GPU model.
 *
 * CLR statistics and scores (tenex.inference.clr): row and column means and
 * standard deviations from exact integer sums, scores with IEEE operations.
 *
 * Every elementwise function writes the values of the PyTorch operations of
 * the reference sequence (IEEE division and addition, no contraction): the
 * module is compiled without fast math and with --fmad=false.
 */

#include "device_calls_api.h"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cooperative_groups.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "network_deconvolution_lanczos.h"
#include "kernel_code.h"
#include "kernel_code_bindings.h"
#include "solver_handle_room.h"

namespace {

using tnx_nd::top_singular_pair;
using tnx_nd::invariant_subspace_norm;

constexpr int kTile = 32;
constexpr int kTileRows = 8;
constexpr int kThreads = tnx_nd::kLanczosThreads;

#define ND_CUDA_CHECK(expr)                                                         \
    do {                                                                            \
        cudaError_t status_ = (expr);                                               \
        TORCH_CHECK(status_ == cudaSuccess, "network deconvolution: ", #expr, ": ", \
                    cudaGetErrorString(status_));                                   \
    } while (0)

#define ND_CUSOLVER_CHECK(expr)                                                                 \
    do {                                                                                        \
        cusolverStatus_t status_ = (expr);                                                      \
        TORCH_CHECK(status_ == CUSOLVER_STATUS_SUCCESS, "network deconvolution: ", #expr,        \
                    " returned cuSOLVER status ", static_cast<int>(status_));                   \
    } while (0)

void check_square(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
    TORCH_CHECK(t.dim() == 2 && t.size(0) == t.size(1), name, " must be a square matrix");
}

void check_row_major(const at::Tensor& t, const char* name) {
    check_square(t, name);
    TORCH_CHECK(t.is_contiguous(), name, " must be row-major contiguous");
}

void check_column_major(const at::Tensor& t, const char* name) {
    check_square(t, name);
    const int64_t n = t.size(0);
    TORCH_CHECK(n <= 1 || (t.stride(0) == 1 && t.stride(1) == n), name, " must be column-major contiguous");
}

// A cuSOLVER handle for one call, on the current stream (the default state of the handles of PyTorch).
struct SolverHandle {
    cusolverDnHandle_t handle = nullptr;
    SolverHandle() {
        tenex_code::require_solver_handle_room("network deconvolution");   // (solver_handle_room.h)
        ND_CUSOLVER_CHECK(cusolverDnCreate(&handle));
        tenex_code::charge_solver_handle(handle);
        const cusolverStatus_t status = cusolverDnSetStream(handle, at::cuda::getCurrentCUDAStream());
        if (status != CUSOLVER_STATUS_SUCCESS) {
            tenex_code::destroy_solver_handle(handle);
            handle = nullptr;
            ND_CUSOLVER_CHECK(status);
        }
    }
    ~SolverHandle() { if (handle) tenex_code::destroy_solver_handle(handle); }
    SolverHandle(const SolverHandle&) = delete;
    SolverHandle& operator=(const SolverHandle&) = delete;
};

// gesvdj parameters of torch.linalg.svdvals on CUDA.
struct GesvdjParams {
    gesvdjInfo_t params = nullptr;
    GesvdjParams() {
        ND_CUSOLVER_CHECK(cusolverDnCreateGesvdjInfo(&params));
        ND_CUSOLVER_CHECK(cusolverDnXgesvdjSetTolerance(params, std::numeric_limits<float>::epsilon()));
        ND_CUSOLVER_CHECK(cusolverDnXgesvdjSetMaxSweeps(params, 400));
    }
    ~GesvdjParams() { if (params) (void)cusolverDnDestroyGesvdjInfo(params); }
    GesvdjParams(const GesvdjParams&) = delete;
    GesvdjParams& operator=(const GesvdjParams&) = delete;
};

dim3 tile_grid(int64_t n) {
    const int64_t tiles = (n + kTile - 1) / kTile;
    TORCH_CHECK(tiles <= 65535, "network deconvolution: n is too large for the tile grid");
    return dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(tiles));
}

// ---------------------------------------------------------------------------------------------------------------
// Elementwise tile kernels. M is row-major (element (i, j) at i n + j); the outputs are column-major (element
// (i, j) at i + j n). A block reads a 32 x 32 tile of M along its rows and writes it along the output columns.
// ---------------------------------------------------------------------------------------------------------------

// W(i, j) = G(i, j): M without its diagonal (M.clone(); fill_diagonal_(0)), column-major.
__global__ void transposed_without_diagonal_kernel(const float* __restrict__ M, float* __restrict__ W, int64_t n) {
    __shared__ float tile[kTile][kTile + 1];
    const int64_t i0 = static_cast<int64_t>(blockIdx.y) * kTile;
    const int64_t j0 = static_cast<int64_t>(blockIdx.x) * kTile;
    for (int r = threadIdx.y; r < kTile; r += kTileRows) {
        const int64_t i = i0 + r, j = j0 + threadIdx.x;
        if (i < n && j < n) tile[r][threadIdx.x] = M[i * n + j];
    }
    __syncthreads();
    for (int c = threadIdx.y; c < kTile; c += kTileRows) {
        const int64_t i = i0 + threadIdx.x, j = j0 + c;
        if (i < n && j < n) W[j * n + i] = (i == j) ? 0.0f : tile[threadIdx.x][c];
    }
}

// R(i, j) = G(i, j) and LU(i, j) = I(i, j) + G(i, j), column-major, with G = M without its diagonal, divided by
// *divisor when it is given: the values of G / divisor and of eye + G.
__global__ void system_kernel(const float* __restrict__ M, const float* __restrict__ divisor, float* __restrict__ LU,
                              float* __restrict__ R, int64_t n) {
    __shared__ float tile[kTile][kTile + 1];
    const int64_t i0 = static_cast<int64_t>(blockIdx.y) * kTile;
    const int64_t j0 = static_cast<int64_t>(blockIdx.x) * kTile;
    for (int r = threadIdx.y; r < kTile; r += kTileRows) {
        const int64_t i = i0 + r, j = j0 + threadIdx.x;
        if (i < n && j < n) tile[r][threadIdx.x] = M[i * n + j];
    }
    __syncthreads();
    const float d = divisor != nullptr ? *divisor : 1.0f;
    for (int c = threadIdx.y; c < kTile; c += kTileRows) {
        const int64_t i = i0 + threadIdx.x, j = j0 + c;
        if (i < n && j < n) {
            float g = (i == j) ? 0.0f : tile[threadIdx.x][c];
            if (divisor != nullptr) g = __fdiv_rn(g, d);
            R[j * n + i] = g;
            LU[j * n + i] = __fadd_rn((i == j) ? 1.0f : 0.0f, g);
        }
    }
}

// X(i, j) = 0 where i == j or M(i, j) <= 0 (fill_diagonal_(0) and X[M <= 0] = 0), X column-major.
__global__ void mask_kernel(const float* __restrict__ M, float* __restrict__ X, int64_t n) {
    __shared__ unsigned char drop[kTile][kTile + 1];
    const int64_t i0 = static_cast<int64_t>(blockIdx.y) * kTile;
    const int64_t j0 = static_cast<int64_t>(blockIdx.x) * kTile;
    for (int r = threadIdx.y; r < kTile; r += kTileRows) {
        const int64_t i = i0 + r, j = j0 + threadIdx.x;
        if (i < n && j < n) drop[r][threadIdx.x] = (i == j || M[i * n + j] <= 0.0f) ? 1 : 0;
    }
    __syncthreads();
    for (int c = threadIdx.y; c < kTile; c += kTileRows) {
        const int64_t i = i0 + threadIdx.x, j = j0 + c;
        if (i < n && j < n && drop[threadIdx.x][c]) X[j * n + i] = 0.0f;
    }
}

// tmp(k, c) = R(perm[k], j0 + c) for the columns j0 .. j0 + cols - 1 (both column-major).
__global__ void gather_rows_kernel(const float* __restrict__ R, const int64_t* __restrict__ perm,
                                   float* __restrict__ tmp, int64_t n, int64_t j0, int64_t cols) {
    const int64_t total = n * cols;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < total;
         t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t c = t / n, k = t - c * n;
        tmp[t] = R[(j0 + c) * n + perm[k]];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Float64 matrix-vector products with G = M without its diagonal, and the vector operations of the Lanczos
// process. Every sum has a fixed order (independent of the GPU and of the grid size).
// ---------------------------------------------------------------------------------------------------------------

// Fixed-order sum of the kThreads values of a block; the result is in s[0].
__device__ double block_sum(double v, double* s) {
    s[threadIdx.x] = v;
    __syncthreads();
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] = __dadd_rn(s[threadIdx.x], s[threadIdx.x + w]);
        __syncthreads();
    }
    return s[0];
}

// y(i) = sum_j G(i, j) x(j): one block per row.
__global__ void rows_product_kernel(const float* __restrict__ M, const double* __restrict__ x,
                                    double* __restrict__ y, int64_t n) {
    __shared__ double s[kThreads];
    for (int64_t i = blockIdx.x; i < n; i += gridDim.x) {
        const float* row = M + i * n;
        double acc = 0.0;
        for (int64_t j = threadIdx.x; j < n; j += kThreads) {
            if (j != i) acc = __fma_rn(static_cast<double>(row[j]), x[j], acc);
        }
        const double total = block_sum(acc, s);
        if (threadIdx.x == 0) y[i] = total;
        __syncthreads();
    }
}

// partial(chunk, j) = sum over the rows i of the chunk of G(i, j) y(i).
constexpr int64_t kChunkRows = tnx_nd::kLanczosChunkRows;

__global__ void columns_partial_kernel(const float* __restrict__ M, const double* __restrict__ y,
                                       double* __restrict__ partial, int64_t n) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    const int64_t chunk = blockIdx.y;
    if (j >= n) return;
    const int64_t r0 = chunk * kChunkRows;
    const int64_t r1 = r0 + kChunkRows < n ? r0 + kChunkRows : n;
    double acc = 0.0;
    for (int64_t i = r0; i < r1; ++i) {
        if (i != j) acc = __fma_rn(static_cast<double>(M[i * n + j]), y[i], acc);
    }
    partial[chunk * n + j] = acc;
}

// z(j) = sum over the chunks in increasing order of partial(chunk, j).
__global__ void columns_total_kernel(const double* __restrict__ partial, double* __restrict__ z, int64_t n,
                                     int64_t chunks) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (j >= n) return;
    double acc = 0.0;
    for (int64_t c = 0; c < chunks; ++c) acc = __dadd_rn(acc, partial[c * n + j]);
    z[j] = acc;
}

// h(c) = <basis(c), w> for c < count (one block per basis vector), basis vectors contiguous of length n.
__global__ void dots_kernel(const double* __restrict__ basis, const double* __restrict__ w, double* __restrict__ h,
                            int64_t n) {
    __shared__ double s[kThreads];
    const double* b = basis + static_cast<int64_t>(blockIdx.x) * n;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) acc = __fma_rn(b[i], w[i], acc);
    const double total = block_sum(acc, s);
    if (threadIdx.x == 0) h[blockIdx.x] = total;
}

// w(i) -= sum over c < count, in increasing order, of h(c) basis(c, i).
__global__ void subtract_projection_kernel(const double* __restrict__ basis, const double* __restrict__ h,
                                           double* __restrict__ w, int64_t n, int count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    double p = 0.0;
    for (int c = 0; c < count; ++c) p = __fma_rn(h[c], basis[static_cast<int64_t>(c) * n + i], p);
    w[i] = __dsub_rn(w[i], p);
}

// w(i) -= coefficient * other(i).
__global__ void axpy_kernel(double* __restrict__ w, const double* __restrict__ other, double coefficient, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) w[i] = __dsub_rn(w[i], __dmul_rn(coefficient, other[i]));
}

// out(i) = w(i) * factor.
__global__ void scale_kernel(const double* __restrict__ w, double* __restrict__ out, double factor, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) out[i] = __dmul_rn(w[i], factor);
}

// out = sum of w(i)^2 (one block, fixed order).
__global__ void sum_squares_kernel(const double* __restrict__ w, double* __restrict__ out, int64_t n) {
    __shared__ double s[kThreads];
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) acc = __fma_rn(w[i], w[i], acc);
    const double total = block_sum(acc, s);
    if (threadIdx.x == 0) *out = total;
}

// Deterministic start vector (tnx_nd::start_value of network_deconvolution_lanczos.h).
__global__ void start_vector_kernel(double* __restrict__ v, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) v[i] = tnx_nd::start_value(i);
}

unsigned blocks_for(int64_t n) {
    return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

// ---------------------------------------------------------------------------------------------------------------
// Fixed-order solve of (I + G) X = G (solve="fixed"), column-major, in place.
//
// Blocked Gaussian elimination with partial pivoting in panels of kPanel = 32 columns (k0 = 0, 32, 64, ...), and
// the same blocks in the triangular solves, defined element by element (solve_fixed_reference):
//   factorization, for each panel [k0, k0 + w): for each column j of the panel, p = the first row i >= j with the
//     largest |A(i, j)|, rows j and p interchanged, A(i, j) = A(i, j) / A(j, j) for i > j (IEEE division) and
//     A(i, l) = fma(-A(i, j), A(j, l), A(i, l)) for i > j and the later columns l of the panel; then the rows of
//     the panel right of it, A(r, l) = fma(-A(r, j), A(j, l), A(r, l)) for j = k0 .. r - 1 in increasing order;
//     then every later element A(i, l) = A(i, l) - s with s = fma(A(i, j), A(j, l), s) over the panel columns j
//     in increasing order from s = 0 (one rounding of A(i, l) for each panel, as in a blocked library);
//   B = P B (the interchanges in order); the two solves in panels of kSolvePanel = 128 rows: forward, for each
//     panel: the rows of the panel by fma in increasing j, every later row B(i, l) = B(i, l) - s with s summed
//     over the panel columns as above;
//   backward, for each panel from the last: for i = k0 + w - 1 .. k0, B(i, l) = B(i, l) / A(i, i), then
//     B(r, l) = fma(-A(r, i), B(i, l), B(r, l)) for the rows r of the panel above i; every earlier row
//     B(r, l) = B(r, l) - s with s = fma(A(r, j), B(j, l), s) over the panel columns in decreasing order.
// The kernels below give every element these operations in this order (the threads of a block and the blocks
// of a grid only change where an operation runs, the swaps only move values), so the bits depend on neither the
// grid, the GPU model nor the number of multiprocessors.
// ---------------------------------------------------------------------------------------------------------------

constexpr int kPanel = 32;            // panel width (the depth of each trailing update)
constexpr int kPanelThreads = 1024;
constexpr int kGemmTile = 64;         // 64 x 64 outputs per block of the trailing update, 4 x 4 per thread
constexpr int kSolvePanel = 128;      // panel width of the two triangular solves of lu_solve_fixed
constexpr int kSuperPanel = 128;      // columns of the factorization whose later updates run in one pass
constexpr int kTrsmColumns = 32;      // right-hand-side columns per block of the triangular solves

// Larger |value| wins; on equal values the smaller row wins (the first maximum). NaN never wins.
__device__ __forceinline__ void pivot_better(float& best, int64_t& row, float other, int64_t other_row) {
    if (other > best || (other == best && other_row < row)) {
        best = other;
        row = other_row;
    }
}

// Factorization of the panel of columns k0 .. k0 + w - 1 (rows k0 .. n - 1), one block. pivots holds the LAPACK
// convention (1-based row of the interchange of each column); info the first zero pivot (1-based) or 0.
__global__ void lu_panel_kernel(float* __restrict__ A, int64_t n, int64_t k0, int w, int* __restrict__ pivots,
                                int* __restrict__ info) {
    __shared__ float warp_best[kPanelThreads / 32];
    __shared__ int64_t warp_row[kPanelThreads / 32];
    __shared__ float urow[kPanel];
    __shared__ int64_t pivot_row;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int jj = 0; jj < w; ++jj) {
        const int64_t j = k0 + jj;
        float* colj = A + j * n;
        float best = -1.0f;
        int64_t row = n;
        for (int64_t i = j + threadIdx.x; i < n; i += blockDim.x) {
            const float a = fabsf(colj[i]);
            if (a > best) {
                best = a;
                row = i;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ob = __shfl_down_sync(0xffffffffu, best, offset);
            const int64_t orow = __shfl_down_sync(0xffffffffu, row, offset);
            pivot_better(best, row, ob, orow);
        }
        if (lane == 0) {
            warp_best[warp] = best;
            warp_row[warp] = row;
        }
        __syncthreads();
        if (warp == 0) {
            const int warps = blockDim.x >> 5;
            best = lane < warps ? warp_best[lane] : -1.0f;
            row = lane < warps ? warp_row[lane] : n;
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ob = __shfl_down_sync(0xffffffffu, best, offset);
                const int64_t orow = __shfl_down_sync(0xffffffffu, row, offset);
                pivot_better(best, row, ob, orow);
            }
            if (lane == 0) {
                const int64_t p = row < n ? row : j;
                pivot_row = p;
                pivots[j] = static_cast<int>(p + 1);
            }
        }
        __syncthreads();
        const int64_t p = pivot_row;
        if (p != j) {
            for (int c = threadIdx.x; c < w; c += blockDim.x) {
                float* column = A + (k0 + c) * n;
                const float t = column[j];
                column[j] = column[p];
                column[p] = t;
            }
        }
        __syncthreads();
        const float pivot = colj[j];
        const int rest = w - jj - 1;
        for (int c = threadIdx.x; c < rest; c += blockDim.x) urow[c] = A[(j + 1 + c) * n + j];
        if (threadIdx.x == 0 && pivot == 0.0f && *info == 0) *info = static_cast<int>(j + 1);
        __syncthreads();
        for (int64_t i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
            float l = colj[i];
            if (pivot != 0.0f) {
                l = __fdiv_rn(l, pivot);
                colj[i] = l;
            }
            for (int c = 0; c < rest; ++c) {
                float* a = A + (j + 1 + c) * n + i;
                *a = __fmaf_rn(-l, urow[c], *a);
            }
        }
        __syncthreads();
    }
}

// The panel factorization of lu_panel_kernel over a grid of blocks (cooperative launch): every thread keeps the
// panel values of up to kCoopRows rows in registers (rows k0 + t, k0 + t + T, ... with T the threads of the
// grid), and each column takes one grid barrier. Before it, every block publishes its largest candidate row
// (largest |value|, smaller row on equal values) and the owner of row j publishes row j; after it, every block
// finds the same pivot from the published candidates and applies the interchange, the division and the
// fused multiply-adds of lu_panel_kernel to its rows, in the same order for every element.
constexpr int kCoopThreads = 256;
constexpr int kCoopRows = 4;

__global__ void lu_panel_coop_kernel(float* __restrict__ A, int64_t n, int64_t k0, int w, int* __restrict__ pivots,
                                     int* __restrict__ info, float* __restrict__ pub_rows,
                                     float* __restrict__ pub_best, int64_t* __restrict__ pub_index,
                                     float* __restrict__ row_j) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    __shared__ float warp_best[kCoopThreads / 32];
    __shared__ int64_t warp_row[kCoopThreads / 32];
    __shared__ float block_best;
    __shared__ int64_t block_row;
    const int64_t T = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float v[kCoopRows][kPanel];
#pragma unroll
    for (int m = 0; m < kCoopRows; ++m) {
        const int64_t i = k0 + t + m * T;
#pragma unroll
        for (int c = 0; c < kPanel; ++c) v[m][c] = (i < n && c < w) ? A[(k0 + c) * n + i] : 0.0f;
    }
#pragma unroll
    for (int jj = 0; jj < kPanel; ++jj) {
        if (jj >= w) break;
        const int64_t j = k0 + jj;
        const int buf = jj & 1;
        float* rows_out = pub_rows + static_cast<int64_t>(buf) * gridDim.x * kPanel;
        float* rowj_out = row_j + buf * kPanel;
        // the candidates of this thread: rows i >= j, the first of its largest |value|
        float best = -1.0f;
        int64_t row = n;
#pragma unroll
        for (int m = 0; m < kCoopRows; ++m) {
            const int64_t i = k0 + t + m * T;
            if (i >= j && i < n) {
                const float a = fabsf(v[m][jj]);
                if (a > best) {
                    best = a;
                    row = i;
                }
            }
        }
        float b = best;
        int64_t r = row;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ob = __shfl_down_sync(0xffffffffu, b, offset);
            const int64_t orow = __shfl_down_sync(0xffffffffu, r, offset);
            pivot_better(b, r, ob, orow);
        }
        if (lane == 0) {
            warp_best[warp] = b;
            warp_row[warp] = r;
        }
        __syncthreads();
        if (warp == 0) {
            b = lane < kCoopThreads / 32 ? warp_best[lane] : -1.0f;
            r = lane < kCoopThreads / 32 ? warp_row[lane] : n;
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ob = __shfl_down_sync(0xffffffffu, b, offset);
                const int64_t orow = __shfl_down_sync(0xffffffffu, r, offset);
                pivot_better(b, r, ob, orow);
            }
            if (lane == 0) {
                block_best = b;
                block_row = r;
                pub_best[buf * gridDim.x + blockIdx.x] = b;
                pub_index[buf * gridDim.x + blockIdx.x] = r;
            }
        }
        __syncthreads();
        // the owner of the block's candidate publishes its row; the owner of row j publishes row j
#pragma unroll
        for (int m = 0; m < kCoopRows; ++m) {
            const int64_t i = k0 + t + m * T;
            if (i == block_row && i < n) {
#pragma unroll
                for (int c = 0; c < kPanel; ++c) rows_out[blockIdx.x * kPanel + c] = v[m][c];
            }
            if (i == j) {
#pragma unroll
                for (int c = 0; c < kPanel; ++c) rowj_out[c] = v[m][c];
            }
        }
        grid.sync();
        // the pivot: the same reduction of the published candidates in every block (block order)
        float pb = -1.0f;
        int64_t p = n;
        int owner = -1;
        for (unsigned g = 0; g < gridDim.x; ++g) {
            const float ob = pub_best[buf * gridDim.x + g];
            const int64_t orow = pub_index[buf * gridDim.x + g];
            if (ob > pb || (ob == pb && orow < p)) {
                pb = ob;
                p = orow;
                owner = static_cast<int>(g);
            }
        }
        if (p >= n) {
            p = j;
            owner = -1;
        }
        const float* prow = owner >= 0 ? rows_out + owner * kPanel : rowj_out;
        if (t == 0) pivots[j] = static_cast<int>(p + 1);
        const float pivot = prow[jj];
        if (t == 0 && pivot == 0.0f && *info == 0) *info = static_cast<int>(j + 1);
#pragma unroll
        for (int m = 0; m < kCoopRows; ++m) {
            const int64_t i = k0 + t + m * T;
            if (i >= n) continue;
            if (p != j && i == j) {
#pragma unroll
                for (int c = 0; c < kPanel; ++c) v[m][c] = prow[c];
            } else if (p != j && i == p) {
#pragma unroll
                for (int c = 0; c < kPanel; ++c) v[m][c] = rowj_out[c];
            }
            if (i > j) {
                float l = v[m][jj];
                if (pivot != 0.0f) {
                    l = __fdiv_rn(l, pivot);
                    v[m][jj] = l;
                }
#pragma unroll
                for (int c = 0; c < kPanel; ++c) {
                    if (c > jj && c < w) v[m][c] = __fmaf_rn(-l, prow[c], v[m][c]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < kCoopRows; ++m) {
        const int64_t i = k0 + t + m * T;
#pragma unroll
        for (int c = 0; c < kPanel; ++c) {
            if (i < n && c < w) A[(k0 + c) * n + i] = v[m][c];
        }
    }
}

// The interchanges of the panel k0 .. k0 + w - 1, in order, on the columns c0 .. c1 - 1 (one thread per column).
__global__ void lu_swap_kernel(float* __restrict__ A, int64_t n, int64_t k0, int w, const int* __restrict__ pivots,
                               int64_t c0, int64_t c1) {
    const int64_t l = c0 + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (l >= c1) return;
    float* column = A + l * n;
    for (int jj = 0; jj < w; ++jj) {
        const int64_t j = k0 + jj;
        const int64_t p = static_cast<int64_t>(pivots[j]) - 1;
        if (p != j) {
            const float t = column[j];
            column[j] = column[p];
            column[p] = t;
        }
    }
}

// X(k0 .. k0 + w - 1, c) for the columns c0 .. c1 - 1 of X: unit lower triangular solve with L = L(k0 .., k0 ..)
// (increasing order: row i takes the rows k0 .. i - 1), or upper triangular back substitution with U (decreasing
// order: each row is divided by its diagonal, then removed from the rows above it).
template <bool Upper>
__global__ void triangular_block_kernel(const float* __restrict__ T, float* __restrict__ X, int64_t n, int64_t k0,
                                        int w, int64_t c0, int64_t c1) {
    __shared__ float x[kSolvePanel][kTrsmColumns + 1];
    const int64_t first = c0 + static_cast<int64_t>(blockIdx.x) * kTrsmColumns;
    for (int idx = threadIdx.x; idx < kSolvePanel * kTrsmColumns; idx += blockDim.x) {
        const int r = idx % kSolvePanel, c = idx / kSolvePanel;
        const int64_t col = first + c;
        x[r][c] = (r < w && col < c1) ? X[col * n + k0 + r] : 0.0f;
    }
    __syncthreads();
    const int c = threadIdx.x;
    // T(k0 + i, k0 + j): the same address for every thread of the block (a broadcast read)
    const float* t = T + k0 * n + k0;
    if (first + c < c1) {
        if (!Upper) {
            for (int i = 1; i < w; ++i) {
                float v = x[i][c];
                for (int jx = 0; jx < i; ++jx) v = __fmaf_rn(-t[jx * n + i], x[jx][c], v);
                x[i][c] = v;
            }
        } else {
            for (int i = w - 1; i >= 0; --i) {
                const float v = __fdiv_rn(x[i][c], t[i * n + i]);
                x[i][c] = v;
                for (int r = 0; r < i; ++r) x[r][c] = __fmaf_rn(-t[i * n + r], v, x[r][c]);
            }
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < kSolvePanel * kTrsmColumns; idx += blockDim.x) {
        const int r = idx % kSolvePanel, cc = idx / kSolvePanel;
        const int64_t col = first + cc;
        if (r < w && col < c1) X[col * n + k0 + r] = x[r][cc];
    }
}

// C(r0 + r, c0 + l) = C(...) - s with s = fma(P(r0 + r, k0 + k), Q(k0 + k, c0 + l), s) for k = 0 .. w - 1 in
// increasing order (Descending: decreasing) from s = 0, r < rows, l < cols; P, Q and C column-major with leading
// dimension n. PerChunk: one such subtraction for each chunk of kPanel values of k in turn (C kept in registers
// between them), the operations of the panels of kPanel columns of the factorization.
template <bool Descending, bool PerChunk>
__global__ void trailing_update_kernel(float* __restrict__ C, const float* __restrict__ P,
                                       const float* __restrict__ Q, int64_t n, int64_t r0, int64_t c0, int64_t k0,
                                       int w, int64_t rows, int64_t cols) {
    __shared__ float ps[kPanel][kGemmTile + 1];
    __shared__ float qs[kPanel][kGemmTile + 1];
    const int64_t br = static_cast<int64_t>(blockIdx.x) * kGemmTile;
    const int64_t bc = static_cast<int64_t>(blockIdx.y) * kGemmTile;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[4][4], cv[4][4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            acc[a][b] = 0.0f;
            const int64_t r = br + tx + 16 * a, l = bc + ty + 16 * b;
            cv[a][b] = (PerChunk && r < rows && l < cols) ? C[(c0 + l) * n + r0 + r] : 0.0f;
        }
    }
    // the depth w in chunks of kPanel, the chunks and the k within them in the order of s
    const int chunks = (w + kPanel - 1) / kPanel;
    for (int q = 0; q < chunks; ++q) {
        const int cs = (Descending ? chunks - 1 - q : q) * kPanel;
        const int cw = min(kPanel, w - cs);
        __syncthreads();
        for (int idx = threadIdx.x; idx < kPanel * kGemmTile; idx += blockDim.x) {
            const int r = idx % kGemmTile, k = idx / kGemmTile;
            ps[k][r] = (k < cw && br + r < rows) ? P[(k0 + cs + k) * n + r0 + br + r] : 0.0f;
            const int kq = idx % kPanel, l = idx / kPanel;
            qs[kq][l] = (kq < cw && bc + l < cols) ? Q[(c0 + bc + l) * n + k0 + cs + kq] : 0.0f;
        }
        __syncthreads();
        for (int t = 0; t < cw; ++t) {
            const int k = Descending ? cw - 1 - t : t;
            float pv[4], qv[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) pv[a] = ps[k][tx + 16 * a];
#pragma unroll
            for (int b = 0; b < 4; ++b) qv[b] = qs[k][ty + 16 * b];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
#pragma unroll
                for (int b = 0; b < 4; ++b) acc[a][b] = __fmaf_rn(pv[a], qv[b], acc[a][b]);
            }
        }
        if (PerChunk) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    cv[a][b] = __fsub_rn(cv[a][b], acc[a][b]);
                    acc[a][b] = 0.0f;
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int64_t r = br + tx + 16 * a, l = bc + ty + 16 * b;
            if (r < rows && l < cols) {
                float* c = C + (c0 + l) * n + r0 + r;
                *c = PerChunk ? cv[a][b] : __fsub_rn(*c, acc[a][b]);
            }
        }
    }
}

void launch_trailing(bool descending, bool per_chunk, float* C, const float* P, const float* Q, int64_t n, int64_t r0,
                     int64_t c0, int64_t k0, int w, int64_t rows, int64_t cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || w <= 0) return;
    const int64_t gx = (rows + kGemmTile - 1) / kGemmTile, gy = (cols + kGemmTile - 1) / kGemmTile;
    TORCH_CHECK(gy <= 65535, "network deconvolution: n is too large for the update grid");
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    if (per_chunk) {
        trailing_update_kernel<false, true><<<grid, 256, 0, stream>>>(C, P, Q, n, r0, c0, k0, w, rows, cols);
    } else if (descending) {
        trailing_update_kernel<true, false><<<grid, 256, 0, stream>>>(C, P, Q, n, r0, c0, k0, w, rows, cols);
    } else {
        trailing_update_kernel<false, false><<<grid, 256, 0, stream>>>(C, P, Q, n, r0, c0, k0, w, rows, cols);
    }
    ND_CUDA_CHECK(cudaGetLastError());
}

void launch_triangular(bool upper, const float* T, float* X, int64_t n, int64_t k0, int w, int64_t c0, int64_t c1,
                       cudaStream_t stream) {
    if (c1 <= c0 || w <= 0) return;
    const unsigned grid = static_cast<unsigned>((c1 - c0 + kTrsmColumns - 1) / kTrsmColumns);
    if (upper) {
        triangular_block_kernel<true><<<grid, kTrsmColumns, 0, stream>>>(T, X, n, k0, w, c0, c1);
    } else {
        triangular_block_kernel<false><<<grid, kTrsmColumns, 0, stream>>>(T, X, n, k0, w, c0, c1);
    }
    ND_CUDA_CHECK(cudaGetLastError());
}

void launch_swaps(float* A, int64_t n, int64_t k0, int w, const int* pivots, int64_t c0, int64_t c1,
                  cudaStream_t stream) {
    if (c1 <= c0) return;
    const unsigned grid = static_cast<unsigned>((c1 - c0 + kThreads - 1) / kThreads);
    lu_swap_kernel<<<grid, kThreads, 0, stream>>>(A, n, k0, w, pivots, c0, c1);
    ND_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------
// Row and column statistics of the CLR z-scores (tenex.inference.clr), the same bits on every device.
//
// For each row and each column v (m values) of the float32 matrix M:
//   a = max |v_i|, e its binary exponent (frexp: a = f 2^e, 0.5 <= f < 1), F = 62 - ceil(log2 m);
//   q_i = rint(v_i 2^(F - e)) in int64 (|q_i| <= 2^F, so the sum of the m values cannot overflow);
//   mean = float32(double(sum q_i) 2^(e - F) / m);
//   d_i = double(v_i) - double(mean), s_i = d_i d_i (float64), the same quantization of s_i with its own maximum;
//   std = float32(sqrt(double(sum) 2^(e2 - F) / (m - 1))).
// Integer sums do not depend on the order of the additions, so the blocks and atomics below give the same
// statistics as tenex.inference.clr.clr_statistics_reference on any device. A row or column with a non-finite
// value gets NaN statistics; a zero maximum gives a zero mean or deviation.
// ---------------------------------------------------------------------------------------------------------------

constexpr int kStatTile = 32;

__device__ __forceinline__ unsigned long long as_ordered(double v) {     // v >= 0 (or NaN): order of the bits
    return static_cast<unsigned long long>(__double_as_longlong(v));
}

// Maxima of |M| (pass 0) or of the squared deviations (pass 1) along the rows and the columns.
template <bool Deviation>
__global__ void clr_max_kernel(const float* __restrict__ M, int64_t n, const float* __restrict__ row_mean,
                               const float* __restrict__ col_mean, unsigned long long* __restrict__ row_max,
                               unsigned long long* __restrict__ col_max) {
    __shared__ unsigned long long rmax[kStatTile], cmax[kStatTile];
    const int64_t i0 = static_cast<int64_t>(blockIdx.y) * kStatTile, j0 = static_cast<int64_t>(blockIdx.x) * kStatTile;
    if (threadIdx.y == 0) {
        rmax[threadIdx.x] = 0ull;
        cmax[threadIdx.x] = 0ull;
    }
    __syncthreads();
    const int64_t j = j0 + threadIdx.x;
    for (int r = threadIdx.y; r < kStatTile; r += kTileRows) {
        const int64_t i = i0 + r;
        if (i < n && j < n) {
            const float v = M[i * n + j];
            double vr, vc;
            if (Deviation) {
                const double dr = __dsub_rn(static_cast<double>(v), static_cast<double>(row_mean[i]));
                const double dc = __dsub_rn(static_cast<double>(v), static_cast<double>(col_mean[j]));
                vr = __dmul_rn(dr, dr);
                vc = __dmul_rn(dc, dc);
            } else {
                vr = vc = fabs(static_cast<double>(v));
            }
            // NaN (non-finite inputs) has the largest bit pattern of the positive range here: it marks the line.
            if (vr != vr) vr = __longlong_as_double(0x7ff8000000000000ll);
            if (vc != vc) vc = __longlong_as_double(0x7ff8000000000000ll);
            atomicMax(&rmax[r], as_ordered(vr));
            atomicMax(&cmax[threadIdx.x], as_ordered(vc));
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        const int64_t i = i0 + threadIdx.x;
        if (i < n) atomicMax(&row_max[i], rmax[threadIdx.x]);
        if (j < n) atomicMax(&col_max[j], cmax[threadIdx.x]);
    }
}

// The scale 2^(F - e) of a line from its maximum (0 when the maximum is 0 or not finite).
__device__ __forceinline__ double line_scale(unsigned long long bits, int f_bits) {
    const double a = __longlong_as_double(static_cast<long long>(bits));
    if (!(a > 0.0) || isinf(a) || a != a) return 0.0;
    int e = 0;
    (void)frexp(a, &e);
    return ldexp(1.0, f_bits - e);
}

// Integer sums of the quantized values (pass 0) or squared deviations (pass 1) along the rows and the columns.
template <bool Deviation>
__global__ void clr_sum_kernel(const float* __restrict__ M, int64_t n, int f_bits,
                               const float* __restrict__ row_mean, const float* __restrict__ col_mean,
                               const unsigned long long* __restrict__ row_max,
                               const unsigned long long* __restrict__ col_max,
                               unsigned long long* __restrict__ row_sum, unsigned long long* __restrict__ col_sum) {
    __shared__ unsigned long long rsum[kStatTile], csum[kStatTile];
    __shared__ double rscale[kStatTile], cscale[kStatTile];
    const int64_t i0 = static_cast<int64_t>(blockIdx.y) * kStatTile, j0 = static_cast<int64_t>(blockIdx.x) * kStatTile;
    if (threadIdx.y == 0) {
        rsum[threadIdx.x] = 0ull;
        csum[threadIdx.x] = 0ull;
        const int64_t i = i0 + threadIdx.x, j = j0 + threadIdx.x;
        rscale[threadIdx.x] = i < n ? line_scale(row_max[i], f_bits) : 0.0;
        cscale[threadIdx.x] = j < n ? line_scale(col_max[j], f_bits) : 0.0;
    }
    __syncthreads();
    const int64_t j = j0 + threadIdx.x;
    for (int r = threadIdx.y; r < kStatTile; r += kTileRows) {
        const int64_t i = i0 + r;
        if (i < n && j < n) {
            const float v = M[i * n + j];
            double vr, vc;
            if (Deviation) {
                const double dr = __dsub_rn(static_cast<double>(v), static_cast<double>(row_mean[i]));
                const double dc = __dsub_rn(static_cast<double>(v), static_cast<double>(col_mean[j]));
                vr = __dmul_rn(dr, dr);
                vc = __dmul_rn(dc, dc);
            } else {
                vr = vc = static_cast<double>(v);
            }
            const double sr = rscale[r], sc = cscale[threadIdx.x];
            if (sr != 0.0) atomicAdd(&rsum[r], static_cast<unsigned long long>(__double2ll_rn(__dmul_rn(vr, sr))));
            if (sc != 0.0) atomicAdd(&csum[threadIdx.x], static_cast<unsigned long long>(__double2ll_rn(__dmul_rn(vc, sc))));
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        const int64_t i = i0 + threadIdx.x;
        if (i < n) atomicAdd(&row_sum[i], rsum[threadIdx.x]);
        if (j < n) atomicAdd(&col_sum[j], csum[threadIdx.x]);
    }
}

// mean (pass 0) or std (pass 1) of each of the 2 n lines (rows, then columns) from its maximum and integer sum.
template <bool Deviation>
__global__ void clr_finish_kernel(const unsigned long long* __restrict__ maxima,
                                  const unsigned long long* __restrict__ sums, int64_t lines, int64_t m, int f_bits,
                                  float* __restrict__ out) {
    const int64_t k = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (k >= lines) return;
    const double a = __longlong_as_double(static_cast<long long>(maxima[k]));
    if (a != a || isinf(a)) {
        out[k] = __int_as_float(0x7fc00000);
        return;
    }
    if (!(a > 0.0)) {
        out[k] = 0.0f;
        return;
    }
    int e = 0;
    (void)frexp(a, &e);
    const double total = __dmul_rn(__ll2double_rn(static_cast<long long>(sums[k])), ldexp(1.0, e - f_bits));
    const double value = __ddiv_rn(total, static_cast<double>(Deviation ? m - 1 : m));
    out[k] = __double2float_rn(Deviation ? __dsqrt_rn(value) : value);
}

// CLR scores: out(i, j) = sqrt(max(z_row, 0)^2 + max(z_col, 0)^2) with z_row = (M(i, j) - row_mean(i)) / row_std(i)
// and z_col likewise, 0 on the diagonal; IEEE division, product, sum and square root (the values of the same
// PyTorch operations on the CPU); NaN propagates as in clamp(min=0) and is written as the quiet NaN 0x7fc00000.
__global__ void clr_scores_kernel(const float* __restrict__ M, int64_t n, const float* __restrict__ row_mean,
                                  const float* __restrict__ row_std, const float* __restrict__ col_mean,
                                  const float* __restrict__ col_std, float* __restrict__ out) {
    const int64_t total = n * n;
    for (int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < total;
         k += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t i = k / n, j = k - i * n;
        const float v = M[k];
        float zr = __fdiv_rn(__fsub_rn(v, row_mean[i]), row_std[i]);
        float zc = __fdiv_rn(__fsub_rn(v, col_mean[j]), col_std[j]);
        zr = zr < 0.0f ? 0.0f : zr;
        zc = zc < 0.0f ? 0.0f : zc;
        float score = __fsqrt_rn(__fadd_rn(__fmul_rn(zr, zr), __fmul_rn(zc, zc)));
        if (score != score) score = __int_as_float(0x7fc00000);      // one quiet NaN, as on the CPU
        out[k] = i == j ? 0.0f : score;
    }
}

TENEX_KERNEL_CODE_MODULE(transposed_without_diagonal_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

// W = G (M without its diagonal), column-major: the input of the singular value decomposition.
void transposed_without_diagonal(const at::Tensor& M, at::Tensor W) {
    check_row_major(M, "M");
    check_column_major(W, "W");
    TORCH_CHECK(W.size(0) == M.size(0) && W.device() == M.device(), "W must match M");
    const c10::cuda::CUDAGuard guard(M.device());
    const int64_t n = M.size(0);
    if (n == 0) return;
    transposed_without_diagonal_kernel<<<tile_grid(n), dim3(kTile, kTileRows), 0, at::cuda::getCurrentCUDAStream()>>>(
        M.data_ptr<float>(), W.data_ptr<float>(), n);
    ND_CUDA_CHECK(cudaGetLastError());
}

// The singular values of the column-major matrix W (destroyed) from cusolverDnSgesvdj with the call of
// torch.linalg.svdvals on CUDA: econ = 1, no vectors, tolerance FLT_EPSILON, 400 sweeps. U and V are not
// referenced without vectors (compute-sanitizer memcheck with one-element buffers: no access); vector_floats
// elements are allocated for each of them (the full m k and n k of PyTorch when vector_floats < 0). Returns
// (S, info) on the device.
std::tuple<at::Tensor, at::Tensor> gesvdj_singular_values(at::Tensor W, int64_t vector_floats) {
    check_column_major(W, "W");
    const c10::cuda::CUDAGuard guard(W.device());
    const int n = static_cast<int>(W.size(0));
    TORCH_CHECK(W.size(0) <= std::numeric_limits<int>::max(), "W is too large for gesvdj");
    auto S = at::empty({n}, W.options());
    auto info = at::zeros({}, W.options().dtype(at::kInt));
    if (n == 0) return {S, info};
    auto& allocator = *c10::cuda::CUDACachingAllocator::get();
    const int64_t uv = vector_floats < 0 ? static_cast<int64_t>(n) * n : std::max<int64_t>(vector_floats, 1);
    auto U = allocator.allocate(sizeof(float) * uv);
    auto V = allocator.allocate(sizeof(float) * uv);
    SolverHandle solver;
    GesvdjParams params;
    int lwork = -1;
    ND_CUSOLVER_CHECK(cusolverDnSgesvdj_bufferSize(solver.handle, CUSOLVER_EIG_MODE_NOVECTOR, 1, n, n,
                                                   W.data_ptr<float>(), n, S.data_ptr<float>(),
                                                   static_cast<float*>(U.get()), n, static_cast<float*>(V.get()), n,
                                                   &lwork, params.params));
    TORCH_CHECK(lwork >= 0, "gesvdj_bufferSize returned ", lwork);
    auto work = allocator.allocate(sizeof(float) * static_cast<size_t>(std::max(lwork, 1)));
    ND_CUSOLVER_CHECK(cusolverDnSgesvdj(solver.handle, CUSOLVER_EIG_MODE_NOVECTOR, 1, n, n, W.data_ptr<float>(), n,
                                        S.data_ptr<float>(), static_cast<float*>(U.get()), n,
                                        static_cast<float*>(V.get()), n, static_cast<float*>(work.get()), lwork,
                                        info.data_ptr<int>(), params.params));
    return {S, info};
}

#ifdef TENEX_WORKFLOW_LINK
void cusolver_lu_solve(at::Tensor matrix, at::Tensor rhs) {
    check_column_major(matrix, "LU matrix");
    check_column_major(rhs, "LU right-hand side");
    const int n = static_cast<int>(matrix.size(0));
    const c10::cuda::CUDAGuard guard(matrix.device());
    SolverHandle solver;
    int work_size = 0;
    auto* a = matrix.data_ptr<float>();
    ND_CUSOLVER_CHECK(cusolverDnSgetrf_bufferSize(solver.handle, n, n, a, n, &work_size));
    TORCH_CHECK(work_size >= 0, "CUDA deconvolution: invalid LU workspace size");
    auto workspace = at::empty({work_size}, matrix.options());
    auto pivots = at::empty({n}, matrix.options().dtype(at::kInt));
    auto info = at::empty({}, pivots.options());
    ND_CUSOLVER_CHECK(cusolverDnSgetrf(solver.handle, n, n, a, n, workspace.data_ptr<float>(),
                                       pivots.data_ptr<int>(), info.data_ptr<int>()));
    TORCH_CHECK(info.item<int>() == 0, "CUDA deconvolution: cuSOLVER LU factorization failed");
    ND_CUSOLVER_CHECK(cusolverDnSgetrs(solver.handle, CUBLAS_OP_N, n, n, a, n, pivots.data_ptr<int>(),
                                       rhs.data_ptr<float>(), n, info.data_ptr<int>()));
    TORCH_CHECK(info.item<int>() == 0, "CUDA deconvolution: cuSOLVER LU solve failed");
}
#endif

// The workspace (floats) of cusolverDnSgetrf of cusolver_lu_solve for an n x n matrix on CUDA device `device_index`
// (cusolverDnSgetrf_bufferSize on a handle of its own, as the solve takes it).
int64_t getrf_workspace(int64_t n, int64_t device_index) {
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    if (n == 0) return 0;
    SolverHandle solver;
    int lwork = 0;
    const int m = static_cast<int>(n);
    ND_CUSOLVER_CHECK(cusolverDnSgetrf_bufferSize(solver.handle, m, m, nullptr, m, &lwork));
    return lwork;
}

// The workspace (floats) of the gesvdj call above for an n x n matrix.
int64_t gesvdj_workspace(int64_t n, int64_t device_index) {
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    if (n == 0) return 0;
    SolverHandle solver;
    GesvdjParams params;
    int lwork = -1;
    const int m = static_cast<int>(n);
    ND_CUSOLVER_CHECK(cusolverDnSgesvdj_bufferSize(solver.handle, CUSOLVER_EIG_MODE_NOVECTOR, 1, m, m, nullptr, m,
                                                   nullptr, nullptr, m, nullptr, m, &lwork, params.params));
    return lwork;
}

// LU = I + G and R = G (column-major), with G = M without its diagonal divided by divisor (a one-element float32
// device tensor) when divisor is given.
void deconvolution_system(const at::Tensor& M, const c10::optional<at::Tensor>& divisor, at::Tensor LU,
                          at::Tensor R) {
    check_row_major(M, "M");
    check_column_major(LU, "LU");
    check_column_major(R, "R");
    const int64_t n = M.size(0);
    TORCH_CHECK(LU.size(0) == n && R.size(0) == n, "LU and R must match M");
    const float* d = nullptr;
    if (divisor.has_value()) {
        TORCH_CHECK(divisor->is_cuda() && divisor->scalar_type() == at::kFloat && divisor->numel() == 1,
                    "divisor must be a one-element float32 CUDA tensor");
        d = divisor->data_ptr<float>();
    }
    const c10::cuda::CUDAGuard guard(M.device());
    if (n == 0) return;
    system_kernel<<<tile_grid(n), dim3(kTile, kTileRows), 0, at::cuda::getCurrentCUDAStream()>>>(
        M.data_ptr<float>(), d, LU.data_ptr<float>(), R.data_ptr<float>(), n);
    ND_CUDA_CHECK(cudaGetLastError());
}

// R(k, :) = R(perm[k], :), with perm the permutation of the LAPACK row interchanges in pivots (1-based int32):
// the rows that lu_solve gathers before its first triangular solve. In place, through column blocks of at most
// block_floats elements.
void permute_rows(at::Tensor R, const at::Tensor& pivots, int64_t block_floats) {
    check_column_major(R, "R");
    const int64_t n = R.size(0);
    TORCH_CHECK(pivots.scalar_type() == at::kInt && pivots.numel() == n, "pivots must be n int32 values");
    const c10::cuda::CUDAGuard guard(R.device());
    if (n == 0) return;
    auto piv = pivots.to(at::kCPU).contiguous();
    const int* p = piv.data_ptr<int>();
    auto perm_host = at::empty({n}, at::TensorOptions().dtype(at::kLong));
    int64_t* perm = perm_host.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) perm[i] = i;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t target = static_cast<int64_t>(p[i]) - 1;
        TORCH_CHECK(target >= 0 && target < n, "pivot out of range");
        std::swap(perm[i], perm[target]);
    }
    bool identity = true;
    for (int64_t i = 0; i < n && identity; ++i) identity = perm[i] == i;
    if (identity) return;
    auto perm_device = perm_host.to(R.device(), /*non_blocking=*/false);
    const int64_t cols = std::max<int64_t>(1, std::min<int64_t>(n, block_floats / n));
    auto tmp = at::empty({cols * n}, R.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    float* r = R.data_ptr<float>();
    for (int64_t j0 = 0; j0 < n; j0 += cols) {
        const int64_t c = std::min(cols, n - j0);
        const int64_t total = c * n;
        const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + kThreads - 1) / kThreads, 65535));
        gather_rows_kernel<<<grid, kThreads, 0, stream>>>(r, perm_device.data_ptr<int64_t>(), tmp.data_ptr<float>(),
                                                          n, j0, c);
        ND_CUDA_CHECK(cudaGetLastError());
        ND_CUDA_CHECK(cudaMemcpyAsync(r + j0 * n, tmp.data_ptr<float>(), sizeof(float) * total,
                                      cudaMemcpyDeviceToDevice, stream));
    }
}

// X(i, j) = 0 on the diagonal and where M(i, j) <= 0 (X column-major).
void mask_deconvolved(const at::Tensor& M, at::Tensor X) {
    check_row_major(M, "M");
    check_column_major(X, "X");
    const int64_t n = M.size(0);
    TORCH_CHECK(X.size(0) == n, "X must match M");
    const c10::cuda::CUDAGuard guard(M.device());
    if (n == 0) return;
    mask_kernel<<<tile_grid(n), dim3(kTile, kTileRows), 0, at::cuda::getCurrentCUDAStream()>>>(
        M.data_ptr<float>(), X.data_ptr<float>(), n);
    ND_CUDA_CHECK(cudaGetLastError());
}

// Largest singular value of G (M without its diagonal) by Golub-Kahan-Lanczos bidiagonalization with full
// reorthogonalization (two Gram-Schmidt passes). Stops at step k when |beta_k x_k| <= tol theta_k (theta_k the
// largest singular value of the bidiagonal matrix B_k, x its left singular vector), when the Krylov space is
// invariant, or after max_steps steps. Returns (theta, steps, relative residual).
std::tuple<double, int64_t, double> spectral_norm_lanczos(const at::Tensor& M, double tol, int64_t max_steps) {
    check_row_major(M, "M");
    TORCH_CHECK(tol > 0.0, "tol must be positive");
    const c10::cuda::CUDAGuard guard(M.device());
    const int64_t n = M.size(0);
    if (n == 0) return {0.0, 0, 0.0};
    const int64_t steps_cap = std::max<int64_t>(1, std::min<int64_t>(max_steps, n));
    auto opts = M.options().dtype(at::kDouble);
    auto V = at::empty({steps_cap + 1, n}, opts);
    auto U = at::empty({steps_cap, n}, opts);
    auto w = at::empty({n}, opts);
    auto h = at::empty({steps_cap + 1}, opts);
    auto scalar = at::empty({1}, opts);
    const int64_t chunks = (n + kChunkRows - 1) / kChunkRows;
    auto partial = at::empty({chunks, n}, opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* m = M.data_ptr<float>();
    double* v_all = V.data_ptr<double>();
    double* u_all = U.data_ptr<double>();
    double* wp = w.data_ptr<double>();
    double* hp = h.data_ptr<double>();
    const unsigned vb = blocks_for(n);
    const unsigned row_grid = static_cast<unsigned>(std::min<int64_t>(n, 65535));
    const dim3 col_grid(vb, static_cast<unsigned>(chunks));
    TORCH_CHECK(chunks <= 65535, "n is too large for the column product grid");

    auto norm = [&](const double* x) {
        sum_squares_kernel<<<1, kThreads, 0, stream>>>(x, scalar.data_ptr<double>(), n);
        ND_CUDA_CHECK(cudaGetLastError());
        double value = 0.0;
        ND_CUDA_CHECK(cudaMemcpyAsync(&value, scalar.data_ptr<double>(), sizeof(double), cudaMemcpyDeviceToHost,
                                      stream));
        ND_CUDA_CHECK(cudaStreamSynchronize(stream));
        return std::sqrt(value);
    };
    auto orthogonalize = [&](double* x, const double* basis, int count) {
        if (count <= 0) return;
        for (int pass = 0; pass < 2; ++pass) {
            dots_kernel<<<count, kThreads, 0, stream>>>(basis, x, hp, n);
            subtract_projection_kernel<<<vb, kThreads, 0, stream>>>(basis, hp, x, n, count);
        }
        ND_CUDA_CHECK(cudaGetLastError());
    };

    start_vector_kernel<<<vb, kThreads, 0, stream>>>(v_all, n);
    ND_CUDA_CHECK(cudaGetLastError());
    {
        const double nv = norm(v_all);
        scale_kernel<<<vb, kThreads, 0, stream>>>(v_all, v_all, 1.0 / nv, n);
    }
    std::vector<double> alpha, beta;
    double theta = 0.0, residual = 0.0;
    int64_t steps = 0;
    for (int64_t j = 0; j < steps_cap; ++j) {
        double* vj = v_all + j * n;
        double* uj = u_all + j * n;
        // u_j = G v_j - beta_{j-1} u_{j-1}, orthogonalized against u_0 .. u_{j-1}
        rows_product_kernel<<<row_grid, kThreads, 0, stream>>>(m, vj, uj, n);
        ND_CUDA_CHECK(cudaGetLastError());
        if (j > 0) axpy_kernel<<<vb, kThreads, 0, stream>>>(uj, uj - n, beta[j - 1], n);
        orthogonalize(uj, u_all, static_cast<int>(j));
        const double a = norm(uj);
        alpha.push_back(a);
        steps = j + 1;
        if (!(a > 0.0) || !std::isfinite(a)) {
            // G v_j lies in the span of the earlier u: the Krylov space is invariant (or the matrix is not finite).
            if (!std::isfinite(a)) theta = a;
            else if (j == 0) theta = 0.0;
            else theta = invariant_subspace_norm(alpha, beta);
            residual = 0.0;
            break;
        }
        scale_kernel<<<vb, kThreads, 0, stream>>>(uj, uj, 1.0 / a, n);
        // w = G^T u_j - alpha_j v_j, orthogonalized against v_0 .. v_j
        columns_partial_kernel<<<col_grid, kThreads, 0, stream>>>(m, uj, partial.data_ptr<double>(), n);
        columns_total_kernel<<<vb, kThreads, 0, stream>>>(partial.data_ptr<double>(), wp, n, chunks);
        ND_CUDA_CHECK(cudaGetLastError());
        axpy_kernel<<<vb, kThreads, 0, stream>>>(wp, vj, a, n);
        orthogonalize(wp, v_all, static_cast<int>(j + 1));
        const double b = norm(wp);
        beta.push_back(b);
        auto pair = top_singular_pair(alpha, beta);
        theta = std::get<0>(pair);
        residual = theta > 0.0 ? std::fabs(b) * std::get<1>(pair) / theta : 0.0;
        if (!std::isfinite(theta)) break;
        if (residual <= tol || !(b > 0.0)) break;
        scale_kernel<<<vb, kThreads, 0, stream>>>(wp, v_all + (j + 1) * n, 1.0 / b, n);
    }
    ND_CUDA_CHECK(cudaGetLastError());
    return {theta, steps, residual};
}

// LU factorization of the column-major matrix A in place with the fixed order above. Returns (pivots, info):
// pivots int32 in the LAPACK convention, info the first zero pivot (1-based) or 0, both on the device.
// panel_kernel: 0 chooses (the cooperative grid kernel for panels of more than 1,024 rows when the device runs
// it), 1 the one-block kernel, 2 the cooperative kernel wherever it fits; the bits are the same.
// The blocks of the cooperative panel kernel of lu_factor_fixed that can be resident at once on the current device (0:
// the one-block kernel).
int64_t lu_coop_blocks() {
    int device = 0, cooperative = 0, sms = 0, per_sm = 0;
    ND_CUDA_CHECK(cudaGetDevice(&device));
    ND_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    ND_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ND_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, lu_panel_coop_kernel, kCoopThreads, 0));
    return cooperative && per_sm > 0 ? static_cast<int64_t>(sms) * per_sm : 0;
}

// The device tensors (bytes, in the order of their allocation) of lu_factor_fixed and lu_solve_fixed of an n x n system
// on the current device with a row-permutation buffer of at most `block_floats` floats: the pivots and the info, the
// arrays of the panels, then the int64 permutation and the buffer of the permutation (the plans of their callers).
std::vector<int64_t> fixed_solve_blocks(int64_t n, int64_t block_floats) {
    const int64_t pub_blocks = std::max<int64_t>(lu_coop_blocks(), 1);
    const int64_t cols = std::max<int64_t>(1, std::min<int64_t>(n, block_floats / std::max<int64_t>(n, 1)));
    return {4 * n, 4, 4 * 2 * pub_blocks * kPanel, 4 * 2 * pub_blocks, 8 * 2 * pub_blocks, 4 * 2 * kPanel, 8 * n,
            4 * cols * n};
}

std::tuple<at::Tensor, at::Tensor> lu_factor_fixed(at::Tensor A, int64_t panel_kernel) {
    check_column_major(A, "A");
    const c10::cuda::CUDAGuard guard(A.device());
    const int64_t n = A.size(0);
    auto pivots = at::empty({n}, A.options().dtype(at::kInt));
    auto info = at::zeros({}, A.options().dtype(at::kInt));
    if (n == 0) return {pivots, info};
    auto stream = at::cuda::getCurrentCUDAStream();
    float* a = A.data_ptr<float>();
    int* piv = pivots.data_ptr<int>();
    // The grid of the cooperative panel kernel: the blocks that can be resident at once (0: one-block kernel).
    const int64_t coop_blocks = lu_coop_blocks();
    const int64_t pub_blocks = std::max<int64_t>(coop_blocks, 1);
    auto pub_rows = at::empty({2 * pub_blocks * kPanel}, A.options());
    auto pub_best = at::empty({2 * pub_blocks}, A.options());
    auto pub_index = at::empty({2 * pub_blocks}, A.options().dtype(at::kLong));
    auto row_j = at::empty({2 * kPanel}, A.options());
    // Super-panels of kSuperPanel columns: their panels are factored with the updates restricted to the columns
    // of the super-panel; then the later columns take the interchanges, the rows of the super-panel (the
    // updates of its earlier panels and the triangular solve of each panel) and one update pass in which every
    // element subtracts the sums of the panels in turn. Each element sees the operations of the panel by panel
    // order (the interchanges only move rows that the updates treat alike).
    for (int64_t s0 = 0; s0 < n; s0 += kSuperPanel) {
        const int64_t s1 = std::min<int64_t>(n, s0 + kSuperPanel);
        for (int64_t k0 = s0; k0 < s1; k0 += kPanel) {
            const int w = static_cast<int>(std::min<int64_t>(kPanel, s1 - k0));
            const int64_t rows = n - k0;
            const int64_t blocks = std::min<int64_t>(coop_blocks, (rows + kCoopThreads - 1) / kCoopThreads);
            if (coop_blocks > 0 && panel_kernel != 1 && (rows > kPanelThreads || panel_kernel == 2) &&
                (rows + blocks * kCoopThreads - 1) / (blocks * kCoopThreads) <= kCoopRows) {
                unsigned grid_blocks = static_cast<unsigned>(blocks);
                int* info_ptr = info.data_ptr<int>();
                float* pr = pub_rows.data_ptr<float>();
                float* pb = pub_best.data_ptr<float>();
                int64_t* pi = pub_index.data_ptr<int64_t>();
                float* rj = row_j.data_ptr<float>();
                int64_t nn = n, kk = k0;
                int ww = w;
                void* args[] = {&a, &nn, &kk, &ww, &piv, &info_ptr, &pr, &pb, &pi, &rj};
                ND_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(lu_panel_coop_kernel),
                                                          dim3(grid_blocks), dim3(kCoopThreads), args, 0, stream));
            } else {
                lu_panel_kernel<<<1, kPanelThreads, 0, stream>>>(a, n, k0, w, piv, info.data_ptr<int>());
                ND_CUDA_CHECK(cudaGetLastError());
            }
            launch_swaps(a, n, k0, w, piv, s0, k0, stream);
            launch_swaps(a, n, k0, w, piv, k0 + w, s1, stream);
            // U12 = L11^{-1} A12 and A22 -= L21 U12 within the columns of the super-panel
            launch_triangular(false, a, a, n, k0, w, k0 + w, s1, stream);
            launch_trailing(false, true, a, a, a, n, k0 + w, k0 + w, k0, w, n - k0 - w, s1 - k0 - w, stream);
        }
        for (int64_t k0 = s0; k0 < s1; k0 += kPanel) {
            const int w = static_cast<int>(std::min<int64_t>(kPanel, s1 - k0));
            launch_swaps(a, n, k0, w, piv, 0, s0, stream);
            launch_swaps(a, n, k0, w, piv, s1, n, stream);
        }
        if (s1 >= n) break;
        for (int64_t k0 = s0; k0 < s1; k0 += kPanel) {
            const int w = static_cast<int>(std::min<int64_t>(kPanel, s1 - k0));
            // the rows of panel k0 in the later columns: the earlier panels of the super-panel, then L11^{-1}
            launch_trailing(false, true, a, a, a, n, k0, s1, s0, static_cast<int>(k0 - s0), w, n - s1, stream);
            launch_triangular(false, a, a, n, k0, w, s1, n, stream);
        }
        launch_trailing(false, true, a, a, a, n, s1, s1, s0, static_cast<int>(s1 - s0), n - s1, n - s1, stream);
    }
    return {pivots, info};
}

// X = A^{-1} B in place of the column-major B, from the factors and pivots of lu_factor_fixed: B = P B (the
// interchanges in order, through column blocks of at most block_floats elements), forward substitution with the
// unit lower factor, back substitution with the upper factor, in the fixed order above.
void lu_solve_fixed(const at::Tensor& LU, const at::Tensor& pivots, at::Tensor B, int64_t block_floats) {
    check_column_major(LU, "LU");
    check_column_major(B, "B");
    const int64_t n = LU.size(0);
    TORCH_CHECK(B.size(0) == n && B.device() == LU.device(), "B must match LU");
    const c10::cuda::CUDAGuard guard(LU.device());
    if (n == 0) return;
    permute_rows(B, pivots, block_floats);
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* lu = LU.data_ptr<float>();
    float* b = B.data_ptr<float>();
    for (int64_t k0 = 0; k0 < n; k0 += kSolvePanel) {
        const int w = static_cast<int>(std::min<int64_t>(kSolvePanel, n - k0));
        launch_triangular(false, lu, b, n, k0, w, 0, n, stream);
        launch_trailing(false, false, b, lu, b, n, k0 + w, 0, k0, w, n - k0 - w, n, stream);
    }
    const int64_t last = ((n - 1) / kSolvePanel) * kSolvePanel;
    for (int64_t k0 = last; k0 >= 0; k0 -= kSolvePanel) {
        const int w = static_cast<int>(std::min<int64_t>(kSolvePanel, n - k0));
        launch_triangular(true, lu, b, n, k0, w, 0, n, stream);
        launch_trailing(true, false, b, lu, b, n, 0, 0, k0, w, k0, n, stream);
    }
}

// The CLR statistics (row mean, row std, column mean, column std) of the row-major float32 CUDA matrix M, as
// defined above (std with m - 1). Returns float32 tensors of n values each.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> clr_statistics(const at::Tensor& M) {
    check_row_major(M, "M");
    const c10::cuda::CUDAGuard guard(M.device());
    const int64_t n = M.size(0);
    TORCH_CHECK(n >= 2, "CLR statistics need at least two variables");
    int log2m = 0;
    while ((int64_t{1} << log2m) < n) ++log2m;
    const int f_bits = 62 - log2m;
    auto u64 = M.options().dtype(at::kLong);
    auto maxima = at::zeros({2, n}, u64), sums = at::zeros({2, n}, u64);
    auto mean = at::empty({2, n}, M.options()), stdev = at::empty({2, n}, M.options());
    auto* mx = reinterpret_cast<unsigned long long*>(maxima.data_ptr<int64_t>());
    auto* sm = reinterpret_cast<unsigned long long*>(sums.data_ptr<int64_t>());
    const float* m = M.data_ptr<float>();
    float* mu = mean.data_ptr<float>();
    const dim3 grid = tile_grid(n), block(kStatTile, kTileRows);
    const unsigned lines_grid = blocks_for(2 * n);
    auto stream = at::cuda::getCurrentCUDAStream();
    clr_max_kernel<false><<<grid, block, 0, stream>>>(m, n, nullptr, nullptr, mx, mx + n);
    clr_sum_kernel<false><<<grid, block, 0, stream>>>(m, n, f_bits, nullptr, nullptr, mx, mx + n, sm, sm + n);
    clr_finish_kernel<false><<<lines_grid, kThreads, 0, stream>>>(mx, sm, 2 * n, n, f_bits, mu);
    ND_CUDA_CHECK(cudaGetLastError());
    maxima.zero_();
    sums.zero_();
    clr_max_kernel<true><<<grid, block, 0, stream>>>(m, n, mu, mu + n, mx, mx + n);
    clr_sum_kernel<true><<<grid, block, 0, stream>>>(m, n, f_bits, mu, mu + n, mx, mx + n, sm, sm + n);
    clr_finish_kernel<true><<<lines_grid, kThreads, 0, stream>>>(mx, sm, 2 * n, n, f_bits, stdev.data_ptr<float>());
    ND_CUDA_CHECK(cudaGetLastError());
    return {mean[0], stdev[0], mean[1], stdev[1]};
}

// The CLR scores of the row-major float32 CUDA matrix M from its statistics (n float32 values each, the standard
// deviations already clamped), as a new n x n tensor.
at::Tensor clr_scores(const at::Tensor& M, const at::Tensor& row_mean, const at::Tensor& row_std,
                      const at::Tensor& col_mean, const at::Tensor& col_std) {
    check_row_major(M, "M");
    const int64_t n = M.size(0);
    for (const at::Tensor* t : {&row_mean, &row_std, &col_mean, &col_std}) {
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->numel() == n && t->is_contiguous(),
                    "the statistics must be n contiguous float32 values on the device of M");
    }
    const c10::cuda::CUDAGuard guard(M.device());
    auto out = at::empty_like(M);
    if (n == 0) return out;
    const int64_t total = n * n;
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + kThreads - 1) / kThreads, 65535 * 8));
    clr_scores_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        M.data_ptr<float>(), n, row_mean.data_ptr<float>(), row_std.data_ptr<float>(), col_mean.data_ptr<float>(),
        col_std.data_ptr<float>(), out.data_ptr<float>());
    ND_CUDA_CHECK(cudaGetLastError());
    return out;
}

// The fixed-order solve of lu_factor_fixed and lu_solve_fixed on the host, element by element as defined above
// (serial loops, std::fma): the reference of the tests. A and B are column-major float32 CPU tensors (B becomes X);
// returns the first zero pivot (1-based) or 0.
int64_t solve_fixed_reference(at::Tensor A, at::Tensor B) {
    TORCH_CHECK(!A.is_cuda() && !B.is_cuda(), "A and B must be CPU tensors");
    TORCH_CHECK(A.scalar_type() == at::kFloat && B.scalar_type() == at::kFloat, "A and B must be float32");
    const int64_t n = A.size(0);
    TORCH_CHECK(A.dim() == 2 && A.size(1) == n && B.dim() == 2 && B.size(0) == n, "A must be n x n, B n x m");
    TORCH_CHECK(n <= 1 || (A.stride(0) == 1 && A.stride(1) == n), "A must be column-major contiguous");
    const int64_t m = B.size(1);
    TORCH_CHECK(n <= 1 || m <= 1 || (B.stride(0) == 1 && B.stride(1) == n), "B must be column-major contiguous");
    float* a = A.data_ptr<float>();
    float* b = B.data_ptr<float>();
    auto at_ = [&](int64_t i, int64_t j) -> float& { return a[i + j * n]; };
    auto bt = [&](int64_t i, int64_t l) -> float& { return b[i + l * n]; };
    int64_t info = 0;
    std::vector<int64_t> piv(n);
    for (int64_t k0 = 0; k0 < n; k0 += kPanel) {
        const int64_t k1 = std::min<int64_t>(n, k0 + kPanel);
        for (int64_t j = k0; j < k1; ++j) {
            float best = -1.0f;
            int64_t p = j;
            for (int64_t i = j; i < n; ++i) {
                const float v = std::fabs(at_(i, j));
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            piv[j] = p;
            if (p != j) for (int64_t l = 0; l < n; ++l) std::swap(at_(j, l), at_(p, l));
            const float pivot = at_(j, j);
            if (pivot == 0.0f && info == 0) info = j + 1;
            for (int64_t i = j + 1; i < n; ++i) {
                if (pivot != 0.0f) at_(i, j) = at_(i, j) / pivot;
            }
            for (int64_t l = j + 1; l < k1; ++l) {
                for (int64_t i = j + 1; i < n; ++i) at_(i, l) = std::fma(-at_(i, j), at_(j, l), at_(i, l));
            }
        }
        for (int64_t r = k0 + 1; r < k1; ++r) {
            for (int64_t l = k1; l < n; ++l) {
                for (int64_t j = k0; j < r; ++j) at_(r, l) = std::fma(-at_(r, j), at_(j, l), at_(r, l));
            }
        }
        for (int64_t l = k1; l < n; ++l) {
            for (int64_t i = k1; i < n; ++i) {
                float s = 0.0f;
                for (int64_t j = k0; j < k1; ++j) s = std::fma(at_(i, j), at_(j, l), s);
                at_(i, l) = at_(i, l) - s;
            }
        }
    }
    for (int64_t j = 0; j < n; ++j) {
        if (piv[j] != j) for (int64_t l = 0; l < m; ++l) std::swap(bt(j, l), bt(piv[j], l));
    }
    for (int64_t l = 0; l < m; ++l) {
        for (int64_t k0 = 0; k0 < n; k0 += kSolvePanel) {
            const int64_t k1 = std::min<int64_t>(n, k0 + kSolvePanel);
            for (int64_t r = k0 + 1; r < k1; ++r) {
                for (int64_t j = k0; j < r; ++j) bt(r, l) = std::fma(-at_(r, j), bt(j, l), bt(r, l));
            }
            for (int64_t i = k1; i < n; ++i) {
                float s = 0.0f;
                for (int64_t j = k0; j < k1; ++j) s = std::fma(at_(i, j), bt(j, l), s);
                bt(i, l) = bt(i, l) - s;
            }
        }
        for (int64_t k0 = ((n - 1) / kSolvePanel) * kSolvePanel; k0 >= 0; k0 -= kSolvePanel) {
            const int64_t k1 = std::min<int64_t>(n, k0 + kSolvePanel);
            for (int64_t i = k1 - 1; i >= k0; --i) {
                bt(i, l) = bt(i, l) / at_(i, i);
                for (int64_t r = k0; r < i; ++r) bt(r, l) = std::fma(-at_(r, i), bt(i, l), bt(r, l));
            }
            for (int64_t r = 0; r < k0; ++r) {
                float s = 0.0f;
                for (int64_t j = k1 - 1; j >= k0; --j) s = std::fma(at_(r, j), bt(j, l), s);
                bt(r, l) = bt(r, l) - s;
            }
        }
    }
    return info;
}

#ifndef TENEX_WORKFLOW_LINK
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, true, false);
    // (the cuSOLVER handle of PyTorch that the reference sequence of the method makes on a thread: refused before it is
    // made when the device cannot hold it, solver_handle_room.h)
    m.def("require_torch_solver_handle_room", [](int64_t device) {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        tenex_code::require_torch_solver_handle_room("network deconvolution");
    });
    m.def("note_torch_solver_handle", [](int64_t device) {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        tenex_code::note_torch_solver_handle();
    });
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    m.def("transposed_without_diagonal", &transposed_without_diagonal);
    m.def("gesvdj_singular_values", &gesvdj_singular_values);
    m.def("gesvdj_workspace", &gesvdj_workspace);
    m.def("deconvolution_system", &deconvolution_system);
    m.def("permute_rows", &permute_rows);
    m.def("mask_deconvolved", &mask_deconvolved);
    m.def("spectral_norm_lanczos", &spectral_norm_lanczos);
    m.def("lu_factor_fixed", &lu_factor_fixed, py::arg("A"), py::arg("panel_kernel") = 0);
    m.def("lu_solve_fixed", &lu_solve_fixed);
    m.def("solve_fixed_reference", &solve_fixed_reference);
    m.def("clr_statistics", &clr_statistics);
    m.def("clr_scores", &clr_scores);
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(m, {{"gesvdj_workspace", 1, nullptr}, {"require_torch_solver_handle_room", 0, nullptr}});
}
#endif
