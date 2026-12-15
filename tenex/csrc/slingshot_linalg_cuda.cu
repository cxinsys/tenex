// Slingshot linear algebra using NVIDIA libraries directly. Numeric workspaces
// stay on the device. Only solver status flags cross the host boundary.
// CPU reference implementations are intentionally not called from this file.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cfloat>
#include <climits>
#include <algorithm>
#include <limits>

#include "pseudotime_device_memory.cuh"
#include "pseudotime_ops.h"
#include "slingshot_ext80_cuda.cuh"
#include "kernel_code.h"
#include "blas_handle_room.h"
#include "solver_handle_room.h"

namespace tnx_pt {
namespace {
using torch::Tensor;
namespace wide = slingshot_ext80;

// (a workspace that the library could not allocate is a failure for memory: tnx_pt::raise_device_out_of_memory)
void solver_check(cusolverStatus_t status, const char* operation) {
    if (status == CUSOLVER_STATUS_ALLOC_FAILED) tnx_pt::raise_device_out_of_memory(operation, 0);
    TORCH_CHECK(status == CUSOLVER_STATUS_SUCCESS, operation,
                " failed with cuSOLVER status ", int(status));
}
void blas_check(cublasStatus_t status, const char* operation) {
    if (status == CUBLAS_STATUS_ALLOC_FAILED) tnx_pt::raise_device_out_of_memory(operation, 0);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, operation,
                " failed with cuBLAS status ", int(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) {
        TORCH_CHECK(count <= SIZE_MAX / sizeof(T), "CUDA workspace size overflow");
        data = static_cast<T*>(tnx_pt::device_malloc(std::max<size_t>(1, count) * sizeof(T),
                                                     "a Slingshot linear algebra workspace"));
    }
    ~Buffer() { if (data) (void)cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Solver {
    cusolverDnHandle_t handle = nullptr;
    explicit Solver(cudaStream_t stream) {
        tenex_code::require_solver_handle_room("Slingshot");   // (solver_handle_room.h)
        solver_check(cusolverDnCreate(&handle), "cusolverDnCreate");
        tenex_code::charge_solver_handle(handle);
        const auto status = cusolverDnSetStream(handle, stream);
        if (status != CUSOLVER_STATUS_SUCCESS) {
            tenex_code::destroy_solver_handle(handle); handle = nullptr;
            solver_check(status, "cusolverDnSetStream");
        }
    }
    ~Solver() { if (handle) tenex_code::destroy_solver_handle(handle); }
};
struct Blas {
    cublasHandle_t handle = nullptr;
    explicit Blas(cudaStream_t stream) {
        // (blas_handle_room.h; the float64 products of cuBLAS)
        blas_check(tenex_code::create_blas_handle(&handle, "Slingshot", tenex_code::kBlasFloat64), "cublasCreate");
        try {
            blas_check(cublasSetStream(handle, stream), "cublasSetStream");
            blas_check(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
            blas_check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
            blas_check(cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_NOT_ALLOWED), "cublasSetAtomicsMode");
        } catch (...) { tenex_code::destroy_blas_handle(handle); handle = nullptr; throw; }
    }
    ~Blas() { if (handle) tenex_code::destroy_blas_handle(handle); }
};

int status_on_host(const int* flag, cudaStream_t stream) {
    int status;
    C10_CUDA_CHECK(cudaMemcpyAsync(&status, flag, sizeof(status), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    return status;
}
void solver_info(const int* flag, cudaStream_t stream, const char* operation) {
    const int info = status_on_host(flag, stream);
    TORCH_CHECK(info == 0, operation, " failed with info=", info,
                ", and no CPU or other solver is used instead");
}

// Center in binary80, then write column-major coordinates (or their transpose)
// for the m >= n domain of the cuSOLVER bidiagonal SVD.
__global__ void center_pc1(const double* x, int n, int d, bool transpose,
                           double* a, int* status) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= d) return;
    auto sum = wide::from_double(0.0);
    for (int row = 0; row < n; ++row) {
        const double value = x[int64_t(row) * d + col];
        if (!isfinite(value)) atomicExch(status, 1);
        sum = wide::add(sum, wide::from_double(value));
    }
    const double mean = wide::to_double(wide::divide(sum, wide::from_double(double(n))));
    for (int row = 0; row < n; ++row) {
        const int64_t pos = transpose ? int64_t(row) * d + col : int64_t(col) * n + row;
        const double centered = x[int64_t(row) * d + col] - mean;
        a[pos] = centered;
        if (!isfinite(centered)) atomicExch(status, 1);
    }
}
__global__ void pc1_displacement(const double* s, const double* vectors,
                                 int n, int d, bool transpose, double* out, int* status) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < d) {
        // LAPACK DBDSDC defines VT(1,1)=+1 for a one-column problem.
        // DGESVD may instead put a negative sign in VT. Preserve the source
        // convention from the matrix dimension, never from a reference vector.
        const double direction = d == 1 ? 1.0 :
            (transpose ? vectors[col] : vectors[int64_t(col) * d]);
        out[col] = (10.0 * (s[0] / sqrt(double(n - 1)))) * direction;
        if (!isfinite(out[col])) atomicExch(status, 1);
    }
}
// The same principal component as its standard deviation s[0] / sqrt(n - 1) (out[0]) and
// its direction (out[1 .. d]), with the sign convention of pc1_displacement.
__global__ void pc1_components(const double* s, const double* vectors,
                               int n, int d, bool transpose, double* out, int* status) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col == 0) {
        out[0] = s[0] / sqrt(double(n - 1));
        if (!isfinite(out[0])) atomicExch(status, 1);
    }
    if (col < d) {
        const double direction = d == 1 ? 1.0 :
            (transpose ? vectors[col] : vectors[int64_t(col) * d]);
        out[1 + col] = direction;
        if (!isfinite(direction)) atomicExch(status, 1);
    }
}

__global__ void prepare_pair(const double* centers, const double* cov,
                              const int64_t* counts, int i, int j, int d,
                              bool full, bool regularized, double* a,
                              double* delta, double* identity, int* status) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < d) {
        delta[q] = centers[int64_t(i) * d + q] - centers[int64_t(j) * d + q];
        if (!isfinite(delta[q])) atomicExch(status, 1);
    }
    if (q >= int64_t(d) * d) return;
    const int row = q % d, col = q / d;
    double left = cov[(int64_t(i) * d + row) * d + col];
    double right = cov[(int64_t(j) * d + row) * d + col];
    if (regularized && counts) {
        if (counts[i] <= 1) left = 0.0;
        if (counts[j] <= 1) right = 0.0;
    }
    a[q] = full || row == col ? left + right : 0.0;
    identity[q] = row == col ? 1.0 : 0.0;
    if (!isfinite(a[q])) atomicExch(status, 1);
}
__global__ void ridge_pair(double* a, const double* singular, const int64_t* counts,
                            int i, int j, int k, int d, bool full, bool* flags) {
    if (threadIdx.x || blockIdx.x) return;
    const bool structural = full && counts &&
        (max(int64_t(0), counts[i] - 1) + max(int64_t(0), counts[j] - 1) < d);
    const bool ridge = structural || singular[0] <= DBL_EPSILON ||
        singular[d - 1] <= 1e-12 * singular[0];
    flags[int64_t(i) * k + j] = flags[int64_t(j) * k + i] = ridge;
    if (ridge) {
        double scale = DBL_EPSILON;
        for (int col = 0; col < d; ++col) scale = fmax(scale, fabs(a[int64_t(col) * d + col]));
        for (int col = 0; col < d; ++col) a[int64_t(col) * d + col] += 1e-8 * scale;
    }
}
// This is the measured reciprocal 1-norm condition number, not LAPACK's
// iterative estimator. It is exposed under that name by the CUDA API.
__global__ void pair_condition(const double* original, const double* inverse,
                                int i, int j, int k, int d, bool reference,
                                double* conditions, int* status) {
    if (threadIdx.x || blockIdx.x) return;
    double norm = 0.0, invnorm = 0.0;
    for (int col = 0; col < d; ++col) {
        double a = 0.0, b = 0.0;
        for (int row = 0; row < d; ++row) {
            a += fabs(original[int64_t(col) * d + row]);
            b += fabs(inverse[int64_t(col) * d + row]);
        }
        norm = fmax(norm, a); invnorm = fmax(invnorm, b);
    }
    const double reciprocal = (1.0 / norm) / invnorm;
    conditions[int64_t(i) * k + j] = conditions[int64_t(j) * k + i] = reciprocal;
    if (!isfinite(reciprocal)) { *status = 1; return; }
    if (!reference) return;
    const double window = 64.0 * DBL_EPSILON * fmax(fabs(reciprocal), DBL_EPSILON);
    if (fabs(reciprocal - DBL_EPSILON) <= window) *status = 2;
    else if (reciprocal < DBL_EPSILON) *status = 3;
}
__global__ void publish_pair(const double* quadratic, int i, int j, int k,
                              double* raw, int* status) {
    if (threadIdx.x || blockIdx.x) return;
    const double value = sqrt(*quadratic);
    if (!isfinite(value)) *status = 1;
    raw[int64_t(i) * k + j] = raw[int64_t(j) * k + i] = value;
}
__global__ void distance_floor(const double* raw, int k, double* floored) {
    if (threadIdx.x || blockIdx.x) return;
    double smallest = __longlong_as_double(0x7ff0000000000000LL);
    for (int64_t q = 0; q < int64_t(k) * k; ++q)
        if (raw[q] > 0.0) smallest = fmin(smallest, raw[q]);
    const double floor = smallest / 1e6;
    for (int64_t q = 0; q < int64_t(k) * k; ++q)
        floored[q] = q / k == q % k ? 0.0 : fmax(raw[q], floor);
}
TENEX_KERNEL_CODE_MODULE(center_pc1);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

namespace {
// First principal component of the rows of x (centered, not scaled) with the cuSOLVER
// bidiagonal SVD; `kind` 0 writes the displacement of pc1_displacement (d values), 1 the
// standard deviation and the direction of pc1_components (1 + d values).
Tensor pc1_cuda(const Tensor& x, int kind) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat64 && x.is_contiguous(),
                "CUDA PC1 requires contiguous CUDA float64 coordinates");
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 2 && x.size(1) >= 1 &&
                x.size(0) <= INT_MAX && x.size(1) <= INT_MAX,
                "invalid CUDA PC1 dimensions");
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int n = int(x.size(0)), d = int(x.size(1));
    const bool transpose = n < d;
    const int rows = std::max(n, d), cols = std::min(n, d);
    Solver solver(stream);
    Buffer<double> a(size_t(n) * d), singular(cols), u(size_t(rows) * cols),
        vt(size_t(cols) * cols), rwork(std::max(1, cols - 1));
    Buffer<int> status(1);
    C10_CUDA_CHECK(cudaMemsetAsync(status.data, 0, sizeof(int), stream));
    center_pc1<<<(int64_t(d) + 127) / 128, 128, 0, stream>>>(x.data_ptr<double>(), n, d, transpose, a.data, status.data);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(status_on_host(status.data, stream) == 0, "CUDA PC1 coordinates must be finite");
    int size;
    solver_check(cusolverDnDgesvd_bufferSize(solver.handle, rows, cols, &size), "cusolverDnDgesvd_bufferSize");
    Buffer<double> work(size);
    solver_check(cusolverDnDgesvd(solver.handle, 'S', 'S', rows, cols, a.data, rows,
        singular.data, u.data, rows, vt.data, cols, work.data, size, rwork.data, status.data), "cusolverDnDgesvd");
    solver_info(status.data, stream, "CUDA PC1 SVD");
    Tensor out = torch::empty({kind == 0 ? int64_t(d) : int64_t(d) + 1}, x.options());
    if (kind == 0) {
        pc1_displacement<<<(int64_t(d) + 127) / 128, 128, 0, stream>>>(singular.data,
            transpose ? u.data : vt.data, n, d, transpose, out.data_ptr<double>(), status.data);
    } else {
        pc1_components<<<(int64_t(d) + 127) / 128, 128, 0, stream>>>(singular.data,
            transpose ? u.data : vt.data, n, d, transpose, out.data_ptr<double>(), status.data);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(status_on_host(status.data, stream) == 0,
                kind == 0 ? "CUDA PC1 produced a nonfinite displacement"
                          : "CUDA PC1 produced a nonfinite component");
    return out;
}
}  // namespace

torch::Tensor slingshot_pc1_displacement_cuda(const Tensor& x) {
    return pc1_cuda(x, 0);
}

torch::Tensor slingshot_pc1_components_cuda(const Tensor& x) {
    return pc1_cuda(x, 1);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> slingshot_covariance_distances_cuda(
        const Tensor& centers, const Tensor& cov, const Tensor& counts,
        bool full, bool regularized) {
    TORCH_CHECK(centers.is_cuda() && cov.is_cuda() && centers.device() == cov.device() &&
                centers.scalar_type() == torch::kFloat64 && cov.scalar_type() == torch::kFloat64 &&
                centers.is_contiguous() && cov.is_contiguous(), "invalid CUDA covariance storage");
    TORCH_CHECK(centers.dim() == 2 && centers.size(0) >= 1 && centers.size(0) <= INT_MAX &&
                centers.size(1) >= 1 && centers.size(1) <= 46340, "invalid CUDA covariance dimensions");
    const int k = int(centers.size(0)), d = int(centers.size(1));
    TORCH_CHECK(cov.sizes() == torch::IntArrayRef({k, d, d}), "invalid CUDA covariance shape");
    const int64_t* count_data = nullptr;
    if (counts.defined()) {
        TORCH_CHECK(counts.is_cuda() && counts.device() == centers.device() &&
            counts.scalar_type() == torch::kInt64 && counts.is_contiguous() && counts.numel() == k,
            "invalid CUDA cluster counts");
        count_data = counts.data_ptr<int64_t>();
    }
    TORCH_CHECK(!regularized || count_data, "regularized CUDA distances require hard-label counts");
    const c10::cuda::CUDAGuard guard(centers.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    Solver solver(stream); Blas blas(stream);
    Tensor raw = torch::zeros({k, k}, centers.options());
    Tensor floored = torch::empty_like(raw);
    Tensor rcond = torch::full({k, k}, std::numeric_limits<double>::quiet_NaN(), centers.options());
    Tensor flags = torch::zeros({k, k}, centers.options().dtype(torch::kBool));
    Buffer<double> a(size_t(d) * d), original(size_t(d) * d), inverse(size_t(d) * d),
        delta(d), left(d), quadratic(1), singular(d), svd_matrix(regularized ? size_t(d) * d : 1),
        rwork(std::max(1, d - 1));
    Buffer<int> pivots(d), status(1);
    int lu_size;
    solver_check(cusolverDnDgetrf_bufferSize(solver.handle, d, d, a.data, d, &lu_size), "cusolverDnDgetrf_bufferSize");
    int svd_size = 1;
    if (regularized) solver_check(cusolverDnDgesvd_bufferSize(solver.handle, d, d, &svd_size), "cusolverDnDgesvd_bufferSize");
    Buffer<double> work(std::max(lu_size, svd_size));
    const double one = 1.0, zero = 0.0;
    for (int i = 0; i < k; ++i) for (int j = 0; j < i; ++j) {
        C10_CUDA_CHECK(cudaMemsetAsync(status.data, 0, sizeof(int), stream));
        prepare_pair<<<(d * d + 127) / 128, 128, 0, stream>>>(centers.data_ptr<double>(),
            cov.data_ptr<double>(), count_data, i, j, d, full, regularized,
            a.data, delta.data, inverse.data, status.data);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        TORCH_CHECK(status_on_host(status.data, stream) == 0,
            "Slingshot reference covariance contains nonfinite values: a cluster has fewer than two observed cells (its "
            "covariance is not defined), or the coordinates are so large that the covariance overflows the binary64 "
            "range (rescale the coordinates)");
        if (regularized) {
            C10_CUDA_CHECK(cudaMemcpyAsync(svd_matrix.data, a.data, sizeof(double) * size_t(d) * d, cudaMemcpyDeviceToDevice, stream));
            solver_check(cusolverDnDgesvd(solver.handle, 'N', 'N', d, d, svd_matrix.data, d,
                singular.data, nullptr, d, nullptr, d, work.data, svd_size, rwork.data, status.data), "cusolverDnDgesvd");
            solver_info(status.data, stream, "CUDA covariance rank SVD");
            ridge_pair<<<1, 1, 0, stream>>>(a.data, singular.data, count_data, i, j, k, d, full, flags.data_ptr<bool>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        C10_CUDA_CHECK(cudaMemcpyAsync(original.data, a.data, sizeof(double) * size_t(d) * d, cudaMemcpyDeviceToDevice, stream));
        solver_check(cusolverDnDgetrf(solver.handle, d, d, a.data, d, work.data, pivots.data, status.data), "cusolverDnDgetrf");
        const int factor_info = status_on_host(status.data, stream);
        TORCH_CHECK(factor_info <= 0, "Slingshot reference covariance has a zero pivot in row ", factor_info, " of its LU factorization");
        TORCH_CHECK(factor_info == 0, "CUDA covariance factorization received invalid argument ", -factor_info);
        solver_check(cusolverDnDgetrs(solver.handle, CUBLAS_OP_N, d, d, a.data, d,
            pivots.data, inverse.data, d, status.data), "cusolverDnDgetrs");
        solver_info(status.data, stream, "CUDA covariance inverse");
        pair_condition<<<1, 1, 0, stream>>>(original.data, inverse.data, i, j, k, d,
            !regularized, rcond.data_ptr<double>(), status.data);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int condition_status = status_on_host(status.data, stream);
        TORCH_CHECK(condition_status != 2, "Slingshot CUDA covariance is within the unresolved binary80 reciprocal-condition boundary");
        TORCH_CHECK(condition_status != 3, "Slingshot reference covariance is numerically singular (rcond < DBL_EPSILON)");
        TORCH_CHECK(condition_status == 0, "CUDA covariance has a nonfinite condition number");
        blas_check(cublasDgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, d, d,
            &one, delta.data, 1, inverse.data, d, &zero, left.data, 1), "cublasDgemm");
        blas_check(cublasDgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, d,
            &one, left.data, 1, delta.data, d, &zero, quadratic.data, 1), "cublasDgemm");
        publish_pair<<<1, 1, 0, stream>>>(quadratic.data, i, j, k, raw.data_ptr<double>(), status.data);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        TORCH_CHECK(status_on_host(status.data, stream) == 0, "CUDA covariance produced an invalid quadratic form");
    }
    distance_floor<<<1, 1, 0, stream>>>(raw.data_ptr<double>(), k, floored.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {raw, floored, rcond, flags};
}
}  // namespace tnx_pt
