/* CPU torch glue and Python bindings of the native eigsh (Arnaud) replay.
 * The numerical work is in dpt_arnaud_cpu.cpp (self-contained kernels, no
 * external BLAS/LAPACK, fail closed when the host arithmetic is not the
 * binary80 contract) and, for CUDA tensors, dpt_arnaud_torch_cuda.cu. */
#include "dpt_arnaud/dpt_arnaud_torch.h"

#include <ATen/Parallel.h>

#include "dpt_arnaud/dpt_arnaud.h"
#include "trajectory_bridge.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace tnx_pt {
namespace {

void check_arnaud_status(int status) {
    TORCH_CHECK(status == 0, "the DPT eigensolver failed with status ",
                status, ": ", tnx_dpt::arnaud_status_message(status));
}

int64_t checked_seed(int64_t seed) {
    TORCH_CHECK(seed >= 0 && seed <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "the native DPT eigensolver reproduces numpy.random.RandomState(seed) and requires "
                "an integer seed in [0, 2**32 - 1]");
    return seed;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_arnaud_cpu(const torch::Tensor& indptr_input, const torch::Tensor& indices_input,
                           const torch::Tensor& data_input, int64_t n_components, int64_t seed) {
    TORCH_CHECK(!data_input.is_cuda() && !indptr_input.is_cuda() && !indices_input.is_cuda(),
                "symmetric_eigen_arnaud_cpu requires CPU tensors");
    TORCH_CHECK(indptr_input.dim() == 1 && indices_input.dim() == 1 && data_input.dim() == 1,
                "CSR arrays must be one-dimensional");
    TORCH_CHECK(data_input.scalar_type() == torch::kFloat32 || data_input.scalar_type() == torch::kFloat64,
                "CSR data must be float32 or float64");
    TORCH_CHECK(indptr_input.scalar_type() == torch::kInt64 || indptr_input.scalar_type() == torch::kInt32,
                "CSR indptr must be int32 or int64");
    TORCH_CHECK(indices_input.scalar_type() == torch::kInt64 || indices_input.scalar_type() == torch::kInt32,
                "CSR indices must be int32 or int64");
    checked_seed(seed);
    const int64_t n = indptr_input.numel() - 1;
    TORCH_CHECK(n >= 2, "the matrix needs at least two rows");
    const int64_t k = std::min<int64_t>(n - 1, n_components);
    TORCH_CHECK(k >= 1, "n_components must be positive");
    torch::Tensor indptr_t = indptr_input.contiguous();
    torch::Tensor indices_t = indices_input.contiguous();
    torch::Tensor data_t = data_input.contiguous();
    // Exact conversions in C++: int64 row pointers, int32 column indices, and
    // the float64 copy of the stored values (Scanpy: matrix.astype(float64)).
    std::vector<int64_t> indptr(n + 1);
    for (int64_t i = 0; i <= n; ++i)
        indptr[i] = indptr_t.scalar_type() == torch::kInt64 ? indptr_t.data_ptr<int64_t>()[i]
                                                           : indptr_t.data_ptr<int32_t>()[i];
    TORCH_CHECK(indptr[0] == 0, "CSR indptr must start at zero");
    for (int64_t i = 0; i < n; ++i) TORCH_CHECK(indptr[i + 1] >= indptr[i], "CSR indptr must be non-decreasing");
    const int64_t nnz = indptr[n];
    TORCH_CHECK(indices_t.numel() >= nnz && data_t.numel() >= nnz, "CSR arrays are shorter than indptr[-1]");
    std::vector<int32_t> indices(nnz);
    std::vector<double> values(nnz);
    for (int64_t e = 0; e < nnz; ++e) {
        const int64_t col = indices_t.scalar_type() == torch::kInt64 ? indices_t.data_ptr<int64_t>()[e]
                                                                     : indices_t.data_ptr<int32_t>()[e];
        TORCH_CHECK(col >= 0 && col < n, "CSR column index out of range");
        indices[e] = static_cast<int32_t>(col);
        values[e] = data_t.scalar_type() == torch::kFloat32 ? static_cast<double>(data_t.data_ptr<float>()[e])
                                                            : data_t.data_ptr<double>()[e];
    }
    std::vector<double> evals(k), evecs(static_cast<size_t>(n) * k), ritz(k);
    // The loops over the rows run in parallel from kParallelRows rows (host_loops.h).
    if (n >= tnx_dpt::kParallelRows && bridge::host_threads() > 1) bridge::prepare_worker_threads();
    const int status = tnx_dpt::arnaud_eigsh_cpu(n, static_cast<int32_t>(k), indptr.data(), indices.data(),
                                                  values.data(), nullptr, seed, evals.data(), evecs.data(),
                                                  ritz.data(), nullptr, bridge::host_threads());
    check_arnaud_status(status);
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor values_desc = torch::empty({k}, options);
    torch::Tensor vectors_desc = torch::empty({n, k}, options);
    torch::Tensor ritz_desc = torch::empty({k}, options);
    double* pv = values_desc.data_ptr<double>();
    double* pz = vectors_desc.data_ptr<double>();
    double* pr = ritz_desc.data_ptr<double>();
    for (int64_t c = 0; c < k; ++c) {
        pv[c] = evals[k - 1 - c];
        pr[c] = ritz[k - 1 - c];
        const double* src = evecs.data() + static_cast<size_t>(n) * (k - 1 - c);
        for (int64_t i = 0; i < n; ++i) pz[i * k + c] = src[i];
    }
    return {values_desc, vectors_desc, ritz_desc};
}

void register_dpt_arnaud_bindings(pybind11::module& m) {
    m.def(
        "symmetric_eigen_arnaud",
        [](const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data,
           int64_t n_components, int64_t seed) {
            tnx_pt::bridge::HostCallArithmetic fpu_guard(data);
#if defined(TENEX_WITH_CUDA)
            if (data.is_cuda()) return symmetric_eigen_arnaud_cuda(indptr, indices, data, n_components, seed);
#endif
            return symmetric_eigen_arnaud_cpu(indptr, indices, data, n_components, seed);
        },
        "native replay of SciPy 1.18.1 eigsh (Arnaud, mode 1, 'LM', RandomState(seed) start "
        "vector): descending float64 eigenvalues, eigenvectors and Ritz estimates");
    m.attr("_dpt_arnaud_abi") = 1;
}

}  // namespace tnx_pt
