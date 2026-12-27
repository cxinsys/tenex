/* Torch-facing entry points of the native SciPy 1.18.1 eigsh (Arnaud) replay
 * used as the default TENEX DPT eigensolver (see dpt_arnaud.h). The
 * unrestarted Lanczos solver (symmetric_eigen_cpu/cuda) is available as
 * eigensolver="lanczos". */
#pragma once
#include "../torch_bindings.h"
#include <tuple>

namespace tnx_pt {

// eigsh(T64, k=n_components, which='LM', v0=RandomState(seed).standard_normal(n))
// of the float64 copy of the CSR matrix (float32 or float64 data, stored
// entry order). Returns float64 eigenvalues in descending order, the float64
// (n, n_components) eigenvectors in the same order, and the Arnaud Ritz
// estimates in the same order (Scanpy compute_eigen with sort='decrease').
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_arnaud_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                           const torch::Tensor& data, int64_t n_components, int64_t seed);
#if defined(TENEX_WITH_CUDA)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_arnaud_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                            const torch::Tensor& data, int64_t n_components, int64_t seed);
// The device bytes that symmetric_eigen_arnaud_cuda takes now on `device` for a matrix of n rows and nnz stored values
// and k eigenpairs: the new segments of the PyTorch allocator (beside the free blocks of its segments) for its int64
// and int32 copies of the matrix, its outputs, the arena of the buffers of the eigensolver and the descending copies
// of the outputs, all held at one time.
int64_t dpt_eigensolver_bytes(int64_t n, int64_t nnz, int64_t k, c10::DeviceIndex device);
// Refuses (tenex_memory::DeviceRefusal, MemoryRefusalError in Python) when those bytes exceed the room of the device for
// a unit that does not split (tnx_pt::memory::device_capacity): the eigensolver takes its buffers at once, so a
// smaller share of a retry cannot help. `when` names the point of the check in the text.
void require_dpt_eigensolver_room(int64_t n, int64_t nnz, int64_t k, c10::DeviceIndex device, const char* when);
#endif

// DPT eigensolver selector of dpt_pipeline_native / paga_dpt_pipeline_native.
enum DptEigensolver : int64_t { kDptEigensolverArnaud = 0, kDptEigensolverLanczos = 1 };

void register_dpt_arnaud_bindings(pybind11::module& m);

}  // namespace tnx_pt
