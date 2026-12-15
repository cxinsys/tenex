/* C++ API of the native SciPy 1.18.1 eigsh (Arnaud) replay used by TENEX
 * DPT. Contract: eigsh(A, k=nev, which='LM', ncv=None, maxiter=None, tol=0,
 * v0=numpy.random.RandomState(seed).standard_normal(n)) on the float64 copy
 * of a CSR matrix in its stored order, as reached by Scanpy 1.12.4
 * Neighbors.compute_eigen, with the libscipy_openblas 0.3.31.dev SkylakeX
 * kernels at one BLAS thread. Output order is eigsh's (ascending).
 *
 * Status codes: 0 success, negative values are ArnaudStatus (arnaud_state.h)
 * or -40..-44 (CPU host arithmetic not the binary80 contract), -100 (memory),
 * -101 (page-locked host memory of the device run, kStatusHostPinned),
 * <= -1000 (CUDA runtime error -1000 - cudaError_t).
 */
#pragma once
#include <cstdint>

#if defined(__CUDACC__) || defined(TENEX_WITH_CUDA)
#include <cuda_runtime.h>
#endif

namespace tnx_dpt {

// CPU twin. indices are column indices in [0, n). v0 == nullptr draws the
// RandomState(seed) start vector natively (seed in [0, 2^32 - 1]).
// evals[nev], evecs[n * nev] (column-major), ritz_estimates[nev] (Arnaud
// workl(ihb) after dseupd: rnorm * |last row of the Ritz basis|), all
// ascending. diagnostics[8]: iter, nconv, info, operator calls, refinements,
// columns, ncv, maxiter. Any output pointer except evals/evecs may be null.
// threads: worker threads of the loops over the n rows (0 selects the OpenMP
// default); the results do not depend on it. The loops run on one thread below
// kParallelRows rows.
constexpr std::int64_t kParallelRows = 32768;
int arnaud_eigsh_cpu(std::int64_t n, std::int32_t nev, const std::int64_t *indptr,
                     const std::int32_t *indices, const double *values, const double *v0,
                     std::int64_t seed, double *evals, double *evecs, double *ritz_estimates,
                     std::int64_t *diagnostics, std::int64_t threads = 0);

#if defined(__CUDACC__) || defined(TENEX_WITH_CUDA)
// Device-resident CUDA replay. All array arguments are device pointers except
// diagnostics_host (host, may be null). The stream is used for every launch
// and allocation (stream ordered); the call returns after the stream work of
// this call has completed.
// The device bytes of the buffers of arnaud_eigsh_device for n rows, nev eigenpairs and ncv vectors (<= 0: the
// default), each at a multiple of 512 bytes.
unsigned long long arnaud_eigsh_device_bytes(long long n, int nev, int ncv = 0);
// The device memory of `bytes` bytes (at a multiple of 512 bytes) from which arnaud_eigsh_device carves its buffers
// in the calling thread, instead of the stream-ordered pool of the runtime, until a call with nullptr: the caller sizes
// it with arnaud_eigsh_device_bytes and keeps it until the call has returned.
void arnaud_use_device_arena(void *base, unsigned long long bytes);
int arnaud_eigsh_device(cudaStream_t stream, long long n, int nev, int ncv, long long maxiter,
                        double tol, const long long *indptr, const int *indices, const double *values,
                        const double *v0, long long seed, double *evals, double *evecs,
                        double *ritz_estimates, long long *diagnostics_host, long long trace_capacity,
                        long long *t_iter, int *t_col, int *t_refine, double *t_rnorm, double *t_wnorm);
#endif

// The status of a device run whose page-locked control block the host could not give (ArnaudStatus
// kStatusHostPinned of arnaud_state.h).
constexpr int kStatusPinnedHostMemory = -101;

const char *arnaud_status_message(int status);

}  // namespace tnx_dpt
