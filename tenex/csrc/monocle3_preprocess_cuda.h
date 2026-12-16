// estimate_size_factors() and preprocess_cds(method = "PCA" or "LSI") of the Monocle 3 pathway on a CUDA device
// (monocle3_preprocess_cuda.cu): the stages over every stored entry, cell and gene run on the GPU.
//
//   size factors        the cell totals and their logarithms on the GPU, the mean of the logarithms on the host: the
//                       values of the exact path (trajectory/monocle3_preprocess/preprocess.h) bit for bit;
//   normalization, gene sums, kept genes, the orders of the entries by gene and by cell, column statistics (PCA),
//   TF-IDF values (LSI)
//                       on the GPU, each value by one thread in the order of the exact path (the inverse document
//                       frequencies of LSI, one for each kept gene, on the host);
//   truncated SVD       each of its arrays (the two compressed forms of the kept matrix and the two bases) lives
//                       on the GPU or on the host, and the operations on it run there: on the GPU the Gram-Schmidt
//                       products (DGEMV) and the restart products of a basis on the GPU in the orders of the exact
//                       path, on the host the operations of the exact path; a sparse product runs on the GPU only
//                       when its estimated time there is shorter (product_on_host), or when the host does not hold
//                       its compressed form with the rest of the call; the norms, the inner product of
//                       the centering, the sum of a left vector and the partial sums of the restart products on the
//                       host from copies of the vectors; the control and the small SVD on the host.
// The results are those of the exact path bit for bit, wherever each operation runs.
//
// Memory: every stage plans its device memory from its need and the room of the device. A stage that does not fit
// runs over ranges of cells or of kept genes, and the arrays of the SVD that do not fit stay on the host. The results
// do not depend on the plan. The least units of the stages that run on the device (one cell or gene with the vectors
// of its stage; the SVD has none, its least plan keeps every array on the host) and the copies of the results are
// checked when the call starts (start_call), and a call whose largest least unit does not fit the device is refused
// before any work (tenex_memory::DeviceRefusal). The tiny branch (fewer than 6 cells or kept genes) and the dense
// normalization path run on the host.
#pragma once

#if defined(TENEX_WITH_CUDA)
#include <c10/core/Device.h>

#include "trajectory/monocle3_preprocess/preprocess.h"

namespace tnx_pt::mprep_cuda {

struct PlanReport {
    bool on_device = false;     // the step ran on the GPU (else its host form)
    int64_t need_bytes = 0;     // the device memory of its largest stage as planned
    int64_t batches = 0;        // the largest number of batches (or windows of a pass) of a stage
    bool streamed = false;      // a form of the kept matrix or a basis of the SVD stayed on the host
    int64_t host_bytes = 0;     // the host memory of the call as planned when it started
    // where the SVD ran each of its parts: the products A x (row form), the products A^T z (column form), the left
    // basis and the right basis (true: on the device)
    bool rows_on_device = false, cols_on_device = false, q_on_device = false, p_on_device = false;
};
PlanReport& last_plan();

// The start of a call on the GPU (before size_factors and preprocess; size_factors null when the call makes them):
// resets the plan report, plans the stages for the room of the device (the kept matrix whole or in batches, the
// placement of the arrays of the SVD), checks the host memory of the call (the largest of its phases: what every plan
// takes, the arrays that these plans keep on the host, with the cap of the kept entries of a batch lowered to what the
// host holds, and the tiny branch on the host when it cannot be excluded; tenex_memory::HostRefusal), and refuses the
// call when the least unit of one of its stages that run on the device, or the copies of its results on the device,
// do not fit it (tenex_memory::DeviceRefusal), so that a call is refused before any work or runs to its end (unless
// the room of the device falls during the call because of other processes: a stage then checks the host arrays that
// the call did not count when it makes them).
void start_call(c10::DeviceIndex device, const tnx_traj::mprep::Counts& counts, const double* size_factors,
                const tnx_traj::mprep::PreprocessSettings& settings, bool size_factors_in_call);
// The start of a call of estimate_size_factors alone: the same for its one stage and the copy of the size factors.
void start_size_factors(c10::DeviceIndex device, const tnx_traj::mprep::Counts& counts);

tnx_traj::Status size_factors(c10::DeviceIndex device, const tnx_traj::mprep::Counts& counts, bool round_exprs,
                              tnx_traj::mprep::SizeFactorMethod method, tnx_traj::mprep::SizeFactorResult* out,
                              tnx_traj::Diagnostics* diagnostics);

tnx_traj::Status preprocess(c10::DeviceIndex device, const tnx_traj::mprep::Counts& counts, const double* size_factors,
                            const tnx_traj::mprep::PreprocessSettings& settings,
                            tnx_traj::mprep::PreprocessResult* out, tnx_traj::Diagnostics* diagnostics);

}  // namespace tnx_pt::mprep_cuda
#endif
