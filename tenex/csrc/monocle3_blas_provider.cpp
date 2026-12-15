// BLAS/LAPACK provider of the exact Monocle 3 path (TENEX code): fills
// tnx_traj::ppt::BlasLapack with the native reproduction of the OpenBLAS 0.3.33 routines
// (tenex/csrc/openblas_native/, namespace tnx_ob033), whose functions have exactly
// the provider signatures. See monocle3_blas_provider.h.
#include "monocle3_blas_provider.h"

#include "openblas_native/include/openblas033_native.h"

namespace tnx_pt {

namespace {
tnx_traj::ppt::BlasLapack make_provider() {
    tnx_traj::ppt::BlasLapack provider{};
    provider.dgemm = &tnx_ob033::dgemm;
    provider.dgemv = &tnx_ob033::dgemv;
    provider.dgesv = &tnx_ob033::dgesv;
    provider.dlange = &tnx_ob033::dlange;
    provider.dgecon = &tnx_ob033::dgecon;
    provider.dgesv_zero_skipping = &tnx_ob033::dgesv_zero_skipping;
    provider.dgemm_nn_takes_driver = &tnx_ob033::dgemm_nn_takes_driver;
    provider.dgemm_k_panel_floor = &tnx_ob033::dgemm_k_panel_floor;
    provider.dgemm_nn_part = &tnx_ob033::dgemm_nn_part;
    provider.dgemm_nn_chain_rows = &tnx_ob033::dgemm_nn_chain_rows;
    provider.dgesv_threads = &tnx_ob033::dgesv_threads;
    return provider;
}
}  // namespace

const tnx_traj::ppt::BlasLapack& monocle3_blas_provider() {
    // Validate an explicit ISA before entering the status-returning pipeline,
    // which would otherwise collapse a configuration exception to internal_error.
    (void)tnx_ob033::current_isa();
    static const tnx_traj::ppt::BlasLapack provider = make_provider();
    return provider;
}

const char* monocle3_blas_isa() { return tnx_ob033::isa_name(tnx_ob033::current_isa()); }

}  // namespace tnx_pt
