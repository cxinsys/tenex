/* Vector forms of the dense CPU loops of the Arnaud replay (dpt_arnaud_cpu.cpp).
 *
 * Each function evaluates elements that openblas_order.h defines one at a
 * time, several at once: a vector lane holds one element (one row of V, or
 * one of the four dgemv 'T' lanes of a column) and receives the operations of
 * the scalar function in the same order, so the bits are those of the scalar
 * path. The AVX2 + FMA versions (cpu_vector_avx2.cpp) are chosen at run time
 * when the CPU has them; the test hook dpt_cpu_isa = scalar or avx2 requests one (an
 * unavailable request is an error). Compile with -ffp-contract=off.
 */
#pragma once
#include <cstdint>

namespace tnx_dpt {
namespace cpu_vector {

struct Kernels {
    // dgemv 'T' block values of `count` columns of the 4x4-kernel group (each
    // column: four fused lanes over rows [begin, begin + size), size a multiple
    // of 4 and begin a multiple of 4, reduced as ob_reduce_four_lanes).
    // column c is a + lda * c; out[c * out_stride] receives its value.
    void (*gemv_t_group4)(const double *a, std::int64_t lda, int count, const double *x,
                          std::int64_t begin, std::int64_t size, double *out, std::int64_t out_stride);
    // ob_gemv_n_subtract_row for rows [r0, r1) (all below rows & ~3, r1 - r0 a
    // multiple of 4): y[row] = ob_gemv_n_subtract_row(a, lda, ., cols, x, row, y[row]).
    void (*gemv_n_subtract_rows)(const double *a, std::int64_t lda, int cols, const double *x,
                                 std::int64_t r0, std::int64_t r1, double *y);
    // The row update of restart_update (dsapps V Q and the residual) for rows
    // [r0, r1) (all below rows & ~3, r1 - r0 a multiple of 4).
    void (*restart_rows)(double *v, std::int64_t n, int kev, int kplusp, const double *q, int ldq,
                         bool beta, double h_kev, double sigma, double *resid, std::int64_t r0,
                         std::int64_t r1);
};

// The kernels of the selected instruction set, or nullptr for the scalar
// path (first call: detection and the request of the hook dpt_cpu_isa).
const Kernels *kernels();
const char *isa_name();

extern const Kernels kAvx2Kernels;

}  // namespace cpu_vector
}  // namespace tnx_dpt
