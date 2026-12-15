#pragma once

// One-thread execution of ATen library arithmetic on the CPU.
//
// Some CPU stages call ATen operators whose floating-point results depend on
// the number of threads that run them: the LAPACK eigensolver behind
// at::linalg_eigh, the BLAS products behind at::matmul, and ATen reductions
// that split one sum across threads. TENEX defines these stages by their
// arithmetic with one thread, the reference environment of the fixed native
// profile, so that a result does not depend on the host thread count.
//
// OneThreadScope sets the ATen intra-op thread count of the calling thread to
// one for its lifetime. With the OpenMP backend of ATen this also sets the
// OpenMP and MKL thread counts that ATen operators use, and the previous
// count is restored on exit. TENEX loops whose results are independent of the
// thread count (each output computed by one thread in a fixed order) stay
// outside such a scope and keep their parallelism.
//
// A PyTorch build with the native thread-pool backend cannot change its
// thread count after the pool has started. The scope then requires that the
// count is already one and fails closed otherwise, instead of returning a
// result that depends on the host.

#include <ATen/Config.h>
#include <ATen/Parallel.h>
#include <c10/util/Exception.h>

namespace tnx_pt {

class OneThreadScope {
public:
    OneThreadScope() : previous_(at::get_num_threads()) {
#if AT_PARALLEL_OPENMP
        at::set_num_threads(1);
        changed_ = true;
#endif
        TORCH_CHECK(
            at::get_num_threads() == 1,
            "TENEX runs this CPU stage with one ATen thread so that its result does not "
            "depend on the host thread count, but this PyTorch build cannot change its "
            "thread count at run time. Call torch.set_num_threads(1) before the first "
            "parallel operation of the process.");
    }
    ~OneThreadScope() {
        if (changed_) at::set_num_threads(previous_);
    }
    OneThreadScope(const OneThreadScope&) = delete;
    OneThreadScope& operator=(const OneThreadScope&) = delete;

private:
    int previous_;
    bool changed_ = false;
};

}  // namespace tnx_pt
