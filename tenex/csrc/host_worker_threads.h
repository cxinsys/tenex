// Parallel loops of the host paths of the pseudotime functions.
//
// The loops run on the host pool of the package (trajectory/common/host_loops.h run_units: one pool of worker threads
// for the process, which a child of fork() makes anew), not on the OpenMP threads of ATen, which a child of fork()
// cannot use after its parent ran a parallel region. parallel_for divides its range into contiguous ranges of at least
// `grain_size` items, about 16 for each thread, which the threads take in turn (the items of a range must not depend on
// the other items of their range, as for at::parallel_for, whose ranges follow the thread count), and each range runs
// in the arithmetic state of the calling thread and with one ATen thread on its own thread (the operators of ATen that
// a range calls run on that thread, as inside a parallel region of ATen). A host entry point of DPT, PAGA, the
// neighbor search, the steps of DPT, Slingshot and the principal graphs reads the thread count when it starts
// (host_threads: the documented setting, torch.get_num_threads()) and runs the operators of ATen on its calling thread
// (trajectory_bridge.h HostLoops), so a host call starts no OpenMP thread.
#pragma once

#include <ATen/Parallel.h>
#if __has_include(<c10/util/ParallelGuard.h>)
#include <c10/util/ParallelGuard.h>
#endif

#include <algorithm>
#include <cstdint>

#include "trajectory/common/host_loops.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace tnx_pt {
namespace bridge {

// True on a thread that runs inside an active parallel region (pseudotime_trajectory.cpp).
bool inside_parallel_region();

// The thread count of the loops of the host call of the calling thread (the setting when its entry started), or the
// thread count of ATen outside a call.
inline int64_t host_threads() {
    const int64_t threads = tnx_traj::host_call_threads();
    return threads > 0 ? threads : std::max(1, at::get_num_threads());
}

// at::parallel_for on the host pool: function(b, e) on the ranges of at::parallel_for.
template <class Function>
void parallel_for(int64_t begin, int64_t end, int64_t grain_size, const Function& function) {
    if (begin >= end) return;
#if !__has_include(<c10/util/ParallelGuard.h>)
    // PyTorch 2.2 on Intel macOS has no guard for nested ATen regions.
    // Keep this loop on its caller so ATen controls the only thread pool.
    function(begin, end);
    tnx_traj::throw_if_stopped();
#else
    const int64_t iterations = end - begin;
    const int64_t threads = host_threads();
    if (iterations <= std::max<int64_t>(grain_size, 1) || threads < 2 || inside_parallel_region()) {
        const c10::ParallelGuard guard(true);
        function(begin, end);
        tnx_traj::throw_if_stopped();
        return;
    }
    // (ranges of at least `grain_size` items, about 16 for each thread, which the threads take in turn: the calling
    // thread polls the stop of the call between its ranges, host_loops.h)
    const int64_t share = (iterations + 16 * threads - 1) / (16 * threads);
    const int64_t chunk = std::max<int64_t>(std::max<int64_t>(grain_size, 1), share);
    const int64_t ranges = (iterations + chunk - 1) / chunk;
    tnx_traj::run_units(ranges, threads, [&](int64_t unit) {
        const int64_t b = begin + unit * chunk;
        if (b >= end) return;
        // (the operators of ATen in a range run on its thread, as inside a parallel region of ATen)
        const c10::ParallelGuard guard(true);
#if defined(_OPENMP)
        const int saved = omp_get_max_threads();
        if (saved != 1) omp_set_num_threads(1);
#endif
        try {
            function(b, std::min(end, b + chunk));
        } catch (...) {
#if defined(_OPENMP)
            if (saved != 1) omp_set_num_threads(saved);
#endif
            throw;
        }
#if defined(_OPENMP)
        if (saved != 1) omp_set_num_threads(saved);
#endif
    });
#endif
}

// Gives the threads of the pool of OpenMP the default floating-point state for the rest of the running host call of
// the calling thread (once for each call; nothing in a child of fork(), whose operators of ATen run on the calling
// thread). Without such a call it does nothing.
void prepare_worker_threads();

// prepare_worker_threads before an elementwise operation of the tensor library over `elements` values on the host,
// which splits them over threads only above at::internal::GRAIN_SIZE values.
inline void prepare_worker_threads_for(int64_t elements) {
    if (elements > at::internal::GRAIN_SIZE && at::get_num_threads() > 1 && !inside_parallel_region())
        prepare_worker_threads();
}

}  // namespace bridge
}  // namespace tnx_pt
