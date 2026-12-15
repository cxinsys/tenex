// Host loops of the trajectory modules split over worker threads.
//
// parallel_ranges(n, threads, min_per_thread, body) calls body(begin, end) on contiguous ranges that partition [0, n),
// one range per worker. It uses at most `threads` workers and fewer when a range would hold less than min_per_thread
// items; with one worker body(0, n) runs on the calling thread. The workers are threads of the host pool of the
// package (host_loops.h run_units), which a child of fork() makes anew; each range runs with the SSE control and
// status register (rounding mode, flush-to-zero, denormals-are-zero) and the x87 control word of the caller, so an
// item gets the same arithmetic on every thread. An item's result must not depend on the other items of its range:
// then the results do not depend on the number of workers. A body may throw (for example std::bad_alloc): the other
// ranges still run, and the exception of the worker with the lowest range is thrown on the calling thread after
// them. Under the stop of a host call (host_loops.h StopScope) the ranges that have not started are skipped once the
// call is stopped, and the loop throws Stopped on the calling thread.
#pragma once

#include <algorithm>
#include <cstdint>

#include "host_loops.h"

namespace tnx_traj {

template <class Body>
void parallel_ranges(int64_t n, int64_t threads, int64_t min_per_thread, const Body& body) {
    if (n <= 0) return;
    int64_t workers = std::max<int64_t>(1, threads);
    if (min_per_thread > 1) workers = std::min<int64_t>(workers, std::max<int64_t>(1, n / min_per_thread));
    workers = std::min<int64_t>(workers, n);
    run_units(workers, workers, [&](int64_t worker) {
        const int64_t begin = n * worker / workers, end = n * (worker + 1) / workers;
        if (begin < end) body(begin, end);
    });
}

}  // namespace tnx_traj
