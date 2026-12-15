// The floating-point state of the host computations of mHTE (both paths): IEEE round to nearest without flush to zero
// or denormals as zero, on the calling thread and on every thread of a parallel region, whatever the state of the
// caller (torch.set_flush_denormal(True), a library built with fast math) or of the worker threads, which keep the
// state they were created with. The state of the thread is restored when the scope ends. Also the interruption of the
// host work (InterruptScope) and the host memory available to a plan (host_room).
#pragma once

#include <ATen/Parallel.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "host_pool.h"
#include "test_hooks.h"
#include "trajectory/common/host_memory.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#define HTE_HOST_MXCSR 1
#endif

namespace histogram_te {

class HostFpuScope {
  public:
    HostFpuScope() {
#if defined(HTE_HOST_MXCSR)
        constexpr unsigned int flush_to_zero = 0x8000u, rounding = 0x6000u, denormals_are_zero = 0x0040u;
        saved_ = _mm_getcsr();
        const unsigned int wanted = saved_ & ~(flush_to_zero | rounding | denormals_are_zero);
        if (wanted != saved_) _mm_setcsr(wanted);
#elif defined(__aarch64__) && defined(__GNUC__)
        // FPCR: FZ (bit 24), RMode (bits 22-23), FZ16 (bit 19)
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(saved_));
        const uint64_t wanted = saved_ & ~((uint64_t(1) << 24) | (uint64_t(3) << 22) | (uint64_t(1) << 19));
        if (wanted != saved_) __asm__ __volatile__("msr fpcr, %0" : : "r"(wanted));
#endif
    }
    ~HostFpuScope() {
#if defined(HTE_HOST_MXCSR)
        if (_mm_getcsr() != saved_) _mm_setcsr(saved_);
#elif defined(__aarch64__) && defined(__GNUC__)
        __asm__ __volatile__("msr fpcr, %0" : : "r"(saved_));
#endif
    }
    HostFpuScope(const HostFpuScope&) = delete;
    HostFpuScope& operator=(const HostFpuScope&) = delete;

  private:
#if defined(HTE_HOST_MXCSR)
    unsigned int saved_ = 0;
#else
    uint64_t saved_ = 0;
#endif
};

// the host pool of the package (host_pool.h)
using tnx_host::HostBody;
using tnx_host::HostPool;
using tnx_host::HostPoolApi;
using tnx_host::host_loop_depth;
using tnx_host::host_pool_api;
using tnx_host::own_host_pool_api;
using tnx_host::use_shared_host_pool;

// The interruption of a host call (Ctrl-C). A call that opens an InterruptScope on its thread has its parallel loops
// (parallel_for) poll `pending` on that thread between chunks of work (at most every 50 ms) and stop every thread of
// the loop once a signal is pending; after the loop, outside any parallel region, `raise` throws the pending error on
// that thread. check() polls at once between batches. Other threads (and calls without a scope) are not affected.
// While the calling thread waits in a poll (for the GIL), the other threads of the loop go on with its chunks.
class InterruptScope {
  public:
    InterruptScope(bool (*pending)(), void (*raise)())
        : pending_(pending), raise_(raise), caller_(std::this_thread::get_id()), previous_(slot()) {
        slot() = this;
    }
    ~InterruptScope() { slot() = previous_; }
    InterruptScope(const InterruptScope&) = delete;
    InterruptScope& operator=(const InterruptScope&) = delete;
    static InterruptScope* current() { return slot(); }
    bool stopped() const { return stop_.load(std::memory_order_relaxed); }
    // on the calling thread, at most every 50 ms: whether a signal is pending (then every thread stops)
    void poll() {
        if (stopped() || std::this_thread::get_id() != caller_) return;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_ < std::chrono::milliseconds(50)) return;
        last_ = now;
        if (pending_()) stop_.store(true, std::memory_order_relaxed);
    }
    // outside a parallel region: throw the pending error once stopped
    void raise_if_stopped() {
        if (stopped() && host_loop_depth() == 0) raise_();
    }
    // between batches: poll now, and throw when a signal is pending
    void check() {
        last_ = std::chrono::steady_clock::time_point{};
        poll();
        raise_if_stopped();
    }

  private:
    static InterruptScope*& slot() {
        thread_local InterruptScope* scope = nullptr;
        return scope;
    }
    bool (*pending_)();
    void (*raise_)();
    std::thread::id caller_;
    InterruptScope* previous_;
    std::atomic<bool> stop_{false};
    std::chrono::steady_clock::time_point last_{};
};

// A parallel loop on the host pool (tnx_host::run_loop: the pool of host_pool_api, the part on each worker in the
// stage of the calling thread when the module has stage hooks) with the IEEE state on every thread; under an
// InterruptScope of the calling thread every chunk is skipped once a signal is pending, and the calling thread polls
// after each of its chunks. The first error of a chunk is thrown on the calling thread once the loop has ended.
template <typename F>
inline void parallel_for(int64_t begin, int64_t end, int64_t grain, const F& f) {
    if (begin >= end) return;
    struct Context {
        const F* f;
        InterruptScope* scope;
        std::atomic<bool> failed{false};
        std::mutex mutex;
        std::exception_ptr error;
    } context{&f, InterruptScope::current()};
    const HostBody body = [](void* p, int64_t b0, int64_t b1) {
        auto& c = *static_cast<Context*>(p);
        if (c.failed.load(std::memory_order_relaxed) || (c.scope != nullptr && c.scope->stopped())) return;
        try {
            const HostFpuScope fpu;
            (*c.f)(b0, b1);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(c.mutex);
            if (!c.error) c.error = std::current_exception();
            c.failed.store(true, std::memory_order_relaxed);
        }
        if (c.scope != nullptr) c.scope->poll();
    };
    if (context.scope != nullptr) context.scope->raise_if_stopped();
    tnx_host::run_loop(begin, end, grain, std::max(1, at::get_num_threads()), body, &context);
    if (context.error) std::rethrow_exception(context.error);
    if (context.scope != nullptr) context.scope->raise_if_stopped();
}

// The host memory available now to the host parts of a call (the CPU path, and the host parts of the CUDA path), by the
// rule of tenex._memory_plan.host_room: MemAvailable of /proc/meminfo, or the room that a cgroup memory limit of the
// process leaves when that is smaller (Linux); ullAvailPhys of GlobalMemoryStatusEx (Windows); SIZE_MAX (no limit)
// where it is unknown. At most the hook multivariate_host_bytes when that is set (tests emulate a small host with it),
// and unknown when the hook multivariate_host_query is "unknown" (tests emulate a host whose memory cannot be
// queried). It reads the files in native code, so a call that releases the GIL measures it without the GIL.
inline size_t host_room() {
    size_t room = SIZE_MAX;
    const char* query = tenex_hooks::get("multivariate_host_query");
    if (query == nullptr || std::strcmp(query, "unknown") != 0) {
#if defined(_WIN32)
        MEMORYSTATUSEX status;
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status)) room = size_t(status.ullAvailPhys);
#else
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, f)) {
                unsigned long long kib = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
                    room = size_t(kib) * 1024;
                    break;
                }
            }
            std::fclose(f);
        }
        const int64_t cgroup = tnx_traj::host_memory::detail::cgroup_room();
        if (cgroup >= 0 && size_t(cgroup) < room) room = size_t(cgroup);
#endif
    }
    if (const char* emulated = tenex_hooks::get("multivariate_host_bytes"); emulated != nullptr && emulated[0] != '\0')
        room = std::min<size_t>(room, size_t(std::strtoull(emulated, nullptr, 10)));
    return room;
}

}  // namespace histogram_te
