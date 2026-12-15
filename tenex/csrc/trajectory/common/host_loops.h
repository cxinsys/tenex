// The parallel loops of the host code of the trajectory modules, and the stop of a host call between them.
//
// In a process that did not fork the loops run on a team of OpenMP. In a child of fork() (forked_child) they run on the
// host pool of the package (tnx_host, host_pool.h): one pool of worker threads for the process, keyed by the process,
// so that a child makes its own, because the OpenMP threads of the thread that forked do not exist in the child, and a
// parallel region there waits for them forever. Both give the same bits.
//
// run_units(units, threads, unit) calls unit(u) for every u in [0, units), at most `threads` units at once, each unit
// on one thread. Every unit runs in the arithmetic state of the calling thread (the SSE control and status register
// and the x87 control word, CallerArithmetic), so an item gets the same arithmetic on every thread, and the results
// do not depend on the number of threads when a unit does not depend on the others. A unit may throw (for example
// std::bad_alloc): the other units still run, and the exception of the lowest unit that threw is thrown on the
// calling thread after every unit ended. A loop inside a unit runs on the thread of that unit (tnx_host).
//
// The thread count of the loops of a host call is that of the documented setting of the package,
// torch.get_num_threads(), read when the entry starts (HostThreads), because a host call then runs the operators of
// ATen on its calling thread only (one ATen thread, trajectory_bridge.h HostLoops).
//
// A host call that opens a StopScope on its thread (an entry of the extension, with the check of the signals of the
// interpreter) polls it from its loops on that thread, at most every 50 ms: once a signal is pending (Ctrl-C), the
// units that have not started are skipped and the loop throws Stopped on the calling thread, outside every loop. The
// entry then raises the pending error of the interpreter (KeyboardInterrupt) instead of its results.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "../../host_pool.h"
#include "../../thread_group.h"

#if defined(_OPENMP)
#include <omp.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#endif

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define TNX_TRAJ_LOOPS_MXCSR 1
#endif
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define TNX_TRAJ_LOOPS_X87 1
#endif

namespace tnx_traj {

// The arithmetic state of the calling thread of a loop, set on the thread of each unit while it runs (On).
class CallerArithmetic {
public:
    CallerArithmetic() {
#if defined(TNX_TRAJ_LOOPS_MXCSR)
        mxcsr_ = _mm_getcsr();
#endif
#if defined(TNX_TRAJ_LOOPS_X87)
        __asm__ __volatile__("fnstcw %0" : "=m"(x87_));
#endif
    }
    class On {
    public:
        explicit On(const CallerArithmetic& caller) {
#if defined(TNX_TRAJ_LOOPS_MXCSR)
            saved_mxcsr_ = _mm_getcsr();
            if (saved_mxcsr_ != caller.mxcsr_) _mm_setcsr(caller.mxcsr_);
#endif
#if defined(TNX_TRAJ_LOOPS_X87)
            __asm__ __volatile__("fnstcw %0" : "=m"(saved_x87_));
            if (saved_x87_ != caller.x87_) __asm__ __volatile__("fldcw %0" : : "m"(caller.x87_));
#endif
        }
        ~On() {
#if defined(TNX_TRAJ_LOOPS_X87)
            unsigned short now = 0;
            __asm__ __volatile__("fnstcw %0" : "=m"(now));
            if (now != saved_x87_) __asm__ __volatile__("fldcw %0" : : "m"(saved_x87_));
#endif
#if defined(TNX_TRAJ_LOOPS_MXCSR)
            if (_mm_getcsr() != saved_mxcsr_) _mm_setcsr(saved_mxcsr_);
#endif
        }
        On(const On&) = delete;
        On& operator=(const On&) = delete;

    private:
#if defined(TNX_TRAJ_LOOPS_MXCSR)
        unsigned int saved_mxcsr_ = 0;
#endif
#if defined(TNX_TRAJ_LOOPS_X87)
        unsigned short saved_x87_ = 0;
#endif
    };

private:
#if defined(TNX_TRAJ_LOOPS_MXCSR)
    unsigned int mxcsr_ = 0;
#endif
#if defined(TNX_TRAJ_LOOPS_X87)
    unsigned short x87_ = 0;
#endif
};

// Thrown by a loop on the calling thread of a host call that was stopped (StopScope).
struct Stopped : std::exception {
    const char* what() const noexcept override { return "the host call was interrupted"; }
};

// The stop of a host call: `pending` (the check of the signals of the interpreter) is asked on the calling thread, at
// most every 50 ms, from the loops of the call; once it returns true the call is stopped. A thread that works for the
// call (Follow) skips the units of its loops once the call is stopped.
class StopScope {
public:
    explicit StopScope(bool (*pending)())
        : pending_(pending), caller_(std::this_thread::get_id()), previous_(slot()) {
        slot() = this;
    }
    ~StopScope() { slot() = previous_; }
    StopScope(const StopScope&) = delete;
    StopScope& operator=(const StopScope&) = delete;

    static StopScope* current() { return slot(); }
    bool stopped() const { return stop_.load(std::memory_order_relaxed); }
    bool on_caller() const { return std::this_thread::get_id() == caller_; }
    // (on the calling thread, at most every 50 ms)
    void poll() {
        if (stopped() || pending_ == nullptr || std::this_thread::get_id() != caller_) return;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_ < std::chrono::milliseconds(50)) return;
        last_ = now;
        if (pending_()) stop_.store(true, std::memory_order_relaxed);
    }

    // The stop of the call of another thread on this one, while it works for that call.
    class Follow {
    public:
        explicit Follow(StopScope* scope) : previous_(slot()) { slot() = scope; }
        ~Follow() { slot() = previous_; }
        Follow(const Follow&) = delete;
        Follow& operator=(const Follow&) = delete;

    private:
        StopScope* previous_;
    };

private:
    static StopScope*& slot() {
        thread_local StopScope* scope = nullptr;
        return scope;
    }
    bool (*pending_)();
    std::thread::id caller_;
    StopScope* previous_;
    std::atomic<bool> stop_{false};
    std::chrono::steady_clock::time_point last_{};
};

// Whether the host call that this thread runs or works for is stopped (a loop that takes its work from a queue, inside
// one unit, leaves the work that is left).
inline bool call_stopped() {
    const StopScope* scope = StopScope::current();
    return scope != nullptr && scope->stopped();
}

// Inside a unit of a loop: the poll of the stop of the call on its calling thread (at most every 50 ms) and whether the
// call is stopped, so that a long unit can leave the work that is left (the results of a stopped call are not used).
inline bool stop_point() {
    StopScope* scope = StopScope::current();
    if (scope == nullptr) return false;
    scope->poll();
    return scope->stopped();
}

// Outside every loop, on the calling thread of a call: the poll of its stop, and Stopped when it is stopped. (A thread
// that works for the call only skips the units of its loops: its task does not throw.)
inline void throw_if_stopped() {
    StopScope* scope = StopScope::current();
    if (scope == nullptr || tnx_host::host_loop_depth() > 0 || !scope->on_caller()) return;
    scope->poll();
    if (scope->stopped()) throw Stopped();
}

// The thread count of the loops of the host call of this thread: in a child of fork() the count that its entry read
// when it started (HostThreads), else the OpenMP thread count of the calling thread now (the setting of ATen, which an
// entry lowers to one for a small call), as the OpenMP regions of these loops had it.
inline int64_t& host_call_threads_slot() {
    thread_local int64_t threads = 0;
    return threads;
}
inline int64_t host_call_threads() {
    if (host_call_threads_slot() > 0) return host_call_threads_slot();
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}
// Sets the thread count of the loops of a host call for its lifetime.
class HostThreads {
public:
    explicit HostThreads(int64_t threads) : previous_(host_call_threads_slot()) {
        host_call_threads_slot() = threads < 1 ? 1 : threads;
    }
    ~HostThreads() { host_call_threads_slot() = previous_; }
    HostThreads(const HostThreads&) = delete;
    HostThreads& operator=(const HostThreads&) = delete;

private:
    int64_t previous_;
};

// The hooks of the host pool of this module (host_pool.h ModuleHooks): a worker starts through tenex_threads::start
// outside any stage (OutsideStage: it serves every caller), which counts the start and applies the test-only switch of
// the thread starts, and the pool joins it through tenex_threads::join, which counts the join; and the stage of a
// calling thread is that of the stage hooks of this module (thread_group.h, read when a loop starts), which a worker
// enters around its part of each job. Installed once, before the first loop of the module.
inline void install_host_pool_hooks() {
    static const bool installed = [] {
        tnx_host::ModuleHooks& hooks = tnx_host::module_hooks();
        hooks.start_worker = [](void (*serve)(void*), void* pool) {
            std::vector<std::thread> started;
            tenex_threads::start(started, tenex_threads::OutsideStage{}, serve, pool);
            return std::move(started.back());
        };
        hooks.join_worker = [](std::thread& worker) {
            if (worker.joinable()) tenex_threads::join(worker);
            else tenex_threads::joined_thread_counter().fetch_add(1);   // (a worker of the parent, in a child)
        };
        hooks.stage_of_thread = [](unsigned* groups) noexcept {
            const tenex_threads::StageHooks stage = tenex_threads::stage_hooks();
            return stage.stage_of_thread != nullptr && stage.enter != nullptr && stage.leave != nullptr &&
                   stage.stage_of_thread(groups);
        };
        hooks.enter_stage = [](unsigned groups) noexcept { tenex_threads::stage_hooks().enter(groups); };
        hooks.leave_stage = []() noexcept { tenex_threads::stage_hooks().leave(); };
        return true;
    }();
    (void)installed;
}

// Whether this process is a child of fork() of a process that ran this module or imported tenex: its loops then run on
// the host pool, which a child makes anew, because the OpenMP threads of the parent do not exist in the child and an
// OpenMP region there waits for them forever. A process that did not fork runs its loops on OpenMP, whose team costs
// less for the many short loops of an eigensolver. Both give the same bits (a unit does not depend on the others).
// The flag is set by a fork handler of the module (installed when the module loads) and by tenex.__init__
// (os.register_at_fork, through the binding mark_forked_child of a module loaded in the child).
inline std::atomic<bool>& forked_child_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool forked_child() { return forked_child_flag().load(std::memory_order_relaxed); }
inline void mark_forked_child() { forked_child_flag().store(true, std::memory_order_relaxed); }
#if !defined(_WIN32)
inline const bool fork_handler_installed = [] {
    (void)pthread_atfork(nullptr, nullptr, [] { mark_forked_child(); });
    return true;
}();
#endif

template <class Unit>
void run_units(int64_t units, int64_t threads, const Unit& unit) {
    if (units <= 0) return;
    if (units == 1 || threads <= 1) {
        for (int64_t u = 0; u < units; ++u) unit(u);
        throw_if_stopped();
        return;
    }
    struct Context {
        const Unit* unit;
        CallerArithmetic arithmetic;
        StopScope* scope;
        // (the exception of the lowest unit that threw; no allocation while no unit throws)
        std::mutex mutex;
        int64_t failed_unit;
        std::exception_ptr failure;
    } context{&unit, CallerArithmetic(), StopScope::current(), {}, units, {}};
    const tnx_host::HostBody body = [](void* pointer, int64_t u0, int64_t u1) {
        Context& c = *static_cast<Context*>(pointer);
        const CallerArithmetic::On arithmetic(c.arithmetic);
        const StopScope::Follow follow(c.scope);
        for (int64_t u = u0; u < u1; ++u) {
            if (c.scope != nullptr) {
                c.scope->poll();
                if (c.scope->stopped()) return;
            }
            try {
                (*c.unit)(u);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(c.mutex);
                if (u < c.failed_unit) {
                    c.failed_unit = u;
                    c.failure = std::current_exception();
                }
            }
        }
    };
    const int team = static_cast<int>(std::min<int64_t>(threads, units));
#if defined(_OPENMP)
    if (!forked_child() && !omp_in_parallel()) {
        // (a process that did not fork: a team of OpenMP, each thread a contiguous range of the units, as the
        // static schedule; the host loop depth of each thread makes a loop inside a unit run on that thread)
#pragma omp parallel num_threads(team)
        {
            const int64_t count = omp_get_num_threads(), id = omp_get_thread_num();
            ++tnx_host::host_loop_depth();
            body(&context, units * id / count, units * (id + 1) / count);
            --tnx_host::host_loop_depth();
        }
    } else
#endif
    {
        install_host_pool_hooks();
        tnx_host::run_loop(0, units, 1, team, body, &context);
    }
    if (context.failure) std::rethrow_exception(context.failure);
    throw_if_stopped();
}

}  // namespace tnx_traj
