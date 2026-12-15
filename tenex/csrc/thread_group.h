#pragma once

// The threads of a pool, joined on every way out of the scope that starts them. A thread that cannot start
// (std::system_error from the constructor of std::thread) or an exception of the starting thread (its own share of the
// work) would otherwise destroy threads that are still joinable, and std::terminate ends the process. JoinOnExit first
// releases the workers that wait for the others (`stop`, such as the failure of their barrier), then joins every
// started thread, and the exception goes on to the caller (a RuntimeError in Python).
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace tenex_threads {

// The threads that the pools of this shared object started and joined (hidden: each shared object counts its own). A
// call that returns, or raises, has joined every thread that it started, so the tests read thread_join_counts before
// and after a call and expect the same number of new starts and new joins: a pool that let a thread go unjoined (a
// detach, a missed join on a way out) shows there even when the thread has already ended.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::atomic<int64_t>& started_thread_counter() {
    static std::atomic<int64_t> started{0};
    return started;
}

#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::atomic<int64_t>& joined_thread_counter() {
    static std::atomic<int64_t> joined{0};
    return joined;
}

// (started, joined) for the tests.
inline std::pair<int64_t, int64_t> thread_join_counts() {
    return {started_thread_counter().load(), joined_thread_counter().load()};
}

// Joins a started thread of a pool, and counts the join.
inline void join(std::thread& thread) {
    thread.join();
    joined_thread_counter().fetch_add(1);
}

// Joins every thread of a pool that is still joinable (the way out of a scope that started them).
inline void join_all(std::vector<std::thread>& threads) {
    for (std::thread& thread : threads) {
        if (thread.joinable()) join(thread);
    }
}

class JoinOnExit {
public:
    explicit JoinOnExit(std::vector<std::thread>& threads, std::function<void()> stop = {})
        : threads_(threads), stop_(std::move(stop)) {}
    JoinOnExit(const JoinOnExit&) = delete;
    JoinOnExit& operator=(const JoinOnExit&) = delete;
    ~JoinOnExit() {
        bool joinable = false;
        for (const std::thread& thread : threads_) joinable = joinable || thread.joinable();
        if (!joinable) return;                  // (the scope joined them)
        if (stop_) stop_();
        join_all(threads_);
    }

private:
    std::vector<std::thread>& threads_;
    std::function<void()> stop_;
};

// The thread starts of the pools of this shared object (hidden: each shared object counts its own), and the one that the
// test-only switch makes fail: fail_thread_start_at(n) (exported by TENEX_EXPORT_HOOKS, test_hooks.h) makes the start
// of that number (counted from 1, thread_start_count) throw std::system_error, as std::thread does when the system
// cannot start one; 0, the initial value, makes none fail.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::atomic<int64_t>& thread_start_counter() {
    static std::atomic<int64_t> starts{0};
    return starts;
}

#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::atomic<int64_t>& failing_thread_start() {
    static std::atomic<int64_t> failing{0};
    return failing;
}

inline int64_t thread_start_count() { return thread_start_counter().load(); }
inline void fail_thread_start_at(int64_t index) { failing_thread_start().store(index); }

// The stage of the launch reserve of the thread that starts a worker (kernel_stack_stage.h): an extension that defines
// the stage state installs these functions when it loads (TENEX_KERNEL_STACK_STAGE_DEFINE), and a worker that a thread
// inside a stage starts runs in a stage of the same groups for as long as it runs, so that its plans count those groups
// and its device counts them for the stages of the other threads. An extension without stage state (te_cpu, which
// launches no kernel) leaves them empty and starts its workers as they are. Hidden: each shared object has its own.
struct StageHooks {
    bool (*stage_of_thread)(unsigned* groups) = nullptr;     // whether the calling thread is inside a stage
    void (*enter)(unsigned groups) = nullptr;
    void (*leave)() = nullptr;
};
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline StageHooks& stage_hooks() {
    static StageHooks hooks;
    return hooks;
}

// The count of a thread start and the test-only switch that makes it fail.
inline void count_start() {
    const int64_t index = ++thread_start_counter();
    const int64_t failing = failing_thread_start().load();
    if (failing > 0 && index == failing) {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again),
                                "thread start " + std::to_string(index) + " failed (fail_thread_start_at)");
    }
}

// The start of a thread that serves the work of every caller of the process for as long as it runs, not the work of
// the thread that starts it: a worker of the host pool (host_pool.h). It starts outside any stage (no StageHooks), so
// that it keeps no stage of a call open after that call ended.
struct OutsideStage {};
template <class... Args>
void start(std::vector<std::thread>& threads, OutsideStage, Args&&... args) {
    count_start();
    threads.emplace_back(std::forward<Args>(args)...);
    started_thread_counter().fetch_add(1);
}

// Keep the destructor outside the generic lambda so Apple Clang emits a
// definition even when a worker captures a translation-unit-local type.
struct LeaveStage {
    void (*leave)();
    ~LeaveStage() { leave(); }
};

// Starts a thread of a pool: threads.emplace_back(args...), after the count of the test-only switch, in the stage of
// the calling thread when it is inside one (StageHooks).
template <class... Args>
void start(std::vector<std::thread>& threads, Args&&... args) {
    count_start();
    const StageHooks hooks = stage_hooks();
    unsigned groups = 0;
    if (hooks.stage_of_thread != nullptr && hooks.stage_of_thread(&groups)) {
        threads.emplace_back(
            [hooks, groups](auto&& function, auto&&... arguments) {
                hooks.enter(groups);
                const LeaveStage leave{hooks.leave};
                std::invoke(std::forward<decltype(function)>(function),
                            std::forward<decltype(arguments)>(arguments)...);
            },
            std::forward<Args>(args)...);
    } else {
        threads.emplace_back(std::forward<Args>(args)...);
    }
    started_thread_counter().fetch_add(1);
}

}  // namespace tenex_threads
