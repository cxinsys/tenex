// The host thread pool of the package: one pool of worker threads for the process, keyed by the process (a child of
// fork() makes its own), on which the parallel loops of the native code run as jobs of chunks. It depends on the C++
// standard library and POSIX threads only, so that every module of the package can use it (see HostPool).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

namespace tnx_host {

// The host threads of the parallel loops of the package: one pool for the process. A loop is a job of chunks (about 64
// for each thread it may use, at least `grain` units each) that its calling thread and the idle workers claim one at a
// time, at most as many threads at once as the count its caller passes (the thread count of the calling thread,
// at::get_num_threads() in the package); jobs of several calling threads run side by side, each within its own count.
// The pool starts workers when the jobs that run want more (at most the CPUs that the process may use, less one: its
// CPU affinity, bounded by the CPU quota of its cgroup where one is set), and a worker that found no work for 10 s
// ends, so the pool keeps the threads that the loops of the last seconds used. A worker that cannot start (any
// exception of the start: EAGAIN for a limit on threads or processes or the memory of a stack, std::bad_alloc) leaves
// the pool with the workers that did start, and no new start is tried for 10 s; a loop then runs on fewer threads, down
// to its calling thread alone. A child of fork() has none of the threads of its parent: the pool is keyed by the
// process, and a child makes its own at its first loop. A loop inside a loop runs on the thread that reached it. The
// loops do not use the OpenMP threads of ATen, which a child of fork() cannot use after its parent ran a parallel
// region. The units of a loop are independent, so its division changes no value. Another module of the package runs its
// loops on the pool of the module that owns it (HostPoolApi, whose address the caller passes to its entries:
// use_shared_host_pool), so a process keeps one pool.
//
// The workers are joinable threads that the pool keeps (one slot each): a worker that ends at idle marks its slot, and
// the pool joins the ended workers at its next start of workers and when it is drained (drain_host_pool, for the
// tests), so that every worker that a module counts as started is also counted as joined. The hooks of a module
// (ModuleHooks: each shared object has its own, set before its first loop) start a worker and count its join (the
// counts of the thread starts of the package), and give the stage of the launch reserve of a calling thread, so that a
// worker runs each job in the stage of its caller (JobStage) and outside any stage between jobs. Without hooks a worker
// is a plain std::thread, and the jobs run without a stage. The test-only switch HostPool::fail_start_at(n) makes the
// n-th start of a worker of a pool without hooks fail (as EAGAIN), and with hooks the start hook applies the switch of
// the module (fail_thread_start_at, thread_group.h).
//
// The rules for a body, body(ctx, b0, b1):
//   - it must not throw (the loop of the caller catches for it: an exception that leaves a body on a worker ends the
//     process);
//   - it sets the floating-point state that it needs: the workers keep the state of the thread that started them (the
//     caller whose loop made the pool grow), not that of the caller of the loop;
//   - a body of a module that runs on another module's pool (use_shared_host_pool) reads the loop depth through
//     host_pool_api().depth(), not host_loop_depth(), which is a counter of each shared object.
using HostBody = void (*)(void* ctx, int64_t b0, int64_t b1);

// The stage of the caller of a job (the functions of the module of the caller, both or neither, and its groups), which
// a worker enters around its part of the job; none when enter is null. Both must not throw.
struct JobStage {
    void (*enter)(unsigned groups) noexcept = nullptr;
    void (*leave)() noexcept = nullptr;
    unsigned groups = 0;
};

struct HostPoolApi {
    int version;
    // a loop outside any stage on the workers
    void (*run)(int64_t begin, int64_t end, int64_t grain, int threads, HostBody body, void* ctx);
    int (*threads)();                      // the workers of the pool of this process and the calling thread
    int (*depth)();                        // the loops that run on the calling thread now (0 outside any)
    // (version 2) a loop whose part on each worker runs in `stage` (nullptr: none; run_loop)
    void (*run_in_stage)(int64_t begin, int64_t end, int64_t grain, int threads, HostBody body, void* ctx,
                         const JobStage* stage);
};
constexpr int kHostPoolApiVersion = 2;

// The hooks of the module that includes this header (hidden: each shared object has its own; see HostPool). They are
// set before the first loop of the module, and a worker started without them is never counted.
struct ModuleHooks {
    // starts a thread that runs serve(pool) and counts the start; throws when it cannot (std::system_error, ...). It
    // returns the thread that it started or throws without having started one: once its thread runs it must not throw
    // (the pool deletes the start record of a failed start, which a running thread would still read).
    std::thread (*start_worker)(void (*serve)(void*), void* pool) = nullptr;
    // joins a worker that start_worker started, and counts the join; an empty thread is a worker that does not exist
    // (that of the parent, in a child of fork()): its join is counted only
    void (*join_worker)(std::thread& worker) = nullptr;
    // the stage of the calling thread in this module: whether it is inside one, and its groups; enter and leave
    bool (*stage_of_thread)(unsigned* groups) noexcept = nullptr;
    void (*enter_stage)(unsigned groups) noexcept = nullptr;
    void (*leave_stage)() noexcept = nullptr;
};
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline ModuleHooks& module_hooks() {
    static ModuleHooks hooks;
    return hooks;
}

inline int& host_loop_depth() {
    thread_local int depth = 0;
    return depth;
}

// The CPU quota of the cgroup of this process: the fewest CPUs that the quota / period of its cgroup or of an ancestor
// allows (a slice can hold the limit of its scopes), or -1 without a quota. `self` is /proc/self/cgroup and `mount`
// the mount of the hierarchy (/sys/fs/cgroup): cgroup v2 when `mount` holds cgroup.controllers (the line "0::<path>",
// the files cpu.max "<quota|max> <period>"), else v1 (the line whose controllers name cpu, the files
// cpu.cfs_quota_us and cpu.cfs_period_us under <mount>/cpu or <mount>/cpu,cpuacct). The path in `self` is relative to
// the root of the cgroup namespace of the process, which is also the root of its mount.
// Keep parsing independent of the host OS. Only usable_cpus() on Linux probes the real mount.
inline int cgroup_cpu_limit(const char* self, const char* mount) {
    const auto read_text = [](const std::string& path, std::string* text) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (f == nullptr) return false;
        char buffer[512];
        text->clear();
        size_t got;
        while ((got = std::fread(buffer, 1, sizeof(buffer), f)) > 0) text->append(buffer, got);
        std::fclose(f);
        return true;
    };
    std::string lines;
    if (!read_text(self, &lines)) return -1;
    const std::string root(mount);
    std::string probe;
    const bool unified = read_text(root + "/cgroup.controllers", &probe);
    std::string path, base;
    bool found = false;
    size_t start = 0;
    while (start < lines.size() && !found) {
        size_t end = lines.find('\n', start);
        if (end == std::string::npos) end = lines.size();
        const std::string line = lines.substr(start, end - start);
        start = end + 1;
        const size_t first = line.find(':'), second = first == std::string::npos ? first : line.find(':', first + 1);
        if (second == std::string::npos) continue;
        const std::string id = line.substr(0, first), controllers = line.substr(first + 1, second - first - 1);
        if (unified) {
            if (id == "0" && controllers.empty()) {
                path = line.substr(second + 1);
                base = root;
                found = true;
            }
            continue;
        }
        // (v1: the hierarchy whose comma list of controllers names cpu)
        size_t at = 0;
        while (at <= controllers.size() && !found) {
            size_t comma = controllers.find(',', at);
            if (comma == std::string::npos) comma = controllers.size();
            if (controllers.compare(at, comma - at, "cpu") == 0) {
                path = line.substr(second + 1);
                std::string probe_dir;
                base = read_text(root + "/cpu/cpu.cfs_period_us", &probe_dir) ? root + "/cpu" : root + "/cpu,cpuacct";
                found = true;
            }
            at = comma + 1;
        }
    }
    if (!found) return -1;
    int fewest = -1;
    for (;;) {
        const std::string dir = base + (path == "/" ? std::string() : path);
        long long quota = -1, period = -1;
        std::string text;
        if (unified) {
            if (read_text(dir + "/cpu.max", &text)) {
                char first[32] = {0};
                if (std::sscanf(text.c_str(), "%31s %lld", first, &period) == 2 && first[0] != 'm')
                    quota = std::atoll(first);
            }
        } else {
            if (read_text(dir + "/cpu.cfs_quota_us", &text) && std::sscanf(text.c_str(), "%lld", &quota) != 1)
                quota = -1;
            if (read_text(dir + "/cpu.cfs_period_us", &text) && std::sscanf(text.c_str(), "%lld", &period) != 1)
                period = -1;
        }
        if (quota > 0 && period > 0) {
            const int cpus = static_cast<int>(std::max<long long>(1, (quota + period - 1) / period));
            fewest = fewest < 0 ? cpus : std::min(fewest, cpus);
        }
        if (path.empty() || path == "/") break;
        const size_t slash = path.find_last_of('/');
        path = slash == 0 || slash == std::string::npos ? std::string("/") : path.substr(0, slash);
    }
    return fewest;
}

// The CPUs that this process may use: its CPU affinity (Linux), bounded by the CPU quota of its cgroup or of an
// ancestor of it where one is set (cgroup_cpu_limit), else std::thread::hardware_concurrency().
inline int usable_cpus() {
    int cpus = static_cast<int>(std::thread::hardware_concurrency());
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0) cpus = CPU_COUNT(&set);
    const int limit = cgroup_cpu_limit("/proc/self/cgroup", "/sys/fs/cgroup");
    if (limit > 0) cpus = std::min(cpus, limit);
#endif
    return std::max(cpus, 1);
}

class HostPool {
  public:
    static HostPool& instance() {
        std::atomic<HostPool*>& current = slot();
        const long pid = process_id();
        for (;;) {
            HostPool* pool = current.load(std::memory_order_acquire);
            if (pool != nullptr && pool->pid_ == pid) return *pool;
            // a pool for this process (that of a parent stays, untouched, in the memory of the child; its counted
            // workers, which do not exist here, were counted as joined at the fork: forked_child)
            auto* made = new HostPool();
            if (current.compare_exchange_strong(pool, made, std::memory_order_acq_rel)) return *made;
            delete made;                       // another thread made one first (it has no workers yet)
        }
    }
    // the workers of the pool of this process and the calling thread (1 before its first parallel loop)
    static int threads_of_process() {
        HostPool* pool = slot().load(std::memory_order_acquire);
        if (pool == nullptr || pool->pid_ != process_id()) return 1;
        const std::lock_guard<std::mutex> lock(pool->mutex_);
        return 1 + pool->workers_;
    }
    // test hooks: the most loops that ran at once since the last reset, and the reset
    static int peak_jobs(bool reset) {
        HostPool& pool = instance();
        const std::lock_guard<std::mutex> lock(pool.mutex_);
        const int peak = pool.peak_jobs_;
        if (reset) pool.peak_jobs_ = int(pool.jobs_.size());
        return peak;
    }
    // (tests) the start of a worker of this number (counted from 1 over the life of the pool, start_count) fails as
    // EAGAIN, as when the system cannot start a thread; 0 makes none fail. It applies to a pool without module hooks:
    // with hooks, the start hook applies the switch of the module (fail_thread_start_at, thread_group.h).
    void fail_start_at(long long index) {
        const std::lock_guard<std::mutex> lock(mutex_);
        failing_start_ = index;
    }
    // (tests) the starts of workers of a pool without module hooks so far, failed ones included
    long long start_count() {
        const std::lock_guard<std::mutex> lock(mutex_);
        return starts_;
    }
    // (tests) ends the idle workers of the pool of this process and joins every ended one, so that the starts and the
    // joins of the module that counts them meet; a worker that runs a job ends after it. Returns the workers joined,
    // or -1 on a worker of the pool (a body of a job), which would wait for itself: nothing is drained there.
    static int drain() {
        if (on_pool_worker()) return -1;
        HostPool* pool = slot().load(std::memory_order_acquire);
        if (pool == nullptr || pool->pid_ != process_id()) return 0;
        std::vector<Slot> ended;
        {
            std::unique_lock<std::mutex> lock(pool->mutex_);
            pool->draining_ = true;
            pool->wake_.notify_all();
            pool->drained_.wait(lock, [&] { return pool->workers_ == 0; });
            pool->draining_ = false;
            pool->take_ended(&ended);
        }
        return pool->join_slots(ended);
    }
    void run(int64_t begin, int64_t end, int64_t grain, int threads, HostBody body, void* ctx,
             const JobStage* stage = nullptr) {
        const int64_t n = end - begin;
        if (n <= 0) return;
        threads = std::max(threads, 1);
        const int64_t chunk = std::max<int64_t>({grain, int64_t(1), (n + 64 * int64_t(threads) - 1) / (64 * int64_t(threads))});
        const int64_t chunks = (n + chunk - 1) / chunk;
        if (chunks <= 1 || threads <= 1 || host_loop_depth() > 0) {
            ++host_loop_depth();
            for (int64_t b0 = begin; b0 < end; b0 += chunk) body(ctx, b0, std::min(end, b0 + chunk));
            --host_loop_depth();
            return;
        }
        Job job;
        job.begin = begin;
        job.end = end;
        job.chunk = chunk;
        job.chunks = chunks;
        job.helpers = int(std::min<int64_t>(threads - 1, chunks - 1));
        job.body = body;
        job.ctx = ctx;
        if (stage != nullptr && stage->enter != nullptr && stage->leave != nullptr) job.stage = *stage;
        std::vector<Slot> ended;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            // (the room of the job in the list before any ended slot is taken out: a std::bad_alloc after that would
            // leave joinable threads in `ended`, whose destruction ends the process)
            jobs_.reserve(jobs_.size() + 1);
            take_ended(&ended);
            // (the starts first: start_workers does not throw, and the job is listed only once they are done, so that
            // no way out of run() leaves it in the list)
            start_workers(job.helpers);
            jobs_.push_back(&job);
            peak_jobs_ = std::max(peak_jobs_, int(jobs_.size()));
        }
        wake_.notify_all();
        join_slots(ended);
        ++host_loop_depth();
        work(job);
        --host_loop_depth();
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return job.finished == job.chunks && job.active == 0; });
        jobs_.erase(std::find(jobs_.begin(), jobs_.end(), &job));
    }

  private:
    static bool& on_pool_worker() {
        thread_local bool on = false;
        return on;
    }
    struct Job {
        int64_t begin = 0, end = 0, chunk = 1, chunks = 0;
        std::atomic<int64_t> next{0};
        int64_t finished = 0;                  // chunks done (under mutex_)
        int helpers = 0;                       // the workers the job may use at once
        int active = 0;                        // the workers on the job now (under mutex_)
        HostBody body = nullptr;
        void* ctx = nullptr;
        JobStage stage;                        // (the stage of the caller, which a worker enters around its part)
    };
    // a worker: its thread, whether a hook started it (then a hook joins it), and whether it ended
    struct Slot {
        std::thread thread;
        bool counted = false;
        bool ended = false;
    };
    struct WorkerStart {
        HostPool* pool;
        Slot* slot;
    };
    static std::atomic<HostPool*>& slot() {
        static std::atomic<HostPool*> current{nullptr};
        return current;
    }
    HostPool() : pid_(process_id()) {
        const int cpus = usable_cpus();
        most_workers_ = cpus > 1 ? cpus - 1 : 1;
#if !defined(_WIN32)
        // (a child of fork(): the counted workers of this pool do not exist there, so they count as joined; the fork
        // waits until no counted start or join is half done: forking_parent)
        static const bool handler = [] {
            (void)pthread_atfork(&HostPool::forking_parent, &HostPool::forked_parent, &HostPool::forked_child);
            return true;
        }();
        (void)handler;
#endif
    }
    static long process_id() {
#if defined(_WIN32)
        return 0;                              // no fork()
#else
        return long(getpid());
#endif
    }
    // The counted workers that a hook started and no hook joined yet (counted_), kept apart from the list of slots: a
    // start or a join and its count are one step under count_mutex_, which the fork takes (forking_parent), so a child
    // counts exactly the workers that its module counts as started and not joined, also those of a join that another
    // thread of the parent had taken out of the list. The child reads no list: the pool of the parent stays untouched
    // in its memory (its threads do not exist there and it is never destroyed), and the child makes its own.
    // (the pool whose count_mutex_ the fork of this thread holds: thread-local, so that two threads that fork at once
    // each give back the lock that their own prepare took; a shared pointer, cleared by the parent handler of one
    // fork after it unlocked, erased the pool of the other fork and left its lock held for good)
    static HostPool*& forking_pool() {
        thread_local HostPool* pool = nullptr;
        return pool;
    }
    static void forking_parent() {
        HostPool* pool = slot().load(std::memory_order_acquire);
        if (pool == nullptr || pool->pid_ != process_id()) pool = nullptr;
        if (pool != nullptr) pool->count_mutex_.lock();
        forking_pool() = pool;
    }
    static void forked_parent() {
        HostPool* pool = forking_pool();
        forking_pool() = nullptr;
        if (pool != nullptr) pool->count_mutex_.unlock();
    }
    static void forked_child() {
        HostPool* pool = forking_pool();
        forking_pool() = nullptr;
        if (pool == nullptr) return;
        const int counted = pool->counted_;
        pool->counted_ = 0;
        pool->count_mutex_.unlock();       // (held by this thread across the fork)
        if (counted > 0 && module_hooks().join_worker != nullptr) {
            std::thread none;
            for (int w = 0; w < counted; ++w) module_hooks().join_worker(none);
        }
    }
    // under mutex_: the slots of the workers that ended, taken out of the list for a join outside the lock (the room
    // for all of them first, so that a std::bad_alloc leaves every slot in the list)
    void take_ended(std::vector<Slot>* ended) {
        size_t count = 0;
        for (const Slot* s : slots_) count += s->ended ? 1 : 0;
        ended->reserve(ended->size() + count);
        for (auto it = slots_.begin(); it != slots_.end();) {
            if ((*it)->ended) {
                ended->push_back(std::move(**it));
                delete *it;
                it = slots_.erase(it);
            } else {
                ++it;
            }
        }
    }
    int join_slots(std::vector<Slot>& ended) {
        for (Slot& s : ended) {
            if (!s.thread.joinable()) continue;
            if (s.counted && module_hooks().join_worker != nullptr) {
                // (the join and its count, one step for a fork: forked_child; the thread has ended)
                const std::lock_guard<std::mutex> count(count_mutex_);
                module_hooks().join_worker(s.thread);
                --counted_;
            } else {
                s.thread.join();
            }
        }
        return static_cast<int>(ended.size());
    }
    // under mutex_: the workers that the jobs now want (with the `extra` of a job about to be listed), as many as can
    // start; a start that fails in any way leaves the workers that did start
    void start_workers(int extra) {
        int wanted = extra;
        for (const Job* j : jobs_) wanted += j->helpers;
        wanted = std::min(wanted, most_workers_);
        const auto now = std::chrono::steady_clock::now();
        while (workers_ < wanted && now >= no_start_before_) {
            Slot* worker = nullptr;
            WorkerStart* start = nullptr;
            try {
                slots_.reserve(slots_.size() + 1);  // (so that the slot of a started worker is listed without a throw)
                worker = new Slot();
                start = new WorkerStart{this, worker};
                const ModuleHooks& hooks = module_hooks();
                if (hooks.start_worker != nullptr && hooks.join_worker != nullptr) {
                    // (the start and its count, one step for a fork: forked_child)
                    const std::lock_guard<std::mutex> count(count_mutex_);
                    worker->counted = true;
                    worker->thread = hooks.start_worker(&HostPool::serve_slot, start);
                    ++counted_;
                } else {
                    if (++starts_ == failing_start_ && failing_start_ > 0)
                        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
                    worker->thread = std::thread([start] { serve_slot(start); });
                }
            } catch (...) {
                delete start;
                delete worker;
                no_start_before_ = now + std::chrono::seconds(10);
                break;
            }
            slots_.push_back(worker);
            ++workers_;
        }
    }
    // under mutex_: a job with chunks to claim and room for one more worker (the one with the fewest workers)
    Job* pick() {
        Job* best = nullptr;
        for (Job* j : jobs_)
            if (j->active < j->helpers && j->next.load(std::memory_order_relaxed) < j->chunks &&
                (best == nullptr || j->active < best->active))
                best = j;
        return best;
    }
    void work(Job& job) {
        int64_t done = 0;
        for (int64_t i; (i = job.next.fetch_add(1, std::memory_order_relaxed)) < job.chunks; ++done) {
            const int64_t b0 = job.begin + i * job.chunk;
            job.body(job.ctx, b0, std::min(job.end, b0 + job.chunk));
        }
        const std::lock_guard<std::mutex> lock(mutex_);
        job.finished += done;
    }
    static void serve_slot(void* start) {
        const WorkerStart begun = *static_cast<WorkerStart*>(start);
        delete static_cast<WorkerStart*>(start);
        begun.pool->serve(begun.slot);
    }
    void serve(Slot* worker) {
        on_pool_worker() = true;
#if defined(__linux__)
        pthread_setname_np(pthread_self(), "tenex-host");   // the workers of the pool, by name in /proc/<pid>/task
#endif
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            Job* job = pick();
            if (job == nullptr) {
                if (draining_ ||
                    (wake_.wait_for(lock, std::chrono::seconds(10)) == std::cv_status::timeout && pick() == nullptr) ||
                    (draining_ && pick() == nullptr)) {
                    --workers_;                // idle for 10 s (or drained): the pool joins the thread later
                    worker->ended = true;
                    if (workers_ == 0) drained_.notify_all();
                    return;
                }
                continue;
            }
            ++job->active;
            lock.unlock();
            {
                // (the part of the job in the stage of its caller, for exactly as long as it runs; enter and leave
                // do not throw)
                const JobStage& stage = job->stage;
                if (stage.enter != nullptr) stage.enter(stage.groups);
                ++host_loop_depth();
                work(*job);
                --host_loop_depth();
                if (stage.enter != nullptr) stage.leave();
            }
            lock.lock();
            --job->active;
            if (job->finished == job->chunks && job->active == 0) done_.notify_all();
        }
    }

    const long pid_;
    std::mutex mutex_;
    std::mutex count_mutex_;                   // (a counted start or join with its count: counted_; after mutex_)
    int counted_ = 0;
    std::condition_variable wake_, done_, drained_;
    std::vector<Job*> jobs_;
    std::vector<Slot*> slots_;                 // the workers (and the ended ones not yet joined)
    int workers_ = 0, most_workers_ = 1, peak_jobs_ = 0;
    bool draining_ = false;
    long long failing_start_ = 0, starts_ = 0;  // (the test-only switch of a pool without hooks: fail_start_at)
    std::chrono::steady_clock::time_point no_start_before_{};
};

// The pool of this module for the other modules of the package (a module runs its loops on it when its caller passes
// this table to an entry; use_shared_host_pool).
inline const HostPoolApi* own_host_pool_api() {
    static const HostPoolApi api{
        kHostPoolApiVersion,
        [](int64_t begin, int64_t end, int64_t grain, int threads, HostBody body, void* ctx) {
            HostPool::instance().run(begin, end, grain, threads, body, ctx);
        },
        [] { return HostPool::threads_of_process(); },
        [] { return host_loop_depth(); },
        [](int64_t begin, int64_t end, int64_t grain, int threads, HostBody body, void* ctx, const JobStage* stage) {
            HostPool::instance().run(begin, end, grain, threads, body, ctx, stage);
        }};
    return &api;
}
inline std::atomic<const HostPoolApi*>& shared_host_pool() {
    static std::atomic<const HostPoolApi*> api{nullptr};
    return api;
}
// an entry of another module: run the loops on the pool whose table is at `address` (0 keeps the module's own). A
// table of version 1 (a module built with the header of 80d8d1b) is taken too, so that the process keeps one pool: its
// loops then run without a stage (it has no run_in_stage).
inline void use_shared_host_pool(int64_t address) {
    const auto* api = reinterpret_cast<const HostPoolApi*>(static_cast<uintptr_t>(address));
    if (api != nullptr && (api->version == 1 || api->version == kHostPoolApiVersion))
        shared_host_pool().store(api, std::memory_order_release);
}
inline const HostPoolApi& host_pool_api() {
    const HostPoolApi* shared = shared_host_pool().load(std::memory_order_acquire);
    return shared != nullptr ? *shared : *own_host_pool_api();
}

// A loop on the pool (host_pool_api) whose part on each worker runs in the stage of the calling thread in the module
// that calls it (its ModuleHooks), as the part on the calling thread does.
inline void run_loop(int64_t begin, int64_t end, int64_t grain, int threads, HostBody body, void* ctx) {
    const ModuleHooks& hooks = module_hooks();
    const HostPoolApi& api = host_pool_api();
    JobStage stage;
    if (hooks.stage_of_thread != nullptr && hooks.enter_stage != nullptr && hooks.leave_stage != nullptr &&
        hooks.stage_of_thread(&stage.groups)) {
        stage.enter = hooks.enter_stage;
        stage.leave = hooks.leave_stage;
    }
    if (api.version >= 2)
        api.run_in_stage(begin, end, grain, threads, body, ctx, stage.enter != nullptr ? &stage : nullptr);
    else
        api.run(begin, end, grain, threads, body, ctx);
}

// (tests) ends the idle workers of the pool of this module and joins them: drain().
inline int drain_host_pool() { return HostPool::drain(); }

}  // namespace tnx_host
