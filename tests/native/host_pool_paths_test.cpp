// The rare paths of the host pool (tenex/csrc/host_pool.h), each in its own process (argv[1] names the case; the
// test tests/test_host_pool_paths.py builds and runs it):
//   cgroup SELF MOUNT     prints cgroup_cpu_limit(SELF, MOUNT) and usable_cpus()
//   bad_alloc             a std::bad_alloc in run() after the pool has ended workers to take out: run() raises it or
//                         runs, and the process does not end (std::terminate of a joinable std::thread)
//   drain                 drain_host_pool() from a body on a worker returns -1 at once (a worker never waits for its own pool)
//   fork                  a fork while another thread is inside a counted start: the child counts as joined exactly
//                         the workers that its hooks counted as started
//   fail_start K          a pool without module hooks: HostPool::fail_start_at(K) makes the K-th start of a worker
//                         fail (as EAGAIN), and no start is tried for 10 s; after that the starts go on
//   forkrace N T          module hooks and two counted workers idle in the pool; T threads fork N times each at once
//                         (the children exit at once), then a drain, all under alarm(60): a fork whose prepare lock
//                         was never given back hangs the later forks or the drain
#include "host_pool.h"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

// (operator new that fails the n-th allocation of the thread that armed it)
static thread_local long fail_at = 0;
static thread_local long allocations = 0;
void* operator new(std::size_t size) {
    if (fail_at > 0 && ++allocations == fail_at) {
        fail_at = 0;
        throw std::bad_alloc();
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

std::atomic<long> sink{0};

void spin_body(void*, int64_t b0, int64_t b1) {
    for (int64_t i = b0; i < b1; ++i) {
        long x = 0;
        for (int k = 0; k < 20000; ++k) x += k ^ i;
        sink += x;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
}

int pool_threads() { return tnx_host::own_host_pool_api()->threads(); }

void run(int threads, tnx_host::HostBody body = spin_body, void* ctx = nullptr) {
    tnx_host::HostPool::instance().run(0, 4096, 1, threads, body, ctx);
}

int case_cgroup(const char* self, const char* mount) {
    std::printf("limit %d usable %d\n", tnx_host::cgroup_cpu_limit(self, mount), tnx_host::usable_cpus());
    return 0;
}

int case_bad_alloc() {
    run(4);                                            // three workers start
    std::this_thread::sleep_for(std::chrono::milliseconds(11000));   // they end at idle: three ended slots
    // the second allocation of run() fails: no ended slot may be lost (the pool still runs and joins every thread)
    allocations = 0;
    fail_at = 2;
    const char* outcome = "ran";
    try {
        run(4);
    } catch (const std::bad_alloc&) {
        outcome = "bad_alloc";
    }
    fail_at = 0;
    run(4);                                            // the pool still runs loops
    const int joined = tnx_host::drain_host_pool();
    std::printf("outcome %s joined %d threads %d\n", outcome, joined, pool_threads());
    return 0;
}

std::atomic<int> drained_on_worker{0}, drain_calls{0};

void drain_body(void*, int64_t b0, int64_t b1) {
    thread_local bool called = false;
    if (!called && tnx_host::host_pool_api().depth() > 0) {
        called = true;
        // (on a worker: the calling thread of the loop has depth too, and drains the others)
        const int got = tnx_host::drain_host_pool();
        drain_calls++;
        if (got == -1) drained_on_worker++;
    }
    spin_body(nullptr, b0, b1);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

int case_drain() {
    alarm(30);                                         // (a drain that waits for itself never returns)
    run(4);
    tnx_host::HostPool::instance().run(0, 64, 1, 4, drain_body, nullptr);
    std::printf("calls %d on_worker %d\n", drain_calls.load(), drained_on_worker.load());
    return 0;
}

std::atomic<int> starts{0}, joins{0};
std::atomic<bool> in_hook{false};

std::thread start_hook(void (*serve)(void*), void* pool) {
    starts++;
    if (starts.load() == 1) {
        in_hook = true;                                // (the fork lands here: the start counted, the slot not listed)
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    return std::thread(serve, pool);
}

void join_hook(std::thread& worker) {
    if (worker.joinable()) worker.join();
    joins++;
}

int case_fork() {
    tnx_host::module_hooks().start_worker = &start_hook;
    tnx_host::module_hooks().join_worker = &join_hook;
    std::thread caller([] { run(3); });
    while (!in_hook.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const pid_t pid = fork();
    if (pid == 0) {
        // (the child: every worker of the parent counts as joined at the fork, none is left)
        std::printf("child starts %d joins %d\n", starts.load(), joins.load());
        std::fflush(stdout);
        _exit(starts.load() == joins.load() ? 0 : 3);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    caller.join();
    const int joined = tnx_host::drain_host_pool();
    std::printf("parent starts %d joins %d drained %d child %d\n", starts.load(), joins.load(), joined,
                WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 && starts.load() == joins.load() ? 0 : 4;
}

std::atomic<int> most_threads{0};

void count_body(void* ctx, int64_t b0, int64_t b1) {
    (void)ctx;
    int now = pool_threads();
    int seen = most_threads.load();
    while (now > seen && !most_threads.compare_exchange_weak(seen, now)) {
    }
    spin_body(nullptr, b0, b1);
}

int case_fail_start(long long k) {
    tnx_host::HostPool::instance().fail_start_at(k);
    tnx_host::HostPool::instance().run(0, 4096, 1, 6, count_body, nullptr);   // starts 1..K-1 succeed, K fails
    const int first = most_threads.exchange(0);
    const long long starts = tnx_host::HostPool::instance().start_count();
    std::this_thread::sleep_for(std::chrono::milliseconds(11000));          // past the 10 s without starts
    tnx_host::HostPool::instance().run(0, 4096, 1, 6, count_body, nullptr);
    const int later = most_threads.load();
    std::printf("first %d later %d usable %d starts %lld\n", first, later, tnx_host::usable_cpus(), starts);
    return 0;
}

int case_forkrace(int forks, int forkers) {
    alarm(60);
    tnx_host::module_hooks().start_worker = [](void (*serve)(void*), void* pool) {
        starts++;
        return std::thread(serve, pool);
    };
    tnx_host::module_hooks().join_worker = &join_hook;
    run(3);                                            // two counted workers, idle in the pool for 10 s
    std::atomic<int> bad_children{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < forkers; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < forks; ++i) {
                const pid_t pid = fork();
                if (pid == 0) _exit(0);
                int status = 0;
                waitpid(pid, &status, 0);
                if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) bad_children++;
            }
        });
    for (std::thread& t : threads) t.join();
    const int joined = tnx_host::drain_host_pool();
    std::printf("forks %d bad_children %d drained %d starts %d joins %d\n", forks * forkers, bad_children.load(),
                joined, starts.load(), joins.load());
    return bad_children.load() == 0 && starts.load() == joins.load() ? 0 : 4;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (!std::strcmp(argv[1], "cgroup") && argc == 4) return case_cgroup(argv[2], argv[3]);
    if (!std::strcmp(argv[1], "bad_alloc")) return case_bad_alloc();
    if (!std::strcmp(argv[1], "drain")) return case_drain();
    if (!std::strcmp(argv[1], "fork")) return case_fork();
    if (!std::strcmp(argv[1], "fail_start") && argc == 3) return case_fail_start(std::atoll(argv[2]));
    if (!std::strcmp(argv[1], "forkrace") && argc == 4) return case_forkrace(std::atoi(argv[2]), std::atoi(argv[3]));
    return 2;
}
