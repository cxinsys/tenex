// Host memory available to a plan of the trajectory stages (header-only, no tensor library).
//
// available_host_bytes follows the rule of tenex.inference.surrogate_testing._available_host_bytes (and of the
// native pipeline): MemAvailable of /proc/meminfo, or the room that a cgroup memory limit of the process leaves when
// that is smaller (the smallest limit minus usage over the cgroup of the process and its parents, the reclaimable
// file cache counted as room and the charge batches of the CPUs not); -1 when unknown. The test hook "native_plan_bytes" (test_hooks.h, tenex._hooks) bounds it
// as it bounds the device plans, so that the tests reach the split plans on small inputs; the test hook
// "native_host_bytes" bounds it alone.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>

#if defined(__has_include)
#if __has_include(<unistd.h>)
#include <unistd.h>
#endif
#endif
#if defined(__linux__)
#include <sched.h>
#endif

#include "../../test_hooks.h"

namespace tnx_traj::host_memory {

// The bound of the test hook "native_plan_bytes", or -1 when it is unset.
inline int64_t plan_bound() {
    const char* configured = tenex_hooks::get("native_plan_bytes");
    if (configured == nullptr || configured[0] == '\0') return -1;
    return std::max<int64_t>(0, static_cast<int64_t>(std::atoll(configured)));
}

namespace detail {

// A non-negative count of a cgroup file ("max" and malformed text: -1).
inline int64_t count_of(const std::string& token) {
    if (token.empty() || token.size() > 19) return -1;
    int64_t value = 0;
    for (const char c : token) {
        if (c < '0' || c > '9') return -1;
        value = value * 10 + (c - '0');
    }
    return value;
}

inline int64_t file_count(const std::string& path) {
    std::ifstream file(path);
    std::string token;
    if (!file || !(file >> token)) return -1;
    return count_of(token);
}

// The clean file pages of a cgroup, which the kernel reclaims at its limit.
inline int64_t reclaimable_file(const std::string& path, bool v2) {
    std::ifstream file(path);
    if (!file) return 0;
    const char* clean[2] = {v2 ? "active_file" : "total_active_file", v2 ? "inactive_file" : "total_inactive_file"};
    const char* written[2] = {v2 ? "file_dirty" : "total_dirty", v2 ? "file_writeback" : "total_writeback"};
    int64_t values[4] = {0, 0, 0, 0};
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream fields(line);
        std::string name, count;
        if (!(fields >> name >> count)) continue;
        const int64_t value = count_of(count);
        if (value < 0) continue;
        for (int i = 0; i < 2; ++i) {
            if (name == clean[i]) values[i] = value;
            if (name == written[i]) values[2 + i] = value;
        }
    }
    const int64_t big = std::numeric_limits<int64_t>::max() / 2;
    return std::max<int64_t>(0, std::min(values[0], big) + std::min(values[1], big) -
                                    std::min(values[2], big) - std::min(values[3], big));
}

// The CPUs of a CPU list of the kernel ("0-3,8,10-11"), or -1 for a text that is not one.
inline int64_t cpu_list_count(const std::string& text) {
    int64_t count = 0;
    size_t at = 0;
    while (at <= text.size()) {
        size_t end = text.find(',', at);
        if (end == std::string::npos) end = text.size();
        std::string part = text.substr(at, end - at);
        while (!part.empty() && (part.back() == '\n' || part.back() == '\r' || part.back() == ' ')) part.pop_back();
        at = end + 1;
        if (part.empty()) continue;
        const size_t dash = part.find('-');
        const std::string a = part.substr(0, dash), b = dash == std::string::npos ? a : part.substr(dash + 1);
        if (a.empty() || b.empty() || a.size() > 9 || b.size() > 9 ||
            a.find_first_not_of("0123456789") != std::string::npos ||
            b.find_first_not_of("0123456789") != std::string::npos)
            return -1;
        const int64_t first = std::stoll(a), last = std::stoll(b);
        if (last < first) return -1;
        count += last - first + 1;
    }
    return count > 0 ? count : -1;
}

// The CPUs that the cpuset of the cgroup of this process allows (cgroup v2 cpuset.cpus.effective, cgroup v1
// cpuset.effective_cpus of the cpuset controller), or -1 where no cpuset file tells.
inline int64_t cgroup_cpus() {
    std::ifstream file("/proc/self/cgroup");
    if (!file) return -1;
    std::string text;
    while (std::getline(file, text)) {
        const size_t first = text.find(':');
        const size_t second = first == std::string::npos ? std::string::npos : text.find(':', first + 1);
        if (second == std::string::npos) continue;
        const std::string controllers = text.substr(first + 1, second - first - 1);
        const std::string path = text.substr(second + 1);
        const std::string tail = path == "/" ? std::string() : path;
        std::string name;
        if (controllers.empty()) {
            name = "/sys/fs/cgroup" + tail + "/cpuset.cpus.effective";
        } else {
            bool cpuset = false;
            for (size_t at = 0; at <= controllers.size();) {
                const size_t end = std::min(controllers.find(',', at), controllers.size());
                if (controllers.substr(at, end - at) == "cpuset") cpuset = true;
                at = end + 1;
            }
            if (!cpuset) continue;
            name = "/sys/fs/cgroup/cpuset" + tail + "/cpuset.effective_cpus";
        }
        std::ifstream list(name);
        std::string cpus;
        if (!list || !std::getline(list, cpus)) continue;
        const int64_t count = cpu_list_count(cpus);
        if (count > 0) return count;
    }
    return -1;
}

// The CPUs on which the tasks of this process can take charges (the rule of _usable_cpus of the surrogate test): the
// smallest of the configured CPUs, the online CPUs, the CPUs of the affinity mask of the process and those of the
// cpuset of its cgroup (each where the platform tells it), at least 1.
inline int64_t usable_cpus() {
    int64_t cpus = -1;
    const auto take = [&cpus](int64_t value) {
        if (value > 0) cpus = cpus < 0 ? value : std::min(cpus, value);
    };
#if defined(_SC_NPROCESSORS_CONF)
    take(sysconf(_SC_NPROCESSORS_CONF));
#endif
#if defined(_SC_NPROCESSORS_ONLN)
    take(sysconf(_SC_NPROCESSORS_ONLN));
#endif
#if defined(__linux__) && defined(CPU_ALLOC)
    for (int size = 1024; size <= (1 << 22); size *= 2) {
        cpu_set_t* set = CPU_ALLOC(size);
        if (set == nullptr) break;
        const size_t bytes = CPU_ALLOC_SIZE(size);
        CPU_ZERO_S(bytes, set);
        const int status = sched_getaffinity(getpid(), bytes, set);
        if (status == 0) take(CPU_COUNT_S(bytes, set));
        CPU_FREE(set);
        if (status == 0 || errno != EINVAL) break;
    }
#endif
    take(cgroup_cpus());
    return cpus > 0 ? cpus : 1;
}

// The charges that the CPUs may cache for a cgroup (the rule of _charge_batches of the surrogate test): one batch of 64
// pages (MEMCG_CHARGE_BATCH of the kernel) for each CPU on which the process can run (usable_cpus), which
// memory.current counts before pages hold them and which the kernel gives back only after an allocation at the limit
// failed.
inline int64_t charge_batches() {
    int64_t page = 4096;
#if defined(_SC_PAGESIZE)
    const long size = sysconf(_SC_PAGESIZE);
    if (size > 0) page = size;
#endif
    return usable_cpus() * 64 * page;
}

// The memory that the cgroups of this process leave, or -1 without a limit.
inline int64_t cgroup_room() {
    std::ifstream file("/proc/self/cgroup");
    if (!file) return -1;
    int64_t room = -1;
    std::string text;
    while (std::getline(file, text)) {
        const size_t first = text.find(':');
        const size_t second = first == std::string::npos ? std::string::npos : text.find(':', first + 1);
        if (second == std::string::npos) continue;
        const std::string controllers = text.substr(first + 1, second - first - 1);
        std::string path = text.substr(second + 1);
        const bool v2 = controllers.empty();
        bool memory = v2;
        for (size_t at = 0; !v2 && at <= controllers.size();) {
            const size_t end = std::min(controllers.find(',', at), controllers.size());
            if (controllers.substr(at, end - at) == "memory") memory = true;
            at = end + 1;
        }
        if (!memory) continue;
        const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
        while (true) {
            const std::string folder = root + (path == "/" ? std::string() : path);
            const int64_t limit = file_count(folder + (v2 ? "/memory.max" : "/memory.limit_in_bytes"));
            const int64_t usage = file_count(folder + (v2 ? "/memory.current" : "/memory.usage_in_bytes"));
            if (limit >= 0 && limit < (int64_t{1} << 60) && usage >= 0) {
                const int64_t cache = reclaimable_file(folder + "/memory.stat", v2);
                const int64_t left = std::max<int64_t>(0, limit - std::max<int64_t>(0, usage - cache) -
                                                              charge_batches());
                room = room < 0 ? left : std::min(room, left);
            }
            if (path.empty() || path == "/") break;
            const size_t slash = path.find_last_of('/');
            path = slash == 0 || slash == std::string::npos ? "/" : path.substr(0, slash);
        }
    }
    return room;
}

}  // namespace detail

// The bytes of host memory available now, or -1 when unknown.
inline int64_t available_host_bytes() {
    int64_t value = -1;
    if (FILE* file = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            long long kilobytes = 0;
            if (std::sscanf(line, "MemAvailable: %lld kB", &kilobytes) == 1) {
                value = static_cast<int64_t>(kilobytes) * 1024;
                break;
            }
        }
        std::fclose(file);
    }
    const int64_t room = detail::cgroup_room();
    if (room >= 0 && (value < 0 || room < value)) value = room;
    for (const char* hook : {"native_plan_bytes", "native_host_bytes"}) {
        const char* configured = tenex_hooks::get(hook);
        if (configured == nullptr || configured[0] == '\0') continue;
        const int64_t bound = std::max<int64_t>(0, static_cast<int64_t>(std::atoll(configured)));
        value = value < 0 ? bound : std::min(value, bound);
    }
    return value;
}

}  // namespace tnx_traj::host_memory
