// Warnings of a native call, kept in native memory until the call ends.
//
// Native code does not call the Python interpreter to issue a warning. It records the
// message in the warning log attached to the running thread. The entry point of a call
// attaches a log on the calling thread (WarningScope) and issues the messages on that
// thread when the call ends. A parallel region gives every item a log of its own
// (ItemWarningLogs) and the calling thread collects these logs in item order after the
// region. A log keeps each distinct message once, with the number of times it was recorded,
// in the order of its first recording, so its size does not grow with repeated messages. The
// messages and their counts are those of a run on one thread for every number of threads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tnx_traj {

// A distinct warning message and the number of times it was recorded.
struct CountedWarning {
    std::string message;
    uint64_t count;
};

class WarningLog {
public:
    void append(std::vector<std::string> messages) {
        for (std::string& message : messages) add(std::move(message), 1);
    }
    void append(std::vector<CountedWarning> warnings) {
        for (CountedWarning& warning : warnings) add(std::move(warning.message), warning.count);
    }
    // Returns the distinct messages in the order of their first recording, with their counts,
    // and leaves the log empty.
    std::vector<CountedWarning> take() {
        position_.clear();
        return std::exchange(warnings_, {});
    }

private:
    void add(std::string message, uint64_t count) {
        const auto found = position_.find(message);
        if (found != position_.end()) {
            warnings_[found->second].count += count;
            return;
        }
        position_.emplace(message, warnings_.size());
        warnings_.push_back(CountedWarning{std::move(message), count});
    }

    std::vector<CountedWarning> warnings_;
    std::unordered_map<std::string, std::size_t> position_;
};

namespace detail {
// Log attached to the running thread, or null.
inline WarningLog*& attached_warning_log() {
    thread_local WarningLog* log = nullptr;
    return log;
}
// Messages recorded on a thread without an attached log, shared by the process.
struct UnattachedWarnings {
    std::mutex mutex;
    WarningLog log;
};
inline UnattachedWarnings& unattached_warnings() {
    static UnattachedWarnings warnings;
    return warnings;
}
}  // namespace detail

inline bool warning_log_attached() { return detail::attached_warning_log() != nullptr; }

// Attaches a log to the running thread for the lifetime of the object and then restores
// the log that was attached before.
class WarningScope {
public:
    explicit WarningScope(WarningLog* log) : previous_(detail::attached_warning_log()) {
        detail::attached_warning_log() = log;
    }
    ~WarningScope() { detail::attached_warning_log() = previous_; }
    WarningScope(const WarningScope&) = delete;
    WarningScope& operator=(const WarningScope&) = delete;

private:
    WarningLog* previous_;
};

// Records messages in the log attached to the running thread. A thread without a log
// records them in a store shared by the process, which the next entry point empties.
template <typename Messages>
inline void record_warnings(Messages messages) {
    if (messages.empty()) return;
    if (WarningLog* log = detail::attached_warning_log()) {
        log->append(std::move(messages));
        return;
    }
    detail::UnattachedWarnings& shared = detail::unattached_warnings();
    const std::lock_guard<std::mutex> lock(shared.mutex);
    shared.log.append(std::move(messages));
}

inline void record_warnings(std::vector<std::string> messages) {
    record_warnings<std::vector<std::string>>(std::move(messages));
}

inline std::vector<CountedWarning> take_unattached_warnings() {
    detail::UnattachedWarnings& shared = detail::unattached_warnings();
    const std::lock_guard<std::mutex> lock(shared.mutex);
    return shared.log.take();
}

// One log for each item of a parallel region. The thread that runs an item attaches
// item(index) with a WarningScope. After the region the calling thread calls
// collect(index) in item order, which records the messages of the item as if the items
// had run one after another on the calling thread.
class ItemWarningLogs {
public:
    explicit ItemWarningLogs(std::size_t items) : logs_(items) {}
    WarningLog* item(std::size_t index) { return &logs_[index]; }
    void collect(std::size_t index) { record_warnings(logs_[index].take()); }

private:
    std::vector<WarningLog> logs_;
};

}  // namespace tnx_traj
