// The device leases of the process: one TENEX call at a time on each GPU (tenex._device_calls). A small extension
// of its own (tenex._ext.device_leases, host code only): the native pipeline and every other extension that works on
// a GPU attach to its table at their module init (device_calls_api.h), so that they share one table without loading
// each other.
//
// A call holds its devices through a lease. The lease of a device is held by at most one call of the process; a call
// that asks for a device held by another call waits until that call releases it. A thread works under the lease of
// the call it runs (current lease, thread-local): a request for devices that its lease already holds returns at once,
// and a request of the thread that made the lease for more devices adds them to it. A worker thread of a call joins
// the lease of the call (device_lease_join), so that the native work it does for the call does not wait on the call
// itself. Calls on different devices run at once. A child made by fork starts with no lease held.
//
// A lease is the set of devices that one call holds, named by an id that is never used again. `owners` maps each held
// device to the id of its lease and the number of requests of that lease that hold it (the request that took it and
// the later requests of the lease, of its own thread or of the workers joined to it, that asked for it again), so a
// device goes back only when the last of them gives it back. A thread refers to its lease by id only
// (current_device_lease), and every use looks the id up in `live` under the mutex, also after each wait, so a request
// never reads a lease that ended.
//
// Order: a request takes its missing devices in ascending order, and it waits for a device only when that device is
// above every device that its lease holds. A request that would add a device below one that its lease holds raises
// instead of waiting. Only the thread that made a lease adds devices to it; a worker joined to the lease uses the
// devices of the lease and raises for another one. So a lease grows in one thread at a time, every wait is for a
// device above all those that its waiter holds, and no set of calls can wait on each other in a cycle. The entries take
// every device of their call in one request (tenex._device_calls), so these errors are not reached by TENEX itself.
#include "device_leases_api.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace py = pybind11;

namespace {

// A request that the order rules refuse (raised in Python as tenex._device_calls.DeviceLeaseError).
class LeaseError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct DeviceLease {
    uint64_t id = 0;
    uint64_t previous = 0;              // the lease of the thread before this one (0, or the lease it was joined to)
    std::thread::id owner;              // the thread that made the lease, the only one that adds devices to it
    std::vector<int> devices;           // ascending
    int64_t requests = 0;               // the requests that work under the lease; it ends with the last of them
};

struct DeviceOwner {
    uint64_t lease = 0;
    int64_t requests = 0;
};

struct DeviceCallTable {
    std::mutex mutex;                   // (the table and the device lists of its leases)
    std::condition_variable released;
    std::map<int, DeviceOwner> owners;
    std::map<uint64_t, DeviceLease*> live;
    uint64_t next_id = 1;
    int64_t waits = 0;
};

// (never destroyed, replaced in a child made by fork)
DeviceCallTable* device_call_table = new DeviceCallTable();
thread_local uint64_t current_device_lease = 0;

// A request: the lease it works under and the devices it counted in the lease (taken or asked for again). Requests
// may be given back in any order: a device goes back with the last request of its lease that counted it, and the
// lease ends with its last request (the thread then works under the lease it had before).
struct DeviceLeaseToken {
    uint64_t lease = 0;
    std::vector<int> counted;
};

DeviceLease* live_lease(DeviceCallTable* table, uint64_t id) {
    const auto found = table->live.find(id);
    return found == table->live.end() ? nullptr : found->second;
}

// Under the mutex: give back the devices that a request counted, and end its lease after its last request.
void give_back_locked(DeviceCallTable* table, const DeviceLeaseToken& token) {
    DeviceLease* lease = live_lease(table, token.lease);
    for (const int device : token.counted) {
        auto owner = table->owners.find(device);
        if (owner != table->owners.end() && owner->second.lease == token.lease && --owner->second.requests == 0) {
            table->owners.erase(owner);
            if (lease) lease->devices.erase(std::remove(lease->devices.begin(), lease->devices.end(), device),
                                            lease->devices.end());
        }
    }
    if (lease && --lease->requests == 0) {
        if (current_device_lease == lease->id) current_device_lease = lease->previous;
        table->live.erase(lease->id);
        delete lease;
    }
}

DeviceLeaseToken* take_device_lease(std::vector<int> devices) {
    devices.erase(std::remove_if(devices.begin(), devices.end(), [](int device) { return device < 0; }),
                  devices.end());
    std::sort(devices.begin(), devices.end());
    devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
    auto token = std::make_unique<DeviceLeaseToken>();
    DeviceCallTable* table = device_call_table;
    std::unique_lock<std::mutex> lock(table->mutex);
    DeviceLease* lease = live_lease(table, current_device_lease);
    // the rules before any device is taken: a worker joined to the lease uses its devices only, and a device below the
    // highest device of the lease that the lease does not hold refuses the request
    if (lease != nullptr && lease->owner != std::this_thread::get_id()) {
        for (const int device : devices) {
            if (!std::binary_search(lease->devices.begin(), lease->devices.end(), device)) {
                throw LeaseError(
                    "tenex: a worker thread of a call asked for GPU " + std::to_string(device) + ", which its call "
                    "does not hold; a call takes every GPU it uses before it starts its workers");
            }
        }
    }
    if (lease != nullptr && !lease->devices.empty()) {
        const int highest = lease->devices.back();
        for (const int device : devices) {
            if (device < highest &&
                !std::binary_search(lease->devices.begin(), lease->devices.end(), device)) {
                throw LeaseError(
                    "tenex: a call that holds GPU " + std::to_string(highest) + " asked for GPU " +
                    std::to_string(device) + " below it; a call takes every GPU it uses in one request, in the "
                    "order of their indices, so that calls never wait on each other in a cycle");
            }
        }
    }
    if (lease == nullptr) {
        lease = new DeviceLease();
        lease->id = table->next_id++;
        lease->previous = current_device_lease;
        lease->owner = std::this_thread::get_id();
        table->live[lease->id] = lease;
        current_device_lease = lease->id;
    }
    ++lease->requests;
    const uint64_t id = lease->id;
    token->lease = id;
    try {
        for (const int device : devices) {
            auto owner = table->owners.find(device);
            if (owner == table->owners.end() || owner->second.lease != id) {
                const auto free_now = [&] {
                    const auto it = table->owners.find(device);
                    return it == table->owners.end() || it->second.lease == id;
                };
                if (!free_now()) {
                    ++table->waits;
                    table->released.wait(lock, free_now);
                }
                // only the thread of the lease adds devices to it or ends it, and it is waiting here
                lease = live_lease(table, id);
                if (lease == nullptr) throw std::logic_error("tenex: a device lease ended while its thread waited");
                owner = table->owners.find(device);
                if (owner == table->owners.end()) {
                    owner = table->owners.emplace(device, DeviceOwner{id, 0}).first;
                    lease->devices.insert(
                        std::upper_bound(lease->devices.begin(), lease->devices.end(), device), device);
                }
            }
            ++owner->second.requests;
            token->counted.push_back(device);
        }
    } catch (...) {
        give_back_locked(table, *token);
        lock.unlock();
        table->released.notify_all();
        throw;
    }
    return token.release();
}

void give_back_device_lease(DeviceLeaseToken* token) {
    if (!token) return;
    DeviceCallTable* table = device_call_table;
    {
        const std::lock_guard<std::mutex> lock(table->mutex);
        give_back_locked(table, *token);
    }
    table->released.notify_all();
    delete token;
}

// The requests of the Python entries of this thread (device_lease_acquire), each with the tag of the scope that owns
// it, in the order they were taken. The request is recorded before the acquire returns, so an exception that Python
// raises right after (a KeyboardInterrupt delivered at the end of the call) cannot lose it: the scope gives back its
// tag in its cleanup (device_lease_release_tag), whatever happened in between. A scope gives back its requests
// wherever they are in the list (the requests of an outer scope taken during an inner one stay).
thread_local std::vector<std::pair<int64_t, DeviceLeaseToken*>> python_device_leases;

// In a child made by fork: a new, empty table. The child has only the thread that forked; a lock of the parent that
// another thread held at the fork stays locked in the child forever. The old table is left as it is (never unlocked
// or freed), so the child never waits on an inherited lock.
void device_leases_after_fork() {
    device_call_table = new DeviceCallTable();
    current_device_lease = 0;           // (the thread that forked, the only thread of the child)
    python_device_leases.clear();       // (the requests of the parent; their leases are not in the new table)
}

#if !defined(_WIN32)
[[maybe_unused]] const int device_leases_fork_handler = pthread_atfork(nullptr, nullptr, device_leases_after_fork);
#endif

void device_lease_acquire(std::vector<int> devices, int64_t tag) {
    python_device_leases.reserve(python_device_leases.size() + 1);      // (no allocation after the take)
    DeviceLeaseToken* token = take_device_lease(std::move(devices));
    python_device_leases.emplace_back(tag, token);
}

int64_t device_lease_release_tag(int64_t tag) {
    int64_t released = 0;
    for (size_t index = python_device_leases.size(); index-- > 0;) {
        if (python_device_leases[index].first != tag) continue;
        DeviceLeaseToken* token = python_device_leases[index].second;
        python_device_leases.erase(python_device_leases.begin() + static_cast<std::ptrdiff_t>(index));
        give_back_device_lease(token);
        ++released;
    }
    return released;
}

// The devices of the lease of the calling thread (ascending; empty without a lease).
std::vector<int> device_lease_devices() {
    DeviceCallTable* table = device_call_table;
    const std::lock_guard<std::mutex> lock(table->mutex);
    const DeviceLease* lease = live_lease(table, current_device_lease);
    return lease == nullptr ? std::vector<int>() : lease->devices;
}

// The lease functions for the bindings of the other extensions (device_calls_api.h): take and give_back are one
// request each (RAII in Held and tenex_native::DeviceCalls).
std::uintptr_t api_acquire(const int* devices, int count) {
    return reinterpret_cast<std::uintptr_t>(take_device_lease(std::vector<int>(devices, devices + count)));
}

void api_release(std::uintptr_t token) { give_back_device_lease(reinterpret_cast<DeviceLeaseToken*>(token)); }

// (the error type is set at module init)
tenex_device_calls::Api device_calls_api{tenex_device_calls::kApiVersion, &api_acquire, &api_release, nullptr};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.doc() = "The device leases of the process: one TENEX call at a time on each GPU (tenex._device_calls).";
    // the Python type of a refused request, kept for the life of the process (the extensions raise it too)
    py::object error_type = py::module_::import("tenex._device_calls").attr("DeviceLeaseError");
    device_calls_api.error_type = error_type.release().ptr();
    py::register_local_exception_translator([](std::exception_ptr pointer) {
        try {
            if (pointer) std::rethrow_exception(pointer);
        } catch (const LeaseError& error) {
            PyErr_SetString(static_cast<PyObject*>(device_calls_api.error_type), error.what());
        }
    });
    module.def(
        "device_lease_acquire",
        [](std::vector<int> devices, int64_t tag) {
            py::gil_scoped_release unlocked;          // a call waits for the devices without the GIL
            device_lease_acquire(std::move(devices), tag);
        },
        py::arg("devices"), py::arg("tag"),
        "Hold the devices for the calling thread (in the order of their indices; the devices that its lease holds "
        "already are not taken again). The request is recorded in the thread with `tag` before the call returns, and "
        "device_lease_release_tag(tag) gives it back. A request below a device that the lease holds raises.");
    module.def(
        "device_lease_release_tag",
        [](int64_t tag) {
            py::gil_scoped_release unlocked;
            return device_lease_release_tag(tag);
        },
        py::arg("tag"), "Give back every request of the calling thread with this tag; returns their number.");
    module.def("device_lease_depth", [] { return static_cast<int64_t>(python_device_leases.size()); },
               "The requests of the calling thread that device_lease_acquire recorded (for the tests).");
    module.def(
        "device_calls_api",
        [] { return py::capsule(static_cast<const void*>(&device_calls_api), tenex_device_calls::kCapsuleName); },
        "The lease functions for the bindings of the other extensions (device_calls_api.h), in a capsule.");
    module.def("device_lease_current", [] { return static_cast<std::uintptr_t>(current_device_lease); },
               "The lease of the calling thread (0 without one).");
    module.def("device_lease_devices", &device_lease_devices,
               "The devices that the lease of the calling thread holds (empty without a lease; for the tests).");
    module.def(
        "device_lease_join",
        [](std::uintptr_t lease) {
            const uint64_t previous = current_device_lease;
            current_device_lease = static_cast<uint64_t>(lease);
            return static_cast<std::uintptr_t>(previous);
        },
        py::arg("lease"),
        "Make `lease` the lease of the calling thread (a worker of the call that holds it); returns the previous "
        "lease for device_lease_restore. A thread joined to a lease that has ended works without a lease.");
    module.def("device_lease_restore",
               [](std::uintptr_t previous) { current_device_lease = static_cast<uint64_t>(previous); },
               py::arg("previous"), "Give the calling thread back the lease that device_lease_join returned.");
    module.def(
        "device_lease_stats",
        [] {
            DeviceCallTable* table = device_call_table;
            std::vector<int> held;
            int64_t waits = 0;
            {
                const std::lock_guard<std::mutex> lock(table->mutex);
                waits = table->waits;
                for (const auto& item : table->owners) held.push_back(item.first);
            }
            py::dict out;
            out["waits"] = waits;
            out["held"] = held;
            return out;
        },
        "The requests that waited for another call and the devices held now (for the tests).");
}
