// The lease functions of tenex._ext.device_leases (device_leases.cpp), which hands them out in a capsule: one lease
// table for the whole process, shared by every extension that works on a GPU (device_calls_api.h). Host code only.
#pragma once

#include <cstdint>

namespace tenex_device_calls {

constexpr uint32_t kApiVersion = 3;
constexpr const char* kCapsuleName = "tenex._device_calls_api";

struct Api {
    uint32_t version;
    // One request for `count` devices: waits for devices held by other calls (without the GIL when called without
    // it), raises std::runtime_error for a request that breaks the order rule; returns the token of the request.
    std::uintptr_t (*acquire)(const int* devices, int count);
    // Gives back the request of `token`.
    void (*release)(std::uintptr_t token);
    // The Python type of a failed request (tenex._device_calls.DeviceLeaseError, a PyObject*): the extensions raise it
    // for a request that the table refuses.
    void* error_type;
};

}  // namespace tenex_device_calls
