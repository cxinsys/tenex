// The developer and test switches of an extension module (tenex._hooks on the Python side). They replace the
// environment variables that the native code read: the package reads no environment variable at run time.
//
// A hook is a name (the former variable without the TENEX_ prefix, lower case: TENEX_NATIVE_PLAN_BYTES ->
// "native_plan_bytes") and a string value, the same text that the variable took. Each extension module has its own
// table (hidden visibility, as each shared object read getenv for itself); tenex._hooks pushes its values into a module
// when the module loads and on every later change, through the binding `_set_hook` that TENEX_EXPORT_HOOKS adds.
//
// Reading a hook (at the place of the former getenv, with the same parsing after it):
//
//     const char* value = tenex_hooks::get("native_plan_bytes");      // nullptr: not set (as an unset variable)
//     if (value == nullptr || value[0] == '\0') return -1;
//
// The pointer stays valid for the life of the process (a value that is replaced or removed is kept), so a caller may
// hold it like the result of getenv. While no hook was ever set in the module, get() returns nullptr after one atomic
// load, so the default path runs the same instructions after the lookup as with an unset variable.
//
// Exporting the switches from a binding (once per extension module, inside PYBIND11_MODULE, after including this
// header):
//
//     PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
//         TENEX_EXPORT_HOOKS(m);
//         ...
//     }
//
// It adds four functions to the module:
//     _set_hook(name: str, value: str | None)  sets a hook of this module (None removes it); called by tenex._hooks
//     _get_hook(name: str) -> str | None       the value that the module reads (for the tests)
//     fail_thread_start_at(index: int)          the thread start of this number (counted from 1 over the life of the
//                                               module, thread_start_count) throws std::system_error, as when the
//                                               system cannot start a thread; 0 disarms (thread_group.h)
//     thread_start_count() -> int               the thread starts of the pools of this module so far
// Hooks never change results: each one selects a path proven to give the same bits, overrides a plan, or injects a
// fault, and none is a documented option.
#pragma once

#include <atomic>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <string>

#include "thread_group.h"

namespace tenex_hooks {

namespace detail {

struct Table {
    std::mutex mutex;
    std::map<std::string, const char*> values;   // name -> a string of `kept`
    std::list<std::string> kept;                 // every value ever set (stable addresses for get())
    std::atomic<bool> used{false};               // whether any hook was ever set in this module
};

#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline Table& table() {
    static Table instance;
    return instance;
}

}  // namespace detail

// The value of hook `name` in this module, or nullptr when it is not set.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline const char* get(const char* name) {
    detail::Table& hooks = detail::table();
    if (!hooks.used.load(std::memory_order_acquire)) return nullptr;
    const std::lock_guard<std::mutex> lock(hooks.mutex);
    const auto found = hooks.values.find(name);
    return found == hooks.values.end() ? nullptr : found->second;
}

// Sets hook `name` of this module to `value`; nullptr removes it.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline void set(const char* name, const char* value) {
    detail::Table& hooks = detail::table();
    const std::lock_guard<std::mutex> lock(hooks.mutex);
    if (value == nullptr) {
        hooks.values.erase(name);
        return;
    }
    hooks.kept.emplace_back(value);
    hooks.values[name] = hooks.kept.back().c_str();
    hooks.used.store(true, std::memory_order_release);
}

}  // namespace tenex_hooks

// The switches of an extension module for tenex._hooks and the tests (see the top of this file). `module` is the
// pybind11::module_ of PYBIND11_MODULE.
#define TENEX_EXPORT_HOOKS(module)                                                                                   \
    do {                                                                                                             \
        (module).def(                                                                                                \
            "_set_hook",                                                                                             \
            [](const std::string& name, const pybind11::object& value) {                                             \
                if (value.is_none()) {                                                                               \
                    tenex_hooks::set(name.c_str(), nullptr);                                                         \
                } else {                                                                                             \
                    const std::string text = value.cast<std::string>();                                              \
                    tenex_hooks::set(name.c_str(), text.c_str());                                                    \
                }                                                                                                    \
            },                                                                                                       \
            pybind11::arg("name"), pybind11::arg("value"),                                                           \
            "Sets a developer or test switch of this module (tenex._hooks; None removes it).");                     \
        (module).def(                                                                                                \
            "_get_hook",                                                                                             \
            [](const std::string& name) -> pybind11::object {                                                        \
                const char* value = tenex_hooks::get(name.c_str());                                                  \
                return value == nullptr ? pybind11::object(pybind11::none()) : pybind11::object(pybind11::str(value)); \
            },                                                                                                       \
            pybind11::arg("name"), "The value of a developer or test switch of this module (None: not set).");     \
        (module).def("fail_thread_start_at", [](int64_t index) { tenex_threads::fail_thread_start_at(index); },     \
                     pybind11::arg("index"),                                                                         \
                     "Makes the thread start of this number (thread_start_count, counted from 1) fail as when the "  \
                     "system cannot start a thread (0: none; for the tests).");                                      \
        (module).def("thread_start_count", [] { return tenex_threads::thread_start_count(); },                       \
                     "The thread starts of the pools of this module in this process so far (fail_thread_start_at; "  \
                     "for the tests).");                                                                             \
    } while (false)
