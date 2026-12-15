// The device leases of the process (tenex._ext.device_leases, device_leases.cpp) for the native pipeline and the
// other extensions that work on a GPU: one TENEX call at a time on each device. The small lease extension holds the one
// lease table of the process and hands its functions out in a capsule (tenex._device_calls.api_capsule); every
// extension that works on a GPU attaches to it at its module init (attach, with the GIL) and wraps its module
// functions at the end of the init (wrap_module): each call holds the GPUs of its CUDA tensor arguments, of its device
// arguments and of its device index argument for the whole call, waiting for another call of a GPU without the GIL. A
// thread that works under the lease of a call holding the GPUs passes through (tenex._device_calls.carried).
#pragma once

#include "device_leases_api.h"

#include <torch/extension.h>
#include <torch/csrc/Device.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tenex_device_calls {

// (one for each extension, shared by its translation units)
inline const Api* attached_api = nullptr;

// A request that the lease table refused or could not make: raised in Python as the DeviceLeaseError of the lease
// extension (tenex._device_calls.DeviceLeaseError) by the translator that attach registers for the extension.
class LeaseFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// At module init, with the GIL: the lease functions of tenex._ext.device_leases. An extension that cannot attach
// raises ImportError naming the cause (the lease extension missing, or built from other sources).
inline void attach() {
    namespace py = pybind11;
    if (attached_api != nullptr) return;
    try {
        py::object capsule = py::module_::import("tenex._device_calls").attr("api_capsule")();
        const auto* api = static_cast<const Api*>(PyCapsule_GetPointer(capsule.ptr(), kCapsuleName));
        if (api == nullptr) throw py::error_already_set();
        if (api->version != kApiVersion) {
            throw std::runtime_error("the lease extension has API version " + std::to_string(api->version) +
                                     ", this extension needs " + std::to_string(kApiVersion));
        }
        if (api->error_type == nullptr) throw std::runtime_error("the lease extension has no error type");
        attached_api = api;
        py::register_local_exception_translator([](std::exception_ptr pointer) {
            try {
                if (pointer) std::rethrow_exception(pointer);
            } catch (const LeaseFailure& error) {
                PyErr_SetString(static_cast<PyObject*>(attached_api->error_type), error.what());
            }
        });
    } catch (const py::error_already_set& error) {
        const std::string cause = error.what();
        throw py::import_error("tenex: this GPU extension cannot attach to the device leases of "
                               "tenex._ext.device_leases, which every GPU extension of TENEX needs: " + cause);
    } catch (const std::exception& error) {
        throw py::import_error("tenex: this GPU extension cannot attach to the device leases of "
                               "tenex._ext.device_leases, which every GPU extension of TENEX needs: " +
                               std::string(error.what()));
    }
}

inline bool attached() { return attached_api != nullptr; }

// One request for `devices` (none: no request): a token for give_back, 0 for no request. Without the GIL. A request
// that the table refuses raises LeaseFailure.
inline std::uintptr_t take(const std::vector<int>& devices) {
    if (devices.empty()) return 0;
    if (attached_api == nullptr) throw std::runtime_error("tenex: the device leases are not attached");
    try {
        return attached_api->acquire(devices.data(), static_cast<int>(devices.size()));
    } catch (const std::exception& error) {
        throw LeaseFailure(error.what());           // (the order rules of the table: DeviceLeaseError in Python)
    }
}

inline void give_back(std::uintptr_t token) {
    if (token != 0) attached_api->release(token);
}

class Held {
public:
    explicit Held(const std::vector<int>& devices) {
        if (devices.empty()) return;
        if (PyGILState_Check()) {
            // a binding that keeps the GIL: no thread may wait for a GPU while it holds the GIL
            pybind11::gil_scoped_release unlocked;
            token_ = take(devices);
        } else {
            token_ = take(devices);
        }
    }
    ~Held() { give_back(token_); }
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;

private:
    std::uintptr_t token_ = 0;
};

// The GPU of a torch.device of type cuda (the current device of PyTorch without an index); -1 otherwise.
inline int device_gpu(const c10::Device& device) {
    if (!device.is_cuda()) return -1;
    if (device.has_index()) return static_cast<int>(device.index());
    // (the CUDA guard of PyTorch, registered by its CUDA library; no CUDA header here, the CPU build includes this too)
    return static_cast<int>(c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA)->getDevice().index());
}

// Every function of the module, after its bindings are made (the end of the module init): each call holds the GPUs of
// its CUDA tensor arguments and of its torch.device arguments of type cuda (also inside lists, tuples and dicts, at
// any depth up to kGatherDepth), of its arguments with a `_tenex_device` attribute (objects bound to a GPU), and of the
// device argument that `module_arguments` (or helper_device_arguments) names for that function (by position, or by
// keyword): an index, a torch.device, a device string, or a list of them. The wrapper keeps the name and the doc string of the function.
// Functions without such arguments hold nothing. Classes are left as they are. The module gets
// `_tenex_lease_devices(name, args, kwargs)`, the GPUs that a call of function `name` with these arguments holds (for
// the tests).
struct DeviceArgument {
    const char* function;
    int position;
    const char* keyword;
};

constexpr int kGatherDepth = 4;

inline PyObject* tenex_device_name() {
    static PyObject* name = PyUnicode_InternFromString("_tenex_device");
    return name;
}

// The device index of a Python integer (an int, or the result of an __index__): an OverflowError outside the range of
// a C int, as a device index never is (pybind11::cast<int> raised a RuntimeError of a failed cast there).
inline int device_index_of(PyObject* number) {
    int overflow = 0;
    const long long value = PyLong_AsLongLongAndOverflow(number, &overflow);
    if (value == -1 && PyErr_Occurred()) throw pybind11::error_already_set();
    if (overflow != 0 || value > INT_MAX || value < INT_MIN) {
        PyErr_SetString(PyExc_OverflowError, "tenex: a device index outside the range of a C int");
        throw pybind11::error_already_set();
    }
    return static_cast<int>(value);
}

inline void gather_devices(std::vector<int>& devices, PyObject* object, int depth = 0) {
    // the scalar arguments first: most arguments of the bindings are numbers
    if (object == Py_None || PyLong_CheckExact(object) || PyFloat_CheckExact(object) || PyBool_Check(object) ||
        PyUnicode_CheckExact(object) || PyBytes_CheckExact(object)) {
        return;
    }
    if (THPVariable_Check(object)) {
        const at::Tensor& tensor = THPVariable_Unpack(object);
        if (tensor.defined() && tensor.is_cuda()) devices.push_back(static_cast<int>(tensor.get_device()));
        return;
    }
    if (THPDevice_Check(object)) {
        const int gpu = device_gpu(reinterpret_cast<THPDevice*>(object)->device);
        if (gpu >= 0) devices.push_back(gpu);
        return;
    }
    if (PyList_Check(object) || PyTuple_Check(object)) {
        if (depth >= kGatherDepth) return;
        const Py_ssize_t size = PySequence_Fast_GET_SIZE(object);
        PyObject** items = PySequence_Fast_ITEMS(object);
        for (Py_ssize_t index = 0; index < size; ++index) gather_devices(devices, items[index], depth + 1);
        return;
    }
    if (PyDict_Check(object)) {
        if (depth >= kGatherDepth) return;
        PyObject* key = nullptr;
        PyObject* value = nullptr;
        Py_ssize_t position = 0;
        while (PyDict_Next(object, &position, &key, &value)) gather_devices(devices, value, depth + 1);
        return;
    }
    PyObject* device = nullptr;
#if PY_VERSION_HEX >= 0x030D0000
    const int found = PyObject_GetOptionalAttr(object, tenex_device_name(), &device);
#else
    const int found = _PyObject_LookupAttr(object, tenex_device_name(), &device);
#endif
    if (found < 0) throw pybind11::error_already_set();
    if (device != nullptr) {
        const pybind11::object owned = pybind11::reinterpret_steal<pybind11::object>(device);
        PyObject* number = PyNumber_Index(device);          // (an integer, or an object with __index__)
        if (number == nullptr) throw pybind11::error_already_set();
        const pybind11::object owned_number = pybind11::reinterpret_steal<pybind11::object>(number);
        const int index = device_index_of(number);
        if (index >= 0) devices.push_back(index);
    }
}

// The GPUs of the device argument of a function (its table entry): an index, a torch.device, a device string, or a
// list or tuple of them; None names no GPU.
inline void add_device_argument(std::vector<int>& devices, pybind11::handle value, int depth = 0) {
    PyObject* object = value.ptr();
    if (object == Py_None) return;
    if (PyBool_Check(object)) return;              // (not a device)
    if (PyLong_Check(object)) {
        const int index = device_index_of(object);
        if (index >= 0) devices.push_back(index);
        return;
    }
    if (THPDevice_Check(object)) {
        const int gpu = device_gpu(reinterpret_cast<THPDevice*>(object)->device);
        if (gpu >= 0) devices.push_back(gpu);
        return;
    }
    if (PyUnicode_Check(object)) {
        const int gpu = device_gpu(c10::Device(pybind11::cast<std::string>(value)));
        if (gpu >= 0) devices.push_back(gpu);
        return;
    }
    if ((PyList_Check(object) || PyTuple_Check(object)) && depth == 0) {
        for (pybind11::handle item : value) add_device_argument(devices, item, 1);
        return;
    }
    if (PyIndex_Check(object)) {
        // a NumPy integer, or a tensor of one integer element, which the binding takes as an index through __index__
        // (the tensor check first: it runs Python code, which must not run with the error of a failed __index__ set)
        const bool tensor = THPVariable_Check(object);
        PyObject* number = PyNumber_Index(object);
        if (number == nullptr) {
            // __index__ raised. A tensor that is no index (several values, or not of an integer type) holds the GPU of
            // its data (gather_devices), and the binding refuses it as an argument itself; any other object raises
            // the error of its __index__, as the binding would.
            if (!tensor) throw pybind11::error_already_set();
            PyErr_Clear();
            gather_devices(devices, object, 1);
            return;
        }
        const pybind11::object owned = pybind11::reinterpret_steal<pybind11::object>(number);
        const int index = device_index_of(number);
        if (index >= 0) devices.push_back(index);
        return;
    }
    gather_devices(devices, object, 1);
}

// The GPUs that a call with `args` and `kwargs` holds, with the table entry (`position`, `keyword`) of the function.
inline std::vector<int> call_devices(PyObject* args, PyObject* kwargs, int position, const char* keyword) {
    std::vector<int> devices;
    const Py_ssize_t count = PyTuple_GET_SIZE(args);
    for (Py_ssize_t index = 0; index < count; ++index) gather_devices(devices, PyTuple_GET_ITEM(args, index));
    if (kwargs != nullptr) {
        PyObject* key = nullptr;
        PyObject* value = nullptr;
        Py_ssize_t next = 0;
        while (PyDict_Next(kwargs, &next, &key, &value)) gather_devices(devices, value);
    }
    if (position >= 0 && position < count) {
        add_device_argument(devices, PyTuple_GET_ITEM(args, position));
    } else if (keyword != nullptr && kwargs != nullptr) {
        PyObject* value = PyDict_GetItemString(kwargs, keyword);     // (borrowed)
        if (value != nullptr) add_device_argument(devices, value);
    }
    return devices;
}

// The bindings that the shared helpers make in an extension (kernel_code_bindings.h define_code_bindings,
// kernel_stack_bindings.h define_stage_bindings) and that work on the device of their device argument: the preload of
// the code of the kernels on a device (it loads the code there), the frames of the kernels on a device (it loads them
// first), the launch reserve of a stage on a device and the pool worker that reads it. wrap_module holds that device
// as if the table of the module named it, whenever the module has the binding and its table does not name it. The
// other helper bindings with a device argument read host state or the properties of the device only (QUERIES of
// tests/device_binding_scan.py), and the opportunistic preload _tenex_try_preload_code never waits for a GPU
// (tenex._kernel_code.try_preload runs it only on a GPU that the calling thread holds or that no call holds).
inline const std::vector<DeviceArgument>& helper_device_arguments() {
    static const std::vector<DeviceArgument> helpers = {
        {"_tenex_preload_code", 0, "device"}, {"_tenex_kernel_frames", 0, "device"},
        {"stage_launch_reserve", 0, "device"}, {"stack_stage_pool_hold", 1, "device"}};
    return helpers;
}

inline void wrap_module(pybind11::module_& module, const std::vector<DeviceArgument>& module_arguments = {}) {
    namespace py = pybind11;
    std::vector<std::string> names;
    const py::dict members = module.attr("__dict__");
    for (const auto item : members) {
        if (PyCFunction_Check(item.second.ptr())) names.push_back(py::cast<std::string>(item.first));
    }
    std::vector<DeviceArgument> device_arguments = module_arguments;
    for (const DeviceArgument& helper : helper_device_arguments()) {
        const bool bound = std::find(names.begin(), names.end(), helper.function) != names.end();
        const bool named = std::any_of(module_arguments.begin(), module_arguments.end(), [&](const DeviceArgument& a) {
            return std::string(a.function) == helper.function;
        });
        if (bound && !named) device_arguments.push_back(helper);
    }
    for (const DeviceArgument& argument : device_arguments) {
        if (std::find(names.begin(), names.end(), argument.function) == names.end()) {
            throw std::logic_error(std::string("tenex: no function ") + argument.function + " to hold a device of");
        }
    }
    // (the names are string literals; the table is kept for the life of the process, as the module)
    const auto table = std::make_shared<const std::vector<DeviceArgument>>(device_arguments);
    const auto entry = [table](const std::string& name) {
        for (const DeviceArgument& argument : *table) {
            if (name == argument.function) return std::make_pair(argument.position, argument.keyword);
        }
        return std::make_pair(-1, static_cast<const char*>(nullptr));
    };
    for (const std::string& name : names) {
        py::object original = module.attr(name.c_str());
        const auto [position, keyword] = entry(name);
        // (kept for the life of the process, as the module)
        const std::string* label = new std::string(name);
        const std::string* doc = new std::string(
            original.attr("__doc__").is_none() ? "" : py::cast<std::string>(original.attr("__doc__")));
        module.attr(name.c_str()) = py::cpp_function(
            [original, position = position, keyword = keyword](py::args args, py::kwargs kwargs) -> py::object {
                PyObject* keywords = PyDict_GET_SIZE(kwargs.ptr()) > 0 ? kwargs.ptr() : nullptr;
                const Held held(call_devices(args.ptr(), keywords, position, keyword));
                PyObject* result = PyObject_Call(original.ptr(), args.ptr(), keywords);
                if (result == nullptr) throw py::error_already_set();
                return py::reinterpret_steal<py::object>(result);
            },
            py::name(label->c_str()), py::doc(doc->c_str()));
    }
    module.def(
        "_tenex_lease_devices",
        [entry](const std::string& name, py::tuple args, py::dict kwargs) {
            const auto [position, keyword] = entry(name);
            std::vector<int> devices = call_devices(args.ptr(), PyDict_GET_SIZE(kwargs.ptr()) > 0 ? kwargs.ptr()
                                                                                                 : nullptr,
                                                    position, keyword);
            std::sort(devices.begin(), devices.end());
            devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
            return devices;
        },
        py::arg("name"), py::arg("args"), py::arg("kwargs"),
        "The GPUs that a call of the function `name` of this module with these arguments holds (for the tests).");
}

}  // namespace tenex_device_calls
