// Bridge between the native trajectory modules (tenex/csrc/trajectory/) and the TENEX
// PyTorch extension. It converts tensors to the plain pointers of the module interfaces,
// maps their status codes to TORCH_CHECK errors (message text kept), issues their
// warnings as Python UserWarning when the call ends and supplies the CUDA caching
// allocator to the device functions. It contains no numerical code.
#pragma once

#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>

#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "host_worker_threads.h"
#include "kernel_stack_stage.h"
#include "one_thread_scope.h"
#include "trajectory/common/host_arithmetic.h"
#include "trajectory/common/traj_common.h"
#include "trajectory/common/warning_log.h"
#include "trajectory/curve/curve_reductions.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define TNX_PT_HOST_MXCSR 1
#endif

#if defined(TENEX_WITH_CUDA) && defined(TNX_TRAJ_WITH_CUDA)
#include <ATen/core/CachingHostAllocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace tnx_pt {
namespace bridge {

// Host floating-point state for native pseudotime code. The host results of the native
// modules (and of TENEX's reference reproductions) assume the default SSE state: round to
// nearest, subnormal inputs and results kept (no DAZ, no FTZ), and, where binary80 sums run
// on the x87 unit, 64-bit x87 precision with round to nearest. The guard saves MXCSR and the
// x87 control word, sets that state on the calling thread and restores the caller's state
// when it goes out of scope. Exception masks and sticky flags are left as they are.
class HostFpuGuard {
public:
    // The arguments of a wrapped entry point (guarded_entry) are ignored.
    template <typename... Arguments>
    explicit HostFpuGuard(const Arguments&...) : HostFpuGuard() {}
    HostFpuGuard() {
#if defined(TNX_PT_HOST_MXCSR)
        constexpr unsigned int flush_to_zero = 0x8000u;
        constexpr unsigned int rounding_control = 0x6000u;
        constexpr unsigned int denormals_are_zero = 0x0040u;
        saved_ = _mm_getcsr();
        _mm_setcsr(saved_ & ~(flush_to_zero | rounding_control | denormals_are_zero));
#endif
#if defined(TNX_TRAJ_HOST_X87)
        // x87: precision control 64-bit (0x0300), rounding control nearest (0x0C00 clear).
        __asm__ __volatile__("fnstcw %0" : "=m"(saved_x87_));
        const unsigned short x87 = static_cast<unsigned short>((saved_x87_ & ~0x0F00u) | 0x0300u);
        if (x87 != saved_x87_) __asm__ __volatile__("fldcw %0" : : "m"(x87));
#endif
    }
    ~HostFpuGuard() {
#if defined(TNX_TRAJ_HOST_X87)
        unsigned short now_x87 = 0;
        __asm__ __volatile__("fnstcw %0" : "=m"(now_x87));
        if (now_x87 != saved_x87_) __asm__ __volatile__("fldcw %0" : : "m"(saved_x87_));
#endif
#if defined(TNX_PT_HOST_MXCSR)
        _mm_setcsr(saved_);
#endif
    }
    HostFpuGuard(const HostFpuGuard&) = delete;
    HostFpuGuard& operator=(const HostFpuGuard&) = delete;

private:
    unsigned int saved_ = 0;
#if defined(TNX_TRAJ_HOST_X87)
    unsigned short saved_x87_ = 0;
#endif
};

// True on a thread that runs inside an active parallel region (pseudotime_trajectory.cpp).
bool inside_parallel_region();

// Issues messages as Python UserWarning, in order, at the line that called into TENEX
// (tenex._warnings.warn). Only the thread that entered the native call from Python may call
// this, and only outside every parallel region.
inline void issue_warnings(const std::vector<std::string>& messages) {
    if (messages.empty()) return;
    pybind11::gil_scoped_acquire gil;
    const pybind11::object warn = pybind11::module_::import("tenex._warnings").attr("warn");
    for (const std::string& message : messages) warn(message, pybind11::handle(PyExc_UserWarning));
}

// True when a signal handler of the interpreter raised an error (KeyboardInterrupt after an
// interrupt from the keyboard). The Python error stays set: the caller ends its work and
// throws pybind11::error_already_set. Only the thread that entered the native call from
// Python may ask, and only outside every parallel region. On another thread than the main
// thread of the interpreter the answer is false.
inline bool stop_requested() {
    pybind11::gil_scoped_acquire gil;
    return PyErr_CheckSignals() != 0;
}

// Ends the native call with the Python error that stop_requested() left set.
[[noreturn]] inline void raise_pending_error() {
    pybind11::gil_scoped_acquire gil;
    throw pybind11::error_already_set();
}

// The OpenMP thread count of the calling thread set to one for the lifetime of the scope (its own setting, which
// at::get_num_threads reads in a build with the OpenMP backend of ATen), so that the operators of ATen run on that
// thread only. Unlike at::set_num_threads it changes no setting of the process (the count of new threads, MKL, the
// thread pool of ATen, which it would make again).
class OpenMpOneThread {
public:
    OpenMpOneThread() {
#if defined(_OPENMP)
        saved_ = omp_get_max_threads();
        if (saved_ != 1) omp_set_num_threads(1);
#endif
    }
    ~OpenMpOneThread() {
#if defined(_OPENMP)
        if (saved_ != 1) omp_set_num_threads(saved_);
#endif
    }
    OpenMpOneThread(const OpenMpOneThread&) = delete;
    OpenMpOneThread& operator=(const OpenMpOneThread&) = delete;

private:
    int saved_ = 1;
};

// The loops of a host call (host_loops.h): their thread count, the documented setting torch.get_num_threads(), read
// when the outermost entry of the thread starts; in a child of fork() (host_loops.h forked_child), whose loops run on
// the host pool of the package, the operators of ATen of a call that computes on the host on its calling thread only
// (OpenMpOneThread), so that the call starts no OpenMP thread, which the child could not use; and the stop of the call
// by a pending signal of the interpreter (Ctrl-C), which its loops poll.
class HostLoops {
public:
    explicit HostLoops(bool host) : stop_(&stop_requested) {
        // (in a child, the count of the call before it sets one OpenMP thread; in a process that did not fork the
        // loops read the OpenMP setting when they run, host_loops.h host_call_threads)
        if (!tnx_traj::forked_child()) return;
        threads_.emplace(tnx_traj::host_call_threads());
        if (host) one_thread_.emplace();
    }
    HostLoops(const HostLoops&) = delete;
    HostLoops& operator=(const HostLoops&) = delete;
    bool stopped() const { return stop_.stopped(); }

private:
    tnx_traj::StopScope stop_;
    std::optional<tnx_traj::HostThreads> threads_;
    std::optional<OpenMpOneThread> one_thread_;
};

// Whether the host call of the calling thread was stopped by a pending signal (its loops left the error set).
inline bool host_call_stopped() {
    const tnx_traj::StopScope* scope = tnx_traj::StopScope::current();
    return scope != nullptr && scope->stopped();
}

// Warning log of one native call. It is attached to the calling thread while the object
// lives; issue() hands the recorded messages to Python on that thread.
class CallWarnings {
public:
    CallWarnings() : scope_(&log_) {}
    // Issues the messages recorded so far (then those recorded without a log): each distinct
    // message once, with the number of times it was recorded when that is more than one. A
    // second call issues nothing more, so a failure raised by a warning filter is not repeated.
    void issue() {
        tnx_traj::WarningLog all;
        all.append(log_.take());
        all.append(tnx_traj::take_unattached_warnings());
        std::vector<std::string> messages;
        for (tnx_traj::CountedWarning& warning : all.take())
            messages.push_back(warning.count > 1 ? warning.message + " (recorded " +
                                                       std::to_string(warning.count) +
                                                       " times in this call)"
                                                 : std::move(warning.message));
        issue_warnings(messages);
    }

private:
    tnx_traj::WarningLog log_;
    tnx_traj::WarningScope scope_;
};

// Wraps a native entry point. The function runs under the floating-point guard Guard with a
// warning log attached to the calling thread, as a stage of the launch reserve of the memory
// plans (kernel_stack_stage.h: it counts the kernels of a group only when the function or its
// guard declares them). Its warnings are issued on the calling thread when it ends, also when it
// ends with an exception: the warnings come first, as they were raised first. A call that a
// pending signal stopped (HostLoops of its guard) raises that error (KeyboardInterrupt) instead
// of its results, its warnings or the error that the stop made.
template <typename Guard, typename Result, typename... Arguments>
auto guarded_entry(Result (*function)(Arguments...)) {
    return [function](Arguments... arguments) -> Result {
        CallWarnings warnings;
        const tenex_stack::StageEntry stage;
        Guard guard(arguments...);
        try {
            if constexpr (std::is_void_v<Result>) {
                function(std::forward<Arguments>(arguments)...);
                if (host_call_stopped()) raise_pending_error();
                warnings.issue();
            } else {
                Result result = function(std::forward<Arguments>(arguments)...);
                if (host_call_stopped()) raise_pending_error();
                warnings.issue();
                return result;
            }
        } catch (const pybind11::error_already_set&) {
            if (!host_call_stopped()) warnings.issue();
            throw;
        } catch (...) {
            if (host_call_stopped()) raise_pending_error();
            warnings.issue();
            throw;
        }
    };
}

// Entry points of the Monocle 3 and DPT functions: HostFpuGuard on the calling thread.
template <typename Result, typename... Arguments>
auto host_fpu_guarded(Result (*function)(Arguments...)) {
    return guarded_entry<HostFpuGuard, Result, Arguments...>(function);
}

// True when every thread that a parallel region of the calling thread would use is in the
// default state of HostArithmeticScope (pseudotime_trajectory.cpp).
bool worker_threads_in_default_arithmetic();

// The device of the first argument of an entry point that is a CUDA tensor (none for a call on the host).
inline void first_cuda_device(std::optional<c10::Device>& device, const torch::Tensor& value) {
    if (!device && value.defined() && value.is_cuda()) device = value.device();
}
template <typename Value>
void first_cuda_device(std::optional<c10::Device>&, const Value&) {}
template <typename... Arguments>
std::optional<c10::Device> argument_device(const Arguments&... arguments) {
    std::optional<c10::Device> device;
    (first_cuda_device(device, arguments), ...);
    return device;
}

// True when an argument of an entry point is a CUDA tensor: the call computes on the device.
inline bool computes_on_device(const torch::Tensor& value) { return value.defined() && value.is_cuda(); }
template <typename Value>
bool computes_on_device(const Value&) {
    return false;
}
template <typename... Arguments>
bool any_argument_on_device(const Arguments&... arguments) {
    return (computes_on_device(arguments) || ... || false);
}

// Floating-point state of the threads of the thread pool for a call that computes on the host.
// A worker thread keeps the state of the thread that created it, and the parallel regions of a
// call (those of TENEX and those that the tensor library runs for large tensors) take their
// threads from one pool of the calling thread. Before the first parallel region of the call
// (prepare_worker_threads, host_worker_threads.h) the scope gives every thread of that pool the
// default state of HostArithmeticScope, and when the call ends it gives each of them its own
// state back (pseudotime_trajectory.cpp), so that no result depends on the state of a worker
// thread. A call that runs no parallel region creates no thread pool. A call with CUDA tensors,
// or from inside a parallel region, leaves the pool alone.
class WorkerArithmeticScope {
public:
    explicit WorkerArithmeticScope(bool host);
    ~WorkerArithmeticScope();
    WorkerArithmeticScope(const WorkerArithmeticScope&) = delete;
    WorkerArithmeticScope& operator=(const WorkerArithmeticScope&) = delete;
    // Gives the threads of the pool the default state (the first time only).
    void open();

private:
    int threads_ = 0;
    int opened_threads_ = 0;
    WorkerArithmeticScope* previous_ = nullptr;
};

// Floating-point state and loops of a host entry point of DPT, PAGA, the neighbor search, their
// steps and the principal graphs: HostLoops, HostFpuGuard on the calling thread and, when no
// argument is a CUDA tensor in a process that did not fork, WorkerArithmeticScope on the threads
// of the pool of OpenMP (in a child of fork() the operators of ATen run on the calling thread,
// HostLoops). The parallel loops of the call run in the state of the calling thread on every
// thread (host_loops.h).
class HostCallArithmetic {
public:
    template <typename... Arguments>
    explicit HostCallArithmetic(const Arguments&... arguments)
        : device_(argument_device(arguments...)), loops_(!any_argument_on_device(arguments...)),
          workers_(!any_argument_on_device(arguments...) && !tnx_traj::forked_child()) {}
    HostCallArithmetic(const HostCallArithmetic&) = delete;
    HostCallArithmetic& operator=(const HostCallArithmetic&) = delete;

private:
    // The device of the call for all of it (the device of its first CUDA tensor; none on the host), first of all, so
    // that no step between the guards of its stages works on the current device of the caller.
    c10::OptionalDeviceGuard device_;
    // (the stage of the entry point, kernel_stack_stage.h)
    tenex_stack::StageEntry stage_;
    // Declared before caller_: the thread count is read before a child sets one ATen thread.
    HostLoops loops_;
    // Declared before workers_: the calling thread is in the default state before the pool is set.
    HostFpuGuard caller_;
    WorkerArithmeticScope workers_;
};

template <typename Result, typename... Arguments>
auto host_call_guarded(Result (*function)(Arguments...)) {
    return guarded_entry<HostCallArithmetic, Result, Arguments...>(function);
}

// Number of values that the tensor arguments of an entry point hold.
inline int64_t argument_values(const torch::Tensor& value) {
    return value.defined() ? value.numel() : 0;
}
template <typename Value>
int64_t argument_values(const Value&) {
    return 0;
}
template <typename... Arguments>
int64_t total_argument_values(const Arguments&... arguments) {
    return (argument_values(arguments) + ... + int64_t(0));
}

// Floating-point state of a Slingshot entry point.
//
// The calling thread gets the whole default state of HostArithmeticScope. It includes the
// x87 control word, because the binary80 sums of the host run on the x87 unit where it is
// available. A caller with another rounding mode, flush-to-zero, denormals-are-zero or
// another x87 precision gets the results of the default state, and the state of the caller
// is restored when the call ends.
//
// A worker thread keeps the state of the thread that created it. The parallel regions of
// the Slingshot sources set the default state on each of their threads, but the tensor
// library runs regions of its own for large tensors and has no place to do so. A call that
// computes on the host with tensor arguments of more than at::internal::GRAIN_SIZE values in
// all (the size from which the tensor library splits an elementwise operation) therefore
// reads the state of the worker threads. When one of them is not in the default state, the
// call computes on the calling thread only, which gives the same results (they do not depend
// on the number of threads), and records a warning. A smaller call computes on the calling
// thread only without reading that state: it runs no parallel region, so it starts no thread
// pool of the host (a pool that a forked child process could not use). A call with CUDA
// tensors runs no such region of the host and reads no worker state either. In a child of
// fork() the call runs the operators of ATen on its calling thread and its loops on the host
// pool in the state of the calling thread (HostLoops, host_loops.h), and reads no worker state.
class SlingshotArithmetic {
public:
    template <typename... Arguments>
    explicit SlingshotArithmetic(const Arguments&... arguments)
        : device_(argument_device(arguments...)), loops_(!any_argument_on_device(arguments...)) {
        if (any_argument_on_device(arguments...) || tnx_traj::forked_child()) return;
#if AT_PARALLEL_OPENMP
        // (A build of the tensor library with another thread pool cannot change its thread
        // count at run time, see OneThreadScope: there every call reads the worker state.)
        if (total_argument_values(arguments...) <= at::internal::GRAIN_SIZE) {
            one_thread_.emplace();
            return;
        }
#endif
        if (worker_threads_in_default_arithmetic()) return;
        one_thread_.emplace();
        tnx_traj::record_warnings(
            {"Slingshot: a worker thread of the thread pool is not in the default floating-point "
             "state (rounding mode, flush-to-zero, denormals-are-zero or x87 precision), so this "
             "call computes on the calling thread only"});
    }
    SlingshotArithmetic(const SlingshotArithmetic&) = delete;
    SlingshotArithmetic& operator=(const SlingshotArithmetic&) = delete;

private:
    // The device of the call for all of it (the device of its first CUDA tensor; none on the host), first of all: its
    // plans query the workspaces of their device kernels and its streams before the steps set their own guards, and
    // they must not create a context on the current device of the caller or plan for its architecture.
    c10::OptionalDeviceGuard device_;
    // (the stage of an entry, kernel_stack_stage.h: the Slingshot call declares the kernels that it launches, the
    // cluster pair distances with more than one cluster and the curve projection on a device, and a diagnostic
    // entry those of the function that it runs)
    tenex_stack::StageEntry stage_;
    // Declared before calling_thread_: the thread count is read before a child sets one ATen thread.
    HostLoops loops_;
    // Declared before one_thread_: the calling thread is in the default state when the workers are read.
    tnx_traj::HostArithmeticScope calling_thread_;
    std::optional<tnx_pt::OneThreadScope> one_thread_;
};

// Entry points of the Slingshot functions.
template <typename Result, typename... Arguments>
auto host_arithmetic_guarded(Result (*function)(Arguments...)) {
    return guarded_entry<SlingshotArithmetic, Result, Arguments...>(function);
}

inline const char* status_name(tnx_traj::Status status) {
    switch (status) {
        case tnx_traj::Status::ok: return "ok";
        case tnx_traj::Status::invalid_argument: return "invalid argument";
        case tnx_traj::Status::unsupported: return "unsupported input";
        case tnx_traj::Status::tie_conflict: return "tie conflict";
        case tnx_traj::Status::reference_error: return "reference error";
        case tnx_traj::Status::numerical_failure: return "numerical failure";
        case tnx_traj::Status::cuda_error: return "CUDA error";
        case tnx_traj::Status::internal_error: return "internal error";
        case tnx_traj::Status::instruction_set_unavailable: return "instruction set unavailable";
        case tnx_traj::Status::out_of_memory: return "out of device memory";
    }
    return "unknown status";
}

// Records the warnings of a native step, in order, for the entry point of the running
// call, which issues them as Python UserWarning when the call ends. No Python function is
// called and the interpreter lock is not taken here on a thread that has a warning log or
// runs inside a parallel region. Only a binding that has no entry-point wrapper reaches the
// last line: there the caller is the thread that entered from Python, outside every
// parallel region, and the warnings are issued at once.
inline void emit_warnings(const tnx_traj::Diagnostics& diagnostics) {
    if (diagnostics.warnings.empty()) return;
    if (tnx_traj::warning_log_attached() || inside_parallel_region()) {
        tnx_traj::record_warnings(diagnostics.warnings);
        return;
    }
    issue_warnings(diagnostics.warnings);
}

// Raises a RuntimeError for every status other than ok. For a reference error the
// message of the native module is raised as it is; other statuses name the step and the
// status.
inline void check(tnx_traj::Status status, const tnx_traj::Diagnostics& diagnostics,
                  const char* step, int device = -1) {
    if (status == tnx_traj::Status::ok) return;
    if (status == tnx_traj::Status::reference_error && !diagnostics.message.empty())
        TORCH_CHECK(false, diagnostics.message);
    std::string text = std::string(step) + ": " + status_name(status);
#if defined(TENEX_WITH_CUDA) && defined(TNX_TRAJ_WITH_CUDA)
    // (the GPU of the call, which the out-of-memory retry of the Python stages lowers the plans of: tenex._memory_plan;
    // `device` when the caller names it, else the current device of PyTorch: c10::cuda::current_device, which a guard
    // that restored a device without a context leaves as PyTorch sees it, unlike the device of the CUDA runtime)
    if (status == tnx_traj::Status::out_of_memory) {
        if (device < 0) device = int(c10::cuda::current_device());
        if (device >= 0) text += " on GPU " + std::to_string(device);
    }
#endif
    if (!diagnostics.message.empty()) text += " (" + diagnostics.message + ")";
    // A workspace that the device could not hold is an out-of-memory error (torch.OutOfMemoryError).
    TORCH_CHECK_WITH(OutOfMemoryError, status != tnx_traj::Status::out_of_memory, text);
    TORCH_CHECK(false, text);
}

// Warnings first (they precede the error in the reference as well), then the status.
inline void finish(tnx_traj::Status status, const tnx_traj::Diagnostics& diagnostics,
                   const char* step) {
    emit_warnings(diagnostics);
    check(status, diagnostics, step);
}

// Weighted column means of a host matrix (rows x cols) through the native module (rows
// with a non-zero or NaN weight, binary80 sums). A negative weight is an error
// (-0 and NaN are accepted); the bridge checks this before the native call.
inline torch::Tensor weighted_column_means(const torch::Tensor& m, const torch::Tensor& w) {
    TORCH_CHECK(m.dim() == 2 && w.dim() == 1 && w.numel() == m.size(0),
                "weighted column means need a matrix and one weight per row");
    torch::Tensor values = m.to(torch::kCPU, torch::kFloat64).contiguous();
    torch::Tensor weights = w.to(torch::kCPU, torch::kFloat64).contiguous();
    const double* weight_values = weights.data_ptr<double>();
    for (int64_t row = 0; row < weights.numel(); ++row)
        TORCH_CHECK(!(weight_values[row] < 0.0),
                    "weighted column means: weights must not be negative (-0 and NaN are accepted)");
    torch::Tensor out = torch::empty({values.size(1)}, values.options());
    const tnx_traj::HostArithmeticScope arithmetic;
    tnx_traj::curve::weighted_column_means_host(
        values.data_ptr<double>(), values.size(0), values.size(1), weight_values,
        out.data_ptr<double>());
    return out.to(m.device());
}

#if defined(TENEX_WITH_CUDA) && defined(TNX_TRAJ_WITH_CUDA)
// Device memory for the native CUDA functions from the PyTorch caching allocator.
// No exception may cross the module interface: a failed allocation returns nullptr,
// which the native function reports through its status.
inline void* caching_allocate(size_t bytes, cudaStream_t stream, void*) {
    if (bytes == 0) bytes = 1;
    try {
        return c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(bytes, stream);
    } catch (...) {
        return nullptr;
    }
}

inline void caching_release(void* pointer, cudaStream_t, void*) {
    if (pointer != nullptr) c10::cuda::CUDACachingAllocator::raw_delete(pointer);
}

// Page-locked host memory for the host steps of the native CUDA functions, from the PyTorch
// caching host allocator. The block holds a pointer to its owner (the DataPtr that returns it
// to the cache) in its first 64 bytes. On release an event is recorded on the stream, so the
// cache reuses the block only after the copies enqueued so far have completed.
inline void* pinned_allocate(size_t bytes, void*) {
    try {
        constexpr size_t header = 64;
        auto* owner = new at::DataPtr(at::getHostAllocator(at::kCUDA)->allocate(bytes + header));
        char* base = static_cast<char*>(owner->get());
        if (base == nullptr) {
            delete owner;
            return nullptr;
        }
        *reinterpret_cast<at::DataPtr**>(base) = owner;
        return base + header;
    } catch (...) {
        return nullptr;
    }
}

inline void pinned_release(void* pointer, cudaStream_t stream, void*) {
    if (pointer == nullptr) return;
    at::DataPtr* owner = *reinterpret_cast<at::DataPtr**>(static_cast<char*>(pointer) - 64);
    try {
        const c10::cuda::CUDAStream cuda_stream =
            c10::cuda::getStreamFromExternal(stream, c10::cuda::current_device());
        if (!at::getHostAllocator(at::kCUDA)->record_event(owner->get(), owner->get_context(),
                                                          cuda_stream.unwrap()))
            cudaStreamSynchronize(stream);
    } catch (...) {
        cudaStreamSynchronize(stream);
    }
    delete owner;
}

inline tnx_traj::DeviceAllocator device_allocator() {
    return tnx_traj::DeviceAllocator{&caching_allocate, &caching_release, nullptr,
                                     &pinned_allocate, &pinned_release};
}

inline cudaStream_t current_stream(const torch::Tensor& like) {
    return c10::cuda::getCurrentCUDAStream(like.device().index()).stream();
}
#endif

}  // namespace bridge
}  // namespace tnx_pt
