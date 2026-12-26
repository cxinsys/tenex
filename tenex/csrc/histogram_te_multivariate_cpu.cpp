// Multivariate histogram transfer entropy (mHTE) on the CPU: the steps of the CUDA path (histogram_te_multivariate.cuh)
// in C++ on the threads of PyTorch, with the values of the CUDA path bit for bit:
//   - the standardized series and the changes are the correctly rounded doubles of their exact values
//     (histogram_te_canonical.h), as on the device;
//   - the PCA covariance of each block of sampled rows and the cross products of the regression are the exact sums of
//     the products of the same 63-bit integers (128-bit products here, int8 digit products there), rounded once;
//   - the PC columns of the design are the exact order sums of the digit products of the CUDA path, added in its order;
//   - the column sums of the PCA, its eigensolver (histogram_te_eigen_host.h), the offsets of the PCs, the target
//     moments, the design factor, the border of each target and the summaries of each row are the same IEEE operations
//     in the same order (fused multiply-adds where the device has them), without contraction elsewhere (-ffp-contract=off,
//     /fp:strict on Windows).
// Each thread computes whole values (a pair of columns, a target, a series), so the values do not depend on the
// number of threads.
#include "torch_bindings.h"
#ifdef TENEX_APPLE_NETWORK
#include "apple_device.h"
#endif
#include "test_hooks.h"
#include <torch/version.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <signal.h>
#if !defined(_WIN32)
#if !defined(NSIG)
#define NSIG 65
#endif
#endif

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "histogram_te_canonical.h"
#include "histogram_te_eigen_host.h"
#include "histogram_te_multivariate_pca_host.h"
#include "histogram_te_multivariate_common.h"
#include "histogram_te_multivariate_zero.h"
#include "histogram_te_host_fpu.h"
#include "gaussian_te_multivariate_p_values.h"
#include "gaussian_te_multivariate_host.h"

namespace {

namespace hte = histogram_te;

// The signals of Python (Ctrl-C). The call runs without the GIL, so a signal would otherwise wait for its end. Python
// runs its signal handlers on the main thread only, so a call made on the main thread opens an InterruptScope
// (histogram_te::parallel_for polls it between pieces of every parallel loop, and the passes between batches of
// cells). A poll reads an atomic flag that a C handler sets: the call puts that handler (sigaction) in front of the
// action of every signal that has a Python handler, when that action is the C handler of Python itself (whose address
// the caller finds: python_handler; signal.signal() installs it again, and it calls no action before it) or when the
// signal was never chained before (a library handler in place before the first call, which chains to Python's). It is
// never put in front of another handler that came after it, which may call it as the action before itself (a library,
// or faulthandler.register(chain=True)): two handlers calling each other would loop, and the handler of Python would
// fall out of the chain. The handler calls the action before it first (by its flags), then sets the flag, so a poll
// that sees the flag finds the signal of Python already tripped; a handler that calls it back for the same signal
// re-enters it and returns at once (a flag for each signal, so another signal that arrives meanwhile still runs its
// chain). Only when the flag is set does the calling thread take the GIL and run PyErr_CheckSignals; a pending
// KeyboardInterrupt (or the error of another signal handler) then ends the call. Unrelated Python threads that hold
// the GIL never delay a poll. When a signal with a Python handler has another handler in front that the call cannot
// go in front of, or when a handler replaces ours during the call (faulthandler.register(chain=True) installs itself
// again after each signal it chains), the flag no longer sees that signal: the call then takes the GIL at every poll
// and runs PyErr_CheckSignals (g_poll_with_gil), so each signal still runs its Python handler during the call.
std::atomic<int> g_signal_seen{0};
// the state of the call on the main thread (set by chain_python_signals, read by its polls): the signals whose action
// is ours, and whether every poll takes the GIL
std::vector<int> g_watched;
bool g_poll_with_gil = false;
std::chrono::steady_clock::time_point g_next_gil_poll{};    // the next poll that takes the GIL (python_signal_pending)
// the next poll that takes the GIL for a trip of the flag of Python that no C handler saw (_thread.interrupt_main(),
// PyErr_SetInterrupt, a signal that came before the handler of the call was in place): once a second at most, and at
// most once in ten times the last wait for the GIL (python_signal_pending)
std::chrono::steady_clock::time_point g_next_flag_poll{};
constexpr std::chrono::seconds kFlagPollInterval{1};
// the signals whose handler runs on this thread now, one bit for each (initial-exec TLS, safe in a signal handler; it
// takes 16 bytes of the static TLS that glibc keeps for modules loaded later)
#if defined(__GNUC__) && !defined(_WIN32)
__thread uint64_t t_in_signal[2] __attribute__((tls_model("initial-exec"))) = {0, 0};
#else
thread_local uint64_t t_in_signal[2] = {0, 0};
#endif
inline bool enter_signal(int sig) {
    const uint64_t bit = uint64_t(1) << (sig % 64);
    uint64_t& word = t_in_signal[(sig / 64) & 1];
    if (word & bit) return false;
    word |= bit;
    return true;
}
inline void leave_signal(int sig) { t_in_signal[(sig / 64) & 1] &= ~(uint64_t(1) << (sig % 64)); }

#if defined(_WIN32)
// Whether `address` (a C signal handler) lies in the module of Python (Windows: no handler of faulthandler can chain
// on SIGINT there, so the module identifies the handler of Python).
bool in_python_module(const void* address) {
    HMODULE handler_module = nullptr, python_module = nullptr;
    const DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExA(flags, reinterpret_cast<LPCSTR>(address), &handler_module)) return false;
    if (!GetModuleHandleExA(flags, reinterpret_cast<LPCSTR>(&PyErr_CheckSignals), &python_module)) return false;
    return handler_module == python_module;
}
void (*g_previous_sigint)(int) = nullptr;
bool g_chained_sigint = false;
void signal_seen(int sig) {
    if (!enter_signal(sig)) return;                // re-entered through a handler that chains back to this one
    void (*previous)(int) = g_previous_sigint;
    if (previous != nullptr && previous != SIG_IGN && previous != SIG_DFL && previous != signal_seen) previous(sig);
    g_signal_seen.store(1, std::memory_order_release);
    std::signal(SIGINT, signal_seen);              // the runtime resets the action before it calls a handler
    leave_signal(sig);
}
void chain_python_signals(int64_t, const std::vector<int>&) {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    g_poll_with_gil = false;
    g_next_gil_poll = {};
    g_next_flag_poll = std::chrono::steady_clock::now() + kFlagPollInterval;
    void (*current)(int) = std::signal(SIGINT, signal_seen);
    if (current == SIG_ERR) {
        g_poll_with_gil = true;
        return;
    }
    if (current == signal_seen) return;
    const bool python = current != SIG_DFL && current != SIG_IGN &&
                        in_python_module(reinterpret_cast<const void*>(current));
    if (current == SIG_DFL || current == SIG_IGN || (!python && g_chained_sigint)) {
        (void)std::signal(SIGINT, current);         // the action stays as it was
        g_poll_with_gil = current != SIG_DFL && current != SIG_IGN;
        return;
    }
    g_previous_sigint = current;
    g_chained_sigint = true;
}
int64_t signal_handler_address(int) { return -1; }
bool actions_still_ours() { return true; }         // the action of SIGINT cannot be read without setting it
#else
struct sigaction g_previous[NSIG];
bool g_chained[NSIG];                              // the handler was put in place for the signal before
void signal_seen(int sig, siginfo_t* info, void* context) {
    if (!enter_signal(sig)) return;                // re-entered through a handler that chains back to this one
    const struct sigaction& previous = g_previous[sig];
    if (previous.sa_flags & SA_SIGINFO) {
        if (previous.sa_sigaction != nullptr && previous.sa_sigaction != signal_seen)
            previous.sa_sigaction(sig, info, context);
    } else if (previous.sa_handler != SIG_IGN && previous.sa_handler != SIG_DFL && previous.sa_handler != nullptr) {
        previous.sa_handler(sig);
    }
    g_signal_seen.store(1, std::memory_order_release);
    leave_signal(sig);
}
// the address of the handler that the action of `sig` holds (0 for the default action, -1 for ignoring or on error)
int64_t signal_handler_address(int sig) {
    struct sigaction current;
    if (sig <= 0 || sig >= NSIG || sigaction(sig, nullptr, &current) != 0) return -1;
    if (current.sa_flags & SA_SIGINFO) return int64_t(reinterpret_cast<uintptr_t>(current.sa_sigaction));
    if (current.sa_handler == SIG_DFL) return 0;
    if (current.sa_handler == SIG_IGN) return -1;
    return int64_t(reinterpret_cast<uintptr_t>(current.sa_handler));
}
// checked at every call, since signal.signal() installs the handler of Python again; `signals` are those with a
// Python handler, `python_handler` the address of the C handler of Python (0 when the caller could not find it)
void chain_python_signals(int64_t python_handler, const std::vector<int>& signals) {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    g_watched.clear();
    g_poll_with_gil = false;
    g_next_gil_poll = {};
    g_next_flag_poll = std::chrono::steady_clock::now() + kFlagPollInterval;
    for (const int sig : signals) {
        if (sig <= 0 || sig >= NSIG || sig == SIGKILL || sig == SIGSTOP) continue;
        struct sigaction current;
        if (sigaction(sig, nullptr, &current) != 0) continue;
        const bool info = (current.sa_flags & SA_SIGINFO) != 0;
        if (info && current.sa_sigaction == signal_seen) {
            g_watched.push_back(sig);
            continue;
        }
        if (info ? current.sa_sigaction == nullptr
                 : current.sa_handler == SIG_DFL || current.sa_handler == SIG_IGN || current.sa_handler == nullptr)
            continue;
        const uintptr_t handler = info ? reinterpret_cast<uintptr_t>(current.sa_sigaction)
                                       : reinterpret_cast<uintptr_t>(current.sa_handler);
        const bool python = python_handler != 0 && !info && handler == uintptr_t(python_handler);
        if (!python && g_chained[sig]) {           // a handler that came after ours may call ours
            g_poll_with_gil = true;
            continue;
        }
        g_previous[sig] = current;
        struct sigaction ours = current;
        ours.sa_flags = current.sa_flags | SA_SIGINFO;
        ours.sa_sigaction = signal_seen;
        if (sigaction(sig, &ours, nullptr) == 0) {
            g_chained[sig] = true;
            g_watched.push_back(sig);
        } else {
            g_poll_with_gil = true;
        }
    }
}
// whether every signal that the call chained still holds ours (another handler may have replaced it meanwhile)
bool actions_still_ours() {
    for (const int sig : g_watched) {
        struct sigaction current;
        if (sigaction(sig, nullptr, &current) != 0) return false;
        if (!(current.sa_flags & SA_SIGINFO) || current.sa_sigaction != signal_seen) return false;
    }
    return true;
}
#endif
// In the state where every poll takes the GIL, a Python thread that keeps the GIL in one long C call (a sort, a regex)
// makes each poll wait for the end of that call. The call then takes the GIL at most once in an interval of ten times
// its last wait for it (50 ms to 10 s), so those waits take at most about a tenth of the call (the other threads of a
// loop go on with its chunks meanwhile), and a signal runs its handler within one interval. A signal that our handler
// saw is checked at the next poll. A trip of the flag of Python that no C handler saw (_thread.interrupt_main(), as
// notebook kernels, IDEs and timeout helpers interrupt the main thread) is checked by a poll that takes the GIL once
// a second (g_next_flag_poll), or once in ten times the last wait for it when that is longer, so it stops the call
// within about a second, as a signal does.
bool python_signal_pending() {
    if (!g_poll_with_gil && !actions_still_ours()) g_poll_with_gil = true;
    const bool seen = g_signal_seen.load(std::memory_order_acquire) != 0;
    const auto now = std::chrono::steady_clock::now();
    if (!seen && now < g_next_flag_poll && (!g_poll_with_gil || now < g_next_gil_poll)) return false;
    const auto asked = now;
    pybind11::gil_scoped_acquire gil;
    const auto got = std::chrono::steady_clock::now();
    const auto waited = 10 * (got - asked);
    if (g_poll_with_gil)
        g_next_gil_poll = got + std::clamp<std::chrono::steady_clock::duration>(
            waited, std::chrono::milliseconds(50), std::chrono::seconds(10));
    g_next_flag_poll = got + std::clamp<std::chrono::steady_clock::duration>(waited, kFlagPollInterval,
                                                                             std::chrono::seconds(10));
    g_signal_seen.store(0, std::memory_order_relaxed);
    return PyErr_CheckSignals() != 0;
}
void raise_python_error() {
    pybind11::gil_scoped_acquire gil;
    throw pybind11::error_already_set();
}
void check_signals() {
    if (hte::InterruptScope* scope = hte::InterruptScope::current()) scope->check();
}
namespace hcan = histogram_te::canonical;

// The count types: the unsigned 16- and 32-bit types exist from PyTorch 2.3 (the macOS x86-64 wheels build with 2.2).
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 3)
#define HTE_DISPATCH_COUNTS(type, name, ...) \
    AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, type, name, __VA_ARGS__)
#else
#define HTE_DISPATCH_COUNTS(type, name, ...) AT_DISPATCH_ALL_TYPES(type, name, __VA_ARGS__)
#endif

constexpr int64_t kChunkRows = 4096;      // rows of a chunk of the target moments and of a PCA block

// The end of a stage: glibc keeps freed blocks of the heap for later allocations (with its dynamic mmap threshold,
// large blocks too), so the pages of a stage that ended would stay resident next to the blocks of the next stage.
// malloc_trim gives the free pages back, and the resident memory follows the stages of the plan.
inline void release_stage() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

// one series of a cell for the canonical standardization: its values and their fixed-point log1p values
struct HostSeries {
    const double* x;
    const hcan::Fix* logs;
    double value(int t) const { return x[t]; }
    int64_t key(int t) const { return hcan::double_key(x[t]); }
    hcan::Fix fixed_log(int t) const { return logs[t]; }
};

// ---------------------------------------------------------------- fused multiply-adds
// The fused multiply-add of the device: the hardware instruction where the host has it (selected at run time), else
// the correctly rounded std::fma; both give the same bits.
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define HTE_FMA_TARGET __attribute__((target("avx2,fma")))
inline bool host_has_fma() {
    static const bool value = __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2");
    return value;
}
#else
#define HTE_FMA_TARGET
inline bool host_has_fma() { return false; }
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define HTE_ALWAYS_INLINE __forceinline
#else
#define HTE_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

// e[0 .. width) = sum of row[c] * coefficients[c stride + 0 .. width) for c in [0, p) in order, each a fused
// multiply-add (the chain of each column does not depend on the other columns of the call)
template <typename Fma>
HTE_ALWAYS_INLINE void chains(const double* row, const double* coefficients, int p, int width, int64_t stride,
                              double* e, Fma fma_op) {
    for (int i = 0; i < width; ++i) e[i] = 0.0;
    for (int c = 0; c < p; ++c) {
        const double dc = row[c];
        const double* w = coefficients + int64_t(c) * stride;
        for (int i = 0; i < width; ++i) e[i] = fma_op(dc, w[i], e[i]);
    }
}
struct SoftFma {
    double operator()(double a, double b, double c) const { return std::fma(a, b, c); }
};
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
struct HardFma {
    HTE_ALWAYS_INLINE double operator()(double a, double b, double c) const {
        return __builtin_fma(a, b, c);
    }
};
HTE_FMA_TARGET void chains_hardware(const double* row, const double* coefficients, int p, int width, int64_t stride,
                                    double* e) {
    chains(row, coefficients, p, width, stride, e, HardFma{});
}
#endif
inline void row_chains(const double* row, const double* coefficients, int p, int width, int64_t stride, double* e) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (host_has_fma()) {
        chains_hardware(row, coefficients, p, width, stride, e);
        return;
    }
#endif
    chains(row, coefficients, p, width, stride, e, SoftFma{});
}
// ---------------------------------------------------------------- PC projection (the digits of the CUDA path)
// The PC columns of the design as multivariate_int8_design_pcs of the CUDA path: the standardized value z of a row and
// the axis value a are rounded to m = rint(x 2^(63 - e)) with the scale of each (fixed by the shape) and cut into 9
// signed digits of 7 bits; the products of every digit pair over the genes of a section (8,192 genes) are summed
// exactly by order d = s + u, the orders are added in float64 from the smallest (d = 16) up, each as
// sum 2^(-7 (d + 2)), the sections are scaled by 2^(e_z + e_a) and added in their order, and the offset of the axis is
// subtracted.
constexpr int kSlices = 9;
constexpr int kProjectionSection = 8192;
// the 9 digits of x 2^(63 - e) rounded (digit u at digits[u stride], the most significant first)
inline void value_digits(double x, double scale, int16_t* digits, int64_t stride) {
    const long long m = std::llrint(x * scale);
    const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m) : static_cast<unsigned long long>(m);
    for (int u = 0; u < kSlices; ++u) {
        const int digit = int((a >> (7 * (kSlices - 1 - u))) & 127ull);
        digits[u * stride] = int16_t(m < 0 ? -digit : digit);
    }
}
// the exact sum of the products of two digit vectors (at most kProjectionSection: below 2^27)
inline int32_t digit_dot_portable(const int16_t* a, const int16_t* b, int n) {
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += int32_t(a[i]) * int32_t(b[i]);
    return sum;
}
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2"))) int32_t digit_dot_avx2(const int16_t* a, const int16_t* b, int n) {
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += int32_t(a[i]) * int32_t(b[i]);
    return sum;
}
inline bool host_has_avx2() {
    static const bool value = __builtin_cpu_supports("avx2");
    return value;
}
#endif
inline int32_t digit_dot(const int16_t* a, const int16_t* b, int n) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (host_has_avx2()) return digit_dot_avx2(a, b, n);
#endif
    return digit_dot_portable(a, b, n);
}
// the PC columns of one row from the digits of its values (row: kSlices planes of genes) and of the axes
// (axis_digits: plane u of axis p at (p kSlices + u) genes)
inline void project_row(const int16_t* row, const int16_t* axis_digits, const double* offset, int genes, int n_pc,
                        int e_rows, int e_axes, double* out) {
    for (int p = 0; p < n_pc; ++p) {
        double result = 0.0;
        for (int g0 = 0; g0 < genes; g0 += kProjectionSection) {
            const int width = std::min(genes, g0 + kProjectionSection) - g0;
            int64_t orders[2 * kSlices - 1] = {};
            for (int s = 0; s < kSlices; ++s)
                for (int u = 0; u < kSlices; ++u)
                    orders[s + u] += digit_dot(row + int64_t(s) * genes + g0,
                                               axis_digits + (int64_t(p) * kSlices + u) * genes + g0, width);
            double section = 0.0;
            for (int d = 2 * kSlices - 2; d >= 0; --d) section += std::ldexp(double(orders[d]), -7 * (d + 2));
            result += std::ldexp(section, e_rows + e_axes);
        }
        out[p] = result - offset[p];
    }
}

// the exact sums of products of 63-bit integers (ExactSum, wide_add, scaled): histogram_te_multivariate_pca_host.h
using hte::ExactSum;
using hte::scaled;
using hte::wide_add;

// The cut of every quantile level of `m` values (sorted in place), as hte::quantile_value.
void cuts_of(double* values, int64_t m, int nb, double* cuts) {
    std::sort(values, values + m);
    for (int level = 1; level < nb; ++level) {
        int64_t lo, hi;
        double gamma;
        hte::quantile_position(m, level, nb, lo, hi, gamma);
        cuts[level - 1] = hte::quantile_value(values[lo], values[hi], gamma);
    }
}

std::tuple<torch::Tensor, std::vector<int64_t>> multivariate_histogram(
        const torch::Tensor& counts, const std::vector<int>& sources, int tau, int burn, double half_life, int n_pc,
        const torch::Tensor& pca_rows_tensor, const torch::Tensor& level_rows_tensor,
        const torch::Tensor& change_rows_tensor, const torch::Tensor& summary_rows_tensor, int nb, bool change,
        bool summaries, bool output_float64, int batch_cells, int batch_targets, bool interruptible,
        int64_t python_handler, const std::vector<int>& python_signals,
        const pybind11::object& count_states) {
    const bool staged = !count_states.is_none();
    const hte::HostFpuScope fpu;          // IEEE round to nearest without flush to zero on this thread
    // the signals of Python on the main thread (interruptible), else none (they never run on other threads)
    if (interruptible) chain_python_signals(python_handler, python_signals);
    std::optional<hte::InterruptScope> interrupt;
    if (interruptible) interrupt.emplace(python_signal_pending, raise_python_error);
    for (const torch::Tensor* t : {&pca_rows_tensor, &level_rows_tensor, &change_rows_tensor, &summary_rows_tensor})
        TORCH_CHECK(t->device().is_cpu() && t->scalar_type() == torch::kInt64 && t->dim() == 1 && t->is_contiguous(),
                    "sample rows must be contiguous CPU int64 vectors");
    TORCH_CHECK(counts.dim() == 3 && counts.is_contiguous() && (counts.device().is_cpu() || counts.is_cuda()),
                "counts must be a contiguous cells x time x genes CPU or CUDA tensor");
    TORCH_CHECK(counts.size(0) > 0 && counts.size(0) <= INT32_MAX && counts.size(1) <= INT32_MAX &&
                    counts.size(2) > 0 && counts.size(2) <= INT32_MAX / 3, "invalid count series dimensions");
    const int cells = counts.size(0), steps = counts.size(1), genes = counts.size(2);
    TORCH_CHECK(tau > 0 && tau < steps && burn >= 0 && burn < steps - tau,
                "tau and burn_in must leave at least one valid lagged row in each cell");
    TORCH_CHECK(nb >= 2 && nb <= 4, "num_bins must be 2, 3 or 4");
    TORCH_CHECK(!sources.empty() && n_pc >= 0 && n_pc <= genes && int64_t(sources.size()) + n_pc + 2 <= 65535,
                "invalid number of TFs or principal components");
    TORCH_CHECK(summaries || n_pc == 0, "the pairwise conditioning takes no principal components");
    TORCH_CHECK_VALUE(std::isfinite(half_life) && half_life >= 0.0, "half_life must be finite and nonnegative");
    TORCH_CHECK(batch_cells >= 0 && batch_targets >= 0, "batch_cells and batch_targets must be nonnegative");
    const int k = sources.size(), q = k + n_pc + 1, p = q + 1, usable = steps - tau - burn;
    const int64_t total_rows = int64_t(cells) * usable;
    TORCH_CHECK(!summaries || total_rows > p, "too few lagged rows for the requested predictors");
    std::vector<int> source_of_gene(genes, -1);
    for (int i = 0; i < k; ++i) {
        const int64_t gene = sources[i];
        TORCH_CHECK(gene >= 0 && gene < genes && source_of_gene[gene] < 0, "sources must be distinct valid gene indices");
        source_of_gene[gene] = i;
    }
    auto rows_of = [](const torch::Tensor& t) {
        return std::vector<int64_t>(t.data_ptr<int64_t>(), t.data_ptr<int64_t>() + t.numel());
    };
    const std::vector<int64_t> pca_rows = rows_of(pca_rows_tensor), level_rows = rows_of(level_rows_tensor);
    const std::vector<int64_t> change_lagged = rows_of(change_rows_tensor), summary_lagged = rows_of(summary_rows_tensor);
    auto check_rows = [](const std::vector<int64_t>& rows, int64_t limit, const char* what) {
        TORCH_CHECK(rows.empty() || (rows.front() >= 0 && rows.back() < limit && std::is_sorted(rows.begin(), rows.end()) &&
                                     std::adjacent_find(rows.begin(), rows.end()) == rows.end()),
                    what, " sample rows must be distinct, sorted and in range");
    };
    check_rows(pca_rows, int64_t(cells) * steps, "PCA");
    check_rows(level_rows, int64_t(cells) * steps, "level");
    check_rows(change_lagged, total_rows, "change");
    check_rows(summary_lagged, total_rows, "summary");
    TORCH_CHECK(n_pc == 0 ? pca_rows.empty() : pca_rows.size() > size_t(n_pc),
                "PCA sample rows: more rows than components, and none without components");
    TORCH_CHECK(!level_rows.empty(), "the level sample needs at least one row");
    TORCH_CHECK(!change || !change_lagged.empty(), "the change sample needs at least one row");
    TORCH_CHECK(!summaries || !summary_lagged.empty(), "the summary sample needs at least one row");
    auto series_rows = [&](const std::vector<int64_t>& lagged) {
        std::vector<int64_t> out(lagged.size());
        for (size_t j = 0; j < lagged.size(); ++j) out[j] = (lagged[j] / usable) * steps + burn + lagged[j] % usable;
        return out;
    };
    const std::vector<int64_t> change_rows = series_rows(change_lagged), summary_rows = series_rows(summary_lagged);
    const bool own_cuts_needed = !summaries || !change;
    const int64_t level_count = level_rows.size(), change_count = change ? change_rows.size() : 0;
    const int64_t m = summaries ? int64_t(summary_rows.size()) : 0;
    const int states = summaries ? nb * nb * nb * nb : nb * nb * nb;
    const int n_conditions = summaries ? nb * nb : nb;
    const int64_t pca_count = n_pc > 0 ? int64_t(pca_rows.size()) : 0;
    const int64_t pca_block = n_pc > 0 ? std::min<int64_t>(kChunkRows, pca_count) : 0;

    // ------------------------------------------------------------------ the plan (host memory)
    // The chunks of the target moments: chunk_cells cells (at least kChunkRows rows) of all rows of the call.
    const int64_t chunk_cells = std::max<int64_t>(1, (kChunkRows + usable - 1) / usable);
    const int64_t chunk_rows = chunk_cells * usable;
    const size_t d = sizeof(double);
    const size_t cell_values = size_t(steps) * genes, cell_activity = half_life > 0.0 ? size_t(steps) * k : 0;
    const size_t series_cell = (cell_values * (change ? 2 : 1) + 2 * cell_activity) * d;
    // CUDA counts (a call that the device handed to the host) are read a pass of cells at a time into a host copy
    const size_t staging_cell = counts.is_cuda() ? cell_values * size_t(counts.element_size()) : 0;
    // the whole call: the output, the cuts, the axes and their digits, the design rows of the summary sample, the
    // tables, the target moments, and the temporaries of every thread (a series and its logs, the digits of a row, a
    // design row and its chains, the two accumulators of the exact summaries, and the filter values of the sample of
    // a pair with the candidates of its order statistics: 5 m values)
    const size_t threads = size_t(std::max(1, at::get_num_threads()));
    const size_t common = size_t(k) * genes * d + (size_t(k) + 2 * size_t(genes)) * (nb - 1) * d +
                          size_t(n_pc) * genes * (d + 9 * sizeof(int16_t)) +
                          size_t(hcan::kTableSize) * (sizeof(hcan::Fix) + sizeof(int)) +
                          (summaries ? 3 * size_t(genes) * d : 0) +
                          threads * (size_t(steps) * (d + sizeof(hcan::Fix)) + 9 * size_t(genes) * sizeof(int16_t) +
                                     (size_t(p) + 2 * size_t(k) + 1) * d + 2 * sizeof(hte::ExactAcc) +
                                     (summaries ? 5 * size_t(m) * d : 0)) +
                          // the zero test: the inverse of the design Gram for each filter prime, the Gauss-Jordan
                          // buffers that one target at a time uses (2 p^2), and for every thread the vectors of one
                          // target (X and the products of the fast path: about 4 q + kMostRemoved q)
                          (summaries ? (size_t(hte::zero::kFilterPrimes) * q * q + 2 * size_t(p) * p +
                                        threads * (4 + size_t(hte::zero::kMostRemoved)) * size_t(q)) * d +
                                       // and the exact relations of the flags, one on each thread (with q + k of
                                       // the design)
                                       threads * hte::zero::relation_bytes(q) + size_t(q) + k : 0);
    const size_t pca_part = n_pc > 0 ? (2 * size_t(genes) * genes + size_t(kChunkRows) * genes * 2 + 16 * size_t(genes) +
                                        6 * size_t(n_pc) * genes) * d : 0;
    const int64_t cut_rows = std::max(level_count, change_count);
    // a block of t targets and a tile of s sources: for each target its vectors of the design factor (O(q)), beta, the
    // flags, its slot and factor, the masks of the exact zeros and the current values of the sample; for each pair of
    // the tile the coefficients of xhat and of yhat (the decided ones of yhat), the two error bounds of the
    // filter, the filter values of the sample and their cuts, the flags and the counts. The TF axis splits into tiles, and the design factor (q^2) is shared by every target.
    const size_t per_target = summaries ?
        (size_t(hte::target_doubles(q)) + size_t(p) + size_t(m)) * d + (size_t(p) + 2) * sizeof(int) + size_t(k) :
        size_t(k);
    // (with the zero test of a pair while its target runs: the states and counts of its tests, 10 p bytes, its
    // support and its decision, at most kMostListed columns and two masks of p bits)
    const size_t zero_pair = sizeof(hte::zero::Decision) + sizeof(hte::zero::SourceSupport) +
                             (size_t(hte::zero::kMostListed) + hte::zero::kMostSupport) * (sizeof(int) + d) +
                             10 * size_t(p) + 2 * ((size_t(p) + 7) / 8);
    const size_t per_pair = (summaries ? (2 * size_t(p) + 2 + 2 * size_t(m) + 2 * size_t(nb - 1)) * d + 1 +
                                             zero_pair
                                       : 1) +
                            size_t(states) * 8;
    // (and the factor without its own column of each target that is a TF, at most min(t, k) of a block)
    auto target_part = [&](int64_t t, int64_t s) {
        return size_t(t) * (per_target + size_t(s) * per_pair) +
               (summaries ? size_t(std::min<int64_t>(t, k)) * size_t(hte::design_doubles(q)) * d : 0); };
    // The products of a chunk of product_targets targets (the Gram matrix and the cross products of the current and
    // future values of the targets of the chunk) stay until its last target block. The regression of a pass: the
    // design, the exact sums of a block of product_columns columns and the integers of product_rows rows of the
    // design and the block (each axis splits: a block is one pass over the cells).
    int64_t product_targets = genes, product_columns = 1, product_rows = 1;
    // (with their exact integers for the zero test: 24 bytes each, and the exact target moments)
    const size_t wide_bytes = sizeof(hte::Wide);
    auto products_bytes = [&]() -> size_t {
        return summaries ? (size_t(q) * q + 2 * size_t(product_targets) * q) * (d + wide_bytes) +
                           2 * size_t(genes) * wide_bytes +
                           // the design factor for the call (L, M, the diagonal) and L^-1 while it is formed
                           (size_t(hte::design_doubles(q)) + 3 * size_t(q)) * d + size_t(q) * sizeof(int) + size_t(k)
                         : 0; };
    // the design rows [TFs, PCs, 1] of all cells when they are kept (design_cache bytes; else those of a pass)
    size_t design_cache = 0;
    auto regression_bytes = [&](int64_t pass_cells, int64_t rows, int64_t width) -> size_t {
        if (!summaries) return 0;
        return (design_cache ? 0 : size_t(pass_cells) * usable * q * d) + size_t(width) * q * sizeof(ExactSum) +
               (size_t(q) + size_t(width)) * size_t(rows) * sizeof(int64_t) +
               (size_t(q) + 2 * size_t(product_targets)) * sizeof(int) + 3 * size_t(genes) * d;
    };
    auto need = [&](bool resident, int64_t pass_cells, int64_t w, int64_t t, int64_t s) {
        const size_t series = resident ? size_t(cells) * series_cell : size_t(pass_cells) * series_cell;
        const size_t design = design_cache ? 0 : size_t(pass_cells) * usable * q * d;
        // the design rows of the summary sample: a copy, or rows of the design rows of all cells when they are kept
        const size_t summary_rows_bytes = summaries && !design_cache ? size_t(m) * q * d : 0;
        return common + design_cache + summary_rows_bytes + products_bytes() + series +
               size_t(pass_cells) * staging_cell + std::max({pca_part, regression_bytes(pass_cells, product_rows, product_columns),
                         size_t(cut_rows) * size_t(w) * d, target_part(t, s) + design});
    };
    // the host memory of the plan, read here without the GIL (SIZE_MAX when it is unknown)
    const size_t capacity = hte::host_room();
    const int64_t smallest_cells = 1;
    product_targets = 1;
    // the smallest plan: resident series, or not; without resident series the design rows of all cells may stand in
    // for the copy of the rows of the summary sample (a subset of them), at (rows - m) q 8 bytes more
    const size_t all_design_rows = size_t(cells) * usable * q * d;
    size_t smallest = std::min(need(false, smallest_cells, 1, 1, 1), need(true, smallest_cells, 1, 1, 1));
    design_cache = all_design_rows;
    const size_t smallest_with_rows = need(false, smallest_cells, 1, 1, 1);
    design_cache = 0;
    smallest = std::min(smallest, smallest_with_rows);
    TORCH_CHECK_VALUE(smallest <= capacity, "multivariate histogram TE needs ", smallest, " bytes of host memory for "
                      "the parts that do not split (the output, the design rows of the summary sample, the Gram matrix "
                      "of the design and its factor, one cell, one column of the cuts, one target and one TF",
                      n_pc > 0 ? ", the PCA covariance of all genes" : "", "), but ", capacity, " bytes are available");
    auto most = [&](int64_t high, auto fits) {
        int64_t low = 1;
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(mid)) low = mid;
            else high = mid - 1;
        }
        return low;
    };
    const bool resident = need(true, smallest_cells, 1, 1, 1) <= capacity;
    // Without resident series every pass standardizes its cells again. The design rows of all cells (their PCs need
    // every gene) are then kept when they fit next to the smallest plan, and a pass standardizes only the genes it
    // reads: the targets of a block, the columns of a selection of cuts.
    if (!resident) {
        design_cache = all_design_rows;
        if (need(false, smallest_cells, 1, 1, 1) > capacity) design_cache = 0;
    }
    // the cells of a pass: any number up to batch_cells (the moments continue a chunk across passes)
    const int64_t cell_granule = std::min<int64_t>(cells, batch_cells > 0 ? batch_cells : cells);
    // Every target block takes one count pass over all cells (and without resident series one standardization of all
    // cells), while the cells of a pass only need to keep the threads busy. So the pass first leaves room for the
    // largest target block that a pass of fill cells (a chunk of the moments for each thread) allows, and then takes
    // as many cells as that room keeps.
    // (with their products: a chunk of products holds at least the targets of a block, and the products of all
    // targets at once when the room left allows, else one regression for each chunk of targets). A block holds all
    // sources when one target with all of them fits, else one target and a tile of the sources.
    const int64_t target_limit = std::min<int64_t>(genes, batch_targets > 0 ? batch_targets : genes);
    const int64_t fill_cells = std::min<int64_t>(cell_granule,
                                                 std::max<int64_t>(1, at::get_num_threads()) * chunk_cells);
    // When not even one target with all sources fits next to a pass of fill_cells cells, the pass takes the cells that
    // half of the memory above the smallest plan holds, and the target block (its sources first) the rest (without
    // resident series every pass standardizes all cells again, so the passes set the time).
    const bool fills = need(resident, fill_cells, 1, 1, k) <= capacity;
    int64_t half_cells = fill_cells;
    if (!fills) {
        const size_t base = need(resident, smallest_cells, 1, 1, 1), half = (capacity - base) / 2;
        half_cells = most(fill_cells, [&](int64_t c) { return need(resident, c, 1, 1, 1) - base <= half; });
    }
    const int64_t preferred_sources = fills ? k : most(k, [&](int64_t s) {
        return need(resident, half_cells, 1, 1, s) <= capacity; });
    const int64_t preferred_targets = preferred_sources < k ? 1 : most(target_limit, [&](int64_t t) {
        product_targets = t;
        return need(resident, half_cells, 1, t, k) <= capacity; });
    product_targets = preferred_targets;
    const int64_t pass_cells = most(cell_granule, [&](int64_t c) {
        return need(resident, c, 1, preferred_targets, preferred_sources) <= capacity; });
    product_targets = preferred_targets - 1 + most(genes - preferred_targets + 1, [&](int64_t x) {
        product_targets = preferred_targets - 1 + x;
        return need(resident, pass_cells, 1, preferred_targets, preferred_sources) <= capacity; });
    const int64_t target_granule = std::min<int64_t>(product_targets, target_limit);
    // the cut columns of all kinds (one selection when they fit)
    const int64_t column_granule = int64_t(k) + (own_cuts_needed ? int64_t(genes) : 0) + (change ? int64_t(genes) : 0);
    const int64_t column_block = most(column_granule, [&](int64_t w) {
        return need(resident, pass_cells, w, 1, 1) <= capacity; });
    int64_t target_block = 1, source_block = k;
    if (need(resident, pass_cells, 1, 1, k) <= capacity) {
        target_block = most(target_granule, [&](int64_t t) { return need(resident, pass_cells, 1, t, k) <= capacity; });
    } else {
        source_block = most(k, [&](int64_t s) { return need(resident, pass_cells, 1, 1, s) <= capacity; });
    }
    // the regression: the rows of a whole chunk of the moments first, then the widest block of columns, then fewer rows
    // when the smallest block needs it
    if (summaries) {
        const int64_t columns = int64_t(q) + 2 * product_targets;
        auto fits = [&](int64_t rows, int64_t width) {
            product_rows = rows;
            product_columns = width;
            return need(resident, pass_cells, 1, 1, 1) <= capacity; };
        int64_t rows = std::min<int64_t>(chunk_rows, int64_t(pass_cells) * usable);
        if (!fits(rows, 1)) rows = most(rows, [&](int64_t r) { return fits(r, 1); });
        const int64_t width = most(columns, [&](int64_t w) { return fits(rows, w); });
        product_rows = rows;
        product_columns = width;
    }

    // ------------------------------------------------------------------ canonical standardization and passes
    const std::vector<hcan::Fix>& log_table = hcan::fixed_log_table();
    const std::vector<int>& spf = hcan::smallest_prime_factors();
    const double decay = half_life > 0.0 ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
    const size_t slots = size_t(resident ? cells : pass_cells);
    std::vector<double> series_store(slots * cell_values);
    std::vector<double> activity_store(slots * cell_activity);
    std::vector<double> change_store(change ? slots * cell_values : 0);
    std::vector<int> invalid_of(1, 0);
    std::mutex invalid_mutex;
    torch::Tensor staging;                // the host copy of the CUDA counts of a pass
    if (staging_cell) staging = torch::empty({pass_cells, steps, genes}, counts.options().device(torch::kCPU));
    bool normalized_all = false;
    int invalid = 0;
    // The series that a pass reads when the series are not resident (the first pass standardizes all of them): the
    // genes [lo, hi), the genes of `extra`, and the accumulated counts of the sources (`activity`), or every series.
    struct PassNeed {
        bool all = true;
        int64_t lo = 0, hi = 0;
        std::vector<int> extra;
        bool activity = false;
    };
    bool normalized_once = false;
    auto normalize = [&](int64_t first, int64_t length, double* out, double* activity, double* change_out,
                         const PassNeed& need) {
        // the series of the pass: genes, then the accumulated counts of the sources as genes + i
        std::vector<int> columns;
        if (need.all || !normalized_once) {
            columns.resize(genes + (activity ? k : 0));
            for (size_t c = 0; c < columns.size(); ++c) columns[c] = int(c);
        } else {
            std::vector<unsigned char> taken(genes, 0);
            for (int64_t g = need.lo; g < need.hi; ++g) taken[g] = 1;
            for (int g : need.extra) taken[g] = 1;
            for (int g = 0; g < genes; ++g)
                if (taken[g]) columns.push_back(g);
            if (need.activity && activity)
                for (int i = 0; i < k; ++i) columns.push_back(genes + i);
        }
        if (columns.empty()) return;
        // the counts of the cells of the pass (their host copy when they are CUDA counts)
        int64_t input_first = first;
        torch::Tensor input_tensor = counts;
        if (staging_cell) {
            input_tensor = staging.narrow(0, 0, length);
            input_tensor.copy_(counts.narrow(0, first, length));
            input_first = 0;
        }
        HTE_DISPATCH_COUNTS(counts.scalar_type(),
                                  "multivariate histogram TE counts", [&] {
            const scalar_t* input = input_tensor.data_ptr<scalar_t>();
            // one unit for each series (a gene, or the accumulated counts of a source, of one cell), so that a pass of
            // few cells keeps every thread busy
            const int64_t width = int64_t(columns.size());
            hte::parallel_for(0, length * width, 8, [&](int64_t e0, int64_t e1) {
                std::vector<double> x(steps);
                std::vector<hcan::Fix> logs(steps);
                int flag = 0;
                for (int64_t e = e0; e < e1; ++e) {
                    const int64_t c = e / width;
                    const int g = columns[size_t(e % width)];
                    const scalar_t* cell = input + (input_first + c) * int64_t(cell_values);
                    {
                        const bool source = g >= genes;
                        double a = 0.0;
                        for (int t = 0; t < steps; ++t) {
                            double v = double(cell[int64_t(t) * genes + (source ? sources[g - genes] : g)]);
                            if (!std::isfinite(v) || v < 0.0) {
                                flag |= 1;
                                v = 0.0;
                            }
                            if (source) {
                                a = decay * a + v;
                                if (!std::isfinite(a)) {
                                    flag |= 2;
                                    a = 0.0;
                                }
                                v = a;
                            }
                            x[t] = v;
                        }
                        // the fixed-point log1p of every value once (the table for the integer counts)
                        for (int t = 0; t < steps; ++t) {
                            const int integer = hcan::small_integer(x[t]);
                            int kk = 0;
                            logs[t] = integer >= 0 ? log_table[integer] : hcan::fixed_of(hcan::log1p_dd(x[t], kk));
                        }
                        const HostSeries series{x.data(), logs.data()};
                        double* z = source ? activity + c * cell_activity + (g - genes) : out + c * cell_values + g;
                        const int64_t stride = source ? k : genes;
                        double* f = !source && change_out ? change_out + c * cell_values + g : nullptr;
                        if (!hcan::standardize(series, steps, spf.data(), z, stride, f, genes, tau, burn, steps - tau))
                            hcan::standardize_exact(x, z, stride, f, genes, tau, burn, steps - tau);
                    }
                }
                if (flag) {
                    const std::lock_guard<std::mutex> lock(invalid_mutex);
                    invalid_of[0] |= flag;
                }
            });
        });
        invalid |= invalid_of[0];
        invalid_of[0] = 0;
    };
    // body(first cell, cells, standardized series, standardized accumulated counts or nullptr, change or nullptr); a
    // body reads only the series of `need` (all series by default)
    int64_t passes = 0;
    bool design_ready = false, design_touched = false;
    auto for_each_pass = [&](const PassNeed& need, auto&& body) {
        ++passes;
        for (int64_t first = 0; first < cells; first += pass_cells) {
            check_signals();
            const int64_t length = std::min<int64_t>(pass_cells, cells - first);
            const size_t at = resident ? size_t(first) : 0;
            double* normalized = series_store.data() + at * cell_values;
            double* activity = cell_activity ? activity_store.data() + at * cell_activity : nullptr;
            double* change_series = change ? change_store.data() + at * cell_values : nullptr;
            if (!resident || !normalized_all) normalize(first, length, normalized, activity, change_series, need);
            body(first, length, static_cast<const double*>(normalized), static_cast<const double*>(activity),
                 static_cast<const double*>(change_series));
        }
        normalized_once = true;
        if (resident) normalized_all = true;
        if (design_touched) design_ready = design_cache != 0;
        design_touched = false;
    };
    auto sample_range = [&](const std::vector<int64_t>& rows, int64_t first, int64_t length, int64_t& at, int64_t& end) {
        at = std::lower_bound(rows.begin(), rows.end(), first * steps) - rows.begin();
        end = std::lower_bound(rows.begin(), rows.end(), (first + length) * steps) - rows.begin();
    };
    const double z_bound = std::sqrt(double(steps - 1));
    // the bounds of the design columns (the scale exponents of the regression products), for the summary filter: the
    // standardized values (|z| <= sqrt(steps - 1)) and the PCs (a unit axis and its offset: 2 sqrt(genes) z_bound)
    const int e_z = hte::scale_exponent(z_bound), e_pc = hte::scale_exponent(2.0 * std::sqrt(double(genes)) * z_bound);
    // tests: the hook multivariate_hte_exact_all=1 takes the exact sums for every row (no filter)
    const char* exact_flag = tenex_hooks::get("multivariate_hte_exact_all");
    const bool exact_all = exact_flag != nullptr && exact_flag[0] == '1';
    // tests: the hook multivariate_hte_nonfinite=i treats the coefficients of source i as not finite in every target
    const char* nonfinite_flag = tenex_hooks::get("multivariate_hte_nonfinite");
    const int nonfinite_source = nonfinite_flag != nullptr && nonfinite_flag[0] != '\0' ? std::atoi(nonfinite_flag) : -1;

    // ------------------------------------------------------------------ PCA
    std::vector<double> axes, pc_offset(n_pc, 0.0);
    if (n_pc > 0) {
        // the covariance of the sampled rows in blocks of pca_block rows (histogram_te::HostPca, as the CUDA path)
        hte::HostPca pca(genes, pca_block, hte::scale_exponent(z_bound));
        int64_t at = 0;
        for_each_pass(PassNeed{}, [&](int64_t first, int64_t length, const double* normalized, const double*,
                                      const double*) {
            const int64_t end = std::lower_bound(pca_rows.begin() + at, pca_rows.end(), (first + length) * steps) -
                                pca_rows.begin();
            for (; at < end; ++at) pca.add_row(normalized + (pca_rows[at] - first * steps) * genes);
        });
        axes.assign(size_t(n_pc) * genes, 0.0);
        pca.finish(pca_count, n_pc, axes.data(), pc_offset.data());
    }
    release_stage();
    // the design rows [TFs, PCs, 1] of `rows` lagged rows of a pass (the PCs as the digit products of the CUDA path)
    const int e_projection_rows = hte::scale_exponent(z_bound), e_projection_axes = hte::scale_exponent(1.0);
    std::vector<int16_t> axis_digits(size_t(n_pc) * kSlices * genes);
    {
        const double scale = std::ldexp(1.0, 7 * kSlices - e_projection_axes);
        for (int p = 0; p < n_pc; ++p)
            for (int g = 0; g < genes; ++g)
                value_digits(axes[int64_t(p) * genes + g], scale, axis_digits.data() + int64_t(p) * kSlices * genes + g,
                             genes);
    }
    auto build_design = [&](const double* normalized, const double* activity, int64_t rows, double* design) {
        hte::parallel_for(0, rows, 64, [&](int64_t n0, int64_t n1) {
            std::vector<int16_t> row_digits(n_pc > 0 ? size_t(kSlices) * genes : 0);
            const double scale = std::ldexp(1.0, 7 * kSlices - e_projection_rows);
            for (int64_t n = n0; n < n1; ++n) {
                const int64_t row = n / usable * steps + burn + n % usable;
                double* out = design + n * q;
                for (int i = 0; i < k; ++i) out[i] = activity ? activity[row * k + i] : normalized[row * genes + sources[i]];
                if (n_pc > 0) {
                    const double* y = normalized + row * genes;
                    for (int g = 0; g < genes; ++g) value_digits(y[g], scale, row_digits.data() + g, genes);
                    project_row(row_digits.data(), axis_digits.data(), pc_offset.data(), genes, n_pc, e_projection_rows,
                                e_projection_axes, out + k);
                }
                out[q - 1] = 1.0;
            }
        });
    };
    // The design rows of the cells [first, first + length): from the rows of all cells when they are kept (built by
    // the first pass that asks), else built into `scratch`. design_need: the series that building them reads.
    std::vector<double> design_store(design_cache / d);
    auto design_rows = [&](int64_t first, int64_t length, const double* normalized, const double* activity,
                           double* scratch) -> const double* {
        const int64_t rows = length * usable;
        design_touched = true;
        if (!design_cache) {
            build_design(normalized, activity, rows, scratch);
            return scratch;
        }
        double* slot = design_store.data() + size_t(first) * usable * q;
        if (!design_ready) build_design(normalized, activity, rows, slot);
        return slot;
    };
    auto design_need = [&](int64_t lo, int64_t hi) {
        PassNeed need;
        need.lo = lo;
        need.hi = hi;
        need.all = !design_ready && n_pc > 0;
        if (!design_ready && n_pc == 0) {
            if (cell_activity) need.activity = true;
            else need.extra.assign(sources.begin(), sources.end());
        }
        return need;
    };

    // ------------------------------------------------------------------ bin cuts of the sources and targets
    std::vector<double> source_cuts(size_t(k) * (nb - 1)), own_cuts(size_t(genes) * (nb - 1)),
        future_cuts(size_t(genes) * (nb - 1));
    // The columns of the three kinds (sources, current targets, changes of the targets) form one sequence; a selection
    // of column_block columns at a time, each one pass (one pass for all columns when they fit).
    {
        std::vector<double> sampled(size_t(cut_rows) * column_block);
        const int64_t kind_begin[4] = {0, k, k + (own_cuts_needed ? genes : 0),
                                       k + (own_cuts_needed ? genes : 0) + (change ? genes : 0)};
        double* const kind_cuts[3] = {source_cuts.data(), own_cuts.data(), future_cuts.data()};
        for (int64_t c0 = 0; c0 < kind_begin[3]; c0 += column_block) {
            const int64_t c1 = std::min(kind_begin[3], c0 + column_block);
            // the series of the selection: the sources (or their accumulated counts) and the genes of the targets
            PassNeed need;
            need.all = false;
            for (int64_t c = c0; c < c1; ++c) {
                if (c < kind_begin[1]) {
                    if (cell_activity) need.activity = true;
                    else need.extra.push_back(int(sources[c]));
                } else {
                    need.extra.push_back(int(c < kind_begin[2] ? c - kind_begin[1] : c - kind_begin[2]));
                }
            }
            for_each_pass(need, [&](int64_t first, int64_t length, const double* normalized, const double* activity,
                              const double* change_series) {
                for (int kind = 0; kind < 3; ++kind) {
                    const int64_t lo = std::max(c0, kind_begin[kind]), hi = std::min(c1, kind_begin[kind + 1]);
                    if (lo >= hi) continue;
                    const std::vector<int64_t>& rows = kind == 2 ? change_rows : level_rows;
                    int64_t at, end;
                    sample_range(rows, first, length, at, end);
                    for (int64_t j = at; j < end; ++j) {
                        const int64_t row = rows[j] - first * steps;
                        for (int64_t c = lo; c < hi; ++c) {
                            const int64_t column = c - kind_begin[kind];
                            double value;
                            if (kind == 0) value = activity ? activity[row * k + column]
                                                            : normalized[row * genes + sources[column]];
                            else if (kind == 1) value = normalized[row * genes + column];
                            else value = change_series[row * genes + column];
                            sampled[(c - c0) * cut_rows + j] = value;
                        }
                    }
                }
            });
            hte::parallel_for(c0, c1, 1, [&](int64_t a0, int64_t a1) {
                for (int64_t c = a0; c < a1; ++c) {
                    const int kind = c < kind_begin[1] ? 0 : c < kind_begin[2] ? 1 : 2;
                    const int64_t total = kind == 2 ? int64_t(change_rows.size()) : int64_t(level_rows.size());
                    cuts_of(sampled.data() + (c - c0) * cut_rows, total, nb,
                            kind_cuts[kind] + (c - kind_begin[kind]) * (nb - 1));
                }
            });
        }
        if (!change) future_cuts = own_cuts;
    }
    release_stage();

    // ------------------------------------------------------------------ regression products, targets by chunks
    // The products of a chunk of targets [h0, h0 + chunk): columns [design (q), current values, future values] x
    // design, exact sums of the products of the 63-bit integers, one pass over the cells for each block of
    // product_columns columns (the Gram matrix with the first chunk). The first pass also adds the target moments (in
    // chunks of whole cells) and copies the design rows of the summary sample.
    std::vector<double> gram, cross, moments, summary_design;
    std::vector<hte::Wide> gram_exact, cross_exact, moments_exact;    // the exact integer sums (the zero test)
    if (summaries) {
        gram.assign(size_t(q) * q, 0.0);
        cross.assign(2 * size_t(product_targets) * q, 0.0);
        moments.assign(3 * size_t(genes), 0.0);
        if (!design_cache) summary_design.assign(size_t(m) * q, 0.0);
        gram_exact.assign(size_t(q) * q, hte::Wide());
        cross_exact.assign(2 * size_t(product_targets) * q, hte::Wide());
        moments_exact.assign(2 * size_t(genes), hte::Wide());
    }
    auto chunk_products = [&](int64_t h0, int64_t chunk, bool with_gram) {
        std::vector<double> design_scratch(design_cache ? 0 : size_t(pass_cells) * usable * q);
        const int64_t c_begin = with_gram ? 0 : q, c_end = int64_t(q) + 2 * chunk;
        // the scale exponents of the columns [design, current targets, future targets]
        std::vector<int> exponents(c_end, hte::scale_exponent(z_bound));
        for (int pc = 0; pc < n_pc; ++pc) exponents[k + pc] = hte::scale_exponent(2.0 * std::sqrt(double(genes)) * z_bound);
        exponents[q - 1] = hte::scale_exponent(1.0);
        std::vector<ExactSum> sums(size_t(product_columns) * q);
        std::vector<int64_t> integers((size_t(q) + size_t(product_columns)) * product_rows);
        std::vector<double> open_moments(with_gram ? 3 * size_t(genes) : 0, 0.0);
        int64_t* const design_integers = integers.data();
        int64_t* const block_integers = integers.data() + size_t(q) * product_rows;
        for (int64_t c0 = c_begin; c0 < c_end; c0 += product_columns) {
            const int64_t block = std::min<int64_t>(product_columns, c_end - c0);
            const bool first_pass = with_gram && c0 == c_begin;
            std::fill(sums.begin(), sums.begin() + block * q, ExactSum());
            int64_t summary_at = 0;
            // the first pass adds the moments of every gene; the others read the design and the targets of the chunk
            PassNeed need = design_need(h0, h0 + chunk);
            need.all = need.all || first_pass;
            for_each_pass(need, [&](int64_t first, int64_t length, const double* normalized, const double* activity,
                              const double*) {
                const int64_t rows = length * usable, first_row = first * usable;
                const double* design = design_rows(first, length, normalized, activity, design_scratch.data());
                for (int64_t r0 = 0; r0 < rows; r0 += product_rows) {
                    const int64_t size = std::min(rows, r0 + product_rows) - r0;
                    // the integers of the rows, column-major: the design, then the columns of the block
                    hte::parallel_for(0, size, 64, [&](int64_t a0, int64_t a1) {
                        for (int64_t r = a0; r < a1; ++r) {
                            const int64_t n = r0 + r;
                            const int64_t row = n / usable * steps + burn + n % usable;
                            for (int j = 0; j < q; ++j)
                                design_integers[j * product_rows + r] = scaled(design[n * q + j], exponents[j]);
                            for (int64_t j = 0; j < block; ++j) {
                                const int64_t column = c0 + j;
                                const double x = column < q ? design[n * q + column]
                                               : column < q + chunk ? normalized[row * genes + h0 + (column - q)]
                                                                    : normalized[(row + tau) * genes + h0 + (column - q - chunk)];
                                block_integers[j * product_rows + r] = scaled(x, exponents[column]);
                            }
                        }
                    });
                    hte::parallel_for(0, block, 1, [&](int64_t j0, int64_t j1) {
                        for (int64_t j = j0; j < j1; ++j) {
                            const int64_t column = c0 + j;
                            const int64_t* x = block_integers + j * product_rows;
                            for (int i = 0; i < q; ++i) {
                                if (column < q && column > i) continue;
                                const int64_t* y = design_integers + int64_t(i) * product_rows;
                                ExactSum sum;
                                for (int64_t r = 0; r < size; ++r) sum.add(y[r], x[r]);
                                sums[j * q + i].add(sum);
                            }
                        }
                    });
                }
                if (!first_pass) return;
                // the target moments of each chunk of chunk_rows rows (of all rows of the call): one fused multiply-add
                // chain of each gene over the rows in order, the chunks added in their order; a chunk that the end of
                // a pass splits continues in the next pass from its open sums (passes of any number of cells)
                for (int64_t m0 = 0; m0 < rows;) {
                    const int64_t global = first_row + m0;
                    const int64_t chunk_end = (global / chunk_rows + 1) * chunk_rows;
                    const int64_t m1 = std::min(rows, chunk_end - first_row);
                    const bool opens = global % chunk_rows != 0;
                    const bool closes = first_row + m1 == chunk_end || first_row + m1 == total_rows;
                    hte::parallel_for(0, genes, 8, [&](int64_t g0, int64_t g1) {
                        const int e_target = exponents[q];
                        for (int64_t g = g0; g < g1; ++g) {
                            double xx = opens ? open_moments[3 * g] : 0.0, xy = opens ? open_moments[3 * g + 1] : 0.0,
                                   yy = opens ? open_moments[3 * g + 2] : 0.0;
                            ExactSum exact_xx, exact_xy;
                            for (int64_t n = m0; n < m1; ++n) {
                                const int64_t row = n / usable * steps + burn + n % usable;
                                const double xv = normalized[row * genes + g], yv = normalized[(row + tau) * genes + g];
                                xx = std::fma(xv, xv, xx);
                                xy = std::fma(xv, yv, xy);
                                yy = std::fma(yv, yv, yy);
                                const int64_t xi = scaled(xv, e_target);
                                exact_xx.add(xi, xi);
                                exact_xy.add(xi, scaled(yv, e_target));
                            }
                            wide_add(moments_exact[2 * g], exact_xx.wide());
                            wide_add(moments_exact[2 * g + 1], exact_xy.wide());
                            if (closes) {
                                moments[3 * g] = moments[3 * g] + xx;
                                moments[3 * g + 1] = moments[3 * g + 1] + xy;
                                moments[3 * g + 2] = moments[3 * g + 2] + yy;
                            } else {
                                open_moments[3 * g] = xx;
                                open_moments[3 * g + 1] = xy;
                                open_moments[3 * g + 2] = yy;
                            }
                        }
                    });
                    m0 = m1;
                }
                const int64_t end = std::lower_bound(summary_lagged.begin() + summary_at, summary_lagged.end(),
                                                     first_row + rows) - summary_lagged.begin();
                if (!design_cache)
                    for (; summary_at < end; ++summary_at)
                        std::copy_n(design + (summary_lagged[summary_at] - first_row) * q, q,
                                    summary_design.data() + summary_at * q);
            });
            for (int64_t j = 0; j < block; ++j) {
                const int64_t column = c0 + j;
                for (int i = 0; i < q; ++i) {
                    if (column < q && column > i) continue;
                    const double value = sums[j * q + i].value(exponents[i] + exponents[column] - 126);
                    const hte::Wide exact = sums[j * q + i].wide();
                    if (column < q) {
                        gram[column * q + i] = value;
                        gram[int64_t(i) * q + column] = value;
                        gram_exact[column * q + i] = exact;
                        gram_exact[int64_t(i) * q + column] = exact;
                    } else {
                        cross[(column - q) * q + i] = value;
                        cross_exact[(column - q) * q + i] = exact;
                    }
                }
            }
        }
    };

    // ------------------------------------------------------------------ the targets, chunk by chunk, block by block
    // the scores, zero until set (a byte fill: the fill of ATen would run on its OpenMP threads, which a child of fork()
    // cannot use)
    auto te = torch::empty({k, genes}, torch::TensorOptions().dtype(output_float64 ? torch::kFloat64 : torch::kFloat32));
    std::memset(te.data_ptr(), 0, size_t(te.numel()) * te.element_size());
    std::unique_ptr<hte::zero::ZeroTest> zero_test;
    std::vector<double> design_work;
    std::vector<int> design_keep;
    std::vector<unsigned char> design_flags;
    {
        const double scale = 1.0 / double(total_rows);
        for (int64_t h0 = 0; h0 < genes; h0 += product_targets) {
          const int64_t chunk = std::min<int64_t>(product_targets, genes - h0);
          // the products of the chunk first; their buffers are released before the buffers of the target blocks
          if (summaries) {
              if (h0 > 0) release_stage();       // the target blocks of the chunk before
              chunk_products(h0, chunk, h0 == 0);
              release_stage();
              if (h0 == 0) {
                  // the design factored once for the call
                  design_work.assign(size_t(hte::design_doubles(q)), 0.0);
                  design_keep.assign(q, 0);
                  design_flags.assign(k, hte::kScored);
                  std::vector<double> scratch(3 * size_t(q), 0.0);
                  hte::design_factor(gram.data(), q, scale, design_work.data(), design_keep.data());
                  zero_test.reset(new hte::zero::ZeroTest(q, k, gram_exact.data(), design_keep.data()));
                  // the relations of the dropped columns that the exact Gram matrix shows exact, then the flags
                  std::vector<unsigned char> exact(size_t(q) + k);
                  zero_test->design_exact(design_keep.data(), design_work.data() + int64_t(q) * q, exact.data());
                  hte::design_flags(gram.data(), design_work.data(), design_keep.data(), q, k, scale,
                                    design_flags.data(), scratch.data(), -1, exact.data());
              }
          }
          const int64_t tb_max = std::min<int64_t>(target_block, chunk), tile_max = source_block;
          std::vector<double> work, beta, coefficients, summary_v, bounds, summary_cuts, now_sample;
          std::vector<int> keep, slot_of, own_of;
          std::vector<double> own_factors;      // the factors without their own column of the TF targets of a block
          std::vector<unsigned char> flags(size_t(tb_max) * k), tile_flags(size_t(tb_max) * tile_max);
          if (summaries) {
              work.resize(size_t(tb_max) * hte::target_doubles(q));
              slot_of.resize(size_t(tb_max));
              own_of.resize(size_t(tb_max));
              own_factors.resize(size_t(std::min<int64_t>(tb_max, k)) * hte::design_doubles(q));
              keep.resize(size_t(tb_max) * p);
              beta.resize(size_t(tb_max) * p);
              coefficients.resize(size_t(tb_max) * p * tile_max);
              summary_v.resize(size_t(tb_max) * p * tile_max);
              bounds.resize(size_t(tb_max) * tile_max * 2);
              summary_cuts.resize(size_t(tb_max) * tile_max * 2 * (nb - 1));
              now_sample.resize(size_t(tb_max) * m);
          }
          std::vector<unsigned long long> pair_counts(size_t(tb_max) * tile_max * states);
          std::vector<double> design_scratch(design_cache ? 0 : size_t(pass_cells) * usable * q);
          for (int64_t g0 = h0; g0 < h0 + chunk; g0 += tb_max) {
            const int64_t tb = std::min<int64_t>(tb_max, h0 + chunk - g0);
            for (int64_t b = 0; b < tb; ++b)
                for (int i = 0; i < k; ++i) flags[b * k + i] = source_of_gene[g0 + b] == i ? hte::kSelf : hte::kScored;
            if (summaries) {
                // the current target values of the summary sample, the first column of the conditioning rows
                PassNeed need;
                need.all = false;
                need.lo = g0;
                need.hi = g0 + tb;
                for_each_pass(need, [&](int64_t first, int64_t length, const double* normalized, const double*,
                                  const double*) {
                    int64_t at, end;
                    sample_range(summary_rows, first, length, at, end);
                    for (int64_t j = at; j < end; ++j) {
                        const int64_t row = summary_rows[j] - first * steps;
                        for (int64_t b = 0; b < tb; ++b) now_sample[b * m + j] = normalized[row * genes + g0 + b];
                    }
                });
                // The targets that are TFs take a factor of the design without their own column (slots in order):
                // their own factor of the design without it, with its drops and flags, when a relation runs through
                // the own column under a half-life (own_factor_needed), else the rank-one removal of a kept column.
                int slots = 0;
                for (int64_t b = 0; b < tb; ++b) {
                    const int self = source_of_gene[g0 + b];
                    own_of[b] = self >= 0 && hte::own_factor_needed(half_life > 0.0, design_flags[self],
                                                                   design_keep[self],
                                                                   design_work[int64_t(q) * q + self]) ? 1 : 0;
                    slot_of[b] = self >= 0 && (design_keep[self] || own_of[b]) ? slots++ : -1;
                }
                hte::parallel_for(0, tb, 1, [&](int64_t b0, int64_t b1) {
                    std::vector<int> keep_t(q);
                    std::vector<double> x(3 * size_t(q));
                    std::vector<unsigned char> own_flags(k);
                    for (int64_t b = b0; b < b1; ++b) {
                        const int g = int(g0 + b), self = source_of_gene[g];
                        const double* lower = design_work.data();
                        const unsigned char* tf_flags = design_flags.data();
                        std::copy(design_keep.begin(), design_keep.end(), keep_t.begin());
                        if (slot_of[b] >= 0) {
                            double* own_factor = own_factors.data() + size_t(slot_of[b]) * hte::design_doubles(q);
                            if (own_of[b]) {
                                hte::design_factor(gram.data(), q, scale, own_factor, keep_t.data(), self);
                                hte::design_flags(gram.data(), own_factor, keep_t.data(), q, k, scale, own_flags.data(),
                                                  x.data(), self);
                                tf_flags = own_flags.data();
                            } else {
                                hte::own_column(design_work.data(), design_keep.data(), q, self, own_factor, x.data());
                                keep_t[self] = 0;
                            }
                            lower = own_factor;
                        }
                        hte::target_solve(lower, keep_t.data(), cross.data() + int64_t(g - h0) * q,
                                          cross.data() + (chunk + g - h0) * q, moments.data() + 3 * int64_t(g), q,
                                          scale, work.data() + b * hte::target_doubles(q), beta.data() + b * p,
                                          keep.data() + b * p);
                        hte::target_flags(lower, keep_t.data(), tf_flags, self, k, q,
                                          moments.data() + 3 * int64_t(g), work.data() + b * hte::target_doubles(q),
                                          keep.data() + b * p, flags.data() + b * k);
                        // a y_g(t) that the design determines: the exact flags when its relation is exact
                        if (!keep[b * p] && moments[3 * int64_t(g)] > 0.0) {
                            const hte::zero::Target target{gram_exact.data(), cross_exact.data() + (g - h0) * q,
                                                           cross_exact.data() + (chunk + g - h0) * q,
                                                           moments_exact.data() + 2 * int64_t(g)};
                            zero_test->target_exact(target, keep_t.data(),
                                                    work.data() + b * hte::target_doubles(q) + q, tf_flags, self,
                                                    flags.data() + b * k);
                        }
                    }
                });
            }
            // the sources tile by tile: the coefficients and the cuts of the summaries of the tile, then one count pass
            for (int64_t s0 = 0; s0 < k; s0 += tile_max) {
              const int64_t count = std::min<int64_t>(tile_max, k - s0);
              for (int64_t b = 0; b < tb; ++b)
                  for (int64_t l = 0; l < count; ++l) tile_flags[b * count + l] = flags[b * k + s0 + l];
              // units of work: a target and a block of `width` sources of the tile (the chain of each source does
              // not depend on the others of its block), enough units for every thread when the block has few targets
              const int64_t width = std::max<int64_t>(1, std::min<int64_t>(
                  count, (tb * count + 4 * int64_t(threads) - 1) / (4 * int64_t(threads))));
              const int64_t blocks = (count + width - 1) / width;
              if (summaries) {
                  // the coefficients of the summaries of every pair of the tile
                  hte::parallel_for(0, tb * blocks, 1, [&](int64_t u0, int64_t u1) {
                      for (int64_t u = u0; u < u1; ++u) {
                          const int64_t b = u / blocks, l0 = (u % blocks) * width;
                          const int w = int(std::min<int64_t>(width, count - l0));
                          double* U = coefficients.data() + b * p * count + l0;
                          double* V = summary_v.data() + b * p * count + l0;
                          for (int l = 0; l < w; ++l) {
                              const int at = int(1 + s0 + l0 + l);
                              const bool scored = tile_flags[b * count + l0 + l] == hte::kScored;
                              if (scored)
                                  hte::target_column(slot_of[b] >= 0 ? own_factors.data() +
                                                                           size_t(slot_of[b]) * hte::design_doubles(q)
                                                                     : design_work.data(),
                                                     keep.data() + b * p, q, at,
                                                     work.data() + b * hte::target_doubles(q), U + l, count);
                              hte::summary_column(U + l, count, V + l, count, beta.data() + b * p, p, at, scored,
                                                  change);
                          }
                      }
                  });
                  // their exact zeros and exact short dyadic values (histogram_te::zero), in place
                  hte::parallel_for(0, tb, 1, [&](int64_t b0, int64_t b1) {
                      for (int64_t b = b0; b < b1; ++b) {
                          const int64_t g = g0 + b;
                          const hte::zero::Target target{gram_exact.data(), cross_exact.data() + (g - h0) * q,
                                                         cross_exact.data() + (chunk + g - h0) * q,
                                                         moments_exact.data() + 2 * g};
                          zero_test->target(target, keep.data() + b * p, flags.data() + b * k, change, int(s0),
                                            int(count), beta.data() + b * p, coefficients.data() + b * p * count,
                                            summary_v.data() + b * p * count, count);
                          // the error bounds of the filter of each pair (with its decided coefficients)
                          for (int64_t l = 0; l < count; ++l) {
                              const int64_t pair = b * count + l;
                              double* eps = bounds.data() + 2 * pair;
                              // a coefficient that is not finite: unidentifiable (as the CUDA path)
                              if (tile_flags[pair] == hte::kScored &&
                                  (s0 + l == nonfinite_source ||
                                   !hte::coefficients_finite(coefficients.data() + b * p * count + l, count,
                                                             beta.data() + b * p, p)))
                                  tile_flags[pair] = hte::kUnidentifiable;
                              if (tile_flags[pair] != hte::kScored) {
                                  eps[0] = eps[1] = 0.0;
                                  continue;
                              }
                              hte::summary_bounds(coefficients.data() + b * p * count + l,
                                                  summary_v.data() + b * p * count + l, count,
                                                  beta.data() + b * p, p, int(1 + s0 + l), k, n_pc, e_z, e_pc, change,
                                                  eps);
                          }
                      }
                  });
                  // the cuts of the summaries of the sample rows: the exact order statistics of the exact sums, from
                  // the filter values (histogram_te::order_window): exact sums only for the rows whose filter values
                  // lie near the statistics
                  hte::parallel_for(0, tb * blocks, 1, [&](int64_t u0, int64_t u1) {
                      std::vector<double> row(p), eu(width), approx(2 * size_t(m) * width), copy(m), exact_values;
                      std::vector<int64_t> candidates;
                      std::unique_ptr<hte::ExactAcc[]> sums(new hte::ExactAcc[2]);
                      for (int64_t u = u0; u < u1; ++u) {
                          const int64_t b = u / blocks, l0 = (u % blocks) * width;
                          const int w = int(std::min<int64_t>(width, count - l0));
                          const double* U = coefficients.data() + b * p * count + l0;
                          const double* V = summary_v.data() + b * p * count + l0;
                          const double* beta_b = beta.data() + b * p;
                          auto sample_row = [&](int64_t j) {
                              return design_cache ? design_store.data() + summary_lagged[j] * q
                                                  : summary_design.data() + j * q;
                          };
                          for (int64_t j = 0; j < m; ++j) {
                              row[0] = now_sample[b * m + j];
                              std::copy_n(sample_row(j), q, row.data() + 1);
                              row_chains(row.data(), U, p, w, count, eu.data());
                              double t_chain = 0.0;
                              for (int c = 0; c < p; ++c) t_chain = std::fma(row[c], beta_b[c], t_chain);
                              for (int l = 0; l < w; ++l) {
                                  const int at = int(1 + s0 + l0 + l);
                                  hte::approximate_summaries(eu[l], t_chain, beta_b[at], row[at], row[0], change,
                                                             approx[(2 * l + 1) * m + j], approx[2 * l * m + j]);
                              }
                          }
                          for (int l = 0; l < w; ++l) {
                              const int64_t pair = b * count + l0 + l;
                              if (tile_flags[pair] != hte::kScored) continue;
                              const int at = int(1 + s0 + l0 + l);
                              for (int which = 0; which < 2; ++which) {       // 0: yhat, 1: xhat
                                  const double* v = approx.data() + (2 * l + which) * m;
                                  const double eps = bounds[2 * pair + (which == 0 ? 1 : 0)];
                                  double* cut = summary_cuts.data() + (pair * 2 + which) * (nb - 1);
                                  auto statistic = [&](int64_t rank) {
                                      std::copy_n(v, m, copy.data());
                                      std::nth_element(copy.begin(), copy.begin() + rank, copy.end());
                                      return copy[size_t(rank)];
                                  };
                                  for (int level = 1; level < nb; ++level) {
                                      int64_t lo, hi;
                                      double gamma;
                                      hte::quantile_position(m, level, nb, lo, hi, gamma);
                                      double below, above;
                                      hte::order_window(statistic(lo), statistic(hi), eps, below, above);
                                      candidates.clear();
                                      int64_t below_count = 0;
                                      for (int64_t j = 0; j < m; ++j) {
                                          if (v[j] < below) ++below_count;
                                          else if (!(v[j] > above)) candidates.push_back(j);
                                      }
                                      exact_values.resize(candidates.size());
                                      for (size_t c = 0; c < candidates.size(); ++c) {
                                          const int64_t j = candidates[c];
                                          double xhat, yhat;
                                          hte::exact_summaries(now_sample[b * m + j], sample_row(j), U + l, V + l,
                                                               count, beta_b, p, at, change, which == 0 ? 2 : 1,
                                                               sums[0], sums[1], xhat, yhat);
                                          exact_values[c] = which == 0 ? yhat : xhat;
                                      }
                                      std::sort(exact_values.begin(), exact_values.end(), [](double x, double y) {
                                          return hte::sort_key(x) < hte::sort_key(y);
                                      });
                                      cut[level - 1] = hte::quantile_value(exact_values[size_t(lo - below_count)],
                                                                           exact_values[size_t(hi - below_count)],
                                                                           gamma);
                                  }
                              }
                          }
                      }
                  });
              }
              std::fill(pair_counts.begin(), pair_counts.begin() + tb * count * states, 0ull);
              for_each_pass(design_need(g0, g0 + tb), [&](int64_t first, int64_t length, const double* normalized,
                                                          const double* activity, const double* change_series) {
                  const int64_t rows = length * usable;
                  const double* design = design_rows(first, length, normalized, activity, design_scratch.data());
                  // Keep the exact summary filters and cuts on the host. Each byte
                  // represents one joint state (at most 4^4) of a scored pair.
                  const int64_t piece = staged ? std::max<int64_t>(1, (1LL << 22) / (tb * count)) : rows;
                  for (int64_t start = 0; start < rows; start += piece) {
                      const int64_t nr = std::min(piece, rows - start);
                      torch::Tensor codes;
                      uint8_t* bytes = nullptr;
                      if (staged) {
                          codes = torch::zeros({tb * count, nr}, torch::dtype(torch::kUInt8));
                          bytes = codes.data_ptr<uint8_t>();
                      }
                      hte::parallel_for(0, tb * blocks, 1, [&](int64_t u0, int64_t u1) {
                          std::vector<double> row(p), eu(width);
                          std::unique_ptr<hte::ExactAcc[]> sums(new hte::ExactAcc[2]);
                          for (int64_t u = u0; u < u1; ++u) {
                              const int64_t b = u / blocks, l0 = (u % blocks) * width;
                              const int w = int(std::min<int64_t>(width, count - l0));
                              const int g = int(g0 + b);
                              const double* U = summaries ? coefficients.data() + b * p * count + l0 : nullptr;
                              const double* V = summaries ? summary_v.data() + b * p * count + l0 : nullptr;
                              const double* beta_b = summaries ? beta.data() + b * p : nullptr;
                              unsigned long long* table_of = pair_counts.data() + (b * count + l0) * states;
                              const double* future_cut = future_cuts.data() + int64_t(g) * (nb - 1);
                              const double* own_cut = own_cuts.data() + int64_t(g) * (nb - 1);
                              for (int64_t n = start; n < start + nr; ++n) {
                                  const int64_t at = (n / usable * steps + burn + n % usable) * genes + g;
                                  const double now = normalized[at], future = normalized[at + int64_t(tau) * genes];
                                  const double F = change ? change_series[at] : future;
                                  const double* x = design + n * q;
                                  const int bin_future = hte::bin_of(F, future_cut, nb);
                                  double t_chain = 0.0;
                                  if (summaries) {
                                      row[0] = now;
                                      std::copy_n(x, q, row.data() + 1);
                                      row_chains(row.data(), U, p, w, count, eu.data());
                                      for (int c = 0; c < p; ++c) t_chain = std::fma(row[c], beta_b[c], t_chain);
                                  }
                                  for (int l = 0; l < w; ++l) {
                                      const int64_t pair = b * count + l0 + l;
                                      if (tile_flags[pair] != hte::kScored) continue;
                                      const int64_t i = s0 + l0 + l;
                                      const int bin_source = hte::bin_of(x[i], source_cuts.data() + i * (nb - 1), nb);
                                      int state;
                                      if (summaries) {
                                          // the bins of the exact summaries: from the filter when its bound decides them
                                          const double* cut_y = summary_cuts.data() + pair * 2 * (nb - 1);
                                          const double* eps = bounds.data() + 2 * pair;
                                          const int at_col = int(1 + i);
                                          double xhat, yhat;
                                          hte::approximate_summaries(eu[l], t_chain, beta_b[at_col], x[i], now, change,
                                                                     xhat, yhat);
                                          int bin_y, bin_x;
                                          if (exact_all || !hte::certain_bin(yhat, eps[1], cut_y, nb, bin_y) ||
                                              !hte::certain_bin(xhat, eps[0], cut_y + nb - 1, nb, bin_x)) {
                                              hte::exact_summaries(now, x, U + l, V + l, count, beta_b, p, at_col, change, 3,
                                                                   sums[0], sums[1], xhat, yhat);
                                              bin_y = hte::bin_of(yhat, cut_y, nb);
                                              bin_x = hte::bin_of(xhat, cut_y + nb - 1, nb);
                                          }
                                          state = ((bin_y * nb + bin_x) * nb + bin_future) * nb + bin_source;
                                      } else {
                                          state = (hte::bin_of(now, own_cut, nb) * nb + bin_future) * nb + bin_source;
                                      }
                                      if (staged) bytes[pair * nr + n - start] = uint8_t(state);
                                      else ++table_of[int64_t(l) * states + state];
                                  }
                              }
                          }
                      });
                      if (staged) {
                          pybind11::gil_scoped_acquire gil;
                          auto totals = torch::from_blob(pair_counts.data(), {tb * count, states}, torch::kInt64);
                          count_states(codes, totals);
                      }
                  }
              });
              AT_DISPATCH_FLOATING_TYPES(te.scalar_type(), "multivariate histogram TE outputs", [&] {
                  scalar_t* out = te.data_ptr<scalar_t>();
                  hte::parallel_for(0, tb * count, 64, [&](int64_t e0, int64_t e1) {
                      for (int64_t e = e0; e < e1; ++e) {
                          const int64_t b = e / count, i = s0 + e % count;
                          const double value = tile_flags[e] == hte::kScored ?
                              hte::conditional_information(pair_counts.data() + e * states, n_conditions, nb) : 0.0;
                          out[i * genes + g0 + b] = scalar_t(value);
                      }
                  });
              });
            }
          }
        }
    }
    TORCH_CHECK_VALUE(!(invalid & 1), "counts must be finite and nonnegative");
    TORCH_CHECK_VALUE(!(invalid & 2), "exponentially accumulated counts exceed float64 range");
    std::vector<int64_t> plan{pass_cells, column_block, target_block, int64_t(smallest),
                              int64_t(std::min<size_t>(capacity, INT64_MAX)), int64_t(resident), 1, 0,
                              summaries ? product_columns : 0, summaries ? product_targets : 0, source_block, passes,
                              0, int64_t(design_cache != 0), int64_t(n_pc > 0)};
    return {te, plan};
}

// tests: a SIGINT handler of another library, in four styles: one that does not chain (plain), one with SA_SIGINFO
// that chains to the action before it (chain_info), a plain one that chains (chain_plain), and a plain one that waits
// 300 ms before it chains (chain_plain_slow, so that another signal arrives while it runs); the number of times it ran.
// POSIX only.
#if !defined(_WIN32)
std::atomic<int> g_test_handler_runs{0};
struct sigaction g_test_previous;
void test_call_previous(int sig, siginfo_t* info, void* context) {
    if (g_test_previous.sa_flags & SA_SIGINFO) {
        if (g_test_previous.sa_sigaction != nullptr) g_test_previous.sa_sigaction(sig, info, context);
    } else if (g_test_previous.sa_handler != SIG_DFL && g_test_previous.sa_handler != SIG_IGN &&
               g_test_previous.sa_handler != nullptr) {
        g_test_previous.sa_handler(sig);
    }
}
void test_plain(int) { g_test_handler_runs.fetch_add(1); }
void test_chain_info(int sig, siginfo_t* info, void* context) {
    g_test_handler_runs.fetch_add(1);
    test_call_previous(sig, info, context);
}
void test_chain_plain(int sig) {
    g_test_handler_runs.fetch_add(1);
    test_call_previous(sig, nullptr, nullptr);
}
void test_chain_plain_slow(int sig) {
    g_test_handler_runs.fetch_add(1);
    struct timespec wait = {0, 300 * 1000 * 1000};
    while (nanosleep(&wait, &wait) != 0 && errno == EINTR) {
    }
    test_call_previous(sig, nullptr, nullptr);
}
#endif
int64_t install_test_signal_handler(const std::string& style) {
#if defined(_WIN32)
    TORCH_CHECK(false, "the test signal handler needs sigaction (POSIX)");
#else
    struct sigaction action;
    std::memset(&action, 0, sizeof action);
    sigemptyset(&action.sa_mask);
    if (style == "plain") {
        action.sa_handler = test_plain;
    } else if (style == "chain_info") {
        action.sa_flags = SA_SIGINFO;
        action.sa_sigaction = test_chain_info;
    } else if (style == "chain_plain_slow") {
        action.sa_handler = test_chain_plain_slow;
    } else {
        TORCH_CHECK(style == "chain_plain", "style must be plain, chain_info, chain_plain or chain_plain_slow");
        action.sa_handler = test_chain_plain;
    }
    return int64_t(sigaction(SIGINT, &action, &g_test_previous));
#endif
}
int64_t test_signal_handler_runs() {
#if defined(_WIN32)
    return 0;
#else
    return g_test_handler_runs.load();
#endif
}

}  // namespace

// tests: the largest `count` eigenvalues (ascending) and unit eigenvectors of a symmetric float64 matrix by the host
// copy of the eigensolver of mGTE (histogram_te_eigen_host.h), for the comparison with the device
std::vector<torch::Tensor> multivariate_eigen_host(const torch::Tensor& matrix, int64_t count) {
    TORCH_CHECK_VALUE(matrix.device().is_cpu() && matrix.scalar_type() == torch::kFloat64 && matrix.dim() == 2 &&
                          matrix.size(0) == matrix.size(1) && matrix.size(0) >= 1,
                      "matrix must be a square float64 CPU matrix");
    const int n = int(matrix.size(0));
    TORCH_CHECK_VALUE(count >= 1 && count <= n, "count must be in [1, ", n, "]");
    auto work = matrix.contiguous().clone();
    auto values = torch::empty({count}, torch::kFloat64);
    auto vectors = torch::empty({count, n}, torch::kFloat64);
    hte::eigen_host::symmetric_eigen(work.data_ptr<double>(), n, int(count), values.data_ptr<double>(),
                                     vectors.data_ptr<double>());
    return {values, vectors};
}

// The host backend of the p-values of TNX-mGTE (gaussian_te_multivariate_p_values.h): each element function on the
// threads of the host pool (histogram_te::parallel_for: each thread computes whole elements, with the IEEE state of
// the call), the host copy of the eigensolver of the scores.
struct MgteHostBackend {
    at::Device device{at::kCPU};
    template <class Op>
    void foreach(int64_t n, const Op& op) {
        if (n <= 0) return;
        const int64_t grain = std::max<int64_t>(1, n / (int64_t(64) * std::max(1, at::get_num_threads())));
        hte::parallel_for(0, n, grain, [&](int64_t b0, int64_t b1) {
            for (int64_t i = b0; i < b1; ++i) op(i);
        });
    }
#ifdef TENEX_APPLE_NETWORK
    std::string root;
    std::vector<std::string> devices;
    void foreach(int64_t n, const gaussian_te::mgte_p::CrossPartOp &op) {
        if (devices.empty())
            return foreach<gaussian_te::mgte_p::CrossPartOp>(n, op);
        const int64_t width = op.m + 2 * op.genes, t = op.t_eff;
        TORCH_CHECK(width < INT_MAX && t < INT_MAX - 512, "Gaussian group too large");
        const int64_t cells = n / (op.m * width);
        // Limit additional packing to 32 MiB per batch, or one full cell.
        const int64_t batch = width <= 1024 ? std::clamp<int64_t>((1 << 22) / t / (width + op.m), 1, 64) : 1;
        std::vector<double> za, ub;
        for (int64_t first = 0; first < cells;) {
            int64_t count = std::min(batch, cells - first);
            if (count < int64_t(devices.size()))
                count = 1;
            za.resize(count * op.m * t);
            ub.resize(count * width * t);
            for (int64_t i = 0; i < count; ++i) {
                const auto cell = op.first_cell + first + i;
                auto z = za.data() + i * op.m * t, b = ub.data() + i * width * t;
                for (int64_t k = 0; k < t; ++k) {
                    for (int64_t j = 0; j < op.m; ++j)
                        z[j * t + k] = b[j * t + k] = op.z[(cell * t + k) * op.m + j];
                    for (int64_t g = 0; g < op.genes; ++g) {
                        b[(op.m + g) * t + k] = op.u[(cell * op.steps + op.first_future + k) * op.genes + g];
                        b[(op.m + op.genes + g) * t + k] = op.u[(cell * op.steps + op.first_now + k) * op.genes + g];
                    }
                }
            }
            apple_te::grouped_cross(root, devices, za.data(), ub.data(), op.part + first * op.m * width, op.m, width,
                                    t, false, count);
            first += count;
        }
    }
#endif
    void zero(void *data, size_t bytes) {
        if (bytes > 0) std::memset(data, 0, bytes);
    }
    bool mixed = false;
    void cross(int64_t cells,
               const gaussian_te::mgte_p::CrossPartOp& op) {
        const int64_t outputs = op.m * (op.m + 2 * op.genes);
        if (mixed) {
            foreach(cells * outputs, [&](int64_t i) { mgte_host::mixed_product(op, i); });
        } else {
            foreach(cells * outputs, op);
        }
    }
    void scores(const gaussian_te::mgte_p::Cross& x, const gaussian_te::mgte_p::Fits& fit,
                const at::Tensor& rss, const at::Tensor& correlation, gaussian_te::mgte_p::ScoreRequest& request) {
        AT_DISPATCH_FLOATING_TYPES(correlation.scalar_type(), "multivariate Gaussian scores", [&] {
            mgte_host::score(x, fit, rss.data_ptr<double>(), correlation.data_ptr<scalar_t>(),
                             request.te.data_ptr<scalar_t>(), request.mixed);
        });
    }
    void pca_scatter(const gaussian_te::mgte_p::PcaScatterOp& op) { foreach(op.genes * (op.genes + 1) / 2, op); }
    void copy(void* target, const void* source, size_t bytes) {
        if (bytes > 0) std::memcpy(target, source, bytes);
    }
    void eigen(double* a, int n, int count, double* values, double* vectors) {
        hte::eigen_host::symmetric_eigen(a, n, count, values, vectors);
    }
    void checkpoint() {}
    void release() {}
};

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>>
multivariate_gaussian_host(
        const torch::Tensor& counts, const std::vector<int64_t>& sources, int64_t tau, int64_t burn_in,
        double half_life, int64_t pcs, const torch::Tensor& pca_rows, int64_t launch_cells, int64_t target_block,
        int64_t own_block, bool resident, int64_t gene_block, bool output_double, bool mixed, bool tests,
        bool nd, float scale, const std::string& root, const std::vector<std::string>& devices) {
    TORCH_CHECK_VALUE(counts.device().is_cpu() && counts.dim() == 3 && counts.size(1) <= INT32_MAX &&
                      counts.size(2) <= INT32_MAX && !sources.empty() && sources.size() <= size_t(counts.size(2)),
                      "invalid CPU count series or sources");
    TORCH_CHECK_VALUE(launch_cells > 0 && (!resident || launch_cells >= counts.size(0)) &&
                      half_life >= 0.0 && std::isfinite(half_life) && scale > 0 && scale < 1,
                      "invalid Gaussian TE batch, half-life or deconvolution scale");
    TORCH_CHECK_VALUE(!mixed || !tests, "mixed-precision scores require a separate float64 test fit");
    const hte::HostFpuScope fpu;
    MgteHostBackend backend;
    backend.mixed = mixed;
#ifdef TENEX_APPLE_NETWORK
    TORCH_CHECK_VALUE(devices.empty() || !mixed, "Apple device groups require float64 regression products");
    backend.root = root;
    backend.devices = devices;
#else
    TORCH_CHECK_VALUE(devices.empty(), "Apple device groups require Apple Silicon");
#endif
    const auto rows = pca_rows.to(at::kCPU, at::kLong).contiguous();
    const std::vector<int64_t> pca(rows.data_ptr<int64_t>(), rows.data_ptr<int64_t>() + rows.numel());
    const double decay = half_life > 0.0 ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
    const auto dtype = output_double ? at::kDouble : at::kFloat;
    auto te = at::empty({int64_t(sources.size()), counts.size(2)}, dtype);
    auto corr = at::empty_like(te);
    gaussian_te::mgte_p::ScoreRequest request{te, tests, mixed};
    const gaussian_te::mgte_p::Plan plan{launch_cells, target_block, own_block, resident, gene_block};
    auto result = gaussian_te::mgte_p::run(backend, counts, sources, corr, tau, burn_in, decay, half_life > 0.0,
                                           pcs, pca, plan, nullptr, &request);
    std::optional<torch::Tensor> corrected, p;
    if (tests) p = std::get<0>(result);
    if (nd) {
        corrected = at::empty(te.sizes(), at::kFloat);
        AT_DISPATCH_FLOATING_TYPES(dtype, "multivariate Gaussian deconvolution", [&] {
            mgte_host::deconvolve(corr.data_ptr<scalar_t>(), sources, counts.size(2), scale,
                                  corrected->data_ptr<float>());
        });
    }
    return {te, corr, corrected, p};
}

// The p-values of TNX-mGTE on the host (tenex.multivariate._multivariate_gaussian_p_values with a CPU device): the
// same element functions in the same order as the CUDA module, so the same bits. Returns the p-values (sources x
// genes, float64), the tested pairs (uint8) and the report of the plan.
std::tuple<torch::Tensor, torch::Tensor, std::vector<int64_t>> multivariate_p_values_host(
    const torch::Tensor& counts, const std::vector<int64_t>& sources, const torch::Tensor& correlation, int64_t tau,
    int64_t burn_in, double half_life, int64_t pcs, const torch::Tensor& pca_rows, int64_t launch_cells,
    int64_t target_block, int64_t own_block, bool resident, int64_t gene_block) {
    TORCH_CHECK_VALUE(counts.dim() == 3 && counts.is_contiguous() && counts.device().is_cpu(),
                      "counts must be a contiguous (cells, time, genes) CPU tensor");
    const hte::HostFpuScope fpu;
    MgteHostBackend backend;
    auto rows = pca_rows.to(at::kCPU, at::kLong).contiguous();
    std::vector<int64_t> pca(rows.data_ptr<int64_t>(), rows.data_ptr<int64_t>() + rows.numel());
    const bool filtered = half_life > 0.0;
    // (the exp of the package, the same bits on every host, as the scores and TNX-mHTE)
    const double decay = filtered ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
    at::Tensor tested;
    auto result = gaussian_te::mgte_p::run(backend, counts, sources, correlation.to(at::kCPU), tau, burn_in, decay,
                                           filtered, pcs, pca,
                                           gaussian_te::mgte_p::Plan{launch_cells, target_block, own_block, resident, gene_block},
                                           &tested);
    return {std::get<0>(result), tested, std::get<1>(result)};
}

// tests: the series for which the exact standardization needed more than 16,384 bits (histogram_te::canonical)
int64_t canonical_deep_series() { return hcan::deep_series().load(); }

// tests: the decay of the accumulated counts for a half-life, as the call computes it (a = decay a + x)
double multivariate_decay(double half_life) {
    return half_life > 0.0 ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
}

// tests: the exact standardization of one series (z of every value, change over tau of every value but the last tau)
std::vector<torch::Tensor> canonical_standardize_exact(const torch::Tensor& series, int64_t tau) {
    const hte::HostFpuScope fpu;
    TORCH_CHECK_VALUE(series.device().is_cpu() && series.scalar_type() == torch::kFloat64 && series.dim() == 1 &&
                          series.size(0) > tau && tau >= 1,
                      "series must be a float64 CPU vector longer than tau >= 1");
    const auto values = series.contiguous();
    std::vector<double> x(values.data_ptr<double>(), values.data_ptr<double>() + values.size(0));
    const int n = int(x.size());
    auto z = torch::empty({n}, torch::kFloat64);
    auto change = torch::empty({n - tau}, torch::kFloat64);
    hcan::standardize_exact(x, z.data_ptr<double>(), 1, change.data_ptr<double>(), 1, int(tau), 0, n - int(tau));
    return {z, change};
}

// tests: the exact summaries of rows on the host (own: n, rows: n x q; u, v, decided (uint8) and beta: p = q + 1), as
// (xhat, yhat) for each row
torch::Tensor multivariate_histogram_exact_summaries(const torch::Tensor& own, const torch::Tensor& rows,
                                                     const torch::Tensor& u, const torch::Tensor& v,
                                                     const torch::Tensor& decided, const torch::Tensor& beta, int64_t at,
                                                     bool change) {
    auto own_c = own.contiguous().to(torch::kFloat64), rows_c = rows.contiguous().to(torch::kFloat64);
    auto u_c = u.contiguous().to(torch::kFloat64), v_c = v.contiguous().to(torch::kFloat64);
    auto d_c = decided.contiguous().to(torch::kUInt8), beta_c = beta.contiguous().to(torch::kFloat64);
    const int64_t n = own_c.numel();
    const int q = int(rows_c.size(1)), p = q + 1;
    TORCH_CHECK(u_c.numel() == p && v_c.numel() == p && d_c.numel() == p && beta_c.numel() == p && at > 0 && at < p,
                "invalid sizes");
    auto out = torch::empty({n, 2}, torch::kFloat64);
    const hte::HostFpuScope scope;
    std::unique_ptr<hte::ExactAcc[]> sums(new hte::ExactAcc[2]);
    // the coefficients of v that are not decided as NaN
    std::vector<double> vd(p);
    for (int c = 0; c < p; ++c) vd[c] = d_c.data_ptr<uint8_t>()[c] ? v_c.data_ptr<double>()[c] : NAN;
    double* o = out.data_ptr<double>();
    for (int64_t j = 0; j < n; ++j)
        hte::exact_summaries(own_c.data_ptr<double>()[j], rows_c.data_ptr<double>() + j * q, u_c.data_ptr<double>(),
                             vd.data(), 1, beta_c.data_ptr<double>(), p, int(at), change, 3, sums[0], sums[1],
                             o[2 * j], o[2 * j + 1]);
    return out;
}

// The range of one piece of counts: the smallest and the largest value and, for floating types, whether any is NaN
// (NaN takes no part in the range). x86-64 Linux builds make an AVX2 clone of each loop beside the baseline one and
// pick one by the CPU at load time (the baseline SSE2 has no packed minimum of 32-bit integers), so the pass reads the
// counts at the rate of the reductions of PyTorch.
#if defined(__GNUC__) && defined(__x86_64__) && defined(__linux__)
#define HTE_RANGE_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define HTE_RANGE_CLONES
#endif
#define HTE_RANGE_OF_INTEGERS(T)                                                                                      \
    HTE_RANGE_CLONES void piece_range(const T* x, int64_t n, T* low, T* high, unsigned char*) {                       \
        T lo = x[0], hi = x[0];                                                                                        \
        for (int64_t i = 1; i < n; ++i) {                                                                              \
            lo = x[i] < lo ? x[i] : lo;                                                                                \
            hi = x[i] > hi ? x[i] : hi;                                                                                \
        }                                                                                                              \
        *low = lo;                                                                                                     \
        *high = hi;                                                                                                    \
    }
#define HTE_RANGE_OF_FLOATS(T)                                                                                        \
    HTE_RANGE_CLONES void piece_range(const T* x, int64_t n, T* low, T* high, unsigned char* nan) {                   \
        T lo = std::numeric_limits<T>::infinity(), hi = -lo;                                                           \
        unsigned char any = 0;                                                                                         \
        for (int64_t i = 0; i < n; ++i) {                                                                              \
            const T v = x[i];                                                                                          \
            any |= static_cast<unsigned char>(v != v);                                                                 \
            lo = v < lo ? v : lo;                                                                                      \
            hi = v > hi ? v : hi;                                                                                      \
        }                                                                                                              \
        *low = lo;                                                                                                     \
        *high = hi;                                                                                                    \
        *nan = any;                                                                                                    \
    }
HTE_RANGE_OF_INTEGERS(uint8_t)
HTE_RANGE_OF_INTEGERS(int8_t)
HTE_RANGE_OF_INTEGERS(int16_t)
HTE_RANGE_OF_INTEGERS(uint16_t)
HTE_RANGE_OF_INTEGERS(int32_t)
HTE_RANGE_OF_INTEGERS(uint32_t)
HTE_RANGE_OF_INTEGERS(int64_t)
HTE_RANGE_OF_FLOATS(float)
HTE_RANGE_OF_FLOATS(double)

// The smallest and the largest count of a contiguous CPU tensor and whether any count is NaN (the count check of
// multivariate_histogram_te for host counts), in pieces on the host threads of the package: a reduction of PyTorch on
// the CPU runs on the OpenMP threads of ATen, which a child of fork() cannot use after its parent ran a parallel
// region, and NumPy reads the counts twice on one thread. The minimum and the maximum do not depend on the pieces.
std::tuple<double, double, bool> count_range(const torch::Tensor& counts) {
    TORCH_CHECK_VALUE(counts.device().is_cpu() && counts.is_contiguous(), "counts must be a contiguous CPU tensor");
    const int64_t n = counts.numel();
    if (n == 0) return {0.0, 0.0, false};
    constexpr int64_t kPiece = int64_t(1) << 18;
    const int64_t pieces = (n + kPiece - 1) / kPiece;
    std::vector<double> lows(static_cast<size_t>(pieces)), highs(static_cast<size_t>(pieces));
    std::vector<unsigned char> nans(static_cast<size_t>(pieces), 0);
    HTE_DISPATCH_COUNTS(counts.scalar_type(), "multivariate histogram TE count range", [&] {
        using value_t = std::conditional_t<std::is_same_v<scalar_t, signed char>, int8_t, scalar_t>;
        const value_t* data = reinterpret_cast<const value_t*>(counts.data_ptr<scalar_t>());
        hte::parallel_for(0, pieces, 1, [&](int64_t p0, int64_t p1) {
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t b = p * kPiece, e = std::min(n, b + kPiece);
                value_t low, high;
                piece_range(data + b, e - b, &low, &high, &nans[p]);
                lows[p] = double(low);
                highs[p] = double(high);
            }
        });
    });
    double low = lows[0], high = highs[0];
    bool nan = false;
    for (int64_t p = 0; p < pieces; ++p) {
        low = std::min(low, lows[p]);
        high = std::max(high, highs[p]);
        nan = nan || nans[p];
    }
    return {low, high, nan};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(module);
    module.def("multivariate_decay", &multivariate_decay, "tests: the decay of the accumulated counts for a half-life");
    module.def("multivariate_histogram_exact_summaries", &multivariate_histogram_exact_summaries,
               "tests: the exact summaries of mHTE for rows on the host");
    module.def("canonical_standardize_exact", &canonical_standardize_exact,
               "tests: the exact standardization of one series (z and change)");
    module.def("canonical_deep_series", &canonical_deep_series,
               "tests: the series for which the exact standardization needed more than 16,384 bits");
    module.def("multivariate_gaussian", &multivariate_gaussian_host,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Conditional Gaussian TE, partial correlations, optional deconvolution and analytic tests");
    module.def("multivariate_gaussian_p_values", &multivariate_p_values_host,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the p-values of TNX-mGTE on the host: (p-values, tested pairs, plan report)");
    module.def("multivariate_eigen_host", &multivariate_eigen_host,
               "tests: the eigensolver of mGTE on the host (the copy of the mHTE CPU path)");
    module.def("install_test_signal_handler", &install_test_signal_handler,
               "tests: a SIGINT handler of another library (plain, chain_info, chain_plain or chain_plain_slow)");
    module.def("test_signal_handler_runs", &test_signal_handler_runs, "tests: the runs of that handler");
    module.def("count_range", &count_range, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the smallest and the largest count of a contiguous CPU tensor and whether any is NaN (host threads)");
    module.def("signal_handler_address", &signal_handler_address,
               "the address of the handler that the action of a signal holds (0 for the default action, -1 for ignoring)");
    module.def("host_pool_threads", [] { return hte::HostPool::threads_of_process(); },
               "the workers of the host pool of this process and the calling thread (1 before its first loop)");
    module.def("host_pool_api", [] { return int64_t(reinterpret_cast<uintptr_t>(hte::own_host_pool_api())); },
               "the address of the table of the host pool of this process, for the entries of the CUDA module");
    module.def("host_pool_peak_jobs", [](bool reset) { return hte::HostPool::peak_jobs(reset); },
               "tests: the most loops that ran on the host pool at once since the last reset (and the reset)");
    module.def("host_pool_fail_start_at", [](long long index) { hte::HostPool::instance().fail_start_at(index); },
               pybind11::arg("index"),
               "tests: the start of a worker of the host pool of this number (counted from 1) fails as when the "
               "system cannot start a thread, and no start is tried for 10 s (0: none; host_pool.h)");
    module.def("multivariate_histogram", &multivariate_histogram, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Conditional histogram TE (summary-conditioned) of segmented count series on the CPU",
               pybind11::arg("counts"), pybind11::arg("sources"), pybind11::arg("tau"), pybind11::arg("burn"),
               pybind11::arg("half_life"), pybind11::arg("n_pc"), pybind11::arg("pca_rows"),
               pybind11::arg("level_rows"), pybind11::arg("change_rows"), pybind11::arg("summary_rows"),
               pybind11::arg("nb"), pybind11::arg("change"), pybind11::arg("summaries"),
               pybind11::arg("output_float64"), pybind11::arg("batch_cells"), pybind11::arg("batch_targets"),
               pybind11::arg("interruptible"), pybind11::arg("python_handler"), pybind11::arg("python_signals"),
               pybind11::arg("count_states") = pybind11::none());
}
