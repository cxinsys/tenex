#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <new>
#include <type_traits>
#include <utility>

#include "kernel_stack_stage.h"
#include "memory_refusal.h"
#include <vector>

namespace tenex_native {

// The binning of all genes does not fit the device memory available to the call (raised before any input transfer
// when binning_bytes exceeds the device room, or before a widening of the dense bins above 255 or 65,535 bins that
// does not fit). An internal signal: the native routes that catch it bin the genes in blocks instead. The test hook
// native_device_bytes emulates a smaller device for it (the hook native_plan_bytes bounds the plans only).
// A plan that refuses the least unit of its stage in the memory it may take, before the work of the stage: the binning
// of all genes (BinsDoNotFit), and the refusals of the TE, DPI and pooled plans (RefusedArgument, a ValueError in Python,
// and RefusedRuntime, a RuntimeError). retry_device_memory runs a call again with a larger share after one of them, and
// after no other error.
// The device of a refusal: the current device when it is made (-1: unknown).
int refusal_device();
struct PlanRefusal {
    PlanRefusal() : device(refusal_device()) {}
    virtual ~PlanRefusal() = default;
    int device = -1;
};
struct RefusedArgument : std::invalid_argument, PlanRefusal { using std::invalid_argument::invalid_argument; };
struct RefusedRuntime : std::runtime_error, PlanRefusal { using std::runtime_error::runtime_error; };

struct BinsDoNotFit : std::runtime_error, PlanRefusal { using std::runtime_error::runtime_error; };

// `refusal` charged to `device` (the device whose room refused, which need not be the current one: a plan of several
// devices refuses for the device that sets the least room).
template <class Refusal>
Refusal refused_on(int device, Refusal refusal) {
    refusal.device = device;
    return refusal;
}

// Set by the Python module: releases the unused device memory cached by PyTorch in this process on `device` (the
// class execution plans its position lists from the free memory and this cache).
extern void (*release_cached_device_memory)(int device);

// A device allocation of a native stage failed for memory (cudaMalloc, or a launch that the driver could not give its
// local memory), or a stage declined a piece that its plan had sized: retry_device_memory runs the call again with
// smaller plans on `device` (-1: unknown).
struct DeviceOutOfMemory : std::runtime_error {
    DeviceOutOfMemory(const std::string& message, int failed_device)
        : std::runtime_error(failed_device >= 0 && message.find(" on GPU ") == std::string::npos
                                 ? message + " on GPU " + std::to_string(failed_device) : message),
          device(failed_device) {}
    int device = -1;
};

// The final error of retry_device_memory: the least piece of a stage does not fit the device also with the smallest
// plans. A refusal of the plans (tenex._memory_plan.MemoryRetryRefusal in Python, a MemoryRefusal and a
// torch.OutOfMemoryError at once), whose text leads with the refusal in the one wording ("<least unit> needs N bytes of
// device memory ..., and M bytes are available on GPU d", from the last attempt), the failure of the device and the
// note following it.
struct RetryRefusal : DeviceOutOfMemory {
    using DeviceOutOfMemory::DeviceOutOfMemory;
};

// The leading refusal of a RetryRefusal after the failure `failure` of the last attempt on `device`: the failure itself
// when it is a refusal in the one wording (the plans of a group that no longer fit, call_refusal), else the failed
// allocation ("cudaMalloc failed for N bytes ... with M bytes free"): its size as the need and the free memory then.
inline std::string retry_refusal_lead(const std::string& failure, int device) {
    if (failure.find(" bytes of device memory") != std::string::npos &&
        failure.find(" bytes are available") != std::string::npos)
        return failure;
    const auto number_after = [&](const std::string& marker) -> long long {
        const auto at = failure.find(marker);
        if (at == std::string::npos) return -1;
        return std::atoll(failure.c_str() + at + marker.size());
    };
    const long long requested = number_after("failed for ");
    const long long free_bytes = number_after(" with ");
    const long long available = free_bytes > 0 ? free_bytes : 0;
    return tenex_memory::refusal("a device allocation of the stage with its smallest plans",
                                 static_cast<uint64_t>(requested > 0 ? requested : available + 1), available, device);
}

// A DeviceOutOfMemory that a smaller share cannot help: an allocation that no plan of the stage sizes (the PyTorch
// operations of the network workflow). retry_device_memory passes it to the caller at once, with its message.
struct UnplannedOutOfMemory : DeviceOutOfMemory {
    using DeviceOutOfMemory::DeviceOutOfMemory;
};

// The share of the device memory that the plans of a device count on (plannable_device_bytes, device_room_bytes), in
// units of 1/kPlanShareOne: all of it, or less while retry_device_memory runs a call again after a DeviceOutOfMemory.
constexpr int kPlanShareOne = 1024;
int plan_share(int device);
void set_plan_share(int device, int share);

// The test setter fail_allocation_at(n) makes the n-th device allocation of the native extension in this process
// (counted from 1, allocation_count) fail once with DeviceOutOfMemory, so that the tests reach the retries.
int64_t allocation_count();
void fail_allocation_at(int64_t index, bool every);         // (0: none)
void fail_allocation_with_error_at(int64_t index);           // (another error than one for memory; 0: none)

// The device memory that the running call of the calling thread holds on its device: the drop of the free memory of
// the device since the first plan of the attempt read it (begin_call_memory starts an attempt of retry_device_memory;
// 0 before a plan read the memory, and 0 on a device that the hook native_device_bytes emulates). A refusal of a unit
// in the middle of a call states it with the unit (call_refusal), so that its need is that of the call.
void begin_call_memory();
size_t call_held_bytes();
// (tests) begins a call memory, reads the free memory as the first plan does and holds a buffer of `own_bytes`; then
// the memory held by the call, and the buffer freed
void call_held_probe_begin(size_t own_bytes);
size_t call_held_probe_read();
// A refusal in the one wording (tenex_memory::refusal) for a unit of `need` bytes beside a room of `room` bytes in the
// middle of a call: the need and the memory are those of the call, with what it holds (call_held_bytes) in both, so
// that both figures are true: "<what> needs N bytes of device memory (H of them held by the call)<detail>, and M bytes
// are available on GPU d".
std::string call_refusal(const std::string& what, size_t need, size_t room, const std::string& detail);

// The calls that retry_device_memory ran again after a DeviceOutOfMemory in this process (memory_retry_count; the plans
// of the stages meet their allocations, so the tests expect none on a device whose memory no other process takes).
void count_memory_retry();
int64_t memory_retry_count();

// Runs `call`, and again with smaller plans while a device runs out of memory (DeviceOutOfMemory). The buffers of a
// failed attempt are released on the way out of it, the unused memory that PyTorch caches too, and the plans of the
// device that ran out of memory then count on half of the share that failed: every plan splits its work into smaller
// pieces (tiles, chunks, batches, blocks, groups of edges), and the outputs do not depend on the pieces. When a plan
// refuses a smaller share (PlanRefusal: its least piece does not fit), the share goes up halfway to the one that ran
// out of memory; any other error goes to the caller unchanged. The error goes to the caller when no share of 1/1024 lies between the two, or when the
// device is unknown: a DeviceOutOfMemory that names the least piece of the stage (the refusal) and the failure. The
// plans get their whole memory back when the call ends. The native entry points of the Python module run through it,
// one level only.
// The end of the final error of retry_device_memory: the plans count the free memory that cudaMemGetInfo shows, less
// the part below a page and one page (kernel_stack.h), and a device can take less than that, by an amount that the
// free memory does not show (beside another process that holds a context on it, from nothing to two pages and more by
// the state of that context).
inline constexpr const char* kLessThanFree =
    "; the device took less memory than its free memory shows, for example because another process holds a context "
    "on it";

// The binning mode of k-means (BinningMode::kKMeans of native_pipeline_cuda.cu), whose kernel has a stack frame above the
// default stack limit, and the stack groups of a call that bins with `binning_mode` (kernel_stack_stage.h).
constexpr int kKMeansBinningMode = 6;
inline unsigned binning_stack_groups(int binning_mode) {
    return binning_mode == kKMeansBinningMode ? tenex_stack::groups::kNativeKmeans : 0u;
}

template <class F>
auto retry_device_memory(F&& call) -> decltype(call()) {
    // (a call is a stage of the launch reserve of the plans; an entry point that bins with k-means declares it first)
    const tenex_stack::StageEntry stage;
    struct Window {
        int device;
        int initial;        // the share before the call
        int refused;        // the largest share whose plans refused (0: none)
        int failed;         // the smallest share that ran out of memory
        std::string failure;    // the first DeviceOutOfMemory of this device in the call
    };
    struct Windows {
        std::vector<Window> each;
        ~Windows() {
            for (auto it = each.rbegin(); it != each.rend(); ++it) set_plan_share(it->device, it->initial);
        }
        Window* find(int device) {
            for (Window& window : each) {
                if (window.device == device) return &window;
            }
            return nullptr;
        }
    } windows;
    int lowered = -1;                   // the device whose share the running attempt lowered
    // (the final refusal, thrown once the last attempt has ended, outside every handler of its failure, so that no
    // other error is chained to it)
    std::string final_message;
    int final_device = -1;
    for (;;) {
        try {
            begin_call_memory();
            return call();
        } catch (const UnplannedOutOfMemory&) {
            throw;                      // (no plan sizes the allocation: a smaller share cannot help)
        } catch (const DeviceOutOfMemory& error) {
            if (error.device < 0) throw;
            Window* window = windows.find(error.device);
            if (window == nullptr) {
                windows.each.push_back({error.device, plan_share(error.device), 0, plan_share(error.device),
                                        error.what()});
                window = &windows.each.back();
            }
            window->failed = std::min(window->failed, plan_share(error.device));
            const int next = (window->refused + window->failed) / 2;
            if (next <= window->refused) {
                final_message =
                    retry_refusal_lead(error.what(), error.device) + " (" + error.what() +
                    "; the device ran out of memory also when the plans of the stage counted on " +
                    std::to_string(window->failed) + "/" + std::to_string(kPlanShareOne) + " of its free memory" +
                    (window->refused > 0 ? ", and refused " + std::to_string(window->refused) + "/" +
                                               std::to_string(kPlanShareOne)
                                         : std::string()) +
                    kLessThanFree + ")";
                final_device = error.device;
                break;
            }
            set_plan_share(error.device, next);
            lowered = error.device;
            count_memory_retry();
        } catch (const PlanRefusal& refusal) {
            // (a plan that refuses its least unit in the lowered share of its own device; every other error, and a
            // refusal of a device whose share no retry lowered, goes to the caller as it is)
            const int refused_device = refusal.device >= 0 ? refusal.device : lowered;
            Window* window = refused_device >= 0 ? windows.find(refused_device) : nullptr;
            if (window == nullptr) throw;
            lowered = refused_device;
            const auto* error = dynamic_cast<const std::exception*>(&refusal);
            window->refused = std::max(window->refused, plan_share(lowered));
            const int next = (window->refused + window->failed) / 2;
            if (next <= window->refused) {
                // (the refusal of the plans of the last attempt first, then the first failure of the device that
                // refused, so that the error names one device)
                final_message =
                    std::string(error != nullptr ? error->what() : "the least piece of the stage does not fit") +
                    " (the least piece of the stage does not fit the memory of GPU " + std::to_string(lowered) +
                    " beside the memory that it ran out of: " +
                    (window->failure.empty() ? std::string("a device allocation failed") : window->failure) +
                    ", and with " + std::to_string(window->refused) + "/" + std::to_string(kPlanShareOne) +
                    " of the free memory its plans refuse" + kLessThanFree + ")";
                final_device = lowered;
                break;
            }
            set_plan_share(lowered, next);
            count_memory_retry();
        }
        // (the cache of the device that ran out of memory or refused, whatever the current device of the caller)
        if (release_cached_device_memory != nullptr && lowered >= 0) release_cached_device_memory(lowered);
    }
    throw RetryRefusal(final_message, final_device);
}

// The list plan of the last class execution of the calling thread: its passes, the sources with a position list (over
// all passes), the sources with a list candidate and the targets with a position list.
struct ClassPlanStats {
    int passes = 0;
    int64_t listed_sources = 0;
    int64_t list_candidates = 0;
    int64_t listed_targets = 0;
};
ClassPlanStats last_class_plan_stats();

// The binning plan of the last FSBW-L discretizer of the calling thread: the genes of an input chunk and of one wave
// of its statistics kernel (both 0 when the input was read from one device copy), and the bytes of its dense bins.
struct BinningPlanStats {
    int chunk_genes = 0;
    int wave_genes = 0;
    int dense_bytes = 0;     // bytes of a dense bin made during the binning (1, 2 or 4; 0: dense remap after it)
    int group_genes = 0;     // the mapping group of the whole-copy route of FSBW-L (0: chunks, or no such route)
};
BinningPlanStats last_binning_plan_stats();

// The series of a run of several series, for the shifts of its surrogates: on the device the first column, the
// length, the guard (max(1, ceil(length / 10))) and whether it holds a lag pair (1, else 0) of every series, and the
// series and the position in its series of every pair column; the bins of all samples (uint8 or uint16,
// genes x work_time x K).
struct SeriesShift {
    const void* samples = nullptr;
    bool wide = false;
    int64_t sample_row = 0;              // work_time x K
    int n_series = 0;
    int64_t L = 0;
    int tau = 1;
    const int64_t* first = nullptr;
    const int64_t* length = nullptr;
    const int64_t* guard = nullptr;
    const int64_t* counted = nullptr;
    const int32_t* pair_series = nullptr;
    const int32_t* pair_position = nullptr;
};

struct Options {
    int binning_mode = 0;
    int binarization_mode = -1;
    int num_bins = 0;
    double quantile = 0.5;
    int device = 0;
    float kp = 0.5f;
    int tau = 1;
    bool coarsening = true;
    int bin_max_fix = 0;
    std::vector<int32_t> sources;
    double fdr = 0.01;
    bool dpi = true;
    float trim_threshold = 0.0f;
    int n_surrogates = 0;
    uint64_t seed = 42;
    int n_strata = 10;
    int min_distinct = 10;
    // The shift of the sources of the pooled test of one series: false the circular shift (rotations at the guard
    // or more from the observed alignment), true the window of the mirrored series [x, reversed(x)] at an offset in
    // [ceil(0.1 T), floor(1.9 T)]. The pooled null of one series takes the symmetric guard (GuardTables). Several
    // series rotate their sources (series_shift) and take false only.
    bool mirror = false;
    // The default shift of one series: with mirror_auto the pipeline takes the mirrored window when the series is
    // long for its bins after binning (default_mirror of the series length and the largest number of bins of a
    // variable), else the circular shift, and records the choice in timings["pooled_mirror"]; mirror is not read.
    bool mirror_auto = false;
    bool return_te = true;
    bool return_pair_te = false;
    bool return_bins = false;
    bool compute_network = true;
    // Keep the dense outputs (TE matrix, statistics matrices, bins and the
    // bin counts) in device memory. The result then owns device arrays and
    // its host vectors for these outputs stay empty.
    bool device_outputs = false;
    // The composable CUDA workflow keeps edges on-device and forbids host-backed surrogate storage.
    bool device_workflow = false;
    // Internal stages of run_pipeline_multi. stop_after_binning returns the
    // binned rows (raw_bins_device, n_per_var_device, bin_max_alg and
    // bin_max_binned) right after binning and the dense remap, before
    // coarsening. pair_te_device returns the pair values (compute_network
    // false) in device memory (te_pairs_device) instead of te_pairs.
    bool stop_after_binning = false;
    bool pair_te_device = false;
    // run_pipeline_bins: the TE of the given bins as an n x n float32 matrix in device memory of `device`
    // (row source, column target), when the caller has it already (the result of the run that made the
    // bins). The pair values are read from it instead of a TE pass over the observed bins.
    const float* observed_matrix = nullptr;
    // The first cell of every series when the cells hold several series (empty: one series).
    std::vector<int64_t> series_starts;
    // The inner run of several series (run_series_pairs): its bins are those of the lag pairs, and the surrogates of
    // its pooled test rotate every source within each series (null: one series).
    const SeriesShift* series_shift = nullptr;
};

// The device bytes that the binning of `genes` genes needs at least (binning_bytes of the pipeline), and the device
// memory that the binning of all genes may count on now (device_room_bytes; for the tests).
size_t binning_need_bytes(const Options& options, int64_t genes, int64_t n_time, int64_t row_length,
                          size_t input_bytes, bool dense);
size_t plannable_bytes();
// The device memory that a stage which cannot run in less may count on now on the current device (the free memory less
// the launch reserve, with the cache of PyTorch released when short, within the share of a retry).
size_t device_room_for(size_t needed);
// The device bytes that the plans count for allocations of `sizes` bytes made with cudaMalloc (allocated_bytes of the
// pipeline; for the tests).
size_t allocation_bytes(const std::vector<size_t>& sizes);
// The page-locked upload rings that the process keeps, one for each device (made at the first upload of at least
// HostRing::minimum_bytes() to the device and reused by the later calls): release_upload_rings frees them (a ring that
// a running call holds goes when that call ends) and returns how many it let go; upload_ring_stats counts the rings
// made (each registers its host pages once) and freed (each unregisters them once) in this process and the rings kept.
int release_upload_rings();
struct UploadRingStats {
    int64_t made = 0;
    int64_t freed = 0;
    int64_t kept = 0;
};
UploadRingStats upload_ring_stats();

// One TENEX call at a time on each device. The kernels of a call set attributes of their functions that hold for
// the whole device (the largest dynamic shared memory of a launch, cudaFuncSetAttribute, set before the launch) and
// plan from the free memory of the device, so calls from several host threads on one device would change each
// other's launches and plans.
//
// A call holds its devices through a lease of the lease table of the process (tenex._ext.device_leases,
// device_leases.cpp, which every extension that works on a GPU shares; device_calls_api.h): the lease of a device is
// held by at most one call of the process, a call that asks for a device held by another call waits until that call
// releases it, and a thread that works under the lease of a call holding the devices passes through. The Python
// entries of TENEX (tenex._device_calls) hold the lease for their whole call, planning included, and wait for it
// without the GIL; the bindings of this extension hold DeviceCalls after they release the GIL (the native code never
// takes the GIL). A request that would break the order rule of the table raises std::runtime_error. Calls on
// different devices run at once. A child made by fork starts with no lease held.
class DeviceCalls {
public:
    explicit DeviceCalls(std::vector<int> devices);
    ~DeviceCalls();
    DeviceCalls(const DeviceCalls&) = delete;
    DeviceCalls& operator=(const DeviceCalls&) = delete;

private:
    std::uintptr_t token_ = 0;
};

// The device bytes of the TE stage of a run of `n_vars` genes with these final bins (the plan, the pair values, the
// bins and the pages of the allocations of the stage, or the n x n matrix; for the tests of the routes).
size_t te_stage_need_bytes(int n_vars, int64_t n_sources, int64_t n_time, int n_components, int tau,
                           int bin_max_alg, int bin_max, bool wide, bool return_te);

// Device memory owned by a result, released with cudaFree on its device when
// the last reference goes away.
// Allocator of the dense host outputs: resize leaves new elements uninitialized (default-initialized floats), since
// every element is written afterwards (a device copy or the assembly of the streamed outputs). The pages are then
// first written by the code that fills them, on several threads where it has them.
template <typename T>
struct DefaultInitAllocator : std::allocator<T> {
    template <typename U>
    struct rebind {
        using other = DefaultInitAllocator<U>;
    };
    DefaultInitAllocator() noexcept = default;
    template <typename U>
    DefaultInitAllocator(const DefaultInitAllocator<U>&) noexcept {}
    template <typename U>
    void construct(U* pointer) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new (static_cast<void*>(pointer)) U;
    }
    template <typename U, typename... Args>
    void construct(U* pointer, Args&&... args) {
        ::new (static_cast<void*>(pointer)) U(std::forward<Args>(args)...);
    }
};

using HostFloats = std::vector<float, DefaultInitAllocator<float>>;

struct DeviceArray {
    std::shared_ptr<void> data;
    int64_t count = 0;
    int element_size = 0;
    bool empty() const { return data == nullptr; }
};

struct Result {
    int n_vars = 0;
    int64_t n_time = 0;
    int n_components = 1;
    // Largest number of bins of a gene set by the binning algorithm, without
    // a limit (bin_max_alg), and in the TE computation (bin_max).
    int bin_max_alg = 0;
    int bin_max = 0;
    // Largest number of bins for which every gene pair fits in the shared
    // memory of the device (bin_max_dev), recorded in every mode.
    int bin_max_dev = 0;
    int64_t shared_memory_pairs = 0;
    int64_t global_memory_pairs = 0;
    HostFloats te_matrix;
    std::vector<float> te_pairs;
    std::vector<int32_t> edge_sources;
    std::vector<int32_t> edge_targets;
    std::vector<float> edge_te;
    HostFloats mean_surrogate_te;
    HostFloats std_surrogate_te;
    HostFloats effective_te;
    HostFloats p_values;
    // Final bins (genes x time x components) in the narrowest exact type; exactly one of the three is filled
    // when they are requested.
    std::vector<uint8_t> bin_arrs_u8;
    std::vector<uint16_t> bin_arrs_u16;
    std::vector<int32_t> bin_arrs;
    std::unordered_map<std::string, double> timings;
    // Device outputs (options.device_outputs) on the CUDA device `device`.
    int device = 0;
    DeviceArray te_matrix_device;
    DeviceArray mean_surrogate_device;
    DeviceArray std_surrogate_device;
    DeviceArray effective_device;
    DeviceArray p_values_device;
    DeviceArray edge_sources_device;
    DeviceArray edge_targets_device;
    DeviceArray edge_values_device;
    // Final bins, genes x time x components, in the type of the final bin
    // buffer (element_size 1: uint8, 2: uint16, 4: int32), and the number of
    // bins of every gene (int32).
    DeviceArray bins_device;
    DeviceArray n_per_var_device;
    // Internal outputs of the multi-GPU stages (see Options).
    DeviceArray raw_bins_device;
    DeviceArray te_pairs_device;
    int bin_max_binned = 0;
    // The number of bins of every gene (int32) in host memory, returned with host bins by the runs whose genes are
    // binned in blocks or whose TE is computed in tiles (see run_pipeline_input).
    std::vector<int32_t> n_per_var;
};

// The final bins of an earlier run in device memory: genes x time x
// components uint8 values (dense, after coarsening), the number of bins of
// every gene (int32) and the bin_max_alg of that run.
struct DeviceBins {
    const uint8_t* bins = nullptr;
    const int32_t* n_per_var = nullptr;
    int64_t n_time = 0;
    int n_components = 1;
    int bin_max_alg = 0;
    // The largest bin count of the run these bins belong to when they hold some of its genes (a tile of the TE in
    // tiles): the TE plan of these genes is then the plan of that run (0: the largest count of these bins).
    int plan_bins = 0;
    // uint16 bins (bins then points to genes x time x components uint16 values) when the run has more than 255 bins.
    bool wide = false;
};

// The pipeline of run_pipeline from these bins: the TE plan, TE, the pooled
// surrogate test, BH, DPI and the edges, as the run that made the bins
// computes them (a network needs options.n_surrogates in [3, 1024]).
// options.coarsening must be false and options.bin_max_fix 0 (the bins are
// final). Waits for the work queued on `upstream_stream` before reading the
// bins and the bin counts (null: the legacy default stream, the default
// stream of PyTorch).
Result run_pipeline_bins(
    const DeviceBins& bins,
    int n_vars,
    void* upstream_stream,
    const Options& options);

// numpy.add.reduce of `count` contiguous float32 values in device memory, bit
// for bit: the float32 pairwise summation of numpy. With squared_deviation,
// the values summed are (value - center)^2 rounded as float32 operations,
// the terms of numpy.var. Subtrees of the recursion of at most 16,384 values
// are summed on the device (one block each: the leaves and their combination
// in numpy's order), and the tree above them is combined on the host.
float numpy_pairwise_sum(
    const float* values,
    int64_t count,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream);

// numpy.add.reduce of the pair values of tenex.inference.pair_values, read in
// place from an n x n row-major float32 matrix in device memory: the
// off-diagonal entries of the rows `sources` (device int64 array of `rows`
// row indices, or null for all n rows), row by row. Same arithmetic as
// numpy_pairwise_sum over the contiguous copy of those values.
float numpy_pairwise_sum_pairs(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream);

// The pairs (same layout) whose float32 z-score (value - mean) / scale is
// above `threshold`: their pair indices (int64) in ascending order and their
// z-scores (float32), in result-owned device memory. With a `limit` (not
// negative) and more candidates than it, only `count` is set and `exceeded`
// is true (nothing is allocated); with `planned` the same when the candidates
// and the ids that their selection keeps (20 bytes for each candidate) do not
// fit the device memory that is plannable then.
struct PairCandidates {
    DeviceArray index;
    DeviceArray z;
    int64_t count = 0;
    bool exceeded = false;
};

// DPI of `count` distinct edges (device arrays of `device`: sources, targets as int64, finite float32 values):
// removed[e] = 1 when the rule "keep i -> j when TE(i -> j) >= max(0, max_k min(TE(i -> k), TE(k -> j))) +
// trim_threshold" (float32 arithmetic, TE zero for a pair that is not an edge) removes edge e, evaluated as an
// existence test over the mediators (see dpi_existence), at once when that fits the device memory that is
// plannable then and else in passes over ranges of the mediators (the same removed edges). With `statistics`,
// operation counts in `counts` (summed over the passes of a split evaluation). Edges in host memory give the
// removed flags in `removed_host` (`on_host`).
struct DpiResult {
    DeviceArray removed;
    std::unordered_map<std::string, int64_t> counts;
    std::vector<uint8_t> removed_host;
    bool on_host = false;
};

// The edges of dpi_removed_edges: sources and targets (int32, or int64 with `wide`) and float32 values, in device
// memory or (int32 only) host memory.
struct DpiEdgeArrays {
    const void* sources = nullptr;
    const void* targets = nullptr;
    const float* values = nullptr;
    int64_t count = 0;
    bool wide = false;
    bool host = false;
};

DpiResult dpi_removed_edges(
    const DpiEdgeArrays& edges,
    int n_vars,
    float trim_threshold,
    int device,
    void* upstream_stream,
    bool statistics);

// The plans of the last DPI (dpi_removed_edges or the DPI of the pooled test), BH selection and edge copy of the
// pooled test of the calling thread (for the tests): the passes over ranges of the mediators and the chunks of the
// edges in each pass (0: every edge at once), the groups of the selected ids copied to the host (0: the ids stayed
// on the device) and the groups of the edges copied to the host.
struct NetworkPlanStats {
    int64_t dpi_passes = 0;
    int64_t dpi_chunks = 0;
    int64_t selection_groups = 0;
    int64_t edge_groups = 0;
};

NetworkPlanStats last_network_plan_stats();

DpiResult dpi_removed(
    const int64_t* sources,
    const int64_t* targets,
    const float* values,
    int64_t count,
    int n_vars,
    float trim_threshold,
    int device,
    void* upstream_stream,
    bool statistics);

PairCandidates pair_candidates(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    float mean,
    float scale,
    float threshold,
    int device,
    void* upstream_stream,
    int64_t limit = -1,
    bool planned = false);

// The float64 moments of tenex.inference._float64_zscores (the z-score of the 'fdr' method when the float32
// moments are not trusted), reduced on the device without a copy of the values: numpy.add.reduce of the float64
// terms d = double(x) - pivot (or (d - center)^2 with squared_deviation) of each block of `block` consecutive
// values (the last one may be shorter), bit for bit, in block order. The values are a contiguous float32 vector
// or the pair values of numpy_pairwise_sum_pairs read in place from the matrix.
std::vector<double> numpy_float64_block_sums(
    const float* values,
    int64_t count,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream);

std::vector<double> numpy_float64_block_sums_pairs(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream);

// The float32 z-scores float32(((double(x) - pivot) - center) / scale) of _float64_zscores written over the
// `count` contiguous values.
void float64_zscores(
    float* values,
    int64_t count,
    double pivot,
    double center,
    double scale,
    int device,
    void* upstream_stream);

// pair_candidates with the z-scores of float64_zscores.
PairCandidates pair_candidates_float64(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    double pivot,
    double center,
    double scale,
    float threshold,
    int device,
    void* upstream_stream,
    int64_t limit = -1,
    bool planned = false);

// numpy_pairwise_sum and numpy_float64_block_sums of the n (n - 1) pair values of a run without sources (target by
// target, the pair order of pair_to_variables) read in place in the pair order of tenex.inference.build_pairs (the
// sums of the same values in the same order as those of the assembled matrix).
float numpy_pairwise_sum_target_major(
    const float* values,
    int64_t n,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream);

std::vector<double> numpy_float64_block_sums_target_major(
    const float* values,
    int64_t n,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream);

// Build of the exp of the C library of this process: 1 with fused
// multiply-adds, 0 without (the two builds of the GNU C library 2.28 and
// later), -1 for another exp.
int host_exp_variant();

// The memory that the cgroups of the process with the cgroup file `proc_cgroup` leave under the cgroup file
// system `sys_root` (the rule of the store choice of the pooled test: the limit minus the usage without the
// reclaimable file cache, the smallest over the cgroup and its parents), or -1 without a limit.
int64_t cgroup_room(const std::string& proc_cgroup, const std::string& sys_root);
// Float32 NumPy-order statistics and double upper-tail p-values, with all
// intermediate arrays on the calling CUDA stream.
void workflow_pvalues(const float* matrix, int64_t n, const int64_t* sources,
                      int64_t rows, bool fused_exp, double* output, void* stream);

void workflow_shift_segment(const double* input, int64_t row_stride, int64_t rows,
                            int64_t length, uint64_t seed, int64_t segment,
                            bool circular, double* output, void* stream);

// p-values 1.0 - scipy.stats.norm.cdf(z) of `count` float32 z-scores in device
// memory, as float64 (fdr_select.h), with the exp build `fused_exp`.
void upper_tail_pvalues(
    const float* z,
    int64_t count,
    bool fused_exp,
    double* out,
    int device,
    void* upstream_stream);

// The Benjamini-Hochberg selection of tenex.inference.fdr_select_cpu on
// candidates (device arrays: float32 z-scores and their int64 ids, or null
// ids for the positions), out of m tests: the ids of the candidates whose
// p-value is at most the cutoff p_(k), in candidate order (fdr_select.h), in
// device memory, or in `host_ids` (`on_host`) when they do not fit the device
// memory that is plannable then.
struct BhSelection {
    DeviceArray ids;
    std::vector<int64_t> host_ids;
    bool on_host = false;
    int64_t count = 0;
    double cutoff = 0.0;
    int64_t rank = 0;
    int64_t below_fdr = 0;   // candidates with p-value below fdr
    int64_t sorted = 0;      // p-values sorted to find the cutoff (over all gathers)
    int64_t largest_sort = 0;  // the largest number of p-values gathered and sorted at a time
    bool stored = false;     // p-values kept in device memory between the passes
};

// gather_limit: the largest number of p-values gathered and sorted at a time to find the cutoff
// (when not positive, as many as the device memory that is plannable then and the available host memory hold,
// see tnx_fdr::bh_search).
BhSelection bh_select(
    const float* z,
    const int64_t* ids,
    int64_t count,
    int64_t m,
    double fdr,
    bool fused_exp,
    int device,
    void* upstream_stream,
    int64_t gather_limit = 0);

// The moments of the z-scores of the 'fdr' method: float32 (value - center) / scale, each operation rounded
// (the float32 moments, mean = center), or with float64 the z-scores of float64_zscores from (pivot, center,
// scale).
struct ZScoreMoments {
    bool float64 = false;
    double pivot = 0.0;
    double center = 0.0;
    double scale = 1.0;
};

// bh_select over every pair of the layout of numpy_pairwise_sum_pairs (m = rows * (n - 1)), with the z-scores
// computed from the pair values where they are in the matrix: no copy of the values, no candidate list and no
// stored p-values (they are computed again in each pass). The ids are the pair indices.
BhSelection bh_select_pairs(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    const ZScoreMoments& moments,
    double fdr,
    bool fused_exp,
    int device,
    void* upstream_stream,
    int64_t gather_limit = 0);

// bh_select_pairs for `count` contiguous pair values (m = count), read in place; with `target_major` = n > 0 the
// n (n - 1) pair values of a run without sources, read in the order of build_pairs (numpy_pairwise_sum_target_major).
BhSelection bh_select_values(
    const float* values,
    int64_t count,
    const ZScoreMoments& moments,
    double fdr,
    bool fused_exp,
    int device,
    void* upstream_stream,
    int64_t gather_limit = 0,
    int64_t target_major = 0);

// pair_candidates (pair_candidates_float64 with moments.float64) for `count` contiguous pair values, read in
// place (with `target_major` as in bh_select_values; the positions are those of build_pairs).
PairCandidates value_candidates(
    const float* values,
    int64_t count,
    const ZScoreMoments& moments,
    float threshold,
    int device,
    void* upstream_stream,
    int64_t limit = -1,
    bool planned = false,
    int64_t target_major = 0);

Result run_pipeline(
    const float* host_data,
    int n_vars,
    int64_t n_time,
    const Options& options);

// A gene-by-cell matrix in compressed sparse rows (host memory): the entries of gene g are the positions
// indptr[g] .. indptr[g + 1] - 1 of indices and values, with their cells in increasing order and no cell twice;
// a cell without an entry holds +0. Only the entries are transferred; the FSBW-L binning reads them directly
// (the same bits as the dense rows), the other discretizers read the rows made dense on the device.
struct HostCsr {
    const int64_t* indptr = nullptr;
    const int32_t* indices = nullptr;
    const float* values = nullptr;
};

Result run_pipeline_csr(
    const HostCsr& csr,
    int n_vars,
    int64_t n_time,
    const Options& options);

// run_pipeline of the cells `order` (n_selected indices into the `cells` cells, in that order) of a host matrix of
// n_vars genes, the value of gene g and cell c at host_data[g * gene_stride + c * cell_stride] (a gene-by-cell matrix:
// gene_stride = cells, cell_stride = 1; a cell-by-gene matrix: gene_stride = 1, cell_stride = n_vars). The rows of the
// selected cells are gathered on the host block by block as the stages read them (no copy of the whole matrix).
Result run_pipeline_ordered(
    const float* host_data,
    int n_vars,
    int64_t cells,
    int64_t gene_stride,
    int64_t cell_stride,
    const int32_t* order,
    int64_t n_selected,
    const Options& options);

// The TE matrix of run_pipeline (compute_network false) on several devices.
// Every device bins a contiguous block of genes of the host matrix (the same
// per-gene arithmetic), the final uint8 bins are exchanged through
// page-locked host memory, and every device computes the pairs of a
// contiguous block of the sources (options.sources, or all genes) from the
// complete bins. The TE matrix, the final bins and their counts are returned
// in device memory of devices[0] (te_matrix_device, bins_device with
// return_bins, n_per_var_device): the pair values of the other devices are
// written into their rows of that matrix through page-locked host memory
// (no device-to-device copy). Final bins above 255 values fall back to the
// host route (every device bins the complete matrix; host outputs).
Result run_pipeline_multi(
    const float* host_data,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const std::vector<int>& devices);

// run_pipeline_multi with the matrix in compressed sparse rows (see HostCsr).
Result run_pipeline_multi_csr(
    const HostCsr& csr,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const std::vector<int>& devices);

// Element types of the trajectory vectors.
enum TrajectoryType : int {
    kTrajectoryBool = 0,
    kTrajectoryFloat32 = 1,
    kTrajectoryFloat64 = 2,
};

// Pseudotime and cell selection of one lineage, both device vectors with one
// entry per cell (element i at pointer[i * stride]).
//
// Selection: a null selector selects every cell. A boolean selector selects
// the cells whose entry is true, a floating selector (lineage weights) the
// cells whose entry is greater than zero.
//
// Order: every pseudotime value is first rounded to float32 (round to nearest
// even). The selected cells are then sorted in ascending order of these
// values with a stable sort: cells with equal values (-0 and +0 are equal)
// keep their cell order, and NaN values come last. This is the order of
// numpy.argsort(numpy.float32 pseudotime of the selected cells, kind="stable"),
// which load_scrna and align_data produce. A null pseudotime keeps the cell
// order of the selected cells.
struct TrajectoryInput {
    const void* pseudotime = nullptr;
    int pseudotime_type = kTrajectoryFloat32;
    int64_t pseudotime_stride = 1;
    const void* selector = nullptr;
    int selector_type = kTrajectoryBool;
    int64_t selector_stride = 1;
};

// A float32 gene-by-cell matrix in device memory. Element (gene, cell) is at
// data[gene * row_stride + cell * cell_stride].
struct DeviceMatrix {
    const float* data = nullptr;
    int64_t n_cells = 0;
    int64_t row_stride = 0;
    int64_t cell_stride = 1;
};

// Selects and orders the cells of `trajectory` (n_cells entries) on
// `device`, after the work queued on `upstream_stream` (a cudaStream_t, null
// for the legacy default stream). Writes the selected cell indices in order
// to `order` (device memory with room for n_cells entries) and returns their
// number. The function returns after the order has been written.
int64_t order_cells(
    const TrajectoryInput& trajectory,
    int64_t n_cells,
    int32_t* order,
    int device,
    void* upstream_stream);

// The pipeline of run_pipeline on an expression matrix that is already in
// device memory. The cells are selected and ordered as order_cells does, and
// their columns are gathered on the device into the pipeline input, so no
// input crosses the host. The work starts after the work queued on
// `upstream_stream`. When `order_out` is not null it receives the ordered cell
// indices (room for expression.n_cells entries) and `selected_out` their
// number. options.device must be the device that holds every input.
Result run_pipeline_device(
    const DeviceMatrix& expression,
    int n_vars,
    const TrajectoryInput& trajectory,
    int32_t* order_out,
    int64_t* selected_out,
    void* upstream_stream,
    const Options& options);

}  // namespace tenex_native
