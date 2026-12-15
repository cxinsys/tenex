// (the one definition of the stage state of the launch reserve in this extension, kernel_stack_stage.h)
#define TENEX_KERNEL_STACK_STAGE_DEFINE
#include "kernel_stack_stage.h"
#include "native_pipeline.h"
#include "kernel_stack.h"
#include "memory_refusal.h"
#include "cache_release.h"
#include "thread_group.h"
#include "device_calls_api.h"

#include <torch/extension.h>
#include "test_hooks.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "kernel_stack_bindings.h"
#include "kernel_code_bindings.h"
#include "solver_handle_room.h"

#include <climits>
#include <cusolverDn.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include <cstring>
#include <algorithm>
#include <tuple>
#include <chrono>
#include <cmath>
#include <exception>
#include <numeric>
#include <set>
#include <stdexcept>
#include <optional>
#include <string>
#include <thread>

namespace py = pybind11;

void bind_network_workflow(py::module_& module);

namespace {

// A NumPy array of the given shape that takes over the storage of the vector (no copy); the vector is left
// empty and its storage is freed with the array. An empty vector gives a new empty array, for a shape without
// elements only: an empty vector for a shape with elements raises an error (no array of unset values).
template <typename T, typename Allocator>
py::array_t<T> vector_into_numpy(std::vector<T, Allocator>& values, std::vector<py::ssize_t> shape) {
    using Vector = std::vector<T, Allocator>;
    if (values.empty()) {
        py::ssize_t count = 1;
        for (const py::ssize_t extent : shape) count *= extent;
        if (count != 0) {
            throw std::runtime_error("native pipeline: an output of " + std::to_string(count) +
                                     " values was not computed");
        }
        py::array_t<T> out(shape);
        return out;
    }
    auto* owned = new Vector(std::move(values));
    values = Vector();
    py::capsule owner(owned, [](void* pointer) { delete static_cast<Vector*>(pointer); });
    return py::array_t<T>(shape, owned->data(), owner);
}

py::array bins_to_numpy(tenex_native::Result& result) {
    const std::vector<py::ssize_t> shape = {
        static_cast<py::ssize_t>(result.n_vars),
        static_cast<py::ssize_t>(result.n_time),
        static_cast<py::ssize_t>(result.n_components),
    };
    if (!result.bin_arrs_u8.empty()) return vector_into_numpy(result.bin_arrs_u8, shape);
    if (!result.bin_arrs_u16.empty()) return vector_into_numpy(result.bin_arrs_u16, shape);
    return vector_into_numpy(result.bin_arrs, shape);
}

py::dict result_dict(
    tenex_native::Result& result,
    bool return_te,
    bool return_bins,
    int n_surrogates,
    bool binned);

// A CUDA tensor over result-owned device memory, without a copy. The tensor
// keeps the memory alive.
at::Tensor device_tensor(
    const tenex_native::DeviceArray& array,
    std::vector<int64_t> shape,
    int device) {
    at::ScalarType type = at::kFloat;
    switch (array.element_size) {
        case 1: type = at::kByte; break;
        case 2: type = at::kUInt16; break;
        case 4: break;
        case 8: type = at::kLong; break;
        default: throw std::runtime_error("unsupported device output element size");
    }
    std::shared_ptr<void> keep = array.data;
    return torch::from_blob(
        array.data.get(), shape,
        [keep](void*) mutable { keep.reset(); },
        at::TensorOptions().dtype(type).device(at::kCUDA, device));
}

// The input rows: a C-contiguous float32 gene-by-cell array, or compressed sparse rows given as the tuple
// (indptr int64 [n_vars + 1], indices int32, values float32, n_vars, n_time) (see tenex_native::HostCsr).
struct InputArrays {
    py::array_t<float, py::array::c_style | py::array::forcecast> dense;
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> indptr;
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> indices;
    py::array_t<float, py::array::c_style | py::array::forcecast> values;
    bool sparse = false;
    int n_vars = 0;
    int64_t n_time = 0;

    tenex_native::HostCsr csr() const {
        tenex_native::HostCsr rows;
        rows.indptr = indptr.data();
        rows.indices = indices.data();
        rows.values = values.data();
        return rows;
    }
};

InputArrays input_arrays(const py::object& data) {
    InputArrays input;
    if (py::isinstance<py::tuple>(data)) {
        const py::tuple parts = data.cast<py::tuple>();
        if (parts.size() != 5) {
            throw std::invalid_argument("sparse rows are given as (indptr, indices, values, n_vars, n_time)");
        }
        input.sparse = true;
        input.indptr = parts[0].cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
        input.indices = parts[1].cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>();
        input.values = parts[2].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        input.n_vars = parts[3].cast<int>();
        input.n_time = parts[4].cast<int64_t>();
        if (input.indptr.ndim() != 1 || input.indices.ndim() != 1 || input.values.ndim() != 1 ||
            input.indptr.size() != static_cast<py::ssize_t>(input.n_vars) + 1 ||
            input.indices.size() != input.values.size()) {
            throw std::invalid_argument("sparse rows need indptr of n_vars + 1 offsets and one index per value");
        }
        const int64_t* offsets = input.indptr.data();
        if (offsets[0] < 0 || offsets[input.n_vars] > static_cast<int64_t>(input.values.size())) {
            throw std::invalid_argument("the sparse row offsets lie outside the entries");
        }
        for (int gene = 0; gene < input.n_vars; ++gene) {
            if (offsets[gene + 1] < offsets[gene]) {
                throw std::invalid_argument("the sparse row offsets must not decrease");
            }
        }
        return input;
    }
    input.dense = data.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
    if (input.dense.ndim() != 2) {
        throw std::invalid_argument("data must be a two-dimensional float32 array");
    }
    input.n_vars = static_cast<int>(input.dense.shape(0));
    input.n_time = static_cast<int64_t>(input.dense.shape(1));
    return input;
}

py::dict run_native(
    py::object data,
    int binning_mode,
    int binarization_mode,
    int num_bins,
    double quantile,
    int device,
    float kp,
    int tau,
    bool coarsening,
    int bin_max_fix,
    py::object sources,
    double fdr,
    bool dpi,
    float trim_threshold,
    int n_surrogates,
    uint64_t seed,
    int n_strata,
    int min_distinct,
    bool return_te,
    bool return_bins,
    bool compute_network,
    bool device_outputs,
    bool return_pair_te,
    py::object cell_order,
    bool samples_first,
    py::object segments,
    bool mirror,
    bool mirror_auto) {
    // (the stage of the launch reserve of the plans: the kernels that binning with this mode launches)
    const tenex_stack::StageKernels stage(tenex_native::binning_stack_groups(binning_mode));
    const InputArrays input = input_arrays(data);
    if (return_pair_te && compute_network) {
        throw std::invalid_argument("return_pair_te requires compute_network=False");
    }
    // A cell order (the selected cells, in order) or a cell-by-gene matrix (samples_first): the rows are gathered
    // on the host as the stages read them.
    const bool ordered = !cell_order.is_none() || samples_first;
    if (ordered && input.sparse) {
        throw std::invalid_argument("a cell order or a cell-by-gene matrix applies to a dense matrix");
    }
    const int n_genes = ordered && samples_first ? static_cast<int>(input.n_time) : input.n_vars;
    const int64_t cells = ordered && samples_first ? static_cast<int64_t>(input.n_vars) : input.n_time;
    std::vector<int32_t> order;
    if (!cell_order.is_none()) {
        const auto given = cell_order.cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
        if (given.ndim() != 1) throw std::invalid_argument("cell_order must be one-dimensional");
        order.resize(static_cast<size_t>(given.size()));
        for (py::ssize_t index = 0; index < given.size(); ++index) {
            const int64_t cell = given.data()[index];
            if (cell < 0 || cell >= cells) {
                throw std::invalid_argument("the cell order holds an index outside the cells of the matrix");
            }
            order[static_cast<size_t>(index)] = static_cast<int32_t>(cell);
        }
    }
    const int64_t n_selected = cell_order.is_none() ? cells : static_cast<int64_t>(order.size());
    if (n_genes < 2 || n_selected <= tau) {
        throw std::invalid_argument("data must contain at least two variables and more cells than tau");
    }

    tenex_native::Options options;
    options.binning_mode = binning_mode;
    options.binarization_mode = binarization_mode;
    options.num_bins = num_bins;
    options.quantile = quantile;
    options.device = device;
    options.kp = kp;
    options.tau = tau;
    options.coarsening = coarsening;
    options.bin_max_fix = bin_max_fix;
    options.fdr = fdr;
    options.dpi = dpi;
    options.trim_threshold = trim_threshold;
    options.n_surrogates = n_surrogates;
    options.seed = seed;
    options.n_strata = n_strata;
    options.min_distinct = min_distinct;
    options.mirror = mirror;
    options.mirror_auto = mirror_auto;
    options.return_te = return_te;
    options.return_bins = return_bins;
    options.compute_network = compute_network;
    options.device_outputs = device_outputs;
    // The pair values as a CUDA tensor with device_outputs, else as a NumPy array. Without sources they go
    // target by target (targets ascending, for each target the sources ascending without the target), with
    // sources source by source (sources in the given order, for each source the targets ascending without it).
    options.return_pair_te = return_pair_te;
    if (!segments.is_none()) options.series_starts = segments.cast<std::vector<int64_t>>();
    options.pair_te_device = return_pair_te && device_outputs;
    if (!sources.is_none()) {
        options.sources = sources.cast<std::vector<int32_t>>();
    }

    tenex_native::Result result;
    {
        // The pipeline selects its device; the current device of the caller
        // is restored afterwards.
        c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        result = tenex_native::retry_device_memory([&] {
            if (ordered) {
                return tenex_native::run_pipeline_ordered(
                    input.dense.data(), n_genes, cells, samples_first ? 1 : cells, samples_first ? n_genes : 1,
                    order.empty() ? nullptr : order.data(), n_selected, options);
            }
            return input.sparse
                ? tenex_native::run_pipeline_csr(input.csr(), input.n_vars, input.n_time, options)
                : tenex_native::run_pipeline(input.dense.data(), input.n_vars, input.n_time, options);
        });
    }
    return result_dict(result, return_te, return_bins, n_surrogates, true);
}

// The binning stage alone (stop_after_binning): the dense bins before coarsening (uint8, uint16 or int32, as the
// stage made them), their counts and the largest counts, copied to the host (for the tests of the binning plans).
py::dict bin_only(py::object data, int binning_mode, int binarization_mode, int num_bins, double quantile, float kp,
                  int tau, bool coarsening, int bin_max_fix, int device) {
    // (the stage of the launch reserve of the plans: the kernels that binning with this mode launches)
    const tenex_stack::StageKernels stage(tenex_native::binning_stack_groups(binning_mode));
    const InputArrays input = input_arrays(data);
    if (input.n_vars < 2 || input.n_time <= tau) {
        throw std::invalid_argument("data must contain at least two variables and more cells than tau");
    }
    tenex_native::Options options;
    options.binning_mode = binning_mode;
    options.binarization_mode = binarization_mode;
    options.num_bins = num_bins;
    options.quantile = quantile;
    options.device = device;
    options.kp = kp;
    options.tau = tau;
    options.coarsening = coarsening;
    options.bin_max_fix = bin_max_fix;
    options.compute_network = false;
    options.stop_after_binning = true;
    tenex_native::Result result;
    {
        c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        result = tenex_native::retry_device_memory([&] {
            return input.sparse
                ? tenex_native::run_pipeline_csr(input.csr(), input.n_vars, input.n_time, options)
                : tenex_native::run_pipeline(input.dense.data(), input.n_vars, input.n_time, options);
        });
    }
    const tenex_native::DeviceArray& raw = result.raw_bins_device;
    const auto dtype = raw.element_size == 1 ? py::dtype::of<uint8_t>()
        : raw.element_size == 2 ? py::dtype::of<uint16_t>() : py::dtype::of<int32_t>();
    py::array bins(dtype, std::vector<py::ssize_t>{static_cast<py::ssize_t>(raw.count)});
    py::array_t<int32_t> counts(static_cast<py::ssize_t>(result.n_vars));
    {
        c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
        if (raw.count > 0) {
            C10_CUDA_CHECK(cudaMemcpy(bins.mutable_data(), raw.data.get(),
                                      static_cast<size_t>(raw.count) * raw.element_size, cudaMemcpyDeviceToHost));
        }
        C10_CUDA_CHECK(cudaMemcpy(counts.mutable_data(), result.n_per_var_device.data.get(),
                                  static_cast<size_t>(result.n_vars) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    py::dict out;
    out["bins"] = bins;
    out["n_per_var"] = counts;
    out["bin_max_alg"] = result.bin_max_alg;
    out["bin_max_binned"] = result.bin_max_binned;
    return out;
}

// The host vectors of the result move into the NumPy arrays (no copies).
py::dict result_dict(
    tenex_native::Result& result,
    bool return_te,
    bool return_bins,
    int n_surrogates,
    bool binned) {
    py::dict out;
    out["n_vars"] = result.n_vars;
    out["n_time"] = result.n_time;
    out["bin_max_alg"] = result.bin_max_alg;
    out["bin_max"] = result.bin_max;
    out["bin_max_dev"] = result.bin_max_dev;
    out["shared_memory_pairs"] = result.shared_memory_pairs;
    out["global_memory_pairs"] = result.global_memory_pairs;
    const std::vector<int64_t> square = {result.n_vars, result.n_vars};
    if (return_te && !result.te_matrix_device.empty()) {
        out["te_matrix"] = device_tensor(result.te_matrix_device, square, result.device);
    } else if (return_te) {
        out["te_matrix"] = vector_into_numpy(result.te_matrix, {result.n_vars, result.n_vars});
    } else {
        out["te_matrix"] = py::none();
    }
    if (!result.te_pairs_device.empty()) {
        out["te_pairs"] = device_tensor(result.te_pairs_device, {result.te_pairs_device.count}, result.device);
    } else if (!result.te_pairs.empty()) {
        out["te_pairs"] = vector_into_numpy(result.te_pairs, {static_cast<py::ssize_t>(result.te_pairs.size())});
    } else {
        out["te_pairs"] = py::none();
    }
    out["edge_sources"] = vector_into_numpy(result.edge_sources, {static_cast<py::ssize_t>(result.edge_sources.size())});
    out["edge_targets"] = vector_into_numpy(result.edge_targets, {static_cast<py::ssize_t>(result.edge_targets.size())});
    out["edge_te"] = vector_into_numpy(result.edge_te, {static_cast<py::ssize_t>(result.edge_te.size())});
    out["n_per_var"] = py::none();
    if (return_bins && !result.bins_device.empty()) {
        at::Tensor bins = device_tensor(
            result.bins_device,
            {result.n_vars, result.n_time, result.n_components}, result.device);
        // 32-bit bins are int32 values
        out["bin_arrs"] = result.bins_device.element_size == 4 ? bins.view(at::kInt) : bins;
        out["n_per_var"] = device_tensor(result.n_per_var_device, {result.n_vars}, result.device).view(at::kInt);
    } else if (return_bins) {
        out["bin_arrs"] = bins_to_numpy(result);
        if (!result.n_per_var.empty()) {
            out["n_per_var"] = vector_into_numpy(result.n_per_var, {static_cast<py::ssize_t>(result.n_per_var.size())});
        }
    } else {
        out["bin_arrs"] = py::none();
    }
    if (n_surrogates > 0 && return_te && !result.mean_surrogate_device.empty()) {
        out["mean_surrogate_te"] = device_tensor(result.mean_surrogate_device, square, result.device);
        out["std_surrogate_te"] = device_tensor(result.std_surrogate_device, square, result.device);
        out["effective_te"] = device_tensor(result.effective_device, square, result.device);
        out["p_values"] = device_tensor(result.p_values_device, square, result.device);
    } else if (n_surrogates > 0 && return_te) {
        const std::vector<py::ssize_t> square_shape = {result.n_vars, result.n_vars};
        out["mean_surrogate_te"] = vector_into_numpy(result.mean_surrogate_te, square_shape);
        out["std_surrogate_te"] = vector_into_numpy(result.std_surrogate_te, square_shape);
        out["effective_te"] = vector_into_numpy(result.effective_te, square_shape);
        out["p_values"] = vector_into_numpy(result.p_values, square_shape);
    } else {
        out["mean_surrogate_te"] = py::none();
        out["std_surrogate_te"] = py::none();
        out["effective_te"] = py::none();
        out["p_values"] = py::none();
    }
    // The pieces of the binning (blocks of genes, when the call binned) and of the TE (tiles) of the call, read-only,
    // on every route: the routes that split them report their counts, the others one piece. The pooled surrogate test
    // reports its own (pooled_tiles, pooled_pieces) on each of its routes.
    if (binned) result.timings.try_emplace("binning_blocks", 1.0);
    result.timings.try_emplace("te_tiles", 1.0);
    out["timings"] = result.timings;
    return out;
}

py::dict run_native_multi_te(
    py::object data,
    std::vector<int> devices,
    int binning_mode,
    int binarization_mode,
    int num_bins,
    double quantile,
    float kp,
    int tau,
    bool coarsening,
    int bin_max_fix,
    py::object sources,
    bool return_bins,
    py::object segments) {
    // (the stage of the launch reserve of the plans: the kernels that binning with this mode launches)
    const tenex_stack::StageKernels stage(tenex_native::binning_stack_groups(binning_mode));
    const InputArrays input = input_arrays(data);
    const int n_vars = input.n_vars;
    const int64_t n_time = input.n_time;
    if (n_vars < 2 || n_time <= tau) {
        throw std::invalid_argument(
            "data must contain at least two variables and more cells than tau");
    }
    if (devices.empty()) {
        throw std::invalid_argument("devices must contain at least one CUDA device");
    }
    if (std::set<int>(devices.begin(), devices.end()).size() != devices.size()) {
        throw std::invalid_argument("devices must not contain duplicates");
    }

    std::vector<int32_t> selected_sources;
    if (!sources.is_none()) {
        selected_sources = sources.cast<std::vector<int32_t>>();
    }
    if (selected_sources.empty()) {
        selected_sources.resize(n_vars);
        for (int source = 0; source < n_vars; ++source) {
            selected_sources[source] = source;
        }
    }
    for (int32_t source : selected_sources) {
        if (source < 0 || source >= n_vars) {
            throw std::invalid_argument("source index is out of range");
        }
    }
    tenex_native::Options options;
    options.binning_mode = binning_mode;
    options.binarization_mode = binarization_mode;
    options.num_bins = num_bins;
    options.quantile = quantile;
    options.kp = kp;
    options.tau = tau;
    options.coarsening = coarsening;
    options.bin_max_fix = bin_max_fix;
    options.sources = std::move(selected_sources);
    options.dpi = false;
    options.n_surrogates = 0;
    options.return_te = true;
    options.return_bins = return_bins;
    options.compute_network = false;
    options.device_outputs = true;
    if (!segments.is_none()) options.series_starts = segments.cast<std::vector<int64_t>>();

    // The TE matrix (and the final bins with their counts) in device memory of devices[0], or host arrays when
    // the bins need more than 255 values (host route).
    tenex_native::Result result;
    {
        // The workers select their devices; the current device of the caller is restored afterwards.
        c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(devices.front()));
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial(devices);
        result = tenex_native::retry_device_memory([&] {
            return input.sparse
                ? tenex_native::run_pipeline_multi_csr(input.csr(), n_vars, n_time, options, devices)
                : tenex_native::run_pipeline_multi(input.dense.data(), n_vars, n_time, options, devices);
        });
    }
    return result_dict(result, true, return_bins, 0, true);
}

int trajectory_type(const at::Tensor& tensor, bool allow_bool, const char* name) {
    switch (tensor.scalar_type()) {
    case at::kBool:
        if (allow_bool) return tenex_native::kTrajectoryBool;
        break;
    case at::kFloat:
        return tenex_native::kTrajectoryFloat32;
    case at::kDouble:
        return tenex_native::kTrajectoryFloat64;
    default:
        break;
    }
    throw std::invalid_argument(
        std::string(name) + (allow_bool ? " must be boolean, float32 or float64"
                                        : " must be float32 or float64"));
}

// Checks one trajectory vector (one entry per cell, any stride) and records it.
void trajectory_vector(
    const c10::optional<at::Tensor>& vector,
    const at::Device& device,
    int64_t n_cells,
    bool selector,
    tenex_native::TrajectoryInput& trajectory) {
    if (!vector.has_value()) return;
    const at::Tensor& tensor = *vector;
    const char* name = selector ? "selector" : "pseudotime";
    if (tensor.device() != device) {
        throw std::invalid_argument(
            std::string(name) + " must be on the device of the other inputs (" +
            device.str() + "), found " + tensor.device().str());
    }
    if (tensor.dim() != 1 || tensor.size(0) != n_cells) {
        throw std::invalid_argument(
            std::string(name) + " must be a vector with one entry per cell");
    }
    const int type = trajectory_type(tensor, selector, name);
    if (selector) {
        trajectory.selector = tensor.data_ptr();
        trajectory.selector_type = type;
        trajectory.selector_stride = tensor.stride(0);
    } else {
        trajectory.pseudotime = tensor.data_ptr();
        trajectory.pseudotime_type = type;
        trajectory.pseudotime_stride = tensor.stride(0);
    }
}

uint32_t host_order_key(float value) {
    if (std::isnan(value)) return 0xFFFFFFFFu;
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

// The bytes that the PyTorch allocator reserves for one new tensor of `bytes` bytes: a segment of the small pool (2 MiB)
// up to 1 MiB, a segment of 20 MiB from 1 to 10 MiB, whole granules of 2 MiB above.
int64_t torch_segment_bytes(int64_t bytes) {
    constexpr int64_t kMiB = int64_t{1} << 20;
    if (bytes <= 0) return 0;
    if (bytes <= kMiB) return 2 * kMiB;
    if (bytes < 10 * kMiB) return 20 * kMiB;
    return (bytes + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB);
}

// The tensors of PyTorch that a binding makes outside the plans and outside the retry of its native call (the float32
// copy of the input, the cell order, an output array, copies of the edges): refused before any work, with the typed
// refusal, when their segments do not fit the device memory that the plans may take, so that an out-of-memory error of
// them never sends the stage of a caller into retries that cannot help.
void refuse_unless_room(const std::string& what, int64_t need, int device) {
    if (need <= 0) return;
    const size_t room = tenex_native::device_room_for(static_cast<size_t>(need));
    if (static_cast<size_t>(need) > room) {
        throw tenex_native::refused_on(device, tenex_native::RefusedArgument(tenex_memory::refusal(
            what, static_cast<uint64_t>(need), static_cast<int64_t>(room), device)));
    }
}

// CPU twin of tenex_native::order_cells (same selection rule and order).
at::Tensor order_cells_cpu(
    const at::Tensor& pseudotime,
    const c10::optional<at::Tensor>& selector) {
    const int64_t n_cells = pseudotime.size(0);
    tenex_native::TrajectoryInput trajectory;
    trajectory_vector(pseudotime, pseudotime.device(), n_cells, false, trajectory);
    trajectory_vector(selector, pseudotime.device(), n_cells, true, trajectory);
    std::vector<int64_t> cells;
    std::vector<uint32_t> keys;
    cells.reserve(static_cast<size_t>(n_cells));
    keys.reserve(static_cast<size_t>(n_cells));
    for (int64_t cell = 0; cell < n_cells; ++cell) {
        if (trajectory.selector != nullptr) {
            const int64_t offset = cell * trajectory.selector_stride;
            bool selected = false;
            if (trajectory.selector_type == tenex_native::kTrajectoryBool) {
                selected = static_cast<const bool*>(trajectory.selector)[offset];
            } else if (trajectory.selector_type == tenex_native::kTrajectoryFloat32) {
                selected = static_cast<const float*>(trajectory.selector)[offset] > 0.0f;
            } else {
                selected = static_cast<const double*>(trajectory.selector)[offset] > 0.0;
            }
            if (!selected) continue;
        }
        const int64_t offset = cell * trajectory.pseudotime_stride;
        const float value = trajectory.pseudotime_type == tenex_native::kTrajectoryFloat64
            ? static_cast<float>(static_cast<const double*>(trajectory.pseudotime)[offset])
            : static_cast<const float*>(trajectory.pseudotime)[offset];
        cells.push_back(cell);
        keys.push_back(host_order_key(value));
    }
    std::vector<int64_t> positions(cells.size());
    std::iota(positions.begin(), positions.end(), int64_t{0});
    std::stable_sort(positions.begin(), positions.end(),
                     [&keys](int64_t left, int64_t right) {
                         return keys[left] < keys[right];
                     });
    at::Tensor order = at::empty(
        {static_cast<int64_t>(cells.size())}, at::TensorOptions().dtype(at::kLong));
    int64_t* output = order.data_ptr<int64_t>();
    for (size_t index = 0; index < positions.size(); ++index) {
        output[index] = cells[static_cast<size_t>(positions[index])];
    }
    return order;
}

at::Tensor order_cells(
    const at::Tensor& pseudotime,
    const c10::optional<at::Tensor>& selector) {
    // (the stage of the launch reserve of the plans, kernel_stack_stage.h)
    const tenex_stack::StageEntry stage;
    if (pseudotime.dim() != 1) {
        throw std::invalid_argument("pseudotime must be a vector with one entry per cell");
    }
    if (pseudotime.device().is_cpu()) return order_cells_cpu(pseudotime, selector);
    if (!pseudotime.device().is_cuda()) {
        throw std::invalid_argument("pseudotime must be a CPU or CUDA tensor");
    }
    const int64_t n_cells = pseudotime.size(0);
    tenex_native::TrajectoryInput trajectory;
    trajectory_vector(pseudotime, pseudotime.device(), n_cells, false, trajectory);
    trajectory_vector(selector, pseudotime.device(), n_cells, true, trajectory);
    const c10::cuda::CUDAGuard guard(pseudotime.device());
    const int device = pseudotime.device().index();
    // (the int32 order and its int64 copy, before any work)
    refuse_unless_room("the cell order of the trajectory",
                       torch_segment_bytes(4 * n_cells) + torch_segment_bytes(8 * n_cells), device);
    at::Tensor order = at::empty(
        {n_cells}, pseudotime.options().dtype(at::kInt));
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    int64_t selected = 0;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        selected = tenex_native::retry_device_memory([&] {
            return tenex_native::order_cells(trajectory, n_cells, order.data_ptr<int32_t>(), device, upstream);
        });
    }
    return order.narrow(0, 0, selected).to(at::kLong);
}

py::dict run_native_device(
    at::Tensor expression,
    const c10::optional<at::Tensor>& pseudotime,
    const c10::optional<at::Tensor>& selector,
    int binning_mode,
    int binarization_mode,
    int num_bins,
    double quantile,
    float kp,
    int tau,
    bool coarsening,
    int bin_max_fix,
    py::object sources,
    double fdr,
    bool dpi,
    float trim_threshold,
    int n_surrogates,
    uint64_t seed,
    int n_strata,
    int min_distinct,
    bool return_te,
    bool return_bins,
    bool compute_network,
    bool device_outputs,
    bool return_pair_te,
    bool mirror,
    bool mirror_auto) {
    // (the stage of the launch reserve of the plans: the kernels that binning with this mode launches)
    const tenex_stack::StageKernels stage(tenex_native::binning_stack_groups(binning_mode));
    if (!expression.device().is_cuda()) {
        throw std::invalid_argument("data must be a CUDA tensor");
    }
    if (expression.dim() != 2) {
        throw std::invalid_argument("data must be a two-dimensional gene-by-cell matrix");
    }
    if (expression.is_complex()) {
        throw std::invalid_argument("data must contain real values");
    }
    const at::Device device = expression.device();
    const c10::cuda::CUDAGuard guard(device);
    {
        // (the float32 copy of an input of another type and the cell order of a trajectory with its int64 copy, before
        // any work)
        const bool will_order = pseudotime.has_value() || selector.has_value();
        const int64_t copy = expression.scalar_type() != at::kFloat ? torch_segment_bytes(4 * expression.numel()) : 0;
        const int64_t order_bytes =
            will_order ? torch_segment_bytes(4 * expression.size(1)) + torch_segment_bytes(8 * expression.size(1)) : 0;
        refuse_unless_room(std::string(copy > 0 ? "the float32 copy of the expression" : "") +
                               (copy > 0 && order_bytes > 0 ? " and " : "") +
                               (order_bytes > 0 ? "the cell order of the trajectory" : ""),
                           copy + order_bytes, static_cast<int>(device.index()));
    }
    if (expression.scalar_type() != at::kFloat) {
        // The same float32 conversion as numpy.asarray(data, dtype=numpy.float32).
        expression = expression.to(at::kFloat);
    }
    const int64_t n_vars = expression.size(0);
    const int64_t n_cells = expression.size(1);
    if (n_vars < 2 || n_vars > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("data must contain at least two variables");
    }
    tenex_native::TrajectoryInput trajectory;
    trajectory_vector(pseudotime, device, n_cells, false, trajectory);
    trajectory_vector(selector, device, n_cells, true, trajectory);

    tenex_native::DeviceMatrix matrix;
    matrix.data = expression.data_ptr<float>();
    matrix.n_cells = n_cells;
    matrix.row_stride = expression.stride(0);
    matrix.cell_stride = expression.stride(1);

    tenex_native::Options options;
    options.binning_mode = binning_mode;
    options.binarization_mode = binarization_mode;
    options.num_bins = num_bins;
    options.quantile = quantile;
    options.device = device.index();
    options.kp = kp;
    options.tau = tau;
    options.coarsening = coarsening;
    options.bin_max_fix = bin_max_fix;
    options.fdr = fdr;
    options.dpi = dpi;
    options.trim_threshold = trim_threshold;
    options.n_surrogates = n_surrogates;
    options.seed = seed;
    options.n_strata = n_strata;
    options.min_distinct = min_distinct;
    options.mirror = mirror;
    options.mirror_auto = mirror_auto;
    options.return_te = return_te;
    options.return_bins = return_bins;
    options.compute_network = compute_network;
    options.device_outputs = device_outputs;
    // the pair values (compute_network=False) as in run_native
    if (return_pair_te && compute_network) {
        throw std::invalid_argument("return_pair_te requires compute_network=False");
    }
    options.return_pair_te = return_pair_te;
    options.pair_te_device = return_pair_te && device_outputs;
    if (!sources.is_none()) {
        options.sources = sources.cast<std::vector<int32_t>>();
    }

    const bool ordered = pseudotime.has_value() || selector.has_value();
    at::Tensor order;
    if (ordered) order = at::empty({n_cells}, expression.options().dtype(at::kInt));
    int64_t selected = n_cells;
    void* upstream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    tenex_native::Result result;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({static_cast<int>(device.index())});
        result = tenex_native::retry_device_memory([&] {
            return tenex_native::run_pipeline_device(
                matrix, static_cast<int>(n_vars), trajectory,
                ordered ? order.data_ptr<int32_t>() : nullptr,
                ordered ? &selected : nullptr,
                upstream, options);
        });
    }
    py::dict out = result_dict(result, return_te, return_bins, n_surrogates, true);
    if (ordered) {
        out["cell_order"] = order.narrow(0, 0, selected).to(at::kLong);
    } else {
        out["cell_order"] = py::none();
    }
    return out;
}

py::dict run_native_bins(
    const at::Tensor& bins,
    const at::Tensor& n_per_var,
    int bin_max_alg,
    int tau,
    py::object sources,
    double fdr,
    bool dpi,
    float trim_threshold,
    int n_surrogates,
    uint64_t seed,
    int n_strata,
    int min_distinct,
    bool return_te,
    bool compute_network,
    bool device_outputs,
    py::object observed,
    py::object segments,
    bool mirror,
    bool mirror_auto) {
    if (!bins.is_cuda() || bins.scalar_type() != at::kByte || bins.dim() != 3 ||
            !bins.is_contiguous()) {
        throw std::invalid_argument(
            "bins must be a contiguous uint8 CUDA tensor (genes x time x components)");
    }
    if (!n_per_var.is_cuda() || n_per_var.scalar_type() != at::kInt ||
            n_per_var.dim() != 1 || n_per_var.size(0) != bins.size(0) ||
            n_per_var.device() != bins.device() || !n_per_var.is_contiguous()) {
        throw std::invalid_argument(
            "n_per_var must be a contiguous int32 CUDA tensor with one entry per gene, "
            "on the device of the bins");
    }
    const int device = bins.device().index();
    c10::cuda::CUDAGuard guard(bins.device());
    tenex_native::DeviceBins input;
    input.bins = bins.data_ptr<uint8_t>();
    input.n_per_var = n_per_var.data_ptr<int32_t>();
    input.n_time = bins.size(1);
    input.n_components = static_cast<int>(bins.size(2));
    input.bin_max_alg = bin_max_alg;

    tenex_native::Options options;
    options.device = device;
    options.tau = tau;
    options.coarsening = false;
    options.bin_max_fix = 0;
    options.fdr = fdr;
    options.dpi = dpi;
    options.trim_threshold = trim_threshold;
    options.n_surrogates = n_surrogates;
    options.seed = seed;
    options.n_strata = n_strata;
    options.min_distinct = min_distinct;
    options.mirror = mirror;
    options.mirror_auto = mirror_auto;
    options.return_te = return_te;
    options.return_bins = false;
    options.compute_network = compute_network;
    options.device_outputs = device_outputs;
    if (!sources.is_none()) {
        options.sources = sources.cast<std::vector<int32_t>>();
    }
    if (!segments.is_none()) options.series_starts = segments.cast<std::vector<int64_t>>();
    at::Tensor observed_matrix;
    if (!observed.is_none()) {
        observed_matrix = observed.cast<at::Tensor>();
        const int64_t n = bins.size(0);
        if (!observed_matrix.is_cuda() || observed_matrix.device() != bins.device() ||
                observed_matrix.scalar_type() != at::kFloat || observed_matrix.dim() != 2 ||
                observed_matrix.size(0) != n || observed_matrix.size(1) != n || !observed_matrix.is_contiguous()) {
            throw std::invalid_argument(
                "observed must be a contiguous n x n float32 tensor on the device of the bins");
        }
        if (!options.sources.empty()) {
            throw std::invalid_argument("observed is read for runs over all pairs only");
        }
        options.observed_matrix = observed_matrix.data_ptr<float>();
    }
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::Result result;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        result = tenex_native::retry_device_memory([&] {
            return tenex_native::run_pipeline_bins(input, static_cast<int>(bins.size(0)), upstream, options);
        });
    }
    return result_dict(result, return_te, false, n_surrogates, false);
}

float numpy_pairwise_sum_tensor(
    const at::Tensor& values,
    bool squared_deviation,
    double center,
    int64_t target_major) {
    if (!values.is_cuda() || values.scalar_type() != at::kFloat ||
            values.dim() != 1 || !values.is_contiguous()) {
        throw std::invalid_argument(
            "values must be a contiguous one-dimensional float32 CUDA tensor");
    }
    const int device = values.device().index();
    c10::cuda::CUDAGuard guard(values.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    if (target_major > 0 && values.numel() != target_major * (target_major - 1)) {
        throw std::invalid_argument("target-major pair values of n variables are n (n - 1) values");
    }
    py::gil_scoped_release release;
    const tenex_native::DeviceCalls serial({device});
    return tenex_native::retry_device_memory([&] {
        if (target_major > 0) {
            return tenex_native::numpy_pairwise_sum_target_major(
                values.data_ptr<float>(), target_major, squared_deviation, static_cast<float>(center), device,
                upstream);
        }
        return tenex_native::numpy_pairwise_sum(
            values.data_ptr<float>(), values.numel(), squared_deviation,
            static_cast<float>(center), device, upstream);
    });
}

// The matrix and the optional source rows of the pair functions.
std::pair<const int64_t*, int64_t> pair_rows(const at::Tensor& matrix, const py::object& sources) {
    if (!matrix.is_cuda() || matrix.scalar_type() != at::kFloat || matrix.dim() != 2 ||
            matrix.size(0) != matrix.size(1) || !matrix.is_contiguous()) {
        throw std::invalid_argument("matrix must be a contiguous square float32 CUDA tensor");
    }
    if (sources.is_none()) return {nullptr, matrix.size(0)};
    const at::Tensor rows = sources.cast<at::Tensor>();
    if (!rows.is_cuda() || rows.device() != matrix.device() || rows.scalar_type() != at::kLong ||
            rows.dim() != 1 || !rows.is_contiguous()) {
        throw std::invalid_argument("sources must be a contiguous int64 tensor on the device of the matrix");
    }
    return {rows.data_ptr<int64_t>(), rows.numel()};
}

float numpy_pairwise_sum_pairs_tensor(
    const at::Tensor& matrix,
    py::object sources,
    bool squared_deviation,
    double center) {
    const auto rows = pair_rows(matrix, sources);
    const int device = matrix.device().index();
    c10::cuda::CUDAGuard guard(matrix.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    py::gil_scoped_release release;
    const tenex_native::DeviceCalls serial({device});
    return tenex_native::retry_device_memory([&] {
        return tenex_native::numpy_pairwise_sum_pairs(
            matrix.data_ptr<float>(), matrix.size(0), rows.first, rows.second, squared_deviation,
            static_cast<float>(center), device, upstream);
    });
}

py::object pair_candidates_tensor(
    const at::Tensor& matrix,
    py::object sources,
    double mean,
    double scale,
    double threshold,
    int64_t limit,
    bool planned) {
    const auto rows = pair_rows(matrix, sources);
    const int device = matrix.device().index();
    c10::cuda::CUDAGuard guard(matrix.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::PairCandidates found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::pair_candidates(
                matrix.data_ptr<float>(), matrix.size(0), rows.first, rows.second,
                static_cast<float>(mean), static_cast<float>(scale), static_cast<float>(threshold),
                device, upstream, limit, planned);
        });
    }
    if (found.exceeded) return py::none();
    if (found.count == 0) {
        const auto options = at::TensorOptions().device(matrix.device());
        return py::make_tuple(at::empty({0}, options.dtype(at::kLong)),
                              at::empty({0}, options.dtype(at::kFloat)));
    }
    return py::make_tuple(device_tensor(found.index, {found.count}, device),
                          device_tensor(found.z, {found.count}, device));
}

// The (pair indices, z-scores) tuple of found candidates (empty tensors for none), or None when they are more
// than the limit of the call.
py::object candidate_tuple(const tenex_native::PairCandidates& found, const at::Tensor& matrix, int device) {
    if (found.exceeded) return py::none();
    if (found.count == 0) {
        const auto options = at::TensorOptions().device(matrix.device());
        return py::make_tuple(at::empty({0}, options.dtype(at::kLong)),
                              at::empty({0}, options.dtype(at::kFloat)));
    }
    return py::make_tuple(device_tensor(found.index, {found.count}, device),
                          device_tensor(found.z, {found.count}, device));
}

py::object pair_candidates_float64_tensor(
    const at::Tensor& matrix,
    py::object sources,
    double pivot,
    double center,
    double scale,
    double threshold,
    int64_t limit,
    bool planned) {
    const auto rows = pair_rows(matrix, sources);
    const int device = matrix.device().index();
    c10::cuda::CUDAGuard guard(matrix.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::PairCandidates found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::pair_candidates_float64(
                matrix.data_ptr<float>(), matrix.size(0), rows.first, rows.second, pivot, center, scale,
                static_cast<float>(threshold), device, upstream, limit, planned);
        });
    }
    return candidate_tuple(found, matrix, device);
}

void check_float_vector(const at::Tensor& values) {
    if (!values.is_cuda() || values.scalar_type() != at::kFloat || values.dim() != 1 || !values.is_contiguous()) {
        throw std::invalid_argument("values must be a contiguous one-dimensional float32 CUDA tensor");
    }
}

std::vector<double> numpy_float64_block_sums_tensor(
    const at::Tensor& values,
    double pivot,
    double center,
    bool squared_deviation,
    int64_t block,
    int64_t target_major) {
    check_float_vector(values);
    const int device = values.device().index();
    c10::cuda::CUDAGuard guard(values.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    if (target_major > 0 && values.numel() != target_major * (target_major - 1)) {
        throw std::invalid_argument("target-major pair values of n variables are n (n - 1) values");
    }
    py::gil_scoped_release release;
    const tenex_native::DeviceCalls serial({device});
    return tenex_native::retry_device_memory([&] {
        if (target_major > 0) {
            return tenex_native::numpy_float64_block_sums_target_major(
                values.data_ptr<float>(), target_major, block, pivot, center, squared_deviation, device, upstream);
        }
        return tenex_native::numpy_float64_block_sums(
            values.data_ptr<float>(), values.numel(), block, pivot, center, squared_deviation, device, upstream);
    });
}

std::vector<double> numpy_float64_block_sums_pairs_tensor(
    const at::Tensor& matrix,
    py::object sources,
    double pivot,
    double center,
    bool squared_deviation,
    int64_t block) {
    const auto rows = pair_rows(matrix, sources);
    const int device = matrix.device().index();
    c10::cuda::CUDAGuard guard(matrix.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    py::gil_scoped_release release;
    const tenex_native::DeviceCalls serial({device});
    return tenex_native::retry_device_memory([&] {
        return tenex_native::numpy_float64_block_sums_pairs(
            matrix.data_ptr<float>(), matrix.size(0), rows.first, rows.second, block, pivot, center,
            squared_deviation, device, upstream);
    });
}

void float64_zscores_tensor(at::Tensor values, double pivot, double center, double scale) {
    check_float_vector(values);
    const int device = values.device().index();
    c10::cuda::CUDAGuard guard(values.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    py::gil_scoped_release release;
    const tenex_native::DeviceCalls serial({device});
    // (in place, with no allocation: not run again)
    tenex_native::float64_zscores(values.data_ptr<float>(), values.numel(), pivot, center, scale, device,
                                  upstream);
}

at::Tensor upper_tail_pvalues_tensor(const at::Tensor& z, bool fused_exp) {
    // (the stage of the launch reserve of the plans, kernel_stack_stage.h)
    const tenex_stack::StageEntry stage;
    if (!z.is_cuda() || z.scalar_type() != at::kFloat || z.dim() != 1 || !z.is_contiguous()) {
        throw std::invalid_argument("z must be a contiguous one-dimensional float32 CUDA tensor");
    }
    const int device = z.device().index();
    c10::cuda::CUDAGuard guard(z.device());
    refuse_unless_room("the float64 p-values", torch_segment_bytes(8 * z.numel()), device);
    at::Tensor out = at::empty({z.numel()}, z.options().dtype(at::kDouble));
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        tenex_native::retry_device_memory([&] {
            tenex_native::upper_tail_pvalues(z.data_ptr<float>(), z.numel(), fused_exp, out.data_ptr<double>(),
                                             device, upstream);
        });
    }
    return out;
}

// A CPU tensor that owns the values of a host vector (no copy).
template <typename T>
at::Tensor host_tensor(std::vector<T>&& values, at::ScalarType type) {
    auto* owner = new std::vector<T>(std::move(values));
    const int64_t count = static_cast<int64_t>(owner->size());
    if (count == 0) {
        delete owner;
        return at::empty({0}, at::TensorOptions().dtype(type));
    }
    return at::from_blob(owner->data(), {count}, [owner](void*) { delete owner; },
                         at::TensorOptions().dtype(type));
}

// The (selected ids, information) tuple of a BH selection: the ids on the device of `like`, or a CPU tensor
// when they did not fit the device memory (info 'host_ids').
py::tuple bh_tuple(tenex_native::BhSelection& found, const at::Tensor& like, int device) {
    at::Tensor selected = found.on_host
        ? host_tensor(std::move(found.host_ids), at::kLong)
        : found.count == 0
        ? at::empty({0}, like.options().dtype(at::kLong))
        : device_tensor(found.ids, {found.count}, device);
    py::dict info;
    info["cutoff"] = found.cutoff;
    info["rank"] = found.rank;
    info["below_fdr"] = found.below_fdr;
    info["sorted"] = found.sorted;
    info["largest_sort"] = found.largest_sort;
    info["stored"] = found.stored;
    info["host_ids"] = found.on_host;
    return py::make_tuple(selected, info);
}

py::tuple bh_select_tensor(const at::Tensor& z, py::object ids, int64_t m, double fdr, bool fused_exp,
                           int64_t gather_limit) {
    if (!z.is_cuda() || z.scalar_type() != at::kFloat || z.dim() != 1 || !z.is_contiguous()) {
        throw std::invalid_argument("z must be a contiguous one-dimensional float32 CUDA tensor");
    }
    const int64_t* id_data = nullptr;
    at::Tensor id_tensor;
    if (!ids.is_none()) {
        id_tensor = ids.cast<at::Tensor>();
        if (!id_tensor.is_cuda() || id_tensor.device() != z.device() || id_tensor.scalar_type() != at::kLong ||
                id_tensor.dim() != 1 || !id_tensor.is_contiguous() || id_tensor.numel() != z.numel()) {
            throw std::invalid_argument("ids must be a contiguous int64 tensor of the length of z on its device");
        }
        id_data = id_tensor.data_ptr<int64_t>();
    }
    const int device = z.device().index();
    c10::cuda::CUDAGuard guard(z.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::BhSelection found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::bh_select(z.data_ptr<float>(), id_data, z.numel(), m, fdr, fused_exp, device,
                                           upstream, gather_limit);
        });
    }
    return bh_tuple(found, z, device);
}

// The z-score moments of a Python tuple: (mean, scale) for the float32 z-scores, (pivot, center, scale) for those
// computed in float64.
tenex_native::ZScoreMoments zscore_moments(const py::tuple& moments) {
    tenex_native::ZScoreMoments result;
    if (moments.size() == 2) {
        result.center = moments[0].cast<double>();
        result.scale = moments[1].cast<double>();
    } else if (moments.size() == 3) {
        result.float64 = true;
        result.pivot = moments[0].cast<double>();
        result.center = moments[1].cast<double>();
        result.scale = moments[2].cast<double>();
    } else {
        throw std::invalid_argument("moments must be (mean, scale) or (pivot, center, scale)");
    }
    return result;
}

py::tuple bh_select_pairs_tensor(const at::Tensor& matrix, py::object sources, const py::tuple& moments, double fdr,
                                 bool fused_exp, int64_t gather_limit) {
    const auto rows = pair_rows(matrix, sources);
    const tenex_native::ZScoreMoments checked = zscore_moments(moments);
    const int device = matrix.device().index();
    c10::cuda::CUDAGuard guard(matrix.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::BhSelection found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::bh_select_pairs(matrix.data_ptr<float>(), matrix.size(0), rows.first, rows.second,
                                                 checked, fdr, fused_exp, device, upstream, gather_limit);
        });
    }
    return bh_tuple(found, matrix, device);
}

py::tuple bh_select_values_tensor(const at::Tensor& values, const py::tuple& moments, double fdr, bool fused_exp,
                                  int64_t gather_limit, int64_t target_major) {
    check_float_vector(values);
    const tenex_native::ZScoreMoments checked = zscore_moments(moments);
    const int device = values.device().index();
    c10::cuda::CUDAGuard guard(values.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::BhSelection found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::bh_select_values(values.data_ptr<float>(), values.numel(), checked, fdr, fused_exp,
                                                  device, upstream, gather_limit, target_major);
        });
    }
    return bh_tuple(found, values, device);
}

py::object value_candidates_tensor(const at::Tensor& values, const py::tuple& moments, double threshold,
                                   int64_t limit, bool planned, int64_t target_major) {
    check_float_vector(values);
    const tenex_native::ZScoreMoments checked = zscore_moments(moments);
    const int device = values.device().index();
    c10::cuda::CUDAGuard guard(values.device());
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::PairCandidates found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::value_candidates(values.data_ptr<float>(), values.numel(), checked,
                                                  static_cast<float>(threshold), device, upstream, limit, planned,
                                                  target_major);
        });
    }
    return candidate_tuple(found, values, device);
}

py::object dpi_removed_tensor(
    const at::Tensor& sources,
    const at::Tensor& targets,
    const at::Tensor& values,
    int n_vars,
    double trim_threshold,
    bool statistics,
    int device_index) {
    // (the stage of the launch reserve of the plans, kernel_stack_stage.h)
    const tenex_stack::StageEntry stage;
    const bool host = !sources.is_cuda();
    if (host ? (targets.is_cuda() || values.is_cuda())
             : (sources.device() != targets.device() || sources.device() != values.device())) {
        throw std::invalid_argument("sources, targets and values must be on one CUDA device or all in host memory");
    }
    if (sources.dim() != 1 || targets.dim() != 1 || values.dim() != 1 ||
        sources.size(0) != targets.size(0) || sources.size(0) != values.size(0)) {
        throw std::invalid_argument("sources, targets and values must be vectors of one length");
    }
    // int32 edges are read as they are, other integer types as int64 (on the device) or int32 (host copies)
    tenex_native::DpiEdgeArrays edges;
    at::Tensor s;
    at::Tensor t;
    if (host) {
        s = sources.to(at::kInt).contiguous();
        t = targets.to(at::kInt).contiguous();
    } else {
        edges.wide = sources.scalar_type() != at::kInt || targets.scalar_type() != at::kInt;
        // (the copies of the edges that the call reads, before any work)
        const int64_t count = sources.size(0);
        const auto copy_bytes = [&](const at::Tensor& tensor, at::ScalarType type) {
            return tensor.scalar_type() != type || !tensor.is_contiguous()
                ? torch_segment_bytes(count * static_cast<int64_t>(c10::elementSize(type))) : int64_t{0};
        };
        const at::ScalarType index_type = edges.wide ? at::kLong : at::kInt;
        const c10::cuda::CUDAGuard copy_guard(sources.device());
        refuse_unless_room("the copies of the edges for DPI",
                           copy_bytes(sources, index_type) + copy_bytes(targets, index_type) +
                               copy_bytes(values, at::kFloat),
                           static_cast<int>(sources.device().index()));
        s = (edges.wide ? sources.to(at::kLong) : sources).contiguous();
        t = (edges.wide ? targets.to(at::kLong) : targets).contiguous();
    }
    const at::Tensor v32 = values.to(at::kFloat).contiguous();
    edges.sources = s.data_ptr();
    edges.targets = t.data_ptr();
    edges.values = v32.data_ptr<float>();
    edges.count = s.size(0);
    edges.host = host;
    int device = 0;
    if (host) {
        device = device_index >= 0 ? device_index : static_cast<int>(c10::cuda::current_device());
    } else {
        device = sources.device().index();
        if (device_index >= 0 && device_index != device) {
            throw std::invalid_argument("device names another device than the one of the edges");
        }
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    void* upstream = at::cuda::getCurrentCUDAStream(device).stream();
    tenex_native::DpiResult found;
    {
        py::gil_scoped_release release;
        const tenex_native::DeviceCalls serial({device});
        // The threshold as float32, as torch adds a Python float to a float32 tensor.
        found = tenex_native::retry_device_memory([&] {
            return tenex_native::dpi_removed_edges(edges, n_vars, static_cast<float>(trim_threshold), device,
                                                   upstream, statistics);
        });
    }
    at::Tensor removed = host
        ? host_tensor(std::move(found.removed_host), at::kByte).view(at::kBool)
        : device_tensor(found.removed, {std::max<int64_t>(edges.count, 1)}, device)
              .narrow(0, 0, edges.count).view(at::kBool);
    if (!statistics) return py::cast(removed);
    py::dict counts;
    for (const auto& [name, value] : found.counts) counts[py::str(name)] = value;
    return py::make_tuple(removed, counts);
}

}  // namespace

// The cuSOLVER handle of PyTorch for the current device and stream (at::cuda::getCurrentCUDASolverDnHandle, the handle
// that torch.linalg uses), so that no other handle is made. It lives in the linear algebra library of PyTorch
// (libtorch_cuda_linalg), which PyTorch loads at its first CUDA linear algebra call; when it has not been loaded yet it
// is loaded here from the directory of libtorch_cuda, as PyTorch loads it.
cusolverDnHandle_t torch_solver_handle() {
#if defined(_WIN32)
    // (Windows: the linear algebra of PyTorch is part of torch_cuda.dll, which the extension links)
    return at::cuda::getCurrentCUDASolverDnHandle();
#else
    using Getter = cusolverDnHandle_t (*)();
    static const Getter getter = [] {
        const char* symbol = "_ZN2at4cuda28getCurrentCUDASolverDnHandleEv";
        void* found = dlsym(RTLD_DEFAULT, symbol);
        if (found == nullptr) {
            Dl_info info{};
            if (dladdr(reinterpret_cast<void*>(&at::cuda::getCurrentCUDABlasHandle), &info) != 0 &&
                info.dli_fname != nullptr) {
                std::string path(info.dli_fname);
                path = path.substr(0, path.rfind('/') + 1) + "libtorch_cuda_linalg.so";
                if (void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL)) found = dlsym(library, symbol);
            }
        }
        TORCH_CHECK(found != nullptr, "the cuSOLVER handle of PyTorch (at::cuda::getCurrentCUDASolverDnHandle in "
                    "libtorch_cuda_linalg) is not available");
        return reinterpret_cast<Getter>(found);
    }();
    return getter();
#endif
}

// The bytes of the device workspace that the LU factorization of an n x n matrix (cusolverDn<S|D>getrf, as
// torch.linalg.lu_factor_ex calls it on one matrix) takes on CUDA device `device`: cusolverDn<S|D>getrf_bufferSize on
// the cuSOLVER handle of PyTorch, in elements of the matrix.
int64_t getrf_workspace_bytes(int64_t n, const py::object& dtype, int64_t device) {
    TORCH_CHECK_VALUE(n >= 1 && n <= INT_MAX, "n must be between 1 and 2^31 - 1, got ", n);
    const py::module_ torch_module = py::module_::import("torch");
    const bool single = dtype.is(torch_module.attr("float32"));
    TORCH_CHECK_VALUE(single || dtype.is(torch_module.attr("float64")),
                      "getrf_workspace_bytes takes torch.float32 or torch.float64");
    // (the handle of PyTorch for the device, made at its first use there: one call at a time on it, DeviceCalls)
    py::gil_scoped_release release;
    const tenex_native::DeviceCalls serial({static_cast<int>(device)});
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    // (the handle of PyTorch is made at its first use by this thread: refused before when the device cannot hold it,
    // solver_handle_room.h)
    tenex_code::require_torch_solver_handle_room("the LU factorization of PyTorch");
    const cusolverDnHandle_t handle = torch_solver_handle();
    tenex_code::note_torch_solver_handle();
    const int rows = static_cast<int>(n);
    int lwork = 0;
    const cusolverStatus_t status = single
        ? cusolverDnSgetrf_bufferSize(handle, rows, rows, nullptr, rows, &lwork)
        : cusolverDnDgetrf_bufferSize(handle, rows, rows, nullptr, rows, &lwork);
    TORCH_CHECK(status == CUSOLVER_STATUS_SUCCESS, "cusolverDn", single ? "S" : "D",
                "getrf_bufferSize failed with status ", static_cast<int>(status));
    return static_cast<int64_t>(lwork) * (single ? 4 : 8);
}
// One native call at a time on each device: the lease table of tenex._ext.device_leases, which the module init attaches
// to (device_calls_api.h).
tenex_native::DeviceCalls::DeviceCalls(std::vector<int> devices) : token_(tenex_device_calls::take(devices)) {}

tenex_native::DeviceCalls::~DeviceCalls() { tenex_device_calls::give_back(token_); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(module);
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(module, true, true);
    tenex_device_calls::attach();         // the lease table of the process (DeviceCalls)
    // (the cache of PyTorch of the current device, only when that device holds segments without a tensor: the plans
    // call it when the free memory does not hold the allocations of a stage; tnx_pt::memory::release_cache_for)
    tenex_native::release_cached_device_memory = [] {
        tnx_pt::memory::release_cache_for(c10::cuda::current_device(), 1);
    };
    py::register_exception<tenex_native::BinsDoNotFit>(module, "BinsDoNotFitError", PyExc_MemoryError);
    // The refusals of the plans (a least unit that does not fit the memory that the plans may take): typed, so that the
    // retry of a Python stage (tenex._memory_plan.is_memory_refusal, which tenex.native registers them with) tells them
    // from other ValueErrors and RuntimeErrors.
    py::register_exception<tenex_native::RefusedArgument>(module, "PlanRefusalError", PyExc_ValueError);
    py::register_exception<tenex_native::RefusedRuntime>(module, "PlanRefusalRuntimeError", PyExc_RuntimeError);
    // A device that ran out of memory also with the least pieces of a stage (retry_device_memory): an out-of-memory
    // error of PyTorch, which the Python stages answer as theirs.
    py::register_exception<tenex_native::DeviceOutOfMemory>(
        module, "DeviceOutOfMemoryError", py::module_::import("torch").attr("OutOfMemoryError"));
    // The final error of retry_device_memory (its least piece does not fit also with the smallest plans): a refusal of
    // the plans and an out-of-memory error at once, tenex._memory_plan.MemoryRetryRefusal (a MemoryRefusal and a
    // torch.OutOfMemoryError), which the retry of a Python stage takes as a refusal. Registered after
    // DeviceOutOfMemoryError and local to the module, so that its translator comes first.
    py::register_local_exception<tenex_native::RetryRefusal>(
        module, "MemoryRetryRefusal", py::module_::import("tenex._memory_plan").attr("MemoryRetryRefusal").ptr());
    module.def(
        "binning_bytes",
        [](int64_t genes, int64_t n_time, int64_t row_length, size_t input_bytes, bool dense, int binning_mode,
           int binarization_mode, int num_bins, float kp, py::object sources) {
            tenex_native::Options options;
            options.binning_mode = binning_mode;
            options.binarization_mode = binarization_mode;
            options.num_bins = num_bins;
            options.kp = kp;
            if (!sources.is_none()) options.sources = sources.cast<std::vector<int32_t>>();
            return tenex_native::binning_need_bytes(options, genes, n_time, row_length, input_bytes, dense);
        },
        py::arg("genes"), py::arg("n_time"), py::arg("row_length"), py::arg("input_bytes") = 0, py::arg("dense") = true,
        py::arg("binning_mode") = 0, py::arg("binarization_mode") = -1, py::arg("num_bins") = 0, py::arg("kp") = 0.5f,
        py::arg("sources") = py::none(),
        "The device bytes that the binning of `genes` genes needs at least (for the tests and the routes).");
    module.def("bin_only", &bin_only, py::arg("data"), py::arg("binning_mode") = 0, py::arg("binarization_mode") = -1,
               py::arg("num_bins") = 0, py::arg("quantile") = 0.5, py::arg("kp") = 0.5f, py::arg("tau") = 1,
               py::arg("coarsening") = true, py::arg("bin_max_fix") = 0, py::arg("device") = 0,
               "The binning stage alone: the dense bins before coarsening, their counts and the largest counts "
               "(for the tests of the binning plans).");
    module.def("te_stage_bytes", &tenex_native::te_stage_need_bytes, py::arg("n_vars"), py::arg("n_sources"),
               py::arg("n_time"), py::arg("n_components") = 1, py::arg("tau") = 1, py::arg("bin_max_alg") = 0,
               py::arg("bin_max") = 0, py::arg("wide") = false, py::arg("return_te") = true,
               "The device bytes of the TE stage of a run with these final bins (for the tests of the routes).");
    module.def(
        "kernel_stack_frame",
        [](int device) {
            // (it loads the kernels of the extension on the device: one call at a time on it, DeviceCalls)
            py::gil_scoped_release release;
            const tenex_native::DeviceCalls serial({device});
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            return static_cast<int64_t>(tenex_stack::registered_frame_bytes());
        },
        py::arg("device") = 0,
        "The largest stack frame of the CUDA kernels of this extension on a device (kernel_stack.h; for the tests).");
    module.def(
        "kernel_stack_growth",
        [](int device) {
            // (it loads the kernels of the extension on the device: one call at a time on it, DeviceCalls)
            py::gil_scoped_release release;
            const tenex_native::DeviceCalls serial({device});
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            return static_cast<int64_t>(tenex_stack::kernel_stack_growth());
        },
        py::arg("device") = 0,
        "What a launch of a kernel of this extension may still add to the stack reservation of a device, the launch "
        "reserve of its plans (kernel_stack.h; for the tests).");
    module.def(
        "stage_stack_growth",
        [](int device, int64_t groups) {
            // (it loads the kernels of the extension on the device: one call at a time on it, DeviceCalls)
            py::gil_scoped_release release;
            const tenex_native::DeviceCalls serial({device});
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            return static_cast<int64_t>(tenex_stack::kernel_stack_growth(static_cast<unsigned>(groups)));
        },
        py::arg("device"), py::arg("groups"),
        "The launch reserve of a stage that launches the kernels of the stack groups `groups` (a mask of "
        "stack_groups; kernel_stack_stage.h; for the tests).");
    // The stage state of the launch reserve (kernel_stack_bindings.h; for the tests).
    tenex_stack::define_stage_bindings(module, +[](int64_t device) -> int64_t {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::stage_kernel_stack_growth());
    });
    module.def(
        "stack_groups",
        [] {
            py::dict groups;
            groups["kmeans"] = tenex_stack::groups::kNativeKmeans;
            return groups;
        },
        "The stack groups of the kernels of this extension by name (kernel_stack_stage.h; for the tests).");
    module.def("thread_join_counts", [] { return tenex_threads::thread_join_counts(); },
               "The threads that the pools of this extension started and joined in this process so far, (started, joined): after a call that returned or raised, every started thread was joined (for the tests).");
    module.def("allocation_count", [] { return tenex_native::allocation_count(); },
               "The device allocations of this extension in this process so far: fail_allocation_at(n) makes the n-th "
               "of them fail once with DeviceOutOfMemoryError, which the call answers with smaller plans (for the "
               "tests).");
    module.def("fail_allocation_at", [](int64_t index, bool every) { tenex_native::fail_allocation_at(index, every); },
               py::arg("index"), py::arg("every") = false,
               "Makes the device allocation of this number (allocation_count) fail with DeviceOutOfMemoryError, and "
               "with every=True each later one too (0: none; for the tests).");
    module.def("fail_allocation_with_error_at",
               [](int64_t index) { tenex_native::fail_allocation_with_error_at(index); }, py::arg("index"),
               "Makes the device allocation of this number fail with a RuntimeError that is not one for memory, as a "
               "CUDA error is (0: none; for the tests).");
    module.def(
        "retry_harness",
        [](const std::vector<std::tuple<int, int, int>>& devices) {
            // (for the tests) retry_device_memory of a call that, for each (device, out_of_memory_above,
            // refuse_below), runs out of memory on that device while its share is above the first bound and refuses
            // below the second one: the shares of every attempt and the outcome
            std::vector<std::vector<int>> attempts;
            std::string outcome = "returned";
            try {
                tenex_native::retry_device_memory([&] {
                    std::vector<int> shares;
                    for (const auto& [device, above, below] : devices) {
                        shares.push_back(tenex_native::plan_share(device));
                    }
                    attempts.push_back(shares);
                    for (const auto& [device, above, below] : devices) {
                        const int share = tenex_native::plan_share(device);
                        if (share > above) throw tenex_native::DeviceOutOfMemory("harness: out of memory", device);
                        if (share < below) {
                            tenex_native::RefusedRuntime refusal("harness: refused");
                            refusal.device = device;
                            throw refusal;
                        }
                    }
                    return 0;
                });
            } catch (const std::exception& error) {
                outcome = error.what();
            }
            return py::make_tuple(attempts, outcome);
        },
        py::arg("devices"));
    module.def("_call_held_probe_begin", [](size_t own_bytes) { tenex_native::call_held_probe_begin(own_bytes); },
               "(tests) Begins a call memory on the current device and holds a device buffer of own_bytes.");
    module.def("_call_held_probe_read", [] { return tenex_native::call_held_probe_read(); },
               "(tests) The memory that the call of _call_held_probe_begin holds now (call_held_bytes); frees it.");
    module.def(
        "held_free_blocks",
        [](int64_t device) {
            // the free blocks of the segments of the PyTorch allocator on `device` and its current stream that hold
            // tensors (a block active in the segment: allocated, or freed and waiting for its stream), by pool:
            // (small, large), as tenex._memory_plan.held_free_blocks reads them from torch.cuda.memory_snapshot, in
            // C++, without the Python objects of a snapshot (8 us a segment on the RTX 2080 Ti host: 2.4 ms at 300)
            py::list small, large;
            const auto index = static_cast<c10::DeviceIndex>(device);
            // (the allocator of PyTorch is set up before its snapshot is read, as every read of it in the extensions)
            tnx_pt::memory::ensure_cuda_allocator();
            const auto info = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
            const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(index).stream();
            for (const auto& segment : info.segments) {
                if (segment.device != index || segment.stream != stream) continue;
                bool holds = false;
                for (const auto& block : segment.blocks) holds = holds || block.active;
                if (!holds) continue;
                for (const auto& block : segment.blocks)
                    if (!block.allocated && !block.active)
                        (segment.is_large ? large : small).append(static_cast<int64_t>(block.size));
            }
            return py::make_tuple(small, large);
        },
        py::arg("device"),
        "The free blocks of the segments of the PyTorch allocator on a CUDA device and its current stream that hold "
        "tensors, by pool (small, large): the held free blocks of the plans (tenex._memory_plan.plan_free_blocks).");
    module.def("memory_retries", [] { return tenex_native::memory_retry_count(); },
               "The calls of this extension in this process that ran again with smaller plans after a device ran out "
               "of memory (for the tests).");
    module.def(
        "solver_handle_need",
        [](int64_t device) {
            return static_cast<int64_t>(tenex_code::solver_handle_need(static_cast<int>(device)));
        },
        py::arg("device"),
        "The free memory that a cuSOLVER handle asks for on CUDA device `device` before it is made: the measured size "
        "of a handle for its architecture and two pages (solver_handle_room.h).");
    module.def("getrf_workspace_bytes", &getrf_workspace_bytes, py::arg("n"), py::arg("dtype"), py::arg("device"),
               "The bytes of the device workspace of the LU factorization of an n x n matrix of dtype (torch.float32 "
               "or torch.float64) on CUDA device `device`, as torch.linalg.lu_factor_ex takes it: "
               "cusolverDn<S|D>getrf_bufferSize on the cuSOLVER handle of PyTorch.");
    module.def(
        "plannable_bytes",
        [](int binning_mode) {
            // (binning_mode >= 0: inside the stage of the binning of that mode, whose launch reserve counts only the
            // kernels it launches; kernel_stack_stage.h. Else outside any stage: every kernel of the extension.)
            std::optional<tenex_stack::StageKernels> stage;
            if (binning_mode >= 0) stage.emplace(tenex_native::binning_stack_groups(binning_mode));
            return tenex_native::plannable_bytes();
        },
        py::arg("binning_mode") = -1,
        "The device memory that the binning of all genes may count on now (for the tests): with binning_mode, in the "
        "stage of the binning of that mode (its launch reserve), else with the launch reserve of every kernel of the "
        "extension.");
    module.def(
        "allocation_bytes", [](const std::vector<size_t>& sizes) { return tenex_native::allocation_bytes(sizes); },
        py::arg("sizes"),
        "The device bytes that the memory plans count for cudaMalloc allocations of these sizes (for the tests).");
    module.def(
        "release_upload_rings",
        [] {
            py::gil_scoped_release unlocked;
            return tenex_native::release_upload_rings();
        },
        "Free the page-locked upload rings that the process keeps for its devices; returns how many were let go.");
    module.def(
        "upload_ring_stats",
        [] {
            const tenex_native::UploadRingStats stats = tenex_native::upload_ring_stats();
            py::dict out;
            out["made"] = stats.made;
            out["freed"] = stats.freed;
            out["kept"] = stats.kept;
            return out;
        },
        "The upload rings made and freed in this process (each registers and unregisters its host pages once) and "
        "the rings kept now (for the tests).");
    module.def(
        "last_binning_plan",
        [] {
            const tenex_native::BinningPlanStats stats = tenex_native::last_binning_plan_stats();
            py::dict out;
            out["chunk_genes"] = stats.chunk_genes;
            out["wave_genes"] = stats.wave_genes;
            out["dense_bytes"] = stats.dense_bytes;
            out["group_genes"] = stats.group_genes;
            return out;
        },
        "The input chunks of the last chunked FSBW-L discretizer of the calling thread, or the mapping group of its "
        "whole-copy route (for the tests).");
    module.def(
        "last_class_plan",
        [] {
            const tenex_native::ClassPlanStats stats = tenex_native::last_class_plan_stats();
            py::dict out;
            out["passes"] = stats.passes;
            out["listed_sources"] = stats.listed_sources;
            out["list_candidates"] = stats.list_candidates;
            out["listed_targets"] = stats.listed_targets;
            return out;
        },
        "The list plan of the last class execution of the calling thread (for the tests).");
    bind_network_workflow(module);
    module.def(
        "run",
        &run_native,
        py::arg("data"),
        py::arg("binning_mode") = 0,
        py::arg("binarization_mode") = -1,
        py::arg("num_bins") = 0,
        py::arg("quantile") = 0.5,
        py::arg("device") = 0,
        py::arg("kp") = 0.5f,
        py::arg("tau") = 1,
        py::arg("coarsening") = true,
        py::arg("bin_max_fix") = 0,
        py::arg("sources") = py::none(),
        py::arg("fdr") = 0.01,
        py::arg("dpi") = true,
        py::arg("trim_threshold") = 0.0f,
        py::arg("n_surrogates") = 0,
        py::arg("seed") = 42,
        py::arg("n_strata") = 10,
        py::arg("min_distinct") = 10,
        py::arg("return_te") = true,
        py::arg("return_bins") = false,
        py::arg("compute_network") = false,
        py::arg("device_outputs") = false,
        py::arg("return_pair_te") = false,
        py::arg("cell_order") = py::none(),
        py::arg("samples_first") = false,
        py::arg("segments") = py::none(),
        py::arg("mirror") = false,
        py::arg("mirror_auto") = false,
        "Run the device-resident TENEX native pipeline from a NumPy input. With "
        "device_outputs, the dense outputs are CUDA tensors that stay on the device. With "
        "return_pair_te (compute_network=False), 'te_pairs' holds the values of the computed pairs. "
        "compute_network=True adds the pooled surrogate test, BH, DPI and the edges, and needs n_surrogates "
        "in [3, 1024]. cell_order (indices of the selected cells, in order) and samples_first (a cell-by-gene "
        "matrix) gather the rows of a dense matrix on the host as the stages read them.");
    module.def(
        "run_multi_te",
        &run_native_multi_te,
        py::arg("data"),
        py::arg("devices"),
        py::arg("binning_mode") = 0,
        py::arg("binarization_mode") = -1,
        py::arg("num_bins") = 0,
        py::arg("quantile") = 0.5,
        py::arg("kp") = 0.5f,
        py::arg("tau") = 1,
        py::arg("coarsening") = true,
        py::arg("bin_max_fix") = 0,
        py::arg("sources") = py::none(),
        py::arg("return_bins") = false,
        py::arg("segments") = py::none(),
        "Compute one TE matrix across native CUDA workers without Python-side intermediates.");
    module.def(
        "run_device",
        &run_native_device,
        py::arg("data"),
        py::arg("pseudotime") = py::none(),
        py::arg("selector") = py::none(),
        py::arg("binning_mode") = 0,
        py::arg("binarization_mode") = -1,
        py::arg("num_bins") = 0,
        py::arg("quantile") = 0.5,
        py::arg("kp") = 0.5f,
        py::arg("tau") = 1,
        py::arg("coarsening") = true,
        py::arg("bin_max_fix") = 0,
        py::arg("sources") = py::none(),
        py::arg("fdr") = 0.01,
        py::arg("dpi") = true,
        py::arg("trim_threshold") = 0.0f,
        py::arg("n_surrogates") = 0,
        py::arg("seed") = 42,
        py::arg("n_strata") = 10,
        py::arg("min_distinct") = 10,
        py::arg("return_te") = true,
        py::arg("return_bins") = false,
        py::arg("compute_network") = false,
        py::arg("device_outputs") = false,
        py::arg("return_pair_te") = false,
        py::arg("mirror") = false,
        py::arg("mirror_auto") = false,
        "Run the native pipeline on a CUDA gene-by-cell tensor. With a pseudotime "
        "and/or selector, the cells are selected, ordered and gathered on the device. "
        "compute_network=True adds the pooled surrogate test (n_surrogates in [3, 1024]). With "
        "return_pair_te (compute_network=False), 'te_pairs' holds the values of the computed pairs as in run.");
    module.def(
        "run_bins",
        &run_native_bins,
        py::arg("bins"),
        py::arg("n_per_var"),
        py::arg("bin_max_alg"),
        py::arg("tau") = 1,
        py::arg("sources") = py::none(),
        py::arg("fdr") = 0.01,
        py::arg("dpi") = false,
        py::arg("trim_threshold") = 0.0f,
        py::arg("n_surrogates") = 0,
        py::arg("seed") = 42,
        py::arg("n_strata") = 10,
        py::arg("min_distinct") = 10,
        py::arg("return_te") = true,
        py::arg("compute_network") = false,
        py::arg("device_outputs") = true,
        py::arg("observed") = py::none(),
        py::arg("segments") = py::none(),
        py::arg("mirror") = false,
        py::arg("mirror_auto") = false,
        "The native pipeline after binning, from the final uint8 bins of an earlier run "
        "on the device (TE, and with compute_network=True the pooled surrogate test with n_surrogates in "
        "[3, 1024], BH, DPI and the edges). observed: the TE matrix "
        "of that run (n x n float32 on the device of the bins), read instead of a TE pass over the bins.");
    module.def(
        "numpy_pairwise_sum",
        &numpy_pairwise_sum_tensor,
        py::arg("values"),
        py::arg("squared_deviation") = false,
        py::arg("center") = 0.0,
        py::arg("target_major") = 0,
        "numpy.add.reduce of a float32 CUDA vector, bit for bit (numpy pairwise "
        "summation). With squared_deviation, the sum of (value - center)^2 in float32. With target_major = n > 0, "
        "the vector holds the n (n - 1) pair values of a run without sources (target by target) and they are "
        "summed in place in the pair order of build_pairs.");
    module.def(
        "numpy_pairwise_sum_pairs",
        &numpy_pairwise_sum_pairs_tensor,
        py::arg("matrix"),
        py::arg("sources") = py::none(),
        py::arg("squared_deviation") = false,
        py::arg("center") = 0.0,
        "numpy.add.reduce of the pair values (off-diagonal entries of the source rows, row by row) of a "
        "square float32 CUDA matrix, bit for bit, read in place.");
    module.def(
        "pair_candidates",
        &pair_candidates_tensor,
        py::arg("matrix"),
        py::arg("sources"),
        py::arg("mean"),
        py::arg("scale"),
        py::arg("threshold"),
        py::arg("limit") = -1,
        py::arg("planned") = false,
        "(pair indices, z-scores) of the pairs whose float32 z-score (value - mean) / scale is above the "
        "threshold, in ascending pair order, on the device of the matrix. None when there are more of them than "
        "a limit that is not negative (counted only, nothing allocated), or with planned when they and the ids "
        "of their selection (20 bytes each) do not fit the device memory that is plannable then.");
    module.def(
        "pair_candidates_float64",
        &pair_candidates_float64_tensor,
        py::arg("matrix"),
        py::arg("sources"),
        py::arg("pivot"),
        py::arg("center"),
        py::arg("scale"),
        py::arg("threshold"),
        py::arg("limit") = -1,
        py::arg("planned") = false,
        "pair_candidates with the float32 z-scores float32(((value - pivot) - center) / scale) computed in "
        "float64 (the z-scores of tenex.inference._float64_zscores).");
    module.def(
        "numpy_float64_block_sums",
        &numpy_float64_block_sums_tensor,
        py::arg("values"),
        py::arg("pivot"),
        py::arg("center") = 0.0,
        py::arg("squared_deviation") = false,
        py::arg("block") = int64_t{1} << 20,
        py::arg("target_major") = 0,
        "numpy.add.reduce of the float64 values value - pivot (with squared_deviation ((value - pivot) - "
        "center)^2) of each block of `block` consecutive values of a float32 CUDA vector, bit for bit, as a list "
        "(target_major as in numpy_pairwise_sum).");
    module.def(
        "numpy_float64_block_sums_pairs",
        &numpy_float64_block_sums_pairs_tensor,
        py::arg("matrix"),
        py::arg("sources"),
        py::arg("pivot"),
        py::arg("center") = 0.0,
        py::arg("squared_deviation") = false,
        py::arg("block") = int64_t{1} << 20,
        "numpy_float64_block_sums of the pair values of a square float32 CUDA matrix, read in place.");
    module.def(
        "float64_zscores",
        &float64_zscores_tensor,
        py::arg("values"),
        py::arg("pivot"),
        py::arg("center"),
        py::arg("scale"),
        "Writes float32(((value - pivot) - center) / scale), computed in float64, over the values of a "
        "contiguous float32 CUDA vector.");
    module.def(
        "runtime_device",
        []() {
            int device = -1;
            const cudaError_t status = cudaGetDevice(&device);
            if (status != cudaSuccess) {
                cudaGetLastError();
                throw std::runtime_error(std::string("cudaGetDevice failed: ") + cudaGetErrorString(status));
            }
            return device;
        },
        "The current device of the CUDA runtime for the calling thread (cudaGetDevice). PyTorch can record another "
        "one after a restore that makes no context (torch.cuda.device on exit).");
    module.def(
        "host_exp_variant",
        &tenex_native::host_exp_variant,
        "Build of the exp of the C library of this process: 1 with fused multiply-adds, 0 without, -1 other.");
    module.def(
        "cgroup_room",
        [](const std::string& proc_cgroup, const std::string& sys_root) -> py::object {
            const int64_t room = tenex_native::cgroup_room(proc_cgroup, sys_root);
            return room < 0 ? py::object(py::none()) : py::object(py::int_(room));
        },
        py::arg("proc_cgroup") = "/proc/self/cgroup",
        py::arg("sys_root") = "/sys/fs/cgroup",
        "The memory that the cgroup limits of a process leave (the rule of the store choice of the pooled test: "
        "the limit minus the usage without the reclaimable file cache), or None without a limit.");
    module.def(
        "upper_tail_pvalues",
        &upper_tail_pvalues_tensor,
        py::arg("z"),
        py::arg("fused_exp"),
        "1.0 - scipy.stats.norm.cdf(z) of float32 CUDA z-scores (float64, bit for bit with the exp build "
        "fused_exp of the process).");
    module.def(
        "bh_select",
        &bh_select_tensor,
        py::arg("z"),
        py::arg("ids"),
        py::arg("m"),
        py::arg("fdr"),
        py::arg("fused_exp"),
        py::arg("gather_limit") = 0,
        "(ids, info): the Benjamini-Hochberg selection of tenex.inference.fdr_select_cpu on z-score candidates "
        "out of m tests, the ids (or positions when ids is None) of the kept candidates in candidate order (on the "
        "device, or a CPU tensor when they do not fit the device memory that is plannable then: info 'host_ids'). At "
        "most gather_limit p-values (when not positive: as many as the free device memory and the available host memory hold) are gathered and sorted at a time to find the cutoff "
        "(info: 'sorted' over all gathers, 'largest_sort' the largest one).");
    module.def(
        "bh_select_pairs",
        &bh_select_pairs_tensor,
        py::arg("matrix"),
        py::arg("sources"),
        py::arg("moments"),
        py::arg("fdr"),
        py::arg("fused_exp"),
        py::arg("gather_limit") = 0,
        "(pair indices, info): bh_select over every pair of a square float32 CUDA matrix (the pairs of "
        "numpy_pairwise_sum_pairs), with the z-scores of moments ((mean, scale) in float32, or (pivot, center, "
        "scale) in float64) computed from the pair values in place: no copy of the values and no candidates.");
    module.def(
        "bh_select_values",
        &bh_select_values_tensor,
        py::arg("values"),
        py::arg("moments"),
        py::arg("fdr"),
        py::arg("fused_exp"),
        py::arg("gather_limit") = 0,
        py::arg("target_major") = 0,
        "(positions, info): bh_select_pairs for a contiguous float32 CUDA vector of pair values, read in place "
        "(target_major as in numpy_pairwise_sum: the positions are those of build_pairs).");
    module.def(
        "value_candidates",
        &value_candidates_tensor,
        py::arg("values"),
        py::arg("moments"),
        py::arg("threshold"),
        py::arg("limit") = -1,
        py::arg("planned") = false,
        py::arg("target_major") = 0,
        "(positions, z-scores) of the pair values of a contiguous float32 CUDA vector whose z-score (moments as "
        "in bh_select_values) is above the threshold, in ascending order, read in place (target_major as in "
        "bh_select_values). None when there are more of them than a limit that is not negative, or with planned "
        "when they do not fit as in pair_candidates.");
    module.def(
        "dpi_removed",
        &dpi_removed_tensor,
        py::arg("sources"),
        py::arg("targets"),
        py::arg("values"),
        py::arg("n_vars"),
        py::arg("trim_threshold") = 0.0,
        py::arg("statistics") = false,
        py::arg("device") = -1,
        "Boolean mask of the edges that DPI removes (the rule of NetWeaver fdr trimming), on the device of the "
        "edges, or for edges in host memory a CPU mask computed on CUDA device `device` (the current device when "
        "negative); evaluated at once when that fits the device memory and else in passes over ranges of the "
        "mediators (the same mask). With statistics=True also the operation counts (summed over the passes).");
    module.def(
        "last_network_plan",
        [] {
            const tenex_native::NetworkPlanStats stats = tenex_native::last_network_plan_stats();
            py::dict out;
            out["dpi_passes"] = stats.dpi_passes;
            out["dpi_chunks"] = stats.dpi_chunks;
            out["selection_groups"] = stats.selection_groups;
            out["edge_groups"] = stats.edge_groups;
            return out;
        },
        "The plans of the last DPI, BH selection and edge copy of the pooled test of the calling thread (for the "
        "tests): passes over ranges of the mediators and chunks of the edges (0: every edge at once), groups of "
        "the selected ids copied to the host (0: on the device), groups of the edges copied to the host.");
    module.def(
        "order_cells",
        &order_cells,
        py::arg("pseudotime"),
        py::arg("selector") = py::none(),
        "Selected cell indices in stable ascending float32 pseudotime order "
        "(int64 tensor on the device of the pseudotime).");
}
