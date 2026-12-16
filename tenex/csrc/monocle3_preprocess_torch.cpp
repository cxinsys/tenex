// Python binding of estimate_size_factors() and preprocess_cds(method = "PCA" or "LSI") of the Monocle 3 pathway: the
// host path on the CPU (trajectory/monocle3_preprocess/) and the CUDA path (monocle3_preprocess_cuda.h). This file checks
// and converts tensors, maps statuses to Python errors and runs the native code under the default floating-point state
// with the GIL released.
#include "monocle3_preprocess_torch.h"

#include <ATen/Context.h>

#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "host_worker_threads.h"
#include "memory_refusal.h"
#include "trajectory/common/host_arithmetic.h"
#include "trajectory/monocle3_preprocess/preprocess.h"
#include "trajectory/reference_rng/reference_rng.h"
#include "trajectory_bridge.h"
#if defined(TENEX_WITH_CUDA)
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include "kernel_stack_stage.h"
#include "monocle3_preprocess_cuda.h"
#endif

namespace tnx_pt {
namespace {

using torch::Tensor;
namespace mp = tnx_traj::mprep;

template <class T>
Tensor host_tensor(const std::vector<T>& values, std::vector<int64_t> shape, c10::ScalarType type) {
    Tensor out = torch::empty(shape, torch::TensorOptions().dtype(type));
    if (!values.empty()) std::memcpy(out.data_ptr(), values.data(), sizeof(T) * values.size());
    return out;
}

void raise_status(tnx_traj::Status status, const tnx_traj::Diagnostics& diagnostics, const char* step) {
    if (status == tnx_traj::Status::ok) return;
    const std::string message = diagnostics.message.empty() ? std::string(step) + ": " + bridge::status_name(status)
                                                            : std::string(step) + ": " + diagnostics.message;
    switch (status) {
        case tnx_traj::Status::invalid_argument:
        case tnx_traj::Status::unsupported:
            throw pybind11::value_error(message);
        case tnx_traj::Status::out_of_memory:
            // (a plan that the host memory does not hold states its need in its own words, as the GPU path does; an
            // allocation that failed has no message)
            if (!diagnostics.message.empty()) throw tenex_memory::HostRefusal(diagnostics.message);
            throw std::bad_alloc();
        default:
            throw std::runtime_error(message);
    }
}

Tensor host_vector(const Tensor& input, c10::ScalarType type, const char* what) {
    TORCH_CHECK(input.dim() == 1, what, " must be one-dimensional");
    TORCH_CHECK(input.scalar_type() == type, what, " has the wrong dtype");
    TORCH_CHECK(input.device().is_cpu(), what, " must be a host tensor");
    return input.contiguous();
}

struct CountTensors {
    Tensor row_ptr, col, value;
    mp::Counts view;
};

CountTensors counts_of(const Tensor& row_ptr, const Tensor& col, const Tensor& value, int64_t n_genes) {
    CountTensors c;
    c.row_ptr = host_vector(row_ptr, torch::kInt64, "the row pointers of the counts");
    c.col = host_vector(col, torch::kInt32, "the gene indices of the counts");
    c.value = host_vector(value, torch::kFloat64, "the values of the counts");
    const int64_t n_cells = c.row_ptr.numel() - 1;
    TORCH_CHECK(n_cells >= 0, "the row pointers of the counts must hold n_cells + 1 values");
    TORCH_CHECK(n_genes >= 0, "the number of genes must not be negative");
    TORCH_CHECK(c.col.numel() == c.value.numel(), "the counts need one gene index for each value");
    const int64_t nnz = n_cells >= 0 ? c.row_ptr.data_ptr<int64_t>()[n_cells] : 0;
    TORCH_CHECK(nnz == c.value.numel(), "the last row pointer of the counts must equal the number of stored values");
    c.view.row_ptr = c.row_ptr.data_ptr<int64_t>();
    c.view.col = c.col.data_ptr<int32_t>();
    c.view.value = c.value.data_ptr<double>();
    c.view.n_cells = n_cells;
    c.view.n_genes = n_genes;
    tnx_traj::Diagnostics diagnostics;
    raise_status(mp::check_counts(c.view, &diagnostics), diagnostics, "counts");
    return c;
}

// Runs `body` (which returns a status) on the CPU or on the CUDA device of the call, as the other Monocle 3 steps do.
template <class Body>
tnx_traj::Status run_native(int64_t device, const Body& body, const char* gpu_message) {
    tnx_traj::Status status = tnx_traj::Status::ok;
    const tnx_traj::HostThreads call_threads(bridge::host_threads());
    const tnx_traj::StopScope stop(&bridge::stop_requested);
    std::exception_ptr failure;
    {
#if defined(TENEX_WITH_CUDA)
        std::optional<tenex_stack::StageEntry> stage;
        if (device >= 0) {
            stage.emplace();
            at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
            TORCH_CHECK(device < c10::cuda::device_count(), gpu_message);
        }
#else
        (void)gpu_message;
        if (device >= 0) throw std::runtime_error("this TENEX extension has no CUDA path");
#endif
        pybind11::gil_scoped_release release;
        const tnx_traj::HostArithmeticScope arithmetic;
        try {
#if defined(TENEX_WITH_CUDA)
            std::optional<c10::cuda::CUDAGuard> guard;
            if (device >= 0) guard.emplace(static_cast<c10::DeviceIndex>(device));
#endif
            status = body();
        } catch (const tnx_traj::Stopped&) {
        } catch (...) {
            failure = std::current_exception();
        }
    }
    if (stop.stopped()) bridge::raise_pending_error();
    if (failure) std::rethrow_exception(failure);
    return status;
}

}  // namespace

pybind11::dict monocle3_size_factors_native(const Tensor& row_ptr, const Tensor& col, const Tensor& value,
                                            int64_t n_genes, bool round_exprs, int64_t method, int64_t device) {
    TORCH_CHECK(method == 0 || method == 1, "unknown size-factor method");
    const CountTensors counts = counts_of(row_ptr, col, value, n_genes);
    const mp::SizeFactorMethod how = static_cast<mp::SizeFactorMethod>(method);
    mp::SizeFactorResult result;
    tnx_traj::Diagnostics diagnostics;
    bool on_device = false;
    const tnx_traj::Status status = run_native(device, [&]() {
        if (device < 0) {
            const tnx_traj::Status checked = mp::check_size_factor_room(counts.view, &diagnostics);
            if (checked != tnx_traj::Status::ok) return checked;
            return mp::estimate_size_factors(counts.view, round_exprs, how, tnx_traj::host_call_threads(), &result,
                                             &diagnostics);
        }
#if defined(TENEX_WITH_CUDA)
        mprep_cuda::start_size_factors(static_cast<c10::DeviceIndex>(device), counts.view);
        const tnx_traj::Status s = mprep_cuda::size_factors(static_cast<c10::DeviceIndex>(device), counts.view,
                                                            round_exprs, how, &result, &diagnostics);
        on_device = mprep_cuda::last_plan().on_device;
        return s;
#else
        return tnx_traj::Status::unsupported;
#endif
    }, "the CUDA size factors need a valid GPU index");
    bridge::emit_warnings(diagnostics);
    raise_status(status, diagnostics, "Monocle 3 estimate_size_factors");
    const int64_t n = counts.view.n_cells;
    pybind11::dict out;
    out["size_factors"] = host_tensor(result.size_factors, {n}, torch::kFloat64);
    out["cell_totals"] = host_tensor(result.totals, {n}, torch::kFloat64);
    out["on_device"] = on_device;
    return out;
}

pybind11::dict monocle3_preprocess_native(const Tensor& row_ptr, const Tensor& col, const Tensor& value,
                                          int64_t n_genes, const Tensor& size_factors_input, int64_t method,
                                          int64_t num_dim, int64_t norm_method, bool pseudo_count_given,
                                          double pseudo_count, bool scaling, const Tensor& use_genes_input,
                                          bool use_genes_given, bool return_details, int64_t device) {
    TORCH_CHECK(method == 0 || method == 1, "unknown method");
    TORCH_CHECK(norm_method >= 0 && norm_method <= 2, "unknown norm_method");
    TORCH_CHECK(num_dim >= 1, "num_dim must be a positive integer");
    const CountTensors counts = counts_of(row_ptr, col, value, n_genes);
    // (no size factors: estimate_size_factors with its defaults runs in the same call, as new_cell_data_set makes them)
    const Tensor size_factors = host_vector(size_factors_input, torch::kFloat64, "the size factors");
    const bool size_factors_in_call = size_factors.numel() == 0 && counts.view.n_cells > 0;
    TORCH_CHECK(size_factors_in_call || size_factors.numel() == counts.view.n_cells,
                "the size factors need one value for each cell");
    mp::PreprocessSettings settings;
    settings.method = static_cast<mp::ReductionMethod>(method);
    settings.num_dim = num_dim;
    settings.norm_method = static_cast<mp::NormMethod>(norm_method);
    settings.pseudo_count_given = pseudo_count_given;
    settings.pseudo_count = pseudo_count;
    settings.scaling = scaling;
    settings.use_genes_given = use_genes_given;
    if (use_genes_given) {
        const Tensor genes = host_vector(use_genes_input, torch::kInt64, "use_genes");
        settings.use_genes.assign(genes.data_ptr<int64_t>(), genes.data_ptr<int64_t>() + genes.numel());
    }
    settings.keep_details = return_details;
    mp::PreprocessResult result;
    mp::SizeFactorResult made;
    tnx_traj::Diagnostics diagnostics;
    bool on_device = false, factors_failed = false;
    const tnx_traj::Status status = run_native(device, [&]() {
        settings.threads = tnx_traj::host_call_threads();
        const double* factors = size_factors_in_call ? nullptr : size_factors.data_ptr<double>();
        // Before any work, in this order on every device: the arguments, the host memory, and on a GPU the least
        // units of the device.
        tnx_traj::Status checked = mp::check_arguments(counts.view, factors, settings, &diagnostics);
        if (checked != tnx_traj::Status::ok) return checked;
        if (device < 0) {
            checked = mp::check_host_plan(counts.view, settings, size_factors_in_call, &diagnostics);
            if (checked != tnx_traj::Status::ok) return checked;
            settings.host_plan_checked = true;
            if (size_factors_in_call) {
                const tnx_traj::Status s = mp::estimate_size_factors(counts.view, true,
                                                                     mp::SizeFactorMethod::mean_geometric_mean_total,
                                                                     settings.threads, &made, &diagnostics);
                if (s != tnx_traj::Status::ok) {
                    factors_failed = true;
                    return s;
                }
                factors = made.size_factors.data();
            }
            return mp::preprocess_cds(counts.view, factors, settings, &result, &diagnostics);
        }
#if defined(TENEX_WITH_CUDA)
        const c10::DeviceIndex index = static_cast<c10::DeviceIndex>(device);
        // (the least units of every stage and the host memory, before any work)
        mprep_cuda::start_call(index, counts.view, factors, settings, size_factors_in_call);
        if (size_factors_in_call) {
            const tnx_traj::Status s = mprep_cuda::size_factors(index, counts.view, true,
                                                                mp::SizeFactorMethod::mean_geometric_mean_total, &made,
                                                                &diagnostics);
            if (s != tnx_traj::Status::ok) {
                factors_failed = true;
                return s;
            }
            factors = made.size_factors.data();
        }
        const tnx_traj::Status s = mprep_cuda::preprocess(index, counts.view, factors, settings, &result, &diagnostics);
        on_device = mprep_cuda::last_plan().on_device;
        return s;
#else
        return tnx_traj::Status::unsupported;
#endif
    }, "the CUDA preprocess_cds needs a valid GPU index");
    bridge::emit_warnings(diagnostics);
    raise_status(status, diagnostics, factors_failed ? "Monocle 3 estimate_size_factors" : "Monocle 3 preprocess_cds");
    const int64_t n = result.n_cells, g = result.n_kept, k = result.k;
    pybind11::dict out;
    const bool lsi = result.method == mp::ReductionMethod::lsi;
    out["pca"] = host_tensor(result.pca, {n, k}, torch::kFloat64);
    out["svd_v"] = host_tensor(result.rotation, {g, k}, torch::kFloat64);
    out["svd_sdev"] = host_tensor(result.sdev, {k}, torch::kFloat64);
    if (lsi) {
        out["prop_var_expl"] = pybind11::none();
        out["col_sums"] = host_tensor(result.cell_sums, {n}, torch::kFloat64);
        out["row_sums"] = host_tensor(result.gene_cells, {g}, torch::kFloat64);
    } else {
        out["prop_var_expl"] = host_tensor(result.prop_var_expl, {k}, torch::kFloat64);
    }
    if (scaling && !lsi) {
        out["svd_center"] = host_tensor(result.center, {g}, torch::kFloat64);
        out["svd_scale"] = host_tensor(result.scale, {g}, torch::kFloat64);
    } else {
        out["svd_center"] = pybind11::none();
        out["svd_scale"] = pybind11::none();
    }
    out["singular_values"] = host_tensor(result.singular_values, {k}, torch::kFloat64);
    out["genes_kept"] = host_tensor(result.genes_kept, {g}, torch::kInt64);
    out["rng_state"] = host_tensor(result.rng_state, {tnx_traj::reference_rng::kStateWords}, torch::kInt32);
    out["restarts"] = result.restarts;
    out["products"] = result.products;
    out["converged"] = result.converged;
    out["full_svd"] = result.tiny;
    out["dense"] = result.dense;
    out["on_device"] = on_device;
    if (size_factors_in_call)
        out["size_factors"] = host_tensor(made.size_factors, {counts.view.n_cells}, torch::kFloat64);
    if (return_details) {
        out["left_vectors"] = host_tensor(result.left_vectors, {n, k}, torch::kFloat64);
        out["start_vector"] = host_tensor(result.start_vector, {static_cast<int64_t>(result.start_vector.size())},
                                          torch::kFloat64);
        if (result.dense)
            out["normalized"] = host_tensor(result.normalized, {counts.view.n_genes, n}, torch::kFloat64);
        else
            out["normalized"] = host_tensor(result.normalized, {static_cast<int64_t>(result.normalized.size())},
                                            torch::kFloat64);
    }
    return out;
}

void register_monocle3_preprocess_bindings(pybind11::module& m) {
    m.def("monocle3_size_factors_native", &monocle3_size_factors_native,
          "Monocle 3 1.4.27 estimate_size_factors of cells x genes counts in compressed rows: exact on the CPU "
          "(device -1) and on a CUDA device");
    m.def("monocle3_preprocess_native", &monocle3_preprocess_native,
          "Monocle 3 1.4.27 preprocess_cds(method = 'PCA' (0) or 'LSI' (1)) of cells x genes counts in compressed "
          "rows: exact on the CPU (device -1) and on a CUDA device; returns the stored results and the generator "
          "state");
#if defined(TENEX_WITH_CUDA)
    // (the plan of the last CUDA preprocess_cds or size factors of this thread, for the tests)
    m.def("last_preprocess_plan", []() {
        const mprep_cuda::PlanReport& report = mprep_cuda::last_plan();
        pybind11::dict out;
        out["on_device"] = report.on_device;
        out["need_bytes"] = report.need_bytes;
        out["batches"] = report.batches;
        out["streamed"] = report.streamed;
        out["host_bytes"] = report.host_bytes;
        out["svd_on_device"] = pybind11::make_tuple(report.rows_on_device, report.cols_on_device, report.q_on_device,
                                                    report.p_on_device);
        return out;
    });
#endif
}

}  // namespace tnx_pt
