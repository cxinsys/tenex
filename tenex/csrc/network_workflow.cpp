#include "native_pipeline.h"

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

// (the room of the PyTorch allocator: blocks_need, check_capacity; their device part, which the native extension, a CUDA
// build, always takes)
#if !defined(TENEX_WITH_CUDA)
#define TENEX_WITH_CUDA
#define TENEX_NETWORK_WORKFLOW_WITH_CUDA
#endif
#include "pseudotime_memory.h"
#if defined(TENEX_NETWORK_WORKFLOW_WITH_CUDA)
#undef TENEX_WITH_CUDA
#undef TENEX_NETWORK_WORKFLOW_WITH_CUDA
#endif
#include "solver_handle_room.h"
#include "torch_blas_image.h"

// These are the same operators bound by the standalone ND extension.
void transposed_without_diagonal(const at::Tensor&, at::Tensor);
std::tuple<at::Tensor, at::Tensor> gesvdj_singular_values(at::Tensor, int64_t);
void deconvolution_system(const at::Tensor&, const c10::optional<at::Tensor>&, at::Tensor, at::Tensor);
void mask_deconvolved(const at::Tensor&, at::Tensor);
void cusolver_lu_solve(at::Tensor, at::Tensor);
std::tuple<at::Tensor, at::Tensor> lu_factor_fixed(at::Tensor, int64_t);
void lu_solve_fixed(const at::Tensor&, const at::Tensor&, at::Tensor, int64_t);
int64_t gesvdj_workspace(int64_t, int64_t);
int64_t getrf_workspace(int64_t, int64_t);
std::vector<int64_t> fixed_solve_blocks(int64_t, int64_t);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> clr_statistics(const at::Tensor&);
at::Tensor clr_scores(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&);

namespace py = pybind11;
using at::indexing::Slice;

namespace {

struct Network {
    at::Tensor scores;
    std::optional<at::Tensor> pairs;
    std::unordered_map<std::string, at::Tensor> statistics;
};

enum class Operation { Deconvolution, Clr, Fdr, Surrogate };

struct Step {
    Operation operation;
    double fdr = 0.01;
    double scale = 0.99;
    bool fixed = false;
    int64_t top_k = 0;
    bool dpi = false;
    float trim_threshold = 0;
    int n_surrogates = 100;
    int n_strata = 10;
    int min_distinct = 10;
    uint64_t seed = 42;
    std::string shuffle_method;
    std::string p_method;
};

template <class T>
T option(const py::dict& values, const char* key, T fallback) {
    return values.contains(key) ? values[key].cast<T>() : fallback;
}

std::vector<Step> parse_steps(const std::vector<py::dict>& options) {
    std::vector<Step> steps;
    for (const auto& values : options) {
        const auto name = values["operation"].cast<std::string>();
        if (name == "deconvolution") {
            Step step{Operation::Deconvolution};
            step.scale = option(values, "scale", step.scale);
            step.fixed = option(values, "fixed", step.fixed);
            TORCH_CHECK(std::isfinite(step.scale) && step.scale > 0 && step.scale < 1 &&
                        static_cast<float>(step.scale) < 1.0f && static_cast<float>(step.scale) > 0.0f,
                        "deconvolution scale must be strictly between zero and one in float32");
            steps.push_back(step);
        } else if (name == "clr") {
            steps.push_back({Operation::Clr});
        } else {
            TORCH_CHECK(name == "fdr" || name == "surrogate_test", "unknown CUDA workflow operation: ", name);
            Step step{name == "fdr" ? Operation::Fdr : Operation::Surrogate};
            step.fdr = option(values, "fdr", step.fdr);
            step.dpi = option(values, "dpi_trim", step.dpi);
            step.trim_threshold = option(values, "dpi_trim_threshold", step.trim_threshold);
            step.top_k = option(values, "top_k", step.top_k);
            step.n_surrogates = option(values, "n_surrogates", step.n_surrogates);
            step.n_strata = option(values, "n_strata", step.n_strata);
            step.min_distinct = option(values, "min_distinct", step.min_distinct);
            step.seed = option(values, "seed", step.seed);
            step.shuffle_method = option(values, "shuffle_method", std::string{});
            step.p_method = option(values, "p_method", std::string{});
            TORCH_CHECK(step.fdr > 0 && step.fdr <= 1 && step.top_k >= 0 && std::isfinite(step.trim_threshold),
                        "invalid CUDA edge-selection settings");
            if (step.operation == Operation::Surrogate) {
                TORCH_CHECK(step.n_surrogates >= 3 && step.n_surrogates <= 1024 &&
                            step.n_strata >= 1 && step.min_distinct >= 1, "invalid CUDA surrogate-test settings");
            }
            steps.push_back(step);
        }
    }
    return steps;
}

at::Tensor from_device_array(const tenex_native::DeviceArray& array, at::IntArrayRef shape,
                             const at::TensorOptions& options) {
    if (array.empty()) {
        TORCH_CHECK(std::find(shape.begin(), shape.end(), 0) != shape.end(), "expected a CUDA-resident result");
        return at::empty(shape, options);
    }
    return at::from_blob(array.data.get(), shape, [owner = array.data](void*) {}, options);
}

// The plan of deconvolve_matrix of an n x n float32 matrix on its device, before it allocates anything: its device
// tensors in the order of their allocation, in two phases held at one time (the singular values: the copy of a
// non-contiguous input, the system, the singular values and their info, the vectors of one value each and the gesvdj
// workspace; then the solve: the input, the system with its singular values and the scale, the solution and the
// buffers of the solve), with the handle of cuSOLVER that each phase makes outside the allocator. The workspaces are
// the buffer sizes that cuSOLVER gives for this n (gesvdj_workspace, getrf_workspace), the handle the measured size of
// its architecture (solver_handle_room.h). The step does not split: when a phase does not fit the room of the device
// beside the free blocks of the allocator (tnx_pt::memory::check_capacity), it is refused with the typed refusal before
// any work, its least unit being the whole step.
void require_deconvolution_room(const at::Tensor& scores, const Step& step) {
    const int64_t n = scores.size(0);
    const c10::DeviceIndex device = scores.device().index();
    const c10::cuda::CUDAGuard guard(scores.device());
    const int64_t square = 4 * n * n;
    const int64_t copy = scores.is_contiguous() ? 0 : square;
    const int64_t handle = static_cast<int64_t>(tenex_code::solver_handle_need(static_cast<int>(device)) -
                                                2 * tenex_code::kCodePage);
    const int64_t svd_work = 4 * std::max<int64_t>(1, gesvdj_workspace(n, device));
    std::vector<int64_t> svd = {square, 4 * n, 4, 4, 4, svd_work};
    if (copy > 0) svd.insert(svd.begin(), copy);
    // (the scale: the maximum of the singular values, its comparison and the ones beside it)
    std::vector<int64_t> solve = {square, 4 * n, 4, 4, 4, 1, 4, square};
    if (copy > 0) solve.insert(solve.begin(), copy);
    const int64_t block = std::min<int64_t>(1 << 24, std::max(n, n * n / 8));
    if (step.fixed) {
        for (const int64_t size : fixed_solve_blocks(n, block)) solve.push_back(size);
    } else {
        for (const int64_t size : {4 * std::max<int64_t>(getrf_workspace(n, device), 1), 4 * n, int64_t{4}})
            solve.push_back(size);
    }
    const auto refuse = [&](const std::vector<int64_t>& blocks, int64_t outside, const char* phase) {
        const tnx_pt::memory::CapacityCheck check = tnx_pt::memory::check_capacity(
            [&] { return tnx_pt::memory::blocks_need(blocks, device) + outside; }, device);
        if (check.fits) return;
        throw tnx_pt::memory::capacity_refusal(
            "the network deconvolution of " + std::to_string(n) + " genes", check, device,
            std::string(" (") + phase + ": the system and the solution, n x n float32 each, the workspaces of cuSOLVER" +
                (outside > 0 ? " and its handle of " + tenex_memory::grouped(static_cast<uint64_t>(outside)) +
                                   " bytes outside the allocator"
                             : std::string()) +
                "; the step does not split, its least unit is the whole step)");
    };
    refuse(svd, handle, "the singular values");
    refuse(solve, step.fixed ? 0 : handle, "the solve");
}

at::Tensor deconvolve_matrix(const at::Tensor& scores, const Step& step) {
    if (scores.size(0) >= 2) require_deconvolution_room(scores, step);
    const auto input = scores.contiguous();
    const auto n = input.size(0);
    if (n < 2) return at::zeros_like(input);
    auto system = at::empty({n, n}, input.options()).t();
    transposed_without_diagonal(input, system);
    auto [singular_values, svd_info] = gesvdj_singular_values(system, 1);
    TORCH_CHECK(svd_info.item<int>() == 0, "CUDA deconvolution: cuSOLVER gesvdj failed");
    auto scale = singular_values.amax() / step.scale;
    scale = at::where(scale.gt(0), scale, at::ones_like(scale));
    auto output = at::empty({n, n}, input.options()).t();
    deconvolution_system(input, scale, system, output);
    const int64_t block = std::min<int64_t>(1 << 24, std::max(n, n * n / 8));
    if (step.fixed) {
        auto [pivots, info] = lu_factor_fixed(system, 0);
        TORCH_CHECK(info.item<int>() == 0, "CUDA deconvolution: singular system");
        lu_solve_fixed(system, pivots, output, block);
    } else {
        cusolver_lu_solve(system, output);
    }
    output.clamp_min_(0);
    mask_deconvolved(input, output);
    return output;
}

void apply_deconvolution(Network& network, const Step& step) {
    if (!network.pairs) {
        network.scores = deconvolve_matrix(network.scores, step);
    } else if (network.scores.numel() != 0) {
        const auto [nodes, inverse, unused] = at::_unique2(network.pairs->reshape({-1}), true, true);
        const auto indices = inverse.reshape({-1, 2});
        const auto src = indices.select(1, 0), dst = indices.select(1, 1);
        TORCH_CHECK(std::get<0>(at::_unique2(src * nodes.numel() + dst)).numel() == src.numel(),
                    "CUDA deconvolution requires unique directed edges");
        auto matrix = at::zeros({nodes.numel(), nodes.numel()}, network.scores.options());
        matrix.index_put_({src, dst}, network.scores);
        network.scores = deconvolve_matrix(matrix, step).index({src, dst});
    }
}

at::Tensor bh_indices(const at::Tensor& pvalues, double fdr) {
    const auto count = pvalues.numel();
    const auto sorted = std::get<0>(at::sort(pvalues));
    const auto rank = at::arange(1, count + 1, pvalues.options()) / static_cast<double>(count);
    const auto accepted = sorted.lt(fdr) & (sorted / rank).lt(fdr);
    const auto cutoff = at::where(accepted, sorted, -1.0).amax();
    return at::nonzero(pvalues.le(cutoff)).reshape({-1});
}

std::pair<at::Tensor, at::Tensor> pair_coordinates(const at::Tensor& positions, int64_t n,
                                                  const at::Tensor& source_indices) {
    auto row = at::floor_divide(positions, n - 1);
    if (source_indices.defined()) row = source_indices.index({row});
    auto rest = at::remainder(positions, n - 1);
    return {row, rest + rest.ge(row).to(at::kLong)};
}

void select_fdr(Network& network, const Step& step, const std::vector<int64_t>& sources) {
    auto matrix = network.scores.contiguous();
    const auto n = matrix.size(0);
    const auto device = matrix.device();
    const auto long_options = matrix.options().dtype(at::kLong);
    const auto rows = sources.empty() ? n : static_cast<int64_t>(sources.size());
    const auto count = rows * (n - 1);
    const auto source_indices = sources.empty() ? at::Tensor() : at::tensor(sources, long_options);
    void* stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    at::Tensor selected;
    if (step.top_k > 0) {
        const auto [row, col] = pair_coordinates(at::arange(count, long_options), n, source_indices);
        const auto values = matrix.index({row, col}) + 0.0;
        selected = std::get<1>(at::sort(values, true, -1, true)).slice(0, 0, std::min(count, step.top_k));
    } else {
        auto pvalues = at::empty({count}, matrix.options().dtype(at::kDouble));
        const int exp_build = tenex_native::host_exp_variant();
        TORCH_CHECK(exp_build >= 0, "CUDA FDR needs the supported upper-tail arithmetic");
        tenex_native::workflow_pvalues(matrix.data_ptr<float>(), n,
            source_indices.defined() ? source_indices.data_ptr<int64_t>() : nullptr,
            rows, exp_build == 1, pvalues.data_ptr<double>(), stream);
        selected = bh_indices(pvalues, step.fdr);
    }
    auto [row, col] = pair_coordinates(selected, n, source_indices);
    auto weights = matrix.index({row, col});
    if (step.dpi && weights.numel() > 0) {
        const auto dpi = tenex_native::dpi_removed(row.data_ptr<int64_t>(), col.data_ptr<int64_t>(),
            weights.data_ptr<float>(), weights.numel(), static_cast<int>(n), step.trim_threshold,
            device.index(), stream, false);
        auto mask = from_device_array(dpi.removed, {weights.numel()}, matrix.options().dtype(at::kByte));
        const auto keep = at::nonzero(mask.eq(0)).reshape({-1});
        row = row.index({keep});
        col = col.index({keep});
        weights = weights.index({keep});
    }
    network.pairs = at::stack({row, col}, 1);
    network.scores = weights;
}

struct Gaussian {
    int64_t tau = 1;
    bool standardize = true;
    std::vector<int64_t> boundaries;
};

at::Tensor gaussian_te(const at::Tensor& input, const at::Tensor& sources, const Gaussian& settings,
                       const Step* shuffle = nullptr, int iteration = 0) {
    const int64_t n = input.size(0);
    void* stream = at::cuda::getCurrentCUDAStream(input.device().index()).stream();
    std::vector<at::Tensor> past_parts, future_parts;
    for (size_t segment = 0; segment + 1 < settings.boundaries.size(); ++segment) {
        const auto start = settings.boundaries[segment], stop = settings.boundaries[segment + 1];
        const auto length = stop - start;
        if (length <= settings.tau) continue;
        auto values = input.slice(1, start, stop);
        if (shuffle) {
            auto shifted = at::empty({n, length}, values.options());
            tenex_native::workflow_shift_segment(values.data_ptr<double>(), values.stride(0), n, length,
                shuffle->seed + iteration, segment, shuffle->shuffle_method == "circular",
                shifted.data_ptr<double>(), stream);
            values = shifted;
        }
        if (settings.standardize && settings.boundaries.size() > 2) {
            auto centered = values - values.mean(1, true);
            auto sd = centered.square().mean(1, true).sqrt();
            values = centered / at::where(sd.gt(0), sd, 1.0);
        }
        past_parts.push_back(values.slice(1, 0, length - settings.tau));
        future_parts.push_back(values.slice(1, settings.tau));
    }
    TORCH_CHECK(!past_parts.empty(), "no valid samples at the requested Gaussian lag");
    auto past = at::cat(past_parts, 1);
    auto future = at::cat(future_parts, 1);
    TORCH_CHECK(past.size(1) >= 2, "Gaussian TE requires at least two lagged samples");
    past.sub_(past.mean(1, true));
    future.sub_(future.mean(1, true));
    const auto past_source = past.index_select(0, sources);
    const double count = past.size(1);
    const auto xp = past.square().mean(1);
    const auto sy = xp.index_select(0, sources).unsqueeze(1);
    const auto xf = future.square().mean(1);
    const auto xpf = (past * future).mean(1);
    // Condition on the target at the predictor time, with the same variance floor as Gaussian TE.
    constexpr double floor = 1e-12;
    const auto inv = at::where(xp.gt(floor), xp.reciprocal(), 0.0);
    const auto target_residual = xf - xpf.square() * inv;
    const auto target_coefficient = xpf * inv;
    auto output = at::empty({sources.numel(), n}, input.options().dtype(at::kFloat));
    // (the cuBLAS handle of PyTorch, with the image of cuBLAS under eager loading, before its first product)
    tenex_code::require_torch_blas_image(past, "the Gaussian TE of the network workflow");
    const int64_t tile = std::max<int64_t>(1, (1 << 20) / sources.numel());
    for (int64_t start = 0; start < n; start += tile) {
        const int64_t stop = std::min(n, start + tile);
        const auto pp = at::mm(past_source, past.slice(0, start, stop).t()) / count;
        const auto pf = at::mm(past_source, future.slice(0, start, stop).t()) / count;
        const auto cross = pf - pp * target_coefficient.slice(0, start, stop);
        const auto source_residual = sy - pp.square() * inv.slice(0, start, stop);
        const auto target = target_residual.slice(0, start, stop);
        const auto valid = source_residual.gt(floor) & target.gt(floor);
        const auto r = (cross / (source_residual * target).sqrt()).clamp(-1.0, 1.0);
        const auto r2 = at::where(valid, r.square(), 0.0);
        const auto log = at::where(r2.lt(1), at::log1p(-r2), -746.0);
        output.slice(1, start, stop).copy_(log * (-0.5 / std::log(2.0)));
    }
    const auto row = at::arange(sources.numel(), sources.options());
    output.index_put_({row, sources}, 0.0);
    return output;
}

Network from_gaussian(const at::Tensor& input, const std::vector<int64_t>& candidates,
                      const Gaussian& settings, const Step* surrogate, bool retain_intermediates) {
    const auto expression = input.to(at::kDouble).contiguous();
    const auto [minimum, maximum] = at::aminmax(expression);
    TORCH_CHECK(std::isfinite(minimum.item<double>()) && std::isfinite(maximum.item<double>()),
                "Gaussian expression must contain only finite values");
    const auto n = expression.size(0);
    const auto long_options = expression.options().dtype(at::kLong);
    const auto sources = candidates.empty() ? at::arange(n, long_options) : at::tensor(candidates, long_options);
    auto observed = gaussian_te(expression, sources, settings);
    const auto square = [&](const at::Tensor& values, double fill) {
        return at::full({n, n}, fill, values.options()).index_copy_(0, sources, values);
    };
    if (!surrogate) return {square(observed, 0.0), {}};

    auto sum = at::zeros(observed.sizes(), expression.options());
    auto sum_sq = at::zeros_like(sum), null_r2 = at::zeros_like(sum), hits = at::zeros_like(sum);
    const auto r2 = [](const at::Tensor& te) { return -at::expm1(te * (-2.0 * std::log(2.0))); };
    const auto method = surrogate->p_method.empty() ? "scaled_chi2" : surrogate->p_method;
    const auto S = surrogate->n_surrogates;
    for (int s = 0; s < S; ++s) {
        const auto value = gaussian_te(expression, sources, settings, surrogate, s).to(at::kDouble);
        sum.add_(value);
        sum_sq.add_(value.square());
        if (method == "scaled_chi2") null_r2.add_(r2(value));
        if (method == "mc") hits.add_(value.ge(observed));
    }
    const auto mean = sum / S;
    const auto std = (sum_sq / S - mean.square()).clamp_min(0).sqrt().to(at::kFloat);
    const auto mean32 = mean.to(at::kFloat);
    const auto effective = observed - mean32;
    at::Tensor pvalues;
    if (method == "scaled_chi2") {
        pvalues = at::where(null_r2.gt(0), at::erfc((r2(observed.to(at::kDouble)) * (0.5 * S) / null_r2).sqrt()), 1.0);
    } else if (method == "parametric") {
        const auto z = (effective / std.clamp_min(1e-12)).to(at::kDouble);
        pvalues = 0.5 * at::erfc(z / std::sqrt(2.0));
    } else {
        pvalues = (hits + 1) / (S + 1);
    }
    pvalues = pvalues.to(at::kFloat);
    pvalues.index_put_({at::arange(sources.numel(), long_options), sources}, 1.0);
    const auto positions = at::arange(sources.numel() * (n - 1), long_options);
    const auto row = at::floor_divide(positions, n - 1);
    const auto target = pair_coordinates(positions, n, sources).second;
    const auto p = pvalues.index({row, target}).to(at::kDouble);
    const auto kept = bh_indices(p, surrogate->fdr);
    auto weights = effective.index({row.index({kept}), target.index({kept})});
    const auto positive = at::nonzero(weights.gt(0)).reshape({-1});
    const auto [src, dst] = pair_coordinates(kept.index({positive}), n, sources);
    Network graph{weights.index({positive}), at::stack({src, dst}, 1)};
    if (retain_intermediates) {
        graph.statistics = {{"observed_te", square(observed, 0.0)}, {"mean_surrogate_te", square(mean32, 0.0)},
                            {"std_surrogate_te", square(std, 0.0)}, {"effective_te", square(effective, 0.0)},
                            {"p_values", square(pvalues, 1.0)}};
    }
    return graph;
}

Network from_expression(const at::Tensor& input, tenex_native::Options& options, const Step* surrogate,
                        bool retain_intermediates) {
    const auto expression = input.to(at::kFloat);
    options.compute_network = surrogate != nullptr;
    options.return_te = surrogate == nullptr || retain_intermediates;
    options.device_outputs = true;
    options.device_workflow = true;
    if (surrogate) {
        options.fdr = surrogate->fdr;
        options.dpi = surrogate->dpi;
        options.trim_threshold = surrogate->trim_threshold;
        options.n_surrogates = surrogate->n_surrogates;
        options.n_strata = surrogate->n_strata;
        options.min_distinct = surrogate->min_distinct;
        options.seed = surrogate->seed;
        options.mirror = surrogate->shuffle_method == "mirror";
        // "auto": the default shift of one series, chosen by the pipeline after binning (default_mirror)
        options.mirror_auto = surrogate->shuffle_method == "auto";
    }
    const tenex_native::DeviceMatrix matrix{expression.data_ptr<float>(), expression.size(1),
                                            expression.stride(0), expression.stride(1)};
    void* stream = at::cuda::getCurrentCUDAStream(input.device().index()).stream();
    const auto n = expression.size(0);
    const auto result = tenex_native::run_pipeline_device(matrix, static_cast<int>(n), {}, nullptr, nullptr,
                                                            stream, options);
    if (!surrogate) return {from_device_array(result.te_matrix_device, {n, n}, expression.options()), {}};
    const auto count = result.edge_values_device.count;
    const auto indices = expression.options().dtype(at::kInt);
    const auto row = from_device_array(result.edge_sources_device, {count}, indices);
    const auto col = from_device_array(result.edge_targets_device, {count}, indices);
    // The edges in the row-major order of infer_network(method='surrogate_test') (the native pipeline flags them in
    // the order of its route); the keys are distinct, so the order is the same on every run.
    const auto order = std::get<1>((row.to(at::kLong) * n + col.to(at::kLong)).sort());
    Network graph{from_device_array(result.edge_values_device, {count}, expression.options()).index_select(0, order),
                  at::stack({row.index_select(0, order), col.index_select(0, order)}, 1)};
    if (retain_intermediates) {
        const auto matrix = [&](const tenex_native::DeviceArray& values) {
            return from_device_array(values, {n, n}, expression.options());
        };
        graph.statistics = {{"observed_te", matrix(result.te_matrix_device)},
                            {"mean_surrogate_te", matrix(result.mean_surrogate_device)},
                            {"std_surrogate_te", matrix(result.std_surrogate_device)},
                            {"effective_te", matrix(result.effective_device)},
                            {"p_values", matrix(result.p_values_device)}};
    }
    return graph;
}

std::pair<Network, std::vector<Network>> run_workflow(
    const py::object& initial, const std::vector<int64_t>& sources, bool expression, const py::dict& te_options,
    const std::vector<py::dict>& step_options, bool retain_intermediates) {
    const auto artifact = py::isinstance<Network>(initial) ? initial.cast<Network>()
                                                          : Network{initial.cast<at::Tensor>(), {}};
    const auto& input = artifact.scores;
    const auto& pairs = artifact.pairs;
    TORCH_CHECK(input.is_cuda() && !input.is_complex() && input.layout() == at::kStrided,
                "a dense real CUDA tensor is required");
    TORCH_CHECK(pairs || input.numel() > 0, "CUDA expression and scores must not be empty");
    TORCH_CHECK(pairs ? !expression && input.dim() == 1 && pairs->device() == input.device() &&
                        pairs->dim() == 2 && pairs->size(0) == input.size(0) && pairs->size(1) == 2
                      : input.dim() == 2 && input.size(0) >= 2 && (expression || input.size(0) == input.size(1)),
                "invalid CUDA expression, score matrix, or edge arrays");
    bool selected = pairs.has_value();
    const auto steps = parse_steps(step_options);
    for (size_t index = 0; index < steps.size(); ++index) {
        const auto op = steps[index].operation;
        if (op == Operation::Surrogate) TORCH_CHECK(expression && index == 0,
            "surrogate_test must select directly from the expression data");
        if (op != Operation::Deconvolution) {
            TORCH_CHECK(!selected, "only network deconvolution can be applied after selection");
            selected = op != Operation::Clr;
        }
    }
    tenex_native::Options options;
    const bool gaussian = expression && option(te_options, "gaussian", false);
    Gaussian gaussian_options;
    if (gaussian) {
        gaussian_options.tau = option(te_options, "tau", int64_t{1});
        gaussian_options.standardize = option(te_options, "segment_standardize", true);
        gaussian_options.boundaries = option(te_options, "segments", std::vector<int64_t>{0});
        TORCH_CHECK(gaussian_options.tau > 0 && !gaussian_options.boundaries.empty() &&
                    gaussian_options.boundaries.front() == 0, "invalid Gaussian lag or segment boundaries");
        gaussian_options.boundaries.push_back(input.size(1));
        for (size_t i = 1; i < gaussian_options.boundaries.size(); ++i) {
            TORCH_CHECK(gaussian_options.boundaries[i] > gaussian_options.boundaries[i-1],
                        "Gaussian segment boundaries must be strictly increasing and within the data");
        }
    }
    if (expression) {
        options.device = input.device().index();
        options.binning_mode = option(te_options, "binning_mode", options.binning_mode);
        options.binarization_mode = option(te_options, "binarization_mode", options.binarization_mode);
        options.num_bins = option(te_options, "num_bins", options.num_bins);
        options.quantile = option(te_options, "quantile", options.quantile);
        options.kp = option(te_options, "kp", options.kp);
        options.tau = option(te_options, "tau", options.tau);
        options.coarsening = option(te_options, "coarsening", options.coarsening);
        options.bin_max_fix = option(te_options, "bin_max_fix", options.bin_max_fix);
    }
    if (!pairs) {
        TORCH_CHECK(input.size(0) <= std::numeric_limits<int>::max(), "too many variables");
        auto unique = sources;
        std::sort(unique.begin(), unique.end());
        TORCH_CHECK(std::adjacent_find(unique.begin(), unique.end()) == unique.end(), "source indices must be unique");
        for (const auto index : sources) {
            TORCH_CHECK(index >= 0 && index < input.size(0), "source index out of range");
            if (expression) options.sources.push_back(static_cast<int32_t>(index));
        }
    }
    const c10::cuda::CUDAGuard guard(input.device());
    c10::InferenceMode mode;
    py::gil_scoped_release release;
    // (one native call at a time on a device: tenex_native::DeviceCalls)
    const tenex_native::DeviceCalls serial({static_cast<int>(input.device().index())});
    const bool surrogate = !steps.empty() && steps.front().operation == Operation::Surrogate;
    const Step* test = surrogate ? &steps.front() : nullptr;
    if (test && gaussian) {
        TORCH_CHECK(test->shuffle_method.empty() || test->shuffle_method == "mirror" || test->shuffle_method == "circular",
                    "Gaussian CUDA workflow uses mirror or circular shifts");
        TORCH_CHECK(test->p_method.empty() || test->p_method == "scaled_chi2" || test->p_method == "parametric" ||
                    test->p_method == "mc", "Gaussian CUDA workflow supports scaled_chi2, parametric and mc p-values");
        TORCH_CHECK(!test->dpi, "DPI is not available for Gaussian surrogate selection");
    } else if (test) {
        // The Python layer resolves the shift of one series (the rule of infer_network) before the call, or leaves
        // the default ("auto") to the pipeline after binning.
        TORCH_CHECK((test->shuffle_method == "mirror" || test->shuffle_method == "circular" ||
                     test->shuffle_method == "auto") &&
                    (test->p_method.empty() || test->p_method == "pooled"),
                    "histogram CUDA workflow uses mirror or circular shifts with a pooled null");
    }
    // The steps make new tensors from the input (none changes it), so a device that runs out of memory in a native stage
    // runs them again from the input with smaller plans (retry_device_memory); an allocation of PyTorch that fails goes
    // to the caller at once (UnplannedOutOfMemory).
    const int device = static_cast<int>(input.device().index());
    // (the stage of the launch reserve of the plans: the kernels that binning with the mode of the workflow launches,
    // kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(
        expression && !gaussian ? tenex_native::binning_stack_groups(options.binning_mode) : 0u);
    return tenex_native::retry_device_memory([&]() -> std::pair<Network, std::vector<Network>> {
        try {
            Network network = gaussian ? from_gaussian(input, sources, gaussian_options, test, retain_intermediates)
                : expression ? from_expression(input, options, test, retain_intermediates) : artifact;
            network.scores = network.scores.to(at::kFloat);
            std::vector<Network> intermediates;
            if (retain_intermediates) intermediates.push_back(network);
            for (size_t index = surrogate ? 1 : 0; index < steps.size(); ++index) {
                const auto& step = steps[index];
                if (step.operation == Operation::Deconvolution) {
                    apply_deconvolution(network, step);
                } else if (step.operation == Operation::Clr) {
                    const auto scores = network.scores.contiguous();
                    const auto [row_mean, row_std, col_mean, col_std] = clr_statistics(scores);
                    network.scores = clr_scores(scores, row_mean, row_std.clamp_min(1e-12), col_mean,
                                                col_std.clamp_min(1e-12));
                } else {
                    select_fdr(network, step, sources);
                }
                if (retain_intermediates) intermediates.push_back(network);
            }
            return {std::move(network), std::move(intermediates)};
        } catch (const c10::OutOfMemoryError& error) {
            // (an allocation of the PyTorch operations of the workflow: the Gaussian TE of the workflow, the float32
            // scores, CLR, the deconvolution and the selection make tensors of the size of the input and of the
            // n x n scores, which no plan sizes, so a smaller share cannot help: the error goes to the caller at once
            // and says so. The native stages raise DeviceOutOfMemory themselves, which runs them again.)
            throw tenex_native::UnplannedOutOfMemory(
                std::string(error.what_without_backtrace()) + " (an allocation of the PyTorch operations of the "
                "network workflow, whose size no plan of the workflow sets: a smaller share does not help)", device);
        }
    });
}

}  // namespace

void bind_network_workflow(py::module_& module) {
    py::class_<Network>(module, "NetworkBuffer")
        .def(py::init([](const at::Tensor& values) {
            TORCH_CHECK(values.is_cuda(), "matrix must be a CUDA tensor");
            return Network{values, {}};
        }))
        .def_property_readonly("is_graph", [](const Network& buffer) { return buffer.pairs.has_value(); })
        .def_property_readonly("shape", [](const Network& buffer) { return buffer.scores.sizes().vec(); })
        .def_property_readonly("device_index", [](const Network& buffer) { return buffer.scores.device().index(); })
        .def("score_tensor", [](const Network& buffer) { return buffer.scores; })
        .def("pair_tensor", [](const Network& buffer) { return buffer.pairs; })
        .def("statistic_names", [](const Network& buffer) {
            std::vector<std::string> names;
            for (const auto& [name, values] : buffer.statistics) names.push_back(name);
            std::sort(names.begin(), names.end());
            return names;
        })
        .def("statistic", [](const Network& buffer, const std::string& name) {
            return Network{buffer.statistics.at(name), {}};
        });
    module.def("run_network_workflow", &run_workflow, py::arg("input"), py::arg("sources"),
               py::arg("expression"), py::arg("te_options"), py::arg("steps"),
               py::arg("retain_intermediates") = false);
}
