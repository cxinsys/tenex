// Gaussian POINT backend. It shares the histogram backend's permutation
// streams, but uses projections of continuous values on conditioning rows.
#pragma once

#include <cusolverDn.h>

#include <array>
#include <atomic>
#include <numeric>

#include "gaussian_te_fixed_math.h"
#include "torch_solver_handle.h"

namespace point_gaussian {

using Indices = std::vector<int64_t>;
using Record = std::tuple<int, Indices, double, double>;
using Result = std::tuple<int64_t, Indices, double, std::vector<Record>>;

static constexpr double rank_tol = 1e-12;

// Construct an orthonormal basis from the small Gram matrix. Conditioning
// on duplicate or constant rows should not change a score.
class ConditionalScore {
    Tensor basis, future, future_ss;

public:
    ConditionalScore(const Tensor& conditions, const Tensor& y) {
        auto gram = conditions.mm(conditions.t());
        if (gram.is_cuda()) {
            // (the cuSOLVER handle of PyTorch that the eigensolver makes, solver_handle_room.h)
            const c10::cuda::CUDAGuard handle_guard(gram.device());
            tenex_code::require_torch_solver_handle_room("POINT");
        }
        auto [values, vectors] = at::linalg_eigh(gram);
        if (gram.is_cuda()) {
            const c10::cuda::CUDAGuard handle_guard(gram.device());
            tenex_code::note_torch_solver_handle();
        }
        auto keep = values > values.max() * rank_tol;
        auto inv = at::where(keep, values.clamp_min(rank_tol).rsqrt(), at::zeros_like(values));
        basis = (vectors.t().mm(conditions) * inv.unsqueeze(1)).contiguous();
        future = residual(y);
        future_ss = future.square().sum();
    }

    Tensor residual(const Tensor& rows) const {
        return rows - rows.matmul(basis.t()).matmul(basis);
    }

    Tensor single(const Tensor& rows) const {
        auto x = residual(rows);
        auto x_ss = x.square().sum(-1);
        auto den = x_ss * future_ss;
        auto valid = (x_ss > rank_tol) & (future_ss > rank_tol);
        return at::where(valid, x.matmul(future.t()).squeeze(-1).square() / den.clamp_min(rank_tol * rank_tol),
                         at::zeros_like(den)).clamp(0., 1.);
    }

    Tensor joint(const Tensor& rows) const {
        // (batch, sources, samples), all sources tested jointly.
        auto x = residual(rows);
        auto gram = x.bmm(x.transpose(1, 2));
        if (gram.is_cuda()) {
            // (the cuSOLVER handle of PyTorch that the eigensolver makes, solver_handle_room.h)
            const c10::cuda::CUDAGuard handle_guard(gram.device());
            tenex_code::require_torch_solver_handle_room("POINT");
        }
        auto [values, vectors] = at::linalg_eigh(gram);
        if (gram.is_cuda()) {
            const c10::cuda::CUDAGuard handle_guard(gram.device());
            tenex_code::note_torch_solver_handle();
        }
        auto keep = values > values.amax(-1, true).clamp_min(1.) * rank_tol;
        auto inv = at::where(keep, values.clamp_min(rank_tol).reciprocal(), at::zeros_like(values));
        auto cov = vectors.transpose(1, 2).bmm(x.matmul(future.t())).squeeze(-1);
        auto explained = (cov.square() * inv).sum(-1);
        return at::where(future_ss > rank_tol, explained / future_ss.clamp_min(rank_tol),
                         at::zeros_like(explained)).clamp(0., 1.);
    }
};

__global__ void gather(const double* values, const int* permutation, int64_t samples,
                       int64_t rows, int segment, double* out) {
    const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < rows * samples; i += stride) {
        const auto t = i % samples;
        const auto j = (i / samples) * (samples / segment) + t / segment;
        out[i] = values[static_cast<int64_t>(permutation[j]) * segment + t % segment];
    }
}

// --- the rows of a call ----------------------------------------------------------------------------------------------
//
// The engine holds the lagged rows of the past and of the future of the variables and the lagged rows of the
// conditions (their future, then their past): each row standardized within its segments, then lagged, centered and
// divided by its norm. They are made one block of rows at a time on the device (Engine::prepare): the rows of a block
// are copied from the host, standardized (standardized_rows), then lagged and normalized (lagged_rows) into the
// resident rows, which stay on the device, or in pinned host memory when they do not fit there beside one tile of a
// step; the tiles then copy their rows to the device. One block of threads sums each row of these kernels in a fixed
// order (row_sum), so the values of a row follow its own samples only, not the rows beside it in a block nor the
// place of the resident rows: the rows, and so the bits of a call, are the same on the device and in host memory.

// The threads of a block of the row kernels (a power of two).
constexpr int row_threads = 256;

// The sum of `value` over the threads of a block: in shared memory by halves, in the same order at every launch.
__device__ inline double row_sum(double value, double* shared) {
    shared[threadIdx.x] = value;
    __syncthreads();
    for (int half = row_threads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) shared[threadIdx.x] += shared[threadIdx.x + half];
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

// Row blockIdx.y of `in` (`n_time` values) in float64, standardized within segment blockIdx.x (from starts[s] to the
// next of the `n_seg` starts) when `standardize`: (x - mean) / sd with the population sd, or x - mean when the sd is 0.
// A value that is not finite sets *nonfinite.
template <typename T>
__global__ void standardized_rows(const T* in, int64_t n_time, const int64_t* starts, int64_t n_seg, int standardize,
                                  double* out, int* nonfinite) {
    __shared__ double shared[row_threads];
    const int64_t s = blockIdx.x;
    const int64_t begin = starts[s], end = s + 1 < n_seg ? starts[s + 1] : n_time;
    const T* x = in + static_cast<int64_t>(blockIdx.y) * n_time;
    double* y = out + static_cast<int64_t>(blockIdx.y) * n_time;
    double sum = 0.;
    for (int64_t t = begin + threadIdx.x; t < end; t += row_threads) {
        const double v = static_cast<double>(x[t]);
        if (!isfinite(v)) *nonfinite = 1;
        sum += v;
        y[t] = v;
    }
    if (!standardize) return;
    const double count = static_cast<double>(end - begin);
    const double mean = row_sum(sum, shared) / count;
    double squares = 0.;
    for (int64_t t = begin + threadIdx.x; t < end; t += row_threads) {
        const double d = y[t] - mean;
        squares += d * d;
    }
    const double sd = sqrt(row_sum(squares, shared) / count);
    const double scale = sd > 0. ? sd : 1.;
    for (int64_t t = begin + threadIdx.x; t < end; t += row_threads) y[t] = (y[t] - mean) / scale;
}

// Lagged row blockIdx.x: the values of row blockIdx.x of `in` (`n_time` values) at lag[j] + shift for the `samples`
// lags j, centered and divided by their norm (by 1 when the norm is 0), into row blockIdx.x of `out`.
__global__ void lagged_rows(const double* in, int64_t n_time, const int64_t* lag, int64_t samples, int64_t shift,
                            double* out) {
    __shared__ double shared[row_threads];
    const double* x = in + static_cast<int64_t>(blockIdx.x) * n_time + shift;
    double* y = out + static_cast<int64_t>(blockIdx.x) * samples;
    double sum = 0.;
    for (int64_t j = threadIdx.x; j < samples; j += row_threads) sum += x[lag[j]];
    const double mean = row_sum(sum, shared) / static_cast<double>(samples);
    double squares = 0.;
    for (int64_t j = threadIdx.x; j < samples; j += row_threads) {
        const double d = x[lag[j]] - mean;
        squares += d * d;
    }
    const double norm = sqrt(row_sum(squares, shared));
    const double scale = norm > 0. ? norm : 1.;
    for (int64_t j = threadIdx.x; j < samples; j += row_threads) y[j] = (x[lag[j]] - mean) / scale;
}

// --- the plan of the device memory of a call (pseudotime_memory.h) ---------------------------------------------------
//
// A step holds its tensors at one time, and its batches follow the samples and the sources, not the memory: a product
// of one row and a product of several rows round differently (cuBLAS takes another kernel), so a batch that followed
// the free memory would change the values with the load of the device. So one tile of a step (its score, one batch of
// candidate rows or one batch of surrogates) is the least unit of a call. Before any work, run() counts the
// preparation (one block of rows) and one tile of the first step beside the resident rows on the device; when they do
// not fit there, the resident rows stay in pinned host memory, and when the preparation or one tile does not fit
// alone, the call is refused with the typed refusal (tnx_pt::memory::check_capacity, capacity_refusal). It then counts
// every step and joint test that the call can reach with a bound that holds whatever the cache of the allocator that
// earlier steps leave (Engine::count_later_steps, scattered_need): when it fits, no later step can refuse, and the
// steps do not count their parts again; else each part of a step (its score, its first batch of candidates, its first
// batch of surrogates) counts its blocks from the cache as it is then (Engine::require_part) and, when they do not fit
// beside the resident rows on the device, moves the rows to pinned host memory (Engine::to_host), and is refused only
// when the part does not fit alone, naming the step, its conditioning set, the need and the room. The blocks of each
// part are the tensors of its PyTorch operations in the order of their allocation (tests/test_point_gaussian_plan.py
// runs calls at the edges of the plan); the workspace of an eigensolver is the buffer size that cuSOLVER gives for it
// on the handle of PyTorch.

// The largest batch of rows of a step whose rows are `width` sources wide (Engine::batch).
inline int64_t batch_rows(int64_t samples, int64_t width) {
    return std::max<int64_t>(1, std::min<int64_t>(32, (int64_t{1} << 23) / samples / std::max<int64_t>(width, 1)));
}

// The rows of a block of the preparation of rows of `n_time` values (Engine::prepare), from the shape only: those of a
// batch of a step of as many samples.
inline int64_t prepare_rows(int64_t n_time) { return batch_rows(n_time, 1); }

// The device workspace (bytes) of torch.linalg.eigh of `batch` symmetric m x m float64 matrices on the current device:
// syevjBatched for a batch of more than one matrix of at most 32 rows, else syevd, one matrix at a time (the routines
// of PyTorch 2.12, BatchLinearAlgebraLib linalg_eigh_cusolver), as cuSOLVER sizes them on the handle of PyTorch (its
// legacy and its 64-bit query of syevd, the larger; a legacy query that fails for an order beyond its 32-bit sizes
// leaves the 64-bit one).
inline int64_t eigh_workspace_bytes(int64_t m, int64_t batch) {
    tenex_code::require_torch_solver_handle_room("POINT");
    const cusolverDnHandle_t handle = tenex_code::torch_solver_handle();
    tenex_code::note_torch_solver_handle();
    const int rows = static_cast<int>(std::max<int64_t>(m, 1));
    int lwork = 0;
    if (batch > 1 && m <= 32) {
        syevjInfo_t params = nullptr;
        TORCH_CHECK(cusolverDnCreateSyevjInfo(&params) == CUSOLVER_STATUS_SUCCESS, "cusolverDnCreateSyevjInfo");
        const cusolverStatus_t status = cusolverDnDsyevjBatched_bufferSize(
            handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, rows, nullptr, rows, nullptr, &lwork, params,
            static_cast<int>(batch));
        cusolverDnDestroySyevjInfo(params);
        TORCH_CHECK(status == CUSOLVER_STATUS_SUCCESS, "cusolverDnDsyevjBatched_bufferSize failed");
        return 8 * std::max<int64_t>(lwork, 1);
    }
    int64_t bytes = 0;
    if (cusolverDnDsyevd_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, rows, nullptr, rows,
                                    nullptr, &lwork) == CUSOLVER_STATUS_SUCCESS)
        bytes = 8 * std::max<int64_t>(lwork, 1);
    cusolverDnParams_t params = nullptr;
    if (cusolverDnCreateParams(&params) == CUSOLVER_STATUS_SUCCESS) {
        size_t device_bytes = 0, host_bytes = 0;
        if (cusolverDnXsyevd_bufferSize(handle, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, rows,
                                        CUDA_R_64F, nullptr, rows, CUDA_R_64F, nullptr, CUDA_R_64F, &device_bytes,
                                        &host_bytes) == CUSOLVER_STATUS_SUCCESS)
            bytes = std::max<int64_t>(bytes, static_cast<int64_t>(device_bytes));
        cusolverDnDestroyParams(params);
    }
    TORCH_CHECK(bytes > 0, "cusolverDnDsyevd_bufferSize failed");
    return bytes;
}

// The blocks of the torch.linalg.eigh of `batch` m x m float64 matrices: the values, the vectors (a copy of the
// matrices), the infos and the workspace.
inline std::vector<int64_t> eigh_blocks(int64_t m, int64_t batch) {
    return {8 * batch * m, 8 * batch * m * m, 4 * batch, eigh_workspace_bytes(m, batch)};
}

inline void append(std::vector<int64_t>& to, const std::vector<int64_t>& blocks) {
    to.insert(to.end(), blocks.begin(), blocks.end());
}

// The blocks of the preparation of `rows` rows of `n_time` values (Engine::prepare), after `held`: the lags, the
// segment starts and the flag of the call, then one block of rows from the host (values of `in_bytes`) and in
// float64, and, when the resident rows are in host memory, the lagged rows of the block on their way there.
inline std::vector<int64_t> prepare_blocks(std::vector<int64_t> held, int64_t rows, int64_t in_bytes, int64_t n_time,
                                           int64_t samples, int64_t n_seg, bool host) {
    append(held, {8 * samples, 8 * n_seg, 4});
    if (rows == 0) return held;
    const int64_t block = std::min(rows, prepare_rows(n_time));
    append(held, {block * n_time * in_bytes, 8 * block * n_time});
    if (host) append(held, {8 * block * samples, 8 * block * samples});
    return held;
}

// The blocks of a ConditionalScore of k conditioning rows of `samples` values, after the tensors `held`: the
// conditioning rows (Engine::conditioning), the Gram matrix and its eigensolver, the largest value and its threshold,
// the mask and the scales, the basis before and after its scaling, and the residual of the target and its sum of
// squares.
inline std::vector<int64_t> score_blocks(std::vector<int64_t> held, int64_t k, int64_t samples) {
    const int64_t ks = 8 * k * samples, s = 8 * samples;
    append(held, {ks, 8 * k * k});
    append(held, eigh_blocks(k, 1));
    append(held, {8, 8, k, 8 * k, 8 * k, 8 * k, 8 * k, ks, ks, 8 * k, s, s, s, 8});
    return held;
}

// The blocks of ConditionalScore::single of `b` rows of `samples` values (beside the score): the rows, the residual
// (the projections, the projected rows and the residual rows; the squares of the residual take the place of the
// projected rows), and the scores of the rows and their largest.
inline std::vector<int64_t> single_blocks(std::vector<int64_t> held, int64_t b, int64_t k, int64_t samples) {
    const int64_t bs = 8 * b * samples;
    append(held, {bs, 8 * b * k, bs, bs});
    append(held, {8 * b, 8 * b, b, 1, b, 8 * b, 8 * b, 8 * b, 8 * b, 8 * b, 8 * b, 8 * b, 8, 8});
    return held;
}

// The blocks of the permutations of `count` surrogates of `domain` values (Engine::permutations, by its stream).
inline std::vector<int64_t> permutation_blocks(int64_t count, int64_t domain, int rng) {
    const int64_t cells = count * domain;
    if (rng == 0) return {4 * cells, 8 * cells, 4 * cells};
    return {4 * cells};
}

// The blocks of one batch of b surrogates of a source in a single test of a score of k rows (Engine::single_test),
// after `held`: the null scores, the permutations, the row of the source and its shuffled rows with their scores
// (single_blocks), and the new null scores and their count.
inline std::vector<int64_t> surrogate_blocks(std::vector<int64_t> held, int64_t b, int64_t k, int64_t samples,
                                             int64_t domain, int rng) {
    held.push_back(8 * b);
    append(held, permutation_blocks(b, domain, rng));
    held.push_back(8 * samples);
    held = single_blocks(std::move(held), b, k, samples);
    append(held, {8 * b, b, 8});
    return held;
}

// The blocks of one batch of b sets of m rows in the final joint test over a score of k rows (Engine::joint_test, or
// the selected rows themselves for b = 1 without `surrogates`), after `held`: the rows, the permutations and the row of
// a source with its shuffled rows, the residuals, the Gram matrices and their eigensolver, and the scores.
inline std::vector<int64_t> joint_blocks(std::vector<int64_t> held, int64_t m, int64_t k, int64_t samples,
                                         int64_t domain, int rng, int64_t b, bool surrogates) {
    const int64_t bms = 8 * b * m * samples;
    held.push_back(bms);
    if (surrogates) {
        append(held, permutation_blocks(b, domain, rng));
        append(held, {8 * samples, 8 * b * samples});
    }
    append(held, {8 * b * m * k, bms, bms, 8 * b * m * m});
    append(held, eigh_blocks(m, b));
    for (int i = 0; i < 8; ++i) held.push_back(8 * b * m);
    append(held, {b * m, 8 * b, 8 * b, 8 * b, 8 * b, 1, 8, 8 * b, 8 * b, 8 * b, 8 * b, b, 8});
    return held;
}

// The blocks of a forward step at k conditioning rows (its score, its first batch of c candidate rows and its first
// batch of b surrogates) as if all were held at one time from the start of the step, after `held`: a bound of the
// step from a cache without the blocks of earlier steps.
inline std::vector<int64_t> step_blocks(const std::vector<int64_t>& held, int64_t k, int64_t c, int64_t b,
                                        int64_t samples, int64_t domain, int rng) {
    std::vector<int64_t> blocks = score_blocks(held, k, samples);
    blocks = single_blocks(std::move(blocks), c, k, samples);
    return surrogate_blocks(std::move(blocks), b, k, samples, domain, rng);
}

// The blocks of the final joint test of m sources (its score of k rows, the selected rows and the first batch of b
// sets of surrogates), as step_blocks.
inline std::vector<int64_t> final_blocks(const std::vector<int64_t>& held, int64_t m, int64_t k, int64_t b,
                                         int64_t samples, int64_t domain, int rng) {
    std::vector<int64_t> blocks = score_blocks(held, k, samples);
    blocks = joint_blocks(std::move(blocks), m, k, samples, domain, rng, 1, false);
    return joint_blocks(std::move(blocks), m, k, samples, domain, rng, b, true);
}

// The device memory that the blocks `sizes` of a step can take, whatever the cache that earlier steps left: a block of
// the small pool (at most 1 MiB) holds at most one segment of 2 MiB, a block of the large pool at most one segment of
// `largest` bytes (the largest segment that the call can make or find cached), and a segment that holds no block goes
// back to the driver before the allocator fails. So the step fits in this many bytes in any order of its blocks and
// any placement of them in the cache: the bound of the up-front count of the later steps (Engine::count_later_steps).
inline int64_t scattered_need(const std::vector<int64_t>& sizes, int64_t largest) {
    constexpr int64_t mib = int64_t{1} << 20;
    int64_t need = 0;
    for (const int64_t size : sizes)
        if (size > 0) need += tnx_pt::memory::AllocatorRules::request(size) <= mib ? 2 * mib : largest;
    return need;
}

// The largest segment that blocks of `sizes` make in the large pool when no free block takes them.
inline int64_t largest_segment(const std::vector<int64_t>& sizes) {
    constexpr int64_t mib = int64_t{1} << 20;
    int64_t largest = 0;
    for (const int64_t size : sizes)
        if (size > 0 && tnx_pt::memory::AllocatorRules::request(size) > mib)
            largest = std::max(largest, tnx_pt::memory::new_segment_bytes({size}, {}, {}));
    return largest;
}

// Whether the larger of `phases`, the blocks of one tile held at one time, fits the room of the device beside the free
// blocks of the allocator (tnx_pt::memory::check_capacity).
inline tnx_pt::memory::CapacityCheck tile_check(const std::vector<std::vector<int64_t>>& phases,
                                                c10::DeviceIndex device) {
    return tnx_pt::memory::check_capacity(
        [&] {
            int64_t need = 0;
            for (const auto& phase : phases) need = std::max(need, tnx_pt::memory::blocks_need(phase, device));
            return need;
        },
        device);
}

inline std::string tile_detail(const std::string& tile, bool host) {
    return " (one tile, its least unit: " + tile +
           (host ? ", with the resident rows in pinned host memory" : ", beside the rows that stay resident") +
           "; the tiles run one after another and their rows follow the samples and the sources, not the memory)";
}

// The residency of the calls of this process (for the tests): calls whose resident rows stayed on the device, calls
// that held them in pinned host memory from the start, calls that moved them there at a later step, and the parts of
// steps that counted their blocks (none in a call whose up-front count of its later steps fits).
inline std::array<std::atomic<int64_t>, 4>& residency() {
    static std::array<std::atomic<int64_t>, 4> counts{};
    return counts;
}

// The residency of a call, before any work (run): on the device (false) when the resident rows, the preparation and
// one tile of the first step (the row of the target, the score, the first batch of `candidates` rows and the first
// batch of `surrogates`) fit there together, else in pinned host memory (true) when the preparation and
// one tile fit alone; else the typed refusal of the call, naming the larger of the two as its least unit.
inline bool rows_on_host(int64_t n_vars, int64_t n_time, int64_t in_bytes, int64_t n_conditions, int64_t samples,
                         int64_t n_seg, int64_t domain, int rng, int64_t candidates, int64_t surrogates,
                         c10::DeviceIndex device) {
    const int64_t n_extra = 2 * n_conditions, vs = 8 * n_vars * samples;
    const std::vector<int64_t> resident = {vs, vs, 8 * n_extra * samples};
    const auto preparation = [&](const std::vector<int64_t>& held, bool host) {
        return std::vector<std::vector<int64_t>>{
            prepare_blocks(held, n_vars, in_bytes, n_time, samples, n_seg, host),
            prepare_blocks(held, n_conditions, 8, n_time, samples, n_seg, host)};
    };
    // (the row of the target, then each part of the first step: its score, then its first batch of candidates and its
    // first batch of surrogates beside the basis of the score; each part counts itself again from the cache as it is
    // when it starts, Engine::require_part)
    std::vector<std::vector<int64_t>> first = {{8 * samples}};
    if (candidates > 0) {
        const int64_t k = 1 + n_extra, s = 8 * samples;
        const std::vector<int64_t> scored = {s, 8 * k * samples, s, 8};
        first = {score_blocks({s}, k, samples), single_blocks(scored, candidates, k, samples),
                 surrogate_blocks(scored, surrogates, k, samples, domain, rng)};
    }
    std::vector<std::vector<int64_t>> on_device = preparation(resident, false);
    for (const auto& phase : first) {
        std::vector<int64_t> blocks = resident;
        append(blocks, phase);
        on_device.push_back(std::move(blocks));
    }
    if (tile_check(on_device, device).fits) return false;
    const std::vector<std::vector<int64_t>> on_host = preparation({}, true);
    std::vector<std::vector<int64_t>> all = on_host;
    all.insert(all.end(), first.begin(), first.end());
    const tnx_pt::memory::CapacityCheck check = tile_check(all, device);
    if (check.fits) return true;
    int64_t prepare_need = 0, tile_need = 0;
    for (const auto& phase : on_host) prepare_need = std::max(prepare_need, tnx_pt::memory::blocks_need(phase, device));
    for (const auto& phase : first) tile_need = std::max(tile_need, tnx_pt::memory::blocks_need(phase, device));
    const std::string tile =
        prepare_need > tile_need
            ? "a block of " + std::to_string(std::min(std::max(n_vars, n_conditions), prepare_rows(n_time))) +
                  " rows of the preparation of the rows"
            : "the first step at " + std::to_string(1 + n_extra) + " conditioning rows, " +
                  std::to_string(candidates) + " candidate rows and " + std::to_string(surrogates) + " surrogates";
    throw tnx_pt::memory::capacity_refusal(
        "Gaussian POINT of " + std::to_string(n_vars) + " variables over " + std::to_string(samples) + " samples",
        check, device, tile_detail(tile, true));
}

class Engine {
    Tensor past, future, extra;   // the resident rows: on the device, or in pinned host memory (host)
    Opts opts;
    const int segment;
    const int64_t samples;
    const int64_t domain;
    const int64_t n_extra;
    const c10::DeviceIndex device;
    const at::TensorOptions rows_options;   // float64 on the device
    cudaStream_t stream;
    Pcg64 shared;
    bool host;
    bool late_fit = false;   // one tile of every later step fits (count_later_steps)
    const std::string name;

    // Copies rows `ids` of the resident rows `from` into rows `at`.. of the device rows `to`, a run of consecutive
    // rows in one copy (from the device or from pinned host memory: the same values).
    void copy_rows(const Tensor& to, int64_t at, const Tensor& from, const Indices& ids) const {
        double* out = to.data_ptr<double>() + at * samples;
        const double* in = from.data_ptr<double>();
        for (std::size_t i = 0; i < ids.size();) {
            std::size_t j = i + 1;
            while (j < ids.size() && ids[j] == ids[j - 1] + 1) ++j;
            CK(cudaMemcpyAsync(out + static_cast<int64_t>(i) * samples, in + ids[i] * samples,
                               (j - i) * static_cast<std::size_t>(samples) * sizeof(double), cudaMemcpyDefault,
                               stream));
            i = j;
        }
    }

    // Rows `ids` of the resident rows `from`, on the device.
    Tensor rows(const Tensor& from, const Indices& ids) const {
        auto out = torch::empty({static_cast<int64_t>(ids.size()), samples}, rows_options);
        copy_rows(out, 0, from, ids);
        return out;
    }

    // The conditioning rows of a score: the past of the target, the conditions and the past of the sources `ids`.
    Tensor conditioning(int64_t target, const Indices& ids) const {
        auto out = torch::empty({1 + n_extra + static_cast<int64_t>(ids.size()), samples}, rows_options);
        copy_rows(out, 0, past, {target});
        Indices conditions(static_cast<std::size_t>(n_extra));
        std::iota(conditions.begin(), conditions.end(), int64_t{0});
        copy_rows(out, 1, extra, conditions);
        copy_rows(out, 1 + n_extra, past, ids);
        return out;
    }

    // Fills `rows` x samples resident rows at `past_rows` and `future_rows` (on the device, or in pinned host memory)
    // from the host rows `values`, a block of prepare_rows rows at a time: copied to the device, standardized within
    // their segments when `standardize`, then lagged (by 0 and by tau) and normalized.
    void prepare(const Tensor& values, const Tensor& lag, const Tensor& starts, int64_t tau, bool standardize,
                 double* past_rows, double* future_rows, const Tensor& nonfinite) {
        const int64_t count_rows = values.size(0), n_time = values.size(1), n_seg = starts.size(0);
        if (count_rows == 0) return;
        const int64_t block = std::min(count_rows, prepare_rows(n_time));
        Tensor upload = torch::empty({block, n_time}, rows_options.dtype(values.scalar_type()));
        Tensor work = torch::empty({block, n_time}, rows_options);
        Tensor stage_past, stage_future;
        if (host) {
            stage_past = torch::empty({block, samples}, rows_options);
            stage_future = torch::empty({block, samples}, rows_options);
        }
        for (int64_t first = 0; first < count_rows; first += block) {
            const int64_t count = std::min(block, count_rows - first);
            upload.narrow(0, 0, count).copy_(values.narrow(0, first, count));
            const dim3 grid(static_cast<unsigned>(n_seg), static_cast<unsigned>(count));
            if (values.scalar_type() == at::kFloat)
                standardized_rows<float><<<grid, row_threads, 0, stream>>>(
                    upload.data_ptr<float>(), n_time, starts.data_ptr<int64_t>(), n_seg, standardize ? 1 : 0,
                    work.data_ptr<double>(), nonfinite.data_ptr<int>());
            else
                standardized_rows<double><<<grid, row_threads, 0, stream>>>(
                    upload.data_ptr<double>(), n_time, starts.data_ptr<int64_t>(), n_seg, standardize ? 1 : 0,
                    work.data_ptr<double>(), nonfinite.data_ptr<int>());
            CK(cudaGetLastError());
            double* to_past = host ? stage_past.data_ptr<double>() : past_rows + first * samples;
            double* to_future = host ? stage_future.data_ptr<double>() : future_rows + first * samples;
            lagged_rows<<<static_cast<unsigned>(count), row_threads, 0, stream>>>(
                work.data_ptr<double>(), n_time, lag.data_ptr<int64_t>(), samples, 0, to_past);
            lagged_rows<<<static_cast<unsigned>(count), row_threads, 0, stream>>>(
                work.data_ptr<double>(), n_time, lag.data_ptr<int64_t>(), samples, tau, to_future);
            CK(cudaGetLastError());
            if (host) {
                const std::size_t bytes = static_cast<std::size_t>(count * samples) * sizeof(double);
                CK(cudaMemcpyAsync(past_rows + first * samples, to_past, bytes, cudaMemcpyDeviceToHost, stream));
                CK(cudaMemcpyAsync(future_rows + first * samples, to_future, bytes, cudaMemcpyDeviceToHost, stream));
            }
        }
        // (the blocks of the preparation are freed after their copies)
        CK(cudaStreamSynchronize(stream));
    }

    // Moves the resident rows to pinned host memory: the same values, which the tiles then copy to the device.
    void to_host() {
        const auto pinned = at::TensorOptions().dtype(at::kDouble).pinned_memory(true);
        for (Tensor* resident : {&past, &future, &extra}) {
            Tensor moved = torch::empty(resident->sizes(), pinned);
            if (resident->numel() > 0)
                CK(cudaMemcpyAsync(moved.data_ptr<double>(), resident->data_ptr<double>(), resident->nbytes(),
                                   cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            *resident = moved;
        }
        host = true;
        ++residency()[2];
    }

    // One part of a step, whose blocks (made in this order) are `blocks`, counted from the cache of the device as it is
    // now, when the up-front count of the later steps did not fit: when it does not fit beside the resident rows on the
    // device, they move to pinned host memory and the part is counted again; a part that does not fit alone is refused.
    // (The blocks of each part as if held at one time from its start bound what the allocator takes for them; a later
    // batch of a part of the same or fewer rows takes the blocks that the first one freed.)
    void require_part(const std::vector<int64_t>& blocks, const std::string& what, const std::string& tile) {
        if (late_fit) return;
        ++residency()[3];
        tnx_pt::memory::CapacityCheck check = tile_check({blocks}, device);
        if (!check.fits && !host) {
            to_host();
            check = tile_check({blocks}, device);
        }
        if (!check.fits) throw tnx_pt::memory::capacity_refusal(what, check, device, tile_detail(tile, host));
    }

    Tensor permutations(int64_t target, int stage, int64_t step, int64_t first, int64_t count) {
        auto int_options = rows_options.dtype(torch::kInt32);
        if (opts.rng == 1) {
            std::vector<int> host_rows(count * domain);
            for (int64_t q = 0; q < count; ++q)
                shared.permutation(domain, host_rows.data() + q * domain);
            return torch::tensor(host_rows, torch::dtype(torch::kInt32)).to(rows_options.device());
        }
        auto perm = torch::empty({count, domain}, int_options);
        if (opts.rng == 2) {
            auto key = seedseq_u64({opts.seed, uint64_t(target), uint64_t(stage), uint64_t(step),
                                    0, 0x626A}, 1)[0];
            auto d = bij_dom(domain, opts.bij_rounds, opts.bij_fy_max);
            launch_bij(key, first, count, d, nullptr, nullptr, domain, perm.data_ptr<int>(), stream);
        } else {
            auto key = key_seed({opts.seed, uint64_t(target), uint64_t(stage), uint64_t(step), 0});
            auto keys = torch::empty({count, domain}, rows_options.dtype(torch::kUInt64));
            auto scratch = torch::empty({count, domain}, int_options);
            int bits = 4;
            while ((1LL << (bits + 1)) * 8 <= domain && bits < 12) ++bits;
            auto lanes = 256ULL * std::min<int64_t>(272, (opts.n_surr * domain + 255) / 256);
            k_perm_rows<<<static_cast<int>(count), 1024, size_t(4 << bits), stream>>>(
                key, domain, first, lanes, bits, keys.data_ptr<uint64_t>(), scratch.data_ptr<int>(),
                perm.data_ptr<int>());
            CK(cudaGetLastError());
        }
        return perm;
    }

    Tensor shuffled(int64_t source, const Tensor& perm, int64_t count) {
        const Tensor values = rows(past, {source});
        auto result = torch::empty({count, samples}, rows_options);
        gather<<<grid_for(count * samples), 256, 0, stream>>>(
            values.data_ptr<double>(), perm.data_ptr<int>(), samples, count, segment, result.data_ptr<double>());
        CK(cudaGetLastError());
        return result;
    }

    int64_t batch(int64_t width = 1) const {
        // Limit the temporary row tensors regardless of sample or source count (batch_rows, which the plan counts).
        return batch_rows(samples, width);
    }

    double single_test(const ConditionalScore& score, int64_t target, int stage, int64_t step,
                       const Indices& tested, double observed) {
        int hits = 0;
        for (int64_t first = 0; first < opts.n_surr; first += batch()) {
            auto count = std::min<int64_t>(batch(), opts.n_surr - first);
            auto null = torch::zeros({count}, rows_options);
            auto perm = permutations(target, stage, step, first, count);
            for (auto source : tested)
                null = at::maximum(null, score.single(shuffled(source, perm, count)));
            hits += null.ge(observed).sum().item<int>();
        }
        return (hits + 1.0) / (opts.n_surr + 1.0);
    }

    double joint_test(const ConditionalScore& score, int64_t target, const Indices& selected, double observed) {
        int hits = 0;
        auto step_size = batch(selected.size());
        for (int64_t first = 0; first < opts.n_surr; first += step_size) {
            auto count = std::min<int64_t>(step_size, opts.n_surr - first);
            auto null = torch::empty({count, static_cast<int64_t>(selected.size()), samples}, rows_options);
            for (size_t j = 0; j < selected.size(); ++j) {
                auto perm = permutations(target, 3, j, first, count);
                null.select(1, j).copy_(shuffled(selected[j], perm, count));
            }
            hits += score.joint(null).ge(observed).sum().item<int>();
        }
        return (hits + 1.0) / (opts.n_surr + 1.0);
    }

    // the TE in bits of a squared (multiple) partial correlation, with the fixed log1p of gaussian_te_fixed_math.h (the
    // TE of the Gaussian estimators), so the bits do not depend on the C library
    static double bits(double r2) {
        return -0.5 * gaussian_te::fixed_math::log1p(-std::min(r2, std::nextafter(1., 0.))) / 0.69314718055994530942;
    }

public:
    // The resident rows of `data` (variables x time points, on the host) and of `conditions` (conditions x time
    // points), at the lags `lag` and lag + tau, made on the current device (prepare) and held there, or in pinned host
    // memory when `on_host` (rows_on_host).
    Engine(const Tensor& data, const Tensor& conditions, const Tensor& lag, int64_t tau, const Tensor& starts,
           bool standardize, bool on_host, const Opts& o, int segment_length)
        : opts(o), segment(segment_length), samples(lag.size(0)), domain(samples / segment_length),
          n_extra(2 * conditions.size(0)), device(c10::cuda::current_device()),
          rows_options(at::TensorOptions().dtype(at::kDouble).device(at::kCUDA, device)),
          stream(at::cuda::getCurrentCUDAStream(device).stream()), shared(o.seed), host(on_host),
          name("the Gaussian POINT of " + std::to_string(data.size(0)) + " variables over " +
               std::to_string(lag.size(0)) + " samples") {
        const auto place = host ? at::TensorOptions().dtype(at::kDouble).pinned_memory(true) : rows_options;
        past = torch::empty({data.size(0), samples}, place);
        future = torch::empty({data.size(0), samples}, place);
        extra = torch::empty({n_extra, samples}, place);
        const Tensor lags = lag.to(rows_options.device());
        const Tensor segment_starts = starts.to(rows_options.device());
        const Tensor nonfinite = torch::zeros({1}, rows_options.dtype(torch::kInt32));
        prepare(data, lags, segment_starts, tau, standardize, past.data_ptr<double>(), future.data_ptr<double>(),
                nonfinite);
        // (the conditions: their future rows first, then their past rows)
        const int64_t n_conditions = conditions.size(0);
        prepare(conditions, lags, segment_starts, tau, standardize, extra.data_ptr<double>() + n_conditions * samples,
                extra.data_ptr<double>(), nonfinite);
        TORCH_CHECK(nonfinite.item<int>() == 0, "Gaussian POINT requires finite data and conditions");
        ++residency()[host ? 1 : 0];
    }

    // The up-front count of the later steps of a call whose selections take at most `m_max` sources of a pool of `pool`
    // sources (whose first batch of candidates has at most `pool` rows): every forward
    // step that the call can reach (1 + the conditions + 0 .. m_max - 1 selected sources; a pruning step scores at most
    // the set of the last forward step) and the joint test of every 1 .. m_max sources, each with all its blocks held
    // at one time and each block holding a whole segment of its pool (scattered_need: the cache that earlier steps
    // leave can place a block in a larger cached segment), beside the resident rows and the row of the target. When
    // the largest fits, no later step can refuse, and the steps do not count their parts again (require_part).
    void count_later_steps(int64_t m_max, int64_t pool) {
        const int64_t k0 = 1 + n_extra;
        const int64_t candidates = std::min<int64_t>(batch(), pool), surrogates = std::min<int64_t>(batch(), opts.n_surr);
        std::vector<std::vector<int64_t>> steps;
        for (int64_t chosen = 0; chosen < m_max; ++chosen)
            steps.push_back(step_blocks({8 * samples}, k0 + chosen, candidates, surrogates, samples, domain, opts.rng));
        if (opts.final_test)
            for (int64_t m = 1; m <= m_max; ++m)
                steps.push_back(final_blocks({8 * samples}, m, k0, std::min<int64_t>(batch(m), opts.n_surr), samples,
                                             domain, opts.rng));
        if (steps.empty()) {
            late_fit = true;
            return;
        }
        // (the largest segment: of a block of a step, or a segment of the cache without a tensor now)
        int64_t largest = 0;
        for (const auto& blocks : steps) largest = std::max(largest, largest_segment(blocks));
        const tnx_pt::memory::CachedBlocks cache = tnx_pt::memory::cached_blocks(device);
        for (const int64_t size : cache.large_whole) largest = std::max(largest, size);
        late_fit = tnx_pt::memory::check_capacity(
                       [&] {
                           int64_t need = 0;
                           for (const auto& blocks : steps) need = std::max(need, scattered_need(blocks, largest));
                           return need;
                       },
                       device)
                       .fits;
    }

    Result run(int64_t target, const Indices& pool) {
        const std::string of = " of target " + std::to_string(target) + " of " + name;
        const auto at_k = [](int64_t k) { return " at " + std::to_string(k) + " conditioning rows"; };
        require_part({8 * samples}, "the row" + of, "the row of the target");
        const Tensor y = rows(future, {target});
        Indices remaining = pool, selected;
        remaining.erase(std::remove(remaining.begin(), remaining.end(), target), remaining.end());
        std::vector<Record> log;
        const int64_t candidate_batch = batch(), surrogates = std::min<int64_t>(batch(), opts.n_surr);
        for (int step = 0; !remaining.empty() && (opts.max_steps < 0 || step < opts.max_steps); ++step) {
            // (each part of the step at its conditioning set: the score, the first batch of candidates, the first
            // batch of surrogates)
            const int64_t k = 1 + n_extra + static_cast<int64_t>(selected.size());
            const std::string what = "the forward step " + std::to_string(step + 1) + of;
            require_part(score_blocks({}, k, samples), what, "the score" + at_k(k));
            ConditionalScore score(conditioning(target, selected), y);
            const int64_t first = std::min<int64_t>(candidate_batch, remaining.size());
            require_part(single_blocks({}, first, k, samples), what,
                         std::to_string(first) + " candidate rows" + at_k(k));
            double best = -1.;
            int64_t winner = 0;
            for (int64_t i = 0; i < static_cast<int64_t>(remaining.size()); i += candidate_batch) {
                Indices chunk(remaining.begin() + i,
                              remaining.begin() + std::min<int64_t>(i + candidate_batch, remaining.size()));
                auto [value, pos] = score.single(rows(past, chunk)).max(0);
                double v = value.item<double>();
                if (v > best) {
                    best = v;
                    winner = i + pos.item<int64_t>();
                }
            }
            auto source = remaining[winner];
            require_part(surrogate_blocks({}, surrogates, k, samples, domain, opts.rng), what,
                         std::to_string(surrogates) + " surrogates" + at_k(k));
            const auto p = single_test(score, target, 1, step, opts.test == 1 ? remaining : Indices{source}, best);
            log.emplace_back(1, Indices{source}, bits(best), p);
            if (p >= opts.alpha) break;
            selected.push_back(source);
            remaining.erase(remaining.begin() + winner);
        }
        for (int step = 0; opts.pruning && !selected.empty(); ++step) {
            const int64_t k = static_cast<int64_t>(n_extra + selected.size());
            const std::string what = "the pruning step " + std::to_string(step + 1) + of;
            size_t worst = 0;
            double weakest = 2.;
            for (size_t i = 0; i < selected.size(); ++i) {
                auto rest = selected;
                auto source = rest[i];
                rest.erase(rest.begin() + i);
                require_part(score_blocks({}, k, samples), what, "the score" + at_k(k));
                const ConditionalScore without(conditioning(target, rest), y);
                require_part(single_blocks({}, 1, k, samples), what, "1 row" + at_k(k));
                auto r2 = without.single(rows(past, {source})).item<double>();
                if (r2 < weakest) {
                    weakest = r2;
                    worst = i;
                }
            }
            auto rest = selected;
            auto source = rest[worst];
            rest.erase(rest.begin() + worst);
            require_part(score_blocks({}, k, samples), what, "the score" + at_k(k));
            ConditionalScore score(conditioning(target, rest), y);
            require_part(surrogate_blocks({}, surrogates, k, samples, domain, opts.rng), what,
                         std::to_string(surrogates) + " surrogates" + at_k(k));
            const auto p = single_test(score, target, 2, step, {source}, weakest);
            log.emplace_back(2, Indices{source}, bits(weakest), p);
            if (p < opts.alpha) break;
            selected.swap(rest);
        }
        double p = opts.final_test ? 1. : std::nan("");
        if (opts.final_test && !selected.empty()) {
            const int64_t m = static_cast<int64_t>(selected.size()), k = 1 + n_extra;
            const int64_t b = std::min<int64_t>(batch(m), opts.n_surr);
            const std::string what = "the joint test" + of;
            require_part(score_blocks({}, k, samples), what, "the score" + at_k(k));
            ConditionalScore score(conditioning(target, {}), y);
            require_part(joint_blocks({}, m, k, samples, domain, opts.rng, 1, false), what,
                         std::to_string(m) + " selected sources");
            auto observed = score.joint(rows(past, selected).unsqueeze(0)).item<double>();
            require_part(joint_blocks({}, m, k, samples, domain, opts.rng, b, true), what,
                         std::to_string(m) + " selected sources and " + std::to_string(b) + " surrogates");
            p = joint_test(score, target, selected, observed);
            log.emplace_back(3, selected, bits(observed), p);
        }
        return {target, std::move(selected), p, std::move(log)};
    }
};

// A Gaussian POINT call on device `device`: `data` (variables x time points, float32 or float64) and `conditions`
// (conditions x time points, float64) on the host, the lags `lag` of the past (the future at lag + tau) and the
// segment starts `starts` (int64, on the host).
std::vector<Result> run(const Tensor& data, const Tensor& conditions, const Tensor& lag, int64_t tau,
                        const Tensor& starts, bool standardize, int device, const Indices& targets,
                        const Indices& sources, int segment, const Opts& o) {
    TORCH_CHECK(data.device().is_cpu() && (data.scalar_type() == at::kFloat || data.scalar_type() == at::kDouble) &&
                    data.dim() == 2 && data.is_contiguous(),
                "invalid Gaussian POINT data");
    const int64_t n_vars = data.size(0), n_time = data.size(1);
    TORCH_CHECK(conditions.device().is_cpu() && conditions.scalar_type() == at::kDouble && conditions.dim() == 2 &&
                    conditions.size(1) == n_time && conditions.is_contiguous(),
                "invalid Gaussian POINT conditions");
    TORCH_CHECK(lag.device().is_cpu() && lag.scalar_type() == at::kLong && lag.dim() == 1 && lag.is_contiguous() &&
                    tau >= 1,
                "invalid Gaussian POINT lags");
    TORCH_CHECK(starts.device().is_cpu() && starts.scalar_type() == at::kLong && starts.dim() == 1 &&
                    starts.is_contiguous() && starts.size(0) >= 1 && starts.size(0) <= INT32_MAX,
                "invalid Gaussian POINT segments");
    const int64_t samples = lag.size(0);
    TORCH_CHECK(segment > 0 && samples >= 2 && samples % segment == 0 && samples <= INT32_MAX,
                "invalid Gaussian POINT sample or segment count");
    const int64_t* lags = lag.data_ptr<int64_t>();
    for (int64_t j = 0; j < samples; ++j)
        TORCH_CHECK(lags[j] >= 0 && lags[j] + tau < n_time, "invalid Gaussian POINT lag");
    const int64_t* first = starts.data_ptr<int64_t>();
    TORCH_CHECK(first[0] == 0, "invalid Gaussian POINT segments");
    for (int64_t s = 1; s < starts.size(0); ++s)
        TORCH_CHECK(first[s] > first[s - 1] && first[s] < n_time, "invalid Gaussian POINT segments");
    TORCH_CHECK(o.alpha > 0 && o.alpha < 1 && o.n_surr > 0 && o.rng >= 0 && o.rng <= 2,
                "invalid Gaussian POINT options");
    for (const auto& ids : {&targets, &sources})
        for (auto id : *ids)
            TORCH_CHECK(id >= 0 && id < n_vars, "invalid Gaussian POINT variable index");
    TORCH_CHECK(device >= 0 && device < at::cuda::device_count(), "invalid Gaussian POINT device");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::NoGradGuard no_grad;
    // (the cuBLAS handle of PyTorch, with the image of cuBLAS under eager loading, before the plans and the products)
    tenex_code::require_torch_blas_image("POINT", tenex_code::kBlasFloat64);   // (its rows in float64, rows_options)
    // (the most sources that a selection can take)
    const int64_t m_max = o.max_steps < 0 ? static_cast<int64_t>(sources.size())
                                          : std::min<int64_t>(sources.size(), o.max_steps);
    const int64_t first_batch = batch_rows(samples, 1);
    const bool on_host = rows_on_host(n_vars, n_time, data.element_size(), conditions.size(0), samples,
                                      starts.size(0), samples / segment, o.rng,
                                      m_max > 0 ? std::min<int64_t>(first_batch, sources.size()) : 0,
                                      std::min<int64_t>(first_batch, o.n_surr), static_cast<c10::DeviceIndex>(device));
    Engine engine(data, conditions, lag, tau, starts, standardize, on_host, o, segment);
    engine.count_later_steps(m_max, static_cast<int64_t>(sources.size()));
    std::vector<Result> result;
    result.reserve(targets.size());
    for (auto target : targets) result.push_back(engine.run(target, sources));
    return result;
}

}  // namespace point_gaussian
