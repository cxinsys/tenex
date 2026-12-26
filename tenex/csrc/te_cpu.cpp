// Portable CPU TE kernel. Histograms and workers are owned by C++.
// Each directed pair is evaluated independently in a fixed bin order.
#include "torch_bindings.h"
#include "test_hooks.h"
#include <torch/version.h>
#include <ATen/Parallel.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "thread_group.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <numeric>
#include <optional>
#include <chrono>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
// (the restrict qualifier of the GCC spelling, which the scalar fold routines below use)
#define __restrict__ __restrict
#endif

#include "fdr_select.h"
#include "gaussian_te_fixed_math.h"
#include "kmeans_cpu.h"
#include "log2_correctly_rounded.h"
#include "numpy_discretizer.h"
#ifdef TENEX_METAL_AOT
#include "metal_hte.h"
#endif
#include "philox4x32.h"

namespace {
double library_log2(double x) { return std::log2(x); }

// Index of the lowest set bit of a nonzero word.
inline int lowest_bit(uint64_t word) {
#if defined(_MSC_VER)
    unsigned long index;
    _BitScanForward64(&index, word);
    return static_cast<int>(index);
#else
    return __builtin_ctzll(word);
#endif
}

// The log2 of the TE terms: correctly rounded (the same bits on every CPU), or that of the C library with
// libm_log2 (test hook cpu_math=libm, the values of earlier versions on that host).
tnx_log2::Log2Function te_log2(bool libm_log2) {
    return libm_log2 ? &library_log2 : tnx_log2::log2_correctly_rounded_function();
}

// The ratios of consecutive pairs gathered for one batch log2 (at least this many values per batch): the batch
// gives the same value for every ratio however the ratios are grouped, so the grouping changes no result.
constexpr int64_t kLog2Batch = 1024;

// Apple wheel builds do not require OpenMP. Run independent host reductions
// on the requested number of workers even when ATen parallel_for is serial.
template<class F>
void reduce_ranges(int64_t rows, const F& body) {
    const int64_t workers = std::min<int64_t>(at::get_num_threads(), (rows + 2047) / 2048);
    if (workers <= 1) return body(0, rows);
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    auto work = [&](int64_t i) {
        try { body(rows*i/workers, rows*(i+1)/workers); }
        catch (...) { errors[i] = std::current_exception(); }
    };
    const tenex_threads::JoinOnExit join(threads);
    for (int64_t i = 1; i < workers; ++i) tenex_threads::start(threads, work, i);
    work(0);
    tenex_threads::join_all(threads);
    for (auto& error : errors) if (error) std::rethrow_exception(error);
}

inline float binary_score(const int *row, const int *target, int64_t samples, tnx_log2::Log2Function log2_of) {
    double value = 0;
    for (int k = 0; k < 8; ++k) {
        const int v = row[k];
        if (!v) continue;
        const int bc = v + row[k^4];
        const int past = target[k/2] + target[(k/2)^2];
        value += double(v) * log2_of((double(v)*past) / (double(target[k/2])*bc));
    }
    return std::max(0.f, float(value / double(samples)));
}

// Core ML returns three planes of joint counts. Reconstruct the other
// five entries in registers from the marginals, in CPU reduction order.
torch::Tensor reduce_binary_counts(torch::Tensor planes, torch::Tensor ab,
                                   torch::Tensor sources, int64_t samples, bool libm_log2) {
    for (auto& t : {planes, ab, sources})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && t.scalar_type() == torch::kInt32,
                    "expected contiguous int32 binary counts");
    TORCH_CHECK(planes.dim() == 3 && planes.size(0) == 3 && ab.dim() == 2 &&
                ab.size(0) == planes.size(1) && ab.size(1) == 4 && sources.dim() == 1 &&
                sources.size(0) == planes.size(2) && samples > 0 && samples <= INT32_MAX,
                "invalid binary dimensions");
    const auto cols = planes.size(2), pairs = planes.numel()/3;
    auto result = torch::empty({planes.size(1), cols}, torch::kFloat32);
    const auto* input = planes.data_ptr<int32_t>();
    const auto* totals = ab.data_ptr<int32_t>();
    const auto* source = sources.data_ptr<int32_t>();
    auto* out = result.data_ptr<float>();
    const auto log2_of = te_log2(libm_log2);
    reduce_ranges(pairs, [&](int64_t lo, int64_t hi) {
        for (int64_t p = lo; p < hi; ++p) {
            const auto* target = totals + 4*(p/cols);
            int row[8];
            int64_t remaining = source[p%cols], total = 0;
            for (int k = 0; k < 4; ++k) {
                const int64_t ones = k == 3 ? remaining : input[p + k*pairs];
                TORCH_CHECK(ones >= 0 && ones <= target[k], "invalid binary joint count");
                row[2*k+1] = int(ones);
                row[2*k] = target[k] - int(ones);
                remaining -= ones;
                total += target[k];
            }
            TORCH_CHECK(total == samples, "incorrect binary count total");
            out[p] = binary_score(row, target, samples, log2_of);
        }
    });
    return result;
}

// Reduce Metal joint counts in ascending (future, past, source) order,
// using the same double ratios and log2 as compute(). Each row contains
// a length followed by (key, count) pairs. Large sparse alphabets instead
// supply one sorted key per observation, avoiding a cubic table.
torch::Tensor reduce_joint_impl(torch::Tensor records, int64_t bins, int64_t samples,
                                bool sorted_keys, bool libm_log2, bool packed) {
    TORCH_CHECK(records.device().is_cpu() && records.is_contiguous() && records.dim() == 2 &&
                records.scalar_type() == torch::kInt32, "expected contiguous int32 joint counts");
    TORCH_CHECK(bins > 0 && bins <= 1024 && samples > 0 && samples <= INT32_MAX, "invalid joint dimensions");
    const int64_t stride = records.size(1);
    TORCH_CHECK(sorted_keys ? stride == samples : stride >= (packed ? 2 : 3), "invalid joint row");
    auto result = torch::empty({records.size(0)}, torch::kFloat32);
    auto* out = result.data_ptr<float>();
    const auto* input = records.data_ptr<int32_t>();
    const auto log2_of = te_log2(libm_log2);
    reduce_ranges(records.size(0), [&](int64_t lo, int64_t hi) {
        std::vector<int32_t> ab(bins*bins), bc(bins*bins), past(bins);
        std::vector<std::pair<int32_t, int32_t>> cells;
        for (int64_t p = lo; p < hi; ++p) {
            const auto* row = input + p*stride;
            const int64_t size = sorted_keys ? samples : row[0];
            TORCH_CHECK(size > 0 && size <= samples && (sorted_keys || (packed ? size : 2*size) < stride), "invalid joint length");
            cells.clear();
            int64_t total = 0;
            for (int64_t i = 0; i < size;) {
                const uint32_t word = packed ? uint32_t(row[1+i]) : 0;
                const int32_t key = sorted_keys ? row[i] : packed ? int32_t(word >> 16) : row[1+2*i];
                const int64_t first = i++;
                if (sorted_keys) while (i < size && row[i] == key) ++i;
                const int32_t count = sorted_keys ? int32_t(i-first) : packed ? int32_t(word & 65535) : row[2+2*first];
                total += count;
                TORCH_CHECK(key >= 0 && key < bins*bins*bins && count > 0 && total <= samples &&
                            (cells.empty() || key > cells.back().first), "invalid joint count");
                cells.emplace_back(key, count);
                ab[key / bins] += count;
                bc[key % (bins*bins)] += count;
                past[key / bins % bins] += count;
            }
            TORCH_CHECK(total == samples, "missing joint counts");
            double value = 0.0;
            for (const auto& [key, count] : cells) {
                const double ratio = (double(count) * past[key / bins % bins]) /
                                     (double(ab[key / bins]) * bc[key % (bins*bins)]);
                value += double(count) * log2_of(ratio);
            }
            out[p] = std::max(0.f, float(value / double(samples)));
            for (const auto& cell : cells) {
                const auto key = cell.first;
                ab[key / bins] = bc[key % (bins*bins)] = past[key / bins % bins] = 0;
            }
        }
    });
    return result;
}

torch::Tensor reduce_joint_counts(torch::Tensor records, int64_t bins, int64_t samples,
                                  bool sorted_keys, bool libm_log2) {
    return reduce_joint_impl(records, bins, samples, sorted_keys, libm_log2, false);
}

torch::Tensor compute(torch::Tensor bins, torch::Tensor counts,
                      const torch::Tensor& pairs, int64_t tau,
                      int64_t offset, int64_t requested, bool libm_log2 = false) {
    TORCH_CHECK(bins.device().is_cpu() && counts.device().is_cpu(),
                "CPU-Kernel requires CPU input tensors");
    TORCH_CHECK(bins.dim() == 3 && bins.size(0) > 0 && bins.size(2) > 0,
                "bins must have shape (variables, time, kernels)");
    TORCH_CHECK(c10::isIntegralType(bins.scalar_type(), false), "bins must be integer-valued");
    const int64_t genes = bins.size(0), time = bins.size(1), kernels = bins.size(2);
    TORCH_CHECK(tau >= 1 && tau < time, "tau must be in [1, time)");
    TORCH_CHECK((time - tau) <= std::numeric_limits<int32_t>::max() / kernels,
                "CPU TE histogram counts exceed int32 capacity");
    TORCH_CHECK(counts.dim() == 1 && counts.numel() == genes &&
                c10::isIntegralType(counts.scalar_type(), false), "invalid bin-count vector");
    counts = counts.to(torch::kInt64).contiguous();
    const int64_t* sizes = counts.data_ptr<int64_t>();
    for (int64_t g = 0; g < genes; ++g)
        TORCH_CHECK(sizes[g] > 0 && sizes[g] <= 1024,
                    "CPU-Kernel supports between 1 and 1024 bins for each variable");
    bins = bins.contiguous();
    AT_DISPATCH_INTEGRAL_TYPES(bins.scalar_type(), "validate_cpu_te_bins", [&] {
        const scalar_t* input = bins.data_ptr<scalar_t>();
        for (int64_t g = 0; g < genes; ++g)
            for (int64_t t = 0; t < time * kernels; ++t) {
                const int64_t value = input[g * time * kernels + t];
                TORCH_CHECK(value >= 0 && value < sizes[g], "bin value is outside its declared range");
            }
    });
    bins = bins.to(torch::kInt32);
    torch::Tensor pc;
    const bool explicit_pairs = pairs.defined();
    int64_t n_pairs;
    if (explicit_pairs) {
        TORCH_CHECK(pairs.device().is_cpu() && pairs.dim() == 2 && pairs.size(1) == 2 &&
                    pairs.scalar_type() == torch::kInt64, "pairs must be a CPU int64 matrix with two columns");
        pc = pairs.contiguous();
        n_pairs = pc.size(0);
        const int64_t* indices = pc.data_ptr<int64_t>();
        for (int64_t p = 0; p < 2 * n_pairs; ++p)
            TORCH_CHECK(indices[p] >= 0 && indices[p] < genes, "pair index is outside the input");
    } else {
        const int64_t total = genes * (genes - 1);
        TORCH_CHECK(offset >= 0 && offset <= total, "invalid pair offset");
        n_pairs = requested < 0 ? total - offset : requested;
        TORCH_CHECK(n_pairs >= 0 && n_pairs <= total - offset, "invalid pair count");
    }
    auto output = torch::empty({n_pairs}, bins.options().dtype(torch::kFloat32));
    if (!n_pairs) return output;
    const int32_t* input = bins.data_ptr<int32_t>();
    const int64_t* indices = explicit_pairs ? pc.data_ptr<int64_t>() : nullptr;
    float* result = output.data_ptr<float>();
    const int64_t observations = (time - tau) * kernels;
    const tnx_log2::Log2Function log2_of = te_log2(libm_log2);
    std::exception_ptr failure;
    std::mutex error_mutex;
    // Two-sided counts. Every gene has a dominant past value (its most frequent value over the observations, the
    // smallest one on ties), the list of the observations whose past value differs from it, and the counts of its
    // past values. Every target run also has a dominant row (the most frequent cell a * bt + b of the future and
    // past) and the list of the observations off that row. A pair counts the joint cells of the shorter of the
    // source list and the target list only:
    //   source list: the cells (a * bt + b, c) with c off the dominant value c0; the cells (row, c0) are the row
    //     totals of the target minus the counted cells of the row, and the past-source cells (b, c0) the past
    //     totals minus the counted ones;
    //   target list: the cells off the dominant row r0; the cells (r0, c) are the counts of the source values
    //     minus the counted cells of the column, and they add to the past-source cells (b0, c).
    // The counts are the integers of the full count over every observation, and the occupied cells are read in
    // ascending order of their packed keys through a bitmap (the order of the bin loops a, b, c) and cleared
    // cell by cell, so the terms and their order are those of the bin loops and the values do not change. The
    // target-only histograms and lists are made once for each run of pairs of one target (pair-free order and
    // TransferEntropyEngine's pair lists are target-major). Joint spaces above 2^20 cells count every
    // observation into a sorted list of keys.
    std::vector<int32_t> source_dominant(static_cast<size_t>(genes));
    std::vector<int64_t> source_begin(static_cast<size_t>(genes) + 1, 0);
    std::vector<int64_t> value_begin(static_cast<size_t>(genes) + 1, 0);
    for (int64_t g = 0; g < genes; ++g) value_begin[g + 1] = value_begin[g] + sizes[g];
    std::vector<int32_t> value_counts(static_cast<size_t>(value_begin[genes]), 0);
    auto run_genes = [&](auto&& body) {
        const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), genes));
        const int64_t chunk = (genes + workers - 1) / workers;
        std::vector<std::thread> threads;
        const tenex_threads::JoinOnExit joined_threads(threads);
        std::exception_ptr gene_failure;
        std::mutex gene_mutex;
        auto guarded = [&](int64_t first, int64_t last) {
            try {
                for (int64_t g = first; g < last; ++g) body(g);
            } catch (...) {
                std::lock_guard<std::mutex> guard(gene_mutex);
                if (!gene_failure) gene_failure = std::current_exception();
            }
        };
        try {
            for (int64_t w = 1; w < workers; ++w)
                tenex_threads::start(threads, guarded, std::min(genes, w * chunk), std::min(genes, (w + 1) * chunk));
        } catch (...) {
            tenex_threads::join_all(threads);   // a thread that cannot start: the others finish first
            throw;
        }
        guarded(0, std::min(genes, chunk));
        tenex_threads::join_all(threads);
        if (gene_failure) std::rethrow_exception(gene_failure);
    };
    run_genes([&](int64_t g) {
        const int32_t* y = input + g * time * kernels;
        int32_t* counts_g = value_counts.data() + value_begin[g];
        for (int64_t q = 0; q < observations; ++q) ++counts_g[y[q]];
        int32_t dominant = 0;
        for (int32_t v = 1; v < sizes[g]; ++v)
            if (counts_g[v] > counts_g[dominant]) dominant = v;
        source_dominant[g] = dominant;
        source_begin[g + 1] = observations - counts_g[dominant];
    });
    for (int64_t g = 0; g < genes; ++g) source_begin[g + 1] += source_begin[g];
    std::vector<int32_t> source_q(static_cast<size_t>(source_begin[genes]));
    std::vector<int32_t> source_c(static_cast<size_t>(source_begin[genes]));
    run_genes([&](int64_t g) {
        const int32_t* y = input + g * time * kernels;
        const int32_t dominant = source_dominant[g];
        int64_t at = source_begin[g];
        for (int64_t q = 0; q < observations; ++q)
            if (y[q] != dominant) {
                source_q[at] = static_cast<int32_t>(q);
                source_c[at] = y[q];
                ++at;
            }
    });
    auto work = [&](int64_t begin, int64_t end) {
        try {
            std::vector<int32_t> joint, future_past, past_source, past, row_ab, row_b, target_q, target_rows;
            std::vector<int32_t> row_counted, past_counted, column_counted;
            std::vector<uint64_t> occupied;
            std::vector<int64_t> observed_states;
            std::vector<double> ratios, logs;
            std::vector<int32_t> weights;
            // pairs whose ratios wait in `ratios` for one batch log2 over several pairs: (pair, end of its ratios)
            std::vector<std::pair<int64_t, int64_t>> waiting;
            auto finish_waiting = [&] {
                const int64_t count = static_cast<int64_t>(ratios.size());
                logs.resize(static_cast<size_t>(count));
                tnx_log2::log2_correctly_rounded_batch(ratios.data(), logs.data(), count);
                int64_t i = 0;
                for (const auto& [pair, stop] : waiting) {
                    double total = 0.;
                    for (; i < stop; ++i) total += double(weights[i]) * logs[i];
                    const float te = static_cast<float>(total / observations);
                    result[pair] = te > 0.0f ? te : 0.0f;
                }
                waiting.clear();
                ratios.clear();
                weights.clear();
            };
            int64_t cached_target = -1;
            int32_t dominant_row = 0;
            for (int64_t p = begin; p < end; ++p) {
                const int64_t target = explicit_pairs ? indices[2*p] : (p + offset) / (genes - 1);
                int64_t source = explicit_pairs ? indices[2*p+1] : (p + offset) % (genes - 1);
                if (!explicit_pairs && source >= target) ++source;
                const int64_t bt = sizes[target], bs = sizes[source];
                const int64_t cells = bt * bt * bs;
                // Select storage from the histogram shape before computation.
                // Large joint spaces must not allocate bt*bt*bs counters when
                // only a small fraction can be observed. No allocation-failure
                // recovery or backend change is involved.
                const bool sparse = cells > (1 << 20);
                const int32_t* sy = input + source * time * kernels;
                if (target != cached_target) {
                    const int32_t* tx = input + target * time * kernels;
                    future_past.assign(bt * bt, 0);
                    past.assign(bt, 0);
                    row_ab.resize(static_cast<size_t>(observations));
                    row_b.resize(static_cast<size_t>(observations));
                    for (int64_t q = 0; q < observations; ++q) {
                        const int32_t a = tx[q + tau * kernels], b = tx[q];
                        row_ab[q] = static_cast<int32_t>(a * bt + b);
                        row_b[q] = b;
                        ++future_past[row_ab[q]];
                        ++past[b];
                    }
                    dominant_row = 0;
                    target_rows.clear();
                    for (int32_t r = 0; r < bt * bt; ++r) {
                        if (future_past[r] > future_past[dominant_row]) dominant_row = r;
                        if (future_past[r] > 0) target_rows.push_back(r);
                    }
                    target_q.clear();
                    for (int64_t q = 0; q < observations; ++q)
                        if (row_ab[q] != dominant_row) target_q.push_back(static_cast<int32_t>(q));
                    row_counted.assign(bt * bt, 0);
                    past_counted.assign(bt, 0);
                    cached_target = target;
                }
                past_source.assign(bs * bt, 0);
                if (sparse) {
                    observed_states.clear();
                    observed_states.reserve(observations);
                    for (int64_t q = 0; q < observations; ++q) {
                        const int64_t c = sy[q];
                        observed_states.push_back(static_cast<int64_t>(row_ab[q]) * bs + c);
                        ++past_source[row_b[q] * bs + c];
                    }
                } else {
                    const int64_t words = (cells + 63) / 64;
                    if (static_cast<int64_t>(joint.size()) < cells) joint.resize(static_cast<size_t>(cells), 0);
                    if (static_cast<int64_t>(occupied.size()) < words) occupied.resize(static_cast<size_t>(words), 0);
                    int32_t* J = joint.data();
                    uint64_t* bits = occupied.data();
                    int32_t* ps = past_source.data();
                    auto mark = [&](int64_t key) { bits[key >> 6] |= uint64_t{1} << (key & 63); };
                    const int64_t s0 = source_begin[source], s1 = source_begin[source + 1];
                    const int32_t c0 = source_dominant[source];
#if defined(__APPLE__) && defined(__aarch64__)
                    // For dense rows the full stream is cheaper than indirect indexed updates.
                    // Keep the sparse strategy when either off-dominant list is short.
                    if (cells <= observations && 2 * (s1 - s0) >= observations &&
                        2 * static_cast<int64_t>(target_q.size()) >= observations) {
                        int64_t q = 0;
                        for (; q + 4 <= observations; q += 4) {
                            const auto key = vmlaq_n_s32(vld1q_s32(sy + q),
                                                         vld1q_s32(row_ab.data() + q), bs);
                            // Scalar increments preserve conflicts within a vector.
                            ++J[vgetq_lane_s32(key, 0)];
                            ++J[vgetq_lane_s32(key, 1)];
                            ++J[vgetq_lane_s32(key, 2)];
                            ++J[vgetq_lane_s32(key, 3)];
                        }
                        for (; q < observations; ++q) ++J[row_ab[q] * bs + sy[q]];
                        for (const int32_t row : target_rows) {
                            for (int64_t c = 0; c < bs; ++c) {
                                const auto key = row * bs + c;
                                if (J[key]) {
                                    mark(key);
                                    ps[(row % bt) * bs + c] += J[key];
                                }
                            }
                        }
                    } else
#endif
                    if (s1 - s0 <= static_cast<int64_t>(target_q.size())) {
                        // the observations off the dominant source value
                        for (int64_t i = s0; i < s1; ++i) {
                            const int32_t q = source_q[i], c = source_c[i];
                            const int32_t row = row_ab[q], b = row_b[q];
                            const int64_t key = static_cast<int64_t>(row) * bs + c;
                            ++J[key];
                            mark(key);
                            ++row_counted[row];
                            ++ps[b * bs + c];
                            ++past_counted[b];
                        }
                        for (const int32_t row : target_rows) {
                            const int32_t n = future_past[row] - row_counted[row];
                            row_counted[row] = 0;
                            if (n > 0) {
                                const int64_t key = static_cast<int64_t>(row) * bs + c0;
                                J[key] = n;
                                mark(key);
                            }
                        }
                        for (int64_t b = 0; b < bt; ++b) {
                            ps[b * bs + c0] = past[b] - past_counted[b];
                            past_counted[b] = 0;
                        }
                    } else {
                        // the observations off the dominant target row
                        column_counted.assign(bs, 0);
                        for (const int32_t q : target_q) {
                            const int32_t row = row_ab[q], c = sy[q];
                            const int64_t key = static_cast<int64_t>(row) * bs + c;
                            ++J[key];
                            mark(key);
                            ++ps[row_b[q] * bs + c];
                            ++column_counted[c];
                        }
                        const int32_t* column = value_counts.data() + value_begin[source];
                        const int64_t b0 = dominant_row % bt;
                        for (int64_t c = 0; c < bs; ++c) {
                            const int32_t n = column[c] - column_counted[c];
                            if (n > 0) {
                                const int64_t key = static_cast<int64_t>(dominant_row) * bs + c;
                                J[key] = n;
                                mark(key);
                                ps[b0 * bs + c] += n;
                            }
                        }
                    }
                }
                double total = 0.;
                // the term of the cell (a * bt + b, c), b = (a * bt + b) % bt
                auto accumulate = [&](int64_t ab, int64_t c, int32_t n) {
                    const int64_t b = ab % bt;
                    const double ratio = (double(n) * past[b]) /
                        (double(future_past[ab]) * past_source[b * bs + c]);
                    total += double(n) * log2_of(ratio);
                };
                if (sparse) {
                    // Ascending packed keys reproduce the dense bin-loop order.
                    std::sort(observed_states.begin(), observed_states.end());
                    for (size_t begin = 0; begin < observed_states.size();) {
                        size_t end = begin + 1;
                        const int64_t key = observed_states[begin];
                        while (end < observed_states.size() && observed_states[end] == key) ++end;
                        accumulate(key / bs, key % bs, static_cast<int32_t>(end - begin));
                        begin = end;
                    }
                } else {
                    // the ratios of the occupied cells in the order of the bin loops; their log2 as one batch with
                    // the ratios of the next pairs (the correctly rounded log2 value by value), then the terms of
                    // the pair added in that order
                    const int64_t first = static_cast<int64_t>(ratios.size());
                    const int64_t words = (cells + 63) / 64;
                    for (int64_t w = 0; w < words; ++w) {
                        uint64_t word = occupied[w];
                        occupied[w] = 0;
                        while (word) {
                            const int64_t key = w * 64 + lowest_bit(word);
                            const int64_t ab = key / bs, c = key % bs, b = ab % bt;
                            const int32_t n = joint[key];
                            joint[key] = 0;
                            ratios.push_back((double(n) * past[b]) /
                                             (double(future_past[ab]) * past_source[b * bs + c]));
                            weights.push_back(n);
                            word &= word - 1;
                        }
                    }
                    const int64_t count = static_cast<int64_t>(ratios.size());
                    if (libm_log2) {
                        for (int64_t i = first; i < count; ++i) total += double(weights[i]) * log2_of(ratios[i]);
                        ratios.clear();
                        weights.clear();
                    } else {
                        waiting.emplace_back(p, count);
                        if (count >= kLog2Batch) finish_waiting();
                        continue;
                    }
                }
                const float te = static_cast<float>(total / observations);
                result[p] = te > 0.0f ? te : 0.0f;
            }
            if (!waiting.empty()) finish_waiting();
        } catch (...) {
            std::lock_guard<std::mutex> guard(error_mutex);
            if (!failure) failure = std::current_exception();
        }
    };
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), (n_pairs + 15) / 16));
    const int64_t chunk = (n_pairs + workers - 1) / workers;
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    try {
        for (int64_t worker = 1; worker < workers; ++worker)
            tenex_threads::start(threads, work, worker * chunk, std::min(n_pairs, (worker + 1) * chunk));
        work(0, std::min(n_pairs, chunk));
    } catch (...) {
        tenex_threads::join_all(threads);
        throw;
    }
    tenex_threads::join_all(threads);
    if (failure) std::rethrow_exception(failure);
    return output;
}
}

// ---------------------------------------------------------------------------
// FDR thresholding of a TE matrix on the CPU (tenex.inference.fdr): the
// float32 moments of NumPy over the pair values and the z-score candidates,
// read in place from the matrix, with several threads. The pair values are
// those of tenex.inference.pair_values: the off-diagonal entries of the source
// rows (every row without sources), row by row. numpy.add.reduce of a
// contiguous float32 vector is the pairwise sum: a block of at most 128 values
// is a leaf, a larger block splits after n/2 values rounded down to a multiple
// of 8; a leaf of fewer than 8 values adds them in order from 0, a longer
// leaf uses eight partial sums combined as ((r0 + r1) + (r2 + r3)) +
// ((r4 + r5) + (r6 + r7)) and adds its last n % 8 values in order. The leaves
// are summed by the threads and combined in the order of the recursion, so
// the sum is NumPy's bit for bit (the CUDA version is numpy_pairwise_sum of
// the native pipeline).
// ---------------------------------------------------------------------------
namespace {

constexpr int64_t kPairwiseLeaf = 128;

void pairwise_leaves(int64_t count, std::vector<uint8_t>& lengths) {
    if (count <= kPairwiseLeaf) {
        lengths.push_back(static_cast<uint8_t>(count));
        return;
    }
    int64_t half = count / 2;
    half -= half % 8;
    pairwise_leaves(half, lengths);
    pairwise_leaves(count - half, lengths);
}

float pairwise_combine(int64_t count, const float*& leaf_sums) {
    if (count <= kPairwiseLeaf) return *leaf_sums++;
    int64_t half = count / 2;
    half -= half % 8;
    const volatile float left = pairwise_combine(half, leaf_sums);
    const volatile float right = pairwise_combine(count - half, leaf_sums);
    return left + right;
}

struct PairValues {
    const float* matrix;
    const int64_t* sources;
    int64_t n;
    float operator()(int64_t p) const {
        const int64_t width = n - 1;
        const int64_t block = p / width;
        const int64_t rest = p - block * width;
        const int64_t row = sources != nullptr ? sources[block] : block;
        return matrix[row * n + rest + (rest >= row ? 1 : 0)];
    }
};

inline float pairwise_term(float value, bool squared, float center) {
    if (!squared) return value;
    const float deviation = value - center;
    return deviation * deviation;
}

float leaf_sum(const PairValues& load, int64_t a, int n, bool squared, float center) {
    float result = 0.0f;
    if (n < 8) {
        for (int i = 0; i < n; ++i) result = result + pairwise_term(load(a + i), squared, center);
        return result;
    }
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = pairwise_term(load(a + j), squared, center);
    int i = 8;
    const int limit = n - (n % 8);
    for (; i < limit; i += 8)
        for (int j = 0; j < 8; ++j) r[j] = r[j] + pairwise_term(load(a + i + j), squared, center);
    result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) result = result + pairwise_term(load(a + i), squared, center);
    return result;
}

template <class Work>
void run_parallel(int64_t count, int64_t grain, Work work) {
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), (count + grain - 1) / grain));
    const int64_t chunk = (count + workers - 1) / workers;
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    std::exception_ptr failure;
    std::mutex error_mutex;
    auto guarded = [&](int64_t begin, int64_t end, int64_t worker) {
        try {
            work(begin, end, worker);
        } catch (...) {
            std::lock_guard<std::mutex> guard(error_mutex);
            if (!failure) failure = std::current_exception();
        }
    };
    try {
        for (int64_t worker = 1; worker < workers; ++worker)
            tenex_threads::start(threads, guarded, worker * chunk, std::min(count, (worker + 1) * chunk), worker);
    } catch (...) {
        tenex_threads::join_all(threads);       // a thread that cannot start: the others finish first
        throw;
    }
    guarded(0, std::min(count, chunk), 0);
    tenex_threads::join_all(threads);
    if (failure) std::rethrow_exception(failure);
}

// ---------------------------------------------------------------------------
// The TE matrix of TransferEntropyEngine.compute on the CPU in one call:
// FSBW-L binning, the dense relabeling of the bins of every gene, the
// optional uniform merge to bin_max_fix, the TE of every pair (compute above)
// and the (n, n) matrix, with the values of the stages of backend='torch'.
// The binning follows tenex.fasttenet_discretizer.bin_fsbw_l on the
// F-contiguous matrix, where NumPy reduces a row of the strided axis element
// by element: the float32 sum and sum of squares of a row in the order of the
// time points, the mean and the variance divided as float64 (NumPy divides
// by an intp count) and rounded to float32, std = sqrt in float32 (1 when it
// is 0), the origin min - kp std and the bin floor((x - origin) / std) in
// float32. A gene whose float32 statistics cannot be trusted (tenex_numpy::float32_statistics_trusted: a large
// offset against the spread, squares that overflow or underflow) takes the float64 standard deviation of
// tenex_numpy::float64_standard_deviation, and a gene that no float32 width represents raises ValueError.
// With bin_limit, a gene whose bins occupy more than bin_limit values
// takes the width (max - min) / (bin_limit - 1) and at most bin_limit bins
// (_fsbw_l_limited_widths). The bins of a gene are then relabeled 0, 1, ...
// in ascending order (torch.unique of preprocess.remap_bins), merged as
// bin * bin_max_fix // count for the genes with more than bin_max_fix bins
// (preprocess.coarsen_bins), and stored in the type of preprocess._compact_dtype.
// Every gene and every pair is computed alone, so the results do not depend
// on the number of threads.
// A row of more than one value whose raw bins are not representable (an
// origin or a difference that overflows, or a floored quotient beyond 2^24 in
// magnitude: tenex_numpy::raw_bins_representable) raises ValueError, as on every
// route. A row of one value has one bin for any kp. Under a bin limit every
// quotient above the largest raw bin takes that bin.
// ---------------------------------------------------------------------------
struct BinnedRows {
    std::vector<int32_t> bins;       // n x T dense bins
    std::vector<int32_t> counts;     // bins of every gene
    int64_t bin_max_alg = 0;         // largest bin count without bin_limit
};

// The smallest and the largest raw bin of a row.
struct BinRange {
    int32_t bottom = 0;
    int32_t top = 0;
    int64_t span() const { return static_cast<int64_t>(top) - static_cast<int64_t>(bottom) + 1; }
};

// The bins of a row are counted and ranked in a table indexed by bin - bottom when the table is no longer than
// the row or than the 1024 bins that the CPU kernel supports, and from the sorted bins otherwise. Both give the
// same counts and ranks, so no index depends on the size of a bin.
constexpr int64_t kBinTable = 1024;
inline bool bin_table_fits(BinRange range, int64_t T) { return range.span() <= std::max<int64_t>(T, kBinTable); }

// The int32 of a floored quotient. NaN and the values outside the int32 range take the smallest int32.
inline int32_t bin_of_quotient(float quotient) {
    return quotient >= -2147483648.0f && quotient < 2147483648.0f ? static_cast<int32_t>(quotient)
                                                                    : std::numeric_limits<int32_t>::min();
}

// raw[t] = floor((x[t] - origin) / width) for one row, capped at `cap`, and the range of the bins. For a
// positive width the quotient does not decrease with x, so the quotients of the smallest and of the largest
// value bound those of the row: when both lie in [0, 2^31) every conversion is exact. Any other row (the width,
// the origin or a quotient is not finite, or a quotient leaves the int32 range) goes through bin_of_quotient.
BinRange assign_bins(const float* x, int64_t T, float minimum, float maximum, float origin, float width,
                     int32_t cap, int32_t* raw) {
    const float lowest = std::floor((minimum - origin) / width);
    const float highest = std::floor((maximum - origin) / width);
    int32_t bottom = std::numeric_limits<int32_t>::max(), top = std::numeric_limits<int32_t>::min();
    if (width > 0.0f && lowest >= 0.0f && highest < 2147483648.0f) {
        for (int64_t t = 0; t < T; ++t) {
            const int32_t bin = std::min(static_cast<int32_t>(std::floor((x[t] - origin) / width)), cap);
            raw[t] = bin;
            bottom = std::min(bottom, bin);
            top = std::max(top, bin);
        }
    } else {
        // A capped row (a bin limit) takes the cap for every quotient above it, also for one beyond the int32 range
        // or an infinite one (a difference x - origin that overflows lies above every bin of the limit), as the
        // CUDA binning does.
        const bool capped = cap != std::numeric_limits<int32_t>::max();
        for (int64_t t = 0; t < T; ++t) {
            const float quotient = std::floor((x[t] - origin) / width);
            const int32_t bin = capped && quotient > static_cast<float>(cap) ? cap
                                                                            : std::min(bin_of_quotient(quotient), cap);
            raw[t] = bin;
            bottom = std::min(bottom, bin);
            top = std::max(top, bin);
        }
    }
    return {bottom, top};
}

// The number of distinct bins of a row.
int64_t occupied_bins(const int32_t* raw, int64_t T, BinRange range, std::vector<uint8_t>& seen,
                      std::vector<int32_t>& sorted) {
    if (bin_table_fits(range, T)) {
        seen.assign(static_cast<size_t>(range.span()), 0);
        const int64_t bottom = range.bottom;
        int64_t occupied = 0;
        for (int64_t t = 0; t < T; ++t) {
            uint8_t& mark = seen[static_cast<size_t>(raw[t] - bottom)];
            occupied += mark == 0;
            mark = 1;
        }
        return occupied;
    }
    sorted.assign(raw, raw + T);
    std::sort(sorted.begin(), sorted.end());
    return std::unique(sorted.begin(), sorted.end()) - sorted.begin();
}

// Dense relabeling in place: the rank of every bin among the distinct bins of the row. Returns their number.
int32_t rank_bins(int32_t* row, int64_t T, BinRange range, std::vector<int32_t>& rank, std::vector<int32_t>& sorted) {
    if (bin_table_fits(range, T)) {
        const int64_t span = range.span(), bottom = range.bottom;
        rank.assign(static_cast<size_t>(span), -1);
        for (int64_t t = 0; t < T; ++t) rank[static_cast<size_t>(row[t] - bottom)] = 0;
        int32_t next = 0;
        for (int64_t v = 0; v < span; ++v)
            if (rank[static_cast<size_t>(v)] == 0) rank[static_cast<size_t>(v)] = next++;
        for (int64_t t = 0; t < T; ++t) row[t] = rank[static_cast<size_t>(row[t] - bottom)];
        return next;
    }
    sorted.assign(row, row + T);
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    for (int64_t t = 0; t < T; ++t)
        row[t] = static_cast<int32_t>(std::lower_bound(sorted.begin(), sorted.end(), row[t]) - sorted.begin());
    return static_cast<int32_t>(sorted.size());
}

// The FSBW-L bins of one row (raw values, before the dense relabeling) with their range in `range`, and the
// number of values they occupy without the limit (-1 and no bins for a row whose raw bins are not representable).
int64_t fsbw_l_row(const float* x, int64_t T, float kp, int64_t bin_limit, int32_t* raw, BinRange& range,
                   std::vector<uint8_t>& seen, std::vector<int32_t>& sorted, int64_t row_index) {
    float sum = -0.0f;
    float minimum = x[0], maximum = x[0];
    for (int64_t t = 0; t < T; ++t) {
        const float v = x[t];
        sum = sum + v;
        minimum = v < minimum ? v : minimum;
        maximum = v > maximum ? v : maximum;
    }
    const float mean = static_cast<float>(static_cast<double>(sum) / static_cast<double>(T));
    float squares = -0.0f;
    for (int64_t t = 0; t < T; ++t) {
        float deviation = x[t] - mean;
        deviation = deviation * deviation;
        squares = squares + deviation;
    }
    const float variance = static_cast<float>(static_cast<double>(squares) / static_cast<double>(T - 1));
    float width = std::sqrt(variance);
    if (!tenex_numpy::float32_statistics_trusted(T, mean, variance, minimum, maximum)) {
        width = tenex_numpy::float64_standard_deviation(x, T, minimum);
        if (!tenex_numpy::float32_geometry_exists(width, minimum, maximum)) {
            throw std::invalid_argument(
                "no float32 bin width represents the values of the gene in row " + std::to_string(row_index) +
                ": their standard deviation rounds to 0 or to infinity in float32, or their maximum - minimum "
                "exceeds the float32 range; scale the data");
        }
    }
    if (width == 0.0f) width = 1.0f;
    const float origin = minimum - kp * width;
    // A row whose raw bins are not representable would give distinct values one bin: -1, and fsbw_l_bins raises
    // ValueError for the first such row, as every route.
    if (!tenex_numpy::raw_bins_representable(minimum, maximum, origin, width)) return -1;
    const int32_t no_cap = std::numeric_limits<int32_t>::max();
    range = assign_bins(x, T, minimum, maximum, origin, width, no_cap, raw);
    const int64_t occupied = occupied_bins(raw, T, range, seen, sorted);
    if (bin_limit > 0 && occupied > bin_limit) {
        const float limited_width = (maximum - minimum) / static_cast<float>(bin_limit - 1);
        const float limited_origin = minimum - kp * limited_width;
        // std::min keeps a NaN first argument, as numpy.minimum does
        const int32_t max_raw = bin_of_quotient(std::min(
            std::floor((maximum - limited_origin) / limited_width), static_cast<float>(bin_limit - 1)));
        range = assign_bins(x, T, minimum, maximum, limited_origin, limited_width, max_raw, raw);
    }
    return occupied;
}

BinnedRows fsbw_l_bins(const float* data, int64_t n, int64_t T, double kp, int64_t bin_limit) {
    BinnedRows out;
    out.bins.resize(static_cast<size_t>(n * T));
    out.counts.resize(static_cast<size_t>(n));
    std::vector<int64_t> occupied(static_cast<size_t>(n));
    const float kp32 = static_cast<float>(kp);
    run_parallel(n, 16, [&](int64_t first, int64_t last, int64_t) {
        std::vector<uint8_t> seen;
        std::vector<int32_t> rank, sorted;
        for (int64_t g = first; g < last; ++g) {
            int32_t* row = out.bins.data() + g * T;
            BinRange range;
            occupied[g] = fsbw_l_row(data + g * T, T, kp32, bin_limit, row, range, seen, sorted, g);
            if (occupied[g] >= 0) out.counts[g] = rank_bins(row, T, range, rank, sorted);
        }
    });
    for (int64_t g = 0; g < n; ++g) {
        if (occupied[g] < 0) throw std::invalid_argument(tenex_numpy::unrepresentable_bins_message("FSBW-L", g, ""));
    }
    for (int64_t g = 0; g < n; ++g) out.bin_max_alg = std::max(out.bin_max_alg, occupied[g]);
    return out;
}

// (matrix (n x n float32, source row, target column), bins (n x T x 1), bins of every gene (int32),
// bin_max_alg, bin_max, binning seconds, TE seconds).
// The column t of every lag pair (t, t + tau) that lies within one series of a series of T time points split at
// `segments` (the first time point of each series, increasing from 0), in the order of the series and of time.
template <typename Index = int64_t>
std::vector<Index> lag_pair_columns(const torch::Tensor& segments, int64_t T, int64_t tau) {
    TORCH_CHECK(segments.device().is_cpu() && segments.scalar_type() == torch::kInt64 && segments.dim() == 1 &&
                segments.numel() >= 1, "segments must be an int64 CPU vector of series starts");
    const torch::Tensor s = segments.contiguous();
    const int64_t* start = s.data_ptr<int64_t>();
    const int64_t count = s.numel();
    TORCH_CHECK(start[0] == 0, "segments must start at 0");
    std::vector<Index> past;
    for (int64_t k = 0; k < count; ++k) {
        const int64_t end = k + 1 < count ? start[k + 1] : T;
        TORCH_CHECK(start[k] < end && end <= T, "segments must increase within the series");
        for (int64_t t = start[k]; t + tau < end; ++t) past.push_back(t);
    }
    TORCH_CHECK(!past.empty(), "tau leaves no lag pair within a series");
    return past;
}

// The bins of the lag pairs: (n, 2 L, K) with the values at t in the columns 0 to L - 1 and at t + tau in the
// columns L to 2 L - 1, so that a TE over the lag L of these bins counts exactly the pairs (t, t + tau) of `past`.
torch::Tensor lag_pair_bins(const torch::Tensor& bins, const std::vector<int64_t>& past, int64_t tau) {
    const int64_t n = bins.size(0), T = bins.size(1), K = bins.size(2);
    const int64_t L = static_cast<int64_t>(past.size());
    const torch::Tensor input = bins.contiguous();
    torch::Tensor out = torch::empty({n, 2 * L, K}, input.options());
    const int32_t* in = input.data_ptr<int32_t>();
    int32_t* o = out.data_ptr<int32_t>();
    run_parallel(n, 16, [&](int64_t first, int64_t last, int64_t) {
        for (int64_t g = first; g < last; ++g) {
            const int32_t* row = in + g * T * K;
            int32_t* dst = o + g * 2 * L * K;
            for (int64_t i = 0; i < L; ++i) {
                for (int64_t c = 0; c < K; ++c) {
                    dst[i * K + c] = row[past[i] * K + c];
                    dst[(L + i) * K + c] = row[(past[i] + tau) * K + c];
                }
            }
        }
    });
    return out;
}

#ifdef TENEX_METAL_AOT
// The Metal host path reuses the exact FSBW-L row operations above. It keeps
// only a worker's row in int32, writing the dense ranks into shared GPU memory.
auto te_matrix_metal(const torch::Tensor& data, double kp, int64_t tau, int64_t bin_limit,
                     int64_t merge_to, const std::optional<torch::Tensor>& sources,
                     const std::optional<torch::Tensor>& segments, const std::string& binary, double q) {
    using namespace tenex_metal;
    TORCH_CHECK(data.device().is_cpu() && data.scalar_type() == torch::kFloat32 &&
                data.dim() == 2 && data.is_contiguous(), "Metal requires contiguous float32 input rows");
    const int64_t n = data.size(0), T = data.size(1);
    TORCH_CHECK(n >= 2 && n <= INT32_MAX && tau >= 1 && tau < T && T <= UINT32_MAX, "invalid Metal shape or lag");
    TORCH_CHECK(std::isfinite(kp) && std::isfinite(static_cast<float>(kp)), "invalid kp");
    TORCH_CHECK((!bin_limit || (bin_limit >= 2 && bin_limit <= 255 && binary.empty())) &&
                (!merge_to || (merge_to >= 2 && merge_to <= 255)) && !(bin_limit && merge_to),
                "invalid Metal bin cap");
    TORCH_CHECK(binary.empty() || binary == "detection" || binary == "median" || binary == "quantile",
                "unsupported Metal binarization");
    TORCH_CHECK(q >= 0 && q <= 1, "quantile must be in [0,1]");
    auto start = std::chrono::steady_clock::now();
    std::vector<uint8_t> selected;
    if (sources) {
        TORCH_CHECK(sources->device().is_cpu() && sources->scalar_type() == torch::kInt64 &&
                    sources->dim() == 1 && sources->numel() > 0, "invalid Metal source list");
        const auto rows = sources->contiguous();
        selected.assign(n, 0);
        for (int64_t i = 0; i < rows.numel(); ++i) {
            const int64_t s = rows.data_ptr<int64_t>()[i];
            TORCH_CHECK(s >= 0 && s < n && !selected[s], "invalid or repeated Metal source");
            selected[s] = 1;
        }
    }
    Inputs in{};
    in.n = uint32_t(n);
    in.samples = uint32_t(T);
    in.lag = uint32_t(tau);
    if (segments) {
        in.past = lag_pair_columns<uint32_t>(*segments, T, tau);
    }
    const int64_t N = segments ? int64_t(in.past.size()) : T - tau;
    const double factor = scale(N);
    in.observations = uint32_t(N);
    in.bins = allocate(size_t(n) * T);
    auto counts = torch::empty({n}, data.options().dtype(torch::kInt32));
    int32_t* sizes = counts.data_ptr<int32_t>();
    const float* values = data.data_ptr<float>();
    std::vector<int64_t> original(n);
    run_parallel(n, std::max<int64_t>(1, 65536 / T), [&](int64_t begin, int64_t end, int64_t) {
        std::vector<int32_t> raw, rank, sorted;
        std::vector<uint8_t> seen;
        std::vector<float> order;
        if (binary.empty()) raw.resize(T);
        for (int64_t g = begin; g < end; ++g) {
            const float* row = values + g * T;
            uint8_t* bins = in.bins.bytes + g * T;
            if (!binary.empty()) {
                float threshold = 0;
                if (binary != "detection") {
                    // No observation lies strictly between consecutive order
                    // statistics. Comparing to the lower one is exact, even on ties.
                    const int64_t k = int64_t((binary == "median" ? 0.5 : q) * double(T - 1));
                    order.assign(row, row + T);
                    std::nth_element(order.begin(), order.begin() + k, order.end());
                    threshold = order[k];
                }
                int64_t ones = 0;
                for (int64_t t = 0; t < T; ++t) {
                    bins[t] = row[t] > threshold;
                    ones += bins[t];
                }
                if (ones == T) std::fill_n(bins, T, uint8_t(0));
                original[g] = sizes[g] = ones && ones != T ? 2 : 1;
                continue;
            }
            BinRange range;
            original[g] = fsbw_l_row(row, T, float(kp), bin_limit, raw.data(), range, seen, sorted, g);
            if (original[g] < 0)
                throw std::invalid_argument(tenex_numpy::unrepresentable_bins_message("FSBW-L", g, ""));
            const int32_t b = rank_bins(raw.data(), T, range, rank, sorted);
            const bool merge = merge_to && b > merge_to;
            sizes[g] = merge ? int32_t(merge_to) : b;
            if (sizes[g] > 255)
                throw std::invalid_argument("Metal supports 1 to 255 bins per variable. Set bin_max_fix.");
            for (int64_t t = 0; t < T; ++t)
                bins[t] = uint8_t(merge ? raw[t] * merge_to / b : raw[t]);
        }
    });
    const int64_t maximum = *std::max_element(sizes, sizes + n);
    const int64_t algorithm = *std::max_element(original.begin(), original.end());
    const auto ready = std::chrono::steady_clock::now();
    in.terms = allocate(sizeof(int64_t) * (N + 1));
    auto terms = reinterpret_cast<int64_t*>(in.terms.bytes);
    terms[0] = 0;
    const auto log2_of = tnx_log2::log2_correctly_rounded_function();
    run_parallel(N, 8192, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t i = begin + 1; i <= end; ++i)
            terms[i] = int64_t(std::nearbyint(double(i) * log2_of(double(i)) * factor));
    });
    in.correction.resize(n);
    if (maximum == 2) in.binary_ab.resize(4 * n);
    run_parallel(n, std::max<int64_t>(1, 65536 / T), [&](int64_t begin, int64_t end, int64_t) {
        std::vector<uint32_t> ab;
        for (int64_t t = begin; t < end; ++t) {
            const int32_t bt = sizes[t];
            if (bt == 1) continue;
            const uint8_t* bins = in.bins.bytes + t * T;
            ab.assign(bt * bt, 0);
            for (int64_t i = 0; i < N; ++i) {
                const int64_t j = segments ? in.past[i] : i;
                ++ab[bins[j] * bt + bins[j + tau]];
            }
            if (maximum == 2) std::copy_n(ab.data(), 4, in.binary_ab.data() + 4 * t);
            int64_t value = 0;
            for (int32_t b = 0; b < bt; ++b) {
                uint32_t count = 0;
                for (int32_t a = 0; a < bt; ++a) {
                    const auto x = ab[b * bt + a];
                    count += x;
                    value -= terms[x];
                }
                value += terms[count];
            }
            in.correction[t] = value;
        }
    });
    auto matrix = torch::zeros({n, n}, data.options().device(torch::kMPS));
    run(in, sizes, selected.empty() ? nullptr : selected.data(), matrix.storage().mutable_data());
    // The public bin tensor shares the Metal allocation for ordinary inputs.
    // Only the final diagnostic output for 128..255 bins needs widening.
    auto bins = torch::from_blob(in.bins.bytes, {n, T, 1},
        [owner = in.bins.buffer](void*) {}, data.options().dtype(maximum <= 127 ? torch::kInt8 : torch::kUInt8));
    if (maximum > 127) bins = bins.to(torch::kInt16);
    const auto done = std::chrono::steady_clock::now();
    return std::make_tuple(matrix, bins, counts, algorithm, maximum,
                           std::chrono::duration<double>(ready - start).count(),
                           std::chrono::duration<double>(done - ready).count());
}
#endif

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, double, double> te_matrix_cpu(
    const torch::Tensor& data, double kp, int64_t tau, int64_t bin_limit, int64_t bin_max_fix,
    const torch::Tensor& sources, bool libm_log2, const torch::Tensor& segments) {
    TORCH_CHECK(data.device().is_cpu() && data.scalar_type() == torch::kFloat32 && data.dim() == 2 &&
                data.is_contiguous(), "data must be a contiguous (n, T) float32 CPU tensor");
    const int64_t n = data.size(0), T = data.size(1);
    TORCH_CHECK(n >= 2 && T >= 2, "data must have at least two variables and two time points");
    TORCH_CHECK(tau >= 1 && tau < T, "tau must be in [1, T)");
    TORCH_CHECK(bin_limit == 0 || (bin_limit >= 2 && bin_limit <= 255), "bin_limit must be 0 or in [2, 255]");
    TORCH_CHECK(bin_max_fix == 0 || (bin_max_fix >= 2 && bin_max_fix <= 255), "bin_max_fix must be 0 or in [2, 255]");
    TORCH_CHECK(!(bin_limit && bin_max_fix), "bin_limit and bin_max_fix exclude each other");
    TORCH_CHECK(std::isfinite(kp), "kp must be a finite value");
    const auto start = std::chrono::steady_clock::now();
    BinnedRows binned = fsbw_l_bins(data.data_ptr<float>(), n, T, kp, bin_limit);
    // bin_limit and bin_max_fix bring every gene to at most 255 bins, which the kernel supports
    if (!bin_limit && !bin_max_fix && binned.bin_max_alg > 1024) {
        throw std::invalid_argument(
            "No CPU TE kernel supports bin_max_alg=" + std::to_string(binned.bin_max_alg) + "; CPU-Kernel supports "
            "at most 1024 bins for each gene. Use a CUDA device, set bin_max_fix, or request kernel='Scatter-Add' "
            "explicitly.");
    }
    int64_t bin_max = 0;
    for (const int32_t c : binned.counts) bin_max = std::max<int64_t>(bin_max, c);
    auto compact = [](int64_t b) { return b <= 127 ? torch::kInt8 : (b <= 32767 ? torch::kInt16 : torch::kInt32); };
    auto dtype = compact(bin_max);
    auto counts = torch::from_blob(binned.counts.data(), {n}, torch::dtype(torch::kInt32)).clone();
    auto bins32 = torch::from_blob(binned.bins.data(), {n, T, 1}, torch::dtype(torch::kInt32));
    if (bin_max_fix && bin_max > bin_max_fix) {
        int32_t* c = counts.data_ptr<int32_t>();
        int32_t* b = binned.bins.data();
        const int32_t fix = static_cast<int32_t>(bin_max_fix);
        run_parallel(n, 16, [&](int64_t first, int64_t last, int64_t) {
            for (int64_t g = first; g < last; ++g) {
                if (c[g] <= fix) continue;
                int32_t* row = b + g * T;
                for (int64_t t = 0; t < T; ++t) row[t] = row[t] * fix / c[g];
                c[g] = fix;
            }
        });
        dtype = compact(bin_max_fix);   // the type of the merged bins, as on a GPU
        bin_max = bin_max_fix;
    }
    auto bins = bins32.to(dtype, /*non_blocking=*/false, /*copy=*/true);   // owns its memory
    // Several series (segments): the TE of the lag pairs within the series, from the bins of these L pairs with the
    // lag L. The bins returned are those of all samples.
    torch::Tensor te_bins = bins32;
    int64_t te_tau = tau;
    if (segments.defined()) {
        const std::vector<int64_t> past = lag_pair_columns(segments, T, tau);
        te_bins = lag_pair_bins(bins32, past, tau);
        te_tau = static_cast<int64_t>(past.size());
    }
    const double binning_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const auto te_start = std::chrono::steady_clock::now();
    auto matrix = torch::zeros({n, n}, torch::dtype(torch::kFloat32));
    float* m = matrix.data_ptr<float>();
    if (sources.defined()) {
        TORCH_CHECK(sources.device().is_cpu() && sources.scalar_type() == torch::kInt64 && sources.dim() == 1,
                    "sources must be an int64 CPU vector");
        const torch::Tensor s = sources.contiguous();
        const int64_t* src = s.data_ptr<int64_t>();
        const int64_t n_src = s.numel();
        for (int64_t k = 0; k < n_src; ++k) TORCH_CHECK(src[k] >= 0 && src[k] < n, "source out of range");
        // (target, source) pairs, target-major, the sources in the given order (TransferEntropyEngine._build_pairs)
        std::vector<int64_t> pair_list;
        pair_list.reserve(static_cast<size_t>(2 * n * n_src));
        for (int64_t t = 0; t < n; ++t)
            for (int64_t k = 0; k < n_src; ++k)
                if (src[k] != t) {
                    pair_list.push_back(t);
                    pair_list.push_back(src[k]);
                }
        const int64_t n_pairs = static_cast<int64_t>(pair_list.size() / 2);
        if (n_pairs) {
            auto pairs = torch::from_blob(pair_list.data(), {n_pairs, 2}, torch::dtype(torch::kInt64));
            const torch::Tensor te = compute(te_bins, counts, pairs, te_tau, 0, -1, libm_log2);
            const float* v = te.data_ptr<float>();
            for (int64_t p = 0; p < n_pairs; ++p) m[pair_list[2 * p + 1] * n + pair_list[2 * p]] = v[p];
        }
    } else {
        const torch::Tensor te = compute(te_bins, counts, torch::Tensor(), te_tau, 0, -1, libm_log2);
        const float* v = te.data_ptr<float>();
        // pair p = target * (n - 1) + local source, the sources other than the target in ascending order
        run_parallel(n, 64, [&](int64_t first, int64_t last, int64_t) {
            for (int64_t target = first; target < last; ++target) {
                const float* row = v + target * (n - 1);
                for (int64_t local = 0; local < n - 1; ++local) {
                    const int64_t source = local + (local >= target ? 1 : 0);
                    m[source * n + target] = row[local];
                }
            }
        });
    }
    const double te_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - te_start).count();
    return {matrix, bins, counts, binned.bin_max_alg, bin_max, binning_seconds, te_seconds};
}

PairValues pair_layout(const torch::Tensor& matrix, const torch::Tensor& sources, int64_t& rows) {
    TORCH_CHECK(matrix.device().is_cpu() && matrix.scalar_type() == torch::kFloat32 && matrix.dim() == 2 &&
                matrix.size(0) == matrix.size(1) && matrix.is_contiguous(),
                "matrix must be a contiguous square float32 CPU tensor");
    const int64_t n = matrix.size(0);
    TORCH_CHECK(n >= 1, "matrix must not be empty");
    const int64_t* source_rows = nullptr;
    rows = n;
    if (sources.defined()) {
        TORCH_CHECK(sources.device().is_cpu() && sources.scalar_type() == torch::kInt64 && sources.dim() == 1 &&
                    sources.is_contiguous(), "sources must be a contiguous int64 CPU tensor");
        source_rows = sources.data_ptr<int64_t>();
        rows = sources.numel();
        for (int64_t r = 0; r < rows; ++r) TORCH_CHECK(source_rows[r] >= 0 && source_rows[r] < n, "source out of range");
    }
    return PairValues{matrix.data_ptr<float>(), source_rows, n};
}

float pair_sum(const torch::Tensor& matrix, const torch::Tensor& sources, bool squared, double center) {
    int64_t rows = 0;
    const PairValues load = pair_layout(matrix, sources, rows);
    const int64_t count = rows * (load.n - 1);
    if (count == 0) return 0.0f;
    std::vector<uint8_t> lengths;
    lengths.reserve(static_cast<size_t>(count / 64 + 2));
    pairwise_leaves(count, lengths);
    const int64_t n_leaves = static_cast<int64_t>(lengths.size());
    std::vector<int64_t> offsets(lengths.size());
    int64_t offset = 0;
    for (size_t leaf = 0; leaf < lengths.size(); ++leaf) {
        offsets[leaf] = offset;
        offset += lengths[leaf];
    }
    std::vector<float> sums(lengths.size());
    const float c = static_cast<float>(center);
    run_parallel(n_leaves, 4096, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t leaf = begin; leaf < end; ++leaf)
            sums[leaf] = leaf_sum(load, offsets[leaf], lengths[leaf], squared, c);
    });
    const float* cursor = sums.data();
    const volatile float total = pairwise_combine(count, cursor);
    const volatile float identity = 0.0f;   // numpy adds the result to the identity 0.0f
    return identity + total;
}

// Pairs whose float32 z-score (value - mean) / scale is above `threshold`: (pair indices int64, z-scores
// float32) in ascending pair order.
std::vector<torch::Tensor> pair_candidates(const torch::Tensor& matrix, const torch::Tensor& sources, double mean,
                                           double scale, double threshold) {
    int64_t rows = 0;
    const PairValues load = pair_layout(matrix, sources, rows);
    const int64_t count = rows * (load.n - 1);
    const float m = static_cast<float>(mean), s = static_cast<float>(scale), t = static_cast<float>(threshold);
    auto z = [&](int64_t p) { return (load(p) - m) / s; };
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), (count + 65535) / 65536));
    std::vector<int64_t> counts(static_cast<size_t>(workers), 0);
    const int64_t chunk = (count + workers - 1) / std::max<int64_t>(workers, 1);
    run_parallel(workers, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t w = begin; w < end; ++w) {
            int64_t local = 0;
            const int64_t stop = std::min(count, (w + 1) * chunk);
            for (int64_t p = w * chunk; p < stop; ++p) local += z(p) > t ? 1 : 0;
            counts[w] = local;
        }
    });
    std::vector<int64_t> starts(static_cast<size_t>(workers), 0);
    int64_t total = 0;
    for (int64_t w = 0; w < workers; ++w) {
        starts[w] = total;
        total += counts[w];
    }
    auto index = torch::empty({total}, torch::dtype(torch::kInt64));
    auto scores = torch::empty({total}, torch::dtype(torch::kFloat32));
    int64_t* index_out = index.data_ptr<int64_t>();
    float* score_out = scores.data_ptr<float>();
    run_parallel(workers, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t w = begin; w < end; ++w) {
            int64_t at = starts[w];
            const int64_t stop = std::min(count, (w + 1) * chunk);
            for (int64_t p = w * chunk; p < stop; ++p) {
                const float score = z(p);
                if (score > t) {
                    index_out[at] = p;
                    score_out[at] = score;
                    ++at;
                }
            }
        }
    });
    return {index, scores};
}

// p-values 1.0 - scipy.stats.norm.cdf(z) of float32 z-scores with the exp of the C library (fdr_select.h).
torch::Tensor upper_tail_pvalues(const torch::Tensor& z) {
    TORCH_CHECK(z.device().is_cpu() && z.scalar_type() == torch::kFloat32 && z.dim() == 1 && z.is_contiguous(),
                "z must be a contiguous one-dimensional float32 CPU tensor");
    const int64_t count = z.numel();
    auto out = torch::empty({count}, torch::dtype(torch::kFloat64));
    const float* zp = z.data_ptr<float>();
    double* op = out.data_ptr<double>();
    run_parallel(count, 65536, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t i = begin; i < end; ++i) op[i] = tnx_fdr::upper_tail_pvalue(zp[i], tnx_fdr::LibraryExp{});
    });
    return out;
}

// ---------------------------------------------------------------------------
// DPI of tenex.inference.fdr on the CPU, the rule of dpi_removed of the native
// pipeline: edge i -> j (value v) is removed when fl(0 + t) > v, or when some
// mediator k has fl(TE(i -> k) + t) > v and fl(TE(k -> j) + t) > v (float32
// additions, t the threshold as float32), the TE of a pair that is not an edge
// being zero. This is the rule "keep i -> j when v >= fl(max(0, max_k
// min(TE(i -> k), TE(k -> j))) + t)" as an existence test: rounded addition is
// monotone, so the maximum is above v exactly when one of its terms is. The
// out-edges of i and the in-edges of j are sorted by fl(value + t) in
// descending order, so the mediators that can remove the edge lead both lists,
// and the shorter of the two runs is scanned with a lookup of the other side.
// The values must be finite and the edges distinct. Every edge is decided
// alone with exact comparisons, so the result does not depend on the number
// of threads.
// ---------------------------------------------------------------------------
struct EdgeLists {
    std::vector<int64_t> begin;     // n + 1 offsets
    std::vector<int32_t> other;     // the other end of every entry
    std::vector<float> value;       // its value (sorted lists: fl(value + t))
};

// Lists of the edges grouped by `key_end` (sources or targets), each sorted by the other end (sort_by_value
// false) or by fl(value + t) in descending order (true).
EdgeLists edge_lists(const int64_t* key_end, const int64_t* other_end, const float* values, int64_t count,
                     int64_t n, bool sort_by_value, float t) {
    EdgeLists lists;
    lists.begin.assign(static_cast<size_t>(n) + 1, 0);
    for (int64_t e = 0; e < count; ++e) ++lists.begin[key_end[e] + 1];
    for (int64_t i = 0; i < n; ++i) lists.begin[i + 1] += lists.begin[i];
    lists.other.resize(static_cast<size_t>(count));
    lists.value.resize(static_cast<size_t>(count));
    std::vector<int64_t> at(lists.begin.begin(), lists.begin.end() - 1);
    for (int64_t e = 0; e < count; ++e) {
        const int64_t slot = at[key_end[e]]++;
        lists.other[slot] = static_cast<int32_t>(other_end[e]);
        lists.value[slot] = sort_by_value ? values[e] + t : values[e];
    }
    run_parallel(n, 256, [&](int64_t first, int64_t last, int64_t) {
        std::vector<std::pair<float, int32_t>> entries;
        for (int64_t i = first; i < last; ++i) {
            const int64_t a = lists.begin[i], b = lists.begin[i + 1];
            if (b - a < 2) continue;
            entries.clear();
            for (int64_t m = a; m < b; ++m) entries.emplace_back(lists.value[m], lists.other[m]);
            if (sort_by_value)
                std::sort(entries.begin(), entries.end(), [](const auto& x, const auto& y) {
                    return x.first > y.first || (x.first == y.first && x.second < y.second);
                });
            else
                std::sort(entries.begin(), entries.end(), [](const auto& x, const auto& y) {
                    return x.second < y.second;
                });
            for (int64_t m = a; m < b; ++m) {
                lists.value[m] = entries[m - a].first;
                lists.other[m] = entries[m - a].second;
            }
        }
    });
    return lists;
}

// Number of leading entries of a descending list with value > v.
inline int64_t leading_above(const float* values, int64_t a, int64_t b, float v) {
    int64_t lo = a, hi = b;
    while (lo < hi) {
        const int64_t mid = lo + ((hi - lo) >> 1);
        if (values[mid] > v) lo = mid + 1; else hi = mid;
    }
    return lo - a;
}

// The value of edge row -> column, or false when it is not an edge.
inline bool edge_value(const EdgeLists& rows, int64_t row, int32_t column, float& value) {
    const int32_t* first = rows.other.data() + rows.begin[row];
    const int32_t* last = rows.other.data() + rows.begin[row + 1];
    const int32_t* found = std::lower_bound(first, last, column);
    if (found == last || *found != column) return false;
    value = rows.value[found - rows.other.data()];
    return true;
}

torch::Tensor dpi_removed(const torch::Tensor& sources, const torch::Tensor& targets, const torch::Tensor& values,
                          int64_t n, double trim_threshold) {
    TORCH_CHECK(sources.device().is_cpu() && targets.device().is_cpu() && values.device().is_cpu(),
                "sources, targets and values must be CPU tensors");
    TORCH_CHECK(sources.dim() == 1 && targets.dim() == 1 && values.dim() == 1 &&
                sources.size(0) == targets.size(0) && sources.size(0) == values.size(0),
                "sources, targets and values must be vectors of one length");
    TORCH_CHECK(n >= 1 && n < std::numeric_limits<int32_t>::max(), "invalid number of variables");
    const torch::Tensor s64 = sources.to(torch::kInt64).contiguous();
    const torch::Tensor t64 = targets.to(torch::kInt64).contiguous();
    const torch::Tensor v32 = values.to(torch::kFloat32).contiguous();
    const int64_t count = s64.numel();
    const int64_t* src = s64.data_ptr<int64_t>();
    const int64_t* tgt = t64.data_ptr<int64_t>();
    const float* val = v32.data_ptr<float>();
    for (int64_t e = 0; e < count; ++e)
        TORCH_CHECK(src[e] >= 0 && src[e] < n && tgt[e] >= 0 && tgt[e] < n, "edge index out of range");
    auto removed = torch::zeros({count}, torch::dtype(torch::kBool));
    if (count == 0) return removed;
    // The threshold as float32, as torch adds a Python float to a float32 tensor.
    const float t = static_cast<float>(trim_threshold);
    const EdgeLists rows = edge_lists(src, tgt, val, count, n, false, t);
    const EdgeLists outs = edge_lists(src, tgt, val, count, n, true, t);
    const EdgeLists ins = edge_lists(tgt, src, val, count, n, true, t);
    bool* gone_out = removed.data_ptr<bool>();
    const float base = 0.0f + t;
    run_parallel(count, 4096, [&](int64_t first, int64_t last, int64_t) {
        for (int64_t e = first; e < last; ++e) {
            const int64_t i = src[e], j = tgt[e];
            const float v = val[e];
            bool gone = base > v || std::isnan(v);
            if (!gone) {
                const int64_t ob = outs.begin[i], ib = ins.begin[j];
                const int64_t c_out = leading_above(outs.value.data(), ob, outs.begin[i + 1], v);
                const int64_t c_in = leading_above(ins.value.data(), ib, ins.begin[j + 1], v);
                float other = 0.0f;
                if (c_out <= c_in) {
                    for (int64_t m = ob; m < ob + c_out && !gone; ++m)
                        gone = edge_value(rows, outs.other[m], static_cast<int32_t>(j), other) && other + t > v;
                } else {
                    for (int64_t m = ib; m < ib + c_in && !gone; ++m)
                        gone = edge_value(rows, i, ins.other[m], other) && other + t > v;
                }
            }
            gone_out[e] = gone;
        }
    });
    return removed;
}

// The Benjamini-Hochberg step of tenex.inference.fdr_select_cpu on candidates (float32 z-scores and their
// int64 ids, or undefined ids for the positions) out of m tests: the ids of the candidates whose p-value is at
// most the cutoff p_(k), in candidate order, and (cutoff, rank, p-values below fdr, p-values sorted).
std::tuple<torch::Tensor, double, int64_t, int64_t, int64_t> bh_select(const torch::Tensor& z,
                                                                     const torch::Tensor& ids, int64_t m,
                                                                     double fdr) {
    TORCH_CHECK(z.device().is_cpu() && z.scalar_type() == torch::kFloat32 && z.dim() == 1 && z.is_contiguous(),
                "z must be a contiguous one-dimensional float32 CPU tensor");
    const int64_t count = z.numel();
    const int64_t* id = nullptr;
    if (ids.defined()) {
        TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == torch::kInt64 && ids.dim() == 1 &&
                    ids.is_contiguous() && ids.numel() == count, "ids must be a contiguous int64 CPU tensor of the "
                    "length of z");
        id = ids.data_ptr<int64_t>();
    }
    auto empty = torch::empty({0}, torch::dtype(torch::kInt64));
    if (count == 0 || m <= 0 || !(fdr > 0.0)) return {empty, 0.0, 0, 0, 0};
    const float* zp = z.data_ptr<float>();
    std::vector<double> p(static_cast<size_t>(count));
    const int64_t n_buckets = tnx_fdr::bh_bucket_count(fdr);
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>({static_cast<int64_t>(at::get_num_threads()),
                                                                     (count + 65535) / 65536, 16}));
    const int64_t chunk = (count + workers - 1) / workers;
    std::vector<std::vector<uint64_t>> partial(static_cast<size_t>(workers));
    run_parallel(workers, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t w = begin; w < end; ++w) {
            std::vector<uint64_t>& counts = partial[w];
            counts.assign(static_cast<size_t>(n_buckets), 0);
            const int64_t stop = std::min(count, (w + 1) * chunk);
            for (int64_t i = w * chunk; i < stop; ++i) {
                const double v = tnx_fdr::upper_tail_pvalue(zp[i], tnx_fdr::LibraryExp{});
                p[i] = v;
                if (v < fdr) ++counts[tnx_fdr::double_bits(v) >> tnx_fdr::kBucketShift];
            }
        }
    });
    std::vector<uint64_t> counts(static_cast<size_t>(n_buckets), 0);
    int64_t below = 0;
    for (const auto& part : partial)
        for (int64_t b = 0; b < n_buckets; ++b) counts[b] += part[b];
    for (const uint64_t c : counts) below += static_cast<int64_t>(c);
    partial.clear();
    const tnx_fdr::BhRange range = tnx_fdr::bh_bucket_range(counts, m, fdr);
    if (!range.any) return {empty, 0.0, 0, below, 0};
    std::vector<double> values;
    values.reserve(static_cast<size_t>(range.count));
    for (int64_t i = 0; i < count; ++i) {
        const double v = p[i];
        if (!(v < fdr)) continue;
        const int64_t key = static_cast<int64_t>(tnx_fdr::double_bits(v) >> tnx_fdr::kBucketShift);
        if (key >= range.first && key <= range.last) values.push_back(v);
    }
    double cutoff = 0.0;
    int64_t rank = 0;
    if (!tnx_fdr::bh_cutoff(values, range.below, m, fdr, cutoff, rank)) return {empty, 0.0, 0, below, range.count};
    std::vector<int64_t> kept(static_cast<size_t>(workers), 0);
    run_parallel(workers, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t w = begin; w < end; ++w) {
            int64_t local = 0;
            const int64_t stop = std::min(count, (w + 1) * chunk);
            for (int64_t i = w * chunk; i < stop; ++i) local += p[i] <= cutoff ? 1 : 0;
            kept[w] = local;
        }
    });
    std::vector<int64_t> starts(static_cast<size_t>(workers), 0);
    int64_t total = 0;
    for (int64_t w = 0; w < workers; ++w) {
        starts[w] = total;
        total += kept[w];
    }
    auto selected = torch::empty({total}, torch::dtype(torch::kInt64));
    int64_t* out = selected.data_ptr<int64_t>();
    run_parallel(workers, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t w = begin; w < end; ++w) {
            int64_t at = starts[w];
            const int64_t stop = std::min(count, (w + 1) * chunk);
            for (int64_t i = w * chunk; i < stop; ++i) {
                if (p[i] <= cutoff) out[at++] = id != nullptr ? id[i] : i;
            }
        }
    });
    return {selected, cutoff, rank, below, range.count};
}

}  // namespace

// ---------------------------------------------------------------------------
// TRACE on the CPU (tenex.inference.trace): the edges of the causal network
// and OutTE / InTE of every variable in one call, with the values of
// compute_out_te_cpu and compute_in_te_cpu bit for bit. An edge source -> target
// has TE above the float32 cutoff (as NumPy compares a float32 matrix with a
// Python float), the diagonal excluded. The states of a set of columns are
// hashed as h = h * 1000000007 + value modulo 2^64 (the wrapping int64
// arithmetic of NumPy), sorted as signed integers, and an entropy
// -(0.0 + sum p log2 p) adds the terms of the distinct states in ascending
// order of their hashes with NumPy's float64 pairwise summation (the order of
// numpy.unique and numpy.add.reduce). Where distinct states can share a hash
// (their number of columns and of bin values), the samples with the hash of an
// earlier sample are compared with it state by state, and when two states
// share a hash the terms are those of the distinct states, in ascending order
// of hash and then of state. The terms p log2 p of the counts 1..L
// come from the caller: entropy_terms (the correctly rounded log2, the same
// bits on every CPU) by default, or NumPy's log2 (test hook cpu_math=numpy, the
// values of the NumPy implementation on this host; NumPy's log2 differs from
// the C library's in the last bit for a few values on CPUs where NumPy
// evaluates it with its own vector routines). Each variable is independent,
// so the values do not depend on the number of threads.
// ---------------------------------------------------------------------------
namespace {

constexpr uint64_t kTraceHashP = 1000000007ULL;

// numpy.add.reduce of `count` contiguous float64 values without the identity: blocks of at most 128 values are
// leaves (fewer than 8 values added in order from 0, longer ones with eight partial sums combined as
// ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)) and their last count % 8 values added in order); a larger
// block splits after count / 2 values rounded down to a multiple of 8.
double pairwise_sum_f64(const double* a, int64_t count) {
    if (count < 8) {
        double result = 0.0;
        for (int64_t i = 0; i < count; ++i) result = result + a[i];
        return result;
    }
    if (count <= kPairwiseLeaf) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        int64_t i = 8;
        const int64_t limit = count - (count % 8);
        for (; i < limit; i += 8)
            for (int j = 0; j < 8; ++j) r[j] = r[j] + a[i + j];
        double result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < count; ++i) result = result + a[i];
        return result;
    }
    int64_t half = count / 2;
    half -= half % 8;
    const volatile double left = pairwise_sum_f64(a, half);
    const volatile double right = pairwise_sum_f64(a + half, count - half);
    return left + right;
}

struct TraceWork {
    std::vector<uint64_t> first;
    std::vector<uint64_t> second;
    std::vector<int64_t> keys;
    std::vector<double> terms;
    // counting: an open-addressing table of the distinct keys, then the distinct keys sorted
    std::vector<uint64_t> slot_keys;
    std::vector<int32_t> slot_counts;
    std::vector<uint64_t> unique_keys, unique_scratch;
    std::vector<int32_t> unique_counts, count_scratch;
    // the check of the keys: the first sample of every slot, and the samples in the order of the exact states
    std::vector<int64_t> slot_first, order;
};

// The largest number of bin values (a range of consecutive integers) for which the key of m columns gives distinct
// states distinct keys (docs/inference.md, "Joint-state key"); one column is exact for any number of values.
constexpr int64_t kExactKeyValues[21] = {0, 0, 1000000007, 1977989, 39911, 4282, 1014, 275, 134, 63, 37, 31, 17,
                                         16, 11, 8, 7, 7, 7, 6, 5};

bool key_is_exact(int64_t m, int64_t n_values) {
    return m <= 1 || (m < 21 && n_values <= kExactKeyValues[m]);
}

// The columns of a joint state (value(t) = column[k][t], in the order in which the key folds them), for the check
// of the keys: two samples with the same key and different states share a key, and the entropy then comes from
// the states, ordered by key and then by state (the columns compared in order as int64 values).
template <typename T>
struct JointColumns {
    std::vector<const T*> column;
    bool same(int64_t a, int64_t b) const {
        for (const T* c : column)
            if (c[a] != c[b]) return false;
        return true;
    }
    bool less(int64_t a, int64_t b) const {
        for (const T* c : column) {
            const int64_t x = static_cast<int64_t>(c[a]), y = static_cast<int64_t>(c[b]);
            if (x != y) return x < y;
        }
        return false;
    }
};

// Sorts `count` keys (order-preserving unsigned images of signed integers) with their counts: LSD radix sort
// of 8-bit digits, the digits shared by every key skipped.
void radix_sort_keys(uint64_t* keys, int32_t* counts, uint64_t* key_scratch, int32_t* count_scratch, int64_t count) {
    uint64_t* src_k = keys;
    int32_t* src_c = counts;
    uint64_t* dst_k = key_scratch;
    int32_t* dst_c = count_scratch;
    for (int shift = 0; shift < 64; shift += 8) {
        int64_t histogram[256] = {0};
        for (int64_t i = 0; i < count; ++i) ++histogram[(src_k[i] >> shift) & 0xFF];
        if (histogram[(src_k[0] >> shift) & 0xFF] == count) continue;
        int64_t offset = 0;
        for (int d = 0; d < 256; ++d) {
            const int64_t c = histogram[d];
            histogram[d] = offset;
            offset += c;
        }
        for (int64_t i = 0; i < count; ++i) {
            const int64_t at = histogram[(src_k[i] >> shift) & 0xFF]++;
            dst_k[at] = src_k[i];
            dst_c[at] = src_c[i];
        }
        std::swap(src_k, dst_k);
        std::swap(src_c, dst_c);
    }
    if (src_k != keys) {
        std::copy(src_k, src_k + count, keys);
        std::copy(src_c, src_c + count, counts);
    }
}

// -(numpy.sum(p * numpy.log2(p))) over the distinct values of keys[0 .. L), p = count / L, the terms in ascending
// (signed) order of the values as numpy.unique gives them; terms[c - 1] = p * log2(p) of the count c. The
// distinct values are counted in a hash table and only they are sorted. With joint (the columns of the states,
// when distinct states can share a key) every sample with the key of an earlier one is compared with the first
// sample of that key. When two states share a key, the terms are those of the distinct states, in ascending order
// of key and then of state (exact_sorted_entropy).
template <typename T>
double exact_sorted_entropy(TraceWork& work, int64_t L, const double* terms, const JointColumns<T>& joint) {
    const int64_t* keys = work.keys.data();
    std::vector<int64_t>& order = work.order;
    order.resize(static_cast<size_t>(L));
    for (int64_t t = 0; t < L; ++t) order[static_cast<size_t>(t)] = t;
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (keys[a] != keys[b]) return keys[a] < keys[b];
        if (joint.less(a, b)) return true;
        if (joint.less(b, a)) return false;
        return a < b;
    });
    work.terms.clear();
    int64_t count = 1;
    for (int64_t i = 1; i <= L; ++i) {
        if (i < L && keys[order[i]] == keys[order[i - 1]] && joint.same(order[i], order[i - 1])) {
            ++count;
            continue;
        }
        work.terms.push_back(terms[count - 1]);
        count = 1;
    }
    const volatile double total = pairwise_sum_f64(work.terms.data(), static_cast<int64_t>(work.terms.size()));
    const volatile double identity = 0.0;
    return -(identity + total);
}

template <typename T>
double sorted_entropy(TraceWork& work, int64_t L, const double* terms, const JointColumns<T>* joint) {
    if (L == 0) {
        work.terms.clear();
    } else {
        int bits = 1;
        while ((int64_t{1} << bits) < 2 * L) ++bits;
        const int64_t size = int64_t{1} << bits;
        if (static_cast<int64_t>(work.slot_keys.size()) < size) {
            work.slot_keys.resize(static_cast<size_t>(size));
            work.slot_counts.resize(static_cast<size_t>(size));
        }
        uint64_t* slot_keys = work.slot_keys.data();
        int32_t* slot_counts = work.slot_counts.data();
        std::fill(slot_counts, slot_counts + size, 0);
        if (joint && static_cast<int64_t>(work.slot_first.size()) < size)
            work.slot_first.resize(static_cast<size_t>(size));
        int64_t* slot_first = work.slot_first.data();
        bool shared = false;
        const uint64_t mask = static_cast<uint64_t>(size - 1);
        const int64_t* keys = work.keys.data();
        int64_t distinct = 0;
        for (int64_t t = 0; t < L; ++t) {
            // the order-preserving unsigned image of the signed key
            const uint64_t key = static_cast<uint64_t>(keys[t]) ^ 0x8000000000000000ULL;
            uint64_t slot = (key * 0x9E3779B97F4A7C15ULL) >> (64 - bits);
            while (slot_counts[slot] != 0 && slot_keys[slot] != key) slot = (slot + 1) & mask;
            if (slot_counts[slot] == 0) {
                slot_keys[slot] = key;
                if (joint) slot_first[slot] = t;
                ++distinct;
            } else if (joint && !shared && !joint->same(t, slot_first[slot])) {
                shared = true;
            }
            ++slot_counts[slot];
        }
        if (shared) return exact_sorted_entropy(work, L, terms, *joint);
        if (static_cast<int64_t>(work.unique_keys.size()) < distinct) {
            work.unique_keys.resize(static_cast<size_t>(distinct));
            work.unique_scratch.resize(static_cast<size_t>(distinct));
            work.unique_counts.resize(static_cast<size_t>(distinct));
            work.count_scratch.resize(static_cast<size_t>(distinct));
        }
        uint64_t* unique_keys = work.unique_keys.data();
        int32_t* unique_counts = work.unique_counts.data();
        int64_t at = 0;
        for (int64_t slot = 0; slot < size; ++slot)
            if (slot_counts[slot] != 0) {
                unique_keys[at] = slot_keys[slot];
                unique_counts[at] = slot_counts[slot];
                ++at;
            }
        if (distinct <= 64) {
            // insertion sort of the few distinct keys
            for (int64_t i = 1; i < distinct; ++i) {
                const uint64_t k = unique_keys[i];
                const int32_t c = unique_counts[i];
                int64_t j = i;
                while (j > 0 && unique_keys[j - 1] > k) {
                    unique_keys[j] = unique_keys[j - 1];
                    unique_counts[j] = unique_counts[j - 1];
                    --j;
                }
                unique_keys[j] = k;
                unique_counts[j] = c;
            }
        } else {
            radix_sort_keys(unique_keys, unique_counts, work.unique_scratch.data(), work.count_scratch.data(),
                            distinct);
        }
        work.terms.resize(static_cast<size_t>(distinct));
        for (int64_t i = 0; i < distinct; ++i) work.terms[i] = terms[unique_counts[i] - 1];
    }
    const volatile double total = pairwise_sum_f64(work.terms.data(), static_cast<int64_t>(work.terms.size()));
    const volatile double identity = 0.0;   // numpy adds the result to the identity
    return -(identity + total);
}

// The hash folds h = h * 1000000007 + value of one column over the time points: integer arithmetic modulo 2^64,
// so the vector versions (selected at run time on x86-64) give the same values as the scalar one.
#define TNX_TRACE_FOLD_PAIR_BODY                                                                     \
    for (int64_t t = 0; t < L; ++t) {                                                                \
        future[t] = future[t] * kTraceHashP + static_cast<uint64_t>(static_cast<int64_t>(y[tau + t])); \
        past[t] = past[t] * kTraceHashP + static_cast<uint64_t>(static_cast<int64_t>(y[t]));           \
    }
#define TNX_TRACE_FOLD_BODY                                                                          \
    for (int64_t t = 0; t < L; ++t)                                                                  \
        past[t] = past[t] * kTraceHashP + static_cast<uint64_t>(static_cast<int64_t>(y[t]));

template <typename T>
void fold_pair_scalar(uint64_t* __restrict__ future, uint64_t* __restrict__ past, const T* __restrict__ y,
                      int64_t tau, int64_t L) { TNX_TRACE_FOLD_PAIR_BODY }
template <typename T>
void fold_scalar(uint64_t* __restrict__ past, const T* __restrict__ y, int64_t L) { TNX_TRACE_FOLD_BODY }

#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32) && !defined(TNX_DISABLE_X86_SIMD)
#define TNX_TRACE_X86_DISPATCH 1
template <typename T>
__attribute__((target("avx2"))) void fold_pair_avx2(uint64_t* __restrict__ future, uint64_t* __restrict__ past,
                                                    const T* __restrict__ y, int64_t tau, int64_t L) {
    TNX_TRACE_FOLD_PAIR_BODY
}
template <typename T>
__attribute__((target("avx2"))) void fold_avx2(uint64_t* __restrict__ past, const T* __restrict__ y, int64_t L) {
    TNX_TRACE_FOLD_BODY
}
template <typename T>
__attribute__((target("avx512f,avx512dq,avx512vl,avx512bw"))) void fold_pair_avx512(
    uint64_t* __restrict__ future, uint64_t* __restrict__ past, const T* __restrict__ y, int64_t tau, int64_t L) {
    TNX_TRACE_FOLD_PAIR_BODY
}
template <typename T>
__attribute__((target("avx512f,avx512dq,avx512vl,avx512bw"))) void fold_avx512(
    uint64_t* __restrict__ past, const T* __restrict__ y, int64_t L) {
    TNX_TRACE_FOLD_BODY
}

// 2: AVX-512 (F, DQ, VL, BW), 1: AVX2, 0: neither.
int trace_simd_level() {
    static const int level = [] {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return level;
}
#endif

template <typename T>
void fold_pair(uint64_t* future, uint64_t* past, const T* y, int64_t tau, int64_t L) {
#ifdef TNX_TRACE_X86_DISPATCH
    const int level = trace_simd_level();
    if (level == 2) return fold_pair_avx512(future, past, y, tau, L);
    if (level == 1) return fold_pair_avx2(future, past, y, tau, L);
#endif
    fold_pair_scalar(future, past, y, tau, L);
}

template <typename T>
void fold(uint64_t* past, const T* y, int64_t L) {
#ifdef TNX_TRACE_X86_DISPATCH
    const int level = trace_simd_level();
    if (level == 2) return fold_avx512(past, y, L);
    if (level == 1) return fold_avx2(past, y, L);
#endif
    fold_scalar(past, y, L);
}

// OutTE (outgoing: `partners` are the targets of `variable`) or InTE (the sources) of compute_out_te_cpu /
// compute_in_te_cpu: max(e0 - e1 - e2 + e3, 0.0) with the four entropies of those functions.
template <typename T>
double trace_value(const T* data, int64_t n_time, int64_t tau, int64_t L, int64_t variable,
                   const int32_t* partners, int64_t degree, bool outgoing, const double* terms, TraceWork& work,
                   int64_t n_values) {
    if (degree == 0) return 0.0;
    // the columns of the four joint states (in the order of their keys) where distinct states can share a key
    const T* xs = data + variable * n_time;
    JointColumns<T> joint[4];
    const int64_t sizes[4] = {outgoing ? 2 * degree : 2, outgoing ? degree : 1,
                              outgoing ? 2 * degree + 1 : degree + 2, degree + 1};
    if (!key_is_exact(sizes[0], n_values) || !key_is_exact(sizes[1], n_values) ||
        !key_is_exact(sizes[2], n_values) || !key_is_exact(sizes[3], n_values)) {
        std::vector<const T*> yf, yp;
        for (int64_t k = 0; k < degree; ++k) {
            yp.push_back(data + static_cast<int64_t>(partners[k]) * n_time);
            yf.push_back(yp.back() + tau);
        }
        auto join = [](std::initializer_list<std::vector<const T*>> parts) {
            std::vector<const T*> all;
            for (const auto& part : parts) all.insert(all.end(), part.begin(), part.end());
            return all;
        };
        const std::vector<const T*> xp{xs}, xf{xs + tau};
        if (outgoing) {
            joint[0].column = join({yf, yp});
            joint[1].column = yp;
            joint[2].column = join({yf, xp, yp});
            joint[3].column = join({xp, yp});
        } else {
            joint[0].column = join({xf, xp});
            joint[1].column = xp;
            joint[2].column = join({xf, xp, yp});
            joint[3].column = join({xp, yp});
        }
    }
    auto check = [&](int i) { return key_is_exact(sizes[i], n_values) ? nullptr : &joint[i]; };
    auto value = [](T v) { return static_cast<uint64_t>(static_cast<int64_t>(v)); };
    uint64_t* future = work.first.data();
    uint64_t* past = work.second.data();
    int64_t* keys = work.keys.data();
    const T* x = data + variable * n_time;
    uint64_t power = 1;
    for (int64_t k = 0; k < degree; ++k) power *= kTraceHashP;
    std::fill(past, past + L, uint64_t{0});
    if (outgoing) {
        std::fill(future, future + L, uint64_t{0});
        for (int64_t k = 0; k < degree; ++k)
            fold_pair(future, past, data + static_cast<int64_t>(partners[k]) * n_time, tau, L);
        for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(future[t] * power + past[t]);
        const double e0 = sorted_entropy(work, L, terms, check(0));  // H(Yf, Yp)
        for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(past[t]);
        const double e1 = sorted_entropy(work, L, terms, check(1));  // H(Yp)
        for (int64_t t = 0; t < L; ++t)
            keys[t] = static_cast<int64_t>((future[t] * kTraceHashP + value(x[t])) * power + past[t]);
        const double e2 = sorted_entropy(work, L, terms, check(2));  // H(Yf, Xp, Yp)
        for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(value(x[t]) * power + past[t]);
        const double e3 = sorted_entropy(work, L, terms, check(3));  // H(Xp, Yp)
        const double result = ((e0 - e1) - e2) + e3;
        return 0.0 > result ? 0.0 : result;
    }
    for (int64_t k = 0; k < degree; ++k) fold(past, data + static_cast<int64_t>(partners[k]) * n_time, L);
    for (int64_t t = 0; t < L; ++t) future[t] = value(x[tau + t]) * kTraceHashP + value(x[t]);   // (Xf, Xp)
    for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(future[t]);
    const double e0 = sorted_entropy(work, L, terms, check(0));  // H(Xf, Xp)
    for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(value(x[t]));
    const double e1 = sorted_entropy(work, L, terms, check(1));  // H(Xp)
    for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(future[t] * power + past[t]);
    const double e2 = sorted_entropy(work, L, terms, check(2));  // H(Xf, Xp, Yp)
    for (int64_t t = 0; t < L; ++t) keys[t] = static_cast<int64_t>(value(x[t]) * power + past[t]);
    const double e3 = sorted_entropy(work, L, terms, check(3));  // H(Xp, Yp)
    const double result = ((e0 - e1) - e2) + e3;
    return 0.0 > result ? 0.0 : result;
}

// Workers over `count` tasks taken in order from a shared counter (the heaviest first when the caller orders
// them so); work(task, worker).
template <class Work>
void run_tasks(int64_t count, Work work) {
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), count));
    std::atomic<int64_t> next{0};
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    std::exception_ptr failure;
    std::mutex error_mutex;
    auto loop = [&](int64_t worker) {
        try {
            for (int64_t task = next.fetch_add(1); task < count; task = next.fetch_add(1)) work(task, worker);
        } catch (...) {
            std::lock_guard<std::mutex> guard(error_mutex);
            if (!failure) failure = std::current_exception();
            next.store(count);
        }
    };
    try {
        for (int64_t worker = 1; worker < workers; ++worker) tenex_threads::start(threads, loop, worker);
    } catch (...) {
        tenex_threads::join_all(threads);       // a thread that cannot start: the others take the tasks
        throw;
    }
    loop(0);
    tenex_threads::join_all(threads);
    if (failure) std::rethrow_exception(failure);
}

// (sources, targets, values) of the edges in target-major order (targets ascending, the sources of a target
// ascending), and OutTE and InTE (float64) of every variable.
std::vector<torch::Tensor> trace_cpu(const torch::Tensor& matrix, torch::Tensor bins, double cutoff, int64_t tau,
                                     const torch::Tensor& terms) {
    TORCH_CHECK(matrix.device().is_cpu() && matrix.scalar_type() == torch::kFloat32 && matrix.dim() == 2 &&
                matrix.size(0) == matrix.size(1) && matrix.is_contiguous(),
                "matrix must be a contiguous square float32 CPU tensor");
    const int64_t n = matrix.size(0);
    TORCH_CHECK(n < std::numeric_limits<int32_t>::max(), "too many variables");
    TORCH_CHECK(bins.device().is_cpu() && bins.dim() == 2 && c10::isIntegralType(bins.scalar_type(), false),
                "bins must be an integer CPU tensor of shape (n, T)");
    TORCH_CHECK(bins.size(0) == n, "bins must have one row for each row of the matrix; got ", bins.size(0),
                " rows of bins and ", n, " rows of the matrix");
    bins = bins.contiguous();
    const int64_t n_time = bins.size(1);
    TORCH_CHECK(tau >= 1, "tau must be at least 1; got ", tau);
    TORCH_CHECK(tau < n_time, "tau must be smaller than the number of time points; got tau = ", tau, " and ",
                n_time, " time points");
    const int64_t L = n_time - tau;
    TORCH_CHECK(L < std::numeric_limits<int32_t>::max(), "too many time points");
    TORCH_CHECK(terms.device().is_cpu() && terms.scalar_type() == torch::kFloat64 && terms.dim() == 1 &&
                terms.is_contiguous() && terms.numel() == L, "terms must be a contiguous float64 CPU tensor of "
                "length T - tau");
    const float threshold = static_cast<float>(cutoff);
    const float* te = matrix.data_ptr<float>();

    // Outgoing lists (row-major order): the targets of every source in ascending order.
    std::vector<int64_t> out_begin(static_cast<size_t>(n) + 1, 0);
    run_parallel(n, 64, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t i = begin; i < end; ++i) {
            const float* row = te + i * n;
            int64_t c = 0;
            for (int64_t j = 0; j < n; ++j) c += (j != i && row[j] > threshold) ? 1 : 0;
            out_begin[i + 1] = c;
        }
    });
    for (int64_t i = 0; i < n; ++i) out_begin[i + 1] += out_begin[i];
    const int64_t n_edges = out_begin[n];
    std::vector<int32_t> out_targets(static_cast<size_t>(n_edges));
    run_parallel(n, 64, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t i = begin; i < end; ++i) {
            const float* row = te + i * n;
            int64_t at = out_begin[i];
            for (int64_t j = 0; j < n; ++j)
                if (j != i && row[j] > threshold) out_targets[at++] = static_cast<int32_t>(j);
        }
    });

    // Incoming lists (target-major order): the sources of every target in ascending order. Blocks of rows count
    // their entries of every column, so that each block writes its sources at fixed offsets in row order.
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), (n + 255) / 256));
    const int64_t rows_per_block = (n + blocks - 1) / blocks;
    std::vector<int64_t> column_counts(static_cast<size_t>(blocks * n), 0);
    run_parallel(blocks, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t b = begin; b < end; ++b) {
            int64_t* counts = column_counts.data() + b * n;
            const int64_t stop = std::min(n, (b + 1) * rows_per_block);
            for (int64_t i = b * rows_per_block; i < stop; ++i)
                for (int64_t e = out_begin[i]; e < out_begin[i + 1]; ++e) ++counts[out_targets[e]];
        }
    });
    std::vector<int64_t> in_begin(static_cast<size_t>(n) + 1, 0);
    for (int64_t j = 0; j < n; ++j) {
        int64_t at = in_begin[j];
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t c = column_counts[b * n + j];
            column_counts[b * n + j] = at;
            at += c;
        }
        in_begin[j + 1] = at;
    }
    auto src = torch::empty({n_edges}, torch::dtype(torch::kInt64));
    auto tgt = torch::empty({n_edges}, torch::dtype(torch::kInt64));
    auto values = torch::empty({n_edges}, torch::dtype(torch::kFloat32));
    int64_t* src_out = src.data_ptr<int64_t>();
    int64_t* tgt_out = tgt.data_ptr<int64_t>();
    float* value_out = values.data_ptr<float>();
    std::vector<int32_t> in_sources(static_cast<size_t>(n_edges));
    run_parallel(blocks, 1, [&](int64_t begin, int64_t end, int64_t) {
        for (int64_t b = begin; b < end; ++b) {
            int64_t* at = column_counts.data() + b * n;
            const int64_t stop = std::min(n, (b + 1) * rows_per_block);
            for (int64_t i = b * rows_per_block; i < stop; ++i)
                for (int64_t e = out_begin[i]; e < out_begin[i + 1]; ++e) {
                    const int64_t j = out_targets[e];
                    const int64_t slot = at[j]++;
                    in_sources[slot] = static_cast<int32_t>(i);
                    src_out[slot] = i;
                    tgt_out[slot] = j;
                    value_out[slot] = te[i * n + j];
                }
        }
    });
    column_counts.clear();
    column_counts.shrink_to_fit();

    // OutTE and InTE: 2n independent tasks, the largest neighborhoods first.
    auto outte = torch::zeros({n}, torch::dtype(torch::kFloat64));
    auto inte = torch::zeros({n}, torch::dtype(torch::kFloat64));
    double* outte_out = outte.data_ptr<double>();
    double* inte_out = inte.data_ptr<double>();
    std::vector<int64_t> order;
    order.reserve(static_cast<size_t>(2 * n));
    auto degree = [&](int64_t task) {
        const int64_t v = task >> 1;
        return (task & 1) ? in_begin[v + 1] - in_begin[v] : out_begin[v + 1] - out_begin[v];
    };
    for (int64_t task = 0; task < 2 * n; ++task)
        if (degree(task) > 0) order.push_back(task);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return degree(a) > degree(b); });
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(),
                                                                   static_cast<int64_t>(order.size())));
    std::vector<TraceWork> work(static_cast<size_t>(workers));
    const double* term = terms.data_ptr<double>();
    // the number of bin values, for the check of the keys of the joint states
    int64_t n_values = 1;
    if (bins.numel() > 0) {
        const auto range = torch::aminmax(bins);
        const uint64_t span = static_cast<uint64_t>(std::get<1>(range).item<int64_t>()) -
                              static_cast<uint64_t>(std::get<0>(range).item<int64_t>());
        n_values = span >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                       ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(span) + 1;
    }
    AT_DISPATCH_INTEGRAL_TYPES(bins.scalar_type(), "trace_cpu", [&] {
        const scalar_t* data = bins.data_ptr<scalar_t>();
        run_tasks(static_cast<int64_t>(order.size()), [&](int64_t index, int64_t worker) {
            TraceWork& w = work[static_cast<size_t>(worker)];
            if (w.keys.size() < static_cast<size_t>(L)) {
                w.first.resize(static_cast<size_t>(L));
                w.second.resize(static_cast<size_t>(L));
                w.keys.resize(static_cast<size_t>(L));
            }
            const int64_t task = order[static_cast<size_t>(index)];
            const int64_t v = task >> 1;
            if (task & 1) {
                inte_out[v] = trace_value(data, n_time, tau, L, v, in_sources.data() + in_begin[v],
                                          in_begin[v + 1] - in_begin[v], false, term, w, n_values);
            } else {
                outte_out[v] = trace_value(data, n_time, tau, L, v, out_targets.data() + out_begin[v],
                                           out_begin[v + 1] - out_begin[v], true, term, w, n_values);
            }
        });
    });
    return {src, tgt, values, outte, inte};
}

}  // namespace

// ---------------------------------------------------------------------------
// The pooled surrogate test of tenex.inference.surrogate_testing on the CPU with
// circular shifts (NetWeaver.infer('surrogate_test') on a CPU device), without
// the store of every surrogate value of every pair. The offsets of the shifts
// come from the caller (_shift_offsets of tenex.inference.surrogate_testing,
// drawn from the SplitMix64 stream of the seed), the shifted bins are gathered here and the surrogate TE of the pairs
// is that of compute (the same function as the established path). The pairs
// run in tiles of pair-free order; a tile holds the surrogate values of its
// pairs for every surrogate (S x tile floats), from which the moments of every
// pair and, for the tested pairs, the leave-one-out standardization and the
// distinct-value test follow with the float64 operations of
// _pooled_p_values in the same order. The observed z-scores of each stratum
// are sorted once, and a second sweep over the tiles (the surrogates computed
// again when there is more than one tile) counts, for every pooled value, the
// observed values at or below it, through a rank table of the stratum (buckets
// of a monotone function of the value, then a short search inside one bucket).
// The counts are integers and every value is computed with the operations of
// the established path, so the moments and the p-values are equal bit for bit.
// ---------------------------------------------------------------------------
namespace {

// The bins of every gene rotated by its offset: x'_t = x_{(t + s) mod T} (_shift_gather with mirror=False).
// The key of surrogate k of a test with seed u: output k + 1 of a SplitMix64 stream started at u.
uint64_t surrogate_key(uint64_t seed, uint64_t k) {
    uint64_t z = seed + (k + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Output `draw` of the Philox4x32-10 stream of the key at the subsequence (philox4x32.h), as the GPU draws it: word
// draw % 4 of the block with the counter (draw / 4, 0, subsequence low, subsequence high).
uint32_t philox_draw(uint64_t key, uint64_t subsequence, uint32_t draw) {
    return tenex_philox::stream_output(key, subsequence, draw);
}

// The series of a result of several series for the rotations of its surrogates (tenex.inference.surrogate_testing
// _SeriesShuffle): the bins of all samples (n, W, K), the first column, the length, the guard and whether it holds a
// lag pair (1, else 0) of every series, and the series and the position in it of every pair column.
struct SeriesRows {
    const int32_t* samples = nullptr;
    int64_t width = 0;
    int64_t n_series = 0;
    const int64_t* first = nullptr;
    const int64_t* length = nullptr;
    const int64_t* guard = nullptr;
    const int64_t* counted = nullptr;
    const int64_t* pair_series = nullptr;
    const int64_t* pair_position = nullptr;
};

// The rows of the sources of surrogate key `key` in the layout of the bins of the L lag pairs: column i < L of
// variable v reads the bins of all samples at its pair column rotated within its series g by the offset of the first
// draw j in which philox_draw(key, g n + v, j) mod length[g] lies at guard[g] or more from 0 in at least one series
// that holds a lag pair (the rule of _SeriesShuffle.offsets), the columns from L on copy the observed pair bins.
void series_shift(const SeriesRows& series, const int32_t* pairs, int64_t n, int64_t L, int64_t K, uint64_t key,
                  int32_t* out) {
    run_parallel(n, 16, [&](int64_t first, int64_t last, int64_t) {
        std::vector<int64_t> offsets(static_cast<size_t>(series.n_series));
        for (int64_t v = first; v < last; ++v) {
            for (uint32_t draw = 0;; ++draw) {
                bool far = false;
                for (int64_t g = 0; g < series.n_series; ++g) {
                    const int64_t length = series.length[g];
                    const int64_t o = static_cast<int64_t>(
                        philox_draw(key, static_cast<uint64_t>(g) * static_cast<uint64_t>(n) + static_cast<uint64_t>(v),
                                    draw) % static_cast<uint32_t>(length));
                    offsets[g] = o;
                    far = far || (series.counted[g] != 0 && std::min(o, length - o) >= series.guard[g]);
                }
                if (far) break;
            }
            const int32_t* row = series.samples + v * series.width * K;
            int32_t* y = out + v * 2 * L * K;
            for (int64_t i = 0; i < L; ++i) {
                const int64_t g = series.pair_series[i];
                const int64_t at = series.first[g] + (series.pair_position[i] + offsets[g]) % series.length[g];
                for (int64_t k = 0; k < K; ++k) y[i * K + k] = row[at * K + k];
            }
            std::copy(pairs + v * 2 * L * K + L * K, pairs + (v + 1) * 2 * L * K, y + L * K);
        }
    });
}

// With mirror, the window of length T at offset s of the mirrored series [x, reversed(x)] (period 2 T):
// position i = (t + s) mod 2 T reads x_i for i < T and x_{2 T - 1 - i} otherwise (_shift_gather with mirror=True).
void circular_shift(const int32_t* bins, int64_t n, int64_t T, int64_t K, const int64_t* offsets, int32_t* out,
                    bool mirror) {
    run_parallel(n, 16, [&](int64_t first, int64_t last, int64_t) {
        for (int64_t g = first; g < last; ++g) {
            const int64_t s = offsets[g];
            const int32_t* x = bins + g * T * K;
            int32_t* y = out + g * T * K;
            for (int64_t t = 0; t < T; ++t) {
                int64_t idx;
                if (mirror) {
                    idx = (t + s) % (2 * T);
                    if (idx < 0) idx += 2 * T;
                    if (idx >= T) idx = 2 * T - 1 - idx;
                } else {
                    idx = (t + s) % T;
                    if (idx < 0) idx += T;
                }
                for (int64_t k = 0; k < K; ++k) y[t * K + k] = x[idx * K + k];
            }
        }
    });
}

// The number of sorted values at or below v (std::upper_bound) through buckets: bucket(x) is non-decreasing in x
// (a subtraction and a multiplication by a positive constant, both rounded monotonically, then truncation and
// clamping), so every value of a lower bucket is below v and every value of a higher bucket is above v; only the
// bucket of v is searched. The counts equal those of std::upper_bound for every v.
class RankTable {
public:
    RankTable(const double* sorted, int64_t size) : q_(sorted), size_(size) {
        if (size_ == 0) return;
        // the buckets span the values between the 1/1024 and 1 - 1/1024 quantiles; the tails share the end buckets
        lo_ = q_[size_ >> 10];
        hi_ = q_[size_ - 1 - (size_ >> 10)];
        int64_t buckets = 1;
        while (buckets * 2 <= size_ / kValuesPerBucket) buckets *= 2;
        scale_ = static_cast<double>(buckets) / (hi_ - lo_);
        // offsets of 32 bits: a stratum of 2^32 values or more is searched whole
        const bool fits = size_ <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        buckets_ = (hi_ > lo_ && std::isfinite(scale_) && fits) ? buckets : 1;
        if (buckets_ == 1) return;
        start_.assign(static_cast<size_t>(buckets_) + 1, static_cast<uint32_t>(size_));
        int64_t next = 0;
        for (int64_t i = 0; i < size_; ++i) {
            const int64_t b = bucket(q_[i]);
            while (next <= b) start_[static_cast<size_t>(next++)] = static_cast<uint32_t>(i);
        }
    }

    // the number of values below v (std::lower_bound), the same way
    int64_t count_below(double v) const {
        if (v != v) return 0;   // std::lower_bound of NaN: no value compares below it
        if (buckets_ == 1) return std::lower_bound(q_, q_ + size_, v) - q_;
        const int64_t b = bucket(v);
        int64_t i = start_[static_cast<size_t>(b)];
        const int64_t end = start_[static_cast<size_t>(b) + 1];
        if (end - i > 16) return std::lower_bound(q_ + i, q_ + end, v) - q_;
        while (i < end && q_[i] < v) ++i;
        return i;
    }

    int64_t count_at_or_below(double v) const {
        if (v != v) return size_;   // std::upper_bound of NaN: no value compares above it
        if (buckets_ == 1) return std::upper_bound(q_, q_ + size_, v) - q_;
        const int64_t b = bucket(v);
        int64_t i = start_[static_cast<size_t>(b)];
        const int64_t end = start_[static_cast<size_t>(b) + 1];
        if (end - i > 16) return std::upper_bound(q_ + i, q_ + end, v) - q_;
        while (i < end && q_[i] <= v) ++i;
        return i;
    }

private:
    static constexpr int64_t kValuesPerBucket = 2;

    int64_t bucket(double v) const {
        if (buckets_ == 1 || !(v > lo_)) return 0;
        if (v >= hi_) return buckets_ - 1;
        return std::min<int64_t>(buckets_ - 1, static_cast<int64_t>((v - lo_) * scale_));
    }

    const double* q_;
    int64_t size_;
    double lo_ = 0.0, hi_ = 0.0, scale_ = 0.0;
    int64_t buckets_ = 1;
    std::vector<uint32_t> start_;
};

// The tie threshold of a surrogate value v (_count_threshold of tenex.inference.surrogate_testing): v - 2^-19 |v| in
// double, rounded to float.
inline float tie_threshold(float value) {
    const double wide = static_cast<double>(value);
    return static_cast<float>(wide - 1.9073486328125e-06 * std::fabs(wide));
}

// At least max(min_distinct, 2) distinct values among the S surrogate values of column j, counted on the sorted
// values with the tie rule of the Monte Carlo count (_tie_distinct): a value is new when the value below it is below
// its tie threshold, so values equal in exact arithmetic that float32 rounds apart count once. A pair with one such
// value has no spread.
bool enough_distinct(const float* values, int64_t S, int64_t stride, int64_t min_distinct, std::vector<float>& sorted) {
    sorted.resize(static_cast<size_t>(S));
    for (int64_t k = 0; k < S; ++k) sorted[static_cast<size_t>(k)] = values[k * stride];
    std::sort(sorted.begin(), sorted.end());
    const int64_t needed = std::max<int64_t>(min_distinct, 2);
    int64_t distinct = S > 0 ? 1 : 0;
    for (int64_t k = 1; k < S && distinct < needed; ++k)
        if (sorted[static_cast<size_t>(k - 1)] < tie_threshold(sorted[static_cast<size_t>(k)])) ++distinct;
    return distinct >= needed;
}

// Sorted observed values of the strata counted in one pass of the second sweep (consecutive strata up to about
// this many values, or one larger stratum): their values, rank tables and counters stay in the caches.
constexpr int64_t kGroupValues = int64_t{1} << 20;

// The extreme tail of the pooled null (_tail_counts and _tail_p_values of tenex.inference.surrogate_testing): the pooled
// values from 0 on of every stratum in cells of width 1 / kTailGrid (from kTailCells / kTailGrid = 256 on in the last
// cell), and for a pair above every pooled value of its stratum the p-value of an exponential tail fitted to at least
// kTailExceedances of the largest pooled values, with the same operations in the same order and the exp of the C
// library.
constexpr int64_t kTailGrid = 16;
constexpr int64_t kTailCells = 4096;
constexpr int64_t kTailExceedances = 250;

int64_t tail_cell(double v) {
    const double cell = std::floor(v * static_cast<double>(kTailGrid));
    return cell < static_cast<double>(kTailCells) ? static_cast<int64_t>(cell) : kTailCells;
}

struct PoolTail {
    bool fitted = false;
    double floor_p = 1.0;
    double lead = 0.0;
    double u = 0.0;
    double scale = 1.0;
};

PoolTail fit_pool_tail(const int64_t* cells, int64_t n_pool) {
    PoolTail tail;
    tail.floor_p = 1.0 / (1.0 + static_cast<double>(n_pool));
    if (cells[kTailCells] > 0) return tail;
    std::vector<int64_t> at_or_above(static_cast<size_t>(kTailCells) + 2, 0);
    for (int64_t i = kTailCells; i >= 0; --i) at_or_above[i] = at_or_above[i + 1] + cells[i];
    if (at_or_above[0] < kTailExceedances) return tail;
    int64_t t = kTailCells;
    while (at_or_above[t] < kTailExceedances) --t;
    int64_t rest = 0;
    for (int64_t i = t + 1; i <= kTailCells; ++i) rest += at_or_above[i];
    const int64_t c = at_or_above[t];
    tail.fitted = true;
    tail.scale = static_cast<double>(c + 2 * rest) / (2.0 * static_cast<double>(kTailGrid) * static_cast<double>(c));
    tail.u = static_cast<double>(t) / static_cast<double>(kTailGrid);
    tail.lead = static_cast<double>(c) / (1.0 + static_cast<double>(n_pool));
    return tail;
}

float pool_tail_pvalue(double z, const PoolTail& tail) {
    if (!tail.fitted) return static_cast<float>(tail.floor_p);
    const double fitted = tail.lead * gaussian_te::fixed_math::exp(-(z - tail.u) / tail.scale);
    const double smallest = static_cast<double>(std::numeric_limits<float>::denorm_min());  // never 0
    return static_cast<float>(std::min(tail.floor_p, std::max(smallest, fitted)));
}

std::vector<torch::Tensor> surrogate_pooled_cpu(torch::Tensor bins, torch::Tensor counts, int64_t tau,
                                               bool libm_log2, const torch::Tensor& offsets,
                                               const torch::Tensor& observed, const torch::Tensor& tested,
                                               const torch::Tensor& key, const torch::Tensor& edges,
                                               int64_t min_distinct, int64_t tile_pairs,
                                               std::optional<std::vector<torch::Tensor>> series_tensors,
                                               uint64_t seed, bool mirror,
                                               std::optional<torch::Tensor> guard_tables) {
    TORCH_CHECK(bins.device().is_cpu() && bins.dim() == 3 && c10::isIntegralType(bins.scalar_type(), false),
                "bins must be an (n, T, K) integer CPU tensor");
    const int64_t n = bins.size(0), T = bins.size(1), K = bins.size(2);
    TORCH_CHECK(n >= 2, "at least two variables");
    TORCH_CHECK(offsets.device().is_cpu() && offsets.scalar_type() == torch::kInt64 && offsets.dim() == 2 &&
                offsets.size(1) == n, "offsets must be an (S, n) int64 CPU tensor");
    const int64_t S = offsets.size(0);
    TORCH_CHECK(S >= 3, "the pooled null needs at least 3 surrogates");
    TORCH_CHECK(observed.scalar_type() == torch::kFloat32 && observed.dim() == 2 && observed.size(0) == n &&
                observed.size(1) == n, "observed must be an (n, n) float32 tensor");
    TORCH_CHECK(tested.scalar_type() == torch::kBool && tested.dim() == 2 && tested.size(0) == n &&
                tested.size(1) == n, "tested must be an (n, n) bool tensor");
    TORCH_CHECK(key.scalar_type() == torch::kFloat64 && key.numel() == n, "key must hold one float64 per variable");
    TORCH_CHECK(edges.scalar_type() == torch::kFloat64 && edges.dim() == 1 && edges.numel() >= 2,
                "edges must be a float64 vector");
    const torch::Tensor obs_t = observed.contiguous(), tested_t = tested.contiguous(), key_t = key.contiguous();
    const torch::Tensor edges_t = edges.contiguous(), off_t = offsets.contiguous();
    const float* obs = obs_t.data_ptr<float>();
    const bool* is_tested = tested_t.data_ptr<bool>();
    const double* key_v = key_t.data_ptr<double>();
    const double* edge = edges_t.data_ptr<double>();
    const int64_t n_strata = edges_t.numel() - 1;
    const int64_t* off = off_t.data_ptr<int64_t>();
    const torch::Tensor base = bins.contiguous().to(torch::kInt32);
    const int32_t* base_bins = base.data_ptr<int32_t>();
    // Several series (series_tensors: the bins of all samples, then first, length, guard and counted of every series
    // and the series and the position of every pair column, int64): `bins` hold the bins of the L = T / 2 lag pairs and
    // surrogate k rotates every source within each series (series_shift, seed the seed of the test).
    std::vector<torch::Tensor> series_held;
    SeriesRows series;
    const bool several = series_tensors.has_value();
    TORCH_CHECK(!(several && mirror), "the mirrored window of several series runs on the established path");
    // The symmetric guard of the pooled null of a shift of one series (tenex.inference.surrogate_testing
    // ._SymmetricGuard): guard_tables (3, n, S) int64, for variable v and surrogate k the sorted position of the first
    // offset of the window W_k, the size of W_k, and (row 0) the surrogate at every sorted position.
    const bool guarded = guard_tables.has_value();
    TORCH_CHECK(!(guarded && several), "the symmetric guard applies to one series");
    torch::Tensor guard_held;
    const int64_t* guard_order = nullptr;
    const int64_t* guard_start = nullptr;
    const int64_t* guard_length = nullptr;
    if (guarded) {
        guard_held = guard_tables->contiguous().to(torch::kInt64);
        TORCH_CHECK(guard_held.dim() == 3 && guard_held.size(0) == 3 && guard_held.size(1) == n &&
                    guard_held.size(2) == S, "guard_tables must be a (3, n, S) int64 tensor");
        guard_order = guard_held.data_ptr<int64_t>();
        guard_start = guard_order + n * S;
        guard_length = guard_start + n * S;
    }
    if (several) {
        TORCH_CHECK(series_tensors->size() == 7, "series must hold the samples and six int64 vectors");
        // (the samples, then first, length, guard, counted, and the series and the position of every pair column)
        series_held.push_back((*series_tensors)[0].contiguous().to(torch::kInt32));
        for (size_t at = 1; at < 7; ++at) series_held.push_back((*series_tensors)[at].contiguous().to(torch::kInt64));
        const torch::Tensor& samples = series_held[0];
        TORCH_CHECK(samples.dim() == 3 && samples.size(0) == n && samples.size(2) == K && T % 2 == 0 &&
                    series_held[5].numel() == T / 2 && series_held[6].numel() == T / 2,
                    "series: the samples (n, W, K) and one series and position for each of the L = T / 2 pairs");
        series.samples = samples.data_ptr<int32_t>();
        series.width = samples.size(1);
        series.n_series = series_held[1].numel();
        series.first = series_held[1].data_ptr<int64_t>();
        series.length = series_held[2].data_ptr<int64_t>();
        series.guard = series_held[3].data_ptr<int64_t>();
        series.counted = series_held[4].data_ptr<int64_t>();
        series.pair_series = series_held[5].data_ptr<int64_t>();
        series.pair_position = series_held[6].data_ptr<int64_t>();
    }
    // Surrogate k of a pair: the TE of its source rotated by the offset of the source in k to its unshifted target.
    // The bins of 2 n rows hold the observed genes and then the rotated ones; a tile computes the pairs
    // (target, n + source) of its pair-free positions.
    auto pair_bins = torch::empty({2 * n, T, K}, torch::dtype(torch::kInt32));
    std::copy(base_bins, base_bins + n * T * K, pair_bins.data_ptr<int32_t>());
    const torch::Tensor pair_counts = torch::cat({counts, counts});
    const int64_t pairs = n * (n - 1);
    const int64_t tile = std::max<int64_t>(1, std::min(pairs, tile_pairs));
    const int64_t n_tiles = (pairs + tile - 1) / tile;
    const double N = static_cast<double>(S);

    auto mean_out = torch::zeros({n, n}, torch::dtype(torch::kFloat32));
    auto std_out = torch::zeros({n, n}, torch::dtype(torch::kFloat32));
    auto p_out = torch::ones({n, n}, torch::dtype(torch::kFloat32));
    float* mean_m = mean_out.data_ptr<float>();
    float* std_m = std_out.data_ptr<float>();
    float* p_m = p_out.data_ptr<float>();

    auto source_target = [n](int64_t p, int64_t& source, int64_t& target) {
        target = p / (n - 1);
        const int64_t local = p % (n - 1);
        source = local + (local >= target ? 1 : 0);
    };
    // _pair_strata: clip(searchsorted(edges, min(key[src], key[tgt]), right) - 1, 0, n_strata - 1)
    auto stratum_of = [&](int64_t source, int64_t target) {
        const double kk = std::min(key_v[source], key_v[target]);
        const int64_t pos = std::upper_bound(edge, edge + n_strata + 1, kk) - edge;
        return std::min<int64_t>(std::max<int64_t>(pos - 1, 0), n_strata - 1);
    };

    // the tested pairs in pair-free order (their slots): the pair index itself when every pair is tested
    int64_t n_tested = 0;
    for (int64_t p = 0; p < pairs; ++p) {
        int64_t source, target;
        source_target(p, source, target);
        n_tested += is_tested[source * n + target] ? 1 : 0;
    }
    const bool every_pair = n_tested == pairs;
    const bool wide_slots = n_tested > std::numeric_limits<int32_t>::max();
    std::vector<int32_t> slot32;
    std::vector<int64_t> slot64;
    if (!every_pair) {
        if (wide_slots) slot64.assign(static_cast<size_t>(pairs), -1);
        else slot32.assign(static_cast<size_t>(pairs), -1);
        int64_t next = 0;
        for (int64_t p = 0; p < pairs; ++p) {
            int64_t source, target;
            source_target(p, source, target);
            if (!is_tested[source * n + target]) continue;
            if (wide_slots) slot64[p] = next++;
            else slot32[p] = static_cast<int32_t>(next++);
        }
    }
    auto slot_of = [&](int64_t p) -> int64_t {
        if (every_pair) return p;
        return wide_slots ? slot64[p] : slot32[p];
    };
    // the observed z-score of every tested pair and whether the pair can be standardized
    std::vector<double> z_obs(static_cast<size_t>(n_tested));
    std::vector<uint8_t> ok(static_cast<size_t>(n_tested));

    std::vector<float> values(static_cast<size_t>(S * tile));
    auto fill_tile = [&](int64_t p0, int64_t count) {
        auto tile_pairs = torch::empty({count, 2}, torch::dtype(torch::kInt64));
        int64_t* tp = tile_pairs.data_ptr<int64_t>();
        for (int64_t j = 0; j < count; ++j) {
            int64_t source, target;
            source_target(p0 + j, source, target);
            tp[2 * j] = target;
            tp[2 * j + 1] = n + source;
        }
        for (int64_t k = 0; k < S; ++k) {
            if (several) {
                series_shift(series, base_bins, n, T / 2, K, surrogate_key(seed, static_cast<uint64_t>(k)),
                             pair_bins.data_ptr<int32_t>() + n * T * K);
            } else {
                circular_shift(base_bins, n, T, K, off + k * n, pair_bins.data_ptr<int32_t>() + n * T * K, mirror);
            }
            const torch::Tensor te = compute(pair_bins, pair_counts, tile_pairs, tau, 0, -1, libm_log2);
            std::copy(te.data_ptr<float>(), te.data_ptr<float>() + count, values.data() + k * tile);
        }
    };
    // _pooled_p_values: acc = s0 + s1 + ...; m = acc / N; squares about m from (s0 - m)^2 (in sweep 1 and again in
    // sweep 2, the same operations on the same values)
    auto pooled_moments = [&](int64_t j, double& m, double& sq) {
        double acc = static_cast<double>(values[j]);
        for (int64_t k = 1; k < S; ++k) acc += static_cast<double>(values[k * tile + j]);
        m = acc / N;
        const double d0 = static_cast<double>(values[j]) - m;
        sq = d0 * d0;
        for (int64_t k = 1; k < S; ++k) {
            const double d = static_cast<double>(values[k * tile + j]) - m;
            sq += d * d;
        }
    };

    // sweep 1: moments of every pair; for the tested pairs the distinct-value test and the observed z-score
    for (int64_t t0 = 0; t0 < n_tiles; ++t0) {
        const int64_t p0 = t0 * tile, count = std::min(tile, pairs - p0);
        fill_tile(p0, count);
        run_parallel(count, 1024, [&](int64_t first, int64_t last, int64_t) {
            std::vector<float> seen;
            for (int64_t j = first; j < last; ++j) {
                const int64_t p = p0 + j;
                int64_t source, target;
                source_target(p, source, target);
                // established path: sum += te_k and sum_sq += te_k^2 over k (float64 from 0), then
                // mean = float32(sum / S), std = float32(sqrt(max(sum_sq / S - (sum / S)^2, 0) * S / (S - 1))),
                // and std = 0 when every value is the same (no spread)
                double sum = 0.0, sum_sq = 0.0;
                float smallest = values[j], largest = values[j];
                for (int64_t k = 0; k < S; ++k) {
                    const float value = values[k * tile + j];
                    const double v = static_cast<double>(value);
                    sum = sum + v;
                    sum_sq = sum_sq + v * v;
                    smallest = std::min(smallest, value);
                    largest = std::max(largest, value);
                }
                const double m_all = sum / N;
                const double var = sum_sq / N - m_all * m_all;
                mean_m[source * n + target] = static_cast<float>(m_all);
                std_m[source * n + target] = N > 1.0 && smallest != largest
                    ? static_cast<float>(std::sqrt((var < 0.0 ? 0.0 : var) * (N / (N - 1.0)))) : 0.0f;
                const int64_t slot = slot_of(p);
                if (slot < 0) continue;
                double m, sq;
                pooled_moments(j, m, sq);
                const bool good = (sq > 0.0) && enough_distinct(values.data() + j, S, tile, min_distinct, seen);
                ok[slot] = good ? 1 : 0;
                const double sd = std::sqrt(sq / (N - 1.0));
                z_obs[slot] = good ? (static_cast<double>(obs[source * n + target]) - m) / sd
                                   : -std::numeric_limits<double>::infinity();
            }
        });
    }
    // observed z-scores of each stratum, sorted, in one array (stratum g at q[begin[g], begin[g + 1]))
    std::vector<int64_t> begin(static_cast<size_t>(n_strata) + 1, 0);
    for (int64_t p = 0; p < pairs; ++p) {
        const int64_t slot = slot_of(p);
        if (slot < 0 || !ok[slot]) continue;
        int64_t source, target;
        source_target(p, source, target);
        ++begin[static_cast<size_t>(stratum_of(source, target)) + 1];
    }
    for (int64_t g = 0; g < n_strata; ++g) begin[g + 1] += begin[g];
    std::vector<double> q(static_cast<size_t>(begin[n_strata]));
    {
        std::vector<int64_t> at(begin.begin(), begin.end() - 1);
        for (int64_t p = 0; p < pairs; ++p) {
            const int64_t slot = slot_of(p);
            if (slot < 0 || !ok[slot]) continue;
            int64_t source, target;
            source_target(p, source, target);
            q[static_cast<size_t>(at[static_cast<size_t>(stratum_of(source, target))]++)] = z_obs[slot];
        }
    }
    run_parallel(n_strata, 1, [&](int64_t first, int64_t last, int64_t) {
        for (int64_t g = first; g < last; ++g) std::sort(q.begin() + begin[g], q.begin() + begin[g + 1]);
    });
    std::vector<RankTable> rank;
    rank.reserve(static_cast<size_t>(n_strata));
    for (int64_t g = 0; g < n_strata; ++g) rank.emplace_back(q.data() + begin[g], begin[g + 1] - begin[g]);
    // sweep 2: every pooled value adds one to the observed values at or below it (the hits of searchsorted); the
    // hits of stratum g at hits[begin[g] + g + i], i = 0 .. size_g. The strata run in groups of consecutive strata
    // (each group about kGroupValues sorted values, or one stratum), one group after another: all threads count the
    // pooled values of the pairs of that group, each thread with its own counters, added up after the group. The
    // sorted values, the rank tables and the counters of a group stay in the caches; the counts do not depend on
    // the grouping or the order.
    std::vector<int64_t> hits(static_cast<size_t>(begin[n_strata] + n_strata), 0);
    // the tail cells of stratum g at tail[g * (kTailCells + 1) ...]
    std::vector<int64_t> tail(static_cast<size_t>(n_strata * (kTailCells + 1)), 0);
    const double inf = std::numeric_limits<double>::infinity();
    const int64_t workers = std::max<int64_t>(1, at::get_num_threads());
    std::vector<int64_t> groups{0};   // group i: strata groups[i] .. groups[i + 1] - 1
    for (int64_t g = 0, values_in_group = 0; g < n_strata; ++g) {
        const int64_t size = begin[g + 1] - begin[g];
        if (values_in_group > 0 && values_in_group + size > kGroupValues) {
            groups.push_back(g);
            values_in_group = 0;
        }
        values_in_group += size;
    }
    groups.push_back(n_strata);
    auto count_group = [&](auto zero, int64_t g0, int64_t g1, int64_t p0, int64_t count) {
        using Counter = decltype(zero);
        const int64_t offset = begin[g0] + g0, length = begin[g1] + g1 - offset;
        std::vector<std::vector<Counter>> local(static_cast<size_t>(workers));
        std::vector<std::vector<int64_t>> local_tail(static_cast<size_t>(workers));
        run_parallel(count, 4096, [&](int64_t first, int64_t last, int64_t worker) {
            std::vector<Counter>& mine = local[static_cast<size_t>(worker)];
            mine.assign(static_cast<size_t>(length), 0);
            std::vector<int64_t>& my_tail = local_tail[static_cast<size_t>(worker)];
            my_tail.assign(static_cast<size_t>((g1 - g0) * (kTailCells + 1)), 0);
            std::vector<double> centered;
            for (int64_t j = first; j < last; ++j) {
                const int64_t p = p0 + j;
                const int64_t slot = slot_of(p);
                if (slot < 0 || !ok[slot]) continue;
                int64_t source, target;
                source_target(p, source, target);
                const int64_t g = stratum_of(source, target);
                if (g < g0 || g >= g1) continue;
                const RankTable& table = rank[static_cast<size_t>(g)];
                Counter* hit = mine.data() + (begin[g] + g - offset);
                double m, sq;
                pooled_moments(j, m, sq);
                if (guarded) {
                    // _SymmetricGuard.values: the float32 of z_k, no tail beyond the pool
                    centered.resize(static_cast<size_t>(S));
                    for (int64_t k = 0; k < S; ++k) centered[k] = static_cast<double>(values[k * tile + j]) - m;
                    double E = centered[0];
                    for (int64_t k = 1; k < S; ++k) E += centered[k];
                    const double d = static_cast<double>(obs[source * n + target]) - m;
                    const double F = E + d;
                    const double G = sq + d * d;
                    const int64_t* order_v = guard_order + source * S;
                    const int64_t* start_v = guard_start + source * S;
                    const int64_t* length_v = guard_length + source * S;
                    for (int64_t k = 0; k < S; ++k) {
                        double A = 0.0, B = 0.0;
                        for (int64_t t = 0; t < length_v[k]; ++t) {
                            const double c = centered[order_v[(start_v[k] + t) % S]];
                            A = A + c;
                            B = B + c * c;
                        }
                        const double n_k = static_cast<double>(S - length_v[k] + 1);
                        const double s1 = F - A;
                        const double s2 = G - B;
                        const double mean = s1 / n_k;
                        double var = (s2 - s1 * mean) / (n_k - 1.0);
                        var = var < 0.0 ? 0.0 : var;
                        const double sd = std::sqrt(var);
                        const double z = n_k >= 2.0 && sd > 0.0 ? (centered[k] - mean) / sd : 0.0;
                        const double v = static_cast<double>(static_cast<float>(z));
                        ++hit[table.count_at_or_below(v)];
                    }
                    continue;
                }
                for (int64_t k = 0; k < S; ++k) {
                    const double s = static_cast<double>(values[k * tile + j]);
                    const double c = s - m;
                    const double m_l = m - c / (N - 1.0);
                    double r = sq - c * c * N / (N - 1.0);
                    r = r < 0.0 ? 0.0 : r;
                    const double sd_l = std::sqrt(r / (N - 2.0));
                    const double v = (s - m_l) / (sd_l > 0.0 ? sd_l : inf);
                    ++hit[table.count_at_or_below(v)];
                    if (v >= 0.0) ++my_tail[static_cast<size_t>((g - g0) * (kTailCells + 1) + tail_cell(v))];
                }
            }
        });
        int64_t* total = hits.data() + offset;
        run_parallel(length, 1 << 16, [&](int64_t first, int64_t last, int64_t) {
            for (const auto& mine : local)
                if (!mine.empty())
                    for (int64_t i = first; i < last; ++i) total[i] += static_cast<int64_t>(mine[i]);
        });
        int64_t* tail_total = tail.data() + g0 * (kTailCells + 1);
        for (const auto& mine : local_tail)
            for (size_t i = 0; i < mine.size(); ++i) tail_total[i] += mine[i];
    };
    for (int64_t t0 = 0; t0 < n_tiles; ++t0) {
        const int64_t p0 = t0 * tile, count = std::min(tile, pairs - p0);
        if (n_tiles > 1) fill_tile(p0, count);
        for (size_t i = 0; i + 1 < groups.size(); ++i) {
            const int64_t g0 = groups[i], g1 = groups[i + 1];
            const int64_t values_in_group = begin[g1] - begin[g0];
            if (values_in_group == 0) continue;   // no standardized pair in these strata
            // 32-bit counters while no count of a thread can reach 2^32 (S values for each pair of the group)
            if (S * values_in_group < (int64_t{1} << 32)) count_group(uint32_t{0}, g0, g1, p0, count);
            else count_group(int64_t{0}, g0, g1, p0, count);
        }
    }
    std::vector<float>().swap(values);
    // in place: the hits of the i-th smallest observed value become its ge = n_pool - (pooled values below it)
    for (int64_t g = 0; g < n_strata; ++g) {
        const int64_t size = begin[g + 1] - begin[g];
        int64_t* hit = hits.data() + begin[g] + g;
        int64_t below = 0;
        for (int64_t i = 0; i < size; ++i) {
            below += hit[i];
            hit[i] = size * S - below;
        }
    }
    // p = (1 + ge) / (1 + n_pool) of every standardized tested pair, group by group; a pair above every pooled value
    // (ge = 0) gets the p-value of the fitted tail of its stratum
    std::vector<PoolTail> tails(static_cast<size_t>(n_strata));
    for (int64_t g = 0; g < n_strata; ++g) {
        tails[static_cast<size_t>(g)] = fit_pool_tail(tail.data() + g * (kTailCells + 1), (begin[g + 1] - begin[g]) * S);
    }
    for (size_t i = 0; i + 1 < groups.size(); ++i) {
        const int64_t g0 = groups[i], g1 = groups[i + 1];
        if (begin[g1] == begin[g0]) continue;
        run_parallel(pairs, 4096, [&](int64_t first, int64_t last, int64_t) {
            for (int64_t p = first; p < last; ++p) {
                const int64_t slot = slot_of(p);
                if (slot < 0 || !ok[slot]) continue;
                int64_t source, target;
                source_target(p, source, target);
                const int64_t g = stratum_of(source, target);
                if (g < g0 || g >= g1) continue;
                const int64_t size = begin[g + 1] - begin[g];
                const int64_t* hit = hits.data() + begin[g] + g;
                // the position of this observed value among the sorted ones (std::lower_bound): any equal value
                // gives the same ge
                const int64_t ge = hit[rank[static_cast<size_t>(g)].count_below(z_obs[slot])];
                const double n_pool = static_cast<double>(size * S);
                p_m[source * n + target] = ge == 0 ? pool_tail_pvalue(z_obs[slot], tails[static_cast<size_t>(g)])
                                                   : static_cast<float>((1.0 + static_cast<double>(ge)) / (1.0 + n_pool));
            }
        });
    }
    return {mean_out, std_out, p_out};
}

// The exact order of surrogate TE values in the tie band of the Monte Carlo count. Entry e names a source, a target
// and the time index of a surrogate of the source (mode 0: the rotation (t + s) mod T by shifts[e], mode 1: the
// window of the mirrored series [x, reversed(x)] at offset shifts[e], mode 2: row rows[e] of table). The result is
// the sign of TE(surrogate source -> target) - TE(source -> target) in exact arithmetic: 1 above, 0 equal, -1
// below, 2 not decided (the caller decides it with more digits). With E(c) the sum of c log2 c over the cells of a
// count table, N TE = E3 + E1 - E2a - E2b, and the target counts E1 and E2a are the same for the two series, so the
// sign is that of D = (E3 - E2b)(surrogate) - (E3 - E2b)(observed). D is summed in long double with a bound of its
// rounding error. Within the bound, D is sum_p a_p log2 p with integer a_p (c log2 c is c sum e_p log2 p over the
// prime factors p^e_p of c): 0 exactly when every a_p is 0 (the logarithms of the primes are linearly independent
// over the rationals), else summed again with a bound of its own.
struct ExactTerms {
    std::vector<int64_t> counts;     // the count of every occupied cell
    std::vector<int8_t> weights;     // +1 for a (future, past, source) cell, -1 for a (past, source) cell
    long double value = 0.0L;        // sum of weight c log2 c
    long double magnitude = 0.0L;    // sum of c log2 c
};

// Read-only tables of one call: the smallest prime factor and c log2 c of every count up to the number of samples
// (20 bytes a sample; no count is larger, so none takes the trial division or the log2 call).
struct ExactTables {
    explicit ExactTables(int64_t samples) {
        const int64_t sieve = samples;
        smallest.assign(static_cast<size_t>(sieve + 1), 0);
        for (int64_t p = 2; p <= sieve; ++p) {
            if (smallest[p]) continue;
            for (int64_t q = p; q <= sieve; q += p) if (!smallest[q]) smallest[q] = static_cast<int32_t>(p);
        }
        const int64_t cached = samples;
        g.assign(static_cast<size_t>(cached + 1), 0.0L);
        for (int64_t c = 2; c <= cached; ++c) g[c] = static_cast<long double>(c) * std::log2(static_cast<long double>(c));
    }
    long double c_log2_c(int64_t c) const {
        if (c < static_cast<int64_t>(g.size())) return g[c];
        return static_cast<long double>(c) * std::log2(static_cast<long double>(c));
    }
    int64_t smallest_factor(int64_t c) const {
        if (c < static_cast<int64_t>(smallest.size())) return smallest[c];
        for (int64_t p = 2; p * p <= c; ++p) if (c % p == 0) return p;
        return c;
    }
    std::vector<int32_t> smallest;
    std::vector<long double> g;
};

// The workspace of one worker.
class ExactOrder {
public:
    ExactOrder(const ExactTables& tables, const int32_t* bins, int64_t T, int64_t K, int64_t tau)
        : tables_(tables), bins_(bins), T_(T), K_(K), tau_(tau), L_(T - tau) {}

    // The terms of the table of target row `target` (bins bt) and source row `source` (bins bs), the source read at
    // the time index of `index` (time t of the series is source time index(t)), from `source_row` (a row of K
    // components for each time index) when it is given.
    template <typename Index>
    void terms(int64_t target, int64_t source, int64_t bt, int64_t bs, Index index, ExactTerms& out,
               const int32_t* source_row = nullptr) {
        out.counts.clear();
        out.weights.clear();
        out.value = 0.0L;
        out.magnitude = 0.0L;
        const int32_t* tb = bins_ + target * T_ * K_;
        const int32_t* sb = source_row != nullptr ? source_row : bins_ + source * T_ * K_;
        const int64_t cells3 = bt * bt * bs, cells2 = bt * bs;
        if (cells3 <= (int64_t{1} << 22)) {
            if (static_cast<int64_t>(c3_.size()) < cells3) c3_.assign(static_cast<size_t>(cells3), 0);
            if (static_cast<int64_t>(c2_.size()) < cells2) c2_.assign(static_cast<size_t>(cells2), 0);
            touched3_.clear();
            touched2_.clear();
            for (int64_t t = 0; t < L_; ++t) {
                const int64_t at = index(t);
                for (int64_t c = 0; c < K_; ++c) {
                    const int64_t f = tb[(t + tau_) * K_ + c], p = tb[t * K_ + c], s = sb[at * K_ + c];
                    const int64_t k3 = (f * bt + p) * bs + s, k2 = p * bs + s;
                    if (c3_[k3]++ == 0) touched3_.push_back(k3);
                    if (c2_[k2]++ == 0) touched2_.push_back(k2);
                }
            }
            for (const int64_t k3 : touched3_) { add(out, c3_[k3], 1); c3_[k3] = 0; }
            for (const int64_t k2 : touched2_) { add(out, c2_[k2], -1); c2_[k2] = 0; }
        } else {
            codes3_.clear();
            codes2_.clear();
            for (int64_t t = 0; t < L_; ++t) {
                const int64_t at = index(t);
                for (int64_t c = 0; c < K_; ++c) {
                    const int64_t f = tb[(t + tau_) * K_ + c], p = tb[t * K_ + c], s = sb[at * K_ + c];
                    codes3_.push_back((f * bt + p) * bs + s);
                    codes2_.push_back(p * bs + s);
                }
            }
            runs(codes3_, out, 1);
            runs(codes2_, out, -1);
        }
    }

    // The sign of TE(surrogate) - TE(observed) from their terms (see above).
    int8_t order(const ExactTerms& surrogate, const ExactTerms& observed) {
        const long double unit = std::numeric_limits<long double>::epsilon() / 2;
        const long double terms = static_cast<long double>(surrogate.counts.size() + observed.counts.size());
        const long double difference = surrogate.value - observed.value;
        // every c log2 c within 8 units of its value, the two sums within (terms) units of their magnitudes, the
        // difference one rounding: a bound with a margin of a tenth
        const long double bound = 1.1L * (terms + 10.0L) * unit * (surrogate.magnitude + observed.magnitude);
        if (difference > bound) return 1;
        if (difference < -bound) return -1;
        // the integer coefficients of log2 p: (p, contribution) of every prime factor of every count, summed by prime
        factors_.clear();
        auto factor = [&](const ExactTerms& of, int64_t sign) {
            for (size_t i = 0; i < of.counts.size(); ++i) {
                int64_t c = of.counts[i];
                const int64_t scale = sign * of.weights[i] * of.counts[i];
                while (c > 1) {
                    const int64_t p = tables_.smallest_factor(c);
                    int64_t e = 0;
                    while (c % p == 0) { c /= p; ++e; }
                    factors_.emplace_back(p, scale * e);
                }
            }
        };
        factor(surrogate, 1);
        factor(observed, -1);
        std::sort(factors_.begin(), factors_.end());
        long double value = 0.0L, magnitude = 0.0L;
        int64_t nonzero = 0;
        for (size_t begin = 0; begin < factors_.size();) {
            size_t end = begin;
            int64_t a = 0;
            while (end < factors_.size() && factors_[end].first == factors_[begin].first) a += factors_[end++].second;
            if (a != 0) {
                ++nonzero;
                const long double term = static_cast<long double>(a) *
                                         std::log2(static_cast<long double>(factors_[begin].first));
                value += term;
                magnitude += std::fabs(term);
            }
            begin = end;
        }
        if (nonzero == 0) return 0;
        const long double exact_bound = 1.1L * (static_cast<long double>(nonzero) + 10.0L) * unit * magnitude;
        if (value > exact_bound) return 1;
        if (value < -exact_bound) return -1;
        return 2;
    }

private:
    void add(ExactTerms& out, int64_t c, int8_t w) {
        out.counts.push_back(c);
        out.weights.push_back(w);
        const long double gc = tables_.c_log2_c(c);
        out.value += w > 0 ? gc : -gc;
        out.magnitude += gc;
    }

    void runs(std::vector<int64_t>& codes, ExactTerms& out, int8_t w) {
        std::sort(codes.begin(), codes.end());
        for (size_t begin = 0; begin < codes.size();) {
            size_t end = begin + 1;
            while (end < codes.size() && codes[end] == codes[begin]) ++end;
            add(out, static_cast<int64_t>(end - begin), w);
            begin = end;
        }
    }

    const ExactTables& tables_;
    const int32_t* bins_;
    int64_t T_, K_, tau_, L_;
    std::vector<int32_t> c3_, c2_;
    std::vector<int64_t> touched3_, touched2_, codes3_, codes2_;
    std::vector<std::pair<int64_t, int64_t>> factors_;
};

torch::Tensor surrogate_exact_order_cpu(torch::Tensor bins, torch::Tensor counts, int64_t tau, torch::Tensor sources,
                                        torch::Tensor targets, int64_t mode, torch::Tensor shifts,
                                        torch::Tensor rows, torch::Tensor table,
                                        std::optional<torch::Tensor> source_bins) {
    TORCH_CHECK(bins.device().is_cpu() && bins.dim() == 3 && c10::isIntegralType(bins.scalar_type(), false),
                "bins must be an (n, T, K) integer CPU tensor");
    const int64_t n = bins.size(0), T = bins.size(1), K = bins.size(2);
    TORCH_CHECK(tau >= 1 && T - tau >= 1, "T - tau must be at least 1");
    TORCH_CHECK(counts.numel() == n, "counts must hold one bin count for each variable");
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode must be 0 (rotation), 1 (mirrored window) or 2 (index table)");
    const torch::Tensor base = bins.contiguous().to(torch::kInt32);
    const torch::Tensor count_t = counts.contiguous().to(torch::kInt64);
    const torch::Tensor source_t = sources.contiguous().to(torch::kInt64);
    const torch::Tensor target_t = targets.contiguous().to(torch::kInt64);
    const int64_t E = source_t.numel();
    TORCH_CHECK(target_t.numel() == E, "sources and targets must have the same length");
    torch::Tensor shift_t, row_t, table_t;
    if (mode < 2) {
        shift_t = shifts.contiguous().to(torch::kInt64);
        TORCH_CHECK(shift_t.numel() == E, "shifts must hold one offset for each entry");
    } else {
        row_t = rows.contiguous().to(torch::kInt64);
        table_t = table.contiguous().to(torch::kInt64);
        TORCH_CHECK(row_t.numel() == E && table_t.dim() == 2 && table_t.size(1) == T,
                    "rows must hold one row of the (R, T) index table for each entry");
    }
    // the sources of the index table read from other bins (n, Ts, K): the bins of all samples of a result of several
    // series, whose lag-pair bins are `bins`
    torch::Tensor source_base;
    int64_t source_time = T;
    if (source_bins.has_value()) {
        TORCH_CHECK(mode == 2, "source_bins applies to the index table (mode 2)");
        TORCH_CHECK(source_bins->device().is_cpu() && source_bins->dim() == 3 && source_bins->size(0) == n &&
                    source_bins->size(2) == K && c10::isIntegralType(source_bins->scalar_type(), false),
                    "source_bins must be an (n, Ts, K) integer CPU tensor with the variables and K of bins");
        source_base = source_bins->contiguous().to(torch::kInt32);
        source_time = source_base.size(1);
        const int64_t* entries = table_t.data_ptr<int64_t>();
        for (int64_t at = 0; at < table_t.numel(); ++at) {
            TORCH_CHECK(entries[at] >= 0 && entries[at] < source_time, "an index of the table is outside source_bins");
        }
    }
    const int32_t* source_values = source_base.defined() ? source_base.data_ptr<int32_t>() : nullptr;
    const int64_t* cnt = count_t.data_ptr<int64_t>();
    const int64_t* src = source_t.data_ptr<int64_t>();
    const int64_t* tgt = target_t.data_ptr<int64_t>();
    const int64_t* shift = mode < 2 ? shift_t.data_ptr<int64_t>() : nullptr;
    const int64_t* row = mode == 2 ? row_t.data_ptr<int64_t>() : nullptr;
    const int64_t* index_table = mode == 2 ? table_t.data_ptr<int64_t>() : nullptr;
    for (int64_t e = 0; e < E; ++e) {
        TORCH_CHECK(src[e] >= 0 && src[e] < n && tgt[e] >= 0 && tgt[e] < n && src[e] != tgt[e],
                    "every entry needs a source and a target of the bins, different from each other");
        TORCH_CHECK(mode == 2 ? (row[e] >= 0 && row[e] < table_t.size(0)) : true, "a row is outside the table");
    }
    auto out = torch::empty({E}, torch::dtype(torch::kInt8));
    int8_t* result = out.data_ptr<int8_t>();
    if (E == 0) return out;
    // the entries in (target, source) order, so that a worker computes the observed table of a pair once
    std::vector<int64_t> order(static_cast<size_t>(E));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return tgt[a] != tgt[b] ? tgt[a] < tgt[b] : src[a] < src[b];
    });
    const int32_t* bin_values = base.data_ptr<int32_t>();
    const ExactTables tables((T - tau) * K);
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), (E + 63) / 64));
    const int64_t chunk = (E + workers - 1) / workers;
    std::exception_ptr failure;
    std::mutex failure_mutex;
    auto work = [&](int64_t first, int64_t last) {
        try {
            ExactOrder exact(tables, bin_values, T, K, tau);
            ExactTerms observed, surrogate;
            int64_t observed_target = -1, observed_source = -1;
            for (int64_t at = first; at < last; ++at) {
                const int64_t e = order[at];
                const int64_t i = src[e], j = tgt[e], bt = cnt[j], bs = cnt[i];
                if (i != observed_source || j != observed_target) {
                    exact.terms(j, i, bt, bs, [](int64_t t) { return t; }, observed);
                    observed_source = i;
                    observed_target = j;
                }
                if (mode == 0) {
                    const int64_t s = ((shift[e] % T) + T) % T;
                    exact.terms(j, i, bt, bs, [&](int64_t t) { return (t + s) % T; }, surrogate);
                } else if (mode == 1) {
                    const int64_t s = ((shift[e] % (2 * T)) + 2 * T) % (2 * T);
                    exact.terms(j, i, bt, bs, [&](int64_t t) {
                        const int64_t x = (t + s) % (2 * T);
                        return x < T ? x : 2 * T - 1 - x;
                    }, surrogate);
                } else {
                    const int64_t* index = index_table + row[e] * T;
                    exact.terms(j, i, bt, bs, [&](int64_t t) { return index[t]; }, surrogate,
                                source_values != nullptr ? source_values + i * source_time * K : nullptr);
                }
                result[e] = exact.order(surrogate, observed);
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(failure_mutex);
            if (!failure) failure = std::current_exception();
        }
    };
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    for (int64_t w = 1; w < workers; ++w) {
        const int64_t first = w * chunk, last = std::min(E, first + chunk);
        if (first < last) tenex_threads::start(threads, work, first, last);
    }
    work(0, std::min(E, chunk));
    tenex_threads::join_all(threads);
    if (failure) std::rethrow_exception(failure);
    return out;
}
}  // namespace

#ifdef TENEX_APPLE_NETWORK
#include "apple_network.h"
#include "point_host.h"
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
#ifdef TENEX_APPLE_NETWORK
    module.def("apple_grouped_scores", &point_host::grouped_scores, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("point_host", &point_host::run, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("apple_binary_scores", &apple_te::binary_scores, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("apple_histogram_scores", &apple_te::histogram_scores, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("apple_packed_scores", &apple_te::packed_scores, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("apple_network", &apple_te::network, pybind11::call_guard<pybind11::gil_scoped_release>());
#endif
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(module);
    module.def("reduce_binary_counts", &reduce_binary_counts, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("reduce_joint_counts", &reduce_joint_counts, pybind11::call_guard<pybind11::gil_scoped_release>());
    if (!tnx_log2::rounds_products_separately()) {
        throw std::runtime_error("te_cpu was compiled with contraction of multiply-adds, which changes its log2 "
                                 "values: rebuild with -ffp-contract=off (/fp:strict)");
    }
    module.attr("_tenex_cpu_te_abi") = 1;
    module.attr("_tenex_torch_version") = TORCH_VERSION;
    module.def("thread_join_counts", [] { return tenex_threads::thread_join_counts(); },
               "The threads that the pools of this extension started and joined in this process so far, (started, joined): after a call that returned or raised, every started thread was joined (for the tests).");
#ifdef TENEX_METAL_AOT
    module.def("te_matrix_metal", &te_matrix_metal, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Native host preparation and Apple GPU transfer entropy in a single call.");
#endif
    module.def("te_matrix", [](torch::Tensor data, double kp, int64_t tau, int64_t bin_limit, int64_t bin_max_fix,
                               std::optional<torch::Tensor> sources, bool libm_log2,
                               std::optional<torch::Tensor> segments) {
        return te_matrix_cpu(data, kp, tau, bin_limit, bin_max_fix, sources ? *sources : torch::Tensor(), libm_log2,
                             segments ? *segments : torch::Tensor());
    }, pybind11::arg("data"), pybind11::arg("kp"), pybind11::arg("tau"), pybind11::arg("bin_limit"),
       pybind11::arg("bin_max_fix"), pybind11::arg("sources") = pybind11::none(), pybind11::arg("libm_log2") = false,
       pybind11::arg("segments") = pybind11::none(),
       pybind11::call_guard<pybind11::gil_scoped_release>(),
       "The TE matrix of FSBW-L bins of a contiguous (n, T) float32 CPU matrix in one call: (matrix [source, "
       "target], bins (n, T, 1), bins of every gene, bin_max_alg, bin_max, binning seconds, TE seconds), the "
       "values of TransferEntropyEngine.compute(backend='torch') on the CPU. segments (int64 series starts) takes "
       "the lag pairs within each series only.");
    module.def("compute", [](torch::Tensor bins, torch::Tensor pairs, torch::Tensor counts, int64_t tau,
                             bool libm_log2) {
        return compute(bins, counts, pairs, tau, 0, -1, libm_log2);
    }, pybind11::arg("bins"), pybind11::arg("pairs"), pybind11::arg("counts"), pybind11::arg("tau"),
       pybind11::arg("libm_log2") = false, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("compute_pairfree", [](torch::Tensor bins, torch::Tensor counts, int64_t tau, int64_t offset, int64_t number,
                                      bool libm_log2) {
        return compute(bins, counts, torch::Tensor(), tau, offset, number, libm_log2);
    }, pybind11::arg("bins"), pybind11::arg("counts"), pybind11::arg("tau"), pybind11::arg("offset"),
       pybind11::arg("number"), pybind11::arg("libm_log2") = false,
       pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("surrogate_pooled", &surrogate_pooled_cpu, pybind11::arg("bins"), pybind11::arg("counts"),
               pybind11::arg("tau"), pybind11::arg("libm_log2"), pybind11::arg("offsets"), pybind11::arg("observed"),
               pybind11::arg("tested"), pybind11::arg("key"), pybind11::arg("edges"), pybind11::arg("min_distinct"),
               pybind11::arg("tile_pairs"), pybind11::arg("series") = pybind11::none(), pybind11::arg("seed") = 0,
               pybind11::arg("mirror") = false, pybind11::arg("guard_tables") = pybind11::none(),
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "The pooled surrogate test with source shifts on the CPU: (mean, std, p-values) as (n, n) float32 "
               "matrices [source, target], the values of the established path, without the S x P store. offsets "
               "rotate the sources, or with mirror select their windows of the mirrored series. series "
               "(several series) rotates every source within each series with the draws of the seed.");
    module.def("surrogate_exact_order", &surrogate_exact_order_cpu, pybind11::arg("bins"), pybind11::arg("counts"),
               pybind11::arg("tau"), pybind11::arg("sources"), pybind11::arg("targets"), pybind11::arg("mode"),
               pybind11::arg("shifts"), pybind11::arg("rows"), pybind11::arg("table"),
               pybind11::arg("source_bins") = pybind11::none(),
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "For every entry (source, target, surrogate time index: mode 0 a rotation by shifts, 1 a window of "
               "the mirrored series at shifts, 2 a row of table) the sign of TE(surrogate) - TE(observed) in exact "
               "arithmetic as int8: 1 above, 0 equal, -1 below, 2 not decided.");
    module.def("log2_correctly_rounded", [](torch::Tensor x, const std::string& form) {
        TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat64 && x.dim() == 1,
                    "x must be a one-dimensional float64 CPU tensor");
        tnx_log2::Log2Batch chosen = tnx_log2::log2_batch_selected();
        if (form == "scalar") chosen = tnx_log2::Log2Batch::kScalar;
        else if (form == "avx2") chosen = tnx_log2::Log2Batch::kAvx2;
        else if (form == "avx512") chosen = tnx_log2::Log2Batch::kAvx512;
        else TORCH_CHECK(form == "auto", "form must be 'auto', 'scalar', 'avx2' or 'avx512'");
        TORCH_CHECK(tnx_log2::log2_batch_supported(chosen), "this CPU does not have the batch form ", form);
        const torch::Tensor input = x.contiguous();
        auto out = torch::empty_like(input);
        tnx_log2::log2_correctly_rounded_batch_form(chosen, input.data_ptr<double>(), out.data_ptr<double>(),
                                                    input.numel());
        return out;
    }, pybind11::arg("x"), pybind11::arg("form") = "auto", pybind11::call_guard<pybind11::gil_scoped_release>(),
       "The correctly rounded log2 of float64 values (the batch evaluation of the CPU-Kernel). form: 'auto' (the "
       "form the CPU-Kernel uses, chosen by the features of the CPU), 'scalar', 'avx2' or 'avx512'; every form "
       "gives the same values.");
    module.def("log2_batch_form", [] {
        switch (tnx_log2::log2_batch_selected()) {
            case tnx_log2::Log2Batch::kAvx512: return std::string("avx512");
            case tnx_log2::Log2Batch::kAvx2: return std::string("avx2");
            default: return std::string("scalar");
        }
    }, "The batch form of the correctly rounded log2 that the CPU-Kernel uses on this CPU.");
    module.def("log2_batch_supported", [](const std::string& form) {
        if (form == "scalar") return tnx_log2::log2_batch_supported(tnx_log2::Log2Batch::kScalar);
        if (form == "avx2") return tnx_log2::log2_batch_supported(tnx_log2::Log2Batch::kAvx2);
        if (form == "avx512") return tnx_log2::log2_batch_supported(tnx_log2::Log2Batch::kAvx512);
        TORCH_CHECK(false, "form must be 'scalar', 'avx2' or 'avx512'");
        return false;
    }, pybind11::arg("form"), "Whether this CPU has the given batch form of the correctly rounded log2.");
    module.def("entropy_terms", [](int64_t L, bool libm_log2) {
        TORCH_CHECK(L >= 0, "L must be non-negative");
        auto out = torch::empty({L}, torch::dtype(torch::kFloat64));
        double* terms = out.data_ptr<double>();
        const tnx_log2::Log2Function log2_of = te_log2(libm_log2);
        for (int64_t c = 1; c <= L; ++c) {
            const double p = static_cast<double>(c) / static_cast<double>(L);
            terms[c - 1] = p * log2_of(p);
        }
        return out;
    }, pybind11::arg("L"), pybind11::arg("libm_log2") = false, pybind11::call_guard<pybind11::gil_scoped_release>(),
       "p * log2(p) of p = c / L for c = 1 .. L (float64): the entropy terms of the CPU TRACE, with the correctly "
       "rounded log2 (or the log2 of the C library with libm_log2).");
    module.def("numpy_pairwise_sum_pairs", [](torch::Tensor matrix, std::optional<torch::Tensor> sources,
                                              bool squared_deviation, double center) {
        return pair_sum(matrix, sources ? *sources : torch::Tensor(), squared_deviation, center);
    }, pybind11::arg("matrix"), pybind11::arg("sources") = pybind11::none(),
       pybind11::arg("squared_deviation") = false, pybind11::arg("center") = 0.0,
       pybind11::call_guard<pybind11::gil_scoped_release>(),
       "numpy.add.reduce of the pair values of a square float32 CPU matrix (off-diagonal entries of the source "
       "rows, row by row), bit for bit, read in place with several threads.");
    module.def("trace_cpu", &trace_cpu, pybind11::arg("matrix"), pybind11::arg("bins"), pybind11::arg("cutoff"),
               pybind11::arg("tau"), pybind11::arg("terms"), pybind11::call_guard<pybind11::gil_scoped_release>(),
               "TRACE of a float32 CPU TE matrix and its (n, T) integer bins: (sources, targets, values) of the "
               "edges with TE above the float32 cutoff in target-major order, and OutTE and InTE (float64), the "
               "values of tenex.inference.trace.compute_out_te_cpu / compute_in_te_cpu; terms[c - 1] = p log2 p of "
               "p = c / (T - tau) from NumPy.");
    module.def("pair_candidates", [](torch::Tensor matrix, std::optional<torch::Tensor> sources, double mean,
                                     double scale, double threshold) {
        return pair_candidates(matrix, sources ? *sources : torch::Tensor(), mean, scale, threshold);
    }, pybind11::arg("matrix"), pybind11::arg("sources"), pybind11::arg("mean"), pybind11::arg("scale"),
       pybind11::arg("threshold"), pybind11::call_guard<pybind11::gil_scoped_release>(),
       "(pair indices, z-scores) of the pairs whose float32 z-score (value - mean) / scale is above the "
       "threshold, in ascending pair order.");
    module.def("upper_tail_pvalues", &upper_tail_pvalues, pybind11::arg("z"),
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "1.0 - scipy.stats.norm.cdf(z) of float32 CPU z-scores (float64, with the exp of the C library).");
    module.def("bh_select", [](torch::Tensor z, std::optional<torch::Tensor> ids, int64_t m, double fdr) {
        return bh_select(z, ids ? *ids : torch::Tensor(), m, fdr);
    }, pybind11::arg("z"), pybind11::arg("ids"), pybind11::arg("m"), pybind11::arg("fdr"),
       pybind11::call_guard<pybind11::gil_scoped_release>(),
       "(ids, cutoff, rank, below_fdr, sorted): the Benjamini-Hochberg step of fdr_select_cpu on z-score "
       "candidates out of m tests; the ids (positions when ids is None) of the kept candidates in candidate order.");
    module.def("dpi_removed", &dpi_removed, pybind11::arg("sources"), pybind11::arg("targets"),
               pybind11::arg("values"), pybind11::arg("n_vars"), pybind11::arg("trim_threshold"),
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "Boolean CPU tensor: True for the edges (distinct, finite float32 values) that the DPI rule of "
               "tenex.inference.fdr removes (the existence test of the native pipeline).");
    module.def("kmeans_labels", [](torch::Tensor data, torch::Tensor clusters) {
        TORCH_CHECK(data.device().is_cpu() && data.scalar_type() == torch::kFloat32 && data.dim() == 2 &&
                    data.is_contiguous() && data.size(1) >= 1, "data must be a contiguous (n, T) float32 CPU tensor");
        const int64_t n = data.size(0), T = data.size(1);
        TORCH_CHECK(clusters.device().is_cpu() && clusters.scalar_type() == torch::kInt32 && clusters.dim() == 1 &&
                    clusters.numel() == n, "clusters must hold one int32 count for each row");
        const torch::Tensor counts = clusters.contiguous();
        const int32_t* k = counts.data_ptr<int32_t>();
        for (int64_t g = 0; g < n; ++g)
            TORCH_CHECK(k[g] >= 1 && k[g] <= T, "every row needs from one cluster to one cluster for each value");
        auto labels = torch::empty({n, T}, torch::dtype(torch::kInt32));
        const float* rows = data.data_ptr<float>();
        int32_t* out = labels.data_ptr<int32_t>();
        run_parallel(n, 1, [&](int64_t first, int64_t last, int64_t) {
            for (int64_t g = first; g < last; ++g) tenex_kmeans::kmeans_row(rows + g * T, T, k[g], out + g * T);
        });
        return labels;
    }, pybind11::arg("data"), pybind11::arg("clusters"), pybind11::call_guard<pybind11::gil_scoped_release>(),
       "The k-means labels (int32, cluster indices) of every row of a contiguous (n, T) float32 CPU matrix with "
       "clusters[i] clusters for row i: the native k-means of the GPU pipeline with the same operations in the "
       "same order, independent of the BLAS library and of the number of threads.");
    module.def("log_edges", [](int64_t log_minimum, int64_t log_maximum, int64_t bins) {
        TORCH_CHECK(bins >= 0 && bins <= INT32_MAX, "bins must lie in [0, 2^31 - 1]");
        TORCH_CHECK(log_minimum >= -300 && log_maximum <= 300, "the exponents must lie in [-300, 300]");
        auto edges = torch::empty({bins}, torch::dtype(torch::kFloat64));
        double* out = edges.data_ptr<double>();
        for (int64_t index = 0; index < bins; ++index) {
            out[index] = tenex_numpy::log_edge(static_cast<double>(log_minimum), static_cast<double>(log_maximum),
                                               static_cast<int>(bins), static_cast<int>(index));
        }
        return edges;
    }, pybind11::arg("log_minimum"), pybind11::arg("log_maximum"), pybind11::arg("bins"),
       "The float64 edges of np.logspace(log_minimum, log_maximum, bins) as the native log discretizer computes "
       "them (tenex_numpy::log_edge), the same on every host.");
}
