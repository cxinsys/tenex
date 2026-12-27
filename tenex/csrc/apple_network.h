#pragma once
#include "apple_device.h"
#include <atomic>
#include <future>
#include <ATen/core/dispatch/Dispatcher.h>

// Included by te_cpu.cpp after its CPU primitives. No Python callbacks.
namespace apple_te {
using torch::Tensor;
template <class T> Buffer view(const std::vector<T> &v) { return {v.data(), v.size() * sizeof(T)}; }

// Keep the Metal allocation alive while C++ populates the typed view.
template <class T> struct SharedArray {
    T *data = nullptr;
    Buffer buffer;
    explicit SharedArray(size_t size) : buffer(shared_words((size*sizeof(T)+3)/4,
        [this](uint32_t *ptr) { data = reinterpret_cast<T *>(ptr); })) {}
    T &operator[](size_t index) { return data[index]; }
};

inline auto select_edges(const Tensor &matrix, double alpha, const Tensor &probabilities = {}) {
    const int64_t n = matrix.size(0), tests = n * (n - 1);
    Tensor ids = torch::empty({0}, torch::kInt64);
    if (probabilities.defined()) {
        const double *p = probabilities.data_ptr<double>();
        const float *te = matrix.data_ptr<float>();
        std::vector<double> tested;
        for (int64_t k = 0; k < n * n; ++k)
            if (k % (n + 1) && p[k] <= alpha)
                tested.push_back(p[k]);
        std::sort(tested.begin(), tested.end());
        double cutoff = -1;
        for (size_t i = 0; i < tested.size(); ++i)
            if (tested[i] <= double(i + 1) / tests * alpha)
                cutoff = tested[i];
        std::vector<int64_t> flat;
        if (cutoff >= 0) {
            for (int64_t k = 0; k < n * n; ++k)
                if (k % (n + 1) && p[k] <= cutoff)
                    flat.push_back(k);
            std::stable_sort(flat.begin(), flat.end(), [&](int64_t a, int64_t b) { return te[a] > te[b]; });
            ids = torch::empty({int64_t(flat.size())}, torch::kInt64);
            for (size_t k = 0; k < flat.size(); ++k) {
                int64_t a = flat[k] / n, b = flat[k] % n;
                ids.data_ptr<int64_t>()[k] = a * (n - 1) + b - (b > a);
            }
        }
    } else {
        const float mean = float(double(pair_sum(matrix, {}, false, 0)) / tests);
        const float sd = std::sqrt(float(double(pair_sum(matrix, {}, true, mean)) / tests));
        if (sd > 0) {
            auto candidates = pair_candidates(matrix, {}, mean, sd, alpha < 0.5 ? 0 : -INFINITY);
            ids = std::get<0>(bh_select(candidates[1], candidates[0], tests, alpha));
        }
    }
    auto edges = torch::empty({ids.numel(), 2}, torch::kInt64);
    auto values = torch::empty({ids.numel()}, torch::kFloat32);
    auto pair = edges.data_ptr<int64_t>();
    auto score = values.data_ptr<float>();
    for (int64_t k = 0; k < ids.numel(); ++k) {
        auto id = ids.data_ptr<int64_t>()[k];
        int64_t s = id / (n - 1), t = id % (n - 1);
        t += t >= s;
        pair[2 * k] = s;
        pair[2 * k + 1] = t;
        score[k] = matrix.data_ptr<float>()[s * n + t];
    }
    auto removed = dpi_removed(edges.select(1, 0), edges.select(1, 1), values, n, 0.);
    auto kept = torch::nonzero(removed.logical_not()).reshape({-1});
    // Analytic selection emits decreasing scores. DPI emits row-major
    // pairs regardless of the order of its input edges.
    if (probabilities.defined() && kept.numel() > 1) {
        const auto *index = ids.data_ptr<int64_t>();
        auto *order = kept.data_ptr<int64_t>();
        std::sort(order, order + kept.numel(), [&](int64_t a, int64_t b) { return index[a] < index[b]; });
    }
    return std::make_tuple(edges, values, edges.index_select(0, kept), values.index_select(0, kept));
}

// Callers validate binary values first. Signed and unsigned byte bins share
// the same representation for 0 and 1. Keep the tensor alive through all joins.
inline Tensor binary_bytes(const Tensor &bins) {
    if (bins.element_size() == 1)
        return bins.contiguous();
    return bins.to(torch::kUInt8).contiguous();
}

// Each group of eight binary lanes uses distinct powers of two, so pairwise
// sums produce one byte without carries. Read only valid lanes in the tail.
inline uint64_t pack_binary_word(const uint8_t *p, int count) {
    if (count < 64) {
        uint64_t bits = 0;
        for (int k = 0; k < count; ++k)
            bits |= uint64_t(p[k]) << k;
        return bits;
    }
    const uint8x16_t weights = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    auto partial = [&](const uint8_t *a) { return vmulq_u8(vld1q_u8(a), weights); };
    auto lo = vpaddq_u8(partial(p), partial(p + 16));
    auto hi = vpaddq_u8(partial(p + 32), partial(p + 48));
    auto merged = vpaddq_u8(lo, hi);
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(merged, merged)), 0);
}

// Host workers share read-only source words and own disjoint targets.
// Count intersections of packed masks without spawning another CPU reduction pool.
template<class Emit> inline void binary_rows(const uint8_t *x, int64_t n, int64_t time, int64_t lag,
                        int64_t first, int64_t end, Emit emit, int workers) {
    const auto length = time - lag, words = (length + 63) / 64;
    std::vector<uint64_t> past(n * words);
    std::vector<int> source_ones(n);
    for (int64_t s = 0; s < n; ++s) {
        for (int64_t q = 0; q < words; ++q) {
            auto bits = pack_binary_word(x + s * time + q * 64, std::min<int64_t>(64, length - 64 * q));
            past[s * words + q] = bits;
            source_ones[s] += __builtin_popcountll(bits);
        }
    }
    // For at most one event per four words, looking up the target at each
    // event avoids scanning all three masks. Store one list per sparse source.
    std::vector<int> offsets(n, -1), positions;
    for (int64_t s = 0; s < n; ++s) {
        if (source_ones[s] > words / 4) continue;
        offsets[s] = static_cast<int>(positions.size());
        for (int64_t q = 0; q < words; ++q) {
            auto bits = past[s * words + q];
            while (bits) {
                positions.push_back(static_cast<int>(64 * q + __builtin_ctzll(bits)));
                bits &= bits - 1;
            }
        }
    }
    // Faster cores can claim more targets. Each target keeps its source order.
    std::atomic<int64_t> next{first + workers};
    auto work = [&](int worker) {
        std::vector<uint64_t> masks(3 * words);
        for (auto t = first + worker; t < end; t = next.fetch_add(1, std::memory_order_relaxed)) {
            // The three nonzero transition masks are disjoint. Recover state
            // 00 from the sample count and each source's marginal.
            int totals[4] = {};
            for (int64_t q = 0; q < words; ++q) {
                auto prev = past[t * words + q];
                auto future = pack_binary_word(x + t * time + lag + q * 64, std::min<int64_t>(64, length - 64 * q));
                masks[q] = prev & ~future;
                masks[words + q] = future & ~prev;
                masks[2 * words + q] = prev & future;
                for (int k = 0; k < 3; ++k)
                    totals[k + 1] += __builtin_popcountll(masks[k * words + q]);
            }
            totals[0] = length - totals[1] - totals[2] - totals[3];
            for (int64_t s = 0; s < n; ++s) {
                if (s == t) continue;
                int row[8];
                int hits[4] = {};
                if (offsets[s] >= 0) {
                    const auto *target = x + t * time;
                    for (int i = offsets[s]; i < offsets[s] + source_ones[s]; ++i) {
                        int pos = positions[i];
                        ++hits[target[pos] + 2 * target[pos + lag]];
                    }
                } else {
                    // A 128-bit intersection contributes at most 128 to the byte sum.
                    int64_t q = 0;
                    for (; q + 1 < words; q += 2) {
                        auto src = vld1q_u64(&past[s * words + q]);
                        for (int k = 0; k < 3; ++k) {
                            auto m = vld1q_u64(&masks[k * words + q]);
                            hits[k + 1] += vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(vandq_u64(src, m))));
                        }
                    }
                    for (; q < words; ++q) {
                        auto bits = past[s * words + q];
                        for (int k = 0; k < 3; ++k)
                            hits[k + 1] += __builtin_popcountll(masks[k * words + q] & bits);
                    }
                    hits[0] = source_ones[s] - hits[1] - hits[2] - hits[3];
                }
                for (int k = 0; k < 4; ++k) {
                    row[2 * k] = totals[k] - hits[k];
                    row[2 * k + 1] = hits[k];
                }
                emit(t, s, row, totals, worker);
            }
        }
    };
    std::vector<std::future<void>> jobs;
    for (int i = 1; i < workers; ++i)
        jobs.push_back(std::async(std::launch::async, work, i));
    work(0);
    for (auto &job : jobs) job.get();
}

inline void binary_host(const uint8_t *x, int64_t n, int64_t time, int64_t lag,
                        int64_t first, int64_t end, float *dst, int workers) {
    auto log2_of = te_log2(false);
    // With a fixed target and no source ones outside state 00, row[1]
    // determines all eight counts. Keep a bounded, worker-local score cache.
    constexpr int capacity = 256;
    struct Entry { int target = -1; float score = 0; };
    std::vector<Entry> cache(workers * capacity);
    binary_rows(x, n, time, lag, first, end, [&](int t, int s, const int *row, const int *totals, int worker) {
        auto &out = dst[t * (n - 1) + s - (s > t)];
        if ((row[3] | row[5] | row[7]) == 0 && row[1] < capacity) {
            auto &entry = cache[worker * capacity + row[1]];
            if (entry.target != t)
                entry = {t, binary_score(row, totals, time - lag, log2_of)};
            out = entry.score;
        } else {
            out = binary_score(row, totals, time - lag, log2_of);
        }
    }, workers);
}

inline void coreml_scores(const std::string &root, const uint8_t *x, int n, int time, int lag,
                          int split, float *dst, bool shared) {
    const int L = time - lag;
    coreml(root, x, n, time, lag, split,
           [&](int i, int j, int h, int w, const int32_t *planes, const int32_t *totals, const int32_t *src) {
               auto table = reduce_binary_counts(
                   torch::from_blob(const_cast<int32_t *>(planes), {3, h, w}, torch::kInt32),
                   torch::from_blob(const_cast<int32_t *>(totals), {h, 4}, torch::kInt32),
                   torch::from_blob(const_cast<int32_t *>(src), {w}, torch::kInt32), L, false);
               auto values = table.data_ptr<float>();
               for (int a = 0; a < h; ++a)
                   for (int c = 0; c < w; ++c) {
                       int t = i + a, s = j + c;
                       if (s != t)
                           dst[t * (n - 1) + s - (s > t)] = values[a * w + c];
                   }
           }, shared);
}

// Existing estimator owns discretization, metadata, transforms and selection.
// Return the same target-major, diagonal-free vector as CPUKernel.compute_pairfree.
inline auto binary_scores(Tensor bins, int64_t lag, const std::string &root) {
    TORCH_CHECK(bins.device().is_cpu() && bins.dim() == 3 && bins.size(2) == 1 &&
                c10::isIntegralType(bins.scalar_type(), false), "expected integral host bins [n,time,1]");
    const int64_t n = bins.size(0), time = bins.size(1);
    TORCH_CHECK(n >= 2 && n <= 46341 && lag >= 1 && lag < time && bins.numel() <= INT32_MAX,
                "invalid binary workload");
    TORCH_CHECK(bins.min().item<int64_t>() >= 0 && bins.max().item<int64_t>() <= 1, "invalid binary states");
    auto data = binary_bytes(bins);
    auto x = static_cast<const uint8_t *>(data.data_ptr());
    auto scores = torch::empty({n * (n - 1)}, torch::kFloat32);
    auto dst = scores.data_ptr<float>();
    const int threads = at::get_num_threads();
    // Avoid padding tiny inputs to a full 1024x1024 product with a 512-wide history.
    const int64_t split = n > 1024 && time - lag >= 256 && threads > 1 && neural_engine_available()
        ? std::min<int64_t>(n - 1, std::max<int64_t>(1, (3 * n + 2048) / 5120) * 1024) : 0;
    if (split) {
        const int workers = std::min<int64_t>(n - split, threads);
        auto cpu = std::async(std::launch::async, [&] {
            binary_host(x, n, time, lag, split, n, dst, workers);
        });
        coreml_scores(root, x, n, time, lag, split, dst, true);
        cpu.get();
    } else {
        binary_host(x, n, time, lag, 0, n, dst, std::min<int64_t>(n, threads));
    }
    return std::make_tuple(scores, split != 0);
}

// Pack lagged samples and count the target marginals in the same pass.
// Both layouts are consumed directly from unified memory by binary.metal.
inline Tensor packed_scores(Tensor input, int64_t lag, const std::string &root) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 2 &&
                    (input.scalar_type() == torch::kUInt8 || input.scalar_type() == torch::kInt8 ||
                     input.scalar_type() == torch::kFloat32), "expected a host byte or float32 matrix");
    const int64_t n = input.size(0), time = input.size(1);
    TORCH_CHECK(n >= 2 && n <= 46341 && lag >= 1 && lag < time && time <= INT32_MAX,
                "invalid binary dimensions");
    const int64_t length = time - lag, words = (length + 31) / 32;
    const bool small = words <= 32;
    const int64_t size = 2*n*words + (small ? 0 : 4*n);
    TORCH_CHECK(size <= UINT32_MAX, "packed matrix exceeds Metal addressing");
    auto pack = [&](auto *x) {
        const auto rs = input.stride(0), cs = input.stride(1);
        return shared_words(size, [&](uint32_t *bits) {
            run_parallel(n, 16, [&](int64_t lo, int64_t hi, int64_t) {
                for (auto i = lo; i < hi; ++i) {
                    const auto *row = x + i * rs;
                    uint32_t ab[4] = {};
                    for (int64_t w = 0; w < words; ++w) {
                        uint32_t a = 0, b = 0;
                        const int width = std::min<int64_t>(32, length - 32*w);
                        for (int k = 0; k < width; ++k) {
                            const auto q = w*32 + k;
                            a |= uint32_t(row[(q+lag)*cs] > 0) << k;
                            b |= uint32_t(row[q*cs] > 0) << k;
                        }
                        if (small) {
                            bits[w*2*n+i] = b;
                            bits[w*2*n+i+n] = a;
                        } else {
                            bits[i*words+w] = b;
                            bits[(i+n)*words+w] = a;
                            ab[1] += __builtin_popcount(~a & b);
                            ab[2] += __builtin_popcount(a & ~b);
                            ab[3] += __builtin_popcount(a & b);
                        }
                    }
                    if (!small) {
                        ab[0] = length - ab[1] - ab[2] - ab[3];
                        std::copy_n(ab, 4, bits+2*n*words+4*i);
                    }
                }
            });
        });
    };
    auto buffer = input.scalar_type() == torch::kFloat32 ? pack(input.data_ptr<float>())
                : input.scalar_type() == torch::kInt8 ? pack(input.data_ptr<int8_t>())
                : pack(input.data_ptr<uint8_t>());
    std::shared_ptr<float> matrix;
    dispatch(root, "binary", 2, small ? 1 : 2, 32, n, length, 0, {buffer}, 0, 0, n*(n-1),
             [](const void *, int64_t, int64_t) { TORCH_CHECK(false, "shared Metal output unavailable"); },
             &matrix);
    return torch::from_blob(matrix.get(), {n,n}, [matrix](void *) { (void)matrix; }, torch::kFloat32);
}

// Full all-pairs histogram. Input can be strided, but the Metal shader
// reads a compact byte matrix. Validate while filling the shared allocation.
inline Tensor histogram_scores(Tensor input, int64_t lag, int64_t bins, int64_t group,
                               bool hot, const std::string &root) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 2 &&
                (input.scalar_type() == torch::kInt8 || input.scalar_type() == torch::kUInt8),
                "expected a host byte matrix");
    const int64_t n = input.size(0), width = input.size(1);
    TORCH_CHECK(n >= 2 && n <= 46341 && width <= INT32_MAX && lag > 0 && lag < width &&
                n * width <= UINT32_MAX && bins >= 1 && bins <= 16 &&
                (group == 32 || group == 64 || group == 128 || group == 256),
                "invalid Metal histogram configuration");
    const auto *x = static_cast<const uint8_t *>(input.data_ptr());
    const auto rs = input.stride(0), cs = input.stride(1);
    // Prefix offsets need one word per variable, independent of pair count.
    // Restrict the sparse variant to complete tables and addressable offsets.
    const int64_t length = width - lag, stride = 2 + bins*bins;
    bool sparse = hot && bins <= 5 && length >= 256 && length*bins < INT32_MAX &&
                  n*length < INT32_MAX;
    std::vector<Buffer> buffers;
    if (sparse) {
        std::vector<uint32_t> offsets(n+1);
        at::parallel_for(0, n, 16, [&](int64_t lo, int64_t hi) {
            for (auto r = lo; r < hi; ++r) {
                const auto *row = x + r*rs;
                uint32_t count = 0;
                for (int64_t c = 0; c < length; ++c)
                    count += row[c*cs] != 0;
                offsets[r+1] = count;
            }
        });
        for (int64_t r = 0; r < n; ++r)
            offsets[r+1] += offsets[r];
        sparse = offsets[n] <= n*length/4;
        if (sparse) {
            // Fill three Metal-owned buffers in a single parallel pass.
            Buffer samples, metadata;
            auto states = shared_words((n*length+3)/4, [&](uint32_t *words) {
                auto *states = reinterpret_cast<uint8_t *>(words);
                samples = shared_words(std::max(1u, offsets[n]), [&](uint32_t *events) {
                    metadata = shared_words(n*stride, [&](uint32_t *meta) {
                        at::parallel_for(0, n, 8, [&](int64_t lo, int64_t hi) {
                            for (auto r = lo; r < hi; ++r) {
                                const auto *row = x + r*rs;
                                auto *hist = meta + r*stride;
                                uint32_t pos = offsets[r];
                                hist[0] = pos;
                                hist[1] = offsets[r+1];
                                std::fill_n(hist+2, bins*bins, 0u);
                                for (int64_t q = 0; q < length; ++q) {
                                    const auto a = row[(q+lag)*cs], b = row[q*cs];
                                    TORCH_CHECK(a < bins && b < bins, "Metal histogram bin out of range");
                                    const auto key = a*bins + b;
                                    states[r*length+q] = key;
                                    ++hist[2+key];
                                    if (b) {
                                        TORCH_CHECK(pos < hist[1], "input changed while packing");
                                        events[pos++] = q*bins + b;
                                    }
                                }
                                TORCH_CHECK(pos == hist[1], "input changed while packing");
                            }
                        });
                    });
                });
            });
            buffers = {states, samples, metadata};
        }
    }
    if (!sparse) {
        auto buffer = shared_words((n*width + 3)/4, [&](uint32_t *words) {
            auto *dst = reinterpret_cast<uint8_t *>(words);
            at::parallel_for(0, n, 16, [&](int64_t lo, int64_t hi) {
                uint8_t largest = 0;
                for (auto r = lo; r < hi; ++r) {
                    auto *out = dst + r*width;
                    const auto *row = x + r*rs;
                    if (cs == 1) {
                        for (int64_t c = 0; c < width; ++c) {
                            largest = std::max(largest, row[c]);
                            out[c] = row[c];
                        }
                    } else {
                        for (int64_t c = 0; c < width; ++c) {
                            largest = std::max(largest, row[c*cs]);
                            out[c] = row[c*cs];
                        }
                    }
                }
                TORCH_CHECK(largest < bins, "Metal histogram bin out of range");
            });
        });
        buffers.push_back(buffer);
    }
    std::shared_ptr<float> matrix;
    dispatch(root, "histogram", bins, sparse ? 4 : unsigned(hot), group, n,
             sparse ? length : width, sparse ? 0 : lag, buffers, 0, 0, n*(n-1),
             [](const void *, int64_t, int64_t) { TORCH_CHECK(false, "shared Metal output unavailable"); },
             &matrix);
    return torch::from_blob(matrix.get(), {n,n}, [matrix](void *) { (void)matrix; }, torch::kFloat32);
}

inline auto network(Tensor input, const std::string &mode, const std::string &route, int64_t lag, double alpha,
                    const std::string &root) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 2 && input.is_floating_point(),
                "expected a floating-point CPU matrix [variables,time]");
    const int64_t n = input.size(0), time = input.size(1), pairs = n * (n - 1);
    TORCH_CHECK(n >= 2 && n <= 46341 && time <= INT32_MAX && lag >= 1 && lag < time && n * time <= INT32_MAX &&
                    alpha > 0 && alpha < 1,
                "invalid Apple network shape, lag or FDR");
    const bool cpu_ml = route == "cpu_coreml";
    const bool triple = route == "triple", hybrid = route == "hybrid" || triple;
    const bool binary = mode == "binary", exact = route == "metal_exact" || hybrid;
    TORCH_CHECK(binary || mode == "histogram" || mode == "gaussian", "unknown Apple estimator");
    TORCH_CHECK(route == "cpu" || route == "metal" || route == "metal_exact" ||
                    (binary && (route == "coreml" || hybrid || cpu_ml)),
                "unsupported Apple route");
    // Bound allocations before materializing the quadratic result.
    const uint64_t bytes = uint64_t(n) * n * (mode == "gaussian" ? 80 : 24) +
                           uint64_t(input.numel()) * (mode == "gaussian" ? 160 : 32);
    TORCH_CHECK(bytes <= physical_memory_budget(), "dense Apple network exceeds the host memory budget");
    if (binary && route == "metal") {
        // Produce the returned int8 states directly, including for strided
        // inputs. No contiguous float copy or temporary int32 state matrix.
        auto data = input.to(torch::kFloat32);
        auto bins = torch::empty({n, time, 1}, torch::kInt8);
        auto counts = torch::empty({n}, torch::kInt32);
        auto *states = bins.data_ptr<int8_t>();
        auto *sizes = counts.data_ptr<int32_t>();
        const auto *x = data.data_ptr<float>();
        const auto rs = data.stride(0), cs = data.stride(1);
        run_parallel(n, 16, [&](int64_t lo, int64_t hi, int64_t) {
            for (auto i = lo; i < hi; ++i) {
                auto *dst = states + i*time;
                int64_t ones = 0;
                for (int64_t t = 0; t < time; ++t) {
                    const float v = x[i*rs + t*cs];
                    TORCH_CHECK(std::isfinite(v), "non-finite Apple input");
                    ones += (dst[t] = v > 0);
                }
                if (ones == time) std::fill_n(dst, time, 0);
                sizes[i] = ones && ones != time ? 2 : 1;
            }
        });
        int B = *std::max_element(sizes, sizes+n);
        auto matrix = packed_scores(bins.squeeze(2), lag, root);
        return std::tuple_cat(std::make_tuple(matrix, bins, counts, B), select_edges(matrix, alpha));
    }
    auto data = input.to(torch::kFloat32).contiguous();
    const auto x = data.data_ptr<float>();
    TORCH_CHECK(torch::isfinite(data).all().item<bool>(), "non-finite Apple input");
    if (mode == "gaussian") {
        TORCH_CHECK(route == "cpu" || route == "metal", "Gaussian requires cpu or metal");
        using Signature = std::tuple<Tensor, Tensor, Tensor>(const Tensor &, int64_t, const std::string &);
        static auto op =
            c10::Dispatcher::singleton().findSchemaOrThrow("tenex_apple::gaussian", "").typed<Signature>();
        auto [matrix, pc, p] = op.call(data, lag, route == "metal" ? root : std::string{});
        return std::tuple_cat(std::make_tuple(matrix, pc, p, 0), select_edges(matrix, alpha, p));
    }
    BinnedRows b;
    if (binary) {
        b.bins.resize(n * time);
        b.counts.resize(n);
        run_parallel(n, 16, [&](int64_t lo, int64_t hi, int64_t) {
            for (auto i = lo; i < hi; ++i) {
                auto dst = b.bins.data() + i * time;
                int ones = 0;
                for (int k = 0; k < time; ++k)
                    ones += (dst[k] = x[i * time + k] > 0);
                if (ones == time)
                    std::fill_n(dst, time, 0);
                b.counts[i] = ones && ones != time ? 2 : 1;
            }
        });
    } else
        b = fsbw_l_bins(x, n, time, 0.5, 0);
    int B = *std::max_element(b.counts.begin(), b.counts.end());
    TORCH_CHECK(B >= 1 && B <= 1024, "unsupported bin count");
    // Bin indices are borrowed until their final conversion. Counts escape
    // the call, so transfer ownership of their vector to the result tensor.
    auto bins = torch::from_blob(b.bins.data(), {n, time, 1}, torch::kInt32);
    auto owner = std::make_shared<std::vector<int32_t>>(std::move(b.counts));
    auto counts = torch::from_blob(owner->data(), {n}, [owner](void *) { (void)owner; }, torch::kInt32);
    Tensor scores, shared_matrix, shared_bins;
    float *dst = nullptr;
    auto allocate_flat = [&] {
        scores = torch::empty({pairs}, torch::kFloat32);
        dst = scores.data_ptr<float>();
    };
    if (route != "cpu" && route != "metal")
        allocate_flat();
    const int64_t L = time - lag;
    const int64_t split = route == "coreml" ? n
                          : (hybrid || cpu_ml) ? std::clamp<int64_t>((3 * n + 2048) / 5120 * 1024, 1, n - 1)
                                            : 0;
    // [0, split) Core ML, [split, metal_start) CPU, remaining targets Metal.
    const int64_t metal_start = cpu_ml ? n : split + (triple ? std::min(n - split - 1, std::max<int64_t>(1, n / 13)) : 0);
    auto metal_work = [&] {
        const unsigned offset = metal_start * (n - 1), count = pairs - offset;
        auto store = [&](const void *ptr, int64_t start, int64_t size) {
            std::memcpy(dst + start, ptr, size * sizeof(float));
        };
        if (exact) {
            TORCH_CHECK(B <= 20, "native Metal exact supports up to 20 bins");
            SharedArray<int16_t> values(b.bins.size());
            std::copy(b.bins.begin(), b.bins.end(), values.data);
            int rows = B * B * B, maxStates = 0, maxOffMode = 0;
            std::vector<Buffer> buffers{values.buffer};
            if (B >= 6) {
                std::vector<int> hist(B * B), past(B);
                for (int i = 0; i < n; ++i) {
                    auto row = b.bins.data() + i * time;
                    std::fill(hist.begin(), hist.end(), 0);
                    std::fill(past.begin(), past.end(), 0);
                    int states = 0;
                    for (int k = 0; k < L; ++k) {
                        states += hist[row[k + lag] * B + row[k]]++ == 0;
                        ++past[row[k]];
                    }
                    maxStates = std::max(maxStates, states);
                    maxOffMode = std::max(maxOffMode, int(L) - *std::max_element(past.begin(), past.end()));
                }
                if (maxStates * 2 <= B * B) {
                    rows = maxStates * B;
                    SharedArray<uint16_t> ids(n * L);
                    SharedArray<int> inverse(n * maxStates);
                    run_parallel(n, 16, [&](int64_t lo, int64_t hi, int64_t) {
                        std::vector<int> rank(B * B);
                        for (auto i = lo; i < hi; ++i) {
                            auto row = b.bins.data() + i * time;
                            std::fill(rank.begin(), rank.end(), 0);
                            for (int k = 0; k < L; ++k)
                                rank[row[k + lag] * B + row[k]] = 1;
                            int r = 0;
                            for (int k = 0; k < B * B; ++k)
                                if (rank[k]) {
                                    inverse[i * maxStates + r] = k;
                                    rank[k] = r++;
                                }
                            for (int k = 0; k < L; ++k)
                                ids[i * L + k] = rank[row[k + lag] * B + row[k]];
                        }
                    });
                    buffers.push_back(ids.buffer);
                    buffers.push_back(inverse.buffer);
                }
            }
            // At most one modal-source entry per target state, plus at
            // most one new cell per non-modal observation.
            int cap = std::min<int64_t>(L, rows);
            if (maxStates)
                cap = std::min<int64_t>(cap, int64_t(maxStates) + maxOffMode);
            const bool packed = L <= 65535;
            int stride = 1 + (packed ? cap : 2 * cap);
            dispatch(root, "exact_counts", B, rows, 128, n, time, lag, buffers, stride, offset, count,
                     [&](const void *ptr, int64_t start, int64_t size) {
                         auto table = torch::from_blob(const_cast<void *>(ptr), {size, stride}, torch::kInt32);
                         auto reduced = reduce_joint_impl(table, B, L, false, false, packed);
                         store(reduced.data_ptr<float>(), start, size);
                     });
        } else {
            TORCH_CHECK(B <= 64, "native Metal histogram supports up to 64 bins");
            std::vector<uint32_t> active(n), mode(n), off(n + 1);
            std::vector<int> hist(B * B), past(B);
            unsigned rows = 0;
            for (int i = 0; i < n; ++i) {
                auto row = b.bins.data() + i * time;
                std::fill(hist.begin(), hist.end(), 0);
                std::fill(past.begin(), past.end(), 0);
                for (int k = 0; k < L; ++k) {
                    ++past[row[k]];
                    active[i] += hist[row[k + lag] * B + row[k]]++ == 0;
                }
                rows = std::max(rows, active[i]);
                mode[i] = std::max_element(past.begin(), past.end()) - past.begin();
                off[i + 1] = off[i] + L - past[mode[i]];
            }
            if (rows * B + B * B + 4 <= 8192 && off[n] <= n * L / 2 && L * B < INT32_MAX &&
                n * (4 + B + 2 * rows) < INT32_MAX && (B > 19 || 2 * rows <= unsigned(B * B))) {
                SharedArray<uint16_t> ids(n * L);
                SharedArray<uint32_t> samples(std::max(1u, off[n])), meta(n * (4 + B + 2 * rows));
                run_parallel(n, 16, [&](int64_t lo, int64_t hi, int64_t) {
                    std::vector<int> freq(B * B), rank(B * B);
                    for (auto i = lo; i < hi; ++i) {
                        auto row = b.bins.data() + i * time;
                        auto m = meta.data + i * (4 + B + 2 * rows);
                        std::fill_n(m + 4, B, 0u);
                        m[0] = active[i];
                        m[1] = mode[i];
                        m[2] = off[i];
                        m[3] = off[i + 1];
                        std::fill(freq.begin(), freq.end(), 0);
                        unsigned p = off[i], r = 0;
                        for (int k = 0; k < L; ++k) {
                            ++m[4 + row[k]];
                            ++freq[row[k + lag] * B + row[k]];
                            if (unsigned(row[k]) != mode[i])
                                samples[p++] = k * B + row[k];
                        }
                        for (int key = 0; key < B * B; ++key)
                            if (freq[key]) {
                                m[4 + B + r] = freq[key];
                                m[4 + B + rows + r] = key % B;
                                rank[key] = r++;
                            }
                        for (int k = 0; k < L; ++k)
                            ids[i * L + k] = rank[row[k + lag] * B + row[k]];
                    }
                });
                std::shared_ptr<float> result;
                dispatch(root, "compact", B, rows, rows <= 64 ? 64 : 128, n, L, 0,
                         {ids.buffer, samples.buffer, meta.buffer}, 0, 0, count,
                         [](const void *, int64_t, int64_t) { TORCH_CHECK(false, "expected shared scores"); },
                         &result);
                shared_matrix = torch::from_blob(result.get(), {n, n},
                    [result](void *) { (void)result; }, torch::kFloat32);
                shared_bins = bins.to(torch::kInt8);
            } else {
                // The returned bins and GPU input share one allocation. The
                // shader writes the public source-major matrix directly.
                SharedArray<int8_t> bytes(n*time);
                std::copy(b.bins.begin(), b.bins.end(), bytes.data);
                shared_bins = torch::from_blob(bytes.data, {n, time, 1},
                    [storage = bytes.buffer.metal](void *) { (void)storage; }, torch::kInt8);
                unsigned group = L <= 2048 && B <= 5 ? (B <= 3 ? 32 : 64) : 128;
                std::shared_ptr<float> result;
                dispatch(root, "histogram", B, 0, group, n, time, lag, {bytes.buffer}, 0, 0, count,
                         [](const void *, int64_t, int64_t) { TORCH_CHECK(false, "expected shared scores"); },
                         &result);
                shared_matrix = torch::from_blob(result.get(), {n, n},
                    [result](void *) { (void)result; }, torch::kFloat32);
            }
        }
    };
    if (route == "cpu")
        scores = compute(bins, counts, {}, lag, 0, -1, false);
    else if (split) {
        // Reuse the output bins for CPU and Core ML.
        bins = bins.to(torch::kInt8);
        auto bytes = static_cast<const uint8_t *>(bins.data_ptr());
        // Workers write disjoint target ranges. Join before reading the scores.
        const int workers = std::min<int64_t>(metal_start - split, at::get_num_threads());
        std::future<void> gpu, host;
        if (hybrid)
            gpu = std::async(std::launch::async, metal_work);
        if (metal_start > split)
            host = std::async(std::launch::async, [&] {
                binary_host(bytes, n, time, lag, split, metal_start, dst, workers);
            });
        coreml_scores(root, bytes, n, time, lag, split, dst, !hybrid);
        if (gpu.valid()) gpu.get();
        if (host.valid()) host.get();
    } else
        metal_work();
    if (shared_matrix.defined())
        return std::tuple_cat(std::make_tuple(shared_matrix, shared_bins, counts, B),
                              select_edges(shared_matrix, alpha));
    auto matrix = torch::zeros({n, n}, torch::kFloat32);
    auto out = matrix.data_ptr<float>();
    const auto flat = scores.data_ptr<float>();
    run_parallel(n, 32, [&](int64_t lo, int64_t hi, int64_t) {
        for (auto s = lo; s < hi; ++s)
            for (int64_t t = 0; t < n; ++t)
                if (s != t)
                    out[s * n + t] = flat[t * (n - 1) + s - (s > t)];
    });
    return std::tuple_cat(std::make_tuple(matrix, bins.to(B <= 127 ? torch::kInt8 : torch::kInt16), counts, B),
                          select_edges(matrix, alpha));
}
} // namespace apple_te
