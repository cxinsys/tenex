#pragma once
#include "apple_binary_panels.h"

// Consecutive, disjoint target blocks in Core ML, CPU, Metal order.
struct Blocks {
    int ml, cpu, metal;
};

inline Blocks partition(int n, const std::vector<std::string> &devices) {
    auto has = [&](const char *d) { return std::find(devices.begin(), devices.end(), d) != devices.end(); };
    bool cpu = has("cpu"), gpu = has("metal"), ml = has("coreml");
    TORCH_CHECK_VALUE(int(cpu) + gpu + ml == int(devices.size()) && devices.size() >= 2 && n >= int(devices.size()),
                      "Apple device groups need at least one target per distinct backend");
    TORCH_CHECK(!gpu || apple_te::metal_available(), "Metal is unavailable");
    TORCH_CHECK(!ml || apple_te::neural_engine_available(), "Core ML needs macOS 15+ and a Neural Engine");
    int tiles = std::max(1, n / 2048) * 1024;
    int count = ml ? (n >= 2048 ? tiles : n / 2) : 0;
    int host = !cpu ? 0 : !gpu ? n - count : std::max(1, (n - count) / 8);
    return {count, host, n - count - host};
}

// Every backend emits the same eight integer counts in source order per target.
template <class Emit>
inline void scan(const std::string &root, torch::Tensor input, int lag, Blocks blocks, Emit emit) {
    int n = input.size(0), time = input.size(1), length = time - lag;
    int split = blocks.ml, start = split + blocks.cpu;
    auto bins = apple_te::binary_bytes(input);
    auto x = static_cast<const uint8_t *>(bins.data_ptr());
    auto consider = [&](int t, int s, const int32_t *totals, int ones, int a, int b, int c) {
        if (t == s)
            return;
        int hits[] = {a, b, c, ones - a - b - c};
        int row[8];
        for (int k = 0; k < 4; ++k) {
            TORCH_CHECK(hits[k] >= 0 && hits[k] <= totals[k], "invalid binary counts");
            row[2 * k] = totals[k] - hits[k];
            row[2 * k + 1] = hits[k];
        }
        emit(t, s, row, totals);
    };
    std::optional<BinaryPanels> panels;
    if (blocks.metal) panels.emplace(x, n, time, lag);
    auto gpu = [&] {
        const auto &totals = panels->totals;
        const int targets = blocks.metal >= 256 && length >= 512 ? 4 : 1;
        const int stride = length <= 1023 ? 1 : length <= 65535 ? 2 : 3;
        // Specialize Metal for one overlapping timeline or two aligned windows.
        int planes = panels->shift == panels->words * 32 ? 2 : 1;
        apple_te::dispatch(root, "point_counts", planes, targets, 128, n, length, lag,
                           {panels->bits.buffer}, stride, start * n,
                           (n - start) * n, [&](const void *ptr, int64_t first, int64_t count) {
                               auto data = static_cast<const uint32_t *>(ptr);
                               // A Metal buffer may end in the middle of a row. Join the reduction
                               // before consuming the next buffer so ties still follow source order.
                               int64_t t0 = first / n, rows = (first + count - 1) / n - t0 + 1;
                               run_parallel(rows, std::max(1, 16384 / n), [&](int64_t begin, int64_t end, int64_t) {
                                   for (int64_t t = t0 + begin; t < t0 + end; ++t) {
                                       int lo = std::max<int64_t>(0, first - t * n);
                                       int hi = std::min<int64_t>(n, first + count - t * n);
                                       for (int s = lo; s < hi; ++s) {
                                           auto p = data + stride * (t * n + s - first);
                                           int ones = totals[4 * s + 1] + totals[4 * s + 3];
                                           auto target = &totals[4 * t];
                                           if (stride == 1)
                                               consider(t, s, target, ones, p[0] & 1023u,
                                                        (p[0] >> 10) & 1023u, p[0] >> 20);
                                           else if (stride == 2)
                                               consider(t, s, target, ones, p[0] & 65535u, p[0] >> 16, p[1]);
                                           else
                                               consider(t, s, target, ones, p[0], p[1], p[2]);
                                       }
                                   }
                               });
                           });
    };
    std::future<void> host, metal;
    if (blocks.cpu) {
        int workers = std::min(blocks.cpu, at::get_num_threads());
        host = std::async(std::launch::async, [&, workers] {
            if (panels) {
                panels->scan_host(split, start, workers, emit);
                return;
            }
            apple_te::binary_rows(x, n, time, lag, split, start,
                [&](int t, int s, const int *row, const int *totals, int) {
                    emit(t, s, row, totals);
                }, workers);
        });
    }
    if (blocks.metal && split)
        metal = std::async(std::launch::async, gpu);
    else if (blocks.metal)
        gpu();
    if (split) {
        apple_te::coreml(
            root, x, n, time, lag, split,
            [&](int i, int j, int h, int w, const int32_t *planes, const int32_t *totals, const int32_t *src) {
                run_parallel(h, std::max(1, 16384 / w), [&](int64_t begin, int64_t end, int64_t) {
                    for (int a = begin; a < end; ++a)
                        for (int b = 0; b < w; ++b) {
                            auto p = planes + a * w + b;
                            consider(i + a, j + b, totals + 4 * a, src[b], p[0], p[h * w], p[2 * h * w]);
                        }
                });
            },
            true);
    }
    if (metal.valid())
        metal.get();
    if (host.valid())
        host.get();
}

inline auto grouped_scores(torch::Tensor bins, int lag, const std::string &root,
                           const std::vector<std::string> &devices) {
    TORCH_CHECK_VALUE(bins.device().is_cpu() && bins.dim() == 3 && bins.size(2) == 1 && bins.size(0) <= 46340 &&
                          lag > 0 && bins.size(1) > lag && bins.numel() <= INT_MAX && bins.size(0) >= 2 &&
                          c10::isIntegralType(bins.scalar_type(), false) && bins.min().item<int64_t>() >= 0 &&
                          bins.max().item<int64_t>() <= 1,
                      "Apple groups require binary CPU bins");
    int n = bins.size(0);
    auto blocks = partition(n, devices);
    auto scores = torch::empty({n * (n - 1)}, torch::kFloat32);
    auto dst = scores.data_ptr<float>();
    auto log2_of = te_log2(false);
    // The scan assigns every target to one backend. Each target has a single
    // writer at a time, including when a command or a Core ML tile splits it.
    // With no source events outside transition 00, row[1] fixes all counts.
    constexpr int capacity = 64;
    std::vector<float> cache(size_t(n) * capacity, -1.f);
    const auto length = bins.size(1) - lag;
    scan(root, bins, lag, blocks, [&](int t, int s, const int *row, const int *totals) {
        float &out = dst[t * (n - 1) + s - (s > t)];
        if ((row[3] | row[5] | row[7]) == 0 && row[1] < capacity) {
            auto &score = cache[t * capacity + row[1]];
            if (score < 0)
                score = binary_score(row, totals, length, log2_of);
            out = score;
        } else {
            out = binary_score(row, totals, length, log2_of);
        }
    });
    return std::make_tuple(scores, blocks.cpu, blocks.metal, blocks.ml);
}

struct Winner {
    int source = -1;
    int64_t score = INT64_MIN;
};

inline std::vector<Winner> binary_scan(const std::string &root, torch::Tensor input, int lag,
                                       const std::vector<int64_t> &table, Blocks blocks) {
    std::vector<Winner> winners(input.size(0));
    scan(root, input, lag, blocks, [&](int t, int s, const int *row, const int *totals) {
        int64_t value = 0;
        for (int k = 0; k < 4; ++k)
            value += table[row[2 * k + 1]] + table[row[2 * k]] - table[totals[k]];
        for (int k = 0; k < 2; ++k) {
            int total = totals[k] + totals[k + 2], hit = row[2 * k + 1] + row[2 * k + 5];
            value += table[total] - table[hit] - table[total - hit];
        }
        if (value > winners[t].score)
            winners[t] = {s, value};
    });
    return winners;
}
