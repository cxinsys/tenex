#pragma once
#include "portable_int128.h"
#include <unordered_map>
#include <numeric>

namespace point_host {
using u128 = tnx_uint128;
#include "point_common.h"
#include "point_scan.h"

using Ids = std::vector<int>;
using Row = std::vector<double>;
using Rows = std::vector<Row>;
using Log = std::vector<std::tuple<int, Ids, double, double>>;
using Record = std::tuple<int, Ids, double, Log>;

struct Stream {
    int kind, segment, draws;
    uint64_t seed;
    Pcg64 shared;
    Ids order;
    Stream(int k, int seg, int samples, int count, uint64_t s)
        : kind(k), segment(seg), draws(count), seed(s), shared(s), order(samples / seg) {}

    void shuffle(int target, int stage, int step, int q) {
        int n = order.size();
        std::iota(order.begin(), order.end(), 0);
        if (kind == 1) {
            shared.permutation(n, order.data());
            return;
        }
        std::vector<uint64_t> parts{seed, uint64_t(target), uint64_t(stage), uint64_t(step), 0};
        if (kind == 2) {
            parts.push_back(0x626A);
            auto key = seedseq_u64(parts, 1)[0];
            auto domain = bij_dom(n, 8, 1024);
            if (domain.fy)
                fy_row_host(key, q, n, order.data());
            else {
                uint64_t keys[8];
                for (int k = 0; k < 8; ++k)
                    keys[k] = bij_round_key(key, q, 8, k);
                for (int i = 0; i < n; ++i)
                    order[i] = bij_apply(i, domain, keys);
            }
        } else {
            const uint64_t lanes = 256 * std::min<uint64_t>(272, (uint64_t(draws) * n + 255) / 256);
            const auto key = key_seed(parts);
            std::vector<uint64_t> keys(n);
            for (int j = 0; j < n; ++j) {
                const uint64_t pos = uint64_t(q) * n + j;
                auto v = tenex_philox::stream_block(key, pos % lanes, pos / (2 * lanes));
                keys[j] = ((pos / lanes) % 2 ? (uint64_t(v.z) << 32) | v.w : (uint64_t(v.x) << 32) | v.y) & MASK62;
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] < keys[b]; });
        }
    }
    Row permuted(const Row &x) const {
        Row y(x.size());
        for (size_t i = 0; i < order.size(); ++i)
            std::copy_n(x.data() + size_t(order[i]) * segment, segment, y.data() + i * segment);
        return y;
    }
};

// Intern occupied joint states. No product of the alphabet sizes is allocated.
inline void fold(Ids &ids, const Row &x) {
    std::unordered_map<uint64_t, int> states;
    for (size_t i = 0; i < ids.size(); ++i) {
        uint64_t key = (uint64_t(ids[i]) << 8) | uint64_t(x[i]);
        ids[i] = states.try_emplace(key, states.size()).first->second;
    }
}
inline int64_t sum_counts(const Ids &ids, const std::vector<int64_t> &table) {
    Ids freq(*std::max_element(ids.begin(), ids.end()) + 1);
    for (int i : ids)
        ++freq[i];
    int64_t sum = 0;
    for (int f : freq)
        sum += table[f];
    return sum;
}

inline double dot(const Row &x, const Row &y) { return std::inner_product(x.begin(), x.end(), y.begin(), 0.); }
inline void residual(Row &x, const Rows &basis) {
    for (const auto &b : basis) {
        double v = dot(x, b);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] -= v * b[i];
    }
}
inline void extend(Rows &basis, Row x) {
    // Reorthogonalize to suppress spurious terms for nearly collinear controls.
    residual(x, basis);
    residual(x, basis);
    double norm = std::sqrt(dot(x, x));
    if (norm <= 1e-6)
        return;
    for (double &v : x)
        v /= norm;
    basis.emplace_back(std::move(x));
}

template <class Value> struct Score {
    const std::vector<int64_t> &table;
    Ids full, base;
    int64_t offset = 0;
    Rows basis;
    Row y;
    double yy = 0;
    int stride = 0, split = 0;
    // Private to one target and conditioning set, reused across candidates and permutations.
    mutable Ids counts;
    mutable Row projected;

    Score(const Rows &past, const Rows &future, int vars, int target, const Ids &given,
          const std::vector<int64_t> &tab, int alphabet)
        : table(tab) {
        if (!table.empty())
            base.resize(past[target].size());
        auto add = [&](const Row &row) {
            if (table.empty())
                extend(basis, row);
            else
                fold(base, row);
        };
        add(past[target]);
        for (int i = vars; i < int(past.size()); ++i) {
            add(future[i]);
            add(past[i]);
        }
        for (int i : given)
            add(past[i]);
        if (table.empty()) {
            y = future[target];
            residual(y, basis);
            yy = dot(y, y);
        } else {
            full = base;
            fold(full, future[target]);
            offset = sum_counts(base, table) - sum_counts(full, table);
            // Limit clearing costs on sparse problems and keep the two histograms within 32 KiB.
            size_t states = size_t(*std::max_element(full.begin(), full.end())) +
                            *std::max_element(base.begin(), base.end()) + 2;
            if (states * alphabet <= std::min<size_t>(8192, 4 * base.size())) {
                stride = alphabet;
                split = (*std::max_element(full.begin(), full.end()) + 1) * stride;
                counts.resize(states * stride);
            }
        }
    }

    Value single(const Row &r) const {
        if (table.empty()) {
            if (yy <= 1e-12)
                return 0;
            // A single source has no other source columns to orthogonalize against.
            projected = r;
            residual(projected, basis);
            double norm = std::sqrt(dot(projected, projected));
            if (norm <= 1e-6)
                return 0;
            for (double &v : projected)
                v /= norm;
            double cov = dot(projected, y);
            return std::clamp(cov * cov / yy, 0., 1.);
        }
        if (!stride) {
            // Count occupied pairs directly. A single source needs no state IDs for later folds.
            std::unordered_map<uint64_t, int> freq;
            auto entropy_sum = [&](const Ids &ids) {
                freq.clear();
                for (size_t i = 0; i < ids.size(); ++i)
                    ++freq[(uint64_t(ids[i]) << 8) | uint64_t(r[i])];
                int64_t sum = 0;
                for (const auto &entry : freq)
                    sum += table[entry.second];
                return sum;
            };
            const auto joint = entropy_sum(full);
            return joint - entropy_sum(base) + offset;
        }
        std::fill(counts.begin(), counts.end(), 0);
        // Use disjoint sections of the same array. State IDs are compact and zero-based.
        int *left = counts.data(), *right = left + split;
        for (size_t i = 0; i < r.size(); ++i) {
            const int bin = int(r[i]);
            ++left[full[i] * stride + bin];
            ++right[base[i] * stride + bin];
        }
        int64_t sum = offset;
        for (int i = 0; i < split; ++i)
            sum += table[counts[i]];
        for (size_t i = split; i < counts.size(); ++i)
            sum -= table[counts[i]];
        return sum;
    }

    // Keep histogram values integral until logging, including surrogate ties.
    Value operator()(const Rows &x) const {
        if (!table.empty()) {
            auto a = full, b = base;
            for (const auto &r : x) {
                fold(a, r);
                fold(b, r);
            }
            return sum_counts(a, table) - sum_counts(b, table) + offset;
        }
        if (yy <= 1e-12)
            return 0;
        Rows extra;
        double explained = 0;
        for (auto r : x) {
            residual(r, basis);
            extend(extra, std::move(r));
        }
        for (const auto &r : extra) {
            double cov = dot(r, y);
            explained += cov * cov;
        }
        return std::clamp(explained / yy, 0., 1.);
    }
};

inline auto run(torch::Tensor input, torch::Tensor conditions, Ids starts, Ids pool, Ids targets,
                               int lag, bool gaussian, bool standardize, bool segment, int rng, uint64_t seed,
                               int draws, double alpha, bool maxstat, bool prune, bool final, int limit, const std::string &root, const std::vector<std::string> &devices) {
    TORCH_CHECK(input.device().is_cpu() && conditions.device().is_cpu() && input.dim() == 2 &&
                    conditions.dim() == 2 && input.size(1) == conditions.size(1) && input.size(1) <= INT_MAX &&
                    input.size(0) > 0 && input.size(0) + conditions.size(0) <= INT_MAX && lag > 0 && draws > 0 &&
                    draws < INT_MAX && !starts.empty() && starts.front() >= 0 && starts.back() < input.size(1),
                "invalid POINT inputs");
    int n = input.size(0), time = input.size(1), len = 0, block = 1;
    for (int i : pool)
        TORCH_CHECK(i >= 0 && i < n, "invalid source");
    for (int i : targets)
        TORCH_CHECK(i >= 0 && i < n, "invalid target");
    starts.push_back(time);
    for (size_t j = 1; j < starts.size(); ++j) {
        TORCH_CHECK(starts[j] > starts[j - 1] && starts[j] <= time, "invalid segment order");
        int width = starts[j] - starts[j - 1];
        if (width <= lag)
            continue;
        if (segment) {
            TORCH_CHECK(!len || block == width - lag, "unequal segment lengths");
            block = width - lag;
        }
        len += width - lag;
    }
    TORCH_CHECK(len >= (gaussian ? 2 : 1) && (!segment || len / block >= 2), "not enough POINT lag pairs");
    Rows past, future;
    for (auto data : {input, conditions}) {
        data = data.to(torch::kDouble).contiguous();
        for (int64_t i = 0; i < data.size(0); ++i) {
            auto ptr = data.data_ptr<double>() + i * time;
            Row x(ptr, ptr + time);
            for (double v : x)
                TORCH_CHECK_VALUE(std::isfinite(v) && (gaussian || (v >= 0 && v <= 255 && v == std::floor(v))),
                                  "nonfinite expression or invalid histogram state");
            Row a, b;
            for (size_t j = 1; j < starts.size(); ++j) {
                int lo = starts[j - 1], hi = starts[j];
                if (hi - lo <= lag)
                    continue;
                if (gaussian && standardize) {
                    double mean = std::accumulate(x.begin() + lo, x.begin() + hi, 0.) / (hi - lo), ss = 0;
                    for (int k = lo; k < hi; ++k) {
                        x[k] -= mean;
                        ss += x[k] * x[k];
                    }
                    if (ss > 0)
                        for (int k = lo; k < hi; ++k)
                            x[k] /= std::sqrt(ss / (hi - lo));
                }
                a.insert(a.end(), x.begin() + lo, x.begin() + hi - lag);
                b.insert(b.end(), x.begin() + lo + lag, x.begin() + hi);
            }
            if (gaussian)
                for (auto r : {&a, &b}) {
                    double mean = std::accumulate(r->begin(), r->end(), 0.) / len;
                    for (double &v : *r)
                        v -= mean;
                    double norm = std::sqrt(dot(*r, *r));
                    if (norm > 0)
                        for (double &v : *r)
                            v /= norm;
                }
            past.emplace_back(std::move(a));
            future.emplace_back(std::move(b));
        }
    }
    int alphabet = 1;
    if (!gaussian)
        for (int i : pool)
            alphabet = std::max(alphabet, 1 + int(*std::max_element(past[i].begin(), past[i].end())));
    int shift = gaussian ? 0 : table_shift(len);
    auto table = gaussian ? std::vector<int64_t>{} : host_table(len, shift);
    std::vector<Winner> first;
    Blocks blocks{};
    bool forced = !devices.empty();
    bool eligible = !root.empty() && !gaussian && n <= 46340 && input.numel() <= INT_MAX &&
        conditions.size(0) == 0 && starts.size() == 2 && starts[0] == 0 &&
        int(pool.size()) == n && int(targets.size()) == n &&
        std::is_sorted(pool.begin(), pool.end()) && std::adjacent_find(pool.begin(), pool.end()) == pool.end() &&
        input.max().item<double>() <= 1;
    if (forced) {
        TORCH_CHECK_VALUE(eligible, "Apple groups require unconditioned all-source binary POINT on one series");
        blocks = partition(n, devices);
    } else if (eligible && n >= 256 && len >= 128 && apple_te::metal_available()) {
        int split = n >= 2048 && len >= 256 && at::get_num_threads() > 1 && apple_te::neural_engine_available()
            ? (n / 2048) * 1024 : 0;
        blocks = {split, 0, n-split};
    }
    if (blocks.metal || blocks.ml)
        first = binary_scan(root, input, lag, table, blocks);
    std::vector<Record> result(targets.size());
    auto execute = [&](auto sample_type) {
        using Value = decltype(sample_type);
        auto body = [&](int64_t begin, int64_t end, int64_t) {
            Stream stream(rng, block, len, draws, seed);
            for (auto index = begin; index < end; ++index) {
                int target = targets[index];
                Ids selected, remaining;
                for (int j : pool)
                    if (j != target)
                        remaining.push_back(j);
                Log log;
                auto score = [&](const Ids &given) { return Score<Value>(past, future, n, target, given, table, alphabet); };
                auto test = [&](int stage, int step, const Score<Value> &f, const Ids &chosen, Value obs) {
                    int hits = 0;
                    for (int q = 0; q < draws; ++q) {
                        Value null = 0;
                        if (stage == 3) {
                            Rows sample;
                            for (size_t j = 0; j < chosen.size(); ++j) {
                                stream.shuffle(target, stage, j, q);
                                sample.push_back(stream.permuted(past[chosen[j]]));
                            }
                            null = sample.size() == 1 ? f.single(sample.front()) : f(sample);
                        } else {
                            stream.shuffle(target, stage, step, q);
                            for (int j : chosen) {
                                null = std::max(null, f.single(stream.permuted(past[j])));
                                // Only the exceedance indicator is used. The draw already consumed its shuffle.
                                if (null >= obs)
                                    break;
                            }
                        }
                        hits += null >= obs;
                    }
                    return (hits + 1.) / (draws + 1.);
                };
                auto bits = [&](Value v) {
                    if (!gaussian)
                        return double(v) * (1. / std::ldexp(double(len), shift));
                    return -0.5 * gaussian_te::fixed_math::log1p(-std::min(double(v), std::nextafter(1., 0.))) /
                           std::log(2.);
                };
                for (int step = 0; !remaining.empty() && (limit < 0 || step < limit); ++step) {
                    auto f = score(selected);
                    int winner = remaining.front();
                    bool scanned = !step && !first.empty();
                    if (scanned)
                        winner = first[target].source;
                    Value best = scanned ? Value(first[target].score) : f.single(past[winner]);
                    for (size_t i = 1; !scanned && i < remaining.size(); ++i) {
                        int j = remaining[i];
                        auto v = f.single(past[j]);
                        if (v > best) {
                            best = v;
                            winner = j;
                        }
                    }
                    double p = test(1, step + !gaussian, f, maxstat ? remaining : Ids{winner}, best);
                    log.emplace_back(1, Ids{winner}, bits(best), p);
                    if (p >= alpha)
                        break;
                    selected.push_back(winner);
                    remaining.erase(std::find(remaining.begin(), remaining.end(), winner));
                }
                for (int step = 0; prune && !selected.empty(); ++step) {
                    int worst = 0;
                    Value low = std::numeric_limits<Value>::max();
                    for (int j = 0; j < int(selected.size()); ++j) {
                        Ids rest = selected;
                        rest.erase(rest.begin() + j);
                        auto v = score(rest).single(past[selected[j]]);
                        if (v < low) {
                            low = v;
                            worst = j;
                        }
                    }
                    Ids rest = selected;
                    rest.erase(rest.begin() + worst);
                    int j = selected[worst];
                    double p = test(2, step + !gaussian, score(rest), {j}, low);
                    log.emplace_back(2, Ids{j}, bits(low), p);
                    if (p < alpha)
                        break;
                    selected = std::move(rest);
                }
                double p = 1;
                if (final && !selected.empty()) {
                    auto f = score({});
                    Rows rows;
                    for (int j : selected)
                        rows.push_back(past[j]);
                    auto v = rows.size() == 1 ? f.single(rows.front()) : f(rows);
                    p = test(3, 0, f, selected, v);
                    log.emplace_back(3, selected, bits(v), p);
                }
                result[index] = {target, std::move(selected), p, std::move(log)};
            }
        };
        if (rng == 1)
            body(0, targets.size(), 0);
        else
            run_parallel(targets.size(), 1, body);
    };
    if (gaussian)
        execute(double{});
    else
        execute(int64_t{});
    return std::make_tuple(std::move(result), blocks.metal, blocks.ml, blocks.cpu);
}
} // namespace point_host
