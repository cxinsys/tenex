// Statistics of Monocle 3 compute_partitions.
//
// compute_partition_stats follows the arithmetic of compute_partitions in Monocle 3 1.4.27
// R/cluster_cells.R and src/clustering.cpp (MIT license); notice below:
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell.
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions: The above copyright notice and this permission notice shall be included
//   in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The Holm adjustment follows S. Holm (1979), Scand. J. Statist. 6, 65-70. NaN entries
// are left unchanged and are not counted in the family, and the running maximum takes
// the new value on ties (which fixes the sign of zeros), as the reference Holm
// adjustment returns.
#include "partition_stats.h"
#include "../common/parallel_ranges.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <numeric>
#include <vector>

namespace tnx_traj::ppt {
namespace {
// Error text for fewer than two modules.
constexpr const char* k_single_module_message =
    "partition statistics need at least two distinct module labels, but every vertex has "
    "the same label";
}  // namespace

// ---------------------------------------------------------------- Holm adjustment

namespace {

// Key of a non-NaN binary64 value whose unsigned order is the order of `<` (-0 and +0
// get the same key).
inline uint64_t order_key(double v) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof u);
    if (v == 0.0) u = 0;                        // -0 == +0
    return (u >> 63) ? ~u : (u | (uint64_t{1} << 63));
}

// The positions of the non-NaN entries of values (fewer than 2^32 entries) in
// increasing order of value, equal values in increasing position: the order that
// std::stable_sort with `<` gives the positions in increasing order. A stable
// least-significant-digit radix sort on the keys, 16-bit digits; a digit that is the
// same for every key is skipped.
std::vector<uint32_t> positions_by_value(const double* values, int64_t n) {
    std::vector<uint32_t> order, next;
    std::vector<uint64_t> key, key_next;
    order.reserve(static_cast<size_t>(n));
    key.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        if (!std::isnan(values[i])) {
            order.push_back(static_cast<uint32_t>(i));
            key.push_back(order_key(values[i]));
        }
    const size_t family = order.size();
    next.resize(family);
    key_next.resize(family);
    std::vector<size_t> count(65537);
    for (int shift = 0; shift < 64; shift += 16) {
        std::fill(count.begin(), count.end(), 0);
        for (size_t i = 0; i < family; ++i) ++count[((key[i] >> shift) & 0xFFFFu) + 1];
        bool single = false;
        for (size_t b = 1; b <= 65536; ++b)
            if (count[b] == family) single = true;
        if (single) continue;                   // this digit reorders nothing
        for (size_t b = 1; b <= 65536; ++b) count[b] += count[b - 1];
        for (size_t i = 0; i < family; ++i) {
            const size_t dst = count[(key[i] >> shift) & 0xFFFFu]++;
            key_next[dst] = key[i];
            next[dst] = order[i];
        }
        key.swap(key_next);
        order.swap(next);
    }
    return order;
}

}  // namespace

void step_down_bonferroni(const double* p, int64_t n, double* out) {
    if (n <= 0) return;
    // NaN entries are left as they are (bit for bit); the others form the family.
    std::vector<double> copy;
    const double* values = p;
    if (out == p) {                             // out may alias p
        copy.assign(p, p + n);
        values = copy.data();
    } else {
        std::memcpy(out, p, static_cast<size_t>(n) * sizeof(double));
    }
    if (n <= static_cast<int64_t>(UINT32_MAX)) {
        // Increasing p, equal values in index order (the stable sort of the family).
        const std::vector<uint32_t> order = positions_by_value(values, n);
        const int64_t family = static_cast<int64_t>(order.size());
        if (family <= 1) return;
        double running = 0.0;
        for (int64_t rank = 0; rank < family; ++rank) {
            const int64_t position = order[static_cast<size_t>(rank)];
            const double multiplier = static_cast<double>(family - rank);   // n - i + 1, i one-based
            const double scaled = multiplier * values[static_cast<size_t>(position)];
            // Running maximum: keep the previous value only when it is strictly larger.
            running = (rank == 0) ? scaled : ((running > scaled) ? running : scaled);
            out[position] = (running > 1.0) ? 1.0 : running;
        }
        return;
    }
    std::vector<int64_t> order;
    order.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        if (!std::isnan(values[i])) order.push_back(i);
    const int64_t family = static_cast<int64_t>(order.size());
    if (family <= 1) return;
    std::stable_sort(order.begin(), order.end(),
                     [values](int64_t a, int64_t b) { return values[static_cast<size_t>(a)] <
                                                             values[static_cast<size_t>(b)]; });
    double running = 0.0;
    for (int64_t rank = 0; rank < family; ++rank) {
        const int64_t position = order[static_cast<size_t>(rank)];
        const double multiplier = static_cast<double>(family - rank);   // n - i + 1, i one-based
        const double scaled = multiplier * values[static_cast<size_t>(position)];
        running = (rank == 0) ? scaled : ((running > scaled) ? running : scaled);
        out[position] = (running > 1.0) ? 1.0 : running;
    }
}

// ---------------------------------------------------------------- partition statistics

Status compute_partition_stats(int64_t vertex_count,
                               const std::vector<std::pair<int32_t,int32_t>>& edges,
                               const std::vector<int32_t>& membership,
                               double q_threshold, PartitionStats* out) {
    return compute_partition_stats(vertex_count, edges, membership, q_threshold, out, nullptr);
}

Status compute_partition_stats(int64_t vertex_count,
                               const std::vector<std::pair<int32_t,int32_t>>& edges,
                               const std::vector<int32_t>& membership,
                               double q_threshold, PartitionStats* out,
                               Diagnostics* diagnostics) {
    return compute_partition_stats(vertex_count, edges, membership, q_threshold, out, diagnostics, 1);
}

Status compute_partition_stats(int64_t vertex_count,
                               const std::vector<std::pair<int32_t,int32_t>>& edges,
                               const std::vector<int32_t>& membership,
                               double q_threshold, PartitionStats* out,
                               Diagnostics* diagnostics, int64_t threads) {
    try {
        if (out == nullptr || vertex_count < 0) return Status::invalid_argument;
        if (static_cast<int64_t>(membership.size()) != vertex_count) return Status::invalid_argument;
        for (const auto& e : edges)
            if (e.first < 1 || e.second < 1 || e.first > vertex_count || e.second > vertex_count)
                return Status::invalid_argument;

        // Modules: the distinct labels in increasing order (factor levels).
        std::vector<int32_t> levels(membership);
        std::sort(levels.begin(), levels.end());
        levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
        const int64_t K = static_cast<int64_t>(levels.size());
        // A single module has no between-module statistics; Monocle 3 stops with an
        // error for this input, and so does this function (k_single_module_message).
        if (K == 0) return Status::unsupported;
        if (K == 1) {
            if (diagnostics) diagnostics->message = k_single_module_message;
            return Status::reference_error;
        }
        std::vector<int64_t> module_of(static_cast<size_t>(vertex_count));
        for (int64_t v = 0; v < vertex_count; ++v)
            module_of[static_cast<size_t>(v)] =
                std::lower_bound(levels.begin(), levels.end(), membership[static_cast<size_t>(v)]) -
                levels.begin();

        const size_t kk = static_cast<size_t>(K) * static_cast<size_t>(K);
        auto at = [K](int64_t i, int64_t j) {
            return static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(K);
        };
        // Link counts N = M^T A M with A the symmetric multigraph adjacency; diag(N) = 0.
        // Integer counts are exact in binary64 below 2^53.
        std::vector<double> links(kk, 0.0);
        for (const auto& e : edges) {
            const int64_t a = module_of[static_cast<size_t>(e.first - 1)];
            const int64_t b = module_of[static_cast<size_t>(e.second - 1)];
            if (a == b) continue;   // reaches only the zeroed diagonal
            links[at(a, b)] += 1.0;
            links[at(b, a)] += 1.0;
        }
        std::vector<double> edges_per_module(static_cast<size_t>(K), 0.0);
        double total = 0.0;
        for (int64_t i = 0; i < K; ++i) {
            double row = 0.0;
            for (int64_t j = 0; j < K; ++j) row += links[at(i, j)];
            edges_per_module[static_cast<size_t>(i)] = row;
            total += row;
        }

        std::vector<double> share(static_cast<size_t>(K));
        for (int64_t i = 0; i < K; ++i) share[static_cast<size_t>(i)] = edges_per_module[static_cast<size_t>(i)] / total;
        std::vector<double> scaled_links(kk), p(kk);
        // Element by element (independent), by column ranges on the worker threads.
        parallel_ranges(K, threads, std::max<int64_t>(1, 4096 / K), [&](int64_t j0, int64_t j1) {
            for (int64_t j = j0; j < j1; ++j)
                for (int64_t i = 0; i < K; ++i) {
                    const size_t c = at(i, j);
                    const double theta = share[static_cast<size_t>(i)] * share[static_cast<size_t>(j)];
                    const double variance = (theta * (1.0 - theta)) / total;
                    const double deviation = (links[c] / total) - theta;
                    p[c] = normal_upper_tail(deviation, std::sqrt(variance));
                    scaled_links[c] = deviation / total;
                    // Monocle replaces NaN (zero total) by 0 in both matrices.
                    if (std::isnan(scaled_links[c])) scaled_links[c] = 0.0;
                    if (std::isnan(p[c])) p[c] = 0.0;
                }
        });
        std::vector<double> q(kk);
        step_down_bonferroni(p.data(), static_cast<int64_t>(kk), q.data());

        out->modules = K;
        out->links = std::move(scaled_links);
        out->significant.clear();
        for (int64_t j = 0; j < K; ++j)
            for (int64_t i = 0; i < K; ++i)
                if (i != j && q[at(i, j)] <= q_threshold)
                    out->significant.emplace_back(static_cast<int32_t>(i + 1), static_cast<int32_t>(j + 1));
        out->q = std::move(q);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace tnx_traj::ppt
