#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

// Portable launch plan. All row indices are in the original variable order.
// The two index lists share one upload. Each dispatch is a rectangle of
// source and target rows, flattened in source-major order.
namespace tenex_metal {

struct Shared {
    std::shared_ptr<void> buffer;
    uint8_t* bytes;
};

struct Group {
    uint32_t first, size, bins;
};

struct Dispatch {
    uint32_t source, target, width, stride;
    uint64_t pairs;
    uint32_t local, batch;
};

struct Plan {
    std::vector<uint32_t> rows;
    std::vector<Dispatch> launches;
    size_t scratch_bytes = 0;
    bool binary = false;
};

inline Plan plan(const int32_t* counts, uint32_t n, const uint8_t* selected, size_t budget) {
    Plan result;
    auto group = [&](bool sources) {
        std::array<std::vector<uint32_t>, 8> buckets;
        for (uint32_t i = 0; i < n; ++i) {
            if (counts[i] < 1 || counts[i] > 255)
                throw std::invalid_argument("Metal supports 1 to 255 bins per variable. Set bin_max_fix.");
            if (counts[i] == 1 || (sources && selected && !selected[i])) continue;
            unsigned k = 0;
            while (counts[i] > (2 << k)) ++k;
            buckets[k].push_back(i);
        }
        std::vector<Group> groups;
        for (const auto& ids : buckets) {
            if (ids.empty()) continue;
            int32_t bound = 0;
            for (auto i : ids) bound = std::max(bound, counts[i]);
            groups.push_back({uint32_t(result.rows.size()), uint32_t(ids.size()), uint32_t(bound)});
            result.rows.insert(result.rows.end(), ids.begin(), ids.end());
        }
        return groups;
    };
    const auto targets = group(false);
    const auto sources = selected ? group(true) : targets;
    result.binary = !targets.empty() && targets.back().bins == 2;
    for (const Group& s : sources) {
        for (const Group& t : targets) {
            if (s.size == 1 && t.size == 1 && result.rows[s.first] == result.rows[t.first]) continue;
            const uint32_t cells = s.bins * t.bins * t.bins;
            const uint32_t local = cells <= 512 ? 512 : (cells <= 4096 ? 4096 : 0);
            const uint64_t pairs = uint64_t(s.size) * t.size;
            uint64_t batch = std::min<uint64_t>(pairs, (1u << 31) / 128);
            if (!local) {
                const size_t bytes = sizeof(uint32_t) * cells;
                batch = std::min<uint64_t>(batch, budget / bytes);
                if (!batch) throw std::invalid_argument("Metal scratch budget cannot hold one histogram");
                result.scratch_bytes = std::max<size_t>(result.scratch_bytes, bytes * batch);
            }
            result.launches.push_back({s.first, t.first, t.size, cells, pairs, local, uint32_t(batch)});
        }
    }
    return result;
}

// F(X) = sum n log2(n) / N, in units of 2^-57 bits. For N < 2^31 each
// partition contributes less than 31 bits. Even two like-signed partitions
// together fit int64. Round the final difference to float32 only once.
inline double scale(int64_t observations) {
    if (observations < 1 || observations >= (int64_t(1) << 31))
        throw std::invalid_argument("Metal requires 1 to 2^31 - 1 lag pairs");
    return 0x1p57 / double(observations);
}

struct Inputs {
    uint32_t n, samples, lag, observations;
    Shared bins, terms;
    std::vector<uint32_t> past;   // empty for a single series
    std::vector<int64_t> correction;
    std::vector<uint32_t> binary_ab;
};

Shared allocate(size_t bytes);
void run(const Inputs& inputs, const int32_t* counts, const uint8_t* selected, void* output);

} // namespace tenex_metal
