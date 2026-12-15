#pragma once

// The uniform draws of the NumPy legacy RandomState (Mt19937 below: the 53-bit uniform of random_sample, NumPy,
// BSD-3-Clause, THIRD_PARTY_NOTICES entry 5, on the MT19937 generator of mt19937.h).
// The k-means initialization and iterations follow scikit-learn KMeans (BSD-3-Clause, THIRD_PARTY_NOTICES entry 7).
//
// One-dimensional k-means of one row on the CPU: native_kmeans_kernel of the native pipeline
// (native_pipeline_cuda.cu) with the same float32 and float64 operations in the same order, so the labels equal
// those of the GPU on every host. Every sum has a fixed order that no BLAS library, CPU kernel or thread count
// changes: the mean is the NumPy pairwise sum, the k-means++ potentials are sums over eight lanes in panels of
// 4,096 values, and the Lloyd centers sum each cluster in sample order. Compile without contraction of
// multiply-adds (-ffp-contract=off, /fp:strict).

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#include "mt19937.h"

namespace tenex_kmeans {

// The generator of NumPy's RandomState(0) (MT19937 with seed 0): its 53-bit uniform draws (random_sample).
struct Mt19937 {
    uint32_t state[tenex_mt19937::kDegree];
    int index = tenex_mt19937::kDegree;

    Mt19937() { tenex_mt19937::seed_words(0U, state); }

    uint32_t next() { return tenex_mt19937::next(state, index); }

    double uniform() {
        const uint32_t high = next() >> 5;
        const uint32_t low = next() >> 6;
        return (static_cast<double>(high) * 67108864.0 + low) / 9007199254740992.0;
    }
};

inline float lane_total(const float* lanes) {
    const float first = (lanes[0] + lanes[4]) + (lanes[1] + lanes[5]);
    const float second = (lanes[2] + lanes[6]) + (lanes[3] + lanes[7]);
    return first + second;
}

inline float four_lane_total(const float* lanes) { return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]); }

// The sum of the values over eight lanes in panels of 4,096 values, the last count % 4 values apart.
inline float ones_dot(const float* values, int64_t count) {
    float total = 0.0f;
    const int64_t vectorized = count & ~static_cast<int64_t>(3);
    for (int64_t panel = 0; panel < vectorized; panel += 4096) {
        const int64_t end = std::min<int64_t>(panel + 4096, vectorized);
        float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t t = panel; t < end; ++t) lanes[(t - panel) & 7] += values[t];
        total += lane_total(lanes);
    }
    float tail = 0.0f;
    for (int64_t t = vectorized; t < count; ++t) tail += values[t];
    return total + tail;
}

// np.add.reduce of contiguous float32 values: blocks of at most 128 values with eight accumulators, longer
// ranges split at half their length rounded down to a multiple of eight.
inline float block_sum(const float* values, int64_t count) {
    if (count < 8) {
        float total = 0.0f;
        for (int64_t i = 0; i < count; ++i) total = total + values[i];
        return total;
    }
    float lanes[8];
    for (int lane = 0; lane < 8; ++lane) lanes[lane] = values[lane];
    int64_t i = 8;
    for (; i < count - (count % 8); i += 8)
        for (int lane = 0; lane < 8; ++lane) lanes[lane] = lanes[lane] + values[i + lane];
    float total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < count; ++i) total = total + values[i];
    return total;
}

inline float pairwise_sum(const float* values, int64_t count) {
    if (count <= 128) return block_sum(values, count);
    int64_t half = count / 2;
    half -= half % 8;
    const float left = pairwise_sum(values, half);
    const float right = pairwise_sum(values + half, count - half);
    return left + right;
}

// np.mean of contiguous float32 values: the sum from 0 and the division by the count in float64.
inline float mean_of(const float* values, int64_t count) {
    const float total = 0.0f + pairwise_sum(values, count);
    return static_cast<float>(static_cast<double>(total) / static_cast<double>(count));
}

inline float squared_distance(float value, float center) {
    const double difference = static_cast<double>(value) - static_cast<double>(center);
    return static_cast<float>(difference * difference);
}

// The k-means labels of one row of n_time values with `clusters` clusters (at least 1).
inline void kmeans_row(const float* row, int64_t n_time, int clusters, int32_t* labels) {
    constexpr int kMaximumTrials = 32;
    std::vector<float> centers(static_cast<size_t>(clusters));
    std::vector<float> sums(static_cast<size_t>(clusters));
    std::vector<int32_t> counts(static_cast<size_t>(clusters));
    std::vector<float> closest(static_cast<size_t>(std::max<int64_t>(n_time, clusters)));
    const float mean = mean_of(row, n_time);

    Mt19937 random;
    const double first_draw = random.uniform();
    const int64_t first_index = std::min<int64_t>(static_cast<int64_t>(first_draw * n_time), n_time - 1);
    centers[0] = row[first_index] - mean;
    for (int64_t t = 0; t < n_time; ++t) closest[t] = squared_distance(row[t] - mean, centers[0]);
    float current_potential = ones_dot(closest.data(), n_time);

    const int local_trials = std::min(kMaximumTrials, 2 + static_cast<int>(std::log(static_cast<float>(clusters))));
    for (int cluster = 1; cluster < clusters; ++cluster) {
        int candidate_ids[kMaximumTrials];
        double random_values[kMaximumTrials];
        for (int trial = 0; trial < local_trials; ++trial) {
            random_values[trial] = random.uniform() * static_cast<double>(current_potential);
            candidate_ids[trial] = -1;
        }
        float cumulative = 0.0f;
        for (int64_t t = 0; t < n_time; ++t) {
            cumulative += closest[t];
            for (int trial = 0; trial < local_trials; ++trial)
                if (candidate_ids[trial] < 0 && static_cast<double>(cumulative) >= random_values[trial])
                    candidate_ids[trial] = static_cast<int>(t);
        }
        float best_potential = FLT_MAX;
        int best_candidate = candidate_ids[0] >= 0 ? candidate_ids[0] : static_cast<int>(n_time - 1);
        for (int trial = 0; trial < local_trials; ++trial) {
            const int candidate_id = candidate_ids[trial] >= 0 ? candidate_ids[trial] : static_cast<int>(n_time - 1);
            const float candidate = row[candidate_id] - mean;
            float potential = 0.0f;
            const int grouped_trials = (local_trials / 4) * 4;
            const bool four_lanes = trial >= grouped_trials &&
                                    trial < grouped_trials + std::min(2, local_trials - grouped_trials);
            const int64_t vectorized = n_time & ~static_cast<int64_t>(3);
            for (int64_t panel = 0; panel < vectorized; panel += 4096) {
                const int64_t end = std::min<int64_t>(panel + 4096, vectorized);
                float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const int lane_mask = four_lanes ? 3 : 7;
                for (int64_t t = panel; t < end; ++t)
                    lanes[(t - panel) & lane_mask] += std::fmin(closest[t], squared_distance(row[t] - mean, candidate));
                potential += four_lanes ? four_lane_total(lanes) : lane_total(lanes);
            }
            float tail = 0.0f;
            for (int64_t t = vectorized; t < n_time; ++t)
                tail += std::fmin(closest[t], squared_distance(row[t] - mean, candidate));
            potential += tail;
            if (potential < best_potential) {
                best_potential = potential;
                best_candidate = candidate_id;
            }
        }
        centers[cluster] = row[best_candidate] - mean;
        current_potential = best_potential;
        for (int64_t t = 0; t < n_time; ++t)
            closest[t] = std::fmin(closest[t], squared_distance(row[t] - mean, centers[cluster]));
    }

    // k-means++ selected every distinct value: each value keeps the first center that equals it.
    bool covered = true;
    for (int64_t t = 0; t < n_time; ++t) {
        const float value = row[t] - mean;
        int label = -1;
        for (int cluster = 0; cluster < clusters; ++cluster) {
            if (value == centers[cluster]) {
                label = cluster;
                break;
            }
        }
        labels[t] = label;
        covered = covered && label >= 0;
    }
    if (covered) return;

    // tolerance 1e-4 times np.var of the row (the squares of the deviations from the same mean, averaged by np.mean)
    for (int64_t t = 0; t < n_time; ++t) {
        const float deviation = row[t] - mean;
        closest[t] = deviation * deviation;
    }
    const float tolerance = mean_of(closest.data(), n_time) * 1.0e-4f;

    for (int iteration = 0; iteration < 300; ++iteration) {
        bool labels_changed = iteration == 0;
        for (int64_t t = 0; t < n_time; ++t) {
            const float value = row[t] - mean;
            int best = 0;
            float best_distance = centers[0] * centers[0] - (2.0f * value) * centers[0];
            for (int cluster = 1; cluster < clusters; ++cluster) {
                const float distance = centers[cluster] * centers[cluster] - (2.0f * value) * centers[cluster];
                if (distance < best_distance) {
                    best_distance = distance;
                    best = cluster;
                }
            }
            if (iteration > 0 && labels[t] != best) labels_changed = true;
            labels[t] = best;
        }
        // the values of every cluster summed in sample order
        for (int cluster = 0; cluster < clusters; ++cluster) {
            float total = 0.0f;
            int count = 0;
            for (int64_t t = 0; t < n_time; ++t) {
                if (labels[t] == cluster) {
                    total += row[t] - mean;
                    ++count;
                }
            }
            sums[cluster] = 0.0f + total;
            counts[cluster] = count;
        }
        bool any_nonzero_distance = false;
        for (int64_t t = 0; t < n_time; ++t) {
            const float difference = (row[t] - mean) - centers[labels[t]];
            const float distance = difference * difference;
            closest[t] = distance;
            any_nonzero_distance = any_nonzero_distance || distance > 0.0f;
        }
        if (any_nonzero_distance) {
            // an empty cluster takes the value farthest from its center (the first on ties)
            for (int empty = 0; empty < clusters; ++empty) {
                if (counts[empty] != 0) continue;
                int64_t farthest = 0;
                float farthest_distance = -1.0f;
                for (int64_t t = 0; t < n_time; ++t) {
                    if (closest[t] > farthest_distance) {
                        farthest_distance = closest[t];
                        farthest = t;
                    }
                }
                const int old = labels[farthest];
                const float value = row[farthest] - mean;
                sums[old] -= value;
                --counts[old];
                sums[empty] = value;
                counts[empty] = 1;
                closest[farthest] = -1.0f;
            }
        }
        // centers = sums times alpha = 1 / count (float64 rounded to float32); an empty cluster copies the
        // cluster of largest count; the squared shifts summed by np.sum
        int largest = 0;
        for (int cluster = 1; cluster < clusters; ++cluster)
            if (counts[cluster] > counts[largest]) largest = cluster;
        for (int cluster = 0; cluster < clusters; ++cluster) {
            const float old_center = centers[cluster];
            float center = sums[cluster];
            if (counts[cluster] > 0) {
                const float alpha = static_cast<float>(1.0 / static_cast<double>(counts[cluster]));
                center = center * alpha;
            } else {
                center = largest < cluster ? centers[largest] : sums[largest];
            }
            centers[cluster] = center;
            const float shift = center - old_center;
            const float length = static_cast<float>(std::sqrt(static_cast<double>(shift * shift)));
            closest[cluster] = length * length;
        }
        const float center_shift_total = 0.0f + pairwise_sum(closest.data(), clusters);
        if ((iteration > 0 && !labels_changed) || center_shift_total <= tolerance) break;
    }

    // the final labels from the final centers
    for (int64_t t = 0; t < n_time; ++t) {
        const float value = row[t] - mean;
        int best = 0;
        float best_distance = centers[0] * centers[0] - (2.0f * value) * centers[0];
        for (int cluster = 1; cluster < clusters; ++cluster) {
            const float distance = centers[cluster] * centers[cluster] - (2.0f * value) * centers[cluster];
            if (distance < best_distance) {
                best_distance = distance;
                best = cluster;
            }
        }
        labels[t] = best;
    }
}

}  // namespace tenex_kmeans
