// Test of the device form of curve_host_order.h (one CUDA thread per array) against the
// host std::sort call of project_onto_polyline_host: on every array the device returns
// either the permutation of the library sort, bit for bit, or unsupported_on_device, and
// the latter exactly on the arrays on which the host evaluation of the device form
// (internal::order_slots<false>) reaches the depth limit. Arrays from worst_case_keys.h
// drive the library sort into that limit. Test code only.
//
// usage: host_order_device_test [arrays] [largest adversarial n]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "curve/curve_host_order.h"
#include "sort_cases.h"
#include "worst_case_keys.h"

namespace ho = tnx_traj::curve::host_order;

__global__ void order_arrays_kernel(ho::OrderSlot* slots, const int64_t* offsets, const int64_t* lengths,
                                    int64_t arrays, int* statuses) {
    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= arrays) return;
    statuses[a] = static_cast<int>(ho::order_slots_status(slots + offsets[a], lengths[a]));
}

static bool check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

struct Totals {
    long long arrays = 0, elements = 0, mismatches = 0, unsupported = 0, adversarial = 0,
              adversarial_unsupported = 0;
};

// Orders a batch on the device and compares every array with the host.
static bool run_batch(const std::vector<std::vector<double>>& keys, bool adversarial, Totals& t) {
    std::vector<int64_t> offsets, lengths;
    std::vector<ho::OrderSlot> slots;
    for (const auto& k : keys) {
        offsets.push_back(static_cast<int64_t>(slots.size()));
        lengths.push_back(static_cast<int64_t>(k.size()));
        for (size_t i = 0; i < k.size(); ++i) slots.push_back(ho::OrderSlot{k[i], static_cast<int64_t>(i)});
    }
    const int64_t arrays = static_cast<int64_t>(keys.size());
    ho::OrderSlot* d_slots = nullptr;
    int64_t *d_offsets = nullptr, *d_lengths = nullptr;
    int* d_status = nullptr;
    const size_t slot_bytes = std::max<size_t>(1, slots.size() * sizeof(ho::OrderSlot));
    bool ok = check(cudaMalloc(&d_slots, slot_bytes), "cudaMalloc") &&
              check(cudaMalloc(&d_offsets, arrays * sizeof(int64_t)), "cudaMalloc") &&
              check(cudaMalloc(&d_lengths, arrays * sizeof(int64_t)), "cudaMalloc") &&
              check(cudaMalloc(&d_status, arrays * sizeof(int)), "cudaMalloc") &&
              check(cudaMemcpy(d_slots, slots.data(), slots.size() * sizeof(ho::OrderSlot),
                               cudaMemcpyHostToDevice), "copy") &&
              check(cudaMemcpy(d_offsets, offsets.data(), arrays * sizeof(int64_t), cudaMemcpyHostToDevice), "copy") &&
              check(cudaMemcpy(d_lengths, lengths.data(), arrays * sizeof(int64_t), cudaMemcpyHostToDevice), "copy");
    if (ok) {
        order_arrays_kernel<<<static_cast<unsigned>((arrays + 63) / 64), 64>>>(d_slots, d_offsets, d_lengths,
                                                                              arrays, d_status);
        ok = check(cudaGetLastError(), "launch") && check(cudaDeviceSynchronize(), "kernel");
    }
    std::vector<int> statuses(static_cast<size_t>(arrays), -1);
    if (ok)
        ok = check(cudaMemcpy(statuses.data(), d_status, arrays * sizeof(int), cudaMemcpyDeviceToHost), "copy") &&
             check(cudaMemcpy(slots.data(), d_slots, slots.size() * sizeof(ho::OrderSlot), cudaMemcpyDeviceToHost),
                   "copy");
    cudaFree(d_slots);
    cudaFree(d_offsets);
    cudaFree(d_lengths);
    cudaFree(d_status);
    if (!ok) return false;
    for (int64_t a = 0; a < arrays; ++a) {
        const std::vector<double>& k = keys[static_cast<size_t>(a)];
        const int64_t n = lengths[static_cast<size_t>(a)];
        std::vector<ho::OrderSlot> host(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) host[i] = ho::OrderSlot{k[i], i};
        const ho::OrderStatus host_form = ho::internal::order_slots<false>(host.data(), n);
        const ho::OrderStatus device = static_cast<ho::OrderStatus>(statuses[static_cast<size_t>(a)]);
        ++t.arrays;
        t.elements += n;
        if (adversarial) ++t.adversarial;
        bool good = device == host_form;
        if (device == ho::OrderStatus::unsupported_on_device) {
            ++t.unsupported;
            if (adversarial) ++t.adversarial_unsupported;
        } else if (good) {
            good = device == ho::OrderStatus::ok;
            const std::vector<int64_t> expected = curve_sort_cases::host_sort_order(k);
            const ho::OrderSlot* got = slots.data() + offsets[static_cast<size_t>(a)];
            for (int64_t r = 0; good && r < n; ++r) {
                const double want = k[static_cast<size_t>(expected[r])];
                good = got[r].index == expected[r] && std::memcmp(&got[r].key, &want, 8) == 0;
            }
        }
        if (!good && ++t.mismatches <= 10)
            std::printf("MISMATCH n=%lld device status %d host form %d\n", static_cast<long long>(n),
                        statuses[static_cast<size_t>(a)], static_cast<int>(host_form));
    }
    return true;
}

int main(int argc, char** argv) {
    const long long arrays = argc > 1 ? std::atoll(argv[1]) : 4000;
    const int64_t largest_adversarial = argc > 2 ? std::atoll(argv[2]) : 600;
    Totals t;
    std::mt19937_64 rng(4242);
    std::vector<std::vector<double>> batch;
    for (long long i = 0; i < arrays; ++i) {
        const int64_t n = 1 + static_cast<int64_t>(rng() % 2000);
        const int pattern = static_cast<int>(rng() % curve_sort_cases::k_patterns);
        batch.push_back(curve_sort_cases::make_keys(n, pattern, rng));
        if (batch.size() == 1024) {
            if (!run_batch(batch, false, t)) return 2;
            batch.clear();
        }
    }
    if (!batch.empty() && !run_batch(batch, false, t)) return 2;
    batch.clear();
    for (int64_t n : {int64_t{4096}, int64_t{65536}})
        for (int pattern = 0; pattern < curve_sort_cases::k_patterns; ++pattern)
            batch.push_back(curve_sort_cases::make_keys(n, pattern, rng));
    if (!run_batch(batch, false, t)) return 2;
    batch.clear();
    for (int64_t n = 17; n <= largest_adversarial; ++n) {
        std::vector<double> key;
        if (!tnx_sort_tests::worst_case_keys(n, &key)) return 2;
        batch.push_back(key);
    }
    if (!run_batch(batch, true, t)) return 2;
    std::printf("device host order: %lld arrays (%lld adversarial), %lld elements, %lld mismatches; "
                "unsupported_on_device on %lld arrays (%lld adversarial)\n",
                t.arrays, t.adversarial, t.elements, t.mismatches, t.unsupported, t.adversarial_unsupported);
    return t.mismatches == 0 && t.adversarial_unsupported > 0 ? 0 : 1;
}
