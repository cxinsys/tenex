// Driver: an allocation that fails inside the host curve projection
// (tenex/csrc/trajectory/curve).
//
// The replaced operator new counts the allocations of a projection and fails the one numbered `target`. Every
// allocation of the projection is made to fail in turn: those before its loop and those of the closest-point search
// of each range of points (the search stack of the range), on whichever threads the loop runs (the caller with one
// thread, an OpenMP team in a process that did not fork, the host pool of the package in a child of fork(), which
// the argument "pool" marks). Every projection with a failing allocation has to answer with internal_error, and the
// projection has to work again afterwards with the same outputs.
//
// Output, one line each:
//   projection: ok
//   projection with a failing allocation: internal_error
//   projection again: same outputs
// and on standard error the number of allocations of a projection and of the projections that failed.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "common/host_loops.h"
#include "curve/curve_projection.h"

namespace {
// 0: off; 1: count the allocations; 2: count them and fail the one numbered `target`
std::atomic<int> mode{0};
std::atomic<long> counted{0};
std::atomic<long> target{-1};
std::atomic<int> failed{0};
}  // namespace

void* operator new(std::size_t size) {
    const int now = mode.load(std::memory_order_relaxed);
    if (now != 0) {
        const long index = counted.fetch_add(1, std::memory_order_relaxed);
        if (now == 2 && index == target.load(std::memory_order_relaxed)) {
            failed.store(1, std::memory_order_relaxed);
            throw std::bad_alloc();
        }
    }
    void* pointer = std::malloc(size == 0 ? 1 : size);
    if (pointer == nullptr) throw std::bad_alloc();
    return pointer;
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

struct Outputs {
    std::vector<double> projected, lambda, distance;
    std::vector<int64_t> order;
    double total = 0.0;
    Outputs(int64_t n, int64_t d)
        : projected(static_cast<size_t>(n * d)), lambda(static_cast<size_t>(n)),
          distance(static_cast<size_t>(n)), order(static_cast<size_t>(n)) {}
    bool operator==(const Outputs& other) const {
        const auto same = [](const std::vector<double>& a, const std::vector<double>& b) {
            return std::memcmp(a.data(), b.data(), sizeof(double) * a.size()) == 0;
        };
        return same(projected, other.projected) && same(lambda, other.lambda) &&
               same(distance, other.distance) && order == other.order &&
               std::memcmp(&total, &other.total, sizeof(double)) == 0;
    }
};

}  // namespace

int main(int argc, char** argv) {
    using tnx_traj::Status;
    if (argc > 1 && std::strcmp(argv[1], "pool") == 0) tnx_traj::mark_forked_child();
    // More segments than one group of the culled closest-point search, so that each range of points keeps a search
    // stack.
    const int64_t n = 4000, d = 3, m = 200;
    std::vector<double> x(static_cast<size_t>(n * d)), curve(static_cast<size_t>(m * d));
    std::uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
    const auto uniform = [&state]() {
        state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        return static_cast<double>(state >> 11) * 0x1p-53;
    };
    for (int64_t k = 0; k < m; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(m - 1);
        curve[k * d + 0] = 10.0 * t;
        curve[k * d + 1] = std::sin(6.0 * t);
        curve[k * d + 2] = t * t;
    }
    for (int64_t i = 0; i < n; ++i) {
        const double t = uniform();
        x[i * d + 0] = 10.0 * t + 0.3 * (uniform() - 0.5);
        x[i * d + 1] = std::sin(6.0 * t) + 0.3 * (uniform() - 0.5);
        x[i * d + 2] = t * t + 0.3 * (uniform() - 0.5);
    }
    const auto project = [&](Outputs& out) {
        return tnx_traj::curve::project_onto_polyline_host(
            x.data(), n, d, curve.data(), m, 2.0, out.projected.data(), out.order.data(),
            out.lambda.data(), out.distance.data(), &out.total);
    };

    Outputs first(n, d), scratch(n, d), again(n, d);
    Status status = project(first);
    std::printf("projection: %s\n", status == Status::ok ? "ok" : "failed");

    // the allocations of one projection (the threads of the loop exist from the first projection on)
    counted.store(0);
    mode.store(1);
    status = project(scratch);
    mode.store(0);
    const long allocations = counted.load();
    bool every = status == Status::ok && scratch == first && allocations > 0;
    // each of them failing in turn (a few more than counted: the ranges of a team may allocate a little more or less)
    long failures = 0;
    for (long k = 0; k < allocations + 8 && every; ++k) {
        Outputs out(n, d);
        counted.store(0);
        failed.store(0);
        target.store(k);
        mode.store(2);
        status = project(out);
        mode.store(0);
        if (failed.load() != 0) {
            ++failures;
            every = status == Status::internal_error;
            if (!every) std::fprintf(stderr, "allocation %ld of %ld failing: status %d\n", k, allocations,
                                     static_cast<int>(status));
        } else {
            every = status == Status::ok && out == first;     // (the run made fewer allocations)
        }
    }
    every = every && failures >= allocations;
    std::fprintf(stderr, "allocations of a projection: %ld, projections with a failing allocation: %ld\n",
                 allocations, failures);
    std::printf("projection with a failing allocation: %s\n", every ? "internal_error" : "another status");

    status = project(again);
    std::printf("projection again: %s\n",
                status == Status::ok && again == first ? "same outputs" : "other outputs");

    return 0;
}
