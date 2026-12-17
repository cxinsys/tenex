// estimate_size_factors() and preprocess_cds(method = "PCA" or "LSI") of the Monocle 3 pathway on a CUDA device
// (monocle3_preprocess_cuda.h).
//
// Every value is formed with the operations of the exact path (trajectory/monocle3_preprocess/preprocess.cpp): the
// stored entries of a cell or a gene in order, and the kernels of OpenBLAS 0.3.33 at one thread for the vector
// operations of the truncated SVD (DGEMV and the fused chains of DGEMM on the GPU; DNRM2, DDOT, a sequential sum and
// the partial sums of DGEMM on the host). So the CUDA path returns the bits of the exact path. No atomic operation adds
// floating-point values, and the orders of the entries by gene and by cell are stable sorts of integer keys. Every
// product, sum and quotient is rounded on its own (explicit __dmul_rn, __dadd_rn, __ddiv_rn) unless it is written as a
// fused multiply-add (__fma_rn).
//
// Memory. Each stage takes the device memory it needs when that fits the room of the device, and otherwise works in
// batches whose size the room decides:
//   size factors, normalization, gene sums     ranges of cells; the sum of a gene continues from one range to the
//                                              next in cell order;
//   the kept matrix in both compressed forms   ranges of cells, the forms then held on the host;
//   column statistics, TF-IDF values           windows of kept genes or of cells over the forms;
//   truncated SVD                              each form and basis on the device or on the host, its operations
//                                              where it lives (those of the exact path on the host): the forms of
//                                              the sparse products on the side of the shorter estimated time
//                                              (product_on_host: A x on the GPU for most matrices, A^T z of a few long
//                                              genes on the host), both on the device when the host does not hold
//                                              that plan, and what the device does not hold on the host
//                                              (choose_svd_plan, plan_svd, DeviceOps).
// A batch of the stages that sort holds at most 2^31 - 1 keys (sort_key_limit). Every value is formed by one thread,
// or by one chain that continues across batches and windows, from the same operands in the same order whatever the
// batches, so the results do not depend on the plan. The least units of the stages that run on the device (one cell
// or one kept gene with the vectors of its stage; the SVD has none, its least plan keeps every array on the host),
// bounded from what is known before any work, are checked when the call starts (start_call), with the copies of the
// results that the Python call makes on the device: a call whose largest least unit does not fit the device is refused
// before any work (tenex_memory::DeviceRefusal), and a call that starts runs to its end. The host memory of the call is
// checked then as well (tenex_memory::HostRefusal), as the largest of its phases with the plans that the stages make
// for the room of the device, with the cap of the kept entries of a batch lowered to what the host holds; between the
// stages the call gives the memory that it freed back to the system (return_free_host_memory). Only when the room of
// the device falls during the call (other processes) may a stage keep arrays on the host that the call did not count;
// it checks them when it makes them. The stable sorts write into outputs that a stage makes once and sort the same
// number of keys in every batch (padded_order), and a stage whose blocks do not fit the free memory of the device
// without the cached segments that hold no tensor releases them first (settle_cache), so the blocks that the allocator
// makes are those that the plan counts.
//
// Follows Monocle 3 1.4.27 (R/utils.R: estimate_size_factors, estimate_sf_sparse; R/preprocess_cds.R:
// preprocess_cds, normalize_expr_data, tfidf) (MIT license); notice below.
//
//   MIT License. YEAR: 2019. COPYRIGHT HOLDER: Cole Trapnell (monocle3 DESCRIPTION:
//   "License: MIT + file LICENSE").
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions:
//   The above copyright notice and this permission notice shall be included in all copies
//   or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//   INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//   OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "monocle3_preprocess_cuda.h"
#include "openblas_native/include/openblas033_native.h"
#include "pseudotime_memory.h"
#include "test_hooks.h"
#include "trajectory/common/host_loops.h"
#include "trajectory/common/parallel_ranges.h"
#include "trajectory/elementary/elementary.h"
#include "trajectory/elementary/log1p.h"
#include "trajectory/elementary/log2.h"
#include "trajectory/monocle3_preprocess/partial_svd.h"

namespace tnx_pt::mprep_cuda {

PlanReport& last_plan() {
    thread_local PlanReport report;
    return report;
}

namespace {

namespace mp = tnx_traj::mprep;
using tnx_traj::Status;

constexpr int kThreads = 256;
constexpr int kWarp = 32;

void check_launch() { C10_CUDA_KERNEL_LAUNCH_CHECK(); }

unsigned blocks_for(int64_t items, int threads) {
    return static_cast<unsigned>(std::max<int64_t>(1, (items + threads - 1) / threads));
}

// The room of a plan: the free memory of the device for the blocks of a stage (tnx_pt::memory::device_room), within
// the room of a unit (device_capacity).
int64_t plan_room(c10::DeviceIndex device) {
    return std::min(tnx_pt::memory::device_room(device), tnx_pt::memory::device_capacity(device));
}

int64_t need_of(const std::vector<int64_t>& blocks, c10::DeviceIndex device) {
    return tnx_pt::memory::blocks_need(blocks, device);
}

void note_need(int64_t need) { last_plan().need_bytes = std::max(last_plan().need_bytes, need); }
void note_batches(int64_t count) { last_plan().batches = std::max(last_plan().batches, count); }

// Arrays that stay on the host: refused before they are allocated when the host memory that is available now (when
// known) does not hold them.
void require_host(int64_t bytes, const std::string& what) {
    const int64_t room = tnx_pt::memory::available_host_bytes();
    if (room >= 0 && bytes > room)
        throw tenex_memory::HostRefusal(what + " needs " + tenex_memory::grouped(static_cast<uint64_t>(bytes)) +
                                        " bytes of host memory, and " +
                                        tenex_memory::grouped(static_cast<uint64_t>(room)) + " bytes are available");
}

// The plan of the truncated SVD: where each of its arrays lives (the device or the host) and the rows of a window of
// the restart products on the device (plan_svd).
struct SvdPlan {
    bool rows_on_device = false;   // the row form of the kept matrix: the products A x on the device
    bool cols_on_device = false;   // the column form: the products A^T z on the device
    bool q_on_device = false;      // the left basis (cells x w) and the work on it
    bool p_on_device = false;      // the right basis (kept genes x w), r and the work on them
    int64_t window_rows = 1;
};

// The plan of a call that start_call made before any work and checked against the host memory with the rest of the
// call: whether the kept matrix is built in batches with both forms on the host (host_forms) with the cap of the kept
// entries of a batch, and the plan of the SVD with its host memory. A stage that needs more host memory than this
// plan counted (the room of the device fell during the call: other processes) checks it when it makes the arrays.
struct CallPlan {
    bool host_forms = false;
    int64_t piece_entries = 0;
    bool svd_planned = false;
    SvdPlan svd;
    int64_t svd_host_bytes = 0;
};
CallPlan& call_plan() {
    thread_local CallPlan plan;
    return plan;
}

// The form of the step that the test hook preprocess_cuda_form requests ("device" or "host"), or "" for the plan.
std::string requested_form() {
    const char* form = tenex_hooks::get("preprocess_cuda_form");
    if (form == nullptr) return "";
    const std::string value(form);
    if (value != "host" && value != "device")
        throw std::invalid_argument("the hook preprocess_cuda_form must be host or device");
    return value;
}

// The keys of a stable sort of a batch: at most 2^31 - 1 (at::sort refuses more along a dimension), or the bound of the
// test hook preprocess_sort_keys. (A batch holds one cell at least: the stages take the larger of this and their least
// unit, which is below 2^31 for a cell of at most 2^31 - 1 genes.)
int64_t sort_key_limit() {
    const int64_t limit = std::numeric_limits<int32_t>::max();
    const char* value = tenex_hooks::get("preprocess_sort_keys");
    if (value == nullptr || value[0] == '\0') return limit;
    return std::max<int64_t>(1, std::min<int64_t>(limit, std::atoll(value)));
}

// Before a stage makes its blocks. The plans count the segments of the allocator cache that hold no tensor as room, but
// the allocator places blocks in them by its own rules (a small block never takes a segment of the large pool, and a
// segment that a block split is no longer released), so blocks that do not fit the free memory of the device without
// those segments release them first (release_cache_for) and take new segments, as the plans then count them. Returns
// whether it released the cache. (Test bounds emulate a device without the segments of this process: no release.)
bool settle_cache(const std::vector<int64_t>& blocks, c10::DeviceIndex device) {
    if (tnx_pt::memory::device_bound() >= 0 || tnx_pt::memory::plan_bound() >= 0) return false;
    const int64_t cached = tnx_pt::memory::unused_cached_bytes(device);
    if (cached <= 0) return false;
    std::vector<int64_t> small_free, large_free;
    tnx_pt::memory::plan_free_blocks(device, &small_free, &large_free);
    const int64_t fresh = tnx_pt::memory::new_segment_bytes(blocks, small_free, large_free);
    const int64_t free_room = plan_room(device) - cached;
    return fresh > free_room && tnx_pt::memory::release_cache_for(device, fresh - free_room);
}

// The free memory of the C library given back to the system between the stages of a call: glibc keeps freed blocks for
// reuse (in the heap of each thread), so the resident memory of a later stage would also hold the blocks that the
// stages before it freed, beyond what the host plan of the call counts.
void return_free_host_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

// ---------------------------------------------------------------- batches

// Consecutive ranges [s0, s1) of segments with at most `entries` entries of `ptr` (segments + 1 offsets), at most
// `second` entries of `ptr2` when given, and at most `count` segments each; one segment at least.
std::vector<std::pair<int64_t, int64_t>> segment_ranges(const int64_t* ptr, int64_t segments, int64_t entries,
                                                        int64_t count, const int64_t* ptr2 = nullptr,
                                                        int64_t second = 0) {
    std::vector<std::pair<int64_t, int64_t>> ranges;
    int64_t s0 = 0;
    while (s0 < segments) {
        int64_t s1 = (std::upper_bound(ptr + s0 + 1, ptr + segments + 1, ptr[s0] + entries) - ptr) - 1;
        if (ptr2 != nullptr)
            s1 = std::min<int64_t>(s1, (std::upper_bound(ptr2 + s0 + 1, ptr2 + segments + 1, ptr2[s0] + second) - ptr2) - 1);
        s1 = std::min(s1, s0 + count);
        if (s1 <= s0) s1 = s0 + 1;
        ranges.emplace_back(s0, s1);
        s0 = s1;
    }
    return ranges;
}

// The caps of the batches of a stage: entries, segments and a second count of entries.
struct Caps {
    int64_t entries = 0, segments = 0, second = 0;
};

// The caps of a stage whose blocks at one time are blocks_of(caps): the totals when they fit the room of the device,
// else the largest share of the totals that fits (at least the least unit, which start_call has checked; the check here
// guards a device that other processes filled since).
template <class BlocksOf>
Caps choose_caps(const Caps& total, const Caps& least, const BlocksOf& blocks_of, int64_t room,
                 c10::DeviceIndex device) {
    if (need_of(blocks_of(total), device) <= room) return total;
    constexpr int64_t steps = int64_t{1} << 20;
    auto share = [&](int64_t q) {
        auto part = [&](int64_t all, int64_t low) {
            const int64_t scaled = static_cast<int64_t>((static_cast<long double>(all) * q + steps - 1) / steps);
            return std::max(low, std::min(all, scaled));
        };
        return Caps{part(total.entries, least.entries), part(total.segments, least.segments),
                    part(total.second, least.second)};
    };
    if (need_of(blocks_of(share(0)), device) > room) return least;
    int64_t low = 0, high = steps;
    while (low < high) {
        const int64_t middle = low + (high - low + 1) / 2;
        if (need_of(blocks_of(share(middle)), device) <= room) low = middle;
        else high = middle - 1;
    }
    return share(low);
}

template <class BlocksOf>
Caps plan_caps(const std::string& what, const Caps& total, const Caps& least, const BlocksOf& blocks_of,
               c10::DeviceIndex device) {
    for (int pass = 0;; ++pass) {
        if (need_of(blocks_of(total), device) > plan_room(device))
            tnx_pt::memory::require_blocks_room(what, blocks_of(least), device);
        const Caps caps = choose_caps(total, least, blocks_of, plan_room(device), device);
        // (a release of the cache: the plan again, for the free memory)
        if (pass == 0 && settle_cache(blocks_of(caps), device)) continue;
        note_need(need_of(blocks_of(caps), device));
        return caps;
    }
}

// ---------------------------------------------------------------- kernels: size factors and normalization

// The totals of the cells [0, n) of a batch (ptr: their n + 1 offsets into the stored entries, base: the offset of
// the first entry of the batch).
__global__ void cell_totals_kernel(const int64_t* __restrict__ ptr, int64_t base, const double* __restrict__ value,
                                   int64_t n, bool round_exprs, bool log_total, double* __restrict__ raw,
                                   double* __restrict__ total, double* __restrict__ numerator,
                                   double* __restrict__ mean_input) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= n) return;
    double r = 0.0, t = 0.0;
    for (int64_t e = ptr[c] - base; e < ptr[c + 1] - base; ++e) {
        const double v = value[e];
        r = __dadd_rn(r, v);
        t = __dadd_rn(t, round_exprs ? rint(v) : v);
    }
    raw[c] = r;
    total[c] = t;
    const double l = tnx_traj::elem::log_ref(t, true);
    numerator[c] = log_total ? l : t;
    mean_input[c] = log_total ? tnx_traj::elem::log_ref(l, true) : l;
}

__global__ void size_factor_kernel(const double* __restrict__ numerator, double divisor, int64_t n,
                                   double* __restrict__ out) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double sf = __ddiv_rn(numerator[c], divisor);
    out[c] = isnan(sf) ? 1.0 : sf;
}

// The normalized value of every stored entry of the cells [0, n) of a batch (a warp for each cell) and, when asked,
// the cell of every entry (first_cell + c).
__global__ void normalize_kernel(const int64_t* __restrict__ ptr, int64_t base, const double* __restrict__ value,
                                 const double* __restrict__ sf, int64_t n_cells, int64_t first_cell, int method,
                                 double* __restrict__ out, int32_t* __restrict__ entry_cell) {
    const int64_t c = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    if (c >= n_cells) return;
    const double s = sf[c];
    for (int64_t e = ptr[c] - base + lane; e < ptr[c + 1] - base; e += kWarp) {
        const double x = value[e];
        double v = x;
        if (method != static_cast<int>(mp::NormMethod::none)) {
            const double y = __ddiv_rn(x, s);
            v = method == static_cast<int>(mp::NormMethod::log) ? tnx_traj::elem::log2_ref(__dadd_rn(y, 1.0), true) : y;
        }
        out[e] = v;
        if (entry_cell != nullptr) entry_cell[e] = static_cast<int32_t>(first_cell + c);
    }
}

// bounds[k] = the first position of the sorted keys whose key is at least first + k, for k in [0, count].
__global__ void lower_bounds_kernel(const int32_t* __restrict__ sorted, int64_t n, int64_t count, int64_t first,
                                    int64_t* __restrict__ bounds) {
    const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k > count) return;
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (static_cast<int64_t>(sorted[mid]) < first + k) lo = mid + 1; else hi = mid;
    }
    bounds[k] = lo;
}

template <class T>
__global__ void gather_kernel(const T* __restrict__ source, const int64_t* __restrict__ index, int64_t n,
                              T* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = source[index[i]];
}

// The sum of every gene continued over the entries of a batch (bounds: the runs of the genes in the order of the batch
// sorted by gene, which keeps the cell order), and its count of entries.
__global__ void gene_sums_kernel(const int64_t* __restrict__ bounds, const int64_t* __restrict__ order,
                                 const double* __restrict__ normalized, int64_t n_genes, double* __restrict__ sums,
                                 int64_t* __restrict__ counts) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_genes) return;
    const int64_t e0 = bounds[g], e1 = bounds[g + 1];
    if (e0 == e1) return;
    double s = sums[g];
    for (int64_t e = e0; e < e1; ++e) s = __dadd_rn(s, normalized[order[e]]);
    sums[g] = s;
    counts[g] += e1 - e0;
}

// The entries of every kept gene in a batch.
__global__ void run_lengths_kernel(const int64_t* __restrict__ bounds, const int64_t* __restrict__ kept,
                                   int64_t n_kept, int64_t* __restrict__ lengths) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < n_kept) lengths[j] = bounds[kept[j] + 1] - bounds[kept[j]];
}

// The column pieces of the kept genes of a batch (a warp for each kept gene): its cells, values and column position,
// at piece_ptr[j].
__global__ void kept_runs_kernel(const int64_t* __restrict__ bounds, const int64_t* __restrict__ order,
                                 const int32_t* __restrict__ entry_cell, const double* __restrict__ normalized,
                                 const int64_t* __restrict__ kept, const int64_t* __restrict__ piece_ptr,
                                 int64_t n_kept, int32_t* __restrict__ cell, double* __restrict__ value,
                                 int32_t* __restrict__ column) {
    const int64_t j = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    if (j >= n_kept) return;
    const int64_t g = kept[j], from = bounds[g], to = piece_ptr[j];
    const int64_t count = bounds[g + 1] - from;
    for (int64_t t = lane; t < count; t += kWarp) {
        const int64_t source = order[from + t];
        cell[to + t] = entry_cell[source];
        value[to + t] = normalized[source];
        column[to + t] = static_cast<int32_t>(j);
    }
}

// ---------------------------------------------------------------- kernels: the passes over the kept matrix

// The sequential sum of the entries of every segment [0, n) of a window (ptr: n + 1 offsets, base: the offset of the
// first entry of the window).
__global__ void segment_totals_kernel(const int64_t* __restrict__ ptr, int64_t base, const double* __restrict__ value,
                                      int64_t n, double* __restrict__ out) {
    const int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= n) return;
    double total = 0.0;
    for (int64_t e = ptr[s] - base; e < ptr[s + 1] - base; ++e) total = __dadd_rn(total, value[e]);
    out[s] = total;
}

// The mean and standard deviation of every column of a window of the column form, as column_statistics of the exact
// path.
__global__ void column_statistics_kernel(const int64_t* __restrict__ ptr, int64_t base, const double* __restrict__ value,
                                         int64_t n, int64_t m, double* __restrict__ center, double* __restrict__ spread) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int64_t e0 = ptr[j] - base, e1 = ptr[j + 1] - base;
    double total = 0.0;
    for (int64_t e = e0; e < e1; ++e) total = __dadd_rn(total, value[e]);
    const double mean = __ddiv_rn(total, static_cast<double>(m));
    const double zeros = static_cast<double>(m - (e1 - e0));
    double squares = __dmul_rn(__dmul_rn(zeros, mean), mean);
    for (int64_t e = e0; e < e1; ++e) {
        const double d = __dsub_rn(value[e], mean);
        squares = __dadd_rn(squares, __dmul_rn(d, d));
    }
    center[j] = mean;
    spread[j] = __dsqrt_rn(__ddiv_rn(squares, static_cast<double>(m - 1)));
}

// LSI: the number of positive values of every segment of a window of the column form, as a double.
__global__ void positive_counts_kernel(const int64_t* __restrict__ ptr, int64_t base, const double* __restrict__ value,
                                       int64_t n, double* __restrict__ out) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n) return;
    int64_t count = 0;
    for (int64_t e = ptr[g] - base; e < ptr[g + 1] - base; ++e)
        if (value[e] > 0.0) ++count;
    out[g] = static_cast<double>(count);
}

// LSI: the TF-IDF value of every entry of a window (a warp for each segment), as lsi_value of the exact path: in the
// column form (by_gene) the segment is the kept gene first + s and the index the cell, in the row form the segment is
// the cell first + s and the index the kept gene. Counts the values that are not finite.
__global__ void tf_idf_kernel(const int64_t* __restrict__ ptr, int64_t base, const int32_t* __restrict__ index,
                              int64_t segments, int64_t first, bool by_gene, const double* __restrict__ cell_sums,
                              const double* __restrict__ idf, double scale_factor, double* __restrict__ value,
                              unsigned long long* __restrict__ not_finite) {
    const int64_t s = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x % kWarp);
    if (s >= segments) return;
    for (int64_t e = ptr[s] - base + lane; e < ptr[s + 1] - base; e += kWarp) {
        const int64_t cell = by_gene ? index[e] : first + s, gene = by_gene ? first + s : index[e];
        const double tf = __ddiv_rn(value[e], cell_sums[cell]);
        const double v = __dmul_rn(tnx_traj::elem::log1p_ref(__dmul_rn(tf, scale_factor), true), idf[gene]);
        value[e] = v;
        if (!isfinite(v)) atomicAdd(not_finite, 1ull);
    }
}

// ---------------------------------------------------------------- kernels: the vector operations of the SVD
//
// Each kernel gives every element the operations of the exact path (preprocess.cpp with the OpenBLAS 0.3.33 kernels
// of tenex/csrc/openblas_native at one thread), so the CUDA path returns its bits.

__global__ void divide_kernel(const double* __restrict__ x, const double* __restrict__ s, int64_t n,
                              double* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __ddiv_rn(x[i], s[i]);
}

// The sum over the stored entries of every segment of a window (a cell in kept-gene order, or a gene in cell order) of
// value[e] x[index[e]], each product rounded and the products added in order from +0, as the loops of the exact path
// form it. A warp takes a segment: its 32 lanes form the products of a tile of 256 entries, and lane 0 adds them in
// order. For the right products (`right`) the sum is then added to +0 and divided by the scale of the gene.
constexpr int kSegmentWarps = 8;
constexpr int kSegmentTile = 256;
__global__ void __launch_bounds__(kSegmentWarps * kWarp)
segment_sums_kernel(const int64_t* __restrict__ ptr, int64_t base, const int32_t* __restrict__ index,
                    const double* __restrict__ value, const double* __restrict__ x, int64_t segments, bool right,
                    const double* __restrict__ spread, double* __restrict__ out) {
    __shared__ double tile[kSegmentWarps][kSegmentTile];
    const int warp = static_cast<int>(threadIdx.x) / kWarp, lane = static_cast<int>(threadIdx.x) % kWarp;
    const int64_t s = static_cast<int64_t>(blockIdx.x) * kSegmentWarps + warp;
    if (s >= segments) return;
    const int64_t e0 = ptr[s] - base, e1 = ptr[s + 1] - base;
    double acc = 0.0;
    for (int64_t start = e0; start < e1; start += kSegmentTile) {
        const int count = static_cast<int>(min(static_cast<int64_t>(kSegmentTile), e1 - start));
        // (the products of the lanes issued together; each rounded on its own)
        double product[kSegmentTile / kWarp];
#pragma unroll
        for (int q = 0; q < kSegmentTile / kWarp; ++q) {
            const int t = lane + q * kWarp;
            product[q] = t < count ? __dmul_rn(value[start + t], x[index[start + t]]) : 0.0;
        }
#pragma unroll
        for (int q = 0; q < kSegmentTile / kWarp; ++q) tile[warp][lane + q * kWarp] = product[q];
        __syncwarp();
        if (lane == 0) {
            int t = 0;
            for (; t + 8 <= count; t += 8) {
#pragma unroll
                for (int u = 0; u < 8; ++u) acc = __dadd_rn(acc, tile[warp][t + u]);
            }
            for (; t < count; ++t) acc = __dadd_rn(acc, tile[warp][t]);
        }
        __syncwarp();
    }
    if (lane != 0) return;
    if (right) {
        acc = __dadd_rn(0.0, acc);
        if (spread != nullptr) acc = __ddiv_rn(acc, spread[s]);
    }
    out[s] = acc;
}

__global__ void subtract_kernel(double* __restrict__ y, int64_t n, double offset) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __dsub_rn(y[i], offset);
}

__global__ void center_right_kernel(double* __restrict__ f, int64_t n, double weight,
                                    const double* __restrict__ center, const double* __restrict__ spread) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n) return;
    double shift = __dmul_rn(weight, center[g]);
    if (spread != nullptr) shift = __ddiv_rn(shift, spread[g]);
    f[g] = __dsub_rn(f[g], shift);
}

// DGEMV "T" (dgemv_t_4.c) over the rows [r0, r1) of a row window a (lda) of the block: parts[(j * blocks + b) * 4 +
// lane] continues the lane `lane` of the kernel of column j over row block b (blocks of 2048 rows, the last one of
// `last_rows`) with the rows of the block in the window. The columns of the groups of 4 take four fused lanes by row
// mod 4; a pair of columns after them two lanes by row parity with the products rounded; a last single column four
// lanes by row mod 4 with the products rounded. Each lane is one thread; parts starts at +0 before the first window.
constexpr int64_t kGemvRows = 2048;
__global__ void gemv_t_window_kernel(const double* __restrict__ a, int64_t lda, int64_t r0, int64_t r1, int64_t cols,
                                     const double* __restrict__ x, int64_t blocks, int64_t full_blocks,
                                     int64_t last_rows, double* __restrict__ parts) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= blocks * cols * 4) return;
    const int lane = static_cast<int>(t % 4);
    const int64_t jb = t / 4, j = jb / blocks, b = jb % blocks;
    const int64_t row0 = b * kGemvRows, nb = b < full_blocks ? kGemvRows : last_rows;
    const int64_t lo = max(row0, r0), hi = min(row0 + nb, r1);
    if (lo >= hi) return;
    const int64_t grouped = cols & ~int64_t{3};
    const bool pair = j >= grouped && (cols & 2) && j < grouped + 2;
    if (pair && lane >= 2) return;
    const int64_t step = pair ? 2 : 4;
    // the first row of the window in the lane: (row - row0) mod step == lane
    const int64_t offset = (lo - row0) % step;
    const int64_t first = lo + (lane - offset + step) % step;
    const double* column = a + j * lda;
    double acc = parts[t];
    if (j < grouped) {
        for (int64_t i = first; i < hi; i += step) acc = __fma_rn(column[i - r0], x[i], acc);
    } else {
        for (int64_t i = first; i < hi; i += step) acc = __dadd_rn(acc, __dmul_rn(column[i - r0], x[i]));
    }
    parts[t] = acc;
}

// h_j = the kernel results of column j over the blocks ((l0 + l2) + (l1 + l3) for four lanes, l0 + l1 for two) added
// in block order with alpha 1 (h + part for the groups of 4, fma(part, 1, h) for the others), from h = +0, then the
// rows after the last multiple of 4 (the scalar forms of dgemv_t_4.c; tail points at the first of them in column 0,
// tail_lda apart).
__global__ void gemv_t_finish_kernel(const double* __restrict__ tail, int64_t tail_lda, int64_t rows, int64_t cols,
                                     const double* __restrict__ x, int64_t blocks, const double* __restrict__ parts,
                                     double* __restrict__ h) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    const int64_t grouped_end = cols & ~int64_t{3};
    const bool grouped = j < grouped_end, pair = !grouped && (cols & 2) && j < grouped_end + 2;
    double acc = 0.0;
    for (int64_t b = 0; b < blocks; ++b) {
        const double* l = parts + (j * blocks + b) * 4;
        const double part = pair ? __dadd_rn(l[0], l[1]) : __dadd_rn(__dadd_rn(l[0], l[2]), __dadd_rn(l[1], l[3]));
        acc = grouped ? __dadd_rn(acc, __dmul_rn(part, 1.0)) : __fma_rn(part, 1.0, acc);
    }
    const int64_t count = rows & 3, first = rows - count;
    const double* column = tail + j * tail_lda;
    if (count == 3) {
        const double x0 = __dmul_rn(x[first], 1.0), x1 = __dmul_rn(x[first + 1], 1.0), x2 = __dmul_rn(x[first + 2], 1.0);
        acc = __dadd_rn(acc, __fma_rn(column[2], x2, __fma_rn(column[0], x0, __dmul_rn(column[1], x1))));
    } else if (count == 2) {
        const double x0 = __dmul_rn(x[first], 1.0), x1 = __dmul_rn(x[first + 1], 1.0);
        acc = __dadd_rn(acc, __fma_rn(column[0], x0, __dmul_rn(column[1], x1)));
    } else if (count == 1) {
        acc = __fma_rn(column[0], __dmul_rn(x[first], 1.0), acc);
    }
    h[j] = acc;
}

// DGEMV "N" (dgemv_n_4.c) with alpha -1 and beta 1 over the rows [r0, r1) of a row window a (lda) of the block:
// y_i <- y_i - (row i of A) h, every row by the kernels of its position among all `rows`: a row before the last
// multiple of 4 takes the groups of 4 columns (s = a1 x1, then fused a0 x0, a2 x2, a3 x3; y = fma(s, alpha, y)), a pair
// of columns (fma(a0, x0, a1 x1)) and a last column (y + a (x alpha)); a row after it one fused chain over all
// columns, y = fma(alpha, t, y).
__global__ void gemv_n_window_kernel(const double* __restrict__ a, int64_t lda, int64_t r0, int64_t r1, int64_t rows,
                                     int64_t cols, const double* __restrict__ h, double* __restrict__ y) {
    const int64_t i = r0 + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= r1) return;
    const double* row = a + (i - r0);
    constexpr double alpha = -1.0;
    double out = y[i];
    if (i < rows - (rows & 3)) {
        const int64_t groups = cols >> 2;
        for (int64_t q = 0; q < groups; ++q) {
            const int64_t c = 4 * q;
            double s = __dmul_rn(row[(c + 1) * lda], h[c + 1]);
            s = __fma_rn(row[c * lda], h[c], s);
            s = __fma_rn(row[(c + 2) * lda], h[c + 2], s);
            s = __fma_rn(row[(c + 3) * lda], h[c + 3], s);
            out = __fma_rn(s, alpha, out);
        }
        int64_t c = 4 * groups;
        if (cols & 2) {
            const double s = __fma_rn(row[c * lda], h[c], __dmul_rn(row[(c + 1) * lda], h[c + 1]));
            out = __fma_rn(s, alpha, out);
            c += 2;
        }
        if (cols & 1) out = __dadd_rn(out, __dmul_rn(row[c * lda], __dmul_rn(h[c], alpha)));
    } else {
        double t = 0.0;
        for (int64_t c = 0; c < cols; ++c) t = __fma_rn(row[c * lda], h[c], t);
        out = __fma_rn(alpha, t, out);
    }
    y[i] = out;
}

__global__ void scale_kernel(double* __restrict__ x, int64_t n, double s) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __dmul_rn(x[i], s);
}

__global__ void scaled_copy_kernel(const double* __restrict__ x, int64_t n, double s, double* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __dmul_rn(x[i], s);
}

__global__ void axpy_kernel(double a, const double* __restrict__ x, double* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __fma_rn(a, x[i], y[i]);
}

// The rows [r0, r1) of out (window, ldo) <- M R for a row window m (lda) of M (rows x depth) and R (depth x cols,
// column-major), as the level-3 DGEMM driver forms the rows of its fused chains: in each K panel one fused chain from
// +0, added to the element by fma(acc, 1, c) from c = +0.
__global__ void chain_window_kernel(const double* __restrict__ m, int64_t lda, int64_t window_rows,
                                    const double* __restrict__ r, int64_t depth, int64_t cols,
                                    const int64_t* __restrict__ panels, int panel_count, double* __restrict__ out,
                                    int64_t ldo) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= window_rows * cols) return;
    const int64_t c = t / window_rows, i = t % window_rows;
    double value = 0.0;
    for (int p = 0; p < panel_count; ++p) {
        double acc = 0.0;
        for (int64_t l = panels[p]; l < panels[p + 1]; ++l) acc = __fma_rn(m[i + l * lda], r[l + c * depth], acc);
        value = __fma_rn(acc, 1.0, value);
    }
    out[i + c * ldo] = value;
}

// ---------------------------------------------------------------- device buffers

torch::Tensor doubles(int64_t n, c10::DeviceIndex device) {
    return torch::empty({std::max<int64_t>(1, n)}, torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kFloat64));
}
torch::Tensor longs(int64_t n, c10::DeviceIndex device) {
    return torch::empty({std::max<int64_t>(1, n)}, torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kInt64));
}
torch::Tensor ints(int64_t n, c10::DeviceIndex device) {
    return torch::empty({std::max<int64_t>(1, n)}, torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kInt32));
}

template <class T>
void upload(T* device_pointer, const T* host, int64_t n, cudaStream_t stream) {
    if (n > 0) C10_CUDA_CHECK(cudaMemcpyAsync(device_pointer, host, sizeof(T) * n, cudaMemcpyHostToDevice, stream));
}
template <class T>
void download(T* host, const T* device_pointer, int64_t n, cudaStream_t stream) {
    if (n > 0) C10_CUDA_CHECK(cudaMemcpyAsync(host, device_pointer, sizeof(T) * n, cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
}


__global__ void fill_keys_kernel(int32_t* __restrict__ keys, int64_t from, int64_t to, int32_t value) {
    const int64_t i = from + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < to) keys[i] = value;
}

// The stable order of the first `size` keys of a buffer of `cap` keys into the buffers `sorted` (int32) and `order`
// (int64) of `cap` entries that the stage made once, by a stable sort (so the order is unique: the same on every
// run): the keys sorted as `cap` keys (the rest set to the largest int32,
// so the keys of the batch come first in the same order). Every batch of a stage sorts the same number of keys into
// the same outputs, so the only blocks that the sort makes, its positions and its work, have the same sizes in every
// batch and take back the blocks that the sort of the previous batch freed.
void padded_order(torch::Tensor& keys, int64_t size, int64_t cap, torch::Tensor& sorted, torch::Tensor& order,
                  cudaStream_t stream) {
    if (size < cap) {
        fill_keys_kernel<<<blocks_for(cap - size, kThreads), kThreads, 0, stream>>>(
            keys.data_ptr<int32_t>(), size, cap, std::numeric_limits<int32_t>::max());
        check_launch();
    }
    torch::Tensor sorted_view = sorted.narrow(0, 0, cap), order_view = order.narrow(0, 0, cap);
    at::sort_out(sorted_view, order_view, keys.narrow(0, 0, cap), /*stable=*/true, /*dim=*/0, /*descending=*/false);
}

// The device memory of a stable order of n int32 keys by at::sort, as the allocator records it (PyTorch 2.12): the
// outputs, the sorted keys (4 n) and the order (8 n), which the stages make once (append_order_outputs), and the
// blocks that the sort makes while it runs, the positions (8 n) and the work of its radix sort (12.2 n bytes and at
// most 0.3 n + 64 KiB more, measured for n = 1e5 to 1e7; append_order_work).
void append_order_outputs(std::vector<int64_t>& blocks, int64_t n) { blocks.insert(blocks.end(), {4 * n, 8 * n}); }
void append_order_work(std::vector<int64_t>& blocks, int64_t n) {
    blocks.insert(blocks.end(), {8 * n, 12 * n + n / 4 + 65536});
}

// ---------------------------------------------------------------- the compressed forms of the kept matrix

// A compressed form of the cells x kept genes matrix: by cell (the entries of a cell in kept-gene order; index: the
// kept-gene position) or by kept gene (the entries of a gene in cell order; index: the cell). The offsets stay on the
// host; the entries are on the device (resident) or on the host.
struct Form {
    int64_t segments = 0, entries = 0, longest = 0;
    std::vector<int64_t> ptr;
    bool resident = false;
    torch::Tensor d_ptr, d_index, d_value;
    std::vector<int32_t> index;
    std::vector<double> value;

    void set_longest() {
        longest = 1;
        for (int64_t s = 0; s < segments; ++s) longest = std::max(longest, ptr[static_cast<size_t>(s + 1)] - ptr[static_cast<size_t>(s)]);
    }
    std::vector<int64_t> device_blocks() const { return {8 * (segments + 1), 4 * entries, 8 * entries}; }
};

void form_to_host(Form& f, cudaStream_t stream) {
    if (!f.resident) return;
    f.index.resize(static_cast<size_t>(f.entries));
    f.value.resize(static_cast<size_t>(f.entries));
    download(f.index.data(), f.d_index.data_ptr<int32_t>(), f.entries, stream);
    download(f.value.data(), f.d_value.data_ptr<double>(), f.entries, stream);
    f.d_ptr = f.d_index = f.d_value = torch::Tensor();
    f.resident = false;
}

void form_to_device(Form& f, c10::DeviceIndex device, cudaStream_t stream) {
    if (f.resident) return;
    f.d_ptr = longs(f.segments + 1, device);
    f.d_index = ints(f.entries, device);
    f.d_value = doubles(f.entries, device);
    upload(f.d_ptr.data_ptr<int64_t>(), f.ptr.data(), f.segments + 1, stream);
    upload(f.d_index.data_ptr<int32_t>(), f.index.data(), f.entries, stream);
    upload(f.d_value.data_ptr<double>(), f.value.data(), f.entries, stream);
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t>().swap(f.index);
    std::vector<double>().swap(f.value);
    f.resident = true;
}

// The device buffers of the windows of a form held on the host.
struct Staging {
    torch::Tensor ptr, index, value;
    int64_t entries = 0, segments = 0;

    static std::vector<int64_t> blocks(int64_t entries, int64_t segments) {
        return {8 * (segments + 1), 4 * entries, 8 * entries};
    }
    void allocate(int64_t e, int64_t s, c10::DeviceIndex device) {
        entries = e;
        segments = s;
        ptr = longs(s + 1, device);
        index = ints(e, device);
        value = doubles(e, device);
    }
};

struct Window {
    const int64_t* ptr;   // the offsets of the segments [s0, s1] (absolute)
    int64_t base;         // the offset of the first entry of the window
    int32_t* index;
    double* value;
    int64_t s0, s1;
};

// body(window) over the whole form when it is resident, else over windows of the staging buffers (uploaded from the
// host; with write_back the values are copied back after the body). Returns the number of windows.
template <class Body>
int64_t each_window(Form& f, Staging& staging, bool write_back, cudaStream_t stream, const Body& body) {
    if (f.resident) {
        body(Window{f.d_ptr.data_ptr<int64_t>(), 0, f.d_index.data_ptr<int32_t>(), f.d_value.data_ptr<double>(), 0,
                    f.segments});
        return 1;
    }
    const auto ranges = segment_ranges(f.ptr.data(), f.segments, staging.entries, staging.segments);
    for (const auto& [s0, s1] : ranges) {
        const int64_t e0 = f.ptr[static_cast<size_t>(s0)], e1 = f.ptr[static_cast<size_t>(s1)];
        upload(staging.ptr.data_ptr<int64_t>(), f.ptr.data() + s0, s1 - s0 + 1, stream);
        upload(staging.index.data_ptr<int32_t>(), f.index.data() + e0, e1 - e0, stream);
        upload(staging.value.data_ptr<double>(), f.value.data() + e0, e1 - e0, stream);
        body(Window{staging.ptr.data_ptr<int64_t>(), e0, staging.index.data_ptr<int32_t>(),
                    staging.value.data_ptr<double>(), s0, s1});
        if (write_back) download(f.value.data() + e0, staging.value.data_ptr<double>(), e1 - e0, stream);
    }
    return static_cast<int64_t>(ranges.size());
}

// ---------------------------------------------------------------- the truncated SVD on the device and on the host
//
// The vectors and the bases of the SVD and the two compressed forms of the kept matrix each live on the device or on
// the host, where the plan of the SVD puts them (SvdPlan). An operation runs where its operands live: on the GPU with
// the kernels above, on the host with the operations of the exact path (mp::sparse_left, mp::sparse_right,
// mp::basis_orthogonalize, mp::basis_times and the level-1 routines of tnx_ob033), which give the same bits. The norms
// (x87 sums of DNRM2), the inner product of the centering (DDOT), the sum of a left vector, the small-matrix kernels
// and the last rows of the restart products are formed on the host in any case, from copies of the vectors.
//
// A sparse product forms the value of a segment (a cell for A x, a kept gene for A^T z) as one sequential chain over
// its stored entries. On the GPU one warp forms a chain, so a product takes at least the time of its longest chain,
// one dependent double-precision add after the other (78 ns for each entry on an RTX PRO 6000, where a dependent add
// alone takes 36 ns: 98,631 entries in 7.7 ms), and the time of all its entries and segments at the rate of the
// device (61 ps for each entry and 230 ps for each segment: 6.7 million entries over 1,000,000 cells in 0.64 ms, 96
// million over 100,000 cells in 5.9 ms). On the host the threads share the segments; in timed runs of the call with
// each placement (1,000,000 cells x 23 kept genes with 6.7 and 21.3 million entries, 100,000 x 3,000 and 12,000 x
// 2,000, at 4 to 32 threads of a 32-core Threadripper PRO 9975WX) its products took about 566 ps for each entry and
// 5.6 ns for each segment divided by the square root of the threads. A column of the left basis moves between the host
// and the device at 18 ps a byte (pinned, PCIe 5). A product runs where these estimates give the shorter time
// (product_on_host): the products A^T z of 1,000,000 cells and 23 kept genes, for example, take 31 ms on the GPU and
// under 1 ms on the host, and the products A x of the same cells less time on the GPU at every thread count.

struct Basis {
    int64_t rows = 0, w = 0;
    bool resident = false;
    torch::Tensor device;
    std::vector<double> host;
    double* dcol(int64_t j) { return device.data_ptr<double>() + j * rows; }
    double* hcol(int64_t j) { return host.data() + j * rows; }
};

int64_t gemv_blocks(int64_t rows) {
    const int64_t body = rows & ~int64_t{3};
    return body / kGemvRows + (body % kGemvRows != 0 ? 1 : 0);
}

// The shape of the SVD: m cells, n kept genes, the working dimension w, the stored entries of the kept matrix, the most
// of a cell and of a kept gene, and the host threads.
struct SvdShape {
    int64_t m = 0, n = 0, w = 1, entries = 0, longest_row = 1, longest_col = 1, threads = 1;
    bool centered = false;   // PCA with scaling: A x subtracts an offset from every cell
};

// The side of the sparse products that the test hook preprocess_svd_products sets: "device" or "host" for both, or
// "<A x> <A^T z>" (for example "device host"); 0 when unset, 1 for the host, 2 for the device.
int hooked_side(bool left) {
    const char* side = tenex_hooks::get("preprocess_svd_products");
    if (side == nullptr || side[0] == '\0') return 0;
    const std::string value(side);
    const size_t space = value.find(' ');
    const std::string word = space == std::string::npos ? value : (left ? value.substr(0, space) : value.substr(space + 1));
    if (word != "host" && word != "device")
        throw std::invalid_argument("the hook preprocess_svd_products must be host or device, or two of them");
    return word == "host" ? 1 : 2;
}

// Whether a sparse product over `segments` segments (cells for A x, kept genes for A^T z) whose longest chain has
// `longest` entries takes less time on the host, with the move of a column of the left basis (8 m bytes at 18 ps a
// byte) to the side where the product runs (picoseconds; see the comment above):
//   device  max(longest x 78,000, entries x 61 + segments x 230);
//   host    (entries x 566 + segments x 5,620) / sqrt(threads), and for A x of a centered matrix the subtraction of
//           its offset from every cell on one thread (500 a cell).
// Only constants, the shape and the thread setting decide; the bits are the same on either side.
bool product_on_host(bool left, int64_t segments, int64_t longest, const SvdShape& s, bool q_on_device) {
    const int hooked = hooked_side(left);
    if (hooked != 0) return hooked == 1;
    const long double move = 8.0L * 18.0L * static_cast<long double>(s.m);
    const long double entries = static_cast<long double>(s.entries), count = static_cast<long double>(segments);
    const long double on_device = std::max(static_cast<long double>(longest) * 78000.0L, entries * 61.0L + count * 230.0L) +
                                  (q_on_device ? 0.0L : move);
    const long double threads = static_cast<long double>(std::max<int64_t>(1, s.threads));
    const long double on_host = (entries * 566.0L + count * 5620.0L) / std::sqrt(threads) + (q_on_device ? move : 0.0L) +
                                (left && s.centered ? 500.0L * static_cast<long double>(s.m) : 0.0L);
    return on_host < on_device;
}

std::vector<int64_t> form_blocks(int64_t segments, int64_t entries) {
    return {8 * (segments + 1), 4 * entries, 8 * entries};
}

// The device blocks that the SVD makes under a plan, in the order made (the forms that are on the device already,
// rows_resident and cols_resident, are not made again).
std::vector<int64_t> svd_blocks(const SvdShape& s, const SvdPlan& plan, bool rows_resident, bool cols_resident) {
    std::vector<int64_t> blocks;
    const bool products = plan.rows_on_device || plan.cols_on_device;
    if (plan.p_on_device) blocks.push_back(8 * s.n);                  // r
    if (products) {
        blocks.push_back(8 * s.n);                                     // x / s of a product A x
        if (!plan.p_on_device) blocks.push_back(8 * s.n);             // a column of the right basis, or r
        if (!plan.q_on_device) blocks.push_back(8 * s.m);             // a column of the left basis
    }
    if (plan.q_on_device || plan.p_on_device) {
        const int64_t rows = std::max(plan.q_on_device ? s.m : 0, plan.p_on_device ? s.n : 0);
        blocks.insert(blocks.end(), {8 * s.w, 32 * gemv_blocks(rows) * s.w, 24 * s.w, 8 * (s.w * s.w + s.w + 2),
                                     8 * plan.window_rows * s.w});
    }
    if (plan.rows_on_device && !rows_resident)
        for (const int64_t b : form_blocks(s.m, s.entries)) blocks.push_back(b);
    if (plan.cols_on_device && !cols_resident)
        for (const int64_t b : form_blocks(s.n, s.entries)) blocks.push_back(b);
    if (plan.q_on_device) blocks.push_back(8 * s.m * s.w);
    if (plan.p_on_device) blocks.push_back(8 * s.n * s.w);
    return blocks;
}

// The host memory of the SVD under a plan beside the offsets of the forms and the pinned vector of the moves (bytes):
// the vectors of the host operations and a random draw, the forms and the bases that live on the host (with the work
// of the in-place restart products of a basis there), the small SVD, and U and V (k columns).
int64_t svd_host_bytes(const SvdShape& s, const SvdPlan& plan, int64_t k) {
    int64_t bytes = 4 * 8 * s.n + 8 * std::max(s.m, s.n);
    if (!plan.rows_on_device) bytes += 12 * s.entries;
    if (!plan.cols_on_device) bytes += 12 * s.entries;
    if (!plan.q_on_device) bytes += 8 * s.m * s.w;
    if (!plan.p_on_device) bytes += 8 * s.n * s.w;
    if (!plan.q_on_device || !plan.p_on_device)
        bytes += std::max(plan.q_on_device ? 0 : mp::basis_times_in_place_bytes(s.m, s.w, s.w, s.threads),
                          plan.p_on_device ? 0 : mp::basis_times_in_place_bytes(s.n, s.w, s.w, s.threads));
    // (a restart product of a basis on the device: the right-hand side and the last rows)
    if (plan.q_on_device || plan.p_on_device) bytes += 8 * (s.w * s.w + 16 * s.w);
    return bytes + mp::host_small_svd_bytes(s.w) + 8 * (s.m * k + s.n * k);
}

// The largest window of rows of the restart products on the device (from one row up to the rows of the larger basis
// on the device) with which the plan fits `room`.
template <class Fits>
int64_t largest_window(const SvdShape& s, SvdPlan plan, const Fits& fits) {
    if (!plan.q_on_device && !plan.p_on_device) return 1;
    const int64_t all = std::max(plan.q_on_device ? s.m : 0, plan.p_on_device ? s.n : 0);
    plan.window_rows = all;
    if (fits(plan)) return all;
    int64_t low = 1, high = all;
    while (low < high) {
        const int64_t middle = low + (high - low + 1) / 2;
        plan.window_rows = middle;
        if (fits(plan)) low = middle;
        else high = middle - 1;
    }
    return low;
}

// The plan of the SVD for a room of the device: everything on the host, then on the device as far as the room holds
// it with the vectors of its operations: the left basis, the row form (when the products A x take less time on the
// device), the right basis with r, the column form (when the products A^T z take less time on the device), in this
// order; then the largest window of the restart products. The forms count as blocks still to make (a form on the
// device that the plan keeps on the host leaves it first). With forms_first both forms go to the device whenever it
// holds them, whatever the estimated times (start_call takes that plan when the host does not hold the other).
SvdPlan choose_svd_plan(const SvdShape& s, int64_t room, c10::DeviceIndex device, bool forms_first = false) {
    auto fits = [&](const SvdPlan& candidate) {
        return need_of(svd_blocks(s, candidate, false, false), device) <= room;
    };
    SvdPlan plan;
    for (int item = 0; item < 4; ++item) {
        SvdPlan candidate = plan;
        if (item == 0) candidate.q_on_device = true;
        if (item == 1) {
            if (!forms_first && product_on_host(true, s.m, s.longest_row, s, plan.q_on_device)) continue;
            candidate.rows_on_device = true;
        }
        if (item == 2) candidate.p_on_device = true;
        if (item == 3) {
            if (!forms_first && product_on_host(false, s.n, s.longest_col, s, plan.q_on_device)) continue;
            candidate.cols_on_device = true;
        }
        if (fits(candidate)) plan = candidate;
    }
    plan.window_rows = largest_window(s, plan, fits);
    return plan;
}

// The blocks of the stages before the SVD for batches of `caps` (entries, cells or segments, kept entries).
std::vector<int64_t> size_factor_blocks(const Caps& caps) {
    return {8 * (caps.segments + 1), 8 * caps.entries, 8 * caps.segments, 8 * caps.segments, 8 * caps.segments,
            8 * caps.segments};
}
std::vector<int64_t> normalization_blocks(int64_t n_genes, const Caps& caps) {
    std::vector<int64_t> blocks = {8 * n_genes, 8 * n_genes, 8 * (caps.segments + 1), 4 * caps.entries,
                                   8 * caps.entries, 8 * caps.segments, 8 * caps.entries, 8 * (n_genes + 1)};
    append_order_outputs(blocks, caps.entries);
    append_order_work(blocks, caps.entries);
    return blocks;
}
// The kept matrix: the blocks that the stage makes once (the inputs of a batch, its pieces, its row arrays and the
// outputs of its two sorts) with the work of the larger sort (the sort by gene of the entries and the sort by cell of
// the pieces do not run together, and the work of the smaller one takes back the blocks of the larger; both when the
// pieces outnumber the entries, which use_genes with repeated genes allows).
std::vector<int64_t> kept_matrix_blocks(int64_t n_genes, int64_t n_kept, const Caps& caps) {
    std::vector<int64_t> blocks = {8 * n_kept, 8 * (caps.segments + 1), 4 * caps.entries, 8 * caps.entries,
                                   8 * caps.segments, 8 * caps.entries, 4 * caps.entries, 8 * (n_genes + 1),
                                   8 * n_kept, 8 * (n_kept + 1), 4 * caps.second, 8 * caps.second, 4 * caps.second,
                                   8 * (caps.segments + 1), 4 * caps.second, 8 * caps.second};
    append_order_outputs(blocks, caps.entries);
    append_order_outputs(blocks, caps.second);
    append_order_work(blocks, std::max(caps.entries, caps.second));
    if (caps.second > caps.entries) append_order_work(blocks, caps.entries);
    return blocks;
}
// The column statistics (PCA with scaling: the center and the spread) or the TF-IDF sums (LSI: the cell sums, the
// positive counts, the frequencies and a counter), after the staging buffers of windows of `caps` when a form is on
// the host (staged).
std::vector<int64_t> statistics_blocks(bool standardized, bool lsi, bool staged, int64_t n_cells, int64_t n_kept,
                                       const Caps& caps) {
    std::vector<int64_t> blocks;
    if (staged) blocks = Staging::blocks(caps.entries, caps.segments);
    if (standardized) blocks.insert(blocks.end(), {8 * n_kept, 8 * n_kept});
    if (lsi) blocks.insert(blocks.end(), {8 * n_cells, 8 * n_kept, 8 * n_kept, 8});
    return blocks;
}

// The plan of the SVD when it starts: the plan that start_call made for the call (call_plan().svd), else one for the
// room now (the forms on the device counted as room, since the plan may free them). The forms that the plan keeps on
// the host leave the device first, and the cache is settled for the blocks still to make. Should the room have fallen
// since the call started (other processes), the arrays go to the host, in the reverse order of choose_svd_plan, until
// the plan fits with a window of one row (all on the host: no device block); then the largest window that fits. Host
// arrays beyond those that start_call counted are checked against the host memory before they are made.
SvdPlan plan_svd(const SvdShape& s, int64_t k, Form& rows, Form& cols, c10::DeviceIndex device, cudaStream_t stream) {
    SvdPlan plan;
    if (call_plan().svd_planned) {
        plan = call_plan().svd;
    } else {
        int64_t freed = 0;
        if (rows.resident) freed += tnx_pt::memory::AllocatorRules::request(4 * rows.entries) +
                                  tnx_pt::memory::AllocatorRules::request(8 * rows.entries);
        if (cols.resident) freed += tnx_pt::memory::AllocatorRules::request(4 * cols.entries) +
                                  tnx_pt::memory::AllocatorRules::request(8 * cols.entries);
        plan = choose_svd_plan(s, plan_room(device) + freed, device);
    }
    auto leave = [&](Form& f) {
        if (f.resident) form_to_host(f, stream);
    };
    if (!plan.rows_on_device) leave(rows);
    if (!plan.cols_on_device) leave(cols);
    plan.window_rows = 1;
    auto fits = [&](const SvdPlan& candidate) {
        return need_of(svd_blocks(s, candidate, rows.resident, cols.resident), device) <= plan_room(device);
    };
    settle_cache(svd_blocks(s, plan, rows.resident, cols.resident), device);
    for (int item = 3; item >= 0 && !fits(plan); --item) {
        if (item == 3 && plan.cols_on_device) {
            plan.cols_on_device = false;
            leave(cols);
        }
        if (item == 2) plan.p_on_device = false;
        if (item == 1 && plan.rows_on_device) {
            plan.rows_on_device = false;
            leave(rows);
        }
        if (item == 0) plan.q_on_device = false;
        settle_cache(svd_blocks(s, plan, rows.resident, cols.resident), device);
    }
    const SvdPlan least = plan;
    plan.window_rows = largest_window(s, least, fits);
    const int64_t host = svd_host_bytes(s, plan, k);
    const int64_t counted = call_plan().svd_planned ? call_plan().svd_host_bytes : 0;
    if (host > counted) require_host(host - counted, "the truncated SVD of preprocess_cds with its arrays on the host");
    note_need(need_of(svd_blocks(s, plan, rows.resident, cols.resident), device));
    last_plan().streamed = !(plan.rows_on_device && plan.cols_on_device && plan.q_on_device && plan.p_on_device);
    last_plan().rows_on_device = plan.rows_on_device;
    last_plan().cols_on_device = plan.cols_on_device;
    last_plan().q_on_device = plan.q_on_device;
    last_plan().p_on_device = plan.p_on_device;
    return plan;
}

class DeviceOps {
public:
    DeviceOps(c10::DeviceIndex device, cudaStream_t stream, const SvdShape& s, Form& rows, Form& cols,
              const SvdPlan& plan, const double* center, const double* spread, const std::vector<double>& center_host,
              const std::vector<double>& spread_host)
        : device_(device), stream_(stream), m_(s.m), n_(s.n), w_(s.w), threads_(s.threads), rows_(rows), cols_(cols),
          plan_(plan), center_(center), spread_(spread),
          center_host_(center != nullptr ? center_host.data() : nullptr),
          spread_host_(spread != nullptr ? spread_host.data() : nullptr) {
        // the device blocks in the order of svd_blocks, then the host arrays
        const bool products = plan.rows_on_device || plan.cols_on_device;
        if (plan.p_on_device) r_ = doubles(n_, device);
        if (products) {
            xs_ = doubles(n_, device);
            if (!plan.p_on_device) slot_p_ = doubles(n_, device);
            if (!plan.q_on_device) slot_q_ = doubles(m_, device);
        }
        if (plan.q_on_device || plan.p_on_device) {
            const int64_t rows_on = std::max(plan.q_on_device ? m_ : 0, plan.p_on_device ? n_ : 0);
            h_ = doubles(w_, device);
            parts_ = doubles(gemv_blocks(rows_on) * w_ * 4, device);
            tail_ = doubles(3 * w_, device);
            small_ = doubles(w_ * w_ + w_ + 2, device);
            out_window_ = doubles(plan.window_rows * w_, device);
        }
        if (plan.rows_on_device) form_to_device(rows_, device, stream_);
        if (plan.cols_on_device) form_to_device(cols_, device, stream_);
        setup(q_, m_, plan.q_on_device);
        setup(p_, n_, plan.p_on_device);
        pinned_ = torch::empty({std::max<int64_t>(1, std::max(m_, n_))},
                               torch::TensorOptions().dtype(torch::kFloat64).pinned_memory(true));
        x_host_.assign(static_cast<size_t>(n_), 0.0);
        f_host_.assign(static_cast<size_t>(n_), 0.0);
        if (!plan.p_on_device) r_host_.assign(static_cast<size_t>(n_), 0.0);
        if (!plan.rows_on_device) scaled_host_.assign(static_cast<size_t>(n_), 0.0);
        // (the work of the in-place restart products of a basis on the host, at its largest, made once)
        const int64_t work = std::max(plan.q_on_device ? 0 : mp::basis_times_in_place_work(m_, w_, w_, threads_),
                                      plan.p_on_device ? 0 : mp::basis_times_in_place_work(n_, w_, w_, threads_));
        if (work > 0) in_place_work_.assign(static_cast<size_t>(work), 0.0);
    }

    void load_p(int64_t j, const double* v) { load(p_, j, v); }
    void load_q(int64_t j, const double* v) { load(q_, j, v); }
    void load_r(const double* v) {
        if (plan_.p_on_device) upload(r(), v, n_, stream_);
        else std::memcpy(r_host_.data(), v, sizeof(double) * n_);
    }
    double norm_p(int64_t j) { return norm(p_, j); }
    double norm_q(int64_t j) { return norm(q_, j); }
    double norm_r() { return host_norm(plan_.p_on_device ? to_host(r(), n_) : r_host_.data(), n_); }
    void scale_p(int64_t j, double s) { scale_column(p_, j, s); }
    void scale_q(int64_t j, double s) { scale_column(q_, j, s); }
    void scale_r(double s) {
        if (plan_.p_on_device) scale(r(), n_, s);
        else host_scale(r_host_.data(), n_, s);
    }
    void axpy_r(double a, int64_t j) {
        if (!plan_.p_on_device) {
            host_axpy(a, p_.hcol(j), r_host_.data(), n_);
            return;
        }
        if (a == 0.0) return;   // (DAXPY leaves y for 0)
        axpy(a, p_.dcol(j), r(), n_);
    }
    void axpy_q(double a, int64_t from, int64_t to) {
        if (!plan_.q_on_device) {
            host_axpy(a, q_.hcol(from), q_.hcol(to), m_);
            return;
        }
        if (a == 0.0) return;
        axpy(a, q_.dcol(from), q_.dcol(to), m_);
    }
    void orth_q(int64_t cols, int64_t j) {
        if (plan_.q_on_device) device_orthogonalize(q_, cols, q_.dcol(j));
        else mp::basis_orthogonalize(q_.host.data(), m_, cols, q_.hcol(j), threads_);
    }
    void orth_r(int64_t cols) {
        if (plan_.p_on_device) device_orthogonalize(p_, cols, r());
        else mp::basis_orthogonalize(p_.host.data(), n_, cols, r_host_.data(), threads_);
    }
    void p_from_r(int64_t j, double s) {
        if (!plan_.p_on_device) {
            // (a copy, then DSCAL, as the exact path)
            std::memcpy(p_.hcol(j), r_host_.data(), sizeof(double) * n_);
            host_scale(p_.hcol(j), n_, s);
            return;
        }
        // (a copy, then DSCAL, which leaves the values for s = 1)
        if (s == 1.0) {
            C10_CUDA_CHECK(cudaMemcpyAsync(p_.dcol(j), r(), 8 * n_, cudaMemcpyDeviceToDevice, stream_));
            return;
        }
        scaled_copy_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(r(), n_, s, p_.dcol(j));
        check_launch();
    }

    // Q_jq <- A (P_jp / s) - c . (P_jp / s)
    void left(int64_t jp, int64_t jq) {
        tnx_traj::throw_if_stopped();
        if (!plan_.rows_on_device) {
            const double* x = plan_.p_on_device ? host_copy(x_host_, p_.dcol(jp), n_) : p_.hcol(jp);
            double* y = plan_.q_on_device ? pinned() : q_.hcol(jq);
            mp::sparse_left(rows_.ptr.data(), rows_.index.data(), rows_.value.data(), m_, n_, x, spread_host_,
                            center_host_, threads_, scaled_host_.data(), y);
            if (plan_.q_on_device) upload_pinned(q_.dcol(jq), y, m_);
            return;
        }
        const double* x = plan_.p_on_device ? p_.dcol(jp) : put(slot_p(), p_.hcol(jp), n_);
        if (spread_ != nullptr) {
            divide_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(x, spread_, n_, xs());
            check_launch();
            x = xs();
        }
        double* y = plan_.q_on_device ? q_.dcol(jq) : slot_q();
        segment_sums_kernel<<<blocks_for(m_, kSegmentWarps), kSegmentWarps * kWarp, 0, stream_>>>(
            rows_.d_ptr.data_ptr<int64_t>(), 0, rows_.d_index.data_ptr<int32_t>(), rows_.d_value.data_ptr<double>(), x,
            m_, false, nullptr, y);
        check_launch();
        if (center_ != nullptr) {
            const double* values = to_host(x, n_);
            const int len = static_cast<int>(n_), unit = 1;
            const double offset = tnx_ob033::ddot(&len, values, &unit, center_host_, &unit);
            subtract_kernel<<<blocks_for(m_, kThreads), kThreads, 0, stream_>>>(y, m_, offset);
            check_launch();
        }
        if (!plan_.q_on_device) download(q_.hcol(jq), y, m_, stream_);
    }

    // r <- A^T Q_jq / s - ((sum Q_jq) c) / s
    void right(int64_t jq) {
        tnx_traj::throw_if_stopped();
        if (!plan_.cols_on_device) {
            const double* z = plan_.q_on_device ? to_host(q_.dcol(jq), m_) : q_.hcol(jq);
            double* f = plan_.p_on_device ? f_host_.data() : r_host_.data();
            mp::sparse_right(cols_.ptr.data(), cols_.index.data(), cols_.value.data(), m_, n_, z, spread_host_,
                             center_host_, threads_, f);
            if (plan_.p_on_device) upload(r(), f, n_, stream_);
            return;
        }
        const double* z = plan_.q_on_device ? q_.dcol(jq) : put(slot_q(), q_.hcol(jq), m_);
        double* f = plan_.p_on_device ? r() : slot_p();
        segment_sums_kernel<<<blocks_for(n_, kSegmentWarps), kSegmentWarps * kWarp, 0, stream_>>>(
            cols_.d_ptr.data_ptr<int64_t>(), 0, cols_.d_index.data_ptr<int32_t>(), cols_.d_value.data_ptr<double>(), z,
            n_, true, spread_, f);
        check_launch();
        if (center_ != nullptr) {
            const double* values = plan_.q_on_device ? to_host(z, m_) : q_.hcol(jq);
            double weight = 0.0;
            for (int64_t i = 0; i < m_; ++i) weight = weight + values[i];
            center_right_kernel<<<blocks_for(n_, kThreads), kThreads, 0, stream_>>>(f, n_, weight, center_, spread_);
            check_launch();
        }
        if (!plan_.p_on_device) download(r_host_.data(), f, n_, stream_);
    }

    void restart(int64_t kept, const double* vt, const double* u) {
        in_place(p_, kept, vt, true);
        if (plan_.p_on_device)
            C10_CUDA_CHECK(cudaMemcpyAsync(p_.dcol(kept), r(), 8 * n_, cudaMemcpyDeviceToDevice, stream_));
        else
            std::memcpy(p_.hcol(kept), r_host_.data(), sizeof(double) * n_);
        in_place(q_, kept, u, false);
    }

    void finish(int64_t k, const double* vt, const double* u, double* left_out, double* right_out) {
        if (q_.resident) product(q_, k, u, false, left_out);
        else mp::basis_times(m_, k, w_, q_.host.data(), u, false, left_out, threads_);
        if (p_.resident) product(p_, k, vt, true, right_out);
        else mp::basis_times(n_, k, w_, p_.host.data(), vt, true, right_out, threads_);
        C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

private:
    double* r() { return r_.data_ptr<double>(); }
    double* xs() { return xs_.data_ptr<double>(); }
    double* slot_p() { return slot_p_.data_ptr<double>(); }
    double* slot_q() { return slot_q_.data_ptr<double>(); }
    double* pinned() { return pinned_.data_ptr<double>(); }

    void setup(Basis& b, int64_t rows, bool resident) {
        b.rows = rows;
        b.w = w_;
        b.resident = resident;
        if (resident) {
            b.device = doubles(rows * w_, device_);
            C10_CUDA_CHECK(cudaMemsetAsync(b.device.data_ptr<double>(), 0, 8 * rows * w_, stream_));
        } else {
            b.host.assign(static_cast<size_t>(rows * w_), 0.0);
        }
    }
    void load(Basis& b, int64_t j, const double* v) {
        if (b.resident) upload(b.dcol(j), v, b.rows, stream_);
        else std::memcpy(b.hcol(j), v, sizeof(double) * b.rows);
    }
    double norm(Basis& b, int64_t j) { return host_norm(b.resident ? to_host(b.dcol(j), b.rows) : b.hcol(j), b.rows); }
    void scale_column(Basis& b, int64_t j, double s) {
        if (b.resident) scale(b.dcol(j), b.rows, s);
        else host_scale(b.hcol(j), b.rows, s);
    }
    // A host vector of the device vector x: the pinned buffer (valid until the next move), or a copy into `into`.
    const double* to_host(const double* x, int64_t n) {
        download(pinned(), x, n, stream_);
        return pinned();
    }
    const double* host_copy(std::vector<double>& into, const double* x, int64_t n) {
        download(into.data(), x, n, stream_);
        return into.data();
    }
    // The host vector v in the device slot (returned).
    double* put(double* slot, const double* v, int64_t n) {
        upload(slot, v, n, stream_);
        return slot;
    }
    // A move from the pinned buffer, finished before the buffer is written again.
    void upload_pinned(double* device_pointer, const double* v, int64_t n) {
        upload(device_pointer, v, n, stream_);
        C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    static double host_norm(const double* x, int64_t n) {
        const int len = static_cast<int>(n), unit = 1;
        return tnx_ob033::dnrm2(&len, x, &unit);
    }
    static void host_scale(double* x, int64_t n, double s) {
        const int len = static_cast<int>(n), unit = 1;
        tnx_ob033::dscal(&len, &s, x, &unit);
    }
    static void host_axpy(double a, const double* x, double* y, int64_t n) {
        const int len = static_cast<int>(n), unit = 1;
        tnx_ob033::daxpy(&len, &a, x, &unit, y, &unit);
    }
    void scale(double* x, int64_t n, double s) {
        if (s == 1.0) return;   // (DSCAL leaves the vector for 1)
        scale_kernel<<<blocks_for(n, kThreads), kThreads, 0, stream_>>>(x, n, s);
        check_launch();
    }
    void axpy(double a, const double* x, double* y, int64_t n) {
        axpy_kernel<<<blocks_for(n, kThreads), kThreads, 0, stream_>>>(a, x, y, n);
        check_launch();
    }

    // y <- y - Y (Y^T y) on the device: DGEMV "T" (alpha 1, h = +0) and "N" (alpha -1, beta 1) of the first `cols`
    // columns of the basis b on the device.
    void device_orthogonalize(Basis& b, int64_t cols, double* y) {
        if (cols < 1) return;
        const int64_t rows = b.rows, body = rows & ~int64_t{3};
        const int64_t full = body / kGemvRows, last = body % kGemvRows, blocks = full + (last != 0 ? 1 : 0);
        double* parts = parts_.data_ptr<double>();
        const double* a = b.dcol(0);
        if (blocks > 0) {
            C10_CUDA_CHECK(cudaMemsetAsync(parts, 0, 8 * blocks * cols * 4, stream_));
            gemv_t_window_kernel<<<blocks_for(blocks * cols * 4, kThreads), kThreads, 0, stream_>>>(
                a, rows, 0, body, cols, y, blocks, full, last, parts);
            check_launch();
        }
        // the rows after the last multiple of 4
        const double* tail = rows > body ? a + body : nullptr;
        gemv_t_finish_kernel<<<blocks_for(cols, kThreads), kThreads, 0, stream_>>>(tail, rows, rows, cols, y, blocks,
                                                                                 parts, h_.data_ptr<double>());
        check_launch();
        gemv_n_window_kernel<<<blocks_for(rows, kThreads), kThreads, 0, stream_>>>(a, rows, 0, rows, rows, cols,
                                                                                 h_.data_ptr<double>(), y);
        check_launch();
    }

    // The first `cols` columns of the basis <- B R (or B R^T): on the device by `product`, on the host by
    // mp::basis_times_in_place.
    void in_place(Basis& b, int64_t cols, const double* r, bool transposed) {
        if (b.resident) product(b, cols, r, transposed, nullptr);
        else mp::basis_times_in_place(b.rows, cols, w_, b.host.data(), r, transposed, threads_, &in_place_work_);
    }

    // The first `cols` columns of B R (B: a basis on the device, rows x w; R: w x w column-major, with `transposed`
    // R^T), as tnx_ob033::dgemm("N", "N" or "T") forms them: the level-3 driver (with the transpose explicit, the same
    // products) on the GPU over row windows for the rows of its fused chains and on the host for its last rows; the
    // small-matrix kernels on the host. With out == nullptr the result replaces the first `cols` columns of the basis
    // (each row depends on that row only, so the windows write in place), else it goes to out (rows x cols,
    // column-major, host).
    void product(Basis& b, int64_t cols, const double* r, bool transposed, double* out) {
        const int64_t rows = b.rows;
        std::vector<double> rhs(static_cast<size_t>(w_ * cols));
        for (int64_t c = 0; c < cols; ++c)
            for (int64_t l = 0; l < w_; ++l)
                rhs[static_cast<size_t>(l + c * w_)] = transposed ? r[c + l * w_] : r[l + c * w_];
        if (!tnx_ob033::dgemm_nn_takes_driver(rows, cols, w_)) {
            std::vector<double> whole(static_cast<size_t>(rows * w_));
            download(whole.data(), b.dcol(0), rows * w_, stream_);
            std::vector<double> c(static_cast<size_t>(rows * cols));
            const char no = 'N', tb = transposed ? 'T' : 'N';
            const int mr = static_cast<int>(rows), nc = static_cast<int>(cols), kd = static_cast<int>(w_);
            const double one = 1.0, zero = 0.0;
            tnx_ob033::dgemm(&no, &tb, &mr, &nc, &kd, &one, whole.data(), &mr, r, &kd, &zero, c.data(), &mr, 1, 1);
            put_columns(b, c.data(), rows, 0, rows, cols, out);
            return;
        }
        std::vector<int64_t> panels = {0};
        for (int64_t l = 1; l < w_; ++l)
            if (tnx_ob033::dgemm_k_panel_floor(w_, l) == l) panels.push_back(l);
        panels.push_back(w_);
        double* device_rhs = small_.data_ptr<double>();
        int64_t* device_panels = reinterpret_cast<int64_t*>(device_rhs + w_ * w_);
        upload(device_rhs, rhs.data(), w_ * cols, stream_);
        upload(device_panels, panels.data(), static_cast<int64_t>(panels.size()), stream_);
        const int64_t chain = tnx_ob033::dgemm_nn_chain_rows(rows, cols, w_);
        // the last rows on the host, from the rows before any window writes
        std::vector<double> tail_out;
        if (chain < rows) {
            const int64_t tail = rows - chain;
            std::vector<double> a(static_cast<size_t>(tail * w_));
            C10_CUDA_CHECK(cudaMemcpy2DAsync(a.data(), 8 * tail, b.dcol(0) + chain, 8 * rows, 8 * tail, w_,
                                             cudaMemcpyDeviceToHost, stream_));
            C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
            tail_out.resize(static_cast<size_t>(tail * cols));
            tnx_ob033::dgemm_nn_part(rows, cols, w_, 1.0, a.data(), tail, rhs.data(), w_, tail_out.data(), tail, chain,
                                     rows, 0, cols, 0, w_);
        }
        double* window_out = out_window_.data_ptr<double>();
        const int64_t count_panels = static_cast<int64_t>(panels.size()) - 1;
        for (int64_t r0 = 0; r0 < chain; r0 += plan_.window_rows) {
            const int64_t r1 = std::min(chain, r0 + plan_.window_rows), count = r1 - r0;
            chain_window_kernel<<<blocks_for(count * cols, kThreads), kThreads, 0, stream_>>>(
                b.dcol(0) + r0, rows, count, device_rhs, w_, cols, device_panels, static_cast<int>(count_panels),
                window_out, count);
            check_launch();
            if (out != nullptr) {
                C10_CUDA_CHECK(cudaMemcpy2DAsync(out + r0, 8 * rows, window_out, 8 * count, 8 * count, cols,
                                                 cudaMemcpyDeviceToHost, stream_));
                C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                C10_CUDA_CHECK(cudaMemcpy2DAsync(b.dcol(0) + r0, 8 * rows, window_out, 8 * count, 8 * count, cols,
                                                 cudaMemcpyDeviceToDevice, stream_));
            }
        }
        if (chain < rows) put_columns(b, tail_out.data(), rows - chain, chain, rows, cols, out);
    }

    // Rows [r0, r1) of the first `cols` columns (values: (r1 - r0) x cols, column-major with ld `ld`) into out (host,
    // rows x cols) or into the basis on the device.
    void put_columns(Basis& b, const double* values, int64_t ld, int64_t r0, int64_t r1, int64_t cols, double* out) {
        const int64_t count = r1 - r0, rows = b.rows;
        if (out != nullptr) {
            for (int64_t c = 0; c < cols; ++c)
                std::memcpy(out + r0 + c * rows, values + c * ld, sizeof(double) * count);
            return;
        }
        C10_CUDA_CHECK(cudaMemcpy2DAsync(b.dcol(0) + r0, 8 * rows, values, 8 * ld, 8 * count, cols,
                                         cudaMemcpyHostToDevice, stream_));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    c10::DeviceIndex device_;
    cudaStream_t stream_;
    int64_t m_, n_, w_, threads_;
    Form& rows_;
    Form& cols_;
    SvdPlan plan_;
    const double* center_;
    const double* spread_;
    const double* center_host_;
    const double* spread_host_;
    Basis p_, q_;
    torch::Tensor r_, xs_, slot_p_, slot_q_, h_, parts_, tail_, small_, out_window_, pinned_;
    std::vector<double> x_host_, f_host_, r_host_, scaled_host_, in_place_work_;
};

// ---------------------------------------------------------------- the plan of a call (start_call)

// What is known of a call before any work: the cells, the genes and the longest cell, and of the rows of the kept genes
// (use_genes with its repetitions, or all genes) those whose gene has a stored value other than 0, since only they can
// be kept (a kept gene has a sum other than 0): their number, their stored entries (a bound of the entries of the kept
// matrix), the most of one of them, the sum of the five with the most, and a bound of the kept entries of a cell (the
// longest cell times the largest repetition of a gene in use_genes); k and the working dimension w from them.
struct CallBounds {
    int64_t cells = 0, genes = 0, longest_cell = 1;
    int64_t rows = 0, entries = 0, longest_row = 1, longest_col = 1, five_entries = 0;
    int64_t k = 1, w = 1;
};
CallBounds call_bounds(const mp::Counts& counts, const mp::PreprocessSettings& settings) {
    CallBounds b;
    b.cells = counts.n_cells;
    b.genes = counts.n_genes;
    const int64_t nnz = counts.row_ptr[b.cells];
    for (int64_t c = 0; c < b.cells; ++c) b.longest_cell = std::max(b.longest_cell, counts.row_ptr[c + 1] - counts.row_ptr[c]);
    std::vector<int64_t> per_gene(static_cast<size_t>(b.genes), 0);
    std::vector<char> valued(static_cast<size_t>(b.genes), 0);
    for (int64_t e = 0; e < nnz; ++e) {
        const size_t g = static_cast<size_t>(counts.col[e]);
        ++per_gene[g];
        if (counts.value[e] != 0.0) valued[g] = 1;
    }
    std::vector<int64_t> lengths;
    auto add_row = [&](int64_t g) {
        if (!valued[static_cast<size_t>(g)]) return;
        const int64_t length = per_gene[static_cast<size_t>(g)];
        ++b.rows;
        b.entries += length;
        b.longest_col = std::max(b.longest_col, length);
        lengths.push_back(length);
    };
    int64_t repeat = 1;
    if (settings.use_genes_given) {
        for (const int64_t g : settings.use_genes) add_row(g);
        std::vector<int64_t> sorted(settings.use_genes);
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0, j = 0; i < sorted.size(); i = j) {
            for (j = i; j < sorted.size() && sorted[j] == sorted[i]; ++j) {}
            repeat = std::max<int64_t>(repeat, static_cast<int64_t>(j - i));
        }
    } else {
        for (int64_t g = 0; g < b.genes; ++g) add_row(g);
    }
    const size_t five = std::min<size_t>(5, lengths.size());
    std::partial_sort(lengths.begin(), lengths.begin() + static_cast<std::ptrdiff_t>(five), lengths.end(),
                      std::greater<int64_t>());
    for (size_t i = 0; i < five; ++i) b.five_entries += lengths[i];
    b.longest_row = std::max<int64_t>(1, std::min(b.longest_cell * repeat, b.rows));
    const int64_t smaller = std::max<int64_t>(2, std::min(b.cells, b.rows));
    b.k = std::max<int64_t>(1, std::min(settings.num_dim, smaller - 1));
    b.w = std::min(b.k + 7, smaller);
    return b;
}

// The tiny branch is certain when fewer than 6 cells or rows can be kept: only the size factors and pass 1 then run on
// the device (the full SVD runs on the host).
bool tiny_certain(const CallBounds& b) { return std::min(b.cells, b.rows) < 6; }

// Whether the tiny branch is excluded before any work although it is not certain: at least 6 cells and at least 6 rows
// that keep their gene whatever the values (all stored values non-negative, so no sum cancels; positive finite size
// factors that leave a normalized value above 0, where the size factors that the call makes are not known yet and
// only norm_method "none" decides; and no sum of a gene that can overflow).
bool tiny_excluded(const mp::Counts& counts, const double* size_factors, const mp::PreprocessSettings& settings) {
    const int64_t m = counts.n_cells, nnz = counts.row_ptr[m];
    if (m < 6) return false;
    double low = std::numeric_limits<double>::infinity(), high = 0.0;
    std::vector<char> positive(static_cast<size_t>(counts.n_genes), 0);
    for (int64_t e = 0; e < nnz; ++e) {
        const double x = counts.value[e];
        if (!(x >= 0.0)) return false;
        if (x > 0.0) {
            positive[static_cast<size_t>(counts.col[e])] = 1;
            low = std::min(low, x);
            high = std::max(high, x);
        }
    }
    if (settings.norm_method != mp::NormMethod::none) {
        if (size_factors == nullptr) return false;
        double least = std::numeric_limits<double>::infinity(), most = 0.0;
        for (int64_t c = 0; c < m; ++c) {
            const double sf = size_factors[c];
            if (!(sf > 0.0) || !std::isfinite(sf)) return false;
            least = std::min(least, sf);
            most = std::max(most, sf);
        }
        // (log2(y + 1) > 0 needs y >= 2^-52; y / sf > 0 needs no underflow)
        if (low / most < 0x1p-52) return false;
        high = high / least;
    }
    if (!(high * static_cast<double>(m) < 1e300)) return false;
    int64_t rows = 0;
    if (settings.use_genes_given) {
        for (const int64_t g : settings.use_genes) rows += positive[static_cast<size_t>(g)];
    } else {
        for (const char p : positive) rows += p;
    }
    return rows >= 6;
}

// The device blocks of the copies of the results that the Python call makes on the device after the call (its device
// memory then free): the scores, the rotation, the singular values, the vectors of the method and the kept genes.
std::vector<int64_t> result_copy_blocks(const CallBounds& b, bool lsi) {
    std::vector<int64_t> blocks = {8 * b.cells * b.k, 8 * b.rows * b.k, 8 * b.k};
    if (lsi) blocks.insert(blocks.end(), {8 * b.cells, 8 * b.rows});
    else blocks.insert(blocks.end(), {8 * b.rows, 8 * b.rows, 8 * b.k});
    blocks.push_back(8 * b.rows);
    return blocks;
}

// The copies of the results that the Python call makes on the device after the native call, when the memory of the
// call is free again: refused before any work when they do not fit the memory of the device (after a release of the
// cache when that helps). The test bounds of the plans (native_device_bytes, native_plan_bytes), which emulate a
// smaller device for the units of the call, do not apply to them: they are not part of the call.
void require_copy_room(const std::string& what, const std::vector<int64_t>& blocks, c10::DeviceIndex device) {
    tnx_pt::memory::RoomParts parts = tnx_pt::memory::unbounded_device_room_parts(device);
    int64_t need = need_of(blocks, device) + parts.shortfall;
    if (need > parts.room && tnx_pt::memory::release_cache_for(device, need - parts.room)) {
        parts = tnx_pt::memory::unbounded_device_room_parts(device);
        need = need_of(blocks, device) + parts.shortfall;
    }
    if (need > parts.room)
        throw tnx_pt::memory::capacity_refusal(what, tnx_pt::memory::CapacityCheck{false, need, parts}, device);
}

// The least unit of every stage that runs on the device, from the bounds: the size factors made in the call, the
// normalization (one cell), and unless the tiny branch is certain the kept matrix (one cell with its kept entries) and
// the column statistics or the TF-IDF values (a window of one segment). (The SVD has no
// least unit on the device: its least plan keeps every array on the host.) A call whose largest least unit does not
// fit the device is refused before it starts (tenex_memory::DeviceRefusal); a call that starts runs to its end (each
// stage then plans its batches from the room).
void require_least_units(c10::DeviceIndex device, const mp::PreprocessSettings& settings, const CallBounds& b,
                         bool size_factors_in_call, bool tiny) {
    const mp::Normalization norm = mp::normalization_of(settings);
    const bool lsi = settings.method == mp::ReductionMethod::lsi, standardized = settings.scaling && !lsi;
    std::vector<std::pair<std::string, std::vector<int64_t>>> units;
    if (size_factors_in_call) units.emplace_back("estimate_size_factors", size_factor_blocks(Caps{b.longest_cell, 1, 0}));
    if (!norm.dense) {
        units.emplace_back("the normalization", normalization_blocks(b.genes, Caps{b.longest_cell, 1, 0}));
        if (!tiny) {
            units.emplace_back("the kept matrix", kept_matrix_blocks(b.genes, b.rows, Caps{b.longest_cell, 1, b.longest_row}));
            if (standardized || lsi)
                units.emplace_back("the column statistics",
                                   statistics_blocks(standardized, lsi, true, b.cells, b.rows,
                                                     Caps{std::max(b.longest_row, b.longest_col), 1, 0}));
        }
    }
    if (units.empty()) return;
    size_t largest = 0;
    int64_t need = -1;
    for (size_t i = 0; i < units.size(); ++i) {
        const int64_t each = need_of(units[i].second, device);
        if (each > need) {
            need = each;
            largest = i;
        }
    }
    const tnx_pt::memory::CapacityCheck check = tnx_pt::memory::check_capacity([&] { return need; }, device);
    if (!check.fits)
        throw tnx_pt::memory::capacity_refusal("preprocess_cds (the least unit of " + units[largest].first + ")",
                                                check, device);
}

// The host memory of a host thread of the call beside the packed DGEMM panel that it holds: its stack, its allocation
// arena and its kernel memory (measured as the anonymous and kernel memory of a cgroup: 590 to 640 KB for each thread
// that the call starts, panel included, for 20,000 x 400 counts on a device of 6,000,000 bytes at 1, 8 and 32
// threads).
constexpr int64_t kThreadHostBytes = int64_t{576} << 10;
// The least memory counted for the host threads: with the small blocks of the call (below 256 KiB) and their kernel
// memory, which on one thread came to 4.9 to 9.6 MB (60,000 x 400 LSI on the host path).
constexpr int64_t kSmallHostBytes = int64_t{12} << 20;

// The pinned host block of `bytes` bytes as the caching host allocator of PyTorch makes it (a power of two), which it
// keeps cached after the call.
int64_t pinned_block(int64_t bytes) {
    int64_t block = 1;
    while (block < bytes) block <<= 1;
    return block;
}

// The host memory that the C library may keep after the call frees blocks: glibc serves blocks below its mmap
// threshold (which rises to the size of a freed mapped block, at most 32 MiB) from its heap and returns free heap to
// the system only beyond twice that threshold, so blocks that the call frees before its last phase may still count
// then. The vectors of the cells (8 bytes for each) are the largest such blocks of a call: twice that, within 64 MiB.
// (Measured: 1,000,000 cells x 23 kept genes on 4 host threads peaked 11 to 21 MB above the blocks held at the end,
// depending on the calls before.)
int64_t library_retention(const CallBounds& b) {
    return std::min<int64_t>(int64_t{64} << 20, 2 * 8 * (std::max(b.cells, b.rows) + 1));
}

// The host memory of the tiny branch from the kept genes of pass 1 (at most 5 of them, or all of them for fewer than 6
// cells), as its host path holds it, the largest of: the full SVD (the kept matrix in both forms with its offsets, the
// statistics, the dense matrix and DGESDD with its singular values, U, V^T, integer work and the workspace of its
// query, and the outputs that it assigns from them: k singular values, U and V of k columns); the results beside the
// kept matrix and U and V; the results with their tensors.
int64_t tiny_host_bytes(const CallBounds& b, const mp::PreprocessSettings& settings) {
    const bool lsi = settings.method == mp::ReductionMethod::lsi;
    const int64_t m = b.cells, n = std::max<int64_t>(1, b.cells < 6 ? b.rows : std::min<int64_t>(5, b.rows));
    const int64_t entries = b.cells < 6 ? b.entries : b.five_entries;
    const int64_t mn = std::max<int64_t>(1, std::min(m, n));
    const int64_t k = std::max<int64_t>(1, std::min(settings.num_dim, mn - 1));
    // (the workspace that DGESDD asks for: its query)
    double proposed = 0.0;
    {
        const char job = 'S';
        const int mi = static_cast<int>(m), ni = static_cast<int>(n), mni = static_cast<int>(mn);
        int info = 0, query = -1, pivot = 0;
        double value = 0.0;
        tnx_ob033::dgesdd(&job, &mi, &ni, &value, &mi, &value, &value, &mi, &value, &mni, &proposed, &query, &pivot,
                          &info, 1);
    }
    // (the kept matrix in both forms with its offsets, and the vectors of the genes that its host path builds them
    // with: the positions of the kept rows, the count and the fill of each gene, 32 bytes for each gene)
    const int64_t forms = 24 * entries + 8 * (m + 1) + 8 * (n + 1) + 8 * (m + n) + 32 * (b.genes + 1);
    // (full_svd assigns its outputs, the k singular values, U and V, while its dense matrix, U, V^T and workspace live)
    const int64_t full_svd = forms + 16 * n + 8 * m * n + 8 * (mn + m * mn + mn * n) + 32 * mn +
                             8 * std::max<int64_t>(1, static_cast<int64_t>(proposed)) + 8 * (k + m * k + n * k);
    const int64_t results = mp::host_result_bytes(m, n, k, settings.keep_details, lsi);
    const int64_t assemble = forms + 8 * (m * k + n * k) + results / 2 + (lsi ? 8 * (m * k + k * k) : 0);
    return std::max({full_svd, assemble, results});
}

}  // namespace

void start_call(c10::DeviceIndex device, const mp::Counts& counts, const double* size_factors,
                const mp::PreprocessSettings& settings, bool size_factors_in_call) {
    const c10::cuda::CUDAGuard guard(device);
    last_plan() = PlanReport{};
    call_plan() = CallPlan{};
    const mp::Normalization norm = mp::normalization_of(settings);
    const CallBounds b = call_bounds(counts, settings);
    const bool lsi = settings.method == mp::ReductionMethod::lsi, standardized = settings.scaling && !lsi;
    if (requested_form() == "host") {
        // (the host form checks its own host plan; the copies of the results still go to the device)
        require_copy_room("the copy of the results of preprocess_cds", result_copy_blocks(b, lsi), device);
        return;
    }
    const bool tiny = tiny_certain(b);
    int64_t host = 0;
    if (norm.dense) {
        // (the dense normalization path runs on the host: its host plan)
        host = mp::host_plan_bytes(counts, settings, size_factors_in_call);
    } else {
        // The host memory of the call on the GPU: what it holds throughout, with the largest of its phases.
        //   held        the sums, counts and multiplicities of the genes, the kept genes, the offsets of both forms, the
        //               normalized values of return_details, the size factors made in the call (with the totals),
        //               the stack, the allocation arena and the packed DGEMM panel (192 x w values) of each host
        //               thread, the pinned vector of the moves of the SVD (which PyTorch keeps cached) and the blocks
        //               that the C library keeps after the call frees them (library_retention);
        //   size factors  their temporaries (40 bytes per cell) when the call makes them;
        //   pass 2      when the plan does not hold the kept matrix whole on the device: both compressed forms on the
        //               host (24 bytes per kept entry) and the pieces of a batch (12 bytes per kept entry of the
        //               batch); three vectors of the kept genes;
        //   statistics  the forms where pass 2 left them, the statistics or the TF-IDF sums;
        //   SVD         the forms and the bases that the plan of the SVD keeps on the host (svd_host_bytes), after
        //               the forms of pass 2;
        //   end         U and V with the results (and the scores of LSI before they are stored), or the results with
        //               their tensors (and the tensor of the normalized values of return_details);
        //   tiny branch (when certain, or when the counts cannot exclude it) its host path (tiny_host_bytes).
        const int64_t nnz = counts.row_ptr[b.cells];
        const int64_t threads = std::max<int64_t>(1, tnx_traj::host_call_threads());
        const bool details = settings.keep_details;
        int64_t held = 20 * b.genes + 8 * b.rows + std::max(kSmallHostBytes, threads * kThreadHostBytes) +
                       threads * 8 * 192 * b.w + library_retention(b);
        if (!tiny) held += 8 * (b.cells + 1) + 8 * (b.rows + 1) + pinned_block(8 * std::max(b.cells, b.rows));
        if (details) held += 8 * nnz;
        if (size_factors_in_call) held += 16 * b.cells;
        const int64_t factors_phase = size_factors_in_call ? 40 * b.cells : 0;
        int64_t phases = factors_phase;
        int64_t pass2_fixed = 0, pieces = 0;
        bool forms_on_host = false;
        if (!tiny) {
            const int64_t room = plan_room(device);
            const int64_t limit = sort_key_limit();
            // pass 2: whole when its stage fits the room with the bounds, else in batches with the forms on the host
            const Caps total{std::min(std::max<int64_t>(1, nnz), limit), b.cells,
                             std::min(std::max<int64_t>(1, b.entries), limit)};
            auto blocks_of = [&](const Caps& caps) { return kept_matrix_blocks(b.genes, b.rows, caps); };
            forms_on_host = nnz > limit || b.entries > limit || need_of(blocks_of(total), device) > room;
            if (forms_on_host)
                pieces = choose_caps(total, Caps{b.longest_cell, 1, b.longest_row}, blocks_of, room, device).second;
            pass2_fixed = (forms_on_host ? 24 * b.entries : 0) + 24 * b.rows;
            // the statistics held through the SVD on the device and on the host
            const std::vector<int64_t> held_stats = statistics_blocks(standardized, lsi, false, b.cells, b.rows, Caps{});
            const int64_t stats_values = lsi ? 8 * (b.cells + 2 * b.rows) : (standardized ? 16 * b.rows : 0);
            // the SVD: its plan for the room left by the statistics
            SvdShape shape;
            shape.m = b.cells;
            shape.n = b.rows;
            shape.w = b.w;
            shape.entries = b.entries;
            shape.longest_row = b.longest_row;
            shape.longest_col = b.longest_col;
            shape.threads = threads;
            shape.centered = standardized;
            const int64_t svd_room = std::max<int64_t>(0, room - (held_stats.empty() ? 0 : need_of(held_stats, device)));
            const int64_t outputs = 8 * (b.cells * b.k + b.rows * b.k);
            const int64_t results = mp::host_result_bytes(b.cells, b.rows, b.k, details, lsi);
            const int64_t scores = lsi ? 8 * (b.cells * b.k + b.k * b.k) : 0;
            const int64_t statistics_phase = (forms_on_host ? 24 * b.entries : 0) + stats_values;
            const int64_t end_phase = std::max(outputs + results / 2 + scores, results) + (details ? 8 * nnz : 0);
            phases = std::max({phases, statistics_phase, end_phase});
            if (!tiny_excluded(counts, size_factors, settings))
                phases = std::max(phases, tiny_host_bytes(b, settings) + (details ? 8 * nnz : 0));
            // the SVD: the plan of the estimated times, or, when the host does not hold the call with it, the plan that
            // keeps both forms on the device as far as the device holds them (the same bits, only the time changes).
            // The two plans are compared with pass 2 in its smallest batches (the longest row of a cell in a batch,
            // to which the check below lowers the batches), so that the plan of the SVD changes only when its host
            // arrays are what the host does not hold, not when smaller batches of pass 2 would fit or another phase
            // exceeds the host either way.
            auto svd_phase_of = [&](const SvdPlan& plan) {
                return std::max(statistics_phase, svd_host_bytes(shape, plan, b.k) + stats_values);
            };
            const int64_t least_pieces = forms_on_host ? std::min(pieces, b.longest_row) : pieces;
            auto least_need = [&](const SvdPlan& plan) {
                const int64_t pages = held + std::max({phases, svd_phase_of(plan), pass2_fixed + 12 * least_pieces});
                return pages + pages / 512;
            };
            SvdPlan svd = choose_svd_plan(shape, svd_room, device);
            // (the vectors of call_bounds and tiny_excluded given back before the room is read)
            return_free_host_memory();
            const int64_t host_room = tnx_pt::memory::available_host_bytes();
            if (host_room >= 0 && least_need(svd) > host_room) {
                const SvdPlan kept_on_device = choose_svd_plan(shape, svd_room, device, true);
                if (least_need(kept_on_device) < least_need(svd)) svd = kept_on_device;
            }
            call_plan().svd = svd;
            call_plan().svd_planned = true;
            call_plan().svd_host_bytes = svd_host_bytes(shape, svd, b.k);
            phases = std::max(phases, svd_phase_of(svd));
        } else {
            phases = std::max(phases, tiny_host_bytes(b, settings) + (details ? 8 * nnz : 0));
        }
        // (with the page tables of these pages: 8 bytes for each page of 4 KiB, kernel memory of a cgroup)
        auto need = [&](int64_t piece_cap) {
            const int64_t pages = held + std::max(phases, pass2_fixed + 12 * piece_cap);
            return pages + pages / 512;
        };
        host = need(pieces);
        return_free_host_memory();
        const int64_t room = tnx_pt::memory::available_host_bytes();
        if (forms_on_host && room >= 0 && host > room) {
            // fewer kept entries in a batch of the kept matrix (more batches), down to the longest row of a cell
            const int64_t fit = need(0) <= room ? (room - room / 513 - held - pass2_fixed) / 12 : -1;
            pieces = fit >= b.longest_row ? std::min(pieces, fit) : b.longest_row;
            host = need(pieces);
        }
        call_plan().host_forms = forms_on_host;
        call_plan().piece_entries = pieces;
    }
    last_plan().host_bytes = host;
    // (the memory that the plan freed, the vectors of the bounds among them, given back before the room is read: the C
    // library keeps freed blocks below its mmap threshold, which the room would otherwise leave out)
    return_free_host_memory();
    require_host(host, "preprocess_cds on the GPU");
    require_least_units(device, settings, b, size_factors_in_call, tiny);
    require_copy_room("the copy of the results of preprocess_cds", result_copy_blocks(b, lsi), device);
}

void start_size_factors(c10::DeviceIndex device, const mp::Counts& counts) {
    const c10::cuda::CUDAGuard guard(device);
    last_plan() = PlanReport{};
    call_plan() = CallPlan{};
    require_host(5 * 8 * counts.n_cells, "estimate_size_factors on the GPU");
    int64_t longest = 1;
    for (int64_t c = 0; c < counts.n_cells; ++c) longest = std::max(longest, counts.row_ptr[c + 1] - counts.row_ptr[c]);
    if (requested_form() != "host")
        tnx_pt::memory::require_blocks_room("estimate_size_factors", size_factor_blocks(Caps{longest, 1, 0}), device);
    // (the copy of the size factors that the Python call makes on the device)
    require_copy_room("the copy of the size factors", {8 * counts.n_cells}, device);
}

Status size_factors(c10::DeviceIndex device, const mp::Counts& counts, bool round_exprs, mp::SizeFactorMethod method,
                    mp::SizeFactorResult* out, tnx_traj::Diagnostics* diagnostics) {
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    const int64_t n = counts.n_cells, nnz = counts.row_ptr[n];
    if (requested_form() == "host")
        return mp::estimate_size_factors(counts, round_exprs, method, tnx_traj::host_call_threads(), out, diagnostics);
    last_plan().on_device = true;
    int64_t longest = 1;
    for (int64_t c = 0; c < n; ++c) longest = std::max(longest, counts.row_ptr[c + 1] - counts.row_ptr[c]);
    auto blocks_of = [](const Caps& caps) { return size_factor_blocks(caps); };
    const Caps caps = plan_caps("estimate_size_factors", Caps{std::max<int64_t>(1, nnz), std::max<int64_t>(1, n), 0},
                                Caps{longest, 1, 0}, blocks_of, device);
    torch::Tensor ptr = longs(caps.segments + 1, device), value = doubles(caps.entries, device);
    torch::Tensor raw = doubles(caps.segments, device), total = doubles(caps.segments, device),
                  numerator = doubles(caps.segments, device), mean_input = doubles(caps.segments, device);
    std::vector<double> raw_host(static_cast<size_t>(n)), logs(static_cast<size_t>(n)), numerators(static_cast<size_t>(n));
    out->totals.resize(static_cast<size_t>(n));
    const bool log_total = method == mp::SizeFactorMethod::mean_geometric_mean_log_total;
    const auto ranges = segment_ranges(counts.row_ptr, n, caps.entries, caps.segments);
    note_batches(static_cast<int64_t>(ranges.size()));
    for (const auto& [c0, c1] : ranges) {
        const int64_t e0 = counts.row_ptr[c0], e1 = counts.row_ptr[c1], count = c1 - c0;
        upload(ptr.data_ptr<int64_t>(), counts.row_ptr + c0, count + 1, stream);
        upload(value.data_ptr<double>(), counts.value + e0, e1 - e0, stream);
        cell_totals_kernel<<<blocks_for(count, kThreads), kThreads, 0, stream>>>(
            ptr.data_ptr<int64_t>(), e0, value.data_ptr<double>(), count, round_exprs, log_total,
            raw.data_ptr<double>(), total.data_ptr<double>(), numerator.data_ptr<double>(),
            mean_input.data_ptr<double>());
        check_launch();
        download(raw_host.data() + c0, raw.data_ptr<double>(), count, stream);
        download(out->totals.data() + c0, total.data_ptr<double>(), count, stream);
        download(numerators.data() + c0, numerator.data_ptr<double>(), count, stream);
        download(logs.data() + c0, mean_input.data_ptr<double>(), count, stream);
    }
    out->empty_cells.clear();
    for (int64_t c = 0; c < n; ++c)
        if (raw_host[static_cast<size_t>(c)] == 0.0) out->empty_cells.push_back(c);
    if (!out->empty_cells.empty()) {
        // (the message of the exact path)
        mp::SizeFactorResult host;
        return mp::estimate_size_factors(counts, round_exprs, method, 1, &host, diagnostics);
    }
    const double divisor = mp::geometric_mean_divisor(logs.data(), n);
    out->size_factors.resize(static_cast<size_t>(n));
    for (int64_t c0 = 0; c0 < n; c0 += caps.segments) {
        const int64_t count = std::min(caps.segments, n - c0);
        upload(numerator.data_ptr<double>(), numerators.data() + c0, count, stream);
        size_factor_kernel<<<blocks_for(count, kThreads), kThreads, 0, stream>>>(numerator.data_ptr<double>(), divisor,
                                                                               count, raw.data_ptr<double>());
        check_launch();
        download(out->size_factors.data() + c0, raw.data_ptr<double>(), count, stream);
    }
    return Status::ok;
}

Status preprocess(c10::DeviceIndex device, const mp::Counts& counts, const double* size_factors,
                  const mp::PreprocessSettings& settings, mp::PreprocessResult* out,
                  tnx_traj::Diagnostics* diagnostics) {
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    const mp::Normalization norm = mp::normalization_of(settings);
    mp::PreprocessSettings host_settings = settings;
    host_settings.threads = tnx_traj::host_call_threads();
    // (start_call checked the host memory of the call, with the host plan of the dense path)
    if (requested_form() != "host") host_settings.host_plan_checked = true;
    auto host_form = [&]() {
        last_plan().on_device = false;
        return mp::preprocess_cds(counts, size_factors, host_settings, out, diagnostics);
    };
    const bool lsi = settings.method == mp::ReductionMethod::lsi;
    const std::string form = requested_form();
    const int64_t n_cells = counts.n_cells, n_genes = counts.n_genes, nnz = counts.row_ptr[n_cells];
    // the dense normalization path, and the checks before any work (with their messages), on the host
    if (norm.dense || form == "host" || n_genes == 0 || n_cells < 2) return host_form();
    for (int64_t c = 0; c < n_cells; ++c)
        if (std::isnan(size_factors[c])) return host_form();
    for (const int64_t g : settings.use_genes)
        if (g < 0 || g >= n_genes) return host_form();
    last_plan().on_device = true;
    const int method = static_cast<int>(norm.method);
    int64_t longest_cell = 1;
    for (int64_t c = 0; c < n_cells; ++c)
        longest_cell = std::max(longest_cell, counts.row_ptr[c + 1] - counts.row_ptr[c]);
    // (the normalized values of return_details: counted by the host plan of start_call)
    if (settings.keep_details) out->normalized.resize(static_cast<size_t>(nnz));

    // ---- pass 1: the normalized values, the sum of every gene in cell order and its count of entries
    std::vector<double> gene_sums(static_cast<size_t>(n_genes));
    std::vector<int64_t> gene_counts(static_cast<size_t>(n_genes));
    {
        auto blocks_of = [&](const Caps& caps) { return normalization_blocks(n_genes, caps); };
        // (the keys of a sort of a batch within sort_key_limit)
        const Caps caps = plan_caps("the normalization of preprocess_cds",
                                    Caps{std::max(longest_cell, std::min(std::max<int64_t>(1, nnz), sort_key_limit())),
                                         n_cells, 0},
                                    Caps{longest_cell, 1, 0}, blocks_of, device);
        torch::Tensor sums = doubles(n_genes, device), entries = longs(n_genes, device);
        C10_CUDA_CHECK(cudaMemsetAsync(sums.data_ptr<double>(), 0, 8 * n_genes, stream));
        C10_CUDA_CHECK(cudaMemsetAsync(entries.data_ptr<int64_t>(), 0, 8 * n_genes, stream));
        torch::Tensor ptr = longs(caps.segments + 1, device), col = ints(caps.entries, device),
                      value = doubles(caps.entries, device), sf = doubles(caps.segments, device),
                      normalized = doubles(caps.entries, device), bounds = longs(n_genes + 1, device);
        torch::Tensor keys = ints(caps.entries, device), order = longs(caps.entries, device);
        const auto ranges = segment_ranges(counts.row_ptr, n_cells, caps.entries, caps.segments);
        note_batches(static_cast<int64_t>(ranges.size()));
        for (const auto& [c0, c1] : ranges) {
            tnx_traj::throw_if_stopped();
            const int64_t e0 = counts.row_ptr[c0], e1 = counts.row_ptr[c1], count = c1 - c0, size = e1 - e0;
            upload(ptr.data_ptr<int64_t>(), counts.row_ptr + c0, count + 1, stream);
            upload(col.data_ptr<int32_t>(), counts.col + e0, size, stream);
            upload(value.data_ptr<double>(), counts.value + e0, size, stream);
            upload(sf.data_ptr<double>(), size_factors + c0, count, stream);
            normalize_kernel<<<blocks_for(count * kWarp, kThreads), kThreads, 0, stream>>>(
                ptr.data_ptr<int64_t>(), e0, value.data_ptr<double>(), sf.data_ptr<double>(), count, c0, method,
                normalized.data_ptr<double>(), nullptr);
            check_launch();
            if (settings.keep_details) download(out->normalized.data() + e0, normalized.data_ptr<double>(), size, stream);
            if (size == 0) continue;
            padded_order(col, size, caps.entries, keys, order, stream);
            lower_bounds_kernel<<<blocks_for(n_genes + 1, kThreads), kThreads, 0, stream>>>(
                keys.data_ptr<int32_t>(), size, n_genes, 0, bounds.data_ptr<int64_t>());
            check_launch();
            gene_sums_kernel<<<blocks_for(n_genes, kThreads), kThreads, 0, stream>>>(
                bounds.data_ptr<int64_t>(), order.data_ptr<int64_t>(), normalized.data_ptr<double>(), n_genes,
                sums.data_ptr<double>(), entries.data_ptr<int64_t>());
            check_launch();
        }
        download(gene_sums.data(), sums.data_ptr<double>(), n_genes, stream);
        download(gene_counts.data(), entries.data_ptr<int64_t>(), n_genes, stream);
    }
    out->genes_kept = mp::kept_genes(settings, n_genes, [&](int64_t g) { return gene_sums[static_cast<size_t>(g)]; });
    const int64_t n_kept = static_cast<int64_t>(out->genes_kept.size());
    int64_t k = 0, w = 0;
    Status status = mp::svd_dimensions(settings.num_dim, n_cells, n_kept, &k, &w, diagnostics);
    if (status != Status::ok) return status;
    if (std::min(n_cells, n_kept) < 6) {
        // the tiny branch (no random draws): its full SVD on the host, from the kept genes found here (the host path
        // normalizes the entries of these genes only; the normalized values of return_details stay those of pass 1)
        if (diagnostics) diagnostics->warnings.clear();
        host_settings.kept_given = true;
        host_settings.kept = out->genes_kept;
        return host_form();
    }

    // ---- the structure of the kept matrix: the entries of every kept gene (its count) and of every cell (the
    // multiplicity of its genes among the kept genes)
    Form cols, rows;
    cols.segments = n_kept;
    cols.ptr.assign(static_cast<size_t>(n_kept + 1), 0);
    for (int64_t j = 0; j < n_kept; ++j)
        cols.ptr[static_cast<size_t>(j + 1)] =
            cols.ptr[static_cast<size_t>(j)] + gene_counts[static_cast<size_t>(out->genes_kept[static_cast<size_t>(j)])];
    std::vector<int32_t> multiplicity(static_cast<size_t>(n_genes), 0);
    for (const int64_t g : out->genes_kept) ++multiplicity[static_cast<size_t>(g)];
    rows.segments = n_cells;
    rows.ptr.assign(static_cast<size_t>(n_cells + 1), 0);
    tnx_traj::parallel_ranges(n_cells, host_settings.threads, 1024, [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
            int64_t length = 0;
            for (int64_t e = counts.row_ptr[c]; e < counts.row_ptr[c + 1]; ++e)
                length += multiplicity[static_cast<size_t>(counts.col[e])];
            rows.ptr[static_cast<size_t>(c + 1)] = length;
        }
    });
    for (int64_t c = 0; c < n_cells; ++c) rows.ptr[static_cast<size_t>(c + 1)] += rows.ptr[static_cast<size_t>(c)];
    const int64_t a_nnz = cols.ptr[static_cast<size_t>(n_kept)];
    cols.entries = rows.entries = a_nnz;
    cols.set_longest();
    rows.set_longest();

    // ---- pass 2: the kept matrix in both forms. Whole on the device when it fits with the work of its stage, else
    // by ranges of cells into the forms on the host.
    {
        auto blocks_of = [&](const Caps& caps) { return kept_matrix_blocks(n_genes, n_kept, caps); };
        // (the keys of a sort of a batch within sort_key_limit: the whole stage only within it)
        const int64_t limit = sort_key_limit();
        const Caps total{std::max(longest_cell, std::min(std::max<int64_t>(1, nnz), limit)), n_cells,
                         std::max(rows.longest, std::min(std::max<int64_t>(1, a_nnz), limit))};
        Caps caps = plan_caps("the kept matrix of preprocess_cds", total, Caps{longest_cell, 1, rows.longest},
                              blocks_of, device);
        const bool whole = caps.entries >= std::max<int64_t>(1, nnz) && caps.segments >= n_cells &&
                           caps.second >= std::max<int64_t>(1, a_nnz);
        if (!whole) {
            // (the kept entries of a batch within the cap that start_call counted for the pieces on the host; a plan
            // that start_call did not count checks the host memory now)
            if (call_plan().host_forms) caps.second = std::max(rows.longest, std::min(caps.second, call_plan().piece_entries));
            else require_host(24 * a_nnz + 12 * caps.second, "the kept matrix of preprocess_cds held on the host");
            cols.index.resize(static_cast<size_t>(a_nnz));
            cols.value.resize(static_cast<size_t>(a_nnz));
            rows.index.resize(static_cast<size_t>(a_nnz));
            rows.value.resize(static_cast<size_t>(a_nnz));
        }
        torch::Tensor kept = longs(n_kept, device);
        upload(kept.data_ptr<int64_t>(), out->genes_kept.data(), n_kept, stream);
        torch::Tensor ptr = longs(caps.segments + 1, device), col = ints(caps.entries, device),
                      value = doubles(caps.entries, device), sf = doubles(caps.segments, device),
                      normalized = doubles(caps.entries, device), entry_cell = ints(caps.entries, device),
                      bounds = longs(n_genes + 1, device), lengths = longs(n_kept, device),
                      piece_ptr = longs(n_kept + 1, device);
        // (the pieces and the row arrays of a batch at the cap of the stage, and the outputs of its two sorts, once: in
        // the whole plan the pieces are the column form and the row arrays the row form)
        torch::Tensor piece_cell = ints(caps.second, device), piece_value = doubles(caps.second, device),
                      piece_column = ints(caps.second, device);
        torch::Tensor row_bounds = longs(caps.segments + 1, device), row_gene = ints(caps.second, device),
                      row_value = doubles(caps.second, device);
        torch::Tensor keys = ints(caps.entries, device), order = longs(caps.entries, device);
        torch::Tensor cell_keys = ints(caps.second, device), row_order = longs(caps.second, device);
        std::vector<int64_t> length_host(static_cast<size_t>(n_kept)), piece_host(static_cast<size_t>(n_kept + 1)),
            fill(static_cast<size_t>(n_kept), 0);
        std::vector<int32_t> piece_cell_host;
        std::vector<double> piece_value_host;
        if (!whole) {
            // (once, at the cap of the kept entries of a batch: a batch never holds more, so the buffers never grow)
            piece_cell_host.reserve(static_cast<size_t>(caps.second));
            piece_value_host.reserve(static_cast<size_t>(caps.second));
        }
        const auto ranges = segment_ranges(counts.row_ptr, n_cells, caps.entries, caps.segments, rows.ptr.data(),
                                           caps.second);
        note_batches(static_cast<int64_t>(ranges.size()));
        for (const auto& [c0, c1] : ranges) {
            tnx_traj::throw_if_stopped();
            const int64_t e0 = counts.row_ptr[c0], e1 = counts.row_ptr[c1], count = c1 - c0, size = e1 - e0;
            const int64_t a0 = rows.ptr[static_cast<size_t>(c0)], a1 = rows.ptr[static_cast<size_t>(c1)];
            const int64_t pieces = a1 - a0;
            upload(ptr.data_ptr<int64_t>(), counts.row_ptr + c0, count + 1, stream);
            upload(col.data_ptr<int32_t>(), counts.col + e0, size, stream);
            upload(value.data_ptr<double>(), counts.value + e0, size, stream);
            upload(sf.data_ptr<double>(), size_factors + c0, count, stream);
            normalize_kernel<<<blocks_for(count * kWarp, kThreads), kThreads, 0, stream>>>(
                ptr.data_ptr<int64_t>(), e0, value.data_ptr<double>(), sf.data_ptr<double>(), count, c0, method,
                normalized.data_ptr<double>(), entry_cell.data_ptr<int32_t>());
            check_launch();
            if (size > 0) {
                padded_order(col, size, caps.entries, keys, order, stream);
                lower_bounds_kernel<<<blocks_for(n_genes + 1, kThreads), kThreads, 0, stream>>>(
                    keys.data_ptr<int32_t>(), size, n_genes, 0, bounds.data_ptr<int64_t>());
                check_launch();
                run_lengths_kernel<<<blocks_for(n_kept, kThreads), kThreads, 0, stream>>>(
                    bounds.data_ptr<int64_t>(), kept.data_ptr<int64_t>(), n_kept, lengths.data_ptr<int64_t>());
                check_launch();
                download(length_host.data(), lengths.data_ptr<int64_t>(), n_kept, stream);
                piece_host[0] = 0;
                for (int64_t j = 0; j < n_kept; ++j)
                    piece_host[static_cast<size_t>(j + 1)] = piece_host[static_cast<size_t>(j)] + length_host[static_cast<size_t>(j)];
                upload(piece_ptr.data_ptr<int64_t>(), piece_host.data(), n_kept + 1, stream);
                kept_runs_kernel<<<blocks_for(n_kept * kWarp, kThreads), kThreads, 0, stream>>>(
                    bounds.data_ptr<int64_t>(), order.data_ptr<int64_t>(), entry_cell.data_ptr<int32_t>(),
                    normalized.data_ptr<double>(), kept.data_ptr<int64_t>(), piece_ptr.data_ptr<int64_t>(), n_kept,
                    piece_cell.data_ptr<int32_t>(), piece_value.data_ptr<double>(), piece_column.data_ptr<int32_t>());
                check_launch();
            } else {
                std::fill(piece_host.begin(), piece_host.end(), 0);
                std::fill(length_host.begin(), length_host.end(), 0);
                upload(piece_ptr.data_ptr<int64_t>(), piece_host.data(), n_kept + 1, stream);
            }
            // the row form of the cells of the range: the pieces in a stable order by cell (kept-gene order within a
            // cell)
            if (pieces > 0) {
                padded_order(piece_cell, pieces, caps.second, cell_keys, row_order, stream);
                lower_bounds_kernel<<<blocks_for(count + 1, kThreads), kThreads, 0, stream>>>(
                    cell_keys.data_ptr<int32_t>(), pieces, count, c0, row_bounds.data_ptr<int64_t>());
                check_launch();
                gather_kernel<int32_t><<<blocks_for(pieces, kThreads), kThreads, 0, stream>>>(
                    piece_column.data_ptr<int32_t>(), row_order.data_ptr<int64_t>(), pieces, row_gene.data_ptr<int32_t>());
                check_launch();
                gather_kernel<double><<<blocks_for(pieces, kThreads), kThreads, 0, stream>>>(
                    piece_value.data_ptr<double>(), row_order.data_ptr<int64_t>(), pieces, row_value.data_ptr<double>());
                check_launch();
            }
            if (pieces == 0)
                C10_CUDA_CHECK(cudaMemsetAsync(row_bounds.data_ptr<int64_t>(), 0, 8 * (count + 1), stream));
            if (whole) {
                cols.d_ptr = piece_ptr;
                cols.d_index = piece_cell;
                cols.d_value = piece_value;
                cols.resident = true;
                rows.d_ptr = row_bounds;
                rows.d_index = row_gene;
                rows.d_value = row_value;
                rows.resident = true;
                continue;
            }
            // the pieces into the column form on the host, the rows into the row form
            piece_cell_host.resize(static_cast<size_t>(pieces));     // (within the capacity reserved before the loop)
            piece_value_host.resize(static_cast<size_t>(pieces));
            download(piece_cell_host.data(), piece_cell.data_ptr<int32_t>(), pieces, stream);
            download(piece_value_host.data(), piece_value.data_ptr<double>(), pieces, stream);
            for (int64_t j = 0; j < n_kept; ++j) {
                const int64_t length = length_host[static_cast<size_t>(j)];
                if (length == 0) continue;
                const int64_t from = piece_host[static_cast<size_t>(j)];
                const int64_t to = cols.ptr[static_cast<size_t>(j)] + fill[static_cast<size_t>(j)];
                std::memcpy(cols.index.data() + to, piece_cell_host.data() + from, sizeof(int32_t) * length);
                std::memcpy(cols.value.data() + to, piece_value_host.data() + from, sizeof(double) * length);
                fill[static_cast<size_t>(j)] += length;
            }
            download(rows.index.data() + a0, row_gene.data_ptr<int32_t>(), pieces, stream);
            download(rows.value.data() + a0, row_value.data_ptr<double>(), pieces, stream);
        }
    }

    return_free_host_memory();

    // ---- the passes over the kept matrix: column statistics (PCA with scaling) or the TF-IDF values (LSI)
    const bool standardized = settings.scaling && !lsi;
    torch::Tensor center, spread;
    {
        Staging staging;
        const bool staged = !rows.resident || !cols.resident;
        if ((standardized || lsi) && staged) {
            auto blocks_of = [&](const Caps& caps) {
                return statistics_blocks(standardized, lsi, true, n_cells, n_kept, caps);
            };
            const Caps caps = plan_caps("the column statistics of preprocess_cds",
                                        Caps{std::max<int64_t>(1, a_nnz), std::max(n_cells, n_kept), 0},
                                        Caps{std::max(rows.longest, cols.longest), 1, 0}, blocks_of, device);
            staging.allocate(caps.entries, caps.segments, device);
        } else if (standardized || lsi) {
            // (the statistics beside the forms on the device: one unit)
            const std::vector<int64_t> blocks = statistics_blocks(standardized, lsi, false, n_cells, n_kept, Caps{});
            settle_cache(blocks, device);
            tnx_pt::memory::require_blocks_room("the column statistics of preprocess_cds", blocks, device);
            note_need(need_of(blocks, device));
        }
        if (standardized) {
            center = doubles(n_kept, device);
            spread = doubles(n_kept, device);
            note_batches(each_window(cols, staging, false, stream, [&](const Window& win) {
                const int64_t count = win.s1 - win.s0;
                column_statistics_kernel<<<blocks_for(count, kThreads), kThreads, 0, stream>>>(
                    win.ptr, win.base, win.value, count, n_cells, center.data_ptr<double>() + win.s0,
                    spread.data_ptr<double>() + win.s0);
                check_launch();
            }));
            out->center.resize(static_cast<size_t>(n_kept));
            out->scale.resize(static_cast<size_t>(n_kept));
            download(out->center.data(), center.data_ptr<double>(), n_kept, stream);
            download(out->scale.data(), spread.data_ptr<double>(), n_kept, stream);
            std::vector<int64_t> flat;
            for (int64_t j = 0; j < n_kept; ++j)
                if (out->scale[static_cast<size_t>(j)] == 0.0) flat.push_back(out->genes_kept[static_cast<size_t>(j)]);
            if (!flat.empty()) {
                if (diagnostics) diagnostics->message = mp::zero_scale_message(flat);
                return Status::invalid_argument;
            }
        }
        if (lsi) {
            torch::Tensor cell_sums = doubles(n_cells, device), gene_cells = doubles(n_kept, device);
            note_batches(each_window(rows, staging, false, stream, [&](const Window& win) {
                const int64_t count = win.s1 - win.s0;
                segment_totals_kernel<<<blocks_for(count, kThreads), kThreads, 0, stream>>>(
                    win.ptr, win.base, win.value, count, cell_sums.data_ptr<double>() + win.s0);
                check_launch();
            }));
            note_batches(each_window(cols, staging, false, stream, [&](const Window& win) {
                const int64_t count = win.s1 - win.s0;
                positive_counts_kernel<<<blocks_for(count, kThreads), kThreads, 0, stream>>>(
                    win.ptr, win.base, win.value, count, gene_cells.data_ptr<double>() + win.s0);
                check_launch();
            }));
            out->cell_sums.resize(static_cast<size_t>(n_cells));
            out->gene_cells.resize(static_cast<size_t>(n_kept));
            download(out->cell_sums.data(), cell_sums.data_ptr<double>(), n_cells, stream);
            download(out->gene_cells.data(), gene_cells.data_ptr<double>(), n_kept, stream);
            std::vector<double> idf_host;
            status = mp::lsi_frequencies(n_cells, out->cell_sums, out->gene_cells, &idf_host, diagnostics);
            if (status != Status::ok) return status;
            torch::Tensor idf = doubles(n_kept, device);
            upload(idf.data_ptr<double>(), idf_host.data(), n_kept, stream);
            torch::Tensor not_finite =
                torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device));
            auto* counter = reinterpret_cast<unsigned long long*>(not_finite.data_ptr<int64_t>());
            for (int pass = 0; pass < 2; ++pass) {
                Form& f = pass == 0 ? cols : rows;
                each_window(f, staging, true, stream, [&](const Window& win) {
                    const int64_t count = win.s1 - win.s0;
                    tf_idf_kernel<<<blocks_for(count * kWarp, kThreads), kThreads, 0, stream>>>(
                        win.ptr, win.base, win.index, count, win.s0, pass == 0, cell_sums.data_ptr<double>(),
                        idf.data_ptr<double>(), mp::kLsiScaleFactor, win.value, counter);
                    check_launch();
                });
            }
            int64_t bad = 0;
            download(&bad, not_finite.data_ptr<int64_t>(), 1, stream);
            if (bad > 0) {
                // (each value is counted once in each form)
                if (diagnostics) diagnostics->message = mp::lsi_not_finite_message(bad / 2);
                return Status::invalid_argument;
            }
        }
    }
    out->n_cells = n_cells;
    out->n_kept = n_kept;
    out->k = k;
    out->w = w;
    out->dense = false;
    out->tiny = false;
    out->method = settings.method;

    return_free_host_memory();

    // ---- the truncated SVD
    tnx_traj::reference_rng::RngState rng;
    if (tnx_traj::reference_rng::RngState::from_seed(2016, &rng) != Status::ok) return Status::internal_error;
    SvdShape shape;
    shape.m = n_cells;
    shape.n = n_kept;
    shape.w = w;
    shape.entries = a_nnz;
    shape.longest_row = rows.longest;
    shape.longest_col = cols.longest;
    shape.threads = host_settings.threads;
    shape.centered = standardized;
    const SvdPlan plan = plan_svd(shape, k, rows, cols, device, stream);
    mp::SvdOutcome svd;
    {
        DeviceOps ops(device, stream, shape, rows, cols, plan, standardized ? center.data_ptr<double>() : nullptr,
                      standardized ? spread.data_ptr<double>() : nullptr, out->center, out->scale);
        mp::SvdControl control;
        control.k = k;
        control.w = w;
        status = mp::lanczos_svd(ops, n_cells, n_kept, control, &rng, &svd, diagnostics);
        if (status != Status::ok) return status;
    }
    // (the kept matrix is no longer needed: its memory is free before the results)
    rows = Form();
    cols = Form();
    return_free_host_memory();
    out->restarts = svd.restarts;
    out->products = svd.products;
    out->converged = svd.converged;
    if (settings.keep_details) out->start_vector = svd.start;
    if (lsi) {
        status = mp::assemble_lsi_results(svd.d, svd.U, svd.V, n_cells, n_kept, k, host_settings.threads,
                                          settings.keep_details, out, diagnostics);
        if (status != Status::ok) return status;
    } else {
        mp::assemble_results(svd.d, svd.U, svd.V, n_cells, n_kept, k, settings.keep_details, out);
    }
    out->rng_state.resize(tnx_traj::reference_rng::kStateWords);
    rng.to_vector(out->rng_state.data());
    return Status::ok;
}

}  // namespace tnx_pt::mprep_cuda
