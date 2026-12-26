// CPU implementation of the tenex.pseudotime operators and the Python
// bindings. With TENEX_WITH_CUDA the module also dispatches CUDA tensors to
// the kernels of pseudotime_cuda.cu. Each operator exposes its own reference
// or deterministic numerical contract.
//
// Build with -ffp-contract=off so that the compiler keeps every
// multiplication and addition separate (pseudotime_common.h).
//
// Third-party notices. The DPT, PAGA and UMAP operators of this
// file port code or reproduce the numerical behavior of permissively licensed
// projects. Their license texts are in THIRD_PARTY_NOTICES and under
// tenex/csrc/third_party/:
//   numba (BSD-2-Clause)         numba/            numba_schedule_2d
//   umap-learn (BSD-3-Clause)    umap_learn/       smooth_knn, fuzzy union
//   Scanpy (BSD-3-Clause)        scanpy/           transitions, eigenvector
//                                                  post-processing, DPT
//   scikit-learn (BSD-3-Clause)  scikit_learn/     ArgKmin heaps
//   SciPy (BSD-3-Clause)         scipy/            pearsonr, CSR semantics
//   NumPy (BSD-3-Clause)         numpy_reduction/  pairwise summation
//   OpenBLAS (BSD-3-Clause)      openblas/         ddot order
//   Arm Optimized Routines (MIT) arm_optimized_routines/  expf, exp

// (the one definition of the stage state of the launch reserve in this extension, kernel_stack_stage.h)
#define TENEX_KERNEL_STACK_STAGE_DEFINE
#include "kernel_stack_stage.h"
// (the one definition of the report of the Slingshot plans of a thread in this extension, slingshot_plan_report.h)
#define TENEX_SLINGSHOT_PLAN_REPORT_DEFINE
#include "slingshot_plan_report.h"
// (the one definition of the report of the pieces of the last call of a thread in this extension, stage_plan_report.h)
#define TENEX_STAGE_PLAN_REPORT_DEFINE
#include "stage_plan_report.h"
#include "device_calls_api.h"
#include <ATen/Parallel.h>
#include "torch_bindings.h"
#include "test_hooks.h"
#include <torch/version.h>
#include "kernel_stack_bindings.h"
#if defined(TENEX_WITH_CUDA)
#include "kernel_code_bindings.h"
#else
#include "cell_order.h"
#endif

#include "memory_refusal.h"

#include <algorithm>
#include <cfenv>
#include <array>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <memory>
#include <vector>

#include "pseudotime_common.h"
#include "knn_cpu/knn_block.h"
#include "pseudotime_numpy.h"
#include "pseudotime_ops.h"
#include "trajectory_bridge.h"
#include "dpt_arnaud/dpt_arnaud_torch.h"
#include "trajectory/labels/labels.h"
#include "monocle3_learn_graph_torch.h"
#include "monocle3_cells_torch.h"
#include "monocle3_preprocess_torch.h"
#include "one_thread_scope.h"
#include "paga_labels.h"
#include "pseudotime_memory.h"
#include "thread_group.h"
#if defined(TENEX_WITH_CUDA)
#include <c10/cuda/CUDAGuard.h>

#include "kernel_stack.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cusparse.h>
#endif

namespace tnx_pt {

namespace {

// The heaps of scikit-learn ArgKmin for row i (see sk_heaps_kernel), followed
// by its final simultaneous_sort.
template <typename T>
void sk_emulate_row(const T* X, const double* xx, int64_t n, int64_t d, int64_t i, const KnnOptions& opt,
                    double* out_v, int64_t* out_i) {
    const int64_t k_heap = opt.k_heap;
    const T* xi = X + i * d;
    const SkGemmLayout layout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)};
    if (!opt.on_y) {
        for (int64_t s = 0; s < k_heap; ++s) {
            out_v[s] = DBL_MAX;
            out_i[s] = 0;
        }
        for (int64_t j = 0; j < n; ++j)
            heap_push(out_v, out_i, k_heap,
                      pair_value_sk(static_cast<int>(opt.metric), xi, X + j * d, d, xx[i], xx[j], i, j, layout),
                      j);
    } else {
        const int64_t chunk = std::min(n, opt.chunk_size);
        const int64_t n_chunks = (n + chunk - 1) / chunk;
        const int64_t n_thr = std::min(n_chunks, opt.n_threads);
        std::vector<double> hv(k_heap);
        std::vector<int64_t> hi(k_heap);
        for (int64_t s = 0; s < k_heap; ++s) {
            out_v[s] = DBL_MAX;
            out_i[s] = 0;
        }
        for (int64_t t = 0; t < n_thr; ++t) {
            int64_t c_lo, c_hi;
            omp_static_block(n_chunks, n_thr, t, &c_lo, &c_hi);
            const int64_t y0 = c_lo * chunk, y1 = std::min(n, c_hi * chunk);
            for (int64_t s = 0; s < k_heap; ++s) {
                hv[s] = DBL_MAX;
                hi[s] = -1;
            }
            for (int64_t j = y0; j < y1; ++j)
                heap_push(hv.data(), hi.data(), k_heap,
                          pair_value_sk(static_cast<int>(opt.metric), xi, X + j * d, d, xx[i], xx[j], i, j,
                                        layout), j);
            for (int64_t s = 0; s < k_heap; ++s) heap_push(out_v, out_i, k_heap, hv[s], hi[s]);
        }
    }
    simultaneous_sort(out_v, out_i, k_heap, static_cast<int>(opt.sort_variant));
}

// Only the explicit Apple comparison profile takes a PyTorch CPU dot.
// scikit-learn promotes float32 coordinates before computing the norms.
template <typename T>
double row_dot(const T* x, int64_t d, int64_t profile) {
#if defined(__APPLE__)
    if (profile == 6) {
        if (!d) return 0.0;
        const auto type = std::is_same<T, float>::value ? torch::kFloat32 : torch::kFloat64;
        auto row = torch::from_blob(const_cast<T*>(x), {d}, type).to(torch::kFloat64);
        return at::dot(row, row).template item<double>();
    }
#endif
    return ddot_self(x, d, static_cast<int>(profile & 1), static_cast<int>(profile >> 1));
}

// Shared setup and output of the two CPU scans below.
template <typename T>
struct KnnCpuOutputs {
    std::vector<double> xx;
    torch::Tensor o_idx, o_dist, o_d2;
    std::atomic<int64_t> n_tie{0};
    std::vector<char> tied;
};

template <typename T>
void knn_cpu_prepare(const torch::Tensor& Xc, const KnnOptions& opt, KnnCpuOutputs<T>* o) {
    const int64_t n = Xc.size(0), d = Xc.size(1);
    const T* X = Xc.data_ptr<T>();
    TORCH_CHECK_VALUE(opt.k_heap >= 1 && opt.k_heap <= n,
                      "the number of neighbors must be in [1, number of cells], got ", opt.k_heap);
    TORCH_CHECK_VALUE(opt.n_out >= 1 && opt.n_out <= opt.k_heap,
                      "the number of returned neighbors must be in [1, number of neighbors], got ",
                      opt.n_out);
    o->xx.assign(static_cast<size_t>(n), 0.0);
    double* xx = o->xx.data();
    tnx_pt::bridge::parallel_for(0, n, 256, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i)
            xx[i] = row_dot(X + i * d, d, opt.ddot_kernel);
    });
    // Every pair value is finite for squared row norms inside the range of
    // trajectory/common/coordinate_range.h (the same check as knn_cuda).
    TORCH_CHECK_VALUE(tnx_traj::squared_lengths_in_range(xx, n, tnx_traj::largest_squared_norm(d)),
                      knn_range_message(d));
    auto opts = torch::TensorOptions();
    o->o_idx = torch::empty({n, opt.n_out}, opts.dtype(torch::kInt64));
    o->o_dist = torch::empty({n, opt.n_out}, opts.dtype(torch::kFloat32));
    o->o_d2 = torch::empty({n, opt.n_out}, opts.dtype(torch::kFloat64));
    o->tied.assign(static_cast<size_t>(n), 0);
}

// The kk smallest (value, index) pairs of row i in increasing order (v, ix), the
// tie check and the output of the row. A row with a tie among them gets the
// heaps of scikit-learn replayed (brute force) instead.
template <typename T>
void knn_cpu_finish_row(const T* X, int64_t n, int64_t d, int64_t i, int64_t kk, const KnnOptions& opt,
                        const double* v, const int64_t* ix, double* sv, int64_t* si,
                        KnnCpuOutputs<T>* o) {
    const bool is_f32 = std::is_same<T, float>::value;
    const int64_t n_out = opt.n_out;
    bool tie = false;
    for (int64_t s = 0; s + 1 < kk; ++s)
        if (v[s] == v[s + 1]) tie = true;
    const double* rv = v;
    const int64_t* ri = ix;
    if (tie) {
        // the heaps of the brute force are replayed; the trees break
        // ties by their traversal, which is not reproduced (such rows
        // are returned in tie_rows)
        if (opt.metric == 0) {
            sk_emulate_row(X, o->xx.data(), n, d, i, opt, sv, si);
            rv = sv;
            ri = si;
        }
        o->n_tie.fetch_add(1);
        o->tied[i] = 1;
    }
    int64_t* oi = o->o_idx.template data_ptr<int64_t>();
    float* od = o->o_dist.template data_ptr<float>();
    double* o2 = o->o_d2.template data_ptr<double>();
    for (int64_t s = 0; s < n_out; ++s) {
        oi[i * n_out + s] = ri[s];
        o2[i * n_out + s] = rv[s];
        od[i * n_out + s] = sklearn_distance_f32(rv[s], is_f32);
    }
}

template <typename T>
KnnResult knn_cpu_result(int64_t n, KnnCpuOutputs<T>* o) {
    torch::Tensor stats = torch::tensor({int64_t(n), o->n_tie.load(), int64_t(n)}, torch::kInt64);
    std::vector<int64_t> tr;
    for (int64_t i = 0; i < n; ++i)
        if (o->tied[i]) tr.push_back(i);
    torch::Tensor tie_rows = torch::from_blob(tr.data(), {static_cast<int64_t>(tr.size())}, torch::kInt64).clone();
    return {o->o_idx, o->o_dist, o->o_d2, stats, tie_rows};
}

// Inserts (val, j) into the increasing list (v, ix) of length kk when it ranks
// before the last entry by (value, index).
inline void knn_insert(double* v, int64_t* ix, int64_t kk, double val, int64_t j) {
    if (!lex_less(val, j, v[kk - 1], ix[kk - 1])) return;
    int64_t pos = kk - 1;
    while (pos > 0 && lex_less(val, j, v[pos - 1], ix[pos - 1])) {
        v[pos] = v[pos - 1];
        ix[pos] = ix[pos - 1];
        --pos;
    }
    v[pos] = val;
    ix[pos] = j;
}

// Reference scan: every row against every point with pair_value_sk, one row at
// a time (diagnostic binding knn_cpu_rowwise; knn_cpu gives the same result).
template <typename T>
KnnResult knn_cpu_rowwise_impl(const torch::Tensor& Xc, const KnnOptions& opt) {
    const int64_t n = Xc.size(0), d = Xc.size(1);
    const T* X = Xc.data_ptr<T>();
    KnnCpuOutputs<T> o;
    knn_cpu_prepare(Xc, opt, &o);
    const int64_t k_heap = opt.k_heap;
    const int64_t kk = std::min<int64_t>(k_heap + 1, n);
    const double* xx = o.xx.data();
    const SkGemmLayout layout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)};
    tnx_pt::bridge::parallel_for(0, n, 1, [&](int64_t b, int64_t e) {
        std::vector<double> v(kk), sv(k_heap);
        std::vector<int64_t> ix(kk), si(k_heap);
        for (int64_t i = b; i < e; ++i) {
            std::fill(v.begin(), v.end(), d_inf());
            std::fill(ix.begin(), ix.end(), LLONG_MAX);
            const T* xi = X + i * d;
            for (int64_t j = 0; j < n; ++j)
                knn_insert(v.data(), ix.data(), kk,
                           pair_value_sk(static_cast<int>(opt.metric), xi, X + j * d, d, xx[i], xx[j], i, j, layout),
                           j);
            knn_cpu_finish_row(X, n, d, i, kk, opt, v.data(), ix.data(), sv.data(), si.data(), &o);
        }
    });
    return knn_cpu_result(n, &o);
}

// Blocked scan (the default CPU path). The queries are taken in blocks of
// kQueryBlock rows; each block meets the points in blocks of at most
// point_block columns, transposed into a feature-major panel. The kernels of
// knn_cpu/knn_block.h evaluate kQueryRows queries against a panel, every pair
// with the operations of pair_value_sk; the pairs that scikit-learn's layout
// gives another accumulation order (small-matrix kernel, the split
// accumulators at the end of a large last chunk) are evaluated again with
// pair_value_sk. Every row sees the points in increasing order and keeps the
// kk smallest by (value, index), which do not depend on that order anyway, so
// the result equals the row scan bit for bit for any thread count. Work:
// O(n^2 d) with the pairs of 16 points in vector lanes; memory per thread
// O(d point_block + kQueryBlock kk).
template <typename T>
KnnResult knn_cpu_impl(const torch::Tensor& Xc, const KnnOptions& opt) {
    namespace kb = knn_block;
    const int64_t n = Xc.size(0), d = Xc.size(1);
    const T* X = Xc.data_ptr<T>();
    KnnCpuOutputs<T> o;
    knn_cpu_prepare(Xc, opt, &o);
    const int64_t k_heap = opt.k_heap;
    const int64_t kk = std::min<int64_t>(k_heap + 1, n);
    const double* xx = o.xx.data();
    const SkGemmLayout layout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)};
    const int metric = static_cast<int>(opt.metric);
    const int kind = metric != 0 ? kb::kTree
                                 : ((layout.family != 0 || layout.chunk < 1) ? kb::kExact : kb::kSkPanels);
    // K panels of the scikit-learn dgemm (the split of sk_middle_term_skylakex).
    std::vector<int64_t> panel_ends;
    for (int64_t ls = 0; ls < d;) {
        int64_t kl = d - ls;
        if (kl >= 768) kl = 384;
        else if (kl > 384) kl = ((kl / 2 + 15) / 16) * 16;
        ls += kl;
        panel_ends.push_back(ls);
    }
    // Pairs outside the kernels' arithmetic (kSkPanels only): a superset of the
    // pairs whose sk_middle_term_skylakex is the small-matrix kernel (both chunk
    // sizes take part in the test) or has split accumulators (only points in the
    // last size % 16 rows of a chunk of more than 192 rows).
    const bool sk = kind == kb::kSkPanels;
    const int64_t cs = sk ? std::min(layout.chunk, n) : 1;
    const int64_t full_chunks = n / cs;
    auto chunk_size_of = [&](int64_t row) { return row / cs < full_chunks ? cs : n - full_chunks * cs; };
    auto small_pair = [&](int64_t M, int64_t N) {
        return static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(d) <= 1.0e6 &&
               M * N <= 1200 && d >= 32;
    };
    bool any_small = false;
    std::vector<char> tail_point;
    if (sk) {
        const int64_t sizes[2] = {cs, n - full_chunks * cs};
        for (int64_t a : sizes)
            for (int64_t b : sizes)
                if (a > 0 && b > 0 && small_pair(a, b)) any_small = true;
        tail_point.assign(static_cast<size_t>(n), 0);
        for (int64_t c = 0; c < n; ++c) {
            const int64_t M = chunk_size_of(c);
            const int64_t pos = c - (c / cs) * cs;
            if (M > 192 && pos >= M - M % 16) tail_point[c] = 1;
        }
    }
    // Query rows per block: up to 256 (each panel serves all of them), at least
    // four blocks per thread when there are enough rows.
    const int64_t threads = tnx_pt::bridge::host_threads();
    const int64_t kQueryBlock = std::max<int64_t>(
        kb::kQueryRows, std::min<int64_t>(256, (n / (4 * threads)) / kb::kQueryRows * kb::kQueryRows));
    // Panel of at most 128 KiB, whole point groups.
    const int64_t point_block = std::max<int64_t>(
        kb::kPointGroup, std::min<int64_t>(1024, (16384 / std::max<int64_t>(d, 1)) / kb::kPointGroup * kb::kPointGroup));
    const kb::KernelTable& kernels = kb::kernels();
    const int64_t n_qblocks = (n + kQueryBlock - 1) / kQueryBlock;
    tnx_pt::bridge::parallel_for(0, n_qblocks, 1, [&](int64_t qb_begin, int64_t qb_end) {
        const int64_t width_max = (std::min(point_block, n) + kb::kPointGroup - 1) / kb::kPointGroup * kb::kPointGroup;
        std::vector<double> panel(static_cast<size_t>(std::max<int64_t>(d, 1) * width_max));
        std::vector<double> yy(static_cast<size_t>(width_max));
        std::vector<double> values(static_cast<size_t>(kb::kQueryRows * width_max));
        std::vector<double> xq(static_cast<size_t>(kb::kQueryRows * std::max<int64_t>(d, 1)));
        double xxq[kb::kQueryRows];
        std::vector<double> v(static_cast<size_t>(kQueryBlock * kk)), sv(k_heap);
        std::vector<int64_t> ix(static_cast<size_t>(kQueryBlock * kk)), si(k_heap);
        for (int64_t qb = qb_begin; qb < qb_end; ++qb) {
            // (a stopped host call leaves the query blocks that are left: its results are not used, host_loops.h)
            if (tnx_traj::stop_point()) return;
            const int64_t q0 = qb * kQueryBlock, q1 = std::min(n, q0 + kQueryBlock);
            std::fill(v.begin(), v.end(), d_inf());
            std::fill(ix.begin(), ix.end(), LLONG_MAX);
            for (int64_t c0 = 0; c0 < n; c0 += point_block) {
                const int64_t nc = std::min(point_block, n - c0);
                const int64_t width = (nc + kb::kPointGroup - 1) / kb::kPointGroup * kb::kPointGroup;
                for (int64_t f = 0; f < d; ++f) {
                    double* prow = panel.data() + f * width;
                    for (int64_t p = 0; p < nc; ++p) prow[p] = static_cast<double>(X[(c0 + p) * d + f]);
                    for (int64_t p = nc; p < width; ++p) prow[p] = 0.0;
                }
                for (int64_t p = 0; p < nc; ++p) yy[p] = xx[c0 + p];
                for (int64_t p = nc; p < width; ++p) yy[p] = 0.0;
                bool block_tail = false;
                if (sk)
                    for (int64_t p = 0; p < nc && !block_tail; ++p) block_tail = tail_point[c0 + p] != 0;
                for (int64_t g = q0; g < q1; g += kb::kQueryRows) {
                    const int64_t rows = std::min<int64_t>(kb::kQueryRows, q1 - g);
                    for (int64_t r = 0; r < kb::kQueryRows; ++r) {
                        const int64_t q = g + (r < rows ? r : 0);
                        for (int64_t f = 0; f < d; ++f) xq[r * d + f] = static_cast<double>(X[q * d + f]);
                        xxq[r] = xx[q];
                    }
                    kb::BlockArgs args{kind, d, xq.data(), xxq, panel.data(), yy.data(), width,
                                       panel_ends.data(), static_cast<int64_t>(panel_ends.size()), values.data()};
                    kernels.block(args);
                    if (sk && (any_small || block_tail)) {
                        for (int64_t r = 0; r < rows; ++r) {
                            const int64_t q = g + r;
                            const int64_t N = chunk_size_of(q);
                            for (int64_t p = 0; p < nc; ++p) {
                                const int64_t c = c0 + p;
                                if (tail_point[c] || (any_small && small_pair(chunk_size_of(c), N)))
                                    values[r * width + p] = pair_value_sk(metric, X + q * d, X + c * d, d, xx[q],
                                                                          xx[c], q, c, layout);
                            }
                        }
                    }
                    for (int64_t r = 0; r < rows; ++r) {
                        double* vr = v.data() + (g + r - q0) * kk;
                        int64_t* ir = ix.data() + (g + r - q0) * kk;
                        const double* val = values.data() + r * width;
                        for (int64_t p = 0; p < nc; ++p)
                            if (val[p] <= vr[kk - 1]) knn_insert(vr, ir, kk, val[p], c0 + p);
                    }
                }
            }
            for (int64_t i = q0; i < q1; ++i)
                knn_cpu_finish_row(X, n, d, i, kk, opt, v.data() + (i - q0) * kk, ix.data() + (i - q0) * kk,
                                   sv.data(), si.data(), &o);
        }
    });
    return knn_cpu_result(n, &o);
}

// Certified search (the default CPU path from kCertifiedMinimum points on). The points
// are split by a k-d tree (median splits on the coordinate of the largest spread) into
// leaves of at most kLeafPoints, and every node keeps the box of its points (exact
// coordinate minima and maxima) and their largest squared norm. The queries of one leaf
// visit the nodes best first, in increasing order of the box-to-box lower bound of the
// squared distance. At a leaf node each query gives the leaf's points binary32 pre-scores
// and forms the value of the scan (pair_value_sk) for the points that the pre-score bound
// does not rule out (see knn_cpu_certified_impl), unless the query-to-box bound proves
// that every point of the leaf has a value above the query's kk-th value so far, t. The
// visit stops once the next node's bound proves this for every query. A point whose value
// is not formed thus has a value above t, and t only decreases as points are added. So
// the kk smallest (value, index) pairs of a row, and with them the tie check and the
// output, equal those of the full scan for any thread count. A row whose bounds never
// succeed is scored against every point.
// The bounds: the exact squared distance D of x and y is at least the sum over the
// coordinates of the squared gap between x (or the query box) and the box of y (kernels
// box_rows and box_box of knn_cpu/knn_block.h; box_rows_f32 has its own analysis). Their
// own rounding (at most (d + 10) 2^-53 relative, in any summation order) is covered by a
// margin of 2^-30, underflow by 2^-1022 for each operation. A pair value differs from D
// by at most the error of the scikit-learn formula (metric 0: 2.5 gamma_{d+3}
// (|x|^2 + |y|^2); metric 1: gamma_{d+3} relative), the bounds of the GPU certification
// (pseudotime_cuda.cu), plus the same underflow term.
constexpr int64_t kCertifiedMinimum = 8192;
constexpr int64_t kLeafPoints = 128;
constexpr double kGeomMargin = 0x1p-30;

struct KnnTree {
    std::vector<int64_t> perm;              // points in leaf order
    std::vector<int64_t> begin, end;        // node: perm[begin .. end)
    std::vector<int32_t> left, right;       // children (-1: leaf)
    std::vector<double> lo, hi;             // node boxes, nodes x d
    std::vector<double> norm_max;           // largest squared norm of the node
    std::vector<int32_t> leaves;            // leaf nodes in perm order
};

// Test hook knn_search = auto (default) | scan | certified: the CPU path (no
// output depends on it). Other values are an error.
int knn_search_request() {
    const char* env = tenex_hooks::get("knn_search");
    if (env == nullptr || std::strcmp(env, "auto") == 0) return 0;
    if (std::strcmp(env, "scan") == 0) return 1;
    if (std::strcmp(env, "certified") == 0) return 2;
    TORCH_CHECK(false, "the hook knn_search must be auto, scan or certified");
    return 0;
}

template <typename T>
KnnTree knn_tree(const T* X, int64_t n, int64_t d, const double* xx) {
    KnnTree t;
    t.perm.resize(static_cast<size_t>(n));
    std::iota(t.perm.begin(), t.perm.end(), int64_t{0});
    auto add_node = [&](int64_t b, int64_t e) {
        t.begin.push_back(b);
        t.end.push_back(e);
        t.left.push_back(-1);
        t.right.push_back(-1);
        t.lo.resize(t.lo.size() + static_cast<size_t>(d));
        t.hi.resize(t.hi.size() + static_cast<size_t>(d));
        t.norm_max.push_back(0.0);
        return static_cast<int32_t>(t.begin.size() - 1);
    };
    add_node(0, n);
    std::vector<int32_t> stack{0};
    while (!stack.empty()) {
        const int32_t node = stack.back();
        stack.pop_back();
        const int64_t b = t.begin[node], e = t.end[node];
        double* lo = t.lo.data() + static_cast<size_t>(node) * d;
        double* hi = t.hi.data() + static_cast<size_t>(node) * d;
        for (int64_t f = 0; f < d; ++f) {
            lo[f] = d_inf();
            hi[f] = -d_inf();
        }
        double nm = 0.0;
        for (int64_t p = b; p < e; ++p) {
            const T* x = X + t.perm[p] * d;
            for (int64_t f = 0; f < d; ++f) {
                const double v = static_cast<double>(x[f]);
                lo[f] = std::min(lo[f], v);
                hi[f] = std::max(hi[f], v);
            }
            nm = std::max(nm, xx[t.perm[p]]);
        }
        t.norm_max[node] = nm;
        if (e - b <= kLeafPoints) continue;
        int64_t dim = 0;
        for (int64_t f = 1; f < d; ++f)
            if (hi[f] - lo[f] > hi[dim] - lo[dim]) dim = f;
        const int64_t mid = b + (e - b) / 2;
        std::nth_element(t.perm.begin() + b, t.perm.begin() + mid, t.perm.begin() + e, [&](int64_t a, int64_t c) {
            const T va = X[a * d + dim], vc = X[c * d + dim];
            return va < vc || (va == vc && a < c);
        });
        const int32_t l = add_node(b, mid);
        const int32_t r = add_node(mid, e);
        t.left[node] = l;
        t.right[node] = r;
        stack.push_back(r);
        stack.push_back(l);
    }
    for (int32_t node = 0; node < static_cast<int32_t>(t.begin.size()); ++node)
        if (t.left[node] < 0) t.leaves.push_back(node);
    std::sort(t.leaves.begin(), t.leaves.end(), [&](int32_t a, int32_t b) { return t.begin[a] < t.begin[b]; });
    return t;
}

// Binary32 pre-scoring of the certified search. A pair of a scored leaf first gets a
// binary32 pre-score a = (|x'|^2 + |y'|^2) - 2 x'.y' from the binary32 roundings x', y'
// of the coordinates (exact for binary32 input): squared norms and the dot product summed
// in binary32 (kernel prescore_f32 of knn_cpu/knn_block.h; any summation order, with or
// without fused multiply-adds), then one rounding for the sum of the norms and one for the
// difference. The exact value of the pair (pair_value_sk, the formula the scan evaluates)
// is formed only when a does not prove it above the row's kk-th value t. With u = 2^-24,
// S = |x' - y'|^2 and N = |x'|^2 + |y'|^2 (exact):
//  * a finite: each norm differs from its exact value by at most gamma_d(u) times it, the
//    dot product by at most gamma_d(u) sum |x'_f y'_f| <= gamma_d(u) N / 2, and the last
//    two roundings add at most u (N + 2 N) plus higher-order terms (S <= 2 N), so
//    |a - S| <= E = (gamma_{2d+6}(u) 1.01 + 2^-120) N + (16 d + 16) 2^-126. The last two
//    terms cover underflow: an operation whose result is subnormal or flushed to zero loses
//    at most 2^-126, and a subnormal operand read as zero changes a product x'_f y'_f by at
//    most 2^-126 (1 + y'_f^2). The bound is absolute in N, so it holds under any
//    cancellation, however large the coordinates. An overflow, or an input beyond the
//    binary32 range, leaves an infinite or NaN a (a finite a never comes from an infinite
//    intermediate): such a pair is always scored exactly.
//  * |D^(1/2) - S^(1/2)| <= |x' - x| + |y' - y| <= c, D = |x - y|^2, with
//    c = u (|x| + |y|) + 2 d^(1/2) 2^-126 for binary64 input (each coordinate rounded to
//    binary32, flushed or not), c = 0 for binary32 input; |x|, |x'| are bounded above from
//    the computed squared norm (within gamma_d of the exact one).
//  * the exact value differs from D by at most the error of the scikit-learn formula plus
//    an underflow term (ruled_out).
// So the exact value exceeds t whenever a > A = (sqrt(L) + c)^2 + E, L the lower bound of D
// that ruled_out needs (norms: the row's and the largest of the leaf). A is formed with
// upward margins of 2^-40 (far above its own rounding) and compared in binary32 after
// rounding up. The same holds for the partial pre-score over the first m features (in the
// order of the panels), with which the kernel may stop early: its exact squared distance
// S_m <= S and its norm sum N_m <= N, so a partial pre-score above A rules the pair out as
// well. The features are taken in decreasing order of their variance, so the first ones
// carry most of the distance. The kk smallest pairs of a row and its output stay those of
// the full scan. A row without kk values yet first scores the kk points of the leaf with
// the smallest a (any kk points give an upper bound of t).
template <typename T>
KnnResult knn_cpu_certified_impl(const torch::Tensor& Xc, const KnnOptions& opt) {
    namespace kb = knn_block;
    const int64_t n = Xc.size(0), d = Xc.size(1);
    const T* X = Xc.data_ptr<T>();
    KnnCpuOutputs<T> o;
    knn_cpu_prepare(Xc, opt, &o);
    const int64_t k_heap = opt.k_heap;
    const int64_t kk = std::min<int64_t>(k_heap + 1, n);
    const double* xx = o.xx.data();
    const SkGemmLayout layout{n, opt.chunk_size, static_cast<int>(opt.ddot_kernel & 1)};
    const int metric = static_cast<int>(opt.metric);
    // Error of a pair value against the exact squared distance (the bounds of the GPU
    // certification, pseudotime_cuda.cu): metric 0 absolute abs_coef (|x|^2 + |y|^2),
    // metric 1 relative rel.
    const double u64 = std::ldexp(1.0, -53);
    const double g64 = (d + 3) * u64 / (1.0 - (d + 3) * u64);
    const double abs_coef = metric == 0 ? 2.5 * g64 * 1.01 : 0.0;
    const double rel = metric == 0 ? 1e-12 : g64 * 1.01 + 1e-12;
    // Underflow (and flush-to-zero) of the binary64 bounds and pair values: at most
    // 2^-1022 for each of their operations.
    const double abs64 = (16.0 * static_cast<double>(d) + 16.0) * 0x1p-1022;
    // A value at most t cannot come from a point whose exact squared distance has the
    // lower bound lb (xn, yn: the largest squared norms involved).
    auto ruled_out = [&](double lb, double t, double xn, double yn) {
        const double low = (lb * (1.0 - rel) - abs_coef * (xn + yn) * (1.0 + kGeomMargin)) * (1.0 - kGeomMargin);
        return low - abs64 > t;
    };
    // The binary32 bound (see above).
    const double u32 = std::ldexp(1.0, -24);
    const double g32 = (2 * d + 6) * u32 / (1.0 - (2 * d + 6) * u32) * 1.01 + 0x1p-120;
    const double under = (16.0 * static_cast<double>(d) + 16.0) * 0x1p-126;
    const double tiny = 2.0 * std::sqrt(static_cast<double>(d)) * 0x1p-126;
    const bool rounded_input = !std::is_same<T, float>::value;
    const double up = 1.0 + 0x1p-40;
    // |x| from above (the computed squared norm is within gamma_d of the exact one), and
    // |x'|^2 from above.
    auto norm_above = [&](double sq) { return std::sqrt(sq * (1.0 + kGeomMargin)) * up; };
    auto rounded_norm_sq_above = [&](double sq) {
        if (!rounded_input) return sq * (1.0 + kGeomMargin) * up;
        const double r = (norm_above(sq) * (1.0 + u32) * up + tiny) * up;
        return r * r * up;
    };
    // A for a row and value t against points of a leaf, from the norm terms of the row
    // (sq: its computed squared norm, norm: |x| from above, rounded_sq: |x'|^2 from above)
    // and of the leaf (the largest), +inf when none exists.
    struct NormTerms { double sq, norm, rounded_sq; };
    auto norm_terms = [&](double sq) { return NormTerms{sq, norm_above(sq), rounded_norm_sq_above(sq)}; };
    const double over_margin = up / (1.0 - kGeomMargin), over_rel = up / (1.0 - rel);
    const double coef_margin = abs_coef * (1.0 + kGeomMargin) * up;
    auto threshold = [&](double t, const NormTerms& x, const NormTerms& y) -> double {
        if (!(t < d_inf())) return d_inf();
        const double L = ((t + abs64) * over_margin + coef_margin * (x.sq + y.sq)) * over_rel * up;
        const double E = (g32 * (x.rounded_sq + y.rounded_sq) * up + under) * up;
        if (!rounded_input) return (L + E) * up;
        const double root = (std::sqrt(L) * up + (u32 * (x.norm + y.norm) + tiny) * up) * up;
        return (root * root * up + E) * up;
    };
    // A binary32 value at least w (the smallest one, or the next above it; +inf above the
    // binary32 range).
    auto float_up = [](double w) -> float {
        if (!(w <= static_cast<double>(FLT_MAX))) return HUGE_VALF;
        float f = static_cast<float>(w);
        if (static_cast<double>(f) < w) {
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof bits);
            bits = f == 0.0f ? 1u : f > 0.0f ? bits + 1u : bits - 1u;
            std::memcpy(&f, &bits, sizeof f);
        }
        return f;
    };
    const KnnTree tree = knn_tree(X, n, d, xx);
    const int64_t n_leaves = static_cast<int64_t>(tree.leaves.size());
    std::vector<NormTerms> leaf_terms(tree.begin.size());
    for (size_t node = 0; node < tree.begin.size(); ++node) leaf_terms[node] = norm_terms(tree.norm_max[node]);
    // The binary32 panel of every leaf (feature-major, width a multiple of kPointGroup)
    // and the binary32 squared norms of its points, built once.
    std::vector<int64_t> panel_at(static_cast<size_t>(n_leaves) + 1, 0), width_of(static_cast<size_t>(n_leaves));
    std::vector<int64_t> leaf_index(tree.begin.size(), -1);
    for (int64_t li = 0; li < n_leaves; ++li) {
        const int32_t ln = tree.leaves[li];
        leaf_index[ln] = li;
        width_of[li] = (tree.end[ln] - tree.begin[ln] + kb::kPointGroup - 1) / kb::kPointGroup * kb::kPointGroup;
        panel_at[li + 1] = panel_at[li] + width_of[li];
    }
    // Features in decreasing order of their variance over every step-th point (ties by
    // index). Early-exit stages of the kernel after 8, 16, 24 and 32 features (below d),
    // only when no binary32 value can overflow: every |x'_f| <= 2^50 and d <= 2^14 keep
    // squared norms and |dot products| below 2^115.
    std::vector<int64_t> feature(static_cast<size_t>(d));
    double coord_max = 0.0;
    {
        const int64_t step = std::max<int64_t>(1, n / 8192);
        std::vector<double> mean(static_cast<size_t>(d), 0.0), var(static_cast<size_t>(d), 0.0);
        int64_t m = 0;
        for (int64_t i = 0; i < n; i += step, ++m)
            for (int64_t f = 0; f < d; ++f) mean[f] += static_cast<double>(X[i * d + f]);
        for (int64_t f = 0; f < d; ++f) mean[f] /= static_cast<double>(m);
        for (int64_t i = 0; i < n; i += step)
            for (int64_t f = 0; f < d; ++f) {
                const double z = static_cast<double>(X[i * d + f]) - mean[f];
                var[f] += z * z;
            }
        for (int64_t f = 0; f < d; ++f) feature[f] = f;
        std::stable_sort(feature.begin(), feature.end(), [&](int64_t a, int64_t b) { return var[a] > var[b]; });
        for (int64_t f = 0; f < d; ++f) coord_max = std::max({coord_max, std::fabs(tree.lo[f]), std::fabs(tree.hi[f])});
    }
    const bool in_range = coord_max <= 0x1p50 && d <= 16384;
    std::vector<int64_t> stage_end;
    if (in_range)
        for (int64_t e = 8; e <= 32 && e < d; e += 8) stage_end.push_back(e);
    const int64_t ns = static_cast<int64_t>(stage_end.size());
    // Binary32 query-to-box bounds (box_rows_f32) for binary32 input in that range (no
    // overflow): the computed sum s of the d squared gaps satisfies
    // exact >= s (1 - gamma_{d+2}(u) 1.01 - 2^-120) - (4 d + 4) 2^-126 (each gap one rounding,
    // its square and the sum fused multiply-adds; underflow, flush-to-zero and subnormal
    // operands read as zero as for E). A row is ruled out for a leaf when s exceeds its
    // threshold, formed from the row's kk-th value as ruled_out needs it (norms: the row's
    // and the largest of all points) with upward margins.
    const bool box32 = std::is_same<T, float>::value && in_range;
    const double box_rel = 1.0 - ((d + 2) * u32 / (1.0 - (d + 2) * u32) * 1.01 + 0x1p-120);
    const double box_abs = (4.0 * static_cast<double>(d) + 4.0) * 0x1p-126;
    auto row_box_threshold = [&](double t, double sq) -> float {
        if (!(t < d_inf())) return HUGE_VALF;
        const double lb = ((t + abs64) * over_margin + coef_margin * (sq + tree.norm_max[0])) * over_rel * over_margin;
        return float_up((lb + box_abs) * up / box_rel * up);
    };
    std::vector<float> panels(static_cast<size_t>(panel_at[n_leaves] * std::max<int64_t>(d, 1)), 0.0f);
    std::vector<float> panel_norms(static_cast<size_t>(panel_at[n_leaves]), 0.0f);
    std::vector<float> stage_norms(static_cast<size_t>(panel_at[n_leaves] * ns), 0.0f);
    // Binary32 coordinates of point i in feature order, its binary32 squared norms after
    // each stage (stride `stride`) and the full one.
    auto load_f32 = [&](int64_t i, float* out, float* partial, int64_t stride) {
        float sq = 0.0f;
        int64_t s = 0;
        for (int64_t f = 0; f < d; ++f) {
            const float x = static_cast<float>(X[i * d + feature[f]]);
            out[f] = x;
            sq = sq + x * x;
            if (s < ns && f + 1 == stage_end[s]) partial[(s++) * stride] = sq;
        }
        return sq;
    };
    tnx_pt::bridge::parallel_for(0, n_leaves, 64, [&](int64_t l0, int64_t l1) {
        std::vector<float> row(static_cast<size_t>(std::max<int64_t>(d, 1)));
        for (int64_t li = l0; li < l1; ++li) {
            const int32_t ln = tree.leaves[li];
            const int64_t pb = tree.begin[ln], nc = tree.end[ln] - pb, width = width_of[li];
            float* panel = panels.data() + panel_at[li] * d;
            for (int64_t p = 0; p < nc; ++p) {
                panel_norms[panel_at[li] + p] =
                    load_f32(tree.perm[pb + p], row.data(), stage_norms.data() + panel_at[li] * ns + p, width);
                for (int64_t f = 0; f < d; ++f) panel[f * width + p] = row[f];
            }
        }
    });
    std::vector<float> leaf_lo32, leaf_hi32;
    if (box32) {
        leaf_lo32.resize(static_cast<size_t>(n_leaves * d));
        leaf_hi32.resize(static_cast<size_t>(n_leaves * d));
        for (int64_t li = 0; li < n_leaves; ++li)
            for (int64_t f = 0; f < d; ++f) {
                leaf_lo32[li * d + f] = static_cast<float>(tree.lo[static_cast<size_t>(tree.leaves[li]) * d + f]);
                leaf_hi32[li * d + f] = static_cast<float>(tree.hi[static_cast<size_t>(tree.leaves[li]) * d + f]);
            }
    }
    const kb::KernelTable& kernels = kb::kernels();
    std::atomic<int64_t> next_leaf{0};
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(tnx_pt::bridge::host_threads(), n_leaves));
    tnx_pt::bridge::parallel_for(0, workers, 1, [&](int64_t w0, int64_t w1) {
        for (int64_t w = w0; w < w1; ++w) {
            std::vector<float> values(static_cast<size_t>(kb::kQueryRows * (kLeafPoints + kb::kPointGroup)));
            std::vector<int32_t> cand(static_cast<size_t>(kb::kQueryRows * (kLeafPoints + kb::kPointGroup)));
            int64_t n_cand[kb::kQueryRows];
            float xnq[kb::kQueryRows], thr[kb::kQueryRows];
            std::vector<float> xqf(static_cast<size_t>(kLeafPoints * std::max<int64_t>(d, 1)));
            std::vector<float> xsf(static_cast<size_t>(kLeafPoints * std::max<int64_t>(ns, 1)));
            std::vector<float> xqt32(box32 ? static_cast<size_t>(kLeafPoints * d) : 0);   // dimension-major
            float row_bound32[kLeafPoints], row_thr32[kLeafPoints];
            float xnf[kLeafPoints];
            NormTerms row_terms[kLeafPoints];
            std::vector<double> xqt(box32 ? 0 : static_cast<size_t>(kLeafPoints * std::max<int64_t>(d, 1)));
            double row_bound[kLeafPoints];
            std::vector<double> v(static_cast<size_t>(kLeafPoints * kk)), sv(k_heap);
            std::vector<int64_t> ix(static_cast<size_t>(kLeafPoints * kk)), si(k_heap), need, seeds;
            std::vector<std::pair<double, int32_t>> heap;   // (bound, node), smallest bound on top
            auto heap_order = [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                return a.first > b.first || (a.first == b.first && a.second > b.second);
            };
            for (int64_t li = next_leaf.fetch_add(1); li < n_leaves; li = next_leaf.fetch_add(1)) {
                // (a stopped host call leaves the leaves that are left, as the query blocks of the scan above: each
                // worker takes leaves until none is left, so without this point a worker of the tree search ran to
                // the end of the search after Ctrl-C)
                if (tnx_traj::stop_point()) return;
                const int32_t qn = tree.leaves[li];
                const int64_t qb = tree.begin[qn], nq = tree.end[qn] - qb;
                const double* qlo = tree.lo.data() + static_cast<size_t>(qn) * d;
                const double* qhi = tree.hi.data() + static_cast<size_t>(qn) * d;
                const double qnorm = tree.norm_max[qn];
                const int64_t nq_pad = (nq + 15) / 16 * 16;
                for (int64_t r = 0; r < nq; ++r) {
                    const int64_t q = tree.perm[qb + r];
                    if (box32) {
                        for (int64_t f = 0; f < d; ++f) xqt32[f * nq_pad + r] = static_cast<float>(X[q * d + f]);
                        row_thr32[r] = HUGE_VALF;
                    } else {
                        for (int64_t f = 0; f < d; ++f) xqt[f * kLeafPoints + r] = static_cast<double>(X[q * d + f]);
                    }
                    xnf[r] = load_f32(q, xqf.data() + r * d, xsf.data() + r * ns, 1);
                    row_terms[r] = norm_terms(xx[q]);
                }
                if (box32) {
                    for (int64_t r = nq; r < nq_pad; ++r)
                        for (int64_t f = 0; f < d; ++f) xqt32[f * nq_pad + r] = xqt32[f * nq_pad];
                } else {
                    for (int64_t r = nq; r < kLeafPoints; ++r)
                        for (int64_t f = 0; f < d; ++f) xqt[f * kLeafPoints + r] = xqt[f * kLeafPoints];
                }
                std::fill(v.begin(), v.begin() + nq * kk, d_inf());
                std::fill(ix.begin(), ix.begin() + nq * kk, LLONG_MAX);
                // The rows in `need` against leaf node ln: binary32 pre-scores, then the exact
                // value of every pair that the binary32 bound does not rule out.
                auto evaluate = [&](int32_t ln) {
                    const int64_t pb = tree.begin[ln], nc = tree.end[ln] - pb;
                    const int64_t lp = leaf_index[ln];
                    const int64_t width = width_of[lp];
                    const NormTerms& yn = leaf_terms[ln];
                    const int64_t count = static_cast<int64_t>(need.size());
                    for (int64_t g = 0; g < count; g += kb::kQueryRows) {
                        const int64_t rows = std::min<int64_t>(kb::kQueryRows, count - g);
                        kb::PrescoreArgs args{};
                        for (int64_t r = 0; r < kb::kQueryRows; ++r) {
                            const int64_t row = need[g + (r < rows ? r : 0)];
                            args.xq[r] = xqf.data() + row * d;
                            args.xs[r] = xsf.data() + row * ns;
                            xnq[r] = xnf[row];
                            thr[r] = float_up(threshold(v[row * kk + kk - 1], row_terms[row], yn));
                        }
                        args.d = d;
                        args.xn = xnq;
                        args.panel = panels.data() + panel_at[lp] * d;
                        args.yn = panel_norms.data() + panel_at[lp];
                        args.width = width;
                        args.count = nc;
                        args.thr = thr;
                        args.out = values.data();
                        args.cand = cand.data();
                        args.n_cand = n_cand;
                        args.n_stages = ns;
                        args.stage_end = stage_end.data();
                        args.ys = stage_norms.data() + panel_at[lp] * ns;
                        kernels.prescore_f32(args);
                        for (int64_t r = 0; r < rows; ++r) {
                            const int64_t row = need[g + r];
                            const int64_t q = tree.perm[qb + row];
                            const float* a = values.data() + r * width;
                            const int32_t* cr = cand.data() + r * width;
                            const int64_t nr = n_cand[r];
                            double* vr = v.data() + row * kk;
                            int64_t* ir = ix.data() + row * kk;
                            auto score = [&](int64_t p) {
                                const int64_t c = tree.perm[pb + p];
                                const double val = pair_value_sk(metric, X + q * d, X + c * d, d, xx[q], xx[c], q, c,
                                                                 layout);
                                if (val <= vr[kk - 1]) knn_insert(vr, ir, kk, val, c);
                            };
                            int64_t first = 0;
                            float A = thr[r];   // t has not changed since the kernel
                            if (!(vr[kk - 1] < d_inf())) {
                                // Seed: the kk candidates of smallest pre-score (a NaN last), scored
                                // first; every candidate is then checked against the new t.
                                seeds.assign(cr, cr + nr);
                                const int64_t m = std::min<int64_t>(kk, nr);
                                auto by_score = [&](int64_t i, int64_t j) {
                                    const float ai = a[i] == a[i] ? a[i] : HUGE_VALF;
                                    const float aj = a[j] == a[j] ? a[j] : HUGE_VALF;
                                    return ai < aj || (ai == aj && i < j);
                                };
                                std::partial_sort(seeds.begin(), seeds.begin() + m, seeds.end(), by_score);
                                for (int64_t s2 = 0; s2 < m; ++s2) score(seeds[s2]);
                                std::sort(seeds.begin(), seeds.begin() + m);
                                first = m;
                                A = float_up(threshold(vr[kk - 1], row_terms[row], yn));
                            }
                            for (int64_t e = 0; e < nr; ++e) {
                                const int64_t p = cr[e];
                                if (first > 0 && std::binary_search(seeds.begin(), seeds.begin() + first, p)) continue;
                                if (a[p] > A && a[p] <= FLT_MAX) continue;
                                const double before = vr[kk - 1];
                                score(p);
                                if (vr[kk - 1] != before) A = float_up(threshold(vr[kk - 1], row_terms[row], yn));
                            }
                        }
                    }
                };
                // Best-first visit of the nodes by their bound for the query box.
                heap.clear();
                heap.push_back({0.0, 0});
                while (!heap.empty()) {
                    std::pop_heap(heap.begin(), heap.end(), heap_order);
                    const double bound = heap.back().first;
                    const int32_t node = heap.back().second;
                    heap.pop_back();
                    double t_max = 0.0;
                    for (int64_t r = 0; r < nq; ++r) t_max = std::max(t_max, v[r * kk + kk - 1]);
                    // Every node left has at least this bound (a parent's bound does not
                    // exceed its children's): none can give a value at most t_max.
                    if (ruled_out(bound, t_max, qnorm, tree.norm_max[0])) break;
                    if (ruled_out(bound, t_max, qnorm, tree.norm_max[node])) continue;
                    if (tree.left[node] >= 0) {
                        for (const int32_t child : {tree.left[node], tree.right[node]}) {
                            const double* lo = tree.lo.data() + static_cast<size_t>(child) * d;
                            const double* hi = tree.hi.data() + static_cast<size_t>(child) * d;
                            heap.push_back(
                                {std::max(bound, kernels.box_box(d, lo, hi, qlo, qhi) * (1.0 - kGeomMargin)), child});
                            std::push_heap(heap.begin(), heap.end(), heap_order);
                        }
                        continue;
                    }
                    // Query-to-box bounds of all rows of the leaf at once (rows in the lanes).
                    need.clear();
                    if (box32) {
                        const int64_t lp = leaf_index[node];
                        kernels.box_rows_f32(d, nq_pad, xqt32.data(), leaf_lo32.data() + lp * d,
                                             leaf_hi32.data() + lp * d, row_bound32);
                        for (int64_t r = 0; r < nq; ++r)
                            if (!(row_bound32[r] > row_thr32[r])) need.push_back(r);
                    } else {
                        const double* lo = tree.lo.data() + static_cast<size_t>(node) * d;
                        const double* hi = tree.hi.data() + static_cast<size_t>(node) * d;
                        kernels.box_rows(d, kLeafPoints, xqt.data(), lo, hi, row_bound);
                        for (int64_t r = 0; r < nq; ++r) {
                            const double t = v[r * kk + kk - 1];
                            if (t < d_inf() && ruled_out(row_bound[r] * (1.0 - kGeomMargin), t, xx[tree.perm[qb + r]],
                                                         tree.norm_max[node]))
                                continue;
                            need.push_back(r);
                        }
                    }
                    if (!need.empty()) {
                        evaluate(node);
                        if (box32)
                            for (const int64_t r : need)
                                row_thr32[r] = row_box_threshold(v[r * kk + kk - 1], xx[tree.perm[qb + r]]);
                    }
                }
                for (int64_t r = 0; r < nq; ++r)
                    knn_cpu_finish_row(X, n, d, tree.perm[qb + r], kk, opt, v.data() + r * kk, ix.data() + r * kk,
                                       sv.data(), si.data(), &o);
            }
        }
    });
    return knn_cpu_result(n, &o);
}

}  // namespace

KnnResult knn_cpu(const torch::Tensor& X, const KnnOptions& opt) {
    TORCH_CHECK(X.device().is_cpu() && X.dim() == 2, "X must be a 2-D CPU tensor");
    TORCH_CHECK_VALUE(X.size(0) > 0 && X.size(0) <= INT_MAX && X.size(1) > 0,
                      "kNN input must have between 1 and INT_MAX rows and at least one column");
    TORCH_CHECK_VALUE(torch::isfinite(X).all().item<bool>(),
                      "kNN input must contain only finite values");
    torch::Tensor Xc = X.contiguous();
    const int request = knn_search_request();
    const bool certified = request == 2 || (request == 0 && Xc.size(0) >= kCertifiedMinimum);
    if (Xc.scalar_type() == torch::kFloat64)
        return certified ? knn_cpu_certified_impl<double>(Xc, opt) : knn_cpu_impl<double>(Xc, opt);
    TORCH_CHECK(Xc.scalar_type() == torch::kFloat32, "X must be float32 or float64");
    return certified ? knn_cpu_certified_impl<float>(Xc, opt) : knn_cpu_impl<float>(Xc, opt);
}

KnnResult knn_cpu_rowwise(const torch::Tensor& X, const KnnOptions& opt) {
    TORCH_CHECK(X.device().is_cpu() && X.dim() == 2, "X must be a 2-D CPU tensor");
    TORCH_CHECK_VALUE(torch::isfinite(X).all().item<bool>(),
                      "kNN input must contain only finite values");
    torch::Tensor Xc = X.contiguous();
    if (Xc.scalar_type() == torch::kFloat64) return knn_cpu_rowwise_impl<double>(Xc, opt);
    TORCH_CHECK(Xc.scalar_type() == torch::kFloat32, "X must be float32 or float64");
    return knn_cpu_rowwise_impl<float>(Xc, opt);
}

torch::Tensor row_norms_cpu(const torch::Tensor& X, int64_t ddot_kernel) {
    torch::Tensor Xc = X.contiguous();
    const int64_t n = Xc.size(0), d = Xc.size(1);
    torch::Tensor xx = torch::empty({n}, torch::kFloat64);
    double* o = xx.data_ptr<double>();
    if (Xc.scalar_type() == torch::kFloat64) {
        const double* p = Xc.data_ptr<double>();
        for (int64_t i = 0; i < n; ++i)
            o[i] = row_dot(p + i * d, d, ddot_kernel);
    } else {
        const float* p = Xc.data_ptr<float>();
        for (int64_t i = 0; i < n; ++i)
            o[i] = row_dot(p + i * d, d, ddot_kernel);
    }
    return xx;
}

// guround, chunk, equalizing_chunk, divide_work and numba_schedule_2d port the
// static schedule of numba/np/ufunc/gufunc_scheduler.cpp (numba 0.68.0,
// Copyright (c) 2017 Intel Corporation, BSD-2-Clause; numba is Copyright (c)
// 2012, Anaconda, Inc., BSD-2-Clause). License texts: THIRD_PARTY_NOTICES and
// third_party/numba/.
namespace {

double guround(double number) { return number < 0.0 ? std::ceil(number - 0.5) : std::floor(number + 0.5); }

struct ChunkInfo {
    int64_t a, b, c;
};

ChunkInfo chunk(int64_t rs, int64_t re, int64_t divisions) {
    const int64_t total = (re - rs) + 1;
    if (divisions == 1) return {rs, re, re + 1};
    const int64_t len = total / divisions;
    const int64_t res_end = rs + len - 1;
    return {rs, res_end, res_end + 1};
}

ChunkInfo equalizing_chunk(int64_t rs, int64_t re, int64_t divisions, float thread_percent) {
    const int64_t total = (re - rs) + 1;
    if (divisions == 1) return {rs, re, re + 1};
    const int64_t len = static_cast<int64_t>(static_cast<float>(total) * thread_percent);
    const int64_t res_end = rs + len - 1;
    return {rs, res_end, res_end + 1};
}

struct DimLength {
    int64_t dim, length;
};

// divide_work of numba/np/ufunc/gufunc_scheduler.cpp (BSD-2-Clause)
void divide_work(const int64_t* full_start, const int64_t* full_end, std::vector<int64_t>& assign,
                 std::vector<std::array<int64_t, 3>>& build, int64_t start_thread, int64_t end_thread,
                 const std::vector<DimLength>& dims, size_t index) {
    int64_t num_threads = (end_thread - start_thread) + 1;
    if (num_threads == 1) {
        if (build.size() == dims.size()) {
            std::vector<std::array<int64_t, 3>> b(build);
            std::sort(b.begin(), b.end(), [](const auto& x, const auto& y) { return x[0] < y[0]; });
            for (size_t d = 0; d < b.size(); ++d) {
                assign[start_thread * 4 + 2 * d] = b[d][1];
                assign[start_thread * 4 + 2 * d + 1] = b[d][2];
            }
        } else {
            std::vector<std::array<int64_t, 3>> nb(build.begin(), build.begin() + index);
            nb.push_back({dims[index].dim, full_start[dims[index].dim], full_end[dims[index].dim]});
            divide_work(full_start, full_end, assign, nb, start_thread, end_thread, dims, index + 1);
        }
        return;
    }
    int64_t total_len = 0;
    for (size_t i = index; i < dims.size(); ++i) total_len += dims[i].length > 1 ? dims[i].length : 0;
    int64_t divisions;
    if (total_len == 0) {
        divisions = num_threads;
    } else {
        divisions = static_cast<int64_t>(
            guround(static_cast<float>(num_threads) *
                    (static_cast<float>(dims[index].length) / static_cast<float>(total_len))));
        if (divisions < 1) divisions = 1;
    }
    int64_t chunkstart = full_start[dims[index].dim];
    const int64_t chunkend = full_end[dims[index].dim];
    int64_t threadstart = start_thread;
    const int64_t threadend = end_thread;
    for (int64_t i = 0; i < divisions; ++i) {
        const ChunkInfo ct = chunk(threadstart, threadend, divisions - i);
        const int64_t used = 1 + (ct.b - ct.a);
        const ChunkInfo ci = equalizing_chunk(chunkstart, chunkend, divisions - i,
                                              static_cast<float>(used) / static_cast<float>(num_threads));
        num_threads -= used;
        chunkstart = ci.c;
        threadstart = ct.c;
        std::vector<std::array<int64_t, 3>> nb(build.begin(), build.begin() + index);
        nb.push_back({dims[index].dim, ci.a, ci.b});
        divide_work(full_start, full_end, assign, nb, ct.a, ct.b, dims, index + 1);
    }
}

}  // namespace

// Largest worker count of a schedule: the number of thread identifiers of a 64-bit Linux
// system (the upper limit of kernel.pid_max, 2^22), so no run to reproduce had more workers.
// The schedule holds four entries for each worker, 128 MiB at this count.
constexpr int64_t kMaxScheduleWorkers = int64_t(1) << 22;

std::vector<int64_t> numba_schedule_2d(int64_t rows, int64_t cols, int64_t n_threads) {
    // Zero or negative workers would index an empty schedule.
    TORCH_CHECK_VALUE(n_threads >= 1, "n_threads must be a positive integer, got ", n_threads);
    if (n_threads > kMaxScheduleWorkers)
        throw pybind11::value_error(
            "n_threads must be at most " + std::to_string(kMaxScheduleWorkers) +
            " (the largest number of threads of a 64-bit Linux system), got " + std::to_string(n_threads));
    const int64_t full_start[2] = {0, 0};
    const int64_t full_end[2] = {rows - 1, cols - 1};
    std::vector<int64_t> assign(4 * n_threads);
    for (int64_t t = 0; t < n_threads; ++t) {   // RangeActual(1, 0): no work
        assign[4 * t + 0] = 1;
        assign[4 * t + 1] = 0;
        assign[4 * t + 2] = 1;
        assign[4 * t + 3] = 0;
    }
    std::vector<DimLength> dims = {{0, rows}, {1, cols}};
    std::sort(dims.begin(), dims.end(), [](const DimLength& a, const DimLength& b) { return a.length > b.length; });
    std::vector<std::array<int64_t, 3>> build;
    divide_work(full_start, full_end, assign, build, 0, n_threads - 1, dims, 0);
    return assign;
}

// np.mean of a 2-D float32 array inside a numba function compiled with
// parallel=True: each worker sums its block in float32 (rows, then columns),
// the partial sums are added in worker order, and the float32 total is
// divided by the size in float64.
double numba_parallel_mean(const float* a, int64_t rows, int64_t cols, int64_t n_threads) {
    const std::vector<int64_t> sched = numba_schedule_2d(rows, cols, n_threads);
    float c = 0.0f;
    for (int64_t t = 0; t < n_threads; ++t) {
        float part = 0.0f;
        for (int64_t i = sched[4 * t + 0]; i <= sched[4 * t + 1]; ++i)
            for (int64_t j = sched[4 * t + 2]; j <= sched[4 * t + 3]; ++j) part = f_add(part, a[i * cols + j]);
        c = f_add(c, part);
    }
    return d_div(static_cast<double>(c), static_cast<double>(rows * cols));
}

std::tuple<torch::Tensor, torch::Tensor>
smooth_knn_cpu(const torch::Tensor& dist, double target, int64_t n_iter, double local_connectivity,
               bool fused_exp, int64_t numba_threads) {
    torch::Tensor dc = dist.to(torch::kFloat32).contiguous();
    const int64_t n = dc.size(0), k = dc.size(1);
    const float* dp = dc.data_ptr<float>();
    const double mean_all = numba_parallel_mean(dp, n, k, numba_threads);
    torch::Tensor sigma = torch::empty({n}, torch::kFloat32);
    torch::Tensor rho = torch::empty({n}, torch::kFloat32);
    float* sp = sigma.data_ptr<float>();
    float* rp = rho.data_ptr<float>();
    // Rows are split over threads only above at::internal::GRAIN_SIZE distances in all, as an
    // elementwise operation of the tensor library is, so a smaller call starts no thread pool. Each
    // row is computed by one thread, so the split does not change the results.
    const int64_t row_grain =
        std::max<int64_t>(256, (at::internal::GRAIN_SIZE + k - 1) / std::max<int64_t>(k, 1));
    tnx_pt::bridge::parallel_for(0, n, row_grain, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i)
            smooth_knn_row(dp + i * k, k, target, static_cast<int>(n_iter), local_connectivity, mean_all,
                           fused_exp, sp + i, rp + i);
    });
    return {sigma, rho};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fuzzy_graph_cpu(const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& sigma,
                const torch::Tensor& rho, double mix_ratio, bool fused_exp) {
    torch::Tensor ic = idx.to(torch::kInt64).contiguous();
    torch::Tensor dc = dist.to(torch::kFloat32).contiguous();
    torch::Tensor sc = sigma.contiguous(), rc = rho.contiguous();
    const int64_t n = dc.size(0), k = dc.size(1);
    const int64_t* ip = ic.data_ptr<int64_t>();
    const float* dp = dc.data_ptr<float>();
    const float* sp = sc.data_ptr<float>();
    const float* rp = rc.data_ptr<float>();
    std::vector<float> val(n * k);
    // Split only above at::internal::GRAIN_SIZE values, as an elementwise operation of the tensor
    // library is (each value is computed alone, so the split does not change the results).
    tnx_pt::bridge::parallel_for(0, n * k, std::max<int64_t>(4096, at::internal::GRAIN_SIZE),
                                 [&](int64_t b, int64_t e) {
        for (int64_t q = b; q < e; ++q) {
            const int64_t i = q / k;
            val[q] = membership(dp[q], rp[i], sp[i], ip[q] == i, fused_exp);
        }
    });
    const float mix = static_cast<float>(mix_ratio);
    const float mix_c = static_cast<float>(1.0 - mix_ratio);
    std::vector<std::pair<int64_t, float>> ent;
    ent.reserve(2 * n * k);
    for (int64_t q = 0; q < n * k; ++q) {
        const float a = val[q];
        if (a == 0.0f) continue;
        const int64_t i = q / k, j = ip[q];
        float b = 0.0f;
        for (int64_t s = 0; s < k; ++s)
            if (ip[j * k + s] == i) {
                b = val[j * k + s];
                break;
            }
        float v;
        if (b != 0.0f) {
            const float p = f_mul(a, b);
            v = f_add(f_mul(mix, f_sub(f_add(a, b), p)), f_mul(mix_c, p));
        } else {
            v = f_mul(mix, a);
        }
        if (v == 0.0f) continue;
        ent.emplace_back(i * n + j, v);
        if (b == 0.0f) ent.emplace_back(j * n + i, v);
    }
    std::sort(ent.begin(), ent.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    const int64_t nnz = static_cast<int64_t>(ent.size());
    torch::Tensor indptr = torch::zeros({n + 1}, torch::kInt64);
    torch::Tensor indices = torch::empty({nnz}, torch::kInt64);
    torch::Tensor data = torch::empty({nnz}, torch::kFloat32);
    int64_t* pp = indptr.data_ptr<int64_t>();
    int64_t* xp = indices.data_ptr<int64_t>();
    float* vp = data.data_ptr<float>();
    for (int64_t e = 0; e < nnz; ++e) {
        const int64_t r = ent[e].first / n;
        xp[e] = ent[e].first - r * n;
        vp[e] = ent[e].second;
        pp[r + 1] += 1;
    }
    for (int64_t r = 0; r < n; ++r) pp[r + 1] += pp[r];
    return {indptr, indices, data};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
transitions_sym_cpu(const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data) {
    torch::Tensor ipt = indptr.to(torch::kInt64).contiguous();
    torch::Tensor ixt = indices.to(torch::kInt64).contiguous();
    torch::Tensor dt = data.to(torch::kFloat32).contiguous();
    const int64_t n = ipt.numel() - 1;
    const int64_t* ip = ipt.data_ptr<int64_t>();
    const int64_t* ix = ixt.data_ptr<int64_t>();
    const float* c = dt.data_ptr<float>();
    std::vector<float> dinv(n), zinv(n);
    for (int64_t j = 0; j < n; ++j) {
        float s = 0.0f;
        for (int64_t e = ip[j]; e < ip[j + 1]; ++e) s = f_add(s, c[e]);
        dinv[j] = f_div(1.0f, s);
    }
    for (int64_t j = 0; j < n; ++j) {
        float s = 0.0f;
        for (int64_t e = ip[j]; e < ip[j + 1]; ++e) s = f_add(s, f_mul(f_mul(dinv[ix[e]], c[e]), dinv[j]));
        zinv[j] = f_div(1.0f, f_sqrt(s));
    }
    std::vector<int64_t> optr(n + 1, 0), oind;
    std::vector<float> oval;
    oind.reserve(ip[n]);
    oval.reserve(ip[n]);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t e = ip[i]; e < ip[i + 1]; ++e) {
            const int64_t j = ix[e];
            const float cn = f_mul(f_mul(dinv[i], c[e]), dinv[j]);
            const float t = f_mul(f_mul(zinv[i], cn), zinv[j]);
            if (t == 0.0f) continue;   // scipy drops products that underflow
            oind.push_back(j);
            oval.push_back(t);
        }
        optr[i + 1] = static_cast<int64_t>(oind.size());
    }
    torch::Tensor o_ptr = torch::from_blob(optr.data(), {n + 1}, torch::kInt64).clone();
    torch::Tensor o_ind = torch::from_blob(oind.data(), {static_cast<int64_t>(oind.size())}, torch::kInt64).clone();
    torch::Tensor o_val = torch::from_blob(oval.data(), {static_cast<int64_t>(oval.size())}, torch::kFloat32).clone();
    return {o_ptr, o_ind, o_val};
}

namespace {
template <typename T>
void csr_matvec_rows(const int64_t* ip, const int64_t* ix, const T* c, const double* xp, double* yp, int64_t n) {
    tnx_pt::bridge::parallel_for(0, n, 2048, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            double s = 0.0;
            for (int64_t q = ip[i]; q < ip[i + 1]; ++q) s = d_add(s, d_mul(static_cast<double>(c[q]), xp[ix[q]]));
            yp[i] = s;
        }
    });
}
}  // namespace

torch::Tensor csr_matvec_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                             const torch::Tensor& data, const torch::Tensor& x) {
    const int64_t n = indptr.numel() - 1;
    torch::Tensor xc = x.to(torch::kFloat64).contiguous();
    torch::Tensor y = torch::empty({n}, torch::kFloat64);
    const int64_t* ip = indptr.data_ptr<int64_t>();
    const int64_t* ix = indices.data_ptr<int64_t>();
    if (data.scalar_type() == torch::kFloat64)
        csr_matvec_rows(ip, ix, data.data_ptr<double>(), xc.data_ptr<double>(), y.data_ptr<double>(), n);
    else
        csr_matvec_rows(ip, ix, data.data_ptr<float>(), xc.data_ptr<double>(), y.data_ptr<double>(), n);
    return y;
}

torch::Tensor eigen_residual_norms_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                                       const torch::Tensor& data, const torch::Tensor& evals,
                                       const torch::Tensor& evecs) {
    const int64_t n = indptr.numel() - 1;
    const int64_t columns = evecs.size(1);
    torch::Tensor values = evals.contiguous();
    torch::Tensor vectors = evecs.contiguous();
    torch::Tensor out = torch::empty({columns}, torch::kFloat64);
    const int64_t* ip = indptr.data_ptr<int64_t>();
    const int64_t* ix = indices.data_ptr<int64_t>();
    const float* c = data.data_ptr<float>();
    const float* v = vectors.data_ptr<float>();
    const float* w = values.data_ptr<float>();
    double* o = out.data_ptr<double>();
    // One column on one thread, in the order of the GPU kernel. A matrix with at most as many
    // stored values as the grain of the tensor library runs on the calling thread.
    const int64_t grain = data.numel() > at::internal::GRAIN_SIZE ? 1 : columns;
    tnx_pt::bridge::parallel_for(0, columns, grain, [&](int64_t begin, int64_t end) {
        std::vector<double> lanes(kResidualLanes);
        for (int64_t col = begin; col < end; ++col) {
            const double value = static_cast<double>(w[col]);
            for (int64_t l = 0; l < kResidualLanes; ++l)
                lanes[l] = eigen_residual_lane(ip, ix, c, v, n, columns, value, col, l);
            for (int64_t half = kResidualLanes / 2; half >= 1; half /= 2)
                for (int64_t l = 0; l < half; ++l) lanes[l] = d_add(lanes[l], lanes[l + half]);
            o[col] = d_sqrt(lanes[0]);
        }
    });
    return out;
}

torch::Tensor components_cpu(const torch::Tensor& indptr, const torch::Tensor& indices) {
    torch::Tensor ipt = indptr.to(torch::kInt64).contiguous();
    torch::Tensor ixt = indices.to(torch::kInt64).contiguous();
    const int64_t n = ipt.numel() - 1;
    const int64_t* ip = ipt.data_ptr<int64_t>();
    const int64_t* ix = ixt.data_ptr<int64_t>();
    std::vector<int64_t> parent(n);
    std::iota(parent.begin(), parent.end(), int64_t(0));
    auto find = [&](int64_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (int64_t i = 0; i < n; ++i)
        for (int64_t e = ip[i]; e < ip[i + 1]; ++e) {
            int64_t a = find(i), b = find(ix[e]);
            if (a == b) continue;
            if (a < b) parent[b] = a;
            else parent[a] = b;
        }
    torch::Tensor labels = torch::empty({n}, torch::kInt64);
    int64_t* lp = labels.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) lp[i] = find(i);
    return labels;
}

torch::Tensor dpt_cpu(const torch::Tensor& evals, const torch::Tensor& evecs, int64_t root,
                      const torch::Tensor& labels) {
    torch::Tensor ev = evals.to(torch::kFloat32).contiguous();
    torch::Tensor B = evecs.to(torch::kFloat32).contiguous();
    torch::Tensor lab = labels.to(torch::kInt64).contiguous();
    const int64_t n = B.size(0), nc = B.size(1);
    const float* e = ev.data_ptr<float>();
    const float* b = B.data_ptr<float>();
    const bool masked = lab.numel() > 0;
    const int64_t* l = masked ? lab.data_ptr<int64_t>() : nullptr;
    torch::Tensor row = torch::empty({n}, torch::kFloat32);
    float* r = row.data_ptr<float>();
    const float thr = 0.9994f;
    for (int64_t i = 0; i < n; ++i) {
        if (masked && l[i] != l[root]) {
            r[i] = f_inf();
            continue;
        }
        float s1 = 0.0f, s2 = 0.0f;
        bool any1 = false, any2 = false;
        for (int64_t j = 0; j < nc; ++j) {
            if (!(e[j] < thr)) continue;
            const float c = f_div(e[j], f_sub(1.0f, e[j]));
            const float t = f_mul(c, f_sub(b[root * nc + j], b[i * nc + j]));
            const float t2 = f_mul(t, t);
            s1 = any1 ? f_add(s1, t2) : t2;
            any1 = true;
        }
        for (int64_t j = 0; j < nc; ++j) {
            if (e[j] < thr) continue;
            const float t = f_sub(b[root * nc + j], b[i * nc + j]);
            const float t2 = f_mul(t, t);
            s2 = any2 ? f_add(s2, t2) : t2;
            any2 = true;
        }
        r[i] = f_sqrt(any1 && any2 ? f_add(s1, s2) : (any1 ? s1 : s2));
    }
    float mx = -f_inf();
    for (int64_t i = 0; i < n; ++i)
        if (r[i] < f_inf() && r[i] > mx) mx = r[i];
    for (int64_t i = 0; i < n; ++i) r[i] = f_div(r[i], mx);
    return row;
}

torch::Tensor expf_cpu(const torch::Tensor& x, bool fused) {
    torch::Tensor xc = x.to(torch::kFloat32).contiguous();
    torch::Tensor y = torch::empty_like(xc);
    const float* xp = xc.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    tnx_pt::bridge::parallel_for(0, xc.numel(), 65536, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) yp[i] = exp_f32(xp[i], fused);
    });
    return y;
}

torch::Tensor exp_cpu(const torch::Tensor& x, bool fused) {
    torch::Tensor xc = x.to(torch::kFloat64).contiguous();
    torch::Tensor y = torch::empty_like(xc);
    const double* xp = xc.data_ptr<double>();
    double* yp = y.data_ptr<double>();
    tnx_pt::bridge::parallel_for(0, xc.numel(), 65536, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) yp[i] = exp_f64(xp[i], fused);
    });
    return y;
}

// Whether a representation contains a nonfinite value, and whether any row
// differs from the first (used to reject constant embeddings).
std::pair<bool, bool> validate_representation_cpu(const torch::Tensor& x) {
    torch::Tensor xc = x.to(torch::kCPU).contiguous();
    const int64_t count = xc.numel(), dimensions = xc.size(1);
    bool any_nonfinite = false, any_difference = false;
    if (xc.scalar_type() == torch::kFloat32) {
        const float* values = xc.data_ptr<float>();
        for (int64_t offset = 0; offset < count; ++offset) {
            any_nonfinite = any_nonfinite || !std::isfinite(values[offset]);
            if (offset >= dimensions)
                any_difference = any_difference ||
                    values[offset] != values[offset % dimensions];
        }
    } else {
        const double* values = xc.data_ptr<double>();
        for (int64_t offset = 0; offset < count; ++offset) {
            any_nonfinite = any_nonfinite || !std::isfinite(values[offset]);
            if (offset >= dimensions)
                any_difference = any_difference ||
                    values[offset] != values[offset % dimensions];
        }
    }
    return {any_nonfinite, any_difference};
}

double npy_sum_cpu(const torch::Tensor& x) {
    torch::Tensor xc = x.to(torch::kCPU, torch::kFloat64).contiguous();
    return npy_pairwise_sum(xc.data_ptr<double>(), xc.numel(), 1);
}

// ---------------------------------------------------------------------------
// small host steps on vectors (NumPy, SciPy and scikit-learn semantics)
// ---------------------------------------------------------------------------

namespace {

std::vector<double> to_vec(const torch::Tensor& t) {
    torch::Tensor c = t.to(torch::kCPU, torch::kFloat64).contiguous();
    return std::vector<double>(c.data_ptr<double>(), c.data_ptr<double>() + c.numel());
}

}  // namespace

// Profile 6 is a separately verified PyTorch CPU dot for Accelerate-based NumPy.
// This diagnostic never changes the default production reduction.
static double profile_dot(const std::vector<double>& x, const std::vector<double>& y,
                          int64_t kernel, int64_t n_threads, bool quick_divide) {
    TORCH_CHECK(x.size() == y.size(), "dot product requires equal lengths");
    const int64_t n = static_cast<int64_t>(x.size());
#if defined(__APPLE__)
    if (kernel == 6) {
        if (!n) return 0.;
        auto view = [n](const std::vector<double>& v) {
            return torch::from_blob(const_cast<double*>(v.data()), {n}, torch::kFloat64);
        };
        return at::dot(view(x), view(y)).item<double>();
    }
#endif
    return openblas_ddot(x.data(), y.data(), n, static_cast<int>(kernel & 1),
                         static_cast<int>(n_threads), quick_divide, static_cast<int>(kernel >> 1));
}

// The Pearson correlation of x and y as the BLAS dot product (OpenBLAS DDOT of the BLAS profile) of the centered
// vectors, each divided by its norm; the norm is taken with the scaling of scipy.stats.pearsonr (the largest absolute
// deviation times the norm of the deviations divided by it). NaN for a constant vector; clipped to [-1, 1]. SciPy
// 1.18.1 takes the final dot product with vecdot, so its statistic can differ from this one in the last bits.
double pearson_normalized_dot(const torch::Tensor& x, const torch::Tensor& y, int64_t kernel, int64_t n_threads,
                              bool quick_divide) {
    const std::vector<double> a = to_vec(x), b = to_vec(y);
    const int64_t n = static_cast<int64_t>(a.size());
    TORCH_CHECK(a.size() == b.size(), "Pearson correlation requires equal lengths");
    bool const_a = true, const_b = true;
    for (int64_t i = 1; i < n; ++i) {
        const_a = const_a && a[i] == a[0];
        const_b = const_b && b[i] == b[0];
    }
    if (const_a || const_b) return std::numeric_limits<double>::quiet_NaN();
    auto centered = [&](const std::vector<double>& v, std::vector<double>& out) {
        const double mean = d_div(npy_pairwise_sum(v.data(), n, 1), static_cast<double>(n));
        out.resize(n);
        double mx = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            out[i] = d_sub(v[i], mean);
            const double av = std::fabs(out[i]);
            if (av > mx || av != av) mx = av;
        }
        std::vector<double> sq(n);
        for (int64_t i = 0; i < n; ++i) {
            const double t = d_div(out[i], mx);
            sq[i] = d_mul(t, t);
        }
        const double norm = d_mul(mx, d_sqrt(npy_pairwise_sum(sq.data(), n, 1)));
        for (int64_t i = 0; i < n; ++i) out[i] = d_div(out[i], norm);
    };
    std::vector<double> xa, yb;
    centered(a, xa);
    centered(b, yb);
    double r = d_add(0.0, profile_dot(xa, yb, kernel, n_threads, quick_divide));
    if (r > 1.0) r = 1.0;
    if (r < -1.0) r = -1.0;
    return r;
}

// Neighbors.compute_eigen of Scanpy after eigsh: float32, decreasing order
std::tuple<torch::Tensor, torch::Tensor> scanpy_eigpost(const torch::Tensor& evals, const torch::Tensor& evecs) {
    torch::Tensor ec = evals.to(torch::kCPU, torch::kFloat64).contiguous();
    torch::Tensor vc = evecs.to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t n = vc.size(0), k = vc.size(1);
    torch::Tensor ev = torch::empty({k}, torch::kFloat32), vv = torch::empty({n, k}, torch::kFloat32);
    const double* ep = ec.data_ptr<double>();
    const double* vp = vc.data_ptr<double>();
    float* eo = ev.data_ptr<float>();
    float* vo = vv.data_ptr<float>();
    for (int64_t c = 0; c < k; ++c) eo[c] = d2f(ep[k - 1 - c]);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t c = 0; c < k; ++c) vo[i * k + c] = d2f(vp[i * k + k - 1 - c]);
    return {ev, vv};
}

double blas_ddot(const torch::Tensor& x, const torch::Tensor& y, int64_t kernel, int64_t n_threads,
                 bool quick_divide) {
    const std::vector<double> a = to_vec(x), b = to_vec(y);
    return profile_dot(a, b, kernel, n_threads, quick_divide);
}

std::tuple<torch::Tensor, torch::Tensor> scanpy_post_cpu(const torch::Tensor& idx, const torch::Tensor& dist,
                                                         const torch::Tensor& d2, bool is_f32, bool zero_self) {
    torch::Tensor ic = idx.contiguous(), dc = dist.contiguous().clone(), qc = d2.contiguous();
    const int64_t n = ic.size(0), k = ic.size(1);
    torch::Tensor d64 = torch::empty({n, k}, torch::kFloat64);
    const int64_t* ip = ic.data_ptr<int64_t>();
    float* dp = dc.data_ptr<float>();
    const double* qp = qc.data_ptr<double>();
    double* op = d64.data_ptr<double>();
    tnx_pt::bridge::parallel_for(0, n * k, 4096, [&](int64_t b, int64_t e) {
        for (int64_t q = b; q < e; ++q) {
            const bool self = zero_self && ip[q] == q / k;
            op[q] = self ? 0.0 : (is_f32 ? static_cast<double>(dp[q]) : d_sqrt(qp[q]));
            if (self) dp[q] = 0.0f;
        }
    });
    return {dc, d64};
}

torch::Tensor dsqrt_cpu(const torch::Tensor& x) {
    torch::Tensor xc = x.to(torch::kFloat64).contiguous();
    torch::Tensor y = torch::empty_like(xc);
    const double* xp = xc.data_ptr<double>();
    double* yp = y.data_ptr<double>();
    tnx_pt::bridge::parallel_for(0, xc.numel(), 65536, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) yp[i] = d_sqrt(xp[i]);
    });
    return y;
}

}  // namespace tnx_pt

// ---------------------------------------------------------------------------
// Python bindings
// ---------------------------------------------------------------------------

namespace {

using namespace tnx_pt;

#if defined(TENEX_WITH_CUDA)
constexpr bool kWithCuda = true;
#define TNX_DISPATCH(cond, fcpu, fcuda, ...) ((cond) ? fcuda(__VA_ARGS__) : fcpu(__VA_ARGS__))
#else
constexpr bool kWithCuda = false;
void no_cuda() { TORCH_CHECK(false, "tenex.pseudotime was built without CUDA"); }
#define TNX_DISPATCH(cond, fcpu, fcuda, ...) ((cond) ? (no_cuda(), fcpu(__VA_ARGS__)) : fcpu(__VA_ARGS__))
#endif

// Argument checks of the stage bindings. A stage reads memory at the positions that its
// index tensors name, so a binding checks the shapes and the index values before the stage
// runs. The value checks are tensor reductions on the device of the input. The pipelines
// build these arrays themselves and call the stages directly, without these checks.
namespace stage_arguments {

void require(bool condition, const char* text) {
    if (!condition) throw pybind11::value_error(text);
}

// Every value lies in [0, count).
bool within(const torch::Tensor& values, int64_t count) {
    if (values.numel() == 0) return true;
    return values.min().item<int64_t>() >= 0 && values.max().item<int64_t>() < count;
}

bool finite(const torch::Tensor& values) {
    return values.numel() == 0 || torch::isfinite(values).all().item<bool>();
}

void knn_distances(const torch::Tensor& dist) {
    require(dist.dim() == 2, "kNN distances must be two-dimensional (cells by neighbors)");
    require(finite(dist), "kNN distances must be finite");
    require(dist.numel() == 0 || dist.min().item<double>() >= 0.0,
            "kNN distances must not be negative");
}

void knn_graph(const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& sigma,
               const torch::Tensor& rho) {
    knn_distances(dist);
    require(idx.dim() == 2 && idx.size(0) == dist.size(0) && idx.size(1) == dist.size(1),
            "kNN indices and kNN distances must have the same two-dimensional shape");
    require(idx.device() == dist.device() && sigma.device() == dist.device() && rho.device() == dist.device(),
            "kNN indices, kNN distances, sigma and rho must be on one device");
    require(sigma.dim() == 1 && rho.dim() == 1 && sigma.numel() == dist.size(0) && rho.numel() == dist.size(0),
            "sigma and rho must hold one value for each cell");
    require(within(idx, dist.size(0)), "kNN indices must lie in [0, number of cells)");
}

// Structure of a square CSR matrix with indptr.numel() - 1 rows. `data` may be absent.
void csr(const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor* data) {
    require(indptr.dim() == 1 && indices.dim() == 1 && (data == nullptr || data->dim() == 1),
            "CSR arrays must be one-dimensional");
    require(indptr.numel() >= 1, "CSR indptr must hold one entry more than the matrix has rows");
    require(indices.device() == indptr.device() && (data == nullptr || data->device() == indptr.device()),
            "CSR arrays must be on one device");
    const int64_t n = indptr.numel() - 1, stored = indices.numel();
    require(data == nullptr || data->numel() == stored, "CSR indices and data must have the same length");
    require(indptr[0].item<int64_t>() == 0, "CSR indptr must start at zero");
    require(n == 0 || indptr.narrow(0, 1, n).ge(indptr.narrow(0, 0, n)).all().item<bool>(),
            "CSR indptr must be non-decreasing");
    require(indptr[n].item<int64_t>() == stored, "CSR indptr must end at the number of stored values");
    require(within(indices, n), "CSR column indices must lie in [0, number of rows)");
    require(data == nullptr || finite(*data), "CSR values must be finite");
}

// A root among `cells` cells, with the error of the pipelines.
void root_cell(int64_t root, int64_t cells) {
    TORCH_CHECK_VALUE(root >= 0 && root < cells, "root ", root, " is outside the ", cells, " cells");
}

// Diffusion map of the pseudotime stage: one eigenvalue for each column, one label for each
// cell or none, and a root among the cells.
void diffusion_map(const torch::Tensor& evals, const torch::Tensor& evecs, int64_t root,
                   const torch::Tensor& labels) {
    require(evecs.dim() == 2, "evecs must be two-dimensional (cells by components)");
    require(evals.dim() == 1 && evals.numel() == evecs.size(1),
            "evals must hold one eigenvalue for each column of evecs");
    require(labels.numel() == 0 || (labels.dim() == 1 && labels.numel() == evecs.size(0)),
            "labels must be empty or hold one label for each cell");
    root_cell(root, evecs.size(0));
}

}  // namespace stage_arguments

// expf of the C library of this process (the one numba calls), on the input
// where the FMA and non-FMA builds of the Arm Optimized Routines expf differ
bool host_expf_fused() {
    volatile float x = -0x1.f8cbb2p+5f;
    const float y = std::exp(static_cast<float>(x));
    return f32_as_u32(y) == 0x11fa2993u;   // 0x1.f45326p-92 (fused build)
}

double host_log2(double k) {
    volatile double v = k;
    return std::log2(static_cast<double>(v));
}

// A missing entry of a label sequence: None, pandas.NA, or a number that is NaN.
bool missing_label(const pybind11::handle& value) {
    if (value.is_none()) return true;
    const std::string type = Py_TYPE(value.ptr())->tp_name;
    if (type == "NAType" || (type.size() > 7 && type.compare(type.size() - 7, 7, ".NAType") == 0))
        return true;
    if (pybind11::isinstance<pybind11::str>(value) || pybind11::isinstance<pybind11::bytes>(value) ||
        !PyNumber_Check(value.ptr()) || PyLong_Check(value.ptr()))
        return false;
    const double number = PyFloat_AsDouble(value.ptr());
    if (number == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    return std::isnan(number);
}

// Plain Python strings of a PAGA label sequence. anndata converts only
// string columns: a missing entry raises ValueError (sc.tl.paga cannot place
// such a cell in a cluster), and bytes or another object TypeError.
std::vector<std::string> paga_string_labels(const pybind11::object& values) {
    std::vector<std::string> labels;
    const pybind11::sequence sequence = pybind11::reinterpret_borrow<pybind11::sequence>(values);
    for (auto value : sequence)
        if (missing_label(value))
            throw pybind11::value_error(
                "cluster labels contain missing values (None, NaN or pandas.NA), which "
                "sc.tl.paga cannot place in a cluster");
    labels.reserve(sequence.size());
    for (auto value : sequence) {
        if (!pybind11::isinstance<pybind11::str>(value))
            throw pybind11::type_error(
                "string cluster labels must all be str (bytes and other objects are not "
                "categories of sc.tl.paga), got " +
                std::string(Py_TYPE(value.ptr())->tp_name));
        labels.push_back(pybind11::cast<std::string>(value));
    }
    return labels;
}

paga_labels::Coding paga_coding(int64_t kind, const torch::Tensor& values,
                                const pybind11::object& strings, const torch::Tensor& like) {
    std::vector<std::string> labels;
    if (kind == paga_labels::kStrings) labels = paga_string_labels(strings);
    return paga_labels::code_labels(kind, values, labels, like.device());
}

// Decimal digits of the integer that a real label text denotes ("1.5e+10" gives
// "15000000000"). Empty when the text does not denote an integer.
std::string integer_digits_of_real_text(const std::string& text) {
    std::string digits;
    size_t position = 0;
    if (position < text.size() && text[position] == '-') digits.push_back(text[position++]);
    const size_t sign_length = digits.size();
    size_t fraction_digits = 0;
    bool point = false;
    for (; position < text.size() && text[position] != 'e'; ++position) {
        const char symbol = text[position];
        if (symbol == '.' && !point) {
            point = true;
        } else if (symbol >= '0' && symbol <= '9') {
            digits.push_back(symbol);
            if (point) ++fraction_digits;
        } else {
            return {};
        }
    }
    if (digits.size() == sign_length) return {};
    size_t exponent = 0;
    if (position < text.size()) {
        // Exponent part: "e+" and digits. A negative exponent denotes no integer here.
        if (text.compare(position, 2, "e+") != 0 || position + 2 >= text.size()) return {};
        for (position += 2; position < text.size(); ++position) {
            const char symbol = text[position];
            if (symbol < '0' || symbol > '9' || exponent > 1000) return {};
            exponent = exponent * 10 + static_cast<size_t>(symbol - '0');
        }
    }
    if (exponent < fraction_digits) return {};
    digits.append(exponent - fraction_digits, '0');
    return digits;
}

// Character form of an integer label outside the signed 32-bit range, exact at every
// width. The integer keeps the text of the nearest binary64 when that text denotes exactly
// this integer (an integer of at most 15 significant digits: 3000000000 is "3e+09", as the
// real label 3e9). Every other integer has its decimal digits, so that distinct integers
// never share a text.
std::string wide_integer_label(const pybind11::handle& value) {
    const std::string digits = pybind11::cast<std::string>(pybind11::str(value));
    const double nearest = PyLong_AsDouble(value.ptr());
    if (nearest == -1.0 && PyErr_Occurred()) {
        // Beyond the binary64 range: no real text.
        PyErr_Clear();
        return digits;
    }
    std::string text;
    {
        const tnx_traj::HostArithmeticScope arithmetic;
        if (!tnx_traj::labels::double_to_string(nearest, &text)) return digits;
    }
    return integer_digits_of_real_text(text) == digits ? text : digits;
}

}  // namespace

// (the scopes of enter_pool_arithmetic, innermost last)
thread_local std::vector<std::unique_ptr<tnx_pt::bridge::WorkerArithmeticScope>> python_pool_scopes;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // (the developer and test switches of this module: _set_hook, fail_thread_start_at, thread_start_count;
    // test_hooks.h)
    TENEX_EXPORT_HOOKS(m);
#if !defined(TENEX_WITH_CUDA)
    m.def("order_cells", &tenex_order::order_cells_cpu,
          pybind11::arg("pseudotime"), pybind11::arg("selector") = pybind11::none());
#endif
#if defined(TENEX_WITH_CUDA)
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(m, false, true);
#endif
#if defined(TENEX_WITH_CUDA)
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();
#endif

    m.doc() = "tenex.pseudotime operators (CPU and CUDA, bit-identical)";
    m.attr("_tenex_pseudotime_abi") = 8;
    // The refusal of a stage whose unit that does not split does not fit the memory of its device (Slingshot curves,
    // the CUDA Lanczos eigensolver, the DPT eigensolver): typed, so that the retry of the stage takes it as a refusal
    // (tenex.pseudotime._ext registers it with tenex._memory_plan.register_refusal_type).
    // (local to this module: the TRACE extension registers the same C++ type for its own refusals)
    pybind11::register_local_exception<tenex_memory::DeviceRefusal>(m, "MemoryRefusalError", PyExc_ValueError);
    // The stop of a host call by a pending signal of the interpreter (host_loops.h Stopped, thrown by its loops): the
    // error that the signal handler raised (KeyboardInterrupt after Ctrl-C), which is still set, goes on.
    pybind11::register_local_exception_translator([](std::exception_ptr error) {
        try {
            if (error) std::rethrow_exception(error);
        } catch (const tnx_traj::Stopped&) {
            if (!PyErr_Occurred()) PyErr_SetNone(PyExc_KeyboardInterrupt);
        }
    });
    pybind11::register_local_exception<tenex_memory::HostRefusal>(m, "HostMemoryError", PyExc_MemoryError);
    // The refusal of allocator settings whose segments the plans do not model (backend:cudaMallocAsync): a subclass of
    // tenex._memory_plan.UnsupportedAllocatorSettings, as the Python plans raise it.
    pybind11::register_local_exception<tenex_memory::UnsupportedAllocatorSettings>(
        m, "UnsupportedAllocatorSettings",
        pybind11::module_::import("tenex._memory_plan").attr("UnsupportedAllocatorSettings").ptr());
    m.attr("_tenex_torch_version") = TORCH_VERSION;
#if defined(TENEX_WITH_CUDA)
    m.attr("_tenex_cuda_version") = CUDART_VERSION;
#else
    m.attr("_tenex_cuda_version") = 0;
#endif
    m.def("_cuda_library_addresses", []() {
        pybind11::dict addresses;
#if defined(TENEX_WITH_CUDA)
        addresses["cuda-runtime"] = reinterpret_cast<std::uintptr_t>(&cudaRuntimeGetVersion);
        addresses["cublas"] = reinterpret_cast<std::uintptr_t>(&cublasCreate_v2);
        addresses["cusolver"] = reinterpret_cast<std::uintptr_t>(&cusolverDnDgetrf);
        addresses["cusparse"] = reinterpret_cast<std::uintptr_t>(&cusparseCreate);
#endif
        return addresses;
    });
    tnx_pt::register_dpt_arnaud_bindings(m);
    tnx_pt::register_monocle3_exact_bindings(m);
    tnx_pt::register_monocle3_cells_bindings(m);
    tnx_pt::register_monocle3_preprocess_bindings(m);
    m.def("with_cuda", []() { return kWithCuda; });
    m.def("thread_join_counts", [] { return tenex_threads::thread_join_counts(); },
          "The threads that the pools of this extension started and joined in this process so far, (started, "
          "joined): after a call that returned or raised, every started thread was joined, but for the workers of "
          "the host pool, which stay until they find no work for 10 s and count as joined when they end "
          "(host_pool_workers; for the tests).");
    // Whether this process runs the loops of the host paths on the host pool (a child of fork(), host_loops.h) and the
    // mark that tenex sets in a child when this extension loads after the fork (os.register_at_fork).
    m.def("forked_child", [] { return tnx_traj::forked_child(); });
    m.def("mark_forked_child", [] { tnx_traj::mark_forked_child(); });
    m.def("host_pool_drain", [] { return tnx_host::drain_host_pool(); },
          "Ends the idle workers of the host pool of this extension and joins them (for the tests): the workers joined.");
    m.def("host_pool_peak_jobs", [](bool reset) { return tnx_host::HostPool::peak_jobs(reset); },
          "The most loops that ran on the host pool at once since the last reset (for the tests).");
    m.def("host_pool_workers", [] { return tnx_host::HostPool::threads_of_process() - 1; },
          "The workers of the host pool of this extension in this process now (host_pool.h; the parallel loops of "
          "the host paths of the pseudotime functions run on it; for the tests).");
    // The default floating-point state on the threads of the intra-op pool of PyTorch for a guarded call of the
    // package (tenex._host_arithmetic): a pool made while the caller flushed subnormals keeps that state, and
    // CPU tensor operations of the call run on it. enter saves the state of each thread of the pool and sets the
    // default one; exit restores them (a stack on the calling thread, for nested calls).
    m.def("enter_pool_arithmetic", []() {
        auto scope = std::make_unique<tnx_pt::bridge::WorkerArithmeticScope>(true);
        scope->open();
        python_pool_scopes.push_back(std::move(scope));
    });
    m.def("exit_pool_arithmetic", []() {
        if (!python_pool_scopes.empty()) python_pool_scopes.pop_back();
    });
    m.def("pool_arithmetic_is_default", []() { return tnx_pt::bridge::worker_threads_in_default_arithmetic(); });
    // The largest stack frame of the CUDA kernels of this module on a device, and what a launch of them may still add
    // to its stack reservation (kernel_stack.h; for the tests).
    m.def("kernel_stack_frame", [](int64_t device) -> int64_t {
#if defined(TENEX_WITH_CUDA)
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::registered_frame_bytes());
#else
        (void)device;
        return 0;
#endif
    });
    m.def("kernel_stack_growth", [](int64_t device) -> int64_t {
#if defined(TENEX_WITH_CUDA)
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::kernel_stack_growth());
#else
        (void)device;
        return 0;
#endif
    });
    // The launch reserve of a stage that launches the kernels of the stack groups `groups` (a mask of stack_groups),
    // and those groups by name (kernel_stack_stage.h; for the tests).
    m.def("stage_stack_growth", [](int64_t device, int64_t groups) -> int64_t {
#if defined(TENEX_WITH_CUDA)
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::kernel_stack_growth(static_cast<unsigned>(groups)));
#else
        (void)device;
        (void)groups;
        return 0;
#endif
    });
    // The stage state of the launch reserve (kernel_stack_bindings.h; for the tests).
#if defined(TENEX_WITH_CUDA)
    tenex_stack::define_stage_bindings(m, +[](int64_t device) -> int64_t {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        return static_cast<int64_t>(tenex_stack::stage_kernel_stack_growth());
    });
#else
    tenex_stack::define_stage_bindings(m, nullptr);
#endif
    // The memory plans of the last Slingshot call of the calling thread (slingshot_plan_report.h; for the tests and
    // the edge gates): for each step that runs over blocks on a device, the most pieces of a run of the step
    // (<step>_pieces) and the least rows (cells, entries, pairs or edges) that its plan gave a piece (<step>_rows), 0
    // for a step that did not run; the weight updates that ran in blocks and the losses that ran in parts; and
    // "split", whether any step of the call did not run in one piece.
    // The start of a call on CUDA device `device` (for the Python entry of Slingshot, before its first copy to the
    // device): a refusal in the middle of the call states the memory that the call holds since then with its unit
    // (pseudotime_memory.h call_held_bytes).
    // The segment model of the pseudotime plans under the settings of the allocator (tests: the same as
    // tenex._memory_plan reserved_bytes and cached_fit): the new segment bytes of blocks of `sizes` beside the free
    // blocks of held segments, and whether they fit beside a cache with `fresh` bytes of new segments.
    m.def("_segment_model_bytes", [](const std::vector<int64_t>& sizes, const std::vector<int64_t>& small_free,
                                     const std::vector<int64_t>& large_free) {
        return tnx_pt::memory::new_segment_bytes(sizes, small_free, large_free);
    });
#if defined(TENEX_WITH_CUDA)
    // (the blocks of the first four lists are sizes or (size, address) pairs, as those of tenex._memory_plan
    // cached_blocks; the plans order no blocks of one size by their address, blocks_fit)
    m.def("_segment_model_fits", [](const std::vector<int64_t>& sizes, const pybind11::sequence& small_free,
                                    const pybind11::sequence& large_free, const pybind11::sequence& small_whole,
                                    const pybind11::sequence& large_whole, const std::vector<int64_t>& other_whole,
                                    int64_t fresh) {
        const auto sizes_of = [](const pybind11::sequence& blocks) {
            std::vector<int64_t> out;
            for (const pybind11::handle block : blocks) {
                if (pybind11::isinstance<pybind11::sequence>(block))
                    out.push_back(pybind11::cast<int64_t>(pybind11::reinterpret_borrow<pybind11::sequence>(block)[0]));
                else
                    out.push_back(pybind11::cast<int64_t>(block));
            }
            return out;
        };
        tnx_pt::memory::CachedBlocks cache;
        cache.small_free = sizes_of(small_free);
        cache.large_free = sizes_of(large_free);
        cache.small_whole = sizes_of(small_whole);
        cache.large_whole = sizes_of(large_whole);
        cache.other_whole = other_whole;
        return tnx_pt::memory::blocks_fit(sizes, cache, fresh);
    });
    // The need that the plans of this module count now for blocks of `sizes` bytes made in this order on CUDA device
    // `device` beside the cache of the allocator (blocks_need; for the tests, against tenex._memory_plan cached_need).
    m.def("_blocks_need", [](const std::vector<int64_t>& sizes, int64_t device) {
        return tnx_pt::memory::blocks_need(sizes, static_cast<c10::DeviceIndex>(device));
    });
#endif
    m.def("begin_call_memory", [](int64_t device) {
#if defined(TENEX_WITH_CUDA)
        tnx_pt::memory::begin_call_memory(static_cast<c10::DeviceIndex>(device));
#else
        (void)device;
#endif
    });
    // The end of the call that begin_call_memory began (also when the call fails before its native code ends it).
    m.def("end_call_memory", []() {
#if defined(TENEX_WITH_CUDA)
        tnx_pt::memory::end_call_memory();
#endif
    });
#if defined(TENEX_WITH_CUDA)
    // (tests) The memory that the running call of the calling thread holds on CUDA device `device` since
    // begin_call_memory, as a refusal states it (pseudotime_memory.h call_held_bytes).
    m.def("_call_held_bytes", [](int64_t device) {
        return tnx_pt::memory::call_held_bytes(static_cast<c10::DeviceIndex>(device));
    });
#endif
    // The pieces of the last call of the calling thread of the neighbor search, the DPT, PAGA, Slingshot and the
    // principal graphs (stage_plan_report.h; for the tests and the edge gates): {step: the most pieces of one run} for
    // every step that ran (1 when it ran whole), "route" when the call has more than one, and "splits": 0 when no
    // step of the call can split (its least unit is the whole call).
    m.def("last_stage_plan", []() {
        const tnx_pt::stage_plan::Report& report = tnx_pt::stage_plan::report();
        pybind11::dict out;
        for (const auto& [step, pieces] : report.steps) out[step.c_str()] = pieces;
        if (!report.route.empty()) out["route"] = report.route;
        if (!report.splits) out["splits"] = 0;
        return out;
    });
    m.def("last_slingshot_plan", []() {
        const tnx_pt::slingshot_plan::Report report = tnx_pt::slingshot_plan::report();
        pybind11::dict out;
        out["update_weights_in_blocks"] = report.update_weights_in_blocks;
        out["loss_in_parts"] = report.loss_in_parts;
        out["cache_releases"] = report.cache_releases;
        bool split = report.update_weights_in_blocks > 0 || report.loss_in_parts > 0;
        const std::pair<const char*, const tnx_pt::slingshot_plan::Step*> steps[] = {
            {"row_totals", &report.row_totals},
            {"zero_weights", &report.zero_weights},
            {"reweighting", &report.reweighting},
            {"lineage_major_sum", &report.lineage_major_sum},
            {"ranked_quantiles", &report.ranked_quantiles},
            {"cluster_distances", &report.cluster_distances},
            {"tree_gains", &report.tree_gains}};
        for (const auto& [name, step] : steps) {
            out[(std::string(name) + "_pieces").c_str()] = step->pieces;
            out[(std::string(name) + "_rows").c_str()] = step->rows;
            split = split || step->pieces > 1;
        }
        out["split"] = split;
        return out;
    });
    m.def("stack_groups", []() {
        pybind11::dict groups;
        groups["knn"] = tenex_stack::groups::kKnn;
        groups["numpy_sum"] = tenex_stack::groups::kNumpySum;
        groups["curve_projection"] = tenex_stack::groups::kCurveProjection;
        groups["slingshot_geometry"] = tenex_stack::groups::kSlingshotGeometry;
        return groups;
    });
    // The share of the room of a device that the memory plans of this module count on, in units of 1/1024
    // (tenex/_memory_plan.py set_plan_share: less while a stage runs again after the device ran out of memory).
    m.def("set_plan_share", [](int64_t device, int64_t share) { tnx_pt::memory::set_plan_share(device, share); });
    m.def("plan_share", [](int64_t device) -> int64_t { return tnx_pt::memory::plan_share(device); });
    // Character form of cluster label values: bool -> logical, int -> integer (exact at
    // every width, see wide_integer_label for integers outside the signed 32-bit range),
    // float -> real (at most 15 significant digits), str/bytes unchanged. NA (a float NaN
    // whose low 32 bits are 1954) gives None.
    m.def("slingshot_character_labels", [](const pybind11::sequence& values) {
        pybind11::list names;
        for (auto value : values) {
            std::string name;
            bool present = true;
            if (pybind11::isinstance<pybind11::bool_>(value)) {
                present = tnx_traj::labels::logical_to_string(
                    pybind11::cast<bool>(value) ? 1 : 0, &name);
            } else if (pybind11::isinstance<pybind11::int_>(value)) {
                int overflow = 0;
                const long long integer = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
                if (integer == -1 && PyErr_Occurred()) throw pybind11::error_already_set();
                if (overflow == 0 && integer > std::numeric_limits<int32_t>::min() &&
                    integer <= std::numeric_limits<int32_t>::max()) {
                    present = tnx_traj::labels::integer_to_string(
                        static_cast<int32_t>(integer), &name);
                } else {
                    name = wide_integer_label(value);
                }
            } else if (pybind11::isinstance<pybind11::float_>(value)) {
                const tnx_traj::HostArithmeticScope arithmetic;
                present = tnx_traj::labels::double_to_string(
                    pybind11::cast<double>(value), &name);
            } else if (pybind11::isinstance<pybind11::str>(value) ||
                       pybind11::isinstance<pybind11::bytes>(value)) {
                name = pybind11::cast<std::string>(value);
            } else {
                throw pybind11::type_error(
                    "cluster labels must be real numbers, booleans, or strings");
            }
            if (present) {
                names.append(pybind11::str(name));
            } else {
                names.append(pybind11::none());
            }
        }
        return names;
    });
    // Slingshot's cluster numbering of character labels: clusters in order of first
    // appearance, "-1" (and NA, given as None) unclustered.
    // Returns (cluster code per label, first label index per cluster).
    m.def("slingshot_encode_label_names", [](const pybind11::sequence& values) {
        std::vector<std::string> names;
        std::vector<uint8_t> missing;
        names.reserve(values.size());
        missing.reserve(values.size());
        for (auto value : values) {
            const bool is_none = value.is_none();
            names.push_back(is_none ? std::string() : pybind11::cast<std::string>(value));
            missing.push_back(is_none ? 1 : 0);
        }
        if (names.empty())
            throw pybind11::value_error("cluster labels must not be empty");
        tnx_traj::labels::LabelInput input;
        input.kind = tnx_traj::labels::Kind::string;
        input.n = static_cast<int64_t>(names.size());
        input.strings = &names;
        input.string_na = &missing;
        tnx_traj::labels::ClusterLabels clusters;
        tnx_traj::Diagnostics diagnostics;
        const tnx_traj::Status status =
            tnx_traj::labels::slingshot_cluster_labels(input, &clusters, &diagnostics);
        tnx_pt::bridge::emit_warnings(diagnostics);
        if (status == tnx_traj::Status::unsupported)
            throw pybind11::value_error(
                "cluster labels outside the supported reference scope: " +
                diagnostics.message);
        // The only reference error is "no cluster left" (every label NA or "-1").
        if (status == tnx_traj::Status::reference_error)
            throw pybind11::value_error(
                "clusters must contain at least one observed cluster label "
                "(reference error: " + diagnostics.message + ")");
        tnx_pt::bridge::check(status, diagnostics, "Slingshot cluster labels");
        std::vector<int64_t> first(clusters.cluster_names.size(), -1);
        for (size_t cell = 0; cell < clusters.cell_cluster.size(); ++cell) {
            const int64_t cluster = clusters.cell_cluster[cell];
            if (cluster >= 0 && first[cluster] < 0) first[cluster] = static_cast<int64_t>(cell);
        }
        return std::make_pair(clusters.cell_cluster, first);
    });
    m.def("host_expf_fused", tnx_pt::bridge::host_fpu_guarded(&host_expf_fused));
    m.def("host_log2", tnx_pt::bridge::host_fpu_guarded(&host_log2));
    m.def("numba_schedule_2d", &numba_schedule_2d);
    m.def(
        "knn",
        [](const torch::Tensor& X, int64_t k_heap, int64_t n_out, int64_t n_cand, int64_t ddot_kernel, bool on_y,
           int64_t n_threads, int64_t chunk_size, int64_t sort_variant, int64_t metric) {
            KnnOptions opt{k_heap, n_out, n_cand, ddot_kernel, on_y, n_threads, chunk_size, sort_variant, metric};
            tnx_pt::bridge::HostCallArithmetic fpu_guard(X);
            return TNX_DISPATCH(X.is_cuda(), knn_cpu, knn_cuda, X, opt);
        },
        "exact k nearest neighbors of scikit-learn (brute force)");
    m.def(
        "require_float32_distances",
        [](const torch::Tensor& distances) {
            // (its check runs operators of ATen: on the calling thread for host distances, HostLoops)
            tnx_pt::bridge::HostCallArithmetic fpu_guard(distances);
            require_float32_distances(distances);
        },
        "ValueError when a float32 kNN distance is not finite (a distance above the float32 range)");
    m.def(
        "knn_cpu_rowwise",
        [](const torch::Tensor& X, int64_t k_heap, int64_t n_out, int64_t n_cand, int64_t ddot_kernel, bool on_y,
           int64_t n_threads, int64_t chunk_size, int64_t sort_variant, int64_t metric) {
            KnnOptions opt{k_heap, n_out, n_cand, ddot_kernel, on_y, n_threads, chunk_size, sort_variant, metric};
            tnx_pt::bridge::HostCallArithmetic fpu_guard(X);
            return knn_cpu_rowwise(X, opt);
        },
        "diagnostic: the CPU kNN as a row scan (one row against every point); the result of knn");
    m.def("knn_cpu_isa", []() { return std::string(knn_block::isa_name(knn_block::current_isa())); },
          "instruction set of the CPU kNN kernels (avx512, avx2 or scalar; identical results)");
    m.def(
        "row_norms",
        [](const torch::Tensor& X, int64_t kernel) {
            tnx_pt::bridge::HostCallArithmetic fpu_guard(X);
            return TNX_DISPATCH(X.is_cuda(), row_norms_cpu, row_norms_cuda, X, kernel);
        },
        "squared row norms with the summation order of OpenBLAS ddot");
    m.def(
        "smooth_knn",
        [](const torch::Tensor& dist, double target, int64_t n_iter, double lc, bool fused, int64_t numba_threads) {
            stage_arguments::knn_distances(dist);
            tnx_pt::bridge::HostCallArithmetic fpu_guard(dist);
            return TNX_DISPATCH(dist.is_cuda(), smooth_knn_cpu, smooth_knn_cuda, dist, target, n_iter, lc, fused,
                                numba_threads);
        },
        "sigma and rho of umap-learn smooth_knn_dist");
    m.def(
        "fuzzy_graph",
        [](const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& sigma, const torch::Tensor& rho,
           double mix, bool fused) {
            stage_arguments::knn_graph(idx, dist, sigma, rho);
            tnx_pt::bridge::HostCallArithmetic fpu_guard(dist);
            return TNX_DISPATCH(dist.is_cuda(), fuzzy_graph_cpu, fuzzy_graph_cuda, idx, dist, sigma, rho, mix, fused);
        },
        "fuzzy simplicial set of umap-learn as CSR (indptr, indices, data)");
    m.def(
        "transitions_sym",
        [](const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data) {
            stage_arguments::csr(indptr, indices, &data);
            tnx_pt::bridge::HostCallArithmetic fpu_guard(data);
            return TNX_DISPATCH(data.is_cuda(), transitions_sym_cpu, transitions_sym_cuda, indptr, indices, data);
        },
        "density-normalized symmetric transition matrix of Scanpy");
    m.def(
        "csr_check",
        [](const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data) {
            stage_arguments::csr(indptr, indices, &data);
        },
        "structure check of a square CSR matrix (ValueError), for callers of csr_matvec");
    m.def(
        "csr_matvec",
        [](const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data,
           const torch::Tensor& x) {
            return TNX_DISPATCH(data.is_cuda(), csr_matvec_cpu, csr_matvec_cuda, indptr, indices, data, x);
        },
        "scipy csr_matvec of the float64 copy of a float32 CSR matrix");
    m.def(
        "to_float32",
        [](const torch::Tensor& x) {
            tnx_pt::bridge::HostCallArithmetic fpu_guard(x);
            tnx_pt::bridge::prepare_worker_threads_for(x.numel());
            return x.to(torch::kFloat32).contiguous();
        },
        "contiguous float32 copy of a tensor (the tensor itself when it is one), rounded under "
        "the default floating-point state on the calling thread and the threads of the pool");
    m.def(
        "eigen_residual_norms",
        [](const torch::Tensor& indptr, const torch::Tensor& indices, const torch::Tensor& data,
           const torch::Tensor& evals, const torch::Tensor& evecs) {
            stage_arguments::csr(indptr, indices, &data);
            TORCH_CHECK(data.scalar_type() == torch::kFloat32 &&
                            evals.scalar_type() == torch::kFloat32 &&
                            evecs.scalar_type() == torch::kFloat32,
                        "eigen_residual_norms takes float32 values, eigenvalues and eigenvectors");
            TORCH_CHECK(evecs.dim() == 2 && evecs.size(0) == indptr.numel() - 1 && evals.dim() == 1 &&
                            evals.numel() == evecs.size(1),
                        "eigen_residual_norms: one eigenvalue for each column of the eigenvectors and "
                        "one row of the eigenvectors for each row of the matrix");
            TORCH_CHECK(evals.device() == data.device() && evecs.device() == data.device(),
                        "eigen_residual_norms: the matrix and the eigenpairs must be on one device");
            tnx_pt::bridge::HostCallArithmetic fpu_guard(data);
            return TNX_DISPATCH(data.is_cuda(), eigen_residual_norms_cpu, eigen_residual_norms_cuda,
                                indptr, indices, data, evals, evecs);
        },
        "residual norms ||A v - lambda v|| (float64) of eigenpairs of a float32 CSR matrix");
    m.def(
        "symmetric_eigen_cuda",
        [](const torch::Tensor& indptr, const torch::Tensor& indices,
           const torch::Tensor& data, int64_t n_components,
           int64_t seed, int64_t subspace_dim) {
            stage_arguments::csr(indptr, indices, &data);
#if defined(TENEX_WITH_CUDA)
            TORCH_CHECK(data.is_cuda(), "symmetric_eigen_cuda requires a CUDA CSR matrix");
            return symmetric_eigen_cuda(indptr, indices, data, n_components, seed, subspace_dim);
#else
            no_cuda();
            return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{};
#endif
        },
        "CUDA-native fully reorthogonalized Lanczos eigensolver");
    m.def(
        "symmetric_eigen_native",
        [](const torch::Tensor& indptr, const torch::Tensor& indices,
           const torch::Tensor& data, int64_t n_components,
           int64_t seed, int64_t subspace_dim) {
            stage_arguments::csr(indptr, indices, &data);
            tnx_pt::bridge::HostCallArithmetic fpu_guard(data);
#if defined(TENEX_WITH_CUDA)
            if (data.is_cuda())
                return symmetric_eigen_cuda(indptr, indices, data, n_components, seed, subspace_dim);
#endif
            return symmetric_eigen_cpu(indptr, indices, data, n_components, seed, subspace_dim);
        },
        "CPU or CUDA native fully reorthogonalized Lanczos eigensolver");
    m.def(
        "paga_connectivities_cuda",
        [](const torch::Tensor& indices, const torch::Tensor& distances,
           const torch::Tensor& labels, int64_t n_clusters) {
            tnx_pt::bridge::HostFpuGuard fpu_guard;
#if defined(TENEX_WITH_CUDA)
            TORCH_CHECK(indices.is_cuda(), "paga_connectivities_cuda requires CUDA inputs");
            return paga_connectivities_cuda(indices, distances, labels, n_clusters);
#else
            no_cuda();
            return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{};
#endif
        },
        "PAGA v1.2 cluster connectivities and spanning forest on CUDA");
    m.def(
        "paga_connectivities_native",
        [](const torch::Tensor& indices, const torch::Tensor& distances,
           const torch::Tensor& labels, int64_t n_clusters) {
            tnx_pt::bridge::HostCallArithmetic fpu_guard(indices);
#if defined(TENEX_WITH_CUDA)
            if (indices.is_cuda())
                return paga_connectivities_cuda(indices, distances, labels, n_clusters);
#endif
            return paga_connectivities_cpu(indices, distances, labels, n_clusters);
        },
        "PAGA v1.2 cluster connectivities on CPU or CUDA");
    m.def(
        "components",
        [](const torch::Tensor& indptr, const torch::Tensor& indices) {
            stage_arguments::csr(indptr, indices, nullptr);
            tnx_pt::bridge::HostCallArithmetic fpu_guard(indptr);
            return TNX_DISPATCH(indptr.is_cuda(), components_cpu, components_cuda, indptr, indices);
        },
        "connected-component label (smallest member) of every node");
    m.def(
        "dpt",
        [](const torch::Tensor& evals, const torch::Tensor& evecs, int64_t root, const torch::Tensor& labels) {
            stage_arguments::diffusion_map(evals, evecs, root, labels);
            tnx_pt::bridge::HostCallArithmetic fpu_guard(evecs);
            return TNX_DISPATCH(evecs.is_cuda(), dpt_cpu, dpt_cuda, evals, evecs, root, labels);
        },
        "diffusion pseudotime of Scanpy from the diffusion map");
    m.def(
        "root_check", [](int64_t root, int64_t cells) { stage_arguments::root_cell(root, cells); },
        "ValueError unless root is one of the cells");
    m.def(
        "exp",
        [](const torch::Tensor& x, bool fused) { return TNX_DISPATCH(x.is_cuda(), exp_cpu, exp_cuda, x, fused); },
        "exp, Arm Optimized Routines algorithm (fused: FMA build)");
    m.def(
        "dsqrt",
        [](const torch::Tensor& x) { return TNX_DISPATCH(x.is_cuda(), dsqrt_cpu, dsqrt_cuda, x); },
        "correctly rounded float64 square root");
    m.def(
        "npy_sum",
        [](const torch::Tensor& x) { return TNX_DISPATCH(x.is_cuda(), npy_sum_cpu, npy_sum_cuda, x); },
        "np.add.reduce of a contiguous float64 array (pairwise summation)");
    m.def(
        "scanpy_post",
        [](const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& d2, bool is_f32, bool zero_self) {
            tnx_pt::bridge::HostCallArithmetic fpu_guard(dist);
            return TNX_DISPATCH(dist.is_cuda(), scanpy_post_cpu, scanpy_post_cuda, idx, dist, d2, is_f32, zero_self);
        },
        "Scanpy view of the neighbors (self distance zero, float64 distances)");
    m.def("pearson_normalized_dot", &pearson_normalized_dot,
          "Pearson correlation as the BLAS dot product of the normalized centered vectors (tests)");
    m.def("scanpy_eigpost", tnx_pt::bridge::host_fpu_guarded(&scanpy_eigpost), "eigen post-processing of Scanpy compute_eigen");
    m.def("blas_ddot", &blas_ddot, "cblas_ddot of OpenBLAS (threaded split)");
    m.def(
        "pcg64_random",
        [](int64_t seed, int64_t n) {
            Pcg64 r(static_cast<uint64_t>(seed));
            std::vector<double> v(n);
            for (auto& x : v) x = r.random();
            return torch::from_blob(v.data(), {n}, torch::kFloat64).clone();
        },
        "np.random.default_rng(seed).random(n)");
    m.def(
        "pcg64_integers",
        [](int64_t seed, int64_t high, int64_t n) {
            Pcg64 r(static_cast<uint64_t>(seed));
            std::vector<int64_t> v(n);
            for (auto& x : v) x = r.integers(high);
            return torch::from_blob(v.data(), {n}, torch::kInt64).clone();
        },
        "[np.random.default_rng(seed).integers(high) for _ in range(n)]");
    m.def(
        "slingshot_native", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_native),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "native Slingshot MST and simultaneous principal curves");
    m.def(
        "slingshot_native_endpoints", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_native_endpoints),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "native Slingshot with endpoint-constrained cluster MST");
    m.def(
        "slingshot_shrinkage_profile_native", &slingshot_shrinkage_profile_native,
        "computed shrinkage profile of the Slingshot curve stage: survival values and unit grid "
        "(2 x 512 float64)");
    m.def(
        "slingshot_native_options", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_native_options),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "native hard-label Slingshot with explicit curve-fitting options");
    m.def(
        "slingshot_native_endpoints_options",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_native_endpoints_options),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "native endpoint-constrained hard-label Slingshot with explicit curve-fitting options");
    m.def(
        "slingshot_native_membership_options",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_native_membership_options),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "native dense-membership Slingshot with explicit topology and curve options");
    m.def(
        "slingshot_average_pseudotime_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_average_pseudotime_native),
        "native Slingshot average-pseudotime accessor");
    m.def(
        "slingshot_probability_weights_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_probability_weights_native),
        "native Slingshot probability-weight accessor");
    m.def(
        "slingshot_soft_geometry_diagnostic_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_soft_geometry_diagnostic_native),
        "diagnostic device-resident dense-membership preprocessing and weighted covariance");
    m.def(
        "slingshot_openblas_dsyrk_diagnostic_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_openblas_dsyrk_diagnostic_native),
        "diagnostic OpenBLAS 0.3.34 Cooperlake-compatible upper DSYRK");
    m.def(
        "slingshot_mst_compat_native", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_mst_compat_native),
        "diagnostic Slingshot cluster MST (Prim, ties by vertex index) and its acceptance order");
    m.def(
        "slingshot_reference_lapack_provider_native", &slingshot_reference_lapack_provider_native,
        "diagnostic name of the native BLAS/LAPACK (OpenBLAS 0.3.34 with its lapack-netlib) of the "
        "Slingshot reference covariance solves and single-cluster PC1");
    m.def(
        "slingshot_principal_component_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_principal_component_native),
        "first principal component of the rows of a single-cluster Slingshot lineage on the "
        "device of the rows: standard deviation, loading, and with full=True the singular "
        "values and the right singular vectors (VT)");
    m.def(
        "slingshot_reference_solve_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_reference_solve_native),
        "diagnostic dgesv, dlange, and dgecon Slingshot reference covariance solve");
#ifdef TENEX_WITH_CUDA
    m.def("slingshot_pc1_displacement_cuda", &slingshot_pc1_displacement_cuda,
          "diagnostic direct cuSOLVER PC1 displacement");
    m.def("slingshot_covariance_distances_cuda", &slingshot_covariance_distances_cuda,
          "diagnostic direct cuSOLVER/cuBLAS covariance distances");
    m.def("slingshot_nvidia_linalg_diagnostic_native", &slingshot_nvidia_linalg_diagnostic_native,
          "diagnostic NVIDIA linear algebra (cuSOLVER, cuBLAS) through the Slingshot path");
#endif
    m.def(
        "slingshot_cluster_geometry_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_cluster_geometry_native),
        "diagnostic Slingshot cluster covariance distances before curve fitting");
    m.def(
        "slingshot_cluster_distances_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_cluster_distances_native),
        "diagnostic Slingshot cluster distances of given centers and covariances on their "
        "device (kind 0 reference, 1 regularized, 2 simple, 3 simple unchecked)");

    m.def(
        "slingshot_trace_native", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_trace_native),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "diagnostic Slingshot iteration trace; do not use for atlas-scale production runs");
    m.def(
        "slingshot_trace_options_native", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_trace_options_native),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "diagnostic Slingshot iteration trace with independent weight controls");
    m.def(
        "slingshot_trace_endpoints_options_native",
        tnx_pt::bridge::host_arithmetic_guarded(&slingshot_trace_endpoints_options_native),
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "diagnostic Slingshot iteration trace with endpoints and curve options");
    m.def(
        "monocle3_principal_graph_native", tnx_pt::bridge::host_call_guarded(&monocle3_principal_graph_native),
        "approximate SimplePPT graph and tree geodesic (not Monocle 3)");
    m.def(
        "monocle3_principal_graph_tiled_native",
        tnx_pt::bridge::host_call_guarded(&monocle3_principal_graph_tiled_native),
        "approximate SimplePPT graph and tree geodesic with memory linear in cells and nodes");
    m.def("principal_points_tree_native", tnx_pt::bridge::host_call_guarded(&principal_points_tree_native),
          "spanning tree of points under the squared Euclidean distance (tiled path): the minimum "
          "tree under the order of the edges by (weight, smaller index, larger index), by the "
          "engine of the device of the points (use_engine) or by the dense scan");
    m.def("slingshot_weighted_column_means_native", &tnx_pt::bridge::weighted_column_means,
          "diagnostic weighted column means (host): rows with a non-zero or NaN weight, binary80 sums");
    m.def("slingshot_project_native", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_project_native),
          "projection onto the polygonal curve of the Slingshot reference path");
    m.def("slingshot_project_diagnostics_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_project_diagnostics_native),
          "diagnostic nearest-segment choices and squared-distance margins");
    m.def("slingshot_interpolate_tie_means_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_interpolate_tie_means_native),
          "diagnostic linear interpolation with the means of tied abscissae");
    m.def("slingshot_bspline_basis_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_bspline_basis_native),
          "diagnostic B-spline basis used by the Slingshot smoother");
    m.def("slingshot_smoothing_spline_native", tnx_pt::bridge::host_arithmetic_guarded(&slingshot_smoothing_spline_native),
          "weighted df=5 spline of the Slingshot reference path");
    m.def("slingshot_smoothing_spline_banded_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_smoothing_spline_banded_native),
          "diagnostic width-three banded Slingshot spline");
    m.def("slingshot_smoothing_spline_options_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_smoothing_spline_options_native),
          "diagnostic Slingshot spline with explicit df and tol");
    m.def("slingshot_ext80_arithmetic_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_ext80_arithmetic_native),
          "diagnostic binary80 add, subtract, multiply, and divide");
    m.def("slingshot_ext80_prefix_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_ext80_prefix_native),
          "diagnostic sequential binary80 cumulative sum");
    m.def("slingshot_weight_quantiles_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_weight_quantiles_native),
          "diagnostic quantiles of the Slingshot weight update, at once or in pieces of the rank order");
    m.def("slingshot_curve_loss_native",
          tnx_pt::bridge::host_arithmetic_guarded(&slingshot_curve_loss_native),
          "diagnostic loss of the Slingshot curve stage, at once or over parts of the columns");
    m.def("dpt_pipeline_native", tnx_pt::bridge::host_call_guarded(&dpt_pipeline_native),
          "complete exact-neighbor DPT pipeline in one native call");
    m.def("dpt_pipeline_details_native", tnx_pt::bridge::host_call_guarded(&dpt_pipeline_details_native),
          pybind11::call_guard<pybind11::gil_scoped_release>(),
          "complete DPT pipeline with every stage output, returned after all stages");
    m.def("paga_dpt_pipeline_native", tnx_pt::bridge::host_call_guarded(&paga_dpt_pipeline_native),
          "complete PAGA-DPT pipeline in one native call");
    m.def(
        "paga_cluster_codes",
        [](int64_t kind, const torch::Tensor& values, const pybind11::object& strings,
           const torch::Tensor& like) {
            tnx_pt::bridge::HostFpuGuard fpu_guard;
            // On the CPU the coding runs on the calling thread, so it starts no thread pool (the
            // Python layer calls it on the host before a CUDA call, whose input checks it makes).
            // The codes do not depend on the thread count.
            std::optional<tnx_pt::OneThreadScope> one_thread;
#if AT_PARALLEL_OPENMP
            if (!like.is_cuda()) one_thread.emplace();
#endif
            auto coding = paga_coding(kind, values, strings, like);
            return pybind11::make_tuple(coding.codes, coding.n_clusters,
                                        coding.numeric_categories, coding.string_categories);
        },
        "sc.tl.paga cluster codes: Categorical codes, natsorted strings, or sorted numbers");
    m.def(
        "paga_pipeline_native",
        [](const torch::Tensor& x, int64_t kind, const torch::Tensor& values,
           const pybind11::object& strings, int64_t root, int64_t n_neighbors,
           int64_t n_components, int64_t n_dcs, int64_t seed, int64_t subspace_dim,
           int64_t n_candidates, int64_t ddot_kernel, bool parallel_on_y,
           int64_t n_threads, int64_t chunk_size, int64_t sort_variant,
           double smooth_target, bool fused_exp, int64_t numba_threads,
           int64_t eigensolver, bool details) {
            // (the call codes the clusters and then runs the DPT with its neighbor search: the plans of the coding
            // count the stack of the kernels of the search, kernel_stack_stage.h)
            const tenex_stack::StageKernels stage(tenex_stack::groups::kKnn);
            const tnx_pt::stage_plan::StagePlanScope plan_scope;   // (the report of its pieces, stage_plan_report.h)
            tnx_pt::bridge::HostCallArithmetic fpu_guard(x);
            auto coding = paga_coding(kind, values, strings, x);
            std::vector<torch::Tensor> outputs;
            {
                pybind11::gil_scoped_release release;
                outputs = paga_pipeline_native(
                    x, coding.codes, coding.n_clusters, root, n_neighbors, n_components,
                    n_dcs, seed, subspace_dim, n_candidates, ddot_kernel, parallel_on_y,
                    n_threads, chunk_size, sort_variant, smooth_target, fused_exp,
                    numba_threads, eigensolver, details);
            }
            if (details) outputs.push_back(coding.codes);
            return pybind11::make_tuple(outputs, coding.n_clusters,
                                        coding.numeric_categories, coding.string_categories);
        },
        "complete PAGA-DPT pipeline from cluster labels in one native call; every stage output "
        "only when details is true");
    m.def(
        "expf",
        [](const torch::Tensor& x, bool fused) { return TNX_DISPATCH(x.is_cuda(), expf_cpu, expf_cuda, x, fused); },
        "expf, Arm Optimized Routines algorithm (fused: FMA build)");
#if defined(TENEX_WITH_CUDA)
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    // (stage_stack_growth loads the kernels of the module on the device; begin_call_memory reads the free memory of the
    // device as the start of the call, so no other call of the process may work there meanwhile)
    tenex_device_calls::wrap_module(m, {{"kernel_stack_frame", 0, nullptr}, {"kernel_stack_growth", 0, nullptr},
                                        {"stage_stack_growth", 0, nullptr}, {"begin_call_memory", 0, nullptr},
                                        {"_blocks_need", 1, nullptr}, {"_call_held_bytes", 0, nullptr},
                                        {"monocle3_cuda_native", 20, nullptr}, {"monocle3_cuda_step_check", 3, nullptr},
                                        {"monocle3_reduce_dimension_native", 7, nullptr},
                                        {"monocle3_cluster_cells_native", 7, nullptr},
                                        {"monocle3_size_factors_native", 6, nullptr},
                                        {"monocle3_preprocess_native", 14, nullptr}});
#endif
}
