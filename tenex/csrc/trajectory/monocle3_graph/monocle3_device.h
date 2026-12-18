// Monocle 3 learn_graph + order_cells with the heavy stages on a device (the CUDA path of
// tenex.pseudotime.monocle3).
//
// The host pipeline (monocle3_device_pipeline.cpp) runs the steps of the exact pipeline
// (monocle3_pipeline.h) with the same arguments and the same random stream (its draws in the same
// order; the steps that do not depend on each other overlap on host threads, run_device), and hands
// the stages that work on every cell to an Engine (monocle3_cuda.cu): the
// search of the Annoy index of the cells, the k-means assignment, the soft assignment of SimplePPT,
// the spanning trees and the nearest principal points of the cells. The search, the assignments,
// the trees and the nearest points give the values of the exact path; the soft assignment and the
// center update of SimplePPT (on partitions that a multi-threaded BLAS would split) differ in their
// arithmetic (operation order, summation types), so the results match the main results of the
// exact path, not its bits.
//
// Engine methods plan their device memory before each step and refuse a unit that does not split
// with tenex_memory::DeviceRefusal (MemoryRefusalError in Python) before the step; they throw on
// device errors (the errors of PyTorch; an allocation that fails beside the plan as
// torch.OutOfMemoryError, which the retry of the Python stage handles). The pipeline returns a
// Status for the rejections of the reference.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "../common/traj_common.h"
#include "../principal_graph/simpleppt.h"
#include "../reference_rng/reference_rng.h"
#include "annoy_knn.h"
#include "monocle3_pipeline.h"

namespace tnx_traj::mgraph::device {

// Sums of one soft assignment of SimplePPT over the cells (see Engine::soft_assign).
struct SoftSums {
    std::vector<double> col_p;      // K: column sums of the assignment P
    std::vector<double> xp;         // 2 x K, column-major: X P
    double log_total = 0.0;         // sum over the cells of log(row sum of Phi) - min_dist / sigma
    bool finite_distance = true;    // every distance (|x|^2 + |c|^2) - 2 x.c is finite
    bool finite_p = true;           // every entry of P is finite
};

// The rows of C^T C (C: 2 x K, the principal points of SimplePPT) that the exact path may not form as the FMA
// chain fma(c_r1, c_c1, c_r0 c_c0): with the level-3 driver of its BLAS the rows from dgemm_nn_chain_rows on,
// the last (height mod 8) rows of the last row block of the driver (at most kTailRows rows). Of these, the
// rows of its 4-row tile sum the two products apart in the columns of the 12-column tiles of each column
// block; its 2- and 1-row tiles and the other columns are the chain, and so is every row of the small-matrix
// kernels for an inner size of 2. dot holds the rows [first, first + count) of C^T C as that BLAS forms them,
// column-major (count x K); count = 0 and first = K without such rows.
constexpr int64_t kTailRows = 7;
struct ProductTail {
    int64_t first = 0;
    int64_t count = 0;
    std::vector<double> dot;
};

// The cost Phi(r, c) of SimplePPT as the exact path forms it for r = max(i, j), c = min(i, j) (the entry
// that its lower catalog reads): (norm_c[c] + norm_c[r]) - 2 c_r.c_c, c_r.c_c the FMA chain or, in the
// rows of `tail` (the tail of C^T C), the value of the BLAS of the exact path.
inline double tree_cost(const double* C, const double* norm_c, const ProductTail& tail, int64_t i, int64_t j) {
    const int64_t r = std::max(i, j), c = std::min(i, j);
    const double dot = r >= tail.first && r < tail.first + tail.count
                           ? tail.dot[static_cast<size_t>((r - tail.first) + c * tail.count)]
                           : std::fma(C[2 * r + 1], C[2 * c + 1], C[2 * r] * C[2 * c]);
    return (norm_c[c] + norm_c[r]) - 2.0 * dot;
}

// Whether a distance (norm_x + norm_c) - 2 x.c of SimplePPT can be non-finite for the largest squared norms
// of the cells and of the points: every such distance lies in [0, 2 (norm_x + norm_c)] up to rounding
// (|2 x.c| <= norm_x + norm_c), so all are finite when 4 times the larger norm (times 1 + 2^-50, the
// roundings, and a margin >= 1) is.
inline bool near_overflow(double largest_norm_x, double largest_norm_c, double margin = 1.0) {
    return !std::isfinite(4.0 * std::max(largest_norm_x, largest_norm_c) * (1.0 + 0x1p-50) * margin);
}

// An edge of a spanning forest (first < second) with its weight.
struct TreeEdge {
    int64_t first, second;
    double weight;
};

class Engine {
public:
    virtual ~Engine() = default;

    // The self searches of built Annoy indices (index_nodes of annoy_knn.h): every cell of an index
    // queried with its binary32 row, k = index.k neighbors, search_k = index.search_k, with the
    // walk, the candidates and the order of QueryIndex::query of the exact path, so its neighbors
    // and distances; out gets one search for each index. Every binary32 coordinate must be finite and
    // at most 2^62 in magnitude (finite margins and distances). The search of an index that fails (a
    // refusal for memory, an error of the device) leaves its error in (*errors)[index] and the others
    // go on, so that the caller raises it in the order of the partitions.
    virtual void annoy_search(const std::vector<IndexNodes>& indices, std::vector<SelfSearch>* out,
                              std::vector<std::exception_ptr>* errors) = 0;

    // The exact k nearest cells of each of the m cells of X (2 x m, column-major) among the m cells,
    // with the coordinates and squared distances in binary32 as the Annoy index forms them, in
    // increasing (distance, index) order: out->dist holds the square roots of the binary32 squared
    // distances, out->idx one-based indices, out->found = k for every cell. 1 <= k <= m; the
    // binary32 coordinates must be finite and at most 2^62 in magnitude.
    virtual void exact_neighbors(const double* X, int64_t m, int64_t k, SelfSearch* out) = 0;

    // The cells of the soft assignments that follow: X (2 x m, column-major) and norm_x, the
    // column sums of X^2 of the exact path.
    virtual void soft_cells(const double* X, const double* norm_x, int64_t m) = 0;

    // The end of the soft assignments of a SimplePPT: the device memory of soft_cells and
    // soft_assign is released.
    virtual void end_soft() = 0;

    // One soft assignment of SimplePPT with the principal points C (2 x K, column-major) and
    // norm_c (their column sums of squares): for every cell the distances
    // v_k = (norm_x + norm_c[k]) - 2 x.c_k (x.c the FMA chain), their minimum, the weights
    // exp(-(v_k - min) / sigma) (+0 below an exponent of -746, as the exact path), their row
    // sum and P = weights / row sum, then the sums of SoftSums over the cells. The norms of the
    // cells and of the points must not be near the overflow (near_overflow), and sigma > 0.
    virtual void soft_assign(const double* C, const double* norm_c, int64_t K, double sigma, SoftSums* out) = 0;

    // A minimum spanning forest of the K points C (2 x K, column-major) with the weights of the
    // cost matrix of SimplePPT as the exact path forms them (tree_cost, with `tail` the tail of C^T C),
    // a zero weight meaning no edge, for the strict order of the edges by (weight, smaller end, larger
    // end); edges with first < second. Returns whether it is the only minimum spanning forest of the
    // weights (no edge outside it weighs as much as the largest edge on its forest path), when every
    // algorithm, the exact path's included, finds it.
    virtual bool spanning_tree(const double* C, const double* norm_c, int64_t K, const ProductTail& tail,
                               std::vector<TreeEdge>* edges) = 0;

    // Whether the spanning trees on equal weights come from the dense cost matrix (a test switch; the trees are
    // the same as those of the heap on the costs).
    virtual bool dense_trees() const { return false; }

    // The weights of spanning_tree for the pairs (r, c) of the rows [r0, r1) and every column c of the K points,
    // computed on the device in that order of the pair (tree_cost), row by row: out gets (r1 - r0) x K entries
    // (row-major). For the tests (check_costs).
    virtual void pair_costs(const double* C, const double* norm_c, int64_t K, const ProductTail& tail, int64_t r0,
                            int64_t r1, std::vector<double>* out) = 0;

    // The largest edge weight of a minimum spanning forest of the K points C (2 x K,
    // column-major) with the Euclidean distances as weights, zero distances meaning no edge (the
    // same for every such forest); -inf without an edge.
    virtual double largest_tree_edge(const double* C, int64_t K) = 0;

    // For each of the m points x (m x 2, row-major) the nearest and the second nearest of the k
    // centers c (k x 2, row-major), the two least (squared distance, index) pairs, with the
    // squared distances of the Hartigan-Wong engine of the exact path. k >= 2.
    virtual void nearest_two(const double* x, int64_t m, const double* c, int64_t k, int64_t* own,
                             int64_t* second) = 0;

    // For each cell of embedding (cells x 2, column-major) the nearest of the points Y (2 x K,
    // column-major) of its group: groups[g] lists point indices in increasing order, and
    // group_of_cell gives the group of each cell (null: one group). position[i] is the place of
    // that point in the list of the group of cell i: the first minimum, in list order, of the
    // Euclidean distance sqrt(dx^2 + dy^2) of the exact path (findNearestPointOnMST).
    virtual void nearest_points(const double* embedding, int64_t cells, const double* Y,
                                const std::vector<std::vector<int64_t>>& groups,
                                const std::vector<int64_t>* group_of_cell, std::vector<int64_t>* position) = 0;
};

struct DeviceSettings {
    ExactSettings exact;                      // the settings of the exact path (threads, keep_assignment unused)
    // The BLAS and LAPACK of the exact path (required, with dgemm_nn_part, dgemm_nn_takes_driver and
    // dgemm_nn_chain_rows): SimplePPT of a partition that host_simpleppt selects runs there, with the
    // arithmetic of the exact path, and so does a center update at a zero pivot or at the condition
    // threshold (solve_tree_system); the tail of C^T C of SimplePPT (ProductTail) comes from it.
    const tnx_traj::ppt::BlasLapack* blas = nullptr;
    // Whether the caller reads the generator state after learn_graph. The Louvain draws of the
    // last partition change nothing else (no later step draws), so without it they are skipped
    // and *state is not the state after learn_graph.
    bool final_state = true;
    // Host threads of the call (the calling thread, the workers of the Annoy builds and the helper of
    // the Louvain draws and the next k-means); the results do not depend on their number.
    int64_t host_threads = 1;
    // The opt-in replacements (their main results agree with the exact path within the variation of
    // Monocle 3 across its seeds, not as closely as the arithmetic of R varies):
    //   exact_search: the exact nearest cells (Engine::exact_neighbors) in place of the Annoy index
    //     of Monocle 3, for every partition whose binary32 coordinates are finite and at most 2^62;
    //   louvain_draws = false: the Louvain clustering of connect_tips, whose only effect is to
    //     advance the random stream, is not run (the later partitions draw their k-means jitter
    //     from another state, and *state is not the state after learn_graph).
    bool exact_search = false;
    bool louvain_draws = true;
    // Select the reference arithmetic before learning any partition. The device still
    // searches the Annoy indices, assigns cells and finds the nearest graph points.
    bool reference_simpleppt = false;
    // Asked on the calling thread before each partition, before each build on the calling thread,
    // while it waits for an index and after the search of each partition (nullable): true ends the
    // call (*stopped is set, the status is internal_error) after the indices that are being built.
    std::function<bool()> stop_requested;
    bool* stopped = nullptr;
    // The worker threads started for the builds of the Annoy indices beside the calling thread (nullable).
    int64_t* build_workers = nullptr;
    // The searches of Annoy indices on the engine and the most indices of one of them (nullable: 2 values),
    // and the partitions searched on the host (nullable).
    int64_t* searches = nullptr;
    int64_t* host_searches = nullptr;
    // The tasks scheduled beside the partitions (nullable: 3 values): the partitions whose Louvain draws, and
    // those whose next k-means, were scheduled before their SimplePPT (on the helper thread, or on the calling
    // thread without one; a k-means scheduled after draws that fail does not run), and the helper threads
    // that started.
    int64_t* helper_tasks = nullptr;
    // A test hook (monocle3_cuda_exact_decides): from 1 on, the exact path decides SimplePPT of every
    // partition that runs it on the engine at that iteration, as at a zero pivot (0: never forced).
    int64_t exact_decides_at = 0;
};

// Whether SimplePPT of a partition of m cells and K principal points runs with the exact host
// arithmetic: when Monocle 3 with a multi-threaded OpenBLAS computes it with the arithmetic of one
// thread, so that the floating-point order of R does not vary there. OpenBLAS (0.3.33 and 0.3.34, the
// SkylakeX and Cooperlake kernels of the exact path) computes a dgemm of untransposed operands with
// M N K <= 100^3 in its small-matrix kernel on the calling thread (the small-matrix permit of
// interface/gemm.c comes before the choice of threads; the products of SimplePPT are of that form:
// X^T C and X P have M N K = 2 m K, C^T C and the update B Q^-1 have 2 K^2), and dgesv on one thread
// for n^2 < 10000.
constexpr bool host_simpleppt(int64_t m, int64_t K) {
    return 2 * m * K <= 1000000 && 2 * K * K <= 1000000 && K * K < 10000;
}

// The reasons for which simpleppt_device leaves SimplePPT of a partition to the exact path (the first that
// holds in the order of its checks is given).
enum class ExactReason {
    none = 0,
    center_update = 1,   // a zero pivot, the condition threshold or a non-finite B (solve_tree_system)
    cells = 2,           // the squared norms of the cells come near the overflow (near_overflow, margin 2)
    points = 3,          // those of the points of an iteration are not finite or come near the overflow
    device_status = 4,   // a status of the steps on quantities of the CUDA path (not internal_error or
                         // invalid_argument, which are returned)
    test_switch = 5,     // the iteration of the test switch DeviceSettings::exact_decides_at
    parameters = 6       // sigma <= 0 (the soft assignment of the engine does not take it) or gamma <= 0 (the
                         // center update along the tree and the bound of the points need it positive)
};

// SimplePPT with the soft assignment on the engine: the iteration, the stopping rule and the
// rejections of tnx_traj::ppt::simpleppt, with the linear system of the center update solved
// by elimination along its spanning tree (solve_tree_system). out->assignment stays empty.
// tree_edges (nullable) gets the edges of the final spanning tree (first < second). For the reasons of
// ExactReason, *exact_decides is set, *reason (nullable) gets the reason, and the function returns ok at
// once: the caller runs SimplePPT of the partition on the exact path. Its checks, in order:
//  - before the first step: sigma and gamma (parameters), then the cells (eight times their largest squared
//    norm, times 1 + 2^-50, cells);
//  - in each iteration: the points at its start (four times their largest squared norm on the first, C0;
//    eight times later; points), the status of the tree step from the second iteration on (device_status),
//    the objective (an iteration that converges ends there; a single point gets its reference error), the
//    status of the soft assignment and that of the center update (device_status), the decision of the center
//    update (center_update), the test switch decide_at (iterations from 1 on, 0 never; test_switch);
//  - after the last iteration, when the iterations run out: the points of the last center update (points).
// internal_error and invalid_argument are returned, and so are the statuses of the input checks, of the tree
// step on C0 and the reference error of a single point (those of the exact path). blas: the BLAS of the
// exact path (with the pieces of its level-3 driver), which forms the tail of C^T C (ProductTail).
Status simpleppt_device(Engine& engine, const double* X, int64_t m, const double* C0, int64_t K,
                        const tnx_traj::ppt::PptParams& params, tnx_traj::ppt::PptResult* out,
                        Diagnostics* diagnostics, std::vector<TreeEdge>* tree_edges, bool* exact_decides,
                        int64_t decide_at, const tnx_traj::ppt::BlasLapack& blas, ExactReason* reason = nullptr);

// The center update of SimplePPT, C = B Q^-1 with Q = 2 (diag(degree) - W) + gamma diag(col_p),
// for the forest W of the edges `tree` (first < second, no repeated edge): Gaussian
// elimination of Q along the forest (leaves first), which Q, a diagonally dominant matrix,
// needs no pivoting for. B is 2 x K and C 2 x K (column-major). A non-finite Q -> unsupported;
// W not a forest -> internal_error. *exact_decides is set (C not written) where the decision
// belongs to the exact path: a zero pivot, a reciprocal condition number in the 1-norm below
// 2^-40 (Hager's estimate of the norm of the inverse, with solves along the forest: within 2^12
// of the threshold 2^-52 of the exact path, whose estimate differs in rounding), or a non-finite B
// (which the exact path rejects in its product).
Status solve_tree_system(const std::vector<TreeEdge>& tree, const double* col_p, int64_t K, double gamma,
                         const double* B, double* C, bool* exact_decides);

// ---- Checks for the tests: one step of the CUDA path and the same step of the exact path on the
// same input (tests/test_monocle3_cuda.py, through monocle3_cuda_step_check).
struct StepCheck {
    std::vector<int64_t> a, b;      // integer outputs of the two forms
    std::vector<double> x, y;       // real outputs of the two forms
    Status status_a = Status::ok, status_b = Status::ok;
    std::string message_a, message_b;
};
// The spanning forest of SimplePPT for the points C (2 x K): a = the forest of the CUDA path, b = that of
// the exact path (simpleppt.cpp: its cost matrix transposed in place and tnx_traj::mst on the row-major
// form), edges as (first, second) pairs, sorted; x = {the form that gave the forest of a (1 the engine, its
// forest the only minimal one; 0 the heap of tnx_traj::mst simulated on the costs, equal weights deciding;
// 3 tnx_traj::mst on the dense matrix of the costs; 2 the cost matrix of the exact path, norms near the
// overflow; -1 none, a status before any form, norms that are not finite among them), then the weights of a in
// the order of its pairs};
// y = {1 when the exact path took the level-3 driver, then the weights of b in the order of its pairs}.
void check_spanning_tree(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* C, int64_t K,
                         StepCheck* out);
// SimplePPT of the cells X (2 x m) from the points C0 (2 x K) with `params` (maxiter, eps, gamma, sigma) and
// the test switch decide_at (0: unset): status_a, message_a, a = {1 when the exact path decides
// (simpleppt_device), the ExactReason}, x = the centers of the CUDA path (2 x K, when it did not leave them
// to the exact path); status_b, message_b, y = those of tnx_traj::ppt::simpleppt on one thread.
void check_simpleppt(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* X, int64_t m,
                     const double* C0, int64_t K, const tnx_traj::ppt::PptParams& params, int64_t decide_at,
                     StepCheck* out);
// The soft assignment of SimplePPT for the cells X (2 x m) and the points C (2 x K): x = the sums of the
// engine (col_p, X P as 2 x K, log_total), a = its two finiteness flags; y, b = the same in binary64
// computed cell by cell on the host (log_total with the binary80 sum of the exact path).
void check_soft_assign(Engine& engine, const double* X, int64_t m, const double* C, int64_t K, double sigma,
                       StepCheck* out);
// The nearest points of the cells (embedding: cells x 2, column-major) among the points Y (2 x K) of
// their group (point_group, cell_group): a = the places of the engine, b = the first minimum in list
// order of the Euclidean distance of the exact path (host).
void check_nearest_points(Engine& engine, const double* embedding, int64_t cells, const double* Y, int64_t K,
                          const std::vector<int64_t>& point_group, const std::vector<int64_t>& cell_group,
                          StepCheck* out);
// The largest edge of a minimum spanning forest of the Euclidean distances of the points C (2 x K):
// x = the engine, y = a dense Prim on the host.
void check_largest_edge(Engine& engine, const double* C, int64_t K, StepCheck* out);
// The exact nearest cells of the opt-in (Engine::exact_neighbors) for the cells X (2 x m), k each: a, x = the
// one-based neighbors and distances of the engine (m x k column-major), b, y = those of all pairs on the host,
// in increasing (binary32 squared distance of the Annoy index, cell) order.
void check_exact_search(Engine& engine, const double* X, int64_t m, int64_t k, StepCheck* out);
// The costs of SimplePPT for the points C (2 x K), entry (r, c) for r >= c, of the CUDA path (the weights of
// the engine, Engine::pair_costs, for (r, c) and (c, r), and tree_cost on the host) against the cost matrix of
// the exact path (simpleppt.cpp, its BLAS): a = the (r, c) where the engine differs, b = those where the host
// differs (the first 100 each), x = {the entries compared, the entries where the engine differs, where the
// host differs, where the FMA chain without the tail differs, the entries of the tail rows where the costs of the
// two products summed apart and of the chain differ}, y = {1 when the exact path took the level-3 driver, the
// first tail row, the tail rows}.
void check_costs(Engine& engine, const tnx_traj::ppt::BlasLapack& blas, const double* C, int64_t K, StepCheck* out);
// The loop closure of a partition (C: 2 x K, the spanning forest `tree`, the k-means cluster of each of m
// cells, the one-based connection edges, the ratios and qval of `s`): x, status_a, message_a = the dense loop
// tree (K x K) of connect_tips_device; y, status_b, message_b = that of connect_tips_with_graph of the exact
// path.
void check_connect_tips(Engine& engine, const double* C, int64_t K, const std::vector<TreeEdge>& tree,
                        const std::vector<int32_t>& kmeans_cluster,
                        const std::vector<std::pair<int32_t, int32_t>>& connection_edges, int64_t m,
                        const ExactSettings& s, StepCheck* out);
// The projection and ordering for the principal graph of the points Y (2 x K, names Y_1..Y_K, the zero-based
// edges `edges`), the embedding (cells x 2), the partition of each cell and the root cells: x, a, status_a,
// message_a = the pseudotime, the closest vertices and the warnings (then the message, one per line) of
// project_graph_and_order_device; y, b, status_b, message_b = those of project_graph_and_order.
void check_projection(Engine& engine, const double* Y, int64_t K, const std::vector<std::pair<int64_t, int64_t>>& edges,
                      const double* embedding, int64_t cells, const std::vector<int32_t>& partitions,
                      const std::vector<int64_t>& roots, StepCheck* out);
// The self searches of the Annoy indices of several partitions (X[p]: 2 x m[p]), min(k, m[p]) neighbors:
// a, x = the indices built here and searched on the engine (one call); b, y = the library index
// and the host search of the exact path. Partitions one after another, m x k each, column-major.
void check_annoy_search(Engine& engine, const std::vector<const double*>& X, const std::vector<int64_t>& m,
                        int64_t k, StepCheck* out);
// The center update for the forest `tree` (K points): x, status_a = solve_tree_system, a = {1} when it
// leaves the update to the exact path; y, status_b, message_b = the dense update of the exact path
// (matrix_inverse, matrix_product).
void check_tree_solve(const tnx_traj::ppt::BlasLapack& blas, const std::vector<TreeEdge>& tree,
                      const double* col_p, int64_t K, double gamma, const double* B, StepCheck* out);
// The candidate tip connections of connect_tips: a = the sparse form of the CUDA path (status_a
// unsupported where it does not apply), b = select_tip_connections on compute_partition_stats;
// pairs flattened, then the zero flag.
void check_tip_connections(int64_t vertex_count, const std::vector<std::pair<int32_t, int32_t>>& edges,
                           const std::vector<int32_t>& membership, const std::vector<char>& tip, double qval,
                           StepCheck* out);
// The k-means of a partition (X: 2 x m, k centers, the state of `seed`): a = the clusters of the
// CUDA path (the initial assignment on the engine and the pruned scan, InitialAssignment), b = the
// clusters of the exact path (host assignment, full scan); x, y the centers.
void check_kmeans_scan(Engine& engine, const double* X, int64_t m, int64_t k, int32_t seed, StepCheck* out);

// learn_graph + order_cells (the arguments of run_exact_with_louvain) with the stages on the
// engine. *state ends at the generator state after learn_graph, as in the exact path, when
// settings.final_state and settings.louvain_draws hold (or close_loop is off); otherwise the
// skipped draws leave it short of that state.
Status run_device(Engine& engine, const double* embedding, int64_t cells,
                  const std::vector<int32_t>& clusters, const std::vector<int32_t>& partitions,
                  const std::vector<int64_t>& roots, tnx_traj::reference_rng::RngState* state,
                  const DeviceSettings& settings, ExactResult* out, Diagnostics* diagnostics,
                  const std::vector<std::string>* cell_names);

}  // namespace tnx_traj::mgraph::device
