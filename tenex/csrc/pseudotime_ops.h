// Declarations of the tenex.pseudotime operators. Each operator has a CPU
// implementation (pseudotime.cpp) and a CUDA implementation
// (pseudotime_cuda.cu) that return bit-identical results.

#pragma once

#include <torch/extension.h>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "trajectory/common/coordinate_range.h"

namespace tnx_pt {

struct KnnOptions {
    int64_t k_heap;        // neighbors kept by scikit-learn (Scanpy: n_neighbors + 1)
    int64_t n_out;         // neighbors returned (Scanpy: n_neighbors)
    int64_t n_cand;        // float32 candidates rescored exactly (GPU)
    int64_t ddot_kernel;   // bit 0: 0 SkylakeX, 1 Haswell; bits 1-2: tail (openblas_dot_tail)
    bool on_y;             // scikit-learn strategy parallel_on_Y (else parallel_on_X)
    int64_t n_threads;     // OpenMP threads of scikit-learn (parallel_on_Y)
    int64_t chunk_size;    // pairwise_dist_chunk_size of scikit-learn
    int64_t sort_variant;  // simultaneous_sort: 1 introsort (>= 1.9), 0 quicksort (< 1.9)
    int64_t metric;        // 0 brute force of scikit-learn, 1 brute force with the tree distance (kd_rdist)
};

// returns (indices int64 [n, n_out], distances float32 [n, n_out],
//          squared distances float64 [n, n_out], stats int64 [3],
//          rows with tied distances int64 [n_tie])
// stats: rows rescored by a full scan, rows with tied distances (replayed
//        for the brute force), candidates per row actually used
using KnnResult = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;
KnnResult knn_cpu(const torch::Tensor& X, const KnnOptions& opt);
// The row scan that knn_cpu replaces (one row at a time against every point);
// the same result. Diagnostic binding knn_cpu_rowwise.
KnnResult knn_cpu_rowwise(const torch::Tensor& X, const KnnOptions& opt);
KnnResult knn_cuda(const torch::Tensor& X, const KnnOptions& opt);
// Error text of knn_cpu and knn_cuda for a squared row norm outside the range of
// trajectory/common/coordinate_range.h. Inside the range every pair value is finite.
inline std::string knn_range_message(int64_t d) {
    return tnx_traj::squared_length_message("kNN", "the squared norm of a row",
                                            tnx_traj::largest_squared_norm(d),
                                            "Shift or rescale the coordinates.");
}

// The kNN distances are float32: a distance above the float32 range (about 3.4e38) has no
// output value. Raises ValueError for such a distance (the indices are right, the distance is
// not).
inline void require_float32_distances(const torch::Tensor& distances) {
    TORCH_CHECK_VALUE(distances.numel() == 0 || torch::isfinite(distances).all().item<bool>(),
                      "kNN: a distance exceeds the float32 range of the output distances (about "
                      "3.4e38). Shift or rescale the coordinates.");
}

torch::Tensor row_norms_cpu(const torch::Tensor& X, int64_t ddot_kernel);
torch::Tensor row_norms_cuda(const torch::Tensor& X, int64_t ddot_kernel);

// Static schedule of numba for a 2-D parfor (gufunc_scheduler.cpp, numba,
// BSD-2-Clause, notice in third_party/numba): for each
// of n_threads workers its block [row0, row1] x [col0, col1] (inclusive;
// row0 > row1 for an idle worker), flattened to 4 values per worker.
std::vector<int64_t> numba_schedule_2d(int64_t rows, int64_t cols, int64_t n_threads);

std::tuple<torch::Tensor, torch::Tensor>
smooth_knn_cpu(const torch::Tensor& dist, double target, int64_t n_iter,
               double local_connectivity, bool fused_exp, int64_t numba_threads);
std::tuple<torch::Tensor, torch::Tensor>
smooth_knn_cuda(const torch::Tensor& dist, double target, int64_t n_iter,
                double local_connectivity, bool fused_exp, int64_t numba_threads);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fuzzy_graph_cpu(const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& sigma,
                const torch::Tensor& rho, double mix_ratio, bool fused_exp);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
fuzzy_graph_cuda(const torch::Tensor& idx, const torch::Tensor& dist, const torch::Tensor& sigma,
                 const torch::Tensor& rho, double mix_ratio, bool fused_exp);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
transitions_sym_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                    const torch::Tensor& data);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
transitions_sym_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                     const torch::Tensor& data);

torch::Tensor csr_matvec_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                             const torch::Tensor& data, const torch::Tensor& x);
torch::Tensor csr_matvec_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                              const torch::Tensor& data, const torch::Tensor& x);

// Residual norms ||A v - lambda v|| (float64) of the eigenpairs (evals, columns of evecs, both
// float32) of a float32 CSR matrix, with the order of eigen_residual_lane (pseudotime_common.h).
torch::Tensor eigen_residual_norms_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                                       const torch::Tensor& data, const torch::Tensor& evals,
                                       const torch::Tensor& evecs);
torch::Tensor eigen_residual_norms_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                                        const torch::Tensor& data, const torch::Tensor& evals,
                                        const torch::Tensor& evecs);

// Leading-magnitude eigenpairs of a real symmetric CUDA CSR matrix.  The
// implementation is a fully reorthogonalized Lanczos/Rayleigh-Ritz solver in
// pseudotime_cuda.cu.  All Krylov vectors and reductions remain on the GPU;
// the third return value is the Ritz residual estimate of each returned pair.
// The device memory check of the CUDA Lanczos solver (eigensolver='lanczos'): ValueError when the
// Krylov basis of a run with subspace argument `subspace` (lanczos_cuda_first_subspace for the first
// run of symmetric_eigen_cuda) does not fit the device memory available now.
int64_t lanczos_cuda_subspace(int64_t n, int64_t n_components, int64_t subspace_dim);
int64_t lanczos_cuda_first_subspace(int64_t n, int64_t subspace_dim);
// (syevd_doubles: the workspace of the eigendecomposition of the projected matrix that cuSOLVER gives, or -1 for
// the 1 + 6 m + 2 m^2 of LAPACK dsyevd before the handles exist)
void require_lanczos_cuda_room(int64_t n, int64_t n_components, int64_t m, c10::DeviceIndex device,
                               int64_t syevd_doubles = -1);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_cuda(const torch::Tensor& indptr, const torch::Tensor& indices,
                     const torch::Tensor& data, int64_t n_components,
                     int64_t seed, int64_t subspace_dim);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_cpu(const torch::Tensor& indptr, const torch::Tensor& indices,
                    const torch::Tensor& data, int64_t n_components,
                    int64_t seed, int64_t subspace_dim);

// PAGA v1.2 cluster connectivity and its maximum-connectivity spanning
// forest, computed directly from the exact kNN rows on CUDA. Returns dense
// (cluster x cluster) connectivities, the symmetric forest, and cluster sizes.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
paga_connectivities_cuda(const torch::Tensor& indices,
                         const torch::Tensor& distances,
                         const torch::Tensor& labels,
                         int64_t n_clusters);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
paga_connectivities_cpu(const torch::Tensor& indices,
                        const torch::Tensor& distances,
                        const torch::Tensor& labels,
                        int64_t n_clusters);

torch::Tensor components_cpu(const torch::Tensor& indptr, const torch::Tensor& indices);
torch::Tensor components_cuda(const torch::Tensor& indptr, const torch::Tensor& indices);

torch::Tensor dpt_cpu(const torch::Tensor& evals, const torch::Tensor& evecs, int64_t root,
                      const torch::Tensor& labels);
// The bytes of the workspace of the maximum that dpt_cuda takes for n cells on `device`.
size_t dpt_max_workspace_bytes(int64_t n, const c10::Device& device);
torch::Tensor dpt_cuda(const torch::Tensor& evals, const torch::Tensor& evecs, int64_t root,
                       const torch::Tensor& labels);

// Whether a representation contains a nonfinite value, and whether any row
// differs from the first (used to reject constant embeddings).
std::pair<bool, bool> validate_representation_cpu(const torch::Tensor& x);
std::pair<bool, bool> validate_representation_cuda(const torch::Tensor& x);

// Scanpy view of the neighbors: the distance of each cell to itself set to
// zero, and the float64 distances (float32 values for float32 input, the
// float64 square roots for float64 input)
std::tuple<torch::Tensor, torch::Tensor> scanpy_post_cpu(const torch::Tensor& idx, const torch::Tensor& dist,
                                                         const torch::Tensor& d2, bool is_f32, bool zero_self);
std::tuple<torch::Tensor, torch::Tensor> scanpy_post_cuda(const torch::Tensor& idx, const torch::Tensor& dist,
                                                          const torch::Tensor& d2, bool is_f32, bool zero_self);

// np.add.reduce of a contiguous float64 array (pairwise summation)
double npy_sum_cpu(const torch::Tensor& x);
double npy_sum_cuda(const torch::Tensor& x);

torch::Tensor expf_cpu(const torch::Tensor& x, bool fused);
torch::Tensor expf_cuda(const torch::Tensor& x, bool fused);
torch::Tensor exp_cpu(const torch::Tensor& x, bool fused);
torch::Tensor exp_cuda(const torch::Tensor& x, bool fused);
// correctly rounded square root of float64 (the vectorized torch.sqrt of the
// CPU is not)
torch::Tensor dsqrt_cpu(const torch::Tensor& x);
torch::Tensor dsqrt_cuda(const torch::Tensor& x);

// Slingshot trajectory inference from a low-dimensional representation and
// contiguous cluster codes. The complete iteration is entered once from
// Python. Cell-scale arrays remain on the input device. The returned tensors
// are pseudotimes, curve weights, padded lineage cluster paths, path lengths,
// MST edges, fitted curves, squared projection distances, iteration count,
// and seven cluster-geometry diagnostic tensors.
std::vector<torch::Tensor>
slingshot_native(const torch::Tensor& x, const torch::Tensor& labels,
                 int64_t n_clusters, int64_t start_cluster,
                 int64_t curve_points, int64_t max_iterations,
                 double threshold, int64_t singular_policy);

// Endpoint-constrained variant corresponding to Slingshot's end.clus. The
// entry point above serves callers without endpoints.
std::vector<torch::Tensor>
slingshot_native_endpoints(const torch::Tensor& x,
                           const torch::Tensor& labels,
                           int64_t n_clusters, int64_t start_cluster,
                           const torch::Tensor& end_clusters,
                           int64_t curve_points, int64_t max_iterations,
                           double threshold, int64_t singular_policy);

// The computed shrinkage profile of the curve stage (host, float64, 2 x 512): row 0 the
// survival values, row 1 the unit grid.
torch::Tensor slingshot_shrinkage_profile_native();

// Option-complete hard-label curve-fitting entry points. The graph and output
// tensors are identical to the default entry points above. shrinkage_survival: the 512
// survival values of the shrinkage profile (float64), or an empty tensor for the computed
// profile.
std::vector<torch::Tensor>
slingshot_native_options(
    const torch::Tensor& x, const torch::Tensor& labels,
    int64_t n_clusters, int64_t start_cluster, int64_t curve_points,
    int64_t max_iterations, double threshold, int64_t singular_policy,
    bool reweight, bool reassign, bool allow_breaks, double stretch,
    double shrink, double spline_df, double spline_tolerance,
    int64_t extend_mode, int64_t distance_method, bool use_median,
    const torch::Tensor& start_clusters, int64_t omega_mode,
    double omega, double omega_scale, const torch::Tensor& shrinkage_survival);

std::vector<torch::Tensor>
slingshot_native_endpoints_options(
    const torch::Tensor& x, const torch::Tensor& labels,
    int64_t n_clusters, int64_t start_cluster,
    const torch::Tensor& end_clusters, int64_t curve_points,
    int64_t max_iterations, double threshold, int64_t singular_policy,
    bool reweight, bool reassign, bool allow_breaks, double stretch,
    double shrink, double spline_df, double spline_tolerance,
    int64_t extend_mode, int64_t distance_method, bool use_median,
    const torch::Tensor& start_clusters, int64_t omega_mode,
    double omega, double omega_scale, const torch::Tensor& shrinkage_survival);

std::vector<torch::Tensor>
slingshot_native_membership_options(
    const torch::Tensor& x, const torch::Tensor& membership,
    const torch::Tensor& excluded_clusters,
    int64_t n_clusters, int64_t start_cluster,
    const torch::Tensor& end_clusters, int64_t curve_points,
    int64_t max_iterations, double threshold, int64_t singular_policy,
    bool reweight, bool reassign, bool allow_breaks, double stretch,
    double shrink, double spline_df, double spline_tolerance,
    int64_t extend_mode, int64_t distance_method, bool use_median,
    const torch::Tensor& start_clusters, int64_t omega_mode,
    double omega, double omega_scale, const torch::Tensor& shrinkage_survival);

// Diagnostic dense-membership preprocessing and weighted covariance. Returns
// stored membership, topology membership, observed rows, weighted centers,
// weight sums, Cooperlake-compatible covariance, and table minimum frequency.
std::vector<torch::Tensor> slingshot_soft_geometry_diagnostic_native(
    const torch::Tensor& x, const torch::Tensor& membership);
torch::Tensor slingshot_openblas_dsyrk_diagnostic_native(
    const torch::Tensor& x);

// Diagnostic Slingshot graph-stage entry point. Returns MST edges in catalog
// order, as the cluster tree of Slingshot 2.20.0 lists them, and original edge
// IDs in Prim acceptance order.
std::tuple<torch::Tensor, torch::Tensor>
slingshot_mst_compat_native(const torch::Tensor& distances,
                            const torch::Tensor& end_clusters);

// Diagnostic reference covariance helpers. The solve returns scaled distance,
// reciprocal 1-norm condition number, and the full dgesv inverse. Geometry
// returns centers, counts, raw and floored distances, reciprocal condition
// numbers, regularized-pair flags, and the covariance rule code.
std::string slingshot_reference_lapack_provider_native();
// First principal component of the rows of a single-cluster lineage on the device of the
// rows: (standard deviation, loading, singular values, VT); the last two only with full.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_principal_component_native(const torch::Tensor& rows, bool full);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_reference_solve_native(const torch::Tensor& matrix,
                                 const torch::Tensor& delta);
std::vector<torch::Tensor>
slingshot_cluster_geometry_native(const torch::Tensor& x,
                                  const torch::Tensor& labels,
                                  int64_t n_clusters,
                                  int64_t singular_policy);
// Cluster distances of given centers (K x d) and covariances (K x d x d) on the device of the
// centers, with the code of the Slingshot path (tenex/csrc/slingshot_geometry): kind 0 the
// reference covariance solve, 1 the regularized policy (counts: cells of each cluster), 2 the
// Euclidean distance with finite results required, 3 the Euclidean distance without a check.
// Returns raw and floored distances, reciprocal condition numbers and regularized-pair flags.
std::vector<torch::Tensor>
slingshot_cluster_distances_native(const torch::Tensor& centers,
                                   const torch::Tensor& covariance,
                                   const torch::Tensor& counts, bool full,
                                   int64_t kind);

// Diagnostic Slingshot entry point. The first eight tensors are identical to
// slingshot_native. The remaining tensors retain iteration states and must not
// be requested for atlas-scale production runs.
std::vector<torch::Tensor>
slingshot_trace_native(const torch::Tensor& x, const torch::Tensor& labels,
                       int64_t n_clusters, int64_t start_cluster,
                       int64_t curve_points, int64_t max_iterations,
                       double threshold);

std::vector<torch::Tensor>
slingshot_trace_options_native(
    const torch::Tensor& x, const torch::Tensor& labels,
    int64_t n_clusters, int64_t start_cluster, int64_t curve_points,
    int64_t max_iterations, double threshold, bool reweight,
    bool reassign, bool allow_breaks);

std::vector<torch::Tensor>
slingshot_trace_endpoints_options_native(
    const torch::Tensor& x, const torch::Tensor& labels,
    int64_t n_clusters, int64_t start_cluster,
    const torch::Tensor& end_clusters, int64_t curve_points,
    int64_t max_iterations, double threshold, int64_t singular_policy,
    bool reweight, bool reassign, bool allow_breaks);

// Diagnostic nearest-segment choice. Returns the selected segment and the
// squared-distance margin between the nearest and second-nearest segments.
std::tuple<torch::Tensor, torch::Tensor>
slingshot_project_diagnostics_native(const torch::Tensor& x,
                                     const torch::Tensor& curve,
                                     double stretch);

torch::Tensor slingshot_interpolate_tie_means_native(
    const torch::Tensor& x, const torch::Tensor& y,
    const torch::Tensor& xout);

torch::Tensor slingshot_bspline_basis_native(const torch::Tensor& x,
                                             const torch::Tensor& knots,
                                             int64_t degree);

torch::Tensor slingshot_smoothing_spline_banded_native(
    const torch::Tensor& lambda, const torch::Tensor& y,
    const torch::Tensor& weights);

torch::Tensor slingshot_smoothing_spline_options_native(
    const torch::Tensor& lambda, const torch::Tensor& y,
    const torch::Tensor& weights, double target_df,
    double pooling_tolerance);

// Diagnostic binary80 operations used to compare the CUDA arithmetic against the
// x87 reference contract. Arithmetic columns are add, subtract, multiply,
// and divide; prefix returns the sequentially rounded cumulative sum.
torch::Tensor slingshot_ext80_arithmetic_native(
    const torch::Tensor& left, const torch::Tensor& right);
torch::Tensor slingshot_ext80_prefix_native(const torch::Tensor& values);
torch::Tensor slingshot_weight_quantiles_native(const torch::Tensor& distances,
                                                const torch::Tensor& weights, int64_t pieces);
torch::Tensor slingshot_curve_loss_native(const torch::Tensor& distances,
                                          const torch::Tensor& weights, int64_t part_rows);

// Deterministic hard-label moments for the Slingshot covariance rule. Labels
// are stably segmented on device, so each cluster is accumulated in original
// row order without materializing cell-scale coordinates on the host. Returns
// centers, sample covariance matrices, and observed counts.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_cluster_moments_cuda(const torch::Tensor& x,
                               const torch::Tensor& labels,
                               int64_t n_clusters);

// Direct NVIDIA linear algebra (cuSOLVER, cuBLAS) as diagnostic entry points. They
// do not make the whole trajectory controller device-only.
torch::Tensor slingshot_pc1_displacement_cuda(const torch::Tensor& x);
// Standard deviation (element 0) and direction (elements 1..d) of the same component.
torch::Tensor slingshot_pc1_components_cuda(const torch::Tensor& x);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_covariance_distances_cuda(const torch::Tensor& centers,
    const torch::Tensor& covariance, const torch::Tensor& counts,
    bool full, bool regularized);
std::vector<torch::Tensor> slingshot_nvidia_linalg_diagnostic_native(
    const torch::Tensor& x, const torch::Tensor& labels, int64_t clusters,
    int64_t root, int64_t points, int64_t iterations, double threshold, int64_t policy);

// Device-resident dense-membership preprocessing and weighted geometry for
// Slingshot.  Reductions accumulate in binary80 in input row order, which
// matches the reference results, while the covariance kernel reproduces the
// accumulation order of the OpenBLAS 0.3.34 Cooperlake DSYRK kernel, as used
// for the reference results.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_prepare_soft_membership_cuda(
    const torch::Tensor& membership, int64_t n_clusters);
std::tuple<torch::Tensor, torch::Tensor>
slingshot_weighted_centers_cuda(const torch::Tensor& x,
                                const torch::Tensor& membership);
int64_t slingshot_soft_table_min_frequency_cuda(
    const torch::Tensor& membership, const torch::Tensor& observed);
torch::Tensor slingshot_soft_covariance_cuda(
    const torch::Tensor& x, const torch::Tensor& topology_membership,
    const torch::Tensor& centers, const torch::Tensor& weight_sums);
torch::Tensor slingshot_openblas_dsyrk_cuda(const torch::Tensor& x);

// Stable ascending order of a finite vector (negative values and signed zeros included)
// on the originating CUDA device.
torch::Tensor slingshot_stable_nonnegative_order_cuda(
    const torch::Tensor& values);
// The device blocks that slingshot_stable_nonnegative_order_cuda allocates for `count` float64 values: the original
// and the sorted order (int64), the sorted values and the temporary storage of the sort (a host-side size query).
std::vector<int64_t> slingshot_stable_order_blocks(int64_t count);
// The ordered 64-bit key of a float64 value is the key by which that order sorts it (the sign bit
// flipped for a positive value, every bit flipped for a negative one, -0 taken as +0).
// Histogram (256 int64 counts on the host) of byte `depth` (0 = the highest) of the keys of the
// entries of a contiguous CUDA float64 tensor whose `depth` higher bytes equal `prefix`.
torch::Tensor slingshot_ordered_key_histogram_cuda(
    const torch::Tensor& values, int64_t depth, int64_t prefix);
// The entries of an n x L matrix taken in lineage-major order (e = l n + i) whose ordered key lies in [lo, hi] (bit
// patterns of unsigned 64-bit keys) are found in tiles of consecutive e: slingshot_ordered_key_tiles(n L) tiles, whose
// counts slingshot_ordered_key_tile_counts_cuda writes (int64, one for each tile, of a contiguous CUDA float64
// matrix). From these counts and their inclusive running sums `ends`, slingshot_ordered_key_tile_select_cuda writes the
// e (increasing) of the entries of ranks first to first + positions.numel() - 1 among them to `positions` (int64).
int64_t slingshot_ordered_key_tiles(int64_t entries);
void slingshot_ordered_key_tile_counts_cuda(const torch::Tensor& values, int64_t lo, int64_t hi,
                                            torch::Tensor& counts);
void slingshot_ordered_key_tile_select_cuda(const torch::Tensor& values, int64_t lo, int64_t hi,
                                            const torch::Tensor& counts, const torch::Tensor& ends, int64_t first,
                                            torch::Tensor& positions);
std::tuple<torch::Tensor, torch::Tensor> slingshot_curve_accessors_cuda(
    const torch::Tensor& raw_pseudotime, const torch::Tensor& weights);
torch::Tensor slingshot_reference_linspace_cuda(
    const torch::Tensor& reference, double from, double to, int64_t count);
torch::Tensor slingshot_curve_mean_cuda(const torch::Tensor& stacked);
torch::Tensor slingshot_ext80_arithmetic_cuda(
    const torch::Tensor& left, const torch::Tensor& right);
torch::Tensor slingshot_ext80_prefix_cuda(const torch::Tensor& values);

// slingCurveWeights(as.probs=TRUE) and slingAvgPseudotime-compatible
// accessors. Row reductions accumulate in binary80 (x87 long double on CPU,
// software binary80 on CUDA), which matches the reference results.
std::tuple<torch::Tensor, torch::Tensor> slingshot_curve_accessors_native(
    const torch::Tensor& raw_pseudotime, const torch::Tensor& weights);
torch::Tensor slingshot_probability_weights_native(
    const torch::Tensor& raw_pseudotime, const torch::Tensor& weights);
torch::Tensor slingshot_average_pseudotime_native(
    const torch::Tensor& raw_pseudotime, const torch::Tensor& weights);

// Monocle 3 SimplePPT principal graph from a UMAP embedding. The operation
// implements k-means initialization, soft assignment, alternating center and
// MST updates, projection onto the principal graph, and graph-geodesic
// pseudotime without materializing intermediate arrays in Python. Returns
// pseudotime, principal points, graph edges, closest graph edges, projection
// fractions, squared projection distances, objective values, and iteration
// count.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
monocle3_principal_graph_native(const torch::Tensor& x, int64_t root,
                               int64_t n_nodes, int64_t kmeans_iterations,
                               int64_t max_iterations, double eps,
                               double gamma, double sigma);

// The same algorithm with memory O(N D + K D) plus one tile instead of the N x K and K x K
// matrices: passes over the cells on the CPU or one GPU in tiles of whole 256-cell chunks,
// a spanning tree computed from the principal points, and a tree-structured solve
// (tiled_principal_graph.h). The bits do not depend on the device, the GPU model or
// tile_cells (0 = automatic, else a multiple of 256).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
monocle3_principal_graph_tiled_native(const torch::Tensor& x, int64_t root,
                                      int64_t n_nodes, int64_t kmeans_iterations,
                                      int64_t max_iterations, double eps,
                                      double gamma, double sigma, int64_t tile_cells);

// Spanning tree of points under the squared Euclidean distance (host), with equal weights
// resolved by vertex index as the tiled path does: edges (E x 2, increasing pairs) and weights.
std::tuple<torch::Tensor, torch::Tensor> principal_points_tree_native(const torch::Tensor& points,
                                                                       bool use_engine);

// Step-level Slingshot compatibility operators used by the reference comparisons.
// They reproduce the curve projection of Slingshot (nearest point of the
// polygonal curve, end segments stretched, ties to the first segment) and the
// weighted df=5 smoothing spline that Slingshot uses, without SciPy.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
slingshot_project_native(const torch::Tensor& x, const torch::Tensor& curve,
                         double stretch);
torch::Tensor slingshot_smoothing_spline_native(
    const torch::Tensor& lambda, const torch::Tensor& y,
    const torch::Tensor& weights);

// Complete exact-neighbor DPT and PAGA-DPT paths. The Python wrapper passes
// only scalar configuration and receives final outputs, so no intermediate
// kNN, sparse graph, or eigensolver tensor crosses the Python boundary.
torch::Tensor dpt_pipeline_native(
    const torch::Tensor& x, int64_t root, int64_t n_neighbors,
    int64_t n_components, int64_t n_dcs, int64_t seed,
    int64_t subspace_dim, int64_t n_candidates, int64_t ddot_kernel,
    bool parallel_on_y, int64_t n_threads, int64_t chunk_size,
    int64_t sort_variant, double smooth_target, bool fused_exp,
    int64_t numba_threads, int64_t eigensolver);
// dpt_pipeline_native with every stage output, returned only after the whole
// pipeline has completed: pseudotime, kNN indices, kNN float32 distances,
// UMAP connectivity CSR (indptr, indices, data), symmetric transition CSR,
// and the float32 diffusion eigenvalues and eigenvectors. Same stages and
// eigensolvers as dpt_pipeline_native on every device.
std::vector<torch::Tensor> dpt_pipeline_details_native(
    const torch::Tensor& x, int64_t root, int64_t n_neighbors,
    int64_t n_components, int64_t n_dcs, int64_t seed,
    int64_t subspace_dim, int64_t n_candidates, int64_t ddot_kernel,
    bool parallel_on_y, int64_t n_threads, int64_t chunk_size,
    int64_t sort_variant, double smooth_target, bool fused_exp,
    int64_t numba_threads, int64_t eigensolver);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
paga_dpt_pipeline_native(
    const torch::Tensor& x, const torch::Tensor& labels, int64_t n_clusters,
    int64_t root, int64_t n_neighbors, int64_t n_components,
    int64_t n_dcs, int64_t seed, int64_t subspace_dim,
    int64_t n_candidates, int64_t ddot_kernel, bool parallel_on_y,
    int64_t n_threads, int64_t chunk_size, int64_t sort_variant,
    double smooth_target, bool fused_exp, int64_t numba_threads,
    int64_t eigensolver);
// PAGA-DPT from cluster codes (paga_labels.h) with every stage output:
// pseudotime, PAGA connectivities, forest, cluster sizes, kNN indices, kNN
// float32 distances, kNN float64 distances as Scanpy stores them, UMAP
// connectivity CSR (indptr, indices, data), symmetric transition CSR, and
// the diffusion eigenvalues and eigenvectors. All are produced inside one
// native call; nothing is returned to Python between stages. eigensolver
// selects the diffusion eigensolver as in dpt_pipeline_native (0: native
// SciPy eigsh replay, 1: unrestarted Lanczos; dpt_arnaud_torch.h). With
// details false only the pseudotime is returned; the cluster graph is still
// built because its Scanpy checks apply to every call.
std::vector<torch::Tensor>
paga_pipeline_native(
    const torch::Tensor& x, const torch::Tensor& codes, int64_t n_clusters,
    int64_t root, int64_t n_neighbors, int64_t n_components,
    int64_t n_dcs, int64_t seed, int64_t subspace_dim,
    int64_t n_candidates, int64_t ddot_kernel, bool parallel_on_y,
    int64_t n_threads, int64_t chunk_size, int64_t sort_variant,
    double smooth_target, bool fused_exp, int64_t numba_threads,
    int64_t eigensolver, bool details);

}  // namespace tnx_pt
