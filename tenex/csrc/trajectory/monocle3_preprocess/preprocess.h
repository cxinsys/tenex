// The first steps of the Monocle 3 1.4.27 pathway from raw counts: estimate_size_factors() (as new_cell_data_set calls
// it) and preprocess_cds(method = "PCA" or "LSI"), whose reduced matrix the UMAP step (trajectory/monocle3_cells/)
// takes.
//
// The counts are a cells x genes matrix in compressed rows (row_ptr, col, value: the stored entries of a cell in
// increasing gene order), which holds the same arrays as the genes x cells compressed-column matrix of Monocle. Stored
// zeros are entries like the others (they change the bits of the column statistics, as in the reference).
//
// The results equal those of Monocle 3 1.4.27 in R 4.4.3 with OpenBLAS 0.3.33 at one thread (Cooperlake kernels) and
// libm 2.39 on a CPU with fused multiply-add, bit for bit, on every number of host threads:
//   size factors      the cell totals of the counts rounded half to even, their logarithms, the mean of the
//                     logarithms with x87 sums and one correction pass, its exponential, the quotients (NaN -> 1);
//   normalization     x / sf per stored entry, then log2(y + 1) (norm_method "log"), nothing more ("size_only"), or
//                     the counts as stored ("none"); a pseudo count other than 1 ("log") or 0 ("size_only") makes the
//                     matrix dense: log2(y + p) or y + p in every entry;
//   gene selection    the rows of use_genes (in its order, duplicates repeated), then those whose sequential sum is
//                     finite and not 0;
//   PCA               the binary64 mean and standard deviation of every kept gene (the implicit zeros of a gene
//                     lumped into one term, its stored entries in increasing cell order), then the truncated SVD of
//                     the cells x kept genes matrix, centered and scaled implicitly; scores U d, rotation V, sdev
//                     d / sqrt(max(1, C - 1)), the proportions of the variance of the kept components (x87 sum);
//   LSI               the term frequencies x / s_c (s_c the sequential sum of the kept values of cell c), log1p(tf
//                     1e5), times log(1 + C / n_g) (n_g the cells with a positive value of gene g), the values that
//                     are 0 dropped; the truncated SVD of the cells x kept genes matrix (no centering or scaling);
//                     scores U diag(d) as the DGEMM of R, rotation V, sdev d / sqrt(max(1, C - 1));
//   truncated SVD     the augmented implicitly restarted Lanczos bidiagonalisation (partial_svd.h) from the random
//                     start rnorm(G') after set.seed(2016), with full reorthogonalisation and the small SVD of the
//                     projected matrix by DGESDD of OpenBLAS 0.3.33; a matrix with fewer than 6 cells or kept genes
//                     takes the full SVD instead; the PCA of the dense normalization path runs the variant of the
//                     method that Monocle reaches for a dense matrix (its own products, convergence and restart
//                     rules);
//   generator         the state after the step.
//
// Host only; reentrant. Allocation failures return Status::out_of_memory.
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
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mprep {

// The counts: n_cells x n_genes in compressed rows. col of a row strictly increasing (checked), value finite
// (checked).
struct Counts {
    const int64_t* row_ptr = nullptr;   // n_cells + 1
    const int32_t* col = nullptr;       // gene of each stored entry
    const double* value = nullptr;      // count of each stored entry
    int64_t n_cells = 0;
    int64_t n_genes = 0;
};

// Checks the structure and values of the counts: row_ptr non-decreasing from 0 (all row pointers before any entry is
// read; row_ptr[n_cells] must be the number of stored entries, which the caller checks), col in [0, n_genes) and
// strictly increasing within a row, every value finite. invalid_argument with a message otherwise.
Status check_counts(const Counts& counts, Diagnostics* diagnostics);

// ---------------------------------------------------------------- size factors

enum class SizeFactorMethod : int {
    mean_geometric_mean_total = 0,       // sf_j = t_j / exp(mean(log t))
    mean_geometric_mean_log_total = 1,   // sf_j = log t_j / exp(mean(log log t))
};

struct SizeFactorResult {
    std::vector<double> size_factors;   // n_cells
    std::vector<double> totals;         // the totals of the (rounded) counts of every cell
    std::vector<int64_t> empty_cells;   // cells whose stored counts sum to 0 (the call then fails)
};

// The cell totals (rounded counts with round_exprs) and the size factors. Cells whose (unrounded) counts sum to 0
// fill empty_cells and return invalid_argument: Monocle then keeps no size factors and preprocess_cds stops.
Status estimate_size_factors(const Counts& counts, bool round_exprs, SizeFactorMethod method, int64_t threads,
                             SizeFactorResult* out, Diagnostics* diagnostics);

// The geometric-mean divisor of the size factors from the logarithms of the cell totals (method total) or the
// logarithms of those logarithms (method log_total): exp of their mean (x87 sums, one correction pass).
double geometric_mean_divisor(const double* logs, int64_t n);

// One rounding of a stored count half to even (round_exprs).
inline double round_count(double v) { return std::nearbyint(v); }

// ---------------------------------------------------------------- preprocess_cds

enum class NormMethod : int { log = 0, size_only = 1, none = 2 };
enum class ReductionMethod : int { pca = 0, lsi = 1 };

struct PreprocessSettings {
    ReductionMethod method = ReductionMethod::pca;
    int64_t num_dim = 50;
    NormMethod norm_method = NormMethod::log;
    bool pseudo_count_given = false;
    double pseudo_count = 0.0;
    bool scaling = true;
    bool use_genes_given = false;
    std::vector<int64_t> use_genes;     // zero-based gene rows, in the order of use_genes (duplicates kept)
    int64_t threads = 1;
    bool keep_details = false;          // the normalized values, the start vector, the left vectors
    bool host_plan_checked = false;     // check_host_plan ran before the call (the step does not check again)
    // The kept genes found already (the CUDA path after its gene sums, for the tiny branch on the host): the sparse
    // path then normalizes the entries of these genes only, as it builds the kept matrix, and leaves `normalized` of
    // the result as it is.
    bool kept_given = false;
    std::vector<int64_t> kept;
};

// The effective pseudo count and whether the normalized matrix is dense.
struct Normalization {
    NormMethod method = NormMethod::log;
    double pseudo_count = 1.0;
    bool dense = false;
};
Normalization normalization_of(const PreprocessSettings& settings);

struct PreprocessResult {
    int64_t n_cells = 0, n_kept = 0, k = 0, w = 0;
    ReductionMethod method = ReductionMethod::pca;
    std::vector<double> pca;              // n_cells x k, row-major: the scores (PCA: U d; LSI: U diag(d))
    std::vector<double> rotation;         // n_kept x k, row-major: svd_v
    std::vector<double> sdev;             // k
    std::vector<double> prop_var_expl;    // k (PCA only)
    std::vector<double> center, scale;    // n_kept each (PCA with scaling only)
    std::vector<double> cell_sums;        // LSI: n_cells, the sum of the kept values of every cell (col_sums)
    std::vector<double> gene_cells;       // LSI: n_kept, the cells with a positive value of every kept gene (row_sums)
    std::vector<double> singular_values;  // k
    std::vector<int64_t> genes_kept;      // n_kept zero-based gene rows, in the column order of the SVD
    std::vector<int32_t> rng_state;       // 626 words: the generator after the step
    int64_t restarts = 0, products = 0;
    bool converged = true;
    bool tiny = false;                    // the full SVD of a matrix with fewer than 6 cells or kept genes
    bool dense = false;                   // the dense normalization path
    // with keep_details
    std::vector<double> left_vectors;     // n_cells x k, row-major
    std::vector<double> start_vector;     // n_kept (empty on the tiny branch)
    std::vector<double> normalized;       // sparse: one value per stored entry; dense: n_genes x n_cells row-major
};

// The TF-IDF scale factor of LSI.
constexpr double kLsiScaleFactor = 100000.0;

// preprocess_cds(method = "PCA") of the counts with the given size factors (n_cells values). Errors:
//   invalid_argument  no genes; a size factor that is NaN; fewer than 2 kept genes or 2 cells; a working dimension
//                     above kLargestWorkingDimension (partial_svd.h); a kept gene of zero
//                     standard deviation with scaling (the message names the first ones; Monocle gives NaN results
//                     on the sparse path and stops on the dense path);
//   reference_error   a start vector that the matrix maps to numerically zero (Monocle stops there too);
//   out_of_memory     the host memory that is available does not hold the plan of the step (a message states both);
//   numerical_failure values that are not finite in the projected matrix.
Status preprocess_pca(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      PreprocessResult* out, Diagnostics* diagnostics);

// preprocess_cds(method = "LSI"). Errors as preprocess_pca (no statistics), and invalid_argument where the TF-IDF
// matrix is not finite (a cell whose kept values sum to 0, log1p of a value below -1, a kept gene without positive
// values: Monocle returns NaN results then) and for one component whose singular value d is not in [1, 2) (Monocle
// forms the scores with diag(d), an identity matrix of size floor(d) for a single value, and stops).
Status preprocess_lsi(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      PreprocessResult* out, Diagnostics* diagnostics);

// The checks of the arguments before any work (size_factors may be null when the call makes them): no genes, a size
// factor that is NaN, use_genes outside the genes. invalid_argument with a message.
Status check_arguments(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                       Diagnostics* diagnostics);

// The host plan of the step before any work (the largest of its phases, with the size factors when the call makes
// them): out_of_memory with a message stating the need and the memory available when it does not fit.
Status check_host_plan(const Counts& counts, const PreprocessSettings& settings, bool size_factors_in_call,
                       Diagnostics* diagnostics);

// The bytes of that host plan.
int64_t host_plan_bytes(const Counts& counts, const PreprocessSettings& settings, bool size_factors_in_call);

// The host memory of estimate_size_factors (its temporaries, 40 bytes per cell): out_of_memory with a message when the
// memory available does not hold it.
Status check_size_factor_room(const Counts& counts, Diagnostics* diagnostics);

// preprocess_pca or preprocess_lsi by settings.method.
Status preprocess_cds(const Counts& counts, const double* size_factors, const PreprocessSettings& settings,
                      PreprocessResult* out, Diagnostics* diagnostics);

// ---------------------------------------------------------------- pieces shared with the CUDA path

// The normalized value of a stored count x of a cell with size factor sf on the sparse path.
template <class Log2>
inline double normalized_sparse(double x, double sf, NormMethod method, const Log2& log2_of) {
    if (method == NormMethod::none) return x;
    const double y = x / sf;
    return method == NormMethod::log ? log2_of(y + 1.0) : y;
}

// The kept genes: the rows (all genes, or use_genes in its order) whose sum is finite and not 0. row_sum(g) is the
// sum of gene g.
template <class RowSum>
std::vector<int64_t> kept_genes(const PreprocessSettings& settings, int64_t n_genes, const RowSum& row_sum) {
    std::vector<int64_t> kept;
    const int64_t rows = settings.use_genes_given ? static_cast<int64_t>(settings.use_genes.size()) : n_genes;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t g = settings.use_genes_given ? settings.use_genes[static_cast<size_t>(r)] : r;
        const double s = row_sum(g);
        if (std::isfinite(s) && s != 0.0) kept.push_back(g);
    }
    return kept;
}

// The number of components and the working dimension of the truncated SVD for n_cells x n_kept, with the checks of
// the call (invalid_argument when n_kept or n_cells is below 2) and the warning of a large share of the singular
// values.
Status svd_dimensions(int64_t num_dim, int64_t n_cells, int64_t n_kept, int64_t* k, int64_t* w, Diagnostics* diagnostics);

// The results of the SVD (d: k, U: n_cells x k column-major, V: n_kept x k column-major) as the stored values:
// scores, rotation (both row-major), sdev and the proportions of the variance.
void assemble_results(const std::vector<double>& d, const std::vector<double>& U, const std::vector<double>& V,
                      int64_t n_cells, int64_t n_kept, int64_t k, bool keep_details, PreprocessResult* out);

// The message for the kept genes of zero standard deviation (their zero-based rows, the first ten).
std::string zero_scale_message(const std::vector<int64_t>& genes);

// The host memory of the small SVD of every restart of the truncated SVD with working dimension w (bytes).
int64_t host_small_svd_bytes(int64_t w);
// The host memory of the results of a call (n_cells x k scores, n_kept x k rotation and the vectors) with their copies
// into tensors at the return of the call (bytes).
int64_t host_result_bytes(int64_t n_cells, int64_t n_kept, int64_t k, bool keep_details, bool lsi);

// LSI: the inverse document frequencies log(1 + n_cells / n_g) of the kept genes from the counts n_g of their cells
// with a positive value, after the checks of the cell sums (none 0 or NaN) and of the frequencies (each finite). invalid_argument with a message otherwise.
Status lsi_frequencies(int64_t n_cells, const std::vector<double>& cell_sums, const std::vector<double>& gene_cells,
                       std::vector<double>* idf, Diagnostics* diagnostics);

// LSI: the TF-IDF value of a normalized value x of a cell with sum cell_sum and a gene with frequency idf.
template <class Log1p>
inline double lsi_value(double x, double cell_sum, double idf, const Log1p& log1p_of) {
    const double tf = x / cell_sum;
    return log1p_of(tf * kLsiScaleFactor) * idf;
}

// The message for TF-IDF values that are not finite (count of them).
std::string lsi_not_finite_message(int64_t count);

// LSI: the stored results from those of the SVD (as assemble_results): the scores U diag(d) by DGEMM ("N", "N") of
// OpenBLAS 0.3.33 (rows over up to `threads` threads, the same bits), one component as described at preprocess_lsi.
Status assemble_lsi_results(const std::vector<double>& d, const std::vector<double>& U, const std::vector<double>& V,
                            int64_t n_cells, int64_t n_kept, int64_t k, int64_t threads, bool keep_details,
                            PreprocessResult* out, Diagnostics* diagnostics);

// ---------------------------------------------------------------- the operations of the truncated SVD on the host
//
// The operations of the exact path on host arrays, which the CUDA path also runs for the arrays that its plan keeps on
// the host (so an operation gives the same bits wherever it runs). Every value is formed by one thread, whatever
// `threads`.

// y <- A (x / s) - ((x / s) . c) over the row form of A (m cells: ptr holds m + 1 offsets; gene and value the kept-gene
// position and the value of each stored entry, in kept-gene order within a cell). spread (s) and center (c), of n kept
// genes, may be null; `scaled` holds n values of work when spread is given.
void sparse_left(const int64_t* ptr, const int32_t* gene, const double* value, int64_t m, int64_t n, const double* x,
                 const double* spread, const double* center, int64_t threads, double* scaled, double* y);
// f <- (A^T z) / s - ((sum of z) c) / s over the column form of A (n kept genes: ptr holds n + 1 offsets; cell and
// value those of each stored entry, in cell order within a gene).
void sparse_right(const int64_t* ptr, const int32_t* cell, const double* value, int64_t m, int64_t n, const double* z,
                  const double* spread, const double* center, int64_t threads, double* f);
// y <- y - Y (Y^T y) for the first `cols` columns of the rows x w block Y (column-major, ld rows): one classical
// Gram-Schmidt pass, the two products of DGEMV of OpenBLAS 0.3.33 with h = +0 first.
void basis_orthogonalize(const double* block, int64_t rows, int64_t cols, double* y, int64_t threads);
// out (rows x cols, ld rows) <- M R as DGEMM ("N", "N" or "T") of OpenBLAS 0.3.33 forms it (M: rows x depth, ld rows;
// R: depth x cols, ld depth; with `transposed` R^T of a cols x depth matrix stored with ld depth).
void basis_times(int64_t rows, int64_t cols, int64_t depth, const double* m, const double* r, bool transposed,
                 double* out, int64_t threads);
// The same product written over the first `cols` columns of M (each row of the product depends on that row of M),
// with `work` (grown by the calling thread when it is smaller than the call needs) for the rows of the workers.
void basis_times_in_place(int64_t rows, int64_t cols, int64_t depth, double* m, const double* r, bool transposed,
                          int64_t threads, std::vector<double>* work);
// The values of the work of basis_times_in_place for `cols` columns (of its largest call).
int64_t basis_times_in_place_work(int64_t rows, int64_t cols, int64_t depth, int64_t threads);
// The host memory that basis_times_in_place takes beside M with its work (bytes).
int64_t basis_times_in_place_bytes(int64_t rows, int64_t cols, int64_t depth, int64_t threads);

}  // namespace tnx_traj::mprep
