// Monocle 3 reduce_dimension with UMAP on the CPU (reduce_dimension.h).
#include "reduce_dimension.h"

#include <algorithm>
#include "../../reference_float80.h"
#include <chrono>
#include <cmath>
#include <new>

#include "../common/host_loops.h"
#include "layout_optimizer.h"
#include "pca_start.h"
#include "spectral_start.h"

namespace tnx_traj::mcells {
namespace {

using Ext = tnx_cpu::ReferenceFloat;

double seconds_since(std::chrono::steady_clock::time_point* mark) {
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - *mark).count();
    *mark = now;
    return s;
}

// The column means of a binary32 layout widened to binary64 (x87 sums and division), subtracted in binary64.
void center_columns(const std::vector<float>& coords, int64_t n, std::vector<double>* out) {
    out->resize(static_cast<size_t>(2 * n));
    for (int q = 0; q < 2; ++q) {
        Ext s = 0.0L;
        for (int64_t i = 0; i < n; ++i) s = s + static_cast<Ext>(coords[static_cast<size_t>(2 * i + q)]);
        const double mean = static_cast<double>(s / static_cast<Ext>(n));
        for (int64_t i = 0; i < n; ++i)
            (*out)[static_cast<size_t>(2 * i + q)] = static_cast<double>(coords[static_cast<size_t>(2 * i + q)]) - mean;
    }
}

}  // namespace

Status reduce_dimension_from_knn(const double* X, int64_t n, int64_t d, const AngularKnn& knn,
                                 const ReduceSettings& settings, ReduceResult* out, Diagnostics* diagnostics) {
    if (X == nullptr || out == nullptr || knn.n != n || knn.k < 2) return Status::invalid_argument;
    try {
        auto mark = std::chrono::steady_clock::now();
        const int64_t k = knn.k;
        const int64_t threads = std::max<int64_t>(1, settings.threads);
        out->n = n;
        out->n_epochs = settings.n_epochs > 0 ? settings.n_epochs : (n <= 10000 ? 500 : 200);
        out->n_epochs_placement = std::max<int64_t>(2, std::llround(static_cast<double>(out->n_epochs) / 3.0));
        std::vector<double> dist(static_cast<size_t>(n * k));
        cosine_distances(knn.dist.data(), n * k, dist.data());

        // the layout
        reference_rng::RngState rng;
        if (reference_rng::RngState::from_seed(settings.seed, &rng) != Status::ok) return Status::invalid_argument;
        Strengths strengths;
        Status st = membership_strengths(dist.data(), n, k, 1, threads, &strengths);
        if (st != Status::ok) return st;
        Csc fuzzy;
        st = fuzzy_union(knn.idx.data(), strengths.weight.data(), n, k, &fuzzy);
        if (st != Status::ok) return st;
        throw_if_stopped();
        out->components = component_count(fuzzy);
        out->seconds[2] = seconds_since(&mark);
        std::vector<double> start(static_cast<size_t>(2 * n));
        if (out->components > 1) {
            PcaStart pca;
            st = pca_start(X, n, d, &rng, &pca, diagnostics);
            if (st != Status::ok) return st;
            start = std::move(pca.coords);
            out->start = "pca";
        } else {
            SpectralStart spectral;
            st = spectral_start(fuzzy, &spectral, diagnostics);
            if (st != Status::ok) return st;
            if (spectral.solved) {
                double largest = 0.0;
                for (const double v : spectral.vectors) largest = std::max(largest, std::fabs(v));
                const double scale = 10.0 / largest;
                std::vector<double> jitter(static_cast<size_t>(2 * n));
                if (reference_rng::draw_normals(&rng, 2 * n, 0.0, 1e-4, jitter.data()) != Status::ok)
                    return Status::internal_error;
                for (int64_t i = 0; i < n; ++i)
                    for (int q = 0; q < 2; ++q)
                        start[static_cast<size_t>(2 * i + q)] =
                            (spectral.vectors[static_cast<size_t>(2 * i + q)] * scale) + jitter[static_cast<size_t>(i + q * n)];
                out->start = "spectral";
                if (settings.keep_details) out->eigenvalues = spectral.values;
            } else {
                for (int q = 0; q < 2; ++q)
                    for (int64_t i = 0; i < n; ++i) start[static_cast<size_t>(2 * i + q)] = -10.0 + 20.0 * rng.unif();
                out->start = "random";
            }
        }
        for (const double v : start)
            if (!std::isfinite(v)) {
                if (diagnostics) diagnostics->message = "the initial coordinates of the layout are not finite";
                return Status::numerical_failure;
            }
        out->seconds[3] = seconds_since(&mark);
        EdgeList edges;
        st = layout_edges(fuzzy, out->n_epochs, &edges);
        if (st != Status::ok) return st;
        std::vector<float> coords(static_cast<size_t>(2 * n));
        for (int64_t i = 0; i < 2 * n; ++i) coords[static_cast<size_t>(i)] = static_cast<float>(start[static_cast<size_t>(i)]);
        const CurveConstants curve;
        OptimizeSettings layout_settings;
        layout_settings.n_epochs = out->n_epochs;
        layout_settings.initial_alpha = 1.0;
        st = optimize_layout(coords.data(), n, nullptr, n, edges, curve, layout_settings, &rng);
        if (st != Status::ok) return st;
        std::vector<double> layout;
        center_columns(coords, n, &layout);
        out->seconds[4] = seconds_since(&mark);

        // the placement of the same cells into the layout, from the seed again
        if (reference_rng::RngState::from_seed(settings.seed, &rng) != Status::ok) return Status::invalid_argument;
        Strengths placement;
        st = membership_strengths(dist.data(), n, k, 0, threads, &placement);
        if (st != Status::ok) return st;
        std::vector<float> fixed(static_cast<size_t>(2 * n)), placed(static_cast<size_t>(2 * n));
        for (int64_t i = 0; i < 2 * n; ++i) fixed[static_cast<size_t>(i)] = static_cast<float>(layout[static_cast<size_t>(i)]);
        for (int64_t i = 0; i < n; ++i) {
            double sw = 0.0, sx[2] = {0.0, 0.0};
            for (int64_t j = 0; j < k; ++j) {
                const float w = static_cast<float>(placement.weight[static_cast<size_t>(i * k + j)]);
                const int64_t c = knn.idx[static_cast<size_t>(i * k + j)];
                sw += static_cast<double>(w);
                for (int q = 0; q < 2; ++q) sx[q] += static_cast<double>(fixed[static_cast<size_t>(2 * c + q)] * w);
            }
            for (int q = 0; q < 2; ++q) placed[static_cast<size_t>(2 * i + q)] = static_cast<float>(sx[q] / sw);
        }
        EdgeList place_edges;
        st = placement_edges(knn.idx.data(), placement.weight.data(), n, k, out->n_epochs_placement, &place_edges);
        if (st != Status::ok) return st;
        OptimizeSettings placement_settings;
        placement_settings.n_epochs = out->n_epochs_placement;
        placement_settings.initial_alpha = 0.25;
        st = optimize_layout(placed.data(), n, fixed.data(), n, place_edges, curve, placement_settings, &rng);
        if (st != Status::ok) return st;
        out->seconds[5] = seconds_since(&mark);
        out->umap.resize(static_cast<size_t>(2 * n));
        for (int64_t i = 0; i < 2 * n; ++i) out->umap[static_cast<size_t>(i)] = static_cast<double>(placed[static_cast<size_t>(i)]);
        out->rng_after.resize(reference_rng::kStateWords);
        rng.to_vector(out->rng_after.data());
        if (settings.keep_details) {
            out->knn = knn;
            out->knn_dist = std::move(dist);
            out->layout_strengths = std::move(strengths);
            out->placement_strengths = std::move(placement);
            out->fuzzy = std::move(fuzzy);
            out->layout_edges = std::move(edges);
            out->placement_edges = std::move(place_edges);
            out->start_coords = std::move(start);
            out->layout = std::move(layout);
        }
        return Status::ok;
    } catch (const Stopped&) {
        throw;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status reduce_dimension_umap(const double* X, int64_t n, int64_t d, const ReduceSettings& settings,
                             ReduceResult* out, Diagnostics* diagnostics) {
    if (X == nullptr || out == nullptr || n < 1 || d < 1 || settings.n_neighbors < 2 || settings.n_trees < 1)
        return Status::invalid_argument;
    if (settings.n_neighbors >= n) {
        if (diagnostics) diagnostics->message = "n_neighbors must be smaller than the number of cells";
        return Status::invalid_argument;
    }
    for (int64_t i = 0; i < n * d; ++i)
        if (!std::isfinite(X[i])) {
            if (diagnostics) diagnostics->message = "the principal components must be finite";
            return Status::invalid_argument;
        }
    auto mark = std::chrono::steady_clock::now();
    AngularIndexPtr index;
    Status st = build_angular_index(X, n, d, settings.n_trees, &index, diagnostics);
    if (st != Status::ok) return st;
    const double build_seconds = seconds_since(&mark);
    const int64_t search_k = settings.search_k > 0 ? settings.search_k
                                                    : 2 * settings.n_neighbors * static_cast<int64_t>(settings.n_trees);
    AngularKnn knn;
    st = angular_self_knn(*index, X, settings.n_neighbors, search_k, std::max<int64_t>(1, settings.threads), &knn,
                          diagnostics);
    if (st != Status::ok) return st;
    index.reset();
    const double search_seconds = seconds_since(&mark);
    st = reduce_dimension_from_knn(X, n, d, knn, settings, out, diagnostics);
    out->seconds[0] = build_seconds;
    out->seconds[1] = search_seconds;
    return st;
}

}  // namespace tnx_traj::mcells
