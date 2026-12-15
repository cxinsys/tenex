// The UMAP step and the cell clusters of the Monocle 3 pathway on a CUDA device (monocle3_cells_device.h).
#if defined(TENEX_WITH_CUDA)
#include "monocle3_cells_device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <new>
#include <vector>

#include "monocle3_cells_cuda.h"
#include "monocle3_cuda.h"
#include "trajectory/common/host_loops.h"
#include "trajectory/monocle3_cells/angular_index.h"
#include "trajectory/monocle3_cells/layout_optimizer.h"
#include "trajectory/monocle3_cells/pca_start.h"
#include "trajectory/monocle3_cells/spectral_start.h"
#include "trajectory/monocle3_graph/annoy_build.h"
#include "trajectory/monocle3_graph/binary32.h"

namespace tnx_pt::mcells_device {
namespace {

using tnx_traj::Status;
namespace mc = tnx_traj::mcells;

double seconds_since(std::chrono::steady_clock::time_point* mark) {
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - *mark).count();
    *mark = now;
    return s;
}

// The start of the layout: the two eigenvectors next to the trivial one (the eigenvalues of the normalized
// adjacency D^-1/2 V D^-1/2 next to 1, those of the Laplacian next to 0), on the device when it holds the matrix,
// else by the host solver of the exact path. vectors: n x 2 row-major.
bool device_spectral(c10::DeviceIndex device, const mc::Csc& v, std::vector<double>* vectors) {
    const int64_t n = v.n;
    std::vector<double> scale(static_cast<size_t>(n));
    for (int64_t c = 0; c < n; ++c) {
        double s = 0.0;
        for (int64_t e = v.col_ptr[static_cast<size_t>(c)]; e < v.col_ptr[static_cast<size_t>(c + 1)]; ++e)
            s += v.value[static_cast<size_t>(e)];
        scale[static_cast<size_t>(c)] = std::sqrt(s);
    }
    // the rows of the symmetric matrix are the columns of V
    std::vector<double> values(v.value.size());
    for (int64_t c = 0; c < n; ++c)
        for (int64_t e = v.col_ptr[static_cast<size_t>(c)]; e < v.col_ptr[static_cast<size_t>(c + 1)]; ++e)
            values[static_cast<size_t>(e)] =
                (v.value[static_cast<size_t>(e)] / scale[static_cast<size_t>(c)]) / scale[static_cast<size_t>(v.row[static_cast<size_t>(e)])];
    std::vector<double> eigenvectors, eigenvalues;
    if (!mcells_cuda::largest_eigenvectors(device, v.col_ptr.data(), v.row.data(), values.data(), n, 20, 1e-4, 1000,
                                           &eigenvectors, &eigenvalues))
        return false;
    vectors->resize(static_cast<size_t>(2 * n));
    for (int64_t i = 0; i < n; ++i) {
        (*vectors)[static_cast<size_t>(2 * i)] = eigenvectors[static_cast<size_t>(n + i)];
        (*vectors)[static_cast<size_t>(2 * i + 1)] = eigenvectors[static_cast<size_t>(2 * n + i)];
    }
    return true;
}

void center_columns(const std::vector<float>& coords, int64_t n, std::vector<double>* out) {
    out->resize(static_cast<size_t>(2 * n));
    for (int q = 0; q < 2; ++q) {
        long double s = 0.0L;
        for (int64_t i = 0; i < n; ++i) s = s + static_cast<long double>(coords[static_cast<size_t>(2 * i + q)]);
        const double mean = static_cast<double>(s / static_cast<long double>(n));
        for (int64_t i = 0; i < n; ++i)
            (*out)[static_cast<size_t>(2 * i + q)] = static_cast<double>(coords[static_cast<size_t>(2 * i + q)]) - mean;
    }
}

}  // namespace

Status reduce_dimension(c10::DeviceIndex device, const double* X, int64_t n, int64_t d,
                        const mc::ReduceSettings& settings, mc::ReduceResult* out, tnx_traj::Diagnostics* diagnostics) {
    if (X == nullptr || out == nullptr || n < 1 || d < 1 || settings.n_neighbors < 2) return Status::invalid_argument;
    if (settings.n_neighbors >= n) {
        if (diagnostics) diagnostics->message = "n_neighbors must be smaller than the number of cells";
        return Status::invalid_argument;
    }
    if (settings.n_neighbors > 64) return Status::unsupported;
    for (int64_t i = 0; i < n * d; ++i)
        if (!std::isfinite(X[i])) {
            if (diagnostics) diagnostics->message = "the principal components must be finite";
            return Status::invalid_argument;
        }
    auto mark = std::chrono::steady_clock::now();
    const int64_t k = settings.n_neighbors;
    const int64_t threads = std::max<int64_t>(1, settings.threads);
    mc::AngularKnn knn;
    knn.n = n;
    knn.k = k;
    knn.idx.resize(static_cast<size_t>(n * k));
    knn.dist.resize(static_cast<size_t>(n * k));
    {
        std::vector<float> rows(static_cast<size_t>(n * d));
        for (int64_t i = 0; i < n * d; ++i) rows[static_cast<size_t>(i)] = tnx_traj::mgraph::to_binary32(X[i]);
        if (settings.exact_neighbors) {
            mcells_cuda::angular_knn(device, rows.data(), n, d, k, knn.idx.data(), knn.dist.data());
        } else {
            // the Annoy index of the exact path, built on the host, searched on the GPU (its rows that outgrow the
            // heap of the device on the host)
            mc::AngularIndexPtr index;
            Status st = mc::build_angular_index(X, n, d, settings.n_trees, &index, diagnostics);
            if (st != Status::ok) return st;
            out->seconds[0] = seconds_since(&mark);
            const mc::AngularNodes nodes = mc::angular_nodes(*index);
            mcells_cuda::AngularIndexView view;
            view.nodes = nodes.nodes;
            view.node_bytes = nodes.node_bytes;
            view.node_count = nodes.node_count;
            view.items = nodes.items;
            view.leaf_capacity = nodes.leaf_capacity;
            view.roots = nodes.roots;
            const int64_t search_k = settings.search_k > 0 ? settings.search_k
                                                            : 2 * k * static_cast<int64_t>(settings.n_trees);
            std::vector<int64_t> host_rows;
            mcells_cuda::angular_index_search(device, view, rows.data(), n, d, k, search_k, knn.idx.data(),
                                              knn.dist.data(), &host_rows);
            for (const int64_t r : host_rows) {
                st = mc::angular_query(*index, X + r * d, k, search_k, knn.idx.data() + r * k, knn.dist.data() + r * k);
                if (st == Status::reference_error && diagnostics)
                    diagnostics->message = "the angular index found fewer than " + std::to_string(k) +
                                           " neighbors for a cell (n_trees and search_k are too small)";
                if (st != Status::ok) return st;
            }
        }
    }
    out->seconds[1] = seconds_since(&mark);
    const bool serial = settings.parallel_layout == 0 || (settings.parallel_layout < 0 && n <= mc::kSerialLayoutCells);
    if (serial) {
        // the steps of the exact path from these neighbor lists (with the search of the index: the bits of the exact
        // path)
        const double index_seconds = out->seconds[0], search_seconds = out->seconds[1];
        const Status st = mc::reduce_dimension_from_knn(X, n, d, knn, settings, out, diagnostics);
        out->seconds[0] = index_seconds;
        out->seconds[1] = search_seconds;
        out->layout_kind = "serial";
        return st;
    }
    out->layout_kind = "parallel";
    out->n = n;
    out->n_epochs = settings.n_epochs > 0 ? settings.n_epochs : (n <= 10000 ? 500 : 200);
    out->n_epochs_placement = std::max<int64_t>(2, std::llround(static_cast<double>(out->n_epochs) / 3.0));
    std::vector<double> dist(static_cast<size_t>(n * k));
    mc::cosine_distances(knn.dist.data(), n * k, dist.data());
    mc::Strengths strengths;
    Status st = mc::membership_strengths(dist.data(), n, k, 1, threads, &strengths);
    if (st != Status::ok) return st;
    mc::Csc fuzzy;
    st = mc::fuzzy_union(knn.idx.data(), strengths.weight.data(), n, k, &fuzzy);
    if (st != Status::ok) return st;
    out->components = mc::component_count(fuzzy);
    out->seconds[2] = seconds_since(&mark);
    tnx_traj::reference_rng::RngState rng;
    if (tnx_traj::reference_rng::RngState::from_seed(settings.seed, &rng) != Status::ok) return Status::invalid_argument;
    std::vector<double> start(static_cast<size_t>(2 * n));
    if (out->components > 1) {
        mc::PcaStart pca;
        st = mc::pca_start(X, n, d, &rng, &pca, diagnostics);
        if (st != Status::ok) return st;
        start = std::move(pca.coords);
        out->start = "pca";
    } else {
        std::vector<double> vectors;
        bool solved = n >= 64 && device_spectral(device, fuzzy, &vectors);
        out->start = "spectral";
        if (!solved) {
            mc::SpectralStart spectral;
            st = mc::spectral_start(fuzzy, &spectral, diagnostics);
            if (st != Status::ok) return st;
            solved = spectral.solved;
            vectors = std::move(spectral.vectors);
        }
        if (solved) {
            double largest = 0.0;
            for (const double x : vectors) largest = std::max(largest, std::fabs(x));
            const double scale = 10.0 / largest;
            std::vector<double> jitter(static_cast<size_t>(2 * n));
            if (tnx_traj::reference_rng::draw_normals(&rng, 2 * n, 0.0, 1e-4, jitter.data()) != Status::ok)
                return Status::internal_error;
            for (int64_t i = 0; i < n; ++i)
                for (int q = 0; q < 2; ++q)
                    start[static_cast<size_t>(2 * i + q)] =
                        (vectors[static_cast<size_t>(2 * i + q)] * scale) + jitter[static_cast<size_t>(i + q * n)];
        } else {
            for (int q = 0; q < 2; ++q)
                for (int64_t i = 0; i < n; ++i) start[static_cast<size_t>(2 * i + q)] = -10.0 + 20.0 * rng.unif();
            out->start = "random";
        }
    }
    for (const double x : start)
        if (!std::isfinite(x)) {
            if (diagnostics) diagnostics->message = "the initial coordinates of the layout are not finite";
            return Status::numerical_failure;
        }
    out->seconds[3] = seconds_since(&mark);
    // the layout from the edges of the exact path
    mc::EdgeList edges;
    st = mc::layout_edges(fuzzy, out->n_epochs, &edges);
    if (st != Status::ok) return st;
    std::vector<float> coords(static_cast<size_t>(2 * n));
    for (int64_t i = 0; i < 2 * n; ++i) coords[static_cast<size_t>(i)] = static_cast<float>(start[static_cast<size_t>(i)]);
    mcells_cuda::LayoutSchedule schedule;
    schedule.n_epochs = out->n_epochs;
    schedule.alpha = 1.0;
    schedule.a = mc::kCurveA;
    schedule.b = mc::kCurveB;
    schedule.seed = static_cast<uint64_t>(static_cast<uint32_t>(settings.seed));
    mcells_cuda::optimize_layout(device, coords.data(), n, edges.head, edges.tail, edges.period, schedule);
    std::vector<double> layout;
    center_columns(coords, n, &layout);
    out->seconds[4] = seconds_since(&mark);
    // the placement of the same cells into the layout
    mc::Strengths placement;
    st = mc::membership_strengths(dist.data(), n, k, 0, threads, &placement);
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
    // its edges by placed cell (the rows of the neighbor lists, the layout cells ascending: the order of the edge
    // list of the exact path for that cell), pruned as on the exact path
    {
        double largest = 0.0;
        for (const double w : placement.weight) largest = std::max(largest, w);
        const double epochs = static_cast<double>(out->n_epochs_placement);
        const double threshold = largest / epochs;
        std::vector<int64_t> ptr(static_cast<size_t>(n + 1), 0);
        std::vector<int32_t> tails;
        std::vector<float> periods;
        tails.reserve(static_cast<size_t>(n * k));
        periods.reserve(static_cast<size_t>(n * k));
        std::vector<std::pair<int32_t, float>> row;
        for (int64_t i = 0; i < n; ++i) {
            row.clear();
            for (int64_t j = 0; j < k; ++j) {
                const double w = placement.weight[static_cast<size_t>(i * k + j)];
                if (!(w >= threshold)) continue;
                row.emplace_back(knn.idx[static_cast<size_t>(i * k + j)],
                                 static_cast<float>(epochs / (epochs * (w / largest))));
            }
            std::sort(row.begin(), row.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            for (const auto& entry : row) {
                tails.push_back(entry.first);
                periods.push_back(entry.second);
            }
            ptr[static_cast<size_t>(i + 1)] = static_cast<int64_t>(tails.size());
        }
        mcells_cuda::LayoutSchedule place = schedule;
        place.n_epochs = out->n_epochs_placement;
        place.alpha = 0.25;
        place.seed = schedule.seed ^ 0x5bd1e9955bd1e995ULL;
        mcells_cuda::optimize_placement(device, placed.data(), n, fixed.data(), n, ptr, tails, periods, place);
    }
    out->seconds[5] = seconds_since(&mark);
    out->umap.resize(static_cast<size_t>(2 * n));
    for (int64_t i = 0; i < 2 * n; ++i) out->umap[static_cast<size_t>(i)] = static_cast<double>(placed[static_cast<size_t>(i)]);
    // the generator state of the exact path after the step: the seed, then the uniforms of the placement
    if (tnx_traj::reference_rng::RngState::from_seed(settings.seed, &rng) != Status::ok) return Status::invalid_argument;
    for (int64_t i = 0; i < 1 + out->n_epochs_placement; ++i) rng.unif();
    out->rng_after.resize(tnx_traj::reference_rng::kStateWords);
    rng.to_vector(out->rng_after.data());
    if (settings.keep_details) {
        out->knn = std::move(knn);
        out->knn_dist = std::move(dist);
        out->layout_strengths = std::move(strengths);
        out->placement_strengths = std::move(placement);
        out->fuzzy = std::move(fuzzy);
        out->layout_edges = std::move(edges);
        out->start_coords = std::move(start);
        out->layout = std::move(layout);
    }
    return Status::ok;
}

Status cluster_cells(c10::DeviceIndex device, const double* coords, int64_t n, const mc::ClusterSettings& settings,
                     bool exact_neighbors, mc::ClusterResult* out, tnx_traj::Diagnostics* diagnostics) {
    if (coords == nullptr || out == nullptr || settings.k < 1 || settings.n_trees < 1) return Status::invalid_argument;
    if (n < 3) {
        if (diagnostics) diagnostics->message = "cluster_cells needs at least 3 cells";
        return Status::invalid_argument;
    }
    for (int64_t i = 0; i < 2 * n; ++i) {
        const float x = tnx_traj::mgraph::to_binary32(coords[i]);
        if (!std::isfinite(x) || std::fabs(x) > 0x1p62f) {
            // (the device search needs finite binary32 coordinates of at most 2^62: the host search instead)
            return mc::cluster_cells(coords, n, settings, out, diagnostics);
        }
    }
    const auto mark = std::chrono::steady_clock::now();
    const int64_t k = mc::cluster_neighbors(n, settings);
    if (k < settings.k && diagnostics)
        diagnostics->warnings.push_back("k is larger than the number of cells minus 2; k = " + std::to_string(k));
    if (exact_neighbors) {
        tnx_traj::mgraph::SelfSearch search;
        {
            auto engine = tnx_pt::monocle3_cuda::make_engine(device);
            engine->exact_neighbors(coords, n, k + 1, &search);
        }
        Status st = mc::cluster_graph_from_search(search, n, k, out, diagnostics);
        if (st != Status::ok) return st;
        out->seconds[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - mark).count();
        return mc::cluster_partitions(n, settings, out, diagnostics);
    }
    tnx_traj::mgraph::AnnoyTrees trees;
    Status st = tnx_traj::mgraph::build_annoy_trees(coords, n, settings.n_trees,
                                                    static_cast<uint64_t>(static_cast<int64_t>(settings.index_seed)),
                                                    &trees);
    if (st != Status::ok) return st;
    std::vector<tnx_traj::mgraph::IndexNodes> views = {
        tnx_traj::mgraph::trees_view(trees, coords, k + 1, mc::cluster_search_k(k, settings))};
    std::vector<tnx_traj::mgraph::SelfSearch> searches;
    std::vector<std::exception_ptr> errors(1);
    {
        auto engine = tnx_pt::monocle3_cuda::make_engine(device);
        engine->annoy_search(views, &searches, &errors);
    }
    if (errors[0]) std::rethrow_exception(errors[0]);
    st = mc::cluster_graph_from_search(searches[0], n, k, out, diagnostics);
    if (st != Status::ok) return st;
    out->seconds[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - mark).count();
    return mc::cluster_partitions(n, settings, out, diagnostics);
}

}  // namespace tnx_pt::mcells_device
#endif
