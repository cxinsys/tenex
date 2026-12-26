// The fuzzy neighbor graph of the UMAP step (embedding_graph.h).
#include "embedding_graph.h"

#include <algorithm>
#include "../../pseudotime_common.h"
#include "../../reference_float80.h"
#include <cfloat>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>

#include "../common/parallel_ranges.h"

namespace tnx_traj::mcells {
namespace {

// The running mean m_t = m_{t-1} + (v_t - m_{t-1}) / t of the x87 format.
tnx_cpu::ReferenceFloat running_mean(const double* v, int64_t count) {
    tnx_cpu::ReferenceFloat m = 0.0L;
    for (int64_t t = 1; t <= count; ++t) m = m + (static_cast<tnx_cpu::ReferenceFloat>(v[t - 1]) - m) / static_cast<tnx_cpu::ReferenceFloat>(t);
    return m;
}

// The offset of a row for an integer local connectivity (0 or more): the first positive distance at position
// connectivity - 1 among the positive ones.
double row_offset(const double* d, int64_t k, int local_connectivity) {
    int64_t z = 0;
    while (z < k && !(d[z] > 0.0)) ++z;
    const int64_t positive = k - z;
    if (positive >= local_connectivity) {
        const int64_t j = local_connectivity;
        if (j > 0) return d[z + j - 1];
        if (positive > 0) return 0.0 * d[z];
        return 0.0;
    }
    if (positive > 0) return d[k - 1];
    return 0.0;
}

}  // namespace

void cosine_distances(const float* angular, int64_t count, double* out) {
    for (int64_t i = 0; i < count; ++i) {
        const double a = static_cast<double>(angular[i]);
        out[i] = (0.5 * a) * a;
    }
}

Status membership_strengths(const double* dist, int64_t n, int64_t k, int local_connectivity, int64_t threads,
                            Strengths* out) {
    if (dist == nullptr || out == nullptr || n < 1 || k < 2 || local_connectivity < 0) return Status::invalid_argument;
    try {
        out->sigma.assign(static_cast<size_t>(n), 0.0);
        out->rho.assign(static_cast<size_t>(n), 0.0);
        out->weight.assign(static_cast<size_t>(n * k), 0.0);
        const double global_mean = static_cast<double>(running_mean(dist, n * k));
        const double target = std::log2(static_cast<double>(k));
        parallel_ranges(n, threads, 256, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                const double* d = dist + i * k;
                const double rho = row_offset(d, k, local_connectivity);
                double sigma = 1.0, best = 1.0, best_gap = DBL_MAX, lo = 0.0, hi = DBL_MAX;
                bool converged = false;
                for (int round = 0; round < 64; ++round) {
                    double s = 0.0;
                    for (int64_t j = 1; j < k; ++j) {
                        const double r = d[j] - rho;
                        s = s + (r <= 0.0 ? 1.0 : tnx_pt::exp_f64(-r / sigma, true));
                    }
                    const double gap = std::fabs(s - target);
                    if (gap < 1e-5) {
                        converged = true;
                        break;
                    }
                    if (gap < best_gap) {
                        best_gap = gap;
                        best = sigma;
                    }
                    if (s > target) {
                        hi = sigma;
                        sigma = 0.5 * (lo + hi);
                    } else {
                        lo = sigma;
                        sigma = hi == DBL_MAX ? 2.0 * sigma : 0.5 * (lo + hi);
                    }
                }
                if (!converged) sigma = best;
                const double floor_value =
                    rho > 0.0 ? 1e-3 * static_cast<double>(running_mean(d, k)) : 1e-3 * global_mean;
                if (floor_value > sigma) sigma = floor_value;
                out->sigma[static_cast<size_t>(i)] = sigma;
                out->rho[static_cast<size_t>(i)] = rho;
                double* w = out->weight.data() + i * k;
                for (int64_t j = 0; j < k; ++j) {
                    const double r = d[j] - rho;
                    w[j] = r <= 0.0 ? 1.0 : tnx_pt::exp_f64(-r / sigma, true);
                }
            }
        });
        return Status::ok;
    } catch (const Stopped&) {
        throw;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status fuzzy_union(const int32_t* idx, const double* weight, int64_t n, int64_t k, Csc* out) {
    if (idx == nullptr || weight == nullptr || out == nullptr || n < 1 || k < 1) return Status::invalid_argument;
    try {
        // P by rows with columns ascending, and P^T by rows (rows of P ascending), without the diagonal and zeros.
        std::vector<int64_t> p_ptr(static_cast<size_t>(n + 1), 0), t_ptr(static_cast<size_t>(n + 1), 0);
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < k; ++j) {
                const int32_t c = idx[i * k + j];
                if (c < 0 || c >= n) return Status::invalid_argument;
                if (c == i || weight[i * k + j] == 0.0) continue;
                ++p_ptr[static_cast<size_t>(i + 1)];
                ++t_ptr[static_cast<size_t>(c + 1)];
            }
        for (int64_t i = 0; i < n; ++i) {
            p_ptr[static_cast<size_t>(i + 1)] += p_ptr[static_cast<size_t>(i)];
            t_ptr[static_cast<size_t>(i + 1)] += t_ptr[static_cast<size_t>(i)];
        }
        const size_t entries = static_cast<size_t>(p_ptr[static_cast<size_t>(n)]);
        std::vector<int32_t> p_col(entries), t_col(entries);
        std::vector<double> p_val(entries), t_val(entries);
        std::vector<int64_t> fill(t_ptr.begin(), t_ptr.end() - 1);
        std::vector<std::pair<int32_t, double>> row;
        for (int64_t i = 0; i < n; ++i) {
            row.clear();
            for (int64_t j = 0; j < k; ++j) {
                const int32_t c = idx[i * k + j];
                const double w = weight[i * k + j];
                if (c == i || w == 0.0) continue;
                row.emplace_back(c, w);
            }
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            int64_t at = p_ptr[static_cast<size_t>(i)];
            for (const auto& e : row) {
                p_col[static_cast<size_t>(at)] = e.first;
                p_val[static_cast<size_t>(at)] = e.second;
                ++at;
                const int64_t slot = fill[static_cast<size_t>(e.first)]++;
                t_col[static_cast<size_t>(slot)] = static_cast<int32_t>(i);
                t_val[static_cast<size_t>(slot)] = e.second;
            }
        }
        // V row by row: the merge of the two sorted rows. A duplicate column in a row of P would break the merge.
        out->n = n;
        out->col_ptr.assign(static_cast<size_t>(n + 1), 0);
        out->row.clear();
        out->value.clear();
        out->row.reserve(entries * 2);
        out->value.reserve(entries * 2);
        for (int64_t i = 0; i < n; ++i) {
            int64_t a = p_ptr[static_cast<size_t>(i)], ae = p_ptr[static_cast<size_t>(i + 1)];
            int64_t b = t_ptr[static_cast<size_t>(i)], be = t_ptr[static_cast<size_t>(i + 1)];
            while (a < ae || b < be) {
                const int32_t ca = a < ae ? p_col[static_cast<size_t>(a)] : std::numeric_limits<int32_t>::max();
                const int32_t cb = b < be ? t_col[static_cast<size_t>(b)] : std::numeric_limits<int32_t>::max();
                const int32_t c = std::min(ca, cb);
                const double x = ca == c ? p_val[static_cast<size_t>(a++)] : 0.0;
                const double y = cb == c ? t_val[static_cast<size_t>(b++)] : 0.0;
                const double v = (x + y) - (x * y);
                if (v != 0.0) {
                    out->row.push_back(c);
                    out->value.push_back(v);
                }
            }
            out->col_ptr[static_cast<size_t>(i + 1)] = static_cast<int64_t>(out->row.size());
        }
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

int64_t component_count(const Csc& v) {
    const int64_t n = v.n;
    std::vector<int32_t> parent(static_cast<size_t>(n));
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int32_t x) {
        while (parent[static_cast<size_t>(x)] != x) {
            parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
            x = parent[static_cast<size_t>(x)];
        }
        return x;
    };
    int64_t components = n;
    for (int64_t c = 0; c < n; ++c)
        for (int64_t e = v.col_ptr[static_cast<size_t>(c)]; e < v.col_ptr[static_cast<size_t>(c + 1)]; ++e) {
            const int32_t a = find(static_cast<int32_t>(c)), b = find(v.row[static_cast<size_t>(e)]);
            if (a != b) {
                parent[static_cast<size_t>(std::max(a, b))] = std::min(a, b);
                --components;
            }
        }
    return components;
}

namespace {

void add_edge(EdgeList* out, int32_t head, int32_t tail, double w, double max_weight, double epochs) {
    const double samples = epochs * (w / max_weight);
    out->head.push_back(head);
    out->tail.push_back(tail);
    out->period.push_back(static_cast<float>(epochs / samples));
}

}  // namespace

Status layout_edges(const Csc& v, int64_t n_epochs, EdgeList* out) {
    if (out == nullptr || n_epochs < 1) return Status::invalid_argument;
    try {
        double max_weight = 0.0;
        for (const double w : v.value) max_weight = std::max(max_weight, w);
        const double epochs = static_cast<double>(n_epochs);
        const double threshold = max_weight / epochs;
        out->head.clear();
        out->tail.clear();
        out->period.clear();
        out->max_weight = max_weight;
        for (int64_t c = 0; c < v.n; ++c)
            for (int64_t e = v.col_ptr[static_cast<size_t>(c)]; e < v.col_ptr[static_cast<size_t>(c + 1)]; ++e) {
                const double w = v.value[static_cast<size_t>(e)];
                if (w < threshold) continue;
                add_edge(out, v.row[static_cast<size_t>(e)], static_cast<int32_t>(c), w, max_weight, epochs);
            }
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

Status placement_edges(const int32_t* idx, const double* weight, int64_t n, int64_t k, int64_t n_epochs,
                       EdgeList* out) {
    if (idx == nullptr || weight == nullptr || out == nullptr || n < 1 || k < 1 || n_epochs < 1)
        return Status::invalid_argument;
    try {
        double max_weight = 0.0;
        for (int64_t e = 0; e < n * k; ++e) max_weight = std::max(max_weight, weight[e]);
        const double epochs = static_cast<double>(n_epochs);
        const double threshold = max_weight / epochs;
        // The kept entries by layout cell (column), placed cells ascending within a column.
        std::vector<int64_t> ptr(static_cast<size_t>(n + 1), 0);
        for (int64_t e = 0; e < n * k; ++e) {
            if (idx[e] < 0 || idx[e] >= n) return Status::invalid_argument;
            if (weight[e] >= threshold) ++ptr[static_cast<size_t>(idx[e] + 1)];
        }
        for (int64_t c = 0; c < n; ++c) ptr[static_cast<size_t>(c + 1)] += ptr[static_cast<size_t>(c)];
        const size_t kept = static_cast<size_t>(ptr[static_cast<size_t>(n)]);
        std::vector<int32_t> rows(kept);
        std::vector<double> values(kept);
        std::vector<int64_t> fill(ptr.begin(), ptr.end() - 1);
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < k; ++j) {
                const double w = weight[i * k + j];
                if (!(w >= threshold)) continue;
                const int64_t slot = fill[static_cast<size_t>(idx[i * k + j])]++;
                rows[static_cast<size_t>(slot)] = static_cast<int32_t>(i);
                values[static_cast<size_t>(slot)] = w;
            }
        out->head.clear();
        out->tail.clear();
        out->period.clear();
        out->head.reserve(kept);
        out->tail.reserve(kept);
        out->period.reserve(kept);
        out->max_weight = max_weight;
        for (int64_t c = 0; c < n; ++c)
            for (int64_t e = ptr[static_cast<size_t>(c)]; e < ptr[static_cast<size_t>(c + 1)]; ++e)
                add_edge(out, rows[static_cast<size_t>(e)], static_cast<int32_t>(c), values[static_cast<size_t>(e)],
                         max_weight, epochs);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

}  // namespace tnx_traj::mcells
