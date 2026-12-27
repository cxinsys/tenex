// Gaussian transfer entropy on the CPU (float64). Same steps and arithmetic as
// gaussian_te_cuda.cu: standardization within segments, lag gathers that never
// cross a segment boundary, row centering, moment blocks, then one Cholesky
// factorization per target and one forward substitution per source. The function of the pair values (log1p of the
// TE) is that of gaussian_te_fixed_math.h, so the bits do not depend on the host. library_math takes that of the C
// library instead (whose last bits can differ between hosts).
#include "torch_bindings.h"
#include "apple_device.h"  // platform-independent declarations for optional shared views
#include <ATen/Parallel.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#include "host_pool.h"
#include <exception>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "degenerate_field.h"
#include "gaussian_te_bartlett.h"
#include "gaussian_te_common.h"
#include "gaussian_te_fixed_math.h"
#include "mapped_fdr.h"

namespace {

using gaussian_te::kMaxConditioning;

// Apple Clang builds without OpenMP compile at::parallel_for into a serial
// loop. Use the package pool for independent rows of the large pair blocks.
template<class F>
void pair_rows(int64_t begin, int64_t end, int64_t grain, const F& fn) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (end - begin <= grain) return fn(begin, end);
    struct Job {
        const F& body;
        std::mutex lock;
        std::exception_ptr error;
    } job{fn, {}, {}};
    tnx_host::run_loop(begin, end, grain, at::get_num_threads(),
        [](void* ptr, int64_t lo, int64_t hi) {
            auto& j = *static_cast<Job*>(ptr);
            try { j.body(lo, hi); }
            catch (...) {
                std::lock_guard<std::mutex> lock(j.lock);
                if (!j.error) j.error = std::current_exception();
            }
        }, &job);
    if (job.error) std::rethrow_exception(job.error);
#else
    at::parallel_for(begin, end, grain, fn);
#endif
}

std::vector<int64_t> segment_starts(const torch::Tensor& starts, int64_t time) {
    TORCH_CHECK(starts.device().is_cpu() && starts.dim() == 1 && starts.numel() >= 1,
                "segment starts must be a non-empty 1-D CPU tensor");
    auto s = starts.to(torch::kInt64).contiguous();
    std::vector<int64_t> out(s.data_ptr<int64_t>(), s.data_ptr<int64_t>() + s.numel());
    TORCH_CHECK(out[0] == 0, "the first segment must start at 0");
    for (size_t i = 1; i < out.size(); ++i)
        TORCH_CHECK(out[i] > out[i - 1] && out[i] < time, "segment starts must increase within [0, T)");
    return out;
}

// Time t of every sample: x(t + tau) is the target future, x(t), x(t - d), ..., x(t - (k - 1) d) its own lags
// (history_step d), y(t - s) for each source lag s the source. lead = max((k - 1) d, largest source lag) steps
// before t must lie in the segment, so pairs never cross a segment boundary.
std::vector<int64_t> sample_times(const std::vector<int64_t>& starts, int64_t time, int64_t tau, int64_t lead) {
    std::vector<int64_t> out;
    for (size_t i = 0; i < starts.size(); ++i) {
        const int64_t a = starts[i], b = (i + 1 < starts.size()) ? starts[i + 1] : time;
        for (int64_t t = a + lead; t + tau <= b - 1; ++t) out.push_back(t);
    }
    return out;
}

struct SegmentScale {
    double mean, sd;
    double apply(double value) const { return sd > 0.0 ? (value - mean) / sd : 0.0; }
};

SegmentScale segment_scale(const double *x, int64_t a, int64_t b, int64_t stride = 1) {
    double mean = 0.0, lo = x[a * stride], hi = x[a * stride];
    for (int64_t t = a; t < b; ++t) {
        mean += x[t * stride];
        lo = std::min(lo, x[t * stride]);
        hi = std::max(hi, x[t * stride]);
    }
    mean /= double(b - a);
    double var = 0.0;
    for (int64_t t = a; t < b; ++t) var += (x[t * stride] - mean) * (x[t * stride] - mean);
    var /= double(b - a);
    // a segment whose values are all equal is constant: sd = 0 (gaussian_te::segment_sd)
    const double sd = gaussian_te::segment_sd(var, lo, hi);
    return {mean, sd};
}

void standardize_segments(double* data, int64_t rows, int64_t time, const std::vector<int64_t>& starts) {
    at::parallel_for(0, rows, 1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r)
            for (size_t i = 0; i < starts.size(); ++i) {
                const int64_t a = starts[i], b = (i + 1 < starts.size()) ? starts[i + 1] : time;
                double* x = data + r * time;
                const auto scale = segment_scale(x, a, b);
                for (int64_t t = a; t < b; ++t) x[t] = scale.apply(x[t]);
            }
    });
}

// Subtract the mean of every row; mean[r] receives the mean of row r (the variances of the rows are compared with
// their mean squares, see centered_variance).
void center_rows(double* buf, int64_t rows, int64_t n, double* mean_out) {
    at::parallel_for(0, rows, 1, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            double* x = buf + r * n;
            double mean = 0.0;
            for (int64_t i = 0; i < n; ++i) mean += x[i];
            mean /= double(n);
            for (int64_t i = 0; i < n; ++i) x[i] -= mean;
            mean_out[r] = mean;
        }
    });
}

// The variance of a centered row (its second moment after center_rows), or 0 for a row that is constant up to
// rounding: gaussian_te::variance_or_zero with the mean square of the row before centering, variance + mean^2.
inline double centered_variance(double variance, double mean) {
    return gaussian_te::variance_or_zero(variance, variance + mean * mean);
}

// out[i * rb + j] = sum_s a[i][s] b[j][s] / n
void moments(const double* a, int64_t ra, const double* b, int64_t rb, int64_t n, double* out) {
#if defined(__APPLE__) && defined(__aarch64__)
    // Centering can turn a sparse input into a dense row. Only prune rows
    // that are exactly zero in the operands actually being multiplied.
    if (ra >= 32 && rb >= 8 && n >= 16 && n <= 65536) {
        auto nonzero_rows = [n](const double *x, int64_t rows) {
            std::vector<int64_t> ids;
            ids.reserve(rows);
            for (int64_t i = 0; i < rows; ++i) {
                const double *p = x + i*n;
                for (int64_t s = 0; s < n; ++s)
                    if (p[s] != 0.0) {
                        ids.push_back(i);
                        break;
                    }
            }
            return ids;
        };
        auto sources = nonzero_rows(a, ra);
        auto targets = nonzero_rows(b, rb);
        if (int64_t(sources.size()) != ra || int64_t(targets.size()) != rb) {
            // Preserve IEEE propagation of zero times a nonfinite operand.
            auto finite = [](double v) { return std::isfinite(v); };
            if (!std::all_of(a, a + ra*n, finite) || !std::all_of(b, b + rb*n, finite)) {
                sources.resize(ra);
                targets.resize(rb);
                std::iota(sources.begin(), sources.end(), 0);
                std::iota(targets.begin(), targets.end(), 0);
            } else {
                std::fill_n(out, ra*rb, 0.0);
                if (sources.empty() || targets.empty()) return;
            }
        }
        const int64_t rows = sources.size(), cols = targets.size();
        // Reuse each packed target word across four independent source
        // rows. Pad only the lane indices, never the stored time series.
        const int64_t panels = (cols + 7) / 8;
        auto pack = [&](double *block, int64_t j, int width) {
            const double *y[8];
            for (int k = 0; k < 8; ++k)
                y[k] = b + targets[j + std::min(k, width-1)]*n;
            for (int64_t s = 0; s < n; ++s)
                for (int k = 0; k < 8; ++k) block[8*s+k] = y[k][s];
        };
        auto multiply = [&](const double *block, int64_t j, int width, int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; i += 4) {
                const int height = std::min<int64_t>(4, rows-i);
                const double *x[4];
                for (int r = 0; r < 4; ++r)
                    x[r] = a + sources[i + std::min(r, height-1)]*n;
                float64x2_t sums[4][4] = {};
                for (int64_t s = 0; s < n; ++s)
                    for (int r = 0; r < 4; ++r)
                        for (int k = 0; k < 4; ++k) {
                            auto v = vld1q_f64(block+8*s+2*k);
                            sums[r][k] = vaddq_f64(sums[r][k], vmulq_n_f64(v, x[r][s]));
                        }
                for (int r = 0; r < height; ++r) {
                    double *dst = out + sources[i+r]*rb;
                    for (int k = 0; k < width; ++k)
                        dst[targets[j+k]] = sums[r][k/2][k%2] / double(n);
                }
            }
        };
        // Workers take independent source ranges across panels. The first
        // consumer packs its panel while other panels can already compute.
        // Publish it once, then keep it read-only until all shards join.
        const int64_t workers = at::get_num_threads();
        const int64_t shards = std::min((rows + 31) / 32, (4*workers + panels-1) / panels);
        // Shard only underfilled, substantial jobs. Keep at most one
        // panel per worker, as in the unsharded path, and cap at 8 MiB.
        if (workers > 1 && panels <= workers && shards > 1 && rows*n >= (1 << 17) &&
            panels * 8 * n <= (1 << 20)) {
            std::vector<std::once_flag> ready(panels);
            std::unique_ptr<double[]> packed(new double[panels * 8 * n]);
            const int64_t span = 4 * ((rows + 4*shards - 1) / (4*shards));
            pair_rows(0, panels*shards, 1, [&](int64_t lo, int64_t hi) {
                for (int64_t task = lo; task < hi; ++task) {
                    const int64_t panel = task % panels, j = panel*8;
                    const int64_t begin = (task / panels)*span;
                    const int width = std::min<int64_t>(8, cols-j);
                    double *block = packed.get() + j*n;
                    std::call_once(ready[panel], [&] { pack(block, j, width); });
                    multiply(block, j, width, begin, std::min(rows, begin+span));
                }
            });
        } else {
            pair_rows(0, panels, 1, [&](int64_t first, int64_t last) {
                std::vector<double> block(8*n);
                for (int64_t j = first*8; j < last*8; j += 8) {
                    const int width = std::min<int64_t>(8, cols-j);
                    pack(block.data(), j, width);
                    multiply(block.data(), j, width, 0, rows);
                }
            });
        }
        return;
    }
#endif
    at::parallel_for(0, ra, 1, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i)
            for (int64_t j = 0; j < rb; ++j) {
                double v = 0.0;
                const double* x = a + i * n;
                const double* y = b + j * n;
                for (int64_t s = 0; s < n; ++s) v += x[s] * y[s];
                out[i * rb + j] = v / double(n);
            }
    });
}

void unstandardized_pairs(const std::vector<double>& x, int64_t time, const std::vector<int64_t>& ts, int64_t tau,
                          int64_t k, int64_t history_step, std::vector<double>& S, int64_t ns, int64_t l,
                          const int64_t* src, std::vector<double>& Cb, int64_t mc, bool library_math, double* te_p,
                          double* pc_p, double* pv_p, int64_t n);

template<class Cross>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> compute_impl(
        torch::Tensor data, torch::Tensor conditions, torch::Tensor starts_t, torch::Tensor sources_t,
        int64_t tau, int64_t history, bool standardize, int64_t history_step, torch::Tensor source_lags,
        bool library_math, int64_t target_block, const std::vector<torch::Tensor>& buffers,
        const Cross& cross_moments,
        const apple_te::MomentPlan *plan = nullptr) {
    TORCH_CHECK(standardize || cross_moments.is_none(), "cross moments require standardized segments");
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.scalar_type() == torch::kFloat64,
                "data must be a 2-D float64 CPU tensor (variables x time)");
    TORCH_CHECK(conditions.device().is_cpu() && conditions.dim() == 2 && conditions.scalar_type() == torch::kFloat64,
                "conditions must be a 2-D float64 CPU tensor (conditions x time)");
    const int64_t n = data.size(0), time = data.size(1), m = conditions.size(0);
    TORCH_CHECK(conditions.size(1) == time, "conditions must have the time length of data");
    TORCH_CHECK(tau >= 1, "tau must be >= 1");
    TORCH_CHECK(history >= 1 && history <= gaussian_te::kMaxHistory, "history must be in [1, ", gaussian_te::kMaxHistory, "]");
    TORCH_CHECK(m <= gaussian_te::kMaxConditions, "at most ", gaussian_te::kMaxConditions, " conditions are supported");
    TORCH_CHECK(history_step >= 1, "history_step must be >= 1");
    TORCH_CHECK(target_block >= 1, "target_block must be >= 1");
    // the own lags and tau within the series (and the products below in range): no sample reads before it otherwise
    TORCH_CHECK(tau < time && (history == 1 || history_step <= (time - 1) / (history - 1)),
                "too few samples for the conditioning set: tau and (history - 1) x history_step must be below the "
                "length of the series");
    auto lag_t = source_lags.to(torch::kInt64).contiguous();
    const int64_t l = lag_t.numel();
    TORCH_CHECK(l >= 1 && l <= gaussian_te::kMaxSourceLags, "source_lags must hold 1 to ", gaussian_te::kMaxSourceLags,
                " lags");
    const int64_t* lag = lag_t.data_ptr<int64_t>();
    int64_t lead = (history - 1) * history_step;
    for (int64_t a = 0; a < l; ++a) {
        TORCH_CHECK(lag[a] >= 0, "source lags must be >= 0");
        // a source lag within the series (and the sample times below in range): checked before any work
        TORCH_CHECK(lag[a] < time, "too few samples for the conditioning set: every source lag must be below the "
                    "length of the series");
        lead = std::max(lead, lag[a]);
    }
    const std::vector<int64_t> starts = segment_starts(starts_t, time);
    TORCH_CHECK(sources_t.device().is_cpu() && sources_t.dim() == 1 && sources_t.numel() >= 1,
                "sources must be a non-empty 1-D CPU tensor of variable indices");
    auto src_t = sources_t.to(torch::kInt64).contiguous();
    const int64_t ns = src_t.numel();
    const int64_t* src = src_t.data_ptr<int64_t>();
    for (int64_t i = 0; i < ns; ++i) TORCH_CHECK(src[i] >= 0 && src[i] < n, "source index out of range");
    const int64_t k = history, mc = 2 * m, q = k + mc;
    TORCH_CHECK(q <= kMaxConditioning, "conditioning set too large");
    // Metal gathers contiguous runs within each contributing segment. Skip
    // the O(time) sample index and the standardized copy of the full series.
    struct Span { int64_t begin, end, count; };
    std::vector<Span> spans;
    std::vector<int64_t> ts;
    int64_t N = 0;
    if (plan) {
        for (size_t j = 0; j < starts.size(); ++j) {
            const int64_t a = starts[j], b = j + 1 < starts.size() ? starts[j + 1] : time;
            if (b - a <= lead + tau) continue;
            spans.push_back({a, b, b - a - lead - tau});
            N += spans.back().count;
        }
    } else {
        ts = sample_times(starts, time, tau, lead);
        N = int64_t(ts.size());
    }
    const int64_t nv = ns * l;
    TORCH_CHECK(N > q + l + 1, "too few samples for the conditioning set: ", N, " samples, ", q + l, " regressors");

    bool reuse_current = plan && l == 1 && lag[0] == 0 && ns == n;
    for (int64_t i = 0; reuse_current && i < ns; ++i) reuse_current = src[i] == i;
    std::vector<SegmentScale> scales;
    std::vector<double> x, c;
    const auto *raw = data.data_ptr<double>();
    const auto rs = data.stride(0), cs = data.stride(1);
    const auto grain = std::max<int64_t>(1, 32768 / time);
    if (plan) {
        // Every variable is a target. Compute its scales once even when the
        // source list is filtered, reordered, or contains several lags.
        scales.resize(n * spans.size());
        pair_rows(0, n, grain, [&](int64_t lo, int64_t hi) {
            for (int64_t r = lo; r < hi; ++r)
                for (size_t j = 0; j < spans.size(); ++j)
                    scales[r * spans.size() + j] =
                        segment_scale(raw + r*rs, spans[j].begin, spans[j].end, cs);
        });
    } else {
        const auto data_c = data.contiguous(), cond_c = conditions.contiguous();
        x.assign(data_c.data_ptr<double>(), data_c.data_ptr<double>() + n * time);
        if (m) c.assign(cond_c.data_ptr<double>(), cond_c.data_ptr<double>() + m * time);
        if (standardize) {
            standardize_segments(x.data(), n, time, starts);
            if (m) standardize_segments(c.data(), m, time, starts);
        }
    }
    const int64_t block = std::min<int64_t>(n, target_block);
    std::vector<double> host_source, Cb(mc * N);
    apple_te::MomentPlan::Views views;
    if (plan) {
        TORCH_CHECK(nv <= INT_MAX && block <= INT_MAX && N < INT_MAX - 512, "Gaussian group too large");
        views = plan->prepare(int(nv), int(block), int(N), int(k), reuse_current);
    }
    double *S = views.source;
    if (!S) {
        host_source.resize(nv * N);
        S = host_source.data();
    }
    auto gather = [&](int64_t offset, int64_t count, double *dst, int64_t shift, bool sources = false) {
        pair_rows(0, count, grain, [&](int64_t lo, int64_t hi) {
            for (int64_t r = lo; r < hi; ++r) {
                const int64_t index = sources ? src[r / l] : offset + r;
                const int64_t delta = sources ? -lag[r % l] : shift;
                const double *row = raw + index * rs;
                double *out = dst + r * N;
                for (size_t j = 0; j < spans.size(); ++j) {
                    const auto& span = spans[j];
                    const auto scale = scales[index * spans.size() + j];
                    const double *in = row + (span.begin + lead + delta) * cs;
                    for (int64_t t = 0; t < span.count; ++t) *out++ = scale.apply(in[t * cs]);
                }
            }
        });
    };
    if (plan) {
        gather(0, nv, S, 0, true);
        for (int64_t r = 0; r < m; ++r) {
            const auto *row = conditions.data_ptr<double>() + r * conditions.stride(0);
            const auto stride = conditions.stride(1);
            auto *future = Cb.data() + r * N;
            auto *current = future + m * N;
            for (const auto& span : spans) {
                const auto scale = segment_scale(row, span.begin, span.end, stride);
                for (int64_t s = 0; s < span.count; ++s) {
                    const auto t = span.begin + lead + s;
                    *future++ = scale.apply(row[(t + tau) * stride]);
                    *current++ = scale.apply(row[t * stride]);
                }
            }
        }
    } else {
        for (int64_t i = 0; i < ns; ++i)
            for (int64_t a = 0; a < l; ++a)
                for (int64_t s = 0; s < N; ++s) S[(i * l + a) * N + s] = x[src[i] * time + ts[s] - lag[a]];
        for (int64_t r = 0; r < m; ++r)
            for (int64_t s = 0; s < N; ++s) {
                Cb[r * N + s] = c[r * time + ts[s] + tau];
                Cb[(m + r) * N + s] = c[r * time + ts[s]];
            }
    }
    // A mapped call provides the three writable output matrices, including any temporary
    // float64 work arrays. Keep the usual allocation for calls without supplied buffers.
    TORCH_CHECK(buffers.empty() || buffers.size() == 3, "expected three Gaussian output buffers");
    for (const auto& buf : buffers)
        TORCH_CHECK(buf.device().is_cpu() && buf.scalar_type() == torch::kFloat64 && buf.is_contiguous() &&
                    buf.dim() == 2 && buf.size(0) == ns && buf.size(1) == n, "invalid Gaussian output buffer");
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    auto te = buffers.empty() ? torch::zeros({ns, n}, opts) : buffers[0].zero_();
    auto pc = buffers.empty() ? torch::zeros({ns, n}, opts) : buffers[1].zero_();
    auto pv = buffers.empty() ? torch::ones({ns, n}, opts) : buffers[2].fill_(1.0);
    if (!standardize) {
        // one intercept over the whole series (segment_standardize=False): the residuals in the space of the samples
        // (unstandardized_pairs), so that offsets between the segments far above the spread cost no digits
        unstandardized_pairs(x, time, ts, tau, k, history_step, host_source, ns, l, src, Cb, mc, library_math,
                             te.data_ptr<double>(), pc.data_ptr<double>(), pv.data_ptr<double>(), n);
        return {te, pc, pv, N};
    }
    std::vector<double> mS(nv), mC(std::max<int64_t>(mc, 1));  // row means before centering
    center_rows(S, nv, N, mS.data());
    if (mc) center_rows(Cb.data(), mc, N, mC.data());
    std::vector<double> CC(mc * mc), SC(nv * mc), vS(nv), SS(l > 1 ? ns * l * l : 0);
    if (mc) {
        moments(Cb.data(), mc, Cb.data(), mc, N, CC.data());
        moments(S, nv, Cb.data(), mc, N, SC.data());
        for (int64_t a = 0; a < mc; ++a) CC[a * mc + a] = centered_variance(CC[a * mc + a], mC[a]);
    }
    at::parallel_for(0, nv, 1, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            double v = 0.0;
            for (int64_t s = 0; s < N; ++s) v += S[i * N + s] * S[i * N + s];
            vS[i] = centered_variance(v / double(N), mS[i]);
        }
    });
    if (l > 1)                                               // covariances among the lags of each source
        for (int64_t i = 0; i < ns; ++i) {
            double* ss = SS.data() + i * l * l;
            moments(S + i * l * N, l, S + i * l * N, l, N, ss);
            for (int64_t a = 0; a < l; ++a) ss[a * l + a] = centered_variance(ss[a * l + a], mS[i * l + a]);
        }

    double* te_p = te.data_ptr<double>();
    double* pc_p = pc.data_ptr<double>();
    double* pv_p = pv.data_ptr<double>();
    // the targets of one block (their series, centered rows and moments with the sources): the plan of the call
    // (gaussian_te.cpu_host_plan) sets it, and each target reads only its own rows, so the block changes no value
    const int64_t first = reuse_current ? 1 : 0;
    // Store future and history panels directly in their GPU-visible slots.
    double *F = views.future;
    double *SF = views.last_product;
    std::vector<double> future_storage, past_storage, FC, PC, sf_storage, sp_storage, mF, mP;
    double *P = views.past;
    double *SP = views.past_products;
    if (!P && k > first) {
        past_storage.resize((k - first) * block * N);
        P = past_storage.data();
    }
    if (!SP) {
        sp_storage.resize(k * nv * block);
        SP = sp_storage.data();
    }
    if (!SF) {
        sf_storage.resize(nv * block);
        SF = sf_storage.data();
    }
    if (!F) {
        future_storage.resize(block * N);
        F = future_storage.data();
    }
    for (int64_t g0 = 0; g0 < n; g0 += block) {
        const int64_t nb = std::min(block, n - g0);
        auto past = [&](int64_t j) {
            return j < first ? S + g0 * N : P + (j - first) * nb * N;
        };
        if (plan) {
            gather(g0, nb, F, tau);
            for (int64_t j = first; j < k; ++j) gather(g0, nb, past(j), -j * history_step);
        } else for (int64_t gl = 0; gl < nb; ++gl) {
            const double* xg = x.data() + (g0 + gl) * time;
            for (int64_t s = 0; s < N; ++s) {
                F[gl * N + s] = xg[ts[s] + tau];
                for (int64_t j = first; j < k; ++j) past(j)[gl * N + s] = xg[ts[s] - j * history_step];
            }
        }
        mF.assign(nb, 0.0);
        mP.assign(k * nb, 0.0);
        center_rows(F, nb, N, mF.data());
        if (k > first) center_rows(P, (k - first) * nb, N, mP.data() + first * nb);
        // Staged backends supply only the two large products. The synchronous
        // callback may not retain views of the vectors beyond this block.
        auto cross = [&](double* y, double* result, int source_row = -1) {
            if (plan) {
                plan->run(S, y, result, int(nv), int(nb), int(N), source_row);
            } else if (cross_moments.is_none()) {
                moments(S, nv, y, nb, N, result);
            } else {
                cross_moments(torch::from_blob(S, {nv, N}, opts),
                              torch::from_blob(y, {nb, N}, opts),
                              torch::from_blob(result, {nv, nb}, opts));
            }
        };
        // Run F last when SF aliases the Metal scratch result. All consumers
        // below join before the following panel can overwrite that buffer.
        if (!views.last_product) cross(F, SF);
        for (int64_t j = 0; j < k; ++j)
            cross(past(j), SP + j * nv * nb, j < first ? int(g0) : -1);
        if (views.last_product) cross(F, SF);
        FC.assign(nb * std::max<int64_t>(mc, 1), 0.0);
        PC.assign(k * nb * std::max<int64_t>(mc, 1), 0.0);
        if (mc) {
            moments(F, nb, Cb.data(), mc, N, FC.data());
            for (int64_t j = 0; j < k; ++j) moments(past(j), nb, Cb.data(), mc, N, PC.data() + j * nb * mc);
        }
        pair_rows(0, nb, 2, [&](int64_t l0, int64_t l1) {
            double A[kMaxConditioning * kMaxConditioning], bF[kMaxConditioning], wF[kMaxConditioning],
                bS[kMaxConditioning], wS[kMaxConditioning];
            int keep[kMaxConditioning];
            for (int64_t gl = l0; gl < l1; ++gl) {
                const int64_t g = g0 + gl;
                const double* f = F + gl * N;
                double vF = 0.0;
                for (int64_t s = 0; s < N; ++s) vF += f[s] * f[s];
                vF = centered_variance(vF / double(N), mF[gl]);
                for (int64_t i = 0; i < k; ++i) {
                    const double* pi = past(i) + gl * N;
                    double v = 0.0;
                    for (int64_t s = 0; s < N; ++s) v += f[s] * pi[s];
                    bF[i] = v / double(N);
                    for (int64_t j = 0; j <= i; ++j) {
                        const double* pj = past(j) + gl * N;
                        double w = 0.0;
                        for (int64_t s = 0; s < N; ++s) w += pi[s] * pj[s];
                        A[i * q + j] = A[j * q + i] = w / double(N);
                    }
                    A[i * q + i] = centered_variance(A[i * q + i], i < first ? mS[g] : mP[i * nb + gl]);
                    for (int64_t cc = 0; cc < mc; ++cc) A[i * q + k + cc] = A[(k + cc) * q + i] = PC[(i * nb + gl) * mc + cc];
                }
                for (int64_t a = 0; a < mc; ++a) {
                    bF[k + a] = FC[gl * mc + a];
                    for (int64_t b = 0; b < mc; ++b) A[(k + a) * q + k + b] = CC[a * mc + b];
                }
                gaussian_te::cholesky_drop(A, int(q), keep);
                gaussian_te::forward_solve(A, keep, int(q), bF, wF);
                double rF = vF;
                for (int64_t i = 0; i < q; ++i) rF -= wF[i] * wF[i];
                rF = gaussian_te::residual_or_zero(rF, vF);
                if (l > 1) {
                    double M[gaussian_te::kMaxSourceLags * gaussian_te::kMaxSourceLags],
                        vv[gaussian_te::kMaxSourceLags], W[gaussian_te::kMaxSourceLags * kMaxConditioning];
                    double lag_variance[gaussian_te::kMaxSourceLags];
                    for (int64_t i = 0; i < ns; ++i) {
                        if (src[i] == g) continue;                   // self-pairs are not computed
                        for (int64_t a = 0; a < l; ++a) {
                            const int64_t r = i * l + a;
                            lag_variance[a] = SS[(i * l + a) * l + a];
                            for (int64_t j = 0; j < k; ++j) bS[j] = SP[(j * nv + r) * nb + gl];
                            for (int64_t c2 = 0; c2 < mc; ++c2) bS[k + c2] = SC[r * mc + c2];
                            gaussian_te::forward_solve(A, keep, int(q), bS, W + a * q);
                            double cov = SF[r * nb + gl];
                            for (int64_t j = 0; j < q; ++j) cov -= wF[j] * W[a * q + j];
                            vv[a] = cov;
                            for (int64_t b = 0; b <= a; ++b) {
                                double mv = SS[(i * l + a) * l + b];
                                for (int64_t j = 0; j < q; ++j) mv -= W[a * q + j] * W[b * q + j];
                                M[a * l + b] = M[b * l + a] = mv;
                            }
                        }
                        using gaussian_te::block_value;
                        const auto v =
                            library_math
                                ? block_value<gaussian_te::LibraryMath>(M, vv, int(l), rF, double(N), lag_variance)
                                : block_value<gaussian_te::FixedMath>(M, vv, int(l), rF, double(N), lag_variance);
                        te_p[i * n + g] = v.te_bits;
                        pc_p[i * n + g] = v.partial_correlation;
                        pv_p[i * n + g] = v.p_value;
                    }
                    continue;
                }
                for (int64_t i = 0; i < ns; ++i) {
                    if (src[i] == g) continue;                       // self-pairs are not computed
                    for (int64_t j = 0; j < k; ++j) bS[j] = SP[(j * nv + i) * nb + gl];
                    for (int64_t a = 0; a < mc; ++a) bS[k + a] = SC[i * mc + a];
                    gaussian_te::forward_solve(A, keep, int(q), bS, wS);
                    double rS = vS[i], cov = SF[i * nb + gl];
                    for (int64_t j = 0; j < q; ++j) {
                        rS -= wS[j] * wS[j];
                        cov -= wF[j] * wS[j];
                    }
                    rS = gaussian_te::residual_or_zero(rS, vS[i]);
                    const auto v = library_math
                                       ? gaussian_te::pair_value<gaussian_te::LibraryMath>(cov, rF, rS, double(N))
                                       : gaussian_te::pair_value<gaussian_te::FixedMath>(cov, rF, rS, double(N));
                    te_p[i * n + g] = v.te_bits;
                    pc_p[i * n + g] = v.partial_correlation;
                    pv_p[i * n + g] = v.p_value;
                }
            }
        });
    }
    return {te, pc, pv, N};
}

// The host-independent functions of gaussian_te_fixed_math.h on every element of a float64 CPU tensor, for the
// tests of their accuracy: name 'log1p' (the TE of the pair values and the analytic p-values), 'exp' (the analytic
// p-values) or 'expm1' (the R^2 of the Gaussian surrogate test).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> compute(
        torch::Tensor data, torch::Tensor conditions, torch::Tensor starts_t, torch::Tensor sources_t,
        int64_t tau, int64_t history, bool standardize, int64_t history_step, torch::Tensor source_lags,
        bool library_math, int64_t target_block, const std::vector<torch::Tensor>& buffers,
        const pybind11::object& cross_moments) {
#ifdef TENEX_APPLE_NETWORK
    if (pybind11::isinstance<pybind11::tuple>(cross_moments)) {
        struct Group {
            std::string root;
            std::vector<std::string> devices;
            apple_te::MomentPlan plan;
            bool is_none() const { return false; }
            void operator()(torch::Tensor a, torch::Tensor b, torch::Tensor out) const {
                TORCH_CHECK(a.size(0) <= INT_MAX && b.size(0) <= INT_MAX && a.size(1) < INT_MAX - 512,
                            "Gaussian group too large");
                apple_te::grouped_cross(root, devices, a.data_ptr<double>(), b.data_ptr<double>(),
                                        out.data_ptr<double>(), a.size(0), b.size(0), a.size(1), true);
            }
        };
        Group group;
        auto args = cross_moments.cast<pybind11::tuple>();
        TORCH_CHECK(args.size() == 2, "expected Metal root and memory budget or device list");
        group.root = args[0].cast<std::string>();
        if (pybind11::isinstance<pybind11::int_>(args[1]))
            group.plan = apple_te::make_moment_plan(group.root, args[1].cast<uint64_t>());
        else
            group.devices = args[1].cast<std::vector<std::string>>();
        pybind11::gil_scoped_release release;
        return compute_impl(data, conditions, starts_t, sources_t, tau, history, standardize, history_step,
                            source_lags, library_math, target_block, buffers, group, group.plan.run ? &group.plan : nullptr);
    }
#endif
    return compute_impl(data,conditions,starts_t,sources_t,tau,history,standardize,history_step,source_lags,
                        library_math,target_block,buffers,cross_moments);
}

torch::Tensor fixed_math(const std::string& name, torch::Tensor x) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat64, "fixed_math: a float64 CPU tensor");
    double (*f)(double) = name == "log1p" ? gaussian_te::fixed_math::log1p
                          : name == "exp" ? gaussian_te::fixed_math::exp
                          : name == "expm1" ? gaussian_te::fixed_math::expm1 : nullptr;
    TORCH_CHECK(f != nullptr, "fixed_math: name must be 'log1p', 'exp' or 'expm1'");
    auto in = x.contiguous();
    auto out = torch::empty_like(in);
    const double* a = in.data_ptr<double>();
    double* b = out.data_ptr<double>();
    at::parallel_for(0, in.numel(), 4096, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) b[i] = f(a[i]);
    });
    return out;
}

// Variables of one block of series_kurtosis: the sums of a block stay in the L1 cache while the samples go by.
constexpr int64_t kKurtosisVariables = 256;

// Rounding bounds of the skewness g and the kurtosis k of series_moments: |g - g*| and |k - k*| for the moments g*
// and k* of the same values in exact arithmetic. u = 2^-53 is the unit roundoff and gamma(n) = n u / (1 - n u) the
// bound of n roundings. For a unit (a segment, or the whole series) of L values v with the sums of kurtosis_block in
// the scaled units of the unit (f a power of two): the mean m = sum(v) / L, the centered values c = v - m and their
// mean m' = sum(c) / L, and the deviations d = (c - m') f (two passes of the mean, so the bounds below scale with the
// spread of the values and not with their distance from zero):
//   - m is within delta1 = gamma(L + 1) A1 / L of the exact mean (A1 = sum |v| f), each c within u |v - m| of v - m,
//     so c = (v - m) + eta with |eta| <= u |e| + h, h = u delta1, for the deviations e from the exact mean, and m + m'
//     is within delta = gamma(L + 2) A1c / L + 2 h of the exact mean (A1c = sum |c| f)
//   - the deviations from the exact mean e (sum e = 0) satisfy sum (e - delta)^2 = sum e^2 + L delta^2,
//     sum (e - delta)^3 = sum e^3 - 3 delta sum e^2 - L delta^3 and sum (e - delta)^4 = sum e^4 - 4 delta sum e^3 +
//     6 delta^2 sum e^2 + L delta^4, and a term moved by at most h changes the sums of the powers 2, 3 and 4 by at
//     most 2 h A1c + L h^2, 3 h s2 + 3 h^2 A1c + L h^3 and 4 h A3 + 6 h^2 s2 + 4 h^3 A1c + L h^4
//   - every term d^p carries at most p + 4 roundings (two subtractions, raised to the power p, and the products) and
//     the sum of the L terms L - 1 more, so the rounding of the sum of the p-th powers is at most gamma(L + p + 3)
//     times the sum of their magnitudes (s2, A3 = sum |d|^3, s4)
//   so s2, s3 and s4 are within e2 = L delta^2 + 2 h A1c + L h^2 + gamma(L + 5) s2, e3 = 3 (delta + h) (s2 + e2) +
//   L delta^3 + 3 h^2 A1c + L h^3 + gamma(L + 6) A3 and e4 = 4 (delta + h) A3 + 6 (delta^2 + h^2) (s2 + e2) + L delta^4
//   + 4 h^3 A1c + L h^4 + gamma(L + 7) s4 of the exact sums. Standardized, the unit adds s2 / var (L, within 3 u L),
//   s3 / var^1.5 and s4 / var^2 with var = s2 / L within the relative error rv = e2 / s2 + u of the exact variance,
//   so its third and fourth sums are within (e3 + 1.5 |s3| rv + 3 u |s3|) / var^1.5 and (e4 + 2 s4 rv + 3 u s4) /
//   var^2. Without standardization the unit adds s2, s3 and s4 as they are.
inline double rounding_gamma(double n) {
    constexpr double u = 0x1p-53;
    return n * u / (1.0 - n * u);
}

inline void unit_rounding(double L, double a1, double a1c, double s2, double s3, double a3, double s4, double var,
                          bool standardize, double& e_second, double& e_third, double& e_fourth, double& third_abs) {
    constexpr double u = 0x1p-53;
    const double h = u * (rounding_gamma(L + 1.0) * a1 / L);
    const double delta = rounding_gamma(L + 2.0) * a1c / L + 2.0 * h;
    const double e2 = L * delta * delta + 2.0 * h * a1c + L * h * h + rounding_gamma(L + 5.0) * s2;
    const double e3 = 3.0 * (delta + h) * (s2 + e2) + L * delta * delta * delta + 3.0 * h * h * a1c + L * h * h * h +
                      rounding_gamma(L + 6.0) * a3;
    const double e4 = 4.0 * (delta + h) * a3 + 6.0 * (delta * delta + h * h) * (s2 + e2) +
                      L * delta * delta * delta * delta + 4.0 * h * h * h * a1c + L * h * h * h * h +
                      rounding_gamma(L + 7.0) * s4;
    if (standardize) {
        const double rv = e2 / s2 + u, v15 = var * std::sqrt(var);
        e_second += 3.0 * u * L;
        e_third += (e3 + (1.5 * rv + 3.0 * u) * std::fabs(s3)) / v15;
        e_fourth += (e4 + (2.0 * rv + 3.0 * u) * s4) / (var * var);
        third_abs += std::fabs(s3) / v15;
    } else {
        e_second += e2;
        e_third += e3;
        e_fourth += e4;
        third_abs += std::fabs(s3);
    }
}

// The bounds of g = sqrt(T) third / second^1.5 and k = T fourth / second^2 from the bounds of the sums over the
// units (plus gamma(units) of the sums for their additions): E_g = 2 (sqrt(T) (E_third + 1.5 |third| E_second /
// second) / second^1.5 + 5 u |g|) and E_k = 2 (T (E_fourth + 2 fourth E_second / second) / second^2 + 5 u k). The
// factor 2 covers the terms of second order in the relative errors that the first-order bounds leave out. out[0] =
// E_g, out[1] = E_k (0 for a variable without variation).
inline void rounding_bounds(double T, double units, double second, double third, double fourth, double g, double k,
                            double e_second, double e_third, double e_fourth, double third_abs, double* out) {
    constexpr double u = 0x1p-53;
    out[0] = out[1] = 0.0;
    if (!(second > 0.0)) return;
    const double gu = rounding_gamma(units);
    const double es = e_second + gu * second, et = e_third + gu * third_abs, ef = e_fourth + gu * fourth;
    const double s15 = second * std::sqrt(second);
    out[0] = 2.0 * (std::sqrt(T) * (et + 1.5 * std::fabs(third) * es / second) / s15 + 5.0 * u * std::fabs(g));
    out[1] = 2.0 * (T * (ef + 2.0 * fourth * es / second) / (second * second) + 5.0 * u * k);
}

// series_kurtosis of the variables [v0, v1). For each unit the mean of each variable, the mean of its values minus
// that mean (two passes), then the sums of the squares and of the fourth powers of its deviations, every sum in
// float64 in the order of the samples, so the layout of the data and the thread count change no bit. The deviations are scaled by a power of two from the largest magnitude of the
// variable (exact), so the fourth powers stay in range wherever the squares of the values do. Skew: also the sums of
// the third powers, and the skewness of each variable in skew (the third moment over the second to the power 1.5, of
// the same standardized values), with the same kurtosis bits, and in bound the rounding bounds of the skewness and of
// the kurtosis (rounding_bounds).
template <typename T, bool Skew = false>
void kurtosis_block(const T* x, int64_t v0, int64_t v1, int64_t n, int64_t time, bool sample_major,
                    const std::vector<int64_t>& starts, bool standardize, double* out, double* skew = nullptr,
                    double* bound = nullptr) {
    const int64_t w = v1 - v0;
    std::vector<double> mean(w), top(w), scale(w), s2(w), s4(w), second(w, 0.0), fourth(w, 0.0), lo(w), hi(w);
    std::vector<double> s3(Skew ? w : 0), third(Skew ? w : 0, 0.0);
    // rounding bounds (Skew): sums of |x| f and |d|^3 of a unit, and the bounds of the sums over the units
    std::vector<double> s1a(Skew ? w : 0), s3a(Skew ? w : 0), e_second(Skew ? w : 0, 0.0), e_third(Skew ? w : 0, 0.0),
        e_fourth(Skew ? w : 0, 0.0), third_abs(Skew ? w : 0, 0.0), s1c(Skew ? w : 0);
    std::vector<double> rest(w);                                 // mean of the values minus the mean (second pass)
    for (size_t i = 0; i < starts.size(); ++i) {
        const int64_t a = starts[i], b = (i + 1 < starts.size()) ? starts[i + 1] : time;
        std::fill(mean.begin(), mean.end(), 0.0);
        std::fill(top.begin(), top.end(), 0.0);
        std::fill(s2.begin(), s2.end(), 0.0);
        std::fill(s4.begin(), s4.end(), 0.0);
        std::fill(s3.begin(), s3.end(), 0.0);
        std::fill(s1a.begin(), s1a.end(), 0.0);
        std::fill(s3a.begin(), s3a.end(), 0.0);
        std::fill(s1c.begin(), s1c.end(), 0.0);
        std::fill(rest.begin(), rest.end(), 0.0);
        if (sample_major) {
            for (int64_t j = 0; j < w; ++j) lo[j] = hi[j] = double(x[a * n + v0 + j]);
            for (int64_t t = a; t < b; ++t) {
                const T* row = x + t * n + v0;
                for (int64_t j = 0; j < w; ++j) {
                    const double v = double(row[j]);
                    mean[j] += v;
                    top[j] = std::max(top[j], std::fabs(v));
                    lo[j] = std::min(lo[j], v);
                    hi[j] = std::max(hi[j], v);
                }
            }
        } else {
            for (int64_t j = 0; j < w; ++j) {
                const T* row = x + (v0 + j) * time;
                double sum = 0.0, largest = 0.0, low = double(row[a]), high = double(row[a]);
                for (int64_t t = a; t < b; ++t) {
                    const double v = double(row[t]);
                    sum += v;
                    largest = std::max(largest, std::fabs(v));
                    low = std::min(low, v);
                    high = std::max(high, v);
                }
                mean[j] = sum;
                top[j] = largest;
                lo[j] = low;
                hi[j] = high;
            }
        }
        for (int64_t j = 0; j < w; ++j) {
            mean[j] /= double(b - a);
            scale[j] = (top[j] > 0.0 && std::isfinite(top[j])) ? std::ldexp(1.0, -std::ilogb(top[j])) : 1.0;
        }
        // second pass: the mean of the values minus the mean (and for the bounds the sums of |v| f and |v - m| f)
        if (sample_major) {
            for (int64_t t = a; t < b; ++t) {
                const T* row = x + t * n + v0;
                for (int64_t j = 0; j < w; ++j) {
                    const double c = double(row[j]) - mean[j];
                    rest[j] += c;
                    if (Skew) {
                        s1a[j] += std::fabs(double(row[j])) * scale[j];
                        s1c[j] += std::fabs(c) * scale[j];
                    }
                }
            }
        } else {
            for (int64_t j = 0; j < w; ++j) {
                const T* row = x + (v0 + j) * time;
                const double m = mean[j], f = scale[j];
                double r = 0.0, a1 = 0.0, a1c = 0.0;
                for (int64_t t = a; t < b; ++t) {
                    const double c = double(row[t]) - m;
                    r += c;
                    if (Skew) {
                        a1 += std::fabs(double(row[t])) * f;
                        a1c += std::fabs(c) * f;
                    }
                }
                rest[j] = r;
                if (Skew) {
                    s1a[j] = a1;
                    s1c[j] = a1c;
                }
            }
        }
        for (int64_t j = 0; j < w; ++j) rest[j] /= double(b - a);
        if (sample_major) {
            for (int64_t t = a; t < b; ++t) {
                const T* row = x + t * n + v0;
                for (int64_t j = 0; j < w; ++j) {
                    const double d = ((double(row[j]) - mean[j]) - rest[j]) * scale[j], q = d * d;
                    s2[j] += q;
                    s4[j] += q * q;
                    if (Skew) {
                        const double c = q * d;
                        s3[j] += c;
                        s3a[j] += std::fabs(c);
                    }
                }
            }
        } else {
            for (int64_t j = 0; j < w; ++j) {
                const T* row = x + (v0 + j) * time;
                const double m = mean[j], m2 = rest[j], f = scale[j];
                double p2 = 0.0, p4 = 0.0, p3 = 0.0, a3 = 0.0;
                for (int64_t t = a; t < b; ++t) {
                    const double d = ((double(row[t]) - m) - m2) * f, q = d * d;
                    p2 += q;
                    p4 += q * q;
                    if (Skew) {
                        const double c = q * d;
                        p3 += c;
                        a3 += std::fabs(c);
                    }
                }
                s2[j] = p2;
                s4[j] = p4;
                if (Skew) {
                    s3[j] = p3;
                    s3a[j] = a3;
                }
            }
        }
        for (int64_t j = 0; j < w; ++j) {
            const double var = s2[j] / double(b - a);
            // a unit whose values are all equal is constant: no deviation (the rule of gaussian_te::segment_sd)
            if (gaussian_te::segment_sd(var, lo[j], hi[j]) > 0.0) {
                second[j] += standardize ? s2[j] / var : s2[j];
                fourth[j] += standardize ? s4[j] / (var * var) : s4[j];
                if (Skew) third[j] += standardize ? s3[j] / (var * std::sqrt(var)) : s3[j];
                if (Skew)
                    unit_rounding(double(b - a), s1a[j], s1c[j], s2[j], s3[j], s3a[j], s4[j], var, standardize,
                                  e_second[j], e_third[j], e_fourth[j], third_abs[j]);
            }
        }
    }
    for (int64_t j = 0; j < w; ++j) {
        out[v0 + j] = second[j] > 0.0 ? double(time) * fourth[j] / (second[j] * second[j]) : 0.0;
        if (Skew)
            skew[v0 + j] = second[j] > 0.0 ? std::sqrt(double(time)) * third[j] / (second[j] * std::sqrt(second[j]))
                                           : 0.0;
        if (Skew)
            rounding_bounds(double(time), double(starts.size()), second[j], third[j], fourth[j], skew[v0 + j],
                            out[v0 + j], e_second[j], e_third[j], e_fourth[j], third_abs[j], bound + 2 * (v0 + j));
    }
}

// The kurtosis of every variable as the estimator reads its series: the fourth moment over the squared second moment
// of the values centered and scaled within each segment (standardize; a constant segment is 0 there), or of the values
// about the mean of the whole series. 0 for a variable without variation. data: (variables x time), or
// (time x variables) when sample_major, float32 or float64 (the same values give the same bits in both types and
// layouts). Two reads of the data, no copy of it.
torch::Tensor series_kurtosis(torch::Tensor data, torch::Tensor starts_t, bool standardize, bool sample_major) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                (data.scalar_type() == torch::kFloat64 || data.scalar_type() == torch::kFloat32),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    const int64_t n = data.size(sample_major ? 1 : 0), time = data.size(sample_major ? 0 : 1);
    TORCH_CHECK(time >= 1, "data must hold at least one sample");
    const std::vector<int64_t> starts = standardize ? segment_starts(starts_t, time) : std::vector<int64_t>{0};
    auto out = torch::zeros({n}, torch::kFloat64);
    double* k = out.data_ptr<double>();
    const bool wide = data.scalar_type() == torch::kFloat64;
    const void* x = data.data_ptr();
    at::parallel_for(0, n, kKurtosisVariables, [&](int64_t v0, int64_t v1) {
        for (int64_t c0 = v0; c0 < v1; c0 += kKurtosisVariables) {
            const int64_t c1 = std::min(v1, c0 + kKurtosisVariables);
            if (wide)
                kurtosis_block(static_cast<const double*>(x), c0, c1, n, time, sample_major, starts, standardize, k);
            else
                kurtosis_block(static_cast<const float*>(x), c0, c1, n, time, sample_major, starts, standardize, k);
        }
    });
    return out;
}

// The kurtosis and the skewness of every variable as series_kurtosis reads its series and their rounding bounds
// (rows (kurtosis, skewness, bound of the skewness, bound of the kurtosis), float64, the kurtosis with the bits of
// series_kurtosis, rounding_bounds). 0 for a variable without variation.
torch::Tensor series_moments(torch::Tensor data, torch::Tensor starts_t, bool standardize, bool sample_major) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                (data.scalar_type() == torch::kFloat64 || data.scalar_type() == torch::kFloat32),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    const int64_t n = data.size(sample_major ? 1 : 0), time = data.size(sample_major ? 0 : 1);
    TORCH_CHECK(time >= 1, "data must hold at least one sample");
    const std::vector<int64_t> starts = standardize ? segment_starts(starts_t, time) : std::vector<int64_t>{0};
    auto k_t = torch::zeros({n}, torch::kFloat64), g_t = torch::zeros({n}, torch::kFloat64);
    auto b_t = torch::zeros({n, 2}, torch::kFloat64);
    double* k = k_t.data_ptr<double>();
    double* g = g_t.data_ptr<double>();
    double* e = b_t.data_ptr<double>();
    const bool wide = data.scalar_type() == torch::kFloat64;
    const void* x = data.data_ptr();
    at::parallel_for(0, n, kKurtosisVariables, [&](int64_t v0, int64_t v1) {
        for (int64_t c0 = v0; c0 < v1; c0 += kKurtosisVariables) {
            const int64_t c1 = std::min(v1, c0 + kKurtosisVariables);
            if (wide)
                kurtosis_block<double, true>(static_cast<const double*>(x), c0, c1, n, time, sample_major, starts,
                                             standardize, k, g, e);
            else
                kurtosis_block<float, true>(static_cast<const float*>(x), c0, c1, n, time, sample_major, starts,
                                            standardize, k, g, e);
        }
    });
    return torch::cat({torch::stack({k_t, g_t}, 1), b_t}, 1);
}

// mean_variance_block of series_mean_variance for the variables [v0, v1): the mean m of each variable over the whole
// series, then the sums of its deviations d = x - m and of their squares, every sum in float64 in the order of the
// samples. The mean is m + mean(d) and the variance mean(d^2) - mean(d)^2 (the corrected two-pass form). The smallest
// and the largest value of each variable come with the first pass.
template <typename T>
void mean_variance_block(const T* x, int64_t v0, int64_t v1, int64_t n, int64_t time, bool sample_major, double* out) {
    const int64_t w = v1 - v0;
    std::vector<double> mean(w, 0.0), s1(w, 0.0), s2(w, 0.0), lo(w), hi(w);
    if (sample_major) {
        for (int64_t j = 0; j < w; ++j) lo[j] = hi[j] = double(x[v0 + j]);
        for (int64_t t = 0; t < time; ++t) {
            const T* row = x + t * n + v0;
            for (int64_t j = 0; j < w; ++j) {
                const double v = double(row[j]);
                mean[j] += v;
                lo[j] = std::min(lo[j], v);
                hi[j] = std::max(hi[j], v);
            }
        }
    } else {
        for (int64_t j = 0; j < w; ++j) {
            const T* row = x + (v0 + j) * time;
            double sum = 0.0, low = double(row[0]), high = double(row[0]);
            for (int64_t t = 0; t < time; ++t) {
                const double v = double(row[t]);
                sum += v;
                low = std::min(low, v);
                high = std::max(high, v);
            }
            mean[j] = sum;
            lo[j] = low;
            hi[j] = high;
        }
    }
    for (int64_t j = 0; j < w; ++j) mean[j] /= double(time);
    if (sample_major) {
        for (int64_t t = 0; t < time; ++t) {
            const T* row = x + t * n + v0;
            for (int64_t j = 0; j < w; ++j) {
                const double d = double(row[j]) - mean[j];
                s1[j] += d;
                s2[j] += d * d;
            }
        }
    } else {
        for (int64_t j = 0; j < w; ++j) {
            const T* row = x + (v0 + j) * time;
            const double m = mean[j];
            double p1 = 0.0, p2 = 0.0;
            for (int64_t t = 0; t < time; ++t) {
                const double d = double(row[t]) - m;
                p1 += d;
                p2 += d * d;
            }
            s1[j] = p1;
            s2[j] = p2;
        }
    }
    for (int64_t j = 0; j < w; ++j) {
        const double a = s1[j] / double(time), b = s2[j] / double(time);
        out[4 * (v0 + j)] = mean[j] + a;
        out[4 * (v0 + j) + 1] = std::max(b - a * a, 0.0);
        out[4 * (v0 + j) + 2] = lo[j];
        out[4 * (v0 + j) + 3] = hi[j];
    }
}

// The mean, the variance, the smallest and the largest value of every variable over the whole series (float64, rows
// (mean, variance, min, max)), for the constant variables and the centering of the variables far from zero with
// segment_standardize=False. data: (variables x time), or (time x variables) when sample_major, float32 or float64
// (the same values give the same bits in both types and layouts and for any thread count). Two reads of the data, no
// copy of it.
torch::Tensor series_mean_variance(torch::Tensor data, bool sample_major) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                (data.scalar_type() == torch::kFloat64 || data.scalar_type() == torch::kFloat32),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    const int64_t n = data.size(sample_major ? 1 : 0), time = data.size(sample_major ? 0 : 1);
    TORCH_CHECK(time >= 1, "data must hold at least one sample");
    auto out = torch::zeros({n, 4}, torch::kFloat64);
    double* o = out.data_ptr<double>();
    const bool wide = data.scalar_type() == torch::kFloat64;
    const void* x = data.data_ptr();
    at::parallel_for(0, n, kKurtosisVariables, [&](int64_t v0, int64_t v1) {
        for (int64_t c0 = v0; c0 < v1; c0 += kKurtosisVariables) {
            const int64_t c1 = std::min(v1, c0 + kKurtosisVariables);
            if (wide)
                mean_variance_block(static_cast<const double*>(x), c0, c1, n, time, sample_major, o);
            else
                mean_variance_block(static_cast<const float*>(x), c0, c1, n, time, sample_major, o);
        }
    });
    return out;
}

// segment_sums of the variables [v0, v1): for each segment the sum of the values of each variable, its smallest and
// its largest value in the first pass and, with deviations, the sum of the squared deviations from the mean of the
// segment (the sum over the length) in a second pass, every sum in float64 in the order of the samples.
template <typename T>
void segment_sums_block(const T* x, int64_t v0, int64_t v1, int64_t n, int64_t time, bool sample_major,
                        const std::vector<int64_t>& starts, bool deviations, double* out) {
    const int64_t w = v1 - v0, nseg = int64_t(starts.size());
    std::vector<double> sum(w), lo(w), hi(w), q(w), mean(w);
    for (int64_t i = 0; i < nseg; ++i) {
        const int64_t a = starts[size_t(i)], b = (i + 1 < nseg) ? starts[size_t(i + 1)] : time;
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(q.begin(), q.end(), 0.0);
        if (sample_major) {
            for (int64_t j = 0; j < w; ++j) lo[j] = hi[j] = double(x[a * n + v0 + j]);
            for (int64_t t = a; t < b; ++t) {
                const T* row = x + t * n + v0;
                for (int64_t j = 0; j < w; ++j) {
                    const double v = double(row[j]);
                    sum[j] += v;
                    lo[j] = std::min(lo[j], v);
                    hi[j] = std::max(hi[j], v);
                }
            }
            if (deviations) {
                for (int64_t j = 0; j < w; ++j) mean[j] = sum[j] / double(b - a);
                for (int64_t t = a; t < b; ++t) {
                    const T* row = x + t * n + v0;
                    for (int64_t j = 0; j < w; ++j) {
                        const double d = double(row[j]) - mean[j];
                        q[j] += d * d;
                    }
                }
            }
        } else {
            for (int64_t j = 0; j < w; ++j) {
                const T* row = x + (v0 + j) * time;
                double total = 0.0, low = double(row[a]), high = double(row[a]);
                for (int64_t t = a; t < b; ++t) {
                    const double v = double(row[t]);
                    total += v;
                    low = std::min(low, v);
                    high = std::max(high, v);
                }
                sum[j] = total;
                lo[j] = low;
                hi[j] = high;
                if (deviations) {
                    const double m = total / double(b - a);
                    double squares = 0.0;
                    for (int64_t t = a; t < b; ++t) {
                        const double d = double(row[t]) - m;
                        squares += d * d;
                    }
                    q[j] = squares;
                }
            }
        }
        for (int64_t j = 0; j < w; ++j) {
            double* o = out + ((v0 + j) * nseg + i) * 4;
            o[0] = sum[j];
            o[1] = q[j];
            o[2] = lo[j];
            o[3] = hi[j];
        }
    }
}

// The statistics of every variable within each segment of the dense data, in the layout of csr_segment_sums (rows
// variable x segment, columns (sum of the values, sum of the squared deviations from the mean of the segment, smallest
// value, largest value), float64, the second column 0 without deviations, one read of the data, else two). data:
// (variables x time), or (time x variables) when sample_major, float32 or float64. The sums run in the order of the
// samples, so both layouts, both types of the same values and any thread count give the same bits, and the sums of
// the values are those of csr_segment_sums (a zero adds nothing to a sum).
torch::Tensor segment_sums(torch::Tensor data, torch::Tensor starts_t, bool sample_major, bool deviations) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                (data.scalar_type() == torch::kFloat64 || data.scalar_type() == torch::kFloat32),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    const int64_t n = data.size(sample_major ? 1 : 0), time = data.size(sample_major ? 0 : 1);
    TORCH_CHECK(time >= 1, "data must hold at least one sample");
    const std::vector<int64_t> starts = segment_starts(starts_t, time);
    auto out = torch::zeros({n, int64_t(starts.size()), 4}, torch::kFloat64);
    double* o = out.data_ptr<double>();
    const bool wide = data.scalar_type() == torch::kFloat64;
    const void* x = data.data_ptr();
    at::parallel_for(0, n, kKurtosisVariables, [&](int64_t v0, int64_t v1) {
        for (int64_t c0 = v0; c0 < v1; c0 += kKurtosisVariables) {
            const int64_t c1 = std::min(v1, c0 + kKurtosisVariables);
            if (wide)
                segment_sums_block(static_cast<const double*>(x), c0, c1, n, time, sample_major, starts, deviations, o);
            else
                segment_sums_block(static_cast<const float*>(x), c0, c1, n, time, sample_major, starts, deviations, o);
        }
    });
    return out;
}

// The statistics of every variable within each segment from the host CSR of the sparse route (rows variable x
// segment, columns (sum of the values, sum of the squared deviations from the mean of the segment, smallest value,
// largest value), float64; the zeros of the segment count as values): by variable (ptr over the variables, idx the
// samples, increasing within a row), or by sample (by_sample: ptr over the samples, idx the variables). The mean of a
// segment is the sum over its length, and the squared deviations are summed in a second pass (the nonzeros, then the
// zeros as (length - nonzeros) mean^2). Every sum runs in the order of the samples, so both layouts and any thread
// count give the same bits.
torch::Tensor csr_segment_sums(torch::Tensor ptr_t, torch::Tensor idx_t, torch::Tensor val_t, torch::Tensor starts_t,
                               int64_t n_vars, int64_t n_time, bool by_sample) {
    TORCH_CHECK(ptr_t.device().is_cpu() && ptr_t.scalar_type() == torch::kInt64 && ptr_t.is_contiguous() &&
                idx_t.device().is_cpu() && idx_t.scalar_type() == torch::kInt32 && idx_t.is_contiguous() &&
                val_t.device().is_cpu() && val_t.scalar_type() == torch::kFloat64 && val_t.is_contiguous(),
                "csr_segment_sums: a host CSR (int64 pointers, int32 indices, float64 values)");
    const std::vector<int64_t> starts = segment_starts(starts_t, n_time);
    const int64_t nseg = int64_t(starts.size()), rows = by_sample ? n_time : n_vars;
    TORCH_CHECK(ptr_t.numel() == rows + 1, "csr_segment_sums: ptr must hold one entry more than the rows");
    const int64_t* ptr = ptr_t.data_ptr<int64_t>();
    const int32_t* idx = idx_t.data_ptr<int32_t>();
    const double* val = val_t.data_ptr<double>();
    auto out = torch::zeros({n_vars, nseg, 4}, torch::kFloat64);
    double* o = out.data_ptr<double>();
    std::vector<int64_t> nnz(size_t(n_vars * nseg), 0);
    auto length = [&](int64_t sg) { return double((sg + 1 < nseg ? starts[sg + 1] : n_time) - starts[sg]); };
    // pass 1: sums, counts and the extremes of the nonzeros; pass 2: the squared deviations from the mean
    for (int pass = 0; pass < 2; ++pass) {
        auto entry = [&](int64_t v, int64_t sg, double x) {
            double* q = o + (v * nseg + sg) * 4;
            if (pass == 0) {
                const int64_t c = nnz[size_t(v * nseg + sg)]++;
                q[0] += x;
                q[2] = c == 0 ? x : std::min(q[2], x);
                q[3] = c == 0 ? x : std::max(q[3], x);
            } else {
                const double d = x - q[0] / length(sg);
                q[1] += d * d;
            }
        };
        if (by_sample) {
            int64_t sg = 0;
            for (int64_t t = 0; t < n_time; ++t) {
                while (sg + 1 < nseg && t >= starts[sg + 1]) ++sg;
                for (int64_t e = ptr[t]; e < ptr[t + 1]; ++e) entry(int64_t(idx[e]), sg, val[e]);
            }
        } else {
            at::parallel_for(0, n_vars, 64, [&](int64_t v0, int64_t v1) {
                for (int64_t v = v0; v < v1; ++v) {
                    int64_t sg = 0;
                    for (int64_t e = ptr[v]; e < ptr[v + 1]; ++e) {
                        while (sg + 1 < nseg && idx[e] >= starts[sg + 1]) ++sg;
                        entry(v, sg, val[e]);
                    }
                }
            });
        }
    }
    // the zeros of each segment: (length - nonzeros) squared means, and 0 among the extremes
    for (int64_t v = 0; v < n_vars; ++v)
        for (int64_t sg = 0; sg < nseg; ++sg) {
            double* q = o + (v * nseg + sg) * 4;
            const double len = length(sg), zeros = len - double(nnz[size_t(v * nseg + sg)]);
            if (zeros > 0.0) {
                const double mu = q[0] / len;
                q[1] += zeros * (mu * mu);
                q[2] = nnz[size_t(v * nseg + sg)] ? std::min(q[2], 0.0) : 0.0;
                q[3] = nnz[size_t(v * nseg + sg)] ? std::max(q[3], 0.0) : 0.0;
            }
        }
    return out;
}

// ---------------------------------------------------------------- analytic p-values (gaussian_te_bartlett.h)
// The series of the rule, on the host in float64, each variable on its own (the thread count changes no bit):
// every variable and condition standardized within each segment (standardize; two passes of the mean, then the
// population sd, a constant segment 0), the rows over the samples centered (two passes of the mean), an orthonormal
// basis of the regressors by modified Gram-Schmidt with a second pass (a regressor whose part outside the others is
// at or below kVarianceFloor of its sum of squares is left out), and each residual by the same two passes; a
// residual at or below kVarianceFloor of the sum of squares of its row is 0.
namespace series {

double dot(const double* a, const double* b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void center(double* v, int64_t n) {
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) m += v[i];
    m /= double(n);
    for (int64_t i = 0; i < n; ++i) v[i] -= m;
    double r = 0.0;
    for (int64_t i = 0; i < n; ++i) r += v[i];
    r /= double(n);
    for (int64_t i = 0; i < n; ++i) v[i] -= r;
}

void project_out(double* v, const std::vector<const double*>& basis, int64_t n) {
    for (int pass = 0; pass < 2; ++pass)
        for (const double* q : basis) {
            const double c = dot(q, v, n);
            for (int64_t i = 0; i < n; ++i) v[i] -= c * q[i];
        }
}

// v (centered) joins the orthonormal basis, normalized, unless its part outside the basis is at the floor.
void append(double* v, int64_t n, std::vector<const double*>& basis) {
    const double before = dot(v, v, n);
    project_out(v, basis, n);
    const double after = dot(v, v, n);
    if (!(after > gaussian_te::kVarianceFloor * before)) return;
    const double scale = 1.0 / std::sqrt(after);
    for (int64_t i = 0; i < n; ++i) v[i] *= scale;
    basis.push_back(v);
}

// y (centered) minus its projection on the basis; 0 at or below the floor of its sum of squares.
void residual(double* y, int64_t n, const std::vector<const double*>& basis) {
    const double before = dot(y, y, n);
    project_out(y, basis, n);
    const double after = dot(y, y, n);
    if (!(after > gaussian_te::kVarianceFloor * before)) std::fill(y, y + n, 0.0);
}

// x standardized within each segment: (x - mean) / sd with the mean in two passes and the population sd; 0 in a
// segment where all values are equal (gaussian_te::segment_sd).
void standardize(double* x, int64_t time, const std::vector<int64_t>& starts) {
    for (size_t g = 0; g < starts.size(); ++g) {
        const int64_t a = starts[g], b = (g + 1 < starts.size()) ? starts[g + 1] : time, len = b - a;
        double lo = x[a], hi = x[a];
        for (int64_t t = a; t < b; ++t) {
            lo = std::min(lo, x[t]);
            hi = std::max(hi, x[t]);
        }
        center(x + a, len);
        double var = 0.0;
        for (int64_t t = a; t < b; ++t) var += x[t] * x[t];
        var /= double(len);
        const double sd = gaussian_te::segment_sd(var, lo, hi);
        for (int64_t t = a; t < b; ++t) x[t] = sd > 0.0 ? x[t] / sd : 0.0;
    }
}

template <typename T>
void read_row(const T* x, int64_t j, int64_t n, int64_t time, bool sample_major, double* out) {
    if (sample_major)
        for (int64_t t = 0; t < time; ++t) out[t] = double(x[t * n + j]);
    else
        for (int64_t t = 0; t < time; ++t) out[t] = double(x[j * time + t]);
}

}  // namespace series

// compute() with segment_standardize=False (one intercept over the whole series). The moments of the regression on
// raw rows cancel where the offsets between the segments lie far above the spread within them: a variance of order
// offset^2 minus a part of the same order leaves a residual of order 1 with an error of about offset^2 times the
// unit roundoff. Here the residuals are formed in the space of the samples instead: every row centered in two passes
// (series::center), an orthonormal basis of the conditioning rows of the target (its own lags and the conditions at
// t + tau and t) by modified Gram-Schmidt with a second pass (series::append; reorthogonalization, "twice is
// enough"), and the target future and each source row with that basis projected out twice (series::project_out). The
// residual variances and covariances are sums of products of order-1 residuals. The rules of the moment route hold:
// a row whose centered variance is at the floor of its mean square (centered_variance) carries no variation (a
// conditioning row is left out, a source lag is 0, a target or source variance is 0), a conditioning row whose part
// outside the earlier ones is at the floor of its sum of squares is left out (the pivot rule of cholesky_drop), and
// the residual variances take residual_or_zero. The values of a target do not depend on the thread count.
void unstandardized_pairs(const std::vector<double>& x, int64_t time, const std::vector<int64_t>& ts, int64_t tau,
                          int64_t k, int64_t history_step, std::vector<double>& S, int64_t ns, int64_t l,
                          const int64_t* src, std::vector<double>& Cb, int64_t mc, bool library_math, double* te_p,
                          double* pc_p, double* pv_p, int64_t n) {
    const int64_t N = int64_t(ts.size()), nv = ns * l, q = k + mc;
    const double count = double(N);
    // v centered in two passes; its variance, 0 at the floor of its mean square (the mean of the first pass)
    auto centered = [&](double* v) {
        double mean = 0.0;
        for (int64_t s = 0; s < N; ++s) mean += v[s];
        mean /= count;
        series::center(v, N);
        return centered_variance(series::dot(v, v, N) / count, mean);
    };
    std::vector<double> vS(nv), vC(std::max<int64_t>(mc, 1));
    at::parallel_for(0, nv, 1, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) vS[i] = centered(S.data() + i * N);
    });
    for (int64_t r = 0; r < mc; ++r) vC[r] = centered(Cb.data() + r * N);
    at::parallel_for(0, n, 1, [&](int64_t g0, int64_t g1) {
        std::vector<double> f(N), Z(std::max<int64_t>(q, 1) * N), R(l * N);
        std::vector<const double*> basis;
        double M[gaussian_te::kMaxSourceLags * gaussian_te::kMaxSourceLags], vv[gaussian_te::kMaxSourceLags],
            lag_variance[gaussian_te::kMaxSourceLags];
        for (int64_t g = g0; g < g1; ++g) {
            const double* xg = x.data() + g * time;
            for (int64_t s = 0; s < N; ++s) f[s] = xg[ts[s] + tau];
            const double vF = centered(f.data());
            basis.clear();
            for (int64_t j = 0; j < q; ++j) {
                double* z = Z.data() + j * N;
                double variance;
                if (j < k) {
                    for (int64_t s = 0; s < N; ++s) z[s] = xg[ts[s] - j * history_step];
                    variance = centered(z);
                } else {
                    std::copy(Cb.data() + (j - k) * N, Cb.data() + (j - k + 1) * N, z);
                    variance = vC[j - k];
                }
                if (variance > 0.0) series::append(z, N, basis);
            }
            series::project_out(f.data(), basis, N);
            const double rF = vF > 0.0 ? gaussian_te::residual_or_zero(series::dot(f.data(), f.data(), N) / count, vF)
                                       : 0.0;
            for (int64_t i = 0; i < ns; ++i) {
                if (src[i] == g) continue;                       // self-pairs are not computed
                for (int64_t a = 0; a < l; ++a) {
                    double* r = R.data() + a * N;
                    if (vS[i * l + a] > 0.0) {
                        std::copy(S.data() + (i * l + a) * N, S.data() + (i * l + a + 1) * N, r);
                        series::project_out(r, basis, N);
                    } else {
                        std::fill(r, r + N, 0.0);
                    }
                }
                gaussian_te::PairValue v;
                if (l == 1) {
                    const double rS = vS[i] > 0.0
                        ? gaussian_te::residual_or_zero(series::dot(R.data(), R.data(), N) / count, vS[i]) : 0.0;
                    const double cov = series::dot(R.data(), f.data(), N) / count;
                    v = library_math ? gaussian_te::pair_value<gaussian_te::LibraryMath>(cov, rF, rS, count)
                                     : gaussian_te::pair_value<gaussian_te::FixedMath>(cov, rF, rS, count);
                } else {
                    for (int64_t a = 0; a < l; ++a) {
                        lag_variance[a] = vS[i * l + a];
                        vv[a] = series::dot(R.data() + a * N, f.data(), N) / count;
                        for (int64_t b = 0; b <= a; ++b)
                            M[a * l + b] = M[b * l + a] = series::dot(R.data() + a * N, R.data() + b * N, N) / count;
                    }
                    using gaussian_te::block_value;
                    v = library_math ? block_value<gaussian_te::LibraryMath>(M, vv, int(l), rF, count, lag_variance)
                                     : block_value<gaussian_te::FixedMath>(M, vv, int(l), rF, count, lag_variance);
                }
                te_p[i * n + g] = v.te_bits;
                pc_p[i * n + g] = v.partial_correlation;
                pv_p[i * n + g] = v.p_value;
            }
        }
    });
}

// The series of the analytic p-values: e (targets x N), the residual of x_j(t + tau) on its own lags x_j(t - i d)
// (i < history), the conditions c(t + tau) and c(t) and an intercept; s (source rows x N), the residual of y_i(t) on
// the conditions and an intercept (y_i(t) centered without conditions); the samples of each segment; and with
// condition_series the series of the heavy-tail rule with conditions, x_j(t + tau) on the conditions and an
// intercept (targets x N). The targets are the variables target_begin .. target_end - 1 (target_end < 0: every
// variable from target_begin on), and e is left out (0 rows) without residuals, so the series of a call can be made
// in blocks of variables with the bits of one call (each row is made on its own). The samples: t from a + lead to
// b - 1 - tau in each segment [a, b), in segment order, lead = max((history - 1) history_step, largest source lag).
// data: (variables x time), or (time x variables) when sample_major, float32 or float64. conditions: (conditions x
// time) float64.
std::vector<torch::Tensor> bartlett_series(torch::Tensor data, torch::Tensor conditions, torch::Tensor starts_t,
                                           torch::Tensor sources_t, int64_t tau, int64_t history,
                                           int64_t history_step, torch::Tensor source_lags, bool standardize,
                                           bool sample_major, bool condition_series, int64_t target_begin,
                                           int64_t target_end, bool residuals) {
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                (data.scalar_type() == torch::kFloat64 || data.scalar_type() == torch::kFloat32),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    TORCH_CHECK(conditions.device().is_cpu() && conditions.dim() == 2 && conditions.scalar_type() == torch::kFloat64,
                "conditions must be a 2-D float64 CPU tensor (conditions x time)");
    const int64_t n = data.size(sample_major ? 1 : 0), time = data.size(sample_major ? 0 : 1), m = conditions.size(0);
    TORCH_CHECK(conditions.size(1) == time, "conditions must have the time length of data");
    TORCH_CHECK(tau >= 1 && history >= 1 && history_step >= 1, "tau, history and history_step must be >= 1");
    auto lag_t = source_lags.to(torch::kInt64).contiguous();
    TORCH_CHECK(lag_t.numel() >= 1, "source_lags must hold at least one lag");
    int64_t lead = (history - 1) * history_step;
    for (int64_t a = 0; a < lag_t.numel(); ++a) {
        TORCH_CHECK(lag_t.data_ptr<int64_t>()[a] >= 0, "source lags must be >= 0");
        lead = std::max(lead, lag_t.data_ptr<int64_t>()[a]);
    }
    const std::vector<int64_t> starts = segment_starts(starts_t, time);
    auto src_t = sources_t.to(torch::kInt64).contiguous();
    const int64_t ns = src_t.numel();
    const int64_t* src = src_t.data_ptr<int64_t>();
    for (int64_t i = 0; i < ns; ++i) TORCH_CHECK(src[i] >= 0 && src[i] < n, "source index out of range");
    auto counts = torch::zeros({int64_t(starts.size())}, torch::kInt64);
    for (size_t g = 0; g < starts.size(); ++g) {
        const int64_t a = starts[g], b = (g + 1 < starts.size()) ? starts[g + 1] : time;
        counts.data_ptr<int64_t>()[g] = std::max<int64_t>(0, b - a - lead - tau);
    }
    const std::vector<int64_t> ts = sample_times(starts, time, tau, lead);
    const int64_t N = int64_t(ts.size());
    TORCH_CHECK(N >= 2, "too few samples for the analytic p-values");
    std::vector<double> c(m * time);
    if (m) std::copy(conditions.contiguous().data_ptr<double>(), conditions.contiguous().data_ptr<double>() + m * time,
                     c.begin());
    if (standardize)
        for (int64_t r = 0; r < m; ++r) series::standardize(c.data() + r * time, time, starts);
    // the conditions over the samples (c(t + tau) rows, then c(t) rows), centered, as an orthonormal basis
    std::vector<double> zc(2 * m * N);
    std::vector<const double*> cond_basis;
    for (int64_t r = 0; r < 2 * m; ++r) {
        double* z = zc.data() + r * N;
        const int64_t shift = r < m ? tau : 0;
        const double* row = c.data() + (r < m ? r : r - m) * time;
        for (int64_t s = 0; s < N; ++s) z[s] = row[ts[s] + shift];
        series::center(z, N);
        series::append(z, N, cond_basis);
    }
    const int64_t t1 = target_end < 0 ? n : target_end;
    TORCH_CHECK(target_begin >= 0 && target_begin <= t1 && t1 <= n, "the targets must be a range of the variables");
    const int64_t nt = t1 - target_begin;
    std::vector<std::vector<int64_t>> rows_of(n);
    for (int64_t i = 0; i < ns; ++i) rows_of[src[i]].push_back(i);
    // the variables of the call: the targets and the variables of the source rows, in increasing order
    std::vector<int64_t> todo;
    for (int64_t j = 0; j < n; ++j)
        if ((j >= target_begin && j < t1) || !rows_of[j].empty()) todo.push_back(j);
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor e = torch::empty({residuals ? nt : 0, N}, opts), s_out = torch::empty({ns, N}, opts);
    torch::Tensor ct = (condition_series && m) ? torch::empty({nt, N}, opts) : torch::empty({0, N}, opts);
    double* e_p = e.numel() ? e.data_ptr<double>() : nullptr;
    double* s_p = s_out.data_ptr<double>();
    double* ct_p = ct.numel() ? ct.data_ptr<double>() : nullptr;
    const bool wide = data.scalar_type() == torch::kFloat64;
    const void* x = data.data_ptr();
    at::parallel_for(0, int64_t(todo.size()), 1, [&](int64_t k0, int64_t k1) {
        std::vector<double> z(time), own(e_p ? history * N : 0);
        for (int64_t k = k0; k < k1; ++k) {
            const int64_t j = todo[k];
            const bool target = j >= target_begin && j < t1;
            if (wide)
                series::read_row(static_cast<const double*>(x), j, n, time, sample_major, z.data());
            else
                series::read_row(static_cast<const float*>(x), j, n, time, sample_major, z.data());
            if (standardize) series::standardize(z.data(), time, starts);
            if (target && e_p) {
                std::vector<const double*> basis = cond_basis;
                for (int64_t i = 0; i < history; ++i) {
                    double* o = own.data() + i * N;
                    for (int64_t s = 0; s < N; ++s) o[s] = z[ts[s] - i * history_step];
                    series::center(o, N);
                    series::append(o, N, basis);
                }
                double* y = e_p + (j - target_begin) * N;
                for (int64_t s = 0; s < N; ++s) y[s] = z[ts[s] + tau];
                series::center(y, N);
                series::residual(y, N, basis);
            }
            if (target && ct_p) {
                double* w = ct_p + (j - target_begin) * N;
                for (int64_t s = 0; s < N; ++s) w[s] = z[ts[s] + tau];
                series::center(w, N);
                series::residual(w, N, cond_basis);
            }
            for (int64_t a : rows_of[j]) {
                double* w = s_p + a * N;
                for (int64_t s = 0; s < N; ++s) w[s] = z[ts[s]];
                series::center(w, N);
                series::residual(w, N, cond_basis);
            }
        }
    });
    return {e, s_out, counts, ct};
}

// The geometry of the periodograms: the pooled length L (from the longest segment) and, with several segments, for
// each segment of more than one sample (samples, L_g, first frequency in the segment arrays, frequencies K_g).
struct Geometry {
    int64_t N = 0, L = 0, K = 0, Ks = 0;
    bool several = false;
    std::vector<int64_t> counts, first;                      // samples and first sample of each segment
    std::vector<std::array<int64_t, 4>> segments;            // (N_g, L_g, offset, K_g), segments with N_g > 1
};

Geometry geometry_of(const torch::Tensor& counts_t, int64_t span) {
    Geometry g;
    auto c = counts_t.to(torch::kInt64).contiguous();
    TORCH_CHECK(c.dim() == 1 && c.numel() >= 1, "counts must be a non-empty 1-D tensor");
    TORCH_CHECK(span >= 0, "span must be >= 0");
    int64_t longest = 0;
    for (int64_t i = 0; i < c.numel(); ++i) {
        const int64_t v = c.data_ptr<int64_t>()[i];
        TORCH_CHECK(v >= 0, "counts must be >= 0");
        g.first.push_back(g.N);
        g.counts.push_back(v);
        g.N += v;
        longest = std::max(longest, v);
    }
    TORCH_CHECK(g.N >= 1, "the series hold no sample");
    g.several = c.numel() > 1;
    g.L = gaussian_te::bartlett::padded_length(2 * longest + span);
    g.K = g.L / 2 + 1;
    if (g.several)
        for (size_t i = 0; i < g.counts.size(); ++i)
            if (g.counts[i] > 1) {
                const int64_t Lg = gaussian_te::bartlett::padded_length(2 * g.counts[i] + span);
                g.segments.push_back({g.counts[i], Lg, g.Ks, Lg / 2 + 1});
                g.Ks += Lg / 2 + 1;
            }
    return g;
}

// W_L^j, j < L / 2 (gaussian_te::bartlett::twiddle).
void twiddles(int64_t L, std::vector<double>& wr, std::vector<double>& wi) {
    const int p = gaussian_te::bartlett::log2_of(L);
    wr.assign(std::max<int64_t>(1, L / 2), 1.0);
    wi.assign(std::max<int64_t>(1, L / 2), 0.0);
    at::parallel_for(0, L / 2, 4096, [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) gaussian_te::bartlett::twiddle(j, p, wr[j], wi[j]);
    });
}

// The FFT of the n values v (zero-padded to L) into re, im (length L), radix-2 decimation in time.
void fft(const double* v, int64_t n, int64_t L, const std::vector<double>& wr, const std::vector<double>& wi,
         double* re, double* im) {
    const int p = gaussian_te::bartlett::log2_of(L);
    std::fill(re, re + L, 0.0);
    std::fill(im, im + L, 0.0);
    for (int64_t i = 0; i < n; ++i) re[gaussian_te::bartlett::bit_reverse(i, p)] = v[i];
    for (int64_t half = 1; half < L; half <<= 1)
        for (int64_t b = 0; b < L / 2; ++b) {
            int64_t top, bottom, j;
            gaussian_te::bartlett::butterfly_of(b, half, L, top, bottom, j);
            gaussian_te::bartlett::butterfly(re, im, top, bottom, wr[j], wi[j]);
        }
}

// The normalized periodograms of every row of series (rows x N): pooled (rows x K: the segments zero-padded to L,
// |FFT|^2 added in segment order, divided by the FixedSum of the squares over the N samples) and, with several
// segments, those of each segment of more than one sample (rows x Ks, the segments one after the other).
std::vector<torch::Tensor> bartlett_periodograms(torch::Tensor series_t, torch::Tensor counts_t, int64_t span) {
    TORCH_CHECK(series_t.device().is_cpu() && series_t.dim() == 2 && series_t.scalar_type() == torch::kFloat64,
                "series must be a 2-D float64 CPU tensor");
    const Geometry g = geometry_of(counts_t, span);
    TORCH_CHECK(series_t.size(1) == g.N, "series must hold the samples of counts");
    const int64_t rows = series_t.size(0);
    auto x_c = series_t.contiguous();
    const double* x = x_c.data_ptr<double>();
    std::vector<double> wr, wi;
    twiddles(g.L, wr, wi);
    std::vector<std::vector<double>> swr(g.segments.size()), swi(g.segments.size());
    for (size_t i = 0; i < g.segments.size(); ++i) twiddles(g.segments[i][1], swr[i], swi[i]);
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor A = torch::zeros({rows, g.K}, opts), As = torch::zeros({rows, g.Ks}, opts);
    double* a_p = A.data_ptr<double>();
    double* as_p = g.Ks ? As.data_ptr<double>() : nullptr;
    int64_t longest_L = g.L;
    for (const auto& s : g.segments) longest_L = std::max(longest_L, s[1]);
    at::parallel_for(0, rows, 1, [&](int64_t r0, int64_t r1) {
        std::vector<double> re(longest_L), im(longest_L);
        for (int64_t r = r0; r < r1; ++r) {
            const double* v = x + r * g.N;
            double* P = a_p + r * g.K;
            for (size_t sg = 0; sg < g.counts.size(); ++sg) {
                if (!g.counts[sg]) continue;
                fft(v + g.first[sg], g.counts[sg], g.L, wr, wi, re.data(), im.data());
                for (int64_t k = 0; k < g.K; ++k) P[k] = P[k] + (re[k] * re[k] + im[k] * im[k]);
            }
            gaussian_te::bartlett::FixedSum S;
            for (int64_t t = 0; t < g.N; ++t) S.add(v[t] * v[t]);
            const double sv = S.value();
            for (int64_t k = 0; k < g.K; ++k) P[k] = sv > 0.0 ? P[k] / sv : 0.0;
            int64_t si = 0;
            for (size_t sg = 0; sg < g.counts.size() && as_p; ++sg) {
                if (g.counts[sg] < 2) continue;
                const auto& seg = g.segments[si];
                const double* w = v + g.first[sg];
                fft(w, seg[0], seg[1], swr[si], swi[si], re.data(), im.data());
                gaussian_te::bartlett::FixedSum Sg;
                for (int64_t t = 0; t < seg[0]; ++t) Sg.add(w[t] * w[t]);
                const double sg_v = Sg.value();
                double* Q = as_p + r * g.Ks + seg[2];
                for (int64_t k = 0; k < seg[3]; ++k) {
                    const double pk = re[k] * re[k] + im[k] * im[k];
                    Q[k] = sg_v > 0.0 ? pk / sg_v : 0.0;
                }
                ++si;
            }
        }
    });
    return {A, As};
}

// The distinct differences of the sorted lags and, for each ordered pair of lags, the index of its difference.
int lag_differences(const torch::Tensor& lags_t, std::vector<int64_t>& D, std::vector<int>& index) {
    auto l = lags_t.to(torch::kInt64).contiguous();
    const int m = int(l.numel());
    TORCH_CHECK(m >= 1 && m <= gaussian_te::kMaxSourceLags, "source_lags must hold 1 to ",
                gaussian_te::kMaxSourceLags, " lags");
    const int64_t* v = l.data_ptr<int64_t>();
    D.clear();
    for (int a = 0; a < m; ++a)
        for (int b = a + 1; b < m; ++b) {
            const int64_t d = v[b] > v[a] ? v[b] - v[a] : v[a] - v[b];
            TORCH_CHECK(d > 0, "source lags must be distinct");
            if (std::find(D.begin(), D.end(), d) == D.end()) D.push_back(d);
        }
    std::sort(D.begin(), D.end());
    index.assign(m * m, 0);
    for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b)
            if (a != b) {
                const int64_t d = v[b] > v[a] ? v[b] - v[a] : v[a] - v[b];
                index[a * m + b] = int(std::find(D.begin(), D.end(), d) - D.begin());
            }
    return m;
}

constexpr int64_t kPairTile = 64;                            // targets of a tile of the pair loop

// The analytic p-values of a block of pairs (source rows x targets g0 .. g0 + nt) from the periodograms transposed to
// (frequencies x rows): Ae (K x nt) and Aes (Ks x nt) of the targets, As (K x ns) and Ass (Ks x ns) of the sources,
// r and code (ns x nt) the partial correlation and the code of the moments (gaussian_te::bartlett::pair_p_value),
// sources the variable of each source row (its pair with itself gets 1). counts: the samples of each segment; q the
// conditioning regressors; lags the source lags.
torch::Tensor bartlett_p_values(torch::Tensor Ae_t, torch::Tensor As_t, torch::Tensor Aes_t, torch::Tensor Ass_t,
                                torch::Tensor r_t, torch::Tensor code_t, torch::Tensor sources_t, int64_t g0,
                                torch::Tensor counts_t, int64_t q, int64_t tau, torch::Tensor lags_t,
                                torch::Tensor details_t) {
    using namespace gaussian_te::bartlett;
    std::vector<int64_t> D;
    std::vector<int> diff_index;
    const int m = lag_differences(lags_t, D, diff_index);
    auto lags_c = lags_t.to(torch::kInt64).contiguous();
    int64_t lo = lags_c.data_ptr<int64_t>()[0], hi = lo;
    for (int a = 0; a < m; ++a) {
        lo = std::min(lo, lags_c.data_ptr<int64_t>()[a]);
        hi = std::max(hi, lags_c.data_ptr<int64_t>()[a]);
    }
    const Geometry g = geometry_of(counts_t, hi - lo);
    for (const auto* t : {&Ae_t, &As_t, &Aes_t, &Ass_t, &r_t, &code_t})
        TORCH_CHECK(t->device().is_cpu() && t->dim() == 2 && t->scalar_type() == torch::kFloat64 && t->is_contiguous(),
                    "periodograms, r and code must be contiguous 2-D float64 CPU tensors");
    const int64_t nt = Ae_t.size(1), ns = As_t.size(1);
    TORCH_CHECK(Ae_t.size(0) == g.K && As_t.size(0) == g.K, "the pooled periodograms must have K rows");
    TORCH_CHECK(!g.several || g.segments.empty() || (Aes_t.size(0) == g.Ks && Ass_t.size(0) == g.Ks &&
                                                     Aes_t.size(1) == nt && Ass_t.size(1) == ns),
                "the segment periodograms must have Ks rows");
    TORCH_CHECK(r_t.size(0) == ns && r_t.size(1) == nt && code_t.size(0) == ns && code_t.size(1) == nt,
                "r and code must be (sources x targets)");
    auto src_c = sources_t.to(torch::kInt64).contiguous();
    TORCH_CHECK(src_c.numel() == ns, "one variable for each source row");
    const int64_t* src = src_c.data_ptr<int64_t>();
    const double* Ae = Ae_t.data_ptr<double>();
    const double* As = As_t.data_ptr<double>();
    const double* Aes = g.Ks ? Aes_t.data_ptr<double>() : nullptr;
    const double* Ass = g.Ks ? Ass_t.data_ptr<double>() : nullptr;
    const double* r = r_t.data_ptr<double>();
    const double* code = code_t.data_ptr<double>();
    const int nd = int(D.size());
    const int64_t half = g.L / 2;
    const double Ld = double(g.L), NL = double(g.N) * double(g.L);
    std::vector<double> wr, wi;
    if (nd) twiddles(g.L, wr, wi);
    // S of each source: the lag sums of its series alone (A_e = 1)
    std::vector<double> S(std::max<int64_t>(1, ns * nd), 0.0);
    pair_rows(0, ns, 4, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i)
            for (int d = 0; d < nd; ++d) {
                FixedSum sum;
                for (int64_t k = 0; k < g.K; ++k)
                    sum.add(frequency_weight(k, half) * (As[k * ns + i] * cos_weight(wr.data(), k, D[d], g.L)));
                S[i * nd + d] = sum.value() / Ld;
            }
    });
    auto p_t = torch::ones({ns, nt}, torch::TensorOptions().dtype(torch::kFloat64));
    double* p = p_t.data_ptr<double>();
    // details (tests): an (ns x nt x kDetails) float64 tensor that receives f, nu, df, F(0) and V of every pair
    const bool with_details = details_t.numel() > 0;
    TORCH_CHECK(!with_details || (details_t.scalar_type() == torch::kFloat64 && details_t.is_contiguous() &&
                                  details_t.numel() == ns * nt * kDetails),
                "details must be a contiguous float64 tensor of (sources x targets x 5) values");
    double* details = with_details ? details_t.data_ptr<double>() : nullptr;
    pair_rows(0, ns, 4, [&](int64_t i0, int64_t i1) {
        double bF[kPairTile], tF[kPairTile], bV[kPairTile], tV[kPairTile], bG[kMaxDifferences][kPairTile],
            tG[kMaxDifferences][kPairTile], seg_f[kPairTile], seg_nu[kPairTile];
        double cw[kMaxDifferences];
        for (int64_t i = i0; i < i1; ++i)
            for (int64_t j0 = 0; j0 < nt; j0 += kPairTile) {
                const int64_t w = std::min(kPairTile, nt - j0);
                for (int64_t jj = 0; jj < w; ++jj) {
                    tF[jj] = tV[jj] = 0.0;
                    for (int d = 0; d < nd; ++d) tG[d][jj] = 0.0;
                    seg_f[jj] = -infinity();
                    seg_nu[jj] = infinity();
                }
                for (int64_t k0 = 0; k0 < g.K; k0 += kBlock) {
                    const int64_t k1 = std::min(g.K, k0 + kBlock);
                    for (int64_t jj = 0; jj < w; ++jj) {
                        bF[jj] = bV[jj] = 0.0;
                        for (int d = 0; d < nd; ++d) bG[d][jj] = 0.0;
                    }
                    for (int64_t k = k0; k < k1; ++k) {
                        const double wk = frequency_weight(k, half), as = As[k * ns + i], as2 = as * as;
                        const double* ae = Ae + k * nt + j0;
                        for (int d = 0; d < nd; ++d) cw[d] = cos_weight(wr.data(), k, D[d], g.L);
                        for (int64_t jj = 0; jj < w; ++jj) {
                            const double prod = ae[jj] * as;
                            bF[jj] = bF[jj] + wk * prod;
                            bV[jj] = bV[jj] + wk * ((ae[jj] * ae[jj]) * as2);
                            for (int d = 0; d < nd; ++d) bG[d][jj] = bG[d][jj] + wk * (prod * cw[d]);
                        }
                    }
                    for (int64_t jj = 0; jj < w; ++jj) {
                        tF[jj] = tF[jj] + bF[jj];
                        tV[jj] = tV[jj] + bV[jj];
                        for (int d = 0; d < nd; ++d) tG[d][jj] = tG[d][jj] + bG[d][jj];
                    }
                }
                for (const auto& seg : g.segments) {
                    const int64_t Kg = seg[3], off = seg[2], hg = seg[1] / 2;
                    for (int64_t jj = 0; jj < w; ++jj) bF[jj] = bV[jj] = 0.0;
                    double sF[kPairTile], sV[kPairTile];
                    for (int64_t jj = 0; jj < w; ++jj) sF[jj] = sV[jj] = 0.0;
                    for (int64_t k0 = 0; k0 < Kg; k0 += kBlock) {
                        const int64_t k1 = std::min(Kg, k0 + kBlock);
                        for (int64_t jj = 0; jj < w; ++jj) bF[jj] = bV[jj] = 0.0;
                        for (int64_t k = k0; k < k1; ++k) {
                            const double wk = frequency_weight(k, hg), as = Ass[(off + k) * ns + i], as2 = as * as;
                            const double* ae = Aes + (off + k) * nt + j0;
                            for (int64_t jj = 0; jj < w; ++jj) {
                                bF[jj] = bF[jj] + wk * (ae[jj] * as);
                                bV[jj] = bV[jj] + wk * ((ae[jj] * ae[jj]) * as2);
                            }
                        }
                        for (int64_t jj = 0; jj < w; ++jj) {
                            sF[jj] = sF[jj] + bF[jj];
                            sV[jj] = sV[jj] + bV[jj];
                        }
                    }
                    const double Lg = double(seg[1]), NLg = double(seg[0]) * double(seg[1]);
                    for (int64_t jj = 0; jj < w; ++jj) {
                        const double fg = sF[jj] / Lg, vg = sV[jj] / NLg;
                        const double nu = vg > 0.0 ? ((2.0 * fg) * fg) / vg : infinity();
                        if (fg > seg_f[jj]) seg_f[jj] = fg;
                        if (nu < seg_nu[jj]) seg_nu[jj] = nu;
                    }
                }
                for (int64_t jj = 0; jj < w; ++jj) {
                    const int64_t j = j0 + jj;
                    double* info = details ? details + (i * nt + j) * kDetails : nullptr;
                    if (src[i] == g0 + j) {
                        if (info)
                            for (int t = 0; t < kDetails; ++t) info[t] = std::numeric_limits<double>::quiet_NaN();
                        continue;
                    }
                    PairSums sums;
                    sums.F0 = tF[jj] / Ld;
                    sums.V = tV[jj] / NL;
                    sums.segment_f = seg_f[jj];
                    sums.segment_nu = seg_nu[jj];
                    for (int d = 0; d < nd; ++d) sums.G[d] = tG[d][jj] / Ld;
                    p[i * nt + j] = pair_p_value(sums, g.several, m, diff_index.data(), S.data() + i * nd,
                                                 r[i * nt + j], code[i * nt + j], double(g.N), double(q), tau,
                                                 nullptr, info);
                }
            }
    });
    return p_t;
}

// Checks of the arithmetic of gaussian_te_bartlett.h (tests): the tail of F(m, df) at Q / m with its iterations, the
// largest eigenvalue of S^-1 G (batches of m x m matrices), and the FFT of rows of length L (a power of two).
std::vector<torch::Tensor> bartlett_tail(torch::Tensor Q_t, torch::Tensor df_t, int64_t m) {
    TORCH_CHECK(m >= 1 && m <= gaussian_te::kMaxSourceLags, "m must be in [1, 4]");
    auto Q = Q_t.to(torch::kFloat64).contiguous(), df = df_t.to(torch::kFloat64).contiguous();
    TORCH_CHECK(Q.numel() == df.numel(), "Q and df must have the same size");
    auto p = torch::empty_like(Q);
    auto it = torch::zeros(Q.sizes(), torch::kInt64);
    for (int64_t i = 0; i < Q.numel(); ++i) {
        int iterations = 0;
        p.data_ptr<double>()[i] = gaussian_te::bartlett::f_tail(Q.data_ptr<double>()[i], df.data_ptr<double>()[i],
                                                               int(m), &iterations);
        it.data_ptr<int64_t>()[i] = iterations;
    }
    return {p, it};
}

// The F tail of the Gaussian surrogate test (gaussian_te_bartlett.h, f_ratio_tail, the function of its CUDA kernel) on
// the host: the upper tail of F(d, d S) at f for every element of f and d (float64), for the tests.
torch::Tensor surrogate_f_tail(torch::Tensor f_t, torch::Tensor d_t, double S) {
    auto f = f_t.to(torch::kFloat64).contiguous(), d = d_t.to(torch::kFloat64).contiguous();
    TORCH_CHECK(f.numel() == d.numel(), "f and d must have the same size");
    auto p = torch::empty_like(f);
    for (int64_t i = 0; i < f.numel(); ++i)
        p.data_ptr<double>()[i] = gaussian_te::bartlett::f_ratio_tail(f.data_ptr<double>()[i], d.data_ptr<double>()[i], S);
    return p;
}

torch::Tensor bartlett_largest_eigenvalue(torch::Tensor S_t, torch::Tensor G_t) {
    auto S = S_t.to(torch::kFloat64).contiguous(), G = G_t.to(torch::kFloat64).contiguous();
    TORCH_CHECK(S.dim() == 3 && S.sizes() == G.sizes() && S.size(1) == S.size(2) && S.size(1) >= 1 &&
                S.size(1) <= gaussian_te::kMaxSourceLags, "S and G must be (batch x m x m), m <= 4");
    const int m = int(S.size(1));
    auto out = torch::empty({S.size(0)}, torch::kFloat64);
    for (int64_t b = 0; b < S.size(0); ++b)
        out.data_ptr<double>()[b] = gaussian_te::bartlett::largest_eigenvalue(S.data_ptr<double>() + b * m * m,
                                                                            G.data_ptr<double>() + b * m * m, m);
    return out;
}

std::vector<torch::Tensor> bartlett_fft(torch::Tensor x_t) {
    auto x = x_t.to(torch::kFloat64).contiguous();
    TORCH_CHECK(x.dim() == 2, "x must be (rows x L)");
    const int64_t L = x.size(1);
    TORCH_CHECK(L >= 1 && gaussian_te::bartlett::padded_length(L) == L, "L must be a power of two");
    std::vector<double> wr, wi;
    twiddles(L, wr, wi);
    auto re = torch::empty_like(x), im = torch::empty_like(x);
    for (int64_t r = 0; r < x.size(0); ++r)
        fft(x.data_ptr<double>() + r * L, L, L, wr, wi, re.data_ptr<double>() + r * L, im.data_ptr<double>() + r * L);
    return {re, im};
}

// The determinant step of the exact filter of the pairs with |r| = 1 (gaussian_te_degenerate.candidates) on the
// CPU, for the two primes at once. For a target t and a group g of kind k = kind[t, g] != 0, the determinant of
// M = U[t, g] Y[s, g]^T (l x l, residues mod p of sums of m products) of every source s: a group of kind 2 whose
// determinant is not 0 mod either prime leaves the pair out (flat_free false, nothing else is computed for it);
// for the other pairs the sums mod p over the groups of kind 1 decide d_zero (0 mod both primes). Residues below
// p < 2^20 keep every product below 2^40 and every sum of up to 2^20 products within int64; the determinant is the
// Laplace expansion along the 2 x 2 minors of the first two rows (the expansion of _det_mod). The flags are those of
// the GPU route for every thread count. The groups of kind 0 (no condition) are not read, nor the groups of a source
// with a constant column (constant: a multiple of the intercept column of the projections, so the determinant is 0).
int64_t residue(int64_t value, int64_t p) {
    const int64_t r = value % p;
    return r < 0 ? r + p : r;
}

int64_t determinant_mod(const int64_t* M, int l, int64_t p) {
    auto minor = [&](int r0, int r1, int a, int b) {
        return residue(M[r0 * l + a] * M[r1 * l + b] - M[r0 * l + b] * M[r1 * l + a], p);
    };
    if (l == 1) return M[0];
    if (l == 2) return minor(0, 1, 0, 1);
    if (l == 3)
        return residue(M[2 * 3 + 0] * minor(0, 1, 1, 2) - M[2 * 3 + 1] * minor(0, 1, 0, 2) +
                           M[2 * 3 + 2] * minor(0, 1, 0, 1), p);
    int64_t out = 0;
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
            int c = -1, d = -1;
            for (int j = 0; j < 4; ++j)
                if (j != a && j != b) (c < 0 ? c : d) = j;
            const int64_t term = minor(0, 1, a, b) * minor(2, 3, c, d);
            out += ((a + b) % 2 == 0) ? -term : term;          // sign (-1)^(rows 1 + 2, columns a + b + 2)
        }
    return residue(out, p);
}

int64_t pair_determinant(const int64_t* u, const int64_t* y, int l, int64_t m, int64_t p) {
    int64_t M[16];
    for (int a = 0; a < l; ++a)
        for (int b = 0; b < l; ++b) {
            int64_t acc = 0;
            for (int64_t c = 0; c < m; ++c) acc += u[a * m + c] * y[b * m + c];
            M[a * l + b] = acc % p;                       // u, y in [0, p): a nonnegative sum
        }
    return determinant_mod(M, l, p);
}

std::vector<torch::Tensor> degenerate_pair_flags(std::vector<torch::Tensor> U_list, std::vector<torch::Tensor> Y_list,
                                                 torch::Tensor kind_t, torch::Tensor constant_t,
                                                 std::vector<int64_t> primes) {
    TORCH_CHECK(U_list.size() == primes.size() && Y_list.size() == primes.size() && !primes.empty(),
                "one U, one Y and one prime each");
    std::vector<torch::Tensor> U, Y;
    for (size_t k = 0; k < primes.size(); ++k) {
        TORCH_CHECK(U_list[k].device().is_cpu() && Y_list[k].device().is_cpu(), "CPU tensors");
        TORCH_CHECK(U_list[k].dim() == 4 && Y_list[k].dim() == 4 && U_list[k].sizes() == U_list[0].sizes() &&
                        Y_list[k].sizes() == Y_list[0].sizes() && U_list[k].size(1) == Y_list[k].size(1) &&
                        U_list[k].size(2) == Y_list[k].size(2) && U_list[k].size(3) == Y_list[k].size(3),
                    "U and Y must be (targets x G x l x m) and (sources x G x l x m)");
        TORCH_CHECK(primes[k] > 1 && primes[k] < (int64_t(1) << 20), "primes below 2^20");
        U.push_back(U_list[k].to(torch::kInt64).contiguous());
        Y.push_back(Y_list[k].to(torch::kInt64).contiguous());
    }
    TORCH_CHECK(kind_t.device().is_cpu() && kind_t.dim() == 2 && kind_t.size(0) == U[0].size(0) &&
                    kind_t.size(1) == U[0].size(1), "kind must be (targets x G)");
    const int l = int(U[0].size(2));
    TORCH_CHECK(l >= 1 && l <= 4 && U[0].size(3) < (int64_t(1) << 20), "1 to 4 source lags, m below 2^20");
    auto kind = kind_t.to(torch::kInt8).contiguous();
    TORCH_CHECK(constant_t.device().is_cpu() && constant_t.dim() == 2 && constant_t.size(0) == Y[0].size(0) &&
                    constant_t.size(1) == Y[0].size(1), "constant must be (sources x G)");
    auto constant = constant_t.to(torch::kBool).contiguous();
    const int64_t nt = U[0].size(0), ns = Y[0].size(0), G = U[0].size(1), m = U[0].size(3);
    const int primes_n = int(primes.size());
    auto d_zero = torch::zeros({ns, nt}, torch::kBool), flat_free = torch::zeros({ns, nt}, torch::kBool);
    std::vector<const int64_t*> u_p, y_p;
    for (int k = 0; k < primes_n; ++k) {
        u_p.push_back(U[k].data_ptr<int64_t>());
        y_p.push_back(Y[k].data_ptr<int64_t>());
    }
    const int8_t* k_p = kind.data_ptr<int8_t>();
    const bool* c_p = constant.data_ptr<bool>();
    bool* z_p = d_zero.data_ptr<bool>();
    bool* f_p = flat_free.data_ptr<bool>();
    at::parallel_for(0, nt, 1, [&](int64_t t0, int64_t t1) {
        std::vector<int64_t> first, second;                // the groups of kind 1 and of kind 2 of a target
        for (int64_t t = t0; t < t1; ++t) {
            first.clear();
            second.clear();
            for (int64_t g = 0; g < G; ++g) {
                if (k_p[t * G + g] == 1) first.push_back(g);
                if (k_p[t * G + g] == 2) second.push_back(g);
            }
            for (int64_t s = 0; s < ns; ++s) {
                bool free = true;
                for (int64_t g : second) {
                    if (c_p[s * G + g]) continue;              // a constant source column: the determinant is 0
                    for (int k = 0; k < primes_n && free; ++k)
                        free = pair_determinant(u_p[k] + (t * G + g) * l * m, y_p[k] + (s * G + g) * l * m, l, m,
                                                primes[k]) == 0;
                    if (!free) break;
                }
                f_p[s * nt + t] = free;
                if (!free) continue;                          // left out: d_zero stays false
                bool zero = true;
                for (int k = 0; k < primes_n && zero; ++k) {
                    int64_t d = 0;
                    for (int64_t g : first) {
                        if (c_p[s * G + g]) continue;
                        d = (d + pair_determinant(u_p[k] + (t * G + g) * l * m, y_p[k] + (s * G + g) * l * m, l, m,
                                                  primes[k])) % primes[k];
                    }
                    zero = d == 0;
                }
                z_p[s * nt + t] = zero;
            }
        }
    });
    return {d_zero, flat_free};
}

// out = (out + A B) mod p in place, of A (rows x K), B (K x C) and out (rows x C), int64 CPU tensors of residues
// below p < 2^20 (any strides; out may be a view): the products of the projections of the exact filter (Projector of
// gaussian_te_degenerate) with exact integer sums, threads over the rows, no buffer beyond the output (the sums of a
// row over kColumns columns at a time on the stack). Each product is below 2^40, so a sum of 2^20 of them stays below
// 2^60 and is reduced mod p then; every result is the exact residue for every thread count.
constexpr int64_t kColumns = 64;

void degenerate_product_add(torch::Tensor A, torch::Tensor B, int64_t p, torch::Tensor out) {
    TORCH_CHECK(A.device().is_cpu() && B.device().is_cpu() && out.device().is_cpu(), "CPU tensors");
    TORCH_CHECK(A.scalar_type() == torch::kInt64 && B.scalar_type() == torch::kInt64 &&
                    out.scalar_type() == torch::kInt64 && A.dim() == 2 && B.dim() == 2 && out.dim() == 2 &&
                    A.size(1) == B.size(0) && out.size(0) == A.size(0) && out.size(1) == B.size(1),
                "A (rows x K), B (K x C) and out (rows x C) must be 2-D int64 tensors");
    TORCH_CHECK(p > 1 && p < (int64_t(1) << 20), "a prime below 2^20");
    const int64_t rows = A.size(0), K = A.size(1), C = B.size(1);
    if (rows == 0 || C == 0 || K == 0) return;
    const int64_t* a_p = A.data_ptr<int64_t>();
    const int64_t* b_p = B.data_ptr<int64_t>();
    int64_t* o_p = out.data_ptr<int64_t>();
    const int64_t a_row = A.stride(0), a_col = A.stride(1), b_row = B.stride(0), b_col = B.stride(1);
    const int64_t o_row = out.stride(0), o_col = out.stride(1);
    const uint64_t q = uint64_t(p);
    constexpr int64_t kReduce = int64_t(1) << 20;
    at::parallel_for(0, rows, 1, [&](int64_t r0, int64_t r1) {
        uint64_t acc[kColumns];
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t c0 = 0; c0 < C; c0 += kColumns) {
                const int64_t n = std::min(kColumns, C - c0);
                for (int64_t j = 0; j < n; ++j) acc[j] = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const uint64_t a = uint64_t(a_p[r * a_row + k * a_col]);
                    if (a) {
                        const int64_t* b = b_p + k * b_row + c0 * b_col;
                        for (int64_t j = 0; j < n; ++j) acc[j] += a * uint64_t(b[j * b_col]);
                    }
                    if ((k + 1) % kReduce == 0)
                        for (int64_t j = 0; j < n; ++j) acc[j] %= q;
                }
                for (int64_t j = 0; j < n; ++j) {
                    int64_t* o = o_p + r * o_row + (c0 + j) * o_col;
                    *o = int64_t((uint64_t(*o) + acc[j] % q) % q);
                }
            }
    });
}

}  // namespace

#ifdef TENEX_APPLE_NETWORK
#include "apple_gaussian.h"
#include "gaussian_shift.h"
#endif
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
#ifdef TENEX_APPLE_NETWORK
    module.attr("apple_moment_plan") = true;
    module.def("gaussian_shift_indices", &gaussian_shift_indices, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("gaussian_null_stats", &gaussian_null_stats, pybind11::call_guard<pybind11::gil_scoped_release>());
#endif
    module.def("mapped_cutoff", &mapped_fdr::cutoff, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("mapped_order", &mapped_fdr::order, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("mapped_edges", &mapped_fdr::edges, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("mapped_trim", &mapped_fdr::trim, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("compute", &compute,
               "Gaussian transfer entropy (float64 CPU): returns (te_bits, partial_correlation, p_value, n_samples); "
               "target_block: the targets of one block of the work space",
               pybind11::arg("data"), pybind11::arg("conditions"), pybind11::arg("starts"), pybind11::arg("sources"),
               pybind11::arg("tau"), pybind11::arg("history"), pybind11::arg("standardize"),
               pybind11::arg("history_step"), pybind11::arg("source_lags"), pybind11::arg("library_math"),
               pybind11::arg("target_block") = 256, pybind11::arg("buffers") = std::vector<torch::Tensor>{},
               pybind11::arg("cross_moments") = pybind11::none());
    module.def("series_kurtosis", &series_kurtosis,
               "kurtosis of every variable over its series (float64), 0 for a variable without variation");
    module.def("series_moments", &series_moments,
               "kurtosis and skewness of every variable over its series and their rounding bounds (float64, rows "
               "(kurtosis, skewness, bound of the skewness, bound of the kurtosis))");
    module.def("series_mean_variance", &series_mean_variance,
               "mean, variance, min and max of every variable over its series (float64, rows (mean, variance, min, "
               "max))");
    module.def("segment_sums", &segment_sums,
               "sum, sum of the squared deviations, min and max of every variable within each segment of dense data");
    module.def("csr_segment_sums", &csr_segment_sums,
               "sum, sum of the squared deviations, min and max of every variable within each segment, from a host "
               "CSR");
    module.def("fixed_math", &fixed_math,
               "host-independent log1p, exp or expm1 of gaussian_te_fixed_math.h (float64), for the tests of their "
               "accuracy");
    module.def("surrogate_f_tail", &surrogate_f_tail,
               "upper tail of F(d, d S) at f (the F tail of the Gaussian surrogate test), for the tests");
    module.def("bartlett_series", &bartlett_series,
               "series of the analytic p-values: (e, s, samples of each segment, target series given the conditions) "
               "of the targets target_begin .. target_end - 1 (target_end < 0: to the last variable) and of the source "
               "rows; e is left out (0 rows) without residuals",
               pybind11::arg("data"), pybind11::arg("conditions"), pybind11::arg("starts"), pybind11::arg("sources"),
               pybind11::arg("tau"), pybind11::arg("history"), pybind11::arg("history_step"),
               pybind11::arg("source_lags"), pybind11::arg("standardize"), pybind11::arg("sample_major"),
               pybind11::arg("condition_series"), pybind11::arg("target_begin") = 0,
               pybind11::arg("target_end") = -1, pybind11::arg("residuals") = true);
    module.def("bartlett_periodograms", &bartlett_periodograms,
               "normalized periodograms of rows of series: (pooled rows x K, segments rows x Ks)");
    module.def("bartlett_p_values", &bartlett_p_values,
               "analytic p-values of a block of pairs from the transposed periodograms, r and the codes of the moments");
    module.def("bartlett_tail", &bartlett_tail, "upper tail of F(m, df) at Q / m and its continued-fraction iterations");
    module.def("bartlett_largest_eigenvalue", &bartlett_largest_eigenvalue,
               "largest eigenvalue of S^-1 G for batches of m x m matrices");
    module.def("bartlett_fft", &bartlett_fft, "radix-2 FFT of rows of length L (real input): (re, im)");
    module.def("degenerate_product_add", &degenerate_product_add, pybind11::call_guard<pybind11::gil_scoped_release>(),
               "out = (out + A B) mod p in place, of int64 CPU residues with exact integer sums (the projections of "
               "the exact filter)");
    module.def("degenerate_pair_flags", &degenerate_pair_flags,
               "the determinant step of the exact filter of the Gaussian pairs with |r| = 1 for every source s and "
               "target t: (d_zero, flat_free), the sum over the groups of kind 1 of det(U[t, g] Y[s, g]^T) 0 mod every "
               "prime, and no group of kind 2 with such a determinant other than 0 (constant: groups to skip, where "
               "every determinant of the source is 0)");
    module.def("degenerate_field_null", &degenerate_field::null_spaces,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "(U_a, U_b, full): the left null spaces in F_(p^2) of the pooled target parts of the exact filter");
    module.def("degenerate_field_flags", &degenerate_field::pair_flags,
               pybind11::call_guard<pybind11::gil_scoped_release>(),
               "the pairs that pass the pooled group of the exact filter: det(U[t] Y[s]^T) 0 in F_(p^2) for every "
               "prime where the target part has full rank and the source an image");
}
