// Included in gaussian_te_cuda.cu to share its stream and Gaussian arithmetic.
// Counts and temporary time series use cells x time x variables. The fit uses uncentered moments of the valid rows
// after within-cell standardization of the complete series.
//
// The default path uses fixed float32 product blocks with float64 accumulation. A poorly conditioned fit
// triggers a retry in exact form. With exact_form and the default float64 GEMM precision, PCA and regression
// use exact integer sums of digit products and a fixed reduction order across GPU models. Explicit float32
// GEMM precision keeps the regression products in float32 even when exact_form is requested.
//
// Memory plan (in multivariate). It decides whether the normalized series stay on the device between the PCA and the
// regression (else the regression uploads and normalizes its cells again), how many cells one upload launch of the
// PCA and one regression launch hold, how many PCA blocks are in flight and how many targets one launch of the scores
// takes, from what the call needs and the device memory available when it starts. A call whose indivisible parts do
// not fit (the outputs, one cell, the genes x genes covariance and its eigensolver, the deconvolution, one target)
// raises a ValueError before any work. Host counts are copied through pinned buffers on their own stream while the
// device normalizes the cells that have arrived.

template <typename T>
struct MultivariateBuffer {
    cudaStream_t stream;
    T* data = nullptr;

    explicit MultivariateBuffer(cudaStream_t stream, size_t size = 0) : stream(stream) {
        if (size) allocate(size);
    }
    void allocate(size_t size) {
        data = static_cast<T*>(c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(size * sizeof(T), stream));
    }
    void release() {
        if (data) c10::cuda::CUDACachingAllocator::raw_delete(data);
        data = nullptr;
    }
    ~MultivariateBuffer() {
        if (data) c10::cuda::CUDACachingAllocator::raw_delete(data);
    }
    MultivariateBuffer(const MultivariateBuffer&) = delete;
    MultivariateBuffer& operator=(const MultivariateBuffer&) = delete;
};

unsigned multivariate_grid(int64_t count) {
    return unsigned(std::min<int64_t>((count + kThreads - 1) / kThreads, 65535));
}

// log1p of the integers 0 .. kMultivariateLogTable - 1. An activity that is one of these integers takes its log1p from
// the table: the same function of the same double, so the same bits as log1p of the value (count data are integers).
// The function is the fixed log1p of gaussian_te_fixed_math.h, the log1p of the series of the p-values
// (gaussian_te_multivariate_p_values.h), so the bits do not depend on the CUDA version.
constexpr int kMultivariateLogTable = 1 << 16;

__global__ void multivariate_log_table(double* table) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kMultivariateLogTable; i += blockDim.x * gridDim.x)
        table[i] = gaussian_te::fixed_math::log1p(double(i));
}

__device__ __forceinline__ double multivariate_log1p(double activity, const double* table) {
    if (activity < double(kMultivariateLogTable) && activity == floor(activity) && !signbit(activity))
        return table[int(activity)];
    return gaussian_te::fixed_math::log1p(activity);
}

// The power of two that scales the deviations of a series before their squares are summed: 0 when the largest
// deviation is at least 2^-480 (the squares of the largest deviations and their mean over at most 2^31 steps are then
// normal doubles, and every operation is the same as without a scale); else the shift that brings the largest
// deviation into [0.5, 1). A deviation and its scaled value are exact multiples of each other, so z = d / sd is the
// same quotient, and the bound |z| <= sqrt(steps) of the digits holds also for series whose deviations would have
// subnormal squares.
__device__ __forceinline__ int multivariate_deviation_shift(double largest) {
    if (!(largest > 0.0) || largest >= 0x1p-480) return 0;
    int exponent = 0;
    frexp(largest, &exponent);
    return -exponent;
}

// Each thread owns one time series. Adjacent threads read adjacent variables.
// The filtered activity is evaluated only for the selected TF columns.
template <typename T>
__global__ void multivariate_normalize(const T* counts, double* output, int cells, int steps, int genes,
                                      int columns, const int* indices, double decay, int* invalid,
                                      const double* table) {
    const int64_t size = int64_t(cells) * columns;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += int64_t(blockDim.x) * gridDim.x) {
        const int col = i % columns;
        const int cell = i / columns;
        const T* src = counts + int64_t(cell) * steps * genes + (indices ? indices[col] : col);
        double* dst = output + int64_t(cell) * steps * columns + col;
        double sum = 0.0, activity = 0.0, first = 0.0;
        bool varies = false;
#pragma unroll 4
        for (int t = 0; t < steps; ++t) {
            double value = double(src[int64_t(t) * genes]);
            if (!isfinite(value) || value < 0.0) {
                atomicOr(invalid, 1);
                value = 0.0;
            }
            activity = decay * activity + value;
            if (!isfinite(activity)) {
                atomicOr(invalid, 2);
                activity = 0.0;
            }
            const double logged = multivariate_log1p(activity, table);
            dst[int64_t(t) * columns] = logged;
            sum += logged;
            if (t == 0) first = logged;
            else varies |= logged != first;
        }
        const double mean = sum / steps;
        double square = 0.0, largest = 0.0;
        if (varies) {
#pragma unroll 4
            for (int t = 0; t < steps; ++t) {
                const double delta = dst[int64_t(t) * columns] - mean;
                square += delta * delta;
                largest = fmax(largest, fabs(delta));
            }
        }
        // deviations whose squares near the subnormal range: the deviations scaled by a power of two first (exact)
        const int shift = multivariate_deviation_shift(largest);
        if (shift != 0) {
            square = 0.0;
            for (int t = 0; t < steps; ++t) {
                const double delta = ldexp(dst[int64_t(t) * columns] - mean, shift);
                square += delta * delta;
            }
        }
        const double sd = sqrt(square / steps);
#pragma unroll 4
        for (int t = 0; t < steps; ++t) {
            double& value = dst[int64_t(t) * columns];
            value = sd > 0.0 ? ldexp(value - mean, shift) / sd : 0.0;
        }
    }
}

// The standardized log1p series of every gene (no filter) for a tile of `tile` genes of one cell: the log1p values
// of the tile in shared memory (steps x tile), then for each gene the sum, the variation, the mean and the sum of
// squared deviations in the order of the time points, then the standardized values. The same operations in the same
// order as multivariate_normalize without a decay, so the same values; the counts are read once and the output is
// written once.
// The form of the call on this thread: false for the default form (binary32 normalization statistics, PCA covariance
// blocks and regression products), true for the exact form (int8 integer products throughout). multivariate sets it
// from its argument exact_form for the call, and to true when the binary32 stability gate trips so the call retries
// in the exact form.
thread_local bool g_multivariate_exact_products = false;

template <typename T>
__global__ void multivariate_normalize_tile(const T* counts, double* output, int cells, int steps, int genes, int tile,
                                            int* invalid, const double* table, bool fast) {
    extern __shared__ double logged[];
    __shared__ double mean_of[32], sd_of[32];
    __shared__ int shift_of[32];
    __shared__ float part_of[kThreads], low_of[kThreads], high_of[kThreads];
    __shared__ float fast_mean[32], fast_scale[32];
    __shared__ int fast_double[32];
    const int g0 = blockIdx.x * tile;
    const int width = min(tile, genes - g0);
    for (int cell = blockIdx.y; cell < cells; cell += gridDim.y) {
        const T* src = counts + int64_t(cell) * steps * genes + g0;
        for (int e = threadIdx.x; e < steps * width; e += blockDim.x) {
            const int t = e / width, g = e - (e / width) * width;
            double value = double(src[int64_t(t) * genes + g]);
            if (!isfinite(value) || value < 0.0) {
                atomicOr(invalid, 1);
                value = 0.0;
            }
            double activity = 0.0;
            activity = 0.0 * activity + value;
            logged[t * width + g] = multivariate_log1p(activity, table);
        }
        __syncthreads();
        if (fast) {
            // (the default form, exact_form=False: the statistics of each gene in binary32 by a group of `per` threads,
            // the standardized values as binary32 products with the reciprocal of the deviation; a gene whose
            // deviations come near the binary32 range takes the binary64 form below)
            const int per = blockDim.x / width;
            const int g = threadIdx.x / per, lane = threadIdx.x - g * per;
            float part = 0.0f, low = INFINITY, high = -INFINITY;
            if (g < width)
                for (int t = lane; t < steps; t += per) {
                    const float v = float(logged[t * width + g]);
                    part += v;
                    low = fminf(low, v);
                    high = fmaxf(high, v);
                }
            part_of[threadIdx.x] = part;
            low_of[threadIdx.x] = low;
            high_of[threadIdx.x] = high;
            __syncthreads();
            if (g < width && lane == 0) {
                float sum = 0.0f;
                for (int j = 0; j < per; ++j) {
                    sum += part_of[threadIdx.x + j];
                    low = fminf(low, low_of[threadIdx.x + j]);
                    high = fmaxf(high, high_of[threadIdx.x + j]);
                }
                fast_mean[g] = sum / float(steps);
                fast_double[g] = high != low ? 0 : -1;   // (-1: a constant series)
            }
            __syncthreads();
            part = 0.0f;
            float largest = 0.0f;
            if (g < width && fast_double[g] == 0)
                for (int t = lane; t < steps; t += per) {
                    const float delta = float(logged[t * width + g]) - fast_mean[g];
                    part += delta * delta;
                    largest = fmaxf(largest, fabsf(delta));
                }
            part_of[threadIdx.x] = part;
            high_of[threadIdx.x] = largest;
            __syncthreads();
            if (g < width && lane == 0) {
                if (fast_double[g] == 0) {
                    float square = 0.0f;
                    for (int j = 0; j < per; ++j) {
                        square += part_of[threadIdx.x + j];
                        largest = fmaxf(largest, high_of[threadIdx.x + j]);
                    }
                    const float sd = sqrtf(square / float(steps));
                    if (largest >= 0x1p-40f && sd > 0.0f) fast_scale[g] = 1.0f / sd;
                    else fast_double[g] = 1;
                } else {
                    fast_scale[g] = 0.0f;
                    fast_double[g] = 0;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x < width && (!fast || fast_double[threadIdx.x] == 1)) {
            const int g = threadIdx.x;
            double sum = 0.0, first = 0.0;
            bool varies = false;
            for (int t = 0; t < steps; ++t) {
                const double value = logged[t * width + g];
                sum += value;
                if (t == 0) first = value;
                else varies |= value != first;
            }
            const double mean = sum / steps;
            double square = 0.0, largest = 0.0;
            if (varies) {
                for (int t = 0; t < steps; ++t) {
                    const double delta = logged[t * width + g] - mean;
                    square += delta * delta;
                    largest = fmax(largest, fabs(delta));
                }
            }
            const int shift = multivariate_deviation_shift(largest);
            if (shift != 0) {
                square = 0.0;
                for (int t = 0; t < steps; ++t) {
                    const double delta = ldexp(logged[t * width + g] - mean, shift);
                    square += delta * delta;
                }
            }
            mean_of[g] = mean;
            sd_of[g] = sqrt(square / steps);
            shift_of[g] = shift;
        }
        __syncthreads();
        double* dst = output + int64_t(cell) * steps * genes + g0;
        for (int e = threadIdx.x; e < steps * width; e += blockDim.x) {
            const int t = e / width, g = e - (e / width) * width;
            if (fast && fast_double[g] != 1) {
                const float bound = sqrtf(float(steps));
                const float z = fast_scale[g] > 0.0f ? (float(logged[t * width + g]) - fast_mean[g]) * fast_scale[g]
                                                     : 0.0f;   // (+0 for a constant series, as the binary64 form)
                dst[int64_t(t) * genes + g] = double(fminf(fmaxf(z, -bound), bound));
                continue;
            }
            const double sd = sd_of[g];
            dst[int64_t(t) * genes + g] = sd > 0.0 ? ldexp(logged[t * width + g] - mean_of[g], shift_of[g]) / sd : 0.0;
        }
        __syncthreads();
    }
}

__global__ void multivariate_pca_gather(const double* normalized, const int64_t* sample_rows,
                                      double* sampled, int rows, int genes, int64_t row_offset) {
    const int64_t size = int64_t(rows) * genes;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += int64_t(blockDim.x) * gridDim.x) {
        sampled[i] = normalized[(sample_rows[i / genes] - row_offset) * genes + i % genes];
    }
}

__global__ void multivariate_pca_center(double* covariance, const double* sum, int rows, int genes) {
    const int64_t size = int64_t(genes) * genes;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += int64_t(blockDim.x) * gridDim.x)
        covariance[i] -= sum[i / genes] * sum[i % genes] / rows;
}

__global__ void multivariate_pca_offset(const double* vectors, const double* sum, double* offset, int rows, int genes) {
    __shared__ double sums[kThreads];
    const int component = blockIdx.x;
    double local = 0.0;
    for (int gene = threadIdx.x; gene < genes; gene += blockDim.x)
        local += vectors[int64_t(component) * genes + gene] * sum[gene];
    const double total = block_sum(local, sums);
    if (threadIdx.x == 0) offset[component] = total / rows;
}

struct MultivariateEvent {
    cudaEvent_t event = nullptr;
    MultivariateEvent() { GTE_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    ~MultivariateEvent() {
        if (event) (void)cudaEventDestroy(event);
    }
    MultivariateEvent(const MultivariateEvent&) = delete;
    MultivariateEvent& operator=(const MultivariateEvent&) = delete;
    void record(cudaStream_t stream) { GTE_CUDA_CHECK(cudaEventRecord(event, stream)); }
    void wait(cudaStream_t stream) { GTE_CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0)); }
};

// Host counts reach the device through two pinned buffers (of the caching host allocator of PyTorch): the host threads
// of the call fill one while the other is copied, so the copy runs at the rate of pinned memory. Without pinned
// memory the copy is a plain copy from pageable memory. Only the transfer changes, not the bytes.
class MultivariateUploader {
  public:
    explicit MultivariateUploader(size_t total_bytes) {
        piece_ = std::max<size_t>(std::min<size_t>(total_bytes, size_t(1) << 20), (total_bytes + 31) / 32);
        try {
            for (auto& buffer : buffers_)
                buffer = torch::empty({int64_t(piece_)}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
        } catch (const c10::Error&) {
            piece_ = 0;
        }
    }
    ~MultivariateUploader() {
        for (int b = 0; b < 2; ++b)
            if (pending_[b]) (void)cudaEventSynchronize(done_[b].event);
    }
    MultivariateUploader(const MultivariateUploader&) = delete;
    MultivariateUploader& operator=(const MultivariateUploader&) = delete;

    // Enqueues the copy of `bytes` from host `source` to device `target` on `stream`. Returns once the host part is
    // done: the source may then change, and the device copy completes in the order of the stream.
    void copy(void* target, const void* source, size_t bytes, cudaStream_t stream) {
        if (piece_ == 0) {
            GTE_CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice, stream));
            return;
        }
        for (size_t at = 0; at < bytes; at += piece_) {
            const size_t size = std::min(piece_, bytes - at);
            const int b = next_;
            next_ ^= 1;
            if (pending_[b]) GTE_CUDA_CHECK(cudaEventSynchronize(done_[b].event));
            unsigned char* staging = buffers_[b].data_ptr<unsigned char>();
            // the parallel copy of PyTorch (its threads; this extension has no OpenMP of its own)
            auto from = torch::from_blob(const_cast<unsigned char*>(static_cast<const unsigned char*>(source) + at),
                                         {int64_t(size)}, torch::TensorOptions().dtype(torch::kUInt8));
            buffers_[b].narrow(0, 0, int64_t(size)).copy_(from);
            GTE_CUDA_CHECK(cudaMemcpyAsync(static_cast<unsigned char*>(target) + at, staging, size,
                                          cudaMemcpyHostToDevice, stream));
            done_[b].record(stream);
            pending_[b] = true;
        }
    }

  private:
    size_t piece_ = 0;
    int next_ = 0;
    bool pending_[2] = {false, false};
    torch::Tensor buffers_[2];
    MultivariateEvent done_[2];
};

__device__ void multivariate_back_solve(const double* lower, const int* keep, int p, double* x) {
    for (int i = p - 1; i >= 0; --i) {
        if (!keep[i]) continue;
        double value = x[i];
        for (int j = i + 1; j < p; ++j) value -= lower[j * p + i] * x[j];
        x[i] = value / lower[i * p + i];
    }
}

// Workspace of the scores of one target (doubles): the factor (p x p), the original diagonal, the right-hand side,
// the coefficients, two vectors of the redundancy test and the column of each TF (k x p); and two int flags of p.
__host__ __device__ inline int64_t multivariate_score_doubles(int p, int k) { return int64_t(p) * p + 6 * int64_t(p) + int64_t(k) * p; }

// The (i, c) pair (c <= i) of index e of the lower triangle in row order.
__device__ __forceinline__ void multivariate_lower_pair(int64_t e, int& i, int& c) {
    int r = int((sqrt(8.0 * double(e) + 1.0) - 1.0) / 2.0);
    while (int64_t(r + 1) * (r + 2) / 2 <= e) ++r;
    while (int64_t(r) * (r + 1) / 2 > e) --r;
    i = r;
    c = int(e - int64_t(r) * (r + 1) / 2);
}

// One factor per target. From L of the full model and the fitted coefficients,
// diag((L L^T)^-1) gives every single-TF drop-one score without refitting. Block b takes target first_gene + b, with
// its workspace at work + b * multivariate_score_doubles(p, k) and flags + b * 2 p. The factorization is that of
// gaussian_te::cholesky_drop (each element: the same subtractions in the same order, then the division by the pivot;
// a pivot at or below the floor drops its column) computed right-looking by the threads of the block.
template <typename T>
__global__ void multivariate_scores(const double* gram, const double* cross, const double* moments,
                                   const int* source_of_gene, T* correlation, T* te, int* unstable, double fp32_floor,
                                   double pivot_floor, int genes, int k, int q, double scale, int first_gene,
                                   double* work, int* flags) {
    __shared__ double residual, pivot;
    __shared__ int kept;
    const int p = q + 1, gene = first_gene + blockIdx.x;
    double* lower = work + int64_t(blockIdx.x) * multivariate_score_doubles(p, k);
    double* original = lower + int64_t(p) * p;
    double* right = original + p;
    double* beta = right + p;
    double* rhs = beta + p;
    double* relation = rhs + p;
    double* columns = relation + p;
    int* keep = flags + int64_t(blockIdx.x) * 2 * p;
    int* identifiable = keep + p;
    const int self = source_of_gene[gene] + 1;
    const double* mom = moments + 3 * gene;
    const double* own = cross + int64_t(gene) * q;
    const double* future = own + int64_t(genes) * q;
    for (int64_t i = threadIdx.x; i < int64_t(p) * p; i += blockDim.x) {
        const int a = int(i / p), b = int(i % p);
        if (a < b) continue;
        double value = a == 0 ? mom[0] : b == 0 ? own[a - 1] : gram[int64_t(a - 1) * q + b - 1];
        if (self > 0 && (a == self || b == self)) value = 0.0;
        lower[i] = value * scale;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < p; i += blockDim.x) {
        right[i] = (i == 0 ? mom[1] : i == self ? 0.0 : future[i - 1]) * scale;
        identifiable[i] = 1;
        original[i] = lower[int64_t(i) * p + i];
    }
    __syncthreads();
    for (int j = 0; j < p; ++j) {
        if (threadIdx.x == 0) {
            const double d = lower[int64_t(j) * p + j];
            const double limit = gaussian_te::kVarianceFloor * original[j];
            kept = d > limit ? 1 : 0;
            keep[j] = kept;
            pivot = kept ? sqrt(d) : 0.0;
            lower[int64_t(j) * p + j] = pivot;
        }
        __syncthreads();
        for (int i = j + 1 + threadIdx.x; i < p; i += blockDim.x) {
            double& x = lower[int64_t(i) * p + j];
            x = kept ? x / pivot : 0.0;
        }
        __syncthreads();
        const int m = p - j - 1;
        for (int64_t e = threadIdx.x; e < int64_t(m) * (m + 1) / 2; e += blockDim.x) {
            int i, c;
            multivariate_lower_pair(e, i, c);
            i += j + 1;
            c += j + 1;
            double& x = lower[int64_t(i) * p + c];
            x -= lower[int64_t(i) * p + j] * lower[int64_t(c) * p + j];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        gaussian_te::forward_solve(lower, keep, p, right, beta);
        double unexplained = mom[2] * scale;
        for (int i = 0; i < p; ++i) unexplained -= beta[i] * beta[i];
        if (unstable) {
            // Reject small residuals and pivots for which rounding in the
            // FP32 products can materially affect the FP64 fit.
            // Check residual (fp32_floor) and full-set pivots 1 / (A^-1)_ii (pivot_floor)
            // across sources, y_now, and PCs so near-collinear dependencies trigger exact fallback.
            const double yy = mom[2] * scale;
            bool fragile = yy > gaussian_te::kVarianceFloor && unexplained <= fp32_floor * yy;
            for (int i = 0; i < p; ++i) {
                if (i == self) continue;
                const double variance = (i == 0 ? mom[0] : gram[int64_t(i - 1) * q + i - 1]) * scale;
                fragile |= variance > gaussian_te::kVarianceFloor && !keep[i];
            }
            if (fragile) atomicMin(unstable, gene);
        }
        residual = fmax(unexplained, 0.0);
        multivariate_back_solve(lower, keep, p, beta);
        for (int dep = 1; dep < p; ++dep) {
            if (keep[dep] || dep == self || gram[int64_t(dep - 1) * q + dep - 1] * scale
                                            <= gaussian_te::kVarianceFloor) continue;
            // A nonconstant dropped column is redundant. Coefficients of
            // retained TFs in that dependence have no unique drop-one effect.
            rhs[0] = own[dep - 1] * scale;
            for (int at = 1; at < p; ++at) rhs[at] = gram[int64_t(at - 1) * q + dep - 1] * scale;
            gaussian_te::forward_solve(lower, keep, p, rhs, relation);
            multivariate_back_solve(lower, keep, p, relation);
            for (int at = 1; at <= k; ++at)
                if (fabs(relation[at]) > sqrt(gaussian_te::kVarianceFloor)) identifiable[at] = 0;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const int at = j + 1;
        double r = 0.0;
        if (keep[at] && identifiable[at] && mom[2] * scale > gaussian_te::kVarianceFloor) {
            double* column = columns + int64_t(j) * p;
            double diag = 0.0;
            for (int i = at; i < p; ++i) {
                double value = i == at ? 1.0 : 0.0;
                if (keep[i]) {
                    for (int h = at; h < i; ++h) value -= lower[int64_t(i) * p + h] * column[h];
                    value /= lower[int64_t(i) * p + i];
                }
                column[i] = value;
                diag += value * value;
            }
            if (unstable) {
                // diag = (A^-1)_{at,at}, so 1 / diag is the pivot of this TF given all other columns.
                const double spread = gram[int64_t(at - 1) * q + at - 1] * scale;
                if (spread > gaussian_te::kVarianceFloor && 1.0 / diag <= pivot_floor * spread)
                    atomicMin(unstable, gene);
            }
            // If the reduced model already predicts the target exactly,
            // rounding in the full fit cannot give this TF a nonzero score.
            const double contribution = beta[at] / sqrt(diag);
            const double variance = residual + contribution * contribution;
            if (variance > gaussian_te::kVarianceFloor)
                r = fmax(-1.0, fmin(1.0, contribution / sqrt(variance)));
        }
        const int64_t edge = int64_t(j) * genes + gene;
        correlation[edge] = T(r);
        const double square = r * r;
        te[edge] = T(-0.5 * (square < 1.0 ? gaussian_te::fixed_math::log1p(-square) : -746.0) / 0.69314718055994530942);
    }
    if (unstable) {
        // Apply the same pivot check to non-scored columns: y_now (0) and PCs (k + 1 .. p - 1).
        const int lanes = min(k, int(blockDim.x));
        if (int(threadIdx.x) < lanes) {
            double* column = columns + int64_t(threadIdx.x) * p;
            for (int c = threadIdx.x; c < p - k; c += lanes) {
                const int at = c == 0 ? 0 : k + c;
                const double spread = (at == 0 ? mom[0] : gram[int64_t(at - 1) * q + at - 1]) * scale;
                if (!keep[at] || spread <= gaussian_te::kVarianceFloor) continue;
                double diag = 0.0;
                for (int i = at; i < p; ++i) {
                    double value = i == at ? 1.0 : 0.0;
                    if (keep[i]) {
                        for (int h = at; h < i; ++h) value -= lower[int64_t(i) * p + h] * column[h];
                        value /= lower[int64_t(i) * p + i];
                    }
                    column[i] = value;
                    diag += value * value;
                }
                if (1.0 / diag <= pivot_floor * spread) atomicMin(unstable, gene);
            }
        }
    }
}

template <typename T>
__global__ void multivariate_nd_input(const T* correlation, double* score, int64_t size) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += int64_t(blockDim.x) * gridDim.x) score[i] = double(float(fabs(correlation[i])));
}

// Only TF rows of the padded square matrix are nonzero. For those rows ND is
// (I + G[:, sources])^-1 G, with the norm of the same rectangular matrix G.
__global__ void multivariate_nd_system(const double* score, const double* largest, const int* sources,
                                      double* system, double* rhs, int k, int genes, float nd_scale) {
    const float divisor = float(sqrt(fmax(0.0, largest[0]))) / nd_scale;
    const int64_t size = int64_t(k) * genes;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += int64_t(blockDim.x) * gridDim.x) {
        const int tf = i % k, target = i / k;
        const float value = float(score[int64_t(tf) * genes + target]);
        rhs[i] = divisor > 0.0f ? value / divisor : value;
    }
    const int64_t square = int64_t(k) * k;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < square;
         i += int64_t(blockDim.x) * gridDim.x) {
        const int row = int(i % k), col = int(i / k);
        const float value = float(score[int64_t(row) * genes + sources[col]]);
        const float g = divisor > 0.0f ? value / divisor : value;
        system[i] = g + float(row == col);
    }
}

__global__ void multivariate_nd_output(const double* score, const double* rhs, float* result, int k, int genes) {
    const int64_t size = int64_t(k) * genes;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += int64_t(blockDim.x) * gridDim.x)
        result[i] = score[i] > 0.0 ? float(fmax(0.0, rhs[(i % genes) * k + i / genes])) : 0.0f;
}

// The symmetric eigenproblems of mGTE (the PCA axes and the scale of the deconvolution) in kernels of this file:
// Householder reduction to tridiagonal form (the lower variant of LAPACK dsytd2), the wanted eigenvalues of the
// tridiagonal matrix by multisection of Sturm counts, their eigenvectors by inverse iteration with the tridiagonal LU
// of LAPACK dgttrf / dgttrs (reorthogonalized within clusters of close eigenvalues, as LAPACK dstein), and the back
// transformation with the reflectors. Every reduction has a fixed order and every operation is an IEEE operation
// (the module is compiled with --fmad=false; fma() where written), so the values are the same on every GPU.

constexpr int kEigenThreads = 256;

// Step i of the reduction of the symmetric n x n matrix a (column-major, both triangles): the reflector that
// annihilates a(i + 2 .., i), stored in a(i + 2 .., i) with v(0) = 1, its tau, d(i) and e(i) (the subdiagonal).
__global__ void eigen_reflect(double* a, int n, int i, double* v, double* tau, double* d, double* e) {
    __shared__ double sums[kEigenThreads];
    const int m = n - i - 1;
    double* col = a + int64_t(i) * n;
    double ss = 0.0;
    for (int r = i + 2 + threadIdx.x; r < n; r += blockDim.x) ss += col[r] * col[r];
    ss = block_sum(ss, sums);
    const double alpha = col[i + 1];
    double beta = alpha, t = 0.0;
    if (ss > 0.0) {
        beta = -copysign(sqrt(alpha * alpha + ss), alpha);
        t = (beta - alpha) / beta;
    }
    const double scale = alpha - beta;
    for (int r = threadIdx.x; r < m; r += blockDim.x) {
        const double value = r == 0 ? 1.0 : (t != 0.0 ? col[i + 1 + r] / scale : 0.0);
        v[r] = value;
        if (r > 0) col[i + 1 + r] = value;
    }
    if (threadIdx.x == 0) {
        tau[i] = t;
        d[i] = col[i];
        e[i] = beta;
        col[i + 1] = beta;
        if (i == n - 2) d[n - 1] = a[int64_t(n - 1) * n + n - 1];
    }
}

// p = tau a22 v (a22 = a(i + 1 .., i + 1 ..), symmetric: row r read as column r), one warp for each row: the lanes sum
// a stride of 32 columns with fma in their order, then the fixed shuffle tree.
__global__ void eigen_symv(const double* a, int n, int i, const double* v, const double* tau, double* p) {
    const int m = n - i - 1;
    const int lane = threadIdx.x & 31;
    const int r = int((int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    if (r >= m) return;
    const double t = tau[i];
    double s = 0.0;
    if (t != 0.0) {
        const double* col = a + int64_t(i + 1 + r) * n + (i + 1);
        for (int c = lane; c < m; c += 32) s = fma(col[c], v[c], s);
    }
    for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down_sync(0xffffffffu, s, offset);
    if (lane == 0) p[r] = t * s;
}

// w = p - (tau / 2) (p . v) v
__global__ void eigen_wvector(const double* p, const double* v, const double* tau, int n, int i, double* w) {
    __shared__ double sums[kEigenThreads];
    const int m = n - i - 1;
    double s = 0.0;
    for (int r = threadIdx.x; r < m; r += blockDim.x) s += p[r] * v[r];
    s = block_sum(s, sums);
    const double k = 0.5 * tau[i] * s;
    for (int r = threadIdx.x; r < m; r += blockDim.x) w[r] = p[r] - k * v[r];
}

// a22 = a22 - (v w' + w v'), the same sum for (r, c) and (c, r), so a stays symmetric
// The rank-2 update of the trailing matrix: element (r, c) of column c (column-major) less v[r] w[c] + w[r] v[c].
// The 32 lanes of a warp take 32 consecutive rows r of one column, so their reads and writes are contiguous; each
// element takes the same operations in either assignment of the threads.
__global__ void eigen_update(double* a, int n, int i, const double* v, const double* w, const double* tau) {
    const int m = n - i - 1;
    const int r = blockIdx.y * 32 + threadIdx.x % 32;
    const int c0 = blockIdx.x * 32;
    if (r >= m || tau[i] == 0.0) return;
    const double vr = v[r], wr = w[r];
    for (int c = c0 + threadIdx.x / 32; c < c0 + 32 && c < m; c += blockDim.x / 32) {
        double& x = a[int64_t(i + 1 + c) * n + (i + 1 + r)];
        x = x - (vr * w[c] + wr * v[c]);
    }
}

// The whole reduction in one cooperative launch (a grid-wide synchronization after the symmetric product and after the
// update of each step) when the reflector fits in shared memory: every value is that of the four kernels above (the
// reflector of every block from the same reduction of one block of kEigenThreads threads, one warp for each row of the
// symmetric product, the dot product of the update in each block from the same reduction, the same update of each
// element), so the two forms give the same bits.
constexpr int64_t kEigenCooperativeOrder = 5000;

__global__ void eigen_tridiagonalize(double* a, int n, double* tau, double* d, double* e, double* p) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    extern __shared__ double v[];
    __shared__ double sums[kEigenThreads];
    const int lane = threadIdx.x & 31;
    const int64_t warp = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t warps = (int64_t(gridDim.x) * blockDim.x) >> 5;
    for (int i = 0; i + 1 < n; ++i) {
        const int m = n - i - 1;
        double* col = a + int64_t(i) * n;
        double ss = 0.0;
        for (int r = i + 2 + threadIdx.x; r < n; r += blockDim.x) ss += col[r] * col[r];
        ss = block_sum(ss, sums);
        const double alpha = col[i + 1];
        double beta = alpha, t = 0.0;
        if (ss > 0.0) {
            beta = -copysign(sqrt(alpha * alpha + ss), alpha);
            t = (beta - alpha) / beta;
        }
        const double scale = alpha - beta;
        for (int r = threadIdx.x; r < m; r += blockDim.x) v[r] = r == 0 ? 1.0 : (t != 0.0 ? col[i + 1 + r] / scale : 0.0);
        __syncthreads();
        for (int64_t r = warp; r < m; r += warps) {
            double s = 0.0;
            if (t != 0.0) {
                const double* column = a + int64_t(i + 1 + r) * n + (i + 1);
                for (int c = lane; c < m; c += 32) s = fma(column[c], v[c], s);
            }
            for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) p[r] = t * s;
        }
        grid.sync();
        if (blockIdx.x == 0) {
            for (int r = 1 + threadIdx.x; r < m; r += blockDim.x) col[i + 1 + r] = v[r];
            if (threadIdx.x == 0) {
                tau[i] = t;
                d[i] = col[i];
                e[i] = beta;
                col[i + 1] = beta;
                if (i == n - 2) d[n - 1] = a[int64_t(n - 1) * n + n - 1];
            }
        }
        double dot = 0.0;
        for (int r = threadIdx.x; r < m; r += blockDim.x) dot += p[r] * v[r];
        dot = block_sum(dot, sums);
        const double k = 0.5 * t * dot;
        if (t != 0.0) {
            for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < int64_t(m) * m;
                 id += int64_t(gridDim.x) * blockDim.x) {
                const int c = int(id / m), r = int(id - int64_t(c) * m);
                const double wr = p[r] - k * v[r], wc = p[c] - k * v[c];
                double& x = a[int64_t(i + 1 + c) * n + (i + 1 + r)];
                x = x - (v[r] * wc + wr * v[c]);
            }
        }
        grid.sync();
    }
}

// Number of eigenvalues of the tridiagonal (d, e) below x (Sturm count of the LDL' recurrence, pivots of magnitude
// below pivmin replaced by -pivmin).
__device__ int eigen_count_below(const double* d, const double* e2, int n, double x, double pivmin) {
    int count = 0;
    double q = d[0] - x;
    if (fabs(q) < pivmin) q = -pivmin;
    if (q < 0.0) ++count;
    for (int i = 1; i < n; ++i) {
        q = (d[i] - x) - e2[i - 1] / q;
        if (fabs(q) < pivmin) q = -pivmin;
        if (q < 0.0) ++count;
    }
    return count;
}

// e2 = e^2, the Gershgorin bounds (widened as LAPACK dstebz) and pivmin of the tridiagonal: bounds[0 .. 2] = lower,
// upper, pivmin, bounds[3] = the 1-norm of the tridiagonal.
__global__ void eigen_bounds(const double* d, const double* e, int n, double* e2, double* bounds) {
    if (threadIdx.x != 0) return;
    double lower = d[0], upper = d[0], emax = 0.0, norm = 0.0;
    for (int i = 0; i < n; ++i) {
        const double left = i > 0 ? fabs(e[i - 1]) : 0.0, right = i < n - 1 ? fabs(e[i]) : 0.0;
        lower = fmin(lower, d[i] - left - right);
        upper = fmax(upper, d[i] + left + right);
        norm = fmax(norm, fabs(d[i]) + left + right);
        if (i < n - 1) {
            e2[i] = e[i] * e[i];
            emax = fmax(emax, e2[i]);
        }
    }
    const double pivmin = DBL_MIN * fmax(1.0, emax);
    const double widen = 2.0 * DBL_EPSILON * fmax(fabs(lower), fabs(upper)) * n + 2.0 * pivmin;
    bounds[0] = lower - widen;
    bounds[1] = upper + widen;
    bounds[2] = pivmin;
    bounds[3] = norm;
}

// Eigenvalues first .. first + count - 1 (ascending order) of the tridiagonal: one block of kEigenPoints threads for
// each, multisection with kEigenPoints points of the interval in each round until no double lies strictly between the
// bounds; the value is the midpoint of the final bounds.
constexpr int kEigenPoints = 128;

__global__ void eigen_values(const double* d, const double* e2, const double* bounds, int n, int first, int count,
                             double* values) {
    __shared__ double points[kEigenPoints];
    __shared__ int state[kEigenPoints];
    __shared__ double low, high;
    __shared__ int done;
    const int t = blockIdx.x;
    if (t >= count) return;
    const int index = first + t;
    const double pivmin = bounds[2];
    if (threadIdx.x == 0) {
        low = bounds[0];
        high = bounds[1];
    }
    __syncthreads();
    for (int round = 0; round < 4096; ++round) {
        const double lo = low, hi = high;
        const double x = lo + (hi - lo) * (double(threadIdx.x + 1) / double(kEigenPoints + 1));
        int status = 0;                           // 0: not strictly inside, 1: inside and below, 2: inside and above
        if (x > lo && x < hi) status = eigen_count_below(d, e2, n, x, pivmin) > index ? 2 : 1;
        points[threadIdx.x] = x;
        state[threadIdx.x] = status;
        __syncthreads();
        if (threadIdx.x == 0) {
            // the points increase: the first point above the eigenvalue bounds it from above, the last point below
            // before it from below
            int first_up = -1, last_below = -1, inside = 0;
            for (int l = 0; l < kEigenPoints; ++l) {
                inside |= state[l];
                if (state[l] == 2) {
                    first_up = l;
                    break;
                }
                if (state[l] == 1) last_below = l;
            }
            done = inside == 0;
            if (first_up >= 0) high = points[first_up];
            if (last_below >= 0) low = points[last_below];
        }
        __syncthreads();
        if (done) break;
    }
    if (threadIdx.x == 0) values[t] = 0.5 * (low + high);
}

// Inverse iteration (LAPACK dstein): the eigenvectors of the tridiagonal for the eigenvalues values[0 .. count),
// ascending. One block for each cluster of eigenvalues closer than 1e-3 of the 1-norm to the previous one (the
// threshold of dstein): the block of the first eigenvalue of the cluster computes its vectors in order; each iteration
// solves, reorthogonalizes against the earlier vectors of the cluster and normalizes (the order of dstein), so that
// the last solve is reorthogonalized too; the other blocks return. A solve leaves a component of about eps x norm / gap
// along the vector of a neighbor whatever the number of iterations, so only eigenvalues more than 1e-3 of the norm
// apart (a component below 1e-12) go without reorthogonalization. The tridiagonal LU with partial pivoting (dgttrf) of
// T - x I is one thread, the dot products and updates are the block.
__global__ void eigen_vectors(const double* d, const double* e, const double* bounds, const double* values, int n,
                              int count, double* z, double* work) {
    __shared__ double sums[kEigenThreads];
    __shared__ int cluster_end;
    __shared__ double shared_value;
    const int j0 = blockIdx.x;
    const double norm = bounds[3];
    const double ortol = 1e-3 * norm;
    if (j0 > 0 && values[j0] - values[j0 - 1] <= ortol) return;          // not the first of its cluster
    if (threadIdx.x == 0) {
        int end = j0 + 1;
        while (end < count && values[end] - values[end - 1] <= ortol) ++end;
        cluster_end = end;
    }
    __syncthreads();
    double* dl = work + int64_t(blockIdx.x) * 5 * n;
    double* dd = dl + n;
    double* du = dd + n;
    double* du2 = du + n;
    double* pivot = du2 + n;
    const double eps = DBL_EPSILON;
    if (norm == 0.0) {
        // the zero matrix: every eigenvalue is 0 and no direction has any variance; the vectors are 0 (a PC of the
        // zero covariance is then a zero column of the design, the fit without it)
        for (int j = j0; j < cluster_end; ++j)
            for (int k = threadIdx.x; k < n; k += blockDim.x) z[int64_t(j) * n + k] = 0.0;
        return;
    }
    double previous = 0.0;
    for (int j = j0; j < cluster_end; ++j) {
        double* x = z + int64_t(j) * n;
        if (threadIdx.x == 0) {
            double value = values[j];
            // separate equal eigenvalues of a cluster (dstein)
            if (j > j0 && value - previous < 10.0 * eps * fabs(value)) value = previous + 10.0 * eps * fabs(previous);
            previous = value;
            shared_value = value;
        }
        __syncthreads();
        const double value = shared_value;
        // start vector: a fixed sequence in (-1, 1)
        for (int k = threadIdx.x; k < n; k += blockDim.x) {
            uint64_t h = (uint64_t(j) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(k) * 0xD1B54A32D192ED03ull);
            h ^= h >> 31;
            h *= 0x94D049BB133111EBull;
            h ^= h >> 29;
            x[k] = double(int64_t(h >> 11) - (int64_t(1) << 52)) / double(int64_t(1) << 52);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // dgttrf of T - value I: dl subdiagonal, dd diagonal, du and du2 the superdiagonals of U, pivot (1: rows i
            // and i + 1 interchanged); a pivot of magnitude below eps * norm is replaced by eps * norm (dlagts)
            for (int i = 0; i < n; ++i) {
                dd[i] = d[i] - value;
                if (i < n - 1) dl[i] = du[i] = e[i];
                if (i < n - 2) du2[i] = 0.0;
                pivot[i] = 0.0;
            }
            for (int i = 0; i < n - 1; ++i) {
                if (fabs(dd[i]) >= fabs(dl[i])) {
                    if (dd[i] != 0.0) {
                        const double fact = dl[i] / dd[i];
                        dl[i] = fact;
                        dd[i + 1] = dd[i + 1] - fact * du[i];
                    }
                } else {
                    const double fact = dd[i] / dl[i];
                    dd[i] = dl[i];
                    dl[i] = fact;
                    const double temp = du[i];
                    du[i] = dd[i + 1];
                    dd[i + 1] = temp - fact * dd[i + 1];
                    if (i < n - 2) {
                        du2[i] = du[i + 1];
                        du[i + 1] = -fact * du[i + 1];
                    }
                    pivot[i] = 1.0;
                }
            }
            const double tiny = eps * norm > 0.0 ? eps * norm : DBL_MIN;
            for (int i = 0; i < n; ++i)
                if (fabs(dd[i]) < tiny) dd[i] = dd[i] < 0.0 ? -tiny : tiny;
        }
        __syncthreads();
        for (int iteration = 0; iteration < 5; ++iteration) {
            if (threadIdx.x == 0) {
                // dgttrs: forward with the interchanges, then backward
                for (int i = 0; i < n - 1; ++i) {
                    if (pivot[i] == 0.0) {
                        x[i + 1] = x[i + 1] - dl[i] * x[i];
                    } else {
                        const double temp = x[i];
                        x[i] = x[i + 1];
                        x[i + 1] = temp - dl[i] * x[i];
                    }
                }
                x[n - 1] = x[n - 1] / dd[n - 1];
                if (n > 1) x[n - 2] = (x[n - 2] - du[n - 2] * x[n - 1]) / dd[n - 2];
                for (int i = n - 3; i >= 0; --i) x[i] = (x[i] - du[i] * x[i + 1] - du2[i] * x[i + 2]) / dd[i];
            }
            __syncthreads();
            // reorthogonalize against the earlier vectors of the cluster (modified Gram-Schmidt in their order)
            for (int other = j0; other < j; ++other) {
                const double* y = z + int64_t(other) * n;
                double s = 0.0;
                for (int k = threadIdx.x; k < n; k += blockDim.x) s += x[k] * y[k];
                s = block_sum(s, sums);
                for (int k = threadIdx.x; k < n; k += blockDim.x) x[k] = x[k] - s * y[k];
                __syncthreads();
            }
            // scale by the 2-norm
            double s = 0.0;
            for (int k = threadIdx.x; k < n; k += blockDim.x) s += x[k] * x[k];
            s = sqrt(block_sum(s, sums));
            for (int k = threadIdx.x; k < n; k += blockDim.x) x[k] = x[k] / s;
            __syncthreads();
        }
    }
}

// The eigenvectors of the matrix from those of the tridiagonal (one block for each): y = H(0) ... H(n - 2) x with the
// reflectors of eigen_reflect stored in a, then unit 2-norm and the sign that makes the component of the largest
// magnitude positive (the first of equal magnitudes). out[t] (n values) holds vector t.
__global__ void eigen_back(const double* a, const double* tau, const double* z, int n, double* out) {
    __shared__ double sums[kEigenThreads];
    __shared__ int best_index[kEigenThreads];
    const int t = blockIdx.x;
    double* y = out + int64_t(t) * n;
    for (int k = threadIdx.x; k < n; k += blockDim.x) y[k] = z[int64_t(t) * n + k];
    __syncthreads();
    for (int i = n - 2; i >= 0; --i) {
        const double h = tau[i];
        if (h == 0.0) continue;
        const double* col = a + int64_t(i) * n;
        double s = 0.0;
        for (int k = i + 1 + threadIdx.x; k < n; k += blockDim.x) s += (k == i + 1 ? 1.0 : col[k]) * y[k];
        s = block_sum(s, sums);
        const double f = h * s;
        for (int k = i + 1 + threadIdx.x; k < n; k += blockDim.x) y[k] = y[k] - f * (k == i + 1 ? 1.0 : col[k]);
        __syncthreads();
    }
    double s = 0.0;
    for (int k = threadIdx.x; k < n; k += blockDim.x) s += y[k] * y[k];
    s = sqrt(block_sum(s, sums));
    if (!(s > 0.0)) {                             // a zero vector (the zero matrix) stays 0
        for (int k = threadIdx.x; k < n; k += blockDim.x) y[k] = 0.0;
        return;
    }
    // the component of the largest magnitude, the first of equal magnitudes: thread maxima over their stride, then a
    // tree on (magnitude, index)
    double best = -1.0;
    int index = n;
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        if (fabs(y[k]) > best) {
            best = fabs(y[k]);
            index = k;
        }
    sums[threadIdx.x] = best;
    best_index[threadIdx.x] = index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const double other = sums[threadIdx.x + stride];
            const int other_index = best_index[threadIdx.x + stride];
            if (other > sums[threadIdx.x] || (other == sums[threadIdx.x] && other_index < best_index[threadIdx.x])) {
                sums[threadIdx.x] = other;
                best_index[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }
    const int largest = best_index[0] < n ? best_index[0] : 0;
    const bool negative = y[largest] < 0.0;
    __syncthreads();
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        const double value = y[k] / s;
        y[k] = negative ? -value : value;
    }
}

// A matrix whose largest magnitude lies outside [2^-400, 2^400] is scaled by an even power of two 2^s that brings it
// into [0.25, 1) before the reduction, and its eigenvalues by 2^-s after (exact): the squares of the reduction, the
// Sturm counts and the pivots of the inverse iteration then stay normal doubles. Any other matrix keeps every
// operation (s = 0). One partial maximum for each block of eigen_largest, read by every block of eigen_scale_matrix.
constexpr int kEigenScaleBlocks = 256;

__global__ void eigen_largest(const double* a, int64_t size, double* partial) {
    __shared__ double largest[kEigenThreads];
    double value = 0.0;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size; i += int64_t(gridDim.x) * blockDim.x)
        value = fmax(value, fabs(a[i]));
    largest[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) largest[threadIdx.x] = fmax(largest[threadIdx.x], largest[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = largest[0];
}

__global__ void eigen_scale_matrix(double* a, int64_t size, const double* partial, int blocks, double* shift_out) {
    double largest = 0.0;
    for (int b = 0; b < blocks; ++b) largest = fmax(largest, partial[b]);
    int shift = 0;
    if (largest > 0.0 && (largest < 0x1p-400 || largest > 0x1p400)) {
        int exponent = 0;
        frexp(largest, &exponent);
        shift = -exponent;
        shift -= shift & 1;                               // even
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *shift_out = double(shift);
    if (shift == 0) return;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size; i += int64_t(gridDim.x) * blockDim.x)
        a[i] = ldexp(a[i], shift);
}

__global__ void eigen_unscale_values(double* values, int count, const double* shift_in) {
    const int shift = int(*shift_in);
    if (shift == 0) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        values[i] = ldexp(values[i], -shift);
}

// The largest `count` eigenvalues of the symmetric n x n matrix a (column-major, both triangles; destroyed) in
// ascending order into values, and with vectors their unit eigenvectors (vector t at vectors + t n).
void multivariate_symmetric_eigen(double* a, int n, int count, double* values, double* vectors, cudaStream_t stream) {
    // bounds: [0, 4) the bounds of the tridiagonal, [4, 4 + kEigenScaleBlocks) the partial maxima, then the shift
    MultivariateBuffer<double> d(stream, n), e(stream, std::max(n, 1)), tau(stream, std::max(n, 1)),
        v(stream, n), p(stream, n), w(stream, n), e2(stream, std::max(n, 1)), bounds(stream, 5 + kEigenScaleBlocks);
    double* const shift = bounds.data + 4 + kEigenScaleBlocks;
    {
        const int64_t size = int64_t(n) * n;
        const int blocks = int(std::clamp<int64_t>((size + kEigenThreads - 1) / kEigenThreads, 1, kEigenScaleBlocks));
        eigen_largest<<<blocks, kEigenThreads, 0, stream>>>(a, size, bounds.data + 4);
        eigen_scale_matrix<<<blocks, kEigenThreads, 0, stream>>>(a, size, bounds.data + 4, blocks, shift);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    GTE_CUDA_CHECK(cudaMemsetAsync(e.data, 0, sizeof(double) * std::max(n, 1), stream));
    GTE_CUDA_CHECK(cudaMemsetAsync(tau.data, 0, sizeof(double) * std::max(n, 1), stream));
    if (n == 1) {
        GTE_CUDA_CHECK(cudaMemcpyAsync(d.data, a, sizeof(double), cudaMemcpyDeviceToDevice, stream));
    }
    int cooperative = 0, device = 0;
    GTE_CUDA_CHECK(cudaGetDevice(&device));
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    if (cooperative && n >= 2 && n <= kEigenCooperativeOrder) {
        int multiprocessors = 0, per_multiprocessor = 0;
        GTE_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
        const size_t shared = size_t(n) * sizeof(double);
        GTE_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, eigen_tridiagonalize,
                                                                     kEigenThreads, shared));
        const int blocks = std::max(1, std::min(multiprocessors, multiprocessors * per_multiprocessor));
        double* a_arg = a;
        int n_arg = n;
        double *tau_arg = tau.data, *d_arg = d.data, *e_arg = e.data, *p_arg = p.data;
        void* args[] = {&a_arg, &n_arg, &tau_arg, &d_arg, &e_arg, &p_arg};
        GTE_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(eigen_tridiagonalize), dim3(blocks),
                                                   dim3(kEigenThreads), args, shared, stream));
    }
    for (int i = 0; i + 1 < n && !(cooperative && n <= kEigenCooperativeOrder); ++i) {
        const int m = n - i - 1;
        eigen_reflect<<<1, kEigenThreads, 0, stream>>>(a, n, i, v.data, tau.data, d.data, e.data);
        eigen_symv<<<unsigned((int64_t(m) * 32 + 255) / 256), 256, 0, stream>>>(a, n, i, v.data, tau.data, p.data);
        eigen_wvector<<<1, kEigenThreads, 0, stream>>>(p.data, v.data, tau.data, n, i, w.data);
        eigen_update<<<dim3(unsigned((m + 31) / 32), unsigned((m + 31) / 32)), 256, 0, stream>>>(
            a, n, i, v.data, w.data, tau.data);
    }
    eigen_bounds<<<1, 32, 0, stream>>>(d.data, e.data, n, e2.data, bounds.data);
    eigen_values<<<unsigned(count), kEigenPoints, 0, stream>>>(d.data, e2.data, bounds.data, n, n - count, count,
                                                                values);
    GTE_CUDA_CHECK(cudaGetLastError());
    if (vectors == nullptr) {
        eigen_unscale_values<<<1, kEigenThreads, 0, stream>>>(values, count, shift);
        GTE_CUDA_CHECK(cudaGetLastError());
        return;
    }
    MultivariateBuffer<double> z(stream, size_t(count) * n), work(stream, size_t(count) * 5 * n);
    eigen_vectors<<<unsigned(count), kEigenThreads, 0, stream>>>(d.data, e.data, bounds.data, values, n, count, z.data,
                                                                 work.data);
    eigen_back<<<unsigned(count), kEigenThreads, 0, stream>>>(a, tau.data, z.data, n, vectors);
    eigen_unscale_values<<<1, kEigenThreads, 0, stream>>>(values, count, shift);
    GTE_CUDA_CHECK(cudaGetLastError());
}

// The largest `count` eigenvalues (ascending) and unit eigenvectors (rows) of a symmetric float64 CUDA matrix by the
// eigensolver of mGTE (multivariate_symmetric_eigen), for its tests.
std::vector<torch::Tensor> multivariate_eigen(torch::Tensor matrix, int64_t count) {
    TORCH_CHECK_VALUE(matrix.is_cuda() && matrix.scalar_type() == torch::kFloat64 && matrix.dim() == 2 &&
                          matrix.size(0) == matrix.size(1) && matrix.size(0) >= 1,
                      "matrix must be a square float64 CUDA matrix");
    const int n = int(matrix.size(0));
    TORCH_CHECK_VALUE(count >= 1 && count <= n, "count must be in [1, ", n, "]");
    const c10::cuda::CUDAGuard guard(matrix.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(matrix.device().index()).stream();
    auto work = matrix.contiguous().clone();      // symmetric: row-major equals column-major
    auto values = torch::empty({count}, matrix.options());
    auto vectors = torch::empty({count, n}, matrix.options());
    multivariate_symmetric_eigen(work.data_ptr<double>(), n, int(count), values.data_ptr<double>(),
                                 vectors.data_ptr<double>(), stream);
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return {values, vectors};
}

// The Gram matrix of the deconvolution: system (k x k, column-major) = score score' over the genes, one warp for each
// element (lane strides with fma, then the fixed shuffle tree).
__global__ void multivariate_nd_gram(const double* score, double* system, int k, int genes) {
    // one warp for each element in turn (a grid-stride loop over the k x k elements: the grid is capped at 65,535
    // blocks)
    const int lane = threadIdx.x & 31;
    const int64_t warps = (int64_t(gridDim.x) * blockDim.x) >> 5;
    for (int64_t element = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; element < int64_t(k) * k;
         element += warps) {
        const int i = int(element % k), j = int(element / k);
        const double* a = score + int64_t(i) * genes;
        const double* b = score + int64_t(j) * genes;
        double s = 0.0;
        for (int g = lane; g < genes; g += 32) s = fma(a[g], b[g], s);
        for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down_sync(0xffffffffu, s, offset);
        if (lane == 0) system[element] = s;
    }
}

// LU of the k x k system with partial pivoting (the first row of the largest magnitude), one block: for each column,
// the pivot, the interchange, the multipliers (IEEE division) and the trailing update fma(-l, u, a) of each element.
// pivots[j] is the row interchanged with j.
__global__ void multivariate_nd_lu(double* system, int* pivots, int k) {
    __shared__ double best[kEigenThreads];
    __shared__ int best_row[kEigenThreads];
    for (int j = 0; j < k; ++j) {
        double mine = -1.0;
        int row = k;
        for (int r = j + threadIdx.x; r < k; r += blockDim.x) {
            const double value = fabs(system[int64_t(j) * k + r]);
            if (value > mine) {
                mine = value;
                row = r;
            }
        }
        best[threadIdx.x] = mine;
        best_row[threadIdx.x] = row;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                const double other = best[threadIdx.x + stride];
                const int other_row = best_row[threadIdx.x + stride];
                if (other > best[threadIdx.x] || (other == best[threadIdx.x] && other_row < best_row[threadIdx.x])) {
                    best[threadIdx.x] = other;
                    best_row[threadIdx.x] = other_row;
                }
            }
            __syncthreads();
        }
        const int p = best_row[0] < k ? best_row[0] : j;
        __syncthreads();
        if (p != j)
            for (int c = threadIdx.x; c < k; c += blockDim.x) {
                const double temp = system[int64_t(c) * k + j];
                system[int64_t(c) * k + j] = system[int64_t(c) * k + p];
                system[int64_t(c) * k + p] = temp;
            }
        if (threadIdx.x == 0) pivots[j] = p;
        __syncthreads();
        const double diagonal = system[int64_t(j) * k + j];
        for (int r = j + 1 + threadIdx.x; r < k; r += blockDim.x)
            system[int64_t(j) * k + r] = system[int64_t(j) * k + r] / diagonal;
        __syncthreads();
        const int rest = k - j - 1;
        for (int e = threadIdx.x; e < rest * rest; e += blockDim.x) {
            const int r = j + 1 + e % rest, c = j + 1 + e / rest;
            double& x = system[int64_t(c) * k + r];
            x = fma(-system[int64_t(j) * k + r], system[int64_t(c) * k + j], x);
        }
        __syncthreads();
    }
}

// Solve with the LU for each right-hand side (one thread for each column of rhs, k x genes column-major): the
// interchanges in order, the unit lower solve and the upper solve, each an fma chain in a fixed order.
__global__ void multivariate_nd_solve(const double* lu, const int* pivots, double* rhs, int k, int genes) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= genes) return;
    double* b = rhs + int64_t(column) * k;
    for (int j = 0; j < k; ++j) {
        const int p = pivots[j];
        if (p != j) {
            const double temp = b[j];
            b[j] = b[p];
            b[p] = temp;
        }
    }
    for (int r = 1; r < k; ++r) {
        double s = b[r];
        for (int c = 0; c < r; ++c) s = fma(-lu[int64_t(c) * k + r], b[c], s);
        b[r] = s;
    }
    for (int r = k - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < k; ++c) s = fma(-lu[int64_t(c) * k + r], b[c], s);
        b[r] = s / lu[int64_t(r) * k + r];
    }
}

// The deconvolution of the k x genes partial correlations into `result` (float32, k x genes): the Gram matrix of the
// scores, its largest eigenvalue, the system and its LU with partial pivoting, all in fixed-order kernels.
void multivariate_deconvolution(const torch::Tensor& correlation, const int* sources, cudaStream_t stream,
                                float nd_scale, torch::Tensor& result) {
    const int k = correlation.size(0), genes = correlation.size(1);
    const int64_t size = int64_t(k) * genes;
    MultivariateBuffer<double> score(stream, size), system(stream, int64_t(k) * k), rhs(stream, size),
        largest(stream, 1);
    MultivariateBuffer<int> pivots(stream, k);
    const auto grid = multivariate_grid(size);
    AT_DISPATCH_FLOATING_TYPES(correlation.scalar_type(), "multivariate Gaussian TE deconvolution", [&] {
        multivariate_nd_input<<<grid, kThreads, 0, stream>>>(correlation.data_ptr<scalar_t>(), score.data, size);
    });
    multivariate_nd_gram<<<multivariate_grid(int64_t(k) * k * 32), kThreads, 0, stream>>>(score.data, system.data, k,
                                                                                          genes);
    GTE_CUDA_CHECK(cudaGetLastError());
    multivariate_symmetric_eigen(system.data, k, 1, largest.data, nullptr, stream);
    multivariate_nd_system<<<grid, kThreads, 0, stream>>>(score.data, largest.data, sources, system.data,
                                                          rhs.data, k, genes, nd_scale);
    multivariate_nd_lu<<<1, kEigenThreads, 0, stream>>>(system.data, pivots.data, k);
    multivariate_nd_solve<<<unsigned((genes + 127) / 128), 128, 0, stream>>>(system.data, pivots.data, rhs.data, k,
                                                                              genes);
    multivariate_nd_output<<<grid, kThreads, 0, stream>>>(score.data, rhs.data, result.data_ptr<float>(), k, genes);
    GTE_CUDA_CHECK(cudaGetLastError());
}

// Multi-GPU calls apply ND once, after the primary GPU has all target columns.
torch::Tensor multivariate_nd(const torch::Tensor& correlation, const std::vector<int>& sources, float scale) {
    TORCH_CHECK_VALUE(correlation.is_cuda() && correlation.is_contiguous() && correlation.dim() == 2 &&
                      correlation.size(0) > 0 && correlation.size(0) == int64_t(sources.size()) &&
                      correlation.size(1) <= INT32_MAX / 3 && scale > 0.f && scale < 1.f,
                      "expected CUDA correlations (sources, genes) and 0 < scale < 1");
    for (int g : sources) TORCH_CHECK_VALUE(g >= 0 && g < correlation.size(1), "source out of range");
    const c10::cuda::CUDAGuard guard(correlation.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(correlation.get_device()).stream();
    auto result = torch::empty(correlation.sizes(), correlation.options().dtype(torch::kFloat32));
    MultivariateBuffer<int> indices(stream, sources.size());
    GTE_CUDA_CHECK(cudaMemcpyAsync(indices.data, sources.data(), sources.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    multivariate_deconvolution(correlation, indices.data, stream, scale, result);
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    return result;
}

// The sampled rows of the PCA enter the covariance kPcaBlockRows at a time: one GEMM of the same shape for every
// full block (the 4,096 rows of one sample block of the pairwise Gaussian TE), whatever the cells of a launch.
constexpr int64_t kPcaBlockRows = kSamplesPerBlock;

// (eager loading, the first cuBLAS use under it and the images loaded on each device: the helpers of the package,
// kernel_code.h module_loading_eager and image_resident, blas_handle_room.h blas_eager_image_bytes, which this file
// includes at its top)
#include "kernel_code.h"
#include "blas_handle_room.h"

// Device memory of the plan. The caching allocator takes device memory in pages of 2 MiB (the allocation
// granularity of device memory), so a buffer of the plan counts its bytes rounded up to that page. An output tensor
// counts the segment that the PyTorch caching allocator takes for it when no cached block holds it (c10
// CUDACachingAllocator: a block of at most 1 MiB takes a 2 MiB segment, one below 10 MiB a 20 MiB segment, a larger
// one its size rounded up to 2 MiB).
constexpr size_t kMultivariatePage = size_t(2) << 20;

size_t multivariate_pages(size_t bytes) {
    return (bytes + kMultivariatePage - 1) / kMultivariatePage * kMultivariatePage;
}

size_t multivariate_segment(size_t bytes) {
    if (bytes <= (size_t(1) << 20)) return size_t(2) << 20;
    if (bytes < (size_t(10) << 20)) return size_t(20) << 20;
    return multivariate_pages(bytes);
}

// The device memory that a call can count on for its buffers: the free memory of its device in whole 2 MiB pages (the
// granularity of device memory) less the local memory that the first launches of its kernels take (`local`,
// multivariate_local_bytes; the local memory of the stack the context has is already taken and not free). When less
// than `needed` is free, the unused memory that the PyTorch caching allocator of this process holds is released first.
// The test-only hook multivariate_device_bytes emulates a device with that much free memory when the call
// starts, before its setup took `setup` bytes (multivariate_setup_bytes). The plan does not change any value.
size_t multivariate_device_bytes(int device, size_t needed, size_t local, size_t setup = 0) {
    size_t free_bytes = 0, total_bytes = 0;
    GTE_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (free_bytes < needed + local) {
        c10::cuda::CUDACachingAllocator::emptyCache();
        GTE_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    }
    free_bytes = free_bytes / kMultivariatePage * kMultivariatePage;
    size_t room = free_bytes > local ? free_bytes - local : 0;
    const char* emulated = tenex_hooks::get("multivariate_device_bytes");
    if (emulated != nullptr && emulated[0] != '\0') {
        const size_t start = size_t(std::max<long long>(0, std::atoll(emulated)));
        room = std::min<size_t>(room, start > setup + local ? start - setup - local : 0);
    }
    return room;
}

// The device memory that the setup of a call took before its plan reads the free memory (the modules of its kernels
// that this call loaded, a cuBLAS handle when the call made one, the scratch of the first product), as
// multivariate_setup_bytes counts it from its parts. A warm call (a setup of its kind finished on the device before,
// and a free handle in the pool) takes from the driver nothing of that, so its setup is the same in every state of the
// device. kind: 0 mGTE, 1 mHTE with a cuBLAS handle, 2 mHTE without one.
struct MultivariateSetupRecord {
    bool done = false;                       // a setup of this kind finished on the device
    bool measured[2] = {false, false};       // [warm]
    size_t bytes[2] = {0, 0};
    size_t image[2] = {0, 0};                // the first cuBLAS use under EAGER within `bytes` (0: none)
};
std::mutex g_setup_mutex;
std::map<std::pair<int, int>, MultivariateSetupRecord> g_setup;
std::map<int, size_t> g_handle_bytes;        // the last cuBLAS handle made on each device (MultivariateBlas)
// the bytes that the PyTorch cache reserves on `device` (all its segments)
size_t multivariate_reserved_bytes(int device) {
    tnx_pt::memory::ensure_cuda_allocator();     // (the allocator set up before its statistics are read)
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    return size_t(std::max<int64_t>(0, stats.reserved_bytes[static_cast<size_t>(
        c10::CachingAllocator::StatType::AGGREGATE)].current));
}
// The setup of a call from its own parts, never from a change of the free memory of the device (which counts what
// other processes allocate or free meanwhile, so that the value would depend on them):
//   `handle`  a handle that the call made in an earlier attempt, as MultivariateBlas bounded it
//   `bound`   what this attempt takes in its setup beyond the segments of the PyTorch cache at most (a handle it
//             makes, the loads of its modules, those of PyTorch and of cuBLAS at their first launch, the first
//             product; multivariate_setup_bound, with the code of cuBLAS that a handle under eager loading loads)
//   `cached`  the segment of the scratch
// in whole 2 MiB pages, rounded up. Each part depends only on the call and on what the process did before on the
// device (a free handle of the pool, the first allocation, the code loaded), so a call states the same setup in every
// state of the other processes. Only these parts go into the record of the setup, and so into the needs of later
// calls. (free_before and reserved_before are not read.)
size_t multivariate_setup_bytes(int device, int kind, size_t handle, size_t bound, size_t free_before,
                                size_t reserved_before, size_t cached, bool warm, size_t image) {
    (void)free_before;
    (void)reserved_before;
    const size_t taken = multivariate_pages(handle + bound + cached);
    const std::lock_guard<std::mutex> lock(g_setup_mutex);
    MultivariateSetupRecord& record = g_setup[std::make_pair(device, kind)];
    record.done = true;
    record.measured[warm] = true;
    record.bytes[warm] = taken;
    record.image[warm] = std::min(image, taken);
    return taken;
}
// the workspace that CUBLAS_WORKSPACE_CONFIG sets (":SIZE:COUNT" pairs, SIZE in KiB)
struct MultivariateWorkspace {
    size_t bytes = 0;                        // its buffers
    size_t pages = 0;                        // its buffers, each in whole 2 MiB pages
    bool whole = true;                       // every buffer is whole pages
};
std::optional<MultivariateWorkspace> multivariate_configured_workspace() {
    const char* config = std::getenv("CUBLAS_WORKSPACE_CONFIG");
    if (config == nullptr || config[0] != ':') return std::nullopt;
    MultivariateWorkspace workspace;
    const char* at = config;
    while (*at == ':') {
        char* end = nullptr;
        const unsigned long long size = std::strtoull(at + 1, &end, 10);
        if (end == at + 1 || *end != ':') return std::nullopt;
        const char* count_at = end + 1;
        const unsigned long long count = std::strtoull(count_at, &end, 10);
        if (end == count_at) return std::nullopt;
        const size_t buffer = size_t(size) * 1024;
        workspace.whole = workspace.whole && buffer % kMultivariatePage == 0;
        workspace.bytes += buffer * size_t(count);
        workspace.pages += (buffer + kMultivariatePage - 1) / kMultivariatePage * kMultivariatePage * size_t(count);
        at = end;
    }
    if (*at != '\0') return std::nullopt;
    return workspace;
}
// The device memory of a new cuBLAS handle that CUBLAS_WORKSPACE_CONFIG sets, when it sets one of whole pages (so no
// buffer shares a page): its workspace and one 2 MiB page for the state of the handle (as cuBLAS takes it on compute
// capability 7.5, 8.6 and 12.0).
std::optional<size_t> multivariate_configured_handle_bytes() {
    const auto workspace = multivariate_configured_workspace();
    if (!workspace.has_value() || !workspace->whole) return std::nullopt;
    return workspace->bytes + kMultivariatePage;
}
// The kinds of cuBLAS products that a call of mGTE runs (tenex_code::BlasProducts): the int8 products of its first
// product and of the exact sums always, and float32 products (cublasSgemm) for gemm_float32 and for the PCA covariance
// of the default form (a call with principal components that does not run the exact products).
unsigned multivariate_blas_products(bool gemm_float32, int n_pc, bool exact_products) {
    return tenex_code::kBlasInt8 | (gemm_float32 || (n_pc > 0 && !exact_products) ? tenex_code::kBlasFloat32 : 0u);
}
// The first cuBLAS use under EAGER that a handle of a call on `device` for the products `products` still loads, in
// whole pages (tenex_code::blas_eager_need: the image of cuBLAS while no handle loaded it on the device, and the
// modules of each kind of the products of the call while no product of that kind loaded them; 0 under lazy loading or
// once they are loaded). The code of cuBLAS counts as resident on the device once a path of the package loaded it there
// (kernel_code.h image_resident, one registry of the process: a cuBLAS handle of the package, create_blas_handle, a
// passed cuSOLVER check, which loads cuBLAS too, or the handle of PyTorch through require_torch_blas_image). A handle
// that PyTorch or another library made outside the package cannot be seen without making one (PyTorch has no query of
// its handles, and the driver does not list the modules of a context), so the first use is counted again then, and the
// refusal says so.
size_t multivariate_eager_need(int device, unsigned products) {
    const uint64_t need = tenex_code::blas_eager_need(device, tenex_code::blas_device_architecture(device), products);
    return need > 0 ? multivariate_pages(size_t(need)) : 0;
}
// The most device memory that a new cuBLAS handle takes on `device`, the bound of a measurement of one (a
// measurement above it counts the memory of another process): the workspace that CUBLAS_WORKSPACE_CONFIG sets, each
// buffer in whole pages, else the default workspace of cuBLAS by compute capability as measured alone (8 MiB below
// 9.0, on 7.5 and 8.6; 64 MiB from 9.0, on 12.0), and one page of state; with one page more for the first device
// allocation of the process on the device (`first`: the driver takes a page for it, measured on 7.5, 8.6 and 12.0
// when neither the PyTorch cache nor an earlier handle had allocated on the device), and the code of cuBLAS when the
// handle loads code under eager module loading (`image`: those bytes, multivariate_eager_need). Under eager loading
// such a handle is at least what create_blas_handle asks for before it makes it, less the page that the call keeps
// beside it (blas_handle_room.h blas_handle_need: the handle of the package table, two pages and the code), so that a
// call with room for this ceiling and a page is never refused there.
size_t multivariate_handle_ceiling(int device, bool first, size_t image = 0) {
    const size_t state = (first ? 2 : 1) * kMultivariatePage;
    const size_t code = image;
    int major = 12, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void)cudaGetLastError();
        major = 12;
        minor = 0;
    }
    const size_t helper = image > 0 ? size_t(tenex_code::blas_handle_bytes(major * 10 + minor)) + kMultivariatePage +
                                          code
                                    : 0;
    if (const auto workspace = multivariate_configured_workspace(); workspace.has_value())
        return std::max(workspace->pages + state + code, helper);
    return std::max((major >= 9 ? size_t(64) : size_t(8)) * (size_t(1) << 20) + state + code, helper);
}
// whether the next device allocation of the process on `device` is its first: no handle was made on it before and
// the PyTorch cache has not allocated on it (multivariate_handle_ceiling, multivariate_setup_bound)
bool multivariate_first_allocation(int device) {
    {
        const std::lock_guard<std::mutex> lock(g_setup_mutex);
        if (g_handle_bytes.count(device) != 0) return false;
    }
    tnx_pt::memory::ensure_cuda_allocator();     // (the allocator set up before its statistics are read)
    return c10::cuda::CUDACachingAllocator::getDeviceStats(device).num_device_alloc == 0;
}
// The pages that the rest of the setup of a call of `kind` takes alone beyond a new handle and the segments of the
// PyTorch cache (the loads of the modules of its kernels, those of PyTorch and of cuBLAS at their first launch, the
// first product), at most, as measured in new processes with only the CUDA context and after a 1 MiB tensor, with
// the option sets of mGTE (4 or 10 PCs, ND, no PCs with float32) and of mHTE (none or 4 PCs, the target and the
// summary conditioning, the level form with 3 bins, float32): mGTE one page on compute capability 12.0 and none on
// 7.5 and 8.6; mHTE two pages on 12.0, whose code of the kernels is larger, and one on 7.5 and 8.6 (two pages from
// 9.0, one below).
size_t multivariate_rest_pages(int device, int kind) {
    if (kind == 0) return 1;
    int major = 12;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
        (void)cudaGetLastError();
        major = 12;
    }
    return major >= 9 ? 2 : 1;
}
// The most device memory that the setup of an attempt of `kind` takes alone beyond the segments of the PyTorch cache
// (multivariate_setup_bytes): a handle that it makes (`made`: its workspace and a page, multivariate_handle_ceiling),
// the rest of the setup (multivariate_rest_pages), one page more when the first device allocation of the process on
// the device falls within the setup (`untouched`, multivariate_first_allocation when the attempt starts: the driver
// takes a page for it, whether the handle or the PyTorch cache makes it), and the code of cuBLAS that the handle and
// the products of the call load under eager loading (`image`: those bytes, multivariate_eager_need when the attempt
// starts).
size_t multivariate_setup_bound(int device, int kind, bool made, bool untouched, size_t image) {
    return (made ? multivariate_handle_ceiling(device, false, image) : 0) +
           (multivariate_rest_pages(device, kind) + (untouched ? 1 : 0)) * kMultivariatePage;
}
// The device memory of a new cuBLAS handle on `device` when it is known (g_setup_mutex held): as the last handle made
// on the device, else as the last one made on another device of the same compute capability in the process (cuBLAS
// sets the same default workspace for both), else as CUBLAS_WORKSPACE_CONFIG sets it.
std::optional<size_t> multivariate_handle_known_locked(int device) {
    const auto own = g_handle_bytes.find(device);
    if (own != g_handle_bytes.end()) return own->second;
    auto capability = [](int d) {
        int major = -1, minor = -1;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
        return major * 100 + minor;
    };
    const int mine = capability(device);
    if (mine >= 0)
        for (const auto& [other, bytes] : g_handle_bytes)
            if (capability(other) == mine) return bytes;
    return multivariate_configured_handle_bytes();
}
// The need that a call names when it stops before its plan: the parts that do not split (`parts`, with the local
// memory of its kernels) and its setup. `exact` when every part of it is known; else a new cuBLAS handle of a size not
// known yet comes on top of `bytes`. `bound` when it holds the bound of the rest of the setup in place of a measure
// (at most `bytes`). `handle` is the new handle within it (0 when the call takes none or its size is not known), and
// `handle_failed` that the parts fitted but cublasCreate did not. `image` is the first cuBLAS use under EAGER within
// `bytes` (0 when the call takes none), a term of its own beside the handle.
struct MultivariateNeed {
    size_t bytes = 0;
    size_t handle = 0;
    size_t image = 0;
    bool exact = true;
    bool bound = false;
    bool handle_failed = false;
};
// The setup that stands in for that of a call that failed before it measured its own (the need its message names):
// the last setup of its kind in the same state on the device; before any, `cached`, and in a cold state the new
// cuBLAS handle as multivariate_handle_known_locked knows it (not exact when it does not, and then only the parts
// known) with the code of cuBLAS that it loads under eager loading (`image`, as the attempt found the device) and the
// bound of the rest of the setup (multivariate_setup_bound without the handle, `untouched` as the attempt found the
// device).
MultivariateNeed multivariate_need_known(int device, int kind, size_t parts, size_t cached, bool warm,
                                         bool takes_handle, bool handle_failed, bool untouched, size_t image) {
    MultivariateNeed need;
    need.handle_failed = handle_failed;
    {
        const std::lock_guard<std::mutex> lock(g_setup_mutex);
        const auto it = g_setup.find(std::make_pair(device, kind));
        if (!handle_failed && it != g_setup.end() && it->second.measured[warm]) {
            need.bytes = parts + it->second.bytes[warm];
            need.image = it->second.image[warm];   // (named on its own, as before the handle)
            return need;
        }
        need.bytes = parts + cached;
        if (warm) return need;
        if (takes_handle) {
            const std::optional<size_t> handle = multivariate_handle_known_locked(device);
            if (handle.has_value()) {
                need.handle = *handle;
                need.bytes += *handle;
            } else {
                need.exact = false;
            }
        }
    }
    // the code of cuBLAS that the new handle loads under eager loading, a known part either way
    if (takes_handle && image > 0) {
        need.bytes += image;
        need.image = image;
    }
    if (!need.exact) return need;
    need.bytes += multivariate_setup_bound(device, kind, false, untouched, 0);
    need.bound = true;
    return need;
}
// The free memory of `device` when an attempt started (`free_before`), as the call sees it: within the test-only
// emulated device of the hook multivariate_device_bytes (multivariate_device_bytes).
size_t multivariate_free_at_start(size_t free_before) {
    const char* emulated = tenex_hooks::get("multivariate_device_bytes");
    if (emulated == nullptr || emulated[0] == '\0') return free_before;
    return std::min<size_t>(free_before, size_t(std::max<long long>(0, std::atoll(emulated))));
}
// The text of a need before the plan (multivariate_need_known) and of the free memory when the attempt started, after
// `what` (the name of the estimator) and before the cause.
std::string multivariate_need_text(const char* what, const MultivariateNeed& need, size_t free_start, int device,
                                   int64_t restarts) {
    std::ostringstream text;
    const char* when = restarts == 0 ? " when the call started" : " when its last attempt started";
    const std::string image = need.image == 0 ? std::string() :
        ", and the first cuBLAS use under EAGER (" + std::to_string(need.image) + " bytes: the code of cuBLAS that the "
        "first handle of the process loads under CUDA_MODULE_LOADING=EAGER, counted again when a call outside the "
        "package loaded it)";
    if (need.handle_failed && !need.exact) {
        text << what << " needs more than the " << free_start << " bytes of device memory that were free on cuda:"
             << device << when << ": its parts that do not split and its setup without the handle ("
             << need.bytes - need.image << " bytes) fit, but a new cuBLAS handle did not, whose memory cuBLAS sets "
             "(its default workspace, CUBLAS_WORKSPACE_CONFIG)" << image;
        return text.str();
    }
    text << what << " needs " << (!need.exact ? "at least " : need.bound ? "at most " : "") << need.bytes
         << " bytes of device memory for the parts that do not split, the modules of its kernels and its cuBLAS handle";
    if (need.handle > 0) text << " (a new one of " << need.handle << " bytes)";
    text << image;
    if (!need.exact) text << ", and a new cuBLAS handle, whose memory cuBLAS sets (its default workspace, "
                             "CUBLAS_WORKSPACE_CONFIG)";
    text << ", but " << free_start << " bytes were free on cuda:" << device << when;
    if (need.handle_failed) text << ": the parts fit, but the new cuBLAS handle did not";
    return text.str();
}

// The cause of a failed allocation or call, for a message: its first sentence (an out-of-memory error of PyTorch up to
// the size it tried to allocate), without the advice and the notes that follow it.
std::string multivariate_short_cause(const c10::Error& error) {
    std::string text = error.what_without_backtrace();
    const size_t tried = text.find("Tried to allocate ");
    if (tried != std::string::npos) {
        const size_t end = text.find(". ", tried);
        if (end != std::string::npos) text.resize(end);
    }
    const size_t newline = text.find('\n');
    if (newline != std::string::npos) text.resize(newline);
    while (!text.empty() && (text.back() == ' ' || text.back() == '.')) text.pop_back();
    return text;
}

// The cuBLAS handle of a call. A handle takes device memory of its own when it is made: its default workspace, which
// cuBLAS sets for the device (CUBLAS_WORKSPACE_CONFIG; 8 MiB on compute capability 8.6 and 64 MiB on 12.0 with cuBLAS
// 13), and its state, in allocations that the driver packs into shared 2 MiB pages. The calls use that workspace (so
// the call takes no second one from the PyTorch cache), take a handle from the pool of the device and give it back
// when they end: only a call that finds no free handle (the first on the device, or one beside another call) makes
// one, and the setup of the others takes no device memory for it. The attempts of one call share its handle. A call
// that made its handle puts it in the pool only when it ran (keep()); one that ends in a refusal or a handoff to the
// host destroys it, so it leaves the device memory as it found it. The call sets the stream and the default math mode on the handle before any product.
// The handles of the pool live as long as the process. `create_failed` (when given) is set when cublasCreate found no
// device memory for a new handle.
class MultivariateBlas {
  public:
    MultivariateBlas(int device, cudaStream_t stream, unsigned products, bool* create_failed = nullptr)
        : device_(device) {
        // (what eager loading still loads for the products of the call: a handle of the pool, which loads nothing, only
        // when nothing is left to load, so that a new handle counts it and loads it inside its check)
        const size_t image = multivariate_eager_need(device, products);
        if (image == 0) {
            const std::lock_guard<std::mutex> lock(mutex());
            auto& free = pool()[device];
            if (!free.empty()) {
                handle = free.back();
                free.pop_back();
            }
        }
        if (handle == nullptr) {
            const bool first = multivariate_first_allocation(device);
            size_t before = 0, after = 0, total = 0;
            GTE_CUDA_CHECK(cudaMemGetInfo(&before, &total));
            // under eager loading a handle that loads code of cuBLAS (the first of the process, or the first for a kind
            // of products) needs room for it, and a load that fails leaves cuBLAS unusable for the process: without
            // room for it and a page beside, the call refuses before cublasCreate (as a handle that did not fit)
            const size_t eager_need = image > 0 ? multivariate_handle_ceiling(device, first, image) + kMultivariatePage
                                                : 0;
            if (image > 0 && before < eager_need) {
                if (create_failed != nullptr) *create_failed = true;
                TORCH_CHECK_WITH(OutOfMemoryError, false, "a new cuBLAS handle needs ", eager_need, " bytes of device "
                                 "memory under CUDA_MODULE_LOADING=EAGER (the code of cuBLAS that the first handle of "
                                 "the process loads, its workspace and its state), but ", before, " bytes are free");
            }
            // (create_blas_handle, blas_handle_room.h: the handle counts for the running call while it lives, and
            // the image of cuBLAS that it loads under eager loading is marked loaded on the device; a handle without
            // device memory, CUBLAS_STATUS_ALLOC_FAILED or CUBLAS_STATUS_NOT_INITIALIZED when the code of cuBLAS did
            // not load, is refused there after one more try under lazy loading)
            cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
            try {
                status = tenex_code::create_blas_handle(&handle, "the multivariate TE", products);
            } catch (const tenex_memory::DeviceRefusal& refusal) {
                handle = nullptr;
                if (create_failed != nullptr) *create_failed = true;
                TORCH_CHECK_WITH(OutOfMemoryError, false, "a new cuBLAS handle found no device memory (",
                                 refusal.what(), ")");
            }
            if (status != CUBLAS_STATUS_SUCCESS) {
                handle = nullptr;
                blas_check(status, "cublasCreate");
            }
            created_ = true;
            handles_made().fetch_add(1, std::memory_order_relaxed);
            (void)after;
            // the handle as what a handle takes at most (multivariate_handle_ceiling; the code of cuBLAS under eager
            // loading in the first one), not as the change of the free memory of the device, which other processes
            // move; a later handle loads no code, so the size known for later handles leaves the code out
            made_bytes_ = multivariate_handle_ceiling(device, first, image);
            const std::lock_guard<std::mutex> lock(g_setup_mutex);
            g_handle_bytes[device] = std::min(made_bytes_, multivariate_handle_ceiling(device, first));
        }
        blas_check(cublasSetStream(handle, stream), "cublasSetStream");
        blas_check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    }
    ~MultivariateBlas() {
        if (handle == nullptr) return;
        if (created_ && !kept_) {
            // (destroy_blas_handle on the device of the handle: it waits for the work of the handle, and the running
            // call no longer holds it)
            int current = -1;
            const bool moved = cudaGetDevice(&current) == cudaSuccess && current != device_ &&
                               cudaSetDevice(device_) == cudaSuccess;
            tenex_code::destroy_blas_handle(handle);
            if (moved) (void)cudaSetDevice(current);
            (void)cudaGetLastError();
            return;
        }
        const std::lock_guard<std::mutex> lock(mutex());
        pool()[device_].push_back(handle);
    }
    // the call ran: a handle that it made goes to the pool when the call ends
    void keep() { kept_ = true; }
    // whether this call made the handle (not one of the pool), and its device memory (0 for a handle of the pool)
    bool made() const { return created_; }
    size_t made_bytes() const { return made_bytes_; }
    // tests: the handles that the calls of this process made
    static std::atomic<int64_t>& handles_made() {
        static std::atomic<int64_t> made{0};
        return made;
    }
    MultivariateBlas(const MultivariateBlas&) = delete;
    MultivariateBlas& operator=(const MultivariateBlas&) = delete;
    // destroys one free handle of the pool of `device` (the current device); whether there was one
    static bool drop_one(int device) {
        cublasHandle_t handle = nullptr;
        {
            const std::lock_guard<std::mutex> lock(mutex());
            auto& free = pool()[device];
            if (free.empty()) return false;
            handle = free.back();
            free.pop_back();
        }
        tenex_code::destroy_blas_handle(handle);
        (void)cudaGetLastError();
        return true;
    }
    // whether the pool of `device` holds a free handle now
    static bool available(int device) {
        const std::lock_guard<std::mutex> lock(mutex());
        const auto it = pool().find(device);
        return it != pool().end() && !it->second.empty();
    }
    cublasHandle_t handle = nullptr;

  private:
    static std::mutex& mutex() {
        static std::mutex m;
        return m;
    }
    static std::map<int, std::vector<cublasHandle_t>>& pool() {
        static auto* handles = new std::map<int, std::vector<cublasHandle_t>>();   // never destroyed (process exit)
        return *handles;
    }
    int device_;
    bool created_ = false;
    bool kept_ = false;
    size_t made_bytes_ = 0;
};

// Whether a call of `kind` on `device` starts in a warm state: a setup of its kind finished on the device before (its
// modules and the kernels of the first products are loaded), and, when it takes a cuBLAS handle, the pool holds one.
bool multivariate_setup_warm(int device, int kind, bool takes_handle) {
    bool done = false;
    {
        const std::lock_guard<std::mutex> lock(g_setup_mutex);
        const auto it = g_setup.find(std::make_pair(device, kind));
        done = it != g_setup.end() && it->second.done;
    }
    return done && (!takes_handle || MultivariateBlas::available(device));
}

// The first product of a cuBLAS handle of the call, so that cuBLAS takes the memory of its first use (its kernels and
// their state) before the plan reads the free memory: one int8 GEMM of 16 x 16 x 16, the kind of call of every int8
// product of the call.
constexpr size_t kMultivariateFirstProductBytes = 2 * 16 * 16 + 16 * 16 * sizeof(int32_t);
void multivariate_blas_first_products(cublasHandle_t handle, cudaStream_t stream) {
    MultivariateBuffer<unsigned char> scratch(stream, kMultivariateFirstProductBytes);
    GTE_CUDA_CHECK(cudaMemsetAsync(scratch.data, 0, 2 * 16 * 16, stream));
    const int8_t* a = reinterpret_cast<const int8_t*>(scratch.data);
    const int8_t* b = a + 16 * 16;
    int32_t* c = reinterpret_cast<int32_t*>(scratch.data + 2 * 16 * 16);
    const int32_t alpha = 1, beta = 0;
    blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, a, CUDA_R_8I, 16, b, CUDA_R_8I, 16,
                            &beta, c, CUDA_R_32I, 16, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx (first product)");
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// The local memory that CUDA takes when it raises the stack of the context to `stack` bytes for each thread (at the
// first launch of a kernel that needs it): the difference to the stack the context has, for every thread the device
// holds, in whole granules of 2 MiB (CUDA takes it in such granules). 0 when the context has that stack.
size_t multivariate_local_bytes(int device, size_t stack) {
    size_t limit = 0;
    GTE_CUDA_CHECK(cudaDeviceGetLimit(&limit, cudaLimitStackSize));
    if (stack <= limit) return 0;
    int multiprocessors = 0, threads = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    return multivariate_pages((stack - limit) * size_t(multiprocessors) * size_t(threads));
}

// Kernels and cuBLAS take device memory outside the plan when they are first used: with lazy loading the module of a
// kernel is loaded at its first launch, and a cuBLAS handle allocates its workspace. A call therefore loads every
// kernel it may launch and makes its handle, with a workspace from the caching allocator, before it reads the free
// memory; cuBLAS then allocates nothing of its own.
// The local memory of each thread of the kernel (its stack) is returned.
template <typename F>
size_t multivariate_load(F* kernel) {
    cudaFuncAttributes attributes;
    GTE_CUDA_CHECK(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)));
    return size_t(attributes.localSizeBytes);
}

size_t multivariate_load_kernels(at::ScalarType counts_type, at::ScalarType output_type, bool gemm_float32);


// The room of a stage: at most what the plan left it (the capacity of the call less the bytes it holds when the stage
// starts), and at most the free memory of the device then (multivariate_device_bytes, less the local memory that the
// kernels may still take). The caching allocator gives its unused blocks back first, once the work queued before has
// run, so that the freed buffers of earlier stages are not kept beside the buffers of this stage and leave no
// fragments: the device memory that the call holds stays within the plan of each stage (planned_bytes bounds it). The
// stage then plans within what it finds.
size_t multivariate_stage_room(int device, cudaStream_t stream, size_t planned, size_t held, size_t capacity,
                               size_t local) {
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    c10::cuda::CUDACachingAllocator::emptyCache();
    const size_t plan_room = capacity > held ? capacity - held : 0;
    return std::min(multivariate_device_bytes(device, std::min(planned, plan_room), local), plan_room);
}

// The regression in kernels of this file. The rows of the regression (row n = cell * usable + t, time burn + t of the
// cell) form chunks of whole cells with at least kMultivariateChunkRows rows. A cross product or moment of a chunk is
// one sequential FMA chain over the rows of the chunk in their order, and the totals add the chunks in their order.
// The chunks depend on the shape alone. A launch of the regression holds whole cells; a chunk that a launch boundary
// splits continues in the next launch from its stored partial sum (the same chain). So neither the plan nor the
// device changes a value: the arithmetic is the same IEEE operations in the same order on every GPU.
constexpr int kMultivariateChunkRows = 4096;

int64_t multivariate_chunk_cells(int usable) {
    return std::max<int64_t>(1, (int64_t(kMultivariateChunkRows) + usable - 1) / usable);
}

// The source columns of the design: the filtered activity of each source, else its normalized series.
__global__ void multivariate_design_sources(const double* normalized, const double* activity, const int* sources,
                                            double* design, int64_t rows, int steps, int usable, int burn,
                                            int genes, int k, int q) {
    const int64_t size = rows * k;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += int64_t(gridDim.x) * blockDim.x) {
        const int64_t n = e / k;
        const int i = int(e % k);
        const int64_t row = n / usable * steps + burn + n % usable;
        design[n * q + i] = activity ? activity[row * k + i] : normalized[row * genes + sources[i]];
    }
}

// The PC columns of the design: the projection of the normalized series of the row on each axis, one FMA chain over
// the genes in their order, less the offset of the axis. 64 rows x 4 `per` axes for each block of 256 threads (`per`
// axes, at most 8, for each thread), the genes in slabs of 32.
__global__ void multivariate_design_pcs(const double* normalized, const double* axes, const double* offset,
                                        double* design, int64_t rows, int steps, int usable, int burn, int genes,
                                        int k, int q, int n_pc, int per) {
    __shared__ double ys[64][33];
    __shared__ double as[32][33];
    const int r = threadIdx.x % 64, group = threadIdx.x / 64;
    const int64_t n0 = int64_t(blockIdx.x) * 64;
    const int p0 = blockIdx.y * 4 * per;
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int g0 = 0; g0 < genes; g0 += 32) {
        for (int e = threadIdx.x; e < 64 * 32; e += blockDim.x) {
            const int rr = e / 32, gg = e % 32;
            const int64_t n = n0 + rr;
            double v = 0.0;
            if (n < rows && g0 + gg < genes) v = normalized[(n / usable * steps + burn + n % usable) * genes + g0 + gg];
            ys[rr][gg] = v;
        }
        for (int e = threadIdx.x; e < 32 * 32; e += blockDim.x) {
            const int pp = e / 32, gg = e % 32;
            as[pp][gg] = pp < 4 * per && p0 + pp < n_pc && g0 + gg < genes ? axes[int64_t(p0 + pp) * genes + g0 + gg]
                                                                           : 0.0;
        }
        __syncthreads();
        const int width = min(32, genes - g0);
        for (int gg = 0; gg < width; ++gg) {
            const double y = ys[r][gg];
#pragma unroll
            for (int m = 0; m < 8; ++m)
                if (m < per) acc[m] = fma(y, as[group * per + m][gg], acc[m]);
        }
        __syncthreads();
    }
    const int64_t n = n0 + r;
    if (n < rows) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int p = p0 + group * per + m;
            if (m < per && p < n_pc) design[n * q + k + p] = acc[m] - offset[p];
        }
    }
}

// The cross products of the chunks of a launch: block (x: 64 columns j of [design, current targets, future targets],
// y: 8 design columns i, z: chunk) writes the products of the chunk to partial (q + 2 genes rows of q values, the
// layout of the products). FP64 (kFloat false, no longer launched: FP64 products are the exact integer products
// below): one FMA chain over the rows of the chunk. FP32 (kFloat): the operands rounded to
// float, an FP32 FMA chain over the rows of each cell, and the cells of the chunk added in FP64.
//   The launch holds the global rows [first_row, first_row + rows); block z takes chunk first_chunk + z. A chunk that
// started before the launch starts from its sum in `resumed`; a chunk that ends after the launch writes its sum to
// `open` instead of partial (only the last chunk of a launch, partial holds the complete chunks from z = 0).
template <bool kFloat>
__global__ void multivariate_products(const double* design, const double* normalized, double* partial,
                                      const double* resumed, double* open, int64_t first_row, int64_t rows,
                                      int64_t total_rows, int64_t first_chunk, int64_t chunk_rows, int q, int genes,
                                      int steps, int usable, int burn, int tau, int target_begin, int targets) {
    __shared__ double ds[32][8];
    __shared__ double xs[32][64];
    const int columns = q + 2 * targets;
    const int j = blockIdx.x * 64 + threadIdx.x;
    const int i0 = blockIdx.y * 8;
    const int64_t chunk = first_chunk + blockIdx.z;
    const int64_t chunk_end = (chunk + 1) * chunk_rows < total_rows ? (chunk + 1) * chunk_rows : total_rows;
    const bool resume = chunk * chunk_rows < first_row;
    const bool complete = chunk_end <= first_row + rows;
    const int64_t n0 = (resume ? first_row : chunk * chunk_rows) - first_row;
    const int64_t n1 = (complete ? chunk_end : first_row + rows) - first_row;
    const int shift = j < q + targets ? burn : burn + tau;
    const int gene = target_begin + (j < q + targets ? j - q : j - q - targets);
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    float part[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (resume && j < columns) {
#pragma unroll
        for (int ii = 0; ii < 8; ++ii)
            if (i0 + ii < q) acc[ii] = resumed[int64_t(j) * q + i0 + ii];
    }
    for (int64_t base = n0; base < n1; base += 32) {
        const int count = int(n1 - base < 32 ? n1 - base : 32);
        for (int e = threadIdx.x; e < 32 * 8; e += blockDim.x) {
            const int tt = e / 8, ii = e % 8;
            ds[tt][ii] = tt < count && i0 + ii < q ? design[(base + tt) * q + i0 + ii] : 0.0;
        }
        int64_t cell = base / usable;
        int t = int(base % usable);
        for (int rr = 0; rr < count; ++rr) {
            double v = 0.0;
            if (j < q) v = design[(base + rr) * q + j];
            else if (j < columns) v = normalized[(cell * steps + shift + t) * genes + gene];
            xs[rr][threadIdx.x] = v;
            if (++t == usable) {
                t = 0;
                ++cell;
            }
        }
        __syncthreads();
        if constexpr (!kFloat) {
            for (int rr = 0; rr < count; ++rr) {
                const double x = xs[rr][threadIdx.x];
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) acc[ii] = fma(ds[rr][ii], x, acc[ii]);
            }
        } else {
            int position = int(base % usable);
            for (int rr = 0; rr < count; ++rr) {
                if (position == 0 && base + rr > n0) {
#pragma unroll
                    for (int ii = 0; ii < 8; ++ii) {
                        acc[ii] += double(part[ii]);
                        part[ii] = 0.0f;
                    }
                }
                const float x = float(xs[rr][threadIdx.x]);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) part[ii] = fmaf(float(ds[rr][ii]), x, part[ii]);
                if (++position == usable) position = 0;
            }
        }
        __syncthreads();
    }
    if constexpr (kFloat) {
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) acc[ii] += double(part[ii]);
    }
    if (j < columns) {
        double* out = (complete ? partial + int64_t(blockIdx.z) * columns * q : open) + int64_t(j) * q;
#pragma unroll
        for (int ii = 0; ii < 8; ++ii)
            if (i0 + ii < q) out[i0 + ii] = acc[ii];
    }
}

// The target moments of the chunks of a launch (xx, xy, yy of each gene): one FMA chain over the rows of the chunk.
// T = float takes the targets rounded to float, as the FP32 cross products do.
template <typename T>
__global__ void multivariate_moments(const double* normalized, double* partial, const double* resumed, double* open,
                                     int64_t first_row, int64_t rows, int64_t total_rows, int64_t first_chunk,
                                     int64_t chunk_rows, int genes, int steps, int usable, int burn, int tau) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= genes) return;
    const int64_t chunk = first_chunk + blockIdx.y;
    const int64_t chunk_end = (chunk + 1) * chunk_rows < total_rows ? (chunk + 1) * chunk_rows : total_rows;
    const bool resume = chunk * chunk_rows < first_row;
    const bool complete = chunk_end <= first_row + rows;
    const int64_t n0 = (resume ? first_row : chunk * chunk_rows) - first_row;
    const int64_t n1 = (complete ? chunk_end : first_row + rows) - first_row;
    int64_t cell = n0 / usable;
    int t = int(n0 % usable);
    double xx = 0.0, xy = 0.0, yy = 0.0;
    if (resume) {
        xx = resumed[3 * int64_t(gene)];
        xy = resumed[3 * int64_t(gene) + 1];
        yy = resumed[3 * int64_t(gene) + 2];
    }
    for (int64_t n = n0; n < n1; ++n) {
        const double x = double(T(normalized[(cell * steps + burn + t) * genes + gene]));
        const double y = double(T(normalized[(cell * steps + burn + tau + t) * genes + gene]));
        xx = fma(x, x, xx);
        xy = fma(x, y, xy);
        yy = fma(y, y, yy);
        if (++t == usable) {
            t = 0;
            ++cell;
        }
    }
    double* out = (complete ? partial + int64_t(blockIdx.y) * 3 * genes : open) + 3 * int64_t(gene);
    out[0] = xx;
    out[1] = xy;
    out[2] = yy;
}

// total += the partial sums of `chunks` chunks, in the order of the chunks.
__global__ void multivariate_add_chunks(const double* partial, double* total, int chunks, int64_t size) {
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += int64_t(gridDim.x) * blockDim.x) {
        double sum = total[e];
        for (int c = 0; c < chunks; ++c) sum += partial[int64_t(c) * size + e];
        total[e] = sum;
    }
}

// Exact integer products on int8 tensor cores (the Ozaki scheme of the pairwise Gaussian TE, gemm_path 2) for the
// FP64 cross products of the regression. Every value x of a column is rounded to the integer m = rint(x 2^(7 S - e))
// (|m| < 2^63, S = 9 digits of base 128), with a scale 2^e fixed by the shape alone: a value standardized within its
// cell over `steps` time points satisfies |z| <= sqrt(steps) (multivariate_z_bound), and a PC value |a . y - o| <=
// 2 sqrt(genes) sqrt(steps) (unit axis, |offset| <= the same bound), so 2^e is above these bounds and every value keeps
// an error of at most 2^(e - 64). The products of all S x S digit pairs are int8 GEMMs with exact int32 sums over
// segments of rows and tiles of columns (one GEMM of the stacked digit planes for each segment and tile; a segment of
// at most 131,072 rows keeps rows x 127^2 < 2^31). The sums of each order d = s + u of a segment give the exact integer
// W = sum over the rows of m_i m_j = sum over d of O_d 2^(7 (16 - d)), added into a 192-bit two's complement integer
// for each pair over all rows of the call (|W| < rows 2^126 < 2^190). The product is 2^(e_i + e_j - 126) times W
// rounded once to the nearest double: the exact product of the rounded values, correctly rounded. Every integer sum is
// exact, so the products depend neither on the segments, the tiles, the launches, the GEMM kernel nor the GPU model.
constexpr int kMultivariateSlices = 9;
constexpr int64_t kMultivariateSegmentRows = 16384;      // rows of one segment (a multiple of 16; speed and memory)

__host__ __device__ __forceinline__ int64_t multivariate_round16(int64_t v) { return (v + 15) / 16 * 16; }

// The int8 products of the PCA covariance (mGTE and mHTE) for one block of sampled rows and one tile of columns: the
// digits hold the 9 slices of the genes_pad16 columns, rows_pad digits each (slice i, column g at (i genes_pad16 + g)
// rows_pad); for each slice i of the tile b0 .. b0 + width_pad, C_i = A^T B_i with A all slices of all columns (m = 9
// genes_pad16) and B_i slice i of the tile, int32 sums in block i of `sums` (m x width_pad each, leading dimension m).
// A tile of all columns is one cublasGemmEx of A with all the digits (B = A, n = 9 genes_pad16; its blocks of columns
// are the C_i), a narrower tile one cublasGemmEx for each slice. One strided batched GEMM with the same A for every
// batch (strideA 0) reads past the end of A (cuBLAS 13 on compute capability 12.0: 144 x 320 digits that ended 11,776
// bytes before the end of a segment of the caching allocator, with nothing mapped after it, faulted), which faults when
// A ends near the end of a mapped segment. Every sum is an
// exact integer, so the calls give the same values.
void multivariate_int8_covariance(cublasHandle_t handle, const int8_t* digits, int64_t genes_pad16, int64_t rows_pad,
                                  int64_t b0, int64_t width_pad, int32_t* sums) {
    const int32_t alpha = 1, beta = 0;
    const int64_t m = int64_t(kMultivariateSlices) * genes_pad16;
    if (b0 == 0 && width_pad == genes_pad16) {
        blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(m), int(m), int(rows_pad), &alpha, digits,
                                CUDA_R_8I, int(rows_pad), digits, CUDA_R_8I, int(rows_pad), &beta, sums, CUDA_R_32I,
                                int(m), CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), "cublasGemmEx (int8 covariance)");
        return;
    }
    for (int i = 0; i < kMultivariateSlices; ++i)
        blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(m), int(width_pad), int(rows_pad), &alpha, digits,
                                CUDA_R_8I, int(rows_pad), digits + (int64_t(i) * genes_pad16 + b0) * rows_pad, CUDA_R_8I,
                                int(rows_pad), &beta, sums + int64_t(i) * m * width_pad, CUDA_R_32I, int(m),
                                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), "cublasGemmEx (int8 covariance)");
}

// tests: multivariate_int8_covariance on device memory at the given addresses (the digits of 9 genes_pad16 columns of
// rows_pad int8 each, the int32 sums of 9 blocks of 9 genes_pad16 x width_pad) for the tile b0 .. b0 + width_pad, with
// a handle of the pool on the current stream of `device`; a test places the digits at the end of a mapped range so
// that any read past them faults.
void multivariate_int8_covariance_at(int64_t digits, int64_t sums, int64_t genes_pad16, int64_t rows_pad, int64_t b0,
                                     int64_t width_pad, int64_t device) {
    TORCH_CHECK(genes_pad16 % 16 == 0 && rows_pad % 16 == 0 && width_pad % 16 == 0 && b0 % 16 == 0 &&
                b0 + width_pad <= genes_pad16, "multivariate_int8_covariance_at: shapes must be multiples of 16");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    MultivariateBlas blas(int(device), stream, tenex_code::kBlasInt8);
    multivariate_int8_covariance(blas.handle, reinterpret_cast<const int8_t*>(digits), genes_pad16, rows_pad, b0,
                                 width_pad, reinterpret_cast<int32_t*>(sums));
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    blas.keep();
}

// The bound of a value standardized within its cell over `steps` time points: z = d / sqrt(sum of d^2 / steps) with the
// deviations d from the computed mean, so |z| <= sqrt(steps) whatever the rounding of the mean (d^2 <= the sum; the
// deviations are scaled by a power of two when their squares would be subnormal, multivariate_deviation_shift). The
// bound sqrt(steps - 1) holds only for the exact mean: a series of equal values but one an ulp away has the computed
// mean of the equal values and z = +-sqrt(steps), which is -2^e for steps = 4^j under that bound, whose rounding
// -2^63 has no bit in the 63 bits of the digits.
inline double multivariate_z_bound(int steps) { return std::sqrt(double(steps)); }

// 2^e above `bound` (frexp of the bound enlarged by 2^-20, above the rounding of the standardized values).
inline int multivariate_scale_exponent(double bound) {
    int e = 0;
    std::frexp(bound * (1.0 + std::ldexp(1.0, -20)), &e);
    return e;
}

// Digits of the rows [first, first + count) of the launch and the columns [column0, column0 + columns): out holds S
// planes of columns_pad rows of rows_pad digits (digit u of column column0 + j at row k of the segment: plane u, row j,
// entry k; zero beyond the segment and the columns). Column c: c < q the design, then the current and the future
// targets. Tiles of 32 rows x 32 columns, read along the columns and written along the rows.
__global__ void multivariate_int8_digits(const double* design, const double* normalized, const int* exponents,
                                         int8_t* out, int64_t first, int64_t count, int column0, int columns,
                                         int columns_pad, int64_t rows_pad, int q, int genes, int steps, int usable,
                                         int burn, int tau, int target_begin, int targets) {
    __shared__ int8_t tile[kMultivariateSlices][32][33];
    const int j0 = blockIdx.x * 32;
    const int64_t k0 = int64_t(blockIdx.y) * 32;
    for (int rr = threadIdx.y; rr < 32; rr += blockDim.y) {
        const int j = j0 + threadIdx.x;
        const int64_t k = k0 + rr;
        long long m = 0;
        if (j < columns && k < count) {
            const int64_t n = first + k;
            const int c = column0 + j;
            double x;
            if (c < q) {
                x = design[n * q + c];
            } else {
                const int64_t cell = n / usable;
                const int t = int(n - cell * usable);
                x = c < q + targets ? normalized[(cell * steps + burn + t) * genes + target_begin + (c - q)]
                                  : normalized[(cell * steps + burn + tau + t) * genes + target_begin + (c - q - targets)];
            }
            m = llrint(ldexp(x, 7 * kMultivariateSlices - exponents[c]));      // to nearest, |m| < 2^63
        }
        const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m)
                                           : static_cast<unsigned long long>(m);
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u) {
            const int digit = int((a >> (7 * (kMultivariateSlices - 1 - u))) & 127ull);
            tile[u][threadIdx.x][rr] = static_cast<int8_t>(m < 0 ? -digit : digit);
        }
    }
    __syncthreads();
    for (int jj = threadIdx.y; jj < 32; jj += blockDim.y) {
        const int j = j0 + jj;
        const int64_t k = k0 + threadIdx.x;
        if (j >= columns_pad || k >= rows_pad) continue;
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u)
            out[(int64_t(u) * columns_pad + j) * rows_pad + k] = j < columns ? tile[u][jj][threadIdx.x] : int8_t(0);
    }
}

constexpr int kMultivariateOrders = 2 * kMultivariateSlices - 1;

// The PC columns of the design on int8 tensor cores (WMMA m32n8k16), used by mGTE: the normalized value z of a row
// (|z| <= sqrt(steps)) and the axis value a (|a| <= 1) are rounded to m = rint(x 2^(63 - e)) with the scale of
// each (fixed by the shape) and cut into 9 signed digits of 7 bits; the products of every digit pair over the genes of
// a section are summed exactly in int32 by order d = s + u (at most 9 pairs x 8,192 genes x 127^2 < 2^31), the orders
// are added in float64 from the smallest up (2^(-7 (d + 2)) each) and scaled by 2^(e_z + e_a), the sections (8,192
// genes each) are added in their order, and the offset of the axis is subtracted. Exact integer sums: the values
// depend neither on the tiles nor on the GPU. multivariate_design_pcs (an FP64 FMA chain) stays for other callers.
//   A block of 256 threads takes m_tiles x 32 rows and p_tiles x 8 axes (one warp for each m32 x n8 tile, m_tiles x
// p_tiles <= 8); the digits of a chunk of 32 genes of its rows and axes are staged in dynamic shared memory, each half
// of 16 genes in its own planes (aligned fragments).
constexpr int kProjectionSection = 8192;      // genes of a section of exact int32 order sums
constexpr int kProjectionThreads = 256;

// digits of the axes, plane u of p_pad axes x genes_pad (a multiple of 16): out[(u p_pad + p) genes_pad + g] (zero
// beyond the axes and the genes)
__global__ void multivariate_axis_digits(const double* axes, int n_pc, int p_pad, int genes, int genes_pad, int e,
                                         int8_t* out) {
    const int64_t size = int64_t(p_pad) * genes_pad;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int p = int(id / genes_pad), g = int(id - int64_t(p) * genes_pad);
        long long m = 0;
        if (p < n_pc && g < genes) m = llrint(ldexp(axes[int64_t(p) * genes + g], 7 * kMultivariateSlices - e));
        const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m)
                                           : static_cast<unsigned long long>(m);
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u) {
            const int digit = int((a >> (7 * (kMultivariateSlices - 1 - u))) & 127ull);
            out[(int64_t(u) * p_pad + p) * genes_pad + g] = static_cast<int8_t>(m < 0 ? -digit : digit);
        }
    }
}

// the 9 digits of four values packed by plane (digit u of value i in byte i of word u), sign and magnitude
__device__ __forceinline__ void projection_digits4(const double* v, double scale, uint32_t* words) {
#pragma unroll
    for (int u = 0; u < kMultivariateSlices; ++u) words[u] = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const long long m = llrint(v[i] * scale);                  // scale a power of two: exact
        const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m)
                                           : static_cast<unsigned long long>(m);
        const uint32_t hi = uint32_t(a >> 32), lo = uint32_t(a);
        const uint32_t digits[kMultivariateSlices] = {
            (hi >> 24) & 127u, (hi >> 17) & 127u, (hi >> 10) & 127u, (hi >> 3) & 127u,
            ((lo >> 28) | (hi << 4)) & 127u, (lo >> 21) & 127u, (lo >> 14) & 127u, (lo >> 7) & 127u, lo & 127u};
        const uint32_t mask = m < 0 ? 0xFFu : 0u;
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u)
            words[u] |= (((digits[u] ^ mask) + (mask & 1u)) & 0xFFu) << (8 * i);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// mma.sync m16n8k32 of signed 8-bit digits with int32 sums (in place) and the fragment loads from shared memory
__device__ __forceinline__ void projection_mma(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void projection_ldmatrix4(uint32_t (&r)[4], const void* p) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void projection_ldmatrix2(uint32_t (&r)[2], const void* p) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
constexpr int kProjectionStride = 48;         // bytes of a staged row of 32 digits (no bank conflicts of ldmatrix)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
// orders D_LO .. D_HI of the genes g_begin .. g_end of the block, added into section (8 values of the lane) from the
// largest order down (the smallest values first). zd[u][h][row][16] (rows of the block), ad[u][h][axis][16] (axes of
// the block), out[warp][32 x 8] in dynamic shared memory.
template <int D_LO, int D_HI>
__device__ __forceinline__ void projection_orders(int8_t* zd, int8_t* ad, int* out, const int64_t* row_base,
                                                  const double* normalized, const int8_t* axis_digits, int rows_block,
                                                  int axes_block, int g_begin, int g_end, int genes, int genes_pad,
                                                  int p_pad, int p_base, double scale, double* section) {
    using namespace nvcuda;
    constexpr int S = kMultivariateSlices, N = D_HI - D_LO + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p_tiles = axes_block / 8, m_tiles = rows_block / 32;
    const bool computes = warp < m_tiles * p_tiles;
    const int m_tile = warp / p_tiles, p_tile = warp - (warp / p_tiles) * p_tiles;
    const int zplane = 16 * rows_block, aplane = 16 * axes_block;     // bytes of a half plane
    wmma::fragment<wmma::accumulator, 32, 8, 16, int> acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) wmma::fill_fragment(acc[i], 0);
    for (int g0 = g_begin; g0 < g_end; g0 += 32) {
        __syncthreads();
        // the rows: four consecutive genes of a row for each step e of the loop
        for (int e = threadIdx.x; e < rows_block * 8; e += blockDim.x) {
            const int rr = e >> 3, quad = e & 7, g = g0 + 4 * quad;
            double v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (row_base[rr] >= 0 && g + i < g_end) ? normalized[row_base[rr] + g + i] : 0.0;
            uint32_t words[S];
            projection_digits4(v, scale, words);
            const int h = quad >> 2, within = 4 * (quad & 3);
#pragma unroll
            for (int u = 0; u < S; ++u)
                *reinterpret_cast<uint32_t*>(zd + (2 * u + h) * zplane + rr * 16 + within) = words[u];
        }
        // the axes: 16 bytes of a half for each step e of the loop
        for (int e = threadIdx.x; e < S * axes_block * 2; e += blockDim.x) {
            const int u = e / (axes_block * 2), rest = e - u * (axes_block * 2), pp = rest >> 1, h = rest & 1;
            const int g = g0 + 16 * h;
            int4 value = make_int4(0, 0, 0, 0);
            if (g < g_end && p_base + pp < p_pad)     // whole halves of 16 genes: digits beyond the genes are zero
                value = *reinterpret_cast<const int4*>(axis_digits + (int64_t(u) * p_pad + p_base + pp) * genes_pad + g);
            *reinterpret_cast<int4*>(ad + (2 * u + h) * aplane + pp * 16) = value;
        }
        __syncthreads();
        if (!computes) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wmma::fragment<wmma::matrix_b, 32, 8, 16, signed char, wmma::col_major> b[S];
#pragma unroll
            for (int u = 0; u < S; ++u)
                wmma::load_matrix_sync(b[u], reinterpret_cast<const signed char*>(ad + (2 * u + h) * aplane +
                                                                                  p_tile * 8 * 16), 16);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                if (s + S - 1 < D_LO || s > D_HI) continue;
                wmma::fragment<wmma::matrix_a, 32, 8, 16, signed char, wmma::row_major> a;
                wmma::load_matrix_sync(a, reinterpret_cast<const signed char*>(zd + (2 * s + h) * zplane +
                                                                               m_tile * 32 * 16), 16);
#pragma unroll
                for (int u = 0; u < S; ++u)
                    if (s + u >= D_LO && s + u <= D_HI) wmma::mma_sync(acc[s + u - D_LO], a, b[u], acc[s + u - D_LO]);
            }
        }
    }
    if (!computes) return;
    int* tile = out + warp * 256;
#pragma unroll
    for (int i = N - 1; i >= 0; --i) {
        wmma::store_matrix_sync(tile, acc[i], 8, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 8; ++j) section[j] += ldexp(double(tile[lane * 8 + j]), -7 * (D_LO + i + 2));
        __syncwarp();
    }
}
#endif

// the dynamic shared memory of a block of rows_block rows and axes_block axes: the mma.sync path (compute capability
// 8.0 and newer: rows of 48 bytes, 16 rows for each m tile) or the WMMA path (7.x: half planes, 32 rows for each m tile,
// and the tiles of the outputs)
inline size_t multivariate_projection_smem(bool mma, int rows_block, int axes_block) {
    if (mma) return size_t(kMultivariateSlices) * 48 * (rows_block + axes_block) + rows_block * sizeof(int64_t);
    return size_t(kMultivariateSlices) * 2 * 16 * (rows_block + axes_block) + 8 * 256 * sizeof(int) +
           rows_block * sizeof(int64_t);
}

// rows of a block: rows_block (32 m_tiles); axes: blockIdx.y * axes_block onward, 8 for each p tile
__global__ void __launch_bounds__(kProjectionThreads) multivariate_int8_design_pcs(
        const double* normalized, const int8_t* axis_digits, const double* offset, double* design, int64_t rows,
        int steps, int usable, int burn, int genes, int genes_pad, int k, int q, int n_pc, int p_pad, int rows_block,
        int axes_block, int e_rows, int e_axes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // m tiles of 16 rows x p tiles of 8 axes, one warp each; every digit pair of a chunk of 32 genes is one
    // m16n8k32 mma into the int32 sum of its order (17 orders of 4 sums for each lane)
    constexpr int S = kMultivariateSlices, ROW = kProjectionStride;
    extern __shared__ __align__(128) unsigned char projection_shared[];
    uint8_t* zs = projection_shared;                                   // [u][row][48]
    uint8_t* as = zs + S * ROW * rows_block;                           // [u][axis][48]
    int64_t* row_base = reinterpret_cast<int64_t*>(as + S * ROW * axes_block);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p_tiles = axes_block / 8, m_tiles = rows_block / 16;
    const bool computes = warp < m_tiles * p_tiles;
    const int m_tile = warp / p_tiles, p_tile = warp - (warp / p_tiles) * p_tiles;
    const int p_base = blockIdx.y * axes_block;
    const int64_t n0 = int64_t(blockIdx.x) * rows_block;
    for (int rr = threadIdx.x; rr < rows_block; rr += blockDim.x) {      // the series offset of each row (-1: none)
        const int64_t n = n0 + rr;
        row_base[rr] = n < rows ? (n / usable * steps + burn + n % usable) * genes : -1;
    }
    const double scale = ldexp(1.0, 7 * S - e_rows);
    // the lane's sums: rows m_tile 16 + (lane / 4) and + 8, axes p_tile 8 + 2 (lane % 4) and + 1
    double result[4] = {0.0, 0.0, 0.0, 0.0};
    for (int g_begin = 0; g_begin < genes; g_begin += kProjectionSection) {
        const int g_end = min(genes, g_begin + kProjectionSection);
        int acc[2 * S - 1][4];
#pragma unroll
        for (int d = 0; d < 2 * S - 1; ++d) acc[d][0] = acc[d][1] = acc[d][2] = acc[d][3] = 0;
        for (int g0 = g_begin; g0 < g_end; g0 += 32) {
            __syncthreads();
            for (int e = threadIdx.x; e < rows_block * 8; e += blockDim.x) {
                const int rr = e >> 3, quad = e & 7, g = g0 + 4 * quad;
                double v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    v[i] = (row_base[rr] >= 0 && g + i < g_end) ? normalized[row_base[rr] + g + i] : 0.0;
                uint32_t words[S];
                projection_digits4(v, scale, words);
#pragma unroll
                for (int u = 0; u < S; ++u)
                    *reinterpret_cast<uint32_t*>(zs + (u * rows_block + rr) * ROW + 4 * quad) = words[u];
            }
            for (int e = threadIdx.x; e < S * axes_block * 2; e += blockDim.x) {
                const int u = e / (axes_block * 2), rest = e - u * (axes_block * 2), pp = rest >> 1, h = rest & 1;
                const int g = g0 + 16 * h;
                int4 value = make_int4(0, 0, 0, 0);
                if (g < g_end && p_base + pp < p_pad)     // whole halves of 16 genes: digits beyond the genes are zero
                    value = *reinterpret_cast<const int4*>(axis_digits + (int64_t(u) * p_pad + p_base + pp) * genes_pad +
                                                           g);
                *reinterpret_cast<int4*>(as + (u * axes_block + pp) * ROW + 16 * h) = value;
            }
            __syncthreads();
            if (!computes) continue;
            uint32_t b[S][2];
#pragma unroll
            for (int u = 0; u < S; ++u)
                projection_ldmatrix2(b[u], as + (u * axes_block + p_tile * 8 + (lane & 7)) * ROW + 16 * ((lane >> 3) & 1));
#pragma unroll
            for (int s = 0; s < S; ++s) {
                uint32_t a[4];
                projection_ldmatrix4(a, zs + (s * rows_block + m_tile * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * ROW +
                                        16 * (lane >> 4));
#pragma unroll
                for (int u = 0; u < S; ++u) projection_mma(acc[s + u], a, b[u]);
            }
        }
        // the orders from the smallest up, then the section into the result
        double section[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
        for (int d = 2 * S - 2; d >= 0; --d)
#pragma unroll
            for (int j = 0; j < 4; ++j) section[j] += ldexp(double(acc[d][j]), -7 * (d + 2));
#pragma unroll
        for (int j = 0; j < 4; ++j) result[j] += ldexp(section[j], e_rows + e_axes);
    }
    if (!computes) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t n = n0 + m_tile * 16 + (lane >> 2) + 8 * (j >> 1);
        const int p = p_base + p_tile * 8 + 2 * (lane & 3) + (j & 1);
        if (n < rows && p < n_pc) design[n * q + k + p] = result[j] - offset[p];
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
    extern __shared__ __align__(128) unsigned char projection_shared[];
    int8_t* zd = reinterpret_cast<int8_t*>(projection_shared);
    int8_t* ad = zd + kMultivariateSlices * 2 * 16 * rows_block;
    int* out = reinterpret_cast<int*>(ad + kMultivariateSlices * 2 * 16 * axes_block);
    int64_t* row_base = reinterpret_cast<int64_t*>(out + 8 * 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p_tiles = axes_block / 8;
    const int p_base = blockIdx.y * axes_block;
    const int64_t n0 = int64_t(blockIdx.x) * rows_block;
    for (int rr = threadIdx.x; rr < rows_block; rr += blockDim.x) {      // the series offset of each row (-1: none)
        const int64_t n = n0 + rr;
        row_base[rr] = n < rows ? (n / usable * steps + burn + n % usable) * genes : -1;
    }
    const double scale = ldexp(1.0, 7 * kMultivariateSlices - e_rows);
    double result[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) result[j] = 0.0;
    for (int g_begin = 0; g_begin < genes; g_begin += kProjectionSection) {
        const int g_end = min(genes, g_begin + kProjectionSection);
        double section[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) section[j] = 0.0;
        projection_orders<kMultivariateSlices, 2 * kMultivariateSlices - 2>(
            zd, ad, out, row_base, normalized, axis_digits, rows_block, axes_block, g_begin, g_end, genes, genes_pad,
            p_pad, p_base, scale, section);
        projection_orders<0, kMultivariateSlices - 1>(
            zd, ad, out, row_base, normalized, axis_digits, rows_block, axes_block, g_begin, g_end, genes, genes_pad,
            p_pad, p_base, scale, section);
#pragma unroll
        for (int j = 0; j < 8; ++j) result[j] += ldexp(section[j], e_rows + e_axes);
    }
    if (warp >= (rows_block / 32) * p_tiles) return;
    const int m_tile = warp / p_tiles, p_tile = warp - (warp / p_tiles) * p_tiles;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = lane * 8 + j;
        const int64_t n = n0 + m_tile * 32 + e / 8;
        const int p = p_base + p_tile * 8 + e % 8;
        if (n < rows && p < n_pc) design[n * q + k + p] = result[j] - offset[p];
    }
#endif
}

// rows of a block of the PC projection with p_tiles tiles of 8 axes: 8 / p_tiles m tiles of 16 rows (mma.sync) or 32
// rows (WMMA), fewer when their staging exceeds the shared memory `limit` of a block (one m tile always fits)
inline int multivariate_projection_rows(bool mma, int p_tiles, int limit) {
    int m_tiles = 8 / p_tiles;
    while (m_tiles > 1 && multivariate_projection_smem(mma, (mma ? 16 : 32) * m_tiles, 8 * p_tiles) > size_t(limit))
        m_tiles /= 2;
    return (mma ? 16 : 32) * m_tiles;
}

// The PC projection on a device: the kernel body (mma.sync when the code that runs on the device was compiled for
// compute capability 8.0 or newer: the PTX version of the kernel, which is the __CUDA_ARCH__ of its body also when the
// driver compiles older PTX for a newer device) and the opt-in shared memory of a block. The MaxDynamicSharedMemorySize of the kernel is set once for each device, under a lock, to the largest
// staging of any launch (every number of axis tiles with the rows that fit), so that no call lowers the size another
// call on the device launches with (the binding releases the GIL).
struct MultivariateProjection {
    bool mma = false;
    int smem_limit = 0;
};

MultivariateProjection multivariate_projection_setup(int device) {
    static std::mutex mutex;
    static std::vector<int> ready;
    static std::vector<MultivariateProjection> setups;
    std::lock_guard<std::mutex> lock(mutex);
    if (ready.size() <= size_t(device)) {
        ready.resize(size_t(device) + 1, 0);
        setups.resize(size_t(device) + 1);
    }
    if (ready[device]) return setups[device];
    MultivariateProjection setup;
    cudaFuncAttributes attributes;
    GTE_CUDA_CHECK(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(multivariate_int8_design_pcs)));
    setup.mma = attributes.ptxVersion >= 80;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&setup.smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    size_t largest = 0;
    for (int p_tiles = 1; p_tiles <= 8; ++p_tiles)
        largest = std::max(largest, multivariate_projection_smem(
            setup.mma, multivariate_projection_rows(setup.mma, p_tiles, setup.smem_limit), 8 * p_tiles));
    GTE_CUDA_CHECK(cudaFuncSetAttribute(multivariate_int8_design_pcs, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(largest)));
    setups[device] = setup;
    ready[device] = 1;
    return setup;
}


// w += a for 192-bit two's complement integers of three 64-bit words (low word first)
__device__ __forceinline__ void multivariate_wide_add(unsigned long long (&w)[3], unsigned long long a0,
                                                      unsigned long long a1, unsigned long long a2) {
    const unsigned long long s0 = w[0] + a0;
    const unsigned long long t1 = w[1] + a1;
    const unsigned long long s1 = t1 + (s0 < w[0] ? 1ull : 0ull);
    const unsigned long long carry = (t1 < w[1] || s1 < t1) ? 1ull : 0ull;
    w[2] = w[2] + a2 + carry;
    w[1] = s1;
    w[0] = s0;
}

// The exact integers W of the pairs of a tile of columns (column0 + j, j < width) += the W of a segment from the int32
// sums of its GEMM: c column-major with S q_pad rows (digit s of design column i at row s q_pad + i) and S width_pad
// columns (digit u of column column0 + j at column u width_pad + j). W of a segment = sum over d of O_d 2^(7 (16 - d))
// with the order sums O_d = sum over s + u = d of the digit pair sums (Horner from d = 0); wide holds the three words
// of each pair in three planes of `size` = q x columns (the pair of column c and design column i at c q + i).
__global__ void multivariate_int8_accumulate(const int32_t* c, unsigned long long* wide, int q, int q_pad, int column0,
                                             int width, int width_pad, int64_t size) {
    const int64_t rows_c = int64_t(kMultivariateSlices) * q_pad;
    const int64_t pairs = int64_t(q) * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < pairs; id += int64_t(gridDim.x) * blockDim.x) {
        const int i = int(id % q), j = int(id / q);
        unsigned long long w[3] = {0ull, 0ull, 0ull};
        for (int d = 0; d < kMultivariateOrders; ++d) {
            long long order = 0;
            for (int u = d >= kMultivariateSlices ? d - kMultivariateSlices + 1 : 0; u <= d && u < kMultivariateSlices;
                 ++u)
                order += c[(int64_t(u) * width_pad + j) * rows_c + int64_t(d - u) * q_pad + i];
            w[2] = (w[2] << 7) | (w[1] >> 57);
            w[1] = (w[1] << 7) | (w[0] >> 57);
            w[0] <<= 7;
            const unsigned long long extension = order < 0 ? ~0ull : 0ull;
            multivariate_wide_add(w, static_cast<unsigned long long>(order), extension, extension);
        }
        const int64_t at = int64_t(column0 + j) * q + i;
        unsigned long long total[3] = {wide[at], wide[size + at], wide[2 * size + at]};
        multivariate_wide_add(total, w[0], w[1], w[2]);
        wide[at] = total[0];
        wide[size + at] = total[1];
        wide[2 * size + at] = total[2];
    }
}

// The double nearest to the 192-bit two's complement integer w (ties to even) times 2^scale (no underflow: the scales
// of the products are at least 2^-124).
__device__ __forceinline__ double multivariate_wide_round(const unsigned long long (&w)[3], int scale) {
    unsigned long long a[3] = {w[0], w[1], w[2]};
    const bool negative = static_cast<long long>(a[2]) < 0;
    if (negative) {
        a[0] = ~a[0];
        a[1] = ~a[1];
        a[2] = ~a[2];
        multivariate_wide_add(a, 1ull, 0ull, 0ull);
    }
    const int top = a[2] ? 128 + 63 - __clzll(static_cast<long long>(a[2]))
                  : a[1] ? 64 + 63 - __clzll(static_cast<long long>(a[1]))
                  : a[0] ? 63 - __clzll(static_cast<long long>(a[0])) : -1;
    if (top < 0) return 0.0;
    double value;
    if (top <= 52) {
        value = ldexp(double(a[0]), scale);
    } else {
        const int shift = top - 52;                      // the 53 bits from bit shift up kept, the bits below rounded
        auto bits = [&](int s) {                         // the 64 bits of a from bit s up
            const int limb = s >> 6, offset = s & 63;
            const unsigned long long low = limb == 0 ? a[0] : limb == 1 ? a[1] : a[2];
            const unsigned long long high = limb == 0 ? a[1] : limb == 1 ? a[2] : 0ull;
            return offset ? (low >> offset) | (high << (64 - offset)) : low;
        };
        unsigned long long mantissa = bits(shift);
        const int half = shift - 1;                      // the first bit below the kept bits
        const bool round = (bits(half) & 1ull) != 0ull;
        bool sticky = false;                             // any bit below the first one
        for (int limb = 0; limb < 3 && 64 * limb < half; ++limb) {
            const int width = min(64, half - 64 * limb);
            const unsigned long long mask = width == 64 ? ~0ull : (1ull << width) - 1ull;
            sticky |= (a[limb] & mask) != 0ull;
        }
        if (round && (sticky || (mantissa & 1ull))) ++mantissa;        // at most 2^53: exact
        value = ldexp(double(mantissa), shift + scale);
    }
    return negative ? -value : value;
}

// The products (layout: column j, design column i at j q + i) from the exact integers W: W 2^(e_i + e_j - 126) rounded
// once.
__global__ void multivariate_int8_combine(const unsigned long long* wide, const int* exponents, double* products, int q,
                                          int columns) {
    const int64_t size = int64_t(q) * columns;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int i = int(id % q), j = int(id / q);
        const unsigned long long w[3] = {wide[id], wide[size + id], wide[2 * size + id]};
        products[id] = multivariate_wide_round(w, exponents[i] + exponents[j] - 7 * (kMultivariateOrders + 1));
    }
}

// The PCA covariance on int8 tensor cores: the standardized values of a block of sampled rows (|z| <=
// sqrt(steps)) are rounded to m = rint(z 2^(63 - e)) and cut into 9 digits along the rows (digit u of gene g at
// plane u, row g, entry r). For a tile of genes b, one GEMM batched over the digit planes u of b gives the exact
// int32 sums of every digit pair over the rows of the block (at most 4,096 rows); the products of the block are
// 2^(2 e) times the sum over the orders (from the smallest up) of 2^(-7 (d + 2)), the same for (a, b) and (b, a), and
// the blocks are added in their order. The tiles change no value: the values depend neither on the ring, the tiles nor
// on the GPU.
__global__ void multivariate_int8_block_digits(const double* rows, int64_t count, int64_t rows_pad, int genes,
                                               int64_t genes_pad, int e, int8_t* out) {
    __shared__ int8_t tile[kMultivariateSlices][32][33];
    const int g0 = blockIdx.x * 32;
    const int64_t r0 = int64_t(blockIdx.y) * 32;
    for (int rr = threadIdx.y; rr < 32; rr += blockDim.y) {
        const int g = g0 + threadIdx.x;
        const int64_t r = r0 + rr;
        long long m = 0;
        if (g < genes && r < count) m = llrint(ldexp(rows[r * genes + g], 7 * kMultivariateSlices - e));
        const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m)
                                           : static_cast<unsigned long long>(m);
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u) {
            const int digit = int((a >> (7 * (kMultivariateSlices - 1 - u))) & 127ull);
            tile[u][threadIdx.x][rr] = static_cast<int8_t>(m < 0 ? -digit : digit);
        }
    }
    __syncthreads();
    for (int gg = threadIdx.y; gg < 32; gg += blockDim.y) {
        const int g = g0 + gg;
        const int64_t r = r0 + threadIdx.x;
        if (g >= genes_pad || r >= rows_pad) continue;
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u)
            out[(int64_t(u) * genes_pad + g) * rows_pad + r] = g < genes ? tile[u][gg][threadIdx.x] : int8_t(0);
    }
}

// covariance (a, b) += the products of one block for the genes b of a tile [b0, b0 + width): the int32 sums of the
// digit planes u of the tile at c + u (9 genes_pad width) (column-major, 9 genes_pad rows: digit s of gene a at
// s genes_pad + a; column b - b0), the order sums d = s + u exact in float64 (below 9 x 4,096 x 127^2), then
// 2^(2 e) times the sum over the orders from the smallest up, added to the covariance. The blocks are added in their
// order (one stream), each exactly the products of its rows rounded once.
__global__ void multivariate_int8_cov_add(const int32_t* c, int genes, int64_t genes_pad, int b0, int width,
                                          int width_pad, int e, double* covariance) {
    const int64_t rows_c = int64_t(kMultivariateSlices) * genes_pad;
    const int64_t plane = rows_c * width_pad;
    const int64_t size = int64_t(genes) * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int a = int(id % genes), column = int(id / genes);
        double total = 0.0;
        for (int d = kMultivariateOrders - 1; d >= 0; --d) {
            double order = 0.0;
            for (int u = d >= kMultivariateSlices ? d - kMultivariateSlices + 1 : 0; u <= d && u < kMultivariateSlices;
                 ++u)
                order += double(c[u * plane + int64_t(column) * rows_c + int64_t(d - u) * genes_pad + a]);
            total += ldexp(order, -7 * (d + 2));
        }
        covariance[int64_t(b0 + column) * genes + a] += ldexp(total, 2 * e);
    }
}

// ---- kernels of the default form (exact_form=False: binary32 PCA covariance blocks and regression products)
// binary32 copy of count x n doubles (row-major rows of `ld` values, the first n of each) as column-major n x rows_pad
// (column g at g rows_pad, zero beyond count); used for the PCA blocks (rows = sampled rows, columns = genes).
__global__ void multivariate_f32_block(const double* rows, int64_t count, int64_t rows_pad, int genes, float* out) {
    const int64_t size = int64_t(genes) * rows_pad;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int g = int(id / rows_pad);
        const int64_t r = id - int64_t(g) * rows_pad;
        out[id] = r < count ? float(rows[r * genes + g]) : 0.0f;
    }
}

// covariance (a, b0 + j) += the binary32 product sums c (column-major genes x width, leading dimension genes)
__global__ void multivariate_f32_cov_add(const float* c, int genes, int b0, int width, double* covariance) {
    const int64_t size = int64_t(genes) * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int a = int(id % genes), j = int(id / genes);
        covariance[int64_t(b0 + j) * genes + a] += double(c[id]);
    }
}

// binary32 columns [column0, column0 + columns) of the rows [first, first + count) of the launch (the columns of
// multivariate_int8_digits: c < q the design, then the current and the future targets) as column-major
// columns_pad x rows_pad (zero beyond count and columns)
__global__ void multivariate_f32_columns(const double* design, const double* normalized, float* out, int64_t first,
                                         int64_t count, int column0, int columns, int columns_pad, int64_t rows_pad,
                                         int q, int genes, int steps, int usable, int burn, int tau, int target_begin, int targets) {
    const int64_t size = int64_t(columns_pad) * rows_pad;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int j = int(id / rows_pad);
        const int64_t k = id - int64_t(j) * rows_pad;
        float v = 0.0f;
        if (j < columns && k < count) {
            const int64_t n = first + k;
            const int c = column0 + j;
            if (c < q) {
                v = float(design[n * q + c]);
            } else {
                const int64_t cell = n / usable;
                const int t = int(n - cell * usable);
                v = float(c < q + targets ? normalized[(cell * steps + burn + t) * genes + target_begin + (c - q)]
                                        : normalized[(cell * steps + burn + tau + t) * genes + target_begin + (c - q - targets)]);
            }
        }
        out[id] = v;
    }
}

// products (column column0 + j, design column i at (column0 + j) q + i) += the sum over the `blocks` binary32 products
// of the sub-blocks of rows (each column-major q_pad x width_pad, `plane` floats apart), added in binary64 in their order
__global__ void multivariate_f32_accumulate(const float* c, double* products, int q, int q_pad, int column0, int width,
                                            int blocks, int64_t plane) {
    const int64_t size = int64_t(q) * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int i = int(id % q), j = int(id / q);
        double total = 0.0;
        for (int b = 0; b < blocks; ++b) total += double(c[b * plane + int64_t(j) * q_pad + i]);
        products[int64_t(column0 + j) * q + i] += total;
    }
}

// Maximum rows accumulated in binary32 per regression product block before summing in binary64.
constexpr int64_t kMultivariateF32BlockRows = 512;

// Keep cuBLAS product shapes and the reduction order fixed on a given GPU model. Partition lagged rows
// from the start of the series into segments, then sum the float32 sub-block products in float64 in row
// order. The PCA covariance uses fixed blocks of sampled rows. Split wide inputs into equal column tiles
// to limit staging to about 128 MiB. Available memory and batch_cells may change how many whole segments
// run together, but must never change the tiles or split a segment.
constexpr int64_t kMultivariateF32Elements = int64_t(1) << 25;

// the floats of a binary32 tile (tests: the hook multivariate_gte_f32_elements sets a smaller canonical tile)
int64_t multivariate_f32_elements() {
    const char* value = tenex_hooks::get("multivariate_gte_f32_elements");
    if (value != nullptr && value[0] != '\0') return std::max<int64_t>(16, std::atoll(value));
    return kMultivariateF32Elements;
}

// The columns of a tile of the binary32 regression products (a multiple of 16): all columns (rounded up to 16) when
// their staging of `per_column` floats each fits in `elements`, else the columns split evenly into the fewest tiles of
// at most that staging.
int64_t multivariate_f32_tile(int64_t columns, int64_t per_column, int64_t elements) {
    const int64_t widest = std::max<int64_t>(16, elements / per_column / 16 * 16);
    if (multivariate_round16(columns) <= widest) return multivariate_round16(columns);
    const int64_t tiles = (columns + widest - 1) / widest;
    return multivariate_round16((columns + tiles - 1) / tiles);
}

// The genes of a tile of the binary32 PCA covariance of a block: all genes when genes x genes floats fit in
// `elements`, else the genes split evenly into the fewest tiles of at most that many floats.
int64_t multivariate_f32_pca_tile(int64_t genes, int64_t elements) {
    const int64_t widest = std::max<int64_t>(1, elements / genes);
    if (genes <= widest) return genes;
    const int64_t tiles = (genes + widest - 1) / widest;
    return (genes + tiles - 1) / tiles;
}

// Auxiliary device helper kernels retained for binary module layout consistency.
__device__ __forceinline__ uint64_t multivariate_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
constexpr uint64_t kSketchSeed = 1ull;     // (the stream of the sketch; the kernel is loaded, never launched)
__global__ void multivariate_sketch(double* q, int64_t size) {
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x)
        q[id] = double(int64_t(multivariate_mix(uint64_t(id) + kSketchSeed) >> 11)) * 0x1p-53 - 0.5;
}
// y (genes x r, column-major) = c q (c symmetric, column-major)
__global__ void multivariate_symm_times(const double* c, const double* q, double* y, int genes, int r) {
    const int64_t size = int64_t(genes) * r;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int g = int(id % genes), j = int(id / genes);
        const double* row = c + int64_t(g) * genes;          // (symmetric: column g is row g)
        const double* col = q + int64_t(j) * genes;
        double acc = 0.0;
        for (int h = 0; h < genes; ++h) acc += row[h] * col[h];
        y[id] = acc;
    }
}
// modified Gram-Schmidt of the r columns of y (genes each), twice, in one block of kThreads threads
__global__ void multivariate_orthonormalize(double* y, int genes, int r) {
    __shared__ double partial[kThreads];
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < r; ++j) {
            double* cj = y + int64_t(j) * genes;
            for (int i = 0; i < j; ++i) {
                const double* ci = y + int64_t(i) * genes;
                double local = 0.0;
                for (int g = threadIdx.x; g < genes; g += blockDim.x) local += ci[g] * cj[g];
                const double dot = block_sum(local, partial);
                for (int g = threadIdx.x; g < genes; g += blockDim.x) cj[g] -= dot * ci[g];
                __syncthreads();
            }
            double local = 0.0;
            for (int g = threadIdx.x; g < genes; g += blockDim.x) local += cj[g] * cj[g];
            const double norm = sqrt(block_sum(local, partial));
            for (int g = threadIdx.x; g < genes; g += blockDim.x) cj[g] = norm > 0.0 ? cj[g] / norm : 0.0;
            __syncthreads();
        }
    }
}
// b (r x r) = q^T y, one block for each entry
__global__ void multivariate_small_gram(const double* q, const double* y, double* b, int genes, int r) {
    __shared__ double partial[kThreads];
    const int i = blockIdx.x % r, j = blockIdx.x / r;
    double local = 0.0;
    for (int g = threadIdx.x; g < genes; g += blockDim.x) local += q[int64_t(i) * genes + g] * y[int64_t(j) * genes + g];
    const double total = block_sum(local, partial);
    if (threadIdx.x == 0) b[int64_t(j) * r + i] = total;
}
// b = (b + b^T) / 2
__global__ void multivariate_symmetrize(double* b, int r) {
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < r * r; id += gridDim.x * blockDim.x) {
        const int i = id % r, j = id / r;
        if (i < j) {
            const double v = 0.5 * (b[int64_t(j) * r + i] + b[int64_t(i) * r + j]);
            b[int64_t(j) * r + i] = v;
            b[int64_t(i) * r + j] = v;
        }
    }
}
// axes (vector t at t genes) = q w (w: vector t at t r)
__global__ void multivariate_ritz_axes(const double* q, const double* w, double* axes, int genes, int r, int count) {
    const int64_t size = int64_t(genes) * count;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int g = int(id % genes), t = int(id / genes);
        double acc = 0.0;
        for (int j = 0; j < r; ++j) acc += q[int64_t(j) * genes + g] * w[int64_t(t) * r + j];
        axes[id] = acc;
    }
}

// The column sums of the PCA. The sampled rows are gathered block by block (kPcaBlockRows rows) into a ring of `slots`
// blocks; the sums of a block are one sum over its rows in their order, and the totals add the blocks in their order.
__global__ void multivariate_sum_blocks(const double* gathered, double* partial_sums, int64_t pca_rows,
                                        int64_t block_rows, int64_t first_block, int slots, int genes) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= genes) return;
    const int64_t block = first_block + blockIdx.y;
    const int slot = int(block % slots);
    const int64_t r0 = block * block_rows;
    const int64_t r1 = r0 + block_rows < pca_rows ? r0 + block_rows : pca_rows;
    const double* y = gathered + int64_t(slot) * block_rows * genes;
    double sum = 0.0;
    for (int64_t r = r0; r < r1; ++r) sum += y[(r - r0) * genes + gene];
    partial_sums[int64_t(slot) * genes + gene] = sum;
}

// total += the partials of blocks first .. first + count - 1 (ring slot block % slots), in the order of the blocks.
__global__ void multivariate_add_ring(const double* partial, double* total, int64_t first, int count, int slots,
                                      int64_t size) {
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += int64_t(gridDim.x) * blockDim.x) {
        double sum = total[e];
        for (int z = 0; z < count; ++z) sum += partial[((first + z) % slots) * size + e];
        total[e] = sum;
    }
}

// A stream of the call that does not synchronize with the legacy default stream.
struct MultivariateStream {
    cudaStream_t stream = nullptr;
    explicit MultivariateStream(int priority) {
        GTE_CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority));
    }
    ~MultivariateStream() {
        if (stream) (void)cudaStreamDestroy(stream);
    }
    MultivariateStream(const MultivariateStream&) = delete;
    MultivariateStream& operator=(const MultivariateStream&) = delete;
};

// On leaving a scope (also by an exception), the main stream waits for the work of the other streams of the call, so
// that the buffers of the scope, which the main stream frees, are not freed while another stream still reads them.
struct MultivariateJoin {
    cudaStream_t main;
    std::vector<cudaStream_t> others;
    ~MultivariateJoin() {
        for (auto other : others) {
            cudaEvent_t event = nullptr;
            if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) continue;
            if (cudaEventRecord(event, other) == cudaSuccess) (void)cudaStreamWaitEvent(main, event, 0);
            (void)cudaEventDestroy(event);
        }
    }
};

// Returns te, the partial correlation, the optional deconvolution and the plan: the cells of one upload and
// normalization launch of the PCA (0 without PCs), the cells of one group of the regression, the device memory of the
// smallest plan, the device memory that the call counted on, whether the normalized series of all cells stay on the
// device from the PCA to the regression (1, else 0) and the number of regression launches in flight (1 or 2).
// The state of the attempts of one call: the device memory that the plan of the attempt counted on (0 before the plan
// is made), and before that the memory known to be needed, the free memory and the memory of the setup.
struct MgteAttempts {
    size_t planned = 0;
    size_t smallest = 0;
    size_t needed = 0;
    size_t available = 0;
    size_t setup = 0;                        // the setup the attempt measured (setup_measured), else 0
    size_t setup_image = 0;                  // the first cuBLAS use under EAGER within `setup` (0: none)
    bool setup_measured = false;
    size_t cached = 0;                       // the segment of the scratch of the first product
    bool warm = false;                       // the state of the device when the attempt started
    bool untouched = false;                  // and whether no allocation of the process was on it then
    size_t image = 0;                        // and the code of cuBLAS that a new handle loads (eager loading)
    bool handle_failed = false;              // cublasCreate found no device memory for a new handle
    std::optional<MultivariateBlas> blas;    // the handle of the call, the same in all its attempts
};

// One attempt of multivariate with at most `limit` bytes of device memory for its buffers (see multivariate).
// A fit that the binary32 products of the default form cannot resolve: the call computes its products again in the
// exact form.
struct MultivariateExactProducts {};

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::vector<int64_t>> multivariate_attempt(
        const torch::Tensor& counts, const std::vector<int>& sources, int tau, int burn, double half_life,
        int n_pc, const torch::Tensor& sample_rows_tensor, bool nd, bool output_float64, bool gemm_float32,
        int device_index, int batch_cells, float nd_scale, size_t limit, int64_t restarts, MgteAttempts& attempts,
        int target_begin, int target_end) {
    // (the default form: binary32 regression products on the float64 path, unless this call computes them in the exact
    // form)
    const bool prod32_call = !gemm_float32 && !g_multivariate_exact_products;
    // The sorted rows of the PCA sample: a CPU int64 vector (no copy of it is made on the host).
    TORCH_CHECK(sample_rows_tensor.device().is_cpu() && sample_rows_tensor.scalar_type() == torch::kInt64 &&
                    sample_rows_tensor.dim() == 1 && sample_rows_tensor.is_contiguous(),
                "PCA sample rows must be a contiguous CPU int64 vector");
    const c10::ArrayRef<int64_t> sample_rows(sample_rows_tensor.data_ptr<int64_t>(), sample_rows_tensor.numel());
    TORCH_CHECK(counts.dim() == 3 && counts.is_contiguous() && (counts.device().is_cpu() || counts.is_cuda()),
                "counts must be a contiguous cells x time x genes CPU or CUDA tensor");
    TORCH_CHECK(!counts.is_cuda() || counts.get_device() == device_index, "counts must be on the requested CUDA device");
    TORCH_CHECK(counts.size(0) > 0 && counts.size(0) <= INT32_MAX && counts.size(1) <= INT32_MAX &&
                    counts.size(2) > 0 && counts.size(2) <= INT32_MAX / 3, "invalid count series dimensions");
    const int cells = counts.size(0), steps = counts.size(1), genes = counts.size(2);
    if (target_end == -1) target_end = genes;
    TORCH_CHECK_VALUE(target_begin >= 0 && target_begin < target_end && target_end <= genes,
                      "invalid target range");
    const int targets = target_end - target_begin;
    TORCH_CHECK_VALUE(!nd || targets == genes, "deconvolution requires all targets");
    TORCH_CHECK(tau > 0 && tau < steps && burn >= 0 && burn < steps - tau,
                "tau and burn_in must leave at least one valid lagged row in each cell");
    TORCH_CHECK(!sources.empty() && n_pc >= 0 && n_pc <= genes && int64_t(sources.size()) + n_pc + 1 <= INT32_MAX / 4,
                "invalid number of TFs or principal components");
    const int k = sources.size(), q = k + n_pc, usable = steps - tau - burn;
    const int64_t observations = int64_t(cells) * usable;
    TORCH_CHECK(observations > q + 1, "too few lagged rows for the requested predictors");
    TORCH_CHECK_VALUE(std::isfinite(half_life) && half_life >= 0.0, "half_life must be finite and nonnegative");
    TORCH_CHECK(nd_scale > 0.0f && nd_scale < 1.0f, "nd_scale must be strictly between 0 and 1");
    TORCH_CHECK(batch_cells >= 0, "batch_cells must be nonnegative");
    // The kernels index the rows of one launch in int32.
    const int64_t launch_cells = (int64_t(INT32_MAX) - 64) / steps;
    TORCH_CHECK_VALUE(launch_cells >= 1, "one cell of ", steps, " time points exceeds the rows of a CUDA launch");
    std::vector<int> source_of_gene(genes, -1);
    for (int i = 0; i < k; ++i) {
        const int64_t gene = sources[i];
        TORCH_CHECK(gene >= 0 && gene < genes && source_of_gene[gene] < 0,
                    "sources must be distinct valid gene indices");
        source_of_gene[gene] = i;
    }
    if (n_pc > 0) {
        TORCH_CHECK(sample_rows.size() > size_t(n_pc) && sample_rows.size() <= INT32_MAX &&
                        sample_rows.front() >= 0 && sample_rows.back() < int64_t(cells) * steps &&
                        std::is_sorted(sample_rows.begin(), sample_rows.end()) &&
                        std::adjacent_find(sample_rows.begin(), sample_rows.end()) == sample_rows.end(),
                    "PCA sample rows must be distinct, sorted and in range, with more rows than components");
    } else {
        TORCH_CHECK(sample_rows.empty(), "PCA sample rows require at least one component");
    }
    const auto device = c10::Device(c10::kCUDA, c10::DeviceIndex(device_index));
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    const auto options = torch::TensorOptions().device(device).dtype(output_float64 ? torch::kFloat64 : torch::kFloat32);

    // The plan. Every buffer counts the segment that the caching allocator of PyTorch takes for it when no cached
    // block holds it (multivariate_segment: 2 MiB up to 1 MiB, 20 MiB below 10 MiB, else its size in whole 2 MiB
    // pages), so a stage takes at most what its plan counts. A stage holds the outputs and the index tables of the
    // call (common) and the buffers listed for it below.
    auto seg = [](size_t bytes) -> size_t { return bytes ? multivariate_segment(bytes) : 0; };
    const size_t d = sizeof(double);
    const size_t upload = counts.is_cuda() ? 0 : size_t(counts.element_size());
    const size_t cell_series = size_t(steps) * genes;
    const size_t gram_size = size_t(q) * q, cross_size = 2 * size_t(targets) * q;
    const size_t common = 2 * seg(size_t(k) * targets * (output_float64 ? 8 : 4)) +
                          (nd ? seg(size_t(k) * genes * sizeof(float)) : 0) + seg(size_t(k) * sizeof(int)) +
                          seg(size_t(genes) * sizeof(int)) + seg(sizeof(int)) +
                          seg(size_t(kMultivariateLogTable) * d) + (gemm_float32 || prod32_call ? seg(sizeof(int)) : 0);
    const int64_t pca_rows = n_pc > 0 ? int64_t(sample_rows.size()) : 0;
    const int64_t pca_block = n_pc > 0 ? std::min<int64_t>(kPcaBlockRows, pca_rows) : 0;
    const int64_t pca_blocks = n_pc > 0 ? (pca_rows + pca_block - 1) / pca_block : 0;
    const size_t axes_bytes = seg(size_t(n_pc) * genes * d) + seg(size_t(n_pc) * d);
    // the symmetric eigensolver of an n x n matrix with `count` eigenvectors (multivariate_symmetric_eigen)
    auto eigen_bytes = [&](int64_t n, int64_t count) -> size_t {
        return 7 * seg(size_t(std::max<int64_t>(n, 1)) * d) + seg(size_t(5 + kEigenScaleBlocks) * d) +
               (count > 0 ? seg(size_t(count) * n * d) + seg(size_t(count) * 5 * n * d) : 0);
    };
    const int64_t genes_pad16 = multivariate_round16(genes);
    const int64_t block_pad = multivariate_round16(std::max<int64_t>(pca_block, 1));
    // the int32 sums of one gene of a tile of the int8 covariance
    const size_t covariance_column = size_t(kMultivariateSlices) * kMultivariateSlices * genes_pad16 * sizeof(int32_t);
    // the ring of gathered blocks of the PCA (the block being gathered and the one before it, or one) and the genes of
    // a tile of its int8 covariance (a multiple of 16)
    int64_t ring_slots = 1, covariance_tile = 16;
    // the default form: the binary32 PCA covariance of a block in canonical tiles of genes (multivariate_f32_pca_tile)
    const bool cov32_call = !g_multivariate_exact_products;
    const int64_t f32_elements = multivariate_f32_elements();
    const int64_t pca_tile32 = multivariate_f32_pca_tile(genes, f32_elements);
    // PCA: the covariance, its sums and eigenvalues, the rows of the sample, the ring and its sums, the digits of a
    // block and the int32 sums of a tile (the default form: the binary32 rows of a block and the binary32 sums of a
    // tile), the eigensolver and the axes
    auto pca_bytes = [&]() -> size_t {
        if (n_pc == 0) return 0;
        return seg(size_t(genes) * genes * d) + 2 * seg(size_t(genes) * d) + seg(size_t(pca_rows) * sizeof(int64_t)) +
               seg(size_t(ring_slots) * pca_block * genes * d) + seg(size_t(ring_slots) * genes * d) +
               (cov32_call ? seg(size_t(genes) * block_pad * sizeof(float)) +
                             seg(size_t(genes) * pca_tile32 * sizeof(float))
                           : seg(size_t(kMultivariateSlices) * genes_pad16 * block_pad) +
                             seg(size_t(covariance_tile) * covariance_column)) +
               eigen_bytes(genes, n_pc) + axes_bytes;
    };
    const size_t series_cell = cell_series * d, raw_cell = cell_series * upload;
    const size_t activity_cell = half_life > 0.0 ? size_t(steps) * k * d : 0;
    // the normalized and filtered series of all cells, when they stay on the device
    const size_t resident_bytes = seg(size_t(cells) * series_cell) + seg(size_t(cells) * activity_cell);
    // an upload launch of the PCA: the uploaded counts and, without resident series, the normalized series
    auto launch_bytes = [&](int64_t n, int slots, bool resident) {
        return size_t(slots) * (seg(size_t(n) * raw_cell) + (resident ? 0 : seg(size_t(n) * series_cell)));
    };
    // the regression: the products and target moments and the digits of the axes for the PC projection on int8
    // tensor cores (held through it)
    const int p_pad = int((n_pc + 7) / 8 * 8);
    const size_t regression_fixed = seg((gram_size + cross_size) * d) + seg(3 * size_t(genes) * d) +
                                    (n_pc > 0 ? seg(size_t(kMultivariateSlices) * p_pad * multivariate_round16(genes))
                                              : 0);
    // a launch of the regression (whole chunks): the design of its rows, the products and moments of its chunks, and
    // without resident series the normalized, filtered and uploaded cells of each launch in flight
    const int64_t chunk_rows = multivariate_chunk_cells(usable) * usable;
    const int64_t total_rows = int64_t(cells) * usable;
    const size_t columns = size_t(q) + 2 * size_t(targets);
    // the chunks that n cells of a launch touch at most
    auto launch_chunks_of = [&](int64_t n) { return (n * usable + chunk_rows - 1) / chunk_rows + 1; };
    // FP64 products on int8 tensor cores (exact integer sums): the 192-bit integer of each pair of a design and a
    // column (three words) and the scales, which do not split; for a segment of rows and a tile of columns the digits
    // of the design and of the columns of the tile and the int32 sums of one GEMM (a segment of at least 16 rows, a
    // tile of at least 16 columns; the plan below sets both)
    const bool int8_products = !gemm_float32;
    const int64_t q_pad = multivariate_round16(q), columns_pad = multivariate_round16(int64_t(q) + 2 * genes);
    int64_t segment_rows = 16, column_tile = 16;
    // The canonical blocks of the binary32 products of the default form (prod32_call, kMultivariateF32Elements):
    // segments of kMultivariateSegmentRows lagged rows of the call, the sub-blocks of a segment (the planes of its
    // sums), the columns of a tile, and the cells that one segment touches at most, the smallest launch of the
    // regression (a launch holds whole segments; 1 cell on the other paths).
    const int64_t f32_segment_rows = std::min<int64_t>(kMultivariateSegmentRows, multivariate_round16(total_rows));
    const int64_t f32_planes = (f32_segment_rows + kMultivariateF32BlockRows - 1) / kMultivariateF32BlockRows;
    const int64_t f32_tile = multivariate_f32_tile(int64_t(columns), f32_segment_rows + f32_planes * q_pad,
                                                   f32_elements);
    const int64_t f32_segments = (total_rows + kMultivariateSegmentRows - 1) / kMultivariateSegmentRows;
    const int64_t least_group = prod32_call
        ? std::min<int64_t>(cells, (kMultivariateSegmentRows - 1 + usable - 1) / usable + 1) : 1;
    TORCH_CHECK_VALUE(least_group <= launch_cells, "one segment of ", kMultivariateSegmentRows, " lagged rows spans ",
                      least_group, " cells of ", steps, " time points, more than the rows of a CUDA launch; "
                      "exact_form=True launches whole cells one at a time");
    auto group_bytes = [&](int64_t n, int slots, bool resident) {
        size_t bytes = seg(size_t(n) * usable * q * d) +
                       (int8_products ? 0 : seg(size_t(launch_chunks_of(n)) * columns * q * d)) +
                       seg(size_t(launch_chunks_of(n)) * 3 * genes * d) +
                       (int8_products ? 0 : seg(2 * columns * q * d)) + seg(6 * size_t(genes) * d);
        if (int8_products && prod32_call)
            // the binary32 design and columns of one segment of a tile and the sums of its sub-blocks
            bytes += seg(size_t(q_pad) * f32_segment_rows * sizeof(float)) +
                     seg(size_t(f32_tile) * f32_segment_rows * sizeof(float)) +
                     seg(size_t(f32_planes) * q_pad * f32_tile * sizeof(float));
        else if (int8_products)
            bytes += seg(size_t(kMultivariateSlices) * q_pad * segment_rows) +
                     seg(size_t(kMultivariateSlices) * column_tile * segment_rows) +
                     seg(size_t(kMultivariateSlices) * kMultivariateSlices * q_pad * column_tile * sizeof(int32_t)) +
                     seg(3 * size_t(q) * columns * sizeof(unsigned long long)) + seg(columns * sizeof(int));
        if (!resident)
            bytes += size_t(slots) * (seg(size_t(n) * series_cell) + seg(size_t(n) * activity_cell) +
                                      seg(size_t(n) * raw_cell));
        return bytes;
    };
    // the deconvolution: the scores and the solution, the system, its largest eigenvalue, the pivots, the eigensolver
    const size_t deconvolution = nd ? 2 * seg(size_t(k) * genes * d) + seg(size_t(k) * k * d) + seg(d) +
                                      seg(size_t(k) * sizeof(int)) + eigen_bytes(k, 0) : 0;
    // the scores: the products and moments (held), and the workspace and flags of a batch of targets
    const int score_p = q + 1;
    const size_t scores_fixed = seg((gram_size + cross_size) * d) + seg(3 * size_t(genes) * d);
    auto score_batch_bytes = [&](int64_t batch) {
        return seg(size_t(batch) * multivariate_score_doubles(score_p, k) * d) +
               seg(size_t(batch) * 2 * score_p * sizeof(int));
    };
    int64_t score_batch = 1;                 // the targets of a batch of the scores (set by the plan)
    auto need = [&](bool resident, int64_t launch, int launch_slots, int64_t group, int group_slots) {
        const size_t series = resident ? resident_bytes : 0;
        const size_t pca = n_pc > 0 ? series + pca_bytes() + launch_bytes(launch, launch_slots, resident) : 0;
        const size_t regression = series + axes_bytes + regression_fixed + group_bytes(group, group_slots, resident);
        return common + std::max({pca, regression, deconvolution, scores_fixed + score_batch_bytes(score_batch)});
    };
    // Cells of an upload launch of the PCA: batch_cells, else a sixteenth of the cells, so that the upload and the
    // covariance of different launches overlap. Cells of a regression launch: batch_cells, else all. Fewer when the
    // device memory does not hold them; a launch touches 65,535 chunks at most.
    int multiprocessors = 0, threads_per_multiprocessor = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device_index));
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&threads_per_multiprocessor, cudaDevAttrMaxThreadsPerMultiProcessor,
                                          device_index));
    const int64_t resident_threads = int64_t(multiprocessors) * threads_per_multiprocessor;
    const int64_t granule = std::min<int64_t>({cells, launch_cells, batch_cells > 0 ? int64_t(batch_cells)
        : std::max<int64_t>((int64_t(cells) + 15) / 16, (resident_threads + genes - 1) / genes)});
    int64_t regression_granule = std::min<int64_t>({cells, launch_cells, batch_cells > 0 ? int64_t(batch_cells)
                                                                                         : int64_t(cells)});
    while (regression_granule > 1 && launch_chunks_of(regression_granule) > 65535) regression_granule /= 2;
    // (a regression launch of the default form holds the cells of one segment at least)
    regression_granule = std::max(regression_granule, least_group);
    // the smallest plan: one cell for each launch of the PCA, one chunk for each regression launch (the cells of one
    // segment of the binary32 products in the default form), one launch in flight, one block of the PCA ring and a
    // tile of 16 genes, with or without resident series
    const size_t smallest = n_pc > 0 ? std::min(need(false, 1, 1, least_group, 1), need(true, 1, 1, least_group, 1))
                                     : need(false, 1, 1, least_group, 1);
    // the rows of an int8 segment that the plan seeks: kMultivariateSegmentRows, or the rows of a launch of all cells
    const int64_t target_rows = std::clamp<int64_t>(multivariate_round16(regression_granule * usable), 16,
                                                    kMultivariateSegmentRows);
    segment_rows = target_rows;
    column_tile = columns_pad;
    ring_slots = std::min<int64_t>(2, std::max<int64_t>(pca_blocks, 1));
    covariance_tile = genes_pad16;
    const size_t largest = need(n_pc > 0, granule, 2, regression_granule, 2);
    segment_rows = column_tile = 16;
    ring_slots = 1;
    covariance_tile = 16;
    // The setup of the call takes device memory before the plan reads the free memory: its cuBLAS handle (a new one
    // takes the default workspace of cuBLAS), the modules of its kernels and the first product. The plan counts it
    // (setup_bytes: the handle and the modules as this call took them, the scratch by its segment), so smallest_bytes
    // is the free memory that a call needs when it starts; a device without room for the setup itself refuses with
    // that need (multivariate_setup_known stands in for the setup it could not measure). The blocks that the PyTorch
    // cache holds do not change the setup, and the plan takes them back when it needs them (multivariate_device_bytes).
    attempts.needed = smallest;
    attempts.cached = multivariate_segment(kMultivariateFirstProductBytes);
    attempts.warm = multivariate_setup_warm(device_index, 0, true);
    size_t free_before = 0, total_bytes = 0;
    GTE_CUDA_CHECK(cudaMemGetInfo(&free_before, &total_bytes));
    const size_t reserved_before = multivariate_reserved_bytes(device_index);
    const bool untouched = multivariate_first_allocation(device_index);    // multivariate_setup_bound
    attempts.untouched = untouched;
    const unsigned blas_products = multivariate_blas_products(gemm_float32, n_pc, g_multivariate_exact_products);
    attempts.image = multivariate_eager_need(device_index, blas_products);
    attempts.available = multivariate_free_at_start(free_before);
    attempts.handle_failed = false;
    // a device without room for the parts that do not split refuses before the setup: a failed cublasCreate keeps
    // driver memory of its own
    TORCH_CHECK_WITH(OutOfMemoryError, multivariate_device_bytes(device_index, smallest, 0) >= smallest, "the device "
                     "has less free memory than the ", smallest, " bytes of the parts that do not split");
    // the handle and the setup of the call: those of its first attempt in every later one, which takes nothing more from
    // the driver (a restart comes from other processes that take memory, and a new handle or a new measurement of the
    // free memory while they allocate would count their memory as the setup of the call)
    const bool handle_here = !attempts.blas.has_value();    // this attempt makes the handle (in its setup window)
    if (handle_here) attempts.blas.emplace(device_index, stream, blas_products, &attempts.handle_failed);
    MultivariateBlas& blas = *attempts.blas;
    const size_t local_bytes = multivariate_local_bytes(
        device_index, multivariate_load_kernels(counts.scalar_type(), options.dtype().toScalarType(), gemm_float32));
    if (!attempts.setup_measured) {
        multivariate_blas_first_products(blas.handle, stream);
        const size_t image = handle_here && blas.made() ? attempts.image : 0;
        attempts.setup = multivariate_setup_bytes(
            device_index, 0, handle_here ? 0 : blas.made_bytes(),
            multivariate_setup_bound(device_index, 0, handle_here && blas.made(), untouched, image), free_before,
            reserved_before, attempts.cached, attempts.warm, image);
        attempts.setup_image = std::min(image, attempts.setup);
        attempts.setup_measured = true;
    }
    const size_t setup_bytes = attempts.setup;
    const std::string setup_image = attempts.setup_image == 0 ? std::string() :
        ", with the first cuBLAS use under EAGER (" + std::to_string(attempts.setup_image) + " bytes: the code of "
        "cuBLAS that the first handle of the process loaded under CUDA_MODULE_LOADING=EAGER, counted again when a call "
        "outside the package loaded it)";
    const size_t capacity = std::min(multivariate_device_bytes(
        device_index, std::max(largest, common + scores_fixed + score_batch_bytes(genes)), local_bytes, setup_bytes),
        limit);
    TORCH_CHECK_VALUE(smallest <= capacity, "multivariate Gaussian TE needs ", smallest + setup_bytes, " bytes of device "
                      "memory for the parts that do not split (the outputs, ", least_group > 1 ? "the " +
                      std::to_string(least_group) + " cells of one segment of " +
                      std::to_string(kMultivariateSegmentRows) + " lagged rows with one tile of its binary32 products" :
                      std::string("one cell of a launch"), ", the cross products of the ", q, " design columns with the ", columns, " design and target columns", int8_products ?
                      " and their exact integer sums" : "", n_pc > 0 ? ", the PCA covariance of all genes and its "
                      "eigenproblem" : "", nd ? ", the deconvolution" : "", ", the cuBLAS handle and the first "
                      "product", setup_image, "), but ", capacity + setup_bytes, " bytes are available on cuda:", device_index,
                      least_group > 1 ? "; exact_form=True needs one cell of a launch instead of the cells of a segment"
                                      : "");
    const bool resident = n_pc > 0 && need(true, 1, 1, least_group, 1) <= capacity;
    // the most units from low up to high for which fits(units) holds (fits(low) holds)
    auto most_from = [&](int64_t low, int64_t high, auto fits) {
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(mid)) low = mid;
            else high = mid - 1;
        }
        return low;
    };
    auto most = [&](int64_t high, auto fits) { return most_from(1, high, fits); };   // (fits(1) holds)
    const int launch_slots = need(resident, 1, 2, least_group, 1) <= capacity ? 2 : 1;
    int group_slots = need(resident, 1, 1, least_group, 2) <= capacity ? 2 : 1;
    const int64_t pca_cells = n_pc > 0 ? most(granule, [&](int64_t n) {
        return need(resident, n, launch_slots, least_group, 1) <= capacity; }) : 0;
    // two blocks of the PCA ring when they fit, then the widest tile of the int8 covariance that fits
    if (n_pc > 0) {
        ring_slots = std::min<int64_t>(2, pca_blocks);
        if (need(resident, pca_cells, launch_slots, least_group, 1) > capacity) ring_slots = 1;
        covariance_tile = 16 * most(genes_pad16 / 16, [&](int64_t units) {
            covariance_tile = 16 * units;
            const bool fits = need(resident, pca_cells, launch_slots, least_group, 1) <= capacity;
            covariance_tile = 16;
            return fits; });
    }
    // The cells of a regression launch, the rows of an int8 segment and the columns of a tile of its products within
    // `limit` for bytes(cells) (with segment_rows and column_tile set; bytes(1) at the smallest segment and tile within
    // it): the segment of target_rows (for at most max_cells) with the widest tile of columns that fits for the cells
    // of one segment, else the most rows (a multiple of 16) with a tile of 16 columns; then the most cells, and a tile
    // of the columns split evenly. The integer sums are exact, so the plan changes no value. Returns the cells. The
    // binary32 products of the default form keep their canonical segments and tiles (group_bytes counts them): only
    // the cells of a launch follow from `limit`, from those of one segment (bytes(least_group) within it) up.
    auto plan_regression = [&](auto&& bytes, size_t limit, int64_t max_cells) -> int64_t {
        segment_rows = column_tile = 16;
        if (prod32_call)
            return most_from(least_group, max_cells, [&](int64_t n) { return bytes(n) <= limit; });
        if (!int8_products) return most(max_cells, [&](int64_t n) { return bytes(n) <= limit; });
        const int64_t wanted_rows = std::clamp<int64_t>(multivariate_round16(max_cells * usable), 16, target_rows);
        auto cells_of = [&](int64_t rows) { return std::clamp<int64_t>((rows + usable - 1) / usable, 1, max_cells); };
        auto fits = [&](int64_t rows, int64_t tile) {
            segment_rows = rows;
            column_tile = tile;
            return bytes(cells_of(rows)) <= limit;
        };
        if (fits(wanted_rows, 16)) {
            const int64_t units = most(columns_pad / 16, [&](int64_t u) { return fits(wanted_rows, 16 * u); });
            const int64_t tiles = (columns_pad + 16 * units - 1) / (16 * units);
            segment_rows = wanted_rows;
            column_tile = multivariate_round16((int64_t(columns) + tiles - 1) / tiles);
        } else {
            const int64_t units = most(wanted_rows / 16, [&](int64_t u) { return fits(16 * u, 16); });
            segment_rows = fits(16 * units, 16) ? 16 * units : 16;
            column_tile = 16;
        }
        const int64_t n = most(max_cells, [&](int64_t cells) { return bytes(cells) <= limit; });
        segment_rows = std::clamp<int64_t>(std::min<int64_t>(segment_rows, multivariate_round16(n * usable)), 16,
                                           kMultivariateSegmentRows);
        return n;
    };
    int64_t group_cells = plan_regression([&](int64_t n) { return need(resident, 1, 1, n, group_slots); }, capacity,
                                          regression_granule);
    // the targets of a batch of the scores: the most whose workspace fits within the plan
    score_batch = most(targets, [&](int64_t b) {
        score_batch = b;
        const bool fits = need(resident, pca_cells, launch_slots, group_cells, group_slots) <= capacity;
        score_batch = 1;
        return fits; });
    // what the plan counts on, the peak of its stages (a restart after a failure plans below it)
    attempts.planned = need(resident, pca_cells, launch_slots, group_cells, group_slots);
    attempts.smallest = smallest;

    auto correlation = torch::empty({k, targets}, options);
    auto te = torch::empty({k, targets}, options);
    std::optional<torch::Tensor> deconvolved;
    if (nd) deconvolved = torch::empty({k, genes}, options.dtype(torch::kFloat32));
    MultivariateBuffer<int> sources_d(stream, k), source_of_gene_d(stream, genes), invalid(stream, 1);
    GTE_CUDA_CHECK(cudaMemcpyAsync(sources_d.data, sources.data(), k * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    GTE_CUDA_CHECK(cudaMemcpyAsync(source_of_gene_d.data, source_of_gene.data(), genes * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    GTE_CUDA_CHECK(cudaMemsetAsync(invalid.data, 0, sizeof(int), stream));
    // (the exp of the package, the same bits on every host, as the activity of TNX-mHTE)
    const double decay = half_life > 0.0 ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
    MultivariateBuffer<double> log_table(stream, kMultivariateLogTable);
    multivariate_log_table<<<multivariate_grid(kMultivariateLogTable), kThreads, 0, stream>>>(log_table.data);
    GTE_CUDA_CHECK(cudaGetLastError());

    // uploads on their own stream, everything else in the order of the main stream
    int least_priority = 0, greatest_priority = 0;
    GTE_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
    MultivariateStream copy_stream(least_priority);
    const cudaStream_t copier = copy_stream.stream;
    std::vector<cudaStream_t> others{copier};

    const int64_t cell_bytes = int64_t(cell_series) * counts.element_size();
    const unsigned char* const input_bytes = static_cast<const unsigned char*>(counts.data_ptr());
    std::optional<MultivariateUploader> uploader;
    if (!counts.is_cuda()) uploader.emplace(size_t(cells) * size_t(cell_bytes));
    // Normalize `length` cells from their counts on `on`: the standardized log1p series of every gene, and with
    // `activity` that of the filtered counts of the sources. Each series is one thread of its own.
    auto normalize = [&](const unsigned char* input_cells, int length, double* normalized, double* activity,
                         cudaStream_t on) {
        AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, counts.scalar_type(),
                                  "multivariate Gaussian TE counts", [&] {
            const scalar_t* input = reinterpret_cast<const scalar_t*>(input_cells);
            // a tile of genes of one cell in shared memory when 4 or more genes fit in the 48 KiB of a launch with
            // the static shared memory of the kernel, else one thread for each series
            cudaFuncAttributes tile_attributes;
            GTE_CUDA_CHECK(cudaFuncGetAttributes(&tile_attributes,
                                                 reinterpret_cast<const void*>(multivariate_normalize_tile<scalar_t>)));
            const size_t tile_room = (size_t(48) << 10) - tile_attributes.sharedSizeBytes;
            int tile = 32;
            while (tile >= 4 && size_t(steps) * tile * sizeof(double) > tile_room) tile /= 2;
            if (tile >= 4) {
                tile = std::min(tile, genes);
                multivariate_normalize_tile<<<dim3(unsigned((genes + tile - 1) / tile),
                                                   unsigned(std::min(length, 65535))), kThreads,
                                              size_t(steps) * tile * sizeof(double), on>>>(
                    input, normalized, length, steps, genes, tile, invalid.data, log_table.data,
                    !g_multivariate_exact_products);
            } else {
                multivariate_normalize<<<multivariate_grid(int64_t(length) * genes), kThreads, 0, on>>>(
                    input, normalized, length, steps, genes, genes, nullptr, 0.0, invalid.data, log_table.data);
            }
            if (activity)
                multivariate_normalize<<<multivariate_grid(int64_t(length) * k), kThreads, 0, on>>>(
                    input, activity, length, steps, genes, k, sources_d.data, decay, invalid.data, log_table.data);
            GTE_CUDA_CHECK(cudaGetLastError());
        });
    };

    // PCA: the covariance of the sampled rows, block by block of kPcaBlockRows rows in their order, as the cells are
    // uploaded and normalized launch by launch (the uploads on their own stream, through the pinned buffers). With
    // resident series every cell is normalized into the series kept for the regression; otherwise only launches with
    // sampled rows are, into launch buffers. The n_pc leading axes are kept and the covariance is released.
    MultivariateBuffer<double> axes(stream), pc_offset(stream);
    MultivariateBuffer<double> resident_series(stream), resident_activity(stream);
    const double one = 1.0, zero = 0.0;
    if (n_pc > 0) {
        if (resident) {
            resident_series.allocate(size_t(cells) * cell_series);
            if (half_life > 0.0) resident_activity.allocate(size_t(cells) * steps * k);
        }
        MultivariateBuffer<double> covariance(stream, int64_t(genes) * genes), sum(stream, genes), values(stream, genes);
        const bool fast_cov32 = !g_multivariate_exact_products;
        MultivariateBuffer<int64_t> selected(stream, pca_rows);
        MultivariateBuffer<double> block(stream, ring_slots * pca_block * genes);
        MultivariateBuffer<double> ring_sums(stream, ring_slots * int64_t(genes));
        // the int8 covariance: the digits of a block, the int32 sums of one GEMM, the int64 sums of every order (the
        // default form: the binary32 rows of a block and the binary32 sums of one canonical tile of genes)
        const int e_covariance = multivariate_scale_exponent(multivariate_z_bound(steps));
        const int64_t block_pad = multivariate_round16(pca_block);
        MultivariateBuffer<int8_t> block_digits(stream, fast_cov32 ? size_t(genes) * block_pad * sizeof(float)
                                                                   : size_t(kMultivariateSlices) * genes_pad16 * block_pad);
        MultivariateBuffer<int32_t> covariance_sums(stream, fast_cov32 ? size_t(genes) * pca_tile32
                                                                       : size_t(covariance_tile) * kMultivariateSlices *
                                                                             kMultivariateSlices * genes_pad16);
        GTE_CUDA_CHECK(cudaMemsetAsync(covariance.data, 0, size_t(genes) * genes * sizeof(double), stream));
        int64_t unflushed = 0;          // the first block not yet added to the covariance
        // the partials of the complete blocks unflushed .. last - 1, added to the totals in their order
        auto flush = [&](int64_t last) {
            for (int64_t b = unflushed; b < last; ++b) {
                const int64_t count = std::min<int64_t>(pca_block, pca_rows - b * pca_block);
                const int64_t rows_pad = multivariate_round16(count);
                if (fast_cov32) {
                    // (binary32 products of the block on cuBLAS SGEMM, one for each canonical tile of pca_tile32
                    // genes, in the memory of the digits and of the sums)
                    float* rows32 = reinterpret_cast<float*>(block_digits.data);
                    float* sums32 = reinterpret_cast<float*>(covariance_sums.data);
                    multivariate_f32_block<<<multivariate_grid(int64_t(genes) * rows_pad), kThreads, 0, stream>>>(
                        block.data + (b % ring_slots) * pca_block * genes, count, rows_pad, genes, rows32);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    const int64_t tile32 = pca_tile32;
                    for (int64_t b0 = 0; b0 < genes; b0 += tile32) {
                        const int64_t width = std::min<int64_t>(tile32, genes - b0);
                        const float one = 1.0f, zero = 0.0f;
                        blas_check(cublasSgemm(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, int(genes), int(width),
                                               int(rows_pad), &one, rows32, int(rows_pad), rows32 + b0 * rows_pad,
                                               int(rows_pad), &zero, sums32, int(genes)), "cublasSgemm (PCA covariance)");
                        multivariate_f32_cov_add<<<multivariate_grid(int64_t(genes) * width), kThreads, 0, stream>>>(
                            sums32, genes, int(b0), int(width), covariance.data);
                    }
                    GTE_CUDA_CHECK(cudaGetLastError());
                    continue;
                }
                multivariate_int8_block_digits<<<dim3(unsigned((genes_pad16 + 31) / 32), unsigned((rows_pad + 31) / 32)),
                                                 dim3(32, 8), 0, stream>>>(
                    block.data + (b % ring_slots) * pca_block * genes, count, rows_pad, genes, genes_pad16,
                    e_covariance, block_digits.data);
                GTE_CUDA_CHECK(cudaGetLastError());
                for (int64_t b0 = 0; b0 < genes; b0 += covariance_tile) {
                    const int64_t width = std::min<int64_t>(covariance_tile, genes - b0);
                    const int64_t width_pad = multivariate_round16(width);
                    multivariate_int8_covariance(blas.handle, block_digits.data, genes_pad16, rows_pad, b0, width_pad,
                                                 covariance_sums.data);
                    multivariate_int8_cov_add<<<multivariate_grid(int64_t(genes) * width), kThreads, 0, stream>>>(
                        covariance_sums.data, genes, genes_pad16, int(b0), int(width), int(width_pad), e_covariance,
                        covariance.data);
                }
                GTE_CUDA_CHECK(cudaGetLastError());
            }
            for (int64_t first_block = unflushed; first_block < last; first_block += 65535) {
                const int count = int(std::min<int64_t>(65535, last - first_block));
                multivariate_sum_blocks<<<dim3(unsigned((genes + 127) / 128), unsigned(count)), 128, 0, stream>>>(
                    block.data, ring_sums.data, pca_rows, pca_block, first_block, int(ring_slots), genes);
                multivariate_add_ring<<<multivariate_grid(genes), kThreads, 0, stream>>>(
                    ring_sums.data, sum.data, first_block, count, int(ring_slots), genes);
                GTE_CUDA_CHECK(cudaGetLastError());
            }
            unflushed = last;
        };
        MultivariateBuffer<unsigned char> raw[2] = {MultivariateBuffer<unsigned char>(stream),
                                                    MultivariateBuffer<unsigned char>(stream)};
        MultivariateBuffer<double> launch_series[2] = {MultivariateBuffer<double>(stream), MultivariateBuffer<double>(stream)};
        for (int s = 0; s < launch_slots; ++s) {
            if (upload) raw[s].allocate(size_t(pca_cells) * cell_bytes);
            if (!resident) launch_series[s].allocate(size_t(pca_cells) * cell_series);
        }
        // all rows of the sample at once (a copy from pageable memory waits for the stream, so none in the loop)
        GTE_CUDA_CHECK(cudaMemcpyAsync(selected.data, sample_rows.data(), size_t(pca_rows) * sizeof(int64_t),
                                      cudaMemcpyHostToDevice, stream));
        GTE_CUDA_CHECK(cudaMemsetAsync(sum.data, 0, size_t(genes) * sizeof(double), stream));
        MultivariateJoin join{stream, others};
        MultivariateEvent allocated, uploaded[2], consumed[2];
        allocated.record(stream);
        allocated.wait(copier);
        int64_t at = 0;
        for (int64_t first = 0, launch = 0; first < cells && at < pca_rows; first += pca_cells) {
            const int length = std::min<int64_t>(pca_cells, cells - first);
            const int64_t end = std::lower_bound(sample_rows.begin() + at, sample_rows.end(),
                                                 (first + length) * steps) - sample_rows.begin();
            if (!resident && end == at) continue;
            const int s = launch % launch_slots;
            double* normalized = resident ? resident_series.data + first * int64_t(cell_series) : launch_series[s].data;
            double* activity = resident_activity.data ? resident_activity.data + first * steps * int64_t(k) : nullptr;
            const unsigned char* input = input_bytes + first * cell_bytes;
            if (uploader) {
                if (launch >= launch_slots) consumed[s].wait(copier);
                uploader->copy(raw[s].data, input, size_t(length) * cell_bytes, copier);
                uploaded[s].record(copier);
                uploaded[s].wait(stream);
                input = raw[s].data;
            }
            normalize(input, length, normalized, activity, stream);
            if (uploader) consumed[s].record(stream);
            ++launch;
            while (at < end) {
                const int64_t index = at / pca_block;
                if (index - unflushed >= ring_slots) flush(index);        // the ring is full of complete blocks
                const int64_t block_first = index * pca_block;
                const int64_t block_end = std::min<int64_t>(block_first + pca_block, pca_rows);
                const int64_t piece_end = std::min(block_end, end);
                multivariate_pca_gather<<<multivariate_grid((piece_end - at) * genes), kThreads, 0, stream>>>(
                    normalized, selected.data + at,
                    block.data + ((index % ring_slots) * pca_block + (at - block_first)) * genes,
                    int(piece_end - at), genes, first * steps);
                GTE_CUDA_CHECK(cudaGetLastError());
                at = piece_end;
            }
            // complete blocks are added as soon as they are complete
            flush(at == pca_rows ? (pca_rows + pca_block - 1) / pca_block : at / pca_block);
        }
        // the cells after the last sampled row (resident series only)
        for (int64_t first = (resident ? (pca_rows ? (sample_rows.back() / steps / pca_cells + 1) * pca_cells : 0)
                                       : cells), launch = 0; first < cells; first += pca_cells, ++launch) {
            const int length = std::min<int64_t>(pca_cells, cells - first);
            const int s = launch % launch_slots;
            const unsigned char* input = input_bytes + first * cell_bytes;
            if (uploader) {
                consumed[s].wait(copier);
                uploader->copy(raw[s].data, input, size_t(length) * cell_bytes, copier);
                uploaded[s].record(copier);
                uploaded[s].wait(stream);
                input = raw[s].data;
            }
            normalize(input, length, resident_series.data + first * int64_t(cell_series),
                      resident_activity.data ? resident_activity.data + first * steps * int64_t(k) : nullptr, stream);
            if (uploader) consumed[s].record(stream);
        }
        multivariate_pca_center<<<multivariate_grid(int64_t(genes) * genes), kThreads, 0, stream>>>(
            covariance.data, sum.data, pca_rows, genes);
        GTE_CUDA_CHECK(cudaGetLastError());
        axes.allocate(int64_t(n_pc) * genes);
        pc_offset.allocate(n_pc);
        multivariate_symmetric_eigen(covariance.data, genes, n_pc, values.data, axes.data, stream);
        multivariate_pca_offset<<<n_pc, kThreads, 0, stream>>>(axes.data, sum.data, pc_offset.data, pca_rows, genes);
        GTE_CUDA_CHECK(cudaGetLastError());
    }

    // Regression: launches of whole chunks in their order on the main stream. A launch builds the design of its rows
    // (sources and PC projections), the cross products and target moments of each of its chunks, and adds them to the
    // totals in the order of the chunks. Without resident series a launch first uploads (on the copy stream, while the
    // previous launch computes) and normalizes its cells.
    // The regression plans its launches again within the room it finds when it starts (the buffers of the PCA given
    // back, the series, axes and outputs held): the same or fewer cells for each launch and slots in flight, and the
    // rows of an int8 segment and the columns of a tile within what is left. The plan changes no value.
    {
        auto stage = [&](int64_t n, int slots) { return regression_fixed + group_bytes(n, slots, resident); };
        size_t room = multivariate_stage_room(device_index, stream, stage(group_cells, group_slots),
                                                    common + (resident ? resident_bytes : 0) + axes_bytes, capacity,
                                                    local_bytes);
        // tests: the hook multivariate_gte_taken=n makes the regression of each of the first n attempts find no free
        // memory, as when another process took it
        const char* taken = tenex_hooks::get("multivariate_gte_taken");
        if (taken != nullptr && taken[0] != '\0' && restarts < std::strtoll(taken, nullptr, 10)) room = 0;
        const int64_t planned_rows = segment_rows, planned_tile = column_tile;
        segment_rows = column_tile = 16;
        TORCH_CHECK_VALUE(stage(least_group, 1) <= room, "multivariate Gaussian TE: the regression needs ",
                          stage(least_group, 1), " bytes of device memory for ", least_group > 1 ? "the " +
                          std::to_string(least_group) + " cells of one segment" : std::string("one cell"), ", but ",
                          room, " bytes are free on cuda:", device_index, " (other processes took memory during the "
                          "call)", least_group > 1 ? "; exact_form=True needs one cell of a launch instead of the "
                          "cells of a segment" : "");
        if (group_slots == 2 && stage(least_group, 2) > room) group_slots = 1;
        segment_rows = planned_rows;
        column_tile = planned_tile;
        if (stage(group_cells, group_slots) > room)
            group_cells = plan_regression([&](int64_t n) { return stage(n, group_slots); }, room, group_cells);
    }
    // the canonical segment and tile of the binary32 products of the default form (memory_plan records them)
    if (prod32_call) {
        segment_rows = f32_segment_rows;
        column_tile = f32_tile;
    }
    MultivariateBuffer<double> products(stream, gram_size + cross_size), moment_sums(stream, 3 * int64_t(genes));
    double* const gram = products.data;
    // the PC projection on int8 tensor cores: the digits of the axes and the scales of the rows and the axes
    const int projection_genes = int(multivariate_round16(genes));
    MultivariateBuffer<int8_t> axis_digits(stream, n_pc > 0 ? size_t(kMultivariateSlices) * p_pad * projection_genes
                                                            : 0);
    const int e_projection_rows = multivariate_scale_exponent(multivariate_z_bound(steps));
    const MultivariateProjection projection = n_pc > 0 ? multivariate_projection_setup(device_index)
                                                       : MultivariateProjection{};
    const int e_projection_axes = multivariate_scale_exponent(1.0);
    if (n_pc > 0) {
        multivariate_axis_digits<<<multivariate_grid(int64_t(p_pad) * projection_genes), kThreads, 0, stream>>>(
            axes.data, n_pc, p_pad, genes, projection_genes, e_projection_axes, axis_digits.data);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    GTE_CUDA_CHECK(cudaMemsetAsync(products.data, 0, (gram_size + cross_size) * sizeof(double), stream));
    GTE_CUDA_CHECK(cudaMemsetAsync(moment_sums.data, 0, 3 * size_t(genes) * sizeof(double), stream));
    {
        MultivariateBuffer<double> design(stream, size_t(group_cells) * usable * q);
        MultivariateBuffer<double> product_parts(stream, int8_products ? 0 : size_t(launch_chunks_of(group_cells)) *
                                                                             columns * q);
        MultivariateBuffer<double> moment_parts(stream, size_t(launch_chunks_of(group_cells)) * 3 * genes);
        // the int8 path: digits of a segment (the design and a tile of columns), the int32 sums of one GEMM, the
        // 192-bit integer of every pair, the scales (sources and targets standardized within their cells,
        // |z| <= sqrt(steps); PCs 2 sqrt(genes) times that)
        // (the default form: the binary32 design and columns of one canonical segment of a tile and the binary32 sums
        // of its sub-blocks in the same buffers; no integer sums)
        const int n_columns = q + 2 * targets;
        const bool fast_prod32 = prod32_call;
        const bool exact_sums = int8_products && !fast_prod32;
        MultivariateBuffer<int8_t> design_digits(stream, !int8_products ? 0 : fast_prod32
            ? size_t(q_pad) * f32_segment_rows * sizeof(float) : size_t(kMultivariateSlices) * q_pad * segment_rows);
        MultivariateBuffer<int8_t> column_digits(stream, !int8_products ? 0 : fast_prod32
            ? size_t(f32_tile) * f32_segment_rows * sizeof(float) : size_t(kMultivariateSlices) * column_tile * segment_rows);
        MultivariateBuffer<int32_t> int8_sums(stream, !int8_products ? 0 : fast_prod32
            ? size_t(f32_planes) * q_pad * f32_tile : size_t(kMultivariateSlices) * kMultivariateSlices * q_pad * column_tile);
        MultivariateBuffer<unsigned long long> int8_wide(stream, exact_sums ? 3 * size_t(q) * n_columns : 0);
        MultivariateBuffer<int> int8_exponents(stream, exact_sums ? size_t(n_columns) : 0);
        if (exact_sums) {
            const double z_bound = multivariate_z_bound(steps);
            std::vector<int> exponents(n_columns, multivariate_scale_exponent(z_bound));
            for (int p = 0; p < n_pc; ++p)
                exponents[k + p] = multivariate_scale_exponent(2.0 * std::sqrt(double(genes)) * z_bound);
            GTE_CUDA_CHECK(cudaMemcpyAsync(int8_exponents.data, exponents.data(), n_columns * sizeof(int),
                                          cudaMemcpyHostToDevice, stream));
            GTE_CUDA_CHECK(cudaMemsetAsync(int8_wide.data, 0, 3 * size_t(q) * n_columns * sizeof(unsigned long long),
                                           stream));
        }
        // the sums of a chunk that a launch boundary splits, read by the next launch (two, one read and one written;
        // the products only on the FP32 path)
        MultivariateBuffer<double> open_products(stream, int8_products ? 0 : 2 * columns * q),
            open_moments(stream, 6 * size_t(genes));
        MultivariateBuffer<double> series[2] = {MultivariateBuffer<double>(stream), MultivariateBuffer<double>(stream)};
        MultivariateBuffer<double> filtered[2] = {MultivariateBuffer<double>(stream), MultivariateBuffer<double>(stream)};
        MultivariateBuffer<unsigned char> raw[2] = {MultivariateBuffer<unsigned char>(stream),
                                                    MultivariateBuffer<unsigned char>(stream)};
        if (!resident) {
            for (int s = 0; s < group_slots; ++s) {
                series[s].allocate(size_t(group_cells) * cell_series);
                if (half_life > 0.0) filtered[s].allocate(size_t(group_cells) * steps * k);
                if (upload) raw[s].allocate(size_t(group_cells) * cell_bytes);
            }
        }
        MultivariateJoin join{stream, others};
        MultivariateEvent allocated, uploaded[2], consumed[2];
        allocated.record(stream);
        allocated.wait(copier);
        // The launches: the cells [first, first + length) that a launch normalizes and whose design it builds, the
        // cells [m0, m1) whose moments (and FP32 products) it adds, and the segments [s0, s1) of its binary32 products.
        // Without the binary32 products of the default form a launch holds group_cells cells, and the two ranges of
        // cells are the same. With them a launch holds the most whole canonical segments whose cells fit in
        // group_cells (one at least, least_group cells at most): its cells are those that its segments touch, the first
        // of them also in the launch before when a segment boundary splits it (normalized again, the same values), and
        // the cells of its moments those whose first lagged row lies in its segments, so every cell adds its moments
        // once and in order.
        struct RegressionLaunch {
            int64_t first, length, m0, m1, s0, s1;
        };
        std::vector<RegressionLaunch> launches;
        if (fast_prod32) {
            const int64_t S = kMultivariateSegmentRows;
            auto cells_of = [&](int64_t a, int64_t b) {
                return (std::min(b * S, total_rows) + usable - 1) / usable - a * S / usable; };
            for (int64_t a = 0; a < f32_segments;) {
                int64_t b = a + 1;
                while (b < f32_segments && cells_of(a, b + 1) <= group_cells) ++b;
                const int64_t r0 = a * S, r1 = std::min(b * S, total_rows);
                launches.push_back({r0 / usable, cells_of(a, b), (r0 + usable - 1) / usable, (r1 + usable - 1) / usable,
                                    a, b});
                a = b;
            }
        } else {
            for (int64_t first = 0; first < cells; first += group_cells) {
                const int64_t length = std::min<int64_t>(group_cells, cells - first);
                launches.push_back({first, length, first, first + length, 0, 0});
            }
        }
        int64_t moment_launch = 0;      // the launches that added moments (the parity of the open sums)
        for (int64_t launch = 0; launch < int64_t(launches.size()); ++launch) {
            const RegressionLaunch& span = launches[size_t(launch)];
            const int64_t first = span.first;
            const int length = int(span.length);
            const int s = launch % group_slots;
            const double* normalized;
            const double* activity = nullptr;
            if (resident) {
                normalized = resident_series.data + first * int64_t(cell_series);
                if (resident_activity.data) activity = resident_activity.data + first * steps * int64_t(k);
            } else {
                const unsigned char* input = input_bytes + first * cell_bytes;
                if (uploader) {
                    if (launch >= group_slots) consumed[s].wait(copier);
                    uploader->copy(raw[s].data, input, size_t(length) * cell_bytes, copier);
                    uploaded[s].record(copier);
                    uploaded[s].wait(stream);
                    input = raw[s].data;
                }
                normalize(input, length, series[s].data, filtered[s].data, stream);
                if (uploader) consumed[s].record(stream);
                normalized = series[s].data;
                activity = filtered[s].data;
            }
            const int64_t rows = int64_t(length) * usable;
            // the rows of the moments (and FP32 products) of the launch: the cells [m0, m1) of its series
            const int64_t moment_rows = (span.m1 - span.m0) * usable;
            const int64_t first_row = span.m0 * usable;
            const double* moment_series = normalized + (span.m0 - first) * int64_t(cell_series);
            const int64_t first_chunk = first_row / chunk_rows,
                          last_chunk = (first_row + std::max<int64_t>(moment_rows, 1) - 1) / chunk_rows;
            const int64_t launch_chunks = last_chunk - first_chunk + 1;
            const bool last_open = std::min((last_chunk + 1) * chunk_rows, total_rows) > first_row + moment_rows;
            const int in = int(moment_launch % 2), out = 1 - in;
            const double* resumed_products = open_products.data + in * columns * q;
            double* open_products_out = open_products.data + out * columns * q;
            const double* resumed_moments = open_moments.data + in * 3 * int64_t(genes);
            double* open_moments_out = open_moments.data + out * 3 * int64_t(genes);
            multivariate_design_sources<<<multivariate_grid(rows * k), kThreads, 0, stream>>>(
                normalized, activity, sources_d.data, design.data, rows, steps, usable, burn, genes, k, q);
            if (n_pc > 0) {
                // eight warps: p tiles of 8 axes (all axes up to 64), and m tiles of 16 rows (mma.sync, code for
                // compute capability 8.0 and newer) or 32 rows (WMMA, 7.x) for the other warps, fewer m tiles when
                // their staging exceeds the shared memory of a block on the device (the tiles change no value)
                const int p_tiles = std::min(p_pad / 8, 8), axes_block = 8 * p_tiles;
                const int rows_block = multivariate_projection_rows(projection.mma, p_tiles, projection.smem_limit);
                const size_t smem = multivariate_projection_smem(projection.mma, rows_block, axes_block);
                multivariate_int8_design_pcs<<<dim3(unsigned((rows + rows_block - 1) / rows_block),
                                                    unsigned((p_pad + axes_block - 1) / axes_block)),
                                               kProjectionThreads, smem, stream>>>(
                    normalized, axis_digits.data, pc_offset.data, design.data, rows, steps, usable, burn, genes,
                    projection_genes, k, q, n_pc, p_pad, rows_block, axes_block, e_projection_rows, e_projection_axes);
                GTE_CUDA_CHECK(cudaGetLastError());
            }
            const dim3 grid(unsigned((columns + 63) / 64), unsigned((q + 7) / 8), unsigned(launch_chunks));
            if (int8_products && fast_prod32) {
                // (binary32 products on cuBLAS SGEMM in the memory of the digits and of the int32 sums, added in
                // binary64 segment by segment)
                float* design32 = reinterpret_cast<float*>(design_digits.data);
                float* columns32 = reinterpret_cast<float*>(column_digits.data);
                float* sums32 = reinterpret_cast<float*>(int8_sums.data);
                for (int64_t segment = span.s0; segment < span.s1; ++segment) {
                    // the canonical segment: lagged rows [segment S, segment S + count) of the call, from row s0 of
                    // the launch
                    const int64_t g0 = segment * kMultivariateSegmentRows;
                    const int64_t count = std::min<int64_t>(kMultivariateSegmentRows, total_rows - g0);
                    const int64_t rows_pad = multivariate_round16(count), s0 = g0 - first * usable;
                    multivariate_f32_columns<<<multivariate_grid(q_pad * rows_pad), kThreads, 0, stream>>>(
                        design.data, normalized, design32, s0, count, 0, q, int(q_pad), rows_pad, q, genes, steps,
                        usable, burn, tau, target_begin, targets);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    for (int c0 = 0; c0 < n_columns; c0 += int(f32_tile)) {
                        const int width = int(std::min<int64_t>(f32_tile, n_columns - c0));
                        const int64_t width_pad = multivariate_round16(width);
                        multivariate_f32_columns<<<multivariate_grid(width_pad * rows_pad), kThreads, 0, stream>>>(
                            design.data, normalized, columns32, s0, count, c0, width, int(width_pad), rows_pad, q,
                            genes, steps, usable, burn, tau, target_begin, targets);
                        GTE_CUDA_CHECK(cudaGetLastError());
                        const float one = 1.0f, zero = 0.0f;
                        // (sub-blocks of kMultivariateF32BlockRows rows: one strided batched SGEMM of the full ones,
                        // with distinct A for every batch, and one SGEMM of the rest; at most 32 blocks of a segment
                        // of 16,384 rows, within the f32_planes planes of int8_sums)
                        const int64_t block_rows = kMultivariateF32BlockRows;
                        const int full = int(rows_pad / block_rows);
                        const int64_t rest = rows_pad - int64_t(full) * block_rows;
                        const int64_t plane = q_pad * width_pad;
                        if (full > 0)
                            blas_check(cublasSgemmStridedBatched(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, int(q_pad),
                                                                 int(width_pad), int(block_rows), &one, design32,
                                                                 int(rows_pad), block_rows, columns32, int(rows_pad),
                                                                 block_rows, &zero, sums32, int(q_pad), plane, full),
                                       "cublasSgemmStridedBatched (products)");
                        if (rest > 0)
                            blas_check(cublasSgemm(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, int(q_pad), int(width_pad),
                                                   int(rest), &one, design32 + full * block_rows, int(rows_pad),
                                                   columns32 + full * block_rows, int(rows_pad), &zero,
                                                   sums32 + full * plane, int(q_pad)), "cublasSgemm (products)");
                        multivariate_f32_accumulate<<<multivariate_grid(int64_t(q) * width), kThreads, 0, stream>>>(
                            sums32, products.data, q, int(q_pad), c0, width, full + (rest > 0 ? 1 : 0), plane);
                        GTE_CUDA_CHECK(cudaGetLastError());
                    }
                }
            } else if (int8_products) {
                for (int64_t s0 = 0; s0 < rows; s0 += segment_rows) {
                    const int64_t count = std::min(segment_rows, rows - s0), rows_pad = multivariate_round16(count);
                    multivariate_int8_digits<<<dim3(unsigned((q_pad + 31) / 32), unsigned((rows_pad + 31) / 32)),
                                               dim3(32, 8), 0, stream>>>(
                        design.data, normalized, int8_exponents.data, design_digits.data, s0, count, 0, q, int(q_pad),
                        rows_pad, q, genes, steps, usable, burn, tau, target_begin, targets);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    for (int c0 = 0; c0 < n_columns; c0 += int(column_tile)) {
                        const int width = int(std::min<int64_t>(column_tile, n_columns - c0));
                        const int64_t width_pad = multivariate_round16(width);
                        multivariate_int8_digits<<<dim3(unsigned((width_pad + 31) / 32), unsigned((rows_pad + 31) / 32)),
                                                   dim3(32, 8), 0, stream>>>(
                            design.data, normalized, int8_exponents.data, column_digits.data, s0, count, c0, width,
                            int(width_pad), rows_pad, q, genes, steps, usable, burn, tau, target_begin, targets);
                        GTE_CUDA_CHECK(cudaGetLastError());
                        const int32_t alpha = 1, beta = 0;
                        const int64_t m = int64_t(kMultivariateSlices) * q_pad, n = int64_t(kMultivariateSlices) * width_pad;
                        blas_check(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, int(m), int(n), int(rows_pad),
                            &alpha, design_digits.data, CUDA_R_8I, int(rows_pad), column_digits.data, CUDA_R_8I,
                            int(rows_pad), &beta, int8_sums.data, CUDA_R_32I, int(m), CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT), "cublasGemmEx (int8)");
                        multivariate_int8_accumulate<<<multivariate_grid(int64_t(q) * width), kThreads, 0, stream>>>(
                            int8_sums.data, int8_wide.data, q, int(q_pad), c0, width, int(width_pad),
                            int64_t(q) * n_columns);
                        GTE_CUDA_CHECK(cudaGetLastError());
                    }
                }
            } else {
                // FP32 products (gemm_precision="float32"): FP32 chains over the rows of each cell, cells added in FP64
                // (the cells of the moments are those of the launch on this path)
                multivariate_products<true><<<grid, 64, 0, stream>>>(
                    design.data, normalized, product_parts.data, resumed_products, open_products_out, first_row, rows,
                    total_rows, first_chunk, chunk_rows, q, genes, steps, usable, burn, tau, target_begin, targets);
            }
            // (a launch of segments within one cell adds no moments: the launch that holds the first row of the cell
            // adds them)
            if (moment_rows > 0) {
                const dim3 moment_grid(unsigned((genes + 127) / 128), unsigned(launch_chunks));
                if (gemm_float32)
                    multivariate_moments<float><<<moment_grid, 128, 0, stream>>>(
                        moment_series, moment_parts.data, resumed_moments, open_moments_out, first_row, moment_rows,
                        total_rows, first_chunk, chunk_rows, genes, steps, usable, burn, tau);
                else
                    multivariate_moments<double><<<moment_grid, 128, 0, stream>>>(
                        moment_series, moment_parts.data, resumed_moments, open_moments_out, first_row, moment_rows,
                        total_rows, first_chunk, chunk_rows, genes, steps, usable, burn, tau);
                const int complete = int(launch_chunks - (last_open ? 1 : 0));
                if (!int8_products)
                    multivariate_add_chunks<<<multivariate_grid(gram_size + cross_size), kThreads, 0, stream>>>(
                        product_parts.data, products.data, complete, int64_t(gram_size + cross_size));
                multivariate_add_chunks<<<multivariate_grid(3 * int64_t(genes)), kThreads, 0, stream>>>(
                    moment_parts.data, moment_sums.data, complete, 3 * int64_t(genes));
                ++moment_launch;
            }
            GTE_CUDA_CHECK(cudaGetLastError());
        }
        if (int8_products && !fast_prod32) {
            multivariate_int8_combine<<<multivariate_grid(int64_t(q) * n_columns), kThreads, 0, stream>>>(
                int8_wide.data, int8_exponents.data, products.data, q, n_columns);
            GTE_CUDA_CHECK(cudaGetLastError());
        }
    }
    axes.release();
    pc_offset.release();
    resident_series.release();
    resident_activity.release();
    uploader.reset();
    int bad_counts = 0;
    GTE_CUDA_CHECK(cudaMemcpyAsync(&bad_counts, invalid.data, sizeof(bad_counts), cudaMemcpyDeviceToHost,
                                  stream));
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK_VALUE(!(bad_counts & 1), "counts must be finite and nonnegative");
    TORCH_CHECK_VALUE(!(bad_counts & 2), "exponentially accumulated counts exceed float64 range");
    MultivariateBuffer<int> unstable(stream, gemm_float32 || prod32_call ? 1 : 0);
    int unstable_target = genes;
    if (gemm_float32 || prod32_call)
        GTE_CUDA_CHECK(cudaMemcpyAsync(unstable.data, &unstable_target, sizeof(int), cudaMemcpyHostToDevice, stream));
    const int p = q + 1;
    {
        // targets of a batch: all, fewer when their workspace does not fit in the room the stage finds (at least
        // one; the products and moments held)
        const size_t room = multivariate_stage_room(device_index, stream, score_batch_bytes(score_batch),
                                                    common + scores_fixed, capacity, local_bytes);
        TORCH_CHECK_VALUE(score_batch_bytes(1) <= room, "multivariate Gaussian TE: the scores need ",
                          score_batch_bytes(1), " bytes of device memory for one target, but ", room,
                          " bytes are free on cuda:", device_index, " (other processes took memory during the call)");
        const int batch = int(most(score_batch, [&](int64_t b) { return score_batch_bytes(b) <= room; }));
        score_batch = batch;                 // the targets of a batch that ran (the plan reports it)
        MultivariateBuffer<double> work(stream, size_t(batch) * multivariate_score_doubles(p, k));
        MultivariateBuffer<int> flags(stream, size_t(batch) * 2 * p);
        for (int first = 0; first < targets; first += batch) {
            const int count = std::min(batch, targets - first);
            AT_DISPATCH_FLOATING_TYPES(correlation.scalar_type(), "multivariate Gaussian TE outputs", [&] {
                tenex_stack::note_launch(tenex_stack::groups::kGaussianMultivariateScores);
                multivariate_scores<<<count, 128, 0, stream>>>(
                    gram, products.data + gram_size, moment_sums.data + 3 * target_begin,
                    source_of_gene_d.data + target_begin,
                    correlation.data_ptr<scalar_t>(), te.data_ptr<scalar_t>(), unstable.data,
                    gemm_float32 ? 0x1p-11 : 0x1p-6, gemm_float32 ? 0x1p-11 : 0x1p-3, targets, k, q,
                    1.0 / observations, first, work.data, flags.data);
            });
            GTE_CUDA_CHECK(cudaGetLastError());
        }
    }
    if (gemm_float32 || prod32_call) {
        GTE_CUDA_CHECK(cudaMemcpyAsync(&unstable_target, unstable.data, sizeof(int), cudaMemcpyDeviceToHost, stream));
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        // Retry in the exact form when the binary32 fragility gate trips (low residual or column pivot).
        if (prod32_call && unstable_target != genes) throw MultivariateExactProducts();
        TORCH_CHECK_VALUE(unstable_target == genes, "FP32 cross products cannot resolve the fit of target ",
                          target_begin + unstable_target, ". Use gemm_precision=\"float64\" (its exact form, which it takes by "
                          "itself for such fits) for collinear predictors or nearly exact predictions.");
    }
    products.release();
    moment_sums.release();
    if (nd) {
        const size_t room = multivariate_stage_room(device_index, stream, deconvolution, common, capacity,
                                                    local_bytes);
        TORCH_CHECK_VALUE(deconvolution <= room, "multivariate Gaussian TE: the deconvolution needs ", deconvolution,
                          " bytes of device memory, but ", room, " bytes are free on cuda:", device_index,
                          " (other processes took memory during the call)");
        multivariate_deconvolution(correlation, sources_d.data, stream, nd_scale, *deconvolved);
    }
    // the call returns once its outputs are complete, as the pairwise entries do (a handle of the pool, unlike one
    // destroyed at the end, does not wait for the stream)
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    blas.keep();
    std::vector<int64_t> plan{pca_cells, group_cells, int64_t(smallest + setup_bytes),
                              int64_t(std::min<size_t>(capacity + setup_bytes, INT64_MAX)), int64_t(resident),
                              int64_t(group_slots), int8_products ? segment_rows : 0, int8_products ? column_tile : 0,
                              restarts, int64_t(attempts.planned + setup_bytes), score_batch,
                              int64_t(prod32_call ? 1 : 0)};
    return {te, correlation, deconvolved, plan};
}

// Whether an attempt failed because the device memory it planned with was not there: an allocation of the PyTorch
// cache, of CUDA or of cuBLAS that failed, or a stage whose smallest batch no longer fits.
inline bool multivariate_memory_taken(const c10::Error& error) {
    if (dynamic_cast<const c10::OutOfMemoryError*>(&error) != nullptr) return true;
    const std::string text = error.what_without_backtrace();
    return text.find("other processes took memory during the call") != std::string::npos ||
           text.find("out of memory") != std::string::npos || text.find("cuBLAS error 3 in") != std::string::npos;
}

// The multivariate Gaussian TE of segmented count series (multivariate_attempt). When an attempt finds less device
// memory than it planned with (other processes took it, or an allocation needed more than its plan counted), the call
// starts again with a smaller plan: at most the free memory then and less than the memory the failed plan counted on,
// so every attempt has a smaller plan than the one before and the attempts end. The scores do not depend on the plan.
// A call whose smallest plan does not fit raises a ValueError that names its need and the free memory. The plan
// counts these restarts. exact_form selects the exact form for the whole call (int8 integer products throughout, the
// same bits on every GPU model and plan); false takes the default form (binary32 normalization statistics, PCA
// covariance blocks and, on the float64 path, regression products, with the gate that runs the call again in the exact
// form).
std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, std::vector<int64_t>> multivariate(
        const torch::Tensor& counts, const std::vector<int>& sources, int tau, int burn, double half_life,
        int n_pc, const torch::Tensor& sample_rows_tensor, bool nd, bool output_float64, bool gemm_float32,
        int device_index, int batch_cells, float nd_scale, bool exact_form, int target_begin, int target_end) {
    const tenex_stack::StageKernels stage(tenex_stack::groups::kGaussianMultivariateScores);   // (kernel_stack_stage.h)
    // (the form of this call on this thread, restored when it returns or raises)
    struct Form {
        bool before = g_multivariate_exact_products;
        explicit Form(bool exact) { g_multivariate_exact_products = exact; }
        ~Form() { g_multivariate_exact_products = before; }
    } form(exact_form);
    MgteAttempts attempts;
    size_t limit = (std::numeric_limits<size_t>::max)();
    for (int64_t restarts = 0;; ++restarts) {
        attempts.planned = 0;
        try {
            try {
                return multivariate_attempt(counts, sources, tau, burn, half_life, n_pc, sample_rows_tensor, nd,
                                            output_float64, gemm_float32, device_index, batch_cells, nd_scale, limit,
                                            restarts, attempts, target_begin, target_end);
            } catch (const MultivariateExactProducts&) {
                // (the fragility test of the binary32 products tripped: the same call with the exact products)
                struct Exact {
                    bool before = g_multivariate_exact_products;
                    Exact() { g_multivariate_exact_products = true; }
                    ~Exact() { g_multivariate_exact_products = before; }
                } exact;
                attempts.planned = 0;
                return multivariate_attempt(counts, sources, tau, burn, half_life, n_pc, sample_rows_tensor, nd,
                                            output_float64, gemm_float32, device_index, batch_cells, nd_scale, limit,
                                            restarts, attempts, target_begin, target_end);
            }
        } catch (const c10::Error& error) {
            if (!multivariate_memory_taken(error)) throw;
            (void)cudaGetLastError();             // an allocation error does not stay on the device
            c10::cuda::CUDACachingAllocator::emptyCache();
            size_t free_bytes = 0, total_bytes = 0;
            (void)cudaMemGetInfo(&free_bytes, &total_bytes);
            (void)cudaGetLastError();
            // before the plan: the device cannot take the setup and the parts that do not split; the need names the
            // setup that stands in for the one the attempt could not measure, and the free memory when the attempt
            // started (the handle that the attempt made is given back)
            if (attempts.planned == 0) {
                MultivariateNeed need;
                // a new cuBLAS handle is part of the need only when the call made one, or failed before it took one
                // and the pool of the device holds none (the check of the p-values before the scores leaves one there)
                const bool new_handle = attempts.blas.has_value() ? attempts.blas->made()
                                                                  : !MultivariateBlas::available(device_index);
                if (attempts.setup_measured) need.bytes = attempts.needed + attempts.setup;
                else need = multivariate_need_known(device_index, 0, attempts.needed, attempts.cached, attempts.warm,
                                                    new_handle, attempts.handle_failed, attempts.untouched,
                                                    attempts.image);
                TORCH_CHECK_VALUE(false, multivariate_need_text("multivariate Gaussian TE", need, attempts.available,
                                                                device_index, restarts),
                                  " (", multivariate_short_cause(error), ")");
            }
            // the smallest plan itself failed: no smaller plan exists, so the call refuses with what happened
            TORCH_CHECK_VALUE(attempts.planned > attempts.smallest, "multivariate Gaussian TE could not run its smallest "
                              "plan of ", attempts.smallest + attempts.setup, " bytes of device memory on cuda:",
                              device_index, " after ", restarts, " restarts: ", free_bytes, " bytes are free now, "
                              "and the last attempt failed with: ", multivariate_short_cause(error));
            // the next plan takes half of the memory above the smallest plan that the failed plan counted on, so
            // a call restarts at most about log2 of that span in pages before it reaches the smallest plan
            limit = attempts.smallest + (attempts.planned - attempts.smallest) / 2;
        }
    }
}

// Every kernel that a call may launch (multivariate_load): the normalization for the type of the counts, the PCA, the
// eigensolver, the regression (FP64 int8 path, and the FP32 products with gemm_float32), the scores for the type of
// the outputs and the deconvolution. The largest stack of each thread among them is returned.
size_t multivariate_load_kernels(at::ScalarType counts_type, at::ScalarType output_type, bool gemm_float32) {
    size_t stack = 0;
    stack = std::max(stack, multivariate_load(multivariate_log_table));
    AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, counts_type, "multivariate kernels", [&] {
        stack = std::max(stack, multivariate_load(multivariate_normalize<scalar_t>));
        stack = std::max(stack, multivariate_load(multivariate_normalize_tile<scalar_t>));
    });
    AT_DISPATCH_FLOATING_TYPES(output_type, "multivariate kernels", [&] {
        stack = std::max(stack, multivariate_load(multivariate_scores<scalar_t>));
        stack = std::max(stack, multivariate_load(multivariate_nd_input<scalar_t>));
    });
    stack = std::max(stack, multivariate_load(multivariate_pca_gather));
    stack = std::max(stack, multivariate_load(multivariate_pca_center));
    stack = std::max(stack, multivariate_load(multivariate_pca_offset));
    stack = std::max(stack, multivariate_load(multivariate_int8_block_digits));
    stack = std::max(stack, multivariate_load(multivariate_int8_cov_add));
    stack = std::max(stack, multivariate_load(multivariate_f32_block));
    stack = std::max(stack, multivariate_load(multivariate_f32_cov_add));
    stack = std::max(stack, multivariate_load(multivariate_f32_columns));
    stack = std::max(stack, multivariate_load(multivariate_f32_accumulate));
    stack = std::max(stack, multivariate_load(multivariate_sketch));
    stack = std::max(stack, multivariate_load(multivariate_symm_times));
    stack = std::max(stack, multivariate_load(multivariate_orthonormalize));
    stack = std::max(stack, multivariate_load(multivariate_small_gram));
    stack = std::max(stack, multivariate_load(multivariate_symmetrize));
    stack = std::max(stack, multivariate_load(multivariate_ritz_axes));
    stack = std::max(stack, multivariate_load(multivariate_sum_blocks));
    stack = std::max(stack, multivariate_load(multivariate_add_ring));
    stack = std::max(stack, multivariate_load(eigen_reflect));
    stack = std::max(stack, multivariate_load(eigen_symv));
    stack = std::max(stack, multivariate_load(eigen_wvector));
    stack = std::max(stack, multivariate_load(eigen_update));
    stack = std::max(stack, multivariate_load(eigen_tridiagonalize));
    stack = std::max(stack, multivariate_load(eigen_largest));
    stack = std::max(stack, multivariate_load(eigen_scale_matrix));
    stack = std::max(stack, multivariate_load(eigen_unscale_values));
    stack = std::max(stack, multivariate_load(eigen_bounds));
    stack = std::max(stack, multivariate_load(eigen_values));
    stack = std::max(stack, multivariate_load(eigen_vectors));
    stack = std::max(stack, multivariate_load(eigen_back));
    stack = std::max(stack, multivariate_load(multivariate_design_sources));
    stack = std::max(stack, multivariate_load(multivariate_axis_digits));
    stack = std::max(stack, multivariate_load(multivariate_int8_design_pcs));
    stack = std::max(stack, multivariate_load(multivariate_int8_digits));
    stack = std::max(stack, multivariate_load(multivariate_int8_accumulate));
    stack = std::max(stack, multivariate_load(multivariate_int8_combine));
    stack = std::max(stack, multivariate_load(multivariate_add_chunks));
    stack = std::max(stack, multivariate_load(multivariate_moments<double>));
    if (gemm_float32) {
        stack = std::max(stack, multivariate_load(multivariate_moments<float>));
        stack = std::max(stack, multivariate_load(multivariate_products<true>));
    }
    stack = std::max(stack, multivariate_load(multivariate_nd_gram));
    stack = std::max(stack, multivariate_load(multivariate_nd_system));
    stack = std::max(stack, multivariate_load(multivariate_nd_lu));
    stack = std::max(stack, multivariate_load(multivariate_nd_solve));
    stack = std::max(stack, multivariate_load(multivariate_nd_output));
    return stack;
}
