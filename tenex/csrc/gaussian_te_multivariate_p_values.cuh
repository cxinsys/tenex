// Included in gaussian_te_cuda.cu after gaussian_te_multivariate.cuh: the CUDA backend of the p-values of TNX-mGTE
// (gaussian_te_multivariate_p_values.h). Each element function runs as one thread of a grid-stride kernel on the
// current stream of the device; the eigensolver of the PCA is that of the scores (multivariate_symmetric_eigen). No
// library handle (cuBLAS, cuSOLVER, cuFFT) is used: the device memory of a call is the buffers that its plan counts
// (from the caching allocator of PyTorch) and the code of these kernels, which multivariate_p_values_load loads
// before a plan reads the free memory.
#include "gaussian_te_multivariate_p_values.h"

namespace mgte_p_cuda {

namespace mp = gaussian_te::mgte_p;

constexpr int kForeachThreads = 256;

template <class Op>
__global__ void __launch_bounds__(kForeachThreads) foreach_kernel(int64_t n, Op op) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x)
        op(i);
}

// The scatter of the PCA (PcaScatterOp) in tiles: a block takes a 64 x 64 tile of the lower triangle of the
// genes x genes matrix, stages the centered values of 16 sampled rows of its two sets of genes in shared memory, and
// each thread accumulates 4 x 4 elements. Each element takes the operations of PcaScatterOp in the same order: the
// centered values (row - mean), their product added to the part of the cell row by row, the part of each cell added
// to the total in the order of the cells; a tile on the diagonal writes each element once.
constexpr int kScatterTile = 64;
constexpr int kScatterRows = 16;
__global__ void __launch_bounds__(256) pca_scatter_tiles(mp::PcaScatterOp op) {
    __shared__ double xi[kScatterRows][kScatterTile];
    __shared__ double xj[kScatterRows][kScatterTile];
    int64_t ti, tj;
    mp::lower_pair(int64_t(blockIdx.x), ti, tj);
    const int64_t i0 = ti * kScatterTile, j0 = tj * kScatterTile, genes = op.genes;
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    double total[4][4], part[4][4];
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            const int64_t i = i0 + ty * 4 + a, j = j0 + tx * 4 + b;
            total[a][b] = i < genes && j < genes ? op.scatter[i * genes + j] : 0.0;
        }
    for (int64_t c = 0; c < op.cells; ++c) {
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) part[a][b] = 0.0;
        for (int64_t r0 = op.row_start[c]; r0 < op.row_start[c + 1]; r0 += kScatterRows) {
            const int64_t left = op.row_start[c + 1] - r0;
            const int rows = left < kScatterRows ? int(left) : kScatterRows;
            for (int e = threadIdx.x; e < kScatterRows * kScatterTile; e += blockDim.x) {
                const int rr = e / kScatterTile, k = e % kScatterTile;
                double vi = 0.0, vj = 0.0;
                if (rr < rows) {
                    const double* row = op.u + (c * op.steps + op.step_of[r0 + rr]) * genes;
                    if (i0 + k < genes) vi = row[i0 + k] - op.mean[i0 + k];
                    if (j0 + k < genes) vj = row[j0 + k] - op.mean[j0 + k];
                }
                xi[rr][k] = vi;
                xj[rr][k] = vj;
            }
            __syncthreads();
            for (int rr = 0; rr < rows; ++rr)
                for (int a = 0; a < 4; ++a) {
                    const double di = xi[rr][ty * 4 + a];
                    for (int b = 0; b < 4; ++b) part[a][b] = part[a][b] + di * xj[rr][tx * 4 + b];
                }
            __syncthreads();
        }
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) total[a][b] = total[a][b] + part[a][b];
    }
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            const int64_t i = i0 + ty * 4 + a, j = j0 + tx * 4 + b;
            if (i >= genes || j >= genes || (ti == tj && j > i)) continue;
            op.scatter[i * genes + j] = total[a][b];
            op.scatter[j * genes + i] = total[a][b];
        }
}

struct CudaBackend {
    at::Device device;
    cudaStream_t stream;
    template <class Op>
    void foreach(int64_t n, const Op& op) {
        if (n <= 0) return;
        const int64_t blocks = std::min<int64_t>((n + kForeachThreads - 1) / kForeachThreads, int64_t(1) << 24);
        foreach_kernel<Op><<<unsigned(blocks), kForeachThreads, 0, stream>>>(n, op);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    void zero(void* data, size_t bytes) {
        if (bytes > 0) GTE_CUDA_CHECK(cudaMemsetAsync(data, 0, bytes, stream));
    }
    void copy(void* target, const void* source, size_t bytes) {
        if (bytes > 0) GTE_CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    void cross(int64_t cells, const mp::CrossPartOp& op) {
        foreach(cells * op.m * (op.m + 2 * op.genes), op);
    }
    void scores(const mp::Cross&, const mp::Fits&, const at::Tensor&, const at::Tensor&, mp::ScoreRequest&) {
        TORCH_CHECK(false, "CUDA scores use multivariate_scores");
    }
    void pca_scatter(const mp::PcaScatterOp& op) {
        const int64_t tiles = (op.genes + kScatterTile - 1) / kScatterTile;
        const int64_t blocks = tiles * (tiles + 1) / 2;
        if (blocks == 0) return;
        pca_scatter_tiles<<<unsigned(blocks), 256, 0, stream>>>(op);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    void eigen(double* a, int n, int count, double* values, double* vectors) {
        multivariate_symmetric_eigen(a, n, count, values, vectors, stream);
    }
    void checkpoint() { GTE_CUDA_CHECK(cudaGetLastError()); }
    // between the stages, launches and blocks of genes: the cached segments of PyTorch that hold no tensor go back to
    // the device once the work queued before has run, so that the buffers of the next part take segments of their own
    // sizes (as the plan counts them) and not parts of larger free segments that their sizes do not fill
    void release() {
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
};

template <class Op>
size_t load_op() {
    return multivariate_load(foreach_kernel<Op>);
}

}  // namespace mgte_p_cuda

// Loads every kernel of the p-values (and the eigensolver of the PCA) on the current device and returns the local
// memory of a thread of the kernel that needs the most, and the local memory that CUDA would take for it.
std::vector<int64_t> multivariate_p_values_load(int64_t device_index) {
    namespace mp = gaussian_te::mgte_p;
    using mgte_p_cuda::load_op;
    const c10::cuda::CUDAGuard guard{static_cast<c10::DeviceIndex>(device_index)};
    size_t stack = 0;
    for (size_t bytes : {load_op<mp::SeriesOp<double>>(), load_op<mp::SeriesOp<float>>(),
                         load_op<mp::SeriesOp<int8_t>>(), load_op<mp::SeriesOp<uint8_t>>(),
                         load_op<mp::SeriesOp<int16_t>>(), load_op<mp::SeriesOp<uint16_t>>(),
                         load_op<mp::SeriesOp<int32_t>>(), load_op<mp::SeriesOp<uint32_t>>(),
                         load_op<mp::SeriesOp<int64_t>>(), load_op<mp::PcaSumOp>(), load_op<mp::PcaScatterOp>(),
                         load_op<mp::DivideOp>(), load_op<mp::FillOp>(), load_op<mp::RowMaxAbsOp>(),
                         load_op<mp::DiagonalOp>(), load_op<mp::AxesOp>(), load_op<mp::DesignOp>(),
                         load_op<mp::CrossPartOp>(), load_op<mp::CrossAddOp>(), load_op<mp::MomentsPartOp>(),
                         load_op<mp::AddCellsOp>(), load_op<mp::PivotOp>(),
                         load_op<mp::ColumnOp>(), load_op<mp::UpdateOp>(), load_op<mp::InverseLowerOp>(),
                         load_op<mp::InverseOp>(), load_op<mp::FwlFitOp>(), load_op<mp::OwnMatrixOp>(),
                         load_op<mp::OwnFitOp>(), load_op<mp::ResidualOp>(), load_op<mp::CellSquaresOp>(),
                         load_op<mp::RssOp>(), load_op<mp::InfluenceOp>(), load_op<mp::GroupMatrixOp>(),
                         load_op<mp::ClusterPartOp>(),
                         load_op<mp::ClusterAddOp>(), load_op<mp::SpectrumOp>(), load_op<mp::BartlettPartOp>(),
                         load_op<mp::BartlettAddOp>(), load_op<mp::PValueOp>(),
                         multivariate_load(mgte_p_cuda::pca_scatter_tiles), multivariate_load(eigen_reflect),
                         multivariate_load(eigen_symv),
                         multivariate_load(eigen_wvector), multivariate_load(eigen_update),
                         multivariate_load(eigen_tridiagonalize), multivariate_load(eigen_largest),
                         multivariate_load(eigen_scale_matrix), multivariate_load(eigen_unscale_values),
                         multivariate_load(eigen_bounds), multivariate_load(eigen_values),
                         multivariate_load(eigen_vectors), multivariate_load(eigen_back)})
        stack = std::max(stack, bytes);
    return {int64_t(stack), int64_t(multivariate_local_bytes(int(device_index), stack))};
}

// The p-values of TNX-mGTE on a CUDA device (tenex.multivariate._multivariate_gaussian_p_values): counts (cells,
// steps, genes) on the host or the device, the correlation (sources, genes) of the scores on the device. Returns the
// p-values (sources x genes, float64, on the device), the tested pairs (uint8) and the report of the plan.
std::tuple<torch::Tensor, torch::Tensor, std::vector<int64_t>> multivariate_p_values_cuda(
    const torch::Tensor& counts, const std::vector<int64_t>& sources, const torch::Tensor& correlation, int64_t tau,
    int64_t burn_in, double half_life, int64_t pcs, const torch::Tensor& pca_rows, int64_t launch_cells,
    int64_t target_block, int64_t own_block, bool resident, int64_t gene_block, int64_t device_index) {
    TORCH_CHECK_VALUE(counts.dim() == 3 && counts.is_contiguous(), "counts must be a contiguous (cells, time, genes) "
                      "tensor");
    TORCH_CHECK_VALUE(correlation.is_cuda() && correlation.dim() == 2 && correlation.get_device() == device_index,
                      "correlation must be a matrix on the CUDA device of the call");
    TORCH_CHECK_VALUE(!counts.is_cuda() || counts.get_device() == device_index,
                      "CUDA counts must be on the device of the call");
    // (every kernel of the call runs on this device: the guard makes it current for the whole call, and the ATen
    // operations of the driver restore it)
    const c10::cuda::CUDAGuard guard{static_cast<c10::DeviceIndex>(device_index)};
    mgte_p_cuda::CudaBackend backend{at::Device(at::kCUDA, int(device_index)),
                                     c10::cuda::getCurrentCUDAStream(int(device_index)).stream()};
    auto rows = pca_rows.to(at::kCPU, at::kLong).contiguous();
    std::vector<int64_t> pca(rows.data_ptr<int64_t>(), rows.data_ptr<int64_t>() + rows.numel());
    const bool filtered = half_life > 0.0;
    // (the exp of the package, the same bits on every host, as the scores and TNX-mHTE)
    const double decay = filtered ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
    at::Tensor tested;
    const gaussian_te::mgte_p::Plan plan{launch_cells, target_block, own_block, resident, gene_block};
    auto result = gaussian_te::mgte_p::run(backend, counts, sources, correlation, tau, burn_in, decay, filtered, pcs,
                                           pca, plan, &tested);
    GTE_CUDA_CHECK(cudaStreamSynchronize(backend.stream));
    return {std::get<0>(result), tested, std::get<1>(result)};
}

// The setup that the scores of a call (multivariate) take and keep, made before the plan of the p-values reads the
// free memory, so that the plan counts it: the kernels of the scores (for the type of the counts and of the outputs)
// and of the p-values loaded on the device, and a cuBLAS handle for the products of the call with its first product,
// taken from the pool of the device or made and put there (the scores then take it from the pool). Returns whether
// a handle was made (multivariate_p_values_drop_handle destroys it when the call refuses before its scores) and the
// local memory of a thread stack that the kernels of the scores take at their launch.
std::vector<int64_t> multivariate_p_values_setup(const torch::Tensor& counts, bool output_float64, bool gemm_float32,
                                                 int64_t n_pc, bool exact_form, int64_t device_index) {
    const int device = int(device_index);
    const c10::cuda::CUDAGuard guard{static_cast<c10::DeviceIndex>(device_index)};
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index)).stream();
    const unsigned products = multivariate_blas_products(gemm_float32, int(n_pc), exact_form);
    // (the most that the setup takes: a new handle when the pool has none, with the first allocation of the process
    // and the code of cuBLAS under eager loading, and the rest of the setup; multivariate_setup_bound)
    const size_t bound = multivariate_setup_bound(device, 0, !MultivariateBlas::available(device),
                                                  multivariate_first_allocation(device),
                                                  multivariate_eager_need(device, products));
    try {
        const size_t stack = multivariate_load_kernels(counts.scalar_type(), output_float64 ? at::kDouble : at::kFloat,
                                                       gemm_float32);
        (void)multivariate_p_values_load(device_index);
        const bool made = [&] {
            MultivariateBlas blas(device, stream, products);
            if (blas.made()) multivariate_blas_first_products(blas.handle, stream);
            blas.keep();
            return blas.made();
        }();
        // the unused cached memory back to the device, so that the outputs of the scores (their first buffers) take
        // segments of their own sizes, as the plan of the p-values counts them
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        c10::cuda::CUDACachingAllocator::emptyCache();
        // (whether a handle was made, and the local memory that the kernels of the scores take at their launch)
        return {int64_t(made), int64_t(multivariate_local_bytes(device, stack))};
    } catch (const c10::Error& error) {
        const std::string text = error.what();
        if (dynamic_cast<const c10::OutOfMemoryError*>(&error) == nullptr && text.find("out of memory") ==
                std::string::npos && text.find("no device memory") == std::string::npos)
            throw;
        (void)cudaGetLastError();
        size_t free_bytes = 0, total_bytes = 0;
        (void)cudaMemGetInfo(&free_bytes, &total_bytes);
        TORCH_CHECK_VALUE(false, "the TNX-mGTE p-values: the setup that the scores keep (their kernels and a cuBLAS "
                          "handle with its workspace) needs up to ", bound, " bytes of device memory before the plan "
                          "of the p-values, but ", free_bytes, " bytes are free on cuda:", device,
                          " (", multivariate_short_cause(error), ")");
    }
    return {0, 0};
}

// Destroys one cuBLAS handle of the pool of the device (the one that multivariate_p_values_setup made for a call that
// then refused before its scores), so that the call leaves the device memory as it found it. Returns whether one was
// there.
bool multivariate_p_values_drop_handle(int64_t device_index) {
    const c10::cuda::CUDAGuard guard{static_cast<c10::DeviceIndex>(device_index)};
    return MultivariateBlas::drop_one(int(device_index));
}
