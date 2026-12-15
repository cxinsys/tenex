// CUDA evaluation of the first principal component of a single-cluster Slingshot
// lineage (kernels: pc1_device.cuh, shared code: pc1_svd.h). The results stay on the
// device; the host reads one int32 status record (status bits, INFO, whether the first
// singular value is finite). Build with --fmad=false and without fast-math.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstddef>

#include "pc1.h"
#include "pc1_device.cuh"
#include "kernel_code.h"

namespace tnx_pt::slingshot_pc1 {

Pc1Tensors principal_component_cuda(const torch::Tensor& rows, bool full) {
    TORCH_CHECK(rows.is_cuda() && rows.dim() == 2, "the CUDA principal component needs CUDA rows");
    const c10::cuda::CUDAGuard guard(rows.device());
    const torch::Tensor x = rows.to(torch::kFloat64).contiguous();
    const idx n = x.size(0), p = x.size(1);
    const Plan plan = make_plan(n, p);
    TORCH_CHECK(plan.minmn <= kMaxMinDimension,
                "single-cluster Slingshot PC1: input outside the reproduced DGESDD domain");
    torch::Tensor buffer = torch::empty({device_buffer_doubles(plan, full)}, x.options());
    const DeviceBuffers b = bind_device_buffers(buffer.data_ptr<double>(), plan, full);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(run_on_device(plan, x.data_ptr<double>(), b, stream, full));
    const torch::Tensor record =
        torch::from_blob(&b.state->status, {3}, x.options().dtype(torch::kInt32)).to(torch::kCPU);
    const int32_t* values = record.data_ptr<int32_t>();
    raise_failure(values[0], values[1], values[2] != 0);
    double* base = buffer.data_ptr<double>();
    auto view = [&](double* pointer, int64_t count) {
        return buffer.narrow(0, static_cast<int64_t>(pointer - base), count);
    };
    Pc1Tensors out;
    out.standard_deviation = view(b.sdev, 1).reshape({}).clone();
    out.loading = view(b.loading, p).clone();
    if (full) {
        out.singular_values = view(b.singular, plan.minmn).clone();
        // VT is column-major (minmn x p): the row-major transpose of a p x minmn view.
        out.vt = view(b.vt, plan.minmn * p).view({p, plan.minmn}).t().contiguous();
    }
    return out;
}

TENEX_KERNEL_CODE_MODULE(finite_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace tnx_pt::slingshot_pc1
