// Build wrapper (TENEX): compiles the device file trajectory/curve/curve_projection.cu as
// its own translation unit. The wrapper only gives the object a name distinct from the
// host file trajectory/curve/curve_projection.cpp (both would otherwise compile to the
// same object name). Device flags: --fmad=false, -DTNX_TRAJ_WITH_CUDA.
#include "trajectory/curve/curve_projection.cu"
#include "kernel_stack.h"
namespace tnx_traj::curve {
// (the kernels of this module, whose stack growth the plans of the pseudotime extension count: kernel_stack.h; those
// of the projection only in the stages that launch them, kernel_stack_stage.h)
TENEX_KERNEL_STACK_MODULE(merge_pass_kernel);
#define TNX_PROJECT_GROUP(D_) TENEX_KERNEL_STACK_GROUP(project_kernel<D_>, tenex_stack::groups::kCurveProjection);
TNX_PROJECT_GROUP(0) TNX_PROJECT_GROUP(1) TNX_PROJECT_GROUP(2) TNX_PROJECT_GROUP(3) TNX_PROJECT_GROUP(4)
TNX_PROJECT_GROUP(5) TNX_PROJECT_GROUP(6) TNX_PROJECT_GROUP(7) TNX_PROJECT_GROUP(8) TNX_PROJECT_GROUP(9)
TNX_PROJECT_GROUP(10) TNX_PROJECT_GROUP(11) TNX_PROJECT_GROUP(12) TNX_PROJECT_GROUP(13) TNX_PROJECT_GROUP(14)
TNX_PROJECT_GROUP(15) TNX_PROJECT_GROUP(16)
#undef TNX_PROJECT_GROUP
}  // namespace tnx_traj::curve
