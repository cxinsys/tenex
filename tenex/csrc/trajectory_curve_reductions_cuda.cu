// Build wrapper (TENEX): compiles the device file trajectory/curve/curve_reductions.cu as
// its own translation unit. The wrapper only gives the object a name distinct from the
// host file trajectory/curve/curve_reductions.cpp (both would otherwise compile to the
// same object name). Device flags: --fmad=false, -DTNX_TRAJ_WITH_CUDA.
#include "trajectory/curve/curve_reductions.cu"
#include "kernel_code.h"

// (the module of this file, for the preload of its code, kernel_code.h)
TENEX_KERNEL_CODE_MODULE(tnx_traj::curve::mean_kernel);
