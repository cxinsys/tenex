// Compile the same CUDA operators into the native workflow dispatcher without
// a second Python module initializer.
#define TENEX_WORKFLOW_LINK
#include "network_deconvolution.cu"

#include "kernel_stack.h"
// (the kernels of this module, whose stack growth the plans of the native extension count: kernel_stack.h)
TENEX_KERNEL_STACK_MODULE(mask_kernel);
