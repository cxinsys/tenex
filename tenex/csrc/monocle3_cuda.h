// The CUDA engine of the Monocle 3 device pipeline (monocle3_cuda.cu).
#pragma once

#include <c10/core/Device.h>

#include <memory>

#include "trajectory/monocle3_graph/monocle3_device.h"

namespace tnx_pt::monocle3_cuda {

// An engine on CUDA device `device` that works on the current stream of that device.
std::unique_ptr<tnx_traj::mgraph::device::Engine> make_engine(c10::DeviceIndex device);

}  // namespace tnx_pt::monocle3_cuda
