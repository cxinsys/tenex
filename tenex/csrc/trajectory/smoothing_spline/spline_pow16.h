// Slingshot smoothing spline (df = 5).
//
// The single place that selects pow(16, y) for lambda(spar): lambda_pow16 calls
// tnx_traj::elem::pow16_ref(y, true) of elementary/elementary.h (a port of the Arm
// Optimized Routines pow; notice in that file).
#pragma once

#include "../elementary/elementary.h"  // tnx_traj::elem::pow16_ref

namespace tnx_traj {
namespace elem {}  // declared so that the using-directive below is always valid
namespace spline::detail {
using namespace ::tnx_traj::elem;  // finds tnx_traj::elem::pow16_ref
TNX_TRAJ_HD double lambda_pow16(double y) { return pow16_ref(y, true); }
}  // namespace spline::detail
}  // namespace tnx_traj
