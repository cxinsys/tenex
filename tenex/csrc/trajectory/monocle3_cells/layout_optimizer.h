// The stochastic gradient descent of the UMAP layout of Monocle 3 1.4.27 reduce_dimension: serial in-place updates
// of binary32 coordinates in edge order, the negative samples of each epoch drawn from one PCG32 generator (the XSH-RR
// output of M. E. O'Neill's PCG family, 64-bit state, default increment) that a uniform of the Mersenne-Twister
// stream of the reference seeds at the start of the epoch.
//
// Host only, reentrant, never throws.
#pragma once

#include <cstdint>

#include "../common/traj_common.h"
#include "../reference_rng/reference_rng.h"
#include "embedding_graph.h"

namespace tnx_traj::mcells {

// The binary32 constants of the optimizer for the curve a, b (binary64).
struct CurveConstants {
    float a, b, attract, repulse;
    explicit CurveConstants(double a64 = kCurveA, double b64 = kCurveB, double gamma = 1.0);
};

// The PCG32 generator of one epoch.
class Pcg32 {
public:
    Pcg32(uint64_t seed);
    uint32_t next();
    uint32_t below(uint32_t bound);   // a draw in [0, bound) by rejection of the low remainder (bound >= 1)

private:
    uint64_t state_;
};

// The 64-bit seed of an epoch: the high word from the uniform u (trunc(u * (2^32 - 1))), the low word the edge
// count modulo 2^32.
uint64_t epoch_seed(double u, int64_t edges);

// The layout (head and tail coordinates move, `moves_tail` true) or the placement of new points into a fixed
// layout (only the head coordinates move; the tails and the negative samples read `fixed`). coords: n x 2 row-major
// binary32, moved in place; fixed: n_tail x 2 (the layout of the placement, nullptr for the layout itself, where
// n_tail = n). One uniform of `rng` is drawn before the first epoch and one at the start of every epoch.
struct OptimizeSettings {
    int64_t n_epochs = 0;
    double initial_alpha = 1.0;
    int negative_sample_rate = 5;
};
Status optimize_layout(float* coords, int64_t n, const float* fixed, int64_t n_tail, const EdgeList& edges,
                       const CurveConstants& curve, const OptimizeSettings& settings,
                       reference_rng::RngState* rng);

}  // namespace tnx_traj::mcells
