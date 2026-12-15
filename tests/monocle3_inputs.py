"""Shared synthetic inputs for the Monocle 3 bitwise regression tests."""

import numpy as np

# (cos, sin) at 0, 2.1 and 4.2 radians in the reference inputs. Evaluating the
# functions on each platform can change a coordinate by one bit before the test.
_DIRECTIONS = np.array([
    [1.0, 0.0],
    [-0.5048461045998576, 0.8632093666488737],
    [-0.4902608213406994, -0.8715757724135882],
], dtype=np.float64)


def three_arms(n, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1, n)
    branch = rng.integers(0, 3, n)
    x = (10 * t)[:, None] * _DIRECTIONS[branch] + rng.normal(scale=0.3, size=(n, 2))
    clusters = 1 + 3 * branch + np.minimum((3 * t).astype(np.int64), 2)
    return x, clusters, int(np.argmin(t))
