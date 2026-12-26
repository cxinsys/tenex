"""Portable inputs for tests that compare every output bit.

Seeds alone do not fix the last bits of NumPy's normal tail (log1p)
or trigonometric functions. Keep the affected input vectors, never model
outputs, and verify the whole reconstructed DGESDD matrix. To regenerate
on x86-64 Linux with glibc 2.39 and FMA, run
`NPY_DISABLE_CPU_FEATURES=AVX512F python -m tests._trajectory_inputs`
from the checkout with the installed package available. Use scalar libm
for sin and cos. Recheck against the unchanged output hashes afterwards.
"""
from pathlib import Path
import hashlib
import math

import numpy as np


_FILE = Path(__file__).with_name("data") / "trajectory_inputs.npz"


def vector(name):
    with np.load(_FILE, allow_pickle=False) as inputs:
        return inputs[name]


def _normal(shape):
    rows, cols = shape
    return np.random.default_rng(rows * 7919 + cols).normal(size=shape)


def _sha(x):
    return hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()


def pc1_input(shape):
    key = "normal_%d_%d" % shape
    x = _normal(shape)
    x[np.abs(x) >= 3.5] = vector(key)
    assert _sha(x) == vector(key + "_sha")
    return x


def generate(cases):
    data = {}
    for shape, _ in cases:
        key = "normal_%d_%d" % shape
        x = _normal(shape)
        data[key] = x[np.abs(x) >= 3.5]
        data[key + "_sha"] = _sha(x)
    t = np.random.default_rng(20261013).uniform(0, 4, 80)
    data["single"] = list(map(math.sin, t))
    data["curve_151"] = list(map(math.sin, np.pi * np.linspace(0, 1, 151)))
    for n, seed in ((1200, 7), (2500, 7), (5000, 31)):
        t = np.random.default_rng(seed).uniform(0, 1, n)
        data[f"branch_{n}"] = list(map(math.sin, 3.0 * t))
    np.savez_compressed(_FILE, **data)


if __name__ == "__main__":
    from .test_slingshot_covariance_reference import _DGESDD_PC1_SHA256

    generate(_DGESDD_PC1_SHA256)
