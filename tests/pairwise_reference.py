"""The pairwise summation of a vector written out with elementwise float operations only, so that it does not depend
on np.add.reduce, whose order for a vector of more than 8,192 values depends on the NumPy version: the test reference
of tenex._pairwise_sum and of the native pairwise sums.

A block of at most 128 values is summed in 8 lanes (lane k adds the values k, k + 8, ...), the lanes are added as
((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)) and the values after the last multiple of 8 are added one after the other;
a block of fewer than 8 values is added one value after the other. A larger block is its first half (n / 2 rounded
down to a multiple of 8) plus its second half. The sum of the whole vector is added to 0. Every addition is rounded to
the type of the values."""

import numpy as np


def _block(a):
    kind = a.dtype.type
    n = a.size
    if n < 8:
        total = kind(-0.0)
        for value in a:
            total = kind(total + value)
        return total
    lanes = a[:8].copy()
    stop = n - n % 8
    for start in range(8, stop, 8):
        lanes = lanes + a[start:start + 8]
    total = kind(kind(kind(lanes[0] + lanes[1]) + kind(lanes[2] + lanes[3]))
                 + kind(kind(lanes[4] + lanes[5]) + kind(lanes[6] + lanes[7])))
    for value in a[stop:]:
        total = kind(total + value)
    return total


def _tree(a):
    if a.size <= 128:
        return _block(a)
    half = a.size // 2
    half -= half % 8
    return a.dtype.type(_tree(a[:half]) + _tree(a[half:]))


def reference_pairwise_sum(values):
    """The pairwise sum of the whole vector (C order), from 0, in the type of the values."""
    a = np.ascontiguousarray(values).reshape(-1)
    kind = a.dtype.type
    return kind(kind(0.0) + (_tree(a) if a.size else kind(0.0)))


def reference_blocked_sum(values, block=8192):
    """The pairwise sums of consecutive parts of ``block`` values added one after the other to 0: the order of
    np.add.reduce of NumPy 2.2 and earlier for a contiguous vector."""
    a = np.ascontiguousarray(values).reshape(-1)
    kind = a.dtype.type
    total = kind(0.0)
    for start in range(0, a.size, block):
        total = kind(total + _tree(a[start:start + block]))
    return total


def reference_moments(values, total=reference_pairwise_sum):
    """(mean, standard deviation, ddof 0) of float32 or float64 values from the sums ``total``: the sum divided by
    the count in float64 and rounded to the type of the values, the sum of the squared deviations from that mean
    divided the same way, and its square root."""
    a = np.ascontiguousarray(values).reshape(-1)
    kind = a.dtype.type
    count = np.float64(a.size)
    mean = kind(np.float64(total(a)) / count)
    deviation = a - mean
    deviation = deviation * deviation
    return mean, np.sqrt(kind(np.float64(total(deviation)) / count))
