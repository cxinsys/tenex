"""Floating-point sums in one order on every NumPy version: the pairwise sum of the whole vector.

np.add.reduce adds a contiguous float32 or float64 vector pairwise: a block of more than 128 values is its first half
(n / 2 rounded down to a multiple of 8) plus its second half, in the type of the values, and the sum is added to the
identity 0. NumPy 2.3 and later apply that recursion to the whole vector. NumPy 2.2 and earlier apply it to parts of
at most 8,192 values (the buffer of the iterator) and add the sums of the parts one after the other, so a vector of
more than 8,192 values can give other bits there. pairwise_sum gives the sum of the whole recursion on every NumPy
version: it follows the recursion down to blocks of at most 8,192 values and lets np.add.reduce sum each block, which
every version sums as one tree. These are the sums of the native code of TENEX (numpy_pairwise_sum and
numpy_pairwise_sum_pairs of the extensions) and of NumPy 2.3 and later.
"""

import numpy as np

# The largest block that np.add.reduce sums as one pairwise tree on every supported NumPy version (the buffer size of
# the iterator).
PAIRWISE_BLOCK = 8192


def pairwise_sum(values, term=None):
    """The pairwise sum of the whole vector (the module docstring) of the values in C order, or of term(values)
    (an elementwise function, evaluated on blocks of at most PAIRWISE_BLOCK values), in the type of the summed
    values: np.add.reduce of NumPy 2.3 and later for a contiguous float32 or float64 vector, bit for bit. A zero of
    either sign at a block changes no other sum, and the whole sum starts from the identity 0."""
    a = np.asarray(values).reshape(-1)

    def block(start, size):
        if size <= PAIRWISE_BLOCK:
            part = np.ascontiguousarray(a[start:start + size])
            return np.add.reduce(part if term is None else term(part))
        half = size // 2
        half -= half % 8
        left = block(start, half)
        return left.dtype.type(left + block(start + half, size - half))
    if a.size == 0:
        return np.add.reduce(a if term is None else term(a))
    total = block(0, a.size)
    return total.dtype.type(total.dtype.type(0.0) + total)


def row_pairwise_sums(matrix) -> np.ndarray:
    """pairwise_sum of each row of a 2-D array (np.add.reduce(matrix, axis=1) of NumPy 2.3 and later for a
    C-contiguous float32 or float64 matrix)."""
    m = np.asarray(matrix)
    return np.array([pairwise_sum(row) for row in m], dtype=m.dtype).reshape(m.shape[0])


def pairwise_moments(values):
    """(mean, standard deviation) of the values as values.mean() and values.std() (ddof 0) of NumPy 2.3 and later
    for a contiguous float32 or float64 vector, from pairwise_sum: the sum divided by the count in float64 and
    rounded to the type of the values, then the sum of the squared deviations from that mean (subtraction and
    square in the type of the values) divided the same way, and its square root. Values of another type are taken
    as float64. No values: NaN (a division of 0 by 0)."""
    a = np.asarray(values).reshape(-1)
    if a.dtype not in (np.float32, np.float64):
        a = a.astype(np.float64)
    kind = a.dtype.type
    count = np.float64(a.size)
    mean = kind(np.float64(pairwise_sum(a)) / count)

    def squared(part):
        deviation = part - mean
        deviation *= deviation
        return deviation
    std = np.sqrt(kind(np.float64(pairwise_sum(a, squared)) / count))
    return mean, std
