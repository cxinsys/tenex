"""Cells with equal pseudotime must keep their input order (stable sort), so
that the aligned matrix, and hence TE, does not depend on the CPU or the NumPy
sorting algorithm."""
import numpy as np

from tenex.preprocess import align_data


def test_ties_keep_input_order():
    n_cells = 5000
    rng = np.random.default_rng(0)
    trj = rng.integers(0, 50, size=n_cells).astype(np.float32)   # many ties
    branch = np.ones(n_cells, dtype=int)
    exp = np.arange(n_cells, dtype=np.float32)[None, :].repeat(2, axis=0)
    aligned = align_data(exp, trj, branch)
    expected = np.lexsort((np.arange(n_cells), trj))             # ties by index
    np.testing.assert_array_equal(aligned[0], expected.astype(np.float32))
