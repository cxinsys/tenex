"""Tests against the FastTENET/MATE discretizer source.

The expected values are those of the MATE discretizer source (BSD 3-Clause) for the input stored with them in
tests/data/mate_discretizer_reference.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tenex.fasttenet_discretizer import discretize as reference_discretize
from tenex.preprocess import discretize


REFERENCE = Path(__file__).resolve().parent / "data" / "mate_discretizer_reference.json"


def _stored_reference():
    """The arrays of tests/data/mate_discretizer_reference.json (float32 arrays are stored as their uint32 bits)."""
    with open(REFERENCE, encoding="utf-8") as handle:
        stored = json.load(handle)
    arrays = {}
    for name, entry in stored.items():
        if entry["dtype"] == "float32":
            arrays[name] = np.asarray(entry["bits"], dtype=np.uint32).view(np.float32).reshape(entry["shape"])
        else:
            arrays[name] = np.asarray(entry["values"], dtype=entry["dtype"]).reshape(entry["shape"])
    return arrays


def _reference(name):
    return _stored_reference()[name]


def _data():
    """Six genes of 127 cells (log-normal values of seed 1729, with ties and repeated quantile edges in genes 0
    and 1, no constant row)."""
    return np.ascontiguousarray(_reference("parity_data"))


@pytest.mark.parametrize(
    "method",
    ["fsbw", "fsbw-l", "fsbw-r", "fsbw-b", "fsbw-i", "fsbw-t", "fsbn", "fsbq", "k-means", "log"],
)
def test_python_port_matches_vendored_source(method):
    """Python port against the MATE discretizer source, applied to the F-contiguous aligned matrix that the cell
    selection and reordering of FastTENET produce."""
    data = _data()
    expected_values = _reference(f"parity/{method}/values")
    expected_counts = _reference(f"parity/{method}/counts")
    actual_values, actual_counts = reference_discretize(data, method)

    np.testing.assert_array_equal(actual_values, expected_values)
    np.testing.assert_array_equal(actual_counts, expected_counts)


@pytest.mark.parametrize("method", ["fsbn", "fsbq", "k-means", "log"])
def test_fixed_num_bins_matches_vendored_binning_family(method):
    """Fixed bin count against the MATE discretizer family ({"num_bins": 4})."""
    data = _data()
    expected_values = _reference(f"parity_num_bins_4/{method}/values")
    expected_counts = _reference(f"parity_num_bins_4/{method}/counts")
    actual_values, actual_counts = reference_discretize(data, method, num_bins=4)

    np.testing.assert_array_equal(actual_values, expected_values)
    np.testing.assert_array_equal(actual_counts, expected_counts)


def test_fsbw_i_preserves_float_partition_before_dense_relabeling():
    data = _data()
    raw, _ = reference_discretize(data, "fsbw-i")
    assert raw.dtype == np.float32
    assert np.any(raw != np.floor(raw))

    dense, _, _, n_per_var = discretize(
        data,
        method="fsbw-i",
        device=torch.device("cpu"),
        binning_backend="numpy",
    )
    assert dense.dtype in {torch.int8, torch.int16, torch.int32}
    for gene in range(data.shape[0]):
        assert int(n_per_var[gene]) == np.unique(raw[gene]).size


@pytest.mark.parametrize(
    "method",
    ["fsbw", "fsbw-l", "fsbw-r", "fsbw-b", "fsbw-i", "fsbw-t",
     "fsbn", "fsbq", "k-means", "log"],
)
def test_reference_is_layout_independent_and_matches_fasttenet_alignment(method):
    data = _data()
    c_order = np.ascontiguousarray(data)
    f_order = np.asfortranarray(data)

    c_values, c_counts = reference_discretize(c_order, method)
    f_values, f_counts = reference_discretize(f_order, method)

    np.testing.assert_array_equal(c_values, f_values)
    np.testing.assert_array_equal(c_counts, f_counts)



def test_log_decade_boundaries_are_dispatch_independent():
    decade = np.float32(1.0e-3)
    data = np.asarray([[
        np.nextafter(decade, np.float32(0.0)),
        decade,
        np.nextafter(decade, np.float32(np.inf)),
        np.float32(0.2),
        np.float32(0.3),
        np.float32(1.0),
        np.float32(10.0),
    ]], dtype=np.float32)

    values, counts = reference_discretize(data, "log", num_bins=4)

    np.testing.assert_array_equal(values[..., 0], [[1, 1, 1, 2, 3, 3, 4]])
    np.testing.assert_array_equal(counts, [4])
