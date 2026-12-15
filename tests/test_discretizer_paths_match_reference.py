"""Bins of the native and the PyTorch CUDA paths against the FastTENET/MATE discretizer source.

Every discretizer runs on both backends of ``TransferEntropyEngine.compute`` and is compared, after the
dense relabeling of each gene, with the MATE source (BSD 3-Clause) applied to the aligned (F-contiguous)
matrix that FastTENET passes to it. The input and those bins are stored in tests/data/mate_discretizer_reference.json.
"""

from __future__ import annotations
from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(importlib.util.find_spec("tenex._ext.native_pipeline") is None,
                       reason="the native CUDA extension is not installed"),
]

_WIDTH_METHODS = ("FSBW", "FSBW-L", "FSBW-R", "FSBW-B", "FSBW-I", "FSBW-T")
_COUNT_METHODS = ("FSBN", "FSBQ", "k-means", "log")
_KP_VALUES = (0.1, 0.5)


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



def _data():
    """Twelve genes of 151 cells, one 256-cell chunk of the scikit-learn Lloyd loop.

    Genes 0 to 5 hold a value on an FSBW edge that depends on the order of the std reduction (kp 0.1 and 0.5,
    without a shift, shifted left and shifted right). Gene 8 has values that are not integers, so the k-means
    centering depends on how its mean is summed. Gene 10 holds a value on a float32 FSBN edge (min 0 and max 441:
    with 28 FSBN bins the float32 edge 15 is 245.00002, so 245 stays in bin 15), and genes 9 and 11 have ties.
    """
    return np.ascontiguousarray(_stored_reference()["paths_data"])


def _reference(method, kp, num_bins):
    """The dense bins of the MATE discretizer source for this case."""
    return _stored_reference()[f"paths/{method}/{kp}/{num_bins}"].astype(np.int64)


def _cases():
    cases = [(method, kp, None) for method in _WIDTH_METHODS for kp in _KP_VALUES]
    cases += [
        (method, kp, num_bins)
        for method in _COUNT_METHODS
        for kp in _KP_VALUES
        for num_bins in (None, 28)
    ]
    return cases


@pytest.mark.parametrize("devices", [pytest.param([0], id="one_gpu"),
                                     pytest.param([0, 1], id="two_gpus", marks=pytest.mark.two_gpu)])
@pytest.mark.parametrize("backend", ["native", "torch"])
@pytest.mark.parametrize(("method", "kp", "num_bins"), _cases())
def test_bins_of_both_paths_match_fasttenet_source(method, kp, num_bins, backend, devices):
    import tenex as tnx

    if len(devices) > torch.cuda.device_count():
        pytest.skip("needs two GPUs")
    data = _data()
    if method == "FSBW-I":
        # Observations and midpoints interleave, so a short series keeps the dense bins within 255.
        data = np.ascontiguousarray(data[:, :61])
    if method == "log":
        # The logarithmic discretizer is defined for positive expression values.
        data = data - data.min() + np.float32(1.0e-3)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])

    def bins_of(selected_backend):
        result = _TransferEntropyEngine(data, names).compute(
            backend=selected_backend,
            accelerator="cuda",
            devices=devices,
            binning_method=method,
            kp=kp,
            num_bins=num_bins,
            coarsening=False,
        )
        return np.asarray(result.bins).astype(np.int64)

    bins = bins_of(backend)
    # The stored bins are compared on every host. The native backend gives them on every host, and the NumPy path
    # of the torch backend agrees with it on these data, also where NumPy evaluates log10, logspace and power with
    # other last bits than an AVX-512 host (on which the stored bins were made).
    expected = _reference(method, kp, num_bins)
    np.testing.assert_array_equal(bins.reshape(expected.shape), expected)
