"""The shrinkage profile of the Slingshot curve stage: computed default and supplied profiles."""

import hashlib

import numpy as np
import pytest
import torch

import tenex.pseudotime as tp
from tenex.pseudotime._ext import ext

# SHA-256 of the 512 computed survival values (little-endian float64).
COMPUTED_PROFILE_SHA256 = "271cdd107aa76c2c500e61dcb9a4aae884eae296d5e9f862a64258cf73fe9059"
ARRAYS = ("weights", "curves", "raw_pseudotime", "averaged_pseudotime", "probability_weights",
          "squared_projection_distances")


def _branching_data():
    # Two lineages that share three clusters, so that the shrinkage of nested lineages acts.
    rng = np.random.default_rng(7)
    centers = np.array([[0, 0], [2, 0], [4, 0], [6, 1.5], [6, -1.5], [8, 3], [8, -3]], dtype=float)
    x = np.concatenate([rng.normal(scale=0.6, size=(40, 2)) + center for center in centers])
    return x, np.repeat(np.arange(7), 40)


def _run(device, profile):
    x, labels = _branching_data()
    pseudotime, details = tp.slingshot(x, labels, start_cluster=0, device=device, return_details=True,
                                       shrinkage_profile=profile)
    arrays = {"pseudotime": pseudotime.cpu().numpy()}
    arrays.update({name: details[name].cpu().numpy() for name in ARRAYS})
    return arrays, details["shrinkage_profile"]


def _same_bits(first, second):
    return first.keys() == second.keys() and all(
        first[name].shape == second[name].shape
        and np.array_equal(first[name].view(np.uint64), second[name].view(np.uint64)) for name in first)


def test_computed_profile_is_a_survival_function():
    table = ext().slingshot_shrinkage_profile_native().numpy()
    survival, unit_grid = table[0], table[1]
    assert hashlib.sha256(survival.astype("<f8").tobytes()).hexdigest() == COMPUTED_PROFILE_SHA256
    assert survival[0] == 1.0 and survival[-1] == 0.0
    assert np.all(survival[1:] <= survival[:-1])
    assert unit_grid[0] == 0.0 and unit_grid[-1] == 1.0 and np.all(np.diff(unit_grid) > 0)


def test_default_profile_is_recorded_and_equals_the_supplied_computed_values(tmp_path):
    default, record = _run("cpu", None)
    assert record == "computed"
    values = ext().slingshot_shrinkage_profile_native().numpy()[0]
    supplied, supplied_record = _run("cpu", values)
    assert supplied_record == "sha256:" + COMPUTED_PROFILE_SHA256
    assert _same_bits(default, supplied)
    path = tmp_path / "profile.npy"
    np.save(path, values)
    from_file, file_record = _run("cpu", str(path))
    assert file_record == supplied_record and _same_bits(default, from_file)


def test_supplied_profile_is_used():
    default, _ = _run("cpu", None)
    linear, record = _run("cpu", np.linspace(1.0, 0.0, 512))
    expected = hashlib.sha256(np.linspace(1.0, 0.0, 512).astype("<f8").tobytes()).hexdigest()
    assert record == "sha256:" + expected
    assert not _same_bits(default, linear)


@pytest.mark.parametrize(("profile", "error", "message"), [
    (np.ones(511), ValueError, "512 values"),
    (np.ones((2, 256)), ValueError, "512 values"),
    (np.full(512, np.nan), ValueError, "finite"),
    (np.full(512, 1.5), ValueError, r"\[0, 1\]"),
    (np.linspace(0.0, 1.0, 512), ValueError, "must not increase"),
    (np.ones(512, dtype=bool), TypeError, "real numbers"),
    (np.full(512, "a"), TypeError, "real numbers"),
    ("profile.txt", ValueError, ".npy"),
])
def test_invalid_profiles_are_rejected(profile, error, message):
    x, labels = _branching_data()
    with pytest.raises(error, match=message):
        tp.slingshot(x, labels, start_cluster=0, device="cpu", shrinkage_profile=profile)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("profile", [None, np.linspace(1.0, 0.0, 512)], ids=["computed", "supplied"])
def test_cpu_and_cuda_give_identical_bits(profile):
    cpu, cpu_record = _run("cpu", profile)
    cuda, cuda_record = _run("cuda", profile)
    assert cpu_record == cuda_record
    assert _same_bits(cpu, cuda)
