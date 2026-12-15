"""Input-label identity and root/endpoint matching regressions (stored reference names)."""

import numpy as np
import pytest
import torch

import tenex.pseudotime as tp
from tenex.pseudotime import _slingshot as api


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("container", ["numpy", "torch"])
def test_string_root_matches_integer_labels(container):
    labels = np.array([7, 7, 2, 2, 8, 8], dtype=np.int64)
    if container == "torch":
        labels = torch.as_tensor(labels)
    _, names = api._cluster_codes(labels, torch.device("cpu"))
    assert api._label_positions(names, "7", "start_cluster", missing_ok=True) == [0]
    assert api._label_positions(names, ["8", 2, "8"], "end_cluster") == [2, 1]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("container", ["numpy", "torch"])
def test_float_labels_use_character_identity(container, device):
    labels = np.array([1, 1, .3, .1 + .2, .3, 2, -1.0000000000000002, -1])
    if container == "torch":
        labels = torch.as_tensor(labels, device=device)
    codes, names = api._cluster_codes(labels, torch.device(device))
    assert codes.cpu().tolist() == [0, 0, 1, 1, 1, 2, -1, -1]
    assert api._label_positions(names, "0.3", "start_cluster") == [1]
    assert len(names) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_numeric_string_options_preserve_full_public_outputs(device):
    rng = np.random.default_rng(5001)
    centers = np.array([[-3., 0.], [0., 0.], [3., 1.5], [3., -1.5]])
    x = np.concatenate([center + rng.normal(0, .12, (12, 2)) for center in centers])
    labels = np.repeat([7, 2, 8, 9], 12)
    numeric = tp.slingshot(x, labels, start_cluster=7, end_cluster=2,
                          max_iterations=2, device=device, return_result=True)
    character = tp.slingshot(x, labels, start_cluster="7", end_cluster="2",
                            max_iterations=2, device=device, return_result=True)
    assert numeric.lineages == character.lineages
    assert all(lineage[0] == 7 for lineage in character.lineages)
    for field in ("pseudotime", "weights", "raw_pseudotime", "averaged_pseudotime",
                  "probability_weights", "cluster_membership", "topology_centers"):
        torch.testing.assert_close(getattr(numeric, field), getattr(character, field),
                                   atol=0, rtol=0, equal_nan=True)
    for field in ("edges", "weights", "gains", "component_ids"):
        torch.testing.assert_close(getattr(numeric.mst, field), getattr(character.mst, field),
                                   atol=0, rtol=0, equal_nan=True)
    for first, second in zip(numeric.curves, character.curves, strict=True):
        for field in ("s", "order", "pseudotime", "weight", "squared_distance"):
            torch.testing.assert_close(getattr(first, field), getattr(second, field),
                                       atol=0, rtol=0, equal_nan=True)


def test_native_numeric_character_reference_examples():
    values = [0., -0., 1e4, 1e5, 100000, .001, .0001,
              .1 + .2, -1.0000000000000002, True, False,
              float.fromhex('-0x1.bdfb09c710e6bp-28'),
              np.nextafter(0., 1.), np.finfo(float).max, np.inf, -np.inf]
    assert api._label_keys(values) == [
        "0", "0", "10000", "1e+05", "100000", "0.001", "1e-04",
        "0.3", "-1", "TRUE", "FALSE", "-6.489872145821e-09",
        "4.94065645841247e-324", "1.79769313486232e+308", "Inf", "-Inf",
    ]


def test_numeric_endpoints_distinguish_integer_and_real_character_names():
    integer = np.array([100000, 2], dtype=np.int64)
    real = integer.astype(np.float64)
    assert api._label_positions(integer, "100000", "end_cluster") == [0]
    assert api._label_positions(real, "1e+05", "end_cluster") == [0]
    with pytest.raises(ValueError, match="not present"):
        api._label_positions(real, 100000, "end_cluster")


def test_rounded_reserved_label_cannot_create_an_observed_cluster():
    labels = np.array([-1.0000000000000002, -1.])
    with pytest.raises(ValueError, match="at least one observed"):
        api._cluster_codes(labels, torch.device("cpu"))


def test_unsupported_label_metadata_fails_explicitly():
    with pytest.raises(TypeError, match="real numbers"):
        api._label_keys([1 + 2j])


@pytest.mark.parametrize("device", DEVICES)
def test_membership_names_use_character_reserved_label(device):
    rng = np.random.default_rng(702)
    x = np.concatenate([rng.normal([center, 0.], .1, (12, 2))
                        for center in (-2., 0., 2.)])
    membership = np.repeat(np.eye(3), 12, axis=0)
    result = tp.slingshot(
        x, membership, cluster_names=[-1.0000000000000002, 1., 2.],
        start_cluster="1", max_iterations=0, device=device, return_result=True,
    )
    assert result.cluster_names == (1., 2.)
    assert result.lineages == ((1., 2.),)
    assert torch.count_nonzero(result.cluster_membership[:12]) == 0
    assert torch.count_nonzero(result.weights[:12]) == 0
    assert torch.isnan(result.pseudotime[:12]).all()


def _five_clusters():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, -5]], dtype=np.float64)
    codes = np.repeat(np.arange(5), 60)
    return centers[codes] + rng.standard_normal((300, 2)), codes


_WIDE_INTEGER_LABELS = {
    "int64_ten_to_15": lambda codes: codes.astype(np.int64) + 10**15,
    "int64_two_to_53": lambda codes: codes.astype(np.int64) + 2**53,
    "int64_negative": lambda codes: -(codes.astype(np.int64) + 2**53),
    "uint64_two_to_63": lambda codes: codes.astype(np.uint64) + np.uint64(2**63),
    "python_list": lambda codes: [int(code) + 2**53 for code in codes],
    "object_array": lambda codes: np.array([int(code) + 2**70 for code in codes], dtype=object),
    "torch_int64": lambda codes: torch.as_tensor(codes.astype(np.int64) + 2**53),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("form", sorted(_WIDE_INTEGER_LABELS))
def test_distinct_wide_integer_labels_are_distinct_clusters(form, device):
    x, codes = _five_clusters()
    labels = _WIDE_INTEGER_LABELS[form](codes)
    small = tp.slingshot(x, codes, device=device, return_result=True)
    wide = tp.slingshot(x, labels, device=device, return_result=True)
    assert tuple(wide.pseudotime.shape) == (300, 2)
    for field in ("pseudotime", "weights", "raw_pseudotime"):
        torch.testing.assert_close(getattr(wide, field), getattr(small, field),
                                   atol=0, rtol=0, equal_nan=True)
    # The lineages carry the original label values.
    originals = list(dict.fromkeys(labels.tolist() if hasattr(labels, "tolist") else labels))
    assert len(originals) == 5
    assert wide.lineages == tuple(
        tuple(originals[code] for code in lineage) for lineage in small.lineages)
    assert wide.cluster_names == tuple(originals)


def test_integer_label_text_is_exact_at_every_width():
    # Within 15 significant digits an integer keeps the text of the real of the same value.
    unchanged = [2**31 - 1, -2**31, 2**31, 2**40, 10**10, 3 * 10**9, 10**15, 10**30]
    assert api._label_keys(unchanged) == [
        "2147483647", "-2147483648", "2147483648", "1099511627776", "1e+10", "3e+09",
        "1e+15", "1e+30"]
    assert api._label_keys([float(value) for value in unchanged[2:]]) == [
        "2147483648", "1099511627776", "1e+10", "3e+09", "1e+15", "1e+30"]
    # An integer with more significant digits has its own digits.
    assert api._label_keys(
        [10**15 + 1, 2**53, 2**53 + 1, 2**63, 2**64 + 5, -(2**63) - 1, 10**30 + 1]) == [
        "1000000000000001", "9007199254740992", "9007199254740993", "9223372036854775808",
        "18446744073709551621", "-9223372036854775809", "1000000000000000000000000000001"]
    for base in (10**15, 9007199254740000, 2**53 - 10, 2**53, 10**16, 1234567890123456,
                 2**63, 2**64, 10**400):
        values = [base + offset for offset in range(-5, 6)]
        assert len(set(api._label_keys(values))) == len(values)
        assert len(set(api._label_keys([-value for value in values]))) == len(values)


@pytest.mark.parametrize("device", DEVICES)
def test_wide_integer_start_and_end_clusters_match_exactly(device):
    x, codes = _five_clusters()
    labels = codes.astype(np.int64) + 2**53
    small = tp.slingshot(x, codes, start_cluster=4, end_cluster=3, device=device,
                         return_result=True)
    for start, end in ((2**53 + 4, 2**53 + 3), (str(2**53 + 4), str(2**53 + 3)),
                       (np.int64(2**53 + 4), [np.int64(2**53 + 3)])):
        wide = tp.slingshot(x, labels, start_cluster=start, end_cluster=end, device=device,
                            return_result=True)
        torch.testing.assert_close(wide.pseudotime, small.pseudotime, atol=0, rtol=0,
                                   equal_nan=True)
        assert wide.lineages == tuple(
            tuple(int(code) + 2**53 for code in lineage) for lineage in small.lineages)
        assert all(lineage[0] == 2**53 + 4 for lineage in wide.lineages)
    # The neighboring integer is another cluster, not this one.
    with pytest.raises(ValueError, match="not present"):
        tp.slingshot(x, labels, end_cluster=2**53 + 5, device=device)


def test_floating_labels_keep_fifteen_significant_digits():
    x, codes = _five_clusters()
    labels = codes.astype(np.float64) + 1e15
    assert api._label_keys(labels[::60]) == ["1e+15"] * 5
    result = tp.slingshot(x, labels, device="cpu", return_result=True)
    assert tuple(result.pseudotime.shape) == (300, 1)
    assert result.cluster_names == (1e15,)
