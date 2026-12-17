"""Numerical regression against stored Slingshot 2.20.0 reference values.

The reference files are not part of the source distribution. The pytest option --reference-data
names the directory that holds them (slingshot_api_reference/reference.json,
slingshot_curve_options_reference.json and the stored reference shrinkage profile
slingshot_shrinkage_profile_reference.npy, passed as shrinkage_profile); the module is
skipped when it is not given.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import suite_options


REFERENCE_DATA = suite_options.REFERENCE_DATA
if not REFERENCE_DATA:
    pytest.skip("--reference-data (directory of the reference files) is not given",
                allow_module_level=True)
REFERENCE_PATH = Path(REFERENCE_DATA) / "slingshot_api_reference" / "reference.json"
REFERENCE = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
CURVE_OPTION_REFERENCE_PATH = Path(REFERENCE_DATA) / "slingshot_curve_options_reference.json"
CURVE_OPTION_REFERENCE = json.loads(
    CURVE_OPTION_REFERENCE_PATH.read_text(encoding="utf-8")
)


def _variant(fixture: str, variant: str) -> dict:
    return REFERENCE["fixtures"][fixture]["variants"][variant]


def _matrix(record: dict) -> np.ndarray:
    substitutions = {
        "NA": np.nan,
        "NaN": np.nan,
        "Inf": np.inf,
        "-Inf": -np.inf,
    }
    return np.asarray(
        [
            [substitutions.get(value, value) for value in row]
            for row in record["values"]
        ],
        dtype=np.float64,
    )


def _vector(record: dict) -> np.ndarray:
    substitutions = {
        "NA": np.nan,
        "NaN": np.nan,
        "Inf": np.inf,
        "-Inf": -np.inf,
    }
    return np.asarray(
        [substitutions.get(value, value) for value in record["values"]],
        dtype=np.float64,
    )


def _assert_finite_binary64_equal(
    actual: np.ndarray, expected: np.ndarray
) -> None:
    actual = np.ascontiguousarray(actual, dtype=np.float64)
    expected = np.ascontiguousarray(expected, dtype=np.float64)
    np.testing.assert_array_equal(actual.shape, expected.shape)
    actual_finite = np.isfinite(actual)
    expected_finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual_finite, expected_finite)
    np.testing.assert_array_equal(
        actual[actual_finite].view(np.uint64),
        expected[expected_finite].view(np.uint64),
    )


CASES = [
    (
        "hard_one_hot_equivalence",
        "hard_labels",
        "3565f283ba9f1b6e20d3fd738d66e3afbc2c47233a782e1873d258e7948a7549",
        {},
    ),
    (
        "approx_points_null_vs_n",
        "explicit_n",
        "19fbb0a2d09b6fef72a442f3795aace1fbe21e6c22af7ce6175529f3d9039077",
        {"approx_points": 36},
    ),
    (
        "allow_breaks_two_lineages",
        "allow_true",
        "f7b3062d1c96fcb459395cfdfda608bcf8c8d75fda2283c6a293af1b36772351",
        {"allow_breaks": True},
    ),
    (
        "allow_breaks_two_lineages",
        "allow_false",
        "73b52a4dec71fc24ee4d209c60b701eef687f7e87dff567a324c08686af5b6d6",
        {"allow_breaks": False},
    ),
    (
        "allow_breaks_nested_three_lineages",
        "allow_true",
        "606f8a46fb88ea1737cc7e442d697f1f2524567f1cc8681cf4c9b6a7ad449859",
        {"allow_breaks": True, "singular_policy": "regularized"},
    ),
    (
        "allow_breaks_nested_three_lineages",
        "allow_false",
        "ec740b529fc170dfd6d688d46635a864f0fc028dc456f50ea848616f9057cadc",
        {"allow_breaks": False, "singular_policy": "regularized"},
    ),
    (
        "reweight_reassign_cross",
        "reweight_false_reassign_false",
        "0a09eac1f01c8402e8f90f39707cb70642cbe45888fee22dd75ab1fc014fef6c",
        {"reweight": False, "reassign": False},
    ),
    (
        "reweight_reassign_cross",
        "reweight_false_reassign_true",
        "ef0687393ec8b693cec3442d3fe059d99d02f2af3ce075877c8f5f1c81cf0f5c",
        {"reweight": False, "reassign": True},
    ),
    (
        "reweight_reassign_cross",
        "reweight_true_reassign_false",
        "1c9144a7f110baba0900d2ad411a46c140e0f8f4cb8f59ea0174a81d152e4209",
        {"reweight": True, "reassign": False},
    ),
    (
        "reweight_reassign_cross",
        "reweight_true_reassign_true",
        "3565f283ba9f1b6e20d3fd738d66e3afbc2c47233a782e1873d258e7948a7549",
        {"reweight": True, "reassign": True},
    ),
]

CURVE_OPTION_CASES = [
    (
        "default",
        "4705a927b17c07d5ed03ed11cdbbe730e9834483d959d1c8146fd65545e0998a",
        {},
        5e-9,
    ),
    (
        "maxit_0",
        "19534458cf901edd76fc1a442d1c509384c5af8a4edf98f2d25d86454874b33a",
        {"max_iterations": 0},
        1e-12,
    ),
    (
        "stretch_3",
        "e4cadb2ea4d1ae150d75abe16fd1ce46ee48c4092777c450848e314db4f8cc39",
        {"stretch": 3.0},
        5e-9,
    ),
    (
        "tol_1e_8",
        "4705a927b17c07d5ed03ed11cdbbe730e9834483d959d1c8146fd65545e0998a",
        {"tol": 1e-8},
        5e-9,
    ),
    (
        "shrink_0",
        "820599ceebe2f60dc347b0987205bab19c2b6e84a6826453859cf82754a5abf0",
        {"shrink": 0.0},
        1e-7,
    ),
    (
        "shrink_0_25",
        "3edfae13d42a2387fcd225fef79f70d2b8de0cb4c4821283fc1f8ce264cce356",
        {"shrink": 0.25},
        5e-9,
    ),
    (
        "extend_n",
        "de602326791b64be9bf7ef9c1086b1e6812a4cba49039849881390bdee9c4350",
        {"extend": "n"},
        2e-8,
    ),
]


def test_full_api_reference_artifact_is_frozen() -> None:
    assert hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest() == (
        "523b56214963e1911011c9f8b4e00ac4c0ef1ff4490b1593362739f4f0a6a6c8"
    )


@pytest.mark.parametrize(
    ("fixture", "variant", "expected_hash", "overrides"),
    CASES,
    ids=[f"{fixture}-{variant}" for fixture, variant, _, _ in CASES],
)
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_native_slingshot_matches_frozen_reference(
    fixture: str,
    variant: str,
    expected_hash: str,
    overrides: dict,
    device: str,
    reference_shrinkage_profile,
) -> None:
    torch = pytest.importorskip("torch")
    from tenex import pseudotime as tp

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    case = _variant(fixture, variant)
    assert case["output_sha256"] == expected_hash

    data = _matrix(case["input"]["data"])
    labels = np.asarray(
        case["input"]["cluster_labels"]["value"]["values"], dtype=object
    )
    expected = case["output"]
    lineages = expected["lineages"]
    if lineages and isinstance(lineages[0], str):
        lineages = [lineages]

    arguments = {
        "start_cluster": lineages[0][0],
        "end_cluster": [lineage[-1] for lineage in lineages],
        "approx_points": None,
        "max_iterations": 4,
        "allow_breaks": True,
        "device": device,
        "return_details": True,
        "shrinkage_profile": reference_shrinkage_profile,
    }
    arguments.update(overrides)
    actual_pseudotime, details = tp.slingshot(data, labels, **arguments)

    expected_pseudotime = _matrix(expected["pseudotime"])
    expected_weights = _matrix(expected["curve_weights"])
    actual_pseudotime = actual_pseudotime.detach().cpu().numpy()
    actual_weights = details["weights"].detach().cpu().numpy()

    _assert_finite_binary64_equal(actual_pseudotime, expected_pseudotime)
    _assert_finite_binary64_equal(actual_weights, expected_weights)

    labels_by_code = [str(label) for label in details["cluster_labels"]]
    actual_lineages = []
    paths = details["lineage_cluster_codes"].detach().cpu().numpy()
    lengths = details["lineage_lengths"].detach().cpu().numpy()
    for path, length in zip(paths, lengths, strict=True):
        actual_lineages.append(
            [labels_by_code[int(code)] for code in path[: int(length)]]
        )
    assert actual_lineages == lineages

    expected_curves = np.stack(
        [_matrix(curve["s"]) for curve in expected["curves"]], axis=0
    )
    expected_distances = np.stack(
        [_vector(curve["distance"]) for curve in expected["curves"]], axis=1
    )
    expected_raw_pseudotime = np.stack(
        [_vector(curve["lambda"]) for curve in expected["curves"]], axis=1
    )
    expected_orders = np.stack(
        [
            np.asarray(curve["ord"]["values"], dtype=np.int64) - 1
            for curve in expected["curves"]
        ],
        axis=0,
    )
    actual_curves = details["curves"].detach().cpu().numpy()
    actual_distances = (
        details["squared_projection_distances"].detach().cpu().numpy()
    )
    actual_raw_pseudotime = details["raw_pseudotime"].detach().cpu().numpy()
    actual_orders = details["curve_orders"].detach().cpu().numpy()
    _assert_finite_binary64_equal(actual_curves, expected_curves)
    _assert_finite_binary64_equal(actual_distances, expected_distances)
    _assert_finite_binary64_equal(
        actual_raw_pseudotime, expected_raw_pseudotime
    )
    np.testing.assert_array_equal(actual_orders, expected_orders)
    assert actual_pseudotime.dtype == np.float64
    assert actual_weights.dtype == np.float64
    assert isinstance(details["n_iterations"], int)
    assert torch.isfinite(details["cluster_centers"]).all()


def test_curve_option_reference_artifact_is_frozen() -> None:
    assert hashlib.sha256(CURVE_OPTION_REFERENCE_PATH.read_bytes()).hexdigest() == (
        "1d63770d00b10be283904176c46d0e3f25af83f10bef7a9656a6d3fb3c9d8453"
    )


def test_nondefault_df_fails_closed_after_reference_tie_gate() -> None:
    pytest.importorskip("torch")
    from tenex import pseudotime as tp

    data = _matrix(CURVE_OPTION_REFERENCE["fixture"]["data"])
    labels = np.asarray(CURVE_OPTION_REFERENCE["fixture"]["labels"], dtype=object)
    with pytest.raises(
        NotImplementedError,
        match="only df=5 has passed the end-to-end Slingshot reference tests",
    ):
        tp.slingshot(
            data,
            labels,
            start_cluster="A",
            end_cluster=["D", "F"],
            df=7.0,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("case_name", "expected_hash", "overrides", "array_tolerance"),
    CURVE_OPTION_CASES,
    ids=[case_name for case_name, _, _, _ in CURVE_OPTION_CASES],
)
def test_nondefault_curve_options_match_reference(
    case_name: str,
    expected_hash: str,
    overrides: dict,
    array_tolerance: float,
    reference_shrinkage_profile,
) -> None:
    pytest.importorskip("torch")
    from tenex import pseudotime as tp

    case = CURVE_OPTION_REFERENCE["cases"][case_name]
    assert case["output_sha256"] == expected_hash
    data = _matrix(CURVE_OPTION_REFERENCE["fixture"]["data"])
    labels = np.asarray(CURVE_OPTION_REFERENCE["fixture"]["labels"], dtype=object)
    arguments = {
        "start_cluster": "A",
        "end_cluster": ["D", "F"],
        "approx_points": None,
        "max_iterations": 4,
        "allow_breaks": True,
        "device": "cpu",
        "return_details": True,
        "shrinkage_profile": reference_shrinkage_profile,
    }
    arguments.update(overrides)
    actual_pseudotime, details = tp.slingshot(data, labels, **arguments)
    output = case["output"]
    expected_pseudotime = _matrix(output["pseudotime"])
    expected_weights = _matrix(output["weights"])
    expected_curves = np.stack(
        [_matrix(curve["s"]) for curve in output["curves"]], axis=0
    )
    expected_distances = np.stack(
        [_vector(curve["distance"]) for curve in output["curves"]], axis=1
    )
    actual_pseudotime = actual_pseudotime.detach().cpu().numpy()
    actual_weights = details["weights"].detach().cpu().numpy()
    actual_curves = details["curves"].detach().cpu().numpy()
    actual_distances = (
        details["squared_projection_distances"].detach().cpu().numpy()
    )
    np.testing.assert_array_equal(
        np.isfinite(actual_pseudotime), np.isfinite(expected_pseudotime)
    )
    np.testing.assert_allclose(
        actual_pseudotime,
        expected_pseudotime,
        rtol=0,
        atol=array_tolerance,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        actual_weights, expected_weights, rtol=0, atol=2e-12
    )
    np.testing.assert_allclose(
        actual_curves, expected_curves, rtol=0, atol=array_tolerance
    )
    np.testing.assert_allclose(
        actual_distances, expected_distances, rtol=0, atol=array_tolerance
    )
