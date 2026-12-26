"""Failure-focused Slingshot 2.20.0 compatibility regressions.

The numerical reference values in this file are stored reference values of
Slingshot 2.20.0.  These tests intentionally distinguish the
validated numerical core from unimplemented upstream options; they do not
claim equivalence with every reference object API or smoother.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch


INVALID_DF_WARNING = (
    "smoothing spline: target df is larger than the number of distinct x "
    "values, the smoothing parameter is chosen by generalized "
    "cross-validation. Distinct x values: 4"
)
# A message recorded twice in one call is issued once with its count.
RECORDED_TWICE = " (recorded 2 times in this call)"


@pytest.fixture(scope="module")
def ext():
    from tenex.pseudotime._ext import ext as load
    return load()


def _hex64(values):
    return np.asarray(
        [float.fromhex(value) for value in values], dtype=np.float64
    )


def _bits(values):
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def _matching_warnings(caught, message):
    return [item for item in caught if str(item.message) == message]


def _spline_warnings(caught):
    # Every warning of the native smoothing spline starts with this prefix.
    return [item for item in caught if str(item.message).startswith("smoothing spline:")]


@pytest.mark.parametrize("observed", [None, 0, 1, 2, 3, 4, 5, 6, 7, 9])
def test_internal_abi_validator_rejects_missing_and_wrong_sentinels(observed):
    from tenex.pseudotime import _ext as loader

    module = SimpleNamespace()
    if observed is not None:
        module._tenex_pseudotime_abi = observed
    with pytest.raises(RuntimeError, match="incompatible TENEX pseudotime"):
        loader._validate_pseudotime_abi(module)


def test_internal_abi_validator_accepts_current_schema():
    from tenex.pseudotime import _ext as loader

    module = SimpleNamespace(
        _tenex_pseudotime_abi=loader._PSEUDOTIME_ABI,
        _tenex_torch_version=torch.__version__,
    )
    assert loader._validate_pseudotime_abi(module) is module


@pytest.mark.parametrize("observed", [None, 0])
def test_stale_aot_left_in_sys_modules_never_falls_back_to_jit(
    monkeypatch, hooks, observed
):
    from tenex.pseudotime import _ext as loader

    stale = SimpleNamespace()
    if observed is not None:
        stale._tenex_pseudotime_abi = observed
    old_cache = loader._module
    hooks(pseudotime_jit=None)
    monkeypatch.setitem(sys.modules, "tenex._ext.pseudotime_cpu", stale)
    def forbidden_jit():
        pytest.fail("AOT validation failure must not trigger JIT")
    monkeypatch.setattr(loader, "_jit", forbidden_jit)
    loader._module = None
    try:
        with pytest.raises(RuntimeError, match="incompatible TENEX pseudotime"):
            loader.ext("cpu")
        assert loader._module is None
        assert sys.modules["tenex._ext.pseudotime_cpu"] is stale
    finally:
        loader._module = old_cache


def test_checked_in_aot_is_current_or_fails_closed(tmp_path):
    """Exercise the real packaged SO separately from the injected ABI test: the module of the installed package
    (a wheel, or the extensions of an editable or in-place build of the source tree)."""

    import importlib.util

    spec = importlib.util.find_spec("tenex._ext.pseudotime_cpu")
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        pytest.skip("the CPU pseudotime extension is not installed")
    program = r"""
import importlib

from tenex.pseudotime import _ext as loader

aot = importlib.import_module("tenex._ext.pseudotime_cpu")
observed = getattr(aot, "_tenex_pseudotime_abi", None)
loader._module = None
def forbidden_jit():
    raise AssertionError("automatic JIT fallback")
loader._jit = forbidden_jit
if observed == loader._PSEUDOTIME_ABI:
    assert loader.ext("cpu") is aot
    print("current-aot")
else:
    try:
        loader.ext("cpu")
    except RuntimeError as error:
        assert "incompatible TENEX pseudotime" in str(error)
    else:
        raise AssertionError("stale AOT was accepted")
    print(f"stale-aot-rejected:{observed!r}")
"""
    environment = os.environ.copy()
    # The package that this test process imports, from a folder without a tenex source tree.
    environment["PYTHONPATH"] = str(Path(importlib.util.find_spec("tenex").origin).parents[1])
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (
        "current-aot" in completed.stdout
        or "stale-aot-rejected:" in completed.stdout
    )


def test_public_slingshot_rejects_complex_coordinates_before_cast():
    from tenex.pseudotime import slingshot

    coordinates = np.asarray(
        [[0.0 + 1.0j], [1.0 + 0.0j]], dtype=np.complex128
    )
    with pytest.raises(
        TypeError, match="data must contain real-valued coordinates"
    ):
        slingshot(
            coordinates,
            np.asarray(["A", "A"], dtype=object),
            device="cpu",
        )


_NX4_CASES = [
    (
        "unique",
        _hex64(["0x0p+0", "0x1p+0", "0x1p+1", "0x1.8p+1"]),
        np.column_stack(
            (
                _hex64(["0x0p+0", "0x1p+0", "0x1p+1", "0x1.8p+1"]),
                _hex64(
                    [
                        "0x0p+0",
                        "0x1.3333333333333p-2",
                        "-0x1.999999999999ap-3",
                        "0x1.999999999999ap-4",
                    ]
                ),
            )
        ),
        np.ones(4, dtype=np.float64),
        np.column_stack(
            (
                _hex64(
                    [
                        "0x1.2d5fdaff6808fp-52",
                        "0x1.ffffffffffffep-1",
                        "0x1.ffffffffffffdp+0",
                        "0x1.7ffffffffffffp+1",
                    ]
                ),
                _hex64(
                    [
                        "0x1.47ae14a26758ep-4",
                        "0x1.eb851fd8e9f32p-5",
                        "0x1.47ae1397426c5p-5",
                        "0x1.47ae1456bb5c9p-6",
                    ]
                ),
            )
        ),
    ),
    (
        "duplicate",
        _hex64(
            ["0x0p+0", "0x0p+0", "0x1p+0", "0x1p+1", "0x1.8p+1"]
        ),
        np.column_stack(
            (
                _hex64(
                    ["0x0p+0", "0x1p+1", "0x1p+0", "0x1p+1", "0x1.8p+1"]
                ),
                _hex64(
                    [
                        "0x0p+0",
                        "0x1.999999999999ap-3",
                        "0x1.3333333333333p-2",
                        "-0x1.999999999999ap-3",
                        "0x1.999999999999ap-4",
                    ]
                ),
            )
        ),
        _hex64(
            ["0x1p+0", "0x1.8p+1", "0x1p+1", "0x1p-1", "0x1p+2"]
        ),
        np.column_stack(
            (
                _hex64(
                    [
                        "0x1.3b13b296319bfp+0",
                        "0x1.3b13b296319bfp+0",
                        "0x1.c4ec4b87723fep+0",
                        "0x1.276274a538805p+1",
                        "0x1.6c4ec541daebfp+1",
                    ]
                ),
                _hex64(
                    [
                        "0x1.7a17a1428a355p-3",
                        "0x1.7a17a1428a355p-3",
                        "0x1.3e3a4a191cd48p-3",
                        "0x1.025cf26ae7f48p-3",
                        "0x1.8cff354dd97c1p-4",
                    ]
                ),
            )
        ),
    ),
]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("case_name", "spline_lambda", "response", "weights", "expected"),
    _NX4_CASES,
)
def test_nx4_gcv_matches_reference_bitwise(
    ext, device, case_name, spline_lambda, response, weights, expected
):
    del case_name
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = ext.slingshot_smoothing_spline_native(
            torch.from_numpy(spline_lambda).to(device),
            torch.from_numpy(response).to(device),
            torch.from_numpy(weights).to(device),
        ).cpu().numpy()
    np.testing.assert_array_equal(_bits(actual), _bits(expected))
    assert len(_matching_warnings(caught, INVALID_DF_WARNING + RECORDED_TWICE)) == 1


_ACTUAL_ERROR_X = np.asarray(
    [
        9.23895607403603e-32,
        8.08453311949405e-31,
        6.87185088605184e-16,
        8.4222484006081e-16,
        4.31065115518545e-15,
        2.40639882350183e-13,
        9.49961791370937e-09,
        2.12924346536606e-08,
        4.68794674326002e-08,
        1.8000883491249e-06,
        3.16560899294725e-06,
        2.81747985573943e-05,
        0.000404575906218254,
        0.000491765010553288,
        0.00534565294748561,
        0.153555308334696,
        0.348448686305103,
        1.0,
    ],
    dtype=np.float64,
)
_ACTUAL_ERROR_Y = np.asarray(
    [
        -0.572701512409502,
        1.00131157862434,
        1.52371355285244,
        0.137906547457545,
        0.705918527413398,
        2.01332777182663,
        2.57880785798143,
        0.270162374341582,
        -2.24251752992751,
        -0.132268376486859,
        -0.530678177166509,
        1.86949394785978,
        1.13116486617493,
        1.21363538440149,
        -0.242232979292785,
        0.707402774180503,
        -0.239652785493583,
        0.614344887313555,
    ],
    dtype=np.float64,
)[:, None]
_ACTUAL_ERROR_W = np.asarray(
    [
        2.53034621831623e23,
        0.0,
        4.23334199967708e-46,
        8.91796405818835e45,
        5.27069840060076e41,
        0.0,
        1.84276063842366e40,
        1.78627260309347e48,
        0.0,
        1.9082601247325e-48,
        3.26338130273578e-27,
        0.0,
        0.0,
        0.0,
        2.70709871270663e-42,
        1.3332846010833e28,
        28337008.3461629,
        385213223574.592,
    ],
    dtype=np.float64,
)
_ACTUAL_ERROR_EXPECTED = _hex64(
    [
        "0x1.13f9413c66501p-2",
        "0x1.13f9413c66501p-2",
        "0x1.13f9413c66525p-2",
        "0x1.13f9413c6652bp-2",
        "0x1.13f9413c665dfp-2",
        "0x1.13f9413c6954cp-2",
        "0x1.13f9430dcea22p-2",
        "0x1.13f9454f9047bp-2",
        "0x1.13f94a352125fp-2",
        "0x1.13fa99babfb29p-2",
        "0x1.13fb9f0ea7c71p-2",
        "0x1.140e5136b75b9p-2",
        "0x1.1527b351c38a5p-2",
        "0x1.1568e136be44ap-2",
        "0x1.239576731b979p-2",
        "0x1.6a30b24868f96p-1",
        "0x1.436013ad5af15p+0",
        "0x1.8f846d46f996ap+1",
    ]
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_actual_search_error_fails_closed(ext, device):
    # The banded factorization fails during the smoothing-parameter search for
    # this input. TENEX returns no fit and raises; the reference returns a fit here, so the
    # input is outside the supported scope.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="outside the supported reference scope"):
            ext.slingshot_smoothing_spline_native(
                torch.from_numpy(_ACTUAL_ERROR_X).to(device),
                torch.from_numpy(_ACTUAL_ERROR_Y).to(device),
                torch.from_numpy(_ACTUAL_ERROR_W).to(device),
            )
    assert not _spline_warnings(caught)


# This input is the decimal text of seeded RNG draws (seed 9401), stored in
# hexadecimal so that it round-trips exactly. The first prediction
# -0x1.75cad434478b9p-59 recorded for the unrounded draws does not hold for
# this input in the stored reference values. The input below has SHA-256
# e21c2c67a8c0d3d37b043d8fbbdbaebd37225c82da5b0af0d88750b15f1c1e70.
_LARGE_WARNING_X = _hex64(
    [
        "0x0.0p+0",
        "0x1.e6c25a7d8596ep-91",
        "0x1.361ba16117dcfp-86",
        "0x1.00333d6a4db53p-78",
        "0x1.a9c87414d9ba3p-74",
        "0x1.2f00900cc3efap-64",
        "0x1.5505d2edfa105p-62",
        "0x1.2cb404b213794p-61",
        "0x1.f46d1358f614ep-55",
        "0x1.c4cbaff434947p-54",
        "0x1.c5c378dfa834cp-50",
        "0x1.0491d9f9fb6e3p-47",
        "0x1.638cbe03a10d9p-39",
        "0x1.c5e528868eb4fp-35",
        "0x1.1aca4cbca4234p-34",
        "0x1.ca7b5975709dap-31",
        "0x1.4a4c70b5b5c16p-29",
        "0x1.354faa2b47e08p-22",
        "0x1.eb981b0c710e3p-22",
        "0x1.6aa1592ee3606p-15",
        "0x1.5bf3048891688p-13",
        "0x1.c952bcd5c821ap-8",
        "0x1.a804b52e7d449p-7",
        "0x1.7c5fb77a3284bp-3",
    ]
)
_LARGE_WARNING_Y = _hex64(
    [
        "-0x1.a2e57e04cb44ap-2",
        "0x1.d92f06e508739p+0",
        "-0x1.1813ac6844243p+0",
        "-0x1.088b1094bac1ep-1",
        "0x1.5b29746a13f64p-2",
        "-0x1.559e876f2210ep-2",
        "0x1.57fccbbe8364fp-1",
        "-0x1.ca5ee948e4601p-2",
        "-0x1.1e54724ebfaa9p-3",
        "-0x1.626256aa15da5p+0",
        "0x1.95508e73bd74fp-2",
        "0x1.715f4d2ba75f9p-1",
        "-0x1.62d43000fa7a8p-3",
        "-0x1.f94cbc57f705fp+0",
        "-0x1.268202e63825ap-1",
        "-0x1.b05158ca6c6dcp-3",
        "0x1.35f6e2cddfc14p-2",
        "0x1.b17c940fca212p-2",
        "0x1.1d06d120a20c3p+1",
        "-0x1.c2f249150191ap-2",
        "-0x1.114e80c1d1c0ep+0",
        "-0x1.f053453c399dfp-1",
        "-0x1.ff5f89afb4f87p-1",
        "-0x1.c76a614b8088ep-1",
    ]
)[:, None]
_LARGE_WARNING_W = _hex64(
    [
        "0x1.1faea4ccccd06p-592",
        "0x1.4de761f7ec44cp+225",
        "0x1.48d7077ffa7adp-216",
        "0x1.589e3e553306cp-7",
        "0x1.492f14465f418p+705",
        "0x1.8386e5c55b0a2p+269",
        "0x1.855a82814e779p-297",
        "0x0.0p+0",
        "0x1.41c68ddd49fedp+53",
        "0x1.15e07cf793c2bp+739",
        "0x0.0p+0",
        "0x1.acc363eb632d2p+251",
        "0x1.e6efb0c00907fp-809",
        "0x1.e76328dc85b38p+710",
        "0x0.0p+0",
        "0x1.b3c8f9b6f4156p+591",
        "0x0.0p+0",
        "0x0.0p+0",
        "0x1.3c539a0cc4285p+374",
        "0x1.0c9691daf60b0p+131",
        "0x1.0b2b3ad92e8a7p-225",
        "0x1.38d876a207bc2p+802",
        "0x1.4867f1971255ap-623",
        "0x1.fdecba60a0f63p-658",
    ]
)
_LARGE_WARNING_EXPECTED = _hex64(
    [
        "-0x1.75cad434478ccp-59",
        "-0x1.75cad434478ccp-59",
        "-0x1.75cad434478ccp-59",
        "-0x1.75cad434478ccp-59",
        "-0x1.75cad434478ccp-59",
        "-0x1.75cad434478aep-59",
        "-0x1.75cad4344784bp-59",
        "-0x1.75cad434477e4p-59",
        "-0x1.75cad43441815p-59",
        "-0x1.75cad4343c9c7p-59",
        "-0x1.75cad4339826bp-59",
        "-0x1.75cad43121cc5p-59",
        "-0x1.75cadc4a5130ep-59",
        "-0x1.77669edf13c62p-59",
        "-0x1.78e7c37f1c009p-59",
        "-0x1.c01da15eca51cp-55",
        "-0x1.3e5c4d6420f45p-50",
        "-0x1.04d9540bb61aap-29",
        "-0x1.05cbac38d57d9p-27",
        "-0x1.a45574af558d6p-8",
        "-0x1.518704febc624p-3",
        "-0x1.744a6020c08acp+3",
        "-0x1.96ce837b1873bp+3",
        "0x0p+0",
    ]
)


def test_large_warning_fixture_rejects_stale_rng_output():
    payload = (
        _LARGE_WARNING_X.astype("<f8").tobytes()
        + _LARGE_WARNING_Y[:, 0].astype("<f8").tobytes()
        + _LARGE_WARNING_W.astype("<f8").tobytes()
    )
    assert hashlib.sha256(payload).hexdigest() == (
        "e21c2c67a8c0d3d37b043d8fbbdbaebd37225c82da5b0af0d88750b15f1c1e70"
    )
    assert hashlib.sha256(
        _LARGE_WARNING_EXPECTED.astype("<f8").tobytes()
    ).hexdigest() == (
        "2c2741637db4db5d65fdc3f3fd65e560a4824d3ab49d1d9e2e625db4be6eb498"
    )
    stale_first = float.fromhex("-0x1.75cad434478b9p-59")
    assert _bits([stale_first])[0] != _bits(_LARGE_WARNING_EXPECTED)[0]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_large_spar_input_fails_closed(ext, device):
    # The reference returns a fit with a warning for this input. TENEX raises instead and
    # emits no smoothing-spline warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="outside the supported reference scope"):
            ext.slingshot_smoothing_spline_native(
                torch.from_numpy(_LARGE_WARNING_X).to(device),
                torch.from_numpy(_LARGE_WARNING_Y).to(device),
                torch.from_numpy(_LARGE_WARNING_W).to(device),
            )
    assert not _spline_warnings(caught)


_PUBLIC_PSEUDOTIME = _hex64(
    [
        "0x0p+0",
        "0x1.fcbd7c1370e7dp-1",
        "0x1.0078af7f63d6bp+1",
        "0x1.7fa80e80da34ap+1",
    ]
)
_PUBLIC_CURVE = np.asarray(
    [
        [
            float.fromhex("0x1.b2804ac324p-10"),
            float.fromhex("0x1.4ac4849cce33p-4"),
        ],
        [
            float.fromhex("0x1.fd7b4f743be3ap-1"),
            float.fromhex("0x1.ee7f958c0efbp-5"),
        ],
        [
            float.fromhex("0x1.00a12c265e6adp+1"),
            float.fromhex("0x1.44b39e00a0deap-5"),
        ],
        [
            float.fromhex("0x1.7fc9aff6af522p+1"),
            float.fromhex("0x1.3b5454af13b04p-6"),
        ],
    ],
    dtype=np.float64,
)
_PUBLIC_DISTANCE = _hex64(
    [
        "0x1.ab8d543374f14p-8",
        "0x1.d6a0fc2c2b8eap-5",
        "0x1.d6a0fc5937703p-5",
        "0x1.ab8d53ba046fp-8",
    ]
)
_PUBLIC_SMOOTHED = np.asarray(
    [
        [
            float.fromhex("0x1.b27ef9484f888p-10"),
            float.fromhex("0x1.4ac484b8834aep-4"),
        ],
        [
            float.fromhex("0x1.fd7b5012d5a0bp-1"),
            float.fromhex("0x1.ee7f9557f9394p-5"),
        ],
        [
            float.fromhex("0x1.00a12ca754f82p+1"),
            float.fromhex("0x1.44b39d5738771p-5"),
        ],
        [
            float.fromhex("0x1.7fc9b0cce70a8p+1"),
            float.fromhex("0x1.3b54527c4732cp-6"),
        ],
    ],
    dtype=np.float64,
)


PUBLIC_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


def test_public_four_cell_result_matches_reference_end_to_end(ext):
    del ext
    from tenex.pseudotime import slingshot

    coordinates = np.asarray(
        [[0.0, 0.0], [1.0, 0.3], [2.0, -0.2], [3.0, 0.1]],
        dtype=np.float64,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = slingshot(
            coordinates,
            np.asarray(["A", "A", "A", "A"], dtype=object),
            start_cluster="A",
            approx_points=False,
            max_iterations=1,
            device="cpu",
            return_result=True,
        )
    assert result.lineages == (("A",),)
    np.testing.assert_array_equal(
        _bits(result.pseudotime.detach().cpu().numpy()[:, 0]),
        _bits(_PUBLIC_PSEUDOTIME),
    )
    np.testing.assert_array_equal(
        _bits(result.raw_pseudotime.detach().cpu().numpy()[:, 0]),
        _bits(_PUBLIC_PSEUDOTIME),
    )
    np.testing.assert_array_equal(
        _bits(result.averaged_pseudotime.detach().cpu().numpy()),
        _bits(_PUBLIC_PSEUDOTIME),
    )
    expected_weights = np.ones(4, dtype=np.float64)
    np.testing.assert_array_equal(
        _bits(result.weights.detach().cpu().numpy()[:, 0]),
        _bits(expected_weights),
    )
    np.testing.assert_array_equal(
        _bits(result.probability_weights.detach().cpu().numpy()[:, 0]),
        _bits(expected_weights),
    )
    curve = result.curves[0]
    np.testing.assert_array_equal(
        _bits(curve.s.detach().cpu().numpy()), _bits(_PUBLIC_CURVE)
    )
    np.testing.assert_array_equal(
        _bits(curve.pseudotime.detach().cpu().numpy()),
        _bits(_PUBLIC_PSEUDOTIME),
    )
    np.testing.assert_array_equal(
        _bits(curve.weight.detach().cpu().numpy()),
        _bits(expected_weights),
    )
    np.testing.assert_array_equal(
        _bits(curve.squared_distance.detach().cpu().numpy()),
        _bits(_PUBLIC_DISTANCE),
    )
    np.testing.assert_array_equal(
        curve.order.detach().cpu().numpy(),
        np.arange(4, dtype=np.int64),
    )
    assert len(_matching_warnings(caught, INVALID_DF_WARNING + RECORDED_TWICE)) == 1
    assert result.warnings == ()


_ONE_CLUSTER_REFERENCE_HASHES = {
    4: {
        "pseudotime": "4f95175c182561abbd3885d158f12018ae1d8fc64c617602102ff75f7e709732",
        "weights": "c914e8188e43fff1c96e25283e15b252af0d9f39b469f2d1518915802c756d18",
        "curve": "33480146e4c4e4c92d28e69cfa132dba0720dfd94d7670ba7964859bf0e1aeb1",
        "distance": "ea270ad07e59bb2c760bd3d2daee2129862334f07cc465d55d3c12d4de7cdeb4",
    },
    24: {
        "pseudotime": "68e84742c47294537dd6026b1e449a2d24fb56320d936f4b32e28d6123da3587",
        "weights": "6ef38a009dcc7a3e6fe6efa83150e7db71ac83eb8a1d0a6ac6d3dab284863246",
        "curve": "0c79cba8ac6fa960e10b750667f8e7fec91c032d601c93bb2118eb1cb8f1ded4",
        "distance": "16d35655eaf18fdb933449d73fac615d7dee75ce464a630eb41ffb935d65ac23",
    },
    151: {
        "pseudotime": "511fc26c2b3a8a197628e0067e7b36b1f4f53684111e77dd358a12dd60cbb4e1",
        "weights": "8a654e484263efc753c0d62cfe6468cdf61c84e255dd749ed17ff44c2dc1b383",
        "curve": "a02bf80451a71a580634fd64bbf141a7d7d2c684f8aecf942eb08eff170959eb",
        "distance": "b2cf1fd21250f955941eb8b44185467dc194976eb3b58f24e581dfa12012c4ee",
    },
}


def _binary64_sha256(values):
    array = np.asarray(values, dtype="<f8")
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


@pytest.mark.parametrize("device", PUBLIC_DEVICES)
@pytest.mark.parametrize("n_cells", [4, 24, 151])
def test_public_single_cluster_matches_reference_raw_bits(
    ext, device, n_cells
):
    del ext
    from tenex.pseudotime import slingshot

    t = np.linspace(0.0, 1.0, n_cells, dtype=np.float64)
    from ._trajectory_inputs import vector
    curve = vector("curve_151") if n_cells == 151 else np.sin(np.pi * t)
    coordinates = np.column_stack((3.0 * t, curve + 0.1 * t * t))
    # Four cells have fewer distinct x values than the target df of the smoother.
    warns = (pytest.warns(UserWarning, match="target df is larger") if n_cells == 4
             else contextlib.nullcontext())
    with warns:
        result = slingshot(
            coordinates,
            np.asarray(["only"] * n_cells, dtype=object),
            start_cluster="only",
            end_cluster="only",
            approx_points=None,
            max_iterations=1,
            device=device,
            return_result=True,
        )
    expected = _ONE_CLUSTER_REFERENCE_HASHES[n_cells]
    assert _binary64_sha256(result.pseudotime[:, 0].cpu().numpy()) == expected["pseudotime"]
    assert _binary64_sha256(result.weights[:, 0].cpu().numpy()) == expected["weights"]
    assert _binary64_sha256(result.curves[0].s.cpu().numpy()) == expected["curve"]
    assert _binary64_sha256(result.curves[0].squared_distance.cpu().numpy()) == expected["distance"]


def test_public_single_cluster_omission_and_endpoint_bypass(ext):
    del ext
    from tenex.pseudotime import slingshot

    t = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    coordinates = np.column_stack((3.0 * t, np.sin(np.pi * t) + 0.1 * t * t))
    omitted = slingshot(
        coordinates,
        end_cluster="not-a-cluster",
        max_iterations=1,
        device="cpu",
        return_result=True,
    )
    explicit = slingshot(
        coordinates,
        np.asarray(["only"] * len(t), dtype=object),
        start_cluster="only",
        end_cluster="only",
        max_iterations=1,
        device="cpu",
        return_result=True,
    )
    np.testing.assert_array_equal(
        _bits(omitted.pseudotime.cpu().numpy()),
        _bits(explicit.pseudotime.cpu().numpy()),
    )
    assert omitted.lineages == (("1",),)


def test_public_explicit_none_is_not_the_omitted_cluster_argument(ext):
    del ext
    from tenex.pseudotime import slingshot

    with pytest.raises(ValueError, match="clusters=None is invalid"):
        slingshot(np.asarray([[0.0], [1.0]]), None, device="cpu")


@pytest.mark.parametrize("device", PUBLIC_DEVICES)
def test_four_cell_projection_primitive_matches_reference(ext, device):
    coordinates = torch.tensor(
        [[0.0, 0.0], [1.0, 0.3], [2.0, -0.2], [3.0, 0.1]],
        dtype=torch.float64,
        device=device,
    )
    smoothed = torch.from_numpy(_PUBLIC_SMOOTHED).to(device)
    projected, order, pseudotime, squared_distance = (
        ext.slingshot_project_native(coordinates, smoothed, 2.0)
    )
    np.testing.assert_array_equal(
        _bits(projected.cpu().numpy()), _bits(_PUBLIC_CURVE)
    )
    np.testing.assert_array_equal(
        order.cpu().numpy(), np.arange(4, dtype=np.int64)
    )
    np.testing.assert_array_equal(
        _bits(pseudotime.cpu().numpy()), _bits(_PUBLIC_PSEUDOTIME)
    )
    np.testing.assert_array_equal(
        _bits(squared_distance.cpu().numpy()), _bits(_PUBLIC_DISTANCE)
    )
