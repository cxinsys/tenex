"""Focused checks for the diagnostic native Slingshot spline solver."""

from __future__ import annotations

import base64

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def ext():
    from tenex.pseudotime._ext import ext as load

    return load()
# Stored reference predictions of the smoothing spline for the deterministic fixture below.
# The raw little-endian float64 values are embedded so this focused regression
# has no reference runtime, network, or external reference-file dependency.
_NEAR_TIE_PREDICTION_BASE64 = """
J0arSmx68T+IUovupYvEv8znGsnalbI/FL1itWR68T/dnCQDKIvEv/mt3cVWlbI/HRCYqnd68T8IZKXPYozEvx3B
9s2glrI/+nstwFF68T/Yz6M27YnEvxeOxL0MlLI/GTAN2f2l7z+5yLYqPtaePzuzK2NgsZu/KXIaEeml7z9D0rjb
JtqeP5k6+Xhos5u/4tyMBB2m7z8WSLMgYdCePw/43UFUrpu/vec+HLWl7z+eGhOV7OOePyU2Fq58uJu/mVohvhlI
6j+utJ/4A9bLP+DuWW0LYL+/Vvt6AfZH6j9vDN4VfdbLP0qMIxeDYL+/x3hmWE9I6j8fo4VMTtXLP1EpCu5XX7+/
FBI2qJxH6j/Crmzeq9fLPzFRIz6uYb+/+pF+TAug4T/F+yiFlUvZPx3JpYI2PMq/xj4cZNaf4T+Fcca5zUvZP2q5
RvVlPMq/I9t6qFqg4T+iDQc2QUvZPwH2FVbvO8q/NXfFHVKf4T/wxNI8WkzZPyqoZ5LcPMq/bRikDG6AyD90OhsG
48rhP9xoZwuTytC/7VLbFG5/yD89/VKv+8rhP7zzLHGgytC/NTpV/+2ByD/DACAIvsrhP6btRvJ+ytC/iK0YJ+58
yD9hDAJWOcvhP8R7gu7BytC/4sKeSaEKyr/9Q42xXSTmP2Nt8FSfCdK/rjQsEKELyr98g2iccSTmP6zHPQKeCdK/
7hXLniEJyr8AYhDRPyTmP5tVWFChCdK/QAI7fiAOyr8mThNnoyTmPzx5ALKaCdK/ABXHbkrl4b/3L8SsqnXpP/Yr
lM528s+/DpXktX3l4b96atHHuHXpP1qQ/E1N8s+/tx9mg/3k4b8jIPSDlXXpP9hy0Q218s+/l9kI5v3l4b/u/OUK
3HXpP0q1qIjl8c+/TvsUKl646b93bT77pZLrPz16FbDZVcO/kEzo1Hm46b90dzCIrZLrP8dze7h/VcO/tcjEqDS4
6b9AApGnmpLrP9vOeqFgVsO/QYx2/b646b8Ru/JnwJLrP/Pmy8ieVMO/CwC5dgNU7L/ixAsfD2HsPxjQMHYl/Jo/
BC3jqAJU7L+6BDvpD2HsP12fI6OnAJs/x/xmqgRU7L/droTvDWHsP7Z5fUNi9Zo/eWrLowBU7L/DSBviEWHsP7MW
iDrtC5s/ow1EDSKi6b+BMVSmyO/rP5PItfWAQtI/fdxhQgii6b/C2G2Pw+/rP78vXdriQtI/0ofHvEii6b+MZHxI
0O/rP+uJoB/uQdI/RjpHxceh6b+917rVtu/rPzA8GJjXQ9I/hGXB7Yrw4r+ToPS0fonqP1MPromznOM/mY2i4mHw
4r/skYbSdYnqP0pQf53tnOM/7QYZfsjw4r/awYEIjInqP6SUMWxcnOM/CekKRvvv4r9dcDucX4nqP0vumc9+neM/
cEfC8lHG1L91+Y1KpKboPxuivriITe8/m8nt4vbF1L/LTo8qmqboPx7PYPrFTe8/VzOBitrG1L/x/4t6s6boP+FN
S9YsTe8/1ZtaOxPF1L/VpZLagKboPw47dh5fTu8/
"""


def _pathological_fixture():
    base = np.linspace(-0.2, 2.6, 12, dtype=np.float64)
    spline_lambda = np.repeat(base, 4)
    spline_lambda[1::4] += 2.0e-5
    spline_lambda[2::4] -= 3.0e-5
    spline_lambda[3::4] += 7.0e-5
    row = np.arange(spline_lambda.size, dtype=np.float64)
    response = np.column_stack(
        (
            np.cos(1.7 * spline_lambda) + 0.002 * row,
            np.sin(0.8 * spline_lambda) - 0.003 * row,
            0.12 * spline_lambda**3 - 0.4 * spline_lambda,
        )
    )
    weights = 0.2 + (row % 11) / 7.0
    weights[::9] = 0.0
    return spline_lambda, response, weights


def _near_tie_prediction():
    raw = base64.b64decode("".join(_NEAR_TIE_PREDICTION_BASE64.split()))
    return np.frombuffer(raw, dtype="<f8").reshape(48, 3)


def _hex64(values):
    return np.asarray([float.fromhex(value) for value in values], dtype=np.float64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_binary80_arithmetic_matches_x87_reference(ext):
    rng = np.random.default_rng(20261011)
    count = 8192
    left = np.ldexp(
        rng.uniform(1.0, 2.0, count),
        rng.integers(-1000, 1001, count),
    ).astype(np.float64)
    right = np.ldexp(
        rng.uniform(1.0, 2.0, count),
        rng.integers(-1000, 1001, count),
    ).astype(np.float64)
    left[rng.random(count) < 0.5] *= -1.0
    right[rng.random(count) < 0.5] *= -1.0
    edge = np.asarray(
        [
            np.nextafter(0.0, 1.0),
            np.finfo(np.float64).tiny,
            np.nextafter(1.0, 0.0),
            1.0,
            np.nextafter(1.0, 2.0),
            np.finfo(np.float64).max,
            -np.nextafter(0.0, 1.0),
            -np.finfo(np.float64).tiny,
        ],
        dtype=np.float64,
    )
    left[: edge.size] = edge
    right[: edge.size] = edge[::-1]

    cpu = ext.slingshot_ext80_arithmetic_native(
        torch.from_numpy(left), torch.from_numpy(right)
    ).numpy()
    cuda = ext.slingshot_ext80_arithmetic_native(
        torch.from_numpy(left).cuda(), torch.from_numpy(right).cuda()
    ).cpu().numpy()
    np.testing.assert_array_equal(cpu.view(np.uint64), cuda.view(np.uint64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_binary80_prefix_matches_x87_reference(ext):
    rng = np.random.default_rng(20261011)
    mantissas = rng.integers(
        0, np.uint64(1) << np.uint64(52), size=10000, dtype=np.uint64
    )
    values = (
        mantissas | (np.uint64(1023) << np.uint64(52))
    ).view(np.float64)
    values[1::7] *= -1.0
    values[2::11] = np.ldexp(values[2::11], -900)
    values[3::13] = np.ldexp(values[3::13], 900)

    cpu = ext.slingshot_ext80_prefix_native(
        torch.from_numpy(values.copy())
    ).numpy()
    cuda = ext.slingshot_ext80_prefix_native(
        torch.from_numpy(values.copy()).cuda()
    ).cpu().numpy()
    np.testing.assert_array_equal(cpu.view(np.uint64), cuda.view(np.uint64))


def test_banded_spline_matches_reference_with_near_ties_and_zero_weights(ext):
    """Predictions against the embedded stored reference values."""
    spline_lambda, response, weights = _pathological_fixture()
    actual = ext.slingshot_smoothing_spline_banded_native(
        torch.from_numpy(spline_lambda),
        torch.from_numpy(response),
        torch.from_numpy(weights),
    ).numpy()
    expected = _near_tie_prediction()

    assert np.isfinite(actual).all()
    maximum_difference_by_response = np.max(np.abs(actual - expected), axis=0)
    assert np.all(maximum_difference_by_response <= 1.0e-12), (
        maximum_difference_by_response
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_banded_spline_matches_cpu_reference_with_near_ties(ext):
    spline_lambda, response, weights = _pathological_fixture()
    cpu = ext.slingshot_smoothing_spline_native(
        torch.from_numpy(spline_lambda),
        torch.from_numpy(response),
        torch.from_numpy(weights),
    )
    cuda = ext.slingshot_smoothing_spline_native(
        torch.from_numpy(spline_lambda).cuda(),
        torch.from_numpy(response).cuda(),
        torch.from_numpy(weights).cuda(),
    ).cpu()

    assert torch.isfinite(cuda).all()
    np.testing.assert_allclose(
        cuda.numpy(), cpu.numpy(), rtol=0.0, atol=2.0e-9
    )


def test_banded_spline_uses_residual_corrected_mean_for_pooling(ext):
    # The spline pools x values by the codes rint((x - mean(x)) / 1e-4). With the
    # residual-corrected binary80 mean -0x1.103d8b9c00efep-1 (the mean of x in the
    # stored reference) the codes are [9267, -1388, -13886, -2823, 4416, 4415], so the
    # last two values stay separate. A mean whose binary80 sum is rounded to
    # float64 before the division gives 4415 twice and would pool them. The
    # expected fit is a stored reference value.
    spline_lambda = _hex64(
        [
            "0x1.9476201c16edfp-2",
            "-0x1.575467551c077p-1",
            "-0x1.eb9b70dfbcff8p+0",
            "-0x1.a0cba44fab288p-1",
            "-0x1.7155a1473f9c5p-4",
            "-0x1.7155a1473f9ccp-4",
        ]
    )
    response = np.asarray([0.0, 1.0, 2.0, 3.0, 10.0, -10.0])[:, None]
    weights = _hex64(
        [
            "0x1.6666666666666p-1",
            "0x1.3333333333333p+0",
            "0x1.999999999999ap-2",
            "0x1.8p+0",
            "0x1.ccccccccccccdp-1",
            "0x1.199999999999ap+0",
        ]
    )
    expected = _hex64(
        [
            "-0x1.a1cde1e35366ep-34",
            "0x1.0000001982185p+0",
            "0x1.00000001ffd35p+1",
            "0x1.7ffffff6684f7p+1",
            "-0x1.0000000192b19p+0",
            "-0x1.0000000192b19p+0",
        ]
    )
    reference_mean = float.fromhex("-0x1.103d8b9c00efep-1")
    reference_codes = np.rint((spline_lambda - reference_mean) / 1.0e-4)
    np.testing.assert_array_equal(
        reference_codes,
        np.asarray([9267.0, -1388.0, -13886.0, -2823.0, 4416.0, 4415.0]),
    )

    actual = ext.slingshot_smoothing_spline_banded_native(
        torch.from_numpy(spline_lambda),
        torch.from_numpy(response),
        torch.from_numpy(weights),
    ).numpy()[:, 0]
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_banded_spline_uses_residual_corrected_mean(ext):
    spline_lambda = _hex64(
        [
            "0x1.9476201c16edfp-2",
            "-0x1.575467551c077p-1",
            "-0x1.eb9b70dfbcff8p+0",
            "-0x1.a0cba44fab288p-1",
            "-0x1.7155a1473f9c5p-4",
            "-0x1.7155a1473f9ccp-4",
        ]
    )
    response = np.asarray([0.0, 1.0, 2.0, 3.0, 10.0, -10.0])[:, None]
    weights = _hex64(
        [
            "0x1.6666666666666p-1",
            "0x1.3333333333333p+0",
            "0x1.999999999999ap-2",
            "0x1.8p+0",
            "0x1.ccccccccccccdp-1",
            "0x1.199999999999ap+0",
        ]
    )
    expected = _hex64(
        [
            "-0x1.a1cde1e35366ep-34",
            "0x1.0000001982185p+0",
            "0x1.00000001ffd35p+1",
            "0x1.7ffffff6684f7p+1",
            "-0x1.0000000192b19p+0",
            "-0x1.0000000192b19p+0",
        ]
    )
    actual = ext.slingshot_smoothing_spline_native(
        torch.from_numpy(spline_lambda).cuda(),
        torch.from_numpy(response).cuda(),
        torch.from_numpy(weights).cuda(),
    ).cpu().numpy()[:, 0]
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-9)


def test_banded_spline_matches_reference_on_right_extrapolation(ext):
    # Stored reference values: the fit with df = 5 and pooling tolerance 1e-4,
    # predicted at x. The final two inputs have the same rounding code,
    # so the larger final value lies to the right of the pooled unique-x range.
    spline_lambda = _hex64(
        [
            "0x0p+0",
            "0x1.999999999999ap-3",
            "0x1.999999999999ap-2",
            "0x1.3333333333333p-1",
            "0x1.999999999999ap-1",
            "0x1p+0",
            "0x1.00014f8b588e3p+0",
        ]
    )
    response = np.column_stack(
        (
            _hex64(
                [
                    "0x1p+0",
                    "0x1.f9081b7261393p-1",
                    "0x1.d0cdaceecb4abp-1",
                    "0x1.8ab52de39cde6p-1",
                    "0x1.2c250fc2228e2p-1",
                    "0x1.78519ce90b2c6p-2",
                    "0x1.784b91e055f46p-2",
                ]
            ),
            _hex64(
                [
                    "0x0p+0",
                    "-0x1.26e978d4fdf3cp-4",
                    "-0x1.89374bc6a7efbp-4",
                    "-0x1.89374bc6a7ef8p-6",
                    "0x1.89374bc6a7efcp-3",
                    "0x1.3333333333333p-1",
                    "0x1.333a04121b558p-1",
                ]
            ),
        )
    )
    weights = _hex64(
        [
            "0x1p+0",
            "0x1.6666666666666p-1",
            "0x1.4cccccccccccdp+0",
            "0x1p-1",
            "0x1.999999999999ap+0",
            "0x1.ccccccccccccdp-1",
            "0x1.199999999999ap+0",
        ]
    )
    expected = np.column_stack(
        (
            _hex64(
                [
                    "0x1.008fbbd8f69d2p+0",
                    "0x1.f749878416ab7p-1",
                    "0x1.d0b351103672ap-1",
                    "0x1.8ac76f288fcbfp-1",
                    "0x1.2be513ba92a98p-1",
                    "0x1.78e6f0bdb653p-2",
                    "0x1.78e11363cf974p-2",
                ]
            ),
            _hex64(
                [
                    "-0x1.83c15deae548ap-10",
                    "-0x1.2723edcad604p-4",
                    "-0x1.8a02d40f89c02p-4",
                    "-0x1.9f01fbb682cb3p-6",
                    "0x1.958dce8051662p-3",
                    "0x1.315edd0a4c03fp-1",
                    "0x1.3164938656657p-1",
                ]
            ),
        )
    )
    reference_mean = float.fromhex("0x1.2492a9033ddf8p-1")
    reference_codes = np.rint((spline_lambda - reference_mean) / 1.0e-4)
    assert reference_codes[-2] == reference_codes[-1]
    assert spline_lambda[-1] > spline_lambda[-2]

    actual = ext.slingshot_smoothing_spline_banded_native(
        torch.from_numpy(spline_lambda),
        torch.from_numpy(response),
        torch.from_numpy(weights),
    ).numpy()
    assert np.isfinite(actual).all()
    maximum_difference_by_response = np.max(np.abs(actual - expected), axis=0)
    assert np.all(maximum_difference_by_response <= 2.0e-12), (
        maximum_difference_by_response
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_banded_spline_matches_cpu_on_right_extrapolation(ext):
    spline_lambda = _hex64(
        [
            "0x0p+0",
            "0x1.999999999999ap-3",
            "0x1.999999999999ap-2",
            "0x1.3333333333333p-1",
            "0x1.999999999999ap-1",
            "0x1p+0",
            "0x1.00014f8b588e3p+0",
        ]
    )
    response = np.column_stack(
        (np.cos(spline_lambda), np.sin(0.7 * spline_lambda))
    )
    weights = _hex64(
        [
            "0x1p+0",
            "0x1.6666666666666p-1",
            "0x1.4cccccccccccdp+0",
            "0x1p-1",
            "0x1.999999999999ap+0",
            "0x1.ccccccccccccdp-1",
            "0x1.199999999999ap+0",
        ]
    )
    cpu = ext.slingshot_smoothing_spline_native(
        torch.from_numpy(spline_lambda),
        torch.from_numpy(response),
        torch.from_numpy(weights),
    )
    cuda = ext.slingshot_smoothing_spline_native(
        torch.from_numpy(spline_lambda).cuda(),
        torch.from_numpy(response).cuda(),
        torch.from_numpy(weights).cuda(),
    ).cpu()
    np.testing.assert_allclose(
        cuda.numpy(), cpu.numpy(), rtol=0.0, atol=2.0e-9
    )


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("pseudotime", "pseudotimes must be finite"),
        ("response", "responses must be finite"),
        ("weight", "weights must be finite"),
    ],
)
def test_banded_spline_rejects_nonfinite_inputs(ext, target, message):
    spline_lambda = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    response = np.cos(spline_lambda)[:, None]
    weights = np.ones(6, dtype=np.float64)
    if target == "pseudotime":
        spline_lambda[2] = np.nan
    elif target == "response":
        response[2, 0] = np.inf
    else:
        weights[2] = np.nan

    with pytest.raises(RuntimeError, match=message):
        ext.slingshot_smoothing_spline_banded_native(
            torch.from_numpy(spline_lambda),
            torch.from_numpy(response),
            torch.from_numpy(weights),
        )


def test_banded_spline_rejects_negative_weights_and_invalid_sizes(ext):
    spline_lambda = torch.linspace(0.0, 1.0, 6, dtype=torch.float64)
    response = torch.cos(spline_lambda).unsqueeze(1)
    weights = torch.ones(6, dtype=torch.float64)
    weights[2] = -0.25
    with pytest.raises(RuntimeError, match="weights must be non-negative"):
        ext.slingshot_smoothing_spline_banded_native(
            spline_lambda, response, weights
        )

    with pytest.raises(RuntimeError, match="matching rows"):
        ext.slingshot_smoothing_spline_banded_native(
            spline_lambda, response[:-1], torch.ones_like(spline_lambda)
        )
    with pytest.raises(RuntimeError, match="observations and responses"):
        ext.slingshot_smoothing_spline_banded_native(
            spline_lambda,
            torch.empty((6, 0), dtype=torch.float64),
            torch.ones_like(spline_lambda),
        )
