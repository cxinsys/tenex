"""Regression tests for Slingshot hard-label semantics.

These cases check the observable behavior of Slingshot 2.20.0.
"""

import warnings

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")
from tenex.pseudotime._slingshot import _cluster_codes

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def native_ext():
    from tenex.pseudotime._ext import ext as load

    return load()
def _unclustered_fixture():
    offsets = np.array(
        [
            [-0.18, -0.06],
            [-0.13, 0.12],
            [-0.07, -0.14],
            [-0.02, 0.07],
            [0.04, -0.10],
            [0.09, 0.15],
            [0.14, -0.03],
            [0.19, 0.05],
        ],
        dtype=np.float64,
    )
    centers = np.array([[0.0, 0.0], [2.0, 1.5], [2.0, -1.5]])
    observed = np.vstack([center + offsets for center in centers])
    projected_only = np.array([[-0.8, 0.3], [2.3, -0.5], [4.8, 0.2]])
    x = np.vstack([observed, projected_only])
    raw = np.asarray(
        ["A"] * 8 + ["B"] * 8 + ["C"] * 8 + [None, np.nan, "masked"],
        dtype=object,
    )
    mask = np.zeros(raw.size, dtype=bool)
    mask[-1] = True
    return x, np.ma.array(raw, mask=mask), np.arange(x.shape[0] - 3, x.shape[0])


def test_numpy_missing_and_masked_labels_encode_as_unclustered():
    labels = np.asarray(
        ["beta", None, "alpha", "beta", np.nan, "alpha", "masked"],
        dtype=object,
    )
    mask = np.zeros(labels.size, dtype=bool)
    mask[-1] = True
    codes, observed = _cluster_codes(
        np.ma.array(labels, mask=mask), torch.device("cpu")
    )
    assert torch.equal(
        codes, torch.tensor([0, -1, 1, 0, -1, 1, -1], dtype=torch.int64)
    )
    assert observed.tolist() == ["beta", "alpha"]


def test_numeric_nan_labels_form_a_nan_cluster_in_first_seen_order():
    # As in the reference, NaN in a numeric label vector is a value: its cells form the
    # cluster "NaN" (with a warning). The NA payload (low 32 bits 1954) stays missing.
    missing_nan = np.frombuffer(np.uint64(0x7FF00000000007A2).tobytes(), dtype=np.float64)[0]
    labels = torch.tensor(
        [20.0, float("nan"), 10.0, 20.0, float("nan"), 10.0, missing_nan],
        dtype=torch.float64,
    )
    with pytest.warns(UserWarning, match="cluster named 'NaN'"):
        codes, observed = _cluster_codes(labels, torch.device("cpu"))
    assert torch.equal(
        codes, torch.tensor([0, 1, 2, 0, 1, 2, -1], dtype=torch.int64)
    )
    assert observed[0].item() == 20.0 and observed[2].item() == 10.0
    assert np.isnan(observed[1].item())
    with pytest.warns(UserWarning, match="cluster named 'NaN'"):
        codes, observed = _cluster_codes(
            np.asarray([3.0, np.nan, 3.0, missing_nan]), torch.device("cpu")
        )
    assert torch.equal(codes, torch.tensor([0, 1, 0, -1], dtype=torch.int64))


def test_nan_among_string_labels_stays_missing():
    labels = np.asarray(["a", np.nan, "b", "a"], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        codes, observed = _cluster_codes(labels, torch.device("cpu"))
    assert torch.equal(codes, torch.tensor([0, -1, 1, 0], dtype=torch.int64))
    assert observed.tolist() == ["a", "b"]


def test_numeric_and_character_minus_one_labels_encode_as_unclustered():
    for labels in (
        np.asarray([2, -1, 3, 2, -1, 3], dtype=np.int64),
        np.asarray(["2", "-1", "3", "2", "-1", "3"], dtype=object),
        torch.tensor([2, -1, 3, 2, -1, 3], dtype=torch.int64),
    ):
        codes, observed = _cluster_codes(labels, torch.device("cpu"))
        assert torch.equal(
            codes, torch.tensor([0, -1, 1, 0, -1, 1], dtype=torch.int64)
        )
        if isinstance(observed, torch.Tensor):
            assert torch.equal(observed, torch.tensor([2, 3]))
        else:
            assert observed.tolist() in ([2, 3], ["2", "3"])


def test_explicit_none_cluster_labels_are_rejected():
    x = np.asarray([[0.0], [1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="omit the clusters argument"):
        tp.slingshot(x, None, device="cpu")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reassign", [False, True])
def test_zero_membership_rows_do_not_enable_reweighting(native_ext, device, reassign):
    x, _, _ = _unclustered_fixture()
    membership = np.zeros((len(x), 3), dtype=np.float64)
    for cluster in range(3):
        membership[cluster * 8:(cluster + 1) * 8, cluster] = 1.0
    membership[0, 0] = 0.6
    membership[8, 1] = 0.7
    settings = dict(
        cluster_names=["A", "B", "C"], start_cluster="A",
        approx_points=16, device=device, return_details=True, reweight=False,
    )
    _, initial = tp.slingshot(
        x, membership, max_iterations=0, reassign=False, **settings
    )
    _, actual = tp.slingshot(
        x, membership, max_iterations=2, reassign=reassign, **settings
    )
    assert torch.any((initial["weights"] > 0) & (initial["weights"] < 1))
    # With reweight=False and a zero membership row, the reference keeps the
    # fractional weights unchanged, with or without reassignment.
    assert torch.equal(actual["weights"], initial["weights"])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"extend": "pc1"}, "extend='pc1'"),
        ({"smoother": "loess"}, "smoother='smoothing_spline'"),
        ({"shrink_method": "tricube"}, "shrink_method='cosine'"),
        ({"shrink_method": "density"}, "shrink_method='cosine'"),
        ({"dist_method": "mnn"}, "dist_method='mnn'"),
        ({"use_median": True}, "use_median=True"),
        ({"df": 7}, "only df=5"),
    ],
)
def test_unsupported_reference_options_fail_closed(options, message):
    x = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    labels = np.asarray(["A", "A", "B", "B"], dtype=object)
    with pytest.raises(NotImplementedError, match=message):
        tp.slingshot(x, labels, device="cpu", **options)


@pytest.mark.parametrize("smoother", ["spline", "local_regression", "Smoothing_Spline"])
def test_unknown_smoother_names_raise_value_error(smoother):
    x = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    labels = np.asarray(["A", "A", "B", "B"], dtype=object)
    with pytest.raises(ValueError, match="smoother"):
        tp.slingshot(x, labels, device="cpu", smoother=smoother)


@pytest.mark.parametrize(
    "labels",
    [
        np.asarray([None, "-1"], dtype=object),
        np.ma.array(["hidden", "hidden"], mask=[True, True]),
        torch.tensor([-1.0, -1.0]),
    ],
)
def test_all_unclustered_labels_are_rejected(labels):
    with pytest.raises(ValueError, match="at least one observed cluster label"):
        _cluster_codes(labels, torch.device("cpu"))


@pytest.mark.parametrize("device", DEVICES)
def test_unclustered_cells_remain_outside_every_lineage(native_ext, device):
    x, labels, missing_rows = _unclustered_fixture()
    pseudotime, details = tp.slingshot(
        x,
        labels,
        start_cluster="A",
        approx_points=16,
        max_iterations=2,
        device=device,
        return_details=True,
    )
    assert details["cluster_labels"].tolist() == ["A", "B", "C"]
    missing_rows = torch.as_tensor(missing_rows, dtype=torch.int64)
    assert torch.equal(
        details["weights"].cpu().index_select(0, missing_rows),
        torch.zeros((3, details["weights"].shape[1]), dtype=torch.float64),
    )
    masked = pseudotime.index_select(
        0, missing_rows.to(device=pseudotime.device)
    ).contiguous()
    assert torch.isnan(masked).all()
    expected_na_bits = 0x7FF00000000007A2
    assert torch.equal(
        masked.view(torch.int64).cpu(),
        torch.full(
            masked.shape, expected_na_bits, dtype=torch.int64
        ),
    )
    numpy_bits = masked.detach().cpu().numpy().view(np.uint64)
    assert np.all(numpy_bits == np.uint64(expected_na_bits))
    paths = details["lineage_cluster_codes"].cpu()
    observed_codes = torch.arange(3, dtype=torch.int64).repeat_interleave(8)
    expected = torch.zeros_like(details["weights"].cpu())
    for lineage in range(paths.shape[0]):
        path = paths[lineage][paths[lineage] >= 0]
        expected[:24, lineage] = (
            observed_codes[:, None] == path[None, :]
        ).any(dim=1).to(torch.float64)
    assert torch.equal(details["weights"].cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_unclustered_missing_nan_payload_survives_cupy_output(native_ext):
    cupy = pytest.importorskip("cupy")
    x, labels, missing_rows = _unclustered_fixture()
    pseudotime = tp.slingshot(
        x,
        labels,
        start_cluster="A",
        approx_points=16,
        max_iterations=2,
        device="cuda",
        output="cupy",
    )
    bits = cupy.ascontiguousarray(pseudotime[missing_rows]).view(cupy.uint64)
    assert bool(cupy.all(bits == cupy.uint64(0x7FF00000000007A2)).item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_unclustered_cells_have_cpu_cuda_parity(native_ext):
    x, labels, _ = _unclustered_fixture()
    cpu, cpu_details = tp.slingshot(
        x,
        labels,
        start_cluster="A",
        approx_points=16,
        max_iterations=2,
        device="cpu",
        return_details=True,
    )
    cuda, cuda_details = tp.slingshot(
        x,
        labels,
        start_cluster="A",
        approx_points=16,
        max_iterations=2,
        device="cuda",
        return_details=True,
    )
    assert torch.equal(
        cpu_details["lineage_cluster_codes"].cpu(),
        cuda_details["lineage_cluster_codes"].cpu(),
    )
    assert torch.allclose(cpu, cuda.cpu(), atol=3e-4, rtol=1e-4, equal_nan=True)
    assert torch.allclose(
        cpu_details["weights"],
        cuda_details["weights"].cpu(),
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("n_cells", "expected_points"), [(24, 24), (151, 150)])
def test_single_cluster_endpoint_and_default_approx_points(
    native_ext, device, n_cells, expected_points
):
    t = np.linspace(0.0, 1.0, n_cells, dtype=np.float64)
    x = np.column_stack([3.0 * t, np.sin(np.pi * t) + 0.1 * t * t])
    labels = np.asarray(["only"] * n_cells)
    pseudotime, details = tp.slingshot(
        x,
        labels,
        start_cluster="only",
        end_cluster="only",
        max_iterations=1,
        device=device,
        return_details=True,
    )
    assert details["curves"].shape == (1, expected_points, 2)
    assert details["mst_edges"].shape == (0, 2)
    assert torch.equal(
        details["lineage_cluster_codes"].cpu(),
        torch.tensor([[0]], dtype=torch.int64),
    )
    assert torch.isfinite(pseudotime).all()
    assert torch.all(details["weights"] > 0)


@pytest.mark.parametrize("device", DEVICES)
def test_omitted_clusters_and_singleton_given_metadata(native_ext, device):
    t = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    x = np.column_stack([3.0 * t, np.sin(np.pi * t) + 0.1 * t * t])

    omitted = tp.slingshot(
        x,
        approx_points=None,
        max_iterations=1,
        device=device,
        return_result=True,
    )
    assert omitted.cluster_names == ("1",)
    assert omitted.reference_params["start_given"] == [False]
    assert omitted.reference_params["end_given"] == [False]

    explicit = tp.slingshot(
        x,
        np.asarray(["only"] * len(x)),
        start_cluster="only",
        end_cluster="only",
        approx_points=None,
        max_iterations=1,
        device=device,
        return_result=True,
    )
    assert explicit.reference_params["start_given"] == [True]
    assert explicit.reference_params["end_given"] == [True]


@pytest.mark.parametrize("device", DEVICES)
def test_two_cells_use_two_approx_points_when_default_is_none(native_ext, device):
    x = np.array([[-1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    pseudotime, details = tp.slingshot(
        x,
        np.array(["A", "B"]),
        start_cluster="A",
        singular_policy="regularized",
        device=device,
        return_details=True,
    )
    assert details["curves"].shape == (1, 2, 2)
    assert torch.equal(
        pseudotime.cpu(), torch.tensor([[0.0], [3.0]], dtype=torch.float64)
    )


@pytest.mark.parametrize(
    ("approx_points", "error_type"),
    [
        (True, TypeError),
        (2.5, TypeError),
        ("8", TypeError),
        (1, ValueError),
        (-4, ValueError),
    ],
)
def test_approx_points_rejects_true_noninteger_one_and_negative_values(
    approx_points, error_type
):
    x = np.array([[-1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    with pytest.raises(error_type, match="approx_points"):
        tp.slingshot(
            x,
            np.array(["A", "B"]),
            start_cluster="A",
            approx_points=approx_points,
            device="cpu",
        )


@pytest.mark.parametrize("approx_points", [False, np.bool_(False), 0])
def test_approx_points_zero_and_false_disable_approximation(
    native_ext, approx_points
):
    t = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    x = np.column_stack([3.0 * t, np.sin(np.pi * t) + 0.1 * t * t])
    _, details = tp.slingshot(
        x,
        np.asarray(["only"] * len(x)),
        start_cluster="only",
        approx_points=approx_points,
        max_iterations=1,
        device="cpu",
        return_details=True,
    )
    assert details["curves"].shape == (1, len(x), 2)


def test_approx_points_accepts_numpy_integer(native_ext):
    x = np.array([[-1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    _, details = tp.slingshot(
        x,
        np.array(["A", "B"]),
        start_cluster="A",
        approx_points=np.int64(2),
        singular_policy="regularized",
        device="cpu",
        return_details=True,
    )
    assert details["curves"].shape == (1, 2, 2)


def test_native_rejects_unrepresented_observed_cluster_code(native_ext):
    x = torch.tensor(
        [[0.0, 0.0], [1.0, 0.2], [2.0, -0.1]], dtype=torch.float64
    )
    labels = torch.tensor([0, -1, 2], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="every cluster code must be represented"):
        native_ext.slingshot_native(x, labels, 3, 0, 3, 1, 0.001, 0)
