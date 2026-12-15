"""Monocle 3: the exact learn_graph + order_cells path (native, CPU) and the
approximate SimplePPT core.

BLAS and LAPACK of the exact path come from the native reproduction of the OpenBLAS
0.3.33 routines compiled into the extension (tenex/csrc/openblas_native); its
instruction-set variants (AVX-512, AVX2, scalar) must give identical results.

Fixture tests/data/monocle3_synthetic_tiny_partition.json: inputs and stored reference
outputs of Monocle 3 1.4.27 with OpenBLAS 0.3.33 at one thread (44 cells, two
partitions, close_loop = TRUE, root cell 0; data only, floats as exact hexadecimal
strings).
"""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import child_hooks
from tenex import _hooks
from tenex.pseudotime import _monocle3

FIXTURE = Path(__file__).resolve().parent / "data" / "monocle3_synthetic_tiny_partition.json"


def _fixture():
    raw = json.loads(FIXTURE.read_text())
    floats = {"embedding", "pseudotime", "principal_points", "projection"}
    ints = {"clusters", "partitions", "rng_before", "roots", "closest_vertex", "rng_after"}
    data = {}
    for key, values in raw.items():
        if key in floats:
            data[key] = np.array([float.fromhex(v) for v in values], dtype=np.float64)
        elif key in ints:
            data[key] = np.array(values, dtype=np.int32)
        elif isinstance(values, list):
            data[key] = list(values)
    data["embedding"] = data["embedding"].reshape(raw["cells"], 2)
    return data


def test_exact_pipeline_validates_arguments():
    run = _monocle3.monocle3
    embedding = torch.arange(24, dtype=torch.float64).reshape(12, 2)
    ones = np.ones(12, int)
    with pytest.raises(TypeError, match="float64"):
        run(embedding.float(), 0, clusters=ones, partitions=ones)
    with pytest.raises(ValueError, match="partitions are required"):
        run(embedding, 0, clusters=ones)
    with pytest.raises(ValueError, match="mutually exclusive"):
        run(embedding, 0, clusters=ones, partitions=ones, random_seed=1,
            rng_state=np.zeros(626, np.int32))
    with pytest.raises(TypeError, match="one-based integer codes"):
        run(embedding, 0, clusters=np.ones(12), partitions=ones)
    with pytest.raises(IndexError):
        run(embedding, 12, clusters=ones, partitions=ones)
    # (an ncenter below 2: an argument error; the reals beyond binary64: test_pseudotime_argument_types)
    with pytest.raises(ValueError, match="ncenter must be at least 2"):
        run(embedding, 0, clusters=ones, partitions=ones, ncenter=1)
    for name, value in (("gamma", 0.0), ("sigma", -1.0), ("eps", -1e-9), ("gamma", float("nan"))):
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            run(embedding, 0, clusters=ones, partitions=ones, **{name: value})
    for name in ("eps", "gamma", "sigma"):
        for value in ("0.1", None, 1j, True):
            with pytest.raises(TypeError, match=f"{name} must be a real number"):
                run(embedding, 0, clusters=ones, partitions=ones, **{name: value})
    with pytest.raises(ValueError, match="clusters must be one-based integer codes"):
        run(embedding, 0, clusters=ones * 2 ** 31, partitions=ones)


def test_exact_pipeline_takes_eps_zero():
    # (eps 0, which Monocle 3 takes: no early stop, maxiter iterations, where a large eps stops at the second)
    data = _fixture()
    args = dict(clusters=data["clusters"].astype(np.int64), partitions=data["partitions"].astype(np.int64),
                rng_state=torch.from_numpy(data["rng_before"]), return_details=True)
    counts = {}
    for eps in (0, 1.0):
        _, details = _monocle3.monocle3(torch.from_numpy(data["embedding"]), data["roots"].astype(np.int64),
                                        eps=eps, maxiter=6, **args)
        counts[eps] = [len(p["objectives"]) for p in details["partitions"]]
    assert counts[0] == [6, 6] and counts[1.0] == [2, 2], counts


def test_a_generator_state_position_is_read_as_r_reads_it():
    # (a position of 0, 624 and one of 626 or above regenerate the words at the next draw, as R reads them: the
    # same results)
    data = _fixture()
    args = dict(clusters=data["clusters"].astype(np.int64), partitions=data["partitions"].astype(np.int64))
    results = []
    for position in (624, 0, 626, 700, 2 ** 31 - 1, 1):
        state = data["rng_before"].copy()
        state[1] = position
        pt, details = _monocle3.monocle3(torch.from_numpy(data["embedding"]), data["roots"].astype(np.int64),
                                         rng_state=torch.from_numpy(state), return_details=True, **args)
        results.append((pt.numpy().tobytes(), details["rng_state_after"].numpy().tobytes()))
    # (a position of 1 takes the next word without a regeneration: another stream; the words of each position:
    # test_a_state_position_gives_the_word_or_the_regeneration)
    assert all(r == results[0] for r in results[1:5]), "0, 626, 700 or 2**31 - 1 against 624"
    assert results[5][1] != results[0][1], "1 against 624"


_BAD_STATE = re.escape("rng_state is not a Mersenne-Twister state with inversion normals and rejection sampling "
                       "(kind 10403, position from 0 to 624 or above 625, Mersenne-Twister words not all zero)")
_STATES = {"all words zero": (np.r_[10403, 1, np.zeros(624)], _BAD_STATE),
           "kind 10402": (np.r_[10402, 1, np.ones(624)], _BAD_STATE),
           "position -1": (np.r_[10403, -1, np.ones(624)], _BAD_STATE),
           "position -5": (np.r_[10403, -5, np.ones(624)], _BAD_STATE),
           "position -2**31": (np.r_[10403, -2 ** 31, np.ones(624)], _BAD_STATE),
           "position 625": (np.r_[10403, 625, np.ones(624)], _BAD_STATE),
           "position 0": (np.r_[10403, 0, np.ones(624)], "input outside the supported reference scope"),
           "position 624": (np.r_[10403, 624, np.ones(624)], "input outside the supported reference scope"),
           "position 700": (np.r_[10403, 700, np.ones(624)], "input outside the supported reference scope")}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("name", list(_STATES))
def test_a_bad_generator_state_is_the_first_error_on_every_device(device, name):
    # (the words of rng_state checked before the scope rules, here a partition of two cells, and before the device:
    # "cuda" raises the same error without a GPU; usable states reach the scope rules)
    embedding = torch.arange(24, dtype=torch.float64).reshape(12, 2)
    partitions = np.r_[np.ones(10, int), 2 * np.ones(2, int)]
    words, expected = _STATES[name]
    with pytest.raises(ValueError, match=expected):
        _monocle3.monocle3(embedding, 0, clusters=np.ones(12, int), partitions=partitions,
                           rng_state=words.astype(np.int32), device=device)


def test_the_native_state_check_gives_the_message_of_the_python_check():
    # (the binding refuses a state of position 625 with the same message, when called directly)
    from tenex.pseudotime._ext import ext
    embedding = torch.arange(24, dtype=torch.float64).reshape(12, 2)
    codes = torch.ones(12, dtype=torch.int64)
    state = torch.from_numpy(np.r_[10403, 625, np.ones(624)].astype(np.int32))
    with pytest.raises(ValueError, match=_BAD_STATE):
        ext("cpu").monocle3_exact_cpu_native(embedding, codes, codes, torch.zeros(1, dtype=torch.int64), state, 0,
                                             None, False, True, True, 0, 10, 1.0, 1 / 3, 10, 1e-5, 0.5, 0.01, 0.05,
                                             False)


def test_exact_pipeline_matches_fixture_on_two_partitions_with_loop_closure():
    """Exact path against the fixture (stored Monocle 3 1.4.27 reference values)."""
    data = _fixture()
    pseudotime, details = _monocle3.monocle3(
        torch.from_numpy(data["embedding"]), data["roots"].astype(np.int64),
        clusters=data["clusters"].astype(np.int64),
        partitions=data["partitions"].astype(np.int64),
        rng_state=torch.from_numpy(data["rng_before"]), return_details=True)
    assert pseudotime.numpy().tobytes() == data["pseudotime"].tobytes()
    assert details["principal_points"].numpy().ravel().tobytes() == data["principal_points"].tobytes()
    assert details["closest_vertex"].numpy().tobytes() == data["closest_vertex"].tobytes()
    assert details["projection"].numpy().ravel().tobytes() == data["projection"].tobytes()
    assert details["rng_state_after"].numpy().tobytes() == data["rng_after"].tobytes()
    assert [f"{a}\t{b}" for a, b in details["principal_graph_edges"]] == data["principal_graph_edges"]
    assert details["root_pr_nodes"] == data["root_pr_nodes"]
    assert len(details["partitions"]) == 2


def test_exact_pipeline_uses_cell_names():
    data = _fixture()
    names = [f"cell_{i}" for i in range(data["embedding"].shape[0])]
    pseudotime, details = _monocle3.monocle3(
        torch.from_numpy(data["embedding"]), 0, clusters=data["clusters"].astype(np.int64),
        partitions=data["partitions"].astype(np.int64),
        rng_state=torch.from_numpy(data["rng_before"]), cell_names=names, return_details=True)
    # The names label the projected graph vertices; the numeric results do not change.
    assert pseudotime.numpy().tobytes() == data["pseudotime"].tobytes()
    assert set(details["projected_graph_vertices"]) >= set(names)
    with pytest.raises(ValueError, match="outside the supported reference scope"):
        _monocle3.monocle3(
            torch.from_numpy(data["embedding"]), 0, clusters=data["clusters"].astype(np.int64),
            partitions=data["partitions"].astype(np.int64),
            rng_state=torch.from_numpy(data["rng_before"]), cell_names=["same"] * len(names))


def _with_small_partition(size, label):
    """The fixture inputs (partitions of 40 and 4 cells) with the first `size` cells of the
    large partition moved into a new partition with code `label` (the other codes shift up
    when label is 1)."""
    data = _fixture()
    partitions = data["partitions"].astype(np.int64)
    assert np.bincount(partitions).tolist() == [0, 40, 4]
    if label == 1:
        partitions = partitions + 1
    partitions[:size] = label
    return data, partitions


def _scope_error(data, partitions, device, **kwargs):
    with pytest.raises(ValueError, match="outside the supported reference scope") as caught:
        _monocle3.monocle3(
            torch.from_numpy(data["embedding"]), 0, clusters=data["clusters"].astype(np.int64),
            partitions=partitions, rng_state=torch.from_numpy(data["rng_before"]),
            device=device, **kwargs)
    return str(caught.value)


@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("label", [1, 3])
def test_exact_pipeline_rejects_partitions_below_four_cells(size, label):
    data, partitions = _with_small_partition(size, label)
    message = _scope_error(data, partitions, "cpu")
    cells = "cell" if size == 1 else "cells"
    assert f"partition {label} contains {size} {cells}" in message
    assert "at least 4 cells in each partition" in message
    # Any other device applies the same rules first and raises the same error.
    assert _scope_error(data, partitions, "cuda") == message
    assert _scope_error(data, partitions, "cuda:1") == message


def test_exact_pipeline_scope_check_matches_the_cpu_rejection():
    from tenex.pseudotime._ext import ext

    check = ext("cpu").monocle3_exact_check_scope
    data, partitions = _with_small_partition(4, 3)
    embedding = torch.from_numpy(data["embedding"])
    clusters = torch.from_numpy(data["clusters"].astype(np.int64))
    # Four cells are inside the scope; so are the unchanged fixture inputs.
    assert check(embedding, clusters, torch.from_numpy(partitions), None, True, True, 0, 10) is None
    assert check(embedding, clusters, torch.from_numpy(data["partitions"].astype(np.int64)),
                 None, True, True, 0, 10) is None
    data, partitions = _with_small_partition(3, 3)
    with pytest.raises(ValueError) as caught:
        check(embedding, clusters, torch.from_numpy(partitions), None, True, True, 0, 10)
    assert str(caught.value) == _scope_error(data, partitions, "cpu")
    # Without partitions every cell belongs to one partition.
    assert check(embedding, clusters, torch.from_numpy(partitions), None, False, True, 0, 10) is None
    small = embedding[:3].contiguous()
    with pytest.raises(ValueError, match="the embedding contains 3 cells, and learn_graph needs at "
                                         "least 4 cells"):
        check(small, clusters[:3], torch.ones(3, dtype=torch.int64), None, False, True, 0, 10)
    with pytest.raises(ValueError, match="fewer than two principal points"):
        check(embedding, clusters, torch.from_numpy(data["partitions"].astype(np.int64)),
              None, True, True, 1, 10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exact_pipeline_scope_errors_name_the_reason(device):
    data = _fixture()
    partitions = data["partitions"].astype(np.int64)
    names = [f"cell_{i}" for i in range(data["embedding"].shape[0])]
    duplicate = _scope_error(data, partitions, device, cell_names=["same"] * len(names))
    assert duplicate.endswith("cell names must be distinct")
    names[5] = ""
    assert _scope_error(data, partitions, device, cell_names=names).endswith(
        "cell names must be non-empty and contain no newline")
    data["embedding"][7, 1] = np.inf
    assert _scope_error(data, partitions, device).endswith(
        "the embedding contains a non-finite coordinate")


_ISA_SCRIPT = """
import json, sys
import numpy as np, torch
from tenex.pseudotime import _ext, _monocle3
raw = json.load(open(sys.argv[1]))
emb = np.array([float.fromhex(v) for v in raw["embedding"]]).reshape(raw["cells"], 2)
pt = _monocle3.monocle3(torch.from_numpy(emb), np.array(raw["roots"], np.int64),
                        clusters=np.array(raw["clusters"], np.int64),
                        partitions=np.array(raw["partitions"], np.int64),
                        rng_state=torch.tensor(raw["rng_before"], dtype=torch.int32))
print(_ext.ext().monocle3_exact_blas_isa(), pt.numpy().tobytes().hex())
"""


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
def test_exact_pipeline_is_identical_for_every_instruction_set(isa):
    # Explicit unsupported instructions must be rejected, not substituted.
    result = child_hooks.run(_ISA_SCRIPT, FIXTURE, hooks=dict(ob033_isa=isa))
    if result.returncode:
        assert "explicitly requests an unsupported instruction set" in result.stderr, result.stderr
        pytest.skip(f"{isa} unavailable in this CPU build, explicit request rejected")
    out = result.stdout.split()
    expected = np.array([float.fromhex(v) for v in json.loads(FIXTURE.read_text())["pseudotime"]])
    assert out[0] == isa
    assert bytes.fromhex(out[1]) == expected.tobytes()


@pytest.mark.parametrize("isa", ["", "unknown"])
def test_invalid_explicit_instruction_set_is_an_error(isa):
    result = child_hooks.run(_ISA_SCRIPT, FIXTURE, hooks=dict(ob033_isa=isa))
    assert result.returncode != 0
    assert "the hook ob033_isa must be scalar, avx2 or avx512" in result.stderr


def test_approximate_core_requires_explicit_nodes():
    embedding = torch.arange(24, dtype=torch.float64).reshape(12, 2)
    with pytest.raises(ValueError):
        _monocle3.monocle3_simpleppt_approximate(embedding, 0, device="cpu")


def test_approximate_core_runs():
    t = torch.linspace(0.0, 6.0, 60, dtype=torch.float64)
    embedding = torch.stack([t, torch.sin(t)], dim=1)
    pt = _monocle3.monocle3_simpleppt_approximate(embedding, 0, n_nodes=8, device="cpu")
    assert pt.shape == (60,) and torch.isfinite(pt).all()


# ---- threads and row tiles of the cell-level steps --------------------------------------
# The cell-level steps (Annoy queries, the m x K SimplePPT steps, the K x K solve) run on
# the ATen intra-op threads; every element keeps the operations and every reduction its
# order of the one-thread run. Without return_details SimplePPT holds its m x K
# assignment one row tile at a time (16 MiB of rows, here three tiles of a 5,000 x 1,000
# matrix, and with the plan hook native_plan_bytes, which bounds the host memory
# of the plan, tiles of about 1,200 rows). The digests below are those of the
# one-thread computation that keeps the whole matrix, for the same inputs.
_SYNTHETIC_PSEUDOTIME_SHA256 = "31c3ecfe2d03541ce308dec702dc2de39bce60d717a42c45c12b102807ad1e9a"
_SYNTHETIC_ASSIGNMENT_SHA256 = "274ceeb0f56544f39aa2020117e658e456cd02257323b007b13294d9ce253f42"


def _three_arms(n, seed):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1, n)
    branch = rng.integers(0, 3, n)
    angle = np.array([0.0, 2.1, 4.2])[branch]
    radius = 10 * t
    x = np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
    x = x + rng.normal(scale=0.3, size=(n, 2))
    clusters = 1 + 3 * branch + np.minimum((3 * t).astype(np.int64), 2)
    return x, clusters, int(np.argmin(t))


def _with_threads(threads, function, *args, **kwargs):
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        return function(*args, **kwargs)
    finally:
        torch.set_num_threads(previous)


def _sha256(tensor):
    import hashlib

    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def test_exact_pipeline_fixture_for_every_thread_count():
    data = _fixture()
    for threads in (1, 2, 4):
        for details in (True, False):
            result = _with_threads(
                threads, _monocle3.monocle3, torch.from_numpy(data["embedding"]),
                data["roots"].astype(np.int64), clusters=data["clusters"].astype(np.int64),
                partitions=data["partitions"].astype(np.int64),
                rng_state=torch.from_numpy(data["rng_before"]), return_details=details)
            pseudotime = result[0] if details else result
            assert pseudotime.numpy().tobytes() == data["pseudotime"].tobytes()


def test_simpleppt_row_tiles_and_threads_keep_the_bits():
    x, clusters, root = _three_arms(5000, 7)
    kwargs = dict(clusters=clusters, partitions=np.ones(5000, np.int64), random_seed=1,
                  ncenter=1000, maxiter=4, close_loop=False)
    embedding = torch.from_numpy(x)
    whole = {}
    for threads in (1, 3):
        pseudotime, details = _with_threads(threads, _monocle3.monocle3, embedding, root,
                                            return_details=True, **kwargs)
        assert _sha256(pseudotime) == _SYNTHETIC_PSEUDOTIME_SHA256
        assert _sha256(details["partitions"][0]["P"]) == _SYNTHETIC_ASSIGNMENT_SHA256
        whole[threads] = details
    for key in ("principal_points", "projection", "closest_vertex"):
        assert whole[1][key].numpy().tobytes() == whole[3][key].numpy().tobytes()
    for threads in (1, 4):
        pseudotime = _with_threads(threads, _monocle3.monocle3, embedding, root, return_details=False,
                                   **kwargs)
        assert _sha256(pseudotime) == _SYNTHETIC_PSEUDOTIME_SHA256
    with _hooks.override(native_plan_bytes=40 << 20):   # row tiles of about 1,200 cells
        for threads in (1, 4):
            pseudotime = _with_threads(threads, _monocle3.monocle3, embedding, root, return_details=False,
                                       **kwargs)
            assert _sha256(pseudotime) == _SYNTHETIC_PSEUDOTIME_SHA256


# ---- soft assignment over the principal points that can get a non-zero weight ----------
# The window of SimplePPT (soft_window.cpp) forms the distances of a cell only to the
# points that a certified bound does not rule out. Forced on (also for few points) or off,
# and with either distance kernel, the outputs equal those of the full passes: 5,000 cells
# (the digests above) and 5,005 cells, whose last five rows of X^T C are formed with
# partial sums by the BLAS product.
_WINDOW_SCRIPT = r"""
import hashlib, json, sys
import numpy as np, torch
torch.set_num_threads(3)
from tenex.pseudotime import _monocle3
n, ncenter = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(7)
t = rng.uniform(0, 1, n)
branch = rng.integers(0, 3, n)
angle = np.array([0.0, 2.1, 4.2])[branch]
x = np.stack([10 * t * np.cos(angle), 10 * t * np.sin(angle)], 1) + rng.normal(scale=0.3, size=(n, 2))
clusters = 1 + 3 * branch + np.minimum((3 * t).astype(np.int64), 2)
pt, d = _monocle3.monocle3(torch.from_numpy(x), int(np.argmin(t)), clusters=clusters,
                           partitions=np.ones(n, np.int64), random_seed=1, ncenter=ncenter, maxiter=4,
                           close_loop=False, return_details=True)
print(json.dumps({"pt": hashlib.sha256(pt.numpy().tobytes()).hexdigest(),
                  "P": hashlib.sha256(d["partitions"][0]["P"].numpy().tobytes()).hexdigest()}))
"""


def _window_run(n, ncenter, switches):
    return child_hooks.run(_WINDOW_SCRIPT, n, ncenter, hooks=switches, timeout=900)


@pytest.mark.slow
@pytest.mark.parametrize("switches", [{"simpleppt_window": "off"},
                                      {"simpleppt_window": "auto"},
                                      {"simpleppt_window": "on", "simpleppt_isa": "scalar"},
                                      {"simpleppt_window": "on", "simpleppt_isa": "avx2"}])
def test_simpleppt_window_keeps_the_bits(switches):
    first = _window_run(5000, 1000, switches)
    if first.returncode and switches.get("simpleppt_isa") == "avx2":
        assert "requests an instruction set" in first.stderr, first.stderr
        pytest.skip("avx2 unavailable in this CPU build, explicit request rejected")
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout) == {"pt": _SYNTHETIC_PSEUDOTIME_SHA256, "P": _SYNTHETIC_ASSIGNMENT_SHA256}
    full = _window_run(5005, 200, {"simpleppt_window": "off"})
    window = _window_run(5005, 200, dict(switches, simpleppt_window="on"))
    assert full.returncode == 0 and window.returncode == 0, full.stderr + window.stderr
    assert json.loads(full.stdout) == json.loads(window.stdout)


@pytest.mark.parametrize("name, value, message", [
    ("simpleppt_window", "sometimes", "the hook simpleppt_window must be auto, on or off"),
    ("simpleppt_isa", "unknown", "the hook simpleppt_isa must be scalar or avx2")])
def test_invalid_simpleppt_window_request_is_an_error(name, value, message):
    result = _window_run(300, 50, {name: value})
    assert result.returncode != 0
    assert message in result.stderr


# ---- serial steps of the partition loop -------------------------------------------------
# The k-means start-up (live-cluster scan, AVX2 cluster scan, threaded initial
# assignment), the Holm order of the partition statistics, the normal tails on threads,
# the Louvain draws and the Annoy index of the largest partition built on a background
# thread while the earlier partitions run: the digests are those of the one-thread
# computation for the same inputs (two partitions, the larger one second).
_TWO_PARTITION_PSEUDOTIME_SHA256 = "c05791ecc2c2340d797cc5692ccd1506d02202b5bd3b8eebb9583a4f7b4f6d47"
_TWO_PARTITION_POINTS_SHA256 = "42c3fe2dba2e765392ef47e4e42d639a41bda8a8e1906622ca669bc13395f234"

_TWO_PARTITION_SCRIPT = r"""
import hashlib, json, sys
import numpy as np, torch
torch.set_num_threads(int(sys.argv[1]))
from tenex.pseudotime import _monocle3
rng = np.random.default_rng(11)
n = 4000
t = rng.uniform(0, 1, n)
branch = rng.integers(0, 3, n)
angle = np.array([0.0, 2.1, 4.2])[branch]
x = np.stack([10 * t * np.cos(angle), 10 * t * np.sin(angle)], 1) + rng.normal(scale=0.3, size=(n, 2))
clusters = 1 + 3 * branch + np.minimum((3 * t).astype(np.int64), 2)
partitions = np.where(branch == 0, 1, 2).astype(np.int64)
pt, d = _monocle3.monocle3(torch.from_numpy(x), int(np.argmin(t)), clusters=clusters,
                           partitions=partitions, random_seed=3, return_details=True)
print(json.dumps({"pt": hashlib.sha256(pt.numpy().tobytes()).hexdigest(),
                  "points": hashlib.sha256(d["principal_points"].numpy().tobytes()).hexdigest()}))
"""


def _two_partitions(threads, switches=None):
    return child_hooks.run(_TWO_PARTITION_SCRIPT, threads, hooks=switches, timeout=900)


@pytest.mark.parametrize("threads", [1, 4])
def test_two_partitions_keep_the_bits(threads):
    run = _two_partitions(threads)
    assert run.returncode == 0, run.stderr
    record = json.loads(run.stdout.strip().splitlines()[-1])
    assert record["pt"] == _TWO_PARTITION_PSEUDOTIME_SHA256
    assert record["points"] == _TWO_PARTITION_POINTS_SHA256


@pytest.mark.parametrize("isa", ["scalar", "avx2"])
def test_kmeans_scan_is_identical_for_every_instruction_set(isa):
    run = _two_partitions(2, {"kmeans_isa": isa})
    if run.returncode != 0:
        assert isa != "scalar" and "kmeans_isa" in run.stderr, run.stderr
        pytest.skip(f"{isa} unavailable on this CPU or build")
    assert json.loads(run.stdout.strip().splitlines()[-1])["pt"] == _TWO_PARTITION_PSEUDOTIME_SHA256


def test_invalid_kmeans_instruction_set_is_an_error():
    run = _two_partitions(1, {"kmeans_isa": "avx512"})
    assert run.returncode != 0
    assert "the hook kmeans_isa must be scalar or avx2" in run.stderr


@pytest.mark.source_tree
def test_holm_order_matches_the_stable_sort(tmp_path):
    import shutil

    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    root = Path(__file__).resolve().parents[1]
    csrc = root / "tenex" / "csrc"
    sources = [root / "tests" / "native" / "holm_order_test.cpp",
               csrc / "trajectory" / "principal_graph" / "partition_stats.cpp",
               csrc / "trajectory" / "principal_graph" / "normal_tail.cpp"]
    target = tmp_path / "holm_order_test"
    env = dict(os.environ, PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""))
    build = subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
                            "-I", str(csrc), *map(str, sources), "-o", str(target)],
                           env=env, capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "20261113"], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout


@pytest.mark.source_tree
def test_normal_tail_nan_results_match_the_reference(tmp_path):
    """The NaN results of the normal tail of the partition test equal those of
    pnorm(x, 0, s, lower.tail = FALSE) of R 4.4.3, bit for bit: the missing value for an input
    that R treats as missing, else the canonical NaN, for every sign and payload and for s < 0."""
    import shutil

    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    root = Path(__file__).resolve().parents[1]
    csrc = root / "tenex" / "csrc"
    sources = [root / "tests" / "native" / "normal_tail_nan_test.cpp",
               csrc / "trajectory" / "principal_graph" / "partition_stats.cpp",
               csrc / "trajectory" / "principal_graph" / "normal_tail.cpp"]
    target = tmp_path / "normal_tail_nan_test"
    env = dict(os.environ, PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""))
    build = subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
                            "-I", str(csrc), *map(str, sources), "-o", str(target)],
                           env=env, capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "CASES 792" in run.stdout, run.stdout
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout


# ---- Annoy queries and the index build next to the k-means ------------------------------
# The self search queries the cells in Morton order and makes the candidates of each query
# unique with a stamped visited array (no sort); the index of the largest partition is
# built on a background thread while its k-means runs, also when that partition comes
# first. The digests are those of the one-thread computation with the larger partition
# first.
_LARGER_FIRST_PSEUDOTIME_SHA256 = "360ce8c77338bcae2c0e75e50300a5d16bd3720b571645c0b8b1c995b455e41c"
_LARGER_FIRST_POINTS_SHA256 = "d7bf5e6db0b3d3497c9cf8debf8fbe7a4dc62da611a52c499e3706e1853e0899"


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_larger_partition_first_keeps_the_bits(threads):
    x, clusters, root = _three_arms_partitions()
    pseudotime, details = _with_threads(threads, _monocle3.monocle3, torch.from_numpy(x), root,
                                        clusters=clusters, partitions=np.where(clusters <= 3, 2, 1),
                                        random_seed=3, return_details=True)
    assert _sha256(pseudotime) == _LARGER_FIRST_PSEUDOTIME_SHA256
    assert _sha256(details["principal_points"]) == _LARGER_FIRST_POINTS_SHA256


def _three_arms_partitions():
    rng = np.random.default_rng(11)
    n = 4000
    t = rng.uniform(0, 1, n)
    branch = rng.integers(0, 3, n)
    angle = np.array([0.0, 2.1, 4.2])[branch]
    x = np.stack([10 * t * np.cos(angle), 10 * t * np.sin(angle)], 1) + rng.normal(scale=0.3, size=(n, 2))
    clusters = 1 + 3 * branch + np.minimum((3 * t).astype(np.int64), 2)
    return x, clusters, int(np.argmin(t))


def _native_test(tmp_path, name, sources, variants, arguments):
    """Builds tests/native/<name>.cpp with ``sources`` of tenex/csrc once for each set of extra flags in ``variants``
    and returns the outputs of the runs with ``arguments``."""
    import shutil

    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    root = Path(__file__).resolve().parents[1]
    csrc = root / "tenex" / "csrc"
    files = [root / "tests" / "native" / f"{name}.cpp", *(csrc / source for source in sources)]
    env = dict(os.environ, PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""))
    flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math"]
    outputs = []
    for number, extra in enumerate(variants):
        target = tmp_path / f"{name}_{number}"
        build = subprocess.run([compiler, *flags, *extra, "-fopenmp", "-I", str(csrc), *map(str, files),
                                "-o", str(target)], env=env, capture_output=True, text=True, timeout=900)
        assert build.returncode == 0, build.stderr
        run = subprocess.run([str(target), *arguments], capture_output=True, text=True, timeout=900, env=env)
        assert run.returncode == 0, run.stdout + run.stderr
        outputs.append(run.stdout)
    return outputs


@pytest.mark.source_tree
@pytest.mark.parametrize("variant", [[], ["-U__SSE2__"]], ids=["sse2", "scalar"])
def test_annoy_index_of_the_cuda_path_is_that_of_the_library(tmp_path, variant):
    # (annoy_build.cpp: the node arrays and roots of the index of the exact path, byte for byte; the scalar form of
    # its two_means steps on hosts without SSE2)
    out, = _native_test(tmp_path, "annoy_build_test",
                        ["trajectory/monocle3_graph/annoy_build.cpp", "trajectory/monocle3_graph/annoy_knn.cpp"],
                        [variant], ["20261128"])
    assert "TOTAL 0 mismatches" in out, out


# The lines of tests/native/louvain_draws_test.cpp (seed 20261128) from the Louvain draws before the search of the
# neighboring communities read the vertex data ahead and compared them four at a time (one community after another).
_LOUVAIN_DRAWS = [
    'random status=0 uniforms=6332 levels 3000:11 93:4 23:2 18:1 modularity 3fe623b73e6b00c9 3fe9fa896e5f4b6e 3fea1ba02f2272bb digest 75e577c0d7b9ecc1',
    'random seed 1 status=0 uniforms=6310 levels 3000:10 84:4 24:2 17:1 modularity 3fe68d91b5356777 3fe9f4704dfebe03 3fea246e6cbb68ff digest 32e841cb2284fc3d',
    'clusters status=0 uniforms=6712 levels 3200:12 85:5 23:2 12:1 modularity 3fe745b787c12a01 3feb77b0cd3cdf2d 3febd6255d9d1424 digest af51746bbae33b66',
    'dense random status=0 uniforms=3178 levels 1500:33 11:2 9:1 modularity 3fbda328053f4997 3fbdac9db7ea5be7 digest b42447081dbafcb1',
    'cliques status=0 uniforms=1572 levels 720:3 60:1 modularity 3fef00bdf59c9169 digest d9e47553d56e91ed',
]


@pytest.mark.source_tree
def test_louvain_draws_do_not_depend_on_the_community_search(tmp_path):
    # (louvain_rng.cpp: the search four at a time and its scalar form give the draws, levels, modularities and
    # memberships of the search one community after another)
    sources = ["trajectory/louvain_rng/louvain_rng.cpp", "trajectory/reference_rng/reference_rng.cpp"]
    sse2, scalar = _native_test(tmp_path, "louvain_draws_test", sources, [[], ["-U__SSE2__"]], ["20261128"])
    assert sse2.splitlines() == _LOUVAIN_DRAWS
    assert scalar.splitlines() == _LOUVAIN_DRAWS


@pytest.mark.source_tree
def test_louvain_draws_keep_their_size_limits(tmp_path):
    # (2^24 vertices and 2^40 edges at most, also where the CUDA path skips the draws)
    sources = ["trajectory/louvain_rng/louvain_rng.cpp", "trajectory/reference_rng/reference_rng.cpp"]
    out, = _native_test(tmp_path, "louvain_draws_test", sources, [[]], ["scope"])
    assert out.split() == ["1", "0", "1", "0"]


@pytest.mark.source_tree
def test_a_state_position_gives_the_word_or_the_regeneration(tmp_path):
    # (tests/native/rng_position_test.cpp: the first uniform at positions 1 to 623 is that of the Mersenne-Twister
    # word of the position. The second uniform at 623 and the first at 0, 624, 626 and 2^31 - 1 are
    # that of the first regenerated word. Negative positions and 625 are refused.)
    out, = _native_test(tmp_path, "rng_position_test", ["trajectory/reference_rng/reference_rng.cpp"], [[]], [])
    assert out.split() == ["ok"], out


@pytest.mark.source_tree
def test_annoy_self_search_matches_get_nns_by_vector(tmp_path):
    import shutil

    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    root = Path(__file__).resolve().parents[1]
    csrc = root / "tenex" / "csrc"
    sources = [root / "tests" / "native" / "annoy_query_test.cpp",
               csrc / "trajectory" / "monocle3_graph" / "annoy_knn.cpp"]
    target = tmp_path / "annoy_query_test"
    env = dict(os.environ, PATH="/usr/bin:/bin:" + os.environ.get("PATH", ""))
    flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math"]
    build = subprocess.run([compiler, *flags, "-fopenmp", "-I", str(csrc), *map(str, sources),
                            "-o", str(target)], env=env, capture_output=True, text=True, timeout=900)
    if build.returncode != 0:
        # Without OpenMP the queries run on one thread; they are still checked.
        build = subprocess.run([compiler, *flags, "-I", str(csrc), *map(str, sources), "-o", str(target)],
                               env=env, capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "20261113"], capture_output=True, text=True, timeout=900,
                         env=dict(env, OMP_NUM_THREADS="4"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout
