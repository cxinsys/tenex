"""Native SciPy 1.18.1 eigsh (Arnaud) replay: the default DPT eigensolver.

The reference file holds two synthetic inputs and the outputs of unmodified
Scanpy 1.12.4 / SciPy 1.18.1 with exact neighbors and one BLAS thread:
the float32 transitions_sym in stored order, the float64 eigsh eigenpairs and
the DPT pseudotime. The checks are raw-bit equalities.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DATA = Path(__file__).resolve().parent / "data" / "dpt_arnaud_scanpy_1_12_4.npz"
CASES = ["curve", "blobs"]


@pytest.fixture(scope="module")
def ext():
    from tenex.pseudotime._ext import ext as load
    try:
        return load()
    except Exception as error:  # pragma: no cover - build environment
        pytest.skip(f"pseudotime extension unavailable: {error}")


@pytest.fixture(scope="module")
def refs():
    with np.load(DATA) as f:
        return {k: f[k].copy() for k in f.files}


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint64 if a.dtype.itemsize == 8 else np.uint32)


def _case(refs, name):
    return {k.split("_", 1)[1]: v for k, v in refs.items() if k.startswith(name + "_")}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_symmetric_eigen_replay_matches_reference_raw(ext, refs, device, name):
    """Eigenpairs against the raw SciPy eigsh output of the fixture."""
    c = _case(refs, name)
    k = len(c["evals64"])
    args = [torch.as_tensor(c["T_indptr"]).to(device), torch.as_tensor(c["T_indices"]).to(device),
            torch.as_tensor(c["T_data32"]).to(device)]
    values, vectors, ritz = ext.symmetric_eigen_arnaud(*args, k, 0)
    assert values.dtype == torch.float64 and vectors.shape == (len(c["T_indptr"]) - 1, k)
    assert np.array_equal(_bits(values.cpu().numpy()), _bits(c["evals64"][::-1]))
    assert np.array_equal(_bits(vectors.cpu().numpy()), _bits(c["evecs64"][:, ::-1]))
    assert torch.isfinite(ritz).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_dpt_default_matches_reference_raw(ext, refs, device, name):
    """Default DPT against the raw Scanpy output of the fixture."""
    c = _case(refs, name)
    pt = tp.dpt(c["X"], int(c["root"][0]), device=device).cpu().numpy()
    assert np.array_equal(np.isfinite(pt), np.isfinite(c["pseudotime"]))
    assert np.array_equal(_bits(pt), _bits(c["pseudotime"].astype(np.float32)))
    staged, details = tp.dpt(c["X"], int(c["root"][0]), device=device, return_details=True)
    assert torch.equal(staged.cpu(), torch.as_tensor(pt))
    T = details["transitions_sym"]
    assert np.array_equal(T.crow_indices().cpu().numpy(), c["T_indptr"])
    assert np.array_equal(T.col_indices().cpu().numpy(), c["T_indices"])
    assert np.array_equal(_bits(T.values().cpu().numpy()), _bits(c["T_data32"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", CASES)
def test_cpu_cuda_raw_parity_and_repeatability(ext, refs, name):
    c = _case(refs, name)
    k = len(c["evals64"])
    out = []
    for device in ("cpu", "cuda", "cuda"):
        args = [torch.as_tensor(c["T_indptr"]).to(device), torch.as_tensor(c["T_indices"]).to(device),
                torch.as_tensor(c["T_data32"]).to(device)]
        out.append([t.cpu().numpy() for t in ext.symmetric_eigen_arnaud(*args, k, 0)])
    for other in out[1:]:
        for a, b in zip(out[0], other):
            assert np.array_equal(_bits(a), _bits(b))


@pytest.mark.parametrize("device", DEVICES)
def test_lanczos_option_and_paga_default(ext, refs, device):
    c = _case(refs, "curve")
    X, root = c["X"], int(c["root"][0])
    lanczos = tp.dpt(X, root, device=device, eigensolver="lanczos").cpu().numpy()
    assert np.allclose(lanczos, c["pseudotime"], atol=1e-5, rtol=0)
    clusters = np.arange(len(X), dtype=np.int64) % 5
    direct = tp.paga(X, clusters, root, device=device)
    staged, _ = tp.paga(X, clusters, root, device=device, return_details=True)
    assert torch.equal(direct.cpu(), staged.cpu())
    assert np.array_equal(_bits(direct.cpu().numpy()), _bits(c["pseudotime"].astype(np.float32)))


def test_native_seed_and_option_contract(ext, refs):
    c = _case(refs, "curve")
    with pytest.raises(ValueError):
        tp.dpt(c["X"], 0, device="cpu", random_state=-1)
    with pytest.raises(ValueError):
        tp.dpt(c["X"], 0, device="cpu", random_state=2**32)
    with pytest.raises(ValueError):
        tp.dpt(c["X"], 0, device="cpu", subspace_dim=64)
    with pytest.raises(ValueError):
        tp.dpt(c["X"], 0, device="cpu", eigensolver="unknown")
    with pytest.raises(ValueError):
        tp.dpt(c["X"], 0, device="cpu", n_comps=2)  # sc.tl.diffmap requires n_comps > 2
    with pytest.raises(ValueError):
        tp.dpt(c["X"], 0, device="cpu", n_comps=15, n_dcs=16)  # Scanpy DPT(n_dcs) check
    a = tp.dpt(c["X"], 0, device="cpu", random_state=None).numpy()
    b = tp.dpt(c["X"], 0, device="cpu", random_state=0).numpy()
    assert np.array_equal(_bits(a), _bits(b))
