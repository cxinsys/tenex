"""Tests for the AOT FSBW-L CUDA backend."""

import numpy as np
import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


def _discretize(data, backend):
    from tenex.preprocess import discretize

    return discretize(
        data,
        method="fsbw-l",
        kp=0.5,
        device=torch.device("cuda:0"),
        binning_backend=backend,
    )


def test_cuda_binning_is_dense_and_deterministic():
    rng = np.random.default_rng(20261008)
    data = rng.lognormal(0.2, 1.1, size=(24, 2048)).astype(np.float32)
    data[0] = 3.0

    first = _discretize(data, "cuda")
    second = _discretize(data, "cuda")

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert torch.equal(first[3], second[3])
    assert first[2] == second[2]

    bins = first[0].to(torch.int32).cpu().squeeze(-1)
    n_per_var = first[3].cpu()
    for gene in range(data.shape[0]):
        unique = torch.unique(bins[gene])
        assert torch.equal(unique, torch.arange(int(n_per_var[gene])))
    assert first[2] == int(n_per_var.max())


def _paper_length_data():
    """The longest paper trajectory (CeNGEN, 100,955 cells): guards the layout-sensitive reduction."""
    rng = np.random.default_rng(20261010)
    data = rng.lognormal(0.1, 1.0, size=(4, 100_955)).astype(np.float32)
    data[0, ::97] = data[0, 0]
    # Make the test sensitive to the distinction it protects: NumPy uses a different reduction tree for a
    # C-contiguous row than for the strided row presented by FastTENET's F-contiguous aligned matrix.
    c_sd = np.std(np.ascontiguousarray(data), axis=1, ddof=1)
    f_sd = np.std(np.asfortranarray(data), axis=1, ddof=1)
    assert np.any(c_sd.view(np.uint32) != f_sd.view(np.uint32))
    return data


def _constant_gene_data():
    rng = np.random.default_rng(41)
    data = rng.lognormal(0.1, 0.8, size=(32, 4096)).astype(np.float32)
    data[0] = 2.0
    return data


@pytest.mark.parametrize("make", [_constant_gene_data, _paper_length_data], ids=["32x4096", "4x100955"])
def test_cuda_binning_matches_the_numpy_reference(make):
    """CUDA FSBW-L = the FastTENET/NumPy reference bit for bit (bins, counts, bin_max)."""
    data = make()
    cuda = _discretize(data, "cuda")
    reference = _discretize(data, "numpy")
    assert torch.equal(cuda[0].to(torch.int32).cpu(), reference[0].to(torch.int32).cpu())
    assert torch.equal(cuda[1].cpu(), reference[1].cpu())
    assert cuda[2] == reference[2]
    assert torch.equal(cuda[3].cpu(), reference[3].cpu())


def test_auto_selects_cuda_for_gpu_fsbw_l():
    from tenex.transferentropy import TransferEntropyEngine

    rng = np.random.default_rng(7)
    data = rng.normal(size=(8, 256)).astype(np.float32)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    engine = TransferEntropyEngine(data=data, variable_names=names)
    result = engine.compute(
        accelerator="cuda",
        devices=0,
        backend="torch",
        binning_backend="auto",
        coarsening=False,
    )

    assert engine._last_run_info["binning_backend"] == "cuda"
    assert np.isfinite(result.matrix).all()


def test_cuda_backend_rejects_cpu_and_non_fsbw_l():
    from tenex.preprocess import discretize

    data = np.arange(120, dtype=np.float32).reshape(4, 30)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        discretize(
            data,
            device=torch.device("cpu"),
            binning_backend="cuda",
        )
    with pytest.raises(ValueError, match="supports only FSBW-L"):
        discretize(
            data,
            method="fsbw",
            device=torch.device("cuda:0"),
            binning_backend="cuda",
        )
