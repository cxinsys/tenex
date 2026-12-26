"""CPU-only smoke tests — runs on GitHub Actions (no GPU)."""
import numpy as np
import pytest
import torch


def test_import():
    import re
    from tenex import __version__
    from tenex.transferentropy import TransferEntropyEngine
    assert callable(TransferEntropyEngine)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:rc[1-9][0-9]*)?", __version__)


def test_kernel_registry():
    from tenex.kernels import registered_kernels
    names = [k.name for k in registered_kernels()]
    assert "Scatter-Add" in names
    assert "CPU-Kernel" in names
    assert "Full-SMEM" in names


def test_scatter_add_runs_only_by_name():
    from tenex.kernels import select_kernel
    from tenex.kernels import get_kernel
    assert select_kernel(7, False, 0, 0, None, False).name == "CPU-Kernel"
    for name in ("Scatter-Add", "scatter-add", "SCATTER_ADD", "scatter add"):
        assert get_kernel(name).name == "Scatter-Add"
    assert get_kernel("cpu_kernel").name == "CPU-Kernel"
    assert get_kernel("scatter_add").auto_selectable is False
    with pytest.raises(ValueError, match="CPU-Kernel supports at most 1024 bins"):
        select_kernel(1025, False, 0, 0, None, False)


def test_native_cpp_cpu():
    """The CPU wheel uses its compiled C++ kernel for TE."""
    from tenex.transferentropy import TransferEntropyEngine

    rng = np.random.RandomState(42)
    n_genes, n_time = 20, 100
    data = rng.randn(n_genes, n_time).astype(np.float32)
    node_name = np.array([f"gene_{i}" for i in range(n_genes)])

    w = TransferEntropyEngine(data=data, variable_names=node_name)
    result = w.compute(accelerator="cpu", binning_method='FSBW-L', kp=0.5, tau=1)

    assert result.shape == (n_genes, n_genes)
    assert result.kernel == "CPU-Kernel"
    assert np.all(np.diag(result) == 0)  # diagonal = 0
    assert not np.any(np.isnan(result))  # no NaNs


@pytest.mark.parametrize(
    ('requested', 'resolved'),
    [('auto', 'native'), ('numpy', 'numpy')],
)
def test_binning_backend_cpu(requested, resolved):
    # (binning_backend='numpy' is a setting of the torch backend)
    from tenex.transferentropy import TransferEntropyEngine

    rng = np.random.default_rng(7)
    data = rng.normal(size=(5, 40)).astype(np.float32)
    names = np.array([f'g{i}' for i in range(data.shape[0])])
    engine = TransferEntropyEngine(data=data, variable_names=names)
    result = engine.compute(accelerator='cpu', binning_backend=requested,
                            **({} if requested == 'auto' else {'backend': 'torch'}))

    assert result.shape == (5, 5)
    assert engine._last_run_info['binning_backend'] == resolved


@pytest.mark.parametrize('backend', ['', 'cupy', 'gpu', 'torch', None, True])
def test_binning_backend_rejects_invalid_values(backend):
    from tenex.transferentropy import TransferEntropyEngine

    data = np.arange(60, dtype=np.float32).reshape(3, 20)
    names = np.array(['a', 'b', 'c'])
    engine = TransferEntropyEngine(data=data, variable_names=names)
    with pytest.raises((TypeError, ValueError), match='binning_backend'):
        engine.compute(accelerator='cpu', binning_backend=backend)


def test_cuda_binning_backend_rejects_cpu_device():
    from tenex.transferentropy import TransferEntropyEngine

    data = np.arange(60, dtype=np.float32).reshape(3, 20)
    names = np.array(['a', 'b', 'c'])
    engine = TransferEntropyEngine(data=data, variable_names=names)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        engine.compute(accelerator='cpu', binning_backend='cuda')


def test_clear_cache():
    from tenex.transferentropy import TransferEntropyEngine

    rng = np.random.RandomState(42)
    n_genes, n_time = 10, 50
    data = rng.randn(n_genes, n_time).astype(np.float32)
    node_name = np.array([f"g{i}" for i in range(n_genes)])

    w = TransferEntropyEngine(data=data, variable_names=node_name)
    w.compute(accelerator="cpu", binning_method='FSBW-L', kp=0.5, tau=1)
    w.clear_cache()
    assert len(w._bin_arrs_cache) == 0


def test_unsigned_dtypes_of_every_pytorch_version():
    """Paths that name the unsigned 16, 32 and 64-bit types (torch.uint16 and wider exist from PyTorch 2.3; the Intel
    macOS wheel is tested with PyTorch 2.2): a uint16 array becomes a tensor with its values, a uint16 output goes back
    to the device with its values, and a CPU call of
    multivariate_gaussian_te returns zero for constant counts."""
    from tenex._result import ensure_tensor
    from tenex.multivariate import multivariate_gaussian_te
    from tenex.result import _Resident

    values = np.array([0, 7, 65535], dtype=np.uint16)
    assert ensure_tensor(values).to(torch.int64).tolist() == [0, 7, 65535]
    held = _Resident(values.copy())
    held.restore_device(torch.device("cpu"))
    assert held.device.to(torch.int64).tolist() == [0, 7, 65535]
    scores = multivariate_gaussian_te(np.ones((2, 6, 3), dtype=np.int32), [0], device="cpu")
    np.testing.assert_array_equal(scores.matrix, np.zeros((1, 3)))


def test_unsigned_pseudotime_cluster_labels():
    """Full wheels code integer labels. TE-only wheels must report the missing extension."""
    from tenex._ext import TE_ONLY
    from tenex.pseudotime._paga import _numeric_labels
    from tenex.pseudotime._slingshot import _cluster_codes

    if TE_ONLY:
        with pytest.raises(RuntimeError, match="Pseudotime is unavailable in the Apple TE-only wheel"):
            _cluster_codes(torch.tensor([2, 0, 1, 2]), torch.device("cpu"))
        return

    # every integer label type of this PyTorch (torch.uint16, uint32 and uint64 where they exist), on the CPU and on a
    # CUDA device (the coding through the signed view of the same width): the labels and codes of int64 labels
    wide = [getattr(torch, name) for name in ("uint16", "uint32", "uint64") if hasattr(torch, name)]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    expected = _cluster_codes(torch.tensor([2, 0, 1, 2], dtype=torch.int64), torch.device("cpu"))
    for device in devices:
        for dtype in (torch.uint8, torch.int16, torch.int32, torch.int64, *wide):
            labels = torch.tensor([2, 0, 1, 2], dtype=torch.int64, device=device).to(dtype)
            assert _numeric_labels(labels).cpu().tolist() == [2, 0, 1, 2], (device, dtype)
            codes, coded = _cluster_codes(labels, torch.device(device))
            assert codes.device.type == device and codes.dtype == torch.int64, (device, dtype)
            assert codes.cpu().tolist() == expected[0].tolist(), (device, dtype)
            assert torch.as_tensor(coded).cpu().to(torch.int64).tolist() == expected[1].tolist(), (device, dtype)
    if hasattr(torch, "uint64"):
        top = torch.tensor([2 ** 63, 1], dtype=torch.uint64)
        with pytest.raises(ValueError, match="above 2\\*\\*63 - 1"):
            _numeric_labels(top)
