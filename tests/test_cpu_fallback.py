"""CPU-only smoke tests — runs on GitHub Actions (no GPU)."""
import numpy as np
import pytest
import torch


def test_import():
    import re
    from tenex import __version__
    from tenex.transferentropy import TransferEntropyEngine
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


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
