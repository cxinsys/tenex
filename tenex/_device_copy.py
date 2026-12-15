"""Moves of tensors between CUDA devices go through host memory. A direct copy between two GPUs (peer to peer) gives
wrong values on hosts whose peer copies are broken while the driver reports peer access: on two RTX A5000 (driver 580)
every direct copy of every pair of GPUs and every size delivered no right value, while the copy through the host was
always right. So every move of a tensor to another GPU that the package makes, also one that a caller directs (a
result on one GPU and a call on another), goes through the host here, as the multi-GPU pools of the package do.
tests/test_device_copies.py fails on a direct copy between two GPUs anywhere else."""
import torch


def _target(device) -> torch.device:
    """``device`` as a torch.device, with the index of the current device for 'cuda'."""
    device = torch.device(device) if not isinstance(device, int) else torch.device('cuda', device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return device


def to_device(value, device, dtype=None) -> torch.Tensor:
    """``value`` (a tensor, an array of the CUDA array interface, or anything torch.as_tensor takes) as a tensor on
    ``device`` (with ``dtype`` when given), through host memory when it lies on another GPU."""
    device = _target(device)
    if not isinstance(value, torch.Tensor) and hasattr(value, '__cuda_array_interface__'):
        value = torch.as_tensor(value)                  # (on its own GPU, without a copy)
    if isinstance(value, torch.Tensor):
        if value.is_cuda and device.type == 'cuda' and value.device != device:
            value = value.cpu()
        return value.to(device=device, dtype=dtype) if dtype is not None else value.to(device)
    return torch.as_tensor(value, dtype=dtype, device=device)
