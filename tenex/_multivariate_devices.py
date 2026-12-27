"""Device policy and target partitioning for the two conditional estimators."""

from concurrent.futures import ThreadPoolExecutor

import torch

from tenex._device import ResolvedDevice, apple_group, resolve_device
from tenex._device_calls import carried, hold_for_call


def uses_cuda(*args, device=None, **kwargs):
    """Avoid initializing CUDA for host-only calls."""
    counts = args[0] if args else kwargs.get("counts")
    if isinstance(counts, torch.Tensor) and counts.is_cuda:
        return True
    if apple_group(device):
        return False
    if isinstance(device, ResolvedDevice):
        return device.is_cuda
    if isinstance(device, (str, torch.device)):
        return str(device).strip().lower().split(":")[0] not in ("cpu", "metal")
    return True


def resolve_counts(counts, device, context, *, stream_cuda=False):
    """Every worker needs all candidate sources. Histogram TE can stream CUDA inputs to the CPU."""
    resolved = resolve_device(device, input_device=counts.device, context=context)
    stream = stream_cuda and resolved.is_cpu
    if counts.device.type not in ("cpu", "cuda") or (counts.is_cuda and not (resolved.is_cuda or stream)):
        raise ValueError(f"{context}: move counts to CPU before using device={device!r}")
    if resolved.is_multi and counts.is_cuda and counts.device.index not in resolved.indices:
        raise ValueError(f"{context}: the GPU holding counts must be in the requested device list")
    if resolved.is_cuda:
        hold_for_call(resolved.indices)
    elif counts.is_cuda:
        hold_for_call((counts.device.index,))
    return resolved


def target_ranges(genes, indices):
    """Balanced, nonempty slices, in the user's device order."""
    n = min(genes, len(indices))
    return [(device, i * genes // n, (i + 1) * genes // n) for i, device in enumerate(indices[:n])]


def parallel_targets(counts, indices, compute):
    """Replicate the design inputs, emit only local target columns, gather on the first GPU.

    Each worker joins the caller's device lease and uses the caller's stream
    for that device. Native calls synchronize their outputs before returning.
    """
    ranges = target_ranges(counts.shape[2], indices)
    streams = {i: torch.cuda.current_stream(i) for i in indices}

    def worker(job):
        index, first, end = job
        with torch.cuda.device(index), torch.cuda.stream(streams[index]):
            local = counts
            if counts.is_cuda and counts.device.index != index:
                local = counts.to(torch.device("cuda", index))
            return compute(local, index, first, end)

    if counts.is_cuda:
        # Worker threads have their own current stream for the input device.
        streams[counts.device.index].synchronize()
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        parts = list(pool.map(carried(worker), ranges))
    return ranges, parts


def gather_columns(parts, ranges, position):
    """Collect a source-by-target output without padding the individual shards."""
    first = parts[0][position]
    if len(parts) == 1:
        return first
    result = first.new_empty((first.shape[0], ranges[-1][2]))
    for part, (_, start, end) in zip(parts, ranges):
        result[:, start:end].copy_(part[position])
    return result
