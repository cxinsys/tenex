"""Opt-in Core ML binary histogram counts, followed by the native host reducer."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import platform

import numpy as np
import torch

from tenex.kernels import TEKernel

# Bound FP16 counts and the working set independently of the input dimensions.
_WIDTH = 512
_TILE = 1024


@lru_cache(maxsize=1)
def _model():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("CoreML-Binary requires Apple Silicon")
    try:
        import coremltools as ct
        from coremltools.models.compute_plan import MLComputePlan
    except ImportError as exc:
        raise RuntimeError("CoreML-Binary requires the optional coremltools 9 package") from exc

    # Share the packaged operation and input layout with the native path.
    units = ct.ComputeUnit.CPU_AND_NE
    path = Path(__file__).resolve().parents[1] / "assets" / "Counts.mlpackage"
    model = ct.models.MLModel(str(path), compute_units=units)
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name.split(".")[-1] == "matmul":
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage and type(usage.preferred_compute_device).__name__ == "MLNeuralEngineComputeDevice":
                return model
    raise RuntimeError("Core ML did not prefer the Neural Engine for the binary histogram matmul")


def _joint(model, x, targets, sources, lag):
    # The mask for each target transition selects source ones. Subtract
    # these from the marginal to recover source zeros. Pad after masking.
    counts = np.zeros((3, len(targets), len(sources)), dtype=np.int32)
    totals = np.zeros((len(targets), 4), dtype=np.int32)
    source = np.zeros(len(sources), dtype=np.int32)
    mask = np.zeros((1, _TILE, _WIDTH), dtype=np.float16)
    past = np.zeros_like(mask)
    for start in range(0, x.shape[1] - lag, _WIDTH):
        end = min(start + _WIDTH, x.shape[1] - lag)
        state = 2*x[targets, start+lag:end+lag] + x[targets, start:end]
        past.fill(0)
        past[0, :len(sources), :end-start] = x[sources, start:end]
        # The four target masks partition the observations. Recover state 3
        # from the source marginal to save one prediction per tile.
        source += x[sources, start:end].sum(axis=1, dtype=np.int32)
        for key in range(3):
            mask.fill(0)
            # A short final tile uses the same padded history for every mask.
            selected = state == key
            mask[0, :len(targets), :end-start] = selected
            result = model.predict({"x": mask, "y": past})["counts"]
            counts[key] += result[0, :len(targets), :len(sources)].astype(np.int32)
            totals[:, key] += selected.sum(axis=1, dtype=np.int32)
    totals[:, 3] = x.shape[1] - lag - totals[:, :3].sum(axis=1, dtype=np.int32)
    return counts, totals, source


def _reduce(tables, samples):
    from tenex._cpu_math import cpu_math
    from tenex.kernels.cpu_kernel import _load_module
    return _load_module().reduce_binary_counts(
        *map(torch.from_numpy, tables), samples, cpu_math() != "fixed").numpy()


class CoreMLBinaryKernel(TEKernel):
    """Core ML CPU_AND_NE on pre-binarized host inputs. Never auto-selected."""
    name = "CoreML-Binary"
    supports_pairfree = True
    auto_selectable = False

    def supports_components(self, n_components):
        return n_components == 1

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes, n_per_var, source_filter):
        return not on_cuda and b_max in (1, 2) and not source_filter

    def compute_single_gpu(self, *args, **kwargs):
        raise ValueError("CoreML-Binary requires all sources and pair-free execution")

    def compute_pairfree(self, bin_arrs, n_vars, b_max, n_per_var, tau, device,
                         pair_offset=0, n_pairs_local=-1, **kwargs):
        n = n_vars
        if (torch.device(device).type != "cpu" or bin_arrs.device.type != "cpu"
                or bin_arrs.ndim != 3 or bin_arrs.shape[2] != 1 or len(bin_arrs) != n or n < 2
                or not 1 <= tau < bin_arrs.shape[1] or bin_arrs.shape[1]-tau >= 2**31
                or b_max not in (1, 2) or n_per_var.shape != (n,) or n_per_var.device.type != "cpu"
                or n_per_var.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                or n_per_var.min() < 1 or n_per_var.max() > b_max
                or bin_arrs.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                or bin_arrs.min() < 0 or (bin_arrs.amax((1, 2)).long() >= n_per_var.long()).any()):
            raise ValueError("CoreML-Binary requires binary host bins, a valid lag and one component")
        end = n*(n-1) if n_pairs_local == -1 else pair_offset + n_pairs_local
        if not 0 <= pair_offset <= end <= n*(n-1):
            raise ValueError("Invalid CoreML-Binary pair range")
        output = np.empty(end-pair_offset, dtype=np.float32)
        if not len(output):
            return output
        model = _model()
        x = bin_arrs[:, :, 0].numpy()

        def finish(tables, index, keep):
            scores = _reduce(tables, x.shape[1]-tau)
            output[index[keep]-pair_offset] = scores[keep]

        # Keep Core ML calls on the caller. Overlap them with one native
        # reduction, bounding live tables to two tiles and surfacing errors.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for i in range(pair_offset // (n-1), (end-1) // (n-1) + 1, _TILE):
                targets = np.arange(i, min(i+_TILE, (end-1) // (n-1) + 1))
                for j in range(0, n, _TILE):
                    sources = np.arange(j, min(j+_TILE, n))
                    t, s = targets[:, None], sources[None, :]
                    index = t*(n-1) + s - (s > t)
                    keep = (s != t) & (index >= pair_offset) & (index < end)
                    if keep.any():
                        tables = _joint(model, x, targets, sources, tau)
                        if pending is not None:
                            pending.result()
                        pending = pool.submit(finish, tables, index, keep)
            if pending is not None:
                pending.result()
        return output
