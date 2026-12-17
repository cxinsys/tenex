"""External sort and disk-backed networks for FDR(use_p_values=True)."""

from __future__ import annotations

import numpy as np
import torch

from tenex.inference import make_grn
from tenex.inference.results import NetworkResult


def _count(p, src, names, alpha, rows):
    """Validate all tested pairs, excluding the diagonal even for reordered sources."""
    from tenex import _storage
    count = bad = 0
    first = None
    row = p.shape[1] * p.itemsize
    for start in range(0, len(src), rows):
        block = p[start:start + rows]
        diag = np.arange(len(block)), src[start:start + len(block)]
        invalid = ~np.isfinite(block) | (block < 0) | (block > 1)
        invalid[diag] = False
        if invalid.any():
            bad += int(invalid.sum())
            if first is None:
                i, j = divmod(int(invalid.argmax()), block.shape[1])
                first = (names[src[start + i]], names[j], float(block[i, j]))
        candidates = block <= alpha
        candidates[diag] = False
        count += int(candidates.sum())
        # (the rows read leave the memory when the p-values lie in a file of the workspace)
        _storage.drop(p, start * row, (start + len(block)) * row)
    if bad:
        raise ValueError(
            f"FDR(use_p_values=True): {bad} p-values of tested pairs are NaN or lie outside [0, 1] "
            f"(first {first[0]} -> {first[1]}: {first[2]!r})"
        )
    return count


def _grn(workspace, names, pairs, values, device):
    """The GRN of the mapped pairs and values: on the host as they are, on a GPU copied in blocks of edges that the
    host memory holds, each block of the files dropped once it is copied (the edges do not pass through the host at
    once)."""
    if device.type != "cuda":
        return make_grn(names, pairs, values)
    from tenex import _storage
    on_device = (torch.empty(pairs.shape, dtype=torch.int64, device=device),
                 torch.empty(values.shape, dtype=torch.float32, device=device))
    step = workspace.write_rows(20, len(values))
    for start in range(0, len(values), step):
        stop = min(len(values), start + step)
        for host, target in zip((pairs, values), on_device):
            target[start:stop].copy_(torch.from_numpy(np.ascontiguousarray(host[start:stop])))
            row = host.itemsize * (host.shape[1] if host.ndim == 2 else 1)
            _storage.drop(host, start * row, stop * row)
    return make_grn(names, *on_device)


def select(workspace, rule, scores, src, raw_p, p_genes, raw_te, te_genes, dev, keep_scores):
    """The selection of FDR(use_p_values=True) with storage="mmap". Each pass plans its host memory from the room at
    its start (tenex._storage: sort_plan, trim_bytes); the pipeline checked the least room of every pass before the
    scores (Workspace.check_fdr). The result does not depend on the plans."""
    from tenex import _storage, gaussian_te
    from tenex.inference.selectors import _host_rows
    from tenex.inference.surrogate_testing import _release_free_heap
    from tenex.result import PairBlock
    from tenex.te.result import _SourceRowsOutput

    def sort_plan(count, record):
        # (the freed heap of the passes before goes back to the system first, so that the room counts it; beside the
        # sort, a row of the p-values and of the TE that the native pass reads)
        _release_free_heap()
        return workspace.sort_plan(count, record, held + 12 * n)

    native = gaussian_te._module(False)
    names = scores.variable_names
    n, s = len(names), len(src)
    k = min(int(rule.top_k), s * max(0, n - 1))
    held = _storage.VECTOR_BYTES * n
    # (a first copy from the device of scores on a GPU, so that the code of the copies to the host is loaded before
    # the room is read: the rows then come over in runs that the plan counts)
    for value in (raw_p, raw_te):
        tensor = value.rows if isinstance(value, _SourceRowsOutput) else \
            value.values if isinstance(value, PairBlock) else value
        if torch.is_tensor(tensor) and tensor.device.type == "cuda" and tensor.numel():
            torch.empty(1, dtype=tensor.dtype).copy_(tensor.reshape(-1)[:1])
    # (the least room of every pass, before any of them: the check of a pipeline before its scores, here for scores
    # made before)
    _release_free_heap()
    workspace.need(held + _storage.selection_least(n, s, k, rule.dpi_trim), "the selection")
    rows = workspace.block(32 * max(1, n), s, held=held)
    rows = min(rows, workspace.write_rows(8 * n, s))
    p = _host_rows(raw_p, p_genes, src, names, "p-values", np.float64, rows, workspace=workspace)
    te = _host_rows(raw_te, te_genes, src, names, "scores", np.float32, rows, workspace=workspace)
    alpha = float(rule.alpha)
    count = _count(p, src, names, 1.0 if k else alpha, rows)
    workspace.check_disk(_storage.selection_disk(count, k, rule.dpi_trim))
    ids = torch.from_numpy(np.ascontiguousarray(src, dtype=np.int64))
    pt, tt = torch.from_numpy(p), torch.from_numpy(te)
    cutoff, left, through = -1.0, 0, 0
    if count:
        # the sorted p-values of the candidates: the cutoff, the p-values below it and those at or below it
        values = workspace.array((2, count), np.float64)
        cutoff, left, through = native.mapped_cutoff(pt, *_storage.file_of(p), ids, torch.from_numpy(values),
                                                     _storage.file_descriptor(values), alpha, k,
                                                     *sort_plan(count, 8))
        del values
    selected = k if through else 0
    record = 20 if k else 12
    pairs = workspace.array((selected if k else through, 2), np.int64)
    weights = workspace.array((len(pairs),), np.float32)
    if through:
        # the edges at or below the cutoff in the order of the GRN, then the GRN
        edges = workspace.array((2, through * record), np.uint8)
        plan = sort_plan(through, record)
        half, selected = native.mapped_order(pt, *_storage.file_of(p), tt, *_storage.file_of(te), ids,
                                             torch.from_numpy(edges), _storage.file_descriptor(edges), cutoff, k, left,
                                             through, *plan)
        native.mapped_edges(torch.from_numpy(edges), _storage.file_descriptor(edges), half, bool(k), selected, ids, n,
                            torch.from_numpy(pairs), _storage.file_descriptor(pairs), torch.from_numpy(weights),
                            _storage.file_descriptor(weights), plan[2])
        del edges
    grn = _grn(workspace, names, pairs, weights, dev)
    pre = None
    if rule.dpi_trim:
        pre = grn
        if selected:
            need, dense = _storage.trim_bytes(n, s, selected)
            run, fan, window = sort_plan(selected, 12)
            workspace.need(held + need + 2 * _storage.PAGE, "the DPI trim")
            room = _storage.selection_room()
            if room is not None:
                # (the windows of the reads and writes of the trim beside its lookup: two at most; a page each at
                # least, which the check above holds)
                window = max(_storage.PAGE // 12 * 12, min(window, (room - held - need) // 2 // 12 * 12))
            keyed = workspace.array((2, selected * 12), np.uint8)
            out = workspace.array((selected, 2), np.int64)
            out_weights = workspace.array((selected,), np.float32)
            kept = native.mapped_trim(torch.from_numpy(pairs), _storage.file_descriptor(pairs),
                                      torch.from_numpy(weights), _storage.file_descriptor(weights), ids, n,
                                      torch.from_numpy(keyed), _storage.file_descriptor(keyed),
                                      torch.from_numpy(out), _storage.file_descriptor(out),
                                      torch.from_numpy(out_weights), _storage.file_descriptor(out_weights),
                                      float(rule.dpi_trim_threshold), dense, run, fan, window)
            del keyed
            grn = _grn(workspace, names, out[:kept], out_weights[:kept], dev)
    return NetworkResult(
        method="fdr", grn=grn, pre_trim_grn=pre, scores=scores if keep_scores else None,
        plan={"device": str(dev), "alpha": alpha, "top_k": int(rule.top_k), "dpi_trim": bool(rule.dpi_trim),
              "use_p_values": True, "storage": "mmap", "max_host_memory": workspace.limit},
        timings=dict(scores.timings) if scores.timings else {}, backend=scores.backend,
    )
