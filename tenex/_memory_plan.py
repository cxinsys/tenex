"""Memory plans of the chunked steps: the size of a chunk follows what the step needs and the memory available when it
is planned, so a step is split only when it does not fit. The values never depend on the plan (every chunked step
gives the same bits for any chunk size)."""


# The granule of the segments of the PyTorch allocator: a large allocation is rounded up to a multiple of it.
_SEGMENT_GRANULE = 2 << 20

# The PyTorch caching allocator (c10/core/AllocatorConfig.h and CUDACachingAllocator.cpp, the default configuration),
# in its granule g (_SEGMENT_GRANULE, 2 MiB; the tests of the split plans set a smaller one): a request is rounded up
# to g / 4096 (512 bytes); a block of at most g / 2 (1 MiB) comes from the small pool, whose segments are g, a larger
# one from the large pool, whose new segment is 10 g (20 MiB) for a block below 5 g (10 MiB) and the block rounded up
# to g otherwise. A request takes the smallest free block of its pool that holds it and splits off the rest as a free
# block (in the small pool any rest, in the large pool a rest above g / 2; a smaller rest stays in the block).


class UnsupportedAllocatorSettings(RuntimeError):
    """The settings of the PyTorch caching allocator (PYTORCH_ALLOC_CONF, PYTORCH_CUDA_ALLOC_CONF) name an allocator
    whose segments the memory plans do not model (backend:cudaMallocAsync)."""


_CONFIG = {}                # the parsed settings of the allocator, by their text
_TORCH_C = None
_TORCH_CUDA = None
_BACKEND = None              # the backend of the allocator, once CUDA started
_ENV_TEXT = None            # the settings of the environment, read once (PyTorch reads them when it starts)


def _allocator_settings() -> dict:
    """The settings of the PyTorch caching allocator that change where it puts a block, from the settings that PyTorch
    holds (torch._C._accelerator_getAllocatorSettings, also after torch.cuda.memory._set_allocator_settings), else
    PYTORCH_CUDA_ALLOC_CONF when it is set, else PYTORCH_ALLOC_CONF (the order in which PyTorch 2.12 reads them):
    'divisions' (roundup_power2_divisions: 17 values, one for each power-of-two interval of request sizes from 1 MiB to
    64 GiB, 0 or 1 for none), 'max_split' (max_split_size_mb in bytes, None for none), 'non_split_rounding'
    (max_non_split_rounding_mb in bytes, 20 MiB by default: a request of at least max_split takes a cached block only
    below the request and this), 'large_segment' (large_segment_size_mb in bytes, 20 MiB by default: the segment of a
    request below 10 MiB, and the page of an expandable segment) and 'expandable' (expandable_segments). The plans model
    every setting that changes where the allocator puts a block; the others (garbage_collection_threshold, the pinned
    memory and the locks) do not. backend:cudaMallocAsync raises UnsupportedAllocatorSettings (a RuntimeError): its
    allocator has no segments that the plans could model, so a device plan under it is refused, with that error, before
    any work (unset backend:cudaMallocAsync, or use the native caching allocator of PyTorch). Host plans do not read the
    settings (_settings_for)."""
    global _TORCH_C, _TORCH_CUDA
    if _TORCH_C is None:
        import torch
        _TORCH_C, _TORCH_CUDA = torch._C, torch.cuda
    try:
        text = _TORCH_C._accelerator_getAllocatorSettings() or ''
    except (AttributeError, RuntimeError):
        text = ''
    global _BACKEND, _ENV_TEXT
    if _BACKEND is None:
        # (the backend of the allocator is fixed when CUDA starts; read once it is)
        try:
            backend = _TORCH_C._cuda_getAllocatorBackend()
            if _TORCH_CUDA.is_initialized():
                _BACKEND = backend
        except (AttributeError, RuntimeError):
            backend = 'native'
    else:
        backend = _BACKEND
    if not text:
        if _ENV_TEXT is None:
            import os
            # (PyTorch 2.12 reads PYTORCH_CUDA_ALLOC_CONF when it is set, also empty, else PYTORCH_ALLOC_CONF)
            _ENV_TEXT = (os.environ['PYTORCH_CUDA_ALLOC_CONF'] if 'PYTORCH_CUDA_ALLOC_CONF' in os.environ
                         else os.environ.get('PYTORCH_ALLOC_CONF', ''))
        text = _ENV_TEXT
    # (with the granule, which the large segment and the default rule are made of: the tests of the split plans set a
    # smaller one)
    key = (text, backend, int(_SEGMENT_GRANULE))
    if key in _CONFIG:
        return _CONFIG[key]
    import re
    settings = {'divisions': [0] * 17, 'max_split': None, 'expandable': False, 'large_segment': 10 * _SEGMENT_GRANULE,
                'non_split_rounding': 10 * _SEGMENT_GRANULE}
    if backend != 'native' or re.search(r'backend\s*:\s*cudaMallocAsync', text):
        raise UnsupportedAllocatorSettings(
            f'the PyTorch allocator runs with {text or backend!r}: the memory plans of tenex model the segments of its '
            'native caching allocator only (unset backend:cudaMallocAsync)')
    found = re.search(r'roundup_power2_divisions\s*:\s*(\[[^\]]*\]|\d+)', text)
    if found:
        value = found.group(1)
        if value.startswith('['):
            # (parseRoundUpPower2Divisions of PyTorch: the first interval also sets the intervals below it, each later
            # one its own, and '>' the intervals above the last one)
            last, first = 0, True
            for part in value[1:-1].split(','):
                if ':' not in part:
                    continue
                bound, count = (item.strip() for item in part.split(':', 1))
                count = int(count)
                if bound == '>':
                    for i in range(last + 1, 17):
                        settings['divisions'][i] = count
                else:
                    index = min(16, max(0, int(bound).bit_length() - 1))
                    if first:
                        for i in range(0, index):
                            settings['divisions'][i] = count
                        first = False
                    settings['divisions'][index] = count
                    last = index
        else:
            settings['divisions'] = [int(value)] * 17
    found = re.search(r'max_split_size_mb\s*:\s*(\d+)', text)
    if found:
        settings['max_split'] = int(found.group(1)) << 20
    found = re.search(r'max_non_split_rounding_mb\s*:\s*(\d+)', text)
    if found:
        settings['non_split_rounding'] = int(found.group(1)) << 20
    found = re.search(r'large_segment_size_mb\s*:\s*(\d+)', text)
    if found:
        settings['large_segment'] = int(found.group(1)) << 20
    found = re.search(r'expandable_segments\s*:\s*(\w+)', text)
    settings['expandable'] = bool(found) and found.group(1).lower() == 'true'
    settings['default'] = (max(settings['divisions']) <= 1 and settings['max_split'] is None
                           and not settings['expandable'] and settings['large_segment'] == 10 * _SEGMENT_GRANULE)
    _CONFIG[key] = settings
    return settings


# The settings of an allocator without any setting: the rules of host plans, which read no setting of the device
# allocator (_settings_for)
_DEFAULT_SETTINGS = {'divisions': [0] * 17, 'max_split': None, 'expandable': False,
                     'large_segment': 10 * _SEGMENT_GRANULE, 'non_split_rounding': 10 * _SEGMENT_GRANULE,
                     'default': True}


def _settings_for(device):
    """The allocator settings of a plan for ``device``: those of the PyTorch caching allocator (_allocator_settings) for
    a CUDA device or None (a device plan), and none for the host, whose plans count the same segments but must not
    fail on the settings of the device allocator (backend:cudaMallocAsync, or a value that PyTorch would refuse when
    CUDA starts)."""
    if device is None:
        return _allocator_settings()
    import torch
    return _allocator_settings() if torch.device(device).type == 'cuda' else _DEFAULT_SETTINGS


def _request_bytes(size, unit, settings=None) -> int:
    """The bytes of the block of a request of ``size`` bytes (round_size of the allocator): whole units of 512 bytes,
    or the next of the roundup_power2_divisions of its power-of-two interval (_allocator_settings)."""
    size = int(size)
    if size < unit:
        return unit
    divisions = (settings or _allocator_settings())['divisions'][min(16, max(0, size.bit_length() - 1 - 20))]
    if divisions > 1 and size > unit * divisions and size & (size - 1):
        floor = 1 << (size.bit_length() - 1)
        step = floor >> (divisions.bit_length() - 1)
        if step == 0:
            return floor << 1
        low = size & ~(step - 1)
        return size if low == size else low + step
    return -(-size // unit) * unit


def _new_segment_bytes(size, g, small, settings=None) -> int:
    """The bytes of the new segment that the allocator makes for a block of ``size`` bytes: g of the small pool, the
    large segment (large_segment_size_mb, 10 g by default) for a block below 5 g, else the block in whole granules (with
    expandable_segments, the large pool grows in pages of the large segment)."""
    if small:
        return g
    settings = settings or _allocator_settings()
    large = settings['large_segment']
    if settings['expandable']:
        return -(-size // large) * large
    return large if size < 5 * g else -(-size // g) * g


def _large_segment_bytes() -> int:
    """The segment of a request below 10 MiB (large_segment_size_mb), 20 MiB when the settings cannot be read."""
    try:
        return int(_allocator_settings()['large_segment'])
    except Exception:           # noqa: BLE001 (the text of an error: the default)
        return 10 * int(_SEGMENT_GRANULE)


def _takes(block, size, settings=None) -> bool:
    """Whether a free block of ``block`` bytes of the large pool takes a request of ``size`` bytes under
    max_split_size_mb: a request below it never takes a block of at least it, and a request of at least it takes a
    block below the request plus max_non_split_rounding_mb (10 g by default) only."""
    settings = settings or _allocator_settings()
    limit = settings['max_split']
    if limit is None:
        return True
    if size < limit:
        return block < limit
    return block < size + settings['non_split_rounding']


def _keeps_rest(rest, g, unit, small, size, settings=None) -> bool:
    """Whether the allocator splits off the rest of a block (a free block of its own): in the small pool a rest of a
    unit or more, in the large pool a rest above g / 2 (any rest of a unit with expandable_segments), and never for a
    request of max_split_size_mb or more."""
    settings = settings or _allocator_settings()
    if small:
        return rest >= unit
    if settings['expandable']:
        return rest >= unit
    if settings['max_split'] is not None and size >= settings['max_split']:
        return False
    return 2 * rest > g


def reserved_bytes(*sizes, free_blocks=None, settings=None) -> int:
    """The device bytes that the PyTorch caching allocator reserves (torch.cuda.memory_reserved) for tensors of
    ``sizes`` bytes allocated in this order on one stream of a device whose cache holds no free block, all of them held
    at once (a size of 0 or less allocates nothing). The free memory of the device drops by the same bytes, as every
    segment is a whole number of 2 MiB pages. Free blocks in the cache can make a step take more new bytes than this,
    or fewer: a tensor that a free block takes changes how the tensors after it pack into new segments. The item of
    the observed TE of the Gaussian surrogate test took 41,943,040 new bytes beside the free blocks of its stage on the
    RTX PRO 6000, where its count from an empty cache was 35,651,584. So a plan of a step that runs beside segments
    that the process holds with tensors counts with their free blocks.
    free_blocks: (small, large), the sizes of the free blocks of the segments that the process holds with tensors in
    the small and in the large pool (held_free_blocks): the tensors take them first, as the allocator places them
    (best fit, the rest of a split block kept), and only the new segments count.
    A pure function of the sizes, the free blocks and the settings: the counts are kept by those (_RESERVED_SEEN),
    so that a plan that counts the same tensors again (the rooms of a ladder, the bisections of a chunk) counts them
    once. The key holds every input of the count: the sizes, the free blocks of the snapshot (a device enters the count
    only through them), and each setting of the allocator that the count reads (round-up divisions, max_split_size_mb,
    expandable segments, the large segment and the non-split rounding, as PyTorch holds them now:
    _allocator_settings), and the granule of the count. At most _RESERVED_SEEN_MAX counts are kept, then the store starts again."""
    settings = settings or _allocator_settings()
    key = (sizes, None if free_blocks is None else tuple(tuple(blocks) for blocks in free_blocks),
           tuple(settings['divisions']), settings['max_split'], settings['expandable'], settings['large_segment'],
           settings['non_split_rounding'], settings['default'], int(_SEGMENT_GRANULE))
    try:
        return _RESERVED_SEEN[key]
    except (KeyError, TypeError):           # (TypeError: a size that cannot be a key, counted without the store)
        pass
    total = _reserved_count(sizes, free_blocks, settings)
    try:
        if len(_RESERVED_SEEN) >= _RESERVED_SEEN_MAX:
            _RESERVED_SEEN.clear()
        _RESERVED_SEEN[key] = total
    except TypeError:
        pass
    return total


# The counts of reserved_bytes by their sizes, free blocks and settings (a pure function: kept, at most
# _RESERVED_SEEN_MAX of them, then started again, so that a long process that plans many shapes holds a few MB at most)
_RESERVED_SEEN = {}
_RESERVED_SEEN_MAX = 1 << 14


def _reserved_count(sizes, free_blocks, settings) -> int:
    """reserved_bytes of ``sizes`` beside ``free_blocks`` under ``settings`` (the count itself)."""
    import bisect
    g = int(_SEGMENT_GRANULE)
    unit = max(1, g // 4096)
    total = 0
    # the sizes of the free blocks of the small and of the large pool, sorted
    pools = ([], []) if free_blocks is None else tuple(sorted(int(b) for b in blocks) for blocks in free_blocks)
    if settings['default']:
        # (the default settings: the rule above, without the calls of the settings)
        for size in sizes:
            size = int(size)
            if size <= 0:
                continue
            size = -(-size // unit) * unit
            small = 2 * size <= g
            free = pools[0 if small else 1]
            index = bisect.bisect_left(free, size)
            if index < len(free):
                block = free.pop(index)
            else:
                block = g if small else 10 * g if size < 5 * g else -(-size // g) * g
                total += block
            rest = block - size
            if (rest >= unit) if small else (2 * rest > g):
                bisect.insort(free, rest)
        return total
    tails = [0, 0]              # (the free tails of the expandable segments of the two pools, expandable_segments)
    for size in sizes:
        size = int(size)
        if size <= 0:
            continue
        size = _request_bytes(size, unit, settings)
        small = 2 * size <= g
        free = pools[0 if small else 1]
        index = bisect.bisect_left(free, size)
        while index < len(free) and not small and not _takes(free[index], size, settings):
            index += 1
        if settings['expandable']:
            # (one segment of each pool that grows by pages: the free end of the segment, its tail, takes a request
            # that fits it as a free block does, and a request that no free block holds takes the tail and the pages
            # that it lacks)
            tail = tails[0 if small else 1]
            if tail >= size and (index >= len(free) or tail < free[index]):
                tails[0 if small else 1] = tail - size
                continue
            if index >= len(free):
                page = g if small else settings['large_segment']
                grow = -(-(size - tail) // page) * page
                total += grow
                tails[0 if small else 1] = tail + grow - size
                continue
        if index < len(free):
            block = free.pop(index)
        else:
            block = _new_segment_bytes(size, g, small, settings)
            total += block
        rest = block - size
        if _keeps_rest(rest, g, unit, small, size, settings):
            bisect.insort(free, rest)
    return total


def stable_sort_sizes(n: int, key_bytes: int) -> tuple:
    """The device tensors that torch.sort of n keys of key_bytes bytes takes beyond the keys, in the order of their
    allocation: its sorted keys and their order (the outputs), the order before the sort (int64), and one temporary
    storage of the radix sort that holds the alternate keys and orders (key_bytes + 8 bytes a key) with its tables (at
    most a quarter of a byte a key and 32 KiB). From the allocator trace of torch.sort (PyTorch 2.12 with CUDA 13.2,
    RTX PRO 6000; 2e4 to 1e7 int32 and float64 keys, stable or not; below about 1,000 keys it takes no temporary
    storage): one tensor, so that 131,072 float64 keys take a segment of 20 MiB for its 2.1 MB (counted as tensors of
    1 MiB, the plan of the pooled ranges of the surrogate test took the small segments of 2 MiB and the sort ran out
    of memory under a memory fraction of 0.2 of the peak of the test on the RTX PRO 6000). A sort of the rows of a
    matrix along its last dimension takes at most these for all its keys. The one rule of the sorts of every plan."""
    n = int(n)
    return (key_bytes * n, 8 * n, 8 * n, (key_bytes + 8) * n + -(-n // 4) + (32 << 10))


def unique_sizes(n: int, key_bytes: int) -> tuple:
    """The device tensors that torch.unique(x, sorted=True, return_inverse=True) of n keys of key_bytes bytes takes
    beyond the keys, held at one time at its peak, in the order of their allocation: the stable sort of the keys with
    their order (stable_sort_sizes), then a count of 8 bytes and a scan storage of at most n / 64 bytes and 1 KiB. From
    the allocator history of torch.unique (PyTorch 2.12 with CUDA 13.2, RTX 2080 Ti; 1e3 to 8.4e6 int64 keys): the sort
    of the keys, then the unique values, their counts and the inverse, at most four tensors of 8 bytes a key, which the
    segments of the sort hold; tests/test_unique_sizes.py compares it with the peak of torch.unique."""
    n = int(n)
    return stable_sort_sizes(n, key_bytes) + (8, n // 64 + 1024)


def segmented_sort_sizes(rows: int, width: int, key_bytes: int) -> tuple:
    """The device tensors of torch.sort of the rows of a contiguous (rows, width) matrix along its last dimension, keys
    of key_bytes bytes, beyond the keys, in the order of their allocation. From the allocator trace of torch.sort
    (PyTorch 2.12 with CUDA 13.2, float32 rows of 100 to 100,000 values, 1 to 20,000 rows, on an RTX PRO 6000 and an
    RTX 2080 Ti): up to 4,096 values a row the sort runs in place on its outputs, the sorted keys and their int64 order,
    with one table of 8 bytes a value of a row (12.0 bytes a float32 key); above, a segmented radix sort adds two int64
    orders, the int64 segment keys of every value, an alternate copy of the keys and its temporary storage (key_bytes +
    8 bytes a key and its tables) and one more table. The tables follow the tiles of the sort, which depend on the
    device: at most 0.18 bytes a key each on the RTX PRO 6000 and 0.38 on the RTX 2080 Ti, counted as half a byte a
    key and 32 KiB (44.2 and 44.8 bytes a float32 key measured, against 32.2 for the sort of one row,
    stable_sort_sizes)."""
    rows, width = int(rows), int(width)
    n = rows * width
    if width <= 4096:
        return (key_bytes * n, 8 * n, 8 * width)
    table = -(-n // 2) + (32 << 10)
    return (key_bytes * n, 8 * n, 8 * n, 8 * n, key_bytes * n, (key_bytes + 8) * n + table, table)


def held_free_blocks(device) -> tuple:
    """(small, large): the sizes of the free blocks of the segments of the PyTorch allocator on CUDA device ``device``
    that also hold tensors, in its small and in its large pool (torch.cuda.memory_snapshot), of the current stream
    (the allocator gives a tensor the blocks of its stream only). A tensor that one of them takes makes no new segment
    (the allocator takes a free block of its pool before a new segment); the segments without a tensor count in the
    room of the device instead (device_room_parts, released when a segment does not fit). For reserved_bytes,
    blocks_fit and placed_items."""
    from tenex._device_calls import hold_pending
    hold_pending()                      # (a read of the cache of the device: a memory plan, the pending GPUs first)
    import torch
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(index).cuda_stream)
    pools = ([], [])
    for segment in torch.cuda.memory_snapshot():
        if segment.get('device') != index or int(segment.get('stream', stream)) != stream or \
                not segment.get('active_size'):
            continue
        large = segment.get('segment_type') == 'large'
        pools[1 if large else 0].extend(int(block['size']) for block in segment.get('blocks', ())
                                        if block.get('state') == 'inactive')
    return pools


class _Counters:
    """The counters of the PyTorch allocator of a device (allocator_stats), read by their flat names
    ('reserved_bytes.all.current', 'num_alloc_retries', ...) from the nested table."""

    def __init__(self, nested):
        self._nested = nested

    def get(self, key, default=0):
        value = self._nested
        for part in str(key).split('.'):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def allocator_stats(device) -> _Counters:
    """The counters of the PyTorch allocator of CUDA device ``device`` in one read of its nested table
    (torch.cuda.memory_stats_as_nested_dict: about 13 us on the RTX 2080 Ti host), read by their flat names. The flat
    table of torch.cuda.memory_stats, which torch.cuda.memory_allocated and memory_reserved read too, takes about
    0.3 ms there: a plan reads the counters through this function (tests/test_plans_count_held_free_blocks.py)."""
    import torch
    from tenex._device_calls import hold_pending
    hold_pending()                      # (a read of the cache of the device: a memory plan, the pending GPUs first)
    index = device if isinstance(device, int) else torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    # (through torch.cuda.memory, where torch.cuda.memory_stats reads it too)
    return _Counters(torch.cuda.memory.memory_stats_as_nested_dict(int(index)))


# The held free blocks of the last snapshot of each device, by the state of its allocator then (plan_free_blocks).
_plan_blocks_seen = {}
# (the readings of plan_free_blocks within frozen_free_blocks, in each thread)
_frozen_blocks = None
# (the scopes of frozen_free_blocks open in every thread and whether the cyclic collector ran before the first)
_frozen_gc_state = [0, False]
_frozen_gc_lock = None


class frozen_free_blocks:
    """Within it, plan_free_blocks reads the held free blocks of each device once and gives that reading to every later
    plan of the calling thread: for a stretch of plans between which the thread allocates and frees nothing (the rooms
    of the ladder of the Gaussian surrogate test, which counts the same shapes at hundreds of rooms), so that the
    counters of the allocator are not read again for each count. Exact: the blocks change only with an allocation or a
    free. Nested: the outer one keeps its readings. With the private hook check_frozen_blocks set (tenex._hooks; the
    tests set it, tests/conftest.py) it checks that: the counts of the allocations and frees of each device that it read are the
    same when it ends, else it raises FrozenBlocksError, so that an edit that allocates inside the plans is found
    instead of leaving them a stale reading."""

    def __enter__(self):
        global _frozen_blocks, _frozen_gc_lock
        import gc
        import threading
        if _frozen_blocks is None:
            _frozen_blocks = threading.local()
        if _frozen_gc_lock is None:
            _frozen_gc_lock = threading.Lock()
        self.outer = getattr(_frozen_blocks, 'blocks', None) is not None
        if not self.outer:
            # (the cyclic collector stays off for the scope: the plans of the scope hold no CUDA tensor, so nothing
            # else frees there, and the reading of the held free blocks stays exact. A free from a cyclic collection
            # inside the scope gave a stale reading, which can understate a need, and the check raised: the call with
            # room after a cold first call that ran, at the cold row of 28 pages of the gaussian_surrogate family of
            # the edge gate, RTX 2080 Ti. No collection runs at the start: a full one took 44 ms in a process of the
            # package, and the ladder opens a scope for each plan of a route, several in a call of 0.2 s. With several
            # threads in scopes at once, the first to enter turns the collector off and the last to leave restores it)
            with _frozen_gc_lock:
                if _frozen_gc_state[0] == 0:
                    _frozen_gc_state[1] = gc.isenabled()
                    gc.disable()
                _frozen_gc_state[0] += 1
            _frozen_blocks.blocks = {}
            _frozen_blocks.counts = {}
        return self

    def __exit__(self, kind, *exc):
        if self.outer:
            return False
        import gc
        counts, _frozen_blocks.blocks, _frozen_blocks.counts = _frozen_blocks.counts, None, None
        try:
            if kind is None:
                # (the counts before the collector is on again: a collection that it starts at once frees cyclic
                # garbage of earlier work, which is not a free of the scope)
                for index, before in counts.items():
                    after = _allocation_counts(index)
                    if after != before:
                        raise FrozenBlocksError(
                            f'GPU {index} allocated or freed inside frozen_free_blocks (allocations and frees '
                            f'{before} at its start, {after} at its end): the plans of the scope read a stale reading '
                            f'of its held free blocks')
        finally:
            with _frozen_gc_lock:
                _frozen_gc_state[0] -= 1
                if _frozen_gc_state[0] == 0 and _frozen_gc_state[1]:
                    gc.enable()
        return False


class FrozenBlocksError(RuntimeError):
    """An allocation or a free on a device inside frozen_free_blocks (the hook check_frozen_blocks)."""


def _allocation_counts(index) -> tuple:
    """(allocations, frees) of the blocks of the allocator of CUDA device ``index`` so far (allocator_stats)."""
    stats = allocator_stats(index)
    return int(stats.get('allocation.all.allocated')), int(stats.get('allocation.all.freed'))


def plan_free_blocks(device):
    """The held free blocks (held_free_blocks: (small, large)) that a step planned now on CUDA device ``device`` runs
    beside, or None when there are none: the cheap counters of the allocator first (reserved beyond allocated, then
    the free parts of its split segments), the snapshot only when segments that hold tensors have free parts. The
    blocks of a snapshot are kept for the same state of the allocator (its allocated and reserved bytes, its counts of
    allocations and frees of blocks and segments, and the current stream), so that a plan that asks again in a loop
    reads the snapshot once. None for a device that is not a CUDA device or before CUDA is initialized."""
    import torch
    if device is None or not torch.cuda.is_initialized():
        return None
    device = torch.device(device) if not isinstance(device, int) else torch.device('cuda', device)
    if device.type != 'cuda':
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    frozen = None if _frozen_blocks is None else getattr(_frozen_blocks, 'blocks', None)
    if frozen is not None:
        if index not in frozen:
            from tenex import _hooks
            if _hooks.get('check_frozen_blocks'):
                _frozen_blocks.counts[index] = _allocation_counts(index)
            frozen[index] = _read_free_blocks(index)
        return frozen[index]
    return _read_free_blocks(index)


def _read_free_blocks(index):
    """plan_free_blocks of CUDA device ``index``: the counters, then the snapshot kept for the same state."""
    import torch
    # (one read of the counters: allocator_stats)
    stats = allocator_stats(index)
    allocated = int(stats.get('allocated_bytes.all.current'))
    reserved = int(stats.get('reserved_bytes.all.current'))
    if reserved - allocated <= 0 or int(stats.get('inactive_split_bytes.all.current')) <= 0:
        return None
    state = (allocated, reserved, int(torch.cuda.current_stream(index).cuda_stream),
             *(int(stats.get(key)) for key in ('allocation.all.allocated', 'allocation.all.freed',
                                               'segment.all.allocated', 'segment.all.freed')))
    seen = _plan_blocks_seen.get(index)
    if seen is not None and seen[0] == state:
        return seen[1]
    # (the native pipeline reads them from the snapshot of the allocator in C++: the snapshot of Python builds an
    # object for every block, 2.4 ms at 300 segments on the RTX 2080 Ti host)
    from tenex.native import _native_extension
    small, large = _native_extension().held_free_blocks(int(index))
    blocks = (list(small), list(large))
    _plan_blocks_seen[index] = (state, blocks)
    return blocks


def device_reserved_bytes(device, *sizes) -> int:
    """The new device bytes of tensors of ``sizes`` bytes (allocated in this order and held at one time) of a step on
    CUDA device ``device`` beside the segments that the process holds there: the more of reserved_bytes from an empty
    cache and of reserved_bytes beside the held free blocks of now (plan_free_blocks). A free block that takes a first
    tensor can make the later ones pack into more new segments than from an empty cache (cached_need), and an earlier
    step of the same call can take the free blocks first, which leaves the count of an empty cache. ``device`` None
    (a step of the host, or a device that the caller does not know): the count of an empty cache. A list or tuple of
    devices (a plan that every device of a call runs, each beside its own segments): the most of them."""
    need = reserved_bytes(*sizes)
    if isinstance(device, (list, tuple)):
        for each in device:
            blocks = plan_free_blocks(each)
            if blocks is not None and (blocks[0] or blocks[1]):
                need = max(need, reserved_bytes(*sizes, free_blocks=blocks))
        return need
    blocks = plan_free_blocks(device)
    if blocks is not None and (blocks[0] or blocks[1]):
        need = max(need, reserved_bytes(*sizes, free_blocks=blocks))
    return need


def cached_blocks(device) -> tuple:
    """(small_free, large_free, small_whole, large_whole, other_whole): the cache of the PyTorch allocator on CUDA
    device ``device`` (torch.cuda.memory_snapshot), by what a tensor of the current stream can do with it: the free
    blocks of the segments of the stream that also hold tensors (held_free_blocks), in the small and in the large pool;
    the segments of the stream that hold no tensor (whole), which a tensor takes like a free block (the smallest that
    holds it, split), after which the segment holds a tensor and is no longer released, and which the allocator
    releases when an allocation finds no block and no room for a new segment; and the bytes of the segments of other
    streams that hold no tensor, which only that release frees. The rule of cached_fit and cached_need (blocks_fit and
    blocks_need of the native plans, "whole")."""
    from tenex._device_calls import hold_pending
    hold_pending()                      # (a read of the cache of the device: a memory plan, the pending GPUs first)
    import torch
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(index).cuda_stream)
    small_free, large_free, small_whole, large_whole, other_whole = [], [], [], [], []
    for segment in torch.cuda.memory_snapshot():
        if segment.get('device') != index:
            continue
        large = segment.get('segment_type') == 'large'
        mine = int(segment.get('stream', stream)) == stream
        if not segment.get('active_size'):
            (large_whole if large else small_whole).append(int(segment['total_size'])) if mine else \
                other_whole.append(int(segment['total_size']))
        elif mine:
            (large_free if large else small_free).extend(int(block['size']) for block in segment.get('blocks', ())
                                                         if block.get('state') == 'inactive')
    return small_free, large_free, small_whole, large_whole, other_whole


def cached_fit(sizes, cache, fresh, share=None) -> bool:
    """Whether tensors of ``sizes`` bytes (allocated in this order and held at one time) fit as the PyTorch allocator
    places them beside the cache ``cache`` (cached_blocks), with ``fresh`` bytes of new segments: a tensor takes the
    smallest free block of its pool that holds it, a free part of a held segment or a segment that holds no tensor
    (which then holds one), keeping the rest free when the allocator splits it; else a new segment out of the fresh
    bytes, and when they do not hold it the allocator releases the segments that still hold no tensor (``share`` of
    their bytes count, the share of a retry; all of them by default) and tries again. A segment that a tensor took is
    no longer released. Of a free part of a held segment and a segment that holds no tensor of the same size, the plan
    takes the segment, which then is not released: the allocator takes the older block (the order of registration of
    its Block objects, which the snapshot does not show), and a plan that takes the segment never counts less than the
    allocator needs."""
    import bisect
    settings = _allocator_settings()
    g = int(_SEGMENT_GRANULE)
    unit = max(1, g // 4096)
    scale = SHARE_ONE if share is None else int(share)
    small_free, large_free, small_whole, large_whole, other_whole = cache
    # (size, held) of the free blocks of each pool, sorted: of blocks of the same size the segments that hold no tensor
    # (held False) come first
    pools = (sorted([(int(b), True) for b in small_free] + [(int(b), False) for b in small_whole]),
             sorted([(int(b), True) for b in large_free] + [(int(b), False) for b in large_whole]))
    others = sum(int(b) for b in other_whole)
    fresh = int(fresh)
    released = False
    tails = [0, 0]              # (the free tails that the expandable segments grow from in this plan; the tail of a
    #                             segment cached before it is counted as a free block, which does not grow)
    for size in sizes:
        size = int(size)
        if size <= 0:
            continue
        size = _request_bytes(size, unit, settings)
        small = 2 * size <= g
        free = pools[0 if small else 1]
        index = bisect.bisect_left(free, (size, False))
        while index < len(free) and not small and not _takes(free[index][0], size, settings):
            index += 1
        grow = None
        if settings['expandable']:
            # (as reserved_bytes: the tail takes a request that fits it, else the request takes the tail and pages)
            tail = tails[0 if small else 1]
            if tail >= size and (index >= len(free) or tail < free[index][0]):
                tails[0 if small else 1] = tail - size
                continue
            if index >= len(free):
                page = g if small else settings['large_segment']
                grow = -(-(size - tail) // page) * page
        if index < len(free):
            block, _ = free.pop(index)
        else:
            block = _new_segment_bytes(size, g, small, settings) if grow is None else grow
            if block > fresh and not released:
                # (the release of the segments that hold no tensor, once)
                wholes = sum(b for pool in pools for b, held in pool if not held) + others
                fresh += wholes * scale // SHARE_ONE
                for pool in pools:
                    pool[:] = [item for item in pool if item[1]]
                released = True
            if block > fresh:
                return False
            fresh -= block
            if grow is not None:
                tails[0 if small else 1] += grow - size
                continue
        rest = block - size
        if _keeps_rest(rest, g, unit, small, size, settings):
            bisect.insort(free, (rest, True))
    return True


def cached_need(sizes, cache, above=None) -> int:
    """The device memory that tensors of ``sizes`` bytes take beside the cache ``cache`` (cached_blocks), in the terms
    of device_room (new segments and the cached segments that hold no tensor): the least fresh bytes, in whole
    granules and above ``above`` (the fresh bytes of a room in which they did not fit, so that a refusal states more
    than that room), with which they fit as the allocator places them (cached_fit), and the bytes of the cached
    segments that hold no tensor. The fit need not grow with the fresh bytes (a new segment can take the place of a
    free block), so the least count of the bisection is checked and the next one that fits is taken above it."""
    g = int(_SEGMENT_GRANULE)
    wholes = sum(int(b) for blocks in cache[2:] for b in blocks)
    low = 0 if above is None else max(0, int(above)) // g + 1
    # (the top of the search is a count that fits: the count of an empty cache, or more. A free block that takes a
    # first tensor changes how the later ones pack, so beside held free blocks the tensors can take more new bytes than
    # from an empty cache: 8, 3.5, 14.5 and 6 MiB take 36 MiB of new segments from an empty cache and 40 beside a free
    # block of 8 MiB. The fresh bytes of a tensor each in its own segment always fit, so the doubling ends.)
    top = max(low, -(-reserved_bytes(*sizes) // g), 1)
    while not cached_fit(sizes, cache, top * g):
        top *= 2
    high = top
    while low < high:
        middle = (low + high) // 2
        if cached_fit(sizes, cache, middle * g):
            high = middle
        else:
            low = middle + 1
    while low < top and not cached_fit(sizes, cache, low * g):
        low += 1
    return low * g + wholes


def device_fits(sizes, device, launch=0) -> bool:
    """Whether tensors of ``sizes`` bytes (allocated in this order and held at one time) fit the memory that the
    process can take on CUDA device ``device`` now, as the allocator places them in its cache (cached_fit, with the new
    bytes of device_room_parts and the share of a retry): the plans that read the room without emptying the cache
    first."""
    import torch
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    fresh, _ = device_room_parts(index, launch)
    return cached_fit(sizes, cached_blocks(index), fresh, plan_share(index))


def device_items(total, sizes_of, device, launch=0, minimum=1) -> int:
    """The largest count of items up to ``total`` (at least ``minimum``) whose tensors ``sizes_of(count)`` fit the
    memory that the process can take on CUDA device ``device`` now as the allocator places them in its cache
    (device_fits): the search of fitting_items over that fit."""
    import torch
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    fresh, _ = device_room_parts(index, launch)
    cache = cached_blocks(index)
    share = plan_share(index)
    wholes = sum(int(b) for blocks in cache[2:] for b in blocks)
    return fitting_items(total, sizes_of, fresh, minimum=minimum,
                         fits=lambda sizes: cached_fit(sizes, cache, fresh, share),
                         free_blocks=(list(cache[0]) + list(cache[2]), list(cache[1]) + list(cache[3])),
                         spare=wholes * share // SHARE_ONE)


def require_room(what, phases, device, detail='', launch=0, code=0, **options) -> None:
    """A MemoryRefusal (refusal) before the work when the tensors of a step do not fit the memory that the process can
    take on CUDA device ``device`` now as the allocator places them in its cache: ``phases``, tuples of tensor bytes
    held at one time (in the order of their allocation), each checked with device_fits; the need stated is the largest
    cached_need of the phases, against device_room. ``code``: bytes of the free memory that the first launches of the
    library kernels of the step take (their code), counted beside ``launch`` and stated in the need and in the memory
    available (the memory before it), as a stack reserve is."""
    import torch
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    phases = [tuple(int(size) for size in phase) for phase in phases]
    taken = int(launch) + int(code)
    if all(device_fits(phase, index, taken) for phase in phases):
        return
    cache = cached_blocks(index)
    fresh, _ = device_room_parts(index, taken)
    need = max(cached_need(phase, cache, above=None if device_fits(phase, index, taken) else fresh)
               for phase in phases)
    raise refusal(what, need + int(code), device_room(index, taken) + int(code), index, detail=detail, launch=taken,
                  **options)


def blocks_fit(room, *sizes, free_blocks=None) -> bool:
    """Whether tensors of ``sizes`` bytes (allocated in this order and held at one time) fit ``room`` bytes of new
    segments of the PyTorch allocator after they take the free blocks ``free_blocks`` (held_free_blocks) as the
    allocator places them (reserved_bytes); True when ``room`` is None (unknown)."""
    return room is None or reserved_bytes(*sizes, free_blocks=free_blocks) <= int(room)


def placed_items(total, sizes_of, room, free_blocks=None, minimum=1) -> int:
    """The largest count of items up to ``total`` (at least ``minimum``) whose tensors ``sizes_of(count)`` fit
    ``room`` bytes of new segments beside the free blocks ``free_blocks`` (blocks_fit): fitting_items where the free
    parts of the segments held already take tensors, which the allocator gives a tensor of 1 to 10 MiB before a new
    segment of 20 MiB. The need does not grow with the items (a rest of a held block can take a later tensor), so the
    search is that of fitting_items, which finds the largest count that fits."""
    return fitting_items(total, sizes_of, room, minimum=minimum, free_blocks=free_blocks)


def _choices(sizes, free_blocks=None, settings=None) -> tuple:
    """The choices of the PyTorch allocator (the rule of reserved_bytes) for tensors of ``sizes`` bytes allocated in
    this order: for each tensor, the kind of the new segment it makes (0: small pool, 1: a segment of 10 g, 2: a
    block of its own) or the segment whose free block it takes (the free blocks ``free_blocks`` of segments held
    already are segments of their own). Between two counts of items with the same choices the reserved bytes grow with
    the items (a new segment keeps its size, a block of its own grows with its tensor)."""
    import bisect
    settings = settings or _allocator_settings()
    g = int(_SEGMENT_GRANULE)
    unit = max(1, g // 4096)
    pools = ([], [])            # (size, segment) of the free blocks of the small and of the large pool, sorted
    segments = 0
    for pool, blocks in zip(pools, free_blocks or ((), ())):
        for block in sorted(int(size) for size in blocks):
            pool.append((block, segments))
            segments += 1
    out = []
    for size in sizes:
        size = int(size)
        if size <= 0:
            out.append(None)
            continue
        size = _request_bytes(size, unit, settings)
        small = 2 * size <= g
        free = pools[0 if small else 1]
        index = bisect.bisect_left(free, (size, -1))
        while index < len(free) and not small and not _takes(free[index][0], size, settings):
            index += 1
        if index < len(free):
            block, segment = free.pop(index)
            out.append(segment)
        else:
            block = _new_segment_bytes(size, g, small, settings)
            segment = segments
            segments += 1
            out.append(-1 - (0 if small else 1 if size < 5 * g else 2))
        rest = block - size
        if _keeps_rest(rest, g, unit, small, size, settings):
            bisect.insort(free, (rest, segment))
    return tuple(out)


def _segment_kind(size, g, unit, settings=None) -> tuple:
    """The kind of the segment that the allocator makes for a tensor of ``size`` bytes when no free block takes it:
    (0, 0) a segment of its small pool, (1, 0) a segment of 10 g of the large pool, (2, b) a block of its own of b
    granules g; (-1, 0) for no tensor. It does not fall as the size grows."""
    if int(size) <= 0:
        return (-1, 0)
    settings = settings or _allocator_settings()
    size = _request_bytes(size, unit, settings)
    if 2 * size <= g:
        return (0, 0)
    if size < 5 * g and not settings['expandable']:
        return (1, 0)
    return (2, _new_segment_bytes(size, g, False, settings) // g)


def _largest_common(total, searches) -> int:
    """The most items, at most ``total``, that every one of ``searches`` passes: each search takes a count ``most`` and
    gives the most items up to it that fit its own way (fitting_items, exact), or its least count when none fits. The
    fewest of their counts is an upper bound of the common count (no more items fit the way that gave it), and the
    searches again up to that bound give a smaller bound until every search keeps it, which then fits every way. The
    bound falls at each round, so the rounds end; the fewest that the searches give is kept when none fits (the least
    unit, which the caller refuses)."""
    count = max(1, int(total))
    while True:
        bound = min(search(count) for search in searches)
        if bound >= count:
            return count
        count = bound


def fitting_items(total, sizes_of, room, held=(), held_of=None, minimum=1, unknown=None, calls=None,
                  free_blocks=None, fits=None, spare=0, device=None) -> int:
    """The most items of one chunk of ``total`` items (at least ``minimum``, at most ``total``) whose tensors fit
    ``room`` bytes in the segments of the PyTorch allocator (reserved_bytes): ``sizes_of(items)``, the bytes of each
    tensor that a chunk of that many items holds at one time in the order of their allocation (growing with the
    items), after the tensors ``held`` of the step that are still to be allocated, and with ``held_of`` the further
    bytes of segments that a chunk of that many items also holds (counted on its own, not falling as the items grow).

    The reserved bytes do not grow with the items: 0.9 MiB takes 2 MiB, 1.1 to 9.9 MiB take 20 MiB and 10.1 MiB takes
    12 MiB, and the rest of a block of its own, which a later tensor can take, falls as its tensor grows and rises by a
    granule where the tensor passes a multiple of it. Where the kind of the segment of every tensor stays the same
    (_segment_kind: the pool, and the granules of a block of its own) the rests only fall and the sizes only grow, so
    the choices of the allocator (_choices) change in one direction there and the reserved bytes grow within the
    counts of the same choices. The search takes the counts between the most items whose bytes surely fit (every
    tensor in a new segment of the largest kind up to its size) and the most items whose plain bytes fit (a lower
    bound of the reserved bytes): it walks down the intervals of the same kinds (bisections over the kinds, which do
    not fall), and in each the runs of the same choices (bisections), and in the first run whose smallest count fits
    it bisects for the largest count that fits. Each kind of a tensor changes at most once for every granule that its
    size grows between those two counts, at most ten granules for each tensor (the segment of 10 g of the largest
    tensor of the large pool beside its bytes), so the evaluations do not grow with the items. ``room`` None (unknown)
    gives ``unknown`` items (every item when ``unknown`` is None). ``calls``: a list that receives one entry for each
    evaluation of ``sizes_of`` (tests). ``free_blocks``: (small, large), the free blocks of segments held already
    (held_free_blocks), which the tensors take first (reserved_bytes): the plain bytes of the items then fit the room
    and those blocks, and the choices count the blocks as segments of their own. ``fits``: a test of the sizes of a
    count in place of reserved_bytes against the room (cached_fit, with ``spare`` bytes that the cache can release
    beside the room: device_items). ``device``: the device of the room; a host room reads no setting of the device
    allocator (_settings_for). A list or tuple of devices (a plan that every device of a call runs, each beside its
    own segments): the most items that fit every one of them."""
    total = max(1, int(total))
    minimum = max(1, min(int(minimum), total))
    if room is None:
        return total if unknown is None else max(1, min(total, int(unknown)))
    if isinstance(device, (list, tuple)):
        options = dict(held=held, held_of=held_of, minimum=minimum, unknown=unknown, calls=calls,
                       free_blocks=free_blocks, fits=fits, spare=spare)
        if not device:
            return fitting_items(total, sizes_of, room, **options)
        return _largest_common(total, [lambda most, each=each: fitting_items(most, sizes_of, room, device=each,
                                                                              **options) for each in device])
    if free_blocks is None and fits is None and device is not None:
        # (a CUDA device that holds free blocks of its segments: the most items that fit both from an empty cache and
        # beside the free blocks of now, as device_reserved_bytes counts a step; an empty pair of pools is the count
        # of an empty cache)
        blocks = plan_free_blocks(device)
        if blocks is not None and (blocks[0] or blocks[1]):
            options = dict(held=held, held_of=held_of, minimum=minimum, unknown=unknown, calls=calls, spare=spare,
                           device=device)
            beside = fitting_items(total, sizes_of, room, free_blocks=blocks, **options)
            # (the count beside the blocks that fits from an empty cache too, the usual case, is the most items that
            # fit both ways, since no more items fit beside the blocks: one count of its tensors in place of a second
            # search)
            sizes = tuple(int(size) for size in held) + tuple(int(size) for size in sizes_of(beside))
            if reserved_bytes(*sizes, settings=_settings_for(device)) + (
                    int(held_of(beside)) if held_of is not None else 0) <= int(room):
                return beside
            # (otherwise the most items that fit both ways: the reserved bytes do not grow with the items, so the
            # fewer of the two counts can fit one way only)
            return _largest_common(beside, [
                lambda most: fitting_items(most, sizes_of, room, free_blocks=((), ()), **options),
                lambda most: fitting_items(most, sizes_of, room, free_blocks=blocks, **options)])
    room = int(room)
    held = tuple(int(size) for size in held)
    g = int(_SEGMENT_GRANULE)
    unit = max(1, g // 4096)
    settings = _settings_for(device)
    known = {}

    def sizes(count):
        if count not in known:
            if calls is not None:
                calls.append(count)
            known[count] = held + tuple(int(size) for size in sizes_of(count))
        return known[count]

    def extra(count):
        return int(held_of(count)) if held_of is not None else 0

    free_total = 0 if free_blocks is None else sum(int(size) for blocks in free_blocks for size in blocks)

    def need(count):
        return reserved_bytes(*sizes(count), free_blocks=free_blocks, settings=settings) + extra(count)

    def fit(count):
        if fits is not None:
            return bool(fits(sizes(count)))
        return need(count) <= room

    def plain(count):
        # (a lower bound of the reserved bytes beside the free blocks, and the bytes that the cache can release)
        blocks = sum(_request_bytes(size, unit, settings) for size in sizes(count) if size > 0)
        return blocks + extra(count) - free_total - int(spare)

    def surely(count):
        # every tensor in a new segment of the largest kind up to its size: never less than the reserved bytes, and
        # it does not fall as the items grow
        top = 0
        for size in sizes(count):
            kind, blocks = _segment_kind(size, g, unit, settings)
            large = settings['large_segment']
            top += (0, g, large, max(large, blocks * g))[kind + 1]
        return top + extra(count)

    def kinds(count):
        return tuple(_segment_kind(size, g, unit, settings) for size in sizes(count))

    def choices(count):
        return _choices(sizes(count), free_blocks, settings)

    def last(low, high, test):
        """The largest count in [low, high] that passes ``test`` (which passes from low up to that count), or
        low - 1 when low does not pass it."""
        if not test(low):
            return low - 1
        while low < high:
            middle = (low + high + 1) // 2
            if test(middle):
                low = middle
            else:
                high = middle - 1
        return low

    def first(low, high, test):
        """The smallest count in [low, high] that passes ``test`` (which passes from that count up to high)."""
        while low < high:
            middle = (low + high) // 2
            if test(middle):
                high = middle
            else:
                low = middle + 1
        return high

    if fit(total):
        return total
    if plain(minimum) > room:
        return minimum
    top = last(minimum, total - 1, lambda count: plain(count) <= room)      # no more items can fit
    floor = last(minimum, top, lambda count: surely(count) <= room)         # these items surely fit
    count = top
    if fits is not None:
        # (device_items: the cache can hold many GiB of free blocks and segments without a tensor, so the plain bound
        # lies that far below the room and the intervals of the same granules of a block of its own, or of the same
        # choices among the cached blocks, grow with the cache. The walk takes the intervals of the same pools and
        # kinds of segment only (_segment_kind without its granules: at most three for each tensor, whatever the
        # cache holds), in each of which every tensor only grows, and bisects the fit there.)
        def classes(count):
            return tuple(kind for kind, _ in kinds(count))
        while count > floor:
            bottom = max(floor + 1, minimum)
            mark = classes(count)
            low = first(bottom, count, lambda c, mark=mark: classes(c) == mark)
            if fit(low):
                return last(low, count, fit)
            count = low - 1
        return max(floor, minimum)
    while count > floor:
        bottom = max(floor + 1, minimum)
        mark = kinds(count)
        low = first(bottom, count, lambda c, mark=mark: kinds(c) == mark)
        high = count
        while high >= low:
            same = choices(high)
            start = first(low, high, lambda c, same=same: choices(c) == same)
            if fit(start):
                return last(start, high, fit)
            high = start - 1
        count = low - 1
    return max(floor, minimum)


# cudaMalloc takes whole pages of 2 MiB and never gives the part of the free memory below a page; beside another context
# (and on the RTX 2080 Ti always) it keeps one page more, and the driver keeps a measured amount beside another context,
# which on the RTX PRO 6000 is more than that when less than 0.5625 MiB lies below a page (kernel_code.h page_rule_free
# and driver_keep_bytes, the rule of the native and Gaussian plans). The Python plans count the same.
_PAGE = 2 << 20
# The free memory that the driver keeps beside the context of another process, by compute capability
# (benchmarks/kernel_code/driver_keep.py; kernel_code.h driver_keep_bytes); a device of another capability takes the
# largest.
_DRIVER_KEEP = {(7, 5): 2162688, (8, 6): 2228224, (12, 0): 2686976}
_CAPABILITIES = {}


def _capability(device):
    import torch
    index = torch.cuda.current_device() if device is None else int(device)
    if index not in _CAPABILITIES:
        _CAPABILITIES[index] = tuple(int(v) for v in torch.cuda.get_device_capability(index))
    return _CAPABILITIES[index]


def unusable_free_bytes(free, device=None, capability=None) -> int:
    """The part of the free memory of CUDA device ``device`` (an index; None: the current device) that cudaMalloc never
    takes: the part below a page and one page, or what the driver keeps beside another context when that is more
    (_DRIVER_KEEP for the compute capability of the device, or ``capability``), so that the rest is whole pages."""
    free = int(free)
    capability = _capability(device) if capability is None else tuple(capability)
    keep = max(free % _PAGE + _PAGE, _DRIVER_KEEP.get(capability, max(_DRIVER_KEEP.values())))
    return free - (free - keep) // _PAGE * _PAGE if free > keep else free


def device_room_parts(device, launch=0, shared=True) -> tuple:
    """(new, releasable): the bytes of a new segment that the allocator of PyTorch can reserve on CUDA device
    ``device`` now, and the bytes of its cached segments that hold no tensor (it releases them and tries again when an
    allocation does not fit). The new bytes are the free memory of the device, under a memory fraction of the process
    (torch.cuda.set_per_process_memory_fraction) at most that fraction of the device less what the allocator
    reserves, and the free memory of the device less ``launch``, the bytes that kernel launches of the step may still
    take of it (kernel_stack_growth), less the part that cudaMalloc never takes (unusable_free_bytes). The free parts of
    segments that also hold tensors are not counted: a block larger than them cannot use them. The share of the room of
    a retry applies unless ``shared`` is False. When the free memory does not hold ``launch`` and the cache holds
    segments without a tensor, they are released first (torch.cuda.empty_cache), as the native plans do: the launches
    take their stack from the free memory only."""
    import torch
    from tenex._device_calls import hold_pending
    hold_pending()                      # a memory plan is device work of its call: it takes the pending GPUs
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    def read():
        free, total = (int(value) for value in torch.cuda.mem_get_info(index))
        # (one snapshot of the allocator: a collection of the cyclic garbage of Python can free tensors between two
        # calls of memory_stats, and the free blocks of split segments would then count in one read and not in the
        # other)
        stats = allocator_stats(index)
        reserved = int(stats.get('reserved_bytes.all.current', 0))
        unused = reserved - int(stats.get('allocated_bytes.all.current', 0))
        split = int(stats.get('inactive_split_bytes.all.current', 0))
        return free, total, reserved, max(0, unused - split)

    free, total, reserved, releasable = read()
    launch = int(launch)
    if launch > 0 and releasable > 0 and free - unusable_free_bytes(free, index) < launch:
        # kernel launches take the growth of their stack from the free memory of the device only (the driver does not
        # release the cache of PyTorch): the cached segments that hold no tensor are released first, as the native
        # plans do, and the room is read again
        release_cache(index, launch)
        free, total, reserved, releasable = read()
    # what kernel launches may still take of the free memory of the device (the growth of their stack,
    # kernel_stack_growth), outside the memory fraction of the process, and the part that cudaMalloc never takes; the
    # part of the launch that the free memory lacks comes out of the cached segments, which count only once released
    shortfall = max(0, launch + unusable_free_bytes(free, index) - free)
    free = max(0, free - launch - unusable_free_bytes(free, index))
    releasable = max(0, releasable - shortfall)
    try:
        fraction = float(torch.cuda.get_per_process_memory_fraction(index))
    except (AttributeError, RuntimeError):
        fraction = 1.0
    if fraction < 1.0:
        # the allocator refuses a segment when its reserved bytes would exceed int(fraction x total); the releasable
        # segments count against that bound until they are released, so they add to the room only as released bytes.
        # Its segments are whole granules (a block is rounded up to one), so the bound holds whole granules only.
        bound = max(0, int(fraction * total) - reserved)
        free = min(free, bound // _SEGMENT_GRANULE * _SEGMENT_GRANULE)
    # the share of the room that the plans count on while retry_out_of_memory runs a stage again (plan_share; shared=False:
    # the whole room, for the messages)
    share = plan_share(index) if shared else SHARE_ONE
    if share != SHARE_ONE:
        free, releasable = free * share // SHARE_ONE, releasable * share // SHARE_ONE
    return free, releasable


# --- the common retry of the stages that run out of device memory -----------------------------------------------------

# The share of the room of a device (device_room_parts) that the plans count on, in units of 1/SHARE_ONE: all of it, or
# less while retry_out_of_memory runs a stage again after the device ran out of memory. The compiled extensions that
# plan in C++ from the same room (the pseudotime stages) follow it through their hooks (add_share_hook). The private
# test hook plan_share (tenex._hooks; the compiled extensions read the same hook) sets the share that the plans start
# from (above SHARE_ONE: plans that count on more memory than the device has, so that the tests reach the retries).
SHARE_ONE = 1024
_leases = {}                # index -> {key: share}: the shares that running stages (or set_plan_share, key None) set
_lease_lock = None
_share_hooks = []
_retrying = None


def _lock():
    global _lease_lock
    if _lease_lock is None:
        import threading
        _lease_lock = threading.Lock()
    return _lease_lock


def _starting_share() -> int:
    from tenex import _hooks
    value = (_hooks.get('plan_share') or '').strip()
    return max(1, int(value)) if value else SHARE_ONE


def plan_share(index) -> int:
    """The share of the room of CUDA device ``index`` that the plans count on now, in units of 1/SHARE_ONE: the least
    share that a running stage of the device set (each retried stage holds its own lease, so that stages that run at
    the same time on one device restore only their own share), else the share that the plans start from."""
    leases = _leases.get(int(index))
    return min(leases.values()) if leases else _starting_share()


def _notify(index) -> None:
    leases = _leases.get(index)
    share = min(leases.values()) if leases else 0
    for hook in list(_share_hooks):
        hook(index, share)


def _set_lease(index, key, share) -> None:
    """The share ``share`` of device ``index`` held by ``key`` (None: remove it), and the compiled extensions told."""
    index = int(index)
    with _lock():
        leases = _leases.setdefault(index, {})
        if share is None:
            leases.pop(key, None)
            if not leases:
                _leases.pop(index, None)
        else:
            leases[key] = max(1, int(share))
        _notify(index)


def set_plan_share(index, share) -> None:
    """Sets the share of plan_share of CUDA device ``index`` outside a retried stage (also for the compiled extensions
    of add_share_hook); None: the share that the plans start from (all of the room, or that of the hook plan_share)."""
    _set_lease(index, None, share)


def add_share_hook(hook) -> None:
    """``hook(index, share)`` follows the shares (share 0: the share that the plans start from): a compiled extension
    that plans from the room of a device in C++ takes the same share. It is called once with the current shares when
    it is added."""
    if hook in _share_hooks:
        return
    _share_hooks.append(hook)
    for index, leases in list(_leases.items()):
        hook(index, min(leases.values()) if leases else 0)


def _device_indices(value, found) -> None:
    """Adds to ``found`` the CUDA devices that ``value`` names: an index, 'cuda' (the current device) or 'cuda:n', a
    torch.device, a CUDA tensor, or a list or tuple of them."""
    import torch
    if isinstance(value, (list, tuple)):
        for item in value:
            _device_indices(item, found)
    elif isinstance(value, torch.Tensor):
        if value.is_cuda:
            found.add(int(value.device.index))
    elif isinstance(value, (str, torch.device)):
        try:
            device = torch.device(value.strip().lower() if isinstance(value, str) else value)
        except (RuntimeError, ValueError):
            return
        if device.type == 'cuda':
            if device.index is not None:
                found.add(int(device.index))
            elif torch.cuda.is_available():
                # (the current device, 0 before CUDA starts: naming the devices of a call makes no CUDA state, and on
                # a host without a GPU the call raises its own error for the device)
                found.add(int(torch.cuda.current_device()) if torch.cuda.is_initialized() else 0)
    elif not isinstance(value, bool) and hasattr(value, '__index__') and getattr(value, 'ndim', 0) == 0:
        found.add(int(value))


def call_devices(args, kwargs):
    """The CUDA devices of a call of a stage, from its arguments: the device keywords (device, devices, device_ids,
    device_id), the CUDA tensors among its arguments and the devices of an engine (its first argument, with
    ``_devices``); None when they name none."""
    found = set()
    for key in ('device', 'devices', 'device_ids', 'device_id'):
        if key in kwargs and kwargs[key] is not None:
            _device_indices(kwargs[key], found)
    for value in list(args) + [value for key, value in kwargs.items()
                               if key not in ('device', 'devices', 'device_ids', 'device_id')]:
        if hasattr(value, 'is_cuda'):
            _device_indices(value, found)
    if args and hasattr(args[0], '_devices') and getattr(args[0], '_devices') is not None:
        _device_indices(getattr(args[0], '_devices'), found)
    return sorted(found) if found else None


def _failed_devices(error, devices=None) -> list:
    """The CUDA devices of a call whose plans an out-of-memory error lowers: those of the call (``devices``) that the
    error names ("GPU n": PyTorch, the native and the pseudotime extensions), every device of the call when it names
    none of them, and none for host memory. A call that names no device: the GPUs that the error names, else the
    current device. A GPU that the call does not use is never one of them: its plans belong to other calls."""
    import re
    import torch
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    text = str(error)
    named = {int(index) for index in re.findall(r'\bGPU (\d+)\b', text) if int(index) < count}
    if devices is None:
        devices = sorted(named) if named else ([int(torch.cuda.current_device())] if count else [])
    devices = sorted({int(index) for index in devices if 0 <= int(index) < count})
    if named & set(devices):
        return sorted(named & set(devices))
    lowered = text.lower()
    if named or 'cuda' in lowered or 'device' in lowered or 'cudamalloc' in lowered or 'gpu' in lowered:
        return devices
    return []


def _device_index(device):
    """The CUDA index that ``device`` names (an index, a torch.device or 'cuda[:n]'; 'cuda' the current device), or None
    for a phrase or the host."""
    if device is None or isinstance(device, bool):
        return None
    if isinstance(device, int):
        return int(device)
    if isinstance(device, str) and not device.startswith('cuda'):
        return None
    import torch
    device = torch.device(device)
    if device.type != 'cuda':
        return None
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device()) if torch.cuda.is_initialized() else 0


def _call_code(device, memory):
    """The code of the kernels that the running call loaded on ``device`` (tenex._kernel_code.call_code_bytes; 0 for
    host memory or no device)."""
    index = _device_index(device)
    if index is None or memory != 'device':
        return 0
    try:
        from tenex._kernel_code import call_code_bytes
        return int(call_code_bytes(index))
    except Exception:                   # noqa: BLE001 (the message of an error)
        return 0


def _call_pending(device, memory):
    """The first uses that the running call declared on ``device`` and has not reached
    (tenex._kernel_code.pending_first_use; 0 for host memory or no device)."""
    index = _device_index(device)
    if index is None or memory != 'device':
        return 0
    try:
        from tenex._kernel_code import pending_first_use
        return int(pending_first_use(index))
    except Exception:                   # noqa: BLE001 (the message of an error)
        return 0


def memory_refusal(what, need, available, device=None, detail='', memory='device', launch=0, reserve=0,
                   code=None, pending=None) -> str:
    """The one wording of a refusal for memory, before any work or as the last word of a retry: '<what> needs N bytes
    of device memory<detail>, and M bytes are available on GPU d'. ``available`` is the memory that the plan reads (the
    free memory of the device, with the cached segments of PyTorch that hold no tensor, less the reserves of the plans);
    while a retry has lowered the share of the device the text adds the share and the whole room. ``device`` an index, a
    torch.device, 'cuda[:n]', or a phrase ('the smallest device of the run'); ``memory`` 'device' or 'host'.
    ``launch`` and ``reserve``: the bytes that the stated available amount leaves out (the launch reserve of
    device_room_parts and a reserve of the plan, for example a cuBLAS handle), left out of the whole room alike.
    ``code``: the code of the kernels that the call loaded on the device (None: the code of the running call,
    _call_code), in both figures as memory that the call holds: a fresh process loads it again. ``pending``: the first
    uses that the call loads later, in the need (None: those of the running call, _call_pending).
    tests/test_memory_edge_retry.py matches this wording."""
    code = _call_code(device, memory) if code is None else int(code)
    if code > 0:
        need, available = int(need) + code, max(0, int(available)) + code
        detail = f' ({code:,} of them held by the call: the kernel code and the library handles that it made)' + detail
    later = _call_pending(device, memory) if pending is None else int(pending)
    if later > 0:
        need = int(need) + later
        from tenex._kernel_code import module_loading_eager
        images = (', with the images that eager loading loads with them, counted again when a call outside the '
                  'package loaded them') if module_loading_eager() else ''
        detail = f' ({later:,} of them for the code and the libraries that the call loads later{images})' + detail
    where, share = '', ''
    index = _device_index(device)
    if index is not None:
        where = f' on GPU {index}'
        lowered = plan_share(index)
        if memory == 'device' and lowered != SHARE_ONE:
            try:
                whole = max(0, sum(device_room_parts(index, launch, shared=False)) - int(reserve))
                share = (f' ({lowered}/{SHARE_ONE} of the {whole:,} bytes that the plans can take there, after a '
                         f'failed allocation)')
            except Exception as error:  # noqa: BLE001 (the message of an error; the whole room is extra)
                from tenex._device_calls import DeviceLeaseError
                if isinstance(error, DeviceLeaseError):
                    raise                   # (the room is device work of the call: its lease error goes through)
                share = f' ({lowered}/{SHARE_ONE} of the room that the plans can take there, after a failed allocation)'
    elif isinstance(device, str) and device and not device.startswith('cuda'):
        where = f' on {device}'
    return (f'{what} needs {int(need):,} bytes of {memory} memory{detail}, and {max(0, int(available)):,} bytes are '
            f'available{where}{share}')


class MemoryRefusal(ValueError):
    """The refusal of a plan whose least unit does not fit the memory that it can take: the one error that the retry of
    a stage (retry_out_of_memory) takes as a refusal, besides the refusal types of the compiled extensions
    (register_refusal_type). ``need`` and ``available`` in bytes, ``device`` the CUDA index (None: not one device),
    ``memory`` 'device' or 'host' (a refusal for host memory is never retried)."""

    def __init__(self, message, *, need=None, available=None, device=None, memory='device'):
        super().__init__(message)
        self.need, self.available, self.device, self.memory = need, available, device, memory


def _out_of_memory_error():
    import torch
    # PyTorch 2.2 exposes the same exception only in torch.cuda.
    return torch.cuda.OutOfMemoryError


class MemoryRetryRefusal(MemoryRefusal, _out_of_memory_error()):
    """The final error of a stage whose retries ran out (retry_out_of_memory): an allocation of the stage failed, for
    example after another process took memory of the device or where the plans counted less than the stage took, and
    no smaller share of the room is left to try, or a smaller share does not help. It is a refusal (is_memory_refusal)
    in the one wording: the least unit of the stage (that of its last refusal, else the request that failed) and its
    need, and the room of the device at the last attempt, with the device (``device``), ``need`` and ``available``;
    the retry follows in parentheses. It is also a torch.OutOfMemoryError, so code that catches that error catches it.
    It holds no other error as its context or cause (the traceback of a failed attempt holds its tensors). A stage
    around it does not run again (tenex_least_unit). The final error of the native extension after its own retries
    (DeviceOutOfMemoryError) derives from it."""

    tenex_least_unit = True


def refusal(what, need, available, device=None, detail='', memory='device', prefix='', suffix='', launch=0,
            reserve=0, code=None) -> MemoryRefusal:
    """A MemoryRefusal in the one wording (memory_refusal), with ``prefix`` and ``suffix`` text around it (``code``:
    memory_refusal)."""
    code = _call_code(device, memory) if code is None else int(code)
    later = _call_pending(device, memory)
    text = memory_refusal(what, need, available, device, detail, memory, launch, reserve, code=code)
    return MemoryRefusal(prefix + text + suffix, need=int(need) + code + later,
                         available=max(0, int(available)) + code,
                         device=_device_index(device), memory=memory)


_REFUSAL_TYPES = [MemoryRefusal]
# the refusal types whose plans do not follow the share of the room of a retry (plan_share): a smaller share cannot make
# them fit, so the retry of a stage gives them to the caller at once
_FIXED_REFUSAL_TYPES = []


def register_refusal_type(cls, follows_share=True) -> None:
    """Marks the exception type ``cls`` of a compiled extension as a refusal for device memory (the plan refusals of the
    native extension, its BinsDoNotFitError). Its device is read from the one wording ('on GPU d'). ``follows_share``:
    whether the plans that raise it count on the share of the room of a retry (plan_share, through add_share_hook);
    a refusal of plans that do not is not run again with a larger share, it goes to the caller unchanged."""
    if cls not in _REFUSAL_TYPES:
        _REFUSAL_TYPES.append(cls)
    if not follows_share and cls not in _FIXED_REFUSAL_TYPES:
        _FIXED_REFUSAL_TYPES.append(cls)
    elif follows_share and cls in _FIXED_REFUSAL_TYPES:
        _FIXED_REFUSAL_TYPES.remove(cls)


def is_memory_refusal(error) -> bool:
    """Whether ``error`` is a refusal for device memory (MemoryRefusal or a registered type), which the retry of a stage
    runs again with a larger share; any other error goes to the caller unchanged."""
    return isinstance(error, tuple(_REFUSAL_TYPES)) and getattr(error, 'memory', 'device') == 'device'


def refusal_device(error):
    """The CUDA index of a refusal: its ``device``, else the 'on GPU d' of its text, else None."""
    import re
    device = getattr(error, 'device', None)
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    found = re.findall(r'bytes are available on GPU (\d+)', str(error))
    return int(found[-1]) if found else None


# The end of the final error of retry_out_of_memory beside free memory: the plans count the free memory of the device
# (device_room_parts), and a device can take less than that by an amount that the free memory does not show (beside
# another process that holds a context on it).
_LESS_THAN_FREE = ('the device took less memory than its free memory shows, for example because another process holds '
                   'a context on it')


def _limit_text(index) -> str:
    """What bounds the memory of the device for the stage, in the final error: the memory fraction of the process when
    it leaves less than the free memory, else the free memory with the part that the device keeps hidden."""
    import torch
    try:
        free, total = (int(value) for value in torch.cuda.mem_get_info(int(index)))
        fraction = float(torch.cuda.get_per_process_memory_fraction(int(index)))
        reserved = int(allocator_stats(int(index)).get('reserved_bytes.all.current', 0))
    except Exception:                       # noqa: BLE001 (the message of an error)
        return _LESS_THAN_FREE
    if fraction < 1.0 and int(fraction * total) - reserved < free:
        left = max(0, int(fraction * total) - reserved)
        return (f'the memory fraction of the process ({fraction:.6g} of the device) leaves {left:,} bytes of GPU '
                f'{int(index)} for new segments ({free:,} bytes are free on the device)')
    return f'{free:,} bytes are free on GPU {int(index)} now; {_LESS_THAN_FREE}'


def _allocation_bytes(error):
    """The bytes of the request that an out-of-memory error names (the native and the pseudotime extensions name the
    request), or None when the error does not name it. PyTorch names the size of the segment that it tried to make
    (get_allocation_size of its caching allocator): 2 MiB for every request of at most 1 MiB and the large segment
    (20 MiB, large_segment_size_mb) for every request below 10 MiB, so those two sizes say nothing of the request (a
    chunk that shrinks inside the band names them at every share); any other size is the request rounded up to whole
    granules of 2 MiB, which a halved request changes (12 to 18 MiB are requests of 10 to 18 MiB)."""
    import re
    text = str(error)
    found = re.search(r'(?:cudaMalloc failed for|could not allocate) ([\d,]+) bytes', text)
    if found:
        return int(found.group(1).replace(',', ''))
    units = {'B': 1, 'KiB': 1 << 10, 'MiB': 1 << 20, 'GiB': 1 << 30}
    found = re.search(r'Tried to allocate ([\d.]+) (GiB|MiB|KiB|B)', text)
    if not found:
        return None
    size = int(float(found.group(1)) * units[found.group(2)])
    g = int(_SEGMENT_GRANULE)
    return None if size in (g, _large_segment_bytes()) else size


def _requested_bytes(text) -> int:
    """The bytes of the request that an out-of-memory error names (_allocation_bytes), else the segment that PyTorch
    tried to make (2 MiB or the large segment, which _allocation_bytes leaves out), else 0."""
    import re
    size = _allocation_bytes(text)
    if size is not None:
        return int(size)
    units = {'B': 1, 'KiB': 1 << 10, 'MiB': 1 << 20, 'GiB': 1 << 30}
    found = re.search(r'Tried to allocate ([\d.]+) (GiB|MiB|KiB|B)', str(text))
    return int(float(found.group(1)) * units[found.group(2)]) if found else 0


def _refused_unit(text):
    """(what, need, detail) of a refusal in the one wording (memory_refusal), or None."""
    import re
    found = re.search(r'(.+?) needs ([\d,]+) bytes of device memory(.*?), and [\d,]+ bytes are available on GPU \d+',
                      str(text), re.S)
    if not found:
        return None
    return found.group(1), int(found.group(2).replace(',', '')), found.group(3)


def _retry_refusal(index, note, failure, refused=None):
    """The MemoryRetryRefusal of a stage whose retries ran out on GPU ``index``: the least unit of its last refusal
    (``refused``: (text, available at that attempt, whether it was the last attempt), None when no plan refused), else
    the request of the failure ``failure`` (the text of an out-of-memory error), its need and the room at the last
    attempt (the room that the plans read now, at the share of that attempt, once its tensors are freed), then
    ``note`` (the retry) and the failure in parentheses."""
    unit = _refused_unit(refused[0]) if refused is not None else None
    if unit is None:
        unit = ('an allocation of the stage', _requested_bytes(failure), ' (the request that failed)')
    what, need, detail = unit
    if refused is not None and refused[2]:
        available = int(refused[1])
    else:
        try:
            available = device_room(int(index))
        except Exception:               # noqa: BLE001 (the message of an error)
            available = int(refused[1]) if refused is not None else 0
    # (a refused unit states the code of the call already, and the first uses that the call loads later when its text
    # has them: they are not stated, nor counted in the need, a second time)
    later = 0 if refused is not None and 'that the call loads later' in refused[0] else None
    head = memory_refusal(what, need, available, int(index), detail, code=0 if refused is not None else None,
                          pending=later)
    first = str(failure).split('\n')[0]
    return MemoryRetryRefusal(f'{head} ({note}; the first failure: {first})', need=int(need),
                              available=max(0, int(available)), device=int(index))


def _final(error) -> bool:
    """Whether an out-of-memory error comes from a stage that already ran its least unit (MemoryRetryRefusal, or the
    DeviceOutOfMemoryError of the native extension after its own retries)."""
    return bool(getattr(error, 'tenex_least_unit', False)) or type(error).__name__ == 'DeviceOutOfMemoryError'


# --- the report of the pieces of the last call (the edge gates) -------------------------------------------------------

_report = None


def _report_state():
    global _report
    if _report is None:
        import threading
        _report = threading.local()
    if not hasattr(_report, 'steps'):
        _report.steps, _report.units, _report.route, _report.retries = {}, set(), None, 0
    return _report


def reset_plan_report() -> None:
    """Clears the report of the pieces of the calling thread (plan_report): the edge gates call it before a call."""
    state = _report_state()
    state.steps, state.units, state.route, state.retries = {}, set(), None, 0


def plan_report() -> dict:
    """The pieces of the steps of the Python stages that ran in the calling thread since reset_plan_report: {step: the
    most pieces of one run of the step} for every step that can split and ran (1 when it ran whole), the least unit
    of a stage that does not split as {step: 1} with "splits": 0 when no step of the call can split, "route" when
    a stage chose between routes (its last choice), and "retries" when a stage recovered inside the call
    (record_retries). Read only: no plan or value follows it. The step names are
    stable: "<family>.<step>" (hte_torch, binarize, discretize, fdr, clr, nd, trace)."""
    state = _report_state()
    out = dict(state.steps)
    if out and all(step in state.units for step in out):
        out['splits'] = 0
    if state.route is not None:
        out['route'] = state.route
    if getattr(state, 'retries', 0):
        out['retries'] = int(state.retries)
    return out


def record_pieces(step, total, per_piece) -> None:
    """Notes that the step ``step`` ran over ``total`` items in pieces of ``per_piece`` items (plan_report keeps the
    most pieces of one run); a run whole is one piece."""
    total, per_piece = int(total), max(1, int(per_piece))
    pieces = max(1, -(-total // per_piece)) if total > 0 else 1
    state = _report_state()
    state.steps[step] = max(state.steps.get(step, 0), pieces)


def merge_plan_report(report) -> None:
    """Adds the pieces of ``report`` (plan_report of a worker thread) to the report of the calling thread: the most
    pieces of each step."""
    state = _report_state()
    for step, pieces in report.items():
        if step == 'route':
            state.route = str(pieces)
        elif step == 'retries':
            record_retries(pieces)
        elif step != 'splits':
            state.steps[step] = max(state.steps.get(step, 0), int(pieces))
    if report.get('splits') == 0:
        state.units.update(step for step in report if step not in ('route', 'splits'))


def record_unit(step) -> None:
    """Notes the least unit ``step`` of a stage that does not split (one piece; plan_report marks "splits": 0 when
    the call ran no step that can split)."""
    state = _report_state()
    state.steps.setdefault(step, 1)
    state.units.add(step)


def record_route(route) -> None:
    """Notes the route that a stage chose (plan_report "route")."""
    _report_state().route = str(route)


def record_retries(count) -> None:
    """Adds ``count`` recoveries inside a call (a smaller batch after a refusal or a failure of the device within one
    run of a stage) to plan_report "retries", which is absent when there was none."""
    count = int(count)
    if count > 0:
        state = _report_state()
        state.retries = getattr(state, 'retries', 0) + count


def release_cache(device=None, free_bytes=0, sizes=None) -> bool:
    """Releases the cached segments of the PyTorch allocator that hold no tensor (torch.cuda.empty_cache) for a step on
    CUDA device ``device`` (None: the current device) only when that device holds such a segment and the step does not
    fit without the release: ``free_bytes`` is the free memory of the device, outside the PyTorch allocator, that the
    step needs (native buffers, handles, the stack of its launches). 0 is a step of PyTorch tensors only: the allocator
    serves it from its cache and releases the cached segments of that device itself when an allocation needs them
    (without an OOM), and the plans count those segments as room, so no release is needed. None is a step that
    allocates outside the allocator an amount that the caller does not know (a native entry): it is released whenever
    the device holds such a segment. ``sizes``: a step of PyTorch tensors of these sizes (allocated in this order and
    held at one time) that was planned on another state of the cache, a later block of a step that planned its blocks
    on the cache before the first one: the earlier blocks leave segments without a tensor that a tensor of the next
    block can split, after which the segment is not released and the rest of the block may not fit. It is released
    when the tensors do not fit as the allocator places them in the cache now (device_fits). Returns whether it
    released. Every Python release of the cache goes through here.

    The release itself is global (every GPU is emptied and synchronized), as no other route remains:
    - PyTorch 2.12.1 has no public per-device release of the default pool: torch._C._cuda_emptyCache and c10
      emptyCache(MempoolId_t) take no device (NativeCachingAllocator::emptyCache loops over every device), and
      releasePool(device, id) frees only private pools.
    - The route of the out-of-memory path (an allocation that fails on purpose, after which the allocator releases the
      cache of its device only) was not taken: it raises num_ooms, which the edge gate reads as a retry, and it fires
      the OOM observers of the users and the memory history.
    - The route of a private MemPool for the plans was not taken: it is too large a change of the model of every
      planner.
    So the condition keeps the global release, and its stall of the other GPUs, to the steps that need it."""
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return False
    index = torch.device(device).index if device is not None else None
    if index is None:
        index = torch.cuda.current_device()
    stats = allocator_stats(index)
    unused = int(stats.get('reserved_bytes.all.current', 0)) - int(stats.get('allocated_bytes.all.current', 0))
    if unused - int(stats.get('inactive_split_bytes.all.current', 0)) <= 0:
        return False                # (no segment of the device holds no tensor)
    if sizes is not None:
        if device_fits(tuple(int(size) for size in sizes), index):
            return False            # (the step fits the cache as it is)
    elif free_bytes is not None:
        free = int(torch.cuda.mem_get_info(index)[0])
        if free - unusable_free_bytes(free, index) >= int(free_bytes):
            return False            # (the step fits the free memory without the release)
    torch.cuda.empty_cache()
    return True


# The narrowest window between a share that refused and one that failed that a retry still bisects (retry_out_of_memory)
_REFUSED_WINDOW = SHARE_ONE // 128


def _release_device_memory() -> None:
    """Frees what a failed attempt of a stage left (its tensors, once unreachable) and, when one of the CUDA devices
    that the stage of this thread charged a failure or a refusal to (retry_out_of_memory; else the current device)
    holds a cached segment without a tensor, the unused memory that PyTorch caches (release_cache: the next attempt
    needs that device, and the release is global)."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        devices = getattr(_retrying, 'devices', None) if _retrying is not None else None
        for index in (devices or [None]):
            if release_cache(index, None):
                break


# The device memory that a cuBLAS handle takes when it is made, by compute capability (tenex/csrc/blas_handle_room.h:
# the handles of the Gaussian TE, at least those of PyTorch, benchmarks/kernel_code/readings); a device of another
# capability takes the largest.
_BLAS_HANDLE_BYTES = {(7, 5): 10 << 20, (8, 6): 10 << 20, (8, 9): 10 << 20, (12, 0): 66 << 20}
# The part of _BLAS_HANDLE_BYTES and _SOLVER_HANDLE_BYTES that a handle takes only when no other cuBLAS or cuSOLVER
# handle lives on the device (tenex/csrc/blas_handle_room.h kSharedHandleBytes: a handle made beside a live one takes
# this much less).
_SHARED_HANDLE_BYTES = 2 << 20


def next_handle_bytes(handle_bytes, index) -> int:
    """The device memory that the next cuBLAS or cuSOLVER handle of the process takes on CUDA device ``index``, from the
    bytes of a handle alone there (``handle_bytes``): without the shared part (_SHARED_HANDLE_BYTES) while a handle that
    the package knows lives there (tenex._kernel_code.live_library_handles)."""
    from tenex._kernel_code import live_library_handles
    return int(handle_bytes) - (_SHARED_HANDLE_BYTES if live_library_handles(int(index)) > 0 else 0)
# Under eager loading (CUDA_MODULE_LOADING=EAGER), by compute capability (tenex/csrc/blas_handle_room.h and
# solver_handle_room.h, the same values; a device of another capability takes the largest): the image of cuBLAS with
# cuBLASLt that the first cuBLAS handle of a process on a device loads beyond the handle (blas_eager_image_bytes), the
# modules that the first product of each kind loads beside it (blas_eager_product_bytes; the products of PyTorch in
# float32 and float64 load those of cublasSgemm and cublasDgemm), the image of cuSOLVER that the first cusolverDnCreate
# loads after it, and what the first solver call of PyTorch loads beyond cusolverDnCreate (benchmarks/kernel_code
# readings eager_products_sm*.jsonl, eager_image_sm*.jsonl and eager_paths_sm*.jsonl).
_BLAS_EAGER_IMAGE_BYTES = {(7, 5): 142 << 20, (8, 6): 160 << 20, (8, 9): 182 << 20, (12, 0): 478 << 20}
_BLAS_EAGER_PRODUCT_BYTES = {
    'int8': {(7, 5): 4 << 20, (8, 6): 6 << 20, (8, 9): 6 << 20, (12, 0): 22 << 20},
    'float32': {(7, 5): 0, (8, 6): 24 << 20, (8, 9): 24 << 20, (12, 0): 26 << 20},
    'float64': {(7, 5): 0, (8, 6): 10 << 20, (8, 9): 10 << 20, (12, 0): 46 << 20},
    'float16': {(7, 5): 2 << 20, (8, 6): 20 << 20, (8, 9): 20 << 20, (12, 0): 22 << 20},
}
# The kinds of products of a first cuBLAS use that a call declares by default, which its first refusal states before
# the call reaches it (library_first_use_bytes): float32 and float64 for the handle of PyTorch (a call that knows the
# kinds of its tensors declares them, blas_products) and float64 for a handle of the package of the pseudotime stages
# (Slingshot and its diagnostic: tenex/csrc/blas_handle_room.h kBlasFloat64).
_BLAS_PRODUCTS = {'torch': ('float32', 'float64'), 'own': ('float64',)}


def blas_eager_need(index, products) -> int:
    """What eager loading still loads on CUDA device ``index`` for a cuBLAS handle of a call that runs the products
    ``products`` (kinds of _BLAS_EAGER_PRODUCT_BYTES): the image of the handle while it is not loaded there and the
    modules of each kind not loaded there (tenex/csrc/blas_handle_room.h blas_eager_need; 0 under lazy loading)."""
    import torch
    from tenex._kernel_code import BLAS_IMAGE
    from tenex._kernel_code import BLAS_PRODUCT_IMAGES
    from tenex._kernel_code import image_resident
    from tenex._kernel_code import module_loading_eager
    if not module_loading_eager():
        return 0
    capability = tuple(torch.cuda.get_device_capability(int(index)))

    def table(values):
        return values.get(capability, max(values.values()))
    need = 0 if image_resident(BLAS_IMAGE, index) else table(_BLAS_EAGER_IMAGE_BYTES)
    for kind in products:
        if not image_resident(BLAS_PRODUCT_IMAGES[kind], index):
            need += table(_BLAS_EAGER_PRODUCT_BYTES[kind])
    return need


def mark_blas_products(index, products) -> None:
    """Notes that the image of cuBLAS and the modules of the kinds ``products`` are loaded on CUDA device ``index``
    (under eager loading, after the handle that loads them)."""
    from tenex._kernel_code import BLAS_IMAGE
    from tenex._kernel_code import BLAS_PRODUCT_IMAGES
    from tenex._kernel_code import mark_image_resident
    from tenex._kernel_code import module_loading_eager
    if module_loading_eager():
        mark_image_resident(BLAS_IMAGE, index)
        for kind in products:
            mark_image_resident(BLAS_PRODUCT_IMAGES[kind], index)


_SOLVER_EAGER_IMAGE_BYTES = {(7, 5): 48234496, (8, 6): 52428800, (8, 9): 52428800, (12, 0): 371195904}
_TORCH_SOLVER_EAGER_EXTRA_BYTES = {(7, 5): 0, (8, 6): 54525952, (8, 9): 54525952, (12, 0): 421527552}
_torch_blas = None             # (a threading.local: the devices on which the thread made the handle of PyTorch)


def blas_first_use_bytes(device, products=_BLAS_PRODUCTS['torch']) -> int:
    """The device memory outside the allocator that the first cuBLAS handle of PyTorch of a thread on CUDA device
    ``device`` takes: the handle (_BLAS_HANDLE_BYTES), and under eager loading the image of cuBLAS and the modules of
    the kinds ``products`` of the products of PyTorch that the call runs while the package has not loaded them on the
    device (blas_eager_need; counted again when a call outside the package loaded them)."""
    import torch
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else int(index)
    capability = tuple(torch.cuda.get_device_capability(index))
    need = next_handle_bytes(_BLAS_HANDLE_BYTES.get(capability, max(_BLAS_HANDLE_BYTES.values())), index)
    return need + blas_eager_need(index, products)


_SOLVER_HANDLE_BYTES = {(7, 5): 14680064, (8, 6): 14680064, (8, 9): 14680064, (12, 0): 102760448}


def library_first_use_bytes(device, blas=None, solver=None, blas_products=None):
    """(the first cuBLAS use, the first cuSOLVER use) that a call still takes on CUDA device ``device`` outside the
    allocator (tenex/csrc/blas_handle_room.h, solver_handle_room.h, the same tables): ``blas`` 'torch' for the handle of
    PyTorch with the segment of its workspace, 'own' for a handle of the package; ``solver`` 'torch' or 'own' for a
    cuSOLVER handle; under eager loading with the images that load with them while the package has not loaded them on
    the device (the image of cuBLAS once: with the first cuBLAS use when the call declares one, with the modules of the
    kinds of its products, ``blas_products`` or by default _BLAS_PRODUCTS of ``blas``, also beside a handle of PyTorch
    made before; else with the cuSOLVER handle, which loads it; what the first solver call of PyTorch loads beyond them
    for 'torch')."""
    import torch
    from tenex._kernel_code import SOLVER_IMAGE
    from tenex._kernel_code import TORCH_SOLVER_IMAGE
    from tenex._kernel_code import image_resident
    from tenex._kernel_code import module_loading_eager
    index = torch.device(device).index if not isinstance(device, int) else device
    index = torch.cuda.current_device() if index is None else int(index)
    capability = tuple(torch.cuda.get_device_capability(index))

    def table(values):
        return values.get(capability, max(values.values()))
    from tenex._kernel_code import TORCH_BLAS_MADE
    from tenex._kernel_code import TORCH_SOLVER_MADE
    eager = module_loading_eager()
    products = (tuple(blas_products) if blas_products is not None else _BLAS_PRODUCTS[blas]) if blas is not None else ()
    blas_image = blas_eager_need(index, products) if blas is not None else 0
    # (a handle of PyTorch made on the device already, by an earlier call: no handle, beside the modules of its products
    # that are still to load)
    modules_only = 0
    if blas == 'torch' and image_resident(TORCH_BLAS_MADE, index):
        blas, modules_only = None, blas_image
    if solver == 'torch' and image_resident(TORCH_SOLVER_MADE, index):
        solver = None
    first_blas, first_solver = modules_only, 0
    if blas is not None:
        first_blas = next_handle_bytes(table(_BLAS_HANDLE_BYTES), index) + blas_image
        if blas == 'torch':
            first_blas += reserved_bytes(blas_workspace_bytes(index))
    if solver is not None:
        # (beside the cuBLAS handle of the same call, the cuSOLVER handle is made beside a live handle)
        first_solver = (next_handle_bytes(table(_SOLVER_HANDLE_BYTES), index) if blas is None
                        else table(_SOLVER_HANDLE_BYTES) - _SHARED_HANDLE_BYTES)
        if eager:
            if not image_resident(SOLVER_IMAGE, index):
                first_solver += table(_SOLVER_EAGER_IMAGE_BYTES)
            if blas is None:
                first_solver += blas_eager_need(index, ())
            if solver == 'torch' and not image_resident(TORCH_SOLVER_IMAGE, index):
                first_solver += table(_TORCH_SOLVER_EAGER_EXTRA_BYTES)
    return first_blas, first_solver


# The first launches of PyTorch kernels that a step of the package makes on a device (first_launches): the names of
# the lists of operations already launched there in this process (each list once for each device).
_FIRST_LAUNCHED = set()
_FIRST_LAUNCH_LOCK = None


def first_launches(device, name, launches, code_bytes, what) -> bool:
    """The first launches of the PyTorch kernels of a step of the package on CUDA device ``device``, made once in the
    process before the plans of the step read the room: under lazy module loading (CUDA_MODULE_LOADING=LAZY, the
    default) the first launch of a kernel loads its code outside the allocator of PyTorch, and a load that does not fit
    leaves the kernel unusable for the process ("CUDA error: out of memory" of the launch, which no recovery undoes).
    ``launches``: the operations of the step (callables of the device), run once each on tiny inputs. ``code_bytes``:
    the free memory that their first launches take, measured for each compute capability (the nearest one measured for
    another: the difference of major * 10 + minor, the lower of two at equal distance). The free memory must hold that
    code and two pages, after the cached blocks of PyTorch that hold no tensor are released; else MemoryRefusal before
    any launch. The code that the launches took counts for the running call as memory that it holds (note_call_held). A
    list ``name`` launched on the device already, in this process, or being launched there (a launch of the list that
    reaches the same step again: candidates of the exact filter runs prepare itself), makes nothing. Returns whether it
    launched."""
    import threading
    import torch
    from tenex._kernel_code import note_call_held
    global _FIRST_LAUNCH_LOCK
    if _FIRST_LAUNCH_LOCK is None:
        _FIRST_LAUNCH_LOCK = threading.RLock()
    index = torch.device(device).index if not isinstance(device, int) else int(device)
    index = torch.cuda.current_device() if index is None else int(index)
    with _FIRST_LAUNCH_LOCK:
        if (name, index) in _FIRST_LAUNCHED:
            return False
        major, minor = torch.cuda.get_device_capability(index)
        near = min(code_bytes, key=lambda cc: (abs(cc[0] * 10 + cc[1] - (major * 10 + minor)), cc))
        code = int(code_bytes[near])
        need = code + 2 * _SEGMENT_GRANULE
        free = int(torch.cuda.mem_get_info(index)[0])
        if free < need:
            torch.cuda.empty_cache()
            free = int(torch.cuda.mem_get_info(index)[0])
        if free < need:
            raise refusal(f'the first launches of the PyTorch kernels of {what}', need, free, index,
                          detail=f' for the code that they load outside the allocator of PyTorch ({code:,} bytes '
                                 f'measured for sm_{near[0]}{near[1]}) and two pages beside it')
        dev = torch.device('cuda', index)
        _FIRST_LAUNCHED.add((name, index))
        try:
            with torch.cuda.device(dev):
                torch.cuda.synchronize()
                before = (int(torch.cuda.mem_get_info(index)[0])
                          + int(allocator_stats(index).get('reserved_bytes.all.current')))
                for launch in launches:
                    launch(dev)
                torch.cuda.synchronize()
                after = (int(torch.cuda.mem_get_info(index)[0])
                         + int(allocator_stats(index).get('reserved_bytes.all.current')))
        except BaseException:
            _FIRST_LAUNCHED.discard((name, index))
            raise
        note_call_held(index, max(0, before - after))
    # (the tensors of the launches go now, not in a later cyclic collection inside the plans of the step)
    import gc
    gc.collect()
    return True


def require_torch_blas_image(device, what, products=_BLAS_PRODUCTS['torch']):
    """Before the first cuBLAS call of PyTorch of the calling thread on CUDA device ``device`` (the rule of
    tenex/csrc/torch_blas_image.h): MemoryRefusal when the free memory, after the cached blocks of PyTorch that hold no
    tensor are released, cannot hold the handle with its first cuBLAS use (blas_first_use_bytes), the segment of its
    workspace (blas_workspace_bytes) and two pages; else makes the handle (torch.cuda.current_blas_handle, which under
    eager loading loads the image of cuBLAS, and takes its workspace for the current stream), noted with the segment of
    the workspace for the running call as memory that it holds. ``products``: the kinds of the products of PyTorch that
    the call runs (_BLAS_EAGER_PRODUCT_BYTES), whose modules eager loading loads at their first product: counted with
    the handle, and once the thread has made the handle there through this function only those not loaded yet
    (tenex/csrc/blas_handle_room.h require_blas_products). Returns whether it made the handle now. ``what`` names the
    call in the refusal."""
    import torch
    from tenex._kernel_code import mark_image_resident
    from tenex._kernel_code import module_loading_eager
    from tenex._kernel_code import note_call_held
    global _torch_blas
    if _torch_blas is None:
        import threading
        _torch_blas = threading.local()
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else int(index)
    devices = getattr(_torch_blas, 'devices', None)
    if devices is None:
        devices = _torch_blas.devices = set()
    if index in devices:
        modules = blas_eager_need(index, products)
        if modules > 0:
            need = modules + 2 * _SEGMENT_GRANULE
            free = int(torch.cuda.mem_get_info(index)[0])
            if free < need:
                torch.cuda.empty_cache()
                free = int(torch.cuda.mem_get_info(index)[0])
            if free < need:
                raise refusal('the first products of PyTorch for ' + what, need, free, index,
                              detail=(f' for the code of cuBLAS that they load under CUDA_MODULE_LOADING=EAGER and two '
                                      f'pages beside it ({modules:,} bytes, counted again when a call outside the '
                                      f'package loaded it)'))
            mark_blas_products(index, products)
            note_call_held(index, modules)
        return False
    from tenex._kernel_code import PENDING_BLAS
    from tenex._kernel_code import clear_pending
    clear_pending(PENDING_BLAS, index)          # (stated here, or reached here)
    first = blas_first_use_bytes(index, products)
    workspace = reserved_bytes(blas_workspace_bytes(index))
    need = first + workspace + 2 * _SEGMENT_GRANULE
    free = int(torch.cuda.mem_get_info(index)[0])
    if free < need:
        torch.cuda.empty_cache()
        free = int(torch.cuda.mem_get_info(index)[0])
    if free < need:
        eager = module_loading_eager()
        raise refusal('the cuBLAS handle of PyTorch for ' + what, need, free, index,
                      detail=(f' for a handle of cuBLAS{" with its first use under CUDA_MODULE_LOADING=EAGER" if eager else ""}, '
                              f'the segment of its workspace and two pages beside it ({first:,} bytes measured outside '
                              f'the allocator of PyTorch{", the first use counted again when a call outside the package made it" if eager else ""}, '
                              f'and {workspace:,} bytes of the workspace in the allocator)'))
    from tenex._kernel_code import TORCH_BLAS_MADE
    from tenex._kernel_code import image_resident
    if not image_resident(TORCH_BLAS_MADE, index):
        # (the workspace is a block of the caching allocator of PyTorch, which a memory fraction of the process bounds
        # and the free memory above does not show: its segment within the room of the allocator, device_room, else the
        # workspace would run the allocator out of memory inside current_blas_handle)
        room = device_room(index)
        if room < workspace:
            raise refusal('the cuBLAS handle of PyTorch for ' + what, workspace, room, index,
                          detail=(f' for the segment of the workspace of the handle in the allocator of PyTorch '
                                  f'({workspace:,} bytes, within the memory that the process can take there)'))
    # (the handle and its workspace count once in the process: the pool of PyTorch gives a later thread the handle
    # and the workspace that an earlier thread left; the first use of the image once it loads)
    made = not image_resident(TORCH_BLAS_MADE, index)
    image = first - next_handle_bytes(_BLAS_HANDLE_BYTES.get(tuple(torch.cuda.get_device_capability(index)),
                                                             max(_BLAS_HANDLE_BYTES.values())), index)
    with torch.cuda.device(index):
        torch.cuda.current_blas_handle()
    if made:
        from tenex._kernel_code import add_live_library_handle
        add_live_library_handle(index)          # (the handle of PyTorch lives as long as the process)
    mark_image_resident(TORCH_BLAS_MADE, index)
    mark_blas_products(index, products)
    note_call_held(index, (first + workspace) if made else image)
    devices.add(index)
    return True


def _blas_handle_refusal(error, devices):
    """The refusal (MemoryRefusal) of a cuBLAS handle of PyTorch that could not be made for want of device memory
    (cublasCreate with CUBLAS_STATUS_ALLOC_FAILED or CUBLAS_STATUS_NOT_INITIALIZED, at the first product of a thread on
    a device), else None. Such a failure breaks no later call (tenex/csrc/blas_handle_room.h), and the stage gives it
    to the caller at once as a refusal of the size of a handle and two pages."""
    text = str(error)
    if not isinstance(error, RuntimeError) or 'cublasCreate' not in text or not (
            'CUBLAS_STATUS_ALLOC_FAILED' in text or 'CUBLAS_STATUS_NOT_INITIALIZED' in text or
            'cuBLAS error 3 ' in text):
        return None
    import torch
    try:
        index = torch.cuda.current_device() if not devices else int(next(iter(devices)))
        free = int(torch.cuda.mem_get_info(index)[0])
        handle = blas_first_use_bytes(index)
        from tenex._kernel_code import module_loading_eager
        eager = module_loading_eager()
    except Exception:                   # noqa: BLE001 (the message of an error)
        return None
    need = max(handle + 2 * _SEGMENT_GRANULE, free + 1)
    return refusal('the cuBLAS handle of PyTorch', need, free, index,
                   detail=f' for a handle of cuBLAS and two pages beside it ({handle:,} bytes measured, which the '
                          f'handle takes outside the allocator of PyTorch at the first product of a thread on the '
                          f'device{", with the first cuBLAS use of the process under CUDA_MODULE_LOADING=EAGER" if eager else ""}; '
                          f'{text.splitlines()[0][:160]})', code=0)


# (the depth of the entries of counts_call_code in each thread)
_code_scope = None


def counts_call_code(function):
    """A decorator for an entry that a caller can run outside a stage of retry_out_of_memory (the Gaussian TE and its
    surrogate test, tenex.gaussian_te.compute and tenex.inference.gaussian_surrogate.run): outside a stage and outside
    another such entry, the entry begins the code of a call (tenex._kernel_code.begin_call_code) and ends it when it
    returns, so that its refusals state as held by the call only the kernel code and the library handles that this call
    made (before, the code that an earlier call of the process had loaded counted for every later entry that no stage
    began, and its refusals stated it in their need and their room: tests/test_gaussian_memory_counts.py). Inside a
    stage or another entry, it runs the entry as it is."""
    import functools
    import threading

    @functools.wraps(function)
    def counted(*args, **kwargs):
        global _code_scope
        if _code_scope is None:
            _code_scope = threading.local()
        if getattr(_code_scope, 'depth', 0) or (_retrying is not None and getattr(_retrying, 'active', False)):
            return function(*args, **kwargs)
        from tenex._kernel_code import begin_call_code
        from tenex._kernel_code import end_call_code
        _code_scope.depth = 1
        begin_call_code()
        try:
            return function(*args, **kwargs)
        finally:
            _code_scope.depth = 0
            end_call_code()
    return counted


def retry_out_of_memory(call, devices=None):
    """``call()``, run again with smaller plans while a CUDA device runs out of memory (torch.OutOfMemoryError, which
    the compiled extensions raise too). After each failure the tensors of the attempt are freed with the unused
    memory that PyTorch caches, and the plans of the device that ran out of memory count on half of the share of its
    room that failed (plan_share, a lease of this stage): every chunked step of the stage then takes smaller chunks,
    whose values do not depend on them. When a smaller share makes a plan refuse its least unit (is_memory_refusal: a
    MemoryRefusal or a registered refusal type of a compiled extension, for the device whose share this stage
    lowered), the share goes up halfway to the one that ran out of memory. Every other error, also a refusal of a device
    that this stage did not lower and a refusal for host memory, goes to the caller unchanged at once. The stage stops
    with a MemoryRetryRefusal (a refusal and a torch.OutOfMemoryError) when no share of 1/SHARE_ONE lies between the
    two (the least unit of the stage does not fit), or when the same allocation failed at four shares down to an eighth
    (an allocation that no plan sizes, or one that alone does not fit: a smaller share cannot help). Its text is the
    refusal of the least unit in the one wording, with the room at the last attempt, then the retry: the shares, the
    free memory and what bounds it (the memory fraction of the process, or the part of the free memory that the device
    keeps), and the first failure. ``devices``: the CUDA devices of the call (call_devices; None:
    the current device); only their plans are lowered (_failed_devices). The leases are removed when the stage ends.
    Within a stage that already retries (in the same thread), ``call()`` runs once: the outer stage retries."""
    import threading
    import torch
    global _retrying
    if _retrying is None:
        _retrying = threading.local()
    if getattr(_retrying, 'active', False):
        return call()
    from tenex._host_arithmetic import default_host_arithmetic
    key = object()              # the lease of this stage on the shares of its devices
    windows = {}                # index -> [largest share that refused, least share that failed]
    failed_sizes = {}           # index -> (bytes, share) of the allocations that failed, in order
    failures = {}               # index -> the message of the first failure of that device
    failure = None              # the message of the first failure
    refusals = {}               # index -> (text, available) of the last refusal of the plans of that device
    arithmetic = default_host_arithmetic()      # (the default floating-point state of the host for the stage)
    entered = False
    final = None
    outcome = None              # the error that the call raises, if any

    def own_share(index):
        # the share that this stage holds on the device (the plans read the least share of the running stages, so a
        # refusal or a failure under the lower lease of another stage counts at the share of this one)
        leases = _leases.get(int(index)) or {}
        return int(leases.get(key, _starting_share()))

    try:
        _retrying.active = True
        # (the code of the kernels that the call loads counts as memory that it holds, over its attempts)
        from tenex._kernel_code import begin_call_code
        begin_call_code()
        arithmetic.__enter__()
        entered = True
        while final is None:
            try:
                return call()
            except torch.cuda.OutOfMemoryError as error:
                failed = _failed_devices(error, devices)
                if not failed or _final(error):
                    raise
                if failure is None:
                    failure = str(error)
                size = _allocation_bytes(error)
                for index in failed:
                    failures.setdefault(index, str(error))
                    # (the failure counts at the share that this stage holds, as a refusal does: the window is that of
                    # its own lease, which lies between the two ends after each event, so the window never inverts)
                    share = own_share(index)
                    window = windows.setdefault(index, [0, share])
                    window[1] = min(window[1], share)
                    sizes = failed_sizes.setdefault(index, [])
                    sizes.append((size, window[1]))
                    # (the same allocation failed at four shares, the last at most an eighth of the first: the plans do
                    # not size it, or it alone does not fit, and a smaller share cannot help)
                    last = sizes[-4:]
                    if (size is not None and len(last) == 4 and all(item[0] == size for item in last)
                            and last[0][1] >= 8 * last[-1][1]):
                        final = (index, f'the retries ran out: an allocation of {size:,} bytes on GPU {index} failed at '
                                 f'four shares of the room down to {window[1]}/{SHARE_ONE}: the plans of the stage do '
                                 f'not size it, or it alone does not fit, and a smaller share does not help; '
                                 f'{_limit_text(index)}', str(error), None)
                        break
                    # (after a refusal: the window between the share that refused and the one that failed is
                    # bisected down to 1/128 of the room, at most seven more runs from [512, 1024], so that a share
                    # between them that fits is found and the retries stay bounded)
                    if window[0] and window[1] - window[0] <= _REFUSED_WINDOW:
                        final = (index, f'the retries ran out: GPU {index} ran out of memory when the plans of the '
                                 f'stage counted on {window[1]}/{SHARE_ONE} of its room, and its plans refused '
                                 f'{window[0]}/{SHARE_ONE} (the least unit of the stage does not fit there): no share of '
                                 f'the {_REFUSED_WINDOW}/{SHARE_ONE} between them is left to try; {_limit_text(index)}',
                                 str(error), refusals.get(index))
                        break
                    if (window[0] + window[1]) // 2 <= window[0]:
                        refused = f', and its plans refused {window[0]}/{SHARE_ONE}' if window[0] else ''
                        final = (index, f'the retries ran out: GPU {index} ran out of memory also when the plans of '
                                 f'the stage counted on {window[1]}/{SHARE_ONE} of its room{refused}: the least unit of '
                                 f'the stage does not fit; {_limit_text(index)}', str(error), refusals.get(index))
                        break
                if final is not None:
                    break
                for index in failed:
                    window = windows[index]
                    _set_lease(index, key, (window[0] + window[1]) // 2)
            except Exception as error:      # noqa: BLE001 (only a refusal of a lowered device runs the stage again)
                blas = _blas_handle_refusal(error, devices)
                if blas is not None:
                    raise blas from None
                if not is_memory_refusal(error) or isinstance(error, tuple(_FIXED_REFUSAL_TYPES)):
                    raise                   # (also a refusal of plans that do not follow the share)
                index = refusal_device(error)
                if index is None and len(windows) == 1:
                    index = next(iter(windows))
                if index not in windows:
                    raise                   # (a refusal at the full share of its device: the call does not fit)
                window = windows[index]
                window[0] = max(window[0], own_share(index))
                # (the text of the refusal and the room it read, not the error, whose traceback holds the tensors of the
                # attempt)
                available = getattr(error, 'available', None)
                refusals[index] = (str(error), int(available) if available is not None else 0)
                if (window[0] + window[1]) // 2 <= window[0] or window[1] - window[0] <= _REFUSED_WINDOW:
                    final = (index, f'the retries ran out: the least unit of the stage does not fit the memory of '
                             f'GPU {index} beside the memory that it ran out of: with {window[0]}/{SHARE_ONE} of its '
                             f'room its plans refuse: {error}; {_limit_text(index)}', failures.get(index, failure),
                             refusals[index] + (True,))
                    break
                _set_lease(index, key, (window[0] + window[1]) // 2)
            # (outside the handler, whose traceback holds the tensors of the attempt)
            _retrying.devices = sorted(windows)
            _release_device_memory()
        # (raised outside the handler: the final error holds no context, so the failed attempt, its traceback and its
        # tensors are freed; an error of the release is a note of the final error, which it does not replace)
        released = None
        try:
            _retrying.devices = sorted(windows)
            _release_device_memory()
        except Exception as error:      # noqa: BLE001
            released = repr(error)
        index, note, failed_text, refused = final
        if refused is not None and len(refused) == 2:
            refused = refused + (False,)
        final = _retry_refusal(index, note, failed_text, refused)
        if released is not None:
            final.add_note(f'(the release of the cache after the last attempt raised {released})')
        raise final
    except BaseException as error:
        outcome = error
        raise
    finally:
        _retrying.active = False
        _retrying.devices = None
        hook_error = None
        try:
            from tenex._kernel_code import end_call_code
            end_call_code()
        except Exception as error:      # noqa: BLE001 (a binding of a compiled extension)
            hook_error = error
        for index in windows:
            try:
                _set_lease(index, key, None)
            except Exception as error:  # noqa: BLE001 (a share hook of a compiled extension)
                hook_error = hook_error or error
        if entered:
            arithmetic.__exit__(None, None, None)
        if hook_error is not None:
            # (the error of a share hook is the error of a call that finished, and a note of the error of a call that
            # raised, which it does not replace)
            if outcome is None:
                try:
                    raise hook_error
                finally:
                    hook_error = None
            outcome.add_note(f'(a share hook raised when the leases of the stage were removed: {hook_error!r})')
        # (no local of this frame keeps an error: the traceback of an error holds this frame, so an error in a local
        # would make a cycle frame -> error -> traceback -> frame, which keeps the frames of the stage and their device
        # tensors alive after a refusal until the cyclic collector runs; the next call then planned beside them)
        outcome = final = hook_error = None


def retries_out_of_memory(stage):
    """The decorator of a stage that runs out of device memory: retry_out_of_memory of each call. The stage computes
    its outputs from its arguments without changing them, so that a run again gives the same values."""
    import functools

    @functools.wraps(stage)
    def retried(*args, **kwargs):
        return retry_out_of_memory(lambda: stage(*args, **kwargs), call_devices(args, kwargs))

    return retried


def tensor_items(total, per_tensor, room, held=(), unknown=None, minimum=1, device=None) -> int:
    """fitting_items of a chunk that holds one tensor of ``per_tensor[i]`` bytes for each item for every i (in this
    order), after the tensors ``held`` (``device``: the device of the room, fitting_items)."""
    per_tensor = tuple(int(size) for size in per_tensor)
    return fitting_items(total, lambda count: tuple(count * size for size in per_tensor), room, held=held,
                         unknown=unknown, minimum=minimum, device=device)


def fits(room, *sizes, device=None) -> bool:
    """Whether tensors of ``sizes`` bytes (allocated in this order and held at one time) fit ``room`` bytes in the
    segments of the PyTorch allocator (device_reserved_bytes beside the held free blocks of CUDA device ``device``;
    None: the count of an empty cache); True when ``room`` is None (unknown)."""
    return room is None or device_reserved_bytes(device, *sizes) <= int(room)


def kernel_stack_growth(device, *modules) -> int:
    """The bytes that a launch of a kernel of the compiled ``modules`` may still add to the stack reservation of CUDA
    device ``device`` (their kernel_stack_growth: the growth of the stack limit to the largest stack frame of their
    kernels, for every thread that can be resident on the device; 0 once the limit holds it). A plan that reads the
    free memory before such a launch counts it; the stack of the limit itself is not in the free memory."""
    import torch
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    return max([0] + [int(module.kernel_stack_growth(int(index))) for module in modules])


def device_room(device, launch=0) -> int:
    """The bytes of one allocation that this process can make on CUDA device ``device`` now, beside ``launch`` bytes
    that kernel launches may still take (device_room_parts: a new segment and the cached segments that hold no
    tensor; under a memory fraction in whole segment granules of 2 MiB, so that an allocation of the planned size,
    which the allocator rounds up to a granule, stays within it). A step counts its further allocations in the bytes
    it holds back."""
    new, releasable = device_room_parts(device, launch)
    return new + releasable


def host_room():
    """The bytes of host memory available now (MemAvailable, or the room that a cgroup memory limit leaves when that
    is smaller), or None when it is unknown."""
    from tenex.inference.surrogate_testing import _available_host_bytes
    from tenex._storage import current
    available = _available_host_bytes()
    workspace = current.get()
    if workspace is None or workspace.limit is None:
        return available
    return workspace.limit if available is None else min(workspace.limit, available)


def room(device):
    """device_room of a CUDA device, else host_room (None when unknown)."""
    import torch
    device = torch.device(device)
    return device_room(device) if device.type == 'cuda' else host_room()


def items(total, per_item, available, held=0, unknown=None) -> int:
    """The items of one chunk of ``total`` items of ``per_item`` bytes each: as many as ``available`` bytes hold after
    ``held`` bytes of the same step that are still to be allocated, at least one and at most ``total``.
    ``available`` None (unknown) gives ``unknown`` items (every item when ``unknown`` is None)."""
    total = max(1, int(total))
    if available is None:
        return total if unknown is None else max(1, min(total, int(unknown)))
    return max(1, min(total, (int(available) - int(held)) // max(1, int(per_item))))


def blas_workspace_bytes(device) -> int:
    """Bytes of the cuBLAS workspace that PyTorch allocates in its caching allocator at the first cuBLAS call of a
    handle on a stream (torch.mm, torch._int_mm, the triangular solves), and keeps for that handle and stream
    (parseChosenWorkspaceSize of PyTorch 2.12): the ":SIZE:COUNT" pairs of CUBLAS_WORKSPACE_CONFIG (SIZE in KiB), else
    32 MiB on devices of compute capability 9, 10 and 12 and 8 MiB and 128 KiB on the others. A plan whose step may be
    the first cuBLAS call of its thread on the device counts it."""
    import os
    import re
    import torch
    major = torch.cuda.get_device_capability(device)[0]
    default = 4096 * 8 * 1024 if major in (9, 10, 12) else 4096 * 1024 * 2 + 16 * 1024 * 8
    pairs = re.findall(r':([0-9]+):([0-9]+)', os.environ.get('CUBLAS_WORKSPACE_CONFIG', ''))
    return sum(int(size) * 1024 * int(count) for size, count in pairs) if pairs else default
