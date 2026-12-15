"""One TENEX call at a time on each GPU of the process.

The native work of TENEX sets attributes of its kernels that hold for the whole device (the dynamic shared memory of a
launch) and plans its batches from the free memory of the device, so two calls on one GPU from two Python threads
would change each other's launches and plans. Every public entry that computes on GPUs holds the GPUs of its call from
the end of its argument checks to its end, the memory planning included, through the device leases of the lease
extension (tenex._ext.device_leases, a small extension of host code). The native pipeline and the functions of every
other extension that works on a GPU hold the GPUs of their calls through the same table (device_calls_api.h:
DeviceCalls, wrap_module), so no GPU extension needs another one to load.

- A call that asks for a GPU that another call holds waits until that call releases it, without the GIL.
- A call takes every GPU it uses in one request: the GPUs that its entry names (the devices of the call, of its inputs
  and of the device-resident data it reads), and at its first device work the pending GPUs of all the entries that
  the thread is in, together. A request takes its GPUs in the order of their indices and waits only for GPUs above all
  those that the lease of the call holds; a request for a lower GPU that the lease does not hold raises a RuntimeError
  instead (and so does a request of a worker for a GPU that its call does not hold). So calls never wait on each
  other in a cycle.
- A thread works under the lease of its call: a request for GPUs that the lease holds returns at once (an entry that
  calls another entry).
- A worker thread of a call runs its function under the lease of the call (``carried``), so that its native work does
  not wait for the call itself.
- Every request is recorded in the thread with the tag of the scope that owns it before the native acquire returns,
  and the scope gives back its tag first when it ends, so an exception at any point (a KeyboardInterrupt while a call
  waits) never leaves a GPU held, and neither does a second interrupt during that cleanup (a double Ctrl-C).
- Calls on different GPUs run at once. A child made by fork starts with no GPU held.

A call on the CPU takes no lease and loads nothing.
"""
import contextlib
import functools
import inspect
import itertools
import numbers
import threading

_tags = itertools.count(1)          # the tags of the scopes and of held() (next() is atomic under the GIL)


class DeviceLeaseError(RuntimeError):
    """A request of the device leases that the lease table refused (a GPU below one that the call holds, or a worker
    asking for a GPU that its call does not hold) or that could not be made (the lease extension cannot be loaded).
    The lease extension and every GPU extension raise this type for it. It is never a reason to go on without the
    GPUs: the code of TENEX that catches RuntimeError or Exception around its device work lets it through."""


_lease_extension = None         # the lease extension once loaded (read by the cleanups without an import)


def _module():
    """The lease extension (tenex._ext.device_leases: the lease table of the process, host code only); a
    DeviceLeaseError when it cannot be loaded."""
    global _lease_extension
    if _lease_extension is None:
        from tenex.kernels import _loader
        try:
            _lease_extension = _loader.import_compiled("device_leases")
        except Exception as error:
            raise DeviceLeaseError(f"the device leases of tenex._ext.device_leases cannot be loaded: {error}") \
                from error
    return _lease_extension


def api_capsule():
    """The lease functions of the lease extension for the native pipeline and the other extensions that work on a GPU
    (device_calls_api.h), which attach to them at their module init: one lease table for the whole process."""
    return _module().device_calls_api()


def _loaded_module():
    """The lease extension when it is loaded already, else None (a thread that holds a lease has loaded it)."""
    return _lease_extension


def _gpu_indices(devices) -> list:
    """The GPU indices of ``devices``: integers, torch.device of type cuda (an index of None is the current device of
    PyTorch), or strings 'cuda' or 'cuda:N'; CPU devices and None are left out."""
    indices = set()
    for device in devices:
        if device is None or isinstance(device, bool):
            continue
        if isinstance(device, numbers.Integral):
            indices.add(int(device))
            continue
        import torch
        device = torch.device(device)
        if device.type == "cuda":
            indices.add(torch.cuda.current_device() if device.index is None else int(device.index))
    return sorted(index for index in indices if index >= 0)


def _acquire(module, indices, tag) -> None:
    """One request for ``indices``, recorded in the thread with ``tag`` before it returns (see the module
    docstring)."""
    module.device_lease_acquire(indices, tag)


def _give_back(tag) -> None:
    """Give back the requests of the calling thread with ``tag`` (none when the lease extension is not loaded: then the
    thread holds no request)."""
    module = _loaded_module()
    if module is not None:
        module.device_lease_release_tag(tag)


@contextlib.contextmanager
def held(devices):
    """Hold the GPUs of ``devices`` for the calling thread while the block runs (see the module docstring)."""
    indices = _gpu_indices(devices)
    if not indices:
        yield
        return
    hold_pending()                  # the pending GPUs of the scopes of the thread first, in their own request
    module = _module()
    tag = next(_tags)
    try:
        _acquire(module, indices, tag)
        yield
    finally:
        # the request goes back first, also when another interrupt arrives during this cleanup (see call_scope)
        interrupt = None
        try:
            module.device_lease_release_tag(tag)
        except KeyboardInterrupt as error:
            interrupt = error
            try:
                module.device_lease_release_tag(tag)
            except KeyboardInterrupt:
                try:
                    module.device_lease_release_tag(tag)
                except KeyboardInterrupt:
                    module.device_lease_release_tag(tag)
        if interrupt is not None:
            raise interrupt


def carried(function):
    """``function`` run, in any thread, under the lease of the calling thread (for the workers of a call; they must
    end before the call releases its GPUs). Without a lease it is ``function`` itself."""
    hold_pending()                                      # a worker of a call is device work of the call
    module = _loaded_module()
    lease = module.device_lease_current() if module is not None else 0
    if not lease:
        return function

    @functools.wraps(function)
    def run(*args, **kwargs):
        previous = module.device_lease_join(lease)
        try:
            return function(*args, **kwargs)
        finally:
            module.device_lease_restore(previous)
    return run


_scopes = threading.local()


class _Scope:
    """One entry call of a thread: its tag (the requests it owns) and the GPUs it waits to hold (``pending``) until its
    first device work."""
    __slots__ = ("tag", "pending")

    def __init__(self, tag, pending):
        self.tag, self.pending = tag, pending


@contextlib.contextmanager
def call_scope(pending=None):
    """The scope of one entry call in the calling thread: the requests that it owns (hold_for_call, and the pending
    GPUs taken by hold_pending) are given back when it ends, also after an error or an interrupt. ``pending`` GPUs are
    taken at the first device work of the call (hold_pending)."""
    scopes = getattr(_scopes, "stack", None)
    if scopes is None:
        scopes = _scopes.stack = []
    scope = _Scope(next(_tags), _gpu_indices(pending) if pending else None)
    depth = len(scopes)
    try:
        scopes.append(scope)
        yield
    finally:
        # The requests of the scope go back first, then the scope and the scopes above it leave the stack of the thread
        # in one step. A KeyboardInterrupt can arrive at a call or at a jump back of Python code: one that arrives
        # during this cleanup (a second Ctrl-C) is caught by nested tries, which give the tag back again (a tag given
        # back twice gives back nothing the second time), and raised after the bookkeeping. The tries are nested, not
        # a loop, so no jump back outside a try comes before the requests are back; the slice deletion runs no Python
        # code.
        interrupt = None
        try:
            _give_back(scope.tag)
        except KeyboardInterrupt as error:
            interrupt = error
            try:
                _give_back(scope.tag)
            except KeyboardInterrupt:
                try:
                    _give_back(scope.tag)
                except KeyboardInterrupt:
                    _give_back(scope.tag)
        del scopes[depth:]
        if interrupt is not None:
            raise interrupt


def scoped(function):
    """``function`` run in its own call_scope (a decorator of the entries that call hold_for_call)."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        with call_scope():
            return function(*args, **kwargs)
    return call


def hold_for_call(devices) -> None:
    """Hold the GPUs of ``devices`` until the innermost call_scope of the calling thread ends: for an entry that knows
    the GPUs of its call only after its checks, and holds them from there to its end. The pending GPUs of the scopes of
    the thread join the request."""
    scopes = getattr(_scopes, "stack", None)
    if not scopes:
        raise RuntimeError("hold_for_call needs a call_scope (tenex._device_calls.scoped)")
    indices = _gpu_indices(devices)
    if not indices:
        hold_pending()
        return
    scope = scopes[-1]
    taken = _take_pending(scopes)
    if taken is None:
        _acquire(_module(), indices, scope.tag)
        return
    # one request for the pending GPUs and these, owned by the outermost scope with pending GPUs
    owner, gpus, cleared = taken
    try:
        module = _module()
        _acquire(module, sorted(set(gpus) | set(indices)), owner.tag)
    except BaseException:
        _restore_pending(cleared)           # nothing taken: the GPUs stay pending, the error goes to the caller
        raise
    if owner is not scope:
        _acquire(module, indices, scope.tag)                # passes through: the lease holds them


def _take_pending(scopes):
    """The pending GPUs of all the scopes of the thread (cleared), with the outermost scope that had some and the
    cleared lists of the scopes (for _restore_pending), or None."""
    owner, gpus, cleared = None, set(), []
    for scope in scopes:
        if scope.pending:
            owner = owner or scope
            gpus.update(scope.pending)
            cleared.append((scope, scope.pending))
            scope.pending = None
    return (owner, sorted(gpus), cleared) if owner is not None else None


def _restore_pending(cleared) -> None:
    """The pending GPUs of the scopes again, after a request for them failed: a later hook of the call asks again, so
    a refused or failed acquire is never lost."""
    for scope, pending in cleared:
        scope.pending = sorted(set(scope.pending or ()) | set(pending))


def defer_for_call(devices) -> None:
    """Hold the GPUs of ``devices`` from the first device work of the innermost call_scope of this thread to its end
    (hold_pending): for an entry whose later checks (those of a method, an option or a route) come after it knows its
    GPUs, so that a call refused by them does not wait."""
    scopes = getattr(_scopes, "stack", None)
    if not scopes:
        raise RuntimeError("defer_for_call needs a call_scope (tenex._device_calls.scoped)")
    scope = scopes[-1]
    scope.pending = sorted(set(scope.pending or ()) | set(_gpu_indices(devices)))


def hold_pending() -> None:
    """Take the pending GPUs of all the entry calls of this thread in one request, owned by the outermost of them:
    called by the first device work of a call, its first use of a native module (tenex.kernels._loader, the CUDA
    dispatch of the pseudotime extension), its first memory plan (tenex._memory_plan) and its first worker thread. The
    argument checks of an entry come before that work, so a call that its checks refuse never waits for another
    call. A request that fails (DeviceLeaseError) leaves the GPUs pending and raises: the hooks that run inside a
    broader except let a DeviceLeaseError through."""
    scopes = getattr(_scopes, "stack", None)
    if not scopes or getattr(_scopes, "taking", False):
        return
    if not any(scope.pending for scope in scopes):
        return
    _scopes.taking = True
    try:
        owner, gpus, cleared = _take_pending(scopes)
        try:
            _acquire(_module(), gpus, owner.tag)
        except BaseException:
            _restore_pending(cleared)       # nothing taken: the GPUs stay pending, the error goes to the caller
            raise
    finally:
        _scopes.taking = False


_DEVICE_ARGUMENTS = ("device", "devices", "device_ids")


def _argument_gpus(bound) -> list:
    """The GPUs that the bound arguments of a call name: the values of device, devices and device_ids (also inside
    **kwargs), and the CUDA tensors and the other objects with a CUDA ``device`` among the arguments (also inside
    lists, tuples and **kwargs)."""
    import torch
    named, tensors = [], []

    def visit(value, depth=0):
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                tensors.append(int(value.device.index))
        elif isinstance(value, (list, tuple)) and depth == 0:
            for item in value:
                visit(item, 1)
        else:
            device = getattr(value, "device", None)     # device-resident data (the pair values of a result)
            if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
                tensors.append(int(device.index))

    for name, value in bound.items():
        if isinstance(value, dict) and name not in _DEVICE_ARGUMENTS:      # **kwargs
            for key, item in value.items():
                if key in _DEVICE_ARGUMENTS:
                    named.append(item)
                else:
                    visit(item)
        elif name in _DEVICE_ARGUMENTS:
            named.append(value)
        else:
            visit(value)
    gpus = list(tensors)
    for value in named:
        if value is None:
            continue
        if isinstance(value, (str, bytes, torch.device, numbers.Integral)):
            items = [value]
        elif hasattr(value, "tolist"):                  # an array of GPU indices
            items = value.tolist()
            items = items if isinstance(items, list) else [items]
        else:
            try:
                items = list(value)
            except TypeError:
                items = [value]
        for item in items:
            try:
                gpus.extend(_gpu_indices([item]))
            except (TypeError, ValueError, RuntimeError):
                pass                                    # the call refuses the value itself
    return sorted(set(gpus))


def holding_gpus(function):
    """``function`` run while its call holds the GPUs that its arguments name (_argument_gpus), from its first device
    work (hold_pending) to its end: for the entries whose GPUs follow from their arguments. The argument checks of the
    call run before, so a refused call does not wait. A call whose arguments name no GPU holds nothing."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def call(*args, **kwargs):
        try:
            gpus = _argument_gpus(signature.bind(*args, **kwargs).arguments)
        except TypeError:
            gpus = []                                   # the call refuses the arguments itself
        with call_scope(pending=gpus):
            return function(*args, **kwargs)
    return call
