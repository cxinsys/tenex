"""Developer and test switches of the package (private; not options).

TENEX takes no option of its behavior from an environment variable. A developer hook is set only through this module
(``tenex._hooks.override``, or ``apply`` in a child process): a hook selects a path proven to give the same bits,
overrides a plan, or injects a fault. None is documented as an option. The package does read the standard variables
of PyTorch, CUDA and the host that describe the runtime (``PYTORCH_CUDA_ALLOC_CONF`` and ``PYTORCH_ALLOC_CONF`` for
the allocator settings in its memory plans, ``CUBLAS_WORKSPACE_CONFIG`` and ``CUDA_MODULE_LOADING`` for the device
memory of cuBLAS, ``XDG_CACHE_HOME`` for its cache directory); they do not select a TENEX option.

Names and values
    A hook name is a lower-case string such as ``"native_plan_bytes"``. A value is a string. An unset hook reads as
    ``None``. ``override`` and ``apply`` also take an int (``str(value)``) or a bool (``"1"``/``"0"``), and ``None``
    to unset.

Python readers
    ``_hooks.get("cpu_math")`` where the code reads the hook, with its parsing after it; ``get(name, default)``
    returns ``default`` when the hook is not set.

Compiled readers
    ``tenex_hooks::get("native_plan_bytes")`` (tenex/csrc/test_hooks.h). Each extension module keeps its own table;
    this module pushes every value into a module when the loader registers it (``register``, called by
    tenex.kernels._loader and tenex.pseudotime._ext) and into every registered module on each change, so a hook set
    before the first load applies as well.

Tests
    ``with _hooks.override(native_plan_bytes=20 << 20): ...`` sets hooks for a block and restores the previous values
    on exit, nested blocks included. A test that starts a child process passes ``json.dumps(_hooks.snapshot())`` to it,
    and the child calls ``_hooks.apply(json.loads(text))`` before its work.

The values are process-wide: an override seen by one thread is seen by all of them.
"""
import contextlib
import threading

_VALUES: dict[str, str] = {}
_MODULES: dict[int, object] = {}     # id -> extension module with _set_hook (modules are never unloaded)
_LOCK = threading.RLock()


def get(name, default=None):
    """The value of hook ``name`` (a string), or ``default`` when it is not set."""
    return _VALUES.get(name, default)


def snapshot():
    """A copy of every hook that is set: {name: value}."""
    with _LOCK:
        return dict(_VALUES)


def apply(values):
    """Set every hook of the mapping ``values`` (``None`` unsets one) and push them into the loaded extension modules.
    Hooks not named in ``values`` keep their values."""
    with _LOCK:
        for name, value in values.items():
            _store(name, _text(name, value))


@contextlib.contextmanager
def override(**values):
    """Set hooks for the duration of a ``with`` block (``None`` unsets one inside it) and restore their previous values,
    set or unset, on exit."""
    with _LOCK:
        before = {name: _VALUES.get(name) for name in values}
        apply(values)
    try:
        yield
    finally:
        with _LOCK:
            for name, value in before.items():
                _store(name, value)


def register(module):
    """Push every hook into the compiled extension ``module`` and keep it for later changes; a module without
    ``_set_hook`` (one that reads no hook) is left alone. Called by the loaders when they load a module. Returns the
    module."""
    if hasattr(module, "_set_hook"):
        with _LOCK:
            if id(module) not in _MODULES:
                for name, value in _VALUES.items():
                    module._set_hook(name, value)
                _MODULES[id(module)] = module
    return module


def _text(name, value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    raise TypeError(f"hook {name} takes a str, an int, a bool or None; got {value!r}")


def _store(name, value):
    if not isinstance(name, str) or not name or name != name.lower() or name.startswith("tenex_"):
        raise ValueError(f"hook names are lower case without the tenex_ prefix; got {name!r}")
    if value is None:
        _VALUES.pop(name, None)
    else:
        _VALUES[name] = value
    for module in _MODULES.values():
        module._set_hook(name, value)
