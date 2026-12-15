"""Explicit AOT/JIT selection shared by the CUDA TE loaders. Every module that a loader returns has the current
developer and test switches (tenex._hooks) pushed into it."""
import importlib
import importlib.util
import os
import threading
from pathlib import Path

# Modules whose build tag was checked: (path, size, modification time) -> None
_checked = {}
_checked_lock = threading.Lock()
_digest = []
# Modules of load_compiled, checked and imported once in a process: name -> module. A file that changes under a
# running process is not checked again.
_loaded = {}


def _expected_tag():
    from tenex import __version__
    from tenex._build_tag import source_digest
    from tenex._build_tag import tag_text
    with _checked_lock:
        if not _digest:
            _digest.append(source_digest(Path(__file__).resolve().parents[1]))
    return tag_text(__version__, _digest[0])


def check_build(name, path):
    """Refuse an extension file that is truncated or that was built from other native sources than the ones of this
    package, before it is loaded."""
    from tenex._build_tag import MINIMUM_SIZE
    from tenex._build_tag import read_tag
    from tenex._build_tag import required_size
    status = os.stat(path)
    key = (str(path), status.st_size, status.st_mtime_ns)
    if key in _checked:
        return
    with open(path, "rb") as handle:
        data = handle.read()
    # A file too short for the headers of any extension format is truncated whatever its format.
    required = required_size(data) if len(data) >= MINIMUM_SIZE else MINIMUM_SIZE
    if required is not None and len(data) < required:
        raise RuntimeError(f"TENEX AOT kernel {name} ({path}) is truncated: {len(data)} of {required} bytes. "
                           "Reinstall the wheel.")
    found = read_tag(data)
    expected = _expected_tag()
    if found != expected:
        raise RuntimeError(
            f"TENEX AOT kernel {name} ({path}) was built from other native sources than this package "
            f"(build tag {found or 'missing'}, expected {expected}). Reinstall the wheel, or in a source "
            "checkout build the extensions again (python setup.py build_ext --inplace).")
    # (under CUDA_MODULE_LOADING=EAGER the code of its kernels loads with the extension: refused typed when a device with
    # a context cannot hold it, tenex._kernel_code)
    from tenex._kernel_code import check_eager_import
    check_eager_import(name, path, data)
    with _checked_lock:
        _checked[key] = None


def prepare_code(module):
    """The preload of the code of the kernels of an extension (tenex._kernel_code): its refusal is typed, and an
    extension whose plans live in Python preloads it before every first call on a device. Also for the modules of the
    development builds (the hook kernel_jit, tenex._hooks) that compile the native sources. The hooks of tenex._hooks
    are pushed into the module (tenex._hooks.register). Returns the module."""
    from tenex import _hooks
    _hooks.register(module)
    from tenex._kernel_code import guard_code
    from tenex._kernel_code import register_code_refusal
    from tenex._kernel_code import try_preload
    register_code_refusal(module)
    if hasattr(module, "_tenex_preload_code") and not getattr(module, "_tenex_code_in_plans", True):
        guard_code(module)
        # (the code first, when it fits, before the plans of the call that loads the module: tenex._kernel_code)
        try_preload(module)
    return module


def load_compiled(name, required=()):
    """Import the compiled module tenex._ext.<name> after the check of its build tag, in every mode. For modules
    without a run-time build (the hook kernel_jit does not apply to them). The check and the import run once in a
    process, and later calls return the same module."""
    from tenex._device_calls import hold_pending
    hold_pending()                      # the first native work of a call takes its pending GPUs
    return import_compiled(name, required)


def import_compiled(name, required=()):
    """load_compiled without taking the pending GPUs of the calling thread: for the lease extension itself
    (tenex._device_calls)."""
    module = _loaded.get(name)
    if module is None:
        spec = importlib.util.find_spec("tenex._ext." + name)
        if spec is None or not spec.origin or not os.path.isfile(spec.origin):
            raise RuntimeError(f"The compiled TENEX module {name} is not installed. Install a compatible wheel, or "
                               "build the extensions of a source checkout (python setup.py build_ext --inplace).")
        check_build(name, spec.origin)
        try:
            module = importlib.import_module("tenex._ext." + name)
        except ImportError as error:
            raise RuntimeError(
                f"Cannot load the compiled TENEX module {name} ({spec.origin}): {error}. Install a compatible "
                "wheel, or build the extensions of a source checkout again (python setup.py build_ext --inplace)."
            ) from error
        prepare_code(module)
        with _checked_lock:
            module = _loaded.setdefault(name, module)
    missing = [attribute for attribute in required if not hasattr(module, attribute)]
    if missing:
        raise RuntimeError(f"Incompatible compiled TENEX module {name}: missing {missing}. Rebuild the wheel.")
    return module


def selected_aot(name, required=()):
    """Return AOT, or None only when JIT was explicitly selected beforehand (development builds:
    tenex._hooks.override(kernel_jit="1"))."""
    from tenex import _hooks
    from tenex._device_calls import hold_pending
    hold_pending()                      # the first native work of a call takes its pending GPUs
    mode = _hooks.get("kernel_jit", "0").lower()
    if mode not in ("0", "false", "1", "true"):
        raise ValueError("the hook kernel_jit (tenex._hooks) must be 0, false, 1 or true")
    if mode in ("1", "true"):
        return None
    spec = importlib.util.find_spec("tenex._ext." + name)
    if spec is not None and spec.origin and os.path.isfile(spec.origin):
        check_build(name, spec.origin)
    try:
        module = importlib.import_module("tenex._ext." + name)
    except ImportError as error:
        raise RuntimeError(
            f"Cannot load TENEX AOT kernel {name}. Automatic JIT fallback is disabled. "
            "Install a compatible wheel, or explicitly select the run-time build of a development checkout "
            "(tenex._hooks.override(kernel_jit='1'))."
        ) from error
    missing = [attribute for attribute in required if not hasattr(module, attribute)]
    if missing:
        raise RuntimeError(f"Incompatible TENEX AOT kernel {name}: missing {missing}. Rebuild the wheel.")
    return prepare_code(module)
