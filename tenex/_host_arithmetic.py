"""The default floating-point state of the host for the checks and the arithmetic of a call: subnormal inputs and
results kept (no flush-to-zero, FTZ, and no denormals-are-zero, DAZ), round to nearest. A caller that runs with FTZ or
DAZ on (torch.set_flush_denormal(True), or a library that sets them) would otherwise get other validation and other
values: under DAZ a float64 value of 8e-323 compares equal to 0, so the float32 conversion check passed it, and under
FTZ the conversion itself makes a float32 subnormal 0. default_host_arithmetic sets the default state on the calling
thread for the call (the threads that the call starts inherit it) and gives it its own state back afterwards, sticky
flags and all. A call that works on the host (``pool``) sets it on the threads of the intra-op pool of PyTorch too,
which keep the state they were made with and run its tensor operations and the parallel loops of the compiled CPU
paths. A call on CUDA leaves that pool alone: setting the state of the pool starts it, and a process whose pool runs
cannot run parallel CPU work in a child made by fork (tests/test_pseudotime_cuda_call_fork.py). The probe of the state
is made from the bits of its values at run time, never from a float literal."""
import ctypes
import functools
import struct
import sys
import threading


def _probe():
    """The smallest subnormal (2^-1074) and the smallest normal (2^-1022) float64, made from their bits when called: a
    float literal is parsed when the module compiles, and under DAZ/FTZ 5e-324 parses to 0.0, which the .pyc keeps."""
    return (struct.unpack('<d', (1).to_bytes(8, 'little'))[0],
            struct.unpack('<d', (0x0010000000000000).to_bytes(8, 'little'))[0])

_state = threading.local()
_library = []
_pool_module = []
# The thread count of the intra-op pool of PyTorch whose threads were all seen in the default state (0: not yet). Such a
# pool keeps that state: a thread of the pool takes the state of the thread that creates it only at its creation, so
# only a pool with more threads needs another look.
_verified_pool_threads = [0]


def flushes_subnormals() -> bool:
    """Whether the floating-point state of the calling thread flushes subnormal values (DAZ: a subnormal input acts as
    0; FTZ: a subnormal result becomes 0)."""
    tiny, smallest_normal = _probe()
    return tiny + 0.0 == 0.0 or smallest_normal * 0.5 == 0.0


def _fenv():
    """The C library with fegetenv and fesetenv, or None."""
    if not _library:
        try:
            library = ctypes.CDLL(None)
            library.fegetenv.argtypes = [ctypes.c_void_p]
            library.fesetenv.argtypes = [ctypes.c_void_p]
            # Darwin defines FE_DFL_ENV as &_FE_DFL_ENV, a real object in
            # libSystem. Passing the glibc/musl sentinel there faults in fesetenv.
            if sys.platform == "darwin":
                library.default_env = ctypes.byref(ctypes.c_char.in_dll(library, "_FE_DFL_ENV"))
            elif sys.platform.startswith("linux"):
                library.default_env = ctypes.c_void_p(-1)
            else:
                library = None
            _library.append(library)
        except (OSError, AttributeError, ValueError):
            _library.append(None)
    return _library[0]


def _pool():
    """The host extension of the pseudotime module (enter_pool_arithmetic, exit_pool_arithmetic), or None."""
    # The macOS wheel has no OpenMP worker scope. Its native check always
    # returns true. Avoid loading the trajectory extension for TE calls.
    if sys.platform == "darwin":
        return None
    if not _pool_module:
        try:
            from tenex.pseudotime._ext import _load
            module = _load('cpu')
            _pool_module.append(module if hasattr(module, 'enter_pool_arithmetic') else None)
        except Exception:                       # noqa: BLE001 (no host extension: the pool is left as it is)
            _pool_module.append(None)
    return _pool_module[0]


def device_on_host(position, keyword='device'):
    """A ``pool`` rule of default_host_arithmetic for an entry whose device argument (``keyword``, or the positional
    argument at ``position``) says where it works: on the host when that argument names the CPU only ('cpu',
    torch.device('cpu'), or a list of no GPU). Anything else (a GPU, None, an argument that the entry refuses) leaves
    the pool alone."""
    def rule(*args, **kwargs):
        value = kwargs[keyword] if keyword in kwargs else (args[position] if len(args) > position else None)
        return _names_host(value)
    return rule


def _names_host(value) -> bool:
    import torch
    if isinstance(value, torch.device):
        return value.type == 'cpu'
    if isinstance(value, str):
        return value.strip().lower().split(':')[0] == 'cpu'
    if isinstance(value, (list, tuple)):
        return all(_names_host(item) for item in value)
    return False


class default_host_arithmetic:
    """Context manager (and decorator) of the default floating-point state on the calling thread; nested uses keep the
    state of the outermost one. ``pool``: whether the call runs work on the intra-op pool of PyTorch on the host (its
    tensor operations, the parallel loops of the compiled CPU paths), so that the threads of that pool get the default
    state too for the call (from the main thread, while no outer use set it): True, False or, for a decorated function,
    a rule of its arguments (``pool(*args, **kwargs)``, such as device_on_host). A call that does not use that pool
    leaves it alone: a look at its threads starts it, and a process whose pool runs cannot run parallel CPU work in a
    child made by fork."""

    def __init__(self, pool=False):
        self._rule = pool

    def __enter__(self):
        self._saved = None
        self._torch = False
        self._pool = None
        if not callable(self._rule) and bool(self._rule) and not getattr(_state, 'pool', False):
            # the threads of the intra-op pool of PyTorch keep the state they were made with: the default state on
            # them too for the call (saved and restored by the host extension). The calls that ask for it run their
            # own work on that pool (the entries mark them), so the look does not start a pool that the call would not
            # start. A pool whose threads were all in the default state needs no region again (two regions a call
            # otherwise); one where a thread flushes gets the default state for the call and its own back after it.
            import torch
            threads = torch.get_num_threads()
            if (threading.current_thread() is threading.main_thread() and threads > 1
                    and _verified_pool_threads[0] < threads):
                pool = _pool()
                if pool is not None:
                    if hasattr(pool, 'pool_arithmetic_is_default') and pool.pool_arithmetic_is_default():
                        _verified_pool_threads[0] = threads
                    else:
                        pool.enter_pool_arithmetic()
                        self._pool = pool
                        _state.pool = True
        if getattr(_state, 'depth', 0) > 0:
            _state.depth += 1
            return self
        if not flushes_subnormals():
            _state.depth = 1
            return self
        library = _fenv()
        saved = ctypes.create_string_buffer(512)            # (fenv_t: 28 bytes on x86-64, 280 on aarch64)
        if library is not None and library.fegetenv(saved) == 0 and library.fesetenv(library.default_env) == 0 \
                and not flushes_subnormals():
            self._saved = saved
        else:
            import torch
            torch.set_flush_denormal(False)
            self._torch = True
        _state.depth = 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _state.depth -= 1
        if self._pool is not None:
            self._pool.exit_pool_arithmetic()
            _state.pool = False
        if self._saved is not None:
            _fenv().fesetenv(self._saved)
        elif self._torch:
            import torch
            torch.set_flush_denormal(True)
        return False

    def __call__(self, function):
        rule = self._rule

        @functools.wraps(function)
        def call(*args, **kwargs):
            if callable(rule):
                try:
                    pool = bool(rule(*args, **kwargs))
                except Exception:               # noqa: BLE001 (the call raises its own error for its arguments)
                    pool = False
            else:
                pool = bool(rule)
            with default_host_arithmetic(pool):
                return function(*args, **kwargs)
        return call
