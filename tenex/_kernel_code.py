"""The code of the kernels of the compiled CUDA extensions of the package (tenex/csrc/kernel_code.h).

With lazy loading (CUDA_MODULE_LOADING=LAZY, the default of CUDA 12.2 on) the driver loads the code of a kernel at its
first launch, out of the free memory of the device, and a load that fails for lack of memory leaves that kernel
unusable for the process (cudaErrorUnknown at every later launch). So every extension loads the code of all its
registered modules on a device before its first launch there, and refuses with a typed refusal when the free memory
cannot hold it (kernel_code.h preload_module_code):
  - the extensions whose plans read the launch reserve in C++ (the native pipeline, pseudotime, the Gaussian TE and its
    surrogate test, POINT) do it in their first plan on the device;
  - the other extensions, whose plans live in Python (the TE kernels of the torch backend, binning, binarization, the
    surrogate tests of the torch backend, TRACE, network deconvolution), do it through guard_code: every function of the
    module first loads the code on the devices of its CUDA tensors.
With eager loading (CUDA_MODULE_LOADING=EAGER) the driver loads the code of an extension when the extension loads, into
every context that exists then: a load that fails there leaves the context unusable (every later call of the process
fails). check_eager_import refuses such an import with a typed refusal before it happens, when the free memory of a
device that has a context cannot hold the code of the extension for its architecture (read here from the fatbins of
the file, as the preload reads them)."""
import ctypes
import functools
import os
import struct
import threading

PAGE = 2 << 20
_lock = threading.Lock()
_window = threading.local()           # (open: the thread runs a call that begin_call_code opened)
_loaded = set()                 # (module name, device) whose code the guard has loaded
_modules = []                   # the extension modules with the code of a call (_tenex_call_code), in load order
_held = {}                      # device -> bytes of the library handles that the running call made (note_call_held)
# The images of the libraries that eager loading loaded on the devices of the process (kernel_code.h image_words): bit d
# of word 0 for cuBLAS with cuBLASLt, of word 1 for cuSOLVER, of word 2 for the modules that the first solver call of
# PyTorch loads beyond them. One set of words for the process, handed to every extension when it loads.
BLAS_IMAGE, SOLVER_IMAGE, TORCH_SOLVER_IMAGE = 0, 1, 2
TORCH_BLAS_MADE, TORCH_SOLVER_MADE = 3, 4      # (the handles of PyTorch made on the device)
# (words 5 to 68: the cuBLAS and cuSOLVER handles that live on each device as far as the package knows them,
# kernel_code.h live_library_handles)
LIVE_LIBRARY_HANDLES = 5
# (words 69 to 72: the modules of cuBLAS that eager loading loads only at the first product of a kind, beyond the image
# of the handle: blas_handle_room.h blas_eager_product_bytes, tenex._memory_plan.BLAS_PRODUCT_IMAGES)
BLAS_INT8_IMAGE, BLAS_FLOAT32_IMAGE, BLAS_FLOAT64_IMAGE, BLAS_FLOAT16_IMAGE = 69, 70, 71, 72
BLAS_PRODUCT_IMAGES = {'int8': BLAS_INT8_IMAGE, 'float32': BLAS_FLOAT32_IMAGE, 'float64': BLAS_FLOAT64_IMAGE,
                       'float16': BLAS_FLOAT16_IMAGE}
_IMAGE_WORDS = (ctypes.c_uint64 * (LIVE_LIBRARY_HANDLES + 64 + 4))()
# The code and the handles of the running call on each device (kernel_code.h call_code_words): one set of words for the
# process, handed to every extension when it loads, which every extension and the Python plans count on (through
# _tenex_add_call_code of an extension, an atomic count), so that every refusal states all of it.
# (word 64: the native id of the thread that opened the call in Python; words 65 to 320: the first uses that the call
# declared and has not reached, by use and device, kernel_code.h pending_first_use)
_CALL_WORDS = (ctypes.c_uint64 * 321)()
PENDING_CODE, PENDING_BLAS, PENDING_SOLVER, PENDING_STACK = 0, 1, 2, 3
_shared = []                    # an extension that holds the words of the process (for _tenex_add_call_code)
_eager = []


def _driver_started(cuda) -> bool:
    """Whether the CUDA driver of this process is initialized, without initializing it (cuCtxGetCurrent gives
    CUDA_ERROR_NOT_INITIALIZED, 3, before cuInit). A call on the CPU must leave it uninitialized, so that a process
    forked after it can use CUDA."""
    context = ctypes.c_void_p()
    return cuda.cuCtxGetCurrent(ctypes.byref(context)) != 3


def module_loading_eager():
    """Whether the driver loads the modules of this process eagerly (CUDA_MODULE_LOADING=EAGER): the loading mode that
    the driver reports (cuModuleGetLoadingMode, 1 for eager; kernel_code.h module_loading_eager), else the variable
    itself when the driver has no such query or no driver loads. Read once the driver is initialized: the mode is
    fixed when CUDA starts. Before that the variable decides the mode that CUDA will start with, and the driver is not
    initialized here (a call on the CPU reads no CUDA state)."""
    if not _eager:
        eager = None
        try:
            cuda = ctypes.CDLL("libcuda.so.1")
            if not _driver_started(cuda):
                return os.environ.get("CUDA_MODULE_LOADING", "").strip().upper() == "EAGER"
            mode = ctypes.c_int(0)
            if cuda.cuModuleGetLoadingMode(ctypes.byref(mode)) == 0:
                eager = mode.value == 1
        except (OSError, AttributeError):
            pass
        if eager is None:
            eager = os.environ.get("CUDA_MODULE_LOADING", "").strip().upper() == "EAGER"
        _eager.append(eager)
    return _eager[0]


def image_resident(image, device):
    """Whether eager loading has loaded the image ``image`` (BLAS_IMAGE, SOLVER_IMAGE, TORCH_SOLVER_IMAGE, or the
    modules of a kind of cuBLAS products BLAS_*_IMAGE) on CUDA device ``device`` as far as the package made sure of
    it."""
    return 0 <= int(device) < 64 and bool((_IMAGE_WORDS[image] >> int(device)) & 1)


def live_library_handles(device) -> int:
    """The cuBLAS and cuSOLVER handles that live on CUDA device ``device`` as far as the package knows them (kernel_code.h
    live_library_handles)."""
    return int(_IMAGE_WORDS[LIVE_LIBRARY_HANDLES + int(device)]) if 0 <= int(device) < 64 else 0


def add_live_library_handle(device) -> None:
    """Counts a handle made on CUDA device ``device`` that lives as long as the process (the handle of PyTorch)."""
    if 0 <= int(device) < 64:
        with _lock:
            _IMAGE_WORDS[LIVE_LIBRARY_HANDLES + int(device)] += 1


def mark_image_resident(image, device):
    """Notes that the image ``image`` is loaded on CUDA device ``device`` (after the call that loaded it)."""
    if 0 <= int(device) < 64:
        with _lock:
            _IMAGE_WORDS[image] |= 1 << int(device)


def _section(data, name):
    """The section `name` of the ELF image `data` (b'' when it has none)."""
    if data[:4] != b"\x7fELF" or data[4] != 2:
        return b""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shentsize < 64 or shnum == 0 or shstrndx >= shnum or shoff + shentsize * shnum > len(data):
        return b""
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names = headers[shstrndx]
    table = data[names[4]:names[4] + names[5]]
    for header in headers:
        end = table.find(b"\0", header[0])
        if table[header[0]:end] == name.encode():
            return data[header[4]:header[4] + header[5]]
    return b""


def cubin_bytes(data):
    """The sizes of the ELF cubins of the .nv_fatbin section of an extension file by architecture (75 for sm_75; a
    compressed cubin by its decompressed size), as kernel_code.h cubin_bytes_by_architecture reads them."""
    fatbin = _section(data, ".nv_fatbin")
    sizes, at = {}, 0
    while at + 16 <= len(fatbin):
        magic, _, header, length = struct.unpack_from("<IHHQ", fatbin, at)
        if magic != 0xBA55ED50:
            at += 8
            continue
        entry, end = at + header, min(len(fatbin), at + header + length)
        while entry + 64 <= end:
            kind, _, entry_header, payload = struct.unpack_from("<HHIQ", fatbin, entry)
            if entry_header == 0:
                break
            architecture, = struct.unpack_from("<I", fatbin, entry + 28)
            flags, = struct.unpack_from("<Q", fatbin, entry + 40)
            decompressed = struct.unpack_from("<Q", fatbin, entry + 56)[0] if entry_header >= 64 else 0
            zstd = fatbin[entry + entry_header:entry + entry_header + 4] == b"\x28\xb5\x2f\xfd"
            if kind == 2:
                compressed = zstd or bool(flags & 0x2000) or bool(flags & 0x8000)
                sizes[architecture] = sizes.get(architecture, 0) + (
                    decompressed if compressed and decompressed else payload)
            entry += entry_header + payload
        at = (at + header + length + 7) // 8 * 8
    return sizes


def _elf_sections(data):
    """(name, type, link, offset, size) of every section of the ELF image ``data`` (none when it is not one)."""
    if data[:4] != b"\x7fELF" or data[4] != 2:
        return []
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shentsize < 64 or shnum == 0 or shstrndx >= shnum or shoff + shentsize * shnum > len(data):
        return []
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names = headers[shstrndx]
    table = data[names[4]:names[4] + names[5]]
    found = []
    for header in headers:
        end = table.find(b"\0", header[0])
        found.append((table[header[0]:end].decode(errors="replace"), header[1], header[6], header[4], header[5]))
    return found


def cubin_frames(cubin):
    """{kernel: frame} of one cubin, from the EIATTR_FRAME_SIZE (0x11) attributes of its .nv.info section, as
    tenex/csrc/kernel_frames.h cubin_frames reads them: only the kernels (STO_CUDA_ENTRY, 0x10 in st_other) count, as
    the driver enumerates the functions of a module."""
    sections = _elf_sections(cubin)
    info = next((x for x in sections if x[0] == ".nv.info"), None)
    symtab = next((x for x in sections if x[1] == 2), None)
    if info is None or symtab is None or symtab[2] >= len(sections):
        return {}
    strtab = sections[symtab[2]]
    strings = cubin[strtab[3]:strtab[3] + strtab[4]]
    symbols = []
    for at in range(symtab[3], symtab[3] + symtab[4] - 23, 24):
        name_at, _, other = struct.unpack_from("<IBB", cubin, at)
        symbols.append((strings[name_at:strings.find(b"\0", name_at)].decode(errors="replace"), other & 0x10))
    attributes = cubin[info[3]:info[3] + info[4]]
    frames, at = {}, 0
    while at + 2 <= len(attributes):
        form, attribute = attributes[at], attributes[at + 1]
        if form == 1:
            at += 2
            continue
        if form in (2, 3):
            at += 4
            continue
        if form != 4 or at + 4 > len(attributes):
            break
        size, = struct.unpack_from("<H", attributes, at + 2)
        if attribute == 0x11 and size >= 8:
            symbol, frame = struct.unpack_from("<II", attributes, at + 4)
            if symbol < len(symbols) and symbols[symbol][1]:
                frames[symbols[symbol][0]] = max(frames.get(symbols[symbol][0], 0), frame)
        at += 4 + size
    return frames


def _zstd():
    if not _zstd_library:
        try:
            _zstd_library.append(ctypes.CDLL("libzstd.so.1"))
        except OSError:
            _zstd_library.append(None)
    return _zstd_library[0]


_zstd_library = []


def fatbin_frames(data, architecture):
    """{function: frame} of the cubins of ``architecture`` in the .nv_fatbin section of an extension file (compressed
    cubins through the zstd library of the system, as kernel_frames.h reads them; left out without it)."""
    fatbin = _section(data, ".nv_fatbin")
    frames, at = {}, 0
    while at + 16 <= len(fatbin):
        magic, _, header, length = struct.unpack_from("<IHHQ", fatbin, at)
        if magic != 0xBA55ED50:
            at += 8
            continue
        entry, end = at + header, min(len(fatbin), at + header + length)
        while entry + 64 <= end:
            kind, _, entry_header, payload = struct.unpack_from("<HHIQ", fatbin, entry)
            if entry_header == 0:
                break
            arch, = struct.unpack_from("<I", fatbin, entry + 28)
            body = fatbin[entry + entry_header:entry + entry_header + payload]
            if kind == 2 and arch == architecture:
                cubin = None
                if body[:4] == b"\x7fELF":
                    cubin = body
                elif body[:4] == b"\x28\xb5\x2f\xfd" and _zstd() is not None and entry_header >= 64:
                    zstd = _zstd()
                    zstd.ZSTD_findFrameCompressedSize.restype = ctypes.c_size_t
                    zstd.ZSTD_decompress.restype = ctypes.c_size_t
                    zstd.ZSTD_isError.restype = ctypes.c_uint
                    size, = struct.unpack_from("<Q", fatbin, entry + 56)
                    frame = zstd.ZSTD_findFrameCompressedSize(body, ctypes.c_size_t(len(body)))
                    out = ctypes.create_string_buffer(size)
                    made = zstd.ZSTD_decompress(out, ctypes.c_size_t(size), body, ctypes.c_size_t(frame))
                    if not zstd.ZSTD_isError(frame) and not zstd.ZSTD_isError(made):
                        cubin = out.raw[:made]
                if cubin is not None:
                    for name, value in cubin_frames(cubin).items():
                        frames[name] = max(frames.get(name, 0), value)
            entry += entry_header + payload
        at = (at + header + length + 7) // 8 * 8
    return frames


# The kernels of the stack groups (tenex/csrc/kernel_stack_stage.h, TENEX_KERNEL_STACK_GROUP), by a part of their
# names: a stage counts the stack of the kernels of the groups that it launches beside the kernels of no group.
STACK_GROUP_KERNELS = {
    "knn": ("knn_fullscan_kernel", "knn_rescore_kernel", "sk_merge_sort_kernel"),
    "numpy_sum": ("npy_combine_kernel",),
    "curve_projection": ("project_kernel",),
    "slingshot_geometry": ("pair_distance_kernel",),
    "kmeans": ("native_kmeans_kernel",),
}


def _stack_limit():
    """The stack limit of the current device (cudaLimitStackSize of the runtime in this process; 1024, the default of
    a context, when it cannot be read)."""
    import os
    with open("/proc/self/maps") as maps:
        paths = [line.split()[-1] for line in maps]
    for path in paths:
        if os.path.basename(path).startswith("libcudart.so"):
            try:
                value = ctypes.c_size_t(0)
                if ctypes.CDLL(path).cudaDeviceGetLimit(ctypes.byref(value), 0) == 0:
                    return int(value.value)
            except OSError:
                pass
            break
    return 1024


def stack_need(name, device, groups=()):
    """The stack that the kernels of the extension ``name`` that a stage launches still reserve on CUDA device
    ``device``: the largest frame of its kernels of no group and of the kernels of ``groups`` (STACK_GROUP_KERNELS),
    read from the cubins of its file (fatbin_frames), beyond the stack limit, x the resident threads of the device, in
    whole pages and two pages more (tenex/csrc/kernel_stack.h stack_growth_bytes); 0 when the limit holds it."""
    import importlib.util
    import torch
    spec = importlib.util.find_spec("tenex._ext." + name)
    if spec is None or not spec.origin:
        return 0
    properties = torch.cuda.get_device_properties(int(device))
    with open(spec.origin, "rb") as handle:
        frames = fatbin_frames(handle.read(), properties.major * 10 + properties.minor)
    parts = [part for group in STACK_GROUP_KERNELS.values() for part in group]
    chosen = [part for group in groups for part in STACK_GROUP_KERNELS[group]]
    frame = 0
    for function, value in frames.items():
        grouped = any(part in function for part in parts)
        if not grouped or any(part in function for part in chosen):
            frame = max(frame, value)
    # (a device without a context has the limit of a new context, 1024: reading it there would make a context before
    # the call has checked its arguments, on a GPU that a refused call must leave untouched)
    if torch._C._cuda_hasPrimaryContext(int(device)):
        with torch.cuda.device(int(device)):
            limit = _stack_limit()
    else:
        limit = 1024
    rounded = (frame + 15) // 16 * 16
    if rounded <= limit:
        return 0
    growth = (rounded - limit) * properties.multi_processor_count * properties.max_threads_per_multi_processor
    return (growth + PAGE - 1) // PAGE * PAGE + 2 * PAGE


def code_need(sizes, architecture):
    """What a load of the code asks for: the code of the architecture (the largest set of any architecture when the
    file has none for it) in whole pages of 2 MiB, and two pages more (kernel_code.h preload_need)."""
    code = sizes.get(architecture, max(sizes.values(), default=0))
    return (code + PAGE - 1) // PAGE * PAGE + 2 * PAGE


def _active_devices():
    """(device, architecture, free bytes) of every CUDA device whose primary context is active, through the driver (no
    context is made); empty without a driver."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return []
    count = ctypes.c_int()
    # (no context is active before the driver is initialized, and initializing it here would leave CUDA unusable in a
    # process forked after a call on the CPU)
    try:
        if not _driver_started(cuda) or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return []
    except AttributeError:
        return []
    found = []
    for device in range(count.value):
        flags, active = ctypes.c_uint(), ctypes.c_int()
        if cuda.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active)) != 0 or not active.value:
            continue
        major, minor = ctypes.c_int(), ctypes.c_int()
        cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device)      # (compute capability major)
        cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)      # (and minor)
        context = ctypes.c_void_p()
        if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device) != 0:
            continue
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        try:
            if cuda.cuCtxPushCurrent_v2(context) == 0:
                try:
                    if cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0:
                        found.append((device, major.value * 10 + minor.value, free.value))
                finally:
                    cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
        finally:
            cuda.cuDevicePrimaryCtxRelease_v2(device)
    return found


def check_eager_import(name, path, data):
    """Refuses (tenex._memory_plan.MemoryRefusal) the import of an extension under CUDA_MODULE_LOADING=EAGER when the
    free memory of a device that has a context cannot hold the code of the extension for its architecture: the driver
    would load it there at the import, and a failed load leaves the context unusable. Nothing to check under lazy
    loading (the preload of the extension refuses before its first launch) or without a context."""
    if not module_loading_eager():
        return
    sizes = cubin_bytes(data)
    if not sizes:
        return
    found = _active_devices()
    for device, architecture, free in found:
        need = code_need(sizes, architecture)
        # (the code of this extension: stated here, or loaded now, no longer to come)
        take_pending(PENDING_CODE, device, need - 2 * PAGE)
        if free < need:
            from tenex._memory_plan import MemoryRefusal
            from tenex._memory_plan import memory_refusal
            code = sizes.get(architecture, max(sizes.values()))
            raise MemoryRefusal(memory_refusal(
                f"the code of the kernels of the extension {name}", need, free, device,
                detail=(f" ({code:,} bytes of code for sm_{architecture}, which CUDA_MODULE_LOADING=EAGER loads when "
                        f"the extension loads, with two pages beside it)")))
    # (the code that the import loads now counts for the running call, as memory that it holds: a fresh process loads it
    # again; kernel_code.h counts nothing for it under eager loading)
    for device, architecture, free in found:
        note_call_held(device, code_need(sizes, architecture) - 2 * PAGE)


def _cuda_devices(values, found):
    import torch
    for value in values:
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                found.add(value.device.index)
        elif isinstance(value, (list, tuple)):
            _cuda_devices(value, found)


def guard_code(module):
    """Wraps every function of an extension whose plans live in Python, so that it loads the code of the kernels of the
    extension on the devices of its CUDA tensors first (_tenex_preload_code, once for each device), which refuses typed
    before anything launches when the free memory cannot hold it. A function without a CUDA tensor names no device:
    its caller preloads the device it chooses (tenex.inference.point before the engines of a device). Returns the
    module."""
    preload = getattr(module, "_tenex_preload_code", None)
    if preload is None or getattr(module, "_tenex_code_guarded", False):
        return module
    name = module.__name__

    def wrap(function):
        @functools.wraps(function)
        def guarded(*args, **kwargs):
            devices = set()
            _cuda_devices(args, devices)
            _cuda_devices(kwargs.values(), devices)
            for device in devices:
                if (name, device) not in _loaded:
                    preload(int(device))
                    with _lock:
                        _loaded.add((name, device))
            return function(*args, **kwargs)
        return guarded

    for attribute in dir(module):
        if attribute.startswith("_") or attribute in ("kernel_code_size", "kernel_code_need"):
            continue
        value = getattr(module, attribute)
        if callable(value) and not isinstance(value, type) and type(value).__name__ == "builtin_function_or_method":
            setattr(module, attribute, wrap(value))
    module._tenex_code_guarded = True
    return module


def begin_call_code():
    """Begins the code of a call of the calling thread on every extension (kernel_code.h begin_call_code): the code that
    the call loads counts, until end_call_code, as memory that it holds in its refusals (call_code_bytes), also over the
    attempts of its retries. retry_out_of_memory runs it around a stage that does not run inside another."""
    _held.clear()
    for module in list(_modules):
        module._tenex_begin_call_code()
    # (the words of the process also before any extension holds them: the count and the first uses of an earlier call
    # never carry over)
    ctypes.memset(ctypes.addressof(_CALL_WORDS), 0, ctypes.sizeof(_CALL_WORDS))
    _CALL_WORDS[64] = threading.get_native_id()
    _window.open = True


def end_call_code():
    """Ends the code of the call of the calling thread on every extension."""
    _held.clear()
    for module in list(_modules):
        module._tenex_end_call_code()
    ctypes.memset(ctypes.addressof(_CALL_WORDS), 0, ctypes.sizeof(_CALL_WORDS))
    _window.open = False


def call_open():
    """Whether the calling thread runs a call that begin_call_code opened."""
    return bool(getattr(_window, "open", False))


def call_code_window(function):
    """``function`` (an entry of an extension called from Python, which may load the extension) with the code of a call
    begun around it when the thread runs no call yet (begin_call_code, end_call_code): the code that its import loads
    under eager loading and the handles that it makes count for the call in its refusals."""
    @functools.wraps(function)
    def windowed(*args, **kwargs):
        if getattr(_window, "open", False):
            return function(*args, **kwargs)
        begin_call_code()
        try:
            return function(*args, **kwargs)
        finally:
            end_call_code()
    return windowed


def note_call_held(device, size):
    """Counts ``size`` bytes of a library handle that the running call made on CUDA device ``device`` outside the
    allocator of PyTorch (its first cuBLAS call on a thread), or of code that it loaded, as memory that the call holds
    (call_code_bytes; on the words of the process once an extension holds them, so that its refusals state it too)."""
    with _lock:
        if _shared:
            _shared[0]._tenex_add_call_code(int(device), int(size))
        else:
            _held[int(device)] = _held.get(int(device), 0) + int(size)


def call_code_bytes(device):
    """The code of the kernels that the running call loaded on CUDA device ``device`` (an index), over every extension,
    in whole pages, and the library handles that it made there: a refusal of the call states them in its need and in
    its room, as memory that the call holds (a fresh process makes them again)."""
    if _shared:
        return int(_CALL_WORDS[int(device)]) if 0 <= int(device) < 64 else 0
    return (sum(int(module._tenex_call_code(int(device))) for module in list(_modules)) +
            int(_held.get(int(device), 0)))


def pending_first_use(device):
    """The first uses that the running call declared on CUDA device ``device`` and has not reached yet
    (declare_first_use): a refusal of the call states them in its need, as memory that the call takes later."""
    if not 0 <= int(device) < 64:
        return 0
    return sum(int(_CALL_WORDS[65 + 64 * use + int(device)])
               for use in (PENDING_CODE, PENDING_BLAS, PENDING_SOLVER, PENDING_STACK))


def take_pending(use, device, size):
    """Takes ``size`` bytes off the declared first use ``use`` on CUDA device ``device`` (at most what is pending)."""
    if not 0 <= int(device) < 64 or int(size) <= 0:
        return
    with _lock:
        if _shared:
            _shared[0]._tenex_take_pending(int(use), int(device), int(size))
        else:
            word = 65 + 64 * int(use) + int(device)
            _CALL_WORDS[word] = max(0, int(_CALL_WORDS[word]) - int(size))


def clear_pending(use, device):
    """Takes the declared first use ``use`` on CUDA device ``device`` off whole (the call reached it)."""
    if 0 <= int(device) < 64:
        take_pending(use, device, int(_CALL_WORDS[65 + 64 * int(use) + int(device)]))


def _extension_code(name, device, architecture):
    """The code of the extension ``name`` that a call still loads on CUDA device ``device`` (in whole pages): none once
    its code is loaded there (or, under eager loading, once it is imported), else the code of its file for the
    architecture."""
    import importlib.util
    import sys
    full = "tenex._ext." + name
    module = sys.modules.get(full)
    if module is not None:
        if module_loading_eager() or (full, device) in _loaded:
            return 0
        need = getattr(module, "kernel_code_need", None)
        if need is not None:
            try:
                return int(need(int(device)))
            except Exception:           # noqa: BLE001 (a module without a context yet: its file)
                pass
    spec = importlib.util.find_spec(full)
    if spec is None or not spec.origin:
        return 0
    with open(spec.origin, "rb") as handle:
        sizes = cubin_bytes(handle.read())
    return code_need(sizes, architecture) - 2 * PAGE if sizes else 0


def declare_first_use(devices, extensions=(), blas=None, solver=None, stack=None, merge=False, blas_products=None):
    """Declares, at the start of a call (begin_call_code), the first uses that it will reach on each CUDA device of
    ``devices``: the code of ``extensions`` (names of tenex._ext) that is not loaded yet, its first cuBLAS use (``blas``
    'torch' for the handle of PyTorch with its workspace, 'own' for a handle of the package) and its first cuSOLVER use
    (``solver`` 'torch' or 'own'), with the images that eager loading loads with them while they are not loaded
    (tenex._memory_plan.library_first_use_bytes), and with ``stack`` (an extension name and the stack groups that its
    stages launch) the stack that their kernels reserve (stack_need). Every refusal of the call states them in its
    need until the call reaches them, so that a call refused before it reaches them states the need of the whole
    call. A call declares only the uses that its arguments reach. ``merge``: keep what the call declared already, the
    larger of the two for each use (an entry inside the call of a public entry). ``blas_products``: the kinds of the
    products of the first cuBLAS use (tenex._memory_plan.library_first_use_bytes), by default those of ``blas``."""
    import torch
    from tenex._memory_plan import library_first_use_bytes
    for device in devices:
        index = device if isinstance(device, int) else torch.device(device).index
        index = torch.cuda.current_device() if index is None else int(index)
        major, minor = torch.cuda.get_device_capability(index)
        code = sum(_extension_code(name, index, major * 10 + minor) for name in extensions)
        blas_bytes, solver_bytes = library_first_use_bytes(index, blas, solver, blas_products)
        stack_bytes = stack_need(stack[0], index, stack[1]) if stack is not None else 0
        for use, size in ((PENDING_CODE, code), (PENDING_BLAS, blas_bytes), (PENDING_SOLVER, solver_bytes),
                          (PENDING_STACK, stack_bytes)):
            if merge:
                size = max(0, int(size) - int(_CALL_WORDS[65 + 64 * use + index]))
            else:
                clear_pending(use, index)
            if size > 0:
                with _lock:
                    if _shared:
                        _shared[0]._tenex_add_pending(int(use), index, int(size))
                    else:
                        _CALL_WORDS[65 + 64 * use + index] += int(size)


def _preload_lease_allows(device):
    """Whether the opportunistic preload of try_preload may run on CUDA device ``device`` now: the lease of the calling
    thread holds it, or the thread holds no lease and no call of the process holds the device (the device leases,
    tenex._device_calls; without the lease extension loaded no call holds a GPU)."""
    from tenex._device_calls import _loaded_module
    leases = _loaded_module()
    if leases is None:
        return True
    if leases.device_lease_current():
        return int(device) in leases.device_lease_devices()
    return int(device) not in leases.device_lease_stats()["held"]


def try_preload(module):
    """Loads the code of the kernels of ``module`` on the current CUDA device when its free memory holds it and the
    current device has a CUDA context (kernel_code.h try_preload_module_code; nothing else), so that the plans of the call that
    loads the module see the code in place: the code then counts for the call (call_code_bytes)."""
    attempt = getattr(module, "_tenex_try_preload_code", None)
    if attempt is None:
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return
    device = torch.cuda.current_device()
    if (module.__name__, device) in _loaded:
        return
    # (only where the current device has a context already: a module is loaded at the first call that needs it, which
    # may run on another device, and a preload on the current device would make a context on a GPU that the call does
    # not use)
    if not torch._C._cuda_hasPrimaryContext(int(device)):
        return
    # (only on a GPU that the calling thread holds, or that no call of the process holds: the preload loads code on the
    # device, which another call there plans around, and it never waits for a GPU, since a loader may hold its lock
    # here; tenex._device_calls)
    if not _preload_lease_allows(int(device)):
        return
    if attempt(int(device)):
        with _lock:
            _loaded.add((module.__name__, device))


def register_code_refusal(module):
    """The refusal of the preload (MemoryRefusalError of the extension) as a refusal for device memory, which a retry
    gives to the caller at once: no share of a plan changes the code of the kernels (an extension that registers the
    type itself, whose plans follow the share, keeps that)."""
    if hasattr(module, "_tenex_call_code"):
        with _lock:
            if module not in _modules:
                _modules.append(module)
    # (the images of the libraries and the code of the call: one set of words for the process)
    words = getattr(module, "_tenex_set_image_words", None)
    if words is not None:
        words(ctypes.addressof(_IMAGE_WORDS))
    call_words = getattr(module, "_tenex_set_call_words", None)
    if call_words is not None:
        call_words(ctypes.addressof(_CALL_WORDS))
        with _lock:
            if not _shared:
                _shared.append(module)
                # (what the Python plans counted before an extension held the words)
                for device, size in list(_held.items()):
                    module._tenex_add_call_code(int(device), int(size))
                _held.clear()
    cls = getattr(module, "MemoryRefusalError", None)
    if cls is None or not hasattr(module, "_tenex_preload_code"):
        return
    from tenex import _memory_plan
    if cls not in _memory_plan._REFUSAL_TYPES:
        _memory_plan.register_refusal_type(cls, follows_share=False)
