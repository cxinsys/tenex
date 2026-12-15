"""Scan of the native sources for the device leases (tests/test_concurrent_estimators.py and the merge checks): every
extension that works on a GPU (and every run-time copy of such a source in the Python modules) attaches to the lease
table and wraps its module functions (wrap_module), with the position of every device argument named in its table;
the native pipeline attaches too and takes DeviceCalls after every GIL release before any device work. Unknown
notations of a binding fail the scan.

A device argument is a parameter of a device type (c10::Device, at::Device, torch::Device, DeviceIndex, also inside
optional or vector) whatever its name, or a parameter of an integral, string or Python object type whose name has a
device word (device, gpu, ordinal, dev, also in names such as target_device or cudaDevice) and no word of a quantity
(n, count, bytes, size, ...). Tensor arguments are held by wrap_module at run time (also inside lists, tuples and
dicts); a parameter of a type that holds tensors in another way fails the scan, and so does a class bound by the
module whose objects a binding takes without a ``_tenex_device`` attribute."""
import ast
import re
from pathlib import Path

DEVICE_TYPES = re.compile(r"\b(?:c10|at|torch)::(?:Device|DeviceIndex)\b")
DEVICE_WORDS = {"device", "devices", "gpu", "gpus", "ordinal", "ordinals", "dev", "devs"}
QUANTITY_WORDS = {"n", "num", "count", "counts", "bytes", "size", "sizes", "memory", "limit", "limits", "free",
                  "total", "number", "capacity", "room"}
INTEGRAL = re.compile(r"(?:(?:unsigned|signed)\s+)?(?:int|long|long\s+long|short|char|size_t|ssize_t|ptrdiff_t|"
                      r"u?int\d+_t|py::int_|pybind11::int_)")
OBJECTS = re.compile(r"(?:py|pybind11)::(?:object|handle|int_|str)|std::string|std::string_view|const\s+char\s*\*")
# Bindings whose device argument only reads properties of the device (no work on it, no plan from its memory): a call
# of another thread on the GPU need not wait for them.
QUERIES = {
    "get_smem_optin": "the shared memory opt-in of the device (cudaDeviceGetAttribute)",
    "device_info": "the properties of the device",
    "crt_window_route": "the compute capability of the device",
    "state_check_bytes": "arithmetic of the sizes",
    "engine_bytes": "the shared memory per block of the device (cudaGetDeviceProperties)",
    # the share of the room of a device that the plans count on (tenex._memory_plan.set_plan_share): an atomic integer
    # of host state, no device work; a retry sets it for every device that its error names, also devices that its call
    # does not hold
    "set_plan_share": "an atomic share of the room of the device (host state; no device work)",
    "plan_share": "an atomic share of the room of the device (host state; no device work)",
    # the bindings of the cuSOLVER handle of PyTorch in network deconvolution: the count of the handle that the thread
    # made (host state; the architecture of the device read for its size)
    "note_torch_solver_handle": "a count of host state for the cuSOLVER handle of PyTorch (no device work)",
    # the helper bindings of kernel_code_bindings.h and kernel_stack_bindings.h that read host state or properties
    "kernel_code_size": "the code of the extension for the compute capability of the device (cudaDeviceGetAttribute)",
    "kernel_code_need": "what the preload would take: the code sizes of the file and whether it is loaded (host state)",
    "_tenex_call_code": "the code of the running call of the thread (host counters)",
    "_tenex_add_call_code": "a count on the host words of the running call (host state)",
    "_tenex_add_pending": "a count on the host words of the first uses of the running call (host state)",
    "_tenex_take_pending": "a count on the host words of the first uses of the running call (host state)",
    "_tenex_refusal_text": "the text of a refusal (host state)",
    "stack_stage_device_groups": "the groups of the stages of the process on the device (host registry, no CUDA call)",
    # an opportunistic preload that never waits for a GPU: tenex._kernel_code.try_preload runs it only on a GPU that
    # the calling thread holds or that no call of the process holds (a wait there could hold the lock of a loader)
    "_tenex_try_preload_code": "an opportunistic preload, only on a GPU that the thread holds or no call holds",
}

# The shared helpers that make bindings in the module init of an extension (their module variable is `module`):
# (the call in the module init, the header, the name of the helper).
HELPERS = (("tenex_code::define_code_bindings", "kernel_code_bindings.h", "define_code_bindings"),
           ("tenex_stack::define_stage_bindings", "kernel_stack_bindings.h", "define_stage_bindings"))


def _literal_end(text, index):
    """The index after the string or character literal that starts at ``index`` (also a raw string R"d(...)d"), or
    None when none starts there."""
    character = text[index]
    if character == "R" and text[index + 1:index + 2] == '"' and (index == 0 or not (text[index - 1].isalnum()
                                                                                   or text[index - 1] == "_")):
        opening = text.index("(", index + 2)
        delimiter = text[index + 2:opening]
        return text.index(")" + delimiter + '"', opening) + len(delimiter) + 2
    if character not in "\"'":
        return None
    end = index + 1
    while text[end] != character:
        end += 2 if text[end] == "\\" else 1
    return end + 1


_COMMENT_OR_LITERAL = re.compile(r'//[^\n]*|/\*.*?\*/|R"([^(\s]*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
                                 re.S)


def strip_comments(text):
    """``text`` without its // and /* */ comments (string and character literals kept; a comment becomes a space)."""
    return _COMMENT_OR_LITERAL.sub(lambda match: " " if match.group(0)[0] == "/" else match.group(0), text)


def _balanced(text, start, opening="(", closing=")"):
    """The text between the bracket at ``start`` and its partner, and the index after the partner."""
    assert text[start] == opening, text[start:start + 40]
    depth, index = 0, start
    while True:
        end = _literal_end(text, index)
        if end is not None:
            index = end
            continue
        character = text[index]
        if character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return text[start + 1:index], index + 1
        index += 1


def _split(arguments):
    """The top-level comma-separated parts of an argument list (brackets, braces, angle brackets of templates and
    literals respected)."""
    parts, depth, current, index = [], 0, "", 0
    while index < len(arguments):
        end = _literal_end(arguments, index)
        if end is not None:
            current += arguments[index:end]
            index = end
            continue
        character = arguments[index]
        if character in "([{<":
            depth += 1
        elif character in ")]}>":
            depth -= 1
        if character == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += character
        index += 1
    if current.strip():
        parts.append(current.strip())
    return parts


def _parameters(parameters):
    """The (type, name) of each parameter of a parameter list (comments left out; a default value is not part of the
    type)."""
    found = []
    for part in _split(strip_comments(parameters)):
        declaration = " ".join(_split_default(part).split())
        match = re.search(r"(\w+)\s*(\[\s*\])?$", declaration)
        if match is None:
            found.append((declaration, ""))
            continue
        found.append((declaration[:match.start()].strip(), match.group(1)))
    return found


def _split_default(part):
    """A parameter declaration without its default value (an = outside brackets)."""
    depth = 0
    for index, character in enumerate(part):
        if character in "([{<":
            depth += 1
        elif character in ")]}>":
            depth -= 1
        elif character == "=" and depth == 0:
            return part[:index]
    return part


def _parameter_names(parameters):
    return [name for _, name in _parameters(parameters)]


def _core_type(declared):
    """A parameter type without const, references, pointers, optional, vector and array around it."""
    text = re.sub(r"\bconst\b|\bvolatile\b|&|\*", " ", declared).strip()
    text = " ".join(text.split())
    match = re.fullmatch(r"(?:std|c10)::(?:optional|vector|array)\s*<(.*)>", text)
    if match:
        return _core_type(_split(match.group(1))[0])
    return text


def _words(name):
    return {word.lower() for word in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)}


def is_device_parameter(declared, name):
    """Whether a parameter is a device argument (see the module docstring)."""
    if DEVICE_TYPES.search(declared):
        return True
    words = _words(name)
    if not words & DEVICE_WORDS or words & QUANTITY_WORDS:
        return False
    core = _core_type(declared)
    return bool(INTEGRAL.fullmatch(core) or OBJECTS.fullmatch(core))


_TENSOR = r"(?:(?:at|torch)::)?Tensor"


def tensor_container_known(declared):
    """Whether wrap_module reads the tensors of a parameter of this type at run time: a tensor, or optional, vector,
    array, tuple, pair, map or TensorList of those (Python lists, tuples and dicts)."""
    text = " ".join(re.sub(r"\bconst\b|&", " ", declared).split())
    if re.fullmatch(_TENSOR, text) or re.fullmatch(r"(?:(?:at|torch|c10)::)?TensorList", text):
        return True
    match = re.fullmatch(r"(?:std::|c10::)?(optional|vector|array|tuple|pair|map|unordered_map|ArrayRef)\s*<(.*)>",
                         text)
    if match is None:
        return False
    arguments = _split(match.group(2))
    if match.group(1) in ("map", "unordered_map"):
        arguments = arguments[1:]
    if match.group(1) == "array":
        arguments = arguments[:1]
    return all(tensor_container_known(argument) if "Tensor" in argument else True for argument in arguments)


def _definitions(sources, name):
    """The parameter lists of the C++ functions ``name`` defined in ``sources`` (a function body follows)."""
    found = []
    pattern = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for text in sources:
        if name not in text:
            continue
        for match in pattern.finditer(text):
            begin = match.start()
            while text[begin - 2:begin] == "::":            # a qualified name: N::name
                begin -= 2
                while begin > 0 and (text[begin - 1].isalnum() or text[begin - 1] == "_"):
                    begin -= 1
            if begin > 0 and (text[begin - 1].isalnum() or text[begin - 1] in "_.:>"):
                continue                                    # a member call or part of another name
            start = match.end() - 1
            try:
                parameters, after = _balanced(text, start)
            except (ValueError, IndexError):
                continue
            tail = text[after:after + 200]
            if re.match(r"\s*(const\s*)?(noexcept\s*)?(->\s*[\w:<>,\s*&]+)?\{", tail):
                found.append(parameters)
    return found


def _target_parameters(target, sources):
    """The parameter lists of a binding target: &function, a lambda, or wrapper(&function)."""
    target = target.strip()
    if target.startswith("["):
        _, after = _balanced(target, 0, "[", "]")
        rest = target[after:].lstrip()
        if rest.startswith("{"):
            return [""]                                 # a lambda without a parameter list: no parameters
        if not rest.startswith("("):
            raise ValueError(f"unknown lambda notation: {target[:80]!r}")
        parameters, _ = _balanced(rest, 0)
        return [parameters]
    inner = re.fullmatch(r"&((?:\w+::)*\w+)", target)
    if inner is None:
        inner = re.search(r"\(\s*&((?:\w+::)*\w+)\s*\)\s*$", target)       # wrapper(&function)
    if inner is None:
        raise ValueError(f"unknown binding notation: {target[:80]!r}")
    name = inner.group(1).split("::")[-1]
    definitions = _definitions(sources, name)
    if not definitions:
        raise ValueError(f"no definition of {inner.group(1)}")
    return definitions


def module_bindings(source, csrc, text=None):
    """(module init text, module variable, the bindings [(name, target)], the wrap_module table, the bound classes) of
    one source (or of ``text``, a run-time copy)."""
    text = strip_comments(source.read_text() if text is None else text)
    init = re.search(r"PYBIND11_MODULE\(\s*\w+\s*,\s*(\w+)\s*\)\s*\{", text)
    if init is None:
        return None
    variable = init.group(1)
    body, _ = _balanced(text, init.end() - 1, "{", "}")
    bodies = [body]
    for called in re.findall(r"(\w+)\(\s*" + variable + r"\s*\)\s*;", body):     # register_*_bindings(m)
        for path in csrc.rglob("*.c*"):
            other = strip_comments(path.read_text(errors="replace"))
            definition = re.search(r"\b" + called + r"\s*\(\s*(?:pybind11|py)::module_?\s*&\s*(\w+)\s*\)\s*\{", other)
            if definition:
                inner, _ = _balanced(other, definition.end() - 1, "{", "}")
                bodies.append(inner.replace(definition.group(1) + ".def(", variable + ".def("))
    for call, header, helper in HELPERS:
        if re.search(re.escape(call) + r"\s*\(\s*" + variable + r"\s*,", body) is None:
            continue
        other = strip_comments((csrc / header).read_text())
        definition = re.search(r"\bvoid\s+" + helper + r"\s*\(\s*Module\s*&\s*module\b", other)
        if definition is None:
            raise ValueError(f"{header}: no definition of {helper}(Module& module, ...)")
        _, after = _balanced(other, other.index("(", definition.start()))
        if not other[after:].lstrip().startswith("{"):
            raise ValueError(f"{header}: no body of {helper}")
        inner, _ = _balanced(other, other.index("{", after), "{", "}")
        # (the launch reserve of define_stage_bindings is a function pointer of the caller: one device argument)
        inner = inner.replace('module.def("stage_launch_reserve", reserve,',
                              'module.def("stage_launch_reserve", [](int64_t device) {},')
        bodies.append(inner.replace("module.def(", variable + ".def("))
    bindings = []
    for part in bodies:
        for match in re.finditer(r"\b" + variable + r"\s*\.\s*def\s*\(", part):
            arguments, _ = _balanced(part, match.end() - 1)
            pieces = _split(arguments)
            name = re.fullmatch(r'"(\w+)"', pieces[0])
            if name is None:
                raise ValueError(f"{source.name}: unknown binding name {pieces[0][:60]!r}")
            bindings.append((name.group(1), pieces[1]))
        if re.search(r"\b" + variable + r"\s*\.\s*def_(static|property)\b", part):
            raise ValueError(f"{source.name}: a module-level def_* notation that the scan does not read")
    classes = {}
    for part in bodies:
        for match in re.finditer(r"(?:py|pybind11)::class_<\s*((?:\w+::)*\w+)", part):
            statement_end = part.find(";", match.end())
            statement = part[match.start():statement_end if statement_end >= 0 else len(part)]
            classes[match.group(1).split("::")[-1]] = '"_tenex_device"' in statement
    table = {}
    wrap = re.search(r"tenex_device_calls::wrap_module\(\s*" + variable + r"\s*(,|\))", body)
    if wrap:
        arguments, _ = _balanced(body, wrap.end() - 1 if wrap.group(1) == ")" else body.index("(", wrap.start()))
        for function, position in re.findall(r'\{\s*"(\w+)"\s*,\s*(-?\d+)\s*,\s*(?:"\w+"|nullptr)\s*\}',
                                             arguments):
            table[function] = int(position)
        # (the helper bindings that wrap_module holds when the table does not name them: helper_device_arguments)
        # (a folder without device_calls_api.h, such as the fake sources of the tests of the scan: no helpers)
        api_path = csrc / "device_calls_api.h"
        api = strip_comments(api_path.read_text()) if api_path.exists() else ""
        helpers = re.search(r"helper_device_arguments\(\)\s*\{", api)
        listing = _balanced(api, helpers.end() - 1, "{", "}")[0] if helpers else ""
        bound = {name for name, _ in bindings}
        for function, position in re.findall(r'\{\s*"(\w+)"\s*,\s*(-?\d+)\s*,\s*(?:"\w+"|nullptr)\s*\}',
                                             listing):
            if function in bound and function not in table:
                table[function] = int(position)
    return {"body": body, "variable": variable, "bindings": bindings, "table": table, "wraps": wrap is not None,
            "attaches": "tenex_device_calls::attach();" in body, "classes": classes}


def gpu_extension_sources(root):
    """The source with the module init of every CUDA extension of setup.py except the native pipeline."""
    setup = (root / "setup.py").read_text()
    csrc = root / "tenex" / "csrc"
    sources = set()
    for source in re.findall(r'ext\("\w+",\s*"([\w/.]+)"', setup):
        sources.add(csrc / source)
    for block in re.findall(r"CUDAExtension\((.*?)\n\s*\)", setup, re.S):
        if "native_pipeline" in block:
            continue
        for listed in re.findall(r'"tenex/csrc/([\w/.]+)"', block):
            sources.add(csrc / listed)
        if "pt_sources" in block:
            start = setup.index("pt_sources = [")
            listing, _ = _balanced(setup, setup.index("[", start), "[", "]")
            sources.update(csrc / s for s in re.findall(r'"tenex/csrc/([\w/.]+)"', listing))
    return sorted(source for source in sources if source.exists() and "PYBIND11_MODULE(" in source.read_text())


def run_time_copies(package):
    """The run-time copies of native sources in the Python modules of ``package``: [(label, text)] for every string
    constant with a module init (TENEX_KERNEL_JIT builds them)."""
    copies = []
    for path in sorted(Path(package).rglob("*.py")):
        text = path.read_text(errors="replace")
        if "PYBIND11_MODULE(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and \
                    isinstance(node.value.value, str) and "PYBIND11_MODULE(" in node.value.value:
                names = [getattr(target, "id", "?") for target in node.targets]
                copies.append((f"{path.name}:{names[0]}", node.value.value))
    return copies


def check(root):
    """The problems of the device leases of the native sources under ``root`` (an empty list when there are none)."""
    root = Path(root)
    csrc = root / "tenex" / "csrc"
    all_sources = [strip_comments(path.read_text(errors="replace")) for path in csrc.rglob("*")
                   if path.suffix in (".h", ".cuh", ".cu", ".cpp")]
    problems = []
    extensions = gpu_extension_sources(root)
    if len(extensions) < 14:
        problems.append(f"only {len(extensions)} GPU extensions found in setup.py")
    for source in extensions:
        problems += module_problems(source, csrc, all_sources)
    copies = run_time_copies(root / "tenex")
    if len(copies) < 4:
        problems.append(f"only {len(copies)} run-time copies of native sources found in the Python modules")
    for label, text in copies:
        problems += module_problems(Path(label), csrc, all_sources + [strip_comments(text)], text=text)
    problems += pipeline_problems(csrc)
    return problems


def module_problems(source, csrc, all_sources, text=None):
    """The problems of the module init of one GPU extension (``text``: a run-time copy named by ``source``);
    ``all_sources`` are the texts that define the functions of the bindings (strip_comments of the sources)."""
    problems = []
    found = module_bindings(source, csrc, text)
    if found is None:
        return [f"{source.name}: no module init"]
    if not found["attaches"]:
        problems.append(f"{source.name}: the module init does not attach to the device leases")
    if not found["wraps"]:
        problems.append(f"{source.name}: the module init does not wrap its functions (wrap_module)")
    else:
        last_def = max((m.start() for m in re.finditer(r"\b" + found["variable"] + r"\s*\.\s*def\s*\(",
                                                        found["body"])), default=-1)
        if found["body"].index("tenex_device_calls::wrap_module(") < last_def:
            problems.append(f"{source.name}: wrap_module runs before the last binding is made")
    for name, target in found["bindings"]:
        try:
            parameter_lists = _target_parameters(target, all_sources)
        except ValueError as error:
            problems.append(f"{source.name}: {name}: {error}")
            continue
        positions = set()
        for parameters in parameter_lists:
            for index, (declared, parameter) in enumerate(_parameters(parameters)):
                if is_device_parameter(declared, parameter):
                    positions.add(index)
                elif "Tensor" in declared and not tensor_container_known(declared):
                    problems.append(f"{source.name}: {name}: the argument {index} ({declared}) holds tensors in a "
                                    "type that wrap_module does not read")
                for bound, has_device in found["classes"].items():
                    if not has_device and re.search(r"\b" + bound + r"\b", declared):
                        problems.append(f"{source.name}: {name}: the argument {index} is an object of the bound "
                                        f"class {bound}, which has no _tenex_device attribute")
        if positions and name in QUERIES:
            continue
        for position in positions:
            if found["table"].get(name) != position:
                problems.append(f"{source.name}: {name}: the device index argument {position} is not in the "
                                f"wrap_module table (got {found['table'].get(name)})")
    for name in found["table"]:
        if name not in {binding for binding, _ in found["bindings"]}:
            problems.append(f"{source.name}: the wrap_module table names {name}, which is not a binding")
    return problems


# Device work in a statement of the native pipeline: a call of a function of tenex_native or of CUDA, a kernel launch,
# a PyTorch operation, or a method of a tensor that runs on its device.
DEVICE_WORK = re.compile(r"tenex_native::[a-z]\w*\s*\(|\bcuda[A-Z]\w*\s*\(|<<<|\b(?:at|torch)::[a-z]\w*\s*\(|"
                         r"\.\s*(?:to|cuda|copy_|zero_|fill_|contiguous|sum|item|clone|index_select|narrow)\s*\(")
# Host work that the native pipeline does after a GIL release without a lease (the upload rings of the process).
HOST_ONLY = re.compile(r"tenex_native::release_upload_rings\s*\(")


def release_problems(name, text):
    """The GIL releases of one source of the native pipeline that are not followed by DeviceCalls, in the same block,
    before any device work."""
    problems = []
    for match in re.finditer(r"gil_scoped_release\s+\w+\s*;", text):
        number = text.count("\n", 0, match.start()) + 1
        depth, index = 0, match.end()
        while index < len(text):            # the end of the block of the release
            end = _literal_end(text, index)
            if end is not None:
                index = end
                continue
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                if depth == 0:
                    break
                depth -= 1
            index += 1
        block = text[match.end():index]
        verdict = "a GIL release without DeviceCalls"
        for statement in _statements(block):
            if "DeviceCalls" in statement:
                verdict = None
                break
            if HOST_ONLY.search(statement):
                verdict = None
                break
            if DEVICE_WORK.search(statement):
                verdict = "device work after a GIL release before DeviceCalls"
                break
        if verdict:
            problems.append(f"{name}:{number}: {verdict}")
    return problems


def _statements(block):
    """The top-level statements of a block (split at ; and at braces outside brackets)."""
    statements, current, depth, index = [], "", 0, 0
    while index < len(block):
        end = _literal_end(block, index)
        if end is not None:
            current += block[index:end]
            index = end
            continue
        character = block[index]
        current += character
        if character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif character in ";{}" and depth == 0:
            statements.append(current.strip())
            current = ""
        index += 1
    if current.strip():
        statements.append(current.strip())
    return statements


def pipeline_problems(csrc):
    """The native pipeline: it attaches to the lease table, and takes DeviceCalls after every GIL release before any
    device work."""
    problems = []
    init = strip_comments((csrc / "native_pipeline.cpp").read_text())
    body_start = init.find("PYBIND11_MODULE(")
    if body_start < 0 or "tenex_device_calls::attach();" not in init[body_start:]:
        problems.append("native_pipeline.cpp: the module init does not attach to the device leases")
    for name in ("native_pipeline.cpp", "network_workflow.cpp"):
        problems += release_problems(name, strip_comments((csrc / name).read_text()))
    return problems
