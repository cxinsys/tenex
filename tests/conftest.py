import contextlib
import re
import sys
import pytest
import torch
from pathlib import Path
import importlib.metadata

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from tenex import _hooks

# (the plans inside tenex._memory_plan.frozen_free_blocks check that nothing allocates or frees on their devices there;
# a child process of a test gets it with the other hooks through _hooks.snapshot() and _hooks.apply())
_hooks.apply({"check_frozen_blocks": "1"})

# setup.py exists only in a source checkout, not next to an installed wheel.
SOURCE_TREE = (Path(__file__).resolve().parents[1] / "setup.py").is_file()


# An allocation counter for LD_PRELOAD: it records the device bytes that the native extension (callers in a library
# whose name holds "native_pipeline") requests through cudaMalloc and cudaFree (current and peak), and the least free
# memory of the device (cudaMemGetInfo) after each such allocation, so that a test sees what cudaMalloc really took.
# tracker_reset() starts a measurement; tracker_peak(), tracker_current() and tracker_least_free() read it.
ALLOCATION_COUNTER_SOURCE = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef int cuda_status;
static cuda_status (*real_malloc)(void**, size_t);
static cuda_status (*real_free)(void*);
static cuda_status (*real_info)(size_t*, size_t*);
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
#define SLOTS (1 << 20)
static uintptr_t keys[SLOTS];
static size_t sizes[SLOTS];
static size_t current, peak, least_free = (size_t)-1;
static int native_caller(void* address) {
    Dl_info info;
    return dladdr(address, &info) && info.dli_fname && strstr(info.dli_fname, "native_pipeline") != NULL;
}
static size_t slot(uintptr_t key) { return (size_t)((key >> 8) * 11400714819323198485ull) & (SLOTS - 1); }
cuda_status cudaMalloc(void** pointer, size_t bytes) {
    if (!real_malloc) real_malloc = (cuda_status (*)(void**, size_t))dlsym(RTLD_NEXT, "cudaMalloc");
    void* caller = __builtin_return_address(0);
    cuda_status status = real_malloc(pointer, bytes);
    if (status == 0 && *pointer && native_caller(caller)) {
        size_t free_bytes = 0, total_bytes = 0;
        if (!real_info) real_info = (cuda_status (*)(size_t*, size_t*))dlsym(RTLD_NEXT, "cudaMemGetInfo");
        real_info(&free_bytes, &total_bytes);
        pthread_mutex_lock(&lock);
        if (free_bytes < least_free) least_free = free_bytes;
        size_t i = slot((uintptr_t)*pointer);
        while (keys[i] && keys[i] != (uintptr_t)*pointer) i = (i + 1) & (SLOTS - 1);
        keys[i] = (uintptr_t)*pointer;
        sizes[i] = bytes;
        current += bytes;
        if (current > peak) peak = current;
        pthread_mutex_unlock(&lock);
    }
    return status;
}
cuda_status cudaFree(void* pointer) {
    if (!real_free) real_free = (cuda_status (*)(void*))dlsym(RTLD_NEXT, "cudaFree");
    if (pointer) {
        pthread_mutex_lock(&lock);
        size_t i = slot((uintptr_t)pointer);
        while (keys[i] && keys[i] != (uintptr_t)pointer) i = (i + 1) & (SLOTS - 1);
        if (keys[i] == (uintptr_t)pointer && sizes[i] != 0) {
            current -= sizes[i];
            sizes[i] = 0;
        }
        pthread_mutex_unlock(&lock);
    }
    return real_free(pointer);
}
void tracker_reset(void) {
    pthread_mutex_lock(&lock);
    peak = current;
    least_free = (size_t)-1;
    pthread_mutex_unlock(&lock);
}
size_t tracker_peak(void) { return peak; }
size_t tracker_current(void) { return current; }
size_t tracker_least_free(void) { return least_free; }
'''


@pytest.fixture
def hooks():
    """Sets developer and test switches (tenex._hooks) for one test, as monkeypatch.setenv set the TENEX_* variables:
    ``hooks(native_plan_bytes=20 << 20, histogram_te=None)`` (None unsets one). Every value is restored after the
    test, in the reverse order of the calls."""
    with contextlib.ExitStack() as stack:
        yield lambda **values: stack.enter_context(_hooks.override(**values))


@pytest.fixture(scope="session")
def allocation_counter(tmp_path_factory):
    """The allocation counter (ALLOCATION_COUNTER_SOURCE) compiled for LD_PRELOAD; skips without a C compiler."""
    import shutil
    import subprocess
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("needs a C compiler for the allocation counter")
    folder = tmp_path_factory.mktemp("allocation_counter")
    source = folder / "allocation_counter.c"
    library = folder / "allocation_counter.so"
    source.write_text(ALLOCATION_COUNTER_SOURCE)
    subprocess.run([compiler, "-O2", "-shared", "-fPIC", str(source), "-o", str(library), "-ldl", "-lpthread"],
                   check=True)
    return library


@pytest.fixture(scope="session")
def reference_shrinkage_profile(request):
    """Path of the stored reference shrinkage profile of Slingshot
    (slingshot_shrinkage_profile_reference.npy in the folder of the option --reference-data).

    Tests that compare with the stored reference results pass it as shrinkage_profile.
    They are skipped when the reference data are not available.
    """
    directory = request.config.getoption("--reference-data")
    path = Path(directory) / "slingshot_shrinkage_profile_reference.npy" if directory else None
    if path is None or not path.is_file():
        pytest.skip("the stored reference shrinkage profile (--reference-data) is not available")
    return path


def pytest_addoption(parser):
    """Inputs of tests that are not in the repository (the tests run without them on inputs of their own or skip)."""
    parser.addoption("--monocle3-zebrafish", default=None,
                     help="folder with the zebrafish input of the Monocle 3 bench (test_monocle3_cuda.py)")
    parser.addoption("--monocle3-umap-reference", default=None,
                     help="folder of the R reference runs of the Monocle 3 UMAP step and cluster_cells (inputs/ and "
                          "r_out/; test_monocle3_umap_cells.py)")
    parser.addoption("--monocle3-preprocess-reference", default=None,
                     help="folder of the R reference runs of the Monocle 3 size factors and preprocess_cds (the ref/ "
                          "folder with one folder per case; test_monocle3_preprocess.py)")
    parser.addoption("--reference-openblas", default=None,
                     help="the libopenblasp-r0.3.34.so of the Slingshot reference (test_native_blas_parts.py)")
    parser.addoption("--reference-data", default=None,
                     help="folder of the stored Slingshot reference files (slingshot_api_reference/reference.json, "
                          "slingshot_curve_options_reference.json, slingshot_shrinkage_profile_reference.npy; "
                          "test_slingshot_reference_fixtures.py)")
    parser.addoption("--require-exclusive-gpu", action="store_true", default=False,
                     help="fail an exclusive_gpu test that finds another process on its GPU instead of skipping it "
                          "(release runs: a skip cannot hide a regression)")


def _children_import_the_session_tenex():
    """Every child Python process of a test imports the tenex of the test session (an editable or in-place build, or
    the installed wheel), also when the tests run from a source checkout: the folder of that tenex and the folder of
    the tests go first on PYTHONPATH, and the child puts no working or script folder on its import path
    (PYTHONSAFEPATH), so that a checkout without built extensions in the working folder is not imported instead. Only
    the environment of this test process changes; the package reads neither variable."""
    import os
    import tenex
    root = str(Path(tenex.__file__).resolve().parents[1])
    rest = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item and item not in (root, _TESTS_DIR)]
    os.environ["PYTHONPATH"] = os.pathsep.join([root, _TESTS_DIR] + rest)
    os.environ["PYTHONSAFEPATH"] = "1"
    if sys.version_info < (3, 11):
        _children_start_in_the_tests_folder()


def _runs_this_python(args) -> bool:
    """Whether a command line starts the interpreter of the test session."""
    import os
    if isinstance(args, (str, bytes, os.PathLike)) or not args:
        return False
    try:
        return os.path.realpath(os.fspath(args[0])) == os.path.realpath(sys.executable)
    except TypeError:
        return False


def _children_start_in_the_tests_folder():
    """Python 3.10 does not read PYTHONSAFEPATH: a ``python -c`` child puts its working folder first on its import
    path, so a child started from the root of a checkout would import the tenex of the checkout. A child of a test that
    starts this interpreter without a working folder of its own (child_hooks or subprocess directly) therefore starts
    in the folder of the tests, which holds no tenex package."""
    import subprocess
    if getattr(subprocess.Popen.__init__, "_starts_in_tests", False):
        return
    original = subprocess.Popen.__init__

    def start(self, args, *rest, **kwargs):
        if not rest and kwargs.get("cwd") is None and _runs_this_python(args):
            kwargs["cwd"] = _TESTS_DIR
        original(self, args, *rest, **kwargs)

    start._starts_in_tests = True
    subprocess.Popen.__init__ = start


def pytest_configure(config):
    _children_import_the_session_tenex()
    import exclusive_gpu
    import suite_options
    exclusive_gpu.REQUIRE_EXCLUSIVE_GPU = bool(config.getoption("--require-exclusive-gpu"))
    suite_options.REFERENCE_DATA = config.getoption("--reference-data")
    config.addinivalue_line("markers", "cuda: requires CUDA GPU")
    config.addinivalue_line("markers", "source_tree: reads or compiles files of the source checkout")
    config.addinivalue_line("markers", "exclusive_gpu: needs the whole GPU: runs alone, after the parallel chunks")
    config.addinivalue_line("markers", "slow: takes minutes: not in the parallel chunks (-m 'not slow')")
    config.addinivalue_line("markers", "two_gpu: uses a second device or follows the number of visible devices: the "
                                       "two-GPU pass runs only these (-m two_gpu). A test that is skipped below two "
                                       "GPUs (skipif with the reason 'two GPUs' or 'two CUDA devices') gets it "
                                       "without the decorator")


# The reasons of the skips below two GPUs.
_TWO_DEVICES = re.compile(r"two (GPUs|CUDA devices)")

# The tests that compile a check program of tests/native with GCC-style options (c++ -std=c++17 -ffp-contract=off
# ...) or fork the process (None: every test of the file). Windows has neither, so they are skipped there.
_POSIX_TOOLCHAIN_TESTS = {
    "test_curve_allocation_failure.py": None,
    "test_curve_host_order.py": None,
    "test_end_cluster_partners.py": None,
    "test_host_pool_paths.py": None,
    "test_native_blas_parts.py": None,
    "test_portable_int128.py": None,
    "test_monocle3_release.py": {
        "test_holm_order_matches_the_stable_sort", "test_normal_tail_nan_results_match_the_reference",
        "test_annoy_index_of_the_cuda_path_is_that_of_the_library",
        "test_louvain_draws_do_not_depend_on_the_community_search", "test_louvain_draws_keep_their_size_limits",
        "test_a_state_position_gives_the_word_or_the_regeneration", "test_annoy_self_search_matches_get_nns_by_vector",
    },
    "test_multivariate_histogram_te.py": {
        "test_a_call_in_a_forked_child_runs_on_the_threads_of_the_child",
        "test_the_host_code_of_the_cuda_module_is_not_contracted",
    },
    "test_slingshot_device_geometry.py": {"test_shared_geometry_code_matches_host_modules"},
    "test_slingshot_device_pc1.py": {"test_shared_pc1_code_matches_host_modules"},
}


def _needs_posix_toolchain(item) -> bool:
    names = _POSIX_TOOLCHAIN_TESTS.get(Path(str(item.fspath)).name, ())
    return names is None or getattr(item, "originalname", item.name) in names


def pytest_collection_modifyitems(items):
    for item in items:
        if any(_TWO_DEVICES.search(str(mark.kwargs.get("reason", ""))) for mark in item.iter_markers("skipif")):
            item.add_marker(pytest.mark.two_gpu)
        if item.get_closest_marker("cuda"):
            item.add_marker(pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA not available"
            ))
        if item.get_closest_marker("source_tree"):
            item.add_marker(pytest.mark.skipif(
                not SOURCE_TREE,
                reason="needs the source checkout"
            ))
        if sys.platform == "win32" and _needs_posix_toolchain(item):
            item.add_marker(pytest.mark.skip(reason="compiles with GCC-style options or forks: not on Windows"))
