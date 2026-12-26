"""The partners of the end clusters of Slingshot against searches over all assignments.

The compiled check (tests/native/end_cluster_partners_test.cpp) compares the partners that the
end-cluster constraint of tenex/csrc/slingshot_geometry/cluster_graph.h selects with searches over
all assignments on random cases, status and constrained matrix bit for bit. It compiles the
sources of the installed package (tenex/csrc ships with it)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

tenex = pytest.importorskip("tenex")
ROOT = Path(__file__).resolve().parents[1]
CSRC = Path(tenex.__file__).resolve().parent / "csrc"


def test_selected_partners_equal_those_of_the_search(tmp_path):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    sources = [ROOT / "tests" / "native" / "end_cluster_partners_test.cpp"]
    target = tmp_path / "end_cluster_partners_test"
    environment = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run(
        [compiler, "-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
         "-I", str(CSRC), *map(str, sources), "-o", str(target)],
        env=environment, capture_output=True, text=True, timeout=900,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "200000", "918273645"], capture_output=True, text=True,
                         timeout=900)
    assert run.returncode == 0, run.stdout + run.stderr
    assert " 0 mismatches" in run.stdout, run.stdout
    counts = [int(word) for word in run.stdout.replace(",", " ").split() if word.isdigit()]
    # cases, cases without end pairs, cases without an assignment, mismatches
    assert counts[0] == 200000 and counts[1] > 100000 and counts[2] > 0 and counts[3] == 0
