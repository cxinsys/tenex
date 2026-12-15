from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Network deconvolution (tenex.inference.nd): the device sequence of spectral_norm="svd", solve="library"
against the PyTorch reference sequence (bit for bit), the fixed-order solve against its host reference (bit for
bit), the Lanczos spectral norm against a float64 decomposition, the automatic choice, and the device memory of
both solvers."""
import itertools

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference import nd

pytestmark = pytest.mark.cuda


def _bits(x):
    return x.contiguous().view(torch.int32)


def _matrix(n, kind, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.rand(n, n, generator=g) * 0.01
    M[torch.rand(n, n, generator=g) < 0.4] = 0.0
    if kind == "signed":
        M -= 0.002
    elif kind == "negative_zero":
        M[torch.rand(n, n, generator=g) < 0.2] = -0.0
    elif kind == "dominant":
        M[:, : n // 8] += 0.05
    elif kind == "pivoting":
        # I + G needs row interchanges: after the first elimination step the second diagonal entry is below
        # the entry under it.
        M *= 0.01
        M[0, 1] = M[1, 0] = 1.0
        M[2, 1] = 0.5
    return M.to("cuda:0")


@pytest.mark.parametrize("n", [33, 63, 64, 65, 96, 200, 517])
@pytest.mark.parametrize("kind", ["nonnegative", "signed", "negative_zero", "dominant", "pivoting"])
def test_svd_sequence_equals_reference_bit_for_bit(n, kind):
    M = _matrix(n, kind, 7919 * n + len(kind))
    if kind == "pivoting":
        G = M.clone()
        G.fill_diagonal_(0)
        A = torch.eye(n, device=M.device) + G / (torch.linalg.matrix_norm(G, ord=2) / 0.99)
        pivots = torch.linalg.lu_factor_ex(A)[1]
        assert not torch.equal(pivots.cpu(), torch.arange(1, n + 1, dtype=torch.int32))
    nd._SEQUENCE_CHECKED.clear()
    ref = nd.reference_deconvolution(M)
    got = nd.deconvolve(M, "svd", solve="library")
    assert torch.equal(_bits(ref), _bits(got))
    assert nd._SEQUENCE_CHECKED[("cuda", 0)] is True


@pytest.mark.parametrize("n", [1, 2, 16, 32])
def test_small_matrices_use_the_reference(n):
    M = _matrix(n, "nonnegative", n)
    assert not nd._sequence_applies(n)
    assert torch.equal(_bits(nd.deconvolve(M, "svd", solve="library")), _bits(nd.reference_deconvolution(M)))
    for solve in ("fixed", "library"):
        got = nd.deconvolve(M, "lanczos", solve=solve)
        assert got.shape == (n, n) and bool(torch.isfinite(got).all())


def test_zero_matrix_is_not_scaled():
    M = torch.zeros(80, 80, device="cuda:0")
    for solver in ("svd", "lanczos"):
        for solve in ("fixed", "library"):
            got = nd.deconvolve(M, solver, solve=solve)
            assert torch.equal(_bits(got), _bits(nd.reference_deconvolution(M)))


def test_cusolver_preference_uses_the_reference():
    previous = torch.backends.cuda.preferred_linalg_library()
    try:
        torch.backends.cuda.preferred_linalg_library("cusolver")
        assert not nd._sequence_applies(100)
        M = _matrix(100, "nonnegative", 3)
        assert torch.equal(_bits(nd.deconvolve(M, "svd", solve="library")), _bits(nd.reference_deconvolution(M)))
    finally:
        torch.backends.cuda.preferred_linalg_library(previous)


@pytest.mark.parametrize("n,kind", [(150, "nonnegative"), (700, "dominant"), (1200, "signed")])
def test_lanczos_spectral_norm_against_float64(n, kind):
    M = _matrix(n, kind, n)
    G = M.clone()
    G.fill_diagonal_(0)
    reference = float(np.linalg.svd(G.cpu().double().numpy(), compute_uv=False)[0])
    sigma, steps, residual = nd.native_module().spectral_norm_lanczos(M, nd.LANCZOS_TOL, nd.LANCZOS_MAX_STEPS)
    assert residual <= nd.LANCZOS_TOL
    assert steps < nd.LANCZOS_MAX_STEPS
    assert abs(sigma - reference) <= 1e-11 * reference
    # The same bits in every run (fixed reduction order).
    assert nd.native_module().spectral_norm_lanczos(M, nd.LANCZOS_TOL, nd.LANCZOS_MAX_STEPS)[0] == sigma


@pytest.mark.parametrize("solve", ["fixed", "library"])
@pytest.mark.parametrize("scale", [0.99, 0.5])
def test_lanczos_deconvolution_close_to_svd(solve, scale):
    M = _matrix(600, "nonnegative", 11)
    ref = nd.reference_deconvolution(M, scale=scale)
    got = nd.deconvolve(M, "lanczos", solve=solve, scale=scale)
    assert torch.allclose(got, ref, rtol=1e-3, atol=1e-5 * float(ref.abs().max()))
    assert int((got == 0).ne(ref == 0).sum()) <= 600 * 600 // 1000


def _system(n, kind, seed):
    """A column-major n x n float32 system matrix and right-hand sides of each kind, on the host."""
    rng = np.random.default_rng(seed)
    if kind == "nd":
        g = rng.random((n, n)) * (rng.random((n, n)) < 0.3)
        np.fill_diagonal(g, 0)
        s = np.linalg.norm(g, 2) if n > 1 else 1.0
        g = g / (s / 0.99) if s > 0 else g
        a, b = np.eye(n) + g, g
    elif kind == "general":
        a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    else:  # equal magnitudes in a column (the first maximum is the pivot), -0.0 rows
        a = rng.integers(-3, 4, size=(n, n)).astype(np.float64)
        a[:, 0] = np.where(rng.random(n) < 0.5, 3.0, -3.0)
        a[1::7] = -0.0
        a += np.eye(n) * 9
        b = rng.integers(-5, 6, size=(n, n)).astype(np.float64)

    def colmajor(x):
        return torch.from_numpy(np.asfortranarray(x.astype(np.float32))).t().contiguous().t()
    return colmajor(a), colmajor(b)


@pytest.mark.parametrize("n,kind", [(n, kind) for n in (1, 2, 5, 31, 32, 33, 64, 65, 150, 300)
                                    for kind in ("nd", "general", "ties")] + [(1100, "nd")])
def test_fixed_solve_equals_host_reference(n, kind):
    """The blocked CUDA kernels give every element the operations of the unblocked elimination in its order."""
    module = nd.native_module()
    A, B = _system(n, kind, 31 * n + len(kind))
    Ar, Br = A.clone(), B.clone()
    info_ref = module.solve_fixed_reference(Ar, Br)
    for panel_kernel in (0, 1, 2):          # chosen, one-block and cooperative grid panel kernels
        Ad, Bd = A.to("cuda:0").t().contiguous().t(), B.to("cuda:0").t().contiguous().t()
        pivots, info = module.lu_factor_fixed(Ad, panel_kernel)
        module.lu_solve_fixed(Ad, pivots, Bd, 7 * n)
        assert int(info) == info_ref == 0
        assert torch.equal(Ad.cpu().view(torch.int32), Ar.view(torch.int32))
        assert torch.equal(Bd.cpu().view(torch.int32), Br.view(torch.int32))
    x64 = np.linalg.solve(A.double().numpy(), B.double().numpy())
    assert np.allclose(Bd.cpu().double().numpy(), x64, rtol=1e-3, atol=1e-4 * max(1.0, np.abs(x64).max()))


def test_fixed_solve_reports_a_singular_system():
    M = torch.zeros(40, 40, device="cuda:0")
    M[3, 5] = 1.0
    A = torch.zeros(40, 40, device="cuda:0").t()
    pivots, info = nd.native_module().lu_factor_fixed(A)
    assert int(info) == 1
    with pytest.raises(ValueError, match="solve"):
        nd.deconvolve(M, "lanczos", solve="exact")


def test_library_solve_is_the_default():
    dev = torch.device("cuda:0")
    assert nd._choose_solve("auto", dev) == "library"
    assert nd._choose_solve("fixed", dev) == "fixed"
    assert nd._choose_solve("auto", torch.device("cpu")) == "library"
    with pytest.raises(ValueError, match="CUDA"):
        nd._choose_solve("fixed", torch.device("cpu"))
    M = _matrix(300, "dominant", 4)
    assert torch.equal(_bits(nd.deconvolve(M, "lanczos")), _bits(nd.deconvolve(M, "lanczos", solve="library")))


def test_permute_rows_is_the_pivot_permutation():
    n = 300
    g = torch.Generator(device="cpu").manual_seed(5)
    A = torch.randn(n, n, generator=g).to("cuda:0")
    B = torch.randn(n, n, generator=g).to("cuda:0")
    LU, pivots, _ = torch.linalg.lu_factor_ex(A)
    P, _, _ = torch.lu_unpack(LU, pivots)
    R = B.t().contiguous().t()
    nd.native_module().permute_rows(R, pivots, 7 * n)  # several column blocks
    assert torch.equal(R, P.t() @ B)


def test_auto_choice(monkeypatch):
    """'auto' is the Lanczos norm on every device, for every number of genes and any device memory."""
    for dev in (torch.device("cuda:0"), torch.device("cpu")):
        for n in (2, 500, 20000, 20001, 40000):
            assert nd._choose("auto", n, dev) == "lanczos"
        assert nd._choose("svd", 40000, dev) == "svd"
        assert nd._choose("lanczos", 10, dev) == "lanczos"

    class Small:
        total_memory = 1 << 20

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: Small())
    assert nd._choose("auto", 4000, torch.device("cuda:0")) == "lanczos"
    assert nd._choose("svd", 4000, torch.device("cuda:0")) == "svd"
    with pytest.raises(ValueError):
        nd._choose("eigen", 10, torch.device("cuda:0"))


@pytest.mark.parametrize("n,kind", [(1, "nonnegative"), (120, "nonnegative"), (300, "signed"), (517, "dominant")])
def test_cpu_lanczos_equals_cuda(n, kind):
    """The CPU module evaluates the Lanczos process of the CUDA module in its order: the same value bit for bit,
    with any number of threads; the CPU solve is the PyTorch (LAPACK) sequence with that scale."""
    M = _matrix(n, kind, 101 * n)
    gpu = nd.lanczos_norm(M)
    threads = torch.get_num_threads()
    try:
        for t in (1, 3):
            torch.set_num_threads(t)
            cpu = nd.lanczos_norm(M.cpu())
            assert np.float64(cpu[0]).view(np.uint64) == np.float64(gpu[0]).view(np.uint64)
            assert cpu[1] == gpu[1]
    finally:
        torch.set_num_threads(threads)
    Mc = M.cpu()
    got = nd.deconvolve(Mc)
    ref = nd.reference_deconvolution(Mc, torch.tensor(gpu[0], dtype=torch.float32))
    assert torch.equal(_bits(got), _bits(ref))
    assert torch.equal(_bits(nd.deconvolve(Mc, "svd")), _bits(nd.reference_deconvolution(Mc)))
    with pytest.raises(ValueError, match="CUDA"):
        nd.deconvolve(Mc, "lanczos", solve="fixed")


def test_lanczos_keeps_the_last_superdiagonal_for_a_directed_chain():
    matrix = torch.tensor([[0.0, 0.9, 0.0], [0.0, 0.0, 1.2], [0.0, 0.0, 0.0]], dtype=torch.float32)
    # The two nonzero entries occupy distinct rows and columns, so they are the singular values.
    exact = matrix[1, 2].item()
    cpu, gpu = nd.lanczos_norm(matrix), nd.lanczos_norm(matrix.cuda())
    assert cpu == gpu
    assert cpu[0] == pytest.approx(exact, abs=1e-12, rel=0.0)


def test_cpu_and_cuda_scale_the_same_system():
    """With the Lanczos scale the CPU and CUDA systems I + G are the same bits (only the solve differs)."""
    M = _matrix(200, "nonnegative", 77)
    sigma = nd.lanczos_norm(M)[0]
    for dev in ("cuda:0", "cpu"):
        G = M.to(dev).clone()
        G.fill_diagonal_(0)
        scale = torch.tensor(sigma, dtype=torch.float32, device=dev)
        G = G / (scale / 0.99)
        if dev == "cuda:0":
            gpu = G.cpu()
        else:
            assert torch.equal(_bits(G), _bits(gpu))


def test_device_memory_of_the_solvers():
    n = 2048
    M = _matrix(n, "nonnegative", 13)
    nd.deconvolve(M, "svd", solve="library")  # sequence check and library initialization outside the measurement
    lwork = nd.native_module().gesvdj_workspace(n, 0)
    # beyond M: the decomposition input and the gesvdj workspace, or the LU factors, the right-hand side and the
    # permutation buffer (n^2 / 8); the Lanczos vectors are O(n LANCZOS_MAX_STEPS)
    for (solver, bound), solve in itertools.product(
            (("svd", 4 * max(n * n + lwork, 2 * n * n + n * n // 8) + (1 << 20)),
             ("lanczos", 4 * (2 * n * n + n * n // 8) + 16 * n * (2 * nd.LANCZOS_MAX_STEPS + 1) + (1 << 20))),
            ("fixed", "library")):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        out = nd.deconvolve(M, solver, solve=solve)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - before
        assert extra <= bound, (solver, solve, extra / 4 / n / n)
        del out


def test_netweaver_nd_spectral_norm_option():
    rng = np.random.default_rng(0)
    data = rng.random((40, 300)).astype(np.float32)
    names = [f"g{i}" for i in range(40)]
    result = _TransferEntropyEngine(data, names).compute(accelerator="cuda", devices=[0])
    weaver = _NetWeaver(result, fdr=0.2)
    default = weaver.infer("nd", devices="cuda:0")
    svd = weaver.infer("nd", devices="cuda:0", spectral_norm="svd")
    lanczos = weaver.infer("nd", devices="cuda:0", spectral_norm="lanczos")
    assert np.array_equal(default.grn.pairs, lanczos.grn.pairs)
    assert np.array_equal(default.grn.edge_scores, lanczos.grn.edge_scores)
    assert len(lanczos) > 0 and len(svd) > 0
    with pytest.raises(ValueError, match="spectral_norm"):
        weaver.infer("nd", devices="cuda:0", spectral_norm="power")
    fixed = weaver.infer("nd", devices="cuda:0", spectral_norm="lanczos", solve="fixed")
    assert len(fixed) > 0 and abs(len(fixed) - len(lanczos)) <= max(2, len(lanczos) // 100)
    library = weaver.infer("nd", devices="cuda:0", spectral_norm="svd", solve="library")
    assert len(library) > 0
    with pytest.raises(ValueError, match="solve"):
        weaver.infer("nd", devices="cuda:0", solve="qr")


def test_missing_aot_never_invokes_jit(monkeypatch, hooks):
    from tenex.kernels import _loader
    monkeypatch.setattr(nd, "_module", None)
    hooks(kernel_jit=None)

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(_loader.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="Automatic JIT fallback is disabled"):
        nd.native_module()
    assert nd._module is None
