"""Reference covariance tests for Slingshot 2.20.0 graph construction."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch


tp = pytest.importorskip("tenex.pseudotime")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def native_ext():
    from tenex.pseudotime._ext import ext as load

    return load()
def _full_diagonal_fixture():
    cluster_a = np.array([[-5.0, -1.0], [-3.0, 1.0]])
    cluster_b = np.array(
        [[-1.0, 0.0], [1.0, 0.0], [0.0, -2.0], [0.0, 2.0]]
    )
    cluster_c = np.array(
        [[3.0, -1.0], [5.0, 1.0], [4.0, -2.0], [4.0, 2.0]]
    )
    x = np.vstack([cluster_a, cluster_b, cluster_c])
    labels = np.repeat(np.arange(3, dtype=np.int64), [2, 4, 4])
    return x, labels


def _coincident_fixture(all_centers=False):
    base = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    third = base if all_centers else base + np.array([10.0, 0.0])
    x = np.vstack([base, base, third])
    labels = np.repeat(np.arange(3, dtype=np.int64), 4)
    return x, labels


def _covariance_boundary_fixture(nominal_ratio):
    first_scale = math.sqrt(1.5)
    second_scale = math.sqrt(1.5 * nominal_ratio)
    base = np.array(
        [
            [-first_scale, 0.0],
            [first_scale, 0.0],
            [0.0, -second_scale],
            [0.0, second_scale],
        ],
        dtype=np.float64,
    )
    x = np.vstack([base, base + np.array([1.0, 1.0])])
    labels = np.repeat(np.arange(2, dtype=np.int64), 4)
    return x, labels


def _openblas_exact_matrix(cells, dimensions):
    index = np.arange(1, cells * dimensions + 1, dtype=np.int64)
    values = (
        ((index * 104729) % 65521 - 32760) / 2**17
        + ((index % 7) - 3) / 2**43
    )
    return values.astype(np.float64).reshape(
        (cells, dimensions), order="F"
    ).copy(order="C")


def _geometry(native_ext, x, labels, policy=0, device="cpu"):
    return native_ext.slingshot_cluster_geometry_native(
        torch.as_tensor(x, dtype=torch.float64, device=device),
        torch.as_tensor(labels, dtype=torch.int64, device=device),
        int(np.max(labels)) + 1,
        policy,
    )


def test_reference_lapack_provider_is_available(native_ext):
    provider = native_ext.slingshot_reference_lapack_provider_native()
    assert not provider.startswith("unavailable:"), provider


# Reference SHA-256 digests of OpenBLAS 0.3.34 DSYRK (uplo "U", trans "T", alpha 1, beta 0)
# on _openblas_exact_matrix(cells, dimensions) in np.triu_indices little-endian float64 order,
# matching the SkylakeX blocking (DGEMM P = Q = 512, R = 7664).
_PACKAGED_DSYRK_SHA256 = (
    (36, 2, "f267847ca6e1556f87f619d124f584a9b5a4fde03c8120c9d247b11ccd84e007"),
    (511, 2, "354a086f0db4dbc13f549340f114d671fa62bd114a1defa1540824096cd95cad"),
    (512, 2, "fe4479ad4cf41b3f354ce44da0b93ed8ba0d76395330cfa0036c585fd9ad54ab"),
    (513, 2, "f78719aa9165799b5df8799280f2dbd546e7d42cc9b9ed0713a9040cacd9fb55"),
    (1023, 2, "70fa2cbea297ca58ca80051076be6c6594682923c4722db60fd2656ecd39fe55"),
    (1024, 2, "dbf655b6daf2b301b1990b85f33d5ed32a60df4e09c103bd2909011d3b9c83ca"),
    (1025, 2, "80c6da923a3e014c7ebac3d48110121e26825b9c5488e79b9b4a9f2147a196d7"),
    (37, 11, "4e9e62bc29743f68d7b1cc2fb1ea243f924c406358caebbbd57ca2b428f8b4f3"),
    (37, 12, "8be26e9ea4545e1d380c09e9f7801a3c5a7c11f3ad2c03028b0984a7e3eb77ed"),
    (37, 13, "7b449ddb5480403f72751d8c17e3c4512228d14657f7b5dc136ce1d9a0537a26"),
    (37, 16, "5d15373e7963064b0195a06a84676b998191c51397f261bc6f8a4a7fcdf15cda"),
    (37, 1, "585595046cd54b3cfedef688405402b5b2e9cdce7369137e9d07b2ff1b9c4cb8"),
    (37, 2, "6d651f7696708c66de2a124740fff735de7327eb1b5c8b15baf4582f6ccd74ea"),
    (37, 3, "b4dcf4677fba06423c5d7343d4b790e7085255489381c6b86d1cd4cb9a2ba0bb"),
    (37, 4, "97b768b8e136ee90291c843c20161fdd5f71fae09d6cf91adf9e56de8f0e1822"),
    (37, 5, "d219493bfadadbdad888f4fc10c6a421d2da77aca32aed9bbd0e0b4ad526736f"),
    (37, 6, "a510daa8f6fe05365b67cc468b3250c87b38abe3646c88bbcae34ea2aa0f9283"),
    (37, 7, "3e90c148d705fc39aa8faf1bf411971c411853277c71f6607d6b782af1af41f3"),
    (37, 8, "3b2acd3ef4c1a531b95dc0c9d9a8c70fcd8ca98645368eab6908ee034b755c29"),
    (37, 9, "2252b23b0d59f4cf03a83da07eece21397d3bb88b5dc9f9a52952fc6eb934597"),
    (37, 10, "b3bef9274b8c49051d2fbe5343ba91156f539cf9eba722551457dfdf5c8ecba7"),
    (37, 11, "4e9e62bc29743f68d7b1cc2fb1ea243f924c406358caebbbd57ca2b428f8b4f3"),
    (37, 12, "8be26e9ea4545e1d380c09e9f7801a3c5a7c11f3ad2c03028b0984a7e3eb77ed"),
    (37, 13, "7b449ddb5480403f72751d8c17e3c4512228d14657f7b5dc136ce1d9a0537a26"),
    (37, 14, "85ffe6f9c49915277ded81363bfd63e250251f6fb910f22ba6c46eee03dd66be"),
    (37, 15, "155a747065c5fca2f97bb52b84d66e653abb1bcd59bc8d2449f9dc76ec30914b"),
    (37, 16, "5d15373e7963064b0195a06a84676b998191c51397f261bc6f8a4a7fcdf15cda"),
    (37, 17, "52e3417097ba850ca0cda94e68e1de991d7962c9ec86cc92af6d4553bbdc141c"),
    (37, 18, "b2583f2f9bd7964a876afab84d083c457b33d82a13c726f2891797b454db98f6"),
    (37, 19, "340112b009e78ad29352bb381465d3ec9b0a0a3432084a3da69026d60d12c1c4"),
    (37, 20, "869e0423b1aa5439482e0fb22366fff3c49f34de63990a297a7f010fa90cdaea"),
    (37, 21, "6b800da48cc7168cbc5af340111b97e20e4c91cebea8e59a6e4cc6b8214bcc8e"),
    (37, 22, "d131297667e1d50b7016c467ac365a0e453f36df9748934ae9323afe00847221"),
    (37, 23, "ab1d976f43460fe3d151e66ac0bdd14e6fa9c179028e9003eed625f7087913c3"),
    (37, 24, "efbd4df5d412845eca42374623d03b621b9168a16a8a736d167ef6d9267f1010"),
    (37, 25, "7a04a3785d891d29508ec2ae12f29c5d506741297490d4a1a20ae341889baa40"),
    (37, 26, "fc0404d9cba471d52a76dcdd0013944838c64b2a94c70f14709542921f9c649a"),
    (37, 27, "a43943dff3c7506779e18e7d9322e37ed18e964a0bcf9d83655f637b4afa3e7c"),
    (37, 28, "109efedd6562f74fed98063a1be3718967785632af53a4e934b4021fb2f1d864"),
    (37, 29, "74b937fdc6364155705278c9a191c48b41b367f20a55e5281224169942af0de1"),
    (37, 30, "b1b03ddcb0d136b4cf8e295804fbd1d6bfaf0b9586163ad6ebc56ee942c7472e"),
    (37, 31, "2a5bbda5c533840d1b975bed8ca36f7b4ba83058b8922203b738d4c1e6049567"),
    (37, 32, "956cbc0f09750ae9aa78f237b9ca69517d5000ebd972b7d7aaec1dc801648905"),
    (37, 33, "39322d7aa0eab94c96b73620696fd8dfcb155651e97e0f64688d8586bc9cefea"),
    (37, 34, "0716cd813491f8b2499da6b4b98c853b814ac9998c1a958593bfcc2a9c2f36b6"),
    (37, 35, "2fc6f0a4dd38a570b7a668fd63c8b0a60519557bd4c015ad56028c26675436bd"),
    (37, 36, "7f591d01d1623a9c7a983fe744e6c2bd14065188a6de1fd9dd63263725d57b47"),
    (37, 37, "8fafe0447ea385b2119fbe5f1c06489e7d01b565f57f37ab64a5e8321d8e5917"),
    (37, 38, "5bb520cdbb5d76e68905cfa27eb01f108fadce615742865c9390957235c8aad7"),
    (37, 39, "07fdbc527f7caa44425c182f87ccd6e9a411a6123a183b0df9731aea2cbd909d"),
    (37, 40, "258172ffe78c3bf0fa4e3cb1f4a1e4d5d641a489c24f3d920ff6f8c40ac1e510"),
    (37, 41, "24b6484e0e8a204fdb58bf0f0ed7aaaa135598eaf21c9a95081f3f8b3b2d8da0"),
    (37, 42, "b4030d1977b19b8a3a276131f5281878887f0fc87c2a7e9dd50c62516c2c3281"),
    (37, 43, "17b9315ee4977c6b9bff955cff14e87bd8e20c54f13ceda2b1768bdf5967c8bd"),
    (37, 44, "d447ac933ceba98e41cb2b58f922215eb82cd777a0b96d8c5d17a72405c818e9"),
    (37, 45, "bd14cb6028eaa38320bea68d0aa083eb7758eb2b5a0892c5a3160c5c3b6aaaf7"),
    (37, 46, "215b8d2116587e854c0774d1aec96f73621b4fcd9646b9b669dccda64e998603"),
    (37, 47, "7f2a695a7ba752c314aa8cc82708d1e4f777eff1fc24a3c84d60ae2ad9bae0d6"),
    (37, 48, "e7542d9ad8dd9d8bda4f962940711da21de78f4e47bce27106c4d54badd6e4c6"),
    (37, 49, "77b1d0cba765ab21273e25d2bf3e87c263c0854b3899b302c2e6e388b80af904"),
    (37, 50, "59a66566c243091efcc495bef5b1a304841aef8c9972a3463b9c66fcf3a2cd87"),
    (37, 51, "44c5aa7daf05a2eaf35c7d27730d6daf5f3bcf0b7b6f5cbab514543b10cc46ca"),
    (37, 52, "913397e8e50188cb374c72809ccb44a77837d1ba853848204beade17150eb4ea"),
    (37, 53, "89c4a7c3251a9f542e786fdd88ed2fd35db53108f24fe2f29401e525a083a7c5"),
    (37, 54, "6919d04afba2a347ccd5bb26ecf69c31c6ea9ecb6cba5a4aa6f02d20dbb5b08c"),
    (37, 55, "54fe582a8eaf22d462b6b57fd6371d05fcf239d2e2a9fea0de9ad29595189cbd"),
    (37, 56, "59802bd3317c08ed621ded882757f13c93a920c41850750e1e290263e84959c1"),
    (37, 57, "e8773866bae17c9696c44698f06b55c3100d7bc2add754771554406ad0eab79b"),
    (37, 58, "cde0f2e409d7f22f90e25e95a6fb6db66f762997efce8f8f268405d45a8b0828"),
    (37, 59, "fc4d7f204ee25eb2949902496336f7708f7d49f82732819d0a1104cefde5b1d0"),
    (37, 60, "ce23bb3799a28ca2c28d4fb4088ee76889129f1faa3511376a7ef8ef575e6880"),
    (37, 61, "e36ec9788c39ee2134fd5957c074133389a0d8c8b733b11caa393c202daaae36"),
    (37, 62, "38ee68fb264234bf2683fb7a57e9605ef515fb08c72b8c644323522251ef641b"),
    (37, 63, "dabd948195e95dc55f9ffee0ee8979c8f3f0c8c57ecf8d061dfe6cb19ac19f5e"),
    (37, 64, "6a4b73914e0e75a45ed522965973f267150349caa4b80e5986b22e0cb72860ac"),
)


def _upper_sha256(matrix, dimensions):
    import hashlib

    upper = np.triu_indices(dimensions)
    return hashlib.sha256(np.ascontiguousarray(matrix[upper], dtype="<f8").tobytes()).hexdigest()


def test_soft_openblas_dsyrk_has_the_bits_of_openblas(native_ext):
    """Software DSYRK against the DSYRK of OpenBLAS 0.3.34 with the blocking of the reference system (P = Q = 512;
    OpenBLAS takes Q = 384 on an Intel CPU, which sums 385 and more cells in other blocks): the upper triangle of
    X^T X has the stored bits for every case, on every CPU (CPU, no CUDA needed)."""
    assert len(_PACKAGED_DSYRK_SHA256) == 75
    for cells, dimensions, expected in _PACKAGED_DSYRK_SHA256:
        software = native_ext.slingshot_openblas_dsyrk_diagnostic_native(
            torch.from_numpy(_openblas_exact_matrix(cells, dimensions))).numpy()
        assert _upper_sha256(software, dimensions) == expected, (cells, dimensions)


# SHA-256 of the single-cluster PC1 outputs (std, loading, singular values, VT in little-endian float64)
# for _wide_rows(), matching OpenBLAS 0.3.34 SkylakeX DGESDD.
_WIDE_PC1_SHA256 = "33c33a6744571668852651810880d307b3b60085048095d9a59f06cbf0fc684a"


def _wide_rows():
    # (more than 128 cells and coordinates: the blocked reductions; 1,000 rows sum in several DGEMM blocks of Q rows)
    return np.random.default_rng(11).normal(size=(1000, 130))


def _wide_pc1_digest(native_ext):
    import hashlib

    outputs = native_ext.slingshot_principal_component_native(torch.from_numpy(_wide_rows()), True)
    digest = hashlib.sha256()
    for value in outputs:
        digest.update(np.ascontiguousarray(value.numpy(), dtype="<f8").tobytes())
    return digest.hexdigest()


def test_the_wide_single_cluster_pc1_has_the_same_bits_on_every_cpu(native_ext):
    """Verify wide single-cluster PC1 uses native DGESDD with fixed SkylakeX blocking across CPUs."""
    assert _wide_pc1_digest(native_ext) == _WIDE_PC1_SHA256


# Reference SHA-256 digests of single-cluster PC1 outputs across unblocked and blocked DGESDD paths
# (identical across AVX-512, AVX2, and scalar kernels, matching OpenBLAS 0.3.34 SkylakeX DGESDD).
_DGESDD_PC1_SHA256 = (
    ((60, 40), "217e467f2d40cff66ead5767964ec6bf71d83dd7297f6f33ce432648deca11de"),
    ((129, 129), "4604275fc527c596a2e99954c00e269d29dbddd359b1cde7613101ec5768f6ff"),
    ((200, 150), "a10d249a338a6ac6d862246c94fb303340d65a0c0d446089d56c0fa9f39a5512"),
    ((150, 200), "49fb3f7a08a594f69a4c6a347132df135908326881de2a4ba1e68804ed88293d"),
    ((1000, 130), "5c1bf2608f2f73cbc7f77d6092445bca6abd808e4e770cd4b59d3ef7c96e5b8f"),
    ((130, 1000), "47ba37caa3974656d6d20d4dfe5f8071cc82900428fc096fd956537e3256595c"),
    ((300, 250), "9ce9e3517c8964a292da2f9619ec803a48dd6093817a6cc8c9a988aa61ff6cae"),
    ((2000, 300), "de6f0299ac69f73e3da3b4ff3674d9e99deb1c7f2afb4f0804033072816f2abd"),
    ((300, 2000), "71cafd6bfec18386fa4bdab2496e9949d3fa33dafa73e323a8d2ee3f2d200445"),
    ((513, 513), "df229c6b914a2dbe9ed66d2454ba687cf38a01b5ac21a46517f7c373df5bc4cf"),
    ((517, 700), "ff9eced3f31774e9a465efab034ec409232c2b83b6cedb74c014922046760be9"),
    ((700, 517), "cabcc437c7c85ea97de77324b281ec268ea0461bd312a2f803ac3d27f913e7e3"),
    ((800, 800), "c4e859d1d80709db0a38d25e8aa5cad92c6c8b4484cbc017ff7d12ab84380f24"),
    ((1030, 1030), "e195e4f4ab39c4ae46861070e2d8eefaa562051d1c4b192b3a20835933edc04e"),
    ((1100, 1200), "c3690230c449bac26033e997bb7e61a8869c6511c221fa372437d8acf76b363a"),
    ((1200, 1100), "ec19de508c746826a5c0c9f9dda198d798fcb4c845ecc5ccea7ec4f0b9c93995"),
    ((3000, 700), "156537d43cd70f524cd081526e908bada2c0c895d2cef6c386b77cd642c4b511"),
    ((700, 3000), "a8e06e38a3bcff8f6d343ca9c5f5f224ca911ae87215c7c06a44a334eda60005"),
    ((129, 5000), "0b6173bf89e18a281386de3fb4eb2611dd409dd99edee0aaa07b33604ee2858f"),
    ((5000, 129), "faaed16a1a447503ed542754d9a9dcc28cf0437dc8c3e10529dedf1b3334e395"),
    ((2049, 600), "c66b7f87bf7f1793ee70a2cd08f753e92fc549077a21914ff4c23dc69b02f2f5"),
)


@pytest.mark.parametrize("shape, expected", _DGESDD_PC1_SHA256, ids=[f"{r}x{c}" for (r, c), _ in _DGESDD_PC1_SHA256])
def test_the_single_cluster_pc1_of_every_dgesdd_path_has_the_stored_bits(native_ext, shape, expected):
    """The PC1 of the native DGESDD has the stored bits for every path and blocking of the factorization, on every CPU
    (the CI runs it without the reference library)."""
    import hashlib

    rows, columns = shape
    x = np.random.default_rng(rows * 7919 + columns).normal(size=shape)
    digest = hashlib.sha256()
    for value in native_ext.slingshot_principal_component_native(torch.from_numpy(x), True):
        digest.update(np.ascontiguousarray(value.numpy(), dtype="<f8").tobytes())
    assert digest.hexdigest() == expected, shape


_WIDE_CHILD = """
import numpy as np, torch
from tenex.pseudotime._ext import ext
import test_slingshot_covariance_reference as t
print(t._wide_pc1_digest(ext()))
"""


@pytest.mark.parametrize("instruction_set", ["avx512", "avx2", "scalar"])
def test_the_wide_single_cluster_pc1_has_the_same_bits_with_every_instruction_set(instruction_set):
    """The native kernels forced to one instruction set (the test hook ob033_isa, chosen once in a process: a fresh
    child; AVX2 and scalar are the kernels of a CPU without AVX-512) give the bits of the AVX-512 run."""
    import os
    from pathlib import Path

    import child_hooks

    tests = os.pathsep.join(filter(None, [str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    run = child_hooks.run(_WIDE_CHILD, hooks=dict(ob033_isa=instruction_set), env=dict(PYTHONPATH=tests),
                          timeout=600)
    if run.returncode != 0 and "unsupported instruction set" in run.stderr:
        pytest.skip(f"this CPU has no {instruction_set}")
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.strip().splitlines()[-1] == _WIDE_PC1_SHA256


# (shape, workspace): the first shapes of each path whose DGESDD workspace for JOBZ = 'S' passes 2^31 - 1 values, the
# bidiagonal path (3 m^2 + 7 m with m = min(rows, columns)) and the paths that start with a QR or an LQ factorization
# (4 m^2 + 7 m, rows or columns at least int(11/6 m))
_DGESDD_WORKSPACE_LIMITS = (
    ((26754, 26754), 3 * 26754**2 + 7 * 26754),
    ((42478, 23170), 4 * 23170**2 + 7 * 23170),
    ((23170, 42478), 4 * 23170**2 + 7 * 23170),
)


@pytest.mark.parametrize("shape, workspace", _DGESDD_WORKSPACE_LIMITS,
                         ids=[f"{r}x{c}" for (r, c), _ in _DGESDD_WORKSPACE_LIMITS])
def test_a_pc1_beyond_the_32_bit_workspace_of_dgesdd_is_refused_before_the_copy(native_ext, shape, workspace):
    """The CPU path of the single-cluster PC1 runs the native DGESDD, whose workspace sizes are 32-bit integers (as in
    the reference): a shape whose workspace does not fit them is refused with a ValueError that states the workspace,
    before the rows are copied (the rows here are one value expanded to the shape, which takes no memory; the 2^31 - 1
    values of the limit are a workspace of 16 GiB)."""
    assert workspace > 2**31 - 1
    rows = torch.zeros((), dtype=torch.float64).expand(*shape)
    with pytest.raises(ValueError, match=f"workspace of {workspace} values, above the 32-bit limit"):
        native_ext.slingshot_principal_component_native(rows, False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    ("cells", "dimensions"),
    [
        *((cells, 2) for cells in (36, 511, 512, 513, 1023, 1024, 1025)),
    ],
)
def test_soft_openblas_dsyrk_cpu_cuda_exact_for_both_kernel_families(
    native_ext, cells, dimensions
):
    """Software DSYRK (OpenBLAS 0.3.34 kernel order): the block family (2 dimensions) and the lane family give the
    same bits on the CPU and on CUDA."""
    x = _openblas_exact_matrix(cells, dimensions)
    cpu = native_ext.slingshot_openblas_dsyrk_diagnostic_native(
        torch.from_numpy(x)
    ).numpy()
    cuda = native_ext.slingshot_openblas_dsyrk_diagnostic_native(
        torch.from_numpy(x).cuda()
    ).cpu().numpy()
    assert np.array_equal(cpu.view(np.uint64), cuda.view(np.uint64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_soft_openblas_dsyrk_cpu_cuda_exact_for_dimensions_1_through_64(
    native_ext,
):
    for dimensions in range(1, 65):
        x = _openblas_exact_matrix(37, dimensions)
        cpu = native_ext.slingshot_openblas_dsyrk_diagnostic_native(
            torch.from_numpy(x)
        ).numpy()
        cuda = native_ext.slingshot_openblas_dsyrk_diagnostic_native(
            torch.from_numpy(x).cuda()
        ).cpu().numpy()
        assert np.array_equal(cpu.view(np.uint64), cuda.view(np.uint64)), (
            dimensions
        )


@pytest.mark.parametrize("ratio", [np.finfo(np.float64).eps, 2.3e-16])
def test_reference_solve_accepts_rcond_at_or_above_epsilon(native_ext, ratio):
    matrix = torch.diag(torch.tensor([1.0, ratio], dtype=torch.float64))
    delta = torch.ones(2, dtype=torch.float64)
    distance, reciprocal, inverse = (
        native_ext.slingshot_reference_solve_native(matrix, delta)
    )
    assert reciprocal.item() == ratio
    assert torch.equal(
        inverse,
        torch.diag(torch.tensor([1.0, 1.0 / ratio], dtype=torch.float64)),
    )
    assert distance.item() == math.sqrt(1.0 + 1.0 / ratio)


def test_reference_solve_rejects_rcond_strictly_below_epsilon(native_ext):
    matrix = torch.diag(torch.tensor([1.0, 2.2e-16], dtype=torch.float64))
    with pytest.raises(RuntimeError, match="< DBL_EPSILON"):
        native_ext.slingshot_reference_solve_native(
            matrix, torch.ones(2, dtype=torch.float64)
        )


def test_reference_solve_rejects_exact_singularity(native_ext):
    matrix = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    with pytest.raises(RuntimeError, match=r"zero pivot in row 2 of its LU factorization"):
        native_ext.slingshot_reference_solve_native(
            matrix, torch.ones(2, dtype=torch.float64)
        )


@pytest.mark.parametrize("device", DEVICES)
def test_covariance_construction_accepts_reference_boundary_above_epsilon(
    native_ext, device
):
    x, labels = _covariance_boundary_fixture(2.3e-16)
    geometry = _geometry(native_ext, x, labels, device=device)
    expected_reciprocal = 2.2999999957250315e-16
    expected_distance = 46625240.455346443
    reciprocal = geometry[4][0, 1].cpu().item()
    distance = geometry[2][0, 1].cpu().item()
    assert reciprocal == expected_reciprocal
    assert distance == expected_distance
    if device == "cuda":
        repeated = _geometry(native_ext, x, labels, device=device)
        assert torch.equal(geometry[0], repeated[0])
        assert torch.equal(geometry[2], repeated[2])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("nominal_ratio", [np.finfo(np.float64).eps, 2.2e-16])
def test_covariance_construction_rejects_reference_boundary_below_epsilon(
    native_ext, device, nominal_ratio
):
    x, labels = _covariance_boundary_fixture(nominal_ratio)
    with pytest.raises(RuntimeError, match="< DBL_EPSILON"):
        _geometry(native_ext, x, labels, device=device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    "nominal_ratio",
    [2.220446049732035e-16, np.finfo(np.float64).eps, 2.2e-16, 2.3e-16, 2.21e-16],
)
def test_cuda_decides_the_epsilon_boundary_as_the_cpu(native_ext, nominal_ratio):
    # Both devices compute the same reciprocal condition number and apply the same
    # threshold: the same error, or the same bits of every output.
    x, labels = _covariance_boundary_fixture(nominal_ratio)
    outcomes = []
    for device in ("cpu", "cuda"):
        try:
            geometry = _geometry(native_ext, x, labels, device=device)
        except RuntimeError as error:
            outcomes.append(("error", str(error).splitlines()[0]))
        else:
            outcomes.append(("ok", [value.cpu() for value in geometry]))
    assert outcomes[0][0] == outcomes[1][0]
    if outcomes[0][0] == "error":
        assert outcomes[0][1] == outcomes[1][1]
    else:
        for cpu_value, cuda_value in zip(outcomes[0][1], outcomes[1][1]):
            if cpu_value.is_floating_point():
                assert torch.equal(cpu_value.view(torch.int64), cuda_value.view(torch.int64))
            else:
                assert torch.equal(cpu_value, cuda_value)


@pytest.mark.parametrize("device", DEVICES)
def test_hard_labels_use_full_covariance_and_exclude_unclustered_rows(
    native_ext, device
):
    x, labels = _full_diagonal_fixture()
    x = np.vstack([x, np.array([[1.0e9, -1.0e9]])])
    labels = np.concatenate([labels, np.array([-1], dtype=np.int64)])
    geometry = _geometry(native_ext, x, labels, device=device)
    centers, counts, raw, _, _, regularized, covariance_rule = geometry
    expected = torch.tensor(
        [
            [0.0, 2.9735677667001128, 6.9282032302755079],
            [2.9735677667001128, 0.0, 3.5645311547160277],
            [6.9282032302755079, 3.5645311547160277, 0.0],
        ],
        dtype=torch.float64,
    )
    assert covariance_rule.item() == 1
    assert torch.equal(counts.cpu(), torch.tensor([2, 4, 4]))
    assert torch.equal(
        centers.cpu(),
        torch.tensor([[-4.0, 0.0], [0.0, 0.0], [4.0, 0.0]], dtype=torch.float64),
    )
    assert torch.allclose(raw.cpu(), expected, atol=2e-15, rtol=2e-15)
    assert not regularized.any()


def test_full_covariance_selector_is_strict_and_excludes_unclustered_rows(
    native_ext,
):
    x = np.array([[0.0, 0.0], [1.0, 1.0], [1.0e12, -1.0e12]])
    labels = np.array([0, 1, -1], dtype=np.int64)
    geometry = _geometry(native_ext, x, labels, policy=1)
    assert geometry[6].item() == 0
    assert torch.equal(geometry[1], torch.tensor([1, 1]))
    assert torch.equal(
        geometry[0],
        torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_partial_coincident_centers_receive_reference_distance_floor(
    native_ext, device
):
    x, labels = _coincident_fixture()
    geometry = _geometry(native_ext, x, labels, device=device)
    raw = geometry[2].cpu()
    floored = geometry[3].cpu()
    expected_distance = 8.6602540378443873
    expected_floor = 8.6602540378443868e-6
    assert raw[0, 1].item() == 0.0
    assert raw[0, 2].item() == pytest.approx(expected_distance, abs=2e-15)
    assert floored[0, 1].item() == pytest.approx(expected_floor, abs=2e-21)
    assert torch.equal(torch.diag(floored), torch.zeros(3, dtype=torch.float64))


def test_all_coincident_centers_preserve_reference_infinite_floor(native_ext):
    x, labels = _coincident_fixture(all_centers=True)
    geometry = _geometry(native_ext, x, labels)
    raw = geometry[2].cpu()
    floored = geometry[3].cpu()
    assert torch.equal(raw, torch.zeros_like(raw))
    off_diagonal = ~torch.eye(3, dtype=torch.bool)
    assert torch.isinf(floored[off_diagonal]).all()
    assert torch.equal(torch.diag(floored), torch.zeros(3, dtype=torch.float64))


def test_singleton_cluster_fails_reference_and_regularized_is_explicit(native_ext):
    x = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, -1.0]])
    labels = np.array([0, 1, 1, 1], dtype=np.int64)
    with pytest.raises(RuntimeError, match="fewer than two observed cells"):
        _geometry(native_ext, x, labels, policy=0)
    geometry = _geometry(native_ext, x, labels, policy=1)
    assert geometry[5].any()
    assert torch.isfinite(geometry[3]).all()


def test_python_api_rejects_unknown_singular_policy():
    x, labels = _full_diagonal_fixture()
    with pytest.raises(ValueError, match="singular_policy"):
        tp.slingshot(x, labels, singular_policy="automatic")


def test_return_details_exposes_reference_geometry(native_ext):
    x, labels = _full_diagonal_fixture()
    _, details = tp.slingshot(
        x,
        labels,
        start_cluster=0,
        approx_points=10,
        max_iterations=1,
        singular_policy="reference",
        device="cpu",
        return_details=True,
    )
    assert details["singular_policy"] == "reference"
    assert details["covariance_rule"] == "full"
    assert (
        details["covariance_solver"]
        == "lapack_dgesv_dlange_dgecon_dgemm"
    )
    assert details["covariance_accumulation"] == "host_binary80_lexicographic"
    assert details["covariance_reference_contract"] == "source_level_reference"
    assert (
        details["covariance_boundary_policy"]
        == "strict_rcond_below_dbl_epsilon"
    )
    if torch.cuda.is_available():
        _, cuda_details = tp.slingshot(
            x,
            labels,
            start_cluster=0,
            approx_points=10,
            max_iterations=1,
            singular_policy="reference",
            device="cuda",
            return_details=True,
        )
        for key in ("covariance_reference_contract", "covariance_boundary_policy"):
            assert cuda_details[key] == details[key]
    assert torch.equal(details["cluster_counts"], torch.tensor([2, 4, 4]))
    assert not details["regularized_cluster_pairs"].any()
    assert torch.isfinite(
        details["reciprocal_condition_numbers"][~torch.eye(3, dtype=torch.bool)]
    ).all()
