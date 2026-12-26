"""Release checks run without installing PyTorch or publishing artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from generate_index import generate
from wheel_release import (LICENSE_FILES, ROOT, check_ref, distribution_variant, prepare_bundle,
                           source_version, verify, verify_layout, verify_licenses)


def license_metadata():
    return "License-Expression: Apache-2.0 AND MPL-2.0\n" + "".join(
        f"License-File: {name}\n" for name in LICENSE_FILES
    )


def license_payload(prefix, license_dir):
    files = {license_dir + name: (ROOT / name).read_bytes() for name in LICENSE_FILES}
    files[prefix + "tenex/THIRD_PARTY_NOTICES"] = (ROOT / "tenex/THIRD_PARTY_NOTICES").read_bytes()
    for path in (ROOT / "tenex/csrc/third_party").rglob("*"):
        if path.is_file():
            files[prefix + path.relative_to(ROOT).as_posix()] = path.read_bytes()
    return files


def release(version, *names):
    return {"tag_name": "v" + version, "assets": [
        {"name": name, "browser_download_url": f"https://example.org/v{version}/{name}"}
        for name in names
    ]}


class ReleaseTests(unittest.TestCase):
    def test_release_candidates_are_branch_builds(self):
        rc = source_version('__version__ = "0.2.1rc1"')
        self.assertEqual(rc, "0.2.1rc1")
        check_ref(rc, "refs/heads/0.2.1rc1", rc)
        self.assertEqual(distribution_variant("tnx-0.2.1rc1.tar.gz", rc), "sdist")
        self.assertEqual(distribution_variant("tnx-0.2.1rc1-cp313-cp313-win_amd64.whl", rc), "cpu")
        with self.assertRaises(ValueError):
            check_ref(rc, "refs/tags/v0.2.1rc1", rc)
        with self.assertRaises(ValueError):
            check_ref(rc, "refs/heads/0.2.1rc1", "0.2.1")
        for suffix in ("rc", "rc0", "rc01", "rc1+local", "dev"):
            with self.assertRaises(ValueError):
                source_version(f'__version__ = "0.2.1{suffix}"')

    def test_source_must_match_tag_and_request(self):
        check_ref("0.2.0", "refs/tags/v0.2.0", "")
        check_ref("0.2.0", "refs/heads/main", "0.2.0")
        for ref, requested in [("refs/tags/v0.1.0", ""), ("refs/heads/main", "0.1.0")]:
            with self.assertRaises(ValueError):
                check_ref("0.2.0", ref, requested)

    def test_windows_wheel_source_keeps_crlf(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tnx-0.2.0-cp310-cp310-win_amd64.whl"
            with ZipFile(path, "w") as archive:
                archive.writestr("tenex/__init__.py", b'__version__ = "0.2.0"\r\n')
                meta = "Name: tnx\nVersion: 0.2.0\n" + license_metadata()
                archive.writestr("tnx-0.2.0.dist-info/METADATA", meta.replace("\n", "\r\n"))
                for name, data in license_payload("", "tnx-0.2.0.dist-info/licenses/").items():
                    archive.writestr(name, data)
            verify(path, "0.2.0", "cpu")
            with self.assertRaises(ValueError):
                verify(path, "0.1.0", "cpu")

    def test_renaming_a_wheel_does_not_change_its_version(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tnx-0.2.0-cp312-cp312-linux_x86_64.whl"
            for source, metadata in [("0.2.0", "0.1.0"), ("0.1.0", "0.2.0")]:
                with ZipFile(path, "w") as archive:
                    archive.writestr("tenex/__init__.py", f'__version__ = "{source}"')
                    archive.writestr("tnx.dist-info/METADATA", f"Name: tnx\nVersion: {metadata}\n" + license_metadata())
                    for name, data in license_payload("", "tnx.dist-info/licenses/").items():
                        archive.writestr(name, data)
                with self.assertRaisesRegex(ValueError, "disagree"):
                    verify(path, "0.2.0", "cpu")

    def test_portable_distribution(self):
        meta = b'Requires-Dist: numpy>=1.26\nRequires-Dist: pytest; extra == "dev"\n'
        verify_layout(meta, ["tnx-1/tenex/__init__.py", "tnx-1/docs/index.md"], prefix="tnx-1/")
        verify_layout(meta, ["tnx.libs/runtime.so", "tnx.dist-info/RECORD"], dist_info="tnx.dist-info")
        for path in ("local/results.csv", "tenex/../input.npy", "tenex/data.tenex_cache",
                     "tenex/__pycache__/test.pyc", "tenex/runs.jsonl", "tenex/old.whl"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "distribution path"):
                verify_layout(meta, [path])
        for spec in ("numpy @ file:local", "torch @ https://example.org/package.whl", "numpy-extra",
                     'pandas; sys_platform == "linux"', 'test @ file:relative; extra == "dev"'):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "dependency"):
                verify_layout(meta + f"Requires-Dist: {spec}\n".encode(), [])

    def test_distribution_retains_matching_notices_and_mpl_headers(self):
        prefix = "tnx-0.2.0/"
        files = license_payload(prefix, prefix)
        metadata = license_metadata().encode()

        def check(meta=metadata):
            verify_licenses(meta, files.__getitem__, prefix, prefix, files)

        check()
        for name in ("NOTICE", "tenex/THIRD_PARTY_NOTICES", "tenex/csrc/third_party/eigen/Eigen/Core",
                     "tenex/csrc/third_party/spectra/Spectra/MatOp/internal/ArnoldiOp.h"):
            with self.subTest(name=name):
                original = files.pop(prefix + name)
                with self.assertRaisesRegex(ValueError, "Missing distribution file"):
                    check()
                files[prefix + name] = b"stale"
                with self.assertRaisesRegex(ValueError, "differs from source"):
                    check()
                files[prefix + name] = original
        for stale in ("tenex/csrc/third_party/spectra/Spectra/GenEigsSolver.h", "tenex/_vendor/libopenblas.so"):
            with self.subTest(stale=stale):
                files[prefix + stale] = b"old build"
                with self.assertRaisesRegex(ValueError, "Unexpected third-party files"):
                    check()
                del files[prefix + stale]
        for bad in (metadata.replace(b"Apache-2.0", b"MIT"), metadata.replace(b"MPL-2.0", b"MIT"),
                    metadata.replace(b"License-File: NOTICE", b"")):
            with self.assertRaisesRegex(ValueError, "License-"):
                check(bad)

    def test_public_wheel_variants(self):
        for tag in ("macosx_11_0_arm64", "macosx_10_15_x86_64", "win_amd64",
                    "manylinux_2_27_x86_64.manylinux_2_28_x86_64"):
            self.assertEqual(distribution_variant(f"tnx-1.2.3-cp312-cp312-{tag}.whl", "1.2.3"), "cpu")
        for wrong in ("tnx-1.2.4-cp312-cp312-win_amd64.whl", "tnx-1.2.3+applete-cp313-cp313-macosx_11_0_arm64.whl",
                      "tnx-1.2.3-cp313-cp312-win_amd64.whl", "tnx-1.2.3-cp313-cp313-linux_x86_64.whl",
                      "tnx-1.2.3.tar.gz.old", "unrelated.zip"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                distribution_variant(wrong, "1.2.3")

    @patch("wheel_release.verify")
    def test_publication_channels(self, verify_package):
        cpu = "tnx-1.2.3-cp310-cp310-win_amd64.whl"
        source = "tnx-1.2.3.tar.gz"
        gpu = "tnx-1.2.3+pt212cu132-cp310-cp310-manylinux_2_28_x86_64.whl"
        with TemporaryDirectory() as tmp:
            github, pypi = Path(tmp) / "github", Path(tmp) / "pypi"
            github.mkdir()
            (github / cpu).write_bytes(b"cpu")
            with self.assertRaisesRegex(ValueError, "source archive"):
                prepare_bundle(github, "1.2.3", pypi)
            (github / source).write_bytes(b"sdist")
            with self.assertRaisesRegex(ValueError, "CUDA"):
                prepare_bundle(github, "1.2.3", pypi)
            prepare_bundle(github, "1.2.3", Path(tmp) / "preview", cpu_only=True)
            (github / "SHA256SUMS").unlink()
            (github / gpu).write_bytes(b"cuda")
            with self.assertRaisesRegex(ValueError, "CUDA"):
                prepare_bundle(github, "1.2.3", pypi, cpu_only=True)
            prepare_bundle(github, "1.2.3", pypi)
            self.assertEqual({f.name for f in pypi.iterdir()}, {cpu, source})
            self.assertEqual((pypi / cpu).read_bytes(), b"cpu")
            verify_package.assert_any_call(github / gpu, "1.2.3", "pt212cu132")
            manifest = (github / "SHA256SUMS").read_text().splitlines()
            self.assertEqual({line.split()[1] for line in manifest}, {cpu, source, gpu})

    def test_version_and_accelerator_indexes_are_disjoint(self):
        previous = "tnx-0.1.0+pt211cu128-cp312-cp312-linux_x86_64.whl"
        current = previous.replace("0.1.0", "0.2.0")
        cpu = current.replace("+pt211cu128", "")
        releases = [release("0.1.0", previous), release("0.2.0", current, cpu)]
        for flag in ["prerelease", "draft"]:
            releases.append({**release("0.3.0", current), flag: True})
        with TemporaryDirectory() as tmp:
            site = Path(tmp)
            generate(releases, site)
            self.assertFalse((site / "v0.3.0").exists())
            for directory, expected in [("cu128", previous), ("v0.1.0/cu128", previous),
                                        ("v0.2.0/cu128", current), ("v0.2.0/cpu", cpu)]:
                page = (site / directory / "tnx/index.html").read_text()
                self.assertIn(expected, page)
                self.assertEqual(page.count("<a "), 1)

    def test_wrong_release_fails_index_build(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            generate([release("0.2.0", "tnx-0.1.0-py3-none-any.whl")], Path(tmp))
