"""Release checks run without installing PyTorch or publishing artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from generate_index import generate
from wheel_release import check_ref, verify


def release(version, *names):
    return {"tag_name": "v" + version, "assets": [
        {"name": name, "browser_download_url": f"https://example.org/v{version}/{name}"}
        for name in names
    ]}


class ReleaseTests(unittest.TestCase):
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
                archive.writestr("tnx-0.2.0.dist-info/METADATA", "Name: tnx\r\nVersion: 0.2.0\r\n")
            verify(path, "0.2.0", "cpu")
            with self.assertRaises(ValueError):
                verify(path, "0.1.0", "cpu")

    def test_renaming_a_wheel_does_not_change_its_version(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tnx-0.2.0-cp312-cp312-linux_x86_64.whl"
            for source, metadata in [("0.2.0", "0.1.0"), ("0.1.0", "0.2.0")]:
                with ZipFile(path, "w") as archive:
                    archive.writestr("tenex/__init__.py", f'__version__ = "{source}"')
                    archive.writestr("tnx.dist-info/METADATA", f"Name: tnx\nVersion: {metadata}\n")
                with self.assertRaises(ValueError):
                    verify(path, "0.2.0", "cpu")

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
