"""Write an independent PEP 503 index for each TENEX release and CPU/CUDA line."""
from collections import defaultdict
from html import escape
import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen


def published_releases():
    url = "https://api.github.com/repos/cxinsys/tenex/releases"
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    page = 1
    while True:
        request = Request(f"{url}?page={page}&per_page=100", headers=headers)
        with urlopen(request, timeout=30) as response:
            entries = json.load(response)
        if not isinstance(entries, list):
            raise ValueError("Expected a list of GitHub releases")
        yield from entries
        if len(entries) < 100:
            return
        page += 1


def _page(directory, links):
    directory.mkdir(parents=True, exist_ok=True)
    body = "\n".join(links)
    (directory / "index.html").write_text(
        f"<!DOCTYPE html>\n<html><body>\n{body}\n</body></html>\n", encoding="utf-8"
    )


def _write_line(directory, wheels):
    _page(directory, ['<a href="tnx/">tnx</a>'])
    _page(directory / "tnx", [
        f'<a href="{escape(url)}" data-requires-python="&gt;=3.10">{escape(name)}</a><br/>'
        for name, url in sorted(wheels)
    ])


def generate(releases, site):
    versions = []
    for release in releases:
        tag = release["tag_name"]
        if release.get("draft") or release.get("prerelease") or not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            continue
        lines = defaultdict(list)
        for asset in release["assets"]:
            name = asset["name"]
            if not name.startswith("tnx-") or not name.endswith(".whl"):
                continue
            match = re.fullmatch(r"tnx-(\d+\.\d+\.\d+)(?:\+pt\d+(cu\d+))?-.+\.whl", name)
            if not match or match[1] != tag[1:]:
                raise ValueError(f"Wheel {name} does not match release {tag}")
            lines[match[2] or "cpu"].append((name, asset["browser_download_url"]))
        if not lines:
            continue
        for line, wheels in lines.items():
            _write_line(site / tag / line, wheels)
            # Existing installations of v0.1.0 use these unversioned URLs.
            if tag == "v0.1.0":
                _write_line(site / line, wheels)
        _page(site / tag, [
            f'<a href="{line}/">{line}</a> ({len(wheels)} wheels)<br/>'
            for line, wheels in sorted(lines.items())
        ])
        versions.append(tag)
    if not versions:
        raise ValueError("No published TENEX wheels found")
    versions.sort(key=lambda tag: tuple(map(int, tag[1:].split("."))), reverse=True)
    _page(site, ["<h1>TENEX wheels</h1>", "<p>Choose a version, then the CPU or CUDA build.</p>"] +
          [f'<a href="{tag}/">{tag}</a><br/>' for tag in versions])
    print("Indexed", ", ".join(versions))


if __name__ == "__main__":
    generate(published_releases(), Path("_site"))
