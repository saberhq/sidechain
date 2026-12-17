"""scripts/site-build: the build saberh.com's deploy runs to serve site/ as /sidechain/.

    .venv/bin/python -m pytest -q tests/test_site_build.py

Builds site/ with Hugo into a temporary directory; skips when Hugo is not installed.
Notes: private/code-notes/tests/test_site_build.py.md
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "site-build"

pytestmark = pytest.mark.skipif(not shutil.which("hugo"), reason="hugo not installed")


def _run(out: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--out", str(out)], capture_output=True, text=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("serve") / "build" / "sidechain"
    r = _run(out)
    assert r.returncode == 0, r.stderr
    return out


def test_refuses_a_folder_not_named_sidechain(tmp_path):
    r = _run(tmp_path / "build")
    assert r.returncode == 1 and "named sidechain" in r.stderr
    assert not (tmp_path / "build").exists()


def test_writes_the_pages_and_feeds(built):
    for f in ["index.html", "404.html", "posts/index.xml", "sitemap.xml", "llms.txt", "vcc2026-control-cells/index.html"]:
        assert (built / f).is_file(), f


def test_assets_and_own_pages_carry_the_sidechain_path(built):
    for page in ["index.html", "posts/index.html", "models/index.html"]:
        html = (built / page).read_text()
        files = re.findall(r'(?:href|src)="?(/[^"\s>]*\.(?:css|js|png|svg|jpg|webp|json))', html)
        assert files, f"{page}: no root-relative file"
        assert all(u.startswith("/sidechain/") for u in files), [u for u in files if not u.startswith("/sidechain/")]
        bare = re.findall(r'href="?(/(?:posts|models|vcc2026-control-cells)/[^"\s>]*)', html)
        assert not bare, f"{page}: {bare[:3]}"


def test_a_second_build_leaves_no_stale_file(built):
    stale = built / "stale-file.txt"
    stale.write_text("x")
    assert _run(built).returncode == 0
    assert not stale.exists()
