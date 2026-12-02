"""The `carousel` and `slide` shortcodes and `title_accent`: the HTML they draw, the Markdown copy, the builds refused.

    .venv/bin/python -m pytest -q tests/test_site_carousel.py

Builds a copy of site/ with one made-up post into a temporary directory; skips when Hugo is not installed.
Notes: private/code-notes/site/layouts/shortcodes/carousel.html.md
"""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
POST = """---
title: "A row OR two of pictures!?"
title_accent: ["OR", "!?"]
date: 2026-01-01
description: "A made-up post that holds one row of pictures."
---

Before the row.

{{< carousel label="Two pictures" caption="Both, with a `code` word." >}}
{{< slide src="one.png" light="two.png" alt="The first picture" >}}
{{< slide src="two.png" alt="The second picture" >}}
{{< /carousel >}}

After the row.
"""


def _png(path: Path, width: int, height: int) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + b"\x40\x50\x60" * width for _ in range(height))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def _site(tmp: Path, post: str) -> Path:
    src = tmp / "src"
    shutil.copytree(REPO / "site", src, ignore=shutil.ignore_patterns("public", "resources"))
    bundle = src / "content" / "posts" / "row-of-pictures"
    bundle.mkdir(parents=True)
    (bundle / "index.md").write_text(post)
    _png(bundle / "one.png", 2000, 1250)
    _png(bundle / "two.png", 400, 300)
    return src


def _build(src: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["hugo", "--source", str(src), "--destination", str(out), "--logLevel", "error"],
                          capture_output=True, text=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    if not shutil.which("hugo"):
        pytest.skip("hugo not installed")
    tmp = tmp_path_factory.mktemp("carousel")
    run = _build(_site(tmp, POST), tmp / "out")
    assert run.returncode == 0, run.stderr
    return tmp / "out" / "posts" / "row-of-pictures"


def test_row_holds_each_slide_with_its_alt_under_one_caption(built):
    html = (built / "index.html").read_text()
    assert html.count('<figure class="sc-carousel"') == 1
    assert 'aria-label="Two pictures"' in html
    assert len(re.findall(r'<li class="sc-slide[ "]', html)) == 2
    assert 'alt="The first picture"' in html and 'alt="The second picture"' in html
    assert '<span class="sc-carousel-text">Both, with a <code>code</code> word.</span>' in html
    assert html.count("<figcaption") == 1
    assert "1 / 2" in html
    assert html.count('class="sc-carousel-btn sc-carousel-btn--') == 2


def test_slide_with_a_light_picture_holds_both(built):
    html = (built / "index.html").read_text()
    themed = re.findall(r'<li class="sc-slide sc-slide--themed">(.*?)</li>', html, re.S)
    assert len(themed) == 1
    assert themed[0].count("<img ") == 2 and 'class="sc-slide-img sc-slide-img--light"' in themed[0]
    assert re.search(r'data-light="/sidechain/posts/row-of-pictures/[^"]+\.webp"', themed[0])


def test_pictures_are_scaled_down_never_up(built):
    html = (built / "index.html").read_text()
    sizes = re.findall(r'<img class="sc-slide-img" src="[^"]+\.webp" width="(\d+)" height="(\d+)"', html)
    assert sizes == [("1600", "1000"), ("400", "300")]
    for src in re.findall(r'src="/sidechain/posts/row-of-pictures/([^"]+)"', html):
        assert (built / src).exists(), src


def test_script_loads_only_where_a_row_is(built):
    assert re.search(r'<script src="[^"]*carousel[^"]*\.js"', (built / "index.html").read_text())
    other = (built.parent / "what-sidechain-is" / "index.html").read_text()
    assert "carousel" not in other


def test_markdown_copy_lists_the_pictures(built):
    text = (built / "index.md").read_text()
    assert "{{<" not in text
    base = "https://saberh.com/sidechain/posts/row-of-pictures/"
    assert f"![The first picture]({base}one.png)" in text
    assert f"![The second picture]({base}two.png)" in text
    assert text.count("Both, with a `code` word.") == 1


@pytest.mark.parametrize("bad, said", [
    ('{{< slide src="one.png" >}}', "no alt text"),
    ('{{< slide src="missing.png" alt="x" >}}', "not found"),
])
def test_build_refuses_a_slide_without_alt_or_file(tmp_path, bad, said):
    if not shutil.which("hugo"):
        pytest.skip("hugo not installed")
    post = POST.replace('{{< slide src="two.png" alt="The second picture" >}}', bad)
    run = _build(_site(tmp_path, post), tmp_path / "out")
    assert run.returncode != 0
    assert said in run.stderr + run.stdout


def test_title_accent_wraps_each_named_part_of_the_heading_only(built):
    html = (built / "index.html").read_text()
    acc = '<span class="sc-title-accent">%s</span>'
    mark = '<span class="sc-title-accent sc-title-accent--mark">!?</span>'
    assert f'<h1 class="sq-article-title">A row {acc % "OR"} two of pictures{mark}</h1>' in html
    assert html.count('<span class="sc-title-accent') == 2
    assert re.search(r"<title>[^<]*A row OR two of pictures!\?[^<]*</title>", html)
