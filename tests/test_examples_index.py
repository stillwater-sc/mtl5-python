"""Keep the Examples section of the site consistent with its notebooks.

The notebooks in notebooks/examples/ port MTL5's examples/ (issue #147).
docs/examples/index.md lists every MTL5 example and where it went; each
notebook names the MTL5 programs it ports in its metadata (`mtl5_examples`)
and links to them. These tests check that the three agree, and that every
link to MTL5 points at the tag this build fetches, so the links can't drift
from the code they describe.

With MTL5_SOURCE_DIR set to an MTL5 checkout at that tag, they also check
that the index lists exactly the example programs MTL5 has. CI's docs job sets
it, with a sparse checkout of MTL5's examples/ at the tag CMakeLists.txt fetches.

notebooks/README.md lists every notebook, guide and examples alike, and the
relative links in the index, the README and the notebooks must resolve.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = REPO / "notebooks"
# docs/conf.py mirrors notebooks/ here at the start of every build; the copy is
# git-ignored, so a fresh checkout doesn't have it.
SITE_NOTEBOOKS = REPO / "docs" / "notebooks"
EXAMPLES = NOTEBOOK_DIR / "examples"
INDEX = REPO / "docs" / "examples" / "index.md"
README = NOTEBOOK_DIR / "README.md"
NOTEBOOKS = sorted(EXAMPLES.glob("*.ipynb"))
ALL_NOTEBOOKS = sorted([*NOTEBOOK_DIR.glob("*.ipynb"), *NOTEBOOKS])

LINK = re.compile(
    r"https://github\.com/stillwater-sc/mtl5/(?:blob|tree)/([^/\s)]+)/examples/?([^\s)]*)"
)
ROW = re.compile(r"^\| \[`([^`]+\.cpp)`\]\(https://github\.com/[^)]*\) \| .+ \|$")
TABLE_HEADER = "| MTL5 example | Here |"
# Any line that names an MTL5 example the way a table row does.
ROW_START = re.compile(r"^\s*\|\s*\[`[^`]*\.cpp`\]")
# A Markdown link's target, with an optional "title", and a reference-style
# link's definition ([name]: target).
MD_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)")
MD_REF = re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)>?", re.MULTILINE)
README_ROW = re.compile(r"^\| `([^`]+\.ipynb)` \|", re.MULTILINE)


def mtl5_tag() -> str:
    """The MTL5 tag CMakeLists.txt fetches."""
    cmake = (REPO / "CMakeLists.txt").read_text(encoding="utf-8")
    block = re.search(r"FetchContent_Declare\(\s*mtl5\b(.*?)\)", cmake, re.DOTALL)
    assert block, "no FetchContent_Declare(mtl5 ...) in CMakeLists.txt"
    tag = re.search(r"GIT_TAG\s+(\S+)", block.group(1))
    assert tag, "the mtl5 FetchContent block has no GIT_TAG"
    return tag.group(1)


def index_text() -> str:
    return INDEX.read_text(encoding="utf-8")


def table_span(lines: list[str], header: str) -> range:
    """The line numbers of the body rows of the Markdown table under ``header``."""
    start = lines.index(header)
    assert lines[start + 1].startswith("| ---"), f"no separator under {header!r}"
    end = start + 2
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return range(start + 2, end)


def table_lines(text: str, header: str) -> list[str]:
    """The body rows of the Markdown table under ``header``."""
    lines = text.splitlines()
    return [lines[i] for i in table_span(lines, header)]


def parse_rows(lines: list[str]) -> list[str]:
    """The MTL5 program of each row. A row the pattern can't read is an error,
    never a row silently dropped from every check below."""
    rows = []
    for line in lines:
        m = ROW.match(line)
        assert m, f"the index has a table row these tests can't parse: {line!r}"
        rows.append(m.group(1))
    return rows


def index_rows() -> list[str]:
    return parse_rows(table_lines(index_text(), TABLE_HEADER))


def rows_outside_the_table(text: str) -> list[str]:
    """Example rows that are not in the table under TABLE_HEADER, which every
    check reads: a second table, or a row after a break in the first, would be
    skipped by all of them."""
    lines = text.splitlines()
    table = table_span(lines, TABLE_HEADER)
    return [line for i, line in enumerate(lines) if ROW_START.match(line) and i not in table]


def notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_there_are_example_notebooks():
    assert NOTEBOOKS, "expected notebooks under notebooks/examples/"


def test_toctree_lists_exactly_the_notebooks():
    toctree = re.findall(r"^\.\./notebooks/examples/(\S+)$", index_text(), re.MULTILINE)
    assert sorted(toctree) == sorted(p.stem for p in NOTEBOOKS)


def test_index_lists_each_mtl5_example_once():
    rows = index_rows()
    assert rows, "the index has no table of MTL5 examples"
    duplicates = sorted({r for r in rows if rows.count(r) > 1})
    assert not duplicates, f"listed more than once: {duplicates}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_names_and_links_its_sources(path: Path):
    nb = notebook(path)
    sources = nb["metadata"].get("mtl5_examples")
    assert sources, f"{path.name}: metadata has no mtl5_examples"

    rows = set(index_rows())
    missing = [s for s in sources if s not in rows]
    assert not missing, f"{path.name}: not in the index's table: {missing}"

    # The index row of each source points at this notebook.
    for source in sources:
        row = re.search(rf"^\| \[`{re.escape(source)}`\].*$", index_text(), re.MULTILINE)
        assert f"examples/{path.name}" in row.group(0), (
            f"the index row for {source} doesn't link to {path.name}"
        )

    intro = "".join(nb["cells"][0]["source"])
    linked = {m.group(2) for m in LINK.finditer(intro)}
    assert set(sources) <= linked, f"{path.name}: first cell doesn't link {set(sources) - linked}"


@pytest.mark.parametrize("path", [INDEX, *NOTEBOOKS], ids=lambda p: p.relative_to(REPO).as_posix())
def test_mtl5_links_use_the_fetched_tag(path: Path):
    tag = mtl5_tag()
    tags = {m.group(1) for m in LINK.finditer(path.read_text(encoding="utf-8"))}
    assert tags, f"{path.name} has no links to MTL5's examples"
    assert tags == {tag}, f"{path.name} links MTL5 at {sorted(tags)}, but the build fetches {tag}"


def test_index_matches_an_mtl5_checkout():
    root = os.environ.get("MTL5_SOURCE_DIR")
    if not root:
        pytest.skip("set MTL5_SOURCE_DIR to an MTL5 checkout to compare the index against it")
    examples = Path(root) / "examples"
    programs = sorted(p.relative_to(examples).as_posix() for p in examples.rglob("*.cpp"))
    assert sorted(index_rows()) == programs


def test_an_unparsable_index_row_fails_loudly():
    good = (
        "| [`intro/hello_mtl5.cpp`](https://github.com/stillwater-sc/mtl5/blob/v5.28.0/"
        "examples/intro/hello_mtl5.cpp) | [Basics](../notebooks/examples/basics.ipynb) |"
    )
    assert parse_rows([good]) == ["intro/hello_mtl5.cpp"]
    for bad in (
        good.replace("[`intro", "[ `intro"),  # a stray space
        good.replace(".cpp`]", ".cc`]"),  # not a .cpp
        good.rsplit(" | ", 1)[0],  # no second column
    ):
        with pytest.raises(AssertionError, match="can't parse"):
            parse_rows([bad])


def test_every_index_table_row_is_parsed():
    lines = table_lines(index_text(), TABLE_HEADER)
    assert len(index_rows()) == len(lines) > 0


def test_no_example_row_lies_outside_the_table():
    assert rows_outside_the_table(index_text()) == []


def test_a_row_after_the_table_is_found():
    row = "| [`a/b.cpp`](https://github.com/x) | here |"
    later = "| [`c/d.cpp`](https://github.com/x) | there |"
    text = f"{TABLE_HEADER}\n| --- | --- |\n{row}\n\nProse.\n\n{later}\n"
    assert table_lines(text, TABLE_HEADER) == [row]
    assert rows_outside_the_table(text) == [later]


def test_a_copy_of_a_table_row_after_the_table_is_found():
    # By position, not text: a row identical to one in the table is still outside it.
    row = "| [`a/b.cpp`](https://github.com/x) | here |"
    text = f"{TABLE_HEADER}\n| --- | --- |\n{row}\n\nProse.\n\n{row}\n"
    assert rows_outside_the_table(text) == [row]


def readme_rows() -> list[str]:
    return README_ROW.findall(README.read_text(encoding="utf-8"))


def test_readme_lists_every_notebook_once():
    listed = readme_rows()
    on_disk = [p.relative_to(NOTEBOOK_DIR).as_posix() for p in ALL_NOTEBOOKS]
    duplicates = sorted({r for r in listed if listed.count(r) > 1})
    assert not duplicates, f"notebooks/README.md lists more than once: {duplicates}"
    assert sorted(set(on_disk) - set(listed)) == [], "notebooks missing from notebooks/README.md"
    assert sorted(set(listed) - set(on_disk)) == [], "notebooks/README.md lists missing files"


def relative_links(text: str) -> list[str]:
    """Markdown link targets that are paths, without their #fragment."""
    found = [*MD_LINK.findall(text), *MD_REF.findall(text)]
    targets = (t.split("#", 1)[0] for t in found)
    return [t for t in targets if t and not re.match(r"[a-z][a-z0-9+.-]*:", t)]


def test_relative_links_ignore_urls_and_fragments():
    text = "[a](x.ipynb) [b](https://e.org/y) [c](#top) [d](../z.md#s) [e](mailto:m)"
    assert relative_links(text) == ["x.ipynb", "../z.md"]


def test_relative_links_include_titled_and_reference_links():
    text = '[a](x.ipynb "A title") [b](<y.md>)\n\n[c]: z.ipynb\n   [d]: https://e.org/w\n'
    assert relative_links(text) == ["x.ipynb", "y.md", "z.ipynb"]


def markdown_of(path: Path) -> str:
    if path.suffix != ".ipynb":
        return path.read_text(encoding="utf-8")
    cells = notebook(path)["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def copied_to_the_site(relative: Path) -> bool:
    """Whether docs/conf.py's _copy_notebooks copies notebooks/<relative>: the
    top-level notebooks, the example notebooks and data/, nothing else."""
    parts = relative.parts
    if parts and parts[0] == "data":
        return True
    notebook = relative.suffix == ".ipynb"
    return notebook and (len(parts) == 1 or (len(parts) == 2 and parts[0] == "examples"))


def link_source(page: Path, target: str) -> Path:
    """The committed file a relative link reaches: a link into the site's copy of
    the notebooks reaches the file it was copied from, if the build copies it."""
    resolved = Path(os.path.normpath(page.parent / target))
    if resolved.is_relative_to(SITE_NOTEBOOKS):
        relative = resolved.relative_to(SITE_NOTEBOOKS)
        if copied_to_the_site(relative):
            return NOTEBOOK_DIR / relative
    return resolved


def test_a_link_into_the_site_copy_reaches_the_committed_notebook():
    reached = link_source(INDEX, "../notebooks/examples/basics.ipynb")
    assert reached == NOTEBOOK_DIR / "examples" / "basics.ipynb"
    assert link_source(INDEX, "../guide/index.md") == REPO / "docs" / "guide" / "index.md"
    data = link_source(INDEX, "../notebooks/data/README.md")
    assert data == NOTEBOOK_DIR / "data" / "README.md"


@pytest.mark.parametrize(
    "target",
    ["../notebooks/README.md", "../notebooks/examples/README.md", "../notebooks/a/b/c.ipynb"],
)
def test_a_link_to_a_file_the_build_does_not_copy_stays_broken(target: str):
    # notebooks/README.md exists, but the site has no copy of it.
    assert not link_source(INDEX, target).exists()


@pytest.mark.parametrize(
    "path", [INDEX, README, *ALL_NOTEBOOKS], ids=lambda p: p.relative_to(REPO).as_posix()
)
def test_relative_links_resolve(path: Path):
    links = relative_links(markdown_of(path))
    broken = [t for t in links if not link_source(path, t).exists()]
    assert not broken, f"{path.relative_to(REPO)} links to missing files: {broken}"
