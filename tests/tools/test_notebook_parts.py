"""Every notebook has a menu, a setup cell, and links that work outside the project."""

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from tools import notebook_parts as parts
from tools.notebook_parts import COLAB, GITHUB, KAGGLE, RAW, Entry

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted(ROOT.glob("chapters/*/*.ipynb"))


def course(*status):
    """Three chapters and an appendix."""
    names = ["chapters/ch00_a", "chapters/ch01_b", "chapters/ch02_c", "appendices/appA_d"]
    groups = ["0", "0", "I", "appendix"]
    rows = zip(names, "abcd", groups, status or ["draft"] * 4, strict=True)
    return [Entry(*row) for row in rows]


def markdown(path):
    """All text of a notebook, without code."""
    cells = json.loads(path.read_text("utf-8"))["cells"]
    text = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    return re.sub(r"^\s*```.*?^\s*```|`[^`\n]*`", "", text, flags=re.S | re.M)


def test_the_first_and_last_chapters_have_one_neighbor():
    entries = course()
    first = parts.steps(entries, entries[0], exercises=True, on_exercises=False)
    assert "←" not in first and "[Chapter 01]" in first and first.endswith("→")
    last = parts.steps(entries, entries[2], exercises=True, on_exercises=False)
    assert "← [Chapter 01]" in last and "→" not in last


def test_the_exercises_lead_back_to_their_chapter_and_to_the_solutions():
    entries = course()
    line = parts.steps(entries, entries[1], exercises=False, on_exercises=True)
    assert line.startswith(f"← [Chapter 01]({COLAB}chapters/ch01_b/main.ipynb)")
    assert f"[Solutions]({GITHUB}chapters/ch01_b/solutions.py)" in line


def test_the_menu_lists_everything_once_and_marks_this_chapter():
    entries = course()
    text = parts.menu(entries, entries[1])
    assert "- **01 b**\n" in text and "ch01_b" not in text
    assert f"[00 a]({COLAB}chapters/ch00_a/main.ipynb)" in text
    assert f"[Kaggle]({KAGGLE}chapters/ch00_a/main.ipynb)" in text
    assert f"[A d]({GITHUB}appendices/appA_d/README.md)" in text
    assert text.index("**Start**") < text.index("**Part I.") < text.index("**Appendices")


def test_a_released_chapter_never_links_to_an_unfinished_one():
    entries = course("released", "released", "draft", "ready")
    text = parts.menu(entries, entries[1])
    text += parts.steps(entries, entries[1], exercises=True, on_exercises=False)
    assert "ch00_a" in text and "ch02_c" not in text and "appA_d" not in text
    assert "02 c (coming)" in text and "Chapter 02 (coming) →" in text


def test_links_get_full_addresses_but_code_does_not_change():
    here = course()[1]
    text = "![x](media/x.png) [y](../../docs/y.md#z) [w](https://w.org) [top](#top) `[a](b)`"
    found = parts.full_links(text, here)
    assert f"![x]({RAW}chapters/ch01_b/media/x.png)" in found
    assert f"[y]({GITHUB}docs/y.md#z)" in found
    assert found.endswith("[w](https://w.org) [top](#top) `[a](b)`")
    code = "```python\nf[a](b)\n```"
    assert parts.full_links(code, here) == code


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_every_link_of_every_notebook_leads_to_a_file(path):
    links = re.findall(r"\]\(([^)\s]+)\)", markdown(path))
    assert links
    for link in links:
        assert re.match(r"https?://|#", link), f"does not work on Colab: {link}"
        for base in (KAGGLE, COLAB, GITHUB, RAW):  # Kaggle first: it contains the GitHub address
            if link.startswith(base):
                assert (ROOT / link.removeprefix(base).split("#")[0]).is_file(), link
                break


def test_there_are_two_notebooks_for_each_chapter():
    assert len(NOTEBOOKS) == 2 * len(list(ROOT.glob("chapters/*/main.py")))


def run_setup(monkeypatch, tmp_path, returncode=0):
    """Run the setup cell without internet. Returns its commands and the new search path."""
    commands, path = [], []
    folder = tmp_path / "course"

    def run(command, **options):
        commands.append(command)
        if command[0] == "git" and not returncode:
            folder.mkdir()
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("sys.path", path)
    monkeypatch.chdir(tmp_path)
    source = parts.SETUP.replace('"/tmp/flow-video-world"', repr(str(folder)))
    exec(compile(source, "setup", "exec"), {})
    return commands, path


@pytest.fixture
def at_home(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)


def test_the_setup_does_nothing_on_your_own_computer(at_home, monkeypatch, tmp_path, capsys):
    assert run_setup(monkeypatch, tmp_path) == ([], [])
    assert Path.cwd() == tmp_path.resolve() and capsys.readouterr().out == ""


@pytest.mark.parametrize("name", ["COLAB_RELEASE_TAG", "KAGGLE_KERNEL_RUN_TYPE"])
def test_the_setup_downloads_the_course_in_the_cloud(at_home, monkeypatch, tmp_path, name):
    monkeypatch.setenv(name, "yes")
    commands, path = run_setup(monkeypatch, tmp_path)
    assert [command[0] == "git" for command in commands] == [True, False]
    assert path == [str(tmp_path / "course")]
    assert Path.cwd() == (tmp_path / "course").resolve()


def test_the_setup_says_when_the_download_fails(at_home, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "yes")
    with pytest.raises(SystemExit, match="Internet"):
        run_setup(monkeypatch, tmp_path, returncode=1)


def test_the_setup_installs_only_packages_of_the_project():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    known = {re.split(r"[^\w-]", package)[0] for package in project["dependencies"]}
    installed = set(json.loads(re.search(r"packages = (\[.*\])", parts.SETUP)[1]))
    assert installed == known - {"torch", "numpy", "pillow", "matplotlib"}  # Colab has these
