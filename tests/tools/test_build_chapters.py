"""One source makes the notebook, the page, the script, and the library files."""

import json
import runpy
import shutil

import pytest

from tools import build_chapters as build


def add_chapter(course, chapter, edit, export="flowworld/flow/triple.py", needs='["ch02"]'):
    """Copy chapter 02 as a chapter 03 with its own library file."""
    new = course / "chapters" / "ch03_next"
    shutil.copytree(chapter, new)
    edit(new / "chapter.toml", 'id = "ch02"', 'id = "ch03"')
    edit(new / "chapter.toml", 'slug = "sample"', 'slug = "next"')
    edit(new / "chapter.toml", "needs = []", f"needs = {needs}")
    edit(new / "chapter.toml", "flowworld/flow/double.py", export)
    edit(new / "main.py", "flowworld/flow/double.py", export)
    return new


def test_every_view_is_made_and_the_script_runs(chapter, course, capsys):
    notebook = json.loads((chapter / "main.ipynb").read_text(encoding="utf-8"))
    assert [c["cell_type"] for c in notebook["cells"]].count("code") == 4  # with the setup
    assert not any(c.get("outputs") for c in notebook["cells"])
    page = (chapter / "README.md").read_text(encoding="utf-8")
    assert "```python\nprint(double(3))\n```" in page and page.startswith("<!-- Generated")
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(chapter / "summary.py"), run_name="__main__")
    assert not stop.value.code
    assert capsys.readouterr().out == "42\n"
    library = (course / "flowworld/flow/double.py").read_text(encoding="utf-8")
    assert "def double(x):" in library and "def main" not in library


def test_building_twice_changes_nothing(course):
    assert build.stale(build.render_all(course), course) == []


@pytest.mark.parametrize("name", ["main.ipynb", "exercises.ipynb", "README.md", "summary.py"])
def test_check_finds_a_file_edited_by_hand(chapter, course, name, capsys):
    path = chapter / name
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "\n# edited by hand\n", encoding="utf-8")
    assert build.main(["--check", "--root", str(course)]) == 1
    assert name in capsys.readouterr().out


def test_results_are_quoted_with_a_link_or_say_not_yet_measured(chapter, course):
    page = (chapter / "README.md").read_text(encoding="utf-8")
    assert "[0.9 to 0.95](../../results/ch02-laptop.json)" in page
    (course / "results/ch02-laptop.json").unlink()
    page = build.render_all(course)[chapter / "README.md"]
    assert "our run was not yet measured." in page


def test_what_changed_box_shows_only_new_lines(chapter, course, edit):
    new = add_chapter(course, chapter, edit)
    edit(new / "main.py", '"export=flowworld/flow/triple.py"', '"compare=ch02:double"')
    edit(new / "chapter.toml", 'exports = ["flowworld/flow/triple.py"]', "exports = []")
    edit(new / "main.py", "return x + x", "return 2 * x")
    page = build.render_all(course)[new / "README.md"]
    assert "**What changed** compared with `double` in chapter 02" in page
    assert "-    return x + x\n+    return 2 * x" in page


def test_comparing_with_something_unknown_stops(chapter, course, edit):
    edit(chapter / "main.py", '"summary", "export', '"compare=ch01:double", "summary", "export')
    with pytest.raises(build.BuildError, match="ch01"):
        build.render_all(course)


def test_a_library_file_has_one_owner(chapter, course, edit):
    add_chapter(course, chapter, edit, export="flowworld/flow/double.py")
    with pytest.raises(build.BuildError, match="ch02_sample and ch03_next"):
        build.render_all(course)


@pytest.mark.parametrize("path", ["flowworld/core/x.py", "flowworld/world/x.py", "elsewhere/x.py"])
def test_chapters_cannot_write_into_other_folders(chapter, course, edit, path):
    edit(chapter / "main.py", "flowworld/flow/double.py", path)
    edit(chapter / "chapter.toml", "flowworld/flow/double.py", path)
    with pytest.raises(build.BuildError, match="x.py"):
        build.render_all(course)


def test_exports_match_the_chapter_record(chapter, course, edit):
    edit(chapter / "chapter.toml", 'exports = ["flowworld/flow/double.py"]', "exports = []")
    with pytest.raises(build.BuildError, match="exports"):
        build.render_all(course)


def test_a_file_may_import_only_from_chapters_it_needs(chapter, course, edit):
    new = add_chapter(course, chapter, edit)
    line = "from flowworld.flow.double import double as d\n\n\n"
    edit(new / "main.py", "def double(x):", line + "def double(x):")
    build.render_all(course)
    edit(new / "chapter.toml", 'needs = ["ch02"]', "needs = []")
    with pytest.raises(build.BuildError, match="ch02"):
        build.render_all(course)


def test_reading_time_date_and_folded_quiz_are_filled_in(chapter):
    page = (chapter / "README.md").read_text(encoding="utf-8")
    assert "in 5 minutes, checked on 2026-12-25" in page
    assert "**Question 1.** What is 4 doubled?\n\n- A. 6\n- B. 8\n- C. 16\n" in page
    assert "<summary>Show the answer</summary>\n\n**B.** 4 + 4 = 8." in page
    assert "{{" not in page
