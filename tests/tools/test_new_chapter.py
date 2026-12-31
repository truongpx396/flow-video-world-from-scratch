"""A contributor starts a chapter with one command, and learns what is still missing (US9)."""

import datetime
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from flowworld.core.results import read_result, write_result
from tools import build_chapters, new_chapter
from tools.check_chapters import SECTIONS, check_course

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def ours(course):
    """The small course with our real docs, because the template links to them."""
    shutil.rmtree(course / "docs")
    shutil.copytree(ROOT / "docs", course / "docs")
    return course


def start(course, *words):
    return new_chapter.main([*words, "--root", str(course)])


def problems(course, name="ch03_kites"):
    build_chapters.write(build_chapters.render_all(course), course)
    return [p.what for p in check_course(course) if p.where == f"chapters/{name}"]


def fill(folder):
    """Do what a contributor does: replace every TODO with a real text."""
    count = iter(range(1000))
    for path in (*folder.rglob("*.py"), *folder.rglob("*.toml")):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"TODO\([^)]*\)", lambda _: f"Fly kite {next(count)}", text)
        path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def filled(ours):
    """A finished chapter, with its text and its measured results."""
    assert start(ours, "ch03", "kites", "--title", "Fly a kite") == 0
    fill(ours / "chapters" / "ch03_kites")
    sample = read_result("ch02-laptop", ours / "results")
    for name in ("smoke", "laptop"):
        write_result({**sample, "id": f"ch03-{name}", "owner": "ch03"}, ours / "results")
    return ours


def test_makes_a_folder_with_the_right_names(ours):
    assert start(ours, "ch12", "kites", "--title", "Fly a kite") == 0
    folder = ours / "chapters" / "ch12_kites"
    record = tomllib.loads((folder / "chapter.toml").read_text(encoding="utf-8"))
    assert (record["id"], record["slug"], record["title"]) == ("ch12", "kites", "Fly a kite")
    assert (record["part"], record["slice"], record["status"]) == ("III", 3, "draft")
    assert record["last_checked"] == datetime.date.today()
    assert "# Chapter 12: Fly a kite" in (folder / "README.md").read_text(encoding="utf-8")
    assert (ours / "flowworld" / "models" / "kites.py").exists()
    for path in (*folder.rglob("*.py"), *folder.rglob("*.toml")):
        assert not re.search(r"NN|my_topic", path.read_text(encoding="utf-8")), path


def test_a_new_chapter_fails_and_every_missing_part_is_named(ours, capsys):
    start(ours, "ch03", "kites")
    shown = capsys.readouterr().out
    found = problems(ours)
    assert found and all(problem in shown for problem in found)
    main = next(p for p in found if "TODO in main.py" in p)
    empty = set(SECTIONS) - {"Check yourself", "Exercises", "Feedback"}  # the template fills these
    assert all(part in main for part in {"title", "section 1", "section 2", *empty}), main
    for name in ("chapter.toml", "quiz.toml", "failures.toml", "exercises.py", "solutions.py"):
        assert f"unfinished text: TODO in {name}" in found
    assert "runs: ch03-laptop is not yet measured" in found
    kinds = ("unfinished text: TODO in ", "runs: ch03-")
    assert all(p.startswith(kinds) for p in found), found  # TODO is not a term to explain


def test_a_filled_chapter_passes_and_its_run_works(filled, tmp_path):
    assert problems(filled) == []
    folder = filled / "chapters" / "ch03_kites"
    command = [sys.executable, folder / "summary.py", "--config", folder / "configs/smoke.toml"]
    words = [*map(str, command), "--device", "cpu"]
    run = subprocess.run(words, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "runs" / "ch03" / "result.json").exists()


def test_a_removed_quiz_is_named(filled):
    assert problems(filled) == []
    (filled / "chapters" / "ch03_kites" / "quiz.toml").unlink()
    found = [p.what for p in check_course(filled) if p.where == "chapters/ch03_kites"]
    assert "missing file: quiz.toml" in found


def test_a_removed_text_description_is_named(filled):
    source = filled / "chapters" / "ch03_kites" / "main.py"
    text = source.read_text(encoding="utf-8")
    assert "](media/preview.png)" in text
    text = re.sub(r"!\[[^\]]*\]\(media/preview.png\)", "![](media/preview.png)", text)
    source.write_text(text, encoding="utf-8", newline="\n")
    assert "the picture media/preview.png needs a text description" in problems(filled)


@pytest.mark.parametrize(
    ("words", "message"),
    [
        (("chapter3", "kites"), "such as ch05"),
        (("appC", "kites"), "no template for an appendix"),
        (("ch22", "kites"), "Chapter Map"),
        (("ch03", "My-Kites"), "small letters"),
        (("ch03", "class"), "small letters"),
        (("ch02", "kites"), "ch02_sample already has this number"),
        (("ch03", "kites", "--title", 'Say "hi"'), "title"),
    ],
)
def test_a_mistake_changes_nothing(ours, capsys, words, message):
    before = sorted(ours.rglob("*"))
    assert start(ours, *words) == 2
    assert message in capsys.readouterr().out
    assert sorted(ours.rglob("*")) == before


def test_never_writes_over_a_library_file(ours, capsys):
    path = ours / "flowworld" / "models" / "kites.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("mine = 1\n", encoding="utf-8")
    assert start(ours, "ch03", "kites") == 2
    assert "flowworld/models/kites.py exists" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == "mine = 1\n"


def test_a_course_that_cannot_be_built_stays_as_it_was(ours, capsys):
    record = ours / "chapters" / "ch02_sample" / "chapter.toml"
    text = record.read_text(encoding="utf-8").replace("flow/double.py", "flow/other.py")
    record.write_text(text, encoding="utf-8")
    assert start(ours, "ch03", "kites") == 2
    assert "ch02_sample" in capsys.readouterr().out
    assert not (ours / "chapters" / "ch03_kites").exists()
