"""A copy of the template names its gaps. Once it is filled in, it passes (FR-056)."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from flowworld.core.results import read_result, write_result
from tools.build_chapters import render_all, write
from tools.check_chapters import check_course

ROOT = Path(__file__).resolve().parents[2]
TEXT = (".py", ".toml")


def rewrite(folder, change):
    for path in folder.rglob("*"):
        if path.suffix in TEXT:
            text = change(path.read_text(encoding="utf-8"))
            path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def copy(course):
    """Steps 1 to 3 of templates/README.md, inside a small course with our real docs."""
    shutil.rmtree(course / "docs")
    shutil.copytree(ROOT / "docs", course / "docs")
    folder = course / "chapters" / "ch03_kites"
    shutil.copytree(ROOT / "templates" / "chapter", folder)
    rewrite(folder, lambda text: text.replace("chNN", "ch03").replace("my_topic", "kites"))
    return folder


def problems(copy):
    course = copy.parents[1]
    write(render_all(course), course)
    return [p.what for p in check_course(course) if p.where == "chapters/ch03_kites"]


def test_new_copy_lists_only_unfinished_text_and_missing_results(copy):
    found = problems(copy)
    files = {"main.py", "chapter.toml", "quiz.toml", "failures.toml", "exercises.py"}
    assert {name for name in files if f"unfinished text: TODO in {name}" in found} == files
    assert all("TODO" in p or "not yet measured" in p for p in found), found


def test_filled_copy_passes_and_its_run_works(copy, tmp_path):
    course = copy.parents[1]
    count = iter(range(1000))
    rewrite(copy, lambda text: re.sub(r"TODO\([^)]*\)", lambda _: f"Fly kite {next(count)}", text))
    sample = read_result("ch02-laptop", course / "results")
    for name in ("smoke", "laptop"):
        write_result({**sample, "id": f"ch03-{name}", "owner": "ch03"}, course / "results")
    assert problems(copy) == []

    command = [sys.executable, copy / "summary.py", "--config", copy / "configs/smoke.toml"]
    words = [*map(str, command), "--device", "cpu"]
    run = subprocess.run(words, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert (tmp_path / "runs" / "ch03" / "result.json").exists()
