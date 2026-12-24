"""A small complete course in a temporary folder. Each test may break its own copy."""

import shutil
from pathlib import Path

import pytest

from tools import build_chapters

COURSE = Path(__file__).parent / "fixtures" / "course"


@pytest.fixture
def course(tmp_path):
    root = tmp_path / "course"
    shutil.copytree(COURSE, root)
    build_chapters.write(build_chapters.render_all(root), root)
    return root


@pytest.fixture
def chapter(course):
    return course / "chapters" / "ch02_sample"


@pytest.fixture
def edit():
    """Replace text in a file, and make sure that the text was really there."""

    def change(path, old, new):
        text = path.read_text(encoding="utf-8")
        assert old in text, f"{old!r} is not in {path.name}"
        path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")

    return change
