"""The checker accepts a complete chapter, and names what is missing from a broken one."""

import datetime
import re

import pytest

from tools.build_chapters import render_all, write
from tools.check_chapters import check_course, main

TODAY = datetime.date(2026, 12, 31)


def problems(course, rebuild=True):
    if rebuild:
        write(render_all(course), course)
    return [str(p) for p in check_course(course, today=TODAY)]


def test_the_sample_course_is_fine(course):
    assert problems(course) == []


@pytest.mark.parametrize(
    "name",
    [
        "quiz.toml",
        "failures.toml",
        "exercises.py",
        "solutions.py",
        "configs/smoke.toml",
        "configs/laptop.toml",
        "tests/test_correct.py",
        "tests/test_smoke.py",
        "tests/test_tiny_batch.py",
    ],
)
def test_a_missing_file_is_named(course, chapter, name):
    (chapter / name).unlink()
    assert any(name in p and "ch02" in p for p in problems(course))


@pytest.mark.parametrize(
    "heading",
    [
        "What you will make",
        "At a glance",
        "Break it on purpose",
        "Common problems",
        "In real models",
        "Scale-up path",
        "Recap",
        "Check yourself",
        "Exercises",
        "Further reading",
        "Feedback",
    ],
)
def test_a_missing_section_is_named(course, chapter, edit, heading):
    edit(chapter / "main.py", f"# ## {heading}\n", "# ## Something else\n")
    assert any(heading in p for p in problems(course))


LONG = "This sentence goes on " + "and on " * 20 + "until nobody remembers how it started."


@pytest.mark.parametrize(
    "old, new, named",
    [
        ("**In one sentence:** We", "We", "In one sentence"),
        ("**Everyday analogy:** Two", "Two", "Everyday analogy"),
        ("We double a number and check", "We " + "really " * 30 + "check", "30 words"),
        ("- We checked it by hand.\n# ", "", "5 points"),
        ("| 0 | The input is 0 | Try another number |\n", "\n", "3 rows"),
        ("**Expected output:** `6`", "It works.", "Expected output"),
        ("[an open model](https://example.org/model.py)", "an open model", "In real models"),
        ("- [Third topic](../../docs/resources.md#3-third-topic)", "", "3 links"),
        ("![A short line next to a line that is twice as long]", "![]", "text description"),
        ("To double a number", LONG + " To double a number", "35 words"),
        ("To double a number", "A GPT and a GPT double. To double a number", "GPT"),
        ("Now try it with the number from the example.", "", "explanation before"),
        ("(../../docs/feedback.md)", "(../../docs/nothing.md)", "nothing.md"),
        ("#3-third-topic", "#4-other-topic", "4-other-topic"),
        ("By hand: 3 + 3 = 6.", "By hand: 3 + 3 = 6. TODO(write more)", "TODO"),
        ("print(double(3))", 'print(double(3), "#123456")', "#123456"),
        ("print(double(3))", "\n".join(f"a{i} = {i}" for i in range(41)), "40 lines"),
        ("{{quiz}}", "The questions are in a file.", "{{quiz}}"),
        ("{{last_checked}}", "today", "{{last_checked}}"),
        ("By hand:", "[Sound](media/a.wav). By hand:", "a.wav"),
    ],
)
def test_broken_text_is_found(course, chapter, edit, old, new, named):
    edit(chapter / "main.py", old, new)
    assert any(named in p for p in problems(course)), problems(course)


def test_a_sound_with_a_visual_is_fine(course, chapter, edit):
    (chapter / "media/a.wav").write_bytes(b"RIFF")
    edit(
        chapter / "main.py",
        "By hand:",
        "[Sound](media/a.wav) ![Waveform with one loud impact](media/preview.png) By hand:",
    )
    assert problems(course) == []


@pytest.mark.parametrize(
    "old, new, named",
    [
        ('"Double a number", ', "", "goals"),
        ('"Double a number"', '"The number"', "goals"),
        ('ideas = ["doubling"]', 'ideas = ["tripling"]', "tripling"),
        ('ideas = ["doubling"]', 'ideas = ["a", "b", "c", "d", "e", "f"]', "at most 5"),
        ('part = "I"', 'part = "II"', "part"),
        ('id = "ch02"', 'id = "ch07"', "id"),
        ('status = "ready"', 'status = "done"', "status"),
        ('laptop = "required"', 'laptop = "maybe"', "tracks"),
        ("starts_from = []", 'starts_from = ["ch01/net"]', "ch01/net"),
        ('"3. Third topic"', '"9. No topic"', "9. No topic"),
        ('real_model_links = ["https://example.org/model.py"]', "real_model_links = []", "real"),
        ('result = "ch02-laptop"', 'result = "ch02-other"', "not yet measured"),
        ("last_checked = 2026-12-25", "last_checked = 2026-05-01", "6 months"),
        ("needs = []", 'needs = ["ch02"]', "needs"),
        ("slice = 1", 'slice = 1\nmood = "good"', "mood"),
    ],
)
def test_a_broken_record_is_found(course, chapter, edit, old, new, named):
    edit(chapter / "chapter.toml", old, new)
    if named == "6 months":
        edit(chapter / "chapter.toml", 'status = "ready"', 'status = "released"')
    assert any(named in p for p in problems(course)), problems(course)


@pytest.mark.parametrize(
    "name, old, new, named",
    [
        ("quiz.toml", "answer = 2", "answer = 4", "answer"),
        ("quiz.toml", 'explanation = "4 + 4 = 8."', "", "explanation"),
        ("failures.toml", 'loss_looks = "normal"', 'loss_looks = "odd"', "loss_looks"),
        ("failures.toml", 'fix = "Add the number to itself."', "", "fix"),
        ("failures.toml", 'preview = "media/preview.png"', 'preview = "media/no.png"', "no.png"),
        ("quiz.toml", '"4 + 4 = 8."', '"TODO"', "TODO in quiz.toml"),
        ("exercises.py", "(stretch)", "(hard)", "stretch"),
    ],
)
def test_other_broken_files_are_found(course, chapter, edit, name, old, new, named):
    edit(chapter / name, old, new)
    assert any(named in p for p in problems(course)), problems(course)


def test_links_to_chapters_that_are_not_released(course, chapter, edit):
    edit(course / "README.md", "Start with", "See [chapter 2](chapters/ch02_sample/README.md).")
    assert any("not released" in p for p in problems(course))
    edit(chapter / "chapter.toml", 'status = "ready"', 'status = "released"')
    assert problems(course) == []


PAGES = ["README.md", "docs/feedback.md", "appendices/appA_sample/README.md"]


@pytest.mark.parametrize("page", PAGES)
def test_other_learner_pages_are_checked_too(course, page):
    path = course / page
    path.write_text(path.read_text() + f"\n{LONG}\n\n![](x.png)\n")
    found = [p for p in problems(course) if p.startswith(page)]
    assert any("35 words" in p for p in found) and any("text description" in p for p in found)


def test_a_draft_lists_its_gaps_but_does_not_fail(course, chapter, edit, capsys):
    (chapter / "quiz.toml").unlink()
    assert main(["--root", str(course)]) == 1
    edit(chapter / "chapter.toml", 'status = "ready"', 'status = "draft"')
    capsys.readouterr()
    assert main(["--root", str(course)]) == 0
    assert re.search(r"draft.*quiz\.toml", capsys.readouterr().out)
    assert main(["--strict", "--root", str(course)]) == 1
