"""The targets page and the failure gallery always match the files they come from."""

import json

import pytest

from tools import build_reference as ref


def test_pages_show_every_result_and_failure(course):
    pages = {p.name: text for p, text in ref.render(course).items()}
    targets, gallery = pages["targets.md"], pages["failure_gallery.md"]
    assert "| ch02 |" in targets and "0.9 to 0.95" in targets
    assert "a made-up machine for tests" in targets and "2026-12-25" in targets
    assert "Three instead of two" in gallery and "The answer is too large" in gallery
    assert "![The answer is too large](../chapters/ch02_sample/media/preview.png)" in gallery


def test_trials_are_never_shown_to_learners(course, edit):
    edit(course / "results/ch02-laptop.json", '"reference"', '"trial"')
    pages = {p.name: text for p, text in ref.render(course).items()}
    assert "0.95" not in pages["targets.md"] and "not yet measured" in pages["targets.md"]


def test_check_finds_an_old_page(course, edit, capsys):
    assert ref.main(["--root", str(course)]) == 0
    assert ref.main(["--check", "--root", str(course)]) == 0
    edit(course / "docs/targets.md", "0.95", "0.99")
    assert ref.main(["--check", "--root", str(course)]) == 1
    assert "targets.md" in capsys.readouterr().out


def test_the_front_page_gets_the_times_between_its_marks(course):
    assert course / "README.md" not in ref.render(course)  # it has no marks yet
    start, end = ref.TIME_MARKS
    (course / "README.md").write_text(f"before\n{start}\nold\n{end}\nafter\n", encoding="utf-8")
    text = ref.render(course)[course / "README.md"]
    assert text.startswith("before\n") and text.endswith("\nafter\n") and "old" not in text
    assert "Your own time" in text and "**Everything**" in text


@pytest.mark.parametrize("same_settings", [True, False])
def test_a_measured_time_counts_only_for_the_same_settings(same_settings):
    """After a change of the settings, the old time says nothing about the new run."""
    chapter = next(c for c in ref.load_chapters(ref.ROOT) if c.id == "ch02")
    result = json.loads((ref.ROOT / "results/ch02-t4.json").read_text(encoding="utf-8"))
    sha = ref.load_config(chapter.folder / "configs/laptop.toml").sha()
    assert result["settings_sha"] == sha
    with pytest.MonkeyPatch.context() as patch:
        changed = result if same_settings else result | {"settings_sha": "a" * 64}
        patch.setattr(ref, "read_result", lambda *_: changed)
        minutes, measured = ref.t4_minutes(chapter, ref.ROOT)
    assert measured == same_settings and minutes == (result["minutes"] if same_settings else None)


def test_times_are_easy_to_read():
    assert [ref.in_hours(x) for x in (1.1, 24, 60, 144.7)] == [
        "2 min",
        "24 min",
        "1 h",
        "2 h 25 min",
    ]


def test_the_capstone_has_a_long_run_and_chapter_00_has_none():
    rows = {row["number"]: row for row in ref.time_rows(ref.ROOT)}
    assert rows["00"]["t4"] == 0 and rows["21"]["t4"] > 300 and not rows["21"]["measured"]
    assert all(row["least"] < row["most"] for row in rows.values())
