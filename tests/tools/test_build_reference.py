"""The targets page and the failure gallery always match the files they come from."""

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
