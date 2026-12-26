"""Shared cards are checked, and shown in one table per tier."""

import json
import shutil

import pytest

from tests.capstone.test_report_card import ROOT, card
from tools.check_leaderboard import main


@pytest.fixture
def board(tmp_path):
    folder = tmp_path / "leaderboard"
    folder.mkdir()
    shutil.copy(ROOT / "leaderboard" / "README.md", folder)
    return folder


def share(folder, place, content):
    path = folder / place
    path.parent.mkdir(exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


def test_the_page_of_this_project_is_up_to_date():
    assert main(["--check"]) == 0


def test_each_tier_has_its_own_table(board, capsys):
    share(board, "laptop/red-ball.json", card())
    share(board, "baseline/big-one.json", card(tier="baseline", reused_parts=["a | b"]))
    assert main(["--check"], board) == 1 and "tables are old" in capsys.readouterr().out
    assert main([], board) == 0
    page = (board / "README.md").read_text("utf-8")
    laptop, baseline = page.split("## The baseline tier")
    assert "[red-ball](laptop/red-ball.json) | 0.94 |" in laptop and "big-one" not in laptop
    assert "big-one" in baseline and "a   b" in baseline
    assert main(["--check"], board) == 0


@pytest.mark.parametrize(
    "place, content, word",
    [
        ("laptop/a.json", card(hours=20), "hours"),
        ("laptop/a.json", card(tier="baseline"), "baseline tier"),
        ("laptop/a.json", card(git_commit="0" * 40), "version of the code"),
        ("laptop/My World.json", card(), "small letters"),
        ("smoke/a.json", card(tier="smoke", hours=0.1), "folders"),
        ("laptop/a.json", "{", "JSON"),
    ],
)
def test_bad_cards_are_named(board, capsys, place, content, word):
    share(board, place, content)
    assert main([], board) == 1
    said = capsys.readouterr().out
    assert place in said and word in said
