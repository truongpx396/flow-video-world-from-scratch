"""Which report cards can be shared, for every tier, and what the page says about them."""

import copy
import json
from pathlib import Path

import pytest

from flowworld.capstone.report import SCHEMA, as_page, problems_of

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "specs/001-video-world-curriculum/contracts/report-card.schema.json"
SCORES = {
    "shape": 0.93, "steady": 0.9, "motion": 0.85, "speed_ratio": 1.02, "action": 0.94,
    "memory": 0.8, "drift": -0.02, "sync_ms": 60.0, "sync_ms_of_another_clip": 340.0,
}  # fmt: skip
CARD = {
    "schema_version": "1.0",
    "tier": "laptop",
    "world": "practice",
    "git_commit": "a" * 40,
    "settings_sha": "b" * 64,
    "seed": 0,
    "date": "2026-12-26",
    "hardware": {"device": "a laptop, mps", "count": 1, "memory_gb": 24},
    "hours": 11.5,
    "peak_memory_gb": 15.1,
    "cost_usd": 0,
    "reused_parts": [],
    "scores": SCORES,
    "play": {"fps": 14.2, "response_ms": 120.0, "steps": 2},
    "stages": [{"id": "data", "hours": 0.5}, {"id": "score", "hours": 0.2}],
}
GAME = {"tier": "pro", "world": "recorded_game", "scores": {"action": 0.8, "fvd": 210.0}}


def card(**changes) -> dict:
    """The good laptop card with some changes. `None` removes a part."""
    mine = copy.deepcopy(CARD) | changes
    return {name: value for name, value in mine.items() if value is not None}


def test_the_copy_in_the_library_equals_the_contract():
    assert json.loads(SCHEMA.read_text("utf-8")) == json.loads(CONTRACT.read_text("utf-8"))


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"tier": "smoke", "hours": 0.4, "scores": {}},  # its world is too bad for most scores
        {"tier": "baseline", "hours": 23.0, "cost_usd": 60},  # one of both limits is enough
        {"tier": "baseline", "hours": 30.0, "cost_usd": 45},
        GAME | {"hours": 49.0},
        GAME | {"hours": 80.0, "cost_usd": 290},
        {"reused_parts": ["FLUX autoencoder"]},
    ],
)
def test_good_cards(changes):
    assert problems_of(card(**changes)) == []


@pytest.mark.parametrize(
    "changes, word",
    [
        ({"hours": 12.5}, "hours"),
        ({"peak_memory_gb": 16.0}, "peak_memory_gb"),
        ({"scores": {**SCORES, "action": 1.2}}, "action"),
        ({"scores": {k: x for k, x in SCORES.items() if k != "action"}}, "action"),
        ({"date": "yesterday"}, "date"),
        ({"git_commit": "main"}, "git_commit"),
        ({"settings_sha": None}, "settings_sha"),
        ({"stages": [{"id": "magic", "hours": 1}]}, "stages"),
        ({"comment": "best world ever"}, "comment"),
        ({"tier": "smoke", "hours": 0.6}, "hours"),
        ({"tier": "baseline", "hours": 30.0, "cost_usd": 60}, "card"),
        ({"tier": "baseline", "hours": 30.0, "cost_usd": 0}, "card"),
        (GAME | {"world": "practice"}, "world"),
        (GAME | {"scores": {"action": 0.8}}, "fvd"),
        ({"world": "recorded_game"}, "world"),
    ],
)
def test_bad_cards(changes, word):
    problems = problems_of(card(**changes))
    assert problems and any(word in problem for problem in problems), problems


def test_the_page_shows_goals_and_problems():
    page = as_page(card(), [])
    assert "| 0.94 | at least 0.9, reached |" in page
    assert "at least 10, reached" in page and "cannot be shared" not in page
    slow = card(play={"fps": 4.0, "response_ms": 300.0, "steps": 2})
    page = as_page(slow, ["hours: 13 is greater than 12"])
    assert "**not reached**" in page and "- hours: 13 is greater than 12" in page


def test_the_smoke_tier_has_no_goals():
    page = as_page(card(tier="smoke", scores=SCORES | {"action": 0.1}), [])
    assert "reached" not in page
