"""The handbook covers what the spec promises: ten patterns (FR-048) and six guides (FR-050)."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
PATTERNS = (
    "Memorize one small batch first",
    "Test against a trusted version",
    "Change one thing at a time",
    "Look at samples, not only at the loss",
    "Save compressed clips once and reuse them",
    "Estimate the cost before you train",
    "Make it correct, then measure, then make it fast",
    "Try ideas at small scale first",
    "Prove that nothing leaks from the future",
    "Keep settings, data, and checkpoints together",
)
GUIDES = (
    "Should I compress the video first?",
    "How do I feed in control?",
    "Whole clip or step by step?",
    "How to need fewer steps",
    "How to add sound to a video model",
    "Build from scratch, or tune a finished model?",
)


def parts(name):
    """{title: text} of a page."""
    pieces = re.split(r"^## (.+)$", (DOCS / name).read_text(encoding="utf-8"), flags=re.M)
    return dict(zip(pieces[1::2], pieces[2::2], strict=True))


@pytest.mark.parametrize("title", PATTERNS)
def test_the_ten_patterns_are_there(title):
    assert title in parts("patterns.md")


def test_every_pattern_has_all_its_points():
    points = ("Problem", "Pattern", "Where it is used", "Measured benefit", "When not to use it")
    for title, text in parts("patterns.md").items():
        assert all(f"- **{point}**: " in text for point in points), title


@pytest.mark.parametrize("title", GUIDES)
def test_the_six_guides_are_there(title):
    assert len(parts("decisions.md")[title].split()) > 100
