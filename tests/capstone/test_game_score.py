"""The score of a recorded game: can the buttons be read back from the picture?"""

import numpy as np
import pytest
import torch

from flowworld.capstone.game_score import (
    ButtonReader,
    action_score,
    grade_buttons,
    train_reader,
    walks_of,
)
from flowworld.capstone.tiers import COMING, load_tier
from flowworld.cli.main import main

LEFT, STILL, RIGHT = 1, 4, 7


def play(buttons, seed):
    """A tiny game: a bright box that walks 4 pixels per button. Frame t+1 shows button t."""
    random = np.random.default_rng(seed)
    frames = np.full((len(buttons), 64, 64, 3), random.integers(0, 80), np.uint8)
    x = 28
    for t, button in enumerate(buttons):
        frames[t, 24:40, x : x + 8] = 230
        x = int(np.clip(x + 4 * (int(walks_of(button)) - 1), 0, 56))
    return frames


def games(count, seed):
    buttons = np.random.default_rng(seed).choice([LEFT, STILL, RIGHT], (count, 12))
    videos = np.stack([play(one, seed + number) for number, one in enumerate(buttons)])
    return videos, buttons


@pytest.fixture(scope="module")
def reader():
    return train_reader(*games(24, 0), steps=150)


def test_the_buttons_of_the_game():
    """From the code of the game: 0 to 2 walk left, 6 to 8 right, and 9 to 14 do nothing."""
    assert walks_of(torch.arange(15)).tolist() == [0] * 3 + [1] * 3 + [2] * 3 + [1] * 6


def test_real_videos_get_a_high_score(reader):
    assert action_score(reader, *games(8, 100)) > 0.9


def test_a_game_that_ignores_the_buttons_fails(reader):
    videos, buttons = games(8, 100)
    assert action_score(reader, videos, np.roll(buttons, 3, axis=0)) < 0.55
    frozen = np.repeat(videos[:, :1], videos.shape[1], axis=1)
    assert action_score(reader, frozen, buttons) == pytest.approx(1 / 3)  # like guessing


def test_the_common_button_gives_no_bonus(reader):
    """Most random buttons do nothing. A frozen game must not profit from that."""
    videos, _ = games(4, 100)
    frozen = np.repeat(videos[:, :1], videos.shape[1], axis=1)
    buttons = np.full((4, 12), STILL)
    buttons[:, ::6], buttons[:, 1::6] = LEFT, RIGHT
    assert action_score(reader, frozen, buttons, start=0) == pytest.approx(1 / 3)


def test_the_score_of_real_videos_is_always_shown(reader):
    videos, buttons = games(8, 100)
    scores = grade_buttons(reader, videos, videos, buttons)
    assert scores["action"] == scores["action_of_real_videos"] > 0.9


def test_a_reader_that_cannot_read_gives_no_score():
    videos, buttons = games(4, 100)
    scores = grade_buttons(ButtonReader(), videos, videos, buttons)
    assert "action" not in scores and scores["action_of_real_videos"] < 0.6


def test_the_plan_of_the_pro_tier_fits_the_limits():
    tier = load_tier("pro")
    assert tier.config.run.max_hours <= 50
    assert tier.config.world.features == ["actions"] and tier.config.model.sound == "none"
    assert tier.plan.sound_steps == tier.plan.sound_codec_steps == 0


def test_the_pro_tier_stays_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["capstone", "--tier", "pro", "plan.clips=8"]) == 0
    assert capsys.readouterr().out.strip() == COMING
    assert not list(tmp_path.iterdir())
