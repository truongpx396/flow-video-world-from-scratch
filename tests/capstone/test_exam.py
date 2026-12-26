"""The exam gives good marks to real videos, and none to broken ones."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from flowworld.capstone.exam import GIVEN, grade, play_speed
from flowworld.capstone.tiers import load_tier
from flowworld.world.clip import make_clip

WORLD = replace(load_tier("laptop").config.world, frames=64)


@pytest.fixture(scope="module")
def real():
    return [make_clip(seed, WORLD.features, WORLD) for seed in range(8)]


def take(videos, sounds, real):
    return grade(np.stack(videos), np.stack(sounds), real, 16, WORLD.fps)


def test_real_videos_pass(real):
    scores = take([clip.frames for clip in real], [clip.audio for clip in real], real)
    assert min(scores[name] for name in ("shape", "steady", "motion", "action", "memory")) > 0.97
    assert scores["sync_ms"] < 20 < 100 < scores["sync_ms_of_another_clip"]
    assert abs(scores["drift"]) < 0.02 and scores["steps_judged"] >= 5


def test_noise_gets_no_mark_for_the_buttons(real):
    """Nobody can judge the ball in noise. The given frames are real, but they do not count."""
    videos = np.stack([clip.frames for clip in real])
    random = np.random.default_rng(0)
    videos[:, GIVEN:] = random.integers(0, 256, videos[:, GIVEN:].shape, np.uint8)
    scores = take(videos, [clip.audio for clip in real], real)
    assert "action" not in scores
    assert scores["shape"] < 0.1


def test_a_world_that_ignores_the_buttons_fails(real):
    others = [
        make_clip(seed, WORLD.features, WORLD, actions=np.roll(clip.actions, 7))
        for seed, clip in enumerate(real)
    ]
    scores = take([clip.frames for clip in others], [clip.audio for clip in others], real)
    assert scores["action"] < 0.7


def test_the_speed_is_the_median():
    now = SimpleNamespace(time=0.0, calls=0)

    def step(action):
        now.calls += 1
        now.time += 1.0 if now.calls % 10 == 0 else 0.05  # sometimes the computer is busy

    speed = play_speed(SimpleNamespace(step=step), 20, 10, clock=lambda: now.time)
    assert speed == {"fps": 20.0, "response_ms": 100.0}  # half of a frame of 100 ms, and 50 ms
