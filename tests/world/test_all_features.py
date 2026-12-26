"""Everything at once, as in the capstone. Every score passes real clips and catches broken ones."""

import numpy as np
import pytest

from flowworld.core.config import WorldSettings
from flowworld.world import broken
from flowworld.world.clip import make_clip
from flowworld.world.scores import score, score_sound, seen_impacts
from flowworld.world.sound import loudness

ALL = ["collisions", "hiding", "actions", "sound"]
WORLDS = (["sound"], ["collisions", "sound"], ["hiding", "sound"], ["actions", "sound"], ALL)
LONG = WorldSettings(features=ALL, frames=48)


def world(features, count=40, settings=None):
    clips = [make_clip(seed, features, settings) for seed in range(count)]
    return [clip.frames for clip in clips], [clip.audio for clip in clips], clips


@pytest.mark.parametrize("features", WORLDS, ids="+".join)
def test_sound_and_picture_of_real_clips_agree(features):
    frames, sounds, clips = world(features)
    result = score_sound(frames, sounds, clips)
    assert result["sync_ms"] <= 20 and result["impacts_seen"] > 20


@pytest.mark.parametrize("features", WORLDS, ids="+".join)
def test_wrong_sounds_are_caught(features):
    frames, sounds, clips = world(features)
    noise = np.random.default_rng(0).normal(0, 0.3, (len(clips), len(sounds[0])))
    late = [np.concatenate([np.zeros(2400), sound[:-2400]]) for sound in sounds]  # 150 ms
    for wrong in (late, sounds[1:] + sounds[:1], noise):
        assert score_sound(frames, wrong, clips)["sync_ms"] > 100  # the goal
    assert score_sound(frames, [0 * sound for sound in sounds], clips)["sync_ms"] == 500


def test_a_video_without_objects_has_no_impacts():
    frames, sounds, clips = world(["sound"])
    empty = [np.zeros_like(video) for video in frames]
    assert score_sound(empty, sounds, clips) == {"sync_ms": 500, "impacts_seen": 0}


@pytest.mark.parametrize("features", WORLDS[:2], ids="+".join)
def test_an_impact_is_found_much_finer_than_one_frame(features):
    gaps = []
    for clip in world(features)[2]:
        true = np.array([hit["time_s"] * 10 for hit in clip.impacts if loudness(hit["speed"])])
        gaps += [min(abs(true - seen), default=99) for seen in seen_impacts(clip.frames, clip)[0]]
    assert np.median(gaps) < 0.1 and np.mean(np.array(gaps) > 0.5) < 0.05


def test_every_score_passes_real_clips():
    for seed in range(40):
        clip = make_clip(seed, ALL, LONG)
        result = score(clip.frames, clip)
        for name in ("shape", "steady", "motion", "action", "memory"):
            assert result.get(name, 1) >= 0.99, (seed, result)


@pytest.mark.parametrize(
    "make, name, high",
    [
        (broken.other_actions, "action", 0.6),
        (broken.forgotten, "memory", 0),
        (broken.jumping_crowd, "motion", 0.6),
        (broken.faded_crowd, "steady", 0.9),
    ],
)
def test_every_score_catches_its_broken_clips(make, name, high):
    values = []
    for seed in range(30):
        clip = make_clip(seed, ALL, LONG)
        values.append(score(make(clip).frames, clip).get(name))
    values = [value for value in values if value is not None]
    assert len(values) > 5 and np.mean(values) <= high, values
