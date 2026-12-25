"""The variety score: real worlds go on in many ways, and a lazy model always in the same one."""

import numpy as np
import pytest

from flowworld.core.config import WorldSettings
from flowworld.world.clip import draw, make_clip
from flowworld.world.collide import play
from flowworld.world.scores import variety

FRAMES, STARTS, COPIES = 6, 12, 8


def worlds(features, size=32):
    settings = WorldSettings(features=features, frames=FRAMES, size=size)
    still = np.zeros(FRAMES, int) if "actions" in features else None
    return [make_clip(seed, features, settings, still) for seed in range(STARTS)]


def go_on(clip, velocities):
    """The first picture of a clip, continued with another velocity in each video."""
    size, videos = clip.frames.shape[1], []
    start, count = clip.positions[0].astype(float), len(clip.objects)
    for velocity in velocities:
        places, _, _ = play(clip.objects[:1], start[:1], velocity[None], size, FRAMES)
        if count == 2:  # your ball stands still
            places = np.concatenate([places, np.repeat(start[None, 1:], FRAMES, 0)], 1)
        videos.append(draw(clip.objects, places, size, (0, 0))[0])
    return np.stack(videos)


def random_ways(rng, size=32, slow=1.0):
    angles = rng.uniform(0, 2 * np.pi, COPIES)
    speeds = slow * rng.uniform(1, 2.5, COPIES) * size / 32
    return speeds[:, None] * np.stack([np.cos(angles), np.sin(angles)], 1)


@pytest.mark.parametrize("features", [[], ["actions"]])
@pytest.mark.parametrize("size", [32, 64])
def test_real_worlds_have_full_variety(features, size):
    rng, clips = np.random.default_rng(0), worlds(features, size)
    scores = variety(np.stack([go_on(c, random_ways(rng, size)) for c in clips]), clips)
    assert 0.8 < scores["variety"] < 1.15 and 0.9 < scores["travel"] < 1.15


def test_always_the_same_video_has_no_variety():
    rng, clips = np.random.default_rng(0), worlds([])
    same = [np.repeat(random_ways(rng)[:1], COPIES, 0) for _ in clips]
    scores = variety(np.stack([go_on(c, way) for c, way in zip(clips, same, strict=True)]), clips)
    assert scores["variety"] < 0.01 and 0.8 < scores["travel"] < 1.25


def test_a_lazy_object_travels_less():
    rng, clips = np.random.default_rng(0), worlds([])
    slow = variety(np.stack([go_on(c, random_ways(rng, slow=0.3)) for c in clips]), clips)
    still = variety(np.stack([go_on(c, np.zeros((COPIES, 2))) for c in clips]), clips)
    assert slow["travel"] < 0.45 and still == {"variety": 0, "travel": 0}


def test_an_object_that_fades_away_goes_nowhere():
    rng, clips = np.random.default_rng(0), worlds([])
    videos = np.stack([go_on(c, random_ways(rng)) for c in clips])
    videos[:, :, -1] = 0
    assert variety(videos, clips) == {"variety": 0, "travel": 0}


def test_noise_goes_nowhere():
    rng, clips = np.random.default_rng(0), worlds([])
    videos = rng.integers(0, 256, (STARTS, COPIES, FRAMES, 32, 32, 3), dtype=np.uint8)
    videos[:, :, 0] = np.stack([clip.frames[0] for clip in clips])[:, None]
    assert variety(videos, clips)["travel"] < 0.1


def test_a_wall_or_a_crowd_is_refused():
    for features in (["hiding"], ["collisions"]):
        clips = worlds(features)[:1]
        with pytest.raises(ValueError, match="one free object"):
            variety(np.zeros((1, 2, FRAMES, 32, 32, 3), np.uint8), clips)
