"""The last stage: test the finished world, and measure how fast you can play in it."""

import json
import math
import statistics
import time
from dataclasses import replace

import numpy as np
import torch

from flowworld.capstone.stages import Work
from flowworld.models.actions import led_by
from flowworld.models.world_with_sound import LoudWorld, go_on_loud, hear_steps, sound_of_steps
from flowworld.play.worlds import PLAYABLE, load_loud_world, open_world
from flowworld.world.batches import save_movie, to_frames, to_model
from flowworld.world.clip import beginning, make_clip
from flowworld.world.scores import (
    drift,
    score_crowd,
    score_over_time,
    score_sound,
    steps_judged,
)

GIVEN = 4  # real frames at the start of each test video, as in chapter 13
LONGER = 4  # test videos are this many times longer than training clips
MAIN = ("shape", "steady", "motion", "speed_ratio", "action", "memory")


@torch.no_grad()
def long_videos(work: Work):
    """Test worlds that were never seen in the training, and what the model makes of them."""
    tier, device = work.tier, work.device
    model, codecs, _ = load_loud_world(work.folder / PLAYABLE, device)
    world = replace(tier.config.world, frames=LONGER * tier.config.world.frames)
    real = [make_clip(seed, world.features, world) for seed in range(tier.plan.exam_clips)]
    frames = to_model(np.stack([clip.frames[:GIVEN] for clip in real]), device)
    start = codecs["picture"].encode(frames) if "picture" in codecs else frames
    samples = GIVEN * world.audio_rate // world.fps
    sound = torch.as_tensor(np.stack([clip.audio[:samples] for clip in real]), device=device)
    tones = sound_of_steps(codecs["sound"], sound.float())
    hints = led_by(torch.as_tensor(np.stack([clip.actions for clip in real]), device=device))
    torch.manual_seed(0)
    limit = None if "picture" in codecs else 1.0
    player = LoudWorld(model, tier.plan.draw_steps, limit=limit)
    clips, tones = go_on_loud(player, start, tones, world.frames, hints)
    if "picture" in codecs:
        clips = torch.cat([codecs["picture"].decode(one) for one in clips.split(1)])
    heard = torch.cat([hear_steps(codecs["sound"], one) for one in tones.split(4)])
    return to_frames(clips), heard.cpu().numpy(), real


def grade(videos, sounds, real, frames: int, fps: int) -> dict[str, float]:
    """All scores of the report card. The first half gives most of them, and the whole the drift.

    The given frames do not count. And if we can judge much fewer steps than in the real videos,
    then the videos are so broken that `action` would be luck. In this case, there is no `action`.
    """
    half = videos.shape[1] // 2
    early, samples = [beginning(clip, half) for clip in real], half * 16_000 // fps
    rows = [score_crowd(*pair, start=GIVEN) for pair in zip(videos[:, :half], early, strict=True)]
    scores = {
        name: np.mean([row[name] for row in rows if name in row] or [math.nan]) for name in MAIN
    }
    judged = steps_judged(videos[:, :half], early, GIVEN)
    if judged < steps_judged([clip.frames for clip in early], early, GIVEN) / 3:
        scores["action"] = math.nan
    part = min(16, frames)
    scores["drift"] = drift(score_over_time(videos, real, part), part, fps).get("drift", math.nan)
    heard = sounds[:, :samples]
    timing = score_sound(videos[:, :half], heard, early)
    others = score_sound(videos[:, :half], np.roll(heard, 1, axis=0), early)
    scores |= {"sync_ms": timing["sync_ms"], "impacts_seen": timing["impacts_seen"]}
    scores |= {"sync_ms_of_another_clip": others["sync_ms"], "steps_judged": judged}
    return {name: round(float(x), 4) for name, x in scores.items() if math.isfinite(x)}


def play_speed(world, seconds: float, fps: float, clock=time.perf_counter) -> dict[str, float]:
    """Play as fast as possible for some time. The first frames are slower, so they do not count.

    A key waits until the next frame begins, which is half a frame on average. Then comes the time
    of the model. The browser and the network are not part of this number.
    """
    for number in range(5):
        world.step(number % 5)
    times, end = [], clock() + seconds
    while not times or clock() < end:
        begin = clock()
        world.step(len(times) // 5 % 5)  # another button after every 5 frames
        times.append(clock() - begin)
    usual = statistics.median(times)
    wait = max(usual, 1 / fps) / 2
    return {"fps": round(1 / usual, 1), "response_ms": round(1000 * (wait + usual), 1)}


def take_exam(work: Work) -> None:
    """Make long videos, grade them, measure the speed, and save everything."""
    tier, world = work.tier, work.tier.config.world
    videos, sounds, real = long_videos(work)
    scores = grade(videos, sounds, real, world.frames, world.fps)
    samples = work.folder / "samples"
    samples.mkdir(exist_ok=True)
    for number in range(min(6, len(videos))):
        large = videos[number].repeat(256 // world.size, 1).repeat(256 // world.size, 2)
        save_movie(samples / f"world_{number}.mp4", large, sounds[number], world.fps)
    game = open_world(work.folder, work.device)()
    speed = play_speed(game, tier.plan.play_seconds, world.fps)
    facts = {"scores": scores, "play": speed | {"steps": tier.plan.draw_steps}}
    (work.folder / "scores.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    work.facts |= facts
