"""Worlds that go on frame by frame: the real Practice World, or a world that a model draws."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint
from flowworld.core.config import ConfigError, ModelSettings, WorldSettings
from flowworld.flow.few_step import FastWorld
from flowworld.flow.rollout import World
from flowworld.models.actions import ActionDiT
from flowworld.models.memory import KeyFrames
from flowworld.train.shortcut import ShortcutDiT, jump_draw
from flowworld.world.batches import to_frames, to_model
from flowworld.world.clip import MOVES, YOUR_SPEED, draw, make_clip
from flowworld.world.collide import play
from flowworld.world.sound import LENGTH, make_sound

LAST = Path("checkpoints/last/model.safetensors")
FAST = "fast.safetensors"  # the fast world of chapter 14


class RealWorld:
    """The Practice World itself. It needs no model, so you can try the demo at once."""

    name = "the real Practice World, without a model"

    def __init__(self, settings: WorldSettings):
        self.settings = replace(settings, frames=2)
        self.audio_rate = settings.audio_rate if "sound" in settings.features else None
        self.reset(0)

    def reset(self, seed: int) -> np.ndarray:
        """Start a new world. Returns the first picture."""
        clip = make_clip(seed, self.settings.features, self.settings)
        self.objects, self.wall, self.caption = clip.objects, clip.wall, clip.caption
        self.place = clip.positions[0].astype(float)
        self.speed = clip.velocities[0].astype(float)
        self.impacts = []  # those that we can still hear, with their time after the last picture
        self.heard = self.listen([])
        return clip.frames[0]

    def step(self, action: int) -> np.ndarray:
        """The next picture after an action from 0 to 4."""
        size, yours = self.settings.size, len(self.objects) - 1
        moves = np.repeat(YOUR_SPEED * size / 32 * MOVES[[action]], 2, axis=0)
        meet = "collisions" in self.settings.features
        places, speeds, contacts = play(
            self.objects, self.place, self.speed[:yours], size, 2, moves, meet=meet
        )
        self.place, self.speed = places[1], speeds[1]
        self.heard = self.listen(contacts)
        return draw(self.objects, places[1:], size, self.wall)[0][0]

    def listen(self, contacts) -> np.ndarray | None:
        """The sound between the last two pictures. Earlier tones may still go on."""
        if not self.audio_rate:
            return None
        fps, size = self.settings.fps, self.settings.size
        self.impacts = [
            {**hit, "time_s": hit["time_s"] - 1 / fps}
            for hit in self.impacts
            if hit["time_s"] - 1 / fps > -LENGTH
        ] + [
            {"time_s": time / fps, "objects": who, "speed": speed} for time, who, speed in contacts
        ]
        early = [{**hit, "time_s": hit["time_s"] + LENGTH} for hit in self.impacts]
        samples, before = self.audio_rate // fps, int(LENGTH * self.audio_rate)
        return make_sound(early, self.objects, before + samples, self.audio_rate, size)[before:]


class ModelWorld:
    """A world that a trained model draws. Only the first picture is real."""

    audio_rate = heard = None  # the capstone will add a model with sound

    def __init__(self, make_world, settings: WorldSettings, device, name: str):
        """`make_world()` returns a new `World`, which remembers nothing yet."""
        self.make, self.settings, self.device, self.name = make_world, settings, device, name
        self.reset(0)

    def reset(self, seed: int) -> np.ndarray:
        """Start a new world from a real picture. Returns this picture."""
        clip = make_clip(seed, self.settings.features, replace(self.settings, frames=2))
        self.caption, self.world = clip.caption, self.make()
        start = to_model(clip.frames[None, :1], self.device)
        self.world.read(start)
        return clip.frames[0]

    def step(self, action: int) -> np.ndarray:
        """Draw the next picture after an action from 0 to 4, and remember it."""
        shape = (1, 3, self.settings.size, self.settings.size)
        hints = torch.full((1, 1), action, device=self.device)
        frame = self.world.draw(torch.randn(shape, device=self.device), hints)
        self.world.read(frame, hints)
        return to_frames(frame)[0, 0]


def open_world(place: str | Path, device):
    """Load a trained world. `place` is a run folder, or a file with weights.

    Returns a function that starts a new game, so that every open page gets its own one.
    """
    path = Path(place)
    if path.is_dir():
        path = path / (FAST if (path / FAST).is_file() else LAST)
    if not path.is_file():
        raise ConfigError(f"no trained model here: {path}. Train one first, for example chapter 12")
    weights, facts = load_checkpoint(path)
    draw = facts["settings"].get("draw", "heun")  # chapter 14 saves how its worlds draw
    size = ModelSettings(**facts["settings"]["model"])
    world = WorldSettings(**facts["settings"]["world"])
    steps = facts["settings"]["flow"]["steps"]
    finished = [f"{name}." for name in ("own", "average")]  # chapter 13, and the others
    part = next((name for name in finished if any(key.startswith(name) for key in weights)), "")
    weights = {key[len(part) :]: x for key, x in weights.items() if key.startswith(part)}
    if "button.weight" not in weights:
        raise ConfigError(f"{path} has no buttons, so you cannot steer it. Use chapter 12 or later")
    rule = KeyFrames(reach=world.frames) if "hiding" in world.features else None
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    kind = ShortcutDiT if "length.weight" in weights else ActionDiT
    model = kind(*shape, rule=rule).to(device)
    model.load_state_dict(weights)
    methods = {
        "heun": World,
        "quick": FastWorld,
        "jump": lambda model, steps: FastWorld(model, steps, jump_draw),
    }
    name = f"{Path(place).name}, {steps} steps for each frame"
    return lambda: ModelWorld(lambda: methods[draw](model, steps), world, device, name)
