"""Worlds that go on frame by frame: the real Practice World, or a world that a model draws."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.config import ConfigError, ModelSettings, WorldSettings
from flowworld.flow.few_step import FastWorld
from flowworld.flow.rollout import World
from flowworld.models.actions import ActionDiT
from flowworld.models.frame_autoencoder import FrameAutoencoder
from flowworld.models.memory import KeyFrames
from flowworld.models.sound_autoencoder import SoundAutoencoder
from flowworld.models.world_with_sound import (
    STEP,
    TONES,
    LoudWorld,
    WorldWithSound,
    sound_of_steps,
)
from flowworld.train.shortcut import ShortcutDiT, jump_draw
from flowworld.world.batches import to_frames, to_model
from flowworld.world.clip import MOVES, YOUR_SPEED, draw, make_clip
from flowworld.world.collide import play
from flowworld.world.sound import LENGTH, make_sound

LAST = Path("checkpoints/last/model.safetensors")
FAST = "fast.safetensors"  # the fast world of chapter 14
PLAYABLE = "playable.safetensors"  # the world with sound of chapter 21, in one file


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

    audio_rate = heard = None  # `LoudModelWorld` has sound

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


class Speaker:
    """Turns the sound tokens of one frame after the other into sound.

    A token sounds a little different when its neighbors are missing. So we always decode the last
    two frames together, and play everything one token (25 ms) late.
    """

    def __init__(self, codec):
        self.codec, self.tones = codec, None

    @torch.no_grad()
    def play(self, tones: torch.Tensor) -> np.ndarray:
        """The sound tokens [1, 1, 4, 8] of a new frame become 1,600 numbers."""
        new, late = tones.flatten(1, 2), STEP // TONES
        before = new[:, :0] if self.tones is None else self.tones
        sound = self.codec.decode(torch.cat([before, new], dim=1))[0]
        self.tones = new
        sound = torch.cat([torch.zeros(STEP + late, device=sound.device), sound])
        return sound[-STEP - late : -late].cpu().numpy()


class LoudModelWorld:
    """A trained world with sound (chapter 21). Only the first picture is real."""

    def __init__(self, make_world, codecs, settings: WorldSettings, device, name: str):
        self.make, self.codecs, self.settings = make_world, codecs, settings
        self.device, self.name, self.audio_rate = device, name, settings.audio_rate
        self.reset(0)

    @torch.no_grad()
    def reset(self, seed: int) -> np.ndarray:
        """Start a new world from a real picture, in silence. Returns this picture."""
        clip = make_clip(seed, self.settings.features, replace(self.settings, frames=2))
        self.caption, self.world = clip.caption, self.make()
        start = to_model(clip.frames[None, :1], self.device)
        if "picture" in self.codecs:
            start = self.codecs["picture"].encode(start)
        quiet = torch.zeros(1, 2 * STEP, device=self.device)
        tones = sound_of_steps(self.codecs["sound"], quiet)[:, :1]
        self.world.read(start, tones)
        self.speaker, self.shape = Speaker(self.codecs["sound"]), start.shape[2:]
        self.heard = self.speaker.play(tones)
        return clip.frames[0]

    @torch.no_grad()
    def step(self, action: int) -> np.ndarray:
        """Draw the next picture and its sound after an action from 0 to 4, and remember both."""
        hints = torch.full((1, 1), action, device=self.device)
        noise = torch.randn(1, self.shape.numel() + 8 * TONES, device=self.device)
        frame, tones = self.world.draw(noise, self.shape, hints)
        self.world.read(frame, tones, hints)
        self.heard = self.speaker.play(tones)
        if "picture" in self.codecs:
            frame = self.codecs["picture"].decode(frame)
        return to_frames(frame)[0, 0]


def save_loud_world(path, model, codecs, config, steps: int, data: str) -> None:
    """Save a world with sound and its autoencoders in one file that `flowworld play` can open."""
    weights = {f"world.{name}": x for name, x in model.state_dict().items()}
    weights |= {f"codecs.{name}": x for name, x in codecs.state_dict().items()}
    save_checkpoint(path, weights, asdict(config) | {"draw": "loud", "draw_steps": steps}, data)


def load_loud_world(path, device) -> tuple:
    """The model, its autoencoders, and all settings of a file from `save_loud_world`."""
    weights, facts = load_checkpoint(path)
    settings = facts["settings"]
    size, world = ModelSettings(**settings["model"]), WorldSettings(**settings["world"])
    codecs = {"sound": SoundAutoencoder()}
    more, side = {}, world.size
    if size.space == "latent":
        codecs["picture"] = FrameAutoencoder()
        more, side = {"channels": 4}, world.size // 4
    rule = KeyFrames(recent=min(8, world.frames), reach=world.frames)
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, side)
    world = WorldWithSound(*shape, rule=rule, **more)
    parts = {"world": world, "codecs": torch.nn.ModuleDict(codecs)}
    for name, part in parts.items():
        start = f"{name}."
        mine = {key.removeprefix(start): x for key, x in weights.items() if key.startswith(start)}
        part.load_state_dict(mine)
        part.to(device).requires_grad_(False)
    return parts["world"], parts["codecs"], settings


def open_loud_world(path: Path, device, name: str):
    """A function that starts a new game with sound."""
    model, codecs, settings = load_loud_world(path, device)
    steps, world = settings["draw_steps"], WorldSettings(**settings["world"])
    limit = None if "picture" in codecs else 1.0
    name = f"{name}, {steps} steps for each frame, with sound"
    make = lambda: LoudWorld(model, steps, limit=limit)  # noqa: E731
    return lambda: LoudModelWorld(make, codecs, world, device, name)


def open_world(place: str | Path, device):
    """Load a trained world. `place` is a run folder, or a file with weights.

    Returns a function that starts a new game, so that every open page gets its own one.
    """
    path = Path(place)
    if path.is_dir():
        path = path / next((name for name in (PLAYABLE, FAST) if (path / name).is_file()), LAST)
    if not path.is_file():
        raise ConfigError(f"no trained model here: {path}. Train one first, for example chapter 12")
    weights, facts = load_checkpoint(path)
    draw = facts["settings"].get("draw", "heun")  # chapter 14 saves how its worlds draw
    if draw == "loud":
        return open_loud_world(path, device, Path(place).name)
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
