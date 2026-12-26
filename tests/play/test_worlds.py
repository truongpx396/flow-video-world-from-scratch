"""Worlds that go on frame by frame, and the loader of trained ones."""

import numpy as np
import pytest
import torch

from flowworld.core.checkpoint import save_checkpoint
from flowworld.core.config import Config, ConfigError, ModelSettings, RunSettings, WorldSettings
from flowworld.models.actions import ActionDiT
from flowworld.models.frame_autoencoder import FrameAutoencoder
from flowworld.models.memory import KeyFrames
from flowworld.models.sound_autoencoder import SoundAutoencoder
from flowworld.models.world_with_sound import WorldWithSound
from flowworld.play.worlds import LAST, PLAYABLE, RealWorld, Speaker, open_world, save_loud_world
from flowworld.world.clip import make_clip

SIZE = {"width": 24, "depth": 2, "heads": 2, "patch": 8, "causal": True}


@pytest.mark.parametrize("features", [["actions"], ["hiding", "actions"]])
def test_the_real_world_agrees_with_a_whole_clip(features):
    settings = WorldSettings(features=features, frames=30)
    for seed in range(5):
        clip, world = make_clip(seed, features, settings), RealWorld(settings)
        frames = [world.reset(seed)] + [world.step(a) for a in clip.actions[:-1]]
        apart = np.abs(np.stack(frames).astype(int) - clip.frames)
        assert apart.max() <= 1  # a clip keeps its places in 32 bits, so pixels are rounded


def save(folder, features, part="average.", kind=ActionDiT):
    """Save a small model that never learned anything, as a chapter does it."""
    rule = KeyFrames(reach=8) if "hiding" in features else None
    model = kind(24, 2, 2, 8, 8, 32, rule=rule)
    world = {"features": features, "size": 32, "frames": 8}
    settings = {"model": SIZE, "world": world, "flow": {"steps": 2}}
    weights = {f"{part}{name}": x for name, x in model.state_dict().items()}
    weights["model.other"] = torch.zeros(1)
    save_checkpoint(folder / LAST, weights, settings, "practice-world-1")
    return folder


@pytest.mark.parametrize(
    "features, part", [(["actions"], "average."), (["hiding", "actions"], "own.")]
)
def test_a_run_folder_can_be_played(tmp_path, features, part):
    folder = save(tmp_path / "ch12", features, part)
    world = open_world(folder, torch.device("cpu"))()
    first = world.reset(3)
    assert np.array_equal(first, make_clip(3, features, world.settings).frames[0])
    for _ in range(12):  # longer than the 8 frames of a training clip
        frame = world.step(1)
        assert frame.shape == first.shape and frame.dtype == np.uint8
    assert world.name == "ch12, 2 steps for each frame"


def test_two_games_do_not_share_their_past(tmp_path):
    start = open_world(save(tmp_path, ["actions"]), torch.device("cpu"))
    one, two = start(), start()
    one.step(1)
    assert one.world.past.frames == 2 and two.world.past.frames == 1


def test_a_missing_model_is_explained(tmp_path):
    with pytest.raises(ConfigError, match="no trained model"):
        open_world(tmp_path, torch.device("cpu"))


def test_a_model_without_buttons_is_explained(tmp_path):
    from flowworld.models.causal_dit import CausalDiT

    with pytest.raises(ConfigError, match="no buttons"):
        open_world(save(tmp_path, ["actions"], kind=CausalDiT), torch.device("cpu"))


def test_the_speaker_plays_a_clip_without_gaps():
    """Frame by frame, 25 ms late, we hear nearly the same as from the whole clip at once."""
    torch.manual_seed(0)
    codec = SoundAutoencoder()
    tones = torch.randn(1, 6, 4, 8)
    whole = codec.decode(tones.flatten(1, 2))[0].detach().numpy()
    speaker = Speaker(codec)
    parts = [speaker.play(tones[:, t : t + 1]) for t in range(6)]
    assert all(part.shape == (1600,) for part in parts)
    live = np.concatenate(parts)
    assert np.all(live[:400] == 0)
    inside = slice(1600 + 400, 5 * 1600)  # there, both neighbors of each token are known
    apart = np.abs(live[400:] - whole[:-400])[inside].mean()
    assert apart < 0.35 * np.abs(whole).mean()


@pytest.mark.parametrize("space", ["pixels", "latent"])
def test_a_world_with_sound_can_be_played(tmp_path, space):
    size = ModelSettings(width=24, depth=2, heads=2, patch=2, causal=True, space=space)
    world = WorldSettings(features=["collisions", "hiding", "actions", "sound"], frames=8)
    config = Config(run=RunSettings(seed=0), world=world, model=size)
    codecs = {"sound": SoundAutoencoder()}
    more, side = {}, 32
    if space == "latent":
        codecs["picture"], more, side = FrameAutoencoder(), {"channels": 4}, 8
    model = WorldWithSound(24, 2, 2, 2, 8, side, rule=KeyFrames(reach=8), **more)
    folder = tmp_path / "loud"
    folder.mkdir()
    save_loud_world(folder / PLAYABLE, model, torch.nn.ModuleDict(codecs), config, 2, "test")
    game = open_world(folder, torch.device("cpu"))()
    first = game.reset(3)
    assert np.array_equal(first, make_clip(3, world.features, world).frames[0])
    for _ in range(10):  # longer than the training clips
        frame = game.step(1)
        assert frame.shape == (32, 32, 3) and frame.dtype == np.uint8
        assert game.heard.shape == (1600,) and np.isfinite(game.heard).all()
    assert game.audio_rate == 16_000 and "with sound" in game.name
