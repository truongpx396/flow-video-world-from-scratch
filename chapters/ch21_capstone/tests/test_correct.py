"""The joined world equals its parts, keeps its sound in step, and weighs both kinds equally."""

import pytest
import torch

from flowworld.core.config import WorldSettings
from flowworld.models.actions import ActionDiT
from flowworld.models.memory import KeyFrames
from flowworld.models.world_with_sound import (
    WorldWithSound,
    both_loss,
    cut,
    glue,
    hear_steps,
    sound_of_steps,
)
from flowworld.train.joint_few_step import even, joint_distill_loss
from flowworld.world.clip import make_clip

SMALL = {"width": 48, "depth": 2, "heads": 4, "window": 8, "size": 8}


def awake(model, std=0.05):
    """A new model answers only zeros, so give every weight some random size."""
    for weights in model.parameters():
        if weights.requires_grad:
            torch.nn.init.normal_(weights, std=std)
    return model.requires_grad_(False)


@pytest.mark.parametrize("rule", [None, KeyFrames(recent=2, every=2, reach=6)])
def test_with_sound_switched_off_it_is_the_world_model_of_chapter_13(rule):
    torch.manual_seed(0)
    world = awake(ActionDiT(48, 2, 4, 4, 8, 8, rule=rule))
    joined = WorldWithSound(**SMALL, rule=rule)
    joined.load_state_dict(world.state_dict(), strict=False)
    frames, t, hints = torch.randn(2, 8, 3, 8, 8), torch.rand(2, 8), torch.randint(5, (2, 8))
    silent, nothing = joined(frames, None, t, hints=hints)
    assert nothing is None and torch.equal(silent, world(frames, t, hints=hints))
    loud, heard = joined(frames, torch.randn(2, 8, 4, 8), t, hints=hints)
    assert torch.allclose(loud, silent, atol=1e-5) and heard.shape == (2, 8, 4, 8)


def test_the_sound_of_a_step_ends_at_its_frame():
    class Plain:
        """Stands in for the autoencoder: a token is simply its 400 numbers, made shorter."""

        def encode(self, sound):
            return sound.unflatten(1, (-1, 400))[..., ::50]

        def decode(self, tokens):
            return tokens.repeat_interleave(50, dim=2).flatten(1)

    sound = torch.zeros(1, 8 * 1600)
    sound[:, 3 * 1600 + 800 : 4 * 1600] = 1  # between frame 3 and frame 4
    tones = sound_of_steps(Plain(), sound)
    assert tones.shape == (1, 8, 4, 8)
    assert tones.flatten(2).any(2)[0].nonzero().flatten().tolist() == [4]
    assert torch.equal(hear_steps(Plain(), tones), sound)


def test_an_impact_is_known_when_its_sound_begins():
    """In the real world, each sound starts in the step that leads to the next frame."""
    features = ["collisions", "actions", "sound"]
    for seed in range(5):
        clip = make_clip(seed, features, WorldSettings(features=features))
        sound = torch.as_tensor(clip.audio)[None]
        early = torch.cat([torch.zeros(1, 1600), sound[:, :-1600]], 1).unflatten(1, (-1, 1600))
        for hit in clip.impacts:
            frame = int(hit["time_s"] * 10 + 1e-6) + 1
            if frame < 16 and hit["speed"] > 1:
                assert early[0, frame].abs().max() > 0.01


def test_glue_and_cut_belong_together():
    frames, tones = torch.randn(3, 3, 8, 8), torch.randn(3, 4, 8)
    both = glue(frames, tones)
    assert both.shape == (3, 3 * 64 + 32)
    again = cut(both, frames.shape[1:])
    assert torch.equal(again[0], frames) and torch.equal(again[1], tones)


def test_picture_and_sound_count_the_same():
    row = torch.zeros(2, 192 + 32)
    row[:, -32:] = 1
    assert even(row) == 1  # one common average would be 1/7
    assert even(1 - row) == 1


def test_the_loss_has_a_part_for_each_kind():
    torch.manual_seed(0)
    zeros = torch.zeros(64, 8, 3, 8, 8), torch.zeros(64, 8, 4, 8), torch.zeros(64, 8).long()
    picture, sound = both_loss(WorldWithSound(**SMALL), *zeros)
    # A new model answers zeros, only the picture has its first guess of -1.
    assert picture.item() == pytest.approx(2, rel=0.05)
    assert sound.item() == pytest.approx(1, rel=0.05)


def test_the_student_and_the_critic_learn_and_the_teacher_does_not():
    models = [torch.nn.Linear(192 + 32, 192 + 32) for _ in range(3)]
    models[1].requires_grad_(False)
    views = [lambda x, t, one=one: one(x) for one in models]
    joint_distill_loss(*views, torch.randn(16, 192 + 32)).backward()
    assert models[0].weight.grad.any() and models[2].weight.grad.any()
    assert models[1].weight.grad is None
