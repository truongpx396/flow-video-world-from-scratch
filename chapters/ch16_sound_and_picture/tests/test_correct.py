"""Picture and sound share one clock, and new links do not disturb trained models."""

import pytest
import torch

from flowworld.models.conditioning import PromptDiT
from flowworld.models.joint_dit import (
    JointDiT,
    Link,
    joint_loss,
    make_both,
    picture_ticks,
    sound_ticks,
)
from flowworld.models.joint_single import JointSingleDiT
from flowworld.models.sound_dit import SoundDiT
from flowworld.models.text import read_words

SMALL = {"width": 48, "depth": 2, "heads": 4, "patch": 8, "frames": 8}
DESIGNS = [JointDiT, JointSingleDiT]


def example(count=2):
    return torch.randn(count, 8, 3, 32, 32), torch.randn(count, 32, 8), torch.rand(count)


def awake(model, std=0.05):
    """A new model answers only zeros, so give every weight some random size."""
    for weights in model.parameters():
        torch.nn.init.normal_(weights, std=std)
    return model


def test_the_ticks_are_the_true_moments():
    assert picture_ticks(16, 4).tolist() == [4.0 * frame for frame in range(16) for _ in range(4)]
    assert torch.allclose(sound_ticks(64) / 40, (torch.arange(64) + 0.5) * 400 / 16_000)


def test_equal_moments_have_equal_turns():
    model = JointDiT(**SMALL)
    patches = 16
    for see, hear in zip(model.see, model.hear, strict=True):
        for link, sound, picture in (
            (see, see.turn, see.other_turn),
            (hear, hear.other_turn, hear.turn),
        ):
            assert isinstance(link, Link)
            for frame in range(8):
                here = picture.angles[frame * patches : (frame + 1) * patches]
                assert (here == here[0]).all()  # all patches of a frame have the same time
                around = sound.angles[4 * frame - 1 : 4 * frame + 1] if frame else None
                if frame:  # the frame lies exactly between two sound tokens
                    assert torch.allclose(here[0], around.mean(0), atol=1e-4)


def test_each_stream_alone_gives_the_answers_of_its_earlier_model():
    torch.manual_seed(0)
    picture, sound = awake(PromptDiT(**SMALL)), awake(SoundDiT(96, 2, 4, tokens=32))
    joint = JointDiT(**SMALL)
    joint.load_state_dict(picture.state_dict(), strict=False)
    joint.sound.load_state_dict(sound.state_dict())
    clips, tones, t = example()
    words = read_words(["a red ball, fast", "a blue square, slow"])
    seen, heard = joint(clips, tones, t, words)
    assert torch.allclose(seen, picture(clips, t, words), atol=1e-5)
    assert torch.allclose(heard, sound(tones, t), atol=1e-5)


@pytest.mark.parametrize("design", DESIGNS)
def test_picture_and_sound_hear_each_other(design):
    torch.manual_seed(0)
    model, (clips, tones, t) = awake(design(**SMALL)), example()
    seen, heard = model(clips, tones, t)
    assert seen.shape == clips.shape and heard.shape == tones.shape
    louder, brighter = model(clips, tones + 1, t)[0], model(clips + 1, tones, t)[1]
    assert not torch.allclose(seen, louder) and not torch.allclose(heard, brighter)


def test_in_one_stream_sound_sits_in_the_row_of_its_frame():
    torch.manual_seed(0)
    model, (clips, tones, t) = awake(JointSingleDiT(**SMALL)), example(1)
    model.blocks = model.blocks[:1]  # only the block for space: each frame is alone
    changed = tones.clone()
    changed[:, 20:24] += 1  # the sound of frame 5
    differs = (model(clips, tones, t)[0] - model(clips, changed, t)[0]).abs().amax((0, 2, 3, 4))
    assert (differs > 1e-6).nonzero().flatten().tolist() == [5]


@pytest.mark.parametrize("design", DESIGNS)
def test_the_loss_has_a_part_for_each_kind(design):
    torch.manual_seed(0)
    clips, tones, _ = example(64)
    seen, heard = joint_loss(design(**SMALL), 0 * clips, 0 * tones, read_words([""] * 64))
    # A new model answers zeros, only the picture has its first guess of -1.
    assert heard.item() == pytest.approx(1, rel=0.05)
    assert seen.item() == pytest.approx(2, rel=0.05)


def test_sampling_keeps_picture_and_sound_apart():
    class Straight(torch.nn.Module):
        def forward(self, x_t, sound_t, t, words=None):
            return torch.ones_like(x_t), 2 * torch.ones_like(sound_t)

    clips, tones, _ = example()
    made = make_both(Straight(), clips, tones, steps=4)
    assert torch.allclose(made[0], clips + 1) and torch.allclose(made[1], tones + 2, atol=1e-5)
