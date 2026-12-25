"""Changing a later frame never changes an earlier one: when reading, drawing, and rolling out."""

import pytest
import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.causal_dit import CausalAttention, CausalDiT, Past


def make_model(**options):
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = CausalDiT(width=48, depth=4, heads=4, size=16, **{"window": 8, **options})
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


def changed(one, other):
    """The numbers of the frames that differ."""
    return (one != other).flatten(2).any(-1).any(0).nonzero().flatten().tolist()


def draw_all(model, real, noisy, t):
    """What the loss does: read the real clip, then draw every frame."""
    past = Past()
    model(real, torch.ones(real.shape[:2]), past, keep=True)
    return model(noisy, t, past, first=0)


@pytest.mark.parametrize("number", range(8))
def test_reading(number):
    model, clip, t = make_model(), torch.randn(2, 8, 3, 16, 16), torch.rand(2, 8)
    other = clip.clone()
    other[:, number] += 1
    assert changed(model(clip, t), model(other, t)) == list(range(number, 8))


@pytest.mark.parametrize("number", range(8))
def test_drawing_never_sees_its_own_answer(number):
    model, noisy, t = make_model(), torch.randn(2, 8, 3, 16, 16), torch.rand(2, 8)
    real = torch.randn(2, 8, 3, 16, 16)
    other = real.clone()
    other[:, number] += 1
    before, after = draw_all(model, real, noisy, t), draw_all(model, other, noisy, t)
    assert changed(before, after) == list(range(number + 1, 8))


def test_the_last_frame_of_a_training_clip_sees_the_first_one():
    """In use, it does. Once, the notes about frame 0 were thrown away too early."""
    model = make_model(window=8)
    for depth in range(2, len(model.blocks)):
        model.blocks[depth] = torch.nn.Identity()
    model.one_block = lambda number, block, *rest: (
        rest[0] if number > 1 else CausalDiT.one_block(model, number, block, *rest)
    )
    real, noisy, t = torch.randn(1, 8, 3, 16, 16), torch.randn(1, 8, 3, 16, 16), torch.rand(1, 8)
    other = real.clone()
    other[:, 0] += 1
    before, after = draw_all(model, real, noisy, t), draw_all(model, other, noisy, t)
    assert changed(before, after) == list(range(1, 8))


def test_noisy_frames_do_not_see_each_other():
    model, real, t = make_model(), torch.randn(2, 8, 3, 16, 16), torch.rand(2, 8)
    noisy = torch.randn(2, 8, 3, 16, 16)
    other = noisy.clone()
    other[:, 3] += 1
    assert changed(draw_all(model, real, noisy, t), draw_all(model, real, other, t)) == [3]


def test_a_rollout_does_not_know_the_noise_of_later_frames():
    model, start, noise = make_model(), torch.randn(1, 1, 3, 16, 16), torch.randn(1, 7, 3, 16, 16)
    other = noise.clone()
    other[:, 4] += 1  # the noise of frame 5
    one, two = (roll_out(model, start, 8, steps=2, noise=n) for n in (noise, other))
    assert changed(one, two) == [5, 6, 7]


def test_this_test_finds_the_planned_bug():
    class Leaky(CausalAttention):
        def earlier(self, now, then):
            return self.rule(now, then) & (then <= now)

    model = make_model()
    for block in model.blocks[1::2]:
        block.ask.__class__ = Leaky
    real, noisy = torch.randn(2, 8, 3, 16, 16), torch.randn(2, 8, 3, 16, 16)
    other = real.clone()
    other[:, 3] += 1
    t = torch.rand(2, 8)
    assert 3 in changed(draw_all(model, real, noisy, t), draw_all(model, other, noisy, t))
