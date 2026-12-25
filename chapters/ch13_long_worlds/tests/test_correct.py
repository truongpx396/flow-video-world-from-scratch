"""The copy, the loss after it, and the memory."""

import pytest
import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT
from flowworld.models.causal_dit import CausalDiT, Past, Recent
from flowworld.models.memory import KeyFrames
from flowworld.train.self_rollout import loss_after, own_past_loss, redraw


def make_model(kind=CausalDiT, **options):
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = kind(width=48, depth=4, heads=4, size=8, **{"window": 8, **options})
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model


def test_the_rule_by_hand():
    numbers, rule = torch.arange(24), KeyFrames(recent=3, every=8, reach=20)
    assert numbers[rule(torch.tensor(16), numbers)].tolist() == [0, 8, 14, 15, 16]
    assert numbers[rule(torch.tensor(20), numbers)].tolist() == [8, 16, 18, 19, 20]
    assert numbers[rule(torch.tensor(1), numbers)].tolist() == [0, 1]


@pytest.mark.parametrize("rule", [KeyFrames(3, 8, 20), KeyFrames(), KeyFrames(8, 4, 8)])
def test_a_frame_that_was_thrown_away_is_never_needed_again(rule):
    numbers = torch.arange(200)
    look = rule(numbers[:, None], numbers)
    for then in range(200):
        when = look[:, then].nonzero().flatten().tolist()
        assert when == list(range(then, then + len(when)))


def test_the_memory_has_a_fixed_size():
    model, past, sizes = make_model(rule=KeyFrames(4, 4, 16)), Past(), []
    with torch.no_grad():
        for _ in range(60):
            model(torch.randn(1, 1, 3, 8, 8), torch.ones(1, 1), past, keep=True)
            sizes += [len(numbers) for _, _, numbers in past.notes.values()]
    assert max(sizes) == 4 + 3
    assert all(key.shape[-2] == len(n) for key, _, n in past.notes.values())


def test_key_frames_give_the_same_video_with_and_without_notes():
    model = make_model(rule=KeyFrames(2, 4, 10)).requires_grad_(False)
    start, noise = torch.randn(2, 2, 3, 8, 8), torch.randn(2, 16, 3, 8, 8)
    fast, slow = (roll_out(model, start, 18, 2, noise=noise, cached=c) for c in (True, False))
    assert torch.allclose(fast, slow, atol=1e-5)


def test_the_copy_keeps_the_given_frames_and_has_no_gradients():
    model, clips = make_model(), torch.rand(3, 6, 3, 8, 8) * 2 - 1
    copy = redraw(model, clips, given=2)
    assert copy.shape == clips.shape and not copy.requires_grad
    assert torch.equal(copy[:, :2], clips[:, :2])
    assert (copy[:, 2:] != clips[:, 2:]).any() and copy.abs().max() <= 1


def test_with_little_noise_the_copy_stays_close_to_the_real_clip():
    model, clips = make_model(), torch.rand(8, 6, 3, 8, 8) * 2 - 1
    near, far = (
        (redraw(model, clips, strength=strength) - clips).square().mean() for strength in (0.01, 50)
    )
    assert near < 0.02 < 0.2 < far


def test_a_perfect_model_makes_a_perfect_copy():
    """The way from the noisy frame to the end is right: one step with the size 1 - t."""
    clips = torch.rand(4, 5, 3, 8, 8) * 2 - 1

    class Perfect:
        def __call__(self, x_t, t, past, first=None, keep=False, hints=None):
            if keep:
                past.frames += x_t.shape[1]
                return x_t
            truth = clips[:, past.frames : past.frames + 1]
            return (truth - x_t) / (1 - t)[..., None, None, None]

    assert torch.allclose(redraw(Perfect(), clips), clips, atol=1e-4)


def test_the_loss_reads_the_copy_and_asks_for_the_real_frames():
    calls, copy, real = [], torch.zeros(2, 5, 3, 8, 8), torch.randn(2, 5, 3, 8, 8)

    def answer(x_t, t, past, first=None, keep=False, hints=None):
        calls.append({"x": x_t, "t": t, "keep": keep, "first": first, "hints": hints})
        if keep:
            return x_t
        right = (real - x_t) / (1 - t).clamp_min(1e-6)[..., None, None, None]
        right[:, :2] = 1000  # the given frames do not count
        return right

    hints = torch.randint(5, (2, 5))
    assert loss_after(answer, copy, real, hints) < 1e-3
    read, draw = calls
    assert read["keep"] is True and torch.equal(read["x"], copy) and (read["t"] == 1).all()
    assert draw["keep"] is False and draw["first"] == 0
    assert torch.equal(read["hints"], hints) and torch.equal(draw["hints"], hints)


def test_the_past_makes_a_difference():
    """Once, the past was read, but not kept."""
    model, clips = make_model(), torch.rand(2, 6, 3, 8, 8)
    losses = []
    for past_clips in (clips, -clips):
        torch.manual_seed(5)
        losses.append(loss_after(model, past_clips, clips).item())
    assert losses[0] != losses[1]


def test_all_weights_learn_from_the_own_past():
    model = make_model(ActionDiT)
    own_past_loss(model, torch.rand(2, 6, 3, 8, 8), torch.randint(6, (2, 6))).backward()
    for name, weights in model.named_parameters():
        if weights.requires_grad and "label" not in name:
            assert weights.grad is not None and weights.grad.any(), name


def test_recent_is_a_special_case():
    numbers = torch.arange(40)
    one, two = (rule(numbers[:, None], numbers) for rule in (Recent(6), KeyFrames(6, 1, 6)))
    assert torch.equal(one, two)
