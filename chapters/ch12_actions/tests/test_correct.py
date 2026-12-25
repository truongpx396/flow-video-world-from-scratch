"""Buttons, flow times, the loss, and the game."""

import pytest
import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ACTIONS, UNKNOWN, ActionDiT, Game, led_by
from flowworld.models.causal_dit import CausalDiT
from flowworld.train.diffusion_forcing import early_times, noisy_clips, noisy_past_loss
from flowworld.world import clip as world


def make_model(**options):
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = ActionDiT(width=48, depth=2, heads=4, size=16, **{"window": 6, **options})
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


def test_each_frame_gets_the_button_before_it():
    actions = torch.tensor([[1, 1, 4, 0], [2, 3, 0, 4]])
    assert led_by(actions).tolist() == [[5, 1, 1, 4], [5, 2, 3, 0]]


def test_the_names_of_the_buttons_are_those_of_the_world():
    assert ACTIONS == tuple(world.ACTIONS)
    assert UNKNOWN == len(ACTIONS)


def test_a_missing_button_means_unknown():
    model, x, t = make_model(), torch.randn(2, 4, 3, 16, 16), torch.rand(2, 4)
    unknown = torch.full((2, 4), UNKNOWN)
    assert torch.equal(model(x, t), model(x, t, hints=unknown))
    assert not torch.equal(model(x, t), model(x, t, hints=unknown - 1))


def test_the_button_is_added_to_the_flow_time():
    model, t = make_model(), torch.rand(2, 4)
    hints = torch.randint(6, (2, 4))
    expected = CausalDiT.describe(model, t) + model.button.weight[hints]
    assert torch.allclose(model.describe(t, hints), expected)


def test_early_times_by_hand():
    half = torch.full((1,), 0.5)
    original = torch.rand
    torch.rand = lambda *_, **__: half
    try:
        assert early_times(torch.Size([1]), 3.0, "uniform").item() == pytest.approx(0.25)
        assert early_times(torch.Size([1]), 1.0, "uniform").item() == pytest.approx(0.5)
    finally:
        torch.rand = original


def test_early_times_stay_in_order_and_in_range():
    torch.manual_seed(1)
    normal = early_times(torch.Size([5, 100]), 1.0)
    torch.manual_seed(1)
    early = early_times(torch.Size([5, 100]), 5.0)
    assert (early < normal).all() and (early > 0).all() and early.shape == (5, 100)
    assert torch.equal(early.flatten().argsort(), normal.flatten().argsort())


def test_each_frame_has_its_own_flow_time_and_some_are_finished():
    clips = torch.rand(40, 10, 3, 4, 4)
    x_t, velocity, t = noisy_clips(clips, finished=0.2)
    done = t == 1
    assert 0.1 < done.float().mean() < 0.3
    assert t[~done].unique().numel() > 0.95 * (~done).sum()
    assert torch.allclose(x_t[done], clips[done])  # a finished frame has no noise
    ending = x_t + (1 - t)[..., None, None, None] * velocity
    assert torch.allclose(ending, clips, atol=1e-5)  # the velocity leads to the data


def test_finished_frames_do_not_count():
    clips = torch.randn(4, 6, 3, 8, 8)

    def answer(x_t, t, hints=None):
        """Right everywhere, except in finished frames."""
        right = (clips - x_t) / (1 - t).clamp_min(1e-6)[..., None, None, None]
        return torch.where((t == 1)[..., None, None, None], 1000.0, right)

    assert noisy_past_loss(answer, clips, finished=0.5, times="uniform") < 1e-3


def test_the_loss_hands_the_buttons_on():
    seen, buttons = [], torch.randint(5, (2, 3))

    def model(x_t, t, hints=None):
        seen.append(hints)
        return x_t

    noisy_past_loss(model, torch.randn(2, 3, 3, 8, 8), buttons)
    assert len(seen) == 1 and torch.equal(seen[0], buttons)


def test_a_game_is_a_rollout_that_waits_for_you():
    model, start = make_model(), torch.randn(1, 1, 3, 16, 16)
    buttons = ["up", "up", "none", "left", "right", "down", "down"]
    actions = torch.tensor([[ACTIONS.index(name) for name in [*buttons, "none"]]])
    torch.manual_seed(5)
    game = Game(model, start, steps=2)
    played = torch.cat([start, *(game.press(name) for name in buttons)], dim=1)
    torch.manual_seed(5)
    noise = torch.stack([torch.randn(1, 3, 16, 16) for _ in buttons], dim=1)
    made = roll_out(model, start, 8, steps=2, hints=led_by(actions), noise=noise)
    assert torch.allclose(played, made, atol=1e-5)


def test_an_unknown_button_is_an_error():
    with pytest.raises(ValueError):
        Game(make_model(), torch.zeros(1, 1, 3, 16, 16)).press("jump")
