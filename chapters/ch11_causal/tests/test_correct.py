"""The rule, the loss, and the size of the notes."""

import pytest
import torch

from flowworld.flow.rollout import next_frame_loss, roll_out, true_past_loss
from flowworld.models.causal_dit import CausalDiT, Past, Recent


def test_the_rule_by_hand():
    now = torch.arange(4)
    assert Recent(4)(now[:, None], now).int().tolist() == [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
    ]
    assert Recent(2)(now[:, None], now).int().tolist()[3] == [0, 0, 1, 1]


def test_only_the_distance_between_frames_matters():
    """A world has no first frame: the same frames give the same answer at any time."""
    torch.manual_seed(0)
    model = CausalDiT(width=48, depth=4, heads=4, window=4, size=16).requires_grad_(False)
    for weights in model.parameters():
        if not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    model.moments.zero_()
    clip, t = torch.randn(1, 4, 3, 16, 16), torch.rand(1, 4)
    assert torch.allclose(model(clip, t, first=0), model(clip, t, first=500), atol=1e-3)


def test_the_notes_never_grow_beyond_the_window():
    model = CausalDiT(width=48, depth=2, heads=4, window=5, size=16).requires_grad_(False)
    past, sizes = Past(), []
    for _ in range(12):
        model(torch.randn(1, 1, 3, 16, 16), torch.ones(1, 1), past, keep=True)
        sizes += [notes[0].shape[-2] for notes in past.notes.values()]
    assert sizes == [1, 2, 3, 4] + [5] * 8


def test_a_new_model_answers_black_and_can_have_more_frames_than_its_window():
    model = CausalDiT(48, 2, 4, window=4, size=16)
    assert (model(torch.randn(2, 9, 3, 16, 16), torch.rand(2, 9)) == -1).all()


class Spy(torch.nn.Module):
    """Notes how the loss uses the model."""

    def __init__(self, answer=None):
        super().__init__()
        self.calls, self.answer = [], answer

    def forward(self, x_t, t, past, first=None, keep=False, hints=None):
        self.calls.append({"x": x_t, "t": t, "keep": keep, "first": first, "hints": hints})
        return torch.zeros_like(x_t) if self.answer is None else self.answer(x_t, t)


def test_the_loss_reads_the_real_clip_and_draws_all_frames():
    spy, clips, hints = Spy(), torch.randn(4, 6, 3, 8, 8), torch.arange(24).view(4, 6)
    true_past_loss(spy, clips, hints)
    read, draw = spy.calls
    assert read["keep"] and torch.equal(read["x"], clips) and (read["t"] == 1).all()
    assert not draw["keep"] and draw["first"] == 0 and draw["t"].shape == (4, 6)
    assert draw["t"].unique().numel() == 24  # each frame has its own flow time
    assert torch.equal(read["hints"], hints) and torch.equal(draw["hints"], hints)


def test_the_first_frame_does_not_count():
    clips = torch.randn(4, 6, 3, 8, 8)

    def answer(x_t, t):
        """Right everywhere, except in the first frame."""
        right = (clips - x_t) / (1 - t).clamp_min(1e-6)[..., None, None, None]
        right[:, 0] = 1000
        return right

    assert next_frame_loss(Spy(answer), clips, Past(), times="uniform") < 1e-3


def test_hints_reach_the_right_frames():
    class Echo(Spy):
        def forward(self, x_t, t, past, first=None, keep=False, hints=None):
            super().forward(x_t, t, past, first, keep, hints)
            past.frames += x_t.shape[1] * keep
            return torch.zeros_like(x_t)

    spy, hints = Echo(), torch.arange(5)[None]
    roll_out(spy, torch.zeros(1, 2, 3, 8, 8), 5, steps=1, hints=hints)
    seen = [(call["keep"], call["hints"].tolist()[0]) for call in spy.calls]
    assert seen == [(True, [0, 1]), (False, [2]), (True, [2]), (False, [3]), (True, [3]),
                    (False, [4])]  # fmt: skip


@pytest.mark.parametrize("steps", [1, 3])
def test_new_frames_stay_in_the_range_of_pixels(steps):
    model = CausalDiT(48, 2, 4, window=4, size=16)
    clip = roll_out(model, torch.zeros(1, 1, 3, 16, 16), 5, steps)
    assert clip.abs().max() <= 1 and clip.shape == (1, 5, 3, 16, 16)
