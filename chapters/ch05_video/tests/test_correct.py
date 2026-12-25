"""Turned arrows measure distances, and the video model sees all frames."""

import pytest
import torch

from flowworld.models.rope import turn, turn_angles
from flowworld.models.video_dit import VideoDiT


def test_a_quarter_turn_by_hand():
    turned = turn(torch.tensor([[1.0, 0.0]]), torch.tensor([[torch.pi / 2]]))
    assert torch.allclose(turned, torch.tensor([[0.0, 1.0]]), atol=1e-6)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_fit_depends_only_on_the_distance_in_time_height_and_width(axis):
    torch.manual_seed(0)
    query, key = torch.randn(2, 48, dtype=torch.float64)

    def fit(a, b):
        angles = turn_angles(torch.tensor([a, b], dtype=torch.float64), 48)
        return turn(query, angles[0]) @ turn(key, angles[1])

    a, b = [2.0, 3.0, 4.0], [5.0, 1.0, 4.0]
    moved = [[v + 6 * (i == axis) for i, v in enumerate(place)] for place in (a, b)]
    assert torch.allclose(fit(a, b), fit(*moved))  # both moved: the same distance
    assert not torch.allclose(fit(a, b), fit(a, moved[1]), atol=1e-3)  # only one moved


def test_the_axes_share_all_arrows_and_the_length_stays():
    angles = turn_angles(torch.rand(7, 3), 32)
    assert angles.shape == (7, 16)
    x = torch.randn(2, 7, 32)
    assert torch.allclose(turn(x, angles).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def awake(**options):
    """A model with small random weights, because a new one always answers 0."""
    torch.manual_seed(0)
    model = VideoDiT(width=48, depth=2, heads=2, frames=8, **options)
    for weights in model.parameters():
        if weights.requires_grad:
            weights.data += 0.1 * torch.randn_like(weights)
    return model


@pytest.mark.parametrize("attention", ["split", "full"])
def test_a_new_model_answers_zero_and_a_change_reaches_all_frames(attention):
    clips, t = torch.randn(2, 8, 3, 32, 32), torch.rand(2)
    assert not VideoDiT(48, 2, 2, frames=8, attention=attention)(clips, t).any()
    model, changed = awake(attention=attention), clips.clone()
    changed[:, 0] += 1
    with torch.no_grad():
        difference = (model(clips, t) - model(changed, t)).abs().amax(dim=(0, 2, 3, 4))
    assert difference.shape == (8,) and difference.min() > 0


@pytest.mark.parametrize("attention", ["split", "full"])
@pytest.mark.parametrize("time_positions", [True, False])
def test_only_a_model_without_time_positions_ignores_the_order(attention, time_positions):
    model = awake(attention=attention, time_positions=time_positions)
    clips, t, order = torch.randn(1, 8, 3, 32, 32), torch.rand(1), torch.randperm(8)
    with torch.no_grad():
        same = torch.allclose(model(clips[:, order], t), model(clips, t)[:, order], atol=1e-4)
    assert same is not time_positions


def test_each_frame_may_have_its_own_flow_time():
    """Chapter 12 needs this. The same time for all frames must give the same answer as one time."""
    model, clips = awake(), torch.randn(2, 8, 3, 32, 32)
    t = torch.tensor([0.2, 0.7])
    with torch.no_grad():
        assert torch.allclose(model(clips, t), model(clips, t[:, None].expand(2, 8)))
        assert not torch.allclose(model(clips, t), model(clips, torch.rand(2, 8)), atol=1e-3)


def test_shorter_clips_work_too():
    assert awake()(torch.randn(1, 5, 3, 32, 32), torch.rand(1)).shape == (1, 5, 3, 32, 32)
