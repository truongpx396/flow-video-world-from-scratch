"""Compare each new part with values worked out by hand."""

import runpy
from pathlib import Path

import pytest
import torch

from flowworld.flow.paths import flow_loss, mix, pick_times, sample
from flowworld.models.point_mlp import PointMLP

CHAPTER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "summary.py"))


def test_the_step_worked_out_by_hand():
    x_t, velocity = mix(torch.tensor([[6.0]]), torch.tensor([[2.0]]), torch.tensor([0.25]))
    assert x_t.item() == 3.0
    assert velocity.item() == 4.0
    assert (x_t + 0.75 * velocity).item() == 6.0  # the rest of the path ends at the data


def test_target_is_data_minus_noise_and_the_ends_are_right():
    data, noise = torch.randn(8, 3, 5), torch.randn(8, 3, 5)
    assert torch.equal(mix(data, noise, torch.rand(8))[1], data - noise)
    assert torch.equal(mix(data, noise, torch.zeros(8))[0], noise)
    assert torch.equal(mix(data, noise, torch.ones(8))[0], data)


def test_each_example_uses_its_own_time():
    data, noise = torch.ones(3, 2), torch.zeros(3, 2)
    x_t, _ = mix(data, noise, torch.tensor([0.0, 0.5, 1.0]))
    assert x_t.tolist() == [[0, 0], [0.5, 0.5], [1, 1]]


@pytest.mark.parametrize("how", ["uniform", "logit-normal"])
def test_times_are_between_0_and_1_with_the_middle_at_one_half(how):
    t = pick_times(20_000, how)
    assert 0 <= t.min() and t.max() <= 1
    assert abs(t.median().item() - 0.5) < 0.02


def test_middle_heavy_times_have_more_values_near_one_half():
    def middle(how):
        return ((pick_times(20_000, how) - 0.5).abs() < 0.25).float().mean().item()

    assert abs(middle("uniform") - 0.5) < 0.02
    assert middle("logit-normal") > 0.7


def test_unknown_time_choice_is_an_error():
    with pytest.raises(ValueError, match="uniform"):
        pick_times(4, "unifrom")


def test_loss_is_zero_for_a_model_that_knows_the_answer():
    """With one data point, the right velocity is known: go straight to that point."""
    point = torch.tensor([1.0, -2.0])

    def perfect(x_t, t):
        return (point - x_t) / (1 - t[:, None])

    # Uniform times can be very close to 1, where the division is less exact.
    assert flow_loss(perfect, point.repeat(256, 1), "logit-normal").item() < 1e-4


def test_euler_steps_follow_the_arrows():
    noise = torch.tensor([[2.0]])
    moments = sample(lambda x, t: torch.full_like(x, 4.0), noise, steps=4)
    assert [m.item() for m in moments] == [2, 3, 4, 5, 6]


def test_model_is_asked_at_the_right_times():
    asked = []

    def model(x, t):
        asked.append(t[0].item())
        return torch.zeros_like(x)

    sample(model, torch.zeros(3, 2), steps=4)
    assert asked == [0, 0.25, 0.5, 0.75]


def test_model_gives_one_arrow_per_point_and_uses_the_time():
    model = PointMLP(width=16, depth=2)
    points = torch.randn(5, 2)
    early, late = model(points, torch.zeros(5)), model(points, torch.ones(5))
    assert early.shape == (5, 2)
    assert not torch.allclose(early, late)


def test_scores_know_real_points_from_noise_and_from_a_missing_part():
    face, score = CHAPTER["face_points"], CHAPTER["score_points"]
    torch.manual_seed(0)
    real = score(face(2000))
    assert real["on_shape"] > 0.98 and real["covered"] > 0.98
    assert score(torch.randn(2000, 2))["on_shape"] < 0.3
    one_spot = torch.tensor([[1.5, 0.0]]).repeat(2000, 1)
    assert score(one_spot)["on_shape"] == 1 and score(one_spot)["covered"] < 0.1


def test_diffusion_answer_becomes_our_velocity():
    x_t, velocity, t = CHAPTER["from_diffusion"](2.2, noise=1.0, keep=0.8, add=0.6)
    assert x_t == pytest.approx(2.2 / 1.4)
    assert velocity == pytest.approx(1.0)
    assert t == pytest.approx(0.8 / 1.4)
    data, noise = torch.randn(9), torch.randn(9)
    x_t, got, t = CHAPTER["from_diffusion"](0.28 * data + 0.96 * noise, noise, 0.28, 0.96)
    ours, velocity = mix(data, noise, torch.full((9,), t))  # the same point on our own path
    assert torch.allclose(x_t, ours, atol=1e-5) and torch.allclose(got, velocity, atol=1e-5)
