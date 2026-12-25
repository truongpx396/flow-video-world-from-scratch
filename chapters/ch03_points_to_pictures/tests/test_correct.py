"""Steps, guidance, and labels agree with known answers."""

import math

import pytest
import torch

from flowworld.flow.guidance import forget_some, guided, label_loss
from flowworld.flow.samplers import euler_step, generate, heun_step
from flowworld.models.conv_net import ConvNet, waves


def test_the_steps_worked_out_by_hand():
    one = torch.tensor([[1.0]])

    def arrow(x, t):
        return x

    assert generate(arrow, one, 1, euler_step).item() == 2
    assert generate(arrow, one, 2, euler_step).item() == 2.25
    assert heun_step(arrow, one, 0, 1).item() == 2.5


@pytest.mark.parametrize("step", [euler_step, heun_step])
def test_samplers_reach_the_known_solution_for_round_clouds(step):
    """If the data is a round cloud with spread s, noise x must end exactly at s * x."""
    s = 0.3

    def exact(x, t):
        t = t[:, None]
        return x * (t * s**2 - (1 - t)) / ((1 - t) ** 2 + t**2 * s**2)

    noise = torch.randn(50, 2, dtype=torch.float64)
    errors = [(generate(exact, noise, n, step) - s * noise).abs().max().item() for n in (50, 400)]
    assert errors[1] < 0.01
    assert errors[1] < errors[0] / 5  # more steps come closer


def test_heun_is_closer_than_euler_with_the_same_number_of_questions():
    one = torch.ones(1, 1, dtype=torch.float64)

    def arrow(x, t):
        return x

    heun = abs(generate(arrow, one, 10, heun_step).item() - math.e)
    euler = abs(generate(arrow, one, 19, euler_step).item() - math.e)
    assert heun < euler


def test_the_model_is_never_asked_at_the_very_end():
    """At t = 1 there is no noise, and the model has never practiced that."""
    asked = []

    def model(x, t):
        asked.append(t[0].item())
        return torch.zeros_like(x)

    generate(model, torch.zeros(2, 3), steps=5)
    assert len(asked) == 2 * 5 - 1 and max(asked) < 1


def test_guidance_of_one_changes_nothing_and_zero_ignores_the_label():
    torch.manual_seed(0)
    model, label = ConvNet(width=8), torch.tensor([1, 5])
    x_t, t = torch.randn(2, 3, 32, 32), torch.rand(2)
    assert torch.equal(guided(model, label, 1)(x_t, t), model(x_t, t, label))
    assert torch.allclose(guided(model, label, 0)(x_t, t), model(x_t, t))
    expected = 4 * model(x_t, t, label) - 3 * model(x_t, t)
    assert torch.allclose(guided(model, label, 4)(x_t, t), expected, atol=1e-5)


def test_some_labels_are_hidden_and_the_others_stay():
    label = torch.randint(12, (20_000,))
    after = forget_some(label, 12, share=0.25)
    assert abs((after == 12).float().mean().item() - 0.25) < 0.02
    assert torch.equal(after[after != 12], label[after != 12])


def test_no_label_is_the_same_as_the_number_for_no_label():
    model = ConvNet(width=8)
    x_t, t = torch.randn(2, 3, 32, 32), torch.rand(2)
    assert torch.equal(model(x_t, t), model(x_t, t, torch.full((2,), model.labels)))
    assert not torch.allclose(model(x_t, t), model(x_t, t, torch.zeros(2, dtype=int)))


def test_the_label_reaches_the_loss():
    seen = []

    class Spy:
        labels = 12

        def __call__(self, x_t, t, label):
            seen.append(label)
            return torch.zeros_like(x_t)

    label_loss(Spy(), torch.zeros(50, 3, 8, 8), torch.full((50,), 7))
    assert set(seen[0].tolist()) <= {7, 12} and 7 in seen[0]


def test_waves_tell_close_numbers_apart():
    assert waves(torch.rand(2, 5), 64).shape == (2, 5, 64)
    a, b = waves(torch.tensor([0.50, 0.51]))
    assert (a - b).abs().max() > 0.5
