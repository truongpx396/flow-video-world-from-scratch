"""Gradients worked out by hand agree with PyTorch, and the pictures are what the text says."""

import runpy
from pathlib import Path

import pytest
import torch

CHAPTER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "summary.py"))


@pytest.mark.parametrize("weight, x, answer", [(1.0, 2.0, 6.0), (3.0, 2.0, 6.0), (-0.5, 4.0, 1.0)])
def test_the_rule_for_one_weight(weight, x, answer):
    by_hand = 2 * (weight * x - answer) * x
    w = torch.tensor(weight, requires_grad=True)
    ((w * x - answer) ** 2).backward()
    assert w.grad.item() == pytest.approx(by_hand)


@pytest.mark.parametrize("first, second, x", [(1.5, 2.0, 2.0), (-1.5, 2.0, 2.0), (0.3, -0.7, 4.0)])
def test_the_way_back_through_two_layers(first, second, x):
    answer = 5.0
    middle = max(first * x, 0.0)
    of_guess = 2 * (second * middle - answer)
    of_second = of_guess * middle
    of_first = of_guess * second * (first * x > 0) * x
    a, b = (torch.tensor(v, requires_grad=True) for v in (first, second))
    ((b * torch.relu(a * x) - answer) ** 2).backward()
    assert a.grad.item() == pytest.approx(of_first)
    assert b.grad.item() == pytest.approx(of_second)


def test_the_way_back_through_a_whole_batch():
    """The same rules with grids of numbers, for the average loss of 8 examples."""
    torch.manual_seed(0)
    x, answer = torch.randn(8, 2), torch.randn(8, 3)
    a, b = torch.randn(2, 5, requires_grad=True), torch.randn(5, 3, requires_grad=True)
    ((torch.relu(x @ a) @ b - answer) ** 2).mean().backward()
    with torch.no_grad():
        middle = torch.relu(x @ a)
        of_guess = 2 * (middle @ b - answer) / answer.numel()
        of_middle = of_guess @ b.T * (x @ a > 0)
    assert torch.allclose(b.grad, middle.T @ of_guess, atol=1e-6)
    assert torch.allclose(a.grad, x.T @ of_middle, atol=1e-6)


def test_places_and_colors_belong_together():
    picture, places = CHAPTER["face_picture"](48), CHAPTER["places_of"](CHAPTER["face_picture"](48))
    assert picture.shape == (48, 48, 3) and places.shape == (48 * 48, 2)
    assert places[0].tolist() == [-3, -3] and places[47].tolist() == [-3, 3]  # the first row
    assert picture[0, 0].argmax() == 2  # the corner is blue
    assert picture[24, 24].argmax() == 0  # the nose is yellow: red is its strongest part


def test_without_a_bend_the_network_is_one_straight_layer():
    network = CHAPTER["painter"](bend=torch.nn.Identity)
    a, b = torch.randn(2, 4, 2)
    middle = network((a + b) / 2)
    assert torch.allclose(middle, (network(a) + network(b)) / 2, atol=1e-5)
