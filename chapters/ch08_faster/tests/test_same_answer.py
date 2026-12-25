"""The cheaper versions give the same answers, and our optimizer agrees with PyTorch."""

import copy

import pytest
import torch

from flowworld.models.video_dit import VideoDiT
from flowworld.train.optimizers import MuonAdamW
from flowworld.train.speed import lower_precision, save_memory


def make_model():
    torch.manual_seed(0)
    model = VideoDiT(width=48, depth=4, heads=2, frames=4)
    for weights in model.parameters():  # a new model answers 0, which would hide mistakes
        if weights.requires_grad:
            torch.nn.init.normal_(weights, std=0.05)
    return model


def answers(model, precision="float32"):
    torch.manual_seed(1)
    x, t = torch.randn(2, 4, 3, 32, 32), torch.rand(2)
    label = torch.tensor([1, 5])
    with lower_precision(torch.device("cpu"), precision):
        velocity = model(x, t, label)
    velocity.float().square().mean().backward()
    return velocity.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("precision", ["float32", "bf16"])
def test_saving_memory_changes_nothing(precision):
    model = make_model()
    velocity, gradients = answers(copy.deepcopy(model), precision)
    velocity_2, gradients_2 = answers(save_memory(copy.deepcopy(model)), precision)
    assert torch.equal(velocity, velocity_2)
    assert gradients.keys() == gradients_2.keys()
    for name in gradients:
        assert torch.allclose(gradients[name], gradients_2[name], atol=1e-6), name


def test_lower_precision_is_close():
    model = make_model()
    exact, rounded = answers(copy.deepcopy(model))[0], answers(copy.deepcopy(model), "bf16")[0]
    assert (exact - rounded).abs().max() < 0.05 * exact.abs().max()


def train(optimizer_for, name):
    """Ten steps with fixed random gradients."""
    torch.manual_seed(0)
    model = torch.nn.ModuleDict({name: torch.nn.Linear(24, 16, bias=False)})
    optimizer = optimizer_for(model)
    for _ in range(10):
        model[name].weight.grad = torch.randn(16, 24)
        optimizer.step()
    return model[name].weight.detach()


def test_muon_agrees_with_pytorch():
    ours = train(lambda model: MuonAdamW(torch.nn.ModuleDict({"blocks": model}), lr=0.01), "x")
    theirs = train(
        lambda model: torch.optim.Muon(
            model.parameters(), lr=0.01, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
        ),
        "x",
    )
    start = train(lambda model: torch.optim.SGD(model.parameters(), lr=0.0), "x")
    assert (ours - theirs).norm() < 0.02 * (theirs - start).norm()


def test_adamw_agrees_with_pytorch():
    ours = train(lambda model: MuonAdamW(model, lr=0.01), "x")
    theirs = train(
        lambda model: torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01), "x"
    )
    assert torch.allclose(ours, theirs, atol=1e-6)
