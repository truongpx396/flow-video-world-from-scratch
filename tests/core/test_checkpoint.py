"""Checkpoints keep weights exactly, and remember the settings and data that made them."""

import pytest
import torch

from flowworld.core.checkpoint import load_checkpoint, load_training, save_checkpoint, save_training


def test_weights_and_facts_come_back_identical(tmp_path):
    model = torch.nn.Linear(4, 3)
    path = tmp_path / "model.safetensors"
    save_checkpoint(path, model.state_dict(), settings={"run": {"seed": 1}}, data="world-v1")
    weights, facts = load_checkpoint(path)
    assert all(torch.equal(weights[k], v) for k, v in model.state_dict().items())
    assert facts == {"settings": {"run": {"seed": 1}}, "data": "world-v1"}
    assert not list(tmp_path.glob("*.tmp"))


def test_a_file_without_our_facts_is_refused(tmp_path):
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(1)}, tmp_path / "other.safetensors")
    with pytest.raises(ValueError, match="settings"):
        load_checkpoint(tmp_path / "other.safetensors")


def step(model, optimizer):
    loss = (model(torch.randn(8, 4)) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def test_training_continues_exactly_where_it_stopped(tmp_path):
    def fresh():
        torch.manual_seed(3)
        model = torch.nn.Linear(4, 3)
        return model, torch.optim.AdamW(model.parameters(), lr=0.1)

    model, optimizer = fresh()
    for _ in range(3):
        step(model, optimizer)
    save_training(tmp_path / "t", model, optimizer, {"step": 3}, settings={}, data="d")
    expected = [step(model, optimizer) for _ in range(3)]

    model, optimizer = fresh()
    assert load_training(tmp_path / "t", model, optimizer) == {"step": 3}
    assert [step(model, optimizer) for _ in range(3)] == expected
