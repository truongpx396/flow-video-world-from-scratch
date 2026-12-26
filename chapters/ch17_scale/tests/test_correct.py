"""Experts, specialists, and windows do what they promise, and the formula matches our numbers."""

import pytest
import torch

from flowworld.core.budget import Clips, training_work, work_per_clip
from flowworld.models.dit import Block, DiT
from flowworld.models.moe import ExpertLayer, NoiseExperts, use_experts
from flowworld.models.video_dit import VideoDiT
from flowworld.models.window_attention import use_windows


def test_the_formula_of_the_page():
    assert work_per_clip(4, 2, Clips(frames=2, patches=3)) == 5088
    assert training_work(4, 2, Clips(frames=2, patches=3), 1) == 15264


def test_one_expert_equals_a_normal_layer():
    normal, alone = Block(16, 2).think, ExpertLayer(16, experts=1)
    alone.experts[0].load_state_dict(normal.state_dict())
    x = torch.randn(2, 3, 5, 16)
    assert torch.allclose(alone(x), normal(x), atol=1e-6)
    assert alone.uneven.item() == pytest.approx(1)


def test_new_layers_live_where_the_model_lives():
    model = VideoDiT(16, 2, 2, 8, 7, 16, attention="full")
    model = model.to("meta")  # a pretend device, so no GPU is needed
    use_experts(model)
    use_windows(model, window=2)
    assert {weight.device.type for weight in model.parameters()} == {"meta"}


def test_the_answer_counts_as_much_as_the_router_trusts():
    layer = ExpertLayer(16, experts=4, active=2)
    for expert in layer.experts:
        expert.load_state_dict(layer.experts[0].state_dict())
    x = torch.randn(7, 16)
    trust = layer.router(x).softmax(-1).topk(2).values.sum(-1, keepdim=True)
    assert torch.allclose(layer(x), trust * layer.experts[0](x), atol=1e-6)
    layer(x).sum().backward()
    assert layer.router.weight.grad.abs().max() > 0  # so the router learns from the task


def test_the_router_and_the_balance_by_hand():
    layer = ExpertLayer(4, experts=4)
    layer.router.weight.data = 100 * torch.eye(4)  # token k surely goes to expert k
    everyone = layer(torch.eye(4))
    assert torch.allclose(everyone[2], layer.experts[2](torch.eye(4)[2]), atol=1e-6)
    assert layer.share.tolist() == [0.25] * 4 and layer.uneven.item() == pytest.approx(1)
    layer(torch.eye(4)[:1].repeat(8, 1))
    assert layer.share.tolist() == [1, 0, 0, 0] and layer.uneven.item() == pytest.approx(4)


def test_only_experts_with_work_learn():
    layer = ExpertLayer(4, experts=2)
    layer.router.weight.data = torch.tensor([[1.0] * 4, [-1.0] * 4])
    layer(torch.ones(3, 4)).sum().backward()
    assert layer.experts[0][0].weight.grad is not None
    assert layer.experts[1][0].weight.grad is None


def test_experts_fit_into_a_video_model():
    model = VideoDiT(16, 2, 2, 8, 4, 16)
    layers = use_experts(model, experts=3)
    assert model(torch.randn(2, 4, 3, 16, 16), torch.rand(2)).shape == (2, 4, 3, 16, 16)
    assert len(layers) == 2 and all(layer.share.sum() == pytest.approx(1) for layer in layers)


def test_each_specialist_gets_only_its_own_times():
    model = DiT(16, 2, 2, 8, 16)
    pair = NoiseExperts(model, border=0.4)
    x, t, label = torch.randn(4, 3, 16, 16), torch.tensor([0.1, 0.4, 0.9, 0.3]), torch.arange(4)
    assert torch.allclose(pair(x, t, label), model(x, t, label), atol=1e-6)  # still two copies
    torch.nn.init.ones_(pair.late.leave.bias)
    changed = (pair(x, t, label) - model(x, t, label)).flatten(1).abs().amax(1) > 0.5
    assert changed.tolist() == [False, True, True, False]
