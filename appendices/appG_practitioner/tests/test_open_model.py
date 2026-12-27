"""The recipe works on a tiny model with random weights. Nothing is downloaded."""

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers", reason="needs: uv sync --group compare")
from diffusers import WanTransformer3DModel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from open_model import (  # noqa: E402
    OpenVideoModel,
    by_latent,
    draw,
    make_world,
    next_frame,
    times,
)

from flowworld.flow.paths import flow_loss  # noqa: E402
from flowworld.train.diffusion_forcing import noisy_past_loss  # noqa: E402
from flowworld.train.lora import LoRALayer, add_lora, merge_lora, small_file  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    wan = WanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=12, in_channels=4, out_channels=4,
        text_dim=8, freq_dim=16, ffn_dim=32, num_layers=2,
    )  # fmt: skip
    return OpenVideoModel(wan).eval()


@pytest.fixture
def clips():
    return torch.randn(2, 5, 4, 4, 8, generator=torch.Generator().manual_seed(1))


@pytest.fixture
def words():
    return torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(2))


def test_the_adapter_turns_time_direction_and_axes(model, clips, words):
    ours = model(clips, torch.tensor([0.25, 0.25]), words)
    theirs = model.wan(clips.transpose(1, 2), torch.tensor([750.0, 750.0]), words).sample
    assert ours.shape == clips.shape
    assert torch.equal(ours, -theirs.transpose(1, 2))


def test_one_time_per_frame_can_also_be_the_same_time(model, clips, words):
    whole = model(clips, torch.full((2,), 0.4), words)
    assert torch.allclose(model(clips, torch.full((2, 5), 0.4), words), whole, atol=1e-5)


def test_a_world_never_sees_the_future(model, clips, words):
    world, t, hints = make_world(model, buttons=5), torch.rand(2, 5), torch.randint(5, (2, 5, 4))
    torch.nn.init.normal_(world.wan.condition_embedder.time_embedder.table.weight)
    before = world(clips, t, words, hints)
    for frame in range(1, 5):
        for what in ("picture", "time", "button"):
            new_clips, new_t, new_hints = clips.clone(), t.clone(), hints.clone()
            if what == "picture":
                new_clips[:, frame] += 1
            elif what == "time":
                new_t[:, frame] = 1 - new_t[:, frame]
            else:
                new_hints[:, frame] = (new_hints[:, frame] + 1) % 5
            after = world(new_clips, new_t, words, new_hints)
            assert torch.allclose(after[:, :frame], before[:, :frame], atol=1e-6), what
            assert not torch.allclose(after[:, frame], before[:, frame], atol=1e-4), what


def test_new_buttons_do_nothing_at_first(model, clips, words):
    world, t = make_world(model, buttons=3), torch.rand(2, 5)
    hints = torch.randint(3, (2, 5, 4))
    without = world(clips, t, words)
    assert torch.equal(world(clips, t, words, hints), without)


def test_a_single_frame_is_the_same_for_model_and_world(model, clips, words):
    t = torch.full((2, 1), 0.3)
    before = model(clips[:, :1], t, words)
    assert torch.allclose(make_world(model, 3)(clips[:, :1], t, words), before, atol=1e-5)


def test_add_on_tables_start_as_nothing_and_can_be_merged(model, clips, words):
    t = torch.full((2,), 0.5)
    before = model(clips, t, words)
    add_lora(model.wan, rank=2)
    layers = [part for part in model.modules() if isinstance(part, LoRALayer)]
    assert len(layers) == 2 * 10  # 4 in each attention and 2 in the thinking part, in 2 blocks
    assert torch.equal(model(clips, t, words), before)
    for layer in layers:
        torch.nn.init.normal_(layer.up.weight, std=0.1)
    tuned = model(clips, t, words)
    assert not torch.allclose(tuned, before, atol=1e-3)
    merge_lora(model)
    assert torch.allclose(model(clips, t, words), tuned, atol=1e-5)


@pytest.mark.parametrize("kind", ["video", "world"])
def test_only_the_new_parts_learn_one_small_batch(model, clips, words, kind):
    add_lora(model.wan, rank=8)
    hints = torch.randint(3, (2, 5, 4))
    if kind == "world":
        make_world(model, buttons=3)
    frozen = {n: w.clone() for n, w in model.named_parameters() if not w.requires_grad}
    learn = [w for w in model.parameters() if w.requires_grad]
    optimizer = torch.optim.AdamW(learn, lr=1e-2)
    losses = []
    for _ in range(150):
        torch.manual_seed(5)  # always the same noise, so that the model can learn it by heart
        if kind == "world":
            loss = noisy_past_loss(lambda x, t, hints: model(x, t, words, hints), clips, hints)
        else:
            loss = flow_loss(lambda x, t: model(x, t, words), clips)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]
    assert all(torch.equal(w, frozen[n]) for n, w in model.named_parameters() if n in frozen)
    assert ("wan.condition_embedder.time_embedder.table.weight" in small_file(model)) == (
        kind == "world"
    )


def test_buttons_go_to_the_right_latent_frame():
    assert by_latent(torch.arange(1, 10)).tolist() == [[0, 0, 0, 1], [2, 3, 4, 5], [6, 7, 8, 9]]
    with pytest.raises(ValueError, match="1, 5, 9"):
        by_latent(torch.arange(8))


def test_the_times_match_the_shift_of_wan():
    from diffusers import FlowMatchEulerDiscreteScheduler

    theirs = FlowMatchEulerDiscreteScheduler(shift=3.0)
    theirs.set_timesteps(sigmas=[1 - i / 10 for i in range(10)])
    assert times(10) == pytest.approx((1 - theirs.sigmas).tolist(), abs=1e-5)


def test_drawing_keeps_the_past_and_the_shape(model, clips, words):
    assert draw(model, clips, words, 0 * words, steps=2).shape == clips.shape
    make_world(model, buttons=3)
    hints = torch.randint(3, (2, 5, 4))
    longer = next_frame(model, clips[:, :4], words, hints, torch.randn(2, 1, 4, 4, 8), steps=2)
    assert longer.shape == clips.shape
    assert torch.equal(longer[:, :4], clips[:, :4])
