"""Generated from chapters/ch17_scale/main.py. Edit that file instead.

Run: python chapters/ch17_scale/summary.py --config chapters/ch17_scale/configs/smoke.toml
"""

import copy

import torch
from torch import nn


class ExpertLayer(nn.Module):
    """Several small networks. A router sends each token [.., D] to the `active` best ones."""

    def __init__(self, width, experts=4, active=1):
        super().__init__()
        self.router, self.active = nn.Linear(width, experts, bias=False), active
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
            for _ in range(experts)
        )

    def forward(self, x):
        rows, count = x.flatten(0, -2), len(self.experts)
        trust = self.router(rows).softmax(dim=-1)
        best, who = trust.topk(self.active, dim=-1)
        answer = torch.zeros_like(rows)
        for number, expert in enumerate(self.experts):
            row, place = (who == number).nonzero(as_tuple=True)
            if len(row):  # an expert works only for its own tokens
                answer = answer.index_add(0, row, best[row, place, None] * expert(rows[row]))
        self.share = torch.bincount(who.flatten(), minlength=count) / who.numel()
        self.uneven = count * (self.share * trust.mean(dim=0)).sum()  # 1 is perfect
        return answer.view_as(x)


def use_experts(model, experts=4, active=1):
    """Replace the thinking part of each block. Returns the new layers."""
    layers = []
    for block in model.blocks:
        old = block.think[0].weight
        block.think = ExpertLayer(old.shape[1], experts, active).to(old.device)
        layers.append(block.think)
    return layers


class NoiseExperts(nn.Module):
    """Two models: `early` for noisy examples, and `late` for nearly finished ones."""

    def __init__(self, model, border=0.5):
        super().__init__()
        self.early, self.late, self.border = model, copy.deepcopy(model), border

    def forward(self, x_t, t, *more):
        """`t` is [B]. `more` are other facts per example, such as labels, or `None`."""
        answer = torch.zeros_like(x_t)
        for part, mine in ((self.early, t < self.border), (self.late, t >= self.border)):
            if mine.any():
                rest = (None if one is None else one[mine] for one in more)
                answer = answer.index_put((mine,), part(x_t[mine], t[mine], *rest))
        return answer


import torch
import torch.nn.functional as F

from flowworld.models.attention import Attention


def nearby(x, causal):
    """For pieces [.., C, L, D]: each piece together with the one before it, and the one after."""
    nothing = torch.zeros_like(x[..., :1, :, :])
    before = torch.cat([nothing, x[..., :-1, :, :]], dim=-3)
    after = [] if causal else [torch.cat([x[..., 1:, :, :], nothing], dim=-3)]
    return torch.cat([before, x, *after], dim=-2)


def who_sees_whom(pieces, frames, window, patches, causal, device):
    """A mask [pieces, tokens in a piece, tokens nearby]. `True` means: may look."""
    number = torch.arange(pieces * window, device=device).view(pieces, window)
    others = [number - window, number] + [number + window] * (not causal)
    others = torch.cat(others, dim=1)[:, None]
    away = number[:, :, None] - others
    look = (away.abs() < window) & (others >= 0) & (others < frames)
    look = look & (away >= 0) if causal else look
    look = look | (number[:, :, None] >= frames)  # frames that only fill up the last piece
    return look.repeat_interleave(patches, 1).repeat_interleave(patches, 2)


class WindowAttention(Attention):
    """Tokens [.., T * N, D] of T frames look only at frames less than `window` away."""

    def __init__(self, width, heads, patches, window, causal=False):
        super().__init__(width, heads)
        self.patches, self.window, self.causal = patches, window, causal

    def forward(self, x, turn=None, mask=None):
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)
        if turn is not None:
            query, key = turn(query), turn(key)
        length = self.window * self.patches
        tokens = x.shape[-2]
        query, key, value = (
            F.pad(y, (0, 0, 0, -tokens % length)).unflatten(-2, (-1, length))
            for y in (query, key, value)
        )
        key, value = nearby(key, self.causal), nearby(value, self.causal)
        frames, pieces = tokens // self.patches, query.shape[-3]
        look = who_sees_whom(pieces, frames, self.window, self.patches, self.causal, x.device)
        rows = [y.flatten(0, -5) for y in (query, key, value)]  # [B, heads, pieces, L, D / heads]
        answer = F.scaled_dot_product_attention(*rows, attn_mask=look)
        answer = answer.flatten(-3, -2)[..., :tokens, :].unflatten(0, x.shape[:-2])
        return self.out(answer.transpose(-3, -2).flatten(-2))


def use_windows(model, window, causal=False):
    """Give each block of a video model with full attention a window. The weights stay."""
    for block in model.blocks:
        old, patches = block.ask, len(model.places)
        block.ask = WindowAttention(len(old.out.bias), old.heads, patches, window, causal)
        block.ask.to(old.out.bias.device).load_state_dict(old.state_dict())
    return model


import json
import math

import torch

from flowworld.core.config import ConfigError
from flowworld.core.estimate import in_words, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.paths import mix, pick_times
from flowworld.models.moe import NoiseExperts, use_experts
from flowworld.models.video_dit import VideoDiT
from flowworld.models.window_attention import use_windows
from flowworld.world.batches import clip_batch

EXPERIMENTS = {
    "quarter": "a quarter of the steps",
    "half": "half of the steps",
    "baseline": "all steps",
    "token-experts": "4 experts, balanced",
    "not-balanced": "4 experts, without balancing",
    "noise-experts": "half of the steps together, then two specialists",
    "full-attention": "every token looks at every token",
    "window": "every token looks at 4 frames",
}


def build(config, name):
    """The model of one experiment, and its layers with experts."""
    size, world = config.model, config.world
    kind = "full" if name in ("full-attention", "window") else "split"
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model = VideoDiT(*shape, attention=kind)
    nn.init.constant_(model.leave.bias, -1.0)
    if name == "window":
        use_windows(model, 4)
    return model, use_experts(model) if name in ("token-experts", "not-balanced") else []


def flow_loss(model, clips, noise, t, labels):
    """The usual loss of flow matching."""
    x_t, way = mix(clips, noise, t)
    return (model(x_t, t, labels) - way).square().mean()


def teach(model, layers, config, device, steps, times=(0.0, 1.0), balance=0.0, slow=1.0):
    """Train for some steps. Returns the seconds for one of them."""
    settings, (low, high) = config.train, times
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)

    def one_step(step=0):
        optimizer.param_groups[0]["lr"] = (
            slow * settings.lr * min(1, (step + 1) / 100, 5 * (1 - step / steps)))
        clips, labels = clip_batch(settings.batch, config.world, device)
        t = low + (high - low) * pick_times(len(clips), config.flow.time_sampling, device)
        loss = flow_loss(model, clips, torch.randn_like(clips), t, labels)
        optimizer.zero_grad()
        (loss + balance * sum(layer.uneven for layer in layers)).backward()
        optimizer.step()
        return loss.item()

    for step in range(steps):
        one_step(step)
    return seconds_per_step(one_step, warmup=1, repeats=3)


@torch.no_grad()
def exam(config, model, device, rounds=8):
    """The average error on the same new clips, with the same noise and flow times."""
    torch.manual_seed(12345)
    total = 0.0
    for _ in range(rounds):
        clips, labels = clip_batch(config.train.batch, config.world, device)
        t = torch.rand(len(clips), device=device)
        total += flow_loss(model, clips, torch.randn_like(clips), t, labels).item() / rounds
    return total


def experiment(config, name, device):
    """One line of the table: the error on new clips, the time of a step, and the shares."""
    torch.manual_seed(config.run.seed)
    model, layers = build(config, name)
    model, steps = model.to(device), config.train.steps
    steps = steps // {"quarter": 4, "half": 2, "noise-experts": 2}.get(name, 1)
    balance = 0.01 if name == "token-experts" else 0.0
    seconds = teach(model, layers, config, device, steps, balance=balance)
    if name == "noise-experts":
        model = NoiseExperts(model)
        teach(model.early, [], config, device, steps // 2, (0.0, 0.5), slow=0.5)
        teach(model.late, [], config, device, steps // 2, (0.5, 1.0), slow=0.5)
    facts = {"error": exam(config, model, device), "seconds_per_step": seconds}
    if layers:
        facts["largest_share"] = max(layer.share.max().item() for layer in layers)
    return facts


def run_chapter(argv):
    """Do all experiments, one after the other, and save each result at once."""
    config, device, resume = parse_command(argv)
    if config.train.steps < 8:
        raise ConfigError("`train.steps` must be at least 8, because one run gets a quarter of it")
    run = Run(config, "ch17", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown after the first experiment | download: none | cost: none", flush=True)
    path = run.folder / "experiments.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    with run.meter:
        for name, about in EXPERIMENTS.items():
            if name in done:
                continue
            if run.minutes > 60 * config.run.max_hours:
                print("Time limit reached. Everything is saved. Continue with --resume")
                return
            done[name] = experiment(config, name, device)
            path.write_text(json.dumps(done, indent=2))
            print(f"{name} ({about}): {done[name]}", flush=True)
            if name == "quarter":
                minutes = 6 * done[name]["seconds_per_step"] * config.train.steps / 60
                print(f"Expected time for the rest: about {in_words(minutes)}", flush=True)
    error = {name: facts["error"] for name, facts in done.items()}
    expected = error["half"] ** 2 / error["quarter"]
    scores = {f"{name}_{key}": x for name, facts in done.items() for key, x in facts.items()}
    scores |= {"predicted_error": expected, "prediction_off_by": expected / error["baseline"] - 1}
    run.finish({name: x for name, x in scores.items() if math.isfinite(x)})
    print(f"predicted for all steps: {expected:.4f}, measured: {error['baseline']:.4f}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
