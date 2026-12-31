<!-- Generated from main.py. Edit that file instead. -->

# Chapter 17: Think in budgets

**In one sentence:** We calculate what a training costs before we start it, let small experiments speak for large ones, and build two kinds of experts and a cheaper attention.

**Everyday analogy:** Nobody builds a bridge and then looks if it holds. First you calculate, and then you test a small model of it. Only after that do you pay for the steel.

## What you will make

![Diagram: a budget leads to a calculation, then to small experiments, then to one large run. Below, three ways to do more with the same budget: experts by token, experts by noise, and windows](media/overview.png)

At the end, you can take a budget such as "24 hours on one card", and defend a plan for it. You also know which popular techniques did **not** help at our small size.

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | calculate the work of a training, predict a long run from short ones, build experts by token and by noise, and limit attention to a window |
| **You need** | the video model (chapter 05), the scores (chapter 06), and faster training (chapter 08) |
| **You do not need** | a large computer. This page runs on a laptop, and it is about how to think |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | eight small experiments with videos | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch17_scale/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we turn hours into calculations (1). Then we predict a long training from two short ones (2). After that, we try three ways to get more from the same budget: experts by token (3), experts by noise (4), and attention in a window (5).

## 1. A budget is a number of calculations

**The idea.** A graphics card does a certain number of calculations per second. So a **compute budget** in hours is really a number of calculations. A model needs a certain number of them for each clip. Divide one by the other, and you know how many clips it can see.

How much work is one clip? Count for each token, in each block:

| Part | Multiplications per token | Why |
|---|---|---|
| queries, keys, values, and the output | 4 × width² | four tables of weights with width × width numbers |
| the thinking part | 8 × width² | up to 4 × width, and back |
| attention | 2 × width × neighbors | compare with each neighbor, then add up what they say |

Each multiplication comes with one addition, so we count both. And training needs about 3 times the work of only using the model. The way back costs twice as much as the way forward.

**By hand.** A tiny model has width 4 and 2 blocks. It sees 2 frames with 3 tokens each, so 6 tokens. The first block looks at the 3 tokens of a frame, and the second one at the 2 frames.

- The weights: 12 × 4² × 6 tokens × 2 blocks = 2,304
- Attention: 2 × 4 × 6 tokens × (3 + 2) neighbors = 240
- Multiplications and additions: 2 × (2,304 + 240) = 5,088
- For training: 3 × 5,088 = 15,264

The attention is only a tenth. This is typical when each token has few neighbors.

```python
import torch
from torch.utils.flop_counter import FlopCounterMode

from flowworld.models.video_dit import VideoDiT


def work_of_one_clip(width, depth, patches, frames):
    """Multiplications and additions on the way forward, for our model with split attention."""
    tokens = patches * frames
    weights = 12 * width**2 * tokens * depth
    neighbors = depth // 2 * (patches + frames)  # half of the blocks look at space, half at time
    return 2 * (weights + 2 * width * tokens * neighbors)


print("the tiny model:", work_of_one_clip(4, 2, 3, 2))
model = VideoDiT(width=192, depth=6, heads=6, patch=4, frames=16, size=32)
clip, t = torch.randn(1, 16, 3, 32, 32), torch.rand(1)
with FlopCounterMode(display=False) as counter:  # PyTorch can count, too
    answer = model(clip, t)
    forward = counter.get_total_flops()
    answer.sum().backward()
ours, both = work_of_one_clip(192, 6, 64, 16), counter.get_total_flops()
print(f"our laptop model, by formula: {ours / 1e9:.1f} billion")
print(f"counted by PyTorch: {forward / 1e9:.1f} billion")
print(f"with the way back: {both / forward:.1f} times as much")
```

**Expected output:**

```text
the tiny model: 5088
our laptop model, by formula: 5.6 billion
counted by PyTorch: 5.7 billion
with the way back: 3.0 times as much
```

The formula misses only small parts, such as the clock. For a plan, this is good enough.

**From work to hours.** Card makers promise a best speed. For example, NVIDIA lists 165 million million calculations per second for the RTX 4090, with 16-bit numbers. Real trainings do not reach that. They wait for memory and for data. We assume 30%, and somewhere between 15% and 45% is normal. Measure your own share as soon as you can.

**How large should the model be?** If it is too small, it stops learning early. If it is too large, it sees too few clips. In between is a best size, and it grows with the budget. Two papers have fitted this for diffusion transformers. You find them under "Further reading".

This command does the whole calculation, and shows every assumption:

```bash
uv run flowworld plan --hours 24 --gpu rtx4090
uv run flowworld plan --hours 10 --gpu this
```

The word `this` measures your own computer. The code is in [budget.py](../../flowworld/core/budget.py).

## 2. Small experiments first

**The idea.** You cannot try ten ideas with ten large runs. But errors often fall in a regular way: each time you double the training, the error shrinks by a similar factor. This is a **scaling law**. So we measure two short runs, and draw the line further.

**By hand.** After 300 steps, the error is 0.31. After 600 steps, it is 0.28.

- One doubling gives the factor 0.28 / 0.31 = 0.90.
- So after 1,200 steps, we expect 0.28 × 0.90 = 0.25.

Is that worth twice the time? Now you can decide **before** you spend it.

```python
from flowworld.flow.paths import mix
from flowworld.models.dit import DiT
from flowworld.world.batches import picture_batch

torch.manual_seed(0)
pictures, labels = picture_batch(1024, size=16)
test_pictures, test_labels = picture_batch(256, size=16)
test_noise, test_times = torch.randn_like(test_pictures), torch.rand(256)


def small_model(width):
    model = DiT(width, depth=2, heads=4, patch=4, size=16)
    torch.nn.init.constant_(model.leave.bias, -1.0)  # start with black pictures (chapter 07)
    return model


def practice(model, steps, extra=lambda: 0.0, times=(0, 1), lr=2e-3):
    """A short training with pictures. `times` limits the noise that it practices."""
    optimizer, (low, high) = torch.optim.AdamW(model.parameters(), lr=lr), times
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        some, t = torch.randint(1024, (32,)), low + (high - low) * torch.rand(32)
        x_t, way = mix(pictures[some], torch.randn(32, 3, 16, 16), t)
        loss = (model(x_t, t, labels[some]) - way).square().mean() + extra()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
```

**Expected output:** nothing yet. Now we do what we did by hand, and then check the prediction with a real run.

```python
@torch.no_grad()
def error(model, times=(0, 1)):
    """The error on new pictures. The noise is always the same, so that we can compare."""
    some = (test_times >= times[0]) & (test_times < times[1])
    x_t, way = mix(test_pictures[some], test_noise[some], test_times[some])
    return (model(x_t, test_times[some], test_labels[some]) - way).square().mean().item()


errors = {}
for steps in (300, 600):
    torch.manual_seed(0)
    errors[steps] = error(practice(small_model(48), steps))
expected = errors[600] * errors[600] / errors[300]
torch.manual_seed(0)
real = error(practice(small_model(48), 1200))
print("the prediction is less than 15% wrong:", abs(expected / real - 1) < 0.15)
```

**Expected output:** `the prediction is less than 15% wrong: True`

**Two warnings.** First, this works only for the near future. The line bends: a small model reaches its limit, and then more steps bring nothing. So do not predict 100 doublings from two points. Second, a low error is not the same as good videos. Look at samples, too (chapter 06).

**What small runs are really good at** is comparing. Which learning rate? Does the new trick help? Run both versions small, change only one thing, and use the same seeds. Take the winner to the next size, and check there again.

## 3. Experts by token

**The idea.** A larger model learns more, but each step costs more. A **Mixture-of-Experts (MoE)** breaks this link. In each block, we replace the thinking part with several copies, called experts. A small **router** looks at each token, and sends it to only one of them. So the model has 4 times as many weights there, but each token still costs the same.

**By hand.** The router gives one token these points, after softmax:

| Expert 1 | Expert 2 | Expert 3 | Expert 4 |
|---|---|---|---|
| 0.1 | 0.6 | 0.2 | 0.1 |

This token goes to expert 2, and we multiply its answer by 0.6. If we let 2 experts work, it goes to 2 and 3, and we add 0.6 × answer 2 and 0.2 × answer 3.

Why do we multiply, even with one expert? Otherwise, the router would never learn. If the answer helped, the training raises the 0.6, and similar tokens go there more often.

There is one danger. At the start, one expert is a little better by chance. So the router trusts it more, it gets more tokens, and it learns even more. Soon it does all the work. That is why we add a small **balancing** loss.

For each expert, we multiply two things: its share of the tokens, and the average trust of the router in it. Then we add them up. With 4 experts:

- All equal: 4 × (0.25 × 0.25) = 0.25. Times 4 experts, this is 1.
- One does everything: 1 × 1 = 1. Times 4 experts, this is 4.

So 1 is perfect, and the number of experts is the worst.

```python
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
```

**The test.** One expert alone must be exactly the normal layer. Then we train a model with 4 experts. In a fair world, each one gets 25% of the tokens. No expert should get more than twice its fair share.

```python
from flowworld.models.dit import Block

torch.manual_seed(0)
normal, alone = Block(32, 4).think, ExpertLayer(32, experts=1)
alone.experts[0].load_state_dict(normal.state_dict())
tokens = torch.randn(2, 10, 32)
print("one expert equals a normal layer:", torch.allclose(alone(tokens), normal(tokens), atol=1e-6))

with_experts = small_model(64)
layers = use_experts(with_experts)
practice(with_experts, 200, extra=lambda: 0.01 * sum(layer.uneven for layer in layers))
largest = max(layer.share.max().item() for layer in layers)
print("no expert has more than twice its share:", largest <= 0.5)
```

**Expected output:**

```text
one expert equals a normal layer: True
no expert has more than twice its share: True
```

**When does it help?** When you have much more data than your model can hold, and enough memory for all experts. At our size, both are missing. In addition, the loop over the experts makes each step slower on a laptop. So we teach it because large models use it, and not because it wins here.

## 4. Experts by noise

**The idea.** The same name is used for something much simpler. A video starts as noise. In the early steps, the model decides what is where. In the late steps, it only adds details. These are two different jobs. So take **two whole models**, one for each job, and switch once on the way.

| | Experts by token | Experts by noise |
|---|---|---|
| Who decides? | a trained router | the flow time |
| How often? | for each token, in each block | once per video |
| What is copied? | the thinking part | the whole model |
| Work per step | as with one expert | as with one model |
| What must fit into memory? | all experts | the model that is working now |

**By hand.** We draw in 10 steps, and switch at t = 0.5. The steps start at 0.0, 0.1, and so on up to 0.9. So the first 5 steps use the early model, and the last 5 use the late one.

Training two models from zero would waste time, because much of their knowledge is the same. So we train one model first, then make two copies, and let each copy practice only its own part.

```python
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
```

**The test is fair only with equal work.** Both start from the same model. Then the single model trains for 600 more steps. The two specialists train for 300 steps each.

```python
torch.manual_seed(0)
shared = practice(small_model(64), 600)
single = practice(copy.deepcopy(shared), 600, lr=1e-3)
pair = NoiseExperts(copy.deepcopy(shared))
practice(pair.early, 300, times=(0, 0.5), lr=1e-3)
practice(pair.late, 300, times=(0.5, 1), lr=1e-3)
gain = {name: error(pair, part) / error(single, part) - 1
        for name, part in (("noisy", (0, 0.5)), ("clean", (0.5, 1)))}  # fmt: skip
print("the specialist for noise is better:", gain["noisy"] < 0)
print("over all times, the difference is below 5%:", abs(error(pair) / error(single) - 1) < 0.05)
```

**Expected output:**

```text
the specialist for noise is better: True
over all times, the difference is below 5%: True
```

So for the same work, the pair is **not** better here. The specialist for noise wins a little, and the other one loses a little. Then why do people do it? Because of the time to draw. A model with twice the weights would need twice as long for each step. Two specialists have twice the weights, too, but only one works at a time. If you can pay for the training, drawing stays as fast as before.

## 5. Look only at what is near

**The idea.** If every token looks at every other token, the work grows with the square of the length. A video that is twice as long costs 4 times as much. But most of what matters is near. So a **window** limits each frame to its neighbors in time.

**By hand.** 128 frames with 16 tokens each are 2,048 tokens.

| | Each token looks at | Pairs in total |
|---|---|---|
| all frames | 2,048 tokens | 4,194,304 |
| only its own frame and the 3 before it | 64 tokens | 131,072 |

This is 32 times less. In practice, we win less, because computers like large and simple blocks. We cut the video into pieces as long as the window. Then each piece looks at itself and at the piece before it, and a small mask hides what is too far away.

```python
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
```

The layer itself cuts the tokens into pieces, asks, and glues the answers together. It has the same weights as our usual attention, so both can be swapped.

```python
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
```

**The tests.** A window over the whole video must give the same answer as full attention. And for a long video, the window must be faster.

```python
import time

from flowworld.models.attention import Attention

torch.manual_seed(0)
full = Attention(64, 4)
wide, narrow = WindowAttention(64, 4, 16, window=8), WindowAttention(64, 4, 16, 4, causal=True)
for one in (wide, narrow):
    one.load_state_dict(full.state_dict())


def milliseconds(layer, x):
    """The middle of 7 measurements."""
    times = []
    for _ in range(7):
        start = time.perf_counter()
        layer(x)
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[3]


with torch.no_grad():
    short, long = torch.randn(1, 8 * 16, 64), torch.randn(1, 256 * 16, 64)
    print("a full window equals full attention:", torch.allclose(wide(short), full(short), atol=1e-5))
    print("faster for 256 frames:", milliseconds(narrow, long) < milliseconds(full, long))
```

**Expected output:**

```text
a full window equals full attention: True
faster for 256 frames: True
```

For short videos, the window is slower, because of the cutting and gluing. So measure where it starts to help on your computer. And a window forgets: what left it 4 frames ago is gone. Chapter 13 shows one way around this, with a few old key frames.

Our own model does not need this trick. Its time layers look only along one place, so they are cheap already (chapter 05).

## The small experiments

Now we test all of this with videos. Each line of this table is one training. All use the same settings, seeds, and test clips, and differ in one thing only.

```python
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
```

`teach` is a plain training loop. `experiment` decides how often it is called. The two specialists share the steps that a single model would get.

```python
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
```

One experiment is one training and one exam. The exam is the same for all of them.

```python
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
```

At the end, we compare the prediction from the two short runs with the real result.

```python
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
```

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch17_scale/summary.py --config chapters/ch17_scale/configs/smoke.toml
```

The laptop run needs the reference laptop or a graphics card. Its results:

| Experiment | Error | Seconds per step |
|---|---|---|
| baseline | not yet measured | not yet measured |
| predicted from the short runs | not yet measured | |
| experts by token | not yet measured | not yet measured |
| experts by noise | not yet measured | not yet measured |
| full attention | not yet measured | not yet measured |
| full attention with a window | not yet measured | not yet measured |

## Break it on purpose

We forget the balancing. Everything else stays the same: 4 experts, the same data, and the same number of steps.

**Predict first.** Will the loss be much worse? How many experts will do most of the work?

```python
import matplotlib.pyplot as plt

from flowworld.models.moe import use_experts

shares = {}
for name, balance in (("balanced", 0.01), ("not balanced", 0.0)):
    torch.manual_seed(0)
    model = small_model(64)
    layers = use_experts(model)
    practice(model, 200, extra=lambda: balance * sum(layer.uneven for layer in layers))  # noqa: B023
    shares[name] = (layers[1].share.sort(descending=True).values.tolist(), error(model))
print("balanced, the busiest expert gets less than 50%:", shares["balanced"][0][0] < 0.5)
print("not balanced, it gets more than 80%:", shares["not balanced"][0][0] > 0.8)
print("the errors differ by less than 15%:",
      abs(shares["not balanced"][1] / shares["balanced"][1] - 1) < 0.15)  # fmt: skip

figure, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
for axis, (name, (share, _)) in zip(axes, shares.items(), strict=True):
    axis.bar(range(1, 5), [100 * one for one in share], color="#0072B2")
    axis.axhline(25, color="#A32A00", linestyle="--")
    axis.set(title=name, xlabel="expert, the busiest one first", xticks=range(1, 5))
axes[0].set_ylabel("% of the tokens")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
balanced, the busiest expert gets less than 50%: True
not balanced, it gets more than 80%: True
the errors differ by less than 15%: True
```

![Two bar charts of the shares of four experts in the second block. With balancing, all bars are close to the dashed line at 25 percent. Without it, one bar is close to 100 percent, and the others are nearly zero](media/shares.png)

**One expert does nearly all the work, and the loss does not tell you.** The error looks normal, because one expert is as good as a normal layer. But you pay for the memory of four, and use only one.

**How to detect it:** log the share of each expert during the training. Look at the largest one, and compare it with the fair share.

**How to fix it:** add the balancing loss, with a small weight such as 0.01. If it is too large, the router sends tokens to experts only to be fair, and not because they fit.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| The run needs much longer than planned | The card reaches a smaller share of its speed on paper | Time 10 steps first. Then use `--share` with your measured value |
| The prediction is far too good | The line bends, because the model reaches its limit | Add a third point. Predict only one or two doublings |
| A trick that others praise does not help | They have more weights, more data, or longer videos | Believe your measurement for your size, and test again after the next step up |
| More experts make each step slower | Each expert gets few tokens, and small pieces of work are slow | Use fewer experts, or larger batches |
| A window makes short clips slower | Cutting and gluing costs more than it saves | Use it only for long videos |

## In real models

[Wan2.2](https://github.com/Wan-Video/Wan2.2/blob/main/wan/text2video.py) uses experts by noise. Look for `_prepare_model_for_timestep`. It compares the noise level with `boundary`, and chooses `high_noise_model` or `low_noise_model`. The other one can wait in the memory of the computer.

- **The same:** two whole models, and one switch on the way.
- **Different:** it counts time from data to noise, so its numbers run the other way. Its border is not in the middle.

For experts by token, [DiT-MoE](https://github.com/feizc/DiT-MoE/blob/main/models.py) is easy to read. Its router is `MoEGate`, and its balancing loss is the same as ours, with the same weight of 0.01. It lets 2 experts work for each token, and 2 more always help. The project names no license. So read it, but do not copy it.

## Scale-up path

- **10 times larger:** use `flowworld plan` for the first guess, and three small runs to check it. A dense model is still the best choice.
- **100 times larger:** one card is not enough. Chapter 18 will split the work. Experts by noise become interesting, because drawing must stay fast.
- **For very long videos:** real projects use smarter patterns than a plain window. They look closely at near frames, and only roughly at far ones. See [Radial Attention](https://github.com/mit-han-lab/radial-attention).

## Recap

- A budget in hours is a number of calculations, and a formula says how many of them a clip needs.
- Short runs predict the next doubling well, but not the far future, and they are best for comparing ideas.
- Experts by token add weights without more work per token, and they need balancing.
- Experts by noise are two whole models with one switch, and they keep drawing fast.
- A window makes the cost grow with the length of a video, and not with its square.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** You double the width of a model with split attention, and change nothing else. How does the work per clip change?

- A. It doubles
- B. It is nearly 4 times as much
- C. It stays the same

<details>
<summary>Show the answer</summary>

**B.** The tables of weights have width × width numbers, and they do most of the work. Only the small attention part grows with the width alone.

</details>

**Question 2.** After 1,000 steps the error is 0.50, and after 2,000 steps it is 0.40. What do you expect after 4,000 steps?

- A. About 0.32
- B. About 0.20
- C. 0.30

<details>
<summary>Show the answer</summary>

**A.** One doubling gave the factor 0.40 / 0.50 = 0.8. One more gives 0.40 × 0.8 = 0.32. A straight line would be too good.

</details>

**Question 3.** A model has 8 experts by token, and 1 of them works for each token. What is true?

- A. Each token needs 8 times as much work
- B. It needs only one eighth of the memory
- C. The work per token stays the same, but all experts must fit into memory

<details>
<summary>Show the answer</summary>

**C.** Any token can need any expert at any moment. So all of them must be ready.

</details>

**Question 4.** What is the best reason for two experts by noise?

- A. Drawing stays as fast as with one model, although there are twice as many weights
- B. They need less training
- C. They need no clock

<details>
<summary>Show the answer</summary>

**A.** Only one of them works at each step. In our small test with equal training, they were not better.

</details>

**Question 5.** How do you notice that one expert does all the work?

- A. The loss suddenly jumps up
- B. By logging the share of tokens for each expert
- C. The videos turn black

<details>
<summary>Show the answer</summary>

**B.** The loss looks normal, because one expert is as good as a normal layer.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Mixture-of-Experts](../../docs/resources.md#10-mixture-of-experts): both kinds, with models that use them.
- [Efficiency: train and sample faster](../../docs/resources.md#11-efficiency-train-and-sample-faster): sparse attention for long videos.
- [What training costs](../../docs/resources.md#14-what-training-costs): real budgets of other projects.
- [Switch Transformers](https://arxiv.org/abs/2101.03961): one expert per token, and the balancing loss that we use.
- [Scaling Laws for Diffusion Transformers](https://arxiv.org/abs/2410.08184) and [the same for videos](https://arxiv.org/abs/2411.17470): how the best size of a model grows with the budget.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
