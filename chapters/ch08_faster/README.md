<!-- Generated from main.py. Edit that file instead. -->

# Chapter 08: Train faster

**In one sentence:** We find out where the time goes, try eight ways to save it, and keep only those that help on our computer.

**Everyday analogy:** You want to get to work faster. New shoes do not help if you wait 20 minutes for the bus. So first you take a watch and measure each part of the way.

## What you will make

![Diagram: three questions in a row. Where does the time go? Can each step be cheaper? Can each step teach more? Below them are the techniques of this chapter](media/overview.png)

At the end, you have your own **efficiency ledger**: a table that shows what each technique did to speed, memory, and quality on your computer. [This page](../../docs/ledger.md) collects the ledgers that we measured.

## At a glance

| | |
|---|---|
| **Reading time** | about 30 minutes |
| **You will learn to** | measure where time goes, use smaller numbers safely, trade time for memory, build the Muon optimizer, average weights, and learn from a trained network |
| **You need** | the video model (chapter 05), the scores (chapter 06), and latents (chapter 07) |
| **You do not need** | a graphics card for this page. The laptop run needs a graphics chip and some hours |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | the efficiency ledger | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch08_faster/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we measure where the time goes (1). Then we make each step cheaper, with smaller numbers (2) and three switches (3). Next, we let each step teach more: with a better optimizer (4), an average of the weights, and help from a trained network (5). At the end, we test every technique alone, and then all good ones together (6).

**One rule for the whole chapter: measure, do not believe.** A trick that doubles the speed of one computer can slow down another one. You will see an example soon.

## 1. First, find out where the time goes

**The idea.** A training step has parts: make clips, run the model forward, run it backward, and change the weights. **Profiling** means measuring each part. Only the largest part is worth your work.

**By hand.** A step takes 10 seconds: 8 for the model and 2 for making clips. How much do we win if one part becomes twice as fast?

| We make this twice as fast | New time | Gain |
|---|---|---|
| the model | 4 + 2 = 6 seconds | 1.67 times faster |
| making clips | 8 + 1 = 9 seconds | 1.11 times faster |

There is one trap. A graphics chip works in the background. The program says "do this" and goes on at once. A simple clock then measures only how long it takes to say it. So we must wait until the chip has finished, before we start and stop the clock.

```python
import time
from contextlib import contextmanager
from functools import partial

import torch

from flowworld.core.device import pick_precision


def wait_for(device):
    """Wait until the graphics chip has finished everything that we asked for."""
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()


class Stopwatch:
    """Adds up the seconds of each named part of the work."""

    def __init__(self, device):
        self.device, self.seconds = device, {}

    @contextmanager
    def part(self, name):
        wait_for(self.device)
        start = time.perf_counter()
        yield
        wait_for(self.device)
        self.seconds[name] = self.seconds.get(name, 0) + time.perf_counter() - start
```

Now we measure 10 steps of a small video model.

```python
import matplotlib.pyplot as plt

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import flow_loss
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import clip_batch, picture_batch

torch.manual_seed(0)
model = VideoDiT(width=96, depth=4, heads=4, frames=8)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
watch = Stopwatch(torch.device("cpu"))
for _ in range(10):
    with watch.part("make clips"):
        clips, label = clip_batch(4, WorldSettings(frames=8))
    with watch.part("forward"):
        loss = flow_loss(model, clips)
    with watch.part("backward"):
        optimizer.zero_grad()
        loss.backward()
    with watch.part("change weights"):
        optimizer.step()

plt.figure(figsize=(7, 2.2))
plt.barh(list(watch.seconds), [100 * s for s in watch.seconds.values()], color="#0072B2")
plt.gca().invert_yaxis()
plt.xlabel("milliseconds per step")
plt.tight_layout()
plt.show()
print("the largest part is the model:", max(watch.seconds, key=watch.seconds.get) in
      ("forward", "backward"))  # fmt: skip
```

**Expected output:** `the largest part is the model: True`

![Bar chart with four bars. Backward takes the most time, then forward. Making clips and changing the weights take little time](media/profile.png)

Your bars have other lengths, but the order is most likely the same. So faster clips would hardly help us. We must work on the model.

## 2. Smaller numbers

**The idea.** Computers usually store a number with 32 bits. This format is called **float32**. With 16 bits, a number needs half the memory, and many graphics cards calculate much faster. A popular 16-bit format is **bf16**. It can hold very large and very small numbers, but it knows only about 3 digits of each. This is called **lower precision**.

**By hand.** The next bf16 number after 1 is 1.0078. So what is 1 + 0.001?

```python
one, little = torch.tensor(1.0), torch.tensor(0.001)
print("with 32 bits, 1 + 0.001 is still 1:", bool(one + little == 1))
print("with 16 bits, 1 + 0.001 is still 1:", bool(one.bfloat16() + little.bfloat16() == 1))
```

**Expected output:**

```text
with 32 bits, 1 + 0.001 is still 1: False
with 16 bits, 1 + 0.001 is still 1: True
```

The small step is lost! For a single multiplication inside the model, this does not matter. But training is a long sum of tiny steps. So there is a simple rule: **calculate with 16 bits, but keep the weights with 32 bits.** PyTorch has a tool for this, called `autocast`. It uses 16 bits for the expensive multiplications, and 32 bits where the digits matter.

```python
def lower_precision(device, name="auto"):
    """Calculate with fewer bits inside a `with` block. The weights keep all their bits."""
    kind = pick_precision(name, device)
    return torch.autocast(device.type, dtype=kind, enabled=kind != torch.float32)
```

**The test.** The loss with 16 bits must be close to the loss with 32 bits, and the weights must stay as they are.

```python
def loss_with(precision):
    """The same clips and the same noise, with another number format."""
    torch.manual_seed(1)
    with lower_precision(torch.device("cpu"), precision):
        return flow_loss(model, clips).item()


print("nearly the same loss:", abs(loss_with("bf16") - loss_with("float32")) < 0.01)
print("the weights still have 32 bits:", model.enter.weight.dtype == torch.float32)
```

**Expected output:**

```text
nearly the same loss: True
the weights still have 32 bits: True
```

**Does it help?** That depends on the device. On the processor of our Mac, the same small training took several times **longer** with 16 bits, because this processor has to imitate them. That is why our setting is `precision = "auto"`. It uses what was fastest on each kind of device.

## 3. Three switches

Three more techniques need nearly no code.

**Fast attention.** In chapter 04, we wrote attention in three lines. PyTorch has its own version. It gives the same answer, but its special programs never store the large table that says who looks at whom. We have used it since chapter 04. While we wrote this chapter, our own ledger showed that it saved nothing. The reason was the trap with 5 dimensions, which chapter 04 now explains. That is why we measure even the simple things.

**Compilation.** Normally, PyTorch runs one small operation after the other. `torch.compile` looks at the whole model first, and joins small operations into larger ones. The first step then takes much longer, often a minute. It pays off only in long runs, and it does not work on every device. So our helper tries it, and says when it does not work.

```python
def compiled(model, *example):
    """A faster version of the model, or the same model and the reason why it did not work."""
    try:
        fast = torch.compile(model)
        fast(*example).mean().backward()
        model.zero_grad()
        return fast, ""
    except Exception as error:  # each device has its own reasons
        return model, f"{type(error).__name__}: {str(error).splitlines()[0][:80]}"
```

**Saving memory.** For the way backward, PyTorch keeps the results of every step on the way forward. In large models, these take more memory than the model itself. We can forget them and calculate them **again** when we need them. This is called **gradient checkpointing**.

**By hand.** Each block keeps 10 intermediate results. With 6 blocks, that makes 60. If we keep only the input of each block, we have 6, plus 10 for the one block that we are repeating at the moment: 16. The price: every block runs forward twice.

Here is the whole trick. `forward` runs the block without keeping anything but its inputs. `backward` runs it again, this time with everything that is needed.

```python
class Again(torch.autograd.Function):
    """Runs a block forward without keeping its results. Repeats it on the way backward."""

    @staticmethod
    def forward(ctx, block, x, condition, *rest):
        ctx.block, ctx.rest, ctx.kind = block, rest, x.device.type
        ctx.lower = torch.is_autocast_enabled(ctx.kind)
        ctx.format = torch.get_autocast_dtype(ctx.kind)
        ctx.save_for_backward(x, condition)
        return block(x, condition, *rest)

    @staticmethod
    def backward(ctx, gradient):
        x, condition = (value.detach().requires_grad_() for value in ctx.saved_tensors)
        with torch.enable_grad(), torch.autocast(ctx.kind, ctx.format, enabled=ctx.lower):
            answer = ctx.block(x, condition, *ctx.rest)
        torch.autograd.backward(answer, gradient)  # also adds to the gradients of the weights
        return None, x.grad, condition.grad, *[None] * len(ctx.rest)


def save_memory(model):
    """Switch it on for all blocks of a model."""
    for block in model.blocks:
        block.forward = partial(Again.apply, block.forward)
    return model
```

Does it work? This helper looks at everything that PyTorch keeps for the way backward, and adds up the sizes.

```python
def kept_megabytes(model, make_loss):
    """How much a forward pass keeps for the way backward, without the weights."""
    seen, total = {p.untyped_storage().data_ptr() for p in model.parameters()}, 0

    def keep(value):
        nonlocal total
        place = value.untyped_storage()
        if place.data_ptr() not in seen:
            seen.add(place.data_ptr())
            total += place.nbytes()
        return value

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda value: value):
        loss = make_loss()
    del loss
    return total / 1e6
```

**The test.** We need the same gradients as before, but we want to keep much less.

```python
import copy


def gradients(network):
    """The gradients for fixed clips and fixed noise."""
    torch.manual_seed(2)
    network.zero_grad()
    flow_loss(network, clips).backward()
    return [p.grad.clone() for p in network.parameters() if p.grad is not None]


thrifty = save_memory(copy.deepcopy(model))
pairs = zip(gradients(model), gradients(thrifty), strict=True)
print("the same gradients:", all(torch.allclose(a, b, atol=1e-5) for a, b in pairs))
normal = kept_megabytes(model, lambda: flow_loss(model, clips))
small = kept_megabytes(thrifty, lambda: flow_loss(thrifty, clips))
print("keeps less than a fifth:", small < normal / 5)
```

**Expected output:**

```text
the same gradients: True
keeps less than a fifth: True
```

Use this switch only if your model does not fit into memory otherwise. It makes each step slower. In your own projects, use `torch.utils.checkpoint` from PyTorch. It does the same and handles more special cases.

## 4. A better optimizer

**The idea.** The optimizer decides how to use the gradients. **AdamW**, which we have used so far, looks at each weight alone. But the weights of a layer form a table, a **matrix**, and they work as a team.

Gradients of such tables are often one-sided: one direction is very strong, and all others are weak. Then the layer learns the strong direction over and over, and hardly anything else. **Muon** makes all directions of a step equally strong.

**By hand.** This gradient is strong to the right and weak upward:

| | Right | Up |
|---|---|---|
| Gradient | 3 | 0.1 |
| A step that follows the gradient | large | tiny |
| A step by Muon | about 1 | about 1 |

How can we make all directions equally strong without looking for them? There is a surprising way. Take a number between 0 and 1 and calculate `1.5 * s - 0.5 * s ** 3`. Do it again and again. The result always moves toward 1:

0.2 → 0.3 → 0.43 → 0.61 → 0.80 → 0.94

The same formula works for a whole matrix, and treats every direction in this way. Muon uses a slightly longer formula, which gets close to 1 in only 5 rounds. "Close" means between about 0.7 and 1.2, and that is good enough.

```python
import copy

import torch


def equal_directions(matrix, rounds=5):
    """Make all directions of a matrix about equally strong."""
    x = matrix.T if matrix.shape[0] > matrix.shape[1] else matrix
    x = x / (x.norm() + 1e-7)  # now no direction is stronger than 1
    for _ in range(rounds):
        square = x @ x.T
        x = 3.4445 * x + (-4.7750 * square + 2.0315 * square @ square) @ x
    return x.T if matrix.shape[0] > matrix.shape[1] else x
```

Here is our gradient from above, with 3 to the right and 0.1 upward.

```python
step = equal_directions(torch.tensor([[3.0, 0.0], [0.0, 0.1]]))
print("right is about 1:", 0.6 < step[0, 0].item() < 1.3)
print("up is about 1:", 0.6 < step[1, 1].item() < 1.3)
```

**Expected output:**

```text
right is about 1: True
up is about 1: True
```

Muon is made for matrices inside the blocks. All other weights, such as positions, labels, and the first and last layer, still use AdamW. So we need an optimizer with two groups. Both start with **momentum**: they average the last gradients, which makes the steps calmer.

```python
class MuonAdamW(torch.optim.Optimizer):
    """Muon for the matrices inside the blocks, and AdamW for everything else."""

    def __init__(self, model, lr=1e-3, decay=0.01):
        inside, others = [], []
        for name, weights in model.named_parameters():
            if weights.requires_grad:
                matrix = weights.dim() == 2 and "blocks." in name
                (inside if matrix else others).append(weights)
        groups = [{"params": inside, "muon": True}, {"params": others, "muon": False}]
        super().__init__([g for g in groups if g["params"]], {"lr": lr, "decay": decay})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for weights in group["params"]:
                if weights.grad is None:
                    continue
                state = self.state[weights]
                rule = muon_step if group["muon"] else adamw_step
                change = rule(weights.grad, state)
                weights.mul_(1 - group["lr"] * group["decay"]).sub_(group["lr"] * change)


def muon_step(gradient, state):
    """Average the gradients, make all directions equal, and use a size that fits AdamW."""
    average = state.setdefault("average", torch.zeros_like(gradient))
    average.lerp_(gradient, 0.05)
    step = equal_directions(gradient.lerp(average, 0.95))
    return step * 0.2 * max(gradient.shape) ** 0.5


def adamw_step(gradient, state):
    """Average the gradients, and divide by their usual size."""
    average = state.setdefault("average", torch.zeros_like(gradient))
    square = state.setdefault("square", torch.zeros_like(gradient))
    state["count"] = count = int(state.get("count", 0)) + 1
    average.lerp_(gradient, 0.1)
    square.lerp_(gradient**2, 0.001)
    return (average / (1 - 0.9**count)) / ((square / (1 - 0.999**count)).sqrt() + 1e-8)
```

**The test.** PyTorch has both optimizers. We take the same weights and the same gradients, and compare the weights after 5 steps.

```python
def after_five_steps(make_optimizer):
    """Train one matrix with fixed gradients."""
    torch.manual_seed(0)
    layer = torch.nn.Module()
    layer.blocks = torch.nn.Linear(24, 16, bias=False)
    optimizer = make_optimizer(layer)
    for _ in range(5):
        layer.blocks.weight.grad = torch.randn(16, 24)
        optimizer.step()
    return layer.blocks.weight.detach()


ours = after_five_steps(lambda layer: MuonAdamW(layer, lr=0.01))
trusted = after_five_steps(lambda layer: torch.optim.Muon(
    layer.parameters(), lr=0.01, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"))  # fmt: skip
print("the same as PyTorch, up to rounding:", torch.allclose(ours, trusted, atol=1e-3))
```

**Expected output:** `the same as PyTorch, up to rounding: True`

## 5. Two more teachers

**Average the weights.** During training, the weights jump around a good place. Their average is often better than the last value. So we keep a second copy of the model that follows the first one slowly. We train the first copy, but make our clips with the second. This is **weight averaging**, also called an **exponential moving average (EMA)**.

**By hand.** The copy keeps 90% of itself and takes 10% of the new weights. One weight is 1.0 in the copy, and the training gives 2.0, 2.0, and 2.0:

1.0 → 1.1 → 1.19 → 1.271

The real copy keeps up to 99.9%. At the start it moves faster, because the first weights are bad.

```python
class WeightAverage:
    """A copy of the model that follows it slowly. Use the copy to make clips."""

    def __init__(self, model, keep=0.999):
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.keep, self.count = keep, 0

    @torch.no_grad()
    def update(self, model):
        self.count += 1
        keep = min(self.keep, self.count / (self.count + 10))
        for ours, new in zip(self.model.parameters(), model.parameters(), strict=True):
            ours.lerp_(new, 1 - keep)
```

Now the same numbers as in our calculation by hand.

```python
weight = torch.nn.Linear(1, 1, bias=False)
torch.nn.init.ones_(weight.weight)
average = WeightAverage(weight, keep=0.9)
average.count = 1000  # long after the start
torch.nn.init.constant_(weight.weight, 2.0)
for _ in range(3):
    average.update(weight)
print(f"after three steps: {average.model.weight.item():.3f}")
```

**Expected output:** `after three steps: 1.271`

**Learn from trained eyes.** Our model must learn two things at once: how to see, and how to draw. Other networks can already see well. So we add a second task. From the tokens in the middle of our model, a small network must guess what a trained network sees in the **clean** clip. This is **feature alignment**. A well-known version of it is Representation Alignment (REPA).

Large models often use DINOv2 as the trained network. It has learned from millions of photos. For our simple world, the feature network from chapter 06 is a good start. It has only learned to name our objects. If you want to try DINOv2, run [open_features.py](bonus/open_features.py).

```python
import torch
import torch.nn.functional as F
from torch import nn


def reader_features(reader):
    """What the small network of chapter 06 sees: [B, T, features, places, places]."""

    def look(clips):
        seen = reader.look(clips.flatten(0, 1)).unflatten(0, clips.shape[:2])
        return F.relu(reader.join(seen.transpose(1, 2))).transpose(1, 2)

    return look


class FeatureAlignment(nn.Module):
    """A second task: guess from our tokens what a trained network sees in the clean clip."""

    def __init__(self, model, look, block, width, features):
        super().__init__()
        self.look = look
        self.guess = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, features))
        model.blocks[block].register_forward_hook(self.remember)

    def remember(self, block, inputs, tokens):
        self.tokens = tokens  # [B, T, N, D] after a block for space

    def loss(self, clips):
        """0 if every guess points in the right direction, up to 2 if all are wrong."""
        with torch.no_grad():
            wanted = self.look(clips).flatten(0, 1)  # [B * T, features, places, places]
        tokens = self.tokens.flatten(0, 1).transpose(1, 2)
        side = round(tokens.shape[-1] ** 0.5)
        tokens = F.adaptive_avg_pool2d(tokens.unflatten(2, (side, side)), wanted.shape[-2:])
        guess = self.guess(tokens.movedim(1, -1))
        return 1 - F.cosine_similarity(guess, wanted.movedim(1, -1), dim=-1, eps=1e-6).mean()
```

**The test.** We train only the second task for a moment. The model must be able to learn it.

```python
from flowworld.train.evaluate import ClipReader

torch.manual_seed(0)
student, reader = VideoDiT(width=48, depth=2, heads=2, frames=8), ClipReader()
helper = FeatureAlignment(student, reader_features(reader), block=0, width=48, features=16)
optimizer = torch.optim.AdamW([*student.parameters(), *helper.guess.parameters()], lr=3e-3)
losses = []
for _ in range(60):
    flow = flow_loss(student, clips)  # also fills helper.tokens
    second = helper.loss(clips)
    optimizer.zero_grad()
    (flow + second).backward()
    optimizer.step()
    losses.append(second.item())
print("the second task gets easier:", losses[-1] < losses[0] / 2)
```

**Expected output:** `the second task gets easier: True`

After training, we throw the small network `guess` away. The video model alone makes the clips.

## 6. The real run: your own ledger

Now each technique must prove itself. The rules are the same for all:

- The **baseline** is the simple version: pixels, simple attention, 32 bits, AdamW, nothing else. Its frames have 64 × 64 pixels.
- We switch on one technique at a time, start with the same seed, and train for the same number of steps.
- We write down the time per step, the memory kept for the way backward, and the average of the scores `shape`, `steady`, and `motion`.
- At the end, we switch on everything that suits our device, and give this version only **a third of the time** of the baseline.

```python
CHOICES = {"space": "pixels", "attention": "simple", "precision": "float32", "compile": False,
           "again": False, "optimizer": "adamw", "average": False, "features": False}  # fmt: skip
TECHNIQUES = {
    "baseline": {},
    "latents": {"space": "latent"},
    "fast-attention": {"attention": "fast"},
    "lower-precision": {"precision": "bf16"},
    "compilation": {"compile": True},
    "gradient-checkpointing": {"again": True},
    "muon": {"optimizer": "muon+adamw"},
    "weight-averaging": {"average": True},
    "feature-alignment": {"features": True},
}
TOGETHER = {"space": "latent", "attention": "fast", "precision": "auto",
            "optimizer": "muon+adamw", "average": True}  # fmt: skip


def verdict(speed, memory, quality):
    """Did it help? Small differences are only noise, so they do not count."""
    better = speed > 1.05 or memory < 0.9 or quality > 0.03
    worse = speed < 0.95 or memory > 1.1 or quality < -0.03
    return "depends" if better and worse else "yes" if better else "no"
```

`Lab` holds everything that all versions share: the same clips, the same latents, and the trained feature network. So no version has an advantage.

```python
import torch.nn.functional as F

from flowworld.core.config import WorldSettings
from flowworld.models.frame_autoencoder import FrameAutoencoder, train_autoencoder
from flowworld.train.evaluate import ClipReader
from flowworld.world.batches import caption_batch, clip_batch


class Lab:
    """The shared parts of all experiments."""

    def __init__(self, config, device):
        self.config, self.device = config, device
        world, steps = config.world, config.train.steps
        self.autoencoder = FrameAutoencoder().to(device)
        train_autoencoder(self.autoencoder, self.make_frames, max(20, steps // 2))
        self.clips, self.labels = clip_batch(max(32, min(steps, 1024)), world, device)
        with torch.no_grad():
            parts = [self.autoencoder.encode(part) for part in self.clips.split(16)]
        self.latents = torch.cat(parts)
        self.reader = train_reader(self, max(20, steps // 4))

    def make_frames(self):
        """64 fresh frames for the autoencoder."""
        crowd = WorldSettings(features=["collisions"], size=self.config.world.size, frames=4)
        return caption_batch(16, crowd, self.device)[0].flatten(0, 1)

    def choose(self, count):
        """Random numbers of clips."""
        return torch.randint(len(self.clips), (count,), device=self.device)
```

The feature network comes from chapter 06. It learns to name the objects in our clips.

```python
def train_reader(lab, steps):
    """The feature network learns to name the objects, as in chapter 06."""
    reader = ClipReader().to(lab.device)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=3e-3)
    for _ in range(steps):
        chosen = lab.choose(16)
        loss = F.cross_entropy(reader(lab.clips[chosen]), lab.labels[chosen])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return reader.requires_grad_(False)
```

The next cell builds a model with a list of choices, trains it, and measures it.

```python
from flowworld.core.estimate import seconds_per_step
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.samplers import generate
from flowworld.models.attention import simple_attention
from flowworld.models.video_dit import VideoDiT
from flowworld.train.feature_alignment import FeatureAlignment, reader_features
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.train.speed import compiled, kept_megabytes, lower_precision, save_memory
from flowworld.world.batches import LABELS, to_frames
from flowworld.world.scores import score_asked


def build_model(lab, latent):
    """A new model for pixels or for latents. All versions start with the same seed."""
    size, world = lab.config.model, lab.config.world
    torch.manual_seed(lab.config.run.seed)
    return VideoDiT(
        size.width, size.depth, size.heads, 2 if latent else 4, world.frames,
        world.size // 4 if latent else world.size, channels=4 if latent else 3,
    ).to(lab.device)  # fmt: skip
```

Now each choice changes one thing in the model.

```python
def build(lab, choice):
    """The plain model, the version to train, the second task, and a problem if there is one."""
    size, latent = lab.config.model, choice["space"] == "latent"
    model = build_model(lab, latent)
    if choice["attention"] == "simple":
        for block in model.blocks:
            block.ask.look = simple_attention
    if choice["again"]:
        save_memory(model)
    helper = None
    if choice["features"]:
        look = reader_features(lab.reader)
        helper = FeatureAlignment(model, look, size.depth // 2 // 2 * 2, size.width, 16)
        helper.to(lab.device)
    if choice["compile"]:
        data = (lab.latents if latent else lab.clips)[:2]
        times = torch.rand(2, device=lab.device)
        fast, problem = compiled(model, data, times, lab.labels[:2])
        return model, fast, helper, problem
    return model, model, helper, ""
```

After training, we make 24 clips and score them. If there is an average of the weights, it makes the clips.

```python
def quality(lab, model, latent):
    """The average of three scores for 24 new clips."""
    wishes = torch.arange(24, device=lab.device) % len(LABELS)
    shape = (24, *(lab.latents if latent else lab.clips).shape[1:])
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(lab.device)
    flow = lab.config.flow
    made = generate(guided(model, wishes, flow.guidance), noise, flow.steps)
    with torch.no_grad():
        clips = to_frames(lab.autoencoder.decode(made) if latent else made)
    scores = score_asked(clips, wishes.cpu())
    return sum(scores[name] for name in ("shape", "steady", "motion")) / 3
```

`experiment` puts everything together. It is the training loop that you know, with a place for each choice.

```python
def experiment(lab, choice, steps):
    """Train one version. Returns quality, seconds per step, and memory, or None and a reason."""
    model, fast, helper, problem = build(lab, choice)
    if problem:
        return None, problem
    settings, latent = lab.config.train, choice["space"] == "latent"
    learners = torch.nn.ModuleList([model] + ([helper.guess] if helper else []))
    muon = choice["optimizer"] != "adamw"
    kind = MuonAdamW if muon else torch.optim.AdamW
    optimizer = kind(learners if muon else learners.parameters(), lr=settings.lr)
    average = WeightAverage(model) if choice["average"] and not helper else None

    def make_loss():
        chosen = lab.choose(settings.batch)
        data = (lab.latents if latent else lab.clips)[chosen]
        with lower_precision(lab.device, choice["precision"]):
            loss = label_loss(fast, data, lab.labels[chosen], lab.config.flow.time_sampling)
            return loss + 0.5 * helper.loss(lab.clips[chosen]) if helper else loss

    def one_step():
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if average:
            average.update(model)
        return loss.item()

    memory = kept_megabytes(model, make_loss)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = settings.lr * min(1, (step + 1) / 50, 5 * (1 - step / steps))
        one_step()
    score = quality(lab, average.model if average else model, latent)
    return (score, seconds_per_step(one_step), memory), ""
```

Last, `run_chapter` runs all experiments and saves the ledger after each one. If you stop it and use `--resume`, the finished ones are not repeated.

```python
import json

from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Test every technique alone, then the good ones together, and save the ledger."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch08", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown after the baseline | download: none | cost: none", flush=True)
    path = run.folder / "ledger.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    with run.meter:
        lab = Lab(config, device)
        for name, change in [*TECHNIQUES.items(), ("together", TOGETHER)]:
            if name in done:
                continue
            if run.minutes > 60 * config.run.max_hours:
                print("Time limit reached. Everything is saved. Continue with --resume")
                return
            started = run.minutes
            done[name] = test_one(lab, name, change, done)
            done[name]["minutes"] = run.minutes - started
            path.write_text(json.dumps(done, indent=2))
            print(f"{run.minutes:.1f} minutes, finished: {name}", flush=True)
    scores = {f"{name}_{key}": value for name, entry in done.items()
              for key, value in entry.items() if isinstance(value, float)}  # fmt: skip
    run.finish(scores)
    print_table(done)
```

Four helpers are missing. They test one technique, compare it with the baseline, train the final version, and print the table.

```python
def test_one(lab, name, change, done):
    """One technique: a line of the ledger, or the reason why it did not run."""
    if name == "together":
        return all_together(lab, done)
    if name == "compilation" and lab.device.type == "cpu":
        return {"problem": "not worth it on a processor alone"}
    result, problem = experiment(lab, CHOICES | change, lab.config.train.steps)
    return {"problem": problem} if problem else compare(result, done, name)


def compare(result, done, name):
    """One line of the ledger. The first line is the baseline itself."""
    score, seconds, memory = result
    base = done.get("baseline", {"quality": score, "seconds": seconds, "megabytes": memory})
    speed, share = base["seconds"] / seconds, memory / base["megabytes"]
    change = score - base["quality"]
    helped = "depends" if name == "baseline" else verdict(speed, share, change)
    facts = {"quality": score, "seconds": seconds, "megabytes": memory, "helped": helped}
    return facts | {"speed_ratio": speed, "memory_ratio": share, "quality_change": change}


def all_together(lab, done):
    """Everything that suits this device, in a third of the time of the baseline."""
    choice, normal = CHOICES | TOGETHER, lab.config.train.steps
    seconds = experiment(lab, choice, max(2, normal // 10))[0][1]
    steps = max(2, round(normal * done["baseline"]["seconds"] / seconds / 3))
    print(f"together: {steps} steps in a third of the time", flush=True)
    return compare(experiment(lab, choice, steps)[0], done, "together") | {"steps": float(steps)}
```

The last piece prints the ledger.

```python
def print_table(done):
    """The ledger of this computer."""
    print(f"{'technique':24} {'speed':>6} {'memory':>7} {'quality':>8}  helped")
    for name, entry in done.items():
        if "problem" in entry:
            print(f"{name:24} did not run: {entry['problem']}")
        else:
            print(f"{name:24} {entry['speed_ratio']:6.2f} {entry['memory_ratio']:7.2f} "
                  f"{entry['quality_change']:+8.2f}  {entry['helped']}")  # fmt: skip


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch08_faster/summary.py --config chapters/ch08_faster/configs/smoke.toml
```

The scores of this short run mean nothing. It only shows that every technique works. This command makes the real ledger of your computer:

```bash
uv run flowworld ledger
```

On the reference laptop, everything together trained not yet measured times faster per step than the baseline. With only a third of the time, its quality changed by not yet measured.

**How to read your ledger.**

- A technique that says "no" is not bad. It does not help *this* model on *this* device.
- A technique that helps the speed but hurts the quality needs a second look. Train longer, and compare at the same **time** instead of the same number of steps.
- With one seed, small differences are luck. Chapter 06 explained why.

## Break it on purpose

Many guides say: use 16 bits, it is faster. So we store the **weights** with 16 bits, too. To see only this effect, we calculate as before, and round the weights after each step.

First we train a small model on 4 pictures. Then we continue with 4 new pictures and **small steps**, as people do when they improve a finished model.

**Predict first.** The two versions differ only in the rounding. What will the two loss curves look like?

```python
from flowworld.flow.paths import mix
from flowworld.models.dit import DiT


def practice(network, pictures, steps, lr, rounded=False):
    """Train on a few pictures. With `rounded`, the weights are stored with 16 bits."""
    torch.manual_seed(1)
    optimizer, losses = torch.optim.AdamW(network.parameters(), lr=lr), []
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        batch = pictures.repeat(4, 1, 1, 1)
        t = torch.sigmoid(torch.randn(len(batch)))
        x_t, velocity = mix(batch, torch.randn_like(batch), t)
        loss = ((network(x_t, t) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if rounded:
            with torch.no_grad():
                for weights in network.parameters():
                    weights.copy_(weights.bfloat16())
        losses.append(loss.item())
    return losses
```

Now the comparison. Both versions start from the same trained model and see the same noise.

```python
torch.manual_seed(3)
pictures = picture_batch(8)[0]
torch.manual_seed(0)
start = DiT(width=96, depth=2)
practice(start, pictures[:4], steps=300, lr=3e-3)
plt.figure(figsize=(7, 3))
for rounded, color, name in ((False, "#009E73", "32 bits"), (True, "#A32A00", "16 bits")):
    network = copy.deepcopy(start)
    losses = practice(network, pictures[4:], steps=200, lr=3e-5, rounded=rounded)
    smooth = [sum(losses[i : i + 20]) / 20 for i in range(180)]
    plt.plot(smooth, color=color, linestyle="--" if rounded else "-", label=f"weights with {name}")
    print(f"{name}: the loss fell by a quarter: {smooth[-1] < 0.75 * smooth[0]}")
plt.xlabel("training step")
plt.ylabel("loss")
plt.legend()
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
32 bits: the loss fell by a quarter: True
16 bits: the loss fell by a quarter: False
```

![Two loss curves. The solid curve, for weights with 32 bits, falls steadily. The dashed curve, for weights with 16 bits, stays nearly flat](media/rounded.png)

**Look at the dashed curve.** There is no error, and the loss has a normal size. It just does not fall. Most small steps are rounded away, like 1 + 0.001 in section 2. So most weights never move.

**How to detect it:** compare the weights before and after some steps, and count how many have changed. With 32 bits, nearly all of them change.

**How to fix it:** never call `model.bfloat16()` for training. Keep the weights with 32 bits, and use `lower_precision` around the forward pass and the loss.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| `Illegal instruction` on Windows, and the program is gone | Some Intel processors have special commands for 16-bit matrices, called AMX. There, they stopped PyTorch | In this course, we switch them off. In your own project, set the environment variable `ONEDNN_MAX_CPU_ISA` to `AVX512_CORE_BF16` before you start Python |
| 16 bits are slower than 32 bits | Your processor or chip only imitates them | Use `precision = "auto"` |
| The time per step looks impossibly short | The clock did not wait for the graphics chip | Use `Stopwatch`, or call `loss.item()` before you stop the clock |
| The first step takes a minute | The model is being compiled | This is normal. It pays off only in long runs |
| The averaged model makes noise, but the trained one is fine | The average started too slowly | Let it move faster at the start, as `WeightAverage` does |
| A technique helps in one run and hurts in the next | The difference is luck | Use 3 seeds, and look at the range |

## In real models

The library Diffusers has [a training script for a model that makes pictures from text](https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image.py). Search it for `weight_dtype`, `use_ema`, and `gradient_checkpointing`.

- **The same:** it can calculate with fewer bits, average the weights, and use gradient checkpointing. The model in training keeps its 32 bits.
- **Different:** it stores the text encoder and the autoencoder with 16 bits. That is fine, because their weights never change.

## Scale-up path

- **10 times larger:** gradient checkpointing becomes necessary, because the intermediate results no longer fit. Compilation pays off, because a run takes days.
- **100 times larger:** the time to send data between graphics cards becomes a new part in your profile. Chapter 18 shows how to work with several cards.

## Recap

- Measure first, because only the largest part of the time is worth your work.
- Calculate with 16 bits where your device is good at it, but store the weights with 32 bits.
- Gradient checkpointing saves memory and costs time, so use it only when you must.
- Muon makes all directions of a step equally strong, and an average of the weights calms the result.
- Test each technique alone against the same baseline, and keep only what helps on your device.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** The model takes 9 of 10 seconds per step, and making clips takes 1. You make the clips 10 times faster. How much time do you save?

- A. About 1 second per step
- B. About 9 seconds per step
- C. The training is 10 times faster

<details>
<summary>Show the answer</summary>

**A.** You can never save more than the part itself takes. First work on the largest part.

</details>

**Question 2.** Which numbers may have 16 bits during training?

- A. Everything, also the weights
- B. The results of most calculations, but not the weights
- C. Only the loss

<details>
<summary>Show the answer</summary>

**B.** A training step changes a weight only a little. With 16 bits, such small changes are often rounded away.

</details>

**Question 3.** What does gradient checkpointing do?

- A. It saves the model to disk more often
- B. It makes the gradients shorter
- C. It forgets results on the way forward and calculates them again on the way backward

<details>
<summary>Show the answer</summary>

**C.** It needs less memory, but each block runs forward twice. The name has nothing to do with saved checkpoints on disk.

</details>

**Question 4.** A technique makes each step 1.5 times faster on a friend's graphics card. What should you do?

- A. Switch it on, too
- B. Measure it on your own device, against the same baseline
- C. Ignore it

<details>
<summary>Show the answer</summary>

**B.** Gains differ between devices. The same technique can even make another device slower.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): the origin of Muon, and more ways to save time.
- [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): models that use these techniques.
- [What training costs](../../docs/resources.md#14-what-training-costs): what saved time is worth in money.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
