<!-- Generated from main.py. Edit that file instead. -->

# Chapter 19: Teach a finished model something new

**In one sentence:** We add small tables to a finished model so that it learns a new object from few examples, and then let a judge pull it toward results that people like.

**Everyday analogy:** A trained cook learns one new dish from a short note, and does not go back to cooking school. Later, guests say which of two plates they prefer. But if guests always prefer the plate without spice, the cook soon stops using any.

## What you will make

![Diagram: a finished model gets small add-on tables and learns a new object from few clips. Then a judge compares pairs of its results, and the model learns to prefer the better ones](media/overview.png)

At the end, your model draws an object that it had never seen before. You will also watch a judge who gets happier and happier, while the model loses its motion.

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | tune with small add-on tables, learn from little data, tune with pairs, and notice when a model fools the judge |
| **You need** | the video model (chapter 05) and the scores (chapter 06) |
| **You do not need** | a large model. The method is the same for our small one |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | a new object and a judge, with videos | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch19_finetune/main.ipynb
```

## 1. Small tables next to large ones

**The idea.** Training a finished model a little more is called **fine-tuning**. We could change all its weights. But then we need as much memory as for the first training, and the model may forget what it knew.

**Low-Rank Adaptation (LoRA)** leaves the finished weights alone. Next to each large table, it puts two small ones. The first makes the input very short, and the second makes it long again. Their result is added to the result of the large table.

**By hand.** A large table has 1,000 × 1,000 = 1,000,000 weights. We make the input only 8 numbers short:

- First small table: 1,000 × 8 = 8,000 weights
- Second small table: 8 × 1,000 = 8,000 weights
- Together: 16,000, which is 1.6% of the large table

The number 8 is called the **rank**. The second small table starts with zeros. So at the start, the new parts add nothing, and the model behaves exactly as before. You know this trick from the gates in chapter 04.

```python
import torch
from torch import nn


class LoRALayer(nn.Module):
    """A finished layer that never changes, plus two small tables that learn."""

    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer.requires_grad_(False)
        self.down = nn.Linear(layer.in_features, rank, bias=False).to(layer.weight.device)
        self.up = nn.Linear(rank, layer.out_features, bias=False).to(layer.weight.device)
        nn.init.zeros_(self.up.weight)  # start as "do nothing"

    def forward(self, x):
        return self.layer(x) + self.up(self.down(x))

    @torch.no_grad()
    def merge(self):
        """Put the small tables into the large one. Returns a normal layer."""
        self.layer.weight += self.up.weight @ self.down.weight
        return self.layer
```

The next functions put such a layer around each layer in the blocks, and take it away again.

```python
def add_lora(model, rank=4):
    """Freeze the model, and give each layer in its blocks two small tables."""
    model.requires_grad_(False)
    for block in model.blocks:
        for parent in list(block.modules()):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, nn.Linear):
                    setattr(parent, name, LoRALayer(layer, rank))
    return model


def merge_lora(model):
    """Make a normal model again. It is as fast as before the tuning."""
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, LoRALayer):
                setattr(parent, name, layer.merge())
    return model


def small_file(model):
    """Only the weights that learned something. This is all you need to save or share."""
    return {name: weights.detach() for name, weights in model.named_parameters()
            if weights.requires_grad}  # fmt: skip
```

**The test.** With new add-on tables, all answers must stay the same. Then we fill the tables with random numbers, as if they had learned. Now the version with separate tables and the merged one must agree.

```python
import copy

from flowworld.models.dit import DiT

torch.manual_seed(0)
model = DiT(width=64, depth=2, heads=4, patch=4, size=16)
for weights in model.parameters():
    if not weights.any():
        nn.init.normal_(weights, std=0.1)  # a "finished" model has no empty tables
x, t = torch.randn(4, 3, 16, 16), torch.rand(4)
before = model(x, t)
tuned = add_lora(copy.deepcopy(model), rank=4)
print("starts as the old model:", torch.equal(tuned(x, t), before))

for layer in tuned.modules():
    if isinstance(layer, LoRALayer):
        nn.init.normal_(layer.up.weight, std=0.1)
separate = tuned(x, t)
print("the tables change the answer:", not torch.allclose(separate, before, atol=1e-2))
print("merged and separate agree:", torch.allclose(merge_lora(tuned)(x, t), separate, atol=1e-4))
```

**Expected output:**

```text
starts as the old model: True
the tables change the answer: True
merged and separate agree: True
```

## 2. A new object from few pictures

**The idea.** We train a small model that has never seen a triangle. Then it gets 64 pictures with triangles. We compare two ways: LoRA, and training all weights. For both, we look at two things. Does it learn the new object? And does it still know the old ones?

There is one more detail. Our model has a table with one row for each label. The rows for triangles were never used. So this table learns, too.

```python
from flowworld.flow.paths import mix
from flowworld.world.batches import LABELS, picture_batch


def practice(model, examples, steps, lr=2e-3):
    """Train all weights that are not frozen."""
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr, weight_decay=0)
    pictures, labels = examples
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        some, t = torch.randint(len(pictures), (32,)), torch.rand(32)
        x_t, way = mix(pictures[some], torch.randn(32, 3, 16, 16), t)
        loss = (model(x_t, t, labels[some]) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def error(model, examples):
    """The error on pictures that no model has seen. The noise is always the same."""
    dice = torch.Generator().manual_seed(9)
    pictures, labels = examples
    noise = torch.randn(pictures.shape, generator=dice)
    t = torch.rand(len(pictures), generator=dice)
    x_t, way = mix(pictures, noise, t)
    return (model(x_t, t, labels) - way).square().mean().item()
```

Now we train the first model without triangles, and tune it in both ways.

```python
torch.manual_seed(0)
pictures, labels = picture_batch(1500, size=16)
new = torch.tensor(["triangle" in LABELS[label] for label in labels])
old_objects, triangles = (pictures[~new], labels[~new]), (pictures[new], labels[new])
few = tuple(part[:64] for part in triangles)
test = {"old": tuple(part[800:] for part in old_objects),
        "new": tuple(part[64:] for part in triangles)}  # fmt: skip

finished = DiT(width=64, depth=2, heads=4, patch=4, size=16)
nn.init.constant_(finished.leave.bias, -1.0)  # start with black pictures (chapter 07)
practice(finished, tuple(part[:800] for part in old_objects), 1000)

with_lora = add_lora(copy.deepcopy(finished), rank=4)
with_lora.name.requires_grad_(True)  # the table of labels
practice(with_lora, few, 300)
everything = practice(copy.deepcopy(finished), few, 300, lr=1e-3)

errors = {name: {kind: error(model, test[kind]) for kind in test}
          for name, model in (("before", finished), ("LoRA", with_lora), ("all", everything))}  # fmt: skip
count = sum(weights.numel() for weights in small_file(with_lora).values())
print(f"LoRA trains {count} of {sum(w.numel() for w in finished.parameters())} weights")
print("LoRA learns the new object:", errors["LoRA"]["new"] < 0.9 * errors["before"]["new"])
print("LoRA still knows the old ones:", errors["LoRA"]["old"] < 1.08 * errors["before"]["old"])
print("training all weights forgets more:", errors["all"]["old"] > 1.1 * errors["LoRA"]["old"])
```

**Expected output:**

```text
LoRA trains 12608 of 165936 weights
LoRA learns the new object: True
LoRA still knows the old ones: True
training all weights forgets more: True
```

**Why does LoRA forget less?** It can change the model only a little, because its tables are so small. For a new object or a new style, this is enough. For something completely different, such as sound, it is not.

**What about the examples?** They matter more than the method. If all triangles were red, the model would learn that triangles are red. So let everything vary that should not be learned. And keep some examples for the test.

## 3. A judge and two clips

**The idea.** Some goals are hard to show with examples. What is "calm motion"? But it is easy to say which of two clips is calmer. Such a choice is called a **preference pair**. The judge can be a person, a score, or another network.

How does a model learn from a pair? We ask it about both clips, with the same noise and the same flow time. For each clip, we compare its error with the error of a frozen copy, the **reference model**. The copy shows how the model was before the tuning.

- The error on the better clip should fall, compared with the copy.
- The error on the worse clip should rise.

This method is called **Direct Preference Optimization (DPO)**. For flow matching, the loss is:

> loss = −log sigmoid(−½ × strength × (change on the better clip − change on the worse clip))

**By hand.** The strength is 50.

| | Our error | Error of the copy | Change |
|---|---|---|---|
| better clip | 0.10 | 0.12 | −0.02 |
| worse clip | 0.30 | 0.28 | +0.02 |

- The difference of the changes: −0.02 − 0.02 = −0.04
- Times −½ × 50: this gives +1
- Sigmoid of 1 is 0.731, and −log of it is 0.313

At the very start, both changes are 0. Then the loss is −log(0.5) = 0.693. So a loss below 0.693 means: the model has begun to follow the judge.

```python
import copy

import torch
import torch.nn.functional as F

from flowworld.flow.paths import mix


def preference_loss(better, worse, better_before, worse_before, strength):
    """Four errors [B]: on the better and the worse clips, from the model and from the copy."""
    change = (better - better_before) - (worse - worse_before)
    return -F.logsigmoid(-0.5 * strength * change).mean()


def pair_up(marks, alike=None):
    """Make pairs of clips. Returns the numbers of the better and of the worse ones.

    `alike` is one value per clip, and clips with similar values meet. Without it, chance decides.
    """
    order = torch.randperm(len(marks)) if alike is None else alike.argsort().cpu()
    first, second = order[: len(order) // 2 * 2].view(-1, 2).T
    marks = marks.cpu()
    better = torch.where(marks[first] >= marks[second], first, second)
    worse = first + second - better
    clear = marks[better] > marks[worse]  # a pair without a winner teaches nothing
    return better[clear], worse[clear]
```

One round of tuning uses many pairs. Before it starts, we make the frozen copy.

```python
def follow_the_judge(model, clips, pairs, steps, batch, lr, strength, more=()):
    """One round of tuning. `more` are facts per clip, such as labels. Returns the last loss."""
    copy_before = copy.deepcopy(model).requires_grad_(False)
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr)
    loss = None
    for _ in range(steps if len(pairs[0]) else 0):
        some = torch.randint(len(pairs[0]), (batch,))
        t = torch.rand(batch, device=clips.device)
        noise, errors = torch.randn(batch, *clips.shape[1:], device=clips.device), []
        for one in (model, copy_before):
            for side in pairs:  # the better clips first
                x_t, way = mix(clips[side[some]], noise, t)
                answer = one(x_t, t, *(fact[side[some]] for fact in more))
                errors.append((answer - way).square().flatten(1).mean(dim=1))
        loss = preference_loss(*errors, strength)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learning, 1.0)
        optimizer.step()
    return None if loss is None else loss.item()
```

**The test.** The code must give the two numbers from above.

```python
numbers = [torch.tensor([x]) for x in (0.10, 0.30, 0.12, 0.28)]
print(f"our example: {preference_loss(*numbers, strength=50).item():.3f}")
print(f"at the start: {preference_loss(*numbers[:2], *numbers[:2], strength=50).item():.3f}")
```

**Expected output:**

```text
our example: 0.313
at the start: 0.693
```

## 4. A judge who likes calm motion

We want to see everything within a minute, so we leave out the pictures. A "clip" is now only the path of a ball: 8 places in a box. A small network learns to make such paths. Real balls fly straight, and turn only at the walls. The paths of our model shake a little.

```python
class PathModel(nn.Module):
    """Predicts the velocity of whole paths [B, 8, 2]."""

    def __init__(self, width=128):
        super().__init__()
        self.think = nn.Sequential(nn.Linear(16 + 8, width), nn.GELU(), nn.Linear(width, width),
                                   nn.GELU(), nn.Linear(width, 16))  # fmt: skip

    def forward(self, x_t, t):
        angles = t[:, None] * torch.arange(1, 5) * torch.pi
        clock = torch.cat([angles.sin(), angles.cos()], dim=1)
        return self.think(torch.cat([x_t.flatten(1), clock], dim=1)).view(-1, 8, 2)


def real_paths(count):
    """Balls with any speed from 0 to 0.5 per frame, in a box from -1 to 1."""
    angle, speed = 2 * torch.pi * torch.rand(count, 1), 0.5 * torch.rand(count, 1)
    step = speed * torch.cat([angle.cos(), angle.sin()], dim=1)
    x = 2 * torch.rand(count, 1, 2) - 1 + step[:, None] * torch.arange(8)[None, :, None]
    return 1 - ((x + 1) % 4 - 2).abs()  # bounce at the walls


def speed_of(paths):
    return (paths[:, 1:] - paths[:, :-1]).norm(dim=2).mean(dim=1)


def shaking(paths):
    """How much the step changes from frame to frame. This is what our judge dislikes."""
    return (paths[:, 2:] - 2 * paths[:, 1:-1] + paths[:, :-2]).norm(dim=2).mean(dim=1)
```

We train it in the usual way. This takes a few seconds.

```python
torch.manual_seed(0)
paths_model = PathModel()
optimizer = torch.optim.AdamW(paths_model.parameters(), lr=2e-3)
for _ in range(2500):
    paths, t = real_paths(256), torch.rand(256)
    x_t, way = mix(paths, torch.randn_like(paths), t)
    loss = (paths_model(x_t, t) - way).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

**Expected output:** nothing yet. Now the tuning. In each round, the model makes 4,096 new paths, and the judge compares them in pairs. We need new paths each time, because the model has changed.

**Which clips should meet in a pair?** We let clips with nearly the same speed meet. You will see below why this matters.

```python
from flowworld.flow.samplers import euler_step, generate


def tune(model, rounds, fair):
    """Returns the tuned model, and its shaking and speed after each round."""
    model, history = copy.deepcopy(model), []
    for number in range(rounds + 1):
        paths = generate(model, torch.randn(4096, 8, 2), 20, euler_step)
        history.append((shaking(paths).mean().item(), speed_of(paths).mean().item()))
        if number < rounds:
            pairs = pair_up(-shaking(paths), alike=speed_of(paths) if fair else None)
            follow_the_judge(model, paths, pairs, 100, 256, lr=3e-4, strength=300)
    return model, history


torch.manual_seed(1)
_, with_care = tune(paths_model, 20, fair=True)
change = [after / before for before, after in zip(with_care[0], with_care[-1], strict=True)]
print("the paths shake at least 35% less:", change[0] < 0.65)
print("the balls keep at least 75% of their speed:", change[1] > 0.75)
```

**Expected output:**

```text
the paths shake at least 35% less: True
the balls keep at least 75% of their speed: True
```

The model has never seen a new real path. It learned only from choices between its own results.

## The program for videos

Now both techniques with the video model. The first model learns balls and squares. Then:

1. **A new object.** It gets 200 clips with triangles, once with LoRA and once with all weights. A third training uses LoRA, too, but mixes in 200 clips with the old objects.
2. **A judge.** The score `motion` from chapter 06 compares pairs of its own clips, once with fair pairs and once with random ones.

```python
import json
from types import SimpleNamespace

import numpy as np

from flowworld.core.estimate import in_words, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.paths import pick_times
from flowworld.flow.samplers import euler_step, generate
from flowworld.models.video_dit import VideoDiT
from flowworld.train.lora import add_lora
from flowworld.train.preference import follow_the_judge, pair_up
from flowworld.world.batches import LABELS, label_of, random_clips, to_frames, to_model
from flowworld.world.scores import score

NEW = "triangle"
FEW = 200  # clips with the new object


def clips_with(count, new, world, device):
    """Clips only with the new object, or only without it."""
    found = []
    while len(found) < count:
        clips = random_clips(2 * count, world)
        found += [clip for clip in clips if (clip.objects[0]["shape"] == NEW) == new]
    frames = to_model(np.stack([clip.frames for clip in found[:count]]), device)
    return frames, torch.tensor([label_of(clip) for clip in found[:count]], device=device)


def expected(label):
    """What the scores need to know about a clip that the model made for this label."""
    color, shape = LABELS[label].split()
    thing = {"color": color, "shape": shape}
    return SimpleNamespace(objects=[thing], wall=(0, 0), velocities=np.array([[[1.75, 0.0]]]))
```

The exam draws clips for each label and scores them.

```python
def exam(model, config, device, new, count=48):
    """The average scores of clips with the new object, or with the old ones."""
    kinds = [number for number, name in enumerate(LABELS) if (NEW in name) == new]
    labels = torch.tensor([kinds[i % len(kinds)] for i in range(count)], device=device)
    frames, rows = draw(model, config, labels, seed=12345), []
    for clip, label in zip(to_frames(frames), labels.tolist(), strict=True):
        rows.append(score(clip, expected(label)))
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def draw(model, config, labels, seed=None):
    """Clips [B, T, C, H, W] for these labels."""
    world, dice = config.world, torch.Generator()
    if seed is None:
        seed = torch.randint(2**31, (1,)).item()
    noise = torch.randn(len(labels), world.frames, 3, world.size, world.size,
                        generator=dice.manual_seed(seed)).to(labels.device)  # fmt: skip
    parts = [generate(lambda x, t, y=y: model(x, t, y), x, config.flow.steps, euler_step)
             for x, y in zip(noise.split(16), labels.split(16), strict=True)]  # fmt: skip
    return torch.cat(parts)
```

`teach` is the usual training loop. It takes new clips for the first model, and a fixed set of few clips for the new object.

```python
def teach(model, config, device, steps, lr, few=None):
    """Train all weights that are not frozen. Returns the seconds for one step."""
    batch, world = config.train.batch, config.world
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr, weight_decay=0)

    def one_step(step=0):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 100, 5 * (1 - step / steps))
        if few is None:
            clips, labels = clips_with(batch, False, world, device)
        else:
            some = torch.randint(len(few[0]), (batch,))
            clips, labels = few[0][some], few[1][some]
        t = pick_times(batch, config.flow.time_sampling, device)
        x_t, way = mix(clips, torch.randn_like(clips), t)
        loss = (model(x_t, t, labels) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    for step in range(steps):
        one_step(step)
    return seconds_per_step(one_step, warmup=1, repeats=3)
```

For the judge, only clips with the same label may meet. In fair pairs, they also have nearly the same speed.

```python
def please_the_judge(model, config, device, fair, rounds=4):
    """Rounds of tuning with the score `motion`. The add-on tables learn, and nothing else."""
    model = add_lora(copy.deepcopy(model), rank=16)
    old = torch.tensor([n for n, name in enumerate(LABELS) if NEW not in name], device=device)
    for _ in range(rounds):
        labels = old[torch.randint(len(old), (8 * config.train.batch,))].sort().values
        clips = draw(model, config, labels)
        facts = [score(clip, expected(label))
                 for clip, label in zip(to_frames(clips), labels.tolist(), strict=True)]  # fmt: skip
        marks, speed = (torch.tensor([row[name] for row in facts]).nan_to_num()
                        for name in ("motion", "speed_ratio"))  # fmt: skip
        pairs = pair_up(marks, 100 * labels.cpu() + speed if fair else None)  # same label, too
        steps = max(1, config.train.steps // 640)
        follow_the_judge(model, clips, pairs, steps, config.train.batch, 1e-4, 1000, [labels])
    return model
```

The program saves the first model, so that all five experiments start from the same place.

```python
def experiment(name, first, config, device):
    """Tune a copy of the first model in one way, and score the result."""
    torch.manual_seed(config.run.seed + 1)
    model, steps = copy.deepcopy(first), config.train.steps
    if name in ("lora", "lora_mixed", "all_weights"):
        few = clips_with(min(FEW, 2 * steps), True, config.world, device)
        if name == "lora_mixed":  # as many clips with the old objects
            more = clips_with(len(few[1]), False, config.world, device)
            few = tuple(torch.cat(both) for both in zip(few, more, strict=True))
        if name != "all_weights":
            add_lora(model, rank=16).name.requires_grad_(True)
        teach(model, config, device, max(2, steps // 16), config.train.lr / 2, few)
        scores = {f"new_{key}": x for key, x in exam(model, config, device, True).items()}
        return scores | {f"old_{key}": x for key, x in exam(model, config, device, False).items()}
    if name in ("fair_pairs", "random_pairs"):
        model = please_the_judge(model, config, device, name == "fair_pairs")
    return exam(model, config, device, False)
```

The main function runs everything in order.

```python
def run_chapter(argv):
    """Train the first model, then do all experiments. Each result is saved at once."""
    config, device, resume = parse_command(argv)
    size, world, steps = config.model, config.world, config.train.steps
    run = Run(config, "ch19", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown after 5 steps | download: none | cost: none", flush=True)
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model, path = VideoDiT(*shape).to(device), run.folder / "experiments.json"
    nn.init.constant_(model.leave.bias, -1.0)
    done = json.loads(path.read_text()) if path.exists() else {}
    with run.meter:
        if (run.folder / "first.pt").exists():
            model.load_state_dict(torch.load(run.folder / "first.pt", map_location=device))
        else:
            seconds = teach(copy.deepcopy(model), config, device, 2, config.train.lr)
            minutes = 1.5 * seconds * steps / 60  # a third of it for the experiments
            print(f"Expected time: roughly {in_words(minutes)}", flush=True)
            teach(model, config, device, steps, config.train.lr)
            torch.save(model.state_dict(), run.folder / "first.new")
            (run.folder / "first.new").replace(run.folder / "first.pt")  # never half a file
        for name in ("first", "lora", "lora_mixed", "all_weights", "fair_pairs", "random_pairs"):
            if name not in done and run.minutes > 60 * config.run.max_hours:
                print("Time limit reached. Everything is saved. Continue with --resume")
                return
            if name not in done:
                done[name] = experiment(name, model, config, device)
                path.write_text(json.dumps(done, indent=2))
                print(f"{name}: {done[name]}", flush=True)
    results = {f"{name}_{key}": x for name, row in done.items() for key, x in row.items()}
    run.finish({name: x for name, x in results.items() if np.isfinite(x)})
```

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch19_finetune/summary.py --config chapters/ch19_finetune/configs/smoke.toml
```

The results of the laptop settings. For the new object:

| | `shape` of triangles | `shape` of the old objects |
|---|---|---|
| LoRA | not yet measured | not yet measured |
| LoRA, with old clips mixed in | not yet measured | not yet measured |
| all weights | not yet measured | not yet measured |

**Forgetting less can still mean forgetting nearly everything.** On a free graphics card (a T4), the `shape` of the old objects fell from [0.639 to 0.708](../../results/ch19-t4.json) to [0.026 to 0.087](../../results/ch19-t4.json) with LoRA, and to [0 to 0.007](../../results/ch19-t4.json) with all weights. Both trainings see only triangles. But with LoRA, nothing is lost: keep the small tables separate, and leave them out when you want the old objects.

For the judge, all three rows show the old objects:

| | `motion` | `speed_ratio` |
|---|---|---|
| before | not yet measured | not yet measured |
| fair pairs | not yet measured | not yet measured |
| random pairs | not yet measured | not yet measured |

**Do fair and random pairs look the same?** They did on a T4 card: `motion` rose from [0.155 to 0.19](../../results/ch19-t4.json) to [0.24 to 0.324](../../results/ch19-t4.json) with fair pairs, and to [0.253 to 0.318](../../results/ch19-t4.json) with random ones. This run has only 4 rounds, and its first model is still weak. So it shows that tuning pleases the judge, but not what can go wrong. The next section shows that, with 20 rounds.

## Break it on purpose

Back to the paths. We change one word: `fair=False`. Now chance decides which clips meet. And we keep going for 20 rounds, because the judge gets happier after every one of them.

**Predict first.** The judge only dislikes shaking. What else will change?

```python
import matplotlib.pyplot as plt

torch.manual_seed(1)
_, too_much = tune(paths_model, 20, fair=False)
change = [after / before for before, after in zip(too_much[0], too_much[-1], strict=True)]
print("the paths shake at least 35% less:", change[0] < 0.65)
print("the balls lose at least 25% of their speed:", change[1] < 0.75)

figure, axes = plt.subplots(1, 2, figsize=(8, 2.7))
for axis, number, name in zip(axes, (0, 1), ("shaking (the judge)", "speed"), strict=True):
    for history, color, line, label in ((with_care, "#0072B2", "-", "fair pairs"),
                                        (too_much, "#A32A00", "--", "random pairs")):  # fmt: skip
        values = [100 * row[number] / history[0][number] for row in history]
        axis.plot(values, line, color=color, label=label)
    axis.set(title=name, xlabel="rounds of tuning", ylim=(0, 105))
axes[0].set_ylabel("% of the first model")
axes[1].legend(loc="lower left")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
the paths shake at least 35% less: True
the balls lose at least 25% of their speed: True
```

![Two line charts over 20 rounds. On the left, the shaking falls to about half, and both lines lie on top of each other. On the right, the speed stays high with fair pairs, but falls steadily with random pairs](media/judge.png)

**The judge sees no difference, but the balls lose more and more speed.** Slow balls shake less and rarely hit a wall. So in a random pair, the slow one often wins. The model learns: slow is good. It is **fooling the judge**. This name is a little unfair, because the model only did what we asked for.

The same happens with people. They often prefer clips without mistakes, and clips with little motion have fewer mistakes.

**How to detect it:** always watch a second score that the judge does not see. Here it is the speed. For our videos, it is `speed_ratio`.

**How to fix it:** let similar clips meet, as in section 4. And stop as soon as the second score falls, even if the judge still gets happier.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| The new object appears everywhere, for every label | Too many steps with few examples | Stop earlier, or mix some old examples in |
| The new object always has the same color or place | Your examples are too similar | Choose examples in which everything else varies |
| The results look broken after preference tuning | The model has moved too far from the reference model | Use fewer steps, a smaller learning rate, or a larger strength |
| The preference loss stays at 0.693 | The pairs have no clear winner, or the learning rate is too small | Look at some pairs yourself. Can you see the difference? |
| A tuned model is slower than before | The small tables are still separate | Call `merge_lora` before you ship |

## In real models

The library [peft](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py) adds LoRA to nearly any model. Look for `reset_lora_parameters`. It fills `lora_A` with random numbers and `lora_B` with zeros.

- **The same:** two small tables, and a start as "do nothing". It has a `merge`, too.
- **Different:** it multiplies the result by `lora_alpha / r`. So you can change the rank without changing the learning rate.

For pairs, look at `train.py` in [DiffusionDPO](https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py). Both clips of a pair get the same noise and the same time, as in our code. [Flow-DPO](https://arxiv.org/abs/2501.13918) moves the method to flow matching and videos, and tunes with LoRA. [DenseDPO](https://arxiv.org/abs/2506.03517) builds pairs with similar motion, for the reason that you have just seen.

## Scale-up path

- **Open models with billions of weights:** LoRA is often the only way to tune them on one card. Save the small file only. It is easy to share.
- **Many wishes at once:** train one small file for each, for example one per character. You can load them one at a time.
- **People as judges:** they are slow and expensive. So real projects collect choices once, train a network that imitates them, and let this network judge.

## Recap

- LoRA adds two small tables to each large one, starts as "do nothing", and can be merged at the end.
- A new object needs only few examples, if everything else in them varies.
- A model that changes only a little also forgets only a little.
- Preference tuning learns from choices, and a frozen copy shows how far the model has moved.
- A judge can be fooled, so always watch a second score that it does not see.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Why does the second small table of LoRA start with zeros?

- A. To save memory
- B. So that the model behaves exactly as before at the start
- C. Because zeros learn faster

<details>
<summary>Show the answer</summary>

**B.** The result of the small tables is added. With zeros, they add nothing, so the tuning starts from the finished model.

</details>

**Question 2.** A table has 2,000 × 2,000 weights. How many weights does LoRA with rank 10 train for it?

- A. 20,000
- B. 40,000
- C. 400,000

<details>
<summary>Show the answer</summary>

**B.** There are two tables with 2,000 × 10 weights each. This is 1% of 4,000,000.

</details>

**Question 3.** What does the frozen copy do in preference tuning?

- A. It judges the clips
- B. It makes the clips
- C. It shows how far the model has moved, so that the tuning does not break it

<details>
<summary>Show the answer</summary>

**C.** The loss compares each error with that of the copy. A large strength keeps the model near it.

</details>

**Question 4.** After the tuning, the judge is happier, but `speed_ratio` fell from 1.0 to 0.6. What happened?

- A. The judge preferred slow clips, maybe without knowing it
- B. The model needs more rounds
- C. The videos are now better in every way

<details>
<summary>Show the answer</summary>

**A.** Slow clips have fewer mistakes. So they win more often, and the model learns to be slow.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Joint audio and video](../../docs/resources.md#9-joint-audio-and-video): some of these projects include code for LoRA.
- [Efficiency: train and sample faster](../../docs/resources.md#11-efficiency-train-and-sample-faster): tools that tune many open models.
- [License traps](../../docs/resources.md#15-license-traps): read this before you tune and share an open model.
- [LoRA, the first paper](https://arxiv.org/abs/2106.09685) and [DPO, the first paper](https://arxiv.org/abs/2305.18290): both were made for language models.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
