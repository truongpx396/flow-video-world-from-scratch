<!-- Generated from main.py. Edit that file instead. -->

# Chapter 02: Flow matching on 2D points

**In one sentence:** We train a small neural network to push random dots, step by step, until they form a face.

**Everyday analogy:** Leaves lie scattered on a lawn, and the wind is different at every spot. If the wind is just right, it blows the leaves into a picture. In this chapter, a model learns that wind.

## What you will make

![Animation: a round cloud of 2,000 random dots flows into a smiling face with two eyes and a mouth](media/preview.gif)

Every dot starts at a random place. The model has never seen these starting places. It only learned which way to push.

This is the engine inside many modern video models. A video is just a point with many more numbers. If you understand the dots, you understand the core of the whole course.

![Diagram: an orange circle marked noise, t = 0, and a blue square marked data, t = 1, joined by a straight line. On the line sits a point x_t at t = 0.25. A pink arrow marked velocity points along the line to the data](media/path.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 30 minutes |
| **You will learn to** | mix noise and data, train a model to predict velocity, turn noise into new points, and spot a flipped sign |
| **You need** | basic Python, and the ideas of a tensor, a loss, and a training step (chapter 01) |
| **You do not need** | a graphics card. Every step on this page runs on the processor |
| **Last checked** | 2026-12-25 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | the animation above | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser. The first time, it downloads the notebook program:

```bash
uv run --with jupyterlab jupyter lab chapters/ch02_flow_points/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we make the data (1). Then come the three ideas: a path (2), a game that teaches the arrows (3), and small steps along the arrows (6). In between, we build and train the model (4 and 5). At the end, we compare with diffusion (7) and do a longer run (8).

## 1. The data: a face made of dots

A **neural network** learns from examples. Our examples are dots, and each dot is two numbers: how far right, and how far up. Together the dots form a face.

We do not want the model to copy these dots. We want **new** dots that belong to the same face. The face is a **distribution**: it says where dots are likely and where they never appear. Videos have a distribution too. Most random pixels are not a video of anything.

Why a face? Because you can see at once if the result is right.

First the tools that we need, and one color for each kind of dot.

```python
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

COLORS = {"noise": "#E69F00", "data": "#0072B2", "model": "#009E73", "bug": "#A32A00"}
```

Now the face. **You do not need to understand this function.** It only draws our examples, with a bit of school geometry. All you need to know is what comes out: `count` random dots, two numbers each.

For each dot we choose a part: 60% of the dots go to the outline, 20% to the mouth, and 20% to the eyes. A tiny shake (`jitter`) makes the lines a little thick, like a real pencil.

```python
def face_points(count, jitter=0.03, generator=None):
    """Random dots on a smiling face, with shape [count, 2]."""
    part = torch.rand(count, 1, generator=generator)
    turn = torch.rand(count, generator=generator)

    def arc(radius, start, length):
        angle = 2 * math.pi * (start + length * turn)
        return radius * torch.stack([angle.cos(), angle.sin()], dim=1)

    outline = arc(1.5, start=0.0, length=1.0)
    mouth = arc(0.8, start=0.57, length=0.36)
    side = torch.rand(count, generator=generator).round() * 2 - 1  # -1 is left, 1 is right
    size = 0.12 * torch.rand(count, 1, generator=generator).sqrt()
    eyes = torch.stack([0.55 * side, torch.full((count,), 0.5)], dim=1) + size * arc(1, 0, 1)

    clean = torch.where(part < 0.6, outline, torch.where(part < 0.8, mouth, eyes))
    return clean + jitter * torch.randn(count, 2, generator=generator)
```

One more helper: `draw` shows sets of dots side by side. You can skip its details too.

```python
def draw(pictures):
    """Draw sets of dots side by side. `pictures` is {title: (dots, kind)}."""
    figure, axes = plt.subplots(1, len(pictures), figsize=(3 * len(pictures), 3.3), squeeze=False)
    for axis, (title, (dots, kind)) in zip(axes[0], pictures.items(), strict=True):
        axis.scatter(dots[:, 0].cpu(), dots[:, 1].cpu(), s=2, color=COLORS[kind])
        axis.set(title=title, xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
    figure.tight_layout()
    return figure
```

Now look at the face, next to the noise that we start from. **Noise** is random numbers without any pattern. Here it is a round cloud around the center.

```python
torch.manual_seed(0)
draw({"noise": (torch.randn(2000, 2), "noise"), "data": (face_points(2000), "data")})
plt.show()
```

**Expected output:**

![Left: a round orange cloud of dots, marked noise. Right: a blue smiling face made of dots, marked data](media/data.png)

## 2. The path: a straight line from noise to data

**The idea.** Take one noise dot and one data dot. Draw a straight line between them. This line is the **path**. A number `t` says how far along the path we are. We call it **flow time**:

- at `t = 0` we are at the noise,
- at `t = 0.5` we are halfway,
- at `t = 1` we are at the data.

Flow time is not the time in a video. It only says how much noise is left.

**By hand.** Use one number instead of two. The noise is 2, the data is 6, and `t` is 0.25. A quarter of the way from 2 to 6 is 3:

$$x_t = (1 - t) \cdot \text{noise} + t \cdot \text{data} = 0.75 \cdot 2 + 0.25 \cdot 6 = 3$$

In words: take 75% of the noise and 25% of the data, and add them.

**The velocity** is the direction and speed along the path. In one unit of flow time we go from 2 to 6, so the velocity is 4:

$$\text{velocity} = \text{data} - \text{noise} = 6 - 2 = 4$$

In words: the arrow from the noise to the data. It is the same at every point of the line, because the line is straight.

**The code** is the same two formulas. Each example in a batch has its own `t`. The first line gives `t` the right shape, so that the same function also works for pictures and videos.

```python
import torch


def mix(data, noise, t):
    """Return the point at flow time `t` on each path, and the velocity of each path."""
    t = t.view(-1, *[1] * (data.dim() - 1))  # one time per example, such as [B, 1] for dots
    x_t = (1 - t) * noise + t * data
    velocity = data - noise
    return x_t, velocity
```

**The test.** Does the code agree with our calculation? And if we walk the rest of the path, do we arrive at 6? The rest is 0.75 of the flow time, because we are at 0.25.

```python
x_t, velocity = mix(data=torch.tensor([[6.0]]), noise=torch.tensor([[2.0]]), t=torch.tensor([0.25]))
print("point:", x_t.item())
print("velocity:", velocity.item())
print("end of the path:", (x_t + 0.75 * velocity).item())
```

**Expected output:**

```text
point: 3.0
velocity: 4.0
end of the path: 6.0
```

## 3. Flow matching: learn the arrow at every place

**The idea.** When we make something new, we only have noise. There is no data dot to aim at. So a model must tell us the arrow. We train it with this game:

1. Pick a data dot, a noise dot, and a random flow time.
2. Go to that point on the path.
3. Show the model only the point and the time. Ask: "Which way, and how fast?"
4. Compare its answer with the true velocity.

This game is called **flow matching**. There is one catch, and it is the most important thing in this chapter: **many paths cross at the same place.** One goes to the left eye, another to the mouth. The model sees only the place, so it cannot know which path you are on. Its best answer is the **average** of all arrows that pass there.

![Diagram: two straight paths from orange noise dots cross at one point. One goes up to a blue square marked eye, the other goes down to a blue square marked mouth. At the crossing, two thin pink arrows follow the two paths. A thick green arrow between them is marked: the model's answer, the average](media/crossing.png)

**By hand.** There is one noise dot at 0, and two data dots, at 2 and at 6. At the start, the true arrow is 2 half of the time and 6 the other half. The model must give one answer. We score it with the average squared mistake:

| Answer | Mistakes | Squared | Average |
|---|---|---|---|
| 2 | 0 and 4 | 0 and 16 | 8 |
| 4 | 2 and 2 | 4 and 4 | **4** |
| 6 | 4 and 0 | 16 and 0 | 8 |

The best answer is 4, the average. Notice two things:

- **The best possible loss is 4, not 0.** In flow matching, the loss stays above 0 even for a perfect model. So the loss alone does not tell you if your model is good.
- **The arrow 4 leads to the place 4, where there is no data.** One big step lands between the targets. We come back to this in section 6.

**Which times should we practice?** The simplest choice is `uniform`: all times are equally likely. Some large models practice times near the middle more often, because the middle is harder (see the [Stable Diffusion 3 paper](https://arxiv.org/abs/2403.03206)). This choice is called `logit-normal`. It takes normal noise and squeezes it into the range from 0 to 1.

**The code** plays the game for a whole batch at once.

```python
def pick_times(count, how="uniform", device="cpu"):
    """Random flow times between 0 and 1, one per example."""
    if how == "uniform":
        return torch.rand(count, device=device)
    if how == "logit-normal":  # more values near the middle
        return torch.sigmoid(torch.randn(count, device=device))
    raise ValueError(f"times must be `uniform` or `logit-normal`, not `{how}`")


def flow_loss(model, data, times="uniform"):
    """How far the model's arrows are from the true ones: the average squared mistake."""
    noise = torch.randn_like(data)
    t = pick_times(len(data), times, data.device)
    x_t, velocity = mix(data, noise, t)
    return ((model(x_t, t) - velocity) ** 2).mean()
```

**The test.** We check the table above. The "model" gives the same answer everywhere, and we compare it with the two true arrows.

```python
true_arrows = torch.tensor([2.0, 6.0])
for answer in (2.0, 4.0, 6.0):
    print(f"answer {answer:.0f}: loss {((answer - true_arrows) ** 2).mean().item():.0f}")
```

**Expected output:**

```text
answer 2: loss 8
answer 4: loss 4
answer 6: loss 8
```

## 4. The model: three numbers in, two numbers out

**The idea.** The model gets a dot (two numbers) and the flow time (one number). It returns an arrow (two numbers). A few layers with a simple bend between them are enough. Such a network is called a **multilayer perceptron (MLP)**.

One trick helps a lot. A small network draws soft, blurry shapes, because a tiny change of its input hardly changes its output. So we also give it **waves** of each number: the sine and cosine at two speeds. Think of a clock. The hour hand moves too slowly to show seconds, but the second hand shows them clearly. A fast wave does the same for small distances.

**By hand.** Each of the 3 numbers gets 2 waves (sine and cosine) at 2 speeds. That makes 3 × 2 × 2 = 12 extra numbers. With the 3 original ones, the first layer gets 15 numbers.

**The code:**

```python
import torch
from torch import nn


class PointMLP(nn.Module):
    """Predict the velocity of 2D dots from their places and the flow time."""

    def __init__(self, width=128, depth=3, speeds=(2.0, 4.0)):
        super().__init__()
        self.speeds = speeds
        sizes = [3 + 3 * 2 * len(speeds)] + [width] * depth
        layers = []
        for before, after in zip(sizes, sizes[1:], strict=False):
            layers += [nn.Linear(before, after), nn.SiLU()]  # SiLU is a smooth bend
        self.layers = nn.Sequential(*layers, nn.Linear(width, 2))

    def forward(self, x_t, t):
        """`x_t` has shape [B, 2], and `t` has shape [B]."""
        inputs = torch.cat([x_t, t[:, None]], dim=1)
        waves = [wave(speed * inputs) for speed in self.speeds for wave in (torch.sin, torch.cos)]
        return self.layers(torch.cat([inputs, *waves], dim=1))
```

**The test.** Does it take 15 numbers in, and give one arrow per dot? And can it learn 8 examples by heart? If a model cannot do that, there is a bug, and longer training will not help.

```python
torch.manual_seed(0)
model = PointMLP()
t = torch.rand(8)
x_t, velocity = mix(data=torch.randn(8, 2), noise=torch.randn(8, 2), t=t)
print("numbers in:", model.layers[0].in_features)
print("arrows out:", list(model(x_t, t).shape))

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
for _ in range(500):
    loss = ((model(x_t, t) - velocity) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print("learned by heart:", loss.item() < 0.001)
```

**Expected output:**

```text
numbers in: 15
arrows out: [8, 2]
learned by heart: True
```

Here the loss does go to 0. These 8 paths never change, so there is nothing to average.

## 5. Train it on the face

Now the real training. The loop is the one you know: get a batch, measure the loss, change the model a little. Only the loss is new. In the last fifth of the training, we make the learning rate smaller and smaller, so that the model settles down. This takes a few seconds.

```python
def quick_train(loss_function, steps=2000, seed=0):
    """Train a small model on the face. Returns the model and its loss over time."""
    torch.manual_seed(seed)
    model, losses = PointMLP(), []
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 4e-3 * min(1, 5 * (1 - step / steps))  # calm end
        loss = loss_function(model, face_points(512))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


model, losses = quick_train(flow_loss)
print(f"loss at the start: {sum(losses[:20]) / 20:.1f}")
print(f"loss at the end:   {sum(losses[-200:]) / 200:.1f}")
```

**Expected output:** your numbers may differ a little.

```text
loss at the start: 1.7
loss at the end:   1.3
```

The loss fell, but it is far from 0. Is that a bad model? You know the answer from section 3: the paths cross, so no model can reach 0. To judge the model, we must look at what it makes. That is the next section.

**Try it:** do the waves really help? Change `PointMLP()` to `PointMLP(speeds=())` in this cell, and run it and the cells of section 6 again. Then change it back.

## 6. Euler steps: follow the arrows

**The idea.** Start with noise. Ask the model for the arrow, move a little in that direction, and ask again. Each small move is an **Euler step**, named after the mathematician Leonhard Euler. It is like walking in fog with a guide: a few steps, then ask again.

**By hand.** We start at 2, the arrow is always 4, and we take 4 steps. Each step covers 1/4 of the flow time, so we move 4 × 1/4 = 1 each time: 2 → 3 → 4 → 5 → 6.

$$x_\text{next} = x_t + \text{step size} \cdot \text{velocity} = 2 + 0.25 \cdot 4 = 3$$

In words: the new place is the old place plus a small part of the arrow.

**The code** keeps every moment, so that we can make a movie of it.

```python
@torch.no_grad()
def sample(model, noise, steps=20):
    """Follow the model's arrows from noise (t = 0) to data (t = 1). Returns every moment."""
    moments = [noise]
    for i in range(steps):
        t = torch.full((len(noise),), i / steps, device=noise.device)
        moments.append(moments[-1] + model(moments[-1], t) / steps)
    return moments
```

**The test.** A stand-in model whose arrow is always 4 must give the numbers from above.

```python
moments = sample(lambda x_t, t: torch.full_like(x_t, 4.0), noise=torch.tensor([[2.0]]), steps=4)
print([moment.item() for moment in moments])
```

**Expected output:** `[2.0, 3.0, 4.0, 5.0, 6.0]`

**How many steps do we need?** To compare, we need scores. We know the true face, so we can measure two things:

- `on_shape`: the share of new dots that lie on the face, closer than 0.1. It finds dots that are lost.
- `covered`: the share of the face that has a new dot nearby. It finds missing parts, such as a lost eye.

You need both. If all dots sit on one spot of the outline, `on_shape` is perfect, but the face is gone. If the dots are everywhere, `covered` is perfect, but there is no face either.

```python
def score_points(dots, near=0.1):
    """Compare new dots with the true face. 1 is best."""
    face = face_points(2000, jitter=0, generator=torch.Generator().manual_seed(0))
    distances = torch.cdist(dots.cpu(), face)
    return {
        "on_shape": (distances.amin(dim=1) < near).float().mean().item(),
        "covered": (distances.amin(dim=0) < near).float().mean().item(),
    }
```

We send the same 2,000 noise dots through the model, with 1, 2, 4, and 20 steps. Before you run it, guess: what will a single step give?

```python
noise = torch.randn(2000, 2, generator=torch.Generator().manual_seed(0))
pictures = {}
for steps in (1, 2, 4, 20):
    dots = sample(model, noise, steps)[-1]
    pictures[f"steps: {steps}"] = (dots, "model")
    print(f"steps {steps:2}:", {name: round(v, 2) for name, v in score_points(dots).items()})
draw(pictures)
plt.show()
```

**Expected output:** your numbers may differ a little.

```text
steps  1: {'on_shape': 0.0, 'covered': 0.0}
steps  2: {'on_shape': 0.2, 'covered': 0.41}
steps  4: {'on_shape': 0.38, 'covered': 0.89}
steps 20: {'on_shape': 0.88, 'covered': 1.0}
```

![Four pictures. With 1 step, all dots form a small blob in the empty middle of the face. With 2 steps, the blob is larger but still has no face. With 4 steps, the outline appears, and the inside is a blur. With 20 steps, the eyes and the mouth are clear, with a few stray dots](media/steps.png)

**One step puts every dot in the middle of the face, where there is no data at all.** This is the "place 4" from section 3. At the start, the model can only give the average arrow, and it leads to the center of the face. After a small move, the model sees more: this dot is now closer to the mouth. So the next arrow is better. Many small steps let the model change its mind.

You can watch this happen. The arrows show the model's answer at each place. At first, they all point to the middle. Later, they split and point to the nearest part of the face.

![Animation: pink arrows on a grid, with green dots moving along them. At flow time 0 all arrows point to the center. Near flow time 1 they point to the outline, the eyes, and the mouth](media/field.gif)

The laptop run trains a larger model for longer. These are its measured scores, as the lowest and highest of 3 seeds:

| Steps | On the face (`on_shape`) |
|---|---|
| 1 | not yet measured |
| 4 | not yet measured |
| 20 | not yet measured |
| 100 | not yet measured |

More steps cost more time, because the model runs once per step. With a large video model, this adds up quickly. Chapter 14 shows how to get good results with very few steps.

## 7. And diffusion?

You may have heard of **diffusion**. It is an older method, and a close relative. It also mixes data with noise and also removes the noise in steps. Two things differ:

| | Flow matching (this course) | Classic diffusion |
|---|---|---|
| The mix | `(1 - t) * noise + t * data` | `keep * data + add * noise`, where the squares of `keep` and `add` sum to 1 |
| The model predicts | the velocity | the noise |

If you know the noise, you also know the data and the velocity. So one answer can be turned into the other.

**By hand.** The data is 2, the noise is 1, `keep` is 0.8, and `add` is 0.6. The mix is 0.8 × 2 + 0.6 × 1 = 2.2. Now pretend that we only know the mix and the noise:

1. Remove the noise: 2.2 − 0.6 × 1 = 1.6. Divide by `keep`: 1.6 / 0.8 = 2. That is the data.
2. The velocity is data − noise = 2 − 1 = 1.
3. The share of data in the mix is our flow time: 0.8 / (0.8 + 0.6), which is about 0.57.
4. Our weights must add up to 1, but 0.8 + 0.6 = 1.4. So our point is the mix divided by 1.4: 2.2 / 1.4, which is about 1.57. The check: 0.43 × 1 + 0.57 × 2 = 1.57.

```python
def from_diffusion(mixed, noise, keep, add):
    """Turn a diffusion model's answer (the noise) into our point, velocity, and flow time."""
    data = (mixed - add * noise) / keep
    total = keep + add
    return mixed / total, data - noise, keep / total
```

Let us check it with the numbers from above.

```python
x_t, velocity, t = from_diffusion(2.2, noise=1.0, keep=0.8, add=0.6)
print(f"point {x_t:.2f}, velocity {velocity:.1f}, flow time {t:.2f}")
```

**Expected output:** `point 1.57, velocity 1.0, flow time 0.57`

So this is mostly a change of names and scale. We use flow matching because its path is a straight line and its formulas are shorter. To read code from other projects, use the table in [conventions](../../docs/conventions.md#reading-other-code). Some projects run the time backwards.

## 8. A loop for real runs

There are no new ideas in this section, so you may read it quickly.

The short loop from section 5 is fine for a few seconds. A long run needs more: it should say what it will cost, save its progress, and show samples on the way. Our `Run` class does the saving. Inside `train` you will find the same loop as before, and later chapters use it again.

```python
import torch

from flowworld.core.estimate import estimate_training, seconds_per_step


def announce(run, make_loss):
    """Say what the run will take, before it starts. A few steps are timed, but not used."""
    settings = run.config

    def one_step():
        loss = make_loss()
        loss.backward()
        loss.item()  # wait until a graphics chip has really finished

    seconds = seconds_per_step(one_step)
    run.meter.look()
    estimate = estimate_training(
        seconds, settings.train.steps, settings.run.max_hours, memory_gb=run.meter.peak_gb
    )
    print(f"Device: {run.device.type} | seed: {settings.run.seed} | folder: {run.folder}")
    print(estimate)


def train(run, model, make_loss, show=None):
    """Train for `train.steps` steps. `make_loss()` gets a batch and returns its loss."""
    settings = run.config.train
    announce(run, make_loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)
    for step in run.steps(model, optimizer):
        calm = min(1, 5 * (1 - step / settings.steps))  # slow down in the last fifth
        optimizer.param_groups[0]["lr"] = settings.lr * calm
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            run.log(step, loss=loss.item())
        if show and run.sample_due():
            show(step, loss.item())
```

The dots deserve a movie. This function draws one picture for each moment and saves them as an animation.

```python
def save_movie(path, moments, kind="model"):
    """Save the moments of `sample` as an animated picture."""
    pictures = []
    for i, dots in enumerate(moments):
        figure = draw({f"flow time t = {i / (len(moments) - 1):.2f}": (dots, kind)})
        figure.canvas.draw()
        pictures.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("P"))
        plt.close(figure)
    waits = [600] + [80] * (len(pictures) - 2) + [2000]  # rest at the start and at the end
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=waits, loop=0)
```

At last, the command that runs everything. Look at `make_loss`: it is only two lines, because all ideas are in `flow_loss`. The scores always use the same noise dots, so that two runs can be compared.

```python
from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Train on the face, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    plt.switch_backend("agg")  # save pictures without opening a window
    run = Run(config, "ch02", device=device, resume=resume, data="face-points-1")
    model = PointMLP(config.model.width, config.model.depth).to(device)
    noise = torch.randn(2000, 2, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        dots = face_points(config.train.batch).to(device)
        return flow_loss(model, dots, config.flow.time_sampling)

    def show(step, loss):
        dots = sample(model, noise, config.flow.steps)[-1]
        draw({f"step {step}": (dots, "model")}).savefig(run.samples / f"step_{step:05}.png")
        plt.close()
        print(f"step {step}: loss {loss:.2f}, on_shape {score_points(dots)['on_shape']:.2f}")

    train(run, model, make_loss, show)
    moments = sample(model, noise, config.flow.steps)
    save_movie(run.samples / "movie.gif", moments)
    scores = score_points(moments[-1])
    for steps, name in ((1, "1_step"), (4, "4_steps"), (100, "100_steps")):
        scores[f"on_shape_{name}"] = score_points(sample(model, noise, steps)[-1])["on_shape"]
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch02_flow_points/summary.py --config chapters/ch02_flow_points/configs/smoke.toml
```

Then use `laptop.toml` for the animation at the top. The command prints where it saved your movie. You can change any setting at the end of the line, for example `train.steps=5000`.

## Break it on purpose

In real projects, one mistake is very common: the sign of the velocity is flipped. It happens when you mix code from two projects that run time in different directions.

**Predict first.** We train with `noise - data` instead of `data - noise`. Will the loss look wrong? Where will the dots go?

```python
def backwards_loss(model, data):
    """The bug: the arrow points from the data to the noise."""
    noise, t = torch.randn_like(data), torch.rand(len(data))
    x_t, _ = mix(data, noise, t)
    return ((model(x_t, t) - (noise - data)) ** 2).mean()


broken, broken_losses = quick_train(backwards_loss)
dots = sample(broken, noise)[-1]
print(f"loss at the end: {sum(broken_losses[-200:]) / 200:.1f}")
print({name: round(value, 2) for name, value in score_points(dots).items()})
draw({"correct": (sample(model, noise)[-1], "model"), "sign flipped": (dots, "bug")})
plt.show()
```

**Expected output:** your numbers may differ a little.

```text
loss at the end: 1.3
{'on_shape': 0.05, 'covered': 0.65}
```

![Left: the correct model makes a clear face, in green. Right: with the flipped sign, dark red dots are scattered over the whole picture with a few odd lines, and there is no face](media/backwards.png)

**Look at the loss.** It is the same as before! The model learned its task perfectly well. We gave it the wrong task. The dots run away from the face instead of toward it, and many leave the picture. The odd lines come from places that the model never saw in training, so its arrows there mean nothing.

**How to detect it:** the loss cannot help you here. Look at samples, and test one example by hand. The test in section 2 finds this bug at once, because the velocity must be 4 and not −4.

**How to fix it:** use `data - noise`, or flip the sign of the arrow when you use a model from a project that runs time backwards.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| The dots fly apart | The sign of the velocity is flipped | Check that the target is `data - noise` |
| All dots land in the middle | Too few steps | Use 20 steps or more |
| The face is soft and blurry | The training was too short, or the waves are missing | Train longer, and check the inputs of the model |
| The loss stops falling above 1 | This is normal here, because paths cross | Look at samples and scores instead |
| An eye is missing | Dots land on the face, but a part was never learned | Look at `covered`, and train longer |

## In real models

The open project SiT makes pictures with the same method. Its file [path.py](https://github.com/willisma/SiT/blob/main/transport/path.py) contains our two formulas, in the class `ICPlan`.

- **The same:** the data gets the weight `t`, the noise gets `1 - t`, and the model learns data minus noise. In its default setting, all flow times are equally likely.
- **Different:** the model is a large transformer instead of our small network. It works on compressed pictures instead of dots. The file also supports curved paths.

## Scale-up path

- **10 times larger:** a graphics chip becomes important. Compare for yourself: run `laptop.toml` once with `--device cpu` at the end, and once without it.
- **100 times larger:** dots become pictures and videos. `mix`, `flow_loss`, and `sample` stay the same. The model changes, because it must understand how pixels belong together. Chapters 03 to 05 do this step by step.

## Recap

- A path is a straight line from noise at `t = 0` to data at `t = 1`.
- The model learns the velocity, which is data minus noise.
- Paths cross, so the model learns the average arrow, and the loss never reaches 0.
- Small Euler steps let the arrows get better on the way, while one big step lands in the middle.
- A flipped sign has a normal loss, so always look at samples.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** The noise is 1, the data is 5, and t is 0.75. Where is the point on the path?

- A. 2
- B. 3
- C. 4

<details>
<summary>Show the answer</summary>

**C.** 0.25 × 1 + 0.75 × 5 = 4. At t = 0.75 we are close to the data.

</details>

**Question 2.** Your loss stops falling at 1.3. What should you do first?

- A. Look at samples, because the loss does not reach 0 here
- B. Raise the learning rate until the loss is 0
- C. Give up, because the model is broken

<details>
<summary>Show the answer</summary>

**A.** Paths cross, so even a perfect model has a loss above 0. Samples and scores show if the model is good.

</details>

**Question 3.** Why does a single Euler step put all dots in the middle of the face?

- A. The model has too few layers
- B. At t = 0 the model can only give the average arrow, and it leads to the center
- C. The noise is too strong

<details>
<summary>Show the answer</summary>

**B.** From pure noise, every part of the face is still possible. The average of all these arrows leads to the center. Later steps know more.

</details>

**Question 4.** Your dots fly apart, but the loss looks normal. What is the most likely bug?

- A. The batch is too small
- B. Too many Euler steps
- C. The sign of the velocity is flipped

<details>
<summary>Show the answer</summary>

**C.** The model learned `noise - data` very well, so the loss is normal. But following these arrows leads away from the data.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Flow matching](../../docs/resources.md#5-flow-matching): the original papers, and the best pictures for building intuition.
- [Foundations](../../docs/resources.md#4-foundations): if training a network is still new to you.
- [Suggested learning path](../../docs/resources.md#3-suggested-learning-path): what comes after the dots.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
