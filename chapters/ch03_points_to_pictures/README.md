<!-- Generated from main.py. Edit that file instead. -->

# Chapter 03: From points to pictures

**In one sentence:** We use the same flow matching as before, but now each "dot" is a whole picture, and we can ask for a red ball.

**Everyday analogy:** A sculptor first sees only a rough block. With each cut the figure gets clearer. If you say "make a cat", every cut goes a little more toward a cat.

## What you will make

![Animation: twelve squares of colored noise slowly turn into a red, blue, yellow, and white ball, square, and triangle](media/preview.gif)

You tell the model what you want, such as "yellow triangle", and it draws one from noise. It draws a new one each time, at a new place and in a new size.

![Diagram: the network looks like the letter U. An orange box marked noisy picture, 32 by 32, goes down through 16 by 16 to 8 by 8, and up again to a pink box marked velocity, 32 by 32. Two dotted lines marked shortcut connect the left and the right side](media/unet.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | build a small network for pictures, take better steps, ask for what you want, and spot guidance that is too strong |
| **You need** | flow matching: `mix`, `flow_loss`, and Euler steps (chapter 02) |
| **You do not need** | a graphics card. The longest step on this page takes about a minute on the processor |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | the pictures above | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch03_points_to_pictures/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we look at the pictures (1). Then we build a network that understands them (2) and tell it what to draw (3). We train it (4). After that come two tools for better results: a smarter step (5) and guidance (6). At the end, we do a longer run (7).

## 1. A picture is one point with 3,072 numbers

In chapter 02, a dot was two numbers. A small color picture has 32 × 32 pixels, and each pixel has three numbers: red, green, and blue. That makes 32 × 32 × 3 = 3,072 numbers.

So a picture is **one point**, just in a space with 3,072 directions instead of 2. Nobody can imagine such a space, and you do not have to. The formulas do not care how many numbers there are. `mix` and `flow_loss` work without any change.

Our pictures come from the **Practice World**, a tiny world that we made ourselves. Each picture shows one object. There are 3 shapes and 4 colors, so there are 12 kinds. The number of the kind is called the **label**.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.flow.paths import flow_loss
from flowworld.world.batches import LABELS, grid, picture_batch, save_gif, to_frames
from flowworld.world.scores import score_pictures
```

`picture_batch` makes as many random pictures as we want. The numbers go from −1 (black) to 1 (full brightness), because that fits well with noise, which is also spread around 0.

```python
torch.manual_seed(0)
pictures, label = picture_batch(12)
print("one batch:", list(pictures.shape))
print("lowest and highest number:", round(pictures.min().item()), round(pictures.max().item()))
print("the first picture:", LABELS[label[0]])

plt.figure(figsize=(9, 3.2))
plt.imshow(grid(to_frames(pictures), columns=6))
plt.axis("off")
plt.show()
```

**Expected output:**

```text
one batch: [12, 3, 32, 32]
lowest and highest number: -1 1
the first picture: red triangle
```

![Twelve small black pictures. Each one shows one ball, square, or triangle in red, blue, yellow, or white](media/data.png)

## 2. A network that sees neighbors

**The idea.** We could give all 3,072 numbers to the network of chapter 02. That works badly, because this network does not know which pixels are neighbors. For a picture, neighbors are everything: an edge is a bright pixel next to a dark one.

A **convolution** looks at a small window, usually 3 × 3 pixels. It slides this window over the whole picture and does the same small calculation at each place. So what it learns in one corner, it also knows in every other corner.

**By hand.** Take one row of a picture: `0 0 1 1`. Our window has 2 numbers: `-1` and `1`. We multiply and add at each place:

| Window sits on | Calculation | Result |
|---|---|---|
| `0 0` | −1 × 0 + 1 × 0 | 0 |
| `0 1` | −1 × 0 + 1 × 1 | **1** |
| `1 1` | −1 × 1 + 1 × 1 | 0 |

The result is 1 exactly where the row changes from dark to bright. This window finds edges. We chose its numbers by hand, but in a network, training finds them.

```python
row = torch.tensor([[[0.0, 0.0, 1.0, 1.0]]])
window = torch.tensor([[[-1.0, 1.0]]])
print(torch.nn.functional.conv1d(row, window).flatten().tolist())
```

**Expected output:** `[0.0, 1.0, 0.0]`

**From a window to the whole picture.** A 3 × 3 window sees very little. To know that something is a triangle, the network must see all of it. The trick is to **shrink the picture**: average each block of 2 × 2 pixels into one. After two such steps the picture is only 8 × 8, and now a 3 × 3 window covers a large part of it.

But a small picture has lost its fine details, and we need them for sharp edges. So we also build **skip connections**. They carry the larger pictures from the way down directly to the way up. Look at the diagram at the top: this shape gave the network its name, **U-Net**.

**The time and the label.** The network must know the flow time `t`, because a noisy picture needs another answer than a nearly finished one. We use the waves from chapter 02 again, from slow ones to fast ones.

```python
import math

import torch
import torch.nn.functional as F
from torch import nn


def waves(values, count=64):
    """Turn each number into `count` waves, from slow to fast. Adds one dimension at the end."""
    speeds = torch.logspace(0, 2, count // 2, device=values.device)  # from 1 to 100
    angles = math.pi / 2 * values[..., None] * speeds
    return torch.cat([angles.sin(), angles.cos()], dim=-1)
```

The next piece is one **block**: two convolutions, and between them the information about time and label. We call this information the **condition**. It is added to every pixel.

Two helpers keep the training calm. `GroupNorm` brings the numbers back to a normal size after each convolution. And the block *adds* its result to its input (`self.short(x) + y`), so it only has to learn what should change.

```python
class ConvBlock(nn.Module):
    """Two convolutions. The condition is added between them."""

    def __init__(self, before, after, condition):
        super().__init__()
        self.first = nn.Conv2d(before, after, 3, padding=1)
        self.second = nn.Conv2d(after, after, 3, padding=1)
        self.norm_1, self.norm_2 = nn.GroupNorm(8, after), nn.GroupNorm(8, after)
        self.tell = nn.Linear(condition, after)
        self.short = nn.Conv2d(before, after, 1)

    def forward(self, x, condition):
        y = F.silu(self.norm_1(self.first(x)))
        y = y + self.tell(condition)[:, :, None, None]  # the same for every pixel
        y = F.silu(self.norm_2(self.second(y)))
        return self.short(x) + y
```

Now the whole U-Net. Read `forward` next to the diagram: three blocks on the way down, one at the bottom, and two on the way up. `torch.cat` is the skip connection.

```python
class ConvNet(nn.Module):
    """A small U-Net that predicts the velocity of pictures [B, 3, H, W]."""

    def __init__(self, width=32, labels=12):
        super().__init__()
        self.labels = labels  # this number itself means "no label"
        small, middle, large = width, 2 * width, 4 * width
        self.clock = nn.Sequential(nn.Linear(64, large), nn.SiLU(), nn.Linear(large, large))
        self.name = nn.Embedding(labels + 1, large)  # one list of numbers for each label
        self.down_1 = ConvBlock(3, small, large)
        self.down_2 = ConvBlock(small, middle, large)
        self.down_3 = ConvBlock(middle, large, large)
        self.bottom = ConvBlock(large, large, large)
        self.up_2 = ConvBlock(large + middle, middle, large)
        self.up_1 = ConvBlock(middle + small, small, large)
        self.out = nn.Conv2d(small, 3, 3, padding=1)

    def forward(self, x_t, t, label=None):
        if label is None:
            label = torch.full((len(x_t),), self.labels, device=x_t.device)
        condition = F.silu(self.clock(waves(t)) + self.name(label))
        a = self.down_1(x_t, condition)  # 32 x 32
        b = self.down_2(F.avg_pool2d(a, 2), condition)  # 16 x 16
        c = self.down_3(F.avg_pool2d(b, 2), condition)  # 8 x 8
        c = self.bottom(c, condition)
        b = self.up_2(torch.cat([F.interpolate(c, scale_factor=2), b], dim=1), condition)
        a = self.up_1(torch.cat([F.interpolate(b, scale_factor=2), a], dim=1), condition)
        return self.out(a)
```

**The test.** The answer must have the same shape as the picture: one arrow per number. And a change in one corner must reach the opposite corner. If it does not, the network cannot see whole objects.

```python
torch.manual_seed(0)
model = ConvNet(width=16)
x_t, t = torch.randn(2, 3, 32, 32), torch.rand(2)
print("same shape:", model(x_t, t, torch.tensor([0, 5])).shape == x_t.shape)

changed = x_t.clone()
changed[:, :, 0, 0] += 1  # the corner at the top left
difference = (model(changed, t) - model(x_t, t)).abs()
print("reaches the far corner:", difference[:, :, 31, 31].max().item() > 0)
```

**Expected output:**

```text
same shape: True
reaches the far corner: True
```

## 3. Tell the model what to draw

**The idea.** During training, we show the model the label of each picture. Then it learns: "with this label, the arrows lead to a red ball."

There is one small trick. For one picture in ten, we hide the label. So the same model also learns to draw *without* a wish. This costs nothing now, and we need it in section 6.

**The code.** `forget_some` hides labels at random. `label_loss` is the `flow_loss` of chapter 02 with a label inside.

```python
import torch

from flowworld.flow.paths import flow_loss


def forget_some(label, nothing, share=0.1):
    """Replace a random share of the labels with the number that means "no label"."""
    hide = torch.rand(len(label), device=label.device) < share
    return torch.where(hide, nothing, label)


def label_loss(model, data, label, times="uniform"):
    """The flow matching loss for a model that also gets a label."""
    label = forget_some(label, model.labels)
    return flow_loss(lambda x_t, t: model(x_t, t, label), data, times)
```

**The test.** We hide the labels of 10,000 pictures. About 10% should be gone, and the others must not change.

```python
torch.manual_seed(0)
label = torch.randint(12, (10_000,))
after = forget_some(label, nothing=12)
print("hidden:", round((after == 12).float().mean().item(), 2))
print("others unchanged:", torch.equal(after[after != 12], label[after != 12]))
```

**Expected output:**

```text
hidden: 0.1
others unchanged: True
```

## 4. Train it on pictures

The loop is the same as in chapter 02. To save time, we make 4,096 pictures once and use them again and again. This is the slowest cell of the page: it takes about a minute.

```python
def quick_train(steps=450, batch=32, seed=0):
    """Train a small model for a short time. Returns the model and its loss over time."""
    torch.manual_seed(seed)
    model, losses = ConvNet(width=24), []
    pictures, labels = picture_batch(4096)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 2e-3 * min(1, 5 * (1 - step / steps))  # calm end
        chosen = torch.randint(len(pictures), (batch,))
        loss = label_loss(model, pictures[chosen], labels[chosen], "logit-normal")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


model, losses = quick_train()
print(f"loss at the start: {sum(losses[:10]) / 10:.2f}")
print(f"loss at the end:   {sum(losses[-50:]) / 50:.2f}")
```

**Expected output:** your numbers may differ a little.

```text
loss at the start: 1.10
loss at the end:   0.04
```

This time the loss is nearly 0. Paths still cross, but most of each picture is plain black, and black is easy to predict. Again, the loss does not tell us if the pictures are good. So let us make some.

## 5. A better step

**The idea.** An Euler step looks at the arrow *here* and walks. If the path bends, it leaves the path a little, each time. A **Heun step** is more careful. It walks a trial step, looks at the arrow *there* too, and then uses the average of both arrows.

**By hand.** Take a place where the arrow is always as long as the number itself: at 1 the arrow is 1, at 2 it is 2. We start at 1 and go for one unit of time. For this case, the exact answer is known: 2.718.

| Method | Calculation | Result | Questions to the model |
|---|---|---|---|
| Euler, 1 step | 1 + 1 | 2 | 1 |
| Euler, 2 steps | 1 + 0.5 = 1.5, then 1.5 + 0.75 | 2.25 | 2 |
| Heun, 1 step | trial step to 2, the average arrow is (1 + 2) / 2 = 1.5, then 1 + 1.5 | **2.5** | 2 |

Heun asks two questions per step. So it is only fair to compare it with *two* Euler steps. It is still closer to 2.718.

**One exception: the last step.** There, the trial step ends at `t = 1`, where no noise is left. The model has hardly ever seen such a picture in training, so its arrow there can be nonsense. That is why `generate` always takes a plain Euler step at the end. So 10 Heun steps ask 9 × 2 + 1 = 19 questions.

```python
import torch


def euler_step(model, x, t, size):
    """Follow the arrow at this place. One question to the model."""
    return x + size * model(x, t)


def heun_step(model, x, t, size):
    """Try the step, look at the arrow there, and use the average. Two questions."""
    here = model(x, t)
    there = model(x + size * here, t + size)
    return x + size * (here + there) / 2


@torch.no_grad()
def generate(model, noise, steps=20, step=heun_step, watch=None):
    """Go from noise (t = 0) to data (t = 1). `watch` is called with every moment."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        last = i + 1 == steps  # a second look at t = 1 would ask what was never practiced
        x = (euler_step if last else step)(model, x, t, 1 / steps)
        if watch:
            watch(x)
    return x
```

**The test.** The same three rows, now with the code.

```python
def arrow(x, t):
    """The arrow is as long as the number itself."""
    return x


one = torch.tensor([[1.0]])
print("Euler, 1 step: ", generate(arrow, one, steps=1, step=euler_step).item())
print("Euler, 2 steps:", generate(arrow, one, steps=2, step=euler_step).item())
print("Heun, 1 step:  ", heun_step(arrow, one, t=0, size=1).item())
```

**Expected output:**

```text
Euler, 1 step:  2.0
Euler, 2 steps: 2.25
Heun, 1 step:   2.5
```

Now let our model draw. We ask for all 12 kinds.

```python
wishes = torch.arange(12)
noise = torch.randn(12, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def show(pictures):
    """Draw 12 pictures in a row, in the order of LABELS."""
    rows = grid(to_frames(pictures), columns=12)
    plt.figure(figsize=(12, 12 * rows.shape[0] / rows.shape[1]))
    plt.imshow(rows)
    plt.axis("off")
    plt.tight_layout()


drawn = generate(lambda x, t: model(x, t, wishes), noise, steps=10)
show(drawn)
plt.show()
```

**Expected output:** your pictures may look a little different.

![Twelve pictures with soft blobs. The first ones are red, blue, yellow, and white, and this order repeats. The colors are right, but the shapes have no clear corners](media/first.png)

After one minute of training, the colors are right, but the shapes are still soft blobs. Shapes need more training. The laptop run at the end of the chapter does that. These are its measured scores: the share of pictures with the right shape **and** the right color, as the lowest and highest of 3 seeds.

| Method | Questions to the model | Right object |
|---|---|---|
| Euler, 5 steps | 5 | not yet measured |
| Heun, 3 steps | 5 | not yet measured |
| Euler, 19 steps | 19 | not yet measured |
| Heun, 10 steps | 19 | not yet measured |

Compare only rows with the same number of questions. Each question costs the same time.

## 6. Guidance: turn up the wish

**The idea.** Our model can give two arrows for the same noisy picture:

- the arrow **with** the label: "toward a red ball",
- the arrow **without** a label: "toward any object".

The difference between them is the wish itself: what makes it a *red ball* and not just *something*. **Guidance** makes this difference larger.

**By hand.** Without the label, the arrow is 2. With the label, it is 3. So the wish is 3 − 2 = 1. With a guidance of 4, we take the wish 4 times:

$$\text{without} + \text{guidance} \cdot (\text{with} - \text{without}) = 2 + 4 \cdot (3 - 2) = 6$$

In words: start from the arrow without a wish, and add the wish several times.

| Guidance | Arrow | Meaning |
|---|---|---|
| 0 | 2 | ignore the wish |
| 1 | 3 | exactly the arrow with the label, so nothing changes |
| 4 | 6 | the wish is much stronger |

This method is also called **classifier-free guidance**. Guidance needs two answers from the model for each question, so it takes about twice as long.

```python
def guided(model, label, guidance=1.0):
    """Return a model with only `x_t` and `t` as inputs that follows the label more strongly."""

    def velocity(x_t, t):
        with_label = model(x_t, t, label)
        if guidance == 1:
            return with_label  # nothing to add, so save half of the work
        without = model(x_t, t)
        return without + guidance * (with_label - without)

    return velocity
```

**The test.** A stand-in model gives the arrows from the table: 3 with a label, and 2 without.

```python
def stand_in(x_t, t, label=None):
    """The arrow is 2, or 3 with a label."""
    return torch.full_like(x_t, 2.0 if label is None else 3.0)


for guidance in (0, 1, 4):
    print(f"guidance {guidance}:", guided(stand_in, wishes, guidance)(one, None).item())
```

**Expected output:**

```text
guidance 0: 2.0
guidance 1: 3.0
guidance 4: 6.0
```

**How strong should it be?** A little guidance gives clearer pictures that fit the wish better. The price is variety: the pictures become more alike. Too much guidance breaks them, as you will see soon. These are the scores of the laptop run:

| Guidance | Right object |
|---|---|
| 1 | not yet measured |
| 2 | not yet measured |
| 10 | not yet measured |

## 7. The real run

There are no new ideas here. `run_chapter` connects the pieces. Compare it with chapter 02: only the model, the data, and the pictures are different.

```python
from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train on pictures, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch03", device=device, resume=resume, data="practice-world-1")
    model = ConvNet(config.model.width).to(device)
    wishes = torch.arange(240, device=device) % len(LABELS)
    noise = torch.randn(240, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        pictures, label = picture_batch(config.train.batch, device=device)
        return label_loss(model, pictures, label, config.flow.time_sampling)

    def draw(steps=config.flow.steps, step=heun_step, guidance=1.0):
        return to_frames(generate(guided(model, wishes, guidance), noise, steps, step))

    def show(step, loss):
        pictures = draw()
        plt.imsave(run.samples / f"step_{step:06}.png", grid(pictures[:24], columns=12))
        right = score_pictures(pictures, wishes.cpu())["right_object"]
        print(f"step {step}: loss {loss:.3f}, right_object {right:.2f}")

    train(run, model, make_loss, show)
    scores = score_pictures(draw(), wishes.cpu())
    for name, options in COMPARE.items():
        scores[f"right_object_{name}"] = score_pictures(draw(**options), wishes.cpu())[
            "right_object"
        ]
    save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")
```

<details>
<summary>What changed</summary>

**What changed** compared with `run_chapter` in chapter 02:

```diff
 def run_chapter(argv):
-    """Train on the face, save samples, and score the result."""
+    """Train on pictures, save samples, and score the result."""
     config, device, resume = parse_command(argv)
-    plt.switch_backend("agg")  # save pictures without opening a window
-    run = Run(config, "ch02", device=device, resume=resume, data="face-points-1")
-    model = PointMLP(config.model.width, config.model.depth).to(device)
-    noise = torch.randn(2000, 2, generator=torch.Generator().manual_seed(0)).to(device)
+    run = Run(config, "ch03", device=device, resume=resume, data="practice-world-1")
+    model = ConvNet(config.model.width).to(device)
+    wishes = torch.arange(240, device=device) % len(LABELS)
+    noise = torch.randn(240, 3, 32, 32, generator=torch.Generator().manual_seed(0)).to(device)
 
     def make_loss():
-        dots = face_points(config.train.batch).to(device)
-        return flow_loss(model, dots, config.flow.time_sampling)
+        pictures, label = picture_batch(config.train.batch, device=device)
+        return label_loss(model, pictures, label, config.flow.time_sampling)
+
+    def draw(steps=config.flow.steps, step=heun_step, guidance=1.0):
+        return to_frames(generate(guided(model, wishes, guidance), noise, steps, step))
 
     def show(step, loss):
-        dots = sample(model, noise, config.flow.steps)[-1]
-        draw({f"step {step}": (dots, "model")}).savefig(run.samples / f"step_{step:05}.png")
-        plt.close()
-        print(f"step {step}: loss {loss:.2f}, on_shape {score_points(dots)['on_shape']:.2f}")
+        pictures = draw()
+        plt.imsave(run.samples / f"step_{step:06}.png", grid(pictures[:24], columns=12))
+        right = score_pictures(pictures, wishes.cpu())["right_object"]
+        print(f"step {step}: loss {loss:.3f}, right_object {right:.2f}")
 
     train(run, model, make_loss, show)
-    moments = sample(model, noise, config.flow.steps)
-    save_movie(run.samples / "movie.gif", moments)
-    scores = score_points(moments[-1])
-    for steps, name in ((1, "1_step"), (4, "4_steps"), (100, "100_steps")):
-        scores[f"on_shape_{name}"] = score_points(sample(model, noise, steps)[-1])["on_shape"]
+    scores = score_pictures(draw(), wishes.cpu())
+    for name, options in COMPARE.items():
+        scores[f"right_object_{name}"] = score_pictures(draw(**options), wishes.cpu())[
+            "right_object"
+        ]
+    save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
     run.finish(scores)
```

</details>

Two small parts are still missing: the list of comparisons for the tables above, and the movie from noise to picture.

```python
COMPARE = {
    "euler_5": {"steps": 5, "step": euler_step},
    "heun_3": {"steps": 3},
    "euler_19": {"steps": 19, "step": euler_step},
    "guidance_2": {"guidance": 2.0},
    "guidance_10": {"guidance": 10.0},
}


def save_movie(path, model, wishes, noise):
    """Save the way from noise to picture as an animation, with a rest at the end."""
    moments = [noise]
    generate(guided(model, wishes), noise, steps=24, watch=moments.append)
    moments += [moments[-1]] * 16
    frames = np.stack([to_frames(moment) for moment in moments], axis=1)
    save_gif(path, grid(frames, columns=4), fps=12)


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch03_points_to_pictures/summary.py --config chapters/ch03_points_to_pictures/configs/smoke.toml
```

The quick run trains for only a few steps. So its pictures are only colored blobs. That is normal. This run only shows that everything works.

Then use `laptop.toml` for the pictures at the top. A graphics chip is much faster here. Without one, start with a shorter run, for example with `train.steps=2000` at the end of the line.

## Break it on purpose

Guidance makes the wish stronger. So why not take a lot of it?

**Predict first.** We draw the same 12 pictures with guidance 1 and with guidance 12. What will happen to the colors, and what to the shapes?

```python
def too_bright(pictures):
    """Share of numbers that are clearly outside the allowed range from -1 to 1."""
    return ((pictures > 1.2) | (pictures < -1.2)).float().mean().item()


strong = generate(guided(model, wishes, guidance=12), noise, steps=10)
print("guidance 1 stays in the range: ", too_bright(drawn) < 0.02)
print("guidance 12 leaves the range:  ", too_bright(strong) > 0.1)
show(torch.cat([drawn, strong]))
plt.show()
```

**Expected output:**

```text
guidance 1 stays in the range:  True
guidance 12 leaves the range:   True
```

![Two rows of twelve pictures. The upper row has soft blobs with natural colors. In the lower row the blobs are larger, torn, and in harsh colors, and there are colored spots in the background](media/too_strong.png)

**Look at the lower row.** The colors are harsh, the objects are too large, and spots appear in the background. The arrows became so long that the pictures left the range that the model knows. No real picture has numbers beyond 1 or below −1.

**How to detect it:** the training loss cannot show this bug, because guidance is used only after training. Look at samples, and count the numbers outside the range from −1 to 1.

**How to fix it:** lower the guidance. Try 1, 2, and 4 with the same noise, and keep the lowest value that follows the wish.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Harsh colors, objects too large | Guidance is too strong | Use a lower guidance |
| Right colors, but soft shapes | The training was too short | Train longer. Colors are learned first, shapes later |
| Heun is much worse than Euler | The last step asks the model at `t = 1`, which it never practiced | Take a plain Euler step at the end |
| The label changes nothing | The label never reaches the network, or all labels were hidden | Draw the same noise with two labels and compare |
| A fine pattern of small squares | The way up doubles pixels, and the last layers did not smooth them yet | Train longer, and check the skip connections |

## In real models

Wan 2.2 is a large open video model. Its file [text2video.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/text2video.py) contains the line that you wrote in section 6.

- **The same:** it asks the model twice, with and without the wish, and makes the difference larger.
- **Different:** the wish is a sentence, not a number from 0 to 11. "Without" uses a sentence that describes bad videos, so the result moves away from them. The network is a transformer, which you will build in the next chapter.

## Scale-up path

- **10 times larger:** for pictures with 100 × 100 pixels, the U-Net gets more levels, so that it can still see everything. The graphics chip becomes necessary.
- **100 times larger:** large models first compress the picture and then do all of this on the small version. Most new ones also replace the U-Net with a transformer. Flow matching, the steps, and guidance stay the same.

## Recap

- A picture is one point with many numbers, so flow matching works without any change.
- A convolution does the same small calculation everywhere, and a U-Net sees both details and the whole.
- A label tells the model what to draw, and hiding it sometimes prepares the model for guidance.
- A Heun step uses the average of two arrows, so compare methods by questions to the model, not by steps.
- Guidance makes the wish stronger, but too much of it destroys the picture.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Why do we not use the small network of chapter 02 for pictures?

- A. It does not know which pixels are neighbors
- B. It cannot calculate with more than 2 numbers
- C. It does not work with flow matching

<details>
<summary>Show the answer</summary>

**A.** It could take 3,072 numbers, but it would have to learn every place of the picture separately. A convolution uses the same small window everywhere.

</details>

**Question 2.** Without a label the arrow is 2, and with the label it is 5. What is the arrow with a guidance of 2?

- A. 7
- B. 8
- C. 10

<details>
<summary>Show the answer</summary>

**B.** The wish is 5 − 2 = 3. Two times the wish is 6, and 2 + 6 = 8.

</details>

**Question 3.** You compare 10 Euler steps with 10 Heun steps. Why is that not fair?

- A. Heun asks the model about twice as often
- B. Euler only works for dots
- C. Heun needs another model

<details>
<summary>Show the answer</summary>

**A.** The time goes into the questions to the model. So give both methods the same number of questions.

</details>

**Question 4.** The colors of your pictures are far too harsh, and spots appear in the background. What do you check first?

- A. The learning rate
- B. The guidance
- C. The number of training pictures

<details>
<summary>Show the answer</summary>

**B.** Guidance that is too strong pushes the numbers beyond the range that the model knows. Try a lower value with the same noise.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Flow matching](../../docs/resources.md#5-flow-matching): the papers behind the path and the steps.
- [Foundations](../../docs/resources.md#4-foundations): more about convolutions and training.
- [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): the network that replaces the U-Net in the next chapter.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
