<!-- Generated from main.py. Edit that file instead. -->

# Chapter 04: Attention and the diffusion transformer

**In one sentence:** We cut a picture into small pieces, let the pieces talk to each other, and get the network behind most modern video models.

**Everyday analogy:** Many people each hold one piece of a puzzle. Nobody sees the whole picture. But each one can ask all the others, and together they find out what the picture shows.

## What you will make

![Animation: twelve squares of colored noise slowly turn into a red, blue, yellow, and white ball, square, and triangle](media/preview.gif)

The result looks like the one of chapter 03, but the network behind it is completely different. It has no windows that slide over the picture. Because of that, it will also work for video in the next chapter.

![Diagram: a picture of a ball is cut into 8 rows of 8 square pieces. An arrow leads to a row of boxes marked token 1, token 2, and so on. Pink arrows from one token point to all the others](media/tokens.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | cut pictures into tokens, build attention, tell the model where each piece belongs, and spot missing positions |
| **You need** | the U-Net, labels, and `generate` (chapter 03) |
| **You do not need** | a graphics card for this page. For the laptop run, a graphics chip helps a lot |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | the pictures above | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch04_transformer/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we cut a picture into tokens (1). Then we build attention, the way tokens talk to each other (2), and give each token a place (3). We put both into a block that also knows the time and the label (4), and stack the blocks (5). A quick test shows that the model learns (6). At the end, we do a longer run (7).

## 1. Tokens: cut the picture into pieces

**The idea.** A **transformer** does not work on pixels. It works on a list of **tokens**, and a token is simply a list of numbers. For a sentence, a token is a word or a part of a word. For a picture, we cut it into small squares, called **patches**. Each patch becomes one token.

**By hand.** Our picture has 32 × 32 pixels, and a patch has 4 × 4 pixels. That gives 8 patches in each row and 8 rows, so 64 tokens. Each token holds 4 × 4 pixels × 3 colors = 48 numbers.

Nothing is lost here. It is the same picture in another order: 64 × 48 = 3,072 numbers, as before.

**The code** splits height and width into "which patch" and "which pixel inside the patch". Then it puts the numbers of each patch next to each other.

```python
import torch
from torch import nn

from flowworld.models.attention import Attention
from flowworld.models.conv_net import waves


def to_patches(pictures, patch):
    """Cut pictures [B, C, H, W] into tokens [B, N, C * patch * patch]."""
    b, c, h, w = pictures.shape
    x = pictures.reshape(b, c, h // patch, patch, w // patch, patch)
    return x.permute(0, 2, 4, 1, 3, 5).flatten(3).flatten(1, 2)


def from_patches(tokens, patch, height, width):
    """Put the tokens back together. The exact reverse of `to_patches`."""
    b, rows, columns = len(tokens), height // patch, width // patch
    x = tokens.reshape(b, rows, columns, -1, patch, patch)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, -1, height, width)
```

**The test.** A tiny picture with the numbers 0 to 15 is easy to check by eye. With patches of 2 × 2, the first token must hold the upper left corner: 0, 1, 4, and 5.

```python
tiny = torch.arange(16.0).view(1, 1, 4, 4)
print(tiny[0, 0].int().tolist())
print("first token:", to_patches(tiny, 2)[0, 0].int().tolist())

picture = torch.randn(1, 3, 32, 32)
tokens = to_patches(picture, 4)
print("tokens of a real picture:", list(tokens.shape))
print("nothing is lost:", torch.equal(from_patches(tokens, 4, 32, 32), picture))
```

**Expected output:**

```text
[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
first token: [0, 1, 4, 5]
tokens of a real picture: [1, 64, 48]
nothing is lost: True
```

## 2. Attention: tokens ask each other

**The idea.** One patch shows a piece of a yellow edge. Is it part of a ball or a triangle? The patch cannot know this alone. It must ask the others. This is **attention**. Each token makes three small lists of numbers:

- a **query**: "what am I looking for?"
- a **key**: "what do I have?"
- a **value**: "what do I tell you, if you are interested?"

A token compares its query with the keys of all tokens. Where they fit well, it listens more. Its answer is the average of all values, and well-fitting tokens count more.

**By hand.** Our token has the query 1. There are two tokens to ask:

| | Key | Fit: query × key | Weight before | Share | Value |
|---|---|---|---|---|---|
| Token A | 0 | 0 | e⁰ = 1 | 1 / 4 = 25% | 4 |
| Token B | 1.1 | 1.1 | e¹·¹ = 3 | 3 / 4 = 75% | 8 |

The answer is 25% of 4 plus 75% of 8, which is 1 + 6 = **7**. Token B fits better, so its value counts three times as much.

Turning the fits into shares that add up to 100% is called **softmax**: take e to the power of each number, then divide by the sum.

$$\text{answer} = \text{softmax}\left(\frac{\text{query} \cdot \text{key}}{\sqrt{\text{numbers per query}}}\right) \cdot \text{value}$$

In words: compare, turn into shares, and average the values. The square root is only there to keep the numbers small when the lists are long. In our example each list has 1 number, and the square root of 1 is 1.

**The code** does this for all tokens at once. The sign `@` multiplies and adds: each query with each key. A `mask` can forbid some pairs. We do not need it here, but a test in chapter 05 does.

```python
import math

import torch.nn.functional as F
from torch import nn


def simple_attention(query, key, value, mask=None):
    """Every query [.., N, D] looks at all keys. `mask` is True where looking is allowed."""
    fit = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    if mask is not None:
        fit = fit.masked_fill(~mask, -math.inf)
    return fit.softmax(dim=-1) @ value
```

**The test.** First our example with the numbers from the table. Then a comparison with the version that PyTorch brings along.

```python
query = torch.tensor([[1.0]])
key = torch.tensor([[0.0], [1.0986]])  # e to the power of 1.0986 is 3
value = torch.tensor([[4.0], [8.0]])
print("by hand:", round(simple_attention(query, key, value).item(), 2))

q, k, v = torch.randn(3, 2, 64, 32).unbind(0)
trusted = torch.nn.functional.scaled_dot_product_attention(q, k, v)
print("same as PyTorch:", torch.allclose(simple_attention(q, k, v), trusted, atol=1e-5))
```

**Expected output:**

```text
by hand: 7.0
same as PyTorch: True
```

**The efficient version.** Our simple version builds a full table: for 64 tokens, it holds 64 × 64 = 4,096 fits. PyTorch's version gives the same answer, but it can use special programs for each chip that often avoid storing the whole table. So we understand our own version and use theirs.

There is a trap. These special programs accept tokens with exactly 4 dimensions. With 5, as in a video, PyTorch silently uses a slow way. So `fast_attention` first puts all rows into one long list.

**Several heads.** One question is not enough. A token may want to know "who has my color?" and also "who is my neighbor?". So we split the numbers of each token into groups, called **heads**, and each head asks its own question.

The class below makes queries, keys, and values from the tokens, and splits them into heads. At the end, it joins the answers. The input `turn` stays empty in this chapter. Chapter 05 uses it for positions in a video.

```python
def fast_attention(query, key, value, mask=None):
    """The same answer from PyTorch. Its fast programs want exactly 4 dimensions."""
    parts = (x.flatten(0, -4) for x in (query, key, value))  # [rows, heads, N, D / heads]
    answer = F.scaled_dot_product_attention(*parts, mask)
    return answer.unflatten(0, query.shape[:-3])


class Attention(nn.Module):
    """All tokens [.., N, D] ask each other, with several heads."""

    def __init__(self, width, heads, simple=False):
        super().__init__()
        self.heads = heads
        self.ask = nn.Linear(width, 3 * width)  # query, key, and value in one go
        self.out = nn.Linear(width, width)
        self.look = simple_attention if simple else fast_attention

    def forward(self, x, turn=None, mask=None):
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))  # [.., N, 3, heads, D / heads]
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)  # each [.., heads, N, D / heads]
        if turn is not None:
            query, key = turn(query), turn(key)
        answer = self.look(query, key, value, mask)
        return self.out(answer.transpose(-3, -2).flatten(-2))
```

**The test.** Both versions share the same weights, so they must give the same answer.

```python
torch.manual_seed(0)
fast, simple = Attention(32, heads=4), Attention(32, heads=4, simple=True)
simple.load_state_dict(fast.state_dict())
x = torch.randn(2, 64, 32)
print("shape stays the same:", list(fast(x).shape))
print("simple and fast agree:", torch.allclose(fast(x), simple(x), atol=1e-5))
```

**Expected output:**

```text
shape stays the same: [2, 64, 32]
simple and fast agree: True
```

How much faster is it? The laptop run measures this with its own model size: the simple version takes not yet measured times as long.

**Do not expect much here.** On a free graphics card (a T4), the simple version took [0.997 to 1.144](../../results/ch04-t4.json) times as long, so both were about equally fast. A picture has only 64 tokens in this chapter. The fast version pays off when there are many more tokens, as in long videos.

## 3. Positions: where does each piece belong?

**The idea.** Attention has a surprising gap: **it does not know the order of the tokens.** It only compares queries with keys. If you shuffle all patches, each patch still gets exactly the same answer. For attention, a picture is just a bag of pieces.

Let us check this strange claim. We shuffle the tokens, run attention, and undo the shuffling.

```python
shuffled = torch.randperm(64)
back = shuffled.argsort()
answer = fast(x)
answer_shuffled = fast(x[:, shuffled])[:, back]
print("attention does not notice:", torch.allclose(answer, answer_shuffled, atol=1e-5))
```

**Expected output:** `attention does not notice: True`

So we must tell each token its place. We give every row and every column its own pattern of numbers, and add it to the token. For the pattern we use the `waves` from chapter 03: slow waves say "upper or lower half", fast waves say "exactly this row".

**By hand.** The token in row 2 and column 5 gets the waves of 2/8 in the first half of its numbers, and the waves of 5/8 in the second half. No other token has this pair.

```python
def places(rows, columns, width):
    """A pattern of `width` numbers for each place in the grid, with shape [N, width]."""
    row, column = torch.meshgrid(
        torch.arange(rows) / rows, torch.arange(columns) / columns, indexing="ij"
    )
    halves = [waves(row.flatten(), width // 2), waves(column.flatten(), width // 2)]
    return torch.cat(halves, dim=-1)
```

**The test.** All 64 patterns must be different, and now attention must notice the shuffling.

```python
pattern = places(8, 8, 32)
distance = torch.cdist(pattern, pattern) + 99 * torch.eye(64)  # leave out each one with itself
print("all places differ:", distance.min().item() > 0.1)

answer = fast(x + pattern)
answer_shuffled = fast(x[:, shuffled] + pattern)[:, back]
print("attention does not notice:", torch.allclose(answer, answer_shuffled, atol=1e-5))
```

**Expected output:**

```text
all places differ: True
attention does not notice: False
```

## 4. The transformer block

**The idea.** One round of the puzzle game has two parts:

1. **Ask**: attention. The tokens exchange information.
2. **Think**: a small network with two layers. Each token works alone on what it has heard.

Both parts *add* their result to the token. So a block only makes changes, and the original information stays. This is called a **residual connection**.

**Time and label.** In chapter 03, we added the condition to every pixel. Here we go one step further. From the condition, the block calculates three numbers for each of its two parts:

- **scale** and **shift** change the input: `x * (1 + scale) + shift`,
- a **gate** decides how much of the result is added.

**By hand.** A token holds the number 3. The scale is 0.5, the shift is 1, and the gate is 0.1. The part gets 3 × 1.5 + 1 = 5.5. Let us say its answer is 20. Then the new token is 3 + 0.1 × 20 = 5.

At the start of the training, scale, shift, and gate are all 0. So 3 + 0 × 20 = 3: **the block does nothing at all**. That sounds useless, but it is a very good start. The training can then turn on each block carefully, and even a deep model stays calm. This design is called **adaptive layer norm (adaLN)**, and the start at zero is the "Zero" in its full name, adaLN-Zero.

```python
class Block(nn.Module):
    """Ask, then think. The condition sets scale, shift, and gate of both parts."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)  # brings numbers to normal size
        self.ask = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.adapt = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.adapt[1].weight)  # start as "do nothing"
        nn.init.zeros_(self.adapt[1].bias)

    def forward(self, x, condition, turn=None, mask=None):
        """`x` is [.., N, D], and `condition` is [.., 1, D] or [.., N, D]."""
        scale_1, shift_1, gate_1, scale_2, shift_2, gate_2 = self.adapt(condition).chunk(6, dim=-1)
        x = x + gate_1 * self.ask(self.norm(x) * (1 + scale_1) + shift_1, turn, mask)
        return x + gate_2 * self.think(self.norm(x) * (1 + scale_2) + shift_2)
```

**The test.** A new block must return its input without any change.

```python
block = Block(32, heads=4)
condition = torch.randn(2, 1, 32)
print("a new block does nothing:", torch.equal(block(x, condition), x))
```

**Expected output:** `a new block does nothing: True`

## 5. The whole model

A flow matching model made of these blocks is called a **diffusion transformer (DiT)**. The way through it is short:

1. Cut the noisy picture into patches, and turn each one into a token.
2. Add the places.
3. Go through all blocks.
4. Turn each token back into a patch, and put the picture together.

It has the same inputs and outputs as the U-Net. So everything from chapter 03 works with it: `label_loss`, `generate`, and `guided`.

**One small line matters a lot.** The numbers of the labels start very small (`std=0.02`). PyTorch would start them about 50 times larger. Then the first training steps throw the gates wide open, and the blocks drown the picture. We saw this while we wrote the course. With large numbers, a model had learned almost nothing at a moment when the same model with small numbers already knew its examples by heart.

```python
class DiT(nn.Module):
    """A diffusion transformer that predicts the velocity of pictures [B, C, H, W]."""

    def __init__(self, width=128, depth=4, heads=4, patch=4, size=32, labels=12, positions=True,
                 channels=3):  # fmt: skip
        super().__init__()
        self.patch, self.labels = patch, labels  # the number `labels` means "no label"
        self.enter = nn.Linear(channels * patch**2, width)
        pattern = places(size // patch, size // patch, width) * positions
        self.places = nn.Parameter(pattern)  # training may improve the patterns
        self.clock = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.name = nn.Embedding(labels + 1, width)
        nn.init.normal_(self.name.weight, std=0.02)  # small, so the gates open slowly
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, channels * patch**2)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.places.requires_grad_(positions)

    def describe(self, t, label=None):
        """The condition: the flow time and the label, as one list of numbers."""
        if label is None:
            label = torch.full_like(t, self.labels, dtype=torch.long)
        return self.clock(waves(t)) + self.name(label)

    def forward(self, x_t, t, label=None):
        condition = self.describe(t, label)[:, None]  # one for all tokens
        x = self.enter(to_patches(x_t, self.patch)) + self.places
        for block in self.blocks:
            x = block(x, condition)
        return from_patches(self.leave(self.norm(x)), self.patch, *x_t.shape[-2:])
```

**The test.** The answer has the shape of a picture. And because we start the last layer at zero, a new model answers 0 everywhere. How large is it, next to the U-Net of chapter 03?

```python
from flowworld.models.conv_net import ConvNet

torch.manual_seed(0)
model = DiT()
x_t, t = torch.randn(2, 3, 32, 32), torch.rand(2)
print("shape:", list(model(x_t, t).shape), "| all zero:", not model(x_t, t).any())
for name, network in (("DiT", model), ("U-Net", ConvNet(width=32))):
    print(f"{name}: {sum(p.numel() for p in network.parameters()) / 1e6:.1f} million numbers")
```

**Expected output:**

```text
shape: [2, 3, 32, 32] | all zero: True
DiT: 1.2 million numbers
U-Net: 0.9 million numbers
```

## 6. Does it learn?

A transformer needs more training than a U-Net. It must first find out by itself what a neighbor is. One minute on a processor is not enough for good new pictures.

But we can do our favorite test: **learn a few pictures by heart.** We take only 4 pictures and train on them again and again. If the model works, it must be able to draw these 4 from noise.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import euler_step, generate, heun_step
from flowworld.world.batches import LABELS, grid, picture_batch, save_gif, to_frames
from flowworld.world.scores import score_pictures
```

To check the result, `known` finds for each new picture the closest of the 4 examples. If nearly all numbers agree, the picture counts as learned.

```python
torch.manual_seed(1)
examples = picture_batch(4)[0]
noise = torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def learn_by_heart(model, steps=900):
    """Train on the 4 examples only, and draw 16 pictures from noise."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 50, 5 * (1 - step / steps))
        loss = flow_loss(model, examples[torch.randint(4, (24,))], "logit-normal")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return generate(model, noise, steps=20)


def known(drawn, limit=0.05):
    """Share of pictures that look like one of the examples."""
    difference = (drawn[:, None] - examples[None]).square().mean(dim=(2, 3, 4))
    return (difference.amin(dim=1) < limit).float().mean().item()


torch.manual_seed(0)
drawn = learn_by_heart(DiT(width=128, depth=2))
print(f"learned by heart: {known(drawn):.1f}")
```

**Expected output:** `learned by heart: 1.0`

The model can draw all of them. Here they are, next to the examples.

```python
def show(*rows):
    """Draw rows of pictures below each other."""
    pictures = grid(to_frames(torch.cat(rows)), columns=4)
    plt.figure(figsize=(5, 5 * pictures.shape[0] / pictures.shape[1]))
    plt.imshow(pictures)
    plt.axis("off")
    plt.tight_layout()


show(examples, drawn[:8])
plt.show()
```

**Expected output:**

![Three rows of four pictures. The first row shows the examples. The other rows show pictures made by the model. Each one is a copy of one of the examples, in another order](media/by_heart.png)

A model that knows 4 pictures by heart is not useful. But now we know that every part works, and that a longer training is worth its time.

## 7. The real run

The run is nearly the same as in chapter 03. Open **What changed** below the code to see the difference: one other model, and one more measurement.

```python
from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train on pictures, save samples, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch04", device=device, resume=resume, data="practice-world-1")
    settings = config.model
    model = DiT(settings.width, settings.depth, settings.heads, settings.patch).to(device)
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
    scores["simple_attention_time"] = simple_attention_time(settings, device)
    save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")
```

<details>
<summary>What changed</summary>

**What changed** compared with `run_chapter` in chapter 03:

```diff
     config, device, resume = parse_command(argv)
-    run = Run(config, "ch03", device=device, resume=resume, data="practice-world-1")
-    model = ConvNet(config.model.width).to(device)
+    run = Run(config, "ch04", device=device, resume=resume, data="practice-world-1")
+    settings = config.model
+    model = DiT(settings.width, settings.depth, settings.heads, settings.patch).to(device)
     wishes = torch.arange(240, device=device) % len(LABELS)
         ]
+    scores["simple_attention_time"] = simple_attention_time(settings, device)
     save_movie(run.samples / "movie.gif", model, wishes[:12], noise[:12])
```

</details>

Three helpers are missing: the comparisons, the movie from chapter 03, and the stopwatch for our simple attention.

```python
from flowworld.core.estimate import seconds_per_step

COMPARE = {"euler_19": {"steps": 19, "step": euler_step}, "guidance_2": {"guidance": 2.0}}


def simple_attention_time(settings, device):
    """How many times longer our simple attention takes than PyTorch's version."""
    tokens = torch.randn(64, 256, settings.width, device=device)
    seconds = []
    for simple in (True, False):
        layer = Attention(settings.width, settings.heads, simple).to(device)
        seconds.append(seconds_per_step(lambda layer=layer: layer(tokens).sum().item()))
    return seconds[0] / seconds[1]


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
uv run python chapters/ch04_transformer/summary.py --config chapters/ch04_transformer/configs/smoke.toml
```

The quick run trains for only a few steps. So its pictures still show colored noise. That is normal. This run only shows that everything works.

Then use `laptop.toml`. Both chapters use the same pictures and the same score, so we can compare the two networks. The table shows the lowest and highest of 3 seeds:

| Network | Minutes | Right object |
|---|---|---|
| U-Net (chapter 03) | not yet measured | not yet measured |
| Transformer (this chapter) | not yet measured | not yet measured |

For small pictures, the U-Net has an advantage: it knows from the start what neighbors are. So why do we change? A token can be anything: a piece of a picture, a moment in a video, a word, or a sound. A transformer can put them all into one list. We need exactly that in the next chapters.

## Break it on purpose

In section 3, you saw that attention does not know the order. In a real project, it is easy to forget the line that adds the places. Nothing crashes, and all shapes are right.

**Predict first.** We learn the 4 pictures by heart again, but without the places. What will the pictures look like?

```python
torch.manual_seed(0)
lost = learn_by_heart(DiT(width=128, depth=2, positions=False))
print(f"learned by heart: {known(lost):.1f}")
show(drawn[:4], lost[:8])
plt.show()
```

**Expected output:**

```text
learned by heart: 0.0
```

![Three rows of four pictures. The first row shows clean objects. In the other rows, small colored squares are scattered all over the black background, and no object can be seen](media/no_places.png)

**Look at the lower rows.** The colors are right, and even the pieces look like pieces of an object. But they lie in the wrong places. The model is like a person with a bag of puzzle pieces and no idea where they go.

**How to detect it:** the loss is higher than before, but you only notice that if you have something to compare it with. The clear signs are the scattered pieces and the failed test with 4 examples.

**How to fix it:** add the places once, right after the patches become tokens. Then test it: shuffle the tokens, and check that the answer changes.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Pieces scattered over the picture | The places are missing | Add them, and test with shuffled tokens |
| Lines between the patches | The training was too short | Train longer. The tokens must learn to agree at their edges |
| Everything stays gray noise | The model still answers 0, so nothing was learned | Check that the learning rate is not 0, and that all parts are given to the optimizer |
| The pieces are turned or mirrored | `from_patches` does not reverse `to_patches` | Test the way there and back with the numbers 0 to 15 |
| Out of memory | The number of fits grows with the square of the tokens | Use larger patches or a smaller batch |

## In real models

The original DiT is open. Its file [models.py](https://github.com/facebookresearch/DiT/blob/main/models.py) contains the class `DiTBlock`.

- **The same:** patches become tokens, waves say where they belong, and each block gets scale, shift, and gate from time and label. All of them start at zero.
- **Different:** it is much larger, with up to 28 blocks. It works on compressed pictures, and it learns to predict the noise instead of the velocity.

## Scale-up path

- **10 times larger:** more blocks and wider tokens. The code stays the same. The number of tokens becomes the main cost, because every token looks at every other one.
- **100 times larger:** many of these models use lower-precision numbers and special attention programs. Chapter 08 covers them.

## Recap

- A picture becomes a list of tokens, one for each patch, and nothing is lost.
- In attention, each token compares its query with all keys and averages the values that fit.
- Attention does not know the order, so each token needs a pattern for its place.
- A block asks, thinks, and adds its result, and it starts as "do nothing".
- The transformer has the same inputs and outputs as the U-Net, so the rest of our code stays the same.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** A picture has 16 × 16 pixels, and a patch has 4 × 4 pixels. How many tokens are there?

- A. 4
- B. 16
- C. 64

<details>
<summary>Show the answer</summary>

**B.** There are 16 / 4 = 4 patches in each row, and 4 rows. 4 × 4 = 16.

</details>

**Question 2.** What does a token compare to decide whom it listens to?

- A. Its query with the keys of all tokens
- B. Its value with the values of all tokens
- C. Its place with the places of all tokens

<details>
<summary>Show the answer</summary>

**A.** The query says what a token looks for, and a key says what a token has. The values are what is then averaged.

</details>

**Question 3.** Your samples show right colors, but small pieces are scattered over the whole picture. What is missing?

- A. The label
- B. The places of the tokens
- C. More training steps

<details>
<summary>Show the answer</summary>

**B.** Without places, attention sees a bag of pieces. It knows which pieces belong to the picture, but not where they go.

</details>

**Question 4.** Why does each block start as "do nothing"?

- A. To save memory
- B. Because the learning rate is 0 at the start
- C. So that a deep model stays calm, and the training turns on each block carefully

<details>
<summary>Show the answer</summary>

**C.** The gates are 0 at the start, so each token passes through unchanged. The training then opens the gates little by little.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): the original paper and its successors.
- [Foundations](../../docs/resources.md#4-foundations): more ways to understand attention.
- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): how others make attention fast.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
