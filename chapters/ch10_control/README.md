<!-- Generated from main.py. Edit that file instead. -->

# Chapter 10: Tell the model what to show

**In one sentence:** We teach the video model to follow a sentence, and to continue from a picture that we give it.

**Everyday analogy:** You order a cake. You can describe it, or show a photo and say "go on from here". A good baker listens to both, and does not only bake their favorite cake.

## What you will make

![Diagram: a prompt goes through a word table and a text reader. A starting picture replaces the first frame. Both enter the video model, which makes a clip](media/overview.png)

This is **milestone 2** of the course: a video model that does what you ask for.

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | turn words into numbers, feed them into a model in three ways, start from a picture, and use guidance with prompts |
| **You need** | the video model (chapter 05), the scores (chapter 06), and the tools for faster training (chapter 08) |
| **You do not need** | a large language model. Our own text reader is tiny |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | your model that follows prompts, overnight | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch10_control/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** We turn words into numbers (1) and let a small network read them (2). Then we compare three ways to tell the model about them (3). We add a starting picture (4), and train with both (5). At the end comes the long run (6).

## 1. From words to numbers

**The idea.** A sentence that tells the model what to show is called a **prompt**. Networks calculate with numbers, so each word gets a number from a list. This list is our **word table**.

**By hand.** Our table starts like this: 0 = (nothing), 1 = (start), 2 = a, 3 = and, 4 = slow, 5 = fast, 6 = red. Then "a red" with 5 places becomes:

| (start) | a | red | (nothing) | (nothing) |
|---|---|---|---|---|
| 1 | 2 | 6 | 0 | 0 |

All prompts in a batch need the same length, so we fill up with 0. An empty prompt is only (start), and then nothing.

```python
import torch
from torch import nn

from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES

WORDS = ["(nothing)", "(start)", "a", "and", "slow", "fast", *COLORS, *SHAPES]


def read_words(prompts, length=12, device="cpu"):
    """Turn prompts into numbers [B, length]. Words that we do not know are an error."""
    rows = []
    for prompt in prompts:
        words = prompt.lower().replace(",", " ").split()
        unknown = [word for word in words if word not in WORDS[2:]]
        if unknown:
            raise ValueError(f"I do not know: {', '.join(unknown)}. I know: {', '.join(WORDS[2:])}")
        if len(words) >= length:
            raise ValueError(f"the prompt has {len(words)} words, but only {length - 1} fit")
        rows.append([1, *map(WORDS.index, words)] + [0] * (length - 1 - len(words)))
    return torch.tensor(rows, device=device)
```

Here are all our words, and two prompts as numbers.

```python
print(WORDS[2:])
print(read_words(["a red ball, fast", ""], length=8))
```

**Expected output:**

```text
['a', 'and', 'slow', 'fast', 'red', 'blue', 'yellow', 'white', 'ball', 'square', 'triangle']
tensor([[ 1,  2,  6, 10,  5,  0,  0,  0],
        [ 1,  0,  0,  0,  0,  0,  0,  0]])
```

Large models know every language. They cannot have one number for each word, so they cut rare words into pieces. Such a table of pieces belongs to a **tokenizer**. The idea stays the same.

## 2. Read the whole sentence

**The idea.** Is a list of words enough? Compare these prompts:

- a **red** ball and a **blue** square
- a **blue** ball and a **red** square

They have exactly the same words. Only the order tells us which color belongs to which shape. So words must look at each other and at their places. You know a network that can do this: a transformer.

Our **text reader** gives each word a list of numbers, adds a pattern for its place, and uses two transformer blocks. We have built such blocks ourselves in chapter 04, so here we use the ones from PyTorch.

```python
class TextReader(nn.Module):
    """Reads prompts [B, L] as a whole, and returns tokens [B, L, D]."""

    def __init__(self, width, heads=4, depth=2, length=12):
        super().__init__()
        self.table = nn.Embedding(len(WORDS), width)
        self.places = nn.Parameter(0.02 * torch.randn(length, width))
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(depth)
        ])  # fmt: skip
        self.norm = nn.LayerNorm(width)

    def forward(self, words):
        return self.norm(self.blocks(self.table(words) + self.places[: words.shape[1]]))
```

**The test.** We change the order of the two colors. A simple average of the word lists cannot see the difference, but our reader can.

```python
torch.manual_seed(0)
reader = TextReader(width=32)
pair = read_words(["a red ball and a blue square", "a blue ball and a red square"])
first, second = reader.table(pair).mean(1)
print("a simple average is equal:", torch.allclose(first, second, atol=1e-6))
first, second = reader(pair).mean(1)
print("the text reader is equal:", torch.allclose(first, second, atol=1e-3))
```

**Expected output:**

```text
a simple average is equal: True
the text reader is equal: False
```

## 3. Three ways to tell the model

Now we have one list of numbers for each word. How do they get into the video model? There are three main ways:

| Way | How it works | Good for | Weak point |
|---|---|---|---|
| **Add** to the flow time | All words become one list. It sets scale, shift, and gate of each block | one fact for the whole clip, such as a label or a style | details get mixed up |
| **Cross-attention** | Each video token asks the words: "what about me?" | longer texts | one more layer in each block |
| **In the row** | The words sit in the row with the video tokens, and all look at each other | texts and pictures that matter equally | longer rows cost more time |

In **cross-attention**, the queries come from the video, but the keys and values come from the words. The rest is the attention that you know.

**By hand.** The prompt says "a red ball and a blue square". A video token in the left half shows a round edge. Its query fits the key of "ball" with a share of 0.8, and all other words together with 0.2. The word "ball" has already looked at "red" in the text reader. So the token learns: here, I should be red.

The same three ways work for everything else, such as the buttons of a player or the path of a camera. Chapter 12 uses them for buttons.

```python
import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.attention import fast_attention
from flowworld.models.text import TextReader, read_words
from flowworld.models.video_dit import VideoDiT


class Listen(nn.Module):
    """Cross-attention: video tokens [B, T, N, D] ask the words [B, L, D]."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.ask, self.offer = nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)  # start as "do nothing", like all our blocks
        nn.init.zeros_(self.out.bias)

    def forward(self, x, words):
        query = self.split(self.ask(self.norm(x.flatten(1, 2))))
        key, value = map(self.split, self.offer(words).chunk(2, dim=-1))
        answer = fast_attention(query, key, value)
        return self.out(answer.transpose(1, 2).flatten(-2)).view_as(x)

    def split(self, x):
        """[B, N, D] becomes [B, heads, N, D / heads]."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
```

The video model of chapter 05 has two places where we can add something: `describe`, which makes the condition, and `one_block`. So the new model only changes these two.

There is one more trick, `first_guess`. Most of our pixels are black, which is -1 for the model. In our first trials, the model spent hundreds of steps on learning only this. Now its first answer is "all black", and it can start with the interesting part.

```python
class PromptDiT(VideoDiT):
    """The video model of chapter 05, which also reads a prompt."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, way="cross",
                 channels=3, first_guess=-1.0):  # fmt: skip
        super().__init__(width, depth, heads, patch, frames, size, channels=channels)
        self.way, self.text = way, TextReader(width, heads)
        if way == "cross":
            self.listen = nn.ModuleList(Listen(width, heads) for _ in range(depth))
        if way == "add":
            self.join = nn.Linear(width, width)
        nn.init.constant_(self.leave.bias, first_guess)  # black pixels. Use 0 for latents

    def forward(self, x_t, t, words=None):
        if words is None:
            words = read_words([""] * len(x_t), device=x_t.device)
        self.heard = self.text(words)  # [B, L, D]
        return super().forward(x_t, t)

    def describe(self, t, label=None):
        condition = super().describe(t)
        if self.way == "add":
            condition = condition + self.join(self.heard.mean(1, keepdim=True))
        return condition

    def one_block(self, number, block, x, condition):
        if self.way == "row" and number % 2 == 0:
            return self.block_with_words(block, x, condition)
        x = super().one_block(number, block, x, condition)
        return x + self.listen[number](x, self.heard) if self.way == "cross" else x

    def block_with_words(self, block, x, condition):
        """Each frame gets the words at the end of its row. Only video tokens have positions."""
        patches = x.shape[2]
        words = self.heard[:, None].expand(-1, x.shape[1], -1, -1)

        def turn(q):
            return torch.cat([self.turn_space(q[..., :patches, :]), q[..., patches:, :]], dim=-2)

        return block(torch.cat([x, words], dim=2), condition[:, :, None], turn)[:, :, :patches]
```

**The test.** In all three ways, another prompt must change the answer, and an empty prompt must work. A new model does nothing with the words, because its last layers start at 0. So we fill these layers with small random numbers first.

```python
for way in ("add", "cross", "row"):
    torch.manual_seed(0)
    model = PromptDiT(width=48, depth=2, heads=4, frames=4, way=way)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    x, t = torch.randn(1, 4, 3, 32, 32), torch.tensor([0.5])
    with torch.no_grad():
        ball, square, nothing = (
            model(x, t, read_words([p])) for p in ("a red ball", "a blue square", "")
        )
        print(f"{way}: listens: {not torch.allclose(ball, square)},",
              f"empty prompt works: {torch.equal(nothing, model(x, t))}")  # fmt: skip
```

**Expected output:**

```text
add: listens: True, empty prompt works: True
cross: listens: True, empty prompt works: True
row: listens: True, empty prompt works: True
```

We use cross-attention from here on. Exercise 2 compares all three.

## 4. Start from a picture

**The idea.** Sometimes you already have a picture, and want to see what happens next. In chapter 05, we gave each frame its own flow time. All frames had the same value, but that is not a must. So we can say:

- frame 0 has the flow time 1: "this frame is finished",
- all other frames start at 0: "these are still noise".

The attention over time does the rest. The other frames look at the finished frame, and learn to continue it.

**By hand.** A clip has 4 frames, and we are at the flow time 0.3:

| Frame | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Normal | 0.3 | 0.3 | 0.3 | 0.3 |
| With a starting picture | **1** | 0.3 | 0.3 | 0.3 |

In training, we do this with a random part of the clips. The loss leaves out the finished frames, because there is nothing to learn from them.

```python
def prompt_loss(model, clips, words, drop=0.1, picture=0.3, times="logit-normal"):
    """The flow matching loss. Some prompts are dropped, and some first frames are finished."""
    count, frames = clips.shape[:2]
    here, chance = clips.device, torch.rand(2, len(clips), device=clips.device)
    nothing = read_words([""], words.shape[1], here)
    words = torch.where((chance[0] < drop)[:, None], nothing, words)

    t = pick_times(count, times, here)
    x_t, velocity = mix(clips, torch.randn_like(clips), t)
    finished = (chance[1] < picture)[:, None] & (torch.arange(frames, device=here) == 0)
    x_t = torch.where(finished[..., None, None, None], clips, x_t)
    t = torch.where(finished, 1.0, t[:, None])  # [B, T]: each frame has its own flow time

    miss = (model(x_t, t, words) - velocity).square().mean((2, 3, 4))
    return (miss * ~finished).sum() / (~finished).sum()
```

## 5. Drop some prompts, or guidance breaks

You know guidance from chapter 03. We ask the model twice, with and without a prompt, and go further in the direction that the prompt adds:

`answer = without + guidance * (with - without)`

For this, the model must know what to do **without** a prompt. So during training, we replace one prompt out of ten with an empty one. This is **prompt dropping**. It looks like a small detail, but you will soon see what happens if we forget it.

```python
def make_clips(model, noise, words=None, guidance=1.0, steps=10, picture=None):
    """New clips [B, T, C, H, W] that follow the prompts, and start with `picture` if given."""
    if picture is not None:
        noise = torch.cat([picture[:, None], noise[:, 1:]], dim=1)

    def velocity(x_t, t):
        t = t[:, None].repeat(1, x_t.shape[1])
        if picture is not None:
            t[:, 0] = 1  # the first frame is finished
        answer = model(x_t, t, words)
        if guidance != 1:
            without = model(x_t, t)
            answer = without + guidance * (answer - without)
        if picture is not None:
            answer[:, 0] = 0  # so it must not move
        return answer

    return generate(velocity, noise, steps)
```

**The test.** A small model learns two clips by heart, one with a red triangle and one with a blue one. We give no prompt at all. Only the starting picture tells which clip we want. The first frame must stay exactly as it is, and the model must continue the right clip.

```python
import matplotlib.pyplot as plt
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.batches import to_frames, to_model
from flowworld.world.clip import make_clip


def learn_by_heart(model, clips, words, steps, **options):
    """Learn a few clips by heart."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    again = 16 // len(clips)
    clips, words = clips.repeat(again, 1, 1, 1, 1), words.repeat(again, 1)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        loss = prompt_loss(model, clips, words, **options)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


world = WorldSettings(frames=6)
two = to_model(np.stack([make_clip(seed, [], world).frames for seed in (3, 8)]))
torch.manual_seed(0)
model = PromptDiT(width=96, depth=2, heads=4, frames=6)
learn_by_heart(model, two, read_words(["", ""]), steps=700, picture=0.8)
made = make_clips(model, torch.randn(2, 6, 3, 32, 32), picture=two[:, 0])
print("the first frame is kept:", torch.equal(made[:, 0], two[:, 0]))
miss = (made[:, None] - two[None]).square().mean((2, 3, 4, 5))  # each new clip with both
print("continues the right clip:", miss.argmin(1).tolist() == [0, 1])

figure, axes = plt.subplots(2, 1, figsize=(7, 2.5))
for axis, clip in zip(axes, to_frames(made), strict=True):
    axis.imshow(np.concatenate(list(clip), axis=1))
    axis.axis("off")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
the first frame is kept: True
continues the right clip: True
```

![Two rows with 6 frames each. Each row starts with a given picture, and the object goes on moving from there](media/continue.png)

## 6. The real run

The model sees rooms with two or three objects that bounce off each other. Their captions name each object and the speed. We use what we learned in chapter 08: Muon, and an average of the weights.

```python
import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.core.run import Run, guarded, parse_command
from flowworld.models.conditioning import PromptDiT, make_clips, prompt_loss
from flowworld.models.text import read_words
from flowworld.train.loop import announce
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import caption_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_prompts


def make_optimizer(model, settings):
    """AdamW, or Muon for the matrices inside the blocks."""
    if settings.optimizer == "muon+adamw":
        return MuonAdamW(model, lr=settings.lr)
    return torch.optim.AdamW(model.parameters(), lr=settings.lr)
```

The training loop saves the model and its average together. So a stopped run can continue exactly.

```python
def train(run, model, show):
    """Train with prompts and starting pictures. Returns the average of the weights."""
    settings, average = run.config.train, WeightAverage(model)
    both = torch.nn.ModuleDict({"model": model, "average": average.model})  # saved together
    optimizer = make_optimizer(model, settings)

    def make_loss():
        clips, prompts = caption_batch(settings.batch, run.config.world, run.device)
        words = read_words(prompts, device=run.device)
        return prompt_loss(model, clips, words, times=run.config.flow.time_sampling)

    announce(run, make_loss)
    for step in run.steps(both, optimizer):
        average.count = step
        for group in optimizer.param_groups:
            group["lr"] = settings.lr * min(1, (step + 1) / 200, 5 * (1 - step / settings.steps))
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if step % 100 == 0:
            run.log(step, loss=loss.item())
        if run.sample_due():
            show(step, loss.item(), average.model)
    return average.model
```

**How do we know that it listens?** A nice clip is not enough. So we score each new clip against its prompt. Then we score the same clips against the prompts of **other** clips. If both scores are equal, the model ignores us.

```python
class Exam:
    """The same prompts, starting pictures, and noise for every check."""

    def __init__(self, config, device, count=64):
        self.config, self.device, world = config, device, config.world
        real = [make_clip(seed, world.features, world) for seed in range(count)]  # not in training
        self.prompts = [clip.caption for clip in real]
        self.pictures = to_model(np.stack([clip.frames[0] for clip in real]), device)
        shape = (count, world.frames, 3, world.size, world.size)
        generator = torch.Generator().manual_seed(0)
        self.noise = torch.randn(shape, generator=generator).to(device)

    def draw(self, model, count=64, pictures=False, guidance=None):
        """New clips for the first prompts."""
        words, flow = read_words(self.prompts[:count], device=self.device), self.config.flow
        start = self.pictures[:count] if pictures else None
        strength = flow.guidance if guidance is None else guidance
        made = make_clips(model, self.noise[:count], words, strength, flow.steps, start)
        return to_frames(made)


def grade(exam, model):
    """All scores of a finished model, and its clips."""
    clips, prompts = exam.draw(model), exam.prompts
    scores = score_prompts(clips, prompts)
    others = prompts[1:] + prompts[:1]
    scores["prompt_of_another_clip"] = score_prompts(clips, others)["prompt"]
    plain = exam.draw(model, guidance=1.0)
    scores["prompt_without_guidance"] = score_prompts(plain, prompts)["prompt"]
    started = exam.draw(model, pictures=True)
    scores["prompt_with_picture"] = score_prompts(started, prompts)["prompt"]
    return scores, clips, started
```

`run_chapter` trains, shows examples from time to time, and grades the model at the end.

```python
def run_chapter(argv):
    """Train a video model that follows prompts and starting pictures, and score it."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch10", device=device, resume=resume, data="practice-world-1")
    size, world = config.model, config.world
    model = PromptDiT(
        size.width, size.depth, size.heads, size.patch, world.frames, world.size
    ).to(device)  # fmt: skip
    exam = Exam(config, device)

    def show(step, loss, model):
        clips = exam.draw(model, count=12)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips, columns=4), world.fps)
        scores = score_prompts(clips, exam.prompts[:12])
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    model = train(run, model, show)
    scores, clips, started = grade(exam, model)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    save_gif(run.samples / "from_pictures.gif", grid(started[:12], columns=4), world.fps)
    (run.samples / "prompts.txt").write_text("\n".join(exam.prompts[:12]) + "\n")
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch10_control/summary.py --config chapters/ch10_control/configs/smoke.toml
```

The quick run trains for only a few steps. So its movie still shows colored noise. That is normal. This run only shows that everything works.

Then start the long run with `laptop.toml` in the evening. In the morning, open `movie.gif` next to `prompts.txt`.

On the reference laptop, the `prompt` score was not yet measured. Scored against the prompts of other clips, it was only not yet measured. So the model really listens.

**Can we understand more words?** Our reader knows only our own few words. "A crimson ball" is an error. Large video models use a text reader that was trained on huge amounts of text. The script [open_text_reader.py](bonus/open_text_reader.py) loads a small one, T5. It reads any English sentence, and cuts "crimson" into three pieces. It also shows a trap. If we average its answers, "a blue square" is closer to "a red ball" than "a crimson sphere" is. An average mostly counts equal words. That is one more reason why the video tokens ask each word themselves.

**A step beyond our small world.** The script [real_game.py](bonus/real_game.py) trains the same model on recordings of the game CoinRun. It gets the first frame of a real recording and continues it. The [data card](../../data/cards/coinrun.md) explains how to get the recordings. There, the background moves, and the picture has many colors. You will see quickly where our small model reaches its limits.

## Break it on purpose

We forget one line: the prompts are never dropped. To see it quickly, two small models learn four pictures and their prompts by heart. Then we ask with a high guidance of 5.

**Predict first.** Without guidance, both models work well. What will guidance do to the model that has never seen an empty prompt?

```python
from flowworld.world.scores import score_prompts

shown = [make_clip(seed, [], WorldSettings(frames=1)) for seed in (0, 3, 8, 11)]
pictures = to_model(np.stack([clip.frames for clip in shown]))
prompts = [clip.caption.split(",")[0] for clip in shown]  # a picture has no speed
words, rows = read_words(prompts), []
for drop in (0.2, 0.0):
    torch.manual_seed(0)
    model = PromptDiT(width=96, depth=2, heads=4, frames=1)
    learn_by_heart(model, pictures, words, steps=400, drop=drop, picture=0)
    noise = torch.randn(16, 1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    made = [to_frames(make_clips(model, noise, words.repeat(4, 1), g)) for g in (1, 5)]
    plain, strong = (score_prompts(clips, prompts * 4)["prompt"] for clips in made)
    print(f"dropped {drop:.0%}: good without guidance: {plain > 0.6},",
          f"still good with guidance: {strong > 0.85 * plain}")  # fmt: skip
    rows += [np.concatenate([p, np.full((32, 8, 3), 255), q], axis=1) for p, q in [
        (np.concatenate(list(clips[:4, 0]), axis=1) for clips in made)]]  # fmt: skip

figure, axes = plt.subplots(2, 1, figsize=(8, 2.6))
for axis, row, name in zip(axes, rows, ("20% dropped", "never dropped"), strict=True):
    axis.imshow(row.astype(np.uint8))
    axis.set(xticks=[], yticks=[], ylabel=name)
axes[0].set_title("without guidance                                        guidance 5")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
dropped 20%: good without guidance: True, still good with guidance: True
dropped 0%: good without guidance: True, still good with guidance: False
```

![Two rows with four pictures on the left and four on the right. All pictures on the left are fine. On the right, the lower row has bleached colors and a dirty background](media/never_dropped.png)

**Look at the right side of the lower row.** The colors are bleached, the black background is dirty, and even shapes can change. Without a prompt, this model gives a random answer, because it never practiced that. Guidance then pushes hard in a random direction.

The loss gives no warning. It is even a little lower, because the task without empty prompts is easier.

**How to detect it:** make clips with an empty prompt. A healthy model shows normal clips with random objects. This one shows garbage.

**How to fix it:** drop about one prompt out of ten during training.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Guidance makes the clips worse | The model never saw empty prompts | Drop 10% of the prompts |
| Nice clips, but they ignore the prompt | The captions are wrong, or the words never reach the model | Score the clips against other prompts, too. Check the captions with chapter 09 |
| Right objects with swapped colors | The model mixes up the words | Train longer, or use cross-attention instead of "add" |
| Colors are too bright | The guidance is too high | Try values between 1.5 and 4 |
| The clip jumps after the starting picture | The first frame was not marked as finished | Give it the flow time 1, and keep it fixed |

## In real models

Look again at [model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py) of Wan 2.2, at the class `WanCrossAttention`.

- **The same:** the video tokens ask, and the words answer. The words are filled up to a fixed length, and each block listens to them after it has looked at the other video tokens.
- **Different:** the text reader is a large network that was trained before and is never changed. There is room for 512 pieces of words. Most versions get a starting picture as extra channels, next to the noise. The smallest one, with 5 billion weights, does it our way: the first frame is finished and has its own flow time.

## Scale-up path

- **10 times larger:** use a trained text reader, and save its answers to disk, just like latents. It needs more memory than our whole video model.
- **100 times larger:** good captions matter more than the model. Teams spend a large part of their work on long captions that describe the camera and the light, too.

## Recap

- Words become numbers, and a small transformer reads the sentence as a whole, because the order matters.
- There are three ways to feed them in: add to the flow time, cross-attention, and in the row.
- A starting picture is a frame whose flow time is already 1.
- Drop some prompts in training, or guidance has nothing to compare with.
- Score clips also against the wrong prompts, to prove that the model listens.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Why is the average of the word lists not enough for "a red ball and a blue square"?

- A. The average is too slow to calculate
- B. It is the same if the two colors are swapped
- C. Averages work only for pictures

<details>
<summary>Show the answer</summary>

**B.** The words are the same, only their order differs. An average cannot see the order.

</details>

**Question 2.** In cross-attention, who asks and who answers?

- A. The video tokens ask, and the words answer
- B. The words ask, and the video tokens answer
- C. The words ask each other

<details>
<summary>Show the answer</summary>

**A.** The queries come from the video tokens. The keys and values come from the words.

</details>

**Question 3.** How do we tell the model that frame 0 is a finished starting picture?

- A. We write it in the prompt
- B. We make frame 0 brighter
- C. We give frame 0 the flow time 1 and keep it fixed

<details>
<summary>Show the answer</summary>

**C.** Flow time 1 means "this is data". The attention over time lets the other frames look at it.

</details>

**Question 4.** Your clips score 0.9 for their own prompts, and also 0.9 for the prompts of other clips. What does this mean?

- A. The model is excellent
- B. The model ignores the prompts, or the score does not look at them
- C. The guidance is too high

<details>
<summary>Show the answer</summary>

**B.** A model that listens must score much lower for the wrong prompts.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Video](../../docs/resources.md#7-video-vaes-3d-tokens-and-full-models): full models that follow long prompts.
- [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): the ways to feed in a condition, compared.
- [Data](../../docs/resources.md#12-data): datasets with captions.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
