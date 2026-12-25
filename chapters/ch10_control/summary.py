"""Generated from chapters/ch10_control/main.py. Edit that file instead.

Run: python chapters/ch10_control/summary.py --config chapters/ch10_control/configs/smoke.toml
"""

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


if __name__ == "__main__":
    raise SystemExit(main())
