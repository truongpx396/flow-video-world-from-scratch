"""Generated from chapters/ch08_faster/main.py. Edit that file instead.

Run: python chapters/ch08_faster/summary.py --config chapters/ch08_faster/configs/smoke.toml
"""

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


def lower_precision(device, name="auto"):
    """Calculate with fewer bits inside a `with` block. The weights keep all their bits."""
    kind = pick_precision(name, device)
    return torch.autocast(device.type, dtype=kind, enabled=kind != torch.float32)


def compiled(model, *example):
    """A faster version of the model, or the same model and the reason why it did not work."""
    try:
        fast = torch.compile(model)
        fast(*example).mean().backward()
        model.zero_grad()
        return fast, ""
    except Exception as error:  # each device has its own reasons
        return model, f"{type(error).__name__}: {str(error).splitlines()[0][:80]}"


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


if __name__ == "__main__":
    raise SystemExit(main())
