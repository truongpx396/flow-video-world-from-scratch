"""What the stages of the capstone do. The methods come from the chapters."""

import copy
from dataclasses import asdict, replace

import numpy as np
import torch

from flowworld.capstone.stages import Job, Work, digest
from flowworld.capstone.tiers import TRAINED, Tier
from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.device import MemoryMeter
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run
from flowworld.flow.paths import mix, pick_times
from flowworld.models.actions import led_by
from flowworld.models.frame_autoencoder import FrameAutoencoder, train_autoencoder
from flowworld.models.memory import KeyFrames
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.world_with_sound import (
    LoudWorld,
    WorldWithSound,
    both_loss,
    glue,
    go_on_loud,
    sound_of_steps,
)
from flowworld.play.worlds import PLAYABLE, save_loud_world
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.joint_few_step import after_both, joint_distill_loss
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import TRAIN_SEEDS, to_model, tone_batch
from flowworld.world.clip import make_clip

DATA = "practice-world-1"
CLIPS = ("data/frames.npy", "data/actions.npy", "data/sound.npy")
CODECS = "compress/codecs.safetensors"
SMALL = ("compress/tones.npy", "compress/latents.npy")
AT_ONCE = 32  # clips that we compress together


# ---- data and compress ----


def make_data(work: Work) -> None:
    """Make all training clips once, and save them. Each file is one long table."""
    world, count = work.tier.config.world, work.tier.plan.clips
    folder = work.folder / "data"
    folder.mkdir(exist_ok=True)
    first = TRAIN_SEEDS + work.tier.config.run.seed * 10_000_000
    shapes = {
        "frames": ((world.frames, world.size, world.size, 3), np.uint8),
        "actions": ((world.frames,), np.int64),
        "sound": ((world.frames * world.audio_rate // world.fps,), np.float16),
    }
    tables = {
        name: np.lib.format.open_memmap(folder / f"{name}.npy", "w+", kind, (count, *shape))
        for name, (shape, kind) in shapes.items()
    }
    for number in range(count):
        clip = make_clip(first + number, world.features, world)
        parts = {"frames": clip.frames, "actions": clip.actions, "sound": clip.audio}
        for name, part in parts.items():
            tables[name][number] = part
        if number % 5000 == 0:
            print(f"clip {number} of {count}", flush=True)
    for table in tables.values():
        table.flush()


def make_codecs(tier: Tier, device) -> torch.nn.ModuleDict:
    """The autoencoders of a tier: one for sound, and one for the picture if we compress it."""
    parts = {"sound": SoundAutoencoder()}
    if tier.config.model.space == "latent":
        parts["picture"] = FrameAutoencoder()
    return torch.nn.ModuleDict(parts).to(device)


def load_codecs(work: Work) -> torch.nn.ModuleDict:
    """The trained autoencoders of this run."""
    codecs = make_codecs(work.tier, work.device)
    codecs.load_state_dict(load_checkpoint(work.folder / CODECS)[0])
    return codecs.requires_grad_(False)


def compress(work: Work) -> None:
    """Train the autoencoders, if there are none yet. Then compress all clips with them."""
    path, frames = work.folder / CODECS, np.load(work.folder / CLIPS[0], mmap_mode="r")
    path.parent.mkdir(exist_ok=True)
    source = digest(work.folder / CLIPS[0])
    if path.exists() and load_checkpoint(path)[1]["settings"]["clips"] == source:
        print("the autoencoders are here already")
    else:
        codecs = train_codecs(work, frames)
        save_checkpoint(path, codecs.state_dict(), {"clips": source}, DATA)
    codecs = load_codecs(work)
    sound = np.load(work.folder / CLIPS[2], mmap_mode="r")
    tones, latents = [], []
    for start in range(0, len(sound), AT_ONCE):
        part = slice(start, start + AT_ONCE)
        waves = torch.as_tensor(sound[part].astype(np.float32), device=work.device)
        tones.append(sound_of_steps(codecs["sound"], waves).cpu().numpy().astype(np.float16))
        if "picture" in codecs:
            small = codecs["picture"].encode(to_model(np.array(frames[part]), work.device))
            latents.append(small.cpu().numpy().astype(np.float16))
    np.save(work.folder / SMALL[0], np.concatenate(tones))
    # Without compression, this file is empty: the frames themselves are the training data.
    np.save(work.folder / SMALL[1], np.concatenate(latents) if latents else np.zeros(0))


def train_codecs(work: Work, frames: np.ndarray) -> torch.nn.ModuleDict:
    """The training of chapter 15 for the sound, and that of chapter 07 for the picture."""
    plan, device = work.tier.plan, work.device
    codecs = make_codecs(work.tier, device)
    make = lambda: tone_batch(16, 0.4, mixed=True, device=device)[0]  # noqa: E731
    print("training the sound autoencoder ...", flush=True)
    train_sound_autoencoder(codecs["sound"], make, plan.sound_codec_steps)
    if "picture" in codecs:

        def some_frames():
            clips = torch.randint(len(frames), (64,))
            moments = torch.randint(frames.shape[1], (64,))
            return to_model(frames[clips.numpy(), moments.numpy()], device)

        print("training the picture autoencoder ...", flush=True)
        train_autoencoder(codecs["picture"], some_frames, plan.picture_codec_steps)
    return codecs


class Batches:
    """Random clips from the compressed files: frames or latents, sound tokens, and buttons."""

    def __init__(self, work: Work):
        latents = np.load(work.folder / SMALL[1], mmap_mode="r")
        self.latent = len(latents) > 0
        self.clips = latents if self.latent else np.load(work.folder / CLIPS[0], mmap_mode="r")
        self.tones = np.load(work.folder / SMALL[0], mmap_mode="r")
        self.actions = np.load(work.folder / CLIPS[1])
        self.device = work.device

    def take(self, count: int):
        """`count` random clips. The random numbers come from PyTorch, so a resumed run repeats."""
        chosen = torch.randint(len(self.clips), (count,)).numpy()
        if self.latent:
            clips = torch.as_tensor(self.clips[chosen].astype(np.float32), device=self.device)
        else:
            clips = to_model(self.clips[chosen], self.device)
        tones = torch.as_tensor(self.tones[chosen].astype(np.float32), device=self.device)
        return clips, tones, led_by(torch.as_tensor(self.actions[chosen], device=self.device))


# ---- the large model ----


def make_model(tier: Tier) -> WorldWithSound:
    """The joined world of chapter 21, in the size of the tier."""
    size, world = tier.config.model, tier.config.world
    more = {}
    side = world.size
    if size.space == "latent":  # the average latent is 0, and not a black pixel
        more, side = {"channels": 4, "first_guess": 0.0}, world.size // 4
    rule = KeyFrames(recent=min(8, world.frames), reach=world.frames)
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, side)
    return WorldWithSound(*shape, rule=rule, **more)


def base_loss(model, clips, tones, hints, times):
    """Plain videos: one flow time for the whole clip, no buttons, and no sound yet."""
    t = pick_times(len(clips), times, clips.device)
    x_t, way = mix(clips, torch.randn_like(clips), t)
    answer, _ = model(x_t, None, t[:, None].expand(clips.shape[:2]))
    return (answer - way).square().mean()


def world_loss(model, clips, tones, hints, times):
    """The world of chapter 12: buttons, and a flow time for each frame. No sound yet."""
    silent = lambda x_t, t, hints: model(x_t, None, t, hints=hints)[0]  # noqa: E731
    return noisy_past_loss(silent, clips, hints, times=times)


def sound_loss(model, clips, tones, hints, times):
    """Chapter 21: picture and sound together."""
    return sum(both_loss(model, clips, tones, hints, times=times))


LOSSES = {"base": base_loss, "world": world_loss, "sound": sound_loss}


class Student:
    """The last stage: the model learns on its own videos, with a teacher and a critic."""

    def __init__(self, model, steps: int, limit: float | None):
        self.teacher = copy.deepcopy(model).requires_grad_(False)
        self.critic, self.steps, self.limit = copy.deepcopy(model), steps, limit

    def loss(self, model, clips, tones, hints, times):
        world = LoudWorld(model, self.steps, limit=self.limit)
        clips, tones = go_on_loud(world, clips[:, :1], tones[:, :1], clips.shape[1], hints)
        views = [after_both(one, clips, tones, hints) for one in (model, self.teacher, self.critic)]
        rows = glue(clips[:, 1:].flatten(0, 1), tones[:, 1:].flatten(0, 1))
        return joint_distill_loss(*views, torch.randn_like(rows), self.steps, times)


def pixel_limit(tier: Tier) -> float | None:
    """Pixels stay between -1 and 1. Latents have no such limit."""
    return None if tier.config.model.space == "latent" else 1.0


def stage_config(tier: Tier, stage: str):
    """The settings of one training stage, for its own run folder."""
    config, plan = tier.config, tier.plan
    steps, hours = getattr(plan, f"{stage}_steps"), getattr(plan, f"{stage}_hours")
    batch = plan.fast_batch if stage == "fast" else config.train.batch
    return replace(
        config,
        run=replace(config.run, max_hours=hours),
        train=replace(config.train, steps=steps, batch=batch),
    )


def prepare(tier: Tier, stage: str, model, device):
    """The loss of a stage, its optimizer, and everything that must be saved with it."""
    settings, average = tier.config.train, WeightAverage(model, keep=0.998)
    parts = {"model": model, "average": average.model}
    if stage == "fast":
        student = Student(model, tier.plan.draw_steps, pixel_limit(tier))
        parts |= {"teacher": student.teacher, "critic": student.critic}
        learners = [model, student.critic]
        weights = [x for one in learners for x in one.parameters() if x.requires_grad]
        optimizer = torch.optim.AdamW(weights, lr=0.1 * settings.lr, betas=(0.0, 0.99))
        return student.loss, optimizer, torch.nn.ModuleDict(parts), average, learners
    if settings.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)
    else:
        optimizer = MuonAdamW(model, lr=settings.lr)
    return LOSSES[stage], optimizer, torch.nn.ModuleDict(parts), average, [model]


def learn(loss, optimizer, learners, batch, times) -> float:
    """One training step."""
    value = loss(learners[0], *batch, times)
    optimizer.zero_grad()
    value.backward()
    for one in learners:
        torch.nn.utils.clip_grad_norm_(one.parameters(), 1.0)
    optimizer.step()
    return value


def train_stage(stage: str):
    """A function that trains the model for one stage, from the result of the stage before."""
    before = {"base": None, "world": "base", "sound": "world", "fast": "sound"}[stage]

    def do(work: Work) -> None:
        tier, config = work.tier, stage_config(work.tier, stage)
        run = open_run(work, stage, config)
        model = make_model(tier).to(work.device)
        if before:
            model.load_state_dict(load_checkpoint(work.folder / f"{before}.safetensors")[0])
        loss, optimizer, parts, average, learners = prepare(tier, stage, model, work.device)
        batches, times = Batches(work), config.flow.time_sampling
        step = config.train.steps - 1  # if everything was done before the interruption
        highest, limit = optimizer.param_groups[0]["lr"], 60 * config.run.max_hours
        for step in run.steps(parts, optimizer):
            average.count = step
            done = max(step / config.train.steps, min(1, run.minutes / max(limit, 1e-9)))
            for group in optimizer.param_groups:  # slower and slower, also if the time is short
                group["lr"] = highest * min(1, (step + 1) / 200, max(0.02, 5 * (1 - done)))
            value = learn(loss, optimizer, learners, batches.take(config.train.batch), times)
            average.update(model)
            if step % 100 == 0:
                run.log(step, loss=value.item())
                print(f"{stage}, step {step}: loss {value.item():.3f}", flush=True)
        work.facts |= {"steps": step + 1, "minutes": round(run.minutes, 2)}
        save_checkpoint(
            work.folder / f"{stage}.safetensors", average.model.state_dict(), asdict(config), DATA
        )
        if stage == "fast":
            save_loud_world(
                work.folder / PLAYABLE, average.model, load_codecs(work), tier.config,
                tier.plan.draw_steps, DATA,
            )  # fmt: skip

    return do


def open_run(work: Work, stage: str, config) -> Run:
    """The run folder of a stage. An interrupted one goes on, if it has started already."""
    exists = any(work.folder.glob(f"{stage}*/settings.json"))
    return Run(config, stage, root=work.folder, device=work.device, resume=work.go_on and exists)


# ---- before the start ----


def predict(tier: Tier, device, usd_per_hour: float = 0.0) -> dict:
    """Time a few steps of every training stage with random numbers, and add everything up."""
    model, config = make_model(tier).to(device), tier.config
    channels, side = (4, config.world.size // 4) if config.model.space == "latent" else (
        3, config.world.size)  # fmt: skip
    hours, seconds, memory = 0.0, {}, 0.0
    for stage in TRAINED:
        now = stage_config(tier, stage)
        shape = (now.train.batch, config.world.frames)
        batch = (
            torch.randn(*shape, channels, side, side, device=device),
            torch.randn(*shape, 4, 8, device=device),
            torch.randint(5, shape, device=device),
        )
        loss, optimizer, _, _, learners = prepare(tier, stage, model, device)
        step = lambda: learn(loss, optimizer, learners, batch, "uniform").item()  # noqa: B023, E731
        few = {"warmup": 1, "repeats": 3} if stage == "fast" else {}
        seconds[stage] = seconds_per_step(step, **few)
        estimate = estimate_training(seconds[stage], now.train.steps, now.run.max_hours)
        hours += estimate.minutes / 60
        memory = max(memory, look_at_memory(device))
    facts = {"hours": hours, "seconds_per_step": seconds, "memory_gb": memory}
    return facts | {"usd": hours * usd_per_hour}


def look_at_memory(device) -> float:
    """The memory in use now, in GB. On a GPU, the highest value so far."""
    meter = MemoryMeter(device)
    meter.look()
    return meter.peak_gb


def make_jobs(score) -> dict[str, Job]:
    """All stages. `score` is the last one (`exam.py`)."""
    FAST = ("fast.safetensors", PLAYABLE)
    return {
        "data": Job("make the training clips", CLIPS, make_data),
        "compress": Job("train the autoencoders, compress all clips", (CODECS, *SMALL), compress),
        "base": Job("learn what videos look like", ("base.safetensors",), train_stage("base")),
        "world": Job("learn to follow buttons", ("world.safetensors",), train_stage("world")),
        "sound": Job("learn the sound of each step", ("sound.safetensors",), train_stage("sound")),
        "fast": Job("learn to draw in few steps", FAST, train_stage("fast")),
        "score": Job("test the world, and write the report card", ("scores.json",), score),
    }
