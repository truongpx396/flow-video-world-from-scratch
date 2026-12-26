"""Generated from chapters/ch16_sound_and_picture/main.py. Edit that file instead.

Run: python chapters/ch16_sound_and_picture/summary.py --config chapters/ch16_sound_and_picture/configs/smoke.toml
"""

import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.attention import fast_attention
from flowworld.models.conditioning import PromptDiT
from flowworld.models.sound_dit import SoundDiT
from flowworld.models.text import read_words
from flowworld.models.video_dit import Turner

TICKS = 40  # per second. One sound token lasts one tick
FPS = 10


def picture_ticks(frames, patches):
    """The moment of each picture token. All patches of a frame share it."""
    return (torch.arange(frames) / FPS * TICKS).repeat_interleave(patches)


def sound_ticks(tokens):
    """The moment of each sound token: its middle."""
    return torch.arange(tokens) + 0.5


class Link(nn.Module):
    """The tokens of one model [B, N, D] ask those of another one [B, M, E]. Both know the time."""

    def __init__(self, width, other_width, heads, ticks, other_ticks):
        super().__init__()
        self.heads = heads
        self.norm, self.other_norm = nn.LayerNorm(width), nn.LayerNorm(other_width)
        self.ask, self.offer = nn.Linear(width, width), nn.Linear(other_width, 2 * width)
        self.turn = Turner(ticks[:, None], width // heads)
        self.other_turn = Turner(other_ticks[:, None], width // heads)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)  # start as "do nothing"
        nn.init.zeros_(self.out.bias)

    def forward(self, x, other):
        query = self.turn(self.split(self.ask(self.norm(x))))
        key, value = map(self.split, self.offer(self.other_norm(other)).chunk(2, dim=-1))
        answer = fast_attention(query, self.other_turn(key), value)
        return self.out(answer.transpose(1, 2).flatten(-2))

    def split(self, x):
        """[B, N, D] becomes [B, heads, N, D / heads]."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)


class JointDiT(PromptDiT):
    """The video model of chapter 10 and the sound model of chapter 15, with links."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, sound_width=96):
        super().__init__(width, depth, heads, patch, frames, size)
        tokens = frames * TICKS // FPS
        self.sound = SoundDiT(sound_width, depth, heads=4, tokens=tokens)
        seen, heard = picture_ticks(frames, (size // patch) ** 2), sound_ticks(tokens)
        self.see = nn.ModuleList(
            Link(sound_width, width, 4, heard, seen) for _ in range(depth)
        )  # sound asks picture
        self.hear = nn.ModuleList(
            Link(width, sound_width, heads, seen, heard) for _ in range(depth)
        )  # picture asks sound

    def forward(self, x_t, sound_t, t, words=None):
        """Noisy clips [B, T, C, H, W] and noisy sound tokens [B, N, 8], both at flow time `t`."""
        self.tones, self.moment = self.sound.enter(sound_t), self.sound.describe(t)
        picture = super().forward(x_t, t, words)
        return picture, self.sound.leave(self.sound.norm(self.tones))

    def one_block(self, number, block, x, condition):
        x = super().one_block(number, block, x, condition)
        tones = self.sound.blocks[number](self.tones, self.moment, self.sound.turn)
        picture = x.flatten(1, 2)  # all frames in one long row
        self.tones = tones + self.see[number](tones, picture)
        return x + self.hear[number](picture, tones).view_as(x)


def joint_loss(model, clips, tones, words, drop=0.1, times="logit-normal"):
    """The flow matching loss of the picture, and of the sound. Some prompts are dropped."""
    dropped = torch.rand(len(clips), 1, device=clips.device) < drop
    words = torch.where(dropped, read_words([""], words.shape[1], clips.device), words)
    t = pick_times(len(clips), times, clips.device)  # one flow time for both
    x_t, way = mix(clips, torch.randn_like(clips), t)
    sound_t, sound_way = mix(tones, torch.randn_like(tones), t)
    seen, heard = model(x_t, sound_t, t, words)
    return (seen - way).square().mean(), (heard - sound_way).square().mean()


def make_both(model, noise, sound_noise, words=None, guidance=1.0, steps=10):
    """New clips and their sound tokens. They become clear at the same time."""
    cut, picture, sound = noise[0].numel(), noise.shape[1:], sound_noise.shape[1:]

    def velocity(both, t):
        parts = both[:, :cut].unflatten(1, picture), both[:, cut:].unflatten(1, sound)

        def ask(words):
            return torch.cat([way.flatten(1) for way in model(*parts, t, words)], dim=1)

        answer = ask(words)
        if guidance != 1:
            without = ask(None)
            answer = without + guidance * (answer - without)
        return answer

    both = torch.cat([noise.flatten(1), sound_noise.flatten(1)], dim=1)  # one long list of numbers
    both = generate(velocity, both, steps)
    return both[:, :cut].unflatten(1, picture), both[:, cut:].unflatten(1, sound)


import torch
from torch import nn

from flowworld.models.conditioning import PromptDiT
from flowworld.models.dit import from_patches, to_patches
from flowworld.models.text import read_words
from flowworld.models.video_dit import Turner


class JointSingleDiT(PromptDiT):
    """The video model of chapter 10. Each frame also has 4 sound tokens in its row."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, channels=8):
        super().__init__(width, depth, heads, patch, frames, size)
        self.enter_sound, self.leave_sound = nn.Linear(channels, width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave_sound.weight)
        nn.init.zeros_(self.leave_sound.bias)
        self.sound_places = nn.Parameter(0.02 * torch.randn(4, width))
        side = torch.arange(size // patch)
        rows = torch.cat([torch.cartesian_prod(side, side), torch.zeros(4, 2)])
        self.turn_space = Turner(rows, width // heads)  # sound has no place in the picture

    def forward(self, x_t, sound_t, t, words=None):
        """Noisy clips [B, T, C, H, W] and noisy sound tokens [B, 4 T, 8], both at flow time `t`."""
        clips, frames, _, height, width = x_t.shape
        words = read_words([""] * clips, device=x_t.device) if words is None else words
        self.heard = self.text(words)
        condition = self.describe(t[:, None].expand(clips, frames))
        tokens = to_patches(x_t.flatten(0, 1), self.patch).unflatten(0, (clips, frames))
        tones = sound_t.unflatten(1, (frames, 4))
        x = [self.enter(tokens) + self.places, self.enter_sound(tones) + self.sound_places]
        x = torch.cat(x, dim=2) + self.moments[:frames]  # [B, T, 64 + 4, D]
        for number, block in enumerate(self.blocks):
            x = self.one_block(number, block, x, condition)
        seen, heard = self.norm(x).split([tokens.shape[2], 4], dim=2)
        pictures = from_patches(self.leave(seen).flatten(0, 1), self.patch, height, width)
        return pictures.unflatten(0, (clips, frames)), self.leave_sound(heard).flatten(1, 2)


import time
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.config import ConfigError
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.models.conditioning import PromptDiT, prompt_loss
from flowworld.models.joint_dit import JointDiT, joint_loss, make_both
from flowworld.models.joint_single import JointSingleDiT
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.text import read_words
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import random_clips, save_movie, to_frames, to_model, tone_batch
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_many, score_sound

DESIGNS = {"two": JointDiT, "one": JointSingleDiT}


def sound_batch(count, world, device):
    """Random training clips, their sound [B, samples], and their prompts as numbers."""
    clips = random_clips(count, world)
    frames = to_model(np.stack([clip.frames for clip in clips]), device)
    sound = torch.as_tensor(np.stack([clip.audio for clip in clips]), device=device)
    return frames, sound, read_words([clip.caption for clip in clips], device=device)


def first_models(run, config, device):
    """The sound autoencoder, and a video model: yours from chapter 10, or a new one."""
    path, autoencoder = run.folder / "autoencoder.safetensors", SoundAutoencoder().to(device)
    if path.exists():
        autoencoder.load_state_dict(load_checkpoint(path)[0])
    else:
        print("Training the sound autoencoder ...", flush=True)
        make = lambda: tone_batch(16, 0.4, mixed=True, device=device)[0]  # noqa: E731
        train_sound_autoencoder(autoencoder, make, max(20, config.train.steps // 20))
        save_checkpoint(path, autoencoder.state_dict(), {"channels": 8}, run.data)

    size, world = config.model, config.world
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    picture = PromptDiT(*shape)
    if config.train.start_from:
        mine = Path(config.train.start_from) / "checkpoints" / "last" / "model.safetensors"
        if not mine.exists():
            raise ConfigError(f"no saved model in {config.train.start_from}. Train chapter 10 first")
        weights = load_checkpoint(mine)[0]
        weights = {k.removeprefix("average."): v for k, v in weights.items() if k.startswith("average.")}
        try:
            picture.load_state_dict(weights)
        except RuntimeError:
            raise ConfigError("this model has another size. Use the [model] settings of its run") from None
    models = {"picture": picture} | {name: kind(*shape) for name, kind in DESIGNS.items()}
    return autoencoder, torch.nn.ModuleDict(models).to(device)


def plan(step, steps, have_picture):
    """Which model learns now, how many steps it had already, and how many it gets."""
    first = 0 if have_picture else steps // 2
    part = (steps - first) // 2
    if step < first:
        return "picture", step, first
    if step < first + part:
        return "two", step - first, part
    return "one", step - first - part, steps - first - part


def lesson(name, model, autoencoder, config, device):
    """The two losses for one step. The video model alone has no sound."""
    clips, sound, words = sound_batch(config.train.batch, config.world, device)
    if name == "picture":
        loss = prompt_loss(model, clips, words, times=config.flow.time_sampling)
        return loss, torch.zeros_like(loss)
    with torch.no_grad():
        tones = autoencoder.encode(sound)
    return joint_loss(model, clips, tones, words, times=config.flow.time_sampling)


def train(run, models, autoencoder):
    """Train the video model, and then both designs. Returns the averages of the finished models."""
    settings, ready = run.config.train, bool(run.config.train.start_from)
    average = torch.nn.ModuleDict({name: WeightAverage(one).model for name, one in models.items()})
    follow = {name: WeightAverage(one, keep=0.998) for name, one in models.items()}
    for name, one in follow.items():
        one.model = average[name]
    announce(run, lambda: sum(lesson("two", models["two"], autoencoder, run.config, run.device)))
    optimizer = MuonAdamW(models, lr=settings.lr)
    both = torch.nn.ModuleDict({"own": models, "average": average})
    for step in run.steps(both, optimizer):
        name, count, length = plan(step, settings.steps, ready)
        if name != "picture" and count == 0:
            for one in (models[name], average[name]):
                one.load_state_dict(average["picture"].state_dict(), strict=False)
        follow[name].count = count
        for group in optimizer.param_groups:
            group["lr"] = settings.lr * min(1, (count + 1) / 200, 5 * (1 - count / length))
        seen, heard = lesson(name, models[name], autoencoder, run.config, run.device)
        optimizer.zero_grad()
        (seen + heard).backward()
        torch.nn.utils.clip_grad_norm_(models[name].parameters(), 1.0)
        optimizer.step()
        follow[name].update(models[name])
        if step % 100 == 0 or count == 0:
            run.log(step, picture_loss=seen.item(), sound_loss=heard.item())
            print(f"step {step}, {name}: loss {seen.item():.3f} + {heard.item():.3f}", flush=True)
    return {one: average[one] for one in DESIGNS if one == name or name == "one"}


def announce(run, make_loss):
    """Say what the run will take, before it starts."""
    settings = run.config
    seconds = seconds_per_step(lambda: make_loss().backward())
    run.meter.look()
    hours, memory = settings.run.max_hours, run.meter.peak_gb
    print(f"Device: {run.device.type} | seed: {settings.run.seed} | folder: {run.folder}")
    print(estimate_training(seconds, settings.train.steps, hours, memory_gb=memory), flush=True)


class Exam:
    """The same prompts and the same noise for both designs."""

    def __init__(self, config, autoencoder, device, count=64):
        world, self.flow, self.autoencoder = config.world, config.flow, autoencoder
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        self.words = read_words([clip.caption for clip in self.real], device=device)
        random = torch.Generator().manual_seed(0)
        shape = (count, world.frames, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=random).to(device)
        self.sound_noise = torch.randn(count, 4 * world.frames, 8, generator=random).to(device)

    @torch.no_grad()
    def draw(self, model, count=64):
        """New clips [B, T, H, W, 3] and their sound [B, samples]."""
        start, flow = (self.noise[:count], self.sound_noise[:count], self.words[:count]), self.flow
        clips, tones = make_both(model, *start, flow.guidance, flow.steps)
        return to_frames(clips), self.autoencoder.decode(tones).cpu().numpy()


def grade(exam, model):
    """The clips, the sounds, and all scores of one design."""
    clips, sounds = exam.draw(model)
    scores = score_many(clips, exam.real) | score_sound(clips, sounds, exam.real)
    others = np.roll(sounds, 1, axis=0)
    scores["sync_ms_of_another_clip"] = score_sound(clips, others, exam.real)["sync_ms"]
    exam.draw(model, count=1)  # the first time is slower
    start = time.perf_counter()
    exam.draw(model, count=1)
    scores["seconds_per_clip"] = time.perf_counter() - start
    scores["million_weights"] = sum(weights.numel() for weights in model.parameters()) / 1e6
    return clips, sounds, scores


def run_chapter(argv):
    """Train both designs on clips with sound, and compare them."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch16", device=device, resume=resume, data="practice-world-1")
    autoencoder, models = first_models(run, config, device)
    finished, exam, metrics = train(run, models, autoencoder), Exam(config, autoencoder, device), {}
    for name, model in finished.items():
        clips, sounds, scores = grade(exam, model)
        metrics |= {f"{name}_{key}": value for key, value in scores.items()}
        for number in range(6):
            large = clips[number].repeat(8, axis=1).repeat(8, axis=2)
            save_movie(run.samples / f"{name}_{number}.mp4", large, sounds[number])
        print(f"{name}:", {key: round(value, 2) for key, value in scores.items()}, flush=True)
    (run.samples / "prompts.txt").write_text("\n".join(clip.caption for clip in exam.real[:6]) + "\n")
    run.finish(metrics)
    print(f"Watch and listen: {run.samples / 'two_0.mp4'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
