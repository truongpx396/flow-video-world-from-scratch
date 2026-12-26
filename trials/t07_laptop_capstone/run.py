"""Trial T7, early pass: one tiny model that is steerable, fast, and has sound.

`--what train` runs a tiny version of every capstone stage (research.md D19):
1. base: videos, without buttons. All frames have the same flow time.
2. world: the same model learns buttons, and frames come one after the other.
3. sound: a sound stream joins. It sees only the past, too.
4. fast: 4 steps per frame, learned from the model's own videos, for picture and sound together.

`--what speed` measures a training step of each stage and the live speed at the size of a tier. It
predicts the time and the memory. Trial T9 uses it on a rented GPU with `--size baseline`.

The full pass is the real command: `flowworld capstone --tier laptop`.
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import (  # noqa: E402
    RUNS,
    VideoModel,
    add_run_options,
    flow_times,
    mix,
    to_frames,
    to_model,
    train,
)

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from flowworld.core.config import WorldSettings  # noqa: E402
from flowworld.core.device import MemoryMeter, pick_device  # noqa: E402
from flowworld.core.estimate import seconds_per_step  # noqa: E402
from flowworld.models.sound_autoencoder import (  # noqa: E402
    SoundAutoencoder,
    train_sound_autoencoder,
)
from flowworld.models.world_with_sound import hear_steps, sound_of_steps  # noqa: E402
from flowworld.world.batches import tone_batch  # noqa: E402
from flowworld.world.clip import make_clip  # noqa: E402
from flowworld.world.scores import score, score_sound  # noqa: E402

FEATURES = ["actions", "sound"]
STEPS = 4  # per frame, for the fast model
SIZES = {
    "tiny": {"width": 144, "depth": 4, "heads": 6, "frames": 16, "size": 32},
    "laptop": {"width": 192, "depth": 6, "heads": 6, "frames": 16, "size": 32},
    "baseline": {"width": 384, "depth": 8, "heads": 6, "frames": 32, "size": 64},
}
# The share of the minutes in this trial, and the planned training steps of a real tier.
STAGES = {
    "base": (0.3, 60_000),
    "world": (0.3, 40_000),
    "sound": (0.3, 40_000),
    "fast": (0.1, 4_000),
}


def batch(seeds, world, autoencoder, device):
    """Clips [B, T, 3, S, S], buttons [B, T], sound tokens [B, 4 T, 8], and the clips themselves."""
    clips = [make_clip(int(seed), world.features, world) for seed in seeds]
    moves = np.stack([clip.actions for clip in clips])
    moves = np.concatenate([np.zeros_like(moves[:, :1]), moves[:, :-1]], 1)  # what led to frame t
    audio = torch.as_tensor(np.stack([clip.audio for clip in clips]), device=device).float()
    with torch.no_grad():
        # Each frame has the sound of the step before it. What comes after it depends on a button
        # that nobody has pressed yet, so no model could know it (chapter 21).
        tokens = sound_of_steps(autoencoder, audio).flatten(1, 2)
    frames = to_model(np.stack([clip.frames for clip in clips]), device)
    return frames, torch.as_tensor(moves, device=device), tokens, clips


def batch_size(stage, batch):
    """A step of the last stage runs the model more than 30 times, so its batches are smaller."""
    return max(1, batch // 4) if stage == "fast" else batch


def make_model(size, device):
    return VideoModel(**SIZES[size], causal=True, actions=5, sound=8).to(device)


def stage_loss(stage, model, x, moves, tokens):
    """Flow matching for the first three stages."""
    if stage == "base":  # one flow time per clip, and it does not know the buttons yet
        t, moves = flow_times((len(x), 1), x.device).expand(-1, x.shape[1]), moves * 0
    else:
        t = flow_times(x.shape[:2], x.device)
        t = torch.where(torch.rand_like(t) < 0.15, 1.0, t)  # clean past frames, as in play
    noisy, way = mix(x, t)
    count = (t < 1).sum().clamp(min=1)
    if stage != "sound":
        error = (model(noisy, t, action=moves) - way).square().mean((2, 3, 4))
        return (error * (t < 1)).sum() / count
    late = t.repeat_interleave(4, 1)
    noisy_tokens, way_tokens = mix(tokens, late)
    seen, heard = model(noisy, t, action=moves, sound=noisy_tokens)
    picture = ((seen - way).square().mean((2, 3, 4)) * (t < 1)).sum() / count
    return picture + ((heard - way_tokens).square().mean(2) * (late < 1)).sum() / (4 * count)


def play(model, x, tokens, moves, given, steps, grad=False):
    """Make all frames after the `given` ones, and their sound, one frame after the other.

    With `grad`, only the last step of one random frame is trained. This saves a lot of memory.
    """
    trained = int(torch.randint(given, x.shape[1], ())) if grad else None
    x = torch.cat([x[:, :given], torch.randn_like(x[:, given:])], 1)
    tokens = torch.cat([tokens[:, : 4 * given], torch.randn_like(tokens[:, 4 * given :])], 1)
    frames, sounds = [x[:, :given]], [tokens[:, : 4 * given]]
    for f in range(given, x.shape[1]):
        t = torch.zeros(x.shape[:2], device=x.device)
        t[:, :f] = 1
        here = slice(4 * f, 4 * f + 4)
        for i in range(steps):
            t = t.clone()
            t[:, f] = i / steps
            with torch.set_grad_enabled(f == trained and i == steps - 1):
                v, w = model(x, t, action=moves, sound=tokens)
                frame, sound = x[:, f] + v[:, f] / steps, tokens[:, here] + w[:, here] / steps
            x, tokens = x.clone(), tokens.clone()
            x[:, f], tokens[:, here] = frame.detach(), sound.detach()
        frames.append(frame[:, None])
        sounds.append(sound)
    return torch.cat(frames, 1), torch.cat(sounds, 1)


class Critic:
    """A model that keeps learning what the fast model makes at the moment."""

    def __init__(self, model):
        self.model = copy.deepcopy(model).requires_grad_(True)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, betas=(0.0, 0.99))

    def learn(self, x, moves, tokens):
        loss = stage_loss("sound", self.model, x.detach(), moves, tokens.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def fast_loss(model, teacher, critic, x, moves, tokens):
    """Distribution matching on the model's own clips, for picture and sound at the same time."""
    given = max(1, x.shape[1] - 6)
    made = play(model, x, tokens, moves, given, STEPS, grad=True)
    critic.learn(made[0], moves, made[1])
    with torch.no_grad():
        t = (0.05 + 0.9 * torch.rand(len(x), 1, device=x.device)).expand(-1, x.shape[1])
        noisy, noisy_tokens = mix(made[0], t)[0], mix(made[1], t.repeat_interleave(4, 1))[0]
        ask = {"action": moves, "sound": noisy_tokens}
        real, ours = teacher(noisy, t, **ask), critic.model(noisy, t, **ask)
    loss = 0
    for clean, wanted, now in zip(made, real, ours, strict=True):
        push = (now - wanted).flatten(1)
        push = 0.1 * push / push.abs().mean(1, keepdim=True).clamp(min=1e-4)
        goal = (clean.flatten(1) - push).detach()
        loss = loss + 0.5 * (clean.flatten(1) - goal).square().mean()
    return 10 * loss


def get_autoencoder(device, steps):
    """The sound autoencoder of chapter 15. It is trained once, and then loaded."""
    path, model = RUNS / f"t07-autoencoder-{steps}.safetensors", SoundAutoencoder().to(device)
    if path.exists():
        model.load_state_dict(load_checkpoint(path)[0])
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        train_sound_autoencoder(
            model, lambda: tone_batch(16, 0.4, mixed=True, device=device)[0], steps
        )
        save_checkpoint(path, model.state_dict(), {"channels": 8}, "practice-world-1")
    return model.requires_grad_(False)


class Exam:
    """The same 48 worlds for every stage. The first picture and its sound are given."""

    def __init__(self, world, autoencoder, device):
        self.autoencoder = autoencoder
        self.x, self.moves, self.tokens, self.clips = batch(range(48), world, autoencoder, device)
        real = self.grade(to_frames(self.x), np.stack([clip.audio for clip in self.clips]))
        rebuilt = self.grade(to_frames(self.x), self.listen(self.tokens))
        others = self.grade(to_frames(self.x), self.listen(self.tokens.roll(1, 0)))
        print("real clips:", real)
        print("after the autoencoder:", rebuilt)
        print("with the sound of other clips:", others, flush=True)
        assert real["action"] >= 0.99 and real["sync_ms"] <= 20

    def listen(self, tokens):
        with torch.no_grad():
            return hear_steps(self.autoencoder, tokens.unflatten(1, (-1, 4))).cpu().numpy()

    def grade(self, frames, sounds):
        found = [score(video, clip) for video, clip in zip(frames, self.clips, strict=True)]
        result = {
            name: round(float(np.mean([one[name] for one in found if name in one])), 3)
            for name in ("shape", "action")
        }
        timing = score_sound(frames, sounds, self.clips)
        return result | {
            "sync_ms": round(timing["sync_ms"], 1),
            "impacts_seen": timing["impacts_seen"],
        }

    @torch.no_grad()
    def test(self, model, steps):
        torch.manual_seed(1)
        x, tokens = play(model, self.x, self.tokens, self.moves, 1, steps)
        frames, sounds = to_frames(x), self.listen(tokens)
        return self.grade(frames, sounds), frames, sounds


def run_stages(args, device):
    """Every stage continues with the finished model of the stage before."""
    world = WorldSettings(features=FEATURES)
    autoencoder = get_autoencoder(device, 1500 if args.minutes >= 5 else 30)
    exam, model, teacher = Exam(world, autoencoder, device), make_model("tiny", device), None
    for stage, (share, _) in STAGES.items():
        name, part = f"t07-{stage}", argparse.Namespace(**vars(args))
        part.minutes = args.minutes * share
        critic = Critic(model) if stage == "fast" else None
        teacher = copy.deepcopy(model).requires_grad_(False) if stage == "fast" else None
        number = list(STAGES).index(stage)

        def loss(model, average, step, stage=stage, number=number, teacher=teacher, critic=critic):
            start = (number + 1) * 10_000_000 + step * args.batch
            seeds = range(start, start + batch_size(stage, args.batch))
            x, moves, tokens, _ = batch(seeds, world, autoencoder, device)
            if stage == "fast":
                return fast_loss(model, teacher, critic, x, moves, tokens)
            return stage_loss(stage, model, x, moves, tokens)

        def evaluate(average, stage=stage, name=name):
            if stage == "base":  # it cannot follow buttons yet, so there is nothing to grade
                return {}
            scores, frames, sounds = exam.test(average, STEPS if stage == "fast" else 10)
            np.savez(RUNS / name / "samples.npz", frames=frames, sounds=sounds)
            return scores

        model, scores, minutes = train(
            model,
            loss,
            part,
            evaluate,
            max(part.minutes / 4, 0.05),
            lambda scores: False,  # use the whole time
            lr=5e-5 if stage == "fast" else 1e-3 if stage == "base" else 5e-4,
            name=name,
            also=[critic.model, critic.optimizer] if critic else [],
        )
        model.requires_grad_(True)
        facts = json.loads((RUNS / name / "summary.json").read_text())
        if not facts["finished"]:
            return
        print(f"{stage}: {minutes:.1f} minutes, {scores}", flush=True)
        if stage == "sound":
            print("the slow model with 4 steps:", exam.test(model, STEPS)[0], flush=True)
    passed = scores["action"] >= 0.6 and scores["sync_ms"] <= 120
    print(f"passed the scores={passed}. Now run --what speed --size laptop")


def measure(args, device):
    """Predict the training time, the memory, and the live speed of a tier."""
    size = SIZES[args.size]
    world = WorldSettings(features=FEATURES, frames=size["frames"], size=size["size"])
    model, autoencoder = make_model(args.size, device), SoundAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    teacher, critic = copy.deepcopy(model).requires_grad_(False), Critic(model)
    result = {"size": args.size, "batch": args.batch, "device": device.type}
    with MemoryMeter(device) as meter:
        hours = 0
        for number, (stage, (_, steps)) in enumerate(STAGES.items()):

            def step(stage=stage, number=number):
                seeds = range(batch_size(stage, args.batch))
                x, moves, tokens, _ = batch(seeds, world, autoencoder, device)
                if stage == "fast":
                    loss = fast_loss(model, teacher, critic, x, moves, tokens)
                else:
                    loss = stage_loss(stage, model, x, moves, tokens)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss.item()  # wait for the result

            few = {"warmup": 1, "repeats": 3} if stage == "fast" else {}
            seconds = seconds_per_step(step, **few)
            result[f"{stage}_seconds_per_step"] = round(seconds, 3)
            print(f"{stage}: {seconds:.2f} s per step", flush=True)
            hours += seconds * steps / 3600
        x, moves, tokens, _ = batch([0], world, autoencoder, device)
        given = size["frames"] - 4
        with torch.no_grad():
            for _ in range(2):  # the first round is a warm-up
                start = time.perf_counter()
                made, heard = play(model, x, tokens, moves, given, STEPS)
                autoencoder.decode(heard).cpu(), made.cpu()
                live = 4 / (time.perf_counter() - start)
    result |= {
        "predicted_hours": round(hours, 1),
        "predicted_memory_gb": round(meter.peak_gb, 1),
        "frames_per_second": round(live, 1),
    }
    if args.usd_per_hour:
        result["predicted_usd"] = round(hours * args.usd_per_hour, 1)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"t07-speed-{args.size}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--what", choices=["train", "speed"], default="train")
    parser.add_argument("--size", choices=list(SIZES), default="laptop", help="for --what speed")
    parser.add_argument("--minutes", type=float, default=60, help="for all stages together")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--usd-per-hour", type=float, default=0.0)
    add_run_options(parser)
    args = parser.parse_args()
    if not math.isinf(args.session_minutes) and not args.resume:
        parser.error("--session-minutes needs --resume")
    device = pick_device()
    torch.manual_seed(args.seed)
    (run_stages if args.what == "train" else measure)(args, device)


if __name__ == "__main__":
    main()
