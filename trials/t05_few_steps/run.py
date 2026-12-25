"""Trial T5, early pass: which few-step method trains at this size without breaking?

- `dmd` and `shortcut` start from the whole-clip model of trial T1.
- `self-rollout` starts from the causal action model of trial T4, and learns on its own videos.
Each is compared with its slow teacher, and with the teacher simply using 4 steps.
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t01_base_video"))
import importlib.util  # noqa: E402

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

from flowworld.core.device import pick_device  # noqa: E402

STEPS = 4
TEACHER_BAR = 0.6  # a weaker teacher proves nothing, because "as good as useless" is easy


def load_trial(name):
    """Import another trial's run.py."""
    path = Path(__file__).resolve().parents[1] / name / "run.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t01, t04 = load_trial("t01_base_video"), load_trial("t04_actions")


def expand(t, x):
    return t.view(*t.shape, *[1] * (x.dim() - t.dim()))


def distribution_loss(fake, real, critic, guide):
    """DMD: push `fake` from where the critic puts it to where the teacher puts it."""
    with torch.no_grad():
        t = (0.05 + 0.9 * torch.rand(fake.shape[:1], device=fake.device))[:, None]
        t = t.expand(-1, fake.shape[1])
        noisy, _ = mix(fake, t)
        left = 1 - expand(t, fake)
        push = left * (critic(noisy, t, **guide) - real(noisy, t))
        push = push / push.abs().mean((1, 2, 3, 4), keepdim=True).clamp(min=1e-4) * 0.1
    return 0.5 * ((fake - (fake - push).detach()) ** 2).sum((2, 3, 4)).mean() / 100


class Critic:
    """A model that keeps learning what the student makes at the moment."""

    def __init__(self, model):
        self.model = copy.deepcopy(model).requires_grad_(True)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, betas=(0.0, 0.99))

    def learn(self, fake, guide):
        t = flow_times(fake.shape[:1], fake.device)[:, None].expand(-1, fake.shape[1])
        noisy, target = mix(fake.detach(), t)
        loss = ((self.model(noisy, t, **guide) - target) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def few_steps(model, x, label, jumps, last=STEPS, grad=False):
    """Run the first `last` of 4 steps. Returns the clean clip that the last one predicts."""
    for i in range(last):
        t = torch.full(x.shape[:2], i / STEPS, device=x.device)
        jump = torch.full_like(t, 1 / STEPS) if jumps else None
        with torch.set_grad_enabled(grad and i == last - 1):
            v = model(x, t, label, jump=jump)
        clean = x + (1 - i / STEPS) * v
        if jumps:
            x = x + v / STEPS
        elif i + 1 < last:  # DMD: guess the clean clip, then add new noise
            x = mix(clean, torch.full(x.shape[:2], (i + 1) / STEPS, device=x.device))[0]
    return x if jumps else clean


def whole_clip(args, device):
    """DMD or a shortcut model on the T1 world."""
    teacher = VideoModel(labels=t01.LABELS).to(device).requires_grad_(False)
    teacher.load_state_dict(torch.load(RUNS / "t01-split" / "model.pt", weights_only=True))
    label = torch.arange(48, device=device) % t01.LABELS

    slow = t01.grade(to_frames(t01.sample(teacher, label)), label)
    naive = t01.grade(to_frames(t01.sample(teacher, label, steps=STEPS)), label)
    print("teacher, 20 steps:", slow)
    print("teacher, 4 steps: ", naive, flush=True)

    student = VideoModel(labels=t01.LABELS, jumps=args.method == "shortcut").to(device)
    student.load_state_dict(teacher.state_dict(), strict=False)
    critic = Critic(teacher) if args.method == "dmd" else None

    def guided(label, model=teacher):
        def real(noisy, t):
            v, free = model(noisy, t, label), model(noisy, t, None)
            return free + 1.5 * (v - free)

        return real

    def dmd(model, average, step):
        want = torch.randint(0, t01.LABELS, (args.batch,), device=device)
        noise = torch.randn(args.batch, 16, 3, 32, 32, device=device)
        for _ in range(2):  # the critic learns faster than the student
            last = int(torch.randint(1, STEPS + 1, ()))
            critic.learn(few_steps(model, noise, want, False, last), {"label": want})
            noise = torch.randn_like(noise)
        last = int(torch.randint(1, STEPS + 1, ()))
        fake = few_steps(model, noise, want, False, last, grad=True)
        return distribution_loss(fake, guided(want), critic.model, {"label": want})

    def shortcut(model, average, step):
        x, want = t01.batch(step, args.batch, device)
        n = args.batch // 4  # a quarter learns jumps, the rest learns the usual direction
        t = flow_times((len(x),), device)[:, None].expand(-1, 16).clone()
        noisy, target = mix(x, t)
        jump = torch.zeros_like(t)
        size = 2.0 ** -torch.randint(1, 4, (n,), device=device)  # half jumps of 1/2, 1/4, 1/8
        at = (torch.rand(n, device=device) / (2 * size)).floor() * 2 * size
        at = at.nan_to_num().clamp(max=1 - 2 * size)
        here = mix(x[:n], at[:, None].expand(-1, 16))[0]
        with torch.no_grad():
            d, a = size[:, None].expand(-1, 16), at[:, None].expand(-1, 16)
            smallest = size <= 1 / 8
            first = average(here, a, want[:n], jump=torch.where(smallest[:, None], 0.0, d))
            middle = here + expand(d, here) * first
            second = average(middle, a + d, want[:n], jump=torch.where(smallest[:, None], 0.0, d))
            goal = (first + second) / 2
        noisy = torch.cat([here, noisy[n:]])
        target = torch.cat([goal, target[n:]])
        t[:n], jump[:n] = a, 2 * d
        return ((model(noisy, t, want, jump=jump) - target) ** 2).mean()

    def evaluate(average):
        generator = torch.Generator().manual_seed(0)
        noise = torch.randn(48, 16, 3, 32, 32, generator=generator).to(device)
        torch.manual_seed(1)
        with torch.no_grad():
            frames = to_frames(few_steps(average, noise, label, args.method == "shortcut"))
        np.save(RUNS / f"t05-{args.method}" / "samples.npy", frames)
        scores = t01.grade(frames, label)
        kept = min(scores[k] / max(slow[k], 1e-3) for k in ("shape", "steady", "motion"))
        return {**scores, "quality_kept": round(kept, 3)}

    loss = {"dmd": dmd, "shortcut": shortcut}[args.method]
    also = [critic.model, critic.optimizer] if critic else []
    return student, loss, evaluate, also, slow["motion"] >= TEACHER_BAR


def self_rollout(args, device):
    """DMD on the model's own videos, made frame by frame, in the T4 world."""
    teacher = VideoModel(width=144, depth=4, heads=6, causal=True, actions=5).to(device)
    teacher.load_state_dict(torch.load(RUNS / "t04-early" / "model.pt", weights_only=True))
    teacher.requires_grad_(False)
    student, critic = copy.deepcopy(teacher).requires_grad_(True), Critic(teacher)
    real, held = t04.play(np.random.default_rng(999), 24, frames=24)
    first, held_t = to_model(real[:, :1], device), torch.tensor(held, device=device)

    def score(model, steps):
        torch.manual_seed(1)
        return t04.grade(to_frames(t04.dream(model, first, held_t, steps)), held)[0]

    slow = score(teacher, 20)
    print(f"teacher action score: {slow} with 20 steps, {score(teacher, STEPS)} with 4", flush=True)

    def rollout(model, start, action, grad):
        """Make 8 frames. Only the last step of each frame is trained, and the past is fixed."""
        video = start
        for f in range(1, action.shape[1]):
            new = torch.randn_like(start)
            t = torch.ones(action[:, : f + 1].shape, device=device)
            for i in range(STEPS):
                t[:, -1] = i / STEPS
                with torch.set_grad_enabled(grad and i == STEPS - 1):
                    past = torch.cat([video.detach(), new], 1)
                    v = model(past, t.clone(), action=action[:, : f + 1])[:, -1:]
                new = new + v / STEPS
            video = torch.cat([video, new], 1)
        return video

    def loss(model, average, step):
        rng = np.random.default_rng([args.seed, step])  # the same clips after a pause
        frames, moves = t04.play(rng, args.batch, frames=8)
        action = torch.tensor(moves, device=device)
        fake = rollout(model, to_model(frames[:, :1], device), action, grad=True)
        critic.learn(fake, {"action": action})
        return distribution_loss(
            fake, lambda x, t: teacher(x, t, action=action), critic.model, {"action": action}
        )

    def evaluate(average):
        value = score(average, STEPS)
        return {"action": value, "quality_kept": round(value / max(slow, 1e-3), 3)}

    also = [critic.model, critic.optimizer]
    return student, loss, evaluate, also, slow >= TEACHER_BAR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["dmd", "shortcut", "self-rollout"], default="dmd")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    add_run_options(parser)
    args = parser.parse_args()
    device = pick_device()
    torch.manual_seed(args.seed)
    make = self_rollout if args.method == "self-rollout" else whole_clip
    student, loss, evaluate, also, teacher_works = make(args, device)
    if not teacher_works:
        print(f"The teacher is below {TEACHER_BAR}: this run cannot pass", flush=True)

    def passed(scores):
        return teacher_works and scores["quality_kept"] >= 0.7

    _, scores, minutes = train(
        student,
        loss,
        args,
        evaluate,
        min(2.5, args.minutes),
        passed,
        lr=5e-5 if args.method != "shortcut" else 2e-4,
        name=f"t05-{args.method}",
        also=also,
    )
    print(f"passed={passed(scores)} minutes={minutes:.1f}")


if __name__ == "__main__":
    main()
