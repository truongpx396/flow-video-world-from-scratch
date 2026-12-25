"""Throwaway code shared by the trials: one small video transformer and a training loop.

It moves into no chapter. Shapes: clips are [B, T, 3, S, S] in -1..1, flow time is [B, T],
0 is noise and 1 is data, and the model predicts data - noise.
"""

import copy
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("TRIAL_RUNS", ROOT / "runs" / "trials"))
SAVE_EVERY = 5  # minutes
BATTERY_LIMIT = 50


def battery_low() -> bool:
    """True on a Mac that runs on battery with less than the limit left."""
    if sys.platform != "darwin":
        return False
    text = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True)
    left = re.search(r"(\d+)%", text)
    return "Battery Power" in text and bool(left) and int(left[1]) < BATTERY_LIMIT


def waves(positions, width):
    """Rotary angles for positions [N, axes]. Each axis gets an equal share of the width."""
    axes = positions.shape[1]
    sizes = [width // 2 // axes] * axes
    sizes[0] += width // 2 - sum(sizes)
    parts = [positions[:, i : i + 1] / 100 ** (torch.arange(n) / n) for i, n in enumerate(sizes)]
    angles = torch.cat(parts, 1)
    return torch.stack([angles.cos(), angles.sin()])


def turn(x, wave):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * wave[0] - b * wave[1], a * wave[1] + b * wave[0]], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q, self.kv = nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, other, wave_x, wave_other, mask=None):
        def split(y):
            return y.view(y.shape[0], y.shape[1], self.heads, -1).transpose(1, 2)

        q, (k, v) = split(self.q(x)), map(split, self.kv(other).chunk(2, -1))
        y = F.scaled_dot_product_attention(turn(q, wave_x), turn(k, wave_other), v, attn_mask=mask)
        return self.out(y.transpose(1, 2).flatten(2))


class Block(nn.Module):
    """Attention, then a small network. Both are shifted and scaled by the condition."""

    def __init__(self, width, heads):
        super().__init__()
        self.attention = Attention(width, heads)
        self.net = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.offset = nn.Parameter(torch.zeros(6, width))

    def forward(self, x, c, wave, mask=None):
        """`c` is [B, N or 1, 6, width]."""
        a = (c + self.offset).unbind(-2)
        y = F.layer_norm(x, x.shape[-1:]) * (1 + a[0]) + a[1]
        x = x + a[2] * self.attention(y, y, wave, wave, mask)
        return x + a[5] * self.net(F.layer_norm(x, x.shape[-1:]) * (1 + a[3]) + a[4])


class VideoModel(nn.Module):
    """Whole-clip or causal, with optional class labels, actions, and a linked sound stream."""

    def __init__(
        self,
        width=192,
        depth=6,
        heads=6,
        patch=4,
        frames=16,
        size=32,
        attention="split",
        causal=False,
        labels=0,
        actions=0,
        sound=0,
        jumps=False,
    ):
        super().__init__()
        self.patch, self.frames, self.grid = patch, frames, size // patch
        self.attention, self.causal = attention, causal
        self.inp = nn.Linear(3 * patch**2, width)
        self.out = nn.Linear(width, 3 * patch**2)
        self.clock = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.jump = nn.Linear(128, width) if jumps else None
        self.shape = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.label = nn.Embedding(labels + 1, width) if labels else None  # the last one: no label
        self.action = nn.Embedding(actions, width) if actions else None
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        for layer in (self.shape[1], self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if self.jump:
            nn.init.zeros_(self.jump.weight)
            nn.init.zeros_(self.jump.bias)
        for table in (self.label, self.action):  # small, or the gates open too fast (see README)
            if table:
                nn.init.normal_(table.weight, std=0.02)

        head = width // heads
        t, g = torch.arange(frames).float(), torch.arange(self.grid).float()
        yx = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2)
        tyx = torch.stack(torch.meshgrid(t, g, g, indexing="ij"), -1).view(-1, 3)
        self.register_buffer("wave_space", waves(yx, head), persistent=False)
        self.register_buffer("wave_time", waves(t[:, None], head), persistent=False)
        self.register_buffer("wave_all", waves(tyx, head), persistent=False)
        past = torch.ones(frames, frames, dtype=torch.bool).tril()
        self.register_buffer("past", past, persistent=False)

        self.sound = sound  # values per sound token. There are 4 tokens per frame
        if sound:
            self.sound_in, self.sound_out = nn.Linear(sound, width), nn.Linear(width, sound)
            nn.init.zeros_(self.sound_out.weight)
            nn.init.zeros_(self.sound_out.bias)
            pairs = range(depth // 2)
            self.sound_blocks = nn.ModuleList(Block(width, heads) for _ in pairs)
            self.see = nn.ModuleList(Attention(width, heads) for _ in pairs)  # sound looks at video
            self.hear = nn.ModuleList(Attention(width, heads) for _ in pairs)  # and the other way
            for link in (*self.see, *self.hear):
                nn.init.zeros_(link.out.weight)
                nn.init.zeros_(link.out.bias)
            s = torch.arange(frames * 4) / 4  # sound positions, counted in frames
            self.register_buffer("wave_sound", waves(s[:, None], head), persistent=False)
            frame_v, frame_s = torch.arange(frames), torch.arange(frames * 4) // 4
            for name, q, k in (("ss", frame_s, frame_s), ("sv", frame_s, frame_v)):
                self.register_buffer(f"past_{name}", q[:, None] >= k[None], persistent=False)
            tokens = frame_v.repeat_interleave(self.grid**2)
            self.register_buffer("past_vs", tokens[:, None] >= frame_s[None], persistent=False)
            wave = self.wave_time[:, :, None].expand(-1, -1, self.grid**2, -1).flatten(1, 2)
            self.register_buffer("wave_tokens", wave.clone(), persistent=False)

    def condition(self, t, label, action, jump):
        """[B, T, 6, width]: flow time, and what the learner asks for, for each frame."""

        def encode(x):
            speeds = torch.exp(-math.log(1e4) * torch.arange(64, device=x.device) / 64)
            angles = 1000 * x[..., None] * speeds
            return torch.cat([angles.cos(), angles.sin()], -1)

        c = self.clock(encode(t))
        if self.jump is not None:
            c = c + self.jump(encode(torch.zeros_like(t) if jump is None else jump))
        if self.label is not None:
            none = torch.full(t.shape[:1], self.label.num_embeddings - 1, device=t.device)
            c = c + self.label(none if label is None else label)[:, None]
        if self.action is not None:
            c = c + self.action(action)
        return self.shape(c).unflatten(-1, (6, -1))

    def forward(self, x, t, label=None, action=None, jump=None, sound=None):
        b, frames, _, size, _ = x.shape
        p, g = self.patch, self.grid
        n = g * g
        x = x.view(b, frames, 3, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6).flatten(4).flatten(2, 3)
        x = self.inp(x)  # [B, T, n, width]
        c = self.condition(t, label, action, jump)
        mask = self.past[:frames, :frames] if self.causal else None
        s = self.sound_in(sound) if sound is not None else None
        for i, block in enumerate(self.blocks):
            if self.attention == "full":
                tokens = c.repeat_interleave(n, 1)
                x = block(x.flatten(1, 2), tokens, self.wave_all).view(b, frames, n, -1)
            elif i % 2 == 0:
                x = block(x.flatten(0, 1), c.flatten(0, 1)[:, None], self.wave_space)
                x = x.view(b, frames, n, -1)
            else:
                y = x.transpose(1, 2).flatten(0, 1)
                y = block(y, c.repeat_interleave(n, 0), self.wave_time[:, :frames], mask)
                x = y.view(b, n, frames, -1).transpose(1, 2)
                if s is not None:
                    x, s = self.link(i // 2, x, s, c, mask is not None)
        x = self.out(F.layer_norm(x, x.shape[-1:]))
        x = x.view(b, frames, g, g, 3, p, p).permute(0, 1, 4, 2, 5, 3, 6)
        x = x.reshape(b, frames, 3, size, size)
        return x if s is None else (x, self.sound_out(F.layer_norm(s, s.shape[-1:])))

    def link(self, i, x, s, c, causal):
        """One layer of the sound stream, then each stream looks at the other."""
        s = self.sound_blocks[i](
            s, c.repeat_interleave(4, 1), self.wave_sound, self.past_ss if causal else None
        )
        flat = x.flatten(1, 2)
        ns, nv = F.layer_norm(s, s.shape[-1:]), F.layer_norm(flat, flat.shape[-1:])
        # Sound looks at the video tokens of its own moment and place-free summary of each frame.
        summary = nv.view(*x.shape).mean(2)
        look = self.see[i](
            ns, summary, self.wave_sound, self.wave_time, self.past_sv if causal else None
        )
        listen = self.hear[i](
            nv, ns, self.wave_tokens, self.wave_sound, self.past_vs if causal else None
        )
        return x + listen.view(*x.shape), s + look


def to_model(frames, device):
    """uint8 [B, T, H, W, 3] to floats in -1..1 with shape [B, T, 3, H, W]."""
    x = torch.as_tensor(np.asarray(frames)).to(device).float()
    return x.permute(0, 1, 4, 2, 3) / 127.5 - 1


def to_frames(x):
    """The way back."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.permute(0, 1, 3, 4, 2).cpu().numpy()


def flow_times(shape, device):
    """Training times: mostly in the middle, where the work is hardest."""
    return torch.sigmoid(torch.randn(shape, device=device))


def mix(x, t):
    """Noisy input and target for flow matching. `t` has one value per clip or per frame."""
    noise = torch.randn_like(x)
    t = t.view(*t.shape, *[1] * (x.dim() - t.dim()))
    return (1 - t) * noise + t * x, x - noise


def add_run_options(parser):
    """Options that let a long run continue in another session."""
    parser.add_argument(
        "--resume", action="store_true", help="continue the saved run, or start if there is none"
    )
    parser.add_argument(
        "--session-minutes",
        type=float,
        default=math.inf,
        help="pause after this time. Run the same command with --resume to continue",
    )


def get_random(device):
    """The state of all random numbers that training uses."""
    state = {"cpu": torch.get_rng_state()}
    if device.type != "cpu":
        state[device.type] = getattr(torch, device.type).get_rng_state()
    return state


def set_random(state, device):
    """The way back. A run that moved to another kind of device keeps only the CPU state."""
    torch.set_rng_state(state["cpu"])
    if device.type != "cpu" and device.type in state:
        getattr(torch, device.type).set_rng_state(state[device.type])


def write_safely(path, write):
    """Write to a temporary file first, so that a stopped run never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def open_folder(name, resume):
    """The folder of a run. Starting again keeps the earlier run under another name."""
    folder = RUNS / name
    if folder.exists() and not resume:
        number = 1
        while (RUNS / f"{name}-old-{number}").exists():
            number += 1
        folder.rename(RUNS / f"{name}-old-{number}")
        print(f"The earlier run is now in {name}-old-{number}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def machine(device):
    """The name of the chip, for the record."""
    if device.type == "cuda":
        return torch.cuda.get_device_name()
    return f"{platform.machine()} {device.type}"


def train(
    model,
    make_loss,
    args,
    evaluate,
    every,
    passed,
    lr=1e-3,
    name="trial",
    also=(),
    clock=time.monotonic,
    make_optimizer=None,
):
    """Train until the bar is met twice in a row, the time is over, or the battery is low.

    `args` holds minutes, resume, and session_minutes. All other entries must stay the same when
    a run continues. `also` lists other things that learn, such as a second model and its
    optimizer. `make_optimizer(model, lr=...)` replaces AdamW. The clock stands still while a
    laptop sleeps.
    Returns (moving average of the model, last scores, minutes of training).
    """
    minutes, device = args.minutes, next(model.parameters()).device
    settings = {k: v for k, v in vars(args).items() if k not in ("resume", "session_minutes")}
    folder = open_folder(name, args.resume)
    average = copy.deepcopy(model).requires_grad_(False)
    if make_optimizer:
        optimizer = make_optimizer(model, lr=lr)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01
        )
    parts = [model, average, optimizer, *also]
    earlier, step, good, due, scores = 0.0, 0, 0, every, {}
    if args.resume and (folder / "resume.pt").exists():
        saved = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise SystemExit(f"Cannot continue {name}: it was started with {saved['settings']}")
        for part, state in zip(parts, saved["parts"], strict=True):
            part.load_state_dict(state)
        set_random(saved["random"], device)
        earlier, step, good, due = (saved[k] for k in ("spent", "step", "good", "due"))
        scores = saved["scores"]
        if saved["done"]:
            print(f"{name} is already finished", flush=True)
            return average, scores, earlier
        print(f"Continuing {name} after step {step}, {earlier:.1f} minutes", flush=True)

    def save(spent, done):
        state = {
            "parts": [part.state_dict() for part in parts],
            "random": get_random(device),
            "settings": settings,
            **{"spent": spent, "step": step, "good": good, "due": due, "scores": scores},
            "done": done,
        }
        write_safely(folder / "resume.pt", lambda path: torch.save(state, path))
        facts = {
            **{"name": name, "finished": done, "passed": bool(scores) and bool(passed(scores))},
            **{"step": step, "minutes": round(spent, 2), "scores": scores, "settings": settings},
            "seconds_per_step": round(60 * spent / step, 4),
            **{"machine": machine(device), "torch": torch.__version__},
        }
        write_safely(folder / "summary.json", lambda p: p.write_text(json.dumps(facts, indent=2)))

    start, last_save = clock(), earlier
    while True:
        spent = earlier + (clock() - start) / 60
        for group in optimizer.param_groups:  # warm up, then slow down during the last 30%
            left = max(0.0, 1 - spent / minutes)
            group["lr"] = lr * min(1, (step + 1) / 200, max(0.05, left / 0.3))
        loss = make_loss(model, average, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        keep = min(0.999, step / (step + 20))
        with torch.no_grad():
            ours, theirs = list(average.parameters()), list(model.parameters())
            torch._foreach_lerp_(ours, theirs, 1 - keep)
        over = spent >= minutes
        pause = spent - earlier >= args.session_minutes
        if spent >= due or over or pause:
            due = spent + every
            random = get_random(device)  # scoring must not change the training
            scores = evaluate(average)
            set_random(random, device)
            facts = {"step": step, "minutes": round(spent, 2), "loss": round(loss.item(), 4)}
            row = json.dumps({**facts, **scores})
            print(row, flush=True)
            with open(folder / "log.jsonl", "a", encoding="utf-8") as log:
                log.write(row + "\n")
            write_safely(folder / "model.pt", lambda path: torch.save(average.state_dict(), path))
            good = good + 1 if passed(scores) else 0
            low = battery_low()
            done = over or good >= 2
            save(spent, done)
            last_save = spent
            if low and not done:
                print(f"Battery below {BATTERY_LIMIT}%: paused", flush=True)
            if (pause or low) and not done:
                print("PAUSED. Run the same command with --resume to continue", flush=True)
            if done or pause or low:
                return average, scores, spent
        elif spent - last_save >= SAVE_EVERY:
            save(spent, False)
            last_save = spent
