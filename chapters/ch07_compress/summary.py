"""Generated from chapters/ch07_compress/main.py. Edit that file instead.

Run: python chapters/ch07_compress/summary.py --config chapters/ch07_compress/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.world.batches import caption_batch, clip_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score, score_asked


import torch
from torch import nn


def conv(before, after, stride=1):
    """A window of 3 x 3 pixels, a normal size, and a bend. A stride of 2 halves the frame."""
    window = nn.Conv2d(before, after, 3, stride, padding=1)
    return nn.Sequential(window, nn.GroupNorm(8, after), nn.SiLU())


class FrameAutoencoder(nn.Module):
    """Shrinks each frame alone: [.., 3, H, W] becomes [.., channels, H / 4, W / 4]."""

    def __init__(self, width=32, channels=4):
        super().__init__()
        w = width
        self.shrink = nn.Sequential(
            conv(3, w), conv(w, 2 * w, 2), conv(2 * w, 4 * w, 2), conv(4 * w, 4 * w),
            nn.Conv2d(4 * w, channels, 3, padding=1),
        )  # fmt: skip
        self.rebuild = nn.Sequential(
            conv(channels, 4 * w), conv(4 * w, 4 * w), nn.Upsample(scale_factor=2),
            conv(4 * w, 2 * w), nn.Upsample(scale_factor=2), conv(2 * w, w),
            nn.Conv2d(w, 3, 3, padding=1),
        )  # fmt: skip
        nn.init.zeros_(self.rebuild[-1].weight)  # the first guess of the decoder is all black
        nn.init.constant_(self.rebuild[-1].bias, -1)
        self.register_buffer("middle", torch.zeros(channels, 1, 1))  # section 4 explains these
        self.register_buffer("spread", torch.ones(channels, 1, 1))

    def encode(self, clips):
        """Clips or pictures to latents in a normal range."""
        latents = self.shrink(clips.flatten(0, -4)).unflatten(0, clips.shape[:-3])
        return (latents - self.middle) / self.spread

    def decode(self, latents):
        """Latents back to clips or pictures."""
        latents = latents * self.spread + self.middle
        return self.rebuild(latents.flatten(0, -4)).unflatten(0, latents.shape[:-3])


def rebuild_loss(model, frames, noise=0.05, size=1e-4):
    """How much is lost when we shrink frames [N, 3, H, W], add noise, and rebuild them."""
    latents = model.shrink(frames)
    rebuilt = model.rebuild(latents + noise * torch.randn_like(latents))
    miss = rebuilt - frames
    return miss.abs().mean() + miss.square().mean() + size * latents.square().mean()


def train_autoencoder(model, make_frames, steps, lr=2e-3):
    """Train on fresh frames [N, 3, H, W]. Then measure the range of the latents."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 5 * (1 - step / steps))
        loss = rebuild_loss(model, make_frames())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no single step may be huge
        optimizer.step()
    set_normal_range(model, make_frames())
    return loss.item()


@torch.no_grad()
def set_normal_range(model, frames):
    """Measure the latents, so that `encode` gives an average of 0 and a spread of 1."""
    latents = model.shrink(frames)
    model.middle.copy_(latents.mean((0, 2, 3)).view(-1, 1, 1))
    model.spread.copy_(latents.std((0, 2, 3)).view(-1, 1, 1))


import hashlib

import torch

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint


def fingerprint(model):
    """A short text that changes if any weight of the model changes."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode() + value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


@torch.no_grad()
def save_latents(path, autoencoder, make_batch, count, data):
    """Compress at least `count` clips and save them with their labels."""
    latents, labels, saved = [], [], 0
    while saved < count:
        clips, label = make_batch()
        latents.append(autoencoder.encode(clips).to("cpu", torch.float16))
        labels.append(label.cpu())
        saved += len(clips)
    tensors = {"latents": torch.cat(latents)[:count], "labels": torch.cat(labels)[:count]}
    save_checkpoint(path, tensors, {"autoencoder": fingerprint(autoencoder)}, data)


class LatentCache:
    """Random batches of saved latents. Refuses latents of another autoencoder."""

    def __init__(self, path, autoencoder, device="cpu"):
        tensors, facts = load_checkpoint(path)
        if facts["settings"]["autoencoder"] != fingerprint(autoencoder):
            raise ValueError(f"{path} was made by another autoencoder. Make it again")
        self.latents, self.labels, self.device = tensors["latents"], tensors["labels"], device

    def batch(self, count):
        """Latents [B, T, C, H, W] and labels [B]."""
        chosen = torch.randint(len(self.latents), (count,))
        return self.latents[chosen].to(self.device).float(), self.labels[chosen].to(self.device)


from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.estimate import seconds_per_step
from flowworld.data.latent_cache import LatentCache, save_latents
from flowworld.flow.paths import flow_loss
from flowworld.models.frame_autoencoder import FrameAutoencoder, train_autoencoder
from flowworld.models.video_dit import VideoDiT


def make_autoencoder(world, steps, channels, device):
    """Train an autoencoder on clips with several objects."""
    crowd = WorldSettings(features=["collisions"], size=world.size, frames=4)
    model = FrameAutoencoder(channels=channels).to(device)
    train_autoencoder(model, lambda: caption_batch(16, crowd, device)[0].flatten(0, 1), steps)
    return model


@torch.no_grad()
def score_rebuilt(model, world, device):
    """Shrink and rebuild 24 new clips with several objects, and score them."""
    crowd, rows = WorldSettings(["collisions"], world.size, world.frames), []
    for seed in range(24):
        clip = make_clip(seed, crowd.features, crowd)
        frames = to_model(clip.frames, device)
        rows.append(score(to_frames(model.decode(model.encode(frames))), clip))
    return {f"rebuilt_{name}": float(np.mean([row[name] for row in rows])) for name in rows[0]}


def compare_sizes(config, device):
    """The `shape` score of rebuilt clips with 1, 4, and 16 numbers per place."""
    scores = {}
    for channels in (1, 4, 16):
        model = make_autoencoder(config.world, config.train.steps // 10, channels, device)
        rebuilt = score_rebuilt(model, config.world, device)
        scores[f"shape_with_{channels}"] = rebuilt["rebuilt_shape"]
    return scores


def pixels_step_time(latent_model, pixel_model, latents, clips):
    """How many times longer a training step takes on pixels than on latents."""
    seconds = []
    for model, data in ((pixel_model, clips), (latent_model, latents)):

        def one_step(model=model, data=data):
            loss = flow_loss(model, data)
            loss.backward()
            loss.item()

        seconds.append(seconds_per_step(one_step))
    return seconds[0] / seconds[1]


from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.samplers import generate
from flowworld.train.loop import train
from flowworld.world.batches import LABELS


def prepare(run, config, device):
    """The trained autoencoder, and a cache with a clip for every second training step."""
    path, steps = run.folder / "autoencoder.safetensors", config.train.steps
    if path.exists():
        autoencoder = FrameAutoencoder().to(device)
        autoencoder.load_state_dict(load_checkpoint(path)[0])
    else:
        print("Training the autoencoder ...")
        autoencoder = make_autoencoder(config.world, steps // 10, 4, device)
        save_checkpoint(path, autoencoder.state_dict(), {"channels": 4}, "practice-world-1")
    latents = run.folder / "latents.safetensors"
    if not latents.exists():
        print("Compressing clips ...")
        batch = lambda: clip_batch(16, config.world, device)  # noqa: E731
        save_latents(latents, autoencoder, batch, steps // 2, "practice-world-1")
    return autoencoder, LatentCache(latents, autoencoder, device)


def make_models(config, device):
    """The video model for latents, and one of the same size for pixels."""
    size, world = config.model, config.world
    shared = {"width": size.width, "depth": size.depth, "heads": size.heads}
    shared |= {"frames": world.frames, "attention": size.attention}
    latent = VideoDiT(**shared, size=world.size // 4, patch=size.patch, channels=4)
    return latent.to(device), VideoDiT(**shared, size=world.size, patch=4).to(device)


def run_chapter(argv):
    """Train an autoencoder, save latents, train on them, and score the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch07", device=device, resume=resume, data="practice-world-1")
    autoencoder, cache = prepare(run, config, device)
    model, pixel_model = make_models(config, device)
    wishes = torch.arange(48, device=device) % len(LABELS)
    shape = (48, *cache.latents.shape[1:])
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        latents, label = cache.batch(config.train.batch)
        return label_loss(model, latents, label, config.flow.time_sampling)

    def draw():
        latents = generate(guided(model, wishes, config.flow.guidance), noise, config.flow.steps)
        with torch.no_grad():
            return to_frames(autoencoder.decode(latents))

    def show(step, loss):
        clips = draw()
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], 4, scale=2))
        scores = score_asked(clips, wishes.cpu())
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    train(run, model, make_loss, show)
    clips = draw()
    save_gif(run.samples / "movie.gif", grid(clips[:12], 4, scale=2))
    scores = score_asked(clips, wishes.cpu()) | score_rebuilt(autoencoder, config.world, device)
    scores |= compare_sizes(config, device)
    pixels = clip_batch(4, config.world, device)[0]
    scores["pixels_step_time"] = pixels_step_time(model, pixel_model, cache.batch(4)[0], pixels)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
