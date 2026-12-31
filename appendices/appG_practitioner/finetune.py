"""Fine-tune the open model Wan 2.1 on one graphics card. README.md explains each step.

python appendices/appG_practitioner/finetune.py practice clips/      # make free example clips
python appendices/appG_practitioner/finetune.py prepare clips/ clips.safetensors
python appendices/appG_practitioner/finetune.py train clips.safetensors runs/my-model
python appendices/appG_practitioner/finetune.py sample runs/my-model "a red ball, fast"

Add `--world` to `train` and `sample` for a model that looks only back and listens to buttons.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.config import WorldSettings
from flowworld.core.device import MemoryMeter, hardware, pick_device
from flowworld.core.estimate import estimate_training
from flowworld.core.reused import NotInstalled, load_reused
from flowworld.data.read_video import find_videos, read_video, save_video
from flowworld.flow.paths import mix
from flowworld.models.actions import led_by
from flowworld.train.diffusion_forcing import early_times, noisy_past_loss
from flowworld.train.lora import add_lora, small_file
from flowworld.world.batches import to_frames, to_model
from flowworld.world.clip import make_clip

PART = "wan21-t2v-1.3b"
FPS = 16  # the speed that Wan has learned
STYLE = "practice world: "  # new words for a new style, so that old words keep their meaning


def load(package, kind, folder, **options):
    return load_reused(PART, package, kind, subfolder=folder, **options)


def forget(*models):
    """Make room on the card before the next large model arrives."""
    del models
    gc.collect()
    torch.cuda.empty_cache()


# Step 1: clips


def practice(args):
    """Clips of the Practice World, with captions and buttons. They need no license."""
    args.clips.mkdir(parents=True, exist_ok=True)
    settings = WorldSettings(features=["actions"], size=args.height, frames=args.frames, fps=FPS)
    for seed in range(args.count):
        clip = make_clip(seed, settings.features, settings)
        path = args.clips / f"{seed:04}.mp4"
        save_video(path, clip.frames, FPS)
        path.with_suffix(".txt").write_text(STYLE + clip.caption, encoding="utf-8")
        made_by = led_by(torch.tensor(clip.actions)[None])[0].tolist()
        path.with_suffix(".buttons.txt").write_text(" ".join(map(str, made_by)), encoding="utf-8")
    print(f"{args.count} clips in {args.clips}. Look at some of them")


def read_words(texts, device):
    """What the text encoder of Wan says about each text: [N, 512, D], filled up with zeros."""
    tokens = load("transformers", "AutoTokenizer", "tokenizer")(
        texts, padding="max_length", max_length=512, truncation=True, return_tensors="pt"
    )
    reader = load("transformers", "UMT5EncoderModel", "text_encoder", dtype=torch.bfloat16)
    reader = reader.to(device).eval()
    with torch.no_grad():
        parts = zip(tokens.input_ids.split(1), tokens.attention_mask.split(1), strict=True)
        words = [
            (reader(ids.to(device), here.to(device)).last_hidden_state * here[..., None].to(device))
            for ids, here in parts
        ]
    words = torch.cat(words).cpu()
    del reader
    return words


def scales(autoencoder):
    """The average and the spread of each channel, as in chapter 07."""
    facts = autoencoder.config
    return (
        torch.tensor(facts.latents_mean).view(-1, 1, 1, 1),
        torch.tensor(facts.latents_std).view(-1, 1, 1, 1),
    )


@torch.no_grad()
def compress(autoencoder, frames):
    """Frames uint8 [F, H, W, 3] to latents [T, C, h, w]."""
    where = next(autoencoder.parameters())
    video = to_model(frames).movedim(1, 0)[None].to(where)  # Wan wants [B, C, F, H, W]
    middle, spread = scales(autoencoder)
    latent = autoencoder.encode(video).latent_dist.mode()[0].float().cpu()
    return ((latent - middle) / spread).movedim(0, 1)


@torch.no_grad()
def rebuild(autoencoder, latents):
    """The way back: latents [T, C, h, w] to frames uint8 [F, H, W, 3]."""
    where = next(autoencoder.parameters())
    middle, spread = scales(autoencoder)
    latent = latents.float().cpu().movedim(0, 1) * spread + middle
    return to_frames(autoencoder.decode(latent[None].to(where)).sample[0].movedim(0, 1))


def cut(path, args):
    """The first frames of a video in the wanted size, and its buttons. Or why it does not fit."""
    frames = read_video(path, args.height, FPS, square=False)[: args.frames]
    high, wide = frames.shape[1:3]
    if len(frames) < args.frames or wide < args.width or high < args.height:
        return f"too short or too narrow: {len(frames)} frames, {wide} x {high}"
    left = (wide - args.width) // 2
    buttons = path.with_suffix(".buttons.txt")
    pressed = buttons.read_text("utf-8").split() if buttons.exists() else ["0"] * args.frames
    if len(pressed) < args.frames:
        return f"only {len(pressed)} buttons for {args.frames} frames"
    pressed = torch.tensor([int(one) for one in pressed[: args.frames]])
    return np.ascontiguousarray(frames[:, :, left : left + args.width]), pressed


def prepare(args):
    """Compress all clips and texts once. The training needs neither encoder."""
    from open_model import by_latent

    device = pick_device(args.device)
    autoencoder = load("diffusers", "AutoencoderKLWan", "vae", torch_dtype=torch.float32)
    autoencoder = autoencoder.to(device).eval()
    texts, latents, buttons = [], [], []
    for path in find_videos(args.clips):
        found, caption = cut(path, args), path.with_suffix(".txt")
        if isinstance(found, str) or not caption.exists():
            print(f"left out {path.name}: {found if isinstance(found, str) else 'no caption'}")
            continue
        latents.append(compress(autoencoder, found[0]))
        buttons.append(by_latent(found[1]))
        texts.append(caption.read_text("utf-8").strip())
    if not texts:
        raise SystemExit(f"no usable clip in {args.clips}. Each video needs a .txt with a caption")
    save_video(args.out.with_suffix(".check.mp4"), rebuild(autoencoder, latents[0]), FPS)
    del autoencoder
    forget()
    words = read_words(["", *texts], device)
    parts = {"latents": torch.stack(latents), "buttons": torch.stack(buttons)}
    parts |= {"words": words[1:], "no_words": words[:1]}
    facts = {"texts": texts, "clips": len(texts), "frames": args.frames}
    save_checkpoint(args.out, parts, facts, data=str(args.clips))
    print(f"{len(texts)} clips in {args.out}. Compare the first one with its .check.mp4")


# Step 2: training


def load_model(args, device, world, rank, buttons, tables=None):
    """The open model with small add-on tables. With `world`, it also becomes a world model."""
    from open_model import OpenVideoModel, make_world

    kind = torch.bfloat16 if device.type == "cuda" else torch.float32
    wan = load("diffusers", "WanTransformer3DModel", "transformer", torch_dtype=kind).to(device)
    model = OpenVideoModel(wan)
    add_lora(wan, rank)
    if world:
        make_world(model, buttons)
    if tables:
        missing = model.load_state_dict(tables, strict=False)
        if missing.unexpected_keys:
            raise SystemExit("these tables belong to another model")
    return model


def train(args):
    """Only the new tables learn. They are saved every ten minutes, and at the end."""
    device, start = pick_device(args.device), time.monotonic()
    torch.manual_seed(args.seed)
    data, facts = load_checkpoint(args.data)
    out = args.out / "tables.safetensors"
    settings = {"rank": args.rank, "buttons": args.buttons, "world": args.world, "lr": args.lr}
    done, tables = 0, None
    if args.resume and out.exists():
        tables, old = load_checkpoint(out)
        done = old["settings"].pop("steps")
        if old["settings"] != settings:
            raise SystemExit(f"{out} was made with other settings: {old['settings']}")
    model = load_model(args, device, args.world, args.rank, args.buttons, tables).train()
    model.wan.enable_gradient_checkpointing()  # less memory, more time (chapter 08)
    learn = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learn, lr=args.lr, weight_decay=0.01)
    print(f"{hardware()} | {sum(w.numel() for w in learn) / 1e6:.1f} million weights learn")

    def loss_of_one_clip():
        one = torch.randint(len(data["latents"]), (1,))
        clip = data["latents"][one].to(device)
        # In one of ten steps, the model gets no text. The guidance needs this (chapter 03).
        words = data["no_words"] if torch.rand(()) < 0.1 else data["words"][one]
        words = words.to(device, model.wan.dtype)
        if args.world:
            hints = data["buttons"][one].to(device)
            return noisy_past_loss(lambda x, t, hints: model(x, t, words, hints), clip, hints)
        t = early_times(torch.Size([1]), device=device)  # more practice near the noise (chapter 12)
        x_t, velocity = mix(clip, torch.randn_like(clip), t)
        return (model(x_t, t, words) - velocity).square().mean()

    def save(steps):
        save_checkpoint(out, small_file(model), settings | {"steps": steps}, str(args.data))

    losses, ticks = [], [time.monotonic()]
    with MemoryMeter(device) as meter:
        for step in range(done + 1, args.steps + 1):
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_of_one_clip()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learn, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            ticks.append(time.monotonic())
            if len(ticks) == 9:  # the first steps are slower, so they do not count
                seconds = (ticks[-1] - ticks[3]) / 5
                print(estimate_training(seconds, args.steps - done, args.hours), flush=True)
            if step % 50 == 0:
                print(f"step {step}, loss {np.mean(losses[-50:]):.4f}", flush=True)
            if ticks[-1] - start > args.hours * 3600:
                print("The time is over")
                break
            if (ticks[-1] - ticks[0]) // 600 > (ticks[-2] - ticks[0]) // 600:
                save(step)
    save(step)
    report = {
        "hardware": hardware(),
        "steps": step,
        "minutes": round((time.monotonic() - start) / 60, 1),
        "peak_memory_gb": round(meter.peak_gb, 1),
        "clips": facts["settings"]["clips"],
        **settings,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


# Step 3: look at the result


def sample(args):
    """The same noise with and without your tables, so that you see what they have changed."""
    from open_model import by_latent, draw, next_frame

    device = pick_device(args.device)
    words = read_words(["", args.prompt], device)
    forget()
    tables, facts = load_checkpoint(args.model / "tables.safetensors")
    settings = facts["settings"]
    shape = ((args.frames - 1) // 4 + 1, 16, args.height // 8, args.width // 8)
    noise = torch.randn(1, *shape, generator=torch.Generator().manual_seed(args.seed)).to(device)
    made = {}
    for name, extra in (("before", None), ("after", tables)):
        world = settings["world"] and extra is not None
        model = load_model(args, device, world, settings["rank"], settings["buttons"], extra).eval()
        no_words, with_words = words.to(device, model.wan.dtype).split(1)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            if world:
                pressed = [int(one) for one in args.pressed.split()] or [0]
                pressed = (pressed * args.frames)[: args.frames]
                hints = by_latent(torch.tensor(pressed)).to(device)[None]
                clip = noise[:, :0]
                for i in range(shape[0]):
                    clip = next_frame(
                        model, clip, with_words, hints[:, : i + 1], noise[:, i : i + 1]
                    )
            else:
                clip = draw(model, noise, with_words, no_words)
        made[name] = clip[0].cpu()
        del model
        forget()
    autoencoder = load("diffusers", "AutoencoderKLWan", "vae", torch_dtype=torch.float32)
    autoencoder = autoencoder.to(device).eval()
    for name, latents in made.items():
        save_video(args.model / f"{name}.mp4", rebuild(autoencoder, latents), FPS)
    print(f"Compare before.mp4 and after.mp4 in {args.model}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)

    def command(job, *places):
        one = commands.add_parser(job.__name__, help=job.__doc__.splitlines()[0])
        for place in places:
            one.add_argument(place, type=str if place == "prompt" else Path)
        one.set_defaults(job=job)
        one.add_argument("--device", default="auto")
        one.add_argument("--seed", type=int, default=0)
        return one

    makes = command(practice, "clips")
    makes.add_argument("--count", type=int, default=40)
    cuts = command(prepare, "clips", "out")
    draws = command(sample, "model", "prompt")
    draws.add_argument("--pressed", default="0", help='buttons for a world, such as "4 4 4 1 1"')
    for one in (makes, cuts, draws):
        one.add_argument("--height", type=int, default=480)
        one.add_argument("--width", type=int, default=480)
        one.add_argument("--frames", type=int, default=33, help="1, 5, 9, ... at 16 per second")
    trains = command(train, "data", "out")
    trains.add_argument("--world", action="store_true", help="look only back, and use buttons")
    trains.add_argument("--buttons", type=int, default=6, help="how many buttons there are")
    trains.add_argument("--rank", type=int, default=16, help="size of the add-on tables")
    trains.add_argument("--steps", type=int, default=2000)
    trains.add_argument("--lr", type=float, default=1e-4)
    trains.add_argument("--hours", type=float, default=6, help="stop after this time")
    trains.add_argument("--resume", action="store_true", help="go on from the saved tables")
    args = parser.parse_args(argv)
    if getattr(args, "frames", 1) % 4 != 1:
        parser.error("--frames must be 1, 5, 9, 13, ...")
    if getattr(args, "height", 16) % 16 or getattr(args, "width", 16) % 16:
        parser.error("--height and --width must be multiples of 16")
    try:
        args.job(args)
    except NotInstalled as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
