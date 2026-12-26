"""`flowworld plan --hours 24 --gpu rtx4090`: turn a budget into a training plan."""

import argparse

import torch

from flowworld.core.budget import (
    GPUS,
    HIGH,
    LOW,
    SHARE,
    TOKENS_PER_WEIGHT,
    VIEWS,
    Clips,
    Gpu,
    Plan,
    find_gpu,
    make_plan,
    published_sizes,
    training_work,
)
from flowworld.core.device import hardware, pick_device, total_memory_gb
from flowworld.core.estimate import in_words, seconds_per_step
from flowworld.core.run import guarded


def measure_this_computer(device=None) -> Gpu:
    """Train a small model for some steps, and see how fast this computer really is."""
    from flowworld.models.video_dit import VideoDiT

    device, clips = device or pick_device(), Clips(frames=16, patches=64)
    model = VideoDiT(width=192, depth=6, heads=6, patch=4, frames=16, size=32).to(device)
    x, t = torch.randn(4, 16, 3, 32, 32, device=device), torch.rand(4, device=device)

    def step():
        loss = model(x, t).square().mean()
        loss.backward()
        loss.item()  # wait until the chip has finished

    seconds = seconds_per_step(step)
    speed = training_work(192, 6, clips, len(x)) / seconds / 1e12
    if device.type == "cuda":
        memory = torch.cuda.get_device_properties(device).total_memory / 1024**3
    else:
        memory = total_memory_gb()
    return Gpu(f"{hardware()}, {device.type}, measured", speed, memory, "this computer")


def describe(plan: Plan, args, share: float) -> str:
    """The plan as text: first the answer, then everything that it stands on."""
    clips, work = plan.clips, training_work(plan.width, plan.depth, plan.clips, 1)
    total = work * plan.steps * plan.batch
    others = ", ".join(f"{n / 1e6:.0f} ({what})" for what, n in published_sizes(total).items())
    speed = f"{plan.gpu.tflops:.3g}"
    cost = f"US${plan.cost_usd:.2f}" if args.usd_per_hour else "not asked. Add --usd-per-hour"
    lines = [
        f"Plan for {args.hours:g} hours on {plan.gpu.name}",
        "",
        f"  Model        {plan.weights / 1e6:.1f} million weights "
        f"(width {plan.width}, {plan.depth} blocks)",
        f"  Data         {plan.different_clips:,} different clips, {plan.disk_gb:.1f} GB on disk",
        f"  Training     {plan.steps:,} steps with {plan.batch} clips each",
        f"  Time         {in_words(60 * plan.hours)}",
        f"  Memory       {plan.memory_gb:.1f} of {plan.gpu.memory_gb:.0f} GB",
        f"  Cost         {cost}",
        "",
        "This plan assumes:",
        f"  - A clip has {clips.frames} frames with {clips.patches} tokens each.",
    ]
    if plan.gpu.source == "this computer":
        lines.append(
            f"  - The speed stays as we have just measured it: {speed} TFLOPS in training."
        )
    else:
        lines.append(f"  - The training reaches {share:.0%} of the speed on paper, {speed} TFLOPS.")
        lines.append(
            f"    With {LOW:.0%}, it takes {in_words(60 * plan.slow_hours)}. "
            f"With {HIGH:.0%}, it takes {in_words(60 * plan.quick_hours)}."
        )
    lines += [
        f"  - Each weight sees {args.tokens_per_weight:g} video tokens. This is not tested yet.",
        f"  - Each clip is seen {VIEWS} times, always with new noise.",
        "  - The time is for one training. Tests, failed runs, and the autoencoder come on top.",
        "",
        f"For comparison: two papers suggest these sizes for the same work, in millions: {others}.",
        "Before you start, time some real steps. They are worth more than this plan.",
    ]
    return "\n".join(lines)


def show(args) -> None:
    this = args.gpu.lower() == "this"
    gpu = measure_this_computer() if this else find_gpu(args.gpu)
    share = args.share or (1.0 if this else SHARE)  # a measured speed is already the real one
    clips = Clips(args.frames, args.patches)
    plan = make_plan(
        args.hours, gpu, clips, share, args.tokens_per_weight, args.usd_per_hour, args.weights
    )
    print(describe(plan, args, share))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flowworld plan", description=__doc__)
    parser.add_argument("--hours", type=float, required=True, help="how long the card may work")
    parser.add_argument("--gpu", required=True, help=f"{', '.join(GPUS)}, or `this` to measure")
    parser.add_argument("--usd-per-hour", type=float, default=0.0, help="price of a rented card")
    parser.add_argument("--weights", type=float, help="a size that you wish for, such as 1e8")
    parser.add_argument("--frames", type=int, default=32, help="frames per clip")
    parser.add_argument("--patches", type=int, default=64, help="tokens per frame")
    parser.add_argument("--share", type=float, help="reached part of the speed on paper, 0 to 1")
    parser.add_argument("--tokens-per-weight", type=float, default=TOKENS_PER_WEIGHT)
    args = parser.parse_args(argv)
    return guarded(lambda: show(args))
