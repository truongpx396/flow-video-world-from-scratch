"""Generated from chapters/ch18_many_gpus/main.py. Edit that file instead.

Run: python chapters/ch18_many_gpus/summary.py --config chapters/ch18_many_gpus/configs/smoke.toml
"""

import copy
import os
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flowworld.flow.paths import mix, pick_times
from flowworld.models.dit import from_patches, to_patches
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import clip_batch


def together(job, *args, workers=2):
    """Start `job` in several workers. Returns the answer of each one."""
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(_start, (workers, folder, job, args), nprocs=workers)
        files = [Path(folder) / f"answer{number}.pt" for number in range(workers)]
        return [torch.load(file, map_location="cpu") for file in files]


def _start(number, workers, folder, job, args):
    """The life of one worker: meet the others, do the job, and save the answer."""
    cards = dist.is_nccl_available() and torch.cuda.device_count() >= workers
    if cards:
        torch.cuda.set_device(number)
    else:
        torch.set_num_threads(1)  # so that the workers do not fight for the processor
        if sys.platform != "win32":  # talk only inside this computer
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    place = dist.FileStore(str(Path(folder) / "meeting_point"), workers)
    dist.init_process_group("nccl" if cards else "gloo", store=place, rank=number,
                            world_size=workers, timeout=timedelta(minutes=5))  # fmt: skip
    try:
        own = [x.to(home()) if hasattr(x, "to") else x for x in copy.deepcopy(args)]
        torch.save(job(*own), Path(folder) / f"answer{number}.pt")
    finally:
        dist.destroy_process_group()


def home():
    """Where this worker calculates: on its own card, or on the processor."""
    return torch.device("cuda" if dist.get_backend() == "nccl" else "cpu")


def average(numbers):
    """Each worker takes one number of the list, and all find the average."""
    total = torch.tensor([float(numbers[dist.get_rank()])], device=home())
    dist.all_reduce(total)  # add up
    return total.item() / dist.get_world_size()


def average_gradients(model):
    """Every worker gets the average of all gradients. One long message is faster than many."""
    gradients = [weights.grad for weights in model.parameters() if weights.grad is not None]
    message = torch.cat([gradient.flatten() for gradient in gradients])
    dist.all_reduce(message)
    message /= dist.get_world_size()
    parts = message.split([gradient.numel() for gradient in gradients])
    for gradient, part in zip(gradients, parts, strict=True):
        gradient.copy_(part.view_as(gradient))


def my_part(*batch):
    """Each worker takes every second example, starting with its own number."""
    number, workers = dist.get_rank(), dist.get_world_size()
    return [x[number::workers].to(home()) for x in batch]


def teach_together(model, batches, lr=0.1):
    """Practice with batches of (x_t, t, labels, way). Returns the final weights."""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)  # plain gradient steps
    for batch in batches:
        x_t, t, labels, way = my_part(*batch)
        loss = (model(x_t, t, labels) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        average_gradients(model)
        optimizer.step()
    return [weights.detach().cpu() for weights in model.parameters()]


def efficiency(alone_ms, work_ms, talk_ms, workers):
    """100% means: `workers` cards are exactly `workers` times as fast."""
    return alone_ms / (work_ms + talk_ms) / workers


def first_half(model, x_t, t, labels):
    """Worker 0: from the noisy pictures to the middle of the model, and later the way back."""
    condition = model.describe(t, labels)[:, None]
    x = model.enter(to_patches(x_t, model.patch)) + model.places
    for block in model.blocks:
        x = block(x, condition)
    message = torch.cat([condition, x], dim=1)  # the condition travels as one more token
    dist.send(message.detach(), dst=1)
    gradient = torch.empty_like(message)
    dist.recv(gradient, src=1)
    message.backward(gradient)  # continue the way back where worker 1 stopped


def second_half(model, x_t, way):
    """Worker 1: from the middle of the model to the loss. Returns the loss."""
    count, width = len(model.places) + 1, model.places.shape[1]
    message = torch.empty(len(x_t), count, width, device=x_t.device)
    dist.recv(message, src=0)
    message.requires_grad_()  # we want to know what worker 0 should change
    condition, x = message[:, :1], message[:, 1:]
    for block in model.blocks:
        x = block(x, condition)
    answer = from_patches(model.leave(model.norm(x)), model.patch, *x_t.shape[-2:])
    loss = (answer - way).square().mean()
    loss.backward()
    dist.send(message.grad, dst=0)
    return loss.item()


def gradients_in_halves(model, x_t, t, labels, way):
    """One step with half a model in each worker. Returns the gradients that a worker has."""
    number, middle = dist.get_rank(), len(model.blocks) // 2
    model.blocks = model.blocks[:middle] if number == 0 else model.blocks[middle:]
    if number == 0:
        first_half(model, x_t, t, labels)
    else:
        second_half(model, x_t, way)
    shift = middle * number
    return {_real_name(name, shift): weights.grad.cpu()
            for name, weights in model.named_parameters() if weights.grad is not None}  # fmt: skip


def _real_name(name, shift):
    parts = name.split(".")
    if parts[0] == "blocks":
        parts[1] = str(int(parts[1]) + shift)
    return ".".join(parts)


def own_seed(seed):
    """Another seed for each worker."""
    return seed + 1_000_003 * dist.get_rank()


def check_different(batch):
    """Stop if two workers got the same examples."""
    mine = batch.flatten(1).double().mean(dim=1)
    everyone = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
    dist.all_gather(everyone, mine)
    for number, other in enumerate(everyone[1:], start=1):
        if any(torch.equal(other, earlier) for earlier in everyone[:number]):
            raise RuntimeError(f"worker {number} has the same examples as an earlier one")


def exam(model, config, device, rounds=8):
    """The average error on the same new clips, with the same noise and flow times."""
    torch.manual_seed(12345)
    total = 0.0
    with torch.no_grad():
        for _ in range(rounds):
            clips, labels = clip_batch(8, config.world, device)
            t = torch.rand(len(clips), device=device)
            x_t, way = mix(clips, torch.randn_like(clips), t)
            total += (model(x_t, t, labels) - way).square().mean().item() / rounds
    return total


def teach_clips(config, forget_seed=False):
    """The job of one worker in a real training. Returns times in seconds, and the error."""
    size, world, settings = config.model, config.world, config.train
    device = home()
    torch.manual_seed(config.run.seed)  # all workers start with the same model
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model = VideoDiT(*shape).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)
    torch.manual_seed(config.run.seed if forget_seed else own_seed(config.run.seed))
    steps, talks = [], []
    for step in range(settings.steps):
        start = time.perf_counter()
        clips, labels = clip_batch(settings.batch // dist.get_world_size(), world, device)
        if step == 0 and not forget_seed:
            check_different(clips)
        t = pick_times(len(clips), config.flow.time_sampling, device)
        x_t, way = mix(clips, torch.randn_like(clips), t)
        loss = (model(x_t, t, labels) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        loss.item()  # wait until a graphics card has finished
        talk = time.perf_counter()
        average_gradients(model)
        talks.append(time.perf_counter() - talk)
        optimizer.step()
        steps.append(time.perf_counter() - start)
    middle = len(steps) // 2
    return {"step": sorted(steps)[middle], "talk": sorted(talks)[middle],
            "error": exam(model, config, device)}  # fmt: skip


import json

from flowworld.core.config import ConfigError
from flowworld.core.estimate import in_words
from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.multi_gpu import efficiency, teach_clips, together

TRAININGS = {"one": (1, False), "two": (2, False), "same-data": (2, True)}


def run_chapter(argv):
    """Do the three trainings, one after the other, and save each result at once."""
    config, _, resume = parse_command(argv)
    if config.train.batch % 2 or config.train.steps < 4:
        raise ConfigError("`train.batch` must be even, and `train.steps` at least 4")
    run = Run(config, "ch18", device="cpu", resume=resume, data="practice-world-1")
    cards = torch.cuda.device_count()
    print(f"Workers use: {'cards' if cards > 1 else 'the processor'} | folder: {run.folder}")
    print("Expected time: shown after the first training | download: none | cost: none", flush=True)
    path = run.folder / "trainings.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    with run.meter:
        for name, (workers, forget_seed) in TRAININGS.items():
            if name in done:
                continue
            if run.minutes > 60 * config.run.max_hours:
                print("Time limit reached. Everything is saved. Continue with --resume")
                return
            done[name] = together(teach_clips, config, forget_seed, workers=workers)[0]
            path.write_text(json.dumps(done, indent=2))
            print(f"{name}: {done[name]}", flush=True)
            if name == "one":
                rest = in_words(2 * done[name]["step"] * config.train.steps / 60)
                print(f"Expected time for the rest: at most {rest}", flush=True)
    one, two = done["one"], done["two"]
    share = efficiency(one["step"], two["step"] - two["talk"], two["talk"], 2)
    run.finish({"efficiency": share, "one_step_ms": 1000 * one["step"],
                "two_step_ms": 1000 * two["step"], "two_talk_ms": 1000 * two["talk"],
                **{f"{name}_error": facts["error"] for name, facts in done.items()}})  # fmt: skip
    print(f"scaling efficiency with two workers: {share:.0%}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
