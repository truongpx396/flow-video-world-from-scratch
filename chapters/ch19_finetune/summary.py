"""Generated from chapters/ch19_finetune/main.py. Edit that file instead.

Run: python chapters/ch19_finetune/summary.py --config chapters/ch19_finetune/configs/smoke.toml
"""

import torch
from torch import nn


class LoRALayer(nn.Module):
    """A finished layer that never changes, plus two small tables that learn."""

    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer.requires_grad_(False)
        self.down = nn.Linear(layer.in_features, rank, bias=False).to(layer.weight.device)
        self.up = nn.Linear(rank, layer.out_features, bias=False).to(layer.weight.device)
        nn.init.zeros_(self.up.weight)  # start as "do nothing"

    def forward(self, x):
        return self.layer(x) + self.up(self.down(x))

    @torch.no_grad()
    def merge(self):
        """Put the small tables into the large one. Returns a normal layer."""
        self.layer.weight += self.up.weight @ self.down.weight
        return self.layer


def add_lora(model, rank=4):
    """Freeze the model, and give each layer in its blocks two small tables."""
    model.requires_grad_(False)
    for block in model.blocks:
        for parent in list(block.modules()):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, nn.Linear):
                    setattr(parent, name, LoRALayer(layer, rank))
    return model


def merge_lora(model):
    """Make a normal model again. It is as fast as before the tuning."""
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, LoRALayer):
                setattr(parent, name, layer.merge())
    return model


def small_file(model):
    """Only the weights that learned something. This is all you need to save or share."""
    return {name: weights.detach() for name, weights in model.named_parameters()
            if weights.requires_grad}  # fmt: skip


import copy

import torch
import torch.nn.functional as F

from flowworld.flow.paths import mix


def preference_loss(better, worse, better_before, worse_before, strength):
    """Four errors [B]: on the better and the worse clips, from the model and from the copy."""
    change = (better - better_before) - (worse - worse_before)
    return -F.logsigmoid(-0.5 * strength * change).mean()


def pair_up(marks, alike=None):
    """Make pairs of clips. Returns the numbers of the better and of the worse ones.

    `alike` is one value per clip, and clips with similar values meet. Without it, chance decides.
    """
    order = torch.randperm(len(marks)) if alike is None else alike.argsort().cpu()
    first, second = order[: len(order) // 2 * 2].view(-1, 2).T
    marks = marks.cpu()
    better = torch.where(marks[first] >= marks[second], first, second)
    worse = first + second - better
    clear = marks[better] > marks[worse]  # a pair without a winner teaches nothing
    return better[clear], worse[clear]


def follow_the_judge(model, clips, pairs, steps, batch, lr, strength, more=()):
    """One round of tuning. `more` are facts per clip, such as labels. Returns the last loss."""
    copy_before = copy.deepcopy(model).requires_grad_(False)
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr)
    loss = None
    for _ in range(steps if len(pairs[0]) else 0):
        some = torch.randint(len(pairs[0]), (batch,))
        t = torch.rand(batch, device=clips.device)
        noise, errors = torch.randn(batch, *clips.shape[1:], device=clips.device), []
        for one in (model, copy_before):
            for side in pairs:  # the better clips first
                x_t, way = mix(clips[side[some]], noise, t)
                answer = one(x_t, t, *(fact[side[some]] for fact in more))
                errors.append((answer - way).square().flatten(1).mean(dim=1))
        loss = preference_loss(*errors, strength)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learning, 1.0)
        optimizer.step()
    return None if loss is None else loss.item()


import json
from types import SimpleNamespace

import numpy as np

from flowworld.core.estimate import in_words, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.paths import pick_times
from flowworld.flow.samplers import euler_step, generate
from flowworld.models.video_dit import VideoDiT
from flowworld.train.lora import add_lora
from flowworld.train.preference import follow_the_judge, pair_up
from flowworld.world.batches import LABELS, label_of, random_clips, to_frames, to_model
from flowworld.world.scores import score

NEW = "triangle"
FEW = 200  # clips with the new object


def clips_with(count, new, world, device):
    """Clips only with the new object, or only without it."""
    found = []
    while len(found) < count:
        clips = random_clips(2 * count, world)
        found += [clip for clip in clips if (clip.objects[0]["shape"] == NEW) == new]
    frames = to_model(np.stack([clip.frames for clip in found[:count]]), device)
    return frames, torch.tensor([label_of(clip) for clip in found[:count]], device=device)


def expected(label):
    """What the scores need to know about a clip that the model made for this label."""
    color, shape = LABELS[label].split()
    thing = {"color": color, "shape": shape}
    return SimpleNamespace(objects=[thing], wall=(0, 0), velocities=np.array([[[1.75, 0.0]]]))


def exam(model, config, device, new, count=48):
    """The average scores of clips with the new object, or with the old ones."""
    kinds = [number for number, name in enumerate(LABELS) if (NEW in name) == new]
    labels = torch.tensor([kinds[i % len(kinds)] for i in range(count)], device=device)
    frames, rows = draw(model, config, labels, seed=12345), []
    for clip, label in zip(to_frames(frames), labels.tolist(), strict=True):
        rows.append(score(clip, expected(label)))
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def draw(model, config, labels, seed=None):
    """Clips [B, T, C, H, W] for these labels."""
    world, dice = config.world, torch.Generator()
    if seed is None:
        seed = torch.randint(2**31, (1,)).item()
    noise = torch.randn(len(labels), world.frames, 3, world.size, world.size,
                        generator=dice.manual_seed(seed)).to(labels.device)  # fmt: skip
    parts = [generate(lambda x, t, y=y: model(x, t, y), x, config.flow.steps, euler_step)
             for x, y in zip(noise.split(16), labels.split(16), strict=True)]  # fmt: skip
    return torch.cat(parts)


def teach(model, config, device, steps, lr, few=None):
    """Train all weights that are not frozen. Returns the seconds for one step."""
    batch, world = config.train.batch, config.world
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr, weight_decay=0)

    def one_step(step=0):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 100, 5 * (1 - step / steps))
        if few is None:
            clips, labels = clips_with(batch, False, world, device)
        else:
            some = torch.randint(len(few[0]), (batch,))
            clips, labels = few[0][some], few[1][some]
        t = pick_times(batch, config.flow.time_sampling, device)
        x_t, way = mix(clips, torch.randn_like(clips), t)
        loss = (model(x_t, t, labels) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    for step in range(steps):
        one_step(step)
    return seconds_per_step(one_step, warmup=1, repeats=3)


def please_the_judge(model, config, device, fair, rounds=4):
    """Rounds of tuning with the score `motion`. The add-on tables learn, and nothing else."""
    model = add_lora(copy.deepcopy(model), rank=16)
    old = torch.tensor([n for n, name in enumerate(LABELS) if NEW not in name], device=device)
    for _ in range(rounds):
        labels = old[torch.randint(len(old), (8 * config.train.batch,))].sort().values
        clips = draw(model, config, labels)
        facts = [score(clip, expected(label))
                 for clip, label in zip(to_frames(clips), labels.tolist(), strict=True)]  # fmt: skip
        marks, speed = (torch.tensor([row[name] for row in facts]).nan_to_num()
                        for name in ("motion", "speed_ratio"))  # fmt: skip
        pairs = pair_up(marks, 100 * labels.cpu() + speed if fair else None)  # same label, too
        steps = max(1, config.train.steps // 640)
        follow_the_judge(model, clips, pairs, steps, config.train.batch, 1e-4, 1000, [labels])
    return model


def experiment(name, first, config, device):
    """Tune a copy of the first model in one way, and score the result."""
    torch.manual_seed(config.run.seed + 1)
    model, steps = copy.deepcopy(first), config.train.steps
    if name in ("lora", "lora_mixed", "all_weights"):
        few = clips_with(min(FEW, 2 * steps), True, config.world, device)
        if name == "lora_mixed":  # as many clips with the old objects
            more = clips_with(len(few[1]), False, config.world, device)
            few = tuple(torch.cat(both) for both in zip(few, more, strict=True))
        if name != "all_weights":
            add_lora(model, rank=16).name.requires_grad_(True)
        teach(model, config, device, max(2, steps // 16), config.train.lr / 2, few)
        scores = {f"new_{key}": x for key, x in exam(model, config, device, True).items()}
        return scores | {f"old_{key}": x for key, x in exam(model, config, device, False).items()}
    if name in ("fair_pairs", "random_pairs"):
        model = please_the_judge(model, config, device, name == "fair_pairs")
    return exam(model, config, device, False)


def run_chapter(argv):
    """Train the first model, then do all experiments. Each result is saved at once."""
    config, device, resume = parse_command(argv)
    size, world, steps = config.model, config.world, config.train.steps
    run = Run(config, "ch19", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown after 5 steps | download: none | cost: none", flush=True)
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model, path = VideoDiT(*shape).to(device), run.folder / "experiments.json"
    nn.init.constant_(model.leave.bias, -1.0)
    done = json.loads(path.read_text()) if path.exists() else {}
    with run.meter:
        if (run.folder / "first.pt").exists():
            model.load_state_dict(torch.load(run.folder / "first.pt", map_location=device))
        else:
            seconds = teach(copy.deepcopy(model), config, device, 2, config.train.lr)
            minutes = 1.5 * seconds * steps / 60  # a third of it for the experiments
            print(f"Expected time: roughly {in_words(minutes)}", flush=True)
            teach(model, config, device, steps, config.train.lr)
            torch.save(model.state_dict(), run.folder / "first.new")
            (run.folder / "first.new").replace(run.folder / "first.pt")  # never half a file
        for name in ("first", "lora", "lora_mixed", "all_weights", "fair_pairs", "random_pairs"):
            if name not in done and run.minutes > 60 * config.run.max_hours:
                print("Time limit reached. Everything is saved. Continue with --resume")
                return
            if name not in done:
                done[name] = experiment(name, model, config, device)
                path.write_text(json.dumps(done, indent=2))
                print(f"{name}: {done[name]}", flush=True)
    results = {f"{name}_{key}": x for name, row in done.items() for key, x in row.items()}
    run.finish({name: x for name, x in results.items() if np.isfinite(x)})


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
