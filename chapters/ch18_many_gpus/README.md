<!-- Generated from main.py. Edit that file instead. -->

# Chapter 18: Many graphics cards, one model

**In one sentence:** We let two programs train one model together, first by sharing the examples and then by sharing the model, and measure how much faster that is.

**Everyday analogy:** Two cooks prepare the same recipe in two kitchens. After each round, they taste both results and agree on one change. If both cook exactly the same portion, the second cook adds nothing.

## What you will make

![Diagram: two workers hold the same model. Each one gets other clips, both calculate gradients, and the average of the gradients changes both models in the same way](media/overview.png)

You will write the part that connects the programs yourself. You do not need two graphics cards for that. Two programs on a normal processor behave in the same way, only slower.

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | share examples and gradients, share a model, calculate the scaling efficiency, and prove that the result is still right |
| **You need** | the picture model (chapter 04), faster training (chapter 08), and budgets (chapter 17) |
| **You do not need** | a second graphics card, or any graphics card |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | one worker against two, on a processor | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch18_many_gpus/main.ipynb
```

## 1. Two programs that talk

**The idea.** One program cannot easily use two graphics cards at full speed. So we start the same program twice. Each copy is called a **worker**, and each one gets its own card. The workers have numbers: 0, 1, and so on.

A worker knows only its own numbers. To work together, they need messages. This chapter uses three kinds:

| Message | What happens | PyTorch calls it |
|---|---|---|
| add up | everyone gives a number, and everyone gets the sum | `all_reduce` |
| show all | everyone gives a number, and everyone gets the full list | `all_gather` |
| send and receive | one worker gives something to one other worker | `send`, `recv` |

**By hand.** Worker 0 has the number 3, and worker 1 has the number 7. After "add up", both have 10. Now each one divides by 2, and both know the average, 5.

The next piece of code starts the workers. They meet through a file in a temporary folder. On a computer with enough NVIDIA cards, each worker takes one card. On all others, they use the processor.

```python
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
```

Each worker finds the others, does its job, and saves its answer. One detail is easy to miss: the workers may get the **same** memory. So each one makes its own copy of the model first.

```python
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
```

And here is a first tiny job.

```python
def home():
    """Where this worker calculates: on its own card, or on the processor."""
    return torch.device("cuda" if dist.get_backend() == "nccl" else "cpu")


def average(numbers):
    """Each worker takes one number of the list, and all find the average."""
    total = torch.tensor([float(numbers[dist.get_rank()])], device=home())
    dist.all_reduce(total)  # add up
    return total.item() / dist.get_world_size()
```

Now two workers calculate an average. Both must say 5, like our calculation.

A worker is a fresh program. It knows nothing about this page, so it must find its job in a file. That is why we import `average` from the library. The file [multi_gpu.py](../../flowworld/train/multi_gpu.py) contains exactly the code that you see here.

```python
from flowworld.train.multi_gpu import average, together

print("each worker knows the average:", together(average, [3, 7]))
```

**Expected output:** `each worker knows the average: [5.0, 5.0]`

**What if one worker stops?** Then the others wait for its message, first quietly, and after some minutes with an error. This is the most common sight in this field: nothing happens, and there is no message. Every worker must take part in every message, in the same order.

## 2. Share the examples

**The idea.** Each worker holds the same model. We cut each batch into parts, and each worker takes one part. Then they average their gradients, and all make the same step. So all models stay equal, without ever sending a model. This is called **data parallel**.

**By hand.** Four pictures want to change a weight by 2, 4, 6, and 8.

- One worker with all four pictures: (2 + 4 + 6 + 8) / 4 = 5
- Worker 0 gets the first and the third: (2 + 6) / 2 = 4
- Worker 1 gets the second and the fourth: (4 + 8) / 2 = 6
- The average of the workers: (4 + 6) / 2 = 5

It is the same number. This is not nearly right, it is exactly right, as long as all parts have the same size.

```python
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
```

**The test.** We train the same model with one worker and with two. All weights must be equal at the end, up to tiny rounding errors. This is the most important test of the chapter. Without it, a mistake only makes the model a little worse, and you will never know why.

We use plain gradient steps here, and not AdamW. AdamW makes a normal step even when a gradient is nearly zero. So it would turn a rounding error into a visible difference, although nothing is wrong.

```python
from flowworld.flow.paths import mix
from flowworld.models.dit import DiT
from flowworld.train.multi_gpu import teach_together
from flowworld.world.batches import picture_batch

torch.manual_seed(0)
model, batches = DiT(width=32, depth=4, heads=2, patch=4, size=16), []
for _ in range(5):
    pictures, labels = picture_batch(8, size=16)
    t = torch.rand(8)
    x_t, way = mix(pictures, torch.randn_like(pictures), t)
    batches.append((x_t, t, labels, way))

alone = together(teach_together, model, batches, workers=1)[0]
first, second = together(teach_together, model, batches, workers=2)
print("both workers have the same model:", all(map(torch.equal, first, second)))
print("it is the model of one worker:",
      all(torch.allclose(a, b, atol=1e-5) for a, b in zip(alone, first, strict=True)))  # fmt: skip
```

**Expected output:**

```text
both workers have the same model: True
it is the model of one worker: True
```

## 3. Is it twice as fast?

**The idea.** Never quite. Each step now has a new part: sending the gradients. The **scaling efficiency** compares the real speed with perfect sharing.

**By hand.** One card needs 100 ms per step. Two cards share the batch. Each one calculates for 50 ms, and then they talk for 10 ms.

- A step now takes 60 ms, so the training is 100 / 60 = 1.67 times as fast.
- Perfect would be 2 times. So the efficiency is 1.67 / 2 = 83%.

How long do they talk? A model with 100 million weights has 100 million gradients. With 4 bytes each, this is 400 MB. If the connection moves 40,000 MB per second, one trip takes 10 ms.

This leads to a useful rule. The message has the same size for every batch, but the calculation grows with the batch. So **large batches share well, and small batches share badly**.

```python
def efficiency(alone_ms, work_ms, talk_ms, workers):
    """100% means: `workers` cards are exactly `workers` times as fast."""
    return alone_ms / (work_ms + talk_ms) / workers
```

We check our example, and look at 8 cards.

```python
print(f"our example: {efficiency(100, 50, 10, 2):.0%}")
print(f"8 cards for the same batch: {efficiency(100, 100 / 8, 10, 8):.0%}")
print(f"8 cards, and a batch 8 times as large: {efficiency(800, 100, 10, 8):.0%}")
```

**Expected output:**

```text
our example: 83%
8 cards for the same batch: 56%
8 cards, and a batch 8 times as large: 91%
```

So people often make the batch larger when they add cards. But then the model makes fewer steps for the same number of clips. Often the learning rate must change as well. An efficiency of 91% does not say that the model learns 91% as much. Look at the scores after the same number of **hours**.

## 4. Share the model

**The idea.** What if the model does not fit on one card? Then each worker holds only a part of the weights. We call this **splitting a model**. The simplest way is to cut between two blocks:

1. Worker 0 runs the first half of the blocks, and sends the tokens to worker 1.
2. Worker 1 runs the second half, and calculates the loss.
3. It goes backward through its blocks, and sends the gradient of the tokens back.
4. Worker 0 continues backward through its own blocks.

**By hand.** How large is the message? For 8 pictures with 16 tokens and 32 numbers per token, it is 8 × 16 × 32 = 4,096 numbers. The blocks also need the condition, one more token per picture. So we send 8 × 17 × 32 = 4,352 numbers forward, and the same amount back. The size of the model does not matter here.

```python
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
```

Each worker throws away the blocks of the other one. At the end, we need the real name of each weight: the first block of worker 1 is not block 0 of the model.

```python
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
```

**The test.** The gradients of the two halves together must be the same as those of the whole model in one program. First, we give all weights random values. A new model has many zeros, and then this test would be too easy.

```python
from flowworld.train.multi_gpu import gradients_in_halves

torch.manual_seed(0)
for weights in model.parameters():
    if not weights.any():
        torch.nn.init.normal_(weights, std=0.2)
x_t, t, labels, way = batches[0]
model.zero_grad()
(model(x_t, t, labels) - way).square().mean().backward()
whole = {name: weights.grad.clone() for name, weights in model.named_parameters()}
model.zero_grad()

halves = together(gradients_in_halves, model, x_t, t, labels, way)
print("each worker holds a part of the weights:", [len(half) for half in halves], "of", len(whole))
joined = halves[0] | halves[1]
print("the gradients are the same:",
      all(torch.allclose(whole[name], joined[name], rtol=1e-3, atol=1e-5) for name in whole))  # fmt: skip
```

**Expected output:**

```text
each worker holds a part of the weights: [28, 24] of 52
the gradients are the same: True
```

**The price.** While worker 1 calculates, worker 0 waits. So this way saves memory, but no time. Real projects have two answers:

- **Keep everyone busy.** Cut the batch into small pieces. While worker 1 works on the first piece, worker 0 starts with the second one.
- **Cut each table of weights, not the row of blocks.** Each worker holds a slice of every table. Before a block runs, the workers show each other their slices. After it, they forget them again. Then all of them work all the time. PyTorch calls this **Fully Sharded Data Parallel (FSDP)**. Large video models are usually trained in this way.

## 5. Every worker needs its own luck

In section 2, all workers knew the full batch, and each one took a part. That is good for a test, but wasteful. In a real training, each worker makes its own examples. So each one needs other random numbers.

We give each worker its own seed. And we check it: all workers show the first few numbers of their batch. If two of them are equal, we stop at once.

```python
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
```

## The measurement

Now we train the video model with one worker and with two. Both see the same number of clips per step. We measure the time of a step, the time for talking, and the error on new clips.

```python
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
```

`teach_clips` is a normal training loop. Only three lines are new: each worker has its own seed, compares its first batch, and averages the gradients.

```python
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
```

The program starts three trainings: one worker, two workers, and two workers with the mistake that we make on purpose below.

```python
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
```

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch18_many_gpus/summary.py --config chapters/ch18_many_gpus/configs/smoke.toml
```

### Walkthrough: from two processors to two cards

1. **Start small.** Run the smoke settings. If the workers do not find each other, you notice it within seconds.
2. **Check the first step.** The program stops if two workers have the same clips.
3. **Read the times.** The talking time is separate, so you see at once if the connection is the problem.
4. **Move to a computer with two NVIDIA cards.** Use the same command. Each worker takes one card, and the messages go directly from card to card.

The results of the laptop settings:

| | One worker | Two workers |
|---|---|---|
| Time per step, in ms | not yet measured | not yet measured |
| Part of it for talking, in ms | 0 | not yet measured |
| Error on new clips | not yet measured | not yet measured |

The scaling efficiency on the processor: not yet measured. With two graphics cards: [0.811 to 0.866](../../results/ch18-two-gpus.json).

On one laptop, talking is not the only loss. Both workers share the same memory and the same cooling, so the calculation itself becomes slower. Graphics cards have their own memory.

We have not tried this program on graphics cards yet. If you do, please tell us on the feedback page.

## Break it on purpose

We forget `own_seed`. Both workers now start with the same seed, so they draw the same random numbers.

**Predict first.** Will there be an error message? What will the loss look like?

```python
import matplotlib.pyplot as plt

from flowworld.world.batches import grid, to_frames

seen = {}
for name, shift in (("own seeds", 1_000_003), ("same seed", 0)):
    for worker in range(2):  # what each worker would draw
        torch.manual_seed(5 + shift * worker)
        seen[name, worker] = picture_batch(8, size=32)[0]
for name in ("own seeds", "same seed"):
    both = torch.cat([seen[name, 0], seen[name, 1]])
    print(f"{name}: {len(both.unique(dim=0))} different pictures for 16 places")

figure, axes = plt.subplots(2, 2, figsize=(8, 2.4))
for row, name in zip(axes, ("own seeds", "same seed"), strict=True):
    for worker, axis in enumerate(row):
        axis.imshow(grid(to_frames(seen[name, worker]), columns=8))
        axis.set_title(f"{name}, worker {worker}", fontsize=9)
        axis.axis("off")
plt.tight_layout()
plt.show()
```

**Expected output:**

```text
own seeds: 16 different pictures for 16 places
same seed: 8 different pictures for 16 places
```

![Four rows of small pictures. With own seeds, the two workers see different shapes. With the same seed, both rows are exactly equal](media/same_data.png)

**You pay for two cards, and get the training of one.** Both workers calculate the same gradient. Their average is the same gradient again. Nothing crashes, and the loss looks normal. Only the scores stay lower than they should.

**How to detect it:** let the workers compare their first batch, as `check_different` does. The time per step does not help, because it is perfect.

**How to fix it:** give each worker its own seed. If you read from files, give each worker its own part of the list.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Everything stands still, without a message | One worker waits for a message that nobody sends | Every worker must send and receive in the same order. Look for an `if` around a message |
| The models of the workers drift apart | They started with different weights, or one skipped a step | Use the same seed for the model, and compare a sum of all weights from time to time |
| Two cards are slower than one | The batch is too small, so talking takes most of the time | Use larger batches, or fewer cards |
| Worker programs stop at the start of a notebook | They cannot find a job that exists only in the notebook | Put the job into a file, and import it |
| The samples and logs exist twice | All workers write the same files | Let only worker 0 write |

## In real models

[Wan2.2](https://github.com/Wan-Video/Wan2.2/blob/main/wan/distributed/fsdp.py) splits its model with PyTorch's FSDP. Look for `shard_model`. It cuts the tables of weights in each entry of `model.blocks`.

- **The same:** several workers, one process group, and one model that must behave as if it were whole.
- **Different:** it cuts every table instead of the row of blocks. And it keeps the weights in 16 bits, but adds up gradients in 32 bits.

For data parallel, use PyTorch's own [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) in your projects. It averages like our `average_gradients`, and it already sends the first gradients while the last ones are still calculated. It does **not** share the examples for you. That stays your job.

## Scale-up path

- **2 to 8 cards in one computer:** share the examples. This is the simplest way, as long as the model fits on each card.
- **The model does not fit:** first try lower precision and gradient checkpointing (chapter 08). Then split the weights with FSDP.
- **Many computers:** the connection between computers is slower than the one inside. Now it matters who talks to whom, and one broken computer stops all. Save often.

## Recap

- Each worker is a copy of the same program, and all of them must take part in every message.
- Averaged gradients give exactly the step of one large batch, and a test must prove it.
- The scaling efficiency compares the real speed with perfect sharing, and talking is what makes it lower.
- Splitting the model saves memory, and splitting the examples saves time.
- Every worker needs its own examples, and only a direct comparison shows if it has them.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** Two workers get half of each batch, and average their gradients. What is the result?

- A. The same step as one worker with the full batch
- B. A step that is twice as large
- C. Two different models

<details>
<summary>Show the answer</summary>

**A.** The average of two half averages is the full average, as long as both halves have the same size.

</details>

**Question 2.** A step takes 200 ms on one card. With 4 cards, it takes 62.5 ms. What is the scaling efficiency?

- A. About 31%
- B. 80%
- C. 320%

<details>
<summary>Show the answer</summary>

**B.** It is 200 / 62.5 = 3.2 times as fast. Perfect would be 4 times, and 3.2 / 4 = 80%.

</details>

**Question 3.** You make the batch per card larger. What happens to the efficiency?

- A. It falls, because more clips must be sent
- B. It rises, because the message stays the same, but there is more to calculate
- C. It does not change

<details>
<summary>Show the answer</summary>

**B.** The workers send gradients, and not clips. There is one gradient per weight, for any batch.

</details>

**Question 4.** Your two-card training runs perfectly fast, but the scores are like those of one card. What do you check first?

- A. The connection between the cards
- B. If the workers get different examples
- C. The size of the model

<details>
<summary>Show the answer</summary>

**B.** With equal examples, the second card repeats the work of the first one. The speed looks perfect.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Efficiency: train and sample faster](../../docs/resources.md#11-efficiency-train-and-sample-faster): tutorials for splitting models.
- [What training costs](../../docs/resources.md#14-what-training-costs): how many cards real projects used.
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the best guide to training with many cards, with thousands of measurements.
- [Suggested learning path](../../docs/resources.md#3-suggested-learning-path): where training with many cards fits in.
- [PyTorch: distributed communication](https://docs.pytorch.org/docs/stable/distributed.html): all messages that workers can send.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
