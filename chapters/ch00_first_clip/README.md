<!-- Generated from main.py. Edit that file instead. -->

# Chapter 00: Setup and your first generated clip

**In one sentence:** You install the course, check your computer, and let a small finished model turn pure noise into a moving clip.

**Everyday analogy:** Before you learn to cook, you taste the dish. Today you only taste. From the next chapter on, you learn the recipe.

## What you will make

![Animation: twelve small clips side by side. In each one, a red, blue, yellow, or white ball, square, or triangle moves across a black square. A few of them shrink or jump for a moment](media/preview.gif)

No camera filmed these clips, and no program drew the objects one by one. A model made every pixel out of random numbers. In chapter 05, you train such a model yourself.

![Diagram: an orange box marked noise and a white box marked label: red ball lead to a green box marked model. An arrow leads from the model to a blue box marked clip, with the note: after 10 small steps](media/path.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 15 minutes, without the download |
| **You will learn to** | install the course, choose a track, make a clip, explain how noise becomes a clip, and spot a clip that was made with too few steps |
| **You need** | basic Python, and about 6 GB of free disk space |
| **You do not need** | any knowledge of deep learning, a graphics card, or an account |
| **Last checked** | 2027-01-01 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | makes the twelve clips above | not yet measured | not yet measured | none |

**How to use this page.** Sections 1 to 3 happen in a **terminal**, the window in which you type commands. On Windows, use PowerShell. After that, you can run the code of this page yourself. Section 4 shows how.

**The plan.** We install the course (1), check your computer (2), and make the first clip (3). Then we look inside: how noise becomes a clip (4), why each clip is different (5), and what this model does wrong (6).

## 1. Install the course

You need two free programs:

- [git](https://git-scm.com/downloads) copies the course to your computer.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) installs Python and all packages, in exactly the versions that we tested. It puts them into the course folder, so nothing else on your computer changes.

Then type these lines, one after the other:

```bash
git clone https://github.com/truongpx396/flow-video-world-from-scratch.git
cd flow-video-world-from-scratch
uv sync
```

The last line is the slow one, because it downloads PyTorch, the library that does the calculations. After that, this chapter needs no internet.

**Stay in this folder.** All commands of the course start with `uv run`, and all of them expect that your terminal is in the folder `flow-video-world-from-scratch`.

## 2. Ask the doctor

```bash
uv run flowworld doctor
```

It lists your computer, does a small test calculation, and suggests a **track**. A track is a path through the chapters for one kind of hardware. The command also says what will *not* run on your computer, so you never find out after hours of waiting.

| Track | Hardware | You train |
|---|---|---|
| **Laptop** | a recent laptop with 16 GB of memory | everything, at a small size |
| **Single GPU** | one graphics card with 24 GB | the same, and larger versions |
| **Scale-up** | one data-center graphics card, or several | bigger runs |
| **Practitioner** | one graphics card with 24 GB | the parts about video and worlds. You already know how to train |

**When in doubt, take the laptop track.** You can change it at any time, and all tracks use the same pages. The [project page](../../README.md#choose-your-track) shows which chapters belong to which track.

**No fast graphics chip?** You can still do every quick run. For the long ones, there is a [free cloud notebook](../../notebooks/cloud_start.ipynb).

## 3. Your first clip

```bash
uv run flowworld clip
```

After a moment, a small animation opens in your browser: a red ball that flies through a black room. **You have just generated a video.** It lasts 1.6 seconds and has only 32 × 32 pixels, but it was made in the same way as the clips of large models.

Now ask for something else:

```bash
uv run flowworld clip blue square
uv run flowworld clip yellow triangle --seed 7
```

The model knows three shapes (ball, square, triangle) in four colors (red, blue, yellow, white). Ask for a green dog, and it has to refuse: it has never seen one. Your clips are in the folder `runs/clips`, and a new clip never replaces an old one.

## 4. From noise to a clip

What happened in that moment? Let us look inside. This command opens the page as a notebook in your browser. The first time, it downloads the notebook program:

```bash
uv run --with jupyterlab jupyter lab chapters/ch00_first_clip/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it. You do not have to understand each line yet. Later chapters build all of it from zero.

```python
import matplotlib.pyplot as plt
import numpy as np

from flowworld.cli.clip import draw_clips, first_model
from flowworld.world.batches import LABELS, grid, save_gif, to_frames
from flowworld.world.scores import score_asked
```

**The model.** A **model** is a long calculation with many adjustable numbers. Training has found good values for these numbers. Here we load a model that is already trained, and count them.

```python
model = first_model()
count = sum(numbers.numel() for numbers in model.parameters())
print(f"This model has {count:,} adjustable numbers.")
```

**Expected output:** `This model has 4,085,040 adjustable numbers.`

That sounds like a lot, but large video models have billions.

**The start is noise.** **Noise** means random numbers without any pattern, like the flicker of an old television without a signal. The model gets a whole clip of it. It also gets a **label**, which says what we want to see: "red ball".

**Then come small steps.** In each step, the model looks at the noisy clip and answers one question: in which direction should each number change, so that this looks more like a red ball in flight? We follow its answer a little, and ask again. This is called **sampling**.

We take 10 steps, and keep the clip after each one. To see them side by side, we show only one frame of the clip: the ninth.

```python
def show_row(*rows):
    """Show rows of small pictures, like an old film."""
    rows = [grid(row, columns=len(row)) for row in rows]
    plt.figure(figsize=(12, 12 * sum(len(row) for row in rows) / rows[0].shape[1]))
    plt.imshow(np.concatenate(rows))
    plt.axis("off")
    plt.tight_layout()


moments = []  # the clip after each step
clip = draw_clips(model, ["red ball"], steps=10, seed=0, watch=moments.append)[0]
print("clips kept:", len(moments))
show_row(np.stack([to_frames(moment)[0, 8] for moment in moments]))
plt.show()
```

**Expected output:** `clips kept: 10`

![Ten small pictures in a row. The first one is colorful noise. In the second one, there is a faint red spot. From picture to picture, the noise gets darker and the red spot gets clearer. The last one shows a clean red ball on black](media/steps.png)

**Read it from left to right.** After two steps, there is already a faint red spot. The model decides early *where* the ball will be. In the later steps, it removes the noise and sharpens the edge.

All 16 frames are made like this **at the same time**, not one after the other. That is how the ball in one frame can fit to the ball in the next one. Here is the finished clip:

```python
print("frames, height, width, colors:", clip.shape)
show_row(clip)
plt.show()
```

**Expected output:** `frames, height, width, colors: (16, 32, 32, 3)`

![Sixteen small frames in a row. A red ball moves up and to the left. In the middle of the clip it becomes smaller, and then goes on at a lower place](media/clip.png)

## 5. Why is each clip different?

The noise decides. Another start leads to another clip, with another place, direction, and size. The label is the only thing that we choose.

A computer makes its random numbers from a starting number, called the **seed**. The same seed gives the same noise, and so the same clip. That is very useful: if you find a good or a strange clip, you can make it again.

```python
first, again, other = (draw_clips(model, ["red ball"], seed=seed)[0] for seed in (0, 0, 2))
print("same seed, same clip:", (first == again).all())
print("other seed, same clip:", (first == other).all())
show_row(first, other)
plt.show()
```

**Expected output:**

```text
same seed, same clip: True
other seed, same clip: False
```

![Two rows of sixteen frames. In the first row, the red ball moves up, shrinks, and goes on at a lower place. In the second row, a larger red ball moves to the right and slowly upward, in one smooth line](media/seeds.png)

## 6. Look closely

**Watch your first clip again.** Something is wrong with it. Can you find it, before you read on?

In the upper row of the last picture, the ball shrinks near the middle of the clip, and goes on at a lower place. A real ball would never do that. The ball in the lower row behaves well.

This model makes such mistakes because its training was **short**. It got only a tenth of the training steps that we plan for chapter 05. The shapes and the colors are right, but the motion is not. That is normal: motion is the hard part of video, and it is learned last.

You do not have to trust your eyes alone. We know all the rules of this little world, so a program can check them:

```bash
uv run flowworld score runs/clips/red-ball.gif
```

It prints a number for the shape, the size, and the motion, next to the numbers of real clips. Chapter 06 explains how these scores work.

**Where does the real world come from?** The course has its own small world, the **Practice World**. It draws objects that move by exact rules. The model learned only from such clips. This command shows one, with all its facts:

```bash
uv run flowworld world
```

**The same steps in one file.** Each chapter also has a `summary.py`. It contains the important code without the text, and runs with a settings file. This one makes the twelve clips from the top of the page, and scores them:

```python
from flowworld.core.estimate import Estimate, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Draw twelve clips with the finished model, save them, and score them."""
    config, device, _ = parse_command(argv)
    run = Run(config, "ch00", device=device, data="practice-world-1")
    flow, seed = config.flow, config.run.seed
    model = first_model(device)

    one_step = seconds_per_step(lambda: draw_clips(model, LABELS, steps=1), warmup=1, repeats=3)
    questions = 2 * flow.steps - 1  # each step looks twice, except for the last one
    print(f"Device: {device.type} | seed: {seed} | folder: {run.folder}")
    print(Estimate(one_step * questions / 60, memory_gb=run.meter.peak_gb))

    with run.meter:
        clips = draw_clips(model, LABELS, flow.steps, flow.guidance, seed)
    save_gif(run.samples / "movie.gif", grid(clips, columns=4), config.world.fps)
    scores = score_asked(clips, range(len(LABELS)))
    run.finish(scores)
    print({name: round(value, 2) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch00_first_clip/summary.py --config chapters/ch00_first_clip/configs/smoke.toml
```

## Break it on purpose

Ten steps, and two looks at the clip in most of them: that is a lot of work. Why not go the whole way in **one** step? It would be many times faster.

**Predict first.** The model sees only noise, and has to say at once where everything goes. What will the clip look like?

```python
hasty = draw_clips(model, ["red ball"], steps=1, seed=0)[0]
print("brightest red with 10 steps:", clip[8, ..., 0].max() > 200)
print("brightest red with 1 step:", hasty[8, ..., 0].max() > 200)
show_row(clip, hasty)
plt.show()
```

**Expected output:**

```text
brightest red with 10 steps: True
brightest red with 1 step: False
```

![Two rows of sixteen frames. In the first row, made with ten steps, there is a clear red ball. In the second row, made with one step, there are only dark red clouds without an edge](media/one_step.png)

**Look at the lower row.** There is no ball, only a dark red cloud. At the start, many different clips are still possible. The ball could be on the left or on the right. The model cannot know, so it answers with the **average** of all of them. The average of many balls is a cloud.

With small steps, this problem goes away. Each step makes a few of the possible clips more likely than the others, and the next answer is clearer.

**How to detect it:** the clip is dark, soft, and without edges, although the model is fine.

**How to fix it:** use more steps. Try `uv run flowworld clip --steps 4`, and then 10. Special training can also make a model good with very few steps. Chapter 14 does that.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| `uv: command not found`, or `uv` is not recognized | The terminal does not know the new program yet | Close the terminal, and open a new one |
| `Failed to spawn: flowworld` | The terminal is in another folder | Go to the course with `cd flow-video-world-from-scratch` |
| The download stops | A weak connection | Run `uv sync` again. It keeps what it already has |
| `No space left on device` | PyTorch is large | Make room for about 6 GB, and run `uv sync` again |
| `Key backend: ... is not a valid value for backend` | You work in a Colab notebook. It has its own way to show pictures, and our programs do not know it | Run `%env MPLBACKEND=agg` in a cell, and try again |
| No window opens | The computer has no browser, for example a rented one | Copy the file named after `Saved:` to your own computer, and open it there |
| The doctor reports a wrong answer | The graphics driver has a problem | Add `--device cpu` to the commands, and update the driver |

## In real models

Wan 2.2 is a large open video model. Look at the options near the top of its file [generate.py](https://github.com/Wan-Video/Wan2.2/blob/main/generate.py).

- **The same:** there is `--sample_steps` for the number of steps, and `--base_seed` for the seed. It also starts with noise, and goes to the clip in small steps.
- **Different:** it follows a whole sentence instead of a label with two words. Its clips are longer and far larger, so it needs a strong graphics card.

## Scale-up path

- **10 times larger:** more pixels and more frames need more numbers per clip. Then a graphics chip becomes necessary, even if you only want to make clips.
- **100 times larger:** now every step costs real time and money. That is why so much research tries to need fewer steps.

## Recap

- A model is a long calculation with many adjustable numbers, and training finds good values for them.
- A clip starts as pure noise, and the model turns it into a picture sequence in small steps.
- The label says what we want to see, and the noise decides all the rest.
- The same seed gives the same clip, so every result can be repeated.
- One big step gives a blurry average of many clips, and several small steps give one clear clip.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** What does the model start with when it makes a clip?

- A. A real clip from its training
- B. Random numbers
- C. A black picture

<details>
<summary>Show the answer</summary>

**B.** It starts with noise, which means random numbers. In small steps, it turns them into a clip that nobody has seen before.

</details>

**Question 2.** You found a very funny clip and want to show exactly the same one tomorrow. What do you write down?

- A. Only the label
- B. The label, the seed, and the number of steps
- C. The time of day

<details>
<summary>Show the answer</summary>

**B.** The seed gives the same noise again. With the same label and the same number of steps, the model then does exactly the same calculation.

</details>

**Question 3.** A clip shows only a dark, soft cloud in the right color. What is the most likely reason?

- A. Too few steps
- B. The wrong seed
- C. The label is wrong

<details>
<summary>Show the answer</summary>

**A.** With too few steps, the model answers with the average of many possible clips. An average of balls in many places is a cloud.

</details>

**Question 4.** Which part of our first clips is the hardest for this model?

- A. The color
- B. The shape
- C. The motion

<details>
<summary>Show the answer</summary>

**C.** Colors and shapes can be right in every single frame. Motion is only right if all frames fit together, and a short training is not enough for that.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [The short version](../../docs/resources.md#1-the-short-version): where this road leads.
- [What the field really looks like](../../docs/resources.md#2-what-the-field-really-looks-like): which claims about video models are true.
- [Suggested learning path](../../docs/resources.md#3-suggested-learning-path): how the pieces fit together.

Before you share clips that look real, please read our page about [responsible use](../../docs/responsible_use.md).

## Feedback

How many minutes did it take from the start of the setup to your first clip? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
