# %% [markdown]
# # Chapter NN: TODO(title)
#
# **In one sentence:** TODO(at most 30 words, with a visible result).
#
# **Everyday analogy:** TODO(at most 3 sentences, about something everyone knows).
#
# ## What you will make
#
# ![TODO(describe the animation for someone who cannot see it)](media/preview.png)
#
# TODO(why this matters for video models, in 2 or 3 short sentences).
#
# ## At a glance
#
# | | |
# |---|---|
# | **Reading time** | about {{reading_minutes}} minutes |
# | **You will learn to** | TODO(the goals from chapter.toml) |
# | **You need** | TODO(earlier chapters, and what to remember from them) |
# | **Last checked** | {{last_checked}} |
#
# | Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
# |---|---|---|---|---|
# | `configs/smoke.toml` | shows that everything works | {{result:chNN-smoke.minutes}} | {{result:chNN-smoke.peak_memory_gb}} | none |
# | `configs/laptop.toml` | the result above | {{result:chNN-laptop.minutes}} | {{result:chNN-laptop.peak_memory_gb}} | none |
#
# **How to use this page.** Read it from top to bottom, and run each piece of code yourself:
#
# ```bash
# uv run --with jupyterlab jupyter lab chapters/chNN_my_topic/main.ipynb
# ```
#
# **The plan.** TODO(one line for each section, with its number).
#
# ## 1. TODO(name of the first idea)
#
# **The idea.** TODO(plain words and a picture, before any formula).
#
# **By hand.** TODO(a tiny example). To double 3, we multiply it by 2 and get 6:
#
# $$y = 2 \cdot x = 2 \cdot 3 = 6$$
#
# In words: TODO(the formula in plain words).
#
# **The code:**

# %% tags=["summary", "export=flowworld/models/my_topic.py"]
import torch
from torch import nn


class MyModel(nn.Module):
    """TODO(what it does). The example learns to double a number."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, x):
        """`x` has shape [B, 1]."""
        return self.layer(x)

# %% [markdown]
# **The test.** TODO(what we check, with the numbers from the example by hand).

# %%
model = MyModel()
with torch.no_grad():
    model.layer.weight.fill_(2)
    model.layer.bias.zero_()
print(model(torch.tensor([[3.0]])).item())

# %% [markdown]
# **Expected output:** `6.0`
#
# ## 2. A real run
#
# TODO(what the run does, and what is new in this code).

# %% tags=["summary"]
import torch

from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train, score, and save the result."""
    config, device, resume = parse_command(argv)
    run = Run(config, "chNN", device=device, resume=resume, data="doubles-1")
    model = MyModel().to(device)

    def make_loss():
        x = torch.rand(config.train.batch, 1, device=device)
        return ((model(x) - 2 * x) ** 2).mean()

    train(run, model, make_loss)
    with torch.no_grad():
        mistake = (model(torch.tensor([[3.0]], device=device)) - 6).abs().item()
    run.finish({"score": max(0.0, 1 - mistake)})  # 1 is best


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))

# %% [markdown]
# Try it in a terminal, from the project folder:
#
# ```bash
# uv run python chapters/chNN_my_topic/summary.py --config chapters/chNN_my_topic/configs/smoke.toml
# ```
#
# Our score with the laptop settings, as the lowest and highest of 3 seeds: {{result:chNN-laptop.score}}.
#
# ## Break it on purpose
#
# TODO(a realistic mistake, and where it comes from).
#
# **Predict first.** TODO(ask what the reader expects).
#
# TODO(add a code cell with the bug, its output, and a picture).
#
# **How to detect it:** TODO(the test or score that finds it).
#
# **How to fix it:** TODO(one or two sentences).
#
# ## Common problems
#
# | What you see | Why | What to do |
# |---|---|---|
# | TODO(symptom) | TODO(cause) | TODO(fix) |
# | TODO(symptom) | TODO(cause) | TODO(fix) |
# | TODO(symptom) | TODO(cause) | TODO(fix) |
#
# ## In real models
#
# TODO(where an open model does the same, after reading its code). See [models.py](https://github.com/willisma/SiT/blob/main/models.py).
#
# - **The same:** TODO(what matches).
# - **Different:** TODO(what does not).
#
# ## Scale-up path
#
# - **10 times larger:** TODO(what changes first).
# - **100 times larger:** TODO(what needs a new design).
#
# ## Recap
#
# - TODO(point 1).
# - TODO(point 2).
# - TODO(point 3).
# - TODO(point 4).
# - TODO(point 5).
#
# ## Check yourself
#
# Think of your answer first, then open the solution.
#
# {{quiz}}
#
# ## Exercises
#
# Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).
#
# ## Further reading
#
# - [Foundations](../../docs/resources.md#4-foundations): TODO(why to read it).
# - [Flow matching](../../docs/resources.md#5-flow-matching): TODO(why to read it).
# - [Diffusion transformers](../../docs/resources.md#6-diffusion-transformers): TODO(why to read it).
#
# ## Feedback
#
# Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
