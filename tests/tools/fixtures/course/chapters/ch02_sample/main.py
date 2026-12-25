# %% [markdown]
# # Chapter 02: A sample chapter
#
# **In one sentence:** We double a number and check the answer.
#
# **Everyday analogy:** Two equal cups hold twice as much as one cup.
#
# ## What you will make
#
# ![A short line next to a line that is twice as long](media/preview.png)
#
# ## At a glance
#
# | Goals | Time |
# |---|---|
# | Double a number in {{reading_minutes}} minutes, checked on {{last_checked}} | see below |
#
# The run takes {{result:ch02-laptop.minutes}} minutes.
#
# ## 1. Doubling
#
# To double a number, add it to itself. By hand: 3 + 3 = 6.

# %% tags=["summary", "export=flowworld/flow/double.py"]
def double(x):
    """Add a number to itself."""
    return x + x


# %% [markdown]
# Now try it with the number from the example.

# %%
print(double(3))

# %% [markdown]
# **Expected output:** `6`
#
# The score of our run was {{result:ch02-laptop.score}}.
#
# The command below runs the whole chapter.

# %% tags=["summary"]
def main(argv=None):
    """Run the chapter from the command line."""
    print(double(21))


# %% [markdown]
# ## Break it on purpose
#
# Multiply by 3. The answer looks fine, but the check by hand catches it.
#
# ## Common problems
#
# | What you see | Why | What to do |
# |---|---|---|
# | 9 | Multiplied by 3 | Add the number to itself |
# | An error | The input is text | Use a number |
# | 0 | The input is 0 | Try another number |
#
# ## In real models
#
# The same idea is in [an open model](https://example.org/model.py). It doubles many numbers.
#
# ## Scale-up path
#
# With 10 or 100 times more numbers, only the time changes.
#
# ## Recap
#
# - Doubling adds a number to itself.
# - We checked it by hand.
# - A wrong answer can look fine.
# - A check finds it.
# - Larger inputs work the same way.
#
# ## Check yourself
#
# {{quiz}}
#
# ## Exercises
#
# Open `exercises.py`.
#
# ## Further reading
#
# - [First topic](../../docs/resources.md#1-first-topic)
# - [Second topic](../../docs/resources.md#2-second-topic)
# - [Third topic](../../docs/resources.md#3-third-topic)
#
# ## Feedback
#
# Tell us what was unclear on the [feedback page](../../docs/feedback.md).
