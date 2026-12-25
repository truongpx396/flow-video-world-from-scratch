<!-- Generated from main.py. Edit that file instead. -->

# Chapter 01: Just enough deep learning

**In one sentence:** We train a tiny network to paint a picture, and learn the five ideas that every later chapter uses.

**Everyday analogy:** You throw a ball at a target and miss to the left. Next time, you aim a little more to the right. Training a network is the same: try, look at the mistake, correct a little, repeat.

## What you will make

![Animation: a gray square slowly turns into a yellow smiling face on a blue background. First there are only soft colors, then the round face, and at last the eyes and the mouth](media/preview.gif)

Nobody tells the network what a face is. It only hears how wrong its colors are, again and again.

![Diagram: a circle with four boxes, joined by arrows. An orange box marked guess, a dark red box marked loss: how wrong?, a pink box marked gradient: which way?, and a green box marked change the weights a little. The last arrow leads back to guess](media/loop.png)

This circle is the heart of deep learning. The largest video models in the world are trained with exactly these four steps.

## At a glance

| | |
|---|---|
| **Reading time** | about 20 minutes |
| **You will learn to** | read the shape of a tensor, measure a loss, calculate a gradient by hand, train a small network, and spot a learning rate that is too high |
| **You need** | basic Python: functions, lists, and loops |
| **You do not need** | any knowledge of deep learning, or a graphics card |
| **Last checked** | 2026-12-25 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | paints the face above | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser. The first time, it downloads the notebook program:

```bash
uv run --with jupyterlab jupyter lab chapters/ch01_just_enough/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we need the numbers (1) and a way to say how wrong a guess is (2). Then comes the most important idea: which way to change (3). We repeat it (4), build a real network (5), and let it paint (6).

## 1. Tensors: numbers in a grid

**The idea.** A computer sees everything as numbers. A **tensor** is a grid of numbers, and its **shape** says how large the grid is in each direction.

| Thing | Shape | In words |
|---|---|---|
| one price | `[]` | a single number |
| a shopping list with 5 prices | `[5]` | a row |
| a black and white picture | `[32, 32]` | rows and columns |
| a color picture | `[32, 32, 3]` | each pixel has red, green, and blue |
| a short clip | `[16, 32, 32, 3]` | 16 pictures |

We use the library **PyTorch**. It calculates with whole tensors at once, and it will help us with the hard part in section 3.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
```

Try three things: look at a shape, calculate with all numbers at once, and add up a grid. In the last line, `dim=0` means "add up along the first direction", so the rows are added together.

```python
prices = torch.tensor([[2.0, 3.0, 5.0], [1.0, 1.0, 4.0]])  # 2 shops, 3 things
print("shape:", list(prices.shape))
print("twice as expensive:", (2 * prices).tolist())
print("both shops together:", prices.sum(dim=0).tolist())
```

**Expected output:**

```text
shape: [2, 3]
twice as expensive: [[4.0, 6.0, 10.0], [2.0, 2.0, 8.0]]
both shops together: [3.0, 4.0, 9.0]
```

When a program fails, the reason is very often a wrong shape. So print shapes whenever you are unsure.

## 2. The loss: how wrong is the guess?

**The idea.** Our first **model** is as small as possible. It has one adjustable number, the **weight**, and it multiplies:

$$\text{guess} = \text{weight} \cdot x$$

We know one example: for `x = 2`, the right answer is 6. The weight should become 3, but let us pretend that we do not know that. We start with a weight of 1.

To improve, we need one number that says how wrong we are. This number is the **loss**. We take the mistake and square it. Then the loss is never negative, and large mistakes count much more than small ones.

**By hand.** The guess is 1 × 2 = 2. The mistake is 2 − 6 = −4. The loss is (−4)² = 16.

$$\text{loss} = (\text{guess} - \text{answer})^2 = (2 - 6)^2 = 16$$

In words: how far away is the guess, times itself. With several examples, we take the average. This is called the **mean squared error (MSE)**.

```python
x, answer = 2.0, 6.0


def loss_of(weight):
    """How wrong the model is with this weight."""
    guess = weight * x
    return (guess - answer) ** 2


for weight in (1.0, 2.0, 3.0, 4.0):
    print(f"weight {weight:.0f}: loss {loss_of(weight):.0f}")
```

**Expected output:**

```text
weight 1: loss 16
weight 2: loss 4
weight 3: loss 0
weight 4: loss 4
```

With the weight 3, the loss is 0. We found it by trying four numbers. But a real model has millions of weights, and we cannot try all combinations. We need a better way.

## 3. The gradient: which way is down?

**The idea.** You stand on a hill in thick fog and want to go down to the valley. You cannot see the valley, but you can feel the ground under your feet. It tells you which way is down, and how steep it is. The **gradient** is this feeling. For each weight it says: "if you make this number a little larger, the loss changes that much."

![Diagram: a curve like a valley shows the loss for each weight. An orange dot sits high on the left side at weight 1. Pink arrows lead from dot to dot down to the lowest point at weight 3](media/valley.png)

**By hand, first way: try it.** We make the weight a tiny bit larger, from 1 to 1.001. The guess becomes 2.002, and the loss becomes (−3.998)² = 15.984. So the loss fell by 0.016 for a step of 0.001. That is −16 for each whole unit.

**By hand, second way: a rule.** For our loss, there is a short formula:

$$\text{gradient} = 2 \cdot (\text{guess} - \text{answer}) \cdot x = 2 \cdot (-4) \cdot 2 = -16$$

In words: two times the mistake, times the input. The minus sign says: a larger weight makes the loss *smaller*.

**The code.** PyTorch finds gradients for us. We mark the weight with `requires_grad=True`, calculate the loss, and call `backward()`. After that, the gradient is in `weight.grad`. All three ways must agree.

```python
tiny = 0.001
print("trying it:  ", round((loss_of(1 + tiny) - loss_of(1)) / tiny, 1))
print("by the rule:", 2 * (1 * x - answer) * x)

weight = torch.tensor(1.0, requires_grad=True)
loss_of(weight).backward()
print("PyTorch:    ", weight.grad.item())
```

**Expected output:**

```text
trying it:   -16.0
by the rule: -16.0
PyTorch:     -16.0
```

## 4. The training step: walk downhill

**The idea.** The gradient says which way the loss goes *up*. So we go the other way, but only a little. The **learning rate** says how far.

$$\text{new weight} = \text{weight} - \text{learning rate} \cdot \text{gradient}$$

In words: take a small step downhill.

**By hand.** The learning rate is 0.1.

| Step | Weight | Guess | Gradient | New weight |
|---|---|---|---|---|
| 1 | 1 | 2 | 2 × (2 − 6) × 2 = −16 | 1 + 1.6 = 2.6 |
| 2 | 2.6 | 5.2 | 2 × (5.2 − 6) × 2 = −3.2 | 2.6 + 0.32 = 2.92 |
| 3 | 2.92 | 5.84 | 2 × (5.84 − 6) × 2 = −0.64 | 2.92 + 0.064 = 2.984 |

The steps become smaller by themselves, because the ground becomes flatter near the valley. We come closer and closer to 3.

```python
def walk(learning_rate, steps=3):
    """Take a few training steps, and return every weight on the way."""
    weight, places = 1.0, []
    for _ in range(steps):
        gradient = 2 * (weight * x - answer) * x
        weight = weight - learning_rate * gradient
        places.append(round(weight, 3))
    return places


print(walk(learning_rate=0.1))
```

**Expected output:** `[2.6, 2.92, 2.984]`

That is all. Guess, measure the loss, find the gradient, change the weight. This circle is called a **training step**, and training means many of them.

## 5. A neural network: many weights and a bend

**The idea.** One weight can only learn "always multiply by 3". For a face, we need much more. A **neural network** puts many such small models next to each other and behind each other. One row of them is a **layer**.

But there is a catch. Two multiplications behind each other are still only one: `3 * (2 * x)` is the same as `6 * x`. Without something in between, a hundred layers can do no more than one. So we put a small **bend** between the layers: the **activation function**. A simple one replaces negative numbers with 0. It is called `relu`. With enough bends, a network can follow any shape, just as many short straight lines can draw a circle.

**By hand.** A tiny network with two weights: 1.5 and 2. The input is 2, and the right answer is 5.

| Calculation | Number |
|---|---|
| first layer: 1.5 × 2 | 3 |
| bend: 3 is not negative, so it stays | 3 |
| second layer: 2 × 3 | 6 |
| loss: (6 − 5)² | 1 |

Now the gradients. We go **backward**, from the loss to the input, and ask at each place: "how much does this number matter?"

1. The guess is 1 too high, so its gradient is 2 × 1 = 2.
2. The second weight was multiplied by 3. Its gradient is 2 × 3 = **6**.
3. The number 3 in the middle was multiplied by 2. Its gradient is 2 × 2 = 4.
4. The bend let the number through, so it stays 4. For a negative number, it would become 0.
5. The first weight was multiplied by the input 2. Its gradient is 4 × 2 = **8**.

This way back is called **backpropagation**. It is only multiplication, one layer after the other. PyTorch does the same for millions of weights.

```python
first = torch.tensor(1.5, requires_grad=True)
second = torch.tensor(2.0, requires_grad=True)
guess = second * torch.relu(first * 2.0)
loss = (guess - 5.0) ** 2
loss.backward()
print("guess:", guess.item(), "loss:", loss.item())
print("gradient of the second weight:", second.grad.item())
print("gradient of the first weight: ", first.grad.item())
```

**Expected output:**

```text
guess: 6.0 loss: 1.0
gradient of the second weight: 6.0
gradient of the first weight:  8.0
```

## 6. Let a network paint

Now we use all of this. The task: **give the network a place, and it answers with the color at this place.** Two numbers go in (how far down, how far right), and three come out (red, green, and blue).

First we need a picture. You may skip the details of this function. It draws a face from circles, and the numbers are colors from 0 to 1.

```python
def face_picture(size=48):
    """A yellow face on a blue background, with shape [size, size, 3]."""
    line = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(line, line, indexing="ij")

    def disk(x0, y0, radius):
        return ((x - x0) ** 2 + (y - y0) ** 2 < radius**2)[..., None]

    mouth = disk(0, 0.05, 0.55) & ~disk(0, -0.12, 0.55) & (y > 0.1)[..., None]
    eyes = disk(-0.3, -0.25, 0.13) | disk(0.3, -0.25, 0.13)
    blue, yellow, dark = torch.tensor([[0.1, 0.3, 0.7], [1.0, 0.8, 0.2], [0.2, 0.1, 0.1]])
    return torch.where(eyes | mouth, dark, torch.where(disk(0, 0, 0.85), yellow, blue))


def places_of(picture):
    """The two numbers (down, right) of every pixel, from -3 to 3, with shape [pixels, 2]."""
    line = torch.linspace(-3, 3, len(picture))
    return torch.cartesian_prod(line, line)
```

Now the network. `nn.Linear(2, 64)` is a layer: it takes 2 numbers and gives 64. `nn.Sequential` puts layers behind each other, and `nn.ReLU` is our bend from section 5. A network like this is called a **multilayer perceptron (MLP)**.

```python
def painter(width=64, bend=nn.ReLU):
    """A small network: a place goes in, a color comes out."""
    return nn.Sequential(
        nn.Linear(2, width), bend(),
        nn.Linear(width, width), bend(),
        nn.Linear(width, width), bend(),
        nn.Linear(width, 3),
    )  # fmt: skip
```

**The training loop.** Look for the four steps from the circle at the top. Three details are new:

- **A batch.** We do not use all 2,304 pixels in each step. We take 512 random ones. That is faster, and it works just as well.
- **An optimizer.** It changes all weights for us. `AdamW` is a clever version of our rule from section 4. It chooses a good step size for each weight.
- **`zero_grad`.** PyTorch *adds* new gradients to the old ones. So we must delete the old ones first.

```python
def paint(network, picture, steps=1500, learning_rate=5e-3):
    """Teach the network the picture. Returns the loss of every step."""
    places, colors, losses = places_of(picture), picture.flatten(0, 1), []
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate)
    for _ in range(steps):
        batch = torch.randint(len(places), (512,))
        guess = network(places[batch])  # 1. guess
        loss = ((guess - colors[batch]) ** 2).mean()  # 2. how wrong?
        optimizer.zero_grad()
        loss.backward()  # 3. which way?
        optimizer.step()  # 4. change the weights a little
        losses.append(loss.item())
    return losses


torch.manual_seed(0)  # always the same "random" numbers
picture, network = face_picture(), painter()
losses = paint(network, picture)
print(f"weights in the network: {sum(p.numel() for p in network.parameters())}")
print(f"loss at the start: {losses[0]:.2f}")
print(f"loss at the end:   {sum(losses[-50:]) / 50:.2f}")
```

**Expected output:** your numbers may differ a little.

```text
weights in the network: 8707
loss at the start: 0.27
loss at the end:   0.00
```

**Look at the result**, not only at the loss. We ask the network for the color of every pixel.

And we check the claim from section 5: does the bend really matter? We train the same network again without it. `nn.Identity` is a layer that does nothing.

```python
@torch.no_grad()  # we only look now, so no gradients are needed
def painted(network, size=48):
    """The network's picture, as numbers from 0 to 1."""
    picture = torch.zeros(size, size, 3)
    return network(places_of(picture)).view(size, size, 3).clamp(0, 1)


def show(**pictures):
    """Draw pictures side by side, with their names."""
    figure, axes = plt.subplots(1, len(pictures), figsize=(3 * len(pictures), 3.3))
    for axis, (name, picture) in zip(axes, pictures.items(), strict=True):
        axis.imshow(picture)
        axis.set_title(name.replace("_", " "))
        axis.axis("off")
    figure.tight_layout()


torch.manual_seed(0)
straight = painter(bend=nn.Identity)
straight_losses = paint(straight, picture)
print(f"loss without a bend: {sum(straight_losses[-50:]) / 50:.2f}")
show(goal=picture, with_bend=painted(network), without_bend=painted(straight))
plt.show()
```

**Expected output:** your number may differ a little.

```text
loss without a bend: 0.07
```

![Three pictures. The first is the goal, a yellow face on blue. The second, with the bend, shows the same face with eyes and mouth, but with soft edges. The third, without the bend, shows only a soft change from one dull color to another](media/painted.png)

Both networks have the same number of weights. But without the bend, the network can only make one even change of color across the picture. This is the measured proof that bends matter.

## 7. The same thing as a program

In every chapter, you can also run all steps with one command. It reads its settings from a small file, says how long it will take, and saves the result. The class `Run` does this work, and you do not need to know how.

```python
from PIL import Image

from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command


def run_chapter(argv):
    """Teach a network the face, and save a movie of its progress."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch01", device=device, resume=resume, data="face-picture-1")
    picture = face_picture().to(device)
    places, colors = places_of(picture).to(device), picture.flatten(0, 1)
    network, moments = painter(config.model.width).to(device), []
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.train.lr)

    def make_loss():
        batch = torch.randint(len(places), (config.train.batch,), device=device)
        return ((network(places[batch]) - colors[batch]) ** 2).mean()

    seconds = seconds_per_step(lambda: make_loss().backward())
    print(estimate_training(seconds, config.train.steps, config.run.max_hours))
    for step in run.steps(network, optimizer):
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
            with torch.no_grad():
                moments.append(network(places).view_as(picture).clamp(0, 1).cpu())
    with torch.no_grad():
        difference = ((network(places) - colors) ** 2).mean().item()
    save_movie(run.samples / "movie.gif", moments)
    run.finish({"picture_loss": difference})
    print(f"loss for the whole picture: {difference:.4f}")
    print(f"Watch the result: {run.samples / 'movie.gif'}")
```

The last helper turns the saved moments into a movie.

```python
def save_movie(path, moments, scale=5):
    """Save pictures with numbers from 0 to 1 as an animation, with a rest at the end."""
    frames = []
    for moment in moments:
        pixels = (255 * moment.numpy()).round().astype(np.uint8)
        frames.append(Image.fromarray(pixels.repeat(scale, 0).repeat(scale, 1)))
    if frames:  # a resumed run that was already finished has no new moments
        waits = [80] * (len(frames) - 1) + [2000]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=waits, loop=0)


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch01_just_enough/summary.py --config chapters/ch01_just_enough/configs/smoke.toml
```

It prints where it saved the movie. You can change any setting at the end of the line, for example `train.steps=300`.

## Break it on purpose

The learning rate says how far each step goes. What happens if we take much larger steps to be faster?

**Predict first.** In section 4, the learning rate 0.1 led quickly to 3. Now we take 0.3. Calculate the first step by hand: the gradient is −16. Where do you land?

```python
print("learning rate 0.1:", walk(0.1, steps=5))
print("learning rate 0.3:", walk(0.3, steps=5))

torch.manual_seed(0)
broken = painter()
broken_losses = paint(broken, picture, learning_rate=1.0)
print("worse than without a bend:", sum(broken_losses[-50:]) / 50 > 0.07)
show(small_steps=painted(network), steps_too_large=painted(broken))
plt.show()
```

**Expected output:**

```text
learning rate 0.1: [2.6, 2.92, 2.984, 2.997, 2.999]
learning rate 0.3: [5.8, -0.92, 8.488, -4.683, 13.756]
worse than without a bend: True
```

![Left: the face, painted with a small learning rate. Right: with a learning rate that is too high, the whole picture has a single flat color](media/too_fast.png)

**Look at the second line.** The first step jumps from 1 to 5.8, far past the 3. The next one jumps back even further. Each step lands higher on the other side of the valley, and the weight never arrives. In the network, the same thing happens to thousands of weights at once.

**How to detect it:** plot or print the loss. It jumps up and down, grows, or becomes `nan`, which means "not a number".

**How to fix it:** divide the learning rate by 10 and try again. If the training is calm but very slow, multiply it by 3.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| The loss grows or becomes `nan` | The learning rate is too high | Divide it by 10 |
| The loss hardly moves | The learning rate is too low, or `optimizer.step()` is missing | Multiply it by 3, and check the four steps |
| The loss falls, then jumps strangely | `zero_grad` is missing, so old gradients pile up | Call it before each `backward()` |
| An error speaks of shapes | Two grids do not fit together | Print both shapes just before the error |
| The picture is only a soft change of color | The bends are missing | Put an activation function between the layers |

## In real models

Large models use the same circle of four steps. In the training code of Meta's open model DiT, the file [train.py](https://github.com/facebookresearch/DiT/blob/main/train.py) contains the lines `opt.zero_grad()`, `loss.backward()`, and `opt.step()`.

- **The same:** guess, loss, gradient, change. Even the optimizer is `AdamW`.
- **Different:** the network has hundreds of millions of weights, and many graphics cards share the work.

## Scale-up path

- **10 times larger:** a graphics chip becomes useful. It does thousands of small multiplications at the same time.
- **100 times larger:** the learning rate needs more care. Large runs start with tiny steps, go faster, and slow down at the end. You will see this in later chapters.

## Recap

- A tensor is a grid of numbers, and its shape says how large it is in each direction.
- The loss is one number that says how wrong the model is.
- The gradient says for each weight which way the loss goes up, so we step the other way.
- A neural network is many layers with bends between them, and without bends it is only one layer.
- A learning rate that is too high makes the training jump around instead of settling down.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** The weight is 3, x is 2, and the right answer is 4. What is the loss?

- A. 2
- B. 4
- C. 10

<details>
<summary>Show the answer</summary>

**B.** The guess is 3 × 2 = 6. The mistake is 6 − 4 = 2, and 2 squared is 4.

</details>

**Question 2.** The gradient of a weight is −5. What should you do with this weight?

- A. Make it a little larger
- B. Make it a little smaller
- C. Set it to 5

<details>
<summary>Show the answer</summary>

**A.** A negative gradient says that a larger weight makes the loss smaller. The rule subtracts the gradient, and minus a negative number is plus.

</details>

**Question 3.** What happens if you remove all bends from a network with 10 layers?

- A. It learns the same things, only slower
- B. It crashes
- C. It can do no more than a single layer

<details>
<summary>Show the answer</summary>

**C.** Multiplying again and again is the same as multiplying once. Only the bends let a network follow a complicated shape.

</details>

**Question 4.** Your loss is 0.4, then 3, then 80, then `nan`. What do you try first?

- A. Train longer
- B. Divide the learning rate by 10
- C. Use more layers

<details>
<summary>Show the answer</summary>

**B.** The loss grows with every step, so each step jumps too far. Smaller steps are the cure.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Foundations](../../docs/resources.md#4-foundations): the best free courses and videos, if you want to know more.
- [Suggested learning path](../../docs/resources.md#3-suggested-learning-path): how the pieces of this course fit together.
- [The short version](../../docs/resources.md#1-the-short-version): where this road leads.

If a word in PyTorch or a formula is new to you, open the [framework primer](../../appendices/appA_framework_primer/README.md) or the [math refresher](../../appendices/appB_math_refresher/README.md).

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
