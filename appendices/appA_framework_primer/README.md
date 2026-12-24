# Appendix A: Framework primer

PyTorch is the tool we use to build models. You need only a small part of it for this course, and this page shows that part. Each block runs on its own, and the comments show what it prints.

New to neural networks? Chapter 01 explains the ideas. This page only explains the tool.

## 1. Tensors: grids of numbers

A **tensor** is a grid of numbers. A single number, a list, a table, and a video are all tensors with different shapes.

```python
import torch

table = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(table.shape)  # torch.Size([2, 3])
print(table[0])     # tensor([1., 2., 3.])
print(table[:, 1])  # tensor([2., 5.])
```

The shape `[2, 3]` means 2 rows with 3 numbers each. `table[:, 1]` means "from all rows, take column 1". Counting starts at 0.

Most mistakes in this field are shape mistakes. When something is odd, print `.shape` first.

## 2. Calculating with whole grids

Operations work on every number at once, so you rarely write loops.

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0])
print(a * 2)                # tensor([2., 4., 6.])
print(a + a)                # tensor([2., 4., 6.])
print((a ** 2).mean())      # tensor(4.6667)
```

What if the shapes differ? PyTorch repeats the smaller one where a size is 1. This is called **broadcasting**.

```python
import torch

clips = torch.ones(2, 3)                 # 2 clips with 3 numbers each
strength = torch.tensor([[10.0], [20.0]])  # one number per clip, shape [2, 1]
print(clips * strength)
# tensor([[10., 10., 10.],
#         [20., 20., 20.]])
```

Broadcasting can hide a bug. Shapes `[2]` and `[2, 1]` give a result with shape `[2, 2]`, and no error appears.

## 3. Changing the shape

A picture of 4 × 4 pixels can become 4 patches of 2 × 2 pixels. No number changes, only the grouping.

```python
import torch

x = torch.arange(6)
print(x.view(2, 3))
# tensor([[0, 1, 2],
#         [3, 4, 5]])
print(x.view(2, 3).transpose(0, 1))
# tensor([[0, 3],
#         [1, 4],
#         [2, 5]])
```

`view` cuts the same row of numbers into new lines. `transpose` swaps rows and columns.

## 4. Gradients: which way to change a number

PyTorch can work out how a result changes when you change its inputs. Ask for it with `requires_grad=True`.

```python
import torch

w = torch.tensor(3.0, requires_grad=True)
loss = (w - 5) ** 2
loss.backward()
print(loss.item())  # 4.0
print(w.grad)       # tensor(-4.)
```

The gradient is −4. It is negative, so the loss falls when `w` grows. That is right, because the best value is 5.

Gradients add up until you clear them. Forgetting to clear them is a classic bug.

## 5. Models: numbers that can learn

A model is a class with layers and a `forward` function. PyTorch finds all its parameters for you.

```python
import torch
from torch import nn


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(2, 16)   # 2 numbers in, 16 out
        self.second = nn.Linear(16, 1)  # 16 numbers in, 1 out

    def forward(self, x):
        return self.second(torch.relu(self.first(x)))


model = Small()
print(sum(p.numel() for p in model.parameters()))  # 65
print(model(torch.zeros(4, 2)).shape)              # torch.Size([4, 1])
```

Check the 65 by hand. The first layer has 2 × 16 weights and 16 offsets, which makes 48. The second has 16 × 1 weights and 1 offset, which makes 17.

## 6. The training loop

Every model in this course is trained with the same five lines. Here a model learns to add two numbers.

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Linear(2, 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
for step in range(500):
    x = torch.rand(32, 2)                   # 32 pairs of numbers
    target = x.sum(dim=1, keepdim=True)     # the right answers
    loss = ((model(x) - target) ** 2).mean()  # 1. how wrong is it?
    optimizer.zero_grad()                   # 2. forget the old gradients
    loss.backward()                         # 3. work out the new ones
    optimizer.step()                        # 4. change the model a little
answer = model(torch.tensor([[0.2, 0.3]])).item()
print(round(answer, 1))  # 0.5
```

The fifth line is the one that gets a batch. Everything else in this course is a better model or better data.

## 7. Running on a graphics chip

Graphics chips do many calculations at once. The model and the data must be on the same device.

```python
import torch

if torch.cuda.is_available():
    device = "cuda"  # NVIDIA
elif torch.backends.mps.is_available():
    device = "mps"   # Apple
else:
    device = "cpu"
x = torch.ones(2, 2, device=device)
print(x.sum().item())  # 4.0
```

The course does this for you with `--device auto`.

## 8. When you do not want to train

When you only use a model, switch gradients off. It saves memory and time.

```python
import torch
from torch import nn

model = nn.Linear(2, 1)
with torch.no_grad():
    y = model(torch.zeros(1, 2))
print(y.requires_grad)  # False
```

## Common error messages

| Message contains | What it means | What to do |
|---|---|---|
| `shapes cannot be multiplied` | The last size of the input does not fit the layer | Print both shapes |
| `Expected all tensors to be on the same device` | Model and data are on different devices | Move both with `.to(device)` |
| `out of memory` | The batch or model is too large | Halve the batch first |
| `element 0 of tensors does not require grad` | Nothing in the calculation can learn | Look for `no_grad` or `detach` |

## Learn more

See [Foundations](../../docs/resources.md#4-foundations) in our list of resources.
