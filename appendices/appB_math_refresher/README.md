# Appendix B: Math refresher

This course needs a small amount of school math. Each part has a plain explanation, an example with numbers, and the same thing in code. Skip whatever you already know.

## 1. Vectors: numbers that belong together

A **vector** is a list of numbers. A point on a map is a vector with two numbers: how far right, and how far up.

Add two vectors by adding each part. (1, 2) + (3, 1) = (4, 3). This is like walking the first arrow and then the second.

The **length** of an arrow comes from the rule of Pythagoras. The arrow (3, 4) has the length √(9 + 16) = 5.

```python
import torch

a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 1.0])
print(a + b)                                # tensor([4., 3.])
print(torch.tensor([3.0, 4.0]).norm())      # tensor(5.)
```

## 2. Dot product: how similar are two arrows?

Multiply the matching parts, then add. (1, 2) · (3, 1) = 1 × 3 + 2 × 1 = 5.

The result is large and positive when both arrows point the same way. It is 0 when they form a right angle, and negative when they point apart. Attention, in chapter 04, uses this to find related pieces of a picture.

```python
import torch

print(torch.tensor([1.0, 2.0]) @ torch.tensor([3.0, 1.0]))   # tensor(5.)
print(torch.tensor([1.0, 0.0]) @ torch.tensor([0.0, 1.0]))   # tensor(0.)
```

## 3. Matrices: many dot products at once

A **matrix** is a table of numbers. Multiplying a matrix with a vector makes one dot product per row. One layer of a model does exactly this.

By hand, with the rows (1, 0) and (2, 3) and the vector (4, 5): the first row gives 4, and the second gives 8 + 15 = 23.

```python
import torch

table = torch.tensor([[1.0, 0.0], [2.0, 3.0]])
print(table @ torch.tensor([4.0, 5.0]))   # tensor([ 4., 23.])
```

The sizes must fit: the table has as many columns as the vector has numbers.

## 4. Mixing two values

To go from one value to another in a straight line, mix them. With `t` from 0 to 1:

$$x_t = (1 - t) \cdot a + t \cdot b$$

In words: take a share of `a` and a share of `b`, and both shares add up to 1. With a = 2, b = 6, and t = 0.25, we get 0.75 × 2 + 0.25 × 6 = 3.

```python
a, b, t = 2.0, 6.0, 0.25
print((1 - t) * a + t * b)   # 3.0
```

This one line is the heart of flow matching. There, `a` is noise and `b` is a video.

## 5. Speed: how fast something changes

If a ball moves from 2 to 6 in 1 second, its speed is 6 − 2 = 4 per second. On a straight path, the speed is the same everywhere.

If you know where you are and how fast you move, you can guess where you will be. From 3, with a speed of 4, after 0.5 seconds: 3 + 0.5 × 4 = 5. Moving in small steps like this is called the **Euler method**.

```python
place, speed = 3.0, 4.0
for _ in range(5):          # 5 steps of 0.1 seconds
    place = place + 0.1 * speed
print(round(place, 6))      # 5.0
```

## 6. Slope: the direction that makes things better

The **slope** says how much a result changes when its input grows a little. For x², the slope at 3 is 6. Test it: 3² = 9 and 3.01² = 9.0601. The result grew by about 0.06, which is 6 times 0.01.

When a result depends on many numbers, each number has its own slope. All slopes together are called the **gradient**. Training walks against the gradient, so the loss goes down.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
(x ** 2).backward()
print(x.grad)                               # tensor(6.)
print(round((3.01 ** 2 - 9) / 0.01, 2))     # 6.01
```

## 7. Averages and spread

The **mean** is the average. The **variance** says how far the values lie from it: take each distance, square it, and average. The **standard deviation** is the square root of the variance.

For the values 1, 3, and 5, the mean is 3. The distances are −2, 0, and 2, so the variance is (4 + 0 + 4) / 3 ≈ 2.67. The standard deviation is about 1.63.

```python
import torch

x = torch.tensor([1.0, 3.0, 5.0])
print(x.mean())                    # tensor(3.)
print(x.std(correction=0))         # tensor(1.6330)
```

## 8. Random numbers and normal noise

**Normal noise** is random, but not every value is equally likely. Most values are near 0, about two thirds lie between −1 and 1, and values beyond 3 are rare. Its mean is 0 and its standard deviation is 1.

```python
import torch

torch.manual_seed(0)
noise = torch.randn(100_000)
print(round(noise.mean().item(), 1))                      # 0.0 or -0.0
print(round(noise.std().item(), 1))                       # 1.0
print(round((noise.abs() < 1).float().mean().item(), 1))  # 0.7
```

A **distribution** says which values are possible, and how likely each one is. A model that makes videos learns a distribution: likely videos look real, and unlikely ones do not.

## 9. Two functions you will meet

**Softmax** turns any numbers into shares that add up to 1. Larger numbers get larger shares.

```python
import torch

shares = torch.softmax(torch.tensor([1.0, 2.0, 3.0]), dim=0)
print(shares)         # tensor([0.0900, 0.2447, 0.6652])
print(shares.sum())   # tensor(1.)
```

**Sigmoid** turns any number into a value between 0 and 1. For 0, it gives exactly 0.5.

```python
import torch

print(torch.sigmoid(torch.tensor([-2.0, 0.0, 2.0])))   # tensor([0.1192, 0.5000, 0.8808])
```

## 10. Sine and cosine: numbers that repeat

Both functions go up and down between −1 and 1, like a point on a turning wheel. A slow wave and a fast wave together can mark any position, just as the hour hand and minute hand mark any time. Models use this to know where a piece of a picture belongs.

```python
import math

print(math.sin(0), math.cos(0))              # 0.0 1.0
print(round(math.sin(math.pi / 2), 6))       # 1.0
```

## Learn more

See [Foundations](../../docs/resources.md#4-foundations) in our list of resources.
