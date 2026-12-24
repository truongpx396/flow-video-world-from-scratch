# Conventions

The same thing has the same name, direction, and color in every chapter. Other projects make other choices, so this page also translates.

## Which end is noise?

In this course, time runs from noise to data:

| Flow time | What you have |
|---|---|
| `t = 0` | pure noise |
| `t = 0.5` | half noise, half data |
| `t = 1` | clean data, such as a video |

Three lines of code follow from this. They never change:

```python
x_t = (1 - t) * noise + t * data   # a point on the way
velocity = data - noise            # what the model learns to predict
x_next = x_t + step * velocity     # one small move toward the data
```

A tiny example: the noise is 2, the data is 6, and `t` is 0.25. Then `x_t` is 0.75 × 2 + 0.25 × 6 = 3. The velocity is 6 − 2 = 4. From 3, the remaining time is 0.75, and 3 + 0.75 × 4 = 6. We arrive at the data.

Do not confuse the two kinds of time. **Flow time** goes from noise to data. **Video time** counts frames. In code, flow time is `t`, and a frame number is `frame`.

## Reading other code

Many projects run time the other way. If you mix two directions, training still runs and the loss still falls, but the result is noise.

| Project | Noise is at | Data is at | The model predicts | To get our velocity |
|---|---|---|---|---|
| **This course** | `t = 0` | `t = 1` | data − noise | nothing to do |
| [Flow matching paper](https://arxiv.org/abs/2210.02747) | `t = 0` | `t = 1` | data − noise (nearly) | nothing to do |
| [SiT code](https://github.com/willisma/SiT) | `t = 0` | `t = 1` | data − noise | nothing to do |
| [Shortcut models code](https://github.com/kvfrans/shortcut-models) | `t = 0` | `t = 1` | data − noise (nearly) | nothing to do |
| [Diffusers, flow matching](https://github.com/huggingface/diffusers) | `sigma = 1` | `sigma = 0` | noise − data | flip the sign, and use `t = 1 - sigma` |
| [Wan 2.2 code](https://github.com/Wan-Video/Wan2.2) | `sigma = 1` | `sigma = 0` | noise − data | flip the sign, and use `t = 1 - sigma` |
| [Classic diffusion paper](https://arxiv.org/abs/2006.11239) | last step | step 0 | the noise | needs a formula, see chapter 02 |

"Nearly" means that a tiny amount of noise stays at the data end. Some projects also count time from 0 to 1000. Divide by 1000 first.

## Shared names

| Name in code | Meaning |
|---|---|
| `x` or `data` | clean training examples |
| `noise` | random numbers with the same shape as the data |
| `t` | flow time, from 0 to 1 |
| `x_t` | a mix of noise and data at flow time `t` |
| `velocity` | the direction and speed from noise to data |
| `model` | the neural network |
| `loss` | how wrong the model is. Lower is better |
| `steps` | number of small moves when sampling |
| `seed` | the number that makes random results repeatable |

Shapes are written in this order, and comments use these letters:

| Letter | Meaning |
|---|---|
| `B` | batch: how many examples at once |
| `T` | frames in a clip |
| `C` | channels, such as red, green, and blue |
| `H`, `W` | height and width in pixels |
| `N` | tokens: small pieces of a picture or clip |
| `D` | width of the model: numbers per token |

A batch of clips is `[B, T, C, H, W]`, with values from −1 (black) to 1 (full brightness).

## Shared colors

Diagrams and charts use only these colors. People with common kinds of color blindness can tell them apart, and a test checks this. Color is still never the only clue, so every line and box also has a label or its own shape.

| Meaning | Color | Name |
|---|---|---|
| Noise | `#E69F00` | orange |
| Data | `#0072B2` | dark blue |
| Model | `#009E73` | green |
| Velocity, arrows | `#CC79A7` | pink |
| Problem, broken result | `#A32A00` | dark red |
| Text and outlines | `#404040` | dark gray |
| Background | `#FFFFFF` | white |

Objects in the Practice World are brighter, because they appear on black: red `#E63C32`, blue `#3C6EFF`, yellow `#FAC81E`, and white `#F0F0F0`.
