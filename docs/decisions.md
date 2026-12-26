# Decision guides

Short answers to questions that every project has to decide. Each guide says when to take which way, and what would change our mind. More guides arrive with later chapters.

## Should I compress the video first?

A video model can work on pixels, or on the small latents of an autoencoder. Chapter 07 explains both.

| Your situation | Take | Why |
|---|---|---|
| Frames with 32 × 32 pixels or fewer | pixels | There is little to save, and one part less can fail |
| Frames with 64 × 64 pixels or more | latents | Fewer tokens. Each step gets much cheaper |
| Fine details matter, such as small text | test it first | What the decoder cannot draw, no model can show |
| You must react to a player at once | latents of single frames | Time compression makes the player wait for several frames |
| Long clips without a player | latents that also join frames | Neighboring frames are nearly equal |

**How to decide in an hour:** rebuild 50 of your clips with the autoencoder, without any video model. Look at them, and score them. If the rebuilt clips are not good enough, stop there.

**Build it or reuse it?** For real videos, reuse an open autoencoder. It has seen far more videos than you can collect. For a small world of your own, a self-built one is enough, and it is smaller and faster.

**What would change our mind:** some recent image models work directly on pixels with large patches. See [JiT](resources.md#6-diffusion-transformers). For video, we have not seen the same evidence yet.

## How do I feed in control?

"Control" is everything that you tell the model besides the noise: a prompt, a picture, a button, or the path of a camera. Chapter 10 builds all of these ways, except the last one.

| What you want to feed in | Take | Why |
|---|---|---|
| One fact for the whole clip, such as a label | add it to the flow time | Hardly any cost |
| One fact for each frame, such as a button | add it to the flow time of that frame | Each frame gets its own condition |
| A sentence | cross-attention | Each place in the video can ask for "its" word |
| Text and pictures that matter equally | put them in the row | All tokens look at each other. Longer rows cost more time |
| The first frame | give it the flow time 1 | No new part is needed |
| A picture for every frame, such as a sketch or depth | extra channels next to the noise | Places in the control fit places in the video |

**Three rules for all ways:**

1. Let new parts start as "do nothing", so that they cannot break a working model.
2. Drop the condition in about one of ten training examples, or guidance will not work.
3. Score the clips also against a **wrong** condition. If the score stays high, the model does not listen.

**What would change our mind:** your own measurements. Exercise 2 of chapter 10 compares the first three ways on your computer.

## Whole clip or step by step?

A video model can draw all frames at once (chapter 05), or one after the other (chapter 11). Both can use nearly the same network. The question is who may look at whom.

| Your situation | Take | Why |
|---|---|---|
| A finished film, made from a prompt | whole clip | Each frame can fit to the frames before **and** after it |
| Somebody presses buttons while the video runs | step by step | Later buttons do not exist yet |
| The video has no fixed end | step by step | It can always make one more frame |
| All buttons or camera moves are known before | whole clip | It has less drift, and the control works the same way |
| The first picture must appear quickly, but nobody plays | step by step, in groups of frames | Viewers can start to watch while the rest is made |

**What step by step costs you:**

1. **Drift.** Each frame builds on the model's own frames. Plan time for training on its own past (chapter 13).
2. **Memory.** You must decide which old frames the model keeps. A whole clip is always there.
3. **Leaks.** One wrong sign in the mask, and the training looks great while the model is useless. Test this first (see [the pattern](patterns.md#prove-that-nothing-leaks-from-the-future)).

**You can switch later.** Many teams first train a whole-clip model, because this is easier. Then they turn it into a model that works step by step. See [the resources](resources.md#8-autoregressive-video-and-world-models).

**What would change our mind:** a whole-clip model that is fast enough to make its whole clip again after each button.

## How to need fewer steps

Each step costs one or two questions to the model. So fewer steps are the most direct way to a fast model. First, find out **if you need a special training at all**: draw many videos from the same start with few steps, and compare their quality and variety with the slow way.

| Your situation | Take | Why |
|---|---|---|
| The past nearly decides the next frame | the slow model with fewer steps | There is only one good answer, so the average is right. This needs no training |
| Many good answers, and you have a good slow model | a student with a teacher (DMD) | It learns quickly, and keeps the skill of the teacher |
| The same, and the student also makes long videos frame by frame | a student that learns on its own outputs | The training looks like the real use, so it learns to live with its own mistakes |
| No slow model yet, or no memory for three models | a shortcut model | One training, one model. It can also trade speed for quality later, because it knows many jump sizes |

**What a fast student costs you:**

1. **Memory and time in the training.** Student, teacher, and critic must fit together. Each training step asks all three.
2. **Variety.** This is the first thing that you lose, and no quality score shows it. Measure it from the first day (chapter 14).
3. **A new training after each change.** If the slow model gets better, the student does not.

**We have no measured numbers for this choice yet.** They will come from the long run of chapter 14.

**What would change our mind:** a shortcut model that keeps as much quality and variety as a student with a teacher, in the same total time.

## How to add sound to a video model

First, ask if the sound must know the picture at all. Music can be added later by hand. A door that slams must fit to the frame, and this guide is about such sounds.

| Your situation | Take | Why |
|---|---|---|
| The videos are finished, and only sound is missing | a sound model that reads the finished frames | The picture cannot get worse, and the training is small |
| You have a good video model, and want both together | two linked streams | With links that start as "do nothing", the video model is not disturbed at first |
| You train everything from zero, and want simple code | one shared stream | Nearly no new weights, and only one kind of block |
| The sound is much simpler than the picture | two streams, with a small one for sound | Each stream gets the size that it needs |
| A player presses buttons while the world runs | sound tokens that see only the past | Later frames do not exist yet. Chapter 21 builds this |

**Three rules for all designs:**

1. **One clock.** Give positions in seconds, and not in tokens. This bug is easy to make and hard to see (chapter 16).
2. **Compress the sound first.** One second has 16,000 numbers, but only 40 tokens (chapter 15). Listen to rebuilt sounds before you train anything else.
3. **Measure the timing, and compare it with the sound of another clip.** Without this comparison, a busy clip looks better than it is.

**How exact must it be?** Our goal is an error below 100 ms, which is one frame.

**We have no measured numbers for this choice yet.** They will come from the long run of chapter 16, which trains both designs.

**What would change our mind:** one shared stream that reaches the same timing and the same picture quality as two streams.

## Build from scratch, or tune a finished model?

Building teaches you how everything works. Tuning gives you a useful model much sooner. So first ask what you want: to understand, or to use.

| Your situation | Take | Why |
|---|---|---|
| You want to understand these models | build a small one | This course does it on a laptop |
| Real videos, and a budget of one graphics card | tune an open model | It has seen far more videos than you can collect or pay for |
| A new object, person, or style | tune with small add-on tables (LoRA) | Few clips are enough, and the model forgets less |
| Your data is very different, such as medical pictures or a game | try tuning first, then build | An open model may know nothing that helps you. A short test shows it |
| A new kind of input, such as buttons | tune, with new parts that start as "do nothing" | The model keeps its skill while the new part learns |
| A small, closed world, and it must be very fast | build a small one | A large model is slow, and most of its knowledge is of no use here |
| No open model has a license that fits | build, or ask the owners | A tuned model keeps the rules of the original |

**Before you tune:**

1. **Read the license** of the weights, and not only of the code. See [the license traps](resources.md#15-license-traps).
2. **Score the model as it is.** Sometimes a better prompt is enough.
3. **Keep a test of the old skills.** Each tuning makes a model forget something. You see it only if you look.

**How to decide in a day:** tune an open model with 20 of your clips. If the result moves in the right direction, collect more. If nothing changes, look for another model before you think of building one.

**We have no measured numbers for this choice yet.** The long run of chapter 19 will compare add-on tables with full tuning, but only on our small world.

**What would change our mind:** a small model from scratch that beats a tuned open model on real videos, for the same money.
