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
