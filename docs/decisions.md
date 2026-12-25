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
