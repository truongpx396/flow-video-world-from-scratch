# Flow-Video-World-from-Scratch

Build a small video world model yourself, step by step. You start with moving dots and end with a tiny world that you can play, and that makes its own sound.

You need basic Python. No deep learning knowledge is needed, and most of the course runs on a laptop.

> **State of the course:** in preparation. No chapter is released yet. This page shows the plan, and each chapter gets a link here when it is released.

## What you will build

| Milestone | After chapter | What you can show |
|---|---|---|
| 1 | 05 | Your own model makes clips of moving objects |
| 2 | 10 | It follows a short text or a starting picture |
| 3 | 12 | You steer the generated world with the arrow keys |
| 4 | 14 | It reacts in real time |
| 5 | 16 | Picture and sound are made together |

At the end, one command builds the whole world and gives you a report card.

## Roadmap

```mermaid
flowchart TD
    P0["<b>Start</b><br/>00 First clip<br/>01 Just enough deep learning"]
    P1["<b>I. Flow to video</b><br/>02 Flow on 2D points<br/>03 Points to pictures<br/>04 The transformer<br/>05 Video (milestone 1)<br/>06 Is it any good?"]
    P2["<b>II. Efficient and controllable</b><br/>07 Compress video<br/>08 Train faster<br/>09 Data for video<br/>10 Text and image control (milestone 2)"]
    P3["<b>III. World models</b><br/>11 One step at a time<br/>12 Actions (milestone 3)<br/>13 Long worlds<br/>14 Real-time play (milestone 4)"]
    P4["<b>IV. Sound</b><br/>15 Sound as numbers<br/>16 Sound and picture (milestone 5)"]
    P5["<b>V. Pro</b><br/>17 Plan and scale<br/>18 Many GPUs<br/>19 Fine-tuning<br/>20 Smaller and faster"]
    C["<b>21 Capstone</b><br/>The whole world in one command"]
    P0 --> P1 --> P2
    P2 --> P3
    P2 --> P4
    P3 --> C
    P4 --> C
    P3 --> P5
```

In words: read the start and parts I and II in order. After that, parts III and IV can be read in any order. The capstone needs both of them. Part V needs only part III.

## Choose your track

| Track | For whom | Hardware |
|---|---|---|
| **Laptop** | You want to learn everything at small size | A recent laptop with 16 GB of memory |
| **Single GPU** | You also want larger and better models | One graphics card with 24 GB |
| **Scale-up** | You plan bigger training runs | One data-center graphics card, or several |
| **Practitioner** | You already train models, and want the video and world parts | One graphics card with 24 GB |

| Chapters | Laptop | Single GPU | Scale-up | Practitioner |
|---|---|---|---|---|
| 00 | required | required | required | required |
| 01 | required | required | optional | skip |
| 02–03 | required | required | required | optional |
| 04 | required | required | required | skip |
| 05–06 | required | required | required | required |
| 07–08 | required | required | required | required |
| 09–10 | required | required | required | optional |
| 11–14 | required | required | required | required |
| 15–16 | required | required | required | optional |
| 17–18 | optional | optional | required | optional |
| 19–20 | optional | required | required | required |
| 21 | required | required | required | optional |

Laptops without a fast graphics chip can do every quick run. For the longer ones, use the models we provide or a free cloud notebook.

## How much time do you need?

<!-- time plan: start -->
| Part | Chapters | Your own time | Computer time on a free T4 |
|---|---|---|---|
| Start | 00 to 01 | 2 to 5 hours | none |
| I. Flow to video | 02 to 06 | 5 to 13 hours | about 7 hours |
| II. Efficient and controllable | 07 to 10 | 4 to 11 hours | about 13 hours, and chapter 08 |
| III. World models | 11 to 14 | 4 to 10 hours | about 9 hours |
| IV. Sound | 15 to 16 | 2 to 5 hours | about 9 hours |
| V. Pro | 17 to 20 | 4 to 10 hours | about 3 hours |
| Capstone | 21 | 1 to 3 hours | about 10 hours |
| **Everything** | **00 to 21** | **20 to 57 hours** | **about 48 hours, and chapter 08** |
<!-- time plan: end -->

**Your own time** is what you spend at the desk: the low number is for reading, running the code, and the quiz, and the high one includes all exercises. It is a guess until learners tell us their times. Our goal is at most 15 hours for chapters 00 to 06.

**Computer time** is for the long training runs. The card works alone, and the runs are optional. Kaggle gave us 30 free hours per week. The [time plan](docs/time_plan.md) has the numbers for each chapter, and tips for Colab and Kaggle.

## Chapters

| # | Chapter | What you gain | Release |
|---|---|---|---|
| 00 | Setup and your first generated clip | See a clip in the first session | coming |
| 01 | Just enough deep learning | Train a tiny network | coming |
| 02 | Flow matching on 2D points | Turn noise into shapes | coming |
| 03 | From points to pictures | Make small pictures, and steer them | coming |
| 04 | Attention and the diffusion transformer | Build the main model | coming |
| 05 | From pictures to video | Train your own video model | coming |
| 06 | Is it any good? | Score clips, and find bugs from their look | coming |
| 07 | Compress the video first | Work with far fewer numbers | coming |
| 08 | Train faster | Measure what really helps on your computer | coming |
| 09 | Clean your data | Turn messy video files into good clips | coming |
| 10 | Tell the model what to show | Follow a prompt or a starting picture | coming |
| 11 | One frame after the other | Hide the future, and make videos without an end | coming |
| 12 | Press a button | Steer a world that your own model draws | coming |
| 13 | Worlds that last | Slow down the drift, and remember hidden things | coming |
| 14 | Few steps, fast worlds | Draw a frame in two steps, and play in your browser | coming |
| 15 | Make sound | Turn sound into a few numbers, and make new tones | coming |
| 16 | Sound that fits the picture | Connect picture and sound, and measure the timing in milliseconds | coming |
| 17 | Think in budgets | Plan a training before you pay for it, and add experts | coming |
| 18 | Many graphics cards, one model | Share the work, and prove that the result is the same | coming |
| 19 | Teach a finished model something new | Add an object from few clips, and tune with a judge | coming |
| 20 | Smaller, faster, and out of the door | Shrink a model, reuse work, and stream the video | coming |
| 21 | Capstone | Build the whole world with one command: playable, fast, and with sound | coming |

**Appendices**

| | Appendix | What you gain | Release |
|---|---|---|---|
| A | Framework primer | The few PyTorch commands that you need | coming |
| B | Math refresher | The little math of this course | coming |
| C | A map of open production models | Find each idea in real code | coming |
| E | Hardware and cost | Calculate time and money before you start | coming |
| G | Fine-tune an open video model | Teach a real model something new, and turn it into a world | coming |
| H | License guide | Know if you may use a model | coming |

## Set up

You need [uv](https://docs.astral.sh/uv/) and `git`.

```bash
git clone https://github.com/truongpx396/flow-video-world-from-scratch.git
cd flow-video-world-from-scratch
uv sync
uv run flowworld doctor
uv run flowworld clip
uv run flowworld play
```

`doctor` looks at your computer and suggests a track. `clip` makes a short clip with a small model that comes with the course. It had only a short training, so some of its objects still jump or fade.

The last command opens a small world in your browser. Steer the white ball with the arrow keys, and turn on your speakers. This one is the real Practice World, the model answer for all world models of this course. Later, you play in a world that your own model draws.

## Helpful pages

- [Conventions](docs/conventions.md): names, colors, and which end of the path is noise
- [Glossary](docs/glossary.md): every technical word in one sentence
- [Patterns Handbook](docs/patterns.md): good habits, and when not to use them
- [Decision guides](docs/decisions.md): which way to take, and why
- [Failure gallery](docs/failure_gallery.md), [expected results](docs/targets.md), and the [efficiency ledger](docs/ledger.md): they fill up as chapters are released
- [Hardware notes](docs/hardware_notes.md): what we tested on a free NVIDIA card, and how long each training takes there
- [Time plan](docs/time_plan.md): how long each chapter takes, for you and for a free graphics card
- [Resources](docs/resources.md): the best papers, courses, and code we found
- [Responsible use](docs/responsible_use.md): please read it before you share clips or models
- [Feedback](docs/feedback.md): tell us what was unclear. The [feedback log](docs/feedback_log.md) shows what we learned from it
- [How to contribute](CONTRIBUTING.md): fix something, share a result, or write a chapter

## License

Code is under [Apache-2.0](LICENSE). Text and images are under [CC BY 4.0](LICENSE-text). We thank the projects in our [credits](NOTICE).
