# CoinRun recordings

Short videos of a simple jump-and-run game, together with the button that was pressed at each moment.

| | |
|---|---|
| **Source** | [p-doom/coinrun-dataset](https://huggingface.co/datasets/p-doom/coinrun-dataset) on Hugging Face |
| **Revision** | `aaf8f4c8a77c6059ace243a1e4838ece7eb4fdd1` |
| **Size** | 50 million frames with 64 × 64 pixels, 63.6 GB in 6,141 files. We use a sample of 64 clips with 32 frames, about 2 MB |
| **License** | the dataset is marked CC0 1.0. The pictures of the game have their own licenses, see below |
| **Which chapters use it** | 09 (cleaning data) and 10 (control). The pro tier of the capstone will use more of it |

## How it was collected

A program played the game CoinRun from the [Procgen Benchmark](https://github.com/openai/procgen) and pressed **random buttons**. No person played, and the recordings show no people. Each recording has up to 160 frames and one of 15 actions per frame. CoinRun comes from the paper of [Cobbe et al., 2020](https://arxiv.org/abs/1912.01588), and the recordings from the project [Jasmine](https://github.com/p-doom/jasmine).

## Limits

- **Random play.** The figure often stands still or jumps on the spot. Good play is missing, so a model cannot learn it.
- **Only one game.** A model trained on it knows nothing about the real world.
- **No sound and no captions.** Our sample gives every clip the same simple caption.
- **Repeated levels.** Long games are cut into several recordings, so many clips show the same level. Chapter 09 shows how to find near copies.
- **The files are Python pickles.** A pickle can run code when it is opened. Our tool `tools/make_coinrun_sample.py` accepts only plain numbers and arrays. Do not open the original files with `pickle.load`.

## Credits for the pictures

The game's own list is [ASSET_LICENSES.md](https://github.com/openai/procgen/blob/master/ASSET_LICENSES.md). The list covers all games of the benchmark, and does not say which game uses which picture. So we credit every entry that asks for it, in case it can be seen in our sample.

| Pictures | By | License |
|---|---|---|
| Figures, ground, boxes, and coins | [Kenney](https://www.kenney.nl/assets) | CC0 (credit not required) |
| Frog | [GameArtGuppy](https://www.gameartguppy.com/shop/frog-lilypad/) | CC BY 4.0 |
| [Mountain](https://ansimuz.itch.io/mountain-dusk-parallax-background) and [forest](https://ansimuz.itch.io/parallax-forest) backgrounds | ansimuz | CC BY 4.0 |
| [Top-down backgrounds](https://opengameart.org/content/backgrounds-topdown-games) | davis123 | CC BY 3.0 |
| [Underwater](https://opengameart.org/content/2d-background-underwater) and [2D background set](https://opengameart.org/content/2d-backgrounds-set) | Alucard | CC BY 3.0 |
| [Underwater background](https://opengameart.org/content/underwater-bg) | SugarMoonWitch | CC BY 3.0 |
| [Parallax](https://opengameart.org/content/parallax-2d-backgrounds), [fantasy](https://opengameart.org/content/fantasy-cartoon-game-backgrounds), and [beach](https://opengameart.org/content/beach-2d-backgrounds) backgrounds | CraftPix.net 2D Game Assets | OGA BY 3.0 |

**Changes:** the game drew these pictures into small frames. We cut clips from them and changed nothing else.

## How to get the sample

The sample is **not published yet**. Until then, you can make the same file yourself. It needs Linux or a Mac with an Apple chip, because the package that reads the original files exists only there.

1. Download [this file](https://huggingface.co/datasets/p-doom/coinrun-dataset/resolve/aaf8f4c8a77c6059ace243a1e4838ece7eb4fdd1/test/data_0000.array_record) (10.6 MB).
2. Run this command in the project folder, with the path of your download:

```bash
uv run --with array-record==0.10.0 python tools/make_coinrun_sample.py data_0000.array_record data/coinrun_sample.npz
```

## An alternative

[p-doom/doom-dataset](https://huggingface.co/datasets/p-doom/doom-dataset) is also marked CC0. We could not confirm which game pictures it uses, so the course does not use it. For a world without any license question, use our own Practice World.
