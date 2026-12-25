"""Optional: look at the answers of the open text reader T5-small.

Run: uv run --group compare python chapters/ch10_control/bonus/open_text_reader.py
It downloads about 250 MB once, and works on a processor alone. License: Apache-2.0.
"""

import sys

import torch
import torch.nn.functional as F

from flowworld.core.reused import NotInstalled, load_reused

PROMPTS = ["a red ball", "a crimson sphere", "a blue square", "a cat sleeps on a sofa"]


@torch.no_grad()
def main():
    """Print how alike each prompt is to the first one, from -1 to 1."""
    try:
        model = load_reused("t5-small", "transformers", "T5EncoderModel").eval()
        cutter = load_reused("t5-small", "transformers", "AutoTokenizer")
    except NotInstalled as message:
        print(message, file=sys.stderr)
        return 1
    print("pieces of words:", cutter.tokenize(PROMPTS[1]))
    lists = []
    for prompt in PROMPTS:
        seen = model(**cutter(prompt, return_tensors="pt")).last_hidden_state[0]
        lists.append(seen[:-1].mean(0))  # the last token only says "end"
    for prompt, numbers in zip(PROMPTS, lists, strict=True):
        print(f"{F.cosine_similarity(numbers, lists[0], dim=0).item():5.2f}  {prompt}")
    print("A simple average mostly counts equal words. So do not use it to compare meanings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
