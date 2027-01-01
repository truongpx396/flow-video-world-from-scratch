# Contract: Results and Checkpoints

## Results: `results/<id>.json`

One file per reference measurement. It is the only source for numbers shown in chapters, `docs/targets.md`, and the efficiency ledger (Principle VII).

```json
{
  "id": "ch05-laptop",
  "kind": "reference",
  "owner": "ch05",
  "command": "python chapters/ch05_video/summary.py --config …/laptop.toml",
  "settings_sha": "…", "git_commit": "…", "seeds": [0, 1, 2],
  "hardware": "Apple M4 Pro, 24 GB", "torch": "2.16.0", "date": "2026-12-24",
  "metrics": { "motion": {"low": 0.0, "high": 0.0, "unit": "0-1"} },
  "minutes": 0, "peak_memory_gb": 0, "cost_usd": 0
}
```

(The zeros above only show the format.)

- `kind` is `trial` (feasibility), `reference` (what learners compare with), or `ledger` (one efficiency technique).
- Reference results use at least 3 seeds and show the lowest and highest value.
- A chapter refers to a number as `{{result:ch05-laptop.motion}}`. The build replaces it with the range and links to the file. A missing result shows "not yet measured", and that blocks release.
- For laptop runs, `peak_memory_gb` is the total memory in use on the machine, including the system. It must stay under 16. For GPU runs, it is the GPU's peak memory.
- Outside numbers are written in the text with a citation and never go into `results/`.

## Checkpoints: `artifacts/manifest.toml`

```toml
[[checkpoint]]
id = "ch11/causal"
made_by = "ch11"
result = "ch11-laptop"          # the run that produced it
license = "Apache-2.0"
bytes = 0                       # filled in at publish time
sha256 = "…"
urls = ["https://huggingface.co/…"]
```

- Weights use `safetensors` only, because it cannot run code when loaded.
- The chapter 00 model is bundled in the repository so the first clip needs no download. All other checkpoints are downloaded.
- A bundled file has a `[[bundled]]` entry with `id`, `file`, `made_by`, `note`, `license`, `bytes`, and `sha256`. A test compares the entry with the file. `flowworld fetch` does not list it. Until the chapter 05 laptop run is measured, `note` says which shorter run made the model, and `result` is missing.
- A checkpoint named in any settings file must exist in the manifest.
- A download with the wrong checksum is deleted and reported.
