# Generated from chapters/ch07_compress/main.py. Edit that file instead.
"""Library code explained in chapter 07."""

import hashlib

import torch

from flowworld.core.checkpoint import load_checkpoint, save_checkpoint


def fingerprint(model):
    """A short text that changes if any weight of the model changes."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode() + value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


@torch.no_grad()
def save_latents(path, autoencoder, make_batch, count, data):
    """Compress at least `count` clips and save them with their labels."""
    latents, labels, saved = [], [], 0
    while saved < count:
        clips, label = make_batch()
        latents.append(autoencoder.encode(clips).to("cpu", torch.float16))
        labels.append(label.cpu())
        saved += len(clips)
    tensors = {"latents": torch.cat(latents)[:count], "labels": torch.cat(labels)[:count]}
    save_checkpoint(path, tensors, {"autoencoder": fingerprint(autoencoder)}, data)


class LatentCache:
    """Random batches of saved latents. Refuses latents of another autoencoder."""

    def __init__(self, path, autoencoder, device="cpu"):
        tensors, facts = load_checkpoint(path)
        if facts["settings"]["autoencoder"] != fingerprint(autoencoder):
            raise ValueError(f"{path} was made by another autoencoder. Make it again")
        self.latents, self.labels, self.device = tensors["latents"], tensors["labels"], device

    def batch(self, count):
        """Latents [B, T, C, H, W] and labels [B]."""
        chosen = torch.randint(len(self.latents), (count,))
        return self.latents[chosen].to(self.device).float(), self.labels[chosen].to(self.device)
