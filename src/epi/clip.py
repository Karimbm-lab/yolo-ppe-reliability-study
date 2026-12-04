"""CLIP image and text embeddings (used for duplicates and error analysis)."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .config import CLIP_NAME


@dataclass
class Clip:
    model: object
    processor: object
    tokenizer: object
    device: str


def load_clip(device=None):
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    return Clip(
        model,
        CLIPImageProcessor.from_pretrained(CLIP_NAME),
        CLIPTokenizer.from_pretrained(CLIP_NAME),
        device,
    )


@torch.no_grad()
def embed_images(clip, images, batch=64):
    """L2-normalised embeddings of PIL images."""
    out = []
    for i in range(0, len(images), batch):
        pix = clip.processor(images=images[i : i + batch], return_tensors="pt")["pixel_values"].to(clip.device)
        e = clip.model.visual_projection(clip.model.vision_model(pixel_values=pix).pooler_output)
        e = e / e.norm(dim=-1, keepdim=True)
        out.append(e.cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def embed_paths(clip, paths, batch=64):
    """Same as embed_images, but opens the files batch by batch (low memory)."""
    out = []
    for i in range(0, len(paths), batch):
        images = [Image.open(p).convert("RGB") for p in paths[i : i + batch]]
        out.append(embed_images(clip, images, batch=batch))
    return np.concatenate(out)


@torch.no_grad()
def embed_texts(clip, texts):
    tok = clip.tokenizer(texts, padding=True, return_tensors="pt").to(clip.device)
    e = clip.model.text_projection(clip.model.text_model(**tok).pooler_output)
    return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
