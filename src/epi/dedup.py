"""Near-duplicate search with perceptual hashes (dHash) and CLIP."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .clip import embed_paths


def dhash(im, size):
    """Difference hash: size x size bits saying where the image gets brighter."""
    g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def hamming(A, B, n_bits):
    """Bit differences between every row of A and every row of B (0/1 matrices)."""
    same = A @ B.T + (1 - A) @ (1 - B).T
    return n_bits - same


# ---------------------------------------------------------------- inside our dataset (64-bit hash)


def split_duplicates(fused_dir, max_dist=8):
    """Compare test/val images with train (and test with val).
    Returns a summary table and the list of close pairs."""
    hashes, md5s, names = {}, {}, {}
    for split in ["train", "valid", "test"]:
        paths = sorted((Path(fused_dir) / split / "images").iterdir())
        names[split] = [p.name for p in paths]
        with_hash = []
        for p in paths:
            with Image.open(p) as im:
                with_hash.append(dhash(im, 8))
        hashes[split] = np.array(with_hash, dtype=np.float32)
        md5s[split] = {hashlib.md5(p.read_bytes()).hexdigest() for p in paths}

    rows, pairs = [], []
    for a, b in [("test", "train"), ("valid", "train"), ("test", "valid")]:
        dist = hamming(hashes[a], hashes[b], 64)
        dmin, idx = dist.min(axis=1), dist.argmin(axis=1)
        rows.append(
            {
                "comparison": f"{a} vs {b}",
                "images": len(dmin),
                "exact_copies": len(md5s[a] & md5s[b]),
                "dist_0": int((dmin == 0).sum()),
                "dist_<=4": int((dmin <= 4).sum()),
                "dist_<=8": int((dmin <= 8).sum()),
                "pct_<=4": round(100 * (dmin <= 4).mean(), 1),
            }
        )
        for i in np.where(dmin <= max_dist)[0]:
            pairs.append(
                {
                    "split_a": a,
                    "image_a": names[a][i],
                    "split_b": b,
                    "image_b": names[b][idx[i]],
                    "distance": int(dmin[i]),
                }
            )

    pairs = pd.DataFrame(pairs)
    if len(pairs):
        pairs["sources"] = pairs["image_a"].str.split("_").str[0] + " -> " + pairs["image_b"].str.split("_").str[0]
    return pd.DataFrame(rows), pairs


# ---------------------------------------------------------------- external datasets (256-bit hash + CLIP)


def orientations(im):
    """8 versions: 4 rotations x (normal, mirrored). One source dataset contains rotated copies."""
    return [base.rotate(angle, expand=True) for base in [im, ImageOps.mirror(im)] for angle in [0, 90, 180, 270]]


class DuplicateIndex:
    """Fingerprints of our own images, to check external images against them."""

    def __init__(self, ref_paths, clip, hash_size=16):
        self.paths = list(ref_paths)
        self.clip = clip
        self.hash_size = hash_size
        self.n_bits = hash_size * hash_size
        self.hashes = np.array([dhash(Image.open(p), hash_size) for p in self.paths], dtype=np.float32)
        self.embeddings = embed_paths(clip, self.paths)

    def search(self, ext_paths, batch=500):
        """For each external image: smallest dHash distance (over 8 orientations)
        and highest CLIP similarity with our dataset."""
        n = len(ext_paths)
        d_min, d_idx = np.zeros(n, int), np.zeros(n, int)
        for i in range(0, n, batch):
            chunk = ext_paths[i : i + batch]
            H = np.array(
                [dhash(v, self.hash_size) for p in chunk for v in orientations(Image.open(p))],
                dtype=np.float32,
            )
            d = hamming(H, self.hashes, self.n_bits).reshape(len(chunk), 8, -1).min(axis=1)
            d_min[i : i + len(chunk)], d_idx[i : i + len(chunk)] = d.min(axis=1), d.argmin(axis=1)

        E = embed_paths(self.clip, ext_paths)
        s_max, s_idx = np.zeros(n), np.zeros(n, int)
        for i in range(0, n, 2000):
            sims = E[i : i + 2000] @ self.embeddings.T
            s_max[i : i + 2000], s_idx[i : i + 2000] = sims.max(axis=1), sims.argmax(axis=1)

        return pd.DataFrame(
            {
                "image": [p.name for p in ext_paths],
                "dhash_dist": d_min,
                "dhash_closest": [self.paths[k].name for k in d_idx],
                "clip_sim": s_max.round(3),
                "clip_closest": [self.paths[k].name for k in s_idx],
            }
        )
