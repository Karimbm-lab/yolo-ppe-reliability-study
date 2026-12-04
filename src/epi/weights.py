"""Model weights: download, integrity check, metadata."""

import hashlib
import urllib.request
from pathlib import Path

from .config import WEIGHTS_SHA256, WEIGHTS_URL


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_weights(path, url=WEIGHTS_URL):
    """Return the weights path, downloading them if needed, and check their hash."""
    path = Path(path)
    if not path.exists():
        if url is None:
            raise FileNotFoundError(f"{path} not found. Put the .pt file there or set WEIGHTS_URL.")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if sha256(path) != WEIGHTS_SHA256:
        raise ValueError(f"{path} is not the evaluated model (SHA-256 mismatch).")
    return path


def checkpoint_info(model):
    """Training metadata stored inside an ultralytics checkpoint."""
    args = model.ckpt["train_args"]
    return {
        "date": model.ckpt.get("date"),
        "data": args["data"],
        "epochs": args["epochs"],
        "imgsz": args["imgsz"],
        "classes": model.names,
    }
