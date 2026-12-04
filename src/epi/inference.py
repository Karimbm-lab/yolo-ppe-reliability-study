"""Inference variants compared without retraining: larger input, tiling,
one label per object."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _as_numpy(boxes):
    return {
        "box": boxes.xyxy.cpu().numpy(),
        "cls": boxes.cls.cpu().numpy().astype(int),
        "conf": boxes.conf.cpu().numpy(),
    }


def predict_full(model, images_dir, imgsz, batch=8):
    """Predict on whole images at a given input size. Returns predictions and ms/image."""
    preds = {}
    _sync()
    t0 = time.time()
    for r in model.predict(
        str(images_dir), imgsz=imgsz, conf=0.01, max_det=300, stream=True, verbose=False, batch=batch
    ):
        preds[Path(r.path).name] = _as_numpy(r.boxes)
    _sync()
    return preds, 1000 * (time.time() - t0) / len(preds)


def make_tiles(W, H, n, overlap=0.25):
    """Coordinates of n x n overlapping tiles."""
    tw, th = int(W / n * (1 + overlap)), int(H / n * (1 + overlap))
    xs = np.linspace(0, W - tw, n).astype(int) if n > 1 else [0]
    ys = np.linspace(0, H - th, n).astype(int) if n > 1 else [0]
    return [(int(x), int(y), int(min(x + tw, W)), int(min(y + th, H))) for y in ys for x in xs]


def predict_tiled(model, images_dir, n, imgsz_full, imgsz_tile=640, nms_iou=0.5, edge_margin=2):
    """Whole image + n x n tiles, merged with class-wise NMS (SAHI-style)."""
    preds = {}
    paths = sorted(Path(images_dir).iterdir())
    _sync()
    t0 = time.time()
    for path in paths:
        img = cv2.imread(str(path))  # BGR, as ultralytics expects
        H, W = img.shape[:2]
        r = model.predict(img, imgsz=imgsz_full, conf=0.01, max_det=300, verbose=False)[0]
        boxes, classes, confs = [r.boxes.xyxy.cpu()], [r.boxes.cls.cpu()], [r.boxes.conf.cpu()]

        tiles = make_tiles(W, H, n)
        results = model.predict(
            [img[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles], imgsz=imgsz_tile, conf=0.01, max_det=300, verbose=False
        )
        for (x0, y0, x1, y1), r in zip(tiles, results):
            b = r.boxes.xyxy.cpu().clone()
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            # Drop boxes cut by an inner tile edge: the object continues in another tile.
            cut = (
                ((b[:, 0] <= x0 + edge_margin) & bool(x0 > 0))
                | ((b[:, 1] <= y0 + edge_margin) & bool(y0 > 0))
                | ((b[:, 2] >= x1 - edge_margin) & bool(x1 < W))
                | ((b[:, 3] >= y1 - edge_margin) & bool(y1 < H))
            )
            keep = ~cut
            boxes.append(b[keep])
            classes.append(r.boxes.cls.cpu()[keep])
            confs.append(r.boxes.conf.cpu()[keep])

        B, C, S = torch.cat(boxes), torch.cat(classes), torch.cat(confs)
        k = torchvision.ops.batched_nms(B, S, C.long(), nms_iou)
        preds[path.name] = {"box": B[k].numpy(), "cls": C[k].numpy().astype(int), "conf": S[k].numpy()}
    _sync()
    return preds, 1000 * (time.time() - t0) / len(paths)


def one_label_per_object(preds, iou=0.6):
    """When two boxes (even of different classes) overlap strongly, keep the most confident."""
    out = {}
    for name, p in preds.items():
        if len(p["cls"]) == 0:
            out[name] = p
            continue
        k = torchvision.ops.nms(torch.tensor(p["box"]), torch.tensor(p["conf"]), iou).numpy()
        out[name] = {"box": p["box"][k], "cls": p["cls"][k], "conf": p["conf"][k]}
    return out
