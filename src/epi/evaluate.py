"""Metrics: ultralytics validation, confidence thresholds, and our own
evaluation tool (used to compare inference methods with the same yardstick)."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import CLASSES

SIZE_BINS = [(0, 16, "<16"), (16, 32, "16-32"), (32, 64, "32-64"), (64, 1e9, ">64")]


def val_table(model, data_yaml, split, name, runs_dir, imgsz=640, batch=16, classes=None):
    """Run ultralytics validation and return a per-class table (+ the raw metrics)."""
    kwargs = {"classes": list(classes)} if classes is not None else {}
    m = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        plots=True,
        project=str(runs_dir),
        name=name,
        exist_ok=True,
        verbose=False,
        **kwargs,
    )
    table = pd.DataFrame(
        {"precision": m.box.p, "recall": m.box.r, "mAP50": m.box.ap50, "mAP50-95": m.box.ap},
        index=[CLASSES[i] for i in m.box.ap_class_index],
    )
    table.loc["ALL"] = [m.box.mp, m.box.mr, m.box.map50, m.box.map]
    return table.round(3), m


def threshold_table(m):
    """Per class: precision/recall at 0.25, best-F1 threshold, threshold keeping recall >= 90%."""
    thr, P, R, F1 = m.box.px, m.box.p_curve, m.box.r_curve, m.box.f1_curve
    i_025 = np.searchsorted(thr, 0.25)
    rows = []
    for i, c in enumerate(CLASSES):
        i_best = F1[i].argmax()
        ok = np.where(R[i] >= 0.90)[0]
        i_90 = ok.max() if len(ok) else None
        rows.append(
            {
                "class": c,
                "precision@0.25": P[i, i_025],
                "recall@0.25": R[i, i_025],
                "best_F1_threshold": thr[i_best],
                "precision@best": P[i, i_best],
                "recall@best": R[i, i_best],
                "threshold_recall90": thr[i_90] if i_90 is not None else np.nan,
                "precision@recall90": P[i, i_90] if i_90 is not None else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("class").round(2)


# ---------------------------------------------------------------- our evaluation tool


def iou_matrix(a, b):
    """IoU between two lists of [x1, y1, x2, y2] boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def read_labels(labels_dir, img_name, W, H):
    """YOLO labels of one image -> (classes, boxes in pixels)."""
    g = np.array(
        [
            list(map(float, line.split()))
            for line in (Path(labels_dir) / f"{Path(img_name).stem}.txt").read_text().splitlines()
        ]
    )
    boxes = np.stack(
        [
            (g[:, 1] - g[:, 3] / 2) * W,
            (g[:, 2] - g[:, 4] / 2) * H,
            (g[:, 1] + g[:, 3] / 2) * W,
            (g[:, 2] + g[:, 4] / 2) * H,
        ],
        1,
    )
    return g[:, 0].astype(int), boxes


def load_ground_truth(images_dir, labels_dir):
    """{image name: {cls, box, side}}; side = box side as seen by the model at 640 px."""
    gt = {}
    for img in sorted(Path(images_dir).iterdir()):
        W, H = Image.open(img).size
        cls, boxes = read_labels(labels_dir, img.name, W, H)
        side = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) * 640 / max(W, H)
        gt[img.name] = {"cls": cls, "box": boxes, "side": side}
    return gt


def ap_101(rec, prec):
    """Average precision, 101-point interpolation (same as ultralytics)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


def _greedy_match(preds_sorted, gt, c, iou_min):
    """Match predictions (sorted by confidence) to unmatched boxes of class c."""
    taken = {i: np.zeros(len(gt[i]["cls"]), bool) for i in gt}
    tp = np.zeros(len(preds_sorted))
    for k, (_, i, b) in enumerate(preds_sorted):
        m = (gt[i]["cls"] == c) & ~taken[i]
        if m.any():
            ious = iou_matrix(b[None], gt[i]["box"][m])[0]
            j = ious.argmax()
            if ious[j] >= iou_min:
                taken[i][np.where(m)[0][j]] = True
                tp[k] = 1
    return tp, taken


def evaluate_predictions(preds, gt, threshold=0.25, iou_min=0.5):
    """preds: {image: {"box": (n, 4), "cls": (n,), "conf": (n,)}} in original pixels.
    Returns a per-class table (AP50, precision and recall at `threshold`) and a summary
    with recall by object size and the number of false alarms at `threshold`."""
    rows = []
    found_by_size = {name: [] for _, _, name in SIZE_BINS}
    false_alarms = 0
    for c in range(len(CLASSES)):
        n_gt = sum((gt[i]["cls"] == c).sum() for i in gt)
        ranked = [
            (p["conf"][k], i, p["box"][k]) for i, p in preds.items() for k in range(len(p["cls"])) if p["cls"][k] == c
        ]
        ranked.sort(key=lambda t: -t[0])
        conf = np.array([t[0] for t in ranked])

        tp, _ = _greedy_match(ranked, gt, c, iou_min)
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec = ctp / max(n_gt, 1)
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        ap = ap_101(rec, prec) if len(ranked) else 0.0

        k = (conf >= threshold).sum()
        rows.append(
            {
                "class": CLASSES[c],
                "AP50": ap,
                "precision": ctp[k - 1] / k if k else 0.0,
                "recall": ctp[k - 1] / n_gt if k else 0.0,
            }
        )
        false_alarms += int(cfp[k - 1]) if k else 0

        # Recall by size: match again, using only predictions above the threshold.
        _, taken = _greedy_match(ranked[:k], gt, c, iou_min)
        for i in gt:
            m = gt[i]["cls"] == c
            for lo, hi, name in SIZE_BINS:
                s = m & (gt[i]["side"] >= lo) & (gt[i]["side"] < hi)
                found_by_size[name] += list(taken[i][s])

    table = pd.DataFrame(rows).set_index("class")
    summary = {
        "mAP50": table["AP50"].mean(),
        "precision": table["precision"].mean(),
        "recall": table["recall"].mean(),
        **{f"recall {name}": np.mean(v) for name, v in found_by_size.items()},
        "false_alarms": false_alarms,
    }
    return table.round(3), summary


def pr_points(preds, gt, iou_min=0.5):
    """Per class: sorted confidences, TP flags and number of true boxes."""
    out = {}
    for c in range(len(CLASSES)):
        n_gt = sum((gt[i]["cls"] == c).sum() for i in gt)
        ranked = sorted(
            [
                (p["conf"][k], i, p["box"][k])
                for i, p in preds.items()
                for k in range(len(p["cls"]))
                if p["cls"][k] == c
            ],
            key=lambda t: -t[0],
        )
        tp, _ = _greedy_match(ranked, gt, c, iou_min)
        out[c] = (np.array([t[0] for t in ranked]), tp, n_gt)
    return out


def best_f1_thresholds(points):
    """Threshold maximising F1 for each class."""
    thresholds = {}
    for c, (conf, tp, n_gt) in points.items():
        ctp = np.cumsum(tp)
        prec, rec = ctp / np.arange(1, len(tp) + 1), ctp / max(n_gt, 1)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        thresholds[c] = float(conf[f1.argmax()])
    return thresholds


def apply_thresholds(preds, thresholds):
    out = {}
    for i, p in preds.items():
        keep = p["conf"] >= np.array([thresholds[c] for c in p["cls"]]) if len(p["cls"]) else np.array([], bool)
        out[i] = {k: v[keep] for k, v in p.items()}
    return out
