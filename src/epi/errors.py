"""Error analysis on the external dataset, object by object."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans

from .config import CLASSES
from .evaluate import iou_matrix, read_labels

SIZE_EDGES = [0, 16, 32, 64, 128, 1e9]
SIZE_LABELS = ["<16", "16-32", "32-64", "64-128", ">128"]
DENSITY_EDGES = [0, 3, 8, 15, 1e9]
DENSITY_LABELS = ["1-3", "4-8", "9-15", "16+"]


def family(name):
    """Construction-PPE mixes two groups of files, told apart by their name."""
    return "ultralytics" if name.startswith("ultralytics-ppe") else "source"


def match_objects(model, images_dir, labels_dir, conf=0.25, iou_min=0.5):
    """Predict on every image and label each true box as found / confused / missed.
    Returns one table of true boxes and one table of predictions."""
    gt_rows, pred_rows = [], []
    # Passing the folder (not a list) makes ultralytics read images one by one.
    for r in model.predict(str(images_dir), imgsz=640, conf=conf, stream=True, verbose=False, batch=8):
        img = Path(r.path)
        H, W = r.orig_shape
        scale = 640 / max(W, H)
        g_cls, g_box = read_labels(labels_dir, img.name, W, H)
        p_box = r.boxes.xyxy.cpu().numpy()
        p_cls = r.boxes.cls.cpu().numpy().astype(int)
        p_conf = r.boxes.conf.cpu().numpy()

        # Same class, IoU >= iou_min, highest confidence first.
        ious = iou_matrix(p_box, g_box)
        g_ok, p_ok = np.zeros(len(g_cls), bool), np.zeros(len(p_cls), bool)
        for i in np.argsort(-p_conf):
            cand = [(ious[i, j], j) for j in range(len(g_cls)) if not g_ok[j] and g_cls[j] == p_cls[i]]
            if cand:
                best_iou, j = max(cand)
                if best_iou >= iou_min:
                    g_ok[j], p_ok[i] = True, True

        for j in range(len(g_cls)):
            if g_ok[j]:
                status = "found"
            else:
                other = [i for i in range(len(p_cls)) if ious[i, j] >= iou_min and p_cls[i] != g_cls[j]]
                status = f"confused ({CLASSES[p_cls[other[0]]]})" if other else "missed"
            gt_rows.append(
                {
                    "image": img.name,
                    "family": family(img.name),
                    "class": CLASSES[g_cls[j]],
                    "side_px": np.sqrt((g_box[j, 2] - g_box[j, 0]) * (g_box[j, 3] - g_box[j, 1])) * scale,
                    "n_objects_image": len(g_cls),
                    "status": status,
                    "found": g_ok[j],
                    "box": g_box[j].round(1).tolist(),
                }
            )
        for i in range(len(p_cls)):
            pred_rows.append(
                {
                    "image": img.name,
                    "family": family(img.name),
                    "class": CLASSES[p_cls[i]],
                    "conf": p_conf[i],
                    "side_px": np.sqrt((p_box[i, 2] - p_box[i, 0]) * (p_box[i, 3] - p_box[i, 1])) * scale,
                    "correct": p_ok[i],
                    "box": p_box[i].round(1).tolist(),
                }
            )

    gt_df, pred_df = pd.DataFrame(gt_rows), pd.DataFrame(pred_rows)
    gt_df["size"] = pd.cut(gt_df["side_px"], SIZE_EDGES, labels=SIZE_LABELS)
    gt_df["density"] = pd.cut(gt_df["n_objects_image"], DENSITY_EDGES, labels=DENSITY_LABELS)
    return gt_df, pred_df


def recall_tables(gt_df):
    """Recall (%) sliced by size, density, size x density, family at equal size, and miss type."""

    def pct(s):
        return round(100 * s.mean(), 0)

    by_size = gt_df.pivot_table(index="class", columns="size", values="found", aggfunc=pct, observed=False)
    by_size["n_objects"] = gt_df.groupby("class").size()
    fam = gt_df.pivot_table(index="size", columns="family", values="found", aggfunc=pct, observed=False)
    fam_n = gt_df.pivot_table(index="size", columns="family", values="found", aggfunc="size", observed=False)
    return {
        "by_size": by_size,
        "by_density": gt_df.pivot_table(index="class", columns="density", values="found", aggfunc=pct, observed=False),
        "size_x_density": gt_df.pivot_table(
            index="size", columns="density", values="found", aggfunc=pct, observed=False
        ),
        "family_at_equal_size": fam.join(fam_n, rsuffix=" (n)"),
        "miss_type_pct": (pd.crosstab(gt_df["class"], gt_df["status"], normalize="index") * 100).round(0),
    }


# ---------------------------------------------------------------- CLIP error slices (Domino-style)

PHRASES = [
    ("a worker seen from behind", "worker from behind"),
    ("a worker seen from the side", "worker from the side"),
    ("a worker seen from above", "worker from above"),
    ("a close-up of a face", "face close-up"),
    ("a person wearing a baseball cap", "baseball cap"),
    ("a person wearing a hood", "hood"),
    ("a person wearing a beanie", "beanie"),
    ("a person with long hair", "long hair"),
    ("a bald head", "bald head"),
    ("a person wearing a hard hat", "hard hat"),
    ("a white hard hat", "white hard hat"),
    ("a yellow hard hat", "yellow hard hat"),
    ("a person in a yellow shirt", "yellow shirt"),
    ("a person in an orange shirt", "orange shirt"),
    ("a high-visibility jacket", "hi-vis jacket"),
    ("a person wearing a dark jacket", "dark jacket"),
    ("a person bending over", "bending over"),
    ("a person crouching", "crouching"),
    ("a person partially hidden", "partially hidden"),
    ("a person driving a forklift", "forklift driver"),
    ("a person on scaffolding", "on scaffolding"),
    ("a group of workers", "group of workers"),
    ("a warehouse interior", "warehouse"),
    ("an outdoor construction site", "outdoor site"),
    ("a blurry photo", "blurry"),
    ("a dark photo", "dark"),
    ("a person wearing safety glasses", "safety glasses"),
    ("a person holding a tool", "holding a tool"),
    ("boxes and pallets", "boxes and pallets"),
    ("a machine or vehicle", "machine or vehicle"),
]


def crop_objects(df, images_dir, margin=0.5, min_side=64, thumb=224):
    """Crop every box with some context, as small thumbnails (low memory)."""
    crops = [None] * len(df)
    for img_name, grp in df.groupby("image"):
        im = Image.open(Path(images_dir) / img_name).convert("RGB")
        W, H = im.size
        for idx, row in grp.iterrows():
            x1, y1, x2, y2 = row["box"]
            w, h = x2 - x1, y2 - y1
            mx, my = max(w * margin, (min_side - w) / 2), max(h * margin, (min_side - h) / 2)
            c = im.crop((max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)))
            c.thumbnail((thumb, thumb))
            crops[idx] = c
        im.close()
    return crops


def error_slices(pool, emb, text_emb, k=12):
    """Cluster object embeddings, then describe each cluster with the phrases that
    distinguish it most from the average object."""
    pool = pool.copy()
    pool["group"] = KMeans(k, n_init=10, random_state=0).fit_predict(emb)
    mean = emb.mean(0)
    names = np.array([p[1] for p in PHRASES])

    rows = []
    for g in range(k):
        m = (pool["group"] == g).values
        sub = pool[m]
        err = sub[sub["error"]]
        score = text_emb @ emb[m].mean(0) - text_emb @ mean
        rows.append(
            {
                "group": g,
                "objects": len(sub),
                "missed": len(err),
                "miss_rate_%": round(100 * sub["error"].mean(), 1),
                "missed_classes": err["class"].value_counts().head(2).to_dict(),
                "description": ", ".join(names[np.argsort(-score)[:3]]),
            }
        )
    return pool, pd.DataFrame(rows).sort_values("miss_rate_%", ascending=False)


# ---------------------------------------------------------------- missed, or box drawn differently?


def add_best_match(pool, pred_df):
    """For each true box: best IoU with a prediction of the same class, and a verdict."""

    def best(row):
        p = pred_df[(pred_df["image"] == row["image"]) & (pred_df["class"] == row["class"])]
        if len(p) == 0:
            return 0.0, None
        ious = iou_matrix(np.array(p["box"].tolist()), np.array([row["box"]]))[:, 0]
        k = ious.argmax()
        return float(ious[k]), p.iloc[k]["box"]

    def verdict(r):
        if r["found"]:
            return "found (IoU >= 0.5)"
        if r["best_iou"] >= 0.1:
            return "seen, different box (0.1-0.5)"
        return "not seen (< 0.1)"

    pool = pool.copy()
    res = pool.apply(best, axis=1, result_type="expand")
    pool["best_iou"], pool["pred_box"] = res[0], res[1]
    pool["verdict"] = pool.apply(verdict, axis=1)
    return pool


def box_ratios(pool):
    """Median predicted / annotated box height and width, per class."""
    ok = pool[pool["best_iou"] >= 0.1].copy()
    ok["height_ratio"] = [(pb[3] - pb[1]) / (b[3] - b[1]) for pb, b in zip(ok["pred_box"], ok["box"])]
    ok["width_ratio"] = [(pb[2] - pb[0]) / (b[2] - b[0]) for pb, b in zip(ok["pred_box"], ok["box"])]
    return ok.groupby("class")[["height_ratio", "width_ratio"]].median().round(2)


# ---------------------------------------------------------------- false alarms


def false_alarm_types(pred_df, gt_df):
    """Classify each wrong prediction."""
    fp = pred_df[~pred_df["correct"]].reset_index(drop=True)
    gt_by_image = {img: g for img, g in gt_df.groupby("image")}

    def kind(r):
        g = gt_by_image.get(r["image"])
        if g is None:
            return "nothing labelled there"
        ious = iou_matrix(np.array([r["box"]]), np.array(g["box"].tolist()))[0]
        same = (g["class"] == r["class"]).values
        if (ious[same] >= 0.5).any():
            return "duplicate"
        if (ious[same] >= 0.1).any():
            return "different box"
        if (ious[~same] >= 0.5).any():
            return "wrong class"
        return "nothing labelled there"

    fp["type"] = fp.apply(kind, axis=1)
    return fp
