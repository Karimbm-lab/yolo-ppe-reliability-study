"""Figures. Each function draws one figure and can save it as PNG."""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .config import CLASSES

COLORS = {"helmet_on": "lime", "helmet_off": "red", "vest_on": "deepskyblue", "vest_off": "magenta"}


def _finish(fig, save):
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=100, bbox_inches="tight")
    plt.show()


def duplicate_pairs(pairs, fused_dir, save=None):
    """Test/train pairs at distance 0, 1-4 and 5-8."""
    tt = pairs[(pairs["split_a"] == "test") & (pairs["split_b"] == "train")]
    groups = {
        "distance 0": tt[tt["distance"] == 0],
        "distance 1-4": tt[tt["distance"].between(1, 4)],
        "distance 5-8": tt[tt["distance"].between(5, 8)],
    }
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for row, (title, df) in enumerate(groups.items()):
        for k, (_, p) in enumerate(df.sample(min(2, len(df)), random_state=0).iterrows()):
            for j, (split, img) in enumerate([("test", p["image_a"]), ("train", p["image_b"])]):
                ax = axes[row, 2 * k + j]
                ax.imshow(Image.open(Path(fused_dir) / split / "images" / img))
                ax.set_title(f"{title}\n{split}: {img[:25]}", fontsize=8)
                ax.axis("off")
    fig.suptitle("Close pairs: test (left) / train (right)", fontsize=14)
    _finish(fig, save)


def test_annotations(fused_dir, n=6, seed=0, save=None):
    """A few test images with their labels."""
    random.seed(seed)
    images = random.sample(sorted((Path(fused_dir) / "test" / "images").iterdir()), n)
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    for ax, img_path in zip(axes.flatten(), images):
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        W, H = im.size
        for line in (Path(fused_dir) / "test" / "labels" / f"{img_path.stem}.txt").read_text().splitlines():
            c, xc, yc, bw, bh = line.split()[:5]
            xc, yc, bw, bh = float(xc) * W, float(yc) * H, float(bw) * W, float(bh) * H
            cls = CLASSES[int(c)]
            draw.rectangle([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], outline=COLORS[cls], width=3)
            draw.text((xc - bw / 2 + 3, yc - bh / 2 + 3), cls, fill=COLORS[cls])
        ax.imshow(im)
        ax.set_title(img_path.name[:30], fontsize=9)
        ax.axis("off")
    fig.suptitle("Test labels (green helmet, red no helmet, blue vest, pink no vest)", fontsize=12)
    _finish(fig, save)


def threshold_curves(m, save=None):
    """Precision and recall as a function of the confidence threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, c in enumerate(CLASSES):
        axes[0].plot(m.box.px, m.box.p_curve[i], label=c)
        axes[1].plot(m.box.px, m.box.r_curve[i], label=c)
    for ax, title in zip(axes, ["Precision vs threshold", "Recall vs threshold"]):
        ax.axvline(0.25, color="gray", linestyle="--", label="current threshold (0.25)")
        ax.set_xlabel("Confidence threshold")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    _finish(fig, save)


def _crop_around(im, box, factor):
    x1, y1, x2, y2 = box
    W, H = im.size
    m = max(x2 - x1, y2 - y1) * factor
    return im.crop((max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)))


def label_examples(rows, ncols, title, context, width, save=None):
    """Show YOLO boxes (img, xc, yc, w, h) in red with some context.
    context="box": margin proportional to each side; otherwise a number = margin factor."""
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    for ax, (label, img, xc, yc, bw, bh) in zip(np.atleast_1d(axes).flatten(), rows):
        im = Image.open(img).convert("RGB")
        W, H = im.size
        x1, y1, x2, y2 = (xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H
        ImageDraw.Draw(im).rectangle([x1, y1, x2, y2], outline="red", width=width)
        if context == "box":
            mx, my = (x2 - x1) * 1.5, (y2 - y1) * 1.5
            ax.imshow(im.crop((max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my))))
        else:
            ax.imshow(_crop_around(im, (x1, y1, x2, y2), context))
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    _finish(fig, save)


def closest_pairs(dup, ext_dir, ref_paths, save=None):
    """The 4 closest external/own pairs according to dHash and to CLIP."""
    import pandas as pd

    ref_by_name = {p.name: p for p in ref_paths}
    top = pd.concat(
        [dup.nsmallest(4, "dhash_dist").assign(method="dHash"), dup.nlargest(4, "clip_sim").assign(method="CLIP")]
    )
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for k, (_, r) in enumerate(top.iterrows()):
        closest = r["dhash_closest"] if r["method"] == "dHash" else r["clip_closest"]
        ax_ext, ax_ref = axes[k // 2, (k % 2) * 2], axes[k // 2, (k % 2) * 2 + 1]
        ax_ext.imshow(Image.open(Path(ext_dir) / "images" / r["image"]))
        ax_ext.set_title(f"[{r['method']}] external\ndHash={r['dhash_dist']} | CLIP={r['clip_sim']}", fontsize=8)
        ax_ref.imshow(Image.open(ref_by_name[closest]))
        ax_ref.set_title(f"our dataset\n{closest[:30]}", fontsize=8)
        ax_ext.axis("off")
        ax_ref.axis("off")
    fig.suptitle("Closest pairs (left: Construction-PPE | right: our dataset)", fontsize=13)
    _finish(fig, save)


def recall_by_size(gt_df, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for c in CLASSES:
        s = gt_df[gt_df["class"] == c].groupby("size", observed=False)["found"].mean() * 100
        axes[0].plot(s.index.astype(str), s.values, marker="o", label=c)
    axes[0].set_title("Recall by object size")
    axes[0].set_xlabel("Object side (px, as seen by the model)")
    axes[0].set_ylabel("% found")
    for f in ["source", "ultralytics"]:
        s = gt_df[gt_df["family"] == f].groupby("size", observed=False)["found"].mean() * 100
        axes[1].plot(s.index.astype(str), s.values, marker="o", label=f)
    axes[1].set_title("Recall by object size, per image family")
    axes[1].set_xlabel("Object side (px)")
    for ax in axes:
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend()
    _finish(fig, save)


def slice_examples(pool, crops, groups, n=8, save=None):
    """Missed objects of the given error slices."""
    fig, axes = plt.subplots(len(groups), n, figsize=(20, 3 * len(groups)))
    axes = np.atleast_2d(axes)
    for row, g in enumerate(groups):
        idx = pool[(pool["group"] == g) & pool["error"]].index[:n]
        for col in range(n):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idx):
                r = pool.loc[idx[col]]
                ax.imshow(crops[idx[col]])
                ax.set_title(f"{r['class']}\n{r['status']}", fontsize=8)
        axes[row, 0].text(
            -0.1, 0.5, f"group {g}", transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right", fontsize=11
        )
    fig.suptitle("Missed objects (>= 32 px) of the worst slices", fontsize=13)
    _finish(fig, save)


def predicted_vs_labelled(rows, images_dir, save=None):
    """Green = labelled box, red = predicted box."""
    fig, axes = plt.subplots(1, len(rows), figsize=(3 * len(rows), 4))
    for ax, (_, r) in zip(np.atleast_1d(axes), rows.iterrows()):
        im = Image.open(Path(images_dir) / r["image"]).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle(r["box"], outline="lime", width=5)
        d.rectangle(r["pred_box"], outline="red", width=5)
        x1, y1, x2, y2 = r["box"]
        m = max(x2 - x1, y2 - y1)
        ax.imshow(im.crop((max(0, x1 - m), max(0, y1 - m), x2 + m, y2 + 2 * m)))
        ax.set_title(f"IoU = {r['best_iou']:.2f}", fontsize=10)
        ax.axis("off")
        im.close()
    fig.suptitle("Helmets: green = labelled box | red = predicted box", fontsize=13)
    _finish(fig, save)


def false_alarm_examples(rows, images_dir, save=None):
    fig, axes = plt.subplots(2, 6, figsize=(20, 7))
    for ax, (_, r) in zip(axes.flatten(), rows.iterrows()):
        im = Image.open(Path(images_dir) / r["image"]).convert("RGB")
        ImageDraw.Draw(im).rectangle(r["box"], outline="red", width=5)
        x1, y1, x2, y2 = r["box"]
        m = max(x2 - x1, y2 - y1) * 1.5
        ax.imshow(im.crop((max(0, x1 - m), max(0, y1 - m), x2 + m, y2 + m)))
        ax.set_title(f"{r['class']} ({r['conf']:.2f})", fontsize=9)
        ax.axis("off")
        im.close()
    fig.suptitle("Most confident false alarms with nothing labelled (red = prediction)", fontsize=13)
    _finish(fig, save)


def size_recall_curves(table, title, dashed=lambda name: False, save=None):
    """Recall by object size for several inference methods (rows of `table`)."""
    cols = ["recall <16", "recall 16-32", "recall 32-64", "recall >64"]
    fig = plt.figure(figsize=(8, 5))
    for name, row in table.iterrows():
        style = "--" if dashed(name) else "-"
        plt.plot([c.replace("recall ", "") for c in cols], 100 * row[cols].values, style, marker="o", label=name)
    plt.title(title)
    plt.xlabel("Object side (px, at 640 scale)")
    plt.ylabel("% found")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    _finish(fig, save)
