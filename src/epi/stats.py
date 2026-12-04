"""Descriptive statistics of the training dataset."""

from pathlib import Path

import pandas as pd
from PIL import Image

from .config import CLASSES, SPLITS


def read_dataset(fused_dir):
    """One row per image and one row per box."""
    image_rows, box_rows = [], []
    for split in SPLITS:
        for img_path in (Path(fused_dir) / split / "images").iterdir():
            source = img_path.name.split("_")[0]  # "apd" or "ppev"
            with Image.open(img_path) as im:
                w, h = im.size
            lines = (Path(fused_dir) / split / "labels" / f"{img_path.stem}.txt").read_text().splitlines()
            classes_in_img = set()
            for line in lines:
                c, xc, yc, bw, bh = line.split()[:5]
                cls = CLASSES[int(c)]
                classes_in_img.add(cls)
                box_rows.append(
                    {
                        "split": split,
                        "source": source,
                        "class": cls,
                        "img_w": w,
                        "img_h": h,
                        "box_w": float(bw),
                        "box_h": float(bh),
                    }
                )
            image_rows.append(
                {
                    "split": split,
                    "source": source,
                    "image": img_path.name,
                    "resolution": f"{w}x{h}",
                    "n_objects": len(lines),
                    "helmet_labelled": bool(classes_in_img & {"helmet_on", "helmet_off"}),
                    "vest_labelled": bool(classes_in_img & {"vest_on", "vest_off"}),
                }
            )
    return pd.DataFrame(image_rows), pd.DataFrame(box_rows)


def overview(images_df, boxes_df):
    """Resolutions, objects per image, share of images with helmet AND vest labels."""
    images_df = images_df.assign(both=images_df["helmet_labelled"] & images_df["vest_labelled"])
    by_source = (
        images_df.groupby(["source", "split"])
        .agg(
            images=("image", "count"),
            objects_per_image=("n_objects", "mean"),
            pct_helmet_and_vest=("both", "mean"),
        )
        .round(2)
    )
    by_source["pct_helmet_and_vest"] = (by_source["pct_helmet_and_vest"] * 100).round(0)
    return {
        "resolutions": images_df["resolution"].value_counts().head(5).to_frame("images"),
        "by_source": by_source,
        "class_counts": pd.crosstab(boxes_df["class"], boxes_df["split"]),
    }


def size_bucket(area):
    # COCO convention
    if area < 32**2:
        return "small"
    if area < 96**2:
        return "medium"
    return "large"


def object_sizes(boxes_df):
    boxes_df = boxes_df.copy()
    boxes_df["area_px"] = (boxes_df["box_w"] * boxes_df["img_w"]) * (boxes_df["box_h"] * boxes_df["img_h"])
    boxes_df["size"] = boxes_df["area_px"].apply(size_bucket)
    boxes_df["side_px"] = boxes_df["area_px"] ** 0.5
    order = ["small", "medium", "large"]
    return {
        "by_class_pct": (pd.crosstab(boxes_df["class"], boxes_df["size"], normalize="index") * 100).round(0)[order],
        "by_source_pct": (pd.crosstab(boxes_df["source"], boxes_df["size"], normalize="index") * 100).round(0)[order],
        "median_side_px": boxes_df.groupby("class")["side_px"].median().round(0).to_frame("median_side_px"),
    }
