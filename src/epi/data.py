"""Download, filter and merge the datasets."""

import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

from .config import (
    CLASSES,
    CPPE_ID_MAP,
    IMAGE_EXTS,
    ROBOFLOW_MAPPING,
    ROBOFLOW_SOURCES,
    SPLITS,
)

NAME_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def write_data_yaml(folder, train="train/images", val="valid/images", test="test/images"):
    path = Path(folder) / "data.yaml"
    with open(path, "w") as f:
        yaml.dump(
            {"path": str(folder), "train": train, "val": val, "test": test, "names": CLASSES},
            f,
            sort_keys=False,
        )
    return path


def download_roboflow(raw_dir, api_key):
    """Download the pinned Roboflow versions. Returns {name: folder}."""
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    paths = {}
    for name, src in ROBOFLOW_SOURCES.items():
        project = rf.workspace(src["workspace"]).project(src["project"])
        dataset = project.version(src["version"]).download("yolov8", location=str(Path(raw_dir) / name), overwrite=True)
        paths[name] = Path(dataset.location)
    return paths


def filter_dataset(name, src_dir, filtered_root):
    """Keep only helmet / vest boxes, renamed to our 4 classes.
    Images left without any box are dropped."""
    dst_dir = Path(filtered_root) / name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    with open(Path(src_dir) / "data.yaml") as f:
        old_names = dict(enumerate(yaml.safe_load(f)["names"]))

    rows = []
    for split in SPLITS:
        src_img, src_lbl = Path(src_dir) / split / "images", Path(src_dir) / split / "labels"
        dst_img, dst_lbl = dst_dir / split / "images", dst_dir / split / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        images = [p for ext in IMAGE_EXTS for p in src_img.glob(f"*{ext}")]
        kept, counter, odd_lines = 0, Counter(), 0
        for img_path in images:
            lbl_path = src_lbl / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            new_lines = []
            for line in lbl_path.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                new_name = ROBOFLOW_MAPPING.get(old_names[int(float(parts[0]))].strip())
                if new_name is None:
                    continue
                if len(parts) > 5:
                    odd_lines += 1  # polygon instead of a box
                new_lines.append(" ".join([str(NAME_TO_ID[new_name])] + parts[1:5]))
                counter[new_name] += 1
            if new_lines:
                shutil.copy(img_path, dst_img / img_path.name)
                (dst_lbl / f"{img_path.stem}.txt").write_text("\n".join(new_lines))
                kept += 1

        rows.append(
            {
                "dataset": name,
                "split": split,
                "images": kept,
                **{c: counter[c] for c in CLASSES},
                "odd_lines": odd_lines,
            }
        )
    return rows


def merge_datasets(filtered_root, fused_dir, names=("apd", "ppev")):
    """Merge the filtered datasets. File names get a prefix to avoid collisions."""
    fused_dir = Path(fused_dir)
    if fused_dir.exists():
        shutil.rmtree(fused_dir)

    for split in SPLITS:
        (fused_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (fused_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        for name in names:
            src = Path(filtered_root) / name / split
            for img_path in (src / "images").iterdir():
                lbl_path = src / "labels" / f"{img_path.stem}.txt"
                shutil.copy(img_path, fused_dir / split / "images" / f"{name}_{img_path.name}")
                shutil.copy(lbl_path, fused_dir / split / "labels" / f"{name}_{img_path.stem}.txt")

    write_data_yaml(fused_dir)
    return {split: len(list((fused_dir / split / "images").iterdir())) for split in SPLITS}


def make_subset(images_dir, labels_dir, out_dir, keep):
    """Copy the images (and labels) whose file name passes `keep(name)`."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir()
    for img in Path(images_dir).iterdir():
        if keep(img.name):
            shutil.copy(img, out_dir / "images" / img.name)
            shutil.copy(Path(labels_dir) / f"{img.stem}.txt", out_dir / "labels" / f"{img.stem}.txt")
    yaml_path = write_data_yaml(out_dir, train="images", val="images", test="images")
    return yaml_path, len(list((out_dir / "images").iterdir()))


# ---------------------------------------------------------------- Construction-PPE


def construction_ppe_images():
    """Download Construction-PPE with ultralytics and list its train + val images."""
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset("construction-ppe.yaml")
    images = []
    for key in ["train", "val"]:
        d = Path(info[key])
        images += [p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return images, info["names"]


def label_path(img):
    return Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")


def count_label_ids(images):
    """Number of boxes per class id, and the boxes of each id (for visual checks)."""
    counts, boxes = Counter(), {}
    for img in images:
        lbl = label_path(img)
        if not lbl.exists():
            continue
        for line in lbl.read_text().splitlines():
            p = line.split()
            cid = int(float(p[0]))
            counts[cid] += 1
            boxes.setdefault(cid, []).append((img, *map(float, p[1:5])))
    return counts, boxes


def build_construction_ppe(images, out_dir):
    """Convert Construction-PPE to our 4 classes (mapping by class id).
    Returns one row per kept box with its size as seen by the model at 640 px."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir()

    rows = []
    for img in images:
        lbl = label_path(img)
        if not lbl.exists():
            continue
        new_lines = []
        for line in lbl.read_text().splitlines():
            p = line.split()
            cid = int(float(p[0]))
            if cid in CPPE_ID_MAP:
                new_lines.append(" ".join([str(CPPE_ID_MAP[cid])] + p[1:5]))
        if not new_lines:
            continue
        shutil.copy(img, out_dir / "images" / img.name)
        (out_dir / "labels" / f"{img.stem}.txt").write_text("\n".join(new_lines))
        W, H = Image.open(img).size
        scale = 640 / max(W, H)
        for line in new_lines:
            c, xc, yc, bw, bh = line.split()
            rows.append(
                {
                    "image": img.name,
                    "class": CLASSES[int(c)],
                    "side_px_640": (float(bw) * W * float(bh) * H) ** 0.5 * scale,
                }
            )

    write_data_yaml(out_dir, train="images", val="images", test="images")
    return rows
