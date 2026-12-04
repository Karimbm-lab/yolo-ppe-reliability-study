"""Train YOLO11s on the merged dataset with the exact settings of the evaluated model.

Usage: python scripts/prepare_data.py --root work && python scripts/train.py --root work
GPU training is not bit-for-bit deterministic: expect close, not identical, weights.
The evaluated weights are the ones published with the repository.
"""

import argparse
import shutil

import torch
from ultralytics import YOLO

from epi import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="work")
    args = parser.parse_args()

    paths = config.Paths(args.root).make()
    run_dir = paths.root / "runs_fused_ppe"
    run_name = "yolo11s_fused_apd_ppev_20epochs"

    model = YOLO("yolo11s.pt")
    model.train(
        data=str(paths.fused / "data.yaml"),
        epochs=20,
        imgsz=640,
        batch=16,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=2,
        pretrained=True,
        optimizer="auto",
        patience=8,
        cos_lr=True,
        close_mosaic=5,
        amp=True,
        plots=True,
        save=True,
        save_period=5,
        val=True,
        project=str(run_dir),
        name=run_name,
        exist_ok=True,
        verbose=True,
        seed=42,
    )

    best = run_dir / run_name / "weights" / "best.pt"
    out = paths.models / "yolo11s_retrained.pt"
    shutil.copy(best, out)
    print("Saved", out)


if __name__ == "__main__":
    main()
