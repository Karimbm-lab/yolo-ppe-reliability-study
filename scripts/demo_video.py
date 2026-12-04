"""Run the detector on a video and save the annotated result.

Usage: python scripts/demo_video.py --video site.mp4 [--imgsz 1280]
Default settings are the ones of the demo (640 px, conf 0.25, NMS IoU 0.5).
--imgsz 1280 is the best speed/accuracy trade-off found in the evaluation.
"""

import argparse

from ultralytics import YOLO

from epi import config
from epi.weights import get_weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default=f"work/models/{config.WEIGHTS_NAME}")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", default="work/demo")
    args = parser.parse_args()

    model = YOLO(str(get_weights(args.weights)))
    # stream=True: frames are processed one by one, so long videos do not fill the RAM.
    for _ in model.predict(
        source=args.video,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=0.5,
        save=True,
        project=args.out,
        name=f"imgsz{args.imgsz}",
        exist_ok=True,
        verbose=False,
        stream=True,
    ):
        pass
    print("Annotated video saved in", f"{args.out}/imgsz{args.imgsz}")


if __name__ == "__main__":
    main()
