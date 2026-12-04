"""Constants and paths shared by the whole project."""

from dataclasses import dataclass
from pathlib import Path

CLASSES = ["helmet_on", "helmet_off", "vest_on", "vest_off"]
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

# Training data: two Roboflow datasets, pinned to the versions used in June 2026.
ROBOFLOW_SOURCES = {
    "apd": {"workspace": "futureroom", "project": "apd-juru-selamat-ta", "version": 1},
    "ppev": {"workspace": "conal-oliver", "project": "ppe-violation-9scnj", "version": 5},
}
ROBOFLOW_MAPPING = {
    "Helmet": "helmet_on",
    "No-Helmet": "helmet_off",
    "Vest": "vest_on",
    "No-Vest": "vest_off",
}

# Construction-PPE (external test set). The label files follow the 12-class
# numbering of the current release, while ultralytics 8.4.60 ships the old
# 11-class name list. We map by id, checked visually:
# 0 helmet, 2 vest, 6 no_helmet, 11 no_vest.
CPPE_ID_MAP = {0: 0, 6: 1, 2: 2, 11: 3}

WEIGHTS_NAME = "yolo11s_chantier_epi.pt"
WEIGHTS_SHA256 = "dca986f8dfc3de3a1ca59e06e6d14002997ea1560f0bc514d99264f274e443d1"
WEIGHTS_URL = "https://github.com/Karimbm-lab/yolo-ppe-reliability-study/releases/download/v1.0/yolo11s_chantier_epi.pt"

CLIP_NAME = "openai/clip-vit-base-patch32"

# Duplicate search against our 10,125 training/val/test images.
DHASH_MAX_DIST = 25  # out of 256 bits
CLIP_MIN_SIM = 0.95


@dataclass
class Paths:
    """Working folders. Everything is created under `root`."""

    root: Path

    def __post_init__(self):
        self.root = Path(self.root)

    @property
    def datasets(self):
        return self.root / "datasets"

    @property
    def raw(self):
        return self.datasets / "raw"

    @property
    def filtered(self):
        return self.datasets / "filtered"

    @property
    def fused(self):
        return self.datasets / "fused_apd_ppev"

    @property
    def cppe(self):
        return self.datasets / "ext_construction_ppe"

    @property
    def models(self):
        return self.root / "models"

    @property
    def runs(self):
        return self.root / "results"

    def make(self):
        for d in [self.datasets, self.models, self.runs]:
            d.mkdir(parents=True, exist_ok=True)
        return self
