"""Rebuild the training dataset (APD v1 + PPE Violation v5, 4 classes).

Usage: python scripts/prepare_data.py --root work
The Roboflow API key is read from ROBOFLOW_API_KEY, or asked interactively.
"""

import argparse
import os
from getpass import getpass

import pandas as pd

from epi import config, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="work")
    args = parser.parse_args()

    paths = config.Paths(args.root).make()
    api_key = os.environ.get("ROBOFLOW_API_KEY") or getpass("Roboflow API key: ")

    raw = data.download_roboflow(paths.raw, api_key)
    rows = []
    for name, folder in raw.items():
        rows += data.filter_dataset(name, folder, paths.filtered)
    print(pd.DataFrame(rows).to_string(index=False))

    counts = data.merge_datasets(paths.filtered, paths.fused)
    print("Merged dataset:", counts, "(expected: train 8667, valid 951, test 507)")


if __name__ == "__main__":
    main()
