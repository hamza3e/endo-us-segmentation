"""Write nnU-Net v2 raw datasets (one per training fraction) and the test-image folder.

`python -m eus.export <dataset_root> <nnUNet_raw> <test_dir>` writes Dataset501_EndoUSf25, Dataset502_EndoUSf50,
Dataset503_EndoUSf100 (training patients only; validation and test patients are not in them) and the test images.
Images are converted to one grey channel; labels are 0/1 PNGs from the polygons.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from eus import data
from eus.protocol import check_lock
from eus.splits import FRACTIONS, patients_in, train_patients

DATASET_IDS = {0.25: 501, 0.5: 502, 1.0: 503}


def dataset_name(fraction: float) -> str:
    return f"Dataset{DATASET_IDS[fraction]}_EndoUSf{int(round(fraction * 100))}"


def included_records(root, index: pd.DataFrame, patients) -> list[data.Record]:
    keep = set(index.loc[index["included"] & index["patient"].isin(patients), "image_id"])
    return [r for r in data.scan(root) if r.image_id in keep]


def write_case(root, rec: data.Record, img_dir: Path, lbl_dir: Path | None) -> None:
    Image.fromarray(data.load_gray(root, rec)).save(img_dir / f"{rec.image_id}_0000.png")
    if lbl_dir is not None:
        Image.fromarray(data.gt_mask(root, rec).astype(np.uint8)).save(lbl_dir / f"{rec.image_id}.png")


def export_fraction(root, index, splits, raw_dir: Path, fraction: float) -> Path:
    out = Path(raw_dir) / dataset_name(fraction)
    img_dir, lbl_dir = out / "imagesTr", out / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    recs = included_records(root, index, train_patients(splits, fraction))
    for rec in recs:
        write_case(root, rec, img_dir, lbl_dir)
    meta = {
        "channel_names": {"0": "US"},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": len(recs),
        "file_ending": ".png",
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))
    return out


def export_test(root, index, splits, test_dir: Path) -> int:
    test_dir = Path(test_dir)
    test_dir.mkdir(parents=True, exist_ok=True)
    recs = included_records(root, index, patients_in(splits, "test"))
    for rec in recs:
        write_case(root, rec, test_dir, None)
    return len(recs)


def main(
    root: str, raw_dir: str, test_dir: str, index_csv: str = "data/index.csv", splits_csv: str = "data/splits.csv"
) -> None:
    check_lock()
    index, splits = pd.read_csv(index_csv), pd.read_csv(splits_csv)
    for f in FRACTIONS:
        out = export_fraction(root, index, splits, Path(raw_dir), f)
        print(f"{out.name}: {json.loads((out / 'dataset.json').read_text())['numTraining']} images")
    print(f"test images: {export_test(root, index, splits, Path(test_dir))}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
