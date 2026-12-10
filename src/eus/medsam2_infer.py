"""Arm C: MedSAM2 with one box per lesion, no training. Runs on a GPU (Colab) with a clone of bowang-lab/MedSAM2
at the pinned commit installed (`pip install -e .`):

    python -m eus.medsam2_infer --ckpt /content/MedSAM2/checkpoints/MedSAM2_latest.pt \
        --data-root /content/drive/MyDrive/endo-us/raw/fin1.0 --out /content/drive/MyDrive/endo-us/runs/medsam2_box

Boxes come from the clinicians' polygons (eus.boxes), so this arm measures an assistant that a person steers with one
box per lesion; it is not automatic segmentation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from eus import data
from eus.boxes import boxes_for_image
from eus.protocol import check_lock
from eus.splits import patients_in

CONFIG = "configs/sam2.1_hiera_t512.yaml"  # the config MedSAM2's own inference scripts use


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)

    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    proto = check_lock()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2ImagePredictor(build_sam2(CONFIG, a.ckpt, device=device))
    index, splits = pd.read_csv(a.index), pd.read_csv(a.splits)
    inc = index[index["included"] & index["patient"].isin(patients_in(splits, "test"))]
    recs = {r.image_id: r for r in data.scan(a.data_root)}
    todo = [recs[i] for i in inc["image_id"]][: 8 if a.smoke else None]

    out = Path(a.out)
    (out / "pred").mkdir(parents=True, exist_ok=True)
    boxes_log, t0 = {}, time.time()
    for rec in todo:
        rgb = data.load_rgb(a.data_root, rec)
        h, w = rgb.shape[:2]
        polys = data.lesion_polygons(data.load_shapes(a.data_root, rec))
        boxes = boxes_for_image(polys, (w, h), rec.image_id)
        pred = np.zeros((h, w), bool)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            predictor.set_image(rgb)
            for b in boxes:
                masks, _, _ = predictor.predict(box=np.array(b, float), multimask_output=False)
                pred |= masks[0] > 0
        Image.fromarray(pred.astype(np.uint8)).save(out / "pred" / f"{rec.image_id}.png")
        boxes_log[rec.image_id] = boxes
    (out / "boxes.json").write_text(json.dumps(boxes_log))
    meta = {
        "arm": "C",
        "model": "MedSAM2_latest",
        "config": CONFIG,
        "n_test_images": len(todo),
        "protocol_sha256": proto,
        "smoke": a.smoke,
        "minutes": round((time.time() - t0) / 60, 1),
        "device": device,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
