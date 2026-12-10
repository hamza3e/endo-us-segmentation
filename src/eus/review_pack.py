"""Build a folder for the review tool (tool/review.html):

    python -m eus.review_pack <dataset_root> <run_dir> <out_dir> [--reference] [--n 30]

out_dir/images/<id>.jpg, out_dir/model/<id>.png (0/255 outline source), and with --reference the clinicians' outline
as out_dir/reference/<id>.png. Images are taken from the run's predictions, in a fixed order (seeded sample).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from eus import data


def build(root, run_dir, out_dir, reference: bool = False, n: int | None = None, seed: int = 2026) -> list[str]:
    preds = sorted(Path(run_dir, "pred").glob("*.png"))
    if not preds:
        raise FileNotFoundError(f"no predictions in {run_dir}/pred")
    ids = [p.stem for p in preds]
    if n is not None and n < len(ids):
        ids = sorted(np.random.default_rng(seed).choice(ids, size=n, replace=False).tolist())
    recs = {r.image_id: r for r in data.scan(root)}
    out = Path(out_dir)
    for sub in ("images", "model") + (("reference",) if reference else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i in ids:
        shutil.copyfile(data.jpg_path(root, recs[i]), out / "images" / f"{i}.jpg")
        m = np.asarray(Image.open(Path(run_dir, "pred", f"{i}.png"))) > 0
        Image.fromarray(m.astype(np.uint8) * 255).save(out / "model" / f"{i}.png")
        if reference:
            Image.fromarray(data.gt_mask(root, recs[i]).astype(np.uint8) * 255).save(out / "reference" / f"{i}.png")
    return ids


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--n", type=int)
    a = ap.parse_args(argv)
    ids = build(a.root, a.run_dir, a.out_dir, a.reference, a.n)
    print(f"wrote {len(ids)} cases to {a.out_dir}")


if __name__ == "__main__":
    main()
