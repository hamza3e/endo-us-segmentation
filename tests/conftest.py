"""Synthetic fixtures. The dataset root is named FAKE_dataset; patient ids are P9xx so the real parser accepts them."""

import json

import numpy as np
import pytest
from PIL import Image

LESION = "内异症"


def _write_case(folder, image_id, size, polys, labels=None, png="filled"):
    w, h = size
    rng = np.random.default_rng(abs(hash(image_id)) % 2**32)
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(folder / f"{image_id}.jpg")
    labels = labels or [LESION] * len(polys)
    shapes = [{"label": lab, "points": p, "shape_type": "polygon"} for p, lab in zip(polys, labels, strict=True)]
    (folder / f"{image_id}.json").write_text(json.dumps({"shapes": shapes}, ensure_ascii=False), encoding="utf-8")
    from eus.data import rasterise

    m = rasterise([p for p, lab in zip(polys, labels, strict=True) if lab == LESION], size)
    if png == "outline":
        from scipy import ndimage

        m = m & ~ndimage.binary_erosion(m, iterations=1)
    Image.fromarray(m.astype(np.uint8) * 255).save(folder / f"{image_id}Mask.png")


@pytest.fixture
def fake_root(tmp_path):
    root = tmp_path / "FAKE_dataset"
    root.mkdir()
    sq = [[10, 10], [40, 10], [40, 40], [10, 40]]
    for i in range(1, 13):
        modality = "TRUS" if i == 12 else "TVUS"
        folder = root / f"P9{i:02d}{modality}"
        folder.mkdir()
        _write_case(folder, f"P9{i:02d}{modality}A", (64, 48), [sq])
        _write_case(
            folder,
            f"P9{i:02d}{modality}B",
            (64, 48),
            [sq, [[45, 5], [60, 5], [60, 20]]],
            png="outline" if i == 3 else "filled",
        )
    _write_case(root / "P901TVUS", "P901TVUSC", (64, 48), [sq], labels=["子宫肌瘤"])
    return root
