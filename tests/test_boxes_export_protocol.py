import json

import numpy as np
import pytest
from PIL import Image

from eus import checks, export, protocol
from eus.boxes import box_for_polygon, boxes_for_image
from eus.splits import make_splits


def test_box_contains_polygon_and_is_seeded():
    poly = [(10, 12), (30, 12), (30, 40)]
    b = box_for_polygon(poly, (64, 48), np.random.default_rng(0))
    assert b[0] <= 10 and b[1] <= 12 and b[2] >= 30 and b[3] >= 40 and b[2] <= 63 and b[3] <= 47
    assert boxes_for_image([poly], (64, 48), "P901TVUSA") == boxes_for_image([poly], (64, 48), "P901TVUSA")


def test_protocol_lock(tmp_path):
    (tmp_path / "PROTOCOL.md").write_text("v1")
    with pytest.raises(RuntimeError):
        protocol.check_lock(tmp_path)
    protocol.freeze(tmp_path)
    protocol.check_lock(tmp_path)
    (tmp_path / "PROTOCOL.md").write_text("v2")
    with pytest.raises(RuntimeError):
        protocol.check_lock(tmp_path)


def test_export_nnunet(fake_root, tmp_path):
    index = checks.build_index(fake_root)
    splits = make_splits(index.loc[index["included"], "patient"].unique(), test_frac=0.2, val_frac=0.2)
    out = export.export_fraction(fake_root, index, splits, tmp_path / "raw", 1.0)
    meta = json.loads((out / "dataset.json").read_text())
    imgs = sorted((out / "imagesTr").glob("*_0000.png"))
    assert meta["numTraining"] == len(imgs) == len(list((out / "labelsTr").glob("*.png")))
    lbl = np.asarray(Image.open(out / "labelsTr" / imgs[0].name.replace("_0000", "")))
    assert set(np.unique(lbl)) <= {0, 1}
    train_ids = {p.name[:9] for p in imgs}
    test_pats = set(splits.loc[splits["split"] != "train", "patient"])
    assert not {i[:4] for i in train_ids} & test_pats
    n = export.export_test(fake_root, index, splits, tmp_path / "test")
    assert n == len(list((tmp_path / "test").glob("*.png"))) > 0
