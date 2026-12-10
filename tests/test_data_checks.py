import pandas as pd
import pytest

from eus import checks, data


def test_scan_and_gt(fake_root):
    recs = data.scan(fake_root)
    assert len(recs) == 25
    r = next(r for r in recs if r.image_id == "P901TVUSA")
    m = data.gt_mask(fake_root, r)
    assert m.shape == (48, 64) and m[20, 20] and not m[0, 0]


def test_scan_rejects_unexpected_names(fake_root):
    (fake_root / "notes").mkdir()
    with pytest.raises(ValueError):
        data.scan(fake_root)


def test_non_lesion_label_is_not_ground_truth(fake_root):
    r = next(r for r in data.scan(fake_root) if r.image_id == "P901TVUSC")
    assert not data.gt_mask(fake_root, r).any()


def test_index_flags(fake_root):
    df = checks.build_index(fake_root)
    assert not df.set_index("image_id").loc["P901TVUSC", "included"]  # fibroid only
    assert not df[df["modality"] == "TRUS"]["included"].any()
    row = df.set_index("image_id").loc["P903TVUSB"]
    assert row["png_outline_only"] and row["png_vs_polygon_dice"] < 0.6
    assert df.set_index("image_id").loc["P902TVUSA", "png_vs_polygon_dice"] > 0.99
    text = checks.report(df)
    assert "outline" in text and "子宫肌瘤" in text


def test_index_has_no_pixels(fake_root):
    df = checks.build_index(fake_root)
    assert isinstance(df, pd.DataFrame) and df.shape[1] < 20
