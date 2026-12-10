import json

import numpy as np
import pandas as pd
from PIL import Image

from eus import checks, data, report
from eus.splits import make_splits, patients_in


def test_report_end_to_end(fake_root, tmp_path, monkeypatch):
    idx = checks.build_index(fake_root)
    splits = make_splits(idx.loc[idx["included"], "patient"].unique(), test_frac=0.3, val_frac=0.2)
    idx.to_csv(tmp_path / "index.csv", index=False)
    splits.to_csv(tmp_path / "splits.csv", index=False)
    test_ids = idx.loc[idx["included"] & idx["patient"].isin(patients_in(splits, "test")), "image_id"]
    recs = {r.image_id: r for r in data.scan(fake_root)}
    for run, mode in (("nnunet_f100", "perfect"), ("medsam2_box", "empty"), ("usfm_f100", "smoke")):
        d = tmp_path / "runs" / run / "pred"
        d.mkdir(parents=True)
        (d.parent / "run.json").write_text(json.dumps({"smoke": mode == "smoke"}))
        for i in test_ids:
            gt = data.gt_mask(fake_root, recs[i])
            m = gt if mode == "perfect" else np.zeros_like(gt)
            Image.fromarray(m.astype(np.uint8)).save(d / f"{i}.png")
    monkeypatch.chdir(tmp_path)
    per = report.score_runs(fake_root, tmp_path / "runs", "index.csv", "splits.csv")
    assert set(per["run"]) == {"nnunet_f100", "medsam2_box"}  # smoke run skipped
    s = report.summarise(per).set_index("run")
    assert s.loc["nnunet_f100", "dice"] == 1.0 and s.loc["medsam2_box", "dice"] == 0.0
    comps = report.comparisons(per)
    assert comps[0][0] == "medsam2_box" and comps[0][2][0] == -1.0
    report.write_markdown(report.summarise(per), comps, tmp_path / "r.md")
    report.figure(report.summarise(per), tmp_path / "f.png")
    assert (tmp_path / "f.png").exists() and "Paired" in (tmp_path / "r.md").read_text()
    assert isinstance(per, pd.DataFrame)


def test_missing_prediction_raises(fake_root, tmp_path, monkeypatch):
    import pytest

    idx = checks.build_index(fake_root)
    splits = make_splits(idx.loc[idx["included"], "patient"].unique(), test_frac=0.3, val_frac=0.2)
    idx.to_csv(tmp_path / "index.csv", index=False)
    splits.to_csv(tmp_path / "splits.csv", index=False)
    (tmp_path / "runs" / "nnunet_f100" / "pred").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        report.score_runs(fake_root, tmp_path / "runs", "index.csv", "splits.csv")
