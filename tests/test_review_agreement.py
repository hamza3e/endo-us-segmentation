import json

import numpy as np
from PIL import Image

from eus import agreement, review_pack


def sq(x0, s=10, shape=(40, 40)):
    m = np.zeros(shape, bool)
    m[10 : 10 + s, x0 : x0 + s] = True
    return m


def test_staple_recovers_consensus_and_flags_bad_rater():
    truth = sq(10)
    raters = [truth, truth.copy(), np.roll(truth, 6, axis=1)]
    w, sens, _ = agreement.staple(raters)
    assert (w > 0.5).sum() > 0 and agreement.dice(w > 0.5, truth) > 0.9
    assert sens[2] < sens[0]


def test_kappa():
    assert agreement.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(agreement.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9


def test_pairwise_masks(tmp_path):
    for name, x0 in (("r1", 10), ("r2", 12)):
        (tmp_path / name).mkdir()
        Image.fromarray(sq(x0).astype(np.uint8) * 255).save(tmp_path / name / "P901TVUSA.png")
    rows = agreement.pairwise({n: agreement.load_masks(tmp_path / n) for n in ("r1", "r2")})
    assert rows[0]["images"] == 1 and 0.7 < rows[0]["dice_mean"] < 0.9


def test_review_summary(tmp_path):
    def rec(reader, statuses):
        items = [
            {"image_id": f"P90{i}TVUSA", "image_sha256": "x", "model_sha256": "y", "status": s, "note": ""}
            for i, s in enumerate(statuses)
        ]
        p = tmp_path / f"{reader}.json"
        p.write_text(json.dumps({"reader": reader, "items": items, "change_log": []}))
        return str(p)

    out = agreement.review_summary(
        [rec("A", ["accepted", "rejected", "pending"]), rec("B", ["accepted", "rejected", "accepted"])]
    )
    assert out["both_reviewed"] == 2 and out["kappa"] == 1.0 and out["same_files"]


def test_review_pack(fake_root, tmp_path):
    run = tmp_path / "run" / "pred"
    run.mkdir(parents=True)
    Image.fromarray(np.zeros((48, 64), np.uint8)).save(run / "P901TVUSA.png")
    ids = review_pack.build(fake_root, run.parent, tmp_path / "pack", reference=True)
    assert ids == ["P901TVUSA"]
    for sub in ("images/P901TVUSA.jpg", "model/P901TVUSA.png", "reference/P901TVUSA.png"):
        assert (tmp_path / "pack" / sub).exists()
