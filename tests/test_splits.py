import pandas as pd
import pytest

from eus.splits import check, make_splits, patients_in, train_patients


def test_disjoint_nested_and_deterministic():
    pats = [f"P{i:03d}" for i in range(1, 215)]
    a, b = make_splits(pats), make_splits(pats)
    pd.testing.assert_frame_equal(a, b)
    assert len(patients_in(a, "test")) == 43 and len(patients_in(a, "val")) == 26
    t25, t50, t100 = (set(train_patients(a, f)) for f in (0.25, 0.5, 1.0))
    assert t25 < t50 < t100 and len(t100) == 145
    assert not t100 & set(patients_in(a, "test")) and not t100 & set(patients_in(a, "val"))


def test_check_rejects_overlap():
    df = pd.DataFrame({"patient": ["P001", "P001"], "split": ["train", "test"], "min_fraction": [1.0, None]})
    with pytest.raises(ValueError):
        check(df)


def test_committed_splits_match_seed():
    index = pd.read_csv("data/index.csv")
    committed = pd.read_csv("data/splits.csv")
    fresh = make_splits(index.loc[index["included"], "patient"].unique())
    pd.testing.assert_frame_equal(committed, fresh)
