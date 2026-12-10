"""Patient-level splits: a locked test set, a validation set, and nested training fractions.

Run once: `python -m eus.splits data/index.csv data/splits.csv`. The output is committed and its sha256 is written in
PROTOCOL.md before any training.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

SEED = 2026
TEST_FRAC = 0.20
VAL_FRAC = 0.15  # of the patients left after the test set
FRACTIONS = (0.25, 0.5, 1.0)


def make_splits(
    patients, seed: int = SEED, test_frac: float = TEST_FRAC, val_frac: float = VAL_FRAC, fractions=FRACTIONS
) -> pd.DataFrame:
    pats = np.array(sorted(set(patients)))
    rng = np.random.default_rng(seed)
    rng.shuffle(pats)
    n_test = round(len(pats) * test_frac)
    test, rest = pats[:n_test], pats[n_test:]
    n_val = round(len(rest) * val_frac)
    val, train = rest[:n_val], rest[n_val:]
    rows = [(p, "test", np.nan) for p in test] + [(p, "val", np.nan) for p in val]
    start = 0
    for f in sorted(fractions):
        stop = math.ceil(len(train) * f)
        rows += [(p, "train", f) for p in train[start:stop]]
        start = stop
    df = pd.DataFrame(rows, columns=["patient", "split", "min_fraction"]).sort_values("patient")
    check(df)
    return df.reset_index(drop=True)


def check(df: pd.DataFrame) -> None:
    """Raise if any patient is in more than one split or a training patient has no fraction."""
    if df["patient"].duplicated().any():
        raise ValueError("a patient appears in more than one split")
    tr = df[df["split"] == "train"]
    if tr["min_fraction"].isna().any():
        raise ValueError("training patient without a fraction")


def train_patients(df: pd.DataFrame, fraction: float) -> list[str]:
    tr = df[(df["split"] == "train") & (df["min_fraction"] <= fraction + 1e-9)]
    return sorted(tr["patient"])


def patients_in(df: pd.DataFrame, split: str) -> list[str]:
    return sorted(df.loc[df["split"] == split, "patient"])


def main(index_csv: str, out_csv: str) -> None:
    index = pd.read_csv(index_csv)
    included = index[index["included"]]
    df = make_splits(included["patient"].unique())
    df.to_csv(out_csv, index=False)
    counts = df.groupby("split").size().to_dict()
    print(f"wrote {out_csv}: {counts}; train by fraction:", {f: len(train_patients(df, f)) for f in FRACTIONS})


if __name__ == "__main__":
    main(*sys.argv[1:3])
