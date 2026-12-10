"""Agreement between outlines and between reviewers.

    python -m eus.agreement masks <dir_a> <dir_b> [<dir_c> ...]   # Dice / HD95 per pair, STAPLE with 3+ sets
    python -m eus.agreement reviews <review_a.json> [<review_b.json>]  # decision counts; Cohen's kappa for two

Mask folders hold <image_id>.png files (non-zero = lesion); only ids present in every folder are compared.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from eus.metrics import dice, hd95


def load_masks(folder) -> dict[str, np.ndarray]:
    return {p.stem: np.asarray(Image.open(p)) > 0 for p in sorted(Path(folder).glob("*.png"))}


def pairwise(sets: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    common = sorted(set.intersection(*(set(s) for s in sets.values())))
    rows = []
    for (na, a), (nb, b) in itertools.combinations(sets.items(), 2):
        d = [dice(a[i], b[i]) for i in common]
        h = [hd95(a[i], b[i]) for i in common]
        rows.append(
            {
                "a": na,
                "b": nb,
                "images": len(common),
                "dice_mean": float(np.mean(d)),
                "dice_min": float(np.min(d)),
                "hd95_mean": float(np.mean(h)),
            }
        )
    return rows


def staple(masks: list[np.ndarray], iters: int = 50, tol: float = 1e-6):
    """Binary STAPLE (Warfield et al. 2004) on one image. Returns (consensus probability map, sensitivity, specificity
    per rater). The prior is the mean foreground share of the raters."""
    d = np.stack([m.astype(float).ravel() for m in masks])  # raters x pixels
    prior = d.mean()
    p, q = np.full(len(masks), 0.9), np.full(len(masks), 0.9)
    w = d.mean(0)
    for _ in range(iters):
        a = prior * np.prod(np.where(d == 1, p[:, None], 1 - p[:, None]), axis=0)
        b = (1 - prior) * np.prod(np.where(d == 0, q[:, None], 1 - q[:, None]), axis=0)
        w_new = a / np.maximum(a + b, 1e-12)
        p = (d * w_new).sum(1) / max(w_new.sum(), 1e-12)
        q = ((1 - d) * (1 - w_new)).sum(1) / max((1 - w_new).sum(), 1e-12)
        if np.abs(w_new - w).max() < tol:
            w = w_new
            break
        w = w_new
    return w.reshape(masks[0].shape), p, q


def cohen_kappa(a: list[str], b: list[str]) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / n**2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def review_summary(paths: list[str]) -> dict:
    recs = [json.loads(Path(p).read_text()) for p in paths]
    out = {
        "readers": [r.get("reader", "") for r in recs],
        "counts": [dict(Counter(i["status"] for i in r["items"])) for r in recs],
    }
    if len(recs) == 2:
        a = {i["image_id"]: i for i in recs[0]["items"]}
        b = {i["image_id"]: i for i in recs[1]["items"]}
        common = sorted(k for k in set(a) & set(b) if a[k]["status"] != "pending" and b[k]["status"] != "pending")
        same_file = all(a[k]["image_sha256"] == b[k]["image_sha256"] for k in common)
        out.update(
            both_reviewed=len(common),
            same_files=same_file,
            kappa=cohen_kappa([a[k]["status"] for k in common], [b[k]["status"] for k in common]) if common else None,
        )
    return out


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cmd, args = argv[0], argv[1:]
    if cmd == "masks":
        sets = {Path(f).name: load_masks(f) for f in args}
        for r in pairwise(sets):
            print(json.dumps(r))
        if len(sets) >= 3:
            common = sorted(set.intersection(*(set(s) for s in sets.values())))
            sens = np.mean([staple([s[i] for s in sets.values()])[1] for i in common], axis=0)
            print(json.dumps({"staple_mean_sensitivity": dict(zip(sets, map(float, sens), strict=True))}))
    elif cmd == "reviews":
        print(json.dumps(review_summary(args), indent=2))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
