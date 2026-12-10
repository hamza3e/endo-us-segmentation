"""Score every finished run on the locked test set and write the results.

    python -m eus.report <dataset_root> runs results

Each run folder holds `pred/<image_id>.png` (0 = background, non-zero = lesion) and `run.json`. Smoke runs are
skipped. A run that lacks a prediction for any test image raises: nothing is scored on a partial set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from eus import data
from eus.metrics import bootstrap_mean, bootstrap_paired_diff, dice, hd95
from eus.splits import patients_in

REFERENCE = "nnunet_f100"
LABELS = {
    "nnunet": "A: nnU-Net v2 (trained here)",
    "usfm": "B: USFM, ultrasound foundation model (fine-tuned)",
    "tinyusfm": "B2: TinyUSFM (fine-tuned)",
    "medsam2_box": "C: MedSAM2 with one box per lesion (no training)",
}


def arm_label(run: str) -> str:
    for k, v in LABELS.items():
        if run == k or run.startswith(k + "_f"):
            return v
    return run


def fraction_of(run: str) -> float:
    return int(run.rsplit("_f", 1)[1]) / 100 if "_f" in run else np.nan


def score_runs(root, runs_dir, index_csv="data/index.csv", splits_csv="data/splits.csv") -> pd.DataFrame:
    index, splits = pd.read_csv(index_csv), pd.read_csv(splits_csv)
    test = index[index["included"] & index["patient"].isin(patients_in(splits, "test"))]
    recs = {r.image_id: r for r in data.scan(root)}
    gts = {i: data.gt_mask(root, recs[i]) for i in test["image_id"]}
    rows = []
    for run_dir in sorted(p for p in Path(runs_dir).iterdir() if (p / "pred").is_dir()):
        meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
        if meta.get("smoke"):
            continue
        for image_id, patient in zip(test["image_id"], test["patient"], strict=True):
            f = run_dir / "pred" / f"{image_id}.png"
            if not f.exists():
                raise FileNotFoundError(f"{run_dir.name}: no prediction for {image_id}")
            pred = np.asarray(Image.open(f)) > 0
            gt = gts[image_id]
            if pred.shape != gt.shape:
                raise ValueError(f"{run_dir.name}/{image_id}: shape {pred.shape} != {gt.shape}")
            d = dice(pred, gt)
            rows.append(
                dict(
                    run=run_dir.name,
                    image_id=image_id,
                    patient=patient,
                    dice=d,
                    hd95=hd95(pred, gt),
                    detected=d > 0.5,
                    empty_pred=not pred.any(),
                )
            )
    return pd.DataFrame(rows)


def summarise(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, g in per.groupby("run"):
        dm, dlo, dhi = bootstrap_mean(g["dice"], g["patient"])
        hm, hlo, hhi = bootstrap_mean(g["hd95"], g["patient"])
        rows.append(
            dict(
                run=run,
                arm=arm_label(run),
                fraction=fraction_of(run),
                images=len(g),
                patients=g["patient"].nunique(),
                dice=dm,
                dice_lo=dlo,
                dice_hi=dhi,
                hd95=hm,
                hd95_lo=hlo,
                hd95_hi=hhi,
                detected=g["detected"].mean(),
                empty=int(g["empty_pred"].sum()),
            )
        )
    return pd.DataFrame(rows).sort_values(["arm", "fraction"])


def paired(per: pd.DataFrame, a: str, b: str):
    pa = per[per["run"] == a].set_index("image_id")
    pb = per[per["run"] == b].set_index("image_id").loc[pa.index]
    return bootstrap_paired_diff(pa["dice"], pb["dice"], pa["patient"])


def comparisons(per: pd.DataFrame) -> list[tuple[str, str, tuple]]:
    runs = set(per["run"])
    pairs = [(f"usfm_f{p}", f"nnunet_f{p}") for p in (25, 50, 100)]
    pairs += [("tinyusfm_f100", REFERENCE), ("medsam2_box", REFERENCE)]
    return [(a, b, paired(per, a, b)) for a, b in pairs if a in runs and b in runs]


def write_markdown(summary: pd.DataFrame, comps, path: Path) -> None:
    lines = [
        "# Results on the locked test set",
        "",
        "Mean over test images; 95% intervals from 2,000 bootstrap resamples of test patients.",
        "",
        "| Run | Arm | Training patients | Images | Dice | HD95 (px) | Dice > 0.5 | Empty outputs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
        frac = "none" if np.isnan(r.fraction) else f"{int(r.fraction * 100)}%"
        lines.append(
            f"| {r.run} | {r.arm} | {frac} | {r.images} | {r.dice:.3f} [{r.dice_lo:.3f}, {r.dice_hi:.3f}] | "
            f"{r.hd95:.1f} [{r.hd95_lo:.1f}, {r.hd95_hi:.1f}] | {r.detected:.0%} | {r.empty} |"
        )
    if comps:
        lines += [
            "",
            "## Paired differences in Dice (same test images)",
            "",
            "| Comparison | Difference | 95% interval |",
            "|---|---|---|",
        ]
        lines += [f"| {a} minus {b} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] |" for a, b, (m, lo, hi) in comps]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def figure(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for prefix, colour in (("nnunet", "#1f4e79"), ("usfm", "#c0504d")):
        s = summary[summary["run"].str.startswith(prefix + "_f")].sort_values("fraction")
        if len(s):
            x = s["fraction"] * 100
            ax.plot(x, s["dice"], "o-", color=colour, label=arm_label(prefix))
            ax.fill_between(x, s["dice_lo"], s["dice_hi"], color=colour, alpha=0.15)
    c = summary[summary["run"] == "medsam2_box"]
    if len(c):
        ax.axhline(c["dice"].iloc[0], color="#4f6228", ls="--", label=arm_label("medsam2_box"))
    ax.set_xlabel("Share of training patients used (%)")
    ax.set_ylabel("Mean Dice on test images")
    ax.set_xticks([25, 50, 100])
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def failure_gallery(
    root, per: pd.DataFrame, runs_dir: Path, path: Path, runs=("nnunet_f100", "usfm_f100", "medsam2_box"), k: int = 3
) -> list[str]:
    """Worst k test images per run: image, clinician outline (green), model output (red)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage

    runs = [r for r in runs if r in set(per["run"])]
    if not runs:
        return []
    recs = {r.image_id: r for r in data.scan(root)}
    fig, axes = plt.subplots(len(runs), k, figsize=(4 * k, 3.2 * len(runs)), squeeze=False)
    picked = []
    for i, run in enumerate(runs):
        worst = per[per["run"] == run].nsmallest(k, "dice")
        for j, row in enumerate(worst.itertuples()):
            rec = recs[row.image_id]
            img = data.load_rgb(root, rec).copy()
            gt = data.gt_mask(root, rec)
            pred = np.asarray(Image.open(runs_dir / run / "pred" / f"{row.image_id}.png")) > 0
            for m, col in ((gt, (0, 255, 0)), (pred, (255, 40, 40))):
                edge = m & ~ndimage.binary_erosion(m, iterations=2)
                img[edge] = col
            axes[i, j].imshow(img)
            axes[i, j].set_title(f"{run}: {row.image_id}, Dice {row.dice:.2f}", fontsize=8)
            axes[i, j].axis("off")
            picked.append(f"{run}:{row.image_id}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return picked


def main(root: str, runs_dir: str = "runs", out_dir: str = "results") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per = score_runs(root, runs_dir)
    if per.empty:
        raise SystemExit("no finished (non-smoke) runs to score")
    per.to_csv(out / "per_image.csv", index=False)
    summary = summarise(per)
    summary.to_csv(out / "summary.csv", index=False)
    comps = comparisons(per)
    write_markdown(summary, comps, out / "results.md")
    figure(summary, out / "label_efficiency.png")
    print("failure gallery:", failure_gallery(root, per, Path(runs_dir), out / "failures.png"))
    print((out / "results.md").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:4])
