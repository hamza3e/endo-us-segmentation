"""Per-image segmentation metrics and patient-level bootstrap intervals."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * (pred & gt).sum() / denom)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th percentile of the symmetric surface distances, in pixels.

    If exactly one of the masks is empty the distance is undefined; it is set to the image diagonal (the worst
    possible value) so that a missed lesion is penalised and not dropped (PROTOCOL, Metrics).
    """
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float(np.hypot(*gt.shape))
    sp, sg = _surface(pred), _surface(gt)
    dt_g = ndimage.distance_transform_edt(~sg)
    dt_p = ndimage.distance_transform_edt(~sp)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def bootstrap_mean(values, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over images and a 95% interval from resampling patients (groups) with replacement."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        stats[b] = values[np.concatenate([idx[g] for g in pick])].mean()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def bootstrap_paired_diff(a, b, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) on the same images, with a patient-level 95% interval."""
    return bootstrap_mean(np.asarray(a, float) - np.asarray(b, float), groups, n_boot, seed)
