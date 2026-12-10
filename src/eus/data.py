"""Read the GZUCMEMsdata folder: image records, lesion masks from the LabelMe polygons, and the released PNG masks.

The ground truth in this repo is the set of polygons labelled 内异症 (endometriosis) in each LabelMe JSON file,
rasterised at the image size. The released PNG masks are only compared against it (see eus.checks), because some of
them do not match their own polygons (DECISIONS D4).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LESION_LABEL = "内异症"  # endometriosis
FOLDER_RE = re.compile(r"^P(\d{3})(TVUS|TRUS)$")
IMAGE_RE = re.compile(r"^P(\d{3})(TVUS|TRUS)([A-Z])$")


@dataclass(frozen=True)
class Record:
    image_id: str  # e.g. P001TVUSA
    patient: str  # e.g. P001
    modality: str  # TVUS or TRUS
    rel_path: str  # path of the JPG relative to the dataset root


def scan(root: str | Path) -> list[Record]:
    """List every image in the dataset root. Unexpected folder or file names raise, so nothing is skipped silently."""
    root = Path(root)
    records = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        m = FOLDER_RE.match(folder.name)
        if not m:
            raise ValueError(f"unexpected folder name: {folder.name}")
        for jpg in sorted(folder.glob("*.jpg")):
            mi = IMAGE_RE.match(jpg.stem)
            if not mi or mi.group(1) != m.group(1) or mi.group(2) != m.group(2):
                raise ValueError(f"unexpected image name {jpg.name} in {folder.name}")
            records.append(Record(jpg.stem, f"P{mi.group(1)}", mi.group(2), f"{folder.name}/{jpg.name}"))
    if not records:
        raise ValueError(f"no images found under {root}")
    return records


def jpg_path(root: str | Path, rec: Record) -> Path:
    return Path(root) / rec.rel_path


def load_shapes(root: str | Path, rec: Record) -> list[dict]:
    path = jpg_path(root, rec).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8"))["shapes"]


def lesion_polygons(shapes: list[dict]) -> list[list[tuple[float, float]]]:
    """Polygons labelled as endometriosis. Other labels are left out; a non-polygon lesion shape raises."""
    polys = []
    for s in shapes:
        if s.get("label") != LESION_LABEL:
            continue
        if s.get("shape_type", "polygon") != "polygon":
            raise ValueError(f"lesion shape of type {s.get('shape_type')} is not handled")
        polys.append([(float(x), float(y)) for x, y in s["points"]])
    return polys


def rasterise(polys: list[list[tuple[float, float]]], size: tuple[int, int]) -> np.ndarray:
    """Boolean mask of shape (height, width) for polygons in pixel coordinates; size is (width, height)."""
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for poly in polys:
        if len(poly) >= 3:
            draw.polygon(poly, fill=1, outline=1)
    return np.asarray(canvas, dtype=bool)


def gt_mask(root: str | Path, rec: Record) -> np.ndarray:
    size = Image.open(jpg_path(root, rec)).size
    return rasterise(lesion_polygons(load_shapes(root, rec)), size)


def png_mask(root: str | Path, rec: Record) -> np.ndarray:
    """The released PNG mask, any non-zero value counted as lesion."""
    jpg = jpg_path(root, rec)
    arr = np.asarray(Image.open(jpg.with_name(jpg.stem + "Mask.png")))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def load_rgb(root: str | Path, rec: Record) -> np.ndarray:
    return np.asarray(Image.open(jpg_path(root, rec)).convert("RGB"))


def load_gray(root: str | Path, rec: Record) -> np.ndarray:
    return np.asarray(Image.open(jpg_path(root, rec)).convert("L"))
