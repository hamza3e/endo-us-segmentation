"""Arm B: fine-tune an ultrasound foundation model (USFM or TinyUSFM) for lesion segmentation, then predict the
test set.

Model classes and weight loading come from a clone of MacDunno/TinyUSFM at the pinned commit (see NOTICE); the
training loop is ours, because their binary-segmentation path for USFM_Seg gives a two-channel output to a one-channel
loss (DECISIONS D8). Runs on a GPU (Colab):

    python -m eus.train_fm --model USFM --fraction 1.0 --repo /content/TinyUSFM \
        --weights /content/drive/MyDrive/endo-us/weights/USFM_latest.pth \
        --data-root /content/drive/MyDrive/endo-us/raw/fin1.0 --out /content/drive/MyDrive/endo-us/runs/usfm_f100
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from eus import data
from eus.protocol import check_lock
from eus.splits import patients_in, train_patients

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MIN_LOADED_KEYS = 50  # fewer matched pretrained tensors than this means the weights did not load


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SegSet(Dataset):
    def __init__(self, root, records, augment: bool):
        self.root, self.records, self.augment = root, records, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        img = Image.fromarray(data.load_rgb(self.root, rec))
        mask = Image.fromarray(data.gt_mask(self.root, rec).astype(np.uint8) * 255)
        img = TF.resize(img, [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                img, mask = TF.rotate(img, angle), TF.rotate(mask, angle)
            if random.random() < 0.5:
                img = TF.adjust_gamma(img, random.uniform(0.7, 1.5))
            if random.random() < 0.5:
                img = TF.adjust_contrast(img, random.uniform(0.7, 1.4))
        x = TF.normalize(TF.to_tensor(img), MEAN, STD)
        y = torch.from_numpy(np.asarray(mask) > 127).float()[None]
        return x, y


def build_model(name: str, repo: str, weights: str | None):
    sys.path.insert(0, repo)
    if name == "USFM":
        from model.usfm_seg import VisionTransformer

        model = VisionTransformer(img_size=IMG_SIZE, num_classes=1)
        prefix_map = lambda k: f"transformer.{k}"  # noqa: E731  (as in TinyUSFM utils/load_model_seg.py)
        keep = lambda k: True  # noqa: E731
    elif name == "TinyUSFM":
        from model.tinyusfm_seg import SegmentationModel

        model = SegmentationModel(2)  # their binary setting: one output channel
        prefix_map = lambda k: k.replace("model.", "backbone.")  # noqa: E731
        keep = lambda k: k.startswith("model.")  # noqa: E731
    else:
        raise ValueError(name)
    info = {"loaded": 0}
    if weights:
        sd = torch.load(weights, map_location="cpu")
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        target = model.state_dict()
        mapped = {prefix_map(k): v for k, v in sd.items() if keep(k)}
        usable = {k: v for k, v in mapped.items() if k in target and target[k].shape == v.shape}
        model.load_state_dict(usable, strict=False)
        info = {
            "loaded": len(usable),
            "in_checkpoint": len(sd),
            "model_tensors": len(target),
            "skipped_shape_or_name": len(mapped) - len(usable),
        }
        if len(usable) < MIN_LOADED_KEYS:
            raise RuntimeError(f"only {len(usable)} pretrained tensors matched the model: weights did not load")
    return model, info


def dice_loss(logits, y, eps: float = 1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def val_dice(model, loader, device) -> float:
    model.eval()
    scores = []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            p = torch.sigmoid(model(x.to(device)).float()) > 0.5
        y = y.to(device).bool()
        inter = (p & y).sum((1, 2, 3)).float()
        denom = (p.sum((1, 2, 3)) + y.sum((1, 2, 3))).float()
        scores += torch.where(denom > 0, 2 * inter / denom.clamp(min=1), torch.ones_like(denom)).tolist()
    return float(np.mean(scores))


@torch.no_grad()
def predict(model, root, records, out_dir: Path, device) -> None:
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        rgb = data.load_rgb(root, rec)
        h, w = rgb.shape[:2]
        x = TF.resize(Image.fromarray(rgb), [IMG_SIZE, IMG_SIZE], interpolation=TF.InterpolationMode.BILINEAR)
        x = TF.normalize(TF.to_tensor(x), MEAN, STD)[None].to(device)
        prob = torch.sigmoid(model(x).float())
        prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        Image.fromarray((prob > 0.5).cpu().numpy().astype(np.uint8)).save(out_dir / f"{rec.image_id}.png")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["USFM", "TinyUSFM"], required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 16 images; output marked as smoke")
    a = ap.parse_args(argv)

    proto = check_lock()
    seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index, splits = pd.read_csv(a.index), pd.read_csv(a.splits)
    inc = index[index["included"]]
    recs = {r.image_id: r for r in data.scan(a.data_root)}

    def records_for(patients):
        return [recs[i] for i in inc.loc[inc["patient"].isin(patients), "image_id"]]

    tr = records_for(train_patients(splits, a.fraction))
    va = records_for(patients_in(splits, "val"))
    te = records_for(patients_in(splits, "test"))
    epochs = a.epochs
    if a.smoke:
        tr, va, te, epochs = tr[:16], va[:8], te[:8], 2

    model, load_info = build_model(a.model, a.repo, a.weights)
    model.to(device)
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(
        SegSet(a.data_root, tr, True),
        batch_size=a.batch_size,
        shuffle=True,
        num_workers=2,
        generator=g,
        drop_last=len(tr) > a.batch_size,
    )
    dl_va = DataLoader(SegSet(a.data_root, va, False), batch_size=a.batch_size, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = min(5, epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, epochs - warm)))
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, best, t0 = [], -1.0, time.time()
    for ep in range(epochs):
        model.train()
        losses = []
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
            if logits.shape[1] != 1:
                raise RuntimeError(f"expected one output channel, got {logits.shape[1]}")
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        vd = val_dice(model, dl_va, device)
        log.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_dice": vd})
        if vd > best:
            best = vd
            torch.save(model.state_dict(), out / "best.pt")
        print(f"epoch {ep + 1}/{epochs} loss {np.mean(losses):.4f} val dice {vd:.4f} best {best:.4f}", flush=True)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    predict(model, a.data_root, te, out / "pred", device)
    meta = {
        "arm": "B",
        "model": a.model,
        "fraction": a.fraction,
        "epochs": epochs,
        "seed": a.seed,
        "n_train_images": len(tr),
        "n_val_images": len(va),
        "n_test_images": len(te),
        "best_val_dice": best,
        "weights_loaded": load_info,
        "protocol_sha256": proto,
        "smoke": a.smoke,
        "minutes": round((time.time() - t0) / 60, 1),
        "device": str(device),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
