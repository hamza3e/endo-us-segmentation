# endo-us-segmentation

Can a model outline endometriosis lesions on transvaginal ultrasound, how much labelled data does it need, and can a
one-box assistant speed up the outlining that a new multi-hospital dataset needs? Tested on a public dataset of 762
images from 214 patients. Research prototype, not for clinical use.

> **Status (11 Dec 2026): protocol frozen, all three arms tested on small smoke runs; full runs pending.** No result
> numbers yet. Numbers will appear here only from `eus.report` on the full runs.

## In plain words
Three ways to outline a lesion are compared on the same patients:
- **A.** nnU-Net v2, the standard self-configuring segmentation network, trained here.
- **B.** USFM, a model pre-trained on a large collection of ultrasound images, then trained here on the same patients.
  Both A and B are also trained with only a quarter and a half of the labelled patients.
- **C.** MedSAM2, a model that needs no training on this data: a person draws one box around each lesion and it
  outlines the lesion inside the box.

A review page ([tool/review.html](tool/review.html)) lets a clinician accept, reject or flag each outline. It opens
images from a local folder and cannot send anything over the network, so images stay on the hospital computer.
`eus.agreement` turns two readers' outlines or decisions into agreement numbers (Dice, HD95, STAPLE, kappa).

## What the data checks found
Before any model was trained, `eus.checks` read every image and annotation (`results/data_checks.md`):
- 47 of the released mask files hold only the outline of the lesion, not the filled lesion. The polygons in the
  annotation files are correct, so they are the ground truth here.
- One annotation is a fibroid, not endometriosis; it is left out.
- The dataset comes from four hospitals and four devices, but no file says which image came from where, so a
  "new hospital" test is not possible on this data.
- Almost all lesions are ovarian endometriomas. Nothing here speaks to deep endometriosis or adenomyosis.

## Design
Frozen in [PROTOCOL.md](PROTOCOL.md) before any full training (sha256 in `PROTOCOL.lock`).
- Splits by patient, seed 2026: locked test set of 43 patients (158 images), validation 26, training 145, with nested
  25% / 50% / 100% training sets.
- A: nnU-Net v2 2.8.1, 2D, 100 epochs (compute budget). B: USFM in the network of TinyUSFM's code, fine-tuned 100
  epochs; TinyUSFM at 100% as a second foundation model. C: MedSAM2 with one box per lesion, made from the
  clinicians' polygons with a random margin (it simulates a person drawing a box).
- Metrics: Dice, HD95 in pixels, share of lesions found; 95% intervals from resampling test patients; paired
  differences on the same images.

## Results
Pending full runs.

## Reproduce
```
uv venv && uv pip install -e ".[dev,plot]" && uv run pytest -q
python -m eus.checks <dataset_root> data/index.csv results/data_checks.md
```
GPU runs: `notebooks/colab_run.ipynb` (Colab, data and runs on Google Drive), then
`python -m eus.report <dataset_root> runs results`.

## Files
[DECISIONS.md](DECISIONS.md) (what Claude Code proposed, what I checked, what changed), [DATA_CARD.md](DATA_CARD.md),
[EVAL_STANDARD.md](EVAL_STANDARD.md) (one page for multi-hospital ultrasound projects), [SECURITY.md](SECURITY.md),
[NOTICE](NOTICE) (data and model licences; the USFM weights are for non-commercial research).
