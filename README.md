# endo-us-segmentation

Can a model outline endometriosis lesions on transvaginal ultrasound, how much labelled data does it need, and can a
one-box assistant speed up the outlining that a new multi-hospital dataset needs? Tested on a public dataset of 762
images from 214 patients. Research prototype, not for clinical use.

> **Status (20 Dec 2026):** all eight planned runs across arms A, B, B2 and C are scored on the locked test set.
> `nnunet_f25` and `nnunet_f50` were completed later on Colab and added to the report (see DECISIONS D18).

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
Locked test set: 158 images from 43 patients. Mean Dice with 95% intervals from resampling test patients
(`results/results.md`, made by `eus.report`).

| Run | Training patients | Dice | HD95 (px) | Lesion found (Dice > 0.5) |
|---|---|---|---|---|
| A: nnU-Net v2 | 100% | 0.915 [0.891, 0.935] | 29.4 [20.6, 39.7] | 99% |
| A: nnU-Net v2 | 50% | 0.912 [0.884, 0.934] | 32.4 [21.9, 46.3] | 97% |
| A: nnU-Net v2 | 25% | 0.892 [0.858, 0.922] | 39.3 [29.7, 49.1] | 96% |
| B: USFM, fine-tuned | 100% | 0.908 [0.881, 0.931] | 33.1 [24.0, 44.7] | 97% |
| B: USFM, fine-tuned | 50% | 0.906 [0.884, 0.926] | 33.9 [24.1, 45.7] | 98% |
| B: USFM, fine-tuned | 25% | 0.898 [0.872, 0.920] | 36.4 [26.5, 48.3] | 96% |
| B2: TinyUSFM, fine-tuned | 100% | 0.898 [0.872, 0.920] | 37.0 [26.6, 50.0] | 99% |
| C: MedSAM2, one box per lesion | none | 0.905 [0.893, 0.916] | 24.4 [20.1, 29.0] | 99% |

Paired differences in Dice on the same images: USFM minus nnU-Net at 25% +0.006 [-0.013, +0.023], at 50% -0.006
[-0.021, +0.010], at 100% -0.007 [-0.025, +0.013]; TinyUSFM minus nnU-Net -0.017 [-0.032, -0.003]; MedSAM2 minus
nnU-Net -0.010 [-0.030, +0.013].

By the interpretation rules written in `PROTOCOL.md` before training:
- **Question 1.** With all training patients, there is no clear difference between USFM and nnU-Net. TinyUSFM is
  slightly below nnU-Net.
- **Question 2.** At 25% and 50% of the training patients (37 and 73 patients), there is no clear difference between
  USFM and nnU-Net either. USFM is +0.006 higher at 25% and -0.006 lower at 50%; both 95% intervals include zero.
  With 43 test patients, differences of one or two Dice points remain inconclusive, as expected in the protocol.
- **Question 3.** With one box per lesion and no training on these data, MedSAM2 comes within a point of nnU-Net and
  has the smallest boundary errors (HD95), because the box keeps it away from other structures. The boxes are made
  from the clinicians' outlines, so this is an upper bound for a person drawing boxes.

![Dice by share of training patients](results/label_efficiency.png)

### Where the models fail
`results/failures.png` shows the three worst test images for nnU-Net, USFM and MedSAM2 (clinicians' outline green,
model red). In five of the six worst cases of the two trained models, the model outlined a second dark, cyst-like
region that the clinicians did not outline, next to or instead of the measured lesion. Whether that region is
another endometrioma left unlabelled or a different structure (a follicle, bowel, fluid) needs a gynaecologist; the
review page is built for that question. MedSAM2's worst cases are disagreements about the edge inside the box.

Limits: one hospital group in China, almost only ovarian endometriomas, no device or hospital per image, a single
outline per lesion (no second reader), boxes for MedSAM2 taken from the truth.


## Reproduce
```
uv venv && uv pip install -e ".[dev,plot]" && uv run pytest -q
python -m eus.checks <dataset_root> data/index.csv results/data_checks.md
```
GPU runs: `notebooks/colab_run.ipynb` (Colab, data and runs on Google Drive), then
`python -m eus.report <dataset_root> runs results`.

## Files
[MODEL_CARD.md](MODEL_CARD.md), [DECISIONS.md](DECISIONS.md) (what Claude Code proposed, what I checked, what changed), [DATA_CARD.md](DATA_CARD.md),
[EVAL_STANDARD.md](EVAL_STANDARD.md) (one page for multi-hospital ultrasound projects), [SECURITY.md](SECURITY.md),
[NOTICE](NOTICE) (data and model licences; the USFM weights are for non-commercial research).
