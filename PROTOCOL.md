# Analysis protocol (frozen before any model is trained)

The sha256 of this file is stored in `PROTOCOL.lock`. `eus.export`, `eus.train_fm` and `eus.medsam2_infer` refuse to
run if the file changed. Any change after freezing is logged in `DECISIONS.md` with the reason, and the results state
which version they used.

Version 1 (11 Dec 2026). Written after the data checks (`results/data_checks.md`) and the splits were made, and
before any model was trained or any prediction was made.

## Questions
1. On endometriosis lesions in transvaginal ultrasound, does a fine-tuned ultrasound foundation model (USFM) segment
   better than nnU-Net v2 trained on the same patients?
2. Does that difference change when only 25% or 50% of the training patients are labelled?
3. How close does a promptable model (MedSAM2), given one box per lesion and no training on these data, come to the
   clinicians' outlines?

## Data
- GZUCMEMsdata (Figshare doi:10.6084/m9.figshare.31927908, CC0 1.0), zip md5 4e57c35425ef9c903d13686eb3dbc4cf:
  218 patients, 781 images, four branches of one hospital group, four devices (per the dataset README).
- Ground truth: polygons labelled 内异症 (endometriosis) in the LabelMe files, rasterised at image size. The
  released PNG masks are not used for training or scoring (47 of them hold only the lesion outline; see
  `results/data_checks.md` and DECISIONS D4).
- Included: TVUS images with at least one lesion polygon: 762 images, 214 patients. Excluded: the 4 TRUS
  examinations (the question is about TVUS) and 1 image whose only polygon is labelled 子宫肌瘤 (fibroid).
- `data/index.csv` sha256 3f7b399dffccfde83966acea0ad3b91ca4b7324a5dd288cf8fac174e0342be31.

## Splits (by patient)
- `python -m eus.splits`, seed 2026: test 20% of patients (43), validation 15% of the rest (26), training the rest
  (145). Training fractions are nested: 25% (37 patients), 50% (73), 100% (145).
- `data/splits.csv` sha256 fec306c17a7b29621f0ef8c91cd0a6b910feef28970b97f4dcfe10a13eb00fc9.
- The test set is used once per run, after training ends. No setting is chosen on test results.

## Arms
| Run | Model | Training data | Settings |
|---|---|---|---|
| nnunet_f25, nnunet_f50, nnunet_f100 | nnU-Net v2 2.8.1, `2d` configuration, fold `all` | training patients of the fraction (validation patients not used) | `nnUNetTrainer_100epochs` (compute budget), one grey channel, default preprocessing and inference |
| usfm_f25, usfm_f50, usfm_f100 | USFM weights (USFM_latest.pth) in the `USFM_Seg` network of TinyUSFM at commit f3096e9 | training patients of the fraction; checkpoint chosen by mean Dice on the validation patients | 224 x 224 RGB input, 100 epochs, AdamW lr 1e-4, weight decay 1e-4, 5 warm-up epochs then cosine, batch 8, BCE + Dice loss, flips, rotation 15 degrees, gamma and contrast changes, seed 2026 |
| tinyusfm_f100 | TinyUSFM weights in `TinyUSFM_Seg` | as usfm_f100 | as usfm |
| medsam2_box | MedSAM2_latest.pt, config sam2.1_hiera_t512, MedSAM2 at commit 332f30d | none | one box per lesion polygon, each side moved out by U(0, 10%) of the box size, seeded by image id; masks of all boxes joined |

A run whose pretrained weights match fewer than 50 tensors of the network stops with an error (the weights would not
have loaded).

## Metrics
Per test image, at the original image size: Dice; HD95 in pixels (no pixel spacing in the JPEGs), set to the image
diagonal if exactly one of prediction and truth is empty; lesion found = Dice above 0.5. Per run: mean over images
with a 95% interval from 2,000 bootstrap resamples of test patients. Paired differences in Dice are computed on the
same test images with the same patient-level bootstrap.

## Comparisons
Primary: usfm_f100 minus nnunet_f100 (question 1); usfm_f25 minus nnunet_f25 and usfm_f50 minus nnunet_f50
(question 2). Descriptive: medsam2_box and its difference from nnunet_f100 (question 3; arm C uses a box drawn from
the truth, so it answers a different use, an assistant for annotation, and is not a ranking of models).
Secondary: tinyusfm_f100 minus nnunet_f100; HD95; share of lesions found.

## Interpretation rules (written in advance)
- A paired difference whose 95% interval excludes 0 is reported as a difference in that direction; otherwise as
  "no clear difference", with the interval.
- With 43 test patients, differences below a few Dice points are expected to be inconclusive. That is reported as is.
- Results apply to mostly ovarian endometriomas from one hospital group in China; nothing here is evidence about
  deep endometriosis, adenomyosis or other hospitals.

## Not planned
No device- or hospital-level split: the released metadata has no hospital or device per image, and image sizes do
not form clear groups (DECISIONS D5). Any later analysis is labelled follow-up, with its own protocol version.
