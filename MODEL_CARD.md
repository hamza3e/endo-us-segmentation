# Model card

Research prototype. Not for clinical use. No model weights are released here; the runs can be repeated with
`notebooks/colab_run.ipynb`.

## Models
| Run | What it is | Trained here on |
|---|---|---|
| nnunet_f100 | nnU-Net v2 2.8.1, 2D, 100 epochs, fold `all` | 145 patients, 518 images |
| usfm_f25 / f50 / f100 | USFM weights in TinyUSFM's `USFM_Seg` network, fine-tuned 100 epochs at 224 x 224 | 37 / 73 / 145 patients |
| tinyusfm_f100 | TinyUSFM, fine-tuned the same way | 145 patients |
| medsam2_box | MedSAM2 (MedSAM2_latest), one box per lesion, no training on these data | none |

## Intended use
Comparing segmentation approaches for ovarian endometriomas on transvaginal ultrasound, and testing a review step
in which a clinician accepts, rejects or flags model outlines. Not for diagnosis, treatment or screening.

## Data
GZUCMEMsdata (CC0): 762 TVUS images from 214 patients, one hospital group in China, four devices, mostly ovarian
endometriomas. See [DATA_CARD.md](DATA_CARD.md).

## Evaluation
Locked test set of 43 patients (158 images), split by patient before training. Results with intervals in
[README](README.md#results) and `results/results.md`. All runs reach a mean Dice near 0.90 to 0.92; the differences
between A, B and C are small and mostly within the intervals.

## Known limits
- One hospital group; no device or hospital label per image, so no test on a new site or machine.
- Almost only endometriomas. Nothing here is evidence about deep endometriosis or adenomyosis.
- One outline per lesion; no second reader, so no estimate of how much clinicians themselves disagree.
- In the worst test cases the trained models also outline a second dark, cyst-like region next to the measured
  lesion. Whether that is an unlabelled lesion or a different structure needs a clinician.
- On-screen calipers and measurements stay in the images and may act as a shortcut (DECISIONS D12).
- MedSAM2's boxes are made from the clinicians' outlines, so its numbers are an upper bound for real use.
- nnU-Net at 25% and 50% of the training patients was not run (DECISIONS D16).

## Licences
USFM and TinyUSFM weights are for non-commercial research; MedSAM2 and nnU-Net under their own licences. See
[NOTICE](NOTICE).
