# Results on the locked test set

Mean over test images; 95% intervals from 2,000 bootstrap resamples of test patients.

| Run | Arm | Training patients | Images | Dice | HD95 (px) | Dice > 0.5 | Empty outputs |
|---|---|---|---|---|---|---|---|
| nnunet_f25 | A: nnU-Net v2 (trained here) | 25% | 158 | 0.892 [0.858, 0.922] | 39.3 [29.7, 49.1] | 96% | 0 |
| nnunet_f50 | A: nnU-Net v2 (trained here) | 50% | 158 | 0.912 [0.884, 0.934] | 32.4 [21.9, 46.3] | 97% | 0 |
| nnunet_f100 | A: nnU-Net v2 (trained here) | 100% | 158 | 0.915 [0.891, 0.935] | 29.4 [20.6, 39.7] | 99% | 0 |
| tinyusfm_f100 | B2: TinyUSFM (fine-tuned) | 100% | 158 | 0.898 [0.872, 0.920] | 37.0 [26.6, 50.0] | 99% | 0 |
| usfm_f25 | B: USFM, ultrasound foundation model (fine-tuned) | 25% | 158 | 0.898 [0.872, 0.920] | 36.4 [26.5, 48.3] | 96% | 0 |
| usfm_f50 | B: USFM, ultrasound foundation model (fine-tuned) | 50% | 158 | 0.906 [0.884, 0.926] | 33.9 [24.1, 45.7] | 98% | 0 |
| usfm_f100 | B: USFM, ultrasound foundation model (fine-tuned) | 100% | 158 | 0.908 [0.881, 0.931] | 33.1 [24.0, 44.7] | 97% | 0 |
| medsam2_box | C: MedSAM2 with one box per lesion (no training) | none | 158 | 0.905 [0.893, 0.916] | 24.4 [20.1, 29.0] | 99% | 0 |

## Paired differences in Dice (same test images)

| Comparison | Difference | 95% interval |
|---|---|---|
| usfm_f25 minus nnunet_f25 | +0.006 | [-0.013, +0.023] |
| usfm_f50 minus nnunet_f50 | -0.006 | [-0.021, +0.010] |
| usfm_f100 minus nnunet_f100 | -0.007 | [-0.025, +0.013] |
| tinyusfm_f100 minus nnunet_f100 | -0.017 | [-0.032, -0.003] |
| medsam2_box minus nnunet_f100 | -0.010 | [-0.030, +0.013] |
