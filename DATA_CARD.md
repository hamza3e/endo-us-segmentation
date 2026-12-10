# Data card

| | |
|---|---|
| Source | GZUCMEMsdata, "Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions", Liu J., Zhao C., Guo L., Wang Z., Cao L., Yan Y., Chen H., Liang X. Figshare, doi:10.6084/m9.figshare.31927908, issued 16 Aug 2026 |
| Licence | CC0 1.0 (DataCite record) |
| Origin | Four branches of Guangdong Provincial Hospital of Chinese Medicine, 2013-2018, four ultrasound devices (dataset README). Patients with surgically and histopathologically confirmed endometriosis |
| Content | 218 patients, 781 2D images (JPEG screenshots including on-screen text and calipers), LabelMe polygons, PNG masks, Metadata.xlsx (folder, modality, image count, age, Chinese diagnosis text) |
| Annotation | "Experienced clinicians", multi-stage quality control; a 50-image subset annotated by two sonographers with agreement in an accompanying publication (not found; second-reader masks not released) |
| Used here | 762 TVUS images from 214 patients with at least one lesion polygon. Ground truth = polygons labelled 内异症 |
| Committed | `data/index.csv` (one row per image: ids, size, mode, polygon counts, lesion area share, PNG-vs-polygon checks), `data/splits.csv` (patient, split, training fraction). No pixels, no diagnosis text |
| Not committed | images, masks, JSON files (downloaded by the notebook, md5 4e57c35425ef9c903d13686eb3dbc4cf) |

## What the data are, and are not
- Mostly **ovarian endometriomas**: 211 of 218 diagnosis texts mention a chocolate cyst / endometrioma, 30 mention
  adenomyosis, 2 a nodule or deep lesion (keyword counts on the Metadata.xlsx diagnosis text, DECISIONS D1). Results
  say nothing about deep endometriosis or adenomyosis segmentation.
- One hospital group in one country. No hospital or device label per image (DECISIONS D5).
- Several images per patient (median 3, up to 11): all splits are by patient.
- Released PNG masks: 47 are outlines only (DECISIONS D4).

## Splits
| Split | Patients | Images |
|---|---|---|
| Train 25% / 50% / 100% | 37 / 73 / 145 | 137 / 252 / 518 |
| Validation | 26 | 86 |
| Test (locked) | 43 | 158 |
