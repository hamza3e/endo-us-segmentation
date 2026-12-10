# Evaluation standard for multi-hospital ultrasound data (one page)

A checklist for a PhD project that trains a model on ultrasound from several hospitals. Each step says what to do and
what to write down. This repo follows it where the data allow; where it cannot (no hospital label per image), it says so.

## 1. Before training: check the data
- Count patients, images and lesions per hospital, device and probe. Write the table down; it is the first thing a
  reviewer asks for.
- Check every mask against its source annotation (polygon, tool export). In this repo 47 released masks were outlines
  instead of filled lesions; a model trained on them learns rings.
- Check labels: unexpected classes, empty masks, very small lesions, several images of the same patient.
- Look at the screens: device names, measurements and calipers burned into the image can act as shortcuts.
- Keep the checks as a script that writes a report, so every new hospital's data goes through the same checks.

## 2. Splits
- Always split by patient, never by image or video frame.
- Fix the test set before training and lock it (a hash of the split file in the protocol). Nothing is tuned on it.
- For "will it work at a new hospital?", hold out whole hospitals (train on the others, test on the held-out one) and
  compare with a model that saw that hospital, at the same training size.

## 3. Labels and readers
- Write the annotation protocol (what counts as the lesion boundary, which images are annotated) before annotating.
- Have a second reader outline a sample (for example 50 images or 20%, spread over hospitals). Report Dice and HD95
  between readers; this is the ceiling a model can reach and the noise in every result.
- Agree an adjudication rule for disagreements. Record reader, date and tool version with each outline.
- If a model pre-draws outlines for readers, measure how often they accept or edit, and compare a sample with outlines
  drawn from scratch, so the assistant does not quietly pull readers towards the model.

## 4. Metrics
- Dice and HD95 (in mm when pixel spacing is known) per image; share of lesions found; empty outputs counted, not
  dropped.
- Report per hospital and per device, each with a 95% interval from resampling patients.
- Show the worst cases with a one-line reason each.

## 5. Reporting
- Freeze the analysis plan with a hash before training; log every later change and say which results it affects.
- Keep a decision log: what was chosen, what was checked, what changed.
- Say plainly what the data do not cover (lesion types, hospitals, devices, operators).
