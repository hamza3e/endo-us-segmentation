# Decisions log

Format: decision, who proposed it (the author or the AI, Claude Code), what was checked, what was changed.

## D1. Question and dataset (10-11 Dec 2026)
- First plan (AI, 10 Dec): uterus segmentation on UterUS (3D TVUS) with 2D nnU-Net only, tested on an unseen centre.
- Author's review (11 Dec): nnU-Net alone misses the current ultrasound foundation-model work; the target lab's
  AI4EA project (10 Dutch hospitals) needs annotation that is fast and reliable; UterUS labels the uterine cavity of
  normal uteri; a new open endometriosis ultrasound dataset exists on Figshare. Proposed nnU-Net as the baseline
  against an ultrasound foundation model and a promptable model.
- Checked (AI): the Figshare DOI resolves (DataCite: CC0 1.0, 146 MB, issued 16 Aug 2026); README and metadata read;
  UterUS label definition confirmed in its paper; USFM, TinyUSFM, MedSAM2 code and weights available.
- Found while checking: the metadata has no hospital or device per image, and 211 of 218 diagnosis texts mention an
  ovarian endometrioma (chocolate cyst). Both are stated as limits.
- Decision: GZUCMEMsdata is the dataset; UterUS dropped from this version.

## D2. TVUS only
The 4 TRUS examinations are excluded: the target work is transvaginal ultrasound, and 4 patients are too few to say
anything about TRUS.

## D3. One polygon labelled as a fibroid
P096TVUSD carries one polygon labelled 子宫肌瘤 (uterine fibroid) and no lesion polygon. Fibroids are not the target;
the image has no endometriosis outline, so it is excluded. Its PNG mask contains the fibroid.

## D4. Ground truth from the polygons, not the PNG masks
- Checked (AI): PNG masks come in two encodings (0/255 and mixed values). Dice between PNG and rasterised polygon is
  below 0.5 in 48 images. In 47 of them the PNG pixels lie on the polygon edge and cover under 30% of its area: the
  PNG holds the outline, not the filled lesion (`eus.checks.png_outline_only`).
- Checked visually by the AI on four of the worst images (P021TVUSA, P036TVUSE, P122TVUSA, P141TVUSB): the polygon
  covers the lesion each time.
- Decision: polygons are the ground truth everywhere. Using the PNGs would have taught every model that 47 lesions
  are thin rings.

## D5. No device or hospital split
The dataset README says four hospitals and four devices, but no file says which image came from where. Image sizes
were checked as a proxy: 66 different sizes, 11 with ten or more images, 12 patients with images of more than one
size. That does not give a defensible grouping, so the planned exploratory proxy-device test was dropped before the
protocol was written. The multi-hospital question is covered in `EVAL_STANDARD.md` and in luna25-scanner-shift.

## D6. Splits
Test 20% of patients (43), validation 15% of the rest (26), training 145, nested fractions 25/50/100%, seed 2026.
nnU-Net does not use the validation patients (fold `all`); arm B uses them only to pick the checkpoint. Both arms see
the same training patients at each fraction.

## D7. nnU-Net settings
2D configuration, one grey channel, fold `all`, `nnUNetTrainer_100epochs` instead of the default 1,000 epochs, to
fit about one GPU day for all runs. nnU-Net's planner chose patch 512 x 768, batch 7 (local planning check). This
likely understates nnU-Net slightly; it is the same budget at every fraction, and the README says so.

## D8. Arm B: our training loop around the TinyUSFM model code
- Checked (AI): in TinyUSFM's `train_seg.py`, binary segmentation uses a one-channel BCE loss, but `USFM_Seg` built
  with `num_classes=2` returns two channels, so the binary path does not run for USFM. `TinyUSFM_Seg` handles it.
- Decision: import their model classes and weight-key mapping from a pinned clone (commit f3096e9); write the training
  loop here (`eus.train_fm`); build `USFM_Seg` with one output channel.
- Checked (AI, locally): USFM_latest.pth loads 158 of its 188 tensors (all 12 transformer blocks); the 30 left out are
  the ViT patch and position embeddings, which this network replaces with an ImageNet ResNet-50 stem (TransUNet-style
  hybrid, as in their code). TinyUSFM loads 150 of 150. A run stops if fewer than 50 tensors match.
- Simplified: their augmentations (flips, rotation 30 degrees, gamma, scale crop, contrast) reduced to horizontal
  flip, rotation 15 degrees, gamma and contrast; no vertical flip, because image orientation carries meaning in TVUS.
- Weight files are checked by sha256 in the notebook against the files loaded here on 11 Dec 2026.

## D9. Arm C: MedSAM2 with boxes from the truth
- One box per lesion polygon, each side moved out by U(0, 10%) of the box size, seeded by image id. This simulates a
  person drawing a box; it uses the ground truth, so arm C is reported as an annotation assistant, never as automatic
  segmentation or as a model ranking.
- MedSAM2_latest.pt with config `sam2.1_hiera_t512.yaml` (the one MedSAM2's scripts use), through SAM 2's image
  predictor; masks of several boxes are joined. UltraSam was not added: its mmdet stack costs setup time, and one
  promptable model answers the question.

## D10. Pre-training overlap
USFM (2024), TinyUSFM (2026, pre-training data from before this dataset was released) and MedSAM2 (2025) were
trained before GZUCMEMsdata was published (16 Aug 2026), so the test images cannot be in their pre-training data.
Similar endometrioma images from other public sets (e.g. MMOTU ovarian tumours) may be; this would favour arms B and
C and is stated as a limit.

## D11. Smoke runs on a few test images
The CPU smoke tests of arm B (16 training images, 2 epochs) and arm C wrote predictions for 8 test images, outside
`runs/` scoring. They were checked only for being non-empty (8 of 8 each); no metric was computed on them.

## D12. On-screen marks left in the images
749 of 781 images carry coloured on-screen marks (device name, measurements, calipers). Calipers placed on a lesion
could act as a shortcut. They are not removed (that would change the images the clinicians annotated); a check of
model errors against caliper presence is possible follow-up work.

## D13. Protocol v1 frozen (11 Dec 2026)
sha256 12d04935... Frozen after the data checks and splits, before any full training or scoring.

## D14. Review tool (11 Dec 2026)
- Proposed by the author: a page where a clinician accepts, corrects or flags each model outline, with an audit
  log and reader-agreement numbers; images never uploaded (pattern of the author's earlier pathology review tools).
- Built (AI): `tool/review.html`, one file, no server, Content-Security-Policy `default-src 'none'` so the page cannot
  make network requests. Decisions: accept, needs edit, reject, uncertain, with a note; reader name required; undo;
  change log with UTC times; sha256 of each image and mask stored with each decision, so a saved review cannot be
  applied to changed files; autosave in the browser; JSON export and resume.
- Not built: drawing corrections inside the page. "Needs edit" marks the case; editing stays in the annotation tool.
- Checked: `tests/browser/check_review_tool.py` in headless Chromium on five training images: decisions and undo
  recorded, reference outline drawn, reader name enforced, zero network requests.
- `eus.agreement`: Dice and HD95 between any two outline sets, binary STAPLE for three or more, and Cohen's kappa
  between two readers' decisions. Unit-tested on synthetic masks; no real second reader exists for this data.

## D15. Full runs, 11 Dec 2026 (one Colab T4 server)
- A100 and L4 were not available and Colab refused a second server, so all runs go through one T4 notebook in order:
  arm C, arm B (USFM 25/50/100%, TinyUSFM 100%), then nnU-Net 100%, 50%, 25%.
- Arm C finished on all 158 test images; arms B finished (TinyUSFM: 23 minutes). No test metric was looked at before
  the nnU-Net runs started.
- MedSAM2_latest.pt sha256 c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060 (Hugging Face, 11 Dec).
- nnU-Net planned batch size 7 for the 25% dataset and 8 for 50% and 100% (its own planner, per dataset); patch
  512 x 768 for all three. nnU-Net used torch.compile on this server.

## D16. Results and what was not run (11 Dec 2026)
- nnunet_f100 was trained in two sessions: the Colab server disconnected after epoch 51, and the run continued from
  nnU-Net's own checkpoint at epoch 50 (`--c`, logic in the notebook). run.json records 123 minutes for the second
  session, which matches 50 epochs at about 150 s.
- nnunet_f50 and nnunet_f25 were not run: each needs about 4 hours on a T4 and the author chose to stop after a second
  disconnect. This is a gap against protocol v1 (question 2 compares USFM and nnU-Net at 25% and 50%). README says
  question 2 is only half answered; nothing is inferred about nnU-Net at those fractions.
- Scored once on Colab (`eus.report`), downloaded, and copied to `results/` unchanged: results.md, summary.csv,
  per_image.csv, label_efficiency.png, failures.png. Model weights and predictions stay outside git.
- The description of failure cases in README comes from looking at `results/failures.png` (author and Claude Code),
  not from a metric. Checked by eye: five of six worst trained-model cases include a second unlabelled dark region.
  A count over all test images was not made, so it is stated for the worst cases only.

## D17. Clean-up before publishing (11 Dec 2026)
- Removed `notebooks/colab_nnunet.ipynb` (the second-server notebook): Colab allowed only one server, so it was never
  used. All runs come from `notebooks/colab_run.ipynb`.
- Added MODEL_CARD.md. Commits use the GitHub no-reply address.

## D18. Remaining nnU-Net runs completed (20 Dec 2026)
- `nnunet_f50` (dataset 502, 138.7 min this session) and `nnunet_f25` (dataset 501, 115.6 min this session) were run
  in `notebooks/colab_run.ipynb` under the same frozen protocol (`protocol_sha256` `12d04935...`, `smoke: false`),
  each producing all 158 test-image predictions.
- Downloaded from Drive, placed next to the six earlier runs outside git, and scored locally with `eus.report`
  across all eight runs. The report files in `results/` were replaced with this eight-run output.
- Question 2 is now tested at both fractions (25% and 50%). Both paired differences have 95% intervals spanning zero
  (`+0.006 [-0.013, +0.023]` and `-0.006 [-0.021, +0.010]`). The earlier failure gallery picked the exact same nine
  images (`nnunet_f100`, `usfm_f100`, `medsam2_box`).
