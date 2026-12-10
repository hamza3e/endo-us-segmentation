# Security and data handling

## Data
- Only public, de-identified data (CC0) is used. Images, masks and the Chinese diagnosis text are never committed;
  `data/index.csv` holds ids, sizes and check results only.
- The review tool (`tool/review.html`) runs entirely in the browser: it opens images from a local folder the reader
  picks and writes decisions to a JSON file the reader saves. Nothing is uploaded and there is no server. This is the
  set-up a hospital would need under Dutch privacy rules: images stay on the hospital machine.

## Third-party code and weights
- TinyUSFM and MedSAM2 are cloned at pinned commits; their code runs in the Colab session, not on a hospital machine.
- Weight files are checked by sha256 before use; the dataset zip by md5. PyTorch loads checkpoints with its default
  `weights_only` loader.

## Reporting
Contact the author. No clinical use; see MODEL_CARD.md for intended use.
