# DeepGuard 2.0

DeepGuard 2.0 is an enhanced deepfake detector built around the original
DeepGuard project. The original project is kept unchanged in `legacy/`, and
its pipeline can still be selected as **Legacy mode** in the app.

![architecture](docs/architecture.png)

## Results on the held-out test split

The test split has 285 still images: 143 real photos and 142 StyleGAN-generated
faces. These images were never used for training, model selection,
calibration or choosing the threshold. Same images for every row.

| Model | Accuracy (95% CI) | Balanced acc. | ROC-AUC | Recall fake | Specificity | ECE |
|---|---|---|---|---|---|---|
| Legacy DeepGuard (unchanged) | 50.2% (43.9–56.1) | 50.0% | 0.483 | 0.0% | 100% | 0.479 |
| Embedding branch alone | 83.9% (79.6–87.9) | 83.9% | 0.911 | 87.3% | 80.4% | 0.047 |
| Texture branch alone | 83.5% (78.9–87.9) | 83.5% | 0.910 | 81.7% | 85.3% | 0.039 |
| **DeepGuard 2.0** | **91.6% (88.2–94.8)** | **91.6%** | **0.963** | **91.5%** | **91.6%** | **0.028** |

How to read the table:

- The 95% intervals come from a group bootstrap over 2,000 resamples.
- ECE is the expected calibration error: how far the stated confidence is from
  how often the model is actually right. Lower is better.
- Precision for fakes is 91.5%. The Brier score is 0.069 and PR-AUC is 0.955.
- The final model got 12 real images wrong (false fakes) and 12 fakes wrong
  (missed fakes).
- McNemar test, legacy vs 2.0: 130 images go from wrong to right and 12 go
  from right to wrong (p < 1e-25).

The legacy ensemble calls every test image "real", including all 142 fakes,
and its average confidence is 98.1% whether it is right or wrong. Its seven
checkpoints were trained on DFDC face-swap videos, and nothing in that training
taught them what fully GAN-generated faces look like.

**Robustness.** The new GAN-face part was also tested on re-encoded copies of
the same test images:

| Test images | Accuracy | ROC-AUC |
|---|---|---|
| Clean | 91.6% | 0.963 |
| JPEG quality 75 | 81.1% | 0.892 |
| Downscaled to 50% and back | 67.7% | 0.789 |

The detector is sensitive to re-encoding and resizing. See *Limitations*.

All numbers, plots and per-image predictions are in `reports/`. The app
serves them at `/evaluation`.

## What was built

| Part | What it does | Kept from the original? |
|---|---|---|
| Legacy ensemble | 7 × EfficientNet-B7 DFDC checkpoints. Full image resized to 380 × 380, ImageNet normalisation, mean of the 7 logits, sigmoid, threshold 0.5. | Unchanged |
| Face-aware branch | Finds faces with the ResNet-10 SSD files that already ship in `legacy/models` (the original never used them), or falls back to Haar. Crops the largest face with some surrounding context. Handles several faces and reports image quality. | New |
| Embedding branch | Takes the 2,560 pooled features from checkpoint `final_111`, frozen, and feeds them to a logistic regression. | New |
| Texture branch | 3,017 hand-made features feeding a logistic regression: residual co-occurrence statistics (as used in steganalysis), chroma spectra, an FFT azimuthal spectrum, block-DCT, and noise statistics. | New |
| Fusion | A logistic regression over the two branch logits, trained on out-of-fold predictions, then Platt calibration on the validation split. This is the "GAN-face specialist". | New |
| Decision | Calls an image fake if the GAN-face specialist **or** the legacy ensemble says P > 0.5. The reported P is the larger of the two, and `decided_by` names which one decided. | New |

**Why "or"?** The new branches only know GAN faces, and the legacy ensemble
only knows face swaps, so each one catches what the other misses. On the train
and validation splits, the legacy ensemble wrongly called 6 of 661 and 1 of 144
real images fake. So keeping it costs very little on this data, and it keeps
face-swap detection working. The regression example below shows the effect.

**Regression reference.** `tests/assets/regression_demo_crop.png` is the
deepfake example from the original README screenshot (the original `1.jpg` was
not available):

- The unchanged legacy pipeline gives P(fake) = **0.9412** for it, the same as
  before any change.
- DeepGuard 2.0 still calls it a deepfake at 0.9412, decided by the legacy
  ensemble.
- The GAN-face specialist alone says 0.0001 for this image. That is the reason
  the legacy ensemble stays in the decision.

The original "90.6%" was the confidence on one image. It was never an accuracy
figure.

## Quick start

Linux / macOS:
```
./setup.sh            # add --torch for the much faster PyTorch backend
./run.sh              # http://127.0.0.1:5000
```
Windows (PowerShell):
```
.\setup.ps1           # add -Torch for the PyTorch backend
.\run.ps1
```

The setup script does the following:

1. Creates `.venv` and installs the requirements.
2. Copies `.env.example` to `.env`.
3. Downloads the 7 checkpoints (about 267 MB each) and checks each one against
   `weights/SHA256SUMS`.
4. Runs `python -m deepguard2.check`.

To get Gemini reports, put `GEMINI_API_KEY` in `.env`. Without a key the app
still works and writes the report itself.

**Backends.** With `torch` and `timm` installed, the app uses the original
PyTorch model class. Without them it uses a NumPy re-implementation of the same
network.

- NumPy backend on one CPU core: about 11 s per image for legacy mode and
  about 12 s for enhanced mode. Peak memory is about 2.2 GB.
- PyTorch backend: much faster. It also loads the weights with
  `strict=True`, so missing or unexpected keys raise an error.

## API

`POST /detect` takes the form fields `file` and `mode` (`enhanced`, the
default, or `legacy`).

- The response keeps every field of the original response: `is_deepfake`,
  `confidence`, `report`, `scores`, `donut_chart`, `bar_chart`, `radar_chart`,
  `is_video`, `traced_image`, `face_heatmap`, `landmark_heatmap`,
  `attention_heatmap`.
- It adds `mode`, `enhanced` (all branch scores, `decided_by`, warnings, face
  info, timing), `scores_source`, `heatmap_note` and `processing_seconds`.

Other endpoints:

- `POST /api/v2/detect`: always enhanced mode.
- `GET /api/health`: status check.
- `GET /evaluation`: the evaluation dashboard.

Error codes:

| Code | Meaning |
|---|---|
| 400 | Bad request |
| 413 | Upload too large |
| 422 | Unreadable image or video |
| 503 | Checkpoints missing |

**Key indicators.** In enhanced mode the radar and bar charts show measured
branch probabilities. In legacy mode they show the original behaviour: numbers
parsed from the Gemini text, or random numbers when nothing can be parsed. In
that case `scores_source` is `random_fallback` and the UI says so.

**Heatmaps.** The OpenCV heatmaps are preserved and labelled as
image-processing visualisations. They are not model attribution, and Grad-CAM
was not added.

## Bugs found in the original, and what 2.0 does

The original files stay unchanged in `legacy/`.

| Original behaviour | Effect | 2.0 |
|---|---|---|
| `avg_prediction = total / (frame_count // 30)` | `ZeroDivisionError` on videos shorter than 30 frames. | Legacy mode returns a clear 422 for these videos. Enhanced mode samples about 1 frame per second (at least 3). |
| `extract_scores` misses `**Image Quality:** 0.65` | The radar chart falls back to `random.uniform` numbers. | A corrected parser exists. Enhanced mode shows only measured values. Legacy mode labels random scores. |
| Gemini call not guarded | A Gemini error returns HTTP 500 with no classification. | The classification is always returned, and the report falls back to text written by the app. |
| `gemini-pro` hard-coded | This is an old model name and may be rejected. | The model is configurable with `GEMINI_MODEL`, and the app uses the current `google-genai` SDK. |
| `torch.load(path)` | The checkpoints contain a NumPy scalar (`bce_best`). PyTorch ≥ 2.6 defaults to `weights_only=True` and refuses that object. | A safe allow-list reader (`deepguard2/ckpt.py`) loads them without running code, followed by `strict=True` loading. |
| `load_state_dict(strict=False)` | A key mismatch would silently leave random weights. | `strict=True`, with a parity test against the NumPy port. |
| `.gif` accepted, decoded with `cv2.imdecode` | OpenCV cannot decode GIF, so the request crashes. | Images are decoded with PIL. |
| Haar XML from `cv2.data` | Missing in some OpenCV builds, which crashes face tracing. | Uses ResNet-10 SSD, then Haar, then none, with a warning. Requirements pin `opencv-python<5`. |
| Temp video not deleted on error | Leaks files. | Deleted in a `finally` block. |
| Gemini text inserted as HTML | Possible XSS. | The UI escapes the report text. |
| Donut chart figure never closed | Memory grows with every request. | Every figure is closed. |
| Landing script calls `hamburger.addEventListener` on a missing element | A TypeError stops the script, so the FAQ toggles never worked. | Null-guarded. |
| Choosing the same file twice in the upload input | No change event fires, so the upload is silently ignored. | The input is reset after each upload, and switching mode re-analyses the current file. |

## Reproducing training and evaluation

The cached features are shipped in `features/`, so this takes seconds:
```
python training/train_heads.py      # heads on train, fusion out-of-fold, Platt on validation
python training/curves.py           # regularisation paths and learning curves (train/val only)
python training/evaluate.py         # test split, once; writes reports/
```

From the raw ZIPs (slow on CPU: about 1–2 hours of B7 feature extraction without PyTorch):
```
python training/prepare_data.py --real real.zip --fake fake.zip   # rebuilds the exact split by MD5
python training/extract_features.py
```
`--fresh` builds a new random split instead, which gives different numbers from
the ones above.

## Data handling

- **Sources.** `real.zip` contains 7,906 real photos. `fake.zip` contains 948
  generated faces. `fake.zip` also contains a nested `real/` folder of 1,018
  images, which are byte-identical copies of images in `real.zip`; these are
  excluded as fakes.
- **Audit.** All files were readable, and there were no exact duplicates.
  Every image is a 256 × 256 RGB JPEG saved at quality 95 (identical
  quantisation tables) with identical chroma subsampling in both classes, so
  there is no format or compression shortcut. The file names do differ by
  class (fakes have 10 random characters, reals have 5 digits), but no model
  sees the names.
- **Selection.** All 948 fakes plus 948 randomly chosen reals, seed 42.
- **Near-duplicates.** Perceptual-hash (pHash) distance ≤ 8 links images into
  groups (44 links). Each group stays inside one split.
- **Split.** Stratified, group-aware: 1,325 train / 286 validation / 285 test.
  The manifest is in `data/split_manifest.csv`, and the tests verify that no
  exact or near-duplicate crosses splits.
- **Augmentation.** Training copies only. Validation copies were used only to
  choose between options.
- **Experiment log.** Every experiment and every decision is in
  `reports/experiment_log.jsonl`. The rules for choosing were written down
  before the results they decided on.

## Experiments (summary)

Grouped 5-fold cross-validation (CV) was run on the train split, and the
validation split was used for the final choices.

| Experiment | Result | Kept? |
|---|---|---|
| Legacy head on this data | 50% (validation) | Kept as the legacy branch only |
| FFT / DCT / noise features + LR | 56–71% (CV) | Only inside the texture branch |
| Gradient boosting, RBF-SVM on frequency features | 63–65% (CV) | No |
| Residual co-occurrence + LR (several variants) | 65–80% (CV) | Yes (texture branch) |
| Co-occurrence + opponent planes + chroma + frequency | 87% (CV), 87.1% on clean validation, **53% on re-encoded validation** | Changed: trained with augmentation |
| The same, trained with augmented copies | 81.8% clean / 65.7% re-encoded (validation) | Yes |
| Frozen B7 features + LR (C 0.001–0.1, with or without L2 normalisation) | 82–85% (CV), 86–87% (validation) | Yes, C = 0.01 |
| Fusion: mean of logits vs LR stacking vs adding the legacy logit | 89.5–93% (validation); the legacy logit adds nothing on this data | LR stacking of embedding + texture |
| Platt calibration | Validation log loss 0.2619 → 0.2611 (already nearly calibrated) | Yes |

Train vs validation gap: train fit is 97.5% (embedding) and 96.2% (texture),
against 87.1% and 81.8% on validation. That is a real generalisation gap, and
it is controlled by L2 regularisation chosen by CV (see
`reports/regularisation_paths.png`). The learning curves are still rising at
1,325 images, so more training data would very likely help.

## Limitations

- **One kind of fake.** The evaluation uses still 256 × 256 faces: real
  photos against StyleGAN-generated faces. The 91.6% says nothing about
  face-swap videos, other generators (diffusion models, newer GANs), or images
  from the wild.
- **Re-encoding hurts.** Accuracy falls to 81% after JPEG-75 re-encoding and
  to 68% after downscaling. The app warns when the JPEG quality or the size
  differs from the training data.
- **Video is not measured.** Video-level accuracy was not evaluated, because
  no labelled video dataset was available. The app says so in every video
  response.
- **No fine-tuning.** B7 was not fine-tuned and no new CNN was trained,
  because the build machine had no GPU and no PyTorch. The new branches are
  linear heads on frozen features and hand-made features.
- **Face detection was not exercised.** The build machine's OpenCV 5 has
  neither the Caffe importer nor the Haar cascade. The dataset images are
  already face-aligned, so the evaluation used whole images. The face-crop
  code path is unit-tested with stubs and runs with `opencv-python` 4.x.
- **The PyTorch backend did not run during the build.** It mirrors the
  original model class, and `tests/test_e2e_real_models.py::test_torch_numpy_parity`
  checks it against the NumPy port when torch is installed.
- **Small test split.** 285 images gives a ±3 point confidence interval.

## Tests

```
python -m pytest -q tests
```

There are 48 tests:

- unit tests
- API integration tests
- data-integrity and leakage checks
- end-to-end tests with the real checkpoints, including the regression
  reference
- a browser test of the UI in both modes and of the dashboard (Playwright)

Tests are skipped when what they need is missing: the end-to-end tests without
the checkpoints, the torch-parity test without PyTorch, and the browser test
without Playwright and Chrome.

On the build machine, 47 passed and 1 was skipped: torch parity, because
PyTorch was not installed. The automatic download in `download_weights.py`
could not be tested there either (no internet); only its checksum
verification of the existing files ran.

## Running the original app unchanged

`legacy/` is the original repository (without the checkpoints and without the
unused 100 MB dlib landmark file):

```
cd legacy
mkdir weights
# copy the 7 checkpoints into it
pip install -r requirements.txt
python app.py
```

On current libraries the original may fail at three points: checkpoint
loading on PyTorch ≥ 2.6, the `gemini-pro` model name, and the Haar file in
some OpenCV builds. See the bug table above. DeepGuard 2.0's Legacy mode runs
the same maths without these failure points.

## Layout

```
app.py                 DeepGuard 2.0 Flask app (legacy + enhanced modes)
deepguard2/            backends, safe checkpoint reader, NumPy B7, face, texture, heads,
                       enhanced detector, video, report, visuals, check, download_weights
heads/                 trained heads (npz + json, no pickle) and training_report.json
training/              prepare_data, extract_features, train_heads, curves, evaluate, config.json
features/              cached features (reproduce training/evaluation without images)
data/split_manifest.csv
reports/               REPORT.md, evaluation.json, test_predictions.csv, plots, experiment_log.jsonl
docs/                  architecture.png (+ script), FLOWCHARTS.md
legacy/                the original project, unchanged (weights not included)
tests/
```
