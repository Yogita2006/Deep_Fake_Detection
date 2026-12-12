# DeepGuard 2.0: baseline and enhanced evaluation

## Baseline (original DeepGuard, unchanged)

1. **Earlier check (before this rebuild).** On a random sample of 200 real and
   200 fake images from the same ZIPs, the 7-model ensemble reached 50.0%
   accuracy and ROC-AUC 0.46. It found 1 of 200 fakes, and its mean confidence
   was 97.7% on correct answers and 98.3% on wrong ones.
2. **Same evaluation as 2.0** (held-out test split, 285 images): 50.2%
   accuracy, ROC-AUC 0.483. It predicted "real" for every image (0 of 142 fakes
   found). Its ECE is 0.479, which means the confidence values carry almost no
   information.
3. **Diagnosis.**
   - The checkpoints load correctly: 1,202 keys, head `fc` is (1, 2560).
   - The NumPy port matches batch-norm statistics, and the regression example
     reproduces 0.9412.
   - The class mapping is correct (fake = 1): a known face-swap example scores
     0.94.
   - Preprocessing matches the original training: 380 × 380, ImageNet mean/std.
   - The cause is a **domain mismatch**. The checkpoints learned DFDC face-swap
     artefacts, while the test fakes are fully generated StyleGAN faces.
   - It is not inverted labels: the AUC is about 0.48, close to chance, not
     close to 0. It is not broken loading either: the same weights reproduce
     the original demo output.

## Enhanced (DeepGuard 2.0)

These are test-split numbers. Every value is in `evaluation.json`.

| | Legacy | DeepGuard 2.0 |
|---|---|---|
| Accuracy | 50.2% | **91.6%** (95% CI 88.2–94.8) |
| Balanced accuracy | 50.0% | 91.6% |
| Precision / recall (fake) | – / 0.0% | 91.5% / 91.5% |
| Specificity | 100% | 91.6% |
| F1 (fake / real) | 0.0 / 0.67 | 0.916 / 0.916 |
| ROC-AUC / PR-AUC | 0.483 / 0.495 | 0.963 / 0.955 |
| FPR / FNR | 0% / 100% | 8.4% / 8.5% |
| Brier / ECE / log loss | 0.480 / 0.479 / 2.100 | 0.069 / 0.028 / 0.246 |
| Mean confidence when right / wrong | 98.1% / 98.1% | 90.6% / 74.7% |

Two notes on the confidence row:

- The enhanced model is clearly less confident when it is wrong (74.7%) than
  when it is right (90.6%). The legacy model was 98.1% confident either way.
  This gap is what calibration is for.
- The 90.6% here is a coincidence with the resume figure. They measure
  different things: this one is an average over 261 correctly classified test
  images, and the resume figure was the confidence on one image.

**Robustness** (GAN-face specialist only):

| Condition | Accuracy |
|---|---|
| Clean | 91.6% |
| JPEG quality 75 | 81.1% |
| Downscaled to 50% and back | 67.7% |

**Latency** (NumPy backend, one CPU core): about 11 s per image in legacy mode
and about 12 s in enhanced mode. Peak memory is about 2.2 GB.

## Plots

| File | Contents |
|---|---|
| confusion_matrices.png | Confusion matrices, legacy vs 2.0 |
| roc_curves.png | ROC curves |
| pr_curves.png | Precision-recall curves |
| reliability_diagram.png | Calibration (reliability diagram) |
| score_histograms.png | Score distributions by true class |
| regularisation_paths.png | Train vs validation as regularisation changes |
| learning_curves.png | Train vs validation by training-set size |
| training_curves.png | Both of the above in one figure |
