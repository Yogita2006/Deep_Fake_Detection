# Cached features

Features of the 1,896 images in data/split_manifest.csv, computed by
training/extract_features.py (paths are file names only). With these,
training/train_heads.py, training/curves.py and training/evaluate.py
reproduce the reported results in seconds, without the images or PyTorch.

- b7.npz: pooled 2,560 features and logit of checkpoint final_111 (full image, legacy preprocessing)
- texture.npz: texture features, plus augmented copies (2 per train image, 1 per validation image)
- legacy_test.npz: the 7 legacy logits for each test image
- robust_test.npz: B7 + texture features of the test images re-encoded (JPEG 75; 50% downscale)
