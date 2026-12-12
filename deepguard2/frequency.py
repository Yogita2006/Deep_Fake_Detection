"""Frequency-domain and noise-residual features (DeepGuard 2.0, branch F).

All features are computed on a fixed-size 256x256 view of the face region so
that images of different sizes are comparable:

* 1-D azimuthally averaged log power spectrum of the grayscale image
  (Durall et al., 2020): GAN up-sampling leaves periodic energy in the high
  frequencies that this curve exposes. 128 values.
* Mean absolute 8x8 block-DCT coefficients (luminance): 63 AC values.
* Noise residual (image minus 3x3 median) statistics per RGB channel:
  standard deviation, mean absolute value, kurtosis. 9 values.
* Cross-channel residual correlation (R-G, R-B, G-B): 3 values.

Total: 203 values. Pure NumPy + OpenCV, no training data inside.
"""
import cv2
import numpy as np

SIZE = 256
N_FEATURES = 128 + 63 + 9 + 3

_y, _x = np.indices((SIZE, SIZE))
_r = np.hypot(_x - SIZE / 2, _y - SIZE / 2).astype(np.int32)
_RADIUS = np.minimum(_r, SIZE // 2 - 1)
_COUNTS = np.bincount(_RADIUS.ravel(), minlength=SIZE // 2)


def _to_rgb256(img_rgb):
    a = np.asarray(img_rgb)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    a = a[..., :3]
    if a.shape[0] != SIZE or a.shape[1] != SIZE:
        interp = cv2.INTER_AREA if min(a.shape[:2]) > SIZE else cv2.INTER_LINEAR
        a = cv2.resize(a, (SIZE, SIZE), interpolation=interp)
    return a.astype(np.uint8)


def azimuthal_spectrum(gray):
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    p = np.log1p(np.abs(f) ** 2)
    prof = np.bincount(_RADIUS.ravel(), weights=p.ravel(), minlength=SIZE // 2) / np.maximum(_COUNTS, 1)
    prof = prof[: SIZE // 2]
    return (prof - prof.mean()) / (prof.std() + 1e-8)


def block_dct(gray):
    g = gray.astype(np.float32) - 128.0
    blocks = g.reshape(SIZE // 8, 8, SIZE // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    coeffs = np.stack([cv2.dct(b) for b in blocks])
    m = np.abs(coeffs).mean(axis=0).ravel()[1:]
    return np.log1p(m)


def residual_stats(rgb):
    res = rgb.astype(np.float32) - cv2.medianBlur(rgb, 3).astype(np.float32)
    out = []
    for c in range(3):
        r = res[..., c].ravel()
        sd = r.std() + 1e-8
        kurt = ((r - r.mean()) ** 4).mean() / sd ** 4
        out += [np.log(sd), np.log(np.abs(r).mean() + 1e-8), np.log(max(kurt, 1e-6))]  # guard: flat images
    flat = res.reshape(-1, 3)
    with np.errstate(invalid='ignore', divide='ignore'):
        cc = np.corrcoef(flat.T)
    out += [cc[0, 1], cc[0, 2], cc[1, 2]]
    return np.nan_to_num(np.array(out))


def features(img_rgb):
    """img_rgb: HxWx3 uint8 RGB array or PIL image of the face region."""
    rgb = _to_rgb256(img_rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f = np.concatenate([azimuthal_spectrum(gray), block_dct(gray), residual_stats(rgb)])
    f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    assert f.shape == (N_FEATURES,)
    return f
