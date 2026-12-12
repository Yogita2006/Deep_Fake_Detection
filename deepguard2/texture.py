"""Texture branch features (DeepGuard 2.0, branch T).

Residual co-occurrence statistics, in the style of steganalysis "SPAM" /
rich-model features, which are known to separate GAN-generated images from
camera images (Nataraj et al., 2019; Mo et al., 2018):

* First-order horizontal and vertical pixel differences of R, G and B,
  truncated to [-3, 3]; joint histogram of 3 consecutive differences
  (7^3 = 343 bins) per channel and direction: 2,058 values.
* The same on the opponent planes R-G and B-G, truncated to [-2, 2]
  (5^3 = 125 bins): 500 values.
* Azimuthal power spectra of the Cr and Cb chroma planes: 256 values.
* The 203 frequency features of deepguard2.frequency.

Histograms are square-rooted (Hellinger mapping) before use. 3,017 values.
The image is first brought to 256 x 256, the resolution the branch was
trained on.
"""
import cv2
import numpy as np

from . import frequency as F

N_FEATURES = 6 * 343 + 4 * 125 + 256 + F.N_FEATURES


def _hist3(r, T):
    k = 2 * T + 1
    r = r + T
    idx = (r[:, :-2] * k + r[:, 1:-1]) * k + r[:, 2:]
    h = np.bincount(idx.ravel(), minlength=k ** 3).astype(np.float64)
    return h / max(h.sum(), 1.0)


def _cooc(plane, T):
    out = []
    for d in (np.diff(plane, axis=1), np.diff(plane, axis=0).T):
        out.append(_hist3(np.clip(d, -T, T), T))
    return out


def features(img_rgb):
    """img_rgb: HxWx3 uint8 RGB array or PIL image (face region)."""
    rgb = F._to_rgb256(img_rgb)
    a = rgb.astype(np.int32)
    parts = []
    for c in range(3):
        parts += _cooc(a[..., c], 3)
    for plane in (a[..., 0] - a[..., 1], a[..., 2] - a[..., 1]):
        parts += _cooc(plane, 2)
    hist = np.sqrt(np.concatenate(parts))
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    chroma = np.concatenate([F.azimuthal_spectrum(ycc[..., 1]), F.azimuthal_spectrum(ycc[..., 2])])
    f = np.concatenate([hist, chroma, F.features(rgb)]).astype(np.float32)
    assert f.shape == (N_FEATURES,)
    return f
