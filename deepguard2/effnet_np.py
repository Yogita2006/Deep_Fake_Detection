"""NumPy re-implementation of the DeepGuard inference path (no torch needed).

Mirrors the repo exactly:
  deepfake_model.DeepFakeClassifier: timm tf_efficientnet_b7_ns encoder
    -> forward_features -> AdaptiveAvgPool -> Dropout(eval: no-op) -> Linear(2560, 1)
  EnsembleModel: mean of the 7 logits, then app.py applies sigmoid.
  app.py preprocessing: PIL RGB -> Resize((380, 380)) -> ToTensor -> ImageNet Normalize.
"""
import math
import re
import numpy as np
from PIL import Image

from . import ckpt as torchload

BN_EPS = 1e-3            # timm uses TF BN eps for tf_* EfficientNets
STAGE_STRIDES = [1, 2, 2, 2, 1, 2, 1]


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def tf_same_pads(size, k, s):
    out = math.ceil(size / s)
    total = max((out - 1) * s + k - size, 0)
    return total // 2, total - total // 2, out


def pad_same(x, k, s):
    _, h, w = x.shape
    t, b, ho = tf_same_pads(h, k, s)
    l, r, wo = tf_same_pads(w, k, s)
    return np.pad(x, ((0, 0), (t, b), (l, r))), ho, wo


def conv_full(x, w, s):            # stem: dense k x k conv, TF-same padding
    cout, cin, k, _ = w.shape
    xp, ho, wo = pad_same(x, k, s)
    cols = np.empty((cin * k * k, ho * wo), dtype=np.float32)
    i = 0
    for c in range(cin):
        for dy in range(k):
            for dx in range(k):
                cols[i] = xp[c, dy:dy + s * (ho - 1) + 1:s, dx:dx + s * (wo - 1) + 1:s].reshape(-1)
                i += 1
    return (w.reshape(cout, -1) @ cols).reshape(cout, ho, wo)


def conv_dw(x, w, s):              # depthwise k x k conv, TF-same padding
    c, _, k, _ = w.shape
    xp, ho, wo = pad_same(x, k, s)
    out = np.zeros((c, ho, wo), dtype=np.float32)
    for dy in range(k):
        for dx in range(k):
            out += w[:, 0, dy, dx][:, None, None] * \
                xp[:, dy:dy + s * (ho - 1) + 1:s, dx:dx + s * (wo - 1) + 1:s]
    return out


def conv_pw(x, w, b=None):         # 1x1 conv
    cout, cin = w.shape[:2]
    _, h, wd = x.shape
    y = (w.reshape(cout, cin) @ x.reshape(cin, -1)).reshape(cout, h, wd)
    if b is not None:
        y += b[:, None, None]
    return y


class BNStats:
    """Optional diagnostics: how 'normalised' activations are entering each BN."""
    def __init__(self):
        self.rows = []


def bn(x, p, name, stats=None):
    mean, var = p[name + '.running_mean'], p[name + '.running_var']
    z = (x - mean[:, None, None]) / np.sqrt(var[:, None, None] + BN_EPS)
    if stats is not None:
        stats.rows.append((name, float(z.mean()), float(z.std())))
    return z * p[name + '.weight'][:, None, None] + p[name + '.bias'][:, None, None]


def se(x, p, pre):
    s = x.mean(axis=(1, 2))
    r = silu(p[pre + '.conv_reduce.weight'][:, :, 0, 0] @ s + p[pre + '.conv_reduce.bias'])
    e = sigmoid(p[pre + '.conv_expand.weight'][:, :, 0, 0] @ r + p[pre + '.conv_expand.bias'])
    return x * e[:, None, None]


class DeepFakeClassifierNP:
    def __init__(self, path):
        ck = torchload.load(path)
        sd = ck.get('state_dict', ck)
        self.p = {k.replace('module.', ''): v.astype(np.float32) if v.dtype != np.int64 else v
                  for k, v in sd.items()}
        idx = sorted({tuple(map(int, m.groups())) for k in self.p
                      for m in [re.match(r'encoder\.blocks\.(\d+)\.(\d+)\.', k)] if m})
        self.blocks = idx

    def features(self, x, stats=None):
        p = self.p
        x = silu(bn(conv_full(x, p['encoder.conv_stem.weight'], 2), p, 'encoder.bn1', stats))
        for (i, j) in self.blocks:
            pre = f'encoder.blocks.{i}.{j}'
            s = STAGE_STRIDES[i] if j == 0 else 1
            inp = x
            if pre + '.conv_pwl.weight' in p:          # InvertedResidual
                x = silu(bn(conv_pw(x, p[pre + '.conv_pw.weight']), p, pre + '.bn1', stats))
                x = silu(bn(conv_dw(x, p[pre + '.conv_dw.weight'], s), p, pre + '.bn2', stats))
                x = se(x, p, pre + '.se')
                x = bn(conv_pw(x, p[pre + '.conv_pwl.weight']), p, pre + '.bn3', stats)
            else:                                       # DepthwiseSeparable
                x = silu(bn(conv_dw(x, p[pre + '.conv_dw.weight'], s), p, pre + '.bn1', stats))
                x = se(x, p, pre + '.se')
                x = bn(conv_pw(x, p[pre + '.conv_pw.weight']), p, pre + '.bn2', stats)
            if s == 1 and inp.shape[0] == x.shape[0]:
                x = x + inp
        x = silu(bn(conv_pw(x, p['encoder.conv_head.weight']), p, 'encoder.bn2', stats))
        return x

    def logit(self, x, stats=None):
        f = self.features(x, stats).mean(axis=(1, 2))
        return float(self.p['fc.weight'][0] @ f + self.p['fc.bias'][0])


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path_or_img):
    """Same as app.py: PIL RGB -> Resize((380,380)) -> ToTensor -> Normalize."""
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = img.convert('RGB').resize((380, 380), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1).copy()
