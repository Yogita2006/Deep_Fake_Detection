import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepguard2 import backends  # noqa: E402


def weights_present():
    try:
        backends.weight_paths()
        return True
    except backends.MissingWeights:
        return False


needs_weights = pytest.mark.skipif(not weights_present(), reason='checkpoints not downloaded (run setup)')
needs_features = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, 'features', 'split.csv')),
                                    reason='cached features not present (training/extract_features.py)')


class StubBackend:
    """Fast stand-in for the 7 B7 models: deterministic logits and a 2,560-value feature."""
    name = 'stub'

    def __init__(self, logit=-3.0):
        self.logit = logit
        self.calls = 0

    def run(self, img, n_models=None):
        self.calls += 1
        a = np.asarray(img.convert('RGB').resize((32, 32)), dtype=np.float32)
        rng = np.random.default_rng(int(a.sum()) % (2 ** 32))
        feat = rng.normal(0.0, 0.3, 2560).astype(np.float32)
        n = n_models or 7
        return {'logits': [self.logit + 0.01 * i for i in range(n)], 'feature': feat}


@pytest.fixture
def stub_detector():
    from deepguard2.enhanced import Detector
    return Detector(backend=StubBackend())


def png_bytes(size=(256, 256), seed=0):
    rng = np.random.default_rng(seed)
    a = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, 'PNG')
    return buf.getvalue()


def jpeg_bytes(size=(256, 256), seed=0, quality=90):
    rng = np.random.default_rng(seed)
    a = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, 'JPEG', quality=quality)
    return buf.getvalue()


def write_video(path, n_frames, size=(160, 120), fps=30):
    import cv2
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), fps, size)
    assert w.isOpened(), 'cannot write test video'
    rng = np.random.default_rng(1)
    for _ in range(n_frames):
        w.write((rng.random((size[1], size[0], 3)) * 255).astype(np.uint8))
    w.release()
    return path
