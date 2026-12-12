"""End-to-end tests with the real checkpoints (skipped when they are not downloaded).

* Regression reference: the deepfake example from the original README screenshot
  (tests/assets/regression_demo_crop.png). The unchanged legacy pipeline gave
  P(fake) = 0.9412 on it before any change; it must still do so, and the
  enhanced decision must still call it a deepfake.
* A real HTTP round trip through the Flask app with the real models.
* Torch/NumPy parity, when PyTorch and timm are installed.
"""
import io
import os

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT, needs_weights

DEMO = os.path.join(ROOT, 'tests', 'assets', 'regression_demo_crop.png')
LEGACY_REFERENCE_P_FAKE = 0.9412


@pytest.fixture(scope='module')
def detector():
    from deepguard2.enhanced import Detector
    return Detector()


@needs_weights
def test_regression_reference_legacy_unchanged(detector):
    legacy, _ = detector.legacy(Image.open(DEMO))
    assert legacy['is_deepfake'] is True
    assert abs(legacy['probability_fake'] - LEGACY_REFERENCE_P_FAKE) < 5e-4


@needs_weights
def test_regression_reference_enhanced_still_deepfake(detector):
    r = detector.analyse(Image.open(DEMO))
    assert r['is_deepfake'] is True
    assert r['probability_fake'] >= LEGACY_REFERENCE_P_FAKE - 5e-4      # not lowered by the new branches
    assert np.isfinite(r['probability_fake_gan_specialist'])


@needs_weights
def test_http_round_trip_real_models(detector, monkeypatch):
    import app as webapp
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    webapp._detector = detector
    try:
        with webapp.app.test_client() as c:
            r = c.post('/detect', data={'file': (open(DEMO, 'rb'), 'demo.png')}, content_type='multipart/form-data')
        j = r.get_json()
        assert r.status_code == 200 and j['is_deepfake'] is True and j['enhanced']['backend'] in ('numpy', 'torch')
    finally:
        webapp._detector = None


def _torch():
    try:
        import torch, timm  # noqa: F401
        return True
    except Exception:
        return False


@needs_weights
@pytest.mark.skipif(not _torch(), reason='PyTorch/timm not installed')
def test_torch_numpy_parity():
    from deepguard2 import backends
    paths = backends.weight_paths()
    t = backends.TorchBackend(paths[:1])
    assert t.load_report[0]['missing'] == [] and t.load_report[0]['unexpected'] == []
    n = backends.NumpyBackend(paths[:1])
    img = Image.open(DEMO)
    a, b = t.run(img), n.run(img)
    assert abs(a['logits'][0] - b['logits'][0]) < 1e-2
    assert np.allclose(a['feature'], b['feature'], atol=1e-2)
