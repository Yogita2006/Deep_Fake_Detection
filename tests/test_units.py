"""Unit tests: loader safety, preprocessing, features, heads, decision rule, reports, video helpers."""
import io
import json
import os
import pickle
import random

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT, write_video, needs_weights
from deepguard2 import backends, ckpt, frequency, heads, report, texture, video
from deepguard2.enhanced import jpeg_quality_estimate, load_image, InvalidImage


# ---------------------------------------------------------------- checkpoint loader
def _legacy_file(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(0x1950a86a20f9469cfc6c, f, protocol=2)
        pickle.dump(1001, f, protocol=2)
        pickle.dump({}, f, protocol=2)
        pickle.dump(obj, f, protocol=2)
        pickle.dump([], f, protocol=2)


class Evil:
    def __reduce__(self):
        return (os.system, ('echo pwned',))


def test_loader_rejects_code_execution(tmp_path):
    p = str(tmp_path / 'evil.pth')
    _legacy_file({'x': Evil()}, p)
    with pytest.raises(pickle.UnpicklingError):
        ckpt.load(p)


@needs_weights
def test_checkpoint_keys_and_head():
    sd = ckpt.load(backends.weight_paths()[0])['state_dict']
    keys = [k.replace('module.', '', 1) for k in sd]
    assert len(keys) == 1202
    assert sd['module.fc.weight'].shape == (1, 2560)
    assert all(k.startswith('encoder.') or k.startswith('fc.') for k in keys)


def test_missing_weights_message(tmp_path):
    with pytest.raises(backends.MissingWeights) as e:
        backends.weight_paths(str(tmp_path))
    assert 'final_111' in str(e.value)


# ---------------------------------------------------------------- preprocessing
def test_preprocess_matches_original_transform():
    img = Image.fromarray(np.full((50, 70, 3), 128, np.uint8))
    x = backends.preprocess(img)
    assert x.shape == (3, 380, 380) and x.dtype == np.float32
    expect = (128 / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    assert np.allclose(x[:, 10, 10], expect, atol=1e-5)


def test_legacy_decision_rule():
    is_fake, conf, p = backends.legacy_decision([2.0, 0.0])      # mean 1.0
    assert is_fake and abs(p - 1 / (1 + np.exp(-1))) < 1e-9 and conf == p
    is_fake, conf, p = backends.legacy_decision([-1.0, -1.0])
    assert not is_fake and abs(conf - (1 - p)) < 1e-12
    assert backends.legacy_decision([0.0])[0] is False          # exactly 0.5 is "real", as in the original (> 0.5)


# ---------------------------------------------------------------- features
@pytest.mark.parametrize('shape', [(256, 256, 3), (100, 80, 3), (600, 400, 3)])
def test_texture_and_frequency_shapes(shape):
    a = (np.random.default_rng(0).random(shape) * 255).astype(np.uint8)
    f = texture.features(a)
    assert f.shape == (texture.N_FEATURES,) and np.isfinite(f).all()
    assert frequency.features(a).shape == (frequency.N_FEATURES,)


def test_flat_image_features_are_finite():
    for v in (0, 255):
        assert np.isfinite(texture.features(np.full((64, 64, 3), v, np.uint8))).all()


def test_texture_deterministic_and_grayscale():
    a = (np.random.default_rng(3).random((256, 256)) * 255).astype(np.uint8)
    assert np.array_equal(texture.features(a), texture.features(a.copy()))


def test_jpeg_quality_estimate():
    im = Image.fromarray((np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8))
    for q in (50, 75, 95):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=q); b.seek(0)
        assert abs(jpeg_quality_estimate(Image.open(b)) - q) <= 1
    assert jpeg_quality_estimate(im) is None


def test_invalid_image_rejected():
    with pytest.raises(InvalidImage):
        load_image(b'not an image at all')
    with pytest.raises(InvalidImage):
        load_image(b'\x89PNG\r\n\x1a\n' + b'\x00' * 40)   # truncated / corrupted PNG


# ---------------------------------------------------------------- heads
def test_head_bundle_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    h = {'a': heads.LinearHead(rng.normal(size=4), np.ones(4), rng.normal(size=4), 0.1)}
    fusion = heads.LinearHead([0.0], [1.0], [2.0], -0.5)
    b = heads.HeadBundle(h, fusion, {'a': 1.2, 'b': 0.1}, {'fusion_inputs': ['a'], 'threshold': 0.5})
    b.save(str(tmp_path))
    r = heads.HeadBundle.load(str(tmp_path))
    x = rng.normal(size=4)
    assert abs(b.fused_probability({'a': x})[0] - r.fused_probability({'a': x})[0]) < 1e-12
    assert not (tmp_path / 'heads.npz').read_bytes().startswith(b'\x80')   # npz (zip), not a pickle


def test_shipped_heads_config():
    cfg = json.load(open(os.path.join(ROOT, 'heads', 'heads.json')))
    assert cfg['fusion_inputs'] == ['embedding', 'texture']
    b = heads.HeadBundle.load(os.path.join(ROOT, 'heads'))
    assert b.heads['embedding'].coef.shape == (2560,)
    assert b.heads['texture'].coef.shape == (texture.N_FEATURES,)


# ---------------------------------------------------------------- reports
BOLD = "Key Indicators\n- **Image Quality:** 0.65\n- **Facial Inconsistencies:** 87%\n- Background Anomalies: 0.78\n"


def test_legacy_parser_bug_is_preserved_and_fixed_parser_works():
    assert 'Image Quality' not in report.legacy_extract_scores(BOLD)        # the original bug
    s = report.extract_scores(BOLD)
    assert s == {'Image Quality': 0.65, 'Facial Inconsistencies': 0.87, 'Background Anomalies': 0.78}


def test_legacy_report_without_gemini_is_labelled_random(monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    text, scores, source = report.legacy_report(True, 0.9, rng=random.Random(0))
    assert source == 'random_fallback' and 'unavailable' in text and len(scores) == 4


def test_gemini_failure_falls_back(monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'x')
    monkeypatch.setattr(report, 'call_gemini', lambda *a, **k: (None, 'Gemini request failed: Timeout'))
    res = {'label': 'Real', 'probability_fake': 0.2, 'threshold': 0.5, 'measurements': {'m': 0.2}, 'warnings': []}
    text, source = report.enhanced_report(res)
    assert source == 'fallback' and 'Timeout' in text and '20.0%' in text


def test_enhanced_prompt_forbids_visual_claims():
    res = {'label': 'Real', 'probability_fake': 0.2, 'threshold': 0.5, 'measurements': {'m': 0.2}, 'warnings': []}
    assert 'NOT seen the image' in report.enhanced_prompt(res)


# ---------------------------------------------------------------- video
def test_short_video_legacy_has_no_frames_but_adaptive_works(tmp_path):
    p = write_video(str(tmp_path / 'short.avi'), 12)
    assert list(video.legacy_frames(p)) == []
    fr = video.adaptive_frames(p)
    assert 3 <= len(fr) <= 12 and fr[0][2].ndim == 3


def test_legacy_sampling_every_30th(tmp_path):
    p = write_video(str(tmp_path / 'v.avi'), 95)
    assert [i for i, _ in video.legacy_frames(p)] == [30, 60, 90]


def test_corrupted_video(tmp_path):
    p = tmp_path / 'bad.mp4'
    p.write_bytes(b'\x00\x01garbage' * 100)
    with pytest.raises(video.VideoError):
        video.adaptive_frames(str(p))


def test_aggregate():
    a = video.aggregate([0.1, 0.2, 0.9, 0.95, 0.9, 0.1])
    assert a['frames_above_threshold'] == 3 and a['most_suspicious_window']['start_frame_pos'] == 2
    with pytest.raises(video.VideoError):
        video.aggregate([])
