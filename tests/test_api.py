"""Flask API tests (integration), with the real heads and a fast stub in place of the B7 models."""
import glob
import io
import os
import tempfile

import numpy as np
import pytest

import app as webapp
from conftest import StubBackend, png_bytes, jpeg_bytes, write_video
from deepguard2.enhanced import Detector

ORIGINAL_KEYS = {'is_deepfake', 'confidence', 'report', 'scores', 'donut_chart', 'bar_chart', 'radar_chart',
                 'is_video', 'traced_image', 'face_heatmap', 'landmark_heatmap', 'attention_heatmap'}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('DEEPGUARD_DISABLE_GEMINI', '0')
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)        # Gemini unavailable -> fallbacks
    webapp._detector = Detector(backend=StubBackend())
    webapp.app.config['TESTING'] = True
    with webapp.app.test_client() as c:
        yield c
    webapp._detector = None


def post(client, data, name, mode=None, url='/detect'):
    form = {'file': (io.BytesIO(data), name)}
    if mode:
        form['mode'] = mode
    return client.post(url, data=form, content_type='multipart/form-data')


def test_pages(client):
    for url in ('/', '/detect-deepfake', '/evaluation'):
        r = client.get(url)
        assert r.status_code == 200, url
    assert b'mode-select' in client.get('/detect-deepfake').data


def test_health(client):
    j = client.get('/api/health').get_json()
    assert j['status'] in ('ok', 'degraded') and 'torch_available' in j


def test_input_errors(client):
    assert client.post('/detect', data={}).status_code == 400
    assert post(client, b'x', '').status_code == 400
    assert post(client, b'x', 'notes.txt').status_code == 400
    assert post(client, png_bytes(), 'a.png', mode='turbo').status_code == 400


def test_corrupted_image_is_422(client):
    r = post(client, b'\xff\xd8\xff\xe0broken jpeg', 'x.jpg')
    assert r.status_code == 422 and 'not a readable image' in r.get_json()['error']


def test_enhanced_image_keeps_original_fields(client):
    r = post(client, jpeg_bytes(), 'face.jpg')
    assert r.status_code == 200
    j = r.get_json()
    assert ORIGINAL_KEYS <= set(j)
    assert j['mode'] == 'enhanced' and j['scores_source'] == 'measured'
    e = j['enhanced']
    assert 0.0 <= e['probability_fake'] <= 1.0 and e['decided_by']
    assert set(e['branches']) >= {'legacy', 'embedding', 'texture'}
    assert all(0.0 <= v <= 1.0 for v in j['scores'].values())
    assert j['report_source'] == 'fallback' and 'GEMINI_API_KEY' in j['report']
    assert j['donut_chart'] and j['radar_chart'] and 'heatmap_note' in j


def test_api_v2_alias(client):
    r = post(client, png_bytes(), 'x.png', mode='legacy', url='/api/v2/detect')
    assert r.status_code == 200 and r.get_json()['mode'] == 'enhanced'


def test_legacy_mode(client):
    r = post(client, png_bytes(), 'x.png', mode='legacy')
    assert r.status_code == 200
    j = r.get_json()
    assert ORIGINAL_KEYS <= set(j) and j['mode'] == 'legacy'
    assert j['scores_source'] == 'random_fallback' and 'legacy_notice' in j
    assert len(j['legacy']['model_logits']) == 7
    # stub logits average -2.97 -> sigmoid 0.049 -> Real with confidence 0.951
    assert j['is_deepfake'] is False and abs(j['confidence'] - (1 - 1 / (1 + np.exp(2.97)))) < 1e-6


def test_gif_image(client):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(b, 'GIF')
    r = post(client, b.getvalue(), 'x.gif')     # the original crashed on GIF (cv2 cannot decode it)
    assert r.status_code == 200 and 0.0 <= r.get_json()['enhanced']['probability_fake'] <= 1.0


def _tmp_videos():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), 'tmp*.avi')))


def test_video_enhanced_and_cleanup(client, tmp_path):
    p = write_video(str(tmp_path / 'v.avi'), 45)
    before = _tmp_videos()
    r = post(client, open(p, 'rb').read(), 'v.avi')
    assert r.status_code == 200
    j = r.get_json()
    assert j['is_video'] and j['enhanced']['video_summary']['frames_analysed'] >= 3
    assert any('Video-level accuracy has not been evaluated' in w for w in j['enhanced']['warnings'])
    assert _tmp_videos() == before                                       # temporary file removed


def test_short_video_legacy_is_clear_error(client, tmp_path):
    p = write_video(str(tmp_path / 's.avi'), 10)
    before = _tmp_videos()
    r = post(client, open(p, 'rb').read(), 's.avi', mode='legacy')
    assert r.status_code == 422 and 'fewer than 30' in r.get_json()['error']
    assert _tmp_videos() == before


def test_short_video_enhanced_works(client, tmp_path):
    p = write_video(str(tmp_path / 's.avi'), 10)
    assert post(client, open(p, 'rb').read(), 's.avi').status_code == 200


def test_corrupted_video(client):
    r = post(client, b'\x00' * 2000, 'broken.mp4')
    assert r.status_code == 422


def test_gemini_exception_does_not_break_detection(client, monkeypatch):
    from deepguard2 import report
    def boom(*a, **k):
        raise RuntimeError('network down')
    monkeypatch.setenv('GEMINI_API_KEY', 'set')
    monkeypatch.setattr(report, 'call_gemini', lambda *a, **k: (None, 'Gemini request failed: RuntimeError'))
    r = post(client, png_bytes(), 'x.png')
    assert r.status_code == 200 and r.get_json()['report_source'] == 'fallback'


def test_missing_checkpoints_is_503(monkeypatch, tmp_path):
    monkeypatch.setenv('DEEPGUARD_WEIGHTS_DIR', str(tmp_path))
    webapp._detector = None
    with webapp.app.test_client() as c:
        r = post(c, png_bytes(), 'x.png')
    assert r.status_code == 503 and 'Missing checkpoint' in r.get_json()['error']


def test_upload_limit(client):
    webapp.app.config['MAX_CONTENT_LENGTH'] = 1000
    try:
        r = post(client, png_bytes((256, 256)), 'big.png')
        assert r.status_code == 413
    finally:
        webapp.app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
