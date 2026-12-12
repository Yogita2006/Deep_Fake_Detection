"""DeepGuard 2.0 web app.

Same pages and the same POST /detect endpoint as the original app, now with
two modes (form field `mode`):

  legacy    the original pipeline: 7-model ensemble on the full image, 0.5
            threshold, every-30th-frame video sampling, original Gemini prompt
            and score parsing (including its random fallback, now labelled).
  enhanced  (default) DeepGuard 2.0: legacy ensemble + face-aware embedding
            and texture branches, calibrated fusion, measured indicators.

Extra routes: POST /api/v2/detect (enhanced, JSON), GET /api/health,
GET /evaluation (model evaluation dashboard).

The unchanged original app is kept in legacy/app.py.
"""
import io
import logging
import os
import tempfile
import threading
import time

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory

from deepguard2 import backends, report as reportmod, video as videomod, visuals
from deepguard2.enhanced import Detector, InvalidImage, load_image

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger('deepguard2')

ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp')
VIDEO_EXT = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
HEATMAP_NOTE = ('The face, landmark and attention maps are image-processing visualisations (a blurred face box, '
                'corner points and an edge map). They do not show what the detection models looked at.')
LEGACY_NOTICE = ('Legacy mode reproduces the original DeepGuard pipeline. Its key-indicator scores come from '
                 'the language model text, or are random numbers when none can be parsed (scores_source says which).')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('DEEPGUARD_MAX_UPLOAD_MB', '100')) * 1024 * 1024

_detector = None
_detector_error = None
_lock = threading.Lock()


def get_detector():
    """Load the models once. Raises the loading error (e.g. missing checkpoints) on every call until fixed."""
    global _detector, _detector_error
    with _lock:
        if _detector is None:
            try:
                _detector = Detector()
                _detector_error = None
            except Exception as e:
                _detector_error = e
                raise
        return _detector


def use_gemini():
    return os.environ.get('DEEPGUARD_DISABLE_GEMINI', '0') != '1'


# ---------------------------------------------------------------- pipelines
def legacy_image(det, data):
    img = load_image(data)
    with _lock:
        legacy, _ = det.legacy(img)
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    traced = visuals.detect_and_trace_face(bgr)
    return legacy['is_deepfake'], legacy['confidence'], traced, {'legacy': legacy}


def legacy_video(det, path):
    preds = []
    for _, frame in videomod.legacy_frames(path):
        with _lock:
            preds.append(det.legacy(load_image_from_array(frame))[0]['probability_fake'])
    if not preds:
        raise videomod.VideoError('Legacy sampling analyses every 30th frame, and this video has fewer than 30 '
                                  'frames. Use enhanced mode, which handles short videos.')
    avg = float(np.mean(preds))
    is_fake = avg > 0.5
    traced = (None, None, None, None)
    for _, frame in videomod.legacy_frames(path):
        traced = visuals.detect_and_trace_face(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if traced[0]:
            break
    return is_fake, (avg if is_fake else 1 - avg), traced, {'frames_analysed': len(preds)}


def load_image_from_array(rgb):
    from PIL import Image
    return Image.fromarray(rgb)


def enhanced_image(det, data):
    img = load_image(data)
    with _lock:
        result = det.analyse(img)
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return result, visuals.detect_and_trace_face(bgr)


def enhanced_video(det, path):
    max_frames = int(os.environ.get('DEEPGUARD_VIDEO_MAX_FRAMES', '32' if det.backend.name == 'torch' else '8'))
    frames = videomod.adaptive_frames(path, per_second=1.0, min_frames=3, max_frames=max_frames)
    per_frame = []
    for idx, sec, rgb in frames:
        with _lock:
            r = det.analyse(load_image_from_array(rgb))
        per_frame.append({'frame_index': idx, 'seconds': sec, 'probability_fake': r['probability_fake'],
                          'legacy_probability_fake': r['branches']['legacy']['probability_fake'],
                          'decided_by': r['decided_by'],
                          'face_found': r['face'] is not None})
    agg = videomod.aggregate([f['probability_fake'] for f in per_frame], threshold=det.threshold)
    p = agg['mean_probability_fake']
    label = 'Deepfake' if p > det.threshold else 'Real'
    warnings = []
    if not any(f['face_found'] for f in per_frame):
        warnings.append('No face was detected in any analysed frame.')
    warnings.append('Video-level accuracy has not been evaluated: the model was validated on still images only.')
    legacy_mean = float(np.mean([f['legacy_probability_fake'] for f in per_frame]))
    result = {
        'mode': 'enhanced', 'label': label, 'is_deepfake': label == 'Deepfake', 'probability_fake': p,
        'confidence': p if label == 'Deepfake' else 1 - p, 'threshold': det.threshold,
        'uncertain': 0.35 <= p <= 0.65, 'frames': per_frame, 'video_summary': agg,
        'video_info': videomod.probe(path), 'warnings': warnings, 'backend': det.backend.name,
        'measurements': {'Legacy ensemble P(fake), mean of frames': round(legacy_mean, 4),
                         'Final P(fake), mean of frames': round(p, 4),
                         'Share of frames above threshold': round(agg['frames_above_threshold'] / agg['frames_analysed'], 4),
                         'Frame agreement (1 - 2 x std)': round(max(0.0, 1 - 2 * agg['std_between_frames']), 4)},
    }
    traced = (None, None, None, None)
    for _, _, rgb in frames:
        traced = visuals.detect_and_trace_face(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if traced[0]:
            break
    return result, traced


def measured_scores(result):
    """Key indicators for charts: only numbers in [0, 1] that were measured."""
    return {k: float(v) for k, v in result['measurements'].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0 and v == v}


# ------------------------------------------------------------------- routes
@app.route('/')
def landing():
    return render_template('landing-index.html')


@app.route('/detect-deepfake')
def detect_deepfake_page():
    return render_template('index.html')


@app.route('/evaluation')
def evaluation_page():
    return render_template('evaluation.html')


@app.route('/reports/<path:name>')
def report_files(name):
    return send_from_directory(os.path.join(ROOT, 'reports'), name)


@app.route('/api/health')
def health():
    info = {'status': 'ok', 'torch_available': backends.torch_available(), 'models_loaded': _detector is not None,
            'gemini_configured': bool(os.environ.get('GEMINI_API_KEY')), 'gemini_model': reportmod.gemini_model_name()}
    try:
        backends.weight_paths()
        info['checkpoints'] = 'present'
    except backends.MissingWeights as e:
        info['checkpoints'] = str(e)
        info['status'] = 'degraded'
    if _detector is not None:
        info['backend'] = _detector.backend.name
    return jsonify(info)


@app.errorhandler(413)
def too_large(_e):
    return jsonify({'error': 'The file is larger than the upload limit (%d MB).'
                    % (app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024))}), 413


@app.route('/api/v2/detect', methods=['POST'])
def detect_v2():
    return _detect(force_mode='enhanced')


@app.route('/detect', methods=['POST'])
def detect_deepfake():
    return _detect()


def _detect(force_mode=None):
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    mode = force_mode or (request.form.get('mode') or request.args.get('mode') or 'enhanced').lower()
    if mode not in ('legacy', 'enhanced'):
        return jsonify({'error': "mode must be 'legacy' or 'enhanced'"}), 400
    name = file.filename.lower()
    is_video = name.endswith(VIDEO_EXT)
    if not is_video and not name.endswith(IMAGE_EXT):
        return jsonify({'error': 'Unsupported file format'}), 400
    try:
        det = get_detector()
    except backends.MissingWeights as e:
        return jsonify({'error': str(e)}), 503
    except Exception as e:
        log.exception('model loading failed')
        return jsonify({'error': 'The models could not be loaded: %s' % e}), 503

    t0 = time.time()
    tmp_path = None
    try:
        if is_video:
            fd, tmp_path = tempfile.mkstemp(suffix=os.path.splitext(name)[1])
            with os.fdopen(fd, 'wb') as fh:
                file.save(fh)
        data = None if is_video else file.read()

        if mode == 'legacy':
            if is_video:
                is_fake, conf, traced, extra = legacy_video(det, tmp_path)
            else:
                is_fake, conf, traced, extra = legacy_image(det, data)
            text, scores, source = reportmod.legacy_report(is_fake, conf, is_video) if use_gemini() else (
                'Report disabled (DEEPGUARD_DISABLE_GEMINI=1).', {}, 'none')
            response = {'mode': 'legacy', 'is_deepfake': bool(is_fake), 'confidence': float(conf),
                        'report': text, 'scores': scores, 'scores_source': source, 'legacy_notice': LEGACY_NOTICE}
            response.update(extra)
        else:
            if is_video:
                result, traced = enhanced_video(det, tmp_path)
            else:
                result, traced = enhanced_image(det, data)
            text, source = reportmod.enhanced_report(result, use_gemini=use_gemini())
            scores = measured_scores(result)
            response = {'mode': 'enhanced', 'is_deepfake': bool(result['is_deepfake']),
                        'confidence': float(result['confidence']), 'report': text, 'report_source': source,
                        'scores': scores, 'scores_source': 'measured', 'enhanced': result}
        response.update({
            'is_video': is_video,
            'donut_chart': visuals.create_donut_chart(response['is_deepfake'], response['confidence']),
            'bar_chart': visuals.create_bar_chart(response['scores']),
            'radar_chart': visuals.create_radar_chart(response['scores']),
            'traced_image': traced[0], 'face_heatmap': traced[1],
            'landmark_heatmap': traced[2], 'attention_heatmap': traced[3],
            'heatmap_note': HEATMAP_NOTE,
            'processing_seconds': round(time.time() - t0, 3),
        })
        return jsonify(response)
    except (InvalidImage, videomod.VideoError) as e:
        return jsonify({'error': str(e)}), 422
    except Exception as e:
        log.exception('detection failed')
        return jsonify({'error': 'Internal error: %s' % type(e).__name__}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == '__main__':
    host = os.environ.get('DEEPGUARD_HOST', '127.0.0.1')
    port = int(os.environ.get('DEEPGUARD_PORT', '5000'))
    if os.environ.get('DEEPGUARD_PRELOAD', '1') == '1':
        try:
            get_detector()
            log.info('models loaded (%s backend)', _detector.backend.name)
        except Exception as e:
            log.warning('models not loaded yet: %s', e)
    app.run(host=host, port=port, debug=False, threaded=True)
