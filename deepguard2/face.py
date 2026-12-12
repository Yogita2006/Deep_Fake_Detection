"""Face-aware preprocessing branch (DeepGuard 2.0).

Detector: the OpenCV DNN ResNet-10 SSD face detector whose files already ship
in the original project (legacy/models/deploy.prototxt and
res10_300x300_ssd_iter_140000.caffemodel) but were never used. Falls back to
the Haar cascade the original app uses when OpenCV still bundles it.

The trained branches expect faces framed like the training data (aligned
FFHQ / StyleGAN faces: the face box covers roughly the middle 45-60% of the
image width). crop_face() reproduces that framing: a square around the
detected box, `context` times the box size, clipped to the image.
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(os.path.dirname(HERE), 'legacy', 'models')

_net = None
_haar = None


def _load(model_dir=None):
    global _net, _haar
    d = model_dir or os.environ.get('DEEPGUARD_FACE_MODEL_DIR', DEFAULT_DIR)
    proto, weights = os.path.join(d, 'deploy.prototxt'), os.path.join(d, 'res10_300x300_ssd_iter_140000.caffemodel')
    if (_net is None and hasattr(cv2, 'dnn') and hasattr(cv2.dnn, 'readNetFromCaffe')
            and os.path.exists(proto) and os.path.exists(weights)):
        _net = cv2.dnn.readNetFromCaffe(proto, weights)   # OpenCV 4.x; OpenCV 5 removed the Caffe importer
    if _net is None and _haar is None:
        base = getattr(getattr(cv2, 'data', None), 'haarcascades', '') or ''
        xml = os.path.join(base, 'haarcascade_frontalface_default.xml')
        if os.path.exists(xml):
            c = cv2.CascadeClassifier(xml)
            _haar = None if c.empty() else c
    return _net is not None or _haar is not None


def detector_name():
    _load()
    return 'res10-ssd' if _net is not None else ('haar' if _haar is not None else 'none')


def detect_faces(rgb, min_conf=0.5):
    """Return a list of dicts {box: (x, y, w, h), confidence}, largest first."""
    if not _load():
        return []
    h, w = rgb.shape[:2]
    faces = []
    if _net is not None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        _net.setInput(blob)
        det = _net.forward()
        for i in range(det.shape[2]):
            conf = float(det[0, 0, i, 2])
            if conf < min_conf:
                continue
            x1, y1, x2, y2 = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                faces.append({'box': (int(x1), int(y1), int(x2 - x1), int(y2 - y1)), 'confidence': round(conf, 4)})
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for (x, y, bw, bh) in _haar.detectMultiScale(gray, 1.1, 4):
            faces.append({'box': (int(x), int(y), int(bw), int(bh)), 'confidence': None})
    faces.sort(key=lambda f: f['box'][2] * f['box'][3], reverse=True)
    return faces


def crop_face(rgb, box, context=1.9):
    """Square crop centred on the face box, `context` x the larger box side."""
    h, w = rgb.shape[:2]
    x, y, bw, bh = box
    cx, cy = x + bw / 2.0, y + bh / 2.0
    side = max(bw, bh) * context
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return rgb[y1:y2, x1:x2]


def quality(rgb):
    """Simple, measured image-quality indicators of a region."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {'sharpness_laplacian_var': round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
            'brightness_mean': round(float(gray.mean()), 2),
            'contrast_std': round(float(gray.std()), 2),
            'width': int(rgb.shape[1]), 'height': int(rgb.shape[0])}
