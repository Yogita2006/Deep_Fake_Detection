"""Configuration and installation check.

    python -m deepguard2.check            # fast checks
    python -m deepguard2.check --infer    # also run one real inference (slow without PyTorch)
"""
import argparse
import os
import sys

import cv2

from . import backends, face, report
from .heads import HeadBundle
from .enhanced import DEFAULT_HEADS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--infer', action='store_true')
    a = ap.parse_args(argv)
    problems = []
    print('Python', sys.version.split()[0], '| OpenCV', cv2.__version__)
    try:
        backends.weight_paths(); print('checkpoints: present')
    except backends.MissingWeights as e:
        problems.append(str(e)); print('checkpoints: MISSING')
    try:
        b = HeadBundle.load(os.environ.get('DEEPGUARD_HEADS_DIR', DEFAULT_HEADS))
        print('trained heads: ok (%s)' % ', '.join(b.config['fusion_inputs']))
    except Exception as e:
        problems.append('trained heads not loadable: %s' % e)
    print('backend:', 'torch' if backends.torch_available() else 'numpy (PyTorch/timm not installed; slower)')
    det = face.detector_name()
    print('face detector:', det)
    if det == 'none':
        print('  note: install opencv-python 4.x (OpenCV 5 removed the Caffe importer); the app then uses the whole image')
    print('Gemini:', 'key set, model %s' % report.gemini_model_name() if os.environ.get('GEMINI_API_KEY')
          else 'no key (reports are written without Gemini)')
    if a.infer and not problems:
        from PIL import Image
        from .enhanced import Detector
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = Detector().analyse(Image.open(os.path.join(root, 'tests', 'assets', 'regression_demo_crop.png')))
        print('inference: %s, P(fake) %.4f, %.1f s' % (r['label'], r['probability_fake'], r['processing_seconds']))
    if problems:
        print('\nPROBLEMS:\n- ' + '\n- '.join(problems))
        return 1
    print('\nall checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
