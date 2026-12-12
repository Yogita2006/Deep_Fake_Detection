"""The seven DFDC EfficientNet-B7 models, behind one interface.

Two interchangeable backends compute exactly the original DeepGuard maths:

    PIL RGB -> Resize((380, 380)) -> ToTensor -> ImageNet Normalize
    -> 7 x DeepFakeClassifier (tf_efficientnet_b7_ns encoder, avg pool,
       dropout (inactive at inference), Linear(2560, 1)) -> 7 logits

* TorchBackend: the original PyTorch/timm classes from legacy/deepfake_model.py,
  with weights loaded through the safe NumPy reader (deepguard2.ckpt) and
  load_state_dict(strict=True), so a key mismatch is an error, not silence.
* NumpyBackend: a NumPy re-implementation (deepguard2.effnet_np) for machines
  without PyTorch. About 1.5-2.5 s per model per image on one CPU core.

Both return the 7 logits and the 2,560-value pooled feature vector of the
first model (checkpoint final_111...0_36), which the embedding branch uses.
The legacy decision itself (mean of logits -> sigmoid -> > 0.5) is applied by
the callers, unchanged.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

WEIGHT_NAMES = [
    'final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36',
    'final_555_DeepFakeClassifier_tf_efficientnet_b7_ns_0_19',
    'final_777_DeepFakeClassifier_tf_efficientnet_b7_ns_0_29',
    'final_777_DeepFakeClassifier_tf_efficientnet_b7_ns_0_31',
    'final_888_DeepFakeClassifier_tf_efficientnet_b7_ns_0_37',
    'final_888_DeepFakeClassifier_tf_efficientnet_b7_ns_0_40',
    'final_999_DeepFakeClassifier_tf_efficientnet_b7_ns_0_23',
]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class MissingWeights(FileNotFoundError):
    pass


def weights_dir():
    return os.environ.get('DEEPGUARD_WEIGHTS_DIR', os.path.join(ROOT, 'weights'))


def weight_paths(directory=None):
    d = directory or weights_dir()
    paths = [os.path.join(d, n) for n in WEIGHT_NAMES]
    missing = [os.path.basename(p) for p in paths if not os.path.isfile(p)]
    if missing:
        raise MissingWeights('Missing checkpoint(s) in %s: %s. Run the setup script (it downloads them) '
                             'or set DEEPGUARD_WEIGHTS_DIR.' % (d, ', '.join(missing)))
    return paths


def preprocess(img):
    """The original transform: PIL RGB -> Resize((380, 380)) -> ToTensor -> Normalize. Returns CHW float32."""
    img = img.convert('RGB').resize((380, 380), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1).copy()


class NumpyBackend:
    name = 'numpy'

    def __init__(self, paths):
        from . import effnet_np
        self.models = [effnet_np.DeepFakeClassifierNP(p) for p in paths]

    def run(self, img, n_models=None):
        x = preprocess(img)
        logits, feature = [], None
        for i, m in enumerate(self.models[:n_models]):
            f = m.features(x).mean(axis=(1, 2))
            if i == 0:
                feature = f.astype(np.float32)
            logits.append(float(m.p['fc.weight'][0] @ f + m.p['fc.bias'][0]))
        return {'logits': logits, 'feature': feature}


class TorchBackend:
    name = 'torch'

    def __init__(self, paths):
        import torch
        from . import ckpt
        sys.path.insert(0, os.path.join(ROOT, 'legacy'))
        from deepfake_model import DeepFakeClassifier      # the original class, unchanged
        self.torch = torch
        self.models, self.load_report = [], []
        for p in paths:
            m = DeepFakeClassifier()
            sd = ckpt.load(p)
            sd = sd.get('state_dict', sd)
            sd = {k.replace('module.', '', 1): torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}
            res = m.load_state_dict(sd, strict=True)
            self.load_report.append({'file': os.path.basename(p), 'missing': list(res.missing_keys),
                                     'unexpected': list(res.unexpected_keys)})
            m.eval()
            self.models.append(m)

    def run(self, img, n_models=None):
        torch = self.torch
        x = torch.from_numpy(preprocess(img)).unsqueeze(0)
        logits, feature = [], None
        with torch.no_grad():
            for i, m in enumerate(self.models[:n_models]):
                f = m.avg_pool(m.encoder.forward_features(x)).flatten(1)
                if i == 0:
                    feature = f[0].numpy().astype(np.float32)
                logits.append(float(m.fc(m.dropout(f))[0, 0]))
        return {'logits': logits, 'feature': feature}


def torch_available():
    try:
        import torch  # noqa: F401
        import timm  # noqa: F401
        return True
    except Exception:
        return False


def load_backend(preferred=None, directory=None):
    """preferred: 'torch', 'numpy' or None (torch when installed, else numpy)."""
    paths = weight_paths(directory)
    choice = preferred or os.environ.get('DEEPGUARD_BACKEND') or ('torch' if torch_available() else 'numpy')
    if choice == 'torch':
        return TorchBackend(paths)
    if choice == 'numpy':
        return NumpyBackend(paths)
    raise ValueError('unknown backend %r' % choice)


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def legacy_decision(logits):
    """The original rule: sigmoid(mean of logits) > 0.5; confidence of the chosen class."""
    p = sigmoid(float(np.mean(logits)))
    is_fake = p > 0.5
    return is_fake, (p if is_fake else 1 - p), p
