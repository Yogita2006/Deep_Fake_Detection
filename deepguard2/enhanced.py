"""DeepGuard 2.0 detector: the legacy ensemble plus validated new branches.

For one image:

1. Legacy branch (unchanged maths): the full image through the 7 EfficientNet-B7
   models, mean of logits, sigmoid, threshold 0.5.
2. Face-aware preprocessing: detect faces (ResNet-10 SSD, else Haar); the
   largest face is cropped with context to match the training framing. If no
   detector or no face is available, the whole image is used and a warning is
   returned.
3. Embedding branch: the 2,560-value pooled features of B7 checkpoint
   final_111 (frozen, no fine-tuning) on the face region -> trained logistic head.
4. Texture branch: residual co-occurrence + spectral features (deepguard2.texture)
   on the face region -> trained logistic head.
5. Fusion: logistic regression over the embedding and texture logits (trained
   on out-of-fold predictions), then Platt calibration on the validation split.
   This is the "GAN-face specialist".
6. Decision (two specialists): Deepfake if the GAN-face specialist's calibrated
   P(fake) > 0.5 OR the original ensemble's P(fake) > 0.5; the reported
   probability is the larger of the two and `decided_by` names the specialist.
   The original ensemble is a face-swap (DFDC) detector and the new branches
   only know GAN-generated faces, so each covers what the other misses.

The heads, fusion and calibration live in heads/ (see training/). Which
branches enter the fusion is recorded in heads/heads.json.
"""
import io
import os
import time

import numpy as np
from PIL import Image

from . import backends, face as facemod, texture
from .heads import HeadBundle

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HEADS = os.path.join(os.path.dirname(HERE), 'heads')
UNCERTAIN_BAND = (0.35, 0.65)
FACE_IS_IMAGE = 0.45      # a face box this wide (share of image width) means the image is already a face crop


class InvalidImage(ValueError):
    pass


def load_image(data):
    """bytes or path -> RGB PIL image; raises InvalidImage for unreadable input."""
    try:
        img = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
        img.load()
        if getattr(img, 'n_frames', 1) > 1:
            img.seek(0)
        return img.convert('RGB')
    except Exception as e:
        raise InvalidImage('The file is not a readable image (%s).' % type(e).__name__)


def jpeg_quality_estimate(img):
    q = getattr(img, 'quantization', None)
    if not q or 0 not in q:
        return None
    # IJG scaling of the standard luminance table; 'sum of table' -> rough quality
    s = float(sum(q[0]))
    std = 3688.0  # sum of the IJG base luminance table (quality 50)
    scale = s / std * 100.0
    return int(round(100 - scale / 2)) if scale <= 100 else int(round(5000 / scale))


class Detector:
    def __init__(self, backend=None, heads_dir=None):
        self.backend = backend or backends.load_backend()
        self.bundle = HeadBundle.load(heads_dir or os.environ.get('DEEPGUARD_HEADS_DIR', DEFAULT_HEADS))
        self.threshold = float(self.bundle.config.get('threshold', 0.5))

    # ---------------------------------------------------------------- legacy
    def legacy(self, img):
        out = self.backend.run(img)
        is_fake, conf, p = backends.legacy_decision(out['logits'])
        return {'is_deepfake': bool(is_fake), 'confidence': float(conf), 'probability_fake': float(p),
                'model_logits': [round(v, 4) for v in out['logits']]}, out

    # -------------------------------------------------------------- enhanced
    def face_region(self, rgb):
        warnings = []
        if facemod.detector_name() == 'none':
            warnings.append('No face detector is available in this OpenCV build; the whole image was analysed.')
            return rgb, None, warnings
        faces = facemod.detect_faces(rgb)
        if not faces:
            warnings.append('No face was detected; the whole image was analysed, so the result is less reliable.')
            return rgb, None, warnings
        if len(faces) > 1:
            warnings.append('%d faces were detected; the largest one was analysed.' % len(faces))
        f = faces[0]
        x, y, w, h = f['box']
        if w / float(rgb.shape[1]) >= FACE_IS_IMAGE:
            return rgb, dict(f, cropped=False), warnings
        return facemod.crop_face(rgb, f['box']), dict(f, cropped=True), warnings

    def analyse(self, img, legacy_out=None):
        t0 = time.time()
        rgb = np.asarray(img.convert('RGB'))
        warnings = []
        if min(rgb.shape[:2]) < 64:
            warnings.append('The image is very small (%dx%d); results are unreliable.' % rgb.shape[1::-1])
        legacy, raw = legacy_out if legacy_out else self.legacy(img)
        region, face_info, w = self.face_region(rgb)
        warnings += w
        if face_info is None or not face_info.get('cropped'):
            feat = raw['feature']                       # same pixels as the legacy pass: reuse model 0
        else:
            feat = self.backend.run(Image.fromarray(region), n_models=1)['feature']
        inputs = {'embedding': feat, 'texture': texture.features(region)}
        p, branch_logits, fused_logit = self.bundle.fused_probability(inputs)
        jq = jpeg_quality_estimate(img)
        tq = self.bundle.config.get('training_jpeg_quality')
        if jq is not None and tq and abs(jq - tq) > 10:
            warnings.append('JPEG quality (about %d) differs from the training images (about %d); the texture '
                            'branch is sensitive to re-encoding.' % (jq, tq))
        if region.shape[0] != 256 or region.shape[1] != 256:
            warnings.append('The face region was resized from %dx%d to 256x256 (training resolution).' % region.shape[1::-1])
        p_gan = p
        p_legacy = legacy['probability_fake']
        p = max(p_gan, p_legacy)
        decided_by = 'gan_face_specialist' if p_gan >= p_legacy else 'face_swap_specialist (original ensemble)'
        label = 'Deepfake' if p > self.threshold else 'Real'
        uncertain = UNCERTAIN_BAND[0] <= p <= UNCERTAIN_BAND[1]
        if uncertain:
            warnings.append('The calibrated probability is close to the threshold; treat this result as uncertain.')
        branch_p = {k: float(1 / (1 + np.exp(-v))) for k, v in branch_logits.items()}
        measurements = {
            'Legacy ensemble P(fake)': round(legacy['probability_fake'], 4),
            'Embedding branch P(fake)': round(branch_p.get('embedding', float('nan')), 4),
            'Texture branch P(fake)': round(branch_p.get('texture', float('nan')), 4),
            'GAN-face specialist P(fake), calibrated': round(p_gan, 4),
            'Final P(fake)': round(p, 4),
            'Face detection confidence': (face_info or {}).get('confidence'),
        }
        return {
            'mode': 'enhanced',
            'label': label,
            'is_deepfake': label == 'Deepfake',
            'probability_fake': p,
            'confidence': p if label == 'Deepfake' else 1 - p,
            'threshold': self.threshold,
            'decided_by': decided_by,
            'probability_fake_gan_specialist': p_gan,
            'uncertain': uncertain,
            'branches': {'legacy': legacy, 'embedding': {'probability_fake': branch_p.get('embedding')},
                         'texture': {'probability_fake': branch_p.get('texture')},
                         'fusion_logit': fused_logit},
            'face': face_info,
            'image_quality': facemod.quality(region),
            'jpeg_quality_estimate': jq,
            'measurements': measurements,
            'warnings': warnings,
            'backend': self.backend.name,
            'processing_seconds': round(time.time() - t0, 3),
            'domain_note': self.bundle.config.get('domain_note'),
        }
