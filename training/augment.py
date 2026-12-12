"""Training-time augmentation: realistic re-encoding and mild geometry. Deterministic per seed."""
import io, numpy as np
from PIL import Image, ImageFilter, ImageEnhance

def augment(img, rng):
    img = img.convert('RGB')
    if rng.random() < 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        s = rng.uniform(0.7, 1.0); w, h = img.size
        img = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if rng.random() < 0.3: img = img.rotate(rng.uniform(-5, 5), resample=Image.BILINEAR)
    if rng.random() < 0.3: img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.3: img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.2: img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    if rng.random() < 0.7:
        buf = io.BytesIO(); img.save(buf, 'JPEG', quality=int(rng.integers(60, 96))); buf.seek(0); img = Image.open(buf).convert('RGB')
    return img
