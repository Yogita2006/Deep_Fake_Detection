"""Feature extraction for training and evaluation (resumable).

    python training/extract_features.py                 # everything
    python training/extract_features.py --only texture  # b7 | texture | legacy_test
    python training/extract_features.py --part 0 --nparts 2 --only b7   # split B7 work over processes

Writes into features/:
  b7.npz          pooled 2,560 features + logit of checkpoint final_111 for every image
  texture.npz     texture features for every image, plus augmented copies
                  (2 per train image, 1 per validation image; seed from config)
  legacy_test.npz the 7 legacy logits for every test image (baseline)

B7 on CPU with the NumPy backend takes about 1.5-2.5 s per image per model.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deepguard2 import backends, texture  # noqa: E402
from training.augment import augment  # noqa: E402
from training.common import load_split  # noqa: E402


def b7(S, out_dir, part, nparts, backend_name, limit=None):
    idx = list(range(len(S['paths'])))[part::nparts][:limit]
    tmp = os.path.join(out_dir, 'b7_part%d.npz' % part)
    done = {}
    if os.path.exists(tmp):
        z = np.load(tmp)
        done = {p: (f, l) for p, f, l in zip(z['paths'], z['feats'], z['logits'])}
    be = backends.load_backend(backend_name)
    t0 = time.time()

    def save():
        ps = list(done)
        np.savez(tmp, paths=np.array(ps), feats=np.stack([done[p][0] for p in ps]),
                 logits=np.array([done[p][1] for p in ps]))
    for i in idx:
        p = S['paths'][i]
        if p in done:
            continue
        r = be.run(Image.open(p), n_models=1)
        done[p] = (r['feature'], r['logits'][0])
        if len(done) % 25 == 0:
            save(); print('b7 part %d: %d/%d (%.0fs)' % (part, len(done), len(idx), time.time() - t0), flush=True)
    save()
    parts = sorted(glob.glob(os.path.join(out_dir, 'b7_part*.npz')))
    allp = {}
    for f in parts:
        z = np.load(f)
        allp.update({p: (a, l) for p, a, l in zip(z['paths'], z['feats'], z['logits'])})
    if all(p in allp for p in S['paths']):
        np.savez(os.path.join(out_dir, 'b7.npz'), paths=S['paths'],
                 feats=np.stack([allp[p][0] for p in S['paths']]), logit0=np.array([allp[p][1] for p in S['paths']]))
        print('b7.npz complete')


def texture_all(S, out_dir, seed):
    rng = np.random.default_rng(seed)
    clean, aug_rows, aug_X = [], [], []
    for i, p in enumerate(S['paths']):
        im = Image.open(p).convert('RGB')
        clean.append(texture.features(np.asarray(im)))
        n = 2 if S['split'][i] == 'train' else (1 if S['split'][i] == 'val' else 0)
        for _ in range(n):
            aug_rows.append(i); aug_X.append(texture.features(np.asarray(augment(im, rng))))
    np.savez(os.path.join(out_dir, 'texture.npz'), paths=S['paths'], X=np.array(clean),
             aug_rows=np.array(aug_rows), aug_X=np.array(aug_X))
    print('texture.npz', len(clean), 'images +', len(aug_X), 'augmented copies')


def legacy_test(S, out_dir, backend_name):
    te = [p for p, s in zip(S['paths'], S['split']) if s == 'test']
    be = backends.load_backend(backend_name)
    L = np.array([be.run(Image.open(p))['logits'] for p in te])
    np.savez(os.path.join(out_dir, 'legacy_test.npz'), paths=np.array(te), logits=L)
    print('legacy_test.npz', L.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=os.path.join(ROOT, 'features'))
    ap.add_argument('--only', choices=['b7', 'texture', 'legacy_test'])
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--backend', choices=['torch', 'numpy'])
    ap.add_argument('--limit', type=int, help='first N images only (smoke tests)')
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, 'training', 'config.json')))
    S = load_split(a.features)
    if a.only in (None, 'texture'):
        texture_all(S, a.features, cfg['seed'])
    if a.only in (None, 'b7'):
        b7(S, a.features, a.part, a.nparts, a.backend, a.limit)
    if a.only in (None, 'legacy_test'):
        legacy_test(S, a.features, a.backend)


if __name__ == '__main__':
    main()
