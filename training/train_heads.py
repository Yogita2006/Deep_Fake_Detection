"""Train the DeepGuard 2.0 heads from cached features (train split only),
fit the fusion on out-of-fold logits, calibrate on the validation split,
and write heads/heads.npz + heads/heads.json.

    python training/train_heads.py --features features --out heads

The test split is not read here at all.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deepguard2.heads import HeadBundle, LinearHead  # noqa: E402
from training.common import load_split, metrics  # noqa: E402


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def to_logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=os.path.join(ROOT, 'features'))
    ap.add_argument('--config', default=os.path.join(ROOT, 'training', 'config.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'heads'))
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seed = cfg['seed']
    S = load_split(a.features)
    Y, SPLIT, GROUP = S['y'], S['split'], S['group']
    tr, va = np.where(SPLIT == 'train')[0], np.where(SPLIT == 'val')[0]

    b7 = np.load(os.path.join(a.features, 'b7.npz'))
    tx = np.load(os.path.join(a.features, 'texture.npz'))
    assert list(b7['paths']) == list(S['paths']) and list(tx['paths']) == list(S['paths']), 'feature order mismatch'
    X = {'embedding': b7['feats'].astype(np.float64), 'texture': tx['X'].astype(np.float64)}
    aug_rows, aug_X = tx['aug_rows'], tx['aug_X'].astype(np.float64)
    n_aug = cfg['heads']['texture'].get('train_augmented_copies') or 0

    def fit(name, rows):
        Xt, yt = X[name][rows], Y[rows]
        if name == 'texture' and n_aug:
            sel = np.where(np.isin(aug_rows, rows))[0]
            # keep at most n_aug copies per image (copies are stored in order)
            keep, seen = [], {}
            for k in sel:
                r = aug_rows[k]
                if seen.get(r, 0) < n_aug:
                    keep.append(k); seen[r] = seen.get(r, 0) + 1
            Xt = np.vstack([Xt, aug_X[keep]]); yt = np.concatenate([yt, Y[aug_rows[keep]]])
        m = lr(cfg['heads'][name]['C'])
        m.fit(Xt, yt)
        return m

    names = cfg['fusion']['inputs']
    # 1. out-of-fold branch logits on the training split (for the fusion model)
    oof = np.zeros((len(tr), len(names)))
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for f_tr, f_te in sgk.split(np.zeros(len(tr)), Y[tr], GROUP[tr]):
        for j, n in enumerate(names):
            oof[f_te, j] = to_logit(fit(n, tr[f_tr]).predict_proba(X[n][tr[f_te]])[:, 1])
    # 2. final branch heads on the whole training split
    heads = {n: fit(n, tr) for n in names}
    # 3. fusion on out-of-fold logits
    fusion = make_pipeline(StandardScaler(), LogisticRegression(C=cfg['fusion']['C'], max_iter=5000))
    fusion.fit(oof, Y[tr])
    # 4. Platt calibration of the fused logit on the validation split
    v_logits = np.c_[[to_logit(heads[n].predict_proba(X[n][va])[:, 1]) for n in names]].T
    fz = fusion.decision_function(v_logits)
    platt = LogisticRegression(C=1e6, max_iter=5000).fit(fz[:, None], Y[va])
    a_, b_ = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    p_val = 1 / (1 + np.exp(-(a_ * fz + b_)))
    p_val_uncal = 1 / (1 + np.exp(-fz))

    report = {
        'train_size': int(len(tr)), 'val_size': int(len(va)),
        'branches_val': {n: metrics(Y[va], heads[n].predict_proba(X[n][va])[:, 1]) for n in names},
        'branches_train_fit': {n: metrics(Y[tr], heads[n].predict_proba(X[n][tr])[:, 1]) for n in names},
        'fusion_oof_train': metrics(Y[tr], fusion.predict_proba(oof)[:, 1]),
        'fusion_val_uncalibrated': metrics(Y[va], p_val_uncal),
        'fusion_val_calibrated': metrics(Y[va], p_val),
        'fusion_weights': dict(zip(names, np.round(fusion[-1].coef_[0] / fusion[0].scale_, 4).tolist())),
        'platt': {'a': a_, 'b': b_},
    }
    # fold the fusion standardiser into a LinearHead
    fz_head = LinearHead.from_sklearn(fusion)
    bundle = HeadBundle({n: LinearHead.from_sklearn(heads[n]) for n in names}, fz_head, {'a': a_, 'b': b_}, {
        'version': '2.0.0',
        'fusion_inputs': names,
        'threshold': cfg['threshold'],
        'backbone_checkpoint': cfg['backbone_checkpoint'],
        'texture_train_augmented_copies': n_aug,
        'training_jpeg_quality': 95,
        'training_resolution': [256, 256],
        'trained_on': 'balanced real (FFHQ-style photos) vs fake (StyleGAN-generated) 256x256 face images, '
                      'train split of the provided real.zip / fake.zip',
        'domain_note': 'Trained and tested on still 256x256 face images: real photographs vs StyleGAN-generated '
                       'faces. Not validated on face-swap videos, other generators, or heavily re-encoded images.',
        'seed': seed,
    })
    bundle.save(a.out)
    # self-check: the saved bundle reproduces the sklearn probabilities
    re = HeadBundle.load(a.out)
    p_re = np.array([re.fused_probability({n: X[n][i] for n in names})[0] for i in va[:25]])
    assert np.allclose(p_re, p_val[:25], atol=1e-6), 'saved heads do not reproduce training-time output'
    json.dump(report, open(os.path.join(a.out, 'training_report.json'), 'w'), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
