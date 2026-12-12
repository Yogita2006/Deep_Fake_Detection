"""Training-vs-validation curves for the two heads (train and val splits only).

The heads are logistic regressions trained in one convex fit, so there are no
epochs. The overfitting evidence that matters is:
  * regularisation path: training and validation accuracy / log loss as the
    L2 strength changes (the gap grows as C grows);
  * learning curves: training and validation accuracy as the training set grows.

    python training/curves.py --features features --reports reports
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from training.common import load_split, metrics  # noqa: E402


def fit(X, y, C):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    m.fit(X, y)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=os.path.join(ROOT, 'features'))
    ap.add_argument('--config', default=os.path.join(ROOT, 'training', 'config.json'))
    ap.add_argument('--reports', default=os.path.join(ROOT, 'reports'))
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    S = load_split(a.features)
    Y, SPLIT, GROUP = S['y'], S['split'], S['group']
    tr, va = np.where(SPLIT == 'train')[0], np.where(SPLIT == 'val')[0]
    tx = np.load(os.path.join(a.features, 'texture.npz'))
    X = {'embedding': np.load(os.path.join(a.features, 'b7.npz'))['feats'].astype(np.float64),
         'texture': tx['X'].astype(np.float64)}
    AR, AX = tx['aug_rows'], tx['aug_X'].astype(np.float64)
    n_aug = cfg['heads']['texture'].get('train_augmented_copies') or 0

    def train_rows(name, rows):
        # the texture head is trained with its augmented copies, exactly as in train_heads.py
        Xt, yt = X[name][rows], Y[rows]
        if name == 'texture' and n_aug:
            sel = np.where(np.isin(AR, rows))[0]
            keep, seen = [], {}
            for k in sel:
                if seen.get(AR[k], 0) < n_aug:
                    keep.append(k); seen[AR[k]] = seen.get(AR[k], 0) + 1
            Xt = np.vstack([Xt, AX[keep]]); yt = np.concatenate([yt, Y[AR[keep]]])
        return Xt, yt
    Cs = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    res = {'regularisation': {}, 'learning': {}}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, name in enumerate(('embedding', 'texture')):
        rows = []
        for C in Cs:
            m = fit(*train_rows(name, tr), C)
            rows.append({'C': C, 'train': metrics(Y[tr], m.predict_proba(X[name][tr])[:, 1]),
                         'val': metrics(Y[va], m.predict_proba(X[name][va])[:, 1])})
        res['regularisation'][name] = rows
        ax = axes[0, col]
        ax.semilogx(Cs, [r['train']['accuracy'] for r in rows], 'o-', label='train accuracy')
        ax.semilogx(Cs, [r['val']['accuracy'] for r in rows], 'o-', label='validation accuracy')
        ax2 = ax.twinx()
        ax2.semilogx(Cs, [r['train']['log_loss'] for r in rows], 's--', color='tab:green', alpha=0.6, label='train log loss')
        ax2.semilogx(Cs, [r['val']['log_loss'] for r in rows], 's--', color='tab:red', alpha=0.6, label='val log loss')
        ax.axvline(cfg['heads'][name]['C'], color='k', lw=0.8, ls=':')
        ax.set_title('%s head: regularisation path (dotted = chosen C)' % name, fontsize=10)
        ax.set_xlabel('C (inverse L2 strength)'); ax.set_ylabel('accuracy'); ax2.set_ylabel('log loss')
        ax.legend(loc='lower left', fontsize=7); ax2.legend(loc='lower right', fontsize=7)
        # learning curve at the chosen C, group-aware subsets of the training split
        rng = np.random.default_rng(cfg['seed'])
        ug = np.unique(GROUP[tr]); rng.shuffle(ug)
        lc = []
        for frac in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
            keep = set(ug[:max(2, int(round(frac * len(ug))))])
            sub = tr[[g in keep for g in GROUP[tr]]]
            if len(np.unique(Y[sub])) < 2:
                continue
            m = fit(*train_rows(name, sub), cfg['heads'][name]['C'])
            lc.append({'n_train': int(len(sub)), 'train': metrics(Y[sub], m.predict_proba(X[name][sub])[:, 1]),
                       'val': metrics(Y[va], m.predict_proba(X[name][va])[:, 1])})
        res['learning'][name] = lc
        ax = axes[1, col]
        ax.plot([r['n_train'] for r in lc], [r['train']['accuracy'] for r in lc], 'o-', label='train accuracy')
        ax.plot([r['n_train'] for r in lc], [r['val']['accuracy'] for r in lc], 'o-', label='validation accuracy')
        ax.set_title('%s head: learning curve (C = %g)' % (name, cfg['heads'][name]['C']), fontsize=10)
        ax.set_xlabel('training images'); ax.set_ylabel('accuracy'); ax.set_ylim(0.4, 1.02); ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(a.reports, exist_ok=True)
    # one combined figure, also split into the two names the dashboard expects
    fig.savefig(os.path.join(a.reports, 'training_curves.png'), dpi=120)
    plt.close(fig)
    for key, row in (('regularisation_paths.png', 0), ('learning_curves.png', 1)):
        f2, ax2s = plt.subplots(1, 2, figsize=(11, 4))
        for col, name in enumerate(('embedding', 'texture')):
            if row == 0:
                rr = res['regularisation'][name]
                ax2s[col].semilogx(Cs, [r['train']['accuracy'] for r in rr], 'o-', label='train')
                ax2s[col].semilogx(Cs, [r['val']['accuracy'] for r in rr], 'o-', label='validation')
                ax2s[col].axvline(cfg['heads'][name]['C'], color='k', lw=0.8, ls=':')
                ax2s[col].set_xlabel('C (inverse L2 strength)')
            else:
                lc = res['learning'][name]
                ax2s[col].plot([r['n_train'] for r in lc], [r['train']['accuracy'] for r in lc], 'o-', label='train')
                ax2s[col].plot([r['n_train'] for r in lc], [r['val']['accuracy'] for r in lc], 'o-', label='validation')
                ax2s[col].set_xlabel('training images')
            ax2s[col].set_title('%s head' % name); ax2s[col].set_ylabel('accuracy'); ax2s[col].set_ylim(0.4, 1.02)
            ax2s[col].legend()
        f2.tight_layout(); f2.savefig(os.path.join(a.reports, key), dpi=120); plt.close(f2)
    json.dump(res, open(os.path.join(a.reports, 'training_curves.json'), 'w'), indent=2)
    print(json.dumps({k: {n: [(r.get('C', r.get('n_train')), r['train']['accuracy'], r['val']['accuracy']) for r in v]
                          for n, v in d.items()} for k, d in res.items()}))


if __name__ == '__main__':
    main()
