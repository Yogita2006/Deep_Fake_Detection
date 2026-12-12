"""One-time evaluation on the held-out test split. Compares, on exactly the same
test images:

  * Legacy DeepGuard (unchanged: 7-model ensemble, full image, threshold 0.5)
  * Embedding branch alone, texture branch alone (calibration not applied)
  * GAN-face specialist (calibrated fusion of the two branches)
  * DeepGuard 2.0 final decision (GAN-face specialist OR legacy ensemble)

Writes reports/evaluation.json, reports/test_predictions.csv and plots.

    python training/evaluate.py --features features --heads heads --reports reports
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve, precision_recall_curve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deepguard2.heads import HeadBundle, sigmoid  # noqa: E402
from training.common import load_split, full_metrics, bootstrap_ci  # noqa: E402

METRIC_ORDER = ['accuracy', 'accuracy_95ci', 'balanced_accuracy', 'balanced_accuracy_95ci', 'precision_fake',
                'recall_fake (sensitivity)', 'specificity (recall_real)', 'f1_fake', 'precision_real', 'f1_real',
                'roc_auc', 'roc_auc_95ci', 'pr_auc (fake)', 'false_positive_rate', 'false_negative_rate',
                'brier_score', 'expected_calibration_error', 'log_loss', 'mean_confidence_correct',
                'mean_confidence_wrong']


def legacy_test_probs(features_dir, paths):
    z = np.load(os.path.join(features_dir, 'legacy_test.npz'))
    pos = {p: i for i, p in enumerate(z['paths'])}
    L = z['logits'][[pos[p] for p in paths]]          # (n, 7)
    return sigmoid(L.mean(axis=1)), L


def enhanced_probs(bundle, emb, tex):
    p_gan, p_emb, p_tex = [], [], []
    for e, t in zip(emb, tex):
        p, bl, _ = bundle.fused_probability({'embedding': e, 'texture': t})
        p_gan.append(p); p_emb.append(float(sigmoid(bl['embedding']))); p_tex.append(float(sigmoid(bl['texture'])))
    return np.array(p_gan), np.array(p_emb), np.array(p_tex)


def plot_confusion(ax, m, title):
    c = m['confusion']
    mat = np.array([[c['TN'], c['FP']], [c['FN'], c['TP']]])
    ax.imshow(mat, cmap='Purples')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha='center', va='center', fontsize=16,
                    color='white' if mat[i, j] > mat.max() / 2 else 'black')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['pred Real', 'pred Fake'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['true Real', 'true Fake'])
    ax.set_title(title)


def reliability(ax, y, p, label):
    bins = np.linspace(0, 1, 11); mids, fr = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.sum() >= 3:
            mids.append(p[m].mean()); fr.append(y[m].mean())
    ax.plot(mids, fr, 'o-', label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default=os.path.join(ROOT, 'features'))
    ap.add_argument('--heads', default=os.path.join(ROOT, 'heads'))
    ap.add_argument('--reports', default=os.path.join(ROOT, 'reports'))
    a = ap.parse_args()
    os.makedirs(a.reports, exist_ok=True)
    S = load_split(a.features)
    te = np.where(S['split'] == 'test')[0]
    y, paths, groups = S['y'][te], S['paths'][te], S['group'][te]
    b7 = np.load(os.path.join(a.features, 'b7.npz')); tx = np.load(os.path.join(a.features, 'texture.npz'))
    bundle = HeadBundle.load(a.heads)
    p_gan, p_emb, p_tex = enhanced_probs(bundle, b7['feats'][te].astype(np.float64), tx['X'][te].astype(np.float64))
    p_leg, L = legacy_test_probs(a.features, paths)
    p_final = np.maximum(p_gan, p_leg)
    models = {'Legacy DeepGuard (unchanged)': p_leg, 'Embedding branch': p_emb, 'Texture branch': p_tex,
              'GAN-face specialist (calibrated fusion)': p_gan, 'DeepGuard 2.0 final (specialist OR legacy)': p_final}
    out = {}
    for name, p in models.items():
        m = full_metrics(y, p)
        acc = lambda yy, pp: float(((pp > 0.5) == yy).mean())
        bal = lambda yy, pp: float(0.5 * (((pp > 0.5) & (yy == 1)).sum() / max((yy == 1).sum(), 1)
                                          + ((pp <= 0.5) & (yy == 0)).sum() / max((yy == 0).sum(), 1)))
        from sklearn.metrics import roc_auc_score
        m['accuracy_95ci'] = bootstrap_ci(y, p, acc, groups=groups)
        m['balanced_accuracy_95ci'] = bootstrap_ci(y, p, bal, groups=groups)
        m['roc_auc_95ci'] = bootstrap_ci(y, p, lambda yy, pp: float(roc_auc_score(yy, pp)), groups=groups)
        out[name] = m
    # McNemar (exact binomial) legacy vs final
    from scipy.stats import binomtest
    a_ok, b_ok = (p_leg > 0.5) == y, (p_final > 0.5) == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    mcnemar_p = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0

    with open(os.path.join(a.reports, 'test_predictions.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'label', 'p_legacy', 'p_embedding', 'p_texture', 'p_gan_specialist', 'p_final'])
        for i in range(len(y)):
            w.writerow([os.path.basename(paths[i]), int(y[i]), *(round(float(v), 6) for v in
                        (p_leg[i], p_emb[i], p_tex[i], p_gan[i], p_final[i]))])

    plots = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    plot_confusion(axes[0], out['Legacy DeepGuard (unchanged)'], 'Legacy DeepGuard')
    plot_confusion(axes[1], out['DeepGuard 2.0 final (specialist OR legacy)'], 'DeepGuard 2.0')
    fig.tight_layout(); fig.savefig(os.path.join(a.reports, 'confusion_matrices.png'), dpi=130); plt.close(fig)
    plots.append({'file': 'confusion_matrices.png', 'title': 'Confusion matrices, test split'})
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in models.items():
        fpr, tpr, _ = roc_curve(y, p); ax.plot(fpr, tpr, label='%s (AUC %.3f)' % (name, out[name]['roc_auc']))
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.legend(fontsize=7); ax.set_title('ROC, test split'); fig.tight_layout()
    fig.savefig(os.path.join(a.reports, 'roc_curves.png'), dpi=130); plt.close(fig)
    plots.append({'file': 'roc_curves.png', 'title': 'ROC curves, test split'})
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in models.items():
        pr, rc, _ = precision_recall_curve(y, p); ax.plot(rc, pr, label='%s (AP %.3f)' % (name, out[name]['pr_auc (fake)']))
    ax.set_xlabel('Recall (fake)'); ax.set_ylabel('Precision (fake)'); ax.legend(fontsize=7)
    ax.set_title('Precision-recall, test split'); fig.tight_layout()
    fig.savefig(os.path.join(a.reports, 'pr_curves.png'), dpi=130); plt.close(fig)
    plots.append({'file': 'pr_curves.png', 'title': 'Precision-recall curves, test split'})
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
    for name in ('Legacy DeepGuard (unchanged)', 'GAN-face specialist (calibrated fusion)', 'DeepGuard 2.0 final (specialist OR legacy)'):
        reliability(ax, y, models[name], '%s (ECE %.3f)' % (name, out[name]['expected_calibration_error']))
    ax.set_xlabel('Predicted P(fake)'); ax.set_ylabel('Observed share of fakes'); ax.legend(fontsize=7)
    ax.set_title('Reliability diagram, test split'); fig.tight_layout()
    fig.savefig(os.path.join(a.reports, 'reliability_diagram.png'), dpi=130); plt.close(fig)
    plots.append({'file': 'reliability_diagram.png', 'title': 'Reliability (calibration) diagram, test split'})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ('Legacy DeepGuard (unchanged)', 'DeepGuard 2.0 final (specialist OR legacy)')):
        p = models[name]
        ax.hist(p[y == 0], bins=20, range=(0, 1), alpha=0.6, label='real'); ax.hist(p[y == 1], bins=20, range=(0, 1), alpha=0.6, label='fake')
        ax.axvline(0.5, color='k', lw=0.8); ax.set_title(name, fontsize=9); ax.set_xlabel('P(fake)'); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.reports, 'score_histograms.png'), dpi=130); plt.close(fig)
    plots.append({'file': 'score_histograms.png', 'title': 'Score distributions by true class, test split'})
    for extra in ('regularisation_paths.png', 'learning_curves.png'):
        if os.path.exists(os.path.join(a.reports, extra)):
            plots.append({'file': extra, 'title': {'regularisation_paths.png': 'Training vs validation as regularisation changes (train/val only)',
                                                   'learning_curves.png': 'Learning curves: training vs validation accuracy by training-set size'}[extra]})

    robustness = None
    rob_path = os.path.join(a.features, 'robust_test.npz')
    if os.path.exists(rob_path):
        from sklearn.metrics import roc_auc_score
        rz = np.load(rob_path)
        label_of = dict(zip([os.path.basename(p) for p in paths], y))
        robustness = {'clean (as above)': {'accuracy': float(((p_gan > 0.5) == y).mean()),
                                           'roc_auc': float(roc_auc_score(y, p_gan))}}
        for cond, title in (('jpeg75', 'JPEG re-encoded at quality 75'), ('half', 'downscaled to 50% and back')):
            m = np.array([cond + '_' in f for f in rz['files']])
            pg, _, _ = enhanced_probs(bundle, rz['emb'][m].astype(np.float64), rz['tex'][m].astype(np.float64))
            yy = np.array([label_of[rz['source'][i]] for i in np.where(m)[0]])
            robustness[title] = {'accuracy': float(((pg > 0.5) == yy).mean()), 'roc_auc': float(roc_auc_score(yy, pg)),
                                 'n': int(m.sum())}
        robustness['note'] = ('GAN-face specialist only (the part that changed); the legacy ensemble was not re-run '
                              'on the re-encoded copies.')
    ev = {'test_size': int(len(y)), 'test_fakes': int(y.sum()), 'test_reals': int((1 - y).sum()),
          'test_groups': int(len(np.unique(groups))), 'metric_order': METRIC_ORDER, 'test': out,
          'mcnemar_legacy_vs_final': {'legacy_right_final_wrong': n01, 'legacy_wrong_final_right': n10, 'p_value': mcnemar_p},
          'plots': plots,
          'robustness_gan_specialist': robustness,
          'scope_note': 'Test split: %d held-out still images (%d real photos, %d StyleGAN-generated faces), '
                        'group-aware split with near-duplicates kept together; never used for training, model '
                        'selection, calibration or threshold choice. Results describe this kind of data only.'
                        % (len(y), int((1 - y).sum()), int(y.sum()))}
    json.dump(ev, open(os.path.join(a.reports, 'evaluation.json'), 'w'), indent=2)
    for name, m in out.items():
        print('%-45s acc %.3f [%.3f-%.3f]  bal %.3f  AUC %.3f  ECE %.3f  FPR %.3f FNR %.3f' % (
            name, m['accuracy'], *m['accuracy_95ci'], m['balanced_accuracy'], m['roc_auc'],
            m['expected_calibration_error'], m['false_positive_rate'], m['false_negative_rate']))
    print('McNemar legacy vs final:', ev['mcnemar_legacy_vs_final'])


if __name__ == '__main__':
    main()
