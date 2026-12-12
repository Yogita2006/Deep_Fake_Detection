"""Helpers shared by the training and evaluation scripts."""
import csv
import os

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score)


def load_split(features_dir):
    rows = list(csv.DictReader(open(os.path.join(features_dir, 'split.csv'))))
    return {'paths': np.array([r['path'] for r in rows]), 'y': np.array([int(r['label']) for r in rows]),
            'split': np.array([r['split'] for r in rows]), 'group': np.array([int(r['group']) for r in rows])}


def metrics(y, p, threshold=0.5):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return {'accuracy': round(float(accuracy_score(y, p > threshold)), 4),
            'balanced_accuracy': round(float(balanced_accuracy_score(y, p > threshold)), 4),
            'roc_auc': round(float(roc_auc_score(y, p)), 4),
            'log_loss': round(float(log_loss(y, p)), 4)}


def ece(y, p, bins=10):
    p = np.asarray(p, np.float64); y = np.asarray(y)
    conf = np.where(p > 0.5, p, 1 - p); pred = (p > 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def full_metrics(y, p, threshold=0.5):
    y = np.asarray(y); p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7); pred = (p > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    conf = np.where(pred == 1, p, 1 - p)
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'precision_fake': float(precision_score(y, pred, zero_division=0)),
        'recall_fake (sensitivity)': float(recall_score(y, pred, zero_division=0)),
        'specificity (recall_real)': float(tn / (tn + fp)) if tn + fp else float('nan'),
        'f1_fake': float(f1_score(y, pred, zero_division=0)),
        'precision_real': float(tn / (tn + fn)) if tn + fn else float('nan'),
        'f1_real': float(f1_score(1 - y, 1 - pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, p)),
        'pr_auc (fake)': float(average_precision_score(y, p)),
        'false_positive_rate': float(fp / (fp + tn)) if fp + tn else float('nan'),
        'false_negative_rate': float(fn / (fn + tp)) if fn + tp else float('nan'),
        'brier_score': float(brier_score_loss(y, p)),
        'expected_calibration_error': ece(y, p),
        'log_loss': float(log_loss(y, p)),
        'mean_confidence_correct': float(conf[pred == y].mean()) if (pred == y).any() else float('nan'),
        'mean_confidence_wrong': float(conf[pred != y].mean()) if (pred != y).any() else float('nan'),
        'confusion': {'TP': int(tp), 'FN': int(fn), 'TN': int(tn), 'FP': int(fp)},
    }


def bootstrap_ci(y, p, fn, n=2000, seed=0, groups=None):
    """95% percentile interval of fn(y, p) over bootstrap resamples (of groups when given)."""
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p)
    if groups is None:
        groups = np.arange(len(y))
    ug = np.unique(groups); idx_of = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx_of[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[pick])) < 2:
            continue
        vals.append(fn(y[pick], p[pick]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
