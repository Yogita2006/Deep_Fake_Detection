"""Dataset split integrity and leakage checks on the shipped manifest and cached features."""
import csv
import os

import numpy as np
import pytest

from conftest import ROOT, needs_features

MANIFEST = os.path.join(ROOT, 'data', 'split_manifest.csv')


def rows():
    return list(csv.DictReader(open(MANIFEST)))


def test_manifest_counts_and_balance():
    r = rows()
    by = {}
    for x in r:
        by.setdefault(x['split'], []).append(int(x['label']))
    assert {k: len(v) for k, v in by.items()} == {'train': 1325, 'val': 286, 'test': 285}
    for k, v in by.items():
        assert abs(np.mean(v) - 0.5) < 0.02, k


def test_no_exact_duplicates_across_splits():
    seen = {}
    for x in rows():
        assert seen.setdefault(x['md5'], x['split']) == x['split']
    assert len(seen) == len(rows())


def test_groups_do_not_cross_splits():
    g = {}
    for x in rows():
        assert g.setdefault(x['group'], x['split']) == x['split']


def test_no_near_duplicates_across_splits():
    r = rows()
    bits = np.unpackbits(np.array([np.frombuffer(bytes.fromhex(x['phash']), np.uint8) for x in r]), axis=1)
    split = np.array([x['split'] for x in r])
    te = np.where(split == 'test')[0]; other = np.where(split != 'test')[0]
    d = (bits[te][:, None, :] != bits[other][None, :, :]).sum(-1)
    assert d.min() > 8, 'a test image has a near-duplicate (pHash distance <= 8) in train/val'


@needs_features
def test_augmented_copies_only_from_train_and_val():
    t = np.load(os.path.join(ROOT, 'features', 'texture.npz'))
    split = np.array([x['split'] for x in csv.DictReader(open(os.path.join(ROOT, 'features', 'split.csv')))])
    assert set(split[t['aug_rows']]) <= {'train', 'val'}


@needs_features
def test_training_report_matches_heads():
    import json
    rep = json.load(open(os.path.join(ROOT, 'heads', 'training_report.json')))
    assert rep['train_size'] == 1325 and rep['val_size'] == 286
