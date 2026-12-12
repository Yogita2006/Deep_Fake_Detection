"""Dataset preparation: unzip, audit, deduplicate, and split.

Default: rebuild exactly the split used for the reported results from
data/split_manifest.csv, matching images by MD5 (file names and folders do
not matter):

    python training/prepare_data.py --real path/to/real.zip --fake path/to/fake.zip

--fresh builds a new split instead (same procedure, seed in config.json):
audit -> drop unreadable files and exact duplicates -> balanced selection ->
near-duplicate groups (perceptual hash) -> stratified group split 70/15/15.
A fresh split gives different numbers from the reported ones.

Outputs: features/split.csv (absolute paths) and reports/data_audit.json.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')


def unpack(src, dest):
    """A folder is used as is; a ZIP is extracted (once) into dest."""
    if os.path.isdir(src):
        return src
    out = os.path.join(dest, os.path.splitext(os.path.basename(src))[0])
    if not os.path.isdir(out):
        with zipfile.ZipFile(src) as z:
            for m in z.infolist():
                target = os.path.realpath(os.path.join(out, m.filename))
                if not target.startswith(os.path.realpath(out) + os.sep):
                    raise ValueError('unsafe path in zip: %s' % m.filename)
            z.extractall(out)
    return out


def list_images(folder, exclude_subdir=None):
    found = []
    for d, dirs, files in os.walk(folder):
        if exclude_subdir and os.path.basename(d) == exclude_subdir and d != folder:
            dirs[:] = []
            continue
        found += [os.path.join(d, f) for f in files if f.lower().endswith(EXTS)]
    return sorted(found)


def phash(im):
    g = np.asarray(im.convert('L').resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(g, norm='ortho')[:8, :8].flatten()
    return np.packbits(d > np.median(d[1:])).tobytes().hex()


def audit(paths, label):
    rows = []
    for p in paths:
        r = {'path': os.path.abspath(p), 'label': label}
        try:
            b = open(p, 'rb').read()
            r['md5'] = hashlib.md5(b).hexdigest()
            im = Image.open(p); im.load()
            q = getattr(im, 'quantization', None)
            r.update(ok=True, format=im.format, size='%dx%d' % im.size, mode=im.mode,
                     jpeg_table_sum=int(sum(q[0])) if q else None, phash=phash(im))
        except Exception as e:
            r.update(ok=False, error=str(e)[:120])
        rows.append(r)
    return rows


def summarize(rows):
    s = {}
    for lab in (0, 1):
        R = [r for r in rows if r['label'] == lab and r['ok']]
        s['fake' if lab else 'real'] = {
            'readable': len(R), 'unreadable': sum(1 for r in rows if r['label'] == lab and not r['ok']),
            'formats': collections.Counter(r['format'] for r in R).most_common(3),
            'sizes': collections.Counter(r['size'] for r in R).most_common(3),
            'jpeg_table_sums': collections.Counter(r['jpeg_table_sum'] for r in R).most_common(3)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real', required=True, help='real.zip or folder of real images')
    ap.add_argument('--fake', required=True, help='fake.zip or folder of fake images')
    ap.add_argument('--work', default=os.path.join(ROOT, 'data', 'extracted'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'features'))
    ap.add_argument('--fresh', action='store_true', help='build a new split instead of the reported one')
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, 'training', 'config.json')))
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    real_dir, fake_dir = unpack(a.real, a.work), unpack(a.fake, a.work)
    # fake.zip as provided also contains a nested real/ folder (copies of real.zip): never treat those as fakes
    reals = audit(list_images(real_dir), 0)
    fakes = audit(list_images(fake_dir, exclude_subdir='real'), 1)
    rows = [r for r in reals + fakes if r['ok']]
    by_md5 = collections.defaultdict(list)
    for r in rows:
        by_md5[r['md5']].append(r)
    conflicts = [m for m, rs in by_md5.items() if len({r['label'] for r in rs}) > 1]
    report = {'summary': summarize(reals + fakes), 'exact_duplicate_groups': sum(len(v) > 1 for v in by_md5.values()),
              'files_in_both_classes': len(conflicts)}

    if not a.fresh:
        man = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'split_manifest.csv'))))
        out, missing = [], []
        for m in man:
            hit = [r for r in by_md5.get(m['md5'], []) if r['label'] == int(m['label'])]
            if hit:
                out.append([hit[0]['path'], m['label'], m['split'], m['group'], m['md5'], m['phash']])
            else:
                missing.append(m['file'])
        report['manifest_matched'] = len(out); report['manifest_missing'] = len(missing)
        if missing:
            print('WARNING: %d manifest images not found (e.g. %s); results will differ from the report.'
                  % (len(missing), missing[:3]))
    else:
        seed = cfg['seed']; rng = random.Random(seed)
        uniq = [v[0] for m, v in by_md5.items() if m not in conflicts]
        F = [r for r in uniq if r['label'] == 1]; R = [r for r in uniq if r['label'] == 0]
        rng.shuffle(F); rng.shuffle(R)
        n = min(len(F), len(R)) if cfg['split'].get('balance_classes', True) else None
        sel = (F[:n] + R[:n]) if n else (F + R)
        bits = np.unpackbits(np.array([np.frombuffer(bytes.fromhex(r['phash']), np.uint8) for r in sel]), axis=1)
        parent = list(range(len(sel)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        thr = cfg['split']['near_duplicate_phash_hamming']
        for i in range(0, len(sel), 512):
            d = (bits[i:i + 512, None, :] != bits[None, :, :]).sum(-1)
            for x, y in zip(*np.where(d <= thr)):
                if x + i < y:
                    parent[find(x + i)] = find(y)
        groups = np.array([find(i) for i in range(len(sel))])
        from sklearn.model_selection import StratifiedGroupKFold
        y = np.array([r['label'] for r in sel])
        k = cfg['split']['folds']
        fold = np.zeros(len(sel), int)
        for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(y, y, groups)):
            fold[te] = f
        nt, nv = cfg['split']['test_folds'], cfg['split']['val_folds']
        split = np.where(fold < nt, 'test', np.where(fold < nt + nv, 'val', 'train'))
        out = [[r['path'], r['label'], s, int(g), r['md5'], r['phash']] for r, s, g in zip(sel, split, groups)]
        report['fresh_split'] = {s: int((split == s).sum()) for s in ('train', 'val', 'test')}

    with open(os.path.join(a.out, 'split.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['path', 'label', 'split', 'group', 'md5', 'phash']); w.writerows(out)
    json.dump(report, open(os.path.join(ROOT, 'reports', 'data_audit.json'), 'w'), indent=2)
    print(json.dumps(report, indent=2)[:2000])
    print('wrote', os.path.join(a.out, 'split.csv'), len(out), 'rows')


if __name__ == '__main__':
    sys.exit(main())
