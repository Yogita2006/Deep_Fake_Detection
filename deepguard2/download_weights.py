"""Download the 7 DFDC checkpoints (selimsef/dfdc_deepfake_challenge, release 0.0.1)
into weights/ and verify each against weights/SHA256SUMS.

    python -m deepguard2.download_weights [--dir weights]

Already-present files with the right checksum are skipped. Each file is about 267 MB.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

from .backends import WEIGHT_NAMES, ROOT

BASE = 'https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def expected():
    sums = {}
    for line in open(os.path.join(ROOT, 'weights', 'SHA256SUMS')):
        if line.strip():
            h, name = line.split()
            sums[name] = h
    return sums


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.environ.get('DEEPGUARD_WEIGHTS_DIR', os.path.join(ROOT, 'weights')))
    a = ap.parse_args(argv)
    os.makedirs(a.dir, exist_ok=True)
    sums = expected()
    bad = 0
    for name in WEIGHT_NAMES:
        path = os.path.join(a.dir, name)
        if os.path.exists(path) and sha256(path) == sums[name]:
            print('ok      ', name)
            continue
        print('download', name, flush=True)
        tmp = path + '.part'
        with urllib.request.urlopen(BASE + name) as r, open(tmp, 'wb') as out:
            total = int(r.headers.get('Content-Length') or 0); got = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk); got += len(chunk)
                if total:
                    print('\r  %5.1f%%' % (100.0 * got / total), end='', flush=True)
        print()
        if sha256(tmp) != sums[name]:
            os.remove(tmp); bad += 1
            print('CHECKSUM MISMATCH for %s: file removed' % name)
            continue
        os.replace(tmp, path)
    if bad:
        sys.exit('%d checkpoint(s) failed verification' % bad)
    print('all 7 checkpoints present and verified')


if __name__ == '__main__':
    main()
