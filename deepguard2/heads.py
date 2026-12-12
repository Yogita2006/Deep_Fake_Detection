"""Small trained heads stored as plain arrays (no pickle).

A head is a standardiser plus a logistic regression:
    z = ((x - mean) / scale) @ coef + intercept      -> a logit
Calibration is Platt scaling of a logit: p = sigmoid(a * z + b).
Everything lives in one .npz file plus a JSON description.
"""
import json
import os

import numpy as np


class LinearHead:
    def __init__(self, mean, scale, coef, intercept):
        self.mean = np.asarray(mean, np.float64)
        self.scale = np.asarray(scale, np.float64)
        self.coef = np.asarray(coef, np.float64).ravel()
        self.intercept = float(np.asarray(intercept).ravel()[0])

    @classmethod
    def from_sklearn(cls, pipeline):
        sc, lr = pipeline[0], pipeline[-1]
        return cls(sc.mean_, sc.scale_, lr.coef_, lr.intercept_)

    def logit(self, x):
        x = np.asarray(x, np.float64)
        z = (x - self.mean) / np.where(self.scale == 0, 1.0, self.scale)
        return z @ self.coef + self.intercept

    def arrays(self, prefix):
        return {prefix + '.mean': self.mean, prefix + '.scale': self.scale,
                prefix + '.coef': self.coef, prefix + '.intercept': np.array([self.intercept])}

    @classmethod
    def from_arrays(cls, z, prefix):
        return cls(z[prefix + '.mean'], z[prefix + '.scale'], z[prefix + '.coef'], z[prefix + '.intercept'])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


class HeadBundle:
    """All trained parts of the enhanced detector: branch heads, fusion, calibration."""

    def __init__(self, heads, fusion, calibration, config):
        self.heads, self.fusion, self.calibration, self.config = heads, fusion, calibration, config

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        arrays = {}
        for name, h in self.heads.items():
            arrays.update(h.arrays('head.' + name))
        arrays.update(self.fusion.arrays('fusion'))
        np.savez(os.path.join(directory, 'heads.npz'), **arrays)
        cfg = dict(self.config, branches=list(self.heads), calibration=self.calibration)
        with open(os.path.join(directory, 'heads.json'), 'w') as fh:
            json.dump(cfg, fh, indent=2)

    @classmethod
    def load(cls, directory):
        with open(os.path.join(directory, 'heads.json')) as fh:
            cfg = json.load(fh)
        z = np.load(os.path.join(directory, 'heads.npz'), allow_pickle=False)
        heads = {name: LinearHead.from_arrays(z, 'head.' + name) for name in cfg['branches']}
        fusion = LinearHead.from_arrays(z, 'fusion')
        return cls(heads, fusion, cfg['calibration'], cfg)

    def branch_logits(self, inputs):
        """inputs: {branch name: feature vector}. Returns {branch: logit}."""
        return {name: float(h.logit(inputs[name])) for name, h in self.heads.items()}

    def fused_probability(self, inputs):
        bl = self.branch_logits(inputs)
        z = float(self.fusion.logit(np.array([bl[n] for n in self.config['fusion_inputs']])))
        a, b = self.calibration['a'], self.calibration['b']
        return float(sigmoid(a * z + b)), bl, z
