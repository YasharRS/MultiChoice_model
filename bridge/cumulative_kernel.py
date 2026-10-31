"""Zero-anchored random-feature evidence from causal cumulative first spikes.

The learned output is signed evidence, not a classifier probability. Only the
positive part is passed on as additional sensory drive. Every transformation
uses a fixed TRAIN scale; no image is normalized to a prescribed input strength.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import solve

from .data import sha256
from .evidence import encoded

PREFIXES = (5, 10, 15, 20, 25, 30)
LAMBDAS = (.0001, .001, .01)
BANDWIDTH_FACTORS = (.25, 1., 4.)
FREQUENCIES = 128


def require_train(data, indices):
    ids = np.asarray(indices, dtype=int)
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('Distinct nonempty TRAIN rows required')
    rows = [data['rows'][i] for i in ids]
    if any(r['split'] != 'train_augmented' for r in rows):
        raise ValueError('Only audited visual TRAIN can fit a kernel connector')
    labels = np.array([r['label'] for r in rows])
    if set(labels) != set(range(len(data['classes']))):
        raise ValueError('Every TRAIN class required')
    return ids, labels


def training_scale(data, indices, seed=0):
    """RMS and RBF length scale depend exclusively on the training rows."""
    ids, _ = require_train(data, indices)
    x = data['matrices']['totals'][ids].astype(float)
    rms = np.sqrt(np.asarray(x.power(2).mean(axis=0)).ravel())
    inverse = np.divide(1., rms, out=np.zeros_like(rms), where=rms > 0)
    scaled = x.multiply(inverse).tocsr()
    rng = np.random.default_rng(seed)
    a = rng.integers(len(ids), size=2048)
    b = rng.integers(len(ids), size=2048)
    difference = scaled[a] - scaled[b]
    distances = np.asarray(difference.power(2).sum(axis=1)).ravel()
    positive = distances[distances > 0]
    if not len(positive):
        raise ValueError('No distinct nonzero TRAIN feature distances')
    median = float(np.median(positive))
    return inverse, median


def frequencies(features, count=FREQUENCIES, seed=0):
    return np.random.default_rng(seed).standard_normal((features, count))


def project_prefixes(times, indices, inverse_rms, omega, prefixes=PREFIXES, check=None):
    ids = np.asarray(indices, dtype=int)
    prefixes = tuple(prefixes)
    if (times.shape[1] != len(inverse_rms) or omega.shape[0] != len(inverse_rms)
            or not prefixes or tuple(sorted(set(prefixes))) != prefixes
            or prefixes[0] < 1 or prefixes[-1] > 30):
        raise ValueError('Aligned features and ordered 1..30 prefixes required')
    projection = np.zeros((len(ids), omega.shape[1]), dtype=float)
    outputs = []
    weights = omega * inverse_rms[:, None]
    for t in range(30):
        if check:
            check(bin=t + 1)
        projection += times[ids * 30 + t].dot(weights)
        if t + 1 in prefixes:
            outputs.append(projection.copy())
    return np.stack(outputs, axis=1)


def anchored_features(projection, gamma):
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Positive finite kernel scale required')
    angle = np.asarray(projection, dtype=float) * np.sqrt(2 * gamma)
    # Subtract phi(0) exactly. A conventional random phase + intercept would
    # create sensory evidence for an empty input, which is forbidden here.
    return np.concatenate((np.cos(angle) - 1., np.sin(angle)), axis=-1) / np.sqrt(angle.shape[-1])


def ridge_grid(projection, labels, k, gamma, lambdas=LAMBDAS):
    phi = anchored_features(projection, gamma).reshape(-1, 2 * projection.shape[-1])
    target = np.where(np.asarray(labels)[:, None] == np.arange(k), 1., -1 / (k - 1))
    target = np.repeat(target, projection.shape[1], axis=0)
    gram = phi.T @ phi / len(phi)
    rhs = phi.T @ target / len(phi)
    results = []
    for value in lambdas:
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Positive finite mean-loss regularizer required')
        system = gram + float(value) * np.eye(len(gram))
        weights = solve(system, rhs, assume_a='pos')
        residual = float(np.linalg.norm(system @ weights - rhs) / max(np.linalg.norm(rhs), 1e-15))
        if not np.isfinite(weights).all() or residual > 1e-8:
            raise RuntimeError('Kernel Ridge normal equations failed convergence check')
        results.append(dict(lambda_value=float(value), weights=weights, relative_residual=residual))
    return results


@dataclass
class CumulativeKernelEvidenceModel:
    classes: tuple
    representation: str
    inverse_rms: np.ndarray
    weights: np.ndarray
    gamma: float
    positive_scale95: float
    fit_manifest: dict
    seed: int = 0
    family: str = 'causal_cumulative_anchored_rff'
    temporal: bool = True

    def raw_sparse(self, data, indices):
        omega = frequencies(len(self.inverse_rms), self.weights.shape[0] // 2, self.seed)
        projection = project_prefixes(data['matrices']['times'], indices, self.inverse_rms, omega, range(1, 31))
        return anchored_features(projection, self.gamma) @ self.weights

    def sparse_transform(self, data, indices):
        return np.maximum(self.raw_sparse(data, indices), 0.)

    def transform(self, array, chunk=64):
        x = encoded(array, self.representation)
        result = []
        for start in range(0, len(x), chunk):
            part = x[start:start + chunk]
            data = dict(matrices=dict(times=sparse.csr_matrix(part.reshape(-1, part.shape[-1]))))
            result.append(self.sparse_transform(data, np.arange(len(part))))
        return np.concatenate(result)

    def save(self, path):
        path = Path(path)
        if path.exists() or path.with_suffix('.json').exists():
            raise FileExistsError('Kernel mappings are immutable')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, inverse_rms=self.inverse_rms, weights=self.weights)
        metadata = dict(schema='causal_cumulative_kernel_mapping_v1', classes=list(self.classes),
            representation=self.representation, gamma=self.gamma, positive_scale95=self.positive_scale95,
            fit_manifest=self.fit_manifest, seed=self.seed, family=self.family,
            zero_input_output='exact_zero', temporal=True, bias=False, npz_sha256=sha256(path))
        path.with_suffix('.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
        return metadata

    @classmethod
    def load(cls, path):
        path = Path(path)
        m = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if m['schema'] != 'causal_cumulative_kernel_mapping_v1' or sha256(path) != m['npz_sha256']:
            raise ValueError('Kernel mapping hash/schema differs')
        with np.load(path, allow_pickle=False) as a:
            inverse, weights = a['inverse_rms'].copy(), a['weights'].copy()
        f = 3600 if m['representation'] == 'regional_sum' else 400
        if (inverse.shape != (f,) or weights.ndim != 2 or weights.shape[0] % 2
                or weights.shape[1] != len(m['classes']) or not np.isfinite(weights).all()
                or not np.isfinite(inverse).all() or np.any(inverse < 0)
                or not np.isfinite(m['gamma']) or m['gamma'] <= 0
                or not np.isfinite(m['positive_scale95']) or m['positive_scale95'] <= 0):
            raise ValueError('Malformed kernel mapping')
        return cls(tuple(m['classes']), m['representation'], inverse, weights, m['gamma'],
            m['positive_scale95'], m['fit_manifest'], m['seed'])
