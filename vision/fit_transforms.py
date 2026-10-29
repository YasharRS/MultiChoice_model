"""Train-only exact zero-column selection for saved CPU readout pipelines.

This module deliberately has no SNN/Torch imports, including when unpickled.
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin


def zero_column_mask(x):
    mask = np.any(np.asarray(x) != 0, axis=0)
    if not mask.any():
        mask[0] = True  # sklearn needs a coordinate even for an inactive input.
    return mask


class TrainZeroColumns(BaseEstimator, TransformerMixin):
    def __init__(self, storage="dense"):
        self.storage = storage

    def fit(self, x, y=None):
        x = np.asarray(x)
        if x.ndim != 2 or not x.shape[1] or self.storage not in ("dense", "csr"):
            raise ValueError("Invalid feature matrix or storage")
        self.n_features_in_ = x.shape[1]
        self.mask_ = zero_column_mask(x)
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Feature geometry differs from the fitted training mask")
        selected = x[:, self.mask_]
        return sparse.csr_matrix(selected) if self.storage == "csr" else np.ascontiguousarray(selected)
