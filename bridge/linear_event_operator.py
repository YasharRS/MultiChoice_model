"""Exact causal cumulative linear design without repeated CSR prefix entries."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator


def causal_prefix_operator(first_events, inverse_rms, *, bins=30):
    """Apply the original sample-major design and its transpose using first events."""
    if not sparse.issparse(first_events) or type(bins) is not int or bins < 1:
        raise ValueError("A sparse first-event matrix and positive bin count are required")
    if first_events.ndim != 2:
        raise ValueError("First events must be a two-dimensional matrix")
    rows, features = first_events.shape
    inverse_rms = np.asarray(inverse_rms, dtype=np.float64)
    if (not rows or rows % bins or inverse_rms.shape != (features,)
            or not np.isfinite(inverse_rms).all() or np.any(inverse_rms < 0)):
        raise ValueError("First-event rows and fixed visual TRAIN RMS must align")
    first_events = first_events.tocsr()
    if not np.isfinite(first_events.data).all() or np.any(first_events.data < 0):
        raise ValueError("First events must be finite and nonnegative")
    events = first_events.multiply(inverse_rms).tocsr()
    samples = rows // bins
    transpose = events.T

    def forward(weights):
        projected = np.asarray(events @ weights)
        return np.cumsum(projected.reshape(samples, bins, -1), axis=1).reshape(projected.shape)

    def adjoint(residual):
        reversed_bins = residual.reshape(samples, bins, -1)[:, ::-1]
        accumulated = np.cumsum(reversed_bins, axis=1)[:, ::-1].reshape(residual.shape)
        return np.asarray(transpose @ accumulated)

    return LinearOperator((rows, features), matvec=forward, rmatvec=adjoint,
                          matmat=forward, rmatmat=adjoint, dtype=np.float64)
