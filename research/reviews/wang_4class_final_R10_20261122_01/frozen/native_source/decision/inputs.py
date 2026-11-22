"""Physical-time sensory-rate schedules for the unchanged Wang circuit.

Rates are Hz per selective neuron, indexed [integration tick, replica, pool].
The nonselective population always receives zero sensory drive. Background
inputs remain independent and retain the model's original rates.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math


@dataclass(frozen=True)
class RateSchedule:
    rates_hz: object
    dt_ms: float = .1

    def __post_init__(self):
        import numpy as np
        if isinstance(self.dt_ms, bool) or not math.isfinite(self.dt_ms) or self.dt_ms <= 0:
            raise ValueError("Schedule dt_ms must be finite and positive")
        values = np.array(self.rates_hz, dtype=np.float64, order="C", copy=True)
        if values.ndim != 3 or any(size < 1 for size in values.shape) or values.shape[2] not in (2, 3, 4):
            raise ValueError("Schedule rates must have shape [time, replica, 2/3/4 pools]")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Schedule rates must be finite and nonnegative Hz")
        if np.any(values * self.dt_ms / 1000.0 > 1):
            raise ValueError("Schedule Bernoulli probability exceeds one source event per step")
        values.setflags(write=False)
        object.__setattr__(self, "rates_hz", values)
        object.__setattr__(self, "dt_ms", float(self.dt_ms))

    @property
    def duration_ms(self):
        return self.rates_hz.shape[0] * self.dt_ms

    @property
    def sha256(self):
        """Hash includes physical dt, shape and canonical little-endian values."""
        import json
        digest = hashlib.sha256(json.dumps(dict(dt_ms=self.dt_ms, shape=list(self.rates_hz.shape)),
                                         sort_keys=True).encode())
        digest.update(self.rates_hz.astype("<f8", copy=False).tobytes(order="C"))
        return digest.hexdigest()

    def packed(self, config):
        """Pack [T,B,K] into TimedArray [T,B*(K+1)], including NS zeros."""
        import numpy as np
        ticks = round(config.duration_ms / config.dt_ms)
        if not math.isclose(ticks * config.dt_ms, config.duration_ms, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Simulation duration must contain an integer number of schedule ticks")
        if not math.isclose(self.dt_ms, config.dt_ms, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Schedule timestep differs from the circuit integration timestep")
        expected = (ticks, config.batch_size, config.n_choices)
        if self.rates_hz.shape != expected:
            raise ValueError(f"Schedule shape {self.rates_hz.shape} differs from required {expected}")
        full = np.zeros((ticks, config.batch_size, config.n_choices + 1), dtype=np.float64)
        full[:, :, :config.n_choices] = self.rates_hz
        return full.reshape(ticks, -1)

