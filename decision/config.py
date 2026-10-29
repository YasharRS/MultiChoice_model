"""Fixed full-spiking Wang circuit parameters, independent of vision or fitting."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class WangConfig:
    n_choices: int
    batch_size: int = 20
    dt_ms: float = 0.1
    duration_ms: float = 3000.0
    stim_on_ms: float = 50.0
    stim_off_ms: float = 2000.0
    seed: int = 1729

    def __post_init__(self):
        if self.n_choices not in (2, 3, 4):
            raise ValueError("n_choices must be 2, 3, or 4")
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for name in ("dt_ms", "duration_ms", "stim_on_ms", "stim_off_ms"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.dt_ms <= 0 or self.duration_ms <= 0:
            raise ValueError("dt_ms and duration_ms must be positive")
        if 2400 * self.dt_ms / 1000.0 > 1:
            raise ValueError("background Bernoulli probability exceeds one event per step")
        if self.stim_on_ms < 0 or self.stim_off_ms <= self.stim_on_ms:
            raise ValueError("require 0 <= stim_on_ms < stim_off_ms")
        if not math.isclose(0.5 / self.dt_ms, round(0.5 / self.dt_ms), abs_tol=1e-9):
            raise ValueError("the 0.5 ms recurrent delay must be an integer number of steps")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")

    @property
    def n_e(self):
        return 1600

    @property
    def n_i(self):
        return 400

    @property
    def pool_size(self):
        return 240

    @property
    def n_nonselective(self):
        return self.n_e - self.n_choices * self.pool_size

    @property
    def w_plus(self):
        return 1.6

    @property
    def w_minus(self):
        return 1.0 - 0.15 * (self.w_plus - 1.0) / (1.0 - 0.15)

    def to_dict(self):
        return {**asdict(self), "n_e": self.n_e, "n_i": self.n_i,
                "pool_size": self.pool_size, "n_nonselective": self.n_nonselective,
                "w_plus": self.w_plus, "w_minus": self.w_minus,
                "recurrent_delay_ms": 0.5, "external_delay_ms": 0.0,
                "method": "euler", "precision": "float64",
                "refractory_voltage": "integrates as in supplied script"}
