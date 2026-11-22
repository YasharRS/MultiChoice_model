"""Fixed full-spiking Wang circuit parameters, independent of vision or fitting."""

from dataclasses import InitVar, asdict, dataclass, field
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
    total_neurons: InitVar[int] = field(default=2000, kw_only=True)

    def __post_init__(self, total_neurons):
        if self.n_choices not in (2, 3, 4):
            raise ValueError("n_choices must be 2, 3, or 4")
        if type(total_neurons) is not int or total_neurons not in (2000, 1000 * self.n_choices):
            raise ValueError("total_neurons must be 2000, 3000 for three choices, or 4000 for four choices")
        # Legacy callers hash asdict(config). Store the opt-in outside those fields.
        object.__setattr__(self, "total_neurons", total_neurons)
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

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return self.total_neurons == other.total_neurons and asdict(self) == asdict(other)

    def __hash__(self):
        legacy_fields = tuple(asdict(self).values())
        return hash(legacy_fields if self.total_neurons == 2000 else (*legacy_fields, self.total_neurons))

    @property
    def n_e(self):
        return 4 * self.total_neurons // 5

    @property
    def n_i(self):
        return self.total_neurons // 5

    @property
    def pool_size(self):
        return 3 * self.n_e // 20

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
        data = asdict(self)
        if self.total_neurons != 2000:
            data["total_neurons"] = self.total_neurons
        return {**data, "n_e": self.n_e, "n_i": self.n_i,
                "pool_size": self.pool_size, "n_nonselective": self.n_nonselective,
                "w_plus": self.w_plus, "w_minus": self.w_minus,
                "recurrent_delay_ms": 0.5, "external_delay_ms": 0.0,
                "method": "euler", "precision": "float64",
                "refractory_voltage": "integrates as in supplied script"}
