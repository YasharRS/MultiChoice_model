"""Fixed-W0 K4 variant with reciprocal NMDA weight transfer for one pool pair."""
from dataclasses import dataclass, fields
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import recurrence_ablation_graph as parent
from .config import WangConfig
from .model import WangNetwork
from .recurrence_ablation import RecurrenceCircuit, build_recurrence_network
from .tunable import TunableNetwork


SCHEMA = "goal40_k4_reciprocal_nmda_v1"
PARENT_SHA256 = "bf8721bc36663f19420e9fb46963cad085052f0a9cfd90eaebe1481c3e3d68e1"
DEFAULT_PAIR = (2, 3)
MAX_FRACTION = .5
NOMINAL = RecurrenceCircuit()


@lru_cache(maxsize=1)
def population_graph():
    """Derive only the new linked sum and its coefficient from the sealed parent."""
    path = Path(parent.__file__)
    source_bytes = path.read_bytes()
    if sha256(source_bytes).hexdigest() != PARENT_SHA256:
        raise ValueError("The protected W0 recurrence graph does not match its pinned source")
    source = source_bytes.decode("utf-8").replace("\r\n", "\n")
    changes = (
        ("def build_recurrence_graph(config, backend=", "def build_reciprocal_graph(config, pair, backend="),
        ("        nmda_pool : 1 (linked)\n",
         "        nmda_pool : 1 (linked)\n        nmda_partner : 1 (linked)\n"
         "        fit_pair_fraction : 1 (constant)\n"),
        ("(fit_wp-fit_wm)*nmda_pool)) : 1",
         "(fit_wp-fit_wm)*nmda_pool"
         " + fit_pair_fraction*(fit_wp-fit_wm)*(nmda_partner-nmda_pool))) : 1"),
        ("        E.nmda_pool = br.linked_var(pools, \"nmda\", index=trial_e*(k+1)+pool_e)\n",
         "        E.nmda_pool = br.linked_var(pools, \"nmda\", index=trial_e*(k+1)+pool_e)\n"
         "        partner = np.where(pool_e == pair[0], pair[1], np.where(pool_e == pair[1], pair[0], pool_e))\n"
         "        E.nmda_partner = br.linked_var(pools, \"nmda\", index=trial_e*(k+1)+partner)\n"),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("Unexpected parent NMDA graph structure")
        source = source.replace(old, new, 1)
    namespace = vars(parent).copy()
    exec(compile(source, str(path) + " [goal40 reciprocal NMDA]", "exec"), namespace)
    return namespace["build_reciprocal_graph"]


def fraction_vector(config, pair, fractions):
    values = np.asarray(fractions, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(config.batch_size, values, dtype=np.float64)
    if (values.shape != (config.batch_size,) or not np.isfinite(values).all()
            or (values < 0.).any() or (values > MAX_FRACTION).any()):
        raise ValueError("One reciprocal fraction in [0, .5] is required per isolated replica")
    cells = np.arange(config.n_e) // config.pool_size
    return values, (values[:, None] * np.isin(cells, pair)).ravel()


@dataclass(kw_only=True)
class ReciprocalNetwork(TunableNetwork):
    pair: tuple[int, int]

    def describe_fractions(self, fractions):
        self.parameter_metadata = [
            dict(NOMINAL.to_dict(), variant=SCHEMA, reciprocal_pair=list(self.pair),
                 reciprocal_nmda_fraction=float(value),
                 reciprocal_nmda_weight_transfer=float(value) * (NOMINAL.w_plus - NOMINAL.w_minus))
            for value in fractions
        ]

    def set_parameters(self, parameters):
        raise ValueError("W0 circuit parameters are fixed in this variant")

    def circuit_run_args(self, parameters):
        raise ValueError("W0 circuit parameters are fixed in this variant")

    def set_pair_fraction(self, fractions):
        if self.backend != "numpy" or self.implementation != "population_exact":
            raise ValueError("CPU setter requires the population graph")
        values, vector = fraction_vector(self.config, self.pair, fractions)
        self.E.fit_pair_fraction = vector
        self.describe_fractions(values)

    def run_args(self, stimulus_rates_hz, pair_fraction=0.):
        if self.implementation != "population_exact":
            raise ValueError("Dense oracle weights are fixed when constructed")
        values, vector = fraction_vector(self.config, self.pair, pair_fraction)
        args = WangNetwork.run_args(self, stimulus_rates_hz)
        args[self.E.fit_pair_fraction] = vector
        self.describe_fractions(values)
        return args


def adjust_dense_weights(network, pair, fraction):
    """Independent oracle using explicit presynaptic/postsynaptic synapse indices."""
    synapse = network.objects["nmda_ee"]
    old = np.asarray(synapse.w[:]).copy()
    pre, post = np.asarray(synapse.i[:]), np.asarray(synapse.j[:])
    source, target = pre // network.config.pool_size, post // network.config.pool_size
    a, b = pair
    decrement = ((source == a) & (target == a)) | ((source == b) & (target == b))
    increment = ((source == a) & (target == b)) | ((source == b) & (target == a))
    changed = old.copy()
    delta = fraction * (NOMINAL.w_plus - NOMINAL.w_minus) * (.165 / 25.)
    changed[decrement] -= delta
    changed[increment] += delta
    expected = 2 * network.config.pool_size ** 2
    if decrement.sum() != expected or increment.sum() != expected or (changed < 0.).any():
        raise ValueError("The dense reciprocal NMDA masks or conductances are invalid")
    for endpoints in (pre, post):
        np.testing.assert_allclose(np.bincount(endpoints, weights=old),
                                   np.bincount(endpoints, weights=changed),
                                   rtol=1e-12, atol=1e-12)
    synapse.w = changed


def build_reciprocal_network(config, *, pair=DEFAULT_PAIR, pair_fraction=0., **kwargs):
    if not isinstance(config, WangConfig) or config.n_choices != 4 or config.dt_ms != .1:
        raise ValueError("The reciprocal variant requires the original K4 .1-ms clock")
    pair = tuple(pair)
    if len(pair) != 2 or any(type(value) is not int or not 0 <= value < 4 for value in pair):
        raise ValueError("A reciprocal pair requires two K4 option indices")
    pair = tuple(sorted(pair))
    if pair[0] == pair[1]:
        raise ValueError("The reciprocal populations must differ")
    values, vector = fraction_vector(config, pair, pair_fraction)
    dense = kwargs.get("implementation", "population_exact") == "dense"
    if dense:
        base = build_recurrence_network(config, parameters=NOMINAL, **kwargs)
        adjust_dense_weights(base, pair, values[0])
    else:
        base = population_graph()(config, pair, parameters=NOMINAL.core(), **kwargs)
        base.E.fit_pair_fraction = vector
    model = ReciprocalNetwork(**{field.name: getattr(base, field.name) for field in fields(TunableNetwork)},
                              pair=pair)
    model.describe_fractions(values)
    return model
