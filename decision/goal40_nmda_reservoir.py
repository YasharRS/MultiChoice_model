"""Full W0 K4 circuit with mass-balanced reciprocal NMDA and fixed selective self weights."""
from dataclasses import dataclass, fields
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import recurrence_ablation_graph as parent
from .config import WangConfig
from .goal40_reciprocal_nmda import DEFAULT_PAIR, MAX_FRACTION, NOMINAL, PARENT_SHA256
from .model import WangNetwork
from .recurrence_ablation import build_recurrence_network
from .tunable import TunableNetwork


SCHEMA = "goal40_k4_nmda_self_preserving_reservoir_v1"


@lru_cache(maxsize=1)
def population_graph():
    """Bind the protected graph and add only the E→E NMDA weight correction."""
    path = Path(parent.__file__)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PARENT_SHA256:
        raise ValueError("The exact protected recurrence graph is required")
    source = raw.decode("utf-8").replace("\r\n", "\n")
    changes = (
        ("def build_recurrence_graph(config, backend=", "def build_reservoir_graph(config, pair, backend="),
        ("    common = '''", "    namespace['reservoir_ratio'] = p / (ne - k*p)\n    common = '''"),
        ("        nmda_pool : 1 (linked)\n",
         "        nmda_pool : 1 (linked)\n"
         "        nmda_a : 1 (linked)\n"
         "        nmda_b : 1 (linked)\n"
         "        nmda_reservoir : 1 (linked)\n"
         "        focal_a : integer (constant)\n"
         "        focal_b : integer (constant)\n"
         "        fit_pair_fraction : 1 (constant)\n"),
        ("(fit_wp-fit_wm)*nmda_pool)) : 1",
         "(fit_wp-fit_wm)*nmda_pool)"
         " + fit_pair_fraction*(fit_wp-fit_wm)*("
         "focal_a*(nmda_b-reservoir_ratio*nmda_reservoir)"
         " + focal_b*(nmda_a-reservoir_ratio*nmda_reservoir)"
         " + (1-selective)*(-reservoir_ratio*(nmda_a+nmda_b)"
         " + 2*reservoir_ratio**2*nmda_reservoir))) : 1"),
        ('        E.nmda_pool = br.linked_var(pools, "nmda", index=trial_e*(k+1)+pool_e)\n',
         '        E.nmda_pool = br.linked_var(pools, "nmda", index=trial_e*(k+1)+pool_e)\n'
         '        E.nmda_a = br.linked_var(pools, "nmda", index=trial_e*(k+1)+pair[0])\n'
         '        E.nmda_b = br.linked_var(pools, "nmda", index=trial_e*(k+1)+pair[1])\n'
         '        E.nmda_reservoir = br.linked_var(pools, "nmda", index=trial_e*(k+1)+k)\n'
         '        E.focal_a, E.focal_b = (pool_e == pair[0]).astype(int), (pool_e == pair[1]).astype(int)\n'),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("Unexpected parent NMDA graph structure")
        source = source.replace(old, new, 1)
    namespace = vars(parent).copy()
    exec(compile(source, str(path) + " [goal40 NMDA reservoir]", "exec"), namespace)
    return namespace["build_reservoir_graph"]


def fraction_vector(config, pair, fractions):
    values = np.asarray(fractions, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(config.batch_size, values, dtype=np.float64)
    if (values.shape != (config.batch_size,) or not np.isfinite(values).all()
            or np.any(values < 0.) or np.any(values > MAX_FRACTION)):
        raise ValueError("One reservoir fraction in [0, .5] per isolated replica is required")
    pools = np.minimum(np.arange(config.n_e) // config.pool_size, config.n_choices)
    active = np.isin(pools, (*pair, config.n_choices))
    return values, (values[:, None] * active).ravel()


@dataclass(kw_only=True)
class ReservoirNetwork(TunableNetwork):
    pair: tuple[int, int]

    def describe_fractions(self, fractions):
        self.parameter_metadata = [
            dict(NOMINAL.to_dict(), variant=SCHEMA, reciprocal_pair=list(self.pair),
                 reciprocal_nmda_fraction=float(value),
                 reciprocal_nmda_weight_transfer=float(value) * (NOMINAL.w_plus - NOMINAL.w_minus),
                 selective_self_weights_preserved=True)
            for value in fractions
        ]

    def set_parameters(self, parameters):
        raise ValueError("Only the explicit reservoir transfer is adjustable")

    def circuit_run_args(self, parameters):
        raise ValueError("Only the explicit reservoir transfer is adjustable")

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
    """Apply independent block updates to the explicit E→E NMDA synapses."""
    cfg = network.config
    n = cfg.n_choices
    a, b = pair
    rho = cfg.pool_size / cfg.n_nonselective
    delta = fraction * (NOMINAL.w_plus - NOMINAL.w_minus) * (.165 / 25.)
    change = np.zeros((n + 1, n + 1), dtype=np.float64)
    change[a, b] = change[b, a] = delta
    change[[a, b], n] = change[n, [a, b]] = -rho * delta
    change[n, n] = 2 * rho**2 * delta
    multiplicity = [cfg.pool_size] * n + [cfg.n_nonselective]
    np.testing.assert_allclose(change @ multiplicity, 0., rtol=0., atol=1e-14)
    np.testing.assert_allclose(multiplicity @ change, 0., rtol=0., atol=1e-14)
    synapse = network.objects["nmda_ee"]
    pre = np.minimum(np.asarray(synapse.i[:]) // cfg.pool_size, n)
    post = np.minimum(np.asarray(synapse.j[:]) // cfg.pool_size, n)
    weights = np.asarray(synapse.w[:]) + change[post, pre]
    if np.any(weights < 0.):
        raise ValueError("Reservoir allocation produces negative NMDA weights")
    synapse.w = weights


def build_reservoir_network(config, *, pair=DEFAULT_PAIR, pair_fraction=0., **kwargs):
    if not isinstance(config, WangConfig) or config.n_choices != 4 or config.dt_ms != .1:
        raise ValueError("The reservoir variant requires the original K4 .1-ms clock")
    pair = tuple(pair)
    if len(pair) != 2 or any(type(value) is not int or not 0 <= value < 4 for value in pair) or pair[0] == pair[1]:
        raise ValueError("Two distinct K4 selective populations are required")
    pair = tuple(sorted(pair))
    values, vector = fraction_vector(config, pair, pair_fraction)
    if kwargs.get("implementation", "population_exact") == "dense":
        base = build_recurrence_network(config, parameters=NOMINAL, **kwargs)
        adjust_dense_weights(base, pair, values[0])
    else:
        base = population_graph()(config, pair, parameters=NOMINAL.core(), **kwargs)
        base.E.fit_pair_fraction = vector
    model = ReservoirNetwork(**{field.name: getattr(base, field.name) for field in fields(TunableNetwork)},
                             pair=pair)
    model.describe_fractions(values)
    return model
