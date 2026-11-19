"""Admit only the already registered W0 pair; retain original bounds/physics."""
from decision.synaptic_precision import SynapticCircuit
from tools.filtered_wang_native import require
from tools.staged_wang_native_runner import StagedNativeRunner
from tools.w0_sensory_variance_contract import parameter_pair


class RegisteredVarianceRunner(StagedNativeRunner):
    """A scoped executor guard, not a change to the compiled Wang equations."""

    def _checked_parameters(self, source):
        reference, candidate = parameter_pair()
        require(isinstance(source, dict) and source in (reference, candidate)
                and all(type(source[k]) is type(reference[k]) for k in reference),
                'Only the exact preregistered W0 reference/variance pair is permitted')
        params = SynapticCircuit.from_dict(source).to_dict()
        require(params == source, 'Full physical parameters or derived conductances differ')
        # Every original native bound/fixed-field check remains in force. The
        # candidate differs only in the explicitly registered event-jump scale.
        baseline = dict(params, sensory_event_scale=reference['sensory_event_scale'])
        require(baseline == reference, 'Unregistered concurrent physiological change')
        require(super()._checked_parameters(baseline) == baseline,
                'Original native physical bounds or fixed fields failed')
        return params
